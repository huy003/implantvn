"""Extra unit tests for WP A3-03 / I013 (`ivn/reg.py`).

100% SYNTHETIC — KHÔNG phải dữ liệu bệnh nhân.
Kiểm tra:
- Bất biến thang xám CBCT (dịch/co cường độ, không hardcode ngưỡng kim loại 3000)
  với cả ``metal_gray_threshold=None`` và ngưỡng tường minh.
- Validation fail-closed cho ``metal_gray_threshold``, ``RegistrationConfig``,
  ``Volume``, lưới suy biến và chỉ số ngoài biên.
- Chống khóa nhầm hàm đối diện trong tư thế cắn khít (closed-bite normal filtering).
- Volume có affine xoay xiên bất đẳng hướng (oblique DICOM affine).
- Cắt ROI trước khi trích bề mặt (tuân thủ giới hạn bộ nhớ ENVIRONMENT.md §2.8).
- Lọc ngoại lai landmark leave-one-out, lợi nhân tạo không có đối ứng, và trường hợp biên.
"""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
import tracemalloc

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.frames import apply, assert_rigid
from ivn.geom import phantom_ios as P
from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.phantom_ios import make_ios_cbct_phantom
from ivn.reg import (
    RegistrationConfig,
    RegistrationError,
    evaluate_registration_gates,
    register_ios_to_cbct,
)
from tests.contracts.test_wp07_reg import (
    COARSE_INIT_REG_CONFIG,
    SYNTH_REG_CONFIG,
    _passing_gate_kwargs,
    _rms_tre,
    _rotation_error_deg,
)


def _make_shifted_volume(vol: Volume, scale: float, offset: float) -> Volume:
    shifted_data = (vol.data.astype(np.float64) * scale + offset).astype(np.float32)
    return Volume(
        data=shifted_data,
        affine=vol.affine.copy(),
        spacing=vol.spacing,
        series_uid=f"{vol.series_uid}.shift",
        provenance=dict(vol.provenance),
    )


@pytest.mark.parametrize(
    "scale,offset",
    [
        (1.0, 5000.0),       # toàn bộ ảnh > 4000: hardcode 3000 sẽ phá hủy hoàn toàn
        (2.5, 5000.0),       # vừa co vừa dịch dương
        (0.05, 100.0),       # thu nhỏ thang đo (vd giá trị chuẩn hóa)
        (1.0, -10000.0),     # dịch âm toàn bộ thang xám
    ],
)
def test_cbct_shifted_and_scaled_gray_values_auto_and_explicit_metal_threshold(
    tmp_path: Path,
    scale: float,
    offset: float,
):
    p = make_ios_cbct_phantom(
        out_dir=tmp_path / "metal_base",
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=1.5,
        missing_teeth=(6,),
        metal_artifact=True,
        seed=2,
    )
    vol_base = load_series(p["cbct_dicom_dir"])
    vol_aff = _make_shifted_volume(vol_base, scale=scale, offset=offset)

    # 1. Tự động (metal_gray_threshold=None): bất biến dịch chuyển & tỷ lệ cường độ
    res_base = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        vol_base,
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=COARSE_INIT_REG_CONFIG,
    )
    res_auto = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        vol_aff,
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=COARSE_INIT_REG_CONFIG,
        metal_gray_threshold=None,
    )

    assert_rigid(res_auto.transform_ios_to_cbct, name="res_auto")
    assert res_auto.gate.passed is True
    assert res_auto.heldout_tre_mm is not None
    assert res_auto.heldout_tre_mm <= 0.15
    assert np.allclose(res_auto.transform_ios_to_cbct, res_base.transform_ios_to_cbct, atol=1e-3)

    # 2. Tường minh (metal_gray_threshold theo thang xám đã dịch/co)
    explicit_thresh = 3300.0 * scale + offset
    res_explicit = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        vol_aff,
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=COARSE_INIT_REG_CONFIG,
        metal_gray_threshold=explicit_thresh,
    )

    assert_rigid(res_explicit.transform_ios_to_cbct, name="res_explicit")
    assert res_explicit.gate.passed is True
    assert res_explicit.heldout_tre_mm is not None
    assert res_explicit.heldout_tre_mm <= 0.15


def test_landmark_placed_directly_on_metal_crown_still_recovers_transform(tmp_path: Path):
    p = make_ios_cbct_phantom(
        out_dir=tmp_path / "metal_lm",
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=1.0,
        missing_teeth=(6,),
        metal_artifact=True,
        seed=11,
    )
    vol = load_series(p["cbct_dicom_dir"])
    # Thay landmark thứ 2 bằng một điểm nằm trực tiếp trên bề mặt răng kim loại (tooth_id == 1)
    metal_spec = next(s for s in P._ARCH_SPECS if s.tooth_id == 1)
    metal_pt_cbct = P._eval_tooth_surface_point(metal_spec, (0.6, 0.2, 0.7))
    inv_gt = np.linalg.inv(p["gt_transform_ios_to_cbct"])
    metal_pt_ios = apply(inv_gt, metal_pt_cbct)[0]

    fit_cbct = p["fit_landmarks_cbct"].copy()
    fit_ios = p["fit_landmarks_ios"].copy()
    fit_cbct[1] = metal_pt_cbct
    fit_ios[1] = metal_pt_ios

    for thresh in (None, 3500.0):
        res = register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            vol,
            fit_landmarks_ios=fit_ios,
            fit_landmarks_cbct=fit_cbct,
            eval_landmarks_ios=p["eval_landmarks_ios"],
            eval_landmarks_cbct=p["eval_landmarks_cbct"],
            reference_tooth_count=p["tooth_count"],
            config=COARSE_INIT_REG_CONFIG,
            metal_gray_threshold=thresh,
        )
        assert_rigid(res.transform_ios_to_cbct)
        assert res.gate.passed is True
        assert res.heldout_tre_mm is not None and res.heldout_tre_mm <= 0.20


def test_overly_low_metal_threshold_fails_closed_safely(tmp_path: Path):
    p = make_ios_cbct_phantom(out_dir=tmp_path / "low_thresh", noise_sd_mm=0.05, seed=3)
    vol = load_series(p["cbct_dicom_dir"])
    # Ngưỡng thấp hơn cả không khí -> mặt nạ loại toàn bộ volume -> phải fail closed
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        vol,
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
        metal_gray_threshold=-2000.0,
    )
    assert_rigid(res.transform_ios_to_cbct)
    assert res.gate.passed is False
    assert res.surface_rms_mm is None
    assert len(res.gate.failed_gates) >= 1


@pytest.mark.parametrize(
    "bad_thresh",
    [True, False, float("nan"), float("inf"), float("-inf"), "3000"],
)
def test_invalid_metal_gray_threshold_raises_registration_error(bad_thresh):
    p = make_ios_cbct_phantom(seed=1)
    with pytest.raises(RegistrationError):
        register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG,
            metal_gray_threshold=bad_thresh,  # type: ignore[arg-type]
        )


def test_invalid_configs_and_inputs_fail_closed():
    p = make_ios_cbct_phantom(seed=4)
    surf = (p["cbct_surface_vertices"], p["cbct_surface_faces"])

    bad_configs = [
        dataclasses.replace(SYNTH_REG_CONFIG, max_heldout_tre_mm=float("inf")),
        dataclasses.replace(SYNTH_REG_CONFIG, max_heldout_tre_mm=True),  # type: ignore[arg-type]
        dataclasses.replace(SYNTH_REG_CONFIG, max_surface_rms_mm=-0.01),
        dataclasses.replace(SYNTH_REG_CONFIG, min_icp_fitness=0.0),
        dataclasses.replace(SYNTH_REG_CONFIG, min_icp_fitness=1.2),
        dataclasses.replace(SYNTH_REG_CONFIG, max_landmark_drift_mm=-1.0),
        dataclasses.replace(SYNTH_REG_CONFIG, min_landmark_pairs=2),
        dataclasses.replace(SYNTH_REG_CONFIG, min_landmark_pairs=4.0),  # type: ignore[arg-type]
        dataclasses.replace(SYNTH_REG_CONFIG, min_landmark_spread_ratio=0.0),
        dataclasses.replace(SYNTH_REG_CONFIG, min_landmark_spread_ratio=1.5),
        dataclasses.replace(SYNTH_REG_CONFIG, max_scale_deviation=-0.01),
        dataclasses.replace(SYNTH_REG_CONFIG, min_reference_teeth=0),
        dataclasses.replace(SYNTH_REG_CONFIG, min_reference_teeth=4.0),  # type: ignore[arg-type]
    ]
    for cfg in bad_configs:
        with pytest.raises(RegistrationError):
            register_ios_to_cbct(
                p["ios_vertices"],
                p["ios_faces"],
                surf,
                fit_landmarks_ios=p["fit_landmarks_ios"],
                fit_landmarks_cbct=p["fit_landmarks_cbct"],
                config=cfg,
            )

    # Face index out of range / negative / bool
    bad_faces = p["ios_faces"].copy()
    bad_faces[0, 0] = len(p["ios_vertices"])
    with pytest.raises(RegistrationError):
        register_ios_to_cbct(
            p["ios_vertices"],
            bad_faces,
            surf,
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG,
        )

    # reference_tooth_count bool hoặc âm
    for bad_teeth in (True, -1, 4.0):
        with pytest.raises(RegistrationError):
            register_ios_to_cbct(
                p["ios_vertices"],
                p["ios_faces"],
                surf,
                fit_landmarks_ios=p["fit_landmarks_ios"],
                fit_landmarks_cbct=p["fit_landmarks_cbct"],
                reference_tooth_count=bad_teeth,  # type: ignore[arg-type]
                config=SYNTH_REG_CONFIG,
            )

    # Volume ngoài FOV hoặc có NaN trong ROI hoặc affine suy biến
    singular_vol = Volume(
        data=np.zeros((10, 10, 10), dtype=np.float32),
        affine=np.zeros((4, 4), dtype=np.float64),
        spacing=(0.4, 0.4, 0.4),
        series_uid="bad",
    )
    with pytest.raises(RegistrationError):
        register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            singular_vol,
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG,
        )

    far_aff = np.eye(4, dtype=np.float64)
    far_aff[:3, 3] = [500.0, 500.0, 500.0]
    out_of_fov_vol = Volume(
        data=np.zeros((10, 10, 10), dtype=np.float32),
        affine=far_aff,
        spacing=(1.0, 1.0, 1.0),
        series_uid="far",
    )
    with pytest.raises(RegistrationError):
        register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            out_of_fov_vol,
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG,
        )


def test_closed_bite_opposing_arch_does_not_trap_icp():
    """Mô phỏng cắn khít: hàm đối diện cách 1.5 mm với pháp tuyến mặt nhai ngược chiều."""
    p = make_ios_cbct_phantom(
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=1.2,
        missing_teeth=(6,),
        seed=15,
    )
    cbct_v = p["cbct_surface_vertices"]
    cbct_f = p["cbct_surface_faces"]

    # Tạo cung hàm đối diện nằm ngay phía trên (dịch +Z sao cho mặt nhai gần nhau ~1.5 mm)
    z_top = float(cbct_v[:, 2].max())
    z_mid = float(cbct_v[:, 2].mean())
    opp_v = cbct_v.copy()
    opp_v[:, 2] = 2.0 * z_top + 1.5 - opp_v[:, 2]
    # Lật chiều cuốn để pháp tuyến hàm đối diện vẫn hướng RA NGOÀI (ngược chiều với mặt nhai hàm dưới)
    opp_f = cbct_f[:, [0, 2, 1]] + len(cbct_v)
    assert float(opp_v[:, 2].min()) > z_mid

    combined_v = np.vstack((cbct_v, opp_v))
    combined_f = np.vstack((cbct_f, opp_f))

    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (combined_v, combined_f),
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=COARSE_INIT_REG_CONFIG,
    )
    assert_rigid(res.transform_ios_to_cbct)
    assert res.gate.passed is True
    assert res.heldout_tre_mm is not None and res.heldout_tre_mm <= 0.10


def test_oblique_rotated_anisotropic_cbct_volume_recovers_transform():
    """Volume CBCT với trục voxel xoay xiên (oblique affine) và spacing bất đẳng hướng."""
    p = make_ios_cbct_phantom(
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=1.2,
        missing_teeth=(6,),
        seed=21,
    )
    present_ids = set(p["params"]["present_tooth_ids"])
    present_specs = [s for s in P._ARCH_SPECS if s.tooth_id in present_ids]

    rot_vol = Rotation.from_euler("xyz", (18.0, -14.0, 27.0), degrees=True).as_matrix()
    spacing = (0.40, 0.45, 0.50)
    sx, sy, sz = spacing

    # Tính hộp bao trong hệ cục bộ của volume xoay xiên
    pts_rot = p["cbct_surface_vertices"] @ rot_vol
    lo = pts_rot.min(axis=0) - 6.0
    hi = pts_rot.max(axis=0) + 6.0
    ni = int(np.ceil((hi[0] - lo[0]) / sx)) + 1
    nj = int(np.ceil((hi[1] - lo[1]) / sy)) + 1
    nk = int(np.ceil((hi[2] - lo[2]) / sz)) + 1

    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = rot_vol[:, 0] * sx
    affine[:3, 1] = rot_vol[:, 1] * sy
    affine[:3, 2] = rot_vol[:, 2] * sz
    affine[:3, 3] = rot_vol @ lo

    # Raster hóa trực tiếp từng răng vào lưới xoay xiên với thang xám dịch +3500
    data = np.full((nk, nj, ni), 3550.0, dtype=np.float32)  # mô mềm ở 3550
    inv_aff = np.linalg.inv(affine)
    for spec in present_specs:
        rx, ry, rz = spec.semi_axes_mm
        pad = 1.45 * max(rx, ry, rz) + 1.0
        c = spec.center_lps
        corners = np.array(
            [[c[0] + dx, c[1] + dy, c[2] + dz, 1.0] for dx in (-pad, pad) for dy in (-pad, pad) for dz in (-pad, pad)]
        )
        cijk = (inv_aff @ corners.T).T[:, :3]
        i0, i1 = max(0, int(np.floor(cijk[:, 0].min()))), min(ni, int(np.ceil(cijk[:, 0].max())) + 1)
        j0, j1 = max(0, int(np.floor(cijk[:, 1].min()))), min(nj, int(np.ceil(cijk[:, 1].max())) + 1)
        k0, k1 = max(0, int(np.floor(cijk[:, 2].min()))), min(nk, int(np.ceil(cijk[:, 2].max())) + 1)

        kk, jj, ii = np.meshgrid(np.arange(k0, k1), np.arange(j0, j1), np.arange(i0, i1), indexing="ij")
        ijk_flat = np.column_stack((ii.ravel(), jj.ravel(), kk.ravel())).astype(np.float64)
        lps_flat = ijk_flat @ affine[:3, :3].T + affine[:3, 3][None, :]
        loc = (lps_flat - spec.center_lps[None, :]) @ spec.axes_local_to_lps
        q = np.column_stack((loc[:, 0] / rx, loc[:, 1] / ry, loc[:, 2] / rz))
        r = np.linalg.norm(q, axis=1)
        u_dir = q / np.maximum(r[:, None], 1e-12)
        rho = P._tooth_radial_scale(u_dir, spec.cusp_coeffs)
        ray_scale = np.sqrt((rx * u_dir[:, 0]) ** 2 + (ry * u_dir[:, 1]) ** 2 + (rz * u_dir[:, 2]) ** 2)
        radial_diff = (r - rho) * ray_scale
        alpha = np.clip(0.5 - 0.5 * radial_diff / 0.40, 0.0, 1.0).astype(np.float32)
        vals = (3550.0 + alpha * 2450.0).reshape(kk.shape)
        sub = data[k0:k1, j0:j1, i0:i1]
        data[k0:k1, j0:j1, i0:i1] = np.maximum(sub, vals)

    vol = Volume(data=data, affine=affine, spacing=spacing, series_uid="oblique-synth")
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        vol,
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=COARSE_INIT_REG_CONFIG,
    )
    assert_rigid(res.transform_ios_to_cbct)
    assert res.gate.passed is True
    assert res.heldout_tre_mm is not None and res.heldout_tre_mm <= 0.15


def test_volume_roi_cropping_ignores_far_outside_nans_and_bounds_memory(tmp_path: Path):
    """Kiểm chứng cắt ROI trước khi xử lý: không chạm/cấp phát mảng float toàn volume lớn."""
    p = make_ios_cbct_phantom(out_dir=tmp_path / "roi_base", noise_sd_mm=0.05, seed=7)
    vol_small = load_series(p["cbct_dicom_dir"])

    # Đặt cung răng vào một volume lớn hơn nhiều (mô phỏng đầu CBCT lớn):
    # - Đệm không khí sạch ~20 mm quanh cung răng (trùm qua biên ROI 12 mm)
    # - Ngoài vùng đệm (>20 mm) đặt NaN để chứng minh thuật toán KHÔNG chạm/quét ngoài ROI
    pad_k, pad_j, pad_i = 110, 140, 140
    air_k, air_j, air_i = 55, 60, 60  # ~21-22 mm đệm sạch
    nk, nj, ni = vol_small.data.shape
    big_shape = (nk + 2 * pad_k, nj + 2 * pad_j, ni + 2 * pad_i)
    big_data = np.full(big_shape, np.nan, dtype=np.float32)
    big_data[
        pad_k - air_k : pad_k + nk + air_k,
        pad_j - air_j : pad_j + nj + air_j,
        pad_i - air_i : pad_i + ni + air_i,
    ] = P.AIR_INTENSITY
    big_data[pad_k : pad_k + nk, pad_j : pad_j + nj, pad_i : pad_i + ni] = vol_small.data

    big_affine = vol_small.affine.copy()
    shift_ijk = np.array([-float(pad_i), -float(pad_j), -float(pad_k), 1.0], dtype=np.float64)
    big_affine[:3, 3] = (vol_small.affine @ shift_ijk)[:3]
    big_vol = Volume(data=big_data, affine=big_affine, spacing=vol_small.spacing, series_uid="big-roi")

    tracemalloc.start()
    try:
        res = register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            big_vol,
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            eval_landmarks_ios=p["eval_landmarks_ios"],
            eval_landmarks_cbct=p["eval_landmarks_cbct"],
            reference_tooth_count=p["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert_rigid(res.transform_ios_to_cbct)
    assert res.gate.passed is True
    assert res.heldout_tre_mm is not None and res.heldout_tre_mm <= 0.15
    # Toàn volume float32 là ~145 MB; nhờ cắt ROI, bộ nhớ đỉnh Python+NumPy chỉ ở mức vài chục MB
    full_vol_bytes = big_data.nbytes
    assert peak_bytes < full_vol_bytes

    # Ngược lại, nếu đặt NaN NGAY TRONG vùng ROI thì phải fail closed bằng RegistrationError
    bad_inside = vol_small.data.copy()
    bad_inside[nk // 2, nj // 2, ni // 2] = np.nan
    bad_vol = Volume(data=bad_inside, affine=vol_small.affine.copy(), spacing=vol_small.spacing, series_uid="nan-in")
    with pytest.raises(RegistrationError):
        register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            bad_vol,
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG,
        )


def test_single_gross_outlier_landmark_trimmed_by_loo_and_refined_by_icp():
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, missing_teeth=(6,), seed=12)
    fit_ios = p["fit_landmarks_ios"].copy()
    # Bơm 1 ngoại lai 8 mm vuông góc cung răng (không làm lệch scale quá mức cấu hình thô)
    fit_ios[0] = fit_ios[0] + np.array([0.0, 0.0, 8.0])
    cfg = dataclasses.replace(COARSE_INIT_REG_CONFIG, max_scale_deviation=0.15)
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=fit_ios,
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=cfg,
    )
    assert_rigid(res.transform_ios_to_cbct)
    assert res.gate.passed is True
    assert res.heldout_tre_mm is not None and res.heldout_tre_mm <= 0.05
    gt = p["gt_transform_ios_to_cbct"]
    assert _rotation_error_deg(res.transform_ios_to_cbct[:3, :3], gt[:3, :3]) <= 0.2


def test_extra_gingiva_vertices_on_ios_still_passes():
    """Thêm ~40% đỉnh lợi nhân tạo trên IOS không có đối ứng trên CBCT."""
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=1.0, missing_teeth=(6,), seed=19)
    # Tạo một dải lưới lợi phẳng nằm dưới cổ răng trong hệ CBCT rồi đưa về hệ IOS
    inv_gt = np.linalg.inv(p["gt_transform_ios_to_cbct"])
    gx = np.linspace(-30.0, 30.0, 30)
    gy = np.linspace(-25.0, 15.0, 20)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    gingiva_cbct = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, -28.0)))
    gingiva_ios = apply(inv_gt, gingiva_cbct)

    g_faces = []
    ny = len(gy)
    for ix in range(len(gx) - 1):
        for iy in range(ny - 1):
            a = ix * ny + iy
            b = (ix + 1) * ny + iy
            c = (ix + 1) * ny + (iy + 1)
            d = ix * ny + (iy + 1)
            g_faces.append([a, b, c])
            g_faces.append([a, c, d])
    g_faces_arr = np.asarray(g_faces, dtype=np.int64) + len(p["ios_vertices"])

    ios_v = np.vstack((p["ios_vertices"], gingiva_ios))
    ios_f = np.vstack((p["ios_faces"], g_faces_arr))

    res = register_ios_to_cbct(
        ios_v,
        ios_f,
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=COARSE_INIT_REG_CONFIG,
    )
    assert_rigid(res.transform_ios_to_cbct)
    assert res.gate.passed is True
    assert res.icp_fitness is not None and 0.50 <= res.icp_fitness <= 0.85
    assert res.heldout_tre_mm is not None and res.heldout_tre_mm <= 0.10


def test_too_few_and_collapsed_landmarks_fail_closed_with_rigid_output():
    p = make_ios_cbct_phantom(seed=5)
    surf = (p["cbct_surface_vertices"], p["cbct_surface_faces"])

    for k in (1, 2, 3):
        res = register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            surf,
            fit_landmarks_ios=p["fit_landmarks_ios"][:k],
            fit_landmarks_cbct=p["fit_landmarks_cbct"][:k],
            config=SYNTH_REG_CONFIG,
        )
        assert_rigid(res.transform_ios_to_cbct)
        assert res.gate.passed is False
        assert "landmark_pairs" in res.gate.failed_gates

    collapsed = np.zeros((4, 3), dtype=np.float64)
    res_col = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        surf,
        fit_landmarks_ios=collapsed,
        fit_landmarks_cbct=p["fit_landmarks_cbct"][:4],
        config=SYNTH_REG_CONFIG,
    )
    assert_rigid(res_col.transform_ios_to_cbct)
    assert res_col.gate.passed is False
    assert len(res_col.gate.failed_gates) >= 1


def test_evaluate_registration_gates_strict_edge_cases():
    # require_heldout_tre=False cho phép heldout_tre_mm=None
    kw = _passing_gate_kwargs()
    kw["require_heldout_tre"] = False
    kw["heldout_tre_mm"] = None
    assert evaluate_registration_gates(**kw).passed is True

    # Nhưng nếu heldout_tre_mm là NaN hoặc âm thì kể cả require_heldout_tre=False vẫn phải fail
    for bad_tre in (float("nan"), -0.01):
        kw_bad = dict(kw, heldout_tre_mm=bad_tre)
        rep = evaluate_registration_gates(**kw_bad)
        assert rep.passed is False
        assert "heldout_tre_mm" in rep.failed_gates

    # Giá trị ngoài miền hợp lệ hoặc bool cho các metric số phải fail closed
    for field, val in (
        ("det_rotation", True),
        ("landmark_pairs", True),
        ("landmark_pairs", 6.0),
        ("icp_fitness", 1.05),
        ("icp_fitness", -0.01),
        ("surface_rms_mm", -0.01),
        ("landmark_drift_mm", -0.01),
        ("landmark_spread_ratio", 1.2),
        ("icp_converged", 1),
    ):
        kw_case = _passing_gate_kwargs()
        kw_case[field] = val
        rep = evaluate_registration_gates(**kw_case)
        assert rep.passed is False, f"{field}={val!r} phải fail gate"

    # require_heldout_tre không phải bool -> RegistrationError
    kw_err = _passing_gate_kwargs()
    kw_err["require_heldout_tre"] = 1  # type: ignore[assignment]
    with pytest.raises(RegistrationError):
        evaluate_registration_gates(**kw_err)


def test_reg_module_has_no_hardcoded_3000_and_parses_under_py39():
    reg_path = Path(__file__).resolve().parent.parent / "ivn" / "reg.py"
    source = reg_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(reg_path), feature_version=(3, 9))

    # Không có hằng số số học 3000 (ngưỡng kim loại HU hardcode) trong code
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            assert node.value != 3000 and node.value != 3000.0


# ---------------------------------------------------------------------------
# Regression tests for WP A3-08F (1-tooth coverage, coplanar mirror, 3D aniso scale)
# ---------------------------------------------------------------------------


def test_single_tooth_crop_without_tooth_count_fails_target_coverage_gate():
    """IOS chỉ gồm 1 răng (reference_tooth_count=None) phải fail closed qua target_coverage_ratio."""
    p_full = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.10, missing_teeth=(), seed=0)
    n_per_v = len(p_full["ios_vertices"]) // 12
    n_per_f = len(p_full["ios_faces"]) // 12
    sub_v = p_full["ios_vertices"][:n_per_v].copy()
    sub_f = p_full["ios_faces"][:n_per_f].copy()
    p_sub = make_ios_cbct_phantom(
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=0.10,
        missing_teeth=tuple(range(1, 12)),
        seed=0,
    )
    loose_cfg = dataclasses.replace(
        SYNTH_REG_CONFIG,
        max_surface_rms_mm=2.0,
        max_landmark_drift_mm=10.0,
        min_icp_fitness=0.10,
        max_scale_deviation=0.50,
    )
    for cfg in (SYNTH_REG_CONFIG, loose_cfg):
        res = register_ios_to_cbct(
            sub_v,
            sub_f,
            (p_full["cbct_surface_vertices"], p_full["cbct_surface_faces"]),
            fit_landmarks_ios=p_sub["fit_landmarks_ios"],
            fit_landmarks_cbct=p_sub["fit_landmarks_cbct"],
            reference_tooth_count=None,
            config=cfg,
        )
        assert_rigid(res.transform_ios_to_cbct)
        assert res.gate.passed is False
        assert "target_coverage_ratio" in res.gate.failed_gates
        cov = res.gate.metrics.get("target_coverage_ratio")
        assert isinstance(cov, float) and cov < cfg.min_landmark_spread_ratio


def test_tightly_clustered_landmarks_on_single_tooth_fail_relative_spread_gate():
    """Full IOS nhưng 4 landmark gom cục trên 1 răng (<10% bán kính cung) phải fail landmark_spread_ratio."""
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, missing_teeth=(), seed=4)
    n_per_v = len(p["cbct_surface_vertices"]) // 12
    tooth0_cbct = p["cbct_surface_vertices"][:n_per_v]
    c0 = tooth0_cbct.mean(axis=0)
    # 4 mốc tạo hình vuông 2 mm x 2 mm trên răng 0 -> tỷ số nội tại σ2/σ1 = 1.0 nhưng rất hẹp so với cung
    lm_cbct = np.array(
        [
            c0 + [1.0, 1.0, 0.0],
            c0 + [-1.0, 1.0, 0.0],
            c0 + [-1.0, -1.0, 0.0],
            c0 + [1.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    inv_gt = np.linalg.inv(p["gt_transform_ios_to_cbct"])
    lm_ios = apply(inv_gt, lm_cbct)

    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=lm_ios,
        fit_landmarks_cbct=lm_cbct,
        config=SYNTH_REG_CONFIG,
    )
    assert_rigid(res.transform_ios_to_cbct)
    assert res.gate.passed is False
    assert "landmark_spread_ratio" in res.gate.failed_gates
    ext_ratio = res.gate.metrics.get("landmark_target_extent_ratio")
    assert isinstance(ext_ratio, float) and ext_ratio < SYNTH_REG_CONFIG.min_landmark_spread_ratio


def test_partial_4_tooth_anterior_and_posterior_arches_still_pass():
    """Cung từng phần hợp lệ 4 răng (phía trước và phía sau) vẫn phải đạt cổng với TRE thấp."""
    p_full = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.25, missing_teeth=(), seed=0)
    n_per_v = len(p_full["ios_vertices"]) // 12
    n_per_f = len(p_full["ios_faces"]) // 12
    for start in (0, 4, 8):
        keep = set(range(start, start + 4))
        missing = tuple(t for t in range(12) if t not in keep)
        sub_v = p_full["ios_vertices"][start * n_per_v : (start + 4) * n_per_v].copy()
        sub_f = p_full["ios_faces"][start * n_per_f : (start + 4) * n_per_f].copy() - start * n_per_v
        p_sub = make_ios_cbct_phantom(
            noise_sd_mm=0.05, landmark_noise_sd_mm=0.25, missing_teeth=missing, seed=0
        )
        res = register_ios_to_cbct(
            sub_v,
            sub_f,
            (p_full["cbct_surface_vertices"], p_full["cbct_surface_faces"]),
            fit_landmarks_ios=p_sub["fit_landmarks_ios"],
            fit_landmarks_cbct=p_sub["fit_landmarks_cbct"],
            reference_tooth_count=4,
            config=SYNTH_REG_CONFIG,
        )
        assert_rigid(res.transform_ios_to_cbct)
        assert res.gate.passed is True
        true_tre = _rms_tre(apply(res.transform_ios_to_cbct, p_full["eval_landmarks_ios"]), p_full["eval_landmarks_cbct"])
        assert true_tre <= 0.15


def test_evaluate_registration_gates_target_coverage_ratio_fail_closed():
    """evaluate_registration_gates phải fail closed khi target_coverage_ratio thấp hoặc phi hợp lệ."""
    for bad_cov in (0.05, -0.01, 1.2, float("nan"), float("inf"), True):
        kw = _passing_gate_kwargs()
        kw["target_coverage_ratio"] = bad_cov
        rep = evaluate_registration_gates(**kw)
        assert rep.passed is False, f"target_coverage_ratio={bad_cov!r} phải fail"
        assert "target_coverage_ratio" in rep.failed_gates

    kw_ok = _passing_gate_kwargs()
    kw_ok["target_coverage_ratio"] = 0.35
    rep_ok = evaluate_registration_gates(**kw_ok)
    assert rep_ok.passed is True
    assert rep_ok.metrics["target_coverage_ratio"] == pytest.approx(0.35)


@pytest.mark.parametrize("flip_faces", [False, True])
def test_coplanar_landmarks_with_reflected_ios_fails_chirality_and_valid_coplanar_passes(flip_faces: bool):
    """IOS phản chiếu gương + landmark đồng phẳng phải ra det=-1; IOS hợp lệ + landmark đồng phẳng vẫn pass."""
    cbct_copl = np.array(
        [[-20.0, -10.0, -15.0], [20.0, -10.0, -15.0], [15.0, 12.0, -15.0], [-15.0, 12.0, -15.0]],
        dtype=np.float64,
    )
    loose_cfg = dataclasses.replace(
        SYNTH_REG_CONFIG,
        max_surface_rms_mm=2.0,
        max_landmark_drift_mm=10.0,
        min_icp_fitness=0.10,
        max_scale_deviation=0.50,
    )

    p_ref = make_ios_cbct_phantom(reflect=True, noise_sd_mm=0.05, landmark_noise_sd_mm=0.0, seed=5)
    inv_gt_ref = np.linalg.inv(p_ref["gt_transform_ios_to_cbct"])
    ios_copl_ref = apply(inv_gt_ref, cbct_copl) * np.array([-1.0, 1.0, 1.0], dtype=np.float64)
    faces_ref = p_ref["ios_faces"][:, [0, 2, 1]] if flip_faces else p_ref["ios_faces"]

    res_ref = register_ios_to_cbct(
        p_ref["ios_vertices"],
        faces_ref,
        (p_ref["cbct_surface_vertices"], p_ref["cbct_surface_faces"]),
        fit_landmarks_ios=ios_copl_ref,
        fit_landmarks_cbct=cbct_copl,
        reference_tooth_count=p_ref["tooth_count"],
        config=loose_cfg,
    )
    assert_rigid(res_ref.transform_ios_to_cbct)
    assert res_ref.gate.passed is False
    assert res_ref.det_rotation < -0.99
    assert "det_rotation" in res_ref.gate.failed_gates

    # Trường hợp KHÔNG phản chiếu với đúng cùng 4 mốc đồng phẳng vẫn phải PASS và TRE < 0.10 mm
    if not flip_faces:
        p_ok = make_ios_cbct_phantom(reflect=False, noise_sd_mm=0.05, landmark_noise_sd_mm=0.0, seed=5)
        ios_copl_ok = apply(np.linalg.inv(p_ok["gt_transform_ios_to_cbct"]), cbct_copl)
        res_ok = register_ios_to_cbct(
            p_ok["ios_vertices"],
            p_ok["ios_faces"],
            (p_ok["cbct_surface_vertices"], p_ok["cbct_surface_faces"]),
            fit_landmarks_ios=ios_copl_ok,
            fit_landmarks_cbct=cbct_copl,
            eval_landmarks_ios=p_ok["eval_landmarks_ios"],
            eval_landmarks_cbct=p_ok["eval_landmarks_cbct"],
            reference_tooth_count=p_ok["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
        assert_rigid(res_ok.transform_ios_to_cbct)
        assert res_ok.gate.passed is True
        assert res_ok.det_rotation == pytest.approx(1.0, abs=1e-4)
        assert res_ok.heldout_tre_mm is not None and res_ok.heldout_tre_mm <= 0.10


@pytest.mark.parametrize(
    "aniso_name,transform_3x3",
    [
        ("xy_1.03_0.97", np.diag([1.03, 0.97, 1.0])),
        ("xy_0.97_1.03", np.diag([0.97, 1.03, 1.0])),
        ("yz_1.0_1.03_0.97", np.diag([1.0, 1.03, 0.97])),
        ("xz_1.03_1.0_0.97", np.diag([1.03, 1.0, 0.97])),
        (
            "rot45_shear_1.03_0.97",
            Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
            @ np.diag([1.03, 0.97, 1.0])
            @ Rotation.from_euler("z", -45.0, degrees=True).as_matrix(),
        ),
    ],
)
def test_anisotropic_3d_scale_variants_fail_scale_deviation_gate(
    aniso_name: str,
    transform_3x3: np.ndarray,
):
    """Co giãn dị hướng 3 trục và kéo cắt xoay 45° phải bị chặn bởi cổng scale_deviation."""
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.05, missing_teeth=(6,), seed=0)
    ios_v = p["ios_vertices"] @ transform_3x3.T
    fit_ios = p["fit_landmarks_ios"] @ transform_3x3.T

    res = register_ios_to_cbct(
        ios_v,
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=fit_ios,
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )
    assert_rigid(res.transform_ios_to_cbct, name=aniso_name)
    assert res.gate.passed is False, f"{aniso_name} không được phép lọt qua cổng"
    assert "scale_deviation" in res.gate.failed_gates
    aniso_dev = res.gate.metrics.get("anisotropic_scale_deviation")
    assert isinstance(aniso_dev, float)
    assert aniso_dev == pytest.approx(1.0 / 0.97 - 1.0, abs=0.005)


# ---------------------------------------------------------------------------
# Regression tests for A3-08FR review findings (DICOM 1-tooth, DICOM/noisy chirality, polar shear)
# ---------------------------------------------------------------------------


def test_dicom_volume_single_tooth_crop_fails_closed_while_4_tooth_partial_passes(tmp_path: Path):
    """Finding 1: Trên CBCT Volume (DICOM), cắt 1 răng (kể cả răng cối lớn) phải fail closed; 4 răng vẫn pass."""
    p_full = make_ios_cbct_phantom(
        out_dir=tmp_path / "dicom_cov",
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=0.10,
        missing_teeth=(),
        seed=0,
    )
    vol = load_series(p_full["cbct_dicom_dir"])
    n_per_v = len(p_full["ios_vertices"]) // 12
    n_per_f = len(p_full["ios_faces"]) // 12
    loose_cfg = dataclasses.replace(
        SYNTH_REG_CONFIG,
        max_surface_rms_mm=2.0,
        max_landmark_drift_mm=10.0,
        min_icp_fitness=0.10,
        max_scale_deviation=0.50,
    )

    # 1-tooth crops across molar & anterior teeth (0, 1, 4, 10) must fail closed even under LOOSE config
    for tid in (0, 1, 4, 10):
        sub_v = p_full["ios_vertices"][tid * n_per_v : (tid + 1) * n_per_v].copy()
        sub_f = p_full["ios_faces"][tid * n_per_f : (tid + 1) * n_per_f].copy() - tid * n_per_v
        missing = tuple(t for t in range(12) if t != tid)
        p_sub = make_ios_cbct_phantom(
            noise_sd_mm=0.05,
            landmark_noise_sd_mm=0.10,
            missing_teeth=missing,
            seed=0,
        )
        for cfg in (SYNTH_REG_CONFIG, loose_cfg):
            res = register_ios_to_cbct(
                sub_v,
                sub_f,
                vol,
                fit_landmarks_ios=p_sub["fit_landmarks_ios"],
                fit_landmarks_cbct=p_sub["fit_landmarks_cbct"],
                reference_tooth_count=None,
                config=cfg,
            )
            assert_rigid(res.transform_ios_to_cbct, name=f"dicom_1t_{tid}")
            assert res.gate.passed is False, f"DICOM 1-tooth {tid} unexpectedly passed"
            assert "target_coverage_ratio" in res.gate.failed_gates
            cov = res.gate.metrics.get("target_coverage_ratio")
            assert isinstance(cov, float) and cov < cfg.min_landmark_spread_ratio

    # Valid 4-tooth partial arches (posterior [0..3] & anterior [4..7]) on DICOM must STILL pass
    for start in (0, 4):
        keep = set(range(start, start + 4))
        missing = tuple(t for t in range(12) if t not in keep)
        sub_v = p_full["ios_vertices"][start * n_per_v : (start + 4) * n_per_v].copy()
        sub_f = p_full["ios_faces"][start * n_per_f : (start + 4) * n_per_f].copy() - start * n_per_v
        p_sub = make_ios_cbct_phantom(
            noise_sd_mm=0.05,
            landmark_noise_sd_mm=0.25,
            missing_teeth=missing,
            seed=0,
        )
        res = register_ios_to_cbct(
            sub_v,
            sub_f,
            vol,
            fit_landmarks_ios=p_sub["fit_landmarks_ios"],
            fit_landmarks_cbct=p_sub["fit_landmarks_cbct"],
            reference_tooth_count=4,
            config=SYNTH_REG_CONFIG,
        )
        assert_rigid(res.transform_ios_to_cbct, name=f"dicom_4t_{start}")
        assert res.gate.passed is True, f"DICOM 4-tooth [{start}..{start + 3}] failed: {res.gate.failed_gates}"
        true_tre = _rms_tre(apply(res.transform_ios_to_cbct, p_full["eval_landmarks_ios"]), p_full["eval_landmarks_cbct"])
        assert true_tre <= 0.25


def test_coplanar_mirror_fails_chirality_on_dicom_volume_and_noisy_mesh(tmp_path: Path):
    """Finding 2: Gương đồng phẳng trên CBCT Volume (DICOM, sạch & nhiễu 0.25mm) và lưới nhiễu 0.35mm phải ra det=-1."""
    cbct_copl = np.array(
        [[-20.0, -10.0, -15.0], [20.0, -10.0, -15.0], [15.0, 12.0, -15.0], [-15.0, 12.0, -15.0]],
        dtype=np.float64,
    )
    loose_cfg = dataclasses.replace(
        SYNTH_REG_CONFIG,
        max_surface_rms_mm=2.0,
        max_landmark_drift_mm=10.0,
        min_icp_fitness=0.10,
        max_scale_deviation=0.50,
    )

    # 1. Noisy mesh mirror (sigma=0.35 mm > old 0.30 mm cap)
    p_mesh = make_ios_cbct_phantom(reflect=True, noise_sd_mm=0.35, landmark_noise_sd_mm=0.0, seed=3)
    ios_copl_mesh = apply(np.linalg.inv(p_mesh["gt_transform_ios_to_cbct"]), cbct_copl) * np.array([-1.0, 1.0, 1.0])
    res_mesh = register_ios_to_cbct(
        p_mesh["ios_vertices"],
        p_mesh["ios_faces"],
        (p_mesh["cbct_surface_vertices"], p_mesh["cbct_surface_faces"]),
        fit_landmarks_ios=ios_copl_mesh,
        fit_landmarks_cbct=cbct_copl,
        reference_tooth_count=p_mesh["tooth_count"],
        config=loose_cfg,
    )
    assert_rigid(res_mesh.transform_ios_to_cbct, name="noisy_mesh_mirror")
    assert res_mesh.gate.passed is False
    assert res_mesh.det_rotation < -0.99
    assert "det_rotation" in res_mesh.gate.failed_gates

    # 2. CBCT Volume (DICOM) mirror: both raw copl_4 and settled-coplanar at sigma=0.05 & 0.25 mm
    p_vol_base = make_ios_cbct_phantom(
        out_dir=tmp_path / "dicom_mirror",
        reflect=True,
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=0.0,
        seed=3,
    )
    vol = load_series(p_vol_base["cbct_dicom_dir"])
    # The original two posterior probes (±15, 12) are in soft tissue, ~9 mm
    # from this phantom's crowns. They must fail before chirality can be tested.
    off = register_ios_to_cbct(
        p_vol_base["ios_vertices"], p_vol_base["ios_faces"], vol,
        fit_landmarks_ios=ios_copl_mesh, fit_landmarks_cbct=cbct_copl, config=loose_cfg,
    )
    assert not off.gate.passed and "landmark_pairs" in off.gate.failed_gates
    assert [s.reason for s in off.enamel_support[2:]] == ["soft_tissue", "soft_tissue"]
    # Keep z=-15 and sample the four crown surfaces on that same plane.
    cbct_copl = np.array([[-19.7, -8.4, -15.], [20.3, -11.5, -15.],
                         [24.3, 10.7, -15.], [-23.8, 8., -15.]])
    for sigma in (0.05, 0.25):
        pm = make_ios_cbct_phantom(reflect=True, noise_sd_mm=sigma, landmark_noise_sd_mm=0.0, seed=3)
        ios_copl_raw = apply(np.linalg.inv(pm["gt_transform_ios_to_cbct"]), cbct_copl) * np.array([-1.0, 1.0, 1.0])
        res_raw = register_ios_to_cbct(
            pm["ios_vertices"],
            pm["ios_faces"],
            vol,
            fit_landmarks_ios=ios_copl_raw,
            fit_landmarks_cbct=cbct_copl,
            reference_tooth_count=pm["tooth_count"],
            config=loose_cfg,
        )
        assert_rigid(res_raw.transform_ios_to_cbct, name=f"dicom_mirror_raw_{sigma}")
        assert res_raw.gate.passed is False
        assert res_raw.det_rotation < -0.99
        assert "det_rotation" in res_raw.gate.failed_gates

        # Settled-coplanar landmarks placed at the proper-ICP pose
        ios_copl_settled = apply(np.linalg.inv(res_raw.transform_ios_to_cbct), cbct_copl)
        res_settled = register_ios_to_cbct(
            pm["ios_vertices"],
            pm["ios_faces"],
            vol,
            fit_landmarks_ios=ios_copl_settled,
            fit_landmarks_cbct=cbct_copl,
            reference_tooth_count=pm["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
        assert_rigid(res_settled.transform_ios_to_cbct, name=f"dicom_mirror_settled_{sigma}")
        assert res_settled.gate.passed is False
        assert res_settled.det_rotation < -0.99
        assert "det_rotation" in res_settled.gate.failed_gates

    # 3. Valid non-mirrored noisy coplanar (sigma=0.20 mm) on mesh & DICOM must NOT false-reject chirality
    p_valid = make_ios_cbct_phantom(reflect=False, noise_sd_mm=0.20, landmark_noise_sd_mm=0.0, seed=3)
    ios_copl_ok = apply(np.linalg.inv(p_valid["gt_transform_ios_to_cbct"]), cbct_copl)
    for tag, target in (
        ("mesh", (p_valid["cbct_surface_vertices"], p_valid["cbct_surface_faces"])),
        ("dicom", vol),
    ):
        res_ok = register_ios_to_cbct(
            p_valid["ios_vertices"],
            p_valid["ios_faces"],
            target,
            fit_landmarks_ios=ios_copl_ok,
            fit_landmarks_cbct=cbct_copl,
            eval_landmarks_ios=p_valid["eval_landmarks_ios"],
            eval_landmarks_cbct=p_valid["eval_landmarks_cbct"],
            reference_tooth_count=p_valid["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
        assert_rigid(res_ok.transform_ios_to_cbct, name=f"valid_copl_{tag}")
        assert res_ok.det_rotation == pytest.approx(1.0, abs=1e-4)
        assert "det_rotation" not in res_ok.gate.failed_gates
        assert res_ok.heldout_tre_mm is not None and res_ok.heldout_tre_mm <= 0.25


def test_partial_4_tooth_anisotropic_scale_and_full_arch_xz_shears_fail_closed(tmp_path: Path):
    """Finding 3: Co giãn dị hướng trên 4 răng & trượt cắt XZ/YZ trên toàn cung phải fail scale_deviation; DICOM hợp lệ vẫn pass."""
    # 1. Full-arch XZ / YZ shears (0.06 and 0.15)
    p0 = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=0.05, missing_teeth=(6,), seed=0)
    surf0 = (p0["cbct_surface_vertices"], p0["cbct_surface_faces"])
    shears = (
        ("shear_zx_0.15", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.15, 0.0, 1.0]], dtype=np.float64)),
        ("shear_xz_0.06", np.array([[1.0, 0.0, 0.06], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)),
        ("shear_yz_0.06", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.06], [0.0, 0.0, 1.0]], dtype=np.float64)),
    )
    for name, m_sh in shears:
        res = register_ios_to_cbct(
            p0["ios_vertices"] @ m_sh.T,
            p0["ios_faces"],
            surf0,
            fit_landmarks_ios=p0["fit_landmarks_ios"] @ m_sh.T,
            fit_landmarks_cbct=p0["fit_landmarks_cbct"],
            reference_tooth_count=p0["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
        assert_rigid(res.transform_ios_to_cbct, name=name)
        assert res.gate.passed is False, f"{name} unexpectedly passed"
        assert "scale_deviation" in res.gate.failed_gates

    # 2. 4-tooth partial arch + axis-aligned and rotated-45° anisotropic scale
    p_full = make_ios_cbct_phantom(
        out_dir=tmp_path / "dicom_polar",
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=0.10,
        missing_teeth=(),
        seed=0,
    )
    n_per_v = len(p_full["ios_vertices"]) // 12
    n_per_f = len(p_full["ios_faces"]) // 12
    sub_v4 = p_full["ios_vertices"][: 4 * n_per_v].copy()
    sub_f4 = p_full["ios_faces"][: 4 * n_per_f].copy()
    p_s4 = make_ios_cbct_phantom(
        noise_sd_mm=0.05,
        landmark_noise_sd_mm=0.10,
        missing_teeth=tuple(range(4, 12)),
        seed=0,
    )
    r45 = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
    for name, m_def in (
        ("4t_aniso_xy", np.diag([1.03, 0.97, 1.0])),
        ("4t_rot45_aniso", r45 @ np.diag([1.03, 0.97, 1.0]) @ r45.T),
    ):
        res = register_ios_to_cbct(
            sub_v4 @ m_def.T,
            sub_f4,
            (p_full["cbct_surface_vertices"], p_full["cbct_surface_faces"]),
            fit_landmarks_ios=p_s4["fit_landmarks_ios"] @ m_def.T,
            fit_landmarks_cbct=p_s4["fit_landmarks_cbct"],
            reference_tooth_count=4,
            config=SYNTH_REG_CONFIG,
        )
        assert_rigid(res.transform_ios_to_cbct, name=name)
        assert res.gate.passed is False, f"{name} unexpectedly passed"
        assert "scale_deviation" in res.gate.failed_gates

    # 3. Valid DICOM full arch and 4-tooth partial arch must pass with low anisotropic_scale_deviation
    vol = load_series(p_full["cbct_dicom_dir"])
    res_df = register_ios_to_cbct(
        p_full["ios_vertices"],
        p_full["ios_faces"],
        vol,
        fit_landmarks_ios=p_full["fit_landmarks_ios"],
        fit_landmarks_cbct=p_full["fit_landmarks_cbct"],
        reference_tooth_count=12,
        config=SYNTH_REG_CONFIG,
    )
    assert res_df.gate.passed is True
    dev_df = res_df.gate.metrics.get("anisotropic_scale_deviation")
    assert isinstance(dev_df, float) and dev_df < 0.005

    res_d4 = register_ios_to_cbct(
        sub_v4,
        sub_f4,
        vol,
        fit_landmarks_ios=p_s4["fit_landmarks_ios"],
        fit_landmarks_cbct=p_s4["fit_landmarks_cbct"],
        reference_tooth_count=4,
        config=SYNTH_REG_CONFIG,
    )
    assert res_d4.gate.passed is True
    dev_d4 = res_d4.gate.metrics.get("anisotropic_scale_deviation")
    assert isinstance(dev_d4, float) and dev_d4 < 0.005
