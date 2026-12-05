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
