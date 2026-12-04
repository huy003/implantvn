"""Contract WP-07 / A3-02 (Carbon viết; A3-03 không tự sửa assertion hay nới gate).

Mọi số liệu và hình học trong file này là 100% SYNTHETIC (không phải ca bệnh nhân).
Các hằng số ``THAM_SO_MO_*`` dưới đây chỉ là tham số kiểm thử synthetic cho contract
test — KHÔNG phải ngưỡng lâm sàng thật (chờ bác sĩ và Technical Lead chốt).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn.frames import apply, assert_rigid
from ivn.geom.dicom_io import load_series
from ivn.geom.phantom_ios import _compute_vertex_normals, make_ios_cbct_phantom
from ivn.mesh_qc import check_mesh, check_units
from ivn.reg import (
    GateReport,
    RegistrationConfig,
    RegistrationError,
    RegistrationResult,
    evaluate_registration_gates,
    register_ios_to_cbct,
)

# ---------------------------------------------------------------------------
# THAM_SO_MO: tham số synthetic CHỈ dùng cho contract test (KHÔNG phải ngưỡng lâm sàng).
# Ngưỡng lâm sàng thật do bác sĩ / Technical Lead phê duyệt từ config ca bệnh.
# ---------------------------------------------------------------------------
THAM_SO_MO_MAX_TRE_MM = 0.50
THAM_SO_MO_MAX_SURFACE_RMS_MM = 0.50
THAM_SO_MO_MIN_ICP_FITNESS = 0.40
THAM_SO_MO_MAX_LANDMARK_DRIFT_MM = 0.50
THAM_SO_MO_MIN_LANDMARK_PAIRS = 4
THAM_SO_MO_MIN_LANDMARK_SPREAD_RATIO = 0.10
THAM_SO_MO_MAX_SCALE_DEVIATION = 0.02
THAM_SO_MO_MIN_REFERENCE_TEETH = 4

SYNTH_REG_CONFIG = RegistrationConfig(
    max_heldout_tre_mm=THAM_SO_MO_MAX_TRE_MM,
    max_surface_rms_mm=THAM_SO_MO_MAX_SURFACE_RMS_MM,
    min_icp_fitness=THAM_SO_MO_MIN_ICP_FITNESS,
    max_landmark_drift_mm=THAM_SO_MO_MAX_LANDMARK_DRIFT_MM,
    min_landmark_pairs=THAM_SO_MO_MIN_LANDMARK_PAIRS,
    min_landmark_spread_ratio=THAM_SO_MO_MIN_LANDMARK_SPREAD_RATIO,
    max_scale_deviation=THAM_SO_MO_MAX_SCALE_DEVIATION,
    min_reference_teeth=THAM_SO_MO_MIN_REFERENCE_TEETH,
)

_XFAIL_A3_03 = pytest.mark.xfail(
    strict=True,
    reason="WP A3-03 (ivn/reg.py) not implemented yet",
    raises=NotImplementedError,
)


def _unconstrained_orthogonal_det(src: np.ndarray, dst: np.ndarray) -> float:
    """Tính det(R) từ SVD Procrustes không ràng buộc det=+1 để kiểm tra chirality."""
    src_c = src - src.mean(axis=0, keepdims=True)
    dst_c = dst - dst.mean(axis=0, keepdims=True)
    cov = src_c.T @ dst_c
    u, _, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    return float(np.linalg.det(r))


def _signed_mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _rms_tre(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((pred - target) ** 2, axis=1))))


def _rotation_error_deg(r_est: np.ndarray, r_gt: np.ndarray) -> float:
    rel = Rotation.from_matrix(r_est @ r_gt.T)
    return float(np.degrees(rel.magnitude()))


# ===========================================================================
# Phần 1: Unit test (NON-XFAIL) xác minh phantom_ios.py & khung hợp đồng reg.py
# ===========================================================================


def test_phantom_arch_has_at_least_8_teeth_and_valid_meshes():
    p_full = make_ios_cbct_phantom(missing_teeth=(), seed=0)
    assert p_full["tooth_count"] == 12
    assert p_full["tooth_count"] >= 8

    p_missing = make_ios_cbct_phantom(missing_teeth=(6,), seed=0)
    assert p_missing["tooth_count"] == 11
    assert p_missing["tooth_count"] >= 8
    assert p_missing["params"]["frame"] == "CBCT_LPS"

    assert check_units(p_missing["cbct_surface_vertices"]) == "mm"
    assert check_units(p_missing["ios_vertices"]) == "mm"
    cbct_qc = check_mesh(p_missing["cbct_surface_vertices"], p_missing["cbct_surface_faces"])
    ios_qc = check_mesh(p_missing["ios_vertices"], p_missing["ios_faces"])
    assert cbct_qc["ok"] is True
    assert ios_qc["ok"] is True
    assert _signed_mesh_volume(p_missing["cbct_surface_vertices"], p_missing["cbct_surface_faces"]) > 0.0


def test_phantom_ground_truth_transform_is_rigid_and_exact_on_heldout_eval():
    p = make_ios_cbct_phantom(
        rotation_deg=(18.5, -11.0, 32.0),
        translation_mm=(14.0, -9.5, 6.2),
        noise_sd_mm=0.05,
        missing_teeth=(6,),
        seed=42,
    )
    gt = p["gt_transform_ios_to_cbct"]
    assert_rigid(gt, name="gt_transform_ios_to_cbct")

    recovered_eval = apply(gt, p["eval_landmarks_ios"])
    tre_mm = _rms_tre(recovered_eval, p["eval_landmarks_cbct"])
    assert tre_mm < 1e-9

    # Tập fit và tập eval phải tách biệt hoàn toàn
    dists, _ = cKDTree(p["fit_landmarks_cbct"]).query(p["eval_landmarks_cbct"])
    assert float(dists.min()) > 1.0


def test_phantom_arch_has_no_bilateral_mirror_symmetry():
    p = make_ios_cbct_phantom(missing_teeth=(), seed=0)
    verts = p["cbct_surface_vertices"]
    mirrored_x = verts * np.array([-1.0, 1.0, 1.0])
    dists, _ = cKDTree(verts).query(mirrored_x)
    assert float(np.percentile(dists, 90)) > 1.5


def test_phantom_reflect_flips_chirality_det_negative():
    p = make_ios_cbct_phantom(reflect=True, seed=7)
    assert_rigid(p["gt_transform_ios_to_cbct"], name="gt_transform_ios_to_cbct")
    det = _unconstrained_orthogonal_det(p["eval_landmarks_ios"], p["eval_landmarks_cbct"])
    assert det < -0.999
    assert p["params"]["chirality_det"] == -1.0


@pytest.mark.parametrize("factor", [1000.0, 1.0 / 25.4, 1.15])
def test_phantom_scale_factors_scale_distances_accurately(factor: float):
    p = make_ios_cbct_phantom(scale_factor=factor, seed=9)
    ios_lm = p["eval_landmarks_ios"]
    cbct_lm = p["eval_landmarks_cbct"]
    d_ios = np.linalg.norm(ios_lm[:, None, :] - ios_lm[None, :, :], axis=-1)
    d_cbct = np.linalg.norm(cbct_lm[:, None, :] - cbct_lm[None, :, :], axis=-1)
    mask = np.triu(np.ones_like(d_cbct, dtype=bool), k=1)
    ratios = d_ios[mask] / d_cbct[mask]
    assert np.allclose(ratios, factor, rtol=1e-9, atol=1e-12)


def test_phantom_invert_winding_flips_normals_and_signed_volume():
    p_norm = make_ios_cbct_phantom(noise_sd_mm=0.0, invert_winding=False, seed=3)
    p_inv = make_ios_cbct_phantom(noise_sd_mm=0.0, invert_winding=True, seed=3)

    assert _signed_mesh_volume(p_norm["ios_vertices"], p_norm["ios_faces"]) > 0.0
    assert _signed_mesh_volume(p_inv["ios_vertices"], p_inv["ios_faces"]) < 0.0

    n_norm = _compute_vertex_normals(p_norm["ios_vertices"], p_norm["ios_faces"])
    n_inv = _compute_vertex_normals(p_inv["ios_vertices"], p_inv["ios_faces"])
    dots = np.sum(n_norm * n_inv, axis=1)
    assert np.all(dots < -0.999)


def test_phantom_dicom_series_loads_cleanly_and_metal_artifact_preserves_gt(tmp_path):
    clean_dir = tmp_path / "clean"
    metal_dir = tmp_path / "metal"

    p_clean = make_ios_cbct_phantom(out_dir=clean_dir, missing_teeth=(6,), metal_artifact=False, seed=5)
    p_metal = make_ios_cbct_phantom(out_dir=metal_dir, missing_teeth=(6,), metal_artifact=True, seed=5)

    vol_clean = load_series(p_clean["cbct_dicom_dir"])
    vol_metal = load_series(p_metal["cbct_dicom_dir"])

    assert vol_clean.provenance["frame"] == "DICOM LPS (mm)"
    assert vol_clean.spacing == pytest.approx((0.35, 0.35, 0.40))
    assert float(vol_clean.data.max()) < 3000.0
    assert float(vol_metal.data.max()) > 5000.0

    # Các điểm bề mặt răng thật nằm trong FOV và có voxel men răng ngay tại lân cận 3x3x3
    ijk = np.rint(vol_clean.lps_to_index(p_clean["eval_landmarks_cbct"])).astype(int)
    nk, nj, ni = vol_clean.data.shape
    vals = np.array(
        [
            vol_clean.data[
                max(0, k - 1) : min(nk, k + 2),
                max(0, j - 1) : min(nj, j + 2),
                max(0, i - 1) : min(ni, i + 2),
            ].max()
            for i, j, k in ijk
        ]
    )
    assert np.all(vals > 1500.0)

    # Nhiễu kim loại không làm sai lệch ground truth
    assert np.array_equal(p_clean["gt_transform_ios_to_cbct"], p_metal["gt_transform_ios_to_cbct"])
    assert np.array_equal(p_clean["eval_landmarks_cbct"], p_metal["eval_landmarks_cbct"])
    assert np.array_equal(p_clean["cbct_surface_vertices"], p_metal["cbct_surface_vertices"])


def test_registration_config_has_no_hidden_clinical_defaults():
    fields = dataclasses.fields(RegistrationConfig)
    assert len(fields) == 8
    for f in fields:
        assert f.default is dataclasses.MISSING
        assert f.default_factory is dataclasses.MISSING

    with pytest.raises(TypeError):
        RegistrationConfig(max_heldout_tre_mm=0.5)  # type: ignore[call-arg]

    assert issubclass(RegistrationError, Exception)
    assert RegistrationResult.__dataclass_fields__["frame"].default == "CBCT_LPS"
    assert set(GateReport.__dataclass_fields__) == {"passed", "failed_gates", "metrics"}


# ===========================================================================
# Phần 2: Contract tests (XFAIL STRICT) cho WP A3-03 (ivn/reg.py)
# ===========================================================================


@_XFAIL_A3_03
def test_contract_clean_rigid_recovery_passes_heldout_tre_and_assert_rigid():
    p = make_ios_cbct_phantom(
        rotation_deg=(12.0, -8.0, 25.0),
        translation_mm=(15.0, -10.0, 8.0),
        noise_sd_mm=0.05,
        missing_teeth=(),
        seed=1,
    )
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )

    assert_rigid(res.transform_ios_to_cbct, name="res.transform_ios_to_cbct")
    assert res.frame == "CBCT_LPS"
    assert res.gate.passed is True
    assert res.gate.failed_gates == ()
    assert res.heldout_tre_mm is not None

    pred_eval = apply(res.transform_ios_to_cbct, p["eval_landmarks_ios"])
    true_tre = _rms_tre(pred_eval, p["eval_landmarks_cbct"])
    assert true_tre <= THAM_SO_MO_MAX_TRE_MM
    assert res.heldout_tre_mm == pytest.approx(true_tre, abs=1e-4)

    gt = p["gt_transform_ios_to_cbct"]
    trans_err = float(np.linalg.norm(res.transform_ios_to_cbct[:3, 3] - gt[:3, 3]))
    rot_err = _rotation_error_deg(res.transform_ios_to_cbct[:3, :3], gt[:3, :3])
    assert trans_err <= 0.50
    assert rot_err <= 1.0


@_XFAIL_A3_03
def test_contract_missing_tooth_and_metal_artifact_dicom_volume_still_passes(tmp_path):
    p = make_ios_cbct_phantom(
        out_dir=tmp_path / "cbct_metal",
        noise_sd_mm=0.05,
        missing_teeth=(6,),
        metal_artifact=True,
        seed=2,
    )
    vol = load_series(p["cbct_dicom_dir"])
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
    )

    assert_rigid(res.transform_ios_to_cbct, name="res.transform_ios_to_cbct")
    assert res.gate.passed is True
    assert res.heldout_tre_mm is not None
    pred_eval = apply(res.transform_ios_to_cbct, p["eval_landmarks_ios"])
    assert _rms_tre(pred_eval, p["eval_landmarks_cbct"]) <= THAM_SO_MO_MAX_TRE_MM


@_XFAIL_A3_03
def test_contract_mirror_reflection_must_fail_gate_or_raise():
    p = make_ios_cbct_phantom(reflect=True, seed=3)
    try:
        res = register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            eval_landmarks_ios=p["eval_landmarks_ios"],
            eval_landmarks_cbct=p["eval_landmarks_cbct"],
            reference_tooth_count=p["tooth_count"],
            config=SYNTH_REG_CONFIG,
        )
    except RegistrationError:
        return

    assert_rigid(res.transform_ios_to_cbct, name="res.transform_ios_to_cbct")
    assert res.gate.passed is False
    assert len(res.gate.failed_gates) >= 1
    assert res.det_rotation < 0.0


@_XFAIL_A3_03
def test_contract_scale_distortion_must_fail_gate():
    p = make_ios_cbct_phantom(scale_factor=1.15, seed=4)
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )

    assert_rigid(res.transform_ios_to_cbct, name="res.transform_ios_to_cbct")
    assert res.gate.passed is False
    assert len(res.gate.failed_gates) >= 1


@_XFAIL_A3_03
@pytest.mark.parametrize("bad_scale", [1000.0, 1.0 / 25.4])
def test_contract_unit_mismatch_must_fail_gate(bad_scale: float):
    p = make_ios_cbct_phantom(scale_factor=bad_scale, seed=5)
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )

    assert_rigid(res.transform_ios_to_cbct, name="res.transform_ios_to_cbct")
    assert res.gate.passed is False
    assert len(res.gate.failed_gates) >= 1


@_XFAIL_A3_03
def test_contract_too_few_reference_teeth_must_fail_gate():
    # Chỉ giữ lại 2 răng (tooth 4 và tooth 6) -> spread landmarks đạt ngưỡng nhưng tooth_count=2 < 4
    p = make_ios_cbct_phantom(missing_teeth=(0, 1, 2, 3, 5, 7, 8, 9, 10, 11), seed=6)
    assert p["tooth_count"] == 2
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )

    assert_rigid(res.transform_ios_to_cbct, name="res.transform_ios_to_cbct")
    assert res.gate.passed is False
    assert len(res.gate.failed_gates) >= 1


@_XFAIL_A3_03
def test_contract_collinear_landmarks_must_fail_gate():
    p = make_ios_cbct_phantom(missing_teeth=(), seed=7)
    collinear_cbct = np.array(
        [
            [-12.0, -19.0, -15.0],
            [-4.0, -19.0, -15.0],
            [4.0, -19.0, -15.0],
            [12.0, -19.0, -15.0],
        ],
        dtype=np.float64,
    )
    collinear_ios = apply(np.linalg.inv(p["gt_transform_ios_to_cbct"]), collinear_cbct)

    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=collinear_ios,
        fit_landmarks_cbct=collinear_cbct,
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )

    assert_rigid(res.transform_ios_to_cbct, name="res.transform_ios_to_cbct")
    assert res.gate.passed is False
    assert len(res.gate.failed_gates) >= 1


@_XFAIL_A3_03
def test_contract_inverted_winding_handled_cleanly_and_passes_tre():
    p = make_ios_cbct_phantom(invert_winding=True, noise_sd_mm=0.05, seed=8)
    res = register_ios_to_cbct(
        p["ios_vertices"],
        p["ios_faces"],
        (p["cbct_surface_vertices"], p["cbct_surface_faces"]),
        fit_landmarks_ios=p["fit_landmarks_ios"],
        fit_landmarks_cbct=p["fit_landmarks_cbct"],
        eval_landmarks_ios=p["eval_landmarks_ios"],
        eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"],
        config=SYNTH_REG_CONFIG,
    )

    assert_rigid(res.transform_ios_to_cbct, name="res.transform_ios_to_cbct")
    assert res.gate.passed is True
    assert res.heldout_tre_mm is not None
    pred_eval = apply(res.transform_ios_to_cbct, p["eval_landmarks_ios"])
    assert _rms_tre(pred_eval, p["eval_landmarks_cbct"]) <= THAM_SO_MO_MAX_TRE_MM


@_XFAIL_A3_03
def test_contract_nonfinite_and_empty_inputs_raise_registration_error():
    p = make_ios_cbct_phantom(seed=9)
    surf = (p["cbct_surface_vertices"], p["cbct_surface_faces"])

    bad_verts = p["ios_vertices"].copy()
    bad_verts[0, 0] = np.nan
    with pytest.raises(RegistrationError):
        register_ios_to_cbct(
            bad_verts,
            p["ios_faces"],
            surf,
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG,
        )

    bad_lm = p["fit_landmarks_ios"].copy()
    bad_lm[0, 1] = np.inf
    with pytest.raises(RegistrationError):
        register_ios_to_cbct(
            p["ios_vertices"],
            p["ios_faces"],
            surf,
            fit_landmarks_ios=bad_lm,
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG,
        )

    with pytest.raises(RegistrationError):
        register_ios_to_cbct(
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.int64),
            surf,
            fit_landmarks_ios=p["fit_landmarks_ios"],
            fit_landmarks_cbct=p["fit_landmarks_cbct"],
            config=SYNTH_REG_CONFIG,
        )


@_XFAIL_A3_03
def test_contract_evaluate_registration_gates_rejects_reflection_and_missing_metrics():
    report = evaluate_registration_gates(
        config=SYNTH_REG_CONFIG,
        det_rotation=-1.0,
        estimated_scale=1.0,
        landmark_pairs=6,
        landmark_spread_ratio=0.5,
        icp_fitness=None,
        surface_rms_mm=None,
        landmark_drift_mm=None,
        heldout_tre_mm=None,
        reference_tooth_count=11,
        require_heldout_tre=True,
    )
    assert report.passed is False
    assert len(report.failed_gates) >= 1
