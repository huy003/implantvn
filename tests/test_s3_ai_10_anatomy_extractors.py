"""Tests for S3-AI-10: IAN mandibular canal centerline / anterior-loop &
maxillary sinus floor Residual Bone Height (RBH) extractors.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.ai_anatomy_extractors import (
    ANTERIOR_LOOP_THRESHOLD_MM,
    BSR_OBSERVED_CANAL_RADIUS_MM,
    BSR_SAFETY_MARGIN_MM,
    OSS_CANAL_GAP_DISQUALIFIES_MM,
    OSS_IAN_INWARD_P95_MM,
    PROTOCOL_CRESTAL_SINUS_LIFT,
    PROTOCOL_LATERAL_WINDOW_SINUS_LIFT,
    PROTOCOL_NO_SINUS_OVERLYING,
    PROTOCOL_NO_SUBANTRAL_BONE,
    PROTOCOL_STANDARD_IMPLANT,
    SINUS_ERROR_BUDGET_REF_MM,
    AnatomyExtractionError,
    classify_rbh_protocol_hint,
    extract_ian_canals_from_mask,
    extract_sinus_floor_rbh_profile,
)
from ivn.canal import CanalPath
from ivn.geom.grid import LabelMap
from ivn.lateral_sinus_window_qc import (
    AntralSeptumObstacleSpec,
    LateralSinusWindowSpec,
    LateralSinusWindowThresholds,
    PsaaVesselCanalSpec,
    evaluate_lateral_sinus_window_qc,
)
from ivn.phi_f06_guard import validate_clean_nested_payload


_MODULE_PATH = Path(__file__).resolve().parents[1] / "ivn" / "ai_anatomy_extractors.py"


def _make_affine(
    spacing_xyz: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    origin_lps: Tuple[float, float, float] = (-40.0, -30.0, -20.0),
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    aff = np.eye(4, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64) if rotation is None else np.asarray(rotation, dtype=np.float64)
    aff[:3, :3] = rot @ np.diag(np.asarray(spacing_xyz, dtype=np.float64))
    aff[:3, 3] = np.asarray(origin_lps, dtype=np.float64)
    return aff


def _make_se3(angles_deg: Tuple[float, float, float], translation: Tuple[float, float, float]) -> np.ndarray:
    rot = Rotation.from_euler("xyz", angles_deg, degrees=True).as_matrix()
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)
    return mat


def _grid_lps(shape_kji: Tuple[int, int, int], affine_lps: np.ndarray) -> np.ndarray:
    nk, nj, ni = shape_kji
    kk, jj, ii = np.meshgrid(
        np.arange(nk, dtype=np.float64),
        np.arange(nj, dtype=np.float64),
        np.arange(ni, dtype=np.float64),
        indexing="ij",
    )
    ijk = np.stack((ii, jj, kk), axis=-1)
    return ijk @ affine_lps[:3, :3].T + affine_lps[:3, 3]


def _stamp_polyline_tube(
    mask: np.ndarray,
    affine_lps: np.ndarray,
    pts_lps: np.ndarray,
    radius_mm: float,
    *,
    flat_caps: bool = False,
) -> None:
    """Rasterize union of swept cylinders/capsules along ``pts_lps`` onto ``mask[k, j, i]``."""
    world = _grid_lps(mask.shape, affine_lps)
    r2 = float(radius_mm) ** 2
    n_seg = pts_lps.shape[0] - 1
    for idx in range(n_seg):
        a = pts_lps[idx]
        b = pts_lps[idx + 1]
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        if ab2 <= 1e-12:
            continue
        rel = world - a
        raw_t = np.sum(rel * ab, axis=-1) / ab2
        t = np.clip(raw_t, 0.0, 1.0)
        closest = a + t[..., None] * ab
        d2 = np.sum((world - closest) ** 2, axis=-1)
        hit = d2 <= r2
        if flat_caps and idx == 0:
            hit &= raw_t >= 0.0
        if flat_caps and idx == n_seg - 1:
            hit &= raw_t <= 1.0
        mask |= hit


def _make_j_loop_polyline(
    x_coord: float,
    *,
    y_post: float = 20.0,
    y_foramen: float = -10.0,
    loop_overhang_mm: float = 3.5,
    loop_height_mm: float = 4.0,
    z_body: float = 0.0,
) -> np.ndarray:
    """Posterior -> body -> anterior loop apex -> superior/posterior mental foramen exit."""
    y_apex = y_foramen - loop_overhang_mm
    r_arc = 0.5 * loop_height_mm
    y_center = y_apex + r_arc
    z_center = z_body + r_arc
    pts = [
        [x_coord, y_post, z_body],
        [x_coord, y_center, z_body],
    ]
    # 180-degree semicircle turning anteriorly -> superiorly -> posteriorly
    for theta in np.linspace(-0.5 * math.pi, 0.5 * math.pi, 25)[1:]:
        y_val = y_center - r_arc * math.cos(theta)
        z_val = z_center + r_arc * math.sin(theta)
        pts.append([x_coord, y_val, z_val])
    pts.append([x_coord, y_foramen, z_body + loop_height_mm])
    return np.asarray(pts, dtype=np.float64)


def _make_proper_j_loop_polyline(
    x_coord: float,
    *,
    y_post: float = 22.0,
    y_foramen: float = -10.0,
    r_arc: float = 3.0,
    exit_len_mm: float = 2.0,
    z_body: float = 2.0,
) -> Tuple[np.ndarray, float, float, float]:
    """True J-loop polyline (no backtracking): returns ``(pts, true_overhang_mm, y_apex, y_end)``."""
    y_apex = y_foramen - r_arc
    y_center = y_foramen
    z_center = z_body + r_arc
    pts = [
        [x_coord, y_post, z_body],
        [x_coord, y_center, z_body],
    ]
    for theta in np.linspace(-0.5 * math.pi, 0.5 * math.pi, 31)[1:]:
        pts.append([x_coord, y_center - r_arc * math.cos(theta), z_center + r_arc * math.sin(theta)])
    y_end = y_center + exit_len_mm
    pts.append([x_coord, y_end, z_body + 2.0 * r_arc])
    return np.asarray(pts, dtype=np.float64), float(y_end - y_apex), float(y_apex), float(y_end)


def _assert_all_points_in_mask(
    pts_lps: Tuple[Tuple[float, float, float], ...],
    mask: np.ndarray,
    affine_lps: np.ndarray,
) -> None:
    inv = np.linalg.inv(affine_lps)
    arr = np.asarray(pts_lps, dtype=np.float64)
    ijk = arr @ inv[:3, :3].T + inv[:3, 3]
    nk, nj, ni = mask.shape
    for row in ijk:
        ri, rj, rk = int(round(float(row[0]))), int(round(float(row[1]))), int(round(float(row[2])))
        assert 0 <= rk < nk and 0 <= rj < nj and 0 <= ri < ni
        assert bool(mask[rk, rj, ri]), f"Centerline point exited mask at voxel ({rk}, {rj}, {ri})"


# ---------------------------------------------------------------------------
# 1. IAN Mandibular Canal Centerline & Anterior-Loop Tests
# ---------------------------------------------------------------------------


def test_ian_bilateral_separation_speck_rejection_and_canal_path():
    shape = (36, 90, 120)  # k, j, i
    aff = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-30.0, -20.0, -5.0))
    ian = np.zeros(shape, dtype=bool)
    mand = np.zeros(shape, dtype=bool)

    right_axis = np.array([[-20.0, 18.0, 3.0], [-20.0, -10.0, 3.0]])
    left_axis = np.array([[20.0, 18.0, 3.0], [20.0, -10.0, 3.0]])
    _stamp_polyline_tube(ian, aff, right_axis, radius_mm=1.8, flat_caps=True)
    _stamp_polyline_tube(ian, aff, left_axis, radius_mm=1.6, flat_caps=True)
    # Two isolated noise specks (< min_voxels=20)
    ian[2, 2:4, 2:4] = True  # 4 voxels
    ian[30, 80:82, 110:113] = True  # 6 voxels

    # Symmetric mandible anchor around X = 0
    mand[5:15, 20:70, 15:105] = True

    rep = extract_ian_canals_from_mask(ian, aff, mandible_mask=mand, step_mm=1.0, min_voxels=20)

    assert rep.draft_ai is True
    assert rep.clinician_approval_required is True
    assert rep.frame == "CBCT_LPS"
    assert rep.source == "from_mask"
    assert rep.rejected_components == 2
    assert rep.rejected_voxels == 10
    assert rep.left_canal is not None and rep.right_canal is not None
    assert len(rep.canals) == 2

    for canal, x_true, r_true in ((rep.right_canal, -20.0, 1.8), (rep.left_canal, 20.0, 1.6)):
        assert canal.draft_ai is True
        assert canal.clinician_approval_required is True
        assert canal.posterior_foramen_lps[1] > canal.mental_foramen_lps[1]
        assert abs(canal.total_length_mm - 28.0) < 1.2
        assert canal.anterior_loop_present is False
        assert canal.anterior_loop_length_mm < ANTERIOR_LOOP_THRESHOLD_MM
        pts = np.asarray(canal.centerline_lps)
        assert float(np.max(np.abs(pts[:, 0] - x_true))) < 0.5
        assert float(np.max(np.abs(pts[:, 2] - 3.0))) < 0.5
        # Uniform arc-length step ~ 1.0 mm (last step <= 1.0 mm)
        arc = np.asarray(canal.arc_length_mm)
        diffs = np.diff(arc)
        assert np.allclose(diffs[:-1], 1.0, atol=0.05)
        assert 0.0 < diffs[-1] <= 1.05
        # Interior EDT radius within ~0.5 voxel of analytic radius
        rads = np.asarray(canal.radii_mm)
        assert abs(float(np.median(rads[3:-3])) - r_true) < 0.55
        _assert_all_points_in_mask(canal.centerline_lps, ian, aff)
        # DIBIX CanalPath interoperability
        cp = canal.to_canal_path()
        assert isinstance(cp, CanalPath)
        assert cp.source == "from_mask"
        assert cp.provenance["draft_ai"] is True
        assert cp.provenance["clinician_approval_required"] is True

    # JSON & PHI/F06 clean
    payload = rep.to_dict()
    encoded = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    assert json.loads(encoded)["draft_ai"] is True
    validate_clean_nested_payload(payload, allow_dicom_geometry_keys=False, allow_iso_utc=False)


def test_ian_anterior_loop_detected_with_warning_and_stays_in_mask():
    shape = (44, 100, 32)
    aff = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-28.0, -22.0, -4.0))
    ian = np.zeros(shape, dtype=bool)
    loop_pts = _make_j_loop_polyline(
        -20.0,
        y_post=22.0,
        y_foramen=-10.0,
        loop_overhang_mm=4.5,
        loop_height_mm=6.0,
        z_body=2.0,
    )
    _stamp_polyline_tube(ian, aff, loop_pts, radius_mm=1.4, flat_caps=True)

    rep = extract_ian_canals_from_mask(ian, aff, step_mm=1.0, min_voxels=20)
    assert len(rep.canals) == 1
    canal = rep.canals[0]
    assert canal.anterior_loop_present is True
    assert abs(canal.anterior_loop_length_mm - 4.5) < 0.8
    assert canal.anterior_loop_apex_lps is not None
    assert abs(canal.anterior_loop_apex_lps[1] - (-14.5)) < 0.8
    assert canal.mental_foramen_exit_tangent_lps[1] > 0.85  # exiting posteriorly!
    assert any("Quai trước lỗ cằm" in w and "All-on-4" in w for w in canal.warnings)
    assert any("All-on-4" in w for w in rep.warnings)
    _assert_all_points_in_mask(canal.centerline_lps, ian, aff)

    payload = rep.to_dict()
    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    validate_clean_nested_payload(payload, allow_dicom_geometry_keys=False, allow_iso_utc=False)


def test_ian_ramus_body_upward_exit_no_false_anterior_loop():
    """Ramus descent + horizontal body + upward mental foramen exit (NO loop) -> zero false positive."""
    shape = (80, 100, 28)
    aff = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-27.0, -22.0, -4.0))
    ian = np.zeros(shape, dtype=bool)
    # Descend ramus -> curve into horizontal body -> gently rise anteriorly at mental foramen
    pts = np.array(
        [
            [-20.0, 24.0, 28.0],
            [-20.0, 22.0, 10.0],
            [-20.0, 16.0, 3.0],
            [-20.0, -8.0, 3.0],
            [-20.0, -14.0, 7.0],
        ],
        dtype=np.float64,
    )
    _stamp_polyline_tube(ian, aff, pts, radius_mm=1.5)

    rep = extract_ian_canals_from_mask(ian, aff, step_mm=1.0, min_voxels=20)
    assert len(rep.canals) == 1
    canal = rep.canals[0]
    assert canal.anterior_loop_present is False
    assert canal.anterior_loop_length_mm < 0.5
    _assert_all_points_in_mask(canal.centerline_lps, ian, aff)


def test_ian_sub_threshold_loop_not_flagged_and_custom_threshold():
    shape = (40, 90, 28)
    aff = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-27.0, -20.0, -4.0))
    ian = np.zeros(shape, dtype=bool)
    # Subtle 2.0 mm loop
    pts = _make_j_loop_polyline(
        -20.0,
        y_post=20.0,
        y_foramen=-10.0,
        loop_overhang_mm=2.5,
        loop_height_mm=6.0,
        z_body=2.0,
    )
    _stamp_polyline_tube(ian, aff, pts, radius_mm=1.3)

    rep_default = extract_ian_canals_from_mask(ian, aff, anterior_loop_threshold_mm=1.0)
    assert rep_default.canals[0].anterior_loop_present is True

    rep_high_thr = extract_ian_canals_from_mask(ian, aff, anterior_loop_threshold_mm=5.0)
    assert rep_high_thr.canals[0].anterior_loop_present is False
    assert not any("Quai trước lỗ cằm" in w for w in rep_high_thr.canals[0].warnings)
    assert rep_high_thr.canals[0].bsr_observed_radius_mm == BSR_OBSERVED_CANAL_RADIUS_MM
    assert rep_high_thr.canals[0].safety_margin_ref_mm == BSR_SAFETY_MARGIN_MM
    assert rep_high_thr.canals[0].inward_p95_ref_mm == OSS_IAN_INWARD_P95_MM


def test_ian_anisotropic_multilabel_and_fragmentation_warning():
    shape = (24, 80, 90)
    aff = _make_affine(spacing_xyz=(0.4, 0.5, 0.8), origin_lps=(-18.0, -20.0, -4.0))
    labels = np.zeros(shape, dtype=np.uint8)
    # Two touching/nearby right-side segments labeled 1 and 2 + one left-side segment labeled 3
    m_r1 = np.zeros(shape, dtype=bool)
    m_r2 = np.zeros(shape, dtype=bool)
    m_l = np.zeros(shape, dtype=bool)
    _stamp_polyline_tube(m_r1, aff, np.array([[-12.0, 15.0, 4.0], [-12.0, -1.0, 4.0]]), radius_mm=1.6)
    _stamp_polyline_tube(m_r2, aff, np.array([[-12.0, -8.5, 4.0], [-12.0, -16.5, 4.0]]), radius_mm=1.5)
    _stamp_polyline_tube(m_l, aff, np.array([[12.0, 15.0, 4.0], [12.0, -14.0, 4.0]]), radius_mm=1.6)
    labels[m_r1] = 1
    labels[m_r2] = 2
    labels[m_l] = 3

    rep = extract_ian_canals_from_mask(LabelMap(labels > 0, aff), aff, step_mm=1.0, min_voxels=15)
    assert rep.right_canal is not None and rep.left_canal is not None
    assert len(rep.canals) == 3
    assert rep.right_interior_gap_mm > OSS_CANAL_GAP_DISQUALIFIES_MM
    assert rep.left_interior_gap_mm == 0.0
    assert any("mảnh ống thần kinh bên phải" in w for w in rep.warnings)
    assert any("Phát hiện hở" in w and "bên phải" in w for w in rep.warnings)
    validate_clean_nested_payload(rep.to_dict(), allow_dicom_geometry_keys=False, allow_iso_utc=False)

    # Also pass raw integer mask directly (1 and 2 touching separated by integer label)
    rep_int = extract_ian_canals_from_mask(labels, aff, step_mm=1.0, min_voxels=15)
    assert len(rep_int.canals) == 3
    assert rep_int.right_canal is not None and rep_int.left_canal is not None


def test_ian_se3_equivariance_with_explicit_and_intrinsic_axes():
    shape = (44, 100, 100)
    aff0 = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-25.0, -22.0, -4.0))
    ian = np.zeros(shape, dtype=bool)
    _stamp_polyline_tube(
        ian,
        aff0,
        _make_j_loop_polyline(-18.0, y_post=20.0, y_foramen=-10.0, loop_overhang_mm=4.0, loop_height_mm=6.0, z_body=2.0),
        radius_mm=1.4,
    )
    _stamp_polyline_tube(
        ian,
        aff0,
        np.array([[18.0, 20.0, 2.0], [18.0, -10.0, 2.0]]),
        radius_mm=1.5,
    )

    T = _make_se3((27.0, -41.0, 118.0), (1234.5, -567.8, 890.2))
    R = T[:3, :3]
    t = T[:3, 3]
    aff1 = T @ aff0

    up0 = np.array([0.0, 0.0, 1.0])
    ant0 = np.array([0.0, -1.0, 0.0])
    rtl0 = np.array([1.0, 0.0, 0.0])

    rep0 = extract_ian_canals_from_mask(
        ian, aff0, occlusal_up_lps=up0, anterior_dir_lps=ant0, right_to_left_lps=rtl0, step_mm=1.0
    )
    rep1 = extract_ian_canals_from_mask(
        ian, aff1, occlusal_up_lps=R @ up0, anterior_dir_lps=R @ ant0, right_to_left_lps=R @ rtl0, step_mm=1.0
    )

    assert rep0.right_canal is not None and rep1.right_canal is not None
    assert rep0.left_canal is not None and rep1.left_canal is not None
    for c0, c1 in ((rep0.right_canal, rep1.right_canal), (rep0.left_canal, rep1.left_canal)):
        pts0 = np.asarray(c0.centerline_lps)
        pts1 = np.asarray(c1.centerline_lps)
        assert pts0.shape == pts1.shape
        pts0_t = pts0 @ R.T + t
        assert float(np.max(np.linalg.norm(pts1 - pts0_t, axis=1))) < 1e-6
        assert np.allclose(c1.radii_mm, c0.radii_mm, rtol=0.0, atol=1e-6)
        assert np.allclose(c1.arc_length_mm, c0.arc_length_mm, rtol=0.0, atol=1e-6)
        assert abs(c1.total_length_mm - c0.total_length_mm) < 1e-6
        assert abs(c1.anterior_loop_length_mm - c0.anterior_loop_length_mm) < 1e-6
        assert c1.anterior_loop_present is c0.anterior_loop_present
        assert c1.side == c0.side
        assert c1.voxel_count == c0.voxel_count
        tan0_t = R @ np.asarray(c0.mental_foramen_exit_tangent_lps)
        assert np.allclose(c1.mental_foramen_exit_tangent_lps, tan0_t, rtol=0.0, atol=1e-6)
        if c0.anterior_loop_apex_lps is not None:
            assert c1.anterior_loop_apex_lps is not None
            apex0_t = R @ np.asarray(c0.anterior_loop_apex_lps) + t
            assert np.allclose(c1.anterior_loop_apex_lps, apex0_t, rtol=0.0, atol=1e-6)
        else:
            assert c1.anterior_loop_apex_lps is None

    # Verify single-canal intrinsic loop length is invariant (no anterior_dir_lps) under oblique 3D rotation
    T_obl = _make_se3((22.0, -18.0, 35.0), (450.0, -320.0, 190.0))
    R_obl = T_obl[:3, :3]
    ian_single = np.zeros((44, 100, 32), dtype=bool)
    aff_s0 = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-26.0, -22.0, -4.0))
    _stamp_polyline_tube(
        ian_single,
        aff_s0,
        _make_j_loop_polyline(-18.0, y_post=20.0, y_foramen=-10.0, loop_overhang_mm=4.0, loop_height_mm=6.0, z_body=2.0),
        radius_mm=1.4,
        flat_caps=True,
    )
    aff_s1 = T_obl @ aff_s0
    r_s0 = extract_ian_canals_from_mask(ian_single, aff_s0, occlusal_up_lps=up0, step_mm=1.0)
    r_s1 = extract_ian_canals_from_mask(ian_single, aff_s1, occlusal_up_lps=R_obl @ up0, step_mm=1.0)
    assert r_s0.canals[0].anterior_loop_present is True
    assert r_s1.canals[0].anterior_loop_present is True
    assert abs(r_s0.canals[0].anterior_loop_length_mm - r_s1.canals[0].anterior_loop_length_mm) < 1e-6

    # Also verify full 118-deg SO(3) invariance when anatomical anterior_dir_lps rotates with patient
    aff_s2 = T @ aff_s0
    r_s2 = extract_ian_canals_from_mask(
        ian_single, aff_s2, occlusal_up_lps=R @ up0, anterior_dir_lps=R @ ant0, step_mm=1.0
    )
    assert r_s2.canals[0].anterior_loop_present is True
    assert abs(r_s2.canals[0].total_length_mm - r_s0.canals[0].total_length_mm) < 1e-6
    assert np.allclose(
        np.asarray(r_s2.canals[0].centerline_lps),
        np.asarray(r_s0.canals[0].centerline_lps) @ R.T + t,
        rtol=0.0,
        atol=1e-6,
    )

    # Strict SE(3) equivariance with ALL axes omitted and with occlusal_up_lps ONLY
    # (zero world-axis fallback across 90-deg X, 90-deg Y, 180-deg Z, and 10 random SO(3)+t poses).
    rng = np.random.default_rng(20261219)
    poses = [
        _make_se3((90.0, 0.0, 0.0), (10.0, 20.0, 30.0)),
        _make_se3((0.0, 90.0, 0.0), (-40.0, 15.0, -25.0)),
        _make_se3((0.0, 0.0, 180.0), (500.0, -500.0, 200.0)),
    ]
    for _ in range(10):
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        mat[:3, 3] = rng.uniform(-2500.0, 2500.0, size=3)
        poses.append(mat)

    base_bi = extract_ian_canals_from_mask(ian, aff0, step_mm=1.0)
    base_single = extract_ian_canals_from_mask(ian_single, aff_s0, step_mm=1.0)
    assert base_bi.right_canal is not None and base_bi.left_canal is not None
    assert base_single.canals[0].anterior_loop_present is True
    for T_rand in poses:
        R_r, t_r = T_rand[:3, :3], T_rand[:3, 3]
        # Bilateral with ALL axes omitted: never swaps right/left
        r_bi = extract_ian_canals_from_mask(ian, T_rand @ aff0, step_mm=1.0)
        assert r_bi.right_canal is not None and r_bi.left_canal is not None
        for b0, b1 in ((base_bi.right_canal, r_bi.right_canal), (base_bi.left_canal, r_bi.left_canal)):
            assert b1.side == b0.side
            assert b1.voxel_count == b0.voxel_count
            assert b1.anterior_loop_present is b0.anterior_loop_present
            assert float(np.max(np.linalg.norm(
                np.asarray(b1.centerline_lps) - (np.asarray(b0.centerline_lps) @ R_r.T + t_r),
                axis=1,
            ))) < 1e-6
            assert np.allclose(
                np.asarray(b1.mental_foramen_exit_tangent_lps),
                R_r @ np.asarray(b0.mental_foramen_exit_tangent_lps),
                rtol=0.0,
                atol=1e-6,
            )
        # Bilateral with ONLY occlusal_up_lps (including (0,-1,0) at 90-deg X): zero fallback to world +X/-Y
        r_bi_up = extract_ian_canals_from_mask(ian, T_rand @ aff0, occlusal_up_lps=R_r @ up0, step_mm=1.0)
        assert r_bi_up.right_canal is not None and r_bi_up.left_canal is not None
        assert r_bi_up.right_canal.voxel_count == base_bi.right_canal.voxel_count
        assert r_bi_up.left_canal.voxel_count == base_bi.left_canal.voxel_count
        # Single J-loop with ALL axes omitted and up-only: preserves anterior loop sign & length
        for kw in ({}, {"occlusal_up_lps": R_r @ up0}):
            r_sg = extract_ian_canals_from_mask(ian_single, T_rand @ aff_s0, step_mm=1.0, **kw)
            c_sg = r_sg.canals[0]
            assert c_sg.anterior_loop_present is True
            assert abs(c_sg.anterior_loop_length_mm - base_single.canals[0].anterior_loop_length_mm) < 1e-6
            assert float(np.max(np.linalg.norm(
                np.asarray(c_sg.centerline_lps) - (np.asarray(base_single.canals[0].centerline_lps) @ R_r.T + t_r),
                axis=1,
            ))) < 1e-6
            assert np.allclose(
                np.asarray(c_sg.mental_foramen_exit_tangent_lps),
                R_r @ np.asarray(base_single.canals[0].mental_foramen_exit_tangent_lps),
                rtol=0.0,
                atol=1e-6,
            )


def test_ian_proper_j_loop_accuracy_slanted_cap_centering_and_curved_arch():
    aff = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-28.0, -24.0, -4.0))
    for r_arc, exit_len, r_tube, max_err in (
        (2.5, 0.5, 1.25, 0.55),
        (3.0, 2.0, 1.4, 0.25),
        (3.5, 2.0, 2.0, 0.25),
    ):
        pts, true_ov, y_apex, y_end = _make_proper_j_loop_polyline(
            -20.0, r_arc=r_arc, exit_len_mm=exit_len, z_body=2.0
        )
        m = np.zeros((52, 108, 36), dtype=bool)
        _stamp_polyline_tube(m, aff, pts, r_tube, flat_caps=True)
        c = extract_ian_canals_from_mask(m, aff, step_mm=0.5).canals[0]
        assert c.anterior_loop_present is True
        assert abs(c.anterior_loop_length_mm - true_ov) < max_err
        assert c.anterior_loop_apex_lps is not None
        assert abs(c.anterior_loop_apex_lps[1] - y_apex) < 0.35
        assert abs(c.mental_foramen_lps[1] - y_end) < 0.55
        assert c.mental_foramen_exit_tangent_lps[1] > 0.85
        _assert_all_points_in_mask(c.centerline_lps, m, aff)

    # Slanted flat cap at 0.25 mm spacing keeps transverse X symmetry (never stuck on rim corner).
    aff_fine = _make_affine(spacing_xyz=(0.25, 0.25, 0.25), origin_lps=(-24.0, -16.0, -1.0))
    m_sl = np.zeros((40, 168, 36), dtype=bool)
    _stamp_polyline_tube(
        m_sl,
        aff_fine,
        np.array([[-20.0, 22.0, 2.0], [-20.0, -10.0, 2.0], [-20.0, -8.0, 6.0]], dtype=np.float64),
        1.4,
        flat_caps=True,
    )
    c_sl = extract_ian_canals_from_mask(m_sl, aff_fine, step_mm=0.5).canals[0]
    assert abs(c_sl.mental_foramen_lps[0] - (-20.0)) < 0.15
    assert abs(c_sl.mental_foramen_exit_tangent_lps[0]) < 0.15
    _assert_all_points_in_mask(c_sl.centerline_lps, m_sl, aff_fine)

    # Curved lateral-exiting mandibular arch (no posterior loop) produces zero false positive.
    aff_arch = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-32.0, -26.0, -4.0))
    m_arch = np.zeros((40, 100, 70), dtype=bool)
    pts_arch = np.array(
        [[-24.0, 20.0, 3.0], [-22.0, 8.0, 3.0], [-18.0, -4.0, 3.0], [-12.0, -12.0, 3.0], [-15.0, -14.0, 5.0]],
        dtype=np.float64,
    )
    _stamp_polyline_tube(m_arch, aff_arch, pts_arch, 1.4, flat_caps=True)
    c_arch = extract_ian_canals_from_mask(m_arch, aff_arch, step_mm=0.5).canals[0]
    assert c_arch.anterior_loop_present is False
    assert c_arch.anterior_loop_length_mm < 0.1

    # Tiny trailing spline segment does not corrupt exit tangent.
    m_str = np.zeros((36, 90, 32), dtype=bool)
    _stamp_polyline_tube(
        m_str, aff, np.array([[-20.0, 18.0, 3.0], [-20.0, -10.0, 3.0]], dtype=np.float64), 1.5, flat_caps=True
    )
    c_str = extract_ian_canals_from_mask(m_str, aff, step_mm=28.0 - 5e-5).canals[0]
    assert c_str.mental_foramen_exit_tangent_lps[1] < -0.98


def test_ian_non_destructive_immutability_and_multilabel_overflow_warning():
    shape = (24, 60, 60)
    aff = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-15.0, -15.0, -4.0))
    # 17 touching integer labels (exceeds old limit 16, preserved cleanly under new limit 64).
    lbl17 = np.zeros(shape, dtype=np.uint8)
    for idx in range(17):
        lbl17[2:6, 2 + idx * 2 : 4 + idx * 2, 2:10] = idx + 1  # 32 voxels each, touching
    lbl17_snap = lbl17.copy()
    lbl17.setflags(write=False)
    aff_ro = aff.copy()
    aff_ro.setflags(write=False)
    rep17 = extract_ian_canals_from_mask(lbl17, aff_ro, min_voxels=15)
    assert len(rep17.canals) == 17
    assert np.array_equal(lbl17, lbl17_snap)
    validate_clean_nested_payload(rep17.to_dict(), allow_dicom_geometry_keys=False, allow_iso_utc=False)

    # >64 integer labels emits explicit warning instead of silently merging.
    lbl65 = np.zeros((10, 140, 20), dtype=np.uint16)
    for idx in range(65):
        lbl65[2:5, idx * 2 : idx * 2 + 2, 2:6] = idx + 1  # 24 voxels each
    rep65 = extract_ian_canals_from_mask(lbl65, aff, min_voxels=15)
    assert any("vượt 64" in w for w in rep65.warnings)
    validate_clean_nested_payload(rep65.to_dict(), allow_dicom_geometry_keys=False, allow_iso_utc=False)

    # Fortran-order & right-handed negative-stride views produce identical geometry without mutation.
    m = np.zeros((36, 90, 32), dtype=bool)
    aff_m = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-28.0, -22.0, -4.0))
    _stamp_polyline_tube(
        m, aff_m, np.array([[-20.0, 18.0, 3.0], [-20.0, -10.0, 3.0]], dtype=np.float64), 1.5, flat_caps=True
    )
    m[1, 1:3, 1:3] = True  # speck preserved in input
    m_snap = m.copy()
    m_ro = m.copy()
    m_ro.setflags(write=False)
    r_base = extract_ian_canals_from_mask(m_ro, aff_m, step_mm=1.0, min_voxels=20)
    r_fort = extract_ian_canals_from_mask(np.asfortranarray(m), aff_m, step_mm=1.0, min_voxels=20)
    assert abs(r_fort.canals[0].total_length_mm - r_base.canals[0].total_length_mm) < 1e-9
    assert r_base.rejected_components == 1 and r_base.rejected_voxels == 4
    assert np.array_equal(m_ro, m_snap)

    m_neg = m[::-1, ::-1, :]
    aff_neg = aff_m.copy()
    aff_neg[:3, 3] = aff_m[:3, 3] + (m.shape[1] - 1) * aff_m[:3, 1] + (m.shape[0] - 1) * aff_m[:3, 2]
    aff_neg[:3, 1] = -aff_m[:3, 1]
    aff_neg[:3, 2] = -aff_m[:3, 2]
    r_neg = extract_ian_canals_from_mask(m_neg, aff_neg, step_mm=1.0, min_voxels=20)
    assert abs(r_neg.canals[0].total_length_mm - r_base.canals[0].total_length_mm) < 1e-9


# ---------------------------------------------------------------------------
# 2. Maxillary Sinus Floor Contour & Residual Bone Height (RBH) Tests
# ---------------------------------------------------------------------------


def test_classify_rbh_protocol_hint_boundaries():
    assert classify_rbh_protocol_hint(12.0) == PROTOCOL_STANDARD_IMPLANT
    assert classify_rbh_protocol_hint(8.0) == PROTOCOL_STANDARD_IMPLANT
    assert classify_rbh_protocol_hint(7.999) == PROTOCOL_CRESTAL_SINUS_LIFT
    assert classify_rbh_protocol_hint(4.0) == PROTOCOL_CRESTAL_SINUS_LIFT
    assert classify_rbh_protocol_hint(3.999) == PROTOCOL_LATERAL_WINDOW_SINUS_LIFT
    assert classify_rbh_protocol_hint(0.0) == PROTOCOL_LATERAL_WINDOW_SINUS_LIFT
    with pytest.raises(AnatomyExtractionError):
        classify_rbh_protocol_hint(-0.1)
    with pytest.raises(AnatomyExtractionError):
        classify_rbh_protocol_hint(True)  # type: ignore[arg-type]


def test_sinus_rbh_three_tiers_mucosa_safety_and_lateral_window_link():
    """Bilateral maxillary sinus phantom with 10mm, 6mm (thick mucosa), 2.5mm & anterior stations."""
    shape = (64, 56, 120)  # k (Z), j (Y), i (X)
    aff = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-30.0, -14.0, 0.0))
    bone = np.zeros(shape, dtype=bool)
    sinus = np.zeros(shape, dtype=bool)

    # Bilateral alveolar ridge base starts at k=8 (z_crest = 3.75 mm).
    # Zone A (right posterior, i in [10..34], x in [-25..-13]): 10.0 mm bone (k=8..27), sinus above k=28..52
    bone[8:28, 12:44, 10:35] = True
    sinus[28:53, 16:40, 14:32] = True

    # Zone B (left premolar, i in [70..89], x in [5..14.5]): 5.0 mm bone (k=8..17) + 4.0 mm thickened mucosa (k=18..25) + sinus (k=26..52)
    bone[8:18, 12:44, 70:90] = True
    # Zone C (left molar, i in [90..112], x in [15..26]): 2.5 mm bone (k=8..12) + sinus (k=13..52)
    bone[8:13, 12:44, 90:113] = True
    sinus[26:53, 16:40, 74:90] = True
    sinus[13:53, 16:40, 90:110] = True

    # Anterior bone ridge (i in [45..65], x in [-7.5..2.5]): NO sinus above
    bone[8:30, 12:44, 45:66] = True

    # Fake mandibular bone fragment below oral air gap (k=1..4) across whole arch
    bone[1:5, 16:40, 14:110] = True

    stations = np.array(
        [
            [-18.0, 0.0, 2.5],  # Zone A -> 10.0 mm (standard)
            [-2.5, 0.0, 2.5],   # Anterior -> no sinus overlying
            [10.0, 0.0, 2.5],   # Zone B -> 5.0 mm bone + 4.0 mm mucosa gap (crestal, NOT standard!)
            [20.0, 0.0, 2.5],   # Zone C -> 2.5 mm (lateral window!)
        ],
        dtype=np.float64,
    )

    profile = extract_sinus_floor_rbh_profile(sinus, bone, aff, stations, occlusal_up_lps=(0.0, 0.0, 1.0))

    assert profile.draft_ai is True
    assert profile.clinician_approval_required is True
    assert profile.frame == "CBCT_LPS"
    assert profile.measured_station_count == 3
    assert profile.sinus_fov_truncated is False
    assert profile.sinus_fov_touched_faces == ()
    assert profile.sinus_error_budget_ref_mm == SINUS_ERROR_BUDGET_REF_MM
    assert profile.standard_station_count == 1
    assert profile.crestal_lift_station_count == 1
    assert profile.lateral_window_station_count == 1
    assert profile.min_rbh_mm is not None and abs(profile.min_rbh_mm - 2.5) < 0.05

    s_std, s_ant, s_crestal, s_lat = profile.stations
    assert s_std.side == "right"
    assert s_std.rbh_mm is not None and abs(s_std.rbh_mm - 10.0) < 0.05
    assert s_std.protocol_hint == PROTOCOL_STANDARD_IMPLANT
    assert s_std.lateral_window_qc_recommended is False

    assert s_ant.rbh_mm is None
    assert s_ant.protocol_hint == PROTOCOL_NO_SINUS_OVERLYING
    assert s_ant.lateral_window_qc_recommended is False

    # Critical mucosa check: MUST report 5.0 mm bone, NOT 9.0 mm (bone + mucosa)!
    assert s_crestal.side == "left"
    assert s_crestal.rbh_mm is not None and abs(s_crestal.rbh_mm - 5.0) < 0.05
    assert s_crestal.mucosa_gap_mm is not None and abs(s_crestal.mucosa_gap_mm - 4.0) < 0.1
    assert s_crestal.protocol_hint == PROTOCOL_CRESTAL_SINUS_LIFT
    assert any("mô mềm" in w for w in s_crestal.warnings)

    assert s_lat.side == "left"
    assert s_lat.rbh_mm is not None and abs(s_lat.rbh_mm - 2.5) < 0.05
    assert s_lat.protocol_hint == PROTOCOL_LATERAL_WINDOW_SINUS_LIFT
    assert s_lat.lateral_window_qc_recommended is True
    assert s_lat.sinus_floor_point_lps is not None

    # Bilateral inferior floor points extracted (exclude superior roof at k=52 -> z=26.0)
    assert len(profile.right_floor_points_lps) > 0
    assert len(profile.left_floor_points_lps) > 0
    right_z = np.asarray(profile.right_floor_points_lps)[:, 2]
    left_z = np.asarray(profile.left_floor_points_lps)[:, 2]
    assert float(right_z.max()) < 16.0  # floor near z=14, roof z=26 excluded!
    assert float(left_z.max()) < 16.0

    # Direct handoff into ivn.lateral_sinus_window_qc!
    fx, fy, fz = s_lat.sinus_floor_point_lps
    win = LateralSinusWindowSpec(
        window_id="LW-26",
        center_lps=(fx + 6.0, fy, fz + 7.0),
        buccal_normal_lps=(1.0, 0.0, 0.0),
        superior_dir_lps=(0.0, 0.0, 1.0),
        width_mm=10.0,
        height_mm=8.0,
        corner_radius_mm=2.0,
        lateral_wall_thickness_mm=1.5,
        sinus_floor_plane_point_lps=s_lat.sinus_floor_point_lps,
    )
    thresholds = LateralSinusWindowThresholds(
        min_window_width_mm=6.0,
        max_window_width_mm=16.0,
        min_window_height_mm=5.0,
        max_window_height_mm=12.0,
        min_corner_radius_mm=1.0,
        min_inferior_border_above_floor_mm=2.0,
        max_inferior_border_above_floor_mm=5.0,
        min_psaa_clearance_mm=2.0,
        max_safe_unmanaged_psaa_diameter_mm=2.0,
        min_septum_and_root_clearance_mm=2.0,
        max_lateral_wall_thickness_mm=4.0,
    )
    psaa = PsaaVesselCanalSpec(
        vessel_id="PSAA-1",
        points_lps=((fx + 6.0, fy - 8.0, fz + 18.0), (fx + 6.0, fy + 8.0, fz + 18.0)),
        vessel_diameter_mm=1.2,
    )
    septum = AntralSeptumObstacleSpec(
        septum_id="SEP-1",
        obstacle_kind="underwood_septum",
        points_lps=((fx + 2.0, fy - 12.0, fz), (fx + 2.0, fy - 12.0, fz + 10.0)),
        safety_radius_mm=1.0,
    )
    lsw_qc = evaluate_lateral_sinus_window_qc(
        win, psaa_vessels=(psaa,), obstacles=(septum,), thresholds=thresholds, case_id="S3-AI-10"
    )
    assert lsw_qc.passed is True

    # JSON & zero-PHI/F06 check
    payload = profile.to_dict()
    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    validate_clean_nested_payload(payload, allow_dicom_geometry_keys=False, allow_iso_utc=False)


def test_sinus_rbh_se3_equivariance_overlap_and_reversed_axis():
    shape = (50, 44, 60)
    aff0 = _make_affine(spacing_xyz=(0.5, 0.5, 0.5), origin_lps=(-15.0, -11.0, 0.0))
    bone = np.zeros(shape, dtype=bool)
    sinus = np.zeros(shape, dtype=bool)
    bone[10:22, 10:34, 8:26] = True
    sinus[22:40, 12:32, 10:24] = True
    bone[10:18, 10:34, 34:52] = True
    sinus[16:40, 12:32, 36:50] = True  # intentional 2-voxel overlap with bone

    stations0 = np.array([[-6.0, 0.0, 2.0], [6.0, 0.0, 2.0]], dtype=np.float64)
    up0 = np.array([0.0, 0.0, 1.0])
    ant0 = np.array([0.0, -1.0, 0.0])
    rtl0 = np.array([1.0, 0.0, 0.0])

    T = _make_se3((-33.0, 49.0, -125.0), (1100.0, -2400.0, 775.0))
    R = T[:3, :3]
    t = T[:3, 3]
    aff1 = T @ aff0
    stations1 = stations0 @ R.T + t
    up1 = R @ up0

    p0 = extract_sinus_floor_rbh_profile(
        sinus, bone, aff0, stations0, up0,
        anterior_dir_lps=ant0, right_to_left_lps=rtl0, max_floor_points_per_side=40,
    )
    p1 = extract_sinus_floor_rbh_profile(
        sinus, bone, aff1, stations1, up1,
        anterior_dir_lps=R @ ant0, right_to_left_lps=R @ rtl0, max_floor_points_per_side=40,
    )

    assert p0.floor_points_subsampled is True
    assert p1.floor_points_subsampled is True
    assert len(p0.left_floor_points_lps) == 40
    assert len(p0.right_floor_points_lps) == 40
    assert any("chồng lấn" in w for w in p0.stations[1].warnings)
    # Overlap clipped strictly at sinus entry (never double-counted!)
    assert p0.stations[1].rbh_mm is not None and p0.stations[1].rbh_mm < 3.6

    for s0, s1 in zip(p0.stations, p1.stations):
        assert s0.rbh_mm is not None and s1.rbh_mm is not None
        assert abs(s1.rbh_mm - s0.rbh_mm) < 1e-6
        assert s1.protocol_hint == s0.protocol_hint
        assert s1.side == s0.side
        assert s1.lateral_window_qc_recommended is s0.lateral_window_qc_recommended
        assert s1.fov_truncated is s0.fov_truncated
        assert s1.warnings == s0.warnings
        assert np.allclose(s1.crest_point_lps, R @ np.asarray(s0.crest_point_lps) + t, rtol=0.0, atol=1e-6)
        assert np.allclose(s1.sinus_floor_point_lps, R @ np.asarray(s0.sinus_floor_point_lps) + t, rtol=0.0, atol=1e-6)

    assert p1.left_floor_point_count_total == p0.left_floor_point_count_total
    assert p1.right_floor_point_count_total == p0.right_floor_point_count_total
    lf0 = np.asarray(p0.left_floor_points_lps)
    lf1 = np.asarray(p1.left_floor_points_lps)
    rf0 = np.asarray(p0.right_floor_points_lps)
    rf1 = np.asarray(p1.right_floor_points_lps)
    assert float(np.max(np.linalg.norm(lf1 - (lf0 @ R.T + t), axis=1))) < 1e-6
    assert float(np.max(np.linalg.norm(rf1 - (rf0 @ R.T + t), axis=1))) < 1e-6

    # Reversed occlusal_up_lps fails closed (returns None / no_subantral_bone_detected)
    p_rev = extract_sinus_floor_rbh_profile(sinus, bone, aff0, stations0, (0.0, 0.0, -1.0))
    assert p_rev.measured_station_count == 0
    assert all(st.rbh_mm is None and st.protocol_hint == PROTOCOL_NO_SUBANTRAL_BONE for st in p_rev.stations)

    # Sinus mask touching superior FOV boundary flags sinus_fov_truncated (FOV_LIMITED rule)
    sinus_trunc = sinus.copy()
    sinus_trunc[22:shape[0], 12:32, 10:24] = True
    p_trunc = extract_sinus_floor_rbh_profile(sinus_trunc, bone, aff0, stations0, up0)
    assert p_trunc.sinus_fov_truncated is True
    assert "k_max" in p_trunc.sinus_fov_touched_faces
    assert any("biên FOV" in w for w in p_trunc.warnings)
    validate_clean_nested_payload(p_trunc.to_dict(), allow_dicom_geometry_keys=False, allow_iso_utc=False)
    validate_clean_nested_payload(p0.to_dict(), allow_dicom_geometry_keys=False, allow_iso_utc=False)

    # Strict SE(3) equivariance with ALL axes omitted & random SO(3)+t poses (zero world-axis fallback).
    p_def0 = extract_sinus_floor_rbh_profile(sinus, bone, aff0, stations0, max_floor_points_per_side=40)
    rng = np.random.default_rng(77)
    for _ in range(15):
        R_r = Rotation.random(random_state=rng).as_matrix()
        t_r = rng.uniform(-5000.0, 5000.0, size=3)
        T_r = np.eye(4, dtype=np.float64)
        T_r[:3, :3] = R_r
        T_r[:3, 3] = t_r
        p_def1 = extract_sinus_floor_rbh_profile(
            sinus, bone, T_r @ aff0, stations0 @ R_r.T + t_r, max_floor_points_per_side=40
        )
        assert p_def1.draft_ai is True and p_def1.clinician_approval_required is True
        assert p_def1.left_floor_point_count_total == p_def0.left_floor_point_count_total
        assert p_def1.right_floor_point_count_total == p_def0.right_floor_point_count_total
        for s0, s1 in zip(p_def0.stations, p_def1.stations):
            assert s0.rbh_mm is not None and s1.rbh_mm is not None
            assert abs(s1.rbh_mm - s0.rbh_mm) < 1e-6
            assert s1.side == s0.side
            assert s1.protocol_hint == s0.protocol_hint
            assert s1.lateral_window_qc_recommended is s0.lateral_window_qc_recommended
            assert s1.fov_truncated is s0.fov_truncated
            assert s1.warnings == s0.warnings
            assert np.allclose(s1.crest_point_lps, R_r @ np.asarray(s0.crest_point_lps) + t_r, rtol=0.0, atol=1e-6)
            assert np.allclose(
                s1.sinus_floor_point_lps, R_r @ np.asarray(s0.sinus_floor_point_lps) + t_r, rtol=0.0, atol=1e-6
            )
        assert float(np.max(np.linalg.norm(
            np.asarray(p_def1.left_floor_points_lps) - (np.asarray(p_def0.left_floor_points_lps) @ R_r.T + t_r),
            axis=1,
        ))) < 1e-6
        assert float(np.max(np.linalg.norm(
            np.asarray(p_def1.right_floor_points_lps) - (np.asarray(p_def0.right_floor_points_lps) @ R_r.T + t_r),
            axis=1,
        ))) < 1e-6

    # Read-only mask immutability & station FOV truncation accuracy (k=1 False vs k=0 True).
    b_k1 = np.zeros((30, 20, 20), dtype=bool)
    s_k1 = np.zeros((30, 20, 20), dtype=bool)
    b_k1[1:15, 5:15, 5:15] = True
    s_k1[15:25, 5:15, 5:15] = True
    aff_k = _make_affine((0.5, 0.5, 0.5), (0.0, 0.0, 0.0))
    b_k1.setflags(write=False)
    s_k1.setflags(write=False)
    pk1 = extract_sinus_floor_rbh_profile(s_k1, b_k1, aff_k, np.array([[5.0, 5.0, 2.0]]))
    assert pk1.stations[0].fov_truncated is False

    b_k0 = b_k1.copy()
    b_k0[0:1, 5:15, 5:15] = True
    pk0 = extract_sinus_floor_rbh_profile(s_k1, b_k0, aff_k, np.array([[5.0, 5.0, 2.0]]))
    assert pk0.stations[0].fov_truncated is True

    # Sinus completely enclosed by bone clips at sinus entry; bone enclosed by sinus fails closed.
    b_wrap = np.zeros((30, 20, 20), dtype=bool)
    s_in = np.zeros((30, 20, 20), dtype=bool)
    b_wrap[10:25, 5:15, 5:15] = True
    s_in[18:22, 5:15, 5:15] = True
    p_wrap = extract_sinus_floor_rbh_profile(s_in, b_wrap, aff_k, np.array([[5.0, 5.0, 2.0]]))
    assert p_wrap.stations[0].rbh_mm is not None and abs(p_wrap.stations[0].rbh_mm - 4.0) < 0.05
    assert p_wrap.stations[0].protocol_hint == PROTOCOL_CRESTAL_SINUS_LIFT
    assert any("chồng lấn" in w for w in p_wrap.stations[0].warnings)

    b_in = np.zeros((30, 20, 20), dtype=bool)
    s_wrap = np.zeros((30, 20, 20), dtype=bool)
    b_in[14:18, 5:15, 5:15] = True
    s_wrap[10:25, 5:15, 5:15] = True
    p_in = extract_sinus_floor_rbh_profile(s_wrap, b_in, aff_k, np.array([[5.0, 5.0, 2.0]]))
    assert p_in.stations[0].rbh_mm is None
    assert p_in.stations[0].protocol_hint == PROTOCOL_NO_SUBANTRAL_BONE


def test_presets_parity_and_dataclass_invariants():
    presets_dir = Path(__file__).resolve().parents[1] / "config" / "presets"
    canal_preset = json.loads((presets_dir / "canal_bsr_observed.json").read_text(encoding="utf-8"))
    sinus_preset = json.loads((presets_dir / "sinus_bsr_observed.json").read_text(encoding="utf-8"))
    assert canal_preset["preset_source"] == "bsr_observed"
    assert canal_preset["requires_doctor_confirmation"] is True
    assert float(canal_preset["radius_mm"]) == BSR_OBSERVED_CANAL_RADIUS_MM
    assert sinus_preset["preset_source"] == "ivn_synthetic_check"
    assert sinus_preset["requires_doctor_confirmation"] is True
    assert float(sinus_preset["error_budget_mm"]) == SINUS_ERROR_BUDGET_REF_MM

    # Draft-AI, approval, frame, and source invariants fail closed on direct construction.
    shape = (24, 48, 48)
    aff = _make_affine((0.5, 0.5, 0.5), (-12.0, -12.0, -2.0))
    m = np.zeros(shape, dtype=bool)
    _stamp_polyline_tube(m, aff, np.array([[-4.0, 8.0, 2.0], [-4.0, -8.0, 2.0]], dtype=np.float64), 1.4)
    rep = extract_ian_canals_from_mask(m, aff, step_mm=1.0)
    c = rep.canals[0]
    from ivn.ai_anatomy_extractors import (
        IANCanalResult,
        IANExtractionReport,
        SinusFloorRBHProfile,
        SinusFloorRBHStation,
    )
    for bad_kw in (
        {"draft_ai": False},
        {"clinician_approval_required": False},
        {"frame": "RAS"},
        {"source": "manual"},
    ):
        with pytest.raises(AnatomyExtractionError):
            IANCanalResult(**{**c.__dict__, **bad_kw})
        with pytest.raises(AnatomyExtractionError):
            IANExtractionReport(**{**rep.__dict__, **bad_kw})

    st = SinusFloorRBHStation(
        station_index=0,
        arch_station_lps=(0.0, 0.0, 0.0),
        side="left",
        crest_point_lps=None,
        sinus_floor_point_lps=None,
        sinus_lumen_entry_lps=None,
        mucosa_gap_mm=None,
        rbh_mm=None,
        protocol_hint=PROTOCOL_NO_SINUS_OVERLYING,
        lateral_window_qc_recommended=False,
    )
    for bad_kw in ({"draft_ai": False}, {"clinician_approval_required": False}, {"frame": "RAS"}):
        with pytest.raises(AnatomyExtractionError):
            SinusFloorRBHStation(**{**st.__dict__, **bad_kw})
    prof = SinusFloorRBHProfile(
        stations=(st,),
        left_floor_points_lps=(),
        right_floor_points_lps=(),
        left_floor_point_count_total=0,
        right_floor_point_count_total=0,
        floor_points_subsampled=False,
        occlusal_up_lps=(0.0, 0.0, 1.0),
        voxel_spacing_mm=(0.5, 0.5, 0.5),
        measured_station_count=0,
        min_rbh_mm=None,
        lateral_window_station_count=0,
        crestal_lift_station_count=0,
        standard_station_count=0,
    )
    for bad_kw in ({"draft_ai": False}, {"clinician_approval_required": False}, {"frame": "RAS"}, {"source": "manual"}):
        with pytest.raises(AnatomyExtractionError):
            SinusFloorRBHProfile(**{**prof.__dict__, **bad_kw})


# ---------------------------------------------------------------------------
# 3. Adversarial Fail-Closed & Static Hygiene Checks
# ---------------------------------------------------------------------------


def test_fail_closed_affines_masks_and_stations():
    shape = (20, 20, 20)
    mask = np.zeros(shape, dtype=bool)
    mask[5:10, 5:10, 5:10] = True
    good_aff = _make_affine((0.5, 0.5, 0.5), (0.0, 0.0, 0.0))
    stations = np.array([[4.0, 4.0, 2.0]], dtype=np.float64)

    # Reflected affine (det < 0)
    refl = good_aff.copy()
    refl[0, 0] = -0.5
    # Sheared affine
    shear = good_aff.copy()
    shear[0, 1] = 0.25
    # Singular affine
    singular = good_aff.copy()
    singular[2, 2] = 0.0
    # NaN / Inf / bad last row
    nan_aff = good_aff.copy()
    nan_aff[0, 3] = float("nan")
    bad_row = good_aff.copy()
    bad_row[3, 0] = 1.0

    for bad in (refl, shear, singular, nan_aff, bad_row, np.eye(3), True):
        with pytest.raises(AnatomyExtractionError):
            extract_ian_canals_from_mask(mask, bad)  # type: ignore[arg-type]
        with pytest.raises(AnatomyExtractionError):
            extract_sinus_floor_rbh_profile(mask, mask, bad, stations, (0.0, 0.0, 1.0))  # type: ignore[arg-type]

    # Empty mask / specks only / negative ints / float mask / 2D mask
    empty = np.zeros(shape, dtype=bool)
    speck = np.zeros(shape, dtype=bool)
    speck[5, 5, 5] = True
    neg_int = np.zeros(shape, dtype=np.int16)
    neg_int[5, 5, 5] = -1
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(empty, good_aff)
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(speck, good_aff, min_voxels=20)
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(neg_int, good_aff)
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(mask.astype(np.float32), good_aff)
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(np.ones((10, 10), dtype=bool), good_aff)
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(mask, good_aff, mandible_mask=np.ones((10, 10, 10), dtype=bool))
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(LabelMap(mask, _make_affine((0.5, 0.5, 0.5), (1.0, 0.0, 0.0))), good_aff)

    # Sinus empty / mismatch / invalid stations / OOB stations
    with pytest.raises(AnatomyExtractionError):
        extract_sinus_floor_rbh_profile(empty, mask, good_aff, stations)
    with pytest.raises(AnatomyExtractionError):
        extract_sinus_floor_rbh_profile(mask, empty, good_aff, stations)
    with pytest.raises(AnatomyExtractionError):
        extract_sinus_floor_rbh_profile(mask, np.ones((10, 10, 10), dtype=bool), good_aff, stations)
    for bad_st in (
        np.empty((0, 3)),
        np.array([1.0, 2.0, 3.0]),
        np.array([[float("nan"), 4.0, 2.0]]),
        np.array([[float("inf"), 4.0, 2.0]]),
        np.array([[100.0, 4.0, 2.0]]),  # out of bounds
        np.array([[-1.0, 4.0, 2.0]]),   # out of bounds
    ):
        with pytest.raises(AnatomyExtractionError):
            extract_sinus_floor_rbh_profile(mask, mask, good_aff, bad_st)

    # Invalid scalar / vector params + collinear / coplanar / left-handed axis triples (no world-axis fallback)
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(mask, good_aff, step_mm=0.0)
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(mask, good_aff, step_mm=True)  # type: ignore[arg-type]
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(mask, good_aff, min_voxels=0)
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(mask, good_aff, occlusal_up_lps=(0.0, 0.0, 0.0))
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(mask, good_aff, occlusal_up_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, 0.0, 1.0))
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(
            mask, good_aff, occlusal_up_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), right_to_left_lps=(-1.0, 0.0, 0.0)
        )
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(
            mask, good_aff, occlusal_up_lps=(0.0, 0.0, 1.0), anterior_dir_lps=(0.0, -1.0, 0.0), right_to_left_lps=(0.0, 1.0, 0.0)
        )
    with pytest.raises(AnatomyExtractionError):
        extract_ian_canals_from_mask(mask, good_aff, occlusal_up_lps=(0.0, 0.0, 1.0), right_to_left_lps=(0.0, 0.0, 1.0))
    with pytest.raises(AnatomyExtractionError):
        extract_sinus_floor_rbh_profile(mask, mask, good_aff, stations, (0.0, 0.0, 0.0))
    with pytest.raises(AnatomyExtractionError):
        extract_sinus_floor_rbh_profile(
            mask, mask, good_aff, stations, (0.0, 0.0, 1.0), anterior_dir_lps=(0.0, 0.0, -1.0)
        )
    with pytest.raises(AnatomyExtractionError):
        extract_sinus_floor_rbh_profile(mask, mask, good_aff, stations, ray_step_mm=1e-9)

    # Deriving anterior_dir_lps from (occlusal_up_lps, right_to_left_lps) yields exact right-handed LPS triple.
    p_rl = extract_sinus_floor_rbh_profile(
        mask, mask, good_aff, stations, (0.0, 0.0, 1.0), right_to_left_lps=(1.0, 0.0, 0.0)
    )
    assert p_rl.draft_ai is True


def test_module_py39_ast_zero_gui_vtk_network_and_no_bare_except():
    source = _MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_MODULE_PATH), feature_version=(3, 9))

    forbidden_tops = {
        "vtk",
        "slicer",
        "qt",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "requests",
        "urllib",
        "socket",
        "http",
        "subprocess",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] not in forbidden_tops
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] not in forbidden_tops
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "bare except forbidden"
            if len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Continue)):
                raise AssertionError("except: pass/continue forbidden")
            if (
                len(node.body) == 1
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and node.body[0].value.value is Ellipsis
            ):
                raise AssertionError("except: ... forbidden")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for side in (node.left, node.right):
                if (
                    isinstance(side, ast.UnaryOp)
                    and isinstance(side.op, ast.USub)
                    and isinstance(side.operand, ast.Constant)
                    and side.operand.value == 1
                ):
                    raise AssertionError("inline '* -1' coordinate flip forbidden")

    # Zero hardcoded world-axis fallback symbols left in module.
    for forbidden_sym in ("_DEFAULT_OCCLUSAL_UP_LPS", "_DEFAULT_ANTERIOR_DIR_LPS", "_DEFAULT_RIGHT_TO_LEFT_LPS"):
        assert forbidden_sym not in source


# ---------------------------------------------------------------------------
# 4. R2 Audit Regression Tests (ALL 7 Codex P1 + 3 P2 Counterexamples)
# ---------------------------------------------------------------------------


def _audit_pose(angles_deg: Tuple[float, float, float]) -> np.ndarray:
    return _make_se3(angles_deg, (900.0, -720.0, 960.0))


def test_r2_p1_1_half_voxel_interface_se3_single_and_batch():
    """Half-voxel stepped-floor station stays identical across SE(3) poses (single & batch)."""
    B = np.zeros((50, 16, 16), dtype=bool)
    S = np.zeros_like(B)
    B[4:10, 2:14, 2:8] = True
    B[4:24, 2:14, 8:14] = True
    S[10:46, 3:13, 3:8] = True
    S[24:46, 3:13, 8:13] = True
    A = np.diag([0.5, 0.5, 0.5, 1.0])
    P = np.array([[3.75, 3.0, 1.5]], dtype=np.float64)
    P_batch = np.array([[3.75, 3.0, 1.5], [2.5, 3.0, 1.5], [5.0, 3.0, 1.5]], dtype=np.float64)

    T1 = _audit_pose((22.0, -18.0, 35.0))
    T2 = _audit_pose((27.0, -41.0, 118.0))
    rng = np.random.default_rng(25019)
    poses = [T1, T2] + [_audit_pose(tuple(float(v) for v in rng.uniform(-180.0, 180.0, 3))) for _ in range(10)]

    p0 = extract_sinus_floor_rbh_profile(S, B, A, P)
    s0 = p0.stations[0]
    assert s0.rbh_mm is not None and abs(s0.rbh_mm - 3.25) < 1e-9
    assert s0.protocol_hint == PROTOCOL_LATERAL_WINDOW_SINUS_LIFT
    assert s0.lateral_window_qc_recommended is True
    assert len(s0.warnings) == 1

    pb0 = extract_sinus_floor_rbh_profile(S, B, A, P_batch)
    assert pb0.stations[0].protocol_hint == s0.protocol_hint
    assert pb0.stations[0].rbh_mm == s0.rbh_mm
    assert pb0.stations[0].lateral_window_qc_recommended is s0.lateral_window_qc_recommended

    for T in poses:
        R, t = T[:3, :3], T[:3, 3]
        p1 = extract_sinus_floor_rbh_profile(S, B, T @ A, P @ R.T + t)
        s1 = p1.stations[0]
        assert s1.protocol_hint == s0.protocol_hint
        assert s1.lateral_window_qc_recommended is s0.lateral_window_qc_recommended
        assert s1.warnings == s0.warnings
        assert s1.rbh_mm is not None and abs(s1.rbh_mm - s0.rbh_mm) < 1e-9
        assert float(np.linalg.norm(np.asarray(s1.crest_point_lps) - (R @ np.asarray(s0.crest_point_lps) + t))) < 1e-6
        assert float(np.linalg.norm(
            np.asarray(s1.sinus_floor_point_lps) - (R @ np.asarray(s0.sinus_floor_point_lps) + t)
        )) < 1e-6

    # Explicit rotated anatomical axes match default behavior identically.
    R1, t1 = T1[:3, :3], T1[:3, 3]
    p1_exp = extract_sinus_floor_rbh_profile(
        S, B, T1 @ A, P @ R1.T + t1,
        occlusal_up_lps=R1 @ np.array([0.0, 0.0, 1.0]),
        anterior_dir_lps=R1 @ np.array([0.0, -1.0, 0.0]),
        right_to_left_lps=R1 @ np.array([1.0, 0.0, 0.0]),
    )
    assert p1_exp.stations[0].protocol_hint == s0.protocol_hint
    assert p1_exp.stations[0].lateral_window_qc_recommended is s0.lateral_window_qc_recommended
    assert p1_exp.stations[0].rbh_mm is not None and abs(p1_exp.stations[0].rbh_mm - s0.rbh_mm) < 1e-9

    # Batch under T1 matches original batch station-by-station.
    pb1 = extract_sinus_floor_rbh_profile(S, B, T1 @ A, P_batch @ R1.T + t1)
    assert pb1.lateral_window_station_count == pb0.lateral_window_station_count
    assert pb1.crestal_lift_station_count == pb0.crestal_lift_station_count
    assert pb1.standard_station_count == pb0.standard_station_count
    for a, b in zip(pb0.stations, pb1.stations):
        assert a.protocol_hint == b.protocol_hint
        assert a.lateral_window_qc_recommended is b.lateral_window_qc_recommended
        assert a.warnings == b.warnings
        assert a.rbh_mm is not None and b.rbh_mm is not None and abs(a.rbh_mm - b.rbh_mm) < 1e-9


def test_r2_p1_2_exact_4mm_and_8mm_slabs_se3_and_strict_classifier():
    """Exact 4 mm and 8 mm slabs keep tier/counts/QC under SE(3); scalar classifier stays strict."""
    assert classify_rbh_protocol_hint(float(np.nextafter(4.0, 0.0))) == PROTOCOL_LATERAL_WINDOW_SINUS_LIFT
    assert classify_rbh_protocol_hint(4.0) == PROTOCOL_CRESTAL_SINUS_LIFT
    assert classify_rbh_protocol_hint(float(np.nextafter(8.0, 0.0))) == PROTOCOL_CRESTAL_SINUS_LIFT
    assert classify_rbh_protocol_hint(8.0) == PROTOCOL_STANDARD_IMPLANT

    T1 = _audit_pose((22.0, -18.0, 35.0))
    T2 = _audit_pose((27.0, -41.0, 118.0))
    rng = np.random.default_rng(25019)
    poses = [np.eye(4, dtype=np.float64), T1, T2] + [
        _audit_pose(tuple(float(v) for v in rng.uniform(-180.0, 180.0, 3))) for _ in range(10)
    ]

    for n, s, exp_rbh, exp_hint, exp_crestal, exp_std in (
        (8, 0.5, 4.0, PROTOCOL_CRESTAL_SINUS_LIFT, 1, 0),
        (20, 0.4, 8.0, PROTOCOL_STANDARD_IMPLANT, 0, 1),
    ):
        B = np.zeros((50, 15, 15), dtype=bool)
        S = np.zeros_like(B)
        B[4 : 4 + n, 2:13, 2:13] = True
        S[4 + n : 48, 3:12, 3:12] = True
        A = np.diag([s, s, s, 1.0])
        P = np.array([[5.0, 5.0, 3.0]], dtype=np.float64) * s
        for T in poses:
            R, t = T[:3, :3], T[:3, 3]
            prof = extract_sinus_floor_rbh_profile(S, B, T @ A, P @ R.T + t)
            st = prof.stations[0]
            assert st.rbh_mm == exp_rbh
            assert st.protocol_hint == exp_hint
            assert st.lateral_window_qc_recommended is False
            assert prof.lateral_window_station_count == 0
            assert prof.crestal_lift_station_count == exp_crestal
            assert prof.standard_station_count == exp_std


def test_r2_p1_3_oblique_canal_dijkstra_se3_equivariance():
    """Oblique cylinder yields bit-identical graph path, radii, and exit tangent under T1/T2/SO(3)."""
    kk, jj, ii = np.meshgrid(np.arange(23), np.arange(73), np.arange(33), indexing="ij")
    x = ii * 0.5 - 3.0
    y = jj * 0.5 - 33.0
    z = kk * 0.5 - 3.0
    u = (10.0 * x - 30.0 * y + 5.0 * z) / 1025.0
    canal_mask = (0.0 <= u) & (u <= 1.0) & ((x - 10.0 * u) ** 2 + (y + 30.0 * u) ** 2 + (z - 5.0 * u) ** 2 <= 1.4 ** 2)
    assert int(canal_mask.sum()) == 1573

    A = np.diag([0.5, 0.5, 0.5, 1.0])
    T1 = _audit_pose((22.0, -18.0, 35.0))
    T2 = _audit_pose((27.0, -41.0, 118.0))
    rng = np.random.default_rng(25019)
    poses = [T1, T2] + [_audit_pose(tuple(float(v) for v in rng.uniform(-180.0, 180.0, 3))) for _ in range(10)]

    c0 = extract_ian_canals_from_mask(canal_mask, A, step_mm=1.0).canals[0]
    for T in poses:
        R, t = T[:3, :3], T[:3, 3]
        c1 = extract_ian_canals_from_mask(canal_mask, T @ A, step_mm=1.0).canals[0]
        assert len(c1.centerline_lps) == len(c0.centerline_lps)
        assert abs(c1.total_length_mm - c0.total_length_mm) < 1e-6
        assert float(np.max(np.linalg.norm(
            np.asarray(c1.centerline_lps) - (np.asarray(c0.centerline_lps) @ R.T + t), axis=1
        ))) < 1e-6
        assert float(np.max(np.abs(np.asarray(c1.radii_mm) - np.asarray(c0.radii_mm)))) < 1e-6
        assert float(np.linalg.norm(
            np.asarray(c1.mental_foramen_exit_tangent_lps) - R @ np.asarray(c0.mental_foramen_exit_tangent_lps)
        )) < 1e-6

    # Also verify with explicit rotated axes under T2.
    R2 = T2[:3, :3]
    c2_exp = extract_ian_canals_from_mask(
        canal_mask,
        T2 @ A,
        occlusal_up_lps=R2 @ np.array([0.0, 0.0, 1.0]),
        anterior_dir_lps=R2 @ np.array([0.0, -1.0, 0.0]),
        right_to_left_lps=R2 @ np.array([1.0, 0.0, 0.0]),
        step_mm=1.0,
    ).canals[0]
    assert float(np.max(np.linalg.norm(
        np.asarray(c2_exp.centerline_lps) - (np.asarray(c0.centerline_lps) @ R2.T + T2[:3, 3]), axis=1
    ))) < 1e-6

    # Anisotropic non-dyadic spacing (0.3, 0.3, 0.9) also remains SE(3)-equivariant.
    A_aniso = np.diag([0.3, 0.3, 0.9, 1.0])
    ca0 = extract_ian_canals_from_mask(canal_mask, A_aniso, step_mm=1.0).canals[0]
    ca2 = extract_ian_canals_from_mask(canal_mask, T2 @ A_aniso, step_mm=1.0).canals[0]
    assert float(np.max(np.linalg.norm(
        np.asarray(ca2.centerline_lps) - (np.asarray(ca0.centerline_lps) @ R2.T + T2[:3, 3]), axis=1
    ))) < 1e-6


def test_r2_p1_4_superior_exit_no_false_anterior_loop_and_vertical_fallback():
    """Short descending ramus + superior exit never creates a false anterior loop."""
    shape = (39, 39, 13)
    aff = _make_affine((0.5, 0.5, 0.5), (-3.0, 4.0, -3.0))
    pts = np.array(
        [[0.0, 20.0, 13.0], [0.0, 20.0, 2.0], [0.0, 18.0, 0.0], [0.0, 10.0, 0.0], [0.0, 7.0, 4.0]],
        dtype=np.float64,
    )
    m = np.zeros(shape, dtype=bool)
    _stamp_polyline_tube(m, aff, pts, radius_mm=1.25, flat_caps=True)
    assert int(m.sum()) == 1137

    rep_def = extract_ian_canals_from_mask(m, aff)
    c_def = rep_def.canals[0]
    assert c_def.anterior_loop_length_mm == 0.0
    assert c_def.anterior_loop_present is False
    assert c_def.anterior_loop_apex_lps is None
    assert not any("Quai trước lỗ cằm" in w for w in c_def.warnings)

    # Pure SE(3) invariance of this negative control.
    T2 = _audit_pose((27.0, -41.0, 118.0))
    c_t2 = extract_ian_canals_from_mask(m, T2 @ aff).canals[0]
    assert c_t2.anterior_loop_length_mm == 0.0
    assert c_t2.anterior_loop_present is False
    assert c_t2.anterior_loop_apex_lps is None

    # Purely vertical tube uses validated in-plane affine fallback with explicit warning (never vertical 3D vector).
    vert = np.zeros((30, 15, 15), dtype=bool)
    vert[4:26, 6:9, 6:9] = True
    c_v = extract_ian_canals_from_mask(vert, np.diag([0.5, 0.5, 0.5, 1.0]), step_mm=1.0).canals[0]
    assert c_v.anterior_loop_length_mm == 0.0
    assert c_v.anterior_loop_present is False
    assert c_v.anterior_loop_apex_lps is None
    assert any("hướng trước theo affine" in w for w in c_v.warnings)
    validate_clean_nested_payload(c_v.to_dict(), allow_dicom_geometry_keys=False, allow_iso_utc=False)


def test_r2_p1_5_rejected_sinus_speck_does_not_drive_rbh_or_mutate_mask():
    """One-voxel rejected sinus speck produces null RBH & no_sinus_overlying without mutating mask."""
    B = np.zeros((50, 16, 32), dtype=bool)
    S = np.zeros_like(B)
    B[4:24, 2:14, 2:30] = True
    S[24:46, 3:13, 18:28] = True
    S[24, 6, 6] = True
    S_snap = S.copy()
    A = np.diag([0.5, 0.5, 0.5, 1.0])
    P = np.array([[3.0, 3.0, 1.5]], dtype=np.float64)

    prof = extract_sinus_floor_rbh_profile(S, B, A, P, min_sinus_voxels=20)
    assert np.array_equal(S, S_snap)
    assert bool(S[24, 6, 6]) is True
    assert prof.left_floor_point_count_total == 100
    assert prof.right_floor_point_count_total == 0
    assert prof.measured_station_count == 0
    assert prof.standard_station_count == 0
    st = prof.stations[0]
    assert st.rbh_mm is None
    assert st.protocol_hint == PROTOCOL_NO_SINUS_OVERLYING
    assert st.lateral_window_qc_recommended is False
    validate_clean_nested_payload(prof.to_dict(), allow_dicom_geometry_keys=False, allow_iso_utc=False)


def test_r2_p1_6_zero_echo_mask_and_affine_metadata_errors():
    """Structured dtypes, custom class names, and bad affine dtypes never echo into errors."""
    A = np.diag([0.5, 0.5, 0.5, 1.0])
    good_m = np.zeros((3, 3, 3), dtype=bool)
    good_m[1, 1, 1] = True
    P = np.array([[0.5, 0.5, 0.5]], dtype=np.float64)

    for marker in ("PatientName^SYNTHETIC", "HU=777"):
        bad = np.zeros((3, 3, 3), dtype=[(marker, "u1")])
        bad_aff = np.zeros((4, 4), dtype=[(marker, "f8")])
        for fn in (
            lambda: extract_ian_canals_from_mask(bad, A),
            lambda: extract_sinus_floor_rbh_profile(bad, good_m, A, P),
            lambda: extract_sinus_floor_rbh_profile(good_m, bad, A, P),
            lambda: extract_ian_canals_from_mask(good_m, bad_aff),
            lambda: extract_sinus_floor_rbh_profile(good_m, good_m, bad_aff, P),
        ):
            with pytest.raises(AnatomyExtractionError) as exc_info:
                fn()
            msg = str(exc_info.value)
            assert marker not in msg
            validate_clean_nested_payload({"err": msg}, allow_dicom_geometry_keys=False, allow_iso_utc=False)

        # Custom class name containing marker must never be echoed.
        hostile_cls = type(marker, (), {})
        with pytest.raises(AnatomyExtractionError) as exc_info:
            extract_ian_canals_from_mask(hostile_cls(), A)  # type: ignore[arg-type]
        assert marker not in str(exc_info.value)


def test_r2_p1_7_and_p2_3_dataclass_guard_and_required_source():
    """All four public result dataclasses reject forbidden text, bad enums, EvilStr, and source=None."""
    import dataclasses

    from ivn.ai_anatomy_extractors import (
        IANCanalResult,
        IANExtractionReport,
        SinusFloorRBHProfile,
        SinusFloorRBHStation,
    )

    A = np.diag([0.5, 0.5, 0.5, 1.0])
    m = np.zeros((24, 48, 48), dtype=bool)
    _stamp_polyline_tube(m, A, np.array([[6.0, 20.0, 6.0], [6.0, 4.0, 6.0]], dtype=np.float64), 1.4)
    rep = extract_ian_canals_from_mask(m, A, step_mm=1.0)
    canal = rep.canals[0]

    B = np.zeros((30, 16, 16), dtype=bool)
    S = np.zeros_like(B)
    B[4:12, 2:14, 2:14] = True
    S[12:26, 3:13, 3:13] = True
    prof = extract_sinus_floor_rbh_profile(S, B, A, np.array([[3.0, 3.0, 1.0]], dtype=np.float64))
    station = prof.stations[0]

    class EvilStr(str):
        pass

    for marker in ("PatientName^SYNTHETIC", "HU=777"):
        for obj in (canal, rep, station, prof):
            with pytest.raises(AnatomyExtractionError) as exc_info:
                dataclasses.replace(obj, warnings=(marker,)).to_dict()
            assert marker not in str(exc_info.value)

            # Even bypassing __post_init__ must fail closed inside to_dict().
            tampered = dataclasses.replace(obj)
            object.__setattr__(tampered, "warnings", (marker,))
            with pytest.raises(AnatomyExtractionError) as exc_info2:
                tampered.to_dict()
            assert marker not in str(exc_info2.value)

        with pytest.raises(AnatomyExtractionError) as exc_info:
            dataclasses.replace(canal, side=marker).to_canal_path()
        assert marker not in str(exc_info.value)

        tampered_c = dataclasses.replace(canal)
        object.__setattr__(tampered_c, "side", marker)
        with pytest.raises(AnatomyExtractionError) as exc_info2:
            tampered_c.to_canal_path()
        assert marker not in str(exc_info2.value)

        with pytest.raises(AnatomyExtractionError):
            dataclasses.replace(station, protocol_hint=marker)
        with pytest.raises(AnatomyExtractionError):
            dataclasses.replace(prof, sinus_fov_touched_faces=(marker,))

    # Subclass str rejected on enums and warnings.
    with pytest.raises(AnatomyExtractionError):
        dataclasses.replace(canal, side=EvilStr("left"))
    with pytest.raises(AnatomyExtractionError):
        dataclasses.replace(station, warnings=(EvilStr("ok"),))

    # P2-3: source=None rejected on canal, IAN report, and sinus profile (including bypass).
    for obj in (canal, rep, prof):
        with pytest.raises(AnatomyExtractionError):
            dataclasses.replace(obj, source=None).to_dict()  # type: ignore[arg-type]
        tampered = dataclasses.replace(obj)
        object.__setattr__(tampered, "source", None)
        with pytest.raises(AnatomyExtractionError):
            tampered.to_dict()

    # Large >1000-point sinus profile passes recursive payload guard cleanly.
    BL = np.zeros((20, 40, 80), dtype=bool)
    SL = np.zeros_like(BL)
    BL[2:8, 2:38, 2:78] = True
    SL[8:18, 4:36, 4:36] = True
    SL[8:18, 4:36, 44:76] = True
    prof_big = extract_sinus_floor_rbh_profile(
        SL, BL, A, np.array([[10.0, 10.0, 2.0]], dtype=np.float64), max_floor_points_per_side=2000
    )
    payload_big = prof_big.to_dict()
    assert payload_big["left_floor_point_count_total"] > 500
    assert payload_big["right_floor_point_count_total"] > 500

    # Clean instances still convert to CanalPath and serialize.
    assert isinstance(canal.to_canal_path(), CanalPath)
    assert IANCanalResult(**canal.__dict__).to_dict()["source"] == "from_mask"
    assert IANExtractionReport(**rep.__dict__).to_dict()["source"] == "from_mask"
    assert SinusFloorRBHStation(**station.__dict__).to_dict()["draft_ai"] is True
    assert SinusFloorRBHProfile(**prof.__dict__).to_dict()["source"] == "from_mask"


def test_r2_p2_1_merged_sinus_midline_split_se3_deterministic():
    """Single merged sinus keeps 45/36 counts and exact ordered point sets under T1/T2/SO(3)."""
    B = np.zeros((40, 15, 15), dtype=bool)
    S = np.zeros_like(B)
    B[4:12, 2:13, 2:13] = True
    S[12:38, 3:12, 3:12] = True
    A = np.diag([0.5, 0.5, 0.5, 1.0])
    P = np.array([[3.0, 3.0, 1.0]], dtype=np.float64)

    T1 = _audit_pose((22.0, -18.0, 35.0))
    T2 = _audit_pose((27.0, -41.0, 118.0))
    rng = np.random.default_rng(25019)
    poses = [T1, T2] + [_audit_pose(tuple(float(v) for v in rng.uniform(-180.0, 180.0, 3))) for _ in range(10)]

    q0 = extract_sinus_floor_rbh_profile(S, B, A, P)
    assert q0.left_floor_point_count_total == 45
    assert q0.right_floor_point_count_total == 36
    lf0 = np.asarray(q0.left_floor_points_lps)
    rf0 = np.asarray(q0.right_floor_points_lps)
    for T in poses:
        R, t = T[:3, :3], T[:3, 3]
        q1 = extract_sinus_floor_rbh_profile(S, B, T @ A, P @ R.T + t)
        assert q1.left_floor_point_count_total == 45
        assert q1.right_floor_point_count_total == 36
        assert float(np.max(np.linalg.norm(np.asarray(q1.left_floor_points_lps) - (lf0 @ R.T + t), axis=1))) < 1e-6
        assert float(np.max(np.linalg.norm(np.asarray(q1.right_floor_points_lps) - (rf0 @ R.T + t), axis=1))) < 1e-6


def test_r2_p2_2_anterior_loop_independent_of_output_decimation():
    """Anterior loop overhang and exit tangent are measured on the dense curve, even at step_mm=45."""
    shape = (25, 85, 17)
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    pts = [[4.0, 38.0, 3.0], [4.0, 6.0, 3.0]]
    for theta in np.linspace(-0.5 * math.pi, 0.5 * math.pi, 31)[1:]:
        pts.append([4.0, 6.0 - 3.0 * math.cos(theta), 6.0 + 3.0 * math.sin(theta)])
    pts.append([4.0, 8.0, 9.0])
    m = np.zeros(shape, dtype=bool)
    _stamp_polyline_tube(m, aff, np.asarray(pts, dtype=np.float64), radius_mm=1.4, flat_caps=True)

    c1 = extract_ian_canals_from_mask(m, aff, step_mm=1.0).canals[0]
    c45 = extract_ian_canals_from_mask(m, aff, step_mm=45.0).canals[0]
    assert len(c45.centerline_lps) == 2
    assert c45.anterior_loop_present is True
    assert abs(c45.anterior_loop_length_mm - 5.0) < 0.25
    assert abs(c45.anterior_loop_length_mm - c1.anterior_loop_length_mm) < 1e-9
    assert c45.mental_foramen_exit_tangent_lps[1] > 0.9
    assert np.allclose(
        c45.mental_foramen_exit_tangent_lps, c1.mental_foramen_exit_tangent_lps, rtol=0.0, atol=1e-9
    )
