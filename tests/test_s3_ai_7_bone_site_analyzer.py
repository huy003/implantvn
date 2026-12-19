"""Comprehensive unit, SE(3)-invariance, and adversarial tests for S3-AI-7.

Tests ``ivn.ai_bone_site_analyzer`` across:
1. Automated edentulous site detection (single/multi bounded, distal free-end, full arch).
2. Non-destructive virtual tooth extraction, IOS excision & immediate socket engagement.
3. Misch D1-D4 calibrated bone quality profiling vs uncalibrated CBCT fail-safe.
4. Strict SE(3) equivariance/invariance, fail-closed rejection, JSON/PHI/AST-3.9 checks.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import pytest

from ivn.ai_bone_site_analyzer import (
    LOWER_ARCH_FDI,
    NON_CALIBRATED_MISCH_CLASS,
    SUBCRESTAL_DEPTHS_MM,
    UPPER_ARCH_FDI,
    BoneSiteProfile,
    EdentulousSite,
    ImmediateSocketEngagement,
    SocketProfile,
    VirtualExtractionResult,
    analyze_site_bone_profile,
    apply_virtual_extraction,
    detect_edentulous_sites,
    estimate_immediate_socket_engagement,
)


def _rot_axis_angle(axis: Tuple[float, float, float], deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / float(np.linalg.norm(u))
    th = math.radians(deg)
    k = np.array([
        [0.0, -u[2], u[1]],
        [u[2], 0.0, -u[0]],
        [-u[1], u[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(th) * k + (1.0 - math.cos(th)) * (k @ k)


def _random_rotation_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(mat)
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    assert math.isclose(float(np.linalg.det(q)), 1.0, abs_tol=1e-12)
    assert np.allclose(q @ q.T, np.eye(3), atol=1e-12)
    return q


def _make_rigid(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat


def _build_horseshoe_arch_positions(
    arch: str,
    *,
    width_mm: float = 28.0,
    depth_mm: float = 42.0,
    z_mm: float = 0.0,
) -> Tuple[Dict[int, Tuple[float, float, float]], np.ndarray]:
    """Build an idealized anatomical horseshoe arch ordered right-to-left in CBCT_LPS.

    X: right(-) -> left(+), Y: anterior(-) -> posterior(+), Z: inferior(-) -> superior(+).
    """
    fdis = UPPER_ARCH_FDI if arch == "upper" else LOWER_ARCH_FDI
    # Parameter u in [-1, 1] maps right molar (-1) -> midline (0) -> left molar (+1).
    u_vals = np.linspace(-1.0, 1.0, 16)
    positions: Dict[int, Tuple[float, float, float]] = {}
    for fdi, u in zip(fdis, u_vals):
        x = width_mm * math.sin(0.5 * math.pi * float(u))
        y = -0.5 * depth_mm + depth_mm * (1.0 - math.cos(0.5 * math.pi * float(u)))
        positions[fdi] = (x, y, z_mm)

    u_dense = np.linspace(-1.0, 1.0, 81)
    curve = np.column_stack([
        width_mm * np.sin(0.5 * math.pi * u_dense),
        -0.5 * depth_mm + depth_mm * (1.0 - np.cos(0.5 * math.pi * u_dense)),
        np.full_like(u_dense, z_mm),
    ])
    return positions, curve


def _transform_teeth(
    teeth: Dict[int, Dict[str, object]],
    rot: np.ndarray,
    trans: np.ndarray,
) -> Dict[int, Dict[str, object]]:
    out: Dict[int, Dict[str, object]] = {}
    for fdi, info in teeth.items():
        new_info = dict(info)
        c = np.asarray(info["centroid_lps_mm"], dtype=np.float64)
        new_info["centroid_lps_mm"] = tuple((rot @ c + trans).tolist())
        out[fdi] = new_info
    return out


def _make_ridge_volume(
    *,
    shape_kji: Tuple[int, int, int] = (60, 60, 40),
    spacing_xyz: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    origin_lps: Tuple[float, float, float] = (-10.0, -15.0, 0.0),
    crest_z_mm: float = 22.0,
    floor_z_mm: float = 6.0,
    half_width_buccal_mm: float = 4.0,
    half_width_lingual_mm: float = 4.0,
    buccal_cort_mm: float = 2.0,
    lingual_cort_mm: float = 1.5,
    cort_hu: float = 1400.0,
    trab_hu: float = 550.0,
    bg_hu: float = -1000.0,
    slope_per_mm: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic alveolar ridge centered at x=0, y=0; +Y is buccal, +Z is occlusal."""
    nk, nj, ni = shape_kji
    sx, sy, sz = spacing_xyz
    aff = np.diag([sx, sy, sz, 1.0]).astype(np.float64)
    aff[:3, 3] = np.asarray(origin_lps, dtype=np.float64)

    xs = origin_lps[0] + np.arange(ni, dtype=np.float64) * sx
    ys = origin_lps[1] + np.arange(nj, dtype=np.float64) * sy
    zs = origin_lps[2] + np.arange(nk, dtype=np.float64) * sz
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

    depth = crest_z_mm - Z
    in_vert = (Z <= crest_z_mm + 1e-9) & (Z >= floor_z_mm - 1e-9)
    buccal_edge = half_width_buccal_mm + slope_per_mm * np.maximum(0.0, depth)
    lingual_edge = -half_width_lingual_mm - slope_per_mm * np.maximum(0.0, depth)
    in_lat = (Y <= buccal_edge + 1e-9) & (Y >= lingual_edge - 1e-9) & (np.abs(X) <= 8.0)
    bone_mask = in_vert & in_lat

    in_buccal_cort = bone_mask & (Y >= (buccal_edge - buccal_cort_mm) - 1e-9) & (buccal_cort_mm > 0.0)
    in_lingual_cort = bone_mask & (Y <= (lingual_edge + lingual_cort_mm) + 1e-9) & (lingual_cort_mm > 0.0)

    vol = np.full(shape_kji, bg_hu, dtype=np.float64)
    vol[bone_mask] = trab_hu
    vol[in_buccal_cort | in_lingual_cort] = cort_hu
    return vol, aff, bone_mask


def _assert_json_clean(payload: dict) -> None:
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    decoded = json.loads(raw)
    assert decoded == payload
    assert not re.search(r"[/](?:Users|home|Volumes|tmp)[/]|[A-Za-z]:\\", raw)
    assert not re.search(r"\b(?:MRN|SSN|DOB|CCCD|CMND|PatientName|PatientID)\b", raw, re.IGNORECASE)
    assert payload.get("draft_ai") is True
    assert payload.get("clinician_approval_required") is True


# =============================================================================
# 1. Edentulous Site Detection Tests
# =============================================================================


def test_detect_single_bounded_lower_and_upper_frames() -> None:
    pos_low, _ = _build_horseshoe_arch_positions("lower", z_mm=0.0)
    present_low = {
        fdi: {"centroid_lps_mm": pt, "mesial_distal_mm": 6.0}
        for fdi, pt in pos_low.items()
        if fdi != 46
    }
    sites_low = detect_edentulous_sites(present_low, arch="lower")
    assert len(sites_low) == 1
    site = sites_low[0]
    assert isinstance(site, EdentulousSite)
    assert site.site_id == "lower_46"
    assert site.arch == "lower"
    assert site.missing_fdi == (46,)
    assert site.site_kind == "single_bounded"
    assert site.mesial_fdi == 45
    assert site.distal_fdi == 47
    assert site.mesial_distal_span_mm > 4.5
    assert 0.8 <= site.confidence_0_1 <= 1.0
    # Lower occlusal normal points superiorly (+Z); right molar buccal normal points -X.
    assert site.occlusal_normal_lps[2] > 0.999
    assert site.buccal_normal_lps[0] < -0.5
    # Verify strict orthonormality.
    t, b, o = (np.asarray(site.arch_tangent_lps), np.asarray(site.buccal_normal_lps), np.asarray(site.occlusal_normal_lps))
    for v in (t, b, o):
        assert math.isclose(float(np.linalg.norm(v)), 1.0, abs_tol=1e-9)
    assert abs(float(np.dot(t, b))) < 1e-9
    assert abs(float(np.dot(t, o))) < 1e-9
    assert abs(float(np.dot(b, o))) < 1e-9
    _assert_json_clean(site.to_dict())

    # Upper arch single bounded gap at 16: occlusal normal points inferiorly (-Z).
    pos_up, _ = _build_horseshoe_arch_positions("upper", z_mm=15.0)
    present_up = {fdi: {"centroid_lps_mm": pt, "mesial_distal_mm": 6.0} for fdi, pt in pos_up.items() if fdi != 16}
    sites_up = detect_edentulous_sites(present_up, arch="upper")
    assert len(sites_up) == 1
    assert sites_up[0].missing_fdi == (16,)
    assert sites_up[0].mesial_fdi == 15
    assert sites_up[0].distal_fdi == 17
    assert sites_up[0].occlusal_normal_lps[2] < -0.999
    assert sites_up[0].buccal_normal_lps[0] < -0.5
    _assert_json_clean(sites_up[0].to_dict())


def test_detect_multi_bounded_cross_midline_and_left_posterior() -> None:
    pos_up, curve_up = _build_horseshoe_arch_positions("upper")
    present_up = {
        fdi: {"centroid_lps_mm": pt, "mesial_distal_mm": 5.5}
        for fdi, pt in pos_up.items()
        if fdi not in (11, 21)
    }
    sites_mid = detect_edentulous_sites(present_up, arch="upper", arch_curve_lps_mm=curve_up)
    assert len(sites_mid) == 1
    s_mid = sites_mid[0]
    assert s_mid.site_kind == "multi_bounded"
    assert s_mid.missing_fdi == (11, 21)
    assert s_mid.mesial_fdi == 12
    assert s_mid.distal_fdi == 22
    # Anterior labial normal points toward -Y in canonical CBCT_LPS.
    assert s_mid.buccal_normal_lps[1] < -0.95
    assert any("đường giữa" in w for w in s_mid.warnings_vi)

    pos_low, curve_low = _build_horseshoe_arch_positions("lower")
    present_low = {
        fdi: {"centroid_lps_mm": pt, "mesial_distal_mm": 5.0}
        for fdi, pt in pos_low.items()
        if fdi not in (35, 36)
    }
    sites_post = detect_edentulous_sites(present_low, arch="lower", arch_curve_lps_mm=curve_low)
    assert len(sites_post) == 1
    s_post = sites_post[0]
    assert s_post.site_kind == "multi_bounded"
    assert s_post.missing_fdi == (35, 36)
    assert s_post.mesial_fdi == 34
    assert s_post.distal_fdi == 37
    # Left posterior buccal normal points toward +X in canonical CBCT_LPS.
    assert s_post.buccal_normal_lps[0] > 0.5


def test_detect_distal_free_end_and_no_false_free_end_without_extension() -> None:
    pos_low, curve_low = _build_horseshoe_arch_positions("lower")
    # Remove posterior 46, 47, 48 on right and 36, 37, 38 on left; curve extends distally.
    present_k1 = {
        fdi: {"centroid_lps_mm": pt, "mesial_distal_mm": 5.5}
        for fdi, pt in pos_low.items()
        if fdi not in (48, 47, 46, 36, 37, 38)
    }
    sites = detect_edentulous_sites(present_k1, arch="lower", arch_curve_lps_mm=curve_low)
    assert len(sites) == 2
    assert all(s.site_kind == "distal_free_end" for s in sites)
    assert all(s.distal_fdi is None for s in sites)
    right_site, left_site = sites
    assert right_site.mesial_fdi == 45
    assert 46 in right_site.missing_fdi
    assert left_site.mesial_fdi == 35
    assert 36 in left_site.missing_fdi
    for s in sites:
        assert s.mesial_distal_span_mm >= 4.5
        _assert_json_clean(s.to_dict())

    # Without arch_curve_lps_mm, distal free-end saddles must NOT be hallucinated.
    assert detect_edentulous_sites(present_k1, arch="lower", arch_curve_lps_mm=None) == ()

    # Present full dentition with curve ending right at 48 and 38 -> zero sites.
    present_full = {fdi: {"centroid_lps_mm": pt, "mesial_distal_mm": 5.0} for fdi, pt in pos_low.items()}
    assert detect_edentulous_sites(present_full, arch="lower", arch_curve_lps_mm=curve_low) == ()


def test_detect_full_arch_edentulous_and_min_gap_filtering() -> None:
    _, curve = _build_horseshoe_arch_positions("upper")
    sites = detect_edentulous_sites({}, arch="upper", arch_curve_lps_mm=curve)
    assert len(sites) == 1
    full = sites[0]
    assert full.site_kind == "full_arch"
    assert full.missing_fdi == UPPER_ARCH_FDI
    assert full.mesial_fdi is None and full.distal_fdi is None
    expected_len = float(np.sum(np.linalg.norm(np.diff(curve, axis=0), axis=1)))
    assert math.isclose(full.mesial_distal_span_mm, expected_len, rel_tol=1e-4)
    assert full.occlusal_normal_lps[2] < -0.999
    _assert_json_clean(full.to_dict())

    # Collapsed space narrower than min_gap_mm must be skipped.
    pos_low, _ = _build_horseshoe_arch_positions("lower")
    present_narrow = {fdi: {"centroid_lps_mm": pt} for fdi, pt in pos_low.items() if fdi != 46}
    # Give bounding teeth large widths so free gap < 4.5 mm.
    present_narrow[47]["mesial_distal_mm"] = 18.0
    present_narrow[45]["mesial_distal_mm"] = 18.0
    assert detect_edentulous_sites(present_narrow, arch="lower", min_gap_mm=4.5) == ()


@pytest.mark.parametrize("seed", [7, 42, 123])
@pytest.mark.parametrize("arch", ["upper", "lower"])
def test_detect_edentulous_sites_exact_se3_invariance(seed: int, arch: str) -> None:
    pos, curve = _build_horseshoe_arch_positions(arch)
    drop = (16, 23, 24, 18, 28) if arch == "upper" else (46, 33, 34, 48, 38)
    present = {fdi: {"centroid_lps_mm": pt, "mesial_distal_mm": 5.0} for fdi, pt in pos.items() if fdi not in drop}

    rot = _random_rotation_so3(seed)
    trans = np.array([175.3, -420.8, 912.4], dtype=np.float64)
    present_rt = _transform_teeth(present, rot, trans)
    curve_rt = (curve @ rot.T) + trans[None, :]

    for use_curve in (True, False):
        ref = detect_edentulous_sites(present, arch=arch, arch_curve_lps_mm=curve if use_curve else None)
        moved = detect_edentulous_sites(present_rt, arch=arch, arch_curve_lps_mm=curve_rt if use_curve else None)
        assert len(ref) == len(moved) >= 2
        for sr, sm in zip(ref, moved):
            assert sr.site_id == sm.site_id
            assert sr.missing_fdi == sm.missing_fdi
            assert sr.site_kind == sm.site_kind
            assert sr.mesial_fdi == sm.mesial_fdi
            assert sr.distal_fdi == sm.distal_fdi
            assert math.isclose(sr.mesial_distal_span_mm, sm.mesial_distal_span_mm, abs_tol=1e-7)
            assert math.isclose(sr.confidence_0_1, sm.confidence_0_1, abs_tol=1e-12)
            assert np.allclose(rot @ np.asarray(sr.center_lps_mm) + trans, np.asarray(sm.center_lps_mm), atol=1e-7)
            assert np.allclose(rot @ np.asarray(sr.arch_tangent_lps), np.asarray(sm.arch_tangent_lps), atol=1e-8)
            assert np.allclose(rot @ np.asarray(sr.buccal_normal_lps), np.asarray(sm.buccal_normal_lps), atol=1e-8)
            assert np.allclose(rot @ np.asarray(sr.occlusal_normal_lps), np.asarray(sm.occlusal_normal_lps), atol=1e-8)


def test_detect_edentulous_sites_dict_order_invariant() -> None:
    pos, curve = _build_horseshoe_arch_positions("lower")
    items = [(fdi, {"centroid_lps_mm": pt, "mesial_distal_mm": 5.2}) for fdi, pt in pos.items() if fdi != 46]
    rng = np.random.default_rng(99)
    perm = rng.permutation(len(items))
    shuffled = {items[i][0]: items[i][1] for i in perm}
    a = detect_edentulous_sites(dict(items), arch="lower", arch_curve_lps_mm=curve)
    b = detect_edentulous_sites(shuffled, arch="lower", arch_curve_lps_mm=curve)
    assert a == b


def test_detect_edentulous_sites_fail_closed_validation() -> None:
    pos_low, curve_low = _build_horseshoe_arch_positions("lower")
    valid_low = {fdi: {"centroid_lps_mm": pt} for fdi, pt in list(pos_low.items())[:5]}

    with pytest.raises(ValueError):
        detect_edentulous_sites(valid_low, arch="mandible")
    with pytest.raises(ValueError):
        detect_edentulous_sites({19: {"centroid_lps_mm": (0.0, 0.0, 0.0)}}, arch="upper")
    with pytest.raises(ValueError):
        detect_edentulous_sites({46: {"centroid_lps_mm": (0.0, 0.0, 0.0)}}, arch="upper")  # arch mismatch
    with pytest.raises(ValueError):
        detect_edentulous_sites({16: {"centroid_lps_mm": (0.0, 0.0, 0.0)}}, arch="lower")  # arch mismatch
    with pytest.raises(ValueError):
        detect_edentulous_sites({True: {"centroid_lps_mm": (0.0, 0.0, 0.0)}}, arch="lower")  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        detect_edentulous_sites(valid_low, arch="lower", min_gap_mm=0.0)
    with pytest.raises(ValueError):
        detect_edentulous_sites(valid_low, arch="lower", min_gap_mm=float("nan"))
    with pytest.raises(ValueError):
        detect_edentulous_sites(valid_low, arch="lower", min_gap_mm=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        detect_edentulous_sites({}, arch="lower", arch_curve_lps_mm=None)
    with pytest.raises(ValueError):
        detect_edentulous_sites({45: {"centroid_lps_mm": (0.0, 0.0, 0.0)}, 47: {"centroid_lps_mm": (15.0, 0.0, 0.0)}}, arch="lower")

    # NaN coordinate
    bad_nan = dict(valid_low)
    bad_nan[48] = {"centroid_lps_mm": (float("nan"), 0.0, 0.0)}
    with pytest.raises(ValueError):
        detect_edentulous_sites(bad_nan, arch="lower")

    # Duplicate tooth centroids
    bad_dup = dict(valid_low)
    bad_dup[47] = {"centroid_lps_mm": bad_dup[48]["centroid_lps_mm"]}
    with pytest.raises(ValueError):
        detect_edentulous_sites(bad_dup, arch="lower")

    # Collinear degenerate curve
    line = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        detect_edentulous_sites({}, arch="lower", arch_curve_lps_mm=line)

    # Duplicate curve points
    bad_curve = curve_low.copy()
    bad_curve[10] = bad_curve[9]
    with pytest.raises(ValueError):
        detect_edentulous_sites(valid_low, arch="lower", arch_curve_lps_mm=bad_curve)

    # Invalid bounds_lps_mm (min > max)
    bad_bounds = dict(valid_low)
    bad_bounds[48] = {"centroid_lps_mm": pos_low[48], "bounds_lps_mm": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])}
    with pytest.raises(ValueError):
        detect_edentulous_sites(bad_bounds, arch="lower")


# =============================================================================
# 2. Virtual Tooth Extraction & Immediate Socket Engagement Tests
# =============================================================================


def _make_tapered_tooth_volume(
    *,
    shape_kji: Tuple[int, int, int] = (50, 40, 40),
    spacing_xyz: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    origin_lps: Tuple[float, float, float] = (-10.0, -10.0, 0.0),
    rot: Optional[np.ndarray] = None,
    trans: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create multi-label volume: 1=bone, 2=IAN, 3=sinus, 11=tapered tooth, 12=adjacent tooth."""
    nk, nj, ni = shape_kji
    sx, sy, sz = spacing_xyz
    vol = np.zeros(shape_kji, dtype=np.int32)
    # Bone slab spanning k in [4..30] (z in 2..15 mm)
    vol[4:31, 10:30, 6:34] = 1
    # IAN canal label
    vol[6:8, 18:22, 6:34] = 2
    # Sinus label
    vol[42:46, 12:28, 10:30] = 3
    # Tapered tooth 11 centered at (i=20, j=20), k in [14..38] (wider crown at high k, narrower apex at low k)
    for k in range(14, 39):
        t = (k - 14) / 24.0  # 0 at apex, 1 at crown
        rad = 1.5 + 3.0 * t
        jj, ii = np.ogrid[:nj, :ni]
        disk = (ii - 20) ** 2 + (jj - 20) ** 2 <= rad ** 2
        vol[k, disk] = 11
    # Adjacent tooth 12 to retain untouched
    vol[18:36, 17:23, 30:35] = 12

    aff = np.diag([sx, sy, sz, 1.0]).astype(np.float64)
    aff[:3, 3] = np.asarray(origin_lps, dtype=np.float64)
    if rot is not None:
        aff = _make_rigid(rot, np.zeros(3) if trans is None else trans) @ aff
    return vol, aff


def test_virtual_extraction_non_destructive_and_ios_excision() -> None:
    vol, aff = _make_tapered_tooth_volume()
    vol_snap = vol.copy()

    # Build a small IOS mesh with retained bone/tooth-12 quads and extracted tooth-11 triangles.
    verts = np.array([
        [0.0, 0.0, 0.0],  # 0 retained (label 12)
        [2.0, 0.0, 0.0],  # 1 retained (label 12)
        [2.0, 2.0, 0.0],  # 2 retained (label 12)
        [0.0, 2.0, 0.0],  # 3 retained (label 12)
        [5.0, 0.0, 0.0],  # 4 tooth 11 (extracted)
        [7.0, 0.0, 0.0],  # 5 tooth 11 (extracted)
        [6.0, 2.0, 0.0],  # 6 tooth 11 (extracted)
        [9.0, 9.0, 0.0],  # 7 orphan retained vertex (unused by kept faces)
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2],  # keep
        [0, 2, 3],  # keep
        [1, 4, 2],  # bridges into extracted -> remove
        [4, 5, 6],  # extracted -> remove
        [0, 0, 1],  # degenerate duplicate vertex -> remove
    ], dtype=np.int64)
    vlabels = np.array([12, 12, 12, 12, 11, 11, 11, 12], dtype=np.int32)
    verts_snap, faces_snap, vlabels_snap = verts.copy(), faces.copy(), vlabels.copy()

    res = apply_virtual_extraction(
        vol,
        [11],
        ios_vertices_mm=verts,
        ios_faces=faces,
        ios_vertex_labels=vlabels,
        affine_lps=aff,
    )
    assert isinstance(res, VirtualExtractionResult)
    # Input arrays strictly unchanged & no shared memory.
    assert np.array_equal(vol, vol_snap)
    assert np.array_equal(verts, verts_snap)
    assert np.array_equal(faces, faces_snap)
    assert np.array_equal(vlabels, vlabels_snap)
    assert not np.shares_memory(res.cleaned_labels, vol)
    assert not res.cleaned_labels.flags.writeable
    assert not res.extracted_mask.flags.writeable

    # Extracted label zeroed; bone (1), IAN (2), sinus (3), tooth 12 preserved verbatim.
    assert np.count_nonzero(res.cleaned_labels == 11) == 0
    for keep_id in (1, 2, 3, 12):
        assert np.array_equal(res.cleaned_labels == keep_id, vol == keep_id)
    assert np.array_equal(res.extracted_mask, vol == 11)
    assert res.extracted_label_ids == (11,)

    # Socket profile analytical checks (tapered crown at high k -> axis points -Z toward apex).
    assert len(res.socket_profiles) == 1
    sp = res.socket_profiles[0]
    assert isinstance(sp, SocketProfile)
    assert sp.label_id == 11
    assert sp.socket_axis_lps[2] < -0.99
    assert math.isclose(sp.socket_depth_mm, 25 * 0.5, abs_tol=0.6)
    assert math.isclose(sp.volume_mm3, float(np.count_nonzero(vol == 11)) * 0.125, rel_tol=1e-12)
    assert sp.crestal_width_mm > 2.0

    # IOS excision checks: 2 valid retained faces, 4 referenced vertices, zero orphans/degenerates.
    assert res.cleaned_ios_vertices_mm is not None
    assert res.cleaned_ios_faces is not None
    assert res.cleaned_ios_faces.shape == (2, 3)
    assert res.cleaned_ios_vertices_mm.shape == (4, 3)
    assert res.removed_ios_face_count == 3
    assert res.removed_ios_vertex_count == 4
    assert int(res.cleaned_ios_faces.min()) >= 0
    assert int(res.cleaned_ios_faces.max()) < len(res.cleaned_ios_vertices_mm)
    assert len(np.unique(res.cleaned_ios_faces)) == len(res.cleaned_ios_vertices_mm)
    _assert_json_clean(res.to_dict())

    # Excising everything yields clean empty (0, 3) mesh arrays.
    res_all = apply_virtual_extraction(
        vol,
        [11, 12],
        ios_vertices_mm=verts,
        ios_faces=faces,
        ios_vertex_labels=vlabels,
        affine_lps=aff,
    )
    assert res_all.cleaned_ios_vertices_mm is not None and res_all.cleaned_ios_vertices_mm.shape == (0, 3)
    assert res_all.cleaned_ios_faces is not None and res_all.cleaned_ios_faces.shape == (0, 3)


def test_virtual_extraction_socket_profile_se3_equivariance() -> None:
    rot = _random_rotation_so3(314)
    trans = np.array([-80.5, 210.2, 55.9], dtype=np.float64)
    vol, aff_ref = _make_tapered_tooth_volume()
    _, aff_rt = _make_tapered_tooth_volume(rot=rot, trans=trans)

    sp_ref = apply_virtual_extraction(vol, [11], affine_lps=aff_ref).socket_profiles[0]
    sp_rt = apply_virtual_extraction(vol, [11], affine_lps=aff_rt).socket_profiles[0]

    assert np.allclose(rot @ np.asarray(sp_ref.socket_centroid_lps_mm) + trans, np.asarray(sp_rt.socket_centroid_lps_mm), atol=1e-9)
    assert np.allclose(rot @ np.asarray(sp_ref.socket_axis_lps), np.asarray(sp_rt.socket_axis_lps), atol=1e-9)
    assert np.allclose(rot @ np.asarray(sp_ref.apical_tip_lps_mm) + trans, np.asarray(sp_rt.apical_tip_lps_mm), atol=1e-9)
    assert math.isclose(sp_ref.socket_depth_mm, sp_rt.socket_depth_mm, abs_tol=1e-9)
    assert math.isclose(sp_ref.crestal_width_mm, sp_rt.crestal_width_mm, abs_tol=1e-9)
    assert math.isclose(sp_ref.volume_mm3, sp_rt.volume_mm3, rel_tol=1e-9)


def test_immediate_socket_engagement_safe_and_risk_cases() -> None:
    # Grid: 0.5 mm isotropic, origin (-10, -10, 0), socket crest at z=16, apex at z=8, axis=(0,0,-1).
    nk, nj, ni = 48, 48, 40
    aff = np.diag([0.5, 0.5, 0.5, 1.0]).astype(np.float64)
    aff[:3, 3] = np.array([-10.0, -10.0, 0.0], dtype=np.float64)
    zs = np.arange(nk, dtype=np.float64) * 0.5
    ys = -10.0 + np.arange(nj, dtype=np.float64) * 0.5
    xs = -10.0 + np.arange(ni, dtype=np.float64) * 0.5
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

    sp = SocketProfile(
        label_id=11,
        socket_centroid_lps_mm=(0.0, 0.0, 12.0),
        socket_axis_lps=(0.0, 0.0, -1.0),
        socket_depth_mm=8.0,
        crestal_width_mm=4.0,
        apical_tip_lps_mm=(0.0, 0.0, 8.0),
        volume_mm3=100.0,
    )
    socket_cavity = (Z > 8.0) & (Z <= 16.0) & ((X ** 2 + Y ** 2) < 2.0 ** 2)

    # Case A: Safe (apical bone z=2..8 -> 6.0 mm, buccal plate y=2..4.5 -> 2.5 mm)
    bone_safe = (Z >= 2.0) & (Z <= 16.0) & (np.abs(X) <= 6.0) & (Y >= -5.0) & (Y <= 4.5) & (~socket_cavity)
    eng_safe = estimate_immediate_socket_engagement(bone_safe, sp, aff, buccal_normal_lps=(0.0, 1.0, 0.0))
    assert isinstance(eng_safe, ImmediateSocketEngagement)
    assert math.isclose(eng_safe.apical_engagement_bone_mm, 6.0, abs_tol=0.6)
    assert math.isclose(eng_safe.buccal_plate_thickness_mm, 2.5, abs_tol=0.6)
    assert not eng_safe.insufficient_apical_engagement
    assert not eng_safe.thin_buccal_plate
    assert not eng_safe.immediate_implant_risk
    assert not eng_safe.buccal_direction_estimated
    _assert_json_clean(eng_safe.to_dict())

    # Case B: Thin buccal plate (2 bone voxels at y=2.0, 2.5 -> 1.0 mm < 1.5 mm)
    bone_thin = (Z >= 2.0) & (Z <= 16.0) & (np.abs(X) <= 6.0) & (Y >= -5.0) & (Y <= 2.5) & (~socket_cavity)
    eng_thin = estimate_immediate_socket_engagement(bone_thin, sp, aff, buccal_normal_lps=(0.0, 1.0, 0.0))
    assert math.isclose(eng_thin.buccal_plate_thickness_mm, 1.0, abs_tol=0.6)
    assert eng_thin.thin_buccal_plate
    assert not eng_thin.insufficient_apical_engagement
    assert eng_thin.immediate_implant_risk
    assert any("thành xương ngoài" in w for w in eng_thin.warnings_vi)

    # Case C: Circumferential fallback when buccal_normal_lps is omitted detects thin 1.0 mm wall.
    eng_est = estimate_immediate_socket_engagement(bone_thin, sp, aff)
    assert eng_est.buccal_direction_estimated
    assert eng_est.thin_buccal_plate
    assert eng_est.immediate_implant_risk

    # Case D: Hazard-limited apical engagement (canal at z=4.0 -> 4.0 - 2.0 safety = 2.0 mm < 3.0 mm)
    haz = np.array([[0.0, 0.0, 4.0], [1.0, 0.0, 4.0], [-1.0, 0.0, 4.0]])
    eng_haz = estimate_immediate_socket_engagement(bone_safe, sp, aff, hazard_points_lps=haz, buccal_normal_lps=(0.0, 1.0, 0.0))
    assert math.isclose(eng_haz.apical_engagement_bone_mm, 2.0, abs_tol=0.3)
    assert eng_haz.insufficient_apical_engagement
    assert eng_haz.immediate_implant_risk
    assert eng_haz.min_hazard_distance_mm is not None and eng_haz.min_hazard_distance_mm < 3.0

    # Case E: Buccal dehiscence (no buccal wall at all).
    bone_deh = (Z >= 2.0) & (Z <= 16.0) & (np.abs(X) <= 6.0) & (Y >= -5.0) & (Y <= 1.5) & (~socket_cavity)
    eng_deh = estimate_immediate_socket_engagement(bone_deh, sp, aff, buccal_normal_lps=(0.0, 1.0, 0.0))
    assert eng_deh.buccal_plate_thickness_mm == 0.0
    assert eng_deh.thin_buccal_plate
    assert eng_deh.immediate_implant_risk


def test_virtual_extraction_and_engagement_fail_closed() -> None:
    vol, aff = _make_tapered_tooth_volume()
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol, [], affine_lps=aff)
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol, [0], affine_lps=aff)
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol, [99], affine_lps=aff)
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol, [True], affine_lps=aff)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol.astype(np.float32), [11], affine_lps=aff)
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol, [11], voxel_spacing_mm=(0.0, 0.5, 0.5))
    # Reflection affine (det=-1) must fail closed.
    bad_aff = aff.copy()
    bad_aff[0, 0] = -bad_aff[0, 0]
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol, [11], affine_lps=bad_aff)
    # Partial IOS args must fail closed.
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol, [11], ios_vertices_mm=np.zeros((3, 3)), affine_lps=aff)
    # Out-of-bounds face index must fail closed.
    with pytest.raises(ValueError):
        apply_virtual_extraction(
            vol, [11],
            ios_vertices_mm=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            ios_faces=np.array([[0, 1, 9]]),
            ios_vertex_labels=np.array([12, 12, 12]),
            affine_lps=aff,
        )


# =============================================================================
# 3. Misch D1-D4 HU Bone Quality & Crestal Morphology Tests
# =============================================================================


@pytest.mark.parametrize(
    ("trab_hu", "cort_hu", "expected_class", "expect_buccal_cort"),
    [
        (1400.0, 1400.0, "D1", 4.125),
        # At the fixed HU >= 800 cortical transition threshold, 1000 HU trabecular D2 stays >= 800 to ridge midline.
        (1000.0, 1400.0, "D2", 4.125),
        (550.0, 1200.0, "D3", 2.0),
        (250.0, 500.0, "D4", 0.0),
    ],
)
def test_analyze_site_bone_profile_misch_d1_to_d4(
    trab_hu: float,
    cort_hu: float,
    expected_class: str,
    expect_buccal_cort: float,
) -> None:
    vol, aff, mask = _make_ridge_volume(trab_hu=trab_hu, cort_hu=cort_hu, buccal_cort_mm=2.0, lingual_cort_mm=1.5)
    prof = analyze_site_bone_profile(
        vol,
        aff,
        site_center_lps_mm=(0.0, 0.0, 22.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        bone_mask=mask,
        hu_calibrated=True,
    )
    assert isinstance(prof, BoneSiteProfile)
    assert prof.misch_class == expected_class
    assert prof.hu_calibrated is True
    assert prof.trabecular_hu_mean is not None
    assert math.isclose(prof.trabecular_hu_mean, trab_hu, abs_tol=15.0)
    assert prof.trabecular_hu_median is not None
    assert math.isclose(prof.trabecular_hu_median, trab_hu, abs_tol=15.0)
    assert prof.trabecular_hu_p10 is not None and prof.trabecular_hu_p90 is not None
    assert prof.trabecular_sample_count > 0
    assert math.isclose(prof.total_bone_height_mm, 16.5, abs_tol=0.6)
    assert math.isclose(prof.available_bone_height_mm, 16.5, abs_tol=0.6)
    assert not prof.hazard_limited
    for d in SUBCRESTAL_DEPTHS_MM:
        w = prof.ridge_widths_mm[f"{int(d)}mm"]
        assert w is not None and math.isclose(w, 8.5, abs_tol=0.6)
    assert prof.buccal_cortical_thickness_mm is not None
    assert math.isclose(prof.buccal_cortical_thickness_mm, expect_buccal_cort, abs_tol=0.6)
    _assert_json_clean(prof.to_dict())


def test_analyze_site_bone_profile_without_mask_and_custom_cortical_threshold() -> None:
    vol, aff, _ = _make_ridge_volume(
        trab_hu=550.0, cort_hu=1200.0, buccal_cort_mm=2.0, lingual_cort_mm=1.5
    )
    prof = analyze_site_bone_profile(
        vol, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=None, hu_calibrated=True,
    )
    assert prof.misch_class == "D3"
    assert prof.buccal_cortical_thickness_mm is not None
    assert prof.lingual_cortical_thickness_mm is not None
    # Exact trilinear HU >= 800 crossings on the 0.5 mm discrete grid:
    # buccal: 1.6923 -> 4.0909 = 2.3986 mm; lingual: -4.0909 -> -2.1923 = 1.8986 mm.
    assert math.isclose(prof.buccal_cortical_thickness_mm, 2.3986, abs_tol=0.05)
    assert math.isclose(prof.lingual_cortical_thickness_mm, 1.8986, abs_tol=0.05)
    assert prof.trabecular_hu_mean is not None
    assert math.isclose(prof.trabecular_hu_mean, 550.0, abs_tol=5.0)
    assert math.isclose(prof.total_bone_height_mm, 16.5, abs_tol=0.6)

    # D2 core (1000 HU) with 1400 HU outer cortex separates cleanly when cortical_threshold_hu=1200.
    vol_d2, aff_d2, mask_d2 = _make_ridge_volume(
        trab_hu=1000.0, cort_hu=1400.0, buccal_cort_mm=2.0, lingual_cort_mm=1.5
    )
    prof_d2 = analyze_site_bone_profile(
        vol_d2, aff_d2, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask_d2, hu_calibrated=True, cortical_threshold_hu=1200.0,
    )
    assert prof_d2.misch_class == "D2"
    assert prof_d2.buccal_cortical_thickness_mm is not None
    assert prof_d2.lingual_cortical_thickness_mm is not None
    # Exact trilinear HU >= 1200 crossings: buccal 1.75 -> 4.0417 = 2.2917 mm; lingual -4.0417 -> -2.25 = 1.7917 mm.
    assert math.isclose(prof_d2.buccal_cortical_thickness_mm, 2.2917, abs_tol=0.05)
    assert math.isclose(prof_d2.lingual_cortical_thickness_mm, 1.7917, abs_tol=0.05)
    assert prof_d2.trabecular_hu_mean is not None
    assert math.isclose(prof_d2.trabecular_hu_mean, 1000.0, abs_tol=5.0)


@pytest.mark.parametrize(
    ("hu_val", "expected"),
    [
        (1250.1, "D1"),
        (1250.0, "D2"),
        (850.0, "D2"),
        (849.9, "D3"),
        (350.0, "D3"),
        (349.9, "D4"),
    ],
)
def test_analyze_site_bone_profile_misch_boundaries(hu_val: float, expected: str) -> None:
    vol, aff, mask = _make_ridge_volume(trab_hu=hu_val, cort_hu=hu_val)
    prof = analyze_site_bone_profile(
        vol, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask, hu_calibrated=True,
    )
    assert prof.misch_class == expected


@pytest.mark.parametrize("trab_hu", [1400.0, 1000.0, 550.0, 250.0])
def test_analyze_site_bone_profile_uncalibrated_cbct_never_classifies_misch(trab_hu: float) -> None:
    vol, aff, mask = _make_ridge_volume(trab_hu=trab_hu, cort_hu=trab_hu)
    prof = analyze_site_bone_profile(
        vol, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask, hu_calibrated=False,
    )
    assert prof.hu_calibrated is False
    assert prof.misch_class == NON_CALIBRATED_MISCH_CLASS
    assert prof.trabecular_hu_mean is None
    assert prof.trabecular_hu_median is None
    assert prof.trabecular_hu_p10 is None
    assert prof.trabecular_hu_p90 is None
    assert prof.trabecular_sample_count == 0
    assert prof.buccal_cortical_thickness_mm is None
    assert prof.lingual_cortical_thickness_mm is None
    assert all(v is None for v in prof.buccal_cortical_by_depth_mm.values())
    assert all(v is None for v in prof.lingual_cortical_by_depth_mm.values())
    assert any("chưa hiệu chuẩn" in w for w in prof.warnings_vi)
    assert any("Misch D1–D4" in w for w in prof.warnings_vi)
    _assert_json_clean(prof.to_dict())

    # Omitting hu_calibrated must default fail-closed to False (never claim Misch D1-D4).
    prof_default = analyze_site_bone_profile(
        vol, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask,
    )
    assert prof_default.hu_calibrated is False
    assert prof_default.misch_class == NON_CALIBRATED_MISCH_CLASS
    assert prof_default.trabecular_hu_mean is None
    assert prof_default.buccal_cortical_thickness_mm is None
    assert prof_default.lingual_cortical_thickness_mm is None
    _assert_json_clean(prof_default.to_dict())

    # Uncalibrated CBCT without bone_mask must also warn that morphology uses raw grayscale threshold.
    if trab_hu > 150.0:
        prof_nomask = analyze_site_bone_profile(
            vol, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            bone_mask=None, hu_calibrated=False,
        )
        assert prof_nomask.misch_class == NON_CALIBRATED_MISCH_CLASS
        assert prof_nomask.trabecular_hu_mean is None
        assert any("bone_mask" in w for w in prof_nomask.warnings_vi)


def test_analyze_site_bone_profile_hazard_margin_taper_and_se3() -> None:
    vol, aff, mask = _make_ridge_volume(
        crest_z_mm=22.0,
        floor_z_mm=6.0,
        half_width_buccal_mm=2.5,
        half_width_lingual_mm=2.5,
        buccal_cort_mm=1.5,
        lingual_cort_mm=1.5,
        cort_hu=1350.0,
        trab_hu=520.0,
        slope_per_mm=0.2,  # ridge widens apically!
    )
    # IAN canal at z=11.0 (11.0 mm below crest -> available height ~ 9.0 mm after 2.0 mm margin).
    haz_pts = np.array([[x, 0.0, 11.0] for x in np.linspace(-4.0, 4.0, 9)], dtype=np.float64)
    ref = analyze_site_bone_profile(
        vol, aff, (0.0, 0.0, 24.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask, hazard_points_lps=haz_pts, hu_calibrated=True,
    )
    assert ref.hazard_limited is True
    assert math.isclose(ref.available_bone_height_mm, 9.25, abs_tol=0.6)
    assert ref.available_bone_height_mm < ref.total_bone_height_mm
    assert ref.ridge_widths_mm["8mm"] is not None and ref.ridge_widths_mm["1mm"] is not None
    assert ref.ridge_widths_mm["8mm"] > ref.ridge_widths_mm["1mm"]

    # Rigid SE(3) transformation of affine, center, basis, and hazard points -> exact invariance!
    rot = _random_rotation_so3(2026)
    trans = np.array([310.7, -145.2, 777.1], dtype=np.float64)
    aff_rt = _make_rigid(rot, trans) @ aff
    c_rt = rot @ np.array([0.0, 0.0, 24.0]) + trans
    t_rt = rot @ np.array([1.0, 0.0, 0.0])
    b_rt = rot @ np.array([0.0, 1.0, 0.0])
    o_rt = rot @ np.array([0.0, 0.0, 1.0])
    haz_rt = (haz_pts @ rot.T) + trans[None, :]

    moved = analyze_site_bone_profile(
        vol, aff_rt, c_rt, t_rt, b_rt, o_rt,
        bone_mask=mask, hazard_points_lps=haz_rt, hu_calibrated=True,
    )
    assert moved.misch_class == ref.misch_class
    assert moved.hazard_limited == ref.hazard_limited
    assert math.isclose(moved.total_bone_height_mm, ref.total_bone_height_mm, abs_tol=1e-7)
    assert math.isclose(moved.available_bone_height_mm, ref.available_bone_height_mm, abs_tol=1e-7)
    assert math.isclose(moved.buccal_cortical_thickness_mm or 0.0, ref.buccal_cortical_thickness_mm or 0.0, abs_tol=1e-7)
    assert math.isclose(moved.lingual_cortical_thickness_mm or 0.0, ref.lingual_cortical_thickness_mm or 0.0, abs_tol=1e-7)
    assert math.isclose(moved.trabecular_hu_mean or 0.0, ref.trabecular_hu_mean or 0.0, abs_tol=1e-7)
    assert np.allclose(rot @ np.asarray(ref.crest_lps_mm) + trans, np.asarray(moved.crest_lps_mm), atol=1e-7)
    for key in ref.ridge_widths_mm:
        assert math.isclose(moved.ridge_widths_mm[key] or 0.0, ref.ridge_widths_mm[key] or 0.0, abs_tol=1e-7)

    # Distant lateral hazard (10 mm away) does NOT limit available bone height.
    haz_far = np.array([[0.0, 12.0, 11.0]], dtype=np.float64)
    unlim = analyze_site_bone_profile(
        vol, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask, hazard_points_lps=haz_far, hu_calibrated=True,
    )
    assert not unlim.hazard_limited
    assert math.isclose(unlim.available_bone_height_mm, unlim.total_bone_height_mm, abs_tol=1e-9)

    # Short ridge (6 mm tall) -> "8mm" width is None.
    vol_short, aff_short, mask_short = _make_ridge_volume(crest_z_mm=14.0, floor_z_mm=8.0)
    prof_short = analyze_site_bone_profile(
        vol_short, aff_short, (0.0, 0.0, 14.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask_short, hu_calibrated=True,
    )
    assert prof_short.ridge_widths_mm["5mm"] is not None
    assert prof_short.ridge_widths_mm["8mm"] is None


def test_analyze_site_bone_profile_low_hu_d4_with_mask_and_fail_closed() -> None:
    # Low-HU (100 HU) D4 bone detected properly when bone_mask is supplied.
    vol_d4, aff, mask = _make_ridge_volume(trab_hu=100.0, cort_hu=100.0)
    prof = analyze_site_bone_profile(
        vol_d4, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask, hu_calibrated=True,
    )
    assert prof.misch_class == "D4"

    # All-air volume without mask must fail closed instead of calling air D4.
    air = np.full_like(vol_d4, -1000.0)
    with pytest.raises(ValueError):
        analyze_site_bone_profile(
            air, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        )

    # NaN inside sampled ROI fails closed.
    bad_nan = vol_d4.copy()
    bad_nan[30, 30, 20] = float("nan")
    with pytest.raises(ValueError):
        analyze_site_bone_profile(
            bad_nan, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            bone_mask=mask,
        )

    # Mismatched mask shape, non-bool mask, non-bool hu_calibrated, collinear basis, OOB center.
    with pytest.raises(ValueError):
        analyze_site_bone_profile(
            vol_d4, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            bone_mask=mask[:-1],
        )
    with pytest.raises(ValueError):
        analyze_site_bone_profile(
            vol_d4, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            bone_mask=mask.astype(np.uint8),
        )
    with pytest.raises(ValueError):
        analyze_site_bone_profile(
            vol_d4, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            hu_calibrated=0,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        analyze_site_bone_profile(
            vol_d4, aff, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        )
    with pytest.raises(ValueError):
        analyze_site_bone_profile(
            vol_d4, aff, (500.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        )


# =============================================================================
# 4. Adversarial SE(3) 180-deg Flips, Safety Edge Cases & Static Hygiene Checks
# =============================================================================


@pytest.mark.parametrize("arch", ["upper", "lower"])
@pytest.mark.parametrize("flip_axis", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
def test_detect_edentulous_sites_180_flip_and_large_translation(
    arch: str,
    flip_axis: Tuple[float, float, float],
) -> None:
    pos, curve = _build_horseshoe_arch_positions(arch)
    drop = (16, 21, 22, 18, 28) if arch == "upper" else (46, 31, 32, 48, 38)
    present = {fdi: {"centroid_lps_mm": pt, "mesial_distal_mm": 5.0} for fdi, pt in pos.items() if fdi not in drop}
    rot = _rot_axis_angle(flip_axis, 180.0)
    trans = np.array([1.0e5, -2.0e5, 3.0e5], dtype=np.float64)
    present_rt = _transform_teeth(present, rot, trans)
    curve_rt = (curve @ rot.T) + trans[None, :]

    ref = detect_edentulous_sites(present, arch=arch, arch_curve_lps_mm=curve)
    moved = detect_edentulous_sites(present_rt, arch=arch, arch_curve_lps_mm=curve_rt)
    assert len(ref) == len(moved) >= 3
    for sr, sm in zip(ref, moved):
        assert sr.site_id == sm.site_id
        assert sr.missing_fdi == sm.missing_fdi
        assert sr.site_kind == sm.site_kind
        assert np.allclose(rot @ np.asarray(sr.center_lps_mm) + trans, np.asarray(sm.center_lps_mm), atol=1e-7)
        assert np.allclose(rot @ np.asarray(sr.arch_tangent_lps), np.asarray(sm.arch_tangent_lps), atol=1e-8)
        assert np.allclose(rot @ np.asarray(sr.buccal_normal_lps), np.asarray(sm.buccal_normal_lps), atol=1e-8)
        assert np.allclose(rot @ np.asarray(sr.occlusal_normal_lps), np.asarray(sm.occlusal_normal_lps), atol=1e-8)

    # Full-arch edentulous site under 180-deg flip.
    full_ref = detect_edentulous_sites({}, arch=arch, arch_curve_lps_mm=curve)[0]
    full_mov = detect_edentulous_sites({}, arch=arch, arch_curve_lps_mm=curve_rt)[0]
    assert np.allclose(rot @ np.asarray(full_ref.center_lps_mm) + trans, np.asarray(full_mov.center_lps_mm), atol=1e-7)
    assert np.allclose(rot @ np.asarray(full_ref.occlusal_normal_lps), np.asarray(full_mov.occlusal_normal_lps), atol=1e-8)


@pytest.mark.parametrize("arch", ["upper", "lower", None])
@pytest.mark.parametrize("rot_case", ["so3_17", "flip_180x", "flip_180y", "rot_90z"])
def test_virtual_extraction_symmetric_and_single_voxel_se3_equivariance(
    arch: Optional[str],
    rot_case: str,
) -> None:
    if rot_case == "so3_17":
        rot = _random_rotation_so3(17)
    elif rot_case == "flip_180x":
        rot = _rot_axis_angle((1.0, 0.0, 0.0), 180.0)
    elif rot_case == "flip_180y":
        rot = _rot_axis_angle((0.0, 1.0, 0.0), 180.0)
    else:
        rot = _rot_axis_angle((0.0, 0.0, 1.0), 90.0)
    trans = np.array([250.0, -410.0, 180.0], dtype=np.float64)
    aff_ref = np.diag([0.4, 0.5, 0.8, 1.0]).astype(np.float64)
    aff_rt = _make_rigid(rot, trans) @ aff_ref

    # Symmetric untapered Z prism (zero radial taper -> tests covariant tie-break, zero world-axis fallback).
    vol_z = np.zeros((40, 30, 30), dtype=np.int32)
    vol_z[10:30, 12:18, 12:18] = 11
    sp_ref = apply_virtual_extraction(vol_z, [11], affine_lps=aff_ref, arch=arch).socket_profiles[0]
    sp_rt = apply_virtual_extraction(vol_z, [11], affine_lps=aff_rt, arch=arch).socket_profiles[0]
    assert np.allclose(rot @ np.asarray(sp_ref.socket_axis_lps), np.asarray(sp_rt.socket_axis_lps), atol=1e-9)
    assert np.allclose(rot @ np.asarray(sp_ref.apical_tip_lps_mm) + trans, np.asarray(sp_rt.apical_tip_lps_mm), atol=1e-9)
    assert math.isclose(sp_ref.socket_depth_mm, sp_rt.socket_depth_mm, abs_tol=1e-9)

    # Symmetric untapered Y prism (orthogonal to superior lattice axis).
    vol_y = np.zeros((30, 40, 30), dtype=np.int32)
    vol_y[12:18, 10:30, 12:18] = 11
    spy_ref = apply_virtual_extraction(vol_y, [11], affine_lps=aff_ref, arch=arch).socket_profiles[0]
    spy_rt = apply_virtual_extraction(vol_y, [11], affine_lps=aff_rt, arch=arch).socket_profiles[0]
    assert np.allclose(rot @ np.asarray(spy_ref.socket_axis_lps), np.asarray(spy_rt.socket_axis_lps), atol=1e-9)
    assert np.allclose(rot @ np.asarray(spy_ref.apical_tip_lps_mm) + trans, np.asarray(spy_rt.apical_tip_lps_mm), atol=1e-9)

    # Single-voxel tooth.
    vol_1 = np.zeros((8, 8, 8), dtype=np.int32)
    vol_1[4, 4, 4] = 11
    sp1_ref = apply_virtual_extraction(vol_1, [11], affine_lps=aff_ref, arch=arch).socket_profiles[0]
    sp1_rt = apply_virtual_extraction(vol_1, [11], affine_lps=aff_rt, arch=arch).socket_profiles[0]
    assert np.allclose(rot @ np.asarray(sp1_ref.socket_axis_lps), np.asarray(sp1_rt.socket_axis_lps), atol=1e-9)


def test_immediate_socket_se3_narrow_notch_dehiscence_and_thresholds() -> None:
    nk, nj, ni = 48, 80, 48
    aff = np.diag([0.5, 0.5, 0.5, 1.0]).astype(np.float64)
    aff[:3, 3] = np.array([-12.0, -12.0, 0.0], dtype=np.float64)
    zs = np.arange(nk, dtype=np.float64) * 0.5
    ys = -12.0 + np.arange(nj, dtype=np.float64) * 0.5
    xs = -12.0 + np.arange(ni, dtype=np.float64) * 0.5
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

    sp = SocketProfile(11, (0.0, 0.0, 12.0), (0.0, 0.0, -1.0), 8.0, 4.0, (0.0, 0.0, 8.0), 100.0)
    cavity = (Z > 8.0) & (Z <= 16.0) & ((X ** 2 + Y ** 2) < 2.0 ** 2)
    ang = np.arctan2(Y, X)
    thin_sector = np.abs(ang) < math.radians(6.0)
    r = np.sqrt(X ** 2 + Y ** 2)
    outer_r = np.where(thin_sector, 2.75, 5.0)
    bone_notch = (Z >= 2.0) & (Z <= 16.0) & (r <= outer_r) & (~cavity)

    eng_ref = estimate_immediate_socket_engagement(bone_notch, sp, aff)
    assert eng_ref.buccal_direction_estimated is True
    assert eng_ref.thin_buccal_plate is True
    assert eng_ref.immediate_implant_risk is True

    # Strict SE(3) invariance for buccal_normal_lps=None across arbitrary SO(3) & 180-deg flips.
    rotations = [
        _random_rotation_so3(101),
        _random_rotation_so3(202),
        _rot_axis_angle((1.0, 0.0, 0.0), 180.0),
        _rot_axis_angle((0.0, 1.0, 0.0), 180.0),
        _rot_axis_angle((0.0, 0.0, 1.0), 180.0),
    ]
    for rot in rotations:
        trans = np.array([-333.2, 512.7, -91.4], dtype=np.float64)
        aff_rt = _make_rigid(rot, trans) @ aff
        sp_rt = SocketProfile(
            label_id=11,
            socket_centroid_lps_mm=tuple((rot @ np.asarray(sp.socket_centroid_lps_mm) + trans).tolist()),
            socket_axis_lps=tuple((rot @ np.asarray(sp.socket_axis_lps)).tolist()),
            socket_depth_mm=sp.socket_depth_mm,
            crestal_width_mm=sp.crestal_width_mm,
            apical_tip_lps_mm=tuple((rot @ np.asarray(sp.apical_tip_lps_mm) + trans).tolist()),
            volume_mm3=sp.volume_mm3,
        )
        eng_rt = estimate_immediate_socket_engagement(bone_notch, sp_rt, aff_rt)
        assert math.isclose(eng_rt.buccal_plate_thickness_mm, eng_ref.buccal_plate_thickness_mm, abs_tol=1e-9)
        assert math.isclose(eng_rt.apical_engagement_bone_mm, eng_ref.apical_engagement_bone_mm, abs_tol=1e-9)

    # Buccal dehiscence with distant bone (adjacent arch/zygoma 10 mm away) must NOT report intact wall.
    bone_deh_far = (Z >= 2.0) & (Z <= 16.0) & (np.abs(X) <= 6.0) & (Y >= -5.0) & (Y <= 1.5) & (~cavity)
    bone_deh_far |= (Z >= 2.0) & (Z <= 16.0) & (np.abs(X) <= 6.0) & (Y >= 12.0) & (Y <= 20.0)
    eng_deh_far = estimate_immediate_socket_engagement(bone_deh_far, sp, aff, buccal_normal_lps=(0.0, 1.0, 0.0))
    assert eng_deh_far.buccal_plate_thickness_mm == 0.0
    assert eng_deh_far.thin_buccal_plate is True
    assert eng_deh_far.immediate_implant_risk is True
    assert eng_deh_far.fov_truncated is False

    # Exact < 3.0 mm and < 1.5 mm threshold checks (strict inequality).
    bone_solid = (Z >= 5.0) & (Z <= 16.0) & (np.abs(X) <= 6.0) & (Y >= -5.0) & (Y <= 3.5)
    # Apical z=5.0..8.0 (boundary at z=4.75 -> 3.25 mm safe); buccal y=2.0..3.5 (boundary at y=3.75 -> 1.75 mm safe).
    eng_ok = estimate_immediate_socket_engagement(bone_solid, sp, aff, buccal_normal_lps=(0.0, 1.0, 0.0))
    assert not eng_ok.insufficient_apical_engagement
    assert not eng_ok.thin_buccal_plate
    assert not eng_ok.immediate_implant_risk
    eng_strict_ap = estimate_immediate_socket_engagement(
        bone_solid, sp, aff, buccal_normal_lps=(0.0, 1.0, 0.0),
        min_apical_engagement_mm=eng_ok.apical_engagement_bone_mm,
        min_buccal_plate_mm=eng_ok.buccal_plate_thickness_mm,
    )
    assert not eng_strict_ap.insufficient_apical_engagement
    assert not eng_strict_ap.thin_buccal_plate
    eng_strict_risk = estimate_immediate_socket_engagement(
        bone_solid, sp, aff, buccal_normal_lps=(0.0, 1.0, 0.0),
        min_apical_engagement_mm=eng_ok.apical_engagement_bone_mm + 0.01,
        min_buccal_plate_mm=eng_ok.buccal_plate_thickness_mm + 0.01,
    )
    assert eng_strict_risk.insufficient_apical_engagement
    assert eng_strict_risk.thin_buccal_plate
    assert eng_strict_risk.immediate_implant_risk

    # Zero buccal normal must raise ValueError cleanly with zero RuntimeWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            estimate_immediate_socket_engagement(bone_notch, sp, aff, buccal_normal_lps=(0.0, 0.0, 0.0))
    assert not caught

    # Invalid SocketProfile.label_id fails closed.
    bad_sp = SocketProfile(0, sp.socket_centroid_lps_mm, sp.socket_axis_lps, sp.socket_depth_mm, sp.crestal_width_mm, sp.apical_tip_lps_mm, sp.volume_mm3)
    with pytest.raises(ValueError):
        estimate_immediate_socket_engagement(bone_notch, bad_sp, aff, buccal_normal_lps=(0.0, 1.0, 0.0))


def test_virtual_extraction_collinear_ios_uint64_and_nested_bool_guards() -> None:
    # uint64 volume with label > int64.max and int32 IOS labels must succeed without OverflowError.
    big_lid = (1 << 63) + 7
    vol_u64 = np.zeros((10, 10, 10), dtype=np.uint64)
    vol_u64[2:6, 4:6, 4:6] = np.uint64(big_lid)
    vol_u64.setflags(write=False)  # read-only input volume

    verts = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],  # collinear with (0,1)
        [3.0, 3.0, 0.0],  # orphan
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2],  # valid
        [0, 3, 1],  # zero-area collinear with 3 distinct indices -> remove
    ], dtype=np.int32)
    vlabels = np.array([12, 12, 12, 12, 12], dtype=np.int32)

    res = apply_virtual_extraction(
        vol_u64, [big_lid],
        ios_vertices_mm=verts, ios_faces=faces, ios_vertex_labels=vlabels,
        voxel_spacing_mm=(0.5, 0.5, 0.5),
    )
    assert res.cleaned_labels.dtype == np.uint64
    assert np.count_nonzero(res.cleaned_labels == np.uint64(big_lid)) == 0
    assert res.cleaned_ios_faces is not None and res.cleaned_ios_faces.shape == (1, 3)
    assert res.cleaned_ios_vertices_mm is not None and res.cleaned_ios_vertices_mm.shape == (3, 3)
    assert res.removed_ios_face_count == 1
    assert res.removed_ios_vertex_count == 2
    assert len(np.unique(res.cleaned_ios_faces)) == len(res.cleaned_ios_vertices_mm)

    # Huge label ID on uint8 volume raises ValueError (never OverflowError).
    vol_u8 = np.zeros((5, 5, 5), dtype=np.uint8)
    vol_u8[2, 2, 2] = 1
    with pytest.raises(ValueError):
        apply_virtual_extraction(vol_u8, [10 ** 25])

    # Nested Python bool bypasses must all fail closed with ValueError.
    with pytest.raises(ValueError):
        apply_virtual_extraction(
            vol_u8, [1],
            affine_lps=[[True, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        apply_virtual_extraction(
            vol_u8, [1],
            ios_vertices_mm=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],  # type: ignore[arg-type]
            ios_faces=[[False, True, 2]],  # type: ignore[arg-type]
            ios_vertex_labels=[2, 2, 2],  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        apply_virtual_extraction(
            vol_u8, [1],
            ios_vertices_mm=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],  # type: ignore[arg-type]
            ios_faces=[[0, 1, 2]],  # type: ignore[arg-type]
            ios_vertex_labels=[True, 2, 2],  # type: ignore[arg-type]
        )
    pos_low, _ = _build_horseshoe_arch_positions("lower")
    bad_bounds = {fdi: {"centroid_lps_mm": pt} for fdi, pt in list(pos_low.items())[:5]}
    bad_bounds[48]["bounds_lps_mm"] = [[False, 0, 0], [True, 1, 1]]
    with pytest.raises(ValueError):
        detect_edentulous_sites(bad_bounds, arch="lower")
    with pytest.raises(ValueError):
        analyze_site_bone_profile(
            np.full((6, 6, 6), 500.0), np.eye(4),
            [True, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],  # type: ignore[arg-type]
        )


def test_analyze_site_bone_profile_crest_fov_truncation_and_supra_hazard_sampling() -> None:
    # Crest touches top FOV edge (k=29, z=14.5) while coronal_search starts OOB -> c_idx > 0 must flag fov_truncated.
    aff_t = np.diag([0.5, 0.5, 0.5, 1.0]).astype(np.float64)
    aff_t[:3, 3] = np.array([-7.5, -7.5, 0.0], dtype=np.float64)
    vol_t = np.full((30, 30, 30), -1000.0, dtype=np.float64)
    vol_t[15:30, 10:20, 10:20] = 600.0
    prof_t = analyze_site_bone_profile(
        vol_t, aff_t, (0.0, 0.0, 10.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        hu_calibrated=True, coronal_search_mm=10.0, max_depth_probe_mm=15.0,
    )
    assert prof_t.fov_truncated is True

    # Hazard limits available height to ~0.5 mm: trabecular sampling must NOT reach dense bone below the hazard.
    vol_h, aff_h, mask_h = _make_ridge_volume(trab_hu=500.0, cort_hu=500.0, crest_z_mm=22.0, floor_z_mm=6.0)
    zs = np.arange(vol_h.shape[0], dtype=np.float64) * 0.5
    vol_h[(zs >= 10.0) & (zs <= 18.0), :, :] = np.where(
        mask_h[(zs >= 10.0) & (zs <= 18.0), :, :], 1400.0, -1000.0
    )
    haz_near = np.array([[0.0, 0.0, 19.75]], dtype=np.float64)  # ~0.5 mm available bone above hazard margin
    prof_h = analyze_site_bone_profile(
        vol_h, aff_h, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask_h, hazard_points_lps=haz_near, hu_calibrated=True,
    )
    assert prof_h.hazard_limited is True
    assert prof_h.available_bone_height_mm < 1.0
    assert prof_h.misch_class == "D3"
    assert prof_h.trabecular_hu_mean is not None and math.isclose(prof_h.trabecular_hu_mean, 500.0, abs_tol=10.0)

    # Zero safe supra-hazard bone height yields UNVERIFIED_INSUFFICIENT_SAMPLES.
    haz_crest = np.array([[0.0, 0.0, 22.0]], dtype=np.float64)
    prof_zero = analyze_site_bone_profile(
        vol_h, aff_h, (0.0, 0.0, 22.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask_h, hazard_points_lps=haz_crest, hu_calibrated=True,
    )
    assert prof_zero.available_bone_height_mm == 0.0
    assert prof_zero.trabecular_sample_count == 0
    assert prof_zero.misch_class == "UNVERIFIED_INSUFFICIENT_SAMPLES"

    # Anisotropic rotated volume under 180-deg flip remains strictly invariant.
    vol_a, _, mask_a = _make_ridge_volume(
        shape_kji=(60, 60, 40), spacing_xyz=(0.3, 0.45, 0.8), origin_lps=(-6.0, -13.5, 0.0),
        crest_z_mm=36.0, floor_z_mm=12.0, trab_hu=520.0, cort_hu=1350.0, slope_per_mm=0.15,
    )
    aff_a = np.diag([0.3, 0.45, 0.8, 1.0]).astype(np.float64)
    aff_a[:3, 3] = np.array([-6.0, -13.5, 0.0], dtype=np.float64)
    rot_180 = _rot_axis_angle((1.0, 0.0, 0.0), 180.0)
    trans_a = np.array([120.0, -240.0, 360.0], dtype=np.float64)
    p_ref = analyze_site_bone_profile(
        vol_a, aff_a, (0.0, 0.0, 36.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        bone_mask=mask_a, hu_calibrated=True,
    )
    p_mov = analyze_site_bone_profile(
        vol_a, _make_rigid(rot_180, trans_a) @ aff_a,
        rot_180 @ np.array([0.0, 0.0, 36.0]) + trans_a,
        rot_180 @ np.array([1.0, 0.0, 0.0]),
        rot_180 @ np.array([0.0, 1.0, 0.0]),
        rot_180 @ np.array([0.0, 0.0, 1.0]),
        bone_mask=mask_a, hu_calibrated=True,
    )
    assert p_mov.misch_class == p_ref.misch_class
    assert math.isclose(p_mov.total_bone_height_mm, p_ref.total_bone_height_mm, abs_tol=1e-7)
    assert math.isclose(p_mov.buccal_cortical_thickness_mm or 0.0, p_ref.buccal_cortical_thickness_mm or 0.0, abs_tol=1e-7)
    assert math.isclose(p_mov.trabecular_hu_mean or 0.0, p_ref.trabecular_hu_mean or 0.0, abs_tol=1e-7)
    assert np.allclose(rot_180 @ np.asarray(p_ref.crest_lps_mm) + trans_a, np.asarray(p_mov.crest_lps_mm), atol=1e-7)


def test_module_py39_ast_and_hygiene() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    targets = (
        repo_root / "ivn" / "ai_bone_site_analyzer.py",
        repo_root / "tests" / "test_s3_ai_7_bone_site_analyzer.py",
    )
    forbidden_imports = {
        "urllib", "http", "socket", "requests", "httpx", "subprocess", "ftplib", "smtplib",
        "PyQt5", "PyQt6", "PySide2", "PySide6", "qt", "ctk",
        "vtk", "vtkmodules", "slicer", "SimpleITK",
    }
    for mod_path in targets:
        source = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(mod_path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ExceptHandler):
                # Zero bare except and zero `except ...: pass` anywhere.
                assert node.type is not None
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    pytest.fail(f"except ...: pass detected in {mod_path.name}:{node.lineno}")
