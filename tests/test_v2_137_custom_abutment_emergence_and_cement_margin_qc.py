"""V2-137 (BSP-M7-07 / BSP-M8-04): Comprehensive analytical, SE(3) 1000 mm, mesh-welding,
adversarial tamper/monkeypatch, zero-echo PHI/DICOM/F06, ReviewGraph, and real-bundle test suite
for Custom Ti-Base / Hybrid Abutment Emergence-Profile & Cement-Margin QC.
"""
from __future__ import annotations

import collections
from copy import deepcopy
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
from typing import Callable, List, Optional, Sequence, Set, Tuple
import unicodedata

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_SLICER_LIB_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ivn.custom_abutment_qc as abt_mod  # noqa: E402
from ivn.custom_abutment_qc import (  # noqa: E402
    CUSTOM_ABUTMENT_FAILURE_REASONS,
    CustomAbutmentError,
    CustomAbutmentQC,
    CustomAbutmentSpec,
    CustomAbutmentThresholds,
    INDEXING_GEOMETRIES,
    evaluate_custom_abutment_qc,
)
import ivn.phi_f06_guard as guard_mod  # noqa: E402
from ivn.review import Artifact, ReviewError, ReviewGraph  # noqa: E402

try:
    from ImplantVNLib.logic.custom_abutment_step import (  # noqa: E402
        CustomAbutmentStepError,
        custom_abutment_diagnostics,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "custom_abutment_step.py"
    _step_spec = _ilu.spec_from_file_location("custom_abutment_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = _ilu.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(_step_mod)
    CustomAbutmentStepError = _step_mod.CustomAbutmentStepError
    custom_abutment_diagnostics = _step_mod.custom_abutment_diagnostics


# =============================================================================
# Analytical Mesh & Rigid-Transform Helpers
# =============================================================================


def _default_thresholds(**overrides: float) -> CustomAbutmentThresholds:
    base = dict(
        max_subgingival_cement_depth_mm=1.50,
        max_supragingival_margin_exposure_mm=0.0,
        min_chimney_retention_height_mm=4.0,
        max_emergence_flare_angle_deg=45.0,
        min_indexing_clearance_mm=0.01,
        max_indexing_clearance_mm=0.04,
        max_soft_tissue_blanching_mm=0.50,
    )
    base.update(overrides)
    return CustomAbutmentThresholds(**base)


def _default_spec(**overrides: object) -> CustomAbutmentSpec:
    base = dict(
        site_id="Site-11",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(0.0, 0.0, 1.0),
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.2,
        chimney_height_mm=4.5,
        chimney_radius_mm=1.8,
        indexing_geometry="internal_hex",
        indexing_radial_clearance_mm=0.02,
        margin_curve_lps=(),
    )
    base.update(overrides)
    return CustomAbutmentSpec(**base)  # type: ignore[arg-type]


def _make_grid_surface(
    z_fn: Callable[[float, float], float],
    *,
    u_range: Tuple[float, float] = (-8.0, 8.0),
    v_range: Tuple[float, float] = (-8.0, 8.0),
    nu: int = 16,
    nv: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    us = np.linspace(u_range[0], u_range[1], nu + 1, dtype=np.float64)
    vs = np.linspace(v_range[0], v_range[1], nv + 1, dtype=np.float64)
    verts: List[Tuple[float, float, float]] = []
    for j in range(nv + 1):
        for i in range(nu + 1):
            u, v = float(us[i]), float(vs[j])
            verts.append((u, v, float(z_fn(u, v))))
    faces: List[Tuple[int, int, int]] = []
    stride = nu + 1
    for j in range(nv):
        for i in range(nu):
            a = j * stride + i
            b = a + 1
            c = a + stride + 1
            d = a + stride
            faces.append((a, b, c))
            faces.append((a, c, d))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_flat_plane(z_level: float, half_size: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [-half_size, -half_size, z_level],
            [half_size, -half_size, z_level],
            [half_size, half_size, z_level],
            [-half_size, half_size, z_level],
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return v, f


def _make_closed_gingival_slab(
    z_bot: float = -1.5,
    z_top: float = 3.0,
    half_size: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented rectangular gingival slab (positive signed volume)."""
    s = half_size
    v = np.array(
        [
            [-s, -s, z_bot],
            [s, -s, z_bot],
            [s, s, z_bot],
            [-s, s, z_bot],
            [-s, -s, z_top],
            [s, -s, z_top],
            [s, s, z_top],
            [-s, s, z_top],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # top (+z)
            [0, 1, 5], [0, 5, 4],  # front (-y)
            [1, 2, 6], [1, 6, 5],  # right (+x)
            [2, 3, 7], [2, 7, 6],  # back (+y)
            [3, 0, 4], [3, 4, 7],  # left (-x)
        ],
        dtype=np.int64,
    )
    return v, f


def _make_sulcus_funnel_with_crest(
    *,
    r_sulcus_bot: float = 2.3,
    r_sulcus_top: float = 2.3,
    r_outer: float = 10.0,
    z_bot: float = 0.0,
    z_crest: float = 3.5,
    n_seg: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean open manifold gingival sulcus wall + horizontal top crest flange.

    Inner wall runs from ``(r_sulcus_bot, z_bot)`` to ``(r_sulcus_top, z_crest)``;
    coronal crest flange runs from ``r_sulcus_top`` to ``r_outer`` at ``z = z_crest``.
    Outward normals point into the oral cavity (``+z`` on top crest, inward ``-r`` on sulcus wall).
    """
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    verts: List[Tuple[float, float, float]] = []
    # Ring 0: sulcus bottom; Ring 1: sulcus crest rim; Ring 2: outer crest boundary
    for th in thetas:
        c, s = math.cos(float(th)), math.sin(float(th))
        verts.append((r_sulcus_bot * c, r_sulcus_bot * s, z_bot))
    for th in thetas:
        c, s = math.cos(float(th)), math.sin(float(th))
        verts.append((r_sulcus_top * c, r_sulcus_top * s, z_crest))
    for th in thetas:
        c, s = math.cos(float(th)), math.sin(float(th))
        verts.append((r_outer * c, r_outer * s, z_crest))

    faces: List[Tuple[int, int, int]] = []
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        # Sulcus inner wall (outward normal points inward toward axis)
        b0, b1 = k, kn
        t0, t1 = n_seg + k, n_seg + kn
        faces.append((b0, t1, b1))
        faces.append((b0, t0, t1))
        # Top crest annulus (outward normal points +z)
        o0, o1 = 2 * n_seg + k, 2 * n_seg + kn
        faces.append((t0, o0, o1))
        faces.append((t0, o1, t1))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_scalloped_curve(
    *,
    radius_mm: float = 2.8,
    z_fn: Callable[[float], float],
    n_pts: int = 36,
) -> Tuple[Tuple[float, float, float], ...]:
    thetas = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    return tuple(
        (radius_mm * math.cos(float(th)), radius_mm * math.sin(float(th)), float(z_fn(float(th))))
        for th in thetas
    )


def _random_se3_1000mm(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    rot = q * d[None, :]
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1.0
    t_dir = rng.standard_normal(3)
    t_vec = (t_dir / np.linalg.norm(t_dir)) * 1000.0
    return rot, t_vec


def _apply_se3_pts(pts: np.ndarray, rot: np.ndarray, t_vec: np.ndarray) -> np.ndarray:
    return (rot @ pts.T).T + t_vec[None, :]


def _apply_se3_spec(spec: CustomAbutmentSpec, rot: np.ndarray, t_vec: np.ndarray) -> CustomAbutmentSpec:
    p_new = tuple(float(x) for x in (rot @ np.array(spec.platform_center_lps) + t_vec))
    a_new = tuple(float(x) for x in (rot @ np.array(spec.axis_apical_to_coronal_lps)))
    if spec.margin_curve_lps:
        c_arr = _apply_se3_pts(np.asarray(spec.margin_curve_lps, dtype=np.float64), rot, t_vec)
        c_new = tuple((float(r[0]), float(r[1]), float(r[2])) for r in c_arr)
    else:
        c_new = ()
    return dataclasses.replace(
        spec,
        platform_center_lps=p_new,
        axis_apical_to_coronal_lps=a_new,
        margin_curve_lps=c_new,
    )


def _unweld_triangle_soup(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an indexed triangle mesh into an STL-style unwelded triangle soup."""
    soup_v = verts[faces.ravel()].copy()
    soup_f = np.arange(len(soup_v), dtype=np.int64).reshape(-1, 3)
    return soup_v, soup_f


# =============================================================================
# 1. Analytical Anterior Scalloped Margin PASS & Circular Cuff Analytical Checks
# =============================================================================


def test_01_analytical_anterior_scalloped_margin_pass_and_closed_slab() -> None:
    # Anterior scalloped gingival crest: linear-in-y^2 (or exact planar-compatible scallop)
    # Build exact flat-crest + papillae-aligned scalloped curve where z_g = z_m + 0.70 mm identically!
    def z_gingiva(u: float, v: float) -> float:
        return 3.0 + 0.12 * v  # tilted anterior crest rising 0.12 mm/mm toward mesial papilla

    v_g, f_g = _make_grid_surface(z_gingiva, nu=8, nv=8)
    # Margin curve sits exactly 0.70 mm subgingival at every point on the 360-deg curve,
    # radius = 2.8 mm from R_p = 2.0 mm -> min z_m = 2.3 - 0.12*2.8 = 1.964 mm -> max flare = atan2(0.8, 1.964).
    curve = _make_scalloped_curve(
        radius_mm=2.8,
        z_fn=lambda th: (3.0 + 0.12 * 2.8 * math.sin(th)) - 0.70,
        n_pts=48,
    )
    spec = _default_spec(
        site_id="Anterior-11",
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.3,
        chimney_height_mm=4.5,
        indexing_geometry="internal_hex",
        indexing_radial_clearance_mm=0.025,
        margin_curve_lps=curve,
    )
    th = _default_thresholds()
    qc = evaluate_custom_abutment_qc(spec, v_g, f_g, thresholds=th, is_esthetic_zone=True, case_id="ABT-11")

    expected_min_z = min(pt[2] for pt in curve)
    expected_flare = math.degrees(math.atan2(2.8 - 2.0, expected_min_z))

    assert qc.status == "PASS" and qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.used_explicit_margin_curve is True
    assert qc.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-12)
    assert qc.max_supragingival_margin_exposure_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.mean_cement_margin_depth_mm == pytest.approx(0.70, abs=1e-12)
    assert qc.max_emergence_flare_angle_deg == pytest.approx(expected_flare, abs=1e-12)
    assert qc.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True

    # Analytical circular cuff (margin_curve_lps omitted) on tilted plane z(u,v) = 3.0 + 0.5*u:
    # For R=2.0, h_cuff=2.5: z_g(phi) = 3.0 + 1.0 cos(phi), depth = 0.5 + 1.0 cos(phi)
    # -> max_sub = 1.5, max_sup = 0.5, mean_depth = 0.5!
    v_tilt, f_tilt = _make_grid_surface(lambda u, v: 3.0 + 0.5 * u, nu=2, nv=2)
    spec_circ = _default_spec(
        site_id="Circ-12",
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.5,
        margin_curve_lps=(),
    )
    qc_circ = evaluate_custom_abutment_qc(
        spec_circ,
        v_tilt,
        f_tilt,
        thresholds=_default_thresholds(max_subgingival_cement_depth_mm=1.6, max_supragingival_margin_exposure_mm=0.6),
        is_esthetic_zone=True,
    )
    assert qc_circ.status == "PASS" and qc_circ.used_explicit_margin_curve is False
    assert qc_circ.margin_perimeter_mm == pytest.approx(2.0 * math.pi * 2.0, abs=1e-12)
    assert qc_circ.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc_circ.max_subgingival_cement_depth_mm == pytest.approx(1.5, abs=1e-12)
    assert qc_circ.max_supragingival_margin_exposure_mm == pytest.approx(0.5, abs=1e-12)
    assert qc_circ.mean_cement_margin_depth_mm == pytest.approx(0.5, abs=1e-12)
    assert qc_circ.max_emergence_flare_angle_deg == pytest.approx(0.0, abs=1e-12)

    # Closed outward gingival slab (z in [-1.5, 3.0]): apical back-face at z=-1.5 MUST be culled!
    v_slab, f_slab = _make_closed_gingival_slab(z_bot=-1.5, z_top=3.0)
    qc_slab = evaluate_custom_abutment_qc(
        _default_spec(gingival_cuff_height_mm=2.1, margin_curve_lps=()),
        v_slab,
        f_slab,
        thresholds=th,
    )
    assert qc_slab.status == "PASS"
    assert qc_slab.max_subgingival_cement_depth_mm == pytest.approx(0.90, abs=1e-12)
    assert qc_slab.max_supragingival_margin_exposure_mm == pytest.approx(0.0, abs=1e-12)


# =============================================================================
# 2. Localized Interproximal Deep Subgingival Cement Line FAIL (No Blind Spots!)
# =============================================================================


def test_02_localized_interproximal_deep_subgingival_pocket_and_segment_interior_catch() -> None:
    # (a) Explicit scalloped curve with localized interproximal deep pocket (2.35 mm > 1.50 mm).
    v_g, f_g = _make_flat_plane(z_level=3.5)
    curve = _make_scalloped_curve(
        radius_mm=2.6,
        z_fn=lambda th: 2.8 - 1.65 * math.exp(-((th - 0.5 * math.pi) / 0.12) ** 2),
        n_pts=64,
    )
    qc_deep = evaluate_custom_abutment_qc(
        _default_spec(margin_curve_lps=curve),
        v_g,
        f_g,
        thresholds=_default_thresholds(max_subgingival_cement_depth_mm=1.50),
    )
    expected_depth = max(3.5 - pt[2] for pt in curve)
    assert expected_depth > 2.30
    assert qc_deep.status == "FAIL" and qc_deep.passed is False
    assert qc_deep.failure_reasons == ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",)
    assert qc_deep.max_subgingival_cement_depth_mm == pytest.approx(expected_depth, abs=1e-12)

    # (b) ZERO vertex-only blind spots!
    # Coarse 4-vertex square margin at (u, v) = (±3, ±3), z = 2.0.
    # Every vertex of the margin sits under flat gingiva z = 2.5 (safe 0.50 mm depth!),
    # while a narrow 0.4 mm triangular gingival papilla peak rises to z = 4.40 (depth = 2.40 mm!)
    # strictly in the MIDDLE of the top edge (u = 0.0, v = 3.0), far from all 4 margin vertices!
    sq_curve = (
        (-3.0, -3.0, 2.0),
        (3.0, -3.0, 2.0),
        (3.0, 3.0, 2.0),
        (-3.0, 3.0, 2.0),
    )
    # Build clean manifold flat sheet z = 2.5 with a sharp localized pyramid peak at (0.0, 3.0, 4.40)
    # spanning u in [-0.2, 0.2], v in [2.8, 3.2] inside the surrounding [-6, 6]^2 plane.
    us = [-6.0, -0.2, 0.0, 0.2, 6.0]
    vs = [-6.0, 2.8, 3.0, 3.2, 6.0]
    verts_list: List[Tuple[float, float, float]] = []
    for y in vs:
        for x in us:
            z = 4.40 if (x == 0.0 and y == 3.0) else 2.50
            verts_list.append((x, y, z))
    faces_list: List[Tuple[int, int, int]] = []
    for j in range(len(vs) - 1):
        for i in range(len(us) - 1):
            a = j * len(us) + i
            b = a + 1
            c = a + len(us) + 1
            d = a + len(us)
            faces_list.append((a, b, c))
            faces_list.append((a, c, d))

    qc_mid = evaluate_custom_abutment_qc(
        _default_spec(
            platform_radius_mm=2.0,
            margin_curve_lps=sq_curve,
        ),
        np.asarray(verts_list, dtype=np.float64),
        np.asarray(faces_list, dtype=np.int64),
        thresholds=_default_thresholds(max_subgingival_cement_depth_mm=1.50, max_emergence_flare_angle_deg=60.0),
    )
    assert qc_mid.status == "FAIL"
    assert qc_mid.failure_reasons == ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",)
    assert qc_mid.max_subgingival_cement_depth_mm == pytest.approx(2.40, abs=1e-12)


# =============================================================================
# 3. Exposed Labial Metal Margin in Esthetic Zone FAIL vs Posterior Zone PASS
# =============================================================================


def test_03_exposed_labial_margin_esthetic_fail_and_posterior_pass() -> None:
    v_g, f_g = _make_flat_plane(z_level=2.0)
    # Labial edge rises to z = 2.65 -> 0.65 mm supragingival exposure!
    curve = _make_scalloped_curve(
        radius_mm=2.5,
        z_fn=lambda th: 1.5 + 1.15 * max(0.0, math.cos(th)),
        n_pts=36,
    )
    spec = _default_spec(margin_curve_lps=curve)
    th = _default_thresholds(max_supragingival_margin_exposure_mm=0.10)

    qc_est = evaluate_custom_abutment_qc(spec, v_g, f_g, thresholds=th, is_esthetic_zone=True)
    assert qc_est.status == "FAIL" and qc_est.passed is False
    assert qc_est.failure_reasons == ("MARGIN_EXPOSED_SUPRAGINGIVAL",)
    assert qc_est.max_supragingival_margin_exposure_mm == pytest.approx(0.65, abs=1e-12)
    assert qc_est.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)

    # Same abutment in posterior non-esthetic zone -> supragingival exposure is permitted (PASS!)
    qc_post = evaluate_custom_abutment_qc(spec, v_g, f_g, thresholds=th, is_esthetic_zone=False)
    assert qc_post.status == "PASS" and qc_post.passed is True
    assert qc_post.failure_reasons == ()
    assert qc_post.max_supragingival_margin_exposure_mm == pytest.approx(0.65, abs=1e-12)


# =============================================================================
# 4. Short Chimney, Excessive Flare Angle, Tight/Loose Indexing & Soft-Tissue Blanching
# =============================================================================


def test_04_short_chimney_excessive_flare_indexing_clearance_and_blanching_failures() -> None:
    v_g, f_g = _make_flat_plane(z_level=3.0)
    th = _default_thresholds()

    # (a) Short Ti-base chimney FAIL
    qc_chim = evaluate_custom_abutment_qc(
        _default_spec(chimney_height_mm=3.2, gingival_cuff_height_mm=2.2),
        v_g,
        f_g,
        thresholds=th,
    )
    assert qc_chim.status == "FAIL"
    assert qc_chim.failure_reasons == ("CHIMNEY_RETENTION_TOO_SHORT",)

    # (b) Excessive emergence flare angle FAIL (R_p=2.0, r_m=4.0, z_m=1.5 -> atan2(2.0, 1.5)=53.1301 deg > 45 deg)
    shelf_curve = _make_scalloped_curve(radius_mm=4.0, z_fn=lambda _th: 1.5, n_pts=32)
    qc_flare = evaluate_custom_abutment_qc(
        _default_spec(platform_radius_mm=2.0, margin_curve_lps=shelf_curve),
        v_g,
        f_g,
        thresholds=_default_thresholds(max_subgingival_cement_depth_mm=2.0, max_emergence_flare_angle_deg=45.0),
    )
    assert qc_flare.status == "FAIL"
    assert qc_flare.failure_reasons == ("EMERGENCE_FLARE_ANGLE_EXCEEDED",)
    assert qc_flare.max_emergence_flare_angle_deg == pytest.approx(math.degrees(math.atan2(2.0, 1.5)), abs=1e-12)

    # Platform-switched inward taper (r_m=1.7 < R_p=2.0) -> 0.0 deg flare PASS
    inward_curve = _make_scalloped_curve(radius_mm=1.7, z_fn=lambda _th: 2.2, n_pts=24)
    qc_inward = evaluate_custom_abutment_qc(
        _default_spec(platform_radius_mm=2.0, margin_curve_lps=inward_curve),
        v_g,
        f_g,
        thresholds=th,
    )
    assert qc_inward.status == "PASS" and qc_inward.max_emergence_flare_angle_deg == pytest.approx(0.0, abs=1e-12)

    # (c) Tight & loose indexing clearance FAIL across all engaging geometries; PASS on non_engaging
    for geom in ("internal_hex", "conical_hex", "trilobe"):
        qc_tight = evaluate_custom_abutment_qc(
            _default_spec(indexing_geometry=geom, indexing_radial_clearance_mm=0.004),
            v_g,
            f_g,
            thresholds=th,
        )
        assert qc_tight.status == "FAIL"
        assert qc_tight.failure_reasons == ("INDEXING_CLEARANCE_OUT_OF_RANGE",)

        qc_loose = evaluate_custom_abutment_qc(
            _default_spec(indexing_geometry=geom, indexing_radial_clearance_mm=0.065),
            v_g,
            f_g,
            thresholds=th,
        )
        assert qc_loose.status == "FAIL"
        assert qc_loose.failure_reasons == ("INDEXING_CLEARANCE_OUT_OF_RANGE",)

    qc_non_eng = evaluate_custom_abutment_qc(
        _default_spec(indexing_geometry="non_engaging", indexing_radial_clearance_mm=0.0),
        v_g,
        f_g,
        thresholds=th,
    )
    assert qc_non_eng.status == "PASS" and qc_non_eng.failure_reasons == ()

    # (d) Soft-tissue overcompression / radial blanching against gingival sulcus funnel!
    v_sulcus, f_sulcus = _make_sulcus_funnel_with_crest(
        r_sulcus_bot=2.3, r_sulcus_top=2.3, z_bot=0.0, z_crest=3.5, n_seg=64
    )
    # Gentle flare: R_p=2.0 -> r_m=2.7 at z_m=2.5 -> blanching = 2.7 - 2.3 = 0.40 mm <= 0.50 -> PASS
    gentle_curve = _make_scalloped_curve(radius_mm=2.7, z_fn=lambda _th: 2.5, n_pts=64)
    qc_bl_pass = evaluate_custom_abutment_qc(
        _default_spec(platform_radius_mm=2.0, margin_curve_lps=gentle_curve),
        v_sulcus,
        f_sulcus,
        thresholds=th,
    )
    assert qc_bl_pass.status == "PASS"
    assert qc_bl_pass.max_soft_tissue_blanching_mm == pytest.approx(0.40, abs=1e-3)

    # Bulbous over-compression: R_p=2.0 -> r_m=3.3 at z_m=2.5 (flare=27.47 deg <= 45 deg!),
    # radial blanching = 3.3 - 2.3 = 1.00 mm > 0.50 mm -> SOFT_TISSUE_OVERCOMPRESSION FAIL!
    bulb_curve = _make_scalloped_curve(radius_mm=3.3, z_fn=lambda _th: 2.5, n_pts=64)
    qc_bl_fail = evaluate_custom_abutment_qc(
        _default_spec(platform_radius_mm=2.0, margin_curve_lps=bulb_curve),
        v_sulcus,
        f_sulcus,
        thresholds=th,
    )
    assert qc_bl_fail.status == "FAIL"
    assert qc_bl_fail.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_bl_fail.max_soft_tissue_blanching_mm == pytest.approx(1.00, abs=1e-3)

    # (e) Continuous interior-of-triangle blanching check (NO vertex-only blind spot!):
    # Single tall vertical wall triangle at u = 2.3 mm with vertices ONLY at z = 0.0 and z = 3.49
    # plus disjoint top crest sheet at z = 3.5 -> exact radial compression at z = 2.5!
    v_crest, f_crest = _make_flat_plane(z_level=3.5, half_size=10.0)
    v_wall_one = np.array(
        [[2.3, -5.0, 0.0], [2.3, 5.0, 0.0], [2.3, 0.0, 3.49]],
        dtype=np.float64,
    )
    v_comb = np.vstack([v_crest, v_wall_one])
    f_comb = np.vstack([f_crest, np.array([[4, 5, 6]], dtype=np.int64)])
    sq_bulb = (
        (3.3, -3.3, 2.5),
        (3.3, 3.3, 2.5),
        (-3.3, 3.3, 2.5),
        (-3.3, -3.3, 2.5),
    )
    qc_wall_cont = evaluate_custom_abutment_qc(
        _default_spec(platform_radius_mm=2.0, margin_curve_lps=sq_bulb),
        v_comb,
        f_comb,
        thresholds=_default_thresholds(max_emergence_flare_angle_deg=60.0, max_soft_tissue_blanching_mm=0.50),
    )
    v_top_clip = 5.0 * (3.49 - 2.5) / 3.49
    expected_sq_radial = (3.3 - 2.3) * math.hypot(2.3, v_top_clip) / 2.3
    assert qc_wall_cont.status == "FAIL"
    assert qc_wall_cont.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_wall_cont.max_soft_tissue_blanching_mm == pytest.approx(expected_sq_radial, abs=1e-12)

    # Analytical circular cuff (R_p = 3.3, h_cuff = 2.5): exact interior peak at (2.3, 0.0, 2.5) = 1.000000 mm!
    qc_circ_wall = evaluate_custom_abutment_qc(
        _default_spec(platform_radius_mm=3.3, gingival_cuff_height_mm=2.5, margin_curve_lps=()),
        v_comb,
        f_comb,
        thresholds=_default_thresholds(max_soft_tissue_blanching_mm=0.50),
    )
    assert qc_circ_wall.status == "FAIL"
    assert qc_circ_wall.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_circ_wall.max_soft_tissue_blanching_mm == pytest.approx(1.00, abs=1e-12)

    # (f) Zero gingival cuff height (gingival_cuff_height_mm == 0.0) & duplicate closing margin point
    qc_zero_cuff = evaluate_custom_abutment_qc(
        _default_spec(gingival_cuff_height_mm=0.0, margin_curve_lps=()),
        _make_flat_plane(z_level=1.2)[0],
        _make_flat_plane(z_level=1.2)[1],
        thresholds=th,
    )
    assert qc_zero_cuff.status == "PASS"
    assert qc_zero_cuff.max_subgingival_cement_depth_mm == pytest.approx(1.2, abs=1e-12)
    assert qc_zero_cuff.max_emergence_flare_angle_deg == pytest.approx(0.0, abs=1e-12)

    closed_dup_curve = bulb_curve + (bulb_curve[0],)
    qc_dup_close = evaluate_custom_abutment_qc(
        _default_spec(platform_radius_mm=2.0, margin_curve_lps=closed_dup_curve),
        v_sulcus,
        f_sulcus,
        thresholds=th,
    )
    assert qc_dup_close.status == qc_bl_fail.status
    assert qc_dup_close.margin_perimeter_mm == pytest.approx(qc_bl_fail.margin_perimeter_mm, abs=1e-12)
    assert qc_dup_close.max_soft_tissue_blanching_mm == pytest.approx(
        qc_bl_fail.max_soft_tissue_blanching_mm, abs=1e-12
    )


# =============================================================================
# 5. Non-Overlapping & Partially-Overlapping Gingiva -> UNKNOWN (Fail Closed)
# =============================================================================


def test_05_non_overlapping_and_partial_gingiva_unknown_fail_closed() -> None:
    th = _default_thresholds()
    # Completely disjoint gingival mesh shifted +25 mm in X
    v_far, f_far = _make_flat_plane(z_level=3.0, half_size=4.0)
    v_far = v_far + np.array([25.0, 0.0, 0.0])

    for curve in ((), _make_scalloped_curve(radius_mm=2.5, z_fn=lambda _th: 2.2, n_pts=24)):
        qc_far = evaluate_custom_abutment_qc(_default_spec(margin_curve_lps=curve), v_far, f_far, thresholds=th)
        assert qc_far.status == "UNKNOWN" and qc_far.passed is False
        assert qc_far.failure_reasons == ("NO_GINGIVAL_SURFACE_OVERLAP",)
        assert qc_far.margin_coverage_fraction == pytest.approx(0.0, abs=1e-12)
        assert qc_far.max_subgingival_cement_depth_mm is None
        assert qc_far.max_supragingival_margin_exposure_mm is None
        assert qc_far.mean_cement_margin_depth_mm is None
        assert qc_far.max_soft_tissue_blanching_mm is None

    # Half-plane gingival mesh covering ONLY u >= 0 (50% coverage -> fail closed UNKNOWN!)
    v_half, f_half = _make_grid_surface(lambda _u, _v: 3.0, u_range=(0.0, 10.0), v_range=(-10.0, 10.0), nu=4, nv=4)
    for curve in ((), _make_scalloped_curve(radius_mm=2.5, z_fn=lambda _th: 2.2, n_pts=24)):
        qc_half = evaluate_custom_abutment_qc(_default_spec(margin_curve_lps=curve), v_half, f_half, thresholds=th)
        assert qc_half.status == "UNKNOWN" and qc_half.passed is False
        assert qc_half.failure_reasons == ("NO_GINGIVAL_SURFACE_OVERLAP",)
        assert 0.45 <= qc_half.margin_coverage_fraction <= 0.55


# =============================================================================
# 6. 16x SE(3) 1000 mm Invariance (< 1e-11) + Scale-Aware ULP Boundary Consistency
# =============================================================================


def test_06_se3_1000mm_16x_invariance_and_ulp_boundary_consistency() -> None:
    # (a) Explicit scalloped curve + tilted gingiva + sulcus wall across 16x SE(3) 1000 mm transforms
    v_sulcus, f_sulcus = _make_sulcus_funnel_with_crest(
        r_sulcus_bot=2.2, r_sulcus_top=2.2, z_bot=0.0, z_crest=3.5, n_seg=32
    )
    curve = _make_scalloped_curve(
        radius_mm=2.9,
        z_fn=lambda th: 2.4 + 0.35 * math.sin(th),
        n_pts=32,
    )
    spec = _default_spec(platform_radius_mm=2.0, margin_curve_lps=curve)
    th = _default_thresholds(max_soft_tissue_blanching_mm=0.60)
    ref = evaluate_custom_abutment_qc(spec, v_sulcus, f_sulcus, thresholds=th)
    assert ref.status == "FAIL" and "SOFT_TISSUE_OVERCOMPRESSION" in ref.failure_reasons

    # (b) Analytical circular cuff + tilted gingival plane across 16x SE(3) 1000 mm transforms
    v_tilt, f_tilt = _make_grid_surface(lambda u, v: 3.0 + 0.3 * u - 0.2 * v, nu=4, nv=4)
    spec_c = _default_spec(platform_radius_mm=2.0, gingival_cuff_height_mm=2.2, margin_curve_lps=())
    ref_c = evaluate_custom_abutment_qc(spec_c, v_tilt, f_tilt, thresholds=_default_thresholds())

    for seed in range(16):
        rot, t_vec = _random_se3_1000mm(13700 + seed)
        qc_s = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec, rot, t_vec),
            _apply_se3_pts(v_sulcus, rot, t_vec),
            f_sulcus,
            thresholds=th,
        )
        assert qc_s.status == ref.status and qc_s.failure_reasons == ref.failure_reasons
        assert abs(qc_s.margin_perimeter_mm - ref.margin_perimeter_mm) < 1e-11
        assert abs(qc_s.margin_coverage_fraction - ref.margin_coverage_fraction) < 1e-11
        assert abs(qc_s.max_subgingival_cement_depth_mm - ref.max_subgingival_cement_depth_mm) < 1e-11
        assert abs(qc_s.max_supragingival_margin_exposure_mm - ref.max_supragingival_margin_exposure_mm) < 1e-11
        assert abs(qc_s.mean_cement_margin_depth_mm - ref.mean_cement_margin_depth_mm) < 1e-11
        assert abs(qc_s.max_emergence_flare_angle_deg - ref.max_emergence_flare_angle_deg) < 1e-11
        assert abs(qc_s.max_soft_tissue_blanching_mm - ref.max_soft_tissue_blanching_mm) < 1e-11

        qc_c = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec_c, rot, t_vec),
            _apply_se3_pts(v_tilt, rot, t_vec),
            f_tilt,
            thresholds=_default_thresholds(),
        )
        assert qc_c.status == ref_c.status and qc_c.failure_reasons == ref_c.failure_reasons
        assert abs(qc_c.max_subgingival_cement_depth_mm - ref_c.max_subgingival_cement_depth_mm) < 1e-11
        assert abs(qc_c.max_supragingival_margin_exposure_mm - ref_c.max_supragingival_margin_exposure_mm) < 1e-11
        assert abs(qc_c.mean_cement_margin_depth_mm - ref_c.mean_cement_margin_depth_mm) < 1e-11

    # (c) Scale-aware ULP boundary consistency (1e-9 * max(1, abs(thr))) across 16x SE(3) 1000 mm!
    # Exact boundary: depth = 1.50 mm == thr, flare = 45.0 deg == thr, chimney = 4.0 == thr, clr = 0.04 == thr
    v_bnd, f_bnd = _make_flat_plane(z_level=3.5)
    bnd_curve = _make_scalloped_curve(radius_mm=4.0, z_fn=lambda _th: 2.0, n_pts=24)  # dr=2.0, z=2.0 -> 45.0 deg, depth=1.50
    spec_bnd = _default_spec(
        platform_radius_mm=2.0,
        chimney_height_mm=4.0,
        indexing_radial_clearance_mm=0.04,
        margin_curve_lps=bnd_curve,
    )
    th_exact = _default_thresholds(
        max_subgingival_cement_depth_mm=1.50,
        min_chimney_retention_height_mm=4.0,
        max_emergence_flare_angle_deg=45.0,
        max_indexing_clearance_mm=0.04,
    )
    th_just_tight = _default_thresholds(
        max_subgingival_cement_depth_mm=1.50 - 1e-5,
        min_chimney_retention_height_mm=4.0,
        max_emergence_flare_angle_deg=45.0,
        max_indexing_clearance_mm=0.04,
    )
    for seed in range(16):
        rot, t_vec = _random_se3_1000mm(13800 + seed)
        sp_r = _apply_se3_spec(spec_bnd, rot, t_vec)
        v_r = _apply_se3_pts(v_bnd, rot, t_vec)
        assert evaluate_custom_abutment_qc(sp_r, v_r, f_bnd, thresholds=th_exact).status == "PASS"
        q_fail = evaluate_custom_abutment_qc(sp_r, v_r, f_bnd, thresholds=th_just_tight)
        assert q_fail.status == "FAIL" and q_fail.failure_reasons == ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",)


# =============================================================================
# 7. Scaled-Norm 1e200 / 1e-300 Axis Safety & Coincident-Vertex Welding + Topology Gate
# =============================================================================


def test_07_scaled_norm_1e200_axis_and_mesh_welding_topology_gate() -> None:
    v_g, f_g = _make_flat_plane(z_level=3.0)
    th = _default_thresholds()

    # (a) 1e200 and 1e-300 axis vectors normalize safely without overflow/underflow!
    sp_huge = _default_spec(axis_apical_to_coronal_lps=(0.0, 0.0, 1e200))
    assert sp_huge.axis_apical_to_coronal_lps == (0.0, 0.0, 1.0)
    sp_diag = _default_spec(axis_apical_to_coronal_lps=(3e200, 4e200, 0.0))
    assert sp_diag.axis_apical_to_coronal_lps == pytest.approx((0.6, 0.8, 0.0), abs=1e-15)
    sp_tiny = _default_spec(axis_apical_to_coronal_lps=(0.0, 0.0, 1e-300))
    assert sp_tiny.axis_apical_to_coronal_lps == (0.0, 0.0, 1.0)
    qc_huge = evaluate_custom_abutment_qc(sp_huge, v_g, f_g, thresholds=th)
    assert qc_huge.status == "PASS" and qc_huge.max_subgingival_cement_depth_mm == pytest.approx(0.80, abs=1e-12)

    # Zero, NaN, Inf, bool, 10**400 axis -> rejected!
    for bad_ax in ((0.0, 0.0, 0.0), (float("nan"), 0.0, 1.0), (float("inf"), 0.0, 0.0), (True, 0, 1), (0, 0, 10**400)):
        with pytest.raises(CustomAbutmentError):
            _default_spec(axis_apical_to_coronal_lps=bad_ax)

    # (b) Valid unwelded STL-style triangle soup welds cleanly and matches indexed mesh!
    v_slab, f_slab = _make_closed_gingival_slab(z_bot=-1.5, z_top=3.0)
    v_soup, f_soup = _unweld_triangle_soup(v_slab, f_slab)
    qc_idx = evaluate_custom_abutment_qc(_default_spec(), v_slab, f_slab, thresholds=th)
    qc_soup = evaluate_custom_abutment_qc(_default_spec(), v_soup, f_soup, thresholds=th)
    assert qc_soup.status == qc_idx.status
    assert qc_soup.max_subgingival_cement_depth_mm == pytest.approx(qc_idx.max_subgingival_cement_depth_mm, abs=1e-12)

    # (c) Unwelded STL-style INVERTED closed box (negative volume hidden by unshared vertices) -> REJECTED!
    v_inv_soup, f_inv_soup = _unweld_triangle_soup(v_slab, f_slab[:, ::-1])
    with pytest.raises(CustomAbutmentError):
        evaluate_custom_abutment_qc(_default_spec(), v_inv_soup, f_inv_soup, thresholds=th)

    # (d) Unwelded STL-style NON-MANIFOLD edge (3 triangles sharing a geometric edge via 9 separate vertices) -> REJECTED!
    nm_v = np.array(
        [
            [0.0, 0.0, 3.0], [5.0, 0.0, 3.0], [2.5, 4.0, 3.0],
            [0.0, 0.0, 3.0], [5.0, 0.0, 3.0], [2.5, -4.0, 3.0],
            [0.0, 0.0, 3.0], [5.0, 0.0, 3.0], [2.5, 0.0, 6.0],
        ],
        dtype=np.float64,
    )
    nm_f = np.array([[0, 1, 2], [4, 3, 5], [6, 7, 8]], dtype=np.int64)
    with pytest.raises(CustomAbutmentError):
        evaluate_custom_abutment_qc(_default_spec(), nm_v, nm_f, thresholds=th)

    # (e) Unwelded DUPLICATE DIRECTED HALF-EDGE (inconsistent winding hidden by unshared vertices) -> REJECTED!
    flip_v = np.array(
        [
            [-5.0, -5.0, 3.0], [5.0, -5.0, 3.0], [5.0, 5.0, 3.0],
            [-5.0, -5.0, 3.0], [5.0, 5.0, 3.0], [-5.0, 5.0, 3.0],
        ],
        dtype=np.float64,
    )
    # Both triangles traverse (-5,-5)->(5,5) in the SAME direction after welding!
    flip_f = np.array([[0, 2, 1], [3, 4, 5]], dtype=np.int64)
    with pytest.raises(CustomAbutmentError):
        evaluate_custom_abutment_qc(_default_spec(), flip_v, flip_f, thresholds=th)

    # (f) Pinched / non-manifold vertex (2 triangles meeting only at a single welded vertex) -> REJECTED!
    pinch_v = np.array(
        [
            [0.0, 0.0, 3.0], [4.0, 0.0, 3.0], [2.0, 4.0, 3.0],
            [0.0, 0.0, 3.0], [-4.0, 0.0, 3.0], [-2.0, -4.0, 3.0],
        ],
        dtype=np.float64,
    )
    pinch_f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    with pytest.raises(CustomAbutmentError):
        evaluate_custom_abutment_qc(_default_spec(), pinch_v, pinch_f, thresholds=th)

    # (g) Self-intersecting gingival surface (crossing open planes) -> REJECTED!
    si_v = np.array(
        [
            [-5.0, -5.0, 3.0], [5.0, -5.0, 3.0], [5.0, 5.0, 3.0], [-5.0, 5.0, 3.0],
            [0.0, -5.0, 1.0], [0.0, 5.0, 1.0], [0.0, 5.0, 5.0], [0.0, -5.0, 5.0],
        ],
        dtype=np.float64,
    )
    si_f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    with pytest.raises(CustomAbutmentError):
        evaluate_custom_abutment_qc(_default_spec(), si_v, si_f, thresholds=th)

    # (h) NaN / Inf / bool / 1e200 / 10**400 / uint64 overflow in mesh -> CustomAbutmentError (never OverflowError)
    bad_meshes = [
        (np.array([[float("nan"), 0, 3], [1, 0, 3], [0, 1, 3]]), np.array([[0, 1, 2]])),
        (np.array([[float("inf"), 0, 3], [1, 0, 3], [0, 1, 3]]), np.array([[0, 1, 2]])),
        (np.array([[1e200, 0, 3], [1, 0, 3], [0, 1, 3]]), np.array([[0, 1, 2]])),
        (np.array([[True, False, True], [False, True, True], [True, True, False]], dtype=bool), np.array([[0, 1, 2]])),
        ([[10**400, 0.0, 3.0], [1.0, 0.0, 3.0], [0.0, 1.0, 3.0]], [[0, 1, 2]]),
        (v_g, [[0, 1, 10**400]]),
        (v_g, np.array([[0, 1, 2**63]], dtype=np.uint64)),
        (v_g, np.array([[True, False, True]], dtype=bool)),
    ]
    for bv, bf in bad_meshes:
        with pytest.raises(CustomAbutmentError):
            evaluate_custom_abutment_qc(_default_spec(), bv, bf, thresholds=th)

    # Invalid spec/threshold parameters -> CustomAbutmentError
    with pytest.raises(CustomAbutmentError):
        _default_spec(indexing_geometry="external_octagon")
    with pytest.raises(CustomAbutmentError):
        _default_spec(platform_radius_mm=0.0)
    with pytest.raises(CustomAbutmentError):
        _default_spec(gingival_cuff_height_mm=-0.1)
    with pytest.raises(CustomAbutmentError):
        _default_spec(chimney_height_mm=0.0)
    with pytest.raises(CustomAbutmentError):
        _default_spec(chimney_radius_mm=-1.0)
    with pytest.raises(CustomAbutmentError):
        _default_spec(indexing_radial_clearance_mm=-0.01)
    with pytest.raises(CustomAbutmentError):
        _default_spec(margin_curve_lps=((1.0, 0.0, 2.0), (0.0, 1.0, 2.0)))
    with pytest.raises(CustomAbutmentError):
        _default_thresholds(min_indexing_clearance_mm=0.05, max_indexing_clearance_mm=0.02)
    with pytest.raises(CustomAbutmentError):
        _default_thresholds(max_emergence_flare_angle_deg=95.0)


# =============================================================================
# 8. Forged PASS, EvilStr, Subclass/@property Shadowing & Monkeypatch Resistance
# =============================================================================


class _EvilStr(str):
    pass


class _EvilFloat(float):
    pass


class _EvilInt(int):
    pass


def test_08_forged_pass_evilstr_property_shadowing_and_monkeypatch_resistance() -> None:
    v_g, f_g = _make_flat_plane(z_level=3.0)
    th = _default_thresholds()
    qc_ok = evaluate_custom_abutment_qc(_default_spec(), v_g, f_g, thresholds=th)
    qc_fail = evaluate_custom_abutment_qc(_default_spec(chimney_height_mm=2.5), v_g, f_g, thresholds=th)
    assert qc_ok.status == "PASS" and qc_fail.status == "FAIL"

    # (a) Forged PASS from failing metrics -> rejected by CustomAbutmentQC.__post_init__
    forged_pass_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_pass_kw.update({"status": "PASS", "passed": True, "failure_reasons": ()})
    with pytest.raises(CustomAbutmentError):
        CustomAbutmentQC(**forged_pass_kw)

    # (b) Forged governance flags -> rejected
    for bad_gov in (
        {"evidence_tier": "CLINICAL"},
        {"review_mode": "approved"},
        {"requires_doctor_confirmation": False},
        {"frame": "RAS"},
        {"units": "cm"},
    ):
        kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        kw.update(bad_gov)
        with pytest.raises(CustomAbutmentError):
            CustomAbutmentQC(**kw)

    # (c) EvilStr values, EvilFloat/EvilInt, and EvilStr __dict__ keys -> rejected
    with pytest.raises(CustomAbutmentError):
        _default_spec(site_id=_EvilStr("Site-11"))
    with pytest.raises(CustomAbutmentError):
        _default_spec(indexing_geometry=_EvilStr("internal_hex"))
    with pytest.raises(CustomAbutmentError):
        _default_spec(platform_radius_mm=_EvilFloat(2.0))
    with pytest.raises(CustomAbutmentError):
        _default_spec(chimney_height_mm=_EvilInt(5))

    evil_key_qc = object.__new__(CustomAbutmentQC)
    base_d = dict(object.__getattribute__(qc_ok, "__dict__"))
    evil_d = {_EvilStr(k) if k == "status" else k: v for k, v in base_d.items()}
    object.__getattribute__(evil_key_qc, "__dict__").update(evil_d)
    with pytest.raises(CustomAbutmentError):
        evil_key_qc.validate()
    with pytest.raises(CustomAbutmentStepError):
        custom_abutment_diagnostics([evil_key_qc])

    # (d) Subclass & @property shadowing -> rejected
    class _ShadowQC(CustomAbutmentQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_qc = object.__new__(_ShadowQC)
    object.__getattribute__(sub_qc, "__dict__").update(object.__getattribute__(qc_fail, "__dict__"))
    with pytest.raises(CustomAbutmentError):
        CustomAbutmentQC.validate(sub_qc)
    with pytest.raises(CustomAbutmentStepError):
        custom_abutment_diagnostics([sub_qc])

    # Class-level @property descriptor injection directly onto CustomAbutmentQC -> blocked!
    CustomAbutmentQC.status = property(lambda self: "PASS")  # type: ignore[assignment]
    try:
        with pytest.raises(CustomAbutmentError):
            CustomAbutmentQC.validate(qc_fail)
        with pytest.raises(CustomAbutmentStepError):
            custom_abutment_diagnostics([qc_fail])
    finally:
        delattr(CustomAbutmentQC, "status")

    # (e) NFC vs NFD duplicate site_id rejected cleanly with zero echo!
    sid_nfc = "Vị_trí_11"
    sid_nfd = unicodedata.normalize("NFD", sid_nfc)
    assert sid_nfc != sid_nfd
    qc_nfc = evaluate_custom_abutment_qc(_default_spec(site_id=sid_nfc), v_g, f_g, thresholds=th)
    qc_nfd = evaluate_custom_abutment_qc(_default_spec(site_id=sid_nfd), v_g, f_g, thresholds=th)
    with pytest.raises(CustomAbutmentStepError) as exc_dup:
        custom_abutment_diagnostics([qc_nfc, qc_nfd])
    assert sid_nfc not in str(exc_dup.value) and sid_nfd not in str(exc_dup.value)

    # (f) FULL MONKEYPATCH ATTACK: patch ALL .validate methods + ivn.phi_f06_guard module attrs to no-ops!
    orig_qc_v = CustomAbutmentQC.validate
    orig_sp_v = CustomAbutmentSpec.validate
    orig_th_v = CustomAbutmentThresholds.validate
    orig_g_id = guard_mod.validate_clean_identifier
    orig_g_dd = guard_mod.validate_strict_dataclass_dict
    orig_g_fr = guard_mod.validate_closed_failure_reasons
    orig_g_np = guard_mod.validate_clean_nested_payload
    try:
        CustomAbutmentQC.validate = lambda self: None  # type: ignore[assignment]
        CustomAbutmentSpec.validate = lambda self: None  # type: ignore[assignment]
        CustomAbutmentThresholds.validate = lambda self: None  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = lambda v, **kw: v  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = lambda inst, ef, **kw: dict(object.__getattribute__(inst, "__dict__"))  # type: ignore[assignment]
        guard_mod.validate_closed_failure_reasons = lambda r, ac, **kw: r  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = lambda o, **kw: None  # type: ignore[assignment]

        # Forged PASS MUST still be blocked by custom_abutment_diagnostics!
        tampered_pass = CustomAbutmentQC(**forged_pass_kw)
        with pytest.raises(CustomAbutmentStepError):
            custom_abutment_diagnostics([tampered_pass])

        # Forged emergence flare angle lowered from 53 deg to 10 deg MUST still be blocked!
        shelf_curve = _make_scalloped_curve(radius_mm=4.0, z_fn=lambda _th: 1.5, n_pts=24)
        sp_shelf = _default_spec(margin_curve_lps=shelf_curve)
        bad_flare_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        bad_flare_kw.update(
            {
                "abutment_spec": sp_shelf,
                "used_explicit_margin_curve": True,
                "max_emergence_flare_angle_deg": 10.0,
            }
        )
        tampered_flare = CustomAbutmentQC(**bad_flare_kw)
        with pytest.raises(CustomAbutmentStepError):
            custom_abutment_diagnostics([tampered_flare])

        # PHI leak under monkeypatched ivn.phi_f06_guard MUST still be blocked with 0 echo!
        with pytest.raises(CustomAbutmentStepError) as exc_phi:
            custom_abutment_diagnostics([qc_ok], case_tag="PatientName=SecretNguyen")
        assert "SecretNguyen" not in str(exc_phi.value)
    finally:
        CustomAbutmentQC.validate = orig_qc_v  # type: ignore[assignment]
        CustomAbutmentSpec.validate = orig_sp_v  # type: ignore[assignment]
        CustomAbutmentThresholds.validate = orig_th_v  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = orig_g_id  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = orig_g_dd  # type: ignore[assignment]
        guard_mod.validate_closed_failure_reasons = orig_g_fr  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = orig_g_np  # type: ignore[assignment]


# =============================================================================
# 9. Zero-Echo PHI / DICOM PS3.15 / F06 Rejection & Clean Vietnamese Allowlist
# =============================================================================

_PHI_DICOM_F06_PAYLOADS = [
    ("PatientName=NguyenVanA", "NguyenVanA"),
    ("PatientID=PT00123", "PT00123"),
    ("OtherPatientNames=SYN", "OtherPatientNames"),
    ("AccessionNumber=991122", "991122"),
    ("StudyID=ST8844", "ST8844"),
    ("Benh_Nhan_TranVanB", "TranVanB"),
    ("Ho_Va_Ten_LeVanC", "LeVanC"),
    ("Ngay_Sinh:1985-04-12", "1985-04-12"),
    ("So_Dien_Thoai_0912345678", "0912345678"),
    ("Can_Cuoc_079090", "079090"),
    ("SITEDOB=20000101", "20000101"),
    ("SITEMRN88991", "88991"),
    ("doctor@clinic.vn", "clinic.vn"),
    ("123-45-6789", "45-6789"),
    ("1,2,3,4,5,6,7,8,9", "1,2,3"),
    ("/" + "Users/secret/abt.stl", "secret"),
    ("C:" + "\\clinic\\abt.dcm", "clinic"),
    ("Hounsfield_850", "850"),
    ("Misch_D2", "Misch"),
    ("Lekholm_Zarb_2", "Lekholm"),
    ("SITEHU850", "850"),
    ("SITEd2", "SITEd2"),
    ("D-5", "D-5"),
    ("GV_700", "700"),
    ("Mat_Do_Xuong", "Mat_Do"),
    ("pa\u03c4ient_01", "pa\u03c4ient"),
    ("H\u03bfu\u03b7sfield_850", "850"),
    ("\u202eABT_11", "ABT_11"),
]


@pytest.mark.parametrize(("bad_id", "secret"), _PHI_DICOM_F06_PAYLOADS)
def test_09_phi_dicom_f06_zero_echo_across_identifiers(bad_id: str, secret: str) -> None:
    v_g, f_g = _make_flat_plane(z_level=3.0)
    th = _default_thresholds()

    with pytest.raises(CustomAbutmentError) as e1:
        _default_spec(site_id=bad_id)
    assert bad_id not in str(e1.value) and secret not in str(e1.value)

    with pytest.raises(CustomAbutmentError) as e2:
        evaluate_custom_abutment_qc(_default_spec(), v_g, f_g, thresholds=th, case_id=bad_id)
    assert bad_id not in str(e2.value) and secret not in str(e2.value)

    qc_clean = evaluate_custom_abutment_qc(_default_spec(), v_g, f_g, thresholds=th)
    with pytest.raises(CustomAbutmentStepError) as e3:
        custom_abutment_diagnostics([qc_clean], case_tag=bad_id)
    assert bad_id not in str(e3.value) and secret not in str(e3.value)


@pytest.mark.parametrize(
    "clean_id",
    [
        "ABT-11",
        "Site-21",
        "QUAD_1",
        "SITE_ID_4",
        "BUILD_1",
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "Vị_trí_11",
        "trụ_phục_hình_r21",
    ],
)
def test_10_clean_ascii_and_vietnamese_allowlist_pass_end_to_end(clean_id: str) -> None:
    v_g, f_g = _make_flat_plane(z_level=3.0)
    th = _default_thresholds()
    qc = evaluate_custom_abutment_qc(_default_spec(site_id=clean_id), v_g, f_g, thresholds=th, case_id=clean_id)
    assert qc.status == "PASS" and qc.site_id == clean_id and qc.case_id == clean_id
    diag = custom_abutment_diagnostics([qc], case_tag=clean_id)
    assert diag["overall_status"] == "PASS" and diag["passed"] is True
    assert diag["case_tag"] == clean_id and diag["phi_free"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 10. ReviewGraph Immutability, Multi-Site Aggregation & Zero Duplicated Regexes
# =============================================================================


def test_11_review_graph_immutability_diagnostics_contract_and_no_dup_regexes() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("ios_gingiva", "mesh"))
    rg.add(Artifact("custom_abutment_11", "mesh", depends_on=["ios_gingiva"]))
    snap_before = deepcopy((rg.a, rg.log))

    v_g, f_g = _make_flat_plane(z_level=3.0)
    v_far = v_g + np.array([30.0, 0.0, 0.0])
    th = _default_thresholds()

    qc_pass = evaluate_custom_abutment_qc(_default_spec(site_id="Site-11"), v_g, f_g, thresholds=th)
    qc_unk = evaluate_custom_abutment_qc(_default_spec(site_id="Site-21"), v_far, f_g, thresholds=th)
    qc_fail = evaluate_custom_abutment_qc(_default_spec(site_id="Site-12", chimney_height_mm=2.5), v_g, f_g, thresholds=th)

    d_pass = custom_abutment_diagnostics([qc_pass], case_tag="case_rg_check", review_graph=rg)
    assert d_pass["overall_status"] == "PASS" and d_pass["passed"] is True
    assert d_pass["evidence_tier"] == "ESTIMATED"
    assert d_pass["review_mode"] == "draft_ai"
    assert d_pass["requires_doctor_confirmation"] is True
    assert d_pass["phi_free"] is True
    assert d_pass["review_graph_attached"] is True
    assert d_pass["review_graph_mutated"] is False
    json.dumps(d_pass, allow_nan=False)

    d_unk = custom_abutment_diagnostics((qc_pass, qc_unk), case_tag="case_rg_check", review_graph=rg)
    assert d_unk["overall_status"] == "UNKNOWN" and d_unk["passed"] is False and d_unk["n_unknown"] == 1

    d_fail = custom_abutment_diagnostics([qc_pass, qc_unk, qc_fail], case_tag="case_rg_check", review_graph=rg)
    assert d_fail["overall_status"] == "FAIL" and d_fail["passed"] is False and d_fail["n_failed"] == 1
    assert "CHIMNEY_RETENTION_TOO_SHORT" in d_fail["blocking_reasons"]

    d_empty = custom_abutment_diagnostics([], case_tag="case_rg_check", review_graph=rg)
    assert d_empty["overall_status"] == "UNKNOWN" and d_empty["passed"] is False

    # Reject UserList / bad review_graph
    with pytest.raises(CustomAbutmentStepError):
        custom_abutment_diagnostics(collections.UserList([qc_pass]))  # type: ignore[arg-type]
    with pytest.raises(CustomAbutmentStepError):
        custom_abutment_diagnostics([qc_pass], review_graph={"fake": True})

    # ReviewGraph 100% untouched
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("custom_abutment_11") is False
    with pytest.raises(ReviewError):
        rg.transition("custom_abutment_11", "under_review", by="ai_agent")

    # Exact closed failure reasons & zero duplicated regexes in BOTH new modules
    assert CUSTOM_ABUTMENT_FAILURE_REASONS == (
        "CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",
        "MARGIN_EXPOSED_SUPRAGINGIVAL",
        "CHIMNEY_RETENTION_TOO_SHORT",
        "EMERGENCE_FLARE_ANGLE_EXCEEDED",
        "INDEXING_CLEARANCE_OUT_OF_RANGE",
        "SOFT_TISSUE_OVERCOMPRESSION",
        "MESH_TOPOLOGY_INVALID",
        "NO_GINGIVAL_SURFACE_OVERLAP",
        "INDEXING_CLEARANCE_UNVERIFIED",
    )
    assert INDEXING_GEOMETRIES == frozenset({"internal_hex", "conical_hex", "trilobe", "non_engaging"})
    assert "re" not in abt_mod.__dict__
    core_src = (_REPO_ROOT / "ivn" / "custom_abutment_qc.py").read_text(encoding="utf-8")
    step_src = (_SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "custom_abutment_step.py").read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src


# =============================================================================
# 11. Real Anonymized BlueSky Demo Bundles Smoke via get_real_bundle (real_lower & real_upper)
# =============================================================================


def _extract_clean_real_gingival_roi(
    verts_lps: np.ndarray,
    faces: np.ndarray,
    *,
    is_upper: bool,
    platform_radius_mm: float = 1.8,
    gingival_cuff_height_mm: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], Tuple[float, float, float]]:
    """Extract a clean manifold interior coronal crest ROI patch from a real IOS arch mesh.

    Selects interior coronal crest anchor candidates farthest from open scan borders, scan holes,
    and non-manifold defect edges (never distal scan edges via ``argmax(|x|)``) and verifies that
    the cleaned manifold ROI provides full 360-deg coverage (``cov >= 0.9999``).
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    axis = np.array([0.0, 0.0, -1.0 if is_upper else 1.0], dtype=np.float64)
    z_all = verts_lps @ axis

    # Compute valid non-degenerate faces and per-face coronal alignment |n . axis|.
    e1_all = verts_lps[faces[:, 1]] - verts_lps[faces[:, 0]]
    e2_all = verts_lps[faces[:, 2]] - verts_lps[faces[:, 0]]
    cross_all = np.cross(e1_all, e2_all)
    nlen_all = np.linalg.norm(cross_all, axis=1)
    good_mask = nlen_all > 1e-10
    valid_f = faces[good_mask]
    abs_nz_f = np.abs(cross_all[good_mask] @ axis) / nlen_all[good_mask]

    # Identify boundary & non-manifold defect vertices on the full IOS mesh (handling unwelded soups cleanly).
    n_v_all = len(verts_lps)
    n_vf = len(valid_f)

    def _find_boundary_vert_mask(f_idx: np.ndarray, nv: int) -> Tuple[np.ndarray, float]:
        de = np.concatenate([f_idx[:, [0, 1]], f_idx[:, [1, 2]], f_idx[:, [2, 0]]], axis=0)
        ue = np.sort(de, axis=1)
        keys = ue[:, 0].astype(np.int64) * nv + ue[:, 1].astype(np.int64)
        ord_e = np.argsort(keys, kind="mergesort")
        sk = keys[ord_e]
        df = np.empty(len(sk), dtype=bool)
        df[0] = True
        df[1:] = sk[1:] != sk[:-1]
        st = np.flatnonzero(df)
        cnts = np.diff(np.append(st, len(sk)))
        bnd_runs = cnts != 2
        bnd_frac = float(np.mean(cnts == 1)) if len(cnts) > 0 else 1.0
        mask = np.zeros(nv, dtype=bool)
        if np.any(bnd_runs):
            bad_e = ue[ord_e[st[bnd_runs]]]
            mask[bad_e[:, 0]] = True
            mask[bad_e[:, 1]] = True
        return mask, bnd_frac

    bnd_mask, single_edge_frac = _find_boundary_vert_mask(valid_f, n_v_all)
    if single_edge_frac > 0.90 and n_vf >= 20:
        # Unwelded STL soup: weld rounded coordinates temporarily to detect true topological boundaries.
        _uv_q, inv_q = np.unique(np.round(verts_lps, 5), axis=0, return_inverse=True)
        w_f = inv_q[valid_f]
        w_bnd, _ = _find_boundary_vert_mask(w_f, len(_uv_q))
        bnd_mask = w_bnd[inv_q]

    coronal_v_mask = np.zeros(n_v_all, dtype=bool)
    cor_faces = valid_f[abs_nz_f >= 0.45]
    if len(cor_faces) > 0:
        coronal_v_mask[cor_faces.ravel()] = True
    else:
        coronal_v_mask[:] = True

    z_thresh = float(np.percentile(z_all, 60.0))
    cand_ids = np.flatnonzero(coronal_v_mask & (z_all >= z_thresh))
    if len(cand_ids) == 0:
        cand_ids = np.flatnonzero(z_all >= z_thresh)

    xy_all = verts_lps[:, :2]
    if np.any(bnd_mask):
        bnd_tree = cKDTree(xy_all[bnd_mask])
        d_score, _ = bnd_tree.query(xy_all[cand_ids])
        d_score = np.asarray(d_score, dtype=np.float64)
    else:
        # Closed mesh without boundary edges: rank by coronal neighbor density within r = 2.5 mm.
        cor_tree = cKDTree(xy_all[cand_ids])
        counts_nb = np.array([len(nb) for nb in cor_tree.query_ball_point(xy_all[cand_ids], r=2.5)], dtype=np.float64)
        d_score = counts_nb

    # Sort candidates by interior clearance descending (tie-break by higher coronal elevation).
    rank_order = np.lexsort((-z_all[cand_ids], -d_score))
    selected_anchors: List[np.ndarray] = []
    for idx_r in rank_order.tolist():
        pt = verts_lps[int(cand_ids[idx_r])]
        if all(float(np.hypot(pt[0] - prev[0], pt[1] - prev[1])) >= 3.5 for prev in selected_anchors):
            selected_anchors.append(pt)
            if len(selected_anchors) >= 12:
                break
    if not selected_anchors:
        selected_anchors.append(verts_lps[int(cand_ids[int(rank_order[0])])])

    def _clean_roi_at(anchor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rel = verts_lps - anchor[None, :]
        rel_z = rel @ axis
        rel_h = rel - rel_z[:, None] * axis[None, :]
        r_h = np.linalg.norm(rel_h, axis=1)
        v_keep = (r_h <= 7.5) & (rel_z >= -10.0) & (rel_z <= 12.0)
        f_mask = v_keep[faces[:, 0]] & v_keep[faces[:, 1]] & v_keep[faces[:, 2]]
        sub_f = faces[f_mask]
        if len(sub_f) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

        e1 = verts_lps[sub_f[:, 1]] - verts_lps[sub_f[:, 0]]
        e2 = verts_lps[sub_f[:, 2]] - verts_lps[sub_f[:, 0]]
        sub_f = sub_f[np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-10]
        if len(sub_f) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

        used_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
        roi_v = np.asarray(verts_lps[used_v], dtype=np.float64)
        roi_f = inv.reshape(-1, 3).astype(np.int64)

        def _prune_pinches_and_largest_comp(rv: np.ndarray, rf: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            for _ in range(8):
                nf = len(rf)
                if nf == 0:
                    break
                nv = len(rv)
                dir_e = np.concatenate([rf[:, [0, 1]], rf[:, [1, 2]], rf[:, [2, 0]]], axis=0)
                undir_e = np.sort(dir_e, axis=1)
                keys = undir_e[:, 0] * nv + undir_e[:, 1]
                order = np.argsort(keys, kind="mergesort")
                s_keys = keys[order]
                fids = np.tile(np.arange(nf, dtype=np.int64), 3)[order]
                diff = np.empty(len(s_keys), dtype=bool)
                diff[0] = True
                diff[1:] = s_keys[1:] != s_keys[:-1]
                starts = np.flatnonzero(diff)
                counts = np.diff(np.append(starts, len(s_keys)))

                # Drop any non-manifold >2-face edge clusters first if present.
                if np.any(counts > 2):
                    drop_nm: set = set()
                    for st_i, cn_i in zip(starts[counts > 2].tolist(), counts[counts > 2].tolist()):
                        for off in range(2, cn_i):
                            drop_nm.add(int(fids[st_i + off]))
                    km_nm = np.ones(nf, dtype=bool)
                    for dfi in drop_nm:
                        km_nm[dfi] = False
                    rf = rf[km_nm]
                    if len(rf) == 0:
                        break
                    uv_nm, inv_nm = np.unique(rf.ravel(), return_inverse=True)
                    rv = rv[uv_nm]
                    rf = inv_nm.reshape(-1, 3).astype(np.int64)
                    continue

                cnt2 = starts[counts == 2]
                if len(cnt2) > 0:
                    fa = fids[cnt2]
                    fb = fids[cnt2 + 1]
                    adj = csr_matrix(
                        (np.ones(2 * len(fa), dtype=np.int8), (np.concatenate([fa, fb]), np.concatenate([fb, fa]))),
                        shape=(nf, nf),
                    )
                    _nc, labels = connected_components(adj, directed=False)
                    largest = int(np.argmax(np.bincount(labels)))
                    keep_comp = labels == largest
                    if not np.all(keep_comp):
                        rf = rf[keep_comp]
                        uv2, inv2 = np.unique(rf.ravel(), return_inverse=True)
                        rv = rv[uv2]
                        rf = inv2.reshape(-1, 3).astype(np.int64)
                        continue

                edge_map: dict = {}
                v_map: List[List[int]] = [[] for _ in range(len(rv))]
                for fi in range(len(rf)):
                    a, b, c = int(rf[fi, 0]), int(rf[fi, 1]), int(rf[fi, 2])
                    v_map[a].append(fi)
                    v_map[b].append(fi)
                    v_map[c].append(fi)
                    for u, w in ((a, b), (b, c), (c, a)):
                        ek = (u, w) if u < w else (w, u)
                        edge_map.setdefault(ek, []).append(fi)
                drop_faces: set = set()
                for vi, inc in enumerate(v_map):
                    if len(inc) <= 1:
                        continue
                    inc_set = set(inc)
                    fans: List[List[int]] = []
                    seen: set = set()
                    for start_f in inc:
                        if start_f in seen:
                            continue
                        comp: List[int] = [start_f]
                        seen.add(start_f)
                        stk = [start_f]
                        while stk:
                            cf = stk.pop()
                            for other in (int(rf[cf, 0]), int(rf[cf, 1]), int(rf[cf, 2])):
                                if other == vi:
                                    continue
                                ek = (vi, other) if vi < other else (other, vi)
                                for nb in edge_map[ek]:
                                    if nb in inc_set and nb not in seen:
                                        seen.add(nb)
                                        comp.append(nb)
                                        stk.append(nb)
                        fans.append(comp)
                    if len(fans) > 1:
                        fans.sort(key=len, reverse=True)
                        for small_fan in fans[1:]:
                            drop_faces.update(small_fan)
                if not drop_faces:
                    break
                keep_mask = np.ones(len(rf), dtype=bool)
                for df_idx in drop_faces:
                    keep_mask[df_idx] = False
                rf = rf[keep_mask]
                if len(rf) == 0:
                    break
                uv2, inv2 = np.unique(rf.ravel(), return_inverse=True)
                rv = rv[uv2]
                rf = inv2.reshape(-1, 3).astype(np.int64)
            return rv, rf

        roi_v, roi_f = _prune_pinches_and_largest_comp(roi_v, roi_f)

        # Strip any raw IOS scan self-intersecting triangles & re-compact manifold patch.
        from ivn.mesh_selfint import self_intersections

        for _ in range(4):
            if len(roi_f) == 0:
                break
            n_hits, _, si_pairs = self_intersections(roi_v, roi_f, backend="numpy", check_patch=True, return_pairs=True)
            if int(n_hits) == 0 or len(si_pairs) == 0:
                break
            bad_f = set()
            for pair in si_pairs:
                bad_f.add(int(pair[0]))
                bad_f.add(int(pair[1]))
            keep_si = np.ones(len(roi_f), dtype=bool)
            for bf in bad_f:
                if 0 <= bf < len(roi_f):
                    keep_si[bf] = False
            roi_f = roi_f[keep_si]
            if len(roi_f) == 0:
                break
            uv3, inv3 = np.unique(roi_f.ravel(), return_inverse=True)
            roi_v = roi_v[uv3]
            roi_f = inv3.reshape(-1, 3).astype(np.int64)
            roi_v, roi_f = _prune_pinches_and_largest_comp(roi_v, roi_f)
        return roi_v, roi_f

    probe_th = _default_thresholds(max_subgingival_cement_depth_mm=5.0, max_soft_tissue_blanching_mm=5.0)
    best_fallback: Optional[Tuple[float, np.ndarray, np.ndarray, Tuple[float, float, float]]] = None
    for anchor in selected_anchors:
        roi_v, roi_f = _clean_roi_at(anchor)
        if len(roi_f) < 50:
            continue
        platform = anchor - 3.0 * axis
        plat_t = (float(platform[0]), float(platform[1]), float(platform[2]))
        ax_t = (float(axis[0]), float(axis[1]), float(axis[2]))
        probe_spec = CustomAbutmentSpec(
            site_id="PROBE-ANCHOR",
            platform_center_lps=plat_t,
            axis_apical_to_coronal_lps=ax_t,
            platform_radius_mm=platform_radius_mm,
            gingival_cuff_height_mm=gingival_cuff_height_mm,
            chimney_height_mm=4.5,
            chimney_radius_mm=1.6,
            indexing_geometry="internal_hex",
            indexing_radial_clearance_mm=0.02,
        )
        try:
            probe_qc = evaluate_custom_abutment_qc(probe_spec, roi_v, roi_f, thresholds=probe_th, case_id="PROBE-01")
        except CustomAbutmentError:
            continue
        if probe_qc.margin_coverage_fraction >= 1.0 - 1e-4 and probe_qc.status in ("PASS", "FAIL"):
            return roi_v, roi_f, plat_t, ax_t
        if best_fallback is None or probe_qc.margin_coverage_fraction > best_fallback[0]:
            best_fallback = (probe_qc.margin_coverage_fraction, roi_v, roi_f, plat_t)

    if best_fallback is not None:
        return (
            best_fallback[1],
            best_fallback[2],
            best_fallback[3],
            (float(axis[0]), float(axis[1]), float(axis[2])),
        )
    raise AssertionError("Failed to extract a valid clean manifold interior crest ROI from IOS mesh")


def _find_demo_bundle_dir(case_key: str) -> Optional[Path]:
    env = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env:
        candidates.append(Path(env).expanduser() / case_key)
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles" / case_key)
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles" / case_key)
    for cand in candidates:
        try:
            if (cand / "manifest.json").is_file():
                return cand
        except OSError:
            continue
    return None


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_12_real_lower_and_real_upper_smoke_via_get_real_bundle(case_key: str) -> None:
    if _find_demo_bundle_dir(case_key) is None:
        pytest.skip(f"Demo bundle {case_key} not available in sandbox environment")

    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    assert bundle.meshes, f"{case_key}: expected at least one IOS mesh"
    ios_mesh = bundle.meshes[0] if case_key == "real_lower" else max(bundle.meshes, key=lambda m: len(m.faces))
    roi_v, roi_f, plat_lps, axis_lps = _extract_clean_real_gingival_roi(
        np.asarray(ios_mesh.vertices_lps, dtype=np.float64),
        np.asarray(ios_mesh.faces, dtype=np.int64),
        is_upper=(case_key == "real_upper"),
    )
    assert len(roi_f) >= 50

    spec = CustomAbutmentSpec(
        site_id=f"ABT-{case_key}",
        platform_center_lps=plat_lps,
        axis_apical_to_coronal_lps=axis_lps,
        platform_radius_mm=1.8,
        gingival_cuff_height_mm=2.0,
        chimney_height_mm=4.5,
        chimney_radius_mm=1.6,
        indexing_geometry="internal_hex",
        indexing_radial_clearance_mm=0.02,
    )
    th = _default_thresholds(max_subgingival_cement_depth_mm=3.0, max_soft_tissue_blanching_mm=2.0)

    qc = evaluate_custom_abutment_qc(spec, roi_v, roi_f, thresholds=th, is_esthetic_zone=True, case_id=f"CASE-{case_key}")
    assert qc.margin_coverage_fraction >= 1.0 - 1e-4, f"{case_key}: cov={qc.margin_coverage_fraction}"
    assert qc.status in ("PASS", "FAIL"), f"{case_key}: unexpected status={qc.status} reasons={qc.failure_reasons}"
    assert math.isfinite(qc.margin_perimeter_mm) and math.isfinite(qc.margin_coverage_fraction)
    assert qc.max_subgingival_cement_depth_mm is not None and math.isfinite(qc.max_subgingival_cement_depth_mm)
    assert qc.max_supragingival_margin_exposure_mm is not None and math.isfinite(qc.max_supragingival_margin_exposure_mm)
    assert qc.mean_cement_margin_depth_mm is not None and math.isfinite(qc.mean_cement_margin_depth_mm)
    assert qc.max_soft_tissue_blanching_mm is not None and math.isfinite(qc.max_soft_tissue_blanching_mm)

    # SE(3) 1000 mm invariance directly on real clinical IOS surface (ALL metrics unconditionally checked)!
    rot, t_vec = _random_se3_1000mm(13791 if case_key == "real_lower" else 13792)
    qc_se3 = evaluate_custom_abutment_qc(
        _apply_se3_spec(spec, rot, t_vec),
        _apply_se3_pts(roi_v, rot, t_vec),
        roi_f,
        thresholds=th,
        is_esthetic_zone=True,
        case_id=f"CASE-{case_key}",
    )
    assert qc_se3.status == qc.status and qc_se3.failure_reasons == qc.failure_reasons
    assert qc_se3.max_subgingival_cement_depth_mm is not None
    assert qc_se3.max_supragingival_margin_exposure_mm is not None
    assert qc_se3.mean_cement_margin_depth_mm is not None
    assert qc_se3.max_soft_tissue_blanching_mm is not None
    assert abs(qc_se3.margin_coverage_fraction - qc.margin_coverage_fraction) < 1e-11
    assert abs(qc_se3.max_subgingival_cement_depth_mm - qc.max_subgingival_cement_depth_mm) < 1e-11
    assert abs(qc_se3.max_supragingival_margin_exposure_mm - qc.max_supragingival_margin_exposure_mm) < 1e-11
    assert abs(qc_se3.mean_cement_margin_depth_mm - qc.mean_cement_margin_depth_mm) < 1e-11
    assert abs(qc_se3.max_soft_tissue_blanching_mm - qc.max_soft_tissue_blanching_mm) < 1e-11

    rg = ReviewGraph()
    rg.add(Artifact(id=f"ios_{case_key}", kind="mesh"))
    snap = deepcopy((rg.a, rg.log))
    diag = custom_abutment_diagnostics([qc], case_tag=f"real_case_{case_key}", review_graph=rg)
    assert diag["overall_status"] == qc.status
    assert diag["evidence_tier"] == "ESTIMATED" and diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True and diag["phi_free"] is True
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 12. Mandatory AUDIT-V2137 Regressions (P1-1, P1-2, P1-3, P2-1, P2-2, P2-3)
# =============================================================================


def _make_tilted_closed_box(dv: float) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight closed box x in [-6, 2], y in [-6, 6], z in [-5, 3.5] with +x bottom tilted outward by dv."""
    v = np.array(
        [
            [-6.0, -6.0, -5.0],
            [2.0 + dv, -6.0, -5.0],
            [2.0 + dv, 6.0, -5.0],
            [-6.0, 6.0, -5.0],
            [-6.0, -6.0, 3.5],
            [2.0, -6.0, 3.5],
            [2.0, 6.0, 3.5],
            [-6.0, 6.0, 3.5],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return v, f


def _make_open_gingival_step(x_step: float, dv: float, z_hi: float = 3.5, z_lo: float = -5.0) -> Tuple[np.ndarray, np.ndarray]:
    """Open manifold gingival step dropping from z_hi (x <= x_step) to z_lo (x >= x_step + dv)."""
    v = np.array(
        [
            [-6.0, -6.0, z_hi],
            [x_step, -6.0, z_hi],
            [x_step, 6.0, z_hi],
            [-6.0, 6.0, z_hi],
            [x_step + dv, -6.0, z_lo],
            [x_step + dv, 6.0, z_lo],
            [6.0, -6.0, z_lo],
            [6.0, 6.0, z_lo],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [1, 4, 5], [1, 5, 2],
            [4, 6, 7], [4, 7, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def test_13_audit_p1_1_near_vertical_wall_extrapolation_and_clamping() -> None:
    """[P1-1] Eliminate unclamped plane-gradient overshoot on near-vertical walls + SE(3) 1000 mm < 1e-11."""
    th = _default_thresholds(max_subgingival_cement_depth_mm=1.50, max_soft_tissue_blanching_mm=2.50)

    # 1. Closed watertight box with +x bottom tilted outward by dv = 5e-11 (exact audit repro) AND dv = 2e-3 (kept wall clamp!)
    x_edge = 2.0 - 5e-12
    poly_curve = (
        (-2.0, -2.0, 2.8),
        (x_edge, -2.0, 2.8),
        (x_edge, 2.0, 2.8),
        (-2.0, 2.0, 2.8),
    )
    spec_poly = _default_spec(
        site_id="P1-1-BOX",
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.8,
        margin_curve_lps=poly_curve,
    )
    for dv in (5e-11, 2e-3):
        v_box, f_box = _make_tilted_closed_box(dv)
        qc_box = evaluate_custom_abutment_qc(spec_poly, v_box, f_box, thresholds=th)
        assert qc_box.status == "PASS" and qc_box.failure_reasons == ()
        assert qc_box.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-12)
        assert qc_box.max_supragingival_margin_exposure_mm == pytest.approx(0.0, abs=1e-12)
        assert qc_box.mean_cement_margin_depth_mm == pytest.approx(0.70, abs=1e-12)
        for seed in range(6):
            rot, t_vec = _random_se3_1000mm(14100 + seed)
            qc_r = evaluate_custom_abutment_qc(
                _apply_se3_spec(spec_poly, rot, t_vec),
                _apply_se3_pts(v_box, rot, t_vec),
                f_box,
                thresholds=th,
            )
            assert qc_r.status == "PASS" and qc_r.failure_reasons == ()
            assert abs(qc_r.max_subgingival_cement_depth_mm - qc_box.max_subgingival_cement_depth_mm) < 1e-11
            assert abs(qc_r.mean_cement_margin_depth_mm - qc_box.mean_cement_margin_depth_mm) < 1e-11

    # 2. Open gingival step (z=3.5 to z=-5.0, dv = 1e-11 exact repro AND dv = 2e-3 clamp test)
    for dv in (1e-11, 2e-3):
        v_step, f_step = _make_open_gingival_step(x_step=2.0, dv=dv)
        qc_step = evaluate_custom_abutment_qc(spec_poly, v_step, f_step, thresholds=th)
        assert qc_step.status == "PASS" and qc_step.failure_reasons == ()
        assert qc_step.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-12)
        rot, t_vec = _random_se3_1000mm(14120)
        qc_step_r = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec_poly, rot, t_vec),
            _apply_se3_pts(v_step, rot, t_vec),
            f_step,
            thresholds=th,
        )
        assert qc_step_r.status == "PASS"
        assert abs(qc_step_r.max_subgingival_cement_depth_mm - 0.70) < 1e-11

    # 3. Step-crossing circular cuff (dv = 1e-9 exact repro AND dv = 2e-3 clamp test; true max_sub = 1.500000 mm -> PASS)
    spec_circ = _default_spec(
        site_id="P1-1-CIRC",
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.0,
        margin_curve_lps=(),
    )
    th_circ = _default_thresholds(
        max_subgingival_cement_depth_mm=1.50,
        max_supragingival_margin_exposure_mm=10.0,
        max_soft_tissue_blanching_mm=3.0,
    )
    for dv in (1e-9, 8e-4, 2e-3):
        v_sc, f_sc = _make_open_gingival_step(x_step=0.5, dv=dv)
        qc_sc = evaluate_custom_abutment_qc(spec_circ, v_sc, f_sc, thresholds=th_circ, is_esthetic_zone=False)
        assert qc_sc.status == "PASS" and qc_sc.failure_reasons == ()
        assert qc_sc.max_subgingival_cement_depth_mm == pytest.approx(1.50, abs=1e-12)
        for seed in range(4):
            rot, t_vec = _random_se3_1000mm(14130 + seed)
            qc_sc_r = evaluate_custom_abutment_qc(
                _apply_se3_spec(spec_circ, rot, t_vec),
                _apply_se3_pts(v_sc, rot, t_vec),
                f_sc,
                thresholds=th_circ,
                is_esthetic_zone=False,
            )
            assert qc_sc_r.status == "PASS"
            assert abs(qc_sc_r.max_subgingival_cement_depth_mm - 1.50) < 1e-11
            assert abs(qc_sc_r.mean_cement_margin_depth_mm - qc_sc.mean_cement_margin_depth_mm) < 1e-11


def _make_closed_annular_collar(
    *,
    r_inner: float = 1.5,
    r_outer: float = 7.0,
    z_bot: float = -1.0,
    z_top: float = 3.5,
    n_seg: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight closed gingival block with an inward-facing cylindrical sulcus tunnel at r_inner."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    verts: List[Tuple[float, float, float]] = []
    # Ring 0: inner bottom, Ring 1: inner top, Ring 2: outer top, Ring 3: outer bottom
    for r_ring, z_ring in ((r_inner, z_bot), (r_inner, z_top), (r_outer, z_top), (r_outer, z_bot)):
        for th in thetas:
            verts.append((r_ring * math.cos(float(th)), r_ring * math.sin(float(th)), z_ring))
    faces: List[Tuple[int, int, int]] = []
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        ib0, ib1 = k, kn
        it0, it1 = n_seg + k, n_seg + kn
        ot0, ot1 = 2 * n_seg + k, 2 * n_seg + kn
        ob0, ob1 = 3 * n_seg + k, 3 * n_seg + kn
        # Inner sulcus wall (outward normal points inward toward axis)
        faces.append((ib0, it1, ib1))
        faces.append((ib0, it0, it1))
        # Top oral annulus (+z)
        faces.append((it0, ot0, ot1))
        faces.append((it0, ot1, it1))
        # Outer exterior wall (+r)
        faces.append((ob0, ob1, ot1))
        faces.append((ob0, ot1, ot0))
        # Bottom apical annulus (-z)
        faces.append((ib0, ib1, ob1))
        faces.append((ib0, ob1, ob0))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_14_audit_p1_2_closed_mesh_apical_backfaces_and_angled_implant() -> None:
    """[P1-2] Watertight closed apical back-faces & exterior walls never trigger phantom blanching."""
    th = _default_thresholds(max_subgingival_cement_depth_mm=4.0, max_soft_tissue_blanching_mm=0.20)

    # 1. Closed slab x in [-3, 3], y in [-6, 6], flat oral top z=3.5, 35-deg sloped bottom z_bot = 1.2 + 0.70*x
    v_sloped = np.array(
        [
            [-3.0, -6.0, 1.2 + 0.70 * (-3.0)],
            [3.0, -6.0, 1.2 + 0.70 * 3.0],
            [3.0, 6.0, 1.2 + 0.70 * 3.0],
            [-3.0, 6.0, 1.2 + 0.70 * (-3.0)],
            [-3.0, -6.0, 3.5],
            [3.0, -6.0, 3.5],
            [3.0, 6.0, 3.5],
            [-3.0, 6.0, 3.5],
        ],
        dtype=np.float64,
    )
    f_box = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    spec_circ = _default_spec(site_id="P1-2-SLOPE-C", platform_radius_mm=2.0, gingival_cuff_height_mm=2.8)
    qc_c = evaluate_custom_abutment_qc(spec_circ, v_sloped, f_box, thresholds=th)
    assert qc_c.status == "PASS" and qc_c.failure_reasons == ()
    assert qc_c.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_c.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-12)

    curve_25 = _make_scalloped_curve(radius_mm=2.5, z_fn=lambda _th: 2.8, n_pts=32)
    spec_exp = _default_spec(site_id="P1-2-SLOPE-E", platform_radius_mm=2.0, margin_curve_lps=curve_25)
    qc_e = evaluate_custom_abutment_qc(spec_exp, v_sloped, f_box, thresholds=th)
    assert qc_e.status == "PASS" and qc_e.failure_reasons == ()
    assert qc_e.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)

    # 2. Routine 35-deg angled anterior implant on a FLAT watertight closed cast slab z in [0.5, 4.5]
    v_flat_slab, f_flat_slab = _make_closed_gingival_slab(z_bot=0.5, z_top=4.5, half_size=12.0)
    ang35 = math.radians(35.0)
    spec_ang35 = _default_spec(
        site_id="P1-2-ANG35",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_apical_to_coronal_lps=(math.sin(ang35), 0.0, math.cos(ang35)),
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.8,
    )
    qc_ang = evaluate_custom_abutment_qc(
        spec_ang35,
        v_flat_slab,
        f_flat_slab,
        thresholds=_default_thresholds(max_subgingival_cement_depth_mm=5.0, max_soft_tissue_blanching_mm=0.20),
    )
    assert qc_ang.status == "PASS" and qc_ang.failure_reasons == ()
    assert qc_ang.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)
    for seed in range(6):
        rot, t_vec = _random_se3_1000mm(14200 + seed)
        qc_ang_r = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec_ang35, rot, t_vec),
            _apply_se3_pts(v_flat_slab, rot, t_vec),
            f_flat_slab,
            thresholds=_default_thresholds(max_subgingival_cement_depth_mm=5.0, max_soft_tissue_blanching_mm=0.20),
        )
        assert qc_ang_r.status == "PASS" and qc_ang_r.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)
        assert abs(qc_ang_r.max_subgingival_cement_depth_mm - qc_ang.max_subgingival_cement_depth_mm) < 1e-11

    # 3. Positive control: watertight closed collar WITH a true inward-facing sulcus wall at r = 1.5 MUST FAIL!
    v_col, f_col = _make_closed_annular_collar(r_inner=1.5, r_outer=8.0, z_bot=-1.0, z_top=3.5, n_seg=64)
    spec_col = _default_spec(site_id="P1-2-COLLAR", platform_radius_mm=2.0, gingival_cuff_height_mm=2.5)
    th_col = _default_thresholds(max_subgingival_cement_depth_mm=2.0, max_soft_tissue_blanching_mm=0.20)
    qc_col = evaluate_custom_abutment_qc(spec_col, v_col, f_col, thresholds=th_col)
    expected_col_bl = 2.0 - 1.5 * math.cos(math.pi / 64.0)
    assert qc_col.status == "FAIL" and qc_col.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_col.max_soft_tissue_blanching_mm == pytest.approx(expected_col_bl, abs=1e-12)
    for seed in range(4):
        rot, t_vec = _random_se3_1000mm(14250 + seed)
        qc_col_r = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec_col, rot, t_vec),
            _apply_se3_pts(v_col, rot, t_vec),
            f_col,
            thresholds=th_col,
        )
        assert qc_col_r.status == "FAIL" and qc_col_r.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
        assert abs(qc_col_r.max_soft_tissue_blanching_mm - qc_col.max_soft_tissue_blanching_mm) < 1e-11


def _make_9v13f_crater_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Exact 9-vertex, 13-face single-component valid open manifold crater mesh from AUDIT-V2137 [P1-3].

    Central sloped floor triangle [(2.2, 0, 2.8), (-1.1, 2.0, 0.3), (-1.1, -2.0, 0.3)] passes
    strictly through (0, 0, 1.1333333333333333) while all edges stay at r >= 1.10 mm.
    """
    r_mid = 3.2
    r_out = 9.0
    ang_mid = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    verts = np.array(
        [
            [2.2, 0.0, 2.8],
            [-1.1, 2.0, 0.3],
            [-1.1, -2.0, 0.3],
            [r_mid * math.cos(ang_mid[0]), r_mid * math.sin(ang_mid[0]), 3.5],
            [r_mid * math.cos(ang_mid[1]), r_mid * math.sin(ang_mid[1]), 3.5],
            [r_mid * math.cos(ang_mid[2]), r_mid * math.sin(ang_mid[2]), 3.5],
            [r_out * math.cos(ang_mid[0]), r_out * math.sin(ang_mid[0]), 3.5],
            [r_out * math.cos(ang_mid[1]), r_out * math.sin(ang_mid[1]), 3.5],
            [r_out * math.cos(ang_mid[2]), r_out * math.sin(ang_mid[2]), 3.5],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 3, 4], [0, 4, 1],
            [1, 4, 5], [1, 5, 2],
            [2, 5, 3], [2, 3, 0],
            [3, 6, 7], [3, 7, 4],
            [4, 7, 8], [4, 8, 5],
            [5, 8, 6], [5, 6, 3],
        ],
        dtype=np.int64,
    )
    return verts, faces


def test_15_audit_p1_3_interior_axial_origin_tissue_obstruction() -> None:
    """[P1-3] Catch strictly interior axial (0, 0) tissue obstructions on circular AND explicit margins."""
    v_cr, f_cr = _make_9v13f_crater_mesh()
    assert v_cr.shape == (9, 3) and f_cr.shape == (13, 3)

    # 1. Circular cuff (R_p=2.0, cuff_h=2.8, max_blanch=1.00): true blanch = 2.000000 -> FAIL!
    spec_c = _default_spec(site_id="P1-3-CRATER-C", platform_radius_mm=2.0, gingival_cuff_height_mm=2.8)
    th_c = _default_thresholds(
        max_subgingival_cement_depth_mm=5.0,
        max_supragingival_margin_exposure_mm=5.0,
        max_soft_tissue_blanching_mm=1.00,
    )
    qc_c = evaluate_custom_abutment_qc(spec_c, v_cr, f_cr, thresholds=th_c, is_esthetic_zone=False)
    assert qc_c.status == "FAIL" and qc_c.passed is False
    assert qc_c.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_c.max_soft_tissue_blanching_mm == pytest.approx(2.0, abs=1e-12)

    # 2. Explicit 8-pt margin (r=2.5, z=2.8, max_blanch=1.25): true blanch = 2.202380952381 -> FAIL!
    oct_curve = _make_scalloped_curve(radius_mm=2.5, z_fn=lambda _th: 2.8, n_pts=8)
    spec_e = _default_spec(site_id="P1-3-CRATER-E", platform_radius_mm=2.0, margin_curve_lps=oct_curve)
    th_e = _default_thresholds(
        max_subgingival_cement_depth_mm=5.0,
        max_supragingival_margin_exposure_mm=5.0,
        max_soft_tissue_blanching_mm=1.25,
    )
    expected_bl_oct = 2.0 + ((3.4 / 3.0) / 2.8) * (2.5 - 2.0)
    qc_e = evaluate_custom_abutment_qc(spec_e, v_cr, f_cr, thresholds=th_e, is_esthetic_zone=False)
    assert qc_e.status == "FAIL" and qc_e.passed is False
    assert qc_e.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_e.max_soft_tissue_blanching_mm == pytest.approx(expected_bl_oct, abs=1e-12)

    # Verify exact SE(3) 1000 mm invariance (< 1e-11) for BOTH circular and explicit on crater mesh!
    for seed in range(6):
        rot, t_vec = _random_se3_1000mm(14300 + seed)
        v_r = _apply_se3_pts(v_cr, rot, t_vec)
        qc_cr = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec_c, rot, t_vec), v_r, f_cr, thresholds=th_c, is_esthetic_zone=False
        )
        assert qc_cr.status == "FAIL" and qc_cr.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
        assert abs(qc_cr.max_soft_tissue_blanching_mm - 2.0) < 1e-11

        qc_er = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec_e, rot, t_vec), v_r, f_cr, thresholds=th_e, is_esthetic_zone=False
        )
        assert qc_er.status == "FAIL" and qc_er.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
        assert abs(qc_er.max_soft_tissue_blanching_mm - expected_bl_oct) < 1e-11

    # 3. Closed solid crater mesh (extruded downward to z=-4.0) MUST ALSO catch axial (0, 0) obstruction!
    v_cr_closed = np.vstack([v_cr, np.column_stack([v_cr[6:9, :2], np.full(3, -4.0)])])
    f_cr_closed = np.vstack(
        [
            f_cr,
            np.array(
                [
                    [6, 9, 10], [6, 10, 7],
                    [7, 10, 11], [7, 11, 8],
                    [8, 11, 9], [8, 9, 6],
                    [9, 11, 10],
                ],
                dtype=np.int64,
            ),
        ]
    )
    qc_cl_c = evaluate_custom_abutment_qc(spec_c, v_cr_closed, f_cr_closed, thresholds=th_c, is_esthetic_zone=False)
    assert qc_cl_c.status == "FAIL" and qc_cl_c.max_soft_tissue_blanching_mm == pytest.approx(2.0, abs=1e-12)
    qc_cl_e = evaluate_custom_abutment_qc(spec_e, v_cr_closed, f_cr_closed, thresholds=th_e, is_esthetic_zone=False)
    assert qc_cl_e.status == "FAIL" and qc_cl_e.max_soft_tissue_blanching_mm == pytest.approx(expected_bl_oct, abs=1e-12)

    # 4. Scalloped sector where z_0 = 2.0 cuts strictly inside a sloped margin segment (lam_cut = 0.5)!
    # Central triangle at z_0 = 2.0 with |nz|/n = 0.8086 < 0.85: [(2.2, 0, 3.6), (-1.1, 2.0, 1.2), (-1.1, -2.0, 1.2)]
    v_sc_cr = v_cr.copy()
    v_sc_cr[0, 2] = 3.6
    v_sc_cr[1, 2] = 1.2
    v_sc_cr[2, 2] = 1.2  # z_0 = (3.6 + 1.2 + 1.2) / 3 = 2.0 exactly!
    v_sc_cr[3:, 2] = 4.2
    # Margin segment (4.0, 0.0, 1.0) -> (2.2, 0.5, 3.0) crosses z_m == 2.0 at lam = 0.5 -> r_m = hypot(3.1, 0.25) = 3.1100643 mm!
    scallop_asym = (
        (4.0, 0.0, 1.0),
        (2.2, 0.5, 3.0),
        (0.0, 2.2, 2.5),
        (-2.2, 0.0, 2.5),
        (0.0, -2.2, 2.5),
    )
    spec_asym = _default_spec(site_id="P1-3-ASYM", platform_radius_mm=2.0, margin_curve_lps=scallop_asym)
    qc_asym = evaluate_custom_abutment_qc(
        spec_asym,
        v_sc_cr,
        f_cr,
        thresholds=_default_thresholds(
            max_subgingival_cement_depth_mm=5.0,
            max_supragingival_margin_exposure_mm=5.0,
            max_emergence_flare_angle_deg=80.0,
            max_soft_tissue_blanching_mm=2.50,
        ),
        is_esthetic_zone=False,
    )
    expected_interior_bl = math.hypot(3.1, 0.25)
    assert qc_asym.status == "FAIL" and qc_asym.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_asym.max_soft_tissue_blanching_mm == pytest.approx(expected_interior_bl, abs=1e-12)

    # 5. Open vertical wall passing straight through (0, 0) from z=0..2.5 with explicit margin (r=3.0, z=2.5) -> blanch=3.0 FAIL!
    v_top, f_top = _make_flat_plane(z_level=3.5, half_size=10.0)
    v_vwall = np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 2.5]], dtype=np.float64)
    v_comb = np.vstack([v_top, v_vwall])
    f_comb = np.vstack([f_top, np.array([[4, 5, 6]], dtype=np.int64)])
    circ3_curve = _make_scalloped_curve(radius_mm=3.0, z_fn=lambda _th: 2.5, n_pts=16)
    qc_vw = evaluate_custom_abutment_qc(
        _default_spec(site_id="P1-3-VWALL", platform_radius_mm=2.0, margin_curve_lps=circ3_curve),
        v_comb,
        f_comb,
        thresholds=_default_thresholds(max_soft_tissue_blanching_mm=1.0),
    )
    assert qc_vw.status == "FAIL" and qc_vw.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_vw.max_soft_tissue_blanching_mm == pytest.approx(3.0, abs=1e-12)


def test_16_audit_p2_1_margin_curve_axis_winding_selfint_and_subplatform() -> None:
    """[P2-1] Reject axis-crossing, zero-winding off-axis, self-intersecting, and sub-platform margin loops."""
    bad_curves = [
        # Axis-crossing segment ((-2,0,2) -> (2,0,2))
        ((-2.0, 0.0, 2.0), (2.0, 0.0, 2.0), (0.0, 2.0, 2.0)),
        # Off-axis loop with 0 winding around (0, 0)
        ((1.0, -1.0, 2.0), (3.0, -1.0, 2.0), (3.0, 1.0, 2.0), (1.0, 1.0, 2.0)),
        # Apical sub-platform inward loop (z = -1.0 < 0)
        ((1.0, 1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0)),
        # Single vertex dipped below platform (z = -0.05)
        ((2.5, 0.0, 2.0), (0.0, 2.5, -0.05), (-2.5, 0.0, 2.0), (0.0, -2.5, 2.0)),
        # Self-intersecting bowtie
        ((-2.0, -2.0, 2.0), (2.0, 2.0, 2.0), (-2.0, 2.0, 2.0), (2.0, -2.0, 2.0)),
        # Off-origin knotted ear self-intersection with winding +1
        ((-2.0, -2.0, 2.0), (2.0, -2.0, 2.0), (3.0, 1.0, 2.0), (1.0, 1.0, 2.0), (3.0, -0.5, 2.0), (2.0, 2.0, 2.0), (-2.0, 2.0, 2.0)),
        # 180-deg collinear fold-back spike
        ((-2.0, -2.0, 2.0), (2.0, -2.0, 2.0), (2.0, 2.0, 2.0), (4.0, 2.0, 2.0), (2.0, 2.0, 2.0), (-2.0, 2.0, 2.0)),
        # Purely vertical segment in 2D projection
        ((2.0, 0.0, 1.0), (2.0, 0.0, 3.0), (0.0, 2.0, 2.0), (-2.0, 0.0, 2.0), (0.0, -2.0, 2.0)),
    ]
    for bad_curve in bad_curves:
        with pytest.raises(CustomAbutmentError):
            _default_spec(margin_curve_lps=bad_curve)

    # Valid controls: CW winding (-1), off-center ellipse still enclosing (0, 0), and flush z == 0.0 (+ SE(3)!)
    v_g, f_g = _make_flat_plane(z_level=3.0)
    th = _default_thresholds(max_subgingival_cement_depth_mm=4.0, max_emergence_flare_angle_deg=90.0)
    cw_curve = tuple(reversed(_make_scalloped_curve(radius_mm=2.4, z_fn=lambda _th: 2.2, n_pts=24)))
    qc_cw = evaluate_custom_abutment_qc(_default_spec(margin_curve_lps=cw_curve), v_g, f_g, thresholds=th)
    assert qc_cw.status == "PASS"

    flush_curve = _make_scalloped_curve(radius_mm=2.0, z_fn=lambda _th: 0.0, n_pts=24)
    spec_flush = _default_spec(platform_radius_mm=2.0, margin_curve_lps=flush_curve)
    qc_fl = evaluate_custom_abutment_qc(spec_flush, v_g, f_g, thresholds=th)
    assert qc_fl.status == "PASS" and qc_fl.max_emergence_flare_angle_deg == pytest.approx(0.0, abs=1e-12)
    rot, t_vec = _random_se3_1000mm(14400)
    qc_fl_r = evaluate_custom_abutment_qc(
        _apply_se3_spec(spec_flush, rot, t_vec), _apply_se3_pts(v_g, rot, t_vec), f_g, thresholds=th
    )
    assert qc_fl_r.status == "PASS" and qc_fl_r.max_emergence_flare_angle_deg == pytest.approx(0.0, abs=1e-12)

    # Mirror verifier in custom_abutment_step MUST also reject invalid curves even if .validate is monkeypatched!
    qc_ok = evaluate_custom_abutment_qc(_default_spec(), v_g, f_g, thresholds=th)
    orig_qc_v = CustomAbutmentQC.validate
    orig_sp_v = CustomAbutmentSpec.validate
    try:
        CustomAbutmentQC.validate = lambda self: None  # type: ignore[assignment]
        CustomAbutmentSpec.validate = lambda self: None  # type: ignore[assignment]
        for forged_curve in bad_curves[:3]:
            forged_spec = object.__new__(CustomAbutmentSpec)
            sp_d = dict(object.__getattribute__(qc_ok.abutment_spec, "__dict__"))
            sp_d["margin_curve_lps"] = forged_curve
            object.__getattribute__(forged_spec, "__dict__").update(sp_d)
            forged_qc = object.__new__(CustomAbutmentQC)
            qc_d = dict(object.__getattribute__(qc_ok, "__dict__"))
            qc_d["abutment_spec"] = forged_spec
            qc_d["used_explicit_margin_curve"] = True
            object.__getattribute__(forged_qc, "__dict__").update(qc_d)
            with pytest.raises(CustomAbutmentStepError):
                custom_abutment_diagnostics([forged_qc])
    finally:
        CustomAbutmentQC.validate = orig_qc_v  # type: ignore[assignment]
        CustomAbutmentSpec.validate = orig_sp_v  # type: ignore[assignment]


@pytest.mark.parametrize("is_upper", [False, True])
def test_17_audit_p2_2_interior_crest_anchor_avoids_distal_scan_border(is_upper: bool) -> None:
    """[P2-2] Synthetic open horseshoe arch verifies interior crest anchor achieves cov >= 0.9999 (never UNKNOWN)."""
    # Build an open horseshoe arch mesh (R_arch = 24 mm, width = 14 mm, arc = 220 deg) with open skirts & cusps!
    n_arc = 72
    n_rad = 18
    thetas = np.linspace(-math.radians(110.0), math.radians(110.0), n_arc)
    offsets = np.linspace(-7.0, 7.0, n_rad)
    z_sign = -1.0 if is_upper else 1.0
    verts: List[Tuple[float, float, float]] = []
    for th in thetas:
        ct, st = math.cos(float(th)), math.sin(float(th))
        for dr in offsets:
            r = 24.0 + float(dr)
            # Crown ridge dome along dr=0 + undulating molar cusps; distal scan edge slightly elevated!
            ridge_h = 4.0 * math.exp(-0.5 * (float(dr) / 3.2) ** 2) + 0.6 * math.cos(8.0 * float(th))
            distal_lip = 0.8 if abs(float(th)) > math.radians(102.0) else 0.0
            verts.append((r * st, r * ct, z_sign * (ridge_h + distal_lip)))
    faces: List[Tuple[int, int, int]] = []
    for i in range(n_arc - 1):
        for j in range(n_rad - 1):
            a = i * n_rad + j
            b = a + 1
            c = (i + 1) * n_rad + j + 1
            d = (i + 1) * n_rad + j
            faces.append((a, b, c))
            faces.append((a, c, d))

    v_arch = np.asarray(verts, dtype=np.float64)
    f_arch = np.asarray(faces, dtype=np.int64)
    roi_v, roi_f, plat_lps, axis_lps = _extract_clean_real_gingival_roi(v_arch, f_arch, is_upper=is_upper)
    assert len(roi_f) >= 50

    spec = CustomAbutmentSpec(
        site_id="ARCH-UPPER" if is_upper else "ARCH-LOWER",
        platform_center_lps=plat_lps,
        axis_apical_to_coronal_lps=axis_lps,
        platform_radius_mm=1.8,
        gingival_cuff_height_mm=2.0,
        chimney_height_mm=4.5,
        chimney_radius_mm=1.6,
        indexing_geometry="internal_hex",
        indexing_radial_clearance_mm=0.02,
    )
    th = _default_thresholds(max_subgingival_cement_depth_mm=3.0, max_soft_tissue_blanching_mm=2.0)
    qc = evaluate_custom_abutment_qc(spec, roi_v, roi_f, thresholds=th)
    assert qc.margin_coverage_fraction >= 1.0 - 1e-4
    assert qc.status in ("PASS", "FAIL")
    assert qc.max_subgingival_cement_depth_mm is not None and math.isfinite(qc.max_subgingival_cement_depth_mm)
    assert qc.max_soft_tissue_blanching_mm is not None and math.isfinite(qc.max_soft_tissue_blanching_mm)

    rot, t_vec = _random_se3_1000mm(14500 if not is_upper else 14501)
    qc_r = evaluate_custom_abutment_qc(
        _apply_se3_spec(spec, rot, t_vec), _apply_se3_pts(roi_v, rot, t_vec), roi_f, thresholds=th
    )
    assert qc_r.status == qc.status and qc_r.failure_reasons == qc.failure_reasons
    assert abs(qc_r.max_subgingival_cement_depth_mm - qc.max_subgingival_cement_depth_mm) < 1e-11
    assert abs(qc_r.max_soft_tissue_blanching_mm - qc.max_soft_tissue_blanching_mm) < 1e-11


def test_18_audit_p2_3_review_graph_subclass_and_json_dumps_binding() -> None:
    """[P2-3] Strict exact ReviewGraph type check (reject subclasses) & module-load-bound _JSON_DUMPS."""
    v_g, f_g = _make_flat_plane(z_level=3.0)
    th = _default_thresholds()
    qc_ok = evaluate_custom_abutment_qc(_default_spec(), v_g, f_g, thresholds=th)

    # 1. ReviewGraph subclass MUST be rejected!
    class _SubReviewGraph(ReviewGraph):
        pass

    with pytest.raises(CustomAbutmentStepError):
        custom_abutment_diagnostics([qc_ok], review_graph=_SubReviewGraph())

    # Exact ReviewGraph still accepted cleanly.
    rg = ReviewGraph()
    diag_ok = custom_abutment_diagnostics([qc_ok], review_graph=rg)
    assert diag_ok["overall_status"] == "PASS" and diag_ok["review_graph_attached"] is True

    # 2. Post-import monkeypatch on json.dumps MUST NOT be invoked by custom_abutment_diagnostics!
    orig_dumps = json.dumps
    called = []

    def _poisoned_dumps(*args: object, **kwargs: object) -> str:
        called.append(True)
        raise RuntimeError("monkeypatched json.dumps should never be called")

    json.dumps = _poisoned_dumps  # type: ignore[assignment]
    try:
        diag = custom_abutment_diagnostics([qc_ok], case_tag="json_bound_check")
        assert diag["overall_status"] == "PASS" and diag["phi_free"] is True
        assert called == []
    finally:
        json.dumps = orig_dumps  # type: ignore[assignment]


# =============================================================================
# 13. Mandatory AUDIT-V2137R Regressions (R3 P1-1, P1-2, P1-3, P1-4)
# =============================================================================


def _make_closed_variable_collar(
    r_bot_fn: Callable[[float], float],
    r_top_fn: Callable[[float], float],
    *,
    r_outer: float = 8.0,
    z_bot: float = -1.0,
    z_top: float = 3.5,
    n_seg: int = 64,
    center: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight closed gingival collar with arbitrary bottom/top inner sulcus profiles and center."""
    cx, cy = center
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    verts: List[Tuple[float, float, float]] = []
    for a in thetas:
        r = r_bot_fn(float(a))
        verts.append((cx + r * math.cos(float(a)), cy + r * math.sin(float(a)), z_bot))
    for a in thetas:
        r = r_top_fn(float(a))
        verts.append((cx + r * math.cos(float(a)), cy + r * math.sin(float(a)), z_top))
    for a in thetas:
        verts.append((r_outer * math.cos(float(a)), r_outer * math.sin(float(a)), z_top))
    for a in thetas:
        verts.append((r_outer * math.cos(float(a)), r_outer * math.sin(float(a)), z_bot))
    faces: List[Tuple[int, int, int]] = []
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        ib0, ib1 = k, kn
        it0, it1 = n_seg + k, n_seg + kn
        ot0, ot1 = 2 * n_seg + k, 2 * n_seg + kn
        ob0, ob1 = 3 * n_seg + k, 3 * n_seg + kn
        faces.extend(
            [
                (ib0, it1, ib1),
                (ib0, it0, it1),
                (it0, ot0, ot1),
                (it0, ot1, it1),
                (ob0, ob1, ot1),
                (ob0, ot1, ot0),
                (ib0, ib1, ob1),
                (ib0, ob1, ob0),
            ]
        )
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_19_audit_r3_p1_1_steep_open_and_closed_steps_no_coverage_holes_se3_30x() -> None:
    """[R3 P1-1] Remove _CORONAL_MIN_ABS_NZ on open surfaces: dv=8e-5 mm circular & polyline
    return cov=1.0 PASS with 0/30 status or coverage flips across SE(3) 1000 mm.
    """
    th = CustomAbutmentThresholds(5.0, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
    f_step = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2], [4, 6, 7], [4, 7, 5]], dtype=np.int64)

    # 1. Exact AUDIT_V2137R [P1-1] dv = 8e-5 mm circular & polyline repros
    dv = 8.0e-5
    v_step = np.array(
        [
            [-6.0, -6.0, 3.5], [2.0 - dv, -6.0, 3.5], [2.0 - dv, 6.0, 3.5], [-6.0, 6.0, 3.5],
            [2.0, -6.0, -5.0], [2.0, 6.0, -5.0], [6.0, -6.0, -5.0], [6.0, 6.0, -5.0],
        ],
        dtype=np.float64,
    )
    spec_circ = _default_spec(site_id="R3-P1-1-C", platform_radius_mm=2.0, gingival_cuff_height_mm=2.0)
    qc_circ = evaluate_custom_abutment_qc(spec_circ, v_step, f_step, thresholds=th, is_esthetic_zone=False)
    assert qc_circ.status == "PASS" and qc_circ.failure_reasons == ()
    assert qc_circ.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc_circ.max_subgingival_cement_depth_mm == pytest.approx(1.50, abs=1e-12)

    poly = ((-2.0, -2.0, 2.8), (2.0 - 4.0e-5, -2.0, 2.8), (2.0 - 4.0e-5, 2.0, 2.8), (-2.0, 2.0, 2.8))
    spec_poly = _default_spec(
        site_id="R3-P1-1-P", platform_radius_mm=2.0, gingival_cuff_height_mm=2.8, margin_curve_lps=poly
    )
    qc_poly = evaluate_custom_abutment_qc(spec_poly, v_step, f_step, thresholds=th, is_esthetic_zone=False)
    assert qc_poly.status == "PASS" and qc_poly.failure_reasons == ()
    assert qc_poly.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc_poly.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-12)

    # 2. 30x SE(3) 1000 mm invariance at dv = 8e-5, dv_crit = 8.5e-5*(1+2e-11), and exact vertical dv = 0.0
    for dv_case in (8.0e-5, 8.5e-5 * (1.0 + 2.0e-11), 0.0):
        v_c = np.array(
            [
                [-6.0, -6.0, 3.5], [2.0 - dv_case, -6.0, 3.5], [2.0 - dv_case, 6.0, 3.5], [-6.0, 6.0, 3.5],
                [2.0, -6.0, -5.0], [2.0, 6.0, -5.0], [6.0, -6.0, -5.0], [6.0, 6.0, -5.0],
            ],
            dtype=np.float64,
        )
        ref = evaluate_custom_abutment_qc(spec_circ, v_c, f_step, thresholds=th, is_esthetic_zone=False)
        assert ref.status == "PASS" and ref.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
        for seed in range(30):
            rot, t_vec = _random_se3_1000mm(15100 + seed)
            qc_r = evaluate_custom_abutment_qc(
                _apply_se3_spec(spec_circ, rot, t_vec),
                _apply_se3_pts(v_c, rot, t_vec),
                f_step,
                thresholds=th,
                is_esthetic_zone=False,
            )
            assert qc_r.status == "PASS" and qc_r.failure_reasons == ()
            assert abs(qc_r.margin_coverage_fraction - 1.0) < 1e-12
            assert abs(qc_r.max_subgingival_cement_depth_mm - ref.max_subgingival_cement_depth_mm) < 1e-11

    # 3. Watertight closed steep step (dv = 8e-5) also retains full 1.0 coverage without holes
    v_cs = np.array(
        [
            [-6.0, -6.0, 3.5], [2.0 - dv, -6.0, 3.5], [2.0 - dv, 6.0, 3.5], [-6.0, 6.0, 3.5],
            [2.0, -6.0, -5.0], [2.0, 6.0, -5.0], [6.0, -6.0, -5.0], [6.0, 6.0, -5.0],
            [-6.0, -6.0, -10.0], [2.0, -6.0, -10.0], [6.0, -6.0, -10.0],
            [-6.0, 6.0, -10.0], [2.0, 6.0, -10.0], [6.0, 6.0, -10.0],
        ],
        dtype=np.float64,
    )
    f_cs = np.array(
        [
            [0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2], [4, 6, 7], [4, 7, 5],
            [8, 12, 9], [8, 11, 12], [9, 13, 10], [9, 12, 13],
            [8, 9, 4], [8, 4, 1], [8, 1, 0], [9, 10, 6], [9, 6, 4],
            [10, 13, 7], [10, 7, 6],
            [11, 3, 2], [11, 2, 5], [11, 5, 12], [12, 5, 7], [12, 7, 13],
            [11, 8, 0], [11, 0, 3],
        ],
        dtype=np.int64,
    )
    qc_cs = evaluate_custom_abutment_qc(spec_circ, v_cs, f_cs, thresholds=th, is_esthetic_zone=False)
    assert qc_cs.status == "PASS" and qc_cs.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc_cs.max_subgingival_cement_depth_mm == pytest.approx(1.50, abs=1e-12)


def test_20_audit_r3_p1_2_closed_lumen_topology_constricted_tilted_and_off_axis() -> None:
    """[R3 P1-2] Closed-component 3D ray/lumen topology keeps uncut closed slabs at 0.0 PASS
    while reporting exact continuous blanching FAIL on constricted collars, tilted implants,
    off-axis overhangs, blind-bottomed sockets, and narrow tilted tunnels.
    """
    th = CustomAbutmentThresholds(5.0, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
    sp_circ = _default_spec(site_id="R3-P1-2-C", platform_radius_mm=2.0, gingival_cuff_height_mm=2.5)

    # 1. Exact AUDIT_V2137R [P1-2] #1: constricted closed annular collar r_bot=1.51 -> r_top=1.49
    v_con, f_con = _make_closed_variable_collar(lambda _a: 1.51, lambda _a: 1.49, n_seg=64)
    qc_con = evaluate_custom_abutment_qc(sp_circ, v_con, f_con, thresholds=th, is_esthetic_zone=False)
    r_at_25 = 1.51 + (3.5 / 4.5) * (1.49 - 1.51)
    exp_con = 2.0 - r_at_25 * math.cos(math.pi / 64.0)
    assert qc_con.status == "FAIL" and qc_con.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_con.max_soft_tissue_blanching_mm == pytest.approx(exp_con, abs=1e-12)
    for seed in range(8):
        rot, t_vec = _random_se3_1000mm(15200 + seed)
        qc_r = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp_circ, rot, t_vec),
            _apply_se3_pts(v_con, rot, t_vec),
            f_con,
            thresholds=th,
            is_esthetic_zone=False,
        )
        assert qc_r.status == "FAIL" and qc_r.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
        assert abs(qc_r.max_soft_tissue_blanching_mm - exp_con) < 1e-11

    # 2. Strongly constricted closed collar r_bot=2.20 -> r_top=1.20
    v_scon, f_scon = _make_closed_variable_collar(lambda _a: 2.20, lambda _a: 1.20, z_bot=0.0, z_top=3.5, n_seg=64)
    qc_scon = evaluate_custom_abutment_qc(sp_circ, v_scon, f_scon, thresholds=th, is_esthetic_zone=False)
    exp_scon = 2.0 - (2.20 + (2.5 / 3.5) * (1.20 - 2.20)) * math.cos(math.pi / 64.0)
    assert qc_scon.status == "FAIL" and qc_scon.max_soft_tissue_blanching_mm == pytest.approx(exp_scon, abs=1e-12)

    # 3. Exact AUDIT_V2137R [P1-2] #2: asymmetric vertical closed collar (buccal 1.50, lingual 2.20)
    #    tilted -0.01 deg, 0.00 deg, +0.01 deg, +1.00 deg -> continuous across 0.00 deg (no -0.70 mm jump!)
    v_asym, f_asym = _make_closed_variable_collar(
        lambda a: 1.85 - 0.35 * math.cos(a),
        lambda a: 1.85 - 0.35 * math.cos(a),
        n_seg=64,
    )
    th_80 = CustomAbutmentThresholds(5.0, 10.0, 4.0, 80.0, 0.01, 0.04, 0.80)
    thetas_m = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    bl_by_tilt = {}
    for tilt_deg in (-0.01, 0.0, 0.01, 1.0):
        ang = math.radians(tilt_deg)
        w = np.array([math.sin(ang), 0.0, math.cos(ang)])
        u = np.array([math.cos(ang), 0.0, -math.sin(ang)])
        v_ax = np.array([0.0, 1.0, 0.0])
        curve = tuple(
            tuple(float(x) for x in (2.8 * math.cos(float(t)) * u + 2.8 * math.sin(float(t)) * v_ax + 2.5 * w))
            for t in thetas_m
        )
        sp_t = _default_spec(
            site_id="R3-P1-2-TILT",
            axis_apical_to_coronal_lps=tuple(float(x) for x in w),
            platform_radius_mm=2.0,
            gingival_cuff_height_mm=2.5,
            margin_curve_lps=curve,
        )
        qc_t = evaluate_custom_abutment_qc(sp_t, v_asym, f_asym, thresholds=th_80, is_esthetic_zone=False)
        assert qc_t.status == "FAIL" and qc_t.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
        bl_by_tilt[tilt_deg] = qc_t.max_soft_tissue_blanching_mm
    assert bl_by_tilt[0.0] == pytest.approx(1.30, abs=1e-12)
    assert abs(bl_by_tilt[0.01] - bl_by_tilt[0.0]) < 1e-3
    assert abs(bl_by_tilt[-0.01] - bl_by_tilt[0.0]) < 1e-3

    # 4. Off-axis overhanging closed walls (nx_u*u + ny_u*v > 0 AND nz_u < 0):
    #    (a) Eccentric constricted closed collar centered at (-1.2, 0), r = 0.71 -> 0.69
    v_ecc, f_ecc = _make_closed_variable_collar(
        lambda _a: 0.71, lambda _a: 0.69, n_seg=64, center=(-1.2, 0.0)
    )
    qc_ecc = evaluate_custom_abutment_qc(sp_circ, v_ecc, f_ecc, thresholds=th, is_esthetic_zone=False)
    r_ecc_0 = 0.71 + (1.0 / 4.5) * (0.69 - 0.71)
    exp_ecc = 2.0 - abs(-1.2 + r_ecc_0)
    assert qc_ecc.status == "FAIL" and qc_ecc.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_ecc.max_soft_tissue_blanching_mm == pytest.approx(exp_ecc, abs=1e-12)
    rot_e, t_e = _random_se3_1000mm(15230)
    qc_ecc_r = evaluate_custom_abutment_qc(
        _apply_se3_spec(sp_circ, rot_e, t_e),
        _apply_se3_pts(v_ecc, rot_e, t_e),
        f_ecc,
        thresholds=th,
        is_esthetic_zone=False,
    )
    assert qc_ecc_r.status == "FAIL" and abs(qc_ecc_r.max_soft_tissue_blanching_mm - exp_ecc) < 1e-11

    #    (b) Detached tilted closed papilla lobe overhanging past (0, 0) to x=-0.48..-0.52 under open top sheet
    v_open, f_open = _make_flat_plane(z_level=3.5, half_size=8.0)
    v_lobe = np.array(
        [
            [-0.48, -1.0, 0.5], [3.0, -1.0, 0.5], [3.0, 1.0, 0.5], [-0.48, 1.0, 0.5],
            [-0.52, -1.0, 2.2], [3.0, -1.0, 2.2], [3.0, 1.0, 2.2], [-0.52, 1.0, 2.2],
        ],
        dtype=np.float64,
    )
    f_lobe = (
        np.array(
            [
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
            ],
            dtype=np.int64,
        )
        + 4
    )
    qc_lobe = evaluate_custom_abutment_qc(
        sp_circ, np.vstack([v_open, v_lobe]), np.vstack([f_open, f_lobe]), thresholds=th, is_esthetic_zone=False
    )
    assert qc_lobe.status == "FAIL" and qc_lobe.max_soft_tissue_blanching_mm == pytest.approx(1.52, abs=1e-12)

    # 5. Blind-bottomed constricted closed sulcus socket + 35-deg tilted narrow closed collar
    n_seg = 64
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    vb: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0), (0.0, 0.0, -2.0)]
    for r_ring, z_ring in ((1.51, 0.0), (1.49, 3.5), (8.0, 3.5)):
        for a in thetas:
            vb.append((r_ring * math.cos(float(a)), r_ring * math.sin(float(a)), z_ring))
    for a in thetas:
        x_b = 8.0 * math.cos(float(a))
        y_b = 8.0 * math.sin(float(a))
        vb.append((x_b, y_b, -2.0 + 0.2 * x_b))
    fb: List[Tuple[int, int, int]] = []
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        ib0, ib1 = 2 + k, 2 + kn
        it0, it1 = 2 + n_seg + k, 2 + n_seg + kn
        ot0, ot1 = 2 + 2 * n_seg + k, 2 + 2 * n_seg + kn
        ob0, ob1 = 2 + 3 * n_seg + k, 2 + 3 * n_seg + kn
        fb.append((0, ib0, ib1))
        fb.extend([(ib0, it1, ib1), (ib0, it0, it1)])
        fb.extend([(it0, ot0, ot1), (it0, ot1, it1)])
        fb.extend([(ob0, ob1, ot1), (ob0, ot1, ot0)])
        fb.append((1, ob1, ob0))
    qc_sock = evaluate_custom_abutment_qc(
        sp_circ, np.asarray(vb, dtype=np.float64), np.asarray(fb, dtype=np.int64), thresholds=th, is_esthetic_zone=False
    )
    exp_sock = 2.0 - (1.51 + (2.5 / 3.5) * (1.49 - 1.51)) * math.cos(math.pi / n_seg)
    assert qc_sock.status == "FAIL" and qc_sock.max_soft_tissue_blanching_mm == pytest.approx(exp_sock, abs=1e-12)

    v_nar, f_nar = _make_closed_variable_collar(lambda _a: 0.8, lambda _a: 0.8, r_outer=12.0, z_bot=-1.0, z_top=4.5, n_seg=48)
    ang35 = math.radians(35.0)
    sp_nar35 = _default_spec(
        site_id="R3-P1-2-NAR35",
        axis_apical_to_coronal_lps=(math.sin(ang35), 0.0, math.cos(ang35)),
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.5,
    )
    qc_nar35 = evaluate_custom_abutment_qc(sp_nar35, v_nar, f_nar, thresholds=th, is_esthetic_zone=False)
    assert qc_nar35.status == "FAIL" and qc_nar35.max_soft_tissue_blanching_mm == pytest.approx(2.0, abs=1e-12)

    # 6. Negative controls: tight uncut sloped square box & concave bone-dome uncut closed slab -> 0.0 PASS!
    s_b = 2.01
    v_tbox = np.array(
        [
            [-s_b, -s_b, 1.2 + 0.5 * (-s_b)], [s_b, -s_b, 1.2 + 0.5 * s_b],
            [s_b, s_b, 1.2 + 0.5 * s_b], [-s_b, s_b, 1.2 + 0.5 * (-s_b)],
            [-s_b, -s_b, 3.5], [s_b, -s_b, 3.5], [s_b, s_b, 3.5], [-s_b, s_b, 3.5],
        ],
        dtype=np.float64,
    )
    f_tbox = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    sq_m = ((-2.0, -2.0, 2.8), (2.0, -2.0, 2.8), (2.0, 2.0, 2.8), (-2.0, 2.0, 2.8))
    qc_tbox = evaluate_custom_abutment_qc(
        _default_spec(site_id="R3-P1-2-TBOX", platform_radius_mm=2.0, margin_curve_lps=sq_m),
        v_tbox,
        f_tbox,
        thresholds=th,
        is_esthetic_zone=False,
    )
    assert qc_tbox.status == "PASS" and qc_tbox.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)

    n_rad, n_ang = 12, 32
    rs_d = np.linspace(0.5, 6.0, n_rad)
    angs_d = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    dv_verts: List[Tuple[float, float, float]] = [(0.0, 0.0, 2.5), (0.0, 0.0, 3.5)]
    for r_val in rs_d:
        zb = max(0.0, 2.5 - 0.4 * float(r_val) * float(r_val))
        for a in angs_d:
            dv_verts.append((float(r_val) * math.cos(float(a)), float(r_val) * math.sin(float(a)), zb))
    top_start = len(dv_verts)
    for a in angs_d:
        dv_verts.append((6.0 * math.cos(float(a)), 6.0 * math.sin(float(a)), 3.5))
    dv_faces: List[Tuple[int, int, int]] = []
    for k in range(n_ang):
        kn = (k + 1) % n_ang
        dv_faces.append((0, 2 + kn, 2 + k))
    for ri in range(n_rad - 1):
        b0 = 2 + ri * n_ang
        b1 = 2 + (ri + 1) * n_ang
        for k in range(n_ang):
            kn = (k + 1) % n_ang
            dv_faces.extend([(b0 + k, b0 + kn, b1 + kn), (b0 + k, b1 + kn, b1 + k)])
    bo = 2 + (n_rad - 1) * n_ang
    for k in range(n_ang):
        kn = (k + 1) % n_ang
        dv_faces.extend([(bo + k, bo + kn, top_start + kn), (bo + k, top_start + kn, top_start + k)])
        dv_faces.append((1, top_start + k, top_start + kn))
    qc_dome = evaluate_custom_abutment_qc(
        sp_circ,
        np.asarray(dv_verts, dtype=np.float64),
        np.asarray(dv_faces, dtype=np.int64),
        thresholds=th,
        is_esthetic_zone=False,
    )
    assert qc_dome.status == "PASS" and qc_dome.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)


def test_21_audit_r3_p1_3_explicit_margin_edge_and_curved_roof_blanching() -> None:
    """[R3 P1-3] Maximize B(u, v) directly along every sub-roof clipped boundary sub-segment
    and exact in-triangle roof curve z_T(lam) == z_m(lam) (< 1e-13), catching 5-pt (0.224615 mm),
    6-pt (0.189909 mm), and strict-interior curved scalloped roof peaks with SE(3) < 1e-11.
    """
    v_top, f_top = _make_flat_plane(z_level=6.0, half_size=15.0)

    # 1. Exact AUDIT_V2137R [P1-3] 5-pt repro (0.224615 mm FAIL)
    alpha5 = 2.0 * math.pi / 5.0
    c5 = tuple((4.87 * math.cos(k * alpha5), 4.87 * math.sin(k * alpha5), 3.5) for k in range(5))
    tri5 = np.array(
        [
            [1.502, 0.002, 0.0],
            [4.87 * math.cos(alpha5) * 1.001, 4.87 * math.sin(alpha5) * 1.001, 3.5],
            [4.87 * 1.15, 0.002, 1.75],
        ],
        dtype=np.float64,
    )
    sp5 = _default_spec(
        site_id="R3-P1-3-5PT",
        platform_radius_mm=1.5,
        gingival_cuff_height_mm=3.5,
        chimney_radius_mm=1.4,
        margin_curve_lps=c5,
    )
    th5 = CustomAbutmentThresholds(5.0, 10.0, 4.0, 45.0, 0.01, 0.04, 0.20)
    v5_all = np.vstack([v_top, tri5])
    f5_all = np.vstack([f_top, np.array([[4, 5, 6]], dtype=np.int64)])
    qc5 = evaluate_custom_abutment_qc(sp5, v5_all, f5_all, thresholds=th5, is_esthetic_zone=False)
    assert qc5.status == "FAIL" and qc5.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc5.max_soft_tissue_blanching_mm == pytest.approx(0.224614951080, abs=1e-10)

    # 2. Exact AUDIT_V2137R [P1-3] 6-pt repro (0.189909 mm FAIL)
    alpha6 = 2.0 * math.pi / 6.0
    c6 = tuple((4.02 * math.cos(k * alpha6), 4.02 * math.sin(k * alpha6), 2.5) for k in range(6))
    tri6 = np.array(
        [
            [2.002, 0.002, 0.0],
            [4.02 * math.cos(alpha6) * 1.001, 4.02 * math.sin(alpha6) * 1.001, 2.5],
            [4.02 * 1.15, 0.002, 1.25],
        ],
        dtype=np.float64,
    )
    sp6 = _default_spec(
        site_id="R3-P1-3-6PT",
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.5,
        chimney_radius_mm=1.4,
        margin_curve_lps=c6,
    )
    th6 = CustomAbutmentThresholds(5.0, 10.0, 4.0, 45.0, 0.01, 0.04, 0.15)
    v6_all = np.vstack([v_top, tri6])
    f6_all = np.vstack([f_top, np.array([[4, 5, 6]], dtype=np.int64)])
    qc6 = evaluate_custom_abutment_qc(sp6, v6_all, f6_all, thresholds=th6, is_esthetic_zone=False)
    assert qc6.status == "FAIL" and qc6.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc6.max_soft_tissue_blanching_mm == pytest.approx(0.189908577238, abs=1e-10)

    # 3. Strict-interior curved scalloped roof peak on z_T(lam) == z_m(lam) (all barycentric coords > 0.15!)
    nx_r, ny_r, nz_r, d_r = 0.04, 1.0, 0.08, 0.36
    c_sc = ((6.0, 0.0, 1.5), (0.0, 2.5, 3.8), (-4.0, 0.0, 2.5), (0.0, -4.0, 2.5))
    tri_roof = np.array(
        [
            [4.0, (d_r - nx_r * 4.0 - nz_r * 0.2) / ny_r, 0.2],
            [0.05, (d_r - nx_r * 0.05 - nz_r * 0.2) / ny_r, 0.2],
            [1.1, (d_r - nx_r * 1.1 - nz_r * 4.5) / ny_r, 4.5],
        ],
        dtype=np.float64,
    )
    sp_roof = _default_spec(
        site_id="R3-P1-3-ROOF",
        platform_radius_mm=1.5,
        gingival_cuff_height_mm=2.5,
        chimney_radius_mm=1.4,
        margin_curve_lps=c_sc,
    )
    th_roof = CustomAbutmentThresholds(10.0, 10.0, 4.0, 85.0, 0.01, 0.04, 3.30)
    vr_all = np.vstack([v_top, tri_roof])
    fr_all = np.vstack([f_top, np.array([[4, 5, 6]], dtype=np.int64)])
    qc_roof = evaluate_custom_abutment_qc(sp_roof, vr_all, fr_all, thresholds=th_roof, is_esthetic_zone=False)
    assert qc_roof.status == "FAIL" and qc_roof.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_roof.max_soft_tissue_blanching_mm == pytest.approx(3.448610240857, abs=1e-10)

    # 4. SE(3) 1000 mm invariance (< 1e-11) on all three P1-3 cases
    for sp, v_m, f_m, th_m, ref in (
        (sp5, v5_all, f5_all, th5, qc5),
        (sp6, v6_all, f6_all, th6, qc6),
        (sp_roof, vr_all, fr_all, th_roof, qc_roof),
    ):
        for seed in range(6):
            rot, t_vec = _random_se3_1000mm(15300 + seed)
            qc_r = evaluate_custom_abutment_qc(
                _apply_se3_spec(sp, rot, t_vec),
                _apply_se3_pts(v_m, rot, t_vec),
                f_m,
                thresholds=th_m,
                is_esthetic_zone=False,
            )
            assert qc_r.status == ref.status and qc_r.failure_reasons == ref.failure_reasons
            assert abs(qc_r.max_soft_tissue_blanching_mm - ref.max_soft_tissue_blanching_mm) < 1e-11


def test_22_audit_r3_p1_4_circular_cuff_exterior_grazing_and_inscribed_invariance() -> None:
    """[R3 P1-4] Exact 3-edge signed inward distance circle containment eliminates 360-deg
    hallucination on exterior triangles at x = R + 5e-12..0.0 with 0/30 SE(3) 1000 mm flips.
    """
    spec = _default_spec(site_id="R3-P1-4", platform_radius_mm=2.0, gingival_cuff_height_mm=2.8)
    th = CustomAbutmentThresholds(1.50, 10.0, 4.0, 45.0, 0.01, 0.04, 0.50)

    # 1. Completely disjoint exterior triangles at x = 2.0 + dx (dx = 5e-12..0.0) -> cov=0.0, UNKNOWN!
    f_one = np.array([[0, 1, 2]], dtype=np.int64)
    for dx in (5.0e-12, 1.0e-12, 1.0e-13, 0.0):
        v_dis = np.array([[2.0 + dx, -4.0, 3.5], [4.0, 0.0, 3.5], [2.0 + dx, 4.0, 3.5]], dtype=np.float64)
        qc_dis = evaluate_custom_abutment_qc(spec, v_dis, f_one, thresholds=th)
        assert qc_dis.status == "UNKNOWN" and qc_dis.passed is False
        assert qc_dis.failure_reasons == ("NO_GINGIVAL_SURFACE_OVERLAP",)
        assert qc_dis.margin_coverage_fraction == pytest.approx(0.0, abs=1e-12)

    # 2. Combined flat z=3.5 sheet + sloped exterior crown triangle at x=2.0+5e-12 -> 0.70 PASS + 0/30 SE(3) flips!
    v_sheet, f_sheet = _make_flat_plane(z_level=3.5, half_size=6.0)
    v_ext = np.array([[2.0 + 5.0e-12, -4.0, 4.0], [4.0, 0.0, 6.0], [2.0 + 5.0e-12, 4.0, 8.0]], dtype=np.float64)
    v_comb = np.vstack([v_sheet, v_ext])
    f_comb = np.vstack([f_sheet, np.array([[4, 5, 6]], dtype=np.int64)])
    qc_comb = evaluate_custom_abutment_qc(spec, v_comb, f_comb, thresholds=th)
    assert qc_comb.status == "PASS" and qc_comb.failure_reasons == ()
    assert qc_comb.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc_comb.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-12)

    v_dis5 = np.array([[2.0 + 5.0e-12, -4.0, 3.5], [4.0, 0.0, 3.5], [2.0 + 5.0e-12, 4.0, 3.5]], dtype=np.float64)
    for seed in range(30):
        rot, t_vec = _random_se3_1000mm(15400 + seed)
        sp_r = _apply_se3_spec(spec, rot, t_vec)
        qc_c_r = evaluate_custom_abutment_qc(sp_r, _apply_se3_pts(v_comb, rot, t_vec), f_comb, thresholds=th)
        assert qc_c_r.status == "PASS" and qc_c_r.failure_reasons == ()
        assert abs(qc_c_r.max_subgingival_cement_depth_mm - 0.70) < 1e-11
        qc_d_r = evaluate_custom_abutment_qc(sp_r, _apply_se3_pts(v_dis5, rot, t_vec), f_one, thresholds=th)
        assert qc_d_r.status == "UNKNOWN" and qc_d_r.margin_coverage_fraction == pytest.approx(0.0, abs=1e-12)

    # 3. Positive controls: strictly enclosing triangle, 1-edge interior tangent, & 3-edge equilateral incircle
    v_encl = np.array([[-6.0, -6.0, 3.5], [10.0, -2.0, 3.5], [-2.0, 10.0, 3.5]], dtype=np.float64)
    v_1tan = np.array([[-2.0, -6.0, 3.5], [8.0, 0.0, 3.5], [-2.0, 6.0, 3.5]], dtype=np.float64)
    v_eq = np.array(
        [
            [4.0 * math.cos(0.0), 4.0 * math.sin(0.0), 3.5],
            [4.0 * math.cos(2.0 * math.pi / 3.0), 4.0 * math.sin(2.0 * math.pi / 3.0), 3.5],
            [4.0 * math.cos(4.0 * math.pi / 3.0), 4.0 * math.sin(4.0 * math.pi / 3.0), 3.5],
        ],
        dtype=np.float64,
    )
    for v_ok in (v_encl, v_1tan, v_eq):
        qc_ok = evaluate_custom_abutment_qc(spec, v_ok, f_one, thresholds=th)
        assert qc_ok.status == "PASS" and qc_ok.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
        assert qc_ok.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-12)
        rot_k, t_k = _random_se3_1000mm(15450)
        qc_ok_r = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec, rot_k, t_k), _apply_se3_pts(v_ok, rot_k, t_k), f_one, thresholds=th
        )
        assert qc_ok_r.status == "PASS" and qc_ok_r.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
        assert abs(qc_ok_r.max_subgingival_cement_depth_mm - 0.70) < 1e-11


# =============================================================================
# 14. Mandatory AUDIT-V2137R2 Regressions (P1-1, P1-2, P1-3, P2-1)
# =============================================================================


def _audit_r2_pose_matrix(pose: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    c, s, x = pose
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    t_vec = np.array([x, 0.0, 0.0], dtype=np.float64)
    return rot, t_vec


def test_23_audit_r2_p1_1_eccentric_closed_sulcus_triangulation_invariance() -> None:
    """[AUDIT_V2137R2 P1-1] Closed-component oral-lumen topology is invariant to diagonal swaps
    on planar walls (`collar` vs `redrawn` vs `redrawn-X`), tiny eccentric openings, bulging sulci,
    and explicit margin curves.
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)

    v_list: List[Tuple[float, float, float]] = []
    f_collar_list: List[Tuple[int, int, int]] = []
    for a, b, c, d, z in (
        (-1.95, 2.3, -1.95, 1.95, -1.0),
        (-1.95, 1.49, -1.95, 1.95, 2.7),
        (-0.65, 0.65, 0.1, 1.8, 3.0),
        (-5.0, 5.0, -5.0, 5.0, 3.0),
        (-5.0, 5.0, -5.0, 5.0, -1.0),
    ):
        v_list.extend([(a, c, z), (b, c, z), (b, d, z), (a, d, z)])
    for i in range(20):
        j = i // 4 * 4 + (i + 1) % 4
        u, w = (i + 4) % 20, (j + 4) % 20
        f_collar_list.extend([(i, w, j), (i, u, w)])
    f_redrawn_list = list(f_collar_list)
    f_redrawn_list[2:4] = [(1, 5, 2), (5, 6, 2)]

    v_arr = np.asarray(v_list, dtype=np.float64)
    f_collar = np.asarray(f_collar_list, dtype=np.int64)
    f_redrawn = np.asarray(f_redrawn_list, dtype=np.int64)

    spec = _default_spec(site_id="R2-P1-1", platform_radius_mm=2.0, gingival_cuff_height_mm=2.5)
    th = CustomAbutmentThresholds(1.5, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
    expected_blanch = 2.0 - (2.3 - 0.81 * 3.5 / 3.7)

    # Exact AUDIT_V2137R2 probes: collar, redrawn, redrawn-X, redrawn-Y
    for faces_case, pose in (
        (f_collar, pose_i),
        (f_redrawn, pose_i),
        (f_redrawn, pose_x),
        (f_redrawn, pose_y),
    ):
        rot, t_vec = _audit_r2_pose_matrix(pose)
        qc = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec, rot, t_vec),
            _apply_se3_pts(v_arr, rot, t_vec),
            faces_case,
            thresholds=th,
            is_esthetic_zone=True,
        )
        assert qc.status == "FAIL" and qc.passed is False
        assert qc.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
        assert qc.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
        assert qc.max_subgingival_cement_depth_mm == pytest.approx(0.50, abs=1e-12)
        assert qc.max_soft_tissue_blanching_mm == pytest.approx(expected_blanch, abs=1e-11)
        assert custom_abutment_diagnostics([qc])["overall_status"] == "FAIL"

    # 12x random SE(3) 1000 mm invariance on redrawn
    for seed in range(12):
        rot, t_vec = _random_se3_1000mm(16100 + seed)
        qc_r = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec, rot, t_vec),
            _apply_se3_pts(v_arr, rot, t_vec),
            f_redrawn,
            thresholds=th,
            is_esthetic_zone=True,
        )
        assert qc_r.status == "FAIL" and qc_r.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
        assert abs(qc_r.max_soft_tissue_blanching_mm - expected_blanch) < 1e-11

    # Explicit square margin on collar vs redrawn must also match identically
    sq_m = ((-2.0, -2.0, 2.5), (2.0, -2.0, 2.5), (2.0, 2.0, 2.5), (-2.0, 2.0, 2.5))
    sp_sq = _default_spec(site_id="R2-P1-1-SQ", platform_radius_mm=2.0, gingival_cuff_height_mm=2.5, margin_curve_lps=sq_m)
    qc_sq_c = evaluate_custom_abutment_qc(sp_sq, v_arr, f_collar, thresholds=th, is_esthetic_zone=True)
    qc_sq_r = evaluate_custom_abutment_qc(sp_sq, v_arr, f_redrawn, thresholds=th, is_esthetic_zone=True)
    assert qc_sq_c.status == "FAIL" and qc_sq_r.status == "FAIL"
    assert abs(qc_sq_c.max_soft_tissue_blanching_mm - qc_sq_r.max_soft_tissue_blanching_mm) < 1e-11

    # Tiny 0.02 x 0.02 mm eccentric opening near rim (0, 1.85) with swapped diagonal -> exact FAIL
    v_tiny: List[Tuple[float, float, float]] = []
    for a, b, c, d, z in (
        (-1.95, 2.3, -1.95, 1.95, -1.0),
        (-1.95, 1.49, -1.95, 1.95, 2.7),
        (-0.01, 0.01, 1.84, 1.86, 3.0),
        (-5.0, 5.0, -5.0, 5.0, 3.0),
        (-5.0, 5.0, -5.0, 5.0, -1.0),
    ):
        v_tiny.extend([(a, c, z), (b, c, z), (b, d, z), (a, d, z)])
    qc_tiny = evaluate_custom_abutment_qc(
        spec, np.asarray(v_tiny, dtype=np.float64), f_redrawn, thresholds=th, is_esthetic_zone=True
    )
    assert qc_tiny.status == "FAIL" and qc_tiny.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_tiny.max_soft_tissue_blanching_mm == pytest.approx(expected_blanch, abs=1e-11)

    # Bulging closed sulcus (top r=1.0 -> flares outside R_p to r=2.5 -> narrows back to r=1.2)
    n_seg = 48
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    rings = [(1.2, -1.0), (1.2, 1.2), (2.5, 2.2), (2.5, 2.7), (1.0, 3.5), (6.0, 3.5), (6.0, -1.0)]
    vb = [(r * math.cos(float(a)), r * math.sin(float(a)), z) for r, z in rings for a in thetas]
    fb: List[Tuple[int, int, int]] = []
    nr = len(rings)
    for ri in range(nr):
        rn = (ri + 1) % nr
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            a0, a1 = ri * n_seg + k, ri * n_seg + kn
            b0, b1 = rn * n_seg + k, rn * n_seg + kn
            fb.extend([(a0, b1, a1), (a0, b0, b1)])
    qc_bulge = evaluate_custom_abutment_qc(
        spec,
        np.asarray(vb, dtype=np.float64),
        np.asarray(fb, dtype=np.int64),
        thresholds=th,
        is_esthetic_zone=False,
    )
    exp_bulge = 2.0 - 1.2 * math.cos(math.pi / n_seg)
    assert qc_bulge.status == "FAIL" and qc_bulge.failure_reasons == ("SOFT_TISSUE_OVERCOMPRESSION",)
    assert qc_bulge.max_soft_tissue_blanching_mm == pytest.approx(exp_bulge, abs=1e-11)


def test_24_audit_r2_p1_2_uncut_stepped_cast_vertical_and_undercut_risers() -> None:
    """[AUDIT_V2137R2 P1-2] Uniform closed-lumen topology rejects stepped underside risers
    (vertical `nz_u == 0` AND undercut `nz_u > 0`) under an intact coronal roof across all poses
    (`base`, `base-X`, `base-Y`, and 16x SE(3) 1000 mm).
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)

    def _make_stepped_base(x_top_riser: float) -> Tuple[np.ndarray, np.ndarray]:
        v_b = [
            (x, y, z)
            for y in (-5.0, 5.0)
            for x, z in [(-5.0, 0.4), (1.5, 0.4), (x_top_riser, 1.6), (5.0, 1.6), (5.0, 3.5), (-5.0, 3.5)]
        ]
        f_b: List[Tuple[int, int, int]] = [(0, 1, 2), (0, 2, 5), (2, 3, 4), (2, 4, 5)]
        f_b += [(a + 6, c + 6, b + 6) for a, b, c in f_b]
        for i in range(6):
            j = (i + 1) % 6
            f_b.extend([(i, i + 6, j + 6), (i, j + 6, j)])
        return np.asarray(v_b, dtype=np.float64), np.asarray(f_b, dtype=np.int64)

    v_base, f_base = _make_stepped_base(1.5)
    v_undercut, f_undercut = _make_stepped_base(1.4)  # riser slopes inward -> nz_u > 0, still sealed under roof!
    spec = _default_spec(site_id="R2-P1-2", platform_radius_mm=2.0, gingival_cuff_height_mm=2.5)
    th = CustomAbutmentThresholds(1.5, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)

    # Exact AUDIT_V2137R2 probes: base, base-X, base-Y (plus undercut riser)
    for v_mesh, f_mesh in ((v_base, f_base), (v_undercut, f_undercut)):
        for pose in (pose_i, pose_x, pose_y):
            rot, t_vec = _audit_r2_pose_matrix(pose)
            qc = evaluate_custom_abutment_qc(
                _apply_se3_spec(spec, rot, t_vec),
                _apply_se3_pts(v_mesh, rot, t_vec),
                f_mesh,
                thresholds=th,
                is_esthetic_zone=True,
            )
            assert qc.status == "PASS" and qc.passed is True and qc.failure_reasons == ()
            assert qc.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
            assert qc.max_subgingival_cement_depth_mm == pytest.approx(1.0, abs=1e-12)
            assert qc.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)
            assert custom_abutment_diagnostics([qc])["overall_status"] == "PASS"

    # 16x random SE(3) 1000 mm invariance on vertical base + explicit square margin
    sq_m = ((-2.0, -2.0, 2.5), (2.0, -2.0, 2.5), (2.0, 2.0, 2.5), (-2.0, 2.0, 2.5))
    sp_sq = _default_spec(site_id="R2-P1-2-SQ", platform_radius_mm=2.0, gingival_cuff_height_mm=2.5, margin_curve_lps=sq_m)
    for seed in range(16):
        rot, t_vec = _random_se3_1000mm(16200 + seed)
        v_r = _apply_se3_pts(v_base, rot, t_vec)
        qc_c = evaluate_custom_abutment_qc(_apply_se3_spec(spec, rot, t_vec), v_r, f_base, thresholds=th)
        assert qc_c.status == "PASS" and qc_c.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)
        qc_e = evaluate_custom_abutment_qc(_apply_se3_spec(sp_sq, rot, t_vec), v_r, f_base, thresholds=th)
        assert qc_e.status == "PASS" and qc_e.max_soft_tissue_blanching_mm == pytest.approx(0.0, abs=1e-12)


def test_25_audit_r2_p1_3_tangent_circle_symmetric_point_contact() -> None:
    """[AUDIT_V2137R2 P1-3] Near-zero circle-segment discriminants resolve symmetrically with
    0-measure exterior point-contact exclusion: `0.0`/`0.0-X` and `+5e-12`/`+5e-12-X` all stay
    0.70 PASS without 2.50 mm tangent jumps, while genuine secant penetration fails.
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)

    spec = _default_spec(site_id="R2-P1-3", platform_radius_mm=2.0, gingival_cuff_height_mm=2.8)
    th = CustomAbutmentThresholds(1.5, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
    f_comb = np.array([(0, 1, 2), (0, 2, 3), (4, 5, 6)], dtype=np.int64)
    v_sheet = np.array([(-6.0, -6.0, 3.5), (6.0, -6.0, 3.5), (6.0, 6.0, 3.5), (-6.0, 6.0, 3.5)], dtype=np.float64)

    # 1. Exact AUDIT_V2137R2 probes: d = 0.0 and d = 5e-12 across I, X, Y + 30x random SE(3) 1000 mm
    for d in (5.0e-12, 0.0):
        v_tri = np.array([(2.0 + d, -4.0, 4.0), (4.0, 0.0, 6.0), (2.0 + d, 4.0, 8.0)], dtype=np.float64)
        v_all = np.vstack([v_sheet, v_tri])
        for pose in (pose_i, pose_x, pose_y):
            rot, t_vec = _audit_r2_pose_matrix(pose)
            qc = evaluate_custom_abutment_qc(
                _apply_se3_spec(spec, rot, t_vec),
                _apply_se3_pts(v_all, rot, t_vec),
                f_comb,
                thresholds=th,
                is_esthetic_zone=True,
            )
            assert qc.status == "PASS" and qc.failure_reasons == ()
            assert qc.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
            assert qc.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-12)
            assert custom_abutment_diagnostics([qc])["overall_status"] == "PASS"
        for seed in range(30):
            rot, t_vec = _random_se3_1000mm(16300 + (0 if d == 0.0 else 100) + seed)
            qc_r = evaluate_custom_abutment_qc(
                _apply_se3_spec(spec, rot, t_vec),
                _apply_se3_pts(v_all, rot, t_vec),
                f_comb,
                thresholds=th,
                is_esthetic_zone=True,
            )
            assert qc_r.status == "PASS" and qc_r.failure_reasons == ()
            assert abs(qc_r.max_subgingival_cement_depth_mm - 0.70) < 1e-11

    # 2. Adversarial short-edge, sharp-vertex, and 179.97-deg obtuse-vertex exterior tangencies (20x SE(3))
    for idx_case, tri in enumerate(
        (
            [(2.0, -1.0e-6, 6.0), (4.0, 0.0, 6.0), (2.0, 1.0e-6, 6.0)],
            [(2.0, 0.0, 6.0), (4.0, -2.0, 6.0), (4.0, 2.0, 6.0)],
            [(2.0, 0.0, 6.0), (2.001, -4.0, 6.0), (2.001, 4.0, 6.0)],
        )
    ):
        v_all = np.vstack([v_sheet, np.asarray(tri, dtype=np.float64)])
        for seed in range(20):
            rot, t_vec = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3_1000mm(16400 + idx_case * 50 + seed)
            qc_t = evaluate_custom_abutment_qc(
                _apply_se3_spec(spec, rot, t_vec),
                _apply_se3_pts(v_all, rot, t_vec),
                f_comb,
                thresholds=th,
                is_esthetic_zone=True,
            )
            assert qc_t.status == "PASS" and abs(qc_t.max_subgingival_cement_depth_mm - 0.70) < 1e-11

    # 3. Positive control: genuine shallow secant penetration (x = 2.0 - 1e-4) MUST FAIL across SE(3)
    v_pen = np.vstack([v_sheet, np.array([(2.0 - 1.0e-4, -4.0, 4.0), (4.0, 0.0, 6.0), (2.0 - 1.0e-4, 4.0, 8.0)])])
    for seed in range(12):
        rot, t_vec = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3_1000mm(16600 + seed)
        qc_p = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec, rot, t_vec),
            _apply_se3_pts(v_pen, rot, t_vec),
            f_comb,
            thresholds=th,
            is_esthetic_zone=True,
        )
        assert qc_p.status == "FAIL" and qc_p.failure_reasons == ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",)
        assert qc_p.max_subgingival_cement_depth_mm > 3.19

    # 4. Inscribed equilateral triangle (3 interior tangencies) keeps exact cov=1.0 across 16x SE(3)
    v_eq = np.array(
        [[4.0 * math.cos(k * 2.0 * math.pi / 3.0), 4.0 * math.sin(k * 2.0 * math.pi / 3.0), 3.5] for k in range(3)],
        dtype=np.float64,
    )
    f_one = np.array([[0, 1, 2]], dtype=np.int64)
    for seed in range(16):
        rot, t_vec = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3_1000mm(16650 + seed)
        qc_eq = evaluate_custom_abutment_qc(
            _apply_se3_spec(spec, rot, t_vec),
            _apply_se3_pts(v_eq, rot, t_vec),
            f_one,
            thresholds=th,
            is_esthetic_zone=True,
        )
        assert qc_eq.status == "PASS" and abs(qc_eq.margin_coverage_fraction - 1.0) < 1e-12
        assert abs(qc_eq.max_subgingival_cement_depth_mm - 0.70) < 1e-11


def test_26_audit_r2_p2_1_steep_step_conditioning_bounds_exposure_and_mean() -> None:
    """[AUDIT_V2137R2 P2-1] Steep 8e-5 mm step bounds conditioning error explicitly: indeterminate
    comparisons at threshold equality (`step` vs `step-X` vs `step-Y` at 3.55 mm) fail closed with
    CustomAbutmentError across all SE(3) poses (0 PASS<->FAIL flips), while determinate thresholds
    above/below agree on verdict, coverage, depth, exposure, and mean.
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)

    d = 8.0e-5
    v_step = np.array(
        [
            (-6.0, -6.0, 3.5), (2.0 - d, -6.0, 3.5), (2.0 - d, 6.0, 3.5), (-6.0, 6.0, 3.5),
            (2.0, -6.0, -5.0), (2.0, 6.0, -5.0), (6.0, -6.0, -5.0), (6.0, 6.0, -5.0),
        ],
        dtype=np.float64,
    )
    f_step = np.array([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2), (4, 6, 7), (4, 7, 5)], dtype=np.int64)
    poly = ((-2.0, -2.0, 2.8), (2.0 - d / 2.0, -2.0, 2.8), (2.0 - d / 2.0, 2.0, 2.8), (-2.0, 2.0, 2.8))
    spec = _default_spec(
        site_id="R2-P2-1",
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.8,
        margin_curve_lps=poly,
    )

    # Analytical expected mean signed depth around the 4-edge margin perimeter:
    # 3 segments of length ~4 mm: 2 crossing x in [-2, 2-d] (+0.70) + [2-d, 2-d/2] (avg -1.425);
    # 1 left segment (len 4, +0.70); 1 right segment (len 4, -3.55).
    perim_exact = 2.0 * (4.0 - d / 2.0) + 8.0
    exp_mean = (
        4.0 * 0.70
        + 4.0 * (-3.55)
        + 2.0 * ((4.0 - d) * 0.70 + (d / 2.0) * 0.5 * (0.70 - 3.55))
    ) / perim_exact

    # 1. Exact AUDIT_V2137R2 equality probe (`thr_sup = 3.55`): ALL poses fail closed explicitly!
    th_eq = CustomAbutmentThresholds(1.5, 3.55, 4.0, 80.0, 0.01, 0.04, 0.20)
    for pose in (pose_i, pose_x, pose_y):
        rot, t_vec = _audit_r2_pose_matrix(pose)
        with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON"):
            evaluate_custom_abutment_qc(
                _apply_se3_spec(spec, rot, t_vec),
                _apply_se3_pts(v_step, rot, t_vec),
                f_step,
                thresholds=th_eq,
                is_esthetic_zone=True,
            )
    for seed in range(16):
        rot, t_vec = _random_se3_1000mm(16700 + seed)
        with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON"):
            evaluate_custom_abutment_qc(
                _apply_se3_spec(spec, rot, t_vec),
                _apply_se3_pts(v_step, rot, t_vec),
                f_step,
                thresholds=th_eq,
                is_esthetic_zone=True,
            )

    # 2. Determinate thresholds below (3.54 -> FAIL) and above (3.56 -> PASS) + posterior zone (PASS):
    #    test coverage, depth, exposure, AND mean across I, X, Y + 12x SE(3) 1000 mm!
    for thr_sup, esthetic, exp_status, exp_reasons in (
        (3.54, True, "FAIL", ("MARGIN_EXPOSED_SUPRAGINGIVAL",)),
        (3.56, True, "PASS", ()),
        (3.55, False, "PASS", ()),
    ):
        th_det = CustomAbutmentThresholds(1.5, thr_sup, 4.0, 80.0, 0.01, 0.04, 0.20)
        poses = [_audit_r2_pose_matrix(p) for p in (pose_i, pose_x, pose_y)] + [
            _random_se3_1000mm(16750 + seed) for seed in range(12)
        ]
        for rot, t_vec in poses:
            qc = evaluate_custom_abutment_qc(
                _apply_se3_spec(spec, rot, t_vec),
                _apply_se3_pts(v_step, rot, t_vec),
                f_step,
                thresholds=th_det,
                is_esthetic_zone=esthetic,
            )
            assert qc.status == exp_status and qc.failure_reasons == exp_reasons
            assert qc.margin_coverage_fraction == pytest.approx(1.0, abs=1e-11)
            assert qc.max_subgingival_cement_depth_mm == pytest.approx(0.70, abs=1e-11)
            assert qc.max_supragingival_margin_exposure_mm == pytest.approx(3.55, abs=1e-7)
            assert qc.mean_cement_margin_depth_mm == pytest.approx(exp_mean, abs=1e-7)
            assert custom_abutment_diagnostics([qc])["overall_status"] == exp_status

    # 3. Steep-step subgingival depth equality (2.45 mm) & circular steep exposure equality (3.55 mm)
    v_sub = np.array(
        [
            (-6.0, -6.0, 1.0), (2.0 - d, -6.0, 1.0), (2.0 - d, 6.0, 1.0), (-6.0, 6.0, 1.0),
            (2.0, -6.0, 9.5), (2.0, 6.0, 9.5), (6.0, -6.0, 9.5), (6.0, 6.0, 9.5),
        ],
        dtype=np.float64,
    )
    th_sub_eq = CustomAbutmentThresholds(2.45, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
    for pose in (pose_i, pose_x, pose_y):
        rot, t_vec = _audit_r2_pose_matrix(pose)
        with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_SUBGINGIVAL_THRESHOLD_COMPARISON"):
            evaluate_custom_abutment_qc(
                _apply_se3_spec(spec, rot, t_vec),
                _apply_se3_pts(v_sub, rot, t_vec),
                f_step,
                thresholds=th_sub_eq,
                is_esthetic_zone=True,
            )

    v_circ_step = np.array(
        [
            (-6.0, -6.0, 3.5), (2.0 - d / 2.0, -6.0, 3.5), (2.0 - d / 2.0, 6.0, 3.5), (-6.0, 6.0, 3.5),
            (2.0 + d / 2.0, -6.0, -5.0), (2.0 + d / 2.0, 6.0, -5.0), (6.0, -6.0, -5.0), (6.0, 6.0, -5.0),
        ],
        dtype=np.float64,
    )
    sp_circ = _default_spec(site_id="R2-P2-1-CIRC", platform_radius_mm=2.0, gingival_cuff_height_mm=2.8)
    for pose in (pose_i, pose_x, pose_y):
        rot, t_vec = _audit_r2_pose_matrix(pose)
        with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON"):
            evaluate_custom_abutment_qc(
                _apply_se3_spec(sp_circ, rot, t_vec),
                _apply_se3_pts(v_circ_step, rot, t_vec),
                f_step,
                thresholds=CustomAbutmentThresholds(5.0, 3.55, 4.0, 80.0, 0.01, 0.04, 0.20),
                is_esthetic_zone=True,
            )

    # 4. Well-conditioned sloped plane exact threshold equality (exposure == 0.50, depth == 1.50) stays PASS
    #    with < 1e-11 SE(3) invariance on exposure and mean, while tightening by 1e-5 still triggers FAIL!
    v_tilt, f_tilt = _make_grid_surface(lambda u, v: 3.0 + 0.5 * u, nu=2, nv=2)
    sp_tilt = _default_spec(site_id="R2-P2-1-TILT", platform_radius_mm=2.0, gingival_cuff_height_mm=2.5)
    th_tilt_eq = CustomAbutmentThresholds(1.50, 0.50, 4.0, 80.0, 0.01, 0.04, 0.20)
    th_tilt_tight = CustomAbutmentThresholds(1.50, 0.50 - 1.0e-5, 4.0, 80.0, 0.01, 0.04, 0.20)
    for seed in range(16):
        rot, t_vec = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3_1000mm(16800 + seed)
        sp_r = _apply_se3_spec(sp_tilt, rot, t_vec)
        v_r = _apply_se3_pts(v_tilt, rot, t_vec)
        q_ok = evaluate_custom_abutment_qc(sp_r, v_r, f_tilt, thresholds=th_tilt_eq, is_esthetic_zone=True)
        assert q_ok.status == "PASS" and q_ok.failure_reasons == ()
        assert abs(q_ok.max_subgingival_cement_depth_mm - 1.50) < 1e-11
        assert abs(q_ok.max_supragingival_margin_exposure_mm - 0.50) < 1e-11
        assert abs(q_ok.mean_cement_margin_depth_mm - 0.50) < 1e-11
        q_fl = evaluate_custom_abutment_qc(sp_r, v_r, f_tilt, thresholds=th_tilt_tight, is_esthetic_zone=True)
        assert q_fl.status == "FAIL" and q_fl.failure_reasons == ("MARGIN_EXPOSED_SUPRAGINGIVAL",)


# =============================================================================
# 15. Mandatory AUDIT-V2137R3 Regressions (P1-1, P1-2)
# =============================================================================


def _make_closed_strip_cast(
    xs: Sequence[float],
    z_fn: Callable[[float, float], float],
    *,
    xb: Sequence[float] = (-6.0, -3.5, 3.5, 6.0),
    ys: Tuple[float, float] = (-6.0, 6.0),
    z_bot: float = -10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build watertight closed C^0 3-strip heightfield cast matching AUDIT_V2137R3."""
    verts: List[Tuple[float, float, float]] = [
        (float(x), float(y), float(z_fn(float(x), float(y)))) for x in xs for y in ys
    ] + [(float(x), float(y), float(z_bot)) for x in xb for y in ys]
    faces: List[Tuple[int, int, int]] = []
    for k in range(3):
        a, b, c, d = 2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 3
        ab, bb, cb, db = 8 + 2 * k, 8 + 2 * k + 1, 8 + 2 * k + 2, 8 + 2 * k + 3
        faces.extend(
            [
                (a, c, d),
                (a, d, b),
                (ab, db, cb),
                (ab, bb, db),
                (a, ab, cb),
                (a, cb, c),
                (b, d, db),
                (b, db, bb),
            ]
        )
    faces.extend([(0, 1, 9), (0, 9, 8), (6, 15, 7), (6, 14, 15)])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_27_audit_r3_p1_1_barycentric_clamping_slanted_steep_edges() -> None:
    """[AUDIT_V2137R3 P1-1] Exact 2D barycentric closest-point clamping + boundary-transition
    conditioning eliminates +0.450/+0.498 mm out-of-triangle extrapolation across slanted steep
    edges and prevents silent SE(3) PASS<->FAIL flips on closed C^0, upward, floating, and
    vertex-grazing margins.
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)
    se3_poses = [_audit_r2_pose_matrix(p) for p in (pose_i, pose_x, pose_y)] + [
        _random_se3_1000mm(17100 + seed) for seed in range(12)
    ]

    # 1. Exact AUDIT_V2137R3 P1-1 probes: d=8e-5 (sub_thr=0.1250003) and d=1e-10 (sub_thr=0.30)
    #    at eps=9e-12 and eps=1.00002e-11 across I, X, Y + 12x SE(3) 1000 mm -> exact 0.125 PASS!
    for d1, sub_thr in ((8.0e-5, 0.1250003), (1.0e-10, 0.30)):
        v1, f1 = _make_closed_strip_cast(
            [-6.0, -2.0 - d1, -2.0, 6.0],
            lambda x, y, d1=d1: (0.25 * y - 3.0) if x <= -2.0 - 0.5 * d1 else (0.25 * y + 2.0),
        )
        th1 = CustomAbutmentThresholds(sub_thr, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
        for eps in (9.0e-12, 1.00002e-11):
            p1 = (
                (-2.0 + eps, -0.5, 2.0),
                (2.0, -0.5, 2.0),
                (2.0, 0.5, 2.0),
                (-2.0 + eps, 0.5, 2.0),
            )
            sp1 = _default_spec(
                site_id="R3-P1-1-EXACT",
                platform_radius_mm=2.0,
                gingival_cuff_height_mm=2.0,
                margin_curve_lps=p1,
            )
            for rot, t_vec in se3_poses:
                qc = evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp1, rot, t_vec),
                    _apply_se3_pts(v1, rot, t_vec),
                    f1,
                    thresholds=th1,
                    is_esthetic_zone=True,
                )
                assert qc.status == "PASS" and qc.passed is True and qc.failure_reasons == ()
                assert qc.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
                assert qc.max_subgingival_cement_depth_mm == pytest.approx(0.125, abs=1e-11)
                assert qc.max_supragingival_margin_exposure_mm == pytest.approx(0.125, abs=1e-11)
                assert qc.mean_cement_margin_depth_mm == pytest.approx(0.0, abs=1e-11)
                assert custom_abutment_diagnostics([qc])["overall_status"] == "PASS"

    # 2. Negative-eps control on the same d=1e-10 closed cast: margin genuinely on the downward
    #    steep strip (eps=-9e-12, -1.00002e-11) MUST NOT be shadowed by plateau clip halo -> FAIL!
    v_down, f_down = _make_closed_strip_cast(
        [-6.0, -2.0 - 1.0e-10, -2.0, 6.0],
        lambda x, y: (0.25 * y - 3.0) if x <= -2.0 - 0.5e-10 else (0.25 * y + 2.0),
    )
    th_down = CustomAbutmentThresholds(1.5, 0.30, 4.0, 80.0, 0.01, 0.04, 0.20)
    for eps_neg in (-9.0e-12, -1.00002e-11):
        p_neg = (
            (-2.0 + eps_neg, -0.5, 2.0),
            (2.0, -0.5, 2.0),
            (2.0, 0.5, 2.0),
            (-2.0 + eps_neg, 0.5, 2.0),
        )
        sp_neg = _default_spec(
            site_id="R3-P1-1-NEG",
            platform_radius_mm=2.0,
            gingival_cuff_height_mm=2.0,
            margin_curve_lps=p_neg,
        )
        for pose in (pose_i, pose_x, pose_y):
            rot, t_vec = _audit_r2_pose_matrix(pose)
            qc_n = evaluate_custom_abutment_qc(
                _apply_se3_spec(sp_neg, rot, t_vec),
                _apply_se3_pts(v_down, rot, t_vec),
                f_down,
                thresholds=th_down,
                is_esthetic_zone=True,
            )
            assert qc_n.status == "FAIL" and qc_n.failure_reasons == ("MARGIN_EXPOSED_SUPRAGINGIVAL",)
            assert qc_n.max_supragingival_margin_exposure_mm > 0.55

    # 3. Upward steep strip (open C^0): eps=0.0 at sub_thr=0.30 fails closed on I, X, Y;
    #    eps=9e-12/1.00002e-11 return exact 0.125 PASS; eps=-9e-12 returns FAIL.
    xs_up = (-6.0, -2.0 - 1.0e-10, -2.0, 6.0)
    v_up = np.asarray(
        [
            (x, y, (0.25 * y + 7.0) if x <= -2.0 - 0.5e-10 else (0.25 * y + 2.0))
            for x in xs_up
            for y in (-6.0, 6.0)
        ],
        dtype=np.float64,
    )
    f_up = np.asarray(
        [(2 * k, 2 * k + 2, 2 * k + 3) for k in range(3)] + [(2 * k, 2 * k + 3, 2 * k + 1) for k in range(3)],
        dtype=np.int64,
    )
    th_up = CustomAbutmentThresholds(0.30, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
    p_zero = ((-2.0, -0.5, 2.0), (2.0, -0.5, 2.0), (2.0, 0.5, 2.0), (-2.0, 0.5, 2.0))
    sp_zero = _default_spec(
        site_id="R3-P1-1-UP0",
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.0,
        margin_curve_lps=p_zero,
    )
    for pose in (pose_i, pose_x, pose_y):
        rot, t_vec = _audit_r2_pose_matrix(pose)
        with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_SUBGINGIVAL_THRESHOLD_COMPARISON"):
            evaluate_custom_abutment_qc(
                _apply_se3_spec(sp_zero, rot, t_vec),
                _apply_se3_pts(v_up, rot, t_vec),
                f_up,
                thresholds=th_up,
                is_esthetic_zone=True,
            )

    # 4. Detached floating sheet (+2.0 mm above plateau) across clip/uncertainty boundary:
    #    zero silent PASS<->FAIL flips across I, X, Y + 6x SE(3), and vertex-grazing spike stays 0.0 PASS.
    v_fl = np.asarray(
        [
            (-6.0, -6.0, 2.0), (6.0, -6.0, 2.0), (6.0, 6.0, 2.0), (-6.0, 6.0, 2.0),
            (-2.0, -6.0, 4.0), (-2.0, 6.0, 4.0), (-4.0, 0.0, 4.0),
        ],
        dtype=np.float64,
    )
    f_fl = np.asarray([(0, 1, 2), (0, 2, 3), (4, 5, 6)], dtype=np.int64)
    th_fl = CustomAbutmentThresholds(1.0, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
    for eps_fl in (-9.0e-12, -1.0e-12, 0.0, 1.0e-12, 9.0e-12, 1.00002e-11):
        p_fl = (
            (-2.0 + eps_fl, -0.5, 2.0),
            (2.0, -0.5, 2.0),
            (2.0, 0.5, 2.0),
            (-2.0 + eps_fl, 0.5, 2.0),
        )
        sp_fl = _default_spec(
            site_id="R3-P1-1-FLT",
            platform_radius_mm=2.0,
            gingival_cuff_height_mm=2.0,
            margin_curve_lps=p_fl,
        )
        seen_fl: Set[str] = set()
        for rot, t_vec in se3_poses[:9]:
            try:
                q_fl = evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp_fl, rot, t_vec),
                    _apply_se3_pts(v_fl, rot, t_vec),
                    f_fl,
                    thresholds=th_fl,
                    is_esthetic_zone=True,
                )
                seen_fl.add(q_fl.status)
            except CustomAbutmentError:
                seen_fl.add("ERR")
        assert not ("PASS" in seen_fl and "FAIL" in seen_fl)
        if eps_fl >= 9.0e-12:
            assert seen_fl == {"PASS"}

    v_vtx = np.asarray(
        [
            (-6.0, -6.0, 2.0), (6.0, -6.0, 2.0), (6.0, 6.0, 2.0), (-6.0, 6.0, 2.0),
            (-2.0, 0.0, 2.5), (-2.0 - 1.0e-10, -1.0, 7.0), (-2.0 - 1.0e-10, 1.0, 2.5),
        ],
        dtype=np.float64,
    )
    f_vtx = np.asarray([(0, 1, 2), (0, 2, 3), (4, 6, 5)], dtype=np.int64)
    for eps_v in (9.0e-12, 1.00002e-11):
        p_v = ((-2.0 + eps_v, -0.5, 2.0), (2.0, -0.5, 2.0), (2.0, 0.5, 2.0), (-2.0 + eps_v, 0.5, 2.0))
        sp_v = _default_spec(
            site_id="R3-P1-1-VTX",
            platform_radius_mm=2.0,
            gingival_cuff_height_mm=2.0,
            margin_curve_lps=p_v,
        )
        for pose in (pose_i, pose_x, pose_y):
            rot, t_vec = _audit_r2_pose_matrix(pose)
            q_v = evaluate_custom_abutment_qc(
                _apply_se3_spec(sp_v, rot, t_vec),
                _apply_se3_pts(v_vtx, rot, t_vec),
                f_vtx,
                thresholds=th_up,
                is_esthetic_zone=True,
            )
            assert q_v.status == "PASS" and q_v.max_subgingival_cement_depth_mm == pytest.approx(0.0, abs=1e-11)


def test_28_audit_r3_p1_2_circular_cuff_radial_tangency_and_steep_overhang() -> None:
    """[AUDIT_V2137R3 P1-2] 3-zone radial tangency classification + full boundary/near-tangent
    conditioning band eliminates 0.50 mm false PASS on overhanging steep arcs (`R3_P1_2_circ_1e-10`,
    `R3_P1_2_circ_8e-5`) and closes the shifted `+2.50 mm` tangent jump (`R3_P1_2_tan_shift`)
    while failing closed cleanly across all near-cutoff transitions under SE(3) 1000 mm.
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)
    se3_poses = [_audit_r2_pose_matrix(p) for p in (pose_i, pose_x, pose_y)] + [
        _random_se3_1000mm(17200 + seed) for seed in range(12)
    ]

    # 1. Exact AUDIT_V2137R3 R3_P1_2_circ_1e-10 -> ~1.00001 mm FAIL across I, X, Y + 12x SE(3)!
    d2, xc = 1.0e-10, -2.0 + 2.00002e-11
    v2, f2 = _make_closed_strip_cast(
        [-6.0, xc - d2, xc, 6.0],
        lambda x, y: (0.25 * y - 3.0) if x <= xc - 0.5 * d2 else (0.25 * y + 2.0),
    )
    sp2 = _default_spec(site_id="R3-P1-2-C10", platform_radius_mm=2.0, gingival_cuff_height_mm=2.0)
    th2 = CustomAbutmentThresholds(1.5, 0.75, 4.0, 80.0, 0.01, 0.04, 0.20)
    for rot, t_vec in se3_poses:
        q2 = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp2, rot, t_vec),
            _apply_se3_pts(v2, rot, t_vec),
            f2,
            thresholds=th2,
            is_esthetic_zone=True,
        )
        assert q2.status == "FAIL" and q2.passed is False
        assert q2.failure_reasons == ("MARGIN_EXPOSED_SUPRAGINGIVAL",)
        assert q2.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
        assert q2.max_supragingival_margin_exposure_mm == pytest.approx(1.00001, abs=0.05)
        assert custom_abutment_diagnostics([q2])["overall_status"] == "FAIL"

    # 2. Exact AUDIT_V2137R3 R3_P1_2_circ_8e-5 -> ~2.125e-6 mm FAIL across I, X, Y + 12x SE(3)!
    d3, xt = 8.0e-5, 2.0 - 2.00002e-11
    v3, f3 = _make_closed_strip_cast(
        [-6.0, xt, xt + d3, 6.0],
        lambda x, y: 3.5 if x <= xt + 0.5 * d3 else -5.0,
        xb=(-6.0, xt, xt + d3, 6.0),
    )
    sp3 = _default_spec(site_id="R3-P1-2-C85", platform_radius_mm=2.0, gingival_cuff_height_mm=3.5)
    th3 = CustomAbutmentThresholds(1.5, 1.0e-6, 4.0, 80.0, 0.01, 0.04, 0.20)
    for rot, t_vec in se3_poses:
        q3 = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp3, rot, t_vec),
            _apply_se3_pts(v3, rot, t_vec),
            f3,
            thresholds=th3,
            is_esthetic_zone=True,
        )
        assert q3.status == "FAIL" and q3.passed is False
        assert q3.failure_reasons == ("MARGIN_EXPOSED_SUPRAGINGIVAL",)
        assert q3.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
        assert q3.max_supragingival_margin_exposure_mm == pytest.approx(2.125e-6, abs=5e-8)
        assert custom_abutment_diagnostics([q3])["overall_status"] == "FAIL"

    # 3. Exact AUDIT_V2137R3 R3_P1_2_tan_shift (d = -1.99998e-11) -> ~3.20000447 mm FAIL across I, X, Y + 12x SE(3)!
    d4 = -1.99998e-11
    v4 = np.asarray(
        [
            (-6.0, -6.0, 3.5), (6.0, -6.0, 3.5), (6.0, 6.0, 3.5), (-6.0, 6.0, 3.5),
            (2.0 + d4, -4.0, 4.0), (4.0, 0.0, 6.0), (2.0 + d4, 4.0, 8.0),
        ],
        dtype=np.float64,
    )
    f4 = np.asarray([(0, 1, 2), (0, 2, 3), (4, 5, 6)], dtype=np.int64)
    sp4 = _default_spec(site_id="R3-P1-2-TAN", platform_radius_mm=2.0, gingival_cuff_height_mm=2.8)
    th4 = CustomAbutmentThresholds(1.5, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
    for rot, t_vec in se3_poses:
        q4 = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp4, rot, t_vec),
            _apply_se3_pts(v4, rot, t_vec),
            f4,
            thresholds=th4,
            is_esthetic_zone=True,
        )
        assert q4.status == "FAIL" and q4.passed is False
        assert q4.failure_reasons == ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",)
        assert q4.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
        assert q4.max_subgingival_cement_depth_mm == pytest.approx(3.20000447, abs=5e-5)
        assert custom_abutment_diagnostics([q4])["overall_status"] == "FAIL"

    # 4. Adversarial shifted probes right on the new tan_tol/r_out/r_in boundaries and sub-r_out
    #    steep closed overhangs: zero PASS<->FAIL flips and fail-closed on indeterminate transitions!
    pos_unc = 8.0 * 2.220446049250313e-16 * 2000.0
    tan_mid = 1.5 * pos_unc

    # 4a. Shifted tan_shift right on tan_mid -> ALL poses fail closed with ILL_CONDITIONED!
    v_tmid = np.asarray(
        [
            (-6.0, -6.0, 3.5), (6.0, -6.0, 3.5), (6.0, 6.0, 3.5), (-6.0, 6.0, 3.5),
            (2.0 - tan_mid, -4.0, 4.0), (4.0, 0.0, 6.0), (2.0 - tan_mid, 4.0, 8.0),
        ],
        dtype=np.float64,
    )
    for pose in (pose_i, pose_x, pose_y):
        rot, t_vec = _audit_r2_pose_matrix(pose)
        with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_SUBGINGIVAL_THRESHOLD_COMPARISON"):
            evaluate_custom_abutment_qc(
                _apply_se3_spec(sp4, rot, t_vec),
                _apply_se3_pts(v_tmid, rot, t_vec),
                f4,
                thresholds=th4,
                is_esthetic_zone=True,
            )

    # 4b. Fine sweep of tan_shift across r_out, tan_mid, r_in boundaries -> 0 PASS<->FAIL flips!
    for d_s in (
        -(0.5 * pos_unc - 5e-14),
        -(0.5 * pos_unc + 5e-14),
        -(tan_mid - 5e-14),
        -(tan_mid + 5e-14),
        -(2.5 * pos_unc - 5e-14),
        -(2.5 * pos_unc + 5e-14),
    ):
        v_sw = np.asarray(
            [
                (-6.0, -6.0, 3.5), (6.0, -6.0, 3.5), (6.0, 6.0, 3.5), (-6.0, 6.0, 3.5),
                (2.0 + d_s, -4.0, 4.0), (4.0, 0.0, 6.0), (2.0 + d_s, 4.0, 8.0),
            ],
            dtype=np.float64,
        )
        seen_sw: Set[str] = set()
        for rot, t_vec in se3_poses[:9]:
            try:
                q_sw = evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp4, rot, t_vec),
                    _apply_se3_pts(v_sw, rot, t_vec),
                    f4,
                    thresholds=th4,
                    is_esthetic_zone=True,
                )
                seen_sw.add(q_sw.status)
            except CustomAbutmentError:
                seen_sw.add("ERR")
        assert not ("PASS" in seen_sw and "FAIL" in seen_sw)

    # 4c. Ultra-steep closed overhang at sub-r_out (dr=1e-12, 0.0, d=2e-12) -> never false PASS!
    for dr_sub in (0.0, 1.0e-12, tan_mid):
        xc_s = -2.0 + dr_sub
        v_sub_ov, f_sub_ov = _make_closed_strip_cast(
            [-6.0, xc_s - 2.0e-12, xc_s, 6.0],
            lambda x, y, xc_s=xc_s: (0.25 * y - 3.0) if x <= xc_s - 1.0e-12 else (0.25 * y + 2.0),
        )
        for pose in (pose_i, pose_x, pose_y):
            rot, t_vec = _audit_r2_pose_matrix(pose)
            with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON"):
                evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp2, rot, t_vec),
                    _apply_se3_pts(v_sub_ov, rot, t_vec),
                    f_sub_ov,
                    thresholds=th2,
                    is_esthetic_zone=True,
                )

    # 4d. Single-triangle plateau (no diagonal) + overhanging steep cliff -> exact FAIL at 2e-11,
    #     fail closed at 1e-12 (d=2e-12).
    xc_one = -2.0 + 2.00002e-11
    v_one = np.asarray(
        [
            (xc_one, -10.0, 2.0), (12.0, 0.0, 2.0), (xc_one, 10.0, 2.0),
            (xc_one - 1.0e-10, -10.0, -3.0), (xc_one - 1.0e-10, 10.0, -3.0), (-10.0, 0.0, -3.0),
        ],
        dtype=np.float64,
    )
    f_one = np.asarray([(0, 1, 2), (3, 0, 2), (3, 2, 4), (5, 3, 4)], dtype=np.int64)
    for pose in (pose_i, pose_x, pose_y):
        rot, t_vec = _audit_r2_pose_matrix(pose)
        q_one = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp2, rot, t_vec),
            _apply_se3_pts(v_one, rot, t_vec),
            f_one,
            thresholds=th2,
            is_esthetic_zone=True,
        )
        assert q_one.status == "FAIL" and q_one.failure_reasons == ("MARGIN_EXPOSED_SUPRAGINGIVAL",)
        assert q_one.max_supragingival_margin_exposure_mm == pytest.approx(1.00001, abs=0.05)

    # 4e. Interior vertex protrusion tangency sweep across r_out/tan_mid/r_in -> 0 PASS<->FAIL flips!
    for d_in in (0.0, 0.5 * pos_unc, tan_mid, 2.5 * pos_unc, 2.0e-11):
        v_in = np.asarray(
            [
                (-6.0, -6.0, 3.5), (6.0, -6.0, 3.5), (6.0, 6.0, 3.5), (-6.0, 6.0, 3.5),
                (0.0, -1.0, 6.0), (2.0 + d_in, 0.0, 6.0), (0.0, 1.0, 6.0),
            ],
            dtype=np.float64,
        )
        seen_in: Set[str] = set()
        for rot, t_vec in se3_poses[:9]:
            try:
                q_in = evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp4, rot, t_vec),
                    _apply_se3_pts(v_in, rot, t_vec),
                    f4,
                    thresholds=th4,
                    is_esthetic_zone=True,
                )
                seen_in.add(q_in.status)
            except CustomAbutmentError:
                seen_in.add("ERR")
        assert not ("PASS" in seen_in and "FAIL" in seen_in)


def _make_closed_papilla_cast(d_lobe: float, rot_z: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 1-component genus-0 watertight closed cast from AUDIT_V2137R4 P1-1 (V=14, F=24, E=36)."""
    v_raw = [
        (-6.0, -6.0, -2.0), (6.0, -6.0, -2.0), (6.0, 6.0, -2.0), (-6.0, 6.0, -2.0),
        (-6.0, -6.0, 3.5), (6.0, -6.0, 3.5), (6.0, 6.0, 3.5), (-6.0, 6.0, 3.5),
        (-0.05, -2.6, 3.5), (0.05, -2.6, 3.5), (0.0, -2.4, 3.5),
        (-0.05, -2.5, 3.6), (0.05, -2.5, 3.6), (0.0, 2.0 + d_lobe, 8.0),
    ]
    if rot_z != 0.0:
        cz, sz = math.cos(rot_z), math.sin(rot_z)
        v_raw = [(cz * x - sz * y, sz * x + cz * y, z) for (x, y, z) in v_raw]
    f_raw = [
        (0, 2, 1), (0, 3, 2), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
        (4, 5, 9), (4, 9, 8), (5, 6, 10), (5, 10, 9), (6, 7, 10), (7, 8, 10), (7, 4, 8),
        (8, 9, 12), (8, 12, 11), (9, 10, 13), (9, 13, 12), (10, 8, 11), (10, 11, 13), (11, 12, 13),
    ]
    return np.asarray(v_raw, dtype=np.float64), np.asarray(f_raw, dtype=np.int64)


def test_29_audit_r4_p1_1_circular_cuff_narrow_protruding_lobe_and_wraparound() -> None:
    """[AUDIT_V2137R4 P1-1] Circular-cuff never drops narrow multi-edge circle chords or protruding
    Zone-3 vertices: exact 5.2000 mm FAIL at d_lobe = 8.0e-9 and 9.00002e-9 mm across SE(3) 1000-5000 mm,
    0/2*pi wraparound, oblique needles, and steep protruding lobes with zero PASS<->FAIL flips.
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)
    pose_x5k = (0.8, 0.6, 5000.0)
    pose_y5k = (5.0 / 13.0, 12.0 / 13.0, 5000.0)
    det_poses = [_audit_r2_pose_matrix(p) for p in (pose_i, pose_x, pose_y, pose_x5k, pose_y5k)]
    rand_poses = [_random_se3_1000mm(19900 + sd) for sd in range(12)]
    all_poses = det_poses + rand_poses

    sp = _default_spec(site_id="R4-P1-1", platform_radius_mm=2.0, gingival_cuff_height_mm=2.8)
    th = CustomAbutmentThresholds(1.5, 10.0, 4.0, 80.0, 0.01, 0.04, 10.0)

    # 1. Exact AUDIT_V2137R4 P1-1 genus-0 closed papilla repros at d_lobe = 8.0e-9 and 9.00002e-9 mm
    for dl, exp_sub in ((8.0e-9, 5.199999992177778), (9.00002e-9, 5.199999991199981)):
        vp, fp = _make_closed_papilla_cast(dl)
        for rot, t_vec in all_poses:
            q = evaluate_custom_abutment_qc(
                _apply_se3_spec(sp, rot, t_vec),
                _apply_se3_pts(vp, rot, t_vec),
                fp,
                thresholds=th,
                is_esthetic_zone=True,
            )
            assert q.status == "FAIL" and q.passed is False
            assert q.failure_reasons == ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",)
            assert q.margin_coverage_fraction == pytest.approx(1.0, abs=1e-12)
            assert q.max_subgingival_cement_depth_mm == pytest.approx(exp_sub, abs=1e-9)
            assert custom_abutment_diagnostics([q])["overall_status"] == "FAIL"

    # 2. 0 / 2*pi angular wraparound alignment of the narrow lobe
    for rot_z in (-0.5 * math.pi, -0.5 * math.pi + 2.0e-14, -0.5 * math.pi - 2.0e-14):
        vp_w, fp_w = _make_closed_papilla_cast(8.0e-9, rot_z=rot_z)
        for rot, t_vec in det_poses:
            qw = evaluate_custom_abutment_qc(
                _apply_se3_spec(sp, rot, t_vec),
                _apply_se3_pts(vp_w, rot, t_vec),
                fp_w,
                thresholds=th,
                is_esthetic_zone=True,
            )
            assert qw.status == "FAIL" and qw.failure_reasons == ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",)
            assert qw.max_subgingival_cement_depth_mm == pytest.approx(5.199999992177778, abs=1e-9)

    # 3. Full transition sweep from negative to certified positive protrusion -> zero PASS<->FAIL flips!
    sweep_poses = det_poses + rand_poses[:6]
    for dl_sw in (-1.0e-11, -3.55e-12, 0.0, 1.0e-13, 1.0e-11, 1.0e-10, 3.2e-10, 1.0e-9):
        vp_s, fp_s = _make_closed_papilla_cast(dl_sw)
        seen_s: Set[str] = set()
        for rot, t_vec in sweep_poses:
            try:
                qs = evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp, rot, t_vec),
                    _apply_se3_pts(vp_s, rot, t_vec),
                    fp_s,
                    thresholds=th,
                    is_esthetic_zone=True,
                )
                seen_s.add(qs.status)
            except CustomAbutmentError:
                seen_s.add("ERR")
        assert not ("PASS" in seen_s and "FAIL" in seen_s), f"P1-1 flip at d_lobe={dl_sw}: {seen_s}"
        if dl_sw == 0.0 or dl_sw == 1.0e-11:
            assert seen_s == {"ERR"}
        elif dl_sw >= 1.0e-9:
            assert seen_s == {"FAIL"}

    # 4. Oblique razor-needle lobe (vertex ray misses triangle) & steep (||grad z|| > 100) protruding lobe
    f_open = np.asarray([(0, 1, 2), (0, 2, 3), (4, 5, 6)], dtype=np.int64)
    for dl_ob in (-1.0e-11, 0.0, 1.0e-11, 1.0e-9, 1.0e-8):
        v_ob = np.asarray(
            [
                (-6.0, -6.0, 3.5), (6.0, -6.0, 3.5), (6.0, 6.0, 3.5), (-6.0, 6.0, 3.5),
                (0.04, 1.0, 3.6), (0.06, 1.0, 3.6), (0.0, 2.0 + dl_ob, 8.0),
            ],
            dtype=np.float64,
        )
        seen_ob: Set[str] = set()
        for rot, t_vec in det_poses:
            try:
                q_ob = evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp, rot, t_vec),
                    _apply_se3_pts(v_ob, rot, t_vec),
                    f_open,
                    thresholds=th,
                    is_esthetic_zone=True,
                )
                seen_ob.add(q_ob.status)
            except CustomAbutmentError:
                seen_ob.add("ERR")
        assert not ("PASS" in seen_ob and "FAIL" in seen_ob)
        if dl_ob >= 1.0e-9:
            assert seen_ob == {"FAIL"}

    v_steep_lobe = np.asarray(
        [
            (-6.0, -6.0, 3.5), (6.0, -6.0, 3.5), (6.0, 6.0, 3.5), (-6.0, 6.0, 3.5),
            (-0.05, -2.5, 3.6), (0.05, -2.5, 3.6), (0.0, 2.0 + 8.0e-9, 800.0),
        ],
        dtype=np.float64,
    )
    th_st = CustomAbutmentThresholds(500.0, 10.0, 4.0, 80.0, 0.01, 0.04, 10.0)
    for rot, t_vec in det_poses:
        q_st = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp, rot, t_vec),
            _apply_se3_pts(v_steep_lobe, rot, t_vec),
            f_open,
            thresholds=th_st,
            is_esthetic_zone=True,
        )
        assert q_st.status == "FAIL" and q_st.failure_reasons == ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",)
        assert q_st.max_subgingival_cement_depth_mm > 790.0


def test_30_audit_r4_p1_2_platform_flush_flare_singularity_and_conditioning() -> None:
    """[AUDIT_V2137R4 P1-2] Platform-flush explicit margin atan2(dr, 0.0) stays 0.0 deg PASS across
    I, X, Y, X5K, Y5K + SE(3) 1000 mm on both .venv 3.14 and PythonSlicer 3.9, with synchronized
    step verifier agreement and fail-closed ILL_CONDITIONED_FLARE_THRESHOLD_COMPARISON on indeterminate
    near-platform margins.
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)
    pose_x5k = (0.8, 0.6, 5000.0)
    pose_y5k = (5.0 / 13.0, 12.0 / 13.0, 5000.0)
    det_poses = [_audit_r2_pose_matrix(p) for p in (pose_i, pose_x, pose_y, pose_x5k, pose_y5k)]
    rand_poses = [_random_se3_1000mm(19950 + sd) for sd in range(12)]

    v_g, f_g = _make_flat_plane(z_level=3.0, half_size=10.0)
    th45 = CustomAbutmentThresholds(4.0, 10.0, 4.0, 45.0, 0.01, 0.04, 10.0)

    # 1. Exact AUDIT_V2137R4 P1-2 repro: flush_curve at flare_thr=45.0 deg across all poses!
    flush_curve = _make_scalloped_curve(radius_mm=2.0, z_fn=lambda _th: 0.0, n_pts=24)
    sp_flush = _default_spec(
        site_id="R4-P1-2-FLUSH",
        platform_radius_mm=2.0,
        gingival_cuff_height_mm=2.2,
        margin_curve_lps=flush_curve,
    )
    orig_qc_v = CustomAbutmentQC.validate
    try:
        for idx_p, (rot, t_vec) in enumerate(det_poses + rand_poses):
            qc_fl = evaluate_custom_abutment_qc(
                _apply_se3_spec(sp_flush, rot, t_vec),
                _apply_se3_pts(v_g, rot, t_vec),
                f_g,
                thresholds=th45,
                is_esthetic_zone=True,
            )
            assert qc_fl.status == "PASS" and qc_fl.passed is True and qc_fl.failure_reasons == ()
            assert qc_fl.max_emergence_flare_angle_deg == pytest.approx(0.0, abs=1e-12)
            assert custom_abutment_diagnostics([qc_fl])["overall_status"] == "PASS"
            if idx_p < 5:
                # Verify custom_abutment_step independent recomputation directly even if .validate is patched
                CustomAbutmentQC.validate = lambda self: None  # type: ignore[assignment]
                try:
                    diag_mp = custom_abutment_diagnostics([qc_fl])
                    assert diag_mp["overall_status"] == "PASS"
                    assert diag_mp["max_emergence_flare_angle_deg_overall"] == pytest.approx(0.0, abs=1e-12)
                finally:
                    CustomAbutmentQC.validate = orig_qc_v  # type: ignore[assignment]
    finally:
        CustomAbutmentQC.validate = orig_qc_v  # type: ignore[assignment]

    # 2. Adversarial flush radial sweep across dr_cert_flush / dr_nom_tol / dr_cert_flare -> 0 PASS<->FAIL flips!
    sweep_poses = det_poses + rand_poses[:6]
    for eps_r in (0.0, 1.0e-15, 1.0e-12, 1.33e-12, 2.66e-12, 3.55e-12, 5.33e-12, 8.88e-12, 1.33e-11, 2.0e-11, 1.0e-6):
        curve_r = _make_scalloped_curve(radius_mm=2.0 + eps_r, z_fn=lambda _th: 0.0, n_pts=24)
        sp_r = _default_spec(
            site_id="R4-P1-2-SWEEP",
            platform_radius_mm=2.0,
            gingival_cuff_height_mm=2.2,
            margin_curve_lps=curve_r,
        )
        seen_r: Set[str] = set()
        for rot, t_vec in sweep_poses:
            try:
                q_r = evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp_r, rot, t_vec),
                    _apply_se3_pts(v_g, rot, t_vec),
                    f_g,
                    thresholds=th45,
                    is_esthetic_zone=True,
                )
                assert custom_abutment_diagnostics([q_r])["overall_status"] == q_r.status
                seen_r.add(q_r.status)
            except CustomAbutmentError:
                seen_r.add("ERR")
        assert not ("PASS" in seen_r and "FAIL" in seen_r), f"P1-2 flip at eps_r={eps_r}: {seen_r}"
        if eps_r == 3.55e-12:
            assert seen_r == {"ERR"}
        elif eps_r >= 2.0e-11:
            assert seen_r == {"FAIL"}

    # 3. Genuinely indeterminate near-platform 45-deg slope fails closed at thr=45, passes at 70, fails at 20;
    #    well-conditioned clinical 45-deg slope (dr=z=1.0 mm) stays exact 45.0 deg PASS at thr=45.
    curve_indet = _make_scalloped_curve(radius_mm=2.0 + 1.0e-11, z_fn=lambda _th: 1.0e-11, n_pts=24)
    sp_indet = _default_spec(
        site_id="R4-P1-2-INDET", platform_radius_mm=2.0, gingival_cuff_height_mm=2.2, margin_curve_lps=curve_indet
    )
    th20 = CustomAbutmentThresholds(4.0, 10.0, 4.0, 20.0, 0.01, 0.04, 10.0)
    th70 = CustomAbutmentThresholds(4.0, 10.0, 4.0, 70.0, 0.01, 0.04, 10.0)
    for rot, t_vec in det_poses[:3]:
        with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_FLARE_THRESHOLD_COMPARISON"):
            evaluate_custom_abutment_qc(
                _apply_se3_spec(sp_indet, rot, t_vec), _apply_se3_pts(v_g, rot, t_vec), f_g, thresholds=th45
            )
        q20 = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp_indet, rot, t_vec), _apply_se3_pts(v_g, rot, t_vec), f_g, thresholds=th20
        )
        assert q20.status == "FAIL" and q20.failure_reasons == ("EMERGENCE_FLARE_ANGLE_EXCEEDED",)
        q70 = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp_indet, rot, t_vec), _apply_se3_pts(v_g, rot, t_vec), f_g, thresholds=th70
        )
        assert q70.status == "PASS"

    curve_clin45 = _make_scalloped_curve(radius_mm=3.0, z_fn=lambda _th: 1.0, n_pts=24)
    sp_clin45 = _default_spec(
        site_id="R4-P1-2-CLIN", platform_radius_mm=2.0, gingival_cuff_height_mm=2.2, margin_curve_lps=curve_clin45
    )
    for rot, t_vec in det_poses:
        q_c45 = evaluate_custom_abutment_qc(
            _apply_se3_spec(sp_clin45, rot, t_vec), _apply_se3_pts(v_g, rot, t_vec), f_g, thresholds=th45
        )
        assert q_c45.status == "PASS" and q_c45.max_emergence_flare_angle_deg == pytest.approx(45.0, abs=1e-10)


def test_31_audit_r4_p2_1_open_border_coverage_uncertainty_and_silhouettes() -> None:
    """[AUDIT_V2137R4 P2-1] Certified [cov_lo, cov_hi] + interior-only _CLIP_TOL_MM seam halo closes
    0.75 <-> 1.00 PASS <-> UNKNOWN flips at open borders, closed-box silhouettes (with ULP-tilted
    vertical walls), steep open borders, 4-edge square borders, and circular-cuff polygonal cutouts.
    """
    pose_i = (1.0, 0.0, 0.0)
    pose_x = (0.8, 0.6, 1000.0)
    pose_y = (5.0 / 13.0, 12.0 / 13.0, 1000.0)
    pose_x5k = (0.8, 0.6, 5000.0)
    pose_y5k = (5.0 / 13.0, 12.0 / 13.0, 5000.0)
    det_poses = [_audit_r2_pose_matrix(p) for p in (pose_i, pose_x, pose_y, pose_x5k, pose_y5k)]
    rand_poses = [_random_se3_1000mm(18800 + sd) for sd in range(12)]
    all_poses = det_poses + rand_poses

    th = CustomAbutmentThresholds(1.5, 10.0, 4.0, 80.0, 0.01, 0.04, 10.0)
    v_open = np.asarray([(-2.0, -6.0, 2.5), (6.0, -6.0, 2.5), (6.0, 6.0, 2.5), (-2.0, 6.0, 2.5)], dtype=np.float64)
    f_open = np.asarray([(0, 1, 2), (0, 2, 3)], dtype=np.int64)

    # 1. Exact AUDIT_V2137R4 P2-1 repros at eps = 9.95e-12 and 1.00002e-11 mm -> exact 0.75 UNKNOWN!
    for eps_repro in (9.95e-12, 1.00002e-11):
        p_repro = (
            (-2.0 - eps_repro, -2.0, 2.0),
            (2.0, -2.0, 2.0),
            (2.0, 2.0, 2.0),
            (-2.0 - eps_repro, 2.0, 2.0),
        )
        sp_rep = _default_spec(
            site_id="R4-P2-1-OPEN", platform_radius_mm=2.0, gingival_cuff_height_mm=2.0, margin_curve_lps=p_repro
        )
        for rot, t_vec in all_poses:
            q_rep = evaluate_custom_abutment_qc(
                _apply_se3_spec(sp_rep, rot, t_vec),
                _apply_se3_pts(v_open, rot, t_vec),
                f_open,
                thresholds=th,
                is_esthetic_zone=True,
            )
            assert q_rep.status == "UNKNOWN" and q_rep.passed is False
            assert q_rep.failure_reasons == ("NO_GINGIVAL_SURFACE_OVERLAP",)
            assert q_rep.margin_coverage_fraction == pytest.approx(0.75, abs=1e-12)
            assert custom_abutment_diagnostics([q_rep])["overall_status"] == "UNKNOWN"

    # 2. Full border sweep across open patch, watertight closed box silhouette, and steep open patch
    v_box = np.asarray(
        [
            (-2.0, -6.0, -2.0), (6.0, -6.0, -2.0), (6.0, 6.0, -2.0), (-2.0, 6.0, -2.0),
            (-2.0, -6.0, 2.5), (6.0, -6.0, 2.5), (6.0, 6.0, 2.5), (-2.0, 6.0, 2.5),
        ],
        dtype=np.float64,
    )
    f_box = np.asarray(
        [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
        ],
        dtype=np.int64,
    )
    v_steep_o = np.asarray(
        [
            (-2.0, -6.0, 2.5), (-1.99, -6.0, 4.5), (-1.99, 6.0, 4.5), (-2.0, 6.0, 2.5),
            (6.0, -6.0, 4.5), (6.0, 6.0, 4.5),
        ],
        dtype=np.float64,
    )
    f_steep_o = np.asarray([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2)], dtype=np.int64)
    th_st = CustomAbutmentThresholds(5.0, 10.0, 4.0, 80.0, 0.01, 0.04, 10.0)

    sweep_poses = det_poses + rand_poses[:6]
    for label_m, vm, fm, th_m in (
        ("open", v_open, f_open, th),
        ("box", v_box, f_box, th),
        ("steep_open", v_steep_o, f_steep_o, th_st),
    ):
        for eps in (-1.5e-11, -3.55e-12, 0.0, 1.0e-12, 3.55e-12, 9.95e-12, 1.00002e-11, 1.5e-11):
            p_m = (
                (-2.0 - eps, -2.0, 2.0),
                (2.0, -2.0, 2.0),
                (2.0, 2.0, 2.0),
                (-2.0 - eps, 2.0, 2.0),
            )
            sp_m = _default_spec(
                site_id="R4-P2-1-SW", platform_radius_mm=2.0, gingival_cuff_height_mm=2.0, margin_curve_lps=p_m
            )
            seen_m: Set[str] = set()
            for rot, t_vec in sweep_poses:
                try:
                    q_m = evaluate_custom_abutment_qc(
                        _apply_se3_spec(sp_m, rot, t_vec),
                        _apply_se3_pts(vm, rot, t_vec),
                        fm,
                        thresholds=th_m,
                        is_esthetic_zone=True,
                    )
                    seen_m.add(q_m.status)
                except CustomAbutmentError as exc:
                    assert "ILL_CONDITIONED_COVERAGE_THRESHOLD_COMPARISON" in str(exc)
                    seen_m.add("ERR")
            assert not ("PASS" in seen_m and "UNKNOWN" in seen_m), f"P2-1 flip {label_m} eps={eps}: {seen_m}"
            if eps <= -1.5e-11:
                assert seen_m == {"PASS"}
            elif eps == 0.0:
                assert seen_m == {"ERR"}
            elif eps >= 1.5e-11:
                assert seen_m == {"UNKNOWN"}

    # 3. All 4 edges on open square border [-2, 2]^2 (cov_nom = 0 vs cov_hi = 1) -> fail closed at eps=0
    v_sq = np.asarray([(-2.0, -2.0, 2.5), (2.0, -2.0, 2.5), (2.0, 2.0, 2.5), (-2.0, 2.0, 2.5)], dtype=np.float64)
    p_sq0 = ((-2.0, -2.0, 2.0), (2.0, -2.0, 2.0), (2.0, 2.0, 2.0), (-2.0, 2.0, 2.0))
    sp_sq0 = _default_spec(
        site_id="R4-P2-1-SQ0", platform_radius_mm=2.0, gingival_cuff_height_mm=2.0, margin_curve_lps=p_sq0
    )
    for rot, t_vec in det_poses:
        with pytest.raises(CustomAbutmentError, match="ILL_CONDITIONED_COVERAGE_THRESHOLD_COMPARISON"):
            evaluate_custom_abutment_qc(
                _apply_se3_spec(sp_sq0, rot, t_vec), _apply_se3_pts(v_sq, rot, t_vec), f_open, thresholds=th
            )

    # 4. Circular-cuff 256-gon open disk apothem sweep -> zero PASS<->UNKNOWN flips!
    n_g = 256
    sp_circ = _default_spec(site_id="R4-P2-1-DISK", platform_radius_mm=2.0, gingival_cuff_height_mm=2.0)
    for eps_d in (-5.0e-11, -3.55e-12, 0.0, 3.55e-12, 1.0e-11):
        r_v = (2.0 + eps_d) / math.cos(math.pi / n_g)
        v_dk = np.asarray(
            [(0.0, 0.0, 2.5)]
            + [(r_v * math.cos(2.0 * math.pi * k / n_g), r_v * math.sin(2.0 * math.pi * k / n_g), 2.5) for k in range(n_g)],
            dtype=np.float64,
        )
        f_dk = np.asarray([(0, 1 + k, 1 + ((k + 1) % n_g)) for k in range(n_g)], dtype=np.int64)
        seen_dk: Set[str] = set()
        for rot, t_vec in det_poses:
            try:
                q_dk = evaluate_custom_abutment_qc(
                    _apply_se3_spec(sp_circ, rot, t_vec),
                    _apply_se3_pts(v_dk, rot, t_vec),
                    f_dk,
                    thresholds=th,
                    is_esthetic_zone=True,
                )
                seen_dk.add(q_dk.status)
            except CustomAbutmentError as exc:
                assert "ILL_CONDITIONED_COVERAGE_THRESHOLD_COMPARISON" in str(exc)
                seen_dk.add("ERR")
        assert not ("PASS" in seen_dk and "UNKNOWN" in seen_dk), f"P2-1 disk flip eps={eps_d}: {seen_dk}"
        if eps_d == 0.0:
            assert seen_dk == {"ERR"}
        elif eps_d >= 1.0e-11:
            assert seen_dk == {"PASS"}
        elif eps_d <= -5.0e-11:
            assert seen_dk == {"UNKNOWN"}
