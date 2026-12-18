"""Wave 15 Work Package V2-133 tests:
- BSP-M5-07 / BSP-M8-02: Circumferential Crestal Platform Depth, Sloped-Ridge Bone Exposure
  & Supracrestal Soft-Tissue Height QC (``ivn/crestal_depth_qc.py``)
- Chairside tamper-proof read-only diagnostics (``ImplantVNLib.logic.crestal_depth_step``)
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import json
import math
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG_DIR = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(SLICER_PKG_DIR))

from ivn.crestal_depth_qc import (  # noqa: E402
    CRESTAL_DEPTH_FAILURE_REASONS,
    VALID_IMPLANT_TYPES,
    CrestalDepthQCError,
    CrestalDepthThresholds,
    CrestalPlatformDepthQC,
    CrestalPlatformSpec,
    evaluate_crestal_platform_depth_qc,
)
from ivn.phi_f06_guard import DICOM_FORBIDDEN_IDENTIFIER_TAGS  # noqa: E402
from ivn.review import Artifact, ReviewGraph  # noqa: E402
try:
    from ImplantVNLib.logic.crestal_depth_step import (  # noqa: E402
        CrestalDepthStepError,
        crestal_platform_depth_diagnostics,
    )
except ModuleNotFoundError as _exc:  # pragma: no cover - minimal env without optional pydicom
    if _exc.name != "pydicom":
        raise
    import importlib.util

    _step_path = SLICER_PKG_DIR / "ImplantVNLib" / "logic" / "crestal_depth_step.py"
    _step_spec = importlib.util.spec_from_file_location("ImplantVNLib.logic.crestal_depth_step", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = importlib.util.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(_step_mod)
    CrestalDepthStepError = _step_mod.CrestalDepthStepError
    crestal_platform_depth_diagnostics = _step_mod.crestal_platform_depth_diagnostics


# ---------------------------------------------------------------------------
# Adversarial Types & Analytic Mesh Builders
# ---------------------------------------------------------------------------

class _EvilInt(int):
    pass


class _EvilFloat(float):
    pass


class _EvilStr(str):
    def __new__(cls, clean: str, secret: str) -> "_EvilStr":
        obj = super().__new__(cls, clean)
        obj._secret = secret
        return obj

    def __str__(self) -> str:
        return self._secret


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q @ np.diag(d)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _make_flat_or_sloped_plane(
    z_center: float,
    *,
    half_extent: float = 10.0,
    cx: float = 0.0,
    cy: float = 0.0,
    tilt_deg: float = 0.0,
    flip_winding: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Open 2-triangle planar surface ``z(x, y) = z_center + (x - cx) * tan(tilt_deg)``."""
    slope = math.tan(math.radians(tilt_deg))
    xs = [cx - half_extent, cx + half_extent, cx + half_extent, cx - half_extent]
    ys = [cy - half_extent, cy - half_extent, cy + half_extent, cy + half_extent]
    verts = np.array([[x, y, z_center + (x - cx) * slope] for x, y in zip(xs, ys)], dtype=np.float64)
    if flip_winding:
        faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
    else:
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return verts, faces


def _make_closed_box(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    top_tilt_deg: float = 0.0,
    invert: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed manifold box with exact outward normals (optional sloped top face along +x)."""
    slope = math.tan(math.radians(top_tilt_deg))
    cx = 0.5 * (x0 + x1)
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1 + (x0 - cx) * slope],
            [x1, y0, z1 + (x1 - cx) * slope],
            [x1, y1, z1 + (x1 - cx) * slope],
            [x0, y1, z1 + (x0 - cx) * slope],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom (-Z)
            [4, 5, 6],
            [4, 6, 7],  # top (+Z)
            [0, 1, 5],
            [0, 5, 4],  # -Y
            [2, 3, 7],
            [2, 7, 6],  # +Y
            [0, 4, 7],
            [0, 7, 3],  # -X
            [1, 2, 6],
            [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    if invert:
        faces = faces[:, ::-1].copy()
    return verts, faces


def _make_plane_with_narrow_notch(
    plane_z: float,
    notch_x: float,
    notch_y: float,
    notch_z: float,
    *,
    notch_width_mm: float = 0.15,
    half_extent: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Open manifold plane at ``z=plane_z`` with a tiny ``notch_width_mm`` square pyramid dip to ``notch_z``."""
    hw = 0.5 * notch_width_mm
    verts = np.array(
        [
            [-half_extent, -half_extent, plane_z],  # 0
            [+half_extent, -half_extent, plane_z],  # 1
            [+half_extent, +half_extent, plane_z],  # 2
            [-half_extent, +half_extent, plane_z],  # 3
            [notch_x - hw, notch_y - hw, plane_z],  # 4
            [notch_x + hw, notch_y - hw, plane_z],  # 5
            [notch_x + hw, notch_y + hw, plane_z],  # 6
            [notch_x - hw, notch_y + hw, plane_z],  # 7
            [notch_x, notch_y, notch_z],            # 8 (notch nadir)
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 4],
            [1, 5, 4],
            [1, 2, 5],
            [2, 6, 5],
            [2, 3, 6],
            [3, 7, 6],
            [3, 0, 7],
            [0, 4, 7],
            [4, 5, 8],
            [5, 6, 8],
            [6, 7, 8],
            [7, 4, 8],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_plane_with_radial_v_groove_notch(
    plane_z: float,
    azimuth_rad: float,
    radius_mm: float,
    notch_z: float,
    *,
    groove_width_mm: float = 0.15,
    radial_half_span_mm: float = 0.4,
    half_extent: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Manifold plane at ``plane_z`` with a radial V-groove of width ``groove_width_mm`` crossing ``r=radius_mm``.

    The groove floor edge crosses ``r = radius_mm`` transversely at exact ``z = notch_z`` so radial
    perturbation derivative is zero (ultra-clean ``< 1e-13`` SE(3) invariance!).
    """
    ca = math.cos(azimuth_rad)
    sa = math.sin(azimuth_rad)
    r_hat = np.array([ca, sa], dtype=np.float64)
    t_hat = np.array([-sa, ca], dtype=np.float64)
    hw = 0.5 * groove_width_mm
    r_in = radius_mm - radial_half_span_mm
    r_out = radius_mm + radial_half_span_mm

    def _pt(r_val: float, t_val: float, z_val: float) -> List[float]:
        xy = r_val * r_hat + t_val * t_hat
        return [float(xy[0]), float(xy[1]), z_val]

    # Outer square rotated to align cleanly with (r_hat, t_hat)
    outer = [
        _pt(-half_extent, -half_extent, plane_z),  # 0
        _pt(+half_extent, -half_extent, plane_z),  # 1
        _pt(+half_extent, +half_extent, plane_z),  # 2
        _pt(-half_extent, +half_extent, plane_z),  # 3
    ]
    # Inner rectangle around groove (6 perimeter vertices + 2 crease vertices)
    inner = [
        _pt(r_in, -hw, plane_z),    # 4
        _pt(r_out, -hw, plane_z),   # 5
        _pt(r_out, +hw, plane_z),   # 6
        _pt(r_in, +hw, plane_z),    # 7
        _pt(r_in, 0.0, notch_z),    # 8 (inner groove end)
        _pt(r_out, 0.0, notch_z),   # 9 (outer groove end; segment 8->9 crosses r=radius_mm at notch_z!)
    ]
    verts = np.array(outer + inner, dtype=np.float64)
    faces = np.array(
        [
            # Surrounding plane (outer 0..3 -> inner 4..7)
            [0, 1, 4],
            [1, 5, 4],
            [1, 2, 5],
            [2, 6, 5],
            [2, 3, 6],
            [3, 7, 6],
            [3, 0, 7],
            [0, 4, 7],
            # V-groove side walls & end triangles
            [4, 5, 9],
            [4, 9, 8],
            [5, 6, 9],
            [6, 7, 8],
            [6, 8, 9],
            [7, 4, 8],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _to_unindexed_stl_soup(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Explode indexed mesh into unindexed STL triangle soup (3 distinct vertex entries per triangle)."""
    soup_v = verts[faces.ravel()].copy()
    soup_f = np.arange(len(soup_v), dtype=np.int64).reshape(-1, 3)
    return soup_v, soup_f


def _default_spec(**overrides: Any) -> CrestalPlatformSpec:
    kw: Dict[str, Any] = dict(
        site_id="IMP-46",
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_coronal_to_apical_lps=(0.0, 0.0, -1.0),
        platform_radius_mm=2.0,
        implant_type="bone_level",
        collar_polished_height_mm=0.0,
    )
    kw.update(overrides)
    return CrestalPlatformSpec(**kw)


def _default_thresholds(**overrides: Any) -> CrestalDepthThresholds:
    kw: Dict[str, Any] = dict(
        min_subcrestal_depth_mm=0.0,
        max_subcrestal_depth_mm=2.5,
        max_crestal_exposure_mm=0.0,
        max_circumferential_slope_delta_mm=1.5,
        min_supracrestal_soft_tissue_mm=2.5,
        max_bone_profiler_overhang_mm=1.8,
    )
    kw.update(overrides)
    return CrestalDepthThresholds(**kw)


def _snapshot_review_graph(g: ReviewGraph) -> Tuple[Dict[str, Tuple[str, int, str]], List[Dict[str, Any]]]:
    arts = {k: (v.state, v.version, v.kind) for k, v in g.a.items()}
    return arts, copy.deepcopy(g.log)


# ---------------------------------------------------------------------------
# Section A: Analytic Flat, Sloped, Notch, Over-Sink, Soft-Tissue & Unknown
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flip_winding", [False, True])
def test_01_flat_crest_bone_level_pass_and_closed_bone_box_ignores_apical_base(flip_winding: bool) -> None:
    # Open flat bone crest at z = +1.0 mm above platform (0,0,0) with coronal = +Z -> +1.0 mm subcrestal!
    v_open, f_open = _make_flat_or_sloped_plane(1.0, flip_winding=flip_winding)
    spec = _default_spec()
    thr = _default_thresholds()
    qc = evaluate_crestal_platform_depth_qc(spec, v_open, f_open, thresholds=thr)

    assert qc.status == "PASS" and qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.n_crest_triangles_hit == 2
    assert qc.perimeter_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.mean_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.max_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.max_crestal_exposure_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.circumferential_slope_delta_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.bone_profiler_overhang_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.mucosa_evaluated is False
    assert qc.supracrestal_soft_tissue_height_mm is None
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True

    # Closed solid mandibular bone block z in [-15.0, +1.0]: ignores inferior jaw base z=-15.0!
    v_box, f_box = _make_closed_box(-8.0, 8.0, -8.0, 8.0, -15.0, 1.0)
    qc_box = evaluate_crestal_platform_depth_qc(spec, v_box, f_box, thresholds=thr)
    assert qc_box.status == "PASS" and qc_box.passed is True
    assert qc_box.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_box.max_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_box.max_crestal_exposure_mm == pytest.approx(0.0, abs=1e-12)

    # Tissue-level implant spec validates cleanly with polished collar metadata.
    spec_tl = _default_spec(implant_type="tissue_level", collar_polished_height_mm=1.8)
    thr_tl = _default_thresholds(min_subcrestal_depth_mm=-2.0, max_crestal_exposure_mm=2.0)
    qc_tl = evaluate_crestal_platform_depth_qc(spec_tl, *_make_flat_or_sloped_plane(-1.8), thresholds=thr_tl)
    assert qc_tl.status == "PASS" and qc_tl.implant_type == "tissue_level"
    assert qc_tl.collar_polished_height_mm == pytest.approx(1.8, abs=1e-12)
    assert qc_tl.min_subcrestal_depth_mm == pytest.approx(-1.8, abs=1e-12)
    assert qc_tl.max_crestal_exposure_mm == pytest.approx(1.8, abs=1e-12)
    assert qc_tl.bone_profiler_overhang_mm == pytest.approx(0.0, abs=1e-12)


def test_02_sloped_ridge_asymmetry_exposure_and_bone_profiling_fail() -> None:
    # 35 deg sloped knife-edge ridge at z_center = 1.0 mm, R = 2.0 mm:
    # min = 1.0 - 2*tan(35°) = -0.400415..., max = 1.0 + 2*tan(35°) = +2.400415...
    # slope_delta = 4*tan(35°) = 2.800830..., exposure = 0.400415..., overhang = 2.400415...
    r = 2.0
    tilt = 35.0
    delta = r * math.tan(math.radians(tilt))
    v_slope, f_slope = _make_flat_or_sloped_plane(1.0, tilt_deg=tilt)
    thr = _default_thresholds(
        min_subcrestal_depth_mm=0.0,
        max_subcrestal_depth_mm=3.0,
        max_crestal_exposure_mm=0.2,
        max_circumferential_slope_delta_mm=1.5,
        max_bone_profiler_overhang_mm=1.8,
    )
    qc = evaluate_crestal_platform_depth_qc(_default_spec(platform_radius_mm=r), v_slope, f_slope, thresholds=thr)

    assert qc.status == "FAIL" and qc.passed is False
    assert qc.min_subcrestal_depth_mm == pytest.approx(1.0 - delta, abs=1e-12)
    assert qc.mean_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc.max_subcrestal_depth_mm == pytest.approx(1.0 + delta, abs=1e-12)
    assert qc.max_crestal_exposure_mm == pytest.approx(delta - 1.0, abs=1e-12)
    assert qc.circumferential_slope_delta_mm == pytest.approx(2.0 * delta, abs=1e-12)
    assert qc.bone_profiler_overhang_mm == pytest.approx(1.0 + delta, abs=1e-12)
    assert qc.failure_reasons == (
        "CRESTAL_EXPOSURE_EXCEEDED",
        "INSUFFICIENT_SUBCRESTAL_DEPTH",
        "SLOPED_RIDGE_ASYMMETRY_EXCEEDED",
        "BONE_PROFILING_REQUIRED",
    )

    # Pure bone-profiling + slope asymmetry failure without exposure (shifted subcrestal to z_center = 1.6 mm):
    v_sub, f_sub = _make_flat_or_sloped_plane(1.6, tilt_deg=30.0)
    d30 = r * math.tan(math.radians(30.0))  # ~1.1547 -> min=0.4453 > 0, max=2.7547, delta=2.3094
    thr_bp = _default_thresholds(
        min_subcrestal_depth_mm=0.0,
        max_subcrestal_depth_mm=3.5,
        max_crestal_exposure_mm=0.0,
        max_circumferential_slope_delta_mm=1.5,
        max_bone_profiler_overhang_mm=2.0,
    )
    qc_bp = evaluate_crestal_platform_depth_qc(_default_spec(platform_radius_mm=r), v_sub, f_sub, thresholds=thr_bp)
    assert qc_bp.status == "FAIL"
    assert qc_bp.max_crestal_exposure_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_bp.bone_profiler_overhang_mm == pytest.approx(1.6 + d30, abs=1e-12)
    assert qc_bp.failure_reasons == ("SLOPED_RIDGE_ASYMMETRY_EXCEEDED", "BONE_PROFILING_REQUIRED")

    # Partial half-circle sloped ridge (x in [0, 10]) -> exact 50% perimeter coverage & exact mean = z0 + (2R/pi)*tan(30°)!
    slope30 = math.tan(math.radians(30.0))
    v_half, f_half = _make_flat_or_sloped_plane(1.0 + 5.0 * slope30, half_extent=5.0, cx=5.0, tilt_deg=30.0)
    qc_half = evaluate_crestal_platform_depth_qc(
        _default_spec(platform_radius_mm=r),
        v_half,
        f_half,
        thresholds=_default_thresholds(max_subcrestal_depth_mm=5.0, max_circumferential_slope_delta_mm=5.0, max_bone_profiler_overhang_mm=5.0),
    )
    assert qc_half.status == "PASS"
    assert qc_half.perimeter_coverage_fraction == pytest.approx(0.5, abs=1e-12)
    assert qc_half.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_half.max_subcrestal_depth_mm == pytest.approx(1.0 + r * slope30, abs=1e-12)
    assert qc_half.mean_subcrestal_depth_mm == pytest.approx(1.0 + (2.0 * r / math.pi) * slope30, abs=1e-12)


def test_03_narrow_0_15mm_buccal_dehiscence_notch_on_platform_rim_fail() -> None:
    # A 0.15 mm wide buccal bone dehiscence notch at irrational azimuth 0.73 rad on platform rim r = 2.0 mm!
    r = 2.0
    theta_irr = 0.73
    nx = r * math.cos(theta_irr)
    ny = r * math.sin(theta_irr)

    # 1. Pyramid tip notch right ON r == R dipping to z = -0.85 mm (0.85 mm collar exposure)
    v_pyr, f_pyr = _make_plane_with_narrow_notch(1.0, nx, ny, -0.85, notch_width_mm=0.15)
    spec = _default_spec(platform_radius_mm=r)
    thr = _default_thresholds(
        min_subcrestal_depth_mm=0.0,
        max_subcrestal_depth_mm=2.5,
        max_crestal_exposure_mm=0.0,
        max_circumferential_slope_delta_mm=1.5,
        max_bone_profiler_overhang_mm=2.0,
    )
    qc_pyr = evaluate_crestal_platform_depth_qc(spec, v_pyr, f_pyr, thresholds=thr)
    assert qc_pyr.status == "FAIL" and qc_pyr.passed is False
    assert qc_pyr.min_subcrestal_depth_mm == pytest.approx(-0.85, abs=1e-12)
    assert qc_pyr.max_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_pyr.max_crestal_exposure_mm == pytest.approx(0.85, abs=1e-12)
    assert qc_pyr.circumferential_slope_delta_mm == pytest.approx(1.85, abs=1e-12)
    assert qc_pyr.failure_reasons == (
        "CRESTAL_EXPOSURE_EXCEEDED",
        "INSUFFICIENT_SUBCRESTAL_DEPTH",
        "SLOPED_RIDGE_ASYMMETRY_EXCEEDED",
    )

    # 2. Radial 0.15 mm V-groove notch crossing r == R at irrational azimuth 1.91 rad -> exact -1.15 mm caught!
    v_vg, f_vg = _make_plane_with_radial_v_groove_notch(1.0, 1.91, r, -1.15, groove_width_mm=0.15)
    qc_vg = evaluate_crestal_platform_depth_qc(spec, v_vg, f_vg, thresholds=thr)
    assert qc_vg.status == "FAIL"
    assert qc_vg.min_subcrestal_depth_mm == pytest.approx(-1.15, abs=1e-12)
    assert qc_vg.max_crestal_exposure_mm == pytest.approx(1.15, abs=1e-12)
    assert "CRESTAL_EXPOSURE_EXCEEDED" in qc_vg.failure_reasons

    # 3. Same 0.15 mm notch placed strictly OFF the platform rim (r = 3.5 > 2.0 or r = 0.2 < 2.0) -> IGNORED -> PASS!
    for off_x, off_y in ((3.5, 0.0), (0.2, 0.0)):
        v_off, f_off = _make_plane_with_narrow_notch(1.0, off_x, off_y, -2.0, notch_width_mm=0.15)
        qc_off = evaluate_crestal_platform_depth_qc(spec, v_off, f_off, thresholds=thr)
        assert qc_off.status == "PASS" and qc_off.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)


def test_04_excessive_subcrestal_over_sink_fail() -> None:
    # Over-sunk 3.75 mm subcrestal flat crest exceeds max_subcrestal_depth_mm=2.5 and max_bone_profiler_overhang_mm=1.8!
    v_deep, f_deep = _make_flat_or_sloped_plane(3.75)
    qc = evaluate_crestal_platform_depth_qc(_default_spec(), v_deep, f_deep, thresholds=_default_thresholds())
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.min_subcrestal_depth_mm == pytest.approx(3.75, abs=1e-12)
    assert qc.max_subcrestal_depth_mm == pytest.approx(3.75, abs=1e-12)
    assert qc.bone_profiler_overhang_mm == pytest.approx(3.75, abs=1e-12)
    assert qc.failure_reasons == ("EXCESSIVE_SUBCRESTAL_DEPTH", "BONE_PROFILING_REQUIRED")

    # Over-sunk with generous bone profiler limit (4.0) isolates EXCESSIVE_SUBCRESTAL_DEPTH cleanly!
    qc_only = evaluate_crestal_platform_depth_qc(
        _default_spec(),
        v_deep,
        f_deep,
        thresholds=_default_thresholds(max_subcrestal_depth_mm=2.5, max_bone_profiler_overhang_mm=4.0),
    )
    assert qc_only.status == "FAIL" and qc_only.failure_reasons == ("EXCESSIVE_SUBCRESTAL_DEPTH",)


def test_05_supracrestal_soft_tissue_mucosa_pass_fail_dimple_closed_and_maxillary() -> None:
    v_bone, f_bone = _make_flat_or_sloped_plane(1.0)
    spec = _default_spec()
    thr = _default_thresholds(min_supracrestal_soft_tissue_mm=3.0)

    # 1. Thick mucosa at z = +3.6 mm -> PASS
    v_m_ok, f_m_ok = _make_flat_or_sloped_plane(3.6)
    qc_ok = evaluate_crestal_platform_depth_qc(
        spec, v_bone, f_bone, thresholds=thr, mucosa_vertices_lps=v_m_ok, mucosa_faces=f_m_ok
    )
    assert qc_ok.status == "PASS" and qc_ok.passed is True
    assert qc_ok.mucosa_evaluated is True and qc_ok.n_mucosa_triangles_hit == 2
    assert qc_ok.supracrestal_soft_tissue_height_mm == pytest.approx(3.6, abs=1e-12)

    # 2. Thin supracrestal mucosa at z = +1.75 mm < 3.0 mm -> FAIL SUPRACRESTAL_TISSUE_INSUFFICIENT
    v_m_thin, f_m_thin = _make_flat_or_sloped_plane(1.75)
    qc_thin = evaluate_crestal_platform_depth_qc(
        spec, v_bone, f_bone, thresholds=thr, mucosa_vertices_lps=v_m_thin, mucosa_faces=f_m_thin
    )
    assert qc_thin.status == "FAIL" and qc_thin.passed is False
    assert qc_thin.supracrestal_soft_tissue_height_mm == pytest.approx(1.75, abs=1e-12)
    assert qc_thin.failure_reasons == ("SUPRACRESTAL_TISSUE_INSUFFICIENT",)

    # 3. Narrow 0.15 mm central mucosal dimple at (0.31, -0.47) dipping to 1.45 mm inside platform disk D_R -> caught!
    v_dimp, f_dimp = _make_plane_with_narrow_notch(4.0, 0.31, -0.47, 1.45, notch_width_mm=0.15)
    qc_dimp = evaluate_crestal_platform_depth_qc(
        spec, v_bone, f_bone, thresholds=thr, mucosa_vertices_lps=v_dimp, mucosa_faces=f_dimp
    )
    assert qc_dimp.status == "FAIL"
    assert qc_dimp.supracrestal_soft_tissue_height_mm == pytest.approx(1.45, abs=1e-12)
    assert qc_dimp.failure_reasons == ("SUPRACRESTAL_TISSUE_INSUFFICIENT",)

    # 4. Closed anatomical gingival slab z in [1.0, 3.2] & closed solid IOS arch z in [-15.0, 3.5]:
    # ignores periosteal underside z=1.0 / apical model base z=-15.0, measures exact oral mucosa 3.2 / 3.5 mm!
    v_mbox, f_mbox = _make_closed_box(-8.0, 8.0, -8.0, 8.0, 1.0, 3.2)
    qc_mbox = evaluate_crestal_platform_depth_qc(
        spec, v_bone, f_bone, thresholds=thr, mucosa_vertices_lps=v_mbox, mucosa_faces=f_mbox
    )
    assert qc_mbox.status == "PASS" and qc_mbox.supracrestal_soft_tissue_height_mm == pytest.approx(3.2, abs=1e-12)

    v_mios, f_mios = _make_closed_box(-8.0, 8.0, -8.0, 8.0, -15.0, 3.5)
    qc_mios = evaluate_crestal_platform_depth_qc(
        spec, v_bone, f_bone, thresholds=thr, mucosa_vertices_lps=v_mios, mucosa_faces=f_mios
    )
    assert qc_mios.status == "PASS" and qc_mios.supracrestal_soft_tissue_height_mm == pytest.approx(3.5, abs=1e-12)

    # 5. Maxillary orientation (axis_coronal_to_apical = +Z -> coronal = -Z):
    # Maxillary closed bone z in [0.0, 15.0], platform at z=+1.0 (1.0 mm subcrestal!), mucosa at z=-2.5 (3.5 mm coronal!)
    spec_max = _default_spec(
        site_id="IMP-16",
        platform_center_lps=(0.0, 0.0, 1.0),
        axis_coronal_to_apical_lps=(0.0, 0.0, 1.0),
    )
    v_max_bone, f_max_bone = _make_closed_box(-8.0, 8.0, -8.0, 8.0, 0.0, 15.0)
    v_max_muc, f_max_muc = _make_flat_or_sloped_plane(-2.5)
    qc_max = evaluate_crestal_platform_depth_qc(
        spec_max, v_max_bone, f_max_bone, thresholds=thr, mucosa_vertices_lps=v_max_muc, mucosa_faces=f_max_muc
    )
    assert qc_max.status == "PASS"
    assert qc_max.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_max.supracrestal_soft_tissue_height_mm == pytest.approx(3.5, abs=1e-12)

    # 6. Provided mucosa mesh that misses platform disk -> fail-closed UNKNOWN (NO_CRESTAL_SURFACE_COVERAGE)!
    v_m_far, f_m_far = _make_flat_or_sloped_plane(3.5, half_extent=3.0, cx=20.0)
    qc_mfar = evaluate_crestal_platform_depth_qc(
        spec, v_bone, f_bone, thresholds=thr, mucosa_vertices_lps=v_m_far, mucosa_faces=f_m_far
    )
    assert qc_mfar.status == "UNKNOWN" and qc_mfar.passed is False
    assert qc_mfar.supracrestal_soft_tissue_height_mm is None
    assert qc_mfar.failure_reasons == ("NO_CRESTAL_SURFACE_COVERAGE",)

    # 7. Providing only one of mucosa_vertices_lps / mucosa_faces -> CrestalDepthQCError!
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(spec, v_bone, f_bone, thresholds=thr, mucosa_vertices_lps=v_m_ok)
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(spec, v_bone, f_bone, thresholds=thr, mucosa_faces=f_m_ok)


def test_06_non_overlapping_and_exterior_tangent_bone_mesh_returns_unknown_fail_closed() -> None:
    spec = _default_spec(platform_radius_mm=2.0)
    thr = _default_thresholds()

    # 1. Completely disjoint bone mesh (x in [16, 24]) -> UNKNOWN
    v_far, f_far = _make_flat_or_sloped_plane(1.0, half_extent=4.0, cx=20.0)
    qc_far = evaluate_crestal_platform_depth_qc(spec, v_far, f_far, thresholds=thr)
    assert qc_far.status == "UNKNOWN" and qc_far.passed is False
    assert qc_far.n_crest_triangles_hit == 0
    assert qc_far.perimeter_coverage_fraction == 0.0
    assert qc_far.min_subcrestal_depth_mm is None
    assert qc_far.mean_subcrestal_depth_mm is None
    assert qc_far.max_subcrestal_depth_mm is None
    assert qc_far.max_crestal_exposure_mm is None
    assert qc_far.circumferential_slope_delta_mm is None
    assert qc_far.bone_profiler_overhang_mm is None
    assert qc_far.failure_reasons == ("NO_CRESTAL_SURFACE_COVERAGE",)

    # 2. Exterior tangent grazing (x in [2.0, 10.0], R = 2.0) stays UNKNOWN across 16 SE(3) 1000 mm poses!
    v_tan, f_tan = _make_flat_or_sloped_plane(1.0, half_extent=4.0, cx=6.0)
    for trial in range(16):
        rot = _random_so3(1330 + trial)
        rng = np.random.default_rng(2330 + trial)
        t_dir = rng.normal(size=3)
        t_shift = (t_dir / np.linalg.norm(t_dir)) * 1000.0
        vt = (rot @ v_tan.T).T + t_shift
        spec_t = dataclasses.replace(
            spec,
            platform_center_lps=tuple(float(x) for x in t_shift),
            axis_coronal_to_apical_lps=tuple(float(x) for x in (rot @ np.array(spec.axis_coronal_to_apical_lps))),
        )
        qc_t = evaluate_crestal_platform_depth_qc(spec_t, vt, f_tan, thresholds=thr)
        assert qc_t.status == "UNKNOWN" and qc_t.n_crest_triangles_hit == 0
        assert qc_t.failure_reasons == ("NO_CRESTAL_SURFACE_COVERAGE",)

    # 3. Non-overlapping bone crest with poisoned mucosa mesh MUST still raise CrestalDepthQCError!
    v_bad_m = np.array([[0.0, 0.0, float("nan")], [1.0, 0.0, 3.0], [0.0, 1.0, 3.0]], dtype=np.float64)
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(
            spec, v_far, f_far, thresholds=thr, mucosa_vertices_lps=v_bad_m, mucosa_faces=[[0, 1, 2]]
        )


# ---------------------------------------------------------------------------
# Section B: 16x SE(3) 1000 mm Invariance + Scale-Aware ULP Boundary Consistency
# ---------------------------------------------------------------------------

def test_07_16x_se3_1000mm_invariance_sloped_notch_closed_and_mucosa() -> None:
    r = 2.0
    spec0 = _default_spec(platform_radius_mm=r)
    thr0 = _default_thresholds(min_supracrestal_soft_tissue_mm=2.5)

    scenarios = [
        ("sloped30", _make_flat_or_sloped_plane(1.0, tilt_deg=30.0), _make_flat_or_sloped_plane(3.5, tilt_deg=15.0)),
        ("notch_pyr_015", _make_plane_with_narrow_notch(1.0, r * math.cos(0.73), r * math.sin(0.73), -0.85, notch_width_mm=0.15), None),
        ("notch_vgroove_015", _make_plane_with_radial_v_groove_notch(1.0, 1.91, r, -1.15, groove_width_mm=0.15), _make_flat_or_sloped_plane(2.1)),
        ("closed_wedge", _make_closed_box(-8.0, 8.0, -8.0, 8.0, -15.0, 1.0, top_tilt_deg=25.0), None),
    ]

    for s_idx, (tag, (vb0, fb0), mucosa_pair) in enumerate(scenarios):
        vm0 = mucosa_pair[0] if mucosa_pair is not None else None
        fm0 = mucosa_pair[1] if mucosa_pair is not None else None
        ref = evaluate_crestal_platform_depth_qc(
            spec0, vb0, fb0, thresholds=thr0, mucosa_vertices_lps=vm0, mucosa_faces=fm0
        )
        p0 = np.array(spec0.platform_center_lps, dtype=np.float64)
        a0 = np.array(spec0.axis_coronal_to_apical_lps, dtype=np.float64)
        rng = np.random.default_rng(13300 + s_idx)

        for trial in range(16):
            rot = _random_so3(13400 + 100 * s_idx + trial)
            t_vec = rng.normal(size=3)
            t_vec = (t_vec / np.linalg.norm(t_vec)) * 1000.0
            vbt = (rot @ vb0.T).T + t_vec
            vmt = ((rot @ vm0.T).T + t_vec) if vm0 is not None else None
            spec_t = dataclasses.replace(
                spec0,
                platform_center_lps=tuple(float(x) for x in (rot @ p0 + t_vec)),
                axis_coronal_to_apical_lps=tuple(float(x) for x in (rot @ a0)),
            )
            qc_t = evaluate_crestal_platform_depth_qc(
                spec_t, vbt, fb0, thresholds=thr0, mucosa_vertices_lps=vmt, mucosa_faces=fm0
            )
            assert qc_t.status == ref.status, f"{tag} trial {trial} status drift"
            assert qc_t.failure_reasons == ref.failure_reasons
            assert abs(qc_t.min_subcrestal_depth_mm - ref.min_subcrestal_depth_mm) < 1e-11
            assert abs(qc_t.mean_subcrestal_depth_mm - ref.mean_subcrestal_depth_mm) < 1e-11
            assert abs(qc_t.max_subcrestal_depth_mm - ref.max_subcrestal_depth_mm) < 1e-11
            assert abs(qc_t.max_crestal_exposure_mm - ref.max_crestal_exposure_mm) < 1e-11
            assert abs(qc_t.circumferential_slope_delta_mm - ref.circumferential_slope_delta_mm) < 1e-11
            assert abs(qc_t.bone_profiler_overhang_mm - ref.bone_profiler_overhang_mm) < 1e-11
            assert abs(qc_t.perimeter_coverage_fraction - ref.perimeter_coverage_fraction) < 1e-11
            if ref.supracrestal_soft_tissue_height_mm is not None:
                assert abs(qc_t.supracrestal_soft_tissue_height_mm - ref.supracrestal_soft_tissue_height_mm) < 1e-11


def test_08_scale_aware_ulp_boundary_consistency_under_se3_and_large_scale() -> None:
    spec0 = _default_spec()

    # 1. Exact lower & upper thresholds stay PASS across 16x SE(3) 1000 mm poses (zero boundary flip!).
    thr_exact = CrestalDepthThresholds(
        min_subcrestal_depth_mm=1.0,
        max_subcrestal_depth_mm=1.0,
        max_crestal_exposure_mm=0.0,
        max_circumferential_slope_delta_mm=0.0,
        min_supracrestal_soft_tissue_mm=3.0,
        max_bone_profiler_overhang_mm=1.0,
    )
    vb0, fb0 = _make_flat_or_sloped_plane(1.0)
    vm0, fm0 = _make_flat_or_sloped_plane(3.0)
    for trial in range(16):
        rot = _random_so3(13800 + trial)
        rng = np.random.default_rng(13900 + trial)
        t_vec = rng.normal(size=3)
        t_vec = (t_vec / np.linalg.norm(t_vec)) * 1000.0
        spec_t = dataclasses.replace(
            spec0,
            platform_center_lps=tuple(float(x) for x in t_vec),
            axis_coronal_to_apical_lps=tuple(float(x) for x in (rot @ np.array(spec0.axis_coronal_to_apical_lps))),
        )
        qc_t = evaluate_crestal_platform_depth_qc(
            spec_t, (rot @ vb0.T).T + t_vec, fb0, thresholds=thr_exact, mucosa_vertices_lps=(rot @ vm0.T).T + t_vec, mucosa_faces=fm0
        )
        assert qc_t.status == "PASS" and qc_t.passed is True and qc_t.failure_reasons == ()

    # 2. Scale-aware ULP tolerance 1e-9 * max(1.0, abs(thr)) at unit scale (thr=1.0 -> 1e-9) & large scale (thr=100.0 -> 1e-7).
    for scale_thr in (1.0, 100.0):
        tol = 1e-9 * max(1.0, abs(scale_thr))
        thr_s = CrestalDepthThresholds(
            min_subcrestal_depth_mm=scale_thr,
            max_subcrestal_depth_mm=scale_thr,
            max_crestal_exposure_mm=0.0,
            max_circumferential_slope_delta_mm=0.0,
            min_supracrestal_soft_tissue_mm=scale_thr,
            max_bone_profiler_overhang_mm=scale_thr,
        )
        # Strictly inside ULP tolerance band (0.5 * tol) -> PASS
        qc_in = evaluate_crestal_platform_depth_qc(
            spec0,
            *_make_flat_or_sloped_plane(scale_thr - 0.5 * tol),
            thresholds=thr_s,
            mucosa_vertices_lps=_make_flat_or_sloped_plane(scale_thr - 0.5 * tol)[0],
            mucosa_faces=_make_flat_or_sloped_plane(scale_thr - 0.5 * tol)[1],
        )
        assert qc_in.status == "PASS" and qc_in.passed is True

        # Strictly outside ULP tolerance band (2.0 * tol) -> FAIL
        qc_out_lo = evaluate_crestal_platform_depth_qc(
            spec0,
            *_make_flat_or_sloped_plane(scale_thr - 2.0 * tol),
            thresholds=thr_s,
            mucosa_vertices_lps=_make_flat_or_sloped_plane(scale_thr - 2.0 * tol)[0],
            mucosa_faces=_make_flat_or_sloped_plane(scale_thr - 2.0 * tol)[1],
        )
        assert qc_out_lo.status == "FAIL"
        assert qc_out_lo.failure_reasons == ("INSUFFICIENT_SUBCRESTAL_DEPTH", "SUPRACRESTAL_TISSUE_INSUFFICIENT")

        qc_out_hi = evaluate_crestal_platform_depth_qc(
            spec0,
            *_make_flat_or_sloped_plane(scale_thr + 2.0 * tol),
            thresholds=thr_s,
        )
        assert qc_out_hi.status == "FAIL"
        assert qc_out_hi.failure_reasons == ("EXCESSIVE_SUBCRESTAL_DEPTH", "BONE_PROFILING_REQUIRED")


# ---------------------------------------------------------------------------
# Section C: 1e200 Axis Norm Safety, Spec/Threshold Validation & Mesh Welding
# ---------------------------------------------------------------------------

def test_09_1e200_axis_norm_safety_and_domain_validation() -> None:
    # 1. Huge 1e200 and tiny 1e-200 axis vectors normalize safely without overflow/underflow!
    spec_big = _default_spec(axis_coronal_to_apical_lps=(0.0, 0.0, -1e200))
    assert spec_big.axis_coronal_to_apical_lps == pytest.approx((0.0, 0.0, -1.0), abs=1e-15)

    spec_diag = _default_spec(axis_coronal_to_apical_lps=(3e200, 4e200, 0.0))
    assert spec_diag.axis_coronal_to_apical_lps == pytest.approx((0.6, 0.8, 0.0), abs=1e-15)

    spec_tiny = _default_spec(axis_coronal_to_apical_lps=(3e-200, -4e-200, 0.0))
    assert spec_tiny.axis_coronal_to_apical_lps == pytest.approx((0.6, -0.8, 0.0), abs=1e-15)

    v, f = _make_flat_or_sloped_plane(1.0)
    qc_big = evaluate_crestal_platform_depth_qc(spec_big, v, f, thresholds=_default_thresholds())
    assert qc_big.status == "PASS" and qc_big.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)

    # 2. Zero hardcoded clinical defaults on CrestalDepthThresholds -> TypeError if omitted!
    with pytest.raises(TypeError):
        CrestalDepthThresholds()  # type: ignore[call-arg]

    # 3. Invalid spec & threshold fields fail closed with CrestalDepthQCError!
    for bad_spec_kw in (
        {"implant_type": "subperiosteal"},
        {"implant_type": _EvilStr("bone_level", "bone_level")},
        {"platform_radius_mm": 0.0},
        {"platform_radius_mm": -1.5},
        {"platform_radius_mm": True},
        {"collar_polished_height_mm": -0.1},
        {"collar_polished_height_mm": _EvilFloat(0.0)},
        {"axis_coronal_to_apical_lps": (0.0, 0.0, 0.0)},
        {"axis_coronal_to_apical_lps": (float("inf"), 0.0, 0.0)},
        {"axis_coronal_to_apical_lps": (float("nan"), 0.0, 0.0)},
        {"axis_coronal_to_apical_lps": (10**400, 0.0, 0.0)},
        {"axis_coronal_to_apical_lps": (True, 0.0, 0.0)},
        {"platform_center_lps": (1e200, 0.0, 0.0)},
        {"platform_center_lps": (10**400, 0.0, 0.0)},
        {"platform_center_lps": (0.0, float("nan"), 0.0)},
        {"site_id": _EvilStr("IMP-46", "PatientName:A")},
    ):
        with pytest.raises(CrestalDepthQCError):
            _default_spec(**bad_spec_kw)

    for bad_thr_kw in (
        {"min_subcrestal_depth_mm": 3.0, "max_subcrestal_depth_mm": 2.0},
        {"max_crestal_exposure_mm": -0.01},
        {"max_circumferential_slope_delta_mm": -0.5},
        {"min_supracrestal_soft_tissue_mm": -1.0},
        {"max_bone_profiler_overhang_mm": -0.1},
        {"max_bone_profiler_overhang_mm": True},
        {"min_subcrestal_depth_mm": _EvilFloat(0.0)},
        {"max_subcrestal_depth_mm": float("inf")},
        {"max_crestal_exposure_mm": 10**400},
    ):
        with pytest.raises(CrestalDepthQCError):
            _default_thresholds(**bad_thr_kw)


def test_10_mesh_welding_topology_self_intersection_and_adversarial_arrays() -> None:
    spec = _default_spec()
    thr = _default_thresholds()

    # 1. Valid unindexed STL triangle soup (duplicated shared vertices) -> welded cleanly -> exact PASS!
    v_box, f_box = _make_closed_box(-8.0, 8.0, -8.0, 8.0, -15.0, 1.0)
    v_soup, f_soup = _to_unindexed_stl_soup(v_box, f_box)
    assert len(v_soup) == 36
    qc_soup = evaluate_crestal_platform_depth_qc(spec, v_soup, f_soup, thresholds=thr)
    assert qc_soup.status == "PASS" and qc_soup.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)

    # 2. STL-soup disguised INVERTED closed box (36 vertices, negative signed volume) -> welded -> REJECTED!
    v_inv, f_inv = _make_closed_box(-8.0, 8.0, -8.0, 8.0, -15.0, 1.0, invert=True)
    v_inv_soup, f_inv_soup = _to_unindexed_stl_soup(v_inv, f_inv)
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(spec, v_inv_soup, f_inv_soup, thresholds=thr)

    # 3. Disguised non-manifold 3-face edge (exact & 1e-13 jittered duplicate vertices) -> welded -> REJECTED!
    for jitter in (0.0, 1e-13):
        v_nm_disg = np.array(
            [
                [0.0, 0.0, 1.0],
                [4.0, 0.0, 1.0],
                [2.0, 4.0, 1.0],
                [2.0, -4.0, 1.0],
                [0.0 + jitter, 0.0, 1.0],
                [4.0 - jitter, 0.0, 1.0],
                [2.0, 0.0, 4.0],
            ],
            dtype=np.float64,
        )
        f_nm_disg = np.array([[0, 1, 2], [1, 0, 3], [4, 5, 6]], dtype=np.int64)
        with pytest.raises(CrestalDepthQCError):
            evaluate_crestal_platform_depth_qc(spec, v_nm_disg, f_nm_disg, thresholds=thr)

    # 4. Disguised duplicate directed half-edge (flipped adjacent face with duplicate edge verts) -> REJECTED!
    v_flip = np.array(
        [[0.0, 0.0, 1.0], [4.0, 0.0, 1.0], [2.0, 4.0, 1.0], [0.0, 0.0, 1.0], [4.0, 0.0, 1.0], [2.0, -4.0, 1.0]],
        dtype=np.float64,
    )
    f_flip = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(spec, v_flip, f_flip, thresholds=thr)

    # 5. Coincident vertices collapsing a triangle to zero area -> REJECTED (never silently dropped)!
    v_col = np.array(
        [[-5.0, -5.0, 1.0], [5.0, -5.0, 1.0], [5.0, 5.0, 1.0], [-5.0, 5.0, 1.0], [-5.0, -5.0, 1.0]],
        dtype=np.float64,
    )
    f_col = np.array([[0, 1, 2], [0, 2, 3], [0, 4, 1]], dtype=np.int64)
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(spec, v_col, f_col, thresholds=thr)

    # 6. Per-component negative signed volume masked by big positive closed box -> REJECTED!
    v_big, f_big = _make_closed_box(20.0, 30.0, 20.0, 30.0, -10.0, 1.0, invert=False)
    v_sml, f_sml = _make_closed_box(-3.0, 3.0, -3.0, 3.0, -4.0, 1.0, invert=True)
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(
            spec, np.vstack([v_big, v_sml]), np.vstack([f_big, f_sml + len(v_big)]), thresholds=thr
        )

    # 7. Self-intersecting closed funnel box AND self-intersecting open X-crossed sheets -> REJECTED!
    v_funnel = np.array(
        [
            [-5.0, -5.0, -4.0],
            [5.0, -5.0, -4.0],
            [5.0, 5.0, -4.0],
            [-5.0, 5.0, -4.0],
            [-5.0, -5.0, 1.0],
            [5.0, -5.0, 1.0],
            [5.0, 5.0, 1.0],
            [-5.0, 5.0, 1.0],
            [0.0, 0.0, -8.0],  # top center pierces below bottom z=-4.0!
        ],
        dtype=np.float64,
    )
    f_funnel = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(spec, v_funnel, f_funnel, thresholds=thr)

    v_x1, f_x1 = _make_flat_or_sloped_plane(1.0, tilt_deg=30.0)
    v_x2, f_x2 = _make_flat_or_sloped_plane(1.0, tilt_deg=-30.0)
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(
            spec, np.vstack([v_x1, v_x2]), np.vstack([f_x1, f_x2 + len(v_x1)]), thresholds=thr
        )

    # 8. NaN, Inf, 1e200, 10**400, uint64(2**63), bool, EvilFloat, EvilInt, infinite generator -> REJECTED!
    v_ok, f_ok = _make_flat_or_sloped_plane(1.0)

    def _inf_gen():
        while True:
            yield [0.0, 0.0, 1.0]

    v_nan = v_ok.copy()
    v_nan[0, 2] = float("nan")
    v_inf = v_ok.copy()
    v_inf[1, 0] = float("inf")
    v_huge = v_ok.copy()
    v_huge[0, 0] = 1e200
    f_obj_huge = np.empty((1, 3), dtype=object)
    f_obj_huge[0, 0], f_obj_huge[0, 1], f_obj_huge[0, 2] = 0, 1, 10**400

    for bv, bf in (
        (v_nan, f_ok),
        (v_inf, f_ok),
        (v_huge, f_ok),
        (v_ok.astype(bool), f_ok),
        ([[True, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], [[0, 1, 2]]),
        ([[_EvilFloat(0.0), 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], [[0, 1, 2]]),
        ([[10**400, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], [[0, 1, 2]]),
        (_inf_gen(), [[0, 1, 2]]),
        (v_ok, [[0, 1, True]]),
        (v_ok, [[0, 1, _EvilInt(2)]]),
        (v_ok, [[0, 1, 10**400]]),
        (v_ok, f_obj_huge),
        (v_ok, np.array([[0, 1, 2**63]], dtype=np.uint64)),
        (v_ok, np.array([[-1, 1, 2]], dtype=np.int64)),
        (v_ok, np.array([[0, 1, 1]], dtype=np.int64)),
        (np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]]), np.array([[0, 1, 2]])),
        (np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)),
    ):
        with pytest.raises(CrestalDepthQCError):
            evaluate_crestal_platform_depth_qc(spec, bv, bf, thresholds=thr)


# ---------------------------------------------------------------------------
# Section D: Forgery, EvilStr, @property, Subclass & Monkeypatch Rejection
# ---------------------------------------------------------------------------

def test_11_forged_pass_evilstr_property_subclass_and_monkeypatch_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qc_pass = evaluate_crestal_platform_depth_qc(
        _default_spec(), *_make_flat_or_sloped_plane(1.0), thresholds=_default_thresholds()
    )
    qc_fail = evaluate_crestal_platform_depth_qc(
        _default_spec(), *_make_flat_or_sloped_plane(-0.8), thresholds=_default_thresholds()
    )
    assert qc_pass.status == "PASS" and qc_fail.status == "FAIL"

    # 1. Direct dataclass forgeries -> CrestalDepthQCError
    for overrides in (
        {"status": "FAIL", "passed": False, "failure_reasons": ("CRESTAL_EXPOSURE_EXCEEDED",)},
        {"evidence_tier": "CLINICAL"},
        {"review_mode": "approved"},
        {"requires_doctor_confirmation": False},
        {"implant_type": "custom"},
        {"axis_coronal_to_apical_lps": (0.0, 0.0, 2.0)},
        {"axis_coronal_to_apical_lps": (1e200, 0.0, 0.0)},
        {"min_subcrestal_depth_mm": 1.2, "mean_subcrestal_depth_mm": 1.0},
        {"max_crestal_exposure_mm": 0.5},
        {"circumferential_slope_delta_mm": 0.5},
        {"bone_profiler_overhang_mm": 0.5},
        {"perimeter_coverage_fraction": 1.05},
        {"failure_reasons": ("INVENTED_CODE",)},
        {"status": _EvilStr("PASS", "PASS")},
    ):
        with pytest.raises(CrestalDepthQCError):
            dataclasses.replace(qc_pass, **overrides)

    with pytest.raises(CrestalDepthQCError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())

    # 2. Subclass & @property descriptor shadowing rejected by BOTH .validate() AND diagnostics!
    class _PropSubQC(CrestalPlatformDepthQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

        def validate(self) -> None:
            pass

    prop_sub = object.__new__(_PropSubQC)
    prop_sub.__dict__.update(qc_fail.__dict__)
    with pytest.raises(CrestalDepthQCError):
        CrestalPlatformDepthQC.validate(prop_sub)
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([prop_sub])

    # 3. EvilStr key in __dict__ and shadowed validate attr -> rejected!
    qc_evil_k = copy.copy(qc_pass)
    d = object.__getattribute__(qc_evil_k, "__dict__")
    val_st = d.pop("status")
    d[_EvilStr("status", "status")] = val_st
    with pytest.raises(CrestalDepthQCError):
        CrestalPlatformDepthQC.validate(qc_evil_k)
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([qc_evil_k])

    qc_shadow = copy.copy(qc_fail)
    object.__setattr__(qc_shadow, "validate", lambda: None)
    object.__setattr__(qc_shadow, "status", "PASS")
    object.__setattr__(qc_shadow, "passed", True)
    object.__setattr__(qc_shadow, "failure_reasons", ())
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([qc_shadow])

    # 4. Monkeypatch BOTH CrestalPlatformDepthQC.validate AND CrestalDepthThresholds.validate to no-ops:
    # crestal_platform_depth_diagnostics MUST STILL catch every forgery!
    monkeypatch.setattr(CrestalPlatformDepthQC, "validate", lambda self: None)
    monkeypatch.setattr(CrestalDepthThresholds, "validate", lambda self: None)

    for mutations in (
        {"status": "PASS", "passed": True, "failure_reasons": ()},
        {"review_mode": "approved"},
        {"evidence_tier": "CLINICAL"},
        {"requires_doctor_confirmation": False},
        {"axis_coronal_to_apical_lps": (1e200, 0.0, 0.0)},
        {"max_crestal_exposure_mm": 0.0},
        {"circumferential_slope_delta_mm": 0.9},
        {"bone_profiler_overhang_mm": 9.9},
        {"min_subcrestal_depth_mm": 2.0, "mean_subcrestal_depth_mm": 1.0, "max_subcrestal_depth_mm": 2.0},
    ):
        forged = copy.copy(qc_fail)
        for k, v in mutations.items():
            object.__setattr__(forged, k, v)
        with pytest.raises(CrestalDepthStepError):
            crestal_platform_depth_diagnostics([forged])


# ---------------------------------------------------------------------------
# Section E: PHI / DICOM PS3.15 / Vietnamese / F06 Zero-Echo & Clean Allowlist
# ---------------------------------------------------------------------------

def test_12_phi_dicom_f06_zero_echo_and_clean_vietnamese_allowlist() -> None:
    v, f = _make_flat_or_sloped_plane(1.0)
    qc_clean = evaluate_crestal_platform_depth_qc(_default_spec(), v, f, thresholds=_default_thresholds())

    attacks = sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS) + [
        "PatientName:NguyenVanA",
        "PatientID=12345",
        "OtherPatientNames=SYN",
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "ReferringPhysicianName=DrX",
        "D.O.B=20000101",
        "M.R.N=88991",
        "C.C.C.D=012345",
        "S.D.T=0912345",
        "123-45-6789",
        "123/45/6789",
        "(415) 555-1234",
        "1,2,3,4,5,6,7,8,9",
        "user@clinic.vn",
        "Be\u0323nh nha\u0302n: Tran A",
        "Số điện thoại",
        unicodedata.normalize("NFD", "Số điện thoại"),
        "Địa chỉ",
        unicodedata.normalize("NFD", "Địa chỉ"),
        "\u0420atientName",
        "pa\u03c4ient_id",
        "H\u03bfu\u03b7sfield",
        "850g\u03bd",
        "850\u0261v",
        "\u05012",
        "HU:850",
        "H_U",
        "GV_850",
        "D2",
        "D5",
        "D/2",
        "D__2",
        "Misch_D2",
        "Lekholm-Zarb",
        "d.e.n.s.i.t.y",
        "mật độ xương 850",
        "mat do xuong",
        "C:\\Patients\\Nguyen\\scan.dcm",
        "IMP\u202e46",
        "IMP\u200b46",
    ]
    assert len(attacks) >= 85
    for atk in attacks:
        with pytest.raises(CrestalDepthQCError) as exc_s:
            _default_spec(site_id=atk)
        assert atk not in str(exc_s.value) and exc_s.value.__cause__ is None

        with pytest.raises(CrestalDepthQCError) as exc_c:
            evaluate_crestal_platform_depth_qc(_default_spec(), v, f, thresholds=_default_thresholds(), case_id=atk)
        assert atk not in str(exc_c.value) and exc_c.value.__cause__ is None

        with pytest.raises(CrestalDepthStepError) as exc_d:
            crestal_platform_depth_diagnostics([qc_clean], case_tag=atk)
        assert atk not in str(exc_d.value) and exc_d.value.__cause__ is None

    clean_allowlist = [
        "IMP-46",
        "CRD-46",
        "Site-11.A",
        "QUAD-1",
        "QUAD_1",
        "ID_1",
        "CAD_2",
        "SITE_ID_4",
        "MOD_1",
        "END_4",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
    ]
    for cid in clean_allowlist:
        qc_ok = evaluate_crestal_platform_depth_qc(
            _default_spec(site_id=cid), v, f, thresholds=_default_thresholds(), case_id=cid
        )
        assert qc_ok.status == "PASS" and qc_ok.site_id == cid and qc_ok.case_id == cid
        diag = crestal_platform_depth_diagnostics([qc_ok], case_tag=cid)
        assert diag["overall_status"] == "PASS" and diag["case_tag"] == cid and diag["phi_free"] is True
        json.dumps(diag, allow_nan=False)


# ---------------------------------------------------------------------------
# Section F: Diagnostics Aggregation, Duplicate Rejection & ReviewGraph Immutability
# ---------------------------------------------------------------------------

def test_13_diagnostics_aggregation_duplicate_site_enum_and_review_graph_immutability() -> None:
    assert CRESTAL_DEPTH_FAILURE_REASONS == frozenset(
        {
            "CRESTAL_EXPOSURE_EXCEEDED",
            "INSUFFICIENT_SUBCRESTAL_DEPTH",
            "EXCESSIVE_SUBCRESTAL_DEPTH",
            "SLOPED_RIDGE_ASYMMETRY_EXCEEDED",
            "BONE_PROFILING_REQUIRED",
            "SUPRACRESTAL_TISSUE_INSUFFICIENT",
            "MESH_TOPOLOGY_INVALID",
            "NO_CRESTAL_SURFACE_COVERAGE",
        }
    )
    assert VALID_IMPLANT_TYPES == frozenset({"bone_level", "tissue_level"})

    g = ReviewGraph()
    g.add(Artifact(id="seg", kind="segmentation"))
    g.add(Artifact(id="plan", kind="implant_plan", depends_on=["seg"]))
    snap_before = _snapshot_review_graph(g)

    # 1. Empty list -> UNKNOWN fail-closed
    d_empty = crestal_platform_depth_diagnostics([], case_tag="SYNTH-EMPTY", review_graph=g)
    assert d_empty["overall_status"] == "UNKNOWN" and d_empty["passed"] is False
    assert d_empty["blocking_reasons"] == ["NO_CRESTAL_SURFACE_COVERAGE"]
    assert d_empty["evidence_tier"] == "ESTIMATED"
    assert d_empty["review_mode"] == "draft_ai"
    assert d_empty["requires_doctor_confirmation"] is True
    assert d_empty["phi_free"] is True
    json.dumps(d_empty, allow_nan=False)

    # 2. Multi-site PASS, UNKNOWN, FAIL aggregation + MESH_TOPOLOGY_INVALID explicit QC record
    thr = _default_thresholds()
    q_p1 = evaluate_crestal_platform_depth_qc(_default_spec(site_id="IMP-46"), *_make_flat_or_sloped_plane(1.0), thresholds=thr)
    q_p2 = evaluate_crestal_platform_depth_qc(_default_spec(site_id="IMP-36"), *_make_flat_or_sloped_plane(1.5), thresholds=thr)
    q_unk = evaluate_crestal_platform_depth_qc(
        _default_spec(site_id="IMP-45"), *_make_flat_or_sloped_plane(1.0, cx=25.0), thresholds=thr
    )
    q_fail = evaluate_crestal_platform_depth_qc(_default_spec(site_id="IMP-35"), *_make_flat_or_sloped_plane(-0.7), thresholds=thr)
    q_topo = CrestalPlatformDepthQC(
        case_id="CRD-46",
        site_id="IMP-14",
        implant_type="bone_level",
        collar_polished_height_mm=0.0,
        platform_center_lps=(0.0, 0.0, 0.0),
        axis_coronal_to_apical_lps=(0.0, 0.0, -1.0),
        platform_radius_mm=2.0,
        thresholds=thr,
        n_crest_triangles_hit=0,
        perimeter_coverage_fraction=0.0,
        min_subcrestal_depth_mm=None,
        mean_subcrestal_depth_mm=None,
        max_subcrestal_depth_mm=None,
        max_crestal_exposure_mm=None,
        circumferential_slope_delta_mm=None,
        bone_profiler_overhang_mm=None,
        mucosa_evaluated=False,
        n_mucosa_triangles_hit=0,
        supracrestal_soft_tissue_height_mm=None,
        status="FAIL",
        passed=False,
        failure_reasons=("MESH_TOPOLOGY_INVALID",),
    )

    d_pass = crestal_platform_depth_diagnostics([q_p1, q_p2], case_tag="QUAD-1", review_graph=g)
    assert d_pass["overall_status"] == "PASS" and d_pass["passed"] is True and d_pass["n_passed"] == 2
    assert d_pass["min_subcrestal_depth_mm_overall"] == pytest.approx(1.0, abs=1e-12)
    assert d_pass["max_subcrestal_depth_mm_overall"] == pytest.approx(1.5, abs=1e-12)
    json.dumps(d_pass, allow_nan=False)

    d_unk = crestal_platform_depth_diagnostics((q_p1, q_unk), case_tag="QUAD-1", review_graph=g)
    assert d_unk["overall_status"] == "UNKNOWN" and d_unk["n_unknown"] == 1

    d_fail = crestal_platform_depth_diagnostics([q_p1, q_unk, q_fail, q_topo], case_tag="QUAD-1", review_graph=g)
    assert d_fail["overall_status"] == "FAIL" and d_fail["n_failed"] == 2
    assert "CRESTAL_EXPOSURE_EXCEEDED" in d_fail["blocking_reasons"]
    assert "MESH_TOPOLOGY_INVALID" in d_fail["blocking_reasons"]
    json.dumps(d_fail, allow_nan=False)

    # 3. Duplicate site_id, non-list/tuple containers, and invalid review_graph rejected!
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([q_p1, q_p1])
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics(collections.UserList([q_p1]))  # type: ignore[arg-type]
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([q_p1], review_graph={"fake": True})

    # ReviewGraph 100% immutable!
    assert _snapshot_review_graph(g) == snap_before


# ---------------------------------------------------------------------------
# Section G: Real Anonymized Demo Bundles (`real_lower` & `real_upper`)
# ---------------------------------------------------------------------------

def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "seg.npz").is_file() and (cand / "real_upper" / "seg.npz").is_file():
            return cand
    return None


def _extract_alveolar_crest_open_shell(
    bone_mask: np.ndarray,
    aff: np.ndarray,
    *,
    coronal_is_positive_z: bool,
    stride: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a clean manifold open alveolar bone-crest heightfield shell in CBCT_LPS from binary bone mask."""
    sub = bone_mask[:, ::stride, ::stride]
    nz_k, nz_j, nz_i = np.nonzero(sub)
    assert len(nz_k) > 0
    nj, ni = sub.shape[1], sub.shape[2]
    k_grid = np.full((nj, ni), -1, dtype=np.int64)
    k_increases_with_z = float(aff[2, 2]) >= 0.0
    take_max_k = coronal_is_positive_z == k_increases_with_z
    order = np.argsort(nz_k) if take_max_k else np.argsort(nz_k)[::-1]
    k_grid[nz_j[order], nz_i[order]] = nz_k[order]

    valid = k_grid >= 0
    v_idx_map = np.full((nj, ni), -1, dtype=np.int64)
    vj, vi = np.nonzero(valid)
    vk = k_grid[vj, vi]
    ijk = np.column_stack((vi * stride, vj * stride, vk)).astype(np.float64)
    verts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
    v_idx_map[vj, vi] = np.arange(len(verts), dtype=np.int64)

    faces_list: List[Tuple[int, int, int]] = []
    for jj in range(nj - 1):
        for ii in range(ni - 1):
            a = int(v_idx_map[jj, ii])
            b = int(v_idx_map[jj, ii + 1])
            c = int(v_idx_map[jj + 1, ii + 1])
            d = int(v_idx_map[jj + 1, ii])
            if a >= 0 and b >= 0 and c >= 0 and d >= 0:
                faces_list.append((a, b, c))
                faces_list.append((a, c, d))
    return verts, np.asarray(faces_list, dtype=np.int64)


def test_14_real_lower_and_real_upper_crestal_depth_smoke_and_se3() -> None:
    bundles_dir = _find_demo_bundles_dir()
    if bundles_dir is None:
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    from ivn.guide_pipeline import occlusal_axis

    g = ReviewGraph()
    g.add(Artifact(id="real_crest_seg", kind="segmentation"))
    snap_before = _snapshot_review_graph(g)

    thr = CrestalDepthThresholds(
        min_subcrestal_depth_mm=-2.0,
        max_subcrestal_depth_mm=6.0,
        max_crestal_exposure_mm=2.0,
        max_circumferential_slope_delta_mm=6.0,
        min_supracrestal_soft_tissue_mm=2.0,
        max_bone_profiler_overhang_mm=6.0,
    )

    for case_key, bone_key, teeth_key, jaw, site_id in (
        ("real_lower", "mandible", "lower_teeth", "lower", "Site-46"),
        ("real_upper", "maxilla_skull", "upper_teeth", "upper", "Site-16"),
    ):
        cdir = bundles_dir / case_key
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        with np.load(cdir / "arrays.npz", allow_pickle=False) as az:
            aff = np.asarray(az["volume_affine_lps"], dtype=np.float64)
        with np.load(cdir / "seg.npz", allow_pickle=False) as sz:
            bone_mask = np.asarray(sz[f"mask__{bone_key}"], dtype=bool)
            teeth_mask = np.asarray(sz[f"mask__{teeth_key}"], dtype=bool)

        tk, tj, ti = np.nonzero(teeth_mask)
        step = max(1, len(tk) // 5000)
        ijk_t = np.column_stack((ti[::step], tj[::step], tk[::step])).astype(np.float64)
        pts_t = (aff[:3, :3] @ ijk_t.T).T + aff[:3, 3]
        occ_ax = occlusal_axis(pts_t, jaw)
        apical_ax = -occ_ax  # coronal -> apical

        crest_v, crest_f = _extract_alveolar_crest_open_shell(
            bone_mask, aff, coronal_is_positive_z=(jaw == "lower"), stride=4
        )
        assert len(crest_f) > 50

        # Pick a dense interior alveolar ridge crest vertex directly beneath the posterior teeth arch.
        from scipy.spatial import cKDTree

        t_med = np.median(pts_t, axis=0)
        right_teeth = pts_t[pts_t[:, 0] < t_med[0] - 4.0]
        tooth_ref = right_teeth[len(right_teeth) // 2] if len(right_teeth) > 0 else t_med
        d2_xy = np.sum((crest_v[:, :2] - tooth_ref[None, :2]) ** 2, axis=1)
        near_idx = np.flatnonzero(d2_xy <= 100.0)
        if len(near_idx) == 0:
            anchor = crest_v[int(np.argmin(d2_xy))]
        else:
            tree = cKDTree(crest_v[:, :2])
            counts = tree.query_ball_point(crest_v[near_idx, :2], r=3.0, return_length=True)
            anchor = crest_v[int(near_idx[int(np.argmax(counts))])]
        plat_lps = tuple(float(x) for x in (anchor + 1.0 * apical_ax))

        # Offset coronal open mucosal envelope 3.0 mm coronal to the extracted bone crest surface.
        muc_v = crest_v + 3.0 * occ_ax[None, :]

        spec = CrestalPlatformSpec(
            site_id=site_id,
            platform_center_lps=plat_lps,
            axis_coronal_to_apical_lps=tuple(float(x) for x in apical_ax),
            platform_radius_mm=2.0,
            implant_type="bone_level",
            collar_polished_height_mm=0.0,
        )
        qc = evaluate_crestal_platform_depth_qc(
            spec,
            crest_v,
            crest_f,
            thresholds=thr,
            mucosa_vertices_lps=muc_v,
            mucosa_faces=crest_f,
            case_id=meta["case_id"],
        )
        assert qc.n_crest_triangles_hit > 0
        assert qc.perimeter_coverage_fraction > 0.0
        assert qc.min_subcrestal_depth_mm is not None and qc.max_subcrestal_depth_mm is not None
        assert qc.min_subcrestal_depth_mm <= qc.mean_subcrestal_depth_mm <= qc.max_subcrestal_depth_mm
        assert qc.supracrestal_soft_tissue_height_mm is not None

        # SE(3) 1000 mm invariance on real alveolar bone crest + mucosa mesh!
        rot = _random_so3(1331 if jaw == "lower" else 1332)
        t_shift = np.array([600.0, -700.0, 387.2983346207417], dtype=np.float64)
        spec_se3 = dataclasses.replace(
            spec,
            platform_center_lps=tuple(float(x) for x in (rot @ np.array(plat_lps) + t_shift)),
            axis_coronal_to_apical_lps=tuple(float(x) for x in (rot @ apical_ax)),
        )
        qc_se3 = evaluate_crestal_platform_depth_qc(
            spec_se3,
            (rot @ crest_v.T).T + t_shift,
            crest_f,
            thresholds=thr,
            mucosa_vertices_lps=(rot @ muc_v.T).T + t_shift,
            mucosa_faces=crest_f,
            case_id=meta["case_id"],
        )
        assert qc_se3.status == qc.status
        assert qc_se3.failure_reasons == qc.failure_reasons
        assert abs(qc_se3.min_subcrestal_depth_mm - qc.min_subcrestal_depth_mm) < 1e-11
        assert abs(qc_se3.max_subcrestal_depth_mm - qc.max_subcrestal_depth_mm) < 1e-11
        assert abs(qc_se3.supracrestal_soft_tissue_height_mm - qc.supracrestal_soft_tissue_height_mm) < 1e-11

        diag = crestal_platform_depth_diagnostics([qc], case_tag=meta["case_id"], review_graph=g)
        assert diag["overall_status"] == qc.status
        assert diag["evidence_tier"] == "ESTIMATED" and diag["review_mode"] == "draft_ai"
        assert diag["requires_doctor_confirmation"] is True and diag["phi_free"] is True
        json.dumps(diag, allow_nan=False)

    assert _snapshot_review_graph(g) == snap_before


# ---------------------------------------------------------------------------
# Section H: Vertical/Near-Vertical Walls, Tiny-Radius Tangent & Evil Subtypes
# ---------------------------------------------------------------------------

def _make_wall_quad(u_half: float, v0: float, dv: float, h_lo: float, h_hi: float) -> Tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-u_half, v0, h_lo],
            [u_half, v0, h_lo],
            [u_half, v0 + dv, h_hi],
            [-u_half, v0 + dv, h_hi],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return verts, faces


def test_15_vertical_near_vertical_walls_tiny_radius_tangent_and_evil_subtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _default_spec(platform_radius_mm=2.0)
    thr = _default_thresholds(min_supracrestal_soft_tissue_mm=2.5)

    # 1. Pure vertical & near-vertical (dv=1e-13, 1e-10) bone crest walls caught across 16x SE(3) 1000 mm!
    for dv in (0.0, 1e-13, 1e-10):
        v_w, f_w = _make_wall_quad(10.0, 0.0, dv, -1.25, 2.25)
        qc_w = evaluate_crestal_platform_depth_qc(spec, v_w, f_w, thresholds=thr)
        assert qc_w.status == "FAIL" and qc_w.min_subcrestal_depth_mm == pytest.approx(-1.25, abs=1e-10)
        assert qc_w.max_subcrestal_depth_mm == pytest.approx(2.25, abs=1e-10)
        assert "CRESTAL_EXPOSURE_EXCEEDED" in qc_w.failure_reasons
        assert "BONE_PROFILING_REQUIRED" in qc_w.failure_reasons

        for trial in range(16):
            rot = _random_so3(15100 + trial)
            rng = np.random.default_rng(15200 + trial)
            t_vec = rng.normal(size=3)
            t_vec = (t_vec / np.linalg.norm(t_vec)) * 1000.0
            spec_t = dataclasses.replace(
                spec,
                platform_center_lps=tuple(float(x) for x in t_vec),
                axis_coronal_to_apical_lps=tuple(float(x) for x in (rot @ np.array(spec.axis_coronal_to_apical_lps))),
            )
            qc_t = evaluate_crestal_platform_depth_qc(spec_t, (rot @ v_w.T).T + t_vec, f_w, thresholds=thr)
            assert qc_t.status == "FAIL"
            assert qc_t.min_subcrestal_depth_mm == pytest.approx(-1.25, abs=1e-9)
            assert qc_t.max_subcrestal_depth_mm == pytest.approx(2.25, abs=1e-9)

    # 2. Pure & near-vertical mucosa wall (h=1.2..4.0) inside disk -> caught as SUPRACRESTAL_TISSUE_INSUFFICIENT!
    v_b, f_b = _make_flat_or_sloped_plane(1.0)
    for dv in (0.0, 1e-13):
        v_mw, f_mw = _make_wall_quad(10.0, 0.0, dv, 1.2, 4.0)
        qc_mw = evaluate_crestal_platform_depth_qc(
            spec, v_b, f_b, thresholds=thr, mucosa_vertices_lps=v_mw, mucosa_faces=f_mw
        )
        assert qc_mw.status == "FAIL"
        assert qc_mw.supracrestal_soft_tissue_height_mm == pytest.approx(1.2, abs=1e-10)
        assert qc_mw.failure_reasons == ("SUPRACRESTAL_TISSUE_INSUFFICIENT",)

    # 3. Tiny radius R=0.2 mm exterior tangent plane stays UNKNOWN across 32x SE(3) 1000 mm poses (strict convexity)!
    spec_tiny = _default_spec(platform_radius_mm=0.2)
    v_tan_tiny, f_tan_tiny = _make_flat_or_sloped_plane(1.0, half_extent=4.0, cx=4.2)  # x in [0.2, 8.2]
    for trial in range(32):
        rot = _random_so3(15300 + trial)
        rng = np.random.default_rng(15400 + trial)
        t_vec = rng.normal(size=3)
        t_vec = (t_vec / np.linalg.norm(t_vec)) * 1000.0
        spec_t = dataclasses.replace(
            spec_tiny,
            platform_center_lps=tuple(float(x) for x in t_vec),
            axis_coronal_to_apical_lps=tuple(float(x) for x in (rot @ np.array(spec_tiny.axis_coronal_to_apical_lps))),
        )
        qc_t = evaluate_crestal_platform_depth_qc(spec_t, (rot @ v_tan_tiny.T).T + t_vec, f_tan_tiny, thresholds=thr)
        assert qc_t.status == "UNKNOWN" and qc_t.n_crest_triangles_hit == 0

    # 4. Under monkeypatched .validate, EvilFloat / EvilInt injected in qc or thresholds STILL blocked by diagnostics!
    qc_ok = evaluate_crestal_platform_depth_qc(spec, v_b, f_b, thresholds=thr)
    monkeypatch.setattr(CrestalPlatformDepthQC, "validate", lambda self: None)
    monkeypatch.setattr(CrestalDepthThresholds, "validate", lambda self: None)

    forged_ef = copy.copy(qc_ok)
    object.__setattr__(forged_ef, "min_subcrestal_depth_mm", _EvilFloat(1.0))
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([forged_ef])

    forged_ei = copy.copy(qc_ok)
    object.__setattr__(forged_ei, "n_crest_triangles_hit", _EvilInt(2))
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([forged_ei])

    forged_thr = copy.copy(thr)
    object.__setattr__(forged_thr, "max_bone_profiler_overhang_mm", _EvilFloat(1.8))
    forged_qc_thr = copy.copy(qc_ok)
    object.__setattr__(forged_qc_thr, "thresholds", forged_thr)
    with pytest.raises(CrestalDepthStepError):
        crestal_platform_depth_diagnostics([forged_qc_thr])


# ---------------------------------------------------------------------------
# Section I: AUDIT-V2133 R2 Mandatory Regression Proof (P1-1..P1-4, P2-1, P3-1)
# ---------------------------------------------------------------------------

def _make_c_shaped_closed_ridge(z_top: float, z_bot: float = -12.0) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight genus-0 positive-volume C-shaped ridge with intact top crest + lingual undercut basal flare."""
    poly_xz = [
        (-5.0, z_bot),
        (5.0, z_bot),
        (5.0, z_top),
        (-5.0, z_top),
        (-5.0, z_top - 0.8),
        (1.0, z_top - 3.5),
        (-5.0, z_top - 6.0),
    ]
    n = len(poly_xz)
    y0, y1 = -8.0, 8.0
    verts = [[x, y0, z] for x, z in poly_xz] + [[x, y1, z] for x, z in poly_xz]
    faces: List[List[int]] = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, n + i, n + j])
        faces.append([i, n + j, j])
    for a, b, c in ((2, 3, 4), (2, 4, 5), (1, 2, 5), (0, 1, 5), (0, 5, 6)):
        faces.append([a, b, c])
        faces.append([n + a, n + c, n + b])
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def test_16_audit_v2133_r2_closures(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _default_spec(platform_radius_mm=2.0)
    thr = _default_thresholds(min_supracrestal_soft_tissue_mm=3.0)
    v_b1, f_b1 = _make_flat_or_sloped_plane(1.0)

    # P1-1: Watertight solid IOS arch [-15, +3.5], gingival slab [+1.0, +3.5], C-shaped closed mucosa,
    # maxillary closed gingival slab [-2.5, 0.0], and closed solid mucosa with 0.10 mm dimple -> exact oral height!
    v_ios, f_ios = _make_closed_box(-8.0, 8.0, -8.0, 8.0, -15.0, 3.5)
    qc_ios = evaluate_crestal_platform_depth_qc(spec, v_b1, f_b1, thresholds=thr, mucosa_vertices_lps=v_ios, mucosa_faces=f_ios)
    assert qc_ios.status == "PASS" and qc_ios.supracrestal_soft_tissue_height_mm == pytest.approx(3.5, abs=1e-12)

    v_slab, f_slab = _make_closed_box(-8.0, 8.0, -8.0, 8.0, 1.0, 3.5)
    qc_slab = evaluate_crestal_platform_depth_qc(spec, v_b1, f_b1, thresholds=thr, mucosa_vertices_lps=v_slab, mucosa_faces=f_slab)
    assert qc_slab.status == "PASS" and qc_slab.supracrestal_soft_tissue_height_mm == pytest.approx(3.5, abs=1e-12)

    v_cmuc, f_cmuc = _make_c_shaped_closed_ridge(z_top=3.5, z_bot=-12.0)
    qc_cmuc = evaluate_crestal_platform_depth_qc(spec, v_b1, f_b1, thresholds=thr, mucosa_vertices_lps=v_cmuc, mucosa_faces=f_cmuc)
    assert qc_cmuc.status == "PASS" and qc_cmuc.supracrestal_soft_tissue_height_mm == pytest.approx(3.5, abs=1e-12)

    spec_max = _default_spec(site_id="IMP-16", platform_center_lps=(0.0, 0.0, 1.0), axis_coronal_to_apical_lps=(0.0, 0.0, 1.0))
    v_max_b, f_max_b = _make_closed_box(-8.0, 8.0, -8.0, 8.0, 0.0, 15.0)
    v_max_mslab, f_max_mslab = _make_closed_box(-8.0, 8.0, -8.0, 8.0, -2.5, 0.0)
    qc_max_m = evaluate_crestal_platform_depth_qc(
        spec_max, v_max_b, f_max_b, thresholds=thr, mucosa_vertices_lps=v_max_mslab, mucosa_faces=f_max_mslab
    )
    assert qc_max_m.status == "PASS" and qc_max_m.supracrestal_soft_tissue_height_mm == pytest.approx(3.5, abs=1e-12)

    # P1-2: Exact 1D upper-envelope occlusion on C-shaped closed mandible, stacked closed boxes,
    # and overlapping open sheets (360°@1.0 + 180°@2.0 -> exact mean 1.500000, NOT 1.333333!), plus SE(3) 1000 mm!
    v_cbone, f_cbone = _make_c_shaped_closed_ridge(z_top=1.0, z_bot=-12.0)
    qc_cb = evaluate_crestal_platform_depth_qc(spec, v_cbone, f_cbone, thresholds=thr, mucosa_vertices_lps=v_cmuc, mucosa_faces=f_cmuc)
    assert qc_cb.status == "PASS" and qc_cb.passed is True
    assert qc_cb.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_cb.mean_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_cb.max_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_cb.max_crestal_exposure_mm == pytest.approx(0.0, abs=1e-12)
    assert qc_cb.supracrestal_soft_tissue_height_mm == pytest.approx(3.5, abs=1e-12)

    rot = _random_so3(16133)
    t_shift = np.array([580.0, -640.0, 503.9841267341661], dtype=np.float64)
    spec_se3 = dataclasses.replace(
        spec,
        platform_center_lps=tuple(float(x) for x in t_shift),
        axis_coronal_to_apical_lps=tuple(float(x) for x in (rot @ np.array(spec.axis_coronal_to_apical_lps))),
    )
    qc_cb_se3 = evaluate_crestal_platform_depth_qc(
        spec_se3, (rot @ v_cbone.T).T + t_shift, f_cbone, thresholds=thr, mucosa_vertices_lps=(rot @ v_cmuc.T).T + t_shift, mucosa_faces=f_cmuc
    )
    assert qc_cb_se3.status == "PASS"
    assert abs(qc_cb_se3.min_subcrestal_depth_mm - 1.0) < 1e-11
    assert abs(qc_cb_se3.mean_subcrestal_depth_mm - 1.0) < 1e-11
    assert abs(qc_cb_se3.supracrestal_soft_tissue_height_mm - 3.5) < 1e-11

    v_lo, f_lo = _make_closed_box(-8.0, 8.0, -8.0, 8.0, -15.0, -5.0)
    v_hi, f_hi = _make_closed_box(-8.0, 8.0, -8.0, 8.0, -1.0, 1.0)
    qc_stack = evaluate_crestal_platform_depth_qc(
        spec, np.vstack([v_lo, v_hi]), np.vstack([f_lo, f_hi + len(v_lo)]), thresholds=thr
    )
    assert qc_stack.status == "PASS" and qc_stack.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_stack.mean_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)

    v_p1, f_p1 = _make_flat_or_sloped_plane(1.0, half_extent=8.0)
    v_p2, f_p2 = _make_flat_or_sloped_plane(2.0, half_extent=4.0, cx=4.0)
    qc_ov = evaluate_crestal_platform_depth_qc(
        spec,
        np.vstack([v_p1, v_p2]),
        np.vstack([f_p1, f_p2 + len(v_p1)]),
        thresholds=_default_thresholds(max_bone_profiler_overhang_mm=3.0),
    )
    assert qc_ov.status == "PASS" and qc_ov.perimeter_coverage_fraction == pytest.approx(1.0, abs=1e-12)
    assert qc_ov.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
    assert qc_ov.max_subcrestal_depth_mm == pytest.approx(2.0, abs=1e-12)
    assert qc_ov.mean_subcrestal_depth_mm == pytest.approx(1.5, abs=1e-12)

    # Partial upper roof over lower exposed buccal shelf -> exposed shelf still caught accurately!
    v_m_lo, f_m_lo = _make_flat_or_sloped_plane(1.4, half_extent=8.0)
    v_m_hi, f_m_hi = _make_flat_or_sloped_plane(4.0, half_extent=4.0, cx=4.0)
    qc_m_part = evaluate_crestal_platform_depth_qc(
        spec,
        v_b1,
        f_b1,
        thresholds=thr,
        mucosa_vertices_lps=np.vstack([v_m_lo, v_m_hi]),
        mucosa_faces=np.vstack([f_m_lo, f_m_hi + len(v_m_lo)]),
    )
    assert qc_m_part.status == "FAIL" and qc_m_part.supracrestal_soft_tissue_height_mm == pytest.approx(1.4, abs=1e-12)

    # P1-3: Zero dead zone across near-vertical wall steepnesses (including dv=1.2e-9..2.5e-9 & micro-step)!
    for dv in (0.0, 1e-13, 1e-11, 1e-10, 1.2e-9, 1.5e-9, 1.8e-9, 2.5e-9, 1e-8, 1e-6):
        v_w, f_w = _make_wall_quad(10.0, 0.0, dv, -0.8, 0.2)
        qc_w = evaluate_crestal_platform_depth_qc(spec, v_w, f_w, thresholds=thr)
        assert qc_w.status == "FAIL" and qc_w.n_crest_triangles_hit > 0, f"dead zone at dv={dv}"
        assert qc_w.min_subcrestal_depth_mm == pytest.approx(-0.8, abs=1e-9)
        assert qc_w.max_subcrestal_depth_mm == pytest.approx(0.2, abs=1e-9)
    v_micro, f_micro = _make_wall_quad(10.0, 0.0, 1e-11, -0.805, -0.800)
    qc_micro = evaluate_crestal_platform_depth_qc(spec, v_micro, f_micro, thresholds=thr)
    assert qc_micro.status == "FAIL" and qc_micro.min_subcrestal_depth_mm == pytest.approx(-0.805, abs=1e-9)

    # P1-4: Canonical NFC/NFD & compatibility NFKC fullwidth duplicate site_id rejected (0 echo)!
    sid_nfc = unicodedata.normalize("NFC", "hồ_1")
    sid_nfd = unicodedata.normalize("NFD", "hồ_1")
    qc_nfc = evaluate_crestal_platform_depth_qc(_default_spec(site_id=sid_nfc), v_b1, f_b1, thresholds=thr)
    qc_nfd = evaluate_crestal_platform_depth_qc(_default_spec(site_id=sid_nfd), v_b1, f_b1, thresholds=thr)
    with pytest.raises(CrestalDepthStepError) as exc_dup1:
        crestal_platform_depth_diagnostics([qc_nfc, qc_nfd])
    assert sid_nfc not in str(exc_dup1.value) and sid_nfd not in str(exc_dup1.value)

    qc_ascii = evaluate_crestal_platform_depth_qc(_default_spec(site_id="IMP-46"), v_b1, f_b1, thresholds=thr)
    # V2-105 hardened guard rejects the fullwidth compatibility twin IMMEDIATELY at spec construction
    # (FORBIDDEN_UNICODE_CATEGORY, zero echo) before any multi-site duplicate check can be reached.
    with pytest.raises(CrestalDepthQCError) as exc_fw:
        _default_spec(site_id="ＩＭＰ－４６")
    assert "FORBIDDEN_UNICODE_CATEGORY" in str(exc_fw.value)
    assert "IMP-46" not in str(exc_fw.value) and "ＩＭＰ－４６" not in str(exc_fw.value)
    # Guard-clean case/dash twins (NFC vs NFD above; ASCII vs same ASCII) still hit the duplicate path.
    with pytest.raises(CrestalDepthStepError) as exc_dup2:
        crestal_platform_depth_diagnostics([qc_ascii, qc_ascii])
    assert "IMP-46" not in str(exc_dup2.value)

    # P2-1: Monkeypatching CrestalDepthThresholds.validate & CrestalPlatformSpec.validate STILL fails closed!
    monkeypatch.setattr(CrestalDepthThresholds, "validate", lambda self: None)
    monkeypatch.setattr(CrestalPlatformSpec, "validate", lambda self: None)
    bad_thr = copy.copy(thr)
    object.__setattr__(bad_thr, "min_subcrestal_depth_mm", 99.0)
    object.__setattr__(bad_thr, "max_subcrestal_depth_mm", 1.0)
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(spec, v_b1, f_b1, thresholds=bad_thr)
    bad_spec = copy.copy(spec)
    object.__setattr__(bad_spec, "site_id", "PatientName:NguyenVanA")
    with pytest.raises(CrestalDepthQCError):
        evaluate_crestal_platform_depth_qc(bad_spec, v_b1, f_b1, thresholds=thr)
    forged_qc_bt = copy.copy(qc_ascii)
    object.__setattr__(forged_qc_bt, "thresholds", bad_thr)
    with pytest.raises(CrestalDepthQCError):
        CrestalPlatformDepthQC.validate(forged_qc_bt)

    # P3-1: Ultra-tiny positive radii (5e-10, 1e-10) preserve positive inner_margin & return exact PASS!
    v_m36, f_m36 = _make_flat_or_sloped_plane(3.6)
    for tiny_r in (5e-10, 1e-10):
        qc_tr = evaluate_crestal_platform_depth_qc(
            _default_spec(platform_radius_mm=tiny_r),
            v_b1,
            f_b1,
            thresholds=thr,
            mucosa_vertices_lps=v_m36,
            mucosa_faces=f_m36,
        )
        assert qc_tr.status == "PASS" and qc_tr.n_crest_triangles_hit > 0
        assert qc_tr.min_subcrestal_depth_mm == pytest.approx(1.0, abs=1e-12)
        assert qc_tr.supracrestal_soft_tissue_height_mm == pytest.approx(3.6, abs=1e-12)


