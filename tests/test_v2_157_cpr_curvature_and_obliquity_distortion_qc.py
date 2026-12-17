"""V2-157 (BSP-M3-07): Comprehensive tests for Panoramic / Cross-Sectional CPR
Arch-Curve Curvature Caustic Fold-Over & Oblique Ridge-Width Projection Distortion QC.
"""
from __future__ import annotations

import ast
from collections import UserList
import copy
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import unicodedata
from typing import Any, List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(_SLICER_PKG))

import ivn
import ivn.cpr_distortion_qc as cpr_qc_mod
import ivn.phi_f06_guard as phi_guard_mod
from ivn.cpr_distortion_qc import (
    CPR_DISTORTION_FAILURE_REASONS,
    CPR_DISTORTION_FAILURE_REASON_SET,
    CprArchCurveSpec,
    CprDistortionQC,
    CprDistortionQCError,
    CprDistortionThresholds,
    CprSliceSiteCheckSpec,
    CprSliceSiteResult,
    evaluate_cpr_distortion_qc,
)
from ivn.review import Artifact, ReviewGraph
import ImplantVNLib
import ImplantVNLib.logic.cpr_distortion_step as cpr_step_mod
from ImplantVNLib.logic.cpr_distortion_step import (
    CprDistortionStepError,
    cpr_distortion_diagnostics,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _default_thresholds(**overrides: Any) -> CprDistortionThresholds:
    params: dict[str, Any] = {
        "min_caustic_safety_ratio": 1.25,
        "max_arch_kink_angle_deg": 25.0,
        "max_out_of_plane_deviation_mm": 1.5,
        "max_slice_obliquity_deg": 15.0,
        "max_width_exaggeration_pct": 5.0,
        "max_segment_length_ratio": 2.0,
        "min_total_arch_length_mm": 30.0,
    }
    params.update(overrides)
    return CprDistortionThresholds(**params)


def _circular_arch_points(
    radius_mm: float = 20.0,
    n_points: int = 17,
    start_deg: float = 0.0,
    end_deg: float = 180.0,
    z_offset: float = 0.0,
) -> Tuple[Tuple[float, float, float], ...]:
    pts: List[Tuple[float, float, float]] = []
    for i in range(n_points):
        frac = float(i) / float(n_points - 1)
        ang = math.radians(start_deg + frac * (end_deg - start_deg))
        pts.append((radius_mm * math.cos(ang), radius_mm * math.sin(ang), z_offset))
    return tuple(pts)


def _se3_transform_point(
    pt: Tuple[float, float, float],
    rot: np.ndarray,
    trans: np.ndarray,
) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _se3_transform_vec(
    vec: Tuple[float, float, float],
    rot: np.ndarray,
) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _deterministic_so3(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    diag_sign = np.sign(np.diag(r))
    diag_sign[diag_sign == 0.0] = 1.0
    q = q * diag_sign
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    raw_t = rng.normal(size=3)
    raw_t = raw_t / np.linalg.norm(raw_t) * 1000.0
    return q, raw_t


class EvilStr(str):
    pass


class EvilFloat(float):
    pass


class EvilInt(int):
    pass


class EvilList(list):
    pass


# ---------------------------------------------------------------------------
# 1. Isolation, Python 3.9 AST, zero re imports, zero defaults, zero branding
# ---------------------------------------------------------------------------


def test_01_isolation_ast39_zero_re_and_zero_hardcoded_defaults() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(cpr_qc_mod.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(cpr_step_mod.__file__).resolve().is_relative_to(_REPO_ROOT)

    prod_files = [
        _REPO_ROOT / "ivn" / "cpr_distortion_qc.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "cpr_distortion_step.py",
    ]
    for path in prod_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        # Must use from __future__ import annotations
        has_future_ann = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(alias.name == "annotations" for alias in n.names)
            for n in tree.body[:10]
        )
        assert has_future_ann, f"Missing future annotations in {path}"

        # ZERO `re` imports in production modules (canonical ivn.phi_f06_guard reuse!)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "re", f"Forbidden re import in {path}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re", f"Forbidden from re import in {path}"

        # ZERO legacy ortho branding
        low = src.lower()
        for legacy_tok in ("orth" + "ovn", "brac" + "ket", "ceph" + "alo"):
            assert legacy_tok not in low

    # Zero hardcoded clinical defaults on dataclasses & evaluator
    with pytest.raises(TypeError):
        CprArchCurveSpec()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        CprSliceSiteCheckSpec()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        CprDistortionThresholds()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        CprDistortionThresholds(min_caustic_safety_ratio=1.2)  # type: ignore[call-arg]

    curve = CprArchCurveSpec(
        curve_id="ARCH_01",
        control_points_lps=_circular_arch_points(20.0, 17),
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=10.0,
        slice_thickness_mm=1.0,
    )
    with pytest.raises(TypeError):
        evaluate_cpr_distortion_qc(curve)  # type: ignore[call-arg]

    # Exact closed 8-code failure enum
    assert CPR_DISTORTION_FAILURE_REASONS == (
        "ARCH_CURVE_SELF_INTERSECTS",
        "CAUSTIC_SLICE_FOLDOVER_RISK",
        "ARCH_KINK_ANGLE_EXCEEDED",
        "ARCH_OUT_OF_PLANE_WAVINESS_EXCEEDED",
        "SLICE_OBLIQUITY_EXCEEDED",
        "RIDGE_WIDTH_EXAGGERATION_EXCEEDED",
        "SEGMENT_SAMPLING_NONUNIFORM",
        "ARCH_LENGTH_INSUFFICIENT",
    )
    assert CPR_DISTORTION_FAILURE_REASON_SET == frozenset(CPR_DISTORTION_FAILURE_REASONS)


# ---------------------------------------------------------------------------
# 2. Analytical Smooth Circular, Parabolic & Straight Arches -> PASS
# ---------------------------------------------------------------------------


def test_02_smooth_circular_arch_exact_menger_radius_and_zero_obliquity_pass() -> None:
    pts = _circular_arch_points(radius_mm=20.0, n_points=17, start_deg=0.0, end_deg=180.0)
    curve = CprArchCurveSpec(
        curve_id="MAND_CIRC_R20",
        control_points_lps=pts,
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=10.0,
        slice_thickness_mm=1.0,
    )
    # Site 1 directly on interior vertex (0, 20, 0) where analytic tangent is (-1, 0, 0).
    # Site 2 at midpoint of segment 3 (angles 33.75 deg -> 45.0 deg, mid=39.375 deg).
    mid_ang = math.radians(39.375)
    p3, p4 = pts[3], pts[4]
    mid_pt = (0.5 * (p3[0] + p4[0]), 0.5 * (p3[1] + p4[1]), 0.0)
    mid_tan = (-math.sin(mid_ang), math.cos(mid_ang), 0.0)
    sites = (
        CprSliceSiteCheckSpec(
            site_id="SITE_ANT_31",
            site_point_lps=(0.0, 20.0, 0.0),
            local_ridge_tangent_lps=(-1.0, 0.0, 0.0),
            measured_buccolingual_width_mm=6.2,
        ),
        CprSliceSiteCheckSpec(
            site_id="SITE_PRE_44",
            site_point_lps=mid_pt,
            local_ridge_tangent_lps=mid_tan,
            measured_buccolingual_width_mm=5.8,
        ),
    )
    qc = evaluate_cpr_distortion_qc(
        curve,
        site_checks=sites,
        thresholds=_default_thresholds(),
        case_id="CASE_SMOOTH_R20",
    )

    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.curve_self_intersects is False
    assert qc.min_radius_of_curvature_mm == pytest.approx(20.0, rel=1e-12, abs=1e-12)
    assert qc.caustic_safety_ratio == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert qc.max_arch_kink_angle_deg == pytest.approx(11.25, rel=1e-12, abs=1e-12)
    assert qc.max_out_of_plane_deviation_mm == pytest.approx(0.0, abs=1e-13)
    assert qc.max_slice_obliquity_deg == pytest.approx(0.0, abs=1e-12)
    assert qc.max_width_exaggeration_pct == pytest.approx(0.0, abs=1e-12)
    assert qc.worst_true_corrected_width_mm == pytest.approx(5.8, rel=1e-12)
    assert qc.segment_length_ratio == pytest.approx(1.0, rel=1e-12)
    expected_len = 16.0 * (2.0 * 20.0 * math.sin(math.radians(5.625)))
    assert qc.total_arch_length_mm == pytest.approx(expected_len, rel=1e-12)
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True

    diag = cpr_distortion_diagnostics(qc, case_tag="SMOOTH_MAND")
    assert diag["status"] == "PASS"
    assert diag["passed"] is True
    assert diag["failure_reasons"] == []
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["summary"]["min_radius_of_curvature_mm"] == pytest.approx(20.0, rel=1e-12)
    json.dumps(diag, allow_nan=False)


def test_03_smooth_parabolic_arch_and_straight_collinear_arch_pass() -> None:
    # Parabolic dental arch y = 25 - 0.02 * x^2 -> analytic vertex R(0) = 1 / (2*0.02) = 25.0 mm.
    xs = np.linspace(-20.0, 20.0, 21)
    pts_parab = tuple((float(x), float(25.0 - 0.02 * x * x), 0.0) for x in xs)
    curve_parab = CprArchCurveSpec(
        curve_id="PARAB_ARCH",
        control_points_lps=pts_parab,
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=10.0,
        slice_thickness_mm=0.5,
    )
    qc_p = evaluate_cpr_distortion_qc(
        curve_parab,
        thresholds=_default_thresholds(max_segment_length_ratio=2.5),
    )
    assert qc_p.status == "PASS"
    # Discrete Menger radius at vertex is very close to analytic R(0)=25.0 mm.
    assert qc_p.min_radius_of_curvature_mm is not None
    assert abs(qc_p.min_radius_of_curvature_mm - 25.0) < 0.2
    assert qc_p.caustic_safety_ratio is not None and qc_p.caustic_safety_ratio > 2.4

    # Straight collinear arch (kappa = 0 everywhere -> no caustic fold-over; JSON-safe None).
    pts_line = tuple((float(i * 10.0), 0.0, 0.0) for i in range(6))
    curve_line = CprArchCurveSpec(
        curve_id="STRAIGHT_ARCH",
        control_points_lps=pts_line,
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=15.0,
        slice_thickness_mm=1.0,
    )
    qc_l = evaluate_cpr_distortion_qc(curve_line, thresholds=_default_thresholds())
    assert qc_l.status == "PASS"
    assert qc_l.min_radius_of_curvature_mm is None
    assert qc_l.caustic_safety_ratio is None
    assert qc_l.max_slice_obliquity_deg is None
    assert qc_l.max_width_exaggeration_pct is None
    assert qc_l.worst_true_corrected_width_mm is None
    diag_l = cpr_distortion_diagnostics(qc_l, case_tag="LINE_TEST")
    assert diag_l["status"] == "PASS"
    json.dumps(diag_l, allow_nan=False)


# ---------------------------------------------------------------------------
# 3. Every Failure Mode (All 8 Closed Enum Codes)
# ---------------------------------------------------------------------------


def test_04_caustic_hairpin_and_exact_r_equals_half_slab_fail() -> None:
    # Tight anterior hairpin bend: R_min = 8.0 mm < half_slab = 10.0 mm -> CAUSTIC_SLICE_FOLDOVER_RISK
    pts_tight = _circular_arch_points(radius_mm=8.0, n_points=25, start_deg=0.0, end_deg=240.0)
    curve_tight = CprArchCurveSpec(
        curve_id="HAIRPIN_R8",
        control_points_lps=pts_tight,
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=10.0,
        slice_thickness_mm=1.0,
    )
    qc_tight = evaluate_cpr_distortion_qc(
        curve_tight,
        thresholds=_default_thresholds(min_total_arch_length_mm=20.0),
    )
    assert qc_tight.status == "FAIL"
    assert qc_tight.passed is False
    assert qc_tight.min_radius_of_curvature_mm == pytest.approx(8.0, rel=1e-12)
    assert qc_tight.caustic_safety_ratio == pytest.approx(0.8, rel=1e-12)
    assert qc_tight.failure_reasons == ("CAUSTIC_SLICE_FOLDOVER_RISK",)

    # Exact physical caustic singularity: R_min == half_slab == 10.0 mm even with min_caustic_safety_ratio == 1.0 -> FAIL!
    pts_eq = _circular_arch_points(radius_mm=10.0, n_points=25, start_deg=0.0, end_deg=220.0)
    curve_eq = CprArchCurveSpec(
        curve_id="CAUSTIC_EXACT_EQ",
        control_points_lps=pts_eq,
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=10.0,
        slice_thickness_mm=1.0,
    )
    qc_eq = evaluate_cpr_distortion_qc(
        curve_eq,
        thresholds=_default_thresholds(min_caustic_safety_ratio=1.0, min_total_arch_length_mm=20.0),
    )
    assert qc_eq.status == "FAIL"
    assert "CAUSTIC_SLICE_FOLDOVER_RISK" in qc_eq.failure_reasons


def test_05_self_intersecting_figure8_closed_loop_and_foldback_fail() -> None:
    # Figure-8 crossing arch spline -> ARCH_CURVE_SELF_INTERSECTS
    fig8_pts = (
        (-20.0, -10.0, 0.0),
        (-5.0, 10.0, 0.0),
        (10.0, 10.0, 0.0),
        (15.0, -10.0, 0.0),
        (-10.0, 0.0, 0.0),
        (-25.0, 12.0, 0.0),
    )
    qc_fig8 = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="FIG8",
            control_points_lps=fig8_pts,
            superior_axis_lps=(0.0, 0.0, 1.0),
            half_slab_width_mm=2.0,
            slice_thickness_mm=1.0,
        ),
        thresholds=_default_thresholds(
            max_arch_kink_angle_deg=170.0,
            max_segment_length_ratio=5.0,
        ),
    )
    assert qc_fig8.status == "FAIL"
    assert qc_fig8.curve_self_intersects is True
    assert "ARCH_CURVE_SELF_INTERSECTS" in qc_fig8.failure_reasons

    # Closed loop where last endpoint touches first endpoint -> ARCH_CURVE_SELF_INTERSECTS
    loop_pts = (
        (0.0, 0.0, 0.0),
        (20.0, 0.0, 0.0),
        (20.0, 20.0, 0.0),
        (0.0, 20.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    qc_loop = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="CLOSED_LOOP",
            control_points_lps=loop_pts,
            superior_axis_lps=(0.0, 0.0, 1.0),
            half_slab_width_mm=2.0,
            slice_thickness_mm=1.0,
        ),
        thresholds=_default_thresholds(max_arch_kink_angle_deg=120.0),
    )
    assert qc_loop.curve_self_intersects is True
    assert "ARCH_CURVE_SELF_INTERSECTS" in qc_loop.failure_reasons

    # Collinear overlapping non-adjacent segment & T-junction touch -> ARCH_CURVE_SELF_INTERSECTS
    collinear_pts = (
        (0.0, 0.0, 0.0),
        (20.0, 0.0, 0.0),
        (20.0, 8.0, 0.0),
        (10.0, 8.0, 0.0),
        (10.0, 0.0, 0.0),
        (5.0, 0.0, 0.0),
    )
    qc_coll = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("COLL_OVERLAP", collinear_pts, (0.0, 0.0, 1.0), 2.0, 1.0),
        thresholds=_default_thresholds(max_arch_kink_angle_deg=120.0, max_segment_length_ratio=5.0),
    )
    assert qc_coll.curve_self_intersects is True
    assert "ARCH_CURVE_SELF_INTERSECTS" in qc_coll.failure_reasons

    tjunc_pts = (
        (0.0, 0.0, 0.0),
        (20.0, 0.0, 0.0),
        (20.0, 10.0, 0.0),
        (10.0, 10.0, 0.0),
        (10.0, 0.0, 0.0),
    )
    qc_tj = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("T_JUNCTION", tjunc_pts, (0.0, 0.0, 1.0), 2.0, 1.0),
        thresholds=_default_thresholds(max_arch_kink_angle_deg=120.0, max_segment_length_ratio=3.0),
    )
    assert qc_tj.curve_self_intersects is True
    assert "ARCH_CURVE_SELF_INTERSECTS" in qc_tj.failure_reasons

    # 180-degree adjacent fold-back -> self-intersection + caustic (R=0) + 180-deg kink
    fold_pts = (
        (0.0, 0.0, 0.0),
        (20.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    qc_fold = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="FOLDBACK_180",
            control_points_lps=fold_pts,
            superior_axis_lps=(0.0, 0.0, 1.0),
            half_slab_width_mm=5.0,
            slice_thickness_mm=1.0,
        ),
        thresholds=_default_thresholds(max_arch_kink_angle_deg=150.0),
    )
    assert qc_fold.status == "FAIL"
    assert qc_fold.curve_self_intersects is True
    assert qc_fold.min_radius_of_curvature_mm == 0.0
    assert qc_fold.caustic_safety_ratio == 0.0
    assert qc_fold.max_arch_kink_angle_deg == pytest.approx(180.0, abs=1e-12)
    assert qc_fold.failure_reasons == (
        "ARCH_CURVE_SELF_INTERSECTS",
        "CAUSTIC_SLICE_FOLDOVER_RISK",
        "ARCH_KINK_ANGLE_EXCEEDED",
    )


def test_06_kink_waviness_oblique_30deg_and_90deg_nonuniform_and_short_arch_fail() -> None:
    # 1. Sharp 45-deg kink -> ARCH_KINK_ANGLE_EXCEEDED
    kink_pts = (
        (-20.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (20.0 * math.cos(math.radians(45.0)), 20.0 * math.sin(math.radians(45.0)), 0.0),
    )
    qc_kink = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="KINK_45",
            control_points_lps=kink_pts,
            superior_axis_lps=(0.0, 0.0, 1.0),
            half_slab_width_mm=5.0,
            slice_thickness_mm=1.0,
        ),
        thresholds=_default_thresholds(max_arch_kink_angle_deg=25.0),
    )
    assert qc_kink.max_arch_kink_angle_deg == pytest.approx(45.0, rel=1e-12)
    assert qc_kink.failure_reasons == ("ARCH_KINK_ANGLE_EXCEEDED",)

    # 2. Vertically wavy arch (+/- 3.5 mm) -> ARCH_OUT_OF_PLANE_WAVINESS_EXCEEDED
    base_pts = _circular_arch_points(20.0, 17)
    wavy_pts = tuple(
        (x, y, 3.5 if i % 2 == 0 else -3.5)
        for i, (x, y, _) in enumerate(base_pts)
    )
    qc_wave = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="WAVY_Z",
            control_points_lps=wavy_pts,
            superior_axis_lps=(0.0, 0.0, 1.0),
            half_slab_width_mm=10.0,
            slice_thickness_mm=1.0,
        ),
        thresholds=_default_thresholds(max_out_of_plane_deviation_mm=1.5),
    )
    assert qc_wave.max_out_of_plane_deviation_mm > 3.2
    assert qc_wave.failure_reasons == ("ARCH_OUT_OF_PLANE_WAVINESS_EXCEEDED",)

    # 3. 30-deg oblique cross-section exaggerating ~5.2 mm ridge to 6.0 mm -> 15.47% exaggeration!
    smooth_curve = CprArchCurveSpec(
        curve_id="OBLIQUE_30_CURVE",
        control_points_lps=base_pts,
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=10.0,
        slice_thickness_mm=1.0,
    )
    theta30 = math.radians(30.0)
    oblique_site = CprSliceSiteCheckSpec(
        site_id="SITE_46_OBLIQ",
        site_point_lps=(0.0, 20.0, 0.0),
        local_ridge_tangent_lps=(-math.cos(theta30), math.sin(theta30), 0.0),
        measured_buccolingual_width_mm=6.0,
    )
    qc_obliq = evaluate_cpr_distortion_qc(
        smooth_curve,
        site_checks=(oblique_site,),
        thresholds=_default_thresholds(max_slice_obliquity_deg=15.0, max_width_exaggeration_pct=5.0),
    )
    expected_exag = (1.0 / math.cos(theta30) - 1.0) * 100.0  # 15.470053837925152%
    expected_true_w = 6.0 * math.cos(theta30)  # 5.196152422706632 mm
    assert qc_obliq.status == "FAIL"
    assert qc_obliq.max_slice_obliquity_deg == pytest.approx(30.0, rel=1e-12)
    assert qc_obliq.max_width_exaggeration_pct == pytest.approx(expected_exag, rel=1e-12)
    assert qc_obliq.worst_true_corrected_width_mm == pytest.approx(expected_true_w, rel=1e-12)
    assert qc_obliq.failure_reasons == (
        "SLICE_OBLIQUITY_EXCEEDED",
        "RIDGE_WIDTH_EXAGGERATION_EXCEEDED",
    )

    # Antiparallel ridge tangent (-v) and 3D out-of-plane 30 deg tilt must both give exact 30 deg obliquity!
    oblique_anti = CprSliceSiteCheckSpec(
        site_id="SITE_46_ANTI",
        site_point_lps=(0.0, 20.0, 0.0),
        local_ridge_tangent_lps=(math.cos(theta30), -math.sin(theta30), 0.0),
        measured_buccolingual_width_mm=6.0,
    )
    qc_anti = evaluate_cpr_distortion_qc(
        smooth_curve,
        site_checks=(oblique_anti,),
        thresholds=_default_thresholds(),
    )
    assert qc_anti.max_slice_obliquity_deg == pytest.approx(30.0, rel=1e-12)

    oblique_3d = CprSliceSiteCheckSpec(
        site_id="SITE_46_3DTILT",
        site_point_lps=(0.0, 20.0, 0.0),
        local_ridge_tangent_lps=(-math.cos(theta30), 0.0, math.sin(theta30)),
        measured_buccolingual_width_mm=6.0,
    )
    qc_3d = evaluate_cpr_distortion_qc(
        smooth_curve,
        site_checks=(oblique_3d,),
        thresholds=_default_thresholds(),
    )
    assert qc_3d.max_slice_obliquity_deg == pytest.approx(30.0, rel=1e-12)
    assert qc_3d.max_width_exaggeration_pct == pytest.approx(expected_exag, rel=1e-12)

    # 90-deg perpendicular ridge tangent -> singular exaggeration (None, JSON-safe, FAIL closed!)
    perp_site = CprSliceSiteCheckSpec(
        site_id="SITE_90DEG",
        site_point_lps=(0.0, 20.0, 0.0),
        local_ridge_tangent_lps=(0.0, 1.0, 0.0),
        measured_buccolingual_width_mm=6.0,
    )
    qc_90 = evaluate_cpr_distortion_qc(
        smooth_curve,
        site_checks=(perp_site,),
        thresholds=_default_thresholds(),
    )
    assert qc_90.status == "FAIL"
    assert qc_90.max_slice_obliquity_deg == pytest.approx(90.0, rel=1e-12)
    assert qc_90.max_width_exaggeration_pct is None
    assert qc_90.worst_true_corrected_width_mm == 0.0
    assert qc_90.failure_reasons == (
        "SLICE_OBLIQUITY_EXCEEDED",
        "RIDGE_WIDTH_EXAGGERATION_EXCEEDED",
    )
    diag_90 = cpr_distortion_diagnostics(qc_90, case_tag="PERP_90")
    assert diag_90["summary"]["max_width_exaggeration_pct"] is None
    json.dumps(diag_90, allow_nan=False)

    # 4. Nonuniform segment sampling -> SEGMENT_SAMPLING_NONUNIFORM
    nonunif_pts = (
        (0.0, 0.0, 0.0),
        (5.0, 0.0, 0.0),
        (25.0, 0.0, 0.0),
        (45.0, 0.0, 0.0),
    )
    qc_nonunif = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="NONUNIF",
            control_points_lps=nonunif_pts,
            superior_axis_lps=(0.0, 0.0, 1.0),
            half_slab_width_mm=5.0,
            slice_thickness_mm=1.0,
        ),
        thresholds=_default_thresholds(max_segment_length_ratio=2.0),
    )
    assert qc_nonunif.segment_length_ratio == pytest.approx(4.0, rel=1e-12)
    assert qc_nonunif.failure_reasons == ("SEGMENT_SAMPLING_NONUNIFORM",)

    # 5. Short arch -> ARCH_LENGTH_INSUFFICIENT
    short_pts = ((0.0, 0.0, 0.0), (6.0, 0.0, 0.0), (12.0, 0.0, 0.0))
    qc_short = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="SHORT_ARCH",
            control_points_lps=short_pts,
            superior_axis_lps=(0.0, 0.0, 1.0),
            half_slab_width_mm=5.0,
            slice_thickness_mm=1.0,
        ),
        thresholds=_default_thresholds(min_total_arch_length_mm=30.0),
    )
    assert qc_short.total_arch_length_mm == pytest.approx(12.0, rel=1e-12)
    assert qc_short.failure_reasons == ("ARCH_LENGTH_INSUFFICIENT",)


# ---------------------------------------------------------------------------
# 4. 16x SE(3) 1000 mm Invariance (< 1e-11), ULP Boundary & Permutation Invariance
# ---------------------------------------------------------------------------


def test_07_se3_1000mm_16x_invariance_superior_flip_and_site_permutation() -> None:
    pts = _circular_arch_points(radius_mm=20.0, n_points=17)
    wavy = tuple((x, y, 0.5 * math.sin(i * 0.7)) for i, (x, y, _) in enumerate(pts))
    sup = (0.0, 0.0, 1.0)
    theta12 = math.radians(12.0)
    s1 = CprSliceSiteCheckSpec(
        site_id="SITE_B_46",
        site_point_lps=(0.0, 20.0, 0.1),
        local_ridge_tangent_lps=(-math.cos(theta12), math.sin(theta12), 0.0),
        measured_buccolingual_width_mm=6.4,
    )
    s2 = CprSliceSiteCheckSpec(
        site_id="SITE_A_36",
        site_point_lps=(pts[4][0], pts[4][1], -0.2),
        local_ridge_tangent_lps=(-math.sin(math.radians(45.0)), math.cos(math.radians(45.0)), 0.0),
        measured_buccolingual_width_mm=5.5,
    )
    th = _default_thresholds()
    ref_qc = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="SE3_REF",
            control_points_lps=wavy,
            superior_axis_lps=sup,
            half_slab_width_mm=10.0,
            slice_thickness_mm=1.0,
        ),
        site_checks=(s1, s2),
        thresholds=th,
    )

    # Site permutation invariance (bit-for-bit exact!)
    perm_qc = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="SE3_REF",
            control_points_lps=wavy,
            superior_axis_lps=sup,
            half_slab_width_mm=10.0,
            slice_thickness_mm=1.0,
        ),
        site_checks=(s2, s1),
        thresholds=th,
    )
    assert perm_qc.per_site == ref_qc.per_site
    assert perm_qc.max_slice_obliquity_deg == ref_qc.max_slice_obliquity_deg
    assert perm_qc.max_width_exaggeration_pct == ref_qc.max_width_exaggeration_pct
    assert perm_qc.worst_true_corrected_width_mm == ref_qc.worst_true_corrected_width_mm
    assert perm_qc.failure_reasons == ref_qc.failure_reasons

    # Sign-flip of superior_axis_lps (-sup) must preserve every metric
    flip_qc = evaluate_cpr_distortion_qc(
        CprArchCurveSpec(
            curve_id="SE3_FLIP",
            control_points_lps=wavy,
            superior_axis_lps=(0.0, 0.0, -1.0),
            half_slab_width_mm=10.0,
            slice_thickness_mm=1.0,
        ),
        site_checks=(s1, s2),
        thresholds=th,
    )
    assert flip_qc.min_radius_of_curvature_mm == pytest.approx(ref_qc.min_radius_of_curvature_mm, abs=1e-12)
    assert flip_qc.max_out_of_plane_deviation_mm == pytest.approx(ref_qc.max_out_of_plane_deviation_mm, abs=1e-12)
    assert flip_qc.max_slice_obliquity_deg == pytest.approx(ref_qc.max_slice_obliquity_deg, abs=1e-12)

    # 16x random SO(3) rotations + 1000 mm translations
    for seed in range(16):
        rot, trans = _deterministic_so3(15700 + seed)
        t_pts = tuple(_se3_transform_point(p, rot, trans) for p in wavy)
        t_sup = _se3_transform_vec(sup, rot)
        t_sites = tuple(
            CprSliceSiteCheckSpec(
                site_id=sc.site_id,
                site_point_lps=_se3_transform_point(sc.site_point_lps, rot, trans),
                local_ridge_tangent_lps=_se3_transform_vec(sc.local_ridge_tangent_lps, rot),
                measured_buccolingual_width_mm=sc.measured_buccolingual_width_mm,
            )
            for sc in (s1, s2)
        )
        t_qc = evaluate_cpr_distortion_qc(
            CprArchCurveSpec(
                curve_id="SE3_REF",
                control_points_lps=t_pts,
                superior_axis_lps=t_sup,
                half_slab_width_mm=10.0,
                slice_thickness_mm=1.0,
            ),
            site_checks=t_sites,
            thresholds=th,
        )
        assert t_qc.status == ref_qc.status
        assert t_qc.failure_reasons == ref_qc.failure_reasons
        assert abs(t_qc.min_radius_of_curvature_mm - ref_qc.min_radius_of_curvature_mm) < 1e-11  # type: ignore[operator]
        assert abs(t_qc.caustic_safety_ratio - ref_qc.caustic_safety_ratio) < 1e-11  # type: ignore[operator]
        assert abs(t_qc.max_arch_kink_angle_deg - ref_qc.max_arch_kink_angle_deg) < 1e-11
        assert abs(t_qc.max_out_of_plane_deviation_mm - ref_qc.max_out_of_plane_deviation_mm) < 1e-11
        assert abs(t_qc.max_slice_obliquity_deg - ref_qc.max_slice_obliquity_deg) < 1e-11  # type: ignore[operator]
        assert abs(t_qc.max_width_exaggeration_pct - ref_qc.max_width_exaggeration_pct) < 1e-11  # type: ignore[operator]
        assert abs(t_qc.worst_true_corrected_width_mm - ref_qc.worst_true_corrected_width_mm) < 1e-11  # type: ignore[operator]
        assert abs(t_qc.segment_length_ratio - ref_qc.segment_length_ratio) < 1e-11
        assert abs(t_qc.total_arch_length_mm - ref_qc.total_arch_length_mm) < 1e-11


def test_08_scale_aware_ulp_boundary_behavior() -> None:
    pts = _circular_arch_points(radius_mm=20.0, n_points=17)
    curve = CprArchCurveSpec(
        curve_id="ULP_BOUND",
        control_points_lps=pts,
        superior_axis_lps=(0.0, 0.0, 1.0),
        half_slab_width_mm=10.0,
        slice_thickness_mm=1.0,
    )
    # Exact boundary: caustic_ratio == 2.0, kink == 11.25 deg, seg_ratio == 1.0, arch_len == expected_len
    expected_len = 16.0 * (2.0 * 20.0 * math.sin(math.radians(5.625)))
    exact_th = CprDistortionThresholds(
        min_caustic_safety_ratio=2.0,
        max_arch_kink_angle_deg=11.25,
        max_out_of_plane_deviation_mm=0.0,
        max_slice_obliquity_deg=0.0,
        max_width_exaggeration_pct=0.0,
        max_segment_length_ratio=1.0,
        min_total_arch_length_mm=expected_len,
    )
    qc_exact = evaluate_cpr_distortion_qc(curve, thresholds=exact_th)
    assert qc_exact.status == "PASS"

    # Under SE(3) 1000 mm transform, ULP-level roundoff must still PASS at exact boundary!
    rot, trans = _deterministic_so3(999)
    t_curve = CprArchCurveSpec(
        curve_id="ULP_BOUND_SE3",
        control_points_lps=tuple(_se3_transform_point(p, rot, trans) for p in pts),
        superior_axis_lps=_se3_transform_vec((0.0, 0.0, 1.0), rot),
        half_slab_width_mm=10.0,
        slice_thickness_mm=1.0,
    )
    assert evaluate_cpr_distortion_qc(t_curve, thresholds=exact_th).status == "PASS"

    # Violating by > 1e-9 * max(1, |thr|) must FAIL!
    fail_th = dataclasses.replace(exact_th, min_caustic_safety_ratio=2.0 + 1e-6)
    qc_fail = evaluate_cpr_distortion_qc(curve, thresholds=fail_th)
    assert qc_fail.status == "FAIL"
    assert qc_fail.failure_reasons == ("CAUSTIC_SLICE_FOLDOVER_RISK",)


# ---------------------------------------------------------------------------
# 5. Scaled-Norm 1e200 / 1e-320 Safety & Strict Input Type Rejection
# ---------------------------------------------------------------------------


def test_09_scaled_norm_extreme_vectors_and_strict_validation() -> None:
    pts = _circular_arch_points(20.0, 17)
    th = _default_thresholds()
    ref = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("NORM_REF", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        site_checks=(CprSliceSiteCheckSpec("S1", (0.0, 20.0, 0.0), (1.0, 0.0, 0.0), 6.0),),
        thresholds=th,
    )

    for scale in (1e200, 1e-320, -1e200, -1e-320):
        qc_ext = evaluate_cpr_distortion_qc(
            CprArchCurveSpec("NORM_EXT", pts, (0.0, 0.0, scale), 10.0, 1.0),
            site_checks=(CprSliceSiteCheckSpec("S1", (0.0, 20.0, 0.0), (scale, 0.0, 0.0), 6.0),),
            thresholds=th,
        )
        assert qc_ext.status == "PASS"
        assert qc_ext.min_radius_of_curvature_mm == pytest.approx(ref.min_radius_of_curvature_mm, rel=1e-12)
        assert qc_ext.max_slice_obliquity_deg == pytest.approx(0.0, abs=1e-12)
        diag = cpr_distortion_diagnostics(qc_ext, case_tag="EXT_NORM")
        json.dumps(diag, allow_nan=False)

    # Reject bool, np.bool_, NaN, Inf, 10**400, subclasses, UserList, degenerate segments, bad ranges
    bad_scalars: List[Any] = [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), 10**400, EvilFloat(5.0), EvilInt(5)]
    for bad in bad_scalars:
        with pytest.raises(CprDistortionQCError):
            CprArchCurveSpec("BAD", pts, (0.0, 0.0, 1.0), bad, 1.0)
        with pytest.raises(CprDistortionQCError):
            CprSliceSiteCheckSpec("S1", (0.0, 20.0, 0.0), (1.0, 0.0, 0.0), bad)

    with pytest.raises(CprDistortionQCError):
        CprArchCurveSpec("BAD_CONT", EvilList(pts), (0.0, 0.0, 1.0), 10.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(CprDistortionQCError):
        CprArchCurveSpec("BAD_ULIST", UserList(pts), (0.0, 0.0, 1.0), 10.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(CprDistortionQCError):
        CprArchCurveSpec("TOO_FEW", pts[:2], (0.0, 0.0, 1.0), 10.0, 1.0)
    with pytest.raises(CprDistortionQCError):
        CprArchCurveSpec("ZERO_AXIS", pts, (0.0, 0.0, 0.0), 10.0, 1.0)
    with pytest.raises(CprDistortionQCError):
        # Consecutive duplicate point
        CprArchCurveSpec("DUP_PT", ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)), (0.0, 0.0, 1.0), 5.0, 1.0)
    with pytest.raises(CprDistortionQCError):
        # Vertically stacked points -> degenerate 0-length occlusal segment
        CprArchCurveSpec("VERT_STACK", ((0.0, 0.0, 0.0), (0.0, 0.0, 5.0), (10.0, 0.0, 5.0)), (0.0, 0.0, 1.0), 5.0, 1.0)
    with pytest.raises(CprDistortionQCError):
        _default_thresholds(min_caustic_safety_ratio=0.9)
    with pytest.raises(CprDistortionQCError):
        _default_thresholds(max_slice_obliquity_deg=90.0)
    with pytest.raises(CprDistortionQCError):
        _default_thresholds(max_segment_length_ratio=0.5)
    with pytest.raises(CprDistortionQCError):
        _default_thresholds(min_total_arch_length_mm=0.0)


# ---------------------------------------------------------------------------
# 6. Tamper, Forgery, EvilStr, @property & Monkeypatch Resistance
# ---------------------------------------------------------------------------


def test_10_forged_pass_evilstr_property_and_monkeypatch_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    pts_fail = _circular_arch_points(8.0, 25, 0.0, 240.0)
    qc_fail = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("HAIRPIN", pts_fail, (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=_default_thresholds(min_total_arch_length_mm=20.0),
    )
    assert qc_fail.status == "FAIL"

    # 1. Forged PASS via dataclasses.replace
    with pytest.raises(CprDistortionQCError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())

    # 2. Post-init object.__setattr__ forgery caught by validate() and diagnostics()
    forged = copy.copy(qc_fail)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "failure_reasons", ())
    with pytest.raises(CprDistortionQCError):
        forged.validate()
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics(forged)

    # 2b. Post-init tampering of curve_spec before evaluate_cpr_distortion_qc -> fail closed cleanly (never ZeroDivisionError)
    tampered_curve = CprArchCurveSpec("TAMP", _circular_arch_points(20.0, 17), (0.0, 0.0, 1.0), 10.0, 1.0)
    object.__setattr__(tampered_curve, "half_slab_width_mm", 0.0)
    with pytest.raises(CprDistortionQCError):
        evaluate_cpr_distortion_qc(tampered_curve, thresholds=_default_thresholds())

    # 3. EvilStr values & EvilStr keys in __dict__
    with pytest.raises(CprDistortionQCError):
        CprArchCurveSpec(EvilStr("ARCH"), _circular_arch_points(20.0, 17), (0.0, 0.0, 1.0), 10.0, 1.0)

    qc_ok = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("OK_ARCH", _circular_arch_points(20.0, 17), (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=_default_thresholds(),
    )
    evil_key_qc = copy.copy(qc_ok)
    d = object.__getattribute__(evil_key_qc, "__dict__")
    val = d.pop("case_id")
    d[EvilStr("case_id")] = val
    with pytest.raises(CprDistortionQCError):
        evil_key_qc.validate()
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics(evil_key_qc)

    # 4. Malicious subclass & @property shadowing
    class SpoofQC(CprDistortionQC):  # type: ignore[misc]
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    spoof = object.__new__(SpoofQC)
    object.__getattribute__(spoof, "__dict__").update(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(CprDistortionQCError):
        CprDistortionQC.validate(spoof)
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics(spoof)

    # 5. Monkeypatching validate / _compute_cpr_metrics / phi_f06_guard / json.dumps -> FAIL CLOSED!
    with monkeypatch.context() as mp:
        mp.setattr(CprDistortionQC, "validate", lambda self: None)
        with pytest.raises(CprDistortionStepError):
            cpr_distortion_diagnostics(qc_ok)
        with pytest.raises(CprDistortionQCError):
            evaluate_cpr_distortion_qc(
                CprArchCurveSpec("OK", _circular_arch_points(20.0, 17), (0.0, 0.0, 1.0), 10.0, 1.0),
                thresholds=_default_thresholds(),
            )

    with monkeypatch.context() as mp:
        mp.setattr(cpr_qc_mod, "_compute_cpr_metrics", lambda *a, **kw: {})
        with pytest.raises(CprDistortionQCError):
            qc_ok.validate()
        with pytest.raises(CprDistortionStepError):
            cpr_distortion_diagnostics(qc_ok)

    with monkeypatch.context() as mp:
        mp.setattr(phi_guard_mod, "validate_clean_identifier", lambda v, **kw: v)
        with pytest.raises(CprDistortionQCError):
            CprArchCurveSpec("PatientName=Alice", _circular_arch_points(20.0, 17), (0.0, 0.0, 1.0), 10.0, 1.0)
        with pytest.raises(CprDistortionStepError):
            cpr_distortion_diagnostics(qc_ok)

    with monkeypatch.context() as mp:
        mp.setattr(json, "dumps", lambda *a, **kw: "{}")
        with pytest.raises(CprDistortionStepError):
            cpr_distortion_diagnostics(qc_ok)

    with monkeypatch.context() as mp:
        mp.setattr(unicodedata, "normalize", lambda form, s: s)
        with pytest.raises(CprDistortionQCError):
            qc_ok.validate()
        with pytest.raises(CprDistortionStepError):
            cpr_distortion_diagnostics(qc_ok)


# ---------------------------------------------------------------------------
# 7. PHI / DICOM / Vietnamese PII / F06 Zero-Echo + Clean Vietnamese + NFC/NFD/NFKC Dups
# ---------------------------------------------------------------------------


def test_11_phi_f06_zero_echo_clean_vietnamese_and_unicode_dup_rejection() -> None:
    pts = _circular_arch_points(20.0, 17)
    th = _default_thresholds()
    bad_payloads = (
        "PatientName=Nguyen_Van_A",
        "P\u0430tientName=Homoglyph",
        "Họ tên bệnh nhân",
        "0912345678",
        "a@b.c",
        "123-45-6789",
        "Misch D2 bone",
        "850 HU ridge",
        "mật độ xương",
        "cortical density",
        "/" + "Us" + "ers/clinic/scan.dcm",
        "AccessionNumber_99",
        "StudyInstanceUID_123",
    )
    for bad in bad_payloads:
        with pytest.raises(CprDistortionQCError) as exc_info:
            CprArchCurveSpec(bad, pts, (0.0, 0.0, 1.0), 10.0, 1.0)
        assert bad not in str(exc_info.value)

        with pytest.raises(CprDistortionStepError) as step_exc:
            qc_clean = evaluate_cpr_distortion_qc(
                CprArchCurveSpec("CLEAN_ARCH", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
                thresholds=th,
            )
            cpr_distortion_diagnostics(qc_clean, case_tag=bad)
        assert bad not in str(step_exc.value)

    # Clean Vietnamese & dental clinical identifiers PASS!
    clean_ids = (
        "Hàm dưới: răng 46",
        "Cung hàm trên",
        "QUAD_1",
        "IMP-46",
        "huấn_luyện_mô_hình",
    )
    for idx, label in enumerate(clean_ids):
        qc_vi = evaluate_cpr_distortion_qc(
            CprArchCurveSpec(label, pts, (0.0, 0.0, 1.0), 10.0, 1.0),
            site_checks=(
                CprSliceSiteCheckSpec(
                    site_id=label,
                    site_point_lps=(0.0, 20.0, 0.0),
                    local_ridge_tangent_lps=(-1.0, 0.0, 0.0),
                    measured_buccolingual_width_mm=6.0,
                ),
            ),
            thresholds=th,
            case_id=label,
        )
        assert qc_vi.status == "PASS"
        diag_vi = cpr_distortion_diagnostics(qc_vi, case_tag=label)
        assert diag_vi["case_tag"] == label
        assert diag_vi["curves"][0]["curve_id"] == label

    # NFC vs NFD duplicate site_id rejected!
    curve = CprArchCurveSpec("DUP_TEST", pts, (0.0, 0.0, 1.0), 10.0, 1.0)
    s_nfc = CprSliceSiteCheckSpec("r\u0103ng_46", (0.0, 20.0, 0.0), (-1.0, 0.0, 0.0), 6.0)
    s_nfd = CprSliceSiteCheckSpec("ra\u0306ng_46", (0.0, 20.0, 0.0), (-1.0, 0.0, 0.0), 6.0)
    with pytest.raises(CprDistortionQCError):
        evaluate_cpr_distortion_qc(curve, site_checks=(s_nfc, s_nfd), thresholds=th)

    # NFKC compatibility duplicate site_id rejected!
    s_ascii = CprSliceSiteCheckSpec("SITE_1", (0.0, 20.0, 0.0), (-1.0, 0.0, 0.0), 6.0)
    s_fullw = CprSliceSiteCheckSpec("\uff33\uff29\uff34\uff25_1", (0.0, 20.0, 0.0), (-1.0, 0.0, 0.0), 6.0)
    with pytest.raises(CprDistortionQCError):
        evaluate_cpr_distortion_qc(curve, site_checks=(s_ascii, s_fullw), thresholds=th)

    # NFC/NFD duplicate curve_id across multi-QC batch in cpr_distortion_diagnostics rejected!
    qc_c1 = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("cung_r\u0103ng", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=th,
    )
    qc_c2 = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("cung_ra\u0306ng", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=th,
    )
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics([qc_c1, qc_c2], case_tag="BATCH_DUP")


# ---------------------------------------------------------------------------
# 8. ReviewGraph Immutability & EvilStr Key Rejection
# ---------------------------------------------------------------------------


def test_12_review_graph_immutability_and_evilstr_key_rejection() -> None:
    pts = _circular_arch_points(20.0, 17)
    qc = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("RG_ARCH", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=_default_thresholds(),
    )

    rg = ReviewGraph()
    rg.add(Artifact(id="cbct_vol", kind="volume", version=1, state="draft_ai"))
    rg.add(Artifact(id="pano_arch_curve", kind="arch_curve", version=1, state="draft_ai", depends_on=["cbct_vol"]))
    before_a = copy.deepcopy(rg.a)
    before_log = copy.deepcopy(rg.log)

    diag = cpr_distortion_diagnostics(qc, case_tag="RG_CHECK", review_graph=rg)
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert diag["review_graph_artifact_count"] == 2
    assert rg.a == before_a
    assert rg.log == before_log

    # EvilStr key inside ReviewGraph.__dict__ rejected
    rg_bad = ReviewGraph()
    rg_d = object.__getattribute__(rg_bad, "__dict__")
    a_val = rg_d.pop("a")
    rg_d[EvilStr("a")] = a_val
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics(qc, review_graph=rg_bad)

    # EvilStr key inside Artifact.__dict__ rejected
    rg_bad_art = ReviewGraph()
    bad_art = Artifact(id="art_1", kind="arch_curve")
    rg_bad_art.add(bad_art)
    ad = object.__getattribute__(bad_art, "__dict__")
    id_val = ad.pop("id")
    ad[EvilStr("id")] = id_val
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics(qc, review_graph=rg_bad_art)

    # Reject empty batch & EvilList batch
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics([])
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics(EvilList([qc]))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 9. Real Clinical Bundles (real_lower & real_upper) Smoke + SE(3) + ReviewGraph
# ---------------------------------------------------------------------------


def test_13_real_lower_and_real_upper_clinical_bundle_smoke() -> None:
    from ImplantVNLib.logic.real_sample import get_real_bundle, real_bundle_dir

    missing = [k for k in ("real_lower", "real_upper") if not (real_bundle_dir(k) / "manifest.json").is_file()]
    if missing:
        pytest.skip(f"Real demo bundles unavailable in environment: {missing}")

    th = _default_thresholds(
        min_caustic_safety_ratio=1.25,
        max_arch_kink_angle_deg=25.0,
        max_out_of_plane_deviation_mm=1.5,
        max_slice_obliquity_deg=15.0,
        max_width_exaggeration_pct=5.0,
        max_segment_length_ratio=2.0,
        min_total_arch_length_mm=30.0,
    )

    for case_key in ("real_lower", "real_upper"):
        bundle = get_real_bundle(case_key)
        assert bundle.volume_affine_lps.shape == (4, 4)

        # Anchor arch curve in real clinical CBCT_LPS space using mesh centroid/extent (or volume center).
        if bundle.meshes and len(bundle.meshes[0].vertices_lps) >= 10:
            verts = np.asarray(bundle.meshes[0].vertices_lps, dtype=np.float64)
            center = np.mean(verts, axis=0)
            span_xy = float(np.percentile(verts[:, 0], 95) - np.percentile(verts[:, 0], 5))
            radius = max(16.0, min(32.0, 0.45 * span_xy))
        else:
            shape_kji = np.asarray(bundle.volume_data.shape, dtype=np.float64)
            ijk_center = np.array([shape_kji[2] * 0.5, shape_kji[1] * 0.5, shape_kji[0] * 0.5, 1.0])
            center = (bundle.volume_affine_lps @ ijk_center)[:3]
            radius = 22.0

        # Smooth anatomical arch in real LPS coordinates
        pts_real = tuple(
            (
                float(center[0] + radius * math.cos(math.radians(a))),
                float(center[1] + radius * math.sin(math.radians(a))),
                float(center[2]),
            )
            for a in np.linspace(0.0, 180.0, 17)
        )
        site_pt = pts_real[8]  # anterior apex at 90 deg -> tangent (-1, 0, 0)
        site_ok = CprSliceSiteCheckSpec(
            site_id=f"{case_key}_site_ant",
            site_point_lps=site_pt,
            local_ridge_tangent_lps=(-1.0, 0.0, 0.0),
            measured_buccolingual_width_mm=6.0,
        )
        qc_pass = evaluate_cpr_distortion_qc(
            CprArchCurveSpec(
                curve_id=f"{case_key}_arch",
                control_points_lps=pts_real,
                superior_axis_lps=(0.0, 0.0, 1.0),
                half_slab_width_mm=10.0,
                slice_thickness_mm=1.0,
            ),
            site_checks=(site_ok,),
            thresholds=th,
            case_id=f"CLIN_{case_key}",
        )
        assert qc_pass.status == "PASS"
        assert qc_pass.min_radius_of_curvature_mm == pytest.approx(radius, rel=1e-11)

        # Caustic fold-over + 30 deg oblique ridge distortion on real case -> FAIL
        theta30 = math.radians(30.0)
        site_obliq = CprSliceSiteCheckSpec(
            site_id=f"{case_key}_site_obliq",
            site_point_lps=site_pt,
            local_ridge_tangent_lps=(-math.cos(theta30), math.sin(theta30), 0.0),
            measured_buccolingual_width_mm=6.0,
        )
        qc_fail = evaluate_cpr_distortion_qc(
            CprArchCurveSpec(
                curve_id=f"{case_key}_arch_wide_slab",
                control_points_lps=pts_real,
                superior_axis_lps=(0.0, 0.0, 1.0),
                half_slab_width_mm=radius + 2.0,
                slice_thickness_mm=1.0,
            ),
            site_checks=(site_obliq,),
            thresholds=th,
            case_id=f"CLIN_{case_key}_FAIL",
        )
        assert qc_fail.status == "FAIL"
        assert qc_fail.failure_reasons == (
            "CAUSTIC_SLICE_FOLDOVER_RISK",
            "SLICE_OBLIQUITY_EXCEEDED",
            "RIDGE_WIDTH_EXAGGERATION_EXCEEDED",
        )

        # SE(3) 1000 mm invariance on real case
        rot, trans = _deterministic_so3(15799 if case_key == "real_lower" else 15800)
        qc_se3 = evaluate_cpr_distortion_qc(
            CprArchCurveSpec(
                curve_id=f"{case_key}_arch",
                control_points_lps=tuple(_se3_transform_point(p, rot, trans) for p in pts_real),
                superior_axis_lps=_se3_transform_vec((0.0, 0.0, 1.0), rot),
                half_slab_width_mm=10.0,
                slice_thickness_mm=1.0,
            ),
            site_checks=(
                CprSliceSiteCheckSpec(
                    site_id=site_ok.site_id,
                    site_point_lps=_se3_transform_point(site_ok.site_point_lps, rot, trans),
                    local_ridge_tangent_lps=_se3_transform_vec(site_ok.local_ridge_tangent_lps, rot),
                    measured_buccolingual_width_mm=site_ok.measured_buccolingual_width_mm,
                ),
            ),
            thresholds=th,
            case_id=f"CLIN_{case_key}",
        )
        assert abs(qc_se3.min_radius_of_curvature_mm - qc_pass.min_radius_of_curvature_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_se3.max_slice_obliquity_deg - qc_pass.max_slice_obliquity_deg) < 1e-11  # type: ignore[operator]

        # Chairside diagnostics with ReviewGraph immutability
        rg = ReviewGraph()
        rg.add(Artifact(id=f"{case_key}_cbct", kind="cbct"))
        snap_a = copy.deepcopy(rg.a)
        snap_log = copy.deepcopy(rg.log)
        diag = cpr_distortion_diagnostics([qc_pass, qc_fail], case_tag=case_key, review_graph=rg)
        assert diag["status"] == "FAIL"
        assert diag["n_curves"] == 2
        assert diag["review_graph_attached"] is True
        assert diag["review_graph_mutated"] is False
        assert rg.a == snap_a
        assert rg.log == snap_log
        json.dumps(diag, allow_nan=False)


# ---------------------------------------------------------------------------
# 10. AUDIT-V2157 Regression Tests (P1-1..P1-3, P2-1..P2-5, P3-1..P3-2)
# ---------------------------------------------------------------------------


def test_14_p1_1_acute_hairpin_fillet_radius_monotonicity_bisector_and_se3() -> None:
    # Exact AUDIT-V2157 P1-1 repro: unequal legs L1=20, L2=25 across acute hairpins -> monotonic R -> 0, FAIL!
    th = CprDistortionThresholds(1.25, 179.999999, 1.5, 15.0, 5.0, 2.0, 30.0)
    radii: List[float] = []
    for deg in (80.0, 85.0, 89.0, 90.0, 120.0, 150.0, 179.9):
        a = math.radians(deg)
        pts = ((-20.0, 0.0, 0.0), (0.0, 0.0, 0.0), (25.0 * math.cos(a), 25.0 * math.sin(a), 0.0))
        qc = evaluate_cpr_distortion_qc(CprArchCurveSpec(f"HP_{deg}", pts, (0.0, 0.0, 1.0), 10.0, 1.0), thresholds=th)
        assert qc.min_radius_of_curvature_mm is not None
        radii.append(qc.min_radius_of_curvature_mm)
        diag = cpr_distortion_diagnostics(qc, case_tag="HP_MONO")
        assert diag["status"] == qc.status
        assert diag["failure_reasons"] == list(qc.failure_reasons)
    # Strictly monotonically decreasing across the entire 80 deg -> 179.9 deg sweep (no Menger divergence!)
    for earlier, later in zip(radii, radii[1:]):
        assert later < earlier

    # Exact beta cliff repro (1.41e-6 vs 1.42e-6) + 150 deg + 179.9 deg + equal-leg 179.9999 deg -> ALL FAIL caustic!
    for beta, expect_si in ((1.41e-6, True), (1.42e-6, False), (math.radians(0.1), False), (math.radians(30.0), False)):
        a = math.pi - beta
        pts = ((-20.0, 0.0, 0.0), (0.0, 0.0, 0.0), (25.0 * math.cos(a), 25.0 * math.sin(a), 0.0))
        qc = evaluate_cpr_distortion_qc(CprArchCurveSpec("HP_CLIFF", pts, (0.0, 0.0, 1.0), 10.0, 1.0), thresholds=th)
        assert qc.status == "FAIL"
        assert qc.curve_self_intersects is expect_si
        assert "CAUSTIC_SLICE_FOLDOVER_RISK" in qc.failure_reasons
        assert qc.min_radius_of_curvature_mm is not None and qc.min_radius_of_curvature_mm < 5.0
        if beta <= 1.5e-6:
            assert qc.min_radius_of_curvature_mm < 1e-4  # No 1.76e6 mm cliff!
        diag = cpr_distortion_diagnostics(qc, case_tag="HP_CLIFF")
        assert diag["status"] == "FAIL"
        assert "CAUSTIC_SLICE_FOLDOVER_RISK" in diag["failure_reasons"]

    # Equal-leg 179.9999 deg hairpin (L1 = L2 = 30 mm) -> R_min -> 0 (not 15 mm!), FAIL caustic!
    a_eq = math.radians(179.9999)
    pts_eq = ((-30.0, 0.0, 0.0), (0.0, 0.0, 0.0), (30.0 * math.cos(a_eq), 30.0 * math.sin(a_eq), 0.0))
    qc_eq = evaluate_cpr_distortion_qc(CprArchCurveSpec("HP_EQ", pts_eq, (0.0, 0.0, 1.0), 10.0, 1.0), thresholds=th)
    assert qc_eq.status == "FAIL"
    assert qc_eq.min_radius_of_curvature_mm is not None and qc_eq.min_radius_of_curvature_mm < 1e-3
    assert "CAUSTIC_SLICE_FOLDOVER_RISK" in qc_eq.failure_reasons

    # Hairpin bisector flip regression (179.9 deg vs 180.0 deg): no bogus 89.95 deg flip!
    a1799 = math.radians(179.9)
    hp_pts = ((-20.0, 0.0, 0.0), (0.0, 0.0, 0.0), (25.0 * math.cos(a1799), 25.0 * math.sin(a1799), 0.0))
    site_par = CprSliceSiteCheckSpec("S_PAR", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 6.0)
    site_perp = CprSliceSiteCheckSpec("S_PERP", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 6.0)
    qc_par = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("HP_BISECT_PAR", hp_pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        site_checks=(site_par,),
        thresholds=th,
    )
    assert qc_par.max_slice_obliquity_deg == pytest.approx(0.1, abs=1e-9)
    qc_perp = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("HP_BISECT_PERP", hp_pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        site_checks=(site_perp,),
        thresholds=th,
    )
    assert qc_perp.max_slice_obliquity_deg == pytest.approx(90.0, abs=1e-9)

    # SE(3) 1000 mm continuity at exact 90.0 deg corner AND on 150.0 deg acute hairpin!
    for deg_test in (90.0, 150.0):
        ang_r = math.radians(deg_test)
        base_pts = ((-20.0, 0.0, 0.0), (0.0, 0.0, 0.0), (25.0 * math.cos(ang_r), 25.0 * math.sin(ang_r), 0.0))
        base_site = CprSliceSiteCheckSpec("S_VTX", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 6.0)
        ref = evaluate_cpr_distortion_qc(
            CprArchCurveSpec("HP_SE3", base_pts, (0.0, 0.0, 1.0), 10.0, 1.0),
            site_checks=(base_site,),
            thresholds=th,
        )
        assert ref.status == "FAIL"
        assert "CAUSTIC_SLICE_FOLDOVER_RISK" in ref.failure_reasons
        for seed in range(8):
            rot, trans = _deterministic_so3(15714 + int(deg_test) * 10 + seed)
            t_pts = tuple(_se3_transform_point(p, rot, trans) for p in base_pts)
            t_sup = _se3_transform_vec((0.0, 0.0, 1.0), rot)
            t_site = CprSliceSiteCheckSpec(
                "S_VTX",
                _se3_transform_point(base_site.site_point_lps, rot, trans),
                _se3_transform_vec(base_site.local_ridge_tangent_lps, rot),
                6.0,
            )
            t_qc = evaluate_cpr_distortion_qc(
                CprArchCurveSpec("HP_SE3", t_pts, t_sup, 10.0, 1.0),
                site_checks=(t_site,),
                thresholds=th,
            )
            assert t_qc.status == ref.status
            assert t_qc.failure_reasons == ref.failure_reasons
            assert abs(t_qc.min_radius_of_curvature_mm - ref.min_radius_of_curvature_mm) < 1e-11  # type: ignore[operator]
            assert abs(t_qc.max_slice_obliquity_deg - ref.max_slice_obliquity_deg) < 1e-11  # type: ignore[operator]
            cpr_distortion_diagnostics(t_qc, case_tag="HP_SE3")


def test_15_p1_2_nonlocal_slab_foldover_omega_near_closing_loop_and_se3() -> None:
    def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int) -> List[Tuple[float, float, float]]:
        return [
            (
                cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)),
                0.0,
            )
            for i in range(n)
        ]

    # Exact AUDIT-V2157 P1-2 Repro 1: OMEGA opposing limbs 4 mm apart with half_slab = 10 mm -> FAIL!
    omega_pts: List[Tuple[float, float, float]] = [(-2.0, y, 0.0) for y in (-20.0, -15.0, -10.0, -5.0)]
    omega_pts += _arc(-22.0, 0.0, 20.0, 0.0, 60.0, 4)
    omega_pts += _arc(0.0, 38.1051177665153, 24.0, 240.0, -60.0, 24)
    omega_pts += _arc(22.0, 0.0, 20.0, 120.0, 180.0, 4)
    omega_pts += [(2.0, y, 0.0) for y in (0.0, -5.0, -10.0, -15.0, -20.0)]

    th = _default_thresholds()
    qc_omega = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("OMEGA", tuple(omega_pts), (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=th,
    )
    diag_omega = cpr_distortion_diagnostics(qc_omega, case_tag="OMEGA")
    assert qc_omega.status == "FAIL"
    assert diag_omega["status"] == "FAIL"
    assert qc_omega.curve_self_intersects is False
    assert qc_omega.failure_reasons == ("CAUSTIC_SLICE_FOLDOVER_RISK",)
    assert diag_omega["failure_reasons"] == ["CAUSTIC_SLICE_FOLDOVER_RISK"]

    # Staggered-vertex OMEGA (non-aligned opposing limb vertices) -> STILL FAIL!
    stag_pts: List[Tuple[float, float, float]] = [(-2.0, y, 0.0) for y in (-20.0, -12.5, -5.0)]
    stag_pts += _arc(-22.0, 0.0, 20.0, 0.0, 60.0, 4)
    stag_pts += _arc(0.0, 38.1051177665153, 24.0, 240.0, -60.0, 24)
    stag_pts += _arc(22.0, 0.0, 20.0, 120.0, 180.0, 4)
    stag_pts += [(2.0, y, 0.0) for y in (0.0, -7.5, -15.0, -22.5)]
    qc_stag = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("OMEGA_STAG", tuple(stag_pts), (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=_default_thresholds(max_segment_length_ratio=3.0),
    )
    assert qc_stag.status == "FAIL"
    assert "CAUSTIC_SLICE_FOLDOVER_RISK" in qc_stag.failure_reasons

    # Exact AUDIT-V2157 P1-2 Repro 2: Near-closing 355-deg circle (R=20, 36 pts, half_slab=10) -> FAIL!
    loop355_pts = _circular_arch_points(radius_mm=20.0, n_points=36, start_deg=0.0, end_deg=355.0)
    qc_355 = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("LOOP_355", loop355_pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=th,
    )
    diag_355 = cpr_distortion_diagnostics(qc_355, case_tag="LOOP_355")
    assert qc_355.status == "FAIL"
    assert diag_355["status"] == "FAIL"
    assert qc_355.curve_self_intersects is False
    assert qc_355.failure_reasons == ("CAUSTIC_SLICE_FOLDOVER_RISK",)

    # Non-regression controls: tight passing semicircle R=12.5/half_slab=10 (ratio=1.25) & 240-deg R=20 -> PASS!
    semi_tight = _circular_arch_points(radius_mm=12.5, n_points=17, start_deg=0.0, end_deg=180.0)
    qc_semi = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("SEMI_12_5", semi_tight, (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=th,
    )
    assert qc_semi.status == "PASS"
    assert qc_semi.failure_reasons == ()

    arc_240 = _circular_arch_points(radius_mm=20.0, n_points=25, start_deg=0.0, end_deg=240.0)
    qc_240 = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("ARC_240", arc_240, (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=th,
    )
    assert qc_240.status == "PASS"
    assert qc_240.failure_reasons == ()

    # SE(3) 1000 mm invariance (8 poses) on OMEGA, LOOP_355, and SEMI_12_5 control!
    for seed in range(8):
        rot, trans = _deterministic_so3(15715 + seed)
        t_sup = _se3_transform_vec((0.0, 0.0, 1.0), rot)
        for cid, base_pts, exp_status, exp_reasons in (
            ("OMEGA_SE3", tuple(omega_pts), "FAIL", ("CAUSTIC_SLICE_FOLDOVER_RISK",)),
            ("LOOP355_SE3", loop355_pts, "FAIL", ("CAUSTIC_SLICE_FOLDOVER_RISK",)),
            ("SEMI_SE3", semi_tight, "PASS", ()),
        ):
            t_pts = tuple(_se3_transform_point(p, rot, trans) for p in base_pts)
            t_qc = evaluate_cpr_distortion_qc(CprArchCurveSpec(cid, t_pts, t_sup, 10.0, 1.0), thresholds=th)
            assert t_qc.status == exp_status
            assert t_qc.failure_reasons == exp_reasons
            t_diag = cpr_distortion_diagnostics(t_qc, case_tag=cid)
            assert t_diag["status"] == exp_status


def test_16_p1_3_monkeypatch_defense_math_step_helpers_btol_fmatch_and_phi_impl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fractions as fractions_mod

    th = _default_thresholds()
    pts = _circular_arch_points(20.0, 17)
    qc_ok = evaluate_cpr_distortion_qc(CprArchCurveSpec("OK", pts, (0.0, 0.0, 1.0), 10.0, 1.0), thresholds=th)

    # (a) math.atan2 / math.cos / math.hypot / math.degrees / math.isfinite / math.pi -> ALL FAIL CLOSED!
    for attr_name, fake_val in (
        ("atan2", lambda y, x: 0.0),
        ("cos", lambda x: 1.0),
        ("hypot", lambda *a: 999.0),
        ("degrees", lambda x: 0.0),
        ("isfinite", lambda x: True),
        ("pi", 0.0),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(math, attr_name, fake_val)
            with pytest.raises(CprDistortionQCError):
                CprArchCurveSpec("PATCH_MATH", pts, (0.0, 0.0, 1.0), float("nan") if attr_name == "isfinite" else 10.0, 1.0)
            with pytest.raises(CprDistortionQCError):
                qc_ok.validate()
            with pytest.raises(CprDistortionStepError):
                cpr_distortion_diagnostics(qc_ok, case_tag="PATCH_MATH")

    # math.inf = -1.0 must NEVER cause IndexError (uses float("inf")).
    with monkeypatch.context() as mp:
        mp.setattr(math, "inf", -1.0)
        s = CprSliceSiteCheckSpec("S_INF", (0.0, 20.0, 0.0), (-1.0, 0.0, 0.0), 6.0)
        q_inf = evaluate_cpr_distortion_qc(
            CprArchCurveSpec("INF_OK", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
            site_checks=(s,),
            thresholds=th,
        )
        assert q_inf.status == "PASS"
        assert cpr_distortion_diagnostics(q_inf, case_tag="INF_OK")["status"] == "PASS"

    # fractions.Fraction patched -> FAIL CLOSED in both!
    with monkeypatch.context() as mp:
        mp.setattr(fractions_mod, "Fraction", lambda x: 0)
        with pytest.raises(CprDistortionQCError):
            qc_ok.validate()
        with pytest.raises(CprDistortionStepError):
            cpr_distortion_diagnostics(qc_ok)

    # (c) phi_f06_guard._validate_clean_identifier_impl patched -> ZERO PHI/F06 leak!
    with monkeypatch.context() as mp:
        mp.setattr(phi_guard_mod, "_validate_clean_identifier_impl", lambda v, **kw: v)
        with pytest.raises(CprDistortionQCError) as q_exc:
            CprArchCurveSpec("PatientName=Nguyen_Van_A_850HU", pts, (0.0, 0.0, 1.0), 10.0, 1.0)
        assert "Nguyen" not in str(q_exc.value)
        with pytest.raises(CprDistortionStepError) as s_exc:
            cpr_distortion_diagnostics(qc_ok, case_tag="Misch_D2_0912345678")
        assert "Misch" not in str(s_exc.value)

    # Engine _fmatch, _btol, _nonlocal_slab_foldover, dataclass __post_init__ patched -> FAIL CLOSED!
    for target_obj, attr_name, fake_fn in (
        (cpr_qc_mod, "_fmatch", lambda a, b: True),
        (cpr_qc_mod, "_btol", lambda x: 1e9),
        (cpr_qc_mod, "_nonlocal_slab_foldover", lambda *a, **kw: False),
        (cpr_qc_mod, "_assert_qc_module_integrity", lambda: None),
        (CprArchCurveSpec, "__post_init__", lambda self: None),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(target_obj, attr_name, fake_fn)
            with pytest.raises(CprDistortionQCError):
                qc_ok.validate()
            with pytest.raises(CprDistortionStepError):
                cpr_distortion_diagnostics(qc_ok)

    # Wrapper's own internal helpers patched -> FAIL CLOSED!
    for step_attr in (
        "_verify_single_qc",
        "_independent_recompute",
        "_inspect_review_graph_readonly",
        "_guard_id",
        "_norm_id_key",
        "_btol",
        "_fmatch",
        "_assert_not_monkeypatched",
        "_nonlocal_slab_foldover",
    ):
        with monkeypatch.context() as mp:
            mp.setattr(cpr_step_mod, step_attr, lambda *a, **kw: None)
            with pytest.raises(CprDistortionStepError):
                cpr_distortion_diagnostics(qc_ok)


def test_17_p2_1_dicom_geometry_allowlist_parity_engine_and_wrapper() -> None:
    pts = _circular_arch_points(20.0, 17)
    th = _default_thresholds()
    clean_curve = CprArchCurveSpec("CLEAN_ARCH", pts, (0.0, 0.0, 1.0), 10.0, 1.0)
    clean_qc = evaluate_cpr_distortion_qc(clean_curve, thresholds=th)

    for dicom_key in ("image_position_patient_mm", "image_orientation_patient"):
        with pytest.raises(CprDistortionQCError) as e1:
            CprArchCurveSpec(dicom_key, pts, (0.0, 0.0, 1.0), 10.0, 1.0)
        assert dicom_key not in str(e1.value)

        with pytest.raises(CprDistortionQCError) as e2:
            CprSliceSiteCheckSpec(dicom_key, (0.0, 20.0, 0.0), (-1.0, 0.0, 0.0), 6.0)
        assert dicom_key not in str(e2.value)

        with pytest.raises(CprDistortionQCError) as e3:
            evaluate_cpr_distortion_qc(clean_curve, thresholds=th, case_id=dicom_key)
        assert dicom_key not in str(e3.value)

        with pytest.raises(CprDistortionStepError) as e4:
            cpr_distortion_diagnostics(clean_qc, case_tag=dicom_key)
        assert dicom_key not in str(e4.value)


def test_18_p2_2_batch_payload_node_budget_within_declared_limits() -> None:
    pts = _circular_arch_points(20.0, 17)
    th = _default_thresholds()

    # Repro 1: 3 curves x 512 sites (within _MAX_BATCH_SIZE=64 x _MAX_SITE_CHECKS=512) -> PASS!
    sites_512 = tuple(
        CprSliceSiteCheckSpec(
            site_id=f"S_{k:03d}",
            site_point_lps=(0.0, 20.0, 0.0),
            local_ridge_tangent_lps=(-1.0, 0.0, 0.0),
            measured_buccolingual_width_mm=6.0,
        )
        for k in range(512)
    )
    qcs_3x512 = [
        evaluate_cpr_distortion_qc(
            CprArchCurveSpec(f"C_{idx}", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
            site_checks=sites_512,
            thresholds=th,
        )
        for idx in range(3)
    ]
    diag_3x512 = cpr_distortion_diagnostics(qcs_3x512, case_tag="BATCH_3X512")
    assert diag_3x512["status"] == "PASS"
    assert diag_3x512["n_curves"] == 3
    assert all(c["n_sites"] == 512 for c in diag_3x512["curves"])

    # Repro 2: 64 curves x 20 sites (at _MAX_BATCH_SIZE=64) -> PASS!
    sites_20 = sites_512[:20]
    qcs_64x20 = [
        evaluate_cpr_distortion_qc(
            CprArchCurveSpec(f"B_{idx:02d}", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
            site_checks=sites_20,
            thresholds=th,
        )
        for idx in range(64)
    ]
    diag_64x20 = cpr_distortion_diagnostics(qcs_64x20, case_tag="BATCH_64X20")
    assert diag_64x20["status"] == "PASS"
    assert diag_64x20["n_curves"] == 64

    # Still fail closed above declared bounds (65 curves).
    qc_extra = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("B_64", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        thresholds=th,
    )
    with pytest.raises(CprDistortionStepError):
        cpr_distortion_diagnostics(qcs_64x20 + [qc_extra], case_tag="OVER_BATCH")


def test_19_p2_3_high_aspect_ratio_segment_intersection_exact_oracle_and_se3() -> None:
    from fractions import Fraction

    def _oracle(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float], d: Tuple[float, float]) -> bool:
        ax, ay = Fraction(a[0]), Fraction(a[1])
        bx, by = Fraction(b[0]), Fraction(b[1])
        cx, cy = Fraction(c[0]), Fraction(c[1])
        dx, dy = Fraction(d[0]), Fraction(d[1])

        def _o(px: Fraction, py: Fraction, qx: Fraction, qy: Fraction, rx: Fraction, ry: Fraction) -> int:
            v = (qx - px) * (ry - py) - (qy - py) * (rx - px)
            return 1 if v > 0 else (-1 if v < 0 else 0)

        def _on(px: Fraction, py: Fraction, qx: Fraction, qy: Fraction, rx: Fraction, ry: Fraction) -> bool:
            return min(px, rx) <= qx <= max(px, rx) and min(py, ry) <= qy <= max(py, ry)

        o1, o2 = _o(ax, ay, bx, by, cx, cy), _o(ax, ay, bx, by, dx, dy)
        o3, o4 = _o(cx, cy, dx, dy, ax, ay), _o(cx, cy, dx, dy, bx, by)
        return (
            (o1 != o2 and o3 != o4)
            or (o1 == 0 and _on(ax, ay, cx, cy, bx, by))
            or (o2 == 0 and _on(ax, ay, dx, dy, bx, by))
            or (o3 == 0 and _on(cx, cy, ax, ay, dx, dy))
            or (o4 == 0 and _on(cx, cy, bx, by, dx, dy))
        )

    # Exact AUDIT-V2157 P2-3 repros: l1=1e-10/l2=1000 and l1=0.01/l2=1000/ang=1e-11
    repro_pairs = (
        ((0.0, 0.0), (1e-10, 0.0), (-500.0, 5.5e-10), (500.0, -5.5e-10)),
        ((0.0, 0.0), (0.01, 0.0), (-500.0, 5e-9), (500.0, -5e-9)),
    )
    for a, b, c, d in repro_pairs:
        assert _oracle(a, b, c, d) is True
        assert cpr_qc_mod._segments_intersect_2d(a, b, c, d) is True
        assert cpr_step_mod._segments_intersect_2d(a, b, c, d) is True

    # 200 deterministic high-aspect-ratio & near-parallel pairs: 0 mismatches vs exact Fraction oracle!
    rng = np.random.default_rng(215723)
    for _ in range(200):
        l1 = float(10.0 ** rng.uniform(-9.0, -2.0))
        l2 = float(10.0 ** rng.uniform(1.0, 3.0))
        ang = float(10.0 ** rng.uniform(-11.0, -5.0)) * (1.0 if rng.random() < 0.5 else -1.0)
        shift_x = float(rng.uniform(-2.0 * l1, 2.0 * l1))
        shift_y = float(rng.uniform(-1e-10, 1e-10))
        a = (0.0, 0.0)
        b = (l1, 0.0)
        c = (shift_x - 0.5 * l2 * math.cos(ang), shift_y - 0.5 * l2 * math.sin(ang))
        d = (shift_x + 0.5 * l2 * math.cos(ang), shift_y + 0.5 * l2 * math.sin(ang))
        exp = _oracle(a, b, c, d)
        assert cpr_qc_mod._segments_intersect_2d(a, b, c, d) is exp
        assert cpr_step_mod._segments_intersect_2d(a, b, c, d) is exp

    # SE(3) 1000 mm invariance of collinear overlap & T-junction self-intersection!
    coll_pts = ((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (20.0, 8.0, 0.0), (10.0, 8.0, 0.0), (10.0, 0.0, 0.0), (5.0, 0.0, 0.0))
    tj_pts = ((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (20.0, 10.0, 0.0), (10.0, 10.0, 0.0), (10.0, 0.0, 0.0))
    th_si = _default_thresholds(max_arch_kink_angle_deg=120.0, max_segment_length_ratio=5.0)
    for seed in range(8):
        rot, trans = _deterministic_so3(15719 + seed)
        t_sup = _se3_transform_vec((0.0, 0.0, 1.0), rot)
        for cid, pts_in in (("COLL_SE3", coll_pts), ("TJ_SE3", tj_pts)):
            t_pts = tuple(_se3_transform_point(p, rot, trans) for p in pts_in)
            t_qc = evaluate_cpr_distortion_qc(CprArchCurveSpec(cid, t_pts, t_sup, 2.0, 1.0), thresholds=th_si)
            assert t_qc.curve_self_intersects is True
            assert "ARCH_CURVE_SELF_INTERSECTS" in t_qc.failure_reasons
            cpr_distortion_diagnostics(t_qc, case_tag=cid)


def test_20_p2_4_slice_thickness_informational_metadata_transparent_contract() -> None:
    pts = _circular_arch_points(20.0, 17)
    qc = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("THICK_500MM", pts, (0.0, 0.0, 1.0), half_slab_width_mm=10.0, slice_thickness_mm=500.0),
        thresholds=_default_thresholds(),
    )
    assert qc.status == "PASS"
    diag = cpr_distortion_diagnostics(qc, case_tag="THICK_META")
    assert diag["status"] == "PASS"
    assert diag["curves"][0]["slice_thickness_mm"] == 500.0
    assert diag["curves"][0]["slice_thickness_role"] == "informational_metadata"
    json.dumps(diag, allow_nan=False)


def test_21_p2_5_se3_1000mm_symmetric_tie_and_short_collinear_stability() -> None:
    # Repro 1: Symmetric lingual site (0, 15, 0) equidistant from segments 7 & 8 of circ(20, 17) across 32 SE(3) poses!
    pts = _circular_arch_points(20.0, 17)
    site_sym = CprSliceSiteCheckSpec("SYM_LING", (0.0, 15.0, 0.0), (-1.0, 0.0, 0.0), 6.0)
    th = _default_thresholds()
    ref_qc = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("SYM_ARCH", pts, (0.0, 0.0, 1.0), 10.0, 1.0),
        site_checks=(site_sym,),
        thresholds=th,
    )
    assert ref_qc.per_site[0].closest_segment_index == 7
    for seed in range(32):
        rot, trans = _deterministic_so3(15721 + seed)
        t_pts = tuple(_se3_transform_point(p, rot, trans) for p in pts)
        t_sup = _se3_transform_vec((0.0, 0.0, 1.0), rot)
        t_site = CprSliceSiteCheckSpec(
            "SYM_LING",
            _se3_transform_point(site_sym.site_point_lps, rot, trans),
            _se3_transform_vec(site_sym.local_ridge_tangent_lps, rot),
            6.0,
        )
        t_qc = evaluate_cpr_distortion_qc(
            CprArchCurveSpec("SYM_ARCH", t_pts, t_sup, 10.0, 1.0),
            site_checks=(t_site,),
            thresholds=th,
        )
        assert t_qc.per_site[0].closest_segment_index == 7
        assert abs(t_qc.per_site[0].obliquity_deg - ref_qc.per_site[0].obliquity_deg) < 1e-11
        t_diag = cpr_distortion_diagnostics(t_qc, case_tag="SYM_SE3")
        assert t_diag["curves"][0]["per_site"][0]["closest_segment_index"] == 7

    # Repro 2: Short-segment straight collinear arch (0.1 mm and 0.01 mm) across 16 SE(3) 1000 mm poses -> None!
    for seg_len in (0.1, 0.01):
        line_pts = tuple((float(i * seg_len), 0.0, 0.0) for i in range(6))
        th_short = _default_thresholds(min_total_arch_length_mm=seg_len)
        ref_line = evaluate_cpr_distortion_qc(
            CprArchCurveSpec("SHORT_COLL", line_pts, (0.0, 0.0, 1.0), 5.0, 1.0),
            thresholds=th_short,
        )
        assert ref_line.min_radius_of_curvature_mm is None
        assert ref_line.caustic_safety_ratio is None
        for seed in range(16):
            rot, trans = _deterministic_so3(15800 + int(seg_len * 1000) + seed)
            t_pts = tuple(_se3_transform_point(p, rot, trans) for p in line_pts)
            t_sup = _se3_transform_vec((0.0, 0.0, 1.0), rot)
            t_line = evaluate_cpr_distortion_qc(
                CprArchCurveSpec("SHORT_COLL", t_pts, t_sup, 5.0, 1.0),
                thresholds=th_short,
            )
            assert t_line.min_radius_of_curvature_mm is None
            assert t_line.caustic_safety_ratio is None
            t_diag = cpr_distortion_diagnostics(t_line, case_tag="SHORT_COLL")
            assert t_diag["summary"]["min_radius_of_curvature_mm"] is None


def test_22_p3_1_p3_2_extreme_scale_overflows_review_state_and_site_result_bounds() -> None:
    th = _default_thresholds()

    # P3-1 (a): 30 points with ~1e307 coordinates -> centroid sum does NOT overflow to inf!
    pts_huge = tuple((1e307 * (i / 29.0), 0.0, 0.0) for i in range(30))
    # Total length = 1e307 (finite), straight collinear, half_slab = 1e306 -> PASS cleanly without centroid overflow!
    qc_huge = evaluate_cpr_distortion_qc(
        CprArchCurveSpec("HUGE_SCALE", pts_huge, (0.0, 0.0, 1.0), 1e306, 1.0),
        thresholds=th,
    )
    assert qc_huge.status == "PASS"
    assert qc_huge.max_out_of_plane_deviation_mm == 0.0
    diag_huge = cpr_distortion_diagnostics(qc_huge, case_tag="HUGE_SCALE")
    assert diag_huge["status"] == "PASS"

    # P3-1 (b): half_slab_width_mm = 1e-320 on R = 20 mm -> fail closed cleanly on non-finite caustic ratio!
    pts = _circular_arch_points(20.0, 17)
    with pytest.raises(CprDistortionQCError):
        evaluate_cpr_distortion_qc(
            CprArchCurveSpec("TINY_SLAB", pts, (0.0, 0.0, 1.0), 1e-320, 1.0),
            thresholds=th,
        )

    # P3-2 (a): ReviewGraph Artifact with forged state="FAKE_STATE" rejected with zero echo!
    qc_ok = evaluate_cpr_distortion_qc(CprArchCurveSpec("RG_STATE", pts, (0.0, 0.0, 1.0), 10.0, 1.0), thresholds=th)
    rg_fake = ReviewGraph()
    art_fake = Artifact(id="art_bad_state", kind="arch_curve", state="draft_ai")
    rg_fake.add(art_fake)
    object.__setattr__(art_fake, "state", "FAKE_STATE")
    with pytest.raises(CprDistortionStepError) as exc_rg:
        cpr_distortion_diagnostics(qc_ok, case_tag="RG_FAKE", review_graph=rg_fake)
    assert "FAKE_STATE" not in str(exc_rg.value)

    # P3-2 (b): Standalone CprSliceSiteResult enforces true_corrected_width_mm <= measured_buccolingual_width_mm!
    with pytest.raises(CprDistortionQCError):
        CprSliceSiteResult(
            site_id="S_BAD_W",
            closest_segment_index=0,
            distance_to_arch_mm=0.0,
            obliquity_deg=10.0,
            width_exaggeration_pct=1.5,
            measured_buccolingual_width_mm=5.0,
            true_corrected_width_mm=6.0,
        )
