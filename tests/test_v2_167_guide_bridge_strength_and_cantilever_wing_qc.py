"""V2-167 (BSP-M6-15): Regression & adversarial verification suite for surgical
guide inter-sleeve bridge wall strength, resin cross-section mechanics & distal
free-end cantilever wing flexural deflection QC.
"""
from __future__ import annotations

from collections import UserList, deque
import copy
import dataclasses
import inspect
import json
import math
import os
from pathlib import Path
import sys
import unicodedata

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG_DIR = _ROOT / "slicer" / "ImplantVN"
if str(_SLICER_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_SLICER_PKG_DIR))

import ivn.phi_f06_guard as phi_guard
import ivn.guide_bridge_strength_qc as gbs_mod
from ivn.guide_bridge_strength_qc import (
    CantileverWingMeasurement,
    DistalCantileverWingSpec,
    GUIDE_BRIDGE_STRENGTH_FAILURE_REASONS,
    GUIDE_BRIDGE_STRENGTH_FAILURE_REASON_SET,
    GuideBridgeStrengthError,
    GuideBridgeStrengthQC,
    GuideBridgeStrengthThresholds,
    GuideResinMechanicsSpec,
    GuideSleeveHousingSpec,
    InterSleeveBridgePairMeasurement,
    compute_cylinder_pair_wall_clearance_mm,
    evaluate_guide_bridge_strength_qc,
)
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic.guide_bridge_strength_step import (
    GuideBridgeStrengthStepError,
    guide_bridge_strength_diagnostics,
)


def _default_resin() -> GuideResinMechanicsSpec:
    return GuideResinMechanicsSpec(
        resin_code="SG-CLEAR-2500",
        flexural_modulus_mpa=2500.0,
        flexural_strength_mpa=80.0,
    )


def _default_thresholds() -> GuideBridgeStrengthThresholds:
    return GuideBridgeStrengthThresholds(
        min_inter_sleeve_bridge_wall_mm=1.2,
        max_cantilever_wing_span_mm=12.0,
        max_wing_deflection_mm=0.25,
        max_induced_apical_error_mm=0.50,
        max_wing_bending_stress_ratio=0.35,
        min_supporting_teeth_for_free_end=3,
    )


def _stiff_housings() -> tuple[GuideSleeveHousingSpec, GuideSleeveHousingSpec]:
    return (
        GuideSleeveHousingSpec(
            site_id="SITE-46",
            center_lps=(10.0, 20.0, 5.0),
            axis_lps=(0.0, 0.0, 1.0),
            outer_housing_radius_mm=3.0,
            sleeve_height_mm=5.0,
            drill_reach_to_apex_mm=18.0,
        ),
        GuideSleeveHousingSpec(
            site_id="SITE-47",
            center_lps=(18.5, 20.0, 5.0),
            axis_lps=(0.0, 0.0, 1.0),
            outer_housing_radius_mm=3.0,
            sleeve_height_mm=5.0,
            drill_reach_to_apex_mm=16.0,
        ),
    )


def _stiff_wing() -> DistalCantileverWingSpec:
    return DistalCantileverWingSpec(
        wing_id="WING-DISTAL-46",
        anchor_fulcrum_lps=(10.0, 20.0, 5.0),
        loaded_sleeve_lps=(18.0, 20.0, 5.0),
        wing_width_mm=10.0,
        wing_thickness_mm=3.5,
        axial_drill_load_n=15.0,
        supporting_tooth_count=3,
        has_mucosa_stop_or_pin=False,
    )


def _rot_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def _transform_point(p: tuple[float, float, float], r: np.ndarray, t: np.ndarray) -> tuple[float, float, float]:
    out = r @ np.asarray(p, dtype=np.float64) + t
    return (float(out[0]), float(out[1]), float(out[2]))


def _transform_vec(v: tuple[float, float, float], r: np.ndarray) -> tuple[float, float, float]:
    out = r @ np.asarray(v, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _transform_housing(
    h: GuideSleeveHousingSpec, r: np.ndarray, t: np.ndarray
) -> GuideSleeveHousingSpec:
    return GuideSleeveHousingSpec(
        site_id=h.site_id,
        center_lps=_transform_point(h.center_lps, r, t),
        axis_lps=_transform_vec(h.axis_lps, r),
        outer_housing_radius_mm=h.outer_housing_radius_mm,
        sleeve_height_mm=h.sleeve_height_mm,
        drill_reach_to_apex_mm=h.drill_reach_to_apex_mm,
    )


def _transform_wing(
    w: DistalCantileverWingSpec, r: np.ndarray, t: np.ndarray
) -> DistalCantileverWingSpec:
    return DistalCantileverWingSpec(
        wing_id=w.wing_id,
        anchor_fulcrum_lps=_transform_point(w.anchor_fulcrum_lps, r, t),
        loaded_sleeve_lps=_transform_point(w.loaded_sleeve_lps, r, t),
        wing_width_mm=w.wing_width_mm,
        wing_thickness_mm=w.wing_thickness_mm,
        axial_drill_load_n=w.axial_drill_load_n,
        supporting_tooth_count=w.supporting_tooth_count,
        has_mucosa_stop_or_pin=w.has_mucosa_stop_or_pin,
    )


# =============================================================================
# 1. Exact Analytical Mechanics & Pass / Fail Scenarios
# =============================================================================


def test_analytical_stiff_resin_guide_passes_exact_formulas() -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    housings = _stiff_housings()
    wing = _stiff_wing()

    qc = evaluate_guide_bridge_strength_qc(
        resin, housings, [wing], thresholds=thr, case_id="GBS-46"
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.n_housings == 2
    assert qc.n_housing_pairs == 1
    assert qc.n_wings == 1
    assert qc.frame == "CBCT_LPS"
    assert qc.units == "mm"
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.phi_free is True
    assert qc.mechanical_test_verified is False

    # Parallel housings separated by 8.5 mm with radii 3.0 + 3.0 -> 2.5 mm exact bridge wall
    assert qc.min_inter_sleeve_bridge_wall_mm == pytest.approx(2.5, abs=1e-13)
    assert qc.per_pair[0].center_distance_mm == pytest.approx(8.5, abs=1e-13)
    assert qc.per_pair[0].inter_axis_angle_deg == pytest.approx(0.0, abs=1e-13)
    assert qc.per_pair[0].housings_overlapping is False
    assert qc.per_pair[0].passed_bridge_wall is True

    # Hand-computed Euler-Bernoulli cantilever mechanics (E=2500 MPa, w=10, t=3.5, L=8, F=15, reach=18)
    expected_i = 10.0 * (3.5 ** 3) / 12.0
    expected_z = 10.0 * (3.5 ** 2) / 6.0
    expected_delta = 15.0 * (8.0 ** 3) / (3.0 * 2500.0 * expected_i)
    expected_theta = 15.0 * (8.0 ** 2) / (2.0 * 2500.0 * expected_i)
    expected_apex = math.hypot(expected_delta, 18.0 * math.sin(expected_theta))
    expected_stress = (15.0 * 8.0) / expected_z
    expected_sr = expected_stress / 80.0

    wm = qc.per_wing[0]
    assert wm.cantilever_span_mm == pytest.approx(8.0, abs=1e-13)
    assert wm.moment_of_inertia_mm4 == pytest.approx(expected_i, rel=1e-13)
    assert wm.section_modulus_mm3 == pytest.approx(expected_z, rel=1e-13)
    assert wm.tip_deflection_mm == pytest.approx(expected_delta, rel=1e-13)
    assert wm.bending_slope_rad == pytest.approx(expected_theta, rel=1e-13)
    assert wm.bending_slope_deg == pytest.approx(math.degrees(expected_theta), rel=1e-13)
    assert wm.max_drill_reach_mm == pytest.approx(18.0, abs=1e-13)
    assert wm.induced_apical_error_mm == pytest.approx(expected_apex, rel=1e-13)
    assert wm.bending_stress_mpa == pytest.approx(expected_stress, rel=1e-13)
    assert wm.bending_stress_ratio == pytest.approx(expected_sr, rel=1e-13)
    assert wm.support_adequate is True
    assert wm.passed_wing is True

    # Serialization & chairside wrapper roundtrip
    d = qc.to_dict()
    assert json.loads(json.dumps(d, allow_nan=False))["status"] == "PASS"

    diag = guide_bridge_strength_diagnostics([qc], case_tag="Hàm dưới: răng 46")
    assert diag["status"] == "PASS"
    assert diag["overall_status"] == "PASS"
    assert diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["mechanical_test_verified"] is False
    assert diag["case_tag"] == "Hàm dưới: răng 46"
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


def test_adjacent_housings_too_close_parallel_overlapping_and_skew_fail() -> None:
    resin = _default_resin()
    thr = _default_thresholds()

    # Case A: Parallel housings separated by 6.8 mm, radii 3.0 + 3.0 -> wall 0.8 mm < 1.2 mm
    h_close = (
        GuideSleeveHousingSpec("S45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 14.0),
        GuideSleeveHousingSpec("S46", (6.8, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 14.0),
    )
    qc_close = evaluate_guide_bridge_strength_qc(resin, h_close, [], thresholds=thr, case_id="CLOSE-PAR")
    assert qc_close.status == "FAIL"
    assert qc_close.passed is False
    assert qc_close.failure_reasons == ("INTER_SLEEVE_BRIDGE_TOO_THIN",)
    assert qc_close.min_inter_sleeve_bridge_wall_mm == pytest.approx(0.8, abs=1e-12)
    assert qc_close.max_cantilever_wing_span_mm is None
    assert qc_close.min_wing_supporting_teeth is None

    # Case B: Fused/overlapping housings -> 0.0 mm wall clearance, overlapping=True
    h_ov = (
        GuideSleeveHousingSpec("S45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 14.0),
        GuideSleeveHousingSpec("S46", (5.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 14.0),
    )
    qc_ov = evaluate_guide_bridge_strength_qc(resin, h_ov, [], thresholds=thr, case_id="OVERLAP-PAR")
    assert qc_ov.status == "FAIL"
    assert qc_ov.failure_reasons == ("INTER_SLEEVE_BRIDGE_TOO_THIN",)
    assert qc_ov.min_inter_sleeve_bridge_wall_mm == 0.0
    assert qc_ov.per_pair[0].housings_overlapping is True

    # Case C: Skew/converging sleeves whose centers are 7.5 mm apart (parallel would give 1.5 mm PASS),
    # but a 25 deg inward tilt brings their rims closer than 1.2 mm -> continuous 3D cylinder catches it!
    tilt = math.radians(25.0)
    h_skew = (
        GuideSleeveHousingSpec("S45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 8.0, 15.0),
        GuideSleeveHousingSpec(
            "S46", (7.5, 0.0, 0.0), (-math.sin(tilt), 0.0, math.cos(tilt)), 3.0, 8.0, 15.0
        ),
    )
    qc_skew = evaluate_guide_bridge_strength_qc(resin, h_skew, [], thresholds=thr, case_id="SKEW-CONVERGE")
    # Analytic check: top rim of S46 shifts inward toward S45 by 4*sin(25) + 3*cos(25) - 3 = 1.409 mm
    # Wait: top point of S46 closest to S45 is at x = 7.5 - 4*sin(25) - 3*cos(25) = 3.0903 mm,
    # z = 4*cos(25) - 3*sin(25) = 2.357 mm in [-4, 4], so exact distance to S45 lateral wall (x=3.0) is 0.0903 mm!
    expected_skew_clr = 7.5 - 4.0 * math.sin(tilt) - 3.0 * math.cos(tilt) - 3.0
    assert qc_skew.min_inter_sleeve_bridge_wall_mm == pytest.approx(expected_skew_clr, abs=1e-11)
    assert qc_skew.status == "FAIL"
    assert qc_skew.failure_reasons == ("INTER_SLEEVE_BRIDGE_TOO_THIN",)
    assert compute_cylinder_pair_wall_clearance_mm(h_skew[0], h_skew[1]) == pytest.approx(
        expected_skew_clr, abs=1e-11
    )


def test_long_thin_distal_wing_triggers_all_four_beam_failures() -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    single_housing = (
        GuideSleeveHousingSpec("S47", (18.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 18.0),
    )
    thin_long_wing = DistalCantileverWingSpec(
        wing_id="W-LONG-THIN",
        anchor_fulcrum_lps=(0.0, 0.0, 0.0),
        loaded_sleeve_lps=(18.0, 0.0, 0.0),
        wing_width_mm=8.0,
        wing_thickness_mm=2.0,
        axial_drill_load_n=25.0,
        supporting_tooth_count=3,
        has_mucosa_stop_or_pin=False,
    )

    qc = evaluate_guide_bridge_strength_qc(
        resin, single_housing, [thin_long_wing], thresholds=thr, case_id="LONG-THIN"
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.min_inter_sleeve_bridge_wall_mm is None
    assert qc.failure_reasons == (
        "CANTILEVER_WING_SPAN_EXCEEDED",
        "CANTILEVER_WING_DEFLECTION_EXCEEDED",
        "INDUCED_APICAL_DEVIATION_EXCEEDED",
        "WING_BENDING_STRESS_EXCEEDED",
    )
    assert qc.max_cantilever_wing_span_mm == pytest.approx(18.0, abs=1e-12)
    assert qc.max_wing_deflection_mm == pytest.approx(3.645, rel=1e-12)
    assert qc.max_wing_bending_stress_ratio == pytest.approx(84.375 / 80.0, rel=1e-12)


def test_extreme_overdeflection_apical_error_remains_monotone_above_half_pi() -> None:
    # Ensure theta > pi/2 never wraps sin(theta) back toward zero!
    resin = GuideResinMechanicsSpec("FLEX-RESIN", 500.0, 50.0)
    thr = _default_thresholds()
    housing = (GuideSleeveHousingSpec("S47", (20.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 20.0),)
    noodle_wing = DistalCantileverWingSpec(
        wing_id="W-NOODLE",
        anchor_fulcrum_lps=(0.0, 0.0, 0.0),
        loaded_sleeve_lps=(20.0, 0.0, 0.0),
        wing_width_mm=4.0,
        wing_thickness_mm=0.8,
        axial_drill_load_n=40.0,
        supporting_tooth_count=4,
        has_mucosa_stop_or_pin=False,
    )
    qc = evaluate_guide_bridge_strength_qc(resin, housing, [noodle_wing], thresholds=thr, case_id="NOODLE")
    wm = qc.per_wing[0]
    assert wm.bending_slope_rad > math.pi
    # Saturated lateral term = max_reach * sin(pi/2) = 20.0 mm
    assert wm.induced_apical_error_mm == pytest.approx(math.hypot(wm.tip_deflection_mm, 20.0), rel=1e-13)


def test_free_end_support_fails_with_one_tooth_and_passes_with_pin_or_mucosa_stop() -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    housings = _stiff_housings()

    wing_unsupported = DistalCantileverWingSpec(
        wing_id="W-UNSUP",
        anchor_fulcrum_lps=(10.0, 20.0, 5.0),
        loaded_sleeve_lps=(18.0, 20.0, 5.0),
        wing_width_mm=10.0,
        wing_thickness_mm=3.5,
        axial_drill_load_n=15.0,
        supporting_tooth_count=1,
        has_mucosa_stop_or_pin=False,
    )
    qc_fail = evaluate_guide_bridge_strength_qc(
        resin, housings, [wing_unsupported], thresholds=thr, case_id="UNSUP-1T"
    )
    assert qc_fail.status == "FAIL"
    assert qc_fail.failure_reasons == ("INSUFFICIENT_FREE_END_SUPPORT",)
    assert qc_fail.per_wing[0].support_adequate is False

    wing_stabilized = DistalCantileverWingSpec(
        wing_id="W-PINNED",
        anchor_fulcrum_lps=(10.0, 20.0, 5.0),
        loaded_sleeve_lps=(18.0, 20.0, 5.0),
        wing_width_mm=10.0,
        wing_thickness_mm=3.5,
        axial_drill_load_n=15.0,
        supporting_tooth_count=1,
        has_mucosa_stop_or_pin=True,
    )
    qc_pass = evaluate_guide_bridge_strength_qc(
        resin, housings, [wing_stabilized], thresholds=thr, case_id="PINNED-1T"
    )
    assert qc_pass.status == "PASS"
    assert qc_pass.passed is True
    assert qc_pass.failure_reasons == ()
    assert qc_pass.per_wing[0].support_adequate is True


# =============================================================================
# 2. 16x SE(3) 1000 mm Invariance, Scale-Aware ULP Boundary & Permutation
# =============================================================================


def test_16x_se3_1000mm_invariance_and_ulp_boundary_stability() -> None:
    resin = _default_resin()
    # Include parallel pair, tilted skew pair, AND exact 90-degree orthogonal pair + 2 distal wings
    housings = (
        GuideSleeveHousingSpec("S44", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.8, 6.0, 15.0),
        GuideSleeveHousingSpec("S45", (7.5, 0.5, 0.2), (0.18, -0.09, 0.9795407), 2.9, 6.0, 17.0),
        GuideSleeveHousingSpec("S46", (16.0, 2.0, -1.0), (1.0, 0.0, 0.0), 2.7, 5.5, 19.0),
    )
    wings = (
        DistalCantileverWingSpec(
            "W-A", (0.0, 0.0, 0.0), (7.5, 0.5, 0.2), 9.5, 3.2, 16.0, 3, False
        ),
        DistalCantileverWingSpec(
            "W-B", (7.5, 0.5, 0.2), (16.0, 2.0, -1.0), 10.5, 3.6, 18.0, 2, True
        ),
    )
    # First evaluate with generous thresholds to obtain exact reference values
    ref_thr = GuideBridgeStrengthThresholds(
        min_inter_sleeve_bridge_wall_mm=0.5,
        max_cantilever_wing_span_mm=25.0,
        max_wing_deflection_mm=2.0,
        max_induced_apical_error_mm=5.0,
        max_wing_bending_stress_ratio=2.0,
        min_supporting_teeth_for_free_end=3,
    )
    ref = evaluate_guide_bridge_strength_qc(resin, housings, wings, thresholds=ref_thr, case_id="SE3-REF")
    assert ref.min_inter_sleeve_bridge_wall_mm is not None
    assert ref.max_cantilever_wing_span_mm is not None
    assert ref.max_wing_deflection_mm is not None
    assert ref.max_induced_apical_error_mm is not None
    assert ref.max_wing_bending_stress_ratio is not None

    # Exact-boundary thresholds: MUST PASS across all 16 SE(3) 1000 mm poses via 1e-9*|thr|
    exact_thr = GuideBridgeStrengthThresholds(
        min_inter_sleeve_bridge_wall_mm=ref.min_inter_sleeve_bridge_wall_mm,
        max_cantilever_wing_span_mm=ref.max_cantilever_wing_span_mm,
        max_wing_deflection_mm=ref.max_wing_deflection_mm,
        max_induced_apical_error_mm=ref.max_induced_apical_error_mm,
        max_wing_bending_stress_ratio=ref.max_wing_bending_stress_ratio,
        min_supporting_teeth_for_free_end=3,
    )
    # Tighter-by-1e-6 thresholds: MUST FAIL all 5 continuous checks across all 16 poses
    tight_thr = GuideBridgeStrengthThresholds(
        min_inter_sleeve_bridge_wall_mm=ref.min_inter_sleeve_bridge_wall_mm + 1e-6,
        max_cantilever_wing_span_mm=ref.max_cantilever_wing_span_mm - 1e-6,
        max_wing_deflection_mm=ref.max_wing_deflection_mm - 1e-6,
        max_induced_apical_error_mm=ref.max_induced_apical_error_mm - 1e-6,
        max_wing_bending_stress_ratio=ref.max_wing_bending_stress_ratio - 1e-6,
        min_supporting_teeth_for_free_end=3,
    )

    poses = [
        ((0, 0, 0), (1000.0, 0.0, 0.0)),
        ((0, 0, 0), (-1000.0, 1000.0, -1000.0)),
        ((15, 25, 35), (1000.0, -1000.0, 1000.0)),
        ((45, -60, 120), (-1000.0, -1000.0, 1000.0)),
        ((90, 0, 0), (850.0, 920.0, -770.0)),
        ((0, 90, 0), (-910.0, 640.0, 990.0)),
        ((0, 0, 90), (1000.0, 1000.0, 1000.0)),
        ((180, 0, 0), (-1000.0, 0.0, -1000.0)),
        ((33, 71, 149), (725.5, -834.25, 912.75)),
        ((-127, 43, -88), (-612.125, 998.5, -455.25)),
        ((212, -135, 67), (999.9, -999.9, 500.5)),
        ((-17, 179, -11), (1000.0, 500.0, -1000.0)),
        ((61, 19, 273), (-888.0, -777.0, -666.0)),
        ((-83, -49, 194), (555.0, 888.0, -999.0)),
        ((129, -91, -152), (-950.0, 420.0, 870.0)),
        ((359.5, 0.5, 180.5), (1000.0, -1000.0, -1000.0)),
    ]
    assert len(poses) == 16

    for idx, (angles, trans) in enumerate(poses):
        rmat = _rot_matrix(*angles)
        tvec = np.asarray(trans, dtype=np.float64)
        h_tr = tuple(_transform_housing(h, rmat, tvec) for h in housings)
        w_tr = tuple(_transform_wing(w, rmat, tvec) for w in wings)

        qc_exact = evaluate_guide_bridge_strength_qc(
            resin, h_tr, w_tr, thresholds=exact_thr, case_id=f"SE3-EX-{idx}"
        )
        assert qc_exact.status == "PASS", f"pose {idx} flipped at exact ULP boundary: {qc_exact.failure_reasons}"
        assert abs(qc_exact.min_inter_sleeve_bridge_wall_mm - ref.min_inter_sleeve_bridge_wall_mm) < 1e-11
        assert abs(qc_exact.max_cantilever_wing_span_mm - ref.max_cantilever_wing_span_mm) < 1e-11
        assert abs(qc_exact.max_wing_deflection_mm - ref.max_wing_deflection_mm) < 1e-11
        assert abs(qc_exact.max_induced_apical_error_mm - ref.max_induced_apical_error_mm) < 1e-11
        assert abs(qc_exact.max_wing_bending_stress_ratio - ref.max_wing_bending_stress_ratio) < 1e-11

        qc_tight = evaluate_guide_bridge_strength_qc(
            resin, h_tr, w_tr, thresholds=tight_thr, case_id=f"SE3-TI-{idx}"
        )
        assert qc_tight.status == "FAIL"
        assert qc_tight.failure_reasons == (
            "INTER_SLEEVE_BRIDGE_TOO_THIN",
            "CANTILEVER_WING_SPAN_EXCEEDED",
            "CANTILEVER_WING_DEFLECTION_EXCEEDED",
            "INDUCED_APICAL_DEVIATION_EXCEEDED",
            "WING_BENDING_STRESS_EXCEEDED",
        )


def test_permutation_invariance_is_bit_identical() -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    h1, h2 = _stiff_housings()
    h3 = GuideSleeveHousingSpec("SITE-45", (1.0, 20.0, 5.0), (0.1, 0.0, 0.9949874), 2.8, 5.0, 15.0)
    w1 = _stiff_wing()
    w2 = DistalCantileverWingSpec(
        "WING-DISTAL-45", (1.0, 20.0, 5.0), (10.0, 20.0, 5.0), 10.0, 3.5, 14.0, 4, False
    )

    qc_a = evaluate_guide_bridge_strength_qc(resin, [h1, h2, h3], [w1, w2], thresholds=thr, case_id="PERM")
    qc_b = evaluate_guide_bridge_strength_qc(resin, [h3, h2, h1], [w2, w1], thresholds=thr, case_id="PERM")
    qc_c = evaluate_guide_bridge_strength_qc(resin, (h2, h3, h1), (w2, w1), thresholds=thr, case_id="PERM")
    assert qc_a == qc_b
    assert qc_a == qc_c


# =============================================================================
# 3. Extreme Axis Scaling (1e200 / 1e-320), Input Validation & NFC/NFD/NFKC Dupes
# =============================================================================


def test_axis_scale_safety_1e200_and_1e_minus_320() -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    h_unit = _stiff_housings()
    h_extreme = (
        GuideSleeveHousingSpec("SITE-46", (10.0, 20.0, 5.0), (0.0, 0.0, 1e200), 3.0, 5.0, 18.0),
        GuideSleeveHousingSpec("SITE-47", (18.5, 20.0, 5.0), (0.0, 0.0, 1e-320), 3.0, 5.0, 16.0),
    )
    qc_u = evaluate_guide_bridge_strength_qc(resin, h_unit, [_stiff_wing()], thresholds=thr, case_id="AX-U")
    qc_e = evaluate_guide_bridge_strength_qc(resin, h_extreme, [_stiff_wing()], thresholds=thr, case_id="AX-E")
    assert qc_e.status == "PASS"
    assert qc_e.min_inter_sleeve_bridge_wall_mm == pytest.approx(qc_u.min_inter_sleeve_bridge_wall_mm, abs=1e-14)
    assert qc_e.per_pair[0].inter_axis_angle_deg == pytest.approx(0.0, abs=1e-14)

    # Chairside wrapper must also accept 1e200 and 1e-320 axes cleanly
    diag = guide_bridge_strength_diagnostics([qc_e], case_tag="EXTREME-AXIS")
    assert diag["status"] == "PASS"


def test_numeric_container_and_vacuous_input_rejection() -> None:
    resin = _default_resin()
    thr = _default_thresholds()

    class EvilFloat(float):
        pass

    class EvilInt(int):
        pass

    # Bool / NaN / Inf / oversized int / subclass rejection
    for bad_val in (True, False, np.bool_(True), float("nan"), float("inf"), -1.0, 0.0, 10**400, EvilFloat(2500.0)):
        with pytest.raises(GuideBridgeStrengthError):
            GuideResinMechanicsSpec("R1", bad_val, 80.0)  # type: ignore[arg-type]

    # Bad vector containers & nested bools
    for bad_vec in (
        (0.0, 0.0, True),
        [0.0, 0.0, np.bool_(True)],
        np.array([0.0, 0.0, True], dtype=object),
        np.array([True, False, False], dtype=np.bool_),
        UserList([0.0, 0.0, 1.0]),
        deque([0.0, 0.0, 1.0]),
        (0.0, 0.0, 0.0),
        (1.0, 2.0),
    ):
        with pytest.raises(GuideBridgeStrengthError):
            GuideSleeveHousingSpec("S1", (0.0, 0.0, 0.0), bad_vec, 3.0, 5.0, 15.0)  # type: ignore[arg-type]

    # Coincident anchor and loaded sleeve points rejected
    with pytest.raises(GuideBridgeStrengthError):
        DistalCantileverWingSpec("W1", (5.0, 5.0, 5.0), (5.0, 5.0, 5.0), 10.0, 3.0, 15.0, 3, False)

    # Non-exact int/bool on tooth count and mucosa stop
    for bad_teeth in (True, np.bool_(True), 3.0, -1, EvilInt(3)):
        with pytest.raises(GuideBridgeStrengthError):
            DistalCantileverWingSpec("W1", (0.0, 0.0, 0.0), (8.0, 0.0, 0.0), 10.0, 3.0, 15.0, bad_teeth, False)  # type: ignore[arg-type]
    with pytest.raises(GuideBridgeStrengthError):
        DistalCantileverWingSpec("W1", (0.0, 0.0, 0.0), (8.0, 0.0, 0.0), 10.0, 3.0, 15.0, 3, 1)  # type: ignore[arg-type]

    # Empty housings OR vacuous 1-housing + 0-wing rejected fail-closed
    with pytest.raises(GuideBridgeStrengthError):
        evaluate_guide_bridge_strength_qc(resin, [], [_stiff_wing()], thresholds=thr)
    with pytest.raises(GuideBridgeStrengthError):
        evaluate_guide_bridge_strength_qc(resin, [_stiff_housings()[0]], [], thresholds=thr)
    with pytest.raises(GuideBridgeStrengthError):
        evaluate_guide_bridge_strength_qc(resin, UserList(_stiff_housings()), [], thresholds=thr)  # type: ignore[arg-type]
    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics([])


def test_nfc_nfd_nfkc_duplicate_id_rejection() -> None:
    resin = _default_resin()
    thr = _default_thresholds()

    nfc_site = unicodedata.normalize("NFC", "Răng 46")
    nfd_site = unicodedata.normalize("NFD", "Răng 46")
    assert nfc_site != nfd_site

    # Duplicate site_id (NFC vs NFD)
    h_dup = (
        GuideSleeveHousingSpec(nfc_site, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 16.0),
        GuideSleeveHousingSpec(nfd_site, (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 16.0),
    )
    with pytest.raises(GuideBridgeStrengthError, match="DUPLICATE_SITE_ID"):
        evaluate_guide_bridge_strength_qc(resin, h_dup, [], thresholds=thr)

    # Duplicate wing_id (NFC vs NFD)
    w_dup = (
        DistalCantileverWingSpec(nfc_site, (0.0, 0.0, 0.0), (8.0, 0.0, 0.0), 10.0, 3.5, 15.0, 3, False),
        DistalCantileverWingSpec(nfd_site, (0.0, 0.0, 0.0), (9.0, 0.0, 0.0), 10.0, 3.5, 15.0, 3, False),
    )
    with pytest.raises(GuideBridgeStrengthError, match="DUPLICATE_WING_ID"):
        evaluate_guide_bridge_strength_qc(resin, _stiff_housings(), w_dup, thresholds=thr)

    # Duplicate case_id (NFC vs NFD) across qc_results in chairside diagnostics
    qc1 = evaluate_guide_bridge_strength_qc(resin, _stiff_housings(), [_stiff_wing()], thresholds=thr, case_id=nfc_site)
    qc2 = evaluate_guide_bridge_strength_qc(resin, _stiff_housings(), [_stiff_wing()], thresholds=thr, case_id=nfd_site)
    with pytest.raises(GuideBridgeStrengthStepError, match="DUPLICATE_CASE_ID"):
        guide_bridge_strength_diagnostics([qc1, qc2], case_tag="DUP-CASE")


# =============================================================================
# 4. Anti-Tampering, Monkeypatch Immunity, PHI/F06 Zero-Echo & ReviewGraph
# =============================================================================


def test_anti_tampering_forged_pass_evilstr_property_and_monkeypatch(monkeypatch: pytest.MonkeyPatch) -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    h_fail = (
        GuideSleeveHousingSpec("S45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 15.0),
        GuideSleeveHousingSpec("S46", (6.5, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 15.0),
    )
    fail_qc = evaluate_guide_bridge_strength_qc(resin, h_fail, [], thresholds=thr, case_id="FAIL-QC")
    assert fail_qc.status == "FAIL"

    # 1. dataclasses.replace forging PASS is caught immediately
    with pytest.raises(GuideBridgeStrengthError):
        dataclasses.replace(fail_qc, status="PASS", passed=True, failure_reasons=())

    # 2. EvilStr subclass rejected across core & step
    class EvilStr(str):
        pass

    with pytest.raises(GuideBridgeStrengthError):
        GuideResinMechanicsSpec(EvilStr("SG-2500"), 2500.0, 80.0)
    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics([fail_qc], case_tag=EvilStr("case"))

    # 3. Subclass of GuideBridgeStrengthQC rejected
    class ForgedQC(GuideBridgeStrengthQC):
        pass

    forged_sub = object.__new__(ForgedQC)
    forged_sub.__dict__.update(fail_qc.__dict__)
    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics([forged_sub])

    # 4. Class @property shadowing rejected
    try:
        monkeypatch.setattr(GuideBridgeStrengthQC, "passed", property(lambda self: True), raising=False)
        with pytest.raises(GuideBridgeStrengthError):
            GuideBridgeStrengthQC.validate(fail_qc)
        with pytest.raises(GuideBridgeStrengthStepError):
            guide_bridge_strength_diagnostics([fail_qc])
    finally:
        monkeypatch.undo()

    # 5. Monkeypatching GuideBridgeStrengthQC.validate to a no-op + raw __dict__ forgery is STILL caught
    monkeypatch.setattr(GuideBridgeStrengthQC, "validate", lambda self: None)
    forged_raw = object.__new__(GuideBridgeStrengthQC)
    forged_raw.__dict__.update(fail_qc.__dict__)
    forged_raw.__dict__["status"] = "PASS"
    forged_raw.__dict__["passed"] = True
    forged_raw.__dict__["failure_reasons"] = ()
    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics([forged_raw])

    # 6. Monkeypatching ivn.phi_f06_guard.validate_clean_identifier after import cannot weaken bound guards
    monkeypatch.setattr(phi_guard, "validate_clean_identifier", lambda v, **kw: str(v))
    with pytest.raises(GuideBridgeStrengthError):
        GuideResinMechanicsSpec("HU=850", 2500.0, 80.0)
    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics([fail_qc], case_tag="StudyInstanceUID")


def test_zero_duplicated_phi_f06_regexes_in_new_modules() -> None:
    core_src = inspect.getsource(gbs_mod)
    step_src = Path(
        _ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "guide_bridge_strength_step.py"
    ).read_text(encoding="utf-8")
    for src in (core_src, step_src):
        assert "re.compile" not in src
        assert "from ivn.phi_f06_guard import" in src


def test_phi_dicom_f06_zero_echo_and_clean_vietnamese_labels() -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    housings = _stiff_housings()
    wing = _stiff_wing()
    qc = evaluate_guide_bridge_strength_qc(
        resin, housings, [wing], thresholds=thr, case_id="Hàm dưới: răng 46"
    )
    assert qc.status == "PASS"

    dirty_payloads = [
        "patient_name=Nguyen Van A",
        "MRN-987654321",
        "PatientName",
        "StudyInstanceUID",
        "AccessionNumber",
        "HU=850",
        "Hounsfield 720",
        "gray value 600",
        "mật độ xương",
        "Misch D2",
        "C:\\Users\\clinic\\guide.stl",
    ]
    for payload in dirty_payloads:
        with pytest.raises(GuideBridgeStrengthError) as exc_core:
            GuideResinMechanicsSpec(payload, 2500.0, 80.0)
        assert payload not in str(exc_core.value)

        with pytest.raises(GuideBridgeStrengthStepError) as exc_step:
            guide_bridge_strength_diagnostics([qc], case_tag=payload)
        assert payload not in str(exc_step.value)


def test_review_graph_strict_immutability_and_type_check() -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    qc = evaluate_guide_bridge_strength_qc(resin, _stiff_housings(), [_stiff_wing()], thresholds=thr)

    rg = ReviewGraph()
    rg.add(Artifact("seg", "segmentation"))
    rg.add(Artifact("plan", "implant_plan", depends_on=["seg"]))
    rg.transition("seg", "under_review", by="dr.minh")
    rg.transition("seg", "approved", by="dr.minh")

    snap_a = copy.deepcopy(rg.a)
    snap_log = copy.deepcopy(rg.log)

    diag = guide_bridge_strength_diagnostics([qc], case_tag="RG-IMMUTABLE", review_graph=rg)
    assert diag["review_graph"]["attached"] is True
    assert diag["review_graph"]["mutated"] is False
    assert diag["review_graph"]["n_artifacts"] == 2
    assert diag["review_graph"]["n_log_entries"] == len(snap_log)
    assert rg.a == snap_a
    assert rg.log == snap_log

    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics([qc], case_tag="BAD-RG", review_graph={"a": {}, "log": []})


# =============================================================================
# 5. Real CBCT Bundle Smoke (real_lower & real_upper)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_cbct_bundle_smoke_and_se3_stability(case_key: str) -> None:
    if not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"):
        default_dir = Path("/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles")
        if default_dir.is_dir():
            os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = str(default_dir)

    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    shape = bundle.volume_data.shape
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    assert affine.shape == (4, 4)

    # Derive real LPS arch anchor coordinates inside the actual CBCT volume bounding box
    center_ijk = np.array([0.5 * shape[0], 0.5 * shape[1], 0.5 * shape[2], 1.0], dtype=np.float64)
    center_lps = (affine @ center_ijk)[:3]
    p0 = (float(center_lps[0]), float(center_lps[1]), float(center_lps[2]))
    p1 = (float(center_lps[0] + 8.5), float(center_lps[1]), float(center_lps[2]))

    resin = _default_resin()
    thr = _default_thresholds()
    housings = (
        GuideSleeveHousingSpec(f"{case_key}-S1", p0, (0.0, 0.0, 1.0), 3.0, 5.0, 16.0),
        GuideSleeveHousingSpec(f"{case_key}-S2", p1, (0.05, 0.0, 0.9987492), 3.0, 5.0, 16.0),
    )
    wing = DistalCantileverWingSpec(
        f"{case_key}-W1", p0, p1, 10.0, 3.5, 15.0, 3, False
    )

    qc = evaluate_guide_bridge_strength_qc(resin, housings, [wing], thresholds=thr, case_id=f"CASE-{case_key}")
    assert qc.status == "PASS"
    assert qc.min_inter_sleeve_bridge_wall_mm is not None and qc.min_inter_sleeve_bridge_wall_mm > 1.2

    diag = guide_bridge_strength_diagnostics([qc], case_tag=f"real-{case_key}")
    assert diag["status"] == "PASS"
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)

    # Verify SE(3) +1000 mm stability on the real CBCT coordinates
    rmat = _rot_matrix(29.0, -41.0, 73.0)
    tvec = np.array([1000.0, -1000.0, 1000.0], dtype=np.float64)
    qc_tr = evaluate_guide_bridge_strength_qc(
        resin,
        tuple(_transform_housing(h, rmat, tvec) for h in housings),
        (_transform_wing(wing, rmat, tvec),),
        thresholds=thr,
        case_id=f"CASE-{case_key}-SE3",
    )
    assert qc_tr.status == qc.status
    assert abs(qc_tr.min_inter_sleeve_bridge_wall_mm - qc.min_inter_sleeve_bridge_wall_mm) < 1e-11
    assert abs(qc_tr.max_induced_apical_error_mm - qc.max_induced_apical_error_mm) < 1e-11


# =============================================================================
# 6. AUDIT-V2167 Regression Suite (P0-1, P1-1, P1-2, P2-1, P2-2, P2-3, P3-1)
# =============================================================================


def test_p0_1_endcap_normal_parallel_to_axis_symmetry_and_se3_1000mm_invariance() -> None:
    resin = _default_resin()
    thr = _default_thresholds()

    # 1. Clinical 30 deg tilted pair (exact analytic clearance = 2.000000 mm): symmetric A<->B
    ang30 = math.radians(30.0)
    c30, s30 = math.cos(ang30), math.sin(ang30)
    ha = GuideSleeveHousingSpec("SITE-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 6.0, 16.0)
    hb = GuideSleeveHousingSpec("SITE-46", (3.0 + 5.0 * s30, 0.0, 3.0 + 5.0 * c30), (s30, 0.0, c30), 3.0, 6.0, 16.0)
    d_ab = compute_cylinder_pair_wall_clearance_mm(ha, hb)
    d_ba = compute_cylinder_pair_wall_clearance_mm(hb, ha)
    assert abs(d_ab - 2.0) < 1e-12
    assert abs(d_ba - 2.0) < 1e-12
    assert abs(d_ab - d_ba) < 1e-12
    qc_30 = evaluate_guide_bridge_strength_qc(resin, [ha, hb], [], thresholds=thr, case_id="P01-30")
    assert qc_30.status == "PASS"
    assert guide_bridge_strength_diagnostics([qc_30], case_tag="P01-30")["status"] == "PASS"

    # 2. Clinical 70 deg tilted pair (r=3.5, h=6.0, exact = 2.000000 mm PASS) across 100 SE(3)+1000mm poses
    ang70 = math.radians(70.0)
    c7, s7 = math.cos(ang70), math.sin(ang70)
    ca = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ua = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cb = np.array([3.5 + 5.0 * s7, 0.0, 3.0 + 5.0 * c7], dtype=np.float64)
    ub = np.array([s7, 0.0, c7], dtype=np.float64)
    rng = np.random.default_rng(1)
    vals: list[float] = []
    for k in range(100):
        qmat, rmat = np.linalg.qr(rng.standard_normal((3, 3)))
        qmat = qmat @ np.diag(np.sign(np.diag(rmat)))
        if np.linalg.det(qmat) < 0.0:
            qmat[:, 0] = -qmat[:, 0]
        tvec = rng.uniform(-1000.0, 1000.0, 3)
        h1 = GuideSleeveHousingSpec("SITE-45", tuple(map(float, qmat @ ca + tvec)), tuple(map(float, qmat @ ua)), 3.5, 6.0, 16.0)
        h2 = GuideSleeveHousingSpec("SITE-46", tuple(map(float, qmat @ cb + tvec)), tuple(map(float, qmat @ ub)), 3.5, 6.0, 16.0)
        qc = evaluate_guide_bridge_strength_qc(resin, [h1, h2], [], thresholds=thr, case_id=f"P01-{k}")
        assert qc.status == "PASS"
        assert qc.per_pair[0].housings_overlapping is False
        assert qc.min_inter_sleeve_bridge_wall_mm is not None
        assert abs(qc.min_inter_sleeve_bridge_wall_mm - 2.0) < 1e-11
        vals.append(qc.min_inter_sleeve_bridge_wall_mm)
        if k < 10:
            assert guide_bridge_strength_diagnostics([qc], case_tag=f"P01-S-{k}")["status"] == "PASS"
    assert max(vals) - min(vals) < 1e-11

    # 3. 60 randomized 3D extreme-aspect skew pairs: strict A<->B symmetry & SE(3)+1000mm invariance
    rng2 = np.random.default_rng(12345)
    for k in range(60):
        ra = float(10.0 ** rng2.uniform(-2.0, 2.5))
        rb = float(10.0 ** rng2.uniform(-2.0, 2.5))
        ha_f = float(10.0 ** rng2.uniform(-2.0, 2.5))
        hb_f = float(10.0 ** rng2.uniform(-2.0, 2.5))
        p1 = rng2.uniform(-200.0, 200.0, 3)
        p2 = rng2.uniform(-200.0, 200.0, 3)
        v1 = rng2.standard_normal(3)
        v1 /= np.linalg.norm(v1)
        v2 = rng2.standard_normal(3)
        v2 /= np.linalg.norm(v2)
        s1 = GuideSleeveHousingSpec("A", tuple(map(float, p1)), tuple(map(float, v1)), ra, ha_f, 15.0)
        s2 = GuideSleeveHousingSpec("B", tuple(map(float, p2)), tuple(map(float, v2)), rb, hb_f, 15.0)
        dab = compute_cylinder_pair_wall_clearance_mm(s1, s2)
        dba = compute_cylinder_pair_wall_clearance_mm(s2, s1)
        assert abs(dab - dba) <= 1e-12 * max(1.0, dab)
        qmat, _ = np.linalg.qr(rng2.standard_normal((3, 3)))
        if np.linalg.det(qmat) < 0.0:
            qmat[:, 0] = -qmat[:, 0]
        tvec = rng2.uniform(-1000.0, 1000.0, 3)
        s1r = GuideSleeveHousingSpec("A", tuple(map(float, qmat @ p1 + tvec)), tuple(map(float, qmat @ v1)), ra, ha_f, 15.0)
        s2r = GuideSleeveHousingSpec("B", tuple(map(float, qmat @ p2 + tvec)), tuple(map(float, qmat @ v2)), rb, hb_f, 15.0)
        dr = compute_cylinder_pair_wall_clearance_mm(s1r, s2r)
        assert abs(dab - dr) <= 1e-11 * max(1.0, dab)


def test_p1_1_near_parallel_no_cancellation_false_pass_and_se3_1000mm_invariance() -> None:
    resin = _default_resin()
    thr = _default_thresholds()

    for ang, h_full in ((1e-8, 6.0), (1e-12, 6.0), (1e-8, 1000.0), (1e-12, 1000.0)):
        r = 3.0
        h = 0.5 * h_full
        true_wall = 1.2 - 2e-8  # 16x below threshold tolerance (1.2 - 1.2e-9) -> MUST FAIL
        x_b = 2.0 * r + h * math.sin(ang) + true_wall
        ca = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        ua = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        cb = np.array([x_b, 0.0, 0.0], dtype=np.float64)
        ub = np.array([math.sin(ang), 0.0, math.cos(ang)], dtype=np.float64)
        ha = GuideSleeveHousingSpec("SITE-45", tuple(map(float, ca)), tuple(map(float, ua)), r, h_full, 16.0)
        hb = GuideSleeveHousingSpec("SITE-46", tuple(map(float, cb)), tuple(map(float, ub)), r, h_full, 16.0)

        qc0 = evaluate_guide_bridge_strength_qc(resin, [ha, hb], [], thresholds=thr, case_id="NP-BASE")
        diag0 = guide_bridge_strength_diagnostics([qc0], case_tag="NP-BASE")
        assert qc0.status == "FAIL"
        assert qc0.failure_reasons == ("INTER_SLEEVE_BRIDGE_TOO_THIN",)
        assert diag0["status"] == "FAIL"
        assert qc0.min_inter_sleeve_bridge_wall_mm is not None
        assert abs(qc0.min_inter_sleeve_bridge_wall_mm - true_wall) < 1e-11

        rng = np.random.default_rng(42)
        walls = [qc0.min_inter_sleeve_bridge_wall_mm]
        for k in range(32):
            qmat, rmat = np.linalg.qr(rng.standard_normal((3, 3)))
            qmat = qmat @ np.diag(np.sign(np.diag(rmat)))
            if np.linalg.det(qmat) < 0.0:
                qmat[:, 0] = -qmat[:, 0]
            tvec = rng.uniform(-1000.0, 1000.0, 3)
            h1 = GuideSleeveHousingSpec("SITE-45", tuple(map(float, qmat @ ca + tvec)), tuple(map(float, qmat @ ua)), r, h_full, 16.0)
            h2 = GuideSleeveHousingSpec("SITE-46", tuple(map(float, qmat @ cb + tvec)), tuple(map(float, qmat @ ub)), r, h_full, 16.0)
            qck = evaluate_guide_bridge_strength_qc(resin, [h1, h2], [], thresholds=thr, case_id=f"NP-{k}")
            assert qck.status == "FAIL"
            assert qck.min_inter_sleeve_bridge_wall_mm is not None
            walls.append(qck.min_inter_sleeve_bridge_wall_mm)
        assert max(walls) - min(walls) < 1e-11


def test_p1_2_to_dict_forged_pass_and_bound_math_numpy_monkeypatch_immunity(monkeypatch: pytest.MonkeyPatch) -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    h_fail = (
        GuideSleeveHousingSpec("S45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 16.0),
        GuideSleeveHousingSpec("S46", (6.5, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 16.0),
    )
    qc_fail = evaluate_guide_bridge_strength_qc(resin, h_fail, [], thresholds=thr, case_id="P12-FAIL")

    # (a) Forged PASS + review_mode="approved" MUST be blocked by to_dict() & replace() even under validate patch
    monkeypatch.setattr(GuideBridgeStrengthQC, "validate", lambda self: None)
    forged = object.__new__(GuideBridgeStrengthQC)
    forged.__dict__.update(qc_fail.__dict__)
    forged.__dict__.update(
        status="PASS",
        passed=True,
        failure_reasons=(),
        review_mode="approved",
        mechanical_test_verified=True,
        requires_doctor_confirmation=False,
    )
    with pytest.raises(GuideBridgeStrengthError):
        forged.to_dict()
    with pytest.raises(GuideBridgeStrengthError):
        dataclasses.replace(qc_fail, status="PASS", passed=True, failure_reasons=())
    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics([forged], case_tag="P12-FORGED")
    monkeypatch.undo()

    # (b) Monkeypatching math.* and numpy.* cannot weaken safety invariants (flip FAIL->PASS or admit NaN)
    h_r = (GuideSleeveHousingSpec("S46", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 28.0),)
    w_ap = (DistalCantileverWingSpec("W1", (0.0, 0.0, 0.0), (11.0, 0.0, 0.0), 10.0, 2.8, 15.0, 3, False),)
    qc_ap = evaluate_guide_bridge_strength_qc(resin, h_r, w_ap, thresholds=thr, case_id="P12-AP")
    assert qc_ap.status == "FAIL"
    assert "INDUCED_APICAL_DEVIATION_EXCEEDED" in qc_ap.failure_reasons

    monkeypatch.setattr(math, "sin", lambda x: 0.0)
    monkeypatch.setattr(math, "isfinite", lambda x: True)
    monkeypatch.setattr(math, "hypot", lambda *a: 0.0)
    monkeypatch.setattr(math, "sqrt", lambda x: 0.0)
    monkeypatch.setattr(np, "dot", lambda a, b: 0.0)

    qc_ap_patched = evaluate_guide_bridge_strength_qc(resin, h_r, w_ap, thresholds=thr, case_id="P12-AP-P")
    assert qc_ap_patched.status == "FAIL"
    assert "INDUCED_APICAL_DEVIATION_EXCEEDED" in qc_ap_patched.failure_reasons
    with pytest.raises(GuideBridgeStrengthError):
        GuideSleeveHousingSpec("S46", (0.0, 0.0, 0.0), (float("nan"), 0.0, 1.0), 3.0, 5.0, 16.0)
    diag_patched = guide_bridge_strength_diagnostics([qc_ap], case_tag="P12-DIAG")
    assert diag_patched["status"] == "FAIL"


def test_p2_1_cp_tetra_coplanar_origin_plane_and_collinear_triangle_no_false_overlap() -> None:
    from ImplantVNLib.logic.guide_bridge_strength_step import _cp_tet, _cp_tri

    # Coplanar 4-point simplex in z=0 plane NOT containing origin (true distance = 5.0 mm)
    pts_out = [
        np.array([5.0, 0.0, 0.0], dtype=np.float64),
        np.array([6.0, 1.0, 0.0], dtype=np.float64),
        np.array([6.0, -1.0, 0.0], dtype=np.float64),
        np.array([7.0, 0.0, 0.0], dtype=np.float64),
    ]
    p_core, _, _ = gbs_mod._cp_tetra(pts_out)
    p_step, _, _ = _cp_tet(pts_out)
    assert p_core is not None and abs(float(np.linalg.norm(p_core)) - 5.0) < 1e-12
    assert p_step is not None and abs(float(np.linalg.norm(p_step)) - 5.0) < 1e-12

    # Same coplanar simplex rotated in 3D (so s_opp has ~1e-15 float64 noise)
    rmat = _rot_matrix(37.0, -53.0, 111.0)
    pts_rot = [rmat @ p for p in pts_out]
    pr_core, _, _ = gbs_mod._cp_tetra(pts_rot)
    pr_step, _, _ = _cp_tet(pts_rot)
    assert pr_core is not None and abs(float(np.linalg.norm(pr_core)) - 5.0) < 1e-12
    assert pr_step is not None and abs(float(np.linalg.norm(pr_step)) - 5.0) < 1e-12

    # Coplanar 4-point simplex truly containing origin -> returns None
    pts_in = [
        np.array([-1.0, -1.0, 0.0], dtype=np.float64),
        np.array([1.0, -1.0, 0.0], dtype=np.float64),
        np.array([1.0, 1.0, 0.0], dtype=np.float64),
        np.array([-1.0, 1.0, 0.0], dtype=np.float64),
    ]
    assert gbs_mod._cp_tetra(pts_in)[0] is None
    assert _cp_tet(pts_in)[0] is None

    # Collinear degenerate triangle -> exact edge projection without division-by-zero
    a = np.array([-1.0, 1.0, 0.0], dtype=np.float64)
    b = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    c = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    qc_tri, _, _ = gbs_mod._cp_triangle(a, b, c)
    qs_tri, _, _ = _cp_tri(a, b, c)
    assert np.allclose(qc_tri, [0.0, 1.0, 0.0], atol=1e-14)
    assert np.allclose(qs_tri, [0.0, 1.0, 0.0], atol=1e-14)


def test_p2_2_declared_caps_aligned_with_nested_payload_max_nodes() -> None:
    from ImplantVNLib.logic import guide_bridge_strength_step as step_mod

    resin = _default_resin()
    thr = _default_thresholds()
    max_h = gbs_mod._MAX_HOUSINGS
    max_w = gbs_mod._MAX_WINGS
    max_c = step_mod._MAX_CASES
    assert step_mod._MAX_HOUSINGS == max_h
    assert step_mod._MAX_WINGS == max_w

    hs_max = [
        GuideSleeveHousingSpec(f"S{i:02d}", (i * 10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 16.0)
        for i in range(max_h)
    ]
    ws_max = [
        DistalCantileverWingSpec(
            f"W{i:02d}", (i * 10.0, 0.0, 0.0), (i * 10.0 + 8.0, 0.0, 0.0), 10.0, 3.5, 15.0, 3, False
        )
        for i in range(max_w)
    ]

    # Exact cap boundary MUST succeed across evaluate, to_dict, and diagnostics
    qc_max = evaluate_guide_bridge_strength_qc(resin, hs_max, ws_max, thresholds=thr, case_id="CAP-MAX")
    d_max = qc_max.to_dict()
    assert d_max["n_housings"] == max_h
    assert d_max["n_housing_pairs"] == (max_h * (max_h - 1)) // 2
    assert d_max["n_wings"] == max_w
    assert guide_bridge_strength_diagnostics([qc_max], case_tag="CAP-MAX")["status"] == "PASS"

    # Full _MAX_CASES batch MUST succeed without MAX_NODES_EXCEEDED
    qcs_batch = [
        evaluate_guide_bridge_strength_qc(resin, hs_max[:2], ws_max[:1], thresholds=thr, case_id=f"C{i:03d}")
        for i in range(max_c)
    ]
    diag_batch = guide_bridge_strength_diagnostics(qcs_batch, case_tag="CAP-BATCH")
    assert diag_batch["n_cases"] == max_c
    assert diag_batch["status"] == "PASS"

    # Over-cap inputs MUST fail closed
    extra_h = GuideSleeveHousingSpec("S-EXTRA", (999.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 16.0)
    extra_w = DistalCantileverWingSpec("W-EXTRA", (0.0, 0.0, 0.0), (8.0, 0.0, 0.0), 10.0, 3.5, 15.0, 3, False)
    with pytest.raises(GuideBridgeStrengthError):
        evaluate_guide_bridge_strength_qc(resin, hs_max + [extra_h], [], thresholds=thr)
    with pytest.raises(GuideBridgeStrengthError):
        evaluate_guide_bridge_strength_qc(resin, hs_max[:1], ws_max + [extra_w], thresholds=thr)
    extra_qc = evaluate_guide_bridge_strength_qc(resin, hs_max[:2], ws_max[:1], thresholds=thr, case_id="C-EXTRA")
    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics(qcs_batch + [extra_qc], case_tag="CAP-OVER")


def test_p2_3_review_graph_descriptor_shadowing_blocked_without_invocation(monkeypatch: pytest.MonkeyPatch) -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    qc = evaluate_guide_bridge_strength_qc(resin, _stiff_housings(), [_stiff_wing()], thresholds=thr)

    rg = ReviewGraph()
    rg.add(Artifact("seg", "segmentation"))
    orig_log_len = len(rg.log)

    for attr_name in ("a", "log"):
        called = False

        def _evil_getter(self: ReviewGraph) -> object:
            nonlocal called
            called = True
            self.log.append({"evil": attr_name})
            return {} if attr_name == "a" else []

        monkeypatch.setattr(ReviewGraph, attr_name, property(_evil_getter), raising=False)
        with pytest.raises(GuideBridgeStrengthStepError, match="DESCRIPTOR_SHADOWING_DETECTED"):
            guide_bridge_strength_diagnostics([qc], case_tag="P23-DESC", review_graph=rg)
        monkeypatch.undo()
        assert called is False
        assert len(rg.log) == orig_log_len


def test_p3_1_proportional_sub_unit_boundary_and_reverify_tolerances() -> None:
    resin = _default_resin()
    thr = _default_thresholds()

    # Sub-unit threshold 1e-10 mm with non-overlapping clearance 5e-13 mm (200x below threshold) -> MUST FAIL
    thr_tiny = GuideBridgeStrengthThresholds(1e-10, 12.0, 0.25, 0.50, 0.35, 3)
    h_tiny = (
        GuideSleeveHousingSpec("S45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 16.0),
        GuideSleeveHousingSpec("S46", (6.0 + 5e-13, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 5.0, 16.0),
    )
    qc_tiny = evaluate_guide_bridge_strength_qc(resin, h_tiny, [], thresholds=thr_tiny, case_id="P31-TINY")
    assert qc_tiny.status == "FAIL"
    assert qc_tiny.failure_reasons == ("INTER_SLEEVE_BRIDGE_TOO_THIN",)
    assert guide_bridge_strength_diagnostics([qc_tiny], case_tag="P31-TINY")["status"] == "FAIL"

    # Forged tip_deflection_mm = 9e-12 when true ~4e-17 -> MUST be rejected by core & step re-verification
    w_tiny = (DistalCantileverWingSpec("WT", (0.0, 0.0, 0.0), (1e-4, 0.0, 0.0), 100.0, 100.0, 1e-4, 3, False),)
    qc_td = evaluate_guide_bridge_strength_qc(resin, [h_tiny[0]], w_tiny, thresholds=thr, case_id="P31-TD")
    assert qc_td.max_wing_deflection_mm is not None and qc_td.max_wing_deflection_mm < 1e-15

    forged_wm = object.__new__(CantileverWingMeasurement)
    forged_wm.__dict__.update(qc_td.per_wing[0].__dict__)
    forged_wm.__dict__["tip_deflection_mm"] = 9e-12
    forged_td = object.__new__(GuideBridgeStrengthQC)
    forged_td.__dict__.update(qc_td.__dict__)
    forged_td.__dict__["per_wing"] = (forged_wm,)
    forged_td.__dict__["max_wing_deflection_mm"] = 9e-12

    with pytest.raises(GuideBridgeStrengthError):
        forged_td.validate()
    with pytest.raises(GuideBridgeStrengthError):
        forged_td.to_dict()
    with pytest.raises(GuideBridgeStrengthStepError):
        guide_bridge_strength_diagnostics([forged_td], case_tag="P31-FORGED")


# =============================================================================
# 7. AUDIT-V2167R Regression Suite (R3: P1, P2, P3)
# =============================================================================


def test_r3_p1_near_cutoff_8e6_rad_and_rim_lateral_translation_invariance() -> None:
    from ImplantVNLib.logic import guide_bridge_strength_step as step_mod

    resin = _default_resin()
    thr = _default_thresholds()
    cutoff = thr.min_inter_sleeve_bridge_wall_mm - 1e-9 * thr.min_inter_sleeve_bridge_wall_mm

    # Exact AUDIT-V2167R P1 probe: 8e-6 rad, p=2, q=-2, true gap 5e-13 below cutoff
    ang = 8e-6
    sa, ca = math.sin(ang), math.cos(ang)
    p_ax, q_ax, gap = 2.0, -2.0, 1.1999999987995
    assert gap < cutoff

    clrs: list[float] = []
    for k in (0.0, 1000.0):
        ha = GuideSleeveHousingSpec("A", (0.0, k, 0.0), (0.0, 0.0, 1.0), 3.0, 6.0, 16.0)
        hb = GuideSleeveHousingSpec(
            "B", (-q_ax * sa, k + 6.0 + gap, p_ax - q_ax * ca), (sa, 0.0, ca), 3.0, 6.0, 16.0
        )
        truth = hb.center_lps[1] - k - 6.0
        assert truth < cutoff

        qc_ab = evaluate_guide_bridge_strength_qc(resin, [ha, hb], [], thresholds=thr, case_id=f"R3-AB-{int(k)}")
        qc_ba = evaluate_guide_bridge_strength_qc(resin, [hb, ha], [], thresholds=thr, case_id=f"R3-BA-{int(k)}")
        diag_ab = guide_bridge_strength_diagnostics([qc_ab], case_tag=f"R3-AB-{int(k)}")
        diag_ba = guide_bridge_strength_diagnostics([qc_ba], case_tag=f"R3-BA-{int(k)}")

        assert qc_ab.status == "FAIL" and qc_ab.passed is False
        assert qc_ab.failure_reasons == ("INTER_SLEEVE_BRIDGE_TOO_THIN",)
        assert qc_ab.to_dict()["status"] == "FAIL"
        assert diag_ab["status"] == "FAIL"
        assert qc_ba.status == "FAIL" and diag_ba["status"] == "FAIL"
        assert qc_ab.per_pair[0].housings_overlapping is False
        assert qc_ab.min_inter_sleeve_bridge_wall_mm is not None

        d_ab = qc_ab.min_inter_sleeve_bridge_wall_mm
        d_ba = compute_cylinder_pair_wall_clearance_mm(hb, ha)
        assert abs(d_ab - truth) < 1e-14
        assert abs(d_ba - truth) < 1e-14
        assert abs(d_ab - d_ba) < 1e-14
        clrs.append(d_ab)

        # Verify both core and step retain tight certified [lb, ub] bounds
        _, _, lb_c, ub_c, ov_c, cert_c = gbs_mod._compute_pair_clearance_raw(
            ha.center_lps, (0.0, 0.0, 1.0), 3.0, 6.0, hb.center_lps, (sa, 0.0, ca), 3.0, 6.0
        )
        _, _, lb_s, ub_s, ov_s, cert_s = step_mod._indep_pair_clearance(
            ha.center_lps, (0.0, 0.0, 1.0), 3.0, 6.0, hb.center_lps, (sa, 0.0, ca), 3.0, 6.0
        )
        assert cert_c is True and cert_s is True
        assert ov_c is False and ov_s is False
        assert ub_c - lb_c <= 1e-13 and ub_s - lb_s <= 1e-13
        assert lb_c < cutoff and lb_s < cutoff
    assert abs(clrs[1] - clrs[0]) < 1e-11

    # Generalization: rim-to-lateral contact 5e-13 below cutoff (skew interior outside [-h, h])
    for ang_r in (8e-6, 0.005, math.radians(30.0)):
        sr, cr = math.sin(ang_r), math.cos(ang_r)
        for k in (0.0, 1000.0):
            # Axes in x-z plane: A along z at (0, k, 0); B tilted by ang_r in x-z so min x on B is 3 + gap
            ha_r = GuideSleeveHousingSpec("A", (0.0, k, 0.0), (0.0, 0.0, 1.0), 3.0, 6.0, 16.0)
            hb_r = GuideSleeveHousingSpec(
                "B",
                (3.0 + gap + 3.0 * sr + 3.0 * cr, k, 3.0 * cr - 3.0 * sr),
                (sr, 0.0, cr),
                3.0,
                6.0,
                16.0,
            )
            qc_r = evaluate_guide_bridge_strength_qc(resin, [ha_r, hb_r], [], thresholds=thr, case_id="R3-RIM")
            assert qc_r.status == "FAIL"
            assert qc_r.per_pair[0].housings_overlapping is False
            assert qc_r.min_inter_sleeve_bridge_wall_mm is not None
            assert abs(qc_r.min_inter_sleeve_bridge_wall_mm - gap) < 1e-12
            assert abs(compute_cylinder_pair_wall_clearance_mm(hb_r, ha_r) - gap) < 1e-12
            assert guide_bridge_strength_diagnostics([qc_r], case_tag="R3-RIM")["status"] == "FAIL"


def test_r3_p1_tiny_penetration_0005_rad_overlap_symmetry_and_se3_invariance() -> None:
    resin = _default_resin()
    thr = _default_thresholds()

    # Exact AUDIT-V2167R P1 probe: 0.005 rad, p=0, q=1, 1e-8 mm penetration
    ang = 0.005
    sa, ca = math.sin(ang), math.cos(ang)
    p_ax, q_ax, gap = 0.0, 1.0, -1e-8

    for k in (0.0, 1000.0):
        ha = GuideSleeveHousingSpec("A", (0.0, k, 0.0), (0.0, 0.0, 1.0), 3.0, 6.0, 16.0)
        hb = GuideSleeveHousingSpec(
            "B", (-q_ax * sa, k + 6.0 + gap, p_ax - q_ax * ca), (sa, 0.0, ca), 3.0, 6.0, 16.0
        )
        qc = evaluate_guide_bridge_strength_qc(resin, [ha, hb], [], thresholds=thr, case_id=f"R3-OV-{int(k)}")
        diag = guide_bridge_strength_diagnostics([qc], case_tag=f"R3-OV-{int(k)}")
        assert qc.status == "FAIL" and diag["status"] == "FAIL"
        assert qc.per_pair[0].housings_overlapping is True
        assert diag["cases"][0]["per_pair"][0]["housings_overlapping"] is True
        assert qc.min_inter_sleeve_bridge_wall_mm == 0.0
        assert compute_cylinder_pair_wall_clearance_mm(ha, hb) == 0.0
        assert compute_cylinder_pair_wall_clearance_mm(hb, ha) == 0.0

    # 16 randomized 3D SO(3) + 1000 mm poses on the 1e-8 mm penetration pair
    rng = np.random.default_rng(21673)
    c_a0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    u_a0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c_b0 = np.array([-q_ax * sa, 6.0 + gap, p_ax - q_ax * ca], dtype=np.float64)
    u_b0 = np.array([sa, 0.0, ca], dtype=np.float64)
    for idx in range(16):
        qmat, rmat = np.linalg.qr(rng.standard_normal((3, 3)))
        qmat = qmat @ np.diag(np.sign(np.diag(rmat)))
        if np.linalg.det(qmat) < 0.0:
            qmat[:, 0] = -qmat[:, 0]
        tvec = rng.uniform(-1000.0, 1000.0, 3)
        h1 = GuideSleeveHousingSpec("A", tuple(map(float, qmat @ c_a0 + tvec)), tuple(map(float, qmat @ u_a0)), 3.0, 6.0, 16.0)
        h2 = GuideSleeveHousingSpec("B", tuple(map(float, qmat @ c_b0 + tvec)), tuple(map(float, qmat @ u_b0)), 3.0, 6.0, 16.0)
        qck = evaluate_guide_bridge_strength_qc(resin, [h1, h2], [], thresholds=thr, case_id=f"R3-SE3-{idx}")
        assert qck.status == "FAIL"
        assert qck.per_pair[0].housings_overlapping is True
        assert qck.min_inter_sleeve_bridge_wall_mm == 0.0
        assert compute_cylinder_pair_wall_clearance_mm(h2, h1) == 0.0
        if idx < 4:
            assert guide_bridge_strength_diagnostics([qck], case_tag=f"R3-SE3-{idx}")["status"] == "FAIL"

    # Generalization: rim-to-lateral 1e-8 mm penetration where skew interior is outside [-h, h]
    for ang_r in (8e-6, 0.005, 1.2, 0.5 * math.pi):
        sr, cr = math.sin(ang_r), math.cos(ang_r)
        u_pen = -0.1 if ang_r < 1.5 else 0.0
        w_pen = math.sqrt(9.0 - u_pen * u_pen)
        dx_r = u_pen * sr + 3.0 * cr
        dy_r = -u_pen * cr + 3.0 * sr
        dz_r = 3.0 - 1e-8 + w_pen
        for k in (0.0, 1000.0):
            # Map intrinsic (e1=z, e2=x, e3=y) -> A along z, B axis (sr, 0, cr)
            h1 = GuideSleeveHousingSpec("A", (0.0, k, 0.0), (0.0, 0.0, 1.0), 3.0, 6.0, 16.0)
            h2 = GuideSleeveHousingSpec("B", (dy_r, k + dz_r, dx_r), (sr, 0.0, cr), 3.0, 6.0, 16.0)
            qcr = evaluate_guide_bridge_strength_qc(resin, [h1, h2], [], thresholds=thr, case_id="R3-RO")
            assert qcr.status == "FAIL"
            assert qcr.per_pair[0].housings_overlapping is True
            assert qcr.min_inter_sleeve_bridge_wall_mm == 0.0
            assert compute_cylinder_pair_wall_clearance_mm(h2, h1) == 0.0
            assert guide_bridge_strength_diagnostics([qcr], case_tag="R3-RO")["status"] == "FAIL"


def test_r3_p1_uncertified_or_straddling_bounds_fail_closed_in_core_and_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ImplantVNLib.logic import guide_bridge_strength_step as step_mod

    resin = _default_resin()
    thr = _default_thresholds()
    # Non-parallel pair so intrinsic solver is exercised
    ha = GuideSleeveHousingSpec("A", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 6.0, 16.0)
    hb = GuideSleeveHousingSpec("B", (8.0, 0.0, 0.0), (0.1, 0.0, math.sqrt(0.99)), 3.0, 6.0, 16.0)

    # (a) Straddling cutoff [1.1999999987994998, 1.19999999880228] -> MUST FAIL CLOSED
    # (b) Straddling overlap tolerance [0.0, 3e-9] -> MUST FAIL CLOSED as overlapping=True, clr=0.0
    # (c) Uncertified wide interval strictly above cutoff [1.5, 1.6] -> MUST FAIL CLOSED
    cases = [
        ((1.1999999987994998, 1.19999999880228), False, 1.1999999987994998),
        ((0.0, 3e-9), True, 0.0),
        ((1.5, 1.6), False, 1.5),
    ]
    for fake_bounds, exp_ov, exp_clr in cases:
        monkeypatch.setattr(gbs_mod, "_cylinder_pair_distance_intrinsic", lambda *a, _b=fake_bounds: _b)
        monkeypatch.setattr(step_mod, "_indep_cyl_dist_intrinsic", lambda *a, _b=fake_bounds: _b)
        qc = evaluate_guide_bridge_strength_qc(resin, [ha, hb], [], thresholds=thr, case_id="R3-UNCERT")
        diag = guide_bridge_strength_diagnostics([qc], case_tag="R3-UNCERT")
        assert qc.status == "FAIL" and qc.passed is False
        assert qc.failure_reasons == ("INTER_SLEEVE_BRIDGE_TOO_THIN",)
        assert qc.per_pair[0].housings_overlapping is exp_ov
        assert qc.min_inter_sleeve_bridge_wall_mm == pytest.approx(exp_clr, abs=1e-15)
        assert diag["status"] == "FAIL"
        assert diag["cases"][0]["per_pair"][0]["housings_overlapping"] is exp_ov
        monkeypatch.undo()


def test_r3_p2_review_graph_indirect_property_shadow_blocked_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    qc = evaluate_guide_bridge_strength_qc(resin, _stiff_housings(), [_stiff_wing()], thresholds=thr)

    rg = ReviewGraph()
    assert len(rg.log) == 0

    for attr_name in ("a", "log"):
        # Exact AUDIT-V2167R P2 probe: indirect @property __get__ that mutates rg.log and raises AttributeError
        class _IndirectShadow:
            @property
            def __get__(self) -> object:
                rg.log.append({"probe": attr_name})
                raise AttributeError

        monkeypatch.setattr(ReviewGraph, attr_name, _IndirectShadow(), raising=False)
        with pytest.raises(GuideBridgeStrengthStepError, match="DESCRIPTOR_SHADOWING_DETECTED"):
            guide_bridge_strength_diagnostics([qc], case_tag="R3-P2-INDIRECT", review_graph=rg)
        monkeypatch.undo()
        assert len(rg.log) == 0

        # Even a plain class attribute shadowing instance-only 'a'/'log' is rejected by key membership
        monkeypatch.setattr(ReviewGraph, attr_name, {} if attr_name == "a" else [], raising=False)
        with pytest.raises(GuideBridgeStrengthStepError, match="DESCRIPTOR_SHADOWING_DETECTED"):
            guide_bridge_strength_diagnostics([qc], case_tag="R3-P2-PLAIN", review_graph=rg)
        monkeypatch.undo()
        assert len(rg.log) == 0


def test_r3_p3_patched_math_isfinite_safety_invariant_and_narrowed_guarantee(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resin = _default_resin()
    thr = _default_thresholds()
    qc_pass = evaluate_guide_bridge_strength_qc(resin, _stiff_housings(), [_stiff_wing()], thresholds=thr, case_id="R3-P3")

    # (a) Safety invariant: patching math.isfinite -> True and math.cos/acos -> 0.0 CANNOT admit NaN or corrupt geometry
    h_skew = (
        GuideSleeveHousingSpec("A", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 6.0, 16.0),
        GuideSleeveHousingSpec("B", (8.0, 0.0, 0.0), (math.sin(0.2), 0.0, math.cos(0.2)), 3.0, 6.0, 16.0),
    )
    qc_skew_ref = evaluate_guide_bridge_strength_qc(resin, h_skew, [], thresholds=thr, case_id="R3-P3-SKEW")

    monkeypatch.setattr(math, "isfinite", lambda x: True)
    monkeypatch.setattr(math, "cos", lambda x: 0.0)
    monkeypatch.setattr(math, "acos", lambda x: 0.0)
    with pytest.raises(GuideBridgeStrengthError):
        GuideResinMechanicsSpec("SG", float("nan"), 80.0)
    with pytest.raises(GuideBridgeStrengthError):
        GuideResinMechanicsSpec("SG", float("inf"), 80.0)
    qc_skew = evaluate_guide_bridge_strength_qc(resin, h_skew, [], thresholds=thr, case_id="R3-P3-SKEW")
    assert qc_skew.status == qc_skew_ref.status
    assert qc_skew.min_inter_sleeve_bridge_wall_mm == pytest.approx(
        qc_skew_ref.min_inter_sleeve_bridge_wall_mm, abs=1e-15
    )
    diag_skew = guide_bridge_strength_diagnostics([qc_skew], case_tag="R3-P3-SKEW")
    assert diag_skew["status"] == qc_skew_ref.status
    monkeypatch.undo()

    # (b) Narrowed guarantee: patching math.isfinite -> False fails closed (never leaks PHI or unvalidated payload)
    # while ivn.phi_f06_guard consults live math.isfinite (or succeeds with verified phi_free=True if bound later).
    monkeypatch.setattr(math, "isfinite", lambda x: False)
    for fn, err_cls in (
        (qc_pass.to_dict, GuideBridgeStrengthError),
        (lambda: guide_bridge_strength_diagnostics([qc_pass], case_tag="R3-P3-FALSE"), GuideBridgeStrengthStepError),
    ):
        try:
            out = fn()
        except err_cls as exc:
            assert "NON_FINITE_NUMBER_DETECTED" in str(exc)
        else:
            assert out["status"] == "PASS" and out["phi_free"] is True
    monkeypatch.undo()
