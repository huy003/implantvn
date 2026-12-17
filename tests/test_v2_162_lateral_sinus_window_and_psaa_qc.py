"""V2-162 (BSP-M4-10): Comprehensive unit, geometric, adversarial, SE(3), ULP,
PHI/F06, monkeypatch, ReviewGraph, and real_lower/real_upper smoke tests for
lateral maxillary sinus-lift osteotomy window, PSAA vessel clearance & Underwood
antral septa avoidance QC.
"""
from __future__ import annotations

import copy
from dataclasses import replace as dc_replace
import json
import math
from pathlib import Path
import sys
import unicodedata
from typing import Any, List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_MOD_ROOT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_MOD_ROOT) not in sys.path:
    sys.path.insert(0, str(_SLICER_MOD_ROOT))

import ivn.lateral_sinus_window_qc as lsw_mod  # noqa: E402
import ivn.phi_f06_guard as phi_guard_mod  # noqa: E402
from ivn.lateral_sinus_window_qc import (  # noqa: E402
    LATERAL_SINUS_WINDOW_FAILURE_REASONS,
    AntralSeptumObstacleSpec,
    LateralSinusWindowError,
    LateralSinusWindowQC,
    LateralSinusWindowSpec,
    LateralSinusWindowThresholds,
    PsaaVesselCanalSpec,
    _segment_to_rounded_rect_dist_local,
    evaluate_lateral_sinus_window_qc,
)
from ivn.review import Artifact, ReviewGraph  # noqa: E402
from ImplantVNLib.logic.lateral_sinus_window_step import (  # noqa: E402
    LateralSinusWindowStepError,
    lateral_sinus_window_diagnostics,
)


def _baseline_thresholds(**overrides: float) -> LateralSinusWindowThresholds:
    """Explicit test-only caller-supplied thresholds (never hardcoded in ivn)."""
    params = dict(
        min_window_width_mm=8.0,
        max_window_width_mm=15.0,
        min_window_height_mm=6.0,
        max_window_height_mm=10.0,
        min_corner_radius_mm=1.0,
        min_inferior_border_above_floor_mm=2.0,
        max_inferior_border_above_floor_mm=5.0,
        min_psaa_clearance_mm=2.0,
        max_safe_unmanaged_psaa_diameter_mm=2.0,
        min_septum_and_root_clearance_mm=2.0,
        max_lateral_wall_thickness_mm=3.0,
    )
    params.update(overrides)
    return LateralSinusWindowThresholds(**params)


def _baseline_window(**overrides: Any) -> LateralSinusWindowSpec:
    """Analytical 10x8 mm (r=2 mm) Caldwell-Luc window 3 mm above sinus floor z=0.

    Local frame:
    - buccal_normal_lps = (0, -1, 0) (anterior-buccal)
    - superior_dir_lps  = (0, 0, 1)  (superior +Z)
    - mesiodistal_dir   = s x b = (1, 0, 0)
    Center at (0, 0, 7) with height=8 -> inferior border at z=3, floor point at (0, 0, 0) -> 3.0 mm.
    """
    params: dict[str, Any] = dict(
        window_id="LSW-R16",
        center_lps=(0.0, 0.0, 7.0),
        buccal_normal_lps=(0.0, -1.0, 0.0),
        superior_dir_lps=(0.0, 0.0, 1.0),
        width_mm=10.0,
        height_mm=8.0,
        corner_radius_mm=2.0,
        lateral_wall_thickness_mm=1.8,
        sinus_floor_plane_point_lps=(0.0, 0.0, 0.0),
    )
    params.update(overrides)
    return LateralSinusWindowSpec(**params)


def _safe_psaa() -> PsaaVesselCanalSpec:
    """Intraosseous PSAA running horizontally 5 mm superior to upper window border (z=16 -> dist=5, diam=1.4 -> clr=4.3)."""
    return PsaaVesselCanalSpec(
        vessel_id="PSAA-R16-MAIN",
        points_lps=((-12.0, 0.0, 16.0), (12.0, 0.0, 16.0)),
        vessel_diameter_mm=1.4,
        is_intraosseous=True,
    )


def _safe_septum() -> AntralSeptumObstacleSpec:
    """Underwood septum 5 mm distal to window right edge (x=10 -> dist=5, safety_radius=1.0 -> clr=4.0)."""
    return AntralSeptumObstacleSpec(
        septum_id="SEPTUM-R16-POST",
        obstacle_kind="underwood_septum",
        points_lps=((10.0, 0.0, 2.0), (10.0, 0.0, 12.0)),
        safety_radius_mm=1.0,
    )


def _safe_root() -> AntralSeptumObstacleSpec:
    """Adjacent premolar root 5 mm mesial to window left edge (x=-10 -> dist=5, safety_radius=1.0 -> clr=4.0)."""
    return AntralSeptumObstacleSpec(
        septum_id="ROOT-R15",
        obstacle_kind="adjacent_tooth_root",
        points_lps=((-10.0, 0.0, 0.0), (-10.0, 0.0, 12.0)),
        safety_radius_mm=1.0,
    )


# ---------------------------------------------------------------------------
# 1. Analytical PASS & exact rounded-rectangle area / clearances
# ---------------------------------------------------------------------------


def test_analytical_caldwell_luc_window_pass_and_exact_metrics() -> None:
    win = _baseline_window()
    th = _baseline_thresholds()
    qc = evaluate_lateral_sinus_window_qc(
        win,
        psaa_vessels=(_safe_psaa(),),
        obstacles=(_safe_septum(), _safe_root()),
        thresholds=th,
        case_id="LSW-16",
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.evidence_tier == "ESTIMATED"
    assert qc.review_mode == "draft_ai"
    assert qc.requires_doctor_confirmation is True

    expected_area = 10.0 * 8.0 - (4.0 - math.pi) * (2.0 ** 2)
    assert math.isclose(qc.window_area_mm2, expected_area, rel_tol=0.0, abs_tol=1e-13)
    assert math.isclose(qc.inferior_border_height_above_floor_mm, 3.0, rel_tol=0.0, abs_tol=1e-13)
    assert qc.min_psaa_clearance_mm is not None
    assert math.isclose(qc.min_psaa_clearance_mm, 4.3, rel_tol=0.0, abs_tol=1e-13)
    assert qc.max_psaa_diameter_mm == 1.4
    assert qc.min_septum_clearance_mm is not None
    assert math.isclose(qc.min_septum_clearance_mm, 4.0, rel_tol=0.0, abs_tol=1e-13)
    assert qc.min_root_clearance_mm is not None
    assert math.isclose(qc.min_root_clearance_mm, 4.0, rel_tol=0.0, abs_tol=1e-13)
    assert qc.min_foramen_clearance_mm is None

    as_dict = qc.to_dict()
    assert json.loads(json.dumps(as_dict, allow_nan=False)) == as_dict
    diag = lateral_sinus_window_diagnostics([qc], case_tag="CASE-R16")
    assert diag["overall_status"] == "PASS"
    assert diag["passed"] is True
    assert diag["phi_free"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["blocking_reasons"] == []
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag


@pytest.mark.parametrize(
    ("assessment", "reasons"),
    [
        ({}, ("PSAA_UNASSESSED", "OBSTACLES_UNASSESSED")),
        ({"psaa_vessels": [], "obstacles": [_safe_root()]}, ("PSAA_UNASSESSED",)),
        ({"psaa_vessels": [_safe_psaa()], "obstacles": []}, ("OBSTACLES_UNASSESSED",)),
    ],
)
def test_unassessed_anatomy_blocks_pass_and_hard_failure_takes_precedence(assessment, reasons) -> None:
    th = _baseline_thresholds()
    qc = evaluate_lateral_sinus_window_qc(_baseline_window(), thresholds=th, **assessment)
    assert qc.status == "UNKNOWN" and qc.passed is False
    assert qc.failure_reasons == reasons
    diag = lateral_sinus_window_diagnostics(qc)
    assert diag["status"] == diag["windows"][0]["status"] == "UNKNOWN"
    assert diag["blocking_reasons"] == list(reasons)
    assert diag["passed"] is False

    failure = evaluate_lateral_sinus_window_qc(
        _baseline_window(window_id="LSW-2", lateral_wall_thickness_mm=4.5), thresholds=th, **assessment
    )
    diag = lateral_sinus_window_diagnostics([qc, failure])
    assert failure.status == diag["overall_status"] == "FAIL"
    assert (diag["n_failed"], diag["n_unknown"]) == (1, 1)

    forged = copy.deepcopy(qc)
    forged.__dict__.update(passed=True, status="PASS", failure_reasons=())
    with pytest.raises(LateralSinusWindowError):
        forged.validate()
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics(forged)


def test_numeric_overflow_is_zero_echo_domain_error() -> None:
    with pytest.raises(LateralSinusWindowError) as caught:
        _baseline_window(lateral_wall_thickness_mm=10**400)
    assert str(caught.value) == "lateral_wall_thickness_mm: NON_FINITE_NUMBER"
    assert caught.value.__suppress_context__


def test_degenerate_circle_and_sharp_rectangle_and_zero_length_segment() -> None:
    # Full circle: w=8, h=8, r=4 -> area = pi * 16
    win_circle = _baseline_window(width_mm=8.0, height_mm=8.0, corner_radius_mm=4.0)
    # Zero-length polyline right outside the circular boundary at x=7 -> dist = 7 - 4 = 3.0
    v_pt = PsaaVesselCanalSpec(
        vessel_id="PSAA-POINT",
        points_lps=((7.0, 0.0, 7.0), (7.0, 0.0, 7.0)),
        vessel_diameter_mm=1.0,
    )
    qc_c = evaluate_lateral_sinus_window_qc(
        win_circle,
        psaa_vessels=(v_pt,),
        obstacles=(_safe_root(),),
        thresholds=_baseline_thresholds(),
    )
    assert qc_c.passed is True
    assert math.isclose(qc_c.window_area_mm2, math.pi * 16.0, abs_tol=1e-13)
    assert qc_c.min_psaa_clearance_mm is not None
    assert math.isclose(qc_c.min_psaa_clearance_mm, 2.5, abs_tol=1e-13)

    # Sharp rectangle r=0 -> area = 80.0
    win_sharp = _baseline_window(corner_radius_mm=0.0)
    qc_s = evaluate_lateral_sinus_window_qc(
        win_sharp,
        psaa_vessels=(_safe_psaa(),),
        obstacles=(_safe_root(),),
        thresholds=_baseline_thresholds(min_corner_radius_mm=0.0),
    )
    assert qc_s.passed is True
    assert math.isclose(qc_s.window_area_mm2, 80.0, abs_tol=1e-13)


# ---------------------------------------------------------------------------
# 2. Clinical failure modes + mid-segment / corner-arc continuous accuracy
# ---------------------------------------------------------------------------


def test_psaa_mid_segment_crossing_interior_large_artery_hemorrhage_risk() -> None:
    """Endpoints are 20 mm away from window center (15 mm outside edge), yet the
    mid-segment crosses straight through the osteotomy window interior -> 0 vertex blind spot!
    """
    win = _baseline_window()
    large_crossing_psaa = PsaaVesselCanalSpec(
        vessel_id="PSAA-LARGE-CROSS",
        points_lps=((-20.0, 0.0, 7.0), (20.0, 0.0, 7.0)),
        vessel_diameter_mm=2.2,
        is_intraosseous=True,
    )
    qc = evaluate_lateral_sinus_window_qc(
        win,
        psaa_vessels=(large_crossing_psaa,),
        thresholds=_baseline_thresholds(),
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.min_psaa_clearance_mm is not None
    assert math.isclose(qc.min_psaa_clearance_mm, -1.1, abs_tol=1e-13)
    assert qc.max_psaa_diameter_mm == 2.2
    assert qc.failure_reasons == (
        "PSAA_VESSEL_CLEARANCE_VIOLATION",
        "LARGE_PSAA_HEMORRHAGE_RISK",
    )


def test_psaa_small_close_plus_large_distant_does_not_false_trigger_hemorrhage_risk() -> None:
    """Per-vessel evaluation: small vessel too close + large vessel safely distant ->
    ONLY PSAA_VESSEL_CLEARANCE_VIOLATION (NOT LARGE_PSAA_HEMORRHAGE_RISK!).
    """
    win = _baseline_window()
    small_close = PsaaVesselCanalSpec(
        vessel_id="PSAA-SMALL-CLOSE",
        points_lps=((-10.0, 0.0, 12.0), (10.0, 0.0, 12.0)),  # 1 mm above top border -> clr = 0.6 < 2.0
        vessel_diameter_mm=0.8,
        is_intraosseous=False,
    )
    large_far = PsaaVesselCanalSpec(
        vessel_id="PSAA-LARGE-FAR",
        points_lps=((-10.0, 0.0, 22.0), (10.0, 0.0, 22.0)),  # 11 mm above top border -> clr = 9.75 >= 2.0
        vessel_diameter_mm=2.5,
        is_intraosseous=True,
    )
    qc = evaluate_lateral_sinus_window_qc(
        win,
        psaa_vessels=(small_close, large_far),
        thresholds=_baseline_thresholds(),
    )
    assert qc.passed is False
    assert qc.failure_reasons == ("PSAA_VESSEL_CLEARANCE_VIOLATION",)
    assert qc.max_psaa_diameter_mm == 2.5
    assert qc.min_psaa_clearance_mm is not None
    assert math.isclose(qc.min_psaa_clearance_mm, 0.6, abs_tol=1e-13)


def test_continuous_3d_skew_segment_corner_arc_matches_dense_ground_truth() -> None:
    """Skew 3D segment grazing a rounded corner (neither endpoint closest) matches dense sampling."""
    half_w, half_h, r = 5.0, 4.0, 2.0
    p0 = (2.0, 6.5, -3.5)
    p1 = (8.0, 1.0, 4.0)
    exact_d = _segment_to_rounded_rect_dist_local(p0, p1, half_w, half_h, r)

    # Dense brute-force check (200,000 samples)
    ts = np.linspace(0.0, 1.0, 200_001)
    xs = p0[0] + ts * (p1[0] - p0[0])
    ys = p0[1] + ts * (p1[1] - p0[1])
    zs = p0[2] + ts * (p1[2] - p0[2])
    qx = np.maximum(0.0, np.abs(xs) - (half_w - r))
    qy = np.maximum(0.0, np.abs(ys) - (half_h - r))
    d_xy = np.maximum(0.0, np.hypot(qx, qy) - r)
    brute_d = float(np.min(np.hypot(d_xy, zs)))

    # Endpoints must be strictly further than interior minimum
    d0 = _segment_to_rounded_rect_dist_local(p0, p0, half_w, half_h, r)
    d1 = _segment_to_rounded_rect_dist_local(p1, p1, half_w, half_h, r)
    assert exact_d < d0 - 0.5 and exact_d < d1 - 0.5
    assert exact_d <= brute_d + 1e-12
    assert abs(exact_d - brute_d) < 1e-9


@pytest.mark.parametrize("xs", [(-1e8, 5), (-1e8, -20, 5)])
def test_long_psaa_corner_intersection_is_invariant_to_subdivision_and_reversal(xs) -> None:
    points = tuple((x, x - 5, x + 6) for x in xs)
    # Minimize 2*(x-3-sqrt(2))**2 + (5-x)**2 over the upper right arc.
    expected = (2 - math.sqrt(2)) * math.sqrt(2 / 3) - 0.6
    for order in (points, points[::-1]):
        qc = evaluate_lateral_sinus_window_qc(
            _baseline_window(), thresholds=_baseline_thresholds(min_psaa_clearance_mm=0.1),
            psaa_vessels=[PsaaVesselCanalSpec("X", order, 1.2)], obstacles=[_safe_root()],
        )
        diag = lateral_sinus_window_diagnostics(qc)
        assert qc.status == diag["status"] == "FAIL"
        assert qc.failure_reasons == ("PSAA_VESSEL_CLEARANCE_VIOLATION",)
        assert qc.min_psaa_clearance_mm == pytest.approx(expected, abs=1e-14)
        assert diag["min_psaa_clearance_mm_overall"] == qc.min_psaa_clearance_mm


def test_long_psaa_endpoint_below_tolerance_is_preserved() -> None:
    points = ((-1e9, 0, 7), (-7.5 + 2**-25, 0, 7))
    for order in (points, points[::-1]):
        qc = evaluate_lateral_sinus_window_qc(
            _baseline_window(), thresholds=_baseline_thresholds(),
            psaa_vessels=[PsaaVesselCanalSpec("X", order, 1)], obstacles=[_safe_root()],
        )
        assert qc.min_psaa_clearance_mm == 2 - 2**-25
        assert qc.status == lateral_sinus_window_diagnostics(qc)["status"] == "FAIL"


@pytest.mark.parametrize("d", [0, 1000, 5000])
@pytest.mark.parametrize(("i", "j"), [(0, -5), (3, -4)])
def test_near_parallel_frame_preserves_floor_failure_after_rotation_and_shift(d, i, j) -> None:
    window = _baseline_window(
        center_lps=(d, 0, 7), buccal_normal_lps=(i, j, 0), superior_dir_lps=(i, j, 5.05e-6),
        sinus_floor_plane_point_lps=(d + 8 * i, 8 * j, 1.000000004),
    )
    qc = evaluate_lateral_sinus_window_qc(
        window, thresholds=_baseline_thresholds(),
        psaa_vessels=[PsaaVesselCanalSpec("P", ((d, 0, 18),) * 2, 1)],
        obstacles=[dc_replace(_safe_root(), points_lps=((d, 0, 25),) * 2)],
    )
    assert qc.inferior_border_height_above_floor_mm == pytest.approx(1.999999996, abs=1e-14)
    assert qc.failure_reasons == ("INFERIOR_BORDER_HEIGHT_OUT_OF_RANGE",)
    assert qc.status == lateral_sinus_window_diagnostics(qc)["status"] == "FAIL"


def test_underwood_septum_piercing_window_plane_fails() -> None:
    """Septum segment goes from y=-6 to y=+6 piercing the window interior at (0, 0, 7)."""
    win = _baseline_window()
    piercing_septum = AntralSeptumObstacleSpec(
        septum_id="SEPTUM-PIERCE",
        obstacle_kind="underwood_septum",
        points_lps=((0.0, -6.0, 7.0), (0.0, 6.0, 7.0)),
        safety_radius_mm=1.0,
    )
    qc = evaluate_lateral_sinus_window_qc(
        win,
        obstacles=(piercing_septum,),
        thresholds=_baseline_thresholds(),
    )
    assert qc.passed is False
    assert qc.failure_reasons == ("ANTRAL_SEPTUM_INTERFERENCE",)
    assert qc.min_septum_clearance_mm is not None
    assert math.isclose(qc.min_septum_clearance_mm, -1.0, abs_tol=1e-13)


def test_adjacent_premolar_root_and_infraorbital_foramen_violations() -> None:
    win = _baseline_window()
    close_root = AntralSeptumObstacleSpec(
        septum_id="ROOT-R15-CLOSE",
        obstacle_kind="adjacent_tooth_root",
        points_lps=((-6.5, 0.0, 2.0), (-6.5, 0.0, 12.0)),  # dist=1.5, rad=0.5 -> clr=1.0 < 2.0
        safety_radius_mm=0.5,
    )
    qc_root = evaluate_lateral_sinus_window_qc(
        win,
        obstacles=(close_root,),
        thresholds=_baseline_thresholds(),
    )
    assert qc_root.passed is False
    assert qc_root.failure_reasons == ("ADJACENT_ROOT_CLEARANCE_VIOLATION",)
    assert qc_root.min_root_clearance_mm is not None
    assert math.isclose(qc_root.min_root_clearance_mm, 1.0, abs_tol=1e-13)

    close_foramen = AntralSeptumObstacleSpec(
        septum_id="FORAMEN-IOF",
        obstacle_kind="infraorbital_foramen",
        points_lps=((0.0, 0.0, 12.0), (2.0, 0.0, 12.0)),  # dist=1.0, rad=0.5 -> clr=0.5 < 2.0
        safety_radius_mm=0.5,
    )
    qc_iof = evaluate_lateral_sinus_window_qc(
        win,
        obstacles=(close_foramen,),
        thresholds=_baseline_thresholds(),
    )
    assert qc_iof.passed is False
    assert qc_iof.failure_reasons == ("INFRAORBITAL_FORAMEN_CLEARANCE_VIOLATION",)
    assert qc_iof.min_root_clearance_mm is None
    assert lateral_sinus_window_diagnostics(qc_iof)["blocking_reasons"] == list(qc_iof.failure_reasons)
    assert qc_iof.min_foramen_clearance_mm is not None
    assert math.isclose(qc_iof.min_foramen_clearance_mm, 0.5, abs_tol=1e-13)


def test_sharp_corner_inferior_border_wall_thickness_and_dimension_bounds() -> None:
    th = _baseline_thresholds()

    # Sharp 0.2 mm corner radius (Schneiderian membrane tear risk)
    qc_sharp = evaluate_lateral_sinus_window_qc(_baseline_window(corner_radius_mm=0.2), thresholds=th)
    assert qc_sharp.failure_reasons == ("WINDOW_CORNER_RADIUS_TOO_SHARP",)

    # Inferior border below sinus floor (-1.0 mm) & too high above floor (7.0 mm)
    qc_below = evaluate_lateral_sinus_window_qc(_baseline_window(center_lps=(0.0, 0.0, 3.0)), thresholds=th)
    assert qc_below.inferior_border_height_above_floor_mm == -1.0
    assert qc_below.failure_reasons == ("INFERIOR_BORDER_HEIGHT_OUT_OF_RANGE",)

    qc_high = evaluate_lateral_sinus_window_qc(_baseline_window(center_lps=(0.0, 0.0, 11.0)), thresholds=th)
    assert qc_high.inferior_border_height_above_floor_mm == 7.0
    assert qc_high.failure_reasons == ("INFERIOR_BORDER_HEIGHT_OUT_OF_RANGE",)

    # Thick 4.5 mm lateral wall
    qc_wall = evaluate_lateral_sinus_window_qc(_baseline_window(lateral_wall_thickness_mm=4.5), thresholds=th)
    assert qc_wall.failure_reasons == ("LATERAL_WALL_TOO_THICK",)

    # Width too narrow / too wide, height too short / too tall
    assert evaluate_lateral_sinus_window_qc(_baseline_window(width_mm=6.5), thresholds=th).failure_reasons == (
        "WINDOW_WIDTH_OUT_OF_RANGE",
    )
    assert evaluate_lateral_sinus_window_qc(_baseline_window(width_mm=16.5), thresholds=th).failure_reasons == (
        "WINDOW_WIDTH_OUT_OF_RANGE",
    )
    assert evaluate_lateral_sinus_window_qc(
        _baseline_window(height_mm=5.0, center_lps=(0.0, 0.0, 5.5)),
        thresholds=th,
    ).failure_reasons == ("WINDOW_HEIGHT_OUT_OF_RANGE",)
    assert evaluate_lateral_sinus_window_qc(
        _baseline_window(height_mm=12.0, center_lps=(0.0, 0.0, 9.0)),
        thresholds=th,
    ).failure_reasons == ("WINDOW_HEIGHT_OUT_OF_RANGE",)


# ---------------------------------------------------------------------------
# 3. 16x SE(3) 1000 mm invariance, ULP boundaries, permutation, 1e200/1e-320
# ---------------------------------------------------------------------------


def _rot_matrix(axis: Tuple[float, float, float], angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ux, uy, uz = u
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(u, u)


def _apply_se3_pt(r_mat: np.ndarray, t_vec: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = r_mat @ np.asarray(pt, dtype=np.float64) + t_vec
    return (float(out[0]), float(out[1]), float(out[2]))


def _apply_se3_dir(r_mat: np.ndarray, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = r_mat @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def test_se3_16x_1000mm_invariance() -> None:
    """16 deterministic proper rotations + ~1000 mm translations preserve EVERY metric < 1e-11."""
    win = _baseline_window()
    th = _baseline_thresholds()
    skew_psaa = PsaaVesselCanalSpec(
        vessel_id="PSAA-SKEW",
        points_lps=((-7.5, -2.0, 10.5), (1.0, 1.5, 13.5), (9.0, 3.0, 9.0)),
        vessel_diameter_mm=1.6,
        is_intraosseous=True,
    )
    septum = AntralSeptumObstacleSpec(
        septum_id="SEPTUM-SKEW",
        obstacle_kind="underwood_septum",
        points_lps=((7.0, -3.0, 3.0), (8.5, 2.5, 12.0)),
        safety_radius_mm=0.75,
    )
    root = AntralSeptumObstacleSpec(
        septum_id="ROOT-SKEW",
        obstacle_kind="adjacent_tooth_root",
        points_lps=((-8.2, -1.5, 1.0), (-7.0, 1.0, 11.0)),
        safety_radius_mm=0.6,
    )
    foramen = AntralSeptumObstacleSpec(
        septum_id="IOF-SKEW",
        obstacle_kind="infraorbital_foramen",
        points_lps=((-1.0, -4.0, 15.0), (2.0, -2.5, 16.0)),
        safety_radius_mm=1.2,
    )

    ref = evaluate_lateral_sinus_window_qc(
        win,
        psaa_vessels=(skew_psaa,),
        obstacles=(septum, root, foramen),
        thresholds=th,
    )

    axes = [
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0),
        (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, -1.0, 3.0),
        (-3.0, 2.0, 1.0), (1.0, -4.0, 2.0), (5.0, 1.0, -2.0), (-1.0, -2.0, 4.0),
        (3.0, 5.0, -1.0), (-2.0, 3.0, -5.0), (4.0, -1.0, -3.0), (0.3, -0.7, 0.6),
    ]
    for i, ax in enumerate(axes):
        angle = 0.37 * (i + 1)
        r_mat = _rot_matrix(ax, angle)
        t_vec = np.array([1000.0 + 37.0 * i, -1000.0 + 19.0 * i, 1000.0 - 23.0 * i], dtype=np.float64)

        win_t = LateralSinusWindowSpec(
            window_id=win.window_id,
            center_lps=_apply_se3_pt(r_mat, t_vec, win.center_lps),
            buccal_normal_lps=_apply_se3_dir(r_mat, win.buccal_normal_lps),
            superior_dir_lps=_apply_se3_dir(r_mat, win.superior_dir_lps),
            width_mm=win.width_mm,
            height_mm=win.height_mm,
            corner_radius_mm=win.corner_radius_mm,
            lateral_wall_thickness_mm=win.lateral_wall_thickness_mm,
            sinus_floor_plane_point_lps=_apply_se3_pt(r_mat, t_vec, win.sinus_floor_plane_point_lps),
        )
        psaa_t = PsaaVesselCanalSpec(
            vessel_id=skew_psaa.vessel_id,
            points_lps=tuple(_apply_se3_pt(r_mat, t_vec, p) for p in skew_psaa.points_lps),
            vessel_diameter_mm=skew_psaa.vessel_diameter_mm,
            is_intraosseous=skew_psaa.is_intraosseous,
        )
        obs_t = tuple(
            AntralSeptumObstacleSpec(
                septum_id=o.septum_id,
                obstacle_kind=o.obstacle_kind,
                points_lps=tuple(_apply_se3_pt(r_mat, t_vec, p) for p in o.points_lps),
                safety_radius_mm=o.safety_radius_mm,
            )
            for o in (septum, root, foramen)
        )
        got = evaluate_lateral_sinus_window_qc(
            win_t,
            psaa_vessels=(psaa_t,),
            obstacles=obs_t,
            thresholds=th,
        )
        assert got.status == ref.status
        assert got.passed is ref.passed
        assert got.failure_reasons == ref.failure_reasons
        assert abs(got.window_area_mm2 - ref.window_area_mm2) < 1e-11
        assert abs(got.inferior_border_height_above_floor_mm - ref.inferior_border_height_above_floor_mm) < 1e-11
        assert got.min_psaa_clearance_mm is not None and ref.min_psaa_clearance_mm is not None
        assert abs(got.min_psaa_clearance_mm - ref.min_psaa_clearance_mm) < 1e-11
        assert got.min_septum_clearance_mm is not None and ref.min_septum_clearance_mm is not None
        assert abs(got.min_septum_clearance_mm - ref.min_septum_clearance_mm) < 1e-11
        assert got.min_root_clearance_mm is not None and ref.min_root_clearance_mm is not None
        assert abs(got.min_root_clearance_mm - ref.min_root_clearance_mm) < 1e-11
        assert got.min_foramen_clearance_mm is not None and ref.min_foramen_clearance_mm is not None
        assert abs(got.min_foramen_clearance_mm - ref.min_foramen_clearance_mm) < 1e-11


def test_scale_aware_ulp_boundary_tolerance() -> None:
    """Scale-aware tolerance 1e-9 * max(1.0, abs(thr)): inside 0.5*tol PASSES, outside 2.0*tol FAILS."""
    th = _baseline_thresholds()

    def _btol(thr: float) -> float:
        return 1e-9 * max(1.0, abs(thr))

    assessed = dict(psaa_vessels=(_safe_psaa(),), obstacles=(_safe_root(),), thresholds=th)
    # Width lower bound (8.0 mm)
    tol_w = _btol(th.min_window_width_mm)
    assert evaluate_lateral_sinus_window_qc(_baseline_window(width_mm=8.0 - 0.5 * tol_w), **assessed).passed is True
    assert evaluate_lateral_sinus_window_qc(_baseline_window(width_mm=8.0 - 2.0 * tol_w), thresholds=th).failure_reasons == (
        "WINDOW_WIDTH_OUT_OF_RANGE",
    )

    # Lateral wall upper bound (3.0 mm)
    tol_wall = _btol(th.max_lateral_wall_thickness_mm)
    assert evaluate_lateral_sinus_window_qc(
        _baseline_window(lateral_wall_thickness_mm=3.0 + 0.5 * tol_wall),
        **assessed,
    ).passed is True
    assert evaluate_lateral_sinus_window_qc(
        _baseline_window(lateral_wall_thickness_mm=3.0 + 2.0 * tol_wall),
        thresholds=th,
    ).failure_reasons == ("LATERAL_WALL_TOO_THICK",)

    # PSAA clearance lower bound (2.0 mm): window top at z=11, vessel diameter=1.0 -> center at z=13.5 gives clr=2.0
    tol_p = _btol(th.min_psaa_clearance_mm)
    v_pass = PsaaVesselCanalSpec(
        vessel_id="PSAA-BOUND-PASS",
        points_lps=((-4.0, 0.0, 13.5 - 0.5 * tol_p), (4.0, 0.0, 13.5 - 0.5 * tol_p)),
        vessel_diameter_mm=1.0,
    )
    v_fail = PsaaVesselCanalSpec(
        vessel_id="PSAA-BOUND-FAIL",
        points_lps=((-4.0, 0.0, 13.5 - 2.0 * tol_p), (4.0, 0.0, 13.5 - 2.0 * tol_p)),
        vessel_diameter_mm=1.0,
    )
    assert evaluate_lateral_sinus_window_qc(
        _baseline_window(), psaa_vessels=(v_pass,), obstacles=(_safe_root(),), thresholds=th
    ).passed is True
    assert evaluate_lateral_sinus_window_qc(_baseline_window(), psaa_vessels=(v_fail,), thresholds=th).failure_reasons == (
        "PSAA_VESSEL_CLEARANCE_VIOLATION",
    )


def test_permutation_and_polyline_reversal_invariance() -> None:
    win = _baseline_window()
    th = _baseline_thresholds()
    v1 = PsaaVesselCanalSpec("PSAA-1", ((-8.0, -1.0, 13.0), (0.0, 0.5, 14.0), (8.0, 1.0, 12.2)), 1.2)
    v2 = PsaaVesselCanalSpec("PSAA-2", ((-6.0, 2.0, 15.0), (6.0, -2.0, 11.8)), 2.3)
    o1 = AntralSeptumObstacleSpec("SEP-1", "underwood_septum", ((6.0, -2.0, 4.0), (7.5, 2.0, 10.0)), 0.8)
    o2 = AntralSeptumObstacleSpec("ROOT-1", "adjacent_tooth_root", ((-6.2, -1.0, 3.0), (-7.0, 1.0, 10.0)), 0.7)
    o3 = AntralSeptumObstacleSpec("IOF-1", "infraorbital_foramen", ((-1.0, 0.0, 14.5), (1.0, 0.0, 14.8)), 1.0)

    ref = evaluate_lateral_sinus_window_qc(win, psaa_vessels=(v1, v2), obstacles=(o1, o2, o3), thresholds=th)

    # Reverse lists AND reverse every polyline's point order
    v1_rev = PsaaVesselCanalSpec(v1.vessel_id, tuple(reversed(v1.points_lps)), v1.vessel_diameter_mm)
    v2_rev = PsaaVesselCanalSpec(v2.vessel_id, tuple(reversed(v2.points_lps)), v2.vessel_diameter_mm)
    o1_rev = AntralSeptumObstacleSpec(o1.septum_id, o1.obstacle_kind, tuple(reversed(o1.points_lps)), o1.safety_radius_mm)
    o2_rev = AntralSeptumObstacleSpec(o2.septum_id, o2.obstacle_kind, tuple(reversed(o2.points_lps)), o2.safety_radius_mm)
    o3_rev = AntralSeptumObstacleSpec(o3.septum_id, o3.obstacle_kind, tuple(reversed(o3.points_lps)), o3.safety_radius_mm)

    perm = evaluate_lateral_sinus_window_qc(
        win,
        psaa_vessels=(v2_rev, v1_rev),
        obstacles=(o3_rev, o1_rev, o2_rev),
        thresholds=th,
    )
    assert perm.failure_reasons == ref.failure_reasons
    assert perm.status == ref.status
    assert perm.min_psaa_clearance_mm == ref.min_psaa_clearance_mm
    assert perm.max_psaa_diameter_mm == ref.max_psaa_diameter_mm
    assert perm.min_septum_clearance_mm == ref.min_septum_clearance_mm
    assert perm.min_root_clearance_mm == ref.min_root_clearance_mm
    assert perm.min_foramen_clearance_mm == ref.min_foramen_clearance_mm


def test_direction_scaling_1e200_and_1e_320_and_collinear_rejection() -> None:
    th = _baseline_thresholds()
    assessed = dict(psaa_vessels=(_safe_psaa(),), obstacles=(_safe_root(),), thresholds=th)
    ref = evaluate_lateral_sinus_window_qc(_baseline_window(), **assessed)

    for scale in (1e200, 1e-320):
        w_scaled = _baseline_window(
            buccal_normal_lps=(0.0, -scale, 0.0),
            superior_dir_lps=(0.0, 0.0, scale),
        )
        m_hat, s_hat, b_hat = w_scaled.orthonormal_frame()
        assert math.isclose(math.hypot(*m_hat), 1.0, abs_tol=1e-14)
        assert math.isclose(math.hypot(*s_hat), 1.0, abs_tol=1e-14)
        assert math.isclose(math.hypot(*b_hat), 1.0, abs_tol=1e-14)
        got = evaluate_lateral_sinus_window_qc(w_scaled, **assessed)
        assert got.passed is True
        assert got.min_psaa_clearance_mm == ref.min_psaa_clearance_mm
        assert got.inferior_border_height_above_floor_mm == ref.inferior_border_height_above_floor_mm

    # Collinear and zero directions must fail closed
    with pytest.raises(LateralSinusWindowError):
        _baseline_window(buccal_normal_lps=(0.0, 0.0, 1.0), superior_dir_lps=(0.0, 0.0, -2.0))
    with pytest.raises(LateralSinusWindowError):
        _baseline_window(buccal_normal_lps=(0.0, 0.0, 0.0))
    with pytest.raises(LateralSinusWindowError):
        _baseline_window(corner_radius_mm=4.1)  # 2 * 4.1 > height 8.0


# ---------------------------------------------------------------------------
# 4. Tamper-proof, EvilStr, subclass, @property, monkeypatch & NFC/NFD/NFKC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("operation", ["construct", "serialize"])
def test_patched_validate_cannot_authorize_forged_pass(monkeypatch, operation) -> None:
    qc = evaluate_lateral_sinus_window_qc(
        _baseline_window(width_mm=5.0, corner_radius_mm=1.0),
        thresholds=_baseline_thresholds(), psaa_vessels=[_safe_psaa()], obstacles=[_safe_root()],
    )
    assert qc.status == "FAIL"
    monkeypatch.setattr(LateralSinusWindowQC, "validate", lambda self: None)
    assert qc.to_dict()["status"] == "FAIL"
    changes = dict(status="PASS", passed=True, failure_reasons=())
    with pytest.raises(LateralSinusWindowError, match="STATUS_OR_REASONS_MISMATCH_RECOMPUTED"):
        if operation == "construct":
            dc_replace(qc, **changes)
        else:
            qc.__dict__.update(changes)
            qc.to_dict()


def test_tamper_forged_pass_replace_evilstr_property_and_monkeypatch(monkeypatch: pytest.MonkeyPatch) -> None:
    th = _baseline_thresholds()
    fail_qc = evaluate_lateral_sinus_window_qc(
        _baseline_window(corner_radius_mm=0.2),
        thresholds=th,
    )
    assert fail_qc.passed is False

    # 1. dataclasses.replace forged PASS
    with pytest.raises(LateralSinusWindowError):
        dc_replace(fail_qc, status="PASS", passed=True, failure_reasons=())

    # 2. object.__setattr__ forged PASS -> caught by BOTH qc.validate() and chairside wrapper
    forged = copy.copy(fail_qc)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "failure_reasons", ())
    with pytest.raises(LateralSinusWindowError):
        forged.validate()
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([forged])

    # 3. EvilStr in window_id / failure_reasons / case_tag
    class EvilStr(str):
        pass

    with pytest.raises(LateralSinusWindowError):
        _baseline_window(window_id=EvilStr("LSW-16"))
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([fail_qc], case_tag=EvilStr("CASE-16"))

    # 4. Subclass & class @property shadowing (constructed via object.__new__ to bypass __init__)
    class FakeQC(LateralSinusWindowQC):
        @property
        def passed(self) -> bool:  # type: ignore[override]
            return True

    fake_sub = object.__new__(FakeQC)
    object.__getattribute__(fake_sub, "__dict__").update(object.__getattribute__(fail_qc, "__dict__"))
    assert fake_sub.passed is True  # @property shadows __dict__["passed"] == False
    with pytest.raises(LateralSinusWindowError):
        fake_sub.validate()
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([fake_sub])

    # 4b. EvilStr __dict__ key spoofing
    spoofed = copy.copy(fail_qc)
    raw_d = object.__getattribute__(spoofed, "__dict__")
    raw_d.pop("status")
    raw_d[EvilStr("status")] = "FAIL"
    with pytest.raises(LateralSinusWindowError):
        spoofed.validate()
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([spoofed])

    # 4c. Dynamic class @property shadowing directly on LateralSinusWindowQC (caught by descriptor check!)
    monkeypatch.setattr(LateralSinusWindowQC, "passed", property(lambda self: True), raising=False)
    with pytest.raises(LateralSinusWindowError):
        fail_qc.validate()
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([fail_qc])
    monkeypatch.undo()

    # 5. Monkeypatching validate(), _compute_qc_core, AND ivn.phi_f06_guard cannot weaken step wrapper!
    monkeypatch.setattr(LateralSinusWindowQC, "validate", lambda self: None)
    monkeypatch.setattr(lsw_mod, "_compute_qc_core", lambda *a, **k: {"status": "PASS", "passed": True})
    monkeypatch.setattr(phi_guard_mod, "validate_clean_identifier", lambda v, **k: str(v))

    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([forged])
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([fail_qc], case_tag="PatientName=Nguyen Van A")

    # 6. EvilList & empty sequence rejection
    class EvilList(list):
        pass

    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics(EvilList([fail_qc]))
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([])


def test_nfc_nfd_nfkc_duplicate_id_rejection() -> None:
    th = _baseline_thresholds()
    win = _baseline_window()

    # Vessel NFC vs NFD duplicate
    nfc_id = unicodedata.normalize("NFC", "răng 16")
    nfd_id = unicodedata.normalize("NFD", "răng 16")
    assert nfc_id != nfd_id
    v_nfc = PsaaVesselCanalSpec(nfc_id, ((-8.0, 0.0, 16.0), (8.0, 0.0, 16.0)), 1.0)
    v_nfd = PsaaVesselCanalSpec(nfd_id, ((-8.0, 0.0, 18.0), (8.0, 0.0, 18.0)), 1.0)
    with pytest.raises(LateralSinusWindowError):
        evaluate_lateral_sinus_window_qc(win, psaa_vessels=(v_nfc, v_nfd), thresholds=th)

    # Vessel ASCII vs NFKC fullwidth duplicate
    v_ascii = PsaaVesselCanalSpec("PSAA-1", ((-8.0, 0.0, 16.0), (8.0, 0.0, 16.0)), 1.0)
    for equivalent in ("ＰＳＡＡ-1", "PSAA-¹"):
        v_nfkc = dc_replace(v_ascii, vessel_id=equivalent)
        with pytest.raises(LateralSinusWindowError, match="DUPLICATE_VESSEL_ID"):
            evaluate_lateral_sinus_window_qc(win, psaa_vessels=(v_ascii, v_nfkc), thresholds=th)

    # Obstacle NFC vs NFD duplicate
    o_nfc = AntralSeptumObstacleSpec(nfc_id, "underwood_septum", ((10.0, 0.0, 2.0), (10.0, 0.0, 12.0)), 1.0)
    o_nfd = AntralSeptumObstacleSpec(nfd_id, "underwood_septum", ((12.0, 0.0, 2.0), (12.0, 0.0, 12.0)), 1.0)
    with pytest.raises(LateralSinusWindowError):
        evaluate_lateral_sinus_window_qc(win, obstacles=(o_nfc, o_nfd), thresholds=th)

    # Multi-window duplicate window_id (NFC vs NFD and NFKC) in chairside wrapper
    qc1 = evaluate_lateral_sinus_window_qc(_baseline_window(window_id=nfc_id), thresholds=th)
    qc2 = evaluate_lateral_sinus_window_qc(_baseline_window(window_id=nfd_id), thresholds=th)
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([qc1, qc2])

    qc3 = evaluate_lateral_sinus_window_qc(_baseline_window(window_id="LSW-1"), thresholds=th)
    for equivalent in ("ＬＳＷ-1", "LSW-¹"):
        qc4 = evaluate_lateral_sinus_window_qc(_baseline_window(window_id=equivalent), thresholds=th)
        with pytest.raises(LateralSinusWindowStepError, match="DUPLICATE_WINDOW_ID"):
            lateral_sinus_window_diagnostics([qc3, qc4])


def test_fullwidth_decimal_rejected_before_duplicate_checks() -> None:
    with pytest.raises(LateralSinusWindowError) as vessel:
        dc_replace(_safe_psaa(), vessel_id="PSAA-１")
    assert str(vessel.value) == "vessel_id: FORBIDDEN_UNICODE_CATEGORY"
    with pytest.raises(LateralSinusWindowError) as window:
        _baseline_window(window_id="LSW-１")
    assert str(window.value) == "window_id: FORBIDDEN_UNICODE_CATEGORY"


# ---------------------------------------------------------------------------
# 5. Zero-echo PHI / DICOM / F06 + clean Vietnamese labels + ReviewGraph immutability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("secret_payload", "canary"),
    [
        ("CANARY^TEST", "CANARY"),
        ("(0010,0010)", "0010"),
        ("0010|0020", "0010"),
        ("PatientName=Tran_Van_Bi", "Tran_Van_Bi"),
        ("PatientID=987654321", "987654321"),
        ("doctor.secret@hospital.vn", "hospital.vn"),
        ("123-45-6789", "6789"),
        ("0912-345-678", "0912"),
        ("/Users/clinic/secret.dcm", "secret.dcm"),
        ("650 HU cortical", "650"),
        ("Mật độ xương D2", "D2"),
        ("Xương D\u20102", "Xương"),
    ],
)
def test_zero_echo_phi_dicom_f06_rejected(secret_payload: str, canary: str) -> None:
    th = _baseline_thresholds()
    with pytest.raises(LateralSinusWindowError) as exc_win:
        _baseline_window(window_id=secret_payload)
    assert canary not in str(exc_win.value)

    with pytest.raises(LateralSinusWindowError) as exc_v:
        PsaaVesselCanalSpec(secret_payload, ((-8.0, 0.0, 16.0), (8.0, 0.0, 16.0)), 1.0)
    assert canary not in str(exc_v.value)

    with pytest.raises(LateralSinusWindowError) as exc_o:
        AntralSeptumObstacleSpec(secret_payload, "underwood_septum", ((10.0, 0.0, 2.0), (10.0, 0.0, 12.0)), 1.0)
    assert canary not in str(exc_o.value)

    qc = evaluate_lateral_sinus_window_qc(_baseline_window(), thresholds=th)
    with pytest.raises(LateralSinusWindowStepError) as exc_step:
        lateral_sinus_window_diagnostics([qc], case_tag=secret_payload)
    assert canary not in str(exc_step.value)


def test_review_graph_requires_exact_storage_and_original_log(monkeypatch: pytest.MonkeyPatch) -> None:
    qc = evaluate_lateral_sinus_window_qc(
        _baseline_window(), thresholds=_baseline_thresholds(),
        psaa_vessels=[_safe_psaa()], obstacles=[_safe_root()],
    )

    def reject(graph):
        with pytest.raises(LateralSinusWindowStepError, match="review_graph"):
            lateral_sinus_window_diagnostics(qc, review_graph=graph)

    class Spoof:
        @property
        def __class__(self):
            pytest.fail("diagnostics accessed spoofed __class__")

    reject(Spoof())
    reject(type("Sub", (ReviewGraph,), {})())
    reject(object.__new__(ReviewGraph))
    incomplete = ReviewGraph()
    incomplete.__dict__ = {"a": {}, "log": []}
    reject(incomplete)
    extra = ReviewGraph()
    extra.__dict__["extra"] = None
    reject(extra)
    evil = ReviewGraph()
    evil.__dict__[type("EvilStr", (str,), {})("a")] = evil.__dict__.pop("a")
    reject(evil)

    for field, invalid in (("_log_entries", []), ("_log_entries", ReviewGraph().log),
                           ("_events", ()), ("_events", type("List", (list,), {})())):
        graph = ReviewGraph()
        graph.__dict__[field] = invalid
        reject(graph)
        assert graph.__dict__[field] is invalid

    graph = ReviewGraph()
    with monkeypatch.context() as patch:
        patch.delattr(ReviewGraph, "log")
        reject(graph)
    with monkeypatch.context() as patch:
        patch.setattr(ReviewGraph, "log", property(lambda self: pytest.fail("read replacement log")))
        reject(graph)
    assert lateral_sinus_window_diagnostics(qc, review_graph=graph)["review_graph_attached"] is True


@pytest.fixture
def graph_qc():
    return evaluate_lateral_sinus_window_qc(
        _baseline_window(), thresholds=_baseline_thresholds(),
        psaa_vessels=[_safe_psaa()], obstacles=[_safe_root()],
    )


@pytest.mark.parametrize("target, names", [
    ("graph", ("a", "_events", "_log_entries", "_artifact_specs", "_chain_bindings",
               "_retired_decision_seals", "_version_bump_ns", "_graph_nonce", "__getattribute__")),
    ("artifact", ("id", "kind", "version", "state", "depends_on", "__getattribute__")),
    ("log", ("_owner", "__getattribute__", "__iter__", "__len__")),
])
def test_review_graph_rejects_shadowing_without_dispatch(graph_qc, monkeypatch, target, names) -> None:
    graph = ReviewGraph()
    graph.add(Artifact("seg", "segmentation"))
    cls = {"graph": ReviewGraph, "artifact": Artifact, "log": type(graph.log)}[target]
    before = copy.deepcopy(vars(graph))

    def unexpected(*args):
        pytest.fail("diagnostics invoked a replacement descriptor")

    for name in names:
        with monkeypatch.context() as patch:
            hook = unexpected if name.startswith("__") else property(unexpected)
            patch.setattr(cls, name, hook, raising=False)
            with pytest.raises(LateralSinusWindowStepError, match="review_graph"):
                lateral_sinus_window_diagnostics(graph_qc, review_graph=graph)
        assert vars(graph) == before


@pytest.mark.parametrize("field", [
    "graph", "a", "_artifact_specs", "_version_bump_ns", "_retired_decision_seals",
    "chain_id", "binding_record", "artifact", "log_state", "event", "entry",
])
def test_review_graph_rejects_nonplain_keys_without_comparing(graph_qc, field) -> None:
    graph = ReviewGraph()
    graph.add(Artifact("seg", "segmentation"))

    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            pytest.fail("diagnostics compared a non-plain key")

    if field == "_retired_decision_seals":
        graph._retired_decision_seals.add(Key("retired"))
    elif field == "chain_id":
        graph._chain_bindings[((Key("seg"), 1),)] = {}
    elif field == "binding_record":
        graph._chain_bindings[(("seg", 1),)] = {Key("seal"): "test"}
    else:
        if field in ("graph", "artifact", "log_state"):
            owner = {"graph": graph, "artifact": graph.a["seg"], "log_state": graph.log}[field]
            # Detach CPython's shared instance keys before installing the equality trap.
            mapping = dict(vars(owner).items())
            owner.__dict__ = mapping
        else:
            mapping = {
                "a": graph.a, "_artifact_specs": graph._artifact_specs,
                "_version_bump_ns": graph._version_bump_ns,
                "event": graph._events[0], "entry": graph.log[0],
            }[field]
        key = next(iter(mapping), "seg")
        mapping[Key(key)] = mapping.pop(key, 1)
    with pytest.raises(LateralSinusWindowStepError, match="review_graph"):
        lateral_sinus_window_diagnostics(graph_qc, review_graph=graph)


def test_review_graph_owner_only_log_and_readonly_deepcopy(graph_qc) -> None:
    graph = ReviewGraph()
    graph.add(Artifact("seg", "segmentation"))
    graph._chain_bindings[(("seg", 1),)] = {"seal": "test"}
    for current in (None, ReviewGraph(), graph, copy.deepcopy(graph)):
        before = copy.deepcopy(vars(current)) if current is not None else None
        diag = lateral_sinus_window_diagnostics(graph_qc, review_graph=current)
        assert diag["review_graph_attached"] is (current is not None)
        assert diag["review_graph_mutated"] is False
        if current is not None:
            assert vars(current) == before
            assert vars(current.log) == {"_owner": current}

    graph.log.injected = 1
    with pytest.raises(LateralSinusWindowStepError, match="review_graph"):
        lateral_sinus_window_diagnostics(graph_qc, review_graph=graph)
    assert graph.log.injected == 1
    del graph.log.injected
    graph.log.append({})
    with pytest.raises(LateralSinusWindowStepError, match="review_graph"):
        lateral_sinus_window_diagnostics(graph_qc, review_graph=graph)


def test_clean_vietnamese_clinical_labels_pass_and_review_graph_immutable() -> None:
    th = _baseline_thresholds()
    vi_upper = "Hàm trên: răng 16"
    vi_lower = "Hàm dưới: răng 46"

    qc_u = evaluate_lateral_sinus_window_qc(
        _baseline_window(window_id=vi_upper),
        psaa_vessels=(PsaaVesselCanalSpec("Động mạch xoang trên", ((-12.0, 0.0, 16.0), (12.0, 0.0, 16.0)), 1.2),),
        obstacles=(AntralSeptumObstacleSpec("Vách ngăn Underwood", "underwood_septum", ((10.0, 0.0, 2.0), (10.0, 0.0, 12.0)), 1.0),),
        thresholds=th,
        case_id=vi_upper,
    )
    qc_l = evaluate_lateral_sinus_window_qc(
        _baseline_window(window_id=vi_lower),
        thresholds=th,
        case_id=vi_lower,
    )
    assert qc_u.passed is True and qc_l.passed is False
    assert qc_l.status == "UNKNOWN"
    assert qc_l.failure_reasons == ("PSAA_UNASSESSED", "OBSTACLES_UNASSESSED")
    assert qc_u.to_dict()["window_id"] == vi_upper
    assert qc_l.to_dict()["window_id"] == vi_lower

    rg = ReviewGraph()
    rg.add(Artifact(id="cbct_seg", kind="segmentation", state="draft_ai"))
    rg.add(Artifact(id="sinus_window", kind="plan", state="draft_ai", depends_on=["cbct_seg"]))
    before_artifacts = {k: (v.id, v.kind, v.version, v.state, list(v.depends_on)) for k, v in rg.a.items()}
    before_log = copy.deepcopy(rg.log)

    diag = lateral_sinus_window_diagnostics([qc_u, qc_l], case_tag=vi_upper, review_graph=rg)
    assert diag["overall_status"] == "UNKNOWN"
    assert diag["passed"] is False
    assert diag["blocking_reasons"] == list(qc_l.failure_reasons)
    assert (diag["n_passed"], diag["n_unknown"], diag["n_failed"]) == (1, 1, 0)
    assert diag["n_windows"] == 2
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert diag["phi_free"] is True
    assert {k: (v.id, v.kind, v.version, v.state, list(v.depends_on)) for k, v in rg.a.items()} == before_artifacts
    assert rg.log == before_log

    # Non-ReviewGraph object must fail closed
    with pytest.raises(LateralSinusWindowStepError):
        lateral_sinus_window_diagnostics([qc_u], review_graph={"fake": True})


# ---------------------------------------------------------------------------
# 6. Real anonymized CBCT smoke (real_lower & real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_anonymized_cbct_smoke(case_key: str) -> None:
    """Smoke-test lateral sinus window QC & chairside diagnostics in the real CBCT_LPS
    frame of both anonymized BlueSky bundles (real_lower & real_upper; research only).
    """
    from ImplantVNLib.logic.real_sample import get_real_bundle, real_bundle_dir

    assert (real_bundle_dir(case_key) / "manifest.json").is_file(), (
        f"Missing real bundle for {case_key!r}; set IMPLANTVN_DEMO_BUNDLE_DIR"
    )
    bundle = get_real_bundle(case_key)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    bone_key = "mandible" if case_key == "real_lower" else "maxilla_skull"
    bone_mask = np.asarray(bundle.masks[bone_key], dtype=bool)
    assert bone_mask.any()

    kji = np.argwhere(bone_mask)
    ijk_mean = np.array([float(kji[:, 2].mean()), float(kji[:, 1].mean()), float(kji[:, 0].mean()), 1.0])
    centroid_lps = tuple(float(v) for v in (affine @ ijk_mean)[:3])
    floor_lps = (centroid_lps[0], centroid_lps[1], centroid_lps[2] - 7.0)

    win = LateralSinusWindowSpec(
        window_id=f"Hàm trên: răng 16" if case_key == "real_upper" else "Hàm dưới: răng 46",
        center_lps=centroid_lps,
        buccal_normal_lps=(0.0, -1.0, 0.0),
        superior_dir_lps=(0.0, 0.0, 1.0),
        width_mm=10.0,
        height_mm=8.0,
        corner_radius_mm=2.0,
        lateral_wall_thickness_mm=1.8,
        sinus_floor_plane_point_lps=floor_lps,
    )
    psaa = PsaaVesselCanalSpec(
        vessel_id=f"PSAA-{case_key}",
        points_lps=(
            (centroid_lps[0] - 12.0, centroid_lps[1], centroid_lps[2] + 9.0),
            (centroid_lps[0] + 12.0, centroid_lps[1], centroid_lps[2] + 9.0),
        ),
        vessel_diameter_mm=1.4,
        is_intraosseous=True,
    )
    septum = AntralSeptumObstacleSpec(
        septum_id=f"SEPTUM-{case_key}",
        obstacle_kind="underwood_septum",
        points_lps=(
            (centroid_lps[0] + 10.0, centroid_lps[1], centroid_lps[2] - 5.0),
            (centroid_lps[0] + 10.0, centroid_lps[1], centroid_lps[2] + 5.0),
        ),
        safety_radius_mm=1.0,
    )
    th = _baseline_thresholds()
    rg = ReviewGraph()
    rg.add(Artifact(id=f"cbct_{case_key}", kind="cbct", state="draft_ai"))
    log_before = copy.deepcopy(rg.log)

    qc = evaluate_lateral_sinus_window_qc(
        win,
        psaa_vessels=(psaa,),
        obstacles=(septum,),
        thresholds=th,
        case_id=case_key,
    )
    assert qc.passed is True
    assert math.isclose(qc.inferior_border_height_above_floor_mm, 3.0, abs_tol=1e-11)
    assert math.isclose(qc.window_area_mm2, 10.0 * 8.0 - (4.0 - math.pi) * 4.0, abs_tol=1e-11)

    diag = lateral_sinus_window_diagnostics([qc], case_tag=case_key, review_graph=rg)
    assert diag["overall_status"] == "PASS"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["review_graph_mutated"] is False
    assert rg.log == log_before
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag


def test_closed_enum_and_zero_duplicated_regex_reuse_of_phi_f06_guard() -> None:
    import ast

    assert LATERAL_SINUS_WINDOW_FAILURE_REASONS == (
        "WINDOW_WIDTH_OUT_OF_RANGE",
        "WINDOW_HEIGHT_OUT_OF_RANGE",
        "WINDOW_CORNER_RADIUS_TOO_SHARP",
        "INFERIOR_BORDER_HEIGHT_OUT_OF_RANGE",
        "PSAA_VESSEL_CLEARANCE_VIOLATION",
        "LARGE_PSAA_HEMORRHAGE_RISK",
        "ANTRAL_SEPTUM_INTERFERENCE",
        "ADJACENT_ROOT_CLEARANCE_VIOLATION",
        "INFRAORBITAL_FORAMEN_CLEARANCE_VIOLATION",
        "LATERAL_WALL_TOO_THICK",
        "PSAA_UNASSESSED",
        "OBSTACLES_UNASSESSED",
    )
    for rel in (
        "ivn/lateral_sinus_window_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/lateral_sinus_window_step.py",
    ):
        tree = ast.parse((_REPO_ROOT / rel).read_text(encoding="utf-8"), feature_version=(3, 9))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        assert "re" not in imported, f"{rel} must reuse ivn.phi_f06_guard instead of duplicating regexes"
        assert "ivn.phi_f06_guard" in imported
