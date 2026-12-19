"""Comprehensive tests for S3-DOD9-CLINICAL-MEASUREMENTS (ivn.clinical_measurements)."""
from __future__ import annotations

import ast
import dataclasses
import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from ivn import frames
from ivn.clinical_measurements import (
    DEFAULT_APICAL_SAFETY_MARGIN_MM,
    DEFAULT_MIN_BONE_PLATE_MM,
    DEFAULT_SAFETY_MARGIN_MM,
    FRAME_ID,
    SCHEMA_VERSION,
    UNIT,
    AngleProtractorMeasurement,
    ClinicalMeasurementError,
    HazardDistanceProbe,
    LinearRulerMeasurement,
    MeasurementAnnotationSet,
    RidgeCrossSectionCaliper,
    _MAX_ITEMS,
    _MAX_POLYLINE_POINTS,
    _MAX_SEQ,
    _MAX_TOTAL_POLYLINE_POINTS,
    measure_3d_distance,
    measure_3point_angle,
    measure_point_to_hazard_curve,
    measure_ridge_caliper,
    measurement_from_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "ivn" / "clinical_measurements.py"


class _EvilStr(str):
    pass


class _EvilDict(dict):
    pass


class _EvilList(list):
    pass


class _EvilFloat(float):
    pass


class _EvilInt(int):
    pass


def _make_rigid_matrix(rng: np.random.Generator, translation_scale: float = 1000.0) -> np.ndarray:
    """Construct a deterministic proper SE(3) matrix (det(R) = +1)."""
    mat = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(mat)
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    t = rng.uniform(-translation_scale, translation_scale, size=3)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = q
    out[:3, 3] = t
    frames.assert_rigid(out, name="test_rigid")
    return out


# ---------------------------------------------------------------------------
# 1. Static AST / portability / zero-Qt/VTK/network hygiene
# ---------------------------------------------------------------------------
def test_module_static_hygiene_and_py39_ast() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH), feature_version=(3, 9))

    forbidden_tops = {
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "qt",
        "qtpy",
        "vtk",
        "vtkmodules",
        "slicer",
        "scipy",
        "urllib",
        "http",
        "socket",
        "requests",
        "httpx",
        "ssl",
        "subprocess",
        "os",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top not in forbidden_tops, f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = node.module.split(".", 1)[0]
            assert top not in forbidden_tops, f"forbidden from-import: {node.module}"
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "bare except forbidden"
            is_only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            assert not is_only_pass, "except: pass forbidden"
        elif isinstance(node, ast.Attribute) and node.attr == "UTC":
            raise AssertionError("datetime.UTC is Python 3.11+ only")


# ---------------------------------------------------------------------------
# 2. LinearRulerMeasurement
# ---------------------------------------------------------------------------
def test_linear_ruler_exact_distance_and_decomposition() -> None:
    m = measure_3d_distance([1.0, 2.0, 3.0], [4.0, 6.0, 15.0], label="Ruler 1")
    assert isinstance(m, LinearRulerMeasurement)
    assert m.frame_id == FRAME_ID
    assert m.unit == UNIT
    assert m.distance_mm == pytest.approx(13.0, abs=1e-12)
    assert m.reference_up_lps is None
    assert m.vertical_mm is None
    assert m.horizontal_mm is None
    assert m.signed_vertical_mm is None

    # With non-unit reference up vector
    md = measure_3d_distance(
        [1.0, 2.0, 3.0],
        [4.0, 6.0, 15.0],
        label="Vertical Check",
        reference_up_lps=[0.0, 0.0, 5.0],
    )
    assert md.reference_up_lps == (0.0, 0.0, 1.0)
    assert md.signed_vertical_mm == pytest.approx(12.0, abs=1e-12)
    assert md.vertical_mm == pytest.approx(12.0, abs=1e-12)
    assert md.horizontal_mm == pytest.approx(5.0, abs=1e-12)
    assert math.hypot(md.vertical_mm, md.horizontal_mm) == pytest.approx(md.distance_mm, abs=1e-12)

    # Downward vector gives negative signed_vertical_mm and positive vertical_mm
    down = measure_3d_distance([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], reference_up_lps=[0.0, 0.0, 1.0])
    assert down.signed_vertical_mm == pytest.approx(-10.0, abs=1e-12)
    assert down.vertical_mm == pytest.approx(10.0, abs=1e-12)
    assert down.horizontal_mm == pytest.approx(0.0, abs=1e-12)

    # Pure horizontal vector
    horiz = measure_3d_distance([0.0, 0.0, 5.0], [3.0, 4.0, 5.0], reference_up_lps=[0.0, 0.0, 1.0])
    assert horiz.signed_vertical_mm == 0.0
    assert horiz.vertical_mm == 0.0
    assert horiz.horizontal_mm == pytest.approx(5.0, abs=1e-12)

    # Frozen immutability
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.distance_mm = 99.0  # type: ignore[misc]


def test_linear_ruler_negative_zero_and_large_offset() -> None:
    m = measure_3d_distance([-0.0, 0.0, 0.0], [0.0, -0.0, 10.0], reference_up_lps=[0.0, 0.0, 1.0])
    assert all(math.copysign(1.0, c) > 0.0 for c in m.p1_lps)
    assert all(math.copysign(1.0, c) > 0.0 for c in m.p2_lps)

    offset = 1.0e6
    ml = measure_3d_distance([offset, -offset, offset], [offset + 3.0, -offset + 4.0, offset + 12.0])
    assert ml.distance_mm == pytest.approx(13.0, abs=1e-9)


@pytest.mark.parametrize(
    "p1,p2",
    [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([1.0, 2.0, 3.0], [1.0 + 1e-8, 2.0, 3.0]),
        ([float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, float("inf"), 0.0], [1.0, 0.0, 0.0]),
        ([0.0, float("-inf"), 0.0], [1.0, 0.0, 0.0]),
        ([True, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([np.bool_(False), 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([1.0 + 0.0j, 0.0, 0.0], [1.0, 0.0, 0.0]),
        (["0", 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([[0.0, 0.0, 0.0]], [1.0, 0.0, 0.0]),
        ([0.0, 0.0], [1.0, 0.0, 0.0]),
        ([1.0e13, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([_EvilFloat(0.0), 0.0, 0.0], [1.0, 0.0, 0.0]),
    ],
)
def test_linear_ruler_rejects_invalid_inputs(p1: Any, p2: Any) -> None:
    with pytest.raises(ClinicalMeasurementError):
        measure_3d_distance(p1, p2)


def test_linear_ruler_rejects_bad_reference_and_tampering() -> None:
    with pytest.raises(ClinicalMeasurementError):
        measure_3d_distance([0, 0, 0], [1, 0, 0], reference_up_lps=[0, 0, 0])
    with pytest.raises(ClinicalMeasurementError):
        measure_3d_distance([0, 0, 0], [1, 0, 0], reference_up_lps=[0, 0, float("nan")])

    # Tampered distance_mm
    with pytest.raises(ClinicalMeasurementError):
        LinearRulerMeasurement(p1_lps=(0.0, 0.0, 0.0), p2_lps=(3.0, 4.0, 0.0), distance_mm=9.0)
    # Partial decomposition
    with pytest.raises(ClinicalMeasurementError):
        LinearRulerMeasurement(
            p1_lps=(0.0, 0.0, 0.0),
            p2_lps=(3.0, 4.0, 0.0),
            distance_mm=5.0,
            reference_up_lps=(0.0, 0.0, 1.0),
            vertical_mm=0.0,
        )
    # Non-unit reference_up_lps in direct dataclass construction
    with pytest.raises(ClinicalMeasurementError):
        LinearRulerMeasurement(
            p1_lps=(0.0, 0.0, 0.0),
            p2_lps=(3.0, 4.0, 0.0),
            distance_mm=5.0,
            reference_up_lps=(0.0, 0.0, 2.0),
            vertical_mm=0.0,
            horizontal_mm=5.0,
            signed_vertical_mm=0.0,
        )
    # Tampered vertical_mm
    with pytest.raises(ClinicalMeasurementError):
        LinearRulerMeasurement(
            p1_lps=(0.0, 0.0, 0.0),
            p2_lps=(3.0, 4.0, 12.0),
            distance_mm=13.0,
            reference_up_lps=(0.0, 0.0, 1.0),
            vertical_mm=11.0,
            horizontal_mm=5.0,
            signed_vertical_mm=12.0,
        )


# ---------------------------------------------------------------------------
# 3. AngleProtractorMeasurement
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("deg", [0.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0])
def test_angle_protractor_exact_angles(deg: float) -> None:
    rad = math.radians(deg)
    vx = [10.0, -5.0, 3.0]
    pa = [vx[0] + 7.0, vx[1], vx[2]]
    pc = [vx[0] + 12.0 * math.cos(rad), vx[1] + 12.0 * math.sin(rad), vx[2]]
    m = measure_3point_angle(pa, vx, pc, label="Angle Check")
    assert isinstance(m, AngleProtractorMeasurement)
    assert m.angle_deg == pytest.approx(deg, abs=1e-12)
    assert m.leg_a_mm == pytest.approx(7.0, abs=1e-12)
    assert m.leg_c_mm == pytest.approx(12.0, abs=1e-12)


def test_angle_protractor_atan2_stability_near_zero_and_180() -> None:
    eps = 1.0e-7  # rad; naive acos(cos(eps)) loses half or all digits
    vx = [0.0, 0.0, 0.0]
    pa = [10.0, 0.0, 0.0]
    pc_small = [10.0 * math.cos(eps), 10.0 * math.sin(eps), 0.0]
    pc_obtuse = [-10.0 * math.cos(eps), 10.0 * math.sin(eps), 0.0]

    m_small = measure_3point_angle(pa, vx, pc_small)
    expected_small = math.degrees(eps)
    assert m_small.angle_deg == pytest.approx(expected_small, rel=1e-6, abs=0.0)
    assert m_small.angle_deg > 0.0

    # Demonstrate acos precision collapse relative to atan2
    u = np.array(pa) / np.linalg.norm(pa)
    v = np.array(pc_small) / np.linalg.norm(pc_small)
    acos_err = abs(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v)))))) - expected_small)
    atan2_err = abs(m_small.angle_deg - expected_small)
    assert atan2_err < 1e-12
    assert acos_err > 100.0 * max(atan2_err, 1e-15)

    m_obtuse = measure_3point_angle(pa, vx, pc_obtuse)
    expected_obtuse = 180.0 - math.degrees(eps)
    assert m_obtuse.angle_deg == pytest.approx(expected_obtuse, abs=1e-11)
    assert m_obtuse.angle_deg < 180.0

    # Near 90 deg and unequal legs (1e-5 mm vs 1e6 mm) at 0, 90, 180 deg
    pc_90 = [-10.0 * math.sin(eps), 10.0 * math.cos(eps), 0.0]
    m_90 = measure_3point_angle(pa, vx, pc_90)
    assert m_90.angle_deg == pytest.approx(90.0 + math.degrees(eps), abs=1e-11)
    for deg in (0.0, 90.0, 180.0):
        rad = math.radians(deg)
        mu = measure_3point_angle(
            [1.0e-5, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0e6 * math.cos(rad), 1.0e6 * math.sin(rad), 0.0]
        )
        assert mu.angle_deg == pytest.approx(deg, abs=1e-12)


def test_angle_protractor_degenerate_and_tampered_rejected() -> None:
    # Identical p_a == p_c != vertex is valid 0 deg
    zero = measure_3point_angle([5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0])
    assert zero.angle_deg == 0.0

    for pa, vx, pc in [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([1.0 + 1e-8, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]),
        ([float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, float("inf"), 0.0], [0.0, 1.0, 0.0]),
        ([True, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ]:
        with pytest.raises(ClinicalMeasurementError):
            measure_3point_angle(pa, vx, pc)

    # Tampered angle_deg
    with pytest.raises(ClinicalMeasurementError):
        AngleProtractorMeasurement(
            p_a_lps=(1.0, 0.0, 0.0),
            vertex_lps=(0.0, 0.0, 0.0),
            p_c_lps=(0.0, 1.0, 0.0),
            angle_deg=45.0,
            leg_a_mm=1.0,
            leg_c_mm=1.0,
        )
    # Tampered leg_a_mm
    with pytest.raises(ClinicalMeasurementError):
        AngleProtractorMeasurement(
            p_a_lps=(2.0, 0.0, 0.0),
            vertex_lps=(0.0, 0.0, 0.0),
            p_c_lps=(0.0, 1.0, 0.0),
            angle_deg=90.0,
            leg_a_mm=1.0,
            leg_c_mm=1.0,
        )


# ---------------------------------------------------------------------------
# 4. HazardDistanceProbe
# ---------------------------------------------------------------------------
def test_hazard_distance_projection_cases_and_bands() -> None:
    curve = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]]

    # Interior projection on seg 0
    p_int = measure_point_to_hazard_curve([4.0, 3.5, 0.0], curve, hazard_radius_mm=1.5, safety_margin_mm=2.0)
    assert isinstance(p_int, HazardDistanceProbe)
    assert p_int.closest_segment_index == 0
    assert p_int.closest_segment_t == pytest.approx(0.4, abs=1e-12)
    assert p_int.closest_lps == pytest.approx((4.0, 0.0, 0.0), abs=1e-12)
    assert p_int.center_distance_mm == pytest.approx(3.5, abs=1e-12)
    assert p_int.surface_clearance_mm == pytest.approx(2.0, abs=1e-12)
    assert p_int.safety_band == "SAFE"
    assert p_int.penetrates_hazard is False

    # Endpoint clamping before start
    p_start = measure_point_to_hazard_curve([-3.0, 4.0, 0.0], curve)
    assert p_start.closest_segment_index == 0
    assert p_start.closest_segment_t == 0.0
    assert p_start.closest_lps == (0.0, 0.0, 0.0)
    assert p_start.center_distance_mm == pytest.approx(5.0, abs=1e-12)
    assert p_start.safety_band == "SAFE"

    # Endpoint clamping past end
    p_end = measure_point_to_hazard_curve([10.0, 12.5, 0.0], curve)
    assert p_end.closest_segment_index == 1
    assert p_end.closest_segment_t == 1.0
    assert p_end.closest_lps == (10.0, 10.0, 0.0)
    assert p_end.center_distance_mm == pytest.approx(2.5, abs=1e-12)

    # Corner vertex tie-break picks smaller segment index
    p_corner = measure_point_to_hazard_curve([11.0, -1.0, 0.0], curve)
    assert p_corner.closest_segment_index == 0
    assert p_corner.closest_lps == (10.0, 0.0, 0.0)
    assert p_corner.center_distance_mm == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert p_corner.safety_band == "CAUTION"

    # BSR-observed canal example radius (canal_bsr_observed.json: 1.25 mm)
    bsr_preset = json.loads((REPO_ROOT / "config" / "presets" / "canal_bsr_observed.json").read_text(encoding="utf-8"))
    bsr_r = float(bsr_preset["radius_mm"])
    p_bsr = measure_point_to_hazard_curve([5.0, 3.25, 0.0], curve, hazard_radius_mm=bsr_r, safety_margin_mm=2.0)
    assert bsr_r == pytest.approx(1.25, abs=1e-12)
    assert p_bsr.surface_clearance_mm == pytest.approx(2.0, abs=1e-12)
    assert p_bsr.safety_band == "SAFE"
    assert p_bsr.penetrates_hazard is False

    # Socket preset alignment (socket_engagement_qc_ivn.json: min_buccal_plate_mm == 1.5)
    sock_preset = json.loads(
        (REPO_ROOT / "config" / "presets" / "socket_engagement_qc_ivn.json").read_text(encoding="utf-8")
    )
    assert float(sock_preset["parameters"]["min_buccal_plate_mm"]) == DEFAULT_MIN_BONE_PLATE_MM

    # Duplicate interior vertex handled cleanly
    dup_curve = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    p_dup = measure_point_to_hazard_curve([5.0, 1.5, 0.0], dup_curve)
    assert p_dup.closest_lps == pytest.approx((5.0, 0.0, 0.0), abs=1e-12)
    assert p_dup.center_distance_mm == pytest.approx(1.5, abs=1e-12)
    assert p_dup.safety_band == "CAUTION"


@pytest.mark.parametrize(
    "y,radius,expected_band,expected_pen",
    [
        (4.0, 1.5, "SAFE", False),          # 2.5
        (3.5, 1.5, "SAFE", False),          # 2.0 exact
        (3.499, 1.5, "CAUTION", False),     # 1.999
        (2.5, 1.5, "CAUTION", False),       # 1.0 exact
        (2.499, 1.5, "DANGER_BREACH", False),  # 0.999
        (1.5, 1.5, "DANGER_BREACH", False), # 0.0 exact
        (1.0, 1.5, "DANGER_BREACH", True),  # -0.5
        (0.0, 0.0, "DANGER_BREACH", False), # directly on zero-radius curve
        (0.0, 1.0, "DANGER_BREACH", True),  # directly on nonzero-radius curve
    ],
)
def test_hazard_distance_band_thresholds(
    y: float, radius: float, expected_band: str, expected_pen: bool
) -> None:
    m = measure_point_to_hazard_curve([5.0, y, 0.0], [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], hazard_radius_mm=radius)
    assert m.surface_clearance_mm == pytest.approx(y - radius, abs=1e-12)
    assert m.safety_band == expected_band
    assert m.penetrates_hazard is expected_pen


def test_hazard_distance_custom_margins_and_fail_closed() -> None:
    curve = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    # Default caution margin = 0.5 * safety_margin_mm = 1.5
    m = measure_point_to_hazard_curve([5.0, 1.4, 0.0], curve, safety_margin_mm=3.0)
    assert m.caution_margin_mm == pytest.approx(1.5, abs=1e-12)
    assert m.safety_band == "DANGER_BREACH"

    # Explicit caution_margin_mm
    m2 = measure_point_to_hazard_curve([5.0, 1.4, 0.0], curve, safety_margin_mm=3.0, caution_margin_mm=1.0)
    assert m2.safety_band == "CAUTION"

    for bad_curve in ([], [[0.0, 0.0, 0.0]], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], [[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]]):
        with pytest.raises(ClinicalMeasurementError):
            measure_point_to_hazard_curve([0.0, 2.0, 0.0], bad_curve)

    with pytest.raises(ClinicalMeasurementError):
        measure_point_to_hazard_curve([0.0, 2.0, 0.0], curve, hazard_radius_mm=-0.1)
    with pytest.raises(ClinicalMeasurementError):
        measure_point_to_hazard_curve([0.0, 2.0, 0.0], curve, safety_margin_mm=0.0)
    with pytest.raises(ClinicalMeasurementError):
        measure_point_to_hazard_curve([0.0, 2.0, 0.0], curve, safety_margin_mm=2.0, caution_margin_mm=2.5)
    with pytest.raises(ClinicalMeasurementError):
        measure_point_to_hazard_curve([0.0, 2.0, 0.0], curve, safety_margin_mm=2.0, caution_margin_mm=-0.1)

    # Tampered safety_band
    valid = measure_point_to_hazard_curve([5.0, 0.5, 0.0], curve)
    with pytest.raises(ClinicalMeasurementError):
        dataclasses.replace(valid, safety_band="SAFE")
    # Tampered non-minimum closest point (on segment, but wrong distance)
    with pytest.raises(ClinicalMeasurementError):
        HazardDistanceProbe(
            point_lps=(5.0, 2.0, 0.0),
            polyline_lps=((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
            closest_lps=(0.0, 0.0, 0.0),
            closest_segment_index=0,
            closest_segment_t=0.0,
            center_distance_mm=math.hypot(5.0, 2.0),
            hazard_radius_mm=0.0,
            surface_clearance_mm=math.hypot(5.0, 2.0),
            safety_margin_mm=2.0,
            caution_margin_mm=1.0,
            safety_band="SAFE",
            penetrates_hazard=False,
        )
    # Tampered segment parameter on zero-length segment
    with pytest.raises(ClinicalMeasurementError):
        HazardDistanceProbe(
            point_lps=(-1.0, 0.0, 0.0),
            polyline_lps=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
            closest_lps=(0.0, 0.0, 0.0),
            closest_segment_index=0,
            closest_segment_t=0.9,
            center_distance_mm=1.0,
            hazard_radius_mm=0.0,
            surface_clearance_mm=1.0,
            safety_margin_mm=2.0,
            caution_margin_mm=1.0,
            safety_band="CAUTION",
            penetrates_hazard=False,
        )
    # Tampered clearance flipping SAFE/CAUTION boundary by 5e-10 mm
    with pytest.raises(ClinicalMeasurementError):
        HazardDistanceProbe(
            point_lps=(5.0, 3.4999999995, 0.0),
            polyline_lps=((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
            closest_lps=(5.0, 0.0, 0.0),
            closest_segment_index=0,
            closest_segment_t=0.5,
            center_distance_mm=3.4999999995,
            hazard_radius_mm=1.5,
            surface_clearance_mm=2.0,
            safety_margin_mm=2.0,
            caution_margin_mm=1.0,
            safety_band="SAFE",
            penetrates_hazard=False,
        )
    # Tampered clearance flipping penetrates_hazard across 0.0 by 5e-10 mm
    with pytest.raises(ClinicalMeasurementError):
        HazardDistanceProbe(
            point_lps=(5.0, 1.4999999995, 0.0),
            polyline_lps=((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)),
            closest_lps=(5.0, 0.0, 0.0),
            closest_segment_index=0,
            closest_segment_t=0.5,
            center_distance_mm=1.4999999995,
            hazard_radius_mm=1.5,
            surface_clearance_mm=0.0,
            safety_margin_mm=2.0,
            caution_margin_mm=1.0,
            safety_band="DANGER_BREACH",
            penetrates_hazard=False,
        )
    # Tampered closest_lps shifted along a long segment (1e9 mm)
    with pytest.raises(ClinicalMeasurementError):
        HazardDistanceProbe(
            point_lps=(5.0e8, 100.0, 0.0),
            polyline_lps=((0.0, 0.0, 0.0), (1.0e9, 0.0, 0.0)),
            closest_lps=(5.0e8 + 0.01, 0.0, 0.0),
            closest_segment_index=0,
            closest_segment_t=0.5,
            center_distance_mm=math.hypot(0.01, 100.0),
            hazard_radius_mm=0.0,
            surface_clearance_mm=math.hypot(0.01, 100.0),
            safety_margin_mm=2.0,
            caution_margin_mm=1.0,
            safety_band="SAFE",
            penetrates_hazard=False,
        )


def test_hazard_distance_subnormal_no_warning_and_bruteforce_parity() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sub = measure_point_to_hazard_curve(
            [1.0e12, 0.0, 0.0], [[0.0, 0.0, 0.0], [1.0e-320, 0.0, 0.0], [10.0, 0.0, 0.0]]
        )
    assert caught == []
    assert sub.closest_segment_index == 1
    assert sub.closest_segment_t == 1.0
    assert sub.center_distance_mm == pytest.approx(1.0e12 - 10.0, rel=1e-12)

    rng = np.random.default_rng(12345)
    for _ in range(100):
        n = int(rng.integers(2, 15))
        poly = rng.uniform(-500.0, 500.0, size=(n, 3))
        pt = rng.uniform(-700.0, 700.0, size=3)
        probe = measure_point_to_hazard_curve(pt, poly)
        best_d = math.inf
        best_cp = poly[0]
        for i in range(n - 1):
            a, b = poly[i], poly[i + 1]
            ab = b - a
            denom = float(np.dot(ab, ab))
            ti = 0.0 if denom == 0.0 else max(0.0, min(1.0, float(np.dot(pt - a, ab) / denom)))
            cp = a + ti * ab
            di = float(np.linalg.norm(pt - cp))
            if di < best_d:
                best_d, best_cp = di, cp
        assert probe.center_distance_mm == pytest.approx(best_d, abs=1e-11)
        assert np.allclose(probe.closest_lps, best_cp, atol=1e-10)


# ---------------------------------------------------------------------------
# 5. RidgeCrossSectionCaliper
# ---------------------------------------------------------------------------
def test_ridge_caliper_mandible_maxilla_and_oblique_projection() -> None:
    # Mandible: crest superior to IAN roof
    mand = measure_ridge_caliper(
        crest_lps=[0.0, 0.0, 10.0],
        buccal_lps=[4.0, 0.0, 10.0],
        lingual_lps=[-4.0, 0.0, 10.0],
        floor_lps=[0.0, 0.0, -2.0],
        occlusal_up_lps=[0.0, 0.0, 1.0],
        label="Ridge 36",
    )
    assert isinstance(mand, RidgeCrossSectionCaliper)
    assert mand.ridge_width_mm == pytest.approx(8.0, abs=1e-12)
    assert mand.vertical_height_mm == pytest.approx(12.0, abs=1e-12)
    assert mand.recommended_max_diameter_mm == pytest.approx(5.0, abs=1e-12)
    assert mand.recommended_max_length_mm == pytest.approx(10.0, abs=1e-12)
    assert mand.has_positive_envelope is True
    assert mand.estimated_only is True
    assert mand.clinician_approval_required is True
    assert mand.min_bone_plate_mm == DEFAULT_MIN_BONE_PLATE_MM
    assert mand.apical_safety_margin_mm == DEFAULT_APICAL_SAFETY_MARGIN_MM

    # Maxilla: crest inferior to sinus floor, occlusal_up points coronally (-Z)
    maxilla = measure_ridge_caliper(
        crest_lps=[1.0, 0.0, 0.0],  # asymmetric crest
        buccal_lps=[4.0, 0.0, 0.0],
        lingual_lps=[-3.0, 0.0, 0.0],
        floor_lps=[0.0, 0.0, 9.0],
        occlusal_up_lps=[0.0, 0.0, -3.0],  # non-unit vector normalized
        label="Ridge 16",
    )
    assert maxilla.occlusal_up_lps == (0.0, 0.0, -1.0)
    assert maxilla.ridge_width_mm == pytest.approx(7.0, abs=1e-12)
    assert maxilla.vertical_height_mm == pytest.approx(9.0, abs=1e-12)
    assert maxilla.recommended_max_diameter_mm == pytest.approx(4.0, abs=1e-12)
    assert maxilla.recommended_max_length_mm == pytest.approx(7.0, abs=1e-12)

    # Oblique buccal/lingual & floor: conservative orthogonal projection
    oblique = measure_ridge_caliper(
        crest_lps=[0.0, 0.0, 10.0],
        buccal_lps=[4.0, 0.0, 9.0],
        lingual_lps=[-4.0, 0.0, 11.0],
        floor_lps=[3.0, 0.0, -2.0],
        occlusal_up_lps=[0.0, 0.0, 1.0],
    )
    assert oblique.ridge_width_mm == pytest.approx(8.0, abs=1e-12)
    assert oblique.raw_buccolingual_3d_mm == pytest.approx(math.hypot(8.0, 2.0), abs=1e-12)
    assert oblique.ridge_width_mm < oblique.raw_buccolingual_3d_mm
    assert oblique.vertical_height_mm == pytest.approx(12.0, abs=1e-12)
    assert oblique.raw_crest_floor_3d_mm == pytest.approx(math.hypot(3.0, 12.0), abs=1e-12)
    assert oblique.vertical_height_mm < oblique.raw_crest_floor_3d_mm


def test_ridge_caliper_narrow_short_and_fail_closed() -> None:
    # Exact 3.0 mm width -> None (never 0.0 or negative!)
    narrow_eq = measure_ridge_caliper([0, 0, 10], [1.5, 0, 10], [-1.5, 0, 10], [0, 0, 0], [0, 0, 1])
    assert narrow_eq.recommended_max_diameter_mm is None
    assert narrow_eq.recommended_max_length_mm == pytest.approx(8.0, abs=1e-12)
    assert narrow_eq.has_positive_envelope is False

    # Short 1.5 mm height -> None
    short = measure_ridge_caliper([0, 0, 1.5], [4.0, 0, 1.5], [-4.0, 0, 1.5], [0, 0, 0], [0, 0, 1])
    assert short.recommended_max_diameter_mm == pytest.approx(5.0, abs=1e-12)
    assert short.recommended_max_length_mm is None
    assert short.has_positive_envelope is False

    # Inverted crest/floor rejected
    with pytest.raises(ClinicalMeasurementError):
        measure_ridge_caliper([0, 0, 0], [4, 0, 0], [-4, 0, 0], [0, 0, 10], [0, 0, 1])
    # Buccal/lingual stacked vertically (zero horizontal width) rejected
    with pytest.raises(ClinicalMeasurementError):
        measure_ridge_caliper([0, 0, 10], [0, 0, 9], [0, 0, 11], [0, 0, 0], [0, 0, 1])
    # Non-positive margins rejected
    with pytest.raises(ClinicalMeasurementError):
        measure_ridge_caliper([0, 0, 10], [4, 0, 10], [-4, 0, 10], [0, 0, 0], [0, 0, 1], min_bone_plate_mm=0.0)
    with pytest.raises(ClinicalMeasurementError):
        measure_ridge_caliper([0, 0, 10], [4, 0, 10], [-4, 0, 10], [0, 0, 0], [0, 0, 1], apical_safety_margin_mm=-1.0)

    valid = measure_ridge_caliper([0, 0, 10], [4, 0, 10], [-4, 0, 10], [0, 0, 0], [0, 0, 1])
    with pytest.raises(ClinicalMeasurementError):
        dataclasses.replace(valid, estimated_only=False)
    with pytest.raises(ClinicalMeasurementError):
        dataclasses.replace(valid, clinician_approval_required=False)
    with pytest.raises(ClinicalMeasurementError):
        dataclasses.replace(valid, recommended_max_diameter_mm=6.0)


# ---------------------------------------------------------------------------
# 6. SE(3) invariance across random rotations & large translations
# ---------------------------------------------------------------------------
def test_se3_invariance_all_primitives_and_boundary_preservation() -> None:
    rng = np.random.default_rng(20261219)
    store = MeasurementAnnotationSet()
    m1 = store.add(
        measure_3d_distance([1.0, -2.0, 3.0], [4.0, 2.0, 15.0], label="Ruler 1", reference_up_lps=[0.0, 0.0, 1.0])
    )
    m2 = store.add(measure_3point_angle([5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 3.0, 4.0], label="Angle 1"))
    # Exact boundary clearance == 2.0 mm ("SAFE")
    m3 = store.add(
        measure_point_to_hazard_curve(
            [5.0, 3.5, 0.0],
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            hazard_radius_mm=1.5,
            safety_margin_mm=2.0,
            label="IAN Boundary",
        )
    )
    # Symmetric V-shape equidistant tie-break
    m4 = store.add(
        measure_point_to_hazard_curve(
            [0.0, 2.0, 0.0],
            [[-5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            hazard_radius_mm=1.0,
            safety_margin_mm=2.0,
            label="IAN Tie",
        )
    )
    # Exact narrow ridge == 3.0 mm (recommended_max_diameter_mm is None)
    m5 = store.add(
        measure_ridge_caliper([0.0, 0.0, 10.0], [1.5, 0.0, 10.0], [-1.5, 0.0, 10.0], [0.0, 0.0, -2.0], [0.0, 0.0, 1.0])
    )
    m6 = store.add(
        measure_ridge_caliper([0.0, 0.0, 10.0], [4.0, 0.0, 9.0], [-4.0, 0.0, 11.0], [2.0, 0.0, -2.0], [0.0, 0.0, 1.0])
    )

    for idx in range(20):
        scale = 10_000.0 if idx % 2 == 0 else 1000.0
        mat = _make_rigid_matrix(rng, translation_scale=scale)
        inv = frames.inverse_rigid(mat)

        t_store = MeasurementAnnotationSet.from_dict(store.to_dict())
        t_store.transform_se3(mat)
        tm1, tm2, tm3, tm4, tm5, tm6 = t_store.items

        assert isinstance(tm1, LinearRulerMeasurement) and isinstance(m1, LinearRulerMeasurement)
        assert tm1.distance_mm == m1.distance_mm
        assert tm1.vertical_mm == m1.vertical_mm
        assert tm1.horizontal_mm == m1.horizontal_mm
        assert tm1.signed_vertical_mm == m1.signed_vertical_mm

        assert isinstance(tm2, AngleProtractorMeasurement) and isinstance(m2, AngleProtractorMeasurement)
        assert tm2.angle_deg == m2.angle_deg
        assert tm2.leg_a_mm == m2.leg_a_mm
        assert tm2.leg_c_mm == m2.leg_c_mm

        assert isinstance(tm3, HazardDistanceProbe) and isinstance(m3, HazardDistanceProbe)
        assert tm3.center_distance_mm == m3.center_distance_mm
        assert tm3.surface_clearance_mm == m3.surface_clearance_mm
        assert tm3.safety_band == "SAFE"

        assert isinstance(tm4, HazardDistanceProbe) and isinstance(m4, HazardDistanceProbe)
        assert tm4.center_distance_mm == m4.center_distance_mm
        assert tm4.safety_band == "CAUTION"

        assert isinstance(tm5, RidgeCrossSectionCaliper) and isinstance(m5, RidgeCrossSectionCaliper)
        assert tm5.ridge_width_mm == m5.ridge_width_mm
        assert tm5.recommended_max_diameter_mm is None
        assert tm5.has_positive_envelope is False

        assert isinstance(tm6, RidgeCrossSectionCaliper) and isinstance(m6, RidgeCrossSectionCaliper)
        assert tm6.ridge_width_mm == m6.ridge_width_mm
        assert tm6.vertical_height_mm == m6.vertical_height_mm
        assert tm6.recommended_max_diameter_mm == m6.recommended_max_diameter_mm
        assert tm6.recommended_max_length_mm == m6.recommended_max_length_mm

        # Undo restores exact pre-transform state
        before_undo = t_store.to_dict()
        assert t_store.undo() is True
        assert t_store.to_dict() == store.to_dict()
        assert t_store.redo() is True
        assert t_store.to_dict() == before_undo

        # Inverse transform recovers coordinates
        t_store.transform_se3(inv)
        rm1 = t_store.items[0]
        assert isinstance(rm1, LinearRulerMeasurement)
        assert np.allclose(rm1.p1_lps, m1.p1_lps, atol=1e-9)
        assert np.allclose(rm1.p2_lps, m1.p2_lps, atol=1e-9)


def test_transform_se3_rejects_non_rigid_matrices() -> None:
    empty = MeasurementAnnotationSet()
    reflection = np.diag([-1.0, 1.0, 1.0, 1.0])
    scale = np.diag([2.0, 2.0, 2.0, 1.0])
    shear = np.eye(4)
    shear[0, 1] = 0.2
    bad_bottom = np.eye(4)
    bad_bottom[3, 3] = 2.0
    nan_mat = np.eye(4)
    nan_mat[0, 3] = float("nan")
    bool_mat = np.eye(4, dtype=bool)

    for bad in (reflection, scale, shear, bad_bottom, nan_mat, bool_mat, np.eye(3)):
        with pytest.raises(ClinicalMeasurementError):
            empty.transform_se3(bad)


# ---------------------------------------------------------------------------
# 7. MeasurementAnnotationSet CRUD, bounded undo/redo & exception safety
# ---------------------------------------------------------------------------
def test_annotation_set_crud_and_bounded_undo_redo() -> None:
    s = MeasurementAnnotationSet(max_history=3)
    assert len(s) == 0
    assert s.undo() is False
    assert s.redo() is False
    assert s.clear() == 0
    assert s.undo_depth == 0

    m1 = s.add(measure_3d_distance([0, 0, 0], [1, 0, 0], label="M1"))
    m2 = s.add(measure_3d_distance([0, 0, 0], [2, 0, 0], label="M2"))
    m3 = s.add(measure_3d_distance([0, 0, 0], [3, 0, 0], label="M3"))
    m4 = s.add(measure_3d_distance([0, 0, 0], [4, 0, 0], label="M4"))
    m5 = s.add(measure_3d_distance([0, 0, 0], [5, 0, 0], label="M5"))

    assert [x.measurement_id for x in s] == [f"meas-{i:04d}" for i in range(1, 6)]
    assert m1.measurement_id in s
    assert s.get(str(m3.measurement_id)) == m3
    assert s.undo_depth == 3  # bounded!

    # Rename with clean Vietnamese label
    renamed = s.rename(str(m5.measurement_id), "Đo chiều cao xương")
    assert renamed.label == "Đo chiều cao xương"
    assert s.rename(str(m5.measurement_id), "Đo chiều cao xương") == renamed  # no-op does not push undo
    assert s.undo_depth == 3

    # Undo 3 times max (bounded history evicted earliest states)
    assert s.undo() is True  # back before rename
    assert s.get(str(m5.measurement_id)).label == "M5"
    assert s.undo() is True  # back before m5
    assert s.undo() is True  # back before m4
    assert len(s) == 3
    assert s.undo() is False
    assert s.redo_depth == 3

    # Redo 1, then add clears redo stack
    assert s.redo() is True
    assert len(s) == 4
    explicit = s.add(measure_3d_distance([0, 0, 0], [6, 0, 0], label="Explicit", measurement_id="meas-0020"))
    assert explicit.measurement_id == "meas-0020"
    assert s.redo_depth == 0
    assert s.redo() is False
    auto_after = s.add(measure_3d_distance([0, 0, 0], [7, 0, 0], label="After"))
    assert auto_after.measurement_id == "meas-0021"

    # Remove & clear are undoable
    removed = s.remove(str(m2.measurement_id))
    assert removed == m2
    assert m2.measurement_id not in s
    assert s.undo() is True
    assert m2.measurement_id in s

    count = s.clear()
    assert len(s) == 0
    assert count == 6
    assert s.undo() is True
    assert len(s) == 6

    # Strong exception safety on failed mutations
    snap = s.to_dict()
    ud, rd = s.undo_depth, s.redo_depth
    with pytest.raises(ClinicalMeasurementError):
        s.add(measure_3d_distance([0, 0, 0], [1, 0, 0], measurement_id="meas-0021"))
    with pytest.raises(ClinicalMeasurementError):
        s.remove("missing-id")
    with pytest.raises(ClinicalMeasurementError):
        s.transform_se3(np.diag([-1.0, 1.0, 1.0, 1.0]))
    assert s.to_dict() == snap
    assert (s.undo_depth, s.redo_depth) == (ud, rd)


def test_annotation_set_rejects_bad_max_history_and_subclasses() -> None:
    for bad in (0, -1, True, 3.0, 1025, "4"):
        with pytest.raises(ClinicalMeasurementError):
            MeasurementAnnotationSet(max_history=bad)  # type: ignore[arg-type]

    class _SubLinear(LinearRulerMeasurement):
        pass

    s = MeasurementAnnotationSet()
    sub = _SubLinear(p1_lps=(0.0, 0.0, 0.0), p2_lps=(1.0, 0.0, 0.0), distance_mm=1.0)
    with pytest.raises(ClinicalMeasurementError):
        s.add(sub)


# ---------------------------------------------------------------------------
# 8. JSON round-trip (dibix.measurements.v1), zero-PHI & adversarial tests
# ---------------------------------------------------------------------------
def test_json_roundtrip_deterministic_all_types() -> None:
    s = MeasurementAnnotationSet(max_history=16)
    s.add(measure_3d_distance([0.0, 0.0, 0.0], [3.0, 4.0, 12.0], label="Linear A"))
    s.add(
        measure_3d_distance(
            [1.0, 1.0, 1.0], [4.0, 5.0, 13.0], label="Linear Decomp", reference_up_lps=[0.0, 0.0, 1.0]
        )
    )
    s.add(measure_3point_angle([5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 5.0, 0.0], label="Angle 36"))
    s.add(
        measure_point_to_hazard_curve(
            [5.0, 3.5, 0.0],
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 5.0, 0.0]],
            hazard_radius_mm=1.5,
            label="IAN Safe",
        )
    )
    s.add(
        measure_point_to_hazard_curve(
            [5.0, 1.0, 0.0],
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            hazard_radius_mm=1.5,
            label="IAN Breach",
        )
    )
    s.add(
        measure_ridge_caliper(
            [0.0, 0.0, 10.0], [4.0, 0.0, 10.0], [-4.0, 0.0, 10.0], [0.0, 0.0, -2.0], [0.0, 0.0, 1.0], label="Ridge 46"
        )
    )
    s.add(
        measure_ridge_caliper(
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], label="Ridge Thin"
        )
    )

    d1 = s.to_dict()
    assert d1["schema"] == SCHEMA_VERSION == "dibix.measurements.v1"
    assert d1["frame_id"] == "CBCT_LPS"
    assert d1["unit"] == "mm"
    # Mutating returned dict does not affect store
    d1["items"][0]["label"] = "MUTATED"
    assert s.items[0].label == "Linear A"

    raw1 = s.to_json()
    s2 = MeasurementAnnotationSet.from_json(raw1)
    raw2 = s2.to_json()
    assert raw1 == raw2
    assert s2.to_dict() == s.to_dict()
    assert s2.items == s.items

    # Standalone measurement_from_dict allows measurement_id=None
    standalone = measure_3d_distance([0, 0, 0], [1, 2, 2])
    assert measurement_from_dict(standalone.to_dict(), require_id=False) == standalone
    with pytest.raises(ClinicalMeasurementError):
        measurement_from_dict(standalone.to_dict(), require_id=True)


def test_schema_rejection_unknown_missing_evil_types_and_nonfinite_json() -> None:
    s = MeasurementAnnotationSet()
    s.add(measure_3d_distance([0, 0, 0], [3, 4, 0], label="Valid Ruler"))
    base = s.to_dict()

    # Unknown top-level field
    bad_extra = dict(base, extra="nope")
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(bad_extra)

    # Missing top-level field
    bad_missing = {k: v for k, v in base.items() if k != "next_seq"}
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(bad_missing)

    # Wrong schema / frame / unit
    for key, val in (("schema", "dibix.measurements.v2"), ("frame_id", "RAS"), ("unit", "cm")):
        tampered = dict(base)
        tampered[key] = val
        with pytest.raises(ClinicalMeasurementError):
            MeasurementAnnotationSet.from_dict(tampered)

    # Unknown item field
    bad_item_extra = json.loads(json.dumps(base))
    bad_item_extra["items"][0]["extra_field"] = 1
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(bad_item_extra)

    # Missing item field
    bad_item_missing = json.loads(json.dumps(base))
    del bad_item_missing["items"][0]["distance_mm"]
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(bad_item_missing)

    # Duplicate ID in items
    dup = json.loads(json.dumps(base))
    dup["items"].append(dict(dup["items"][0]))
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(dup)

    # next_seq inconsistent with meas-0001
    bad_seq = json.loads(json.dumps(base))
    bad_seq["next_seq"] = 1
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(bad_seq)

    # Missing measurement_id inside set item
    no_id = json.loads(json.dumps(base))
    no_id["items"][0]["measurement_id"] = None
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(no_id)

    # Bool masquerading as float in JSON
    bool_coord = json.loads(json.dumps(base))
    bool_coord["items"][0]["p1_lps"] = [True, 0.0, 0.0]
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(bool_coord)

    # Evil container / str subclasses
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(_EvilDict(base))
    evil_items = dict(base, items=_EvilList(base["items"]))
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(evil_items)
    evil_str_key = {_EvilStr(k) if k == "schema" else k: v for k, v in base.items()}
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(evil_str_key)

    # Non-finite JSON constants and duplicate keys
    for bad_json in (
        '{"schema":"dibix.measurements.v1","frame_id":"CBCT_LPS","unit":"mm","max_history":64,"next_seq":1,"items":[],"x":NaN}',
        '{"schema":"dibix.measurements.v1","frame_id":"CBCT_LPS","unit":"mm","max_history":64,"next_seq":1,"items":[],"x":Infinity}',
        '{"schema":"dibix.measurements.v1","schema":"dibix.measurements.v1","frame_id":"CBCT_LPS","unit":"mm","max_history":64,"next_seq":1,"items":[]}',
        "{not json",
    ):
        with pytest.raises(ClinicalMeasurementError):
            MeasurementAnnotationSet.from_json(bad_json)
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_json(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_text,secret_fragment",
    [
        ("Nguyễn Văn An", "Nguyễn"),
        ("John Smith", "Smith"),
        ("alice@example.org", "alice@example.org"),
        ("0901234567", "0901234567"),
        ("123-45-6789", "123-45-6789"),
        ("PatientName", "PatientName"),
        ("(0010,0010)", "0010"),
        ("0010|0010", "0010"),
        ("Smith^John", "Smith"),
        ("file:///tmp/case", "tmp"),
        ("123456789", "123456789"),
        ("HU 450", "450"),
        ("Misch D2", "Misch"),
        ("mật độ xương", "xương"),
        ("Clean\u200bLabel", "\u200b"),
        ("Rul\u0435r", "\u0435"),
        ("  leading", "leading"),
        ("", "NEVER"),
    ],
)
def test_zero_echo_phi_and_f06_guard(bad_text: str, secret_fragment: str) -> None:
    with pytest.raises(ClinicalMeasurementError) as exc_info:
        measure_3d_distance([0, 0, 0], [1, 0, 0], label=bad_text)
    if secret_fragment != "NEVER" and bad_text:
        assert secret_fragment not in str(exc_info.value)

    s = MeasurementAnnotationSet()
    item = s.add(measure_3d_distance([0, 0, 0], [1, 0, 0], label="Safe Label"))
    snap = s.to_dict()
    with pytest.raises(ClinicalMeasurementError) as exc_rename:
        s.rename(str(item.measurement_id), bad_text)
    if secret_fragment != "NEVER" and bad_text:
        assert secret_fragment not in str(exc_rename.value)
    assert s.to_dict() == snap

    # JSON label injection rejected with zero echo
    tampered = s.to_dict()
    tampered["items"][0]["label"] = bad_text
    with pytest.raises(ClinicalMeasurementError) as exc_json:
        MeasurementAnnotationSet.from_dict(tampered)
    if secret_fragment != "NEVER" and bad_text:
        assert secret_fragment not in str(exc_json.value)


def test_dos_caps_enforced() -> None:
    # _MAX_ITEMS cap in from_dict
    items: List[Dict[str, Any]] = [
        measure_3d_distance([0, 0, 0], [1, 0, 0], measurement_id=f"m-{i}").to_dict()
        for i in range(_MAX_ITEMS + 1)
    ]
    payload = {
        "schema": SCHEMA_VERSION,
        "frame_id": FRAME_ID,
        "unit": UNIT,
        "max_history": 64,
        "next_seq": 1,
        "items": items,
    }
    with pytest.raises(ClinicalMeasurementError):
        MeasurementAnnotationSet.from_dict(payload)

    # _MAX_TOTAL_POLYLINE_POINTS cap in add() (strong exception safety)
    big_curve = np.zeros((100_000, 3), dtype=np.float64)
    big_curve[:, 0] = np.arange(100_000, dtype=np.float64) * 0.01
    p1 = measure_point_to_hazard_curve([0.0, 2.0, 0.0], big_curve, measurement_id="p-1")
    p2 = measure_point_to_hazard_curve([0.0, 2.0, 0.0], big_curve, measurement_id="p-2")
    p3 = measure_point_to_hazard_curve([0.0, 2.0, 0.0], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], measurement_id="p-3")
    s = MeasurementAnnotationSet()
    s.add(p1)
    s.add(p2)
    assert s.undo_depth == 2
    with pytest.raises(ClinicalMeasurementError):
        s.add(p3)
    assert len(s) == 2
    assert s.undo_depth == 2

    # Fast-fail single item polyline > _MAX_POLYLINE_POINTS in from_dict
    oversized_single = {
        "schema": SCHEMA_VERSION,
        "frame_id": FRAME_ID,
        "unit": UNIT,
        "max_history": 64,
        "next_seq": 1,
        "items": [
            {
                "measurement_type": "hazard_distance",
                "measurement_id": "p-1",
                "label": "Big",
                "polyline_lps": [[0.0, 0.0, 0.0]] * (_MAX_POLYLINE_POINTS + 1),
            }
        ],
    }
    with pytest.raises(ClinicalMeasurementError, match="max polyline length"):
        MeasurementAnnotationSet.from_dict(oversized_single)


def test_max_seq_boundary_roundtrip_and_preset_parity() -> None:
    # BSR & template preset parity verification
    canal_preset = json.loads(
        (REPO_ROOT / "config" / "presets" / "canal_bsr_observed.json").read_text(encoding="utf-8")
    )
    assert canal_preset["preset_source"] == "bsr_observed"
    assert canal_preset["requires_doctor_confirmation"] is True
    assert float(canal_preset["radius_mm"]) == pytest.approx(1.25, abs=1e-12)

    sock_preset = json.loads(
        (REPO_ROOT / "config" / "presets" / "socket_engagement_qc_ivn.json").read_text(encoding="utf-8")
    )
    assert sock_preset["preset_source"] == "ivn_estimated_no_bsr_formula"
    assert float(sock_preset["parameters"]["min_buccal_plate_mm"]) == DEFAULT_MIN_BONE_PLATE_MM == 1.5

    tpl = json.loads(
        (REPO_ROOT / "config" / "presets" / "real_case_unlock_TEMPLATE.json").read_text(encoding="utf-8")
    )
    tpl_map = {entry["key"]: entry for entry in tpl["thresholds"]}
    assert float(tpl_map["safety.min_implant_nerve_distance_mm"]["proposed"]["value"]) == DEFAULT_SAFETY_MARGIN_MM == 2.0
    assert float(tpl_map["layers.safety_margin_mm"]["proposed"]["value"]) == DEFAULT_APICAL_SAFETY_MARGIN_MM == 2.0

    # _MAX_SEQ boundary never mints an un-roundtrippable next_seq
    s_edge = MeasurementAnnotationSet(_next_seq=_MAX_SEQ - 1)
    last_ok = s_edge.add(measure_3d_distance([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], label="Last Seq"))
    assert last_ok.measurement_id == f"meas-{_MAX_SEQ - 1:04d}"
    raw = s_edge.to_json()
    s_rt = MeasurementAnnotationSet.from_json(raw)
    assert s_rt.to_json() == raw

    with pytest.raises(ClinicalMeasurementError, match="exhausted"):
        s_edge.add(measure_3d_distance([0.0, 0.0, 0.0], [2.0, 0.0, 0.0]))
    assert len(s_edge) == 1
    assert s_edge.undo_depth == 1
    assert s_edge.to_dict()["next_seq"] == _MAX_SEQ

    # Per-type strict JSON rejection + EvilInt/EvilFloat/np.float64 + nested duplicate key + zero-echo key
    store = MeasurementAnnotationSet()
    store.add(measure_3point_angle([5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 5.0, 0.0], label="Angle"))
    store.add(
        measure_point_to_hazard_curve([5.0, 3.5, 0.0], [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], hazard_radius_mm=1.5)
    )
    store.add(
        measure_ridge_caliper([0.0, 0.0, 10.0], [4.0, 0.0, 10.0], [-4.0, 0.0, 10.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    )
    base = store.to_dict()
    for idx, drop_key in ((0, "angle_deg"), (1, "safety_band"), (2, "estimated_only")):
        extra = json.loads(json.dumps(base))
        extra["items"][idx]["unknown_key"] = 1
        with pytest.raises(ClinicalMeasurementError):
            MeasurementAnnotationSet.from_dict(extra)
        missing = json.loads(json.dumps(base))
        del missing["items"][idx][drop_key]
        with pytest.raises(ClinicalMeasurementError):
            MeasurementAnnotationSet.from_dict(missing)

    for field, bad in (
        ("max_history", _EvilInt(64)),
        ("max_history", True),
        ("next_seq", _EvilInt(4)),
        ("next_seq", False),
    ):
        with pytest.raises(ClinicalMeasurementError):
            MeasurementAnnotationSet.from_dict(dict(base, **{field: bad}))

    for bad_scalar in (_EvilFloat(1.5), np.float64(1.5), True):
        tampered = json.loads(json.dumps(base))
        tampered["items"][1]["hazard_radius_mm"] = bad_scalar
        with pytest.raises(ClinicalMeasurementError):
            MeasurementAnnotationSet.from_dict(tampered)

    # Zero-echo on unknown top-level PHI/F06 key
    for secret_key in ("PatientName", "HU 450"):
        bad_key_dict = dict(base)
        bad_key_dict[secret_key] = 1
        with pytest.raises(ClinicalMeasurementError) as exc_info:
            MeasurementAnnotationSet.from_dict(bad_key_dict)
        assert secret_key not in str(exc_info.value)

    # -Infinity, giant int, and nested duplicate key in JSON
    for bad_json in (
        '{"schema":"dibix.measurements.v1","frame_id":"CBCT_LPS","unit":"mm","max_history":64,"next_seq":1,"items":[],"x":-Infinity}',
        '{"schema":"dibix.measurements.v1","frame_id":"CBCT_LPS","unit":"mm","max_history":64,"next_seq":1,"items":[{"distance_mm":'
        + "9" * 400
        + ',"frame_id":"CBCT_LPS","horizontal_mm":null,"label":"A","measurement_id":"m-1","measurement_type":"linear_ruler","p1_lps":[0,0,0],"p2_lps":[1,0,0],"reference_up_lps":null,"signed_vertical_mm":null,"unit":"mm","vertical_mm":null}]}',
        '{"schema":"dibix.measurements.v1","frame_id":"CBCT_LPS","unit":"mm","max_history":64,"next_seq":1,"items":[{"distance_mm":1,"distance_mm":1,"frame_id":"CBCT_LPS","horizontal_mm":null,"label":"A","measurement_id":"m-1","measurement_type":"linear_ruler","p1_lps":[0,0,0],"p2_lps":[1,0,0],"reference_up_lps":null,"signed_vertical_mm":null,"unit":"mm","vertical_mm":null}]}',
    ):
        with pytest.raises(ClinicalMeasurementError):
            MeasurementAnnotationSet.from_json(bad_json)

    # max_history=1 bounded undo/redo
    s1 = MeasurementAnnotationSet(max_history=1)
    s1.add(measure_3d_distance([0, 0, 0], [1, 0, 0], label="One"))
    s1.add(measure_3d_distance([0, 0, 0], [2, 0, 0], label="Two"))
    assert s1.undo_depth == 1
    assert s1.undo() is True
    assert len(s1) == 1
    assert s1.undo() is False
    assert s1.redo_depth == 1
    assert s1.redo() is True
    assert len(s1) == 2
    assert s1.redo() is False
