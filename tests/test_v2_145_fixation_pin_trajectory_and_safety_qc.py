"""V2-145 (BSP-M6-08) — Surgical Guide Lateral Fixation-Pin (Anchor-Pin) Trajectory,
Root/Nerve/Implant Clearance & Bicortical Purchase QC Test Suite.

Covers:
1. Analytical 3-pin buccal stabilization through alveolar bone block clearing 4 planned
   implants & bilateral mental nerves -> PASS + exact pin-permutation invariance.
2. Short bone engagement FAIL, empty / insufficient pin count FAIL.
3. Lingual cortex over-penetration via drill_tip_overextend_mm poking through lingual
   plate -> LINGUAL_CORTEX_OVERPENETRATION FAIL (including diagnostics JSON roundtrip).
4. Steep buccal entry skive angle (65 deg tangential graze) -> ENTRY_SKIVE_ANGLE_EXCEEDED FAIL.
5. Pin hitting planned implant apex / shaft -> IMPLANT_CLEARANCE_VIOLATION FAIL.
6. Pin perforating vital nerve polyline midpoint (40 mm between vertices!) ->
   VITAL_STRUCTURE_CLEARANCE_VIOLATION FAIL (proving continuous segment clearance).
7. Crossing / crowded inter-pin collision -> INTER_PIN_COLLISION_OR_CROWDING FAIL &
   clustered narrow pin spread -> PIN_SPREAD_SPAN_INSUFFICIENT FAIL.
8. Unwelded STL-soup valid bone PASS vs unwelded inverted / open / non-manifold /
   folded self-intersecting bone -> MESH_TOPOLOGY_INVALID FAIL.
9. 16x SE(3) 1000 mm invariance (< 1e-11) + scale-aware ULP boundary (1e-9*max(1,|thr|))
   exact PASS vs 1e-4 violation FAIL across all 7 quantitative criteria.
10. 1e200 / 1e-200 / 1e-320 axis safety, numeric/container hardening (NaN/Inf/10**400/
    2**63/bool/EvilFloat/EvilList/EvilTuple), and NFC/NFD duplicate ID rejection.
11. Forged PASS, forged implant/vital/pair clearances, EvilStr values & __dict__ keys
    (all dataclasses & ReviewGraph.__dict__), ReviewGraph subclass, class @property
    shadowing, and full .validate() + ivn.phi_f06_guard monkeypatch rejection.
12. Zero-echo PHI / DICOM / F06 / homoglyph / path / digit-run rejection + clean ASCII &
    Vietnamese allowlist including "Hàm dưới: răng 46".
13. ReviewGraph immutability, zero duplicated regexes, closed 9-code enum, allow_nan=False
    JSON, and live real_lower & real_upper smoke via get_real_bundle().
"""
from __future__ import annotations

from copy import deepcopy
import itertools
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, List, Optional, Tuple

import numpy as np
import pytest
from scipy.spatial import ConvexHull

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn.fixation_pin_qc as pin_mod
import ivn.phi_f06_guard as guard_mod
from ivn.fixation_pin_qc import (
    FIXATION_PIN_FAILURE_REASONS,
    FixationPinError,
    FixationPinMeasurement,
    FixationPinPairMeasurement,
    FixationPinQC,
    FixationPinSpec,
    FixationPinThresholds,
    PlannedImplantObstacleSpec,
    VITAL_STRUCTURE_KINDS,
    VitalPolylineObstacleSpec,
    evaluate_fixation_pin_qc,
)
from ivn.review import Artifact, ReviewError, ReviewGraph

try:
    from ImplantVNLib.logic.fixation_pin_step import (
        FixationPinStepError,
        fixation_pin_diagnostics,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "fixation_pin_step.py"
    _step_spec = _ilu.spec_from_file_location("fixation_pin_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = _ilu.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(_step_mod)
    FixationPinStepError = _step_mod.FixationPinStepError
    fixation_pin_diagnostics = _step_mod.fixation_pin_diagnostics


# =============================================================================
# Helpers & Adversarial Subclasses
# =============================================================================


class EvilFloat(float):
    pass


class EvilInt(int):
    pass


class EvilStr(str):
    pass


class EvilList(list):
    pass


class EvilTuple(tuple):
    pass


class FakeReviewGraph(ReviewGraph):
    pass


def _make_closed_box(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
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


def _unweld_mesh(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    tri = v[f]
    v_soup = tri.reshape(-1, 3).copy()
    f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)
    return v_soup, f_soup


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] *= -1.0
    t_dir = rng.standard_normal(3)
    t_dir /= np.linalg.norm(t_dir)
    return rot, t_dir * float(t_norm)


def _se3_pts(rot: np.ndarray, trans: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return (rot @ pts.T).T + trans


def _se3_pt(rot: np.ndarray, trans: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _se3_vec(rot: np.ndarray, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _base_thresholds(**overrides: Any) -> FixationPinThresholds:
    kw: dict[str, Any] = {
        "min_pin_count": 3,
        "min_bone_engagement_mm": 6.0,
        "max_lingual_protrusion_mm": 1.0,
        "max_entry_skive_angle_deg": 45.0,
        "min_implant_clearance_mm": 2.0,
        "min_vital_structure_clearance_mm": 2.0,
        "min_inter_pin_clearance_mm": 4.0,
        "min_pin_spread_span_mm": 20.0,
    }
    kw.update(overrides)
    return FixationPinThresholds(**kw)


def _allon4_scene() -> Tuple[
    List[FixationPinSpec],
    np.ndarray,
    np.ndarray,
    List[PlannedImplantObstacleSpec],
    List[VitalPolylineObstacleSpec],
    FixationPinThresholds,
]:
    """Analytical 3-pin buccal stabilization through alveolar bone block clearing 4 implants & bilateral nerves."""
    # Alveolar ridge block: x in [-32, 32], y in [0, 10] (buccal face y=0, lingual face y=10), z in [-14, 2]
    bone_v, bone_f = _make_closed_box(-32.0, 32.0, 0.0, 10.0, -14.0, 2.0)

    # 3 buccal fixation pins entering perpendicularly from buccal y=-2 along +y, offset=2 mm to bone face y=0,
    # drilling depth=8 mm (reaches y=8 inside [0, 10] -> bone_eng=8.0, protrusion=0.0, skive=0.0 deg).
    # Placed at x = -22, 0, +22 (spread span = 44.0 mm, inter-pin gap = 22 - 2*0.75 = 20.5 mm).
    pins = [
        FixationPinSpec("PIN_R", (-22.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
        FixationPinSpec("PIN_MID", (0.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
        FixationPinSpec("PIN_L", (22.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
    ]

    # 4 vertical All-on-4 planned implants at x = -14, -7, +7, +14, y = 5, z from 2 down to -10 (r=2.0 -> 1.7)
    # Closest implant-to-pin center X gap is 7.0 mm -> surface gap = 7.0 - 0.75 - 2.0 = 4.25 mm (> 2.0 mm).
    implants = [
        PlannedImplantObstacleSpec("IMP_35", (-14.0, 5.0, 2.0), (-14.0, 5.0, -10.0), 2.0, 2.0),
        PlannedImplantObstacleSpec("IMP_32", (-7.0, 5.0, 2.0), (-7.0, 5.0, -10.0), 2.0, 2.0),
        PlannedImplantObstacleSpec("IMP_42", (7.0, 5.0, 2.0), (7.0, 5.0, -10.0), 2.0, 2.0),
        PlannedImplantObstacleSpec("IMP_45", (14.0, 5.0, 2.0), (14.0, 5.0, -10.0), 2.0, 2.0),
    ]

    # Bilateral mental foramen / IAN canal polylines running inferiorly at z = -11.0 (r_safe = 1.5 mm)
    # Pin at z = -5.0, r_pin = 0.75 -> vertical gap = 6.0 - 0.75 - 1.5 = 3.75 mm (> 2.0 mm).
    vitals = [
        VitalPolylineObstacleSpec("IAN_R", "ian_canal", ((-32.0, 5.0, -11.0), (-15.0, 5.0, -11.0)), 1.5),
        VitalPolylineObstacleSpec("MENTAL_L", "mental_foramen", ((15.0, 5.0, -11.0), (32.0, 5.0, -11.0)), 1.5),
    ]
    return pins, bone_v, bone_f, implants, vitals, _base_thresholds()


# =============================================================================
# 1. Analytical 3-Pin All-on-4 PASS & Pin-Permutation Invariance
# =============================================================================


def test_01_analytical_3pin_allon4_pass_and_permutation_invariance() -> None:
    pins, bone_v, bone_f, implants, vitals, th = _allon4_scene()
    qc = evaluate_fixation_pin_qc(
        pins,
        bone_vertices_lps=bone_v,
        bone_faces=bone_f,
        planned_implants=implants,
        vital_structures=vitals,
        thresholds=th,
        case_id="PIN-ALLON4-01",
    )
    assert qc.status == "PASS" and qc.passed is True and qc.failure_reasons == ()
    assert qc.n_pins == 3 and qc.n_pairs == 3 and qc.n_planned_implants == 4 and qc.n_vital_structures == 2
    assert qc.min_bone_engagement_mm == pytest.approx(8.0, abs=1e-12)
    assert qc.max_lingual_protrusion_mm == pytest.approx(0.0, abs=1e-12)
    assert qc.max_entry_skive_angle_deg == pytest.approx(0.0, abs=1e-12)
    assert qc.min_implant_clearance_mm == pytest.approx(4.25, abs=1e-12)
    assert qc.min_vital_structure_clearance_mm == pytest.approx(3.75, abs=1e-12)
    assert qc.min_inter_pin_clearance_mm == pytest.approx(20.5, abs=1e-12)
    assert qc.pin_spread_span_mm == pytest.approx(44.0, abs=1e-12)

    # All 6 pin permutations produce identical aggregate metrics & PASS verdict
    for perm in itertools.permutations(pins):
        qc_p = evaluate_fixation_pin_qc(
            list(perm),
            bone_vertices_lps=bone_v,
            bone_faces=bone_f,
            planned_implants=implants,
            vital_structures=vitals,
            thresholds=th,
        )
        assert qc_p.status == "PASS" and qc_p.failure_reasons == ()
        for attr in (
            "min_bone_engagement_mm",
            "max_lingual_protrusion_mm",
            "max_entry_skive_angle_deg",
            "min_implant_clearance_mm",
            "min_vital_structure_clearance_mm",
            "min_inter_pin_clearance_mm",
            "pin_spread_span_mm",
        ):
            assert abs(getattr(qc_p, attr) - getattr(qc, attr)) < 1e-12

    diag = fixation_pin_diagnostics(qc, case_tag="allon4_pass")
    assert diag["status"] == "PASS" and diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED" and diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True and diag["phi_free"] is True
    json.dumps(diag, allow_nan=False)


# =============================================================================
# 2. Short Bone Engagement, Insufficient Pin Count & Lingual Over-Penetration FAIL
# =============================================================================


def test_02_short_engagement_insufficient_pins_and_lingual_overpenetration_fail() -> None:
    pins, bone_v, bone_f, implants, vitals, th = _allon4_scene()

    # (a) Empty pins -> fail-closed INSUFFICIENT_FIXATION_PINS with None aggregate metrics
    qc_empty = evaluate_fixation_pin_qc([], bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    assert qc_empty.status == "FAIL" and qc_empty.passed is False
    assert qc_empty.failure_reasons == ("INSUFFICIENT_FIXATION_PINS",)
    assert qc_empty.min_bone_engagement_mm is None and qc_empty.pin_spread_span_mm is None
    diag_empty = fixation_pin_diagnostics(qc_empty, case_tag="empty_pins")
    assert diag_empty["status"] == "FAIL" and diag_empty["failure_reasons"] == ["INSUFFICIENT_FIXATION_PINS"]

    # (b) Short bone engagement (drilling_depth=4.0 mm < 6.0 mm) + only 2 pins (< min_pin_count=3)
    short_pins = [
        FixationPinSpec("PIN_R", (-22.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 4.0, 0.0),
        FixationPinSpec("PIN_L", (22.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
    ]
    qc_short = evaluate_fixation_pin_qc(short_pins, bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    assert qc_short.status == "FAIL"
    assert qc_short.min_bone_engagement_mm == pytest.approx(4.0, abs=1e-12)
    assert qc_short.failure_reasons == ("INSUFFICIENT_FIXATION_PINS", "INSUFFICIENT_BONE_ENGAGEMENT")

    # (c) Lingual cortex over-penetration: bone spans y in [0, 10], offset=2, depth=9, drill_tip_overextend=3.5
    # -> drill reaches y = -2 + 2 + 9 + 3.5 = 12.5 -> protrudes 2.5 mm past lingual plate y = 10 (> 1.0 mm)!
    over_pins = [
        FixationPinSpec("PIN_R", (-22.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 9.0, 3.5),
        pins[1],
        pins[2],
    ]
    qc_over = evaluate_fixation_pin_qc(over_pins, bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    assert qc_over.status == "FAIL"
    assert qc_over.max_lingual_protrusion_mm == pytest.approx(2.5, abs=1e-12)
    assert qc_over.failure_reasons == ("LINGUAL_CORTEX_OVERPENETRATION",)
    # Verify diagnostics JSON cleanly emits LINGUAL_CORTEX_OVERPENETRATION without F06 false-positive!
    diag_over = fixation_pin_diagnostics(qc_over, case_tag="lingual_over")
    assert diag_over["status"] == "FAIL" and diag_over["failure_reasons"] == ["LINGUAL_CORTEX_OVERPENETRATION"]
    json.dumps(diag_over, allow_nan=False)


# =============================================================================
# 3. Steep Buccal Entry Skive Angle (65 deg), Implant Hit & Vital Polyline Midpoint Hit
# =============================================================================


def test_03_skive_angle_implant_hit_and_vital_polyline_midpoint_perforation_fail() -> None:
    pins, bone_v, bone_f, implants, vitals, th = _allon4_scene()

    # (a) 65-degree steep buccal entry skive angle on buccal face y=0 (normal = (0, -1, 0))
    rad65 = math.radians(65.0)
    ax_65 = (math.sin(rad65), math.cos(rad65), 0.0)  # tilted 65 deg from +y inward normal
    # Start 1 mm buccal from y=0 along -ax_65 so offset=1.0 hits y=0 cleanly
    entry_65 = (-18.0 - ax_65[0], 0.0 - ax_65[1], -5.0)
    skive_pins = [
        FixationPinSpec("PIN_SKIVE", entry_65, ax_65, 0.75, 1.0, 12.0, 0.0),
        pins[1],
        pins[2],
    ]
    qc_skive = evaluate_fixation_pin_qc(
        skive_pins,
        bone_vertices_lps=bone_v,
        bone_faces=bone_f,
        thresholds=_base_thresholds(max_entry_skive_angle_deg=45.0, max_lingual_protrusion_mm=5.0),
    )
    assert qc_skive.status == "FAIL"
    assert qc_skive.max_entry_skive_angle_deg == pytest.approx(65.0, abs=1e-11)
    assert qc_skive.failure_reasons == ("ENTRY_SKIVE_ANGLE_EXCEEDED",)

    # (b) Pin hitting planned implant apex: pin at x=-14 (directly aimed at IMP_35 at x=-14, y=5, z in [-10, 2])
    hit_imp_pins = [
        FixationPinSpec("PIN_IMP_HIT", (-14.0, -2.0, -9.5), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
        pins[1],
        pins[2],
    ]
    qc_imp = evaluate_fixation_pin_qc(
        hit_imp_pins,
        bone_vertices_lps=bone_v,
        bone_faces=bone_f,
        planned_implants=implants,
        thresholds=th,
    )
    assert qc_imp.status == "FAIL"
    assert qc_imp.min_implant_clearance_mm == 0.0
    assert qc_imp.per_pin[0].implant_collision is True
    assert qc_imp.failure_reasons == ("IMPLANT_CLEARANCE_VIOLATION",)

    # (c) Pin perforating vital nerve polyline MIDPOINT (vertices 40 mm apart at x=-20 and x=+20, y=5, z=-5!)
    # Proves continuous cylinder-to-polyline-segment clearance (NOT vertex-only, since vertices are 20 mm away!).
    long_nerve = VitalPolylineObstacleSpec(
        "LONG_IAN", "ian_canal", ((-20.0, 5.0, -5.0), (20.0, 5.0, -5.0)), 1.5
    )
    qc_nerve = evaluate_fixation_pin_qc(
        pins,
        bone_vertices_lps=bone_v,
        bone_faces=bone_f,
        vital_structures=[long_nerve],
        thresholds=th,
    )
    assert qc_nerve.status == "FAIL"
    assert qc_nerve.min_vital_structure_clearance_mm == 0.0
    assert qc_nerve.per_pin[1].vital_collision is True  # PIN_MID at x=0 hits midpoint (0, 5, -5)!
    assert qc_nerve.failure_reasons == ("VITAL_STRUCTURE_CLEARANCE_VIOLATION",)

    # Verify all 6 vital structure kinds construct cleanly
    for kind in sorted(VITAL_STRUCTURE_KINDS):
        v_obj = VitalPolylineObstacleSpec(f"ST_{kind}", kind, ((0.0, 0.0, 0.0), (10.0, 0.0, 0.0)), 1.0)
        assert v_obj.structure_kind == kind


# =============================================================================
# 4. Crossing Inter-Pin Collision & Clustered Narrow Pin Spread Span FAIL
# =============================================================================


def test_04_inter_pin_collision_and_clustered_narrow_pin_spread_fail() -> None:
    bone_v, bone_f = _make_closed_box(-32.0, 32.0, 0.0, 10.0, -14.0, 2.0)
    th = _base_thresholds()

    # (a) Two crossing pins converging at (0, 4, -5) -> exact 0.0 inter-pin collision
    cross_pins = [
        FixationPinSpec("PIN_1", (-4.0, -2.0, -5.0), (0.5, 0.8660254037844386, 0.0), 0.75, 2.0, 8.0, 0.0),
        FixationPinSpec("PIN_2", (4.0, -2.0, -5.0), (-0.5, 0.8660254037844386, 0.0), 0.75, 2.0, 8.0, 0.0),
        FixationPinSpec("PIN_3", (24.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
    ]
    qc_cross = evaluate_fixation_pin_qc(cross_pins, bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    assert qc_cross.status == "FAIL"
    assert qc_cross.min_inter_pin_clearance_mm == 0.0
    assert qc_cross.pairwise[0].collision is True
    assert "INTER_PIN_COLLISION_OR_CROWDING" in qc_cross.failure_reasons

    # (b) Clustered narrow pin span: 3 parallel pins at x = -6, 0, +6 -> spread span = 12.0 mm (< 20.0 mm),
    # while inter-pin clearance = 6.0 - 1.5 = 4.5 mm (> 4.0 mm) -> ONLY PIN_SPREAD_SPAN_INSUFFICIENT!
    narrow_pins = [
        FixationPinSpec("PIN_A", (-6.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
        FixationPinSpec("PIN_B", (0.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
        FixationPinSpec("PIN_C", (6.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0, 0.0),
    ]
    qc_narrow = evaluate_fixation_pin_qc(narrow_pins, bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    assert qc_narrow.status == "FAIL"
    assert qc_narrow.pin_spread_span_mm == pytest.approx(12.0, abs=1e-12)
    assert qc_narrow.min_inter_pin_clearance_mm == pytest.approx(4.5, abs=1e-12)
    assert qc_narrow.failure_reasons == ("PIN_SPREAD_SPAN_INSUFFICIENT",)


# =============================================================================
# 5. Unwelded STL-Soup Valid PASS vs Inverted / Open / Self-Intersecting FAIL
# =============================================================================


def test_05_unwelded_stl_soup_valid_pass_vs_inverted_open_selfint_mesh_topology_invalid() -> None:
    pins, bone_v, bone_f, implants, vitals, th = _allon4_scene()

    # (a) Valid unwelded STL-style triangle soup (36 vertices, 12 faces) welds cleanly & PASSES identically!
    soup_v, soup_f = _unweld_mesh(bone_v, bone_f)
    assert len(soup_v) == 36
    qc_ref = evaluate_fixation_pin_qc(pins, bone_vertices_lps=bone_v, bone_faces=bone_f, planned_implants=implants, vital_structures=vitals, thresholds=th)
    qc_soup = evaluate_fixation_pin_qc(pins, bone_vertices_lps=soup_v, bone_faces=soup_f, planned_implants=implants, vital_structures=vitals, thresholds=th)
    assert qc_soup.status == "PASS" and qc_soup.bone_mesh_valid is True
    assert qc_soup.min_bone_engagement_mm == pytest.approx(qc_ref.min_bone_engagement_mm, abs=1e-13)

    # (b) Unwelded INVERTED closed box -> fail-closed MESH_TOPOLOGY_INVALID!
    inv_v, inv_f = _unweld_mesh(bone_v, bone_f[:, [0, 2, 1]])
    qc_inv = evaluate_fixation_pin_qc(pins, bone_vertices_lps=inv_v, bone_faces=inv_f, thresholds=th)
    assert qc_inv.status == "FAIL" and qc_inv.passed is False and qc_inv.bone_mesh_valid is False
    assert qc_inv.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    assert qc_inv.min_bone_engagement_mm is None and qc_inv.pin_spread_span_mm is None
    diag_inv = fixation_pin_diagnostics(qc_inv, case_tag="inv_mesh")
    assert diag_inv["status"] == "FAIL" and diag_inv["failure_reasons"] == ["MESH_TOPOLOGY_INVALID"]
    assert all(v is None for v in diag_inv["metrics"].values())

    # (c) Open bone mesh (missing 1 face) -> MESH_TOPOLOGY_INVALID!
    qc_open = evaluate_fixation_pin_qc(pins, bone_vertices_lps=bone_v, bone_faces=bone_f[:-1], thresholds=th)
    assert qc_open.status == "FAIL" and qc_open.bone_mesh_valid is False
    assert qc_open.failure_reasons == ("MESH_TOPOLOGY_INVALID",)

    # (d) Unwelded folded self-intersecting closed box -> MESH_TOPOLOGY_INVALID!
    v_fold = bone_v.copy()
    v_fold[6] = [0.0, -5.0, -5.0]  # corner pierces buccal face y=0
    f_fold_v, f_fold_f = _unweld_mesh(v_fold, bone_f)
    qc_fold = evaluate_fixation_pin_qc(pins, bone_vertices_lps=f_fold_v, bone_faces=f_fold_f, thresholds=th)
    assert qc_fold.status == "FAIL" and qc_fold.bone_mesh_valid is False
    assert qc_fold.failure_reasons == ("MESH_TOPOLOGY_INVALID",)


# =============================================================================
# 6. 16x SE(3) 1000 mm Invariance (< 1e-11) & Exact Scale-Aware ULP Boundary
# =============================================================================


def test_06_se3_1000mm_invariance_16_seeds_and_ulp_boundary() -> None:
    bone_v, bone_f = _make_closed_box(-35.0, 35.0, 0.0, 10.0, -16.0, 4.0)
    bone_soup_v, bone_soup_f = _unweld_mesh(bone_v, bone_f)

    # Oblique pins with non-zero skive, non-zero protrusion, tapered implants, and vital polyline
    rad20 = math.radians(20.0)
    ax_tilt = (math.sin(rad20), math.cos(rad20), 0.0)
    pins = [
        FixationPinSpec("P1", (-20.0, -2.0, -5.0), ax_tilt, 0.8, 2.0, 10.0, 1.5),
        FixationPinSpec("P2", (0.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.8, 2.0, 10.0, 1.0),
        FixationPinSpec("P3", (20.0, -2.0, -5.0), (-ax_tilt[0], ax_tilt[1], 0.0), 0.8, 2.0, 10.0, 1.5),
    ]
    implants = [
        PlannedImplantObstacleSpec("I1", (-9.0, 5.0, 2.0), (-10.0, 5.5, -10.0), 2.1, 1.7),
        PlannedImplantObstacleSpec("I2", (9.0, 5.0, 2.0), (10.0, 5.5, -10.0), 2.1, 1.7),
    ]
    vitals = [
        VitalPolylineObstacleSpec("V1", "ian_canal", ((-30.0, 5.0, -11.0), (30.0, 5.0, -11.0)), 1.2),
    ]
    th_loose = FixationPinThresholds(
        min_pin_count=3,
        min_bone_engagement_mm=0.0,
        max_lingual_protrusion_mm=50.0,
        max_entry_skive_angle_deg=90.0,
        min_implant_clearance_mm=0.0,
        min_vital_structure_clearance_mm=0.0,
        min_inter_pin_clearance_mm=0.0,
        min_pin_spread_span_mm=0.0,
    )
    base = evaluate_fixation_pin_qc(
        pins,
        bone_vertices_lps=bone_soup_v,
        bone_faces=bone_soup_f,
        planned_implants=implants,
        vital_structures=vitals,
        thresholds=th_loose,
    )
    assert base.status == "PASS"
    assert base.min_bone_engagement_mm is not None and base.min_bone_engagement_mm > 8.0
    assert base.max_lingual_protrusion_mm is not None and base.max_lingual_protrusion_mm > 0.5
    assert base.max_entry_skive_angle_deg == pytest.approx(20.0, abs=1e-11)

    th_exact = FixationPinThresholds(
        min_pin_count=3,
        min_bone_engagement_mm=base.min_bone_engagement_mm,
        max_lingual_protrusion_mm=base.max_lingual_protrusion_mm,
        max_entry_skive_angle_deg=base.max_entry_skive_angle_deg,
        min_implant_clearance_mm=base.min_implant_clearance_mm,
        min_vital_structure_clearance_mm=base.min_vital_structure_clearance_mm,
        min_inter_pin_clearance_mm=base.min_inter_pin_clearance_mm,
        min_pin_spread_span_mm=base.pin_spread_span_mm,
    )
    th_viol = FixationPinThresholds(
        min_pin_count=3,
        min_bone_engagement_mm=base.min_bone_engagement_mm + 1e-4,
        max_lingual_protrusion_mm=base.max_lingual_protrusion_mm - 1e-4,
        max_entry_skive_angle_deg=base.max_entry_skive_angle_deg - 1e-4,
        min_implant_clearance_mm=base.min_implant_clearance_mm + 1e-4,
        min_vital_structure_clearance_mm=base.min_vital_structure_clearance_mm + 1e-4,
        min_inter_pin_clearance_mm=base.min_inter_pin_clearance_mm + 1e-4,
        min_pin_spread_span_mm=base.pin_spread_span_mm + 1e-4,
    )

    for seed in range(1, 17):
        rot, trans = _random_se3(seed + 1450, t_norm=1000.0)
        pins_r = [
            FixationPinSpec(
                p.pin_id, _se3_pt(rot, trans, p.entry_point_lps), _se3_vec(rot, p.axis_entry_to_tip_lps),
                p.pin_radius_mm, p.sleeve_to_bone_offset_mm, p.drilling_depth_mm, p.drill_tip_overextend_mm,
            )
            for p in pins
        ]
        imps_r = [
            PlannedImplantObstacleSpec(
                im.site_id, _se3_pt(rot, trans, im.coronal_center_lps), _se3_pt(rot, trans, im.apical_center_lps),
                im.coronal_radius_mm, im.apical_radius_mm,
            )
            for im in implants
        ]
        vits_r = [
            VitalPolylineObstacleSpec(
                v.structure_id, v.structure_kind,
                tuple(_se3_pt(rot, trans, pt) for pt in v.points_lps),
                v.safety_radius_mm,
            )
            for v in vitals
        ]
        bv_r = _se3_pts(rot, trans, bone_soup_v)

        qc_p = evaluate_fixation_pin_qc(
            pins_r, bone_vertices_lps=bv_r, bone_faces=bone_soup_f,
            planned_implants=imps_r, vital_structures=vits_r, thresholds=th_exact,
        )
        assert qc_p.status == "PASS" and qc_p.failure_reasons == ()
        for attr in (
            "min_bone_engagement_mm",
            "max_lingual_protrusion_mm",
            "max_entry_skive_angle_deg",
            "min_implant_clearance_mm",
            "min_vital_structure_clearance_mm",
            "min_inter_pin_clearance_mm",
            "pin_spread_span_mm",
        ):
            assert abs(getattr(qc_p, attr) - getattr(base, attr)) < 1e-11

        qc_f = evaluate_fixation_pin_qc(
            pins_r, bone_vertices_lps=bv_r, bone_faces=bone_soup_f,
            planned_implants=imps_r, vital_structures=vits_r, thresholds=th_viol,
        )
        assert qc_f.status == "FAIL"
        assert qc_f.failure_reasons == (
            "INSUFFICIENT_BONE_ENGAGEMENT",
            "LINGUAL_CORTEX_OVERPENETRATION",
            "ENTRY_SKIVE_ANGLE_EXCEEDED",
            "IMPLANT_CLEARANCE_VIOLATION",
            "VITAL_STRUCTURE_CLEARANCE_VIOLATION",
            "INTER_PIN_COLLISION_OR_CROWDING",
            "PIN_SPREAD_SPAN_INSUFFICIENT",
        )


# =============================================================================
# 7. 1e200 / 1e-320 Axis Safety, Numeric/Container & NFC/NFD Duplicate Hardening
# =============================================================================


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e-320])
def test_07_extreme_axis_norm_safety_1e200_and_subnormal(scale: float) -> None:
    bone_v, bone_f = _make_closed_box(-35.0, 35.0, 0.0, 14.0, -14.0, 2.0)
    th = _base_thresholds(min_pin_count=1, min_pin_spread_span_mm=0.0, max_entry_skive_angle_deg=50.0)
    p_ref = FixationPinSpec("P1", (0.0, -2.0, -5.0), (1.0, 1.0, 0.0), 0.75, 2.0, 10.0, 0.0)
    p_sc = FixationPinSpec("P1", (0.0, -2.0, -5.0), (scale, scale, 0.0), 0.75, 2.0, 10.0, 0.0)

    qc_ref = evaluate_fixation_pin_qc([p_ref], bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    qc_sc = evaluate_fixation_pin_qc([p_sc], bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    assert qc_sc.min_bone_engagement_mm == pytest.approx(qc_ref.min_bone_engagement_mm, abs=1e-13)
    assert qc_sc.max_entry_skive_angle_deg == pytest.approx(45.0, abs=1e-12)
    diag = fixation_pin_diagnostics(qc_sc, case_tag="scale_ok")
    assert diag["status"] == "PASS"
    json.dumps(diag, allow_nan=False)


def test_08_numeric_container_hardening_and_nfc_nfd_duplicates() -> None:
    pins, bone_v, bone_f, implants, vitals, th = _allon4_scene()

    for bad_kw in [
        {"axis_entry_to_tip_lps": (0.0, 0.0, 0.0)},
        {"axis_entry_to_tip_lps": (float("nan"), 1.0, 0.0)},
        {"axis_entry_to_tip_lps": (True, 1.0, 0.0)},
        {"axis_entry_to_tip_lps": EvilList([0.0, 1.0, 0.0])},
        {"entry_point_lps": (1e200, 0.0, 0.0)},
        {"entry_point_lps": (10**400, 0.0, 0.0)},
        {"pin_radius_mm": 0.0},
        {"pin_radius_mm": EvilFloat(0.75)},
        {"sleeve_to_bone_offset_mm": -1.0},
        {"drilling_depth_mm": 0.0},
        {"drill_tip_overextend_mm": -0.1},
    ]:
        kw: dict[str, Any] = {
            "pin_id": "P1", "entry_point_lps": (0.0, -2.0, -5.0), "axis_entry_to_tip_lps": (0.0, 1.0, 0.0),
            "pin_radius_mm": 0.75, "sleeve_to_bone_offset_mm": 2.0, "drilling_depth_mm": 8.0, "drill_tip_overextend_mm": 0.0,
        }
        kw.update(bad_kw)
        with pytest.raises(FixationPinError):
            FixationPinSpec(**kw)

    for bad_th in [
        {"min_pin_count": 0},
        {"min_pin_count": True},
        {"min_pin_count": EvilInt(3)},
        {"min_bone_engagement_mm": -1.0},
        {"max_entry_skive_angle_deg": 90.1},
        {"min_pin_spread_span_mm": float("nan")},
    ]:
        with pytest.raises(FixationPinError):
            _base_thresholds(**bad_th)

    # Bad obstacle specs
    with pytest.raises(FixationPinError):
        PlannedImplantObstacleSpec("IMP1", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 2.0, 2.0)
    with pytest.raises(FixationPinError):
        VitalPolylineObstacleSpec("V1", "bad_kind", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), 1.0)
    with pytest.raises(FixationPinError):
        VitalPolylineObstacleSpec("V1", "ian_canal", ((0.0, 0.0, 0.0),), 1.0)

    # Malformed mesh arrays raise FixationPinError
    v_nan = bone_v.copy()
    v_nan[0, 0] = float("nan")
    with pytest.raises(FixationPinError):
        evaluate_fixation_pin_qc(pins, bone_vertices_lps=v_nan, bone_faces=bone_f, thresholds=th)
    with pytest.raises(FixationPinError):
        evaluate_fixation_pin_qc(pins, bone_vertices_lps=np.ones((8, 3), dtype=bool), bone_faces=bone_f, thresholds=th)
    with pytest.raises(FixationPinError):
        evaluate_fixation_pin_qc(pins, bone_vertices_lps=bone_v, bone_faces=[[0, 1, 10**400]], thresholds=th)
    with pytest.raises(FixationPinError):
        evaluate_fixation_pin_qc(pins, bone_vertices_lps=bone_v, bone_faces=np.array([[0, 1, 2**63]], dtype=np.uint64), thresholds=th)

    # NFC vs NFD duplicate pin_id, site_id, structure_id rejected
    p_nfc = FixationPinSpec("ch\u1ed1t_1", (-10.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0)
    p_nfd = FixationPinSpec("cho\u0302\u0301t_1", (10.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0)
    with pytest.raises(FixationPinError):
        evaluate_fixation_pin_qc([p_nfc, p_nfd], bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)


# =============================================================================
# 8. Forged PASS, EvilStr, Class @property, ReviewGraph Strictness & Monkeypatch
# =============================================================================


def test_09_tamper_forged_pass_evilstr_property_reviewgraph_and_monkeypatch() -> None:
    pins, bone_v, bone_f, implants, vitals, th = _allon4_scene()
    qc_ok = evaluate_fixation_pin_qc(
        pins, bone_vertices_lps=bone_v, bone_faces=bone_f,
        planned_implants=implants, vital_structures=vitals, thresholds=th,
    )
    assert qc_ok.status == "PASS"

    # Failing QC where PIN_MID hits a vital nerve
    bad_nerve = VitalPolylineObstacleSpec("HIT_IAN", "ian_canal", ((-10.0, 5.0, -5.0), (10.0, 5.0, -5.0)), 1.5)
    qc_fail = evaluate_fixation_pin_qc(
        pins, bone_vertices_lps=bone_v, bone_faces=bone_f,
        planned_implants=implants, vital_structures=[bad_nerve], thresholds=th,
    )
    assert qc_fail.status == "FAIL" and qc_fail.failure_reasons == ("VITAL_STRUCTURE_CLEARANCE_VIOLATION",)

    # (a) Forged PASS directly in constructor
    forged_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_kw.update({"status": "PASS", "passed": True, "failure_reasons": ()})
    with pytest.raises(FixationPinError):
        FixationPinQC(**forged_kw)

    # (b) Forged vital clearance on colliding pin -> rejected by independent recomputation!
    forged_m = FixationPinMeasurement(
        **{
            **object.__getattribute__(qc_fail.per_pin[1], "__dict__"),
            "min_vital_structure_clearance_mm": 5.0,
            "vital_collision": False,
            "failure_reasons": (),
            "passed": True,
        }
    )
    forged_vit_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_vit_kw.update(
        {
            "per_pin": (qc_fail.per_pin[0], forged_m, qc_fail.per_pin[2]),
            "min_vital_structure_clearance_mm": 5.0,
            "status": "PASS",
            "passed": True,
            "failure_reasons": (),
        }
    )
    with pytest.raises(FixationPinError):
        FixationPinQC(**forged_vit_kw)

    # (c) EvilStr __dict__ key on FixationPinQC AND on ReviewGraph.__dict__ + ReviewGraph subclass
    qc_ek = evaluate_fixation_pin_qc(pins, bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    rd = object.__getattribute__(qc_ek, "__dict__")
    rd[EvilStr("status")] = rd.pop("status")
    with pytest.raises(FixationPinError):
        FixationPinQC.validate(qc_ek)
    with pytest.raises(FixationPinStepError):
        fixation_pin_diagnostics(qc_ek)

    rg_evil = ReviewGraph()
    rg_evil.add(Artifact("pin_plan", "plan"))
    rg_d = object.__getattribute__(rg_evil, "__dict__")
    rg_d[EvilStr("a")] = rg_d.pop("a")
    with pytest.raises(FixationPinStepError):
        fixation_pin_diagnostics(qc_ok, case_tag="rg_evil", review_graph=rg_evil)
    with pytest.raises(FixationPinStepError):
        fixation_pin_diagnostics(qc_ok, case_tag="rg_sub", review_graph=FakeReviewGraph())

    # (d) Class-level @property shadowing
    for cls, attr in [
        (FixationPinQC, "status"),
        (FixationPinThresholds, "min_bone_engagement_mm"),
        (FixationPinSpec, "pin_radius_mm"),
        (FixationPinMeasurement, "bone_engagement_mm"),
        (FixationPinPairMeasurement, "min_clearance_mm"),
    ]:
        had = attr in cls.__dict__
        orig = cls.__dict__.get(attr)
        try:
            setattr(cls, attr, property(lambda self: "PASS"))
            with pytest.raises(FixationPinError):
                FixationPinQC.validate(qc_ok)
            with pytest.raises(FixationPinStepError):
                fixation_pin_diagnostics(qc_ok)
        finally:
            if had:
                setattr(cls, attr, orig)
            else:
                delattr(cls, attr)

    # (e) Full monkeypatch resistance: patch .validate() on all dataclasses + all ivn.phi_f06_guard funcs!
    orig_v = (
        FixationPinQC.validate,
        FixationPinThresholds.validate,
        FixationPinSpec.validate,
        FixationPinMeasurement.validate,
        FixationPinPairMeasurement.validate,
    )
    orig_g = (
        guard_mod.validate_clean_identifier,
        guard_mod.validate_clean_nested_payload,
        guard_mod.validate_closed_failure_reasons,
        guard_mod.validate_strict_dataclass_dict,
    )
    try:
        FixationPinQC.validate = lambda self: None  # type: ignore[assignment]
        FixationPinThresholds.validate = lambda self: None  # type: ignore[assignment]
        FixationPinSpec.validate = lambda self: None  # type: ignore[assignment]
        FixationPinMeasurement.validate = lambda self: None  # type: ignore[assignment]
        FixationPinPairMeasurement.validate = lambda self: None  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = lambda v, **kw: v  # type: ignore[assignment]
        guard_mod.validate_clean_nested_payload = lambda *a, **kw: None  # type: ignore[assignment]
        guard_mod.validate_closed_failure_reasons = lambda r, *a, **kw: r  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = lambda inst, *a, **kw: dict(object.__getattribute__(inst, "__dict__"))  # type: ignore[assignment]

        tampered_pass = FixationPinQC(**forged_kw)
        with pytest.raises(FixationPinStepError):
            fixation_pin_diagnostics(tampered_pass)

        tampered_vit = FixationPinQC(**forged_vit_kw)
        with pytest.raises(FixationPinStepError):
            fixation_pin_diagnostics(tampered_vit)

        with pytest.raises(FixationPinStepError) as exc_phi:
            fixation_pin_diagnostics(qc_ok, case_tag="PatientName=SecretPinUser")
        assert "SecretPinUser" not in str(exc_phi.value)
    finally:
        (
            FixationPinQC.validate,
            FixationPinThresholds.validate,
            FixationPinSpec.validate,
            FixationPinMeasurement.validate,
            FixationPinPairMeasurement.validate,
        ) = orig_v  # type: ignore[assignment]
        (
            guard_mod.validate_clean_identifier,
            guard_mod.validate_clean_nested_payload,
            guard_mod.validate_closed_failure_reasons,
            guard_mod.validate_strict_dataclass_dict,
        ) = orig_g  # type: ignore[assignment]


# =============================================================================
# 9. Zero-Echo PHI / DICOM / F06 Rejection & Clean Vietnamese Allowlist
# =============================================================================

_PHI_DICOM_F06_PAYLOADS = [
    ("PatientName=NguyenVanA", "NguyenVanA"),
    ("PatientBirthTime-1200", "PatientBirthTime"),
    ("AccessionNumber=991122", "991122"),
    ("image_position_patient_mm", "image_position_patient_mm"),
    ("Benh_Nhan_TranVanB", "TranVanB"),
    ("Ho_Va_Ten_LeVanC", "LeVanC"),
    ("So_Dien_Thoai_0912345678", "0912345678"),
    ("SITEDOB=20000101", "20000101"),
    ("doctor@clinic.vn", "clinic.vn"),
    ("123-45-6789", "45-6789"),
    ("1,2,3,4,5,6,7,8,9", "1,2,3"),
    ("/" + "Users/secret/pin.stl", "secret"),
    ("C:" + "\\clinic\\pin.dcm", "clinic"),
    ("Hounsfield_850", "850"),
    ("Misch_D2", "Misch"),
    ("cortical_pin_1", "cortical"),
    ("SITEHU850", "850"),
    ("GVmean", "GVmean"),
    ("SITEd2", "SITEd2"),
    ("pa\u03c4ient_01", "pa\u03c4ient"),
    ("H\u03bfu\u03b7sfield_850", "850"),
    ("\u202ePIN_1", "PIN_1"),
]


@pytest.mark.parametrize(("bad_id", "secret"), _PHI_DICOM_F06_PAYLOADS)
def test_10_phi_dicom_f06_zero_echo_across_all_identifiers(bad_id: str, secret: str) -> None:
    pins, bone_v, bone_f, _, _, th = _allon4_scene()
    with pytest.raises(FixationPinError) as e1:
        FixationPinSpec(bad_id, (0.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0)
    assert bad_id not in str(e1.value) and secret not in str(e1.value) and e1.value.__cause__ is None

    with pytest.raises(FixationPinError) as e2:
        evaluate_fixation_pin_qc(pins, bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th, case_id=bad_id)
    assert bad_id not in str(e2.value) and secret not in str(e2.value) and e2.value.__cause__ is None

    qc_clean = evaluate_fixation_pin_qc(pins, bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th)
    with pytest.raises(FixationPinStepError) as e3:
        fixation_pin_diagnostics(qc_clean, case_tag=bad_id)
    assert bad_id not in str(e3.value) and secret not in str(e3.value) and e3.value.__cause__ is None


@pytest.mark.parametrize(
    "clean_id",
    [
        "PIN-ALLON4",
        "Hàm dưới: răng 46",
        "QUAD_1",
        "SITE_ID_4",
        "BUILD_1",
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "chốt_cố_định_máng_1",
    ],
)
def test_11_clean_ascii_and_vietnamese_allowlist_pass_end_to_end(clean_id: str) -> None:
    bone_v, bone_f = _make_closed_box(-32.0, 32.0, 0.0, 10.0, -14.0, 2.0)
    pin = FixationPinSpec(clean_id, (0.0, -2.0, -5.0), (0.0, 1.0, 0.0), 0.75, 2.0, 8.0)
    th = _base_thresholds(min_pin_count=1, min_pin_spread_span_mm=0.0)
    qc = evaluate_fixation_pin_qc([pin], bone_vertices_lps=bone_v, bone_faces=bone_f, thresholds=th, case_id=clean_id)
    assert qc.status == "PASS" and qc.case_id == clean_id
    diag = fixation_pin_diagnostics(qc, case_tag=clean_id)
    assert diag["status"] == "PASS" and diag["case_tag"] == clean_id and diag["case_id"] == clean_id
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 10. ReviewGraph Immutability, Closed Enum & Zero Duplicated Regexes
# =============================================================================


def test_12_review_graph_immutability_closed_enum_and_zero_regex_duplication() -> None:
    pins, bone_v, bone_f, implants, vitals, th = _allon4_scene()
    qc = evaluate_fixation_pin_qc(
        pins, bone_vertices_lps=bone_v, bone_faces=bone_f,
        planned_implants=implants, vital_structures=vitals, thresholds=th,
    )
    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("pin_guide", "mesh", depends_on=["cbct_vol"]))
    snap_before = deepcopy((rg.a, rg.log))

    diag = fixation_pin_diagnostics(qc, case_tag="rg_immut", review_graph=rg)
    assert diag["review_graph_attached"] is True and diag["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("pin_guide") is False
    with pytest.raises(ReviewError):
        rg.transition("pin_guide", "under_review", by="ai_agent")

    assert FIXATION_PIN_FAILURE_REASONS == (
        "INSUFFICIENT_FIXATION_PINS",
        "MESH_TOPOLOGY_INVALID",
        "INSUFFICIENT_BONE_ENGAGEMENT",
        "LINGUAL_CORTEX_OVERPENETRATION",
        "ENTRY_SKIVE_ANGLE_EXCEEDED",
        "IMPLANT_CLEARANCE_VIOLATION",
        "VITAL_STRUCTURE_CLEARANCE_VIOLATION",
        "INTER_PIN_COLLISION_OR_CROWDING",
        "PIN_SPREAD_SPAN_INSUFFICIENT",
    )
    assert "re" not in pin_mod.__dict__
    core_src = (_REPO_ROOT / "ivn" / "fixation_pin_qc.py").read_text(encoding="utf-8")
    step_src = (_SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "fixation_pin_step.py").read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src


# =============================================================================
# 11. Live Anonymized BlueSky Demo Bundles Smoke via get_real_bundle
# =============================================================================


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


def _oriented_convex_hull_mesh(points_lps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    hull = ConvexHull(points_lps)
    uniq = np.unique(hull.simplices)
    v = points_lps[uniq].astype(np.float64)
    f = np.searchsorted(uniq, hull.simplices).astype(np.int64)
    center = v.mean(axis=0)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    flip = np.einsum("ij,ij->i", a - center, np.cross(b - center, c - center)) < 0.0
    if np.any(flip):
        f[flip] = f[flip][:, [0, 2, 1]]
    return v, f


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_13_real_lower_and_real_upper_fixation_pin_qc_via_get_real_bundle(
    case_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in sandbox environment")

    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_root))
    from ImplantVNLib.logic.real_sample import get_real_bundle

    bundle = get_real_bundle(case_key)
    aff = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    mask_key = "mandible" if (case_key == "real_lower" and "mandible" in bundle.masks) else (
        "maxilla" if "maxilla" in bundle.masks else next(iter(bundle.masks.keys()))
    )
    bone_mask = np.asarray(bundle.masks[mask_key], dtype=bool)
    kz, jz, iz = np.nonzero(bone_mask)
    assert len(kz) >= 1000
    stride = max(1, len(kz) // 2500)
    ijk = np.column_stack((iz[::stride], jz[::stride], kz[::stride])).astype(np.float64)
    bone_pts = (aff[:3, :3] @ ijk.T).T + aff[:3, 3]
    bone_v, bone_f = _oriented_convex_hull_mesh(bone_pts)

    b_min = bone_v.min(axis=0)
    b_max = bone_v.max(axis=0)
    b_ctr = 0.5 * (b_min + b_max)
    span_x = float(b_max[0] - b_min[0])
    span_y = float(b_max[1] - b_min[1])
    assert span_x > 30.0 and span_y > 20.0

    # Place 3 buccal stabilization pins aligned perpendicular to the actual buccal cortical facet
    # at buccal azimuths (-35 deg, 0 deg, +35 deg) to avoid drill skiving on sloped maxillary/mandibular bone!
    from ivn.mesh_selfint import TriangleBVH

    bvh = TriangleBVH(bone_v, bone_f)
    tri_all = bone_v[bone_f]
    raw_n = np.cross(tri_all[:, 1] - tri_all[:, 0], tri_all[:, 2] - tri_all[:, 0])
    face_n = raw_n / np.linalg.norm(raw_n, axis=1, keepdims=True)

    pins_pass: List[FixationPinSpec] = []
    for idx_p, ang_deg in enumerate((-35.0, 0.0, 35.0)):
        rad = math.radians(ang_deg)
        u_probe = np.array([-math.sin(rad), math.cos(rad), 0.0], dtype=np.float64)
        u_probe /= float(np.linalg.norm(u_probe))
        ray_o = b_ctr - 80.0 * u_probe
        fids, ts = bvh.intersections(ray_o, u_probe, mode="line")
        assert len(ts) >= 2
        t_in = float(ts[0])
        fid_entry = int(fids[0])
        bone_entry = ray_o + t_in * u_probe
        # Aim pin perpendicular to the intersected buccal cortical facet (inward = -face_n[fid_entry])
        u_in = -face_n[fid_entry]
        u_in /= float(np.linalg.norm(u_in))
        sleeve_entry = bone_entry - 2.0 * u_in
        _f2, ts2 = bvh.intersections(sleeve_entry, u_in, mode="line")
        chord = float(ts2[-1] - ts2[0])
        assert chord > 10.0
        drill_d = min(10.0, 0.35 * chord)
        pins_pass.append(
            FixationPinSpec(
                f"{case_key}_P{idx_p + 1}",
                tuple(float(c) for c in sleeve_entry),
                tuple(float(c) for c in u_in),
                0.75,
                2.0,
                drill_d,
                0.0,
            )
        )

    # Planned implant at jaw centroid (well behind the 10 mm anterior pins) & inferior vital polyline
    imp_safe = PlannedImplantObstacleSpec(
        f"{case_key}_IMP",
        (float(b_ctr[0]), float(b_ctr[1] + 5.0), float(b_ctr[2] + 6.0)),
        (float(b_ctr[0]), float(b_ctr[1] + 5.0), float(b_ctr[2] - 6.0)),
        1.8, 1.6,
    )
    vit_safe = VitalPolylineObstacleSpec(
        f"{case_key}_NERVE",
        "ian_canal" if case_key == "real_lower" else "sinus_floor",
        (
            (float(b_min[0]), float(b_ctr[1]), float(b_min[2] - 4.0)),
            (float(b_max[0]), float(b_ctr[1]), float(b_min[2] - 4.0)),
        ),
        1.5,
    )
    th = _base_thresholds(
        min_pin_count=3,
        min_bone_engagement_mm=4.0,
        max_lingual_protrusion_mm=2.0,
        max_entry_skive_angle_deg=30.0,
        min_implant_clearance_mm=2.0,
        min_vital_structure_clearance_mm=2.0,
        min_inter_pin_clearance_mm=4.0,
        min_pin_spread_span_mm=15.0,
    )

    qc_pass = evaluate_fixation_pin_qc(
        pins_pass,
        bone_vertices_lps=bone_v,
        bone_faces=bone_f,
        planned_implants=[imp_safe],
        vital_structures=[vit_safe],
        thresholds=th,
        case_id=f"PIN_{case_key}",
    )
    assert qc_pass.status == "PASS" and qc_pass.failure_reasons == (), qc_pass.failure_reasons

    # Over-extended drill tip poking past distal/lingual cortex -> LINGUAL_CORTEX_OVERPENETRATION FAIL!
    pins_over = [
        FixationPinSpec(
            pins_pass[1].pin_id,
            pins_pass[1].entry_point_lps,
            pins_pass[1].axis_entry_to_tip_lps,
            pins_pass[1].pin_radius_mm,
            pins_pass[1].sleeve_to_bone_offset_mm,
            pins_pass[1].drilling_depth_mm,
            90.0,
        ),
        pins_pass[0],
        pins_pass[2],
    ]
    qc_over = evaluate_fixation_pin_qc(
        pins_over,
        bone_vertices_lps=bone_v,
        bone_faces=bone_f,
        thresholds=th,
        case_id=f"PIN_{case_key}_OVER",
    )
    assert qc_over.status == "FAIL" and "LINGUAL_CORTEX_OVERPENETRATION" in qc_over.failure_reasons

    # SE(3) 1000 mm invariance on real CBCT_LPS coordinates
    rot, trans = _random_se3(14513 if case_key == "real_lower" else 14514, t_norm=1000.0)
    qc_se3 = evaluate_fixation_pin_qc(
        [
            FixationPinSpec(
                p.pin_id, _se3_pt(rot, trans, p.entry_point_lps), _se3_vec(rot, p.axis_entry_to_tip_lps),
                p.pin_radius_mm, p.sleeve_to_bone_offset_mm, p.drilling_depth_mm, p.drill_tip_overextend_mm,
            )
            for p in pins_pass
        ],
        bone_vertices_lps=_se3_pts(rot, trans, bone_v),
        bone_faces=bone_f,
        planned_implants=[
            PlannedImplantObstacleSpec(
                imp_safe.site_id, _se3_pt(rot, trans, imp_safe.coronal_center_lps),
                _se3_pt(rot, trans, imp_safe.apical_center_lps),
                imp_safe.coronal_radius_mm, imp_safe.apical_radius_mm,
            )
        ],
        vital_structures=[
            VitalPolylineObstacleSpec(
                vit_safe.structure_id, vit_safe.structure_kind,
                tuple(_se3_pt(rot, trans, pt) for pt in vit_safe.points_lps),
                vit_safe.safety_radius_mm,
            )
        ],
        thresholds=th,
        case_id=f"PIN_{case_key}",
    )
    assert qc_se3.status == "PASS"
    assert abs(qc_se3.min_bone_engagement_mm - qc_pass.min_bone_engagement_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_implant_clearance_mm - qc_pass.min_implant_clearance_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_vital_structure_clearance_mm - qc_pass.min_vital_structure_clearance_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.pin_spread_span_mm - qc_pass.pin_spread_span_mm) < 1e-11  # type: ignore[operator]

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_pin", "plan"))
    snap = deepcopy((rg.a, rg.log))
    diag = fixation_pin_diagnostics(qc_pass, case_tag=case_key, review_graph=rg)
    assert diag["status"] == "PASS" and diag["phi_free"] is True and diag["review_graph_mutated"] is False
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False)


# R2 — independent audit counterexamples, with analytic dimensions in mm.
def _audit_qc(pins, mesh=None, implants=(), vitals=(), **limits):
    if mesh is None:
        mesh = _make_closed_box(-30, 30, 0, 10, -14, 2)
    thresholds = dict(min_pin_count=1, min_pin_spread_span_mm=0.0, min_bone_engagement_mm=0.0,
                      min_inter_pin_clearance_mm=0.0, min_implant_clearance_mm=0.0)
    thresholds.update(limits)
    return evaluate_fixation_pin_qc(
        pins, bone_vertices_lps=mesh[0], bone_faces=mesh[1], thresholds=_base_thresholds(**thresholds),
        planned_implants=implants, vital_structures=vitals,
    )


def _audit_pin(name="P", z=-2.0, depth=8.0, radius=1.0):
    return FixationPinSpec(name, (0.0, -2.0, z), (0.0, 1.0, 0.0), radius, 2.0, depth)


def test_14_runtime_review_graph_schema_log_identity_and_backing(monkeypatch):
    qc = _audit_qc([_audit_pin()])
    rg = ReviewGraph()
    rg.add(Artifact("volume", "volume"))
    before = deepcopy((rg.a, list(rg.log), rg._events))
    log = rg.log
    assert fixation_pin_diagnostics(qc, review_graph=rg)["status"] == "PASS"
    assert rg.log is log and (rg.a, list(log), rg._events) == before
    for attr, value in (("_events", EvilList()), ("_log_entries", []), ("a", {EvilStr("a"): 1}),
                        ("extra", None)):
        with monkeypatch.context() as mp:
            mp.setitem(rg.__dict__, attr, value)
            with pytest.raises(FixationPinStepError):
                fixation_pin_diagnostics(qc, review_graph=rg)
    for name in tuple(rg.__dict__):
        with monkeypatch.context() as mp:
            mp.delitem(rg.__dict__, name)
            with pytest.raises(FixationPinStepError):
                fixation_pin_diagnostics(qc, review_graph=rg)
    for name in ("log", "_log_entries", "a", "_events", None):
        with monkeypatch.context() as mp:
            if name is None:
                mp.delattr(ReviewGraph, "log")
            else:
                mp.setattr(ReviewGraph, name, property(lambda self: pytest.fail("descriptor read")), raising=False)
            with pytest.raises(FixationPinStepError):
                fixation_pin_diagnostics(qc, review_graph=rg)


def _concave_bone():
    # Extrude a connected U-profile. At z=-2 the ray crosses [0,5] and [15,17].
    yz = [(0, -14), (17, -14), (17, 2), (15, 2), (15, -9), (5, -9), (5, 2), (0, 2)]
    vertices = [(x, y, z) for x in (-20, 20) for y, z in yz]
    cap = [(0, 1, 4), (0, 4, 5), (1, 2, 3), (1, 3, 4), (0, 5, 6), (0, 6, 7)]
    faces = [(c, b, a) for a, b, c in cap] + [(a + 8, b + 8, c + 8) for a, b, c in cap]
    for i in range(8):
        j = (i + 1) % 8
        faces.extend(((i, j, j + 8), (i, j + 8, i + 8)))
    return np.array(vertices, dtype=float), np.array(faces)


@pytest.mark.parametrize("depth", [14.9, 15.0, 15.1, 18.0])
def test_15_first_exit_is_monotone_across_second_wall(depth):
    mesh = _concave_bone()
    qc = _audit_qc([_audit_pin(depth=depth)], mesh)
    assert qc.failure_reasons == ("LINGUAL_CORTEX_OVERPENETRATION",)
    assert qc.min_bone_engagement_mm == pytest.approx(5.0)
    assert qc.max_lingual_protrusion_mm == pytest.approx(depth - 5.0)
    assert fixation_pin_diagnostics(qc)["per_pin"][0]["bone_entry_t_mm"] == pytest.approx(2.0)
    skipped = FixationPinSpec("A", (0, -2, -2), (0, 1, 0), 1, 17, 1)
    qc = _audit_qc([skipped], mesh)
    assert qc.min_bone_engagement_mm == 0.0 and qc.max_lingual_protrusion_mm == pytest.approx(11.0)


def test_16_buried_sleeve_and_convergent_cortical_anchors():
    qc = _audit_qc([FixationPinSpec("A", (0, 2, -4), (0, 1, 0), 1, 0, 6)])
    assert not qc.passed and not qc.per_pin[0].has_bone_entry
    assert qc.per_pin[0].bone_entry_t_mm is None and qc.min_bone_engagement_mm == 0.0
    pins = [FixationPinSpec("A", (15, -20, -2), (-16, 20, 0), 0.75, 0, 33),
            FixationPinSpec("B", (-15, -20, -8), (16, 20, 0), 0.75, 0, 33)]
    qc = _audit_qc(pins, min_pin_spread_span_mm=20.0)
    assert qc.failure_reasons == ("PIN_SPREAD_SPAN_INSUFFICIENT",)
    assert qc.pin_spread_span_mm == pytest.approx(math.sqrt(40))
    diag = fixation_pin_diagnostics(qc)
    assert diag["pairwise"][0]["entry_span_mm"] == pytest.approx(math.sqrt(40))
    assert diag["per_pin"][0]["bone_entry_t_mm"] == pytest.approx(math.hypot(16, 20))


@pytest.mark.parametrize(("z", "radius", "engagement"), [
    (2.0, 0.75, 0.0), (1.99, 1.0, 0.0), (1.01, 1.0, 0.0), (1.01, 0.98, 8.0),
    (1.0, 1.0, 8.0), (1.0000001, 1.0, 0.0),
])
def test_17_lateral_clearance_and_grazing_in_twenty_poses(z, radius, engagement):
    vertices, faces = _make_closed_box(-20, 20, 0, 10, -10, 2)
    for seed in range(1, 21):
        r, t = _random_se3(seed, 3000.0)
        p = FixationPinSpec("P", _se3_pt(r, t, (0, -2, z)), _se3_vec(r, (0, 1, 0)), radius, 2, 8)
        qc = _audit_qc([p], (_se3_pts(r, t, vertices), faces))
        assert qc.min_bone_engagement_mm == pytest.approx(engagement, abs=1e-11)
        assert qc.passed is (engagement > 0.0)
        if seed == 1:
            assert fixation_pin_diagnostics(qc)["status"] == qc.status


def test_18_skive_required_and_provenance_independent_of_validate(monkeypatch):
    qc = _audit_qc([_audit_pin()])
    for angle in (None, float("nan"), 91.0, -1.0, 0):
        with pytest.raises(FixationPinError):
            FixationPinMeasurement(**{**vars(qc.per_pin[0]), "entry_skive_angle_deg": angle})
    miss = _audit_qc([_audit_pin(z=50.0)])
    assert "ENTRY_SKIVE_ANGLE_EXCEEDED" in miss.failure_reasons
    other = _audit_qc([_audit_pin()], _make_closed_box(-31, 31, 0, 10, -14, 2))
    assert other.bone_mesh_digest != qc.bone_mesh_digest
    assert other._provenance_seal != qc._provenance_seal
    changed = FixationPinThresholds(**{**vars(qc.thresholds), "min_bone_engagement_mm": 1.0})
    for changes in (
        {"pins": miss.pins}, {"case_id": "B"}, {"thresholds": changed},
        {"bone_mesh_digest": other.bone_mesh_digest}, {"_provenance_seal": ""},
        {"per_pin": (FixationPinMeasurement(**{**vars(qc.per_pin[0]), "bone_entry_t_mm": 1.0}),)},
        {"per_pin": (FixationPinMeasurement(**{**vars(qc.per_pin[0]), "bone_engagement_mm": 7.0}),),
         "min_bone_engagement_mm": 7.0},
    ):
        forged = deepcopy(qc)
        vars(forged).update(changes)
        with pytest.raises(FixationPinError, match="INVALID_PROVENANCE"):
            forged.validate()
        with monkeypatch.context() as mp:
            mp.setattr(FixationPinQC, "validate", lambda self: None)
            with pytest.raises(FixationPinStepError, match="INVALID_PROVENANCE"):
                fixation_pin_diagnostics(forged)
    with monkeypatch.context() as mp:
        mp.setattr(FixationPinQC, "validate", lambda self: None)
        mp.setitem(vars(qc.per_pin[0]), "entry_skive_angle_deg", None)
        with pytest.raises(FixationPinStepError):
            fixation_pin_diagnostics(qc)


@pytest.mark.parametrize("theta", [1e-6, 1e-4, 1e-2, 0.1, 0.7, math.pi / 2])
@pytest.mark.parametrize("gap", [-1e-6, -1e-7, 0.0, 1e-7])
def test_19_midshaft_skew_contacts_and_separation(theta, gap):
    mesh = _make_closed_box(-20, 20, 0, 20, -20, 20)
    u = np.array([0.0, math.cos(theta), math.sin(theta)])
    start = np.array([2.0 + gap, 10.0, 0.0]) - 4 * u
    p = _audit_pin(z=0.0, depth=18.0)
    imp = PlannedImplantObstacleSpec("I", tuple(start), tuple(start + 12 * u), 1.0, 1.0)
    qc = _audit_qc([p], mesh, [imp])
    assert qc.per_pin[0].implant_collision is (gap <= 0.0)
    assert qc.min_implant_clearance_mm == pytest.approx(max(0.0, gap), abs=1e-12)
    assert qc.passed is (gap > 0.0)
    assert fixation_pin_diagnostics(qc)["status"] == qc.status
    second = FixationPinSpec("Q", tuple(start), tuple(u), 1, 0, 12)
    pair = _audit_qc([p, second], mesh)
    assert pair.pairwise[0].collision is (gap <= 0.0)
    assert fixation_pin_diagnostics(pair)["pairwise"][0]["collision"] is (gap <= 0.0)


@pytest.mark.parametrize(("a", "b"), [
    ("PIN_1", "pin_1"), ("Chốt_1", "chốt_1"), ("PIN-1", "PIN‐1"), ("PIN-1", "PIN–1"),
    ("PIN-1", "PIN−1"), ("PIN_1", "ＰＩＮ_１"), ("PIN_1", "PIN_¹"), ("fix_1", "ﬁx_1"),
    ("pin_g1", "pin_ɡ1"), ("PİN_1", "pin_1"),
])
def test_20_duplicate_keys_with_strict_guard(a, b):
    from ImplantVNLib.logic.fixation_pin_step import _norm_key

    assert pin_mod._norm_id_key(a) == pin_mod._norm_id_key(b) == _norm_key(a) == _norm_key(b)
    if "１" in b:
        with pytest.raises(FixationPinError):
            _audit_pin(b)
    with pytest.raises(FixationPinError):
        _audit_qc([_audit_pin(a), _audit_pin(b)])
    with pytest.raises(FixationPinError):
        FixationPinPairMeasurement(a, b, 1.0, False, 5.0)


def test_21_sliver_and_zero_arc_fail_closed(monkeypatch):
    v, f = _make_closed_box(-30, 30, 0, 10, -14, 2)
    v = np.vstack((v, (0, 0, -14 + 1e-5)))
    f = np.vstack((np.delete(f, 4, axis=0), [[0, 1, 8], [1, 5, 8], [5, 0, 8]]))
    for seed in range(1, 21):
        r, t = _random_se3(seed, 5000.0)
        qc = _audit_qc([_audit_pin()], (_se3_pts(r, t, v), f))
        assert qc.failure_reasons == ("MESH_TOPOLOGY_INVALID",)
    for end in (0.0, 1e-9):
        with pytest.raises(FixationPinError, match="DEGENERATE_POLYLINE"):
            VitalPolylineObstacleSpec("V", "ian_canal", ((0, 0, 0), (0, 0, 0), (0, 0, end)), 1.5)
    vital = VitalPolylineObstacleSpec("V", "ian_canal", ((0, 0, 0), (0, 0, 0), (0, 0, 2e-9)), 1.5)
    qc = _audit_qc([_audit_pin()], vitals=[vital])
    monkeypatch.setitem(vars(vital), "points_lps", ((0.0, 0.0, 0.0),) * 3)
    monkeypatch.setattr(FixationPinQC, "validate", lambda self: None)
    with pytest.raises(FixationPinStepError, match="DEGENERATE_POLYLINE"):
        fixation_pin_diagnostics(qc)


def test_22_localized_lateral_breach_between_entry_and_tip():
    # The top face dips to z=0.5 only at the middle of the engaged segment.
    v, f = _make_closed_box(-20, 20, 0, 10, -10, 2)
    v = np.vstack((v, (0, 4, 0.5)))
    f = np.vstack((np.delete(f, [2, 3], axis=0), [[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]))
    for radius, expected in ((0.49, 8.0), (0.51, 0.0)):
        qc = _audit_qc([_audit_pin(z=0.0, radius=radius)], (v, f))
        assert qc.min_bone_engagement_mm == pytest.approx(expected)
        assert qc.passed is (expected > 0.0)


def test_23_duplicate_obstacles_and_diagnostic_mirror(monkeypatch):
    def implant(name):
        return PlannedImplantObstacleSpec(name, (15, 0, 0), (15, 8, 0), 1, 1)

    def vital(name):
        return VitalPolylineObstacleSpec(name, "ian_canal", ((15, 0, 0), (15, 8, 0)), 1)

    for field, make, key in (("implants", implant, "site_id"), ("vitals", vital, "structure_id")):
        with pytest.raises(FixationPinError, match="DUPLICATE"):
            _audit_qc([_audit_pin()], **{field: [make("ABC-1"), make("abc–1")]})
        other = make("XYZ-1")
        qc = _audit_qc([_audit_pin()], **{field: [make("ABC-1"), other]})
        with monkeypatch.context() as mp:
            mp.setattr(FixationPinQC, "validate", lambda self: None)
            mp.setitem(vars(other), key, "abc–1")
            with pytest.raises(FixationPinStepError, match="DUPLICATE"):
                fixation_pin_diagnostics(qc)


# =============================================================================
# 13. R3 Regressions — Curved & float32 Bone Collars, Sloped Lingual Monotonicity,
#     and Skew Tapered-Frustum Interior Collisions (AUDIT_V2145R P1-1 & P1-2)
# =============================================================================


def _make_uv_sphere(radius: float = 25.0, n_theta: int = 64, n_phi: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented UV sphere matching vtkSphereSource(Radius, ThetaResolution, PhiResolution)."""
    verts: List[Tuple[float, float, float]] = [(0.0, 0.0, radius), (0.0, 0.0, -radius)]
    n_rings = n_phi - 2
    for i in range(1, n_phi - 1):
        phi = math.pi * i / (n_phi - 1)
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            verts.append((radius * sp * math.cos(th), radius * sp * math.sin(th), radius * cp))

    faces: List[Tuple[int, int, int]] = []
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        faces.append((0, 2 + j, 2 + jn))
        last_base = 2 + (n_rings - 1) * n_theta
        faces.append((1, last_base + jn, last_base + j))
    for r_i in range(n_rings - 1):
        b0 = 2 + r_i * n_theta
        b1 = 2 + (r_i + 1) * n_theta
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            faces.append((b0 + j, b1 + j, b1 + jn))
            faces.append((b0 + j, b1 + jn, b0 + jn))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_closed_cylinder_z(
    radius: float = 25.0, z0: float = -20.0, z1: float = 20.0, n_theta: int = 360
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented cylinder along Z (0.436 mm facets at R=25, n_theta=360)."""
    verts: List[Tuple[float, float, float]] = [(0.0, 0.0, z0), (0.0, 0.0, z1)]
    for z in (z0, z1):
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            verts.append((radius * math.cos(th), radius * math.sin(th), z))
    faces: List[Tuple[int, int, int]] = []
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        b0, b1 = 2 + j, 2 + jn
        t0, t1 = 2 + n_theta + j, 2 + n_theta + jn
        faces.append((0, b1, b0))
        faces.append((1, t0, t1))
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_24_curved_sphere_and_fine_cylinder_bone_meshes_pass_at_low_skive() -> None:
    th = _base_thresholds(
        min_pin_count=1,
        min_bone_engagement_mm=6.0,
        max_lingual_protrusion_mm=1.0,
        max_entry_skive_angle_deg=45.0,
        min_pin_spread_span_mm=0.0,
    )
    pin_vtk = FixationPinSpec("P_VTK", (0.0, -27.0, 0.5), (0.0, 1.0, 0.0), 0.75, 2.0, 10.0, 0.0)

    # (a) 64x64 R=25 mm sphere (50 mm solid diameter, skive ~ 2.81 deg) in float64 & float32
    vs64, fs = _make_uv_sphere(25.0, 64, 64)
    for v_mesh in (vs64, vs64.astype(np.float32)):
        qc_s = evaluate_fixation_pin_qc([pin_vtk], bone_vertices_lps=v_mesh, bone_faces=fs, thresholds=th)
        assert qc_s.status == "PASS" and qc_s.passed is True and qc_s.failure_reasons == ()
        assert qc_s.min_bone_engagement_mm == pytest.approx(9.9458587, abs=2e-3)
        assert qc_s.max_lingual_protrusion_mm == 0.0
        assert qc_s.max_entry_skive_angle_deg is not None and 1.0 < qc_s.max_entry_skive_angle_deg < 4.0
        assert fixation_pin_diagnostics(qc_s, case_tag="curved_sphere")["status"] == "PASS"

    # (b) 0.44 mm-facet R=25 mm cylinder at 0 deg and ~2.3 deg skive in float64 & float32 + SE(3) 1000 mm
    vc64, fc = _make_closed_cylinder_z(25.0, -20.0, 20.0, 360)
    for x_off in (0.0, 1.0):
        exp_eng = 10.0 - (25.0 - math.sqrt(25.0 * 25.0 - (x_off + 0.75) ** 2))
        pin_c = FixationPinSpec("P_CYL", (x_off, -27.0, 0.5), (0.0, 1.0, 0.0), 0.75, 2.0, 10.0, 0.0)
        for v_mesh in (vc64, vc64.astype(np.float32)):
            qc_c = evaluate_fixation_pin_qc([pin_c], bone_vertices_lps=v_mesh, bone_faces=fc, thresholds=th)
            assert qc_c.status == "PASS" and qc_c.failure_reasons == ()
            assert qc_c.min_bone_engagement_mm == pytest.approx(exp_eng, abs=2e-3)
            assert qc_c.max_lingual_protrusion_mm == 0.0
        rot, trans = _random_se3(2401, 1000.0)
        pin_c_se3 = FixationPinSpec(
            "P_CYL", _se3_pt(rot, trans, pin_c.entry_point_lps), _se3_vec(rot, pin_c.axis_entry_to_tip_lps),
            0.75, 2.0, 10.0, 0.0,
        )
        qc_c_se3 = evaluate_fixation_pin_qc(
            [pin_c_se3], bone_vertices_lps=_se3_pts(rot, trans, vc64), bone_faces=fc, thresholds=th,
        )
        assert qc_c_se3.status == "PASS"
        assert qc_c_se3.min_bone_engagement_mm == pytest.approx(exp_eng, abs=2e-3)

    # (c) When running inside PythonSlicer (vtk available), also verify live vtkSphereSource directly
    try:
        import vtk  # type: ignore[import-not-found]
        from vtk.util.numpy_support import vtk_to_numpy  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        vtk = None
    if vtk is not None:
        src = vtk.vtkSphereSource()
        src.SetRadius(25.0)
        src.SetThetaResolution(64)
        src.SetPhiResolution(64)
        src.Update()
        tf = vtk.vtkTriangleFilter()
        tf.SetInputData(src.GetOutput())
        tf.Update()
        pd = tf.GetOutput()
        v_vtk = vtk_to_numpy(pd.GetPoints().GetData())
        f_vtk = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        assert v_vtk.dtype == np.float32
        qc_vtk = evaluate_fixation_pin_qc([pin_vtk], bone_vertices_lps=v_vtk, bone_faces=f_vtk, thresholds=th)
        assert qc_vtk.status == "PASS" and qc_vtk.failure_reasons == ()
        assert qc_vtk.min_bone_engagement_mm == pytest.approx(9.9458587, abs=2e-3)
        assert qc_vtk.max_entry_skive_angle_deg == pytest.approx(2.8124939, abs=1e-4)
        assert fixation_pin_diagnostics(qc_vtk, case_tag="vtk_sphere")["status"] == "PASS"


def test_25_vtk_float32_rotated_flat_box_oblique_pins_pass() -> None:
    vb, fb = _make_closed_box(-20.0, 20.0, 0.0, 10.0, -10.0, 2.0)
    th = _base_thresholds(
        min_pin_count=1,
        min_bone_engagement_mm=6.0,
        max_lingual_protrusion_mm=1.0,
        max_entry_skive_angle_deg=45.0,
        min_pin_spread_span_mm=0.0,
    )
    a15 = math.radians(15.0)
    p0_local = (-2.0 * math.sin(a15), -2.0 * math.cos(a15), -4.0)
    u_local = (math.sin(a15), math.cos(a15), 0.0)
    exp_eng = 7.0 - 0.75 * math.tan(a15)

    for seed in (7, 11, 19, 23, 31):
        rot, trans = _random_se3(seed, 50.0)
        vb_f64 = _se3_pts(rot, trans, vb)
        vb_f32 = vb_f64.astype(np.float32)
        pin = FixationPinSpec("P_F32", _se3_pt(rot, trans, p0_local), _se3_vec(rot, u_local), 0.75, 2.0, 7.0, 0.0)

        qc64 = evaluate_fixation_pin_qc([pin], bone_vertices_lps=vb_f64, bone_faces=fb, thresholds=th)
        qc32 = evaluate_fixation_pin_qc([pin], bone_vertices_lps=vb_f32, bone_faces=fb, thresholds=th)
        assert qc64.status == "PASS" and qc32.status == "PASS"
        assert qc64.min_bone_engagement_mm == pytest.approx(exp_eng, abs=1e-11)
        assert qc32.min_bone_engagement_mm == pytest.approx(exp_eng, abs=1e-4)
        assert qc32.max_lingual_protrusion_mm == pytest.approx(0.0, abs=1e-5)
        assert qc32.max_entry_skive_angle_deg == pytest.approx(15.0, abs=1e-2)
        assert fixation_pin_diagnostics(qc32, case_tag="f32_box")["status"] == "PASS"


def test_26_sloped_lingual_cortex_purchase_and_protrusion_are_monotone() -> None:
    v_sl = np.array(
        [
            [-10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [10.0, 15.0, -10.0], [-10.0, 5.0, -10.0],
            [-10.0, 0.0, 10.0], [10.0, 0.0, 10.0], [10.0, 15.0, 10.0], [-10.0, 5.0, 10.0],
        ],
        dtype=np.float64,
    )
    _, f_sl = _make_closed_box(-10.0, 10.0, 0.0, 10.0, -10.0, 10.0)
    th = _base_thresholds(
        min_pin_count=1,
        min_bone_engagement_mm=6.0,
        max_lingual_protrusion_mm=0.25,
        max_entry_skive_angle_deg=45.0,
        min_pin_spread_span_mm=0.0,
    )

    depths = (7.0, 8.5, 9.5, 9.8, 10.0, 10.05, 10.5)
    prev_eng = -1.0
    prev_protr = -1.0
    seen_overpenetration = False
    for depth in depths:
        pin = FixationPinSpec("P_SL", (0.0, -2.0, 0.0), (0.0, 1.0, 0.0), 1.0, 2.0, depth, 0.0)
        qc = evaluate_fixation_pin_qc([pin], bone_vertices_lps=v_sl, bone_faces=f_sl, thresholds=th)
        exp_eng = min(depth, 9.5)
        exp_protr = max(0.0, depth - 9.5)
        assert qc.min_bone_engagement_mm == pytest.approx(exp_eng, abs=1e-12)
        assert qc.max_lingual_protrusion_mm == pytest.approx(exp_protr, abs=1e-12)
        assert qc.min_bone_engagement_mm >= prev_eng - 1e-13
        assert qc.max_lingual_protrusion_mm >= prev_protr - 1e-13
        prev_eng = qc.min_bone_engagement_mm
        prev_protr = qc.max_lingual_protrusion_mm
        if exp_protr > 0.25:
            seen_overpenetration = True
        if seen_overpenetration:
            assert qc.status == "FAIL" and qc.failure_reasons == ("LINGUAL_CORTEX_OVERPENETRATION",)
        else:
            assert qc.status == "PASS" and qc.failure_reasons == ()
        assert fixation_pin_diagnostics(qc, case_tag="sloped_lingual")["status"] == qc.status

        rot, trans = _random_se3(2600 + int(round(depth * 100)), 1000.0)
        pin_r = FixationPinSpec(
            "P_SL", _se3_pt(rot, trans, pin.entry_point_lps), _se3_vec(rot, pin.axis_entry_to_tip_lps),
            1.0, 2.0, depth, 0.0,
        )
        qc_r = evaluate_fixation_pin_qc(
            [pin_r], bone_vertices_lps=_se3_pts(rot, trans, v_sl), bone_faces=f_sl, thresholds=th,
        )
        assert qc_r.status == qc.status
        assert qc_r.min_bone_engagement_mm == pytest.approx(exp_eng, abs=1e-11)
        assert qc_r.max_lingual_protrusion_mm == pytest.approx(exp_protr, abs=1e-11)


def test_27_skew_tapered_frustum_interior_collision_and_analytic_clearance() -> None:
    mesh = _make_closed_box(-30.0, 30.0, 0.0, 60.0, -30.0, 30.0)

    # (a) Exact AUDIT_V2145R P1-2 reproducer (-8.315e-8 mm interior penetration)
    theta0 = 0.018
    u2_0 = np.array([0.0, math.cos(theta0), math.sin(theta0)], dtype=np.float64)
    p2_0 = np.array([0.733614680019, 35.0, 0.0], dtype=np.float64) - 34.0 * u2_0
    pin_tap = FixationPinSpec("P_TAP", (0.0, -2.0, 0.0), (0.0, 1.0, 0.0), 0.30, 2.0, 50.0, 0.0)
    imp_tap = PlannedImplantObstacleSpec("IMP_TAP", tuple(p2_0), tuple(p2_0 + 35.0 * u2_0), 0.65, 0.30)
    qc_tap = _audit_qc([pin_tap], mesh, [imp_tap], min_implant_clearance_mm=0.0)
    assert qc_tap.status == "FAIL" and qc_tap.passed is False
    assert qc_tap.per_pin[0].implant_collision is True
    assert qc_tap.min_implant_clearance_mm == 0.0
    assert qc_tap.failure_reasons == ("IMPLANT_CLEARANCE_VIOLATION",)
    diag_tap = fixation_pin_diagnostics(qc_tap, case_tag="tapered_skew")
    assert diag_tap["status"] == "FAIL" and diag_tap["per_pin"][0]["implant_collision"] is True
    assert diag_tap["metrics"]["min_implant_clearance_mm"] == 0.0

    # (b) Analytic interior skew tapered-frustum sweep (interior contact station t* in (0, 34), both taper directions)
    alpha = (0.65 - 0.30) / 35.0
    inv_cone = 1.0 / math.sqrt(1.0 + alpha * alpha)
    for theta in (0.017, 0.018, 0.03, 0.05, 0.25, 0.9):
        u2 = np.array([0.0, math.cos(theta), math.sin(theta)], dtype=np.float64)
        sin_psi = alpha * inv_cone / math.sin(theta)
        cos_psi = math.sqrt(1.0 - sin_psi * sin_psi)
        x_contact = (0.30 + (0.65 - 34.0 * alpha) * inv_cone) / cos_psi
        for signed_gap in (-1e-6, -8.315e-8, 0.0, 1e-7, 1e-5):
            x0 = x_contact + signed_gap / cos_psi
            p2 = np.array([x0, 35.0, 0.0], dtype=np.float64) - 34.0 * u2
            for imp in (
                PlannedImplantObstacleSpec("IMP_FWD", tuple(p2), tuple(p2 + 35.0 * u2), 0.65, 0.30),
                PlannedImplantObstacleSpec("IMP_REV", tuple(p2 + 35.0 * u2), tuple(p2), 0.30, 0.65),
            ):
                qc = _audit_qc([pin_tap], mesh, [imp], min_implant_clearance_mm=0.0)
                expect_col = signed_gap <= 0.0
                assert qc.per_pin[0].implant_collision is expect_col
                assert qc.passed is (not expect_col)
                assert qc.min_implant_clearance_mm == pytest.approx(max(0.0, signed_gap), abs=1e-12)
                assert fixation_pin_diagnostics(qc)["status"] == qc.status

    # (c) SE(3) 1000 mm invariance on the -8.315e-8 mm tapered skew collision
    for seed in range(1, 9):
        rot, trans = _random_se3(2700 + seed, 1000.0)
        pin_r = FixationPinSpec(
            "P_TAP", _se3_pt(rot, trans, pin_tap.entry_point_lps), _se3_vec(rot, pin_tap.axis_entry_to_tip_lps),
            0.30, 2.0, 50.0, 0.0,
        )
        imp_r = PlannedImplantObstacleSpec(
            "IMP_TAP", _se3_pt(rot, trans, imp_tap.coronal_center_lps),
            _se3_pt(rot, trans, imp_tap.apical_center_lps), 0.65, 0.30,
        )
        qc_r = _audit_qc([pin_r], (_se3_pts(rot, trans, mesh[0]), mesh[1]), [imp_r], min_implant_clearance_mm=0.0)
        assert qc_r.status == "FAIL" and qc_r.per_pin[0].implant_collision is True
        assert qc_r.min_implant_clearance_mm == 0.0
        assert fixation_pin_diagnostics(qc_r)["status"] == "FAIL"
