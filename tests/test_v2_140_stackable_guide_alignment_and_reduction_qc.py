"""V2-140 (BSP-M6-06 / BSP-M7-08) — Stackable Full-Arch Bone-Reduction & Implant Guide
Multi-Piece Registration Alignment, Stack-Height & Prosthetic Conversion Clearance QC Test Suite.

Covers:
1. Analytical 3-pin equilateral & 4-pin All-on-X stackable assembly PASS (vertical_pin,
   magnet_socket, dovetail_slot couplings; exact 2D convex-hull tripod area & span including
   interior non-extremal pins; exact SO(3) Kabsch RMS = 0.0; mandibular +Z & maxillary -Z
   signed bone-reduction plane clearances and prosthetic conversion space).
2. Misaligned carrier pin FAIL (ANCHOR_MISMATCH_EXCEEDED: exact max |base_i - carrier_i| and
   analytical SO(3) Kabsch RMS; pure rigid carrier translation with kabsch_rms_mm = 0.0).
3. Non-parallel binding indexing pins 12 deg FAIL (ANCHOR_AXIS_DIVERGENCE_EXCEEDED) + 180 deg
   antiparallel insertion-axis cancellation fallback safety.
4. Collinear pins area = 0.0 FAIL (ANCHOR_TRIPOD_AREA_INSUFFICIENT), clustered pins short-span
   FAIL (ANCHOR_TRIPOD_SPAN_INSUFFICIENT), and 0/1/2/<min_indexing_anchors fail-closed
   (INSUFFICIENT_INDEXING_ANCHORS with None undefined metrics, never 0.0 / safe).
5. Mirrored carrier IMPROPER_REFLECTION_DETECTED FAIL across 3-pin coplanar (x -> -x),
   4-pin coplanar (y -> -y & pin swap), and 4-pin 3D non-coplanar (x -> -x & z -> -z) setups.
6. Implant platform protruding above bone-reduction cut FAIL (BONE_REDUCTION_CLEARANCE_VIOLATION,
   negative clearance) and shallow subcrestal clearance FAIL.
7. Total assembled stack height & inter-tier contact seating gap FAIL (STACK_HEIGHT_EXCEEDED,
   INTER_TIER_SEATING_GAP_EXCEEDED).
8. 16x SE(3) 1000 mm invariance (< 1e-11) + scale-aware ULP boundary consistency
   (1e-9 * max(1.0, abs(thr))) across PASS, multi-reason FAIL, and mirrored carrier FAIL.
9. 1e200 & 1e-320 direction norm safety, NFC vs NFD duplicate anchor_id rejection, and strict
   numeric/container/overflow hardening (NaN/Inf/10**400/bool/EvilFloat/EvilInt/EvilList/1e308).
10. Tamper-proof & monkeypatch-proof diagnostics (forged PASS, metric nudge, reflection masking,
    EvilStr values & __dict__ keys, @property subclass & class descriptor injection, monkeypatched
    validate & phi_f06_guard).
11. Zero-echo PHI / DICOM / F06 / homoglyph / path / digit-run rejection + clean ASCII & UTF-8
    Vietnamese allowlist across all identifiers & diagnostics payload.
12. ReviewGraph immutability & chairside safety invariants (ESTIMATED / draft_ai /
    requires_doctor_confirmation=True / phi_free=True / allow_nan=False JSON).
13. Real anonymized BlueSky demo bundles smoke test (real_lower & real_upper via get_real_bundle).
"""
from __future__ import annotations

from collections import UserList, deque
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, List, Optional, Sequence, Tuple
import unicodedata
import warnings

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

import ivn
import ivn.phi_f06_guard as guard_mod
from ivn.review import Artifact, ReviewError, ReviewGraph
import ivn.stackable_guide_qc as sg_mod
from ivn.stackable_guide_qc import (
    ALLOWED_COUPLING_KINDS,
    BoneReductionPlaneSpec,
    IndexingAnchorSpec,
    STACKABLE_GUIDE_FAILURE_REASONS,
    StackableGuideAssemblyQC,
    StackableGuideError,
    StackableGuideThresholds,
    evaluate_stackable_guide_assembly_qc,
)

try:
    from ImplantVNLib.logic.stackable_guide_step import (
        StackableGuideStepError,
        stackable_guide_assembly_diagnostics,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "pydicom":
        raise
    import importlib.util as _ilu

    _step_path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "stackable_guide_step.py"
    _step_spec = _ilu.spec_from_file_location("stackable_guide_step_standalone", _step_path)
    assert _step_spec is not None and _step_spec.loader is not None
    _step_mod = _ilu.module_from_spec(_step_spec)
    _step_spec.loader.exec_module(_step_mod)
    StackableGuideStepError = _step_mod.StackableGuideStepError
    stackable_guide_assembly_diagnostics = _step_mod.stackable_guide_assembly_diagnostics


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


def _random_se3(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    rot = q * d
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] = -rot[:, 0]
    t_dir = rng.standard_normal(3)
    t_dir /= np.linalg.norm(t_dir)
    return rot, t_dir * float(t_norm)


def _apply_se3_point(rot: np.ndarray, trans: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(pt, dtype=np.float64) + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def _apply_se3_vec(rot: np.ndarray, vec: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = rot @ np.asarray(vec, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _transform_anchors_se3(
    anchors: Sequence[IndexingAnchorSpec],
    rot: np.ndarray,
    trans: np.ndarray,
) -> List[IndexingAnchorSpec]:
    return [
        IndexingAnchorSpec(
            anchor_id=a.anchor_id,
            base_point_lps=_apply_se3_point(rot, trans, a.base_point_lps),
            carrier_point_lps=_apply_se3_point(rot, trans, a.carrier_point_lps),
            axis_lps=_apply_se3_vec(rot, a.axis_lps),
            nominal_radius_mm=a.nominal_radius_mm,
            coupling_kind=a.coupling_kind,
        )
        for a in anchors
    ]


def _transform_plane_se3(
    plane: BoneReductionPlaneSpec,
    rot: np.ndarray,
    trans: np.ndarray,
) -> BoneReductionPlaneSpec:
    return BoneReductionPlaneSpec(
        plane_point_lps=_apply_se3_point(rot, trans, plane.plane_point_lps),
        occlusal_normal_lps=_apply_se3_vec(rot, plane.occlusal_normal_lps),
        target_restorative_space_mm=plane.target_restorative_space_mm,
    )


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        try:
            if (cand / "real_lower" / "manifest.json").is_file() and (
                cand / "real_upper" / "manifest.json"
            ).is_file():
                return cand
        except OSError:
            continue
    return None


def _base_thresholds(**overrides: Any) -> StackableGuideThresholds:
    kw: dict[str, Any] = {
        "min_indexing_anchors": 3,
        "max_anchor_position_mismatch_mm": 0.15,
        "max_anchor_axis_divergence_deg": 2.0,
        "min_anchor_tripod_span_mm": 25.0,
        "min_anchor_tripod_area_mm2": 250.0,
        "min_reduction_plane_clearance_mm": 1.0,
        "max_total_stack_height_mm": 22.0,
        "max_seating_gap_mm": 0.10,
    }
    kw.update(overrides)
    return StackableGuideThresholds(**kw)


def _base_plane(**overrides: Any) -> BoneReductionPlaneSpec:
    kw: dict[str, Any] = {
        "plane_point_lps": (0.0, 0.0, 10.0),
        "occlusal_normal_lps": (0.0, 0.0, 1.0),
        "target_restorative_space_mm": 15.0,
    }
    kw.update(overrides)
    return BoneReductionPlaneSpec(**kw)


def _equilateral_3pin_anchors(side_mm: float = 30.0, z_mm: float = 5.0) -> List[IndexingAnchorSpec]:
    h = 0.5 * math.sqrt(3.0) * side_mm
    pts = [
        (-0.5 * side_mm, -h / 3.0, z_mm),
        (0.5 * side_mm, -h / 3.0, z_mm),
        (0.0, 2.0 * h / 3.0, z_mm),
    ]
    kinds = ("vertical_pin", "magnet_socket", "dovetail_slot")
    return [
        IndexingAnchorSpec(
            anchor_id=f"ANC_{idx + 1}",
            base_point_lps=pt,
            carrier_point_lps=pt,
            axis_lps=(0.0, 0.0, 1.0),
            nominal_radius_mm=1.5,
            coupling_kind=kinds[idx],
        )
        for idx, pt in enumerate(pts)
    ]


def _allon4_4pin_anchors() -> List[IndexingAnchorSpec]:
    pts = [
        (-20.0, -12.5, 4.0),
        (20.0, -12.5, 4.5),
        (20.0, 12.5, 5.2),
        (-20.0, 12.5, 4.8),
    ]
    kinds = ("vertical_pin", "vertical_pin", "magnet_socket", "dovetail_slot")
    return [
        IndexingAnchorSpec(
            anchor_id=f"PIN_{idx + 1}",
            base_point_lps=pt,
            carrier_point_lps=pt,
            axis_lps=(0.0, 0.0, 1.0),
            nominal_radius_mm=1.6,
            coupling_kind=kinds[idx],
        )
        for idx, pt in enumerate(pts)
    ]


def _default_platforms() -> List[Tuple[float, float, float]]:
    # 4 All-on-4 implant platforms sitting 1.5..2.5 mm subcrestal below z=10.0 reduction cut
    return [
        (-16.0, -8.0, 8.5),
        (-6.0, 6.0, 8.0),
        (6.0, 6.0, 8.2),
        (16.0, -8.0, 7.5),
    ]


# =============================================================================
# 1. Worktree Hygiene & Analytical 3-Pin / 4-Pin Stackable Assembly PASS
# =============================================================================


def test_01_worktree_hygiene_and_analytical_3pin_4pin_stackable_assembly_pass() -> None:
    # Verify imports resolve strictly inside this V2-140 worktree
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    assert Path(sg_mod.__file__).resolve() == (_REPO_ROOT / "ivn" / "stackable_guide_qc.py").resolve()

    # (a) Exact 3-pin equilateral triangle (side = 30.0 mm -> span = 30.0 mm, area = 225 * sqrt(3))
    anchors_3 = _equilateral_3pin_anchors(side_mm=30.0, z_mm=5.0)
    plane_lower = _base_plane(plane_point_lps=(0.0, 0.0, 10.0), occlusal_normal_lps=(0.0, 0.0, 1.0))
    platforms_lower = _default_platforms()  # min clearance = 10.0 - 8.5 = 1.5 mm
    th_3 = _base_thresholds(min_indexing_anchors=3)

    qc3 = evaluate_stackable_guide_assembly_qc(
        anchors_3,
        reduction_plane=plane_lower,
        implant_platforms_lps=platforms_lower,
        total_stack_height_mm=18.5,
        inter_tier_seating_gap_mm=0.04,
        thresholds=th_3,
        assembly_id="STK-LOWER-3PIN",
    )
    assert qc3.status == "PASS" and qc3.passed is True and qc3.failure_reasons == ()
    assert qc3.n_anchors == 3 and qc3.n_implant_platforms == 4
    assert qc3.max_anchor_position_mismatch_mm == 0.0
    assert qc3.per_anchor_position_mismatch_mm == (0.0, 0.0, 0.0)
    assert qc3.kabsch_rms_mm == pytest.approx(0.0, abs=1e-15)
    assert qc3.improper_reflection_detected is False
    assert qc3.max_anchor_axis_divergence_deg == 0.0
    assert qc3.anchor_tripod_span_mm == pytest.approx(30.0, abs=1e-13)
    assert qc3.anchor_tripod_area_mm2 == pytest.approx(225.0 * math.sqrt(3.0), abs=1e-11)
    assert qc3.per_platform_reduction_clearance_mm == pytest.approx((1.5, 2.0, 1.8, 2.5), abs=1e-14)
    assert qc3.min_reduction_plane_clearance_mm == pytest.approx(1.5, abs=1e-14)
    assert qc3.min_prosthetic_conversion_space_mm == pytest.approx(16.5, abs=1e-14)

    # (b) Exact 4-pin 40x25 mm All-on-4 rectangle + 5th interior magnet pin (convex hull ignores interior pin)
    # on a MAXILLARY arch (occlusal_normal_lps = (0, 0, -1), platforms superior at z > plane_z)!
    anchors_4 = _allon4_4pin_anchors()
    anchors_5 = list(anchors_4) + [
        IndexingAnchorSpec(
            anchor_id="PIN_CENTER_MAG",
            base_point_lps=(0.0, 0.0, 4.6),
            carrier_point_lps=(0.0, 0.0, 4.6),
            axis_lps=(0.0, 0.0, -1.0),
            nominal_radius_mm=2.0,
            coupling_kind="magnet_socket",
        )
    ]
    # Align all 5 anchor axes to maxillary apical insertion (0, 0, -1)
    anchors_5_max = [
        IndexingAnchorSpec(
            a.anchor_id, a.base_point_lps, a.carrier_point_lps, (0.0, 0.0, -1.0), a.nominal_radius_mm, a.coupling_kind
        )
        for a in anchors_5
    ]
    plane_upper = BoneReductionPlaneSpec(
        plane_point_lps=(0.0, 0.0, 20.0),
        occlusal_normal_lps=(0.0, 0.0, -1.0),
        target_restorative_space_mm=14.0,
    )
    # Superior to z=20.0 means safely embedded in reduced maxilla (clearance = z - 20.0 > 0)
    platforms_upper = np.array(
        [
            [-15.0, -6.0, 21.2],
            [-5.0, 7.0, 22.0],
            [5.0, 7.0, 21.8],
            [15.0, -6.0, 22.5],
        ],
        dtype=np.float64,
    )
    qc5 = evaluate_stackable_guide_assembly_qc(
        anchors_5_max,
        reduction_plane=plane_upper,
        implant_platforms_lps=platforms_upper,
        total_stack_height_mm=19.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(min_indexing_anchors=4, min_anchor_tripod_area_mm2=900.0),
        assembly_id="STK-UPPER-4PIN",
    )
    assert qc5.status == "PASS" and qc5.passed is True and qc5.failure_reasons == ()
    assert qc5.n_anchors == 5
    assert qc5.shared_insertion_axis_lps == (0.0, 0.0, -1.0)
    assert qc5.anchor_tripod_span_mm == pytest.approx(math.hypot(40.0, 25.0), abs=1e-13)
    assert qc5.anchor_tripod_area_mm2 == pytest.approx(40.0 * 25.0, abs=1e-11)
    assert qc5.min_reduction_plane_clearance_mm == pytest.approx(1.2, abs=1e-14)
    assert qc5.min_prosthetic_conversion_space_mm == pytest.approx(15.2, abs=1e-14)


# =============================================================================
# 2. Misaligned Carrier Pin & Non-Parallel Binding Pins (12 deg) FAIL
# =============================================================================


def test_02_misaligned_carrier_pin_and_rigid_carrier_shift_fail() -> None:
    anchors = _allon4_4pin_anchors()
    # Perturb Pin 3 carrier socket by (0.30, 0.40, 0.0) -> exact 0.50 mm mismatch at Pin 3
    p3 = anchors[2].base_point_lps
    anchors[2] = IndexingAnchorSpec(
        anchor_id=anchors[2].anchor_id,
        base_point_lps=p3,
        carrier_point_lps=(p3[0] + 0.30, p3[1] + 0.40, p3[2]),
        axis_lps=anchors[2].axis_lps,
        nominal_radius_mm=anchors[2].nominal_radius_mm,
        coupling_kind=anchors[2].coupling_kind,
    )
    qc = evaluate_stackable_guide_assembly_qc(
        anchors,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(max_anchor_position_mismatch_mm=0.15),
    )
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.failure_reasons == ("ANCHOR_MISMATCH_EXCEEDED",)
    assert qc.per_anchor_position_mismatch_mm == pytest.approx((0.0, 0.0, 0.50, 0.0), abs=1e-14)
    assert qc.max_anchor_position_mismatch_mm == pytest.approx(0.50, abs=1e-14)
    assert qc.kabsch_rms_mm is not None and 0.0 < qc.kabsch_rms_mm < 0.50
    assert qc.improper_reflection_detected is False

    # Pure rigid carrier shift by +0.40 mm in X: kabsch_rms_mm == 0.0 while pairwise mismatch == 0.40 mm -> FAIL!
    shifted_anchors = [
        IndexingAnchorSpec(
            a.anchor_id,
            a.base_point_lps,
            (a.base_point_lps[0] + 0.40, a.base_point_lps[1], a.base_point_lps[2]),
            a.axis_lps,
            a.nominal_radius_mm,
            a.coupling_kind,
        )
        for a in _equilateral_3pin_anchors()
    ]
    qc_shift = evaluate_stackable_guide_assembly_qc(
        shifted_anchors,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(max_anchor_position_mismatch_mm=0.15),
    )
    assert qc_shift.status == "FAIL"
    assert qc_shift.failure_reasons == ("ANCHOR_MISMATCH_EXCEEDED",)
    assert qc_shift.max_anchor_position_mismatch_mm == pytest.approx(0.40, abs=1e-14)
    assert qc_shift.kabsch_rms_mm == pytest.approx(0.0, abs=1e-14)


def test_03_non_parallel_binding_pins_12_deg_and_antiparallel_fail() -> None:
    anchors = _equilateral_3pin_anchors(side_mm=32.0)
    # Tilt Pin 2 axis by exact 12.0 deg -> mechanically binds during vertical carrier seating
    rad_12 = math.radians(12.0)
    anchors[1] = IndexingAnchorSpec(
        anchor_id=anchors[1].anchor_id,
        base_point_lps=anchors[1].base_point_lps,
        carrier_point_lps=anchors[1].carrier_point_lps,
        axis_lps=(math.sin(rad_12), 0.0, math.cos(rad_12)),
        nominal_radius_mm=anchors[1].nominal_radius_mm,
        coupling_kind="vertical_pin",
    )
    qc = evaluate_stackable_guide_assembly_qc(
        anchors,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(max_anchor_axis_divergence_deg=2.0),
    )
    assert qc.status == "FAIL" and qc.passed is False
    assert qc.failure_reasons == ("ANCHOR_AXIS_DIVERGENCE_EXCEEDED",)
    assert qc.max_anchor_axis_divergence_deg == pytest.approx(12.0, abs=1e-12)

    # Exact 180 deg antiparallel cancellation across 4 pins: sum of axes == (0,0,0) falls back
    # cleanly to occlusal_normal_lps without zero-division and flags 180 deg divergence!
    ap_anchors = _allon4_4pin_anchors()
    for idx in (1, 3):
        ap_anchors[idx] = IndexingAnchorSpec(
            ap_anchors[idx].anchor_id,
            ap_anchors[idx].base_point_lps,
            ap_anchors[idx].carrier_point_lps,
            (0.0, 0.0, -1.0),
            ap_anchors[idx].nominal_radius_mm,
            ap_anchors[idx].coupling_kind,
        )
    qc_ap = evaluate_stackable_guide_assembly_qc(
        ap_anchors,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(max_anchor_axis_divergence_deg=2.0),
    )
    assert qc_ap.status == "FAIL"
    assert "ANCHOR_AXIS_DIVERGENCE_EXCEEDED" in qc_ap.failure_reasons
    assert qc_ap.max_anchor_axis_divergence_deg == pytest.approx(180.0, abs=1e-12)
    assert qc_ap.shared_insertion_axis_lps == (0.0, 0.0, 1.0)


# =============================================================================
# 3. Collinear Pins (area=0), Clustered Pins, & Insufficient Anchor Count FAIL
# =============================================================================


def test_04_collinear_pins_zero_area_clustered_span_and_insufficient_anchors_fail() -> None:
    # (a) 3 collinear pins along X: span = 40.0 mm (>= 25.0), area = 0.0 mm^2 (< 250.0) -> FAIL!
    collinear_anchors = [
        IndexingAnchorSpec("COL_1", (-20.0, 5.0, 4.0), (-20.0, 5.0, 4.0), (0.0, 0.0, 1.0), 1.5),
        IndexingAnchorSpec("COL_2", (0.0, 5.0, 4.0), (0.0, 5.0, 4.0), (0.0, 0.0, 1.0), 1.5),
        IndexingAnchorSpec("COL_3", (20.0, 5.0, 4.0), (20.0, 5.0, 4.0), (0.0, 0.0, 1.0), 1.5),
    ]
    qc_col = evaluate_stackable_guide_assembly_qc(
        collinear_anchors,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(min_anchor_tripod_span_mm=25.0, min_anchor_tripod_area_mm2=250.0),
    )
    assert qc_col.status == "FAIL" and qc_col.passed is False
    assert qc_col.anchor_tripod_span_mm == pytest.approx(40.0, abs=1e-13)
    assert qc_col.anchor_tripod_area_mm2 == 0.0
    assert qc_col.failure_reasons == ("ANCHOR_TRIPOD_AREA_INSUFFICIENT",)

    # (b) 3 clustered pins (equilateral side = 8.0 mm): BOTH span < 25.0 AND area < 250.0 -> FAIL!
    qc_clust = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(side_mm=8.0),
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(min_anchor_tripod_span_mm=25.0, min_anchor_tripod_area_mm2=250.0),
    )
    assert qc_clust.status == "FAIL"
    assert qc_clust.failure_reasons == (
        "ANCHOR_TRIPOD_SPAN_INSUFFICIENT",
        "ANCHOR_TRIPOD_AREA_INSUFFICIENT",
    )

    # (c) 0 anchors, 1 anchor, 2 anchors, and 3 anchors when min_indexing_anchors=4
    qc_0 = evaluate_stackable_guide_assembly_qc(
        [],
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(min_indexing_anchors=3),
    )
    assert qc_0.status == "FAIL" and qc_0.failure_reasons == ("INSUFFICIENT_INDEXING_ANCHORS",)
    assert qc_0.max_anchor_position_mismatch_mm is None
    assert qc_0.kabsch_rms_mm is None
    assert qc_0.max_anchor_axis_divergence_deg is None
    assert qc_0.anchor_tripod_span_mm is None
    assert qc_0.anchor_tripod_area_mm2 is None

    qc_1 = evaluate_stackable_guide_assembly_qc(
        [_equilateral_3pin_anchors()[0]],
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(min_indexing_anchors=3),
    )
    assert qc_1.status == "FAIL" and qc_1.failure_reasons == ("INSUFFICIENT_INDEXING_ANCHORS",)
    assert qc_1.max_anchor_position_mismatch_mm == 0.0
    assert qc_1.max_anchor_axis_divergence_deg is None
    assert qc_1.anchor_tripod_span_mm is None
    assert qc_1.anchor_tripod_area_mm2 is None
    assert qc_1.kabsch_rms_mm is None

    qc_2 = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors()[:2],
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(min_indexing_anchors=2),  # < 3 still fails for tripod!
    )
    assert qc_2.status == "FAIL" and qc_2.failure_reasons == ("INSUFFICIENT_INDEXING_ANCHORS",)
    assert qc_2.anchor_tripod_span_mm == pytest.approx(30.0, abs=1e-13)
    assert qc_2.anchor_tripod_area_mm2 is None
    assert qc_2.kabsch_rms_mm is None

    qc_3_need_4 = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(side_mm=30.0),
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(min_indexing_anchors=4),
    )
    assert qc_3_need_4.status == "FAIL"
    assert qc_3_need_4.failure_reasons == ("INSUFFICIENT_INDEXING_ANCHORS",)
    assert qc_3_need_4.anchor_tripod_area_mm2 == pytest.approx(225.0 * math.sqrt(3.0), abs=1e-11)


# =============================================================================
# 4. Mirrored Carrier IMPROPER_REFLECTION_DETECTED FAIL (2D Coplanar & 3D)
# =============================================================================


def test_05_mirrored_carrier_improper_reflection_detected_coplanar_and_3d_fail() -> None:
    # (a) 3-pin coplanar left-right mirrored carrier (x -> -x):
    # With loose mismatch threshold (100 mm), IMPROPER_REFLECTION_DETECTED is isolated as sole failure;
    # with clinical mismatch threshold (0.15 mm), BOTH mismatch and reflection are reported!
    mirrored_3 = [
        IndexingAnchorSpec(
            a.anchor_id,
            a.base_point_lps,
            (-a.base_point_lps[0], a.base_point_lps[1], a.base_point_lps[2]),
            a.axis_lps,
            a.nominal_radius_mm,
            a.coupling_kind,
        )
        for a in _equilateral_3pin_anchors(side_mm=30.0)
    ]
    qc_mir3_iso = evaluate_stackable_guide_assembly_qc(
        mirrored_3,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(max_anchor_position_mismatch_mm=100.0),
    )
    assert qc_mir3_iso.status == "FAIL" and qc_mir3_iso.passed is False
    assert qc_mir3_iso.improper_reflection_detected is True
    assert qc_mir3_iso.failure_reasons == ("IMPROPER_REFLECTION_DETECTED",)

    qc_mir3_both = evaluate_stackable_guide_assembly_qc(
        mirrored_3,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(max_anchor_position_mismatch_mm=0.15),
    )
    assert qc_mir3_both.failure_reasons == (
        "ANCHOR_MISMATCH_EXCEEDED",
        "IMPROPER_REFLECTION_DETECTED",
    )

    # (b) 4-pin 3D non-coplanar carrier mirrored across Z (vertical mirror z -> 10 - z) AND across X!
    noncoplanar_base = [
        (-20.0, -12.0, 2.0),
        (20.0, -12.0, 7.0),
        (18.0, 14.0, 3.0),
        (-18.0, 14.0, 8.5),
    ]
    for mirror_fn in (
        lambda p: (-p[0], p[1], p[2]),
        lambda p: (p[0], p[1], 10.0 - p[2]),
    ):
        mirrored_4 = [
            IndexingAnchorSpec(
                f"M4_{idx}",
                pt,
                mirror_fn(pt),
                (0.0, 0.0, 1.0),
                1.5,
            )
            for idx, pt in enumerate(noncoplanar_base)
        ]
        qc_mir4 = evaluate_stackable_guide_assembly_qc(
            mirrored_4,
            reduction_plane=_base_plane(),
            implant_platforms_lps=_default_platforms(),
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=_base_thresholds(max_anchor_position_mismatch_mm=100.0),
        )
        assert qc_mir4.status == "FAIL"
        assert qc_mir4.improper_reflection_detected is True
        assert qc_mir4.kabsch_rms_mm is not None and qc_mir4.kabsch_rms_mm > 0.5
        assert qc_mir4.failure_reasons == ("IMPROPER_REFLECTION_DETECTED",)


# =============================================================================
# 5. Bone-Reduction Plane Clearance, Stack Height & Seating Gap FAIL
# =============================================================================


def test_06_platform_protruding_above_bone_reduction_cut_and_stack_limits_fail() -> None:
    anchors = _allon4_4pin_anchors()
    plane = _base_plane(plane_point_lps=(0.0, 0.0, 10.0), occlusal_normal_lps=(0.0, 0.0, 1.0))

    # (a) One implant platform at z = 11.25 protrudes +1.25 mm ABOVE the z = 10.0 bone-reduction cut
    # -> signed clearance = -1.25 mm -> BONE_REDUCTION_CLEARANCE_VIOLATION!
    protruding_platforms = [
        (-16.0, -8.0, 8.5),
        (-6.0, 6.0, 11.25),  # protruding!
        (6.0, 6.0, 8.2),
        (16.0, -8.0, 7.5),
    ]
    qc_red = evaluate_stackable_guide_assembly_qc(
        anchors,
        reduction_plane=plane,
        implant_platforms_lps=protruding_platforms,
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(min_reduction_plane_clearance_mm=1.0),
    )
    assert qc_red.status == "FAIL" and qc_red.passed is False
    assert qc_red.min_reduction_plane_clearance_mm == pytest.approx(-1.25, abs=1e-14)
    assert qc_red.min_prosthetic_conversion_space_mm == pytest.approx(15.0 - 1.25, abs=1e-14)
    assert qc_red.failure_reasons == ("BONE_REDUCTION_CLEARANCE_VIOLATION",)

    # (b) Stack height exceeded (26.5 mm > 22.0 mm) & inter-tier seating gap exceeded (0.28 mm > 0.10 mm)
    qc_stack = evaluate_stackable_guide_assembly_qc(
        anchors,
        reduction_plane=plane,
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=26.5,
        inter_tier_seating_gap_mm=0.28,
        thresholds=_base_thresholds(max_total_stack_height_mm=22.0, max_seating_gap_mm=0.10),
    )
    assert qc_stack.status == "FAIL" and qc_stack.passed is False
    assert qc_stack.failure_reasons == (
        "STACK_HEIGHT_EXCEEDED",
        "INTER_TIER_SEATING_GAP_EXCEEDED",
    )


# =============================================================================
# 6. 16x SE(3) 1000 mm Invariance (< 1e-11) & Scale-Aware ULP Boundary
# =============================================================================


def test_07_se3_1000mm_16_seeds_invariance_and_scale_aware_ulp_boundary() -> None:
    rad_1_2 = math.radians(1.2)
    base_anchors = [
        IndexingAnchorSpec(
            "SE3_1",
            (-21.0, -11.0, 3.5),
            (-21.0 + 0.06, -11.0 - 0.08, 3.5),  # exact 0.10 mm mismatch
            (0.0, 0.0, 1.0),
            1.5,
            "vertical_pin",
        ),
        IndexingAnchorSpec(
            "SE3_2",
            (22.0, -10.5, 4.2),
            (22.0, -10.5, 4.2),
            (math.sin(rad_1_2), 0.0, math.cos(rad_1_2)),  # exact 1.2 deg divergence
            1.8,
            "magnet_socket",
        ),
        IndexingAnchorSpec(
            "SE3_3",
            (19.0, 14.0, 5.1),
            (19.0, 14.0, 5.1),
            (0.0, 0.0, 1.0),
            1.6,
            "dovetail_slot",
        ),
        IndexingAnchorSpec(
            "SE3_4",
            (-18.5, 13.5, 2.8),
            (-18.5, 13.5, 2.8),
            (0.0, 0.0, 1.0),
            1.5,
            "vertical_pin",
        ),
    ]
    plane = BoneReductionPlaneSpec(
        plane_point_lps=(1.5, -2.0, 10.5),
        occlusal_normal_lps=(0.05, -0.04, 0.9979478944313677),
        target_restorative_space_mm=14.5,
    )
    platforms = _default_platforms()

    ref_qc = evaluate_stackable_guide_assembly_qc(
        base_anchors,
        reduction_plane=plane,
        implant_platforms_lps=platforms,
        total_stack_height_mm=20.0,
        inter_tier_seating_gap_mm=0.08,
        thresholds=_base_thresholds(
            min_indexing_anchors=4,
            max_anchor_position_mismatch_mm=1.0,
            max_anchor_axis_divergence_deg=5.0,
            min_anchor_tripod_span_mm=10.0,
            min_anchor_tripod_area_mm2=100.0,
            min_reduction_plane_clearance_mm=0.5,
            max_total_stack_height_mm=25.0,
            max_seating_gap_mm=0.20,
        ),
    )
    assert ref_qc.status == "PASS"

    # Exact-boundary thresholds (PASS across all 16 SE(3) 1000 mm poses via 1e-9 * max(1, |thr|) ULP guard)
    th_exact = StackableGuideThresholds(
        min_indexing_anchors=4,
        max_anchor_position_mismatch_mm=ref_qc.max_anchor_position_mismatch_mm,  # type: ignore[arg-type]
        max_anchor_axis_divergence_deg=ref_qc.max_anchor_axis_divergence_deg,    # type: ignore[arg-type]
        min_anchor_tripod_span_mm=ref_qc.anchor_tripod_span_mm,                  # type: ignore[arg-type]
        min_anchor_tripod_area_mm2=ref_qc.anchor_tripod_area_mm2,                # type: ignore[arg-type]
        min_reduction_plane_clearance_mm=ref_qc.min_reduction_plane_clearance_mm,
        max_total_stack_height_mm=20.0,
        max_seating_gap_mm=0.08,
    )
    # Tightly violated thresholds by 1e-6 * max(1, |thr|) -> FAIL across all 16 SE(3) 1000 mm poses
    th_violated = StackableGuideThresholds(
        min_indexing_anchors=4,
        max_anchor_position_mismatch_mm=ref_qc.max_anchor_position_mismatch_mm - 1e-6,  # type: ignore[operator]
        max_anchor_axis_divergence_deg=ref_qc.max_anchor_axis_divergence_deg - 1e-6,    # type: ignore[operator]
        min_anchor_tripod_span_mm=ref_qc.anchor_tripod_span_mm + 1e-4,                  # type: ignore[operator]
        min_anchor_tripod_area_mm2=ref_qc.anchor_tripod_area_mm2 + 1e-3,                # type: ignore[operator]
        min_reduction_plane_clearance_mm=ref_qc.min_reduction_plane_clearance_mm + 1e-5,
        max_total_stack_height_mm=20.0 - 1e-4,
        max_seating_gap_mm=0.08 - 1e-6,
    )

    mirrored_anchors = [
        IndexingAnchorSpec(
            a.anchor_id,
            a.base_point_lps,
            (-a.carrier_point_lps[0], a.carrier_point_lps[1], a.carrier_point_lps[2]),
            a.axis_lps,
            a.nominal_radius_mm,
            a.coupling_kind,
        )
        for a in base_anchors
    ]
    ref_mir = evaluate_stackable_guide_assembly_qc(
        mirrored_anchors,
        reduction_plane=plane,
        implant_platforms_lps=platforms,
        total_stack_height_mm=20.0,
        inter_tier_seating_gap_mm=0.08,
        thresholds=_base_thresholds(max_anchor_position_mismatch_mm=100.0),
    )
    assert ref_mir.improper_reflection_detected is True

    for seed in range(1, 17):
        rot, trans = _random_se3(14000 + seed, t_norm=1000.0)
        anc_r = _transform_anchors_se3(base_anchors, rot, trans)
        plane_r = _transform_plane_se3(plane, rot, trans)
        plats_r = [_apply_se3_point(rot, trans, p) for p in platforms]

        qc_pass = evaluate_stackable_guide_assembly_qc(
            anc_r,
            reduction_plane=plane_r,
            implant_platforms_lps=plats_r,
            total_stack_height_mm=20.0,
            inter_tier_seating_gap_mm=0.08,
            thresholds=th_exact,
        )
        assert qc_pass.status == "PASS" and qc_pass.failure_reasons == ()
        assert abs(qc_pass.max_anchor_position_mismatch_mm - ref_qc.max_anchor_position_mismatch_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_pass.kabsch_rms_mm - ref_qc.kabsch_rms_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_pass.max_anchor_axis_divergence_deg - ref_qc.max_anchor_axis_divergence_deg) < 1e-11  # type: ignore[operator]
        assert abs(qc_pass.anchor_tripod_span_mm - ref_qc.anchor_tripod_span_mm) < 1e-11  # type: ignore[operator]
        assert abs(qc_pass.anchor_tripod_area_mm2 - ref_qc.anchor_tripod_area_mm2) < 1e-11  # type: ignore[operator]
        assert abs(qc_pass.min_reduction_plane_clearance_mm - ref_qc.min_reduction_plane_clearance_mm) < 1e-11
        assert abs(qc_pass.min_prosthetic_conversion_space_mm - ref_qc.min_prosthetic_conversion_space_mm) < 1e-11
        assert np.allclose(
            rot @ np.asarray(ref_qc.shared_insertion_axis_lps),
            np.asarray(qc_pass.shared_insertion_axis_lps),
            atol=1e-12,
        )

        qc_fail = evaluate_stackable_guide_assembly_qc(
            anc_r,
            reduction_plane=plane_r,
            implant_platforms_lps=plats_r,
            total_stack_height_mm=20.0,
            inter_tier_seating_gap_mm=0.08,
            thresholds=th_violated,
        )
        assert qc_fail.status == "FAIL"
        assert qc_fail.failure_reasons == (
            "ANCHOR_MISMATCH_EXCEEDED",
            "ANCHOR_AXIS_DIVERGENCE_EXCEEDED",
            "ANCHOR_TRIPOD_SPAN_INSUFFICIENT",
            "ANCHOR_TRIPOD_AREA_INSUFFICIENT",
            "BONE_REDUCTION_CLEARANCE_VIOLATION",
            "STACK_HEIGHT_EXCEEDED",
            "INTER_TIER_SEATING_GAP_EXCEEDED",
        )

        mir_r = _transform_anchors_se3(mirrored_anchors, rot, trans)
        qc_mir_r = evaluate_stackable_guide_assembly_qc(
            mir_r,
            reduction_plane=plane_r,
            implant_platforms_lps=plats_r,
            total_stack_height_mm=20.0,
            inter_tier_seating_gap_mm=0.08,
            thresholds=_base_thresholds(max_anchor_position_mismatch_mm=100.0),
        )
        assert qc_mir_r.improper_reflection_detected is True
        assert qc_mir_r.failure_reasons == ("IMPROPER_REFLECTION_DETECTED",)
        assert abs(qc_mir_r.kabsch_rms_mm - ref_mir.kabsch_rms_mm) < 1e-11  # type: ignore[operator]


# =============================================================================
# 7. 1e200 Direction Norm Safety, NFC/NFD Duplicate ID, & Numeric Hardening
# =============================================================================


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e-320])
def test_08_extreme_1e200_and_subnormal_axis_norm_safety(scale: float) -> None:
    anchors_ref = _equilateral_3pin_anchors(side_mm=30.0)
    # (1, 0, 1) -> exact 45.0 deg tilt even in deep subnormal 1e-320 float64 representation
    anchors_ref[0] = IndexingAnchorSpec(
        anchors_ref[0].anchor_id,
        anchors_ref[0].base_point_lps,
        anchors_ref[0].carrier_point_lps,
        (1.0, 0.0, 1.0),
        1.5,
    )
    anchors_scaled = [
        IndexingAnchorSpec(
            a.anchor_id,
            a.base_point_lps,
            a.carrier_point_lps,
            (a.axis_lps[0] * scale, a.axis_lps[1] * scale, a.axis_lps[2] * scale),
            a.nominal_radius_mm,
            a.coupling_kind,
        )
        for a in anchors_ref
    ]
    plane_ref = _base_plane(occlusal_normal_lps=(0.0, 0.0, 1.0))
    plane_scaled = _base_plane(occlusal_normal_lps=(0.0, 0.0, scale))

    th = _base_thresholds(max_anchor_axis_divergence_deg=50.0)
    qc_ref = evaluate_stackable_guide_assembly_qc(
        anchors_ref,
        reduction_plane=plane_ref,
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=th,
    )
    qc_sc = evaluate_stackable_guide_assembly_qc(
        anchors_scaled,
        reduction_plane=plane_scaled,
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=th,
    )
    assert qc_sc.status == "PASS"
    assert qc_sc.max_anchor_axis_divergence_deg == pytest.approx(45.0, abs=1e-12)
    assert qc_sc.max_anchor_axis_divergence_deg == pytest.approx(qc_ref.max_anchor_axis_divergence_deg, abs=1e-12)
    assert qc_sc.anchor_tripod_area_mm2 == pytest.approx(qc_ref.anchor_tripod_area_mm2, abs=1e-12)
    assert qc_sc.min_reduction_plane_clearance_mm == pytest.approx(qc_ref.min_reduction_plane_clearance_mm, abs=1e-15)

    diag = stackable_guide_assembly_diagnostics(qc_sc, case_tag="scale_safe")
    assert diag["status"] == "PASS"
    json.dumps(diag, allow_nan=False)


def test_09_nfc_nfd_duplicate_anchor_id_and_numeric_container_hardening() -> None:
    # NFC vs NFD canonical duplicate anchor_id MUST fail closed!
    id_nfc = unicodedata.normalize("NFC", "chốt_định_vị_1")
    id_nfd = unicodedata.normalize("NFD", "chốt_định_vị_1")
    assert id_nfc != id_nfd
    a_base = _equilateral_3pin_anchors()
    dup_nfc_nfd = [
        IndexingAnchorSpec(id_nfc, a_base[0].base_point_lps, a_base[0].carrier_point_lps, (0.0, 0.0, 1.0), 1.5),
        IndexingAnchorSpec(id_nfd, a_base[1].base_point_lps, a_base[1].carrier_point_lps, (0.0, 0.0, 1.0), 1.5),
        a_base[2],
    ]
    with pytest.raises(StackableGuideError):
        evaluate_stackable_guide_assembly_qc(
            dup_nfc_nfd,
            reduction_plane=_base_plane(),
            implant_platforms_lps=_default_platforms(),
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=_base_thresholds(),
        )

    # Invalid coupling_kind, zero/negative radius, zero axis, EvilStr/EvilFloat/bool/overflow
    for bad_anc_kw in [
        {"coupling_kind": "velcro_strap"},
        {"coupling_kind": EvilStr("vertical_pin")},
        {"nominal_radius_mm": 0.0},
        {"nominal_radius_mm": -1.5},
        {"nominal_radius_mm": float("nan")},
        {"nominal_radius_mm": True},
        {"nominal_radius_mm": EvilFloat(1.5)},
        {"axis_lps": (0.0, 0.0, 0.0)},
        {"axis_lps": (1.0, 0.0)},
        {"axis_lps": EvilList([0.0, 0.0, 1.0])},
        {"axis_lps": EvilTuple((0.0, 0.0, 1.0))},
        {"axis_lps": UserList([0.0, 0.0, 1.0])},
        {"axis_lps": np.array([True, False, True], dtype=bool)},
        {"base_point_lps": (10**400, 0.0, 0.0)},
        {"base_point_lps": (1e308, 0.0, 0.0), "carrier_point_lps": (-1e308, 0.0, 0.0)},
    ]:
        kw: dict[str, Any] = {
            "anchor_id": "ANC_TEST",
            "base_point_lps": (0.0, 0.0, 0.0),
            "carrier_point_lps": (0.0, 0.0, 0.0),
            "axis_lps": (0.0, 0.0, 1.0),
            "nominal_radius_mm": 1.5,
            "coupling_kind": "vertical_pin",
        }
        kw.update(bad_anc_kw)
        with pytest.raises(StackableGuideError):
            IndexingAnchorSpec(**kw)

    # Invalid reduction plane
    for bad_rp in [
        {"occlusal_normal_lps": (0.0, 0.0, 0.0)},
        {"target_restorative_space_mm": 0.0},
        {"target_restorative_space_mm": -5.0},
        {"target_restorative_space_mm": float("inf")},
    ]:
        with pytest.raises(StackableGuideError):
            _base_plane(**bad_rp)

    # Invalid thresholds
    for bad_th in [
        {"min_indexing_anchors": 0},
        {"min_indexing_anchors": -1},
        {"min_indexing_anchors": True},
        {"min_indexing_anchors": 3.0},
        {"min_indexing_anchors": EvilInt(3)},
        {"max_anchor_position_mismatch_mm": -1e-6},
        {"max_anchor_axis_divergence_deg": -0.1},
        {"max_anchor_axis_divergence_deg": 180.001},
        {"min_anchor_tripod_span_mm": 0.0},
        {"min_anchor_tripod_area_mm2": 0.0},
        {"min_reduction_plane_clearance_mm": -0.1},
        {"max_total_stack_height_mm": 0.0},
        {"max_seating_gap_mm": -0.01},
    ]:
        with pytest.raises(StackableGuideError):
            _base_thresholds(**bad_th)

    # Invalid evaluate_stackable_guide_assembly_qc containers & scalars
    valid_anc = _equilateral_3pin_anchors()
    with pytest.raises(StackableGuideError):
        evaluate_stackable_guide_assembly_qc(
            valid_anc,
            reduction_plane=_base_plane(),
            implant_platforms_lps=[],
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=_base_thresholds(),
        )
    with pytest.raises(StackableGuideError):
        evaluate_stackable_guide_assembly_qc(
            EvilList(valid_anc),
            reduction_plane=_base_plane(),
            implant_platforms_lps=_default_platforms(),
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=_base_thresholds(),
        )
    with pytest.raises(StackableGuideError):
        evaluate_stackable_guide_assembly_qc(
            valid_anc,
            reduction_plane=_base_plane(),
            implant_platforms_lps=_default_platforms(),
            total_stack_height_mm=0.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=_base_thresholds(),
        )
    with pytest.raises(StackableGuideError):
        evaluate_stackable_guide_assembly_qc(
            valid_anc,
            reduction_plane=_base_plane(),
            implant_platforms_lps=_default_platforms(),
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=-0.01,
            thresholds=_base_thresholds(),
        )

    # Valid deque / UserList accepted
    qc_dq = evaluate_stackable_guide_assembly_qc(
        deque(valid_anc),
        reduction_plane=_base_plane(),
        implant_platforms_lps=UserList(_default_platforms()),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    assert qc_dq.status == "PASS"


# =============================================================================
# 8. Forged PASS, EvilStr, @property, Subclass & Monkeypatch Resistance
# =============================================================================


def test_10_tamper_forged_pass_evilstr_property_and_monkeypatch_rejection() -> None:
    mirrored = [
        IndexingAnchorSpec(
            a.anchor_id,
            a.base_point_lps,
            (-a.base_point_lps[0], a.base_point_lps[1], a.base_point_lps[2]),
            a.axis_lps,
            a.nominal_radius_mm,
            a.coupling_kind,
        )
        for a in _equilateral_3pin_anchors()
    ]
    qc_fail = evaluate_stackable_guide_assembly_qc(
        mirrored,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    assert qc_fail.status == "FAIL" and qc_fail.improper_reflection_detected is True

    # (a) Forged PASS directly in constructor -> StackableGuideError
    forged_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
    forged_kw.update({"status": "PASS", "passed": True, "failure_reasons": ()})
    with pytest.raises(StackableGuideError):
        StackableGuideAssemblyQC(**forged_kw)

    # (b) Forged governance flags -> StackableGuideError
    for flag_key, bad_val in [
        ("requires_doctor_confirmation", False),
        ("review_mode", "approved"),
        ("evidence_tier", "CLINICAL"),
        ("frame", "RAS"),
        ("units", "cm"),
    ]:
        bad_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
        bad_kw[flag_key] = bad_val
        with pytest.raises(StackableGuideError):
            StackableGuideAssemblyQC(**bad_kw)

    # (c) EvilStr values & EvilStr __dict__ key -> rejected in validate() AND diagnostics!
    qc_ok = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(),
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    with pytest.raises(StackableGuideError):
        evaluate_stackable_guide_assembly_qc(
            _equilateral_3pin_anchors(),
            reduction_plane=_base_plane(),
            implant_platforms_lps=_default_platforms(),
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=_base_thresholds(),
            assembly_id=EvilStr("STK-46"),
        )
    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(qc_ok, case_tag=EvilStr("case"))

    qc_evil_key = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(),
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    raw_d = object.__getattribute__(qc_evil_key, "__dict__")
    st_v = raw_d.pop("status")
    raw_d[EvilStr("status")] = st_v
    with pytest.raises(StackableGuideError):
        StackableGuideAssemblyQC.validate(qc_evil_key)
    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(qc_evil_key)

    # (d) Subclass with @property shadowing status -> rejected even if constructed via object.__new__
    class ForgedSubQC(StackableGuideAssemblyQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(ForgedSubQC)
    object.__getattribute__(sub_inst, "__dict__").update(object.__getattribute__(qc_ok, "__dict__"))
    with pytest.raises(StackableGuideError):
        StackableGuideAssemblyQC.validate(sub_inst)
    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(sub_inst)

    # (e) Extra attribute / validate-shadowing in __dict__ + class-level @property descriptor
    qc_extra = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(),
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    object.__getattribute__(qc_extra, "__dict__")["validate"] = lambda: None
    with pytest.raises(StackableGuideError):
        StackableGuideAssemblyQC.validate(qc_extra)
    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(qc_extra)

    had_prop = "status" in StackableGuideAssemblyQC.__dict__
    orig_attr = StackableGuideAssemblyQC.__dict__.get("status")
    try:
        StackableGuideAssemblyQC.status = property(lambda self: "PASS")  # type: ignore[assignment]
        with pytest.raises(StackableGuideError):
            StackableGuideAssemblyQC.validate(qc_ok)
        with pytest.raises(StackableGuideStepError):
            stackable_guide_assembly_diagnostics(qc_ok)
    finally:
        if had_prop:
            StackableGuideAssemblyQC.status = orig_attr  # type: ignore[assignment]
        else:
            delattr(StackableGuideAssemblyQC, "status")

    # (f) MONKEYPATCH RESISTANCE: patch ALL validate methods + phi_f06_guard attributes to no-ops!
    orig_qc_v = StackableGuideAssemblyQC.validate
    orig_anc_v = IndexingAnchorSpec.validate
    orig_rp_v = BoneReductionPlaneSpec.validate
    orig_th_v = StackableGuideThresholds.validate
    orig_guard_id = guard_mod.validate_clean_identifier
    orig_guard_dd = guard_mod.validate_strict_dataclass_dict
    try:
        StackableGuideAssemblyQC.validate = lambda self: None  # type: ignore[assignment]
        IndexingAnchorSpec.validate = lambda self: None  # type: ignore[assignment]
        BoneReductionPlaneSpec.validate = lambda self: None  # type: ignore[assignment]
        StackableGuideThresholds.validate = lambda self: None  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = lambda v, **kw: v  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = (  # type: ignore[assignment]
            lambda inst, ef, **kw: dict(object.__getattribute__(inst, "__dict__"))
        )

        # Forged PASS under monkeypatched validate MUST still be caught by diagnostics!
        tampered_pass = StackableGuideAssemblyQC(**forged_kw)
        with pytest.raises(StackableGuideStepError):
            stackable_guide_assembly_diagnostics(tampered_pass)

        # Masked improper_reflection_detected=False under monkeypatch MUST still be caught!
        mask_ref_kw = dict(object.__getattribute__(qc_fail, "__dict__"))
        mask_ref_kw["improper_reflection_detected"] = False
        mask_ref_kw["failure_reasons"] = ("ANCHOR_MISMATCH_EXCEEDED",)
        tampered_ref = StackableGuideAssemblyQC(**mask_ref_kw)
        with pytest.raises(StackableGuideStepError):
            stackable_guide_assembly_diagnostics(tampered_ref)

        # Subtle metric nudge (tripod area inflated by +0.5 mm^2) MUST still be caught!
        nudge_kw = dict(object.__getattribute__(qc_ok, "__dict__"))
        nudge_kw["anchor_tripod_area_mm2"] = float(qc_ok.anchor_tripod_area_mm2) + 0.5  # type: ignore[arg-type]
        tampered_nudge = StackableGuideAssemblyQC(**nudge_kw)
        with pytest.raises(StackableGuideStepError):
            stackable_guide_assembly_diagnostics(tampered_nudge)

        # PHI injection under monkeypatched ivn.phi_f06_guard MUST still be caught with 0 echo!
        with pytest.raises(StackableGuideStepError) as exc_phi:
            stackable_guide_assembly_diagnostics(qc_ok, case_tag="PatientName=SecretJohn")
        assert "SecretJohn" not in str(exc_phi.value)
    finally:
        StackableGuideAssemblyQC.validate = orig_qc_v  # type: ignore[assignment]
        IndexingAnchorSpec.validate = orig_anc_v  # type: ignore[assignment]
        BoneReductionPlaneSpec.validate = orig_rp_v  # type: ignore[assignment]
        StackableGuideThresholds.validate = orig_th_v  # type: ignore[assignment]
        guard_mod.validate_clean_identifier = orig_guard_id  # type: ignore[assignment]
        guard_mod.validate_strict_dataclass_dict = orig_guard_dd  # type: ignore[assignment]


# =============================================================================
# 9. Zero-Echo PHI / DICOM / F06 Rejection & Clean Vietnamese Allowlist
# =============================================================================

_PHI_DICOM_F06_PAYLOADS = [
    ("PatientName=NguyenVanA", "NguyenVanA"),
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
    ("/" + "Users/secret/stackable.stl", "secret"),
    ("C:" + "\\clinic\\guide.dcm", "clinic"),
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
    ("\u202eSTK_46", "STK_46"),
]


@pytest.mark.parametrize(("bad_id", "secret"), _PHI_DICOM_F06_PAYLOADS)
def test_11_phi_dicom_f06_zero_echo_across_all_identifiers(bad_id: str, secret: str) -> None:
    with pytest.raises(StackableGuideError) as e1:
        IndexingAnchorSpec(bad_id, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.5)
    assert bad_id not in str(e1.value) and secret not in str(e1.value)

    with pytest.raises(StackableGuideError) as e2:
        evaluate_stackable_guide_assembly_qc(
            _equilateral_3pin_anchors(),
            reduction_plane=_base_plane(),
            implant_platforms_lps=_default_platforms(),
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=_base_thresholds(),
            assembly_id=bad_id,
        )
    assert bad_id not in str(e2.value) and secret not in str(e2.value)

    qc_clean = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(),
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    with pytest.raises(StackableGuideStepError) as e3:
        stackable_guide_assembly_diagnostics(qc_clean, case_tag=bad_id)
    assert bad_id not in str(e3.value) and secret not in str(e3.value)


@pytest.mark.parametrize(
    "clean_id",
    [
        "STK-46",
        "ALL_ON_4_LOWER",
        "QUAD_1",
        "SITE_ID_4",
        "BUILD_1",
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "máng_chồng_tầng_hạ_xương_1",
        "chốt_nam_châm_r46",
    ],
)
def test_12_clean_ascii_and_vietnamese_allowlist_pass_end_to_end(clean_id: str) -> None:
    base_3 = _equilateral_3pin_anchors()
    anchors = [
        IndexingAnchorSpec(
            f"{clean_id}_{idx}",
            a.base_point_lps,
            a.carrier_point_lps,
            a.axis_lps,
            a.nominal_radius_mm,
            a.coupling_kind,
        )
        for idx, a in enumerate(base_3)
    ]
    qc = evaluate_stackable_guide_assembly_qc(
        anchors,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
        assembly_id=clean_id,
    )
    assert qc.status == "PASS" and qc.assembly_id == clean_id
    diag = stackable_guide_assembly_diagnostics(qc, case_tag=clean_id)
    assert diag["status"] == "PASS"
    assert diag["case_tag"] == clean_id
    assert diag["assembly_id"] == clean_id
    assert diag["phi_free"] is True
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# =============================================================================
# 10. ReviewGraph Immutability, Closed Enum & Zero-Regex Guard Reuse
# =============================================================================


def test_13_review_graph_immutability_closed_enum_and_zero_duplicated_regexes() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("cbct_vol", "volume"))
    rg.add(Artifact("stackable_guide_stl", "mesh", depends_on=["cbct_vol"]))
    snap_before = deepcopy((rg.a, rg.log))

    qc = evaluate_stackable_guide_assembly_qc(
        _allon4_4pin_anchors(),
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.5,
        inter_tier_seating_gap_mm=0.04,
        thresholds=_base_thresholds(min_indexing_anchors=4),
    )
    diag = stackable_guide_assembly_diagnostics(qc, case_tag="case_rg_check", review_graph=rg)
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert diag["status"] == "PASS" and diag["passed"] is True
    json.dumps(diag, allow_nan=False)

    # ReviewGraph 100% untouched
    assert (rg.a, rg.log) == snap_before
    assert rg.can_render("stackable_guide_stl") is False
    with pytest.raises(ReviewError):
        rg.transition("stackable_guide_stl", "under_review", by="ai_agent")

    # Reject bogus non-ReviewGraph object
    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(qc, case_tag="case_rg_check", review_graph={"a": {}})

    # Verify exact closed enums & zero duplicated regexes in both new modules
    assert ALLOWED_COUPLING_KINDS == ("vertical_pin", "magnet_socket", "dovetail_slot")
    assert STACKABLE_GUIDE_FAILURE_REASONS == (
        "INSUFFICIENT_INDEXING_ANCHORS",
        "ANCHOR_MISMATCH_EXCEEDED",
        "ANCHOR_AXIS_DIVERGENCE_EXCEEDED",
        "ANCHOR_TRIPOD_SPAN_INSUFFICIENT",
        "ANCHOR_TRIPOD_AREA_INSUFFICIENT",
        "BONE_REDUCTION_CLEARANCE_VIOLATION",
        "STACK_HEIGHT_EXCEEDED",
        "INTER_TIER_SEATING_GAP_EXCEEDED",
        "IMPROPER_REFLECTION_DETECTED",
    )
    assert "re" not in sg_mod.__dict__
    core_src = (_REPO_ROOT / "ivn" / "stackable_guide_qc.py").read_text(encoding="utf-8")
    step_src = (_SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / "stackable_guide_step.py").read_text(encoding="utf-8")
    test_src = Path(__file__).resolve().read_text(encoding="utf-8")
    done_src = (_REPO_ROOT / "outputs" / "agent_mailbox" / "to_claude" / "V2-140_DONE.md").read_text(encoding="utf-8")
    assert "import re" not in core_src and "import re" not in step_src
    assert "from ivn.phi_f06_guard import" in core_src and "from ivn.phi_f06_guard import" in step_src
    legacy_brand = "".join(("ce", "ph", "vn"))
    for txt in (core_src, step_src, test_src, done_src):
        assert legacy_brand not in txt.lower()


# =============================================================================
# 11. Real Anonymized BlueSky Demo Bundles Smoke via get_real_bundle(case_key)
# =============================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_14_real_lower_and_real_upper_stackable_guide_qc_and_se3_smoke(
    case_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        from ImplantVNLib.logic.real_sample import RealSampleError, get_real_bundle
    except ModuleNotFoundError as exc:
        if exc.name == "pydicom":
            pytest.skip("pydicom not installed in standalone CLI sandbox")
        raise

    if not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip():
        fallback = _find_demo_bundles_dir()
        if fallback is not None:
            monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(fallback))

    try:
        bundle = get_real_bundle(case_key)
    except (RealSampleError, PermissionError, OSError):
        pytest.skip("real_lower/real_upper demo bundles not available in CLI sandbox")

    assert bundle.case_key == case_key
    assert bundle.meshes, f"{case_key}: expected at least one IOS mesh"

    ios_mesh = max(bundle.meshes, key=lambda m: len(m.faces))
    verts = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    assert len(verts) >= 500

    # Derive 4 distinct All-on-4 arch perimeter anchor vertices (left/right posterior & anterior)
    cx = float(np.mean(verts[:, 0], dtype=np.float64))
    cy = float(np.mean(verts[:, 1], dtype=np.float64))
    quad_dirs = ((-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0))
    quad_indices = [
        int(np.argmax((verts[:, 0] - cx) * qx + (verts[:, 1] - cy) * qy))
        for qx, qy in quad_dirs
    ]
    assert len(set(quad_indices)) == 4

    occ_normal = (0.0, 0.0, 1.0) if case_key == "real_lower" else (0.0, 0.0, -1.0)
    ins_axis = (0.0, 0.0, -1.0) if case_key == "real_lower" else (0.0, 0.0, 1.0)
    couplings = ("vertical_pin", "magnet_socket", "vertical_pin", "dovetail_slot")

    anchors = [
        IndexingAnchorSpec(
            anchor_id=f"{case_key}_ANC_{k + 1}",
            base_point_lps=(float(verts[v_idx, 0]), float(verts[v_idx, 1]), float(verts[v_idx, 2])),
            carrier_point_lps=(float(verts[v_idx, 0]), float(verts[v_idx, 1]), float(verts[v_idx, 2])),
            axis_lps=ins_axis,
            nominal_radius_mm=1.6,
            coupling_kind=couplings[k],
        )
        for k, v_idx in enumerate(quad_indices)
    ]

    arch_center = np.mean(verts[quad_indices], axis=0, dtype=np.float64)
    plane = BoneReductionPlaneSpec(
        plane_point_lps=(float(arch_center[0]), float(arch_center[1]), float(arch_center[2])),
        occlusal_normal_lps=occ_normal,
        target_restorative_space_mm=14.0,
    )
    # Place 4 planned All-on-4 implant platforms 2.0 mm subcrestal below the reduction plane
    n_arr = np.asarray(occ_normal, dtype=np.float64)
    platforms = [
        tuple(
            float(c)
            for c in (
                np.array(
                    [
                        0.6 * float(verts[v_idx, 0]) + 0.4 * float(arch_center[0]),
                        0.6 * float(verts[v_idx, 1]) + 0.4 * float(arch_center[1]),
                        float(arch_center[2]),
                    ],
                    dtype=np.float64,
                )
                - 2.0 * n_arr
            )
        )
        for v_idx in quad_indices
    ]

    th = _base_thresholds(
        min_indexing_anchors=4,
        max_anchor_position_mismatch_mm=0.15,
        max_anchor_axis_divergence_deg=2.0,
        min_anchor_tripod_span_mm=20.0,
        min_anchor_tripod_area_mm2=100.0,
        min_reduction_plane_clearance_mm=1.0,
        max_total_stack_height_mm=22.0,
        max_seating_gap_mm=0.10,
    )

    qc_ok = evaluate_stackable_guide_assembly_qc(
        anchors,
        reduction_plane=plane,
        implant_platforms_lps=platforms,
        total_stack_height_mm=18.5,
        inter_tier_seating_gap_mm=0.04,
        thresholds=th,
        assembly_id=f"STK_{case_key}",
    )
    assert qc_ok.status == "PASS" and qc_ok.passed is True and qc_ok.failure_reasons == ()
    assert qc_ok.anchor_tripod_span_mm is not None and qc_ok.anchor_tripod_span_mm > 20.0
    assert qc_ok.anchor_tripod_area_mm2 is not None and qc_ok.anchor_tripod_area_mm2 > 100.0
    assert qc_ok.min_reduction_plane_clearance_mm == pytest.approx(2.0, abs=1e-12)

    # Protruding platform + mirrored carrier on real arch -> FAIL with exact reasons
    bad_platforms = list(platforms)
    bad_platforms[0] = tuple(float(c) for c in (np.asarray(plane.plane_point_lps) + 1.5 * n_arr))
    mir_anchors = [
        IndexingAnchorSpec(
            a.anchor_id,
            a.base_point_lps,
            (-a.carrier_point_lps[0], a.carrier_point_lps[1], a.carrier_point_lps[2]),
            a.axis_lps,
            a.nominal_radius_mm,
            a.coupling_kind,
        )
        for a in anchors
    ]
    qc_bad = evaluate_stackable_guide_assembly_qc(
        mir_anchors,
        reduction_plane=plane,
        implant_platforms_lps=bad_platforms,
        total_stack_height_mm=18.5,
        inter_tier_seating_gap_mm=0.04,
        thresholds=th,
        assembly_id=f"STK_{case_key}_FAIL",
    )
    assert qc_bad.status == "FAIL"
    assert "BONE_REDUCTION_CLEARANCE_VIOLATION" in qc_bad.failure_reasons
    assert "IMPROPER_REFLECTION_DETECTED" in qc_bad.failure_reasons

    # SE(3) 1000 mm invariance on real arch coordinates
    rot, trans = _random_se3(14091 if case_key == "real_lower" else 14092, t_norm=1000.0)
    qc_se3 = evaluate_stackable_guide_assembly_qc(
        _transform_anchors_se3(anchors, rot, trans),
        reduction_plane=_transform_plane_se3(plane, rot, trans),
        implant_platforms_lps=[_apply_se3_point(rot, trans, p) for p in platforms],
        total_stack_height_mm=18.5,
        inter_tier_seating_gap_mm=0.04,
        thresholds=th,
        assembly_id=f"STK_{case_key}",
    )
    assert qc_se3.status == "PASS"
    assert abs(qc_se3.anchor_tripod_span_mm - qc_ok.anchor_tripod_span_mm) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.anchor_tripod_area_mm2 - qc_ok.anchor_tripod_area_mm2) < 1e-11  # type: ignore[operator]
    assert abs(qc_se3.min_reduction_plane_clearance_mm - qc_ok.min_reduction_plane_clearance_mm) < 1e-11

    rg = ReviewGraph()
    rg.add(Artifact(f"{case_key}_stackable_guide", "mesh"))
    snap = deepcopy((rg.a, rg.log))
    diag = stackable_guide_assembly_diagnostics(qc_ok, case_tag=case_key, review_graph=rg)
    assert diag["status"] == "PASS"
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["phi_free"] is True
    assert (rg.a, rg.log) == snap
    json.dumps(diag, allow_nan=False)


# =============================================================================
# 12. AUDIT_V2140 Remediation Regressions (P1-1, P1-2, P2-1, P2-2, P3-1, P3-2)
# =============================================================================


def test_15_p1_1_near_planar_z_jitter_monte_carlo_and_se3_chirality_invariance() -> None:
    plane = _base_plane()
    plats = _default_platforms()
    th = _base_thresholds()
    th_loose = _base_thresholds(max_anchor_position_mismatch_mm=100.0)

    # Repro 1A: _allon4_4pin_anchors() with sub-tolerance Z-only seating jitter (+0.10, -0.10, 0, 0)
    base_1a = _allon4_4pin_anchors()
    dz_1a = (0.10, -0.10, 0.0, 0.0)
    anc_1a = [
        IndexingAnchorSpec(
            a.anchor_id,
            a.base_point_lps,
            (a.base_point_lps[0], a.base_point_lps[1], a.base_point_lps[2] + dz),
            a.axis_lps,
            a.nominal_radius_mm,
            a.coupling_kind,
        )
        for a, dz in zip(base_1a, dz_1a)
    ]
    qc_1a = evaluate_stackable_guide_assembly_qc(
        anc_1a,
        reduction_plane=plane,
        implant_platforms_lps=plats,
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=th,
    )
    assert qc_1a.status == "PASS" and qc_1a.passed is True
    assert qc_1a.improper_reflection_detected is False
    assert qc_1a.failure_reasons == ()
    assert stackable_guide_assembly_diagnostics(qc_1a, case_tag="repro_1a")["status"] == "PASS"

    # Repro 1B: 1000-trial Monte Carlo on realistic near-planar 40x25 mm 4-pin arches (seed 777)
    xy4 = ((-20.0, -12.5), (20.0, -12.5), (20.0, 12.5), (-20.0, 12.5))
    for z_amp, sigma, n_trials in ((0.05, 0.06, 1000), (0.08, 0.05, 200), (0.15, 0.05, 200)):
        rng = np.random.default_rng(777)
        false_fails = 0
        for _ in range(n_trials):
            zb = 4.5 + rng.uniform(-z_amp, z_amp, size=4)
            noise = rng.normal(0.0, sigma, size=(4, 3))
            norms = np.linalg.norm(noise, axis=1)
            for k in range(4):
                if norms[k] > 0.14:
                    noise[k] *= 0.14 / norms[k]
            anc_mc = [
                IndexingAnchorSpec(
                    f"MC_{k}",
                    (xy4[k][0], xy4[k][1], float(zb[k])),
                    (
                        xy4[k][0] + float(noise[k, 0]),
                        xy4[k][1] + float(noise[k, 1]),
                        float(zb[k]) + float(noise[k, 2]),
                    ),
                    (0.0, 0.0, 1.0),
                    1.5,
                )
                for k in range(4)
            ]
            qc_mc = evaluate_stackable_guide_assembly_qc(
                anc_mc,
                reduction_plane=plane,
                implant_platforms_lps=plats,
                total_stack_height_mm=18.0,
                inter_tier_seating_gap_mm=0.05,
                thresholds=th,
            )
            if qc_mc.improper_reflection_detected or qc_mc.status != "PASS":
                false_fails += 1
        assert false_fails == 0

    # Repro 2A (valid near-planar saddle a=0.02 mm) & Repro 2B (flipped carrier (-x, y, 8 - z))
    a = 0.02
    base_2 = [
        (-20.0, -12.5, 4.0 - a),
        (20.0, -12.5, 4.0 + a),
        (20.0, 12.5, 4.0 - a),
        (-20.0, 12.5, 4.0 + a),
    ]
    carr_2a = [
        (-20.0, -12.5, 4.0 + a),
        (20.0, -12.5, 4.0 - a),
        (20.0, 12.5, 4.0 + a),
        (-20.0, 12.5, 4.0 - a),
    ]
    anc_2a = [
        IndexingAnchorSpec(f"S2A_{i}", bp, cp, (0.0, 0.0, 1.0), 1.5)
        for i, (bp, cp) in enumerate(zip(base_2, carr_2a))
    ]
    anc_2b = [
        IndexingAnchorSpec(f"S2B_{i}", bp, (-bp[0], bp[1], 8.0 - bp[2]), (0.0, 0.0, 1.0), 1.5)
        for i, bp in enumerate(base_2)
    ]
    for seed in [0] + list(range(1, 33)):
        rot, trans = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3(seed, t_norm=1000.0)
        pl_r = _transform_plane_se3(plane, rot, trans)
        pts_r = [_apply_se3_point(rot, trans, p) for p in plats]

        qc_2a = evaluate_stackable_guide_assembly_qc(
            _transform_anchors_se3(anc_2a, rot, trans),
            reduction_plane=pl_r,
            implant_platforms_lps=pts_r,
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=th,
        )
        assert qc_2a.status == "PASS" and qc_2a.improper_reflection_detected is False
        assert stackable_guide_assembly_diagnostics(qc_2a, case_tag="repro_2a")["status"] == "PASS"

        qc_2b = evaluate_stackable_guide_assembly_qc(
            _transform_anchors_se3(anc_2b, rot, trans),
            reduction_plane=pl_r,
            implant_platforms_lps=pts_r,
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=th_loose,
        )
        assert qc_2b.status == "FAIL" and qc_2b.improper_reflection_detected is True
        assert qc_2b.failure_reasons == ("IMPROPER_REFLECTION_DETECTED",)
        assert stackable_guide_assembly_diagnostics(qc_2b, case_tag="repro_2b")["improper_reflection_detected"] is True

    # Repro 3A (narrow exact 2D mirrored triangle) & Repro 3B (32 SE(3) 1000 mm poses)
    th_3 = _base_thresholds(max_anchor_position_mismatch_mm=2000.0)
    pts_3a = [(-500.0, 0.0, 5.0), (500.0, 0.0, 5.0), (0.0, 0.5, 5.0)]
    anc_3a = [
        IndexingAnchorSpec(f"T3A_{i}", pt, (-pt[0], pt[1], pt[2]), (0.0, 0.0, 1.0), 1.5)
        for i, pt in enumerate(pts_3a)
    ]
    qc_3a = evaluate_stackable_guide_assembly_qc(
        anc_3a,
        reduction_plane=plane,
        implant_platforms_lps=plats,
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=th_3,
    )
    assert qc_3a.status == "FAIL" and qc_3a.improper_reflection_detected is True
    assert qc_3a.failure_reasons == ("IMPROPER_REFLECTION_DETECTED",)
    assert stackable_guide_assembly_diagnostics(qc_3a, case_tag="repro_3a")["improper_reflection_detected"] is True

    h_3b = 1000.0 * math.sqrt(3.0) / 2.0 * 1e-3
    pts_3b = [(-500.0, 0.0, 5.0), (500.0, 0.0, 5.0), (0.0, h_3b, 5.0)]
    anc_3b = [
        IndexingAnchorSpec(f"T3B_{i}", pt, (-pt[0], pt[1], pt[2]), (0.0, 0.0, 1.0), 1.5)
        for i, pt in enumerate(pts_3b)
    ]
    for seed in [0] + list(range(201, 233)):
        rot, trans = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3(seed, t_norm=1000.0)
        qc_3b = evaluate_stackable_guide_assembly_qc(
            _transform_anchors_se3(anc_3b, rot, trans),
            reduction_plane=_transform_plane_se3(plane, rot, trans),
            implant_platforms_lps=[_apply_se3_point(rot, trans, p) for p in plats],
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=th_3,
        )
        assert qc_3b.status == "FAIL" and qc_3b.improper_reflection_detected is True
        assert qc_3b.failure_reasons == ("IMPROPER_REFLECTION_DETECTED",)
        assert stackable_guide_assembly_diagnostics(qc_3b, case_tag="repro_3b")["improper_reflection_detected"] is True

    # Genuine 3D vertical mirror (z -> 10 - z) MUST remain caught across 16 SE(3) 1000 mm poses
    noncoplanar_base = [
        (-20.0, -12.0, 2.0),
        (20.0, -12.0, 7.0),
        (18.0, 14.0, 3.0),
        (-18.0, 14.0, 8.5),
    ]
    anc_3d_mir = [
        IndexingAnchorSpec(f"MIR3_{i}", pt, (pt[0], pt[1], 10.0 - pt[2]), (0.0, 0.0, 1.0), 1.5)
        for i, pt in enumerate(noncoplanar_base)
    ]
    for seed in [0] + list(range(301, 317)):
        rot, trans = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3(seed, t_norm=1000.0)
        qc_3d = evaluate_stackable_guide_assembly_qc(
            _transform_anchors_se3(anc_3d_mir, rot, trans),
            reduction_plane=_transform_plane_se3(plane, rot, trans),
            implant_platforms_lps=[_apply_se3_point(rot, trans, p) for p in plats],
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=th_loose,
        )
        assert qc_3d.status == "FAIL" and qc_3d.improper_reflection_detected is True
        assert qc_3d.failure_reasons == ("IMPROPER_REFLECTION_DETECTED",)
        assert stackable_guide_assembly_diagnostics(qc_3d, case_tag="mir_3d")["improper_reflection_detected"] is True


@pytest.mark.parametrize(
    ("id_a", "id_b"),
    [
        ("PIN_1", "\uff30\uff29\uff2e\uff3f1"),
        ("PIN_1", "\uff30IN_1"),
        ("PIN_1", "PIN_\u00b9"),
        ("fin_1", "\ufb01n_1"),
        ("PIN 1", "PIN\u00a01"),
        ("ANC_2", "ANC_\u00b2"),
    ],
)
def test_16_p1_2_nfkc_compatibility_duplicate_anchor_ids_rejected(id_a: str, id_b: str) -> None:
    base_3 = _equilateral_3pin_anchors()
    dup_anchors = [
        IndexingAnchorSpec(id_a, base_3[0].base_point_lps, base_3[0].carrier_point_lps, (0.0, 0.0, 1.0), 1.5),
        IndexingAnchorSpec(id_b, base_3[1].base_point_lps, base_3[1].carrier_point_lps, (0.0, 0.0, 1.0), 1.5),
        base_3[2],
    ]
    with pytest.raises(StackableGuideError) as exc_eval:
        evaluate_stackable_guide_assembly_qc(
            dup_anchors,
            reduction_plane=_base_plane(),
            implant_platforms_lps=_default_platforms(),
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=_base_thresholds(),
        )
    assert "DUPLICATE_ANCHOR_ID" in str(exc_eval.value)
    assert id_a not in str(exc_eval.value) and id_b not in str(exc_eval.value)

    # Also verify direct StackableGuideAssemblyQC.validate & diagnostics under monkeypatched validate
    qc_ok = evaluate_stackable_guide_assembly_qc(
        base_3,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    forged_dict = dict(object.__getattribute__(qc_ok, "__dict__"))
    forged_dict["anchors"] = tuple(dup_anchors)
    forged_inst = object.__new__(StackableGuideAssemblyQC)
    object.__getattribute__(forged_inst, "__dict__").update(forged_dict)

    with pytest.raises(StackableGuideError) as exc_val:
        StackableGuideAssemblyQC.validate(forged_inst)
    assert "DUPLICATE_ANCHOR_ID" in str(exc_val.value)

    orig_validate = StackableGuideAssemblyQC.validate
    try:
        StackableGuideAssemblyQC.validate = lambda self: None  # type: ignore[assignment]
        with pytest.raises(StackableGuideStepError) as exc_step:
            stackable_guide_assembly_diagnostics(forged_inst, case_tag="nfkc_dup")
        assert "DUPLICATE_ANCHOR_ID" in str(exc_step.value)
        assert id_a not in str(exc_step.value) and id_b not in str(exc_step.value)
    finally:
        StackableGuideAssemblyQC.validate = orig_validate  # type: ignore[assignment]


@pytest.mark.parametrize("bad_id", ["\uff30\uff29\uff2e\uff3f\uff11", "PIN_\uff11"])
def test_16b_fullwidth_decimal_digit_rejected_by_phi_f06_guard_at_construction(bad_id: str) -> None:
    base_3 = _equilateral_3pin_anchors()
    with pytest.raises(StackableGuideError) as exc_bad:
        IndexingAnchorSpec(bad_id, base_3[1].base_point_lps, base_3[1].carrier_point_lps, (0.0, 0.0, 1.0), 1.5)
    assert "FORBIDDEN_UNICODE_CATEGORY" in str(exc_bad.value)
    assert bad_id not in str(exc_bad.value)


def test_17_p2_1_forged_negative_over180_and_contradictory_aggregates_rejected() -> None:
    qc_zero = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(),
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    # Construct a 0-span / 0-area collinear setup so expected area == 0.0 and -5e-13 is within 1e-12!
    col_anc = [
        IndexingAnchorSpec("C1", (0.0, 0.0, 5.0), (0.0, 0.0, 5.0), (0.0, 0.0, 1.0), 1.5),
        IndexingAnchorSpec("C2", (0.0, 0.0, 5.0), (0.0, 0.0, 5.0), (0.0, 0.0, 1.0), 1.5),
        IndexingAnchorSpec("C3", (0.0, 0.0, 5.0), (0.0, 0.0, 5.0), (0.0, 0.0, 1.0), 1.5),
    ]
    qc_deg = evaluate_stackable_guide_assembly_qc(
        col_anc,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    # Antiparallel setup with exact 180.0 deg divergence
    ap_anc = _allon4_4pin_anchors()
    ap_anc[1] = IndexingAnchorSpec("PIN_2", ap_anc[1].base_point_lps, ap_anc[1].carrier_point_lps, (0.0, 0.0, -1.0), 1.6)
    qc_180 = evaluate_stackable_guide_assembly_qc(
        ap_anc,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )
    # 0.10 mm single-pin mismatch for exact aggregate mismatch testing
    mis_anc = _equilateral_3pin_anchors()
    p0 = mis_anc[0].base_point_lps
    mis_anc[0] = IndexingAnchorSpec(mis_anc[0].anchor_id, p0, (p0[0] + 0.10, p0[1], p0[2]), (0.0, 0.0, 1.0), 1.5)
    qc_mis = evaluate_stackable_guide_assembly_qc(
        mis_anc,
        reduction_plane=_base_plane(),
        implant_platforms_lps=_default_platforms(),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )

    tamper_cases = [
        (qc_zero, {"max_anchor_position_mismatch_mm": -5e-13}),
        (qc_zero, {"per_anchor_position_mismatch_mm": (-5e-13, -5e-13, -5e-13), "max_anchor_position_mismatch_mm": -5e-13}),
        (qc_zero, {"kabsch_rms_mm": -5e-13}),
        (qc_zero, {"max_anchor_axis_divergence_deg": -5e-13}),
        (qc_deg, {"anchor_tripod_span_mm": -5e-13}),
        (qc_deg, {"anchor_tripod_area_mm2": -5e-13}),
        (qc_180, {"max_anchor_axis_divergence_deg": 180.0000000001}),
        (qc_mis, {"max_anchor_position_mismatch_mm": 0.0999999999995}),
        (qc_zero, {"min_reduction_plane_clearance_mm": 1.5000000000005}),
        (qc_zero, {"min_prosthetic_conversion_space_mm": 16.500000000005}),
    ]

    orig_validate = StackableGuideAssemblyQC.validate
    for base_qc, overrides in tamper_cases:
        forged_kw = dict(object.__getattribute__(base_qc, "__dict__"))
        forged_kw.update(overrides)
        with pytest.raises(StackableGuideError):
            StackableGuideAssemblyQC(**forged_kw)

        forged_inst = object.__new__(StackableGuideAssemblyQC)
        object.__getattribute__(forged_inst, "__dict__").update(forged_kw)
        with pytest.raises(StackableGuideStepError):
            stackable_guide_assembly_diagnostics(forged_inst, case_tag="p2_1_normal")

        try:
            StackableGuideAssemblyQC.validate = lambda self: None  # type: ignore[assignment]
            with pytest.raises(StackableGuideStepError):
                stackable_guide_assembly_diagnostics(forged_inst, case_tag="p2_1_patched")
        finally:
            StackableGuideAssemblyQC.validate = orig_validate  # type: ignore[assignment]


def test_18_p2_2_malformed_userlist_and_zero_runtime_warning_extreme_kabsch() -> None:
    valid_anc = _equilateral_3pin_anchors()
    plane = _base_plane()
    plats = _default_platforms()
    th = _base_thresholds()

    bad_userlists: List[UserList] = []
    for bad_data in (None, range(10**9), {1: "a"}, {1, 2}):
        u = UserList()
        u.data = bad_data  # type: ignore[assignment]
        bad_userlists.append(u)
    u_missing = UserList()
    del u_missing.data
    bad_userlists.append(u_missing)

    for bad_u in bad_userlists:
        with pytest.raises(StackableGuideError):
            evaluate_stackable_guide_assembly_qc(
                bad_u,
                reduction_plane=plane,
                implant_platforms_lps=plats,
                total_stack_height_mm=18.0,
                inter_tier_seating_gap_mm=0.05,
                thresholds=th,
            )
        with pytest.raises(StackableGuideError):
            evaluate_stackable_guide_assembly_qc(
                valid_anc,
                reduction_plane=plane,
                implant_platforms_lps=bad_u,
                total_stack_height_mm=18.0,
                inter_tier_seating_gap_mm=0.05,
                thresholds=th,
            )

    # Extreme scale base_pts ~ 1e-100 & carrier_pts ~ 1e200 MUST emit 0 RuntimeWarnings!
    anc_extreme = [
        IndexingAnchorSpec("E1", (-2e-100, -1e-100, 0.0), (-2e200, -1e200, 0.0), (0.0, 0.0, 1.0), 1.5),
        IndexingAnchorSpec("E2", (2e-100, -1e-100, 0.0), (2e200, -1e200, 0.0), (0.0, 0.0, 1.0), 1.5),
        IndexingAnchorSpec("E3", (0.0, 2e-100, 0.0), (0.0, 2e200, 0.0), (0.0, 0.0, 1.0), 1.5),
    ]
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("error", RuntimeWarning)
        qc_ext = evaluate_stackable_guide_assembly_qc(
            anc_extreme,
            reduction_plane=plane,
            implant_platforms_lps=plats,
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=th,
        )
        diag_ext = stackable_guide_assembly_diagnostics(qc_ext, case_tag="p2_2_extreme")
    assert len(wrec) == 0
    assert qc_ext.status == "FAIL" and qc_ext.kabsch_rms_mm is not None and math.isfinite(qc_ext.kabsch_rms_mm)
    assert diag_ext["status"] == "FAIL"
    json.dumps(diag_ext, allow_nan=False)


def test_19_p3_1_p3_2_near_antiparallel_se3_review_graph_hygiene_dicom_parity_and_longlong() -> None:
    plane = _base_plane()
    plats = _default_platforms()

    # P3-1: Near-antiparallel 4-pin axes at sin(1e-9) across 20 SE(3) 1000 mm poses (seeds 501..520)
    eps = 1e-9
    pts_p31 = [(-20.0, -10.0, 4.0), (20.0, -10.0, 4.0), (20.0, 10.0, 4.0), (-20.0, 10.0, 4.0)]
    axes_p31 = [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (math.sin(eps), 0.0, -math.cos(eps)),
    ]
    anc_p31 = [IndexingAnchorSpec(f"AP_{i}", pt, pt, ax, 1.5) for i, (pt, ax) in enumerate(zip(pts_p31, axes_p31))]
    th_180 = _base_thresholds(max_anchor_axis_divergence_deg=180.0)
    for seed in [0] + list(range(501, 521)):
        rot, trans = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3(seed, t_norm=1000.0)
        qc_ap = evaluate_stackable_guide_assembly_qc(
            _transform_anchors_se3(anc_p31, rot, trans),
            reduction_plane=_transform_plane_se3(plane, rot, trans),
            implant_platforms_lps=[_apply_se3_point(rot, trans, p) for p in plats],
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=th_180,
        )
        assert qc_ap.status == "PASS"
        assert qc_ap.anchor_tripod_area_mm2 == pytest.approx(800.0, abs=1e-11)
        diag_ap = stackable_guide_assembly_diagnostics(qc_ap, case_tag="p3_1_ap")
        assert diag_ap["status"] == "PASS"

    # P3-2 (a): Strict ReviewGraph runtime type & internal structure hygiene
    qc_ok = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(),
        reduction_plane=plane,
        implant_platforms_lps=plats,
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=_base_thresholds(),
    )

    class SubReviewGraph(ReviewGraph):
        pass

    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(qc_ok, case_tag="rg_sub", review_graph=SubReviewGraph())

    rg_evil_key = ReviewGraph()
    rg_d = object.__getattribute__(rg_evil_key, "__dict__")
    a_val = rg_d.pop("a")
    rg_d[EvilStr("a")] = a_val
    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(qc_ok, case_tag="rg_evil_key", review_graph=rg_evil_key)

    rg_extra = ReviewGraph()
    object.__getattribute__(rg_extra, "__dict__")["extra"] = 1
    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(qc_ok, case_tag="rg_extra", review_graph=rg_extra)

    rg_bad_art = ReviewGraph()
    rg_bad_art.a["fake"] = {"id": "fake"}  # type: ignore[assignment]
    with pytest.raises(StackableGuideStepError):
        stackable_guide_assembly_diagnostics(qc_ok, case_tag="rg_bad_art", review_graph=rg_bad_art)

    # P3-2 (b): Aligned fail-closed DICOM geometry key policy across core QC & diagnostics (zero echo)
    for dkey in ("image_position_patient_mm", "image_orientation_patient"):
        with pytest.raises(StackableGuideError) as e_anc:
            IndexingAnchorSpec(dkey, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.5)
        assert dkey not in str(e_anc.value)

        with pytest.raises(StackableGuideError) as e_asm:
            evaluate_stackable_guide_assembly_qc(
                _equilateral_3pin_anchors(),
                reduction_plane=plane,
                implant_platforms_lps=plats,
                total_stack_height_mm=18.0,
                inter_tier_seating_gap_mm=0.05,
                thresholds=_base_thresholds(),
                assembly_id=dkey,
            )
        assert dkey not in str(e_asm.value)

        with pytest.raises(StackableGuideStepError) as e_tag:
            stackable_guide_assembly_diagnostics(qc_ok, case_tag=dkey)
        assert dkey not in str(e_tag.value)

    # P3-2 (c): np.longlong & np.ulonglong scalar support (LP64 macOS / LLP64 Windows)
    th_ll = _base_thresholds(min_indexing_anchors=np.longlong(3))
    qc_ll = evaluate_stackable_guide_assembly_qc(
        _equilateral_3pin_anchors(),
        reduction_plane=BoneReductionPlaneSpec((0, 0, np.longlong(10)), (0, 0, np.ulonglong(1)), np.longlong(15)),
        implant_platforms_lps=plats,
        total_stack_height_mm=np.longlong(18),
        inter_tier_seating_gap_mm=np.ulonglong(0),
        thresholds=th_ll,
    )
    assert qc_ll.status == "PASS" and type(qc_ll.thresholds.min_indexing_anchors) is int
    diag_ll = stackable_guide_assembly_diagnostics(qc_ll, case_tag="np_longlong")
    assert diag_ll["status"] == "PASS"
    json.dumps(diag_ll, allow_nan=False)


# =============================================================================
# 13. AUDIT_V2140R R3 Delta Remediation Regressions (P1-1, P2-2, P3-1)
# =============================================================================


@pytest.mark.parametrize(
    ("a_mm", "expected_fail"),
    [
        (0.02, False),
        (0.19, False),
        (0.20, True),
        (0.39, True),
        (0.40, True),
        (0.41, True),
    ],
)
def test_20_r3_p1_1_vertical_mirror_cutoff_and_ambiguity_band_se3_stability(
    a_mm: float, expected_fail: bool
) -> None:
    plane = _base_plane()
    plats = _default_platforms()
    th_iso = _base_thresholds(max_anchor_position_mismatch_mm=1.0)
    corners = ((-20.0, -12.5), (20.0, -12.5), (20.0, 12.5), (-20.0, 12.5))
    signs = (-1.0, 1.0, -1.0, 1.0)
    anc_vm = [
        IndexingAnchorSpec(
            f"R3VM_{idx}",
            (x, y, 4.0 + sgn * a_mm),
            (x, y, 4.0 - sgn * a_mm),
            (0.0, 0.0, 1.0),
            1.5,
        )
        for idx, ((x, y), sgn) in enumerate(zip(corners, signs))
    ]

    for seed in [0] + list(range(1, 33)):
        rot, trans = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3(seed, t_norm=1000.0)
        qc = evaluate_stackable_guide_assembly_qc(
            _transform_anchors_se3(anc_vm, rot, trans),
            reduction_plane=_transform_plane_se3(plane, rot, trans),
            implant_platforms_lps=[_apply_se3_point(rot, trans, p) for p in plats],
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=th_iso,
        )
        diag = stackable_guide_assembly_diagnostics(qc, case_tag="r3_p1_1")
        json.dumps(diag, allow_nan=False)
        if expected_fail:
            assert qc.status == "FAIL" and qc.passed is False
            assert qc.improper_reflection_detected is True
            assert qc.failure_reasons == ("IMPROPER_REFLECTION_DETECTED",)
            assert diag["status"] == "FAIL" and diag["improper_reflection_detected"] is True
        else:
            assert qc.status == "PASS" and qc.passed is True
            assert qc.improper_reflection_detected is False
            assert qc.failure_reasons == ()
            assert diag["status"] == "PASS" and diag["improper_reflection_detected"] is False


def test_21_r3_p2_2_malformed_userlist_self_cycle_released_memoryview_and_evillist() -> None:
    valid_anc = _equilateral_3pin_anchors()
    plane = _base_plane()
    plats = _default_platforms()
    th = _base_thresholds()

    # Exact AUDIT_V2140R P2-2 repros: self-referential UserList (RecursionError) & released memoryview (ValueError)
    u_self = UserList()
    u_self.data = u_self  # type: ignore[assignment]

    mv_released = memoryview(b"xyz")
    mv_released.release()
    u_released_mv = UserList()
    u_released_mv.data = mv_released  # type: ignore[assignment]

    u_evil_backing = UserList()
    u_evil_backing.data = EvilList(valid_anc)

    u_extra_attr = UserList(valid_anc)
    u_extra_attr.extra = 1  # type: ignore[attr-defined]

    u_uninit = object.__new__(UserList)

    u_evil_key = UserList(valid_anc)
    raw_u = object.__getattribute__(u_evil_key, "__dict__")
    data_list = raw_u.pop("data")
    raw_u[EvilStr("data")] = data_list

    for bad_u in (u_self, u_released_mv, u_evil_backing, u_extra_attr, u_uninit, u_evil_key):
        with pytest.raises(StackableGuideError):
            evaluate_stackable_guide_assembly_qc(
                bad_u,
                reduction_plane=plane,
                implant_platforms_lps=plats,
                total_stack_height_mm=18.0,
                inter_tier_seating_gap_mm=0.05,
                thresholds=th,
            )
        with pytest.raises(StackableGuideError):
            evaluate_stackable_guide_assembly_qc(
                valid_anc,
                reduction_plane=plane,
                implant_platforms_lps=bad_u,
                total_stack_height_mm=18.0,
                inter_tier_seating_gap_mm=0.05,
                thresholds=th,
            )

    # Legitimate exact UserList with plain list storage MUST still pass in both positions
    qc_ok = evaluate_stackable_guide_assembly_qc(
        UserList(valid_anc),
        reduction_plane=plane,
        implant_platforms_lps=UserList(plats),
        total_stack_height_mm=18.0,
        inter_tier_seating_gap_mm=0.05,
        thresholds=th,
    )
    assert qc_ok.status == "PASS" and qc_ok.failure_reasons == ()


@pytest.mark.parametrize(
    ("eps", "expected_status", "expected_area"),
    [
        (2.0 * math.asin(0.0019), "PASS", 800.0),
        (2.0 * math.asin(0.002), "PASS", 800.0),
        (2.0 * math.asin(0.0021), "FAIL", 800.0 * 0.0021),
    ],
)
def test_22_r3_p3_1_near_antiparallel_cancellation_tolerance_both_sides_se3(
    eps: float, expected_status: str, expected_area: float
) -> None:
    plane = _base_plane()
    plats = _default_platforms()
    pts_p31 = [(-20.0, -10.0, 4.0), (20.0, -10.0, 4.0), (20.0, 10.0, 4.0), (-20.0, 10.0, 4.0)]
    axes_p31 = [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (math.sin(eps), 0.0, -math.cos(eps)),
    ]
    anc_p31 = [IndexingAnchorSpec(f"R3AP_{idx}", pt, pt, ax, 1.5) for idx, (pt, ax) in enumerate(zip(pts_p31, axes_p31))]
    th_180 = _base_thresholds(max_anchor_axis_divergence_deg=180.0)

    areas: List[float] = []
    for seed in [0] + list(range(501, 521)):
        rot, trans = (np.eye(3), np.zeros(3)) if seed == 0 else _random_se3(seed, t_norm=1000.0)
        qc_ap = evaluate_stackable_guide_assembly_qc(
            _transform_anchors_se3(anc_p31, rot, trans),
            reduction_plane=_transform_plane_se3(plane, rot, trans),
            implant_platforms_lps=[_apply_se3_point(rot, trans, p) for p in plats],
            total_stack_height_mm=18.0,
            inter_tier_seating_gap_mm=0.05,
            thresholds=th_180,
        )
        assert qc_ap.status == expected_status
        assert qc_ap.anchor_tripod_area_mm2 is not None
        assert qc_ap.anchor_tripod_area_mm2 == pytest.approx(expected_area, abs=1e-6)
        areas.append(qc_ap.anchor_tripod_area_mm2)
        if expected_status == "PASS":
            assert qc_ap.failure_reasons == ()
        else:
            assert qc_ap.failure_reasons == (
                "ANCHOR_TRIPOD_SPAN_INSUFFICIENT",
                "ANCHOR_TRIPOD_AREA_INSUFFICIENT",
            )
        diag_ap = stackable_guide_assembly_diagnostics(qc_ap, case_tag="r3_p3_1")
        assert diag_ap["status"] == expected_status
        json.dumps(diag_ap, allow_nan=False)
    assert max(areas) - min(areas) < 1e-9
