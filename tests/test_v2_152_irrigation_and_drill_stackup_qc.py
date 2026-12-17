"""V2-152 tests: Surgical guide cooling-irrigation vent alignment & cumulative guided-drill stack-up QC."""
from __future__ import annotations

from collections import UserList, deque
import copy
import dataclasses
import json
import math
from pathlib import Path
import sys
from typing import List, Tuple
import unicodedata

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = str(_ROOT / "slicer" / "ImplantVN")
if _SLICER_PKG not in sys.path:
    sys.path.insert(0, _SLICER_PKG)

import ivn.phi_f06_guard as phi_f06_guard_mod
from ivn import irrigation_drill_stackup_qc as core
from ImplantVNLib.logic import irrigation_drill_stackup_step as step
from ivn.irrigation_drill_stackup_qc import (
    IRRIGATION_STACKUP_FAILURE_REASONS,
    DrillStackupToleranceSpec,
    IrrigationDrillStackupError,
    IrrigationDrillStackupQC,
    IrrigationStackupThresholds,
    SleeveIrrigationVentSpec,
    _scaled_norm3,
    _scaled_unit_vec3,
    evaluate_irrigation_drill_stackup_qc,
)
from ivn.review import Artifact, ReviewGraph, _AuditLogList
from ImplantVNLib.logic.irrigation_drill_stackup_step import (
    IrrigationDrillStackupStepError,
    irrigation_drill_stackup_diagnostics,
)
from ImplantVNLib.logic.real_sample import get_real_bundle


def _default_thresholds() -> IrrigationStackupThresholds:
    """Explicit caller-supplied clinical thresholds (zero defaults inside library)."""
    return IrrigationStackupThresholds(
        min_vent_height_mm=2.0,
        min_vent_width_mm=2.0,
        min_vent_open_area_mm2=6.0,
        max_vent_axial_offset_from_crest_mm=2.5,
        min_sleeve_wall_around_vent_mm=1.0,
        min_worst_case_vital_clearance_mm=1.0,
        max_cumulative_axial_overshoot_mm=1.25,
        max_angular_play_deg=3.0,
        max_apical_lateral_play_mm=0.75,
    )


def _passing_vent_spec(site_id: str = "IMP-46") -> SleeveIrrigationVentSpec:
    # Mandible drilling along -Z: sleeve top z=9, sleeve apical exit z=4, bone crest z=0.
    # Lateral irrigation window centered in corridor at z=2 (spans z in [0.5, 3.5], 100% below sleeve exit).
    return SleeveIrrigationVentSpec(
        site_id=site_id,
        sleeve_coronal_lps=(0.0, 0.0, 9.0),
        sleeve_apical_lps=(0.0, 0.0, 4.0),
        bone_crest_entry_lps=(0.0, 0.0, 0.0),
        sleeve_inner_radius_mm=2.0,
        sleeve_outer_radius_mm=3.0,
        has_irrigation_vent=True,
        vent_clear_radial_span_mm=4.0,
        vent_center_lps=(3.5, 0.0, 2.0),
        vent_width_mm=3.0,
        vent_height_mm=3.0,
        sleeve_wall_remaining_mm=1.5,
    )


def _passing_stackup_spec() -> DrillStackupToleranceSpec:
    return DrillStackupToleranceSpec(
        planned_osteotomy_depth_mm=10.0,
        drill_tip_bevel_mm=0.5,
        drill_stop_to_tip_mm=21.5,
        drill_key_height_mm=2.0,
        guide_seating_axial_tol_mm=0.25,
        sleeve_bonding_axial_tol_mm=0.15,
        key_and_stop_machining_tol_mm=0.10,
        sleeve_radial_play_mm=0.05,
        guided_sleeve_height_mm=5.0,
        planned_apical_vital_clearance_mm=2.5,
    )


def _random_se3_transforms(count: int, *, radius_mm: float = 1000.0, seed: int = 2026152) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(count):
        q, r_mat = np.linalg.qr(rng.normal(size=(3, 3)))
        signs = np.sign(np.diag(r_mat))
        signs[signs == 0.0] = 1.0
        q = q * signs[None, :]
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        t_dir = rng.normal(size=3)
        t_dir = t_dir / np.linalg.norm(t_dir)
        out.append((q, t_dir * radius_mm))
    return out


def _transform_vent(spec: SleeveIrrigationVentSpec, r_mat: np.ndarray, t_vec: np.ndarray) -> SleeveIrrigationVentSpec:
    def _mv(p: Tuple[float, float, float]) -> Tuple[float, float, float]:
        arr = r_mat @ np.asarray(p, dtype=np.float64) + t_vec
        return (float(arr[0]), float(arr[1]), float(arr[2]))

    return dataclasses.replace(
        spec,
        sleeve_coronal_lps=_mv(spec.sleeve_coronal_lps),
        sleeve_apical_lps=_mv(spec.sleeve_apical_lps),
        bone_crest_entry_lps=_mv(spec.bone_crest_entry_lps),
        vent_center_lps=None if spec.vent_center_lps is None else _mv(spec.vent_center_lps),
    )


def test_analytical_well_vented_safe_pass_and_step_governance() -> None:
    vent = _passing_vent_spec()
    stack = _passing_stackup_spec()
    thr = _default_thresholds()
    res = evaluate_irrigation_drill_stackup_qc(vent, stack, thresholds=thr, case_id="IRR-46-PASS")

    assert res.status == "PASS"
    assert res.passed is True
    assert res.failure_reasons == ()
    assert res.evidence_tier == "ESTIMATED"
    assert res.review_mode == "draft_ai"
    assert res.requires_doctor_confirmation is True

    # Verify exact analytical values
    assert abs(res.sleeve_length_mm - 5.0) < 1.0e-12
    assert abs(res.sleeve_exit_to_crest_axial_mm - 4.0) < 1.0e-12
    assert abs(res.coronal_to_crest_mm - 9.0) < 1.0e-12
    assert abs(res.total_drill_reach_mm - 19.5) < 1.0e-12
    assert abs(res.effective_vent_height_mm - 3.0) < 1.0e-12
    assert abs(res.effective_vent_width_mm - 3.0) < 1.0e-12
    assert abs(res.effective_vent_open_area_mm2 - 9.0) < 1.0e-12
    assert abs(res.effective_vent_arc_deg - math.degrees(3.0 / 3.0)) < 1.0e-12
    assert res.vent_to_sleeve_exit_alignment_mm is not None and abs(res.vent_to_sleeve_exit_alignment_mm - 2.0) < 1.0e-12
    assert res.vent_axial_offset_from_crest_mm is not None and abs(res.vent_axial_offset_from_crest_mm - (-2.0)) < 1.0e-12

    exp_theta = math.atan2(2.0 * 0.05, 5.0)
    assert abs(res.angular_play_deg - math.degrees(exp_theta)) < 1.0e-12
    assert abs(res.apical_lateral_play_mm - (0.05 + (19.5 - 2.5) * math.tan(exp_theta))) < 1.0e-12
    assert abs(res.angular_play_axial_shortening_mm - (19.5 * (1.0 - math.cos(exp_theta)))) < 1.0e-12
    assert abs(res.cumulative_axial_overshoot_linear_mm - 1.0) < 1.0e-12
    assert abs(res.cumulative_axial_overshoot_rss_mm - (0.5 + math.hypot(0.25, 0.15, 0.10))) < 1.0e-12
    assert abs(res.worst_case_vital_clearance_mm - 1.5) < 1.0e-12

    # Chairside wrapper accepts both single item and sequence
    diag_single = irrigation_drill_stackup_diagnostics(res, case_tag="IRR-SINGLE")
    assert diag_single["status"] == "PASS"
    assert diag_single["overall_status"] == "PASS"
    assert diag_single["passed"] is True
    assert diag_single["evidence_tier"] == "ESTIMATED"
    assert diag_single["review_mode"] == "draft_ai"
    assert diag_single["requires_doctor_confirmation"] is True
    assert diag_single["approval"] == "not_approved"
    assert diag_single["phi_free"] is True
    assert diag_single["n_sites"] == 1
    assert diag_single["all_failure_reasons"] == []
    json.dumps(diag_single, allow_nan=False, ensure_ascii=False)


def test_all_clinical_failure_modes_and_diagnostics_roundtrip() -> None:
    base_vent = _passing_vent_spec()
    base_stack = _passing_stackup_spec()
    thr = _default_thresholds()

    # 1) Missing irrigation vent
    no_vent = dataclasses.replace(base_vent, has_irrigation_vent=False, vent_center_lps=None, vent_width_mm=0.0, vent_height_mm=0.0)
    r_miss = evaluate_irrigation_drill_stackup_qc(no_vent, base_stack, thresholds=thr, case_id="MISS-1")
    assert r_miss.status == "FAIL"
    assert r_miss.failure_reasons == ("IRRIGATION_VENT_MISSING",)
    assert r_miss.vent_to_sleeve_exit_alignment_mm is None
    assert r_miss.vent_axial_offset_from_crest_mm is None
    assert r_miss.effective_vent_height_mm == 0.0
    assert irrigation_drill_stackup_diagnostics(r_miss)["all_failure_reasons"] == ["IRRIGATION_VENT_MISSING"]

    # 2) Undersized pinhole vent (0.4 x 0.4 mm -> area 0.16 mm^2)
    pinhole = dataclasses.replace(base_vent, vent_width_mm=0.4, vent_height_mm=0.4)
    r_small = evaluate_irrigation_drill_stackup_qc(pinhole, base_stack, thresholds=thr, case_id="SMALL-1")
    assert r_small.status == "FAIL"
    assert r_small.failure_reasons == ("IRRIGATION_VENT_TOO_SMALL",)
    assert irrigation_drill_stackup_diagnostics(r_small)["all_failure_reasons"] == ["IRRIGATION_VENT_TOO_SMALL"]

    # 3) Misaligned vent sitting ABOVE sleeve top (z=10.5 -> s_vent=-6.5, completely above sleeve exit!)
    above_sleeve = dataclasses.replace(base_vent, vent_center_lps=(3.5, 0.0, 10.5))
    r_mis = evaluate_irrigation_drill_stackup_qc(above_sleeve, base_stack, thresholds=thr, case_id="MIS-1")
    assert r_mis.status == "FAIL"
    assert "IRRIGATION_VENT_MISALIGNED_FROM_CREST" in r_mis.failure_reasons
    assert r_mis.effective_vent_height_mm == 0.0
    assert abs((r_mis.vent_axial_offset_from_crest_mm or 0.0) - (-10.5)) < 1.0e-12
    assert "IRRIGATION_VENT_MISALIGNED_FROM_CREST" in irrigation_drill_stackup_diagnostics(r_mis)["all_failure_reasons"]

    # 4) Overly wide vent weakening sleeve collar wall (0.4 mm < 1.0 mm)
    thin_wall = dataclasses.replace(base_vent, sleeve_wall_remaining_mm=0.4)
    r_wall = evaluate_irrigation_drill_stackup_qc(thin_wall, base_stack, thresholds=thr, case_id="WALL-1")
    assert r_wall.status == "FAIL"
    assert r_wall.failure_reasons == ("SLEEVE_WALL_WEAKENED_BY_VENT",)
    assert irrigation_drill_stackup_diagnostics(r_wall)["all_failure_reasons"] == ["SLEEVE_WALL_WEAKENED_BY_VENT"]

    # 5 & 6) Nominal-safe 2.0 mm clearance defeated by bevel (0.8) + seating (0.5) + bonding (0.3) + stop (0.2) = 1.8 mm!
    # Residual worst-case vital clearance = 2.0 - 1.8 = 0.2 mm < 1.0 mm; linear overshoot 1.8 mm > 1.25 mm.
    stack_unsafe = DrillStackupToleranceSpec(
        planned_osteotomy_depth_mm=10.0,
        drill_tip_bevel_mm=0.8,
        drill_stop_to_tip_mm=21.8,
        drill_key_height_mm=2.0,
        guide_seating_axial_tol_mm=0.5,
        sleeve_bonding_axial_tol_mm=0.3,
        key_and_stop_machining_tol_mm=0.2,
        sleeve_radial_play_mm=0.05,
        guided_sleeve_height_mm=5.0,
        planned_apical_vital_clearance_mm=2.0,
    )
    r_ov = evaluate_irrigation_drill_stackup_qc(base_vent, stack_unsafe, thresholds=thr, case_id="OVERSHOOT-1")
    assert r_ov.status == "FAIL"
    assert r_ov.failure_reasons == ("CUMULATIVE_OVERSHOOT_EXCEEDED", "WORST_CASE_VITAL_CLEARANCE_VIOLATION")
    assert abs(r_ov.cumulative_axial_overshoot_linear_mm - 1.8) < 1.0e-12
    assert abs(r_ov.worst_case_vital_clearance_mm - 0.2) < 1.0e-12
    assert irrigation_drill_stackup_diagnostics(r_ov)["all_failure_reasons"] == [
        "CUMULATIVE_OVERSHOOT_EXCEEDED",
        "WORST_CASE_VITAL_CLEARANCE_VIOLATION",
    ]

    # 7 & 8) Short sleeve (2.0 mm) + loose radial play (0.25 mm) -> angular play 14.036 deg & huge apical lateral play!
    stack_loose = dataclasses.replace(base_stack, guided_sleeve_height_mm=2.0, sleeve_radial_play_mm=0.25)
    r_play = evaluate_irrigation_drill_stackup_qc(base_vent, stack_loose, thresholds=thr, case_id="PLAY-1")
    assert r_play.status == "FAIL"
    assert r_play.failure_reasons == ("DRILL_ANGULAR_PLAY_EXCEEDED", "APICAL_LATERAL_PLAY_EXCEEDED")
    assert abs(r_play.angular_play_deg - math.degrees(math.atan2(0.5, 2.0))) < 1.0e-12
    assert r_play.apical_lateral_play_mm > 4.0
    assert irrigation_drill_stackup_diagnostics(r_play)["all_failure_reasons"] == [
        "DRILL_ANGULAR_PLAY_EXCEEDED",
        "APICAL_LATERAL_PLAY_EXCEEDED",
    ]

    short = dataclasses.replace(base_stack, drill_stop_to_tip_mm=21.0)
    r_short = evaluate_irrigation_drill_stackup_qc(base_vent, short, thresholds=thr)
    assert irrigation_drill_stackup_diagnostics(r_short)["all_failure_reasons"] == ["DRILL_STOP_PLAN_MISMATCH"]
    # All canonical failure reasons were exercised and validated through diagnostics
    all_seen = set(r_miss.failure_reasons) | set(r_small.failure_reasons) | set(r_mis.failure_reasons) | set(
        r_wall.failure_reasons
    ) | set(r_ov.failure_reasons) | set(r_play.failure_reasons)
    assert all_seen | set(r_short.failure_reasons) == set(IRRIGATION_STACKUP_FAILURE_REASONS)


def test_se3_1000mm_16x_invariance_and_exact_ulp_boundary_stability() -> None:
    # Oblique drill axis with partial sleeve overlap so EVERY geometric projection is non-trivial
    vent = SleeveIrrigationVentSpec(
        site_id="OBL-46",
        sleeve_coronal_lps=(1.2, -2.5, 10.4),
        sleeve_apical_lps=(2.7, -1.0, 5.8),
        bone_crest_entry_lps=(3.9, 0.2, 2.12),
        sleeve_inner_radius_mm=2.1,
        sleeve_outer_radius_mm=3.2,
        has_irrigation_vent=True,
        vent_clear_radial_span_mm=4.0,
        vent_center_lps=(6.0, 0.4, 3.8),
        vent_width_mm=3.2,
        vent_height_mm=2.8,
        sleeve_wall_remaining_mm=1.35,
    )
    stack = dataclasses.replace(
        _passing_stackup_spec(), drill_stop_to_tip_mm=math.hypot(2.7, 2.7, 8.28) + 12.5
    )
    thr = _default_thresholds()
    ref = evaluate_irrigation_drill_stackup_qc(vent, stack, thresholds=thr, case_id="SE3-REF")
    assert ref.status == "PASS"

    for r_mat, t_vec in _random_se3_transforms(16, radius_mm=1000.0):
        got = evaluate_irrigation_drill_stackup_qc(_transform_vent(vent, r_mat, t_vec), stack, thresholds=thr, case_id="SE3-MOV")
        assert got.status == ref.status
        assert got.failure_reasons == ref.failure_reasons
        for fname in (
            "sleeve_length_mm",
            "sleeve_exit_to_crest_axial_mm",
            "coronal_to_crest_mm",
            "total_drill_reach_mm",
            "effective_vent_height_mm",
            "effective_vent_width_mm",
            "effective_vent_open_area_mm2",
            "effective_vent_arc_deg",
            "vent_to_sleeve_exit_alignment_mm",
            "vent_axial_offset_from_crest_mm",
            "angular_play_deg",
            "angular_play_axial_shortening_mm",
            "apical_lateral_play_mm",
            "cumulative_axial_overshoot_linear_mm",
            "cumulative_axial_overshoot_rss_mm",
            "worst_case_vital_clearance_mm",
        ):
            assert abs(float(getattr(got, fname)) - float(getattr(ref, fname))) < 1.0e-11, fname

    # Exact-boundary thresholds set identically to measured metrics -> 16/16 PASS under SE(3) 1000 mm!
    exact_thr = IrrigationStackupThresholds(
        min_vent_height_mm=ref.effective_vent_height_mm,
        min_vent_width_mm=ref.effective_vent_width_mm,
        min_vent_open_area_mm2=ref.effective_vent_open_area_mm2,
        max_vent_axial_offset_from_crest_mm=abs(float(ref.vent_axial_offset_from_crest_mm)),
        min_sleeve_wall_around_vent_mm=vent.sleeve_wall_remaining_mm,
        min_worst_case_vital_clearance_mm=ref.worst_case_vital_clearance_mm,
        max_cumulative_axial_overshoot_mm=ref.cumulative_axial_overshoot_linear_mm,
        max_angular_play_deg=ref.angular_play_deg,
        max_apical_lateral_play_mm=ref.apical_lateral_play_mm,
    )
    assert evaluate_irrigation_drill_stackup_qc(vent, stack, thresholds=exact_thr).status == "PASS"
    for r_mat, t_vec in _random_se3_transforms(16, radius_mm=1000.0, seed=55152):
        assert evaluate_irrigation_drill_stackup_qc(_transform_vent(vent, r_mat, t_vec), stack, thresholds=exact_thr).status == "PASS"


def test_1e200_1e320_norm_safety_and_strict_validation() -> None:
    # Scale-safe 3D norm & unit vector helpers handle 1e200 and subnormal 1e-320 without overflow/underflow
    assert abs(_scaled_norm3((3.0e200, 4.0e200, 0.0)) - 5.0e200) <= 1.0e186
    assert abs(_scaled_norm3((3.0e-320, 4.0e-320, 0.0)) - 5.0e-320) <= 1.0e-323
    assert _scaled_unit_vec3((0.0, 0.0, 1.0e200), "big") == (0.0, 0.0, 1.0)
    assert _scaled_unit_vec3((0.0, 0.0, 1.0e-320), "tiny") == (0.0, 0.0, 1.0)

    # Subnormal 1e-320 perturbation on valid geometry works cleanly
    sub_vent = dataclasses.replace(_passing_vent_spec(), sleeve_coronal_lps=(1.0e-320, 0.0, 9.0))
    assert evaluate_irrigation_drill_stackup_qc(sub_vent, _passing_stackup_spec(), thresholds=_default_thresholds()).status == "PASS"

    # Fail-closed on 1e200 point coordinates, degenerate 1e-320 sleeve, 10**400, NaN, Inf, bool, UserList/deque/EvilList
    class EvilList(list):
        pass

    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), sleeve_coronal_lps=(0.0, 0.0, 1.0e200))
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), sleeve_coronal_lps=(0.0, 0.0, 4.0 + 1.0e-320))
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), sleeve_coronal_lps=(10**400, 0.0, 9.0))
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), sleeve_coronal_lps=(float("nan"), 0.0, 9.0))
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), sleeve_coronal_lps=(True, 0.0, 9.0))
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), sleeve_coronal_lps=UserList([0.0, 0.0, 9.0]))
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), sleeve_coronal_lps=deque([0.0, 0.0, 9.0]))
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), sleeve_outer_radius_mm=2.0)  # <= inner radius 2.0
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), bone_crest_entry_lps=(0.0, 0.0, 12.0))  # coronal to sleeve!
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), has_irrigation_vent=True, vent_center_lps=None)
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_stackup_spec(), guided_sleeve_height_mm=0.0)
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_stackup_spec(), drill_tip_bevel_mm=np.bool_(True))

    ok = evaluate_irrigation_drill_stackup_qc(_passing_vent_spec(), _passing_stackup_spec(), thresholds=_default_thresholds())
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics([])
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(EvilList([ok]))
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(UserList([ok]))

    # NFC/NFD & NFKC duplicate site_id rejection across qc_results
    q_nfc = evaluate_irrigation_drill_stackup_qc(
        _passing_vent_spec(unicodedata.normalize("NFC", "Răng-46")), _passing_stackup_spec(), thresholds=_default_thresholds()
    )
    q_nfd = evaluate_irrigation_drill_stackup_qc(
        _passing_vent_spec(unicodedata.normalize("NFD", "Răng-46")), _passing_stackup_spec(), thresholds=_default_thresholds()
    )
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics([q_nfc, q_nfd])

    q_ascii = evaluate_irrigation_drill_stackup_qc(_passing_vent_spec("IMP-46"), _passing_stackup_spec(), thresholds=_default_thresholds())
    q_fullw = evaluate_irrigation_drill_stackup_qc(_passing_vent_spec("\uff29\uff2d\uff30-46"), _passing_stackup_spec(), thresholds=_default_thresholds())
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics([q_ascii, q_fullw])


def test_tamper_forged_pass_evilstr_property_and_monkeypatch_immunity(monkeypatch: pytest.MonkeyPatch) -> None:
    thr = _default_thresholds()
    bad_stack = dataclasses.replace(_passing_stackup_spec(), drill_tip_bevel_mm=0.8, guide_seating_axial_tol_mm=0.5, sleeve_bonding_axial_tol_mm=0.3, key_and_stop_machining_tol_mm=0.2, planned_apical_vital_clearance_mm=2.0)
    fail_res = evaluate_irrigation_drill_stackup_qc(_passing_vent_spec(), bad_stack, thresholds=thr, case_id="FAIL-BASE")
    assert fail_res.status == "FAIL"

    # 1) dataclasses.replace forging PASS blocked
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(fail_res, status="PASS", passed=True, failure_reasons=())

    # 2) Subtle scalar forgery blocked by validate & diagnostics
    forged_clr = copy.copy(fail_res)
    object.__setattr__(forged_clr, "worst_case_vital_clearance_mm", 1.5)
    with pytest.raises(IrrigationDrillStackupError):
        forged_clr.validate()
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(forged_clr)

    # 3) EvilStr & subclass @property attacks blocked
    class EvilStr(str):
        def __str__(self) -> str:
            return "IMP-SAFE"

    with pytest.raises(IrrigationDrillStackupError):
        _passing_vent_spec(site_id=EvilStr("IMP-46"))

    class SubQC(IrrigationDrillStackupQC):
        @property
        def status(self) -> str:  # type: ignore[override]
            return "PASS"

    sub_obj = object.__new__(SubQC)
    sub_obj.__dict__.update(fail_res.__dict__)
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(sub_obj)

    evil_dict_obj = copy.copy(fail_res)
    evil_dict_obj.__dict__[EvilStr("extra")] = 1
    with pytest.raises(IrrigationDrillStackupError):
        evil_dict_obj.validate()
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(evil_dict_obj)

    # 4) Quadruple .validate() monkeypatch + post-import phi_f06_guard module monkeypatch -> STILL BLOCKED!
    forged_pass = copy.copy(fail_res)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())

    monkeypatch.setattr(IrrigationDrillStackupQC, "validate", lambda self: None)
    monkeypatch.setattr(SleeveIrrigationVentSpec, "validate", lambda self: None)
    monkeypatch.setattr(DrillStackupToleranceSpec, "validate", lambda self: None)
    monkeypatch.setattr(IrrigationStackupThresholds, "validate", lambda self: None)
    monkeypatch.setattr(phi_f06_guard_mod, "validate_clean_identifier", lambda v, **kw: str(v))
    monkeypatch.setattr(phi_f06_guard_mod, "validate_clean_nested_payload", lambda p, **kw: None)

    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(forged_pass)
    ok_res = evaluate_irrigation_drill_stackup_qc(_passing_vent_spec(), _passing_stackup_spec(), thresholds=thr)
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(ok_res, case_tag="PatientBirthDate=20000101")


def test_phi_dicom_f06_zero_echo_and_clean_vietnamese_ids() -> None:
    thr = _default_thresholds()
    vent = _passing_vent_spec()
    stack = _passing_stackup_spec()
    ok_res = evaluate_irrigation_drill_stackup_qc(vent, stack, thresholds=thr, case_id="CLEAN-1")

    bad_payloads = [
        "PatientName=NguyenVanA",
        "PatientBirthDate=20000101",
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "D.O.B=19900101",
        "Số điện thoại: 0912345678",
        "1234567890123",
        "SITEhu_850",
        "SITEd2",
        "850GV",
        "mật độ xương",
    ]
    for bad in bad_payloads:
        with pytest.raises(IrrigationDrillStackupError) as exc_case:
            evaluate_irrigation_drill_stackup_qc(vent, stack, thresholds=thr, case_id=bad)
        assert bad not in str(exc_case.value) and exc_case.value.__cause__ is None

        with pytest.raises(IrrigationDrillStackupError) as exc_site:
            _passing_vent_spec(site_id=bad)
        assert bad not in str(exc_site.value) and exc_site.value.__cause__ is None

        with pytest.raises(IrrigationDrillStackupStepError) as exc_step:
            irrigation_drill_stackup_diagnostics(ok_res, case_tag=bad)
        assert bad not in str(exc_step.value) and exc_step.value.__cause__ is None

    # Clean Vietnamese & technical IDs MUST pass cleanly!
    vn_vent = _passing_vent_spec(site_id="Hàm dưới: răng 46")
    res_vn = evaluate_irrigation_drill_stackup_qc(vn_vent, stack, thresholds=thr, case_id="Hàm dưới: răng 46")
    assert res_vn.status == "PASS"
    diag_vn = irrigation_drill_stackup_diagnostics(res_vn, case_tag="huấn_luyện_mô_hình")
    assert diag_vn["status"] == "PASS" and diag_vn["phi_free"] is True
    assert diag_vn["sites"][0]["site_id"] == "Hàm dưới: răng 46"
    for tech in ("IMP-46", "QUAD_1", "SITE_ID_4", "adobe"):
        assert irrigation_drill_stackup_diagnostics(res_vn, case_tag=tech)["case_tag"] == tech


def test_review_graph_immutability_and_real_lower_upper_bundles() -> None:
    rg = ReviewGraph()
    rg.add(Artifact("case_root", "case", state="draft_ai"))
    rg.add(Artifact("guide_qc", "guide", state="draft_ai", depends_on=["case_root"]))
    snap_a = copy.deepcopy(rg.a)
    snap_log = copy.deepcopy(rg.log)

    thr = _default_thresholds()
    stack = _passing_stackup_spec()

    # Multi-site PASS & error paths leave ReviewGraph 100% immutable
    q1 = evaluate_irrigation_drill_stackup_qc(_passing_vent_spec("IMP-36"), stack, thresholds=thr, case_id="MULTI-1")
    q2 = evaluate_irrigation_drill_stackup_qc(_passing_vent_spec("IMP-46"), stack, thresholds=thr, case_id="MULTI-1")
    diag_multi = irrigation_drill_stackup_diagnostics([q1, q2], case_tag="MULTI-PASS", review_graph=rg)
    assert diag_multi["status"] == "PASS" and diag_multi["n_sites"] == 2
    assert rg.a == snap_a and rg.log == snap_log

    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics([q1, q2], case_tag="PatientName=Leak", review_graph=rg)
    assert rg.a == snap_a and rg.log == snap_log

    # Local sample mesh centroids with synthetic vent and drill dimensions: real_lower (mandible, drilling -Z) & real_upper (maxilla, drilling +Z)
    for case_key, drill_sign in (("real_lower", -1.0), ("real_upper", 1.0)):
        bundle = get_real_bundle(case_key)
        assert len(bundle.meshes) >= 1
        verts = np.asarray(bundle.meshes[0].vertices_lps, dtype=np.float64)
        crest = np.mean(verts, axis=0)
        u_drill = np.array([0.0, 0.0, drill_sign], dtype=np.float64)
        p_api = crest - 4.0 * u_drill
        p_cor = crest - 9.0 * u_drill
        p_vent = crest - 2.0 * u_drill + np.array([3.5, 0.0, 0.0], dtype=np.float64)

        real_vent = SleeveIrrigationVentSpec(
            site_id=f"{case_key}-R46",
            sleeve_coronal_lps=tuple(p_cor.tolist()),
            sleeve_apical_lps=tuple(p_api.tolist()),
            bone_crest_entry_lps=tuple(crest.tolist()),
            sleeve_inner_radius_mm=2.0,
            sleeve_outer_radius_mm=3.0,
            has_irrigation_vent=True,
            vent_clear_radial_span_mm=4.0,
            vent_center_lps=tuple(p_vent.tolist()),
            vent_width_mm=3.0,
            vent_height_mm=3.0,
            sleeve_wall_remaining_mm=1.5,
        )
        qc_real = evaluate_irrigation_drill_stackup_qc(real_vent, stack, thresholds=thr, case_id=f"IRR-{case_key.upper()}")
        assert qc_real.status == "PASS"
        assert abs(qc_real.worst_case_vital_clearance_mm - 1.5) < 1.0e-12

        r_mat, t_vec = _random_se3_transforms(1, radius_mm=1000.0, seed=1520)[0]
        qc_moved = evaluate_irrigation_drill_stackup_qc(
            _transform_vent(real_vent, r_mat, t_vec), stack, thresholds=thr, case_id=f"IRR-{case_key.upper()}-SE3"
        )
        assert qc_moved.status == "PASS"
        assert abs(qc_moved.apical_lateral_play_mm - qc_real.apical_lateral_play_mm) < 1.0e-11
        assert abs(qc_moved.effective_vent_open_area_mm2 - qc_real.effective_vent_open_area_mm2) < 1.0e-11

        blocked = dataclasses.replace(real_vent, vent_center_lps=tuple(p_vent + 4.0 * u_drill))
        replay = evaluate_irrigation_drill_stackup_qc(blocked, stack, thresholds=thr)
        assert replay.status == "FAIL" and replay.effective_vent_open_area_mm2 == 0.0
        assert irrigation_drill_stackup_diagnostics(replay, review_graph=rg)["status"] == "FAIL"

        diag_real = irrigation_drill_stackup_diagnostics([qc_real], case_tag=case_key, review_graph=rg)
        assert diag_real["status"] == "PASS" and diag_real["phi_free"] is True
        assert diag_real["evidence_tier"] == "ESTIMATED" and diag_real["requires_doctor_confirmation"] is True
        assert rg.a == snap_a and rg.log == snap_log


def _qc(*, vent=None, stack=None, thresholds=None, case="IRR-46"):
    return evaluate_irrigation_drill_stackup_qc(
        vent or _passing_vent_spec(), stack or _passing_stackup_spec(),
        thresholds=thresholds or _default_thresholds(), case_id=case,
    )


@pytest.mark.parametrize("changes", [
    {"vent_center_lps": (3.5, 0, -2)},
    {"vent_center_lps": (3.5, 0, -1.5)},  # just touches crest
    {"vent_center_lps": (3.5, 0, 5.5)},   # just touches sleeve exit
    {"vent_center_lps": (1000, 0, 2)},
    {"vent_center_lps": (0, 0, 2)},
    {"vent_center_lps": (2.5, 0, 2), "vent_clear_radial_span_mm": 5. + 1e-13},
    {"vent_clear_radial_span_mm": 2.9},  # inner end 2.05 > lumen radius 2
    {"vent_clear_radial_span_mm": 0},
    {"vent_width_mm": 0, "vent_height_mm": 0},
    {"vent_width_mm": 0},
    {"vent_height_mm": 0},
])
def test_no_opening_fails_even_with_zero_minima(changes):
    thresholds = dataclasses.replace(
        _default_thresholds(), min_vent_height_mm=0, min_vent_width_mm=0,
        min_vent_open_area_mm2=0, max_vent_axial_offset_from_crest_mm=10,
    )
    result = _qc(vent=dataclasses.replace(_passing_vent_spec(), **changes), thresholds=thresholds)
    if changes.get("vent_width_mm") != 0:
        assert result.effective_vent_height_mm == 0
    assert result.effective_vent_open_area_mm2 == result.effective_vent_arc_deg == 0
    assert "IRRIGATION_VENT_TOO_SMALL" in result.failure_reasons
    assert result.status == irrigation_drill_stackup_diagnostics(result)["status"] == "FAIL"


@pytest.mark.parametrize("rho,span,open_path", [
    (1e-6, 10., False),      # crosses the axis
    (1000., 2000., False),  # reaches the axis but has no adjacent wall
    (1000., 1998., False),  # nonnegative inner radius alone is insufficient
    (1.75, 3., False),      # centre in lumen, despite spanning both surfaces
    (2.5, 5.01, False),     # centre in wall but cut extends through the axis
    (2.5, 5., True),        # exact axis contact after rigid projection
    (2.5, 1., True),        # exact [2, 3] wall bridge
    (3.5, 3., True),        # adjacent cut exactly reaches the lumen
    (3.5, 4., True),        # original open corridor
    (4., 4., True),         # outer limit of the adjacent wall
    (4.01, 4.1, False),     # outside that limit, even with a full bridge
])
def test_radial_window_invariant_under_rigid_motion(rho, span, open_path):
    vent = dataclasses.replace(
        _passing_vent_spec(), vent_center_lps=(rho, 0., 2.), vent_clear_radial_span_mm=span,
    )
    poses = [vent]
    for distance in (1000., 3000., 5000.):
        poses.extend(_transform_vent(vent, r, t) for r, t in _random_se3_transforms(
            4, radius_mm=distance, seed=152 + int(distance),
        ))
    for moved in poses:
        result = _qc(vent=moved)
        diag = irrigation_drill_stackup_diagnostics(result)
        assert result.passed is diag["passed"] is open_path
        assert result.effective_vent_open_area_mm2 == (9. if open_path else 0.)
        assert diag["sites"][0]["effective_vent_open_area_mm2"] == result.effective_vent_open_area_mm2
        assert ("IRRIGATION_VENT_TOO_SMALL" in result.failure_reasons) is (not open_path)
        assert result.worst_case_vital_clearance_mm == 1.5
        assert result.total_drill_reach_mm == pytest.approx(19.5, abs=1e-11)


def test_remote_radial_span_cannot_replay_passing_metrics(monkeypatch):
    forged = _qc()
    vars(forged.vent_spec).update(vent_center_lps=(1000., 0., 2.), vent_clear_radial_span_mm=2000.)
    with pytest.raises(IrrigationDrillStackupError):
        forged.validate()
    monkeypatch.setattr(IrrigationDrillStackupQC, "validate", lambda self: None)
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics(forged)


def test_corridor_partial_clips_both_ends_and_arc_saturation():
    vent = _passing_vent_spec()
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(vent, vent_clear_radial_span_mm=None)
    for z in (0.5, 3.5):
        clipped = _qc(vent=dataclasses.replace(vent, vent_center_lps=(3.5, 0, z)))
        assert clipped.effective_vent_height_mm == 2
        assert clipped.effective_vent_open_area_mm2 == 6
    for height, expected in ((3, 3), (20, 4)):
        wide = _qc(vent=dataclasses.replace(vent, vent_height_mm=height, vent_width_mm=10000))
        assert wide.effective_vent_arc_deg == 360
        assert wide.effective_vent_width_mm == math.tau * 3
        assert wide.effective_vent_open_area_mm2 == math.tau * 3 * expected
        assert irrigation_drill_stackup_diagnostics(wide)["sites"][0]["effective_vent_height_mm"] == expected


def test_nominal_key_stop_and_tip_bind_reach_and_overshoot():
    for changes in ({"drill_stop_to_tip_mm": 23.5}, {"drill_key_height_mm": 0}):
        long = _qc(stack=dataclasses.replace(_passing_stackup_spec(), **changes))
        assert long.total_drill_reach_mm == 21.5
        assert long.cumulative_axial_overshoot_linear_mm == 3
        assert long.cumulative_axial_overshoot_rss_mm == pytest.approx(2.5 + math.hypot(.25, .15, .1))
        assert long.worst_case_vital_clearance_mm == -.5
        assert "DRILL_STOP_PLAN_MISMATCH" in long.failure_reasons
        assert long.status == irrigation_drill_stackup_diagnostics(long)["status"] == "FAIL"
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_stackup_spec(), drill_stop_to_tip_mm=2)
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_stackup_spec(), drill_key_height_mm=-1)


def test_unsupported_guidance_and_off_axis_crest_rejected(monkeypatch):
    loose = dataclasses.replace(_passing_stackup_spec(), sleeve_radial_play_mm=.15)
    assert _qc(stack=loose).apical_lateral_play_mm == pytest.approx(1.17)
    with pytest.raises(IrrigationDrillStackupError):
        _qc(stack=dataclasses.replace(loose, guided_sleeve_height_mm=10))
    with pytest.raises(IrrigationDrillStackupError):
        dataclasses.replace(_passing_vent_spec(), bone_crest_entry_lps=(12, 0, 0))
    invalid = [_qc() for _ in range(4)]
    vars(invalid[0].vent_spec)["bone_crest_entry_lps"] = (12., 0., 0.)
    vars(invalid[1].stackup_spec)["guided_sleeve_height_mm"] = 10.
    vars(invalid[2].stackup_spec)["drill_stop_to_tip_mm"] = 23.5
    vars(invalid[3].vent_spec)["vent_clear_radial_span_mm"] = None
    for cls in (IrrigationDrillStackupQC, DrillStackupToleranceSpec, SleeveIrrigationVentSpec, IrrigationStackupThresholds):
        monkeypatch.setattr(cls, "validate", lambda self: None)
    for forged in invalid:
        with pytest.raises(IrrigationDrillStackupStepError):
            irrigation_drill_stackup_diagnostics(forged)


def test_graph_strict_ownership_exact_storage_and_raw_key_checks():
    result = _qc()

    class EvilStr(str):
        def __eq__(self, other):
            raise AssertionError("unsafe key comparison")

        __hash__ = str.__hash__

    class DerivedGraph(ReviewGraph):
        pass

    def rejected(g):
        with pytest.raises(IrrigationDrillStackupStepError):
            irrigation_drill_stackup_diagnostics(result, review_graph=g)

    rejected(DerivedGraph())
    for changes in ({"extra": True}, {"_log_entries": []}, {"_log_entries": ReviewGraph().log}, {"_events": ()}):
        g = ReviewGraph()
        vars(g).update(changes)
        rejected(g)
    g = ReviewGraph()
    g.__dict__ = {"a": {}, "log": []}
    rejected(g)
    g = ReviewGraph()
    del g._events
    rejected(g)
    g = ReviewGraph()
    g.__dict__ = {EvilStr(k): v for k, v in vars(g).items()}
    rejected(g)
    g = ReviewGraph()
    g.add(Artifact("root", "case", state="draft_ai"))
    g.a = {EvilStr(k): v for k, v in g.a.items()}
    rejected(g)
    g = ReviewGraph()
    vars(g.log)["_owner"] = ReviewGraph()
    rejected(g)


def test_graph_descriptors_never_invoked(monkeypatch):
    g = ReviewGraph()
    result = _qc()
    log_type = type(g.log)

    def trap(self):
        raise AssertionError("unexpected descriptor invocation")

    for cls, name in ((ReviewGraph, "log"), (ReviewGraph, "a"), (ReviewGraph, "_events"),
                      (log_type, "_owner"), (log_type, "extra")):
        with monkeypatch.context() as patch:
            patch.setattr(cls, name, property(trap), raising=False)
            with pytest.raises(IrrigationDrillStackupStepError):
                irrigation_drill_stackup_diagnostics(result, review_graph=g)
    with monkeypatch.context() as patch:
        patch.delattr(ReviewGraph, "log")
        with pytest.raises(IrrigationDrillStackupStepError):
            irrigation_drill_stackup_diagnostics(result, review_graph=g)
    assert irrigation_drill_stackup_diagnostics(result, review_graph=g)["passed"]


def _reject_graph(graph):
    with pytest.raises(IrrigationDrillStackupStepError) as exc:
        irrigation_drill_stackup_diagnostics(_qc(), review_graph=graph)
    assert "do-not-echo" not in str(exc.value) and exc.value.__cause__ is None


@pytest.mark.parametrize("cls,method", [
    (_AuditLogList, "__delitem__"), (ReviewGraph, "add"), (ReviewGraph, "new_version"),
])
def test_review_class_deletions_and_replacements(monkeypatch, cls, method):
    graph = ReviewGraph()
    with monkeypatch.context() as patch:
        patch.delattr(cls, method)
        _reject_graph(graph)
    monkeypatch.setattr(cls, method, None)
    _reject_graph(graph)


def test_review_class_namespace_and_mro_are_pinned(monkeypatch):
    graph = ReviewGraph()
    for cls, name, value in (
        (_AuditLogList, "__getattribute__", None), (_AuditLogList, "__iter__", None),
        (_AuditLogList, "__len__", None), (_AuditLogList, "tampered", None),
        (ReviewGraph, "tampered", 123), (Artifact, "version", 2),
        (Artifact, "id", property(lambda self: pytest.fail("descriptor dispatched"))),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(cls, name, value, raising=False)
            _reject_graph(graph)

    class ForeignBase(list):
        __slots__ = ()
        _owner = property(lambda self: pytest.fail("inherited descriptor dispatched"))

    original_bases = _AuditLogList.__bases__
    try:
        _AuditLogList.__bases__ = (ForeignBase,)
        _reject_graph(graph)
    finally:
        _AuditLogList.__bases__ = original_bases
    assert irrigation_drill_stackup_diagnostics(_qc(), review_graph=graph)["passed"]


@pytest.mark.parametrize("corrupt", [
    pytest.param(lambda g: vars(g.log).update(extra=1), id="extra-log-attribute"),
    pytest.param(lambda g: list.append(g.log, object()), id="appended-log-object"),
    pytest.param(lambda g: g._events.append(object()), id="appended-event-object"),
    pytest.param(lambda g: list.__setitem__(g.log, 0, object()), id="replaced-log-object"),
    pytest.param(lambda g: g._events.__setitem__(0, object()), id="replaced-event-object"),
    pytest.param(lambda g: g._events.clear(), id="cleared-events"),
    pytest.param(lambda g: g.log[0].update(note="do-not-echo"), id="log-note"),
    pytest.param(lambda g: g._events[0].update(artifact="do-not-echo"), id="event-id"),
    pytest.param(lambda g: g._events[0].update(version=True), id="event-version"),
    pytest.param(lambda g: setattr(g.a["root"], "id", "do-not-echo"), id="artifact-id"),
    pytest.param(lambda g: g.a.update(wrong_key=g.a["root"]), id="wrong-artifact-key"),
    pytest.param(lambda g: g._artifact_specs.clear(), id="missing-spec"),
    pytest.param(lambda g: g._artifact_specs.update(root=("case", [])), id="spec-dependencies"),
    pytest.param(lambda g: g._artifact_specs.update(root=("do-not-echo", ())), id="spec-kind"),
    pytest.param(lambda g: g._version_bump_ns.update(root=True), id="boolean-bump"),
    pytest.param(lambda g: g._version_bump_ns.update(root=-1), id="negative-bump"),
    pytest.param(lambda g: g._retired_decision_seals.add(object()), id="retired-seal"),
    pytest.param(lambda g: g._chain_bindings.update({"do-not-echo": {}}), id="chain-key"),
    pytest.param(lambda g: g._chain_bindings.update({(("root", True),): {}}), id="chain-version"),
    pytest.param(lambda g: g._chain_bindings.update({(("root", 1),): []}), id="binding-type"),
    pytest.param(lambda g: g._chain_bindings.update({(("root", 1),): {"locked": object()}}), id="binding-fields"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", ""), id="empty-nonce"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "0" * 31), id="short-nonce"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "A" * 32), id="uppercase-nonce"),
    pytest.param(lambda g: setattr(g, "_graph_nonce", "g" * 32), id="nonhex-nonce"),
])
def test_review_raw_state_and_record_parity(corrupt):
    graph = ReviewGraph()
    graph.add(Artifact("root", "case"))
    corrupt(graph)
    _reject_graph(graph)


def test_review_never_compares_untrusted_keys_or_values():
    class Trap(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            pytest.fail("string subclass compared")

        __ne__ = __eq__

    for corrupt in (
        lambda g: setattr(g.log, "__dict__", {Trap("_owner"): g}),
        lambda g: setattr(g, "_artifact_specs", {Trap("root"): ("case", ())}),
        lambda g: g._artifact_specs.update(root=(Trap("case"), ())),
        lambda g: g._chain_bindings.update({Trap("root"): {}}),
        lambda g: g._chain_bindings.update({((Trap("root"), 1),): {}}),
        lambda g: g._chain_bindings.update({(("root", 1),): {Trap("locked"): True}}),
        lambda g: g._version_bump_ns.update({Trap("root"): 1}),
        lambda g: g._retired_decision_seals.add(Trap("seal")),
        lambda g: setattr(g.a["root"], "id", Trap("root")),
        lambda g: g.log[0].update(note=Trap("create")),
        lambda g: g._events[0].update(artifact=Trap("root")),
        lambda g: g._events[0].update({Trap("extra"): 1}),
    ):
        graph = ReviewGraph()
        graph.add(Artifact("root", "case"))
        corrupt(graph)
        _reject_graph(graph)


def test_review_typed_bindings_versions_and_reserved_note_remain_readonly():
    graph = ReviewGraph()
    graph.add(Artifact("root", "case"))
    graph.add(Artifact("qc", "guide", depends_on=["root"]))
    graph.transition("root", "under_review", by="tester", note="create")
    for seal in ("first", "second"):
        assert graph.bind_chain_decision(
            "root", decision_kinds=frozenset({"case"}), payload_digest=seal,
            approved_scope=None, decision_seal=seal, decided_ns=1, mode="clinician",
        )
        if seal == "first":
            graph.new_version("root", by="tester")
    assert graph._retired_decision_seals == {"first"}
    for valid in (ReviewGraph(), graph, copy.deepcopy(graph)):
        before = copy.deepcopy(vars(valid))
        assert irrigation_drill_stackup_diagnostics(_qc(), review_graph=valid)["passed"]
        assert vars(valid) == before and vars(valid.log) == {"_owner": valid}
    chain, record = next(iter(graph._chain_bindings.items()))
    for bad_pair in (("root", True), ("root", 1), ("root", 0), ("root",), (1, 2)):
        graph._chain_bindings = {(bad_pair,): record}
        _reject_graph(graph)
    for field, invalid in (
        ("locked", 1), ("pre_approval", 0), ("locked_at_ns", False), ("approved_scope", (object(),)),
        ("full_payload_digest", object()), ("seals", {object()}), ("decision_aids", {object()}),
    ):
        graph._chain_bindings = {chain: {**record, field: invalid}}
        _reject_graph(graph)


@pytest.mark.parametrize("bad", [
    "sitehu", "sitehu850", "sitehu_850", "R46sitehu850", "ｓｉｔｅｈｕ", "sitehu_extra",
    "d1bone", "d2bone", "d3bone", "d4bone", "d5bone", "d.3.bone",
    "jawhu_850", "jawhu", "cresthu_700", "ridgehu850", "jawgv", "ridgegv-700",
    "0x0002|0x0003", "0x3006,0x0024", "0002|0003", "3006,0024", "(0002,0003)", "(3006,0024)",
    "x.a.m_850", "R46Xam850", "0x0010|0x0020", "０ｘ３００６，０ｘ００２４",
] + [f"0x{group}|0x00af" for group in (
    "0002", "0008", "0010", "0012", "0016", "0018", "0020", "0028", "0032", "0038", "0040", "0042", "3006",
)])
def test_glued_f06_zero_echo_in_core_and_diagnostics(bad, monkeypatch):
    with pytest.raises(IrrigationDrillStackupError) as site:
        _passing_vent_spec(bad)
    with pytest.raises(IrrigationDrillStackupError) as case:
        _qc(case=bad)
    assert bad not in str(site.value) and bad not in str(case.value)
    assert site.value.__cause__ is case.value.__cause__ is None
    good, bad_site, bad_case = _qc(), _qc(), _qc()
    vars(bad_site.vent_spec)["site_id"] = bad
    vars(bad_case)["case_id"] = bad
    monkeypatch.setattr(IrrigationDrillStackupQC, "validate", lambda self: None)
    for item, tag in ((good, bad), (bad_site, "clean"), (bad_case, "clean")):
        with pytest.raises(IrrigationDrillStackupStepError) as exc:
            irrigation_drill_stackup_diagnostics(item, case_tag=tag)
        assert bad not in str(exc.value) and exc.value.__cause__ is None


@pytest.mark.parametrize("clean", [
    "khu_1", "thu_2", "phu_1", "nhu_1", "Răng-46", "Hàm-dưới-46", "Vị-trí-46",
    "Khay-hướng-dẫn-1", "Trụ-46", "Ống-dẫn-46", "ARCH-U1", "exam_123",
])
def test_clean_labels_roundtrip_all_identifiers(clean):
    qc = _qc(vent=_passing_vent_spec(clean), case=clean)
    diag = irrigation_drill_stackup_diagnostics(qc, case_tag=clean)
    assert diag["passed"] and diag["phi_free"]
    assert diag["case_tag"] == diag["sites"][0]["case_id"] == diag["sites"][0]["site_id"] == clean


def test_identifier_checks_remain_bound_after_import(monkeypatch):
    result = _qc()
    for name in ("_GLUED_F06", "_COMPOUND_F06", "_DICOM_TAG"):
        monkeypatch.setattr(core, name, None)
    monkeypatch.setattr(core, "_reject_glued_f06", lambda value: None)
    monkeypatch.setattr(step, "_bound_reject_glued_f06", lambda value: None)
    for bad in ("sitehu_extra", "cresthu_700", "0x3006,0x0024"):
        with pytest.raises(IrrigationDrillStackupError):
            _passing_vent_spec(bad)
        with pytest.raises(IrrigationDrillStackupError):
            _qc(case=bad)
        with pytest.raises(IrrigationDrillStackupStepError):
            irrigation_drill_stackup_diagnostics(result, case_tag=bad)


def test_one_case_and_one_canonical_site_identity():
    first = _qc(case="A1")
    other = _qc(vent=_passing_vent_spec("IMP-36"), case="B2")
    with pytest.raises(IrrigationDrillStackupStepError):
        irrigation_drill_stackup_diagnostics([first, other], case_tag="A1")
    for alias in ("imp-46", "IMP‐46", "Ｉｍｐ‑46", "IMP–46"):
        second = _qc(vent=_passing_vent_spec(alias), case="A1")
        with pytest.raises(IrrigationDrillStackupStepError):
            irrigation_drill_stackup_diagnostics([first, second])


def test_import_bound_tolerances_and_strict_signed_clearance(monkeypatch):
    thresholds = dataclasses.replace(_default_thresholds(), min_worst_case_vital_clearance_mm=0)
    for minimum in (0., 1.):
        limit = dataclasses.replace(thresholds, min_worst_case_vital_clearance_mm=minimum)
        exact = dataclasses.replace(_passing_stackup_spec(), planned_apical_vital_clearance_mm=1 + minimum)
        assert _qc(stack=exact, thresholds=limit).passed
        below = dataclasses.replace(exact, planned_apical_vital_clearance_mm=1 + minimum - 5e-10)
        result = _qc(stack=below, thresholds=limit)
        assert result.failure_reasons == ("WORST_CASE_VITAL_CLEARANCE_VIOLATION",)
        assert not irrigation_drill_stackup_diagnostics(result)["passed"]

    invalid = [
        _qc(stack=dataclasses.replace(_passing_stackup_spec(), drill_tip_bevel_mm=2.5)),
        _qc(vent=dataclasses.replace(_passing_vent_spec(), vent_width_mm=1)),
        result,
    ]
    monkeypatch.setattr(core, "_boundary_tol", lambda x: 100.)
    monkeypatch.setattr(step, "_boundary_tol", lambda x: 100.)
    for forged in invalid:
        assert not forged.passed
        vars(forged).update(status="PASS", passed=True, failure_reasons=())
        with pytest.raises(IrrigationDrillStackupError):
            forged.validate()
    monkeypatch.setattr(IrrigationDrillStackupQC, "validate", lambda self: None)
    for forged in invalid:
        with pytest.raises(IrrigationDrillStackupStepError):
            irrigation_drill_stackup_diagnostics(forged)


def test_numpy_concrete_real_scalars_and_rejected_subclasses():
    for value in (np.float16(3), np.float32(3), np.float64(3), np.longdouble(3),
                  np.int32(3), np.int64(3), np.uint64(3), np.array(3.)):
        vent = dataclasses.replace(_passing_vent_spec(), vent_width_mm=value)
        assert type(vent.vent_width_mm) is float and _qc(vent=vent).passed
    for value in (True, np.bool_(True), np.timedelta64(3, "s"), type("Float", (float,), {})(3),
                  type("Int", (int,), {})(3), type("NPFloat", (np.float64,), {})(3)):
        with pytest.raises(IrrigationDrillStackupError):
            dataclasses.replace(_passing_vent_spec(), vent_width_mm=value)
