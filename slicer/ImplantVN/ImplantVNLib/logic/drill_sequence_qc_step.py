"""V2-112: Chairside Slicer logic wrapper for guided osteotomy sequence QC diagnostics.

Produces a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False``
JSON summary from one or more :class:`ivn.drill_sequence_qc.OsteotomySequenceQC` results.

Design invariants:
- Pure Python stdlib + ``ivn.drill_sequence_qc`` + ``ivn.phi_f06_guard`` + ``ivn.review``
  (Python 3.9+ AST clean; zero Slicer/Qt runtime dependency for headless testability).
- Reuses canonical ``ivn.phi_f06_guard`` directly (ZERO duplicated PHI/DICOM/F06 regexes).
- Monkeypatch-proof: binds canonical guards, classes, field sets, and ``json.dumps`` at import
  time AND independently recomputes all exact-rational step-up, clearance, depth, irrigation,
  RPM, volume, step-energy, status, and closed failure-reason invariants from verified
  ``__dict__`` snapshots.
- Strictly read-only governance: always emits ``evidence_tier="ESTIMATED"``,
  ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``, ``phi_free=True``,
  and NEVER mutates ``review_graph``.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union
import unicodedata

from ivn.drill_sequence_qc import (
    DrillSequenceQCError,
    OSTEOTOMY_SEQUENCE_ALLOWED_FAILURE_REASONS,
    OSTEOTOMY_SEQUENCE_FAILURE_REASONS,
    OsteotomyDrillStep,
    OsteotomySequenceQC,
    OsteotomySequenceThresholds,
    evaluate_guided_osteotomy_sequence_qc,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED_STATES,
    Artifact,
    ReviewGraph,
    _AuditLogList as _AUDIT_LOG_LIST_CLS,
)

__all__ = [
    "DEFAULT_DRILL_SEQUENCE_QC_PRESET",
    "DrillSequenceQCPreset",
    "DrillSequenceQCStepError",
    "PhiF06GuardError",
    "evaluate_drilling_sequence_with_preset",
    "format_drill_sequence_qc_status",
    "guided_osteotomy_sequence_diagnostics",
    "load_drill_sequence_qc_preset",
]


class DrillSequenceQCStepError(ValueError):
    """Fail-closed chairside diagnostics error for osteotomy sequence QC."""


# Freeze import-time references so runtime monkeypatching on upstream modules/classes cannot bypass checks.
_GUARD_CLEAN_ID = validate_clean_identifier
_GUARD_NESTED = validate_clean_nested_payload
_GUARD_DC_DICT = validate_strict_dataclass_dict
_GUARD_CLOSED_REASONS = validate_closed_failure_reasons
_JSON_DUMPS = json.dumps
_JSON_LOADS = json.loads
_UNICODE_NORMALIZE = unicodedata.normalize

_QC_CLS = OsteotomySequenceQC
_STEP_CLS = OsteotomyDrillStep
_THRESH_CLS = OsteotomySequenceThresholds
_EVAL_SEQ_QC = evaluate_guided_osteotomy_sequence_qc
_RG_CLS = ReviewGraph
_RG_EXPECTED_KEYS: FrozenSet[str] = frozenset(ReviewGraph().__dict__.keys())
_RG_LEGACY_KEYS: FrozenSet[str] = frozenset({"a", "log"})
_ART_CLS = Artifact
_QC_VALIDATE_ORIG = OsteotomySequenceQC.validate
_STEP_VALIDATE_ORIG = OsteotomyDrillStep.validate
_THRESH_VALIDATE_ORIG = OsteotomySequenceThresholds.validate

_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))
_STEP_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_STEP_CLS))
_THRESH_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THRESH_CLS))
_REASON_ORDER: Tuple[str, ...] = tuple(OSTEOTOMY_SEQUENCE_FAILURE_REASONS)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(OSTEOTOMY_SEQUENCE_ALLOWED_FAILURE_REASONS)
_RG_ALLOWED_STATES: FrozenSet[str] = frozenset(_REVIEW_ALLOWED_STATES.keys())

_MAX_SITES: int = 64
_MAX_STEPS: int = 256
_MAX_STEP_INDEX: int = 1_000_000
_MAX_FINITE_MM: float = 1_000_000.0
_MAX_FINITE_RPM: float = 1_000_000.0
_PI_OVER_4: float = math.pi / 4.0
_HALF: Fraction = Fraction(1, 2)
_PI_REL_TOL: float = 1e-12
_PI_ABS_TOL: float = 1e-12


def _step_exact_int(value: object, field_name: str, *, max_value: int = _MAX_STEP_INDEX) -> int:
    if type(value) is not int:
        raise DrillSequenceQCStepError(f"{field_name}: exact built-in int required")
    if value < 0 or value > max_value:
        raise DrillSequenceQCStepError(f"{field_name}: integer out of range [0, {max_value}]")
    return value


def _step_exact_bool(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise DrillSequenceQCStepError(f"{field_name}: exact built-in bool required")
    return value


def _step_exact_float(
    value: object,
    field_name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    max_value: float = _MAX_FINITE_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise DrillSequenceQCStepError(f"{field_name}: exact finite built-in float required")
    if value == 0.0 and math.copysign(1.0, value) < 0.0:
        raise DrillSequenceQCStepError(f"{field_name}: negative zero forbidden")
    if abs(value) > max_value:
        raise DrillSequenceQCStepError(f"{field_name}: magnitude exceeds bound {max_value}")
    if not allow_negative:
        if allow_zero and value < 0.0:
            raise DrillSequenceQCStepError(f"{field_name}: must be >= 0")
        if not allow_zero and value <= 0.0:
            raise DrillSequenceQCStepError(f"{field_name}: must be > 0")
    return 0.0 if value == 0.0 else value


def _dec_frac(value: float) -> Fraction:
    return Fraction(str(float(value)))


def _canon_float(value: Fraction, field_name: str) -> float:
    try:
        fv = float(value)
    except OverflowError:
        raise DrillSequenceQCStepError(f"{field_name}: rational overflow") from None
    if not math.isfinite(fv):
        raise DrillSequenceQCStepError(f"{field_name}: non-finite derived float")
    return 0.0 if fv == 0.0 else fv


def _assert_exact_float(actual: object, expected: float, field_name: str) -> float:
    if type(actual) is not float or not math.isfinite(actual):
        raise DrillSequenceQCStepError(f"{field_name}: exact finite float required")
    if actual == 0.0 and math.copysign(1.0, actual) < 0.0:
        raise DrillSequenceQCStepError(f"{field_name}: negative zero forbidden")
    if actual != expected:
        raise DrillSequenceQCStepError(f"{field_name}: tampered or mismatched value")
    return actual


def _assert_pi_float(actual: object, expected: float, field_name: str) -> float:
    if type(actual) is not float or not math.isfinite(actual):
        raise DrillSequenceQCStepError(f"{field_name}: exact finite float required")
    if actual == 0.0 and math.copysign(1.0, actual) < 0.0:
        raise DrillSequenceQCStepError(f"{field_name}: negative zero forbidden")
    if not math.isclose(actual, expected, rel_tol=_PI_REL_TOL, abs_tol=_PI_ABS_TOL):
        raise DrillSequenceQCStepError(f"{field_name}: tampered or mismatched pi-scaled value")
    return actual


def _inspect_review_graph_readonly(review_graph: Optional[Any]) -> Optional[Dict[str, Any]]:
    """Strictly read-only summary of ``ReviewGraph`` counts; never mutates or echoes raw text."""
    if review_graph is None:
        return None
    if type(review_graph) is not _RG_CLS:
        raise DrillSequenceQCStepError("review_graph must be an exact ReviewGraph instance or None")
    try:
        rg_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise DrillSequenceQCStepError("review_graph missing __dict__") from None
    if (
        type(rg_dict) is not dict
        or not all(type(k) is str for k in rg_dict.keys())
        or set(rg_dict.keys()) not in (_RG_EXPECTED_KEYS, _RG_LEGACY_KEYS)
    ):
        raise DrillSequenceQCStepError("review_graph has unexpected attributes")
    artifacts = rg_dict["a"]
    log_entries = rg_dict["_log_entries"] if "_log_entries" in rg_dict else rg_dict["log"]
    if type(artifacts) is not dict or type(log_entries) not in (list, _AUDIT_LOG_LIST_CLS):
        raise DrillSequenceQCStepError("review_graph internals must be exact dict and list")

    state_counts: Dict[str, int] = {st: 0 for st in sorted(_RG_ALLOWED_STATES)}
    for aid, art in artifacts.items():
        if type(aid) is not str or type(art) is not _ART_CLS:
            raise DrillSequenceQCStepError("review_graph contains invalid artifact entry")
        art_dict = object.__getattribute__(art, "__dict__")
        if (
            type(art_dict) is not dict
            or not all(type(k) is str for k in art_dict.keys())
            or "state" not in art_dict
        ):
            raise DrillSequenceQCStepError("review_graph artifact missing state")
        st = art_dict["state"]
        if type(st) is not str or st not in _RG_ALLOWED_STATES:
            raise DrillSequenceQCStepError("review_graph artifact contains invalid state")
        state_counts[st] += 1

    return {
        "artifact_count": len(artifacts),
        "log_entry_count": len(log_entries),
        "state_counts": state_counts,
        "all_artifacts_approved": bool(artifacts) and state_counts["approved"] == len(artifacts),
    }


def _verify_and_serialize_site_qc(qc: Any, idx: int) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Independently verify one ``OsteotomySequenceQC`` from scratch and return a clean JSON dict."""
    prefix = f"qc_results[{idx}]"
    raw = _GUARD_DC_DICT(qc, _QC_FIELDS, label=prefix, expected_type=_QC_CLS)

    # Invoke both captured original and current class-level validate (defense-in-depth).
    try:
        _QC_VALIDATE_ORIG(qc)
        _QC_CLS.validate(qc)
    except PhiF06GuardError:
        raise
    except (DrillSequenceQCError, ValueError, TypeError, OverflowError, KeyError):
        raise DrillSequenceQCStepError(f"{prefix}: failed class-level validation") from None

    # Governance metadata locks.
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise DrillSequenceQCStepError(f"{prefix}.evidence_tier must be 'ESTIMATED'")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise DrillSequenceQCStepError(f"{prefix}.review_mode must be 'draft_ai'")
    if _step_exact_bool(raw["requires_doctor_confirmation"], f"{prefix}.requires_doctor_confirmation") is not True:
        raise DrillSequenceQCStepError(f"{prefix}.requires_doctor_confirmation must be True")
    if _step_exact_bool(raw["phi_free"], f"{prefix}.phi_free") is not True:
        raise DrillSequenceQCStepError(f"{prefix}.phi_free must be True")

    site_id = _GUARD_CLEAN_ID(raw["site_id"], field_name=f"{prefix}.site_id")
    reasons = _GUARD_CLOSED_REASONS(
        raw["failure_reasons"], _ALLOWED_REASONS, field_name=f"{prefix}.failure_reasons"
    )

    # Verify thresholds snapshot independently.
    thresh_obj = raw["thresholds"]
    t_raw = _GUARD_DC_DICT(thresh_obj, _THRESH_FIELDS, label=f"{prefix}.thresholds", expected_type=_THRESH_CLS)
    try:
        _THRESH_VALIDATE_ORIG(thresh_obj)
        _THRESH_CLS.validate(thresh_obj)
    except PhiF06GuardError:
        raise
    except (DrillSequenceQCError, ValueError, TypeError, OverflowError):
        raise DrillSequenceQCStepError(f"{prefix}.thresholds failed validation") from None

    t_max_jump = _step_exact_float(
        t_raw["max_diameter_step_jump_mm"], f"{prefix}.thresholds.max_diameter_step_jump_mm", allow_zero=True
    )
    t_underprep = _step_exact_float(
        t_raw["min_final_underprep_mm"], f"{prefix}.thresholds.min_final_underprep_mm", allow_zero=True
    )
    t_overprep = _step_exact_float(
        t_raw["max_final_overprep_mm"], f"{prefix}.thresholds.max_final_overprep_mm", allow_zero=True
    )
    t_min_sleeve = _step_exact_float(
        t_raw["min_sleeve_radial_clearance_mm"],
        f"{prefix}.thresholds.min_sleeve_radial_clearance_mm",
        allow_zero=True,
    )
    t_max_play = _step_exact_float(
        t_raw["max_sleeve_radial_play_mm"],
        f"{prefix}.thresholds.max_sleeve_radial_play_mm",
        allow_zero=True,
    )
    if _dec_frac(t_min_sleeve) > _dec_frac(t_max_play):
        raise DrillSequenceQCStepError(f"{prefix}.thresholds: inverted sleeve clearance bounds")
    t_min_irrig = _step_exact_float(
        t_raw["min_irrigation_clearance_mm"],
        f"{prefix}.thresholds.min_irrigation_clearance_mm",
        allow_zero=True,
    )
    t_max_rpm = _step_exact_float(
        t_raw["max_rpm"], f"{prefix}.thresholds.max_rpm", max_value=_MAX_FINITE_RPM
    )
    t_req_irrig = _step_exact_bool(
        t_raw["require_irrigation"], f"{prefix}.thresholds.require_irrigation"
    )

    planned_d = _step_exact_float(
        raw["planned_implant_diameter_mm"], f"{prefix}.planned_implant_diameter_mm"
    )
    planned_l = _step_exact_float(
        raw["planned_implant_length_mm"], f"{prefix}.planned_implant_length_mm"
    )
    overdrill = _step_exact_float(
        raw["max_apical_overdrill_allowance_mm"],
        f"{prefix}.max_apical_overdrill_allowance_mm",
        allow_zero=True,
    )
    min_req_d = _step_exact_float(
        raw["min_required_depth_mm"], f"{prefix}.min_required_depth_mm"
    )

    min_allowed_final_f = _dec_frac(planned_d) - _dec_frac(t_underprep)
    if min_allowed_final_f <= 0:
        raise DrillSequenceQCStepError(
            f"{prefix}: min_final_underprep_mm must be < planned_implant_diameter_mm"
        )
    max_allowed_final_f = _dec_frac(planned_d) + _dec_frac(t_overprep)
    max_allowed_depth_f = _dec_frac(planned_l) + _dec_frac(overdrill)
    min_req_depth_f = _dec_frac(min_req_d)
    if min_req_depth_f <= 0 or min_req_depth_f > max_allowed_depth_f:
        raise DrillSequenceQCStepError(
            f"{prefix}: min_required_depth_mm must be in (0, max_allowed_depth_mm]"
        )
    exp_min_allowed_final = _canon_float(min_allowed_final_f, f"{prefix}.min_allowed_final_diameter_mm")
    exp_max_allowed_final = _canon_float(max_allowed_final_f, f"{prefix}.max_allowed_final_diameter_mm")
    exp_min_req_depth = _canon_float(min_req_depth_f, f"{prefix}.min_required_depth_mm")
    exp_max_allowed_depth = _canon_float(max_allowed_depth_f, f"{prefix}.max_allowed_depth_mm")

    # Verify steps tuple & each step snapshot independently.
    steps_obj = raw["steps"]
    if type(steps_obj) is not tuple or len(steps_obj) > _MAX_STEPS:
        raise DrillSequenceQCStepError(f"{prefix}.steps must be bounded exact tuple")
    n_steps = len(steps_obj)
    if _step_exact_int(raw["n_steps"], f"{prefix}.n_steps", max_value=_MAX_STEPS) != n_steps:
        raise DrillSequenceQCStepError(f"{prefix}.n_steps mismatch")

    step_snaps: List[Dict[str, Any]] = []
    for s_idx, s_obj in enumerate(steps_obj):
        s_raw = _GUARD_DC_DICT(s_obj, _STEP_FIELDS, label=f"{prefix}.steps[{s_idx}]", expected_type=_STEP_CLS)
        try:
            _STEP_VALIDATE_ORIG(s_obj)
            _STEP_CLS.validate(s_obj)
        except PhiF06GuardError:
            raise
        except (DrillSequenceQCError, ValueError, TypeError, OverflowError):
            raise DrillSequenceQCStepError(f"{prefix}.steps[{s_idx}] failed validation") from None
        step_snaps.append(
            {
                "step_index": _step_exact_int(s_raw["step_index"], f"{prefix}.steps[{s_idx}].step_index"),
                "drill_id": _GUARD_CLEAN_ID(s_raw["drill_id"], field_name=f"{prefix}.steps[{s_idx}].drill_id"),
                "diameter_mm": _step_exact_float(s_raw["diameter_mm"], f"{prefix}.steps[{s_idx}].diameter_mm"),
                "target_depth_mm": _step_exact_float(
                    s_raw["target_depth_mm"], f"{prefix}.steps[{s_idx}].target_depth_mm"
                ),
                "sleeve_inner_diameter_mm": _step_exact_float(
                    s_raw["sleeve_inner_diameter_mm"],
                    f"{prefix}.steps[{s_idx}].sleeve_inner_diameter_mm",
                ),
                "rpm": _step_exact_float(
                    s_raw["rpm"], f"{prefix}.steps[{s_idx}].rpm", max_value=_MAX_FINITE_RPM
                ),
                "has_internal_or_external_irrigation": _step_exact_bool(
                    s_raw["has_internal_or_external_irrigation"],
                    f"{prefix}.steps[{s_idx}].has_internal_or_external_irrigation",
                ),
                "irrigation_clearance_radial_mm": _step_exact_float(
                    s_raw["irrigation_clearance_radial_mm"],
                    f"{prefix}.steps[{s_idx}].irrigation_clearance_radial_mm",
                    allow_zero=True,
                ),
                "is_countersink": _step_exact_bool(
                    s_raw["is_countersink"], f"{prefix}.steps[{s_idx}].is_countersink"
                ),
            }
        )

    # Independent exact-rational recomputation (completely decoupled from ivn.drill_sequence_qc functions).
    if n_steps == 0:
        exp_status = "FAIL"
        exp_passed = False
        exp_reasons: Tuple[str, ...] = ("EMPTY_SEQUENCE",)
        exp_jumps: Tuple[float, ...] = ()
        exp_d_sq_incs: Tuple[float, ...] = ()
        exp_ratios: Tuple[float, ...] = ()
        exp_ann_areas: Tuple[float, ...] = ()
        exp_vols: Tuple[float, ...] = ()
        exp_energies: Tuple[float, ...] = ()
        exp_sleeve_clrs: Tuple[float, ...] = ()
        exp_final_d: Optional[float] = None
        exp_max_jump_m: Optional[float] = None
        exp_max_ratio_m: Optional[float] = None
        exp_max_depth_m: Optional[float] = None
        exp_min_rc_m: Optional[float] = None
        exp_max_rc_m: Optional[float] = None
        exp_min_irrig_m: Optional[float] = None
        exp_all_irrig = False
        exp_max_rpm_m: Optional[float] = None
        exp_cum_vol = 0.0
        exp_cum_energy = 0.0
        exp_checks = {
            "step_index_unique_passed": False,
            "monotonic_diameter_passed": False,
            "diameter_step_jump_passed": False,
            "final_diameter_passed": False,
            "target_depth_ceiling_passed": False,
            "target_depth_reach_passed": False,
            "target_depth_passed": False,
            "sleeve_interference_passed": False,
            "sleeve_play_passed": False,
            "irrigation_passed": False,
            "rpm_passed": False,
        }
    else:
        indices = [s["step_index"] for s in step_snaps]
        has_dup = len(set(indices)) != n_steps
        if not has_dup:
            for k in range(1, n_steps):
                if indices[k] <= indices[k - 1]:
                    raise DrillSequenceQCStepError(f"{prefix}: step_index values not strictly increasing")
        step_index_ok = not has_dup

        max_jump_f = _dec_frac(t_max_jump)
        min_sleeve_f = _dec_frac(t_min_sleeve)
        max_play_f = _dec_frac(t_max_play)
        min_irrig_f = _dec_frac(t_min_irrig)
        max_rpm_f = _dec_frac(t_max_rpm)

        d_fs = [_dec_frac(s["diameter_mm"]) for s in step_snaps]
        dep_fs = [_dec_frac(s["target_depth_mm"]) for s in step_snaps]
        slv_fs = [_dec_frac(s["sleeve_inner_diameter_mm"]) for s in step_snaps]
        rpm_fs = [_dec_frac(s["rpm"]) for s in step_snaps]
        irr_fs = [_dec_frac(s["irrigation_clearance_radial_mm"]) for s in step_snaps]

        planned_l_f = _dec_frac(planned_l)
        unique_z = sorted({Fraction(0), min_req_depth_f, *dep_fs})
        slab_d: List[Fraction] = [Fraction(0)] * (len(unique_z) - 1)
        slab_d2: List[Fraction] = [Fraction(0)] * (len(unique_z) - 1)
        slab_non_cs_d: List[Fraction] = [Fraction(0)] * (len(unique_z) - 1)
        req_slab_idx = next(
            z_idx for z_idx in range(len(slab_d)) if unique_z[z_idx + 1] == min_req_depth_f
        )

        non_cs_depths = [dep_fs[idx_s] for idx_s, sn in enumerate(step_snaps) if not sn["is_countersink"]]
        first_pilot_d_f: Optional[Fraction] = next(
            (d_fs[idx_s] for idx_s, sn in enumerate(step_snaps) if not sn["is_countersink"]),
            None,
        )
        max_non_cs_dep_f: Optional[Fraction] = max(non_cs_depths) if non_cs_depths else None
        max_non_cs_d_f: Optional[Fraction] = (
            max(d_fs[idx_s] for idx_s, sn in enumerate(step_snaps) if not sn["is_countersink"])
            if non_cs_depths
            else None
        )
        coronal_half_l_f = _HALF * planned_l_f
        coronal_limit_f: Optional[Fraction] = (
            min(coronal_half_l_f, _HALF * max_non_cs_dep_f)
            if max_non_cs_dep_f is not None
            else None
        )

        jumps_l: List[float] = []
        d_sq_l: List[float] = []
        ratios_l: List[float] = []
        ann_l: List[float] = []
        vols_l: List[float] = []
        en_l: List[float] = []
        rc_l: List[float] = []

        mono_ok = True
        jump_ok = True
        depth_ok = True
        slv_int_ok = True
        slv_play_ok = True
        irr_ok = True
        rpm_ok = True

        max_pos_jump_f = Fraction(0)
        max_pos_ratio_f = Fraction(0)
        max_dep_obs_f = dep_fs[0]
        min_rc_obs_f: Optional[Fraction] = None
        max_rc_obs_f: Optional[Fraction] = None
        min_irr_obs_f = irr_fs[0]
        max_rpm_obs_f = rpm_fs[0]
        all_irr = True
        tot_d2v = Fraction(0)
        tot_d2vr = Fraction(0)
        last_non_cs: Optional[Fraction] = None
        prev_was_valid_cs = False

        for k, s in enumerate(step_snaps):
            df = d_fs[k]
            d2f = df * df
            depf = dep_fs[k]
            rpmf = rpm_fs[k]
            irrf = irr_fs[k]

            if k > 0:
                prev_df = d_fs[k - 1]
                prev_d2f = prev_df * prev_df
                jf = df - prev_df
                incf = d2f - prev_d2f
                ratf = incf / d2f

                jumps_l.append(_canon_float(jf, f"{prefix}.jump[{k - 1}]"))
                d_sq_l.append(_canon_float(incf, f"{prefix}.d_sq[{k - 1}]"))
                ratios_l.append(_canon_float(ratf, f"{prefix}.ratio[{k - 1}]"))

                if jf > max_pos_jump_f:
                    max_pos_jump_f = jf
                if ratf > max_pos_ratio_f:
                    max_pos_ratio_f = ratf
                if jf > max_jump_f:
                    jump_ok = False

            cur_valid_cs = False
            if s["is_countersink"]:
                cur_valid_cs = (
                    (last_non_cs is not None)
                    and (k > 0 and not step_snaps[k - 1]["is_countersink"])
                    and (max_non_cs_dep_f is not None)
                    and (coronal_limit_f is not None)
                    and (depf < planned_l_f)
                    and (depf < max_non_cs_dep_f)
                    and (depf <= coronal_limit_f)
                )
                if not cur_valid_cs:
                    mono_ok = False
                if k > 0 and df < d_fs[k - 1]:
                    mono_ok = False
                if last_non_cs is not None:
                    cs_jump = df - last_non_cs
                    if cs_jump < 0:
                        mono_ok = False
                    if cs_jump > max_pos_jump_f:
                        max_pos_jump_f = cs_jump
                    if cs_jump > max_jump_f:
                        jump_ok = False
                    cs_rat = (d2f - last_non_cs * last_non_cs) / d2f
                    if cs_rat > max_pos_ratio_f:
                        max_pos_ratio_f = cs_rat
            else:
                if k > 0 and df < d_fs[k - 1]:
                    excused = (
                        prev_was_valid_cs
                        and (last_non_cs is not None)
                        and (df >= last_non_cs)
                    )
                    if not excused:
                        mono_ok = False
                if last_non_cs is not None:
                    nc_jump = df - last_non_cs
                    if nc_jump < 0:
                        mono_ok = False
                    if nc_jump > max_pos_jump_f:
                        max_pos_jump_f = nc_jump
                    if nc_jump > max_jump_f:
                        jump_ok = False
                    nc_rat = (d2f - last_non_cs * last_non_cs) / d2f
                    if nc_rat > max_pos_ratio_f:
                        max_pos_ratio_f = nc_rat
                last_non_cs = df
            prev_was_valid_cs = cur_valid_cs

            step_d2v = Fraction(0)
            step_eff_d2 = Fraction(0)
            for z_i in range(len(slab_d2)):
                if unique_z[z_i + 1] <= depf and d2f > slab_d2[z_i]:
                    prev_sd = slab_d[z_i]
                    prev_sd2 = slab_d2[z_i]
                    slab_inc = d2f - prev_sd2
                    if prev_sd > 0:
                        slab_j = df - prev_sd
                        slab_r = slab_inc / d2f
                        if slab_j > max_pos_jump_f:
                            max_pos_jump_f = slab_j
                        if slab_j > max_jump_f:
                            jump_ok = False
                        if slab_r > max_pos_ratio_f:
                            max_pos_ratio_f = slab_r
                    elif k > 0 and (first_pilot_d_f is None or df > first_pilot_d_f):
                        if df > max_pos_jump_f:
                            max_pos_jump_f = df
                        if df > max_jump_f:
                            jump_ok = False
                        if Fraction(1) > max_pos_ratio_f:
                            max_pos_ratio_f = Fraction(1)
                    if slab_inc > step_eff_d2:
                        step_eff_d2 = slab_inc
                    step_d2v += slab_inc * (unique_z[z_i + 1] - unique_z[z_i])
                    slab_d[z_i] = df
                    slab_d2[z_i] = d2f
                if (not s["is_countersink"]) and unique_z[z_i + 1] <= depf and df > slab_non_cs_d[z_i]:
                    slab_non_cs_d[z_i] = df
            ann_v = 0.0 if step_eff_d2 == 0 else _canon_float(step_eff_d2, f"{prefix}.annular[{k}]") * _PI_OVER_4
            if not math.isfinite(ann_v):
                raise DrillSequenceQCStepError(f"{prefix}.annular[{k}]: non-finite area")
            ann_l.append(0.0 if ann_v == 0.0 else ann_v)
            step_d2vr = step_d2v * rpmf
            tot_d2v += step_d2v
            tot_d2vr += step_d2vr
            vols_l.append(0.0 if step_d2v == 0 else _canon_float(step_d2v, f"{prefix}.vol[{k}]") * _PI_OVER_4)
            en_l.append(0.0 if step_d2vr == 0 else _canon_float(step_d2vr, f"{prefix}.en[{k}]") * _PI_OVER_4)

            if depf > max_dep_obs_f:
                max_dep_obs_f = depf
            if depf > max_allowed_depth_f:
                depth_ok = False

            rcf = _HALF * (slv_fs[k] - df)
            rc_l.append(_canon_float(rcf, f"{prefix}.rc[{k}]"))
            if min_rc_obs_f is None or rcf < min_rc_obs_f:
                min_rc_obs_f = rcf
            if max_rc_obs_f is None or rcf > max_rc_obs_f:
                max_rc_obs_f = rcf
            if rcf < min_sleeve_f:
                slv_int_ok = False
            if rcf > max_play_f:
                slv_play_ok = False

            if not s["has_internal_or_external_irrigation"]:
                all_irr = False
            if irrf < min_irr_obs_f:
                min_irr_obs_f = irrf
            if t_req_irrig and ((not s["has_internal_or_external_irrigation"]) or irrf < min_irrig_f):
                irr_ok = False

            if rpmf > max_rpm_obs_f:
                max_rpm_obs_f = rpmf
            if rpmf > max_rpm_f:
                rpm_ok = False

        apical_non_cs_d_f = slab_non_cs_d[req_slab_idx]
        depth_ceiling_ok = depth_ok
        depth_reach_ok = apical_non_cs_d_f > 0
        target_depth_ok = depth_ceiling_ok and depth_reach_ok

        has_non_cs_max_dep = any(
            (not sn["is_countersink"]) and dep_fs[idx_s] == max_dep_obs_f
            for idx_s, sn in enumerate(step_snaps)
        )
        if (
            (not depth_reach_ok)
            or (not has_non_cs_max_dep)
            or (coronal_limit_f is None)
            or (max_non_cs_d_f is None)
        ):
            final_d_f: Optional[Fraction] = None
            final_ok = False
        else:
            apical_d_f = apical_non_cs_d_f
            apical_body_slabs = [
                slab_d[z_i]
                for z_i in range(len(slab_d))
                if unique_z[z_i + 1] > coronal_limit_f
            ]
            apical_body_max_f = max(apical_body_slabs) if apical_body_slabs else apical_d_f
            overprep_d_f = apical_body_max_f if apical_body_max_f > max_non_cs_d_f else max_non_cs_d_f
            final_d_f = overprep_d_f if overprep_d_f > max_allowed_final_f else apical_d_f
            final_ok = (
                (min_allowed_final_f <= apical_d_f <= max_allowed_final_f)
                and (overprep_d_f <= max_allowed_final_f)
            )

        r_list: List[str] = []
        if not mono_ok:
            r_list.append("NON_MONOTONIC_DIAMETER")
        if not jump_ok:
            r_list.append("DIAMETER_STEP_JUMP_EXCEEDED")
        if not final_ok:
            r_list.append("FINAL_DIAMETER_OUT_OF_RANGE")
        if not depth_ceiling_ok:
            r_list.append("TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET")
        if not slv_int_ok:
            r_list.append("SLEEVE_INTERFERENCE")
        if not slv_play_ok:
            r_list.append("SLEEVE_EXCESSIVE_PLAY")
        if not irr_ok:
            r_list.append("IRRIGATION_MISSING_OR_BLOCKED")
        if not rpm_ok:
            r_list.append("RPM_EXCEEDED")
        if not step_index_ok:
            r_list.append("DUPLICATE_STEP_INDEX")

        assert min_rc_obs_f is not None and max_rc_obs_f is not None
        exp_reasons = tuple(r_list)
        exp_passed = len(r_list) == 0
        exp_status = "PASS" if exp_passed else "FAIL"
        exp_jumps = tuple(jumps_l)
        exp_d_sq_incs = tuple(d_sq_l)
        exp_ratios = tuple(ratios_l)
        exp_ann_areas = tuple(ann_l)
        exp_vols = tuple(vols_l)
        exp_energies = tuple(en_l)
        exp_sleeve_clrs = tuple(rc_l)
        exp_final_d = None if final_d_f is None else _canon_float(final_d_f, f"{prefix}.final_diameter_mm")
        exp_max_jump_m = _canon_float(max_pos_jump_f, f"{prefix}.max_jump")
        exp_max_ratio_m = _canon_float(max_pos_ratio_f, f"{prefix}.max_ratio")
        exp_max_depth_m = _canon_float(max_dep_obs_f, f"{prefix}.max_depth")
        exp_min_rc_m = _canon_float(min_rc_obs_f, f"{prefix}.min_rc")
        exp_max_rc_m = _canon_float(max_rc_obs_f, f"{prefix}.max_rc")
        exp_min_irrig_m = _canon_float(min_irr_obs_f, f"{prefix}.min_irrig")
        exp_all_irrig = all_irr
        exp_max_rpm_m = _canon_float(max_rpm_obs_f, f"{prefix}.max_rpm")
        exp_cum_vol = 0.0 if tot_d2v == 0 else _canon_float(tot_d2v, f"{prefix}.cum_vol") * _PI_OVER_4
        exp_cum_energy = 0.0 if tot_d2vr == 0 else _canon_float(tot_d2vr, f"{prefix}.cum_en") * _PI_OVER_4
        exp_checks = {
            "step_index_unique_passed": step_index_ok,
            "monotonic_diameter_passed": mono_ok,
            "diameter_step_jump_passed": jump_ok,
            "final_diameter_passed": final_ok,
            "target_depth_ceiling_passed": depth_ceiling_ok,
            "target_depth_reach_passed": depth_reach_ok,
            "target_depth_passed": target_depth_ok,
            "sleeve_interference_passed": slv_int_ok,
            "sleeve_play_passed": slv_play_ok,
            "irrigation_passed": irr_ok,
            "rpm_passed": rpm_ok,
        }

    # Cross-verify EVERY field of raw snapshot against independent recomputation.
    if type(raw["status"]) is not str or raw["status"] != exp_status:
        raise DrillSequenceQCStepError(f"{prefix}.status contradicts recomputed status")
    if _step_exact_bool(raw["passed"], f"{prefix}.passed") is not exp_passed:
        raise DrillSequenceQCStepError(f"{prefix}.passed contradicts recomputed status")
    if reasons != exp_reasons:
        raise DrillSequenceQCStepError(f"{prefix}.failure_reasons contradicts recomputed failure codes")
    if _step_exact_bool(raw["all_steps_irrigated"], f"{prefix}.all_steps_irrigated") is not exp_all_irrig:
        raise DrillSequenceQCStepError(f"{prefix}.all_steps_irrigated mismatch")
    for chk_name, chk_exp in exp_checks.items():
        if _step_exact_bool(raw[chk_name], f"{prefix}.{chk_name}") is not chk_exp:
            raise DrillSequenceQCStepError(f"{prefix}.{chk_name} contradicts recomputed check")

    for tname, exp_tup in (
        ("step_diameter_jumps_mm", exp_jumps),
        ("step_diameter_sq_increments_mm2", exp_d_sq_incs),
        ("step_area_removal_ratios", exp_ratios),
        ("sleeve_radial_clearances_mm", exp_sleeve_clrs),
    ):
        act_t = raw[tname]
        if type(act_t) is not tuple or len(act_t) != len(exp_tup):
            raise DrillSequenceQCStepError(f"{prefix}.{tname} tuple length/type mismatch")
        for i_el, (a_v, e_v) in enumerate(zip(act_t, exp_tup)):
            _assert_exact_float(a_v, e_v, f"{prefix}.{tname}[{i_el}]")

    for tname, exp_tup in (
        ("step_annular_areas_mm2", exp_ann_areas),
        ("step_removed_volumes_mm3", exp_vols),
        ("step_energy_indices_mm3_rpm", exp_energies),
    ):
        act_t = raw[tname]
        if type(act_t) is not tuple or len(act_t) != len(exp_tup):
            raise DrillSequenceQCStepError(f"{prefix}.{tname} tuple length/type mismatch")
        for i_el, (a_v, e_v) in enumerate(zip(act_t, exp_tup)):
            _assert_pi_float(a_v, e_v, f"{prefix}.{tname}[{i_el}]")

    _assert_exact_float(raw["min_allowed_final_diameter_mm"], exp_min_allowed_final, f"{prefix}.min_allowed_final_diameter_mm")
    _assert_exact_float(raw["max_allowed_final_diameter_mm"], exp_max_allowed_final, f"{prefix}.max_allowed_final_diameter_mm")
    _assert_exact_float(raw["min_required_depth_mm"], exp_min_req_depth, f"{prefix}.min_required_depth_mm")
    _assert_exact_float(raw["max_allowed_depth_mm"], exp_max_allowed_depth, f"{prefix}.max_allowed_depth_mm")

    for opt_name, exp_v in (
        ("final_diameter_mm", exp_final_d),
        ("max_diameter_step_jump_mm_measured", exp_max_jump_m),
        ("max_area_removal_ratio_measured", exp_max_ratio_m),
        ("max_target_depth_mm_measured", exp_max_depth_m),
        ("min_sleeve_radial_clearance_mm_measured", exp_min_rc_m),
        ("max_sleeve_radial_clearance_mm_measured", exp_max_rc_m),
        ("min_irrigation_clearance_mm_measured", exp_min_irrig_m),
        ("max_rpm_measured", exp_max_rpm_m),
    ):
        act_v = raw[opt_name]
        if exp_v is None:
            if act_v is not None:
                raise DrillSequenceQCStepError(f"{prefix}.{opt_name} must be None")
        else:
            _assert_exact_float(act_v, exp_v, f"{prefix}.{opt_name}")

    _assert_pi_float(raw["cumulative_removed_volume_mm3"], exp_cum_vol, f"{prefix}.cumulative_removed_volume_mm3")
    _assert_pi_float(
        raw["cumulative_step_energy_index_mm3_rpm"],
        exp_cum_energy,
        f"{prefix}.cumulative_step_energy_index_mm3_rpm",
    )

    site_payload: Dict[str, Any] = {
        "site_id": site_id,
        "status": exp_status,
        "passed": exp_passed,
        "n_steps": n_steps,
        "planned_implant_diameter_mm": planned_d,
        "planned_implant_length_mm": planned_l,
        "max_apical_overdrill_allowance_mm": overdrill,
        "final_diameter_mm": exp_final_d,
        "min_allowed_final_diameter_mm": exp_min_allowed_final,
        "max_allowed_final_diameter_mm": exp_max_allowed_final,
        "max_diameter_step_jump_mm_measured": exp_max_jump_m,
        "max_area_removal_ratio_measured": exp_max_ratio_m,
        "max_target_depth_mm_measured": exp_max_depth_m,
        "min_required_depth_mm": exp_min_req_depth,
        "max_allowed_depth_mm": exp_max_allowed_depth,
        "min_sleeve_radial_clearance_mm_measured": exp_min_rc_m,
        "max_sleeve_radial_clearance_mm_measured": exp_max_rc_m,
        "min_irrigation_clearance_mm_measured": exp_min_irrig_m,
        "all_steps_irrigated": exp_all_irrig,
        "max_rpm_measured": exp_max_rpm_m,
        "cumulative_removed_volume_mm3": exp_cum_vol,
        "cumulative_step_energy_index_mm3_rpm": exp_cum_energy,
        "step_diameter_jumps_mm": list(exp_jumps),
        "step_diameter_sq_increments_mm2": list(exp_d_sq_incs),
        "step_area_removal_ratios": list(exp_ratios),
        "step_annular_areas_mm2": list(exp_ann_areas),
        "step_removed_volumes_mm3": list(exp_vols),
        "step_energy_indices_mm3_rpm": list(exp_energies),
        "sleeve_radial_clearances_mm": list(exp_sleeve_clrs),
        "thresholds": {
            "max_diameter_step_jump_mm": t_max_jump,
            "min_final_underprep_mm": t_underprep,
            "max_final_overprep_mm": t_overprep,
            "min_sleeve_radial_clearance_mm": t_min_sleeve,
            "max_sleeve_radial_play_mm": t_max_play,
            "min_irrigation_clearance_mm": t_min_irrig,
            "max_rpm": t_max_rpm,
            "require_irrigation": t_req_irrig,
        },
        "checks": dict(exp_checks),
        "failure_reasons": list(exp_reasons),
        "steps": step_snaps,
    }
    return site_payload, exp_reasons


def guided_osteotomy_sequence_diagnostics(
    qc_results: Union[OsteotomySequenceQC, Sequence[OsteotomySequenceQC]],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON diagnostics summary.

    Accepts a single exact :class:`OsteotomySequenceQC` or an exact built-in ``list``/``tuple``
    of :class:`OsteotomySequenceQC` instances. Reuses ``ivn.phi_f06_guard`` for all identifier,
    nested payload, dataclass ``__dict__``, and closed failure-reason validation. Never mutates
    ``review_graph`` and always emits ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True`` validated with ``allow_nan=False``.
    """
    clean_tag = _GUARD_CLEAN_ID(case_tag, field_name="case_tag")
    rg_summary = _inspect_review_graph_readonly(review_graph)

    if type(qc_results) is _QC_CLS:
        items: Tuple[Any, ...] = (qc_results,)
    elif type(qc_results) in (list, tuple):
        if len(qc_results) > _MAX_SITES:
            raise DrillSequenceQCStepError(f"qc_results count exceeds maximum ({_MAX_SITES})")
        items = tuple(qc_results)
    else:
        raise DrillSequenceQCStepError(
            "qc_results must be an exact OsteotomySequenceQC or built-in list/tuple of them"
        )

    serialized_sites: List[Dict[str, Any]] = []
    seen_site_ids: Set[str] = set()
    reason_set: Set[str] = set()
    for idx, qc in enumerate(items):
        site_dict, site_reasons = _verify_and_serialize_site_qc(qc, idx)
        sid = site_dict["site_id"]
        sid_key = _UNICODE_NORMALIZE("NFC", sid)
        if sid_key in seen_site_ids:
            raise DrillSequenceQCStepError(f"qc_results[{idx}]: duplicate site_id rejected")
        seen_site_ids.add(sid_key)
        serialized_sites.append(site_dict)
        reason_set.update(site_reasons)

    site_count = len(serialized_sites)
    passed_count = sum(1 for s in serialized_sites if s["passed"])
    failed_count = site_count - passed_count
    total_steps = sum(int(s["n_steps"]) for s in serialized_sites)

    if site_count == 0:
        overall_status = "UNKNOWN"
        blocking_reasons: List[str] = ["NO_OSTEOTOMY_SEQUENCES_EVALUATED"]
    elif failed_count > 0:
        overall_status = "FAIL"
        blocking_reasons = [code for code in _REASON_ORDER if code in reason_set]
    else:
        overall_status = "PASS"
        blocking_reasons = []

    jumps_vals = [
        float(s["max_diameter_step_jump_mm_measured"])
        for s in serialized_sites
        if s["max_diameter_step_jump_mm_measured"] is not None
    ]
    ratio_vals = [
        float(s["max_area_removal_ratio_measured"])
        for s in serialized_sites
        if s["max_area_removal_ratio_measured"] is not None
    ]
    min_rc_vals = [
        float(s["min_sleeve_radial_clearance_mm_measured"])
        for s in serialized_sites
        if s["min_sleeve_radial_clearance_mm_measured"] is not None
    ]
    max_rc_vals = [
        float(s["max_sleeve_radial_clearance_mm_measured"])
        for s in serialized_sites
        if s["max_sleeve_radial_clearance_mm_measured"] is not None
    ]
    min_irr_vals = [
        float(s["min_irrigation_clearance_mm_measured"])
        for s in serialized_sites
        if s["min_irrigation_clearance_mm_measured"] is not None
    ]
    max_rpm_vals = [
        float(s["max_rpm_measured"])
        for s in serialized_sites
        if s["max_rpm_measured"] is not None
    ]
    cum_vol = sum(float(s["cumulative_removed_volume_mm3"]) for s in serialized_sites)
    cum_energy = sum(float(s["cumulative_step_energy_index_mm3_rpm"]) for s in serialized_sites)
    if not (math.isfinite(cum_vol) and math.isfinite(cum_energy)):
        raise DrillSequenceQCStepError("aggregate volume or step energy overflowed float64")

    payload: Dict[str, Any] = {
        "diagnostics_kind": "guided_osteotomy_sequence_qc",
        "case_tag": clean_tag,
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "review_graph_checked": review_graph is not None,
        "review_graph_mutated": False,
        "review_graph_summary": rg_summary,
        "site_count": site_count,
        "passed_site_count": passed_count,
        "failed_site_count": failed_count,
        "total_step_count": total_steps,
        "max_diameter_step_jump_mm_measured": max(jumps_vals) if jumps_vals else None,
        "max_area_removal_ratio_measured": max(ratio_vals) if ratio_vals else None,
        "min_sleeve_radial_clearance_mm_measured": min(min_rc_vals) if min_rc_vals else None,
        "max_sleeve_radial_clearance_mm_measured": max(max_rc_vals) if max_rc_vals else None,
        "min_irrigation_clearance_mm_measured": min(min_irr_vals) if min_irr_vals else None,
        "max_rpm_measured": max(max_rpm_vals) if max_rpm_vals else None,
        "cumulative_removed_volume_mm3": 0.0 if cum_vol == 0.0 else cum_vol,
        "cumulative_step_energy_index_mm3_rpm": 0.0 if cum_energy == 0.0 else cum_energy,
        "blocking_reasons": blocking_reasons,
        "sites": serialized_sites,
    }

    _GUARD_NESTED(payload)
    try:
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise DrillSequenceQCStepError("payload failed allow_nan=False JSON serialization") from None
    return payload


DEFAULT_DRILL_SEQUENCE_QC_PRESET: Path = (
    Path(__file__).resolve().parents[4] / "config" / "presets" / "drill_sequence_qc_ivn.json"
)
_PRESET_TOKEN_FIRST_CHARS: FrozenSet[str] = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
)
_PRESET_TOKEN_REST_CHARS: FrozenSet[str] = _PRESET_TOKEN_FIRST_CHARS | frozenset("_.-")
_DRILL_QC_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
    {
        "preset_id",
        "preset_source",
        "requires_doctor_confirmation",
        "evidence_tier",
        "review_mode",
        "status_label",
        "disclaimer_vi",
        "parameters",
    }
)
_DRILL_QC_PRESET_PARAM_KEYS: FrozenSet[str] = frozenset(
    {
        "max_diameter_step_jump_mm",
        "min_final_underprep_mm",
        "max_final_overprep_mm",
        "min_sleeve_radial_clearance_mm",
        "max_sleeve_radial_play_mm",
        "min_irrigation_clearance_mm",
        "max_rpm",
        "require_irrigation",
        "max_apical_overdrill_allowance_mm",
        "nominal_rpm",
        "assumed_irrigation",
    }
)
_UNKNOWN_QC_STATUS: str = (
    "QC trình tự khoan: UNKNOWN (không chứng nhận được) · ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)


@dataclass(frozen=True)
class DrillSequenceQCPreset:
    """Validated chairside preset for guided osteotomy sequence QC (always draft ESTIMATED)."""

    preset_id: str
    preset_source: str
    thresholds: OsteotomySequenceThresholds
    max_apical_overdrill_allowance_mm: float
    nominal_rpm: float
    assumed_irrigation: bool
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True


def _is_valid_preset_token(value: object) -> bool:
    """Exact equivalent of ``\\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\\Z`` without importing ``re``."""
    return (
        type(value) is str
        and 1 <= len(value) <= 64
        and value[0] in _PRESET_TOKEN_FIRST_CHARS
        and all(ch in _PRESET_TOKEN_REST_CHARS for ch in value[1:])
    )


def _reject_non_finite_preset_constant(_token: str) -> Any:
    raise DrillSequenceQCStepError("drill_sequence_qc_preset: non-finite JSON constant not allowed")


def _reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise DrillSequenceQCStepError("drill_sequence_qc_preset: duplicate JSON key")
        out[key] = val
    return out


def _preset_exact_float(
    value: object,
    field_name: str,
    *,
    allow_zero: bool = False,
    max_value: float = _MAX_FINITE_MM,
) -> float:
    """Validate JSON int/float (rejecting bool/subclasses/NaN/Inf/overflow) and return built-in float."""
    if type(value) not in (int, float):
        raise DrillSequenceQCStepError(f"{field_name}: expected finite built-in int or float")
    try:
        fv = float(value)
    except OverflowError:
        raise DrillSequenceQCStepError(f"{field_name}: numeric overflow") from None
    if not math.isfinite(fv):
        raise DrillSequenceQCStepError(f"{field_name}: non-finite number rejected")
    if fv == 0.0 and math.copysign(1.0, fv) < 0.0:
        raise DrillSequenceQCStepError(f"{field_name}: negative zero forbidden")
    if abs(fv) > max_value:
        raise DrillSequenceQCStepError(f"{field_name}: magnitude exceeds bound")
    if allow_zero:
        if fv < 0.0:
            raise DrillSequenceQCStepError(f"{field_name}: must be >= 0")
    else:
        if fv <= 0.0:
            raise DrillSequenceQCStepError(f"{field_name}: must be > 0")
    return 0.0 if fv == 0.0 else fv


def load_drill_sequence_qc_preset(
    preset_path: Optional[Union[Path, str]] = None,
) -> DrillSequenceQCPreset:
    """Fail-closed, F06 zero-echo loader for ``config/presets/drill_sequence_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_DRILL_SEQUENCE_QC_PRESET
    elif isinstance(preset_path, Path):
        path = preset_path
    elif type(preset_path) is str:
        if not preset_path.strip():
            raise DrillSequenceQCStepError("preset_path: empty path rejected")
        path = Path(preset_path)
    else:
        raise DrillSequenceQCStepError("preset_path: expected Path, str, or None")

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise DrillSequenceQCStepError("drill_sequence_qc_preset: unreadable preset file") from None

    try:
        raw = _JSON_LOADS(
            text,
            parse_constant=_reject_non_finite_preset_constant,
            object_pairs_hook=_reject_duplicate_preset_keys,
        )
    except DrillSequenceQCStepError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise DrillSequenceQCStepError("drill_sequence_qc_preset: invalid JSON syntax") from None

    if type(raw) is not dict:
        raise DrillSequenceQCStepError("drill_sequence_qc_preset: expected JSON object")

    raw_keys = set(raw.keys())
    missing = sorted(_DRILL_QC_PRESET_TOP_KEYS - raw_keys)
    if missing:
        raise DrillSequenceQCStepError(f"{missing[0]}: missing required key")
    if raw_keys - _DRILL_QC_PRESET_TOP_KEYS:
        raise DrillSequenceQCStepError("drill_sequence_qc_preset: unexpected unknown key")

    preset_id = raw["preset_id"]
    if not _is_valid_preset_token(preset_id):
        raise DrillSequenceQCStepError("preset_id: expected clean ASCII token")
    try:
        preset_id = _GUARD_CLEAN_ID(preset_id, field_name="preset_id")
    except PhiF06GuardError:
        raise DrillSequenceQCStepError("preset_id: rejected by F06 identifier guard") from None

    preset_source = raw["preset_source"]
    if not _is_valid_preset_token(preset_source):
        raise DrillSequenceQCStepError("preset_source: expected clean ASCII token")
    try:
        preset_source = _GUARD_CLEAN_ID(preset_source, field_name="preset_source")
    except PhiF06GuardError:
        raise DrillSequenceQCStepError("preset_source: rejected by F06 identifier guard") from None

    if raw["requires_doctor_confirmation"] is not True:
        raise DrillSequenceQCStepError("requires_doctor_confirmation: expected bool True")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise DrillSequenceQCStepError("evidence_tier: expected 'ESTIMATED'")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise DrillSequenceQCStepError("review_mode: expected 'draft_ai'")
    if type(raw["status_label"]) is not str or raw["status_label"] != "ESTIMATED":
        raise DrillSequenceQCStepError("status_label: expected 'ESTIMATED'")
    disclaimer = raw["disclaimer_vi"]
    if type(disclaimer) is not str or not disclaimer.strip():
        raise DrillSequenceQCStepError("disclaimer_vi: expected non-empty str")

    params = raw["parameters"]
    if type(params) is not dict:
        raise DrillSequenceQCStepError("parameters: expected JSON object")

    param_keys = set(params.keys())
    missing_p = sorted(_DRILL_QC_PRESET_PARAM_KEYS - param_keys)
    if missing_p:
        raise DrillSequenceQCStepError(f"{missing_p[0]}: missing required key")
    if param_keys - _DRILL_QC_PRESET_PARAM_KEYS:
        raise DrillSequenceQCStepError("parameters: unexpected unknown key")

    max_jump = _preset_exact_float(
        params["max_diameter_step_jump_mm"], "max_diameter_step_jump_mm", allow_zero=True
    )
    min_underprep = _preset_exact_float(
        params["min_final_underprep_mm"], "min_final_underprep_mm", allow_zero=True
    )
    max_overprep = _preset_exact_float(
        params["max_final_overprep_mm"], "max_final_overprep_mm", allow_zero=True
    )
    min_sleeve = _preset_exact_float(
        params["min_sleeve_radial_clearance_mm"],
        "min_sleeve_radial_clearance_mm",
        allow_zero=True,
    )
    max_play = _preset_exact_float(
        params["max_sleeve_radial_play_mm"], "max_sleeve_radial_play_mm", allow_zero=True
    )
    if _dec_frac(min_sleeve) > _dec_frac(max_play):
        raise DrillSequenceQCStepError(
            "parameters: min_sleeve_radial_clearance_mm exceeds max_sleeve_radial_play_mm"
        )
    min_irrig = _preset_exact_float(
        params["min_irrigation_clearance_mm"], "min_irrigation_clearance_mm", allow_zero=True
    )
    max_rpm = _preset_exact_float(
        params["max_rpm"], "max_rpm", allow_zero=False, max_value=_MAX_FINITE_RPM
    )
    req_irrig = _step_exact_bool(params["require_irrigation"], "require_irrigation")
    max_overdrill = _preset_exact_float(
        params["max_apical_overdrill_allowance_mm"],
        "max_apical_overdrill_allowance_mm",
        allow_zero=True,
    )
    nominal_rpm = _preset_exact_float(
        params["nominal_rpm"], "nominal_rpm", allow_zero=False, max_value=_MAX_FINITE_RPM
    )
    assumed_irrig = _step_exact_bool(params["assumed_irrigation"], "assumed_irrigation")

    try:
        thresholds = _THRESH_CLS(
            max_diameter_step_jump_mm=max_jump,
            min_final_underprep_mm=min_underprep,
            max_final_overprep_mm=max_overprep,
            min_sleeve_radial_clearance_mm=min_sleeve,
            max_sleeve_radial_play_mm=max_play,
            min_irrigation_clearance_mm=min_irrig,
            max_rpm=max_rpm,
            require_irrigation=req_irrig,
        )
    except (DrillSequenceQCError, PhiF06GuardError, TypeError, ValueError):
        raise DrillSequenceQCStepError("drill_sequence_qc_preset: invalid thresholds") from None

    return DrillSequenceQCPreset(
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        max_apical_overdrill_allowance_mm=max_overdrill,
        nominal_rpm=nominal_rpm,
        assumed_irrigation=assumed_irrig,
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def evaluate_drilling_sequence_with_preset(
    sequence: Any,
    *,
    preset_path: Optional[Union[Path, str]] = None,
    site_id: str = "ACTIVE_SITE",
) -> Tuple[OsteotomySequenceQC, Dict[str, Any], DrillSequenceQCPreset]:
    """Adapt a validated :class:`ivn.drill_protocol.DrillingSequence` to V2-112 QC & diagnostics."""
    from ivn.drill_protocol import DrillingSequence
    from ivn.guide import GuideError

    if type(sequence) is not DrillingSequence:
        raise DrillSequenceQCStepError("sequence: exact DrillingSequence instance required")
    try:
        sequence.validate()
    except (GuideError, TypeError, ValueError):
        raise DrillSequenceQCStepError("sequence: failed DrillingSequence validation") from None

    clean_site_id = _GUARD_CLEAN_ID(site_id, field_name="site_id")
    preset = load_drill_sequence_qc_preset(preset_path)

    for val, name in (
        (sequence.sleeve.offset_mm, "sleeve.offset_mm"),
        (sequence.sleeve.height_mm, "sleeve.height_mm"),
        (sequence.sleeve.lip_height_mm, "sleeve.lip_height_mm"),
        (sequence.sleeve.inner_diameter_mm, "sleeve.inner_diameter_mm"),
        (sequence.plan.diameter_mm, "plan.diameter_mm"),
        (sequence.plan.length_mm, "plan.length_mm"),
        (sequence.kit.drill_tip_length_mm, "kit.drill_tip_length_mm"),
    ):
        if type(val) not in (int, float) or not math.isfinite(float(val)):
            raise DrillSequenceQCStepError(f"{name}: finite numeric value required")

    stack_f = (
        _dec_frac(sequence.sleeve.offset_mm)
        + _dec_frac(sequence.sleeve.height_mm)
        + _dec_frac(sequence.sleeve.lip_height_mm)
    )
    if sequence.kit.guidance_type == "sleeve_in_sleeve":
        stack_f += _dec_frac(sequence.kit.key_height_mm)
        sleeve_inner_f = _dec_frac(sequence.kit.key_id_mm)
    else:
        sleeve_inner_f = _dec_frac(sequence.sleeve.inner_diameter_mm)
    sleeve_inner_mm = _canon_float(sleeve_inner_f, "sleeve_inner_diameter_mm")

    qc_steps: List[OsteotomyDrillStep] = []
    for step in sequence.steps:
        eff_tip_step = sequence.kit.drill_tip_length_mm if step.tip_length_mm is None else step.tip_length_mm
        target_f = _dec_frac(sequence.plan.length_mm) + _dec_frac(eff_tip_step)
        if target_f <= 0:
            raise DrillSequenceQCStepError("target_depth_mm: must be > 0")
        target_depth_mm = _canon_float(target_f, "target_depth_mm")
        if type(step.tip_depth_mm) not in (int, float) or not math.isfinite(float(step.tip_depth_mm)):
            raise DrillSequenceQCStepError("target_depth_mm: non-finite step tip_depth_mm")
        if _dec_frac(step.tip_depth_mm) - stack_f != target_f:
            raise DrillSequenceQCStepError("target_depth_mm: frame mismatch")
        if type(step.drill_diameter_mm) not in (int, float) or not math.isfinite(
            float(step.drill_diameter_mm)
        ):
            raise DrillSequenceQCStepError("diameter_mm: non-finite step drill_diameter_mm")
        drill_d_f = _dec_frac(step.drill_diameter_mm)
        diameter_mm = _canon_float(drill_d_f, "diameter_mm")
        radial_clr_f = _HALF * (sleeve_inner_f - drill_d_f)
        irrigation_clr_mm = (
            0.0 if radial_clr_f <= 0 else _canon_float(radial_clr_f, "irrigation_clearance_radial_mm")
        )
        qc_steps.append(
            _STEP_CLS(
                step_index=_step_exact_int(step.step_index, "step_index"),
                drill_id=step.drill_ref,
                diameter_mm=diameter_mm,
                target_depth_mm=target_depth_mm,
                sleeve_inner_diameter_mm=sleeve_inner_mm,
                rpm=preset.nominal_rpm,
                has_internal_or_external_irrigation=preset.assumed_irrigation,
                irrigation_clearance_radial_mm=irrigation_clr_mm,
                is_countersink=False,
            )
        )

    qc = _EVAL_SEQ_QC(
        tuple(qc_steps),
        planned_implant_diameter_mm=float(sequence.plan.diameter_mm),
        planned_implant_length_mm=float(sequence.plan.length_mm),
        max_apical_overdrill_allowance_mm=preset.max_apical_overdrill_allowance_mm,
        thresholds=preset.thresholds,
        site_id=clean_site_id,
    )
    diag = guided_osteotomy_sequence_diagnostics(qc, case_tag="step7_drill_qc")
    return qc, diag, preset


def format_drill_sequence_qc_status(
    qc: Optional[OsteotomySequenceQC],
    diag: Optional[Dict[str, Any]],
    preset: Optional[DrillSequenceQCPreset],
) -> str:
    """Format a chairside Vietnamese QC summary line with explicit unmeasured-assumption disclosure."""
    if (
        qc is None
        or diag is None
        or preset is None
        or type(diag) is not dict
        or not isinstance(preset, DrillSequenceQCPreset)
        or not (
            hasattr(qc, "max_diameter_step_jump_mm_measured")
            and hasattr(qc, "final_diameter_mm")
        )
    ):
        return _UNKNOWN_QC_STATUS

    overall = diag.get("overall_status")
    if overall not in ("PASS", "FAIL"):
        return _UNKNOWN_QC_STATUS
    if (
        not _is_valid_preset_token(preset.preset_source)
        or type(preset.nominal_rpm) is not float
        or not math.isfinite(preset.nominal_rpm)
    ):
        return _UNKNOWN_QC_STATUS

    disclosure = (
        f" · Giả định: RPM {preset.nominal_rpm:.0f} & tưới nguội (không đo)"
        " · khe ống–mũi chỉ kiểm va chạm, CHƯA kiểm dẫn hướng (thiếu Ø thân/khoá mũi)"
    )

    if overall == "PASS":
        jump_val = qc.max_diameter_step_jump_mm_measured
        final_val = qc.final_diameter_mm
        jump_txt = (
            "—"
            if jump_val is None or type(jump_val) is not float or not math.isfinite(jump_val)
            else f"{jump_val:.2f} mm"
        )
        final_txt = (
            "—"
            if final_val is None or type(final_val) is not float or not math.isfinite(final_val)
            else f"{final_val:.2f} mm"
        )
        return (
            f"QC trình tự khoan: PASS · ESTIMATED · draft_ai · nguồn {preset.preset_source}"
            f" · cần bác sĩ xác nhận · ΔØ_max {jump_txt} · Ø_cuối {final_txt}{disclosure}"
        )

    blocking = diag.get("blocking_reasons")
    if (
        not isinstance(blocking, (list, tuple))
        or not blocking
        or not all(type(code) is str and code in _ALLOWED_REASONS for code in blocking)
    ):
        return _UNKNOWN_QC_STATUS
    return (
        f"QC trình tự khoan: FAIL ({', '.join(blocking)}) · ESTIMATED · draft_ai"
        f" · nguồn {preset.preset_source} · cần bác sĩ xác nhận{disclosure}"
    )
