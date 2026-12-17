"""V2-152: Pure-Python chairside wrapper for surgical guide irrigation vent & drill stack-up QC.

Produces validated ``allow_nan=False`` JSON diagnostics
(``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``,
``phi_free=True``) using import-bound ``ivn.phi_f06_guard`` helpers, analytical recomputation,
one case with distinct normalized sites and read-only ``ReviewGraph`` inspection.
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple
import unicodedata

from ivn.review import (
    Artifact as _ORIG_ARTIFACT,
    ReviewGraph as _ORIG_REVIEW_GRAPH,
    _AuditLogList as _ORIG_AUDIT_LOG_LIST,
)
from ivn.irrigation_drill_stackup_qc import (
    IRRIGATION_STACKUP_FAILURE_REASONS as _CANONICAL_REASONS,
    IRRIGATION_STACKUP_FAILURE_REASON_SET as _CANONICAL_REASON_SET,
    DrillStackupToleranceSpec,
    IrrigationDrillStackupError,
    IrrigationDrillStackupQC,
    IrrigationStackupThresholds,
    SleeveIrrigationVentSpec,
    _compute_irrigation_drill_stackup as _bound_compute_stackup,
    _dot3 as _bound_dot3,
    _evaluate_failure_reasons as _bound_eval_reasons,
    _radial_distance as _bound_radial_distance,
    _reject_glued_f06 as _bound_reject_glued_f06,
    _scaled_norm3 as _bound_scaled_norm3,
    _scaled_unit_vec3 as _bound_scaled_unit_vec3,
    _sub3 as _bound_sub3,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError as _PhiF06GuardError,
    validate_clean_identifier as _guard_clean_identifier,
    validate_clean_nested_payload as _guard_clean_nested_payload,
    validate_closed_failure_reasons as _guard_closed_failure_reasons,
    validate_strict_dataclass_dict as _guard_strict_dataclass_dict,
)

__all__ = [
    "IrrigationDrillStackupStepError",
    "irrigation_drill_stackup_diagnostics",
]

_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(IrrigationDrillStackupQC))
_VENT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveIrrigationVentSpec))
_STACKUP_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(DrillStackupToleranceSpec))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(IrrigationStackupThresholds))

_MAX_SITES = 64
_MAX_COORD_MM = 1.0e6
_MAX_GEOM_MM = 1.0e4
_MIN_SLEEVE_LEN_MM = 1.0e-3
_METRIC_TOL = 1.0e-12


class IrrigationDrillStackupStepError(ValueError):
    """Fail-closed validation error in chairside irrigation & drill stack-up diagnostics wrapper."""


_ORIG_RG_LOG_PROP = _ORIG_REVIEW_GRAPH.__dict__.get("log")
_RG_FIELDS = frozenset({
    "a", "_events", "_log_entries", "_artifact_specs", "_chain_bindings",
    "_retired_decision_seals", "_version_bump_ns", "_graph_nonce",
})
# Retain original descriptors without invoking them, including base-class ones.
_ORIG_CLASS_MEMBERS = {
    base: dict(vars(base))
    for cls in (_ORIG_REVIEW_GRAPH, _ORIG_AUDIT_LOG_LIST)
    for base in cls.__mro__
}


def _plain_mapping(value: Any) -> bool:
    return type(value) is dict and all(type(k) is str for k in value)


def _verify_review_graph(graph: Any) -> None:
    """Read the #134 storage directly. Never invoke log or injected descriptors."""
    if graph is None:
        return
    if (
        type(graph) is not _ORIG_REVIEW_GRAPH
        or type(_ORIG_RG_LOG_PROP) is not property
        or _ORIG_REVIEW_GRAPH.__dict__.get("log") is not _ORIG_RG_LOG_PROP
    ):
        raise IrrigationDrillStackupStepError("Invalid ReviewGraph type or log property")
    for cls in (_ORIG_REVIEW_GRAPH, _ORIG_AUDIT_LOG_LIST):
        for base in cls.__mro__:
            original = _ORIG_CLASS_MEMBERS.get(base)
            if original is None:
                raise IrrigationDrillStackupStepError("Unexpected review class hierarchy")
            for name, member in vars(base).items():
                if name in _RG_FIELDS or name == "_owner":
                    raise IrrigationDrillStackupStepError("Shadowed review storage")
                if original.get(name) is member:
                    continue
                if any(hasattr(type(member), method) for method in ("__get__", "__set__", "__delete__")):
                    raise IrrigationDrillStackupStepError("Unexpected review descriptor")

    state = object.__getattribute__(graph, "__dict__")
    if not _plain_mapping(state) or set(state) != _RG_FIELDS:
        raise IrrigationDrillStackupStepError("Invalid ReviewGraph fields")
    artifacts = state["a"]
    if not _plain_mapping(artifacts) or any(type(a) is not _ORIG_ARTIFACT for a in artifacts.values()):
        raise IrrigationDrillStackupStepError("Invalid ReviewGraph artifacts")
    log = state["_log_entries"]
    if type(log) is not _ORIG_AUDIT_LOG_LIST or type(state["_events"]) is not list:
        raise IrrigationDrillStackupStepError("Invalid ReviewGraph log or events")
    log_state = object.__getattribute__(log, "__dict__")
    if not _plain_mapping(log_state) or log_state.get("_owner") is not graph:
        raise IrrigationDrillStackupStepError("Invalid ReviewGraph log owner")
    if (
        type(state["_artifact_specs"]) is not dict
        or type(state["_chain_bindings"]) is not dict
        or type(state["_retired_decision_seals"]) is not set
        or type(state["_version_bump_ns"]) is not dict
        or type(state["_graph_nonce"]) is not str
    ):
        raise IrrigationDrillStackupStepError("Invalid ReviewGraph storage")


def _boundary_tol(threshold: float) -> float:
    """Own copy for chairside recomputation, independent of core module globals."""
    return 1.0e-12 * max(1.0, abs(threshold))


def _site_key(site_id: str) -> str:
    folded = unicodedata.normalize("NFKC", site_id).casefold()
    return "".join("-" if unicodedata.category(c) == "Pd" or c == "−" else c for c in folded)


def _clean_tag(value: Any, field_name: str) -> str:
    try:
        clean = _guard_clean_identifier(value, field_name=field_name, max_len=128)
        _bound_reject_glued_f06(clean)
        return clean
    except (_PhiF06GuardError, IrrigationDrillStackupError) as exc:
        raise IrrigationDrillStackupStepError(str(exc)) from None


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value) or abs(value) > max_abs:
        raise IrrigationDrillStackupStepError(f"{name}: expected finite exact float within bound")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise IrrigationDrillStackupStepError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _verify_point3(raw: Any, name: str) -> Tuple[float, float, float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise IrrigationDrillStackupStepError(f"{name}: expected 3-tuple of exact floats")
    return (
        _exact_float(raw[0], f"{name}[0]", max_abs=_MAX_COORD_MM),
        _exact_float(raw[1], f"{name}[1]", max_abs=_MAX_COORD_MM),
        _exact_float(raw[2], f"{name}[2]", max_abs=_MAX_COORD_MM),
    )


def _verify_single_qc(
    qc_item: Any, idx: int, *, _tol: Callable[[float], float] = _boundary_tol,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Independently verify one IrrigationDrillStackupQC (immune to all .validate() monkeypatches)."""
    label = f"qc_results[{idx}]"
    try:
        qc_dict = _guard_strict_dataclass_dict(qc_item, _QC_FIELDS, label=label, expected_type=IrrigationDrillStackupQC)
    except _PhiF06GuardError as exc:
        raise IrrigationDrillStackupStepError(str(exc)) from None

    # Class-level validate (defense-in-depth; NOT relied upon alone)
    try:
        IrrigationDrillStackupQC.validate(qc_item)
    except (IrrigationDrillStackupError, _PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise IrrigationDrillStackupStepError(f"{label} failed class-level validation (0 echo)") from None

    if type(qc_dict["evidence_tier"]) is not str or qc_dict["evidence_tier"] != "ESTIMATED":
        raise IrrigationDrillStackupStepError(f"{label}.evidence_tier must be 'ESTIMATED'")
    if type(qc_dict["review_mode"]) is not str or qc_dict["review_mode"] != "draft_ai":
        raise IrrigationDrillStackupStepError(f"{label}.review_mode must be 'draft_ai'")
    if type(qc_dict["requires_doctor_confirmation"]) is not bool or qc_dict["requires_doctor_confirmation"] is not True:
        raise IrrigationDrillStackupStepError(f"{label}.requires_doctor_confirmation must be True")

    clean_case_id = _clean_tag(qc_dict["case_id"], f"{label}.case_id")

    vent = qc_dict["vent_spec"]
    stackup = qc_dict["stackup_spec"]
    thresholds = qc_dict["thresholds"]
    try:
        v_dict = _guard_strict_dataclass_dict(
            vent, _VENT_FIELDS, label=f"{label}.vent_spec", expected_type=SleeveIrrigationVentSpec
        )
        s_dict = _guard_strict_dataclass_dict(
            stackup, _STACKUP_FIELDS, label=f"{label}.stackup_spec", expected_type=DrillStackupToleranceSpec
        )
        t_dict = _guard_strict_dataclass_dict(
            thresholds, _THR_FIELDS, label=f"{label}.thresholds", expected_type=IrrigationStackupThresholds
        )
    except _PhiF06GuardError as exc:
        raise IrrigationDrillStackupStepError(str(exc)) from None

    # Independent spec domain checks (immune even if all .validate() methods are monkeypatched)
    clean_site_id = _clean_tag(v_dict["site_id"], f"{label}.vent_spec.site_id")
    p_cor = _verify_point3(v_dict["sleeve_coronal_lps"], f"{label}.vent_spec.sleeve_coronal_lps")
    p_api = _verify_point3(v_dict["sleeve_apical_lps"], f"{label}.vent_spec.sleeve_apical_lps")
    p_crest = _verify_point3(v_dict["bone_crest_entry_lps"], f"{label}.vent_spec.bone_crest_entry_lps")
    r_in = _exact_float(
        v_dict["sleeve_inner_radius_mm"], f"{label}.vent_spec.sleeve_inner_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM
    )
    r_out = _exact_float(
        v_dict["sleeve_outer_radius_mm"], f"{label}.vent_spec.sleeve_outer_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM
    )
    if r_out <= r_in:
        raise IrrigationDrillStackupStepError(f"{label}.vent_spec: sleeve_outer_radius_mm must be > inner radius")
    if type(v_dict["has_irrigation_vent"]) is not bool:
        raise IrrigationDrillStackupStepError(f"{label}.vent_spec.has_irrigation_vent must be exact bool")
    if v_dict["vent_center_lps"] is None:
        if v_dict["has_irrigation_vent"]:
            raise IrrigationDrillStackupStepError(f"{label}.vent_spec.vent_center_lps required when has_irrigation_vent=True")
    else:
        _verify_point3(v_dict["vent_center_lps"], f"{label}.vent_spec.vent_center_lps")
    span = v_dict["vent_clear_radial_span_mm"]
    if span is not None or v_dict["has_irrigation_vent"]:
        _exact_float(span, "vent_clear_radial_span_mm", allow_negative=False, max_abs=_MAX_GEOM_MM)
    for k_vn in ("vent_width_mm", "vent_height_mm", "sleeve_wall_remaining_mm"):
        _exact_float(v_dict[k_vn], f"{label}.vent_spec.{k_vn}", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
    try:
        svec = _bound_sub3(p_api, p_cor)
        slen = _bound_scaled_norm3(svec)
        if slen < _MIN_SLEEVE_LEN_MM:
            raise IrrigationDrillStackupStepError(f"{label}.vent_spec: degenerate sleeve length")
        udir = _bound_scaled_unit_vec3(svec, "sleeve_axis")
        crest_delta = _bound_sub3(p_crest, p_api)
        if _bound_radial_distance(crest_delta, udir) > 1.0e-9:
            raise IrrigationDrillStackupStepError(f"{label}.vent_spec: off-axis crest entry")
        if _bound_dot3(crest_delta, udir) < 0.0:
            raise IrrigationDrillStackupStepError(f"{label}.vent_spec: bone_crest_entry_lps coronal to sleeve exit")
    except IrrigationDrillStackupError as exc:
        raise IrrigationDrillStackupStepError(str(exc)) from None

    _exact_float(
        s_dict["planned_osteotomy_depth_mm"],
        f"{label}.stackup_spec.planned_osteotomy_depth_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_GEOM_MM,
    )
    for k_sn in (
        "drill_stop_to_tip_mm",
        "drill_key_height_mm",
        "drill_tip_bevel_mm",
        "guide_seating_axial_tol_mm",
        "sleeve_bonding_axial_tol_mm",
        "key_and_stop_machining_tol_mm",
        "sleeve_radial_play_mm",
    ):
        _exact_float(s_dict[k_sn], f"{label}.stackup_spec.{k_sn}", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
    _exact_float(
        s_dict["guided_sleeve_height_mm"],
        f"{label}.stackup_spec.guided_sleeve_height_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_GEOM_MM,
    )
    if s_dict["guided_sleeve_height_mm"] > slen + _tol(slen):
        raise IrrigationDrillStackupStepError(f"{label}: unsupported guided height")
    if s_dict["drill_stop_to_tip_mm"] <= s_dict["drill_key_height_mm"]:
        raise IrrigationDrillStackupStepError(f"{label}: invalid drill stop length")
    _exact_float(
        s_dict["planned_apical_vital_clearance_mm"],
        f"{label}.stackup_spec.planned_apical_vital_clearance_mm",
        allow_negative=True,
        allow_zero=True,
        max_abs=_MAX_GEOM_MM,
    )

    for k_tn in (
        "min_vent_height_mm",
        "min_vent_width_mm",
        "max_vent_axial_offset_from_crest_mm",
        "min_sleeve_wall_around_vent_mm",
        "min_worst_case_vital_clearance_mm",
        "max_cumulative_axial_overshoot_mm",
        "max_apical_lateral_play_mm",
    ):
        _exact_float(t_dict[k_tn], f"{label}.thresholds.{k_tn}", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
    _exact_float(
        t_dict["min_vent_open_area_mm2"],
        f"{label}.thresholds.min_vent_open_area_mm2",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_GEOM_MM * _MAX_GEOM_MM,
    )
    if _exact_float(
        t_dict["max_angular_play_deg"],
        f"{label}.thresholds.max_angular_play_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=90.0,
    ) >= 90.0:
        raise IrrigationDrillStackupStepError(f"{label}.thresholds.max_angular_play_deg must be < 90")

    try:
        reasons_t = _guard_closed_failure_reasons(
            qc_dict["failure_reasons"], _CANONICAL_REASON_SET, field_name=f"{label}.failure_reasons"
        )
    except _PhiF06GuardError as exc:
        raise IrrigationDrillStackupStepError(str(exc)) from None

    if type(qc_dict["passed"]) is not bool:
        raise IrrigationDrillStackupStepError(f"{label}.passed must be exact bool")
    if type(qc_dict["status"]) is not str or qc_dict["status"] not in ("PASS", "FAIL"):
        raise IrrigationDrillStackupStepError(f"{label}.status must be 'PASS' or 'FAIL'")

    try:
        exp = _bound_compute_stackup(vent, stackup, thresholds, _tol=_tol, _reasons=_bound_eval_reasons)
    except (IrrigationDrillStackupError, ValueError, TypeError):
        raise IrrigationDrillStackupStepError(f"{label}: analytical recomputation failed") from None

    if (
        qc_dict["status"] != exp["status"]
        or qc_dict["passed"] is not exp["passed"]
        or reasons_t != exp["failure_reasons"]
    ):
        raise IrrigationDrillStackupStepError(f"{label}: verdict contradicts recomputed geometry/stack-up")

    got_m: Dict[str, Any] = {}
    for fname in (
        "sleeve_length_mm",
        "sleeve_exit_to_crest_axial_mm",
        "coronal_to_crest_mm",
        "total_drill_reach_mm",
        "effective_vent_height_mm",
        "effective_vent_width_mm",
        "effective_vent_open_area_mm2",
        "effective_vent_arc_deg",
        "angular_play_deg",
        "angular_play_axial_shortening_mm",
        "apical_lateral_play_mm",
        "cumulative_axial_overshoot_linear_mm",
        "cumulative_axial_overshoot_rss_mm",
        "worst_case_vital_clearance_mm",
    ):
        ev = float(exp[fname])
        gv = _exact_float(qc_dict[fname], f"{label}.{fname}", max_abs=_MAX_COORD_MM * _MAX_COORD_MM)
        if abs(gv - ev) > _METRIC_TOL * max(1.0, abs(ev)):
            raise IrrigationDrillStackupStepError(f"{label}.{fname} contradicts recomputed metrics")
        got_m[fname] = gv

    for opt_name in ("vent_to_sleeve_exit_alignment_mm", "vent_axial_offset_from_crest_mm"):
        ev_opt = exp[opt_name]
        gv_opt = qc_dict[opt_name]
        if ev_opt is None:
            if gv_opt is not None:
                raise IrrigationDrillStackupStepError(f"{label}.{opt_name} must be None when vent absent")
            got_m[opt_name] = None
        else:
            gv_f = _exact_float(gv_opt, f"{label}.{opt_name}", max_abs=_MAX_COORD_MM)
            if abs(gv_f - float(ev_opt)) > _METRIC_TOL * max(1.0, abs(float(ev_opt))):
                raise IrrigationDrillStackupStepError(f"{label}.{opt_name} contradicts recomputed metrics")
            got_m[opt_name] = gv_f

    stored_reasons = _bound_eval_reasons(
        _tol=_tol,
        stop_mismatch="DRILL_STOP_PLAN_MISMATCH" in exp["failure_reasons"],
        has_vent=v_dict["has_irrigation_vent"],
        raw_vent_height_mm=v_dict["vent_height_mm"],
        effective_vent_height_mm=got_m["effective_vent_height_mm"],
        effective_vent_width_mm=got_m["effective_vent_width_mm"],
        effective_vent_open_area_mm2=got_m["effective_vent_open_area_mm2"],
        vent_axial_offset_from_crest_mm=got_m["vent_axial_offset_from_crest_mm"],
        sleeve_wall_remaining_mm=v_dict["sleeve_wall_remaining_mm"],
        cumulative_axial_overshoot_linear_mm=got_m["cumulative_axial_overshoot_linear_mm"],
        worst_case_vital_clearance_mm=got_m["worst_case_vital_clearance_mm"],
        angular_play_deg=got_m["angular_play_deg"],
        apical_lateral_play_mm=got_m["apical_lateral_play_mm"],
        thresholds=thresholds,
    )
    if stored_reasons != exp["failure_reasons"]:
        raise IrrigationDrillStackupStepError(f"{label}: stored scalar metrics contradict failure_reasons")

    row: Dict[str, Any] = {
        "case_id": clean_case_id,
        "site_id": clean_site_id,
        "status": qc_dict["status"],
        "passed": qc_dict["passed"],
        "has_irrigation_vent": v_dict["has_irrigation_vent"],
        "vent_clear_radial_span_mm": span,
        "drill_stop_to_tip_mm": s_dict["drill_stop_to_tip_mm"],
        "drill_key_height_mm": s_dict["drill_key_height_mm"],
        "sleeve_length_mm": got_m["sleeve_length_mm"],
        "sleeve_exit_to_crest_axial_mm": got_m["sleeve_exit_to_crest_axial_mm"],
        "coronal_to_crest_mm": got_m["coronal_to_crest_mm"],
        "total_drill_reach_mm": got_m["total_drill_reach_mm"],
        "effective_vent_height_mm": got_m["effective_vent_height_mm"],
        "effective_vent_width_mm": got_m["effective_vent_width_mm"],
        "effective_vent_open_area_mm2": got_m["effective_vent_open_area_mm2"],
        "effective_vent_arc_deg": got_m["effective_vent_arc_deg"],
        "vent_to_sleeve_exit_alignment_mm": got_m["vent_to_sleeve_exit_alignment_mm"],
        "vent_axial_offset_from_crest_mm": got_m["vent_axial_offset_from_crest_mm"],
        "sleeve_wall_remaining_mm": float(v_dict["sleeve_wall_remaining_mm"]),
        "angular_play_deg": got_m["angular_play_deg"],
        "angular_play_axial_shortening_mm": got_m["angular_play_axial_shortening_mm"],
        "apical_lateral_play_mm": got_m["apical_lateral_play_mm"],
        "cumulative_axial_overshoot_linear_mm": got_m["cumulative_axial_overshoot_linear_mm"],
        "cumulative_axial_overshoot_rss_mm": got_m["cumulative_axial_overshoot_rss_mm"],
        "worst_case_vital_clearance_mm": got_m["worst_case_vital_clearance_mm"],
        "failure_reasons": list(reasons_t),
    }
    return clean_site_id, row, exp


def irrigation_drill_stackup_diagnostics(
    qc_results: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build ``allow_nan=False`` JSON stack-up diagnostics for one case.

    Accepts a single :class:`IrrigationDrillStackupQC` or an exact ``list``/``tuple`` of 1..64 results.
    Checks site uniqueness after NFKC, case folding and dash normalization,
    recomputes metrics from persisted specs and leaves ``review_graph`` untouched.
    """
    clean_tag = _clean_tag(case_tag, "case_tag")

    _verify_review_graph(review_graph)

    if type(qc_results) is IrrigationDrillStackupQC:
        items: List[Any] = [qc_results]
    elif type(qc_results) in (list, tuple):
        if len(qc_results) == 0 or len(qc_results) > _MAX_SITES:
            raise IrrigationDrillStackupStepError(f"qc_results must contain 1..{_MAX_SITES} IrrigationDrillStackupQC items")
        items = list(qc_results)
    else:
        raise IrrigationDrillStackupStepError(
            "qc_results must be IrrigationDrillStackupQC or an exact list/tuple of IrrigationDrillStackupQC"
        )

    seen_sites: set[str] = set()
    site_rows: List[Dict[str, Any]] = []
    reason_set: set[str] = set()

    for idx, qc_item in enumerate(items):
        sid, row, _exp = _verify_single_qc(qc_item, idx)
        if site_rows and row["case_id"] != site_rows[0]["case_id"]:
            raise IrrigationDrillStackupStepError("All sites must belong to one case")
        key = _site_key(sid)
        if key in seen_sites:
            raise IrrigationDrillStackupStepError("Duplicate normalized site_id")
        seen_sites.add(key)
        site_rows.append(row)
        reason_set.update(row["failure_reasons"])

    all_passed = all(r["passed"] is True for r in site_rows)
    ordered_reasons = [r for r in _CANONICAL_REASONS if r in reason_set]

    payload: Dict[str, Any] = {
        "diagnostics_kind": "irrigation_drill_stackup_qc",
        "case_tag": clean_tag,
        "status": "PASS" if all_passed else "FAIL",
        "overall_status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "n_sites": len(site_rows),
        "min_worst_case_vital_clearance_mm": min(r["worst_case_vital_clearance_mm"] for r in site_rows),
        "max_cumulative_axial_overshoot_linear_mm": max(r["cumulative_axial_overshoot_linear_mm"] for r in site_rows),
        "max_cumulative_axial_overshoot_rss_mm": max(r["cumulative_axial_overshoot_rss_mm"] for r in site_rows),
        "max_angular_play_deg": max(r["angular_play_deg"] for r in site_rows),
        "max_apical_lateral_play_mm": max(r["apical_lateral_play_mm"] for r in site_rows),
        "all_failure_reasons": ordered_reasons,
        "sites": site_rows,
    }

    try:
        _guard_clean_nested_payload(payload)
    except _PhiF06GuardError as exc:
        raise IrrigationDrillStackupStepError(str(exc)) from None

    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
