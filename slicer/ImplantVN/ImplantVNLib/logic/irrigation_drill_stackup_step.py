"""V2-152: Pure-Python chairside wrapper for surgical guide irrigation vent & drill stack-up QC.

Produces validated ``allow_nan=False`` JSON diagnostics
(``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``,
``phi_free=True``) using import-bound ``ivn.phi_f06_guard`` helpers, analytical recomputation,
one case with distinct normalized sites and read-only ``ReviewGraph`` inspection.
"""
from __future__ import annotations

import copyreg
from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple
import unicodedata

from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED,
    Artifact as _ORIG_ARTIFACT,
    ReviewGraph as _ORIG_REVIEW_GRAPH,
    _AuditLogList as _ORIG_AUDIT_LOG_LIST,
    _REQUIRED_CREATE_EVENT_KEYS,
    _REQUIRED_EVENT_KEYS,
    _REQUIRED_LOG_KEYS,
    _RESERVED_NOTE_RE,
    _parse_tz_timestamp,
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
_GRAPH_FIELDS = {
    "a": dict,
    "_events": list,
    "_log_entries": _ORIG_AUDIT_LOG_LIST,
    "_artifact_specs": dict,
    "_chain_bindings": dict,
    "_retired_decision_seals": set,
    "_version_bump_ns": dict,
    "_graph_nonce": str,
}

_ARTIFACT_FIELDS = frozenset(f.name for f in _dc_fields(_ORIG_ARTIFACT))
_REVIEW_STATES = frozenset(_REVIEW_ALLOWED)
_BINDING_FIELDS = frozenset({
    "full_payload_digest", "approved_scope", "locked", "locked_at_ns",
    "pre_approval", "decision_aids", "seals",
})


def _storage_layout(cls):
    # Materialize the cache that deepcopy would otherwise add after pinning.
    copyreg._slotnames(cls)
    # Py3.14 (PEP 649) lazily adds __annotate_func__/__annotations_cache__ to the class on first
    # get_type_hints (another step module does this at import). Prime it BEFORE pinning so import
    # order across modules/tests cannot change the pinned namespace.
    try:
        from typing import get_type_hints as _prime_type_hints
        _prime_type_hints(cls)
    except Exception:
        pass
    # Snapshot the complete namespaces, including attributes that are not descriptors.
    # PythonSlicer 3.9 has a native list.__getattribute__. Only pin user-defined bases.
    mro = type.__getattribute__(cls, "__mro__")
    entries = tuple(
        (base, dict(vars(base))) for base in mro if base is not object and base is not list
    )
    return cls, mro, entries


_REVIEW_LAYOUTS = tuple(
    _storage_layout(cls) for cls in (_ORIG_REVIEW_GRAPH, _ORIG_ARTIFACT, _ORIG_AUDIT_LOG_LIST)
)


def _check_review_layouts() -> None:
    for cls, expected, entries in _REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise IrrigationDrillStackupStepError("review_graph: INVALID_CLASS_LAYOUT")
        for base, originals in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (
                any(type(k) is not str for k in namespace)
                or namespace.keys() != originals.keys()
                or any(namespace[k] is not member for k, member in originals.items())
                or (cls is _ORIG_AUDIT_LOG_LIST and "_owner" in namespace)
                or (cls is _ORIG_REVIEW_GRAPH and any(k in namespace for k in _GRAPH_FIELDS))
            ):
                raise IrrigationDrillStackupStepError("review_graph: INVALID_DESCRIPTOR")


def _plain_dict(value: object) -> bool:
    # Even a literal lookup or a keys-view comparison can invoke a hostile __eq__.
    return type(value) is dict and all(type(k) is str for k in value)


def _check_review_metadata(state: Dict[str, Any], current: Dict[str, Tuple[int, str]]) -> None:
    nonce = state["_graph_nonce"]
    bumps = state["_version_bump_ns"]
    if (
        len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce)
        or not _plain_dict(bumps)
        or any(aid not in current or type(ns) is not int or ns < 0 for aid, ns in bumps.items())
        or any(type(seal) is not str for seal in state["_retired_decision_seals"])
    ):
        raise IrrigationDrillStackupStepError("review_graph: INVALID_METADATA")
    # Decision chain keys are tuples of (artifact ID, version) pairs.
    for chain, record in state["_chain_bindings"].items():
        if (type(chain) is not tuple or not chain
                or not _plain_dict(record) or record.keys() != _BINDING_FIELDS):
            raise IrrigationDrillStackupStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (
                type(pair) is not tuple or len(pair) != 2
                or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1
                or pair[0] not in current or current[pair[0]][0] != pair[1]
            ):
                raise IrrigationDrillStackupStepError("review_graph: INVALID_BINDING")
        scope = record["approved_scope"]
        if (
            type(record["full_payload_digest"]) is not str or not record["full_payload_digest"]
            or type(record["locked"]) is not bool or type(record["pre_approval"]) is not bool
            or type(record["locked_at_ns"]) is not int or record["locked_at_ns"] < 0
            or (scope is not None and (
                type(scope) is not tuple or not scope or any(type(s) is not str for s in scope)
            ))
            or any(
                type(record[key]) is not set or not record[key] or any(type(s) is not str for s in record[key])
                for key in ("decision_aids", "seals")
            )
        ):
            raise IrrigationDrillStackupStepError("review_graph: INVALID_BINDING")


def _review_artifact_states(artifacts: dict, specs: dict) -> Dict[str, Tuple[int, str]]:
    if not _plain_dict(artifacts) or not _plain_dict(specs) or artifacts.keys() != specs.keys():
        raise IrrigationDrillStackupStepError("review_graph: INVALID_KEYS")
    current = {}
    for aid, artifact in artifacts.items():
        if type(artifact) is not _ORIG_ARTIFACT:
            raise IrrigationDrillStackupStepError("review_graph: INVALID_ARTIFACT")
        raw = object.__getattribute__(artifact, "__dict__")
        if not _plain_dict(raw) or raw.keys() != _ARTIFACT_FIELDS:
            raise IrrigationDrillStackupStepError("review_graph: INVALID_ARTIFACT")
        spec, deps = specs[aid], raw["depends_on"]
        if (
            type(raw["id"]) is not str or raw["id"] != aid or not aid
            or type(raw["kind"]) is not str or not raw["kind"]
            or type(raw["version"]) is not int or raw["version"] < 1
            or type(raw["state"]) is not str or raw["state"] not in _REVIEW_STATES
            or type(deps) is not list or any(type(d) is not str for d in deps)
            or type(spec) is not tuple or len(spec) != 2 or type(spec[0]) is not str
            or type(spec[1]) is not tuple or any(type(d) is not str for d in spec[1])
            or spec != (raw["kind"], tuple(deps))
        ):
            raise IrrigationDrillStackupStepError("review_graph: INVALID_ARTIFACT")
        current[aid] = (raw["version"], raw["state"])
    return current


def _check_review_records(events: list, log: list, specs: dict, current: dict) -> None:
    if list.__len__(log) != list.__len__(events):
        raise IrrigationDrillStackupStepError("review_graph: INVALID_LOG_LENGTH")
    previous = None
    seen = {}
    for event, entry in zip(list.__iter__(events), list.__iter__(log)):
        if not _plain_dict(event) or not _plain_dict(entry):
            raise IrrigationDrillStackupStepError("review_graph: INVALID_RECORD")
        op = event.get("op")
        if type(op) is not str or op not in ("create", "transition", "new_version", "cascade_superseded", "manual"):
            raise IrrigationDrillStackupStepError("review_graph: INVALID_RECORD")
        keys = _REQUIRED_CREATE_EVENT_KEYS if op == "create" else _REQUIRED_EVENT_KEYS
        if event.keys() != keys or entry.keys() != _REQUIRED_LOG_KEYS:
            raise IrrigationDrillStackupStepError("review_graph: INVALID_RECORD")
        # The public log escapes reserved clinician notes, unlike the structured event.
        for key in _REQUIRED_LOG_KEYS:
            value = event[key]
            if type(value) is not str and not (key == "from" and value is None):
                raise IrrigationDrillStackupStepError("review_graph: INVALID_RECORD")
            if key == "note" and op == "transition" and _RESERVED_NOTE_RE.fullmatch(value):
                value = f"clinician_note: {value}"
            if type(entry[key]) is not type(value) or entry[key] != value:
                raise IrrigationDrillStackupStepError("review_graph: LOG_EVENT_MISMATCH")
        stamp = _parse_tz_timestamp(event["t"])
        aid, version = event["artifact"], event["version"]
        if (
            stamp is None or (previous is not None and stamp < previous)
            or aid not in specs or type(version) is not int or version < 1
            or event["to"] not in _REVIEW_STATES or not event["by"].strip()
        ):
            raise IrrigationDrillStackupStepError("review_graph: INVALID_RECORD")
        previous = stamp
        if op == "create":
            deps = event["depends_on"]
            if (
                aid in seen or event["from"] is not None or event["to"] != "draft_ai"
                or type(event["kind"]) is not str or (type(deps) is not tuple and type(deps) is not list)
                or any(type(d) is not str or d not in seen for d in deps)
                or (event["kind"], tuple(deps)) != specs[aid]
            ):
                raise IrrigationDrillStackupStepError("review_graph: INVALID_RECORD")
        else:
            prior_version = version - 1 if op == "new_version" else version
            if seen.get(aid) != (prior_version, event["from"]):
                raise IrrigationDrillStackupStepError("review_graph: INVALID_RECORD")
        seen[aid] = (version, event["to"])
    if seen != current:
        raise IrrigationDrillStackupStepError("review_graph: ARTIFACT_EVENT_MISMATCH")


def _verify_review_graph(graph: object) -> None:
    """Inspect storage directly without invoking log or changing graph state."""
    if graph is None:
        return
    if type(graph) is not _ORIG_REVIEW_GRAPH:
        raise IrrigationDrillStackupStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    if type(_ORIG_RG_LOG_PROP) is not property:
        raise IrrigationDrillStackupStepError("review_graph: INVALID_LOG_DESCRIPTOR")
    _check_review_layouts()
    state = object.__getattribute__(graph, "__dict__")
    if (
        not _plain_dict(state)
        or state.keys() != _GRAPH_FIELDS.keys()
        or any(type(state[key]) is not expected for key, expected in _GRAPH_FIELDS.items())
    ):
        raise IrrigationDrillStackupStepError("review_graph: INVALID_GRAPH_STATE")
    log_state = object.__getattribute__(state["_log_entries"], "__dict__")
    if (
        not _plain_dict(log_state)
        or set(log_state.keys()) != {"_owner"}
        or log_state["_owner"] is not graph
    ):
        raise IrrigationDrillStackupStepError("review_graph: INVALID_LOG_OWNER")
    specs = state["_artifact_specs"]
    current = _review_artifact_states(state["a"], specs)
    _check_review_metadata(state, current)
    _check_review_records(state["_events"], state["_log_entries"], specs, current)


def _boundary_tol(threshold: float) -> float:
    """Own copy for chairside recomputation, independent of core module globals."""
    return 1.0e-12 * max(1.0, abs(threshold))


def _site_key(site_id: str) -> str:
    folded = unicodedata.normalize("NFKC", site_id).casefold()
    return "".join("-" if unicodedata.category(c) == "Pd" or c == "−" else c for c in folded)


def _clean_tag(value: Any, field_name: str, *, _reject=_bound_reject_glued_f06) -> str:
    try:
        clean = _guard_clean_identifier(value, field_name=field_name, max_len=128)
        _reject(clean)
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
        # Independent physical bound: the remaining collar wall cannot exceed
        # max(radial wall, sleeve length) (+1e-9 mm), even if validate() is patched.
        if v_dict["sleeve_wall_remaining_mm"] > max(r_out - r_in, slen) + 1.0e-9:
            raise IrrigationDrillStackupStepError(
                f"{label}.vent_spec.sleeve_wall_remaining_mm exceeds the physical sleeve/collar wall"
            )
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


# ---------------------------------------------------------------------------
# Wave 26 Slice 8 (#213): Hardened zero-echo preset loader, GuidePipelineResult
# adapter & clinical-honesty status formatter for V2-152 irrigation & drill stack-up QC
# ---------------------------------------------------------------------------

from collections.abc import (
    Mapping as _a213_Mapping,
)
import os as _a213_os
from pathlib import (
    Path as _a213_Path,
)
import stat as _a213_stat
import sys as _a213_sys
from typing import (
    Sequence as _a213_Sequence,
    Union as _a213_Union,
)

from ivn.irrigation_drill_stackup_qc import (
    evaluate_irrigation_drill_stackup_qc as _a213_EVAL_QC,
)
from ivn.phi_f06_guard import (
    validate_clean_identifier as _a213_VALIDATE_CLEAN_TEXT_ID,
)

_a213_JSON_LOADS = json.loads
_a213_JSON_DUMPS = json.dumps
_a213_JSON_DECODE_ERROR = json.JSONDecodeError
_a213_ISFINITE = math.isfinite
_a213_COPYSIGN = math.copysign
_a213_NORMALIZE = unicodedata.normalize
_a213_PHI_F06_GUARD_ERROR = _PhiF06GuardError
_a213_VALIDATE_CLEAN_ID = _guard_clean_identifier
_a213_VALIDATE_CLEAN_PAYLOAD = _guard_clean_nested_payload
_a213_VENT_CLS = SleeveIrrigationVentSpec
_a213_STACKUP_CLS = DrillStackupToleranceSpec
_a213_THR_CLS = IrrigationStackupThresholds
_a213_QC_CLS = IrrigationDrillStackupQC
_a213_QC_ERROR_CLS = IrrigationDrillStackupError
_a213_DIAG_FN = irrigation_drill_stackup_diagnostics
_a213_VERIFY_RG = _verify_review_graph
_a213_REJECT_GLUED_F06 = _bound_reject_glued_f06
_a213_SUB3 = _bound_sub3
_a213_DOT3 = _bound_dot3
_a213_NORM3 = _bound_scaled_norm3
_a213_UNIT3 = _bound_scaled_unit_vec3
_a213_RADIAL_DIST = _bound_radial_distance
_a213_SITE_KEY = _site_key
_a213_BOUNDARY_TOL = _boundary_tol
_a213_CANONICAL_REASONS = _CANONICAL_REASONS
_a213_CANONICAL_REASON_SET = _CANONICAL_REASON_SET
_a213_THR_FIELDS = _THR_FIELDS

DEFAULT_IRRIGATION_DRILL_STACKUP_QC_PRESET: _a213_Path = (
    _a213_Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "irrigation_drill_stackup_qc_ivn.json"
)

_a213_MAX_PRESET_BYTES: int = 65536
_a213_MAX_DISCLAIMER_CHARS: int = 1024
_a213_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a213_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
    {
        "schema_version",
        "preset_id",
        "preset_source",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "disclaimer_vi",
        "assumptions",
        "parameters",
    }
)
_a213_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset({"default_has_irrigation_vent"})
_a213_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }
)
_a213_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})

_a213_SLEEVE_PLACEMENT_KEYS: FrozenSet[str] = frozenset(
    {
        "sleeve",
        "axis_lps",
        "platform_lps",
        "bottom_center_lps",
        "top_center_lps",
        "reference_point_lps",
    }
)
_a213_SLEEVE_SPEC_KEYS: FrozenSet[str] = frozenset(
    {
        "inner_diameter_mm",
        "outer_diameter_mm",
        "height_mm",
        "offset_mm",
        "lip",
    }
)
_a213_LIP_KEYS: FrozenSet[str] = frozenset({"diameter_mm", "height_mm"})
_a213_SEAT_KEYS: FrozenSet[str] = frozenset(
    {
        "seat_diameter_mm",
        "channel_diameter_mm",
        "opening_side",
        "shoulder_from_bottom_mm",
    }
)
_a213_SEAT_OPENING_SIDES: FrozenSet[str] = frozenset({"coronal", "apical"})

_a213_MANDATORY_STACKUP_KEYS: FrozenSet[str] = frozenset(
    {
        "planned_osteotomy_depth_mm",
        "drill_stop_to_tip_mm",
        "drill_key_height_mm",
        "drill_tip_bevel_mm",
        "guide_seating_axial_tol_mm",
        "sleeve_bonding_axial_tol_mm",
        "key_and_stop_machining_tol_mm",
        "sleeve_radial_play_mm",
        "planned_apical_vital_clearance_mm",
    }
)
_a213_OPTIONAL_STACKUP_KEYS: FrozenSet[str] = frozenset(
    {"guided_sleeve_height_mm", "sleeve_inner_radius_mm"}
)
_a213_ALLOWED_STACKUP_KEYS: FrozenSet[str] = _a213_MANDATORY_STACKUP_KEYS | _a213_OPTIONAL_STACKUP_KEYS

_a213_VENT_INPUT_KEYS: FrozenSet[str] = frozenset(
    {
        "has_irrigation_vent",
        "vent_center_lps",
        "vent_width_mm",
        "vent_height_mm",
        "vent_clear_radial_span_mm",
        "sleeve_wall_remaining_mm",
    }
)
_a213_VENT_REQUIRED_ACTIVE_KEYS: FrozenSet[str] = frozenset(
    {
        "vent_center_lps",
        "vent_width_mm",
        "vent_height_mm",
        "vent_clear_radial_span_mm",
    }
)

_a213_REASON_DRILL_STOP: str = "DRILL_STOP_HOUSING_NOT_MODELED"
_a213_REASON_GUIDED_H_NON_POS: str = "GUIDED_SLEEVE_HEIGHT_NON_POSITIVE"
_a213_REASON_KIT_UNVERIFIED: str = "DRILL_KIT_STACKUP_UNVERIFIED"
_a213_REASON_CREST_ASSUMED: str = "BONE_CREST_ASSUMED_AT_PLATFORM"

_a213_UNKNOWN_QC_STATUS: str = (
    "QC tưới nguội và dung sai mũi khoan có cữ chặn: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_IRRIGATION_DRILL_STACKUP_QC_PRESET",
    "IrrigationDrillStackupQCPreset",
    "load_irrigation_drill_stackup_qc_preset",
    "evaluate_guide_result_irrigation_stackup_qc",
    "format_irrigation_drill_stackup_qc_status",
]


class IrrigationDrillStackupQCPreset:
    """Validated immutable chairside preset for irrigation vent & guided-drill stack-up QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "default_has_irrigation_vent",
        "disclaimer_vi",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    )

    def __init__(
        self,
        schema_version: int,
        preset_id: str,
        preset_source: str,
        thresholds: IrrigationStackupThresholds,
        default_has_irrigation_vent: bool,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "default_has_irrigation_vent", default_has_irrigation_vent)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"cannot delete field {name!r}")

    def __eq__(self, other: object) -> bool:
        if type(other) is not IrrigationDrillStackupQCPreset:
            return NotImplemented
        return all(
            getattr(self, fname) == getattr(other, fname)
            for fname in IrrigationDrillStackupQCPreset.__slots__
        )

    def __hash__(self) -> int:
        return hash(
            tuple(getattr(self, fname) for fname in IrrigationDrillStackupQCPreset.__slots__)
        )

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{fname}={getattr(self, fname)!r}"
            for fname in IrrigationDrillStackupQCPreset.__slots__
        )
        return f"IrrigationDrillStackupQCPreset({parts})"


def _a213_clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _a213_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a213_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a213_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a213_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a213_reject_non_finite_preset_constant(_token: str) -> Any:
    raise IrrigationDrillStackupStepError(
        "irrigation_drill_stackup_qc_preset: NON_FINITE_JSON_CONSTANT"
    )


def _a213_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: DUPLICATE_JSON_KEY"
            )
        out[key] = val
    return out


def _a213_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    max_value: float,
) -> float:
    """Validate built-in int or float (rejecting bool, subclasses, NaN, Inf, -0.0)."""
    if type(value) not in (int, float):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_NUMERIC_PARAMETER"
        )
    try:
        fv = float(value)
    except OverflowError:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: NUMERIC_OVERFLOW"
        ) from None
    if not _a213_ISFINITE(fv):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: NON_FINITE_PARAMETER"
        )
    if fv == 0.0 and _a213_COPYSIGN(1.0, fv) < 0.0:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: NEGATIVE_ZERO_REJECTED"
        )
    if abs(fv) > max_value:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: PARAMETER_OUT_OF_RANGE"
        )
    if allow_zero:
        if fv < 0.0:
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: NEGATIVE_PARAMETER_REJECTED"
            )
    else:
        if fv <= 0.0:
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: NON_POSITIVE_PARAMETER_REJECTED"
            )
    return _a213_clean_zero(fv)


def _a213_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_DISCLAIMER"
        )
    if len(value) > _a213_MAX_DISCLAIMER_CHARS:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_DISCLAIMER"
        )
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_DISCLAIMER"
        )
    try:
        cleaned = _a213_VALIDATE_CLEAN_TEXT_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a213_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        _a213_REJECT_GLUED_F06(cleaned)
        return cleaned
    except (_a213_PHI_F06_GUARD_ERROR, _a213_QC_ERROR_CLS):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_DISCLAIMER"
        ) from None


def _a213_is_macos_root_alias(path: _a213_Path) -> bool:
    return (
        _a213_sys.platform == "darwin"
        and path.is_absolute()
        and str(path) in ("/var", "/tmp", "/etc")
    )


def _a213_assert_not_symlink_or_junction(cur: _a213_Path) -> None:
    if _a213_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: SYMLINK_PATH_REJECTED"
            )
        is_junction = getattr(_a213_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: SYMLINK_PATH_REJECTED"
            )
        lst = _a213_os.lstat(cur)
    except IrrigationDrillStackupStepError:
        raise
    except OSError:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    if (
        _a213_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a213_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: SYMLINK_PATH_REJECTED"
        )


def _a213_assert_no_symlink_chain(path: _a213_Path) -> None:
    """Reject symlinks or junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a213_Path] = None
        for part in path.parts:
            cur = _a213_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a213_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a213_Path.cwd() / path
        except OSError:
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: UNREADABLE_PRESET_FILE"
            ) from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a213_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a213_assert_not_symlink_or_junction(cur_abs)


def _a213_read_regular_preset_text(path: _a213_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a213_assert_no_symlink_chain(path)
    try:
        lst = _a213_os.lstat(path)
    except OSError:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None

    if (
        _a213_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a213_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a213_stat.S_ISREG(lst.st_mode)
    ):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: NOT_REGULAR_FILE"
        )
    if lst.st_size > _a213_MAX_PRESET_BYTES:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: PRESET_FILE_TOO_LARGE"
        )

    try:
        resolved = path.resolve(strict=True)
        rst = _a213_os.lstat(resolved)
    except OSError:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    if (
        _a213_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a213_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a213_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: NOT_REGULAR_FILE"
        )
    if rst.st_size > _a213_MAX_PRESET_BYTES:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: PRESET_FILE_TOO_LARGE"
        )

    flags = _a213_os.O_RDONLY | getattr(_a213_os, "O_NOFOLLOW", 0)
    try:
        fd = _a213_os.open(_a213_os.fspath(path), flags)
    except OSError:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: UNABLE_TO_OPEN_PRESET"
        ) from None

    try:
        fst = _a213_os.fstat(fd)
        if (
            not _a213_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a213_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: INVALID_FILE_DESCRIPTOR"
            )
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a213_os.read(fd, _a213_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a213_MAX_PRESET_BYTES:
                raise IrrigationDrillStackupStepError(
                    "irrigation_drill_stackup_qc_preset: PRESET_FILE_TOO_LARGE"
                )
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except IrrigationDrillStackupStepError:
        raise
    except OSError:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    finally:
        try:
            _a213_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_UTF8"
        ) from None


def load_irrigation_drill_stackup_qc_preset(
    preset_path: Optional[_a213_Union[_a213_Path, str, _a213_os.PathLike]] = None,
) -> IrrigationDrillStackupQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/irrigation_drill_stackup_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_IRRIGATION_DRILL_STACKUP_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: EMPTY_PRESET_PATH"
            )
        path = _a213_Path(preset_path)
    elif isinstance(preset_path, _a213_os.PathLike):
        try:
            raw_fspath = _a213_os.fspath(preset_path)
        except (TypeError, ValueError):
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: INVALID_PRESET_PATH"
            ) from None
        if type(raw_fspath) is not str:
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: INVALID_PRESET_PATH"
            )
        if not raw_fspath or not raw_fspath.strip():
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc_preset: EMPTY_PRESET_PATH"
            )
        path = _a213_Path(raw_fspath)
    else:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_PRESET_PATH"
        )

    text = _a213_read_regular_preset_text(path)
    try:
        raw = _a213_JSON_LOADS(
            text,
            parse_constant=_a213_reject_non_finite_preset_constant,
            object_pairs_hook=_a213_reject_duplicate_preset_keys,
        )
    except IrrigationDrillStackupStepError:
        raise
    except (_a213_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_JSON_SYNTAX"
        ) from None

    if type(raw) is not dict:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: EXPECTED_JSON_OBJECT"
        )
    if set(raw.keys()) != _a213_PRESET_TOP_KEYS:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_TOP_LEVEL_KEYS"
        )

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: UNSUPPORTED_SCHEMA_VERSION"
        )

    preset_id = raw["preset_id"]
    if not _a213_is_valid_preset_token(preset_id):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_PRESET_ID"
        )
    try:
        preset_id = _a213_VALIDATE_CLEAN_ID(preset_id, field_name="preset_id")
        _a213_REJECT_GLUED_F06(preset_id)
    except (_a213_PHI_F06_GUARD_ERROR, _a213_QC_ERROR_CLS):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_PRESET_ID"
        ) from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a213_ALLOWED_PRESET_SOURCES:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_PRESET_SOURCE"
        )

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: FRAME_MUST_BE_CBCT_LPS"
        )
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: UNITS_MUST_BE_MM"
        )
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED"
        )
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI"
        )
    if raw["requires_doctor_confirmation"] is not True:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: CONFIRMATION_MUST_BE_TRUE"
        )

    disclaimer_vi = _a213_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a213_PRESET_ASSUMPTIONS_KEYS:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_ASSUMPTIONS_SECTION"
        )
    default_has_vent = assumptions["default_has_irrigation_vent"]
    if type(default_has_vent) is not bool or default_has_vent is not False:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: DEFAULT_HAS_IRRIGATION_VENT_MUST_BE_FALSE"
        )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _a213_THR_FIELDS:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_PARAMETERS_SECTION"
        )

    min_vh = _a213_preset_exact_float(
        params["min_vent_height_mm"], allow_zero=True, max_value=_MAX_GEOM_MM
    )
    min_vw = _a213_preset_exact_float(
        params["min_vent_width_mm"], allow_zero=True, max_value=_MAX_GEOM_MM
    )
    min_va = _a213_preset_exact_float(
        params["min_vent_open_area_mm2"],
        allow_zero=True,
        max_value=_MAX_GEOM_MM * _MAX_GEOM_MM,
    )
    max_vo = _a213_preset_exact_float(
        params["max_vent_axial_offset_from_crest_mm"],
        allow_zero=True,
        max_value=_MAX_GEOM_MM,
    )
    min_sw = _a213_preset_exact_float(
        params["min_sleeve_wall_around_vent_mm"],
        allow_zero=True,
        max_value=_MAX_GEOM_MM,
    )
    min_vc = _a213_preset_exact_float(
        params["min_worst_case_vital_clearance_mm"],
        allow_zero=True,
        max_value=_MAX_GEOM_MM,
    )
    max_ov = _a213_preset_exact_float(
        params["max_cumulative_axial_overshoot_mm"],
        allow_zero=True,
        max_value=_MAX_GEOM_MM,
    )
    max_ap = _a213_preset_exact_float(
        params["max_angular_play_deg"], allow_zero=True, max_value=90.0
    )
    if max_ap >= 90.0:
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: PARAMETER_OUT_OF_RANGE"
        )
    max_lp = _a213_preset_exact_float(
        params["max_apical_lateral_play_mm"], allow_zero=True, max_value=_MAX_GEOM_MM
    )

    try:
        thresholds = _a213_THR_CLS(
            min_vent_height_mm=min_vh,
            min_vent_width_mm=min_vw,
            min_vent_open_area_mm2=min_va,
            max_vent_axial_offset_from_crest_mm=max_vo,
            min_sleeve_wall_around_vent_mm=min_sw,
            min_worst_case_vital_clearance_mm=min_vc,
            max_cumulative_axial_overshoot_mm=max_ov,
            max_angular_play_deg=max_ap,
            max_apical_lateral_play_mm=max_lp,
        )
    except (_a213_QC_ERROR_CLS, ValueError, TypeError):
        raise IrrigationDrillStackupStepError(
            "irrigation_drill_stackup_qc_preset: INVALID_THRESHOLDS"
        ) from None

    return IrrigationDrillStackupQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        default_has_irrigation_vent=False,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a213_plain_str_dict(value: object) -> bool:
    return type(value) is dict and all(type(k) is str for k in value)


def _a213_coerce_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int or float or concrete NumPy numeric scalar (reject bool and subclasses)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy")
        and vtype.__name__ in _a213_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _a213_ISFINITE(fv):
        raise IrrigationDrillStackupStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _a213_clean_zero(fv)


def _a213_coerce_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce tuple, list, or 1D non-bool ndarray of length 3 into a plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
        and callable(getattr(value, "tolist", None))
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a213_coerce_float(raw_seq[0], code_prefix),
        _a213_coerce_float(raw_seq[1], code_prefix),
        _a213_coerce_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise IrrigationDrillStackupStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a213_parse_seat_dict(raw: object, code_prefix: str) -> Optional[Tuple[float, float, str, float]]:
    if raw is None:
        return None
    if not _a213_plain_str_dict(raw) or set(raw.keys()) != _a213_SEAT_KEYS:
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_SEAT_SCHEMA")
    seat_d = _a213_coerce_float(raw["seat_diameter_mm"], code_prefix)
    chan_d = _a213_coerce_float(raw["channel_diameter_mm"], code_prefix)
    opening = raw["opening_side"]
    shoulder = _a213_coerce_float(raw["shoulder_from_bottom_mm"], code_prefix)
    if (
        seat_d <= 0.0
        or chan_d <= 0.0
        or seat_d <= chan_d
        or seat_d > _MAX_GEOM_MM
        or type(opening) is not str
        or opening not in _a213_SEAT_OPENING_SIDES
        or shoulder < 0.0
        or shoulder > _MAX_GEOM_MM
    ):
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_SEAT_VALUES")
    return (seat_d, chan_d, opening, shoulder)


def _a213_parse_guide_seat_obj(raw: object, code_prefix: str) -> Optional[Tuple[float, float, str, float]]:
    if raw is None:
        return None
    if _a213_plain_str_dict(raw):
        return _a213_parse_seat_dict(raw, code_prefix)
    try:
        raw_dict = object.__getattribute__(raw, "__dict__")
    except AttributeError:
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_SEAT_SCHEMA") from None
    if not _a213_plain_str_dict(raw_dict) or set(raw_dict.keys()) != _a213_SEAT_KEYS:
        raise IrrigationDrillStackupStepError(f"{code_prefix}: INVALID_SEAT_SCHEMA")
    return _a213_parse_seat_dict(raw_dict, code_prefix)


def _a213_seats_equal(
    a: Optional[Tuple[float, float, str, float]],
    b: Optional[Tuple[float, float, str, float]],
) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return (
        a[2] == b[2]
        and abs(a[0] - b[0]) <= 1.0e-12 * max(1.0, abs(a[0]))
        and abs(a[1] - b[1]) <= 1.0e-12 * max(1.0, abs(a[1]))
        and abs(a[3] - b[3]) <= 1.0e-12 * max(1.0, abs(a[3]))
    )


def _a213_dedup_reasons(reasons: _a213_Sequence[str]) -> Tuple[str, ...]:
    seen: set = set()
    out: List[str] = []
    for item in reasons:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _a213_early_unknown_bundle(
    *,
    reason: str,
    preset: IrrigationDrillStackupQCPreset,
    clean_case_tag: str,
    n_sleeves: int,
    site_ids_tuple: Tuple[str, ...],
    kit_stackup_verified: bool,
    bone_crest_assumed: bool,
    drill_stop_detected: bool,
) -> Dict[str, Any]:
    return {
        "qc_results": (),
        "diagnostics": None,
        "upstream_status": "UNKNOWN",
        "status": "UNKNOWN",
        "passed": False,
        "failure_reasons": (reason,),
        "adapter_reasons": (reason,),
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "case_tag": clean_case_tag,
        "n_sites": n_sleeves,
        "site_ids": site_ids_tuple,
        "caller_attested_kit_stackup": kit_stackup_verified,
        "bone_crest_assumed_at_platform": bone_crest_assumed,
        "has_any_irrigation_vent": False,
        "all_sites_have_irrigation_vent": False,
        "drill_stop_detected": drill_stop_detected,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def evaluate_guide_result_irrigation_stackup_qc(
    result: Any,
    site_stackups: Any,
    *,
    irrigation_vents: Optional[Any] = None,
    bone_crest_entries_lps: Optional[Any] = None,
    kit_stackup_verified: bool = False,
    site_ids: Optional[_a213_Sequence[str]] = None,
    preset_path: Optional[_a213_Union[_a213_Path, str, _a213_os.PathLike]] = None,
    case_tag: str = "guide_step7_stackup",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python read-only chairside adapter from ``GuidePipelineResult`` to V2-152 QC.

    - Reads nested ``md["sleeves"][i]["sleeve"][...]`` without mutating ``result.metadata``
      or copying metadata subtrees into the output bundle.
    - Returns a non-raising ``UNKNOWN`` bundle with ``DRILL_STOP_HOUSING_NOT_MODELED`` when
      drill-stop mode is detected (``"drill_stop" in md`` or stepped seat in
      ``gp["seats"][i]`` with ``sleeve_sources[i]["seat"] is None``).
    - Requires exact ``DrillStackupToleranceSpec`` or exact ``dict`` entries in
      ``site_stackups`` (rejecting arbitrary duck-typed objects).
    - Requires explicit ``guided_sleeve_height_mm`` and ``sleeve_inner_radius_mm`` when a
      catalog metal sleeve is present (``sleeve_sources[i]["sleeve_ref"] is not None``).
    - Downgrades upstream ``PASS`` to ``UNKNOWN`` whenever ``kit_stackup_verified`` is
      ``False`` (``DRILL_KIT_STACKUP_UNVERIFIED``) or ``bone_crest_entries_lps`` falls back
      to implant platform (``BONE_CREST_ASSUMED_AT_PLATFORM``), while preserving upstream
      ``FAIL`` (such as honest ``IRRIGATION_VENT_MISSING`` when no cooling vents are given).
    """
    try:
        clean_case_tag = _a213_VALIDATE_CLEAN_ID(case_tag, field_name="case_tag", max_len=128)
        _a213_REJECT_GLUED_F06(clean_case_tag)
    except (_a213_PHI_F06_GUARD_ERROR, _a213_QC_ERROR_CLS):
        raise IrrigationDrillStackupStepError("case_tag: INVALID_CASE_TAG") from None

    if type(kit_stackup_verified) is not bool:
        raise IrrigationDrillStackupStepError("kit_stackup_verified: INVALID_FLAG_TYPE")

    _a213_VERIFY_RG(review_graph)

    preset = load_irrigation_drill_stackup_qc_preset(preset_path)

    if result is None:
        raise IrrigationDrillStackupStepError("result: INVALID_GUIDE_RESULT")
    guide_obj = getattr(result, "guide", None)
    md = getattr(result, "metadata", None)
    if guide_obj is None or not _a213_plain_str_dict(md):
        raise IrrigationDrillStackupStepError("result: INVALID_GUIDE_RESULT")

    guide_seats_raw = getattr(guide_obj, "seats", None)
    if type(guide_seats_raw) not in (tuple, list):
        raise IrrigationDrillStackupStepError("result.guide: INVALID_SEATS")

    gp = md.get("guide_parameters")
    if not _a213_plain_str_dict(gp):
        raise IrrigationDrillStackupStepError("metadata: INVALID_GUIDE_PARAMETERS")

    n_sleeves = gp.get("n_sleeves")
    if type(n_sleeves) is not int or n_sleeves < 1 or n_sleeves > _MAX_SITES:
        raise IrrigationDrillStackupStepError("guide_parameters: INVALID_N_SLEEVES")

    bore_gap_mm = _a213_coerce_float(gp.get("bore_gap_mm"), "guide_parameters.bore_gap_mm")
    if bore_gap_mm < 0.0 or bore_gap_mm > _MAX_GEOM_MM:
        raise IrrigationDrillStackupStepError("guide_parameters.bore_gap_mm: OUT_OF_RANGE")

    gp_seats_raw = gp.get("seats")
    if type(gp_seats_raw) not in (list, tuple) or len(gp_seats_raw) != n_sleeves:
        raise IrrigationDrillStackupStepError("guide_parameters: INVALID_SEATS")
    if len(guide_seats_raw) != n_sleeves:
        raise IrrigationDrillStackupStepError("result.guide: SEAT_COUNT_MISMATCH")

    sleeves_md = md.get("sleeves")
    if type(sleeves_md) is not list or len(sleeves_md) != n_sleeves:
        raise IrrigationDrillStackupStepError("metadata.sleeves: INVALID_SLEEVES_LIST")
    for slv_entry in sleeves_md:
        if not _a213_plain_str_dict(slv_entry) or set(slv_entry.keys()) != _a213_SLEEVE_PLACEMENT_KEYS:
            raise IrrigationDrillStackupStepError("metadata.sleeves: INVALID_SLEEVE_PLACEMENT")
        slv_spec = slv_entry["sleeve"]
        if not _a213_plain_str_dict(slv_spec) or set(slv_spec.keys()) != _a213_SLEEVE_SPEC_KEYS:
            raise IrrigationDrillStackupStepError("metadata.sleeves: INVALID_SLEEVE_SPEC")

    sleeve_sources = md.get("sleeve_sources")
    if sleeve_sources is not None:
        if type(sleeve_sources) is not list or len(sleeve_sources) != n_sleeves:
            raise IrrigationDrillStackupStepError("metadata.sleeve_sources: INVALID_SLEEVE_SOURCES")
        for ss_entry in sleeve_sources:
            if not _a213_plain_str_dict(ss_entry):
                raise IrrigationDrillStackupStepError("metadata.sleeve_sources: INVALID_ENTRY")

    # Resolve & validate site_ids (default SLV-01..SLV-NN).
    resolved_site_ids: List[str] = []
    if site_ids is None:
        resolved_site_ids = [f"SLV-{idx + 1:02d}" for idx in range(n_sleeves)]
    else:
        if type(site_ids) not in (list, tuple) or len(site_ids) != n_sleeves:
            raise IrrigationDrillStackupStepError("site_ids: INVALID_SITE_IDS")
        seen_skeys: set = set()
        for raw_sid in site_ids:
            if type(raw_sid) is not str:
                raise IrrigationDrillStackupStepError("site_ids: INVALID_SITE_ID")
            try:
                clean_sid = _a213_VALIDATE_CLEAN_ID(raw_sid, field_name="site_id", max_len=128)
                _a213_REJECT_GLUED_F06(clean_sid)
            except (_a213_PHI_F06_GUARD_ERROR, _a213_QC_ERROR_CLS):
                raise IrrigationDrillStackupStepError("site_ids: INVALID_SITE_ID") from None
            skey = _a213_SITE_KEY(clean_sid)
            if skey in seen_skeys:
                raise IrrigationDrillStackupStepError("site_ids: DUPLICATE_SITE_ID")
            seen_skeys.add(skey)
            resolved_site_ids.append(clean_sid)
    site_ids_tuple = tuple(resolved_site_ids)

    # Parse and cross-check guide.seats vs gp["seats"].
    parsed_seats: List[Optional[Tuple[float, float, str, float]]] = []
    for idx in range(n_sleeves):
        g_seat = _a213_parse_guide_seat_obj(guide_seats_raw[idx], "result.guide.seats")
        p_seat = _a213_parse_seat_dict(gp_seats_raw[idx], "guide_parameters.seats")
        if not _a213_seats_equal(g_seat, p_seat):
            raise IrrigationDrillStackupStepError("guide_seats: SEAT_METADATA_MISMATCH")
        parsed_seats.append(p_seat)

    # Opus X-3: Drill-stop fail-closed non-raising UNKNOWN before computing p_cor / walls / guided_h.
    guide_prov = getattr(guide_obj, "provenance", None)
    has_prov_drill_stop = _a213_plain_str_dict(guide_prov) and ("drill_stop" in guide_prov)
    has_seat_drill_stop = (
        sleeve_sources is not None
        and any(
            parsed_seats[idx] is not None and sleeve_sources[idx].get("seat") is None
            for idx in range(n_sleeves)
        )
    )
    if ("drill_stop" in md) or has_prov_drill_stop or has_seat_drill_stop:
        return _a213_early_unknown_bundle(
            reason=_a213_REASON_DRILL_STOP,
            preset=preset,
            clean_case_tag=clean_case_tag,
            n_sleeves=n_sleeves,
            site_ids_tuple=site_ids_tuple,
            kit_stackup_verified=kit_stackup_verified,
            bone_crest_assumed=(bone_crest_entries_lps is None),
            drill_stop_detected=True,
        )

    # Cross-check sleeve_sources[i]["seat"] vs gp["seats"][i] when present.
    if sleeve_sources is not None:
        for idx in range(n_sleeves):
            ss_seat_raw = sleeve_sources[idx].get("seat")
            if ss_seat_raw is not None:
                ss_seat = _a213_parse_seat_dict(ss_seat_raw, "sleeve_sources.seat")
                if not _a213_seats_equal(ss_seat, parsed_seats[idx]):
                    raise IrrigationDrillStackupStepError("sleeve_sources: SEAT_METADATA_MISMATCH")

    # Opus 213-1: Mandatory explicit site_stackups container (no fabricated kit tolerances).
    if site_stackups is None or type(site_stackups) not in (list, tuple) or len(site_stackups) == 0:
        raise IrrigationDrillStackupStepError("site_stackups: EXPLICIT_KIT_STACKUP_REQUIRED")
    if len(site_stackups) != n_sleeves:
        raise IrrigationDrillStackupStepError("site_stackups: SITE_COUNT_MISMATCH")

    # Validate exact entry types and keys for site_stackups upfront (drop duck-typed objects).
    for idx in range(n_sleeves):
        st_entry = site_stackups[idx]
        if type(st_entry) is _a213_STACKUP_CLS:
            continue
        if type(st_entry) is dict:
            if not all(type(k) is str for k in st_entry):
                raise IrrigationDrillStackupStepError("site_stackups: INVALID_STACKUP_KEYS")
            entry_keys = set(st_entry.keys())
            if not _a213_MANDATORY_STACKUP_KEYS.issubset(entry_keys):
                raise IrrigationDrillStackupStepError("site_stackups: EXPLICIT_KIT_STACKUP_REQUIRED")
            if not entry_keys.issubset(_a213_ALLOWED_STACKUP_KEYS):
                raise IrrigationDrillStackupStepError("site_stackups: INVALID_STACKUP_KEYS")
            continue
        raise IrrigationDrillStackupStepError("site_stackups: INVALID_STACKUP_ENTRY_TYPE")

    if irrigation_vents is not None:
        if type(irrigation_vents) not in (list, tuple) or len(irrigation_vents) != n_sleeves:
            raise IrrigationDrillStackupStepError("irrigation_vents: INVALID_VENTS_SEQUENCE")

    if bone_crest_entries_lps is not None:
        if type(bone_crest_entries_lps) not in (list, tuple) or len(bone_crest_entries_lps) != n_sleeves:
            raise IrrigationDrillStackupStepError("bone_crest_entries_lps: INVALID_CREST_SEQUENCE")

    # Parse all sites and construct upstream specs.
    qc_list: List[IrrigationDrillStackupQC] = []
    bone_crest_assumed = False
    has_any_vent = False
    all_have_vent = True

    for idx in range(n_sleeves):
        slv_entry = sleeves_md[idx]
        slv = slv_entry["sleeve"]

        inner_d = _a213_coerce_float(slv["inner_diameter_mm"], "sleeve.inner_diameter_mm")
        outer_d = _a213_coerce_float(slv["outer_diameter_mm"], "sleeve.outer_diameter_mm")
        height_mm = _a213_coerce_float(slv["height_mm"], "sleeve.height_mm")
        offset_mm = _a213_coerce_float(slv["offset_mm"], "sleeve.offset_mm")
        if (
            inner_d <= 0.0
            or outer_d <= inner_d
            or outer_d > _MAX_GEOM_MM
            or height_mm < _MIN_SLEEVE_LEN_MM
            or height_mm > _MAX_GEOM_MM
            or offset_mm < 0.0
            or offset_mm > _MAX_GEOM_MM
        ):
            raise IrrigationDrillStackupStepError("metadata.sleeves: INVALID_SLEEVE_DIMENSIONS")

        lip_md = slv["lip"]
        if lip_md is None:
            lip_h = 0.0
        else:
            if not _a213_plain_str_dict(lip_md) or set(lip_md.keys()) != _a213_LIP_KEYS:
                raise IrrigationDrillStackupStepError("metadata.sleeves: INVALID_LIP_SPEC")
            lip_d = _a213_coerce_float(lip_md["diameter_mm"], "sleeve.lip.diameter_mm")
            lip_h = _a213_coerce_float(lip_md["height_mm"], "sleeve.lip.height_mm")
            if lip_d <= outer_d or lip_d > _MAX_GEOM_MM or lip_h <= 0.0 or lip_h > _MAX_GEOM_MM:
                raise IrrigationDrillStackupStepError("metadata.sleeves: INVALID_LIP_DIMENSIONS")

        axis_raw = _a213_coerce_vec3(slv_entry["axis_lps"], "sleeve.axis_lps", max_abs=None)
        try:
            axis_norm = _a213_NORM3(axis_raw)
        except _a213_QC_ERROR_CLS:
            raise IrrigationDrillStackupStepError("sleeve.axis_lps: INVALID_AXIS") from None
        if abs(axis_norm - 1.0) > 1.0e-5:
            raise IrrigationDrillStackupStepError("sleeve.axis_lps: NON_UNIT_AXIS")
        try:
            u_axis = _a213_UNIT3(axis_raw, "sleeve.axis_lps")
        except _a213_QC_ERROR_CLS:
            raise IrrigationDrillStackupStepError("sleeve.axis_lps: INVALID_AXIS") from None

        platform_lps = _a213_coerce_vec3(slv_entry["platform_lps"], "sleeve.platform_lps")
        bottom_lps = _a213_coerce_vec3(slv_entry["bottom_center_lps"], "sleeve.bottom_center_lps")
        top_lps = _a213_coerce_vec3(slv_entry["top_center_lps"], "sleeve.top_center_lps")
        ref_lps = _a213_coerce_vec3(slv_entry["reference_point_lps"], "sleeve.reference_point_lps")

        max_abs_coord = max(
            abs(c)
            for pt in (platform_lps, bottom_lps, top_lps, ref_lps)
            for c in pt
        )
        coord_tol = 1.0e-6 * (1.0 + max_abs_coord)

        # Opus 213-4: Verify |ref - top| == lip.height_mm and derive p_cor from ref vs top consistency.
        try:
            ref_to_top = _a213_SUB3(top_lps, ref_lps)
            ref_top_dist = _a213_NORM3(ref_to_top)
        except _a213_QC_ERROR_CLS:
            raise IrrigationDrillStackupStepError("metadata.sleeves: GEOMETRY_OVERFLOW") from None
        if abs(ref_top_dist - lip_h) > coord_tol:
            raise IrrigationDrillStackupStepError("metadata.sleeves: REFERENCE_TOP_LIP_MISMATCH")
        if lip_h > 0.0:
            try:
                ref_top_axial = _a213_DOT3(ref_to_top, u_axis)
                ref_top_rad = _a213_RADIAL_DIST(ref_to_top, u_axis)
            except _a213_QC_ERROR_CLS:
                raise IrrigationDrillStackupStepError("metadata.sleeves: GEOMETRY_OVERFLOW") from None
            if abs(ref_top_axial - lip_h) > coord_tol or ref_top_rad > coord_tol:
                raise IrrigationDrillStackupStepError("metadata.sleeves: REFERENCE_TOP_LIP_MISMATCH")

        p_api = bottom_lps
        p_cor = ref_lps
        try:
            sleeve_vec = _a213_SUB3(p_api, p_cor)
            sleeve_len = _a213_NORM3(sleeve_vec)
            u_drill = _a213_UNIT3(sleeve_vec, "sleeve_axis")
            bot_to_top = _a213_SUB3(bottom_lps, top_lps)
            bot_top_axial = _a213_DOT3(bot_to_top, u_drill)
            bot_top_rad = _a213_RADIAL_DIST(bot_to_top, u_drill)
            axis_dot = _a213_DOT3(u_drill, u_axis)
            plat_delta = _a213_SUB3(platform_lps, p_api)
            plat_rad = _a213_RADIAL_DIST(plat_delta, u_drill)
            plat_axial = _a213_DOT3(plat_delta, u_drill)
        except _a213_QC_ERROR_CLS:
            raise IrrigationDrillStackupStepError("metadata.sleeves: DEGENERATE_SLEEVE_GEOMETRY") from None

        if (
            sleeve_len < _MIN_SLEEVE_LEN_MM
            or abs(sleeve_len - (height_mm + lip_h)) > coord_tol
            or abs(bot_top_axial - height_mm) > coord_tol
            or bot_top_rad > coord_tol
            or axis_dot < 1.0 - 1.0e-6
        ):
            raise IrrigationDrillStackupStepError("metadata.sleeves: INCONSISTENT_SLEEVE_ENDPOINTS")

        if (
            plat_rad > max(1.0e-5, coord_tol)
            or plat_axial < -max(1.0e-6, coord_tol)
            or abs(plat_axial - offset_mm) > max(1.0e-4, coord_tol)
        ):
            raise IrrigationDrillStackupStepError("metadata.sleeves: PLATFORM_OFFSET_MISMATCH")

        # Opus 213-3: Resolve bone_crest_entry_lps (explicit on-axis vs platform fallback).
        raw_crest = None if bone_crest_entries_lps is None else bone_crest_entries_lps[idx]
        if raw_crest is None:
            bone_crest_assumed = True
            axial_crest = max(0.0, plat_axial)
        else:
            crest_pt = _a213_coerce_vec3(raw_crest, "bone_crest_entries_lps")
            crest_max_abs = max(max_abs_coord, abs(crest_pt[0]), abs(crest_pt[1]), abs(crest_pt[2]))
            crest_tol = max(1.0e-5, 1.0e-6 * (1.0 + crest_max_abs))
            try:
                crest_delta = _a213_SUB3(crest_pt, p_api)
                crest_rad = _a213_RADIAL_DIST(crest_delta, u_drill)
                crest_axial = _a213_DOT3(crest_delta, u_drill)
            except _a213_QC_ERROR_CLS:
                raise IrrigationDrillStackupStepError("bone_crest_entries_lps: GEOMETRY_OVERFLOW") from None
            if crest_rad > crest_tol:
                raise IrrigationDrillStackupStepError("bone_crest_entries_lps: OFF_AXIS_BONE_CREST")
            if crest_axial < -max(1.0e-6, 1.0e-6 * (1.0 + crest_max_abs)):
                raise IrrigationDrillStackupStepError(
                    "bone_crest_entries_lps: BONE_CREST_CORONAL_TO_SLEEVE_EXIT"
                )
            axial_crest = max(0.0, crest_axial)

        p_crest = (
            _a213_clean_zero(p_api[0] + axial_crest * u_drill[0]),
            _a213_clean_zero(p_api[1] + axial_crest * u_drill[1]),
            _a213_clean_zero(p_api[2] + axial_crest * u_drill[2]),
        )
        if not all(_a213_ISFINITE(c) and abs(c) <= _MAX_COORD_MM for c in p_crest):
            raise IrrigationDrillStackupStepError("bone_crest_entries_lps: COORD_MAGNITUDE_EXCEEDED")

        # Opus 213-2: Metal sleeve vs sleeveless stepped seat vs plain bore.
        ss_i = None if sleeve_sources is None else sleeve_sources[idx]
        has_metal_sleeve = bool(ss_i is not None and ss_i.get("sleeve_ref") is not None)
        seat_i = parsed_seats[idx]
        r_out = _a213_clean_zero(0.5 * outer_d)

        if seat_i is not None:
            seat_d, chan_d, opening, shoulder = seat_i
            default_wall_rem = _a213_clean_zero(0.5 * (outer_d - seat_d))
        else:
            seat_d, chan_d, opening, shoulder = 0.0, 0.0, "", 0.0
            default_wall_rem = _a213_clean_zero(0.5 * (outer_d - (inner_d + bore_gap_mm)))

        if default_wall_rem <= 0.0:
            raise IrrigationDrillStackupStepError("metadata.sleeves: NON_POSITIVE_COLLAR_WALL")

        st_entry = site_stackups[idx]
        if has_metal_sleeve:
            if (
                type(st_entry) is not dict
                or st_entry.get("guided_sleeve_height_mm") is None
                or st_entry.get("sleeve_inner_radius_mm") is None
            ):
                raise IrrigationDrillStackupStepError(
                    "site_stackups: METAL_SLEEVE_DIMENSIONS_REQUIRED"
                )
            r_in = _a213_coerce_float(
                st_entry["sleeve_inner_radius_mm"], "site_stackups.sleeve_inner_radius_mm"
            )
            if r_in <= 0.0 or r_in >= r_out:
                raise IrrigationDrillStackupStepError(
                    "site_stackups.sleeve_inner_radius_mm: OUT_OF_RANGE"
                )
            guided_h = _a213_coerce_float(
                st_entry["guided_sleeve_height_mm"], "site_stackups.guided_sleeve_height_mm"
            )
        else:
            if seat_i is not None:
                r_in = _a213_clean_zero(0.5 * chan_d)
                if r_in <= 0.0 or r_in >= r_out:
                    raise IrrigationDrillStackupStepError("metadata.sleeves: INVALID_CHANNEL_RADIUS")
                default_guided_h = (
                    shoulder if opening == "coronal" else _a213_clean_zero(sleeve_len - shoulder)
                )
                if default_guided_h <= 0.0:
                    return _a213_early_unknown_bundle(
                        reason=_a213_REASON_GUIDED_H_NON_POS,
                        preset=preset,
                        clean_case_tag=clean_case_tag,
                        n_sleeves=n_sleeves,
                        site_ids_tuple=site_ids_tuple,
                        kit_stackup_verified=kit_stackup_verified,
                        bone_crest_assumed=(bone_crest_entries_lps is None),
                        drill_stop_detected=False,
                    )
            else:
                r_in = _a213_clean_zero(0.5 * inner_d)
                default_guided_h = min(height_mm, sleeve_len)

            if type(st_entry) is dict:
                if "sleeve_inner_radius_mm" in st_entry and st_entry["sleeve_inner_radius_mm"] is not None:
                    raise IrrigationDrillStackupStepError(
                        "site_stackups: UNEXPECTED_METAL_SLEEVE_RADIUS"
                    )
                if st_entry.get("guided_sleeve_height_mm") is None:
                    guided_h = default_guided_h
                else:
                    guided_h = _a213_coerce_float(
                        st_entry["guided_sleeve_height_mm"], "site_stackups.guided_sleeve_height_mm"
                    )
            else:
                guided_h = 0.0  # unused; DrillStackupToleranceSpec supplies its own field

        if type(st_entry) is _a213_STACKUP_CLS:
            try:
                _a213_STACKUP_CLS.validate(st_entry)
            except (_a213_QC_ERROR_CLS, ValueError, TypeError):
                raise IrrigationDrillStackupStepError(
                    "site_stackups: INVALID_STACKUP_SPEC"
                ) from None
            stackup_spec = st_entry
        else:
            try:
                stackup_spec = _a213_STACKUP_CLS(
                    planned_osteotomy_depth_mm=_a213_coerce_float(
                        st_entry["planned_osteotomy_depth_mm"],
                        "site_stackups.planned_osteotomy_depth_mm",
                    ),
                    drill_stop_to_tip_mm=_a213_coerce_float(
                        st_entry["drill_stop_to_tip_mm"], "site_stackups.drill_stop_to_tip_mm"
                    ),
                    drill_key_height_mm=_a213_coerce_float(
                        st_entry["drill_key_height_mm"], "site_stackups.drill_key_height_mm"
                    ),
                    drill_tip_bevel_mm=_a213_coerce_float(
                        st_entry["drill_tip_bevel_mm"], "site_stackups.drill_tip_bevel_mm"
                    ),
                    guide_seating_axial_tol_mm=_a213_coerce_float(
                        st_entry["guide_seating_axial_tol_mm"],
                        "site_stackups.guide_seating_axial_tol_mm",
                    ),
                    sleeve_bonding_axial_tol_mm=_a213_coerce_float(
                        st_entry["sleeve_bonding_axial_tol_mm"],
                        "site_stackups.sleeve_bonding_axial_tol_mm",
                    ),
                    key_and_stop_machining_tol_mm=_a213_coerce_float(
                        st_entry["key_and_stop_machining_tol_mm"],
                        "site_stackups.key_and_stop_machining_tol_mm",
                    ),
                    sleeve_radial_play_mm=_a213_coerce_float(
                        st_entry["sleeve_radial_play_mm"], "site_stackups.sleeve_radial_play_mm"
                    ),
                    guided_sleeve_height_mm=guided_h,
                    planned_apical_vital_clearance_mm=_a213_coerce_float(
                        st_entry["planned_apical_vital_clearance_mm"],
                        "site_stackups.planned_apical_vital_clearance_mm",
                    ),
                )
            except (_a213_QC_ERROR_CLS, ValueError, TypeError):
                raise IrrigationDrillStackupStepError(
                    "site_stackups: INVALID_STACKUP_SPEC"
                ) from None

        # Opus 213-5: Irrigation vents (never infer from BSR inspection windows md["windows"]).
        raw_vent = None if irrigation_vents is None else irrigation_vents[idx]
        if raw_vent is None:
            v_has = False
            v_center: Optional[Tuple[float, float, float]] = None
            v_width = 0.0
            v_height = 0.0
            v_span: Optional[float] = None
            v_wall = default_wall_rem
        else:
            if not _a213_plain_str_dict(raw_vent):
                raise IrrigationDrillStackupStepError("irrigation_vents: INVALID_VENT_ENTRY")
            v_keys = set(raw_vent.keys())
            if not v_keys.issubset(_a213_VENT_INPUT_KEYS):
                raise IrrigationDrillStackupStepError("irrigation_vents: INVALID_VENT_KEYS")
            if "has_irrigation_vent" in raw_vent:
                v_flag = raw_vent["has_irrigation_vent"]
                if type(v_flag) is not bool:
                    raise IrrigationDrillStackupStepError("irrigation_vents: INVALID_FLAG_TYPE")
                v_has = v_flag
            else:
                if not _a213_VENT_REQUIRED_ACTIVE_KEYS.issubset(v_keys):
                    raise IrrigationDrillStackupStepError("irrigation_vents: MISSING_VENT_FIELDS")
                v_has = True

            if "sleeve_wall_remaining_mm" in raw_vent and raw_vent["sleeve_wall_remaining_mm"] is not None:
                v_wall = _a213_coerce_float(
                    raw_vent["sleeve_wall_remaining_mm"], "irrigation_vents.sleeve_wall_remaining_mm"
                )
            else:
                v_wall = default_wall_rem

            if not v_has:
                if raw_vent.get("vent_center_lps") is not None:
                    raise IrrigationDrillStackupStepError(
                        "irrigation_vents: UNEXPECTED_VENT_CENTER_WHEN_ABSENT"
                    )
                v_center = None
                v_width = (
                    0.0
                    if raw_vent.get("vent_width_mm") is None
                    else _a213_coerce_float(raw_vent["vent_width_mm"], "irrigation_vents.vent_width_mm")
                )
                v_height = (
                    0.0
                    if raw_vent.get("vent_height_mm") is None
                    else _a213_coerce_float(raw_vent["vent_height_mm"], "irrigation_vents.vent_height_mm")
                )
                if v_width != 0.0 or v_height != 0.0:
                    raise IrrigationDrillStackupStepError(
                        "irrigation_vents: NON_ZERO_VENT_SIZE_WHEN_ABSENT"
                    )
                v_span = None
                if raw_vent.get("vent_clear_radial_span_mm") is not None:
                    v_span = _a213_coerce_float(
                        raw_vent["vent_clear_radial_span_mm"],
                        "irrigation_vents.vent_clear_radial_span_mm",
                    )
            else:
                if not _a213_VENT_REQUIRED_ACTIVE_KEYS.issubset(v_keys):
                    raise IrrigationDrillStackupStepError("irrigation_vents: MISSING_VENT_FIELDS")
                v_center = _a213_coerce_vec3(
                    raw_vent["vent_center_lps"], "irrigation_vents.vent_center_lps"
                )
                v_width = _a213_coerce_float(
                    raw_vent["vent_width_mm"], "irrigation_vents.vent_width_mm"
                )
                v_height = _a213_coerce_float(
                    raw_vent["vent_height_mm"], "irrigation_vents.vent_height_mm"
                )
                v_span = _a213_coerce_float(
                    raw_vent["vent_clear_radial_span_mm"],
                    "irrigation_vents.vent_clear_radial_span_mm",
                )

        if v_has:
            has_any_vent = True
        else:
            all_have_vent = False

        try:
            vent_spec = _a213_VENT_CLS(
                site_id=resolved_site_ids[idx],
                sleeve_coronal_lps=p_cor,
                sleeve_apical_lps=p_api,
                bone_crest_entry_lps=p_crest,
                sleeve_inner_radius_mm=r_in,
                sleeve_outer_radius_mm=r_out,
                has_irrigation_vent=v_has,
                vent_center_lps=v_center,
                vent_width_mm=v_width,
                vent_height_mm=v_height,
                sleeve_wall_remaining_mm=v_wall,
                vent_clear_radial_span_mm=v_span,
            )
            qc_item = _a213_EVAL_QC(
                vent_spec,
                stackup_spec,
                thresholds=preset.thresholds,
                case_id=clean_case_tag,
            )
        except (_a213_QC_ERROR_CLS, ValueError, TypeError):
            raise IrrigationDrillStackupStepError(
                "irrigation_drill_stackup_qc: EVALUATION_FAILED"
            ) from None
        qc_list.append(qc_item)

    diag = _a213_DIAG_FN(qc_list, case_tag=clean_case_tag, review_graph=review_graph)
    _a213_JSON_DUMPS(diag, allow_nan=False, ensure_ascii=False)

    # Opus X-5: Shared downgrade rule; never mutate upstream diag dict.
    upstream_status = diag["status"]
    upstream_reasons = tuple(diag["all_failure_reasons"])
    adapter_reasons_list: List[str] = []
    if not kit_stackup_verified:
        adapter_reasons_list.append(_a213_REASON_KIT_UNVERIFIED)
    if bone_crest_assumed:
        adapter_reasons_list.append(_a213_REASON_CREST_ASSUMED)
    adapter_reasons = tuple(adapter_reasons_list)
    combined_reasons = _a213_dedup_reasons(upstream_reasons + adapter_reasons)

    if upstream_status == "FAIL":
        effective_status = "FAIL"
        effective_passed = False
        effective_failure_reasons = combined_reasons
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
        effective_passed = False
        effective_failure_reasons = combined_reasons
    else:
        effective_status = "PASS"
        effective_passed = True
        effective_failure_reasons = ()

    return {
        "qc_results": tuple(qc_list),
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "passed": effective_passed,
        "failure_reasons": effective_failure_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "case_tag": clean_case_tag,
        "n_sites": n_sleeves,
        "site_ids": site_ids_tuple,
        "caller_attested_kit_stackup": kit_stackup_verified,
        "bone_crest_assumed_at_platform": bone_crest_assumed,
        "has_any_irrigation_vent": has_any_vent,
        "all_sites_have_irrigation_vent": all_have_vent,
        "drill_stop_detected": False,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a213_validate_formatted_lines(lines: Tuple[str, ...]) -> Optional[str]:
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return None
        try:
            _a213_VALIDATE_CLEAN_TEXT_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a213_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
            _a213_REJECT_GLUED_F06(line)
        except (_a213_PHI_F06_GUARD_ERROR, _a213_QC_ERROR_CLS):
            return None
    return "\n".join(lines)


def format_irrigation_drill_stackup_qc_status(
    bundle: Optional[_a213_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for irrigation vent & drill stack-up QC.

    - Zero forward or back slashes and zero micro symbols.
    - Independently verifies Rule 5 / X-5 downgrade consistency and governance fields;
      fails closed to static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` on any inconsistency
      or tampered bundle.
    - Explicitly discloses missing cooling irrigation vents (BSR inspection windows are not
      irrigation vents), unverified drill-kit tolerances, and platform-assumed bone crest.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a213_Mapping):
        return _a213_UNKNOWN_QC_STATUS

    diag = bundle.get("diagnostics")
    upstream_status = bundle.get("upstream_status")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    preset_source = bundle.get("preset_source")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_confirm = bundle.get("requires_doctor_confirmation")
    n_sites = bundle.get("n_sites")
    caller_attested_kit = bundle.get("caller_attested_kit_stackup")
    bone_crest_assumed = bundle.get("bone_crest_assumed_at_platform")
    has_any_vent = bundle.get("has_any_irrigation_vent")
    all_have_vent = bundle.get("all_sites_have_irrigation_vent")
    drill_stop_detected = bundle.get("drill_stop_detected")
    disclaimer_vi = bundle.get("disclaimer_vi")

    if (
        type(preset_source) is not str
        or preset_source not in _a213_ALLOWED_PRESET_SOURCES
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or req_confirm is not True
        or type(n_sites) is not int
        or n_sites < 1
        or n_sites > _MAX_SITES
        or type(upstream_status) is not str
        or type(bundle_status) is not str
        or type(bundle_passed) is not bool
        or type(caller_attested_kit) is not bool
        or type(bone_crest_assumed) is not bool
        or type(has_any_vent) is not bool
        or type(all_have_vent) is not bool
        or type(drill_stop_detected) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
    ):
        return _a213_UNKNOWN_QC_STATUS

    try:
        _a213_validate_preset_disclaimer(disclaimer_vi)
    except IrrigationDrillStackupStepError:
        return _a213_UNKNOWN_QC_STATUS

    if any(type(r) is not str for r in bundle_reasons) or any(
        type(r) is not str for r in bundle_adapter_reasons
    ):
        return _a213_UNKNOWN_QC_STATUS

    # Branch 1: Early non-raising UNKNOWN bundle (drill-stop or non-positive guided height).
    if diag is None:
        if upstream_status != "UNKNOWN" or bundle_status != "UNKNOWN" or bundle_passed is not False:
            return _a213_UNKNOWN_QC_STATUS
        if has_any_vent or all_have_vent:
            return _a213_UNKNOWN_QC_STATUS
        if drill_stop_detected:
            expected_early = (_a213_REASON_DRILL_STOP,)
            line3 = (
                "Cảnh báo: phát hiện cấu hình hốc cữ chặn mũi khoan (drill-stop) chưa được mô hình hóa "
                "trong dữ liệu ống dẫn; không ước lượng bề dày thành ống hay chiều cao dẫn hướng — "
                "cần bác sĩ kiểm tra trực tiếp và xác nhận."
            )
        else:
            expected_early = (_a213_REASON_GUIDED_H_NON_POS,)
            line3 = (
                "Cảnh báo: chiều cao dẫn hướng hiệu dụng của hốc bậc thang không dương; "
                "không thể tính độ rơ góc và độ lệch chóp mũi khoan — cần bác sĩ kiểm tra thiết kế hốc và xác nhận."
            )
        if tuple(bundle_adapter_reasons) != expected_early or tuple(bundle_reasons) != expected_early:
            return _a213_UNKNOWN_QC_STATUS
        reason_code = expected_early[0]
        line1 = (
            f"QC tưới nguội và dung sai mũi khoan có cữ chặn: UNKNOWN ({reason_code}) · "
            f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
        )
        line2 = f"Số vị trí: {n_sites} · Lý do: {reason_code}"
        formatted = _a213_validate_formatted_lines((line1, line2, line3))
        return _a213_UNKNOWN_QC_STATUS if formatted is None else formatted

    # Branch 2: Evaluated bundle with upstream diagnostics dict.
    if drill_stop_detected or type(diag) is not dict:
        return _a213_UNKNOWN_QC_STATUS

    diag_status = diag.get("status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("all_failure_reasons")
    diag_sites = diag.get("sites")
    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or diag_status != upstream_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("n_sites") != n_sites
        or not isinstance(diag_sites, list)
        or len(diag_sites) != n_sites
        or not isinstance(diag_reasons, (list, tuple))
        or any(type(r) is not str or r not in _a213_CANONICAL_REASON_SET for r in diag_reasons)
    ):
        return _a213_UNKNOWN_QC_STATUS

    if (diag_status == "PASS" and len(diag_reasons) != 0) or (
        diag_status == "FAIL" and len(diag_reasons) == 0
    ):
        return _a213_UNKNOWN_QC_STATUS

    # Independently verify vent flags against upstream per-site diagnostics.
    site_vent_flags: List[bool] = []
    for srow in diag_sites:
        if type(srow) is not dict or type(srow.get("has_irrigation_vent")) is not bool:
            return _a213_UNKNOWN_QC_STATUS
        site_vent_flags.append(srow["has_irrigation_vent"])
    if has_any_vent is not any(site_vent_flags) or all_have_vent is not all(site_vent_flags):
        return _a213_UNKNOWN_QC_STATUS

    # Independently recompute X-5 downgrade verdict.
    exp_adapter_list: List[str] = []
    if not caller_attested_kit:
        exp_adapter_list.append(_a213_REASON_KIT_UNVERIFIED)
    if bone_crest_assumed:
        exp_adapter_list.append(_a213_REASON_CREST_ASSUMED)
    exp_adapter = tuple(exp_adapter_list)
    exp_combined = _a213_dedup_reasons(tuple(diag_reasons) + exp_adapter)

    if diag_status == "FAIL":
        exp_status = "FAIL"
        exp_passed = False
        exp_reasons = exp_combined
    elif len(exp_adapter) > 0:
        exp_status = "UNKNOWN"
        exp_passed = False
        exp_reasons = exp_combined
    else:
        exp_status = "PASS"
        exp_passed = True
        exp_reasons = ()

    if (
        bundle_status != exp_status
        or bundle_passed is not exp_passed
        or tuple(bundle_adapter_reasons) != exp_adapter
        or tuple(bundle_reasons) != exp_reasons
    ):
        return _a213_UNKNOWN_QC_STATUS

    min_vital = diag.get("min_worst_case_vital_clearance_mm")
    max_ov_lin = diag.get("max_cumulative_axial_overshoot_linear_mm")
    max_ov_rss = diag.get("max_cumulative_axial_overshoot_rss_mm")
    max_ang = diag.get("max_angular_play_deg")
    max_lat = diag.get("max_apical_lateral_play_mm")
    for val, allow_neg in (
        (min_vital, True),
        (max_ov_lin, False),
        (max_ov_rss, False),
        (max_ang, False),
        (max_lat, False),
    ):
        if type(val) is not float or not _a213_ISFINITE(val) or (not allow_neg and val < 0.0):
            return _a213_UNKNOWN_QC_STATUS

    status_badge = (
        f"UNKNOWN ({', '.join(exp_adapter)})"
        if exp_status == "UNKNOWN"
        else exp_status
    )
    line1 = (
        f"QC tưới nguội và dung sai mũi khoan có cữ chặn: {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    reasons_suffix = f" · Lý do: {', '.join(exp_reasons)}" if exp_reasons else ""
    line2 = (
        f"Vị trí: {n_sites} · "
        f"Khe an toàn chóp nhỏ nhất: {min_vital:.2f} mm · "
        f"Vượt chiều sâu tuyến tính lớn nhất: {max_ov_lin:.2f} mm (RSS {max_ov_rss:.2f} mm) · "
        f"Độ rơ góc lớn nhất: {max_ang:.2f} độ · "
        f"Lệch ngang chóp lớn nhất: {max_lat:.2f} mm{reasons_suffix}"
    )

    if all_have_vent:
        vent_phrase = "đã khai báo cửa sổ tưới nguội cho mọi vị trí"
    elif has_any_vent:
        vent_phrase = (
            "còn vị trí chưa có cửa sổ tưới nguội "
            "(cửa sổ quan sát BSR không thay thế cửa sổ tưới nguội)"
        )
    else:
        vent_phrase = (
            "CHƯA có cửa sổ tưới nguội "
            "(cửa sổ quan sát kiểm tra của máng không phải cửa sổ tưới nguội)"
        )

    kit_phrase = (
        "người gọi tự xác nhận thông số bộ mũi khoan (vẫn cần bác sĩ đối chiếu thực tế)"
        if caller_attested_kit
        else "thông số dung sai bộ mũi khoan CHƯA được xác nhận đối chiếu thực tế"
    )
    crest_phrase = (
        "mức mào xương tạm lấy theo bệ implant (CHƯA nhập tọa độ đỉnh xương riêng)"
        if bone_crest_assumed
        else "tọa độ đỉnh xương được cung cấp tường minh theo trục ống dẫn"
    )
    line3 = f"Giả định: {vent_phrase}; {kit_phrase}; {crest_phrase} — cần bác sĩ xác nhận."

    formatted = _a213_validate_formatted_lines((line1, line2, line3))
    return _a213_UNKNOWN_QC_STATUS if formatted is None else formatted
