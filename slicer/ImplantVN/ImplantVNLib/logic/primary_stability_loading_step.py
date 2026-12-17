"""V2-155 (BSP-M5-12) — Pure-Python Chairside Wrapper for Immediate-Loading Primary
Stability, Cross-Arch Splinting Gate & Loading-Protocol Diagnostics.

Design & Security Guarantees:
- Pure Python (NO Slicer GUI / Qt / VTK dependency; Python 3.9+ AST clean).
- Strictly read-only: NEVER mutates ``review_graph``.
- Tamper-proof & monkeypatch-proof: binds canonical ``ivn.phi_f06_guard`` helpers and
  domain classes at module load time, inspects raw dataclass ``__dict__`` directly, and
  independently recomputes EVERY primary-stability aggregate, cross-arch span, failure
  reason, status, and protocol recommendation (catching forged ``PASS`` structs even if
  ``PrimaryStabilityLoadingQC.validate`` or ``ivn.phi_f06_guard`` is monkeypatched).
- Strictly F06-compliant: rejects any non-clinician / CBCT-derived measurement source
  with zero echo.
- Guarantees ``allow_nan=False`` JSON serialization, ``evidence_tier="ESTIMATED"``,
  ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``, ``phi_free=True``,
  and ``clinician_measured_only=True``.
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union
import unicodedata

from ivn.phi_f06_guard import (
    PhiF06GuardError as _PhiF06GuardError,
    validate_clean_identifier as _validate_clean_identifier,
    validate_clean_nested_payload as _validate_clean_nested_payload,
    validate_closed_failure_reasons as _validate_closed_failure_reasons,
    validate_strict_dataclass_dict as _validate_strict_dataclass_dict,
)
from ivn.primary_stability_loading_qc import (
    ALLOWED_LOADING_MODES as _ALLOWED_LOADING_MODES,
    ALLOWED_MEASUREMENT_SOURCES as _ALLOWED_MEASUREMENT_SOURCES,
    ALLOWED_PROTOCOL_CLASSES as _ALLOWED_PROTOCOL_CLASSES,
    ALLOWED_SIDES as _ALLOWED_SIDES,
    ALLOWED_STATUSES as _ALLOWED_STATUSES,
    ImmediateLoadingThresholds,
    PRIMARY_STABILITY_FAILURE_REASONS as _CANONICAL_REASONS,
    PRIMARY_STABILITY_FAILURE_REASON_SET as _ALLOWED_REASONS,
    PrimaryStabilityLoadingError,
    PrimaryStabilityLoadingQC,
    SitePrimaryStabilityMeasurement,
    _MIN_COINCIDENT_MM,
    _has_loading_id_marker,
    _has_support_area,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED,
    Artifact as _Artifact,
    ReviewGraph as _ORIG_REVIEW_GRAPH,
    _AuditLogList,
    _REQUIRED_CREATE_EVENT_KEYS,
    _REQUIRED_EVENT_KEYS,
    _REQUIRED_LOG_KEYS,
    _RESERVED_NOTE_RE,
    _parse_tz_timestamp,
)

__all__ = [
    "PrimaryStabilityLoadingStepError",
    "primary_stability_loading_diagnostics",
]


class PrimaryStabilityLoadingStepError(ValueError):
    """Fail-closed validation error in chairside immediate-loading diagnostics."""


_unicodedata_normalize = unicodedata.normalize

_BOUNDARY_REL_EPS: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-11
_MAX_SITES: int = 64
_MAX_CASES: int = 64
_MAX_ISQ_SCALE: float = 100.0

_ORIG_LOG = _ORIG_REVIEW_GRAPH.__dict__.get("log")
_GRAPH_FIELD_TYPES = {
    "a": dict,
    "_events": list,
    "_log_entries": _AuditLogList,
    "_artifact_specs": dict,
    "_chain_bindings": dict,
    "_retired_decision_seals": set,
    "_version_bump_ns": dict,
    "_graph_nonce": str,
}
_ARTIFACT_FIELDS = frozenset(f.name for f in _dc_fields(_Artifact))
_REVIEW_STATES = frozenset(_REVIEW_ALLOWED)


def _storage_layout(cls, fields):
    # Pin raw descriptors and their absence. Inherited methods must stay inherited.
    names = fields | {"__dict__", "__getattribute__", "__getattr__"}
    mro = type.__getattribute__(cls, "__mro__")
    entries = []
    for base in mro:
        # PythonSlicer 3.9 has a native list.__getattribute__.
        if base is object or base is list:
            continue
        namespace = type.__getattribute__(base, "__dict__")
        originals = tuple((name, name in namespace, namespace.get(name)) for name in names)
        entries.append((base, originals))
    return cls, mro, tuple(entries)


_REVIEW_LAYOUTS = (
    _storage_layout(_ORIG_REVIEW_GRAPH, set(_GRAPH_FIELD_TYPES) | {"log", "add", "__deepcopy__"}),
    _storage_layout(_Artifact, _ARTIFACT_FIELDS),
    _storage_layout(_AuditLogList, {
        "_owner", "__iter__", "__len__", "__delitem__", "__setitem__", "pop", "clear",
        "remove", "sort", "reverse", "append", "extend", "insert",
    }),
)


def _check_review_layouts() -> None:
    for cls, expected, entries in _REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_CLASS_LAYOUT")
        for base, originals in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (
                any(type(k) is not str for k in namespace)
                or (cls is _AuditLogList and "_owner" in namespace)
                or (cls is _ORIG_REVIEW_GRAPH and any(k in namespace for k in _GRAPH_FIELD_TYPES))
                or any(
                    (name in namespace) != present or namespace.get(name) is not original
                    for name, present, original in originals
                )
            ):
                raise PrimaryStabilityLoadingStepError("review_graph: INVALID_DESCRIPTOR")


def _plain_dict(value: object) -> bool:
    # Even a literal lookup or a keys-view comparison can invoke a hostile __eq__.
    return type(value) is dict and all(type(k) is str for k in value)


def _check_review_metadata(state: Dict[str, Any]) -> None:
    nonce = state["_graph_nonce"]
    bumps = state["_version_bump_ns"]
    if (
        len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce)
        or not _plain_dict(bumps)
        or any(type(ns) is not int or ns < 0 for ns in bumps.values())
        or any(type(seal) is not str for seal in state["_retired_decision_seals"])
    ):
        raise PrimaryStabilityLoadingStepError("review_graph: INVALID_METADATA")
    # Decision chain keys are tuples of (artifact ID, version) pairs.
    for chain, record in state["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _plain_dict(record):
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (
                type(pair) is not tuple or len(pair) != 2
                or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1
            ):
                raise PrimaryStabilityLoadingStepError("review_graph: INVALID_BINDING")


def _review_artifact_states(artifacts: dict, specs: dict) -> Dict[str, Tuple[int, str]]:
    if not _plain_dict(artifacts) or not _plain_dict(specs) or artifacts.keys() != specs.keys():
        raise PrimaryStabilityLoadingStepError("review_graph: INVALID_KEYS")
    current = {}
    for aid, artifact in artifacts.items():
        if type(artifact) is not _Artifact:
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_ARTIFACT")
        raw = object.__getattribute__(artifact, "__dict__")
        if not _plain_dict(raw) or raw.keys() != _ARTIFACT_FIELDS:
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_ARTIFACT")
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
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_ARTIFACT")
        current[aid] = (raw["version"], raw["state"])
    return current


def _check_review_records(events: list, log: list, specs: dict, current: dict) -> None:
    if list.__len__(log) != list.__len__(events):
        raise PrimaryStabilityLoadingStepError("review_graph: INVALID_LOG_LENGTH")
    previous = None
    seen = {}
    for event, entry in zip(list.__iter__(events), list.__iter__(log)):
        if not _plain_dict(event) or not _plain_dict(entry):
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_RECORD")
        op = event.get("op")
        if type(op) is not str or op not in ("create", "transition", "new_version", "cascade_superseded", "manual"):
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_RECORD")
        keys = _REQUIRED_CREATE_EVENT_KEYS if op == "create" else _REQUIRED_EVENT_KEYS
        if event.keys() != keys or entry.keys() != _REQUIRED_LOG_KEYS:
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_RECORD")
        # The public log escapes reserved clinician notes, unlike the structured event.
        for key in _REQUIRED_LOG_KEYS:
            value = event[key]
            if type(value) is not str and not (key == "from" and value is None):
                raise PrimaryStabilityLoadingStepError("review_graph: INVALID_RECORD")
            if key == "note" and op == "transition" and _RESERVED_NOTE_RE.fullmatch(value):
                value = f"clinician_note: {value}"
            if type(entry[key]) is not type(value) or entry[key] != value:
                raise PrimaryStabilityLoadingStepError("review_graph: LOG_EVENT_MISMATCH")
        stamp = _parse_tz_timestamp(event["t"])
        aid, version = event["artifact"], event["version"]
        if (
            stamp is None or (previous is not None and stamp < previous)
            or aid not in specs or type(version) is not int or version < 1
            or event["to"] not in _REVIEW_STATES or not event["by"].strip()
        ):
            raise PrimaryStabilityLoadingStepError("review_graph: INVALID_RECORD")
        previous = stamp
        if op == "create":
            deps = event["depends_on"]
            if (
                aid in seen or event["from"] is not None or event["to"] != "draft_ai"
                or type(event["kind"]) is not str or (type(deps) is not tuple and type(deps) is not list)
                or any(type(d) is not str or d not in seen for d in deps)
                or (event["kind"], tuple(deps)) != specs[aid]
            ):
                raise PrimaryStabilityLoadingStepError("review_graph: INVALID_RECORD")
        else:
            prior_version = version - 1 if op == "new_version" else version
            if seen.get(aid) != (prior_version, event["from"]):
                raise PrimaryStabilityLoadingStepError("review_graph: INVALID_RECORD")
        seen[aid] = (version, event["to"])
    if seen != current:
        raise PrimaryStabilityLoadingStepError("review_graph: ARTIFACT_EVENT_MISMATCH")


def _validate_review_graph(graph: object) -> None:
    """Inspect storage directly without invoking log or changing graph state."""
    if type(graph) is not _ORIG_REVIEW_GRAPH:
        raise PrimaryStabilityLoadingStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    if type(_ORIG_LOG) is not property:
        raise PrimaryStabilityLoadingStepError("review_graph: INVALID_LOG_DESCRIPTOR")
    _check_review_layouts()
    state = object.__getattribute__(graph, "__dict__")
    if (
        not _plain_dict(state)
        or state.keys() != _GRAPH_FIELD_TYPES.keys()
        or any(type(state[key]) is not expected for key, expected in _GRAPH_FIELD_TYPES.items())
    ):
        raise PrimaryStabilityLoadingStepError("review_graph: INVALID_GRAPH_STATE")
    log_state = object.__getattribute__(state["_log_entries"], "__dict__")
    if (
        not _plain_dict(log_state)
        or set(log_state.keys()) != {"_owner"}
        or log_state["_owner"] is not graph
    ):
        raise PrimaryStabilityLoadingStepError("review_graph: INVALID_LOG_OWNER")
    _check_review_metadata(state)
    specs = state["_artifact_specs"]
    current = _review_artifact_states(state["a"], specs)
    _check_review_records(state["_events"], state["_log_entries"], specs, current)


_SITE_FIELDS: FrozenSet[str] = frozenset(
    {
        "site_id",
        "platform_lps",
        "side",
        "measurement_source",
        "insertion_torque_ncm",
        "isq_value",
        "has_uncontrolled_parafunction",
        "requires_major_simultaneous_graft",
    }
)

_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(
    {
        "min_single_site_torque_ncm",
        "max_safe_torque_ncm",
        "min_single_site_isq",
        "min_splinted_site_torque_ncm",
        "min_splinted_mean_torque_ncm",
        "min_splinted_site_isq",
        "min_splinted_implant_count",
        "min_splinted_cross_arch_span_mm",
        "allow_immediate_load_with_parafunction",
        "allow_immediate_load_with_major_graft",
    }
)

_QC_FIELDS: FrozenSet[str] = frozenset(
    {
        "case_id",
        "loading_mode",
        "sites",
        "thresholds",
        "n_sites",
        "n_torque_measured",
        "n_isq_measured",
        "min_torque_ncm",
        "mean_torque_ncm",
        "max_torque_ncm",
        "min_isq",
        "mean_isq",
        "cross_arch_span_mm",
        "has_left_support",
        "has_right_support",
        "recommended_protocol_class",
        "status",
        "passed",
        "failure_reasons",
        "frame",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "phi_free",
        "clinician_measured_only",
    }
)


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _guard_id(value: object, label: str) -> str:
    try:
        clean = _validate_clean_identifier(
            value,
            field_name=label,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingStepError(str(exc)) from None
    if _has_loading_id_marker(_dup_key(clean)):
        raise PrimaryStabilityLoadingStepError(f"{label}: FORBIDDEN_IDENTIFIER")
    return clean


def _dup_key(identifier: str) -> str:
    return _unicodedata_normalize("NFKC", identifier)


def _req_float(v: object, label: str) -> float:
    if type(v) is not float or not math.isfinite(v):
        raise PrimaryStabilityLoadingStepError(f"{label}: INVALID_FLOAT")
    return _clean_zero(v)


def _req_opt_float(v: object, label: str) -> Optional[float]:
    if v is None:
        return None
    return _req_float(v, label)


def _req_int(v: object, label: str) -> int:
    if type(v) is not int:
        raise PrimaryStabilityLoadingStepError(f"{label}: INVALID_INT")
    return v


def _req_bool(v: object, label: str) -> bool:
    if type(v) is not bool:
        raise PrimaryStabilityLoadingStepError(f"{label}: INVALID_BOOL")
    return v


def _req_vec3(v: object, label: str) -> Tuple[float, float, float]:
    if type(v) is not tuple or len(v) != 3:
        raise PrimaryStabilityLoadingStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(v[0], f"{label}[0]"),
        _req_float(v[1], f"{label}[1]"),
        _req_float(v[2], f"{label}[2]"),
    )


def _safe_dist3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise PrimaryStabilityLoadingStepError("platform_lps: PAIRWISE_DIFFERENCE_OVERFLOW")
    scale = max(abs(dx), abs(dy), abs(dz))
    if scale == 0.0:
        return 0.0
    sx = dx / scale
    sy = dy / scale
    sz = dz / scale
    dist = scale * math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(dist):
        raise PrimaryStabilityLoadingStepError("platform_lps: PAIRWISE_DISTANCE_OVERFLOW")
    return _clean_zero(dist)


def _safe_mean(values: Sequence[float], label: str) -> float:
    ordered = sorted(values)
    scale = ordered[-1]
    if scale == 0.0:
        return 0.0
    mean_val = scale * (math.fsum(v / scale for v in ordered) / float(len(ordered)))
    if not math.isfinite(mean_val):
        raise PrimaryStabilityLoadingStepError(f"{label}: NON_FINITE_MEAN")
    return _clean_zero(mean_val)


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _independent_recompute(
    sites_clean: List[Dict[str, Any]],
    loading_mode: str,
    th: Dict[str, Any],
) -> Dict[str, Any]:
    """Independent analytical recomputation immune to monkeypatching of ivn.primary_stability_loading_qc."""
    n_sites = len(sites_clean)
    if loading_mode == "single_unsplinted" and n_sites > 1:
        raise PrimaryStabilityLoadingStepError("sites: SINGLE_UNSPLINTED_REQUIRES_AT_MOST_ONE_SITE")

    if n_sites == 0:
        return {
            "n_sites": 0,
            "n_torque_measured": 0,
            "n_isq_measured": 0,
            "min_torque_ncm": None,
            "mean_torque_ncm": None,
            "max_torque_ncm": None,
            "min_isq": None,
            "mean_isq": None,
            "cross_arch_span_mm": 0.0,
            "has_left_support": False,
            "has_right_support": False,
            "failure_reasons": ("INCOMPLETE_PRIMARY_STABILITY_DATA",),
            "recommended_protocol_class": "UNKNOWN",
            "status": "UNKNOWN",
            "passed": False,
        }

    torques: List[float] = []
    isqs: List[float] = []
    pts: List[Tuple[float, float, float]] = []
    has_left = False
    has_right = False
    any_para = False
    any_graft = False

    for sd in sites_clean:
        pts.append(sd["platform_lps"])
        if sd["side"] == "left":
            has_left = True
        elif sd["side"] == "right":
            has_right = True
        if sd["has_uncontrolled_parafunction"] is True:
            any_para = True
        if sd["requires_major_simultaneous_graft"] is True:
            any_graft = True

        t_val = sd["insertion_torque_ncm"]
        q_val = sd["isq_value"]
        if t_val is not None:
            torques.append(t_val)
        if q_val is not None:
            isqs.append(q_val)

    # Both modalities have mandatory thresholds, independent of source labels.
    complete_torque = len(torques) == n_sites
    any_incomplete = not complete_torque or len(isqs) != n_sites

    min_t: Optional[float] = _clean_zero(min(torques)) if torques else None
    max_t: Optional[float] = _clean_zero(max(torques)) if torques else None
    mean_t: Optional[float] = _safe_mean(torques, "mean_torque_ncm") if torques else None
    min_q: Optional[float] = _clean_zero(min(isqs)) if isqs else None
    mean_q: Optional[float] = _safe_mean(isqs, "mean_isq") if isqs else None

    bilateral_full = loading_mode == "splinted_full_arch" and has_left and has_right
    span = 0.0
    for i in range(n_sites):
        pi = pts[i]
        for j in range(i + 1, n_sites):
            d = _safe_dist3(pi, pts[j])
            if d <= _MIN_COINCIDENT_MM:
                raise PrimaryStabilityLoadingStepError("sites: COINCIDENT_PLATFORMS")
            if bilateral_full and {sites_clean[i]["side"], sites_clean[j]["side"]} != {"left", "right"}:
                continue
            if d > span:
                span = d
    span = _clean_zero(span)

    is_splinted = loading_mode in ("splinted_partial_arch", "splinted_full_arch")
    min_site_t_thr = th["min_splinted_site_torque_ncm"] if is_splinted else th["min_single_site_torque_ncm"]
    max_safe_t_thr = th["max_safe_torque_ncm"]
    min_site_q_thr = th["min_splinted_site_isq"] if is_splinted else th["min_single_site_isq"]

    reasons: List[str] = []
    if min_t is not None and min_t < min_site_t_thr - _btol(min_site_t_thr):
        reasons.append("INSUFFICIENT_PRIMARY_TORQUE")
    if max_t is not None and max_t > max_safe_t_thr + _btol(max_safe_t_thr):
        reasons.append("EXCESSIVE_INSERTION_TORQUE_COMPRESSION")
    if min_q is not None and min_q < min_site_q_thr - _btol(min_site_q_thr):
        reasons.append("INSUFFICIENT_ISQ_STABILITY")
    if is_splinted:
        mean_t_thr = th["min_splinted_mean_torque_ncm"]
        if complete_torque and mean_t is not None and mean_t < mean_t_thr - _btol(mean_t_thr):
            reasons.append("SPLINTED_MEAN_TORQUE_INSUFFICIENT")
        if n_sites < th["min_splinted_implant_count"]:
            reasons.append("INSUFFICIENT_SPLINTED_IMPLANT_COUNT")
        span_thr = th["min_splinted_cross_arch_span_mm"]
        if span < span_thr - _btol(span_thr):
            reasons.append("CROSS_ARCH_SPLINT_SPAN_INSUFFICIENT")
    if loading_mode == "splinted_full_arch" and not (has_left and has_right):
        reasons.append("MISSING_BILATERAL_SPLINT_SUPPORT")
    if loading_mode == "splinted_full_arch" and not _has_support_area(pts):
        reasons.append("DEGENERATE_FULL_ARCH_SUPPORT")
    if any_para and not th["allow_immediate_load_with_parafunction"]:
        reasons.append("PARAFUNCTION_CONTRAINDICATION")
    if any_graft and not th["allow_immediate_load_with_major_graft"]:
        reasons.append("MAJOR_GRAFT_CONTRAINDICATION")
    if any_incomplete:
        reasons.append("INCOMPLETE_PRIMARY_STABILITY_DATA")

    reasons_tuple = tuple(reasons)
    hard_failures = [r for r in reasons_tuple if r != "INCOMPLETE_PRIMARY_STABILITY_DATA"]
    if not reasons_tuple:
        status = "PASS"
        protocol_class = "IMMEDIATE_LOADING_CANDIDATE"
        passed = True
    elif not hard_failures:
        status = "UNKNOWN"
        protocol_class = "UNKNOWN"
        passed = False
    else:
        status = "FAIL"
        protocol_class = "DELAYED_TWO_STAGE_RECOMMENDED"
        passed = False

    return {
        "n_sites": n_sites,
        "n_torque_measured": len(torques),
        "n_isq_measured": len(isqs),
        "min_torque_ncm": min_t,
        "mean_torque_ncm": mean_t,
        "max_torque_ncm": max_t,
        "min_isq": min_q,
        "mean_isq": mean_q,
        "cross_arch_span_mm": span,
        "has_left_support": has_left,
        "has_right_support": has_right,
        "failure_reasons": reasons_tuple,
        "recommended_protocol_class": protocol_class,
        "status": status,
        "passed": passed,
    }


def _verify_and_serialize_single_qc(qc_obj: object, case_idx: int) -> Dict[str, Any]:
    prefix = f"qc_results[{case_idx}]"
    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc_obj,
            _QC_FIELDS,
            label=prefix,
            expected_type=PrimaryStabilityLoadingQC,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")

    loading_mode = raw_qc["loading_mode"]
    if type(loading_mode) is not str or loading_mode not in _ALLOWED_LOADING_MODES:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.loading_mode: INVALID_LOADING_MODE")

    # Strictly inspect nested thresholds from __dict__
    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label=f"{prefix}.thresholds",
            expected_type=ImmediateLoadingThresholds,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingStepError(str(exc)) from None

    min_single_t = _req_float(raw_th["min_single_site_torque_ncm"], f"{prefix}.min_single_site_torque_ncm")
    max_safe_t = _req_float(raw_th["max_safe_torque_ncm"], f"{prefix}.max_safe_torque_ncm")
    min_single_q = _req_float(raw_th["min_single_site_isq"], f"{prefix}.min_single_site_isq")
    min_splint_t = _req_float(raw_th["min_splinted_site_torque_ncm"], f"{prefix}.min_splinted_site_torque_ncm")
    min_splint_mean_t = _req_float(
        raw_th["min_splinted_mean_torque_ncm"], f"{prefix}.min_splinted_mean_torque_ncm"
    )
    min_splint_q = _req_float(raw_th["min_splinted_site_isq"], f"{prefix}.min_splinted_site_isq")
    min_count = _req_int(raw_th["min_splinted_implant_count"], f"{prefix}.min_splinted_implant_count")
    min_span = _req_float(raw_th["min_splinted_cross_arch_span_mm"], f"{prefix}.min_splinted_cross_arch_span_mm")
    allow_para = _req_bool(
        raw_th["allow_immediate_load_with_parafunction"], f"{prefix}.allow_immediate_load_with_parafunction"
    )
    allow_graft = _req_bool(
        raw_th["allow_immediate_load_with_major_graft"], f"{prefix}.allow_immediate_load_with_major_graft"
    )

    if min_single_t <= 0.0 or max_safe_t <= 0.0 or min_splint_t <= 0.0 or min_splint_mean_t <= 0.0:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.thresholds: NON_POSITIVE_TORQUE")
    if min_single_t > max_safe_t or min_splint_t > min_splint_mean_t or min_splint_mean_t > max_safe_t:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.thresholds: INVALID_TORQUE_ORDERING")
    if not (1.0 <= min_single_q <= _MAX_ISQ_SCALE) or not (1.0 <= min_splint_q <= _MAX_ISQ_SCALE):
        raise PrimaryStabilityLoadingStepError(f"{prefix}.thresholds: INVALID_ISQ_RANGE")
    if not (2 <= min_count <= _MAX_SITES) or min_span <= 0.0:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.thresholds: INVALID_SPLINT_LIMITS")

    th_clean: Dict[str, Any] = {
        "min_single_site_torque_ncm": min_single_t,
        "max_safe_torque_ncm": max_safe_t,
        "min_single_site_isq": min_single_q,
        "min_splinted_site_torque_ncm": min_splint_t,
        "min_splinted_mean_torque_ncm": min_splint_mean_t,
        "min_splinted_site_isq": min_splint_q,
        "min_splinted_implant_count": min_count,
        "min_splinted_cross_arch_span_mm": min_span,
        "allow_immediate_load_with_parafunction": allow_para,
        "allow_immediate_load_with_major_graft": allow_graft,
    }

    raw_sites = raw_qc["sites"]
    if type(raw_sites) is not tuple or len(raw_sites) > _MAX_SITES:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.sites: INVALID_TUPLE")

    sites_clean: List[Dict[str, Any]] = []
    sites_json: List[Dict[str, Any]] = []
    seen_sids: set[str] = set()
    for s_idx, s_obj in enumerate(raw_sites):
        sp = f"{prefix}.sites[{s_idx}]"
        try:
            sd = _validate_strict_dataclass_dict(
                s_obj,
                _SITE_FIELDS,
                label=sp,
                expected_type=SitePrimaryStabilityMeasurement,
            )
        except _PhiF06GuardError as exc:
            raise PrimaryStabilityLoadingStepError(str(exc)) from None

        sid = _guard_id(sd["site_id"], f"{sp}.site_id")
        skey = _dup_key(sid)
        if skey in seen_sids:
            raise PrimaryStabilityLoadingStepError(f"{prefix}.sites: DUPLICATE_SITE_ID")
        seen_sids.add(skey)

        pt = _req_vec3(sd["platform_lps"], f"{sp}.platform_lps")
        side = sd["side"]
        if type(side) is not str or side not in _ALLOWED_SIDES:
            raise PrimaryStabilityLoadingStepError(f"{sp}.side: INVALID_ARCH_SIDE")
        src = sd["measurement_source"]
        if type(src) is not str or src not in _ALLOWED_MEASUREMENT_SOURCES:
            raise PrimaryStabilityLoadingStepError(
                f"{sp}.measurement_source: F06_OR_UNSUPPORTED_MEASUREMENT_SOURCE"
            )
        t_val = _req_opt_float(sd["insertion_torque_ncm"], f"{sp}.insertion_torque_ncm")
        q_val = _req_opt_float(sd["isq_value"], f"{sp}.isq_value")
        para = _req_bool(sd["has_uncontrolled_parafunction"], f"{sp}.has_uncontrolled_parafunction")
        graft = _req_bool(sd["requires_major_simultaneous_graft"], f"{sp}.requires_major_simultaneous_graft")

        if t_val is not None and t_val <= 0.0:
            raise PrimaryStabilityLoadingStepError(f"{sp}.insertion_torque_ncm: MUST_BE_POSITIVE")
        if q_val is not None and not (1.0 <= q_val <= _MAX_ISQ_SCALE):
            raise PrimaryStabilityLoadingStepError(f"{sp}.isq_value: MUST_BE_IN_1_TO_100")
        if src == "clinician_torque_wrench" and q_val is not None:
            raise PrimaryStabilityLoadingStepError(f"{sp}.isq_value: CONTRADICTS_MEASUREMENT_SOURCE")
        if src == "clinician_rfa_isq" and t_val is not None:
            raise PrimaryStabilityLoadingStepError(f"{sp}.insertion_torque_ncm: CONTRADICTS_MEASUREMENT_SOURCE")

        sites_clean.append(
            {
                "site_id": sid,
                "platform_lps": pt,
                "side": side,
                "measurement_source": src,
                "insertion_torque_ncm": t_val,
                "isq_value": q_val,
                "has_uncontrolled_parafunction": para,
                "requires_major_simultaneous_graft": graft,
            }
        )
        sites_json.append(
            {
                "site_id": sid,
                "platform_lps": [pt[0], pt[1], pt[2]],
                "side": side,
                "measurement_source": src,
                "insertion_torque_ncm": t_val,
                "isq_value": q_val,
                "has_uncontrolled_parafunction": para,
                "requires_major_simultaneous_graft": graft,
            }
        )

    # Validate closed failure reasons & safety stamps
    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name=f"{prefix}.failure_reasons",
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in _ALLOWED_STATUSES:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.status: INVALID_STATUS")
    protocol_class = raw_qc["recommended_protocol_class"]
    if type(protocol_class) is not str or protocol_class not in _ALLOWED_PROTOCOL_CLASSES:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.recommended_protocol_class: INVALID_PROTOCOL_CLASS")
    passed = _req_bool(raw_qc["passed"], f"{prefix}.passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise PrimaryStabilityLoadingStepError(f"{prefix}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise PrimaryStabilityLoadingStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise PrimaryStabilityLoadingStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")
    if raw_qc["phi_free"] is not True:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.phi_free: MUST_BE_TRUE")
    if raw_qc["clinician_measured_only"] is not True:
        raise PrimaryStabilityLoadingStepError(f"{prefix}.clinician_measured_only: MUST_BE_TRUE")

    # Defense-in-depth class-level validate call when unpatched
    try:
        PrimaryStabilityLoadingQC.validate(qc_obj)  # type: ignore[arg-type]
    except (PrimaryStabilityLoadingError, _PhiF06GuardError) as exc:
        raise PrimaryStabilityLoadingStepError(str(exc)) from None

    # Full independent recomputation (immune to validate monkeypatching)
    exp = _independent_recompute(sites_clean, loading_mode, th_clean)

    for ikey in ("n_sites", "n_torque_measured", "n_isq_measured"):
        actual_i = _req_int(raw_qc[ikey], f"{prefix}.{ikey}")
        if actual_i != exp[ikey]:
            raise PrimaryStabilityLoadingStepError(f"{prefix}.{ikey}: MISMATCH_RECOMPUTED")

    for bkey in ("has_left_support", "has_right_support"):
        actual_b = _req_bool(raw_qc[bkey], f"{prefix}.{bkey}")
        if actual_b is not exp[bkey]:
            raise PrimaryStabilityLoadingStepError(f"{prefix}.{bkey}: MISMATCH_RECOMPUTED")

    metrics_out: Dict[str, Any] = {}
    for opt_key in ("min_torque_ncm", "mean_torque_ncm", "max_torque_ncm", "min_isq", "mean_isq"):
        actual_v = raw_qc[opt_key]
        exp_v = exp[opt_key]
        if exp_v is None:
            if actual_v is not None:
                raise PrimaryStabilityLoadingStepError(f"{prefix}.{opt_key}: MUST_BE_NONE")
            metrics_out[opt_key] = None
        else:
            af = _req_float(actual_v, f"{prefix}.{opt_key}")
            if not _fmatch(af, exp_v):
                raise PrimaryStabilityLoadingStepError(f"{prefix}.{opt_key}: MISMATCH_RECOMPUTED")
            metrics_out[opt_key] = exp_v

    span_val = _req_float(raw_qc["cross_arch_span_mm"], f"{prefix}.cross_arch_span_mm")
    if span_val < 0.0 or not _fmatch(span_val, exp["cross_arch_span_mm"]):
        raise PrimaryStabilityLoadingStepError(f"{prefix}.cross_arch_span_mm: MISMATCH_RECOMPUTED")
    metrics_out["cross_arch_span_mm"] = exp["cross_arch_span_mm"]
    metrics_out["has_left_support"] = exp["has_left_support"]
    metrics_out["has_right_support"] = exp["has_right_support"]

    if (
        reasons != exp["failure_reasons"]
        or protocol_class != exp["recommended_protocol_class"]
        or status != exp["status"]
        or passed is not exp["passed"]
    ):
        raise PrimaryStabilityLoadingStepError(f"{prefix}.verdict: STATUS_OR_PROTOCOL_MISMATCH_RECOMPUTED")

    return {
        "case_id": case_id,
        "loading_mode": loading_mode,
        "status": status,
        "passed": passed,
        "recommended_protocol_class": protocol_class,
        "failure_reasons": list(reasons),
        "n_sites": exp["n_sites"],
        "n_torque_measured": exp["n_torque_measured"],
        "n_isq_measured": exp["n_isq_measured"],
        "metrics": metrics_out,
        "thresholds": th_clean,
        "sites": sites_json,
    }


def primary_stability_loading_diagnostics(
    qc_results: Union[PrimaryStabilityLoadingQC, Sequence[PrimaryStabilityLoadingQC]],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON diagnostic report.

    Accepts either a single :class:`PrimaryStabilityLoadingQC` instance or a non-empty
    ``list``/``tuple`` of :class:`PrimaryStabilityLoadingQC` instances (rejecting NFC/NFD/NFKC
    duplicate ``case_id``s across entries and duplicate ``site_id``s within each entry).

    NEVER mutates ``review_graph``, NEVER uses CBCT voxel gray values, and guarantees
    ``allow_nan=False`` JSON serialization.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None:
        _validate_review_graph(review_graph)

    if type(qc_results) is PrimaryStabilityLoadingQC:
        qc_list: List[object] = [qc_results]
    elif type(qc_results) in (list, tuple):
        if len(qc_results) == 0:
            raise PrimaryStabilityLoadingStepError("qc_results: EMPTY_SEQUENCE")
        if len(qc_results) > _MAX_CASES:
            raise PrimaryStabilityLoadingStepError("qc_results: EXCEEDS_MAX_COUNT")
        qc_list = list(qc_results)
    else:
        raise PrimaryStabilityLoadingStepError("qc_results: INVALID_INPUT_TYPE")

    cases_out: List[Dict[str, Any]] = []
    seen_case_keys: set[str] = set()
    all_reasons_set: set[str] = set()
    n_pass = 0
    n_fail = 0
    n_unknown = 0

    for idx, qc_obj in enumerate(qc_list):
        row = _verify_and_serialize_single_qc(qc_obj, idx)
        ckey = _dup_key(row["case_id"])
        if ckey in seen_case_keys:
            raise PrimaryStabilityLoadingStepError("qc_results: DUPLICATE_CASE_ID")
        seen_case_keys.add(ckey)
        cases_out.append(row)
        for reason in row["failure_reasons"]:
            all_reasons_set.add(reason)
        if row["status"] == "PASS":
            n_pass += 1
        elif row["status"] == "FAIL":
            n_fail += 1
        else:
            n_unknown += 1

    canonical_all_reasons = [r for r in _CANONICAL_REASONS if r in all_reasons_set]
    if n_fail > 0:
        overall_status = "FAIL"
        overall_protocol_class = "DELAYED_TWO_STAGE_RECOMMENDED"
        overall_passed = False
    elif n_unknown > 0:
        overall_status = "UNKNOWN"
        overall_protocol_class = "UNKNOWN"
        overall_passed = False
    else:
        overall_status = "PASS"
        overall_protocol_class = "IMMEDIATE_LOADING_CANDIDATE"
        overall_passed = True

    payload: Dict[str, Any] = {
        "diagnostics_kind": "primary_stability_immediate_loading_qc",
        "case_tag": clean_case_tag,
        "frame": "CBCT_LPS",
        "units": {
            "torque": "Ncm",
            "isq": "ISQ_1_100",
            "span": "mm",
        },
        "overall_status": overall_status,
        "overall_protocol_class": overall_protocol_class,
        "overall_passed": overall_passed,
        "status": overall_status,
        "recommended_protocol_class": overall_protocol_class,
        "passed": overall_passed,
        "n_cases": len(cases_out),
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_unknown": n_unknown,
        "failure_reasons": canonical_all_reasons,
        "cases": cases_out,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "clinician_measured_only": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
    }

    try:
        _validate_clean_nested_payload(
            payload,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingStepError(str(exc)) from None

    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise PrimaryStabilityLoadingStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
