"""V2-147 (BSP-M4-09): Pure-Python chairside 3D Slicer logic wrapper for Guided Bone
Regeneration (GBR) tenting-screw purchase, membrane dome space-maintenance, and implant
dehiscence coverage QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Security & governance invariants:
- Strictly read-only: NEVER mutates ``ReviewGraph`` (zero state transitions or log writes).
- Tamper-proof & monkeypatch-proof: captures private module-load bindings to
  ``ivn.phi_f06_guard``, ``json.dumps``, ``math``, dataclass schemas, and independent
  geometric cross-verifiers so post-import monkeypatching of ``.validate()``,
  ``ivn.phi_f06_guard``, or ``json.dumps`` cannot bypass verification.
- Rejects raw, NFC, NFD, NFKC, and NFKD duplicate identifiers across screws, defect
  targets, and obstacles with strict zero-echo failure messages.
- Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``, and ``allow_nan=False`` JSON.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
import unicodedata as _unicodedata_mod
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ivn.gbr_tenting_qc import (
    DefectCoverageMeasurement as _DEFECT_MEAS_CLS,
    DefectCoverageTargetSpec as _DEFECT_SPEC_CLS,
    GBR_ALLOWED_OBSTACLE_KINDS as _GBR_OBSTACLE_KINDS,
    GBR_TENTING_ALLOWED_FAILURE_REASONS as _GBR_FAILURE_REASONS,
    GBR_TENTING_ALLOWED_STATUSES as _GBR_STATUSES,
    GbrObstaclePolylineSpec as _OBSTACLE_SPEC_CLS,
    GbrTentingQC as _QC_CLS,
    GbrTentingQCError as _QC_ERROR_CLS,
    GbrTentingThresholds as _THR_CLS,
    TentingScrewMeasurement as _SCREW_MEAS_CLS,
    TentingScrewSpec as _SCREW_SPEC_CLS,
    _LOOKUP_BONE_RECORD as _lookup_bone_record_fn,
    _REGISTER_BONE_MESH as _register_bone_mesh_fn,
    _coerce_mesh_faces as _coerce_bone_faces_fn,
    _coerce_mesh_vertices as _coerce_bone_vertices_fn,
    _compute_bone_dependent_evidence as _bone_evidence_fn,
    _compute_screw_obstacle_and_dome_independent as _indep_geom_fn,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED,
    Artifact as _ARTIFACT_CLS,
    ReviewGraph as _REVIEW_GRAPH_CLS,
    _AuditLogList as _AUDIT_LOG_LIST_CLS,
    _REQUIRED_CREATE_EVENT_KEYS,
    _REQUIRED_EVENT_KEYS,
    _REQUIRED_LOG_KEYS,
    _RESERVED_NOTE_RE,
    _parse_tz_timestamp,
)

# V2-138 stores eight fields. The public log property is never instance data.
_GRAPH_FIELDS = frozenset({
    "a", "_events", "_log_entries", "_artifact_specs", "_chain_bindings",
    "_retired_decision_seals", "_version_bump_ns", "_graph_nonce",
})
_GRAPH_DICT = vars(_REVIEW_GRAPH_CLS)["__dict__"]
_GRAPH_LOG = vars(_REVIEW_GRAPH_CLS)["log"]
_ARTIFACT_DICT = vars(_ARTIFACT_CLS)["__dict__"]
_ARTIFACT_FIELDS = frozenset(f.name for f in _dc_fields(_ARTIFACT_CLS))
_REVIEW_STATES = frozenset(_REVIEW_ALLOWED)
_LOG_DICT_DESC = _AUDIT_LOG_LIST_CLS.__dict__.get("__dict__")
_LOG_ITER = _AUDIT_LOG_LIST_CLS.__dict__.get("__iter__")
_LOG_LEN = _AUDIT_LOG_LIST_CLS.__dict__.get("__len__")
_LOG_GETATTR = _AUDIT_LOG_LIST_CLS.__dict__.get("__getattribute__")
_LOG_HOOKS = (
    ("__iter__", _LOG_ITER), ("__len__", _LOG_LEN), ("__getattribute__", _LOG_GETATTR),
)

__all__ = [
    "GbrTentingStepError",
    "gbr_tenting_diagnostics",
]

# Module-load immutable bindings for full monkeypatch resilience.
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_NORMALIZE = _unicodedata_mod.normalize

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_INDEP_GEOM = _indep_geom_fn
_LOOKUP_BONE_RECORD = _lookup_bone_record_fn
_REGISTER_BONE_MESH = _register_bone_mesh_fn
_COERCE_BONE_VERTICES = _coerce_bone_vertices_fn
_COERCE_BONE_FACES = _coerce_bone_faces_fn
_BONE_EVIDENCE = _bone_evidence_fn
_HEX_LOWER_CHARS: FrozenSet[str] = frozenset("0123456789abcdef")

_ALLOWED_OBSTACLE_KINDS: FrozenSet[str] = frozenset(_GBR_OBSTACLE_KINDS)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(_GBR_FAILURE_REASONS)
_ALLOWED_STATUSES: FrozenSet[str] = frozenset(_GBR_STATUSES)

_SCREW_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_SCREW_SPEC_CLS))
_DEFECT_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_DEFECT_SPEC_CLS))
_OBSTACLE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_OBSTACLE_SPEC_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_SCREW_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_SCREW_MEAS_CLS))
_DEFECT_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_DEFECT_MEAS_CLS))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))

_MAX_ABS_COORD_MM: float = 1e8
_MAX_DIMENSION_MM: float = 1e6
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_SCREWS: int = 256
_MAX_TARGETS: int = 1024
_MAX_OBSTACLES: int = 1024
_MAX_POLYLINE_POINTS: int = 50_000
_MIN_POLYLINE_SEG_MM: float = 1e-9

_BOUNDARY_REL_TOL: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-10
_UNIT_AXIS_TOL: float = 1e-9


class GbrTentingStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside GBR tenting QC diagnostics."""


def _clean_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _lbtol(thr: float) -> float:
    bt = _btol(thr)
    if thr > 0.0:
        return min(bt, 0.5 * thr)
    return bt


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _is_valid_sha256_hex(value: object) -> bool:
    if type(value) is not str or len(value) != 64:
        return False
    return all(ch in _HEX_LOWER_CHARS for ch in value)


def _guard_id(value: object, field_name: str) -> str:
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GbrTentingStepError(str(exc)) from None


def _check_unique_unicode(ids: Sequence[str], label: str) -> None:
    seen: set[str] = set()
    for ident in ids:
        keys = (
            ident,
            _NORMALIZE("NFC", ident),
            _NORMALIZE("NFD", ident),
            _NORMALIZE("NFKC", ident),
            _NORMALIZE("NFKD", ident),
        )
        if any(k in seen for k in keys):
            raise GbrTentingStepError(f"{label}: DUPLICATE_UNICODE_IDENTIFIER")
        seen.update(keys)


def _req_float(
    value: object,
    label: str,
    *,
    max_abs: float = _MAX_DIMENSION_MM,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    if type(value) is not float or not _ISFINITE(value) or abs(value) > max_abs:
        raise GbrTentingStepError(f"{label}: INVALID_EXACT_FLOAT")
    if not allow_negative and value < 0.0:
        raise GbrTentingStepError(f"{label}: NEGATIVE_FLOAT_FORBIDDEN")
    if not allow_zero and value == 0.0:
        raise GbrTentingStepError(f"{label}: ZERO_FLOAT_FORBIDDEN")
    return _clean_zero(value)


def _req_int(value: object, label: str, *, min_value: int = 0, max_value: int = _MAX_FACES) -> int:
    if type(value) is not int or value < min_value or value > max_value:
        raise GbrTentingStepError(f"{label}: INVALID_EXACT_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise GbrTentingStepError(f"{label}: INVALID_EXACT_BOOL")
    return value


def _req_vec3(value: object, label: str, *, max_abs: float = _MAX_ABS_COORD_MM) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise GbrTentingStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]", max_abs=max_abs),
        _req_float(value[1], f"{label}[1]", max_abs=max_abs),
        _req_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _req_unit_vec3(value: object, label: str) -> Tuple[float, float, float]:
    vec = _req_vec3(value, label, max_abs=2.0)
    nrm = _HYPOT(vec[0], vec[1], vec[2])
    if not _ISFINITE(nrm) or abs(nrm - 1.0) > _UNIT_AXIS_TOL:
        raise GbrTentingStepError(f"{label}: NOT_UNIT_VECTOR")
    return vec


def _plain_string_dict(value: Any) -> bool:
    # Even a literal lookup or keys-view comparison can invoke a key's __eq__.
    return type(value) is dict and all(type(k) is str for k in value.keys())


def _check_audit_log_owner(log_entries: Any, review_graph: Any) -> None:
    if type(log_entries) is not _AUDIT_LOG_LIST_CLS:
        raise GbrTentingStepError("review_graph: INVALID_AUDIT_LOG")
    for cls in _AUDIT_LOG_LIST_CLS.__mro__:
        # PythonSlicer 3.9 has its own native list.__getattribute__.
        if cls is object or cls is list:
            continue
        namespace = type.__getattribute__(cls, "__dict__")
        if (
            any(type(k) is not str for k in namespace)
            or "_owner" in namespace
            or namespace.get("__dict__") is not _LOG_DICT_DESC
            or any(
                namespace.get(name) is not pinned or (pinned is None and name in namespace)
                for name, pinned in _LOG_HOOKS
            )
        ):
            raise GbrTentingStepError("review_graph: INVALID_AUDIT_LOG_DESCRIPTOR")
    log_state = object.__getattribute__(log_entries, "__dict__")
    if (
        not _plain_string_dict(log_state)
        or set(log_state.keys()) != {"_owner"}
        or log_state["_owner"] is not review_graph
    ):
        raise GbrTentingStepError("review_graph: INVALID_AUDIT_LOG_OWNER")


def _check_review_metadata(state: Dict[str, Any]) -> None:
    nonce = state["_graph_nonce"]
    bumps = state["_version_bump_ns"]
    seals = state["_retired_decision_seals"]
    bindings = state["_chain_bindings"]
    if (
        type(nonce) is not str or len(nonce) != 32 or any(c not in _HEX_LOWER_CHARS for c in nonce)
        or not _plain_string_dict(bumps)
        or any(type(ns) is not int or ns < 0 for ns in bumps.values())
        or type(seals) is not set or any(type(seal) is not str for seal in seals)
        or type(bindings) is not dict
    ):
        raise GbrTentingStepError("review_graph: MALFORMED_REVIEW_GRAPH_STATE")
    # decision_chain_key is a tuple of (artifact ID, version) pairs.
    for chain, record in bindings.items():
        if type(chain) is not tuple or not chain or not _plain_string_dict(record):
            raise GbrTentingStepError("review_graph: INVALID_CHAIN_BINDING")
        for pair in chain:
            if (
                type(pair) is not tuple or len(pair) != 2
                or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1
            ):
                raise GbrTentingStepError("review_graph: INVALID_CHAIN_BINDING")


def _review_artifact_states(artifacts: Any, specs: Any) -> Dict[str, Tuple[int, str]]:
    if (
        not _plain_string_dict(artifacts) or not _plain_string_dict(specs)
        or specs.keys() != artifacts.keys()
    ):
        raise GbrTentingStepError("review_graph: MALFORMED_REVIEW_GRAPH_CONTAINERS")
    current = {}
    for aid, artifact in artifacts.items():
        if type(artifact) is not _ARTIFACT_CLS:
            raise GbrTentingStepError("review_graph: INVALID_ARTIFACT")
        raw = _ARTIFACT_DICT.__get__(artifact)
        if not _plain_string_dict(raw) or raw.keys() != _ARTIFACT_FIELDS:
            raise GbrTentingStepError("review_graph: INVALID_ARTIFACT")
        spec = specs[aid]
        deps = raw["depends_on"]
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
            raise GbrTentingStepError("review_graph: INVALID_ARTIFACT")
        current[aid] = (raw["version"], raw["state"])
    return current


def _check_review_events(events: Any, entries: Any, specs: dict, current: dict) -> None:
    if type(events) is not list or len(events) != list.__len__(entries):
        raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
    previous = None
    seen = {}
    for ev, log in zip(events, list.__iter__(entries)):
        if not _plain_string_dict(ev) or not _plain_string_dict(log):
            raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
        op = ev.get("op")
        if type(op) is not str or op not in ("create", "transition", "new_version", "cascade_superseded", "manual"):
            raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
        keys = _REQUIRED_CREATE_EVENT_KEYS if op == "create" else _REQUIRED_EVENT_KEYS
        if ev.keys() != keys or log.keys() != _REQUIRED_LOG_KEYS:
            raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
        # Compare only exact scalar values, including the displayed form of reserved notes.
        for key in _REQUIRED_LOG_KEYS:
            value = ev[key]
            if not (key == "from" and value is None) and type(value) is not str:
                raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
            if key == "note" and op == "transition" and _RESERVED_NOTE_RE.fullmatch(value):
                value = f"clinician_note: {value}"
            if type(log[key]) is not type(value) or log[key] != value:
                raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
        stamp = _parse_tz_timestamp(ev["t"])
        aid, version = ev["artifact"], ev["version"]
        if (
            stamp is None or (previous is not None and stamp < previous)
            or aid not in specs or type(version) is not int or version < 1
            or ev["to"] not in _REVIEW_STATES or not ev["by"].strip()
        ):
            raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
        previous = stamp
        if op == "create":
            deps = ev["depends_on"]
            if (
                aid in seen or ev["from"] is not None or ev["to"] != "draft_ai"
                or type(ev["kind"]) is not str or (type(deps) is not tuple and type(deps) is not list)
                or any(type(d) is not str or d not in seen for d in deps)
                or (ev["kind"], tuple(deps)) != specs[aid]
            ):
                raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
        else:
            prior_version = version - 1 if op == "new_version" else version
            if seen.get(aid) != (prior_version, ev["from"]):
                raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")
        seen[aid] = (version, ev["to"])
    if seen != current:
        raise GbrTentingStepError("review_graph: MALFORMED_EVENTS")


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise GbrTentingStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    # Inspect class namespaces without resolving descriptors on the instance.
    for base in _REVIEW_GRAPH_CLS.__mro__:
        if base is object:
            break
        namespace = type.__getattribute__(base, "__dict__")
        if (
            any(type(k) is not str for k in namespace)
            or "__getattribute__" in namespace or not _GRAPH_FIELDS.isdisjoint(namespace)
        ):
            raise GbrTentingStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR")
        if base is _REVIEW_GRAPH_CLS:
            if namespace.get("__dict__") is not _GRAPH_DICT or namespace.get("log") is not _GRAPH_LOG:
                raise GbrTentingStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR")
        elif "__dict__" in namespace or "log" in namespace:
            raise GbrTentingStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR")

    state = _GRAPH_DICT.__get__(review_graph)
    if not _plain_string_dict(state) or state.keys() != _GRAPH_FIELDS:
        raise GbrTentingStepError("review_graph: MALFORMED_REVIEW_GRAPH_STATE")
    artifacts = state["a"]
    log_entries = state["_log_entries"]
    _check_audit_log_owner(log_entries, review_graph)
    _check_review_metadata(state)
    current = _review_artifact_states(artifacts, state["_artifact_specs"])
    _check_review_events(state["_events"], log_entries, state["_artifact_specs"], current)
    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": list.__len__(log_entries),
    }


def _recompute_expected_verdict(
    *,
    n_screws: int,
    n_obstacles: int,
    n_defect_targets: int,
    mesh_topology_valid: bool,
    any_missing_standoff: bool,
    min_pur: Optional[float],
    max_ovp: Optional[float],
    min_st: Optional[float],
    max_st: Optional[float],
    min_obs: Optional[float],
    min_head_obs: Optional[float],
    min_isc: Optional[float],
    min_isc_head: Optional[float],
    max_span: Optional[float],
    all_cov: bool,
    th: Dict[str, Any],
) -> Tuple[Tuple[str, ...], str, bool]:
    reasons: List[str] = []
    if n_screws < th["min_tenting_screws"]:
        reasons.append("INSUFFICIENT_TENTING_SCREWS")
    if not mesh_topology_valid:
        reasons.append("MESH_TOPOLOGY_INVALID")
        return tuple(reasons), "FAIL", False

    if n_screws >= 1:
        assert min_pur is not None and max_ovp is not None
        min_pur_thr = th["min_intraosseous_purchase_mm"]
        if min_pur <= 0.0 or min_pur < min_pur_thr - _lbtol(min_pur_thr):
            reasons.append("INSUFFICIENT_SCREW_PURCHASE")
        if max_ovp > th["max_apical_overpenetration_mm"] + _btol(th["max_apical_overpenetration_mm"]):
            reasons.append("APICAL_CORTEX_OVERPENETRATION")
        if (
            any_missing_standoff
            or min_st is None
            or max_st is None
            or min_st < th["min_tenting_dome_height_mm"] - _lbtol(th["min_tenting_dome_height_mm"])
            or max_st > th["max_tenting_dome_height_mm"] + _btol(th["max_tenting_dome_height_mm"])
        ):
            reasons.append("TENTING_HEIGHT_OUT_OF_RANGE")

    if n_screws >= 1 and n_obstacles >= 1:
        assert min_obs is not None and min_head_obs is not None
        obs_thr = th["min_obstacle_clearance_mm"]
        obs_tol = _lbtol(obs_thr)
        if min_obs < obs_thr - obs_tol or min_head_obs < obs_thr - obs_tol:
            reasons.append("OBSTACLE_CLEARANCE_VIOLATION")

    if n_screws >= 2:
        assert min_isc is not None and min_isc_head is not None and max_span is not None
        isc_thr = th["min_inter_screw_clearance_mm"]
        if min_isc < isc_thr - _lbtol(isc_thr) or min_isc_head < -_btol(0.0):
            reasons.append("INTER_SCREW_COLLISION_OR_CROWDING")
        if max_span > th["max_inter_screw_span_mm"] + _btol(th["max_inter_screw_span_mm"]):
            reasons.append("MEMBRANE_SPAN_UNSUPPORTED")

    if n_defect_targets >= 1 and not all_cov:
        reasons.append("DEFECT_COVERAGE_INSUFFICIENT")

    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


def gbr_tenting_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
    bone_vertices_lps: Optional[Any] = None,
    bone_faces: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON summary.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, ``allow_nan=False`` JSON,
    NFC/NFD/NFKC unique IDs, and NEVER mutates ``review_graph``.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")
    rg_info = _inspect_review_graph_readonly(review_graph)

    try:
        raw_qc = _VALIDATE_STRICT_DC(
            qc_result,
            _QC_FIELDS,
            label="qc_result",
            expected_type=_QC_CLS,
        )
    except PhiF06GuardError as exc:
        raise GbrTentingStepError(str(exc)) from None

    # Defense-in-depth call to class-level validate(), followed by 100% independent verification
    # so monkeypatching GbrTentingQC.validate to a no-op cannot bypass a single invariant.
    try:
        _QC_CLS.validate(qc_result)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise GbrTentingStepError("qc_result: CLASS_VALIDATION_FAILED") from None

    clean_case_id = _guard_id(raw_qc["case_id"], "case_id")
    try:
        reasons = _VALIDATE_CLOSED_REASONS(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise GbrTentingStepError(str(exc)) from None

    # 1. Independently validate thresholds __dict__.
    try:
        raw_th = _VALIDATE_STRICT_DC(
            raw_qc["thresholds"],
            _THR_FIELDS,
            label="thresholds",
            expected_type=_THR_CLS,
        )
    except PhiF06GuardError as exc:
        raise GbrTentingStepError(str(exc)) from None

    th_clean: Dict[str, Any] = {
        "min_tenting_screws": _req_int(
            raw_th["min_tenting_screws"], "min_tenting_screws", min_value=1, max_value=_MAX_SCREWS
        ),
        "min_intraosseous_purchase_mm": _req_float(
            raw_th["min_intraosseous_purchase_mm"],
            "min_intraosseous_purchase_mm",
            allow_negative=False,
            allow_zero=False,
        ),
        "max_apical_overpenetration_mm": _req_float(
            raw_th["max_apical_overpenetration_mm"],
            "max_apical_overpenetration_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "min_tenting_dome_height_mm": _req_float(
            raw_th["min_tenting_dome_height_mm"],
            "min_tenting_dome_height_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "max_tenting_dome_height_mm": _req_float(
            raw_th["max_tenting_dome_height_mm"],
            "max_tenting_dome_height_mm",
            allow_negative=False,
            allow_zero=False,
        ),
        "min_obstacle_clearance_mm": _req_float(
            raw_th["min_obstacle_clearance_mm"],
            "min_obstacle_clearance_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "min_inter_screw_clearance_mm": _req_float(
            raw_th["min_inter_screw_clearance_mm"],
            "min_inter_screw_clearance_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "max_inter_screw_span_mm": _req_float(
            raw_th["max_inter_screw_span_mm"],
            "max_inter_screw_span_mm",
            allow_negative=False,
            allow_zero=False,
        ),
    }
    if th_clean["max_tenting_dome_height_mm"] < th_clean["min_tenting_dome_height_mm"]:
        raise GbrTentingStepError("thresholds: MAX_TENTING_DOME_HEIGHT_LESS_THAN_MIN")

    # 2. Independently validate screws, defect_targets, and obstacles + NFC/NFD/NFKC unique IDs.
    raw_screws = raw_qc["screws"]
    if type(raw_screws) is not tuple or len(raw_screws) > _MAX_SCREWS:
        raise GbrTentingStepError("screws: INVALID_TUPLE")
    screw_ids: List[str] = []
    screws_out: List[Dict[str, Any]] = []
    for idx, sc in enumerate(raw_screws):
        try:
            sd = _VALIDATE_STRICT_DC(sc, _SCREW_SPEC_FIELDS, label=f"screws[{idx}]", expected_type=_SCREW_SPEC_CLS)
        except PhiF06GuardError as exc:
            raise GbrTentingStepError(str(exc)) from None
        sid = _guard_id(sd["screw_id"], f"screws[{idx}].screw_id")
        hc = _req_vec3(sd["head_center_lps"], f"screws[{idx}].head_center_lps")
        uax = _req_unit_vec3(sd["axis_head_to_tip_lps"], f"screws[{idx}].axis_head_to_tip_lps")
        tlen = _req_float(sd["total_length_mm"], f"screws[{idx}].total_length_mm", allow_negative=False, allow_zero=False)
        srad = _req_float(sd["shaft_radius_mm"], f"screws[{idx}].shaft_radius_mm", allow_negative=False, allow_zero=False)
        hrad = _req_float(sd["head_radius_mm"], f"screws[{idx}].head_radius_mm", allow_negative=False, allow_zero=False)
        t_st = _req_float(
            sd["target_tenting_standoff_mm"],
            f"screws[{idx}].target_tenting_standoff_mm",
            allow_negative=False,
            allow_zero=True,
        )
        if not (0.0 <= t_st < tlen):
            raise GbrTentingStepError(f"screws[{idx}]: INVALID_TARGET_STANDOFF_RANGE")
        screw_ids.append(sid)
        screws_out.append(
            {
                "screw_id": sid,
                "head_center_lps": [hc[0], hc[1], hc[2]],
                "axis_head_to_tip_lps": [uax[0], uax[1], uax[2]],
                "total_length_mm": tlen,
                "shaft_radius_mm": srad,
                "head_radius_mm": hrad,
                "target_tenting_standoff_mm": t_st,
            }
        )
    _check_unique_unicode(screw_ids, "screws")

    raw_targets = raw_qc["defect_targets"]
    if type(raw_targets) is not tuple or len(raw_targets) > _MAX_TARGETS:
        raise GbrTentingStepError("defect_targets: INVALID_TUPLE")
    target_ids: List[str] = []
    for idx, dt in enumerate(raw_targets):
        try:
            dtd = _VALIDATE_STRICT_DC(
                dt, _DEFECT_SPEC_FIELDS, label=f"defect_targets[{idx}]", expected_type=_DEFECT_SPEC_CLS
            )
        except PhiF06GuardError as exc:
            raise GbrTentingStepError(str(exc)) from None
        tid = _guard_id(dtd["target_id"], f"defect_targets[{idx}].target_id")
        _req_vec3(dtd["defect_point_lps"], f"defect_targets[{idx}].defect_point_lps")
        _req_float(
            dtd["required_graft_thickness_mm"],
            f"defect_targets[{idx}].required_graft_thickness_mm",
            allow_negative=False,
            allow_zero=False,
        )
        target_ids.append(tid)
    _check_unique_unicode(target_ids, "defect_targets")

    raw_obstacles = raw_qc["obstacles"]
    if type(raw_obstacles) is not tuple or len(raw_obstacles) > _MAX_OBSTACLES:
        raise GbrTentingStepError("obstacles: INVALID_TUPLE")
    obstacle_ids: List[str] = []
    obstacles_out: List[Dict[str, Any]] = []
    for idx, ob in enumerate(raw_obstacles):
        try:
            obd = _VALIDATE_STRICT_DC(
                ob, _OBSTACLE_SPEC_FIELDS, label=f"obstacles[{idx}]", expected_type=_OBSTACLE_SPEC_CLS
            )
        except PhiF06GuardError as exc:
            raise GbrTentingStepError(str(exc)) from None
        oid = _guard_id(obd["obstacle_id"], f"obstacles[{idx}].obstacle_id")
        okind = obd["obstacle_kind"]
        if type(okind) is not str or okind not in _ALLOWED_OBSTACLE_KINDS:
            raise GbrTentingStepError(f"obstacles[{idx}].obstacle_kind: INVALID_KIND")
        pts = obd["points_lps"]
        if type(pts) is not tuple or len(pts) < 2 or len(pts) > _MAX_POLYLINE_POINTS:
            raise GbrTentingStepError(f"obstacles[{idx}].points_lps: INVALID_POINTS_TUPLE")
        prev_p: Optional[Tuple[float, float, float]] = None
        for p_i, pt in enumerate(pts):
            cp = _req_vec3(pt, f"obstacles[{idx}].points_lps[{p_i}]")
            if prev_p is not None:
                seg_d = _HYPOT(cp[0] - prev_p[0], cp[1] - prev_p[1], cp[2] - prev_p[2])
                if seg_d <= _MIN_POLYLINE_SEG_MM:
                    raise GbrTentingStepError(f"obstacles[{idx}].points_lps: DEGENERATE_SEGMENT")
            prev_p = cp
        osrad = _req_float(
            obd["safety_radius_mm"], f"obstacles[{idx}].safety_radius_mm", allow_negative=False, allow_zero=True
        )
        obstacle_ids.append(oid)
        obstacles_out.append(
            {
                "obstacle_id": oid,
                "obstacle_kind": okind,
                "n_points": int(len(pts)),
                "safety_radius_mm": osrad,
            }
        )
    _check_unique_unicode(obstacle_ids, "obstacles")

    # 3. Verify governance flags, counts, trusted bone geometry binding, and status markers.
    topo_ok = _req_bool(raw_qc["mesh_topology_valid"], "mesh_topology_valid")
    n_bv = _req_int(raw_qc["n_bone_vertices"], "n_bone_vertices", min_value=3, max_value=_MAX_VERTICES)
    n_bf = _req_int(raw_qc["n_bone_faces"], "n_bone_faces", min_value=1, max_value=_MAX_FACES)
    # Closed 2-manifold in R^3 requires at least 4 vertices and 4 faces.
    if topo_ok and (n_bv < 4 or n_bf < 4):
        raise GbrTentingStepError("mesh_topology_valid: IMPOSSIBLE_CLOSED_MANIFOLD_COUNTS")

    bone_sha = raw_qc["bone_mesh_sha256"]
    if not _is_valid_sha256_hex(bone_sha):
        raise GbrTentingStepError("bone_mesh_sha256: INVALID_SHA256_HEX")
    if (bone_vertices_lps is None) != (bone_faces is None):
        raise GbrTentingStepError("bone_geometry: BOTH_VERTICES_AND_FACES_REQUIRED")
    if bone_vertices_lps is not None and bone_faces is not None:
        try:
            v_src = _COERCE_BONE_VERTICES(bone_vertices_lps, "bone_vertices_lps")
            f_src = _COERCE_BONE_FACES(bone_faces, len(v_src), "bone_faces")
            bone_rec = _REGISTER_BONE_MESH(v_src, f_src)
        except (_QC_ERROR_CLS, ValueError, TypeError, OverflowError):
            raise GbrTentingStepError("bone_geometry: INVALID_SOURCE_MESH") from None
        if bone_rec.sha256 != bone_sha:
            raise GbrTentingStepError("bone_geometry: SHA256_MISMATCH")
    else:
        bone_rec = _LOOKUP_BONE_RECORD(bone_sha)
        if bone_rec is None:
            raise GbrTentingStepError("bone_geometry: UNVERIFIABLE_SOURCE_GEOMETRY")
    if n_bv != bone_rec.n_vertices or n_bf != bone_rec.n_faces or topo_ok is not bone_rec.topo_valid:
        raise GbrTentingStepError("bone_geometry: TOPOLOGY_OR_COUNTS_MISMATCH_TRUSTED_GEOMETRY")

    n_sc = _req_int(raw_qc["n_screws"], "n_screws", min_value=0, max_value=_MAX_SCREWS)
    n_dt = _req_int(raw_qc["n_defect_targets"], "n_defect_targets", min_value=0, max_value=_MAX_TARGETS)
    n_ob = _req_int(raw_qc["n_obstacles"], "n_obstacles", min_value=0, max_value=_MAX_OBSTACLES)
    if n_sc != len(raw_screws) or n_dt != len(raw_targets) or n_ob != len(raw_obstacles):
        raise GbrTentingStepError("counts: LENGTH_MISMATCH")

    all_cov = _req_bool(raw_qc["all_defects_covered"], "all_defects_covered")
    passed = _req_bool(raw_qc["passed"], "passed")
    status = raw_qc["status"]
    if type(status) is not str or status not in _ALLOWED_STATUSES:
        raise GbrTentingStepError("status: INVALID_STATUS")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise GbrTentingStepError("frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise GbrTentingStepError("units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise GbrTentingStepError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise GbrTentingStepError("review_mode: MUST_BE_DRAFT_AI")
    if _req_bool(raw_qc["requires_doctor_confirmation"], "requires_doctor_confirmation") is not True:
        raise GbrTentingStepError("requires_doctor_confirmation: MUST_BE_TRUE")
    if _req_bool(raw_qc["phi_free"], "phi_free") is not True:
        raise GbrTentingStepError("phi_free: MUST_BE_TRUE")

    raw_per_sc = raw_qc["per_screw"]
    raw_per_dt = raw_qc["per_defect_target"]
    if type(raw_per_sc) is not tuple or type(raw_per_dt) is not tuple:
        raise GbrTentingStepError("telemetry: EXPECTED_TUPLE")

    opt_metric_keys = (
        "min_intraosseous_purchase_mm",
        "max_apical_overpenetration_mm",
        "min_tenting_standoff_mm",
        "max_tenting_standoff_mm",
        "min_obstacle_clearance_mm",
        "min_head_obstacle_clearance_mm",
        "min_inter_screw_clearance_mm",
        "min_inter_screw_head_clearance_mm",
        "max_inter_screw_span_mm",
        "min_defect_graft_thickness_mm",
        "min_defect_thickness_margin_mm",
    )

    metrics_out: Dict[str, Optional[float]] = {}
    per_screw_out: List[Dict[str, Any]] = []
    per_target_out: List[Dict[str, Any]] = []
    dome_axis_out: Optional[List[float]] = None

    if not topo_ok:
        if len(raw_per_sc) != 0 or len(raw_per_dt) != 0 or raw_qc["dome_axis_lps"] is not None:
            raise GbrTentingStepError("mesh_topology_valid=False: TELEMETRY_MUST_BE_EMPTY")
        if all_cov is not False:
            raise GbrTentingStepError("mesh_topology_valid=False: ALL_DEFECTS_COVERED_MUST_BE_FALSE")
        for mk in opt_metric_keys:
            if raw_qc[mk] is not None:
                raise GbrTentingStepError(f"{mk}: MUST_BE_NONE_WHEN_MESH_INVALID")
            metrics_out[mk] = None
        exp_reasons, exp_status, exp_passed = _recompute_expected_verdict(
            n_screws=n_sc,
            n_obstacles=n_ob,
            n_defect_targets=n_dt,
            mesh_topology_valid=False,
            any_missing_standoff=False,
            min_pur=None,
            max_ovp=None,
            min_st=None,
            max_st=None,
            min_obs=None,
            min_head_obs=None,
            min_isc=None,
            min_isc_head=None,
            max_span=None,
            all_cov=False,
            th=th_clean,
        )
        if reasons != exp_reasons or status != exp_status or passed is not exp_passed:
            raise GbrTentingStepError("verdict: MISMATCH_WHEN_MESH_INVALID")
    else:
        if len(raw_per_sc) != n_sc or len(raw_per_dt) != n_dt:
            raise GbrTentingStepError("telemetry: LENGTH_MISMATCH")

        indep = _INDEP_GEOM(raw_screws, raw_targets, raw_obstacles)
        bone_ev = _BONE_EVIDENCE(bone_rec, raw_screws, raw_targets, indep)

        exp_dome_ax = indep["dome_axis_lps"]
        if exp_dome_ax is None:
            if raw_qc["dome_axis_lps"] is not None:
                raise GbrTentingStepError("dome_axis_lps: MUST_BE_NONE")
        else:
            ax_v = _req_unit_vec3(raw_qc["dome_axis_lps"], "dome_axis_lps")
            for k_c in range(3):
                if not _fmatch(ax_v[k_c], exp_dome_ax[k_c]):
                    raise GbrTentingStepError("dome_axis_lps: MISMATCH_RECOMPUTED")
            dome_axis_out = [ax_v[0], ax_v[1], ax_v[2]]

        purchases: List[float] = []
        overpens: List[float] = []
        standoffs: List[float] = []
        any_missing_standoff = bone_ev["any_missing_standoff"]

        for idx, (sc_dict, s_meas, exp_obs_min, exp_head_obs_min, exp_bone) in enumerate(
            zip(
                screws_out,
                raw_per_sc,
                indep["per_screw_min_obs"],
                indep["per_screw_min_head_obs"],
                bone_ev["per_screw_bone"],
            )
        ):
            try:
                smd = _VALIDATE_STRICT_DC(
                    s_meas, _SCREW_MEAS_FIELDS, label=f"per_screw[{idx}]", expected_type=_SCREW_MEAS_CLS
                )
            except PhiF06GuardError as exc:
                raise GbrTentingStepError(str(exc)) from None
            m_sid = _guard_id(smd["screw_id"], f"per_screw[{idx}].screw_id")
            if m_sid != sc_dict["screw_id"]:
                raise GbrTentingStepError(f"per_screw[{idx}]: SCREW_ID_MISMATCH")
            pur = _req_float(
                smd["intraosseous_purchase_mm"],
                f"per_screw[{idx}].intraosseous_purchase_mm",
                allow_negative=False,
                allow_zero=True,
            )
            gap = _req_float(
                smd["internal_void_gap_mm"],
                f"per_screw[{idx}].internal_void_gap_mm",
                allow_negative=False,
                allow_zero=True,
            )
            ovp = _req_float(
                smd["apical_overpenetration_mm"],
                f"per_screw[{idx}].apical_overpenetration_mm",
                allow_negative=False,
                allow_zero=True,
            )
            st_raw = smd["measured_standoff_mm"]
            st_err_raw = smd["standoff_error_mm"]
            tlen = sc_dict["total_length_mm"]
            t_st = sc_dict["target_tenting_standoff_mm"]

            if pur > tlen + 1e-11 or gap > tlen + 1e-11 or ovp > tlen + 1e-11:
                raise GbrTentingStepError(f"per_screw[{idx}]: EXCEEDS_TOTAL_LENGTH")

            if not _fmatch(pur, exp_bone["intraosseous_purchase_mm"]):
                raise GbrTentingStepError(f"per_screw[{idx}]: PURCHASE_MISMATCH_RECOMPUTED")
            if not _fmatch(gap, exp_bone["internal_void_gap_mm"]):
                raise GbrTentingStepError(f"per_screw[{idx}]: INTERNAL_VOID_GAP_MISMATCH_RECOMPUTED")
            if not _fmatch(ovp, exp_bone["apical_overpenetration_mm"]):
                raise GbrTentingStepError(f"per_screw[{idx}]: OVERPENETRATION_MISMATCH_RECOMPUTED")

            exp_st = exp_bone["measured_standoff_mm"]
            exp_st_err = exp_bone["standoff_error_mm"]
            if exp_st is None:
                if st_raw is not None or st_err_raw is not None:
                    raise GbrTentingStepError(f"per_screw[{idx}]: STANDOFF_MISMATCH_RECOMPUTED")
            else:
                if st_raw is None or st_err_raw is None:
                    raise GbrTentingStepError(f"per_screw[{idx}]: STANDOFF_MISMATCH_RECOMPUTED")

            if pur > 0.0:
                if st_raw is None or st_err_raw is None:
                    raise GbrTentingStepError(f"per_screw[{idx}]: MISSING_STANDOFF_WITH_POSITIVE_PURCHASE")
                st_f = _req_float(st_raw, f"per_screw[{idx}].measured_standoff_mm", allow_negative=False, allow_zero=True)
                st_err_f = _req_float(
                    st_err_raw, f"per_screw[{idx}].standoff_error_mm", allow_negative=False, allow_zero=True
                )
                assert exp_st is not None and exp_st_err is not None
                if not _fmatch(st_f, exp_st) or not _fmatch(st_err_f, exp_st_err):
                    raise GbrTentingStepError(f"per_screw[{idx}]: STANDOFF_MISMATCH_RECOMPUTED")
                if st_f >= tlen + 1e-11 or not _fmatch(st_f + pur + gap + ovp, tlen):
                    raise GbrTentingStepError(f"per_screw[{idx}]: SHAFT_LENGTH_CONSERVATION_VIOLATED")
                if not _fmatch(st_err_f, abs(st_f - t_st)):
                    raise GbrTentingStepError(f"per_screw[{idx}]: STANDOFF_ERROR_MISMATCH")
            else:
                if ovp != 0.0 or gap != 0.0:
                    raise GbrTentingStepError(f"per_screw[{idx}]: OVERPENETRATION_OR_GAP_WITHOUT_PURCHASE")
                if st_raw is None:
                    if st_err_raw is not None:
                        raise GbrTentingStepError(f"per_screw[{idx}]: STANDOFF_ERROR_MUST_BE_NONE")
                else:
                    st_f = _req_float(
                        st_raw, f"per_screw[{idx}].measured_standoff_mm", allow_negative=False, allow_zero=True
                    )
                    st_err_f = _req_float(
                        st_err_raw, f"per_screw[{idx}].standoff_error_mm", allow_negative=False, allow_zero=True
                    )
                    assert exp_st is not None and exp_st_err is not None
                    if not _fmatch(st_f, exp_st) or not _fmatch(st_err_f, exp_st_err):
                        raise GbrTentingStepError(f"per_screw[{idx}]: STANDOFF_MISMATCH_RECOMPUTED")
                    if st_f < tlen - 1e-9 or not _fmatch(st_err_f, abs(st_f - t_st)):
                        raise GbrTentingStepError(f"per_screw[{idx}]: INVALID_NON_PURCHASE_STANDOFF")

            obs_raw = smd["min_obstacle_clearance_mm"]
            head_obs_raw = smd["min_head_obstacle_clearance_mm"]
            if exp_obs_min is None:
                if obs_raw is not None or head_obs_raw is not None:
                    raise GbrTentingStepError(f"per_screw[{idx}]: OBSTACLE_CLEARANCE_MUST_BE_NONE")
            else:
                obs_f = _req_float(
                    obs_raw, f"per_screw[{idx}].min_obstacle_clearance_mm", allow_negative=True, allow_zero=True
                )
                head_obs_f = _req_float(
                    head_obs_raw,
                    f"per_screw[{idx}].min_head_obstacle_clearance_mm",
                    allow_negative=True,
                    allow_zero=True,
                )
                if not _fmatch(obs_f, exp_obs_min):
                    raise GbrTentingStepError(f"per_screw[{idx}]: OBSTACLE_CLEARANCE_MISMATCH_RECOMPUTED")
                if not _fmatch(head_obs_f, exp_head_obs_min):
                    raise GbrTentingStepError(f"per_screw[{idx}]: HEAD_OBSTACLE_CLEARANCE_MISMATCH_RECOMPUTED")

            # Row tolerances apply to serialization only, never to the verdict.
            purchases.append(exp_bone["intraosseous_purchase_mm"])
            overpens.append(exp_bone["apical_overpenetration_mm"])
            if exp_st is not None:
                standoffs.append(exp_st)
            per_screw_out.append(
                {
                    "screw_id": m_sid,
                    **exp_bone,
                    "min_obstacle_clearance_mm": exp_obs_min,
                    "min_head_obstacle_clearance_mm": exp_head_obs_min,
                }
            )

        ach_thicknesses: List[float] = []
        ach_margins: List[float] = []
        exp_all_cov = True
        for idx, (dt_obj, dt_meas, (exp_in_fp, exp_canopy_th), exp_occ) in enumerate(
            zip(raw_targets, raw_per_dt, indep["dome_targets"], bone_ev["per_target_occluded"])
        ):
            try:
                dmd = _VALIDATE_STRICT_DC(
                    dt_meas, _DEFECT_MEAS_FIELDS, label=f"per_defect_target[{idx}]", expected_type=_DEFECT_MEAS_CLS
                )
            except PhiF06GuardError as exc:
                raise GbrTentingStepError(str(exc)) from None
            m_tid = _guard_id(dmd["target_id"], f"per_defect_target[{idx}].target_id")
            req_t = _req_float(
                dmd["required_graft_thickness_mm"],
                f"per_defect_target[{idx}].required_graft_thickness_mm",
                allow_negative=False,
                allow_zero=False,
            )
            dt_raw = object.__getattribute__(dt_obj, "__dict__")
            if m_tid != dt_raw["target_id"] or not _fmatch(req_t, dt_raw["required_graft_thickness_mm"]):
                raise GbrTentingStepError(f"per_defect_target[{idx}]: SPEC_MISMATCH")

            req_t = dt_raw["required_graft_thickness_mm"]
            in_fp = _req_bool(dmd["in_dome_footprint"], f"per_defect_target[{idx}].in_dome_footprint")
            occ = _req_bool(dmd["occluded_by_bone"], f"per_defect_target[{idx}].occluded_by_bone")
            cov = _req_bool(dmd["covered"], f"per_defect_target[{idx}].covered")
            if in_fp is not exp_in_fp:
                raise GbrTentingStepError(f"per_defect_target[{idx}]: FOOTPRINT_MISMATCH_RECOMPUTED")
            if occ is not exp_occ:
                raise GbrTentingStepError(f"per_defect_target[{idx}]: BONE_OCCLUSION_MISMATCH_RECOMPUTED")

            ach_raw = dmd["achieved_graft_thickness_mm"]
            mar_raw = dmd["thickness_margin_mm"]
            if not in_fp or occ:
                if ach_raw is not None or mar_raw is not None or cov is not False:
                    raise GbrTentingStepError(f"per_defect_target[{idx}]: UNCOVERED_TARGET_INVARIANT_VIOLATION")
                ach_out: Optional[float] = None
                mar_out: Optional[float] = None
                exp_all_cov = False
            else:
                assert exp_canopy_th is not None
                ach_f = _req_float(
                    ach_raw,
                    f"per_defect_target[{idx}].achieved_graft_thickness_mm",
                    allow_negative=True,
                    allow_zero=True,
                )
                mar_f = _req_float(
                    mar_raw,
                    f"per_defect_target[{idx}].thickness_margin_mm",
                    allow_negative=True,
                    allow_zero=True,
                )
                if not _fmatch(ach_f, exp_canopy_th) or not _fmatch(mar_f, exp_canopy_th - req_t):
                    raise GbrTentingStepError(f"per_defect_target[{idx}]: GRAFT_THICKNESS_MISMATCH_RECOMPUTED")
                exp_cov = exp_canopy_th > 0.0 and exp_canopy_th >= req_t - _lbtol(req_t)
                if cov is not exp_cov:
                    raise GbrTentingStepError(f"per_defect_target[{idx}]: COVERED_MISMATCH_RECOMPUTED")
                exp_all_cov = exp_all_cov and exp_cov
                ach_out = exp_canopy_th
                mar_out = _clean_zero(exp_canopy_th - req_t)
                ach_thicknesses.append(ach_out)
                ach_margins.append(mar_out)

            per_target_out.append(
                {
                    "target_id": m_tid,
                    "required_graft_thickness_mm": req_t,
                    "in_dome_footprint": in_fp,
                    "occluded_by_bone": occ,
                    "achieved_graft_thickness_mm": ach_out,
                    "thickness_margin_mm": mar_out,
                    "covered": cov,
                }
            )

        if all_cov is not exp_all_cov:
            raise GbrTentingStepError("all_defects_covered: MISMATCH_RECOMPUTED")

        exp_summary: Dict[str, Optional[float]] = {
            "min_intraosseous_purchase_mm": min(purchases) if purchases else None,
            "max_apical_overpenetration_mm": max(overpens) if overpens else None,
            "min_tenting_standoff_mm": min(standoffs) if standoffs else None,
            "max_tenting_standoff_mm": max(standoffs) if standoffs else None,
            "min_obstacle_clearance_mm": indep["min_obstacle_clearance_mm"],
            "min_head_obstacle_clearance_mm": indep["min_head_obstacle_clearance_mm"],
            "min_inter_screw_clearance_mm": indep["min_inter_screw_clearance_mm"],
            "min_inter_screw_head_clearance_mm": indep["min_inter_screw_head_clearance_mm"],
            "max_inter_screw_span_mm": indep["max_inter_screw_span_mm"],
            "min_defect_graft_thickness_mm": (
                min(ach_thicknesses) if (n_dt > 0 and len(ach_thicknesses) == n_dt) else None
            ),
            "min_defect_thickness_margin_mm": (
                min(ach_margins) if (n_dt > 0 and len(ach_margins) == n_dt) else None
            ),
        }

        non_neg_keys = {
            "min_intraosseous_purchase_mm",
            "max_apical_overpenetration_mm",
            "min_tenting_standoff_mm",
            "max_tenting_standoff_mm",
            "max_inter_screw_span_mm",
        }
        for mk in opt_metric_keys:
            exp_val = exp_summary[mk]
            act_val = raw_qc[mk]
            if exp_val is None:
                if act_val is not None:
                    raise GbrTentingStepError(f"{mk}: MUST_BE_NONE")
                metrics_out[mk] = None
            else:
                af = _req_float(act_val, mk, allow_negative=(mk not in non_neg_keys), allow_zero=True)
                if not _fmatch(af, exp_val):
                    raise GbrTentingStepError(f"{mk}: MISMATCH_RECOMPUTED")
                metrics_out[mk] = exp_val

        exp_reasons, exp_status, exp_passed = _recompute_expected_verdict(
            n_screws=n_sc,
            n_obstacles=n_ob,
            n_defect_targets=n_dt,
            mesh_topology_valid=True,
            any_missing_standoff=any_missing_standoff,
            min_pur=exp_summary["min_intraosseous_purchase_mm"],
            max_ovp=exp_summary["max_apical_overpenetration_mm"],
            min_st=exp_summary["min_tenting_standoff_mm"],
            max_st=exp_summary["max_tenting_standoff_mm"],
            min_obs=exp_summary["min_obstacle_clearance_mm"],
            min_head_obs=exp_summary["min_head_obstacle_clearance_mm"],
            min_isc=exp_summary["min_inter_screw_clearance_mm"],
            min_isc_head=exp_summary["min_inter_screw_head_clearance_mm"],
            max_span=exp_summary["max_inter_screw_span_mm"],
            all_cov=exp_all_cov,
            th=th_clean,
        )
        if reasons != exp_reasons or status != exp_status or passed is not exp_passed:
            raise GbrTentingStepError("verdict: STATUS_OR_FAILURE_REASONS_MISMATCH_RECOMPUTED")

    payload: Dict[str, Any] = {
        "diagnostics_kind": "gbr_tenting_screw_and_membrane_space_qc",
        "case_tag": clean_case_tag,
        "case_id": clean_case_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "mesh_topology_valid": topo_ok,
        "bone_mesh_sha256": bone_sha,
        "n_bone_vertices": n_bv,
        "n_bone_faces": n_bf,
        "n_screws": n_sc,
        "n_defect_targets": n_dt,
        "n_obstacles": n_ob,
        "dome_axis_lps": dome_axis_out,
        "all_defects_covered": all_cov,
        "clearance_scope": {
            "min_obstacle_clearance_mm": "shaft_only",
            "min_inter_screw_clearance_mm": "shaft_only",
            "min_head_obstacle_clearance_mm": "head_disk",
            "min_inter_screw_head_clearance_mm": "head_disk_and_shaft",
        },
        "thresholds": th_clean,
        "metrics": metrics_out,
        "screws": screws_out,
        "obstacles": obstacles_out,
        "per_screw": per_screw_out,
        "per_defect_target": per_target_out,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph": rg_info,
        "review_graph_attached": rg_info["attached"],
        "review_graph_mutated": False,
    }

    # Note: failure_reasons is verified against the closed canonical frozenset _ALLOWED_REASONS
    # and bone_mesh_sha256 is verified as an exact 64-char lowercase hex SHA-256 digest before
    # running free-text PHI/F06 scanning on the rest of the payload.
    payload_for_free_text_scan = dict(payload)
    payload_for_free_text_scan["failure_reasons"] = []
    payload_for_free_text_scan["bone_mesh_sha256"] = "sha256_verified"

    try:
        _VALIDATE_CLEAN_PAYLOAD(
            payload_for_free_text_scan,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GbrTentingStepError(str(exc)) from None

    try:
        serialized = _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise GbrTentingStepError("payload: JSON_SERIALIZATION_FAILED") from None
    if type(serialized) is not str or not serialized:
        raise GbrTentingStepError("payload: INVALID_JSON_OUTPUT")

    return payload
