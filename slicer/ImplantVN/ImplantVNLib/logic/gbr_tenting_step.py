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


# =============================================================================
# Wave 27 Slice 3 (#216 ADAPTER-GBR-TENTING-QC): Chairside Adapter & Preset
# =============================================================================

from collections.abc import Iterable as _a216_Iterable, Mapping as _a216_Mapping
import os as _a216_os
from pathlib import Path as _a216_Path
import stat as _a216_stat
import sys as _a216_sys
from typing import Union as _a216_Union

from ivn.gbr_tenting_qc import evaluate_gbr_tenting_qc as _a216_evaluate_gbr_tenting_qc

# Module-load immutable bindings for full monkeypatch resilience.
_a216_JSON_LOADS = _json_mod.loads
_a216_JSON_DECODE_ERROR = _json_mod.JSONDecodeError
_a216_COPYSIGN = _math_mod.copysign
_a216_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a216_EVAL_QC = _a216_evaluate_gbr_tenting_qc
_a216_DIAGNOSTICS_FN = gbr_tenting_diagnostics

DEFAULT_GBR_TENTING_QC_PRESET: _a216_Path = (
    _a216_Path(__file__).resolve().parents[4] / "config" / "presets" / "gbr_tenting_qc_ivn.json"
)

_a216_MAX_PRESET_BYTES: int = 65536
_a216_MAX_DISCLAIMER_CHARS: int = 1024
_a216_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a216_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a216_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "assumed_screw_total_length_mm",
        "assumed_screw_shaft_radius_mm",
        "assumed_screw_head_radius_mm",
        "assumed_target_tenting_standoff_mm",
        "assumed_required_graft_thickness_mm",
    }
)
_a216_SCREW_REQUIRED_KEYS: FrozenSet[str] = frozenset(
    {
        "screw_id",
        "head_center_lps",
        "axis_head_to_tip_lps",
    }
)
_a216_SCREW_OPTIONAL_KEYS: FrozenSet[str] = frozenset(
    {
        "total_length_mm",
        "shaft_radius_mm",
        "head_radius_mm",
        "target_tenting_standoff_mm",
    }
)
_a216_SCREW_ALLOWED_KEYS: FrozenSet[str] = _a216_SCREW_REQUIRED_KEYS | _a216_SCREW_OPTIONAL_KEYS
_a216_TARGET_REQUIRED_KEYS: FrozenSet[str] = frozenset(
    {
        "target_id",
        "defect_point_lps",
    }
)
_a216_TARGET_OPTIONAL_KEYS: FrozenSet[str] = frozenset(
    {
        "required_graft_thickness_mm",
    }
)
_a216_TARGET_ALLOWED_KEYS: FrozenSet[str] = _a216_TARGET_REQUIRED_KEYS | _a216_TARGET_OPTIONAL_KEYS
_a216_VALID_PERMANENT_FDI: FrozenSet[int] = frozenset(
    tuple(range(11, 19)) + tuple(range(21, 29)) + tuple(range(31, 39)) + tuple(range(41, 49))
)
_a216_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_a216_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a216_ADAPTER_REASON_ORDER: Tuple[str, ...] = (
    "SCREW_CATALOG_DIMENSIONS_ASSUMED",
    "DEFECT_TARGETS_UNSPECIFIED",
    "DEFECT_GRAFT_THICKNESS_ASSUMED",
    "ANATOMICAL_OBSTACLES_UNSPECIFIED",
)
_a216_REASON_DISPLAY: Dict[str, str] = {
    "INSUFFICIENT_TENTING_SCREWS": "INSUFFICIENT_TENTING_SCREWS",
    "MESH_TOPOLOGY_INVALID": "MESH_TOPOLOGY_INVALID",
    "INSUFFICIENT_SCREW_PURCHASE": "INSUFFICIENT_SCREW_PURCHASE",
    "APICAL_CORTEX_OVERPENETRATION": "APICAL_TIP_OVERPENETRATION",
    "TENTING_HEIGHT_OUT_OF_RANGE": "TENTING_HEIGHT_OUT_OF_RANGE",
    "OBSTACLE_CLEARANCE_VIOLATION": "OBSTACLE_CLEARANCE_VIOLATION",
    "INTER_SCREW_COLLISION_OR_CROWDING": "INTER_SCREW_COLLISION_OR_CROWDING",
    "MEMBRANE_SPAN_UNSUPPORTED": "MEMBRANE_SPAN_UNSUPPORTED",
    "DEFECT_COVERAGE_INSUFFICIENT": "DEFECT_COVERAGE_INSUFFICIENT",
    "SCREW_CATALOG_DIMENSIONS_ASSUMED": "SCREW_CATALOG_DIMENSIONS_ASSUMED",
    "DEFECT_TARGETS_UNSPECIFIED": "DEFECT_TARGETS_UNSPECIFIED",
    "DEFECT_GRAFT_THICKNESS_ASSUMED": "DEFECT_GRAFT_THICKNESS_ASSUMED",
    "ANATOMICAL_OBSTACLES_UNSPECIFIED": "ANATOMICAL_OBSTACLES_UNSPECIFIED",
}
_a216_NON_NEG_METRIC_KEYS: FrozenSet[str] = frozenset(
    {
        "min_intraosseous_purchase_mm",
        "max_apical_overpenetration_mm",
        "min_tenting_standoff_mm",
        "max_tenting_standoff_mm",
        "max_inter_screw_span_mm",
    }
)
_a216_ALL_METRIC_KEYS: Tuple[str, ...] = (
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
_a216_UNKNOWN_QC_STATUS: str = (
    "UNKNOWN (QC_UNAVAILABLE) · QC vít chống sập màng GBR (tenting) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)
_a216_FAIL_QC_STATUS: str = (
    "FAIL · QC vít chống sập màng GBR (tenting) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_GBR_TENTING_QC_PRESET",
    "GbrTentingQCPreset",
    "load_gbr_tenting_qc_preset",
    "evaluate_chairside_gbr_tenting_qc",
    "format_gbr_tenting_qc_status",
]


class GbrTentingQCPreset:
    """Standalone-safe immutable preset for chairside GBR tenting-screw & dome QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "assumed_screw_total_length_mm",
        "assumed_screw_shaft_radius_mm",
        "assumed_screw_head_radius_mm",
        "assumed_target_tenting_standoff_mm",
        "assumed_required_graft_thickness_mm",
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
        thresholds: Any,
        assumed_screw_total_length_mm: float,
        assumed_screw_shaft_radius_mm: float,
        assumed_screw_head_radius_mm: float,
        assumed_target_tenting_standoff_mm: float,
        assumed_required_graft_thickness_mm: float,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        if type(self) is not GbrTentingQCPreset:
            raise GbrTentingStepError("gbr_tenting_qc_preset: SUBCLASS_FORBIDDEN")
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "assumed_screw_total_length_mm", assumed_screw_total_length_mm)
        object.__setattr__(self, "assumed_screw_shaft_radius_mm", assumed_screw_shaft_radius_mm)
        object.__setattr__(self, "assumed_screw_head_radius_mm", assumed_screw_head_radius_mm)
        object.__setattr__(self, "assumed_target_tenting_standoff_mm", assumed_target_tenting_standoff_mm)
        object.__setattr__(self, "assumed_required_graft_thickness_mm", assumed_required_graft_thickness_mm)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("GbrTentingQCPreset is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("GbrTentingQCPreset is immutable")

    def _as_tuple(self) -> Tuple[Any, ...]:
        return (
            self.schema_version,
            self.preset_id,
            self.preset_source,
            self.thresholds,
            self.assumed_screw_total_length_mm,
            self.assumed_screw_shaft_radius_mm,
            self.assumed_screw_head_radius_mm,
            self.assumed_target_tenting_standoff_mm,
            self.assumed_required_graft_thickness_mm,
            self.disclaimer_vi,
            self.frame,
            self.units,
            self.evidence_tier,
            self.review_mode,
            self.requires_doctor_confirmation,
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not GbrTentingQCPreset:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        return (
            "GbrTentingQCPreset("
            f"schema_version={self.schema_version!r}, "
            f"preset_id={self.preset_id!r}, "
            f"preset_source={self.preset_source!r}, "
            f"frame={self.frame!r}, "
            f"units={self.units!r}, "
            f"evidence_tier={self.evidence_tier!r}, "
            f"review_mode={self.review_mode!r}, "
            f"requires_doctor_confirmation={self.requires_doctor_confirmation!r})"
        )


def _a216_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a216_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a216_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a216_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a216_reject_non_finite_constant(_token: str) -> Any:
    raise GbrTentingStepError("gbr_tenting_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a216_reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GbrTentingStepError("gbr_tenting_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a216_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    max_value: float,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise GbrTentingStepError("gbr_tenting_qc_preset: NUMERIC_OVERFLOW") from None
    if not _ISFINITE(fv):
        raise GbrTentingStepError("gbr_tenting_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a216_COPYSIGN(1.0, fv) < 0.0:
        raise GbrTentingStepError("gbr_tenting_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_value:
        raise GbrTentingStepError("gbr_tenting_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise GbrTentingStepError("gbr_tenting_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise GbrTentingStepError("gbr_tenting_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _clean_zero(fv)


def _a216_preset_exact_int(value: object, *, min_value: int, max_value: int) -> int:
    if type(value) is not int or value < min_value or value > max_value:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_INT_PARAMETER")
    return value


def _a216_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a216_MAX_DISCLAIMER_CHARS:
        raise GbrTentingStepError("gbr_tenting_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise GbrTentingStepError("gbr_tenting_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a216_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a216_PHI_F06_GUARD_ERROR:
        raise GbrTentingStepError("gbr_tenting_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _a216_is_macos_root_alias(path: _a216_Path) -> bool:
    return _a216_sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a216_assert_not_symlink_or_junction(cur: _a216_Path) -> None:
    if _a216_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise GbrTentingStepError("gbr_tenting_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a216_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise GbrTentingStepError("gbr_tenting_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a216_os.lstat(cur)
    except GbrTentingStepError:
        raise
    except OSError:
        raise GbrTentingStepError("gbr_tenting_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _a216_stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _a216_WINDOWS_SYMLINK_REPARSE_TAGS:
        raise GbrTentingStepError("gbr_tenting_qc_preset: SYMLINK_PATH_REJECTED")


def _a216_assert_no_symlink_chain(path: _a216_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a216_Path] = None
        for part in path.parts:
            cur = _a216_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a216_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a216_Path.cwd() / path
        except OSError:
            raise GbrTentingStepError("gbr_tenting_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a216_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a216_assert_not_symlink_or_junction(cur_abs)


def _a216_read_regular_preset_text(path: _a216_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with double TOCTOU guard."""
    _a216_assert_no_symlink_chain(path)
    try:
        lst = _a216_os.lstat(path)
    except OSError:
        raise GbrTentingStepError("gbr_tenting_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a216_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a216_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a216_stat.S_ISREG(lst.st_mode)
    ):
        raise GbrTentingStepError("gbr_tenting_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a216_MAX_PRESET_BYTES:
        raise GbrTentingStepError("gbr_tenting_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a216_os.lstat(resolved)
    except OSError:
        raise GbrTentingStepError("gbr_tenting_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a216_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a216_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a216_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise GbrTentingStepError("gbr_tenting_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a216_MAX_PRESET_BYTES:
        raise GbrTentingStepError("gbr_tenting_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a216_os.O_RDONLY | getattr(_a216_os, "O_NOFOLLOW", 0)
    try:
        fd = _a216_os.open(_a216_os.fspath(path), flags)
    except OSError:
        raise GbrTentingStepError("gbr_tenting_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a216_os.fstat(fd)
        if (
            not _a216_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a216_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
            or (rst.st_dev, rst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a216_os.read(fd, _a216_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a216_MAX_PRESET_BYTES:
                raise GbrTentingStepError("gbr_tenting_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except GbrTentingStepError:
        raise
    except OSError:
        raise GbrTentingStepError("gbr_tenting_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a216_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_UTF8") from None


def load_gbr_tenting_qc_preset(
    preset_path: Optional[_a216_Union[_a216_Path, str, _a216_os.PathLike]] = None,
) -> GbrTentingQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/gbr_tenting_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_GBR_TENTING_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise GbrTentingStepError("gbr_tenting_qc_preset: EMPTY_PRESET_PATH")
        path = _a216_Path(preset_path)
    elif isinstance(preset_path, _a216_os.PathLike):
        try:
            raw_fspath = _a216_os.fspath(preset_path)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise GbrTentingStepError("gbr_tenting_qc_preset: EMPTY_PRESET_PATH")
        path = _a216_Path(raw_fspath)
    else:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_PRESET_PATH")

    text = _a216_read_regular_preset_text(path)
    try:
        raw = _a216_JSON_LOADS(
            text,
            parse_constant=_a216_reject_non_finite_constant,
            object_pairs_hook=_a216_reject_duplicate_keys,
        )
    except GbrTentingStepError:
        raise
    except (_a216_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise GbrTentingStepError("gbr_tenting_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a216_PRESET_TOP_KEYS:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise GbrTentingStepError("gbr_tenting_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a216_is_valid_preset_token(preset_id):
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _VALIDATE_CLEAN_ID(preset_id, field_name="preset_id")
    except _a216_PHI_F06_GUARD_ERROR:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a216_ALLOWED_PRESET_SOURCES:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise GbrTentingStepError("gbr_tenting_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise GbrTentingStepError("gbr_tenting_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GbrTentingStepError("gbr_tenting_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GbrTentingStepError("gbr_tenting_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise GbrTentingStepError("gbr_tenting_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a216_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a216_PRESET_ASSUMPTIONS_KEYS:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    assumed_len = _a216_preset_exact_float(
        assumptions["assumed_screw_total_length_mm"], allow_zero=False, max_value=50.0
    )
    assumed_shaft_r = _a216_preset_exact_float(
        assumptions["assumed_screw_shaft_radius_mm"], allow_zero=False, max_value=10.0
    )
    assumed_head_r = _a216_preset_exact_float(
        assumptions["assumed_screw_head_radius_mm"], allow_zero=False, max_value=10.0
    )
    assumed_standoff = _a216_preset_exact_float(
        assumptions["assumed_target_tenting_standoff_mm"], allow_zero=True, max_value=50.0
    )
    assumed_graft_th = _a216_preset_exact_float(
        assumptions["assumed_required_graft_thickness_mm"], allow_zero=False, max_value=20.0
    )
    if assumed_shaft_r > assumed_head_r or not (0.0 <= assumed_standoff < assumed_len):
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVERTED_ASSUMPTION_BOUNDS")

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_PARAMETERS_SECTION")

    min_screws = _a216_preset_exact_int(params["min_tenting_screws"], min_value=1, max_value=_MAX_SCREWS)
    min_purchase = _a216_preset_exact_float(
        params["min_intraosseous_purchase_mm"], allow_zero=False, max_value=_MAX_DIMENSION_MM
    )
    max_overpen = _a216_preset_exact_float(
        params["max_apical_overpenetration_mm"], allow_zero=True, max_value=_MAX_DIMENSION_MM
    )
    min_dome = _a216_preset_exact_float(
        params["min_tenting_dome_height_mm"], allow_zero=True, max_value=_MAX_DIMENSION_MM
    )
    max_dome = _a216_preset_exact_float(
        params["max_tenting_dome_height_mm"], allow_zero=False, max_value=_MAX_DIMENSION_MM
    )
    min_obs_clr = _a216_preset_exact_float(
        params["min_obstacle_clearance_mm"], allow_zero=True, max_value=_MAX_DIMENSION_MM
    )
    min_isc_clr = _a216_preset_exact_float(
        params["min_inter_screw_clearance_mm"], allow_zero=True, max_value=_MAX_DIMENSION_MM
    )
    max_span = _a216_preset_exact_float(
        params["max_inter_screw_span_mm"], allow_zero=False, max_value=_MAX_DIMENSION_MM
    )
    if max_dome < min_dome:
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVERTED_PARAMETER_BOUNDS")

    try:
        thresholds = _THR_CLS(
            min_tenting_screws=min_screws,
            min_intraosseous_purchase_mm=min_purchase,
            max_apical_overpenetration_mm=max_overpen,
            min_tenting_dome_height_mm=min_dome,
            max_tenting_dome_height_mm=max_dome,
            min_obstacle_clearance_mm=min_obs_clr,
            min_inter_screw_clearance_mm=min_isc_clr,
            max_inter_screw_span_mm=max_span,
        )
    except (
        _QC_ERROR_CLS,
        _a216_PHI_F06_GUARD_ERROR,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
    ):
        raise GbrTentingStepError("gbr_tenting_qc_preset: INVALID_THRESHOLDS") from None

    return GbrTentingQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_screw_total_length_mm=assumed_len,
        assumed_screw_shaft_radius_mm=assumed_shaft_r,
        assumed_screw_head_radius_mm=assumed_head_r,
        assumed_target_tenting_standoff_mm=assumed_standoff,
        assumed_required_graft_thickness_mm=assumed_graft_th,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a216_coerce_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (no numpy dependency)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise GbrTentingStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a216_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise GbrTentingStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (ArithmeticError, TypeError, ValueError, RuntimeError):
        raise GbrTentingStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _ISFINITE(fv):
        raise GbrTentingStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _a216_coerce_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_ABS_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce tuple, list, or 1D (3,) non-bool ndarray into plain Python float 3-tuple."""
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
            raise GbrTentingStepError(f"{code_prefix}: INVALID_VEC3")
        try:
            raw_seq = value.tolist()  # type: ignore[union-attr]
        except (ValueError, TypeError, ArithmeticError, LookupError, AttributeError, RuntimeError):
            raise GbrTentingStepError(f"{code_prefix}: INVALID_VEC3") from None
        if type(raw_seq) is not list:
            raise GbrTentingStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise GbrTentingStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise GbrTentingStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a216_coerce_float(raw_seq[0], code_prefix),
        _a216_coerce_float(raw_seq[1], code_prefix),
        _a216_coerce_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise GbrTentingStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a216_normalize_dir(vec: Tuple[float, float, float], code_prefix: str) -> Tuple[float, float, float]:
    """Scale-safe unit direction vector immune to 1e200 overflow and 1e-300 underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale == 0.0:
        raise GbrTentingStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    sn = _HYPOT(sx, sy, sz)
    if not _ISFINITE(sn) or sn <= 0.0:
        raise GbrTentingStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = _clean_zero(sx / sn), _clean_zero(sy / sn), _clean_zero(sz / sn)
    nrm2 = _HYPOT(ux, uy, uz)
    if not _ISFINITE(nrm2) or nrm2 <= 0.0:
        raise GbrTentingStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (_clean_zero(ux / nrm2), _clean_zero(uy / nrm2), _clean_zero(uz / nrm2))


def _a216_coerce_ordered_items(raw: object, label: str, max_items: int) -> List[Any]:
    if raw is None or isinstance(
        raw, (bool, str, bytes, bytearray, memoryview, _a216_Mapping, set, frozenset)
    ):
        raise GbrTentingStepError(f"{label}: EXPECTED_ORDERED_SEQUENCE")
    vtype = type(raw)
    if vtype.__module__ == "numpy" and vtype.__name__ == "ndarray" and getattr(raw, "ndim", None) == 0:
        raise GbrTentingStepError(f"{label}: EXPECTED_ORDERED_SEQUENCE")
    if not isinstance(raw, _a216_Iterable):
        raise GbrTentingStepError(f"{label}: EXPECTED_ORDERED_SEQUENCE")
    items: List[Any] = []
    try:
        for item in raw:
            if len(items) >= max_items:
                raise GbrTentingStepError(f"{label}: EXCEEDS_MAX_ITEMS")
            items.append(item)
    except GbrTentingStepError:
        raise
    except (ValueError, TypeError, ArithmeticError, LookupError, AttributeError, RuntimeError):
        raise GbrTentingStepError(f"{label}: ITERATION_FAILED") from None
    return items


def _a216_coerce_screws(
    screws: Sequence[Any],
    preset: GbrTentingQCPreset,
) -> Tuple[Tuple[Any, ...], bool]:
    raw_items = _a216_coerce_ordered_items(screws, "screws", _MAX_SCREWS)
    specs: List[Any] = []
    screw_ids: List[str] = []
    screw_dims_assumed = False

    for item in raw_items:
        if type(item) is _SCREW_SPEC_CLS:
            try:
                sd = _SCREW_SPEC_CLS.validate(item)
            except (
                _QC_ERROR_CLS,
                _a216_PHI_F06_GUARD_ERROR,
                ValueError,
                TypeError,
                ArithmeticError,
                LookupError,
                AttributeError,
                RuntimeError,
            ):
                raise GbrTentingStepError("screws: INVALID_SCREW_SPEC") from None
            specs.append(item)
            screw_ids.append(sd["screw_id"])
            continue

        if not _plain_string_dict(item):
            raise GbrTentingStepError("screws: EXPECTED_TENTING_SCREW_SPEC_OR_PLAIN_DICT")
        keys = set(item.keys())
        if not _a216_SCREW_REQUIRED_KEYS.issubset(keys) or not keys.issubset(_a216_SCREW_ALLOWED_KEYS):
            raise GbrTentingStepError("screws: INVALID_SCREW_DICT_KEYS")

        try:
            sid = _VALIDATE_CLEAN_ID(
                item["screw_id"],
                field_name="screw_id",
                ascii_only=False,
                max_len=128,
                allow_iso_utc=False,
            )
        except _a216_PHI_F06_GUARD_ERROR:
            raise GbrTentingStepError("screws: INVALID_SCREW_ID") from None

        hc = _a216_coerce_vec3(item["head_center_lps"], "screws.head_center_lps", max_abs=_MAX_ABS_COORD_MM)
        ax_raw = _a216_coerce_vec3(item["axis_head_to_tip_lps"], "screws.axis_head_to_tip_lps", max_abs=None)
        u_ax = _a216_normalize_dir(ax_raw, "screws.axis_head_to_tip_lps")

        if "total_length_mm" in item:
            tlen = _a216_coerce_float(item["total_length_mm"], "screws.total_length_mm")
        else:
            tlen = preset.assumed_screw_total_length_mm
            screw_dims_assumed = True

        if "shaft_radius_mm" in item:
            srad = _a216_coerce_float(item["shaft_radius_mm"], "screws.shaft_radius_mm")
        else:
            srad = preset.assumed_screw_shaft_radius_mm
            screw_dims_assumed = True

        if "head_radius_mm" in item:
            hrad = _a216_coerce_float(item["head_radius_mm"], "screws.head_radius_mm")
        else:
            hrad = preset.assumed_screw_head_radius_mm
            screw_dims_assumed = True

        if "target_tenting_standoff_mm" in item:
            t_st = _a216_coerce_float(item["target_tenting_standoff_mm"], "screws.target_tenting_standoff_mm")
        else:
            t_st = preset.assumed_target_tenting_standoff_mm
            screw_dims_assumed = True

        try:
            spec = _SCREW_SPEC_CLS(
                screw_id=sid,
                head_center_lps=hc,
                axis_head_to_tip_lps=u_ax,
                total_length_mm=tlen,
                shaft_radius_mm=srad,
                head_radius_mm=hrad,
                target_tenting_standoff_mm=t_st,
            )
        except (
            _QC_ERROR_CLS,
            _a216_PHI_F06_GUARD_ERROR,
            ValueError,
            TypeError,
            ArithmeticError,
            LookupError,
            AttributeError,
            RuntimeError,
        ):
            raise GbrTentingStepError("screws: INVALID_SCREW_SPEC") from None
        specs.append(spec)
        screw_ids.append(sid)

    _check_unique_unicode(screw_ids, "screws")
    return tuple(specs), screw_dims_assumed


def _a216_coerce_defect_targets(
    defect_targets: Optional[Sequence[Any]],
    preset: GbrTentingQCPreset,
) -> Tuple[Tuple[Any, ...], bool, bool]:
    if defect_targets is None:
        return (), True, False
    raw_items = _a216_coerce_ordered_items(defect_targets, "defect_targets", _MAX_TARGETS)
    if len(raw_items) == 0:
        return (), True, False

    specs: List[Any] = []
    target_ids: List[str] = []
    graft_thickness_assumed = False

    for item in raw_items:
        if type(item) is _DEFECT_SPEC_CLS:
            try:
                dtd = _DEFECT_SPEC_CLS.validate(item)
            except (
                _QC_ERROR_CLS,
                _a216_PHI_F06_GUARD_ERROR,
                ValueError,
                TypeError,
                ArithmeticError,
                LookupError,
                AttributeError,
                RuntimeError,
            ):
                raise GbrTentingStepError("defect_targets: INVALID_DEFECT_TARGET_SPEC") from None
            specs.append(item)
            target_ids.append(dtd["target_id"])
            continue

        if not _plain_string_dict(item):
            raise GbrTentingStepError("defect_targets: EXPECTED_DEFECT_TARGET_SPEC_OR_PLAIN_DICT")
        keys = set(item.keys())
        if not _a216_TARGET_REQUIRED_KEYS.issubset(keys) or not keys.issubset(_a216_TARGET_ALLOWED_KEYS):
            raise GbrTentingStepError("defect_targets: INVALID_DEFECT_TARGET_DICT_KEYS")

        try:
            tid = _VALIDATE_CLEAN_ID(
                item["target_id"],
                field_name="target_id",
                ascii_only=False,
                max_len=128,
                allow_iso_utc=False,
            )
        except _a216_PHI_F06_GUARD_ERROR:
            raise GbrTentingStepError("defect_targets: INVALID_DEFECT_TARGET_ID") from None

        pt = _a216_coerce_vec3(
            item["defect_point_lps"], "defect_targets.defect_point_lps", max_abs=_MAX_ABS_COORD_MM
        )
        if "required_graft_thickness_mm" in item:
            req_t = _a216_coerce_float(
                item["required_graft_thickness_mm"], "defect_targets.required_graft_thickness_mm"
            )
        else:
            req_t = preset.assumed_required_graft_thickness_mm
            graft_thickness_assumed = True

        try:
            spec = _DEFECT_SPEC_CLS(
                target_id=tid,
                defect_point_lps=pt,
                required_graft_thickness_mm=req_t,
            )
        except (
            _QC_ERROR_CLS,
            _a216_PHI_F06_GUARD_ERROR,
            ValueError,
            TypeError,
            ArithmeticError,
            LookupError,
            AttributeError,
            RuntimeError,
        ):
            raise GbrTentingStepError("defect_targets: INVALID_DEFECT_TARGET_SPEC") from None
        specs.append(spec)
        target_ids.append(tid)

    _check_unique_unicode(target_ids, "defect_targets")
    return tuple(specs), False, graft_thickness_assumed


def _a216_coerce_planned_implants(
    planned_implants: Optional[Sequence[Any]],
) -> Tuple[Any, ...]:
    if planned_implants is None:
        return ()
    raw_items = _a216_coerce_ordered_items(planned_implants, "planned_implants", _MAX_OBSTACLES)
    out: List[Any] = []

    for idx, entry in enumerate(raw_items, start=1):
        if type(entry) in (tuple, list):
            if len(entry) != 2:
                raise GbrTentingStepError("planned_implants: INVALID_IMPLANT_ENTRY")
            raw_id, pose = entry[0], entry[1]
            if type(raw_id) is int:
                if raw_id not in _a216_VALID_PERMANENT_FDI:
                    raise GbrTentingStepError("planned_implants: INVALID_IMPLANT_ID")
                obs_id = f"IMPLANT-FDI-{raw_id}"
            elif type(raw_id) is str:
                try:
                    obs_id = _VALIDATE_CLEAN_ID(
                        raw_id,
                        field_name="planned_implant_id",
                        ascii_only=False,
                        max_len=128,
                        allow_iso_utc=False,
                    )
                except _a216_PHI_F06_GUARD_ERROR:
                    raise GbrTentingStepError("planned_implants: INVALID_IMPLANT_ID") from None
            else:
                raise GbrTentingStepError("planned_implants: INVALID_IMPLANT_ID")
        else:
            if entry is None or isinstance(
                entry, (bool, int, float, str, bytes, bytearray, memoryview, _a216_Mapping, set, frozenset)
            ):
                raise GbrTentingStepError("planned_implants: INVALID_IMPLANT_ENTRY")
            obs_id = f"IMPLANT-{idx}"
            pose = entry

        if pose is None or isinstance(
            pose,
            (bool, int, float, str, bytes, bytearray, memoryview, _a216_Mapping, list, tuple, set, frozenset),
        ):
            raise GbrTentingStepError("planned_implants: INVALID_IMPLANT_POSE")

        try:
            raw_plat = pose.platform_lps
            raw_axis = pose.axis_lps
            raw_diam = pose.diameter_mm
            raw_len = pose.length_mm
        except (ValueError, TypeError, ArithmeticError, LookupError, AttributeError, RuntimeError):
            raise GbrTentingStepError("planned_implants: INVALID_IMPLANT_POSE") from None

        plat = _a216_coerce_vec3(raw_plat, "planned_implants.platform_lps", max_abs=_MAX_ABS_COORD_MM)
        ax_vec = _a216_coerce_vec3(raw_axis, "planned_implants.axis_lps", max_abs=None)
        # EditPose.axis_lps runs platform -> apex; DO NOT NEGATE for GBR planned-implant polyline.
        u_ax = _a216_normalize_dir(ax_vec, "planned_implants.axis_lps")
        diam = _a216_coerce_float(raw_diam, "planned_implants.diameter_mm")
        length = _a216_coerce_float(raw_len, "planned_implants.length_mm")
        if not (0.0 < diam <= _MAX_DIMENSION_MM):
            raise GbrTentingStepError("planned_implants.diameter_mm: OUT_OF_RANGE")
        if not (_MIN_POLYLINE_SEG_MM < length <= _MAX_DIMENSION_MM):
            raise GbrTentingStepError("planned_implants.length_mm: OUT_OF_RANGE")

        apex = (
            _clean_zero(plat[0] + length * u_ax[0]),
            _clean_zero(plat[1] + length * u_ax[1]),
            _clean_zero(plat[2] + length * u_ax[2]),
        )
        if not all(_ISFINITE(c) and abs(c) <= _MAX_ABS_COORD_MM for c in apex):
            raise GbrTentingStepError("planned_implants: APEX_OUT_OF_RANGE")

        safety_radius = _clean_zero(0.5 * diam)
        try:
            ob_spec = _OBSTACLE_SPEC_CLS(
                obstacle_id=obs_id,
                obstacle_kind="planned_implant",
                points_lps=(plat, apex),
                safety_radius_mm=safety_radius,
            )
        except (
            _QC_ERROR_CLS,
            _a216_PHI_F06_GUARD_ERROR,
            ValueError,
            TypeError,
            ArithmeticError,
            LookupError,
            AttributeError,
            RuntimeError,
        ):
            raise GbrTentingStepError("planned_implants: INVALID_OBSTACLE_SPEC") from None
        out.append(ob_spec)

    return tuple(out)


def _a216_coerce_anatomical_obstacles(
    anatomical_obstacles: Optional[Sequence[Any]],
) -> Tuple[Any, ...]:
    if anatomical_obstacles is None:
        return ()
    raw_items = _a216_coerce_ordered_items(anatomical_obstacles, "anatomical_obstacles", _MAX_OBSTACLES)
    out: List[Any] = []
    for item in raw_items:
        if type(item) is not _OBSTACLE_SPEC_CLS:
            raise GbrTentingStepError("anatomical_obstacles: EXPECTED_GBR_OBSTACLE_POLYLINE_SPEC")
        try:
            _OBSTACLE_SPEC_CLS.validate(item)
        except (
            _QC_ERROR_CLS,
            _a216_PHI_F06_GUARD_ERROR,
            ValueError,
            TypeError,
            ArithmeticError,
            LookupError,
            AttributeError,
            RuntimeError,
        ):
            raise GbrTentingStepError("anatomical_obstacles: INVALID_OBSTACLE_SPEC") from None
        out.append(item)
    return tuple(out)


def evaluate_chairside_gbr_tenting_qc(
    screws: Sequence[Any],
    bone_vertices_lps: Any,
    bone_faces: Any,
    *,
    defect_targets: Optional[Sequence[Any]] = None,
    planned_implants: Optional[Sequence[Any]] = None,
    anatomical_obstacles: Optional[Sequence[Any]] = None,
    preset_path: Optional[_a216_Union[_a216_Path, str, _a216_os.PathLike]] = None,
    case_tag: str = "step4_gbr_tenting_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-147 GBR tenting-screw & membrane dome QC.

    - Strict anti-forgery inputs: screws must be exact ``TentingScrewSpec`` or plain ``dict``;
      defect targets must be exact ``DefectCoverageTargetSpec`` or plain ``dict``; anatomical
      obstacles must be exact ``GbrObstaclePolylineSpec``.
    - Planned implant poses (``EditPose`` or ``(raw_id, pose)``) are converted to
      ``planned_implant`` polylines along ``platform + length * axis_lps`` (no negation) with
      ``safety_radius_mm = 0.5 * diameter_mm`` and deterministic IDs ``IMPLANT-{k}``.
    - Rule 5 (No Forged PASS): omitted screw catalog dimensions, unspecified defect targets,
      assumed required graft thickness, or missing non-implant anatomical obstacles downgrade
      an upstream ``PASS`` to ``UNKNOWN`` while preserving any upstream ``FAIL``.
    - Never mutates ``review_graph`` and fails closed with static zero-echo errors.
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(
            case_tag,
            field_name="case_tag",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except _a216_PHI_F06_GUARD_ERROR:
        raise GbrTentingStepError("case_tag: INVALID_CASE_TAG") from None

    preset = load_gbr_tenting_qc_preset(preset_path)

    screw_specs, screw_dims_assumed = _a216_coerce_screws(screws, preset)
    target_specs, targets_unspecified, graft_thickness_assumed = _a216_coerce_defect_targets(
        defect_targets, preset
    )
    planned_obstacle_specs = _a216_coerce_planned_implants(planned_implants)
    anat_obstacle_specs = _a216_coerce_anatomical_obstacles(anatomical_obstacles)

    merged_obstacles = planned_obstacle_specs + anat_obstacle_specs
    if len(merged_obstacles) > _MAX_OBSTACLES:
        raise GbrTentingStepError("obstacles: EXCEEDS_MAX_ITEMS")
    _check_unique_unicode([ob.obstacle_id for ob in merged_obstacles], "obstacles")

    has_non_implant_anat = any(ob.obstacle_kind != "planned_implant" for ob in merged_obstacles)
    anatomical_obstacles_unspecified = not has_non_implant_anat

    try:
        qc = _a216_EVAL_QC(
            screw_specs,
            bone_vertices_lps=bone_vertices_lps,
            bone_faces=bone_faces,
            defect_targets=target_specs,
            obstacles=merged_obstacles,
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except (
        _QC_ERROR_CLS,
        _a216_PHI_F06_GUARD_ERROR,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
    ):
        raise GbrTentingStepError("gbr_tenting_qc: EVALUATION_FAILED") from None

    try:
        diag = _a216_DIAGNOSTICS_FN(
            qc,
            case_tag=clean_case_tag,
            review_graph=review_graph,
            bone_vertices_lps=bone_vertices_lps,
            bone_faces=bone_faces,
        )
    except GbrTentingStepError:
        raise
    except (
        _QC_ERROR_CLS,
        _a216_PHI_F06_GUARD_ERROR,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
    ):
        raise GbrTentingStepError("gbr_tenting_qc: DIAGNOSTICS_FAILED") from None

    adapter_list: List[str] = []
    if screw_dims_assumed:
        adapter_list.append("SCREW_CATALOG_DIMENSIONS_ASSUMED")
    if targets_unspecified:
        adapter_list.append("DEFECT_TARGETS_UNSPECIFIED")
    if graft_thickness_assumed:
        adapter_list.append("DEFECT_GRAFT_THICKNESS_ASSUMED")
    if anatomical_obstacles_unspecified:
        adapter_list.append("ANATOMICAL_OBSTACLES_UNSPECIFIED")
    adapter_reasons: Tuple[str, ...] = tuple(adapter_list)

    upstream_status: str = diag["status"]
    upstream_reasons: Tuple[str, ...] = tuple(diag["failure_reasons"])
    if upstream_status == "FAIL":
        effective_status = "FAIL"
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
    else:
        effective_status = "PASS"
    effective_passed = effective_status == "PASS"
    failure_reasons: Tuple[str, ...] = tuple(dict.fromkeys(upstream_reasons + adapter_reasons))

    return {
        "qc": qc,
        "diagnostics": diag,
        "status": effective_status,
        "effective_status": effective_status,
        "upstream_status": upstream_status,
        "passed": effective_passed,
        "failure_reasons": failure_reasons,
        "upstream_reasons": upstream_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "frame": "CBCT_LPS",
        "units": "mm",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "n_screws": len(screw_specs),
        "n_defect_targets": len(target_specs),
        "n_planned_implants": len(planned_obstacle_specs),
        "n_anatomical_obstacles": len(anat_obstacle_specs),
        "n_obstacles": len(merged_obstacles),
        "screw_catalog_dimensions_assumed": screw_dims_assumed,
        "defect_targets_unspecified": targets_unspecified,
        "defect_graft_thickness_assumed": graft_thickness_assumed,
        "anatomical_obstacles_unspecified": anatomical_obstacles_unspecified,
        "screw_metrics_assumed": screw_dims_assumed,
        "defect_margin_assumed": (screw_dims_assumed or graft_thickness_assumed),
        "obstacle_clearance_assumed": (screw_dims_assumed or anatomical_obstacles_unspecified),
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a216_display_reasons(reasons: Sequence[str]) -> Tuple[str, ...]:
    return tuple(_a216_REASON_DISPLAY[r] for r in reasons)


def format_gbr_tenting_qc_status(
    bundle: Optional[_a216_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for GBR tenting-screw & dome QC.

    - Independently re-verifies diagnostics consistency, Rule-5 downgrade flags, and
      assumption-derived metric tags before formatting.
    - Maps upstream reason codes through closed ``_a216_REASON_DISPLAY`` for F06-clean
      prose (keeping raw codes intact in ``bundle``).
    - Preserves verified ``FAIL`` via static ``_a216_FAIL_QC_STATUS`` if the display F06
      gate ever trips, and fails closed to ``_a216_UNKNOWN_QC_STATUS`` on tamper or error.
    - Never echoes ``bone_mesh_sha256``, forward/back slashes, or micro symbols.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a216_Mapping):
        return _a216_UNKNOWN_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    bundle_status = bundle.get("status")
    bundle_effective_status = bundle.get("effective_status")
    bundle_upstream_status = bundle.get("upstream_status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_upstream_reasons = bundle.get("upstream_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    screw_dims_assumed = bundle.get("screw_catalog_dimensions_assumed")
    targets_unspecified = bundle.get("defect_targets_unspecified")
    graft_thickness_assumed = bundle.get("defect_graft_thickness_assumed")
    anat_unspecified = bundle.get("anatomical_obstacles_unspecified")
    screw_metrics_assumed = bundle.get("screw_metrics_assumed")
    defect_margin_assumed = bundle.get("defect_margin_assumed")
    obs_clearance_assumed = bundle.get("obstacle_clearance_assumed")
    n_screws = bundle.get("n_screws")
    n_targets = bundle.get("n_defect_targets")
    n_planned = bundle.get("n_planned_implants")
    n_anat = bundle.get("n_anatomical_obstacles")
    n_obs = bundle.get("n_obstacles")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _a216_ALLOWED_PRESET_SOURCES
        or type(bundle.get("frame")) is not str
        or bundle.get("frame") != "CBCT_LPS"
        or type(bundle.get("units")) is not str
        or bundle.get("units") != "mm"
        or type(bundle.get("evidence_tier")) is not str
        or bundle.get("evidence_tier") != "ESTIMATED"
        or type(bundle.get("review_mode")) is not str
        or bundle.get("review_mode") != "draft_ai"
        or bundle.get("requires_doctor_confirmation") is not True
        or type(bundle_status) is not str
        or type(bundle_effective_status) is not str
        or type(bundle_upstream_status) is not str
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_upstream_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
        or type(screw_dims_assumed) is not bool
        or type(targets_unspecified) is not bool
        or type(graft_thickness_assumed) is not bool
        or type(anat_unspecified) is not bool
        or type(screw_metrics_assumed) is not bool
        or type(defect_margin_assumed) is not bool
        or type(obs_clearance_assumed) is not bool
        or type(n_screws) is not int
        or type(n_targets) is not int
        or type(n_planned) is not int
        or type(n_anat) is not int
        or type(n_obs) is not int
        or n_screws < 0
        or n_screws > _MAX_SCREWS
        or n_targets < 0
        or n_targets > _MAX_TARGETS
        or n_planned < 0
        or n_anat < 0
        or n_obs < 0
        or n_obs > _MAX_OBSTACLES
        or n_planned + n_anat != n_obs
    ):
        return _a216_UNKNOWN_QC_STATUS

    # Cross-check X-4 assumption-derived metric tags.
    if (
        screw_metrics_assumed is not screw_dims_assumed
        or defect_margin_assumed is not (screw_dims_assumed or graft_thickness_assumed)
        or obs_clearance_assumed is not (screw_dims_assumed or anat_unspecified)
    ):
        return _a216_UNKNOWN_QC_STATUS

    try:
        _a216_validate_preset_disclaimer(disclaimer_vi)
    except GbrTentingStepError:
        return _a216_UNKNOWN_QC_STATUS

    # Re-verify diagnostics contract metadata.
    if (
        diag.get("diagnostics_kind") != "gbr_tenting_screw_and_membrane_space_qc"
        or diag.get("frame") != "CBCT_LPS"
        or diag.get("units") != "mm"
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
    ):
        return _a216_UNKNOWN_QC_STATUS

    diag_status = diag.get("status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("failure_reasons")
    mesh_topo_ok = diag.get("mesh_topology_valid")
    if (
        type(diag_status) is not str
        or diag_status not in _ALLOWED_STATUSES
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or type(mesh_topo_ok) is not bool
        or not isinstance(diag_reasons, (list, tuple))
        or any(type(r) is not str or r not in _ALLOWED_REASONS for r in diag_reasons)
    ):
        return _a216_UNKNOWN_QC_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (diag_status == "FAIL" and len(diag_reasons) == 0):
        return _a216_UNKNOWN_QC_STATUS

    if (
        diag.get("n_screws") != n_screws
        or diag.get("n_defect_targets") != n_targets
        or diag.get("n_obstacles") != n_obs
    ):
        return _a216_UNKNOWN_QC_STATUS

    if targets_unspecified is not (n_targets == 0):
        return _a216_UNKNOWN_QC_STATUS
    if targets_unspecified and graft_thickness_assumed:
        return _a216_UNKNOWN_QC_STATUS

    diag_obs = diag.get("obstacles")
    if type(diag_obs) is not list or len(diag_obs) != n_obs:
        return _a216_UNKNOWN_QC_STATUS
    has_non_implant_anat = False
    for ob in diag_obs:
        if type(ob) is not dict:
            return _a216_UNKNOWN_QC_STATUS
        okind = ob.get("obstacle_kind")
        if type(okind) is not str or okind not in _ALLOWED_OBSTACLE_KINDS:
            return _a216_UNKNOWN_QC_STATUS
        if okind != "planned_implant":
            has_non_implant_anat = True
    if anat_unspecified is not (not has_non_implant_anat):
        return _a216_UNKNOWN_QC_STATUS

    # Independently recompute expected Rule-5 adapter reasons and effective verdict.
    exp_adapter_list: List[str] = []
    if screw_dims_assumed:
        exp_adapter_list.append("SCREW_CATALOG_DIMENSIONS_ASSUMED")
    if targets_unspecified:
        exp_adapter_list.append("DEFECT_TARGETS_UNSPECIFIED")
    if graft_thickness_assumed:
        exp_adapter_list.append("DEFECT_GRAFT_THICKNESS_ASSUMED")
    if anat_unspecified:
        exp_adapter_list.append("ANATOMICAL_OBSTACLES_UNSPECIFIED")
    expected_adapter_reasons = tuple(exp_adapter_list)
    expected_upstream_reasons = tuple(diag_reasons)
    if diag_status == "FAIL":
        expected_status = "FAIL"
    elif len(expected_adapter_reasons) > 0:
        expected_status = "UNKNOWN"
    else:
        expected_status = "PASS"
    expected_passed = expected_status == "PASS"
    expected_reasons = tuple(dict.fromkeys(expected_upstream_reasons + expected_adapter_reasons))

    if (
        bundle_upstream_status != diag_status
        or bundle_status != expected_status
        or bundle_effective_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_upstream_reasons) != expected_upstream_reasons
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
        or tuple(bundle_reasons) != expected_reasons
    ):
        return _a216_UNKNOWN_QC_STATUS

    metrics = diag.get("metrics")
    if type(metrics) is not dict:
        return _a216_UNKNOWN_QC_STATUS
    for mk in _a216_ALL_METRIC_KEYS:
        if mk not in metrics:
            return _a216_UNKNOWN_QC_STATUS
        mv = metrics[mk]
        if not mesh_topo_ok:
            if mv is not None:
                return _a216_UNKNOWN_QC_STATUS
        elif mv is not None:
            if type(mv) is not float or not _ISFINITE(mv) or abs(mv) > _MAX_DIMENSION_MM:
                return _a216_UNKNOWN_QC_STATUS
            if mk in _a216_NON_NEG_METRIC_KEYS and mv < 0.0:
                return _a216_UNKNOWN_QC_STATUS

    # Tamper verification PASSED from here onward.
    display_all_reasons = _a216_display_reasons(expected_reasons)
    display_adapter_reasons = _a216_display_reasons(expected_adapter_reasons)

    if expected_status == "PASS":
        status_prefix = "PASS"
    elif expected_status == "FAIL":
        status_prefix = f"FAIL ({', '.join(display_all_reasons)})"
    else:
        status_prefix = f"UNKNOWN ({', '.join(display_all_reasons)})"

    line1 = (
        f"{status_prefix} · QC vít chống sập màng GBR (tenting) · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    if not mesh_topo_ok:
        line2 = (
            f"Vít: {n_screws} · Lưới xương không hợp lệ (MESH_TOPOLOGY_INVALID): "
            "chưa thể đo độ lưu xương và vòm nâng"
        )
    else:
        min_pur = metrics["min_intraosseous_purchase_mm"]
        max_ovp = metrics["max_apical_overpenetration_mm"]
        min_st = metrics["min_tenting_standoff_mm"]
        max_st = metrics["max_tenting_standoff_mm"]
        max_span = metrics["max_inter_screw_span_mm"]
        min_obs = metrics["min_obstacle_clearance_mm"]
        min_dt_th = metrics["min_defect_graft_thickness_mm"]
        min_dt_mar = metrics["min_defect_thickness_margin_mm"]

        assumed_suffix = " (giả định)" if screw_metrics_assumed else ""
        pur_phrase = "chưa đo" if min_pur is None else f"{min_pur:.2f} mm{assumed_suffix}"
        ovp_phrase = "chưa đo" if max_ovp is None else f"{max_ovp:.2f} mm{assumed_suffix}"
        if min_st is None or max_st is None:
            st_phrase = "chưa đo"
        else:
            st_phrase = f"{min_st:.2f}-{max_st:.2f} mm{assumed_suffix}"
        span_phrase = "chưa đo" if max_span is None else f"{max_span:.2f} mm"

        if anat_unspecified:
            if min_obs is None:
                obs_phrase = "chưa đo giải phẫu lân cận"
            else:
                obs_phrase = f"{min_obs:.2f} mm (chỉ implant dự kiến, giả định)"
        elif min_obs is None:
            obs_phrase = "chưa đo"
        else:
            obs_phrase = f"{min_obs:.2f} mm{assumed_suffix}"

        if targets_unspecified:
            graft_phrase = "chưa đo"
        elif min_dt_th is None or min_dt_mar is None:
            graft_phrase = "chưa phủ kín"
        else:
            mar_text = (
                f"dư {min_dt_mar:.2f} mm"
                if min_dt_mar >= 0.0
                else f"thiếu {abs(min_dt_mar):.2f} mm"
            )
            if defect_margin_assumed:
                graft_phrase = f"{min_dt_th:.2f} mm ({mar_text}, giả định)"
            else:
                graft_phrase = f"{min_dt_th:.2f} mm ({mar_text})"

        line2 = (
            f"Vít: {n_screws} · Độ lưu xương nhỏ nhất: {pur_phrase} · "
            f"Xuyên chóp lớn nhất: {ovp_phrase} · Vòm nâng: {st_phrase} · "
            f"Nhịp liên vít: {span_phrase} · Khoảng cách vật cản: {obs_phrase} · "
            f"Bề dày ghép: {graft_phrase}"
        )

    assumed_notes: List[str] = []
    if screw_dims_assumed:
        assumed_notes.append("kích thước vít lấy từ preset")
    if targets_unspecified:
        assumed_notes.append("chưa khai báo điểm khuyết hổng")
    if graft_thickness_assumed:
        assumed_notes.append("bề dày ghép yêu cầu lấy từ preset")
    if anat_unspecified:
        assumed_notes.append("chưa khai báo cấu trúc giải phẫu lân cận")

    if expected_status == "FAIL":
        if display_adapter_reasons:
            line3 = (
                f"FAIL tính trên giá trị giả định ({', '.join(display_adapter_reasons)}): "
                f"{', '.join(assumed_notes)} — cần bác sĩ xác nhận."
            )
        else:
            line3 = (
                "Thông số vít, điểm khuyết hổng và cấu trúc giải phẫu lân cận đã khai báo tường minh "
                "(FAIL theo ngưỡng ESTIMATED) — cần bác sĩ xác nhận."
            )
    elif expected_status == "UNKNOWN":
        line3 = (
            f"Giả định chưa xác minh ({', '.join(display_adapter_reasons)}): "
            f"{', '.join(assumed_notes)} — không thể đạt PASS, cần bác sĩ xác nhận."
        )
    else:
        line3 = (
            "Thông số vít, điểm khuyết hổng và cấu trúc giải phẫu lân cận đã khai báo tường minh "
            "(ngưỡng vẫn là ESTIMATED) — cần bác sĩ xác nhận."
        )

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a216_FAIL_QC_STATUS if expected_status == "FAIL" else _a216_UNKNOWN_QC_STATUS
        try:
            _VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a216_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a216_PHI_F06_GUARD_ERROR:
            return _a216_FAIL_QC_STATUS if expected_status == "FAIL" else _a216_UNKNOWN_QC_STATUS

    return "\n".join(lines)
