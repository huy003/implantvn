"""V2-160 (BSP-M6-14): Chairside 3D Slicer logic wrapper for full-arch surgical guide
soft-tissue frenum relief, mental-foramen flange clearance & posterior palatal
vibrating-line extension QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Security & governance invariants:
- Strictly read-only: NEVER mutates ``ReviewGraph`` (no transitions, versions, or log entries).
- Monkeypatch-proof: captures private class, stdlib, and ``ivn.phi_f06_guard`` bindings at
  module load and independently cross-verifies every dataclass ``__dict__``, exact runtime
  type, 3D isoperimetric bound, per-structure clearance/margin/impinged consistency, NFC/NFD/
  NFKC duplicate IDs (both ``case_id`` across ``qc_results`` and ``relief_id`` inside each
  QC), unit normal, governance flags, closed failure reasons, and verdict directly from
  validated raw dicts (survives monkeypatching ``.validate()``, ``ivn.phi_f06_guard.*``, and
  ``json.dumps``).
- Reuses canonical ``ivn.phi_f06_guard`` directly (zero duplicated regexes) with strict
  zero-echo failure semantics and ``allow_nan=False`` JSON serialization.
- Pure Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
import unicodedata as _unicodedata_mod
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ivn.frenum_palatal_extension_qc import (
    ALLOWED_ANATOMY_KINDS as _ALLOWED_KINDS_SRC,
    FRENUM_PALATAL_ALLOWED_FAILURE_REASONS as _ALLOWED_REASONS_SRC,
    FRENUM_PALATAL_ALLOWED_STATUSES as _ALLOWED_STATUSES_SRC,
    FrenumPalatalExtensionQC as _QC_CLS,
    FrenumPalatalExtensionQCError as _QC_ERROR_CLS,
    FrenumPalatalThresholds as _THR_CLS,
    ReliefClearanceMeasurement as _MEAS_CLS,
)
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED_SRC,
    Artifact as _ARTIFACT_CLS,
    ReviewGraph as _REVIEW_GRAPH_CLS,
    _FORBIDDEN_ID_CATS as _REVIEW_FORBIDDEN_ID_CATS_SRC,
    _NEW_VERSION_STATES as _REVIEW_NEW_VERSION_STATES,
    _REQUIRED_CREATE_EVENT_KEYS as _REVIEW_REQ_CREATE_EV_KEYS_SRC,
    _REQUIRED_EVENT_KEYS as _REVIEW_REQ_EV_KEYS_SRC,
    _REQUIRED_LOG_KEYS as _REVIEW_REQ_LOG_KEYS_SRC,
    _RESERVED_NOTE_RE as _REVIEW_RESERVED_NOTE_RE,
    _parse_tz_timestamp as _REVIEW_PARSE_TZ_TS,
    is_ai_actor as _REVIEW_IS_AI_ACTOR,
)

__all__ = [
    "FrenumPalatalExtensionStepError",
    "frenum_palatal_extension_diagnostics",
]

# Private immutable bindings captured at import time for monkeypatch resilience.
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_ISCLOSE = _math_mod.isclose
_LOG = _math_mod.log
_LOG1P = _math_mod.log1p
_PI = _math_mod.pi
_UNIDATA_NORM = _unicodedata_mod.normalize
_UNIDATA_CAT = _unicodedata_mod.category

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_DICOM_GEOM_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)

_REVIEW_TRANSITIONS = {old: frozenset(new) for old, new in _REVIEW_ALLOWED_SRC.items()}
_REVIEW_ALLOWED_STATES = frozenset(_REVIEW_TRANSITIONS)
_REVIEW_OPS = frozenset({"create", "transition", "new_version", "cascade_superseded", "manual"})
_REVIEW_FORBIDDEN_ID_CATS: FrozenSet[str] = frozenset(_REVIEW_FORBIDDEN_ID_CATS_SRC)
_REVIEW_REQ_LOG_KEYS: FrozenSet[str] = frozenset(_REVIEW_REQ_LOG_KEYS_SRC)
_REVIEW_REQ_EV_KEYS: FrozenSet[str] = frozenset(_REVIEW_REQ_EV_KEYS_SRC)
_REVIEW_REQ_CREATE_EV_KEYS: FrozenSet[str] = frozenset(_REVIEW_REQ_CREATE_EV_KEYS_SRC)
_ARTIFACT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ARTIFACT_CLS))

# ReviewGraph stores the legacy log directly and exposes the audit log via
# a property on newer runtimes. Inspect only the original backing storage
# and reject any descriptor/attribute tampering across ReviewGraph.__mro__.
_NO_ATTR = object()
_graph_sample = _REVIEW_GRAPH_CLS()
_GRAPH_FIELDS: FrozenSet[str] = frozenset(object.__getattribute__(_graph_sample, "__dict__").keys())
_GRAPH_LOG_FIELD = "_log_entries" if "_log_entries" in _GRAPH_FIELDS else "log"
_GRAPH_LOG_SAMPLE = object.__getattribute__(_graph_sample, "__dict__")[_GRAPH_LOG_FIELD]
_GRAPH_LOG_TYPE = type(_GRAPH_LOG_SAMPLE)
_GRAPH_LOG_HAS_OWNER = (
    hasattr(_GRAPH_LOG_SAMPLE, "__dict__")
    and "_owner" in object.__getattribute__(_GRAPH_LOG_SAMPLE, "__dict__")
)
del _GRAPH_LOG_SAMPLE
del _graph_sample


# Compare raw class entries by identity. Resolving an attribute on the class
# itself could execute a replacement descriptor before we can reject it.
def _storage_layout(cls, fields):
    names = fields | {"__dict__", "__getattribute__", "__getattr__"}
    return cls, tuple(
        (base, {name: vars(base).get(name, _NO_ATTR) for name in names})
        for base in cls.__mro__ if base is not object
    )


_REVIEW_STORAGE = (
    _storage_layout(_REVIEW_GRAPH_CLS, _GRAPH_FIELDS | {"log"}),
    _storage_layout(_ARTIFACT_CLS, _ARTIFACT_FIELDS),
    _storage_layout(_GRAPH_LOG_TYPE, {"_owner", "__iter__", "__len__"}),
)

_ALLOWED_REASONS: FrozenSet[str] = frozenset(_ALLOWED_REASONS_SRC)
_ALLOWED_STATUSES: FrozenSet[str] = frozenset(_ALLOWED_STATUSES_SRC)
_ALLOWED_KINDS: FrozenSet[str] = frozenset(_ALLOWED_KINDS_SRC)
_MENTAL_ANATOMY_KIND: str = "mental_nerve_emergence"

_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_MEAS_CLS))

_MAX_CASES: int = 256
_MAX_RELIEF_STRUCTURES: int = 512
_MAX_PAYLOAD_NODES: int = 1_000_000
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_ABS_METRIC: float = 1e9
_MAX_ABS_DISTANCE_MM: float = 1e10
_MAX_SURFACE_AREA_MM2: float = 1e26
_MAX_VOLUME_MM3: float = 1e28
_UNIT_AXIS_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9


class FrenumPalatalExtensionStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside frenum/palatal extension diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _canonical_id_key(ident: str) -> str:
    """Canonical NFC/NFD/NFKC equivalence key for duplicate identifier rejection."""
    return _UNIDATA_NORM("NFKC", ident)


def _guard_id(value: object, field_name: str) -> str:
    try:
        clean = _VALIDATE_CLEAN_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionStepError(str(exc)) from None
    if clean in _DICOM_GEOM_KEYS:
        raise FrenumPalatalExtensionStepError(f"{field_name}: PHI_MARKER_DETECTED")
    return clean


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_ABS_METRIC,
) -> float:
    if type(value) is not float:
        raise FrenumPalatalExtensionStepError(f"{name}: INVALID_FLOAT")
    if not _ISFINITE(value) or abs(value) > max_abs:
        raise FrenumPalatalExtensionStepError(f"{name}: NON_FINITE_OR_OUT_OF_RANGE")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise FrenumPalatalExtensionStepError(f"{name}: VALUE_OUT_OF_DOMAIN")
    return _clean_zero(value)


def _exact_int(value: Any, name: str, *, min_value: int = 0, max_value: int = _MAX_FACES) -> int:
    if type(value) is not int:
        raise FrenumPalatalExtensionStepError(f"{name}: INVALID_INT")
    if value < min_value or value > max_value:
        raise FrenumPalatalExtensionStepError(f"{name}: INT_OUT_OF_RANGE")
    return value


def _exact_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise FrenumPalatalExtensionStepError(f"{name}: INVALID_BOOL")
    return value


def _is_clean_artifact_label(value: Any) -> bool:
    if type(value) is not str or not value.strip() or value != value.strip():
        return False
    return not any(
        ord(ch) < 32 or ord(ch) == 127 or _UNIDATA_CAT(ch) in _REVIEW_FORBIDDEN_ID_CATS
        for ch in value
    )


def _check_review_storage() -> None:
    for cls, layout in _REVIEW_STORAGE:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(layout) + 1 or mro[-1] is not object:
            raise FrenumPalatalExtensionStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
        for base, (expected, originals) in zip(mro, layout):
            if base is not expected:
                raise FrenumPalatalExtensionStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
            namespace = type.__getattribute__(base, "__dict__")
            if (
                any(type(k) is not str for k in namespace)
                or (cls is _GRAPH_LOG_TYPE and "_owner" in namespace)
                or any(namespace.get(k, _NO_ATTR) is not v for k, v in originals.items())
            ):
                raise FrenumPalatalExtensionStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")


def _plain_string_dict(value: Any) -> bool:
    # Even keys-view equality or membership can call a str subclass's __eq__.
    return type(value) is dict and all(type(k) is str for k in value.keys())


def _check_binding_keys(bindings: Any) -> None:
    # decision_chain_key uses tuples of (artifact ID, version), not flat IDs.
    if type(bindings) is not dict:
        raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")
    for chain, record in bindings.items():
        if type(chain) is not tuple or not chain or not _plain_string_dict(record):
            raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")
        for pair in chain:
            if (
                type(pair) is not tuple or len(pair) != 2
                or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1
            ):
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")


def _replay_review_events(
    events: List[Dict[str, Any]],
    dependencies: Dict[str, Tuple[str, ...]],
    current: Dict[str, Tuple[int, str]],
) -> None:
    """Reconcile validated events without calling methods on the supplied graph."""
    replayed: Dict[str, Tuple[int, str]] = {}
    children: Dict[str, List[str]] = {}
    pending: Set[str] = set()
    cascade_note = ""
    for ev in events:
        op, aid, version = ev["op"], ev["artifact"], ev["version"]
        old, new, actor, note = ev["from"], ev["to"], ev["by"], ev["note"]
        if pending and op != "cascade_superseded":
            raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
        if op == "create":
            # add() accepts an imported positive version as the first anchor.
            if (
                aid in replayed or old is not None or new != "draft_ai"
                or actor != "system" or note != "create"
            ):
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            children[aid] = []
            for dep in dependencies[aid]:
                if dep not in replayed:
                    raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
                children[dep].append(aid)
        else:
            # Only new_version establishes another anchor. All other events
            # must refer to the version and state already reached in the log.
            prior_version = version - 1 if op == "new_version" else version
            if replayed.get(aid) != (prior_version, old):
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            if op == "transition":
                if new not in _REVIEW_TRANSITIONS[old] or _REVIEW_IS_AI_ACTOR(actor):
                    raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
                if new == "approved" and any(replayed[d][1] != "approved" for d in dependencies[aid]):
                    raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            elif op == "new_version":
                if (
                    new not in _REVIEW_NEW_VERSION_STATES or note != f"new version {version}"
                    or (new == "edited_by_clinician" and _REVIEW_IS_AI_ACTOR(actor))
                ):
                    raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
                # Restored logs can reorder the cascade block. Require exactly
                # the active descendants that existed when the version changed.
                descendants: Set[str] = set()
                stack = children[aid].copy()
                while stack:
                    child = stack.pop()
                    if child not in descendants:
                        descendants.add(child)
                        stack.extend(children[child])
                pending = {d for d in descendants if replayed[d][1] != "superseded"}
                cascade_note = f"upstream {aid} v{version}"
            elif op == "cascade_superseded":
                if (
                    aid not in pending or new != "superseded"
                    or actor != "system" or note != cascade_note
                ):
                    raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
                pending.remove(aid)
            elif op != "manual" or new != old:
                # WorkflowGate's manual notes never change state.
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
        replayed[aid] = (version, new)
    if pending or replayed != current:
        raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Read-only verification of optional ``ReviewGraph`` without mutating any attribute."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise FrenumPalatalExtensionStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")

    _check_review_storage()
    try:
        state = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_STATE") from None
    if not _plain_string_dict(state) or state.keys() != _GRAPH_FIELDS:
        raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_STATE")

    artifacts = state["a"]
    log_entries = state[_GRAPH_LOG_FIELD]
    if not _plain_string_dict(artifacts) or type(log_entries) is not _GRAPH_LOG_TYPE:
        raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")
    if _GRAPH_LOG_HAS_OWNER:
        try:
            log_state = object.__getattribute__(log_entries, "__dict__")
        except AttributeError:
            raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS") from None
        if (
            not _plain_string_dict(log_state)
            or log_state.get("_owner") is not review_graph
            or object.__getattribute__(log_entries, "_owner") is not review_graph
        ):
            raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")

    if "_chain_bindings" in _GRAPH_FIELDS:
        _check_binding_keys(state["_chain_bindings"])
    if "_version_bump_ns" in _GRAPH_FIELDS and not _plain_string_dict(state["_version_bump_ns"]):
        raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")
    if "_retired_decision_seals" in _GRAPH_FIELDS:
        seals = state["_retired_decision_seals"]
        if type(seals) is not set or any(type(seal) is not str for seal in seals):
            raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")
    has_specs = "_artifact_specs" in _GRAPH_FIELDS
    specs = state.get("_artifact_specs", {})
    if has_specs and (not _plain_string_dict(specs) or specs.keys() != artifacts.keys()):
        raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")
    if "_graph_nonce" in _GRAPH_FIELDS:
        nonce = state["_graph_nonce"]
        if type(nonce) is not str or not nonce:
            raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_STATE")

    current: Dict[str, Tuple[int, str]] = {}
    dep_map: Dict[str, Tuple[str, ...]] = {}
    for a_idx, (aid, art) in enumerate(artifacts.items()):
        if not _is_clean_artifact_label(aid):
            raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT_KEY")
        try:
            raw_art = _VALIDATE_STRICT_DC(
                art,
                _ARTIFACT_FIELDS,
                label=f"review_graph.a[{a_idx}]",
                expected_type=_ARTIFACT_CLS,
            )
        except PhiF06GuardError:
            raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT") from None
        art_id = raw_art["id"]
        art_kind = raw_art["kind"]
        art_ver = raw_art["version"]
        art_state = raw_art["state"]
        art_deps = raw_art["depends_on"]
        if type(art_id) is not str or art_id != aid:
            raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT")
        if not _is_clean_artifact_label(art_kind):
            raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT")
        if type(art_ver) is not int or art_ver < 1:
            raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT")
        if type(art_state) is not str or art_state not in _REVIEW_ALLOWED_STATES:
            raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT")
        if type(art_deps) is not list:
            raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT")
        seen_deps: Set[str] = set()
        for dep in art_deps:
            if (
                not _is_clean_artifact_label(dep)
                or dep == aid
                or dep in seen_deps
                or dep not in artifacts
            ):
                raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT")
            seen_deps.add(dep)
        deps_tuple = tuple(art_deps)
        current[aid] = (art_ver, art_state)
        dep_map[aid] = deps_tuple
        if has_specs:
            sp = specs.get(aid)
            if (
                type(sp) is not tuple
                or len(sp) != 2
                or type(sp[0]) is not str
                or sp[0] != art_kind
                or type(sp[1]) is not tuple
                or any(type(d) is not str for d in sp[1])
                or sp[1] != deps_tuple
            ):
                raise FrenumPalatalExtensionStepError("review_graph: INVALID_ARTIFACT")

    # Acyclic dependency check via 3-color DFS (zero method calls on review_graph).
    color: Dict[str, int] = {}
    for start_aid in dep_map:
        if color.get(start_aid, 0) != 0:
            continue
        stack_dfs: List[Tuple[str, int]] = [(start_aid, 0)]
        while stack_dfs:
            node, phase = stack_dfs.pop()
            if phase == 1:
                color[node] = 2
                continue
            if color.get(node, 0) == 2:
                continue
            color[node] = 1
            stack_dfs.append((node, 1))
            for dep_node in dep_map[node]:
                st = color.get(dep_node, 0)
                if st == 1:
                    raise FrenumPalatalExtensionStepError("review_graph: CYCLIC_TOPOLOGY")
                if st == 0:
                    stack_dfs.append((dep_node, 0))

    if "_events" in _GRAPH_FIELDS:
        events = state["_events"]
        if type(events) is not list or len(events) != len(log_entries):
            raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
        prev_dt = None
        created_specs: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
        for le, ev in zip(log_entries, events):
            if not _plain_string_dict(le) or not _plain_string_dict(ev):
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            op = ev.get("op")
            if type(op) is not str or op not in _REVIEW_OPS:
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            exp_ev_keys = _REVIEW_REQ_CREATE_EV_KEYS if op == "create" else _REVIEW_REQ_EV_KEYS
            if le.keys() != _REVIEW_REQ_LOG_KEYS or ev.keys() != exp_ev_keys:
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            log_t = le["t"]
            ev_t = ev["t"]
            log_dt = _REVIEW_PARSE_TZ_TS(log_t)
            ev_dt = _REVIEW_PARSE_TZ_TS(ev_t)
            if log_dt is None or ev_dt is None or log_t != ev_t or (prev_dt is not None and ev_dt < prev_dt):
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            prev_dt = ev_dt

            ev_aid = ev["artifact"]
            ev_ver = ev["version"]
            ev_from = ev["from"]
            ev_to = ev["to"]
            ev_by = ev["by"]
            ev_note = ev["note"]
            log_note = le["note"]
            if (
                type(ev_aid) is not str
                or ev_aid not in artifacts
                or type(ev_ver) is not int
                or ev_ver < 1
                or not (ev_from is None or (type(ev_from) is str and ev_from in _REVIEW_ALLOWED_STATES))
                or type(ev_to) is not str
                or ev_to not in _REVIEW_ALLOWED_STATES
                or type(ev_by) is not str
                or not ev_by.strip()
                or type(ev_note) is not str
                or type(log_note) is not str
            ):
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            if (
                type(le["artifact"]) is not str
                or le["artifact"] != ev_aid
                or (le["from"] is not None if ev_from is None else (type(le["from"]) is not str or le["from"] != ev_from))
                or type(le["to"]) is not str
                or le["to"] != ev_to
                or type(le["by"]) is not str
                or le["by"] != ev_by
            ):
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            exp_note = (
                f"clinician_note: {ev_note}"
                if op == "transition" and _REVIEW_RESERVED_NOTE_RE.fullmatch(ev_note) is not None
                else ev_note
            )
            if log_note != exp_note:
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
            if op == "create":
                ev_kind = ev["kind"]
                ev_deps = ev["depends_on"]
                if (
                    ev_aid in created_specs
                    or type(ev_kind) is not str
                    or (type(ev_deps) is not tuple and type(ev_deps) is not list)
                    or any(type(d) is not str for d in ev_deps)
                ):
                    raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
                created_specs[ev_aid] = (ev_kind, tuple(ev_deps))
        if has_specs and created_specs != specs:
            raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_EVENTS")
        _replay_review_events(events, dep_map, current)
    else:
        for le in log_entries:
            if not _plain_string_dict(le):
                raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_CONTAINERS")

    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": int(len(log_entries)),
    }


def _recompute_impinged(
    *,
    anatomy_kind: str,
    required_clearance_mm: float,
    measured_clearance_mm: float,
    clearance_margin_mm: float,
    thr_min_frenum_margin: float,
    thr_min_mental_clearance: float,
) -> bool:
    _ = clearance_margin_mm
    true_margin = _clean_zero(measured_clearance_mm - required_clearance_mm)
    if anatomy_kind == _MENTAL_ANATOMY_KIND:
        return (
            measured_clearance_mm < thr_min_mental_clearance - _boundary_tol(thr_min_mental_clearance)
            or true_margin < -_boundary_tol(required_clearance_mm)
        )
    return true_margin < thr_min_frenum_margin - _boundary_tol(thr_min_frenum_margin)


def _recompute_expected(
    *,
    mesh_topology_valid: bool,
    frenum_impinged: bool,
    mental_impinged: bool,
    vibrating_line_enforced: bool,
    posterior_palatal_overextension_mm: Optional[float],
    flange_edge_thickness_mm: float,
    flange_extension_depth_mm: float,
    thr_max_post_over: float,
    thr_min_edge_thick: float,
    thr_max_depth: float,
) -> Tuple[Tuple[str, ...], str, bool]:
    if not mesh_topology_valid:
        return ("MESH_TOPOLOGY_INVALID",), "FAIL", False
    reasons: List[str] = []
    if frenum_impinged:
        reasons.append("FRENUM_IMPINGEMENT_VIOLATION")
    if mental_impinged:
        reasons.append("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION")
    if (
        vibrating_line_enforced
        and posterior_palatal_overextension_mm is not None
        and posterior_palatal_overextension_mm > thr_max_post_over + _boundary_tol(thr_max_post_over)
    ):
        reasons.append("POSTERIOR_VIBRATING_LINE_OVEREXTENSION")
    if flange_edge_thickness_mm < thr_min_edge_thick - _boundary_tol(thr_min_edge_thick):
        reasons.append("FLANGE_EDGE_TOO_THIN")
    if flange_extension_depth_mm > thr_max_depth + _boundary_tol(thr_max_depth):
        reasons.append("FLANGE_DEPTH_EXCEEDED")
    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


def _verify_and_serialize_case_qc(qc_item: Any, idx: int) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    prefix = f"qc_results[{idx}]"

    # 1. Strict dataclass dict & type check (blocks subclasses, @property shadowing, EvilStr keys).
    try:
        raw_qc = _VALIDATE_STRICT_DC(
            qc_item,
            _QC_FIELDS,
            label=prefix,
            expected_type=_QC_CLS,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionStepError(str(exc)) from None

    # 2. Class-level validate (defense-in-depth), followed by full independent cross-verification.
    try:
        _QC_CLS.validate(qc_item)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise FrenumPalatalExtensionStepError(f"{prefix}: CLASS_VALIDATION_FAILED") from None

    # 3. Validate case_id and closed failure reasons via module-load bound guards.
    clean_case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")
    try:
        reasons = _VALIDATE_CLOSED_REASONS(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name=f"{prefix}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionStepError(str(exc)) from None

    # 4. Validate nested thresholds dataclass independently from raw __dict__.
    thr_obj = raw_qc["thresholds"]
    try:
        raw_thr = _VALIDATE_STRICT_DC(
            thr_obj,
            _THR_FIELDS,
            label=f"{prefix}.thresholds",
            expected_type=_THR_CLS,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionStepError(str(exc)) from None
    try:
        _THR_CLS.validate(thr_obj)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise FrenumPalatalExtensionStepError(f"{prefix}.thresholds: CLASS_VALIDATION_FAILED") from None

    thr_min_frenum = _exact_float(
        raw_thr["min_frenum_clearance_margin_mm"],
        f"{prefix}.thresholds.min_frenum_clearance_margin_mm",
        allow_negative=False,
        allow_zero=True,
    )
    thr_min_mental = _exact_float(
        raw_thr["min_mental_emergence_clearance_mm"],
        f"{prefix}.thresholds.min_mental_emergence_clearance_mm",
        allow_negative=False,
        allow_zero=True,
    )
    thr_max_post = _exact_float(
        raw_thr["max_posterior_palatal_overextension_mm"],
        f"{prefix}.thresholds.max_posterior_palatal_overextension_mm",
        allow_negative=False,
        allow_zero=True,
    )
    thr_min_edge = _exact_float(
        raw_thr["min_flange_edge_thickness_mm"],
        f"{prefix}.thresholds.min_flange_edge_thickness_mm",
        allow_negative=False,
        allow_zero=False,
    )
    thr_max_depth = _exact_float(
        raw_thr["max_flange_extension_depth_mm"],
        f"{prefix}.thresholds.max_flange_extension_depth_mm",
        allow_negative=False,
        allow_zero=False,
    )

    # 5. Governance & research-only flags.
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise FrenumPalatalExtensionStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise FrenumPalatalExtensionStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if _exact_bool(raw_qc["requires_doctor_confirmation"], f"{prefix}.requires_doctor_confirmation") is not True:
        raise FrenumPalatalExtensionStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")
    if _exact_bool(raw_qc["phi_free"], f"{prefix}.phi_free") is not True:
        raise FrenumPalatalExtensionStepError(f"{prefix}.phi_free: MUST_BE_TRUE")

    # 6. Booleans, counts, scalar flange measurements, and vibrating-line unit normal.
    topo_ok = _exact_bool(raw_qc["mesh_topology_valid"], f"{prefix}.mesh_topology_valid")
    vib_enforced = _exact_bool(raw_qc["vibrating_line_enforced"], f"{prefix}.vibrating_line_enforced")
    passed_val = _exact_bool(raw_qc["passed"], f"{prefix}.passed")

    n_gv = _exact_int(raw_qc["n_guide_vertices"], f"{prefix}.n_guide_vertices", min_value=3, max_value=_MAX_VERTICES)
    n_gf = _exact_int(raw_qc["n_guide_faces"], f"{prefix}.n_guide_faces", min_value=1, max_value=_MAX_FACES)
    n_rel = _exact_int(
        raw_qc["n_relief_structures"], f"{prefix}.n_relief_structures", min_value=0, max_value=_MAX_RELIEF_STRUCTURES
    )
    n_frn = _exact_int(
        raw_qc["n_frenum_structures"], f"{prefix}.n_frenum_structures", min_value=0, max_value=_MAX_RELIEF_STRUCTURES
    )
    n_mnt = _exact_int(
        raw_qc["n_mental_emergence_structures"],
        f"{prefix}.n_mental_emergence_structures",
        min_value=0,
        max_value=_MAX_RELIEF_STRUCTURES,
    )
    if n_frn + n_mnt != n_rel:
        raise FrenumPalatalExtensionStepError(f"{prefix}.relief_counts: SUM_MISMATCH")

    flange_thick = _exact_float(
        raw_qc["flange_edge_thickness_mm"],
        f"{prefix}.flange_edge_thickness_mm",
        allow_negative=False,
        allow_zero=True,
    )
    flange_depth = _exact_float(
        raw_qc["flange_extension_depth_mm"],
        f"{prefix}.flange_extension_depth_mm",
        allow_negative=False,
        allow_zero=True,
    )

    vib_norm_raw = raw_qc["vibrating_line_normal_unit_lps"]
    vib_norm_list: Optional[List[float]]
    if vib_norm_raw is None:
        if vib_enforced is not False:
            raise FrenumPalatalExtensionStepError(f"{prefix}.vibrating_line_enforced: MUST_BE_FALSE_WITHOUT_PLANE")
        vib_norm_list = None
    else:
        if type(vib_norm_raw) is not tuple or len(vib_norm_raw) != 3:
            raise FrenumPalatalExtensionStepError(f"{prefix}.vibrating_line_normal_unit_lps: INVALID_VEC3")
        vn = [
            _exact_float(
                vib_norm_raw[k],
                f"{prefix}.vibrating_line_normal_unit_lps[{k}]",
                allow_negative=True,
                allow_zero=True,
                max_abs=2.0,
            )
            for k in range(3)
        ]
        vn_norm = _HYPOT(vn[0], vn[1], vn[2])
        if not _ISFINITE(vn_norm) or abs(vn_norm - 1.0) > _UNIT_AXIS_TOL:
            raise FrenumPalatalExtensionStepError(f"{prefix}.vibrating_line_normal_unit_lps: NOT_UNIT_VECTOR")
        vib_norm_list = vn

    per_raw = raw_qc["per_structure"]
    if type(per_raw) is not tuple:
        raise FrenumPalatalExtensionStepError(f"{prefix}.per_structure: MUST_BE_TUPLE")

    geom_metric_keys = (
        "guide_surface_area_mm2",
        "guide_volume_mm3",
        "min_frenum_clearance_mm",
        "min_frenum_margin_mm",
        "min_mental_emergence_clearance_mm",
        "min_mental_emergence_margin_mm",
        "posterior_palatal_overextension_mm",
    )

    area_v: Optional[float]
    vol_v: Optional[float]
    min_fc: Optional[float]
    min_fm: Optional[float]
    min_mc: Optional[float]
    min_mm: Optional[float]
    post_over: Optional[float]
    frenum_impinged = False
    mental_impinged = False
    per_rows: List[Dict[str, Any]] = []

    if not topo_ok:
        if len(per_raw) != 0:
            raise FrenumPalatalExtensionStepError(f"{prefix}.per_structure: MUST_BE_EMPTY_WHEN_TOPOLOGY_INVALID")
        for mk in geom_metric_keys:
            if raw_qc[mk] is not None:
                raise FrenumPalatalExtensionStepError(f"{prefix}.{mk}: MUST_BE_NONE_WHEN_TOPOLOGY_INVALID")
        area_v = vol_v = min_fc = min_fm = min_mc = min_mm = post_over = None
    else:
        if n_gv < 4 or n_gf < 4 or (n_gf % 2 != 0):
            raise FrenumPalatalExtensionStepError(f"{prefix}: CLOSED_MESH_REQUIRES_AT_LEAST_4_VERTICES_AND_EVEN_FACES")
        area_v = _exact_float(
            raw_qc["guide_surface_area_mm2"],
            f"{prefix}.guide_surface_area_mm2",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_SURFACE_AREA_MM2,
        )
        vol_v = _exact_float(
            raw_qc["guide_volume_mm3"],
            f"{prefix}.guide_volume_mm3",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_VOLUME_MM3,
        )
        log_iso = _LOG(36.0 * _PI) + 2.0 * _LOG(vol_v) - 3.0 * _LOG(area_v)
        if not _ISFINITE(log_iso) or log_iso > _LOG1P(1e-6):
            raise FrenumPalatalExtensionStepError(f"{prefix}.guide_volume_mm3: VIOLATES_3D_ISOPERIMETRIC_BOUND")

        if len(per_raw) != n_rel:
            raise FrenumPalatalExtensionStepError(f"{prefix}.per_structure: LENGTH_MISMATCH")

        seen_rids: Set[str] = set()
        frenum_dists: List[float] = []
        frenum_margins: List[float] = []
        mental_dists: List[float] = []
        mental_margins: List[float] = []

        for s_idx, item in enumerate(per_raw):
            spref = f"{prefix}.per_structure[{s_idx}]"
            try:
                raw_m = _VALIDATE_STRICT_DC(
                    item,
                    _MEAS_FIELDS,
                    label=spref,
                    expected_type=_MEAS_CLS,
                )
            except PhiF06GuardError as exc:
                raise FrenumPalatalExtensionStepError(str(exc)) from None
            try:
                _MEAS_CLS.validate(item)
            except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
                raise FrenumPalatalExtensionStepError(f"{spref}: CLASS_VALIDATION_FAILED") from None

            rid = _guard_id(raw_m["relief_id"], f"{spref}.relief_id")
            rkey = _canonical_id_key(rid)
            if rkey in seen_rids:
                raise FrenumPalatalExtensionStepError(f"{spref}: DUPLICATE_RELIEF_ID")
            seen_rids.add(rkey)

            kind = raw_m["anatomy_kind"]
            if type(kind) is not str or kind not in _ALLOWED_KINDS:
                raise FrenumPalatalExtensionStepError(f"{spref}.anatomy_kind: INVALID_ANATOMY_KIND")
            req_mm = _exact_float(
                raw_m["required_clearance_mm"], f"{spref}.required_clearance_mm", allow_negative=False, allow_zero=False
            )
            meas_mm = _exact_float(
                raw_m["measured_clearance_mm"],
                f"{spref}.measured_clearance_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_ABS_DISTANCE_MM,
            )
            marg_mm = _exact_float(
                raw_m["clearance_margin_mm"],
                f"{spref}.clearance_margin_mm",
                allow_negative=True,
                allow_zero=True,
                max_abs=_MAX_ABS_DISTANCE_MM,
            )
            imp_val = _exact_bool(raw_m["impinged"], f"{spref}.impinged")

            exp_marg = _clean_zero(meas_mm - req_mm)
            if not _ISCLOSE(marg_mm, exp_marg, rel_tol=1e-14, abs_tol=1e-14):
                raise FrenumPalatalExtensionStepError(f"{spref}.clearance_margin_mm: INCONSISTENT_WITH_CLEARANCE")

            exp_imp = _recompute_impinged(
                anatomy_kind=kind,
                required_clearance_mm=req_mm,
                measured_clearance_mm=meas_mm,
                clearance_margin_mm=marg_mm,
                thr_min_frenum_margin=thr_min_frenum,
                thr_min_mental_clearance=thr_min_mental,
            )
            if imp_val is not exp_imp:
                raise FrenumPalatalExtensionStepError(f"{spref}.impinged: CONTRADICTS_THRESHOLDS")

            if kind == _MENTAL_ANATOMY_KIND:
                mental_dists.append(meas_mm)
                mental_margins.append(marg_mm)
                if exp_imp:
                    mental_impinged = True
            else:
                frenum_dists.append(meas_mm)
                frenum_margins.append(marg_mm)
                if exp_imp:
                    frenum_impinged = True

            per_rows.append(
                {
                    "relief_id": rid,
                    "anatomy_kind": kind,
                    "required_clearance_mm": req_mm,
                    "measured_clearance_mm": meas_mm,
                    "clearance_margin_mm": marg_mm,
                    "impinged": imp_val,
                }
            )

        if len(frenum_dists) != n_frn or len(mental_dists) != n_mnt:
            raise FrenumPalatalExtensionStepError(f"{prefix}.relief_counts: MISMATCH_WITH_PER_STRUCTURE")

        if n_frn == 0:
            if raw_qc["min_frenum_clearance_mm"] is not None or raw_qc["min_frenum_margin_mm"] is not None:
                raise FrenumPalatalExtensionStepError(f"{prefix}.min_frenum_metrics: MUST_BE_NONE_WHEN_NO_FRENUM")
            min_fc = min_fm = None
        else:
            min_fc = _exact_float(
                raw_qc["min_frenum_clearance_mm"],
                f"{prefix}.min_frenum_clearance_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_ABS_DISTANCE_MM,
            )
            min_fm = _exact_float(
                raw_qc["min_frenum_margin_mm"],
                f"{prefix}.min_frenum_margin_mm",
                allow_negative=True,
                allow_zero=True,
                max_abs=_MAX_ABS_DISTANCE_MM,
            )
            exp_fc = min(frenum_dists)
            exp_fm = min(frenum_margins)
            if min_fc != exp_fc:
                raise FrenumPalatalExtensionStepError(f"{prefix}.min_frenum_clearance_mm: MISMATCH_PER_STRUCTURE")
            if min_fm != exp_fm:
                raise FrenumPalatalExtensionStepError(f"{prefix}.min_frenum_margin_mm: MISMATCH_PER_STRUCTURE")

        if n_mnt == 0:
            if (
                raw_qc["min_mental_emergence_clearance_mm"] is not None
                or raw_qc["min_mental_emergence_margin_mm"] is not None
            ):
                raise FrenumPalatalExtensionStepError(f"{prefix}.min_mental_metrics: MUST_BE_NONE_WHEN_NO_MENTAL")
            min_mc = min_mm = None
        else:
            min_mc = _exact_float(
                raw_qc["min_mental_emergence_clearance_mm"],
                f"{prefix}.min_mental_emergence_clearance_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_ABS_DISTANCE_MM,
            )
            min_mm = _exact_float(
                raw_qc["min_mental_emergence_margin_mm"],
                f"{prefix}.min_mental_emergence_margin_mm",
                allow_negative=True,
                allow_zero=True,
                max_abs=_MAX_ABS_DISTANCE_MM,
            )
            exp_mc = min(mental_dists)
            exp_mm = min(mental_margins)
            if min_mc != exp_mc:
                raise FrenumPalatalExtensionStepError(
                    f"{prefix}.min_mental_emergence_clearance_mm: MISMATCH_PER_STRUCTURE"
                )
            if min_mm != exp_mm:
                raise FrenumPalatalExtensionStepError(
                    f"{prefix}.min_mental_emergence_margin_mm: MISMATCH_PER_STRUCTURE"
                )

        if vib_norm_raw is None:
            if raw_qc["posterior_palatal_overextension_mm"] is not None:
                raise FrenumPalatalExtensionStepError(
                    f"{prefix}.posterior_palatal_overextension_mm: MUST_BE_NONE_WITHOUT_PLANE"
                )
            post_over = None
        else:
            post_over = _exact_float(
                raw_qc["posterior_palatal_overextension_mm"],
                f"{prefix}.posterior_palatal_overextension_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_ABS_DISTANCE_MM,
            )

    # 7. Independent verdict cross-verification.
    exp_reasons, exp_status, exp_passed = _recompute_expected(
        mesh_topology_valid=topo_ok,
        frenum_impinged=frenum_impinged,
        mental_impinged=mental_impinged,
        vibrating_line_enforced=vib_enforced,
        posterior_palatal_overextension_mm=post_over,
        flange_edge_thickness_mm=flange_thick,
        flange_extension_depth_mm=flange_depth,
        thr_max_post_over=thr_max_post,
        thr_min_edge_thick=thr_min_edge,
        thr_max_depth=thr_max_depth,
    )
    status_val = raw_qc["status"]
    if type(status_val) is not str or status_val not in _ALLOWED_STATUSES or status_val != exp_status:
        raise FrenumPalatalExtensionStepError(f"{prefix}.status: FAILED_INDEPENDENT_VERIFICATION")
    if passed_val is not exp_passed:
        raise FrenumPalatalExtensionStepError(f"{prefix}.passed: FAILED_INDEPENDENT_VERIFICATION")
    if reasons != exp_reasons:
        raise FrenumPalatalExtensionStepError(f"{prefix}.failure_reasons: FAILED_INDEPENDENT_VERIFICATION")

    row: Dict[str, Any] = {
        "case_id": clean_case_id,
        "status": exp_status,
        "passed": exp_passed,
        "mesh_topology_valid": topo_ok,
        "vibrating_line_enforced": vib_enforced,
        "vibrating_line_normal_unit_lps": vib_norm_list,
        "counts": {
            "n_guide_vertices": n_gv,
            "n_guide_faces": n_gf,
            "n_relief_structures": n_rel,
            "n_frenum_structures": n_frn,
            "n_mental_emergence_structures": n_mnt,
        },
        "metrics": {
            "guide_surface_area_mm2": area_v,
            "guide_volume_mm3": vol_v,
            "min_frenum_clearance_mm": min_fc,
            "min_frenum_margin_mm": min_fm,
            "min_mental_emergence_clearance_mm": min_mc,
            "min_mental_emergence_margin_mm": min_mm,
            "posterior_palatal_overextension_mm": post_over,
            "flange_edge_thickness_mm": flange_thick,
            "flange_extension_depth_mm": flange_depth,
        },
        "thresholds": {
            "min_frenum_clearance_margin_mm": thr_min_frenum,
            "min_mental_emergence_clearance_mm": thr_min_mental,
            "max_posterior_palatal_overextension_mm": thr_max_post,
            "min_flange_edge_thickness_mm": thr_min_edge,
            "max_flange_extension_depth_mm": thr_max_depth,
        },
        "per_structure": per_rows,
        "failure_reasons": list(reasons),
    }
    return row, reasons


def frenum_palatal_extension_diagnostics(
    qc_results: Sequence[Any],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free,
    ``allow_nan=False`` JSON summary for one or more :class:`FrenumPalatalExtensionQC` reports.

    Always sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, rejects NFC/NFD/NFKC duplicate
    IDs, and NEVER mutates ``review_graph``.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")
    rg_info = _inspect_review_graph_readonly(review_graph)

    if type(qc_results) not in (list, tuple):
        raise FrenumPalatalExtensionStepError("qc_results: MUST_BE_LIST_OR_TUPLE")
    if len(qc_results) > _MAX_CASES:
        raise FrenumPalatalExtensionStepError("qc_results: MAX_CASE_COUNT_EXCEEDED")

    case_rows: List[Dict[str, Any]] = []
    seen_case_ids: Set[str] = set()
    blocking_reasons: List[str] = []
    n_passed = 0
    n_failed = 0
    total_relief_structures = 0
    min_fc_all: Optional[float] = None
    min_fm_all: Optional[float] = None
    min_mc_all: Optional[float] = None
    max_post_all: Optional[float] = None

    for idx, qc_item in enumerate(qc_results):
        row, reasons = _verify_and_serialize_case_qc(qc_item, idx)
        ckey = _canonical_id_key(row["case_id"])
        if ckey in seen_case_ids:
            raise FrenumPalatalExtensionStepError(f"qc_results[{idx}]: DUPLICATE_CASE_ID")
        seen_case_ids.add(ckey)
        case_rows.append(row)
        total_relief_structures += len(row["per_structure"])

        if row["status"] == "PASS":
            n_passed += 1
        else:
            n_failed += 1

        for r in reasons:
            if r not in blocking_reasons:
                blocking_reasons.append(r)

        m = row["metrics"]
        if m["min_frenum_clearance_mm"] is not None:
            if min_fc_all is None or m["min_frenum_clearance_mm"] < min_fc_all:
                min_fc_all = m["min_frenum_clearance_mm"]
        if m["min_frenum_margin_mm"] is not None:
            if min_fm_all is None or m["min_frenum_margin_mm"] < min_fm_all:
                min_fm_all = m["min_frenum_margin_mm"]
        if m["min_mental_emergence_clearance_mm"] is not None:
            if min_mc_all is None or m["min_mental_emergence_clearance_mm"] < min_mc_all:
                min_mc_all = m["min_mental_emergence_clearance_mm"]
        if m["posterior_palatal_overextension_mm"] is not None:
            if max_post_all is None or m["posterior_palatal_overextension_mm"] > max_post_all:
                max_post_all = m["posterior_palatal_overextension_mm"]

    if not case_rows:
        overall_status = "UNKNOWN"
    elif n_failed > 0:
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "diagnostics_kind": "frenum_palatal_extension_qc",
        "case_tag": clean_case_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "research_only": True,
        "phi_free": True,
        "review_graph_attached": rg_info["attached"],
        "review_graph_mutated": False,
        "n_cases": len(case_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "min_frenum_clearance_mm_overall": min_fc_all,
        "min_frenum_margin_mm_overall": min_fm_all,
        "min_mental_emergence_clearance_mm_overall": min_mc_all,
        "max_posterior_palatal_overextension_mm_overall": max_post_all,
        "failure_reasons": list(blocking_reasons),
        "blocking_reasons": list(blocking_reasons),
        "cases": case_rows,
    }

    payload_max_nodes = max(
        10_000,
        min(_MAX_PAYLOAD_NODES, 128 + 48 * len(case_rows) + 8 * total_relief_structures),
    )
    try:
        _VALIDATE_CLEAN_PAYLOAD(
            payload,
            max_nodes=payload_max_nodes,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionStepError(str(exc)) from None

    try:
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise FrenumPalatalExtensionStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload


# =============================================================================
# Wave 27 Slice 8 (#221 ADAPTER-FRENUM-PALATAL-EXTENSION-QC): Chairside Adapter
# =============================================================================

from collections.abc import Mapping as _a221_Mapping
from dataclasses import FrozenInstanceError as _a221_FrozenInstanceError
import os as _a221_os_mod
from pathlib import Path as _a221_Path
import stat as _a221_stat_mod
import sys as _a221_sys_mod
from typing import Union as _a221_Union

from ivn.frenum_palatal_extension_qc import (
    AnatomicalReliefPolylineSpec as _a221_RELIEF_SPEC_CLS,
    VibratingLinePlaneSpec as _a221_VIB_SPEC_CLS,
    evaluate_frenum_palatal_extension_qc as _a221_EVAL_QC,
)

_a221_JSON_LOADS = _json_mod.loads
_a221_JSON_DECODE_ERROR = _json_mod.JSONDecodeError
_a221_COPYSIGN = _math_mod.copysign

DEFAULT_FRENUM_PALATAL_EXTENSION_QC_PRESET: _a221_Path = (
    _a221_Path(__file__).resolve().parents[4] / "config" / "presets" / "frenum_palatal_extension_qc_ivn.json"
)

_a221_MAX_PRESET_BYTES: int = 65536
_a221_MAX_DISCLAIMER_CHARS: int = 1024
_a221_MAX_GUIDE_SLEEVES: int = 64
_a221_MAX_ADAPTER_RELIEF_STRUCTURES: int = 64
_a221_MAX_POLYLINE_POINTS: int = 100_000
_a221_MAX_COORD_MM: float = 1e9
_a221_MAX_PARAM_MM: float = 1e6
_a221_SEAT_MATCH_TOL_MM: float = 1e-6

_a221_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a221_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a221_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "assumed_flange_edge_thickness_mm",
        "assumed_flange_extension_depth_mm",
    }
)
_a221_RELIEF_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_a221_RELIEF_SPEC_CLS))
_a221_VIB_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_a221_VIB_SPEC_CLS))
_a221_VIB_SPEC_MIN_FIELDS: FrozenSet[str] = frozenset({"plane_point_lps", "anterior_normal_lps"})

_a221_SLEEVE_PLACEMENT_KEYS: FrozenSet[str] = frozenset(
    {
        "sleeve",
        "axis_lps",
        "platform_lps",
        "bottom_center_lps",
        "top_center_lps",
        "reference_point_lps",
    }
)
_a221_SLEEVE_SPEC_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "inner_diameter_mm",
        "outer_diameter_mm",
        "height_mm",
        "offset_mm",
        "lip",
    }
)
_a221_LIP_SPEC_DICT_KEYS: FrozenSet[str] = frozenset({"diameter_mm", "height_mm"})
_a221_SEAT_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "seat_diameter_mm",
        "channel_diameter_mm",
        "opening_side",
        "shoulder_from_bottom_mm",
    }
)
_a221_ALLOWED_OPENING_SIDES: FrozenSet[str] = frozenset({"coronal", "apical"})
_a221_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_a221_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})

_a221_JAW_SYNONYMS: Dict[str, str] = {
    "lower": "lower",
    "mandible": "lower",
    "upper": "upper",
    "maxilla": "upper",
}
_a221_ALLOWED_JAW_SOURCES: FrozenSet[str] = frozenset(
    {"caller", "pipeline", "caller_and_pipeline", "unspecified"}
)
_a221_ALLOWED_EDGE_SOURCES: FrozenSet[str] = frozenset(
    {"caller", "guide_parameters_thickness_mm", "preset_assumed"}
)

_a221_REASON_DRILL_STOP: str = "DRILL_STOP_HOUSING_NOT_MODELED"
_a221_REASON_JAW_UNSPECIFIED: str = "JAW_ARCH_UNSPECIFIED"
_a221_REASON_RELIEF_UNSURVEYED: str = "FRENUM_RELIEF_STRUCTURES_UNSURVEYED"
_a221_REASON_RELIEF_UNVERIFIED: str = "FRENUM_RELIEF_SURVEY_UNVERIFIED"
_a221_REASON_MENTAL_ABSENT: str = "MENTAL_EMERGENCE_LANDMARK_ABSENT"
_a221_REASON_VIB_UNMEASURED: str = "VIBRATING_LINE_UNMEASURED"
_a221_REASON_VIB_UNVERIFIED: str = "VIBRATING_LINE_UNVERIFIED"
_a221_REASON_EDGE_ASSUMED: str = "FLANGE_EDGE_THICKNESS_ASSUMED"
_a221_REASON_DEPTH_ASSUMED: str = "FLANGE_EXTENSION_DEPTH_ASSUMED"

_a221_ALLOWED_ADAPTER_REASONS: FrozenSet[str] = frozenset(
    {
        _a221_REASON_DRILL_STOP,
        _a221_REASON_JAW_UNSPECIFIED,
        _a221_REASON_RELIEF_UNSURVEYED,
        _a221_REASON_RELIEF_UNVERIFIED,
        _a221_REASON_MENTAL_ABSENT,
        _a221_REASON_VIB_UNMEASURED,
        _a221_REASON_VIB_UNVERIFIED,
        _a221_REASON_EDGE_ASSUMED,
        _a221_REASON_DEPTH_ASSUMED,
    }
)

_a221_TITLE_PREFIX: str = (
    "QC khoảng hở phanh môi má lưỡi, lỗ cằm và giới hạn khẩu cái của máng hướng dẫn"
)
_a221_UNKNOWN_STATUS: str = (
    f"{_a221_TITLE_PREFIX}: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận"
)

__all__.extend(
    [
        "DEFAULT_FRENUM_PALATAL_EXTENSION_QC_PRESET",
        "FrenumPalatalExtensionQCPreset",
        "load_frenum_palatal_extension_qc_preset",
        "evaluate_guide_result_frenum_palatal_qc",
        "format_frenum_palatal_extension_qc_status",
    ]
)


class FrenumPalatalExtensionQCPreset:
    """Validated immutable chairside preset for frenum relief and palatal extension QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "assumed_flange_edge_thickness_mm",
        "assumed_flange_extension_depth_mm",
        "disclaimer_vi",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("FrenumPalatalExtensionQCPreset cannot be subclassed")

    def __init__(
        self,
        schema_version: int,
        preset_id: str,
        preset_source: str,
        thresholds: _THR_CLS,
        assumed_flange_edge_thickness_mm: float,
        assumed_flange_extension_depth_mm: float,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        if type(self) is not FrenumPalatalExtensionQCPreset:
            raise TypeError("FrenumPalatalExtensionQCPreset cannot be subclassed")
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "assumed_flange_edge_thickness_mm", assumed_flange_edge_thickness_mm)
        object.__setattr__(self, "assumed_flange_extension_depth_mm", assumed_flange_extension_depth_mm)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise _a221_FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise _a221_FrozenInstanceError(f"cannot delete field {name!r}")

    def _as_tuple(self) -> Tuple[Any, ...]:
        return tuple(getattr(self, slot) for slot in self.__slots__)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(f"{slot}={getattr(self, slot)!r}" for slot in self.__slots__)
        return f"{self.__class__.__name__}({parts})"


def _a221_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a221_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a221_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a221_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a221_reject_non_finite_preset_constant(_token: str) -> Any:
    raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a221_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a221_preset_exact_float(
    value: object,
    *,
    min_value: float,
    min_inclusive: bool,
    max_value: float,
    max_inclusive: bool,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: NUMERIC_OVERFLOW") from None
    if not _ISFINITE(fv):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a221_COPYSIGN(1.0, fv) < 0.0:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: NEGATIVE_ZERO_REJECTED")
    if min_inclusive:
        if fv < min_value:
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if fv <= min_value:
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: PARAMETER_OUT_OF_RANGE")
    if max_inclusive:
        if fv > max_value:
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if fv >= max_value:
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: PARAMETER_OUT_OF_RANGE")
    return _clean_zero(fv)


def _a221_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a221_MAX_DISCLAIMER_CHARS:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_DISCLAIMER")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_DISCLAIMER")
    try:
        clean = _VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a221_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except PhiF06GuardError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_DISCLAIMER") from None
    if clean in _DICOM_GEOM_KEYS:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_DISCLAIMER")
    return clean


def _a221_is_macos_root_alias(path: _a221_Path) -> bool:
    return _a221_sys_mod.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a221_assert_not_symlink_or_junction(cur: _a221_Path) -> None:
    if _a221_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a221_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a221_os_mod.lstat(cur)
    except FrenumPalatalExtensionStepError:
        raise
    except OSError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a221_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a221_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: SYMLINK_PATH_REJECTED")


def _a221_assert_no_symlink_chain(path: _a221_Path) -> None:
    """Reject symlinks or junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a221_Path] = None
        for part in path.parts:
            cur = _a221_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a221_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a221_Path.cwd() / path
        except OSError:
            raise FrenumPalatalExtensionStepError(
                "frenum_palatal_extension_qc_preset: UNREADABLE_PRESET_FILE"
            ) from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a221_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a221_assert_not_symlink_or_junction(cur_abs)


def _a221_read_regular_preset_text(path: _a221_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a221_assert_no_symlink_chain(path)
    try:
        lst = _a221_os_mod.lstat(path)
    except OSError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a221_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a221_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a221_stat_mod.S_ISREG(lst.st_mode)
    ):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a221_MAX_PRESET_BYTES:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a221_os_mod.lstat(resolved)
    except OSError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a221_stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a221_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a221_stat_mod.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a221_MAX_PRESET_BYTES:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a221_os_mod.O_RDONLY | getattr(_a221_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _a221_os_mod.open(_a221_os_mod.fspath(path), flags)
    except OSError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a221_os_mod.fstat(fd)
        if (
            not _a221_stat_mod.S_ISREG(fst.st_mode)
            or fst.st_size > _a221_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a221_os_mod.read(fd, _a221_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a221_MAX_PRESET_BYTES:
                raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except FrenumPalatalExtensionStepError:
        raise
    except OSError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a221_os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_UTF8") from None


def load_frenum_palatal_extension_qc_preset(
    preset_path: Optional[_a221_Union[_a221_Path, str, _a221_os_mod.PathLike]] = None,
) -> FrenumPalatalExtensionQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/frenum_palatal_extension_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_FRENUM_PALATAL_EXTENSION_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: EMPTY_PRESET_PATH")
        path = _a221_Path(preset_path)
    elif isinstance(preset_path, _a221_os_mod.PathLike):
        try:
            raw_fspath = _a221_os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: EMPTY_PRESET_PATH")
        path = _a221_Path(raw_fspath)
    else:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_PRESET_PATH")

    text = _a221_read_regular_preset_text(path)
    try:
        raw = _a221_JSON_LOADS(
            text,
            parse_constant=_a221_reject_non_finite_preset_constant,
            object_pairs_hook=_a221_reject_duplicate_preset_keys,
        )
    except FrenumPalatalExtensionStepError:
        raise
    except (_a221_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a221_PRESET_TOP_KEYS:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a221_is_valid_preset_token(preset_id):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _VALIDATE_CLEAN_ID(
            preset_id,
            field_name="preset_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except PhiF06GuardError:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_PRESET_ID") from None
    if preset_id in _DICOM_GEOM_KEYS:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_PRESET_ID")

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a221_ALLOWED_PRESET_SOURCES:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a221_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a221_PRESET_ASSUMPTIONS_KEYS:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    assumed_edge = _a221_preset_exact_float(
        assumptions["assumed_flange_edge_thickness_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_a221_MAX_PARAM_MM,
        max_inclusive=True,
    )
    assumed_depth = _a221_preset_exact_float(
        assumptions["assumed_flange_extension_depth_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_a221_MAX_PARAM_MM,
        max_inclusive=True,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_PARAMETERS_SECTION")

    thr_frenum = _a221_preset_exact_float(
        params["min_frenum_clearance_margin_mm"],
        min_value=0.0,
        min_inclusive=True,
        max_value=_MAX_ABS_METRIC,
        max_inclusive=True,
    )
    thr_mental = _a221_preset_exact_float(
        params["min_mental_emergence_clearance_mm"],
        min_value=0.0,
        min_inclusive=True,
        max_value=_MAX_ABS_METRIC,
        max_inclusive=True,
    )
    thr_post = _a221_preset_exact_float(
        params["max_posterior_palatal_overextension_mm"],
        min_value=0.0,
        min_inclusive=True,
        max_value=_MAX_ABS_METRIC,
        max_inclusive=True,
    )
    thr_edge = _a221_preset_exact_float(
        params["min_flange_edge_thickness_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_ABS_METRIC,
        max_inclusive=True,
    )
    thr_depth = _a221_preset_exact_float(
        params["max_flange_extension_depth_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_ABS_METRIC,
        max_inclusive=True,
    )

    try:
        thresholds = _THR_CLS(
            min_frenum_clearance_margin_mm=thr_frenum,
            min_mental_emergence_clearance_mm=thr_mental,
            max_posterior_palatal_overextension_mm=thr_post,
            min_flange_edge_thickness_mm=thr_edge,
            max_flange_extension_depth_mm=thr_depth,
        )
    except (_QC_ERROR_CLS, ValueError, TypeError):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc_preset: INVALID_THRESHOLDS") from None

    return FrenumPalatalExtensionQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_flange_edge_thickness_mm=assumed_edge,
        assumed_flange_extension_depth_mm=assumed_depth,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a221_coerce_adapter_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a221_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _ISFINITE(fv):
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _a221_coerce_adapter_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _a221_MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce exact tuple, list, or 1D non-bool ndarray of length 3 into plain float 3-tuple."""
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
            raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a221_coerce_adapter_float(raw_seq[0], code_prefix),
        _a221_coerce_adapter_float(raw_seq[1], code_prefix),
        _a221_coerce_adapter_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a221_coerce_adapter_polyline(
    value: object,
    code_prefix: str,
) -> Tuple[Tuple[float, float, float], ...]:
    """Coerce tuple/list of 3-vectors or 2D non-bool ndarray (N, 3) into a plain float polyline."""
    vtype = type(value)
    raw_rows: Any
    if vtype is tuple or vtype is list:
        raw_rows = value
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 2
        and callable(getattr(value, "tolist", None))
    ):
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        if (
            type(shape) is not tuple
            or len(shape) != 2
            or shape[1] != 3
            or shape[0] < 2
            or shape[0] > _a221_MAX_POLYLINE_POINTS
            or str(dtype) == "bool"
            or getattr(dtype, "kind", None) not in ("i", "u", "f")
        ):
            raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_POLYLINE")
        raw_rows = value.tolist()  # type: ignore[union-attr]
        if type(raw_rows) is not list:
            raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_POLYLINE")
    else:
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_POLYLINE")

    n_pts = len(raw_rows)
    if n_pts < 2 or n_pts > _a221_MAX_POLYLINE_POINTS:
        raise FrenumPalatalExtensionStepError(f"{code_prefix}: INVALID_POLYLINE")
    return tuple(_a221_coerce_adapter_vec3(pt, code_prefix, max_abs=_a221_MAX_COORD_MM) for pt in raw_rows)


def _a221_parse_relief_structures(
    relief_structures: Optional[Sequence[Any]],
) -> Tuple[Tuple[_a221_RELIEF_SPEC_CLS, ...], int]:
    """Validate optional relief_structures (exact dataclasses or plain dicts) with zero-echo errors."""
    if relief_structures is None:
        return (), 0
    if type(relief_structures) not in (list, tuple):
        raise FrenumPalatalExtensionStepError("relief_structures: MUST_BE_LIST_OR_TUPLE")
    if len(relief_structures) > _a221_MAX_ADAPTER_RELIEF_STRUCTURES:
        raise FrenumPalatalExtensionStepError("relief_structures: MAX_COUNT_EXCEEDED")

    parsed: List[_a221_RELIEF_SPEC_CLS] = []
    seen_keys: Set[str] = set()
    n_mental = 0

    for item in relief_structures:
        if type(item) is _a221_RELIEF_SPEC_CLS:
            try:
                raw_item = _VALIDATE_STRICT_DC(
                    item,
                    _a221_RELIEF_SPEC_FIELDS,
                    label="relief_spec",
                    expected_type=_a221_RELIEF_SPEC_CLS,
                )
                _a221_RELIEF_SPEC_CLS.validate(item)
                rid = _guard_id(raw_item["relief_id"], "relief_id")
            except (_QC_ERROR_CLS, PhiF06GuardError, FrenumPalatalExtensionStepError, ValueError, TypeError):
                raise FrenumPalatalExtensionStepError("relief_structures: INVALID_RELIEF_SPEC") from None
            spec_obj = item
            kind = raw_item["anatomy_kind"]
        elif _plain_string_dict(item):
            if set(item.keys()) != _a221_RELIEF_SPEC_FIELDS:
                raise FrenumPalatalExtensionStepError("relief_structures: INVALID_RELIEF_SPEC")
            try:
                rid = _guard_id(item["relief_id"], "relief_id")
            except FrenumPalatalExtensionStepError:
                raise FrenumPalatalExtensionStepError("relief_structures: INVALID_RELIEF_SPEC") from None
            kind = item["anatomy_kind"]
            if type(kind) is not str or kind not in _ALLOWED_KINDS:
                raise FrenumPalatalExtensionStepError("relief_structures: INVALID_RELIEF_SPEC")
            pts = _a221_coerce_adapter_polyline(item["points_lps"], "relief_structures.points_lps")
            req_mm = _a221_coerce_adapter_float(
                item["required_clearance_mm"], "relief_structures.required_clearance_mm"
            )
            if not (0.0 < req_mm <= _MAX_ABS_METRIC):
                raise FrenumPalatalExtensionStepError("relief_structures: INVALID_RELIEF_SPEC")
            try:
                spec_obj = _a221_RELIEF_SPEC_CLS(
                    relief_id=rid,
                    anatomy_kind=kind,
                    points_lps=pts,
                    required_clearance_mm=req_mm,
                )
            except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError):
                raise FrenumPalatalExtensionStepError("relief_structures: INVALID_RELIEF_SPEC") from None
        else:
            raise FrenumPalatalExtensionStepError("relief_structures: INVALID_RELIEF_SPEC")

        rkey = _canonical_id_key(rid)
        if rkey in seen_keys:
            raise FrenumPalatalExtensionStepError("relief_structures: DUPLICATE_RELIEF_ID")
        seen_keys.add(rkey)
        if kind == _MENTAL_ANATOMY_KIND:
            n_mental += 1
        parsed.append(spec_obj)

    return tuple(parsed), n_mental


def _a221_parse_vibrating_line(vibrating_line: Optional[Any]) -> Optional[_a221_VIB_SPEC_CLS]:
    """Validate optional vibrating_line (exact VibratingLinePlaneSpec or plain dict) with zero-echo errors."""
    if vibrating_line is None:
        return None
    if type(vibrating_line) is _a221_VIB_SPEC_CLS:
        try:
            _VALIDATE_STRICT_DC(
                vibrating_line,
                _a221_VIB_SPEC_FIELDS,
                label="vibrating_line",
                expected_type=_a221_VIB_SPEC_CLS,
            )
            _a221_VIB_SPEC_CLS.validate(vibrating_line)
        except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError):
            raise FrenumPalatalExtensionStepError("vibrating_line: INVALID_VIBRATING_LINE_SPEC") from None
        return vibrating_line
    if _plain_string_dict(vibrating_line):
        keys = set(vibrating_line.keys())
        if keys != _a221_VIB_SPEC_FIELDS and keys != _a221_VIB_SPEC_MIN_FIELDS:
            raise FrenumPalatalExtensionStepError("vibrating_line: INVALID_VIBRATING_LINE_SPEC")
        pt = _a221_coerce_adapter_vec3(
            vibrating_line["plane_point_lps"], "vibrating_line.plane_point_lps", max_abs=_a221_MAX_COORD_MM
        )
        n_raw = _a221_coerce_adapter_vec3(
            vibrating_line["anterior_normal_lps"], "vibrating_line.anterior_normal_lps", max_abs=None
        )
        enf = vibrating_line.get("enforce_posterior_limit", True)
        if type(enf) is not bool:
            raise FrenumPalatalExtensionStepError("vibrating_line: INVALID_VIBRATING_LINE_SPEC")
        try:
            return _a221_VIB_SPEC_CLS(
                plane_point_lps=pt,
                anterior_normal_lps=n_raw,
                enforce_posterior_limit=enf,
            )
        except (_QC_ERROR_CLS, ValueError, TypeError):
            raise FrenumPalatalExtensionStepError("vibrating_line: INVALID_VIBRATING_LINE_SPEC") from None
    raise FrenumPalatalExtensionStepError("vibrating_line: INVALID_VIBRATING_LINE_SPEC")


def _a221_cross_check_seat(
    seat_obj: Any,
    seat_md: Any,
) -> Optional[Tuple[float, float, str, float]]:
    """Verify ``result.guide.seats[i]`` matches ``metadata['guide_parameters']['seats'][i]``."""
    if seat_obj is None:
        if seat_md is not None:
            raise FrenumPalatalExtensionStepError("seats: SEAT_METADATA_MISMATCH")
        return None
    if not _plain_string_dict(seat_md) or set(seat_md.keys()) != _a221_SEAT_DICT_KEYS:
        raise FrenumPalatalExtensionStepError("seats: INVALID_SEAT_METADATA")

    try:
        obj_seat_d = _a221_coerce_adapter_float(getattr(seat_obj, "seat_diameter_mm"), "seats.seat_diameter_mm")
        obj_chan_d = _a221_coerce_adapter_float(getattr(seat_obj, "channel_diameter_mm"), "seats.channel_diameter_mm")
        obj_shoulder = _a221_coerce_adapter_float(
            getattr(seat_obj, "shoulder_from_bottom_mm"), "seats.shoulder_from_bottom_mm"
        )
        obj_opening = getattr(seat_obj, "opening_side")
    except AttributeError:
        raise FrenumPalatalExtensionStepError("seats: INVALID_SEAT_OBJECT") from None

    md_seat_d = _a221_coerce_adapter_float(seat_md["seat_diameter_mm"], "seats.seat_diameter_mm")
    md_chan_d = _a221_coerce_adapter_float(seat_md["channel_diameter_mm"], "seats.channel_diameter_mm")
    md_shoulder = _a221_coerce_adapter_float(
        seat_md["shoulder_from_bottom_mm"], "seats.shoulder_from_bottom_mm"
    )
    md_opening = seat_md["opening_side"]

    if (
        type(obj_opening) is not str
        or obj_opening not in _a221_ALLOWED_OPENING_SIDES
        or type(md_opening) is not str
        or obj_opening != md_opening
    ):
        raise FrenumPalatalExtensionStepError("seats: SEAT_OPENING_MISMATCH")
    if (
        abs(obj_seat_d - md_seat_d) > _a221_SEAT_MATCH_TOL_MM
        or abs(obj_chan_d - md_chan_d) > _a221_SEAT_MATCH_TOL_MM
        or abs(obj_shoulder - md_shoulder) > _a221_SEAT_MATCH_TOL_MM
    ):
        raise FrenumPalatalExtensionStepError("seats: SEAT_PARAMETER_MISMATCH")
    if obj_chan_d <= 0.0 or obj_seat_d <= obj_chan_d or obj_shoulder < 0.0:
        raise FrenumPalatalExtensionStepError("seats: INVALID_SEAT_DIMENSIONS")
    return obj_seat_d, obj_chan_d, obj_opening, obj_shoulder


def _a221_check_source_seat_match(
    seat_info: Optional[Tuple[float, float, str, float]],
    ss_seat: Any,
) -> None:
    if ss_seat is None:
        return
    if seat_info is None:
        raise FrenumPalatalExtensionStepError("sleeve_sources: SEAT_MISMATCH")
    if not _plain_string_dict(ss_seat) or set(ss_seat.keys()) != _a221_SEAT_DICT_KEYS:
        raise FrenumPalatalExtensionStepError("sleeve_sources: INVALID_SEAT_METADATA")
    ss_seat_d = _a221_coerce_adapter_float(ss_seat["seat_diameter_mm"], "sleeve_sources.seat_diameter_mm")
    ss_chan_d = _a221_coerce_adapter_float(ss_seat["channel_diameter_mm"], "sleeve_sources.channel_diameter_mm")
    ss_shoulder = _a221_coerce_adapter_float(
        ss_seat["shoulder_from_bottom_mm"], "sleeve_sources.shoulder_from_bottom_mm"
    )
    ss_opening = ss_seat["opening_side"]
    if (
        type(ss_opening) is not str
        or ss_opening != seat_info[2]
        or abs(ss_seat_d - seat_info[0]) > _a221_SEAT_MATCH_TOL_MM
        or abs(ss_chan_d - seat_info[1]) > _a221_SEAT_MATCH_TOL_MM
        or abs(ss_shoulder - seat_info[3]) > _a221_SEAT_MATCH_TOL_MM
    ):
        raise FrenumPalatalExtensionStepError("sleeve_sources: SEAT_MISMATCH")


def _a221_validate_sleeve_metadata_entry(s_md: Any) -> None:
    """Validate nested ``md['sleeves'][i]`` read-only without mutating metadata."""
    if not _plain_string_dict(s_md) or set(s_md.keys()) != _a221_SLEEVE_PLACEMENT_KEYS:
        raise FrenumPalatalExtensionStepError("sleeves: INVALID_PLACEMENT_ENTRY")
    slv = s_md["sleeve"]
    if not _plain_string_dict(slv) or set(slv.keys()) != _a221_SLEEVE_SPEC_DICT_KEYS:
        raise FrenumPalatalExtensionStepError("sleeves: INVALID_SLEEVE_SPEC_ENTRY")
    inner_d = _a221_coerce_adapter_float(slv["inner_diameter_mm"], "sleeves.inner_diameter_mm")
    outer_d = _a221_coerce_adapter_float(slv["outer_diameter_mm"], "sleeves.outer_diameter_mm")
    height_mm = _a221_coerce_adapter_float(slv["height_mm"], "sleeves.height_mm")
    slv_offset_mm = _a221_coerce_adapter_float(slv["offset_mm"], "sleeves.offset_mm")
    if (
        not (0.0 < inner_d <= _a221_MAX_PARAM_MM)
        or not (inner_d < outer_d <= _a221_MAX_PARAM_MM)
        or not (0.0 < height_mm <= _a221_MAX_PARAM_MM)
        or not (0.0 <= slv_offset_mm <= _a221_MAX_PARAM_MM)
    ):
        raise FrenumPalatalExtensionStepError("sleeves: INVALID_SLEEVE_DIMENSIONS")
    lip = slv["lip"]
    if lip is not None:
        if not _plain_string_dict(lip) or set(lip.keys()) != _a221_LIP_SPEC_DICT_KEYS:
            raise FrenumPalatalExtensionStepError("sleeves: INVALID_LIP_METADATA")
        lip_d = _a221_coerce_adapter_float(lip["diameter_mm"], "sleeves.lip.diameter_mm")
        lip_h = _a221_coerce_adapter_float(lip["height_mm"], "sleeves.lip.height_mm")
        if not (outer_d < lip_d <= _a221_MAX_PARAM_MM) or not (0.0 < lip_h <= _a221_MAX_PARAM_MM):
            raise FrenumPalatalExtensionStepError("sleeves: INVALID_LIP_DIMENSIONS")
    _a221_coerce_adapter_vec3(s_md["platform_lps"], "sleeves.platform_lps")
    _a221_coerce_adapter_vec3(s_md["reference_point_lps"], "sleeves.reference_point_lps")
    _a221_coerce_adapter_vec3(s_md["bottom_center_lps"], "sleeves.bottom_center_lps")
    _a221_coerce_adapter_vec3(s_md["top_center_lps"], "sleeves.top_center_lps")
    axis_raw = _a221_coerce_adapter_vec3(s_md["axis_lps"], "sleeves.axis_lps", max_abs=None)
    if _HYPOT(axis_raw[0], axis_raw[1], axis_raw[2]) == 0.0:
        raise FrenumPalatalExtensionStepError("sleeves.axis_lps: ZERO_OR_NONFINITE_DIRECTION")


def _a221_compute_adapter_reasons(
    *,
    jaw: Optional[str],
    n_relief_structures: int,
    n_mental_emergence_structures: int,
    vibrating_line_provided: bool,
    vibrating_line_enforced: bool,
    relief_survey_verified: bool,
    vibrating_line_verified: bool,
    flange_edge_thickness_assumed: bool,
    flange_extension_depth_assumed: bool,
) -> Tuple[str, ...]:
    """Deterministic ordered adapter reasons shared identically by adapter and formatter (X-D)."""
    reasons: List[str] = []
    if jaw is None:
        reasons.append(_a221_REASON_JAW_UNSPECIFIED)
    if n_relief_structures == 0:
        reasons.append(_a221_REASON_RELIEF_UNSURVEYED)
    elif not relief_survey_verified:
        reasons.append(_a221_REASON_RELIEF_UNVERIFIED)
    if jaw == "lower" and n_mental_emergence_structures == 0:
        reasons.append(_a221_REASON_MENTAL_ABSENT)
    if jaw in ("upper", None) and (not vibrating_line_provided or not vibrating_line_enforced):
        reasons.append(_a221_REASON_VIB_UNMEASURED)
    elif vibrating_line_provided and not vibrating_line_verified:
        reasons.append(_a221_REASON_VIB_UNVERIFIED)
    if flange_edge_thickness_assumed:
        reasons.append(_a221_REASON_EDGE_ASSUMED)
    if flange_extension_depth_assumed:
        reasons.append(_a221_REASON_DEPTH_ASSUMED)
    return tuple(reasons)


def _a221_resolve_effective_verdict(
    upstream_status: str,
    upstream_reasons: Tuple[str, ...],
    adapter_reasons: Tuple[str, ...],
) -> Tuple[str, bool, Tuple[str, ...]]:
    """Shared Wave 27 X-5 downgrade rule (FAIL > UNKNOWN > PASS)."""
    combined: List[str] = []
    seen: Set[str] = set()
    for token in (*upstream_reasons, *adapter_reasons):
        if token not in seen:
            seen.add(token)
            combined.append(token)
    if upstream_status == "FAIL":
        effective_status = "FAIL"
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
    else:
        effective_status = "PASS"
    return effective_status, (effective_status == "PASS"), tuple(combined)


def evaluate_guide_result_frenum_palatal_qc(
    result: Any,
    *,
    jaw: Optional[str] = None,
    relief_structures: Optional[Sequence[Any]] = None,
    vibrating_line: Optional[Any] = None,
    flange_edge_thickness_mm: Optional[Any] = None,
    flange_extension_depth_mm: Optional[Any] = None,
    relief_survey_verified: bool = False,
    vibrating_line_verified: bool = False,
    preset_path: Optional[_a221_Union[_a221_Path, str, _a221_os_mod.PathLike]] = None,
    case_tag: str = "guide_step7_frenum",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-stdlib chairside adapter for V2-160 frenum relief and palatal extension QC.

    - Strictly read-only on ``result.metadata`` and ``review_graph`` (zero metadata echo).
    - Derives jaw from ``md['jaw_orientation']['jaw']`` when present in ``{'upper', 'lower'}``
      and rejects mismatching explicit ``jaw`` or jaw-contradicting landmarks (221-1).
    - Falls back to ``md['guide_parameters']['thickness_mm']`` before preset default when
      ``flange_edge_thickness_mm`` is omitted so thin nominal guides keep honest FAIL (221-2).
    - Returns non-raising ``UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)`` on drill-stop guides (221-4).
    - Enforces Rule-5 anti-forgery attestation and X-5 ``FAIL > UNKNOWN > PASS`` downgrade.
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(
            case_tag,
            field_name="case_tag",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except PhiF06GuardError:
        raise FrenumPalatalExtensionStepError("case_tag: INVALID_CASE_TAG") from None
    if clean_case_tag in _DICOM_GEOM_KEYS:
        raise FrenumPalatalExtensionStepError("case_tag: INVALID_CASE_TAG")

    _inspect_review_graph_readonly(review_graph)

    if type(relief_survey_verified) is not bool:
        raise FrenumPalatalExtensionStepError("relief_survey_verified: INVALID_FLAG_TYPE")
    if type(vibrating_line_verified) is not bool:
        raise FrenumPalatalExtensionStepError("vibrating_line_verified: INVALID_FLAG_TYPE")

    preset = load_frenum_palatal_extension_qc_preset(preset_path)

    explicit_jaw: Optional[str]
    if jaw is None:
        explicit_jaw = None
    elif type(jaw) is str and jaw in _a221_JAW_SYNONYMS:
        explicit_jaw = _a221_JAW_SYNONYMS[jaw]
    else:
        raise FrenumPalatalExtensionStepError("jaw: INVALID_JAW")

    parsed_reliefs, n_mental_parsed = _a221_parse_relief_structures(relief_structures)
    if relief_survey_verified and len(parsed_reliefs) == 0:
        raise FrenumPalatalExtensionStepError("relief_survey_verified: VERIFIED_RELIEF_SURVEY_REQUIRED")

    parsed_vib = _a221_parse_vibrating_line(vibrating_line)
    vib_provided = parsed_vib is not None
    vib_enforced = bool(parsed_vib is not None and parsed_vib.enforce_posterior_limit is True)
    if vibrating_line_verified and not vib_enforced:
        raise FrenumPalatalExtensionStepError("vibrating_line_verified: VERIFIED_VIBRATING_LINE_REQUIRED")

    # Validate GuidePipelineResult structure strictly read-only (X-6).
    guide = getattr(result, "guide", None)
    body = getattr(guide, "body", None)
    seats_guide = getattr(guide, "seats", None)
    md = getattr(result, "metadata", None)
    if guide is None or body is None or not _plain_string_dict(md):
        raise FrenumPalatalExtensionStepError("result: INVALID_GUIDE_RESULT")

    vertices = getattr(body, "vertices", None)
    faces = getattr(body, "faces", None)
    if vertices is None or faces is None:
        raise FrenumPalatalExtensionStepError("result.guide.body: MISSING_MESH")

    gp = md.get("guide_parameters")
    if not _plain_string_dict(gp):
        raise FrenumPalatalExtensionStepError("guide_parameters: INVALID_METADATA")

    n_sleeves_gp = gp.get("n_sleeves")
    if type(n_sleeves_gp) is not int or not (1 <= n_sleeves_gp <= _a221_MAX_GUIDE_SLEEVES):
        raise FrenumPalatalExtensionStepError("guide_parameters.n_sleeves: OUT_OF_RANGE")

    sleeves_md = md.get("sleeves")
    seats_gp = gp.get("seats")
    if (
        type(sleeves_md) is not list
        or type(seats_guide) not in (tuple, list)
        or type(seats_gp) not in (list, tuple)
        or len(sleeves_md) != n_sleeves_gp
        or len(seats_guide) != n_sleeves_gp
        or len(seats_gp) != n_sleeves_gp
    ):
        raise FrenumPalatalExtensionStepError("sleeves: COUNT_OR_TYPE_MISMATCH")

    sleeve_sources = md.get("sleeve_sources")
    if sleeve_sources is not None:
        if (
            type(sleeve_sources) not in (list, tuple)
            or len(sleeve_sources) != n_sleeves_gp
            or any(not _plain_string_dict(entry) for entry in sleeve_sources)
        ):
            raise FrenumPalatalExtensionStepError("sleeve_sources: INVALID_SLEEVE_SOURCES")

    # Opus 221-1: derive jaw from md["jaw_orientation"]["jaw"] when in {"upper", "lower"} and cross-check.
    pipeline_jaw: Optional[str] = None
    jaw_ori = md.get("jaw_orientation")
    if jaw_ori is not None:
        if not _plain_string_dict(jaw_ori):
            raise FrenumPalatalExtensionStepError("jaw_orientation: INVALID_METADATA")
        pipe_jaw_raw = jaw_ori.get("jaw")
        if type(pipe_jaw_raw) is str and pipe_jaw_raw in ("upper", "lower"):
            pipeline_jaw = pipe_jaw_raw

    if pipeline_jaw is not None and explicit_jaw is not None and explicit_jaw != pipeline_jaw:
        raise FrenumPalatalExtensionStepError("jaw: JAW_MISMATCH_WITH_PIPELINE")

    if explicit_jaw is not None and pipeline_jaw is not None:
        effective_jaw: Optional[str] = explicit_jaw
        jaw_source = "caller_and_pipeline"
    elif explicit_jaw is not None:
        effective_jaw = explicit_jaw
        jaw_source = "caller"
    elif pipeline_jaw is not None:
        effective_jaw = pipeline_jaw
        jaw_source = "pipeline"
    else:
        effective_jaw = None
        jaw_source = "unspecified"

    if (effective_jaw == "lower" and vib_enforced) or (effective_jaw == "upper" and n_mental_parsed > 0):
        raise FrenumPalatalExtensionStepError("jaw_landmarks: JAW_LANDMARK_MISMATCH")

    # Validate gp["thickness_mm"] when present and resolve flange thickness/depth (Opus 221-2).
    gp_thickness_mm: Optional[float] = None
    if "thickness_mm" in gp:
        gp_thickness_mm = _a221_coerce_adapter_float(gp["thickness_mm"], "guide_parameters.thickness_mm")
        if not (0.0 < gp_thickness_mm <= _a221_MAX_PARAM_MM):
            raise FrenumPalatalExtensionStepError("guide_parameters.thickness_mm: OUT_OF_RANGE")

    if flange_edge_thickness_mm is not None:
        eff_edge_thickness = _a221_coerce_adapter_float(flange_edge_thickness_mm, "flange_edge_thickness_mm")
        if not (0.0 <= eff_edge_thickness <= _MAX_ABS_METRIC):
            raise FrenumPalatalExtensionStepError("flange_edge_thickness_mm: OUT_OF_RANGE")
        edge_thickness_assumed = False
        edge_thickness_source = "caller"
    elif gp_thickness_mm is not None:
        eff_edge_thickness = gp_thickness_mm
        edge_thickness_assumed = True
        edge_thickness_source = "guide_parameters_thickness_mm"
    else:
        eff_edge_thickness = preset.assumed_flange_edge_thickness_mm
        edge_thickness_assumed = True
        edge_thickness_source = "preset_assumed"

    if flange_extension_depth_mm is not None:
        eff_extension_depth = _a221_coerce_adapter_float(flange_extension_depth_mm, "flange_extension_depth_mm")
        if not (0.0 <= eff_extension_depth <= _MAX_ABS_METRIC):
            raise FrenumPalatalExtensionStepError("flange_extension_depth_mm: OUT_OF_RANGE")
        extension_depth_assumed = False
    else:
        eff_extension_depth = preset.assumed_flange_extension_depth_mm
        extension_depth_assumed = True

    parsed_seats: List[Optional[Tuple[float, float, str, float]]] = []
    for idx in range(n_sleeves_gp):
        _a221_validate_sleeve_metadata_entry(sleeves_md[idx])
        parsed_seats.append(_a221_cross_check_seat(seats_guide[idx], seats_gp[idx]))

    # Opus 221-4 & X-6: detect drill-stop housing and return non-raising UNKNOWN.
    prov = getattr(guide, "provenance", None)
    is_drill_stop = (
        ("drill_stop" in md)
        or (_plain_string_dict(prov) and "drill_stop" in prov)
        or (
            sleeve_sources is not None
            and any(parsed_seats[idx] is not None and sleeve_sources[idx].get("seat") is None for idx in range(n_sleeves_gp))
        )
    )

    if is_drill_stop:
        ds_diag = frenum_palatal_extension_diagnostics((), case_tag=clean_case_tag, review_graph=review_graph)
        ds_reasons: Tuple[str, ...] = (_a221_REASON_DRILL_STOP,)
        return {
            "qc": None,
            "diagnostics": ds_diag,
            "upstream_status": ds_diag["status"],
            "status": "UNKNOWN",
            "passed": False,
            "failure_reasons": ds_reasons,
            "adapter_reasons": ds_reasons,
            "preset_id": preset.preset_id,
            "preset_source": preset.preset_source,
            "jaw": effective_jaw,
            "jaw_source": jaw_source,
            "n_sleeves": n_sleeves_gp,
            "n_relief_structures": len(parsed_reliefs),
            "n_mental_emergence_structures": n_mental_parsed,
            "vibrating_line_provided": vib_provided,
            "vibrating_line_enforced": vib_enforced,
            "caller_attested_relief_survey": relief_survey_verified,
            "caller_attested_vibrating_line": vibrating_line_verified,
            "flange_edge_thickness_assumed": edge_thickness_assumed,
            "flange_edge_thickness_source": edge_thickness_source,
            "flange_extension_depth_assumed": extension_depth_assumed,
            "drill_stop_detected": True,
            "frame": "CBCT_LPS",
            "units": "mm",
            "evidence_tier": "ESTIMATED",
            "review_mode": "draft_ai",
            "requires_doctor_confirmation": True,
            "review_graph_attached": review_graph is not None,
            "review_graph_mutated": False,
            "disclaimer_vi": preset.disclaimer_vi,
        }

    if sleeve_sources is not None:
        for idx in range(n_sleeves_gp):
            _a221_check_source_seat_match(parsed_seats[idx], sleeve_sources[idx].get("seat"))

    try:
        qc = _a221_EVAL_QC(
            vertices,
            faces,
            relief_structures=parsed_reliefs,
            vibrating_line=parsed_vib,
            flange_edge_thickness_mm=eff_edge_thickness,
            flange_extension_depth_mm=eff_extension_depth,
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, ArithmeticError):
        raise FrenumPalatalExtensionStepError("frenum_palatal_extension_qc: EVALUATION_FAILED") from None

    diag = frenum_palatal_extension_diagnostics(
        (qc,),
        case_tag=clean_case_tag,
        review_graph=review_graph,
    )

    if (
        diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
    ):
        raise FrenumPalatalExtensionStepError("diagnostics: GOVERNANCE_INVARIANT_VIOLATION")

    upstream_status = diag["status"]
    upstream_reasons = tuple(diag["failure_reasons"])
    adapter_reasons = _a221_compute_adapter_reasons(
        jaw=effective_jaw,
        n_relief_structures=qc.n_relief_structures,
        n_mental_emergence_structures=qc.n_mental_emergence_structures,
        vibrating_line_provided=vib_provided,
        vibrating_line_enforced=qc.vibrating_line_enforced,
        relief_survey_verified=relief_survey_verified,
        vibrating_line_verified=vibrating_line_verified,
        flange_edge_thickness_assumed=edge_thickness_assumed,
        flange_extension_depth_assumed=extension_depth_assumed,
    )
    effective_status, effective_passed, effective_reasons = _a221_resolve_effective_verdict(
        upstream_status,
        upstream_reasons,
        adapter_reasons,
    )

    return {
        "qc": qc,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "passed": effective_passed,
        "failure_reasons": effective_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "jaw": effective_jaw,
        "jaw_source": jaw_source,
        "n_sleeves": n_sleeves_gp,
        "n_relief_structures": qc.n_relief_structures,
        "n_mental_emergence_structures": qc.n_mental_emergence_structures,
        "vibrating_line_provided": vib_provided,
        "vibrating_line_enforced": qc.vibrating_line_enforced,
        "caller_attested_relief_survey": relief_survey_verified,
        "caller_attested_vibrating_line": vibrating_line_verified,
        "flange_edge_thickness_assumed": edge_thickness_assumed,
        "flange_edge_thickness_source": edge_thickness_source,
        "flange_extension_depth_assumed": extension_depth_assumed,
        "drill_stop_detected": False,
        "frame": "CBCT_LPS",
        "units": "mm",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a221_validate_status_lines(lines: Tuple[str, ...]) -> Optional[str]:
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return None
        try:
            _VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a221_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except PhiF06GuardError:
            return None
    return "\n".join(lines)


def _a221_jaw_phrase(jaw: Optional[str]) -> str:
    if jaw == "upper":
        return "hàm trên"
    if jaw == "lower":
        return "hàm dưới"
    return "chưa xác định hàm"


def format_frenum_palatal_extension_qc_status(
    bundle: Optional[_a221_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for frenum relief and palatal extension QC.

    - Independently re-verifies governance flags, upstream diagnostics, jaw/landmark consistency,
      attestation invariants, recomputed adapter reasons (X-D), and X-5 verdict math.
    - Uses frozen X-A line-1 title, zero slashes/micro symbols, and full F06/PHI validation.
    - Fails closed to static 1-line ``UNKNOWN (QC_UNAVAILABLE)`` on any tamper or error.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a221_Mapping):
        return _a221_UNKNOWN_STATUS

    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    jaw = bundle.get("jaw")
    jaw_source = bundle.get("jaw_source")
    n_sleeves = bundle.get("n_sleeves")
    n_relief = bundle.get("n_relief_structures")
    n_mental = bundle.get("n_mental_emergence_structures")
    vib_provided = bundle.get("vibrating_line_provided")
    vib_enforced = bundle.get("vibrating_line_enforced")
    caller_rel = bundle.get("caller_attested_relief_survey")
    caller_vib = bundle.get("caller_attested_vibrating_line")
    edge_assumed = bundle.get("flange_edge_thickness_assumed")
    edge_source = bundle.get("flange_edge_thickness_source")
    depth_assumed = bundle.get("flange_extension_depth_assumed")
    drill_stop_detected = bundle.get("drill_stop_detected")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    frame = bundle.get("frame")
    units = bundle.get("units")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_doc = bundle.get("requires_doctor_confirmation")

    if (
        type(preset_source) is not str
        or preset_source not in _a221_ALLOWED_PRESET_SOURCES
        or not (jaw is None or (type(jaw) is str and jaw in ("upper", "lower")))
        or type(jaw_source) is not str
        or jaw_source not in _a221_ALLOWED_JAW_SOURCES
        or (jaw is None) != (jaw_source == "unspecified")
        or type(n_sleeves) is not int
        or not (1 <= n_sleeves <= _a221_MAX_GUIDE_SLEEVES)
        or type(n_relief) is not int
        or not (0 <= n_relief <= _a221_MAX_ADAPTER_RELIEF_STRUCTURES)
        or type(n_mental) is not int
        or not (0 <= n_mental <= n_relief)
        or type(vib_provided) is not bool
        or type(vib_enforced) is not bool
        or (vib_enforced and not vib_provided)
        or type(caller_rel) is not bool
        or type(caller_vib) is not bool
        or type(edge_assumed) is not bool
        or type(edge_source) is not str
        or edge_source not in _a221_ALLOWED_EDGE_SOURCES
        or (edge_assumed is False) != (edge_source == "caller")
        or type(depth_assumed) is not bool
        or type(drill_stop_detected) is not bool
        or type(bundle_status) is not str
        or bundle_status not in ("PASS", "FAIL", "UNKNOWN")
        or type(bundle_passed) is not bool
        or type(bundle_reasons) not in (list, tuple)
        or type(bundle_adapter_reasons) not in (list, tuple)
        or type(frame) is not str
        or frame != "CBCT_LPS"
        or type(units) is not str
        or units != "mm"
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or req_doc is not True
    ):
        return _a221_UNKNOWN_STATUS

    # Attestation and jaw-landmark consistency invariants (X-4 & Opus 221-1).
    if (
        (caller_rel and n_relief == 0)
        or (caller_vib and not vib_enforced)
        or (jaw == "lower" and vib_enforced)
        or (jaw == "upper" and n_mental > 0)
    ):
        return _a221_UNKNOWN_STATUS

    try:
        _a221_validate_preset_disclaimer(disclaimer_vi)
    except FrenumPalatalExtensionStepError:
        return _a221_UNKNOWN_STATUS

    diag = bundle.get("diagnostics")
    upstream_status = bundle.get("upstream_status")
    if type(diag) is not dict or type(upstream_status) is not str:
        return _a221_UNKNOWN_STATUS

    if (
        diag.get("diagnostics_kind") != "frenum_palatal_extension_qc"
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
        or diag.get("frame") != "CBCT_LPS"
        or diag.get("units") != "mm"
    ):
        return _a221_UNKNOWN_STATUS

    jaw_txt = _a221_jaw_phrase(jaw)

    if drill_stop_detected:
        if (
            bundle.get("qc") is not None
            or upstream_status != "UNKNOWN"
            or diag.get("status") != "UNKNOWN"
            or diag.get("overall_status") != "UNKNOWN"
            or diag.get("passed") is not False
            or diag.get("n_cases") != 0
            or diag.get("cases") != []
            or diag.get("failure_reasons") != []
            or diag.get("blocking_reasons") != []
            or bundle_status != "UNKNOWN"
            or bundle_passed is not False
            or tuple(bundle_adapter_reasons) != (_a221_REASON_DRILL_STOP,)
            or tuple(bundle_reasons) != (_a221_REASON_DRILL_STOP,)
        ):
            return _a221_UNKNOWN_STATUS

        ds_line1 = (
            f"{_a221_TITLE_PREFIX}: UNKNOWN ({_a221_REASON_DRILL_STOP}) · "
            f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
        )
        ds_line2 = (
            f"Phát hiện cấu hình cữ chặn mũi khoan trên {n_sleeves} ống dẫn · "
            f"Hình học vỏ hốc cữ chặn chưa được mô hình hóa từ metadata ống gốc · "
            f"Lý do: {_a221_REASON_DRILL_STOP}"
        )
        ds_line3 = (
            f"Ngữ cảnh ({jaw_txt}): Không tự động suy diễn khoảng hở phanh môi má lưỡi "
            f"hay giới hạn khẩu cái cho vỏ hốc cữ chặn — cần bác sĩ kiểm tra trực tiếp và xác nhận."
        )
        validated_ds = _a221_validate_status_lines((ds_line1, ds_line2, ds_line3))
        return validated_ds if validated_ds is not None else _a221_UNKNOWN_STATUS

    diag_status = diag.get("status")
    diag_overall = diag.get("overall_status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("failure_reasons")
    diag_blocking = diag.get("blocking_reasons")
    diag_cases = diag.get("cases")

    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or diag_overall != diag_status
        or upstream_status != diag_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or type(diag_reasons) not in (list, tuple)
        or type(diag_blocking) not in (list, tuple)
        or tuple(diag_reasons) != tuple(diag_blocking)
        or any(type(r) is not str or r not in _ALLOWED_REASONS for r in diag_reasons)
        or diag.get("n_cases") != 1
        or type(diag_cases) is not list
        or len(diag_cases) != 1
        or not _plain_string_dict(diag_cases[0])
    ):
        return _a221_UNKNOWN_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (diag_status == "FAIL" and len(diag_reasons) == 0):
        return _a221_UNKNOWN_STATUS

    case_row = diag_cases[0]
    counts = case_row.get("counts")
    metrics = case_row.get("metrics")
    topo_ok = case_row.get("mesh_topology_valid")
    if (
        case_row.get("status") != diag_status
        or case_row.get("passed") is not diag_passed
        or tuple(case_row.get("failure_reasons", ())) != tuple(diag_reasons)
        or type(topo_ok) is not bool
        or case_row.get("vibrating_line_enforced") is not vib_enforced
        or (case_row.get("vibrating_line_normal_unit_lps") is not None) is not vib_provided
        or not _plain_string_dict(counts)
        or counts.get("n_relief_structures") != n_relief
        or counts.get("n_mental_emergence_structures") != n_mental
        or not _plain_string_dict(metrics)
    ):
        return _a221_UNKNOWN_STATUS

    qc_obj = bundle.get("qc")
    if qc_obj is not None:
        if (
            type(qc_obj) is not _QC_CLS
            or qc_obj.status != diag_status
            or qc_obj.passed is not diag_passed
            or qc_obj.failure_reasons != tuple(diag_reasons)
        ):
            return _a221_UNKNOWN_STATUS

    if any(type(r) is not str or r not in _a221_ALLOWED_ADAPTER_REASONS for r in bundle_adapter_reasons):
        return _a221_UNKNOWN_STATUS

    expected_adapter_reasons = _a221_compute_adapter_reasons(
        jaw=jaw,
        n_relief_structures=n_relief,
        n_mental_emergence_structures=n_mental,
        vibrating_line_provided=vib_provided,
        vibrating_line_enforced=vib_enforced,
        relief_survey_verified=caller_rel,
        vibrating_line_verified=caller_vib,
        flange_edge_thickness_assumed=edge_assumed,
        flange_extension_depth_assumed=depth_assumed,
    )
    expected_status, expected_passed, expected_reasons = _a221_resolve_effective_verdict(
        diag_status,
        tuple(diag_reasons),
        expected_adapter_reasons,
    )
    if (
        bundle_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
        or tuple(bundle_reasons) != expected_reasons
    ):
        return _a221_UNKNOWN_STATUS

    flange_thick = metrics.get("flange_edge_thickness_mm")
    flange_depth = metrics.get("flange_extension_depth_mm")
    if (
        type(flange_thick) is not float
        or not _ISFINITE(flange_thick)
        or flange_thick < 0.0
        or type(flange_depth) is not float
        or not _ISFINITE(flange_depth)
        or flange_depth < 0.0
    ):
        return _a221_UNKNOWN_STATUS

    min_fc = metrics.get("min_frenum_clearance_mm")
    min_mc = metrics.get("min_mental_emergence_clearance_mm")
    post_over = metrics.get("posterior_palatal_overextension_mm")
    for opt_val in (min_fc, min_mc, post_over):
        if opt_val is not None and (type(opt_val) is not float or not _ISFINITE(opt_val) or opt_val < 0.0):
            return _a221_UNKNOWN_STATUS
    if not topo_ok and (
        diag_status != "FAIL"
        or tuple(diag_reasons) != ("MESH_TOPOLOGY_INVALID",)
        or min_fc is not None
        or min_mc is not None
        or post_over is not None
    ):
        return _a221_UNKNOWN_STATUS

    status_badge = (
        f"UNKNOWN ({', '.join(expected_reasons)})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"{_a221_TITLE_PREFIX}: {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )
    reasons_suffix = f" · Lý do: {', '.join(expected_reasons)}" if expected_reasons else ""
    if topo_ok:
        fc_txt = f"{min_fc:.2f} mm" if min_fc is not None else "chưa khảo sát"
        mc_txt = f"{min_mc:.2f} mm" if min_mc is not None else "chưa khảo sát"
        po_txt = f"{post_over:.2f} mm" if post_over is not None else "chưa đo"
        line2 = (
            f"Khoảng hở phanh nhỏ nhất: {fc_txt} · "
            f"Khoảng hở lỗ cằm nhỏ nhất: {mc_txt} · "
            f"Vượt quá khẩu cái sau: {po_txt} · "
            f"Bề dày bờ mép: {flange_thick:.2f} mm · "
            f"Độ sâu phủ mép: {flange_depth:.2f} mm{reasons_suffix}"
        )
    else:
        line2 = (
            f"Lưới máng hướng dẫn không hợp lệ về cấu trúc kín đa tạp · "
            f"Bề dày bờ mép: {flange_thick:.2f} mm · "
            f"Độ sâu phủ mép: {flange_depth:.2f} mm{reasons_suffix}"
        )

    if n_relief == 0:
        relief_phrase = "chưa khảo sát mốc phanh môi má lưỡi"
    elif caller_rel:
        relief_phrase = "người gọi tự xác nhận khảo sát mốc mô mềm"
    else:
        relief_phrase = "đã có mốc mô mềm nhưng chưa xác minh khảo sát"

    if jaw == "lower" and not vib_provided:
        vib_phrase = "không áp dụng đường rung khẩu cái cho hàm dưới"
    elif jaw in ("upper", None) and not vib_enforced:
        vib_phrase = "chưa đo hoặc chưa bật giới hạn đường rung khẩu cái"
    elif caller_vib:
        vib_phrase = "người gọi tự xác nhận đường rung khẩu cái"
    else:
        vib_phrase = "đường rung khẩu cái chưa xác minh"

    if not edge_assumed:
        edge_phrase = "bề dày bờ mép do người gọi đo"
    elif edge_source == "guide_parameters_thickness_mm":
        edge_phrase = "bề dày bờ mép tạm dùng bề dày thân máng danh định"
    else:
        edge_phrase = "bề dày bờ mép giả định theo cấu hình ước lượng"

    depth_phrase = (
        "độ sâu phủ mép giả định theo cấu hình ước lượng"
        if depth_assumed
        else "độ sâu phủ mép do người gọi đo"
    )
    line3 = (
        f"Ngữ cảnh ({jaw_txt}): {relief_phrase}, {vib_phrase}, "
        f"{edge_phrase}, {depth_phrase} — cần bác sĩ xác nhận."
    )

    validated = _a221_validate_status_lines((line1, line2, line3))
    return validated if validated is not None else _a221_UNKNOWN_STATUS
