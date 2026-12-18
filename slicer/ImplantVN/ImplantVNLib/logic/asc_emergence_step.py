"""V2-132 (BSP-M5-06 / BSP-M7-05): Chairside Slicer logic wrapper for ASC emergence & ceramic wall QC.

Produces a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON
diagnostics summary combining one or more :class:`ivn.asc_emergence_qc.AscEmergenceQC` results.
Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
``requires_doctor_confirmation=True``, ``phi_free=True``, reuses canonical
:mod:`ivn.phi_f06_guard` directly (zero duplicated regexes), rejects duplicate ``site_id``, and
NEVER mutates ``ReviewGraph``.
"""
from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import fields as _dc_fields
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ivn import review as _review
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "AscEmergenceStepError",
    "AscStepPhiF06Error",
    "asc_emergence_diagnostics",
]


class AscEmergenceStepError(ValueError):
    """Fail-closed error for tampered, PHI/F06-contaminated, or invalid ASC emergence diagnostics."""


class AscStepPhiF06Error(AscEmergenceStepError, PhiF06GuardError):
    """Zero-echo PHI / DICOM / F06 / strict-dataclass guard violation in chairside ASC step."""


_REVIEW_GRAPH = _review.ReviewGraph
_AUDIT_LOG = _review._AuditLogList
_ARTIFACT = _review.Artifact
_LOG_PROPERTY = _REVIEW_GRAPH.__dict__.get("log")
_GRAPH_FIELDS = {
    "a": dict,
    "_events": list,
    "_log_entries": _AUDIT_LOG,
    "_artifact_specs": dict,
    "_chain_bindings": dict,
    "_retired_decision_seals": set,
    "_version_bump_ns": dict,
    "_graph_nonce": str,
}
_ARTIFACT_FIELDS = frozenset(f.name for f in _dc_fields(_ARTIFACT))
_ARTIFACT_STATES = frozenset(_review.ALLOWED)
_LOG_KEYS = _review._REQUIRED_LOG_KEYS
_EVENT_KEYS = _review._REQUIRED_EVENT_KEYS
_CREATE_KEYS = _review._REQUIRED_CREATE_EVENT_KEYS
_RESERVED_NOTE = _review._RESERVED_NOTE_RE


def _storage_layout(cls, fields):
    # Pin absence as well as identity, without resolving any descriptors.
    names = fields | {"__dict__", "__getattribute__", "__getattr__"}
    mro = type.__getattribute__(cls, "__mro__")
    entries = []
    for base in mro:
        if base is object or base is list:
            continue
        namespace = type.__getattribute__(base, "__dict__")
        present = {name: namespace[name] for name in names if name in namespace}
        entries.append((base, present, names.difference(present)))
    return cls, mro, tuple(entries)


_REVIEW_LAYOUTS = (
    _storage_layout(_REVIEW_GRAPH, set(_GRAPH_FIELDS) | {"log", "add", "__deepcopy__"}),
    _storage_layout(_ARTIFACT, _ARTIFACT_FIELDS),
    _storage_layout(_AUDIT_LOG, {
        "_owner", "__iter__", "__len__", "__delitem__", "__setitem__", "pop",
        "clear", "remove", "sort", "reverse", "append", "extend", "insert",
    }),
)


def _check_review_layouts() -> None:
    for cls, expected, entries in _REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise AscEmergenceStepError("review_graph: INVALID_CLASS_LAYOUT")
        # PythonSlicer 3.9 defines list.__getattribute__ natively. Only pin user classes.
        for base, originals, absent in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (not all(type(k) is str for k in namespace)
                    or any(k in namespace for k in absent)
                    or any(k not in namespace or namespace[k] is not v for k, v in originals.items())):
                raise AscEmergenceStepError("review_graph: INVALID_DESCRIPTOR")


def _plain_dict(value: Any) -> bool:
    # A str subclass can run code even during dict-keys equality.
    return type(value) is dict and all(type(k) is str for k in value)


def _validate_review_history(events: list, log: list, specs: dict) -> None:
    if list.__len__(events) != list.__len__(log):
        raise AscEmergenceStepError("review_graph: INVALID_LOG_LENGTH")
    created: Set[str] = set()
    for event, entry in zip(list.__iter__(events), list.__iter__(log)):
        if (not _plain_dict(event) or not _plain_dict(entry) or entry.keys() != _LOG_KEYS
                or type(event.get("op")) is not str):
            raise AscEmergenceStepError("review_graph: INVALID_RECORD")
        create = event["op"] == "create"
        if (event.keys() != (_CREATE_KEYS if create else _EVENT_KEYS)
                or type(event["version"]) is not int or event["version"] < 1):
            raise AscEmergenceStepError("review_graph: INVALID_EVENT")
        for key in _LOG_KEYS:
            value = event[key]
            if key == "from" and value is None and entry[key] is None:
                continue
            if type(value) is not str or type(entry[key]) is not str:
                raise AscEmergenceStepError("review_graph: INVALID_RECORD")
            # ReviewGraph escapes reserved transition notes only in the displayed log.
            if key == "note" and event["op"] == "transition" and _RESERVED_NOTE.fullmatch(value):
                value = f"clinician_note: {value}"
            if entry[key] != value:
                raise AscEmergenceStepError("review_graph: LOG_EVENT_MISMATCH")
        aid = event["artifact"]
        if create:
            deps = event["depends_on"]
            if (aid in created or type(event["kind"]) is not str
                    or (type(deps) is not tuple and type(deps) is not list)
                    or not all(type(dep) is str for dep in deps)
                    or specs.get(aid) != (event["kind"], tuple(deps))):
                raise AscEmergenceStepError("review_graph: INVALID_CREATION")
            created.add(aid)
    if created != specs.keys():
        raise AscEmergenceStepError("review_graph: MISSING_CREATION")


def _validate_review_graph(graph: Any) -> None:
    """Check the V2-138 storage directly, without calling a log descriptor or mutating the graph."""
    module = object.__getattribute__(_review, "__dict__")
    if (type(graph) is not _REVIEW_GRAPH or type(_LOG_PROPERTY) is not property
            or module.get("ReviewGraph") is not _REVIEW_GRAPH
            or module.get("_AuditLogList") is not _AUDIT_LOG or module.get("Artifact") is not _ARTIFACT):
        raise AscEmergenceStepError("review_graph: INVALID_GRAPH_OR_LOG_DESCRIPTOR")
    _check_review_layouts()
    state = object.__getattribute__(graph, "__dict__")
    if (not _plain_dict(state) or state.keys() != _GRAPH_FIELDS.keys()
            or any(type(state[k]) is not cls for k, cls in _GRAPH_FIELDS.items())):
        raise AscEmergenceStepError("review_graph: INVALID_FIELDS")

    artifacts, specs = state["a"], state["_artifact_specs"]
    bumps, nonce = state["_version_bump_ns"], state["_graph_nonce"]
    if (not _plain_dict(artifacts) or not _plain_dict(specs) or artifacts.keys() != specs.keys()
            or not _plain_dict(bumps) or not all(type(ns) is int for ns in bumps.values())
            or not all(type(k) is str for k in state["_retired_decision_seals"])
            or len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce)):
        raise AscEmergenceStepError("review_graph: INVALID_STORAGE")
    for aid, artifact in artifacts.items():
        if type(artifact) is not _ARTIFACT:
            raise AscEmergenceStepError("review_graph: INVALID_ARTIFACT")
        art = object.__getattribute__(artifact, "__dict__")
        if not _plain_dict(art) or art.keys() != _ARTIFACT_FIELDS:
            raise AscEmergenceStepError("review_graph: INVALID_ARTIFACT")
        deps, spec = art["depends_on"], specs[aid]
        if (type(art["id"]) is not str or art["id"] != aid or type(art["kind"]) is not str
                or type(art["state"]) is not str or art["state"] not in _ARTIFACT_STATES
                or type(art["version"]) is not int or art["version"] < 1
                or type(deps) is not list or not all(type(dep) is str for dep in deps)
                or type(spec) is not tuple or len(spec) != 2 or type(spec[0]) is not str
                or type(spec[1]) is not tuple or not all(type(dep) is str for dep in spec[1])
                or spec != (art["kind"], tuple(deps))):
            raise AscEmergenceStepError("review_graph: INVALID_ARTIFACT_SPEC")

    for chain, record in state["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _plain_dict(record):
            raise AscEmergenceStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (type(pair) is not tuple or len(pair) != 2
                    or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1):
                raise AscEmergenceStepError("review_graph: INVALID_BINDING")

    log = state["_log_entries"]
    log_state = object.__getattribute__(log, "__dict__")
    if (not _plain_dict(log_state) or set(log_state.keys()) != {"_owner"}
            or log_state["_owner"] is not graph):
        raise AscEmergenceStepError("review_graph: INVALID_LOG_OWNER")
    _validate_review_history(state["_events"], log, specs)


_MAX_SITES = 64
_MAX_COORD_MM = 1.0e50
_MAX_DIM_MM = 1.0e6
_UNIT_TOL = 1.0e-6
_COLLINEAR_SIN_TOL = 1.0e-8

_ALLOWED_REASONS_ORDER: Tuple[str, ...] = (
    "ASC_ANGLE_EXCEEDED",
    "FACIAL_ESTHETIC_EXIT_VIOLATION",
    "RESTORATIVE_WALL_TOO_THIN",
    "CHANNEL_BLIND_OR_NO_EXIT",
    "CHANNEL_TOO_SHORT",
    "MESH_TOPOLOGY_INVALID",
)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(_ALLOWED_REASONS_ORDER)

_FORBIDDEN_ID_LITERALS: FrozenSet[str] = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
        "true",
        "false",
    }
)


def _canonical_site_id_key(sid: str) -> str:
    """Compute NFKC + Unicode-dash-folded + casefolded key for duplicate ``site_id`` detection."""
    norm = unicodedata.normalize("NFKC", sid)
    folded = "".join(
        "-" if (unicodedata.category(ch) == "Pd" or ch == "\u2212") else ch
        for ch in norm
    )
    return folded.casefold()


def _ulp_tol(thr: float) -> float:
    return 1.0e-9 * max(1.0, abs(thr))


def _clean_tag_str(value: object, field_name: str) -> str:
    try:
        cleaned = validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise AscStepPhiF06Error(str(exc)) from None
    if cleaned.casefold() in _FORBIDDEN_ID_LITERALS:
        raise AscStepPhiF06Error(f"{field_name}: FORBIDDEN_LITERAL_IDENTIFIER")
    return cleaned


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if type(value) is not float:
        raise AscEmergenceStepError(f"{name}: expected exact float")
    if not math.isfinite(value) or abs(value) > max_abs:
        raise AscEmergenceStepError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise AscEmergenceStepError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise AscEmergenceStepError(f"{name}: expected exact int")
    if value < min_value:
        raise AscEmergenceStepError(f"{name}: integer below minimum {min_value}")
    return value


def _exact_coord_vec3(raw_val: Any, name: str) -> List[float]:
    if type(raw_val) is not tuple or len(raw_val) != 3:
        raise AscEmergenceStepError(f"{name}: expected 3-tuple of exact floats")
    return [_exact_float(raw_val[i], f"{name}[{i}]", max_abs=_MAX_COORD_MM) for i in range(3)]


def _exact_unit_vec3(raw_val: Any, name: str) -> List[float]:
    if type(raw_val) is not tuple or len(raw_val) != 3:
        raise AscEmergenceStepError(f"{name}: expected 3-tuple of exact unit floats")
    vals = [_exact_float(raw_val[i], f"{name}[{i}]", max_abs=2.0) for i in range(3)]
    nrm = math.hypot(vals[0], vals[1], vals[2])
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise AscEmergenceStepError(f"{name}: expected unit vector")
    return vals


def _cross_norm3(a: Sequence[float], b: Sequence[float]) -> float:
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    return math.hypot(cx, cy, cz)


def _verify_and_serialize_site_qc(qc: Any, idx: int) -> Tuple[Dict[str, Any], List[str]]:
    """Verify exact class, ``__dict__``, class-level ``.validate()``, and independent mirror algebra."""
    from ivn.asc_emergence_qc import AscEmergenceQC, AscEmergenceQCError

    prefix = f"qc_results[{idx}]"
    expected_fields = frozenset(f.name for f in _dc_fields(AscEmergenceQC))

    try:
        raw = validate_strict_dataclass_dict(
            qc,
            expected_fields,
            label=prefix,
            expected_type=AscEmergenceQC,
        )
    except PhiF06GuardError as exc:
        raise AscStepPhiF06Error(str(exc)) from None

    try:
        AscEmergenceQC.validate(qc)
    except PhiF06GuardError as exc:
        raise AscStepPhiF06Error(str(exc)) from None
    except (AscEmergenceQCError, ValueError, TypeError, OverflowError):
        raise AscEmergenceStepError(f"{prefix}: failed class-level validation") from None

    # Independent monkeypatch-proof re-verification of EVERY governance & algebraic invariant.
    ev_tier = raw["evidence_tier"]
    rev_mode = raw["review_mode"]
    req_doc = raw["requires_doctor_confirmation"]
    if type(ev_tier) is not str or ev_tier != "ESTIMATED":
        raise AscEmergenceStepError(f"{prefix}.evidence_tier: must be 'ESTIMATED'")
    if type(rev_mode) is not str or rev_mode != "draft_ai":
        raise AscEmergenceStepError(f"{prefix}.review_mode: must be 'draft_ai'")
    if type(req_doc) is not bool or req_doc is not True:
        raise AscEmergenceStepError(f"{prefix}.requires_doctor_confirmation: must be True")

    clean_case_id = _clean_tag_str(raw["case_id"], f"{prefix}.case_id")
    clean_site_id = _clean_tag_str(raw["site_id"], f"{prefix}.site_id")

    is_est = raw["is_esthetic_zone"]
    if type(is_est) is not bool:
        raise AscEmergenceStepError(f"{prefix}.is_esthetic_zone: must be exact bool")

    plat = _exact_coord_vec3(raw["platform_lps"], f"{prefix}.platform_lps")
    piv = _exact_coord_vec3(raw["pivot_lps"], f"{prefix}.pivot_lps")
    imp = _exact_unit_vec3(raw["implant_axis_lps"], f"{prefix}.implant_axis_lps")
    asc = _exact_unit_vec3(raw["asc_axis_lps"], f"{prefix}.asc_axis_lps")
    fac = _exact_unit_vec3(raw["facial_normal_lps"], f"{prefix}.facial_normal_lps")

    if _cross_norm3(imp, fac) <= _COLLINEAR_SIN_TOL:
        raise AscEmergenceStepError(f"{prefix}.facial_normal_lps: collinear with implant_axis_lps")

    rad = _exact_float(
        raw["screw_channel_radius_mm"],
        f"{prefix}.screw_channel_radius_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )
    piv_off = _exact_float(
        raw["pivot_offset_coronal_mm"],
        f"{prefix}.pivot_offset_coronal_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    asc_ang = _exact_float(
        raw["asc_angle_deg"],
        f"{prefix}.asc_angle_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=90.0,
    )
    if asc_ang >= 90.0:
        raise AscEmergenceStepError(f"{prefix}.asc_angle_deg: must be < 90.0")

    # Mirror check 1: pivot_lps == platform_lps + pivot_offset_coronal_mm * implant_axis_lps
    # Allow rounding in each stored coordinate independently. A large
    # translation along one axis cannot hide a mismatch on another.
    piv_tol = 1.0e-11 * max(1.0, piv_off)
    if any(
        abs((piv[j] - plat[j]) - piv_off * imp[j])
        > piv_tol + math.ulp(plat[j]) + math.ulp(piv[j])
        for j in range(3)
    ):
        raise AscEmergenceStepError(f"{prefix}.pivot_lps: algebraic pivot mismatch")

    # Mirror check 2: angle(implant_axis_lps, asc_axis_lps) == asc_angle_deg
    sin_ia = _cross_norm3(imp, asc)
    cos_ia = imp[0] * asc[0] + imp[1] * asc[1] + imp[2] * asc[2]
    if abs(math.degrees(math.atan2(sin_ia, cos_ia)) - asc_ang) > 1.0e-5:
        raise AscEmergenceStepError(f"{prefix}.asc_axis_lps: tilt angle mismatch")

    max_ang = _exact_float(
        raw["max_allowed_asc_angle_deg"],
        f"{prefix}.max_allowed_asc_angle_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=90.0,
    )
    if max_ang >= 90.0:
        raise AscEmergenceStepError(f"{prefix}.max_allowed_asc_angle_deg: must be < 90.0")
    min_fac = _exact_float(
        raw["min_facial_margin_from_incisal_mm"],
        f"{prefix}.min_facial_margin_from_incisal_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    min_wall_req = _exact_float(
        raw["min_ceramic_wall_thickness_mm"],
        f"{prefix}.min_ceramic_wall_thickness_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )
    max_cos_req = _exact_float(
        raw["max_exit_facial_cos"],
        f"{prefix}.max_exit_facial_cos",
        allow_negative=True,
        allow_zero=True,
        max_abs=1.0,
    )
    min_len_req = _exact_float(
        raw["min_channel_length_mm"],
        f"{prefix}.min_channel_length_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )

    topo_ok = raw["mesh_topology_valid"]
    exits_ok = raw["channel_exits_crown"]
    if type(topo_ok) is not bool or type(exits_ok) is not bool:
        raise AscEmergenceStepError(f"{prefix}: mesh_topology_valid/channel_exits_crown must be exact bool")

    n_wv = _exact_int(raw["n_welded_vertices"], f"{prefix}.n_welded_vertices", min_value=0)
    n_cf = _exact_int(raw["n_crown_faces"], f"{prefix}.n_crown_faces", min_value=0)

    status = raw["status"]
    passed = raw["passed"]
    if type(passed) is not bool:
        raise AscEmergenceStepError(f"{prefix}.passed: must be exact bool")
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise AscEmergenceStepError(f"{prefix}.status: must be 'PASS' or 'FAIL'")

    try:
        reasons_t = validate_closed_failure_reasons(
            raw["failure_reasons"],
            _ALLOWED_REASONS,
            field_name=f"{prefix}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise AscStepPhiF06Error(str(exc)) from None
    reasons = list(reasons_t)

    angle_exceeded = asc_ang > max_ang + _ulp_tol(max_ang)
    exp_reasons: List[str] = []
    if angle_exceeded:
        exp_reasons.append("ASC_ANGLE_EXCEEDED")

    exit_pt_out: Optional[List[float]]
    exit_nrm_out: Optional[List[float]]
    exit_cos_out: Optional[float]
    fac_mrg_out: Optional[float]
    ch_len_out: Optional[float]
    min_wall_out: Optional[float]

    if not topo_ok:
        if exits_ok is not False:
            raise AscEmergenceStepError(f"{prefix}: channel_exits_crown must be False on invalid mesh topology")
        if (
            raw["exit_point_lps"] is not None
            or raw["exit_normal_lps"] is not None
            or raw["exit_facial_cos"] is not None
            or raw["facial_incisal_margin_mm"] is not None
            or raw["channel_length_mm"] is not None
            or raw["min_wall_thickness_mm"] is not None
        ):
            raise AscEmergenceStepError(f"{prefix}: metrics must be None on invalid mesh topology")
        exp_reasons.append("MESH_TOPOLOGY_INVALID")
        exit_pt_out = None
        exit_nrm_out = None
        exit_cos_out = None
        fac_mrg_out = None
        ch_len_out = None
        min_wall_out = None
    elif not exits_ok:
        if n_wv < 4 or n_cf < 4 or (n_cf % 2 != 0) or n_cf < 2 * n_wv - 4:
            raise AscEmergenceStepError(
                f"{prefix}: valid closed 2-manifold crown requires >= 4 vertices, even >= 4 faces, and F >= 2V - 4"
            )
        if (
            raw["exit_point_lps"] is not None
            or raw["exit_normal_lps"] is not None
            or raw["exit_facial_cos"] is not None
            or raw["facial_incisal_margin_mm"] is not None
            or raw["channel_length_mm"] is not None
            or raw["min_wall_thickness_mm"] is not None
        ):
            raise AscEmergenceStepError(f"{prefix}: metrics must be None on blind/non-exiting channel")
        exp_reasons.append("CHANNEL_BLIND_OR_NO_EXIT")
        exit_pt_out = None
        exit_nrm_out = None
        exit_cos_out = None
        fac_mrg_out = None
        ch_len_out = None
        min_wall_out = None
    else:
        if n_wv < 4 or n_cf < 4 or (n_cf % 2 != 0) or n_cf < 2 * n_wv - 4:
            raise AscEmergenceStepError(
                f"{prefix}: valid closed 2-manifold crown requires >= 4 vertices, even >= 4 faces, and F >= 2V - 4"
            )
        exit_pt_out = _exact_coord_vec3(raw["exit_point_lps"], f"{prefix}.exit_point_lps")
        exit_nrm_out = _exact_unit_vec3(raw["exit_normal_lps"], f"{prefix}.exit_normal_lps")
        exit_cos_out = _exact_float(
            raw["exit_facial_cos"],
            f"{prefix}.exit_facial_cos",
            allow_negative=True,
            allow_zero=True,
            max_abs=1.0,
        )
        fac_mrg_out = _exact_float(
            raw["facial_incisal_margin_mm"],
            f"{prefix}.facial_incisal_margin_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_COORD_MM,
        )
        ch_len_out = _exact_float(
            raw["channel_length_mm"],
            f"{prefix}.channel_length_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_COORD_MM,
        )
        min_wall_out = _exact_float(
            raw["min_wall_thickness_mm"],
            f"{prefix}.min_wall_thickness_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_COORD_MM,
        )

        dot_na = exit_nrm_out[0] * asc[0] + exit_nrm_out[1] * asc[1] + exit_nrm_out[2] * asc[2]
        if dot_na <= 1.0e-6:
            raise AscEmergenceStepError(f"{prefix}: exit_normal_lps must point along +asc_axis_lps")

        exp_cos = max(-1.0, min(1.0, exit_nrm_out[0] * fac[0] + exit_nrm_out[1] * fac[1] + exit_nrm_out[2] * fac[2]))
        if abs(exit_cos_out - exp_cos) > 1.0e-6:
            raise AscEmergenceStepError(f"{prefix}: exit_facial_cos mismatch")

        dx = exit_pt_out[0] - piv[0]
        dy = exit_pt_out[1] - piv[1]
        dz = exit_pt_out[2] - piv[2]
        s_ray = dx * asc[0] + dy * asc[1] + dz * asc[2]
        # Project endpoint rounding bounds onto the ray, then propagate
        # that axial uncertainty back into each perpendicular residual.
        coord_err = [math.ulp(piv[j]) + math.ulp(exit_pt_out[j]) for j in range(3)]
        axial_err = sum(abs(asc[j]) * coord_err[j] for j in range(3))
        if s_ray <= 0.0:
            raise AscEmergenceStepError(f"{prefix}: exit_point_lps must lie strictly forward along +asc_axis_lps")
        if s_ray < ch_len_out - 1.0e-6 * max(1.0, ch_len_out) - axial_err:
            raise AscEmergenceStepError(f"{prefix}: exit_point_lps axial distance < channel_length_mm")
        ray_tol = 1.0e-11 * max(1.0, ch_len_out, abs(s_ray))
        if any(
            abs(delta - s_ray * asc[j]) > ray_tol + coord_err[j] + abs(asc[j]) * axial_err
            for j, delta in enumerate((dx, dy, dz))
        ):
            raise AscEmergenceStepError(f"{prefix}: exit_point_lps off bore centerline")

        if is_est and (
            exit_cos_out > max_cos_req + _ulp_tol(max_cos_req)
            or fac_mrg_out < min_fac - _ulp_tol(min_fac)
        ):
            exp_reasons.append("FACIAL_ESTHETIC_EXIT_VIOLATION")
        if min_wall_out < min_wall_req - _ulp_tol(min_wall_req):
            exp_reasons.append("RESTORATIVE_WALL_TOO_THIN")
        if ch_len_out < min_len_req - _ulp_tol(min_len_req):
            exp_reasons.append("CHANNEL_TOO_SHORT")

    exp_passed = len(exp_reasons) == 0
    exp_status = "PASS" if exp_passed else "FAIL"
    if reasons != exp_reasons or passed is not exp_passed or status != exp_status:
        raise AscEmergenceStepError(f"{prefix}: independent algebraic cross-check failed")

    row: Dict[str, Any] = {
        "case_id": clean_case_id,
        "site_id": clean_site_id,
        "status": status,
        "passed": passed,
        "is_esthetic_zone": is_est,
        "platform_lps": plat,
        "pivot_lps": piv,
        "implant_axis_lps": imp,
        "asc_axis_lps": asc,
        "facial_normal_lps": fac,
        "screw_channel_radius_mm": rad,
        "pivot_offset_coronal_mm": piv_off,
        "asc_angle_deg": asc_ang,
        "mesh_topology_valid": topo_ok,
        "channel_exits_crown": exits_ok,
        "n_welded_vertices": n_wv,
        "n_crown_faces": n_cf,
        "exit_point_lps": exit_pt_out,
        "exit_normal_lps": exit_nrm_out,
        "exit_facial_cos": exit_cos_out,
        "facial_incisal_margin_mm": fac_mrg_out,
        "channel_length_mm": ch_len_out,
        "min_wall_thickness_mm": min_wall_out,
        "thresholds": {
            "max_allowed_asc_angle_deg": max_ang,
            "min_facial_margin_from_incisal_mm": min_fac,
            "min_ceramic_wall_thickness_mm": min_wall_req,
            "max_exit_facial_cos": max_cos_req,
            "min_channel_length_mm": min_len_req,
        },
        "failure_reasons": reasons,
    }
    return row, reasons


def asc_emergence_diagnostics(
    qc_results: Sequence[Any],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a read-only, tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON summary.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, rejects duplicate ``site_id``,
    and NEVER mutates ``review_graph``.
    """
    clean_tag = _clean_tag_str(case_tag, "case_tag")

    if review_graph is not None:
        _validate_review_graph(review_graph)

    if type(qc_results) not in (list, tuple):
        raise AscEmergenceStepError("qc_results: must be an exact list or tuple of AscEmergenceQC")
    if len(qc_results) > _MAX_SITES:
        raise AscEmergenceStepError(f"qc_results: exceeds maximum site count ({_MAX_SITES})")

    site_rows: List[Dict[str, Any]] = []
    seen_site_ids: Set[str] = set()
    blocking_reasons_set: Set[str] = set()
    n_passed = 0
    n_failed = 0
    min_wall_overall: Optional[float] = None
    max_angle_overall: Optional[float] = None
    max_facial_cos_overall: Optional[float] = None
    min_facial_margin_overall: Optional[float] = None

    for idx, qc in enumerate(qc_results):
        row, reasons = _verify_and_serialize_site_qc(qc, idx)
        sid_key = _canonical_site_id_key(row["site_id"])
        if sid_key in seen_site_ids:
            raise AscEmergenceStepError(f"duplicate site_id at qc_results[{idx}]")
        seen_site_ids.add(sid_key)
        site_rows.append(row)

        if row["status"] == "PASS":
            n_passed += 1
        else:
            n_failed += 1

        blocking_reasons_set.update(reasons)

        ang = row["asc_angle_deg"]
        if max_angle_overall is None or ang > max_angle_overall:
            max_angle_overall = ang

        mw = row["min_wall_thickness_mm"]
        if mw is not None and (min_wall_overall is None or mw < min_wall_overall):
            min_wall_overall = mw

        fc = row["exit_facial_cos"]
        if fc is not None and (max_facial_cos_overall is None or fc > max_facial_cos_overall):
            max_facial_cos_overall = fc

        fm = row["facial_incisal_margin_mm"]
        if fm is not None and (min_facial_margin_overall is None or fm < min_facial_margin_overall):
            min_facial_margin_overall = fm

    blocking_reasons: List[str] = [r for r in _ALLOWED_REASONS_ORDER if r in blocking_reasons_set]

    if not site_rows:
        overall_status = "UNKNOWN"
    elif n_failed > 0:
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "diagnostics_kind": "asc_emergence_and_ceramic_wall_qc",
        "case_tag": clean_tag,
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "n_sites": len(site_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "min_wall_thickness_mm_overall": min_wall_overall,
        "max_asc_angle_deg_overall": max_angle_overall,
        "max_exit_facial_cos_overall": max_facial_cos_overall,
        "min_facial_incisal_margin_mm_overall": min_facial_margin_overall,
        "blocking_reasons": blocking_reasons,
        "sites": site_rows,
    }

    try:
        validate_clean_nested_payload(payload)
    except PhiF06GuardError as exc:
        raise AscStepPhiF06Error(str(exc)) from None

    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload


# ---------------------------------------------------------------------------
# Wave 27 Slice 1 (#214): Hardened zero-echo preset loader, EditPose chairside
# adapter & clinical-honesty status formatter for V2-132 ASC emergence QC
# ---------------------------------------------------------------------------

from collections.abc import Mapping as _a214_Mapping
import os as _a214_os
from pathlib import Path as _a214_Path
import stat as _a214_stat
import sys as _a214_sys
from typing import Union as _a214_Union

from ivn.asc_emergence_qc import (
    AscEmergenceQC as _a214_QC_CLS,
    AscEmergenceQCError as _a214_QC_ERROR_CLS,
    AscEmergenceThresholds as _a214_THR_CLS,
    AscImplantSiteSpec as _a214_SITE_SPEC_CLS,
    AscPhiF06Error as _a214_QC_PHI_ERROR_CLS,
    evaluate_asc_emergence_qc as _a214_EVAL_QC,
)

_a214_JSON_LOADS = json.loads
_a214_JSON_DECODE_ERROR = json.JSONDecodeError
_a214_ISFINITE = math.isfinite
_a214_COPYSIGN = math.copysign
_a214_HYPOT = math.hypot
_a214_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a214_VALIDATE_CLEAN_ID = validate_clean_identifier
_a214_CLEAN_TAG_STR = _clean_tag_str
_a214_VALIDATE_RG = _validate_review_graph
_a214_CROSS_NORM3 = _cross_norm3
_a214_DIAG_FN = asc_emergence_diagnostics
_a214_ALLOWED_UPSTREAM_REASONS_ORDER: Tuple[str, ...] = _ALLOWED_REASONS_ORDER
_a214_ALLOWED_UPSTREAM_REASONS: FrozenSet[str] = _ALLOWED_REASONS

DEFAULT_ASC_EMERGENCE_QC_PRESET: _a214_Path = (
    _a214_Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "asc_emergence_qc_ivn.json"
)

_a214_MAX_PRESET_BYTES: int = 65536
_a214_MAX_DISCLAIMER_CHARS: int = 1024
_a214_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a214_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a214_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "assumed_screw_channel_radius_mm",
        "assumed_pivot_offset_coronal_mm",
        "assumed_asc_angle_deg",
        "esthetic_zone_max_tooth_number",
    }
)
_a214_PRESET_PARAMETER_KEYS: FrozenSet[str] = frozenset(
    {
        "max_allowed_asc_angle_deg",
        "min_facial_margin_from_incisal_mm",
        "min_ceramic_wall_thickness_mm",
        "max_exit_facial_cos",
        "min_channel_length_mm",
    }
)
_a214_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
        "intc",
        "uintc",
        "longlong",
        "ulonglong",
    }
)
_a214_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a214_MIN_DIRECTION_NORM: float = 1.0e-12
_a214_VALID_PERMANENT_FDI: FrozenSet[int] = frozenset(
    (
        11, 12, 13, 14, 15, 16, 17, 18,
        21, 22, 23, 24, 25, 26, 27, 28,
        31, 32, 33, 34, 35, 36, 37, 38,
        41, 42, 43, 44, 45, 46, 47, 48,
    )
)

_a214_REASON_CROWN_UNVERIFIED: str = "CROWN_CAD_MESH_UNVERIFIED"
_a214_REASON_TIBASE_ASSUMED: str = "TIBASE_CHANNEL_GEOMETRY_ASSUMED"
_a214_REASON_ASC_ANGLE_UNCONFIRMED: str = "ASC_CHANNEL_ANGLE_UNCONFIRMED"
_a214_REASON_ASC_HEX_UNCONFIRMED: str = "ASC_HEX_AZIMUTH_UNCONFIRMED"
_a214_REASON_FACIAL_ASSUMED: str = "FACIAL_NORMAL_ASSUMED_FROM_CBCT_AXES"
_a214_REASON_ESTHETIC_UNCONFIRMED: str = "ESTHETIC_ZONE_UNCONFIRMED"

_a214_ADAPTER_REASON_ORDER: Tuple[str, ...] = (
    _a214_REASON_CROWN_UNVERIFIED,
    _a214_REASON_TIBASE_ASSUMED,
    _a214_REASON_ASC_ANGLE_UNCONFIRMED,
    _a214_REASON_ASC_HEX_UNCONFIRMED,
    _a214_REASON_FACIAL_ASSUMED,
    _a214_REASON_ESTHETIC_UNCONFIRMED,
)
_a214_ADAPTER_REASON_SET: FrozenSet[str] = frozenset(_a214_ADAPTER_REASON_ORDER)

# Closed F06-clean display map covering all upstream and adapter reason codes.
_a214_REASON_DISPLAY: Dict[str, str] = {
    code: code for code in (_a214_ALLOWED_UPSTREAM_REASONS_ORDER + _a214_ADAPTER_REASON_ORDER)
}

_a214_STATUS_TITLE: str = "QC kênh vít bẻ góc (ASC) và vách sứ phục hình"
_a214_FAIL_LABEL: str = f"{_a214_STATUS_TITLE}: FAIL"
_a214_FAIL_QC_STATUS: str = (
    f"{_a214_FAIL_LABEL} · ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)
_a214_UNKNOWN_QC_STATUS: str = (
    f"{_a214_STATUS_TITLE}: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_ASC_EMERGENCE_QC_PRESET",
    "AscEmergenceQCPreset",
    "load_asc_emergence_qc_preset",
    "evaluate_chairside_asc_emergence_qc",
    "format_asc_emergence_qc_status",
]


class AscEmergenceQCPreset:
    """Validated immutable chairside preset for V2-132 ASC emergence & ceramic wall QC.

    Implemented as a plain ``__slots__`` class (standalone-safe under unregistered
    ``importlib.util.spec_from_file_location`` loading with ``from __future__ import annotations``).
    """

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "assumed_screw_channel_radius_mm",
        "assumed_pivot_offset_coronal_mm",
        "assumed_asc_angle_deg",
        "esthetic_zone_max_tooth_number",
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
        thresholds: _a214_THR_CLS,
        assumed_screw_channel_radius_mm: float,
        assumed_pivot_offset_coronal_mm: float,
        assumed_asc_angle_deg: float,
        esthetic_zone_max_tooth_number: int,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        if type(self) is not AscEmergenceQCPreset:
            raise AscEmergenceStepError("asc_emergence_qc_preset: SUBCLASS_FORBIDDEN")
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(
            self, "assumed_screw_channel_radius_mm", assumed_screw_channel_radius_mm
        )
        object.__setattr__(
            self, "assumed_pivot_offset_coronal_mm", assumed_pivot_offset_coronal_mm
        )
        object.__setattr__(self, "assumed_asc_angle_deg", assumed_asc_angle_deg)
        object.__setattr__(
            self, "esthetic_zone_max_tooth_number", esthetic_zone_max_tooth_number
        )
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(
            self, "requires_doctor_confirmation", requires_doctor_confirmation
        )

    def _as_tuple(self) -> Tuple[Any, ...]:
        return tuple(
            object.__getattribute__(self, fname)
            for fname in AscEmergenceQCPreset.__slots__
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("frozen preset instance")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("frozen preset instance")

    def __eq__(self, other: object) -> bool:
        if type(other) is not AscEmergenceQCPreset:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{fname}={object.__getattribute__(self, fname)!r}"
            for fname in AscEmergenceQCPreset.__slots__
        )
        return f"AscEmergenceQCPreset({parts})"


def _a214_clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _a214_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a214_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a214_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a214_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a214_reject_non_finite_preset_constant(_token: str) -> Any:
    raise AscEmergenceStepError("asc_emergence_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a214_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise AscEmergenceStepError("asc_emergence_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a214_preset_exact_float(
    value: object,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_DIM_MM,
) -> float:
    """Validate built-in int or float (rejecting bool, subclasses, NaN, Inf, -0.0)."""
    if type(value) not in (int, float):
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise AscEmergenceStepError("asc_emergence_qc_preset: NUMERIC_OVERFLOW") from None
    if not _a214_ISFINITE(fv):
        raise AscEmergenceStepError("asc_emergence_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a214_COPYSIGN(1.0, fv) < 0.0:
        raise AscEmergenceStepError("asc_emergence_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_abs:
        raise AscEmergenceStepError("asc_emergence_qc_preset: PARAMETER_OUT_OF_RANGE")
    if not allow_negative:
        if allow_zero:
            if fv < 0.0:
                raise AscEmergenceStepError(
                    "asc_emergence_qc_preset: NEGATIVE_PARAMETER_REJECTED"
                )
        else:
            if fv <= 0.0:
                raise AscEmergenceStepError(
                    "asc_emergence_qc_preset: NON_POSITIVE_PARAMETER_REJECTED"
                )
    elif not allow_zero and fv == 0.0:
        raise AscEmergenceStepError("asc_emergence_qc_preset: ZERO_PARAMETER_REJECTED")
    return _a214_clean_zero(fv)


def _a214_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a214_MAX_DISCLAIMER_CHARS:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_DISCLAIMER")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_DISCLAIMER")
    try:
        return _a214_VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a214_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a214_PHI_F06_GUARD_ERROR:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_DISCLAIMER") from None


def _a214_is_macos_root_alias(path: _a214_Path) -> bool:
    return (
        _a214_sys.platform == "darwin"
        and path.is_absolute()
        and str(path) in ("/var", "/tmp", "/etc")
    )


def _a214_assert_not_symlink_or_junction(cur: _a214_Path) -> None:
    if _a214_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise AscEmergenceStepError("asc_emergence_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a214_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise AscEmergenceStepError("asc_emergence_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a214_os.lstat(cur)
    except AscEmergenceStepError:
        raise
    except OSError:
        raise AscEmergenceStepError("asc_emergence_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a214_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a214_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise AscEmergenceStepError("asc_emergence_qc_preset: SYMLINK_PATH_REJECTED")


def _a214_assert_no_symlink_chain(path: _a214_Path) -> None:
    """Reject symlinks or junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a214_Path] = None
        for part in path.parts:
            cur = _a214_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a214_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a214_Path.cwd() / path
        except OSError:
            raise AscEmergenceStepError(
                "asc_emergence_qc_preset: UNREADABLE_PRESET_FILE"
            ) from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a214_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a214_assert_not_symlink_or_junction(cur_abs)


def _a214_read_regular_preset_text(path: _a214_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a214_assert_no_symlink_chain(path)
    try:
        lst = _a214_os.lstat(path)
    except OSError:
        raise AscEmergenceStepError("asc_emergence_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a214_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a214_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a214_stat.S_ISREG(lst.st_mode)
    ):
        raise AscEmergenceStepError("asc_emergence_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a214_MAX_PRESET_BYTES:
        raise AscEmergenceStepError("asc_emergence_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a214_os.lstat(resolved)
    except OSError:
        raise AscEmergenceStepError("asc_emergence_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a214_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a214_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a214_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise AscEmergenceStepError("asc_emergence_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a214_MAX_PRESET_BYTES:
        raise AscEmergenceStepError("asc_emergence_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a214_os.O_RDONLY | getattr(_a214_os, "O_NOFOLLOW", 0)
    try:
        fd = _a214_os.open(_a214_os.fspath(path), flags)
    except OSError:
        raise AscEmergenceStepError("asc_emergence_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a214_os.fstat(fd)
        if (
            not _a214_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a214_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a214_os.read(fd, _a214_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a214_MAX_PRESET_BYTES:
                raise AscEmergenceStepError("asc_emergence_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except AscEmergenceStepError:
        raise
    except OSError:
        raise AscEmergenceStepError("asc_emergence_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a214_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_UTF8") from None


def load_asc_emergence_qc_preset(
    preset_path: Optional[_a214_Union[_a214_Path, str, _a214_os.PathLike]] = None,
) -> AscEmergenceQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/asc_emergence_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_ASC_EMERGENCE_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise AscEmergenceStepError("asc_emergence_qc_preset: EMPTY_PRESET_PATH")
        path = _a214_Path(preset_path)
    elif isinstance(preset_path, _a214_os.PathLike):
        try:
            raw_fspath = _a214_os.fspath(preset_path)
        except (TypeError, ValueError, RuntimeError):
            raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise AscEmergenceStepError("asc_emergence_qc_preset: EMPTY_PRESET_PATH")
        path = _a214_Path(raw_fspath)
    else:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_PRESET_PATH")

    text = _a214_read_regular_preset_text(path)
    try:
        raw = _a214_JSON_LOADS(
            text,
            parse_constant=_a214_reject_non_finite_preset_constant,
            object_pairs_hook=_a214_reject_duplicate_preset_keys,
        )
    except AscEmergenceStepError:
        raise
    except (_a214_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise AscEmergenceStepError("asc_emergence_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a214_PRESET_TOP_KEYS:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise AscEmergenceStepError("asc_emergence_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a214_is_valid_preset_token(preset_id):
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _a214_VALIDATE_CLEAN_ID(
            preset_id,
            field_name="preset_id",
            ascii_only=False,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a214_PHI_F06_GUARD_ERROR:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a214_ALLOWED_PRESET_SOURCES:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise AscEmergenceStepError("asc_emergence_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise AscEmergenceStepError("asc_emergence_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise AscEmergenceStepError("asc_emergence_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise AscEmergenceStepError("asc_emergence_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise AscEmergenceStepError("asc_emergence_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a214_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a214_PRESET_ASSUMPTIONS_KEYS:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    assumed_radius = _a214_preset_exact_float(
        assumptions["assumed_screw_channel_radius_mm"],
        allow_negative=False,
        allow_zero=False,
        max_abs=10.0,
    )
    assumed_pivot = _a214_preset_exact_float(
        assumptions["assumed_pivot_offset_coronal_mm"],
        allow_negative=False,
        allow_zero=True,
        max_abs=20.0,
    )
    assumed_angle = _a214_preset_exact_float(
        assumptions["assumed_asc_angle_deg"],
        allow_negative=False,
        allow_zero=True,
        max_abs=89.0,
    )
    if assumed_angle != 0.0:
        raise AscEmergenceStepError("asc_emergence_qc_preset: ASSUMED_ASC_ANGLE_MUST_BE_ZERO")

    esthetic_max_tooth = assumptions["esthetic_zone_max_tooth_number"]
    if type(esthetic_max_tooth) is not int or esthetic_max_tooth < 1 or esthetic_max_tooth > 8:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_ESTHETIC_ZONE_CUTOFF")

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _a214_PRESET_PARAMETER_KEYS:
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_PARAMETERS_SECTION")

    max_ang = _a214_preset_exact_float(
        params["max_allowed_asc_angle_deg"],
        allow_negative=False,
        allow_zero=True,
        max_abs=90.0,
    )
    if max_ang >= 90.0:
        raise AscEmergenceStepError("asc_emergence_qc_preset: PARAMETER_OUT_OF_RANGE")
    min_fac = _a214_preset_exact_float(
        params["min_facial_margin_from_incisal_mm"],
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    min_wall = _a214_preset_exact_float(
        params["min_ceramic_wall_thickness_mm"],
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )
    max_cos = _a214_preset_exact_float(
        params["max_exit_facial_cos"],
        allow_negative=True,
        allow_zero=True,
        max_abs=1.0,
    )
    min_len = _a214_preset_exact_float(
        params["min_channel_length_mm"],
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )

    try:
        thresholds = _a214_THR_CLS(
            max_allowed_asc_angle_deg=max_ang,
            min_facial_margin_from_incisal_mm=min_fac,
            min_ceramic_wall_thickness_mm=min_wall,
            max_exit_facial_cos=max_cos,
            min_channel_length_mm=min_len,
        )
    except (
        _a214_QC_ERROR_CLS,
        _a214_QC_PHI_ERROR_CLS,
        _a214_PHI_F06_GUARD_ERROR,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
    ):
        raise AscEmergenceStepError("asc_emergence_qc_preset: INVALID_THRESHOLDS") from None

    return AscEmergenceQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_screw_channel_radius_mm=assumed_radius,
        assumed_pivot_offset_coronal_mm=assumed_pivot,
        assumed_asc_angle_deg=assumed_angle,
        esthetic_zone_max_tooth_number=esthetic_max_tooth,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a214_coerce_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (no numpy import)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise AscEmergenceStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy")
        and vtype.__name__ in _a214_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise AscEmergenceStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (ValueError, TypeError, ArithmeticError, AttributeError, RuntimeError):
        raise AscEmergenceStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if type(fv) is not float or not _a214_ISFINITE(fv):
        raise AscEmergenceStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _a214_clean_zero(fv)


def _a214_coerce_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce tuple, list, or 1D non-bool ndarray of shape (3,) into a plain float 3-tuple."""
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
            raise AscEmergenceStepError(f"{code_prefix}: INVALID_VEC3")
        try:
            raw_seq = value.tolist()  # type: ignore[union-attr]
        except (ValueError, TypeError, AttributeError, RuntimeError):
            raise AscEmergenceStepError(f"{code_prefix}: INVALID_VEC3") from None
        if type(raw_seq) is not list:
            raise AscEmergenceStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise AscEmergenceStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise AscEmergenceStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a214_coerce_float(raw_seq[0], code_prefix),
        _a214_coerce_float(raw_seq[1], code_prefix),
        _a214_coerce_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise AscEmergenceStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a214_normalize_dir(
    vec: Tuple[float, float, float],
    code_prefix: str,
) -> Tuple[float, float, float]:
    """Max-scaled overflow-safe direction normalization (safe up to 1e308)."""
    vmax = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    if not _a214_ISFINITE(vmax) or vmax <= _a214_MIN_DIRECTION_NORM:
        raise AscEmergenceStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = vec[0] / vmax, vec[1] / vmax, vec[2] / vmax
    sn = _a214_HYPOT(sx, sy, sz)
    if not _a214_ISFINITE(sn) or sn <= 0.0:
        raise AscEmergenceStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = sx / sn, sy / sn, sz / sn
    if not (_a214_ISFINITE(ux) and _a214_ISFINITE(uy) and _a214_ISFINITE(uz)):
        raise AscEmergenceStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (_a214_clean_zero(ux), _a214_clean_zero(uy), _a214_clean_zero(uz))


def _a214_dedup_reasons(reasons: Sequence[str]) -> Tuple[str, ...]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in reasons:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _a214_assumed_facial_normal_from_fdi(fdi: int) -> Tuple[float, float, float]:
    """CBCT_LPS (+L, +P, +S) quadrant facial-normal estimate from permanent FDI.

    Anterior teeth (x1, x2, and canines x3 approximated as purely anterior) map to
    ``(0.0, -1.0, 0.0)``; right posterior (quadrants 1, 4) maps to ``(-1.0, 0.0, 0.0)``;
    left posterior (quadrants 2, 3) maps to ``(1.0, 0.0, 0.0)``.
    """
    tooth_num = fdi % 10
    quadrant = fdi // 10
    if tooth_num in (1, 2, 3):
        return (0.0, -1.0, 0.0)
    if quadrant in (1, 4):
        return (-1.0, 0.0, 0.0)
    return (1.0, 0.0, 0.0)


def evaluate_chairside_asc_emergence_qc(
    pose: Any,
    crown_vertices_lps: Any,
    crown_faces: Any,
    *,
    site_fdi: Optional[int] = None,
    site_id: Optional[str] = None,
    facial_normal_lps: Optional[Sequence[float]] = None,
    measured_screw_channel_radius_mm: Optional[float] = None,
    measured_pivot_offset_coronal_mm: Optional[float] = None,
    asc_angle_deg: Optional[float] = None,
    asc_tilt_direction_lps: Optional[Sequence[float]] = None,
    is_esthetic_zone: Optional[bool] = None,
    crown_cad_verified: bool = False,
    preset_path: Optional[_a214_Union[_a214_Path, str, _a214_os.PathLike]] = None,
    case_tag: str = "step6_asc_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-stdlib chairside adapter from ``EditPose`` + crown mesh to V2-132 ASC emergence QC.

    - Takes site identity strictly from ``site_fdi`` / ``site_id`` kwargs (never reads
      ``pose.fdi`` or ``pose.site_id``).
    - Negates normalized ``EditPose.axis_lps`` (platform -> apex) to coronal
      ``AscImplantSiteSpec.implant_axis_lps`` (apical -> coronal).
    - When ``facial_normal_lps`` is omitted, estimates facial normal from permanent FDI
      in ``CBCT_LPS`` (+L, +P, +S), approximating canines (x3) as purely anterior
      ``(0, -1, 0)``, marks ``exit_facial_cos_assumed=True`` and
      ``facial_incisal_margin_assumed=True``, and emits
      ``FACIAL_NORMAL_ASSUMED_FROM_CBCT_AXES``.
    - Rule-5 downgrade: emits ``ESTHETIC_ZONE_UNCONFIRMED`` whenever
      ``is_esthetic_zone is None`` (even when ``site_fdi`` is given), plus adapter reasons
      for unverified crown CAD, assumed Ti-base channel geometry, unconfirmed ASC angle,
      and unconfirmed hex azimuth when ``asc_angle_deg > 0`` without tilt direction.
      Preserves upstream ``FAIL``, downgrades upstream ``PASS`` to ``UNKNOWN`` if any
      adapter reason is active, and never mutates ``review_graph``.
    """
    try:
        clean_case_tag = _a214_CLEAN_TAG_STR(case_tag, "case_tag")
    except (
        AscEmergenceStepError,
        _a214_PHI_F06_GUARD_ERROR,
        ValueError,
        TypeError,
        AttributeError,
        RuntimeError,
    ):
        raise AscEmergenceStepError("case_tag: INVALID_CASE_TAG") from None

    if type(crown_cad_verified) is not bool:
        raise AscEmergenceStepError("crown_cad_verified: INVALID_FLAG_TYPE")
    if is_esthetic_zone is not None and type(is_esthetic_zone) is not bool:
        raise AscEmergenceStepError("is_esthetic_zone: INVALID_FLAG_TYPE")

    if review_graph is not None:
        _a214_VALIDATE_RG(review_graph)

    preset = load_asc_emergence_qc_preset(preset_path)

    # Site identity strictly from kwargs (Opus 214-1: no pose.fdi / pose.site_id fallback).
    if site_fdi is not None and site_id is not None:
        raise AscEmergenceStepError("site_id: AMBIGUOUS_SITE_ID")
    if site_fdi is not None:
        if type(site_fdi) is not int or site_fdi not in _a214_VALID_PERMANENT_FDI:
            raise AscEmergenceStepError("site_fdi: INVALID_PERMANENT_FDI")
        resolved_fdi: Optional[int] = site_fdi
        resolved_site_id = f"FDI-{site_fdi}"
    elif site_id is not None:
        if type(site_id) is not str:
            raise AscEmergenceStepError("site_id: INVALID_SITE_ID")
        try:
            resolved_site_id = _a214_CLEAN_TAG_STR(site_id, "site_id")
        except (
            AscEmergenceStepError,
            _a214_PHI_F06_GUARD_ERROR,
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
        ):
            raise AscEmergenceStepError("site_id: INVALID_SITE_ID") from None
        resolved_fdi = None
    else:
        resolved_fdi = None
        resolved_site_id = "SITE-UNCONFIRMED"

    if pose is None:
        raise AscEmergenceStepError("pose: INVALID_POSE")
    try:
        raw_plat = getattr(pose, "platform_lps")
        raw_axis = getattr(pose, "axis_lps")
    except (ValueError, TypeError, ArithmeticError, LookupError, AttributeError, RuntimeError):
        raise AscEmergenceStepError("pose: INVALID_POSE") from None

    platform_lps = _a214_coerce_vec3(raw_plat, "pose.platform_lps", max_abs=_MAX_COORD_MM)
    axis_raw = _a214_coerce_vec3(raw_axis, "pose.axis_lps", max_abs=None)
    axis_unit = _a214_normalize_dir(axis_raw, "pose.axis_lps")
    # EditPose.axis_lps points platform -> apex; negate to coronal (apical -> coronal).
    implant_axis_lps: Tuple[float, float, float] = (
        _a214_clean_zero(-axis_unit[0]),
        _a214_clean_zero(-axis_unit[1]),
        _a214_clean_zero(-axis_unit[2]),
    )

    if facial_normal_lps is None:
        facial_normal_assumed = True
        if resolved_fdi is None:
            raise AscEmergenceStepError("facial_normal_lps: MISSING_FACIAL_NORMAL")
        eff_facial_normal = _a214_assumed_facial_normal_from_fdi(resolved_fdi)
    else:
        facial_normal_assumed = False
        fac_raw = _a214_coerce_vec3(facial_normal_lps, "facial_normal_lps", max_abs=None)
        eff_facial_normal = _a214_normalize_dir(fac_raw, "facial_normal_lps")

    if _a214_CROSS_NORM3(implant_axis_lps, eff_facial_normal) <= _COLLINEAR_SIN_TOL:
        raise AscEmergenceStepError("facial_normal_lps: COLLINEAR_FACIAL_NORMAL")

    if is_esthetic_zone is None:
        esthetic_zone_confirmed = False
        eff_is_esthetic_zone = (
            (resolved_fdi % 10) <= preset.esthetic_zone_max_tooth_number
            if resolved_fdi is not None
            else True
        )
    else:
        esthetic_zone_confirmed = True
        eff_is_esthetic_zone = is_esthetic_zone

    if measured_screw_channel_radius_mm is None:
        eff_radius = preset.assumed_screw_channel_radius_mm
        radius_measured = False
    else:
        eff_radius = _a214_coerce_float(
            measured_screw_channel_radius_mm, "measured_screw_channel_radius_mm"
        )
        if eff_radius <= 0.0 or eff_radius > _MAX_DIM_MM:
            raise AscEmergenceStepError("measured_screw_channel_radius_mm: OUT_OF_RANGE")
        radius_measured = True

    if measured_pivot_offset_coronal_mm is None:
        eff_pivot = preset.assumed_pivot_offset_coronal_mm
        pivot_measured = False
    else:
        eff_pivot = _a214_coerce_float(
            measured_pivot_offset_coronal_mm, "measured_pivot_offset_coronal_mm"
        )
        if eff_pivot < 0.0 or eff_pivot > _MAX_DIM_MM:
            raise AscEmergenceStepError("measured_pivot_offset_coronal_mm: OUT_OF_RANGE")
        pivot_measured = True

    tibase_channel_geometry_measured = radius_measured and pivot_measured

    if asc_angle_deg is None:
        eff_asc_angle = preset.assumed_asc_angle_deg
        asc_angle_confirmed = False
    else:
        eff_asc_angle = _a214_coerce_float(asc_angle_deg, "asc_angle_deg")
        if eff_asc_angle < 0.0 or eff_asc_angle >= 90.0:
            raise AscEmergenceStepError("asc_angle_deg: OUT_OF_RANGE")
        asc_angle_confirmed = True

    eff_tilt_dir: Optional[Tuple[float, float, float]]
    if asc_tilt_direction_lps is None:
        eff_tilt_dir = None
    else:
        tilt_raw = _a214_coerce_vec3(
            asc_tilt_direction_lps, "asc_tilt_direction_lps", max_abs=None
        )
        eff_tilt_dir = _a214_normalize_dir(tilt_raw, "asc_tilt_direction_lps")
        if _a214_CROSS_NORM3(implant_axis_lps, eff_tilt_dir) <= _COLLINEAR_SIN_TOL:
            raise AscEmergenceStepError("asc_tilt_direction_lps: COLLINEAR_TILT_DIRECTION")

    asc_hex_azimuth_confirmed = (eff_asc_angle == 0.0) or (eff_tilt_dir is not None)

    try:
        site_spec = _a214_SITE_SPEC_CLS(
            site_id=resolved_site_id,
            platform_lps=platform_lps,
            implant_axis_lps=implant_axis_lps,
            facial_normal_lps=eff_facial_normal,
            screw_channel_radius_mm=eff_radius,
            pivot_offset_coronal_mm=eff_pivot,
            asc_angle_deg=eff_asc_angle,
            asc_tilt_direction_lps=eff_tilt_dir,
            is_esthetic_zone=eff_is_esthetic_zone,
        )
    except (
        _a214_QC_ERROR_CLS,
        _a214_QC_PHI_ERROR_CLS,
        _a214_PHI_F06_GUARD_ERROR,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
    ):
        raise AscEmergenceStepError("asc_emergence_qc: INVALID_SITE_SPEC") from None

    try:
        qc = _a214_EVAL_QC(
            site_spec,
            crown_vertices_lps,
            crown_faces,
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except (
        _a214_QC_ERROR_CLS,
        _a214_QC_PHI_ERROR_CLS,
        _a214_PHI_F06_GUARD_ERROR,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
    ):
        raise AscEmergenceStepError("asc_emergence_qc: EVALUATION_FAILED") from None

    try:
        diag = _a214_DIAG_FN((qc,), case_tag=clean_case_tag, review_graph=review_graph)
    except AscEmergenceStepError:
        raise
    except (
        _a214_QC_ERROR_CLS,
        _a214_QC_PHI_ERROR_CLS,
        _a214_PHI_F06_GUARD_ERROR,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
    ):
        raise AscEmergenceStepError("asc_emergence_qc: DIAGNOSTICS_FAILED") from None

    upstream_status = diag["status"]
    upstream_reasons: Tuple[str, ...] = tuple(diag["blocking_reasons"])

    adapter_reason_list: List[str] = []
    if not crown_cad_verified:
        adapter_reason_list.append(_a214_REASON_CROWN_UNVERIFIED)
    if not tibase_channel_geometry_measured:
        adapter_reason_list.append(_a214_REASON_TIBASE_ASSUMED)
    if not asc_angle_confirmed:
        adapter_reason_list.append(_a214_REASON_ASC_ANGLE_UNCONFIRMED)
    if not asc_hex_azimuth_confirmed:
        adapter_reason_list.append(_a214_REASON_ASC_HEX_UNCONFIRMED)
    if facial_normal_assumed:
        adapter_reason_list.append(_a214_REASON_FACIAL_ASSUMED)
    if not esthetic_zone_confirmed:
        adapter_reason_list.append(_a214_REASON_ESTHETIC_UNCONFIRMED)
    adapter_reasons: Tuple[str, ...] = tuple(adapter_reason_list)

    if upstream_status == "FAIL":
        effective_status = "FAIL"
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
    else:
        effective_status = "PASS"
    effective_passed = effective_status == "PASS"
    failure_reasons = _a214_dedup_reasons(upstream_reasons + adapter_reasons)

    return {
        "qc": qc,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "effective_status": effective_status,
        "passed": effective_passed,
        "failure_reasons": failure_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "case_tag": clean_case_tag,
        "site_id": resolved_site_id,
        "site_fdi": resolved_fdi,
        "caller_attested_crown_cad": crown_cad_verified,
        "tibase_channel_geometry_measured": tibase_channel_geometry_measured,
        "screw_channel_radius_measured": radius_measured,
        "pivot_offset_measured": pivot_measured,
        "asc_angle_confirmed": asc_angle_confirmed,
        "asc_hex_azimuth_confirmed": asc_hex_azimuth_confirmed,
        "facial_normal_assumed": facial_normal_assumed,
        "esthetic_zone_confirmed": esthetic_zone_confirmed,
        "exit_facial_cos_assumed": facial_normal_assumed,
        "facial_incisal_margin_assumed": facial_normal_assumed,
        "is_esthetic_zone": eff_is_esthetic_zone,
        "screw_channel_radius_mm": eff_radius,
        "pivot_offset_coronal_mm": eff_pivot,
        "asc_angle_deg": eff_asc_angle,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a214_validate_formatted_lines(lines: Sequence[str]) -> Optional[str]:
    for line in lines:
        if type(line) is not str or not line or len(line) > _a214_MAX_DISCLAIMER_CHARS:
            return None
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return None
        try:
            _a214_VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a214_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a214_PHI_F06_GUARD_ERROR:
            return None
    return "\n".join(lines)


def _a214_map_display_reasons(reasons: Sequence[str]) -> Optional[Tuple[str, ...]]:
    out: List[str] = []
    for code in reasons:
        mapped = _a214_REASON_DISPLAY.get(code)
        if mapped is None:
            return None
        out.append(mapped)
    return tuple(out)


def format_asc_emergence_qc_status(
    bundle: Optional[_a214_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for V2-132 ASC emergence QC.

    - Independently re-verifies all governance tags, measurement/attestation flags,
      assumption flags (``exit_facial_cos_assumed``, ``facial_incisal_margin_assumed``),
      upstream ``diagnostics``, and Rule-5 downgrade consistency.
    - Renders ``chưa đo (giả định)`` for exit cosine and facial-incisal margin whenever
      computed under an assumed CBCT-axis facial normal.
    - Returns static ``UNKNOWN (QC_UNAVAILABLE)`` on ``None``, ``error_code``, or tamper.
    - If a tamper-verified ``FAIL`` bundle fails display F06 checks, falls back to static
      ``FAIL`` status (never masking a verified ``FAIL`` as ``UNKNOWN``).
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a214_Mapping):
        return _a214_UNKNOWN_QC_STATUS

    diag = bundle.get("diagnostics")
    upstream_status = bundle.get("upstream_status")
    bundle_status = bundle.get("status")
    bundle_eff_status = bundle.get("effective_status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    preset_source = bundle.get("preset_source")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_confirm = bundle.get("requires_doctor_confirmation")
    site_id = bundle.get("site_id")
    site_fdi = bundle.get("site_fdi")
    disclaimer_vi = bundle.get("disclaimer_vi")

    cad_verified = bundle.get("caller_attested_crown_cad")
    tibase_measured = bundle.get("tibase_channel_geometry_measured")
    radius_measured = bundle.get("screw_channel_radius_measured")
    pivot_measured = bundle.get("pivot_offset_measured")
    asc_angle_confirmed = bundle.get("asc_angle_confirmed")
    asc_hex_confirmed = bundle.get("asc_hex_azimuth_confirmed")
    facial_assumed = bundle.get("facial_normal_assumed")
    esthetic_confirmed = bundle.get("esthetic_zone_confirmed")
    exit_cos_assumed = bundle.get("exit_facial_cos_assumed")
    facial_margin_assumed = bundle.get("facial_incisal_margin_assumed")
    is_esthetic = bundle.get("is_esthetic_zone")

    bundle_rad = bundle.get("screw_channel_radius_mm")
    bundle_piv = bundle.get("pivot_offset_coronal_mm")
    bundle_ang = bundle.get("asc_angle_deg")

    if (
        type(diag) is not dict
        or type(upstream_status) is not str
        or upstream_status not in ("PASS", "FAIL")
        or type(bundle_status) is not str
        or type(bundle_eff_status) is not str
        or bundle_eff_status != bundle_status
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
        or type(preset_source) is not str
        or preset_source not in _a214_ALLOWED_PRESET_SOURCES
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or req_confirm is not True
        or type(site_id) is not str
        or (
            site_fdi is not None
            and (type(site_fdi) is not int or site_fdi not in _a214_VALID_PERMANENT_FDI)
        )
        or type(cad_verified) is not bool
        or type(tibase_measured) is not bool
        or type(radius_measured) is not bool
        or type(pivot_measured) is not bool
        or type(asc_angle_confirmed) is not bool
        or type(asc_hex_confirmed) is not bool
        or type(facial_assumed) is not bool
        or type(esthetic_confirmed) is not bool
        or type(exit_cos_assumed) is not bool
        or type(facial_margin_assumed) is not bool
        or type(is_esthetic) is not bool
        or type(bundle_rad) is not float
        or not _a214_ISFINITE(bundle_rad)
        or bundle_rad <= 0.0
        or bundle_rad > _MAX_DIM_MM
        or type(bundle_piv) is not float
        or not _a214_ISFINITE(bundle_piv)
        or bundle_piv < 0.0
        or bundle_piv > _MAX_DIM_MM
        or type(bundle_ang) is not float
        or not _a214_ISFINITE(bundle_ang)
        or bundle_ang < 0.0
        or bundle_ang >= 90.0
    ):
        return _a214_UNKNOWN_QC_STATUS

    if (
        tibase_measured is not (radius_measured and pivot_measured)
        or exit_cos_assumed is not facial_assumed
        or facial_margin_assumed is not facial_assumed
    ):
        return _a214_UNKNOWN_QC_STATUS

    if site_fdi is not None and site_id != f"FDI-{site_fdi}":
        return _a214_UNKNOWN_QC_STATUS
    if facial_assumed and site_fdi is None:
        return _a214_UNKNOWN_QC_STATUS
    if bundle_ang == 0.0 and not asc_hex_confirmed:
        return _a214_UNKNOWN_QC_STATUS
    if not asc_angle_confirmed and bundle_ang != 0.0:
        return _a214_UNKNOWN_QC_STATUS

    try:
        _a214_validate_preset_disclaimer(disclaimer_vi)
        clean_site_id = _a214_CLEAN_TAG_STR(site_id, "site_id")
    except (AscEmergenceStepError, _a214_PHI_F06_GUARD_ERROR):
        return _a214_UNKNOWN_QC_STATUS
    if clean_site_id != site_id:
        return _a214_UNKNOWN_QC_STATUS

    if any(type(r) is not str for r in bundle_reasons) or any(
        type(r) is not str for r in bundle_adapter_reasons
    ):
        return _a214_UNKNOWN_QC_STATUS

    diag_status = diag.get("status")
    diag_overall = diag.get("overall_status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("blocking_reasons")
    diag_sites = diag.get("sites")

    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or diag_status != upstream_status
        or diag_overall != diag_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
        or diag.get("n_sites") != 1
        or type(diag_sites) is not list
        or len(diag_sites) != 1
        or type(diag_sites[0]) is not dict
        or not isinstance(diag_reasons, (list, tuple))
        or any(
            type(r) is not str or r not in _a214_ALLOWED_UPSTREAM_REASONS
            for r in diag_reasons
        )
    ):
        return _a214_UNKNOWN_QC_STATUS

    if (diag_status == "PASS" and len(diag_reasons) != 0) or (
        diag_status == "FAIL" and len(diag_reasons) == 0
    ):
        return _a214_UNKNOWN_QC_STATUS

    site = diag_sites[0]
    site_reasons = site.get("failure_reasons")
    topo_ok = site.get("mesh_topology_valid")
    exits_ok = site.get("channel_exits_crown")
    site_ang = site.get("asc_angle_deg")
    site_rad = site.get("screw_channel_radius_mm")
    site_piv = site.get("pivot_offset_coronal_mm")

    if (
        site.get("site_id") != site_id
        or site.get("status") != diag_status
        or site.get("passed") is not diag_passed
        or site.get("is_esthetic_zone") is not is_esthetic
        or not isinstance(site_reasons, (list, tuple))
        or tuple(site_reasons) != tuple(diag_reasons)
        or type(topo_ok) is not bool
        or type(exits_ok) is not bool
        or (not topo_ok and exits_ok)
        or type(site_ang) is not float
        or not _a214_ISFINITE(site_ang)
        or site_ang != bundle_ang
        or type(site_rad) is not float
        or not _a214_ISFINITE(site_rad)
        or site_rad != bundle_rad
        or type(site_piv) is not float
        or not _a214_ISFINITE(site_piv)
        or site_piv != bundle_piv
    ):
        return _a214_UNKNOWN_QC_STATUS

    exit_cos = site.get("exit_facial_cos")
    fac_mrg = site.get("facial_incisal_margin_mm")
    ch_len = site.get("channel_length_mm")
    min_wall = site.get("min_wall_thickness_mm")

    if topo_ok and exits_ok:
        if (
            type(exit_cos) is not float
            or not _a214_ISFINITE(exit_cos)
            or abs(exit_cos) > 1.0
            or type(fac_mrg) is not float
            or not _a214_ISFINITE(fac_mrg)
            or fac_mrg < 0.0
            or type(ch_len) is not float
            or not _a214_ISFINITE(ch_len)
            or ch_len <= 0.0
            or type(min_wall) is not float
            or not _a214_ISFINITE(min_wall)
            or min_wall < 0.0
        ):
            return _a214_UNKNOWN_QC_STATUS
    else:
        if (
            exit_cos is not None
            or fac_mrg is not None
            or ch_len is not None
            or min_wall is not None
        ):
            return _a214_UNKNOWN_QC_STATUS

    # Independently recompute Rule-5 downgrade verdict.
    exp_adapter_list: List[str] = []
    if not cad_verified:
        exp_adapter_list.append(_a214_REASON_CROWN_UNVERIFIED)
    if not tibase_measured:
        exp_adapter_list.append(_a214_REASON_TIBASE_ASSUMED)
    if not asc_angle_confirmed:
        exp_adapter_list.append(_a214_REASON_ASC_ANGLE_UNCONFIRMED)
    if not asc_hex_confirmed:
        exp_adapter_list.append(_a214_REASON_ASC_HEX_UNCONFIRMED)
    if facial_assumed:
        exp_adapter_list.append(_a214_REASON_FACIAL_ASSUMED)
    if not esthetic_confirmed:
        exp_adapter_list.append(_a214_REASON_ESTHETIC_UNCONFIRMED)
    exp_adapter = tuple(exp_adapter_list)
    exp_combined = _a214_dedup_reasons(tuple(diag_reasons) + exp_adapter)

    if diag_status == "FAIL":
        exp_status = "FAIL"
        exp_passed = False
    elif len(exp_adapter) > 0:
        exp_status = "UNKNOWN"
        exp_passed = False
    else:
        exp_status = "PASS"
        exp_passed = True

    if (
        bundle_status != exp_status
        or bundle_passed is not exp_passed
        or tuple(bundle_adapter_reasons) != exp_adapter
        or tuple(bundle_reasons) != exp_combined
    ):
        return _a214_UNKNOWN_QC_STATUS

    # Tamper verification passed; map reason codes via closed display table.
    disp_adapter = _a214_map_display_reasons(exp_adapter)
    disp_combined = _a214_map_display_reasons(exp_combined)
    if disp_adapter is None or disp_combined is None:
        return _a214_FAIL_QC_STATUS if exp_status == "FAIL" else _a214_UNKNOWN_QC_STATUS

    if exp_status == "FAIL":
        line1 = (
            f"{_a214_FAIL_LABEL} · ESTIMATED · draft_ai · "
            f"nguồn {preset_source} · cần bác sĩ xác nhận"
        )
    elif exp_status == "UNKNOWN":
        line1 = (
            f"{_a214_STATUS_TITLE}: UNKNOWN ({', '.join(disp_adapter)}) · "
            f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
        )
    else:
        line1 = (
            f"{_a214_STATUS_TITLE}: PASS · ESTIMATED · draft_ai · "
            f"nguồn {preset_source} · cần bác sĩ xác nhận"
        )

    angle_tag = f"{site_ang:.1f} độ" if asc_angle_confirmed else f"{site_ang:.1f} độ (giả định)"
    if not topo_ok:
        metrics_body = "Lưới mão không hợp lệ về cấu trúc (chưa đo)"
    elif not exits_ok:
        metrics_body = "Kênh vít không thoát bề mặt mão (chưa đo)"
    else:
        if exit_cos_assumed or facial_margin_assumed:
            cos_txt = "chưa đo (giả định)"
            mrg_txt = "chưa đo (giả định)"
        else:
            cos_txt = f"{exit_cos:.2f}"
            mrg_txt = f"{fac_mrg:.2f} mm"
        metrics_body = (
            f"Vách sứ nhỏ nhất: {min_wall:.2f} mm · "
            f"Chiều dài kênh: {ch_len:.2f} mm · "
            f"Cos mặt ngoài: {cos_txt} · "
            f"Lề thẩm mỹ rìa cắn: {mrg_txt}"
        )

    reasons_suffix = f" · Lý do: {', '.join(disp_combined)}" if disp_combined else ""
    line2 = f"Vị trí: {site_id} · Góc ASC: {angle_tag} · {metrics_body}{reasons_suffix}"

    notes: List[str] = []
    if not cad_verified:
        notes.append("lưới mão xem trước chưa xác minh CAD sau cùng")
    if not tibase_measured:
        notes.append(
            f"kênh vít giả định bán kính {site_rad:.2f} mm và tâm xoay {site_piv:.2f} mm"
        )
    if not asc_angle_confirmed:
        notes.append("góc bẻ kênh vít lấy mặc định 0.0 độ")
    if not asc_hex_confirmed:
        notes.append("chưa khai báo hướng nghiêng lục giác nội trụ cho góc ASC")
    if facial_assumed:
        notes.append("pháp tuyến mặt ngoài giả định theo trục CBCT")
    if not esthetic_confirmed:
        notes.append("vùng thẩm mỹ chưa được bác sĩ xác nhận")

    if exp_status == "FAIL" and len(disp_adapter) > 0:
        line3 = (
            f"FAIL tính trên giá trị giả định ({', '.join(disp_adapter)}): "
            f"{'; '.join(notes)} — cần bác sĩ xác nhận."
        )
    elif len(notes) > 0:
        line3 = f"Giả định chưa xác minh: {'; '.join(notes)} — cần bác sĩ xác nhận."
    else:
        line3 = (
            f"Thông số thực tế tại ghế đã khai báo (kênh vít {site_rad:.2f} mm, "
            f"tâm xoay {site_piv:.2f} mm, CAD đã xác minh, vùng thẩm mỹ "
            f"{'có' if is_esthetic else 'không'}) — vẫn cần bác sĩ kiểm tra và xác nhận."
        )

    formatted = _a214_validate_formatted_lines((line1, line2, line3))
    if formatted is None:
        return _a214_FAIL_QC_STATUS if exp_status == "FAIL" else _a214_UNKNOWN_QC_STATUS
    return formatted
