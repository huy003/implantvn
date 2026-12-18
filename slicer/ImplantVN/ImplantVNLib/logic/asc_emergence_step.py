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
