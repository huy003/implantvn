"""V2-149 (BSP-M6-10): Chairside 3D Slicer logic wrapper for SLA/DLP surgical guide
build-plate orientation, intaglio-/sleeve-bore-free support placement & overhang QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Security & governance invariants:
- Strictly read-only: NEVER mutates ``ReviewGraph`` (no transitions, versions, or log entries).
- Captures private class, guard, and stdlib bindings at
  module load, validates exact runtime types & ``__dict__`` snapshots via canonical
  ``ivn.phi_f06_guard``, and independently recomputes build-envelope fit, failure reasons,
  status, and pass flag directly from validated snapshots (cannot be bypassed by
  monkeypatching ``.validate()``, ``ivn.phi_f06_guard``, or ``json.dumps``).
- Enforces ``allow_nan=False`` JSON serialization and nested PHI/F06 clean-payload scan.
- Explicitly stamps ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``printer_calibration_verified=False``,
  and ``phi_free=True``.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

import copyreg
from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, get_type_hints as _get_type_hints

from ivn.guide_print_support_qc import (
    BuildOrientationSpec as _ORIENT_CLS,
    GUIDE_PRINT_SUPPORT_ALLOWED_STATUSES as _ALLOWED_STATUSES_ORIG,
    GUIDE_PRINT_SUPPORT_FAILURE_REASON_SET as _ALLOWED_REASONS_ORIG,
    GuidePrintSupportQC as _QC_CLS,
    _guard_id as _CHECK_IDENTIFIER,
    _verify_provenance as _VERIFY_PROVENANCE,
    _PLATE_CONTACT_TOL_MM,
    GuidePrintSupportThresholds as _THR_CLS,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED,
    Artifact as _ORIG_ARTIFACT,
    ReviewGraph as _ORIG_REVIEW_GRAPH,
    _AuditLogList as _ORIG_AUDIT_LOG_LIST,
)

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
_ARTIFACT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ORIG_ARTIFACT))
_REVIEW_STATES: FrozenSet[str] = frozenset(_REVIEW_ALLOWED)


def _storage_layout(
    cls: type,
) -> Tuple[type, Tuple[type, ...], Tuple[Tuple[type, Dict[str, Any]], ...]]:
    # CPython caches __slotnames__ on first deepcopy and (Py3.14 PEP 649)
    # caches annotations on first get_type_hints. Prime both before pinning
    # so later snapshots or type introspection cannot alter class keys.
    copyreg._slotnames(cls)
    try:
        _get_type_hints(cls)
    except Exception:
        pass
    # Pin the entire namespace, including non-descriptors. PythonSlicer 3.9
    # has a native list.__getattribute__, so only pin user-defined classes.
    mro = type.__getattribute__(cls, "__mro__")
    entries = tuple(
        (base, dict(vars(base))) for base in mro if base is not object and base is not list
    )
    return cls, mro, entries


_REVIEW_LAYOUTS = tuple(
    _storage_layout(cls) for cls in (_ORIG_REVIEW_GRAPH, _ORIG_AUDIT_LOG_LIST, _ORIG_ARTIFACT)
)


__all__ = [
    "GuidePrintSupportStepError",
    "guide_print_support_diagnostics",
]

# Private immutable bindings captured at module load for monkeypatch resilience.
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_PHI_GUARD_ERROR = PhiF06GuardError
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons

_ALLOWED_STATUSES: FrozenSet[str] = frozenset(_ALLOWED_STATUSES_ORIG)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(_ALLOWED_REASONS_ORIG)

_ORIENT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ORIENT_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))

_MAX_ABS_METRIC: float = 1e9
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_KEEPOUTS: int = 512
_MAX_SUPPORTS: int = 4096
_UNIT_AXIS_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9


class GuidePrintSupportStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside guide print-support diagnostics."""


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _build_step_id_guard(_check=_CHECK_IDENTIFIER, _step_err=GuidePrintSupportStepError):
    def _guard_id_impl(value: object, field_name: str) -> str:
        try:
            return _check(value, field_name)
        except ValueError:
            raise _step_err(f"{field_name}: INVALID_IDENTIFIER") from None

    return _guard_id_impl


_guard_id = _build_step_id_guard()


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_ABS_METRIC,
) -> float:
    if type(value) is not float:
        raise GuidePrintSupportStepError(f"{name}: EXPECTED_EXACT_FLOAT")
    if not _ISFINITE(value) or abs(value) > max_abs:
        raise GuidePrintSupportStepError(f"{name}: NON_FINITE_OR_OUT_OF_RANGE")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise GuidePrintSupportStepError(f"{name}: FLOAT_OUT_OF_DOMAIN")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_value: int = 0, max_value: int = _MAX_FACES) -> int:
    if type(value) is not int:
        raise GuidePrintSupportStepError(f"{name}: EXPECTED_EXACT_INT")
    if value < min_value or value > max_value:
        raise GuidePrintSupportStepError(f"{name}: INT_OUT_OF_RANGE")
    return value


def _exact_vec3(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    unit_required: bool = False,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise GuidePrintSupportStepError(f"{name}: EXPECTED_EXACT_VEC3_TUPLE")
    x = _exact_float(value[0], f"{name}[0]", allow_negative=allow_negative, allow_zero=allow_zero)
    y = _exact_float(value[1], f"{name}[1]", allow_negative=allow_negative, allow_zero=allow_zero)
    z = _exact_float(value[2], f"{name}[2]", allow_negative=allow_negative, allow_zero=allow_zero)
    if unit_required:
        norm = _HYPOT(x, y, z)
        if not _ISFINITE(norm) or abs(norm - 1.0) > _UNIT_AXIS_TOL:
            raise GuidePrintSupportStepError(f"{name}: NON_UNIT_DIRECTION")
    return (x, y, z)


def _check_review_layouts() -> None:
    for cls, expected, entries in _REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise GuidePrintSupportStepError("review_graph: INVALID_CLASS_LAYOUT")
        for base, originals in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (not all(type(k) is str for k in namespace)
                    or (cls is _ORIG_AUDIT_LOG_LIST and "_owner" in namespace)
                    or namespace.keys() != originals.keys()
                    or any(namespace[k] is not v for k, v in originals.items())):
                raise GuidePrintSupportStepError("review_graph: INVALID_CLASS_MEMBER")


def _plain_dict(value: Any) -> bool:
    # Reject str subclasses before keys-view comparisons can call their __eq__.
    return type(value) is dict and all(type(k) is str for k in value)


def _check_review_artifacts(artifacts: dict, specs: dict) -> None:
    if not _plain_dict(artifacts) or not _plain_dict(specs) or artifacts.keys() != specs.keys():
        raise GuidePrintSupportStepError("review_graph: INVALID_KEYS")
    for aid, artifact in artifacts.items():
        if type(artifact) is not _ORIG_ARTIFACT:
            raise GuidePrintSupportStepError("review_graph: INVALID_ARTIFACT")
        state = object.__getattribute__(artifact, "__dict__")
        if not _plain_dict(state) or state.keys() != _ARTIFACT_FIELDS:
            raise GuidePrintSupportStepError("review_graph: INVALID_ARTIFACT")
        spec, deps = specs[aid], state["depends_on"]
        if (type(state["id"]) is not str or state["id"] != aid or not aid
                or type(state["kind"]) is not str or not state["kind"]
                or type(state["version"]) is not int or state["version"] < 1
                or type(state["state"]) is not str or state["state"] not in _REVIEW_STATES
                or type(deps) is not list or any(type(d) is not str for d in deps)
                or type(spec) is not tuple or len(spec) != 2 or type(spec[0]) is not str
                or type(spec[1]) is not tuple or any(type(d) is not str for d in spec[1])
                or spec != (state["kind"], tuple(deps))):
            raise GuidePrintSupportStepError("review_graph: INVALID_ARTIFACT")


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Read-only inspection of optional ``ReviewGraph`` without mutating any attribute."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _ORIG_REVIEW_GRAPH or type(_ORIG_RG_LOG_PROP) is not property:
        raise GuidePrintSupportStepError("review_graph: INVALID_GRAPH_OR_LOG_DESCRIPTOR")
    _check_review_layouts()
    raw = object.__getattribute__(review_graph, "__dict__")
    if (not _plain_dict(raw) or raw.keys() != _GRAPH_FIELDS.keys()
            or any(type(raw[k]) is not cls for k, cls in _GRAPH_FIELDS.items())):
        raise GuidePrintSupportStepError("review_graph: INVALID_FIELDS")

    _check_review_artifacts(raw["a"], raw["_artifact_specs"])
    nonce = raw["_graph_nonce"]
    bumps = raw["_version_bump_ns"]
    if (len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce)
            or not _plain_dict(bumps) or any(type(ns) is not int or ns < 0 for ns in bumps.values())
            or any(type(seal) is not str for seal in raw["_retired_decision_seals"])):
        raise GuidePrintSupportStepError("review_graph: INVALID_METADATA")

    # Decision chain keys are tuples of (artifact ID, version) pairs.
    for chain, record in raw["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _plain_dict(record):
            raise GuidePrintSupportStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (type(pair) is not tuple or len(pair) != 2
                    or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1):
                raise GuidePrintSupportStepError("review_graph: INVALID_BINDING")

    log = raw["_log_entries"]
    storage = object.__getattribute__(log, "__dict__")
    if not _plain_dict(storage) or storage.keys() != {"_owner"} or storage["_owner"] is not review_graph:
        raise GuidePrintSupportStepError("review_graph: INVALID_LOG_OWNER")
    events = raw["_events"]
    n_log = list.__len__(log)
    if n_log != list.__len__(events):
        raise GuidePrintSupportStepError("review_graph: INVALID_LOG_LENGTH")
    for records in (events, log):
        if not all(_plain_dict(entry) for entry in list.__iter__(records)):
            raise GuidePrintSupportStepError("review_graph: INVALID_RECORD")

    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(raw["a"])),
        "n_log_entries": n_log,
    }


def _recompute_expected(
    *,
    mesh_topology_valid: bool,
    build_volume_xyz_mm: Tuple[float, float, float],
    thr_ov_deg: float,
    thr_sp_mm: float,
    thr_int_clr: float,
    thr_slv_clr: float,
    thr_standoff: float,
    thr_isl_area: float,
    thr_strut_deg: float,
    n_sleeve_keepouts: int,
    n_support_pins: int,
    n_contacting_supports: int,
    suction_cup_detected: Optional[bool],
    build_min_height_mm: Optional[float],
    build_max_height_mm: Optional[float],
    n_overhang_faces: int,
    n_unsupported_islands: int,
    unsupported_island_area_mm2: float,
    horiz: Optional[Tuple[float, float]],
    h_min: Optional[float],
    h_max: Optional[float],
    int_clr: Optional[float],
    slv_clr: Optional[float],
    ov_dist: Optional[float],
    strut_deg: Optional[float],
) -> Tuple[Optional[bool], Tuple[str, ...], str, bool]:
    _ = thr_ov_deg
    if not mesh_topology_valid:
        return None, ("MESH_TOPOLOGY_INVALID",), "FAIL", False

    assert horiz is not None and h_min is not None and h_max is not None
    bx, by, bz = build_volume_xyz_mm
    b_long = max(bx, by)
    b_short = min(bx, by)
    g_long, g_short = horiz
    fits_xy = (g_long <= b_long + _btol(b_long)) and (g_short <= b_short + _btol(b_short))
    assert build_min_height_mm is not None and build_max_height_mm is not None
    fits_z = build_min_height_mm >= -_PLATE_CONTACT_TOL_MM and build_max_height_mm <= bz + _btol(bz)
    attached = n_support_pins == n_contacting_supports
    fits_env = bool(fits_xy and fits_z and attached)

    reasons: List[str] = []
    if not (fits_xy and fits_z):
        reasons.append("BUILD_ENVELOPE_EXCEEDED")
    if not attached:
        reasons.append("SUPPORT_CONTACT_INVALID")
    if suction_cup_detected:
        reasons.append("SUCTION_CUP_CAVITY_DETECTED")
    if h_min < thr_standoff - _btol(thr_standoff):
        reasons.append("BUILD_PLATE_STANDOFF_VIOLATION")
    if n_support_pins > 0:
        assert int_clr is not None
        if int_clr <= thr_int_clr + _btol(thr_int_clr):
            reasons.append("SUPPORT_INTRUDES_INTAGLIO")
        if n_sleeve_keepouts > 0:
            assert slv_clr is not None
            if slv_clr <= thr_slv_clr + _btol(thr_slv_clr):
                reasons.append("SUPPORT_INTRUDES_SLEEVE_BORE")
    if n_unsupported_islands > 0 and (
        thr_isl_area == 0.0 or unsupported_island_area_mm2 > thr_isl_area + _btol(thr_isl_area)
    ):
        reasons.append("UNSUPPORTED_PRINT_ISLAND")
    if n_overhang_faces > 0:
        if n_contacting_supports == 0:
            reasons.append("OVERHANG_SUPPORT_SPACING_EXCEEDED")
        else:
            assert ov_dist is not None
            if ov_dist > thr_sp_mm + _btol(thr_sp_mm):
                reasons.append("OVERHANG_SUPPORT_SPACING_EXCEEDED")
    if n_support_pins > 0:
        assert strut_deg is not None
        if strut_deg > thr_strut_deg + _btol(thr_strut_deg):
            reasons.append("SUPPORT_STRUT_ANGLE_EXCEEDED")

    passed = len(reasons) == 0
    return fits_env, tuple(reasons), ("PASS" if passed else "FAIL"), passed


def guide_print_support_diagnostics(
    qc_result: object,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a PHI-free, ``allow_nan=False`` chairside diagnostics payload from ``GuidePrintSupportQC``.

    Independently validates exact runtime types, ``__dict__`` structure, nested
    ``BuildOrientationSpec`` and ``GuidePrintSupportThresholds``, governance markers,
    and algebraic consistency of every metric, status, and failure code. Never mutates
    ``review_graph``.
    """
    clean_tag = _guard_id(case_tag, "case_tag")
    rg_info = _inspect_review_graph_readonly(review_graph)

    try:
        qd = _VALIDATE_STRICT_DC(
            qc_result,
            _QC_FIELDS,
            label="qc_result",
            expected_type=_QC_CLS,
        )
    except _PHI_GUARD_ERROR:
        raise GuidePrintSupportStepError("INVALID_DIAGNOSTIC_DATA") from None

    # Also invoke class-level validate (defense-in-depth; independent checks below cannot be bypassed)
    try:
        _QC_CLS.validate(qc_result)
    except Exception:
        raise GuidePrintSupportStepError("INVALID_DIAGNOSTIC_DATA") from None

    clean_case_id = _guard_id(qd["case_id"], "case_id")

    # Validate orientation snapshot directly
    orient = qd["orientation"]
    try:
        od = _VALIDATE_STRICT_DC(
            orient,
            _ORIENT_FIELDS,
            label="orientation",
            expected_type=_ORIENT_CLS,
        )
    except _PHI_GUARD_ERROR:
        raise GuidePrintSupportStepError("INVALID_DIAGNOSTIC_DATA") from None
    b_orig = _exact_vec3(od["build_origin_lps"], "build_origin_lps")
    b_up = _exact_vec3(od["build_up_dir_lps"], "build_up_dir_lps", unit_required=True)
    b_vol = _exact_vec3(od["build_volume_xyz_mm"], "build_volume_xyz_mm", allow_negative=False, allow_zero=False)

    # Validate thresholds snapshot directly
    thr = qd["thresholds"]
    try:
        td = _VALIDATE_STRICT_DC(
            thr,
            _THR_FIELDS,
            label="thresholds",
            expected_type=_THR_CLS,
        )
    except _PHI_GUARD_ERROR:
        raise GuidePrintSupportStepError("INVALID_DIAGNOSTIC_DATA") from None
    thr_ov = _exact_float(td["max_unsupported_overhang_deg"], "max_unsupported_overhang_deg", allow_zero=False, max_abs=90.0)
    if thr_ov >= 90.0:
        raise GuidePrintSupportStepError("max_unsupported_overhang_deg: MUST_BE_STRICTLY_BELOW_90")
    thr_sp = _exact_float(td["min_support_spacing_for_overhang_mm"], "min_support_spacing_for_overhang_mm", allow_zero=False)
    thr_int = _exact_float(td["min_intaglio_support_clearance_mm"], "min_intaglio_support_clearance_mm", allow_zero=True)
    thr_slv = _exact_float(td["min_sleeve_bore_support_clearance_mm"], "min_sleeve_bore_support_clearance_mm", allow_zero=True)
    thr_standoff = _exact_float(td["min_build_plate_standoff_mm"], "min_build_plate_standoff_mm", allow_zero=True)
    thr_isl = _exact_float(td["max_unsupported_island_area_mm2"], "max_unsupported_island_area_mm2", allow_zero=True)
    thr_ang = _exact_float(
        td["max_support_tip_angle_from_vertical_deg"], "max_support_tip_angle_from_vertical_deg", allow_zero=True, max_abs=90.0
    )
    if thr_ang >= 90.0:
        raise GuidePrintSupportStepError("max_support_tip_angle_from_vertical_deg: MUST_BE_STRICTLY_BELOW_90")

    # Validate governance markers directly from snapshot
    if type(qd["evidence_tier"]) is not str or qd["evidence_tier"] != "ESTIMATED":
        raise GuidePrintSupportStepError("evidence_tier: MUST_BE_ESTIMATED")
    if type(qd["review_mode"]) is not str or qd["review_mode"] != "draft_ai":
        raise GuidePrintSupportStepError("review_mode: MUST_BE_DRAFT_AI")
    if type(qd["requires_doctor_confirmation"]) is not bool or qd["requires_doctor_confirmation"] is not True:
        raise GuidePrintSupportStepError("requires_doctor_confirmation: MUST_BE_TRUE")
    if type(qd["printer_calibration_verified"]) is not bool or qd["printer_calibration_verified"] is not False:
        raise GuidePrintSupportStepError("printer_calibration_verified: MUST_BE_FALSE")
    if type(qd["phi_free"]) is not bool or qd["phi_free"] is not True:
        raise GuidePrintSupportStepError("phi_free: MUST_BE_TRUE")

    topo_ok = qd["mesh_topology_valid"]
    if type(topo_ok) is not bool:
        raise GuidePrintSupportStepError("mesh_topology_valid: EXPECTED_EXACT_BOOL")

    n_vw = _exact_int(qd["n_vertices_welded"], "n_vertices_welded", min_value=0, max_value=_MAX_VERTICES)
    n_f = _exact_int(qd["n_faces"], "n_faces", min_value=4, max_value=_MAX_FACES)
    n_int = _exact_int(qd["n_intaglio_faces"], "n_intaglio_faces", min_value=1, max_value=n_f)
    n_slv = _exact_int(qd["n_sleeve_keepouts"], "n_sleeve_keepouts", min_value=0, max_value=_MAX_KEEPOUTS)
    n_sup = _exact_int(qd["n_support_pins"], "n_support_pins", min_value=0, max_value=_MAX_SUPPORTS)
    n_contact = _exact_int(qd["n_contacting_supports"], "n_contacting_supports", max_value=n_sup)
    cup = qd["suction_cup_detected"]
    build_min = qd["build_min_height_mm"]
    build_max = qd["build_max_height_mm"]
    n_ov = _exact_int(qd["n_overhang_faces"], "n_overhang_faces", min_value=0, max_value=n_f)
    ov_area = _exact_float(qd["overhang_area_mm2"], "overhang_area_mm2", allow_zero=True)
    n_isl = _exact_int(qd["n_print_islands"], "n_print_islands", min_value=0, max_value=n_f)
    n_un_isl = _exact_int(qd["n_unsupported_islands"], "n_unsupported_islands", min_value=0, max_value=n_isl)
    un_isl_area = _exact_float(qd["unsupported_island_area_mm2"], "unsupported_island_area_mm2", allow_zero=True)

    status = qd["status"]
    if type(status) is not str or status not in _ALLOWED_STATUSES:
        raise GuidePrintSupportStepError("status: INVALID_STATUS")
    passed = qd["passed"]
    if type(passed) is not bool:
        raise GuidePrintSupportStepError("passed: EXPECTED_EXACT_BOOL")
    try:
        reasons = _VALIDATE_CLOSED_REASONS(qd["failure_reasons"], _ALLOWED_REASONS, field_name="failure_reasons")
    except _PHI_GUARD_ERROR:
        raise GuidePrintSupportStepError("INVALID_DIAGNOSTIC_DATA") from None

    horiz = qd["guide_horizontal_extents_mm"]
    h_min = qd["guide_min_height_mm"]
    h_max = qd["guide_max_height_mm"]
    fits_env = qd["fits_build_envelope"]
    int_clr = qd["min_intaglio_support_clearance_mm"]
    slv_clr = qd["min_sleeve_bore_support_clearance_mm"]
    ov_dist = qd["max_overhang_to_support_mm"]
    strut_deg = qd["max_support_strut_angle_deg"]

    if not topo_ok:
        if n_contact or cup is not None or build_min is not None or build_max is not None:
            raise GuidePrintSupportStepError("invalid_topology: UNEXPECTED_BUILD_METRICS")
        if any(x is not None for x in (horiz, h_min, h_max, fits_env, int_clr, slv_clr, ov_dist, strut_deg)):
            raise GuidePrintSupportStepError("invalid_topology_metrics: MUST_BE_NONE")
        if n_ov != 0 or ov_area != 0.0 or n_isl != 0 or n_un_isl != 0 or un_isl_area != 0.0:
            raise GuidePrintSupportStepError("invalid_topology_counts: MUST_BE_ZERO")
        horiz_out: Optional[List[float]] = None
    else:
        if n_vw < 4:
            raise GuidePrintSupportStepError("n_vertices_welded: CLOSED_MESH_REQUIRES_AT_LEAST_4")
        if type(horiz) is not tuple or len(horiz) != 2:
            raise GuidePrintSupportStepError("guide_horizontal_extents_mm: EXPECTED_2_TUPLE")
        g_long = _exact_float(horiz[0], "guide_horizontal_extents_mm[0]", allow_zero=False)
        g_short = _exact_float(horiz[1], "guide_horizontal_extents_mm[1]", allow_zero=False)
        if g_long + 1e-12 < g_short:
            raise GuidePrintSupportStepError("guide_horizontal_extents_mm: MUST_BE_ORDERED_DESCENDING")
        horiz = (g_long, g_short)
        horiz_out = [g_long, g_short]
        h_min = _exact_float(h_min, "guide_min_height_mm", allow_negative=True, allow_zero=True)
        h_max = _exact_float(h_max, "guide_max_height_mm", allow_negative=True, allow_zero=True)
        if h_max <= h_min:
            raise GuidePrintSupportStepError("guide_height: MAX_MUST_EXCEED_MIN")
        if type(fits_env) is not bool:
            raise GuidePrintSupportStepError("fits_build_envelope: EXPECTED_EXACT_BOOL")
        if (n_ov == 0) != (ov_area == 0.0):
            raise GuidePrintSupportStepError("overhang_area_mm2: INCONSISTENT_WITH_OVERHANG_COUNT")
        if (n_un_isl == 0) != (un_isl_area == 0.0):
            raise GuidePrintSupportStepError("unsupported_island_area_mm2: INCONSISTENT_WITH_ISLAND_COUNT")
        if type(cup) is not bool:
            raise GuidePrintSupportStepError("suction_cup_detected: EXPECTED_EXACT_BOOL")
        _exact_float(build_min, "build_min_height_mm", allow_negative=True)
        _exact_float(build_max, "build_max_height_mm", allow_negative=True)
        if (build_min > h_min or build_max < h_max
                or (not n_sup and (build_min != h_min or build_max != h_max))
                or (n_contact and build_min > _PLATE_CONTACT_TOL_MM)):
            raise GuidePrintSupportStepError("build_heights: INCONSISTENT_EXTENTS")
        if not n_contact and n_isl != n_un_isl:
            raise GuidePrintSupportStepError("n_unsupported_islands: NO_CONTACTING_SUPPORTS")
        if n_sup == 0:
            if int_clr is not None or slv_clr is not None or ov_dist is not None or strut_deg is not None:
                raise GuidePrintSupportStepError("zero_supports_metrics: MUST_BE_NONE")
        else:
            int_clr = _exact_float(int_clr, "min_intaglio_support_clearance_mm", allow_negative=True, allow_zero=True)
            if n_slv == 0:
                if slv_clr is not None:
                    raise GuidePrintSupportStepError("min_sleeve_bore_support_clearance_mm: MUST_BE_NONE")
            else:
                slv_clr = _exact_float(slv_clr, "min_sleeve_bore_support_clearance_mm", allow_negative=True, allow_zero=True)
            if n_ov == 0 or n_contact == 0:
                if ov_dist is not None:
                    raise GuidePrintSupportStepError("max_overhang_to_support_mm: MUST_BE_NONE")
            else:
                ov_dist = _exact_float(ov_dist, "max_overhang_to_support_mm", allow_zero=True)
            strut_deg = _exact_float(strut_deg, "max_support_strut_angle_deg", allow_zero=True, max_abs=180.0)
            if strut_deg > 180.0:
                raise GuidePrintSupportStepError("max_support_strut_angle_deg: EXCEEDS_180")

    exp_fits, exp_reasons, exp_status, exp_passed = _recompute_expected(
        mesh_topology_valid=topo_ok,
        build_volume_xyz_mm=b_vol,
        thr_ov_deg=thr_ov,
        thr_sp_mm=thr_sp,
        thr_int_clr=thr_int,
        thr_slv_clr=thr_slv,
        thr_standoff=thr_standoff,
        thr_isl_area=thr_isl,
        thr_strut_deg=thr_ang,
        n_sleeve_keepouts=n_slv,
        n_support_pins=n_sup,
        n_contacting_supports=n_contact,
        suction_cup_detected=cup,
        build_min_height_mm=build_min,
        build_max_height_mm=build_max,
        n_overhang_faces=n_ov,
        n_unsupported_islands=n_un_isl,
        unsupported_island_area_mm2=un_isl_area,
        horiz=horiz,
        h_min=h_min,
        h_max=h_max,
        int_clr=int_clr,
        slv_clr=slv_clr,
        ov_dist=ov_dist,
        strut_deg=strut_deg,
    )
    if fits_env is not exp_fits:
        raise GuidePrintSupportStepError("fits_build_envelope: INCONSISTENT_WITH_EXTENTS")
    if reasons != exp_reasons:
        raise GuidePrintSupportStepError("failure_reasons: INCONSISTENT_WITH_METRICS")
    if status != exp_status or passed is not exp_passed:
        raise GuidePrintSupportStepError("status: INCONSISTENT_WITH_FAILURE_REASONS")

    if not _VERIFY_PROVENANCE(qd):
        raise GuidePrintSupportStepError("INVALID_PROVENANCE")

    payload: Dict[str, Any] = {
        "schema": "implantvn.guide_print_support_qc.v1",
        "frame": "CBCT_LPS",
        "case_tag": clean_tag,
        "case_id": clean_case_id,
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "printer_calibration_verified": False,
        "phi_free": True,
        "mesh_topology_valid": topo_ok,
        "counts": {
            "n_vertices_welded": n_vw,
            "n_faces": n_f,
            "n_intaglio_faces": n_int,
            "n_sleeve_keepouts": n_slv,
            "n_support_pins": n_sup,
            "n_contacting_supports": n_contact,
            "n_overhang_faces": n_ov,
            "n_print_islands": n_isl,
            "n_unsupported_islands": n_un_isl,
        },
        "orientation": {
            "build_origin_lps": [b_orig[0], b_orig[1], b_orig[2]],
            "build_up_dir_lps": [b_up[0], b_up[1], b_up[2]],
            "build_volume_xyz_mm": [b_vol[0], b_vol[1], b_vol[2]],
        },
        "thresholds": {
            "max_unsupported_overhang_deg": thr_ov,
            "min_support_spacing_for_overhang_mm": thr_sp,
            "min_intaglio_support_clearance_mm": thr_int,
            "min_sleeve_bore_support_clearance_mm": thr_slv,
            "min_build_plate_standoff_mm": thr_standoff,
            "max_unsupported_island_area_mm2": thr_isl,
            "max_support_tip_angle_from_vertical_deg": thr_ang,
        },
        "metrics": {
            "guide_horizontal_extents_mm": horiz_out,
            "build_min_height_mm": build_min,
            "build_max_height_mm": build_max,
            "suction_cup_detected": cup,
            "guide_min_height_mm": h_min,
            "guide_max_height_mm": h_max,
            "fits_build_envelope": fits_env,
            "overhang_area_mm2": ov_area,
            "unsupported_island_area_mm2": un_isl_area,
            "min_intaglio_support_clearance_mm": int_clr,
            "min_sleeve_bore_support_clearance_mm": slv_clr,
            "max_overhang_to_support_mm": ov_dist,
            "max_support_strut_angle_deg": strut_deg,
        },
        "review_graph": rg_info,
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(payload)
        _JSON_DUMPS(payload, allow_nan=False, sort_keys=True)
    except (_PHI_GUARD_ERROR, TypeError, ValueError):
        raise GuidePrintSupportStepError("INVALID_DIAGNOSTIC_DATA") from None

    return payload
