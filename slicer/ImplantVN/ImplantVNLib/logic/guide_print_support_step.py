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


# ---------------------------------------------------------------------------
# Wave 25 (#199): Hardened zero-echo preset loader, Step 7 adapter & formatter
# ---------------------------------------------------------------------------

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping  # noqa: E402
import os as _os_mod  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
import stat as _stat_mod  # noqa: E402
import sys as _sys_mod  # noqa: E402
from typing import Iterable, Mapping, NamedTuple, Union  # noqa: E402

import numpy as _np  # noqa: E402

from ivn.guide_print_support_qc import (  # noqa: E402
    GuidePrintSupportQCError as _QC_ERR_CLS,
    SleeveKeepoutSpec as _SLEEVE_KEEPOUT_CLS,
    SupportPinSpec as _SUPPORT_PIN_CLS,
    evaluate_guide_print_support_qc as _EVAL_PRINT_SUPPORT_QC,
)
from ivn.phi_f06_guard import (  # noqa: E402
    validate_clean_identifier as _VALIDATE_CLEAN_ID,
)

__all__ = list(__all__) + [
    "DEFAULT_GUIDE_PRINT_SUPPORT_QC_PRESET",
    "PRINT_SUPPORT_UNSUPPORTED_DISCLOSURE_VI",
    "GuidePrintSupportQCPreset",
    "load_guide_print_support_qc_preset",
    "evaluate_guide_result_print_support_qc",
    "format_guide_print_support_qc_status",
]

# Private module-load bindings for monkeypatch resilience.
_JSON_LOADS = _json_mod.loads
_JSON_DECODE_ERROR = _json_mod.JSONDecodeError
_COPYSIGN = _math_mod.copysign

DEFAULT_GUIDE_PRINT_SUPPORT_QC_PRESET: _Path = (
    _Path(__file__).resolve().parents[4] / "config" / "presets" / "guide_print_support_qc_ivn.json"
)
_MAX_PRESET_BYTES: int = 65536
_MAX_DISCLAIMER_CHARS: int = 1024
_MAX_PRESET_METRIC: float = 1e6
_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_ALLOWED_ORIENTATION_POLICIES: FrozenSet[str] = frozenset({"cameo_up_opposite_insertion"})
_ALLOWED_PROFILES: FrozenSet[str] = frozenset({"preview", "export"})
_ALLOWED_OPENING_SIDES: FrozenSet[str] = frozenset({"coronal", "apical"})
_SEAT_MATCH_TOL_MM: float = 1e-12
_MIN_DIRECTION_NORM: float = 1e-12
_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})

_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "build_volume_xyz_mm",
        "nominal_build_plate_standoff_mm",
        "orientation_policy",
        "intaglio_normal_dot_min",
        "sleeve_keepout_radial_margin_mm",
    }
)
_EXPECTED_SEAT_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "seat_diameter_mm",
        "channel_diameter_mm",
        "opening_side",
        "shoulder_from_bottom_mm",
    }
)

PRINT_SUPPORT_UNSUPPORTED_DISCLOSURE_VI: str = (
    "FAIL dự kiến – chưa sinh chân đỡ in (máy cắt lớp ngoài); hở nền in theo giả định"
)
_UNKNOWN_PRINT_SUPPORT_QC_STATUS: str = (
    "QC hướng in và chân đỡ: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)


class GuidePrintSupportQCPreset(NamedTuple):
    """Validated chairside preset for Step 7 guide print-orientation & support QC."""

    schema_version: int
    preset_id: str
    preset_source: str
    thresholds: _THR_CLS
    build_volume_xyz_mm: Tuple[float, float, float]
    nominal_build_plate_standoff_mm: float
    orientation_policy: str
    intaglio_normal_dot_min: float
    sleeve_keepout_radial_margin_mm: float
    disclaimer_vi: str
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True


def _clean_zero_f(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _reject_non_finite_preset_constant(_token: str) -> Any:
    raise GuidePrintSupportStepError("guide_print_support_qc_preset: NON_FINITE_JSON_CONSTANT")


def _reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    max_value: float = _MAX_PRESET_METRIC,
    strict_upper: bool = False,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: NUMERIC_OVERFLOW") from None
    if not _ISFINITE(fv):
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _COPYSIGN(1.0, fv) < 0.0:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: NEGATIVE_ZERO_REJECTED")
    if strict_upper:
        if fv >= max_value:
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if abs(fv) > max_value:
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _clean_zero_f(fv)


def _validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _MAX_DISCLAIMER_CHARS:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: DISCLAIMER_TOO_LONG")
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PHI_GUARD_ERROR:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _is_macos_root_alias(path: _Path) -> bool:
    return _sys_mod.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _assert_not_symlink_or_junction(cur: _Path) -> None:
    if _is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _os_mod.lstat(cur)
    except GuidePrintSupportStepError:
        raise
    except OSError:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _stat_mod.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: SYMLINK_PATH_REJECTED")


def _assert_no_symlink_chain(path: _Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_Path] = None
        for part in path.parts:
            cur = _Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _assert_not_symlink_or_junction(cur)
        try:
            anchored = _Path.cwd() / path
        except OSError:
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _assert_not_symlink_or_junction(cur_abs)


def _read_regular_preset_text(path: _Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _assert_no_symlink_chain(path)
    try:
        lst = _os_mod.lstat(path)
    except OSError:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not _stat_mod.S_ISREG(lst.st_mode)
    ):
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _MAX_PRESET_BYTES:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        target = path.resolve(strict=True)
        rst = _os_mod.lstat(target)
    except OSError:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not _stat_mod.S_ISREG(rst.st_mode)
    ):
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _MAX_PRESET_BYTES:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _os_mod.O_RDONLY | getattr(_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _os_mod.open(_os_mod.fspath(path), flags)
    except OSError:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _os_mod.fstat(fd)
        if not _stat_mod.S_ISREG(fst.st_mode) or fst.st_size > _MAX_PRESET_BYTES:
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _os_mod.read(fd, _MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_PRESET_BYTES:
                raise GuidePrintSupportStepError("guide_print_support_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except GuidePrintSupportStepError:
        raise
    except OSError:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_UTF8") from None


def load_guide_print_support_qc_preset(
    preset_path: Optional[Union[_Path, str, _os_mod.PathLike]] = None,
) -> GuidePrintSupportQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/guide_print_support_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_GUIDE_PRINT_SUPPORT_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: EMPTY_PRESET_PATH")
        path = _Path(preset_path)
    elif isinstance(preset_path, _os_mod.PathLike):
        try:
            raw_fspath = _os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str or not raw_fspath or not raw_fspath.strip():
            raise GuidePrintSupportStepError("guide_print_support_qc_preset: EMPTY_PRESET_PATH")
        path = _Path(raw_fspath)
    else:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_PRESET_PATH")

    text = _read_regular_preset_text(path)
    try:
        raw = _JSON_LOADS(
            text,
            parse_constant=_reject_non_finite_preset_constant,
            object_pairs_hook=_reject_duplicate_preset_keys,
        )
    except GuidePrintSupportStepError:
        raise
    except (_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _PRESET_TOP_KEYS:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _is_valid_preset_token(preset_id):
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_PRESET_ID")
    preset_id = _guard_id(preset_id, "preset_id")

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _ALLOWED_PRESET_SOURCES:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _PRESET_ASSUMPTIONS_KEYS:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    vol_raw = assumptions["build_volume_xyz_mm"]
    if type(vol_raw) is not list or len(vol_raw) != 3:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_BUILD_VOLUME")
    build_vol = (
        _preset_exact_float(vol_raw[0], allow_zero=False),
        _preset_exact_float(vol_raw[1], allow_zero=False),
        _preset_exact_float(vol_raw[2], allow_zero=False),
    )
    nominal_standoff = _preset_exact_float(
        assumptions["nominal_build_plate_standoff_mm"], allow_zero=True
    )
    orientation_policy = assumptions["orientation_policy"]
    if type(orientation_policy) is not str or orientation_policy not in _ALLOWED_ORIENTATION_POLICIES:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_ORIENTATION_POLICY")
    intaglio_dot_min = _preset_exact_float(
        assumptions["intaglio_normal_dot_min"], allow_zero=True, max_value=1.0, strict_upper=True
    )
    keepout_margin = _preset_exact_float(
        assumptions["sleeve_keepout_radial_margin_mm"], allow_zero=True
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_PARAMETERS_SECTION")

    max_ov = _preset_exact_float(
        params["max_unsupported_overhang_deg"], allow_zero=False, max_value=90.0, strict_upper=True
    )
    min_sp = _preset_exact_float(
        params["min_support_spacing_for_overhang_mm"], allow_zero=False
    )
    min_int = _preset_exact_float(
        params["min_intaglio_support_clearance_mm"], allow_zero=True
    )
    min_slv = _preset_exact_float(
        params["min_sleeve_bore_support_clearance_mm"], allow_zero=True
    )
    min_standoff = _preset_exact_float(
        params["min_build_plate_standoff_mm"], allow_zero=True
    )
    max_isl = _preset_exact_float(
        params["max_unsupported_island_area_mm2"], allow_zero=True
    )
    max_tip_ang = _preset_exact_float(
        params["max_support_tip_angle_from_vertical_deg"],
        allow_zero=True,
        max_value=90.0,
        strict_upper=True,
    )

    try:
        thresholds = _THR_CLS(
            max_unsupported_overhang_deg=max_ov,
            min_support_spacing_for_overhang_mm=min_sp,
            min_intaglio_support_clearance_mm=min_int,
            min_sleeve_bore_support_clearance_mm=min_slv,
            min_build_plate_standoff_mm=min_standoff,
            max_unsupported_island_area_mm2=max_isl,
            max_support_tip_angle_from_vertical_deg=max_tip_ang,
        )
    except (_QC_ERR_CLS, ValueError, TypeError):
        raise GuidePrintSupportStepError("guide_print_support_qc_preset: INVALID_THRESHOLDS") from None

    return GuidePrintSupportQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        build_volume_xyz_mm=build_vol,
        nominal_build_plate_standoff_mm=nominal_standoff,
        orientation_policy=orientation_policy,
        intaglio_normal_dot_min=intaglio_dot_min,
        sleeve_keepout_radial_margin_mm=keepout_margin,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _coerce_finite_scalar(value: object, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, _np.integer, _np.floating)):
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_NUMERIC_METADATA")
    fv = float(value)
    if not _ISFINITE(fv) or abs(fv) > _MAX_ABS_METRIC:
        raise GuidePrintSupportStepError("guide_print_support_qc: NON_FINITE_METADATA")
    if allow_zero:
        if fv < 0.0:
            raise GuidePrintSupportStepError("guide_print_support_qc: NEGATIVE_METADATA")
    else:
        if fv <= 0.0:
            raise GuidePrintSupportStepError("guide_print_support_qc: NON_POSITIVE_METADATA")
    return _clean_zero_f(fv)


def _coerce_vec3_array(value: object) -> _np.ndarray:
    if isinstance(value, (str, bytes, bytearray)) or value is None:
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_VEC3_METADATA")
    if isinstance(value, _np.ma.MaskedArray):
        raise GuidePrintSupportStepError("guide_print_support_qc: MASKED_ARRAY_FORBIDDEN")
    if isinstance(value, _np.ndarray):
        if value.dtype == _np.bool_ or value.shape != (3,):
            raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_VEC3_ARRAY")
        arr = _np.asarray(value, dtype=_np.float64)
    elif isinstance(value, (list, tuple)):
        if len(value) != 3 or any(
            isinstance(c, bool) or not isinstance(c, (int, float, _np.integer, _np.floating))
            for c in value
        ):
            raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_VEC3_SEQUENCE")
        arr = _np.asarray([float(c) for c in value], dtype=_np.float64)
    else:
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_VEC3_TYPE")
    if arr.shape != (3,) or not bool(_np.all(_np.isfinite(arr))) or float(_np.max(_np.abs(arr))) > _MAX_ABS_METRIC:
        raise GuidePrintSupportStepError("guide_print_support_qc: NON_FINITE_VEC3_METADATA")
    return arr


def _to_exact_vec3_tuple(arr: _np.ndarray) -> Tuple[float, float, float]:
    return (
        _clean_zero_f(float(arr[0])),
        _clean_zero_f(float(arr[1])),
        _clean_zero_f(float(arr[2])),
    )


def _normalize_dir_array(arr: _np.ndarray) -> _np.ndarray:
    norm = _HYPOT(float(arr[0]), float(arr[1]), float(arr[2]))
    if not _ISFINITE(norm) or norm <= _MIN_DIRECTION_NORM:
        raise GuidePrintSupportStepError("guide_print_support_qc: ZERO_DIRECTION_VECTOR")
    unit = arr / norm
    if not bool(_np.all(_np.isfinite(unit))):
        raise GuidePrintSupportStepError("guide_print_support_qc: NON_FINITE_DIRECTION_VECTOR")
    return unit


def _cross_check_seat(seat_obj: Any, seat_md: Any) -> Optional[Tuple[float, float, str, float]]:
    """Verify ``result.guide.seats[i]`` matches ``metadata['guide_parameters']['seats'][i]``."""
    if seat_obj is None:
        if seat_md is not None:
            raise GuidePrintSupportStepError("guide_print_support_qc: SEAT_METADATA_MISMATCH")
        return None
    if type(seat_md) is not dict or set(seat_md.keys()) != _EXPECTED_SEAT_DICT_KEYS:
        raise GuidePrintSupportStepError("guide_print_support_qc: SEAT_METADATA_STRUCTURE_MISMATCH")

    try:
        obj_seat_d = _coerce_finite_scalar(getattr(seat_obj, "seat_diameter_mm"), allow_zero=False)
        obj_chan_d = _coerce_finite_scalar(getattr(seat_obj, "channel_diameter_mm"), allow_zero=False)
        obj_shoulder = _coerce_finite_scalar(getattr(seat_obj, "shoulder_from_bottom_mm"), allow_zero=True)
        obj_opening = getattr(seat_obj, "opening_side")
    except AttributeError:
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_SEAT_SPEC") from None

    md_seat_d = _coerce_finite_scalar(seat_md["seat_diameter_mm"], allow_zero=False)
    md_chan_d = _coerce_finite_scalar(seat_md["channel_diameter_mm"], allow_zero=False)
    md_shoulder = _coerce_finite_scalar(seat_md["shoulder_from_bottom_mm"], allow_zero=True)
    md_opening = seat_md["opening_side"]

    if (
        type(obj_opening) is not str
        or obj_opening not in _ALLOWED_OPENING_SIDES
        or type(md_opening) is not str
        or obj_opening != md_opening
    ):
        raise GuidePrintSupportStepError("guide_print_support_qc: SEAT_OPENING_MISMATCH")
    if (
        abs(obj_seat_d - md_seat_d) > _SEAT_MATCH_TOL_MM
        or abs(obj_chan_d - md_chan_d) > _SEAT_MATCH_TOL_MM
        or abs(obj_shoulder - md_shoulder) > _SEAT_MATCH_TOL_MM
    ):
        raise GuidePrintSupportStepError("guide_print_support_qc: SEAT_PARAMETER_MISMATCH")
    if obj_seat_d <= obj_chan_d:
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_STEPPED_SEAT_DIAMETERS")
    return obj_seat_d, obj_chan_d, obj_opening, obj_shoulder


def _coerce_mesh_arrays(vertices_raw: object, faces_raw: object) -> Tuple[_np.ndarray, _np.ndarray]:
    if vertices_raw is None or faces_raw is None:
        raise GuidePrintSupportStepError("guide_print_support_qc: MISSING_GUIDE_MESH")
    if isinstance(vertices_raw, _np.ma.MaskedArray) or isinstance(faces_raw, _np.ma.MaskedArray):
        raise GuidePrintSupportStepError("guide_print_support_qc: MASKED_ARRAY_FORBIDDEN")
    try:
        verts = _np.asarray(vertices_raw, dtype=_np.float64)
        faces = _np.asarray(faces_raw, dtype=_np.int64)
    except (TypeError, ValueError):
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_GUIDE_MESH") from None
    if (
        verts.ndim != 2
        or verts.shape[1] != 3
        or verts.shape[0] < 4
        or verts.shape[0] > _MAX_VERTICES
        or not bool(_np.all(_np.isfinite(verts)))
    ):
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_GUIDE_VERTICES")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or faces.shape[0] < 4
        or faces.shape[0] > _MAX_FACES
        or int(faces.min()) < 0
        or int(faces.max()) >= int(verts.shape[0])
    ):
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_GUIDE_FACES")
    return _np.ascontiguousarray(verts), _np.ascontiguousarray(faces)


def _derive_insertion_direction(md: Dict[str, Any]) -> Tuple[_np.ndarray, str]:
    """Derive unit insertion direction (oral -> tissue) without any world-axis fallback."""
    ins = md.get("insertion")
    if ins is not None:
        if type(ins) is not dict:
            raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_INSERTION_METADATA")
        if "direction" in ins and ins["direction"] is not None:
            d_arr = _coerce_vec3_array(ins["direction"])
            return _normalize_dir_array(d_arr), "insertion_direction"

    sleeves_md = md.get("sleeves")
    if isinstance(sleeves_md, (list, tuple)) and len(sleeves_md) >= 1:
        first = sleeves_md[0]
        if type(first) is dict and first.get("axis_lps") is not None:
            a_arr = _coerce_vec3_array(first["axis_lps"])
            return _normalize_dir_array(a_arr), "sleeve_axis_lps"

    raise GuidePrintSupportStepError("guide_print_support_qc: MISSING_INSERTION_DIRECTION")


def _select_intaglio_faces(
    verts: _np.ndarray,
    faces: _np.ndarray,
    d_ins: _np.ndarray,
    dot_min: float,
) -> _np.ndarray:
    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    fn = _np.cross(e1, e2)
    norms = _np.linalg.norm(fn, axis=1)
    valid = norms > 0.0
    dots = _np.zeros(faces.shape[0], dtype=_np.float64)
    if bool(_np.any(valid)):
        dots[valid] = (fn[valid] / norms[valid, None]) @ d_ins
    idx = _np.flatnonzero(dots > dot_min)
    if idx.size == 0:
        idx = _np.flatnonzero(dots > 0.0)
    if idx.size == 0:
        raise GuidePrintSupportStepError("guide_print_support_qc: EMPTY_INTAGLIO_FACES")
    return idx


def evaluate_guide_result_print_support_qc(
    result: Any,
    *,
    support_pins: Iterable[Any] = (),
    preset_path: Optional[Union[_Path, str, _os_mod.PathLike]] = None,
    case_tag: str = "guide_step7_print",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate Step 7 guide build-orientation & print-support QC on a ``GuidePipelineResult``.

    Strictly read-only on ``result.metadata`` and ``review_graph``. Uses the exact
    stepped-seat bore radius rule of ``guide_sleeve_qc_step`` (``0.5 * (seat_diameter_mm - bore_gap_mm)``
    when a stepped seat is present, else ``0.5 * inner_diameter_mm``) and fails closed
    when both ``metadata['insertion']['direction']`` and ``metadata['sleeves'][*]['axis_lps']``
    are absent. Never fabricates support pins when ``support_pins=()``.
    """
    clean_tag = _guard_id(case_tag, "case_tag")
    preset = load_guide_print_support_qc_preset(preset_path)

    guide = getattr(result, "guide", None)
    body = getattr(guide, "body", None)
    seats_guide = getattr(guide, "seats", None)
    md = getattr(result, "metadata", None)
    if guide is None or body is None or type(md) is not dict:
        raise GuidePrintSupportStepError("guide_print_support_qc: MALFORMED_RESULT")

    if "preview_only" in md and type(md["preview_only"]) is not bool:
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_PREVIEW_FLAG")
    profile_name = "preview" if bool(md.get("preview_only", False)) else "export"

    verts, faces = _coerce_mesh_arrays(getattr(body, "vertices", None), getattr(body, "faces", None))
    d_ins, orientation_source = _derive_insertion_direction(md)
    up_arr = -d_ins
    up_unit = _to_exact_vec3_tuple(up_arr)

    z_proj = verts @ up_arr
    v_min = verts[int(_np.argmin(z_proj))]
    origin_arr = v_min - preset.nominal_build_plate_standoff_mm * up_arr
    origin_lps = _to_exact_vec3_tuple(origin_arr)

    try:
        orientation = _ORIENT_CLS(
            build_origin_lps=origin_lps,
            build_up_dir_lps=up_unit,
            build_volume_xyz_mm=_to_exact_vec3_tuple(_np.asarray(preset.build_volume_xyz_mm, dtype=_np.float64)),
        )
    except (_QC_ERR_CLS, ValueError, TypeError):
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_ORIENTATION_SPEC") from None

    intaglio_idx = _select_intaglio_faces(verts, faces, d_ins, preset.intaglio_normal_dot_min)

    gp = md.get("guide_parameters")
    if type(gp) is not dict:
        raise GuidePrintSupportStepError("guide_print_support_qc: MISSING_GUIDE_PARAMETERS")
    bore_gap_mm = _coerce_finite_scalar(gp.get("bore_gap_mm"), allow_zero=True)
    n_sleeves_gp = gp.get("n_sleeves")
    if type(n_sleeves_gp) is not int or n_sleeves_gp < 0 or n_sleeves_gp > _MAX_KEEPOUTS:
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_SLEEVE_COUNT")

    sleeves_md = md.get("sleeves")
    seats_gp = gp.get("seats")
    if not isinstance(sleeves_md, (list, tuple)) or len(sleeves_md) != n_sleeves_gp:
        raise GuidePrintSupportStepError("guide_print_support_qc: SLEEVE_COUNT_MISMATCH")
    if n_sleeves_gp > 0:
        if (
            not isinstance(seats_guide, (list, tuple))
            or not isinstance(seats_gp, (list, tuple))
            or len(seats_guide) != n_sleeves_gp
            or len(seats_gp) != n_sleeves_gp
        ):
            raise GuidePrintSupportStepError("guide_print_support_qc: SEAT_COUNT_MISMATCH")

    keepouts: List[_SLEEVE_KEEPOUT_CLS] = []
    for idx in range(n_sleeves_gp):
        s_md = sleeves_md[idx]
        if type(s_md) is not dict:
            raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_SLEEVE_METADATA")
        slv_dict = s_md.get("sleeve")
        if type(slv_dict) is not dict:
            raise GuidePrintSupportStepError("guide_print_support_qc: MISSING_SLEEVE_GEOMETRY")

        inner_d = _coerce_finite_scalar(slv_dict.get("inner_diameter_mm"), allow_zero=False)
        height_mm = _coerce_finite_scalar(slv_dict.get("height_mm"), allow_zero=False)

        axis_arr = _coerce_vec3_array(s_md.get("axis_lps"))
        axis_norm = _HYPOT(float(axis_arr[0]), float(axis_arr[1]), float(axis_arr[2]))
        if not _ISFINITE(axis_norm) or abs(axis_norm - 1.0) > _UNIT_AXIS_TOL:
            raise GuidePrintSupportStepError("guide_print_support_qc: NON_UNIT_SLEEVE_AXIS")
        axis_u = axis_arr / axis_norm

        bottom_arr = _coerce_vec3_array(s_md.get("bottom_center_lps"))
        if "top_center_lps" in s_md and s_md["top_center_lps"] is not None:
            top_arr = _coerce_vec3_array(s_md["top_center_lps"])
        else:
            top_arr = bottom_arr - height_mm * axis_u

        seat_info = _cross_check_seat(seats_guide[idx], seats_gp[idx])
        if seat_info is not None:
            seat_d, chan_d, _opening, _shoulder = seat_info
            outer_ref_mm = seat_d - bore_gap_mm
            if not _ISFINITE(outer_ref_mm) or outer_ref_mm <= chan_d:
                raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_STEPPED_BORE_DIAMETER")
        else:
            outer_ref_mm = inner_d

        bore_radius_mm = _clean_zero_f(0.5 * outer_ref_mm)
        try:
            keepouts.append(
                _SLEEVE_KEEPOUT_CLS(
                    sleeve_id=f"SLV-{idx + 1}",
                    entry_lps=_to_exact_vec3_tuple(top_arr),
                    exit_lps=_to_exact_vec3_tuple(bottom_arr),
                    bore_radius_mm=bore_radius_mm,
                    keepout_radial_margin_mm=float(preset.sleeve_keepout_radial_margin_mm),
                )
            )
        except (_QC_ERR_CLS, ValueError, TypeError):
            raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_SLEEVE_KEEPOUT") from None

    if (
        isinstance(support_pins, (str, bytes, bytearray, _AbcMapping))
        or not isinstance(support_pins, _AbcIterable)
    ):
        raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_SUPPORT_PINS")
    pins_list: List[_SUPPORT_PIN_CLS] = []
    for pin in support_pins:
        if len(pins_list) >= _MAX_SUPPORTS:
            raise GuidePrintSupportStepError("guide_print_support_qc: MAX_SUPPORTS_EXCEEDED")
        if type(pin) is not _SUPPORT_PIN_CLS:
            raise GuidePrintSupportStepError("guide_print_support_qc: INVALID_SUPPORT_PIN_TYPE")
        pins_list.append(pin)

    case_id = f"PRT-{clean_tag[:56]}"
    try:
        qc = _EVAL_PRINT_SUPPORT_QC(
            verts,
            faces,
            intaglio_face_indices=intaglio_idx,
            orientation=orientation,
            sleeve_keepouts=tuple(keepouts),
            support_pins=tuple(pins_list),
            thresholds=preset.thresholds,
            case_id=case_id,
        )
    except (_QC_ERR_CLS, ValueError, TypeError):
        raise GuidePrintSupportStepError("guide_print_support_qc: EVALUATION_FAILED") from None

    diag = guide_print_support_diagnostics(qc, case_tag=clean_tag, review_graph=review_graph)
    return {
        "qc": qc,
        "diagnostics": diag,
        "profile": profile_name,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "orientation_source": orientation_source,
        "orientation_policy": preset.orientation_policy,
        "nominal_build_plate_standoff_mm": preset.nominal_build_plate_standoff_mm,
        "sleeve_keepouts": tuple(keepouts),
        "support_pins_supplied": len(pins_list) > 0,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_guide_print_support_qc_status(
    bundle: Optional[Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format a plain-text Vietnamese chairside status for Step 7 print-support QC.

    Preserves the raw upstream verdict (NEVER relabels ``FAIL`` to ``PASS``) and
    explicitly discloses expected ``FAIL`` when no support pins have been generated
    yet, nominal build-plate standoff, and unverified printer calibration.
    Fails closed to a static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` line on any error.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, Mapping):
        return _UNKNOWN_PRINT_SUPPORT_QC_STATUS

    diag = bundle.get("diagnostics")
    profile = bundle.get("profile")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    if (
        type(diag) is not dict
        or type(profile) is not str
        or profile not in _ALLOWED_PROFILES
        or type(preset_source) is not str
        or preset_source not in _ALLOWED_PRESET_SOURCES
    ):
        return _UNKNOWN_PRINT_SUPPORT_QC_STATUS

    try:
        clean_disclaimer = _validate_preset_disclaimer(disclaimer_vi)
    except GuidePrintSupportStepError:
        return _UNKNOWN_PRINT_SUPPORT_QC_STATUS

    status = diag.get("status")
    if type(status) is not str or status not in _ALLOWED_STATUSES:
        return _UNKNOWN_PRINT_SUPPORT_QC_STATUS

    reasons = diag.get("failure_reasons")
    if not isinstance(reasons, (list, tuple)) or any(
        type(r) is not str or r not in _ALLOWED_REASONS for r in reasons
    ):
        return _UNKNOWN_PRINT_SUPPORT_QC_STATUS

    topo_ok = diag.get("mesh_topology_valid")
    counts = diag.get("counts")
    metrics = diag.get("metrics")
    if type(topo_ok) is not bool or type(counts) is not dict or type(metrics) is not dict:
        return _UNKNOWN_PRINT_SUPPORT_QC_STATUS

    n_sup = counts.get("n_support_pins")
    n_ov = counts.get("n_overhang_faces")
    n_un_isl = counts.get("n_unsupported_islands")
    if type(n_sup) is not int or n_sup < 0 or type(n_ov) is not int or n_ov < 0 or type(n_un_isl) is not int or n_un_isl < 0:
        return _UNKNOWN_PRINT_SUPPORT_QC_STATUS

    badge = "XEM TRƯỚC NHÁP" if profile == "preview" else "BẢN XUẤT"
    lines: List[str] = [
        f"QC hướng in và chân đỡ [{badge}]: {status} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    ]
    if n_sup == 0:
        lines.append(PRINT_SUPPORT_UNSUPPORTED_DISCLOSURE_VI)
    else:
        lines.append("Hở nền in theo giả định; chưa xác nhận hiệu chuẩn máy in")

    if topo_ok:
        fits_env = metrics.get("fits_build_envelope")
        horiz = metrics.get("guide_horizontal_extents_mm")
        ov_area = metrics.get("overhang_area_mm2")
        cup = metrics.get("suction_cup_detected")
        if (
            type(fits_env) is not bool
            or not isinstance(horiz, (list, tuple))
            or len(horiz) != 2
            or any(type(c) is not float or not _ISFINITE(c) for c in horiz)
            or type(ov_area) is not float
            or not _ISFINITE(ov_area)
            or type(cup) is not bool
        ):
            return _UNKNOWN_PRINT_SUPPORT_QC_STATUS
        env_txt = "đạt" if fits_env else "vượt giới hạn"
        cup_txt = "có nguy cơ" if cup else "không phát hiện"
        lines.append(
            f"Bao máy in: {env_txt} ({horiz[0]:.1f} x {horiz[1]:.1f} mm) · "
            f"Vùng nghiêng: {n_ov} mặt ({ov_area:.1f} mm2) · "
            f"Đảo chưa đỡ: {n_un_isl} · Bẫy hút: {cup_txt} · Chân đỡ: {n_sup}"
        )
    else:
        lines.append(f"Lưới không đạt điều kiện hình học khép kín · Chân đỡ: {n_sup}")

    if reasons:
        lines.append(f"Lý do: {', '.join(reasons)}")
    lines.append(clean_disclaimer)
    return "\n".join(lines)
