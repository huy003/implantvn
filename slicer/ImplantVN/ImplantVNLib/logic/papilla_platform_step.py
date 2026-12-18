"""V2-144 (BSP-M4-08 / BSP-M7-11): Chairside 3D Slicer logic wrapper for bone-level
vs tissue-level implant platform subcrestal sink, platform-switching & inter-implant /
tooth-to-implant papilla preservation QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Security & governance invariants:
- Strictly read-only: NEVER mutates ``ReviewGraph`` (zero transitions, versions, or log entries).
- Monkeypatch-proof: captures private class, guard, and stdlib bindings at import time and
  independently cross-verifies every dataclass ``__dict__``, geometric spacing formula,
  aggregate metric, governance flag, and canonical failure code (immune to monkeypatching
  ``.validate()``, ``ivn.phi_f06_guard``, or ``json.dumps``).
- Reuses the canonical guard and the QC module's bound identifier checks with
  zero-echo failure semantics and ``allow_nan=False`` JSON serialization.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from copyreg import _slotnames
from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
import unicodedata as _ud_mod

from ivn.papilla_platform_qc import (
    AdjacentToothRefSpec as _TOOTH_CLS,
    CrestalPlatformThresholds as _THR_CLS,
    FixtureCrestalMeasurement as _PER_FIX_CLS,
    ImplantToToothPapillaMeasurement as _TOOTH_MEAS_CLS,
    InterImplantSpacingMeasurement as _PAIR_CLS,
    PAPILLA_PLATFORM_ALLOWED_FAILURE_REASONS as _ALLOWED_REASONS_SRC,
    PAPILLA_PLATFORM_ALLOWED_FIXTURE_TYPES as _ALLOWED_FIXTURE_TYPES_SRC,
    PAPILLA_PLATFORM_ALLOWED_STATUSES as _ALLOWED_STATUSES_SRC,
    PAPILLA_PLATFORM_FAILURE_REASONS as _CANONICAL_REASONS_SRC,
    PapillaPlatformQC as _QC_CLS,
    PapillaPlatformQCError as _QC_ERROR_CLS,
    PlatformFixtureSpec as _FIX_CLS,
    _has_local_id_marker as _HAS_LOCAL_ID_MARKER,
    _verify_provenance as _VERIFY_PROVENANCE,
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
    Artifact as _ORIG_ARTIFACT,
    ReviewGraph as _ORIG_REVIEW_GRAPH,
    _AuditLogList as _ORIG_AUDIT_LOG_LIST,
)

_ORIG_RG_LOG_PROP = _ORIG_REVIEW_GRAPH.__dict__["log"]
_RG_FIELDS = MappingProxyType({
    "a": dict, "_events": list, "_log_entries": _ORIG_AUDIT_LOG_LIST,
    "_artifact_specs": dict, "_chain_bindings": dict, "_retired_decision_seals": set,
    "_version_bump_ns": dict, "_graph_nonce": str,
})
_ARTIFACT_FIELDS = frozenset(f.name for f in _dc_fields(_ORIG_ARTIFACT))
_REVIEW_STATES = frozenset(_REVIEW_ALLOWED)


def _review_namespace(cls):
    # Populate CPython's lazy __slotnames__ cache before pinning the exact keys.
    # Otherwise a legitimate deepcopy of an Artifact or log changes its class layout.
    _slotnames(cls)
    # Py3.14 (PEP 649) lazily adds __annotate_func__/__annotations_cache__ on first get_type_hints;
    # prime it before pinning so cross-module import order cannot drift the namespace.
    try:
        from typing import get_type_hints as _prime_type_hints
        _prime_type_hints(cls)
    except Exception:
        pass
    namespace = type.__getattribute__(cls, "__dict__")
    return cls, type.__getattribute__(cls, "__mro__"), MappingProxyType(dict(namespace))


# PythonSlicer 3.9 has a native list.__getattribute__. Inspect only user classes.
_RG_NAMESPACES = tuple(
    _review_namespace(base)
    for cls in (_ORIG_REVIEW_GRAPH, _ORIG_AUDIT_LOG_LIST, _ORIG_ARTIFACT)
    for base in type.__getattribute__(cls, "__mro__") if base is not object and base is not list
)

__all__ = [
    "PapillaPlatformStepError",
    "papilla_platform_diagnostics",
]

# Private immutable bindings captured at import time for monkeypatch resilience.
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_ISCLOSE = _math_mod.isclose
_UD_NORMALIZE = _ud_mod.normalize

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons

_CANONICAL_REASONS: Tuple[str, ...] = tuple(_CANONICAL_REASONS_SRC)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(_ALLOWED_REASONS_SRC)
_ALLOWED_FIXTURE_TYPES: FrozenSet[str] = frozenset(_ALLOWED_FIXTURE_TYPES_SRC)
_ALLOWED_STATUSES: FrozenSet[str] = frozenset(_ALLOWED_STATUSES_SRC)

_FIX_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_FIX_CLS))
_TOOTH_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_TOOTH_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_PER_FIX_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_PER_FIX_CLS))
_PAIR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_PAIR_CLS))
_TOOTH_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_TOOTH_MEAS_CLS))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))

_MAX_ABS_COORD: float = 1e9
_MAX_ABS_METRIC: float = 1e9
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_FIXTURES: int = 128
_MAX_TEETH: int = 128
_UNIT_AXIS_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-9
_REVERIFY_ABS_TOL: float = 1e-9


class PapillaPlatformStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside papilla & platform diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return _ISCLOSE(actual, expected, rel_tol=_REVERIFY_REL_TOL, abs_tol=_REVERIFY_ABS_TOL)


def _nfc(text: str) -> str:
    return _UD_NORMALIZE("NFC", text)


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
        raise PapillaPlatformStepError(str(exc)) from None
    if _HAS_LOCAL_ID_MARKER(clean):
        raise PapillaPlatformStepError("identifier: PHI_OR_F06_FORBIDDEN")
    return clean


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_ABS_METRIC,
) -> float:
    if type(value) is not float:
        raise PapillaPlatformStepError(f"{name}: EXPECTED_EXACT_FLOAT")
    if not _ISFINITE(value):
        raise PapillaPlatformStepError(f"{name}: NON_FINITE_FLOAT")
    if max_abs is not None and abs(value) > max_abs:
        raise PapillaPlatformStepError(f"{name}: FLOAT_OUT_OF_RANGE")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise PapillaPlatformStepError(f"{name}: FLOAT_OUT_OF_DOMAIN")
    return _clean_zero(value)


def _exact_int(value: Any, name: str, *, min_value: int = 0, max_value: int = _MAX_FACES) -> int:
    if type(value) is not int:
        raise PapillaPlatformStepError(f"{name}: EXPECTED_EXACT_INT")
    if value < min_value or value > max_value:
        raise PapillaPlatformStepError(f"{name}: INT_OUT_OF_RANGE")
    return value


def _exact_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise PapillaPlatformStepError(f"{name}: EXPECTED_EXACT_BOOL")
    return value


def _exact_vec3(
    value: Any,
    name: str,
    *,
    max_abs: Optional[float] = _MAX_ABS_COORD,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise PapillaPlatformStepError(f"{name}: EXPECTED_EXACT_VEC3")
    return (
        _exact_float(value[0], f"{name}[0]", allow_negative=True, allow_zero=True, max_abs=max_abs),
        _exact_float(value[1], f"{name}[1]", allow_negative=True, allow_zero=True, max_abs=max_abs),
        _exact_float(value[2], f"{name}[2]", allow_negative=True, allow_zero=True, max_abs=max_abs),
    )


def _safe_unit3(vec: Tuple[float, float, float], name: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale == 0.0:
        raise PapillaPlatformStepError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    if scale <= 1.0:
        sq = x * x + y * y + z * z
        if _ISFINITE(sq) and abs(sq - 1.0) <= 4e-16:
            return (_clean_zero(x), _clean_zero(y), _clean_zero(z))
    sx, sy, sz = x / scale, y / scale, z / scale
    nrm = _HYPOT(sx, sy, sz)
    if not _ISFINITE(nrm) or nrm == 0.0:
        raise PapillaPlatformStepError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = _clean_zero(sx / nrm), _clean_zero(sy / nrm), _clean_zero(sz / nrm)
    if not (_ISFINITE(ux) and _ISFINITE(uy) and _ISFINITE(uz)):
        raise PapillaPlatformStepError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _check_buccal_not_collinear(
    b_unit: Tuple[float, float, float],
    u_unit: Tuple[float, float, float],
) -> None:
    dot_bu = b_unit[0] * u_unit[0] + b_unit[1] * u_unit[1] + b_unit[2] * u_unit[2]
    px = b_unit[0] - dot_bu * u_unit[0]
    py = b_unit[1] - dot_bu * u_unit[1]
    pz = b_unit[2] - dot_bu * u_unit[2]
    nrm = _HYPOT(px, py, pz)
    if not _ISFINITE(nrm) or nrm <= 1e-9:
        raise PapillaPlatformStepError("buccal_dir_lps: COLLINEAR_WITH_FIXTURE_AXIS")


def _pair_horiz_dist(
    p_a: Tuple[float, float, float],
    u_a: Tuple[float, float, float],
    p_b: Tuple[float, float, float],
    u_b: Tuple[float, float, float],
) -> float:
    dx, dy, dz = p_b[0] - p_a[0], p_b[1] - p_a[1], p_b[2] - p_a[2]
    if not (_ISFINITE(dx) and _ISFINITE(dy) and _ISFINITE(dz)):
        raise PapillaPlatformStepError("inter_implant: COORD_OVERFLOW")
    sx, sy, sz = u_a[0] + u_b[0], u_a[1] + u_b[1], u_a[2] + u_b[2]
    sn = _HYPOT(sx, sy, sz)
    um = (sx / sn, sy / sn, sz / sn) if sn > 1e-12 else u_a
    proj = dx * um[0] + dy * um[1] + dz * um[2]
    dh = _HYPOT(dx - proj * um[0], dy - proj * um[1], dz - proj * um[2])
    if not _ISFINITE(dh):
        raise PapillaPlatformStepError("inter_implant: DIST_OVERFLOW")
    return _clean_zero(dh)


def _tooth_horiz_edge(
    p_fix: Tuple[float, float, float],
    u_fix: Tuple[float, float, float],
    r_plat: float,
    root_pt: Tuple[float, float, float],
) -> float:
    dx, dy, dz = root_pt[0] - p_fix[0], root_pt[1] - p_fix[1], root_pt[2] - p_fix[2]
    if not (_ISFINITE(dx) and _ISFINITE(dy) and _ISFINITE(dz)):
        raise PapillaPlatformStepError("implant_to_tooth: COORD_OVERFLOW")
    proj = dx * u_fix[0] + dy * u_fix[1] + dz * u_fix[2]
    dh = _HYPOT(dx - proj * u_fix[0], dy - proj * u_fix[1], dz - proj * u_fix[2])
    if not _ISFINITE(dh):
        raise PapillaPlatformStepError("implant_to_tooth: DIST_OVERFLOW")
    return _clean_zero(dh - r_plat)


def _plain_dict(value: object) -> bool:
    # Inspect key types before lookups or equality can dispatch to a str subclass.
    return type(value) is dict and all(type(k) is str for k in value)


def _check_review_classes() -> None:
    if type(_ORIG_RG_LOG_PROP) is not property:
        raise PapillaPlatformStepError("review_graph: INVALID_CLASS")
    for cls, mro, original in _RG_NAMESPACES:
        current_mro = type.__getattribute__(cls, "__mro__")
        current = type.__getattribute__(cls, "__dict__")
        if (len(current_mro) != len(mro) or any(a is not b for a, b in zip(current_mro, mro))
                or len(current) != len(original)
                or any(type(k) is not str or k not in original or original[k] is not v
                       for k, v in current.items())):
            raise PapillaPlatformStepError("review_graph: MODIFIED_CLASS")


def _check_review_artifacts(artifacts: dict, specs: dict) -> None:
    if not _plain_dict(artifacts) or not _plain_dict(specs) or artifacts.keys() != specs.keys():
        raise PapillaPlatformStepError("review_graph: INVALID_ARTIFACT_KEYS")
    for aid, artifact in artifacts.items():
        if type(artifact) is not _ORIG_ARTIFACT:
            raise PapillaPlatformStepError("review_graph: INVALID_ARTIFACT")
        raw = object.__getattribute__(artifact, "__dict__")
        if not _plain_dict(raw) or raw.keys() != _ARTIFACT_FIELDS:
            raise PapillaPlatformStepError("review_graph: INVALID_ARTIFACT")
        deps, spec = raw["depends_on"], specs[aid]
        if (
            type(raw["id"]) is not str or raw["id"] != aid or not aid
            or type(raw["kind"]) is not str or not raw["kind"]
            or type(raw["version"]) is not int or raw["version"] < 1
            or type(raw["state"]) is not str or raw["state"] not in _REVIEW_STATES
            or type(deps) is not list or any(type(d) is not str or d == aid or d not in artifacts for d in deps)
            or type(spec) is not tuple or len(spec) != 2 or type(spec[0]) is not str
            or type(spec[1]) is not tuple or any(type(d) is not str for d in spec[1])
            or spec != (raw["kind"], tuple(deps))
        ):
            raise PapillaPlatformStepError("review_graph: INVALID_ARTIFACT")


def _valid_binding_record(record: Any) -> bool:
    if not _plain_dict(record):
        return False
    # bind_chain_decision stores string identifiers, two sets of strings, an
    # optional tuple of scope IDs, boolean flags and a monotonic timestamp.
    for key, value in record.items():
        if key in ("decision_aids", "seals"):
            if type(value) is not set or any(type(item) is not str for item in value):
                return False
        elif key == "approved_scope":
            if value is not None and (type(value) is not tuple or any(type(item) is not str for item in value)):
                return False
        elif key in ("locked", "pre_approval"):
            if type(value) is not bool:
                return False
        elif key == "locked_at_ns":
            if type(value) is not int or value < 0:
                return False
        elif type(value) is not str:
            return False
    return True


def _check_review_metadata(raw: dict) -> None:
    nonce, bumps = raw["_graph_nonce"], raw["_version_bump_ns"]
    if (
        len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce)
        or not _plain_dict(bumps) or any(type(ns) is not int or ns < 0 for ns in bumps.values())
        or any(type(seal) is not str for seal in raw["_retired_decision_seals"])
    ):
        raise PapillaPlatformStepError("review_graph: INVALID_METADATA")
    for chain, record in raw["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _valid_binding_record(record):
            raise PapillaPlatformStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
                    or type(pair[1]) is not int or pair[1] < 1):
                raise PapillaPlatformStepError("review_graph: INVALID_BINDING")


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _ORIG_REVIEW_GRAPH:
        raise PapillaPlatformStepError("review_graph: EXPECTED_EXACT_REVIEW_GRAPH_OR_NONE")
    _check_review_classes()
    raw = object.__getattribute__(review_graph, "__dict__")
    if (not _plain_dict(raw) or raw.keys() != _RG_FIELDS.keys()
            or any(type(raw[k]) is not expected for k, expected in _RG_FIELDS.items())):
        raise PapillaPlatformStepError("review_graph: MALFORMED_STATE")
    _check_review_artifacts(raw["a"], raw["_artifact_specs"])
    _check_review_metadata(raw)
    logs, events = raw["_log_entries"], raw["_events"]
    log_dict = object.__getattribute__(logs, "__dict__")
    if (not _plain_dict(log_dict) or log_dict.keys() != {"_owner"}
            or log_dict["_owner"] is not review_graph):
        raise PapillaPlatformStepError("review_graph: INVALID_LOG_OWNER")
    if list.__len__(logs) != list.__len__(events):
        raise PapillaPlatformStepError("review_graph: INVALID_LOG_LENGTH")
    for records in (logs, events):
        if not all(_plain_dict(entry) for entry in list.__iter__(records)):
            raise PapillaPlatformStepError("review_graph: INVALID_RECORD")
    return {"attached": True, "mutated": False}


def _recompute_fixture_reasons(
    *,
    fixture_type: str,
    ps_off: float,
    has_ov: bool,
    min_sink: Optional[float],
    max_sink: Optional[float],
    min_supra: Optional[float],
    buccal_wall: Optional[float],
    th: Dict[str, float],
) -> Tuple[str, ...]:
    if not has_ov:
        return ("NO_CRESTAL_BONE_OVERLAP",)
    assert min_sink is not None and max_sink is not None
    rset: set[str] = set()
    if fixture_type == "bone_level":
        if min_sink < th["min_subcrestal_sink_mm"] - _btol(th["min_subcrestal_sink_mm"]):
            rset.add("PLATFORM_SINK_TOO_SHALLOW")
        if max_sink > th["max_subcrestal_sink_mm"] + _btol(th["max_subcrestal_sink_mm"]):
            rset.add("PLATFORM_SINK_TOO_DEEP")
        if ps_off < th["min_platform_switch_offset_mm"] - _btol(th["min_platform_switch_offset_mm"]):
            rset.add("PLATFORM_SWITCH_OFFSET_INSUFFICIENT")
    else:
        assert min_supra is not None
        if min_supra < th["min_tissue_level_supracrestal_collar_mm"] - _btol(
            th["min_tissue_level_supracrestal_collar_mm"]
        ):
            rset.add("TISSUE_LEVEL_COLLAR_SUBMERGED")
    if buccal_wall is None:
        rset.add("BUCCAL_COLLAR_WALL_UNAVAILABLE")
    elif buccal_wall < th["min_buccal_collar_wall_mm"] - _btol(th["min_buccal_collar_wall_mm"]):
        rset.add("BUCCAL_COLLAR_WALL_TOO_THIN")
    return tuple(r for r in _CANONICAL_REASONS if r in rset)


def papilla_platform_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free,
    ``allow_nan=False`` JSON summary for :class:`ivn.papilla_platform_qc.PapillaPlatformQC`.

    Always sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates
    ``review_graph``.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")
    rg_info = _inspect_review_graph_readonly(review_graph)

    # 1. Strict dataclass dict & type validation (blocks subclasses, @property, EvilStr keys, extra attrs).
    try:
        raw_qc = _VALIDATE_STRICT_DC(qc_result, _QC_FIELDS, label="qc_result", expected_type=_QC_CLS)
    except PhiF06GuardError as exc:
        raise PapillaPlatformStepError(str(exc)) from None

    # 2. Defense-in-depth class validation (still independently cross-verified below even if monkeypatched).
    try:
        _QC_CLS.validate(qc_result)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise PapillaPlatformStepError("qc_result: FAILED_CLASS_VALIDATION") from None

    # 3. Validate case_id, failure_reasons, governance flags, and unit buccal direction.
    clean_case_id = _guard_id(raw_qc["case_id"], "case_id")
    try:
        reasons = _VALIDATE_CLOSED_REASONS(raw_qc["failure_reasons"], _ALLOWED_REASONS, field_name="failure_reasons")
    except PhiF06GuardError as exc:
        raise PapillaPlatformStepError(str(exc)) from None

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise PapillaPlatformStepError("qc_result.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise PapillaPlatformStepError("qc_result.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise PapillaPlatformStepError("qc_result.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise PapillaPlatformStepError("qc_result.review_mode: MUST_BE_DRAFT_AI")
    if _exact_bool(raw_qc["requires_doctor_confirmation"], "qc_result.requires_doctor_confirmation") is not True:
        raise PapillaPlatformStepError("qc_result.requires_doctor_confirmation: MUST_BE_TRUE")
    if _exact_bool(raw_qc["phi_free"], "qc_result.phi_free") is not True:
        raise PapillaPlatformStepError("qc_result.phi_free: MUST_BE_TRUE")

    b_dir = _exact_vec3(raw_qc["buccal_dir_lps"], "qc_result.buccal_dir_lps", max_abs=2.0)
    b_norm = _HYPOT(b_dir[0], b_dir[1], b_dir[2])
    if not _ISFINITE(b_norm) or abs(b_norm - 1.0) > _UNIT_AXIS_TOL:
        raise PapillaPlatformStepError("qc_result.buccal_dir_lps: NOT_UNIT_VECTOR")

    # 4. Validate thresholds independently from raw __dict__.
    thr_obj = raw_qc["thresholds"]
    try:
        raw_thr = _VALIDATE_STRICT_DC(thr_obj, _THR_FIELDS, label="thresholds", expected_type=_THR_CLS)
    except PhiF06GuardError as exc:
        raise PapillaPlatformStepError(str(exc)) from None
    try:
        _THR_CLS.validate(thr_obj)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise PapillaPlatformStepError("thresholds: FAILED_CLASS_VALIDATION") from None

    th: Dict[str, float] = {
        "min_subcrestal_sink_mm": _exact_float(
            raw_thr["min_subcrestal_sink_mm"], "thresholds.min_subcrestal_sink_mm", allow_negative=True, allow_zero=True
        ),
        "max_subcrestal_sink_mm": _exact_float(
            raw_thr["max_subcrestal_sink_mm"], "thresholds.max_subcrestal_sink_mm", allow_negative=True, allow_zero=True
        ),
        "min_tissue_level_supracrestal_collar_mm": _exact_float(
            raw_thr["min_tissue_level_supracrestal_collar_mm"],
            "thresholds.min_tissue_level_supracrestal_collar_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "min_platform_switch_offset_mm": _exact_float(
            raw_thr["min_platform_switch_offset_mm"],
            "thresholds.min_platform_switch_offset_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "min_implant_to_implant_crestal_mm": _exact_float(
            raw_thr["min_implant_to_implant_crestal_mm"],
            "thresholds.min_implant_to_implant_crestal_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "min_implant_to_tooth_crestal_mm": _exact_float(
            raw_thr["min_implant_to_tooth_crestal_mm"],
            "thresholds.min_implant_to_tooth_crestal_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "max_contact_to_bone_crest_papilla_mm": _exact_float(
            raw_thr["max_contact_to_bone_crest_papilla_mm"],
            "thresholds.max_contact_to_bone_crest_papilla_mm",
            allow_negative=False,
            allow_zero=True,
        ),
        "min_buccal_collar_wall_mm": _exact_float(
            raw_thr["min_buccal_collar_wall_mm"],
            "thresholds.min_buccal_collar_wall_mm",
            allow_negative=False,
            allow_zero=True,
        ),
    }
    if th["min_subcrestal_sink_mm"] > th["max_subcrestal_sink_mm"]:
        raise PapillaPlatformStepError("thresholds: MIN_SUBCRESTAL_SINK_EXCEEDS_MAX")

    # 5. Validate fixtures and adjacent_teeth tuples independently.
    raw_fix = raw_qc["fixtures"]
    if type(raw_fix) is not tuple or len(raw_fix) < 1 or len(raw_fix) > _MAX_FIXTURES:
        raise PapillaPlatformStepError("qc_result.fixtures: INVALID_TUPLE")
    fix_clean: List[Dict[str, Any]] = []
    seen_fix_nfc: set[str] = set()
    sort_fix: List[Tuple[str, str]] = []
    for idx, f_obj in enumerate(raw_fix):
        try:
            fd = _VALIDATE_STRICT_DC(f_obj, _FIX_FIELDS, label=f"fixtures[{idx}]", expected_type=_FIX_CLS)
        except PhiF06GuardError as exc:
            raise PapillaPlatformStepError(str(exc)) from None
        sid = _guard_id(fd["site_id"], f"fixtures[{idx}].site_id")
        nfc = _nfc(sid)
        if nfc in seen_fix_nfc:
            raise PapillaPlatformStepError("fixtures: DUPLICATE_SITE_ID")
        seen_fix_nfc.add(nfc)
        sort_fix.append((nfc, sid))
        ft = fd["fixture_type"]
        if type(ft) is not str or ft not in _ALLOWED_FIXTURE_TYPES:
            raise PapillaPlatformStepError(f"fixtures[{idx}].fixture_type: INVALID")
        ctr = _exact_vec3(fd["platform_center_lps"], f"fixtures[{idx}].platform_center_lps", max_abs=_MAX_ABS_COORD)
        ax_raw = _exact_vec3(fd["axis_apical_to_coronal_lps"], f"fixtures[{idx}].axis_apical_to_coronal_lps", max_abs=None)
        u_ax = _safe_unit3(ax_raw, f"fixtures[{idx}].axis_apical_to_coronal_lps")
        _check_buccal_not_collinear(b_dir, u_ax)
        r_plat = _exact_float(
            fd["platform_radius_mm"], f"fixtures[{idx}].platform_radius_mm", allow_negative=False, allow_zero=False
        )
        r_abut = _exact_float(
            fd["abutment_connection_radius_mm"],
            f"fixtures[{idx}].abutment_connection_radius_mm",
            allow_negative=False,
            allow_zero=False,
        )
        if r_abut > r_plat:
            raise PapillaPlatformStepError(f"fixtures[{idx}]: ABUTMENT_EXCEEDS_PLATFORM")
        collar = _exact_float(
            fd["polished_collar_height_mm"],
            f"fixtures[{idx}].polished_collar_height_mm",
            allow_negative=False,
            allow_zero=True,
        )
        fix_clean.append(
            {
                "site_id": sid,
                "fixture_type": ft,
                "platform_center_lps": ctr,
                "axis_unit_lps": u_ax,
                "platform_radius_mm": r_plat,
                "abutment_connection_radius_mm": r_abut,
                "polished_collar_height_mm": collar,
            }
        )
    if sort_fix != sorted(sort_fix):
        raise PapillaPlatformStepError("fixtures: NOT_CANONICALLY_SORTED")

    raw_teeth = raw_qc["adjacent_teeth"]
    if type(raw_teeth) is not tuple or len(raw_teeth) > _MAX_TEETH:
        raise PapillaPlatformStepError("qc_result.adjacent_teeth: INVALID_TUPLE")
    teeth_clean: List[Dict[str, Any]] = []
    seen_teeth_nfc: set[str] = set()
    sort_teeth: List[Tuple[str, str]] = []
    for idx, t_obj in enumerate(raw_teeth):
        try:
            td = _VALIDATE_STRICT_DC(t_obj, _TOOTH_FIELDS, label=f"adjacent_teeth[{idx}]", expected_type=_TOOTH_CLS)
        except PhiF06GuardError as exc:
            raise PapillaPlatformStepError(str(exc)) from None
        tid = _guard_id(td["tooth_id"], f"adjacent_teeth[{idx}].tooth_id")
        nfc = _nfc(tid)
        if nfc in seen_teeth_nfc:
            raise PapillaPlatformStepError("adjacent_teeth: DUPLICATE_TOOTH_ID")
        seen_teeth_nfc.add(nfc)
        sort_teeth.append((nfc, tid))
        cej = _exact_vec3(td["cej_crest_point_lps"], f"adjacent_teeth[{idx}].cej_crest_point_lps", max_abs=_MAX_ABS_COORD)
        root = _exact_vec3(
            td["root_surface_point_lps"], f"adjacent_teeth[{idx}].root_surface_point_lps", max_abs=_MAX_ABS_COORD
        )
        cpt_raw = td["contact_point_lps"]
        cpt = (
            None
            if cpt_raw is None
            else _exact_vec3(cpt_raw, f"adjacent_teeth[{idx}].contact_point_lps", max_abs=_MAX_ABS_COORD)
        )
        teeth_clean.append(
            {
                "tooth_id": tid,
                "cej_crest_point_lps": cej,
                "root_surface_point_lps": root,
                "contact_point_lps": cpt,
            }
        )
    if sort_teeth != sorted(sort_teeth):
        raise PapillaPlatformStepError("adjacent_teeth: NOT_CANONICALLY_SORTED")

    # 6. Validate counts, booleans, and measurements independently.
    topo_ok = _exact_bool(raw_qc["mesh_topology_valid"], "qc_result.mesh_topology_valid")
    has_ov = _exact_bool(raw_qc["has_crestal_bone_overlap"], "qc_result.has_crestal_bone_overlap")
    passed = _exact_bool(raw_qc["passed"], "qc_result.passed")
    status = raw_qc["status"]
    if type(status) is not str or status not in _ALLOWED_STATUSES:
        raise PapillaPlatformStepError("qc_result.status: INVALID_STATUS")

    n_bone_v = _exact_int(raw_qc["n_bone_vertices"], "qc_result.n_bone_vertices", min_value=4 if topo_ok else 3, max_value=_MAX_VERTICES)
    n_bone_f = _exact_int(raw_qc["n_bone_faces"], "qc_result.n_bone_faces", min_value=4 if topo_ok else 1, max_value=_MAX_FACES)
    n_fix = _exact_int(raw_qc["n_fixtures"], "qc_result.n_fixtures", min_value=1, max_value=_MAX_FIXTURES)
    n_teeth = _exact_int(raw_qc["n_adjacent_teeth"], "qc_result.n_adjacent_teeth", min_value=0, max_value=_MAX_TEETH)
    if n_fix != len(fix_clean) or n_teeth != len(teeth_clean):
        raise PapillaPlatformStepError("qc_result.counts: MISMATCH")

    raw_per = raw_qc["per_fixture"]
    raw_pairs = raw_qc["inter_implant_spacings"]
    raw_tmeas = raw_qc["implant_to_tooth_measurements"]
    if type(raw_per) is not tuple or type(raw_pairs) is not tuple or type(raw_tmeas) is not tuple:
        raise PapillaPlatformStepError("qc_result.measurements: MUST_BE_TUPLES")

    agg_keys = (
        "min_bone_level_sink_mm",
        "max_bone_level_sink_mm",
        "min_tissue_level_supracrestal_collar_mm",
        "min_platform_switch_offset_mm",
        "min_inter_implant_crestal_mm",
        "min_implant_to_tooth_crestal_mm",
        "max_contact_to_bone_crest_papilla_mm",
        "min_buccal_collar_wall_mm",
    )

    per_out: List[Dict[str, Any]] = []
    pairs_out: List[Dict[str, Any]] = []
    tmeas_out: List[Dict[str, Any]] = []
    metrics_out: Dict[str, Optional[float]] = {k: None for k in agg_keys}

    if not topo_ok:
        if has_ov is not False or len(raw_per) != 0 or len(raw_pairs) != 0 or len(raw_tmeas) != 0:
            raise PapillaPlatformStepError("qc_result: INVALID_STATE_WHEN_TOPOLOGY_INVALID")
        for k in agg_keys:
            if raw_qc[k] is not None:
                raise PapillaPlatformStepError(f"qc_result.{k}: MUST_BE_NONE")
        exp_reasons: Tuple[str, ...] = ("MESH_TOPOLOGY_INVALID",)
        exp_status = "FAIL"
        exp_passed = False
    else:
        if len(raw_per) != n_fix:
            raise PapillaPlatformStepError("qc_result.per_fixture: LENGTH_MISMATCH")
        per_clean: List[Dict[str, Any]] = []
        for idx, (pf_obj, fd) in enumerate(zip(raw_per, fix_clean)):
            try:
                pfd = _VALIDATE_STRICT_DC(pf_obj, _PER_FIX_FIELDS, label=f"per_fixture[{idx}]", expected_type=_PER_FIX_CLS)
                pf_reasons = _VALIDATE_CLOSED_REASONS(
                    pfd["failure_reasons"], _ALLOWED_REASONS, field_name=f"per_fixture[{idx}].failure_reasons"
                )
            except PhiF06GuardError as exc:
                raise PapillaPlatformStepError(str(exc)) from None
            psid = _guard_id(pfd["site_id"], f"per_fixture[{idx}].site_id")
            pft = pfd["fixture_type"]
            if psid != fd["site_id"] or pft != fd["fixture_type"]:
                raise PapillaPlatformStepError(f"per_fixture[{idx}]: IDENTITY_MISMATCH")
            r_plat = _exact_float(
                pfd["platform_radius_mm"], f"per_fixture[{idx}].platform_radius_mm", allow_negative=False, allow_zero=False
            )
            r_abut = _exact_float(
                pfd["abutment_connection_radius_mm"],
                f"per_fixture[{idx}].abutment_connection_radius_mm",
                allow_negative=False,
                allow_zero=False,
            )
            collar = _exact_float(
                pfd["polished_collar_height_mm"],
                f"per_fixture[{idx}].polished_collar_height_mm",
                allow_negative=False,
                allow_zero=True,
            )
            ps_off = _exact_float(
                pfd["platform_switch_offset_mm"],
                f"per_fixture[{idx}].platform_switch_offset_mm",
                allow_negative=False,
                allow_zero=True,
            )
            if (
                not _fmatch(r_plat, fd["platform_radius_mm"])
                or not _fmatch(r_abut, fd["abutment_connection_radius_mm"])
                or not _fmatch(collar, fd["polished_collar_height_mm"])
                or not _fmatch(ps_off, r_plat - r_abut)
            ):
                raise PapillaPlatformStepError(f"per_fixture[{idx}]: GEOMETRY_MISMATCH")
            pf_ov = _exact_bool(pfd["has_crestal_bone_overlap"], f"per_fixture[{idx}].has_crestal_bone_overlap")
            pf_pass = _exact_bool(pfd["passed"], f"per_fixture[{idx}].passed")

            min_sink: Optional[float]
            max_sink: Optional[float]
            min_supra: Optional[float]
            b_wall: Optional[float]
            if not pf_ov:
                for mk in ("min_subcrestal_sink_mm", "max_subcrestal_sink_mm", "min_supracrestal_collar_mm", "buccal_collar_wall_mm"):
                    if pfd[mk] is not None:
                        raise PapillaPlatformStepError(f"per_fixture[{idx}].{mk}: MUST_BE_NONE")
                min_sink = max_sink = min_supra = b_wall = None
            else:
                min_sink = _exact_float(
                    pfd["min_subcrestal_sink_mm"],
                    f"per_fixture[{idx}].min_subcrestal_sink_mm",
                    allow_negative=True,
                    allow_zero=True,
                )
                max_sink = _exact_float(
                    pfd["max_subcrestal_sink_mm"],
                    f"per_fixture[{idx}].max_subcrestal_sink_mm",
                    allow_negative=True,
                    allow_zero=True,
                )
                if min_sink > max_sink + 1e-12:
                    raise PapillaPlatformStepError(f"per_fixture[{idx}]: MIN_SINK_EXCEEDS_MAX")
                b_wall = None if pfd["buccal_collar_wall_mm"] is None else _exact_float(
                    pfd["buccal_collar_wall_mm"],
                    f"per_fixture[{idx}].buccal_collar_wall_mm",
                    allow_negative=True,
                    allow_zero=True,
                )
                if pft == "tissue_level":
                    min_supra = _exact_float(
                        pfd["min_supracrestal_collar_mm"],
                        f"per_fixture[{idx}].min_supracrestal_collar_mm",
                        allow_negative=True,
                        allow_zero=True,
                    )
                    if not _fmatch(min_supra, min(collar, -max_sink)):
                        raise PapillaPlatformStepError(f"per_fixture[{idx}].min_supracrestal_collar_mm: MISMATCH")
                else:
                    if pfd["min_supracrestal_collar_mm"] is not None:
                        raise PapillaPlatformStepError(f"per_fixture[{idx}].min_supracrestal_collar_mm: MUST_BE_NONE")
                    min_supra = None

            exp_pf_reasons = _recompute_fixture_reasons(
                fixture_type=pft,
                ps_off=ps_off,
                has_ov=pf_ov,
                min_sink=min_sink,
                max_sink=max_sink,
                min_supra=min_supra,
                buccal_wall=b_wall,
                th=th,
            )
            if pf_reasons != exp_pf_reasons or pf_pass is not (len(exp_pf_reasons) == 0):
                raise PapillaPlatformStepError(f"per_fixture[{idx}]: VERDICT_MISMATCH")
            row = {
                "site_id": psid,
                "fixture_type": pft,
                "platform_radius_mm": r_plat,
                "abutment_connection_radius_mm": r_abut,
                "polished_collar_height_mm": collar,
                "platform_switch_offset_mm": ps_off,
                "has_crestal_bone_overlap": pf_ov,
                "min_subcrestal_sink_mm": min_sink,
                "max_subcrestal_sink_mm": max_sink,
                "min_supracrestal_collar_mm": min_supra,
                "buccal_collar_wall_mm": b_wall,
                "failure_reasons": list(pf_reasons),
                "passed": pf_pass,
            }
            per_clean.append(row)
            per_out.append(row)

        all_ov = all(r["has_crestal_bone_overlap"] for r in per_clean)
        if has_ov is not all_ov:
            raise PapillaPlatformStepError("qc_result.has_crestal_bone_overlap: MISMATCH")

        if not has_ov:
            if len(raw_pairs) != 0 or len(raw_tmeas) != 0:
                raise PapillaPlatformStepError("qc_result: NON_EMPTY_PAIRS_WITHOUT_OVERLAP")
            for k in agg_keys:
                if raw_qc[k] is not None:
                    raise PapillaPlatformStepError(f"qc_result.{k}: MUST_BE_NONE")
            exp_reasons = ("NO_CRESTAL_BONE_OVERLAP",)
            exp_status = "UNKNOWN"
            exp_passed = False
        else:
            exp_n_pairs = (n_fix * (n_fix - 1)) // 2
            if len(raw_pairs) != exp_n_pairs:
                raise PapillaPlatformStepError("qc_result.inter_implant_spacings: LENGTH_MISMATCH")
            p_idx = 0
            min_pair_edge: Optional[float] = None
            any_pair_fail = False
            max_pap_h: Optional[float] = None
            any_pap_fail = False
            missing_papilla = False
            for i in range(n_fix):
                for j in range(i + 1, n_fix):
                    try:
                        pd = _VALIDATE_STRICT_DC(
                            raw_pairs[p_idx], _PAIR_FIELDS, label=f"inter_implant[{p_idx}]", expected_type=_PAIR_CLS
                        )
                    except PhiF06GuardError as exc:
                        raise PapillaPlatformStepError(str(exc)) from None
                    p_idx += 1
                    sa = _guard_id(pd["site_id_a"], "inter_implant.site_id_a")
                    sb = _guard_id(pd["site_id_b"], "inter_implant.site_id_b")
                    if sa != fix_clean[i]["site_id"] or sb != fix_clean[j]["site_id"]:
                        raise PapillaPlatformStepError("inter_implant: ID_ORDER_MISMATCH")
                    c2c = _exact_float(
                        pd["center_to_center_horizontal_mm"],
                        "inter_implant.center_to_center_horizontal_mm",
                        allow_negative=False,
                        allow_zero=True,
                    )
                    edge = _exact_float(
                        pd["edge_to_edge_crestal_mm"],
                        "inter_implant.edge_to_edge_crestal_mm",
                        allow_negative=True,
                        allow_zero=True,
                    )
                    spacing_ok = _exact_bool(pd["spacing_passed"], "inter_implant.spacing_passed")
                    p_pass = _exact_bool(pd["passed"], "inter_implant.passed")
                    if pd["contact_point_lps"] is not None:
                        _exact_vec3(pd["contact_point_lps"], "inter_implant.contact_point_lps")
                    height = pd["contact_to_bone_crest_mm"]
                    if height is None:
                        missing_papilla = True
                        pair_pap_ok = None
                    else:
                        if pd["contact_point_lps"] is None:
                            raise PapillaPlatformStepError("inter_implant: MISSING_CONTACT")
                        height = _exact_float(height, "inter_implant.height", allow_negative=False, allow_zero=False)
                        limit = th["max_contact_to_bone_crest_papilla_mm"]
                        pair_pap_ok = height <= limit + _btol(limit)
                        any_pap_fail |= not pair_pap_ok
                        if max_pap_h is None or height > max_pap_h:
                            max_pap_h = height
                    if (pd["papilla_height_passed"] is not pair_pap_ok
                            or p_pass is not (spacing_ok and pair_pap_ok is True)):
                        raise PapillaPlatformStepError("inter_implant: INVALID_PAPILLA_VERDICT")
                    exp_c2c = _pair_horiz_dist(
                        fix_clean[i]["platform_center_lps"],
                        fix_clean[i]["axis_unit_lps"],
                        fix_clean[j]["platform_center_lps"],
                        fix_clean[j]["axis_unit_lps"],
                    )
                    exp_edge = _clean_zero(
                        exp_c2c - fix_clean[i]["platform_radius_mm"] - fix_clean[j]["platform_radius_mm"]
                    )
                    exp_p_ok = exp_edge >= th["min_implant_to_implant_crestal_mm"] - _btol(
                        th["min_implant_to_implant_crestal_mm"]
                    )
                    if not _fmatch(c2c, exp_c2c) or not _fmatch(edge, exp_edge) or spacing_ok is not exp_p_ok:
                        raise PapillaPlatformStepError("inter_implant: RECOMPUTATION_MISMATCH")
                    if not exp_p_ok:
                        any_pair_fail = True
                    if min_pair_edge is None or edge < min_pair_edge:
                        min_pair_edge = edge
                    pairs_out.append(
                        {
                            "site_id_a": sa,
                            "site_id_b": sb,
                            "center_to_center_horizontal_mm": c2c,
                            "edge_to_edge_crestal_mm": edge,
                            "spacing_passed": spacing_ok,
                            "contact_to_bone_crest_mm": height,
                            "papilla_height_passed": pair_pap_ok,
                            "passed": p_pass,
                        }
                    )

            exp_n_tm = n_fix * n_teeth
            if len(raw_tmeas) != exp_n_tm:
                raise PapillaPlatformStepError("qc_result.implant_to_tooth_measurements: LENGTH_MISMATCH")
            edge_mat: List[List[float]] = []
            tooth_min_e: List[float] = []
            for td in teeth_clean:
                edges_t = [
                    _tooth_horiz_edge(
                        fc["platform_center_lps"],
                        fc["axis_unit_lps"],
                        fc["platform_radius_mm"],
                        td["root_surface_point_lps"],
                    )
                    for fc in fix_clean
                ]
                edge_mat.append(edges_t)
                tooth_min_e.append(min(edges_t))

            tm_idx = 0
            min_tooth_edge: Optional[float] = None
            any_tooth_sp_fail = False
            for f_idx, fc in enumerate(fix_clean):
                for t_idx, td in enumerate(teeth_clean):
                    try:
                        tmd = _VALIDATE_STRICT_DC(
                            raw_tmeas[tm_idx],
                            _TOOTH_MEAS_FIELDS,
                            label=f"implant_to_tooth[{tm_idx}]",
                            expected_type=_TOOTH_MEAS_CLS,
                        )
                    except PhiF06GuardError as exc:
                        raise PapillaPlatformStepError(str(exc)) from None
                    tm_idx += 1
                    tsid = _guard_id(tmd["site_id"], "implant_to_tooth.site_id")
                    ttid = _guard_id(tmd["tooth_id"], "implant_to_tooth.tooth_id")
                    if tsid != fc["site_id"] or ttid != td["tooth_id"]:
                        raise PapillaPlatformStepError("implant_to_tooth: ID_ORDER_MISMATCH")
                    edge = _exact_float(
                        tmd["edge_to_root_surface_mm"],
                        "implant_to_tooth.edge_to_root_surface_mm",
                        allow_negative=True,
                        allow_zero=True,
                    )
                    sp_pass = _exact_bool(tmd["spacing_passed"], "implant_to_tooth.spacing_passed")
                    exp_edge = edge_mat[t_idx][f_idx]
                    exp_sp_ok = exp_edge >= th["min_implant_to_tooth_crestal_mm"] - _btol(
                        th["min_implant_to_tooth_crestal_mm"]
                    )
                    if not _fmatch(edge, exp_edge) or sp_pass is not exp_sp_ok:
                        raise PapillaPlatformStepError("implant_to_tooth: SPACING_MISMATCH")
                    if not exp_sp_ok:
                        any_tooth_sp_fail = True
                    if min_tooth_edge is None or edge < min_tooth_edge:
                        min_tooth_edge = edge

                    is_nearest = abs(exp_edge - tooth_min_e[t_idx]) <= _REVERIFY_ABS_TOL
                    expect_c = td["contact_point_lps"] is not None and is_nearest
                    c2b_raw = tmd["contact_to_bone_crest_mm"]
                    pap_pass_raw = tmd["papilla_height_passed"]
                    c2b_val: Optional[float]
                    pap_pass_val: Optional[bool]
                    if is_nearest and c2b_raw is None:
                        missing_papilla = True
                    if expect_c and c2b_raw is not None:
                        c2b_val = _exact_float(
                            c2b_raw, "implant_to_tooth.contact_to_bone_crest_mm", allow_negative=False, allow_zero=False
                        )
                        pap_pass_val = _exact_bool(pap_pass_raw, "implant_to_tooth.papilla_height_passed")
                        c_pt = td["contact_point_lps"]
                        cej_pt = td["cej_crest_point_lps"]
                        u_f = fc["axis_unit_lps"]
                        min_cej_h = (
                            (c_pt[0] - cej_pt[0]) * u_f[0]
                            + (c_pt[1] - cej_pt[1]) * u_f[1]
                            + (c_pt[2] - cej_pt[2]) * u_f[2]
                        )
                        if min_cej_h <= 0.0:
                            raise PapillaPlatformStepError("implant_to_tooth: INVERTED_CONTACT")
                        if c2b_val < min_cej_h - _REVERIFY_ABS_TOL - _REVERIFY_REL_TOL * max(1.0, abs(min_cej_h)):
                            raise PapillaPlatformStepError("implant_to_tooth: CONTACT_HEIGHT_BELOW_CEJ_BOUND")
                        exp_pap_ok = c2b_val <= th["max_contact_to_bone_crest_papilla_mm"] + _btol(
                            th["max_contact_to_bone_crest_papilla_mm"]
                        )
                        if pap_pass_val is not exp_pap_ok:
                            raise PapillaPlatformStepError("implant_to_tooth: PAPILLA_PASSED_MISMATCH")
                        if not exp_pap_ok:
                            any_pap_fail = True
                        if max_pap_h is None or c2b_val > max_pap_h:
                            max_pap_h = c2b_val
                    else:
                        if c2b_raw is not None or pap_pass_raw is not None:
                            raise PapillaPlatformStepError("implant_to_tooth: UNEXPECTED_CONTACT_HEIGHT")
                        c2b_val = None
                        pap_pass_val = None

                    tmeas_out.append(
                        {
                            "site_id": tsid,
                            "tooth_id": ttid,
                            "edge_to_root_surface_mm": edge,
                            "contact_to_bone_crest_mm": c2b_val,
                            "spacing_passed": sp_pass,
                            "papilla_height_passed": pap_pass_val,
                        }
                    )

            bl_rows = [r for r in per_clean if r["fixture_type"] == "bone_level"]
            tl_rows = [r for r in per_clean if r["fixture_type"] == "tissue_level"]
            exp_aggs: Dict[str, Optional[float]] = {
                "min_bone_level_sink_mm": min(r["min_subcrestal_sink_mm"] for r in bl_rows) if bl_rows else None,
                "max_bone_level_sink_mm": max(r["max_subcrestal_sink_mm"] for r in bl_rows) if bl_rows else None,
                "min_tissue_level_supracrestal_collar_mm": (
                    min(r["min_supracrestal_collar_mm"] for r in tl_rows) if tl_rows else None
                ),
                "min_platform_switch_offset_mm": (
                    min(r["platform_switch_offset_mm"] for r in bl_rows) if bl_rows else None
                ),
                "min_inter_implant_crestal_mm": min_pair_edge,
                "min_implant_to_tooth_crestal_mm": min_tooth_edge,
                "max_contact_to_bone_crest_papilla_mm": max_pap_h,
                "min_buccal_collar_wall_mm": (
                    None if any(r["buccal_collar_wall_mm"] is None for r in per_clean)
                    else min(r["buccal_collar_wall_mm"] for r in per_clean)
                ),
            }
            for k, exp_v in exp_aggs.items():
                act_v = raw_qc[k]
                if exp_v is None:
                    if act_v is not None:
                        raise PapillaPlatformStepError(f"qc_result.{k}: MUST_BE_NONE")
                    metrics_out[k] = None
                else:
                    af = _exact_float(act_v, f"qc_result.{k}", allow_negative=True, allow_zero=True)
                    if not _fmatch(af, exp_v):
                        raise PapillaPlatformStepError(f"qc_result.{k}: AGGREGATE_MISMATCH")
                    metrics_out[k] = af

            rset_all: set[str] = set()
            for r in per_clean:
                rset_all.update(r["failure_reasons"])
            if any_pair_fail:
                rset_all.add("INTER_IMPLANT_CRESTAL_SPACING_VIOLATION")
            if any_tooth_sp_fail:
                rset_all.add("IMPLANT_TO_TOOTH_SPACING_VIOLATION")
            if missing_papilla:
                rset_all.add("PAPILLA_EVIDENCE_UNAVAILABLE")
            if any_pap_fail:
                rset_all.add("PAPILLA_CONTACT_TO_CREST_EXCEEDED")
            exp_reasons = tuple(r for r in _CANONICAL_REASONS if r in rset_all)
            exp_passed = len(exp_reasons) == 0
            exp_status = "PASS" if exp_passed else "FAIL"
            if rset_all and rset_all <= {"PAPILLA_EVIDENCE_UNAVAILABLE", "BUCCAL_COLLAR_WALL_UNAVAILABLE"}:
                exp_status = "UNKNOWN"

    if status != exp_status or passed is not exp_passed or reasons != exp_reasons:
        raise PapillaPlatformStepError("qc_result.verdict: FAILED_INDEPENDENT_VERIFICATION")

    if not _VERIFY_PROVENANCE(raw_qc):
        raise PapillaPlatformStepError("qc_result: INVALID_PROVENANCE")

    payload: Dict[str, Any] = {
        "diagnostics_kind": "papilla_and_crestal_platform_qc",
        "case_tag": clean_case_tag,
        "case_id": clean_case_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": exp_status,
        "overall_status": exp_status,
        "passed": exp_passed,
        "failure_reasons": list(exp_reasons),
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "research_only": True,
        "phi_free": True,
        "review_graph_mutated": False,
        "review_graph_attached": rg_info["attached"],
        "buccal_dir_lps": [b_dir[0], b_dir[1], b_dir[2]],
        "mesh_topology_valid": topo_ok,
        "has_crestal_bone_overlap": has_ov,
        "counts": {
            "n_bone_vertices": n_bone_v,
            "n_bone_faces": n_bone_f,
            "n_fixtures": n_fix,
            "n_adjacent_teeth": n_teeth,
            "n_inter_implant_pairs": len(pairs_out),
            "n_implant_to_tooth_pairs": len(tmeas_out),
        },
        "thresholds": dict(th),
        "metrics": metrics_out,
        "per_fixture": per_out,
        "inter_implant_spacings": pairs_out,
        "implant_to_tooth_measurements": tmeas_out,
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(payload)
        _JSON_DUMPS(payload, allow_nan=False, sort_keys=True)
    except (PhiF06GuardError, ValueError, TypeError) as exc:
        raise PapillaPlatformStepError(str(exc)) from None

    return payload
