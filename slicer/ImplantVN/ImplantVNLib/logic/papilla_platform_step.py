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


# ---------------------------------------------------------------------------
# Wave 25 (#202): Hardened zero-echo preset loader, bone ROI extractor,
# per-quadrant Step 7 multi-implant adapter & Vietnamese status formatter
# ---------------------------------------------------------------------------

from collections.abc import Mapping as _AbcMapping, Sequence as _AbcSequence
from dataclasses import dataclass as _dataclass
import os as _os_mod
from pathlib import Path as _Path
import stat as _stat_mod
import sys as _sys_mod
from typing import Sequence as _Sequence, Union as _Union

import numpy as _np
from scipy.ndimage import binary_fill_holes as _BINARY_FILL_HOLES

from ivn.geom.grid import LabelMap as _LABEL_MAP_CLS
from ivn.mesh_offset import (
    MeshOffsetError as _MESH_OFFSET_ERROR,
    iso_surface as _ISO_SURFACE,
)
from ivn.papilla_platform_qc import (
    evaluate_papilla_platform_qc as _EVAL_PAPILLA_QC,
)

# Bound at module load so post-import monkeypatching cannot weaken parsing or math.
_JSON_LOADS = _json_mod.loads
_JSON_DECODE_ERROR = _json_mod.JSONDecodeError
_COPYSIGN = _math_mod.copysign
_CEIL = _math_mod.ceil
_FLOOR = _math_mod.floor
_COS = _math_mod.cos
_SIN = _math_mod.sin

DEFAULT_PAPILLA_PLATFORM_QC_PRESET: _Path = (
    _Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "papilla_platform_qc_ivn.json"
)
_MAX_PRESET_BYTES: int = 65536
_MAX_DISCLAIMER_CHARS: int = 1024
_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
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
        "fixture_type",
        "abutment_to_platform_radius_ratio",
        "polished_collar_height_mm",
        "roi_radius_mm",
        "target_roi_voxel_mm",
    }
)
_VALID_PERMANENT_FDI: FrozenSet[int] = frozenset(
    list(range(11, 19))
    + list(range(21, 29))
    + list(range(31, 39))
    + list(range(41, 49))
)
_VALID_FDI_QUADRANTS: FrozenSet[int] = frozenset({1, 2, 3, 4})
_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_MIN_DIRECTION_NORM: float = 1e-12
_MAX_ADAPTER_SITES: int = 16
_MIN_PRESET_ROI_RADIUS_MM: float = 6.0
_MAX_PRESET_ROI_RADIUS_MM: float = 15.0
_MAX_EFFECTIVE_ROI_RADIUS_MM: float = 30.0
_MIN_TARGET_ROI_VOXEL_MM: float = 0.20
_MAX_TARGET_ROI_VOXEL_MM: float = 1.00
_MIN_DIAMETER_MM: float = 0.5
_MAX_DIAMETER_MM: float = 20.0
_MAX_COLLAR_HEIGHT_MM: float = 10.0

PAPILLA_PLATFORM_ADAPTER_REASONS: Tuple[str, ...] = (
    "BUCCAL_DIRECTION_UNVERIFIED",
    "CROSS_QUADRANT_MIDLINE_UNVERIFIED",
    "BONE_GRID_PRECISION_BAND",
)
_ADAPTER_ALLOWED_REASONS: FrozenSet[str] = frozenset(PAPILLA_PLATFORM_ADAPTER_REASONS)
_ALL_ALLOWED_DISPLAY_REASONS: FrozenSet[str] = _ALLOWED_REASONS | _ADAPTER_ALLOWED_REASONS
_HARD_FAIL_ENGINE_REASONS: FrozenSet[str] = frozenset(
    {
        "MESH_TOPOLOGY_INVALID",
        "PLATFORM_SINK_TOO_SHALLOW",
        "PLATFORM_SINK_TOO_DEEP",
        "TISSUE_LEVEL_COLLAR_SUBMERGED",
        "PLATFORM_SWITCH_OFFSET_INSUFFICIENT",
        "INTER_IMPLANT_CRESTAL_SPACING_VIOLATION",
        "IMPLANT_TO_TOOTH_SPACING_VIOLATION",
        "PAPILLA_CONTACT_TO_CREST_EXCEEDED",
        "BUCCAL_COLLAR_WALL_TOO_THIN",
    }
)
_BUCCAL_ONLY_ENGINE_REASONS: FrozenSet[str] = frozenset(
    {
        "BUCCAL_COLLAR_WALL_TOO_THIN",
        "BUCCAL_COLLAR_WALL_UNAVAILABLE",
    }
)
_ALLOWED_BONE_SOURCES: FrozenSet[str] = frozenset(
    {"model_node", "labelmap_roi_marching_tets"}
)

_UNKNOWN_PAPILLA_QC_STATUS: str = (
    "QC mào xương và gai nướu liên trụ: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)


@_dataclass(frozen=True)
class PapillaPlatformQCPreset:
    """Validated chairside preset for Step 7 crestal platform & papilla QC."""

    schema_version: int
    preset_id: str
    preset_source: str
    thresholds: _THR_CLS
    fixture_type: str
    abutment_to_platform_radius_ratio: float
    polished_collar_height_mm: float
    roi_radius_mm: float
    target_roi_voxel_mm: float
    disclaimer_vi: str
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True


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
    raise PapillaPlatformStepError("papilla_platform_qc_preset: NON_FINITE_JSON_CONSTANT")


def _reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise PapillaPlatformStepError("papilla_platform_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _preset_exact_float(
    value: object,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_value: float = 100.0,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: NUMERIC_OVERFLOW") from None
    if not _ISFINITE(fv):
        raise PapillaPlatformStepError("papilla_platform_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _COPYSIGN(1.0, fv) < 0.0:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_value:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: PARAMETER_OUT_OF_RANGE")
    if not allow_negative:
        if allow_zero:
            if fv < 0.0:
                raise PapillaPlatformStepError("papilla_platform_qc_preset: NEGATIVE_PARAMETER_REJECTED")
        else:
            if fv <= 0.0:
                raise PapillaPlatformStepError("papilla_platform_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    elif not allow_zero and fv == 0.0:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: ZERO_PARAMETER_REJECTED")
    return _clean_zero(fv)


def _validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _MAX_DISCLAIMER_CHARS:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        clean = _VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except PhiF06GuardError:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: DISCLAIMER_POLICY_REJECTED") from None
    if _HAS_LOCAL_ID_MARKER(clean):
        raise PapillaPlatformStepError("papilla_platform_qc_preset: DISCLAIMER_POLICY_REJECTED")
    return clean


def _is_macos_root_alias(path: _Path) -> bool:
    return _sys_mod.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _assert_not_symlink_or_junction(cur: _Path) -> None:
    if _is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise PapillaPlatformStepError("papilla_platform_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise PapillaPlatformStepError("papilla_platform_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _os_mod.lstat(cur)
    except PapillaPlatformStepError:
        raise
    except OSError:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _stat_mod.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: SYMLINK_PATH_REJECTED")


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
            raise PapillaPlatformStepError("papilla_platform_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        # Start at anchor + parts[1]; never lstat the anchor itself (drive root / UNC root).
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
        raise PapillaPlatformStepError("papilla_platform_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not _stat_mod.S_ISREG(lst.st_mode)
    ):
        raise PapillaPlatformStepError("papilla_platform_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _MAX_PRESET_BYTES:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _os_mod.lstat(resolved)
    except OSError:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not _stat_mod.S_ISREG(rst.st_mode)
    ):
        raise PapillaPlatformStepError("papilla_platform_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _MAX_PRESET_BYTES:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _os_mod.O_RDONLY | getattr(_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _os_mod.open(_os_mod.fspath(path), flags)
    except OSError:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _os_mod.fstat(fd)
        if (
            not _stat_mod.S_ISREG(fst.st_mode)
            or fst.st_size > _MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
            or (rst.st_dev, rst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _os_mod.read(fd, _MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_PRESET_BYTES:
                raise PapillaPlatformStepError("papilla_platform_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except PapillaPlatformStepError:
        raise
    except OSError:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_UTF8") from None


def load_papilla_platform_qc_preset(
    preset_path: Optional[_Union[_Path, str, _os_mod.PathLike]] = None,
) -> PapillaPlatformQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/papilla_platform_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_PAPILLA_PLATFORM_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise PapillaPlatformStepError("papilla_platform_qc_preset: EMPTY_PRESET_PATH")
        path = _Path(preset_path)
    elif isinstance(preset_path, _os_mod.PathLike):
        try:
            raw_fspath = _os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise PapillaPlatformStepError("papilla_platform_qc_preset: EMPTY_PRESET_PATH")
        path = _Path(raw_fspath)
    else:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_PRESET_PATH")

    text = _read_regular_preset_text(path)
    try:
        raw = _JSON_LOADS(
            text,
            parse_constant=_reject_non_finite_preset_constant,
            object_pairs_hook=_reject_duplicate_preset_keys,
        )
    except PapillaPlatformStepError:
        raise
    except (_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _PRESET_TOP_KEYS:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _is_valid_preset_token(preset_id):
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_PRESET_ID")
    preset_id = _guard_id(preset_id, "preset_id")

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _ALLOWED_PRESET_SOURCES:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise PapillaPlatformStepError("papilla_platform_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise PapillaPlatformStepError("papilla_platform_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise PapillaPlatformStepError("papilla_platform_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise PapillaPlatformStepError("papilla_platform_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _PRESET_ASSUMPTIONS_KEYS:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    fixture_type = assumptions["fixture_type"]
    if type(fixture_type) is not str or fixture_type != "bone_level":
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_FIXTURE_TYPE")

    abut_ratio = _preset_exact_float(
        assumptions["abutment_to_platform_radius_ratio"],
        allow_negative=False,
        allow_zero=False,
        max_value=1.0,
    )
    if abut_ratio != 1.0:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: FLUSH_ABUTMENT_RATIO_PINNED")

    collar_h = _preset_exact_float(
        assumptions["polished_collar_height_mm"],
        allow_negative=False,
        allow_zero=True,
        max_value=_MAX_COLLAR_HEIGHT_MM,
    )
    if collar_h != 0.0:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: COLLAR_HEIGHT_PINNED_ZERO")

    roi_radius = _preset_exact_float(
        assumptions["roi_radius_mm"],
        allow_negative=False,
        allow_zero=False,
        max_value=_MAX_PRESET_ROI_RADIUS_MM,
    )
    if roi_radius < _MIN_PRESET_ROI_RADIUS_MM or roi_radius > _MAX_PRESET_ROI_RADIUS_MM:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: ROI_RADIUS_OUT_OF_RANGE")

    target_voxel = _preset_exact_float(
        assumptions["target_roi_voxel_mm"],
        allow_negative=False,
        allow_zero=False,
        max_value=_MAX_TARGET_ROI_VOXEL_MM,
    )
    if target_voxel < _MIN_TARGET_ROI_VOXEL_MM or target_voxel > _MAX_TARGET_ROI_VOXEL_MM:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: TARGET_VOXEL_OUT_OF_RANGE")

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_PARAMETERS_SECTION")

    min_sink = _preset_exact_float(
        params["min_subcrestal_sink_mm"], allow_negative=True, allow_zero=True, max_value=50.0
    )
    max_sink = _preset_exact_float(
        params["max_subcrestal_sink_mm"], allow_negative=True, allow_zero=True, max_value=50.0
    )
    if min_sink > max_sink:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: MIN_SINK_EXCEEDS_MAX")

    min_tl_supra = _preset_exact_float(
        params["min_tissue_level_supracrestal_collar_mm"], allow_negative=False, allow_zero=True, max_value=20.0
    )
    min_ps_off = _preset_exact_float(
        params["min_platform_switch_offset_mm"], allow_negative=False, allow_zero=True, max_value=10.0
    )
    if min_ps_off != 0.0:
        raise PapillaPlatformStepError("papilla_platform_qc_preset: PLATFORM_SWITCH_OFFSET_PINNED_ZERO")

    min_imp_imp = _preset_exact_float(
        params["min_implant_to_implant_crestal_mm"], allow_negative=False, allow_zero=True, max_value=50.0
    )
    min_imp_tooth = _preset_exact_float(
        params["min_implant_to_tooth_crestal_mm"], allow_negative=False, allow_zero=True, max_value=50.0
    )
    max_pap_h = _preset_exact_float(
        params["max_contact_to_bone_crest_papilla_mm"], allow_negative=False, allow_zero=False, max_value=50.0
    )
    min_buccal = _preset_exact_float(
        params["min_buccal_collar_wall_mm"], allow_negative=False, allow_zero=True, max_value=20.0
    )

    try:
        thresholds = _THR_CLS(
            min_subcrestal_sink_mm=min_sink,
            max_subcrestal_sink_mm=max_sink,
            min_tissue_level_supracrestal_collar_mm=min_tl_supra,
            min_platform_switch_offset_mm=min_ps_off,
            min_implant_to_implant_crestal_mm=min_imp_imp,
            min_implant_to_tooth_crestal_mm=min_imp_tooth,
            max_contact_to_bone_crest_papilla_mm=max_pap_h,
            min_buccal_collar_wall_mm=min_buccal,
        )
    except (_QC_ERROR_CLS, ValueError, TypeError):
        raise PapillaPlatformStepError("papilla_platform_qc_preset: INVALID_THRESHOLDS") from None

    return PapillaPlatformQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        fixture_type=fixture_type,
        abutment_to_platform_radius_ratio=abut_ratio,
        polished_collar_height_mm=collar_h,
        roi_radius_mm=roi_radius,
        target_roi_voxel_mm=target_voxel,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _coerce_adapter_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise PapillaPlatformStepError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise PapillaPlatformStepError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise PapillaPlatformStepError(f"{label}: INVALID_NUMERIC_VALUE") from None
    if not _ISFINITE(fv):
        raise PapillaPlatformStepError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _coerce_adapter_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_ABS_COORD,
) -> Tuple[float, float, float]:
    """Coerce a duck-typed 3-vector (tuple, list, or 1D non-bool ndarray) into plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif callable(getattr(value, "tolist", None)) and getattr(value, "ndim", None) == 1:
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        if shape != (3,) or str(dtype) == "bool":
            raise PapillaPlatformStepError(f"{label}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise PapillaPlatformStepError(f"{label}: INVALID_VEC3")
    else:
        raise PapillaPlatformStepError(f"{label}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise PapillaPlatformStepError(f"{label}: INVALID_VEC3")
    out = (
        _coerce_adapter_float(raw_seq[0], f"{label}[0]"),
        _coerce_adapter_float(raw_seq[1], f"{label}[1]"),
        _coerce_adapter_float(raw_seq[2], f"{label}[2]"),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise PapillaPlatformStepError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _normalize_adapter_dir(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    raw_norm = _HYPOT(vec[0], vec[1], vec[2])
    if not _ISFINITE(raw_norm) or raw_norm <= _MIN_DIRECTION_NORM:
        raise PapillaPlatformStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return _safe_unit3(vec, label)


def _labelmap_stride_and_step(
    bone_labelmap: Any,
    target_voxel_mm: float,
) -> Tuple[_np.ndarray, _np.ndarray, _np.ndarray, int, float]:
    if type(bone_labelmap) is not _LABEL_MAP_CLS:
        raise PapillaPlatformStepError("bone_labelmap: EXPECTED_EXACT_LABELMAP")
    aff = _np.asarray(bone_labelmap.affine, dtype=_np.float64)
    if aff.shape != (4, 4) or not bool(_np.all(_np.isfinite(aff))):
        raise PapillaPlatformStepError("bone_labelmap: INVALID_AFFINE")
    a3 = aff[:3, :3]
    t3 = aff[:3, 3]
    sp = _np.linalg.norm(a3, axis=0)
    min_sp = float(_np.min(sp))
    max_sp = float(_np.max(sp))
    if not (_ISFINITE(min_sp) and _ISFINITE(max_sp) and min_sp > 1e-6):
        raise PapillaPlatformStepError("bone_labelmap: INVALID_SPACING")
    stride = max(1, int(_FLOOR(target_voxel_mm / min_sp)))
    effective_step_mm = _clean_zero(max_sp * float(stride))
    return a3, t3, sp, stride, effective_step_mm


def extract_closed_bone_roi_mesh_from_labelmap(
    bone_labelmap: Any,
    platform_centers_lps: _Sequence[Any],
    *,
    roi_radius_mm: float = 7.0,
    target_voxel_mm: float = 0.40,
) -> Tuple[_np.ndarray, _np.ndarray, float]:
    """Extract a closed 2-manifold ``CBCT_LPS`` bone ROI mesh from a ``[k, j, i]`` ``LabelMap``.

    Uses plain integer striding (NEVER max-pooling, which would bias bone walls thicker)
    and ``ivn.mesh_offset.iso_surface(..., method="marching_tets")`` with a 1-voxel outer
    border so the resulting mesh is guaranteed closed, outward-oriented, and free of
    self-intersections and pinch vertices.
    """
    radius = _coerce_adapter_float(roi_radius_mm, "roi_radius_mm")
    if radius < _MIN_PRESET_ROI_RADIUS_MM or radius > _MAX_EFFECTIVE_ROI_RADIUS_MM:
        raise PapillaPlatformStepError("bone_roi: ROI_RADIUS_OUT_OF_RANGE")
    target_vox = _coerce_adapter_float(target_voxel_mm, "target_voxel_mm")
    if target_vox < 0.05 or target_vox > 2.0:
        raise PapillaPlatformStepError("bone_roi: TARGET_VOXEL_OUT_OF_RANGE")

    a3, t3, sp, stride, effective_step_mm = _labelmap_stride_and_step(bone_labelmap, target_vox)

    if isinstance(platform_centers_lps, (str, bytes, bytearray, _AbcMapping, set, frozenset)) or not isinstance(
        platform_centers_lps, _AbcSequence
    ):
        raise PapillaPlatformStepError("bone_roi: INVALID_PLATFORM_CENTERS")
    if len(platform_centers_lps) < 1 or len(platform_centers_lps) > _MAX_ADAPTER_SITES:
        raise PapillaPlatformStepError("bone_roi: INVALID_PLATFORM_CENTERS")
    clean_centers = [
        _coerce_adapter_vec3(pt, f"platform_centers_lps[{idx}]")
        for idx, pt in enumerate(platform_centers_lps)
    ]
    centers = _np.asarray(clean_centers, dtype=_np.float64)

    data = bone_labelmap.data
    nk, nj, ni = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])

    try:
        ijk = _np.linalg.solve(a3, (centers - t3).T).T
    except _np.linalg.LinAlgError:
        raise PapillaPlatformStepError("bone_labelmap: SINGULAR_AFFINE") from None
    if not bool(_np.all(_np.isfinite(ijk))):
        raise PapillaPlatformStepError("bone_roi: NON_FINITE_VOXEL_COORDS")

    pad_i = int(_CEIL(radius / float(sp[0]))) + stride
    pad_j = int(_CEIL(radius / float(sp[1]))) + stride
    pad_k = int(_CEIL(radius / float(sp[2]))) + stride

    lo_i = max(0, int(_FLOOR(float(_np.min(ijk[:, 0])))) - pad_i)
    lo_j = max(0, int(_FLOOR(float(_np.min(ijk[:, 1])))) - pad_j)
    lo_k = max(0, int(_FLOOR(float(_np.min(ijk[:, 2])))) - pad_k)
    hi_i = min(ni, int(_CEIL(float(_np.max(ijk[:, 0])))) + pad_i + 1)
    hi_j = min(nj, int(_CEIL(float(_np.max(ijk[:, 1])))) + pad_j + 1)
    hi_k = min(nk, int(_CEIL(float(_np.max(ijk[:, 2])))) + pad_k + 1)

    if lo_i >= hi_i or lo_j >= hi_j or lo_k >= hi_k:
        raise PapillaPlatformStepError("bone_roi: NO_BONE_NEAR_PLATFORMS")

    # LabelMap.data is [k, j, i]; transpose to [i, j, k] matching affine columns (i, j, k).
    sub_kji = data[lo_k:hi_k:stride, lo_j:hi_j:stride, lo_i:hi_i:stride]
    sub_ijk = _np.transpose(sub_kji, (2, 1, 0))
    si, sj, sk = int(sub_ijk.shape[0]), int(sub_ijk.shape[1]), int(sub_ijk.shape[2])
    if si == 0 or sj == 0 or sk == 0:
        raise PapillaPlatformStepError("bone_roi: NO_BONE_NEAR_PLATFORMS")

    nz = _np.argwhere(sub_ijk)
    if len(nz) == 0:
        raise PapillaPlatformStepError("bone_roi: NO_BONE_NEAR_PLATFORMS")

    ijk_nz = _np.empty((len(nz), 3), dtype=_np.float64)
    ijk_nz[:, 0] = float(lo_i) + nz[:, 0].astype(_np.float64) * float(stride)
    ijk_nz[:, 1] = float(lo_j) + nz[:, 1].astype(_np.float64) * float(stride)
    ijk_nz[:, 2] = float(lo_k) + nz[:, 2].astype(_np.float64) * float(stride)
    pts_nz = ijk_nz @ a3.T + t3[None, :]

    r2 = radius * radius
    in_roi_nz = _np.zeros(len(nz), dtype=bool)
    for c_pt in centers:
        diff = pts_nz - c_pt[None, :]
        in_roi_nz |= (diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]) <= r2

    if not bool(_np.any(in_roi_nz)):
        raise PapillaPlatformStepError("bone_roi: NO_BONE_NEAR_PLATFORMS")

    kept = nz[in_roi_nz]
    p_min, q_min, r_min = int(kept[:, 0].min()), int(kept[:, 1].min()), int(kept[:, 2].min())
    p_max, q_max, r_max = int(kept[:, 0].max()), int(kept[:, 1].max()), int(kept[:, 2].max())

    tight_shape = (p_max - p_min + 1, q_max - q_min + 1, r_max - r_min + 1)
    tight_mask = _np.zeros(tight_shape, dtype=bool)
    tight_mask[
        kept[:, 0] - p_min,
        kept[:, 1] - q_min,
        kept[:, 2] - r_min,
    ] = True
    # Fill strictly 6-enclosed interior marrow voids (zero effect on outer crest/buccal/open defects)
    # so marching_tets never emits negative-signed-volume inner shells rejected by topology QC.
    tight_mask = _BINARY_FILL_HOLES(tight_mask)
    phi = _np.ones((tight_shape[0] + 2, tight_shape[1] + 2, tight_shape[2] + 2), dtype=_np.float32)
    phi[1:-1, 1:-1, 1:-1] = _np.where(tight_mask, _np.float32(-1.0), _np.float32(1.0))

    try:
        iso = _ISO_SURFACE(phi, 1.0, (-1.0, -1.0, -1.0), method="marching_tets")
    except (_MESH_OFFSET_ERROR, ValueError, TypeError):
        raise PapillaPlatformStepError("bone_roi: ISO_SURFACE_FAILED") from None

    base_ijk = _np.array(
        [
            float(lo_i + p_min * stride),
            float(lo_j + q_min * stride),
            float(lo_k + r_min * stride),
        ],
        dtype=_np.float64,
    )
    v_ijk = base_ijk[None, :] + _np.asarray(iso.vertices, dtype=_np.float64) * float(stride)
    v_lps = v_ijk @ a3.T + t3[None, :]
    f_lps = _np.asarray(iso.faces, dtype=_np.int64)
    if len(v_lps) < 4 or len(f_lps) < 4:
        raise PapillaPlatformStepError("bone_roi: ISO_SURFACE_FAILED")
    return v_lps, f_lps, effective_step_mm


def _parse_site_id_and_quadrant(raw_ident: object) -> Tuple[str, Optional[int]]:
    if type(raw_ident) is int:
        if raw_ident not in _VALID_PERMANENT_FDI:
            raise PapillaPlatformStepError("sites: INVALID_PERMANENT_FDI")
        return f"FDI-{raw_ident}", raw_ident // 10
    if type(raw_ident) is str:
        clean_sid = _guard_id(raw_ident, "site_id")
        if (
            len(clean_sid) == 6
            and clean_sid.startswith("FDI-")
            and clean_sid[4:].isascii()
            and clean_sid[4:].isdigit()
        ):
            fdi_num = int(clean_sid[4:])
            if fdi_num in _VALID_PERMANENT_FDI:
                return clean_sid, fdi_num // 10
        return clean_sid, None
    raise PapillaPlatformStepError("sites: INVALID_SITE_IDENTIFIER")


def _pick_non_collinear_placeholder_buccal(
    axes_coronal: _Sequence[Tuple[float, float, float]],
) -> Tuple[float, float, float]:
    """Deterministic unit vector strictly non-collinear with every fixture axis.

    Used ONLY to execute the core engine for sink & spacing when no explicit 2-point
    buccal markup is supplied; buccal-wall metrics and reasons from this placeholder
    are ALWAYS discarded and never reported as verified.
    """
    candidates: List[Tuple[float, float, float]] = [
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ]
    for k in range(1, 33):
        ang = 0.19634954084936207 * float(k)  # pi / 16
        candidates.append(_safe_unit3((_COS(ang), _SIN(ang), 0.35), "placeholder_buccal"))
    for cand in candidates:
        ok = True
        for u_ax in axes_coronal:
            dot_bu = cand[0] * u_ax[0] + cand[1] * u_ax[1] + cand[2] * u_ax[2]
            perp = _HYPOT(
                cand[0] - dot_bu * u_ax[0],
                cand[1] - dot_bu * u_ax[1],
                cand[2] - dot_bu * u_ax[2],
            )
            if not _ISFINITE(perp) or perp <= 0.1:
                ok = False
                break
        if ok:
            return cand
    raise PapillaPlatformStepError("buccal_dir_lps: UNABLE_TO_CONSTRUCT_ORTHOGONAL_VECTOR")


def _within_precision_band(
    qc: _QC_CLS,
    *,
    effective_step_mm: float,
    buccal_verified: bool,
) -> bool:
    """True when any passing geometric measurement is within ``effective_step_mm`` of its threshold."""
    if effective_step_mm <= 0.0 or not qc.mesh_topology_valid or not qc.has_crestal_bone_overlap:
        return False
    th = qc.thresholds

    def _margin_tight(margin: float, thr: float) -> bool:
        return margin >= -_btol(thr) and margin < effective_step_mm

    for pf in qc.per_fixture:
        if not pf.has_crestal_bone_overlap:
            continue
        if pf.fixture_type == "bone_level":
            assert pf.min_subcrestal_sink_mm is not None and pf.max_subcrestal_sink_mm is not None
            if _margin_tight(
                pf.min_subcrestal_sink_mm - th.min_subcrestal_sink_mm, th.min_subcrestal_sink_mm
            ):
                return True
            if _margin_tight(
                th.max_subcrestal_sink_mm - pf.max_subcrestal_sink_mm, th.max_subcrestal_sink_mm
            ):
                return True
        else:
            assert pf.min_supracrestal_collar_mm is not None
            if _margin_tight(
                pf.min_supracrestal_collar_mm - th.min_tissue_level_supracrestal_collar_mm,
                th.min_tissue_level_supracrestal_collar_mm,
            ):
                return True
        if buccal_verified and pf.buccal_collar_wall_mm is not None:
            if _margin_tight(
                pf.buccal_collar_wall_mm - th.min_buccal_collar_wall_mm,
                th.min_buccal_collar_wall_mm,
            ):
                return True

    for pair in qc.inter_implant_spacings:
        if _margin_tight(
            pair.edge_to_edge_crestal_mm - th.min_implant_to_implant_crestal_mm,
            th.min_implant_to_implant_crestal_mm,
        ):
            return True
        if pair.contact_to_bone_crest_mm is not None:
            if _margin_tight(
                th.max_contact_to_bone_crest_papilla_mm - pair.contact_to_bone_crest_mm,
                th.max_contact_to_bone_crest_papilla_mm,
            ):
                return True

    for tm in qc.implant_to_tooth_measurements:
        if _margin_tight(
            tm.edge_to_root_surface_mm - th.min_implant_to_tooth_crestal_mm,
            th.min_implant_to_tooth_crestal_mm,
        ):
            return True
        if tm.contact_to_bone_crest_mm is not None:
            if _margin_tight(
                th.max_contact_to_bone_crest_papilla_mm - tm.contact_to_bone_crest_mm,
                th.max_contact_to_bone_crest_papilla_mm,
            ):
                return True

    return False


def _is_cancelled(cancel_event: Optional[Any]) -> bool:
    if cancel_event is None:
        return False
    fn = getattr(cancel_event, "is_set", None)
    return bool(fn()) if callable(fn) else False


def attach_papilla_platform_qc_diagnostics(
    bundle: _AbcMapping[str, Any],
    *,
    case_tag: str = "step7_multi_implant",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Attach read-only ``papilla_platform_diagnostics`` on the UI thread (once per quadrant QC).

    Never mutates ``review_graph``. Rejects malformed bundles fail-closed.
    """
    if not isinstance(bundle, _AbcMapping):
        raise PapillaPlatformStepError("bundle: EXPECTED_MAPPING")
    clean_tag = _guard_id(case_tag, "case_tag")
    quadrant_qcs = bundle.get("quadrant_qcs")
    if type(quadrant_qcs) is not tuple or len(quadrant_qcs) < 1 or len(quadrant_qcs) > 4:
        raise PapillaPlatformStepError("bundle.quadrant_qcs: INVALID_QUADRANT_QCS")

    diag_entries: List[Tuple[Optional[int], Dict[str, Any]]] = []
    single_q = len(quadrant_qcs) == 1
    for item in quadrant_qcs:
        if type(item) is not tuple or len(item) != 2:
            raise PapillaPlatformStepError("bundle.quadrant_qcs: INVALID_ENTRY")
        q_key, qc_obj = item
        if q_key is not None and (type(q_key) is not int or q_key not in _VALID_FDI_QUADRANTS):
            raise PapillaPlatformStepError("bundle.quadrant_qcs: INVALID_QUADRANT_KEY")
        q_tag = clean_tag if single_q else f"{clean_tag}_Q{q_key}"
        diag = papilla_platform_diagnostics(qc_obj, case_tag=q_tag, review_graph=review_graph)
        diag_entries.append((q_key, diag))

    out = dict(bundle)
    out["quadrant_diagnostics"] = tuple(diag_entries)
    out["diagnostics"] = diag_entries[0][1] if single_q else None
    return out


def evaluate_multi_implant_papilla_platform_qc(
    sites: _Sequence[Any],
    *,
    bone_mesh_lps: Optional[Tuple[Any, Any]] = None,
    bone_labelmap: Optional[Any] = None,
    buccal_dir_lps: Optional[_Sequence[float]] = None,
    buccal_dirs_by_quadrant: Optional[_AbcMapping[int, _Sequence[float]]] = None,
    pair_contacts_lps: Optional[Dict[Tuple[str, str], Tuple[float, float, float]]] = None,
    adjacent_teeth: _Sequence[Any] = (),
    preset_path: Optional[_Union[_Path, str, _os_mod.PathLike]] = None,
    case_tag: str = "step7_papilla_qc",
    review_graph: Optional[Any] = None,
    include_diagnostics: bool = True,
    cancel_event: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate Step 7 crestal platform seating, buccal collar wall & papilla spacing QC.

    Safety & clinical honesty invariants:
    - Never invents a buccal vector from the 3-point insertion frame. Without an explicit
      2-point buccal markup for a quadrant, buccal wall is marked unverified and overall
      status can NEVER be ``PASS`` (``BUCCAL_DIRECTION_UNVERIFIED``).
    - Single engine call ONLY when all sites share one FDI quadrant (or 1 site). Multi-quadrant
      plans run one engine call per quadrant (never applying one buccal vector across quadrants)
      and do not certify cross-quadrant midline pairs (``CROSS_QUADRANT_MIDLINE_UNVERIFIED``).
    - When bone comes from a LabelMap ROI, automatically enforces the sphere-cap radius guard
      and downgrades ``PASS`` to ``UNKNOWN`` (``BONE_GRID_PRECISION_BAND``) if any passing
      margin is ``< effective_bone_grid_step_mm``.
    - When ``include_diagnostics=False`` (background worker mode), ``review_graph`` MUST be
      ``None`` and ``papilla_platform_diagnostics`` is NOT called on the worker thread.
    """
    if type(include_diagnostics) is not bool:
        raise PapillaPlatformStepError("include_diagnostics: EXPECTED_EXACT_BOOL")
    if not include_diagnostics and review_graph is not None:
        raise PapillaPlatformStepError("review_graph: MUST_BE_NONE_WITHOUT_DIAGNOSTICS")
    if (bone_mesh_lps is None) == (bone_labelmap is None):
        raise PapillaPlatformStepError("bone_input: PROVIDE_EXACTLY_ONE_BONE_SOURCE")
    if buccal_dir_lps is not None and buccal_dirs_by_quadrant is not None:
        raise PapillaPlatformStepError("buccal_dir_lps: AMBIGUOUS_BUCCAL_INPUT")

    clean_case_tag = _guard_id(case_tag, "case_tag")
    preset = load_papilla_platform_qc_preset(preset_path)

    if isinstance(sites, (str, bytes, bytearray, _AbcMapping, set, frozenset)) or not isinstance(
        sites, _AbcSequence
    ):
        raise PapillaPlatformStepError("sites: EXPECTED_SEQUENCE")
    if len(sites) < 1 or len(sites) > _MAX_ADAPTER_SITES:
        raise PapillaPlatformStepError("sites: INVALID_SITE_COUNT")

    parsed_sites: List[Dict[str, Any]] = []
    seen_nfc: set[str] = set()
    assumed_flush_abutment = False

    for idx, entry in enumerate(sites):
        if type(entry) is tuple and len(entry) == 2:
            raw_ident, pose = entry
        elif hasattr(entry, "pose") and (hasattr(entry, "fdi") or hasattr(entry, "site_id")):
            raw_ident = getattr(entry, "fdi") if hasattr(entry, "fdi") else getattr(entry, "site_id")
            pose = getattr(entry, "pose")
        else:
            raise PapillaPlatformStepError(f"sites[{idx}]: INVALID_SITE_ENTRY")

        if pose is None:
            raise PapillaPlatformStepError(f"sites[{idx}]: MISSING_POSE")

        site_id, quadrant = _parse_site_id_and_quadrant(raw_ident)
        sid_nfc = _nfc(site_id)
        if sid_nfc in seen_nfc:
            raise PapillaPlatformStepError("sites: DUPLICATE_SITE_ID")
        seen_nfc.add(sid_nfc)

        plat = _coerce_adapter_vec3(getattr(pose, "platform_lps", None), f"sites[{idx}].platform_lps")
        axis_raw = _coerce_adapter_vec3(
            getattr(pose, "axis_lps", None), f"sites[{idx}].axis_lps", max_abs=None
        )
        axis_unit = _normalize_adapter_dir(axis_raw, f"sites[{idx}].axis_lps")
        # EditPose.axis_lps points platform -> apex; engine requires apical -> coronal.
        u_coronal = (
            _clean_zero(-axis_unit[0]),
            _clean_zero(-axis_unit[1]),
            _clean_zero(-axis_unit[2]),
        )

        diameter_mm = _coerce_adapter_float(getattr(pose, "diameter_mm", None), f"sites[{idx}].diameter_mm")
        if diameter_mm < _MIN_DIAMETER_MM or diameter_mm > _MAX_DIAMETER_MM:
            raise PapillaPlatformStepError(f"sites[{idx}].diameter_mm: OUT_OF_RANGE")
        r_plat = _clean_zero(0.5 * diameter_mm)

        raw_ft = getattr(pose, "fixture_type", None)
        if raw_ft is None:
            fixture_type = preset.fixture_type
        elif type(raw_ft) is str and raw_ft in _ALLOWED_FIXTURE_TYPES:
            fixture_type = raw_ft
        else:
            raise PapillaPlatformStepError(f"sites[{idx}].fixture_type: INVALID")

        raw_r_abut = getattr(pose, "abutment_connection_radius_mm", None)
        if raw_r_abut is None:
            r_abut = _clean_zero(preset.abutment_to_platform_radius_ratio * r_plat)
            if fixture_type == "bone_level":
                assumed_flush_abutment = True
        else:
            r_abut = _coerce_adapter_float(raw_r_abut, f"sites[{idx}].abutment_connection_radius_mm")
            if r_abut <= 0.0 or r_abut > r_plat:
                raise PapillaPlatformStepError(f"sites[{idx}].abutment_connection_radius_mm: OUT_OF_RANGE")
            if fixture_type == "bone_level" and _ISCLOSE(r_abut, r_plat, rel_tol=1e-12, abs_tol=1e-12):
                assumed_flush_abutment = True

        raw_collar = getattr(pose, "polished_collar_height_mm", None)
        if raw_collar is None:
            collar_h = preset.polished_collar_height_mm
        else:
            collar_h = _coerce_adapter_float(raw_collar, f"sites[{idx}].polished_collar_height_mm")
            if collar_h < 0.0 or collar_h > _MAX_COLLAR_HEIGHT_MM:
                raise PapillaPlatformStepError(f"sites[{idx}].polished_collar_height_mm: OUT_OF_RANGE")

        try:
            spec = _FIX_CLS(
                site_id=site_id,
                fixture_type=fixture_type,
                platform_center_lps=plat,
                axis_apical_to_coronal_lps=u_coronal,
                platform_radius_mm=r_plat,
                abutment_connection_radius_mm=r_abut,
                polished_collar_height_mm=collar_h,
            )
        except (_QC_ERROR_CLS, ValueError, TypeError):
            raise PapillaPlatformStepError(f"sites[{idx}]: INVALID_FIXTURE_SPEC") from None

        parsed_sites.append(
            {
                "site_id": site_id,
                "site_nfc": sid_nfc,
                "quadrant": quadrant,
                "spec": spec,
                "platform_lps": plat,
                "u_coronal": u_coronal,
                "platform_radius_mm": r_plat,
            }
        )

    if len(parsed_sites) > 1 and any(item["quadrant"] is None for item in parsed_sites):
        raise PapillaPlatformStepError("sites: MULTI_SITE_REQUIRES_PERMANENT_FDI")

    # Group fixtures by FDI quadrant (deterministic sorted order).
    groups_map: Dict[Optional[int], List[Dict[str, Any]]] = {}
    for item in parsed_sites:
        q_key = item["quadrant"]
        if q_key not in groups_map:
            groups_map[q_key] = []
        groups_map[q_key].append(item)

    sorted_q_keys: List[Optional[int]] = sorted(
        groups_map.keys(), key=lambda q: (-1 if q is None else q)
    )
    cross_quadrant = len(sorted_q_keys) > 1

    # Validate buccal direction inputs.
    norm_single_buccal: Optional[Tuple[float, float, float]] = None
    if buccal_dir_lps is not None:
        b_raw = _coerce_adapter_vec3(buccal_dir_lps, "buccal_dir_lps", max_abs=None)
        norm_single_buccal = _normalize_adapter_dir(b_raw, "buccal_dir_lps")

    norm_quadrant_buccals: Dict[int, Tuple[float, float, float]] = {}
    if buccal_dirs_by_quadrant is not None:
        if not isinstance(buccal_dirs_by_quadrant, _AbcMapping):
            raise PapillaPlatformStepError("buccal_dirs_by_quadrant: EXPECTED_MAPPING")
        for qk, bvec in buccal_dirs_by_quadrant.items():
            if type(qk) is not int or qk not in _VALID_FDI_QUADRANTS:
                raise PapillaPlatformStepError("buccal_dirs_by_quadrant: INVALID_QUADRANT_KEY")
            b_raw = _coerce_adapter_vec3(bvec, f"buccal_dirs_by_quadrant[{qk}]", max_abs=None)
            norm_quadrant_buccals[qk] = _normalize_adapter_dir(b_raw, f"buccal_dirs_by_quadrant[{qk}]")

    # Validate bone source & compute LabelMap effective step + sphere-cap ROI radius guard.
    bone_source: str
    effective_step_mm: float = 0.0
    eff_roi_radius_mm: Optional[float] = None
    v_model: Optional[Any] = None
    f_model: Optional[Any] = None

    if bone_mesh_lps is not None:
        if type(bone_mesh_lps) is not tuple or len(bone_mesh_lps) != 2:
            raise PapillaPlatformStepError("bone_mesh_lps: EXPECTED_VERTICES_FACES_TUPLE")
        v_model, f_model = bone_mesh_lps
        bone_source = "model_node"
    else:
        _a3, _t3, _sp, _stride, effective_step_mm = _labelmap_stride_and_step(
            bone_labelmap, preset.target_roi_voxel_mm
        )
        max_plat_r = max(item["platform_radius_mm"] for item in parsed_sites)
        required_min_roi = (
            max_plat_r
            + preset.thresholds.min_buccal_collar_wall_mm
            + 2.0 * effective_step_mm
            + 1.0
        )
        eff_roi_radius_mm = max(preset.roi_radius_mm, required_min_roi)
        if eff_roi_radius_mm > _MAX_EFFECTIVE_ROI_RADIUS_MM:
            raise PapillaPlatformStepError("bone_roi: REQUIRED_ROI_RADIUS_EXCEEDS_MAX")
        bone_source = "labelmap_roi_marching_tets"

    if _is_cancelled(cancel_event):
        return None

    # Validate pair_contacts_lps structure early if supplied.
    if pair_contacts_lps is not None and type(pair_contacts_lps) is not dict:
        raise PapillaPlatformStepError("pair_contacts_lps: EXPECTED_DICT")

    quadrant_qcs: List[Tuple[Optional[int], _QC_CLS]] = []
    quadrant_buccal_verified: Dict[Optional[int], bool] = {}
    engine_reasons_set: set[str] = set()
    adapter_reasons_set: set[str] = set()
    any_quadrant_fail = False
    any_quadrant_unknown = False

    min_bl_sinks: List[float] = []
    max_bl_sinks: List[float] = []
    min_pair_edges: List[float] = []
    verified_buccal_walls: List[float] = []
    all_quadrants_buccal_verified = True
    any_missing_verified_buccal = False
    unmeasured_papilla_contacts = False

    for q_key in sorted_q_keys:
        if _is_cancelled(cancel_event):
            return None
        q_items = groups_map[q_key]
        q_specs = tuple(item["spec"] for item in q_items)
        q_centers = [item["platform_lps"] for item in q_items]
        q_axes = [item["u_coronal"] for item in q_items]
        q_nfc_set = {item["site_nfc"] for item in q_items}

        # Resolve per-quadrant buccal vector (NEVER apply a single global buccal across quadrants!).
        q_buccal: Optional[Tuple[float, float, float]] = None
        if not cross_quadrant:
            if q_key is not None and q_key in norm_quadrant_buccals:
                q_buccal = norm_quadrant_buccals[q_key]
            elif norm_single_buccal is not None:
                q_buccal = norm_single_buccal
        else:
            if q_key is not None and q_key in norm_quadrant_buccals:
                q_buccal = norm_quadrant_buccals[q_key]

        q_buccal_verified = q_buccal is not None
        quadrant_buccal_verified[q_key] = q_buccal_verified
        if not q_buccal_verified:
            all_quadrants_buccal_verified = False
            adapter_reasons_set.add("BUCCAL_DIRECTION_UNVERIFIED")
            b_for_engine = _pick_non_collinear_placeholder_buccal(q_axes)
        else:
            assert q_buccal is not None
            b_for_engine = q_buccal

        if bone_mesh_lps is not None:
            v_bone, f_bone = v_model, f_model
        else:
            assert eff_roi_radius_mm is not None
            v_bone, f_bone, _step_q = extract_closed_bone_roi_mesh_from_labelmap(
                bone_labelmap,
                q_centers,
                roi_radius_mm=eff_roi_radius_mm,
                target_voxel_mm=preset.target_roi_voxel_mm,
            )

        if _is_cancelled(cancel_event):
            return None

        # Filter pair_contacts_lps to pairs within this quadrant.
        q_contacts: Optional[Dict[Tuple[str, str], Tuple[float, float, float]]] = None
        if pair_contacts_lps is not None:
            filtered: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
            for ck, cv in pair_contacts_lps.items():
                if type(ck) is not tuple or len(ck) != 2:
                    raise PapillaPlatformStepError("pair_contacts_lps: EXPECTED_SITE_PAIR")
                ka = _nfc(_guard_id(ck[0], "site_id"))
                kb = _nfc(_guard_id(ck[1], "site_id"))
                if ka in q_nfc_set and kb in q_nfc_set:
                    filtered[ck] = cv
            q_contacts = filtered if filtered else None

        q_teeth = () if cross_quadrant else adjacent_teeth
        q_case_id = (
            f"STEP7-PAP-Q{q_key}" if q_key is not None else "STEP7-PAP-SINGLE"
        )

        try:
            qc = _EVAL_PAPILLA_QC(
                q_specs,
                bone_vertices_lps=v_bone,
                bone_faces=f_bone,
                buccal_dir_lps=b_for_engine,
                adjacent_teeth=q_teeth,
                pair_contacts_lps=q_contacts,
                thresholds=preset.thresholds,
                case_id=q_case_id,
            )
        except (_QC_ERROR_CLS, ValueError, TypeError):
            raise PapillaPlatformStepError("papilla_platform_qc: EVALUATION_FAILED") from None

        if _is_cancelled(cancel_event):
            return None

        quadrant_qcs.append((q_key, qc))

        raw_q_reasons = set(qc.failure_reasons)
        if not q_buccal_verified:
            raw_q_reasons -= _BUCCAL_ONLY_ENGINE_REASONS

        engine_reasons_set.update(raw_q_reasons)

        if "PAPILLA_EVIDENCE_UNAVAILABLE" in raw_q_reasons:
            unmeasured_papilla_contacts = True

        q_has_hard_fail = bool(raw_q_reasons & _HARD_FAIL_ENGINE_REASONS)
        if q_has_hard_fail:
            any_quadrant_fail = True
        elif raw_q_reasons or not q_buccal_verified:
            any_quadrant_unknown = True

        if effective_step_mm > 0.0 and _within_precision_band(
            qc, effective_step_mm=effective_step_mm, buccal_verified=q_buccal_verified
        ):
            adapter_reasons_set.add("BONE_GRID_PRECISION_BAND")
            if not q_has_hard_fail:
                any_quadrant_unknown = True

        if qc.min_bone_level_sink_mm is not None:
            min_bl_sinks.append(qc.min_bone_level_sink_mm)
        if qc.max_bone_level_sink_mm is not None:
            max_bl_sinks.append(qc.max_bone_level_sink_mm)
        if qc.min_inter_implant_crestal_mm is not None:
            min_pair_edges.append(qc.min_inter_implant_crestal_mm)
        if q_buccal_verified:
            if qc.min_buccal_collar_wall_mm is not None:
                verified_buccal_walls.append(qc.min_buccal_collar_wall_mm)
            else:
                any_missing_verified_buccal = True

    if cross_quadrant:
        adapter_reasons_set.add("CROSS_QUADRANT_MIDLINE_UNVERIFIED")
        unmeasured_papilla_contacts = True

    if any_quadrant_fail:
        eff_status = "FAIL"
    elif cross_quadrant or any_quadrant_unknown or bool(adapter_reasons_set):
        eff_status = "UNKNOWN"
    else:
        eff_status = "PASS"

    eff_reasons: Tuple[str, ...] = tuple(
        r for r in _CANONICAL_REASONS if r in engine_reasons_set
    ) + tuple(
        r for r in PAPILLA_PLATFORM_ADAPTER_REASONS if r in adapter_reasons_set
    )

    if len(parsed_sites) >= 2 and pair_contacts_lps is None:
        unmeasured_papilla_contacts = True

    agg_min_buccal: Optional[float] = (
        min(verified_buccal_walls)
        if (all_quadrants_buccal_verified and not any_missing_verified_buccal and verified_buccal_walls)
        else None
    )

    bundle: Dict[str, Any] = {
        "qc": quadrant_qcs[0][1] if len(quadrant_qcs) == 1 else None,
        "quadrant_qcs": tuple(quadrant_qcs),
        "diagnostics": None,
        "quadrant_diagnostics": None,
        "status": eff_status,
        "passed": eff_status == "PASS",
        "effective_failure_reasons": eff_reasons,
        "adapter_reasons": tuple(
            r for r in PAPILLA_PLATFORM_ADAPTER_REASONS if r in adapter_reasons_set
        ),
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "bone_source": bone_source,
        "effective_bone_grid_step_mm": effective_step_mm,
        "effective_roi_radius_mm": eff_roi_radius_mm,
        "quadrants": tuple(sorted_q_keys),
        "cross_quadrant": cross_quadrant,
        "buccal_verified": all_quadrants_buccal_verified,
        "quadrant_buccal_verified": dict(quadrant_buccal_verified),
        "assumed_flush_abutment": assumed_flush_abutment,
        "unmeasured_adjacent_teeth": (len(adjacent_teeth) == 0) or cross_quadrant,
        "unmeasured_papilla_contacts": unmeasured_papilla_contacts,
        "summary_metrics": {
            "min_bone_level_sink_mm": min(min_bl_sinks) if min_bl_sinks else None,
            "max_bone_level_sink_mm": max(max_bl_sinks) if max_bl_sinks else None,
            "min_inter_implant_crestal_mm": min(min_pair_edges) if min_pair_edges else None,
            "min_buccal_collar_wall_mm": agg_min_buccal,
        },
        "disclaimer_vi": preset.disclaimer_vi,
    }

    if include_diagnostics:
        if _is_cancelled(cancel_event):
            return None
        bundle = attach_papilla_platform_qc_diagnostics(
            bundle, case_tag=clean_case_tag, review_graph=review_graph
        )

    return bundle


def _opt_finite_float(value: Any) -> Tuple[bool, Optional[float]]:
    if value is None:
        return True, None
    if type(value) is not float or not _ISFINITE(value):
        return False, None
    return True, value


def format_papilla_platform_qc_status(
    bundle: Optional[_AbcMapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese 3-line status for Step 7 papilla & crestal platform QC.

    - Zero forward/back slashes and zero F06 density/cortical tokens on every emitted line.
    - Explicitly discloses flush ``bone_level`` assumption (even for ``n == 1``), AI bone
      mask provenance & ``±step`` voxel quantization band, missing buccal markup,
      cross-quadrant midline non-certification, and unmeasured contacts / adjacent teeth.
    - Fails closed to static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` on any error or tamper.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _AbcMapping):
        return _UNKNOWN_PAPILLA_QC_STATUS

    status = bundle.get("status")
    passed = bundle.get("passed")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    bone_source = bundle.get("bone_source")
    step_mm = bundle.get("effective_bone_grid_step_mm")
    buccal_verified = bundle.get("buccal_verified")
    cross_quadrant = bundle.get("cross_quadrant")
    assumed_flush = bundle.get("assumed_flush_abutment")
    unmeasured_teeth = bundle.get("unmeasured_adjacent_teeth")
    unmeasured_contacts = bundle.get("unmeasured_papilla_contacts")
    reasons = bundle.get("effective_failure_reasons")
    summary = bundle.get("summary_metrics")
    q_diags = bundle.get("quadrant_diagnostics")

    if (
        type(status) is not str
        or status not in _ALLOWED_STATUSES
        or type(passed) is not bool
        or passed is not (status == "PASS")
        or type(preset_source) is not str
        or preset_source not in _ALLOWED_PRESET_SOURCES
        or type(bone_source) is not str
        or bone_source not in _ALLOWED_BONE_SOURCES
        or type(step_mm) is not float
        or not _ISFINITE(step_mm)
        or step_mm < 0.0
        or (bone_source == "labelmap_roi_marching_tets" and step_mm <= 0.0)
        or type(buccal_verified) is not bool
        or type(cross_quadrant) is not bool
        or type(assumed_flush) is not bool
        or type(unmeasured_teeth) is not bool
        or type(unmeasured_contacts) is not bool
        or type(summary) is not dict
    ):
        return _UNKNOWN_PAPILLA_QC_STATUS

    if not isinstance(reasons, (list, tuple)) or any(
        type(r) is not str or r not in _ALL_ALLOWED_DISPLAY_REASONS for r in reasons
    ):
        return _UNKNOWN_PAPILLA_QC_STATUS

    # Tamper guard: PASS is forbidden when buccal is unverified, cross-quadrant, or reasons exist.
    if status == "PASS" and (not buccal_verified or cross_quadrant or len(reasons) > 0):
        return _UNKNOWN_PAPILLA_QC_STATUS

    # Require attached, verified read-only diagnostics on every quadrant.
    if type(q_diags) is not tuple or len(q_diags) < 1:
        return _UNKNOWN_PAPILLA_QC_STATUS
    for item in q_diags:
        if type(item) is not tuple or len(item) != 2 or type(item[1]) is not dict:
            return _UNKNOWN_PAPILLA_QC_STATUS
        d_obj = item[1]
        if (
            d_obj.get("evidence_tier") != "ESTIMATED"
            or d_obj.get("review_mode") != "draft_ai"
            or d_obj.get("requires_doctor_confirmation") is not True
            or d_obj.get("phi_free") is not True
            or d_obj.get("review_graph_mutated") is not False
        ):
            return _UNKNOWN_PAPILLA_QC_STATUS

    try:
        _validate_preset_disclaimer(disclaimer_vi)
    except PapillaPlatformStepError:
        return _UNKNOWN_PAPILLA_QC_STATUS

    ok_min_s, min_sink = _opt_finite_float(summary.get("min_bone_level_sink_mm"))
    ok_max_s, max_sink = _opt_finite_float(summary.get("max_bone_level_sink_mm"))
    ok_pair, min_pair = _opt_finite_float(summary.get("min_inter_implant_crestal_mm"))
    ok_buc, min_buccal = _opt_finite_float(summary.get("min_buccal_collar_wall_mm"))
    if not (ok_min_s and ok_max_s and ok_pair and ok_buc):
        return _UNKNOWN_PAPILLA_QC_STATUS
    if not buccal_verified and min_buccal is not None:
        return _UNKNOWN_PAPILLA_QC_STATUS

    line1 = (
        f"QC mào xương và gai nướu liên trụ: {status} · ESTIMATED · draft_ai · "
        f"nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    if min_sink is not None and max_sink is not None:
        sink_txt = f"[{min_sink:.2f}..{max_sink:.2f}] mm"
    else:
        sink_txt = "chưa đo"
    pair_txt = f"{min_pair:.2f} mm" if min_pair is not None else "chưa đo"
    if not buccal_verified:
        buccal_txt = "chưa có hướng má"
    elif min_buccal is not None:
        buccal_txt = f"{min_buccal:.2f} mm"
    else:
        buccal_txt = "chưa đo"

    reasons_suffix = f" · Lý do: {', '.join(reasons)}" if reasons else ""
    line2 = (
        f"Độ chìm bệ: {sink_txt} · Khoảng cách mào liên trụ nhỏ nhất: {pair_txt} · "
        f"Vách xương mặt ngoài nhỏ nhất: {buccal_txt}{reasons_suffix}"
    )

    disclosures: List[str] = []
    if assumed_flush:
        disclosures.append(
            "trụ ngang xương (bone_level) kết nối ngang mặt bệ (độ lùi chuyển bệ 0.0 mm)"
        )
    if bone_source == "labelmap_roi_marching_tets":
        disclosures.append(
            f"mặt nạ xương phân đoạn AI chưa được bác sĩ duyệt (trích ROI lưới voxel ±{step_mm:.2f} mm)"
        )
    else:
        disclosures.append("lưới xương kín Model CBCT_LPS")
    if buccal_verified:
        if cross_quadrant:
            disclosures.append("hướng má ngoài theo từng cung hàm riêng")
        else:
            disclosures.append("hướng má ngoài từ 2 mốc đã chọn")
    else:
        disclosures.append("chưa có 2 mốc hướng má ngoài nên không đánh giá vách xương mặt ngoài")
    if cross_quadrant:
        disclosures.append("trụ trải nhiều cung hàm nên không chứng nhận cặp qua đường giữa")
    if unmeasured_contacts:
        disclosures.append("chưa đo điểm tiếp xúc bên liên trụ")
    if unmeasured_teeth:
        disclosures.append("chưa đo răng tự nhiên kế cận")

    line3 = "Giả định và giới hạn: " + "; ".join(disclosures) + "."

    for ln in (line1, line2, line3):
        if "/" in ln or "\\" in ln:
            return _UNKNOWN_PAPILLA_QC_STATUS
        try:
            clean_ln = _VALIDATE_CLEAN_ID(
                ln,
                field_name="status_line",
                ascii_only=False,
                max_len=_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except PhiF06GuardError:
            return _UNKNOWN_PAPILLA_QC_STATUS
        if _HAS_LOCAL_ID_MARKER(clean_ln):
            return _UNKNOWN_PAPILLA_QC_STATUS

    return "\n".join((line1, line2, line3))


__all__.extend(
    [
        "DEFAULT_PAPILLA_PLATFORM_QC_PRESET",
        "PAPILLA_PLATFORM_ADAPTER_REASONS",
        "PapillaPlatformQCPreset",
        "load_papilla_platform_qc_preset",
        "extract_closed_bone_roi_mesh_from_labelmap",
        "evaluate_multi_implant_papilla_platform_qc",
        "attach_papilla_platform_qc_diagnostics",
        "format_papilla_platform_qc_status",
    ]
)
