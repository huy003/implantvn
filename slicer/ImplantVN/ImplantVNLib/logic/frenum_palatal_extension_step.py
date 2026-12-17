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
from ivn.review import ReviewGraph as _REVIEW_GRAPH_CLS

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

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_DICOM_GEOM_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)

# ReviewGraph stores the legacy log directly and exposes the audit log via
# a property on newer runtimes. Inspect only the original backing storage.
_graph_sample = _REVIEW_GRAPH_CLS()
_GRAPH_FIELDS = frozenset(vars(_graph_sample))
_NO_LOG_PROPERTY = object()
_GRAPH_LOG_PROPERTY = _REVIEW_GRAPH_CLS.__dict__.get("log", _NO_LOG_PROPERTY)
_GRAPH_LOG_FIELD = "_log_entries" if "_log_entries" in _GRAPH_FIELDS else "log"
_GRAPH_LOG_TYPE = type(vars(_graph_sample)[_GRAPH_LOG_FIELD])
del _graph_sample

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


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Read-only verification of optional ``ReviewGraph`` without mutating any attribute."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise FrenumPalatalExtensionStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    state = object.__getattribute__(review_graph, "__dict__")
    if (
        type(state) is not dict
        or any(type(key) is not str for key in state)
        or state.keys() != _GRAPH_FIELDS
        or _REVIEW_GRAPH_CLS.__dict__.get("log", _NO_LOG_PROPERTY) is not _GRAPH_LOG_PROPERTY
    ):
        raise FrenumPalatalExtensionStepError("review_graph: MALFORMED_STATE")
    artifacts = state["a"]
    log_entries = state[_GRAPH_LOG_FIELD]
    if type(artifacts) is not dict or type(log_entries) is not _GRAPH_LOG_TYPE:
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
