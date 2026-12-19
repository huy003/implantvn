"""V2-145 (BSP-M6-08): Surgical guide lateral fixation-pin (anchor-pin) trajectory,
bicortical bone purchase, lingual over-penetration, buccal entry skive angle, and
root/nerve/implant/inter-pin continuous 3D safety-corridor QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical, vendor, or safety threshold defaults: every acceptance
  threshold MUST be supplied explicitly by the caller.
- Always marks ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``, and
  ``requires_doctor_confirmation=True`` (never claims L7 clinical approval).
- Tested under ``SE(3) 1000 mm`` transforms and pin permutations, with
  scale-aware ULP boundary consistency (``1e-9 * max(1.0, abs(thr))``) and scale-safe
  unit direction norms (immune to ``1e200`` overflow and ``1e-320`` subnormals).
- Validates bone mesh topology via ``SE(3)``-invariant Euclidean vertex welding
  (``<= 1e-9 * max(1, scale)``) prior to manifold, directed half-edge orientation,
  positive closed signed-volume, and self-intersection checks (fail-closed
  ``MESH_TOPOLOGY_INVALID`` on corrupt topology; domain error on malformed arrays).
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence as AbcSequence
from dataclasses import dataclass, fields as _dc_fields
from fractions import Fraction
import hashlib
import hmac
import json
import math
import os
import secrets
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ivn.mesh_selfint import TriangleBVH, self_intersections
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    _CONFUSABLE_MAP,
    _DASH_MAP,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "FixationPinError",
    "VITAL_STRUCTURE_KINDS",
    "FIXATION_PIN_FAILURE_REASONS",
    "FIXATION_PIN_FAILURE_REASON_SET",
    "FixationPinSpec",
    "PlannedImplantObstacleSpec",
    "VitalPolylineObstacleSpec",
    "FixationPinThresholds",
    "FixationPinMeasurement",
    "FixationPinPairMeasurement",
    "FixationPinQC",
    "evaluate_fixation_pin_qc",
]

# Bind canonical guard references at import time so post-import monkeypatching on
# ivn.phi_f06_guard cannot weaken validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_DISALLOWED_DICOM_GEOM_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)

VITAL_STRUCTURE_KINDS: FrozenSet[str] = frozenset(
    {
        "ian_canal",
        "mental_foramen",
        "incisive_canal",
        "sinus_floor",
        "nasal_floor",
        "tooth_root",
    }
)

FIXATION_PIN_FAILURE_REASONS: Tuple[str, ...] = (
    "INSUFFICIENT_FIXATION_PINS",
    "MESH_TOPOLOGY_INVALID",
    "INSUFFICIENT_BONE_ENGAGEMENT",
    "LINGUAL_CORTEX_OVERPENETRATION",
    "ENTRY_SKIVE_ANGLE_EXCEEDED",
    "IMPLANT_CLEARANCE_VIOLATION",
    "VITAL_STRUCTURE_CLEARANCE_VIOLATION",
    "INTER_PIN_COLLISION_OR_CROWDING",
    "PIN_SPREAD_SPAN_INSUFFICIENT",
)
FIXATION_PIN_FAILURE_REASON_SET: FrozenSet[str] = frozenset(FIXATION_PIN_FAILURE_REASONS)

_MAX_PINS = 32
_MAX_OBSTACLES = 128
_MAX_POLYLINE_POINTS = 4096
_MAX_COORD_MM = 1e6
_MAX_LENGTH_MM = 1e4
_DEGEN_AREA_TOL = 1e-12
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-9
_GJK_MAX_ITER = 256
_GJK_EXACT_ERR_MM = 1e-13
_CONTACT_TOL_MM = 1e-12

_ALLOWED_REAL_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    }
)
_ALLOWED_INT_SCALAR_TYPES = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    }
)


class FixationPinError(ValueError):
    """Fail-closed zero-echo domain error for surgical guide fixation-pin QC."""


# =============================================================================
# Strict Scalar, Identifier & Vector Helpers (Zero Echo, Scale-Safe)
# =============================================================================


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _float_matches(actual: float, expected: float, rel_tol: float = _REVERIFY_REL_TOL) -> bool:
    return abs(actual - expected) <= rel_tol * max(1.0, abs(expected))


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        out = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise FixationPinError(str(exc)) from None
    if out in _DISALLOWED_DICOM_GEOM_KEYS:
        raise FixationPinError(f"{field_name}: PHI_MARKER_DETECTED") from None
    return out


def _norm_id_key(identifier: str) -> str:
    mapped = identifier.translate(_CONFUSABLE_MAP).translate(_DASH_MAP)
    key = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", mapped))
    return key.casefold().replace("i\u0307", "i")


def _coerce_finite_float(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = None,
) -> float:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or vtype not in _ALLOWED_REAL_SCALAR_TYPES:
        raise FixationPinError(f"{label}: INVALID_NUMERIC_TYPE") from None
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise FixationPinError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out):
        raise FixationPinError(f"{label}: NON_FINITE_NUMBER") from None
    if max_abs is not None and abs(out) > max_abs:
        raise FixationPinError(f"{label}: EXCEEDS_SAFE_RANGE") from None
    return _clean_zero(out)


def _coerce_strict_int(value: object, label: str, *, min_val: int = 0, max_val: int = 10000) -> int:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or vtype not in _ALLOWED_INT_SCALAR_TYPES:
        raise FixationPinError(f"{label}: INVALID_INT_TYPE") from None
    try:
        out = int(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise FixationPinError(f"{label}: INT_OVERFLOW_OR_INVALID") from None
    if out < min_val or out > max_val:
        raise FixationPinError(f"{label}: INT_OUT_OF_RANGE") from None
    return out


def _require_exact_float(value: object, label: str, *, max_abs: Optional[float] = None) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise FixationPinError(f"{label}: INVALID_FLOAT_FIELD") from None
    if max_abs is not None and abs(value) > max_abs:
        raise FixationPinError(f"{label}: EXCEEDS_SAFE_RANGE") from None
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise FixationPinError(f"{label}: INVALID_INT_FIELD") from None
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise FixationPinError(f"{label}: INVALID_BOOL_FIELD") from None
    return value


def _coerce_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = None,
) -> Tuple[float, float, float]:
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise FixationPinError(f"{label}: VEC3_LENGTH_INVALID") from None
        return (
            _coerce_finite_float(value[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_ or arr.dtype.kind == "b":  # type: ignore[union-attr]
            raise FixationPinError(f"{label}: VEC3_ARRAY_INVALID") from None
        return (
            _coerce_finite_float(arr[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    raise FixationPinError(f"{label}: VEC3_CONTAINER_INVALID") from None


def _require_exact_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = None,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise FixationPinError(f"{label}: INVALID_VEC3_TUPLE") from None
    return (
        _require_exact_float(value[0], f"{label}[0]", max_abs=max_abs),
        _require_exact_float(value[1], f"{label}[1]", max_abs=max_abs),
        _require_exact_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-320 subnormal underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise FixationPinError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise FixationPinError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise FixationPinError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    return (ux, uy, uz)


def _two_pass_mean(arr: np.ndarray) -> np.ndarray:
    m0 = np.mean(arr, axis=0, dtype=np.float64)
    return m0 + np.mean(arr - m0, axis=0, dtype=np.float64)


def _safe_fsum(values: np.ndarray, label: str) -> float:
    if not np.all(np.isfinite(values)):
        raise FixationPinError(f"{label}: NON_FINITE_SUM") from None
    total = math.fsum(float(x) for x in values)
    if not math.isfinite(total):
        raise FixationPinError(f"{label}: NON_FINITE_SUM") from None
    return total


# =============================================================================
# Public Frozen Dataclasses (ZERO Hardcoded Clinical/Vendor Threshold Defaults)
# =============================================================================


def _validate_pin_spec_raw(obj: object, label: str = "pin") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _PIN_SPEC_FIELDS,
            label=label,
            expected_type=FixationPinSpec,
        )
    except PhiF06GuardError as exc:
        raise FixationPinError(str(exc)) from None

    _guard_identifier(raw["pin_id"], f"{label}.pin_id")
    _require_exact_vec3(raw["entry_point_lps"], f"{label}.entry_point_lps", max_abs=_MAX_COORD_MM)
    ax = _require_exact_vec3(raw["axis_entry_to_tip_lps"], f"{label}.axis_entry_to_tip_lps")
    _safe_unit_vec3(ax, f"{label}.axis_entry_to_tip_lps")
    prad = _require_exact_float(raw["pin_radius_mm"], f"{label}.pin_radius_mm", max_abs=_MAX_LENGTH_MM)
    off = _require_exact_float(raw["sleeve_to_bone_offset_mm"], f"{label}.sleeve_to_bone_offset_mm", max_abs=_MAX_LENGTH_MM)
    depth = _require_exact_float(raw["drilling_depth_mm"], f"{label}.drilling_depth_mm", max_abs=_MAX_LENGTH_MM)
    over = _require_exact_float(raw["drill_tip_overextend_mm"], f"{label}.drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)

    if prad <= 0.0:
        raise FixationPinError(f"{label}.pin_radius_mm: MUST_BE_POSITIVE") from None
    if off < 0.0:
        raise FixationPinError(f"{label}.sleeve_to_bone_offset_mm: MUST_BE_NON_NEGATIVE") from None
    if depth <= 0.0:
        raise FixationPinError(f"{label}.drilling_depth_mm: MUST_BE_POSITIVE") from None
    if over < 0.0:
        raise FixationPinError(f"{label}.drill_tip_overextend_mm: MUST_BE_NON_NEGATIVE") from None
    return raw


def _validate_implant_obstacle_raw(obj: object, label: str = "planned_implant") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _IMPLANT_OBS_FIELDS,
            label=label,
            expected_type=PlannedImplantObstacleSpec,
        )
    except PhiF06GuardError as exc:
        raise FixationPinError(str(exc)) from None

    _guard_identifier(raw["site_id"], f"{label}.site_id")
    c0 = _require_exact_vec3(raw["coronal_center_lps"], f"{label}.coronal_center_lps", max_abs=_MAX_COORD_MM)
    c1 = _require_exact_vec3(raw["apical_center_lps"], f"{label}.apical_center_lps", max_abs=_MAX_COORD_MM)
    dx, dy, dz = c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]
    seg_len = math.hypot(dx, dy, dz)
    if not math.isfinite(seg_len) or seg_len <= 1e-9:
        raise FixationPinError(f"{label}: DEGENERATE_IMPLANT_AXIS") from None
    r0 = _require_exact_float(raw["coronal_radius_mm"], f"{label}.coronal_radius_mm", max_abs=_MAX_LENGTH_MM)
    r1 = _require_exact_float(raw["apical_radius_mm"], f"{label}.apical_radius_mm", max_abs=_MAX_LENGTH_MM)
    if r0 <= 0.0 or r1 <= 0.0:
        raise FixationPinError(f"{label}: RADII_MUST_BE_POSITIVE") from None
    return raw


def _validate_vital_obstacle_raw(obj: object, label: str = "vital_structure") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _VITAL_OBS_FIELDS,
            label=label,
            expected_type=VitalPolylineObstacleSpec,
        )
    except PhiF06GuardError as exc:
        raise FixationPinError(str(exc)) from None

    _guard_identifier(raw["structure_id"], f"{label}.structure_id")
    kind = raw["structure_kind"]
    if type(kind) is not str or kind not in VITAL_STRUCTURE_KINDS:
        raise FixationPinError(f"{label}.structure_kind: INVALID_STRUCTURE_KIND") from None
    pts = raw["points_lps"]
    if type(pts) is not tuple or len(pts) < 2 or len(pts) > _MAX_POLYLINE_POINTS:
        raise FixationPinError(f"{label}.points_lps: INVALID_POLYLINE_TUPLE") from None
    for pi, pt in enumerate(pts):
        _require_exact_vec3(pt, f"{label}.points_lps[{pi}]", max_abs=_MAX_COORD_MM)
    if math.fsum(math.dist(a, b) for a, b in zip(pts, pts[1:])) <= 1e-9:
        raise FixationPinError("vital_structure: DEGENERATE_POLYLINE") from None
    srad = _require_exact_float(raw["safety_radius_mm"], f"{label}.safety_radius_mm", max_abs=_MAX_LENGTH_MM)
    if srad < 0.0:
        raise FixationPinError(f"{label}.safety_radius_mm: MUST_BE_NON_NEGATIVE") from None
    return raw


def _validate_thresholds_raw(obj: object, label: str = "thresholds") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label=label,
            expected_type=FixationPinThresholds,
        )
    except PhiF06GuardError as exc:
        raise FixationPinError(str(exc)) from None

    mpc = _require_exact_int(raw["min_pin_count"], f"{label}.min_pin_count")
    if mpc < 1 or mpc > _MAX_PINS:
        raise FixationPinError(f"{label}.min_pin_count: OUT_OF_RANGE") from None
    for key in (
        "min_bone_engagement_mm",
        "max_lingual_protrusion_mm",
        "min_implant_clearance_mm",
        "min_vital_structure_clearance_mm",
        "min_inter_pin_clearance_mm",
        "min_pin_spread_span_mm",
    ):
        v = _require_exact_float(raw[key], f"{label}.{key}", max_abs=_MAX_COORD_MM)
        if v < 0.0:
            raise FixationPinError(f"{label}.{key}: MUST_BE_NON_NEGATIVE") from None
    skive = _require_exact_float(raw["max_entry_skive_angle_deg"], f"{label}.max_entry_skive_angle_deg", max_abs=90.0)
    if not (0.0 <= skive <= 90.0):
        raise FixationPinError(f"{label}.max_entry_skive_angle_deg: OUT_OF_RANGE") from None
    return raw


def _validate_pin_measurement_raw(obj: object, label: str = "per_pin") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _PIN_MEAS_FIELDS,
            label=label,
            expected_type=FixationPinMeasurement,
        )
    except PhiF06GuardError as exc:
        raise FixationPinError(str(exc)) from None

    _guard_identifier(raw["pin_id"], f"{label}.pin_id")
    ax_u = _require_exact_vec3(raw["axis_unit_lps"], f"{label}.axis_unit_lps", max_abs=2.0)
    if abs(math.hypot(*ax_u) - 1.0) > 1e-9:
        raise FixationPinError(f"{label}.axis_unit_lps: NOT_UNIT_VECTOR") from None
    prad = _require_exact_float(raw["pin_radius_mm"], f"{label}.pin_radius_mm", max_abs=_MAX_LENGTH_MM)
    off = _require_exact_float(raw["sleeve_to_bone_offset_mm"], f"{label}.sleeve_to_bone_offset_mm", max_abs=_MAX_LENGTH_MM)
    depth = _require_exact_float(raw["drilling_depth_mm"], f"{label}.drilling_depth_mm", max_abs=_MAX_LENGTH_MM)
    over = _require_exact_float(raw["drill_tip_overextend_mm"], f"{label}.drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
    if prad <= 0.0 or off < 0.0 or depth <= 0.0 or over < 0.0:
        raise FixationPinError(f"{label}: INVALID_PIN_DIMENSIONS") from None

    has_entry = _require_exact_bool(raw["has_bone_entry"], f"{label}.has_bone_entry")
    eng = _require_exact_float(raw["bone_engagement_mm"], f"{label}.bone_engagement_mm", max_abs=2.0 * _MAX_LENGTH_MM)
    protr = _require_exact_float(raw["lingual_protrusion_mm"], f"{label}.lingual_protrusion_mm", max_abs=3.0 * _MAX_LENGTH_MM)
    if eng < 0.0 or protr < 0.0:
        raise FixationPinError(f"{label}: NEGATIVE_BONE_METRIC") from None
    if eng > depth + over + 1e-9:
        raise FixationPinError(f"{label}: ENGAGEMENT_EXCEEDS_DRILL_DEPTH") from None
    if protr > off + depth + over + 1e-9:
        raise FixationPinError(f"{label}: PROTRUSION_EXCEEDS_TRAJECTORY") from None

    skive = raw["entry_skive_angle_deg"]
    entry_t = raw["bone_entry_t_mm"]
    if not has_entry:
        if eng != 0.0 or protr != 0.0 or skive is not None or entry_t is not None:
            raise FixationPinError(f"{label}: NONZERO_BONE_METRIC_WITHOUT_ENTRY") from None
    else:
        sv = _require_exact_float(skive, f"{label}.entry_skive_angle_deg", max_abs=90.0)
        if not (0.0 <= sv <= 90.0):
            raise FixationPinError(f"{label}.entry_skive_angle_deg: OUT_OF_RANGE") from None
        t = _require_exact_float(entry_t, f"{label}.bone_entry_t_mm")
        end = off + depth + over
        max_sum = (end - t) if eng > 0.0 else end
        if not 0.0 <= t < end or eng + protr > max_sum + 1e-9:
            raise FixationPinError(f"{label}.bone_entry_t_mm: OUT_OF_RANGE") from None

    imp_clr = raw["min_implant_clearance_mm"]
    imp_col = _require_exact_bool(raw["implant_collision"], f"{label}.implant_collision")
    if imp_clr is None:
        if imp_col is not False:
            raise FixationPinError(f"{label}: IMPLANT_COLLISION_WITHOUT_CLEARANCE") from None
    else:
        ic = _require_exact_float(imp_clr, f"{label}.min_implant_clearance_mm", max_abs=_MAX_COORD_MM)
        if ic < 0.0 or (imp_col and ic > _CONTACT_TOL_MM) or ((not imp_col) and ic == 0.0):
            raise FixationPinError(f"{label}: IMPLANT_CLEARANCE_COLLISION_INCONSISTENT") from None

    vit_clr = raw["min_vital_structure_clearance_mm"]
    vit_col = _require_exact_bool(raw["vital_collision"], f"{label}.vital_collision")
    if vit_clr is None:
        if vit_col is not False:
            raise FixationPinError(f"{label}: VITAL_COLLISION_WITHOUT_CLEARANCE") from None
    else:
        vc = _require_exact_float(vit_clr, f"{label}.min_vital_structure_clearance_mm", max_abs=_MAX_COORD_MM)
        if vc < 0.0 or (vit_col and vc > _CONTACT_TOL_MM) or ((not vit_col) and vc == 0.0):
            raise FixationPinError(f"{label}: VITAL_CLEARANCE_COLLISION_INCONSISTENT") from None

    try:
        reasons = _validate_closed_failure_reasons(
            raw["failure_reasons"],
            FIXATION_PIN_FAILURE_REASON_SET,
            field_name=f"{label}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise FixationPinError(str(exc)) from None
    passed = _require_exact_bool(raw["passed"], f"{label}.passed")
    if passed is not (len(reasons) == 0):
        raise FixationPinError(f"{label}: PASSED_INCONSISTENT_WITH_REASONS") from None
    return raw


def _validate_pair_measurement_raw(obj: object, label: str = "pairwise") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _PAIR_MEAS_FIELDS,
            label=label,
            expected_type=FixationPinPairMeasurement,
        )
    except PhiF06GuardError as exc:
        raise FixationPinError(str(exc)) from None

    pa = _guard_identifier(raw["pin_a"], f"{label}.pin_a")
    pb = _guard_identifier(raw["pin_b"], f"{label}.pin_b")
    if _norm_id_key(pa) == _norm_id_key(pb):
        raise FixationPinError(f"{label}: DUPLICATE_PAIR_PIN_ID") from None
    clr = _require_exact_float(raw["min_clearance_mm"], f"{label}.min_clearance_mm", max_abs=_MAX_COORD_MM)
    col = _require_exact_bool(raw["collision"], f"{label}.collision")
    span = _require_exact_float(raw["entry_span_mm"], f"{label}.entry_span_mm", max_abs=2.0 * _MAX_COORD_MM)
    if clr < 0.0 or span < 0.0:
        raise FixationPinError(f"{label}: NEGATIVE_PAIR_METRIC") from None
    if (col and clr > _CONTACT_TOL_MM) or ((not col) and clr == 0.0):
        raise FixationPinError(f"{label}: PAIR_COLLISION_INCONSISTENT") from None
    return raw


@dataclass(frozen=True)
class FixationPinSpec:
    """Explicit lateral fixation-pin (anchor-pin) geometry in ``CBCT_LPS`` (mm)."""

    pin_id: str
    entry_point_lps: Tuple[float, float, float]
    axis_entry_to_tip_lps: Tuple[float, float, float]
    pin_radius_mm: float
    sleeve_to_bone_offset_mm: float
    drilling_depth_mm: float
    drill_tip_overextend_mm: float = 0.0

    def __post_init__(self) -> None:
        if type(self) is not FixationPinSpec:
            raise FixationPinError("pin: SUBCLASS_FORBIDDEN") from None
        pid = _guard_identifier(self.pin_id, "pin_id")
        entry = _coerce_vec3(self.entry_point_lps, "entry_point_lps", max_abs=_MAX_COORD_MM)
        ax = _coerce_vec3(self.axis_entry_to_tip_lps, "axis_entry_to_tip_lps")
        _safe_unit_vec3(ax, "axis_entry_to_tip_lps")
        prad = _coerce_finite_float(self.pin_radius_mm, "pin_radius_mm", max_abs=_MAX_LENGTH_MM)
        off = _coerce_finite_float(self.sleeve_to_bone_offset_mm, "sleeve_to_bone_offset_mm", max_abs=_MAX_LENGTH_MM)
        depth = _coerce_finite_float(self.drilling_depth_mm, "drilling_depth_mm", max_abs=_MAX_LENGTH_MM)
        over = _coerce_finite_float(self.drill_tip_overextend_mm, "drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
        object.__setattr__(self, "pin_id", pid)
        object.__setattr__(self, "entry_point_lps", entry)
        object.__setattr__(self, "axis_entry_to_tip_lps", ax)
        object.__setattr__(self, "pin_radius_mm", prad)
        object.__setattr__(self, "sleeve_to_bone_offset_mm", off)
        object.__setattr__(self, "drilling_depth_mm", depth)
        object.__setattr__(self, "drill_tip_overextend_mm", over)
        _validate_pin_spec_raw(self)

    def validate(self) -> None:
        _validate_pin_spec_raw(self)


@dataclass(frozen=True)
class PlannedImplantObstacleSpec:
    """Planned dental implant tapered frustum obstacle in ``CBCT_LPS`` (mm)."""

    site_id: str
    coronal_center_lps: Tuple[float, float, float]
    apical_center_lps: Tuple[float, float, float]
    coronal_radius_mm: float
    apical_radius_mm: float

    def __post_init__(self) -> None:
        if type(self) is not PlannedImplantObstacleSpec:
            raise FixationPinError("planned_implant: SUBCLASS_FORBIDDEN") from None
        sid = _guard_identifier(self.site_id, "site_id")
        c0 = _coerce_vec3(self.coronal_center_lps, "coronal_center_lps", max_abs=_MAX_COORD_MM)
        c1 = _coerce_vec3(self.apical_center_lps, "apical_center_lps", max_abs=_MAX_COORD_MM)
        r0 = _coerce_finite_float(self.coronal_radius_mm, "coronal_radius_mm", max_abs=_MAX_LENGTH_MM)
        r1 = _coerce_finite_float(self.apical_radius_mm, "apical_radius_mm", max_abs=_MAX_LENGTH_MM)
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "coronal_center_lps", c0)
        object.__setattr__(self, "apical_center_lps", c1)
        object.__setattr__(self, "coronal_radius_mm", r0)
        object.__setattr__(self, "apical_radius_mm", r1)
        _validate_implant_obstacle_raw(self)

    def validate(self) -> None:
        _validate_implant_obstacle_raw(self)


@dataclass(frozen=True)
class VitalPolylineObstacleSpec:
    """Vital neurovascular / sinus / root polyline obstacle in ``CBCT_LPS`` (mm)."""

    structure_id: str
    structure_kind: str
    points_lps: Tuple[Tuple[float, float, float], ...]
    safety_radius_mm: float

    def __post_init__(self) -> None:
        if type(self) is not VitalPolylineObstacleSpec:
            raise FixationPinError("vital_structure: SUBCLASS_FORBIDDEN") from None
        sid = _guard_identifier(self.structure_id, "structure_id")
        if type(self.structure_kind) is not str or self.structure_kind not in VITAL_STRUCTURE_KINDS:
            raise FixationPinError("structure_kind: INVALID_STRUCTURE_KIND") from None
        raw_pts = self.points_lps
        pts_list: List[Tuple[float, float, float]] = []
        if type(raw_pts) is np.ndarray:
            if raw_pts.ndim != 2 or raw_pts.shape[1] != 3 or raw_pts.shape[0] < 2 or raw_pts.shape[0] > _MAX_POLYLINE_POINTS:
                raise FixationPinError("points_lps: INVALID_POLYLINE_SHAPE") from None
            if raw_pts.dtype == bool or raw_pts.dtype.kind == "b":
                raise FixationPinError("points_lps: BOOL_DTYPE_FORBIDDEN") from None
            for idx in range(raw_pts.shape[0]):
                pts_list.append(
                    (
                        _coerce_finite_float(raw_pts[idx, 0], f"points_lps[{idx}][0]", max_abs=_MAX_COORD_MM),
                        _coerce_finite_float(raw_pts[idx, 1], f"points_lps[{idx}][1]", max_abs=_MAX_COORD_MM),
                        _coerce_finite_float(raw_pts[idx, 2], f"points_lps[{idx}][2]", max_abs=_MAX_COORD_MM),
                    )
                )
        elif type(raw_pts) in (tuple, list):
            if len(raw_pts) < 2 or len(raw_pts) > _MAX_POLYLINE_POINTS:
                raise FixationPinError("points_lps: INVALID_POLYLINE_LENGTH") from None
            for idx, row in enumerate(raw_pts):
                pts_list.append(_coerce_vec3(row, f"points_lps[{idx}]", max_abs=_MAX_COORD_MM))
        else:
            raise FixationPinError("points_lps: INVALID_POLYLINE_CONTAINER") from None
        srad = _coerce_finite_float(self.safety_radius_mm, "safety_radius_mm", max_abs=_MAX_LENGTH_MM)
        object.__setattr__(self, "structure_id", sid)
        object.__setattr__(self, "points_lps", tuple(pts_list))
        object.__setattr__(self, "safety_radius_mm", srad)
        _validate_vital_obstacle_raw(self)

    def validate(self) -> None:
        _validate_vital_obstacle_raw(self)


@dataclass(frozen=True)
class FixationPinThresholds:
    """Explicit fixation-pin acceptance thresholds supplied by caller (zero defaults)."""

    min_pin_count: int
    min_bone_engagement_mm: float
    max_lingual_protrusion_mm: float
    max_entry_skive_angle_deg: float
    min_implant_clearance_mm: float
    min_vital_structure_clearance_mm: float
    min_inter_pin_clearance_mm: float
    min_pin_spread_span_mm: float

    def __post_init__(self) -> None:
        if type(self) is not FixationPinThresholds:
            raise FixationPinError("thresholds: SUBCLASS_FORBIDDEN") from None
        object.__setattr__(
            self,
            "min_pin_count",
            _coerce_strict_int(self.min_pin_count, "min_pin_count", min_val=1, max_val=_MAX_PINS),
        )
        for key in (
            "min_bone_engagement_mm",
            "max_lingual_protrusion_mm",
            "min_implant_clearance_mm",
            "min_vital_structure_clearance_mm",
            "min_inter_pin_clearance_mm",
            "min_pin_spread_span_mm",
        ):
            val = _coerce_finite_float(object.__getattribute__(self, key), key, max_abs=_MAX_COORD_MM)
            object.__setattr__(self, key, val)
        object.__setattr__(
            self,
            "max_entry_skive_angle_deg",
            _coerce_finite_float(self.max_entry_skive_angle_deg, "max_entry_skive_angle_deg", max_abs=90.0),
        )
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class FixationPinMeasurement:
    """Exact per-pin continuous 3D bone engagement, skive, and safety-corridor telemetry."""

    pin_id: str
    axis_unit_lps: Tuple[float, float, float]
    pin_radius_mm: float
    sleeve_to_bone_offset_mm: float
    drilling_depth_mm: float
    drill_tip_overextend_mm: float
    has_bone_entry: bool
    bone_engagement_mm: float
    lingual_protrusion_mm: float
    entry_skive_angle_deg: Optional[float]
    min_implant_clearance_mm: Optional[float]
    implant_collision: bool
    min_vital_structure_clearance_mm: Optional[float]
    vital_collision: bool
    failure_reasons: Tuple[str, ...]
    passed: bool
    bone_entry_t_mm: Optional[float] = None

    def __post_init__(self) -> None:
        if type(self) is not FixationPinMeasurement:
            raise FixationPinError("per_pin: SUBCLASS_FORBIDDEN") from None
        _validate_pin_measurement_raw(self)

    def validate(self) -> None:
        _validate_pin_measurement_raw(self)


@dataclass(frozen=True)
class FixationPinPairMeasurement:
    """Exact pairwise 3D inter-pin cylinder clearance and bone-entry spatial spread."""

    pin_a: str
    pin_b: str
    min_clearance_mm: float
    collision: bool
    entry_span_mm: float

    def __post_init__(self) -> None:
        if type(self) is not FixationPinPairMeasurement:
            raise FixationPinError("pairwise: SUBCLASS_FORBIDDEN") from None
        _validate_pair_measurement_raw(self)

    def validate(self) -> None:
        _validate_pair_measurement_raw(self)


@dataclass(frozen=True)
class FixationPinQC:
    """Self-verifying surgical guide lateral fixation-pin trajectory & safety QC report."""

    case_id: str
    thresholds: FixationPinThresholds
    pins: Tuple[FixationPinSpec, ...]
    planned_implants: Tuple[PlannedImplantObstacleSpec, ...]
    vital_structures: Tuple[VitalPolylineObstacleSpec, ...]
    per_pin: Tuple[FixationPinMeasurement, ...]
    pairwise: Tuple[FixationPinPairMeasurement, ...]
    n_pins: int
    n_pairs: int
    n_planned_implants: int
    n_vital_structures: int
    bone_mesh_valid: bool
    min_bone_engagement_mm: Optional[float]
    max_lingual_protrusion_mm: Optional[float]
    max_entry_skive_angle_deg: Optional[float]
    min_implant_clearance_mm: Optional[float]
    min_vital_structure_clearance_mm: Optional[float]
    min_inter_pin_clearance_mm: Optional[float]
    pin_spread_span_mm: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    bone_mesh_digest: str = ""
    _provenance_seal: str = ""

    def __post_init__(self) -> None:
        if type(self) is not FixationPinQC:
            raise FixationPinError("fixation_pin_qc: SUBCLASS_FORBIDDEN") from None
        FixationPinQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _validate_strict_dataclass_dict(
                self,
                _QC_FIELDS,
                label="fixation_pin_qc",
                expected_type=FixationPinQC,
            )
        except PhiF06GuardError as exc:
            raise FixationPinError(str(exc)) from None

        _guard_identifier(raw["case_id"], "case_id")
        th_d = _validate_thresholds_raw(raw["thresholds"], "thresholds")

        raw_pins = raw["pins"]
        if type(raw_pins) is not tuple or len(raw_pins) > _MAX_PINS:
            raise FixationPinError("pins: INVALID_TUPLE_OR_COUNT") from None
        pin_dicts: List[Dict[str, Any]] = []
        seen_pins: Set[str] = set()
        for idx, pin in enumerate(raw_pins):
            pd = _validate_pin_spec_raw(pin, f"pins[{idx}]")
            nk = _norm_id_key(pd["pin_id"])
            if nk in seen_pins:
                raise FixationPinError("pins: DUPLICATE_PIN_ID") from None
            seen_pins.add(nk)
            pin_dicts.append(pd)

        raw_imps = raw["planned_implants"]
        if type(raw_imps) is not tuple or len(raw_imps) > _MAX_OBSTACLES:
            raise FixationPinError("planned_implants: INVALID_TUPLE_OR_COUNT") from None
        imp_dicts: List[Dict[str, Any]] = []
        seen_imps: Set[str] = set()
        for idx, imp in enumerate(raw_imps):
            imd = _validate_implant_obstacle_raw(imp, f"planned_implants[{idx}]")
            nk = _norm_id_key(imd["site_id"])
            if nk in seen_imps:
                raise FixationPinError("planned_implants: DUPLICATE_SITE_ID") from None
            seen_imps.add(nk)
            imp_dicts.append(imd)

        raw_vits = raw["vital_structures"]
        if type(raw_vits) is not tuple or len(raw_vits) > _MAX_OBSTACLES:
            raise FixationPinError("vital_structures: INVALID_TUPLE_OR_COUNT") from None
        vit_dicts: List[Dict[str, Any]] = []
        seen_vits: Set[str] = set()
        for idx, vit in enumerate(raw_vits):
            vd = _validate_vital_obstacle_raw(vit, f"vital_structures[{idx}]")
            nk = _norm_id_key(vd["structure_id"])
            if nk in seen_vits:
                raise FixationPinError("vital_structures: DUPLICATE_STRUCTURE_ID") from None
            seen_vits.add(nk)
            vit_dicts.append(vd)

        n_pins = _require_exact_int(raw["n_pins"], "n_pins")
        n_pairs = _require_exact_int(raw["n_pairs"], "n_pairs")
        n_imps = _require_exact_int(raw["n_planned_implants"], "n_planned_implants")
        n_vits = _require_exact_int(raw["n_vital_structures"], "n_vital_structures")
        if n_pins != len(pin_dicts) or n_imps != len(imp_dicts) or n_vits != len(vit_dicts):
            raise FixationPinError("counts: MISMATCH") from None

        mesh_valid = _require_exact_bool(raw["bone_mesh_valid"], "bone_mesh_valid")
        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise FixationPinError("status: INVALID_STATUS") from None
        passed = _require_exact_bool(raw["passed"], "passed")
        try:
            reasons = _validate_closed_failure_reasons(
                raw["failure_reasons"],
                FIXATION_PIN_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise FixationPinError(str(exc)) from None

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise FixationPinError("frame: MUST_BE_CBCT_LPS") from None
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise FixationPinError("units: MUST_BE_MM") from None
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise FixationPinError("evidence_tier: MUST_BE_ESTIMATED") from None
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise FixationPinError("review_mode: MUST_BE_DRAFT_AI") from None
        if raw["requires_doctor_confirmation"] is not True:
            raise FixationPinError("requires_doctor_confirmation: MUST_BE_TRUE") from None

        raw_per = raw["per_pin"]
        raw_pairs = raw["pairwise"]
        if type(raw_per) is not tuple or type(raw_pairs) is not tuple:
            raise FixationPinError("measurements: MUST_BE_TUPLES") from None

        metric_keys = (
            "min_bone_engagement_mm",
            "max_lingual_protrusion_mm",
            "max_entry_skive_angle_deg",
            "min_implant_clearance_mm",
            "min_vital_structure_clearance_mm",
            "min_inter_pin_clearance_mm",
            "pin_spread_span_mm",
        )

        if not mesh_valid:
            if len(raw_per) != 0 or len(raw_pairs) != 0 or n_pairs != 0:
                raise FixationPinError("invalid_mesh: MEASUREMENTS_MUST_BE_EMPTY") from None
            for mkey in metric_keys:
                if raw[mkey] is not None:
                    raise FixationPinError(f"{mkey}: MUST_BE_NONE_WHEN_MESH_INVALID") from None
            exp_bad: List[str] = []
            if n_pins < th_d["min_pin_count"]:
                exp_bad.append("INSUFFICIENT_FIXATION_PINS")
            exp_bad.append("MESH_TOPOLOGY_INVALID")
            if reasons != tuple(exp_bad) or passed is not False or status != "FAIL":
                raise FixationPinError("invalid_mesh: MUST_FAIL_WITH_MESH_TOPOLOGY_INVALID") from None
            if not _verify_provenance(raw):
                raise FixationPinError("fixation_pin_qc: INVALID_PROVENANCE") from None
            return

        if n_pins == 0:
            if len(raw_per) != 0 or len(raw_pairs) != 0 or n_pairs != 0:
                raise FixationPinError("empty_pins: MEASUREMENTS_MUST_BE_EMPTY") from None
            for mkey in metric_keys:
                if raw[mkey] is not None:
                    raise FixationPinError(f"{mkey}: MUST_BE_NONE_WHEN_EMPTY") from None
            if reasons != ("INSUFFICIENT_FIXATION_PINS",) or passed is not False or status != "FAIL":
                raise FixationPinError("empty_pins: MUST_FAIL_WITH_INSUFFICIENT_FIXATION_PINS") from None
            if not _verify_provenance(raw):
                raise FixationPinError("fixation_pin_qc: INVALID_PROVENANCE") from None
            return

        exp_n_pairs = (n_pins * (n_pins - 1)) // 2
        if len(raw_per) != n_pins or n_pairs != exp_n_pairs or len(raw_pairs) != exp_n_pairs:
            raise FixationPinError("measurements: LENGTH_MISMATCH") from None

        top_reason_set: Set[str] = set()
        if n_pins < th_d["min_pin_count"]:
            top_reason_set.add("INSUFFICIENT_FIXATION_PINS")

        per_dicts: List[Dict[str, Any]] = []
        for idx, (pd, pm) in enumerate(zip(pin_dicts, raw_per)):
            md = _validate_pin_measurement_raw(pm, f"per_pin[{idx}]")
            if md["pin_id"] != pd["pin_id"]:
                raise FixationPinError(f"per_pin[{idx}]: PIN_ID_MISMATCH") from None
            u_exp = _safe_unit_vec3(pd["axis_entry_to_tip_lps"], f"pins[{idx}].axis")
            for c_i in range(3):
                if not _float_matches(md["axis_unit_lps"][c_i], u_exp[c_i], rel_tol=1e-9):
                    raise FixationPinError(f"per_pin[{idx}].axis_unit_lps: MISMATCH") from None
            if (
                not _float_matches(md["pin_radius_mm"], pd["pin_radius_mm"], rel_tol=1e-12)
                or not _float_matches(md["sleeve_to_bone_offset_mm"], pd["sleeve_to_bone_offset_mm"], rel_tol=1e-12)
                or not _float_matches(md["drilling_depth_mm"], pd["drilling_depth_mm"], rel_tol=1e-12)
                or not _float_matches(md["drill_tip_overextend_mm"], pd["drill_tip_overextend_mm"], rel_tol=1e-12)
            ):
                raise FixationPinError(f"per_pin[{idx}]: DIMENSIONS_MISMATCH") from None

            # Independently recompute exact pin-to-implant & pin-to-vital clearances from specs!
            if n_imps == 0:
                if md["min_implant_clearance_mm"] is not None or md["implant_collision"] is not False:
                    raise FixationPinError(f"per_pin[{idx}]: UNEXPECTED_IMPLANT_CLEARANCE") from None
            else:
                exp_ic, exp_icol = _pin_to_implants_clearance(pd, imp_dicts)
                if md["min_implant_clearance_mm"] is None or md["implant_collision"] is not exp_icol:
                    raise FixationPinError(f"per_pin[{idx}]: IMPLANT_COLLISION_MISMATCH_RECOMPUTED") from None
                if not _float_matches(md["min_implant_clearance_mm"], exp_ic, rel_tol=1e-9):
                    raise FixationPinError(f"per_pin[{idx}]: IMPLANT_CLEARANCE_MISMATCH_RECOMPUTED") from None

            if n_vits == 0:
                if md["min_vital_structure_clearance_mm"] is not None or md["vital_collision"] is not False:
                    raise FixationPinError(f"per_pin[{idx}]: UNEXPECTED_VITAL_CLEARANCE") from None
            else:
                exp_vc, exp_vcol = _pin_to_vitals_clearance(pd, vit_dicts)
                if md["min_vital_structure_clearance_mm"] is None or md["vital_collision"] is not exp_vcol:
                    raise FixationPinError(f"per_pin[{idx}]: VITAL_COLLISION_MISMATCH_RECOMPUTED") from None
                if not _float_matches(md["min_vital_structure_clearance_mm"], exp_vc, rel_tol=1e-9):
                    raise FixationPinError(f"per_pin[{idx}]: VITAL_CLEARANCE_MISMATCH_RECOMPUTED") from None

            exp_pin_reasons = _derive_pin_reasons(
                bone_eng=md["bone_engagement_mm"],
                lingual_protr=md["lingual_protrusion_mm"],
                skive_deg=md["entry_skive_angle_deg"],
                imp_clr=md["min_implant_clearance_mm"],
                imp_col=md["implant_collision"],
                vit_clr=md["min_vital_structure_clearance_mm"],
                vit_col=md["vital_collision"],
                th=th_d,
            )
            if md["failure_reasons"] != exp_pin_reasons or md["passed"] is not (len(exp_pin_reasons) == 0):
                raise FixationPinError(f"per_pin[{idx}]: VERDICT_CONTRADICTS_METRICS") from None
            top_reason_set.update(exp_pin_reasons)
            per_dicts.append(md)

        # Independently recompute every pairwise inter-pin clearance & spatial spread span!
        p_idx = 0
        min_pair_clr: Optional[float] = None
        max_spread = 0.0
        for i in range(n_pins):
            for j in range(i + 1, n_pins):
                pr = _validate_pair_measurement_raw(raw_pairs[p_idx], f"pairwise[{p_idx}]")
                if pr["pin_a"] != pin_dicts[i]["pin_id"] or pr["pin_b"] != pin_dicts[j]["pin_id"]:
                    raise FixationPinError(f"pairwise[{p_idx}]: PIN_PAIR_MISMATCH") from None
                exp_clr, exp_col, exp_span = _pin_pair_clearance_and_span(
                    pin_dicts[i], pin_dicts[j], per_dicts[i]["bone_entry_t_mm"], per_dicts[j]["bone_entry_t_mm"]
                )
                if pr["collision"] is not exp_col or not _float_matches(pr["min_clearance_mm"], exp_clr, rel_tol=1e-9):
                    raise FixationPinError(f"pairwise[{p_idx}]: CLEARANCE_MISMATCH_RECOMPUTED") from None
                if not _float_matches(pr["entry_span_mm"], exp_span, rel_tol=1e-9):
                    raise FixationPinError(f"pairwise[{p_idx}]: SPAN_MISMATCH_RECOMPUTED") from None
                if min_pair_clr is None or pr["min_clearance_mm"] < min_pair_clr:
                    min_pair_clr = pr["min_clearance_mm"]
                if pr["entry_span_mm"] > max_spread:
                    max_spread = pr["entry_span_mm"]
                if pr["collision"] or (
                    pr["min_clearance_mm"]
                    < th_d["min_inter_pin_clearance_mm"] - _boundary_tol(th_d["min_inter_pin_clearance_mm"])
                ):
                    top_reason_set.add("INTER_PIN_COLLISION_OR_CROWDING")
                p_idx += 1

        if max_spread < th_d["min_pin_spread_span_mm"] - _boundary_tol(th_d["min_pin_spread_span_mm"]):
            top_reason_set.add("PIN_SPREAD_SPAN_INSUFFICIENT")

        skives = [md["entry_skive_angle_deg"] for md in per_dicts if md["entry_skive_angle_deg"] is not None]
        agg_expected: Dict[str, Optional[float]] = {
            "min_bone_engagement_mm": min(md["bone_engagement_mm"] for md in per_dicts),
            "max_lingual_protrusion_mm": max(md["lingual_protrusion_mm"] for md in per_dicts),
            "max_entry_skive_angle_deg": max(skives) if skives else None,
            "min_implant_clearance_mm": min(md["min_implant_clearance_mm"] for md in per_dicts) if n_imps > 0 else None,
            "min_vital_structure_clearance_mm": (
                min(md["min_vital_structure_clearance_mm"] for md in per_dicts) if n_vits > 0 else None
            ),
            "min_inter_pin_clearance_mm": min_pair_clr,
            "pin_spread_span_mm": max_spread,
        }
        for mkey, exp_v in agg_expected.items():
            act_v = raw[mkey]
            if exp_v is None:
                if act_v is not None:
                    raise FixationPinError(f"{mkey}: MUST_BE_NONE") from None
            else:
                af = _require_exact_float(act_v, mkey, max_abs=2.0 * _MAX_COORD_MM)
                if not _float_matches(af, exp_v, rel_tol=1e-12):
                    raise FixationPinError(f"{mkey}: AGGREGATE_MISMATCH") from None

        exp_top_reasons = tuple(r for r in FIXATION_PIN_FAILURE_REASONS if r in top_reason_set)
        exp_passed = len(exp_top_reasons) == 0
        exp_status = "PASS" if exp_passed else "FAIL"
        if reasons != exp_top_reasons or passed is not exp_passed or status != exp_status:
            raise FixationPinError("verdict: STATUS_OR_REASONS_CONTRADICT_METRICS") from None
        if not _verify_provenance(raw):
            raise FixationPinError("fixation_pin_qc: INVALID_PROVENANCE") from None


_PIN_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinSpec))
_IMPLANT_OBS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PlannedImplantObstacleSpec))
_VITAL_OBS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(VitalPolylineObstacleSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinThresholds))
_PIN_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinMeasurement))
_PAIR_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinPairMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinQC))


_PROVENANCE_KEY = secrets.token_bytes(32)


def _provenance_payload(raw: Dict[str, Any]) -> bytes:
    # Only called on validated primitive values and strict dataclass snapshots.
    # Include pid so a fork cannot replay its parent's reports.
    data = {k: v for k, v in raw.items() if k != "_provenance_seal"}
    return json.dumps(
        [os.getpid(), data], default=vars, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def _verify_provenance(raw: Dict[str, Any]) -> bool:
    seal, digest = raw["_provenance_seal"], raw["bone_mesh_digest"]
    if any(type(v) is not str or len(v) != 64 or not v.isascii() for v in (seal, digest)):
        return False
    expected = hmac.new(_PROVENANCE_KEY, _provenance_payload(raw), "sha256").hexdigest()
    return hmac.compare_digest(expected, seal)


def _derive_pin_reasons(
    *,
    bone_eng: float,
    lingual_protr: float,
    skive_deg: Optional[float],
    imp_clr: Optional[float],
    imp_col: bool,
    vit_clr: Optional[float],
    vit_col: bool,
    th: Dict[str, Any],
) -> Tuple[str, ...]:
    found: Set[str] = set()
    if bone_eng <= 0.0 or bone_eng < th["min_bone_engagement_mm"] - _boundary_tol(th["min_bone_engagement_mm"]):
        found.add("INSUFFICIENT_BONE_ENGAGEMENT")
    if lingual_protr > th["max_lingual_protrusion_mm"] + _boundary_tol(th["max_lingual_protrusion_mm"]):
        found.add("LINGUAL_CORTEX_OVERPENETRATION")
    if skive_deg is None or (
        skive_deg > th["max_entry_skive_angle_deg"] + _boundary_tol(th["max_entry_skive_angle_deg"])
    ):
        found.add("ENTRY_SKIVE_ANGLE_EXCEEDED")
    if imp_clr is not None and (
        imp_col or imp_clr < th["min_implant_clearance_mm"] - _boundary_tol(th["min_implant_clearance_mm"])
    ):
        found.add("IMPLANT_CLEARANCE_VIOLATION")
    if vit_clr is not None and (
        vit_col
        or vit_clr < th["min_vital_structure_clearance_mm"] - _boundary_tol(th["min_vital_structure_clearance_mm"])
    ):
        found.add("VITAL_STRUCTURE_CLEARANCE_VIOLATION")
    return tuple(r for r in FIXATION_PIN_FAILURE_REASONS if r in found)


# =============================================================================
# Mesh Coercion, Scale-Aware SE(3)-Invariant Vertex Welding & Topology Validation
# =============================================================================


class _MeshTopologyInvalid(Exception):
    """Internal signal that a well-typed numeric mesh failed manifold/volume/self-int checks."""


def _coerce_mesh_arrays(vertices_lps: Any, faces: Any, label: str) -> Tuple[np.ndarray, np.ndarray]:
    if vertices_lps is None or isinstance(
        vertices_lps, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise FixationPinError(f"{label}_vertices_lps: INVALID_CONTAINER") from None
    if faces is None or isinstance(faces, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise FixationPinError(f"{label}_faces: INVALID_CONTAINER") from None

    if type(vertices_lps) is np.ndarray:
        raw_v = vertices_lps
        if raw_v.ndim != 2 or raw_v.shape[1] != 3 or raw_v.shape[0] < 3:
            raise FixationPinError(f"{label}_vertices_lps: INVALID_SHAPE") from None
        if raw_v.dtype == bool or raw_v.dtype.kind == "b":
            raise FixationPinError(f"{label}_vertices_lps: BOOL_DTYPE_FORBIDDEN") from None
        if raw_v.dtype == object:
            flat_v = [_coerce_finite_float(x, f"{label}_vertices_lps", max_abs=_MAX_COORD_MM) for x in raw_v.ravel()]
            V = np.asarray(flat_v, dtype=np.float64).reshape(raw_v.shape)
        elif raw_v.dtype.kind in "iuf":
            with np.errstate(over="ignore", invalid="ignore"):
                V = np.asarray(raw_v, dtype=np.float64)
        else:
            raise FixationPinError(f"{label}_vertices_lps: INVALID_DTYPE") from None
    elif type(vertices_lps) in (list, tuple):
        if len(vertices_lps) < 3:
            raise FixationPinError(f"{label}_vertices_lps: INVALID_SHAPE") from None
        v_rows = [
            _coerce_vec3(row, f"{label}_vertices_lps[{i}]", max_abs=_MAX_COORD_MM)
            for i, row in enumerate(vertices_lps)
        ]
        V = np.asarray(v_rows, dtype=np.float64)
    else:
        raise FixationPinError(f"{label}_vertices_lps: INVALID_CONTAINER") from None

    if not np.all(np.isfinite(V)) or float(np.max(np.abs(V))) > _MAX_COORD_MM:
        raise FixationPinError(f"{label}_vertices_lps: NON_FINITE_OR_OUT_OF_RANGE") from None

    n_v = int(V.shape[0])

    if type(faces) is np.ndarray:
        raw_f = faces
        if raw_f.ndim != 2 or raw_f.shape[1] != 3 or raw_f.shape[0] < 1:
            raise FixationPinError(f"{label}_faces: INVALID_SHAPE") from None
        if raw_f.dtype == bool or raw_f.dtype.kind == "b":
            raise FixationPinError(f"{label}_faces: BOOL_DTYPE_FORBIDDEN") from None
        if raw_f.dtype == object:
            flat_f: List[int] = []
            for x in raw_f.ravel():
                if type(x) is bool or type(x) is np.bool_ or type(x) not in _ALLOWED_INT_SCALAR_TYPES:
                    raise FixationPinError(f"{label}_faces: INVALID_INDEX_TYPE") from None
                iv = int(x)
                if iv < 0 or iv >= n_v:
                    raise FixationPinError(f"{label}_faces: INDEX_OUT_OF_RANGE") from None
                flat_f.append(iv)
            try:
                F = np.asarray(flat_f, dtype=np.int64).reshape(raw_f.shape)
            except (OverflowError, TypeError, ValueError):
                raise FixationPinError(f"{label}_faces: INDEX_OVERFLOW") from None
        elif raw_f.dtype.kind in "iu":
            if int(np.min(raw_f)) < 0 or int(np.max(raw_f)) >= n_v:
                raise FixationPinError(f"{label}_faces: INDEX_OUT_OF_RANGE") from None
            try:
                F = np.asarray(raw_f, dtype=np.int64)
            except (OverflowError, TypeError, ValueError):
                raise FixationPinError(f"{label}_faces: INDEX_OVERFLOW") from None
        else:
            raise FixationPinError(f"{label}_faces: INVALID_DTYPE") from None
    elif type(faces) in (list, tuple):
        if len(faces) < 1:
            raise FixationPinError(f"{label}_faces: INVALID_SHAPE") from None
        f_rows: List[Tuple[int, int, int]] = []
        for fi, row in enumerate(faces):
            if type(row) not in (list, tuple) or len(row) != 3:
                raise FixationPinError(f"{label}_faces[{fi}]: INVALID_FACE_CONTAINER") from None
            idxs: List[int] = []
            for item in row:
                if type(item) is bool or type(item) is np.bool_ or type(item) not in _ALLOWED_INT_SCALAR_TYPES:
                    raise FixationPinError(f"{label}_faces[{fi}]: INVALID_INDEX_TYPE") from None
                iv = int(item)
                if iv < 0 or iv >= n_v:
                    raise FixationPinError(f"{label}_faces[{fi}]: INDEX_OUT_OF_RANGE") from None
                idxs.append(iv)
            f_rows.append((idxs[0], idxs[1], idxs[2]))
        try:
            F = np.asarray(f_rows, dtype=np.int64)
        except (OverflowError, TypeError, ValueError):
            raise FixationPinError(f"{label}_faces: INDEX_OVERFLOW") from None
    else:
        raise FixationPinError(f"{label}_faces: INVALID_CONTAINER") from None

    if int(np.min(F)) < 0 or int(np.max(F)) >= n_v:
        raise FixationPinError(f"{label}_faces: INDEX_OUT_OF_RANGE") from None
    return V, F


def _weld_coincident_vertices(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Scale-aware SE(3)-invariant Euclidean vertex welding (tol = 1e-9 * max(1, scale))."""
    used = np.unique(F)
    V_sub = V[used]
    F_sub = np.searchsorted(used, F)
    n = int(len(V_sub))
    if n <= 1:
        return V_sub.copy(), F_sub.copy()

    origin = _two_pass_mean(V_sub)
    Vc = V_sub - origin
    scale = float(np.max(np.linalg.norm(Vc, axis=1)))
    tol_mm = 1e-9 * max(1.0, scale)

    tree = cKDTree(Vc)
    pairs = tree.query_pairs(r=tol_mm, output_type="ndarray")
    if len(pairs) == 0:
        return V_sub.copy(), F_sub.copy()

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    uniq_roots, inv = np.unique(roots, return_inverse=True)
    n_new = int(len(uniq_roots))
    counts = np.bincount(inv, minlength=n_new).astype(np.float64)
    sums = np.zeros((n_new, 3), dtype=np.float64)
    np.add.at(sums, inv, Vc)
    V_welded = origin + (sums / counts[:, None])
    F_welded = inv[F_sub].astype(np.int64)
    return V_welded, F_welded


def _validate_closed_bone_mesh(V_raw: np.ndarray, F_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weld and verify closed manifold, directed orientation, positive volume, and 0 self-intersections."""
    if np.any((F_raw[:, 0] == F_raw[:, 1]) | (F_raw[:, 1] == F_raw[:, 2]) | (F_raw[:, 2] == F_raw[:, 0])):
        raise _MeshTopologyInvalid("REPEATED_VERTEX_INDEX") from None

    V, F = _weld_coincident_vertices(V_raw, F_raw)
    n_v = int(V.shape[0])
    n_f = int(F.shape[0])
    if n_f < 4:
        raise _MeshTopologyInvalid("TOO_FEW_FACES") from None
    if np.any((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])):
        raise _MeshTopologyInvalid("DEGENERATE_FACE_AFTER_WELD") from None

    v_origin = _two_pass_mean(V)
    with np.errstate(over="ignore", invalid="ignore"):
        Vc = V - v_origin
        e1 = Vc[F[:, 1]] - Vc[F[:, 0]]
        e2 = Vc[F[:, 2]] - Vc[F[:, 0]]
        cr = np.cross(e1, e2)
        twice_area = np.linalg.norm(cr, axis=1)
    if not np.all(np.isfinite(twice_area)) or np.any(twice_area <= 2.0 * _DEGEN_AREA_TOL):
        raise _MeshTopologyInvalid("DEGENERATE_TRIANGLE") from None

    scale = max(1.0, float(np.max(np.linalg.norm(Vc, axis=1))))
    longest = np.maximum.reduce([np.linalg.norm(e, axis=1) for e in (e1, e2, e1 - e2)])
    if np.any(twice_area / longest <= 1e-6 * scale):
        raise _MeshTopologyInvalid("SLIVER_TRIANGLE") from None

    dir_edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    undir_edges = np.sort(dir_edges, axis=1)
    face_ids_all = np.tile(np.arange(n_f, dtype=np.int64), 3)

    if n_v <= 3_000_000_000:
        dir_keys = dir_edges[:, 0] * n_v + dir_edges[:, 1]
        s_dir = np.sort(dir_keys)
        if len(s_dir) > 1 and np.any(s_dir[1:] == s_dir[:-1]):
            raise _MeshTopologyInvalid("INCONSISTENT_ORIENTATION") from None
        undir_keys = undir_edges[:, 0] * n_v + undir_edges[:, 1]
        order = np.argsort(undir_keys, kind="mergesort")
        s_keys = undir_keys[order]
        diff_mask = np.empty(len(s_keys), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = s_keys[1:] != s_keys[:-1]
    else:
        d_order = np.lexsort((dir_edges[:, 1], dir_edges[:, 0]))
        s_dir = dir_edges[d_order]
        if len(s_dir) > 1 and np.any((s_dir[1:, 0] == s_dir[:-1, 0]) & (s_dir[1:, 1] == s_dir[:-1, 1])):
            raise _MeshTopologyInvalid("INCONSISTENT_ORIENTATION") from None
        order = np.lexsort((undir_edges[:, 1], undir_edges[:, 0]))
        s_u = undir_edges[order]
        diff_mask = np.empty(len(s_u), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = (s_u[1:, 0] != s_u[:-1, 0]) | (s_u[1:, 1] != s_u[:-1, 1])

    run_starts = np.flatnonzero(diff_mask)
    run_counts = np.diff(np.append(run_starts, len(order)))
    if np.any(run_counts > 2):
        raise _MeshTopologyInvalid("NON_MANIFOLD_EDGE") from None
    if np.any(run_counts == 1):
        raise _MeshTopologyInvalid("OPEN_MESH_BOUNDARY") from None

    sorted_fids = face_ids_all[order]
    cnt2_starts = run_starts[run_counts == 2]
    fa = sorted_fids[cnt2_starts]
    fb = sorted_fids[cnt2_starts + 1]
    rows = np.concatenate([fa, fb])
    cols = np.concatenate([fb, fa])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
    n_comp, comp_labels = connected_components(adj, directed=False)
    for cid in range(int(n_comp)):
        c_mask = comp_labels == cid
        cf = F[c_mask]
        if len(cf) < 4:
            raise _MeshTopologyInvalid("DEGENERATE_CLOSED_COMPONENT") from None
        c_vidx = np.unique(cf)
        c_origin = _two_pass_mean(Vc[c_vidx])
        with np.errstate(over="ignore", invalid="ignore"):
            a_c = Vc[cf[:, 0]] - c_origin
            b_c = Vc[cf[:, 1]] - c_origin
            c_c = Vc[cf[:, 2]] - c_origin
            vol_terms = np.einsum("ij,ij->i", a_c, np.cross(b_c, c_c))
        signed_vol = _safe_fsum(vol_terms, "bone_signed_volume") / 6.0
        if not math.isfinite(signed_vol) or signed_vol <= 0.0:
            raise _MeshTopologyInvalid("INVERTED_OR_ZERO_VOLUME") from None

    try:
        n_hits, _ = self_intersections(Vc, F, backend="numpy", check_patch=True)
    except ValueError:
        raise _MeshTopologyInvalid("SELF_INT_CHECK_FAILED") from None
    if int(n_hits) > 0:
        raise _MeshTopologyInvalid("SELF_INTERSECTING_MESH") from None

    return V, F


# =============================================================================
# Exact Continuous 3D Ray-Bone Intervals, Skive Angle & Obstacle Clearances
# =============================================================================


def _solid_angle_winding_number(point: np.ndarray, tri: np.ndarray) -> float:
    a = tri[:, 0] - point
    b = tri[:, 1] - point
    c = tri[:, 2] - point
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    nc = np.linalg.norm(c, axis=1)
    if bool(np.any((na == 0.0) | (nb == 0.0) | (nc == 0.0))):
        return 0.5
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (
        na * nb * nc
        + np.einsum("ij,ij->i", a, b) * nc
        + np.einsum("ij,ij->i", b, c) * na
        + np.einsum("ij,ij->i", c, a) * nb
    )
    return float(np.sum(2.0 * np.arctan2(num, den))) / (4.0 * math.pi)


def _merge_intervals(intervals: List[Tuple[float, float]], eps: float = 1e-9) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    cleaned = [(a, b) for a, b in intervals if b > a + eps]
    if not cleaned:
        return []
    cleaned.sort()
    merged: List[Tuple[float, float]] = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb + eps:
            if b > pb:
                merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    return merged


def _build_manifold_face_neighbors(faces: np.ndarray) -> np.ndarray:
    """Build exact (n_f, 3) edge-adjacent face table for a validated closed 2-manifold mesh."""
    n_f = int(faces.shape[0])
    n_v = int(np.max(faces)) + 1
    dir_edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    undir_edges = np.sort(dir_edges, axis=1)
    if n_v <= 3_000_000_000:
        order = np.argsort(undir_edges[:, 0] * n_v + undir_edges[:, 1], kind="mergesort")
    else:
        order = np.lexsort((undir_edges[:, 1], undir_edges[:, 0]))
    h0 = order[0::2]
    h1 = order[1::2]
    neighbors = np.empty((n_f, 3), dtype=np.int64)
    neighbors[h0 % n_f, h0 // n_f] = h1 % n_f
    neighbors[h1 % n_f, h1 // n_f] = h0 % n_f
    return neighbors


def _triangle_cylinder_axial_bounds(
    pts_local: np.ndarray,
    normal: np.ndarray,
    u: np.ndarray,
    radius: float,
) -> Optional[Tuple[float, float]]:
    """Exact closed-form [t_min, t_max] of (p dot u) over triangle T intersected with closed cylinder ||q|| <= R."""
    taus = pts_local @ u
    qs = pts_local - taus[:, None] * u
    r2 = radius * radius
    vals: List[float] = []

    for i in range(3):
        if float(np.dot(qs[i], qs[i])) <= r2:
            vals.append(float(taus[i]))

    for i, j in ((0, 1), (1, 2), (2, 0)):
        qi, qj = qs[i], qs[j]
        dq = qj - qi
        a = float(np.dot(dq, dq))
        b = float(np.dot(qi, dq))
        c = float(np.dot(qi, qi)) - r2
        s_cp = 0.0 if a <= 0.0 else min(1.0, max(0.0, -b / a))
        q_cp = qi + s_cp * dq
        if float(np.dot(q_cp, q_cp)) <= r2:
            vals.append(float(taus[i] + s_cp * (taus[j] - taus[i])))
        if a > 0.0:
            disc = b * b - a * c
            if disc >= 0.0:
                rt = math.sqrt(disc)
                for s in ((-b - rt) / a, (-b + rt) / a):
                    if 0.0 <= s <= 1.0:
                        vals.append(float(taus[i] + s * (taus[j] - taus[i])))

    def _add_if_inside(q: np.ndarray) -> None:
        d0, d1, d2 = qs[0] - q, qs[1] - q, qs[2] - q
        w0 = float(np.dot(np.cross(d1, d2), u))
        w1 = float(np.dot(np.cross(d2, d0), u))
        w2 = float(np.dot(np.cross(d0, d1), u))
        w_sum = w0 + w1 + w2
        if abs(w_sum) > 0.0:
            l0, l1, l2 = w0 / w_sum, w1 / w_sum, w2 / w_sum
            if l0 >= -1e-12 and l1 >= -1e-12 and l2 >= -1e-12:
                vals.append(float(l0 * taus[0] + l1 * taus[1] + l2 * taus[2]))

    _add_if_inside(np.zeros(3, dtype=np.float64))
    cu = float(np.dot(normal, u))
    n_perp = normal - cu * u
    su = float(np.linalg.norm(n_perp))
    if su > 1e-15:
        ghat = n_perp / su
        _add_if_inside(radius * ghat)
        _add_if_inside(-radius * ghat)

    if not vals:
        return None
    return min(vals), max(vals)


_APERTURE_COS_DIHEDRAL_MIN = math.cos(math.radians(35.0))
_APERTURE_COS_TOTAL_MIN = math.cos(math.radians(40.0))


def _collect_aperture_collar(
    local: np.ndarray,
    normals: np.ndarray,
    face_neighbors: np.ndarray,
    u: np.ndarray,
    radius: float,
    roundoff: float,
    cap_t: float,
    seed_faces: np.ndarray,
    sign: int,
) -> Tuple[bool, float, Set[int]]:
    """Expand smooth/curved entry (sign=-1) or exit (sign=+1) aperture across shared edges inside shaft."""
    seed_list = [int(fid) for fid in seed_faces]
    valid_seeds: List[int] = []
    cap_valid = bool(seed_list)
    for fid in seed_list:
        if sign * float(np.dot(normals[fid], u)) > 0.0:
            valid_seeds.append(fid)
        else:
            cap_valid = False
    if not valid_seeds:
        return False, cap_t, set()

    seed_normals = [normals[fid] for fid in valid_seeds]
    min_seed_cos = min(sign * float(np.dot(sn, u)) for sn in seed_normals)
    cos_axis_min = min(0.25, 0.5 * min_seed_cos)

    visited: Set[int] = set(valid_seeds)
    queue: List[int] = list(valid_seeds)
    while queue:
        cur = queue.pop()
        n_cur = normals[cur]
        pts_cur = local[cur]
        q_cur = pts_cur - (pts_cur @ u)[:, None] * u
        for idx_e in range(3):
            nb = int(face_neighbors[cur, idx_e])
            if nb in visited:
                continue
            closest, _, _ = _cp_segment_origin(q_cur[idx_e], q_cur[(idx_e + 1) % 3])
            if float(np.linalg.norm(closest)) + roundoff >= radius:
                continue
            n_nb = normals[nb]
            if sign * float(np.dot(n_nb, u)) < cos_axis_min:
                continue
            if float(np.dot(n_cur, n_nb)) < _APERTURE_COS_DIHEDRAL_MIN:
                continue
            if max(float(np.dot(n_nb, sn)) for sn in seed_normals) < _APERTURE_COS_TOTAL_MIN:
                continue
            visited.add(nb)
            queue.append(nb)

    collar_t = cap_t
    for fid in visited:
        bounds = _triangle_cylinder_axial_bounds(local[fid], normals[fid], u, radius)
        if bounds is not None:
            if sign < 0:
                collar_t = max(collar_t, bounds[1])
            else:
                collar_t = min(collar_t, bounds[0])
    return cap_valid, collar_t, visited


def _shaft_contained(
    local: np.ndarray,
    u: np.ndarray,
    radius: float,
    clip_lo: float,
    clip_hi: float,
    core_lo: float,
    core_hi: float,
    eps: float,
    roundoff: float,
    aperture_faces: Set[int],
) -> bool:
    """Check the full circular shaft against lateral facets over the interior collar [clip_lo, clip_hi].

    Clip each non-aperture candidate triangle strictly to [clip_lo, clip_hi], then
    project onto the normal plane. The nearest point of the convex projection lies
    on an edge unless it contains the axis (a transverse hit already found by the
    BVH). Oblique and curved entry/exit apertures determine (core_lo, core_hi);
    a complete cross-section must fit between them.
    """
    radius = max(radius, eps)
    if core_hi - core_lo <= eps or clip_hi - clip_lo <= eps:
        return False
    axial = local @ u
    candidates = (axial.max(axis=1) >= clip_lo) & (axial.min(axis=1) <= clip_hi)
    # Cheap conservative broad phase before clipping individual facets.
    for k in range(3):
        lower, upper = sorted((clip_lo * u[k], clip_hi * u[k]))
        candidates &= local[:, :, k].max(axis=1) >= lower - radius - roundoff
        candidates &= local[:, :, k].min(axis=1) <= upper + radius + roundoff
    for fid in aperture_faces:
        candidates[fid] = False

    for fid in np.flatnonzero(candidates):
        poly = list(local[fid])
        for bound, sign in ((clip_lo, 1), (clip_hi, -1)):
            clipped = []
            for a, b in zip(poly, poly[1:] + poly[:1]):
                da = sign * (float(a @ u) - bound)
                db = sign * (float(b @ u) - bound)
                if da >= 0.0:
                    clipped.append(a)
                if (da < 0.0) != (db < 0.0):
                    clipped.append(a + (da / (da - db)) * (b - a))
            poly = clipped
        radial = [p - float(p @ u) * u for p in poly]
        for a, b in zip(radial, radial[1:] + radial[:1]):
            closest, _, _ = _cp_segment_origin(a, b)
            # Equality is admissible. Bound arithmetic noise from subtracting
            # large translated coordinates without masking a real breach.
            if float(np.linalg.norm(closest)) + roundoff < radius:
                return False
    return True


def _compute_pin_bone_metrics(
    pin_d: Dict[str, Any],
    bone_origin: np.ndarray,
    bone_bvh: TriangleBVH,
    bone_tri_local: np.ndarray,
    bone_face_normals: np.ndarray,
    bone_face_neighbors: np.ndarray,
) -> Tuple[bool, float, float, Optional[float], Optional[float]]:
    """Exact ray-mesh full-cross-section bone engagement, peripheral lingual protrusion, and skive angle."""
    p0 = np.asarray(pin_d["entry_point_lps"], dtype=np.float64)
    u = np.asarray(_safe_unit_vec3(pin_d["axis_entry_to_tip_lps"], "axis"), dtype=np.float64)
    radius = float(pin_d["pin_radius_mm"])
    t_start = float(pin_d["sleeve_to_bone_offset_mm"])
    t_end = t_start + float(pin_d["drilling_depth_mm"]) + float(pin_d["drill_tip_overextend_mm"])

    ray_o = p0 - bone_origin
    miss = (False, 0.0, 0.0, None, None)
    if abs(_solid_angle_winding_number(ray_o, bone_tri_local)) > 0.5:
        return miss
    fids, ts = bone_bvh.intersections(ray_o, u, mode="ray")
    hits: List[float] = []
    for t in ts:
        if not hits or t - hits[-1] > 1e-9:
            hits.append(float(t))
    intervals = []
    for a, b in zip(hits, hits[1:]):
        midpoint = ray_o + (0.5 * (a + b)) * u
        if abs(_solid_angle_winding_number(midpoint, bone_tri_local)) >= 0.5 + 1e-6:
            intervals.append((a, b))
    intervals = _merge_intervals(intervals)
    if not intervals or intervals[0][0] >= t_end:
        return miss

    # Never reset protrusion at a second cortical wall, even when the
    # nominal offset itself skips over the first exit.
    entry, exit_t = intervals[0]
    entry_faces = fids[np.abs(ts - entry) <= 1e-9]
    exit_faces = fids[np.abs(ts - exit_t) <= 1e-9]
    angles = []
    for n in bone_face_normals[entry_faces]:
        cosine = -float(u @ n)
        if cosine > 0.0:
            angles.append(math.degrees(math.atan2(float(np.linalg.norm(np.cross(u, n))), cosine)))
    if not angles or not math.isfinite(max(angles)):
        return miss

    scale = max(1.0, float(np.max(np.linalg.norm(bone_tri_local, axis=2))))
    eps = 1e-7 * scale
    roundoff = 32.0 * math.ulp(
        max(1.0, float(np.linalg.norm(p0)), float(np.linalg.norm(bone_origin)), t_end, exit_t)
    )
    local = bone_tri_local - ray_o
    entry_ok, core_lo_entry, entry_cap = _collect_aperture_collar(
        local, bone_face_normals, bone_face_neighbors, u, radius, roundoff, entry, entry_faces, -1
    )
    # Always evaluate core_hi_exit from exit_faces even when t_end < exit_t.
    exit_ok, core_hi_exit, exit_cap = _collect_aperture_collar(
        local, bone_face_normals, bone_face_neighbors, u, radius, roundoff, exit_t, exit_faces, 1
    )
    clip_lo = max(t_start, core_lo_entry)
    clip_hi = min(t_end, core_hi_exit)
    engagement = max(0.0, clip_hi - clip_lo)
    protrusion = max(0.0, t_end - max(0.0, core_hi_exit))

    if engagement > 0.0 and (
        not entry_ok
        or not exit_ok
        or not _shaft_contained(
            local, u, radius, clip_lo, clip_hi, core_lo_entry, core_hi_exit, eps, roundoff, entry_cap | exit_cap
        )
    ):
        engagement = 0.0
    return True, _clean_zero(engagement), _clean_zero(protrusion), _clean_zero(max(angles)), _clean_zero(entry)


def _cross3(
    ax: float, ay: float, az: float, bx: float, by: float, bz: float
) -> Tuple[float, float, float]:
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


def _frustum_sd_single(pt: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> float:
    p0, p1, p2 = float(pt[0]), float(pt[1]), float(pt[2])
    u0, u1, u2 = float(u[0]), float(u[1]), float(u[2])
    t = p0 * u0 + p1 * u1 + p2 * u2
    cx, cy, cz = _cross3(p0, p1, p2, u0, u1, u2)
    rho = math.hypot(cx, cy, cz)
    d0 = math.hypot(max(0.0, rho - r0), t)
    d2 = math.hypot(max(0.0, rho - r1), t - length_mm)
    dr = r1 - r0
    seg_l2 = dr * dr + length_mm * length_mm
    s = ((rho - r0) * dr + t * length_mm) / seg_l2
    if s < 0.0:
        s = 0.0
    elif s > 1.0:
        s = 1.0
    d1 = math.hypot(rho - (r0 + s * dr), t - s * length_mm)
    dist = min(d0, d1, d2)
    if 0.0 < t < length_mm and rho < r0 + dr * (t / length_mm):
        return -dist
    return dist


def _project_point_onto_frustum(pt: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> np.ndarray:
    px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    t = px * ux + py * uy + pz * uz
    cx, cy, cz = _cross3(px, py, pz, ux, uy, uz)
    rho = math.hypot(cx, cy, cz)
    dr = r1 - r0
    if 0.0 <= t <= length_mm and rho <= r0 + dr * (t / length_mm):
        return pt.copy()
    if rho > 0.0:
        rx, ry, rz = _cross3(ux, uy, uz, cx, cy, cz)
        ndp = math.hypot(rx, ry, rz)
        if ndp > 0.0:
            qx, qy, qz = rx / ndp, ry / ndp, rz / ndp
        else:
            qx, qy, qz = 0.0, 0.0, 0.0
    else:
        qx, qy, qz = 0.0, 0.0, 0.0
    r_c0 = min(rho, r0)
    best_d = math.hypot(rho - r_c0, t)
    best_t, best_r = 0.0, r_c0
    r_c2 = min(rho, r1)
    d2 = math.hypot(rho - r_c2, t - length_mm)
    if d2 < best_d:
        best_d, best_t, best_r = d2, length_mm, r_c2
    seg_l2 = dr * dr + length_mm * length_mm
    s = min(max(((rho - r0) * dr + t * length_mm) / seg_l2, 0.0), 1.0)
    r_c1 = r0 + s * dr
    t_c1 = s * length_mm
    if math.hypot(rho - r_c1, t - t_c1) < best_d:
        best_t, best_r = t_c1, r_c1
    return np.array(
        [best_t * ux + best_r * qx, best_t * uy + best_r * qy, best_t * uz + best_r * qz],
        dtype=np.float64,
    )


def _cross3_exact_dir_and_norm(
    ax: float, ay: float, az: float, bx: float, by: float, bz: float
) -> Tuple[float, float, float, float]:
    """Exact cross-product unit direction and norm, avoiding cancellation near parallel."""
    fax, fay, faz = Fraction(ax), Fraction(ay), Fraction(az)
    fbx, fby, fbz = Fraction(bx), Fraction(by), Fraction(bz)
    cx = fay * fbz - faz * fby
    cy = faz * fbx - fax * fbz
    cz = fax * fby - fay * fbx
    sc = max(abs(cx), abs(cy), abs(cz))
    if sc == 0:
        return 0.0, 0.0, 0.0, 0.0
    scx, scy, scz = float(cx / sc), float(cy / sc), float(cz / sc)
    sn = math.hypot(scx, scy, scz)
    if sn == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    return scx / sn, scy / sn, scz / sn, float(sc) * sn


def _frustum_support_local(d: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> np.ndarray:
    dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    dn = math.hypot(dx, dy, dz)
    du = dx * ux + dy * uy + dz * uz
    if dn == 0.0:
        return u * length_mm if du > 0.0 else np.zeros(3, dtype=np.float64)
    # Cross product avoids catastrophic cancellation in d - (d.u)*u near +-u;
    # fall back to exact rational cross when nearly parallel to avoid radial drift.
    cx, cy, cz = _cross3(dx, dy, dz, ux, uy, uz)
    npp = math.hypot(cx, cy, cz)
    if npp <= 1e-2 * dn:
        ex, ey, ez, npp = _cross3_exact_dir_and_norm(dx, dy, dz, ux, uy, uz)
        if npp == 0.0:
            return u * length_mm if du > 0.0 else np.zeros(3, dtype=np.float64)
        rx, ry, rz = _cross3(ux, uy, uz, ex, ey, ez)
    else:
        rx, ry, rz = _cross3(ux, uy, uz, cx, cy, cz)
    ndp = math.hypot(rx, ry, rz)
    if ndp == 0.0:
        return u * length_mm if du > 0.0 else np.zeros(3, dtype=np.float64)
    qx, qy, qz = rx / ndp, ry / ndp, rz / ndp
    if r0 * npp >= length_mm * du + r1 * npp:
        return np.array([r0 * qx, r0 * qy, r0 * qz], dtype=np.float64)
    return np.array(
        [length_mm * ux + r1 * qx, length_mm * uy + r1 * qy, length_mm * uz + r1 * qz],
        dtype=np.float64,
    )


def _unit_dir_safe(vec: np.ndarray) -> Optional[np.ndarray]:
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    scale = max(abs(vx), abs(vy), abs(vz))
    if not math.isfinite(scale) or scale == 0.0:
        return None
    sx, sy, sz = vx / scale, vy / scale, vz / scale
    sn = math.hypot(sx, sy, sz)
    if not math.isfinite(sn) or sn == 0.0:
        return None
    return np.array([sx / sn, sy / sn, sz / sn], dtype=np.float64)


def _frustum_dual_lb(
    direction: np.ndarray,
    rel: np.ndarray,
    u1: np.ndarray,
    L1: float,
    r10: float,
    r11: float,
    u2: np.ndarray,
    L2: float,
    r20: float,
    r21: float,
) -> float:
    """Closed-form dual lower bound min_{a in F1}(n.a) - max_{b in F2}(n.b) <= d(F1, F2)."""
    vx, vy, vz = float(direction[0]), float(direction[1]), float(direction[2])
    scale = max(abs(vx), abs(vy), abs(vz))
    if not math.isfinite(scale) or scale == 0.0:
        return -float("inf")
    sx, sy, sz = vx / scale, vy / scale, vz / scale
    sn = math.hypot(sx, sy, sz)
    if not math.isfinite(sn) or sn == 0.0:
        return -float("inf")
    nx, ny, nz = sx / sn, sy / sn, sz / sn
    u1x, u1y, u1z = float(u1[0]), float(u1[1]), float(u1[2])
    u2x, u2y, u2z = float(u2[0]), float(u2[1]), float(u2[2])
    du1 = -(nx * u1x + ny * u1y + nz * u1z)
    np1 = math.hypot(*_cross3(nx, ny, nz, u1x, u1y, u1z))
    if np1 <= 1e-2:
        _, _, _, np1 = _cross3_exact_dir_and_norm(nx, ny, nz, u1x, u1y, u1z)
    h1 = max(r10 * np1, L1 * du1 + r11 * np1)
    du2 = nx * u2x + ny * u2y + nz * u2z
    np2 = math.hypot(*_cross3(nx, ny, nz, u2x, u2y, u2z))
    if np2 <= 1e-2:
        _, _, _, np2 = _cross3_exact_dir_and_norm(nx, ny, nz, u2x, u2y, u2z)
    n_rel = nx * float(rel[0]) + ny * float(rel[1]) + nz * float(rel[2])
    h2 = n_rel + max(r20 * np2, L2 * du2 + r21 * np2)
    return -(h1 + h2)


def _frustum_generator_dir(pt: np.ndarray, u: np.ndarray, L: float, r0: float, r1: float) -> Optional[np.ndarray]:
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    cx, cy, cz = _cross3(float(pt[0]), float(pt[1]), float(pt[2]), ux, uy, uz)
    if math.hypot(cx, cy, cz) <= 1e-12:
        return None
    px, py, pz = _cross3(ux, uy, uz, cx, cy, cz)
    ndp = math.hypot(px, py, pz)
    if ndp == 0.0:
        return None
    qx, qy, qz = px / ndp, py / ndp, pz / ndp
    dr = r1 - r0
    return _unit_dir_safe(
        np.array([L * ux + dr * qx, L * uy + dr * qy, L * uz + dr * qz], dtype=np.float64)
    )


def _frustum_cone_normal(pt: np.ndarray, u: np.ndarray, L: float, r0: float, r1: float) -> Optional[np.ndarray]:
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    cx, cy, cz = _cross3(float(pt[0]), float(pt[1]), float(pt[2]), ux, uy, uz)
    if math.hypot(cx, cy, cz) <= 1e-12:
        return None
    px, py, pz = _cross3(ux, uy, uz, cx, cy, cz)
    ndp = math.hypot(px, py, pz)
    if ndp == 0.0:
        return None
    qx, qy, qz = px / ndp, py / ndp, pz / ndp
    dr = r1 - r0
    return _unit_dir_safe(
        np.array([L * qx - dr * ux, L * qy - dr * uy, L * qz - dr * uz], dtype=np.float64)
    )


def _cp_segment_origin(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, List[int], List[float]]:
    ab = b - a
    den = float(np.dot(ab, ab))
    if den <= 0.0:
        return a, [0], [1.0]
    t = -float(np.dot(a, ab)) / den
    if t <= 0.0:
        return a, [0], [1.0]
    if t >= 1.0:
        return b, [1], [1.0]
    return a + t * ab, [0, 1], [1.0 - t, t]


def _cp_triangle_origin(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, List[int], List[float]]:
    ab, ac, ao = b - a, c - a, -a
    d1, d2 = float(np.dot(ab, ao)), float(np.dot(ac, ao))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, [0], [1.0]
    bo = -b
    d3, d4 = float(np.dot(ab, bo)), float(np.dot(ac, bo))
    if d3 >= 0.0 and d4 <= d3:
        return b, [1], [1.0]
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and d1 > d3:
        w = d1 / (d1 - d3)
        return a + w * ab, [0, 1], [1.0 - w, w]
    co = -c
    d5, d6 = float(np.dot(ab, co)), float(np.dot(ac, co))
    if d6 >= 0.0 and d5 <= d6:
        return c, [2], [1.0]
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 and d2 > d6:
        w = d2 / (d2 - d6)
        return a + w * ac, [0, 2], [1.0 - w, w]
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0 and d4 - d3 + d5 - d6 > 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), [1, 2], [1.0 - w, w]
    ab_ac = np.cross(ab, ac)
    collinear = float(np.dot(ab_ac, ab_ac)) <= 1e-12 * float(np.dot(ab, ab)) * float(np.dot(ac, ac))
    if va + vb + vc <= 0.0 or collinear:
        # Collinear or degenerate simplex. Take the best edge and retain its witness indices.
        edges = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            p, keep, weights = _cp_segment_origin((a, b, c)[i], (a, b, c)[j])
            edges.append((p, [(i, j)[k] for k in keep], weights))
        return min(edges, key=lambda edge: float(edge[0] @ edge[0]))
    denom = 1.0 / (va + vb + vc)
    weights = [va * denom, vb * denom, vc * denom]
    return a + ab * weights[1] + ac * weights[2], [0, 1, 2], weights


def _cp_tetra_origin_exact(pts: List[np.ndarray]) -> Tuple[Optional[np.ndarray], List[int], List[float]]:
    """Exact rational orient3d fallback preventing sliver-tetrahedron false containment."""
    fp = [(Fraction(float(p[0])), Fraction(float(p[1])), Fraction(float(p[2]))) for p in pts]

    def _fsub(
        x: Tuple[Fraction, Fraction, Fraction], y: Tuple[Fraction, Fraction, Fraction]
    ) -> Tuple[Fraction, Fraction, Fraction]:
        return (x[0] - y[0], x[1] - y[1], x[2] - y[2])

    def _fdot(
        x: Tuple[Fraction, Fraction, Fraction], y: Tuple[Fraction, Fraction, Fraction]
    ) -> Fraction:
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]

    def _fcross(
        x: Tuple[Fraction, Fraction, Fraction], y: Tuple[Fraction, Fraction, Fraction]
    ) -> Tuple[Fraction, Fraction, Fraction]:
        return (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])

    zero = Fraction(0)
    faces = ((0, 1, 2, 3), (0, 3, 1, 2), (0, 2, 3, 1), (1, 3, 2, 0))
    vol6 = _fdot(_fsub(fp[1], fp[0]), _fcross(_fsub(fp[2], fp[0]), _fsub(fp[3], fp[0])))
    if vol6 == zero:
        check_faces = [True, True, True, True]
        volumes = [zero, zero, zero, zero]
    else:
        check_faces = []
        volumes = [zero, zero, zero, zero]
        for i0, i1, i2, iopp in faces:
            p0 = fp[i0]
            n = _fcross(_fsub(fp[i1], p0), _fsub(fp[i2], p0))
            if _fdot(n, _fsub(fp[iopp], p0)) > zero:
                n = (-n[0], -n[1], -n[2])
            volumes[iopp] = _fdot(n, p0)
            # Outward normal n satisfies n.(-p0) < 0 (i.e. n.p0 > 0) iff origin is strictly inside.
            check_faces.append(volumes[iopp] <= zero)
    if not any(check_faces):
        total = sum(volumes, zero)
        return None, [0, 1, 2, 3], [float(v / total) for v in volumes]

    best_v: Optional[np.ndarray] = None
    best_vv = float("inf")
    best_keep = [0, 1, 2, 3]
    best_weights: List[float] = []
    for (i0, i1, i2, _), check_it in zip(faces, check_faces):
        if not check_it:
            continue
        vf, kl, weights = _cp_triangle_origin(pts[i0], pts[i1], pts[i2])
        vv = float(np.dot(vf, vf))
        if vv < best_vv:
            best_vv, best_v = vv, vf
            imap = (i0, i1, i2)
            best_keep = [imap[k] for k in kl]
            best_weights = weights
    return best_v, best_keep, best_weights


def _cp_tetra_origin(pts: List[np.ndarray]) -> Tuple[Optional[np.ndarray], List[int], List[float]]:
    a, b, c, d = pts[0], pts[1], pts[2], pts[3]
    max_edge = max(
        float(np.linalg.norm(b - a)),
        float(np.linalg.norm(c - a)),
        float(np.linalg.norm(d - a)),
        float(np.linalg.norm(c - b)),
        float(np.linalg.norm(d - b)),
        float(np.linalg.norm(d - c)),
    )
    if max_edge == 0.0:
        return _cp_tetra_origin_exact(pts)
    vol6 = float(np.dot(b - a, np.cross(c - a, d - a)))
    max_pt = max(float(np.linalg.norm(p)) for p in pts)
    face_tol = 1e-8 * max_edge * max_edge * max(max_pt, max_edge)
    if abs(vol6) <= face_tol:
        return _cp_tetra_origin_exact(pts)
    best_v: Optional[np.ndarray] = None
    best_vv = float("inf")
    best_keep = [0, 1, 2, 3]
    best_weights: List[float] = []
    volumes = [0.0] * 4
    outside = False
    for i0, i1, i2, opp in ((0, 1, 2, d), (0, 3, 1, c), (0, 2, 3, b), (1, 3, 2, a)):
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        n = np.cross(p1 - p0, p2 - p0)
        dn_opp = float(np.dot(n, opp - p0))
        if abs(dn_opp) <= face_tol:
            return _cp_tetra_origin_exact(pts)
        if dn_opp > 0.0:
            n = -n
        dn_p0 = float(np.dot(n, p0))
        if abs(dn_p0) <= face_tol:
            return _cp_tetra_origin_exact(pts)
        volumes[6 - i0 - i1 - i2] = dn_p0
        if dn_p0 <= 0.0:
            outside = True
            vf, kl, weights = _cp_triangle_origin(p0, p1, p2)
            vv = float(np.dot(vf, vf))
            if vv < best_vv:
                best_vv, best_v = vv, vf
                imap = (i0, i1, i2)
                best_keep = [imap[k] for k in kl]
                best_weights = weights
    if outside:
        return best_v, best_keep, best_weights
    # Always certify strict origin containment with exact rational orient3d.
    return _cp_tetra_origin_exact(pts)


def _closest_axis_pair(
    u: np.ndarray, length: float, rel: np.ndarray, v: np.ndarray, other_length: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closest segment witnesses in the first pin's local frame."""
    # Test all four boundary minima and the unconstrained skew-line minimum.
    # Cross products avoid cancellation in 1 - (u dot v)**2 near parallel.
    pairs = []
    for s in (0.0, length):
        t = min(other_length, max(0.0, float((s * u - rel) @ v)))
        pairs.append((s * u, rel + t * v))
    for t in (0.0, other_length):
        s = min(length, max(0.0, float((rel + t * v) @ u)))
        pairs.append((s * u, rel + t * v))
    n = np.cross(u, v)
    denom = float(n @ n)
    if denom > 0.0:
        s = float(np.cross(rel, v) @ n) / denom
        t = float(np.cross(rel, u) @ n) / denom
        if 0.0 <= s <= length and 0.0 <= t <= other_length:
            pairs.append((s * u, rel + t * v))
    return min(pairs, key=lambda pair: float(np.linalg.norm(pair[0] - pair[1])))


def _frac_sqrt_bounds(q: Fraction, prec_bits: int = 128) -> Tuple[Fraction, Fraction]:
    """Exact rational enclosure (lo, hi) with lo <= sqrt(q) <= hi and rel width <= 2^-prec_bits."""
    if q <= 0:
        z = Fraction(0)
        return z, z
    n, d = q.numerator, q.denominator
    shift = max(0, prec_bits - (n.bit_length() - d.bit_length()) // 2)
    m = (n * d) << (2 * shift)
    denom = d << shift
    r = math.isqrt(m)
    lo = Fraction(r, denom)
    if r * r == m:
        return lo, lo
    return lo, Fraction(r + 1, denom)


def _pt_seg_dist2_frac(
    px: Fraction, py: Fraction, ax: Fraction, ay: Fraction, bx: Fraction, by: Fraction
) -> Fraction:
    zero = Fraction(0)
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    if den <= zero:
        ex, ey = px - ax, py - ay
        return ex * ex + ey * ey
    pax, pay = px - ax, py - ay
    num = pax * dx + pay * dy
    if num <= zero:
        return pax * pax + pay * pay
    if num >= den:
        pbx, pby = px - bx, py - by
        return pbx * pbx + pby * pby
    cross = pax * dy - pay * dx
    return (cross * cross) / den


def _parallel_frustum_distance_exact(
    rx: float,
    ry: float,
    rz: float,
    u1x: float,
    u1y: float,
    u1z: float,
    L1: float,
    r10: float,
    r11: float,
    L2: float,
    r20: float,
    r21: float,
    sgn: float,
) -> Tuple[float, bool]:
    """Exact rational 2D trapezoid overlap and distance for parallel/antiparallel frustums."""
    zero = Fraction(0)
    frx, fry, frz = Fraction(rx), Fraction(ry), Fraction(rz)
    fu1x, fu1y, fu1z = Fraction(u1x), Fraction(u1y), Fraction(u1z)
    fL1, fr10, fr11 = Fraction(L1), Fraction(r10), Fraction(r11)
    fL2, fr20, fr21 = Fraction(L2), Fraction(r20), Fraction(r21)
    tol_f = Fraction(_CONTACT_TOL_MM)
    tol_sq = tol_f * tol_f

    dot_u = frx * fu1x + fry * fu1y + frz * fu1z
    u_sq = fu1x * fu1x + fu1y * fu1y + fu1z * fu1z
    cx = fry * fu1z - frz * fu1y
    cy = frz * fu1x - frx * fu1z
    cz = frx * fu1y - fry * fu1x
    cross_sq = cx * cx + cy * cy + cz * cz

    u_lo, u_hi = _frac_sqrt_bounds(u_sq, 192)
    if dot_u >= zero:
        s0_lo, s0_hi = dot_u / u_hi, dot_u / u_lo
    else:
        s0_lo, s0_hi = dot_u / u_lo, dot_u / u_hi
    s0 = (s0_lo + s0_hi) / 2
    c_lo, c_hi = _frac_sqrt_bounds(cross_sq, 192)
    d_perp = (c_lo / u_hi + c_hi / u_lo) / 2

    if sgn > 0.0:
        lo2, hi2, ra2, rb2 = s0, s0 + fL2, fr20, fr21
    else:
        lo2, hi2, ra2, rb2 = s0 - fL2, s0, fr21, fr20

    def _rad_at(
        t_val: Fraction,
        lo_v: Fraction,
        hi_v: Fraction,
        len_v: Fraction,
        ra_v: Fraction,
        rb_v: Fraction,
    ) -> Fraction:
        if t_val == lo_v:
            return ra_v
        if t_val == hi_v:
            return rb_v
        if len_v <= zero:
            return ra_v if ra_v >= rb_v else rb_v
        return ra_v + (rb_v - ra_v) * ((t_val - lo_v) / len_v)

    ov_lo = zero if zero >= lo2 else lo2
    ov_hi = fL1 if fL1 <= hi2 else hi2
    if ov_lo <= ov_hi:
        for tc in (ov_lo, ov_hi):
            rr1 = _rad_at(tc, zero, fL1, fL1, fr10, fr11)
            rr2 = _rad_at(tc, lo2, hi2, fL2, ra2, rb2)
            if d_perp <= rr1 + rr2 + tol_f:
                return 0.0, True

    poly1 = ((zero, -fr10), (zero, fr10), (fL1, fr11), (fL1, -fr11))
    poly2 = ((lo2, d_perp - ra2), (lo2, d_perp + ra2), (hi2, d_perp + rb2), (hi2, d_perp - rb2))
    best_d2: Optional[Fraction] = None
    for px, py in poly1:
        for k in range(4):
            nk = (k + 1) & 3
            d2 = _pt_seg_dist2_frac(px, py, poly2[k][0], poly2[k][1], poly2[nk][0], poly2[nk][1])
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
    for px, py in poly2:
        for k in range(4):
            nk = (k + 1) & 3
            d2 = _pt_seg_dist2_frac(px, py, poly1[k][0], poly1[k][1], poly1[nk][0], poly1[nk][1])
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
    if best_d2 is None or best_d2 <= tol_sq:
        return 0.0, True
    d_lo, d_hi = _frac_sqrt_bounds(best_d2, 64)
    return _clean_zero(float((d_lo + d_hi) / 2)), False


def _frustum_dual_lb_exact_lo(
    direction: np.ndarray,
    rel: np.ndarray,
    u1: np.ndarray,
    L1: float,
    r10: float,
    r11: float,
    u2: np.ndarray,
    L2: float,
    r20: float,
    r21: float,
) -> Optional[Fraction]:
    """Rigorous rational lower bound on min_{a in F1}(n.a) - max_{b in F2}(n.b) along n = d/|d|."""
    zero = Fraction(0)
    dx, dy, dz = Fraction(float(direction[0])), Fraction(float(direction[1])), Fraction(float(direction[2]))
    d_sq = dx * dx + dy * dy + dz * dz
    if d_sq <= zero:
        return None
    u1x, u1y, u1z = Fraction(float(u1[0])), Fraction(float(u1[1])), Fraction(float(u1[2]))
    u2x, u2y, u2z = Fraction(float(u2[0])), Fraction(float(u2[1])), Fraction(float(u2[2]))
    u1_sq = u1x * u1x + u1y * u1y + u1z * u1z
    u2_sq = u2x * u2x + u2y * u2y + u2z * u2z
    if u1_sq <= zero or u2_sq <= zero:
        return None
    rx, ry, rz = Fraction(float(rel[0])), Fraction(float(rel[1])), Fraction(float(rel[2]))
    fL1, fr10, fr11 = Fraction(L1), Fraction(r10), Fraction(r11)
    fL2, fr20, fr21 = Fraction(L2), Fraction(r20), Fraction(r21)

    d_lo, d_hi = _frac_sqrt_bounds(d_sq, 192)
    u1_lo, u1_hi = _frac_sqrt_bounds(u1_sq, 192)
    u2_lo, u2_hi = _frac_sqrt_bounds(u2_sq, 192)
    if d_lo <= zero or u1_lo <= zero or u2_lo <= zero:
        return None

    c1x = dy * u1z - dz * u1y
    c1y = dz * u1x - dx * u1z
    c1z = dx * u1y - dy * u1x
    c2x = dy * u2z - dz * u2y
    c2y = dz * u2x - dx * u2z
    c2z = dx * u2y - dy * u2x
    _, c1_hi = _frac_sqrt_bounds(c1x * c1x + c1y * c1y + c1z * c1z, 192)
    _, c2_hi = _frac_sqrt_bounds(c2x * c2x + c2y * c2y + c2z * c2z, 192)

    du1 = -(dx * u1x + dy * u1y + dz * u1z)
    du1_hi = (du1 / u1_lo) if du1 >= zero else (du1 / u1_hi)
    np1_hi = c1_hi / u1_lo
    h1_a = fr10 * np1_hi
    h1_b = fL1 * du1_hi + fr11 * np1_hi
    h1_hi = h1_a if h1_a >= h1_b else h1_b

    du2 = dx * u2x + dy * u2y + dz * u2z
    du2_hi = (du2 / u2_lo) if du2 >= zero else (du2 / u2_hi)
    np2_hi = c2_hi / u2_lo
    h2_a = fr20 * np2_hi
    h2_b = fL2 * du2_hi + fr21 * np2_hi
    h2_hi = (dx * rx + dy * ry + dz * rz) + (h2_a if h2_a >= h2_b else h2_b)

    num_lo = -(h1_hi + h2_hi)
    return (num_lo / d_hi) if num_lo >= zero else (num_lo / d_lo)


def _frustum_pair_distance(
    p1: np.ndarray,
    u1: np.ndarray,
    L1: float,
    r10: float,
    r11: float,
    p2: np.ndarray,
    u2: np.ndarray,
    L2: float,
    r20: float,
    r21: float,
) -> Tuple[float, bool]:
    """Dual-certified SE(3)-invariant distance between two circular frustums/cylinders."""
    rel = p2 - p1
    max_dim = max(1.0, L1, L2, r10, r11, r20, r21)

    # Exact closed-form parallel / antiparallel branch (endpoint skew <= 1e-14 mm).
    u1x, u1y, u1z = float(u1[0]), float(u1[1]), float(u1[2])
    u2x, u2y, u2z = float(u2[0]), float(u2[1]), float(u2[2])
    cux, cuy, cuz = _cross3(u1x, u1y, u1z, u2x, u2y, u2z)
    if math.hypot(cux, cuy, cuz) * max_dim <= 1e-14:
        sgn = 1.0 if (u1x * u2x + u1y * u2y + u1z * u2z) >= 0.0 else -1.0
        rx, ry, rz = float(rel[0]), float(rel[1]), float(rel[2])
        return _parallel_frustum_distance_exact(
            rx, ry, rz, u1x, u1y, u1z, L1, r10, r11, L2, r20, r21, sgn
        )

    scale = max(max_dim, float(np.linalg.norm(rel)))
    err_lb = 64.0 * math.ulp(scale)
    gap_tol = max(_GJK_EXACT_ERR_MM, 128.0 * math.ulp(scale))
    tol_f = Fraction(_CONTACT_TOL_MM)
    best_ub = float("inf")
    best_lb = -float("inf")
    best_n: Optional[np.ndarray] = None
    best_pair: Tuple[np.ndarray, np.ndarray] = (np.zeros(3, dtype=np.float64), rel.copy())

    def _update_ub(pa_pt: np.ndarray, pb_pt: np.ndarray) -> float:
        nonlocal best_ub, best_pair
        dist_pt = float(np.linalg.norm(pa_pt - pb_pt))
        if dist_pt < best_ub:
            best_ub = dist_pt
            best_pair = (pa_pt, pb_pt)
        return dist_pt

    def _update_lb(direction: np.ndarray) -> float:
        nonlocal best_lb, best_n
        lb_val = _frustum_dual_lb(direction, rel, u1, L1, r10, r11, u2, L2, r20, r21)
        if lb_val > best_lb:
            best_lb = lb_val
            unit_n = _unit_dir_safe(direction)
            if unit_n is not None:
                best_n = unit_n
                a_s = _frustum_support_local(-unit_n, u1, L1, r10, r11)
                b_s = rel + _frustum_support_local(unit_n, u2, L2, r20, r21)
                _update_ub(a_s, b_s)
        return lb_val

    def _update_lb_pair(pa_pt: np.ndarray, pb_pt: np.ndarray) -> None:
        _update_lb(pa_pt - pb_pt)
        # For close interior lateral or slant-to-rim contacts, generator cross
        # products and outward cone normals avoid cancellation in (pa - pb).
        g1 = _frustum_generator_dir(pa_pt, u1, L1, r10, r11)
        g2 = _frustum_generator_dir(pb_pt - rel, u2, L2, r20, r21)
        if g1 is not None and g2 is not None:
            gn = np.array(
                _cross3(
                    float(g1[0]), float(g1[1]), float(g1[2]),
                    float(g2[0]), float(g2[1]), float(g2[2]),
                ),
                dtype=np.float64,
            )
            _update_lb(gn)
            _update_lb(-gn)
        n1 = _frustum_cone_normal(pa_pt, u1, L1, r10, r11)
        if n1 is not None:
            _update_lb(-n1)
        n2 = _frustum_cone_normal(pb_pt - rel, u2, L2, r20, r21)
        if n2 is not None:
            _update_lb(n2)

    def _exact_deadzone_cert(*, allow_contact: bool) -> Optional[Tuple[float, bool]]:
        # Resolve the (CONTACT_TOL, CONTACT_TOL + err_lb] band with exact rational arithmetic
        # once the primal-dual bracket is already tight (<= gap_tol).
        if best_n is None or (best_ub - best_lb) > gap_tol:
            return None
        lb_ex = _frustum_dual_lb_exact_lo(best_n, rel, u1, L1, r10, r11, u2, L2, r20, r21)
        if lb_ex is None:
            return None
        lb_ex_f = float(lb_ex)
        if (best_ub - lb_ex_f) > gap_tol:
            return None
        if lb_ex > tol_f:
            return _clean_zero(best_ub), False
        if allow_contact and best_ub <= _CONTACT_TOL_MM + err_lb + gap_tol:
            return 0.0, True
        return None

    def _certified() -> Optional[Tuple[float, bool]]:
        if best_ub <= _CONTACT_TOL_MM and best_lb <= _CONTACT_TOL_MM + err_lb:
            return 0.0, True
        if best_lb > _CONTACT_TOL_MM + err_lb and (best_ub - best_lb) <= gap_tol:
            return _clean_zero(best_ub), False
        if best_lb > _CONTACT_TOL_MM - err_lb and (best_ub - best_lb) <= gap_tol:
            return _exact_deadzone_cert(allow_contact=False)
        return None

    def _probe_facing_caps_dual() -> Optional[Tuple[float, bool]]:
        # Bounded spherical 2-circle intersection fixed-point search for nearly parallel
        # facing cap rims (closes tiny-tilt rim-to-rim gaps to gap_tol in O(1)).
        zero3 = np.zeros(3, dtype=np.float64)
        caps1 = ((zero3, -u1, r10), (L1 * u1, u1, r11))
        caps2 = ((rel, -u2, r20), (rel + L2 * u2, u2, r21))
        for c1, n1_out, r1_cap in caps1:
            for c2, n2_out, r2_cap in caps2:
                d1 = -n1_out
                d2 = n2_out
                d1x, d1y, d1z = float(d1[0]), float(d1[1]), float(d1[2])
                d2x, d2y, d2z = float(d2[0]), float(d2[1]), float(d2[2])
                if d1x * d2x + d1y * d2y + d1z * d2z < 0.9:
                    continue
                n0 = _unit_dir_safe(d1 + d2)
                if n0 is None:
                    continue
                _update_lb(n0)
                cert_c = _certified()
                if cert_c is not None:
                    return cert_c
                n0x, n0y, n0z = float(n0[0]), float(n0[1]), float(n0[2])
                ax, ay, az = abs(n0x), abs(n0y), abs(n0z)
                if ax <= ay and ax <= az:
                    ref_x, ref_y, ref_z = 1.0, 0.0, 0.0
                elif ay <= az:
                    ref_x, ref_y, ref_z = 0.0, 1.0, 0.0
                else:
                    ref_x, ref_y, ref_z = 0.0, 0.0, 1.0
                e1_raw = _cross3(n0x, n0y, n0z, ref_x, ref_y, ref_z)
                e1_n = math.hypot(*e1_raw)
                if e1_n == 0.0:
                    continue
                e1x, e1y, e1z = e1_raw[0] / e1_n, e1_raw[1] / e1_n, e1_raw[2] / e1_n
                e2x, e2y, e2z = _cross3(n0x, n0y, n0z, e1x, e1y, e1z)
                # d1 - d2 avoids O(1) cancellation when d1 and d2 are nearly identical.
                ddx, ddy, ddz = d1x - d2x, d1y - d2y, d1z - d2z
                a1x = 0.5 * (ddx * e1x + ddy * e1y + ddz * e1z)
                a1y = 0.5 * (ddx * e2x + ddy * e2y + ddz * e2z)
                a2x, a2y = -a1x, -a1y
                z1 = d1x * n0x + d1y * n0y + d1z * n0z
                z2 = d2x * n0x + d2y * n0y + d2z * n0z
                if z1 <= 0.0 or z2 <= 0.0:
                    continue
                wx = float(c1[0] - c2[0])
                wy = float(c1[1] - c2[1])
                wz = float(c1[2] - c2[2])
                w0 = wx * n0x + wy * n0y + wz * n0z
                wpx = wx * e1x + wy * e1y + wz * e1z
                wpy = wx * e2x + wy * e2y + wz * e2z

                cur_x, cur_y = 0.0, 0.0
                we_x, we_y = wpx, wpy
                ae1x, ae1y, ae2x, ae2y = a1x, a1y, a2x, a2y
                r1_eff, r2_eff = r1_cap, r2_cap
                for _ in range(12):
                    if r1_eff <= 0.0 or r2_eff <= 0.0:
                        break
                    wlen = math.hypot(we_x, we_y)
                    if wlen <= abs(r1_eff - r2_eff) or wlen >= r1_eff + r2_eff:
                        break
                    ewx, ewy = we_x / wlen, we_y / wlen
                    epx, epy = -ewy, ewx
                    cos1 = (r1_eff * r1_eff + wlen * wlen - r2_eff * r2_eff) / (2.0 * r1_eff * wlen)
                    if cos1 > 1.0:
                        cos1 = 1.0
                    elif cos1 < -1.0:
                        cos1 = -1.0
                    sin1 = math.sqrt(max(0.0, 1.0 - cos1 * cos1))
                    dax, day = ae2x - ae1x, ae2y - ae1y
                    best_step: Optional[Tuple[float, float, np.ndarray, float]] = None
                    for sgn_c in (1.0, -1.0):
                        v1x = cos1 * ewx + sgn_c * sin1 * epx
                        v1y = cos1 * ewy + sgn_c * sin1 * epy
                        v2x = (we_x - r1_eff * v1x) / r2_eff
                        v2y = (we_y - r1_eff * v1y) / r2_eff
                        det = -v1x * v2y + v1y * v2x
                        if abs(det) <= 1e-18:
                            continue
                        t1 = (-dax * v2y + day * v2x) / det
                        t2 = (v1x * day - v1y * dax) / det
                        if t1 < -1e-15 or t2 < -1e-15:
                            continue
                        nx_p = ae1x + (t1 if t1 > 0.0 else 0.0) * v1x
                        ny_p = ae1y + (t1 if t1 > 0.0 else 0.0) * v1y
                        x_sq = nx_p * nx_p + ny_p * ny_p
                        if x_sq >= 0.95:
                            continue
                        z_p = math.sqrt(max(1e-30, 1.0 - x_sq))
                        n_cand = np.array(
                            [
                                z_p * n0x + nx_p * e1x + ny_p * e2x,
                                z_p * n0y + nx_p * e1y + ny_p * e2y,
                                z_p * n0z + nx_p * e1z + ny_p * e2z,
                            ],
                            dtype=np.float64,
                        )
                        n_unit = _unit_dir_safe(n_cand)
                        if n_unit is None:
                            continue
                        # Evaluate primal rim witnesses directly from the O(1)-conditioned
                        # unit vectors (v1, v2) so tiny-tilt float rounding in n_unit cannot
                        # drift along either rim by eps / sin(theta).
                        v1_3x = -(v1x * e1x + v1y * e2x)
                        v1_3y = -(v1x * e1y + v1y * e2y)
                        v1_3z = -(v1x * e1z + v1y * e2z)
                        c1_r = _cross3(v1_3x, v1_3y, v1_3z, float(u1[0]), float(u1[1]), float(u1[2]))
                        q1_r = _cross3(float(u1[0]), float(u1[1]), float(u1[2]), c1_r[0], c1_r[1], c1_r[2])
                        q1_n = math.hypot(*q1_r)
                        v2_3x = v2x * e1x + v2y * e2x
                        v2_3y = v2x * e1y + v2y * e2y
                        v2_3z = v2x * e1z + v2y * e2z
                        c2_r = _cross3(v2_3x, v2_3y, v2_3z, float(u2[0]), float(u2[1]), float(u2[2]))
                        q2_r = _cross3(float(u2[0]), float(u2[1]), float(u2[2]), c2_r[0], c2_r[1], c2_r[2])
                        q2_n = math.hypot(*q2_r)
                        if q1_n > 0.0 and q2_n > 0.0:
                            a_rim = np.array(
                                [
                                    float(c1[0]) + r1_cap * (q1_r[0] / q1_n),
                                    float(c1[1]) + r1_cap * (q1_r[1] / q1_n),
                                    float(c1[2]) + r1_cap * (q1_r[2] / q1_n),
                                ],
                                dtype=np.float64,
                            )
                            b_rim = np.array(
                                [
                                    float(c2[0]) + r2_cap * (q2_r[0] / q2_n),
                                    float(c2[1]) + r2_cap * (q2_r[1] / q2_n),
                                    float(c2[2]) + r2_cap * (q2_r[2] / q2_n),
                                ],
                                dtype=np.float64,
                            )
                            _update_ub(a_rim, b_rim)
                            b_from_a = rel + _project_point_onto_frustum(a_rim - rel, u2, L2, r20, r21)
                            _update_ub(a_rim, b_from_a)
                            a_from_b = _project_point_onto_frustum(b_rim, u1, L1, r10, r11)
                            _update_ub(a_from_b, b_rim)
                        lb_c = _update_lb(n_unit)
                        if q1_n > 0.0 and q2_n > 0.0 and lb_c <= _CONTACT_TOL_MM + err_lb:
                            # Crossing point on steeply tapered rims can sit just outside the
                            # opposite cone slope; nudge slightly toward the 2D lens center.
                            w_cap_len = math.hypot(wpx, wpy)
                            if 0.0 < w_cap_len < r1_cap + r2_cap:
                                ew_x, ew_y = -wpx / w_cap_len, -wpy / w_cap_len
                                ew3x = ew_x * e1x + ew_y * e2x
                                ew3y = ew_x * e1y + ew_y * e2y
                                ew3z = ew_x * e1z + ew_y * e2z
                                s_mid = 0.5 * (
                                    max(-r1_cap, w_cap_len - r2_cap) + min(r1_cap, w_cap_len + r2_cap)
                                )
                                lens_mid = np.array(
                                    [
                                        float(c1[0]) + s_mid * ew3x,
                                        float(c1[1]) + s_mid * ew3y,
                                        float(c1[2]) + s_mid * ew3z,
                                    ],
                                    dtype=np.float64,
                                )
                                for base_pt in (a_rim, b_rim):
                                    for alpha in (1e-3, 1e-2, 0.1):
                                        cand_in = base_pt + alpha * (lens_mid - base_pt)
                                        p1_in = _project_point_onto_frustum(cand_in, u1, L1, r10, r11)
                                        p2_in = rel + _project_point_onto_frustum(cand_in - rel, u2, L2, r20, r21)
                                        _update_ub(p1_in, p2_in)
                        cert_c = _certified()
                        if cert_c is not None:
                            return cert_c
                        if best_step is None or lb_c > best_step[3]:
                            best_step = (nx_p, ny_p, n_unit, lb_c)
                    if best_step is None:
                        break
                    nxt_x, nxt_y, n_cur, _ = best_step
                    if math.hypot(nxt_x - cur_x, nxt_y - cur_y) <= 1e-15:
                        break
                    cur_x, cur_y = nxt_x, nxt_y
                    z_c = math.sqrt(max(1e-30, 1.0 - (cur_x * cur_x + cur_y * cur_y)))
                    we_x = wpx - (w0 / z_c) * cur_x
                    we_y = wpy - (w0 / z_c) * cur_y
                    ae1x, ae1y = (z_c / z1) * a1x, (z_c / z1) * a1y
                    ae2x, ae2y = (z_c / z2) * a2x, (z_c / z2) * a2y
                    q1x, q1y = (z1 / z_c) * cur_x - a1x, (z1 / z_c) * cur_y - a1y
                    q2x, q2y = (z2 / z_c) * cur_x - a2x, (z2 / z_c) * cur_y - a2y
                    nq1, nq2 = math.hypot(q1x, q1y), math.hypot(q2x, q2y)
                    ncx, ncy, ncz = float(n_cur[0]), float(n_cur[1]), float(n_cur[2])
                    s1 = math.hypot(*_cross3(ncx, ncy, ncz, d1x, d1y, d1z))
                    s2 = math.hypot(*_cross3(ncx, ncy, ncz, d2x, d2y, d2z))
                    c1_d = ncx * d1x + ncy * d1y + ncz * d1z
                    c2_d = ncx * d2x + ncy * d2y + ncz * d2z
                    if c1_d <= 0.0 or c2_d <= 0.0:
                        break
                    r1_eff = r1_cap * c1_d * (nq1 / s1) if s1 > 1e-15 else r1_cap * c1_d / z_c
                    r2_eff = r2_cap * c2_d * (nq2 / s2) if s2 > 1e-15 else r2_cap * c2_d / z_c
        return None

    def sup_pair(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        qa = _frustum_support_local(d, u1, L1, r10, r11)
        qb = rel + _frustum_support_local(-d, u2, L2, r20, r21)
        return qa - qb, qa, qb

    def _run_gjk(d_init: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        d0 = d_init
        if float(np.linalg.norm(d0)) < 1e-12:
            d0 = np.cross(u1, u2)
            if float(np.linalg.norm(d0)) < 1e-12:
                d0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        w0, pa0, pb0 = sup_pair(d0)
        simplex: List[np.ndarray] = [w0]
        p1_list: List[np.ndarray] = [pa0]
        p2_list: List[np.ndarray] = [pb0]
        lambdas = [1.0]
        v = w0.copy()
        prev_vv = float("inf")
        for _ in range(_GJK_MAX_ITER):
            p1_w = _project_point_onto_frustum(np.dot(lambdas, p1_list), u1, L1, r10, r11)
            p2_w = rel + _project_point_onto_frustum(np.dot(lambdas, p2_list) - rel, u2, L2, r20, r21)
            _update_ub(p1_w, p2_w)
            vv = float(np.dot(v, v))
            if vv > 0.0:
                _update_lb(v)
            cert = _certified()
            if cert is not None:
                return p1_w, p2_w
            if vv <= 1e-24:
                break
            w, pa, pb = sup_pair(-v)
            if vv >= prev_vv * (1.0 - 1e-15) or any(float(np.dot(w - s_, w - s_)) <= 1e-28 for s_ in simplex):
                break
            prev_vv = vv
            simplex.append(w)
            p1_list.append(pa)
            p2_list.append(pb)
            n = len(simplex)
            if n == 2:
                v, keep, lambdas = _cp_segment_origin(simplex[0], simplex[1])
            elif n == 3:
                v, keep, lambdas = _cp_triangle_origin(simplex[0], simplex[1], simplex[2])
            else:
                vq, keep, lambdas = _cp_tetra_origin(simplex)
                if vq is None:
                    c1_w = _project_point_onto_frustum(np.dot(lambdas, p1_list), u1, L1, r10, r11)
                    c2_w = rel + _project_point_onto_frustum(np.dot(lambdas, p2_list) - rel, u2, L2, r20, r21)
                    _update_ub(c1_w, c2_w)
                    return c1_w, c2_w
                v = vq
            simplex = [simplex[i] for i in keep]
            p1_list = [p1_list[i] for i in keep]
            p2_list = [p2_list[i] for i in keep]
        g1 = _project_point_onto_frustum(np.dot(lambdas, p1_list), u1, L1, r10, r11)
        g2 = rel + _project_point_onto_frustum(np.dot(lambdas, p2_list) - rel, u2, L2, r20, r21)
        _update_ub(g1, g2)
        return g1, g2

    axis_pair = _closest_axis_pair(u1, L1, rel, u2, L2)
    _update_ub(axis_pair[0], axis_pair[1])
    _update_lb(axis_pair[0] - axis_pair[1])
    cert = _certified()
    if cert is not None:
        return cert

    d_mid = (0.5 * L1 * u1) - (rel + 0.5 * L2 * u2)
    gjk_pair = _run_gjk(d_mid)
    cert = _certified()
    if cert is not None:
        return cert

    # Exact cap-normal and skew-axis dual/primal probes (closes near-parallel disk contacts in O(1)).
    cap_seeds: List[Tuple[np.ndarray, np.ndarray]] = []
    u12 = np.array([cux, cuy, cuz], dtype=np.float64)
    for d_probe in (u1, -u1, u2, -u2, u12, -u12):
        _update_lb(d_probe)
    for d_probe in (u1, -u1, u2, -u2):
        a_s = _frustum_support_local(-d_probe, u1, L1, r10, r11)
        b_p = rel + _project_point_onto_frustum(a_s - rel, u2, L2, r20, r21)
        _update_ub(a_s, b_p)
        cap_seeds.append((a_s, b_p))
        b_s = rel + _frustum_support_local(d_probe, u2, L2, r20, r21)
        a_p = _project_point_onto_frustum(b_s, u1, L1, r10, r11)
        _update_ub(a_p, b_s)
        cap_seeds.append((a_p, b_s))
    cert = _certified()
    if cert is not None:
        return cert
    cert = _probe_facing_caps_dual()
    if cert is not None:
        return cert

    # Secondary seed search along both axes (covers near-parallel & degenerate GJK stalls).
    brent1_seed: List[Any] = [float("inf"), axis_pair[0], axis_pair[1]]

    def _sd_along_1(s: float) -> float:
        q2 = rel + _project_point_onto_frustum(s * u1 - rel, u2, L2, r20, r21)
        sd = _frustum_sd_single(q2, u1, L1, r10, r11)
        if sd < brent1_seed[0]:
            p1_proj = _project_point_onto_frustum(q2, u1, L1, r10, r11)
            brent1_seed[0] = sd
            brent1_seed[1] = p1_proj
            brent1_seed[2] = q2
            _update_ub(p1_proj, q2)
        return sd

    rmax = r10 + r11 + r20 + r21
    t1_a = float(np.dot(rel, u1))
    t1_b = float(np.dot(rel + L2 * u2, u1))
    bps1 = sorted(
        {
            0.0,
            L1,
            min(L1, max(0.0, min(t1_a, t1_b) - rmax)),
            min(L1, max(0.0, max(t1_a, t1_b) + rmax)),
            min(L1, max(0.0, t1_a)),
            min(L1, max(0.0, t1_b)),
            min(L1, max(0.0, float(np.dot(axis_pair[0], u1)))),
        }
    )
    if _brent_minimize_1d(_sd_along_1, 0.0, L1) <= _CONTACT_TOL_MM and best_ub <= _CONTACT_TOL_MM:
        return 0.0, True
    for a_seg, b_seg in zip(bps1, bps1[1:]):
        if b_seg > a_seg and _brent_minimize_1d(_sd_along_1, a_seg, b_seg) <= _CONTACT_TOL_MM and best_ub <= _CONTACT_TOL_MM:
            return 0.0, True

    brent2_seed: List[Any] = [float("inf"), axis_pair[0], axis_pair[1]]

    def _sd_along_2(s: float) -> float:
        q1 = _project_point_onto_frustum(rel + s * u2, u1, L1, r10, r11)
        sd = _frustum_sd_single(q1 - rel, u2, L2, r20, r21)
        if sd < brent2_seed[0]:
            p2_proj = rel + _project_point_onto_frustum(q1 - rel, u2, L2, r20, r21)
            brent2_seed[0] = sd
            brent2_seed[1] = q1
            brent2_seed[2] = p2_proj
            _update_ub(q1, p2_proj)
        return sd

    t2_a = float(np.dot(-rel, u2))
    t2_b = float(np.dot(L1 * u1 - rel, u2))
    bps2 = sorted(
        {
            0.0,
            L2,
            min(L2, max(0.0, min(t2_a, t2_b) - rmax)),
            min(L2, max(0.0, max(t2_a, t2_b) + rmax)),
            min(L2, max(0.0, t2_a)),
            min(L2, max(0.0, t2_b)),
            min(L2, max(0.0, float(np.dot(axis_pair[1] - rel, u2)))),
        }
    )
    if _brent_minimize_1d(_sd_along_2, 0.0, L2) <= _CONTACT_TOL_MM and best_ub <= _CONTACT_TOL_MM:
        return 0.0, True
    for a_seg, b_seg in zip(bps2, bps2[1:]):
        if b_seg > a_seg and _brent_minimize_1d(_sd_along_2, a_seg, b_seg) <= _CONTACT_TOL_MM and best_ub <= _CONTACT_TOL_MM:
            return 0.0, True

    seeds = (
        best_pair,
        (brent1_seed[1], brent1_seed[2]),
        (brent2_seed[1], brent2_seed[2]),
        axis_pair,
        gjk_pair,
    ) + tuple(cap_seeds)
    for pa_s, pb_s in seeds:
        _update_ub(pa_s, pb_s)
        _update_lb_pair(pa_s, pb_s)
    cert = _certified()
    if cert is not None:
        return cert

    for cur_p1, cur_p2 in seeds[:5]:
        prev_fx: Optional[np.ndarray] = None
        prev_r: Optional[np.ndarray] = None
        x_cur = cur_p1
        for _ in range(256):
            nxt_p2 = rel + _project_point_onto_frustum(x_cur - rel, u2, L2, r20, r21)
            nxt_p1 = _project_point_onto_frustum(nxt_p2, u1, L1, r10, r11)
            d_plain = _update_ub(nxt_p1, nxt_p2)
            _update_lb_pair(nxt_p1, nxt_p2)
            cert = _certified()
            if cert is not None:
                return cert
            r_vec = nxt_p1 - x_cur
            step1, step2 = nxt_p1 - cur_p1, nxt_p2 - cur_p2
            if float(np.dot(step1, step1)) + float(np.dot(step2, step2)) <= 1e-30:
                break
            if prev_r is not None and prev_fx is not None:
                dr = r_vec - prev_r
                dd = float(np.dot(dr, dr))
                if dd > 1e-32:
                    beta = float(np.dot(r_vec, dr)) / dd
                    if beta < -100.0:
                        beta = -100.0
                    elif beta > 1.0:
                        beta = 1.0
                    cand = _project_point_onto_frustum(
                        nxt_p1 - beta * (nxt_p1 - prev_fx), u1, L1, r10, r11
                    )
                    cand_p2 = rel + _project_point_onto_frustum(cand - rel, u2, L2, r20, r21)
                    cand_p1 = _project_point_onto_frustum(cand_p2, u1, L1, r10, r11)
                    d_cand = _update_ub(cand_p1, cand_p2)
                    _update_lb_pair(cand_p1, cand_p2)
                    cert = _certified()
                    if cert is not None:
                        return cert
                    if d_cand < d_plain:
                        prev_fx, prev_r = nxt_p1, r_vec
                        x_cur = cand_p1
                        cur_p1, cur_p2 = cand_p1, cand_p2
                        continue
            prev_fx, prev_r = nxt_p1, r_vec
            x_cur = nxt_p1
            cur_p1, cur_p2 = nxt_p1, nxt_p2

    # Rare stall recovery: cone-normal primal-dual snaps (closes slant-to-rim kisses)
    # and GJK restarts from best primal/dual directions.
    snap_p1, snap_p2 = best_pair
    for _ in range(32):
        progressed = False
        n1_s = _frustum_cone_normal(snap_p1, u1, L1, r10, r11)
        if n1_s is not None:
            _update_lb(-n1_s)
            b_snap = rel + _frustum_support_local(-n1_s, u2, L2, r20, r21)
            a_snap = _project_point_onto_frustum(b_snap, u1, L1, r10, r11)
            prev_best = best_ub
            if _update_ub(a_snap, b_snap) < prev_best:
                snap_p1, snap_p2 = a_snap, b_snap
                progressed = True
            elif float(np.dot(b_snap - snap_p2, b_snap - snap_p2)) > 1e-30:
                def _line_sd2(
                    t_l: float, _p0: np.ndarray = snap_p2, _dp: np.ndarray = b_snap - snap_p2
                ) -> float:
                    q2_l = rel + _project_point_onto_frustum(_p0 + t_l * _dp - rel, u2, L2, r20, r21)
                    q1_l = _project_point_onto_frustum(q2_l, u1, L1, r10, r11)
                    _update_ub(q1_l, q2_l)
                    return _frustum_sd_single(q2_l, u1, L1, r10, r11)

                _brent_minimize_1d(_line_sd2, 0.0, 1.0, max_iter=40)
                if best_ub < prev_best:
                    snap_p1, snap_p2 = best_pair
                    progressed = True
            _update_lb_pair(a_snap, b_snap)
            cert = _certified()
            if cert is not None:
                return cert
        n2_s = _frustum_cone_normal(snap_p2 - rel, u2, L2, r20, r21)
        if n2_s is not None:
            _update_lb(n2_s)
            a_snap = _frustum_support_local(-n2_s, u1, L1, r10, r11)
            b_snap = rel + _project_point_onto_frustum(a_snap - rel, u2, L2, r20, r21)
            prev_best = best_ub
            if _update_ub(a_snap, b_snap) < prev_best:
                snap_p1, snap_p2 = a_snap, b_snap
                progressed = True
            elif float(np.dot(a_snap - snap_p1, a_snap - snap_p1)) > 1e-30:
                def _line_sd1(
                    t_l: float, _p0: np.ndarray = snap_p1, _dp: np.ndarray = a_snap - snap_p1
                ) -> float:
                    q1_l = _project_point_onto_frustum(_p0 + t_l * _dp, u1, L1, r10, r11)
                    q2_l = rel + _project_point_onto_frustum(q1_l - rel, u2, L2, r20, r21)
                    _update_ub(q1_l, q2_l)
                    return _frustum_sd_single(q1_l - rel, u2, L2, r20, r21)

                _brent_minimize_1d(_line_sd1, 0.0, 1.0, max_iter=40)
                if best_ub < prev_best:
                    snap_p1, snap_p2 = best_pair
                    progressed = True
            _update_lb_pair(a_snap, b_snap)
            cert = _certified()
            if cert is not None:
                return cert
        if not progressed:
            break

    # Azimuthal 1D Brent refinement along all 4 cap rims recovers slow-contracting
    # extreme-taper cone-to-rim grazing cases without affecting fast paths.
    zero3 = np.zeros(3, dtype=np.float64)
    rim_specs = (
        (True, zero3, u1, r10, rel, u2, L2, r20, r21),
        (True, L1 * u1, u1, r11, rel, u2, L2, r20, r21),
        (False, rel, u2, r20, zero3, u1, L1, r10, r11),
        (False, rel + L2 * u2, u2, r21, zero3, u1, L1, r10, r11),
    )
    sample_phis = (
        -math.pi, -1.5, -0.5, -0.1, -1e-2, -1e-4, 0.0, 1e-4, 1e-2, 0.1, 0.5, 1.5, math.pi
    )
    for is_first, c_cap, u_ax, r_cap, opp_o, opp_u, opp_L, opp_r0, opp_r1 in rim_specs:
        if r_cap <= 0.0:
            continue
        cur_pt = best_pair[0] if is_first else best_pair[1]
        dv_c = cur_pt - c_cap
        rv_c = dv_c - float(np.dot(dv_c, u_ax)) * u_ax
        e1_r = _unit_dir_safe(rv_c)
        if e1_r is None:
            ref_r = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(u_ax[0])) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            e1_r = _unit_dir_safe(np.cross(u_ax, ref_r))
        if e1_r is None:
            continue
        e2_r = _unit_dir_safe(np.cross(u_ax, e1_r))
        if e2_r is None:
            continue

        def _rim_sd(
            phi: float,
            _first: bool = is_first,
            _c: np.ndarray = c_cap,
            _r: float = r_cap,
            _e1: np.ndarray = e1_r,
            _e2: np.ndarray = e2_r,
            _oo: np.ndarray = opp_o,
            _ou: np.ndarray = opp_u,
            _oL: float = opp_L,
            _or0: float = opp_r0,
            _or1: float = opp_r1,
        ) -> float:
            pt_r = _c + _r * (math.cos(phi) * _e1 + math.sin(phi) * _e2)
            q_opp = _oo + _project_point_onto_frustum(pt_r - _oo, _ou, _oL, _or0, _or1)
            if _first:
                _update_ub(pt_r, q_opp)
            else:
                _update_ub(q_opp, pt_r)
            return _frustum_sd_single(pt_r - _oo, _ou, _oL, _or0, _or1)

        s_vals = [_rim_sd(phi) for phi in sample_phis]
        i_min = min(range(len(sample_phis)), key=lambda idx: s_vals[idx])
        lo_p = sample_phis[i_min - 1] if i_min > 0 else (-math.pi - (math.pi - 1.5))
        hi_p = sample_phis[i_min + 1] if i_min + 1 < len(sample_phis) else (math.pi + (math.pi - 1.5))
        _brent_minimize_1d(_rim_sd, lo_p, hi_p, tol=1e-14, max_iter=64)
        _update_lb_pair(best_pair[0], best_pair[1])
        cert = _certified()
        if cert is not None:
            return cert

    _update_lb_pair(best_pair[0], best_pair[1])
    for restart_dir in (best_pair[0] - best_pair[1], best_n if best_n is not None else d_mid):
        _run_gjk(restart_dir)
        cert = _certified()
        if cert is not None:
            return cert

    if best_ub <= _CONTACT_TOL_MM and best_lb <= _CONTACT_TOL_MM + err_lb:
        return 0.0, True
    if best_lb > _CONTACT_TOL_MM + err_lb and (best_ub - best_lb) <= gap_tol:
        return _clean_zero(best_ub), False
    if best_lb > _CONTACT_TOL_MM - err_lb and (best_ub - best_lb) <= gap_tol:
        cert = _exact_deadzone_cert(allow_contact=True)
        if cert is not None:
            return cert
    # Fail closed explicitly if neither contact nor a tight positive bracket can be certified.
    raise FixationPinError("frustum_pair_distance: UNCERTIFIED_SEPARATION")


def _brent_minimize_1d(fn, a: float, b: float, tol: float = 1e-14, max_iter: int = 80) -> float:
    cg = 0.3819660112501051
    x = w = v = a + cg * (b - a)
    fx = fw = fv = fn(x)
    d = 0.0
    e = 0.0
    for _ in range(max_iter):
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1e-15
        tol2 = 2.0 * tol1
        if abs(x - xm) <= (tol2 - 0.5 * (b - a)):
            break
        use_golden = True
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            etemp = e
            e = d
            if abs(p) < abs(0.5 * q * etemp) and p > q * (a - x) and p < q * (b - x):
                d = p / q
                u_pt = x + d
                if (u_pt - a) < tol2 or (b - u_pt) < tol2:
                    d = tol1 if xm >= x else -tol1
                use_golden = False
        if use_golden:
            e = (a - x) if x >= xm else (b - x)
            d = cg * e
        u_pt = (x + d) if abs(d) >= tol1 else (x + (tol1 if d > 0.0 else -tol1))
        fu = fn(u_pt)
        if fu <= fx:
            if u_pt >= x:
                a = x
            else:
                b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u_pt, fu
        else:
            if u_pt < x:
                a = u_pt
            else:
                b = u_pt
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u_pt, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u_pt, fu
    return min(fx, fn(a), fn(b))


def _segment_hits_cylinder_local(
    q0: np.ndarray,
    q1: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    radius: float,
) -> bool:
    """Exact closed-form test whether 3D segment [q0, q1] intersects closed cylinder [0, L*u], r."""
    dq = q1 - q0
    t0 = float(np.dot(q0, u))
    dt = float(np.dot(dq, u))
    # Clip s in [0, 1] to axial slab 0 <= t0 + s*dt <= length_mm
    s_lo, s_hi = 0.0, 1.0
    if abs(dt) <= 1e-15:
        if t0 < -1e-12 or t0 > length_mm + 1e-12:
            return False
    else:
        a = -t0 / dt
        b = (length_mm - t0) / dt
        if a > b:
            a, b = b, a
        s_lo = max(s_lo, a)
        s_hi = min(s_hi, b)
        if s_lo > s_hi + 1e-12:
            return False
        if s_lo > s_hi:
            s_lo = s_hi = 0.5 * (s_lo + s_hi)

    p0 = q0 - t0 * u
    dp = dq - dt * u
    qa = float(np.dot(dp, dp))
    qb = float(np.dot(p0, dp))
    s_min = s_lo if qa <= 1e-24 else min(max(-qb / qa, s_lo), s_hi)
    v_min = p0 + s_min * dp
    return float(np.dot(v_min, v_min)) <= (radius + _CONTACT_TOL_MM) ** 2


def _cylinder_to_segment_distance(
    p0: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    radius: float,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
) -> float:
    """Exact continuous 3D Euclidean distance from closed cylinder [p0, p0+L*u] (r) to segment [seg_a, seg_b]."""
    qa = seg_a - p0
    qb = seg_b - p0
    if _segment_hits_cylinder_local(qa, qb, u, length_mm, radius):
        return 0.0
    edge = qb - qa
    if float(np.dot(edge, edge)) <= 1e-24:
        return max(0.0, _frustum_sd_single(qa, u, length_mm, radius, radius))

    def _fn(s: float) -> float:
        return _frustum_sd_single(qa + s * edge, u, length_mm, radius, radius)

    return max(0.0, _brent_minimize_1d(_fn, 0.0, 1.0, tol=1e-14))


def _pin_cylinder_params(pin_d: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, float, float]:
    p0 = np.asarray(pin_d["entry_point_lps"], dtype=np.float64)
    u = np.asarray(_safe_unit_vec3(pin_d["axis_entry_to_tip_lps"], "axis"), dtype=np.float64)
    total_len = (
        float(pin_d["sleeve_to_bone_offset_mm"])
        + float(pin_d["drilling_depth_mm"])
        + float(pin_d["drill_tip_overextend_mm"])
    )
    rad = float(pin_d["pin_radius_mm"])
    return p0, u, total_len, rad


def _pin_to_implants_clearance(
    pin_d: Dict[str, Any],
    imp_dicts: Sequence[Dict[str, Any]],
) -> Tuple[float, bool]:
    p0, u, pin_len, pin_rad = _pin_cylinder_params(pin_d)
    best = float("inf")
    for imp in imp_dicts:
        c0 = np.asarray(imp["coronal_center_lps"], dtype=np.float64)
        c1 = np.asarray(imp["apical_center_lps"], dtype=np.float64)
        dv = c1 - c0
        imp_len = float(np.linalg.norm(dv))
        u_imp = dv / imp_len
        r0 = float(imp["coronal_radius_mm"])
        r1 = float(imp["apical_radius_mm"])
        d, col = _frustum_pair_distance(p0, u, pin_len, pin_rad, pin_rad, c0, u_imp, imp_len, r0, r1)
        if col:
            return 0.0, True
        if d < best:
            best = d
    return _clean_zero(best), False


def _pin_to_vitals_clearance(
    pin_d: Dict[str, Any],
    vit_dicts: Sequence[Dict[str, Any]],
) -> Tuple[float, bool]:
    p0, u, pin_len, pin_rad = _pin_cylinder_params(pin_d)
    best = float("inf")
    for vit in vit_dicts:
        pts = vit["points_lps"]
        srad = float(vit["safety_radius_mm"])
        arr = np.asarray(pts, dtype=np.float64)
        for m in range(len(arr) - 1):
            d_cyl = _cylinder_to_segment_distance(p0, u, pin_len, pin_rad, arr[m], arr[m + 1])
            gap = d_cyl - srad
            if gap <= _CONTACT_TOL_MM:
                return 0.0, True
            if gap < best:
                best = gap
    return _clean_zero(best), False


def _pin_pair_clearance_and_span(
    pin_a: Dict[str, Any],
    pin_b: Dict[str, Any],
    entry_a: Optional[float],
    entry_b: Optional[float],
) -> Tuple[float, bool, float]:
    pa, ua, la, ra = _pin_cylinder_params(pin_a)
    pb, ub, lb, rb = _pin_cylinder_params(pin_b)
    d, col = _frustum_pair_distance(pa, ua, la, ra, ra, pb, ub, lb, rb, rb)
    if entry_a is None or entry_b is None:
        return d, col, 0.0
    anchor_a = pa + entry_a * ua
    anchor_b = pb + entry_b * ub
    span = _clean_zero(float(np.linalg.norm(anchor_b - anchor_a)))
    return d, col, span


# =============================================================================
# Public Evaluation Entry Point
# =============================================================================


def evaluate_fixation_pin_qc(
    pins: Sequence[FixationPinSpec],
    *,
    bone_vertices_lps: Any,
    bone_faces: Any,
    planned_implants: Sequence[PlannedImplantObstacleSpec] = (),
    vital_structures: Sequence[VitalPolylineObstacleSpec] = (),
    thresholds: FixationPinThresholds,
    case_id: str = "PIN-ALLON4",
) -> FixationPinQC:
    """Evaluate surgical guide lateral fixation-pin trajectory, purchase, skive & safety-corridor QC.

    - Welds coincident bone mesh vertices (``<= 1e-9 * max(1, scale)``) before manifold,
      directed orientation, positive closed signed-volume, and self-intersection validation.
      Invalid bone topology returns fail-closed ``status="FAIL"``, ``bone_mesh_valid=False``,
      ``MESH_TOPOLOGY_INVALID`` with ``None`` aggregate metrics; malformed arrays raise
      ``FixationPinError``.
    - 100% ``SE(3) 1000 mm`` invariant (``< 1e-11``) and pin-permutation invariant.
    """
    clean_case_id = _guard_identifier(case_id, "case_id")
    th_d = _validate_thresholds_raw(thresholds, "thresholds")

    if isinstance(pins, (str, bytes, bytearray, Mapping)) or not isinstance(pins, AbcSequence):
        raise FixationPinError("pins: INVALID_SEQUENCE") from None
    if len(pins) > _MAX_PINS:
        raise FixationPinError("pins: EXCEEDS_MAX_COUNT") from None
    validated_pins: List[FixationPinSpec] = []
    pin_dicts: List[Dict[str, Any]] = []
    seen_pins: Set[str] = set()
    for idx in range(len(pins)):
        p = pins[idx]
        pd = _validate_pin_spec_raw(p, f"pins[{idx}]")
        nk = _norm_id_key(pd["pin_id"])
        if nk in seen_pins:
            raise FixationPinError("pins: DUPLICATE_PIN_ID") from None
        seen_pins.add(nk)
        validated_pins.append(p)
        pin_dicts.append(pd)

    if isinstance(planned_implants, (str, bytes, bytearray, Mapping)) or not isinstance(planned_implants, AbcSequence):
        raise FixationPinError("planned_implants: INVALID_SEQUENCE") from None
    if len(planned_implants) > _MAX_OBSTACLES:
        raise FixationPinError("planned_implants: EXCEEDS_MAX_COUNT") from None
    validated_imps: List[PlannedImplantObstacleSpec] = []
    imp_dicts: List[Dict[str, Any]] = []
    seen_imps: Set[str] = set()
    for idx in range(len(planned_implants)):
        imp = planned_implants[idx]
        imd = _validate_implant_obstacle_raw(imp, f"planned_implants[{idx}]")
        nk = _norm_id_key(imd["site_id"])
        if nk in seen_imps:
            raise FixationPinError("planned_implants: DUPLICATE_SITE_ID") from None
        seen_imps.add(nk)
        validated_imps.append(imp)
        imp_dicts.append(imd)

    if isinstance(vital_structures, (str, bytes, bytearray, Mapping)) or not isinstance(vital_structures, AbcSequence):
        raise FixationPinError("vital_structures: INVALID_SEQUENCE") from None
    if len(vital_structures) > _MAX_OBSTACLES:
        raise FixationPinError("vital_structures: EXCEEDS_MAX_COUNT") from None
    validated_vits: List[VitalPolylineObstacleSpec] = []
    vit_dicts: List[Dict[str, Any]] = []
    seen_vits: Set[str] = set()
    for idx in range(len(vital_structures)):
        vit = vital_structures[idx]
        vd = _validate_vital_obstacle_raw(vit, f"vital_structures[{idx}]")
        nk = _norm_id_key(vd["structure_id"])
        if nk in seen_vits:
            raise FixationPinError("vital_structures: DUPLICATE_STRUCTURE_ID") from None
        seen_vits.add(nk)
        validated_vits.append(vit)
        vit_dicts.append(vd)

    # Always coerce mesh arrays (raises FixationPinError on NaN/Inf/bool/1e200/10**400/bad indices)
    bone_v_raw, bone_f_raw = _coerce_mesh_arrays(bone_vertices_lps, bone_faces, "bone")
    # Snapshot caller-owned arrays before hashing and evaluating the mesh.
    if type(bone_vertices_lps) is np.ndarray and np.shares_memory(bone_v_raw, bone_vertices_lps):
        bone_v_raw = bone_v_raw.copy()
    if type(bone_faces) is np.ndarray and np.shares_memory(bone_f_raw, bone_faces):
        bone_f_raw = bone_f_raw.copy()

    # Bind the exact coerced input mesh, including topology and array boundaries.
    mesh_hash = hashlib.sha256()
    for arr, dtype in ((bone_v_raw, "<f8"), (bone_f_raw, "<i8")):
        mesh_hash.update(np.asarray(arr.shape, dtype="<i8").tobytes())
        mesh_hash.update(np.ascontiguousarray(arr, dtype=dtype))

    def make_report(**fields: Any) -> FixationPinQC:
        fields.update(
            frame="CBCT_LPS", units="mm", evidence_tier="ESTIMATED", review_mode="draft_ai",
            requires_doctor_confirmation=True, bone_mesh_digest=mesh_hash.hexdigest(),
        )
        seal = hmac.new(_PROVENANCE_KEY, _provenance_payload(fields), "sha256").hexdigest()
        return FixationPinQC(**fields, _provenance_seal=seal)

    n_pins = len(pin_dicts)
    n_imps = len(imp_dicts)
    n_vits = len(vit_dicts)

    try:
        bone_v, bone_f = _validate_closed_bone_mesh(bone_v_raw, bone_f_raw)
    except _MeshTopologyInvalid:
        bad_reasons: List[str] = []
        if n_pins < th_d["min_pin_count"]:
            bad_reasons.append("INSUFFICIENT_FIXATION_PINS")
        bad_reasons.append("MESH_TOPOLOGY_INVALID")
        return make_report(
            case_id=clean_case_id,
            thresholds=thresholds,
            pins=tuple(validated_pins),
            planned_implants=tuple(validated_imps),
            vital_structures=tuple(validated_vits),
            per_pin=(),
            pairwise=(),
            n_pins=n_pins,
            n_pairs=0,
            n_planned_implants=n_imps,
            n_vital_structures=n_vits,
            bone_mesh_valid=False,
            min_bone_engagement_mm=None,
            max_lingual_protrusion_mm=None,
            max_entry_skive_angle_deg=None,
            min_implant_clearance_mm=None,
            min_vital_structure_clearance_mm=None,
            min_inter_pin_clearance_mm=None,
            pin_spread_span_mm=None,
            status="FAIL",
            passed=False,
            failure_reasons=tuple(bad_reasons),
        )

    if n_pins == 0:
        return make_report(
            case_id=clean_case_id,
            thresholds=thresholds,
            pins=(),
            planned_implants=tuple(validated_imps),
            vital_structures=tuple(validated_vits),
            per_pin=(),
            pairwise=(),
            n_pins=0,
            n_pairs=0,
            n_planned_implants=n_imps,
            n_vital_structures=n_vits,
            bone_mesh_valid=True,
            min_bone_engagement_mm=None,
            max_lingual_protrusion_mm=None,
            max_entry_skive_angle_deg=None,
            min_implant_clearance_mm=None,
            min_vital_structure_clearance_mm=None,
            min_inter_pin_clearance_mm=None,
            pin_spread_span_mm=None,
            status="FAIL",
            passed=False,
            failure_reasons=("INSUFFICIENT_FIXATION_PINS",),
        )

    bone_origin = _two_pass_mean(bone_v)
    bone_v_local = bone_v - bone_origin
    bone_bvh = TriangleBVH(bone_v_local, bone_f)
    bone_tri_local = bone_v_local[bone_f]
    raw_normals = np.cross(
        bone_tri_local[:, 1] - bone_tri_local[:, 0],
        bone_tri_local[:, 2] - bone_tri_local[:, 0],
    )
    bone_face_normals = raw_normals / np.linalg.norm(raw_normals, axis=1, keepdims=True)
    bone_face_neighbors = _build_manifold_face_neighbors(bone_f)

    per_pin_list: List[FixationPinMeasurement] = []
    top_reason_set: Set[str] = set()
    if n_pins < th_d["min_pin_count"]:
        top_reason_set.add("INSUFFICIENT_FIXATION_PINS")

    for pd in pin_dicts:
        u_tuple = _safe_unit_vec3(pd["axis_entry_to_tip_lps"], "axis_entry_to_tip_lps")
        has_entry, bone_eng, lingual_protr, skive_deg, entry_t = _compute_pin_bone_metrics(
            pd, bone_origin, bone_bvh, bone_tri_local, bone_face_normals, bone_face_neighbors
        )

        imp_clr: Optional[float] = None
        imp_col = False
        if n_imps > 0:
            imp_clr, imp_col = _pin_to_implants_clearance(pd, imp_dicts)

        vit_clr: Optional[float] = None
        vit_col = False
        if n_vits > 0:
            vit_clr, vit_col = _pin_to_vitals_clearance(pd, vit_dicts)

        p_reasons = _derive_pin_reasons(
            bone_eng=bone_eng,
            lingual_protr=lingual_protr,
            skive_deg=skive_deg,
            imp_clr=imp_clr,
            imp_col=imp_col,
            vit_clr=vit_clr,
            vit_col=vit_col,
            th=th_d,
        )
        top_reason_set.update(p_reasons)

        per_pin_list.append(
            FixationPinMeasurement(
                pin_id=pd["pin_id"],
                axis_unit_lps=u_tuple,
                pin_radius_mm=pd["pin_radius_mm"],
                sleeve_to_bone_offset_mm=pd["sleeve_to_bone_offset_mm"],
                drilling_depth_mm=pd["drilling_depth_mm"],
                drill_tip_overextend_mm=pd["drill_tip_overextend_mm"],
                has_bone_entry=has_entry,
                bone_entry_t_mm=entry_t,
                bone_engagement_mm=bone_eng,
                lingual_protrusion_mm=lingual_protr,
                entry_skive_angle_deg=skive_deg,
                min_implant_clearance_mm=imp_clr,
                implant_collision=imp_col,
                min_vital_structure_clearance_mm=vit_clr,
                vital_collision=vit_col,
                failure_reasons=p_reasons,
                passed=(len(p_reasons) == 0),
            )
        )

    pair_list: List[FixationPinPairMeasurement] = []
    min_pair_clr: Optional[float] = None
    max_spread = 0.0
    for i in range(n_pins):
        for j in range(i + 1, n_pins):
            d_pair, col_pair, span_pair = _pin_pair_clearance_and_span(
                pin_dicts[i], pin_dicts[j], per_pin_list[i].bone_entry_t_mm, per_pin_list[j].bone_entry_t_mm
            )
            pair_list.append(
                FixationPinPairMeasurement(
                    pin_a=pin_dicts[i]["pin_id"],
                    pin_b=pin_dicts[j]["pin_id"],
                    min_clearance_mm=d_pair,
                    collision=col_pair,
                    entry_span_mm=span_pair,
                )
            )
            if min_pair_clr is None or d_pair < min_pair_clr:
                min_pair_clr = d_pair
            if span_pair > max_spread:
                max_spread = span_pair
            if col_pair or (
                d_pair < th_d["min_inter_pin_clearance_mm"] - _boundary_tol(th_d["min_inter_pin_clearance_mm"])
            ):
                top_reason_set.add("INTER_PIN_COLLISION_OR_CROWDING")

    if max_spread < th_d["min_pin_spread_span_mm"] - _boundary_tol(th_d["min_pin_spread_span_mm"]):
        top_reason_set.add("PIN_SPREAD_SPAN_INSUFFICIENT")

    skives = [m.entry_skive_angle_deg for m in per_pin_list if m.entry_skive_angle_deg is not None]
    top_reasons = tuple(r for r in FIXATION_PIN_FAILURE_REASONS if r in top_reason_set)
    passed = len(top_reasons) == 0

    return make_report(
        case_id=clean_case_id,
        thresholds=thresholds,
        pins=tuple(validated_pins),
        planned_implants=tuple(validated_imps),
        vital_structures=tuple(validated_vits),
        per_pin=tuple(per_pin_list),
        pairwise=tuple(pair_list),
        n_pins=n_pins,
        n_pairs=len(pair_list),
        n_planned_implants=n_imps,
        n_vital_structures=n_vits,
        bone_mesh_valid=True,
        min_bone_engagement_mm=_clean_zero(min(m.bone_engagement_mm for m in per_pin_list)),
        max_lingual_protrusion_mm=_clean_zero(max(m.lingual_protrusion_mm for m in per_pin_list)),
        max_entry_skive_angle_deg=(_clean_zero(max(skives)) if skives else None),
        min_implant_clearance_mm=(
            _clean_zero(min(m.min_implant_clearance_mm for m in per_pin_list))  # type: ignore[type-var]
            if n_imps > 0
            else None
        ),
        min_vital_structure_clearance_mm=(
            _clean_zero(min(m.min_vital_structure_clearance_mm for m in per_pin_list))  # type: ignore[type-var]
            if n_vits > 0
            else None
        ),
        min_inter_pin_clearance_mm=(_clean_zero(min_pair_clr) if min_pair_clr is not None else None),
        pin_spread_span_mm=_clean_zero(max_spread),
        status="PASS" if passed else "FAIL",
        passed=passed,
        failure_reasons=top_reasons,
    )
