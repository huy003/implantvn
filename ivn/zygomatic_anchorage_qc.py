"""V2-136 (BSP-M5-08 / BSP-M7-06): Zygomatic & pterygoid extra-maxillary anchorage
engagement, sinus-wall trajectory, and orbital/neurovascular safety corridor QC
in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical, anatomical, or safety threshold defaults: every acceptance
  threshold MUST be supplied explicitly by the caller.
- Always marks ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``, and
  ``requires_doctor_confirmation=True`` (never claims L7 clinical approval).
- 100% ``SE(3) 1000 mm`` invariant (``< 1e-11``) with scale-aware ULP boundary
  consistency (``1e-9 * max(1.0, abs(thr))``) and scale-guarded unit direction norms
  (safe on ``1e200`` and subnormal ``1e-320`` vectors).
- Welds coincident mesh vertices (rotation- and translation-invariant Euclidean
  clustering) prior to manifold, directed half-edge orientation, closed signed-volume,
  and self-intersection validation.
- Exact continuous 3D frustum + drill-tip geometry: closed-form frustum-vs-triangle
  axial slab enclosure for full-circumference bone engagement, exact ray + solid-angle
  winding intervals for axis engagement and apical cortex protrusion, exact frustum-to-
  triangle clearance (zero discrete sampling blind spots), and exact pairwise Quad-Zygoma
  frustum-to-frustum clearance.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields as _dc_fields
import math
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ivn.mesh_selfint import TriangleBVH, self_intersections
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "ZygomaticAnchorageError",
    "ZYGOMATIC_TRAJECTORY_MODES",
    "ZYGOMATIC_QC_FAILURE_REASONS",
    "ZYGOMATIC_QC_FAILURE_REASON_SET",
    "ZygomaticImplantSpec",
    "ZygomaticAnchorageThresholds",
    "ZygomaticImplantMeasurement",
    "ZygomaticPairMeasurement",
    "ZygomaticAnchorageQC",
    "evaluate_zygomatic_anchorage_qc",
]

# Bind canonical guard references at import time so post-import monkeypatching on
# ivn.phi_f06_guard cannot weaken validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_DISALLOWED_DICOM_GEOM_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)

ZYGOMATIC_TRAJECTORY_MODES: FrozenSet[str] = frozenset(
    {"intrasinus", "sinus_slot", "extra_maxillary", "pterygoid"}
)

ZYGOMATIC_QC_FAILURE_REASONS: Tuple[str, ...] = (
    "APICAL_ANCHORAGE_INSUFFICIENT",
    "ORBITAL_FLOOR_CLEARANCE_VIOLATION",
    "NEUROVASCULAR_CORRIDOR_VIOLATION",
    "EXCESSIVE_APICAL_CORTEX_PROTRUSION",
    "INTER_ZYGOMATIC_COLLISION",
    "PALATAL_CANTILEVER_EXCEEDED",
    "MESH_TOPOLOGY_INVALID",
    "NO_ANCHORAGE_BONE_INTERSECTION",
)
ZYGOMATIC_QC_FAILURE_REASON_SET: FrozenSet[str] = frozenset(ZYGOMATIC_QC_FAILURE_REASONS)

_MAX_IMPLANTS = 32
_MAX_COORD_MM = 1e6
_MAX_LENGTH_MM = 1e4
_WELD_TOL_MM = 1e-9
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


class ZygomaticAnchorageError(ValueError):
    """Fail-closed zero-echo domain error for zygomatic/pterygoid anchorage QC."""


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
        raise ZygomaticAnchorageError(str(exc)) from None
    if out in _DISALLOWED_DICOM_GEOM_KEYS:
        raise ZygomaticAnchorageError(f"{field_name}: PHI_MARKER_DETECTED")
    return out


def _norm_site_key(site_id: str) -> str:
    return unicodedata.normalize("NFKC", site_id)


def _coerce_finite_float(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = None,
) -> float:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or vtype not in _ALLOWED_REAL_SCALAR_TYPES:
        raise ZygomaticAnchorageError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise ZygomaticAnchorageError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out):
        raise ZygomaticAnchorageError(f"{label}: NON_FINITE_NUMBER")
    if max_abs is not None and abs(out) > max_abs:
        raise ZygomaticAnchorageError(f"{label}: EXCEEDS_SAFE_RANGE")
    return _clean_zero(out)


def _require_exact_float(value: object, label: str, *, max_abs: Optional[float] = None) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ZygomaticAnchorageError(f"{label}: INVALID_FLOAT_FIELD")
    if max_abs is not None and abs(value) > max_abs:
        raise ZygomaticAnchorageError(f"{label}: EXCEEDS_SAFE_RANGE")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise ZygomaticAnchorageError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ZygomaticAnchorageError(f"{label}: INVALID_BOOL_FIELD")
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
            raise ZygomaticAnchorageError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_ or arr.dtype.kind == "b":  # type: ignore[union-attr]
            raise ZygomaticAnchorageError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    raise ZygomaticAnchorageError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = None,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise ZygomaticAnchorageError(f"{label}: INVALID_VEC3_TUPLE")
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
        raise ZygomaticAnchorageError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise ZygomaticAnchorageError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise ZygomaticAnchorageError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _two_pass_mean(arr: np.ndarray) -> np.ndarray:
    m0 = np.mean(arr, axis=0, dtype=np.float64)
    return m0 + np.mean(arr - m0, axis=0, dtype=np.float64)


def _safe_fsum(values: np.ndarray, label: str) -> float:
    if not np.all(np.isfinite(values)):
        raise ZygomaticAnchorageError(f"{label}: NON_FINITE_SUM")
    total = math.fsum(float(x) for x in values)
    if not math.isfinite(total):
        raise ZygomaticAnchorageError(f"{label}: NON_FINITE_SUM")
    return total


def _perp_basis_from_unit(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if abs(float(u[0])) < 0.8:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(u, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)
    e2 /= float(np.linalg.norm(e2))
    return e1, e2


# =============================================================================
# Public Frozen Dataclasses (ZERO Hardcoded Clinical Threshold Defaults)
# =============================================================================


def _validate_implant_spec_raw(obj: object, label: str = "implant") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _IMPLANT_SPEC_FIELDS,
            label=label,
            expected_type=ZygomaticImplantSpec,
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageError(str(exc)) from None

    _guard_identifier(raw["site_id"], f"{label}.site_id")
    _require_exact_vec3(raw["platform_lps"], f"{label}.platform_lps", max_abs=_MAX_COORD_MM)
    axis_raw = _require_exact_vec3(raw["axis_coronal_to_apical_lps"], f"{label}.axis_coronal_to_apical_lps")
    _safe_unit_vec3(axis_raw, f"{label}.axis_coronal_to_apical_lps")
    length = _require_exact_float(raw["length_mm"], f"{label}.length_mm", max_abs=_MAX_LENGTH_MM)
    c_dia = _require_exact_float(raw["coronal_diameter_mm"], f"{label}.coronal_diameter_mm", max_abs=_MAX_LENGTH_MM)
    a_dia = _require_exact_float(raw["apical_diameter_mm"], f"{label}.apical_diameter_mm", max_abs=_MAX_LENGTH_MM)
    over = _require_exact_float(raw["drill_tip_overextend_mm"], f"{label}.drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
    mode = raw["trajectory_mode"]

    if length <= 0.0:
        raise ZygomaticAnchorageError(f"{label}.length_mm: MUST_BE_POSITIVE")
    if c_dia <= 0.0:
        raise ZygomaticAnchorageError(f"{label}.coronal_diameter_mm: MUST_BE_POSITIVE")
    if a_dia <= 0.0:
        raise ZygomaticAnchorageError(f"{label}.apical_diameter_mm: MUST_BE_POSITIVE")
    if over < 0.0:
        raise ZygomaticAnchorageError(f"{label}.drill_tip_overextend_mm: MUST_BE_NON_NEGATIVE")
    if type(mode) is not str or mode not in ZYGOMATIC_TRAJECTORY_MODES:
        raise ZygomaticAnchorageError(f"{label}.trajectory_mode: INVALID_TRAJECTORY_MODE")
    return raw


def _validate_thresholds_raw(obj: object, label: str = "thresholds") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label=label,
            expected_type=ZygomaticAnchorageThresholds,
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageError(str(exc)) from None

    for key in (
        "min_apical_bone_engagement_mm",
        "min_orbital_floor_clearance_mm",
        "min_neurovascular_clearance_mm",
        "max_apical_protrusion_past_cortex_mm",
        "min_inter_zygomatic_clearance_mm",
        "max_coronal_palatal_cantilever_mm",
    ):
        val = _require_exact_float(raw[key], f"{label}.{key}", max_abs=_MAX_COORD_MM)
        if val < 0.0:
            raise ZygomaticAnchorageError(f"{label}.{key}: MUST_BE_NON_NEGATIVE")
    return raw


def _validate_implant_measurement_raw(obj: object, label: str = "per_implant") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _IMPLANT_MEAS_FIELDS,
            label=label,
            expected_type=ZygomaticImplantMeasurement,
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageError(str(exc)) from None

    _guard_identifier(raw["site_id"], f"{label}.site_id")
    mode = raw["trajectory_mode"]
    if type(mode) is not str or mode not in ZYGOMATIC_TRAJECTORY_MODES:
        raise ZygomaticAnchorageError(f"{label}.trajectory_mode: INVALID_TRAJECTORY_MODE")
    ax_u = _require_exact_vec3(raw["axis_unit_lps"], f"{label}.axis_unit_lps", max_abs=2.0)
    if abs(math.hypot(*ax_u) - 1.0) > 1e-9:
        raise ZygomaticAnchorageError(f"{label}.axis_unit_lps: NOT_UNIT_VECTOR")
    length = _require_exact_float(raw["length_mm"], f"{label}.length_mm", max_abs=_MAX_LENGTH_MM)
    over = _require_exact_float(raw["drill_tip_overextend_mm"], f"{label}.drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
    c_dia = _require_exact_float(raw["coronal_diameter_mm"], f"{label}.coronal_diameter_mm", max_abs=_MAX_LENGTH_MM)
    a_dia = _require_exact_float(raw["apical_diameter_mm"], f"{label}.apical_diameter_mm", max_abs=_MAX_LENGTH_MM)
    if length <= 0.0 or c_dia <= 0.0 or a_dia <= 0.0 or over < 0.0:
        raise ZygomaticAnchorageError(f"{label}: INVALID_IMPLANT_DIMENSIONS")

    has_bone = _require_exact_bool(raw["has_bone_intersection"], f"{label}.has_bone_intersection")
    ap_eng = _require_exact_float(raw["apical_bone_engagement_mm"], f"{label}.apical_bone_engagement_mm", max_abs=_MAX_LENGTH_MM)
    ax_eng = _require_exact_float(raw["axis_bone_engagement_mm"], f"{label}.axis_bone_engagement_mm", max_abs=_MAX_LENGTH_MM)
    protr = _require_exact_float(raw["apical_cortex_protrusion_mm"], f"{label}.apical_cortex_protrusion_mm", max_abs=2.0 * _MAX_LENGTH_MM)
    if ap_eng < 0.0 or ax_eng < 0.0 or protr < 0.0:
        raise ZygomaticAnchorageError(f"{label}: NEGATIVE_ENGAGEMENT_OR_PROTRUSION")
    if ap_eng > ax_eng:
        raise ZygomaticAnchorageError(f"{label}: APICAL_ENGAGEMENT_EXCEEDS_AXIS_ENGAGEMENT")
    if ax_eng > length or ap_eng > length:
        raise ZygomaticAnchorageError(f"{label}: ENGAGEMENT_EXCEEDS_LENGTH")
    if protr > length + over + 1e-9:
        raise ZygomaticAnchorageError(f"{label}: PROTRUSION_EXCEEDS_OSTEOTOMY_LENGTH")
    if ax_eng + protr > length + over + 1e-9:
        raise ZygomaticAnchorageError(f"{label}: ENGAGEMENT_PLUS_PROTRUSION_EXCEEDS_OSTEOTOMY_LENGTH")
    if has_bone and ax_eng <= 0.0:
        raise ZygomaticAnchorageError(f"{label}: BONE_INTERSECTION_REQUIRES_POSITIVE_AXIS_ENGAGEMENT")
    if not has_bone and (ap_eng != 0.0 or ax_eng != 0.0 or protr != 0.0):
        raise ZygomaticAnchorageError(f"{label}: NONZERO_BONE_METRIC_WITHOUT_INTERSECTION")

    orb_clr = raw["orbital_floor_clearance_mm"]
    orb_col = _require_exact_bool(raw["orbital_floor_collision"], f"{label}.orbital_floor_collision")
    if orb_clr is None:
        if orb_col is not False:
            raise ZygomaticAnchorageError(f"{label}: ORBITAL_COLLISION_WITHOUT_CLEARANCE")
    else:
        oc = _require_exact_float(orb_clr, f"{label}.orbital_floor_clearance_mm", max_abs=_MAX_COORD_MM)
        if oc < 0.0:
            raise ZygomaticAnchorageError(f"{label}.orbital_floor_clearance_mm: MUST_BE_NON_NEGATIVE")
        if orb_col and oc != 0.0:
            raise ZygomaticAnchorageError(f"{label}: ORBITAL_COLLISION_INCONSISTENT_WITH_CLEARANCE")
        if (not orb_col) and oc <= _CONTACT_TOL_MM:
            raise ZygomaticAnchorageError(f"{label}: ZERO_ORBITAL_CLEARANCE_REQUIRES_COLLISION")

    nv_clr = raw["neurovascular_clearance_mm"]
    nv_col = _require_exact_bool(raw["neurovascular_collision"], f"{label}.neurovascular_collision")
    if nv_clr is None:
        if nv_col is not False:
            raise ZygomaticAnchorageError(f"{label}: NEUROVASCULAR_COLLISION_WITHOUT_CLEARANCE")
    else:
        nc = _require_exact_float(nv_clr, f"{label}.neurovascular_clearance_mm", max_abs=_MAX_COORD_MM)
        if nc < 0.0:
            raise ZygomaticAnchorageError(f"{label}.neurovascular_clearance_mm: MUST_BE_NON_NEGATIVE")
        if nv_col and nc != 0.0:
            raise ZygomaticAnchorageError(f"{label}: NEUROVASCULAR_COLLISION_INCONSISTENT_WITH_CLEARANCE")
        if (not nv_col) and nc <= _CONTACT_TOL_MM:
            raise ZygomaticAnchorageError(f"{label}: ZERO_NEUROVASCULAR_CLEARANCE_REQUIRES_COLLISION")

    pal = raw["palatal_cantilever_mm"]
    if pal is not None:
        pv = _require_exact_float(pal, f"{label}.palatal_cantilever_mm", max_abs=_MAX_COORD_MM)
        if pv < 0.0:
            raise ZygomaticAnchorageError(f"{label}.palatal_cantilever_mm: MUST_BE_NON_NEGATIVE")

    try:
        reasons = _validate_closed_failure_reasons(
            raw["failure_reasons"],
            ZYGOMATIC_QC_FAILURE_REASON_SET,
            field_name=f"{label}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageError(str(exc)) from None
    passed = _require_exact_bool(raw["passed"], f"{label}.passed")
    if passed is not (len(reasons) == 0):
        raise ZygomaticAnchorageError(f"{label}: PASSED_INCONSISTENT_WITH_FAILURE_REASONS")
    return raw


def _validate_pair_measurement_raw(obj: object, label: str = "pairwise") -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _PAIR_MEAS_FIELDS,
            label=label,
            expected_type=ZygomaticPairMeasurement,
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageError(str(exc)) from None

    sa = _guard_identifier(raw["site_a"], f"{label}.site_a")
    sb = _guard_identifier(raw["site_b"], f"{label}.site_b")
    if _norm_site_key(sa) == _norm_site_key(sb):
        raise ZygomaticAnchorageError(f"{label}: DUPLICATE_PAIR_SITE_ID")
    clr = _require_exact_float(raw["min_clearance_mm"], f"{label}.min_clearance_mm", max_abs=_MAX_COORD_MM)
    col = _require_exact_bool(raw["collision"], f"{label}.collision")
    if clr < 0.0:
        raise ZygomaticAnchorageError(f"{label}.min_clearance_mm: MUST_BE_NON_NEGATIVE")
    if col and clr != 0.0:
        raise ZygomaticAnchorageError(f"{label}: PAIR_COLLISION_INCONSISTENT_WITH_CLEARANCE")
    if (not col) and clr <= _CONTACT_TOL_MM:
        raise ZygomaticAnchorageError(f"{label}: ZERO_PAIR_CLEARANCE_REQUIRES_COLLISION")
    return raw


@dataclass(frozen=True)
class ZygomaticImplantSpec:
    """Explicit zygomatic/pterygoid implant geometry in ``CBCT_LPS`` (mm)."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    axis_coronal_to_apical_lps: Tuple[float, float, float]
    length_mm: float
    coronal_diameter_mm: float
    apical_diameter_mm: float
    drill_tip_overextend_mm: float = 0.0
    trajectory_mode: str = "extra_maxillary"

    def __post_init__(self) -> None:
        if type(self) is not ZygomaticImplantSpec:
            raise ZygomaticAnchorageError("implant: SUBCLASS_FORBIDDEN")
        sid = _guard_identifier(self.site_id, "site_id")
        plat = _coerce_vec3(self.platform_lps, "platform_lps", max_abs=_MAX_COORD_MM)
        ax = _coerce_vec3(self.axis_coronal_to_apical_lps, "axis_coronal_to_apical_lps")
        _safe_unit_vec3(ax, "axis_coronal_to_apical_lps")
        length = _coerce_finite_float(self.length_mm, "length_mm", max_abs=_MAX_LENGTH_MM)
        c_dia = _coerce_finite_float(self.coronal_diameter_mm, "coronal_diameter_mm", max_abs=_MAX_LENGTH_MM)
        a_dia = _coerce_finite_float(self.apical_diameter_mm, "apical_diameter_mm", max_abs=_MAX_LENGTH_MM)
        over = _coerce_finite_float(self.drill_tip_overextend_mm, "drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
        if type(self.trajectory_mode) is not str or self.trajectory_mode not in ZYGOMATIC_TRAJECTORY_MODES:
            raise ZygomaticAnchorageError("trajectory_mode: INVALID_TRAJECTORY_MODE")
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "axis_coronal_to_apical_lps", ax)
        object.__setattr__(self, "length_mm", length)
        object.__setattr__(self, "coronal_diameter_mm", c_dia)
        object.__setattr__(self, "apical_diameter_mm", a_dia)
        object.__setattr__(self, "drill_tip_overextend_mm", over)
        _validate_implant_spec_raw(self)

    def validate(self) -> None:
        _validate_implant_spec_raw(self)


@dataclass(frozen=True)
class ZygomaticAnchorageThresholds:
    """Explicit anatomical and mechanical acceptance thresholds (zero hardcoded defaults)."""

    min_apical_bone_engagement_mm: float
    min_orbital_floor_clearance_mm: float
    min_neurovascular_clearance_mm: float
    max_apical_protrusion_past_cortex_mm: float
    min_inter_zygomatic_clearance_mm: float
    max_coronal_palatal_cantilever_mm: float

    def __post_init__(self) -> None:
        if type(self) is not ZygomaticAnchorageThresholds:
            raise ZygomaticAnchorageError("thresholds: SUBCLASS_FORBIDDEN")
        for key in (
            "min_apical_bone_engagement_mm",
            "min_orbital_floor_clearance_mm",
            "min_neurovascular_clearance_mm",
            "max_apical_protrusion_past_cortex_mm",
            "min_inter_zygomatic_clearance_mm",
            "max_coronal_palatal_cantilever_mm",
        ):
            val = _coerce_finite_float(object.__getattribute__(self, key), key, max_abs=_MAX_COORD_MM)
            object.__setattr__(self, key, val)
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class ZygomaticImplantMeasurement:
    """Exact per-implant continuous 3D anchorage and safety-corridor telemetry."""

    site_id: str
    trajectory_mode: str
    axis_unit_lps: Tuple[float, float, float]
    length_mm: float
    drill_tip_overextend_mm: float
    coronal_diameter_mm: float
    apical_diameter_mm: float
    has_bone_intersection: bool
    apical_bone_engagement_mm: float
    axis_bone_engagement_mm: float
    apical_cortex_protrusion_mm: float
    orbital_floor_clearance_mm: Optional[float]
    orbital_floor_collision: bool
    neurovascular_clearance_mm: Optional[float]
    neurovascular_collision: bool
    palatal_cantilever_mm: Optional[float]
    failure_reasons: Tuple[str, ...]
    passed: bool

    def __post_init__(self) -> None:
        if type(self) is not ZygomaticImplantMeasurement:
            raise ZygomaticAnchorageError("per_implant: SUBCLASS_FORBIDDEN")
        _validate_implant_measurement_raw(self)

    def validate(self) -> None:
        _validate_implant_measurement_raw(self)


@dataclass(frozen=True)
class ZygomaticPairMeasurement:
    """Exact pairwise 3D Quad-Zygoma inter-implant frustum + drill-tip clearance."""

    site_a: str
    site_b: str
    min_clearance_mm: float
    collision: bool

    def __post_init__(self) -> None:
        if type(self) is not ZygomaticPairMeasurement:
            raise ZygomaticAnchorageError("pairwise: SUBCLASS_FORBIDDEN")
        _validate_pair_measurement_raw(self)

    def validate(self) -> None:
        _validate_pair_measurement_raw(self)


@dataclass(frozen=True)
class ZygomaticAnchorageQC:
    """Self-verifying zygomatic/pterygoid anchorage & safety-corridor QC report."""

    case_id: str
    thresholds: ZygomaticAnchorageThresholds
    implants: Tuple[ZygomaticImplantSpec, ...]
    per_implant: Tuple[ZygomaticImplantMeasurement, ...]
    pairwise: Tuple[ZygomaticPairMeasurement, ...]
    n_implants: int
    n_pairs: int
    anchorage_bone_mesh_valid: bool
    orbital_floor_supplied: bool
    neurovascular_supplied: bool
    ridge_crest_supplied: bool
    min_apical_bone_engagement_mm: Optional[float]
    max_apical_cortex_protrusion_mm: Optional[float]
    min_orbital_floor_clearance_mm: Optional[float]
    min_neurovascular_clearance_mm: Optional[float]
    min_inter_zygomatic_clearance_mm: Optional[float]
    max_palatal_cantilever_mm: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        if type(self) is not ZygomaticAnchorageQC:
            raise ZygomaticAnchorageError("zygomatic_qc: SUBCLASS_FORBIDDEN")
        ZygomaticAnchorageQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _validate_strict_dataclass_dict(
                self,
                _QC_FIELDS,
                label="zygomatic_qc",
                expected_type=ZygomaticAnchorageQC,
            )
        except PhiF06GuardError as exc:
            raise ZygomaticAnchorageError(str(exc)) from None

        _guard_identifier(raw["case_id"], "case_id")
        th_d = _validate_thresholds_raw(raw["thresholds"], "thresholds")

        raw_implants = raw["implants"]
        if type(raw_implants) is not tuple or len(raw_implants) < 1 or len(raw_implants) > _MAX_IMPLANTS:
            raise ZygomaticAnchorageError("implants: INVALID_TUPLE_OR_COUNT")

        imp_dicts: List[Dict[str, Any]] = []
        seen_norm: Set[str] = set()
        for idx, imp in enumerate(raw_implants):
            sd = _validate_implant_spec_raw(imp, f"implants[{idx}]")
            nk = _norm_site_key(sd["site_id"])
            if nk in seen_norm:
                raise ZygomaticAnchorageError("implants: DUPLICATE_SITE_ID")
            seen_norm.add(nk)
            imp_dicts.append(sd)

        n_implants = _require_exact_int(raw["n_implants"], "n_implants")
        n_pairs = _require_exact_int(raw["n_pairs"], "n_pairs")
        if n_implants != len(imp_dicts):
            raise ZygomaticAnchorageError("n_implants: MISMATCH")
        exp_n_pairs = (n_implants * (n_implants - 1)) // 2

        mesh_valid = _require_exact_bool(raw["anchorage_bone_mesh_valid"], "anchorage_bone_mesh_valid")
        orb_sup = _require_exact_bool(raw["orbital_floor_supplied"], "orbital_floor_supplied")
        nv_sup = _require_exact_bool(raw["neurovascular_supplied"], "neurovascular_supplied")
        ridge_sup = _require_exact_bool(raw["ridge_crest_supplied"], "ridge_crest_supplied")

        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise ZygomaticAnchorageError("status: INVALID_STATUS")
        passed = _require_exact_bool(raw["passed"], "passed")
        try:
            reasons = _validate_closed_failure_reasons(
                raw["failure_reasons"],
                ZYGOMATIC_QC_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise ZygomaticAnchorageError(str(exc)) from None

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise ZygomaticAnchorageError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise ZygomaticAnchorageError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise ZygomaticAnchorageError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise ZygomaticAnchorageError("review_mode: MUST_BE_DRAFT_AI")
        if raw["requires_doctor_confirmation"] is not True:
            raise ZygomaticAnchorageError("requires_doctor_confirmation: MUST_BE_TRUE")

        raw_per = raw["per_implant"]
        raw_pairs = raw["pairwise"]
        if type(raw_per) is not tuple or type(raw_pairs) is not tuple:
            raise ZygomaticAnchorageError("measurements: MUST_BE_TUPLES")

        if not mesh_valid:
            if len(raw_per) != 0 or len(raw_pairs) != 0 or n_pairs != 0:
                raise ZygomaticAnchorageError("invalid_mesh: MEASUREMENTS_MUST_BE_EMPTY")
            for mkey in (
                "min_apical_bone_engagement_mm",
                "max_apical_cortex_protrusion_mm",
                "min_orbital_floor_clearance_mm",
                "min_neurovascular_clearance_mm",
                "min_inter_zygomatic_clearance_mm",
                "max_palatal_cantilever_mm",
            ):
                if raw[mkey] is not None:
                    raise ZygomaticAnchorageError(f"{mkey}: MUST_BE_NONE_WHEN_MESH_INVALID")
            if reasons != ("MESH_TOPOLOGY_INVALID",) or passed is not False or status != "FAIL":
                raise ZygomaticAnchorageError("invalid_mesh: MUST_FAIL_WITH_MESH_TOPOLOGY_INVALID")
            return

        if len(raw_per) != n_implants:
            raise ZygomaticAnchorageError("per_implant: LENGTH_MISMATCH")
        if n_pairs != exp_n_pairs or len(raw_pairs) != exp_n_pairs:
            raise ZygomaticAnchorageError("pairwise: LENGTH_MISMATCH")

        top_reason_set: Set[str] = set()
        per_dicts: List[Dict[str, Any]] = []
        for idx, (sd, pm) in enumerate(zip(imp_dicts, raw_per)):
            md = _validate_implant_measurement_raw(pm, f"per_implant[{idx}]")
            if md["site_id"] != sd["site_id"] or md["trajectory_mode"] != sd["trajectory_mode"]:
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: SITE_OR_MODE_MISMATCH")
            u_exp = _safe_unit_vec3(sd["axis_coronal_to_apical_lps"], f"implants[{idx}].axis")
            for c_i in range(3):
                if not _float_matches(md["axis_unit_lps"][c_i], u_exp[c_i], rel_tol=1e-9):
                    raise ZygomaticAnchorageError(f"per_implant[{idx}].axis_unit_lps: MISMATCH")
            if (
                not _float_matches(md["length_mm"], sd["length_mm"], rel_tol=1e-12)
                or not _float_matches(md["drill_tip_overextend_mm"], sd["drill_tip_overextend_mm"], rel_tol=1e-12)
                or not _float_matches(md["coronal_diameter_mm"], sd["coronal_diameter_mm"], rel_tol=1e-12)
                or not _float_matches(md["apical_diameter_mm"], sd["apical_diameter_mm"], rel_tol=1e-12)
            ):
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: DIMENSIONS_MISMATCH")

            if orb_sup and md["orbital_floor_clearance_mm"] is None:
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: MISSING_ORBITAL_CLEARANCE")
            if (not orb_sup) and md["orbital_floor_clearance_mm"] is not None:
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: UNEXPECTED_ORBITAL_CLEARANCE")
            if nv_sup and md["neurovascular_clearance_mm"] is None:
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: MISSING_NEUROVASCULAR_CLEARANCE")
            if (not nv_sup) and md["neurovascular_clearance_mm"] is not None:
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: UNEXPECTED_NEUROVASCULAR_CLEARANCE")
            if ridge_sup and md["palatal_cantilever_mm"] is None:
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: MISSING_PALATAL_CANTILEVER")
            if (not ridge_sup) and md["palatal_cantilever_mm"] is not None:
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: UNEXPECTED_PALATAL_CANTILEVER")

            exp_imp_reasons = _derive_implant_reasons(
                has_bone=md["has_bone_intersection"],
                apical_eng=md["apical_bone_engagement_mm"],
                protrusion=md["apical_cortex_protrusion_mm"],
                orb_clr=md["orbital_floor_clearance_mm"],
                orb_col=md["orbital_floor_collision"],
                nv_clr=md["neurovascular_clearance_mm"],
                nv_col=md["neurovascular_collision"],
                pal_cant=md["palatal_cantilever_mm"],
                th=th_d,
            )
            if md["failure_reasons"] != exp_imp_reasons or md["passed"] is not (len(exp_imp_reasons) == 0):
                raise ZygomaticAnchorageError(f"per_implant[{idx}]: VERDICT_CONTRADICTS_METRICS")
            top_reason_set.update(exp_imp_reasons)
            per_dicts.append(md)

        # Independently recompute every Quad-Zygoma pairwise clearance directly from implant specs!
        pair_idx = 0
        min_pair_clr: Optional[float] = None
        for i in range(n_implants):
            for j in range(i + 1, n_implants):
                pd = _validate_pair_measurement_raw(raw_pairs[pair_idx], f"pairwise[{pair_idx}]")
                if pd["site_a"] != imp_dicts[i]["site_id"] or pd["site_b"] != imp_dicts[j]["site_id"]:
                    raise ZygomaticAnchorageError(f"pairwise[{pair_idx}]: SITE_PAIR_MISMATCH")
                exp_clr, exp_col = _implant_pair_clearance_from_dicts(imp_dicts[i], imp_dicts[j])
                if pd["collision"] is not exp_col or not _float_matches(pd["min_clearance_mm"], exp_clr, rel_tol=1e-9):
                    raise ZygomaticAnchorageError(f"pairwise[{pair_idx}]: CLEARANCE_MISMATCH_RECOMPUTED")
                if min_pair_clr is None or exp_clr < min_pair_clr:
                    min_pair_clr = exp_clr
                if exp_col or (
                    exp_clr
                    < th_d["min_inter_zygomatic_clearance_mm"] - _boundary_tol(th_d["min_inter_zygomatic_clearance_mm"])
                ):
                    top_reason_set.add("INTER_ZYGOMATIC_COLLISION")
                pair_idx += 1

        exp_min_ap = min(md["apical_bone_engagement_mm"] for md in per_dicts)
        exp_max_pr = max(md["apical_cortex_protrusion_mm"] for md in per_dicts)
        exp_min_orb = min(md["orbital_floor_clearance_mm"] for md in per_dicts) if orb_sup else None
        exp_min_nv = min(md["neurovascular_clearance_mm"] for md in per_dicts) if nv_sup else None
        exp_max_pal = max(md["palatal_cantilever_mm"] for md in per_dicts) if ridge_sup else None

        agg_expected: Dict[str, Optional[float]] = {
            "min_apical_bone_engagement_mm": exp_min_ap,
            "max_apical_cortex_protrusion_mm": exp_max_pr,
            "min_orbital_floor_clearance_mm": exp_min_orb,
            "min_neurovascular_clearance_mm": exp_min_nv,
            "min_inter_zygomatic_clearance_mm": min_pair_clr,
            "max_palatal_cantilever_mm": exp_max_pal,
        }
        for mkey, exp_val in agg_expected.items():
            act_val = raw[mkey]
            if exp_val is None:
                if act_val is not None:
                    raise ZygomaticAnchorageError(f"{mkey}: MUST_BE_NONE")
            else:
                af = _require_exact_float(act_val, mkey, max_abs=_MAX_COORD_MM)
                if not _float_matches(af, exp_val, rel_tol=1e-12):
                    raise ZygomaticAnchorageError(f"{mkey}: AGGREGATE_MISMATCH")

        exp_top_reasons = tuple(r for r in ZYGOMATIC_QC_FAILURE_REASONS if r in top_reason_set)
        exp_passed = len(exp_top_reasons) == 0
        exp_status = "PASS" if exp_passed else "FAIL"
        if reasons != exp_top_reasons or passed is not exp_passed or status != exp_status:
            raise ZygomaticAnchorageError("verdict: STATUS_OR_REASONS_CONTRADICT_METRICS")


_IMPLANT_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticImplantSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticAnchorageThresholds))
_IMPLANT_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticImplantMeasurement))
_PAIR_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticPairMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticAnchorageQC))


def _derive_implant_reasons(
    *,
    has_bone: bool,
    apical_eng: float,
    protrusion: float,
    orb_clr: Optional[float],
    orb_col: bool,
    nv_clr: Optional[float],
    nv_col: bool,
    pal_cant: Optional[float],
    th: Dict[str, Any],
) -> Tuple[str, ...]:
    found: Set[str] = set()
    if not has_bone:
        found.add("NO_ANCHORAGE_BONE_INTERSECTION")
    if apical_eng < th["min_apical_bone_engagement_mm"] - _boundary_tol(th["min_apical_bone_engagement_mm"]):
        found.add("APICAL_ANCHORAGE_INSUFFICIENT")
    if orb_clr is not None and (
        orb_col
        or orb_clr < th["min_orbital_floor_clearance_mm"] - _boundary_tol(th["min_orbital_floor_clearance_mm"])
    ):
        found.add("ORBITAL_FLOOR_CLEARANCE_VIOLATION")
    if nv_clr is not None and (
        nv_col
        or nv_clr < th["min_neurovascular_clearance_mm"] - _boundary_tol(th["min_neurovascular_clearance_mm"])
    ):
        found.add("NEUROVASCULAR_CORRIDOR_VIOLATION")
    if protrusion > th["max_apical_protrusion_past_cortex_mm"] + _boundary_tol(
        th["max_apical_protrusion_past_cortex_mm"]
    ):
        found.add("EXCESSIVE_APICAL_CORTEX_PROTRUSION")
    if pal_cant is not None and (
        pal_cant > th["max_coronal_palatal_cantilever_mm"] + _boundary_tol(th["max_coronal_palatal_cantilever_mm"])
    ):
        found.add("PALATAL_CANTILEVER_EXCEEDED")
    return tuple(r for r in ZYGOMATIC_QC_FAILURE_REASONS if r in found)


# =============================================================================
# Mesh Input Coercion, SE(3)-Invariant Vertex Welding & Topology Validation
# =============================================================================


def _coerce_mesh_arrays(
    vertices_lps: Any,
    faces: Any,
    label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if vertices_lps is None or isinstance(
        vertices_lps, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise ZygomaticAnchorageError(f"{label}_vertices_lps: INVALID_CONTAINER")
    if faces is None or isinstance(faces, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise ZygomaticAnchorageError(f"{label}_faces: INVALID_CONTAINER")

    if type(vertices_lps) is np.ndarray:
        raw_v = vertices_lps
        if raw_v.ndim != 2 or raw_v.shape[1] != 3 or raw_v.shape[0] < 3:
            raise ZygomaticAnchorageError(f"{label}_vertices_lps: INVALID_SHAPE")
        if raw_v.dtype == bool or raw_v.dtype.kind == "b":
            raise ZygomaticAnchorageError(f"{label}_vertices_lps: BOOL_DTYPE_FORBIDDEN")
        if raw_v.dtype == object:
            flat_v = [_coerce_finite_float(x, f"{label}_vertices_lps", max_abs=_MAX_COORD_MM) for x in raw_v.ravel()]
            V = np.asarray(flat_v, dtype=np.float64).reshape(raw_v.shape)
        elif raw_v.dtype.kind in "iuf":
            with np.errstate(over="ignore", invalid="ignore"):
                V = np.asarray(raw_v, dtype=np.float64)
        else:
            raise ZygomaticAnchorageError(f"{label}_vertices_lps: INVALID_DTYPE")
    elif type(vertices_lps) in (list, tuple):
        if len(vertices_lps) < 3:
            raise ZygomaticAnchorageError(f"{label}_vertices_lps: INVALID_SHAPE")
        v_rows = [
            _coerce_vec3(row, f"{label}_vertices_lps[{i}]", max_abs=_MAX_COORD_MM)
            for i, row in enumerate(vertices_lps)
        ]
        V = np.asarray(v_rows, dtype=np.float64)
    else:
        raise ZygomaticAnchorageError(f"{label}_vertices_lps: INVALID_CONTAINER")

    if not np.all(np.isfinite(V)) or float(np.max(np.abs(V))) > _MAX_COORD_MM:
        raise ZygomaticAnchorageError(f"{label}_vertices_lps: NON_FINITE_OR_OUT_OF_RANGE")

    n_v = int(V.shape[0])

    if type(faces) is np.ndarray:
        raw_f = faces
        if raw_f.ndim != 2 or raw_f.shape[1] != 3 or raw_f.shape[0] < 1:
            raise ZygomaticAnchorageError(f"{label}_faces: INVALID_SHAPE")
        if raw_f.dtype == bool or raw_f.dtype.kind == "b":
            raise ZygomaticAnchorageError(f"{label}_faces: BOOL_DTYPE_FORBIDDEN")
        if raw_f.dtype == object:
            flat_f: List[int] = []
            for x in raw_f.ravel():
                if type(x) is bool or type(x) is np.bool_ or type(x) not in _ALLOWED_INT_SCALAR_TYPES:
                    raise ZygomaticAnchorageError(f"{label}_faces: INVALID_INDEX_TYPE")
                iv = int(x)
                if iv < 0 or iv >= n_v:
                    raise ZygomaticAnchorageError(f"{label}_faces: INDEX_OUT_OF_RANGE")
                flat_f.append(iv)
            try:
                F = np.asarray(flat_f, dtype=np.int64).reshape(raw_f.shape)
            except (OverflowError, TypeError, ValueError):
                raise ZygomaticAnchorageError(f"{label}_faces: INDEX_OVERFLOW") from None
        elif raw_f.dtype.kind in "iu":
            if int(np.min(raw_f)) < 0 or int(np.max(raw_f)) >= n_v:
                raise ZygomaticAnchorageError(f"{label}_faces: INDEX_OUT_OF_RANGE")
            try:
                F = np.asarray(raw_f, dtype=np.int64)
            except (OverflowError, TypeError, ValueError):
                raise ZygomaticAnchorageError(f"{label}_faces: INDEX_OVERFLOW") from None
        else:
            raise ZygomaticAnchorageError(f"{label}_faces: INVALID_DTYPE")
    elif type(faces) in (list, tuple):
        if len(faces) < 1:
            raise ZygomaticAnchorageError(f"{label}_faces: INVALID_SHAPE")
        f_rows: List[Tuple[int, int, int]] = []
        for fi, row in enumerate(faces):
            if type(row) not in (list, tuple) or len(row) != 3:
                raise ZygomaticAnchorageError(f"{label}_faces[{fi}]: INVALID_FACE_CONTAINER")
            idxs: List[int] = []
            for item in row:
                if type(item) is bool or type(item) is np.bool_ or type(item) not in _ALLOWED_INT_SCALAR_TYPES:
                    raise ZygomaticAnchorageError(f"{label}_faces[{fi}]: INVALID_INDEX_TYPE")
                iv = int(item)
                if iv < 0 or iv >= n_v:
                    raise ZygomaticAnchorageError(f"{label}_faces[{fi}]: INDEX_OUT_OF_RANGE")
                idxs.append(iv)
            f_rows.append((idxs[0], idxs[1], idxs[2]))
        try:
            F = np.asarray(f_rows, dtype=np.int64)
        except (OverflowError, TypeError, ValueError):
            raise ZygomaticAnchorageError(f"{label}_faces: INDEX_OVERFLOW") from None
    else:
        raise ZygomaticAnchorageError(f"{label}_faces: INVALID_CONTAINER")

    if int(np.min(F)) < 0 or int(np.max(F)) >= n_v:
        raise ZygomaticAnchorageError(f"{label}_faces: INDEX_OUT_OF_RANGE")
    if np.any((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])):
        raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: REPEATED_VERTEX_INDEX")
    return V, F


def _weld_coincident_vertices(
    V: np.ndarray,
    F: np.ndarray,
    *,
    tol_mm: float = _WELD_TOL_MM,
) -> Tuple[np.ndarray, np.ndarray]:
    """SE(3)-invariant Euclidean vertex welding via recentered cKDTree + Union-Find."""
    used = np.unique(F)
    V_sub = V[used]
    F_sub = np.searchsorted(used, F)
    n = int(len(V_sub))
    if n <= 1:
        return V_sub.copy(), F_sub.copy()

    origin = _two_pass_mean(V_sub)
    Vc = V_sub - origin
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
    # Two-pass cluster mean relative to origin for SE(3) 1000 mm accuracy.
    sums = np.zeros((n_new, 3), dtype=np.float64)
    np.add.at(sums, inv, Vc)
    V_welded = origin + (sums / counts[:, None])
    F_welded = inv[F_sub].astype(np.int64)
    return V_welded, F_welded


def _validate_and_weld_mesh(
    vertices_lps: Any,
    faces: Any,
    *,
    label: str,
    require_closed: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coerce, weld coincident vertices, and enforce manifold/orientation/volume/self-int checks.

    Returns ``(V_welded, F_welded, is_closed_face)``.
    """
    V_raw, F_raw = _coerce_mesh_arrays(vertices_lps, faces, label)
    V, F = _weld_coincident_vertices(V_raw, F_raw, tol_mm=_WELD_TOL_MM)
    n_v = int(V.shape[0])
    n_f = int(F.shape[0])

    if np.any((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])):
        raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: DEGENERATE_FACE_AFTER_WELD")

    v_origin = _two_pass_mean(V)
    with np.errstate(over="ignore", invalid="ignore"):
        Vc = V - v_origin
        e1 = Vc[F[:, 1]] - Vc[F[:, 0]]
        e2 = Vc[F[:, 2]] - Vc[F[:, 0]]
        cr = np.cross(e1, e2)
        twice_area = np.linalg.norm(cr, axis=1)
    if not np.all(np.isfinite(twice_area)) or np.any(twice_area <= 2.0 * _DEGEN_AREA_TOL):
        raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: DEGENERATE_TRIANGLE")

    # Directed half-edge & undirected edge manifold checks on welded topology.
    dir_edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    undir_edges = np.sort(dir_edges, axis=1)
    face_ids_all = np.tile(np.arange(n_f, dtype=np.int64), 3)

    if n_v <= 3_000_000_000:
        dir_keys = dir_edges[:, 0] * n_v + dir_edges[:, 1]
        s_dir = np.sort(dir_keys)
        if len(s_dir) > 1 and np.any(s_dir[1:] == s_dir[:-1]):
            raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: INCONSISTENT_ORIENTATION")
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
            raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: INCONSISTENT_ORIENTATION")
        order = np.lexsort((undir_edges[:, 1], undir_edges[:, 0]))
        s_u = undir_edges[order]
        diff_mask = np.empty(len(s_u), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = (s_u[1:, 0] != s_u[:-1, 0]) | (s_u[1:, 1] != s_u[:-1, 1])

    run_starts = np.flatnonzero(diff_mask)
    run_counts = np.diff(np.append(run_starts, len(order)))
    if np.any(run_counts > 2):
        raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: NON_MANIFOLD_EDGE")

    bnd_runs = run_counts == 1
    if require_closed and np.any(bnd_runs):
        raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: OPEN_MESH_FORBIDDEN")

    sorted_fids = face_ids_all[order]
    has_boundary_face = np.zeros(n_f, dtype=bool)
    if np.any(bnd_runs):
        has_boundary_face[sorted_fids[run_starts[bnd_runs]]] = True

    is_closed_face = np.zeros(n_f, dtype=bool)
    cnt2_starts = run_starts[run_counts == 2]
    if len(cnt2_starts) > 0:
        fa = sorted_fids[cnt2_starts]
        fb = sorted_fids[cnt2_starts + 1]
        rows = np.concatenate([fa, fb])
        cols = np.concatenate([fb, fa])
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
        n_comp, comp_labels = connected_components(adj, directed=False)
        for cid in range(int(n_comp)):
            c_mask = comp_labels == cid
            if np.any(has_boundary_face[c_mask]):
                if require_closed:
                    raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: OPEN_COMPONENT")
                continue
            cf = F[c_mask]
            if len(cf) < 4:
                raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: DEGENERATE_CLOSED_COMPONENT")
            c_vidx = np.unique(cf)
            c_origin = _two_pass_mean(Vc[c_vidx])
            with np.errstate(over="ignore", invalid="ignore"):
                a_c = Vc[cf[:, 0]] - c_origin
                b_c = Vc[cf[:, 1]] - c_origin
                c_c = Vc[cf[:, 2]] - c_origin
                vol_terms = np.einsum("ij,ij->i", a_c, np.cross(b_c, c_c))
            signed_vol = _safe_fsum(vol_terms, f"{label}_signed_volume") / 6.0
            if not math.isfinite(signed_vol) or signed_vol <= 0.0:
                raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: INVERTED_OR_ZERO_VOLUME")
            is_closed_face[c_mask] = True
    elif require_closed:
        raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: NO_CLOSED_COMPONENT")

    # Reject self-intersections on the welded mesh (catches folded corners & piercing sheets).
    try:
        n_hits, _ = self_intersections(Vc, F, backend="numpy", check_patch=True)
    except ValueError:
        raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: SELF_INT_CHECK_FAILED") from None
    if int(n_hits) > 0:
        raise ZygomaticAnchorageError(f"{label}: MESH_TOPOLOGY_INVALID: SELF_INTERSECTING_MESH")

    return V, F, is_closed_face


# =============================================================================
# Exact Continuous 3D Frustum, Slab-Slicer, Winding, Triangle & Pair Geometry
# =============================================================================


def _solid_angle_winding_number(point: np.ndarray, tri: np.ndarray) -> float:
    """Exact Van Oosterom-Strackee generalized 4*pi solid-angle winding number."""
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


def _frustum_sd_points(
    pts: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
) -> np.ndarray:
    """Exact signed distance from centered 3D points ``pts`` to right circular frustum [0, L*u]."""
    t = pts @ u
    perp = pts - t[:, None] * u
    rho = np.linalg.norm(perp, axis=1)
    d0 = np.hypot(np.maximum(0.0, rho - r0), t)
    d2 = np.hypot(np.maximum(0.0, rho - r1), t - length_mm)
    dr = r1 - r0
    scale = max(abs(dr), length_mm)
    sdr = dr / scale
    sL = length_mm / scale
    seg_l2 = sdr * sdr + sL * sL
    num = (rho - r0) * sdr + t * sL
    den = scale * seg_l2
    mid = (num > 0.0) & (num < den)
    s = np.where(num <= 0.0, 0.0, np.where(num >= den, 1.0, np.divide(num, den, out=np.zeros_like(num), where=mid)))
    d1 = np.hypot(rho - (r0 + s * dr), t - s * length_mm)
    dist = np.minimum(np.minimum(d0, d1), d2)
    in_z = (t > 0.0) & (t < length_mm)
    t_frac = np.divide(t, length_mm, out=np.zeros_like(t), where=in_z)
    r_at_t = r0 + dr * t_frac
    inside = in_z & (rho < r_at_t)
    return np.where(inside, -dist, dist)


def _frustum_sd_single(
    pt: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
) -> float:
    t = float(pt[0] * u[0] + pt[1] * u[1] + pt[2] * u[2])
    px = float(pt[0]) - t * float(u[0])
    py = float(pt[1]) - t * float(u[1])
    pz = float(pt[2]) - t * float(u[2])
    rho = math.hypot(px, py, pz)
    d0 = math.hypot(max(0.0, rho - r0), t)
    d2 = math.hypot(max(0.0, rho - r1), t - length_mm)
    dr = r1 - r0
    scale = max(abs(dr), length_mm)
    sdr = dr / scale
    sL = length_mm / scale
    seg_l2 = sdr * sdr + sL * sL
    num = (rho - r0) * sdr + t * sL
    den = scale * seg_l2
    if num <= 0.0:
        s = 0.0
    elif num >= den:
        s = 1.0
    else:
        s = num / den
    d1 = math.hypot(rho - (r0 + s * dr), t - s * length_mm)
    dist = min(d0, d1, d2)
    if 0.0 < t < length_mm and rho < r0 + dr * (t / length_mm):
        return -dist
    return dist


def _project_point_onto_frustum(
    pt: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
) -> np.ndarray:
    """Exact closest-point projection of centered 3D point ``pt`` onto frustum [0, L*u]."""
    t = float(np.dot(pt, u))
    perp = pt - t * u
    perp = perp - float(np.dot(perp, u)) * u
    rho = float(np.linalg.norm(perp))
    dr = r1 - r0
    scale = max(abs(dr), length_mm)
    sdr = dr / scale
    sL = length_mm / scale
    signed_lat = (rho - r0) * sL - t * sdr
    if 0.0 <= t <= length_mm and signed_lat <= 0.0:
        return pt.copy()
    if rho > 0.0:
        q = perp / rho
        q = q - float(np.dot(q, u)) * u
        qn = float(np.linalg.norm(q))
        q = (q / qn) if qn > 0.5 else np.zeros(3, dtype=np.float64)
    else:
        q = np.zeros(3, dtype=np.float64)

    # Exact KKT closed form for right circular cylinder (zero hypot tie-loss)
    if dr == 0.0:
        best_t = 0.0 if t < 0.0 else (length_mm if t > length_mm else t)
        best_r = rho if rho < r0 else r0
        return best_t * u + best_r * q

    # Exact KKT check for interior of lateral slant segment (avoids hypot(1e-4, 1e-13) == 1e-4 tie-loss)
    seg_l2 = sdr * sdr + sL * sL
    num = (rho - r0) * sdr + t * sL
    den = scale * seg_l2
    if 0.0 < num < den and signed_lat >= 0.0:
        s = num / den
        return (s * length_mm) * u + (r0 + s * dr) * q

    # Candidate 1: bottom disk t = 0
    r_c0 = min(rho, r0)
    best_d = math.hypot(rho - r_c0, t)
    best_t, best_r = 0.0, r_c0

    # Candidate 2: top disk t = length_mm
    r_c2 = min(rho, r1)
    d2 = math.hypot(rho - r_c2, t - length_mm)
    if d2 < best_d:
        best_d = d2
        best_t, best_r = length_mm, r_c2

    # Candidate 3: lateral slant segment endpoints
    s = 0.0 if num <= 0.0 else (1.0 if num >= den else num / den)
    r_c1 = r0 + s * dr
    t_c1 = s * length_mm
    d1 = math.hypot(rho - r_c1, t - t_c1)
    if d1 < best_d:
        best_t, best_r = t_c1, r_c1

    return best_t * u + best_r * q


def _frustum_support_local(
    d: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
) -> np.ndarray:
    c1 = u * length_mm
    dn = float(np.linalg.norm(d))
    if dn == 0.0:
        return np.zeros(3, dtype=np.float64)
    du = float(np.dot(d, u))
    dp = d - du * u
    dp = dp - float(np.dot(dp, u)) * u
    dp = dp - float(np.dot(dp, u)) * u
    npp = float(np.linalg.norm(dp))
    if npp <= 1e-12 * dn:
        return c1 if du > 0.0 else np.zeros(3, dtype=np.float64)
    q = dp / npp
    q = q - float(np.dot(q, u)) * u
    qn = float(np.linalg.norm(q))
    if qn <= 0.5:
        return c1 if du > 0.0 else np.zeros(3, dtype=np.float64)
    q = q / qn
    if length_mm * du + (r1 - r0) * float(np.dot(q, d)) <= 0.0:
        return r0 * q
    return c1 + r1 * q


def _frustum_support_val(
    d: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
) -> float:
    """Exact analytical support value max_{x in F} dot(x, d) immune to 1/npp amplification."""
    du = float(np.dot(d, u))
    dp = d - du * u
    dp = dp - float(np.dot(dp, u)) * u
    dp = dp - float(np.dot(dp, u)) * u
    npp = float(np.linalg.norm(dp))
    v0 = r0 * npp
    v1 = length_mm * du + r1 * npp
    return v0 if v0 >= v1 else v1


def _solve_linear_le_zero(a: float, b: float, lo: float, hi: float) -> Optional[Tuple[float, float]]:
    """Return sub-interval [u, v] of [lo, hi] where a*x + b <= 0, or None if empty."""
    if lo > hi:
        return None
    max_x = max(1.0, abs(lo), abs(hi))
    scale = max(abs(a) * max_x, abs(b))
    if scale == 0.0:
        return (lo, hi)
    if abs(a) * max_x <= 1e-15 * scale:
        return (lo, hi) if b <= 0.0 else None
    root = -b / a
    if a > 0.0:
        v = min(hi, root)
        return (lo, v) if lo <= v else None
    u = max(lo, root)
    return (u, hi) if u <= hi else None


def _solve_quadratic_le_zero(
    a: float,
    b: float,
    c: float,
    lo: float,
    hi: float,
) -> List[Tuple[float, float]]:
    """Exact closed-form solution of a*x^2 + b*x + c <= 0 restricted to [lo, hi] via Citardauq formula."""
    if lo > hi:
        return []
    coeff_scale = max(abs(a), abs(b), abs(c))
    if coeff_scale == 0.0:
        return [(lo, hi)]
    a /= coeff_scale
    b /= coeff_scale
    c /= coeff_scale
    if a == 0.0:
        iv = _solve_linear_le_zero(b, c, lo, hi)
        return [iv] if iv is not None else []
    max_x = max(1.0, abs(lo), abs(hi))
    if max_x <= 1e150 and abs(a) * max_x * max_x <= 1e-15 * max(abs(b) * max_x, abs(c)):
        iv = _solve_linear_le_zero(b, c, lo, hi)
        return [iv] if iv is not None else []
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return [(lo, hi)] if a < 0.0 else []
    sd = math.sqrt(disc)
    if b == 0.0:
        r_abs = 0.5 * sd / abs(a)
        r1, r2 = -r_abs, r_abs
    else:
        q = -0.5 * (b + math.copysign(sd, b))
        if q == 0.0:
            r1 = r2 = -0.5 * b / a
        else:
            r1 = q / a
            r2 = c / q
    if r1 > r2:
        r1, r2 = r2, r1
    if a > 0.0:
        u = max(lo, r1)
        v = min(hi, r2)
        return [(u, v)] if u <= v else []
    # a < 0: <= 0 outside (r1, r2)
    out: List[Tuple[float, float]] = []
    if lo <= r1:
        out.append((lo, min(hi, r1)))
    if hi >= r2:
        out.append((max(lo, r2), hi))
    return out


def _merge_intervals(intervals: List[Tuple[float, float]], eps: float = 1e-12) -> List[Tuple[float, float]]:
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


def _subtract_intervals(
    base: List[Tuple[float, float]],
    removed: List[Tuple[float, float]],
    eps: float = 1e-12,
) -> List[Tuple[float, float]]:
    if not base:
        return []
    rem = _merge_intervals(removed, eps=eps)
    if not rem:
        return list(base)
    out: List[Tuple[float, float]] = []
    for a, b in base:
        cur = a
        for ra, rb in rem:
            if rb <= cur + eps:
                continue
            if ra >= b - eps:
                break
            if ra > cur + eps:
                out.append((cur, ra))
            if rb > cur:
                cur = rb
            if cur >= b - eps:
                break
        if b > cur + eps:
            out.append((cur, b))
    return out


def _point_in_or_hits_disk_2d(
    a2: Tuple[float, float],
    b2: Tuple[float, float],
    c2: Tuple[float, float],
    radius: float,
) -> bool:
    """Return True iff 2D triangle (a2, b2, c2) intersects closed disk B(0, radius)."""
    r2 = radius * radius
    if (
        a2[0] * a2[0] + a2[1] * a2[1] <= r2
        or b2[0] * b2[0] + b2[1] * b2[1] <= r2
        or c2[0] * c2[0] + c2[1] * c2[1] <= r2
    ):
        return True
    # Check if origin is inside 2D triangle
    c1 = a2[0] * b2[1] - a2[1] * b2[0]
    c2v = b2[0] * c2[1] - b2[1] * c2[0]
    c3 = c2[0] * a2[1] - c2[1] * a2[0]
    if (c1 >= 0.0 and c2v >= 0.0 and c3 >= 0.0) or (c1 <= 0.0 and c2v <= 0.0 and c3 <= 0.0):
        return True
    # Distance from origin to each of the 3 edges
    for p, q in ((a2, b2), (b2, c2), (c2, a2)):
        dx = q[0] - p[0]
        dy = q[1] - p[1]
        den = dx * dx + dy * dy
        if den > 0.0:
            s = -(p[0] * dx + p[1] * dy) / den
            if s < 0.0:
                s = 0.0
            elif s > 1.0:
                s = 1.0
            fx = p[0] + s * dx
            fy = p[1] + s * dy
            if fx * fx + fy * fy <= r2:
                return True
    return False


def _triangle_frustum_axial_penetration_intervals(
    tri_local: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    *,
    include_point_contacts: bool,
) -> List[Tuple[float, float]]:
    """Exact closed-form axial intervals t in [0, L] where triangle intersects frustum disk B(0, r(t)).

    Reparameterizes each axial slab over dimensionless ``s in [0, 1]`` so edge displacements
    never divide by small ``dt_slab``, and extracts the horizontal slice basis directly from
    the mid-height cross-section segment to avoid ``1/n_perp`` blow-up on near-horizontal faces.
    """
    t_vals = tri_local @ u
    if float(np.max(t_vals)) < -1e-12 or float(np.min(t_vals)) > length_mm + 1e-12:
        return []

    x_vals = tri_local @ e1
    y_vals = tri_local @ e2
    ord_idx = np.argsort(t_vals)
    iA, iB, iC = int(ord_idx[0]), int(ord_idx[1]), int(ord_idx[2])
    A = (float(x_vals[iA]), float(y_vals[iA]), float(t_vals[iA]))
    B = (float(x_vals[iB]), float(y_vals[iB]), float(t_vals[iB]))
    C = (float(x_vals[iC]), float(y_vals[iC]), float(t_vals[iC]))

    dr_total = r1 - r0

    # Triangle plane degeneracy check in local (e1, e2, u) frame
    abx, aby, abz = B[0] - A[0], B[1] - A[1], B[2] - A[2]
    acx, acy, acz = C[0] - A[0], C[1] - A[1], C[2] - A[2]
    nx = aby * acz - abz * acy
    ny = abz * acx - abx * acz
    nz = abx * acy - aby * acx
    if math.hypot(nx, ny, nz) <= 1e-15:
        return []

    t_span = C[2] - A[2]
    # Horizontal or near-horizontal triangle
    if t_span <= 1e-12:
        if not include_point_contacts:
            return []
        if A[2] <= length_mm + _CONTACT_TOL_MM and C[2] >= -_CONTACT_TOL_MM:
            t_mid = min(max(0.5 * (A[2] + C[2]), 0.0), length_mm)
            r_mid = r0 + dr_total * (t_mid / length_mm)
            if _point_in_or_hits_disk_2d((A[0], A[1]), (B[0], B[1]), (C[0], C[1]), r_mid):
                return [(t_mid, t_mid)]
        return []

    # Well-conditioned horizontal slice direction at t = B[2], independent of t_span
    frac_b = (B[2] - A[2]) / t_span
    m_x = A[0] + frac_b * (C[0] - A[0])
    m_y = A[1] + frac_b * (C[1] - A[1])
    seg_x = m_x - B[0]
    seg_y = m_y - B[1]
    seg_len = math.hypot(seg_x, seg_y)
    if seg_len <= 1e-15:
        return []
    tx_hat = seg_x / seg_len
    ty_hat = seg_y / seg_len
    nh_x = -ty_hat
    nh_y = tx_hat

    out: List[Tuple[float, float]] = []

    def _edge_at(p: Tuple[float, float, float], q: Tuple[float, float, float], t_val: float) -> Tuple[float, float]:
        if t_val <= p[2]:
            return (p[0], p[1])
        if t_val >= q[2]:
            return (q[0], q[1])
        dt = q[2] - p[2]
        if dt <= 0.0:
            return (p[0], p[1])
        frac = (t_val - p[2]) / dt
        return (p[0] + frac * (q[0] - p[0]), p[1] + frac * (q[1] - p[1]))

    slabs = (
        (A[2], B[2], A, B, A, C),
        (B[2], C[2], B, C, A, C),
    )
    for s_lo, s_hi, p1_a, p1_b, p2_a, p2_b in slabs:
        if s_hi <= s_lo:
            continue
        t1 = max(s_lo, 0.0)
        t2 = min(s_hi, length_mm)
        if t2 < t1:
            continue
        dt_slab = t2 - t1
        if (not include_point_contacts) and (dt_slab <= 1e-14):
            continue

        # Dimensionless parameterization s in [0, 1]: t(s) = t1 + s * dt_slab
        r_start = r0 + dr_total * (t1 / length_mm)
        r_end = r0 + dr_total * (t2 / length_mm)
        dr_slab = r_end - r_start

        p1_0 = _edge_at(p1_a, p1_b, t1)
        p1_end = _edge_at(p1_a, p1_b, t2)
        d1x = p1_end[0] - p1_0[0]
        d1y = p1_end[1] - p1_0[1]

        p2_0 = _edge_at(p2_a, p2_b, t1)
        p2_end = _edge_at(p2_a, p2_b, t2)
        d2x = p2_end[0] - p2_0[0]
        d2y = p2_end[1] - p2_0[1]

        # 1. Endpoint 1 inside disk B(0, r(s)) for s in [0, 1]
        qa1 = d1x * d1x + d1y * d1y - dr_slab * dr_slab
        qb1 = 2.0 * (p1_0[0] * d1x + p1_0[1] * d1y - r_start * dr_slab)
        qc1 = p1_0[0] * p1_0[0] + p1_0[1] * p1_0[1] - r_start * r_start
        for u_s, v_s in _solve_quadratic_le_zero(qa1, qb1, qc1, 0.0, 1.0):
            out.append((t1 + u_s * dt_slab, t1 + v_s * dt_slab))

        # 2. Endpoint 2 inside disk B(0, r(s)) for s in [0, 1]
        qa2 = d2x * d2x + d2y * d2y - dr_slab * dr_slab
        qb2 = 2.0 * (p2_0[0] * d2x + p2_0[1] * d2y - r_start * dr_slab)
        qc2 = p2_0[0] * p2_0[0] + p2_0[1] * p2_0[1] - r_start * r_start
        for u_s, v_s in _solve_quadratic_le_zero(qa2, qb2, qc2, 0.0, 1.0):
            out.append((t1 + u_s * dt_slab, t1 + v_s * dt_slab))

        # 3. Segment interior intersects disk: |delta(s)| <= r(s) AND s1(s), s2(s) opposite signs
        delta_0 = 0.5 * (nh_x * (p1_0[0] + p2_0[0]) + nh_y * (p1_0[1] + p2_0[1]))
        delta_end = 0.5 * (nh_x * (p1_end[0] + p2_end[0]) + nh_y * (p1_end[1] + p2_end[1]))
        delta_1 = delta_end - delta_0
        iv_d1 = _solve_linear_le_zero(delta_1 - dr_slab, delta_0 - r_start, 0.0, 1.0)
        if iv_d1 is not None:
            iv_d = _solve_linear_le_zero(-delta_1 - dr_slab, -delta_0 - r_start, iv_d1[0], iv_d1[1])
            if iv_d is not None:
                s1_0 = p1_0[0] * tx_hat + p1_0[1] * ty_hat
                s1_1 = d1x * tx_hat + d1y * ty_hat
                s2_0 = p2_0[0] * tx_hat + p2_0[1] * ty_hat
                s2_1 = d2x * tx_hat + d2y * ty_hat

                # Case 3a: s1 <= 0 and s2 >= 0
                c3a = _solve_linear_le_zero(s1_1, s1_0, iv_d[0], iv_d[1])
                if c3a is not None:
                    c3a = _solve_linear_le_zero(-s2_1, -s2_0, c3a[0], c3a[1])
                    if c3a is not None:
                        out.append((t1 + c3a[0] * dt_slab, t1 + c3a[1] * dt_slab))

                # Case 3b: s2 <= 0 and s1 >= 0
                c3b = _solve_linear_le_zero(s2_1, s2_0, iv_d[0], iv_d[1])
                if c3b is not None:
                    c3b = _solve_linear_le_zero(-s1_1, -s1_0, c3b[0], c3b[1])
                    if c3b is not None:
                        out.append((t1 + c3b[0] * dt_slab, t1 + c3b[1] * dt_slab))

    if include_point_contacts:
        return out
    return _merge_intervals(out)


def _closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact closest point on 3D triangle (a, b, c) to point p (cancellation-free on skinny triangles)."""
    ab = b - a
    ac = c - a
    bc = c - b
    n = np.cross(ab, ac)
    n2 = float(np.dot(n, n))
    max_e2 = max(
        float(np.dot(ab, ab)),
        float(np.dot(ac, ac)),
        float(np.dot(bc, bc)),
    )
    if n2 > 1e-30 * max(1.0, max_e2 * max_e2):
        p_plane = p - (float(np.dot(p - a, n)) / n2) * n
        u_a = float(np.dot(np.cross(bc, p_plane - b), n))
        u_b = float(np.dot(np.cross(a - c, p_plane - c), n))
        u_c = float(np.dot(np.cross(ab, p_plane - a), n))
        if u_a >= 0.0 and u_b >= 0.0 and u_c >= 0.0:
            w_sum = u_a + u_b + u_c
            if w_sum > 0.0:
                inv_w = 1.0 / w_sum
                return (u_a * inv_w) * a + (u_b * inv_w) * b + (u_c * inv_w) * c
    best_pt = a
    best_d2 = float("inf")
    for p0, p1 in ((a, b), (b, c), (c, a)):
        seg = p1 - p0
        den = float(np.dot(seg, seg))
        if den <= 0.0:
            cand = p0
        else:
            t = float(np.dot(p - p0, seg)) / den
            if t <= 0.0:
                cand = p0
            elif t >= 1.0:
                cand = p1
            else:
                cand = (1.0 - t) * p0 + t * p1
        diff = p - cand
        d2 = float(np.dot(diff, diff))
        if d2 < best_d2:
            best_d2 = d2
            best_pt = cand
    return best_pt


def _brent_minimize_1d(fn, a: float, b: float, tol: float = 1e-14, max_iter: int = 80) -> float:
    """Pure-Python Brent's 1D minimization on [a, b] for convex unimodal edge distance."""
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


def _exact_frustum_triangle_distance(
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    tri: np.ndarray,
) -> float:
    """Exact < 1e-13 mm distance between separated centered frustum [0, L*u] and triangle ``tri``."""
    a, b, c = tri[0], tri[1], tri[2]
    n_vec = np.cross(b - a, c - a)
    n_norm = float(np.linalg.norm(n_vec))
    best = min(
        _frustum_sd_single(a, u, length_mm, r0, r1),
        _frustum_sd_single(b, u, length_mm, r0, r1),
        _frustum_sd_single(c, u, length_mm, r0, r1),
    )

    # Interior triangle candidate projections from cap centers and frustum normal-support rims
    probes: List[np.ndarray] = [np.zeros(3, dtype=np.float64), length_mm * u]
    if n_norm > 1e-15:
        n_hat = n_vec / n_norm
        dp = n_hat - float(np.dot(n_hat, u)) * u
        dp = dp - float(np.dot(dp, u)) * u
        dp = dp - float(np.dot(dp, u)) * u
        npp = float(np.linalg.norm(dp))
        if npp > 1e-12:
            q = dp / npp
            q = q - float(np.dot(q, u)) * u
            qn = float(np.linalg.norm(q))
            if qn > 0.5:
                q = q / qn
                probes.extend(
                    [
                        r0 * q,
                        -r0 * q,
                        length_mm * u + r1 * q,
                        length_mm * u - r1 * q,
                    ]
                )
    for pr in probes:
        cp = _closest_point_on_triangle(pr, a, b, c)
        d_val = _frustum_sd_single(cp, u, length_mm, r0, r1)
        if d_val < best:
            best = d_val

    # Exact 1D convex edge minimization along all 3 triangle edges (100% globally optimal)
    for p0, p1 in ((a, b), (b, c), (c, a)):
        edge = p1 - p0

        def _edge_fn(s: float, _p0: np.ndarray = p0, _edge: np.ndarray = edge) -> float:
            return _frustum_sd_single(_p0 + s * _edge, u, length_mm, r0, r1)

        d_edge = _brent_minimize_1d(_edge_fn, 0.0, 1.0, tol=1e-14)
        if d_edge < best:
            best = d_edge

    return max(0.0, best)


def _verify_triangle_frustum_hit(
    tri: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    hits: List[Tuple[float, float]],
) -> bool:
    """Certify candidate slab hits with an exact primal witness point on ``tri``."""
    a, b, c = tri[0], tri[1], tri[2]
    ta = float(np.dot(a, u))
    tb = float(np.dot(b, u))
    tc = float(np.dot(c, u))
    is_horiz = (max(ta, tb, tc) - min(ta, tb, tc)) <= 1e-12
    edges = ((a, ta, b, tb), (b, tb, c, tc), (c, tc, a, ta))

    for t_lo, t_hi in hits:
        t_probes: List[float] = [min(max(0.5 * (t_lo + t_hi), 0.0), length_mm)]
        if t_hi > t_lo + 1e-15:
            t_probes.append(min(max(t_lo, 0.0), length_mm))
            t_probes.append(min(max(t_hi, 0.0), length_mm))
        for t_val in t_probes:
            axis_pt = t_val * u
            if is_horiz:
                q_hit = _closest_point_on_triangle(axis_pt, a, b, c)
                if _frustum_sd_single(q_hit, u, length_mm, r0, r1) <= _CONTACT_TOL_MM:
                    return True
                continue
            slice_pts: List[np.ndarray] = []
            for p, tp, q, tq in edges:
                if (tp <= t_val <= tq) or (tq <= t_val <= tp):
                    dt = tq - tp
                    if dt == 0.0:
                        slice_pts.append(p)
                        slice_pts.append(q)
                    else:
                        alpha = (t_val - tp) / dt
                        if alpha < 0.0:
                            alpha = 0.0
                        elif alpha > 1.0:
                            alpha = 1.0
                        slice_pts.append((1.0 - alpha) * p + alpha * q)
            if not slice_pts:
                continue
            for sp in slice_pts:
                if _frustum_sd_single(sp, u, length_mm, r0, r1) <= _CONTACT_TOL_MM:
                    return True
            n_sp = len(slice_pts)
            for idx_i in range(n_sp):
                for idx_j in range(idx_i + 1, n_sp):
                    p_s = slice_pts[idx_i]
                    q_s = slice_pts[idx_j]
                    seg = q_s - p_s
                    den = float(np.dot(seg, seg))
                    if den <= 0.0:
                        continue
                    lam = float(np.dot(axis_pt - p_s, seg)) / den
                    if lam < 0.0:
                        lam = 0.0
                    elif lam > 1.0:
                        lam = 1.0
                    q_hit = (1.0 - lam) * p_s + lam * q_s
                    if _frustum_sd_single(q_hit, u, length_mm, r0, r1) <= _CONTACT_TOL_MM:
                        return True
    return _exact_frustum_triangle_distance(u, length_mm, r0, r1, tri) <= _CONTACT_TOL_MM


def _frustum_mesh_clearance(
    origin: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    V: np.ndarray,
    F: np.ndarray,
    is_closed_face: np.ndarray,
) -> Tuple[float, bool]:
    """Exact SE(3)-invariant minimum clearance (and collision flag) from frustum to triangle mesh."""
    w = V - origin
    sd_v = _frustum_sd_points(w, u, length_mm, r0, r1)
    best = float(np.min(sd_v))
    if best <= _CONTACT_TOL_MM:
        return 0.0, True

    tri = w[F]
    e_max = np.maximum(
        np.maximum(
            np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
            np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
        ),
        np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
    )
    tri_min = sd_v[F].min(axis=1)

    # 1. Exact closed-form slab intersection check on every potentially touching triangle,
    #    confirmed by exact primal witness / exact distance <= _CONTACT_TOL_MM.
    e1, e2 = _perp_basis_from_unit(u)
    pen_cand = np.flatnonzero(tri_min - e_max <= 1e-9)
    for f_idx in pen_cand.tolist():
        hits = _triangle_frustum_axial_penetration_intervals(
            tri[f_idx],
            e1,
            e2,
            u,
            length_mm,
            r0,
            r1,
            include_point_contacts=True,
        )
        if hits and _verify_triangle_frustum_hit(tri[f_idx], u, length_mm, r0, r1, hits):
            return 0.0, True

    # 2. If mesh has closed components, check whether frustum center lies inside closed hazard
    if bool(np.any(is_closed_face)):
        tri_closed = tri[is_closed_face]
        mid_pt = 0.5 * length_mm * u
        if abs(_solid_angle_winding_number(mid_pt, tri_closed)) > 0.5:
            return 0.0, True

    # 3. Exact 1-Lipschitz pruned continuous distance over surviving triangles
    cand = np.flatnonzero(tri_min - e_max <= best + 1e-9)
    if len(cand) > 0:
        # Sort by optimistic lower bound so ``best`` drops rapidly and prunes far faces
        lb_order = cand[np.argsort(tri_min[cand] - e_max[cand])]
        for f_idx in lb_order.tolist():
            if float(tri_min[f_idx] - e_max[f_idx]) > best + 1e-9:
                break
            d_tri = _exact_frustum_triangle_distance(u, length_mm, r0, r1, tri[f_idx])
            if d_tri <= _CONTACT_TOL_MM:
                return 0.0, True
            if d_tri < best:
                best = d_tri

    return _clean_zero(max(0.0, best)), False


def _implant_mesh_clearance(
    spec_d: Dict[str, Any],
    V: np.ndarray,
    F: np.ndarray,
    is_closed_face: np.ndarray,
) -> Tuple[float, bool]:
    """Exact clearance from full implant solid (body frustum U apical drill-tip cylinder) to mesh."""
    p0 = np.asarray(spec_d["platform_lps"], dtype=np.float64)
    u = np.asarray(_safe_unit_vec3(spec_d["axis_coronal_to_apical_lps"], "axis"), dtype=np.float64)
    L = float(spec_d["length_mm"])
    r0 = 0.5 * float(spec_d["coronal_diameter_mm"])
    r1 = 0.5 * float(spec_d["apical_diameter_mm"])
    over = float(spec_d["drill_tip_overextend_mm"])

    if over > 0.0 and r0 == r1:
        return _frustum_mesh_clearance(p0, u, L + over, r0, r1, V, F, is_closed_face)

    d_body, col_body = _frustum_mesh_clearance(p0, u, L, r0, r1, V, F, is_closed_face)
    if col_body or over <= 0.0:
        return d_body, col_body

    p_drill = p0 + L * u
    d_drill, col_drill = _frustum_mesh_clearance(p_drill, u, over, r1, r1, V, F, is_closed_face)
    if col_drill:
        return 0.0, True
    return _clean_zero(min(d_body, d_drill)), False


# =============================================================================
# Exact Frustum-to-Frustum Clearance (GJK + Accelerated Alternating Projection)
# =============================================================================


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
    return (1.0 - t) * a + t * b, [0, 1], [1.0 - t, t]


def _cp_triangle_origin(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, List[int], List[float]]:
    ab = b - a
    ac = c - a
    bc = c - b
    n = np.cross(ab, ac)
    n2 = float(np.dot(n, n))
    max_e2 = max(
        float(np.dot(ab, ab)),
        float(np.dot(ac, ac)),
        float(np.dot(bc, bc)),
    )
    if n2 > 1e-30 * max(1.0, max_e2 * max_e2):
        # Project origin orthogonally onto triangle plane first to prevent distance/aspect-ratio cancellation
        p_plane = (float(np.dot(a, n)) / n2) * n
        u_a = float(np.dot(np.cross(bc, p_plane - b), n))
        u_b = float(np.dot(np.cross(a - c, p_plane - c), n))
        u_c = float(np.dot(np.cross(ab, p_plane - a), n))
        if u_a >= 0.0 and u_b >= 0.0 and u_c >= 0.0:
            w_sum = u_a + u_b + u_c
            if w_sum > 0.0:
                inv_w = 1.0 / w_sum
                wa = u_a * inv_w
                wb = u_b * inv_w
                wc = u_c * inv_w
                return wa * a + wb * b + wc * c, [0, 1, 2], [wa, wb, wc]
    best_v: Optional[np.ndarray] = None
    best_vv = float("inf")
    best_keep = [0]
    best_w = [1.0]
    tri_pts = (a, b, c)
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        ve, ke, we = _cp_segment_origin(tri_pts[i0], tri_pts[i1])
        vv = float(np.dot(ve, ve))
        if vv < best_vv:
            best_vv = vv
            best_v = ve
            imap = (i0, i1)
            best_keep = [imap[k] for k in ke]
            best_w = we
    assert best_v is not None
    return best_v, best_keep, best_w


def _cp_tetra_origin(
    pts: List[np.ndarray],
) -> Tuple[Optional[np.ndarray], List[int], List[float]]:
    a, b, c, d = pts[0], pts[1], pts[2], pts[3]
    vol6 = float(np.dot(b - a, np.cross(c - a, d - a)))
    max_edge = max(
        float(np.linalg.norm(b - a)),
        float(np.linalg.norm(c - a)),
        float(np.linalg.norm(d - a)),
        float(np.linalg.norm(c - b)),
        float(np.linalg.norm(d - b)),
        float(np.linalg.norm(d - c)),
    )
    degenerate = (max_edge == 0.0) or (abs(vol6) <= 1e-12 * (max_edge ** 3))
    faces = (
        (0, 1, 2, d),
        (0, 3, 1, c),
        (0, 2, 3, b),
        (1, 3, 2, a),
    )
    best_v: Optional[np.ndarray] = None
    best_vv = float("inf")
    best_keep: List[int] = [0, 1, 2, 3]
    best_w: List[float] = []
    outside_any = False
    for i0, i1, i2, opp in faces:
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        if degenerate:
            check_face = True
        else:
            n = np.cross(p1 - p0, p2 - p0)
            if float(np.dot(n, opp - p0)) > 0.0:
                n = -n
            check_face = float(np.dot(n, -p0)) > 0.0
        if check_face:
            outside_any = True
            v_f, k_local, w_local = _cp_triangle_origin(p0, p1, p2)
            vv = float(np.dot(v_f, v_f))
            if vv < best_vv:
                best_vv = vv
                best_v = v_f
                idx_map = (i0, i1, i2)
                best_keep = [idx_map[k] for k in k_local]
                best_w = w_local
    if not outside_any:
        return None, [0, 1, 2, 3], []
    return best_v, best_keep, best_w


def _pt_seg_dist_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    sc = max(abs(dx), abs(dy))
    if sc == 0.0:
        return math.hypot(px - ax, py - ay)
    sdx = dx / sc
    sdy = dy / sc
    num = (px - ax) * sdx + (py - ay) * sdy
    den = sc * (sdx * sdx + sdy * sdy)
    if num <= 0.0:
        t = 0.0
    elif num >= den:
        t = 1.0
    else:
        t = num / den
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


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
    """Frustum distance with conservative clearance on stalled convergence."""
    rel = p2 - p1

    # Fast exact closed-form check for parallel / antiparallel frustums
    if float(np.linalg.norm(np.cross(u1, u2))) <= 1e-12:
        sgn = 1.0 if float(np.dot(u1, u2)) >= 0.0 else -1.0
        s0 = float(np.dot(rel, u1))
        d_perp = float(np.linalg.norm(rel - s0 * u1))
        t2_a = s0
        t2_b = s0 + sgn * L2
        if t2_a <= t2_b:
            lo2, hi2, ra2, rb2 = t2_a, t2_b, r20, r21
        else:
            lo2, hi2, ra2, rb2 = t2_b, t2_a, r21, r20
        ov_lo = max(0.0, lo2)
        ov_hi = min(L1, hi2)
        if ov_lo <= ov_hi:
            span2 = hi2 - lo2
            for t_chk in (ov_lo, ov_hi):
                rr1 = r10 + (r11 - r10) * (t_chk / L1) if L1 > 0.0 else max(r10, r11)
                rr2 = ra2 + (rb2 - ra2) * ((t_chk - lo2) / span2) if span2 > 0.0 else max(ra2, rb2)
                if d_perp <= rr1 + rr2 + _CONTACT_TOL_MM:
                    return 0.0, True
        poly1 = [(0.0, -r10), (0.0, r10), (L1, r11), (L1, -r11)]
        poly2 = [(lo2, d_perp - ra2), (lo2, d_perp + ra2), (hi2, d_perp + rb2), (hi2, d_perp - rb2)]
        best = float("inf")
        for px, py in poly1:
            for k in range(4):
                ax, ay = poly2[k]
                bx, by = poly2[(k + 1) % 4]
                best = min(best, _pt_seg_dist_2d(px, py, ax, ay, bx, by))
        for px, py in poly2:
            for k in range(4):
                ax, ay = poly1[k]
                bx, by = poly1[(k + 1) % 4]
                best = min(best, _pt_seg_dist_2d(px, py, ax, ay, bx, by))
        if best <= _CONTACT_TOL_MM:
            return 0.0, True
        return _clean_zero(best), False

    def sup_pair(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        qa = _frustum_support_local(d, u1, L1, r10, r11)
        qb = rel + _frustum_support_local(-d, u2, L2, r20, r21)
        return qa - qb, qa, qb

    def dual_lb(d_dir: np.ndarray) -> float:
        return (
            -_frustum_support_val(-d_dir, u1, L1, r10, r11)
            - _frustum_support_val(d_dir, u2, L2, r20, r21)
            - float(np.dot(rel, d_dir))
        )

    d0 = (0.5 * L1 * u1) - (rel + 0.5 * L2 * u2)
    if float(np.linalg.norm(d0)) < 1e-12:
        d0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w0, pa0, pb0 = sup_pair(d0)
    simplex: List[np.ndarray] = [w0]
    p1_list: List[np.ndarray] = [pa0]
    p2_list: List[np.ndarray] = [pb0]
    cur_p1 = pa0.copy()
    cur_p2 = pb0.copy()
    v = cur_p1 - cur_p2
    best_p1 = cur_p1.copy()
    best_p2 = cur_p2.copy()
    best_dist = float(np.linalg.norm(v))
    # Each unit direction yields a global lower bound, even if later iterates stall.
    best_lb = 0.0
    prev_vv = float("inf")

    for _ in range(_GJK_MAX_ITER):
        vv = float(np.dot(v, v))
        if vv <= _CONTACT_TOL_MM * _CONTACT_TOL_MM:
            return 0.0, True
        nv = math.sqrt(vv)
        if nv < best_dist:
            best_dist = nv
            best_p1 = cur_p1.copy()
            best_p2 = cur_p2.copy()
        d_dir = v / nv
        best_lb = max(best_lb, dual_lb(d_dir))
        if (_CONTACT_TOL_MM < best_lb <= best_dist + _CONTACT_TOL_MM
                and best_dist - best_lb <= _GJK_EXACT_ERR_MM):
            return _clean_zero(best_dist), False
        w, pa, pb = sup_pair(-v)
        stalled = vv >= prev_vv * (1.0 - 1e-15) or any(
            float(np.dot(w - s_, w - s_)) <= 1e-28 for s_ in simplex
        )
        if stalled:
            break
        prev_vv = vv
        simplex.append(w)
        p1_list.append(pa)
        p2_list.append(pb)
        n = len(simplex)
        if n == 2:
            _, keep, weights = _cp_segment_origin(simplex[0], simplex[1])
        elif n == 3:
            _, keep, weights = _cp_triangle_origin(simplex[0], simplex[1], simplex[2])
        else:
            vq, keep, weights = _cp_tetra_origin(simplex)
            if vq is None:
                return 0.0, True
        simplex = [simplex[i] for i in keep]
        p1_list = [p1_list[i] for i in keep]
        p2_list = [p2_list[i] for i in keep]
        cur_p1 = np.zeros(3, dtype=np.float64)
        cur_p2 = np.zeros(3, dtype=np.float64)
        for wi, pi1, pi2 in zip(weights, p1_list, p2_list):
            cur_p1 = cur_p1 + wi * pi1
            cur_p2 = cur_p2 + wi * pi2
        v = cur_p1 - cur_p2
        nv_new = float(np.linalg.norm(v))
        if nv_new < best_dist:
            best_dist = nv_new
            best_p1 = cur_p1.copy()
            best_p2 = cur_p2.copy()

    # Polish from best of GJK barycentric pair and cancellation-free axis-segment closest seed,
    # using monotone hybrid Anderson-1 (AA1) + BB-SPG + AP + Frank-Wolfe, certified by exact dual_lb.
    x = best_p1.copy()
    y = rel + _project_point_onto_frustum(x - rel, u2, L2, r20, r21)
    d_init = float(np.linalg.norm(x - y))
    if d_init < best_dist:
        best_dist = d_init
        best_p1 = x.copy()
        best_p2 = y.copy()

    cr_axes = np.cross(u1, u2)
    cr_n2 = float(np.dot(cr_axes, cr_axes))
    if cr_n2 > 0.0:
        t1_ax = float(np.dot(np.cross(rel, u2), cr_axes)) / cr_n2
        t2_ax = float(np.dot(np.cross(rel, u1), cr_axes)) / cr_n2
        t1_c = 0.0 if t1_ax < 0.0 else (L1 if t1_ax > L1 else t1_ax)
        t2_c = 0.0 if t2_ax < 0.0 else (L2 if t2_ax > L2 else t2_ax)
        if t1_c != t1_ax:
            t2_c = min(max(float(np.dot(t1_c * u1 - rel, u2)), 0.0), L2)
        if t2_c != t2_ax:
            t1_c = min(max(float(np.dot(rel + t2_c * u2, u1)), 0.0), L1)
        for seed_x in (
            _project_point_onto_frustum(rel + t2_c * u2, u1, L1, r10, r11),
            t1_c * u1,
        ):
            seed_y = rel + _project_point_onto_frustum(seed_x - rel, u2, L2, r20, r21)
            d_seed = float(np.linalg.norm(seed_x - seed_y))
            if d_seed < best_dist:
                best_dist = d_seed
                x, y = seed_x, seed_y
                best_p1, best_p2 = seed_x.copy(), seed_y.copy()

    if best_dist <= _CONTACT_TOL_MM:
        return 0.0, True

    prev_x: Optional[np.ndarray] = None
    prev_g: Optional[np.ndarray] = None
    prev_T: Optional[np.ndarray] = None
    prev_r: Optional[np.ndarray] = None
    for _ in range(256):
        diff = x - y
        dist = float(np.linalg.norm(diff))
        if dist <= _CONTACT_TOL_MM:
            return 0.0, True
        if dist < best_dist:
            best_dist = dist
        d_dir = diff / dist
        best_lb = max(best_lb, dual_lb(d_dir))
        if (_CONTACT_TOL_MM < best_lb <= best_dist + _CONTACT_TOL_MM
                and best_dist - best_lb <= _GJK_EXACT_ERR_MM):
            return _clean_zero(best_dist), False

        # Candidate 1: Plain AP step T(x) = P1(P2(x)) (guaranteed non-expansive because L_g = 1)
        x_ap = _project_point_onto_frustum(y, u1, L1, r10, r11)
        y_ap = rel + _project_point_onto_frustum(x_ap - rel, u2, L2, r20, r21)
        d_ap = float(np.linalg.norm(x_ap - y_ap))
        nxt_x, nxt_y, nxt_d = x_ap, y_ap, d_ap
        r_ap = x_ap - x

        # Candidate 1b: Anderson-1 (AA1) extrapolation on T(x) = P1(P2(x))
        if prev_T is not None and prev_r is not None:
            dr_aa = r_ap - prev_r
            dr2 = float(np.dot(dr_aa, dr_aa))
            if dr2 > 1e-36:
                beta = float(np.dot(r_ap, dr_aa)) / dr2
                if beta < -1e12:
                    beta = -1e12
                elif beta > 1e12:
                    beta = 1e12
                x_aa = _project_point_onto_frustum((1.0 - beta) * x_ap + beta * prev_T, u1, L1, r10, r11)
                y_aa = rel + _project_point_onto_frustum(x_aa - rel, u2, L2, r20, r21)
                d_aa = float(np.linalg.norm(x_aa - y_aa))
                if d_aa < nxt_d:
                    nxt_x, nxt_y, nxt_d = x_aa, y_aa, d_aa

        # Candidate 2: Barzilai-Borwein Spectral Projected Gradient with feasible-segment backtracking
        if prev_x is not None and prev_g is not None:
            sx = x - prev_x
            sy = diff - prev_g
            s_dot_s = float(np.dot(sx, sx))
            s_dot_y = float(np.dot(sx, sy))
            if s_dot_y > 1e-30 * max(1.0, s_dot_s):
                alpha = min(max(s_dot_s / s_dot_y, 1.0), 1e14)
            else:
                alpha = 1e6
            if alpha > 1.0:
                x_spg = _project_point_onto_frustum(x - alpha * diff, u1, L1, r10, r11)
                y_spg = rel + _project_point_onto_frustum(x_spg - rel, u2, L2, r20, r21)
                d_spg = float(np.linalg.norm(x_spg - y_spg))
                if d_spg >= dist:
                    d_vec = x_spg - x
                    slope = float(np.dot(diff, d_vec))
                    if slope < 0.0:
                        f0 = 0.5 * dist * dist
                        f1 = 0.5 * d_spg * d_spg
                        t_ls = 1.0
                        for _ls in range(6):
                            denom_q = 2.0 * (f1 - f0 - slope * t_ls)
                            t_cand = (-slope * t_ls * t_ls) / denom_q if denom_q > 0.0 else 0.5 * t_ls
                            t_ls = min(max(t_cand, 0.1 * t_ls), 0.5 * t_ls)
                            x_spg = x + t_ls * d_vec
                            y_spg = rel + _project_point_onto_frustum(x_spg - rel, u2, L2, r20, r21)
                            d_spg = float(np.linalg.norm(x_spg - y_spg))
                            if d_spg < dist:
                                break
                            f1 = 0.5 * d_spg * d_spg
                if d_spg < nxt_d:
                    nxt_x, nxt_y, nxt_d = x_spg, y_spg, d_spg

        # Candidate 3: Exact-line-search Pairwise Frank-Wolfe + aligned support projections
        _, qa, qb = sup_pair(-d_dir)
        for cand_x, cand_y in (
            (qa, rel + _project_point_onto_frustum(qa - rel, u2, L2, r20, r21)),
            (_project_point_onto_frustum(qb, u1, L1, r10, r11), qb),
        ):
            cand_d = float(np.linalg.norm(cand_x - cand_y))
            if cand_d < nxt_d:
                nxt_x, nxt_y, nxt_d = cand_x, cand_y, cand_d
            d_xy = (cand_x - cand_y) - diff
            d_xy2 = float(np.dot(d_xy, d_xy))
            if d_xy2 > 0.0:
                t_fw = -float(np.dot(diff, d_xy)) / d_xy2
                if 0.0 < t_fw < 1.0:
                    x_fw = (1.0 - t_fw) * x + t_fw * cand_x
                    y_fw = rel + _project_point_onto_frustum(x_fw - rel, u2, L2, r20, r21)
                    d_fw = float(np.linalg.norm(x_fw - y_fw))
                    if d_fw < nxt_d:
                        nxt_x, nxt_y, nxt_d = x_fw, y_fw, d_fw
        d_xy = (qa - qb) - diff
        d_xy2 = float(np.dot(d_xy, d_xy))
        if d_xy2 > 0.0:
            t_fw = -float(np.dot(diff, d_xy)) / d_xy2
            if t_fw > 0.0:
                t_fw = min(t_fw, 1.0)
                x_fw = (1.0 - t_fw) * x + t_fw * qa
                y_fw = rel + _project_point_onto_frustum(x_fw - rel, u2, L2, r20, r21)
                d_fw = float(np.linalg.norm(x_fw - y_fw))
                if d_fw < nxt_d:
                    nxt_x, nxt_y, nxt_d = x_fw, y_fw, d_fw

        if nxt_d <= _CONTACT_TOL_MM:
            return 0.0, True
        if nxt_d < best_dist:
            best_dist = nxt_d
        step_x = nxt_x - x
        if float(np.dot(step_x, step_x)) <= 1e-30 and (dist - nxt_d) <= 1e-16 * max(1.0, dist):
            break
        prev_x = x
        prev_g = diff
        prev_T = x_ap
        prev_r = r_ap
        x, y = nxt_x, nxt_y

    # For skew cylinders the common normal can certify a side-to-side gap
    # even when the closest witnesses differ by very little.
    if cr_n2 > 0.0:
        normal = cr_axes / math.sqrt(cr_n2)
        best_lb = max(best_lb, dual_lb(normal), dual_lb(-normal))

    # At rim contact the witness difference can lose its direction. Test both
    # cap normals on each frustum and project the opposite support onto it.
    for sign in (-1.0, 1.0):
        d1, d2 = sign * u1, sign * u2
        best_lb = max(best_lb, dual_lb(d1), dual_lb(d2))
        qb = rel + _frustum_support_local(d1, u2, L2, r20, r21)
        qa = _frustum_support_local(-d2, u1, L1, r10, r11)
        on_a = _project_point_onto_frustum(qb, u1, L1, r10, r11)
        on_b = rel + _project_point_onto_frustum(qa - rel, u2, L2, r20, r21)
        best_dist = min(best_dist, float(np.linalg.norm(qb - on_a)), float(np.linalg.norm(qa - on_b)))

    # A stalled upper bound alone cannot certify a positive clearance.
    if best_dist <= _CONTACT_TOL_MM or not (_CONTACT_TOL_MM < best_lb <= best_dist + _CONTACT_TOL_MM):
        return 0.0, True
    return min(best_lb, best_dist), False


def _implant_pair_clearance_from_dicts(
    a_d: Dict[str, Any],
    b_d: Dict[str, Any],
) -> Tuple[float, bool]:
    """Pairwise clearance between two full implants (body U drill-tip)."""
    pa = np.asarray(a_d["platform_lps"], dtype=np.float64)
    ua = np.asarray(_safe_unit_vec3(a_d["axis_coronal_to_apical_lps"], "axis_a"), dtype=np.float64)
    La = float(a_d["length_mm"])
    ra0 = 0.5 * float(a_d["coronal_diameter_mm"])
    ra1 = 0.5 * float(a_d["apical_diameter_mm"])
    oa = float(a_d["drill_tip_overextend_mm"])

    pb = np.asarray(b_d["platform_lps"], dtype=np.float64)
    ub = np.asarray(_safe_unit_vec3(b_d["axis_coronal_to_apical_lps"], "axis_b"), dtype=np.float64)
    Lb = float(b_d["length_mm"])
    rb0 = 0.5 * float(b_d["coronal_diameter_mm"])
    rb1 = 0.5 * float(b_d["apical_diameter_mm"])
    ob = float(b_d["drill_tip_overextend_mm"])

    pieces_a = [(pa, ua, La + oa, ra0, ra1)] if (oa > 0.0 and ra0 == ra1) else (
        [(pa, ua, La, ra0, ra1), (pa + La * ua, ua, oa, ra1, ra1)] if oa > 0.0 else [(pa, ua, La, ra0, ra1)]
    )
    pieces_b = [(pb, ub, Lb + ob, rb0, rb1)] if (ob > 0.0 and rb0 == rb1) else (
        [(pb, ub, Lb, rb0, rb1), (pb + Lb * ub, ub, ob, rb1, rb1)] if ob > 0.0 else [(pb, ub, Lb, rb0, rb1)]
    )

    best = float("inf")
    for xa in pieces_a:
        for xb in pieces_b:
            d, col = _frustum_pair_distance(
                xa[0], xa[1], xa[2], xa[3], xa[4],
                xb[0], xb[1], xb[2], xb[3], xb[4],
            )
            if col:
                return 0.0, True
            if d < best:
                best = d
    return _clean_zero(best), False


# =============================================================================
# Exact Anchorage Bone Engagement & Apical Cortex Protrusion
# =============================================================================


def _compute_bone_engagement_and_protrusion(
    spec_d: Dict[str, Any],
    bone_v: np.ndarray,
    bone_f: np.ndarray,
    bone_origin: np.ndarray,
    bone_bvh: TriangleBVH,
    bone_tri_local: np.ndarray,
) -> Tuple[bool, float, float, float]:
    """Compute exact (has_bone_intersection, apical_bone_engagement_mm, axis_bone_engagement_mm, apical_cortex_protrusion_mm).

    ``axis_bone_engagement_mm`` is the total axis length inside bone over [0, L].
    ``apical_bone_engagement_mm`` is the length of the most-apical contiguous full-circumference
    enclosed interval inside the most-apical axis bone segment (Wave19 P0 Z-1); coronal
    alveolar bone separated by a sinus/air gap never counts as apical anchorage.
    """
    p0 = np.asarray(spec_d["platform_lps"], dtype=np.float64)
    u = np.asarray(_safe_unit_vec3(spec_d["axis_coronal_to_apical_lps"], "axis"), dtype=np.float64)
    L = float(spec_d["length_mm"])
    r0 = 0.5 * float(spec_d["coronal_diameter_mm"])
    r1 = 0.5 * float(spec_d["apical_diameter_mm"])
    over = float(spec_d["drill_tip_overextend_mm"])
    t_tip = L + over

    # 1. Exact infinite-line inside intervals along P0 + t * u via watertight BVH + 4*pi solid-angle midpoint test
    ray_o = p0 - bone_origin
    _fids, ts = bone_bvh.intersections(ray_o, u, mode="line")
    line_intervals: List[Tuple[float, float]] = []
    if len(ts) >= 2:
        uniq_t: List[float] = [float(ts[0])]
        for tv in ts[1:]:
            ft = float(tv)
            if ft - uniq_t[-1] > 1e-9:
                uniq_t.append(ft)
        for k in range(len(uniq_t) - 1):
            t_a, t_b = uniq_t[k], uniq_t[k + 1]
            t_mid = 0.5 * (t_a + t_b)
            q_mid = ray_o + t_mid * u
            if abs(_solid_angle_winding_number(q_mid, bone_tri_local)) > 0.5:
                line_intervals.append((t_a, t_b))
    line_intervals = _merge_intervals(line_intervals, eps=1e-9)

    # Clip line intervals to implant body [0, L] and track engaged body exit cortices
    axis_intervals: List[Tuple[float, float]] = []
    engaged_exits: List[float] = []
    for a, b in line_intervals:
        ca = max(0.0, a)
        cb = min(L, b)
        if cb > ca + 1e-12:
            axis_intervals.append((ca, cb))
            engaged_exits.append(b)

    if not axis_intervals:
        return False, 0.0, 0.0, 0.0

    axis_eng = min(math.fsum(b - a for a, b in axis_intervals), L)

    # 2. Exact continuous full-circumference frustum enclosure:
    # Subtract every axial interval where ANY triangle of d(bone) penetrates the open frustum B(0, r(t)).
    w = bone_v - p0
    sd_v = _frustum_sd_points(w, u, L, r0, r1)
    tri_p0 = w[bone_f]
    e_max = np.maximum(
        np.maximum(
            np.linalg.norm(tri_p0[:, 1] - tri_p0[:, 0], axis=1),
            np.linalg.norm(tri_p0[:, 2] - tri_p0[:, 1], axis=1),
        ),
        np.linalg.norm(tri_p0[:, 0] - tri_p0[:, 2], axis=1),
    )
    tri_min = sd_v[bone_f].min(axis=1)
    cand = np.flatnonzero(tri_min - e_max <= 1e-9)

    e1, e2 = _perp_basis_from_unit(u)
    removed_intervals: List[Tuple[float, float]] = []
    for f_idx in cand.tolist():
        ivs = _triangle_frustum_axial_penetration_intervals(
            tri_p0[f_idx],
            e1,
            e2,
            u,
            L,
            r0,
            r1,
            include_point_contacts=False,
        )
        if ivs:
            removed_intervals.extend(ivs)

    # Wave19 P0 Z-1: apical anchorage is ONLY the most-apical contiguous enclosed bone interval.
    # A real CBCT segmentation is one maxillo-zygomatic mesh (alveolar crest + sinus void + zygoma),
    # so summing every enclosed interval over [0, L] counted coronal alveolar bone as "apical"
    # zygomatic anchorage (0.5 mm zygoma + 15 mm crest -> 15.5 mm false PASS).  The apical bone
    # segment is the most-apical axis/bone interval (axis_intervals are merged, disjoint and
    # sorted); only full-circumference enclosure inside THAT segment may count, and only its
    # most-apical contiguous piece.  If the apical segment has no enclosed piece the result is
    # 0.0 (fail closed) -- we never fall back to a more coronal (alveolar) segment.
    apical_seg_a, apical_seg_b = axis_intervals[-1]
    enclosed_intervals = _subtract_intervals([(apical_seg_a, apical_seg_b)], removed_intervals, eps=1e-12)
    if enclosed_intervals:
        ap_a, ap_b = max(enclosed_intervals, key=lambda iv: iv[1])
        apical_eng = max(0.0, ap_b - ap_a)
    else:
        apical_eng = 0.0
    apical_eng = min(apical_eng, axis_eng)

    # 3. Exact apical cortex protrusion past the most-apical engaged implant-body exit cortex
    #    (filtering strictly by a < L via engaged_exits so distal drill-tip hits cannot mask protrusion).
    b_exit = max(engaged_exits) if engaged_exits else 0.0
    protrusion = max(0.0, t_tip - b_exit)

    return True, _clean_zero(apical_eng), _clean_zero(axis_eng), _clean_zero(protrusion)


# =============================================================================
# Ridge Crest Reference Parsing & Continuous Point-to-Polyline Cantilever
# =============================================================================


def _pt_seg_dist_3d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    sc = float(np.max(np.abs(ab)))
    pa = p - a
    if sc == 0.0:
        return float(np.linalg.norm(pa))
    sab = ab / sc
    num = float(np.dot(pa, sab))
    den = sc * float(np.dot(sab, sab))
    if num <= 0.0:
        return float(np.linalg.norm(pa))
    if num >= den:
        return float(np.linalg.norm(p - b))
    return float(np.linalg.norm(pa - (num / den) * ab))


def _parse_ridge_crest_reference(
    ridge_crest_reference_lps: Any,
    implant_site_ids: Sequence[str],
) -> Tuple[bool, Optional[Dict[str, np.ndarray]], Optional[np.ndarray]]:
    """Parse optional ridge-crest reference into either per-site map or (K, 3) polyline."""
    if ridge_crest_reference_lps is None:
        return False, None, None

    if type(ridge_crest_reference_lps) is dict:
        if len(ridge_crest_reference_lps) != len(implant_site_ids):
            raise ZygomaticAnchorageError("ridge_crest_reference_lps: SITE_COUNT_MISMATCH")
        expected_norm = {_norm_site_key(sid): sid for sid in implant_site_ids}
        per_site: Dict[str, np.ndarray] = {}
        seen_norm: Set[str] = set()
        for k, v in ridge_crest_reference_lps.items():
            clean_k = _guard_identifier(k, "ridge_crest_reference_lps.key")
            nk = _norm_site_key(clean_k)
            if nk in seen_norm or nk not in expected_norm:
                raise ZygomaticAnchorageError("ridge_crest_reference_lps: SITE_KEY_MISMATCH")
            seen_norm.add(nk)
            pt = _coerce_vec3(v, "ridge_crest_reference_lps.point", max_abs=_MAX_COORD_MM)
            per_site[expected_norm[nk]] = np.asarray(pt, dtype=np.float64)
        return True, per_site, None

    if type(ridge_crest_reference_lps) is np.ndarray:
        arr = ridge_crest_reference_lps
        if arr.dtype == bool or arr.dtype.kind == "b":
            raise ZygomaticAnchorageError("ridge_crest_reference_lps: BOOL_DTYPE_FORBIDDEN")
        if arr.ndim == 1:
            pt = _coerce_vec3(arr, "ridge_crest_reference_lps", max_abs=_MAX_COORD_MM)
            return True, None, np.asarray([pt], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
            raise ZygomaticAnchorageError("ridge_crest_reference_lps: INVALID_SHAPE")
        if arr.dtype == object:
            flat = [
                _coerce_finite_float(x, "ridge_crest_reference_lps", max_abs=_MAX_COORD_MM)
                for x in arr.ravel()
            ]
            pts = np.asarray(flat, dtype=np.float64).reshape(arr.shape)
        elif arr.dtype.kind in "iuf":
            with np.errstate(over="ignore", invalid="ignore"):
                pts = np.asarray(arr, dtype=np.float64)
        else:
            raise ZygomaticAnchorageError("ridge_crest_reference_lps: INVALID_DTYPE")
        if not np.all(np.isfinite(pts)) or float(np.max(np.abs(pts))) > _MAX_COORD_MM:
            raise ZygomaticAnchorageError("ridge_crest_reference_lps: NON_FINITE_OR_OUT_OF_RANGE")
        return True, None, pts

    if type(ridge_crest_reference_lps) in (list, tuple):
        if len(ridge_crest_reference_lps) == 0:
            raise ZygomaticAnchorageError("ridge_crest_reference_lps: EMPTY")
        first = ridge_crest_reference_lps[0]
        if len(ridge_crest_reference_lps) == 3 and type(first) in _ALLOWED_REAL_SCALAR_TYPES and type(first) is not bool:
            pt = _coerce_vec3(ridge_crest_reference_lps, "ridge_crest_reference_lps", max_abs=_MAX_COORD_MM)
            return True, None, np.asarray([pt], dtype=np.float64)
        rows = [
            _coerce_vec3(row, f"ridge_crest_reference_lps[{i}]", max_abs=_MAX_COORD_MM)
            for i, row in enumerate(ridge_crest_reference_lps)
        ]
        return True, None, np.asarray(rows, dtype=np.float64)

    raise ZygomaticAnchorageError("ridge_crest_reference_lps: INVALID_CONTAINER")


def _compute_palatal_cantilever(
    platform_lps: Tuple[float, float, float],
    site_id: str,
    per_site_map: Optional[Dict[str, np.ndarray]],
    polyline: Optional[np.ndarray],
) -> Optional[float]:
    p = np.asarray(platform_lps, dtype=np.float64)
    if per_site_map is not None:
        return _clean_zero(float(np.linalg.norm(p - per_site_map[site_id])))
    if polyline is not None:
        if len(polyline) == 1:
            return _clean_zero(float(np.linalg.norm(p - polyline[0])))
        best = float("inf")
        for i in range(len(polyline) - 1):
            d = _pt_seg_dist_3d(p, polyline[i], polyline[i + 1])
            if d < best:
                best = d
        return _clean_zero(best)
    return None


# =============================================================================
# Public Evaluation Entry Point
# =============================================================================


def evaluate_zygomatic_anchorage_qc(
    implants: Sequence[ZygomaticImplantSpec],
    anchorage_bone_vertices_lps: Any,
    anchorage_bone_faces: Any,
    *,
    thresholds: ZygomaticAnchorageThresholds,
    orbital_floor_vertices_lps: Any = None,
    orbital_floor_faces: Any = None,
    neurovascular_vertices_lps: Any = None,
    neurovascular_faces: Any = None,
    ridge_crest_reference_lps: Any = None,
    case_id: str = "ZYG-16",
) -> ZygomaticAnchorageQC:
    """Evaluate zygomatic/pterygoid anchorage engagement and critical hazard corridor QC.

    - All supplied meshes are vertex-welded and validated fail-closed (manifold, consistent
      directed orientation, positive closed volume, zero self-intersections).
    - Exact continuous 3D frustum + drill-tip geometry with ``SE(3) 1000 mm`` invariance
      (``< 1e-11``) and scale-aware ULP boundary tolerance (``1e-9 * max(1.0, abs(thr))``).
    """
    clean_case_id = _guard_identifier(case_id, "case_id")
    th_d = _validate_thresholds_raw(thresholds, "thresholds")

    if type(implants) not in (list, tuple):
        raise ZygomaticAnchorageError("implants: INVALID_SEQUENCE")
    n_imp = len(implants)
    if n_imp < 1 or n_imp > _MAX_IMPLANTS:
        raise ZygomaticAnchorageError("implants: MUST_CONTAIN_1_TO_32_IMPLANTS")

    validated_implants: List[ZygomaticImplantSpec] = []
    imp_dicts: List[Dict[str, Any]] = []
    seen_norm: Set[str] = set()
    for idx in range(n_imp):
        item = implants[idx]
        sd = _validate_implant_spec_raw(item, f"implants[{idx}]")
        nk = _norm_site_key(sd["site_id"])
        if nk in seen_norm:
            raise ZygomaticAnchorageError("implants: DUPLICATE_SITE_ID")
        seen_norm.add(nk)
        validated_implants.append(item)
        imp_dicts.append(sd)

    # Validate optional mesh pair completeness
    if (orbital_floor_vertices_lps is None) != (orbital_floor_faces is None):
        raise ZygomaticAnchorageError("orbital_floor: MUST_SUPPLY_BOTH_VERTICES_AND_FACES")
    if (neurovascular_vertices_lps is None) != (neurovascular_faces is None):
        raise ZygomaticAnchorageError("neurovascular: MUST_SUPPLY_BOTH_VERTICES_AND_FACES")

    # Weld & validate all supplied meshes fail-closed
    bone_v, bone_f, _bone_closed = _validate_and_weld_mesh(
        anchorage_bone_vertices_lps,
        anchorage_bone_faces,
        label="anchorage_bone",
        require_closed=True,
    )
    orb_mesh: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    if orbital_floor_vertices_lps is not None:
        orb_mesh = _validate_and_weld_mesh(
            orbital_floor_vertices_lps,
            orbital_floor_faces,
            label="orbital_floor",
            require_closed=False,
        )
    nv_mesh: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    if neurovascular_vertices_lps is not None:
        nv_mesh = _validate_and_weld_mesh(
            neurovascular_vertices_lps,
            neurovascular_faces,
            label="neurovascular",
            require_closed=False,
        )

    ridge_sup, per_site_ridge, poly_ridge = _parse_ridge_crest_reference(
        ridge_crest_reference_lps,
        [sd["site_id"] for sd in imp_dicts],
    )

    # Pre-center bone mesh at its mean for SE(3) 1000 mm invariant ray-BVH queries
    bone_origin = _two_pass_mean(bone_v)
    bone_v_local = bone_v - bone_origin
    bone_bvh = TriangleBVH(bone_v_local, bone_f)
    bone_tri_local = bone_v_local[bone_f]

    per_measurements: List[ZygomaticImplantMeasurement] = []
    top_reason_set: Set[str] = set()

    for sd in imp_dicts:
        u_tuple = _safe_unit_vec3(sd["axis_coronal_to_apical_lps"], "axis_coronal_to_apical_lps")
        has_bone, apical_eng, axis_eng, protrusion = _compute_bone_engagement_and_protrusion(
            sd, bone_v, bone_f, bone_origin, bone_bvh, bone_tri_local
        )

        orb_clr: Optional[float] = None
        orb_col = False
        if orb_mesh is not None:
            orb_clr, orb_col = _implant_mesh_clearance(sd, orb_mesh[0], orb_mesh[1], orb_mesh[2])

        nv_clr: Optional[float] = None
        nv_col = False
        if nv_mesh is not None:
            nv_clr, nv_col = _implant_mesh_clearance(sd, nv_mesh[0], nv_mesh[1], nv_mesh[2])

        pal_cant = _compute_palatal_cantilever(sd["platform_lps"], sd["site_id"], per_site_ridge, poly_ridge)

        imp_reasons = _derive_implant_reasons(
            has_bone=has_bone,
            apical_eng=apical_eng,
            protrusion=protrusion,
            orb_clr=orb_clr,
            orb_col=orb_col,
            nv_clr=nv_clr,
            nv_col=nv_col,
            pal_cant=pal_cant,
            th=th_d,
        )
        top_reason_set.update(imp_reasons)

        per_measurements.append(
            ZygomaticImplantMeasurement(
                site_id=sd["site_id"],
                trajectory_mode=sd["trajectory_mode"],
                axis_unit_lps=u_tuple,
                length_mm=sd["length_mm"],
                drill_tip_overextend_mm=sd["drill_tip_overextend_mm"],
                coronal_diameter_mm=sd["coronal_diameter_mm"],
                apical_diameter_mm=sd["apical_diameter_mm"],
                has_bone_intersection=has_bone,
                apical_bone_engagement_mm=apical_eng,
                axis_bone_engagement_mm=axis_eng,
                apical_cortex_protrusion_mm=protrusion,
                orbital_floor_clearance_mm=orb_clr,
                orbital_floor_collision=orb_col,
                neurovascular_clearance_mm=nv_clr,
                neurovascular_collision=nv_col,
                palatal_cantilever_mm=pal_cant,
                failure_reasons=imp_reasons,
                passed=(len(imp_reasons) == 0),
            )
        )

    # Exact pairwise 3D Quad-Zygoma inter-implant frustum + drill-tip clearance
    pair_measurements: List[ZygomaticPairMeasurement] = []
    min_pair_clr: Optional[float] = None
    for i in range(n_imp):
        for j in range(i + 1, n_imp):
            d_pair, col_pair = _implant_pair_clearance_from_dicts(imp_dicts[i], imp_dicts[j])
            pair_measurements.append(
                ZygomaticPairMeasurement(
                    site_a=imp_dicts[i]["site_id"],
                    site_b=imp_dicts[j]["site_id"],
                    min_clearance_mm=d_pair,
                    collision=col_pair,
                )
            )
            if min_pair_clr is None or d_pair < min_pair_clr:
                min_pair_clr = d_pair
            if col_pair or (
                d_pair
                < th_d["min_inter_zygomatic_clearance_mm"] - _boundary_tol(th_d["min_inter_zygomatic_clearance_mm"])
            ):
                top_reason_set.add("INTER_ZYGOMATIC_COLLISION")

    top_reasons = tuple(r for r in ZYGOMATIC_QC_FAILURE_REASONS if r in top_reason_set)
    passed = len(top_reasons) == 0

    return ZygomaticAnchorageQC(
        case_id=clean_case_id,
        thresholds=thresholds,
        implants=tuple(validated_implants),
        per_implant=tuple(per_measurements),
        pairwise=tuple(pair_measurements),
        n_implants=n_imp,
        n_pairs=len(pair_measurements),
        anchorage_bone_mesh_valid=True,
        orbital_floor_supplied=(orb_mesh is not None),
        neurovascular_supplied=(nv_mesh is not None),
        ridge_crest_supplied=ridge_sup,
        min_apical_bone_engagement_mm=_clean_zero(min(m.apical_bone_engagement_mm for m in per_measurements)),
        max_apical_cortex_protrusion_mm=_clean_zero(max(m.apical_cortex_protrusion_mm for m in per_measurements)),
        min_orbital_floor_clearance_mm=(
            _clean_zero(min(m.orbital_floor_clearance_mm for m in per_measurements))  # type: ignore[type-var]
            if orb_mesh is not None
            else None
        ),
        min_neurovascular_clearance_mm=(
            _clean_zero(min(m.neurovascular_clearance_mm for m in per_measurements))  # type: ignore[type-var]
            if nv_mesh is not None
            else None
        ),
        min_inter_zygomatic_clearance_mm=(_clean_zero(min_pair_clr) if min_pair_clr is not None else None),
        max_palatal_cantilever_mm=(
            _clean_zero(max(m.palatal_cantilever_mm for m in per_measurements))  # type: ignore[type-var]
            if ridge_sup
            else None
        ),
        status="PASS" if passed else "FAIL",
        passed=passed,
        failure_reasons=top_reasons,
    )
