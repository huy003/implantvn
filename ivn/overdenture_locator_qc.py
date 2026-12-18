"""V2-148 (BSP-M7-13): Implant-Supported Overdenture Locator / Stud Attachment
Divergent-Matrix Wear, Insertion-Path Tolerance & Prosthetic Housing-Space QC
in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical, attachment, or vendor tolerance defaults: every acceptance
  threshold in :class:`OverdentureLocatorThresholds` and every geometry parameter in
  :class:`LocatorAttachmentSpec` / :class:`OverdentureArchFrameSpec` MUST be supplied
  explicitly by the caller.
- Evaluates exact individual & pairwise attachment axis divergence (via cancellation-free
  Kahan ``atan2``) against either the exact minimax spherical-cap common insertion path on
  ``S^2`` or a caller-specified preferred insertion axis.
- Evaluates exact bilateral retention coverage, inter-attachment chord span, bilateral
  hinge-line anterior-posterior asymmetry relative to the right-handed arch frame,
  vertical platform coplanarity step, residual acrylic overhead clearance above the tilted
  cuff + metal housing cylinder rim (``max(0, stack*cos t) + r*sin t``), and residual
  buccal-lingual flange acrylic wall thickness against the worst-case horizontal housing reach
  (``stack*sin t + r*|cos t|``, capped at ``hypot(stack, r)``) — Wave20 P1-2 tilt-aware.
- 100% ``SE(3) 1000 mm`` invariant (< 1e-11), exact bit-for-bit permutation invariant,
  scale-aware ULP boundary consistent (``1e-9 * max(1.0, abs(thr))``), and norm-safe on
  extreme ``1e200`` and subnormal ``1e-320`` direction vectors.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (zero duplicated regexes, module-load bound against monkeypatching).
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import math as _math_mod
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata as _unicodedata_mod

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "OverdentureLocatorError",
    "OVERDENTURE_LOCATOR_FAILURE_REASONS",
    "OVERDENTURE_LOCATOR_FAILURE_REASON_SET",
    "OVERDENTURE_ALLOWED_SIDES",
    "OVERDENTURE_ALLOWED_ATTACHMENT_KINDS",
    "OVERDENTURE_INSERTION_PATH_MODES",
    "LocatorAttachmentSpec",
    "OverdentureArchFrameSpec",
    "OverdentureLocatorThresholds",
    "LocatorAttachmentMeasurement",
    "OverdentureLocatorQC",
    "evaluate_overdenture_locator_qc",
]

# Bind canonical guards and stdlib primitives at module load so post-import
# attribute monkeypatching cannot weaken validation or numeric invariants.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_UNICODEDATA_NORM = _unicodedata_mod.normalize

_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_ATAN2 = _math_mod.atan2
_DEGREES = _math_mod.degrees
_FSUM = _math_mod.fsum
_PI = _math_mod.pi

OVERDENTURE_LOCATOR_FAILURE_REASONS: Tuple[str, ...] = (
    "INSUFFICIENT_ATTACHMENTS",
    "MISSING_BILATERAL_RETENTION",
    "INDIVIDUAL_DIVERGENCE_EXCEEDED",
    "PAIRWISE_DIVERGENCE_EXCEEDED",
    "INTER_ATTACHMENT_SPAN_OUT_OF_RANGE",
    "HINGE_LINE_ASYMMETRY_EXCEEDED",
    "PLATFORM_HEIGHT_STEP_EXCEEDED",
    "INSUFFICIENT_HOUSING_VERTICAL_SPACE",
    "HOUSING_FLANGE_WALL_TOO_THIN",
)
OVERDENTURE_LOCATOR_FAILURE_REASON_SET: FrozenSet[str] = frozenset(
    OVERDENTURE_LOCATOR_FAILURE_REASONS
)

OVERDENTURE_ALLOWED_SIDES: FrozenSet[str] = frozenset({"left", "right", "midline"})
OVERDENTURE_ALLOWED_ATTACHMENT_KINDS: FrozenSet[str] = frozenset(
    {"locator_stud", "equator_stud", "ball_o_ring"}
)
OVERDENTURE_INSERTION_PATH_MODES: FrozenSet[str] = frozenset(
    {"minimax_spherical_cap", "preferred_axis", "unavailable"}
)

# Domain arithmetic limits (never clinical thresholds).
_MAX_ATTACHMENTS: int = 64
_MAX_COORD_MM: float = 1.0e100
_MAX_DIM_MM: float = 1.0e6
_UNIT_NORM_TOL: float = 1e-9
_ORTHO_DOT_TOL: float = 1e-9
_COLLINEAR_SIN_TOL: float = 1e-6
_HEMISPHERE_COS_TOL: float = 1e-12
_HINGE_HORIZ_MIN_MM: float = 1e-12
_KKT_DUAL_TOL: float = 1e-9
_ANGLE_TIE_TOL_RAD: float = 1e-12

# Scale-aware ULP boundary consistency tolerance: 1e-9 * max(1.0, abs(thr)).
_BOUNDARY_REL_EPS: float = 1e-9
# Independent recomputation verification tolerance in .validate().
_REVERIFY_REL_TOL: float = 1e-11

_ALLOWED_NUMPY_INT_TYPES: FrozenSet[type] = frozenset(
    {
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
_ALLOWED_NUMPY_FLOAT_TYPES: FrozenSet[type] = frozenset(
    {
        np.float16,
        np.float32,
        np.float64,
    }
)
_ALLOWED_NUMPY_NUMERIC_TYPES: FrozenSet[type] = _ALLOWED_NUMPY_INT_TYPES | _ALLOWED_NUMPY_FLOAT_TYPES


class OverdentureLocatorError(ValueError):
    """Fail-closed zero-echo domain error for overdenture Locator/stud attachment QC."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _canonical_id_key(text: str) -> str:
    """Canonical NFKC key collapsing NFC/NFD/NFKC visually equivalent IDs."""
    return _UNICODEDATA_NORM("NFKC", text)


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        return _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorError(str(exc)) from None


def _coerce_finite_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy scalar (reject bool/subclasses/NaN/Inf/overflow)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise OverdentureLocatorError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_NUMERIC_TYPES:
        raise OverdentureLocatorError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise OverdentureLocatorError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not _ISFINITE(out):
        raise OverdentureLocatorError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(out)


def _coerce_exact_int(value: object, label: str) -> int:
    """Accept exact Python int or concrete NumPy integer scalar (reject bool/float/subclasses)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise OverdentureLocatorError(f"{label}: INVALID_INT_TYPE")
    if vtype is int:
        return value  # type: ignore[return-value]
    if vtype in _ALLOWED_NUMPY_INT_TYPES:
        return int(value)  # type: ignore[arg-type]
    raise OverdentureLocatorError(f"{label}: INVALID_INT_TYPE")


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not _ISFINITE(value):
        raise OverdentureLocatorError(f"{label}: INVALID_FLOAT_FIELD")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise OverdentureLocatorError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise OverdentureLocatorError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(value: object, label: str) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool ndarray of length 3 and return plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise OverdentureLocatorError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]"),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise OverdentureLocatorError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]"),  # type: ignore[index]
        )
    raise OverdentureLocatorError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise OverdentureLocatorError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]"),
        _require_exact_float(value[1], f"{label}[1]"),
        _require_exact_float(value[2], f"{label}[2]"),
    )


def _check_coord_bounds(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    if max(abs(vec[0]), abs(vec[1]), abs(vec[2])) > _MAX_COORD_MM:
        raise OverdentureLocatorError(f"{label}: COORD_OUT_OF_RANGE")
    return vec


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-320 subnormal underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale == 0.0:
        raise OverdentureLocatorError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    if not (_ISFINITE(sx) and _ISFINITE(sy) and _ISFINITE(sz)):
        raise OverdentureLocatorError(f"{label}: DIRECTION_SCALE_OVERFLOW")
    norm = _HYPOT(sx, sy, sz)
    if not _ISFINITE(norm) or norm == 0.0:
        raise OverdentureLocatorError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (_ISFINITE(ux) and _ISFINITE(uy) and _ISFINITE(uz)):
        raise OverdentureLocatorError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _require_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    nrm = _HYPOT(vec[0], vec[1], vec[2])
    if not _ISFINITE(nrm) or abs(nrm - 1.0) > _UNIT_NORM_TOL:
        raise OverdentureLocatorError(f"{label}: NOT_UNIT_VECTOR")
    return vec


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not _ISFINITE(val):
        raise OverdentureLocatorError("geometry: DOT_PRODUCT_NONFINITE")
    return val


def _cross3(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    if not (_ISFINITE(cx) and _ISFINITE(cy) and _ISFINITE(cz)):
        raise OverdentureLocatorError("geometry: CROSS_PRODUCT_NONFINITE")
    return (_clean_zero(cx), _clean_zero(cy), _clean_zero(cz))


def _sub3(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    if not (_ISFINITE(dx) and _ISFINITE(dy) and _ISFINITE(dz)):
        raise OverdentureLocatorError("geometry: VECTOR_DIFF_NONFINITE")
    return (_clean_zero(dx), _clean_zero(dy), _clean_zero(dz))


def _build_arch_basis_from_raw(
    anterior_raw: Tuple[float, float, float],
    occlusal_raw: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Construct exact right-handed orthonormal arch basis ``(e_ant, e_lat, e_occ)``.

    - Immune to ``1e200`` overflow and ``1e-320`` subnormal underflow by scaling inputs first.
    - Keeps ``e_occ`` identically aligned with ``occlusal_normal_lps``.
    - Enforces right-handedness ``e_ant x e_lat = e_occ`` (``det = +1``), exact ``SO(3)``
      covariance, and fails closed on collinear basis vectors.
    """
    e_occ = _safe_unit_vec3(occlusal_raw, "occlusal_normal_lps")
    a_unit = _safe_unit_vec3(anterior_raw, "anterior_dir_lps")
    lat_raw = _cross3(e_occ, a_unit)
    sin_ang = _HYPOT(lat_raw[0], lat_raw[1], lat_raw[2])
    if not _ISFINITE(sin_ang) or sin_ang <= _COLLINEAR_SIN_TOL:
        raise OverdentureLocatorError("arch_frame: COLLINEAR_BASIS_VECTORS")
    e_lat = _safe_unit_vec3(lat_raw, "lateral_dir_lps")
    e_ant = _safe_unit_vec3(_cross3(e_lat, e_occ), "anterior_dir_lps")
    return e_ant, e_lat, e_occ


def _spherical_angle_rad(
    u: Tuple[float, float, float], v: Tuple[float, float, float]
) -> float:
    """Exact cancellation-free spherical angle in ``[0, pi]`` via Kahan's ``2*atan2(||u-v||, ||u+v||)``."""
    dm = _HYPOT(u[0] - v[0], u[1] - v[1], u[2] - v[2])
    dp = _HYPOT(u[0] + v[0], u[1] + v[1], u[2] + v[2])
    if not (_ISFINITE(dm) and _ISFINITE(dp)) or (dm == 0.0 and dp == 0.0):
        raise OverdentureLocatorError("divergence_angle: DEGENERATE_OR_NONFINITE")
    ang = 2.0 * _ATAN2(dm, dp)
    if not _ISFINITE(ang):
        raise OverdentureLocatorError("divergence_angle: NON_FINITE")
    return _clean_zero(ang)


# =============================================================================
# Strict Dataclass Validators (zero-echo, monkeypatch-resilient)
# =============================================================================


def _validate_attachment_spec_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _ATTACHMENT_SPEC_FIELDS,
            label="attachment",
            expected_type=LocatorAttachmentSpec,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorError(str(exc)) from None

    _guard_identifier(raw["site_id"], "site_id")
    plat = _require_exact_vec3(raw["platform_lps"], "platform_lps")
    _check_coord_bounds(plat, "platform_lps")
    ax = _require_exact_vec3(raw["axis_apical_to_coronal_lps"], "axis_apical_to_coronal_lps")
    _require_unit_vec3(ax, "axis_apical_to_coronal_lps")

    side = raw["side"]
    if type(side) is not str or side not in OVERDENTURE_ALLOWED_SIDES:
        raise OverdentureLocatorError("side: INVALID_SIDE")

    cuff_h = _require_exact_float(raw["cuff_height_mm"], "cuff_height_mm")
    hous_h = _require_exact_float(raw["housing_height_mm"], "housing_height_mm")
    hous_r = _require_exact_float(raw["housing_outer_radius_mm"], "housing_outer_radius_mm")
    if not (0.0 <= cuff_h <= _MAX_DIM_MM):
        raise OverdentureLocatorError("cuff_height_mm: OUT_OF_RANGE")
    if not (0.0 < hous_h <= _MAX_DIM_MM):
        raise OverdentureLocatorError("housing_height_mm: OUT_OF_RANGE")
    if not (0.0 < hous_r <= _MAX_DIM_MM):
        raise OverdentureLocatorError("housing_outer_radius_mm: OUT_OF_RANGE")

    kind = raw["attachment_kind"]
    if type(kind) is not str or kind not in OVERDENTURE_ALLOWED_ATTACHMENT_KINDS:
        raise OverdentureLocatorError("attachment_kind: INVALID_ATTACHMENT_KIND")
    return raw


def _validate_arch_frame_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _ARCH_FRAME_FIELDS,
            label="arch_frame",
            expected_type=OverdentureArchFrameSpec,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorError(str(exc)) from None

    orig = _require_exact_vec3(raw["origin_lps"], "origin_lps")
    _check_coord_bounds(orig, "origin_lps")
    e_ant = _require_exact_vec3(raw["anterior_dir_lps"], "anterior_dir_lps")
    e_occ = _require_exact_vec3(raw["occlusal_normal_lps"], "occlusal_normal_lps")
    _require_unit_vec3(e_ant, "anterior_dir_lps")
    _require_unit_vec3(e_occ, "occlusal_normal_lps")
    if abs(_dot3(e_ant, e_occ)) > _ORTHO_DOT_TOL:
        raise OverdentureLocatorError("arch_frame: BASIS_NOT_ORTHONORMAL")

    opp_off = _require_exact_float(
        raw["opposing_occlusal_plane_offset_mm"], "opposing_occlusal_plane_offset_mm"
    )
    flange_hw = _require_exact_float(
        raw["available_flange_half_width_mm"], "available_flange_half_width_mm"
    )
    if not (0.0 < opp_off <= _MAX_DIM_MM):
        raise OverdentureLocatorError("opposing_occlusal_plane_offset_mm: OUT_OF_RANGE")
    if not (0.0 < flange_hw <= _MAX_DIM_MM):
        raise OverdentureLocatorError("available_flange_half_width_mm: OUT_OF_RANGE")
    return raw


def _validate_thresholds_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=OverdentureLocatorThresholds,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorError(str(exc)) from None

    min_cnt = _require_exact_int(raw["min_attachment_count"], "min_attachment_count")
    if not (1 <= min_cnt <= _MAX_ATTACHMENTS):
        raise OverdentureLocatorError("min_attachment_count: OUT_OF_RANGE")

    max_ind = _require_exact_float(
        raw["max_individual_divergence_deg"], "max_individual_divergence_deg"
    )
    max_pair = _require_exact_float(
        raw["max_pairwise_divergence_deg"], "max_pairwise_divergence_deg"
    )
    min_span = _require_exact_float(
        raw["min_inter_attachment_span_mm"], "min_inter_attachment_span_mm"
    )
    max_span = _require_exact_float(
        raw["max_inter_attachment_span_mm"], "max_inter_attachment_span_mm"
    )
    max_hinge = _require_exact_float(raw["max_hinge_line_tilt_deg"], "max_hinge_line_tilt_deg")
    max_step = _require_exact_float(
        raw["max_platform_height_step_mm"], "max_platform_height_step_mm"
    )
    min_over = _require_exact_float(
        raw["min_acrylic_overhead_clearance_mm"], "min_acrylic_overhead_clearance_mm"
    )
    min_wall = _require_exact_float(
        raw["min_housing_flange_wall_mm"], "min_housing_flange_wall_mm"
    )

    if not (0.0 <= max_ind <= 90.0):
        raise OverdentureLocatorError("max_individual_divergence_deg: OUT_OF_RANGE")
    if not (0.0 <= max_pair <= 180.0):
        raise OverdentureLocatorError("max_pairwise_divergence_deg: OUT_OF_RANGE")
    if not (0.0 <= min_span <= _MAX_DIM_MM):
        raise OverdentureLocatorError("min_inter_attachment_span_mm: OUT_OF_RANGE")
    if not (0.0 < max_span <= _MAX_DIM_MM) or max_span < min_span:
        raise OverdentureLocatorError("max_inter_attachment_span_mm: OUT_OF_RANGE")
    if not (0.0 <= max_hinge <= 90.0):
        raise OverdentureLocatorError("max_hinge_line_tilt_deg: OUT_OF_RANGE")
    if not (0.0 <= max_step <= _MAX_DIM_MM):
        raise OverdentureLocatorError("max_platform_height_step_mm: OUT_OF_RANGE")
    if not (0.0 <= min_over <= _MAX_DIM_MM):
        raise OverdentureLocatorError("min_acrylic_overhead_clearance_mm: OUT_OF_RANGE")
    if not (0.0 <= min_wall <= _MAX_DIM_MM):
        raise OverdentureLocatorError("min_housing_flange_wall_mm: OUT_OF_RANGE")
    return raw


def _validate_measurement_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _MEASUREMENT_FIELDS,
            label="per_attachment",
            expected_type=LocatorAttachmentMeasurement,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorError(str(exc)) from None

    _guard_identifier(raw["site_id"], "site_id")
    if type(raw["side"]) is not str or raw["side"] not in OVERDENTURE_ALLOWED_SIDES:
        raise OverdentureLocatorError("per_attachment.side: INVALID_SIDE")
    if (
        type(raw["attachment_kind"]) is not str
        or raw["attachment_kind"] not in OVERDENTURE_ALLOWED_ATTACHMENT_KINDS
    ):
        raise OverdentureLocatorError("per_attachment.attachment_kind: INVALID_ATTACHMENT_KIND")
    div = _require_exact_float(raw["individual_divergence_deg"], "individual_divergence_deg")
    if not (0.0 <= div <= 180.0):
        raise OverdentureLocatorError("individual_divergence_deg: OUT_OF_RANGE")
    _require_exact_float(raw["platform_occlusal_height_mm"], "platform_occlusal_height_mm")
    stack_h = _require_exact_float(raw["total_stack_height_mm"], "total_stack_height_mm")
    if stack_h <= 0.0:
        raise OverdentureLocatorError("total_stack_height_mm: MUST_BE_POSITIVE")
    _require_exact_float(raw["acrylic_overhead_clearance_mm"], "acrylic_overhead_clearance_mm")
    _require_exact_float(raw["housing_flange_wall_mm"], "housing_flange_wall_mm")
    return raw


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/vendor tolerance defaults)
# =============================================================================


@dataclass(frozen=True)
class LocatorAttachmentSpec:
    """Single unsplinted overdenture Locator / Equator / Ball stud attachment in ``CBCT_LPS``."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    axis_apical_to_coronal_lps: Tuple[float, float, float]
    side: str
    cuff_height_mm: float
    housing_height_mm: float
    housing_outer_radius_mm: float
    attachment_kind: str = "locator_stud"

    def __post_init__(self) -> None:
        if type(self) is not LocatorAttachmentSpec:
            raise OverdentureLocatorError("attachment: SUBCLASS_FORBIDDEN")
        sid = _guard_identifier(self.site_id, "site_id")
        plat = _check_coord_bounds(_coerce_vec3(self.platform_lps, "platform_lps"), "platform_lps")
        ax = _safe_unit_vec3(
            _coerce_vec3(self.axis_apical_to_coronal_lps, "axis_apical_to_coronal_lps"),
            "axis_apical_to_coronal_lps",
        )
        if type(self.side) is not str or self.side not in OVERDENTURE_ALLOWED_SIDES:
            raise OverdentureLocatorError("side: INVALID_SIDE")
        if (
            type(self.attachment_kind) is not str
            or self.attachment_kind not in OVERDENTURE_ALLOWED_ATTACHMENT_KINDS
        ):
            raise OverdentureLocatorError("attachment_kind: INVALID_ATTACHMENT_KIND")
        cuff_h = _coerce_finite_float(self.cuff_height_mm, "cuff_height_mm")
        hous_h = _coerce_finite_float(self.housing_height_mm, "housing_height_mm")
        hous_r = _coerce_finite_float(self.housing_outer_radius_mm, "housing_outer_radius_mm")

        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "axis_apical_to_coronal_lps", ax)
        object.__setattr__(self, "side", self.side)
        object.__setattr__(self, "cuff_height_mm", cuff_h)
        object.__setattr__(self, "housing_height_mm", hous_h)
        object.__setattr__(self, "housing_outer_radius_mm", hous_r)
        object.__setattr__(self, "attachment_kind", self.attachment_kind)
        _validate_attachment_spec_raw(self)

    def validate(self) -> None:
        _validate_attachment_spec_raw(self)


@dataclass(frozen=True)
class OverdentureArchFrameSpec:
    """Right-handed orthonormal edentulous arch reference frame & restorative envelope in ``CBCT_LPS``."""

    origin_lps: Tuple[float, float, float]
    anterior_dir_lps: Tuple[float, float, float]
    occlusal_normal_lps: Tuple[float, float, float]
    opposing_occlusal_plane_offset_mm: float
    available_flange_half_width_mm: float

    def __post_init__(self) -> None:
        if type(self) is not OverdentureArchFrameSpec:
            raise OverdentureLocatorError("arch_frame: SUBCLASS_FORBIDDEN")
        orig = _check_coord_bounds(_coerce_vec3(self.origin_lps, "origin_lps"), "origin_lps")
        ant_raw = _coerce_vec3(self.anterior_dir_lps, "anterior_dir_lps")
        occ_raw = _coerce_vec3(self.occlusal_normal_lps, "occlusal_normal_lps")
        e_ant, _e_lat, e_occ = _build_arch_basis_from_raw(ant_raw, occ_raw)
        opp_off = _coerce_finite_float(
            self.opposing_occlusal_plane_offset_mm, "opposing_occlusal_plane_offset_mm"
        )
        flange_hw = _coerce_finite_float(
            self.available_flange_half_width_mm, "available_flange_half_width_mm"
        )
        object.__setattr__(self, "origin_lps", orig)
        object.__setattr__(self, "anterior_dir_lps", e_ant)
        object.__setattr__(self, "occlusal_normal_lps", e_occ)
        object.__setattr__(self, "opposing_occlusal_plane_offset_mm", opp_off)
        object.__setattr__(self, "available_flange_half_width_mm", flange_hw)
        _validate_arch_frame_raw(self)

    def orthonormal_basis(
        self,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        """Return exact right-handed orthonormal arch basis ``(anterior, lateral, occlusal)``."""
        raw = _validate_arch_frame_raw(self)
        e_ant = raw["anterior_dir_lps"]
        e_occ = raw["occlusal_normal_lps"]
        e_lat = _safe_unit_vec3(
            _cross3(e_occ, e_ant),  # type: ignore[arg-type]
            "lateral_dir_lps",
        )
        return (
            e_ant,  # type: ignore[return-value]
            e_lat,
            e_occ,  # type: ignore[return-value]
        )

    def validate(self) -> None:
        _validate_arch_frame_raw(self)


@dataclass(frozen=True)
class OverdentureLocatorThresholds:
    """Explicit caller-supplied overdenture Locator/stud biomechanics & housing-space limits."""

    min_attachment_count: int
    max_individual_divergence_deg: float
    max_pairwise_divergence_deg: float
    min_inter_attachment_span_mm: float
    max_inter_attachment_span_mm: float
    max_hinge_line_tilt_deg: float
    max_platform_height_step_mm: float
    min_acrylic_overhead_clearance_mm: float
    min_housing_flange_wall_mm: float

    def __post_init__(self) -> None:
        if type(self) is not OverdentureLocatorThresholds:
            raise OverdentureLocatorError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "min_attachment_count",
            _coerce_exact_int(self.min_attachment_count, "min_attachment_count"),
        )
        for fname in (
            "max_individual_divergence_deg",
            "max_pairwise_divergence_deg",
            "min_inter_attachment_span_mm",
            "max_inter_attachment_span_mm",
            "max_hinge_line_tilt_deg",
            "max_platform_height_step_mm",
            "min_acrylic_overhead_clearance_mm",
            "min_housing_flange_wall_mm",
        ):
            raw_v = object.__getattribute__(self, fname)
            object.__setattr__(self, fname, _coerce_finite_float(raw_v, fname))
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class LocatorAttachmentMeasurement:
    """Exact per-attachment divergence, vertical space & flange acrylic wall telemetry."""

    site_id: str
    side: str
    attachment_kind: str
    individual_divergence_deg: float
    platform_occlusal_height_mm: float
    total_stack_height_mm: float
    acrylic_overhead_clearance_mm: float
    housing_flange_wall_mm: float

    def __post_init__(self) -> None:
        if type(self) is not LocatorAttachmentMeasurement:
            raise OverdentureLocatorError("per_attachment: SUBCLASS_FORBIDDEN")
        _validate_measurement_raw(self)

    def validate(self) -> None:
        _validate_measurement_raw(self)


@dataclass(frozen=True)
class OverdentureLocatorQC:
    """Self-verifying removable implant-supported overdenture attachment & housing-space QC."""

    case_id: str
    arch_frame: OverdentureArchFrameSpec
    thresholds: OverdentureLocatorThresholds
    preferred_insertion_axis_lps: Optional[Tuple[float, float, float]]
    attachments: Tuple[LocatorAttachmentSpec, ...]
    per_attachment: Tuple[LocatorAttachmentMeasurement, ...]
    n_attachments: int
    n_pairs: int
    has_bilateral_retention: bool
    insertion_path_mode: str
    common_insertion_axis_lps: Optional[Tuple[float, float, float]]
    max_individual_divergence_deg: Optional[float]
    max_pairwise_divergence_deg: Optional[float]
    min_pairwise_span_mm: Optional[float]
    max_pairwise_span_mm: Optional[float]
    hinge_line_tilt_deg: Optional[float]
    platform_height_step_mm: Optional[float]
    min_acrylic_overhead_clearance_mm: Optional[float]
    min_housing_flange_wall_mm: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        if type(self) is not OverdentureLocatorQC:
            raise OverdentureLocatorError("overdenture_locator_qc: SUBCLASS_FORBIDDEN")
        OverdentureLocatorQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _validate_strict_dataclass_dict(
                self,
                _QC_FIELDS,
                label="overdenture_locator_qc",
                expected_type=OverdentureLocatorQC,
            )
        except PhiF06GuardError as exc:
            raise OverdentureLocatorError(str(exc)) from None

        _guard_identifier(raw["case_id"], "case_id")

        af_obj = raw["arch_frame"]
        _validate_arch_frame_raw(af_obj)

        th_obj = raw["thresholds"]
        _validate_thresholds_raw(th_obj)

        pref_raw = raw["preferred_insertion_axis_lps"]
        pref_unit: Optional[Tuple[float, float, float]]
        if pref_raw is None:
            pref_unit = None
        else:
            pref_unit = _require_unit_vec3(
                _require_exact_vec3(pref_raw, "preferred_insertion_axis_lps"),
                "preferred_insertion_axis_lps",
            )

        raw_atts = raw["attachments"]
        if type(raw_atts) is not tuple or len(raw_atts) > _MAX_ATTACHMENTS:
            raise OverdentureLocatorError("attachments: INVALID_TUPLE_OR_EXCEEDS_MAX")
        seen_canon: set[str] = set()
        sort_keys: List[Tuple[str, str]] = []
        for att in raw_atts:
            ad = _validate_attachment_spec_raw(att)
            sid = ad["site_id"]  # type: ignore[assignment]
            ck = _canonical_id_key(sid)  # type: ignore[arg-type]
            if ck in seen_canon:
                raise OverdentureLocatorError("attachments: DUPLICATE_SITE_ID")
            seen_canon.add(ck)
            sort_keys.append((ck, sid))  # type: ignore[arg-type]
        if sort_keys != sorted(sort_keys):
            raise OverdentureLocatorError("attachments: NON_CANONICAL_ORDER")

        raw_per = raw["per_attachment"]
        if type(raw_per) is not tuple or len(raw_per) != len(raw_atts):
            raise OverdentureLocatorError("per_attachment: LENGTH_MISMATCH")
        for pm in raw_per:
            _validate_measurement_raw(pm)

        n_att = _require_exact_int(raw["n_attachments"], "n_attachments")
        n_pairs = _require_exact_int(raw["n_pairs"], "n_pairs")
        has_bilat = _require_exact_bool(raw["has_bilateral_retention"], "has_bilateral_retention")

        ip_mode = raw["insertion_path_mode"]
        if type(ip_mode) is not str or ip_mode not in OVERDENTURE_INSERTION_PATH_MODES:
            raise OverdentureLocatorError("insertion_path_mode: INVALID_MODE")

        common_ax_raw = raw["common_insertion_axis_lps"]
        if common_ax_raw is not None:
            _require_unit_vec3(
                _require_exact_vec3(common_ax_raw, "common_insertion_axis_lps"),
                "common_insertion_axis_lps",
            )

        try:
            reasons = _validate_closed_failure_reasons(
                raw["failure_reasons"],
                OVERDENTURE_LOCATOR_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise OverdentureLocatorError(str(exc)) from None

        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise OverdentureLocatorError("status: INVALID_STATUS")
        passed = _require_exact_bool(raw["passed"], "passed")

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise OverdentureLocatorError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise OverdentureLocatorError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise OverdentureLocatorError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise OverdentureLocatorError("review_mode: MUST_BE_DRAFT_AI")
        if raw["requires_doctor_confirmation"] is not True:
            raise OverdentureLocatorError("requires_doctor_confirmation: MUST_BE_TRUE")
        if raw["phi_free"] is not True:
            raise OverdentureLocatorError("phi_free: MUST_BE_TRUE")

        # Full independent recomputation from persisted canonical specs defeats forged PASS,
        # threshold nudging, dropped attachments, and modified telemetry.
        exp = _compute_overdenture_core(raw_atts, af_obj, th_obj, pref_unit)  # type: ignore[arg-type]

        if (
            n_att != exp["n_attachments"]
            or n_pairs != exp["n_pairs"]
            or has_bilat is not exp["has_bilateral_retention"]
            or ip_mode != exp["insertion_path_mode"]
        ):
            raise OverdentureLocatorError("summary_flags: MISMATCH_RECOMPUTED")

        exp_ax = exp["common_insertion_axis_lps"]
        if exp_ax is None:
            if common_ax_raw is not None:
                raise OverdentureLocatorError("common_insertion_axis_lps: MUST_BE_NONE")
        else:
            if common_ax_raw is None:
                raise OverdentureLocatorError("common_insertion_axis_lps: MISSING")
            for c_idx in range(3):
                if not _float_matches(common_ax_raw[c_idx], exp_ax[c_idx]):  # type: ignore[index]
                    raise OverdentureLocatorError("common_insertion_axis_lps: MISMATCH_RECOMPUTED")

        for mkey in (
            "max_individual_divergence_deg",
            "max_pairwise_divergence_deg",
            "min_pairwise_span_mm",
            "max_pairwise_span_mm",
            "hinge_line_tilt_deg",
            "platform_height_step_mm",
            "min_acrylic_overhead_clearance_mm",
            "min_housing_flange_wall_mm",
        ):
            actual_val = raw[mkey]
            exp_val = exp[mkey]
            if exp_val is None:
                if actual_val is not None:
                    raise OverdentureLocatorError(f"{mkey}: MUST_BE_NONE")
            else:
                a_f = _require_exact_float(actual_val, mkey)
                if not _float_matches(a_f, exp_val):  # type: ignore[arg-type]
                    raise OverdentureLocatorError(f"{mkey}: MISMATCH_RECOMPUTED")

        for idx, (actual_m, exp_m) in enumerate(zip(raw_per, exp["per_attachment"])):  # type: ignore[arg-type]
            am = object.__getattribute__(actual_m, "__dict__")
            em = object.__getattribute__(exp_m, "__dict__")
            if (
                am["site_id"] != em["site_id"]
                or am["side"] != em["side"]
                or am["attachment_kind"] != em["attachment_kind"]
            ):
                raise OverdentureLocatorError(f"per_attachment[{idx}]: IDENTITY_MISMATCH")
            for fkey in (
                "individual_divergence_deg",
                "platform_occlusal_height_mm",
                "total_stack_height_mm",
                "acrylic_overhead_clearance_mm",
                "housing_flange_wall_mm",
            ):
                if not _float_matches(am[fkey], em[fkey]):
                    raise OverdentureLocatorError(f"per_attachment[{idx}].{fkey}: MISMATCH_RECOMPUTED")

        if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
            raise OverdentureLocatorError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")


_ATTACHMENT_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(LocatorAttachmentSpec))
_ARCH_FRAME_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(OverdentureArchFrameSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(OverdentureLocatorThresholds))
_MEASUREMENT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(LocatorAttachmentMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(OverdentureLocatorQC))


# =============================================================================
# Exact SO(3)-Covariant Spherical-Cap Minimax Insertion-Path Solver on S^2
# =============================================================================


def _refine_triplet_circumcenter(
    ua: Tuple[float, float, float],
    ub: Tuple[float, float, float],
    uc: Tuple[float, float, float],
    c_init: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Safeguarded equal-chord Newton refinement on ``S^2`` with ``SO(3)``-covariant tangent basis."""
    c_cur = c_init
    for _ in range(3):
        da = _sub3(ua, c_cur)
        db = _sub3(ub, c_cur)
        dc = _sub3(uc, c_cur)
        la = _HYPOT(da[0], da[1], da[2])
        lb = _HYPOT(db[0], db[1], db[2])
        lc = _HYPOT(dc[0], dc[1], dc[2])
        if not (_ISFINITE(la) and _ISFINITE(lb) and _ISFINITE(lc)) or la == 0.0 or lb == 0.0 or lc == 0.0:
            break
        r1 = lb - la
        r2 = lc - la
        err0 = max(abs(r1), abs(r2))
        if not _ISFINITE(err0) or err0 <= 1e-16:
            break

        # SO(3)-covariant orthonormal tangent basis at c_cur derived from ua - c_cur.
        da_dot_c = _dot3(da, c_cur)
        t1_raw = (
            da[0] - da_dot_c * c_cur[0],
            da[1] - da_dot_c * c_cur[1],
            da[2] - da_dot_c * c_cur[2],
        )
        if _HYPOT(t1_raw[0], t1_raw[1], t1_raw[2]) == 0.0:
            break
        t1 = _safe_unit_vec3(t1_raw, "newton_t1")
        t2 = _safe_unit_vec3(_cross3(c_cur, t1), "newton_t2")

        wa = (da[0] / la, da[1] / la, da[2] / la)
        wb = (db[0] / lb, db[1] / lb, db[2] / lb)
        wc = (dc[0] / lc, dc[1] / lc, dc[2] / lc)
        g1 = _sub3(wb, wa)
        g2 = _sub3(wc, wa)

        j11 = _dot3(g1, t1)
        j12 = _dot3(g1, t2)
        j21 = _dot3(g2, t1)
        j22 = _dot3(g2, t2)
        jdet = j11 * j22 - j12 * j21
        if not _ISFINITE(jdet) or abs(jdet) <= 1e-14:
            break

        a1 = (j22 * r1 - j12 * r2) / jdet
        a2 = (-j21 * r1 + j11 * r2) / jdet
        if not (_ISFINITE(a1) and _ISFINITE(a2)):
            break

        c_try_raw = (
            c_cur[0] + a1 * t1[0] + a2 * t2[0],
            c_cur[1] + a1 * t1[1] + a2 * t2[1],
            c_cur[2] + a1 * t1[2] + a2 * t2[2],
        )
        if _HYPOT(c_try_raw[0], c_try_raw[1], c_try_raw[2]) == 0.0:
            break
        c_try = _safe_unit_vec3(c_try_raw, "newton_c")
        if _dot3(c_try, c_cur) <= 0.0:
            break

        da_n = _sub3(ua, c_try)
        db_n = _sub3(ub, c_try)
        dc_n = _sub3(uc, c_try)
        la_n = _HYPOT(da_n[0], da_n[1], da_n[2])
        lb_n = _HYPOT(db_n[0], db_n[1], db_n[2])
        lc_n = _HYPOT(dc_n[0], dc_n[1], dc_n[2])
        err_n = max(abs(lb_n - la_n), abs(lc_n - la_n))
        if _ISFINITE(err_n) and err_n < err0:
            c_cur = c_try
        else:
            break
    return c_cur


def _solve_minimax_insertion_axis(
    units: List[Tuple[float, float, float]],
) -> Tuple[Tuple[float, float, float], float]:
    """Exact deterministic ``SO(3)``-covariant smallest enclosing spherical cap on ``S^2``.

    For ``N >= 1`` unit attachment axes lying strictly inside an open hemisphere
    (half-angle ``< 90 deg``), Caratheodory's theorem guarantees that the unique minimax
    insertion path is generated by an active support subset of size 1, 2, or 3 with
    verified primal-dual KKT optimality. Fails closed if axes span ``>= 90 deg``.
    """
    n_vec = len(units)
    if n_vec < 1:
        raise OverdentureLocatorError("minimax_solver: EMPTY_AXES")
    if n_vec == 1:
        return units[0], 0.0

    # Exact 1-point coincidence path.
    if all(_spherical_angle_rad(units[i], units[0]) == 0.0 for i in range(1, n_vec)):
        return units[0], 0.0

    candidates: List[Tuple[Tuple[float, float, float], Tuple[int, ...]]] = []

    # 2-point midpoint candidates for all C(N, 2) pairs.
    for i in range(n_vec):
        ui = units[i]
        for j in range(i + 1, n_vec):
            uj = units[j]
            s = (ui[0] + uj[0], ui[1] + uj[1], ui[2] + uj[2])
            ns = _HYPOT(s[0], s[1], s[2])
            if _ISFINITE(ns) and ns > _HEMISPHERE_COS_TOL:
                candidates.append((_safe_unit_vec3(s, "minimax_pair"), (i, j)))

    # 3-point exact SO(3)-covariant spherical circumcenter candidates for all C(N, 3) triplets.
    if n_vec >= 3:
        for i in range(n_vec):
            ua = units[i]
            for j in range(i + 1, n_vec):
                ub = units[j]
                dab = _sub3(ub, ua)
                for k in range(j + 1, n_vec):
                    uc = units[k]
                    dac = _sub3(uc, ua)
                    n_raw = _cross3(dab, dac)
                    if max(abs(n_raw[0]), abs(n_raw[1]), abs(n_raw[2])) == 0.0:
                        continue
                    c_cand = _safe_unit_vec3(n_raw, "minimax_triplet")
                    s_dot = _dot3(c_cand, ua) + _dot3(c_cand, ub) + _dot3(c_cand, uc)
                    if not _ISFINITE(s_dot) or abs(s_dot) <= 3.0 * _HEMISPHERE_COS_TOL:
                        continue
                    if s_dot < 0.0:
                        c_cand = (_clean_zero(-c_cand[0]), _clean_zero(-c_cand[1]), _clean_zero(-c_cand[2]))
                    if (
                        _dot3(c_cand, ua) <= _HEMISPHERE_COS_TOL
                        or _dot3(c_cand, ub) <= _HEMISPHERE_COS_TOL
                        or _dot3(c_cand, uc) <= _HEMISPHERE_COS_TOL
                    ):
                        continue
                    c_ref = _refine_triplet_circumcenter(ua, ub, uc, c_cand)
                    candidates.append((c_ref, (i, j, k)))

    if not candidates:
        raise OverdentureLocatorError(
            "attachments: AXES_EXCEED_OPEN_HEMISPHERE_NO_COMMON_INSERTION_PATH"
        )

    best_axis: Optional[Tuple[float, float, float]] = None
    best_alpha = _math_mod.inf
    best_support: Tuple[int, ...] = ()

    for c_cand, sup in candidates:
        dots = [_dot3(c_cand, u) for u in units]
        if any((not _ISFINITE(d)) or d <= _HEMISPHERE_COS_TOL for d in dots):
            continue
        angles = [_spherical_angle_rad(u, c_cand) for u in units]
        max_ang = max(angles)
        if not _ISFINITE(max_ang) or max_ang >= 0.5 * _PI - _HEMISPHERE_COS_TOL:
            continue

        if best_axis is not None:
            tie_tol = min(_ANGLE_TIE_TOL_RAD, max(4e-16, 1e-6 * min(max_ang, best_alpha)))
            if max_ang > best_alpha + tie_tol:
                continue
            if abs(max_ang - best_alpha) <= tie_tol and len(sup) >= len(best_support):
                continue

        # Primal-dual KKT support certification on S^2.
        kkt_tol = min(1e-9, max(1e-15, 1e-6 * max_ang))
        if any(angles[s_idx] < max_ang - kkt_tol for s_idx in sup):
            continue
        if len(sup) == 2:
            if 0.5 * _spherical_angle_rad(units[sup[0]], units[sup[1]]) < max_ang - kkt_tol:
                continue
        elif len(sup) == 3:
            w_list: List[Tuple[float, float, float]] = []
            w_ok = True
            for s_idx in sup:
                ds = _sub3(units[s_idx], c_cand)
                ds_dot = _dot3(ds, c_cand)
                ws_raw = (
                    ds[0] - ds_dot * c_cand[0],
                    ds[1] - ds_dot * c_cand[1],
                    ds[2] - ds_dot * c_cand[2],
                )
                if _HYPOT(ws_raw[0], ws_raw[1], ws_raw[2]) == 0.0:
                    w_ok = False
                    break
                w_list.append(_safe_unit_vec3(ws_raw, "kkt_tangent"))
            if not w_ok:
                continue
            sa = _dot3(_cross3(w_list[1], w_list[2]), c_cand)
            sb = _dot3(_cross3(w_list[2], w_list[0]), c_cand)
            sc = _dot3(_cross3(w_list[0], w_list[1]), c_cand)
            tot = sa + sb + sc
            if not (_ISFINITE(sa) and _ISFINITE(sb) and _ISFINITE(sc) and _ISFINITE(tot)):
                continue
            if abs(tot) <= 1e-12 or min(sa / tot, sb / tot, sc / tot) < -_KKT_DUAL_TOL:
                continue

        best_axis = c_cand
        best_alpha = max_ang
        best_support = sup

    if best_axis is None or not _ISFINITE(best_alpha) or best_alpha >= 0.5 * _PI:
        raise OverdentureLocatorError(
            "attachments: AXES_EXCEED_OPEN_HEMISPHERE_NO_COMMON_INSERTION_PATH"
        )

    best_unit = _safe_unit_vec3(best_axis, "common_insertion_axis_lps")
    exact_max = max(_spherical_angle_rad(u, best_unit) for u in units)
    if not (_ISFINITE(exact_max) and 0.0 <= exact_max < 0.5 * _PI):
        raise OverdentureLocatorError(
            "attachments: AXES_EXCEED_OPEN_HEMISPHERE_NO_COMMON_INSERTION_PATH"
        )
    return best_unit, _clean_zero(exact_max)


# =============================================================================
# Core Overdenture Biomechanics & Housing-Space QC Computation
# =============================================================================


def _housing_horizontal_reach(stack_h: float, hous_r: float, cos_t: float, sin_t: float) -> float:
    """Worst-case horizontal reach of the tilted cuff + housing cylinder from its platform centre.

    The cylinder of radius ``r`` on segment ``[0, stack] * a`` has support ``stack * max(0, a.e) +
    r * sqrt(1 - (a.e)^2)`` along a horizontal unit ``e`` (``e . e_occ = 0``). Because the buccolingual
    direction at each site is not an input, the reach is maximised over all horizontal ``e``, where
    ``a.e`` spans ``[-sin_t, sin_t]``: ``stack * sin_t + r * |cos_t|`` below the stationary point
    ``sin_t = stack / hypot(stack, r)``, otherwise ``hypot(stack, r)``. Equal to ``r`` at 0 deg tilt.
    """
    diag = _HYPOT(stack_h, hous_r)
    if sin_t * diag >= stack_h:
        return diag
    return stack_h * sin_t + hous_r * abs(cos_t)


def _compute_overdenture_core(
    attachments: Tuple[LocatorAttachmentSpec, ...],
    arch_frame: OverdentureArchFrameSpec,
    thresholds: OverdentureLocatorThresholds,
    preferred_unit: Optional[Tuple[float, float, float]],
) -> Dict[str, object]:
    af = object.__getattribute__(arch_frame, "__dict__")
    th = object.__getattribute__(thresholds, "__dict__")

    origin: Tuple[float, float, float] = af["origin_lps"]
    e_ant: Tuple[float, float, float] = af["anterior_dir_lps"]
    e_occ: Tuple[float, float, float] = af["occlusal_normal_lps"]
    e_lat = _safe_unit_vec3(_cross3(e_occ, e_ant), "lateral_dir_lps")
    opp_offset: float = af["opposing_occlusal_plane_offset_mm"]
    flange_hw: float = af["available_flange_half_width_mm"]

    n_att = len(attachments)
    min_att_count: int = th["min_attachment_count"]

    if n_att == 0:
        reasons_empty: List[str] = ["INSUFFICIENT_ATTACHMENTS"]
        if min_att_count >= 2:
            reasons_empty.append("MISSING_BILATERAL_RETENTION")
        ip_mode = "preferred_axis" if preferred_unit is not None else "unavailable"
        return {
            "per_attachment": (),
            "n_attachments": 0,
            "n_pairs": 0,
            "has_bilateral_retention": False,
            "insertion_path_mode": ip_mode,
            "common_insertion_axis_lps": preferred_unit,
            "max_individual_divergence_deg": None,
            "max_pairwise_divergence_deg": None,
            "min_pairwise_span_mm": None,
            "max_pairwise_span_mm": None,
            "hinge_line_tilt_deg": None,
            "platform_height_step_mm": None,
            "min_acrylic_overhead_clearance_mm": None,
            "min_housing_flange_wall_mm": None,
            "failure_reasons": tuple(reasons_empty),
            "passed": False,
            "status": "FAIL",
        }

    att_dicts = [object.__getattribute__(a, "__dict__") for a in attachments]
    units: List[Tuple[float, float, float]] = [ad["axis_apical_to_coronal_lps"] for ad in att_dicts]
    platforms: List[Tuple[float, float, float]] = [ad["platform_lps"] for ad in att_dicts]

    if preferred_unit is not None:
        common_axis = preferred_unit
        ip_mode = "preferred_axis"
    else:
        common_axis, _alpha = _solve_minimax_insertion_axis(units)
        ip_mode = "minimax_spherical_cap"

    # Per-attachment divergence, occlusal platform height, vertical overhead clearance, & flange wall.
    per_meas: List[LocatorAttachmentMeasurement] = []
    rel_pts: List[Tuple[float, float, float]] = []
    heights: List[float] = []
    left_rel: List[Tuple[float, float, float]] = []
    right_rel: List[Tuple[float, float, float]] = []

    max_ind_div_deg = 0.0
    min_overhead_mm = _math_mod.inf
    min_flange_wall_mm = _math_mod.inf

    for ad, plat, ax in zip(att_dicts, platforms, units):
        div_deg = _clean_zero(_DEGREES(_spherical_angle_rad(ax, common_axis)))
        rel = _sub3(plat, origin)
        rel_pts.append(rel)
        plat_h = _clean_zero(_dot3(rel, e_occ))
        heights.append(plat_h)

        cuff_h: float = ad["cuff_height_mm"]
        hous_h: float = ad["housing_height_mm"]
        hous_r: float = ad["housing_outer_radius_mm"]
        stack_h = _clean_zero(cuff_h + hous_h)
        # Wave20 P1-2: tilt-aware housing cylinder (radius hous_r along ax). Topmost rim point rises
        # max(0, stack*cos(t)) + r*sin(t) above the platform (provisional_pickup_qc rim formula); the
        # flange wall uses the worst-case horizontal reach over every buccolingual direction.
        cos_t = _dot3(ax, e_occ)
        sin_t = _HYPOT(*_cross3(ax, e_occ))
        overhead = _clean_zero(opp_offset - (plat_h + max(0.0, stack_h * cos_t) + hous_r * sin_t))
        flange_wall = _clean_zero(flange_hw - _housing_horizontal_reach(stack_h, hous_r, cos_t, sin_t))

        if not (_ISFINITE(div_deg) and _ISFINITE(plat_h) and _ISFINITE(stack_h) and _ISFINITE(overhead) and _ISFINITE(flange_wall)):
            raise OverdentureLocatorError("per_attachment: NON_FINITE_METRIC")

        per_meas.append(
            LocatorAttachmentMeasurement(
                site_id=ad["site_id"],
                side=ad["side"],
                attachment_kind=ad["attachment_kind"],
                individual_divergence_deg=div_deg,
                platform_occlusal_height_mm=plat_h,
                total_stack_height_mm=stack_h,
                acrylic_overhead_clearance_mm=overhead,
                housing_flange_wall_mm=flange_wall,
            )
        )

        if div_deg > max_ind_div_deg:
            max_ind_div_deg = div_deg
        if overhead < min_overhead_mm:
            min_overhead_mm = overhead
        if flange_wall < min_flange_wall_mm:
            min_flange_wall_mm = flange_wall

        if ad["side"] == "left":
            left_rel.append(rel)
        elif ad["side"] == "right":
            right_rel.append(rel)

    has_bilateral = (len(left_rel) > 0) and (len(right_rel) > 0)
    plat_height_step = _clean_zero(max(heights) - min(heights))

    # Pairwise divergence & chord span (exact, SE(3)-invariant, cancellation-free).
    n_pairs = (n_att * (n_att - 1)) // 2
    max_pair_div_deg: Optional[float]
    min_pair_span: Optional[float]
    max_pair_span: Optional[float]

    if n_att >= 2:
        max_p_div = 0.0
        min_sp = _math_mod.inf
        max_sp = 0.0
        for i in range(n_att):
            pi = platforms[i]
            ui = units[i]
            for j in range(i + 1, n_att):
                pj = platforms[j]
                uj = units[j]
                p_div = _clean_zero(_DEGREES(_spherical_angle_rad(ui, uj)))
                diff_ij = _sub3(pj, pi)
                span_ij = _HYPOT(diff_ij[0], diff_ij[1], diff_ij[2])
                if not (_ISFINITE(p_div) and _ISFINITE(span_ij)):
                    raise OverdentureLocatorError("pairwise_metrics: NON_FINITE")
                if p_div > max_p_div:
                    max_p_div = p_div
                if span_ij < min_sp:
                    min_sp = span_ij
                if span_ij > max_sp:
                    max_sp = span_ij
        max_pair_div_deg = _clean_zero(max_p_div)
        min_pair_span = _clean_zero(min_sp)
        max_pair_span = _clean_zero(max_sp)
    else:
        max_pair_div_deg = None
        min_pair_span = None
        max_pair_span = None

    # Exact bilateral hinge-line tilt angle in the arch occlusal plane (e_ant, e_lat).
    hinge_tilt_deg: Optional[float]
    hinge_degenerate = False
    if has_bilateral:
        nl = float(len(left_rel))
        nr = float(len(right_rel))
        c_left = (
            _FSUM(p[0] for p in left_rel) / nl,
            _FSUM(p[1] for p in left_rel) / nl,
            _FSUM(p[2] for p in left_rel) / nl,
        )
        c_right = (
            _FSUM(p[0] for p in right_rel) / nr,
            _FSUM(p[1] for p in right_rel) / nr,
            _FSUM(p[2] for p in right_rel) / nr,
        )
        v_lr = _sub3(c_left, c_right)
        d_ant = _dot3(v_lr, e_ant)
        d_lat = _dot3(v_lr, e_lat)
        horiz = _HYPOT(d_ant, d_lat)
        if not _ISFINITE(horiz):
            raise OverdentureLocatorError("hinge_line: NON_FINITE")
        if horiz <= _HINGE_HORIZ_MIN_MM:
            hinge_tilt_deg = None
            hinge_degenerate = True
        else:
            hinge_tilt_deg = _clean_zero(_DEGREES(_ATAN2(abs(d_ant), abs(d_lat))))
    else:
        hinge_tilt_deg = None

    # Evaluate closed canonical 9-code failure enum with scale-aware ULP boundary tolerances.
    reasons: List[str] = []

    if n_att < min_att_count:
        reasons.append("INSUFFICIENT_ATTACHMENTS")

    if min_att_count >= 2 and not has_bilateral:
        reasons.append("MISSING_BILATERAL_RETENTION")

    if max_ind_div_deg > th["max_individual_divergence_deg"] + _boundary_tol(
        th["max_individual_divergence_deg"]
    ):
        reasons.append("INDIVIDUAL_DIVERGENCE_EXCEEDED")

    if max_pair_div_deg is not None and (
        max_pair_div_deg
        > th["max_pairwise_divergence_deg"] + _boundary_tol(th["max_pairwise_divergence_deg"])
    ):
        reasons.append("PAIRWISE_DIVERGENCE_EXCEEDED")

    if min_pair_span is not None and max_pair_span is not None:
        if (
            min_pair_span
            < th["min_inter_attachment_span_mm"]
            - _boundary_tol(th["min_inter_attachment_span_mm"])
            or max_pair_span
            > th["max_inter_attachment_span_mm"]
            + _boundary_tol(th["max_inter_attachment_span_mm"])
        ):
            reasons.append("INTER_ATTACHMENT_SPAN_OUT_OF_RANGE")

    if has_bilateral and (
        hinge_degenerate
        or (
            hinge_tilt_deg is not None
            and hinge_tilt_deg
            > th["max_hinge_line_tilt_deg"] + _boundary_tol(th["max_hinge_line_tilt_deg"])
        )
    ):
        reasons.append("HINGE_LINE_ASYMMETRY_EXCEEDED")

    if plat_height_step > th["max_platform_height_step_mm"] + _boundary_tol(
        th["max_platform_height_step_mm"]
    ):
        reasons.append("PLATFORM_HEIGHT_STEP_EXCEEDED")

    if min_overhead_mm < th["min_acrylic_overhead_clearance_mm"] - _boundary_tol(
        th["min_acrylic_overhead_clearance_mm"]
    ):
        reasons.append("INSUFFICIENT_HOUSING_VERTICAL_SPACE")

    if min_flange_wall_mm < th["min_housing_flange_wall_mm"] - _boundary_tol(
        th["min_housing_flange_wall_mm"]
    ):
        reasons.append("HOUSING_FLANGE_WALL_TOO_THIN")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "per_attachment": tuple(per_meas),
        "n_attachments": n_att,
        "n_pairs": n_pairs,
        "has_bilateral_retention": has_bilateral,
        "insertion_path_mode": ip_mode,
        "common_insertion_axis_lps": common_axis,
        "max_individual_divergence_deg": _clean_zero(max_ind_div_deg),
        "max_pairwise_divergence_deg": max_pair_div_deg,
        "min_pairwise_span_mm": min_pair_span,
        "max_pairwise_span_mm": max_pair_span,
        "hinge_line_tilt_deg": hinge_tilt_deg,
        "platform_height_step_mm": plat_height_step,
        "min_acrylic_overhead_clearance_mm": _clean_zero(min_overhead_mm),
        "min_housing_flange_wall_mm": _clean_zero(min_flange_wall_mm),
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def evaluate_overdenture_locator_qc(
    attachments: Sequence[LocatorAttachmentSpec],
    *,
    arch_frame: OverdentureArchFrameSpec,
    thresholds: OverdentureLocatorThresholds,
    preferred_insertion_axis_lps: Optional[Tuple[float, float, float]] = None,
    case_id: str = "OVD-MAND-2",
) -> OverdentureLocatorQC:
    """Evaluate removable implant-supported overdenture Locator/stud biomechanics & housing-space QC.

    - Canonicalizes attachment order by NFKC ``site_id`` for exact bit-for-bit permutation
      invariance and rejects exact/NFC/NFD/NFKC duplicate ``site_id``s.
    - Solves the exact ``SO(3)``-covariant minimax spherical-cap common insertion path on ``S^2``
      when ``preferred_insertion_axis_lps`` is ``None``, or evaluates exact individual divergence
      against the caller-supplied ``preferred_insertion_axis_lps``.
    - Fails closed on insufficient attachments, missing bilateral retention, excessive individual
      or pairwise divergence, out-of-range chord span, skewed bilateral hinge line, excessive
      platform height step, insufficient vertical overhead clearance, or thin flange acrylic wall.
    """
    clean_case_id = _guard_identifier(case_id, "case_id")
    _validate_arch_frame_raw(arch_frame)
    _validate_thresholds_raw(thresholds)

    pref_unit: Optional[Tuple[float, float, float]]
    if preferred_insertion_axis_lps is None:
        pref_unit = None
    else:
        pref_unit = _safe_unit_vec3(
            _coerce_vec3(preferred_insertion_axis_lps, "preferred_insertion_axis_lps"),
            "preferred_insertion_axis_lps",
        )

    if type(attachments) not in (list, tuple):
        raise OverdentureLocatorError("attachments: INVALID_CONTAINER_TYPE")
    if len(attachments) > _MAX_ATTACHMENTS:
        raise OverdentureLocatorError("attachments: EXCEEDS_MAX_COUNT")

    validated_items: List[Tuple[str, str, LocatorAttachmentSpec]] = []
    seen_canon: set[str] = set()
    for att in attachments:
        ad = _validate_attachment_spec_raw(att)
        sid: str = ad["site_id"]  # type: ignore[assignment]
        ck = _canonical_id_key(sid)
        if ck in seen_canon:
            raise OverdentureLocatorError("attachments: DUPLICATE_SITE_ID")
        seen_canon.add(ck)
        validated_items.append((ck, sid, att))

    # Canonical NFKC sort guarantees exact bit-for-bit permutation invariance across all metrics.
    validated_items.sort(key=lambda item: (item[0], item[1]))
    sorted_atts = tuple(item[2] for item in validated_items)

    core = _compute_overdenture_core(sorted_atts, arch_frame, thresholds, pref_unit)
    return OverdentureLocatorQC(
        case_id=clean_case_id,
        arch_frame=arch_frame,
        thresholds=thresholds,
        preferred_insertion_axis_lps=pref_unit,
        attachments=sorted_atts,
        per_attachment=core["per_attachment"],  # type: ignore[arg-type]
        n_attachments=core["n_attachments"],  # type: ignore[arg-type]
        n_pairs=core["n_pairs"],  # type: ignore[arg-type]
        has_bilateral_retention=core["has_bilateral_retention"],  # type: ignore[arg-type]
        insertion_path_mode=core["insertion_path_mode"],  # type: ignore[arg-type]
        common_insertion_axis_lps=core["common_insertion_axis_lps"],  # type: ignore[arg-type]
        max_individual_divergence_deg=core["max_individual_divergence_deg"],  # type: ignore[arg-type]
        max_pairwise_divergence_deg=core["max_pairwise_divergence_deg"],  # type: ignore[arg-type]
        min_pairwise_span_mm=core["min_pairwise_span_mm"],  # type: ignore[arg-type]
        max_pairwise_span_mm=core["max_pairwise_span_mm"],  # type: ignore[arg-type]
        hinge_line_tilt_deg=core["hinge_line_tilt_deg"],  # type: ignore[arg-type]
        platform_height_step_mm=core["platform_height_step_mm"],  # type: ignore[arg-type]
        min_acrylic_overhead_clearance_mm=core["min_acrylic_overhead_clearance_mm"],  # type: ignore[arg-type]
        min_housing_flange_wall_mm=core["min_housing_flange_wall_mm"],  # type: ignore[arg-type]
        status=core["status"],  # type: ignore[arg-type]
        passed=core["passed"],  # type: ignore[arg-type]
        failure_reasons=core["failure_reasons"],  # type: ignore[arg-type]
    )
