"""V2-123 (BSP-M6-01 / BSP-M6-04): SLA/DLP surgical guide anisotropic resin shrinkage
compensation, tilted sleeve-bore ovality & fit preservation, and cross-arch span
distortion QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical, printer, or resin shrinkage/tolerance defaults: every resin
  parameter and acceptance threshold MUST be supplied explicitly by the caller.
- Never claims printer calibration (``printer_calibration_verified=False``) or L7
  clinical approval (``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``).
- 100% ``SE(3) 1000 mm`` invariant (< 1e-11) when guide geometry and ``build_normal_lps``
  transform rigidly together; direction norms are scale-guarded against ``1e200`` and
  subnormal ``1e-300`` vectors.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence as AbcSequence
from dataclasses import dataclass, fields as _dc_fields
import math
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "GuideShrinkageError",
    "SHRINKAGE_QC_FAILURE_REASONS",
    "SHRINKAGE_QC_FAILURE_REASON_SET",
    "ResinShrinkageModelSpec",
    "GuidePrintToleranceThresholds",
    "SleeveBorePrintSpec",
    "SleeveShrinkageMeasurement",
    "GuideResinShrinkageQC",
    "predict_cured_geometry_transform",
    "compute_inverse_shrinkage_compensation_matrix",
    "evaluate_guide_resin_shrinkage_qc",
]

# Bound module-load guard references so post-import attribute monkeypatching on
# ivn.phi_f06_guard cannot weaken validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict

SHRINKAGE_QC_FAILURE_REASONS: Tuple[str, ...] = (
    "SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE",
    "SLEEVE_BORE_OVALITY_EXCEEDED",
    "CROSS_ARCH_SPAN_DRIFT_EXCEEDED",
    "POST_CURE_WALL_TOO_THIN",
    "SLEEVE_AXIS_ANGULAR_DRIFT_EXCEEDED",
    "EMPTY_SLEEVE_SET",
)
SHRINKAGE_QC_FAILURE_REASON_SET: FrozenSet[str] = frozenset(SHRINKAGE_QC_FAILURE_REASONS)

_MIN_SHRINKAGE_PERCENT = 0.0
_MAX_SHRINKAGE_PERCENT_EXCL = 20.0
_MIN_CURE_BLEED_MM = -0.5
_MAX_CURE_BLEED_MM = 1.0
_MAX_ANGULAR_DRIFT_THRESHOLD_DEG = 90.0
_MAX_SLEEVES = 512

# Tight ULP-safe boundary epsilon (< 1e-11) absorbing float64 SE(3) 1000 mm roundoff
# (~1e-13) without admitting out-of-tolerance values.
_BOUNDARY_REL_EPS = 1e-12
_REVERIFY_REL_TOL = 1e-12
_COMPENSATION_RESIDUAL_LIMIT = 1e-12

_ALLOWED_NUMPY_SCALAR_TYPES = frozenset(
    {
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


class GuideShrinkageError(ValueError):
    """Fail-closed domain error for resin shrinkage modeling and QC validation."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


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
        raise GuideShrinkageError(str(exc)) from None


def _coerce_finite_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise GuideShrinkageError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_SCALAR_TYPES:
        raise GuideShrinkageError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GuideShrinkageError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out):
        raise GuideShrinkageError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(out)


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise GuideShrinkageError(f"{label}: INVALID_FLOAT_FIELD")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise GuideShrinkageError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise GuideShrinkageError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(value: object, label: str) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool ndarray of length 3 and return plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise GuideShrinkageError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]"),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise GuideShrinkageError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]"),  # type: ignore[index]
        )
    raise GuideShrinkageError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise GuideShrinkageError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]"),
        _require_exact_float(value[1], f"{label}[1]"),
        _require_exact_float(value[2], f"{label}[2]"),
    )


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-300 underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise GuideShrinkageError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise GuideShrinkageError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise GuideShrinkageError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/resin defaults)
# =============================================================================


def _validate_model_spec_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _MODEL_SPEC_FIELDS,
            label="model_spec",
            expected_type=ResinShrinkageModelSpec,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageError(str(exc)) from None
    _guard_identifier(raw["resin_profile_id"], "resin_profile_id")
    s_xy = _require_exact_float(raw["xy_shrinkage_percent"], "xy_shrinkage_percent")
    s_z = _require_exact_float(raw["z_shrinkage_percent"], "z_shrinkage_percent")
    b_xy = _require_exact_float(raw["xy_cure_bleed_mm"], "xy_cure_bleed_mm")
    b_z = _require_exact_float(raw["z_cure_bleed_mm"], "z_cure_bleed_mm")
    n_vec = _require_exact_vec3(raw["build_normal_lps"], "build_normal_lps")

    if not (_MIN_SHRINKAGE_PERCENT <= s_xy < _MAX_SHRINKAGE_PERCENT_EXCL):
        raise GuideShrinkageError("xy_shrinkage_percent: OUT_OF_RANGE")
    if not (_MIN_SHRINKAGE_PERCENT <= s_z < _MAX_SHRINKAGE_PERCENT_EXCL):
        raise GuideShrinkageError("z_shrinkage_percent: OUT_OF_RANGE")
    if not (_MIN_CURE_BLEED_MM <= b_xy <= _MAX_CURE_BLEED_MM):
        raise GuideShrinkageError("xy_cure_bleed_mm: OUT_OF_RANGE")
    if not (_MIN_CURE_BLEED_MM <= b_z <= _MAX_CURE_BLEED_MM):
        raise GuideShrinkageError("z_cure_bleed_mm: OUT_OF_RANGE")
    _safe_unit_vec3(n_vec, "build_normal_lps")
    return raw


def _validate_thresholds_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=GuidePrintToleranceThresholds,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageError(str(exc)) from None
    max_rad = _require_exact_float(raw["max_sleeve_bore_radial_error_mm"], "max_sleeve_bore_radial_error_mm")
    max_ov = _require_exact_float(raw["max_sleeve_bore_ovality_mm"], "max_sleeve_bore_ovality_mm")
    max_span = _require_exact_float(raw["max_cross_arch_span_drift_mm"], "max_cross_arch_span_drift_mm")
    min_wall = _require_exact_float(raw["min_post_cure_wall_thickness_mm"], "min_post_cure_wall_thickness_mm")
    max_ang = _require_exact_float(raw["max_angular_axis_drift_deg"], "max_angular_axis_drift_deg")

    if max_rad < 0.0:
        raise GuideShrinkageError("max_sleeve_bore_radial_error_mm: MUST_BE_NON_NEGATIVE")
    if max_ov < 0.0:
        raise GuideShrinkageError("max_sleeve_bore_ovality_mm: MUST_BE_NON_NEGATIVE")
    if max_span < 0.0:
        raise GuideShrinkageError("max_cross_arch_span_drift_mm: MUST_BE_NON_NEGATIVE")
    if min_wall <= 0.0:
        raise GuideShrinkageError("min_post_cure_wall_thickness_mm: MUST_BE_POSITIVE")
    if not (0.0 <= max_ang <= _MAX_ANGULAR_DRIFT_THRESHOLD_DEG):
        raise GuideShrinkageError("max_angular_axis_drift_deg: OUT_OF_RANGE")
    return raw


def _validate_sleeve_spec_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _SLEEVE_SPEC_FIELDS,
            label="sleeve",
            expected_type=SleeveBorePrintSpec,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageError(str(exc)) from None
    _guard_identifier(raw["site_id"], "site_id")
    _require_exact_vec3(raw["center_lps"], "center_lps")
    ax = _require_exact_vec3(raw["axis_lps"], "axis_lps")
    _safe_unit_vec3(ax, "axis_lps")
    rad = _require_exact_float(raw["nominal_bore_radius_mm"], "nominal_bore_radius_mm")
    wall = _require_exact_float(raw["nominal_wall_thickness_mm"], "nominal_wall_thickness_mm")
    if rad <= 0.0:
        raise GuideShrinkageError("nominal_bore_radius_mm: MUST_BE_POSITIVE")
    if wall <= 0.0:
        raise GuideShrinkageError("nominal_wall_thickness_mm: MUST_BE_POSITIVE")
    return raw


def _validate_measurement_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _MEASUREMENT_FIELDS,
            label="per_sleeve",
            expected_type=SleeveShrinkageMeasurement,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageError(str(exc)) from None
    _guard_identifier(raw["site_id"], "site_id")
    tilt = _require_exact_float(raw["tilt_to_build_normal_deg"], "tilt_to_build_normal_deg")
    r_nom = _require_exact_float(raw["nominal_bore_radius_mm"], "nominal_bore_radius_mm")
    r_min = _require_exact_float(raw["cured_bore_min_radius_mm"], "cured_bore_min_radius_mm")
    r_max = _require_exact_float(raw["cured_bore_max_radius_mm"], "cured_bore_max_radius_mm")
    r_err = _require_exact_float(raw["bore_radial_error_mm"], "bore_radial_error_mm")
    ov = _require_exact_float(raw["bore_ovality_mm"], "bore_ovality_mm")
    w_nom = _require_exact_float(raw["nominal_wall_thickness_mm"], "nominal_wall_thickness_mm")
    w_post = _require_exact_float(raw["post_cure_min_wall_thickness_mm"], "post_cure_min_wall_thickness_mm")
    ang = _require_exact_float(raw["axis_angular_drift_deg"], "axis_angular_drift_deg")
    cured_ax = _require_exact_vec3(raw["cured_axis_lps"], "cured_axis_lps")
    occ = _require_exact_bool(raw["bore_occluded"], "bore_occluded")

    if not (0.0 <= tilt <= 90.0 + _REVERIFY_REL_TOL):
        raise GuideShrinkageError("tilt_to_build_normal_deg: OUT_OF_RANGE")
    if r_nom <= 0.0 or w_nom <= 0.0:
        raise GuideShrinkageError("nominal_geometry: MUST_BE_POSITIVE")
    if r_min < 0.0 or r_max < r_min - _REVERIFY_REL_TOL:
        raise GuideShrinkageError("cured_bore_radii: INVALID_ORDERING")
    if r_err < 0.0 or ov < 0.0 or w_post < 0.0 or ang < 0.0 or ang > 90.0:
        raise GuideShrinkageError("per_sleeve_metrics: OUT_OF_RANGE")
    if occ is not (r_min <= 0.0):
        raise GuideShrinkageError("bore_occluded: INCONSISTENT_WITH_MIN_RADIUS")
    ax_norm = math.hypot(*cured_ax)
    if abs(ax_norm - 1.0) > 1e-9:
        raise GuideShrinkageError("cured_axis_lps: NOT_UNIT_VECTOR")
    return raw


@dataclass(frozen=True)
class ResinShrinkageModelSpec:
    """Explicit anisotropic SLA/DLP resin shrinkage & directional cure-bleed parameters.

    All parameters are mandatory caller inputs (no hardcoded resin or printer presets).
    - ``xy_shrinkage_percent``, ``z_shrinkage_percent`` in ``[0.0, 20.0)`` (%).
    - ``xy_cure_bleed_mm``, ``z_cure_bleed_mm`` in ``[-0.5, 1.0]`` (mm; positive = inward
      over-cure bleed narrowing internal bore, negative = under-cure / washout erosion).
    - ``build_normal_lps``: non-zero finite build-plate normal vector in ``CBCT_LPS``.
    """

    resin_profile_id: str
    xy_shrinkage_percent: float
    z_shrinkage_percent: float
    xy_cure_bleed_mm: float
    z_cure_bleed_mm: float
    build_normal_lps: Tuple[float, float, float]

    def __post_init__(self) -> None:
        if type(self) is not ResinShrinkageModelSpec:
            raise GuideShrinkageError("model_spec: SUBCLASS_FORBIDDEN")
        pid = _guard_identifier(self.resin_profile_id, "resin_profile_id")
        s_xy = _coerce_finite_float(self.xy_shrinkage_percent, "xy_shrinkage_percent")
        s_z = _coerce_finite_float(self.z_shrinkage_percent, "z_shrinkage_percent")
        b_xy = _coerce_finite_float(self.xy_cure_bleed_mm, "xy_cure_bleed_mm")
        b_z = _coerce_finite_float(self.z_cure_bleed_mm, "z_cure_bleed_mm")
        n_vec = _coerce_vec3(self.build_normal_lps, "build_normal_lps")
        object.__setattr__(self, "resin_profile_id", pid)
        object.__setattr__(self, "xy_shrinkage_percent", s_xy)
        object.__setattr__(self, "z_shrinkage_percent", s_z)
        object.__setattr__(self, "xy_cure_bleed_mm", b_xy)
        object.__setattr__(self, "z_cure_bleed_mm", b_z)
        object.__setattr__(self, "build_normal_lps", n_vec)
        _validate_model_spec_raw(self)

    def validate(self) -> None:
        _validate_model_spec_raw(self)


@dataclass(frozen=True)
class GuidePrintToleranceThresholds:
    """Explicit print-tolerance acceptance thresholds supplied by caller/clinician."""

    max_sleeve_bore_radial_error_mm: float
    max_sleeve_bore_ovality_mm: float
    max_cross_arch_span_drift_mm: float
    min_post_cure_wall_thickness_mm: float
    max_angular_axis_drift_deg: float

    def __post_init__(self) -> None:
        if type(self) is not GuidePrintToleranceThresholds:
            raise GuideShrinkageError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "max_sleeve_bore_radial_error_mm",
            _coerce_finite_float(self.max_sleeve_bore_radial_error_mm, "max_sleeve_bore_radial_error_mm"),
        )
        object.__setattr__(
            self,
            "max_sleeve_bore_ovality_mm",
            _coerce_finite_float(self.max_sleeve_bore_ovality_mm, "max_sleeve_bore_ovality_mm"),
        )
        object.__setattr__(
            self,
            "max_cross_arch_span_drift_mm",
            _coerce_finite_float(self.max_cross_arch_span_drift_mm, "max_cross_arch_span_drift_mm"),
        )
        object.__setattr__(
            self,
            "min_post_cure_wall_thickness_mm",
            _coerce_finite_float(self.min_post_cure_wall_thickness_mm, "min_post_cure_wall_thickness_mm"),
        )
        object.__setattr__(
            self,
            "max_angular_axis_drift_deg",
            _coerce_finite_float(self.max_angular_axis_drift_deg, "max_angular_axis_drift_deg"),
        )
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class SleeveBorePrintSpec:
    """Nominal sleeve-bore geometry in ``CBCT_LPS`` (mm)."""

    site_id: str
    center_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    nominal_bore_radius_mm: float
    nominal_wall_thickness_mm: float

    def __post_init__(self) -> None:
        if type(self) is not SleeveBorePrintSpec:
            raise GuideShrinkageError("sleeve: SUBCLASS_FORBIDDEN")
        sid = _guard_identifier(self.site_id, "site_id")
        ctr = _coerce_vec3(self.center_lps, "center_lps")
        ax = _coerce_vec3(self.axis_lps, "axis_lps")
        rad = _coerce_finite_float(self.nominal_bore_radius_mm, "nominal_bore_radius_mm")
        wall = _coerce_finite_float(self.nominal_wall_thickness_mm, "nominal_wall_thickness_mm")
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "center_lps", ctr)
        object.__setattr__(self, "axis_lps", ax)
        object.__setattr__(self, "nominal_bore_radius_mm", rad)
        object.__setattr__(self, "nominal_wall_thickness_mm", wall)
        _validate_sleeve_spec_raw(self)

    def validate(self) -> None:
        _validate_sleeve_spec_raw(self)


@dataclass(frozen=True)
class SleeveShrinkageMeasurement:
    """Exact per-sleeve analytical cured cross-section, wall, and axis-drift telemetry."""

    site_id: str
    tilt_to_build_normal_deg: float
    nominal_bore_radius_mm: float
    cured_bore_min_radius_mm: float
    cured_bore_max_radius_mm: float
    bore_radial_error_mm: float
    bore_ovality_mm: float
    nominal_wall_thickness_mm: float
    post_cure_min_wall_thickness_mm: float
    axis_angular_drift_deg: float
    cured_axis_lps: Tuple[float, float, float]
    bore_occluded: bool

    def __post_init__(self) -> None:
        if type(self) is not SleeveShrinkageMeasurement:
            raise GuideShrinkageError("per_sleeve: SUBCLASS_FORBIDDEN")
        _validate_measurement_raw(self)

    def validate(self) -> None:
        _validate_measurement_raw(self)


@dataclass(frozen=True)
class GuideResinShrinkageQC:
    """Self-verifying surgical guide resin-shrinkage, ovality & cross-arch span QC report."""

    guide_id: str
    model_spec: ResinShrinkageModelSpec
    thresholds: GuidePrintToleranceThresholds
    precompensated: bool
    sleeves: Tuple[SleeveBorePrintSpec, ...]
    per_sleeve: Tuple[SleeveShrinkageMeasurement, ...]
    n_sleeves: int
    n_pairs: int
    max_bore_radial_error_mm: Optional[float]
    max_bore_ovality_mm: Optional[float]
    max_cross_arch_span_drift_mm: Optional[float]
    min_post_cure_wall_thickness_mm: Optional[float]
    max_angular_axis_drift_deg: Optional[float]
    max_nominal_cross_arch_span_mm: Optional[float]
    compensation_residual_norm: float
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    printer_calibration_verified: bool = False

    def __post_init__(self) -> None:
        if type(self) is not GuideResinShrinkageQC:
            raise GuideShrinkageError("guide_shrinkage_qc: SUBCLASS_FORBIDDEN")
        GuideResinShrinkageQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _validate_strict_dataclass_dict(
                self,
                _QC_FIELDS,
                label="guide_shrinkage_qc",
                expected_type=GuideResinShrinkageQC,
            )
        except PhiF06GuardError as exc:
            raise GuideShrinkageError(str(exc)) from None

        _guard_identifier(raw["guide_id"], "guide_id")

        ms = raw["model_spec"]
        _validate_model_spec_raw(ms)

        th = raw["thresholds"]
        _validate_thresholds_raw(th)

        precomp = _require_exact_bool(raw["precompensated"], "precompensated")

        raw_sleeves = raw["sleeves"]
        if type(raw_sleeves) is not tuple or len(raw_sleeves) > _MAX_SLEEVES:
            raise GuideShrinkageError("sleeves: INVALID_TUPLE_OR_EXCEEDS_MAX")
        seen_ids: set[str] = set()
        for idx, sl in enumerate(raw_sleeves):
            sl_dict = _validate_sleeve_spec_raw(sl)
            sid = sl_dict["site_id"]
            if sid in seen_ids:
                raise GuideShrinkageError("sleeves: DUPLICATE_SITE_ID")
            seen_ids.add(sid)

        raw_per = raw["per_sleeve"]
        if type(raw_per) is not tuple or len(raw_per) != len(raw_sleeves):
            raise GuideShrinkageError("per_sleeve: LENGTH_MISMATCH")
        for idx, pm in enumerate(raw_per):
            _validate_measurement_raw(pm)

        n_sleeves = _require_exact_int(raw["n_sleeves"], "n_sleeves")
        n_pairs = _require_exact_int(raw["n_pairs"], "n_pairs")
        comp_res = _require_exact_float(raw["compensation_residual_norm"], "compensation_residual_norm")

        try:
            reasons = _validate_closed_failure_reasons(
                raw["failure_reasons"],
                SHRINKAGE_QC_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise GuideShrinkageError(str(exc)) from None

        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise GuideShrinkageError("status: INVALID_STATUS")
        passed = _require_exact_bool(raw["passed"], "passed")

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise GuideShrinkageError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise GuideShrinkageError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise GuideShrinkageError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise GuideShrinkageError("review_mode: MUST_BE_DRAFT_AI")
        if raw["requires_doctor_confirmation"] is not True:
            raise GuideShrinkageError("requires_doctor_confirmation: MUST_BE_TRUE")
        if raw["printer_calibration_verified"] is not False:
            raise GuideShrinkageError("printer_calibration_verified: MUST_BE_FALSE")

        # Full independent recomputation from (model_spec, thresholds, precompensated, sleeves)
        # defeats every forged-PASS, threshold-nudge, or dropped-sleeve attack.
        exp = _compute_shrinkage_core(raw_sleeves, ms, th, precomp)

        if n_sleeves != exp["n_sleeves"] or n_pairs != exp["n_pairs"]:
            raise GuideShrinkageError("counts: MISMATCH_RECOMPUTED")
        if not _float_matches(comp_res, exp["compensation_residual_norm"]) or comp_res >= _COMPENSATION_RESIDUAL_LIMIT:
            raise GuideShrinkageError("compensation_residual_norm: MISMATCH_OR_EXCEEDED")

        metric_keys = (
            "max_bore_radial_error_mm",
            "max_bore_ovality_mm",
            "max_cross_arch_span_drift_mm",
            "min_post_cure_wall_thickness_mm",
            "max_angular_axis_drift_deg",
            "max_nominal_cross_arch_span_mm",
        )
        for key in metric_keys:
            actual_val = raw[key]
            exp_val = exp[key]
            if exp_val is None:
                if actual_val is not None:
                    raise GuideShrinkageError(f"{key}: MUST_BE_NONE_WHEN_EMPTY")
            else:
                a_f = _require_exact_float(actual_val, key)
                if not _float_matches(a_f, exp_val):
                    raise GuideShrinkageError(f"{key}: MISMATCH_RECOMPUTED")

        for idx, (actual_m, exp_m) in enumerate(zip(raw_per, exp["per_sleeve"])):
            am = object.__getattribute__(actual_m, "__dict__")
            em = object.__getattribute__(exp_m, "__dict__")
            if am["site_id"] != em["site_id"] or am["bore_occluded"] is not em["bore_occluded"]:
                raise GuideShrinkageError(f"per_sleeve[{idx}]: MISMATCH_RECOMPUTED")
            for fkey in (
                "tilt_to_build_normal_deg",
                "nominal_bore_radius_mm",
                "cured_bore_min_radius_mm",
                "cured_bore_max_radius_mm",
                "bore_radial_error_mm",
                "bore_ovality_mm",
                "nominal_wall_thickness_mm",
                "post_cure_min_wall_thickness_mm",
                "axis_angular_drift_deg",
            ):
                if not _float_matches(am[fkey], em[fkey]):
                    raise GuideShrinkageError(f"per_sleeve[{idx}].{fkey}: MISMATCH_RECOMPUTED")
            for c_idx in range(3):
                if not _float_matches(am["cured_axis_lps"][c_idx], em["cured_axis_lps"][c_idx]):
                    raise GuideShrinkageError(f"per_sleeve[{idx}].cured_axis_lps: MISMATCH_RECOMPUTED")

        if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
            raise GuideShrinkageError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")


_MODEL_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ResinShrinkageModelSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuidePrintToleranceThresholds))
_SLEEVE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveBorePrintSpec))
_MEASUREMENT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveShrinkageMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideResinShrinkageQC))


# =============================================================================
# Exact Linear Anisotropic Shrinkage & Inverse Pre-Compensation Maps
# =============================================================================


def _linear_deformation_and_inverse(
    model_spec: ResinShrinkageModelSpec,
) -> Tuple[np.ndarray, np.ndarray, float, Tuple[float, float, float], float, float]:
    """Build exact F, F^{-1}, and verify max|F @ F^{-1} - I| < 1e-12."""
    ms = object.__getattribute__(model_spec, "__dict__")
    n_hat = _safe_unit_vec3(ms["build_normal_lps"], "build_normal_lps")
    s_xy = ms["xy_shrinkage_percent"] / 100.0
    s_z = ms["z_shrinkage_percent"] / 100.0
    lam_xy = 1.0 - s_xy
    lam_z = 1.0 - s_z

    n_arr = np.asarray(n_hat, dtype=np.float64)
    nn_t = np.outer(n_arr, n_arr)
    eye3 = np.eye(3, dtype=np.float64)

    f_mat = lam_xy * eye3 + (lam_z - lam_xy) * nn_t
    inv_lam_xy = 1.0 / lam_xy
    inv_lam_z = 1.0 / lam_z
    f_inv = inv_lam_xy * eye3 + (inv_lam_z - inv_lam_xy) * nn_t

    if not (np.all(np.isfinite(f_mat)) and np.all(np.isfinite(f_inv))):
        raise GuideShrinkageError("shrinkage_matrix: NON_FINITE_ENTRIES")
    residual = float(np.max(np.abs(f_mat @ f_inv - eye3)))
    if not math.isfinite(residual) or residual >= _COMPENSATION_RESIDUAL_LIMIT:
        raise GuideShrinkageError("compensation_residual: EXCEEDS_1E_12")
    return f_mat, f_inv, _clean_zero(residual), n_hat, s_xy, s_z


def predict_cured_geometry_transform(
    model_spec: ResinShrinkageModelSpec,
    anchor_lps: Tuple[float, float, float],
) -> np.ndarray:
    """Return the exact 4x4 homogeneous anisotropic resin contraction matrix around ``anchor_lps``.

    Computes ``F = (1 - s_xy)(I - n n^T) + (1 - s_z)(n n^T)`` in the build-plate frame and
    maps ``x -> anchor + F (x - anchor) = F x + (I - F) anchor`` using the cancellation-free
    translation ``(I - F) anchor = s_xy * anchor + (s_z - s_xy) * (anchor . n) * n``.
    100% ``SE(3) 1000 mm`` equivariant when both ``anchor_lps`` and ``build_normal_lps``
    transform rigidly together.
    """
    _validate_model_spec_raw(model_spec)
    anchor = _coerce_vec3(anchor_lps, "anchor_lps")

    f_mat, _f_inv, _res, n_hat, s_xy, s_z = _linear_deformation_and_inverse(model_spec)
    a_dot_n = _dot3(anchor, n_hat)
    if not math.isfinite(a_dot_n):
        raise GuideShrinkageError("anchor_lps: DOT_PRODUCT_OVERFLOW")
    delta_s = s_z - s_xy
    tx = s_xy * anchor[0] + delta_s * a_dot_n * n_hat[0]
    ty = s_xy * anchor[1] + delta_s * a_dot_n * n_hat[1]
    tz = s_xy * anchor[2] + delta_s * a_dot_n * n_hat[2]
    if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz)):
        raise GuideShrinkageError("anchor_lps: TRANSLATION_OVERFLOW")

    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = f_mat
    out[0, 3] = _clean_zero(tx)
    out[1, 3] = _clean_zero(ty)
    out[2, 3] = _clean_zero(tz)
    return out


def compute_inverse_shrinkage_compensation_matrix(
    model_spec: ResinShrinkageModelSpec,
) -> np.ndarray:
    """Return the exact 3x3 analytical inverse pre-scaling matrix ``F^{-1}``.

    Satisfies ``F^{-1} = (1 - s_xy)^{-1}(I - n n^T) + (1 - s_z)^{-1}(n n^T)`` and verifies
    ``max|F @ F^{-1} - I| < 1e-12`` before returning.
    """
    _validate_model_spec_raw(model_spec)
    _f_mat, f_inv, _res, _n_hat, _s_xy, _s_z = _linear_deformation_and_inverse(model_spec)
    return f_inv.copy()


# =============================================================================
# Exact Analytical Bore Ovality, Fit Error, Wall Thickness & Cross-Arch Span Core
# =============================================================================


def _compute_shrinkage_core(
    sleeves: Tuple[SleeveBorePrintSpec, ...],
    model_spec: ResinShrinkageModelSpec,
    thresholds: GuidePrintToleranceThresholds,
    precompensated: bool,
) -> Dict[str, object]:
    _f_mat, _f_inv, comp_res, n_hat, s_xy_raw, s_z_raw = _linear_deformation_and_inverse(model_spec)
    ms = object.__getattribute__(model_spec, "__dict__")
    th = object.__getattribute__(thresholds, "__dict__")

    b_xy = ms["xy_cure_bleed_mm"]
    b_z = ms["z_cure_bleed_mm"]

    # When precompensated=True, F @ F^{-1} = I (verified < 1e-12) restores linear shrinkage
    # identically to 0 while leaving constant-mm directional cure bleed (b_xy, b_z) intact.
    s_xy = 0.0 if precompensated else s_xy_raw
    s_z = 0.0 if precompensated else s_z_raw
    lam_xy = 1.0 - s_xy
    lam_z = 1.0 - s_z

    n_sleeves = len(sleeves)
    if n_sleeves == 0:
        return {
            "n_sleeves": 0,
            "n_pairs": 0,
            "per_sleeve": (),
            "max_bore_radial_error_mm": None,
            "max_bore_ovality_mm": None,
            "max_cross_arch_span_drift_mm": None,
            "min_post_cure_wall_thickness_mm": None,
            "max_angular_axis_drift_deg": None,
            "max_nominal_cross_arch_span_mm": None,
            "compensation_residual_norm": comp_res,
            "failure_reasons": ("EMPTY_SLEEVE_SET",),
            "passed": False,
            "status": "FAIL",
        }

    measurements: List[SleeveShrinkageMeasurement] = []
    centers: List[Tuple[float, float, float]] = []
    any_occluded = False

    max_rad_err = 0.0
    max_ovality = 0.0
    min_wall_post = math.inf
    max_ang_drift = 0.0

    for sl in sleeves:
        sd = object.__getattribute__(sl, "__dict__")
        sid = sd["site_id"]
        center = sd["center_lps"]
        u_hat = _safe_unit_vec3(sd["axis_lps"], "axis_lps")
        r0 = sd["nominal_bore_radius_mm"]
        w0 = sd["nominal_wall_thickness_mm"]
        centers.append(center)

        cos_t = _dot3(u_hat, n_hat)
        sin_t = math.hypot(*_cross3(u_hat, n_hat))
        tilt_deg = math.degrees(math.atan2(sin_t, abs(cos_t)))
        cos2 = cos_t * cos_t
        sin2 = sin_t * sin_t

        # Exact cured axis direction u' = F u / ||F u|| (cancellation-free, SE(3)-covariant)
        rho = math.hypot(lam_xy * sin_t, lam_z * cos_t)
        if precompensated or (s_xy == s_z):
            cured_u = u_hat
            ang_drift_deg = 0.0
            sin2_cured = sin2
            cos2_cured = cos2
        else:
            delta_lam = lam_z - lam_xy
            vx = lam_xy * u_hat[0] + delta_lam * cos_t * n_hat[0]
            vy = lam_xy * u_hat[1] + delta_lam * cos_t * n_hat[1]
            vz = lam_xy * u_hat[2] + delta_lam * cos_t * n_hat[2]
            cured_u = _safe_unit_vec3((vx, vy, vz), "cured_axis_lps")
            # Exact acute drift angle via atan2(||u x u'||, u . u') (full 53-bit precision near 0)
            u_dot_up = (lam_xy * sin2 + lam_z * cos2) / rho
            u_cross_up = abs(s_z - s_xy) * sin_t * abs(cos_t) / rho
            ang_drift_deg = math.degrees(math.atan2(u_cross_up, u_dot_up))
            cos_tp = _dot3(cured_u, n_hat)
            sin_tp = math.hypot(*_cross3(cured_u, n_hat))
            cos2_cured = cos_tp * cos_tp
            sin2_cured = sin_tp * sin_tp

        # Exact normal-plane principal linear scale factors (a1 along XY e1, a2 along tilt-plane e2')
        alpha_1 = lam_xy
        alpha_2 = (lam_xy * lam_z) / rho

        # Directional cure bleed along principal normal cross-section axes (symmetric tensor B)
        b_1 = b_xy
        b_2 = b_xy * cos2_cured + b_z * sin2_cured

        # Exact cancellation-free bore radial shifts (r_k - r0) and principal semi-axis difference
        a1_minus_r0 = -r0 * s_xy
        a2_scale_delta = (
            lam_xy * lam_xy * s_z * (2.0 - s_z) * sin2
            + lam_z * lam_z * s_xy * (2.0 - s_xy) * cos2
        ) / (rho * (lam_xy * lam_z + rho))
        a2_minus_r0 = -r0 * a2_scale_delta

        dr_1 = a1_minus_r0 - b_1
        dr_2 = a2_minus_r0 - b_2
        r1_raw = r0 + dr_1
        r2_raw = r0 + dr_2

        # Exact cancellation-free (a1_lin - a2_lin) + (b2 - b1)
        a1_minus_a2_ratio = (lam_xy * (lam_xy + lam_z) * (s_z - s_xy) * sin2) / (rho * (rho + lam_z))
        a1_minus_a2 = r0 * a1_minus_a2_ratio
        r1_minus_r2 = a1_minus_a2 + (b_z - b_xy) * sin2_cured

        if not (math.isfinite(r1_raw) and math.isfinite(r2_raw) and math.isfinite(r1_minus_r2)):
            raise GuideShrinkageError("sleeve_metrics: NON_FINITE_COMPUTED_VALUE")

        occluded = (r1_raw <= 0.0) or (r2_raw <= 0.0)
        if occluded:
            any_occluded = True
        r_min = max(0.0, min(r1_raw, r2_raw))
        r_max = max(0.0, max(r1_raw, r2_raw))
        # Radial fit error uses raw (unclamped) inward/outward shift so occluded bores cannot under-report.
        bore_rad_err = max(abs(dr_1), abs(dr_2))
        bore_ovality = 2.0 * abs(r1_minus_r2)

        # Exact concave minimum of directional cylindrical wall thickness over azimuth phi in [0, 2*pi):
        # inner & outer surfaces both erode by max(0, -b_k) under washout; positive flash b_k > 0 is never
        # credited as structural wall strength (fail closed).
        w1 = max(0.0, w0 * alpha_1 - 2.0 * max(0.0, -b_1))
        w2 = max(0.0, w0 * alpha_2 - 2.0 * max(0.0, -b_2))
        w_post = min(w1, w2)

        if not (
            math.isfinite(r_min)
            and math.isfinite(r_max)
            and math.isfinite(bore_rad_err)
            and math.isfinite(bore_ovality)
            and math.isfinite(w_post)
            and math.isfinite(ang_drift_deg)
            and math.isfinite(tilt_deg)
        ):
            raise GuideShrinkageError("sleeve_metrics: NON_FINITE_COMPUTED_VALUE")

        meas = SleeveShrinkageMeasurement(
            site_id=sid,
            tilt_to_build_normal_deg=_clean_zero(tilt_deg),
            nominal_bore_radius_mm=r0,
            cured_bore_min_radius_mm=_clean_zero(r_min),
            cured_bore_max_radius_mm=_clean_zero(r_max),
            bore_radial_error_mm=_clean_zero(bore_rad_err),
            bore_ovality_mm=_clean_zero(bore_ovality),
            nominal_wall_thickness_mm=w0,
            post_cure_min_wall_thickness_mm=_clean_zero(w_post),
            axis_angular_drift_deg=_clean_zero(ang_drift_deg),
            cured_axis_lps=cured_u,
            bore_occluded=occluded,
        )
        measurements.append(meas)

        if bore_rad_err > max_rad_err:
            max_rad_err = bore_rad_err
        if bore_ovality > max_ovality:
            max_ovality = bore_ovality
        if w_post < min_wall_post:
            min_wall_post = w_post
        if ang_drift_deg > max_ang_drift:
            max_ang_drift = ang_drift_deg

    # Exact pairwise cross-arch span distortion (translation- and SE(3)-invariant, cancellation-free)
    n_pairs = (n_sleeves * (n_sleeves - 1)) // 2
    max_span_drift = 0.0
    max_nom_span = 0.0
    for i in range(n_sleeves):
        ci = centers[i]
        for j in range(i + 1, n_sleeves):
            cj = centers[j]
            dx = cj[0] - ci[0]
            dy = cj[1] - ci[1]
            dz = cj[2] - ci[2]
            if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
                raise GuideShrinkageError("center_lps: PAIRWISE_DIFFERENCE_OVERFLOW")
            d_nom = math.hypot(dx, dy, dz)
            if not math.isfinite(d_nom):
                raise GuideShrinkageError("center_lps: PAIRWISE_SPAN_OVERFLOW")
            if d_nom > max_nom_span:
                max_nom_span = d_nom
            if d_nom == 0.0 or precompensated or (s_xy == 0.0 and s_z == 0.0):
                drift = 0.0
            else:
                d_hat = _safe_unit_vec3((dx, dy, dz), "pairwise_span")
                c_p = _dot3(d_hat, n_hat)
                s_p = math.hypot(*_cross3(d_hat, n_hat))
                scale_p = math.hypot(lam_xy * s_p, lam_z * c_p)
                drift_ratio = (
                    s_xy * (2.0 - s_xy) * s_p * s_p + s_z * (2.0 - s_z) * c_p * c_p
                ) / (1.0 + scale_p)
                drift = d_nom * drift_ratio
                if not math.isfinite(drift):
                    raise GuideShrinkageError("span_drift: NON_FINITE_RESULT")
            if drift > max_span_drift:
                max_span_drift = drift

    # Closed canonical failure reasons with ULP-safe boundary comparison
    reasons: List[str] = []
    if any_occluded or (
        max_rad_err > th["max_sleeve_bore_radial_error_mm"] + _boundary_tol(th["max_sleeve_bore_radial_error_mm"])
    ):
        reasons.append("SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE")
    if max_ovality > th["max_sleeve_bore_ovality_mm"] + _boundary_tol(th["max_sleeve_bore_ovality_mm"]):
        reasons.append("SLEEVE_BORE_OVALITY_EXCEEDED")
    if max_span_drift > th["max_cross_arch_span_drift_mm"] + _boundary_tol(th["max_cross_arch_span_drift_mm"]):
        reasons.append("CROSS_ARCH_SPAN_DRIFT_EXCEEDED")
    if min_wall_post < th["min_post_cure_wall_thickness_mm"] - _boundary_tol(th["min_post_cure_wall_thickness_mm"]):
        reasons.append("POST_CURE_WALL_TOO_THIN")
    if max_ang_drift > th["max_angular_axis_drift_deg"] + _boundary_tol(th["max_angular_axis_drift_deg"]):
        reasons.append("SLEEVE_AXIS_ANGULAR_DRIFT_EXCEEDED")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "n_sleeves": n_sleeves,
        "n_pairs": n_pairs,
        "per_sleeve": tuple(measurements),
        "max_bore_radial_error_mm": _clean_zero(max_rad_err),
        "max_bore_ovality_mm": _clean_zero(max_ovality),
        "max_cross_arch_span_drift_mm": _clean_zero(max_span_drift),
        "min_post_cure_wall_thickness_mm": _clean_zero(min_wall_post),
        "max_angular_axis_drift_deg": _clean_zero(max_ang_drift),
        "max_nominal_cross_arch_span_mm": _clean_zero(max_nom_span),
        "compensation_residual_norm": comp_res,
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def evaluate_guide_resin_shrinkage_qc(
    sleeves: Sequence[SleeveBorePrintSpec],
    *,
    model_spec: ResinShrinkageModelSpec,
    thresholds: GuidePrintToleranceThresholds,
    precompensated: bool = False,
    guide_id: str = "GDE-46",
) -> GuideResinShrinkageQC:
    """Evaluate anisotropic SLA/DLP resin shrinkage, bore ovality, wall, and cross-arch span QC.

    - Fail-closed on empty sleeve sets (returns ``status="FAIL"``, ``passed=False``,
      ``failure_reasons=("EMPTY_SLEEVE_SET",)``, and ``None`` aggregate metrics).
    - When ``precompensated=True``, applies the exact inverse linear pre-scaling ``F^{-1}``
      prior to curing (restoring nominal cross-arch spans and axis angles while preserving
      non-scalable constant-mm directional cure-bleed radial checks).
    """
    clean_guide_id = _guard_identifier(guide_id, "guide_id")
    _validate_model_spec_raw(model_spec)
    _validate_thresholds_raw(thresholds)

    if type(precompensated) is not bool:
        raise GuideShrinkageError("precompensated: INVALID_BOOL_TYPE")

    if isinstance(sleeves, (str, bytes, bytearray, Mapping)) or not isinstance(sleeves, AbcSequence):
        raise GuideShrinkageError("sleeves: INVALID_SEQUENCE")
    n_in = len(sleeves)
    if n_in > _MAX_SLEEVES:
        raise GuideShrinkageError("sleeves: EXCEEDS_MAX_COUNT")

    validated_sleeves: List[SleeveBorePrintSpec] = []
    seen_ids: set[str] = set()
    for idx in range(n_in):
        item = sleeves[idx]
        sl_dict = _validate_sleeve_spec_raw(item)
        sid = sl_dict["site_id"]
        if sid in seen_ids:
            raise GuideShrinkageError("sleeves: DUPLICATE_SITE_ID")
        seen_ids.add(sid)
        validated_sleeves.append(item)

    sleeves_tuple = tuple(validated_sleeves)
    core = _compute_shrinkage_core(sleeves_tuple, model_spec, thresholds, precompensated)
    return GuideResinShrinkageQC(
        guide_id=clean_guide_id,
        model_spec=model_spec,
        thresholds=thresholds,
        precompensated=precompensated,
        sleeves=sleeves_tuple,
        per_sleeve=core["per_sleeve"],  # type: ignore[arg-type]
        n_sleeves=core["n_sleeves"],  # type: ignore[arg-type]
        n_pairs=core["n_pairs"],  # type: ignore[arg-type]
        max_bore_radial_error_mm=core["max_bore_radial_error_mm"],  # type: ignore[arg-type]
        max_bore_ovality_mm=core["max_bore_ovality_mm"],  # type: ignore[arg-type]
        max_cross_arch_span_drift_mm=core["max_cross_arch_span_drift_mm"],  # type: ignore[arg-type]
        min_post_cure_wall_thickness_mm=core["min_post_cure_wall_thickness_mm"],  # type: ignore[arg-type]
        max_angular_axis_drift_deg=core["max_angular_axis_drift_deg"],  # type: ignore[arg-type]
        max_nominal_cross_arch_span_mm=core["max_nominal_cross_arch_span_mm"],  # type: ignore[arg-type]
        compensation_residual_norm=core["compensation_residual_norm"],  # type: ignore[arg-type]
        status=core["status"],  # type: ignore[arg-type]
        passed=core["passed"],  # type: ignore[arg-type]
        failure_reasons=core["failure_reasons"],  # type: ignore[arg-type]
    )
