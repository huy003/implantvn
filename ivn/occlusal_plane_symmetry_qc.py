"""V2-150 (BSP-M5-11 / BSP-M7-14): Prosthetic occlusal-plane cant, sagittal pitch,
dental midline shift & cant, bilateral Curve-of-Spee depth, and contralateral
arch-symmetry RMS esthetic planning QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical, esthetic, or vendor tolerance defaults: every cranial
  frame axis, dental midline point, arch landmark, and acceptance threshold MUST
  be supplied explicitly by the caller.
- Never claims clinical approval (``evidence_tier="ESTIMATED"``,
  ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``,
  ``phi_free=True``, ``not_for_clinical_use=True``).
- 100% ``SE(3) 1000 mm`` invariant (< 1e-11) and landmark-permutation invariant;
  cranial frame direction norms are scale-guarded against ``1e200`` and subnormal
  ``1e-320`` vectors and verified as a right-handed anatomical LPS basis
  ``[L, -A, S]`` via ``ivn.frames.assert_rigid``.
- Uses the canonical PHI/F06 guard plus local DICOM and joined-label checks
  shared with the diagnostics wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import math
from re import compile as _compile_pattern
from typing import Dict, Final, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from ivn.frames import FrameError as _FrameError, assert_rigid as _assert_rigid
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "OcclusalPlaneSymmetryError",
    "OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS",
    "OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASON_SET",
    "VALID_ADULT_FDI_TEETH",
    "VALID_ARCH_SIDES",
    "CranialReferenceFrameSpec",
    "ArchLandmarkPointSpec",
    "DentalMidlineSpec",
    "OcclusalPlaneSymmetryThresholds",
    "BilateralPairSymmetryMeasurement",
    "OcclusalPlaneSymmetryQC",
    "evaluate_occlusal_plane_symmetry_qc",
]

# Bound module-load guard and stdlib references so post-import monkeypatching
# cannot weaken validation or recomputation.
_PhiF06GuardError = PhiF06GuardError
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_unicodedata_normalize = unicodedata.normalize

OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS: Tuple[str, ...] = (
    "INSUFFICIENT_ARCH_LANDMARKS",
    "MISSING_BILATERAL_PAIRS",
    "OCCLUSAL_CANT_EXCEEDED",
    "OCCLUSAL_PITCH_EXCEEDED",
    "DENTAL_MIDLINE_SHIFT_EXCEEDED",
    "DENTAL_MIDLINE_CANT_EXCEEDED",
    "CURVE_OF_SPEE_OUT_OF_RANGE",
    "BILATERAL_ARCH_ASYMMETRY_EXCEEDED",
    "OCCLUSAL_PLANE_NONPLANARITY_EXCEEDED",
)
OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASON_SET: FrozenSet[str] = frozenset(
    OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS
)

_UPPER_RIGHT_FDI: FrozenSet[int] = frozenset(range(11, 19))
_UPPER_LEFT_FDI: FrozenSet[int] = frozenset(range(21, 29))
_LOWER_LEFT_FDI: FrozenSet[int] = frozenset(range(31, 39))
_LOWER_RIGHT_FDI: FrozenSet[int] = frozenset(range(41, 49))
_UPPER_FDI: FrozenSet[int] = _UPPER_RIGHT_FDI | _UPPER_LEFT_FDI
_LOWER_FDI: FrozenSet[int] = _LOWER_RIGHT_FDI | _LOWER_LEFT_FDI
VALID_ADULT_FDI_TEETH: FrozenSet[int] = _UPPER_FDI | _LOWER_FDI
VALID_ARCH_SIDES: FrozenSet[str] = frozenset({"left", "right"})

_MAX_LANDMARKS = 256
_MAX_ANGLE_THRESHOLD_DEG = 90.0
_FRAME_ORTHO_TOL = 1e-6
_MIN_MIDLINE_SEGMENT_MM = 1e-6
_MIN_MIDLINE_FRONTAL_PROJ_MM = 1e-9
_MIN_PLANE_SPAN_MM = 1e-6
_MIN_SPEE_AP_SPAN_MM = 1e-6
# Numerical resolution for rigid-transform roundoff, independent of caller limits.
_GEOMETRY_EPS = 1e-9

# Scale-aware ULP boundary consistency (1e-9 * max(1.0, abs(thr))).
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-11

_ALLOWED_NUMPY_FLOAT_TYPES = frozenset(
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
_ALLOWED_NUMPY_INT_TYPES = frozenset(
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


class OcclusalPlaneSymmetryError(ValueError):
    """Fail-closed zero-echo domain error for occlusal-plane & arch-symmetry QC."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _canonical_id_key(identifier: str) -> str:
    """Canonical NFC/NFD/NFKC + case-folded collision key for duplicate ID rejection."""
    return _unicodedata_normalize("NFKC", identifier).strip().casefold()


# Both parts of a numeric DICOM tag may have a hex prefix.
_DICOM_TAG: Final = _compile_pattern(
    r"(?:0x)?(?:00(?:02|08|10|12|16|18|20|28|32|38|40|42)|3006)[\W_]*(?:0x)?[0-9a-f]{4}"
)
# Preserve word boundaries and case for HU/GV compounds, including Vietnamese
# syllables such as "khu" and "thu". Bone grades can be written with separators.
_GLUED_F06: Final = _compile_pattern(
    r"(?-i:(?<![A-Za-z])(?!(?:[CcKkNnPpTt]|[Aa]rc)hu(?![a-z]))[A-Za-z][a-z]+(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))"
    r"|(?i:d[\W_]*[1-5][\W_]*b[\W_]*o[\W_]*n[\W_]*e)"
)


def _check_identifier_markers(
    identifier: str, field_name: str, *, _dicom=_DICOM_TAG.search, _density=_GLUED_F06.search
) -> None:
    """Bind both searches at import for ingress and independent revalidation."""
    normalized = _unicodedata_normalize("NFKC", identifier)
    if _dicom(normalized.casefold()):
        raise _PhiF06GuardError(f"{field_name}: PHI_MARKER_DETECTED")
    if _density(normalized):
        raise _PhiF06GuardError(f"{field_name}: F06_DENSITY_CLAIM_DETECTED")


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        clean = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
        _check_identifier_markers(clean, field_name)
        return clean
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryError(str(exc)) from None


def _coerce_finite_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise OcclusalPlaneSymmetryError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_FLOAT_TYPES:
        raise OcclusalPlaneSymmetryError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise OcclusalPlaneSymmetryError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out):
        raise OcclusalPlaneSymmetryError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(out)


def _coerce_exact_int(value: object, label: str) -> int:
    """Accept exact Python int or concrete NumPy integer scalar (reject bool/float/subclasses)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise OcclusalPlaneSymmetryError(f"{label}: INVALID_INT_TYPE")
    if vtype is int:
        return value  # type: ignore[return-value]
    if vtype in _ALLOWED_NUMPY_INT_TYPES:
        return int(value)  # type: ignore[arg-type]
    raise OcclusalPlaneSymmetryError(f"{label}: INVALID_INT_TYPE")


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise OcclusalPlaneSymmetryError(f"{label}: INVALID_FLOAT_FIELD")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise OcclusalPlaneSymmetryError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise OcclusalPlaneSymmetryError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(value: object, label: str) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool ndarray of length 3 and return plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise OcclusalPlaneSymmetryError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]"),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise OcclusalPlaneSymmetryError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]"),  # type: ignore[index]
        )
    raise OcclusalPlaneSymmetryError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise OcclusalPlaneSymmetryError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]"),
        _require_exact_float(value[1], f"{label}[1]"),
        _require_exact_float(value[2], f"{label}[2]"),
    )


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-320 subnormal underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise OcclusalPlaneSymmetryError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise OcclusalPlaneSymmetryError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise OcclusalPlaneSymmetryError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise OcclusalPlaneSymmetryError(f"{label}: DIFFERENCE_OVERFLOW")
    return (dx, dy, dz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float], label: str = "dot") -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not math.isfinite(val):
        raise OcclusalPlaneSymmetryError(f"{label}: DOT_OVERFLOW")
    return val


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _safe_norm3(vec: Tuple[float, float, float], label: str) -> float:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale):
        raise OcclusalPlaneSymmetryError(f"{label}: NONFINITE_NORM")
    if scale == 0.0:
        return 0.0
    norm = scale * math.hypot(x / scale, y / scale, z / scale)
    if not math.isfinite(norm):
        raise OcclusalPlaneSymmetryError(f"{label}: NORM_OVERFLOW")
    return norm


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _extract_cranial_basis(
    origin: Tuple[float, float, float],
    right_to_left: Tuple[float, float, float],
    posterior_to_anterior: Tuple[float, float, float],
    inferior_to_superior: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Validate & normalize anatomical cranial frame ``(O, L_hat, A_hat, S_hat)``.

    In anatomical ``CBCT_LPS`` (+X=Left, +Y=Posterior, +Z=Superior), the right-handed
    basis matrix is ``[L_hat, -A_hat, S_hat] = [L_hat, P_hat, S_hat]`` with
    ``det([L_hat, -A_hat, S_hat]) == +1`` (equivalently ``(A_hat x L_hat) . S_hat == +1``).
    Verified directly via ``ivn.frames.assert_rigid`` after scale-safe normalization.
    """
    l_hat = _safe_unit_vec3(right_to_left, "right_to_left_dir_lps")
    a_hat = _safe_unit_vec3(posterior_to_anterior, "posterior_to_anterior_dir_lps")
    s_hat = _safe_unit_vec3(inferior_to_superior, "inferior_to_superior_dir_lps")

    if (
        abs(_dot3(l_hat, a_hat, "cranial_frame")) > _FRAME_ORTHO_TOL
        or abs(_dot3(l_hat, s_hat, "cranial_frame")) > _FRAME_ORTHO_TOL
        or abs(_dot3(a_hat, s_hat, "cranial_frame")) > _FRAME_ORTHO_TOL
    ):
        raise OcclusalPlaneSymmetryError("cranial_frame: AXES_NOT_ORTHOGONAL")

    # Right-handed anatomical LPS: L x P = S with P = -A  <=>  A x L = S.
    handedness = _dot3(_cross3(a_hat, l_hat), s_hat, "cranial_frame")
    if handedness < 1.0 - _FRAME_ORTHO_TOL:
        raise OcclusalPlaneSymmetryError("cranial_frame: NOT_RIGHT_HANDED_LPS_FRAME")

    p_hat = (-a_hat[0], -a_hat[1], -a_hat[2])
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, 0] = l_hat
    t_mat[:3, 1] = p_hat
    t_mat[:3, 2] = s_hat
    t_mat[:3, 3] = origin
    try:
        _assert_rigid(t_mat, tol=1e-8, name="cranial_frame")
    except _FrameError:
        raise OcclusalPlaneSymmetryError("cranial_frame: INVALID_RIGID_FRAME") from None

    return origin, l_hat, a_hat, s_hat


# =============================================================================
# Raw Dataclass Validators
# =============================================================================


def _validate_cranial_frame_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _CRANIAL_FRAME_FIELDS,
            label="cranial_frame",
            expected_type=CranialReferenceFrameSpec,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryError(str(exc)) from None

    origin = _require_exact_vec3(raw["facial_midline_origin_lps"], "facial_midline_origin_lps")
    l_dir = _require_exact_vec3(raw["right_to_left_dir_lps"], "right_to_left_dir_lps")
    a_dir = _require_exact_vec3(raw["posterior_to_anterior_dir_lps"], "posterior_to_anterior_dir_lps")
    s_dir = _require_exact_vec3(raw["inferior_to_superior_dir_lps"], "inferior_to_superior_dir_lps")
    _extract_cranial_basis(origin, l_dir, a_dir, s_dir)
    return raw


def _validate_landmark_raw(obj: object, label: str = "landmark") -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _LANDMARK_FIELDS,
            label=label,
            expected_type=ArchLandmarkPointSpec,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryError(str(exc)) from None

    _guard_identifier(raw["landmark_id"], f"{label}.landmark_id")
    side = raw["side"]
    if type(side) is not str or side not in VALID_ARCH_SIDES:
        raise OcclusalPlaneSymmetryError(f"{label}.side: INVALID_ARCH_SIDE")
    fdi = _require_exact_int(raw["fdi_tooth"], f"{label}.fdi_tooth")
    if fdi not in VALID_ADULT_FDI_TEETH:
        raise OcclusalPlaneSymmetryError(f"{label}.fdi_tooth: INVALID_ADULT_FDI")
    expected_side = "right" if fdi // 10 in (1, 4) else "left"
    if side != expected_side:
        raise OcclusalPlaneSymmetryError(f"{label}: SIDE_FDI_QUADRANT_MISMATCH")
    _require_exact_vec3(raw["cusp_point_lps"], f"{label}.cusp_point_lps")
    return raw


def _validate_dental_midline_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _MIDLINE_FIELDS,
            label="dental_midline",
            expected_type=DentalMidlineSpec,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryError(str(exc)) from None

    inc = _require_exact_vec3(raw["incisal_contact_lps"], "incisal_contact_lps")
    gin = _require_exact_vec3(raw["gingival_zenith_mid_lps"], "gingival_zenith_mid_lps")
    seg = _sub3(gin, inc, "dental_midline")
    if _safe_norm3(seg, "dental_midline") <= _MIN_MIDLINE_SEGMENT_MM:
        raise OcclusalPlaneSymmetryError("dental_midline: COINCIDENT_MIDLINE_POINTS")
    return raw


def _validate_thresholds_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=OcclusalPlaneSymmetryThresholds,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryError(str(exc)) from None

    max_cant = _require_exact_float(raw["max_occlusal_cant_deg"], "max_occlusal_cant_deg")
    max_pitch = _require_exact_float(raw["max_occlusal_pitch_deg"], "max_occlusal_pitch_deg")
    max_shift = _require_exact_float(raw["max_midline_shift_mm"], "max_midline_shift_mm")
    max_mcant = _require_exact_float(raw["max_midline_cant_deg"], "max_midline_cant_deg")
    min_spee = _require_exact_float(raw["min_curve_of_spee_depth_mm"], "min_curve_of_spee_depth_mm")
    max_spee = _require_exact_float(raw["max_curve_of_spee_depth_mm"], "max_curve_of_spee_depth_mm")
    max_sym = _require_exact_float(raw["max_bilateral_symmetry_rms_mm"], "max_bilateral_symmetry_rms_mm")
    max_res = _require_exact_float(raw["max_plane_residual_rms_mm"], "max_plane_residual_rms_mm")

    if not (0.0 <= max_cant <= _MAX_ANGLE_THRESHOLD_DEG):
        raise OcclusalPlaneSymmetryError("max_occlusal_cant_deg: OUT_OF_RANGE")
    if not (0.0 <= max_pitch <= _MAX_ANGLE_THRESHOLD_DEG):
        raise OcclusalPlaneSymmetryError("max_occlusal_pitch_deg: OUT_OF_RANGE")
    if max_shift < 0.0:
        raise OcclusalPlaneSymmetryError("max_midline_shift_mm: MUST_BE_NON_NEGATIVE")
    if not (0.0 <= max_mcant <= _MAX_ANGLE_THRESHOLD_DEG):
        raise OcclusalPlaneSymmetryError("max_midline_cant_deg: OUT_OF_RANGE")
    if min_spee > max_spee:
        raise OcclusalPlaneSymmetryError("curve_of_spee_thresholds: MIN_EXCEEDS_MAX")
    if max_sym < 0.0:
        raise OcclusalPlaneSymmetryError("max_bilateral_symmetry_rms_mm: MUST_BE_NON_NEGATIVE")
    if max_res < 0.0:
        raise OcclusalPlaneSymmetryError("max_plane_residual_rms_mm: MUST_BE_NON_NEGATIVE")
    return raw


def _validate_pair_measurement_raw(obj: object, label: str = "bilateral_pair") -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _PAIR_MEAS_FIELDS,
            label=label,
            expected_type=BilateralPairSymmetryMeasurement,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryError(str(exc)) from None

    _guard_identifier(raw["right_landmark_id"], f"{label}.right_landmark_id")
    _guard_identifier(raw["left_landmark_id"], f"{label}.left_landmark_id")
    r_fdi = _require_exact_int(raw["right_fdi_tooth"], f"{label}.right_fdi_tooth")
    l_fdi = _require_exact_int(raw["left_fdi_tooth"], f"{label}.left_fdi_tooth")
    if r_fdi in _UPPER_RIGHT_FDI:
        if l_fdi != r_fdi + 10:
            raise OcclusalPlaneSymmetryError(f"{label}: INVALID_CONTRALATERAL_FDI_PAIR")
    elif r_fdi in _LOWER_RIGHT_FDI:
        if l_fdi != r_fdi - 10:
            raise OcclusalPlaneSymmetryError(f"{label}: INVALID_CONTRALATERAL_FDI_PAIR")
    else:
        raise OcclusalPlaneSymmetryError(f"{label}: INVALID_RIGHT_FDI")

    asym = _require_exact_float(raw["asymmetry_3d_mm"], f"{label}.asymmetry_3d_mm")
    d_ml = _require_exact_float(raw["mediolateral_delta_mm"], f"{label}.mediolateral_delta_mm")
    d_ap = _require_exact_float(raw["anteroposterior_delta_mm"], f"{label}.anteroposterior_delta_mm")
    d_v = _require_exact_float(raw["vertical_delta_mm"], f"{label}.vertical_delta_mm")
    if asym < 0.0:
        raise OcclusalPlaneSymmetryError(f"{label}.asymmetry_3d_mm: MUST_BE_NON_NEGATIVE")
    exp_asym = math.hypot(d_ml, d_ap, d_v)
    if not _float_matches(asym, exp_asym):
        raise OcclusalPlaneSymmetryError(f"{label}.asymmetry_3d_mm: INCONSISTENT_WITH_DELTAS")
    return raw


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/vendor defaults)
# =============================================================================


@dataclass(frozen=True)
class CranialReferenceFrameSpec:
    """Explicit anatomical cranial reference frame in ``CBCT_LPS`` (mm).

    ``[L_hat, -A_hat, S_hat]`` MUST form a right-handed orthonormal LPS basis
    (patient right-to-left ``L_hat``, anterior-to-posterior ``-A_hat``, and
    inferior-to-superior ``S_hat``). Direction vectors are scale-normalized
    safely against ``1e200`` overflow and ``1e-320`` subnormal underflow.
    """

    facial_midline_origin_lps: Tuple[float, float, float]
    right_to_left_dir_lps: Tuple[float, float, float]
    posterior_to_anterior_dir_lps: Tuple[float, float, float]
    inferior_to_superior_dir_lps: Tuple[float, float, float]

    def __post_init__(self) -> None:
        if type(self) is not CranialReferenceFrameSpec:
            raise OcclusalPlaneSymmetryError("cranial_frame: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "facial_midline_origin_lps",
            _coerce_vec3(self.facial_midline_origin_lps, "facial_midline_origin_lps"),
        )
        object.__setattr__(
            self,
            "right_to_left_dir_lps",
            _coerce_vec3(self.right_to_left_dir_lps, "right_to_left_dir_lps"),
        )
        object.__setattr__(
            self,
            "posterior_to_anterior_dir_lps",
            _coerce_vec3(self.posterior_to_anterior_dir_lps, "posterior_to_anterior_dir_lps"),
        )
        object.__setattr__(
            self,
            "inferior_to_superior_dir_lps",
            _coerce_vec3(self.inferior_to_superior_dir_lps, "inferior_to_superior_dir_lps"),
        )
        _validate_cranial_frame_raw(self)

    def validate(self) -> None:
        _validate_cranial_frame_raw(self)


@dataclass(frozen=True)
class ArchLandmarkPointSpec:
    """Single arch cusp / incisal landmark point in ``CBCT_LPS`` (mm)."""

    landmark_id: str
    side: str
    fdi_tooth: int
    cusp_point_lps: Tuple[float, float, float]

    def __post_init__(self) -> None:
        if type(self) is not ArchLandmarkPointSpec:
            raise OcclusalPlaneSymmetryError("landmark: SUBCLASS_FORBIDDEN")
        lid = _guard_identifier(self.landmark_id, "landmark_id")
        side = self.side
        if type(side) is not str or side not in VALID_ARCH_SIDES:
            raise OcclusalPlaneSymmetryError("side: INVALID_ARCH_SIDE")
        fdi = _coerce_exact_int(self.fdi_tooth, "fdi_tooth")
        pt = _coerce_vec3(self.cusp_point_lps, "cusp_point_lps")
        object.__setattr__(self, "landmark_id", lid)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "fdi_tooth", fdi)
        object.__setattr__(self, "cusp_point_lps", pt)
        _validate_landmark_raw(self)

    def validate(self) -> None:
        _validate_landmark_raw(self)


@dataclass(frozen=True)
class DentalMidlineSpec:
    """Actual dental midline segment from inter-incisal contact to gingival zenith midpoint."""

    incisal_contact_lps: Tuple[float, float, float]
    gingival_zenith_mid_lps: Tuple[float, float, float]

    def __post_init__(self) -> None:
        if type(self) is not DentalMidlineSpec:
            raise OcclusalPlaneSymmetryError("dental_midline: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "incisal_contact_lps",
            _coerce_vec3(self.incisal_contact_lps, "incisal_contact_lps"),
        )
        object.__setattr__(
            self,
            "gingival_zenith_mid_lps",
            _coerce_vec3(self.gingival_zenith_mid_lps, "gingival_zenith_mid_lps"),
        )
        _validate_dental_midline_raw(self)

    def validate(self) -> None:
        _validate_dental_midline_raw(self)


@dataclass(frozen=True)
class OcclusalPlaneSymmetryThresholds:
    """Explicit prosthetic esthetic/occlusal-plane QC tolerances supplied by caller."""

    max_occlusal_cant_deg: float
    max_occlusal_pitch_deg: float
    max_midline_shift_mm: float
    max_midline_cant_deg: float
    min_curve_of_spee_depth_mm: float
    max_curve_of_spee_depth_mm: float
    max_bilateral_symmetry_rms_mm: float
    max_plane_residual_rms_mm: float

    def __post_init__(self) -> None:
        if type(self) is not OcclusalPlaneSymmetryThresholds:
            raise OcclusalPlaneSymmetryError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "max_occlusal_cant_deg",
            _coerce_finite_float(self.max_occlusal_cant_deg, "max_occlusal_cant_deg"),
        )
        object.__setattr__(
            self,
            "max_occlusal_pitch_deg",
            _coerce_finite_float(self.max_occlusal_pitch_deg, "max_occlusal_pitch_deg"),
        )
        object.__setattr__(
            self,
            "max_midline_shift_mm",
            _coerce_finite_float(self.max_midline_shift_mm, "max_midline_shift_mm"),
        )
        object.__setattr__(
            self,
            "max_midline_cant_deg",
            _coerce_finite_float(self.max_midline_cant_deg, "max_midline_cant_deg"),
        )
        object.__setattr__(
            self,
            "min_curve_of_spee_depth_mm",
            _coerce_finite_float(self.min_curve_of_spee_depth_mm, "min_curve_of_spee_depth_mm"),
        )
        object.__setattr__(
            self,
            "max_curve_of_spee_depth_mm",
            _coerce_finite_float(self.max_curve_of_spee_depth_mm, "max_curve_of_spee_depth_mm"),
        )
        object.__setattr__(
            self,
            "max_bilateral_symmetry_rms_mm",
            _coerce_finite_float(self.max_bilateral_symmetry_rms_mm, "max_bilateral_symmetry_rms_mm"),
        )
        object.__setattr__(
            self,
            "max_plane_residual_rms_mm",
            _coerce_finite_float(self.max_plane_residual_rms_mm, "max_plane_residual_rms_mm"),
        )
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class BilateralPairSymmetryMeasurement:
    """Contralateral reflected arch-symmetry measurement for one FDI tooth pair."""

    right_landmark_id: str
    left_landmark_id: str
    right_fdi_tooth: int
    left_fdi_tooth: int
    asymmetry_3d_mm: float
    mediolateral_delta_mm: float
    anteroposterior_delta_mm: float
    vertical_delta_mm: float

    def __post_init__(self) -> None:
        if type(self) is not BilateralPairSymmetryMeasurement:
            raise OcclusalPlaneSymmetryError("bilateral_pair: SUBCLASS_FORBIDDEN")
        _validate_pair_measurement_raw(self)

    def validate(self) -> None:
        _validate_pair_measurement_raw(self)


@dataclass(frozen=True)
class OcclusalPlaneSymmetryQC:
    """Self-verifying occlusal-plane cant, pitch, midline, Curve-of-Spee & arch-symmetry QC."""

    case_id: str
    arch: Optional[str]
    cranial_frame: CranialReferenceFrameSpec
    dental_midline: DentalMidlineSpec
    thresholds: OcclusalPlaneSymmetryThresholds
    landmarks: Tuple[ArchLandmarkPointSpec, ...]
    n_landmarks: int
    n_bilateral_pairs: int
    occlusal_plane_normal_lps: Optional[Tuple[float, float, float]]
    occlusal_cant_deg: Optional[float]
    signed_occlusal_cant_deg: Optional[float]
    occlusal_pitch_deg: Optional[float]
    signed_occlusal_pitch_deg: Optional[float]
    plane_residual_rms_mm: Optional[float]
    dental_midline_shift_mm: float
    signed_dental_midline_shift_mm: float
    dental_midline_cant_deg: float
    signed_dental_midline_cant_deg: float
    left_curve_of_spee_depth_mm: Optional[float]
    right_curve_of_spee_depth_mm: Optional[float]
    bilateral_symmetry_rms_mm: Optional[float]
    max_bilateral_pair_asymmetry_mm: Optional[float]
    bilateral_pairs: Tuple[BilateralPairSymmetryMeasurement, ...]
    passed: bool
    status: str
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True
    not_for_clinical_use: bool = True

    def __post_init__(self) -> None:
        if type(self) is not OcclusalPlaneSymmetryQC:
            raise OcclusalPlaneSymmetryError("qc: SUBCLASS_FORBIDDEN")
        _validate_qc_raw(self)

    def validate(self) -> None:
        _validate_qc_raw(self)


_CRANIAL_FRAME_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CranialReferenceFrameSpec))
_LANDMARK_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ArchLandmarkPointSpec))
_MIDLINE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(DentalMidlineSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(OcclusalPlaneSymmetryThresholds))
_PAIR_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BilateralPairSymmetryMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(OcclusalPlaneSymmetryQC))


# =============================================================================
# Core Analytical Geometry Engine
# =============================================================================


def _validate_landmark_sequence(
    landmarks: Tuple[ArchLandmarkPointSpec, ...],
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    """Validate landmark tuple, NFC/NFD/NFKC ID uniqueness, single-arch consistency, and unique (side, FDI)."""
    if len(landmarks) > _MAX_LANDMARKS:
        raise OcclusalPlaneSymmetryError("landmarks: MAX_LANDMARKS_EXCEEDED")

    seen_id_keys: set = set()
    seen_side_fdi: set = set()
    arch_kind: Optional[str] = None
    validated: List[Dict[str, object]] = []

    for idx, lm in enumerate(landmarks):
        ld = _validate_landmark_raw(lm, label=f"landmarks[{idx}]")
        lid = ld["landmark_id"]
        id_key = _canonical_id_key(lid)  # type: ignore[arg-type]
        if id_key in seen_id_keys:
            raise OcclusalPlaneSymmetryError("landmarks: DUPLICATE_LANDMARK_ID")
        seen_id_keys.add(id_key)

        side = ld["side"]
        fdi = ld["fdi_tooth"]
        cur_arch = "maxilla" if fdi in _UPPER_FDI else "mandible"  # type: ignore[operator]
        if arch_kind is None:
            arch_kind = cur_arch
        elif cur_arch != arch_kind:
            raise OcclusalPlaneSymmetryError("landmarks: MIXED_MAXILLARY_AND_MANDIBULAR_FDI")

        key_sf = (side, fdi)
        if key_sf in seen_side_fdi:
            raise OcclusalPlaneSymmetryError("landmarks: DUPLICATE_SIDE_FDI_TOOTH")
        seen_side_fdi.add(key_sf)

        validated.append(ld)

    return validated, arch_kind


def _compute_side_curve_of_spee(
    side_records: List[Tuple[float, float]],
) -> Optional[float]:
    """Compute exact sagittal Curve-of-Spee depth (mm) for one side's ``(a, s)`` records.

    Signed perpendicular depression below the straight chord joining the most anterior
    (max ``a``) and most posterior (min ``a``) cusps on that side in the ``(A, S)`` sagittal
    plane: positive when intermediate cusps dip inferiorly (normal concave-up occlusal
    curve), negative when intermediate cusps bow superiorly (reversed Curve of Spee).
    """
    if len(side_records) < 3:
        return None

    # Reject shared sagittal supports and ambiguous endpoints. Ordering
    # almost-equal A coordinates by their last bit is pose-dependent.
    ordered = sorted(side_records)
    for i, (a, s) in enumerate(ordered):
        if any(math.hypot(a - b, s - t) <= _GEOMETRY_EPS for b, t in ordered[:i]):
            return None
    a_post, s_post = ordered[0]
    a_ant, s_ant = ordered[-1]
    if ordered[1][0] - a_post <= _GEOMETRY_EPS or a_ant - ordered[-2][0] <= _GEOMETRY_EPS:
        return None
    da = a_ant - a_post
    ds = s_ant - s_post
    if da <= _MIN_SPEE_AP_SPAN_MM:
        return None
    chord_len = math.hypot(da, ds)
    if not math.isfinite(chord_len) or chord_len <= _MIN_SPEE_AP_SPAN_MM:
        return None

    # Unit normal pointing inferiorly (below chord): n_below = (ds / L, -da / L).
    deps: List[float] = []
    for a_val, s_val in ordered[1:-1]:
        dep = ((a_val - a_post) * ds - (s_val - s_post) * da) / chord_len
        if not math.isfinite(dep):
            raise OcclusalPlaneSymmetryError("curve_of_spee: NONFINITE_DEPTH")
        deps.append(dep)

    max_dep = max(deps)
    min_dep = min(deps)
    magnitude = max(abs(min_dep), abs(max_dep))
    # Keep measured depths on flat chords. Only a resolved excursion
    # with an equally large opposite excursion has an ambiguous sign.
    if (magnitude > _GEOMETRY_EPS and min_dep < 0.0 < max_dep
            and abs(max_dep + min_dep) <= _GEOMETRY_EPS * max(1.0, magnitude)):
        return None  # No unique sign for equal opposite extrema.
    return _clean_zero(max_dep if max_dep >= abs(min_dep) else min_dep)


def _compute_occlusal_plane_symmetry_core(
    landmarks: Tuple[ArchLandmarkPointSpec, ...],
    cranial_frame: CranialReferenceFrameSpec,
    dental_midline: DentalMidlineSpec,
    thresholds: OcclusalPlaneSymmetryThresholds,
) -> Dict[str, object]:
    """Compute exact SE(3)-invariant & permutation-invariant occlusal-plane symmetry metrics."""
    cf_raw = _validate_cranial_frame_raw(cranial_frame)
    dm_raw = _validate_dental_midline_raw(dental_midline)
    th_raw = _validate_thresholds_raw(thresholds)
    lm_dicts, arch_kind = _validate_landmark_sequence(landmarks)

    origin, l_hat, a_hat, s_hat = _extract_cranial_basis(
        cf_raw["facial_midline_origin_lps"],  # type: ignore[arg-type]
        cf_raw["right_to_left_dir_lps"],  # type: ignore[arg-type]
        cf_raw["posterior_to_anterior_dir_lps"],  # type: ignore[arg-type]
        cf_raw["inferior_to_superior_dir_lps"],  # type: ignore[arg-type]
    )

    # 1. Dental midline horizontal shift and frontal midline cant angle in (L, S) plane.
    inc_pt: Tuple[float, float, float] = dm_raw["incisal_contact_lps"]  # type: ignore[assignment]
    gin_pt: Tuple[float, float, float] = dm_raw["gingival_zenith_mid_lps"]  # type: ignore[assignment]
    inc_rel = _sub3(inc_pt, origin, "dental_midline.incisal_contact_lps")
    signed_midline_shift = _clean_zero(_dot3(inc_rel, l_hat, "dental_midline_shift"))
    midline_shift = _clean_zero(abs(signed_midline_shift))

    mid_vec = _sub3(gin_pt, inc_pt, "dental_midline")
    v_l = _dot3(mid_vec, l_hat, "dental_midline_cant")
    v_s = _dot3(mid_vec, s_hat, "dental_midline_cant")
    frontal_norm = math.hypot(v_l, v_s)
    if not math.isfinite(frontal_norm) or frontal_norm <= _MIN_MIDLINE_FRONTAL_PROJ_MM:
        raise OcclusalPlaneSymmetryError("dental_midline: ZERO_FRONTAL_PROJECTION")
    if (arch_kind == "maxilla" and v_s <= _GEOMETRY_EPS) or (
        arch_kind == "mandible" and v_s >= -_GEOMETRY_EPS
    ):
        raise OcclusalPlaneSymmetryError("dental_midline: INCONSISTENT_ZENITH_DIRECTION")
    midline_cant = _clean_zero(math.degrees(math.atan2(abs(v_l), abs(v_s))))
    s_sign = 1.0 if v_s >= 0.0 else -1.0
    signed_midline_cant = _clean_zero(math.degrees(math.atan2(v_l * s_sign, abs(v_s))))

    # 2. Deterministic canonical ordering of landmarks for bit-for-bit permutation invariance.
    canonical_items: List[Tuple[int, str, str, str, Tuple[float, float, float]]] = []
    for ld in lm_dicts:
        lid: str = ld["landmark_id"]  # type: ignore[assignment]
        side: str = ld["side"]  # type: ignore[assignment]
        fdi: int = ld["fdi_tooth"]  # type: ignore[assignment]
        pt_lps: Tuple[float, float, float] = ld["cusp_point_lps"]  # type: ignore[assignment]
        rel = _sub3(pt_lps, origin, "landmark.cusp_point_lps")
        pt_las = (
            _dot3(rel, l_hat, "landmark_las"),
            _dot3(rel, a_hat, "landmark_las"),
            _dot3(rel, s_hat, "landmark_las"),
        )
        canonical_items.append((fdi, side, _canonical_id_key(lid), lid, pt_las))
    canonical_items.sort(key=lambda item: (item[0], item[1], item[2]))

    n_landmarks = len(canonical_items)

    # 3. Total-least-squares SVD occlusal plane in centered cranial (L, A, S) coordinates.
    plane_valid = False
    occlusal_plane_normal_lps: Optional[Tuple[float, float, float]] = None
    occlusal_cant_deg: Optional[float] = None
    signed_occlusal_cant_deg: Optional[float] = None
    occlusal_pitch_deg: Optional[float] = None
    signed_occlusal_pitch_deg: Optional[float] = None
    plane_residual_rms_mm: Optional[float] = None

    if n_landmarks >= 3:
        pts_las = np.asarray([item[4] for item in canonical_items], dtype=np.float64)
        centroid_las = np.mean(pts_las, axis=0)
        centered = pts_las - centroid_las
        if not np.all(np.isfinite(centered)):
            raise OcclusalPlaneSymmetryError("landmarks: NONFINITE_CENTERED_COORDS")
        _u, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        s0, s1, s2 = map(float, singular_values)
        # The TLS normal must be unique. A resolved superior component fixes
        # its sign and bounds both projected lengths away from zero.
        if (
            all(math.isfinite(v) for v in (s0, s1, s2))
            and s0 > _MIN_PLANE_SPAN_MM
            and s1 > _MIN_PLANE_SPAN_MM * max(1.0, s0)
            and s1 - s2 > _GEOMETRY_EPS * max(1.0, s0)
            and abs(vt[2, 2]) > _GEOMETRY_EPS
        ):
            plane_valid = True
            n_las = vt[2].astype(np.float64)
            # Orient occlusal normal toward inferior_to_superior_dir_lps (n_S > 0).
            if n_las[2] < 0.0:
                n_las = -n_las
            n_l = _clean_zero(float(n_las[0]))
            n_a = _clean_zero(float(n_las[1]))
            n_s = _clean_zero(float(n_las[2]))
            n_l, n_a, n_s = _safe_unit_vec3((n_l, n_a, n_s), "occlusal_plane_normal_las")
            n_las_vec = np.asarray((n_l, n_a, n_s), dtype=np.float64)

            nx = n_l * l_hat[0] + n_a * a_hat[0] + n_s * s_hat[0]
            ny = n_l * l_hat[1] + n_a * a_hat[1] + n_s * s_hat[1]
            nz = n_l * l_hat[2] + n_a * a_hat[2] + n_s * s_hat[2]
            occlusal_plane_normal_lps = _safe_unit_vec3((nx, ny, nz), "occlusal_plane_normal_lps")

            occlusal_cant_deg = _clean_zero(math.degrees(math.atan2(abs(n_l), n_s)))
            signed_occlusal_cant_deg = _clean_zero(math.degrees(math.atan2(n_l, n_s)))
            occlusal_pitch_deg = _clean_zero(math.degrees(math.atan2(abs(n_a), n_s)))
            signed_occlusal_pitch_deg = _clean_zero(math.degrees(math.atan2(n_a, n_s)))

            dists = centered @ n_las_vec
            rms = math.sqrt(float(np.mean(dists * dists)))
            if not math.isfinite(rms):
                raise OcclusalPlaneSymmetryError("plane_residual_rms_mm: NONFINITE")
            plane_residual_rms_mm = _clean_zero(rms)

    # 4. Bilateral sagittal Curve-of-Spee depth per side.
    left_records: List[Tuple[float, float]] = []
    right_records: List[Tuple[float, float]] = []
    right_by_fdi: Dict[int, Tuple[str, Tuple[float, float, float]]] = {}
    left_by_fdi: Dict[int, Tuple[str, Tuple[float, float, float]]] = {}

    for fdi, side, _ckey, lid, pt_las in canonical_items:
        if side == "left":
            left_records.append((pt_las[1], pt_las[2]))
            left_by_fdi[fdi] = (lid, pt_las)
        elif side == "right":
            right_records.append((pt_las[1], pt_las[2]))
            right_by_fdi[fdi] = (lid, pt_las)

    # A cusp shared by opposite quadrants cannot support both chords.
    shared_cusp = any(
        math.dist(left, right) <= _GEOMETRY_EPS
        for _, left in left_by_fdi.values()
        for _, right in right_by_fdi.values()
    )
    left_spee = None if shared_cusp else _compute_side_curve_of_spee(left_records)
    right_spee = None if shared_cusp else _compute_side_curve_of_spee(right_records)

    # 5. Contralateral FDI pairing ((11,21)..(18,28) or (41,31)..(48,38)) & reflected 3D RMS.
    pair_list: List[BilateralPairSymmetryMeasurement] = []
    if arch_kind == "maxilla":
        fdi_pairs = [(10 + d, 20 + d) for d in range(1, 9)]
    elif arch_kind == "mandible":
        fdi_pairs = [(40 + d, 30 + d) for d in range(1, 9)]
    else:
        fdi_pairs = []

    for r_fdi, l_fdi in fdi_pairs:
        if r_fdi in right_by_fdi and l_fdi in left_by_fdi:
            r_lid, (r_l, r_a, r_s) = right_by_fdi[r_fdi]
            l_lid, (l_l, l_a, l_s) = left_by_fdi[l_fdi]
            # Reflect left landmark across exact facial midsagittal plane: (l, a, s) -> (-l, a, s).
            d_ml = _clean_zero(r_l - (-l_l))
            d_ap = _clean_zero(r_a - l_a)
            d_v = _clean_zero(r_s - l_s)
            asym = _clean_zero(math.hypot(d_ml, d_ap, d_v))
            if not math.isfinite(asym):
                raise OcclusalPlaneSymmetryError("bilateral_symmetry: NONFINITE_PAIR_ERROR")
            pair_list.append(
                BilateralPairSymmetryMeasurement(
                    right_landmark_id=r_lid,
                    left_landmark_id=l_lid,
                    right_fdi_tooth=r_fdi,
                    left_fdi_tooth=l_fdi,
                    asymmetry_3d_mm=asym,
                    mediolateral_delta_mm=d_ml,
                    anteroposterior_delta_mm=d_ap,
                    vertical_delta_mm=d_v,
                )
            )

    n_pairs = len(pair_list)
    bilateral_symmetry_rms_mm: Optional[float]
    max_bilateral_pair_asymmetry_mm: Optional[float]
    if n_pairs == 0:
        bilateral_symmetry_rms_mm = None
        max_bilateral_pair_asymmetry_mm = None
    else:
        sq_sum = sum(p.asymmetry_3d_mm * p.asymmetry_3d_mm for p in pair_list)
        sym_rms = math.sqrt(sq_sum / float(n_pairs))
        if not math.isfinite(sym_rms):
            raise OcclusalPlaneSymmetryError("bilateral_symmetry_rms_mm: NONFINITE")
        bilateral_symmetry_rms_mm = _clean_zero(sym_rms)
        max_bilateral_pair_asymmetry_mm = _clean_zero(max(p.asymmetry_3d_mm for p in pair_list))

    # 6. Closed failure-reason evaluation in exact canonical order with ULP-safe boundary tolerance.
    reasons: List[str] = []
    # A missing side already blocks via MISSING_BILATERAL_PAIRS.
    if not plane_valid or (n_pairs > 0 and (left_spee is None or right_spee is None)):
        reasons.append("INSUFFICIENT_ARCH_LANDMARKS")
    if n_pairs == 0:
        reasons.append("MISSING_BILATERAL_PAIRS")

    max_cant_thr: float = th_raw["max_occlusal_cant_deg"]  # type: ignore[assignment]
    max_pitch_thr: float = th_raw["max_occlusal_pitch_deg"]  # type: ignore[assignment]
    max_shift_thr: float = th_raw["max_midline_shift_mm"]  # type: ignore[assignment]
    max_mcant_thr: float = th_raw["max_midline_cant_deg"]  # type: ignore[assignment]
    min_spee_thr: float = th_raw["min_curve_of_spee_depth_mm"]  # type: ignore[assignment]
    max_spee_thr: float = th_raw["max_curve_of_spee_depth_mm"]  # type: ignore[assignment]
    max_sym_thr: float = th_raw["max_bilateral_symmetry_rms_mm"]  # type: ignore[assignment]
    max_res_thr: float = th_raw["max_plane_residual_rms_mm"]  # type: ignore[assignment]

    if occlusal_cant_deg is not None and occlusal_cant_deg > max_cant_thr + _boundary_tol(max_cant_thr):
        reasons.append("OCCLUSAL_CANT_EXCEEDED")
    if occlusal_pitch_deg is not None and occlusal_pitch_deg > max_pitch_thr + _boundary_tol(max_pitch_thr):
        reasons.append("OCCLUSAL_PITCH_EXCEEDED")
    if midline_shift > max_shift_thr + _boundary_tol(max_shift_thr):
        reasons.append("DENTAL_MIDLINE_SHIFT_EXCEEDED")
    if midline_cant > max_mcant_thr + _boundary_tol(max_mcant_thr):
        reasons.append("DENTAL_MIDLINE_CANT_EXCEEDED")

    spee_min_tol = _boundary_tol(min_spee_thr)
    spee_max_tol = _boundary_tol(max_spee_thr)
    spee_failed = False
    for depth in (left_spee, right_spee):
        if depth is not None and (depth < min_spee_thr - spee_min_tol or depth > max_spee_thr + spee_max_tol):
            spee_failed = True
    if spee_failed:
        reasons.append("CURVE_OF_SPEE_OUT_OF_RANGE")

    if bilateral_symmetry_rms_mm is not None and bilateral_symmetry_rms_mm > max_sym_thr + _boundary_tol(max_sym_thr):
        reasons.append("BILATERAL_ARCH_ASYMMETRY_EXCEEDED")
    if plane_residual_rms_mm is not None and plane_residual_rms_mm > max_res_thr + _boundary_tol(max_res_thr):
        reasons.append("OCCLUSAL_PLANE_NONPLANARITY_EXCEEDED")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    status = "PASS" if passed else "FAIL"

    return {
        "arch": arch_kind,
        "n_landmarks": n_landmarks,
        "n_bilateral_pairs": n_pairs,
        "occlusal_plane_normal_lps": occlusal_plane_normal_lps,
        "occlusal_cant_deg": occlusal_cant_deg,
        "signed_occlusal_cant_deg": signed_occlusal_cant_deg,
        "occlusal_pitch_deg": occlusal_pitch_deg,
        "signed_occlusal_pitch_deg": signed_occlusal_pitch_deg,
        "plane_residual_rms_mm": plane_residual_rms_mm,
        "dental_midline_shift_mm": midline_shift,
        "signed_dental_midline_shift_mm": signed_midline_shift,
        "dental_midline_cant_deg": midline_cant,
        "signed_dental_midline_cant_deg": signed_midline_cant,
        "left_curve_of_spee_depth_mm": left_spee,
        "right_curve_of_spee_depth_mm": right_spee,
        "bilateral_symmetry_rms_mm": bilateral_symmetry_rms_mm,
        "max_bilateral_pair_asymmetry_mm": max_bilateral_pair_asymmetry_mm,
        "bilateral_pairs": tuple(pair_list),
        "passed": passed,
        "status": status,
        "failure_reasons": reasons_tuple,
    }


def _validate_qc_raw(obj: object) -> Dict[str, object]:
    """Tamper-proof independent re-verification of an ``OcclusalPlaneSymmetryQC`` instance."""
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _QC_FIELDS,
            label="qc",
            expected_type=OcclusalPlaneSymmetryQC,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryError(str(exc)) from None

    _guard_identifier(raw["case_id"], "case_id")

    arch = raw["arch"]
    if arch is not None and (type(arch) is not str or arch not in ("maxilla", "mandible")):
        raise OcclusalPlaneSymmetryError("arch: INVALID_ARCH_KIND")

    cf = raw["cranial_frame"]
    dm = raw["dental_midline"]
    th = raw["thresholds"]
    _validate_cranial_frame_raw(cf)
    _validate_dental_midline_raw(dm)
    _validate_thresholds_raw(th)

    raw_landmarks = raw["landmarks"]
    if type(raw_landmarks) is not tuple:
        raise OcclusalPlaneSymmetryError("landmarks: MUST_BE_TUPLE")
    _validate_landmark_sequence(raw_landmarks)

    raw_pairs = raw["bilateral_pairs"]
    if type(raw_pairs) is not tuple:
        raise OcclusalPlaneSymmetryError("bilateral_pairs: MUST_BE_TUPLE")
    for idx, pair in enumerate(raw_pairs):
        _validate_pair_measurement_raw(pair, label=f"bilateral_pairs[{idx}]")

    n_landmarks = _require_exact_int(raw["n_landmarks"], "n_landmarks")
    n_pairs = _require_exact_int(raw["n_bilateral_pairs"], "n_bilateral_pairs")

    try:
        reasons = _validate_closed_failure_reasons(
            raw["failure_reasons"],
            OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASON_SET,
            field_name="failure_reasons",
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryError(str(exc)) from None

    status = raw["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise OcclusalPlaneSymmetryError("status: INVALID_STATUS")
    passed = _require_exact_bool(raw["passed"], "passed")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise OcclusalPlaneSymmetryError("frame: MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise OcclusalPlaneSymmetryError("units: MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise OcclusalPlaneSymmetryError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise OcclusalPlaneSymmetryError("review_mode: MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise OcclusalPlaneSymmetryError("requires_doctor_confirmation: MUST_BE_TRUE")
    if raw["phi_free"] is not True:
        raise OcclusalPlaneSymmetryError("phi_free: MUST_BE_TRUE")
    if raw["not_for_clinical_use"] is not True:
        raise OcclusalPlaneSymmetryError("not_for_clinical_use: MUST_BE_TRUE")

    # Full independent recomputation from persisted canonical specs defeats forged PASS,
    # dataclasses.replace, metric tampering, and dropped-landmark attacks.
    exp = _compute_occlusal_plane_symmetry_core(raw_landmarks, cf, dm, th)

    if arch != exp["arch"]:
        raise OcclusalPlaneSymmetryError("arch: MISMATCH_RECOMPUTED")
    if n_landmarks != exp["n_landmarks"] or n_pairs != exp["n_bilateral_pairs"]:
        raise OcclusalPlaneSymmetryError("counts: MISMATCH_RECOMPUTED")

    actual_norm = raw["occlusal_plane_normal_lps"]
    exp_norm = exp["occlusal_plane_normal_lps"]
    if exp_norm is None:
        if actual_norm is not None:
            raise OcclusalPlaneSymmetryError("occlusal_plane_normal_lps: MUST_BE_NONE")
    else:
        a_vec = _require_exact_vec3(actual_norm, "occlusal_plane_normal_lps")
        for c_idx in range(3):
            if not _float_matches(a_vec[c_idx], exp_norm[c_idx]):  # type: ignore[index]
                raise OcclusalPlaneSymmetryError("occlusal_plane_normal_lps: MISMATCH_RECOMPUTED")

    optional_scalar_keys = (
        "occlusal_cant_deg",
        "signed_occlusal_cant_deg",
        "occlusal_pitch_deg",
        "signed_occlusal_pitch_deg",
        "plane_residual_rms_mm",
        "left_curve_of_spee_depth_mm",
        "right_curve_of_spee_depth_mm",
        "bilateral_symmetry_rms_mm",
        "max_bilateral_pair_asymmetry_mm",
    )
    for key in optional_scalar_keys:
        a_val = raw[key]
        e_val = exp[key]
        if e_val is None:
            if a_val is not None:
                raise OcclusalPlaneSymmetryError(f"{key}: MUST_BE_NONE")
        else:
            a_f = _require_exact_float(a_val, key)
            if not _float_matches(a_f, e_val):  # type: ignore[arg-type]
                raise OcclusalPlaneSymmetryError(f"{key}: MISMATCH_RECOMPUTED")

    required_scalar_keys = (
        "dental_midline_shift_mm",
        "signed_dental_midline_shift_mm",
        "dental_midline_cant_deg",
        "signed_dental_midline_cant_deg",
    )
    for key in required_scalar_keys:
        a_f = _require_exact_float(raw[key], key)
        if not _float_matches(a_f, exp[key]):  # type: ignore[arg-type]
            raise OcclusalPlaneSymmetryError(f"{key}: MISMATCH_RECOMPUTED")

    exp_pairs: Tuple[BilateralPairSymmetryMeasurement, ...] = exp["bilateral_pairs"]  # type: ignore[assignment]
    if len(raw_pairs) != len(exp_pairs):
        raise OcclusalPlaneSymmetryError("bilateral_pairs: LENGTH_MISMATCH_RECOMPUTED")
    for idx, (ap, ep) in enumerate(zip(raw_pairs, exp_pairs)):
        apd = object.__getattribute__(ap, "__dict__")
        epd = object.__getattribute__(ep, "__dict__")
        if (
            apd["right_landmark_id"] != epd["right_landmark_id"]
            or apd["left_landmark_id"] != epd["left_landmark_id"]
            or apd["right_fdi_tooth"] != epd["right_fdi_tooth"]
            or apd["left_fdi_tooth"] != epd["left_fdi_tooth"]
        ):
            raise OcclusalPlaneSymmetryError(f"bilateral_pairs[{idx}]: IDENTITY_MISMATCH_RECOMPUTED")
        for fkey in (
            "asymmetry_3d_mm",
            "mediolateral_delta_mm",
            "anteroposterior_delta_mm",
            "vertical_delta_mm",
        ):
            if not _float_matches(apd[fkey], epd[fkey]):
                raise OcclusalPlaneSymmetryError(f"bilateral_pairs[{idx}].{fkey}: MISMATCH_RECOMPUTED")

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise OcclusalPlaneSymmetryError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    return raw


# =============================================================================
# Public Evaluation Entry Point
# =============================================================================


def evaluate_occlusal_plane_symmetry_qc(
    landmarks: Sequence[ArchLandmarkPointSpec],
    *,
    cranial_frame: CranialReferenceFrameSpec,
    dental_midline: DentalMidlineSpec,
    thresholds: OcclusalPlaneSymmetryThresholds,
    case_id: str = "OPS-MAX1",
) -> OcclusalPlaneSymmetryQC:
    """Evaluate prosthetic occlusal-plane cant/pitch, midline, Curve-of-Spee, and arch symmetry.

    All acceptance thresholds and reference geometry MUST be supplied explicitly by the
    caller (zero hardcoded clinical or vendor defaults). Always returns an immutable,
    self-verifying ``OcclusalPlaneSymmetryQC`` with ``evidence_tier="ESTIMATED"``,
    ``review_mode="draft_ai"``, and ``requires_doctor_confirmation=True``.
    """
    clean_case_id = _guard_identifier(case_id, "case_id")

    if type(landmarks) not in (tuple, list):
        raise OcclusalPlaneSymmetryError("landmarks: INVALID_SEQUENCE_TYPE")
    landmarks_tuple: Tuple[ArchLandmarkPointSpec, ...] = tuple(landmarks)

    res = _compute_occlusal_plane_symmetry_core(
        landmarks_tuple,
        cranial_frame,
        dental_midline,
        thresholds,
    )

    return OcclusalPlaneSymmetryQC(
        case_id=clean_case_id,
        arch=res["arch"],  # type: ignore[arg-type]
        cranial_frame=cranial_frame,
        dental_midline=dental_midline,
        thresholds=thresholds,
        landmarks=landmarks_tuple,
        n_landmarks=res["n_landmarks"],  # type: ignore[arg-type]
        n_bilateral_pairs=res["n_bilateral_pairs"],  # type: ignore[arg-type]
        occlusal_plane_normal_lps=res["occlusal_plane_normal_lps"],  # type: ignore[arg-type]
        occlusal_cant_deg=res["occlusal_cant_deg"],  # type: ignore[arg-type]
        signed_occlusal_cant_deg=res["signed_occlusal_cant_deg"],  # type: ignore[arg-type]
        occlusal_pitch_deg=res["occlusal_pitch_deg"],  # type: ignore[arg-type]
        signed_occlusal_pitch_deg=res["signed_occlusal_pitch_deg"],  # type: ignore[arg-type]
        plane_residual_rms_mm=res["plane_residual_rms_mm"],  # type: ignore[arg-type]
        dental_midline_shift_mm=res["dental_midline_shift_mm"],  # type: ignore[arg-type]
        signed_dental_midline_shift_mm=res["signed_dental_midline_shift_mm"],  # type: ignore[arg-type]
        dental_midline_cant_deg=res["dental_midline_cant_deg"],  # type: ignore[arg-type]
        signed_dental_midline_cant_deg=res["signed_dental_midline_cant_deg"],  # type: ignore[arg-type]
        left_curve_of_spee_depth_mm=res["left_curve_of_spee_depth_mm"],  # type: ignore[arg-type]
        right_curve_of_spee_depth_mm=res["right_curve_of_spee_depth_mm"],  # type: ignore[arg-type]
        bilateral_symmetry_rms_mm=res["bilateral_symmetry_rms_mm"],  # type: ignore[arg-type]
        max_bilateral_pair_asymmetry_mm=res["max_bilateral_pair_asymmetry_mm"],  # type: ignore[arg-type]
        bilateral_pairs=res["bilateral_pairs"],  # type: ignore[arg-type]
        passed=res["passed"],  # type: ignore[arg-type]
        status=res["status"],  # type: ignore[arg-type]
        failure_reasons=res["failure_reasons"],  # type: ignore[arg-type]
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        phi_free=True,
        not_for_clinical_use=True,
    )
