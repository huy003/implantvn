"""V2-117 (BSP-M4-02 / BSP-M4-04): Dual-Scan radiographic denture marker geometry,
rigid correspondence, proper-rotation Kabsch SVD, and Fitzpatrick (1998) FRE/TRE QC.

Core invariants:
- Canonical frame ``CBCT_LPS`` (mm); rigid 4x4 checks routed through ``ivn.frames.assert_rigid``.
- Zero hardcoded clinical thresholds: every threshold in ``DualScanMarkerThresholds`` is
  explicitly supplied by the caller.
- Direct reuse of ``ivn.phi_f06_guard`` (zero duplicated regexes, strict zero-echo errors).
- Exact pairwise distance matrix invariants, two-pass compensated centroid + power-of-two
  scaled 3D PCA singular values, proper-rotation ``SO(3)`` Kabsch SVD with reflection
  detection, exact FRE RMS, and exact Fitzpatrick, West & Maurer (IEEE TMI 1998) predicted
  TRE at every supplied target implant point.
- Full ``SE(3) 1000 mm`` invariance independently on patient and denture frames, with
  consistent scale-aware threshold boundary tolerance (``1e-9 * max(1.0, abs(threshold))``).
- Optional caller-supplied ``min_fle_rms_mm`` imaging/localization floor (default ``0.0``,
  no hardcoded clinical default) so near-zero FRE does not under-predict long-lever-arm TRE.
- Note: clinicians/UI should place markers asymmetrically (avoiding rotation-symmetric D2/C2
  layouts where swapped correspondences have identical pairwise distances and near-zero FRE).
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from ivn.frames import FrameError, assert_rigid
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "DUAL_SCAN_FAILURE_REASONS",
    "DUAL_SCAN_FAILURE_REASON_SET",
    "DualScanMarkerQCError",
    "DualScanMarkerThresholds",
    "DualScanMarkerRegistrationQC",
    "evaluate_dual_scan_marker_registration_qc",
]

# Bind canonical guard primitives privately at module load time to resist monkeypatching.
_guard_clean_id = validate_clean_identifier
_guard_clean_payload = validate_clean_nested_payload
_guard_strict_dc_dict = validate_strict_dataclass_dict
_guard_closed_reasons = validate_closed_failure_reasons
_frames_assert_rigid = assert_rigid

DUAL_SCAN_FAILURE_REASONS: Tuple[str, ...] = (
    "INSUFFICIENT_MARKERS",
    "MARKER_COUNT_MISMATCH",
    "COINCIDENT_OR_TOO_CLOSE_MARKERS",
    "COLLINEAR_OR_COPLANAR_MARKERS",
    "CORRESPONDENCE_LENGTH_MISMATCH",
    "REFLECTION_DETECTED",
    "FRE_EXCEEDED",
    "PREDICTED_TRE_EXCEEDED",
    "MARKER_SPAN_INSUFFICIENT",
)
DUAL_SCAN_FAILURE_REASON_SET: FrozenSet[str] = frozenset(DUAL_SCAN_FAILURE_REASONS)

_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL"})
_MAX_COORD_MM: float = 1.0e9
_MAX_MARKERS: int = 4096
_COLLINEAR_RADIUS_EPS: float = 1.0e-12
_REFLECTION_SV_REL_EPS: float = 1.0e-12
_BOUNDARY_REL_TOL: float = 1.0e-9
_SQRT_3: float = math.sqrt(3.0)


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))

# Exact scalar allowlists (accept standard Python & NumPy scalars; reject bool, np.bool_, EvilFloat, EvilInt).
_EXACT_INT_TYPES: FrozenSet[type] = frozenset(
    t
    for t in (
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intp,
        np.uintp,
    )
    if t is not bool and t is not np.bool_
)
_EXACT_REAL_TYPES: FrozenSet[type] = _EXACT_INT_TYPES | frozenset(
    {
        float,
        np.float16,
        np.float32,
        np.float64,
    }
)
_EXACT_SEQ_TYPES: Tuple[type, ...] = (list, tuple, np.ndarray)

Vec3 = Tuple[float, float, float]
Mat3x3 = Tuple[Vec3, Vec3, Vec3]
Vec4 = Tuple[float, float, float, float]
Mat4x4 = Tuple[Vec4, Vec4, Vec4, Vec4]


class DualScanMarkerQCError(PhiF06GuardError):
    """Fail-closed zero-echo Dual-Scan marker registration QC error."""


def _raise_guard(exc: PhiF06GuardError) -> None:
    raise DualScanMarkerQCError(str(exc)) from None


def _strict_exact_int(value: object, label: str, *, min_val: int, max_val: int) -> int:
    if type(value) is bool or isinstance(value, (bool, np.bool_)):
        raise DualScanMarkerQCError(f"{label}: INVALID_INTEGER_TYPE")
    if type(value) not in _EXACT_INT_TYPES:
        raise DualScanMarkerQCError(f"{label}: INVALID_INTEGER_TYPE")
    ival = int(value)  # type: ignore[call-overload]
    if ival < min_val or ival > max_val:
        raise DualScanMarkerQCError(f"{label}: INTEGER_OUT_OF_RANGE")
    return ival


def _strict_exact_real(
    value: object,
    label: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    if type(value) is bool or isinstance(value, (bool, np.bool_)):
        raise DualScanMarkerQCError(f"{label}: INVALID_FLOAT_TYPE")
    if type(value) not in _EXACT_REAL_TYPES:
        raise DualScanMarkerQCError(f"{label}: INVALID_FLOAT_TYPE")
    if type(value) is int and max_abs is not None and abs(value) > int(max_abs) + 1:
        raise DualScanMarkerQCError(f"{label}: FLOAT_OUT_OF_RANGE")
    try:
        fval = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise DualScanMarkerQCError(f"{label}: FLOAT_OUT_OF_RANGE") from None
    if type(fval) is not float or not math.isfinite(fval):
        raise DualScanMarkerQCError(f"{label}: NON_FINITE_FLOAT")
    if max_abs is not None and abs(fval) > max_abs:
        raise DualScanMarkerQCError(f"{label}: FLOAT_OUT_OF_RANGE")
    if strictly_positive and fval <= 0.0:
        raise DualScanMarkerQCError(f"{label}: NON_POSITIVE_FLOAT")
    if non_negative and fval < 0.0:
        raise DualScanMarkerQCError(f"{label}: NEGATIVE_FLOAT")
    return fval


def _strict_plain_float(
    value: object,
    label: str,
    *,
    non_negative: bool = False,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise DualScanMarkerQCError(f"{label}: INVALID_STORED_FLOAT")
    if max_abs is not None and abs(value) > max_abs:
        raise DualScanMarkerQCError(f"{label}: FLOAT_OUT_OF_RANGE")
    if non_negative and value < 0.0:
        raise DualScanMarkerQCError(f"{label}: NEGATIVE_FLOAT")
    return value


def _strict_vec3_tuple(value: object, label: str) -> Vec3:
    if type(value) is not tuple or len(value) != 3:
        raise DualScanMarkerQCError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _strict_plain_float(value[0], f"{label}[0]"),
        _strict_plain_float(value[1], f"{label}[1]"),
        _strict_plain_float(value[2], f"{label}[2]"),
    )


def _strict_points_tuple(value: object, label: str, expected_len: int) -> Tuple[Vec3, ...]:
    if type(value) is not tuple or len(value) != expected_len:
        raise DualScanMarkerQCError(f"{label}: INVALID_POINTS_TUPLE")
    return tuple(_strict_vec3_tuple(pt, f"{label}[{idx}]") for idx, pt in enumerate(value))


def _strict_mat3_tuple(value: object, label: str) -> Mat3x3:
    if type(value) is not tuple or len(value) != 3:
        raise DualScanMarkerQCError(f"{label}: INVALID_MAT3_TUPLE")
    return (
        _strict_vec3_tuple(value[0], f"{label}[0]"),
        _strict_vec3_tuple(value[1], f"{label}[1]"),
        _strict_vec3_tuple(value[2], f"{label}[2]"),
    )


def _strict_mat4_tuple(value: object, label: str) -> Mat4x4:
    if type(value) is not tuple or len(value) != 4:
        raise DualScanMarkerQCError(f"{label}: INVALID_MAT4_TUPLE")
    rows: List[Vec4] = []
    for r_idx in range(4):
        row = value[r_idx]
        if type(row) is not tuple or len(row) != 4:
            raise DualScanMarkerQCError(f"{label}[{r_idx}]: INVALID_VEC4_TUPLE")
        rows.append(
            (
                _strict_plain_float(row[0], f"{label}[{r_idx}][0]"),
                _strict_plain_float(row[1], f"{label}[{r_idx}][1]"),
                _strict_plain_float(row[2], f"{label}[{r_idx}][2]"),
                _strict_plain_float(row[3], f"{label}[{r_idx}][3]"),
            )
        )
    return (rows[0], rows[1], rows[2], rows[3])


def _det3x3_exact(m: Mat3x3) -> float:
    a00, a01, a02 = m[0]
    a10, a11, a12 = m[1]
    a20, a21, a22 = m[2]
    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    if not math.isfinite(det):
        raise DualScanMarkerQCError("matrix: NON_FINITE_DETERMINANT")
    return det


def _ortho3x3_max_err(m: Mat3x3) -> float:
    max_err = 0.0
    for i in range(3):
        for j in range(3):
            dot = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2]
            target = 1.0 if i == j else 0.0
            err = abs(dot - target)
            if not math.isfinite(err):
                raise DualScanMarkerQCError("matrix: NON_FINITE_ORTHOGONALITY")
            if err > max_err:
                max_err = err
    return max_err


def _coerce_points_n3(raw: object, label: str) -> List[Vec3]:
    """Validate an exact finite ``(N, 3)`` array/list/tuple, rejecting ``UserList``/``bool``/``EvilFloat``."""
    if type(raw) not in _EXACT_SEQ_TYPES:
        raise DualScanMarkerQCError(f"{label}: INVALID_POINT_ARRAY_CONTAINER")

    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise DualScanMarkerQCError(f"{label}: BOOL_DTYPE_FORBIDDEN")
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise DualScanMarkerQCError(f"{label}: INVALID_POINT_ARRAY_SHAPE")
        n_rows = int(raw.shape[0])
        if n_rows > _MAX_MARKERS:
            raise DualScanMarkerQCError(f"{label}: TOO_MANY_POINTS")
        if raw.dtype.kind not in ("i", "u", "f", "O"):
            raise DualScanMarkerQCError(f"{label}: INVALID_POINT_ARRAY_DTYPE")
        pts: List[Vec3] = []
        for idx in range(n_rows):
            pts.append(
                (
                    _strict_exact_real(raw[idx, 0], f"{label}[{idx},0]"),
                    _strict_exact_real(raw[idx, 1], f"{label}[{idx},1]"),
                    _strict_exact_real(raw[idx, 2], f"{label}[{idx},2]"),
                )
            )
        return pts

    assert isinstance(raw, (list, tuple))
    if len(raw) > _MAX_MARKERS:
        raise DualScanMarkerQCError(f"{label}: TOO_MANY_POINTS")
    pts_seq: List[Vec3] = []
    for idx, row in enumerate(raw):
        if type(row) not in _EXACT_SEQ_TYPES:
            raise DualScanMarkerQCError(f"{label}[{idx}]: INVALID_POINT_ROW_CONTAINER")
        if type(row) is np.ndarray:
            if row.dtype == bool or row.dtype.kind == "b" or row.ndim != 1 or row.shape[0] != 3:
                raise DualScanMarkerQCError(f"{label}[{idx}]: INVALID_POINT_ROW_SHAPE")
            if row.dtype.kind not in ("i", "u", "f", "O"):
                raise DualScanMarkerQCError(f"{label}[{idx}]: INVALID_POINT_ROW_DTYPE")
            x0 = _strict_exact_real(row[0], f"{label}[{idx},0]")
            x1 = _strict_exact_real(row[1], f"{label}[{idx},1]")
            x2 = _strict_exact_real(row[2], f"{label}[{idx},2]")
        else:
            if len(row) != 3:
                raise DualScanMarkerQCError(f"{label}[{idx}]: INVALID_POINT_ROW_LENGTH")
            x0 = _strict_exact_real(row[0], f"{label}[{idx},0]")
            x1 = _strict_exact_real(row[1], f"{label}[{idx},1]")
            x2 = _strict_exact_real(row[2], f"{label}[{idx},2]")
        pts_seq.append((x0, x1, x2))
    return pts_seq


@dataclasses.dataclass(frozen=True)
class DualScanMarkerThresholds:
    """Explicit caller-supplied Dual-Scan radiographic marker registration QC limits (no defaults)."""

    min_marker_count: int
    min_pairwise_marker_spacing_mm: float
    max_pairwise_length_mismatch_mm: float
    max_fre_rms_mm: float
    max_predicted_tre_mm: float
    min_marker_convex_span_mm: float
    min_non_coplanar_thickness_mm: float

    def __post_init__(self) -> None:
        if type(self) is not DualScanMarkerThresholds:
            raise DualScanMarkerQCError("thresholds: SUBCLASS_FORBIDDEN")
        mc = _strict_exact_int(self.min_marker_count, "min_marker_count", min_val=3, max_val=_MAX_MARKERS)
        min_sp = _strict_exact_real(
            self.min_pairwise_marker_spacing_mm,
            "min_pairwise_marker_spacing_mm",
            strictly_positive=True,
        )
        max_mm = _strict_exact_real(
            self.max_pairwise_length_mismatch_mm,
            "max_pairwise_length_mismatch_mm",
            strictly_positive=True,
        )
        max_fre = _strict_exact_real(self.max_fre_rms_mm, "max_fre_rms_mm", strictly_positive=True)
        max_tre = _strict_exact_real(self.max_predicted_tre_mm, "max_predicted_tre_mm", strictly_positive=True)
        min_span = _strict_exact_real(
            self.min_marker_convex_span_mm,
            "min_marker_convex_span_mm",
            strictly_positive=True,
        )
        min_thick = _strict_exact_real(
            self.min_non_coplanar_thickness_mm,
            "min_non_coplanar_thickness_mm",
            strictly_positive=True,
        )
        object.__setattr__(self, "min_marker_count", mc)
        object.__setattr__(self, "min_pairwise_marker_spacing_mm", min_sp)
        object.__setattr__(self, "max_pairwise_length_mismatch_mm", max_mm)
        object.__setattr__(self, "max_fre_rms_mm", max_fre)
        object.__setattr__(self, "max_predicted_tre_mm", max_tre)
        object.__setattr__(self, "min_marker_convex_span_mm", min_span)
        object.__setattr__(self, "min_non_coplanar_thickness_mm", min_thick)
        _verify_thresholds_instance(self)

    def validate(self) -> None:
        """Strictly validate runtime type, ``__dict__`` integrity, and positive finite limits."""
        _verify_thresholds_instance(self)

    def to_dict(self) -> Dict[str, object]:
        raw = _verify_thresholds_instance(self)
        return {
            "min_marker_count": raw["min_marker_count"],
            "min_pairwise_marker_spacing_mm": raw["min_pairwise_marker_spacing_mm"],
            "max_pairwise_length_mismatch_mm": raw["max_pairwise_length_mismatch_mm"],
            "max_fre_rms_mm": raw["max_fre_rms_mm"],
            "max_predicted_tre_mm": raw["max_predicted_tre_mm"],
            "min_marker_convex_span_mm": raw["min_marker_convex_span_mm"],
            "min_non_coplanar_thickness_mm": raw["min_non_coplanar_thickness_mm"],
        }


dataclass_field_names_thr: FrozenSet[str] = frozenset(
    f.name for f in dataclasses.fields(DualScanMarkerThresholds)
)


def _verify_thresholds_instance(inst: object) -> Dict[str, object]:
    try:
        raw = _guard_strict_dc_dict(
            inst,
            dataclass_field_names_thr,
            label="thresholds",
            expected_type=DualScanMarkerThresholds,
        )
    except PhiF06GuardError as exc:
        _raise_guard(exc)
        raise AssertionError("unreachable")

    mc = raw["min_marker_count"]
    if type(mc) is not int or mc < 3 or mc > _MAX_MARKERS:
        raise DualScanMarkerQCError("thresholds.min_marker_count: INVALID_STORED_INT")
    for fname in (
        "min_pairwise_marker_spacing_mm",
        "max_pairwise_length_mismatch_mm",
        "max_fre_rms_mm",
        "max_predicted_tre_mm",
        "min_marker_convex_span_mm",
        "min_non_coplanar_thickness_mm",
    ):
        val = _strict_plain_float(raw[fname], f"thresholds.{fname}")
        if val <= 0.0:
            raise DualScanMarkerQCError(f"thresholds.{fname}: NON_POSITIVE_FLOAT")
    return raw


@dataclasses.dataclass(frozen=True)
class DualScanMarkerRegistrationQC:
    """Self-verifying, immutable Dual-Scan radiographic denture marker registration QC report."""

    case_id: str
    n_cbct_markers: int
    n_denture_markers: int
    n_target_points: int
    thresholds: DualScanMarkerThresholds
    cbct_markers_lps: Tuple[Vec3, ...]
    denture_markers_lps: Tuple[Vec3, ...]
    target_implant_points_lps: Tuple[Vec3, ...]
    min_pairwise_marker_spacing_mm: Optional[float]
    max_pairwise_length_mismatch_mm: Optional[float]
    marker_convex_span_mm: Optional[float]
    non_coplanar_thickness_mm: Optional[float]
    cbct_centroid_lps: Optional[Vec3]
    denture_centroid_lps: Optional[Vec3]
    pca_singular_values_mm: Optional[Vec3]
    denture_pca_singular_values_mm: Optional[Vec3]
    principal_axes_lps: Optional[Mat3x3]
    principal_radii_mm: Optional[Vec3]
    reflection_detected: bool
    kabsch_unconstrained_det: Optional[float]
    rotation_denture_to_cbct_lps: Optional[Mat3x3]
    translation_denture_to_cbct_mm: Optional[Vec3]
    transform_denture_to_cbct_lps: Optional[Mat4x4]
    marker_residuals_mm: Optional[Tuple[float, ...]]
    fre_rms_mm: Optional[float]
    max_marker_residual_mm: Optional[float]
    estimated_fle_rms_mm: Optional[float]
    target_lever_arm_factors: Optional[Tuple[float, ...]]
    predicted_target_tre_mm: Optional[Tuple[float, ...]]
    max_predicted_tre_mm: Optional[float]
    passed: bool
    status: str
    failure_reasons: Tuple[str, ...]
    min_fle_rms_mm: float = 0.0
    effective_fle_rms_mm: Optional[float] = None
    frame: str = "CBCT_LPS"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        _verify_qc_instance(self)

    def validate(self) -> None:
        """Independently cross-verify exact dataclass dict, PHI/F06 cleanliness, geometry, and status."""
        _verify_qc_instance(self)

    def to_dict(self) -> Dict[str, object]:
        """Return a detached JSON-clean dictionary representation verified via ``ivn.phi_f06_guard``."""
        payload = _verify_and_serialize_qc_instance(self)
        try:
            _guard_clean_payload(payload, allow_dicom_geometry_keys=True, allow_iso_utc=False)
        except PhiF06GuardError as exc:
            _raise_guard(exc)
        return payload


_QC_FIELD_NAMES: FrozenSet[str] = frozenset(
    f.name for f in dataclasses.fields(DualScanMarkerRegistrationQC)
)


def _verify_and_serialize_qc_instance(inst: object) -> Dict[str, object]:
    try:
        raw = _guard_strict_dc_dict(
            inst,
            _QC_FIELD_NAMES,
            label="qc",
            expected_type=DualScanMarkerRegistrationQC,
        )
    except PhiF06GuardError as exc:
        _raise_guard(exc)
        raise AssertionError("unreachable")

    try:
        clean_case_id = _guard_clean_id(
            raw["case_id"],
            field_name="case_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        _raise_guard(exc)
        raise AssertionError("unreachable")

    thr_raw = _verify_thresholds_instance(raw["thresholds"])
    min_cnt_thr = int(thr_raw["min_marker_count"])  # type: ignore[arg-type]
    min_sp_thr = float(thr_raw["min_pairwise_marker_spacing_mm"])  # type: ignore[arg-type]
    max_mm_thr = float(thr_raw["max_pairwise_length_mismatch_mm"])  # type: ignore[arg-type]
    max_fre_thr = float(thr_raw["max_fre_rms_mm"])  # type: ignore[arg-type]
    max_tre_thr = float(thr_raw["max_predicted_tre_mm"])  # type: ignore[arg-type]
    min_span_thr = float(thr_raw["min_marker_convex_span_mm"])  # type: ignore[arg-type]
    min_thick_thr = float(thr_raw["min_non_coplanar_thickness_mm"])  # type: ignore[arg-type]

    # Governance & coordinate-frame invariants.
    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise DualScanMarkerQCError("qc.frame: INVALID_FRAME")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise DualScanMarkerQCError("qc.evidence_tier: INVALID_EVIDENCE_TIER")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise DualScanMarkerQCError("qc.review_mode: INVALID_REVIEW_MODE")
    if type(raw["requires_doctor_confirmation"]) is not bool or raw["requires_doctor_confirmation"] is not True:
        raise DualScanMarkerQCError("qc.requires_doctor_confirmation: MUST_BE_TRUE")
    if type(raw["phi_free"]) is not bool or raw["phi_free"] is not True:
        raise DualScanMarkerQCError("qc.phi_free: MUST_BE_TRUE")
    if type(raw["passed"]) is not bool:
        raise DualScanMarkerQCError("qc.passed: INVALID_BOOL")
    if type(raw["status"]) is not str or raw["status"] not in _ALLOWED_STATUSES:
        raise DualScanMarkerQCError("qc.status: INVALID_STATUS")
    if type(raw["reflection_detected"]) is not bool:
        raise DualScanMarkerQCError("qc.reflection_detected: INVALID_BOOL")

    try:
        reasons = _guard_closed_reasons(
            raw["failure_reasons"],
            DUAL_SCAN_FAILURE_REASON_SET,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        _raise_guard(exc)
        raise AssertionError("unreachable")

    canonical_order = tuple(r for r in DUAL_SCAN_FAILURE_REASONS if r in reasons)
    if reasons != canonical_order:
        raise DualScanMarkerQCError("failure_reasons: NON_CANONICAL_REASON_ORDER")

    n_p = raw["n_cbct_markers"]
    n_d = raw["n_denture_markers"]
    n_t = raw["n_target_points"]
    if type(n_p) is not int or n_p < 0 or n_p > _MAX_MARKERS:
        raise DualScanMarkerQCError("qc.n_cbct_markers: INVALID_COUNT")
    if type(n_d) is not int or n_d < 0 or n_d > _MAX_MARKERS:
        raise DualScanMarkerQCError("qc.n_denture_markers: INVALID_COUNT")
    if type(n_t) is not int or n_t < 0 or n_t > _MAX_MARKERS:
        raise DualScanMarkerQCError("qc.n_target_points: INVALID_COUNT")

    min_fle_floor = _strict_plain_float(raw["min_fle_rms_mm"], "qc.min_fle_rms_mm", non_negative=True)
    cbct_pts = _strict_points_tuple(raw["cbct_markers_lps"], "qc.cbct_markers_lps", n_p)
    den_pts = _strict_points_tuple(raw["denture_markers_lps"], "qc.denture_markers_lps", n_d)
    tgt_pts = _strict_points_tuple(raw["target_implant_points_lps"], "qc.target_implant_points_lps", n_t)

    expected_reasons: List[str] = []

    if n_p != n_d or n_p < 3:
        if min(n_p, n_d) < min_cnt_thr:
            expected_reasons.append("INSUFFICIENT_MARKERS")
        if n_p != n_d:
            expected_reasons.append("MARKER_COUNT_MISMATCH")

        for none_field in (
            "min_pairwise_marker_spacing_mm",
            "max_pairwise_length_mismatch_mm",
            "marker_convex_span_mm",
            "non_coplanar_thickness_mm",
            "cbct_centroid_lps",
            "denture_centroid_lps",
            "pca_singular_values_mm",
            "denture_pca_singular_values_mm",
            "principal_axes_lps",
            "principal_radii_mm",
            "kabsch_unconstrained_det",
            "rotation_denture_to_cbct_lps",
            "translation_denture_to_cbct_mm",
            "transform_denture_to_cbct_lps",
            "marker_residuals_mm",
            "fre_rms_mm",
            "max_marker_residual_mm",
            "estimated_fle_rms_mm",
            "effective_fle_rms_mm",
            "max_predicted_tre_mm",
        ):
            if raw[none_field] is not None:
                raise DualScanMarkerQCError(f"qc.{none_field}: EXPECTED_NONE_ON_UNPAIRED_OR_UNDER_3")
        if raw["reflection_detected"] is not False:
            raise DualScanMarkerQCError("qc.reflection_detected: EXPECTED_FALSE_ON_UNPAIRED_OR_UNDER_3")
        if n_t == 0:
            if raw["target_lever_arm_factors"] != () or raw["predicted_target_tre_mm"] != ():
                raise DualScanMarkerQCError("qc.predicted_target_tre_mm: EXPECTED_EMPTY_TUPLE")
        else:
            if raw["target_lever_arm_factors"] is not None or raw["predicted_target_tre_mm"] is not None:
                raise DualScanMarkerQCError("qc.predicted_target_tre_mm: EXPECTED_NONE_ON_UNPAIRED_OR_UNDER_3")

        min_sp_out: Optional[float] = None
        max_mm_out: Optional[float] = None
        span_out: Optional[float] = None
        thick_out: Optional[float] = None
        cbct_c_out: Optional[List[float]] = None
        den_c_out: Optional[List[float]] = None
        pca_p_out: Optional[List[float]] = None
        pca_d_out: Optional[List[float]] = None
        axes_out: Optional[List[List[float]]] = None
        radii_out: Optional[List[float]] = None
        kabsch_det_out: Optional[float] = None
        rot_out: Optional[List[List[float]]] = None
        trans_out: Optional[List[float]] = None
        tf_out: Optional[List[List[float]]] = None
        resids_out: Optional[List[float]] = None
        fre_out: Optional[float] = None
        max_res_out: Optional[float] = None
        fle_out: Optional[float] = None
        eff_fle_out: Optional[float] = None
        levers_out: Optional[List[float]] = [] if n_t == 0 else None
        tres_out: Optional[List[float]] = [] if n_t == 0 else None
        max_tre_out: Optional[float] = None
    else:
        n_m = n_p
        inv_sqrt_n = 1.0 / math.sqrt(float(n_m))

        # Recompute canonical geometry directly from stored marker coordinates (defeats forged PASS).
        exp_pat_c, exp_pat_c0, exp_pat_dc, xc_pat = _two_pass_centered(list(cbct_pts), "qc.cbct_markers_lps")
        exp_den_c, _, _, xc_den = _two_pass_centered(list(den_pts), "qc.denture_markers_lps")

        exp_min_d_pat = math.inf
        exp_min_d_den = math.inf
        exp_max_d_pat = 0.0
        exp_max_d_den = 0.0
        exp_max_mm = 0.0
        for i in range(n_m - 1):
            px_i, py_i, pz_i = float(xc_pat[i, 0]), float(xc_pat[i, 1]), float(xc_pat[i, 2])
            dx_i, dy_i, dz_i = float(xc_den[i, 0]), float(xc_den[i, 1]), float(xc_den[i, 2])
            for j in range(i + 1, n_m):
                dp = math.hypot(
                    px_i - float(xc_pat[j, 0]),
                    py_i - float(xc_pat[j, 1]),
                    pz_i - float(xc_pat[j, 2]),
                )
                dd = math.hypot(
                    dx_i - float(xc_den[j, 0]),
                    dy_i - float(xc_den[j, 1]),
                    dz_i - float(xc_den[j, 2]),
                )
                if dp < exp_min_d_pat:
                    exp_min_d_pat = dp
                if dd < exp_min_d_den:
                    exp_min_d_den = dd
                if dp > exp_max_d_pat:
                    exp_max_d_pat = dp
                if dd > exp_max_d_den:
                    exp_max_d_den = dd
                d_diff = abs(dp - dd)
                if d_diff > exp_max_mm:
                    exp_max_mm = d_diff
        exp_min_sp = min(exp_min_d_pat, exp_min_d_den)
        exp_span = min(exp_max_d_pat, exp_max_d_den)

        exp_sv_pat, _, xc_pat_scaled, _ = _pca_svd_pow2(xc_pat, "qc.cbct_markers_lps")
        exp_sv_den, _, xc_den_scaled, _ = _pca_svd_pow2(xc_den, "qc.denture_markers_lps")

        min_sp = _strict_plain_float(
            raw["min_pairwise_marker_spacing_mm"],
            "qc.min_pairwise_marker_spacing_mm",
            non_negative=True,
        )
        max_mm = _strict_plain_float(
            raw["max_pairwise_length_mismatch_mm"],
            "qc.max_pairwise_length_mismatch_mm",
            non_negative=True,
        )
        span = _strict_plain_float(
            raw["marker_convex_span_mm"],
            "qc.marker_convex_span_mm",
            non_negative=True,
        )
        thick = _strict_plain_float(
            raw["non_coplanar_thickness_mm"],
            "qc.non_coplanar_thickness_mm",
            non_negative=True,
        )
        if not math.isclose(min_sp, exp_min_sp, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, exp_span)):
            raise DualScanMarkerQCError("qc.min_pairwise_marker_spacing_mm: RECOMPUTATION_MISMATCH")
        if not math.isclose(max_mm, exp_max_mm, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, exp_span)):
            raise DualScanMarkerQCError("qc.max_pairwise_length_mismatch_mm: RECOMPUTATION_MISMATCH")
        if not math.isclose(span, exp_span, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, exp_span)):
            raise DualScanMarkerQCError("qc.marker_convex_span_mm: RECOMPUTATION_MISMATCH")
        if min_sp > span + 1.0e-9 * max(1.0, span):
            raise DualScanMarkerQCError("qc.min_pairwise_marker_spacing_mm: EXCEEDS_CONVEX_SPAN")

        cbct_c = _strict_vec3_tuple(raw["cbct_centroid_lps"], "qc.cbct_centroid_lps")
        den_c = _strict_vec3_tuple(raw["denture_centroid_lps"], "qc.denture_centroid_lps")
        for a, b in zip(cbct_c, exp_pat_c):
            if not math.isclose(a, b, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, abs(b))):
                raise DualScanMarkerQCError("qc.cbct_centroid_lps: RECOMPUTATION_MISMATCH")
        for a, b in zip(den_c, exp_den_c):
            if not math.isclose(a, b, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, abs(b))):
                raise DualScanMarkerQCError("qc.denture_centroid_lps: RECOMPUTATION_MISMATCH")

        pca_p = _strict_vec3_tuple(raw["pca_singular_values_mm"], "qc.pca_singular_values_mm")
        pca_d = _strict_vec3_tuple(raw["denture_pca_singular_values_mm"], "qc.denture_pca_singular_values_mm")

        for lbl_sv, sv, exp_sv in (
            ("pca_singular_values_mm", pca_p, exp_sv_pat),
            ("denture_pca_singular_values_mm", pca_d, exp_sv_den),
        ):
            if sv[0] < 0.0 or sv[1] < 0.0 or sv[2] < 0.0:
                raise DualScanMarkerQCError(f"qc.{lbl_sv}: NEGATIVE_SINGULAR_VALUE")
            if sv[1] > sv[0] * (1.0 + 1.0e-9) + 1.0e-12 or sv[2] > sv[1] * (1.0 + 1.0e-9) + 1.0e-12:
                raise DualScanMarkerQCError(f"qc.{lbl_sv}: UNSORTED_SINGULAR_VALUES")
            for a, b in zip(sv, exp_sv):
                if not math.isclose(a, b, rel_tol=1.0e-8, abs_tol=1.0e-10 * max(1.0, exp_sv[0])):
                    raise DualScanMarkerQCError(f"qc.{lbl_sv}: RECOMPUTATION_MISMATCH")

        # Convex hull diameter bounds relative to PCA singular values:
        # 2 * min(s1_p, s1_d) / sqrt(N) <= convex_span <= 2 * min(||X||_F, ||Y||_F).
        min_s1 = min(pca_p[0], pca_d[0])
        frob_p = math.hypot(pca_p[0], pca_p[1], pca_p[2])
        frob_d = math.hypot(pca_d[0], pca_d[1], pca_d[2])
        min_frob = min(frob_p, frob_d)
        lower_span = 2.0 * min_s1 * inv_sqrt_n
        upper_span = 2.0 * min_frob
        if span + 1.0e-9 * max(1.0, lower_span) < lower_span:
            raise DualScanMarkerQCError("qc.marker_convex_span_mm: BELOW_PCA_LOWER_BOUND")
        if span > upper_span + 1.0e-9 * max(1.0, upper_span):
            raise DualScanMarkerQCError("qc.marker_convex_span_mm: ABOVE_PCA_UPPER_BOUND")

        if abs(frob_p - frob_d) > float(n_m) * max_mm + 1.0e-7 * max(1.0, frob_p, frob_d):
            raise DualScanMarkerQCError("qc.max_pairwise_length_mismatch_mm: INCONSISTENT_WITH_PCA_FROBENIUS")

        exp_thick = 2.0 * min(pca_p[2], pca_d[2]) * inv_sqrt_n
        if not math.isclose(thick, exp_thick, rel_tol=1.0e-9, abs_tol=1.0e-12):
            raise DualScanMarkerQCError("qc.non_coplanar_thickness_mm: PCA_THICKNESS_MISMATCH")

        axes = _strict_mat3_tuple(raw["principal_axes_lps"], "qc.principal_axes_lps")
        if _ortho3x3_max_err(axes) > 1.0e-6:
            raise DualScanMarkerQCError("qc.principal_axes_lps: NOT_ORTHONORMAL")
        det_axes = _det3x3_exact(axes)
        if not (0.999 < det_axes < 1.001):
            raise DualScanMarkerQCError("qc.principal_axes_lps: NOT_RIGHT_HANDED")

        # Verify principal_axes_lps diagonalizes X_c^T X_c with singular values pca_p.
        cov_p = xc_pat.T @ xc_pat
        axes_np = np.asarray(axes, dtype=np.float64)
        recon_cov_p = (axes_np.T * np.array([pca_p[0] ** 2, pca_p[1] ** 2, pca_p[2] ** 2], dtype=np.float64)) @ axes_np
        cov_scale = max(1.0, frob_p * frob_p)
        if float(np.max(np.abs(cov_p - recon_cov_p))) > 1.0e-7 * cov_scale:
            raise DualScanMarkerQCError("qc.principal_axes_lps: COVARIANCE_MISMATCH")

        radii = _strict_vec3_tuple(raw["principal_radii_mm"], "qc.principal_radii_mm")
        exp_f1 = math.hypot(pca_p[1], pca_p[2]) * inv_sqrt_n
        exp_f2 = math.hypot(pca_p[0], pca_p[2]) * inv_sqrt_n
        exp_f3 = math.hypot(pca_p[0], pca_p[1]) * inv_sqrt_n
        for r_meas, r_exp in zip(radii, (exp_f1, exp_f2, exp_f3)):
            if r_meas < 0.0 or not math.isclose(r_meas, r_exp, rel_tol=1.0e-9, abs_tol=1.0e-12):
                raise DualScanMarkerQCError("qc.principal_radii_mm: PCA_INERTIA_MISMATCH")
        if radii[2] > math.hypot(radii[0], radii[1]) * (1.0 + 1.0e-9) + 1.0e-12:
            raise DualScanMarkerQCError("qc.principal_radii_mm: TRIANGLE_INEQUALITY_VIOLATION")

        f1_d = math.hypot(pca_d[1], pca_d[2]) * inv_sqrt_n
        rank_underdetermined = (
            exp_f1 <= _COLLINEAR_RADIUS_EPS * max(1.0, pca_p[0])
            or f1_d <= _COLLINEAR_RADIUS_EPS * max(1.0, pca_d[0])
        )

        min_sp_out = min_sp
        max_mm_out = max_mm
        span_out = span
        thick_out = thick
        cbct_c_out = [cbct_c[0], cbct_c[1], cbct_c[2]]
        den_c_out = [den_c[0], den_c[1], den_c[2]]
        pca_p_out = [pca_p[0], pca_p[1], pca_p[2]]
        pca_d_out = [pca_d[0], pca_d[1], pca_d[2]]
        axes_out = [list(axes[0]), list(axes[1]), list(axes[2])]
        radii_out = [radii[0], radii[1], radii[2]]

        if rank_underdetermined:
            if raw["reflection_detected"] is not False:
                raise DualScanMarkerQCError("qc.reflection_detected: EXPECTED_FALSE_ON_RANK_DEFICIENT")
            for none_field in (
                "kabsch_unconstrained_det",
                "rotation_denture_to_cbct_lps",
                "translation_denture_to_cbct_mm",
                "transform_denture_to_cbct_lps",
                "marker_residuals_mm",
                "fre_rms_mm",
                "max_marker_residual_mm",
                "estimated_fle_rms_mm",
                "effective_fle_rms_mm",
                "max_predicted_tre_mm",
            ):
                if raw[none_field] is not None:
                    raise DualScanMarkerQCError(f"qc.{none_field}: EXPECTED_NONE_ON_RANK_DEFICIENT")
            if n_t == 0:
                if raw["target_lever_arm_factors"] != () or raw["predicted_target_tre_mm"] != ():
                    raise DualScanMarkerQCError("qc.predicted_target_tre_mm: EXPECTED_EMPTY_TUPLE")
            else:
                if raw["target_lever_arm_factors"] is not None or raw["predicted_target_tre_mm"] is not None:
                    raise DualScanMarkerQCError("qc.predicted_target_tre_mm: EXPECTED_NONE_ON_RANK_DEFICIENT")

            kabsch_det_out = None
            rot_out = None
            trans_out = None
            tf_out = None
            resids_out = None
            fre_out = None
            max_res_out = None
            fle_out = None
            eff_fle_out = None
            levers_out = [] if n_t == 0 else None
            tres_out = [] if n_t == 0 else None
            max_tre_out = None
        else:
            kabsch_det = _strict_plain_float(
                raw["kabsch_unconstrained_det"],
                "qc.kabsch_unconstrained_det",
                max_abs=2.0,
            )
            if not (0.999 < abs(kabsch_det) < 1.001):
                raise DualScanMarkerQCError("qc.kabsch_unconstrained_det: INVALID_ORTHOGONAL_DET")
            if raw["reflection_detected"] and kabsch_det >= 0.0:
                raise DualScanMarkerQCError("qc.reflection_detected: CONTRADICTS_POSITIVE_KABSCH_DET")

            # Recompute Kabsch SVD from stored centered marker clouds to verify reflection & optimality.
            cross_cov = xc_pat_scaled.T @ xc_den_scaled
            u_v, sv_v, vt_v = np.linalg.svd(cross_cov, full_matrices=False)
            uv_v = u_v @ vt_v
            exp_det_uv = _det3x3_exact(
                (
                    (float(uv_v[0, 0]), float(uv_v[0, 1]), float(uv_v[0, 2])),
                    (float(uv_v[1, 0]), float(uv_v[1, 1]), float(uv_v[1, 2])),
                    (float(uv_v[2, 0]), float(uv_v[2, 1]), float(uv_v[2, 2])),
                )
            )
            exp_refl = bool(
                exp_det_uv < 0.0 and float(sv_v[2]) > _REFLECTION_SV_REL_EPS * max(float(sv_v[0]), 1.0e-30)
            )
            if raw["reflection_detected"] is not exp_refl:
                raise DualScanMarkerQCError("qc.reflection_detected: RECOMPUTATION_MISMATCH")
            if float(sv_v[2]) > _REFLECTION_SV_REL_EPS * max(float(sv_v[0]), 1.0e-30):
                if (kabsch_det < 0.0) != (exp_det_uv < 0.0):
                    raise DualScanMarkerQCError("qc.kabsch_unconstrained_det: RECOMPUTATION_MISMATCH")

            rot = _strict_mat3_tuple(raw["rotation_denture_to_cbct_lps"], "qc.rotation_denture_to_cbct_lps")
            if _ortho3x3_max_err(rot) > 1.0e-6:
                raise DualScanMarkerQCError("qc.rotation_denture_to_cbct_lps: NOT_ORTHONORMAL")
            det_rot = _det3x3_exact(rot)
            if not (0.9999 < det_rot < 1.0001):
                raise DualScanMarkerQCError("qc.rotation_denture_to_cbct_lps: NOT_PROPER_SO3")

            rot_np_chk = np.asarray(rot, dtype=np.float64)
            opt_trace = float(sv_v[0]) + float(sv_v[1]) + (float(sv_v[2]) if exp_det_uv >= 0.0 else -float(sv_v[2]))
            meas_trace = float(np.trace(rot_np_chk.T @ cross_cov))
            if not math.isclose(meas_trace, opt_trace, rel_tol=1.0e-7, abs_tol=1.0e-9 * max(1.0, float(np.sum(sv_v)))):
                raise DualScanMarkerQCError("qc.rotation_denture_to_cbct_lps: NON_OPTIMAL_KABSCH_ROTATION")

            trans = _strict_vec3_tuple(raw["translation_denture_to_cbct_mm"], "qc.translation_denture_to_cbct_mm")
            tf = _strict_mat4_tuple(raw["transform_denture_to_cbct_lps"], "qc.transform_denture_to_cbct_lps")
            for r_i in range(3):
                if tf[r_i][:3] != rot[r_i] or tf[r_i][3] != trans[r_i]:
                    raise DualScanMarkerQCError("qc.transform_denture_to_cbct_lps: BLOCK_MISMATCH")
            if tf[3] != (0.0, 0.0, 0.0, 1.0):
                raise DualScanMarkerQCError("qc.transform_denture_to_cbct_lps: INVALID_BOTTOM_ROW")

            try:
                _frames_assert_rigid(np.asarray(tf, dtype=np.float64), name="transform_denture_to_cbct_lps")
            except FrameError:
                raise DualScanMarkerQCError("qc.transform_denture_to_cbct_lps: ASSERT_RIGID_FAILED") from None

            mapped_cx = rot[0][0] * den_c[0] + rot[0][1] * den_c[1] + rot[0][2] * den_c[2] + trans[0]
            mapped_cy = rot[1][0] * den_c[0] + rot[1][1] * den_c[1] + rot[1][2] * den_c[2] + trans[1]
            mapped_cz = rot[2][0] * den_c[0] + rot[2][1] * den_c[1] + rot[2][2] * den_c[2] + trans[2]
            c_err = math.hypot(mapped_cx - cbct_c[0], mapped_cy - cbct_c[1], mapped_cz - cbct_c[2])
            c_scale = max(1.0, math.hypot(*cbct_c), math.hypot(*den_c))
            if not math.isfinite(c_err) or c_err > 1.0e-7 * c_scale:
                raise DualScanMarkerQCError("qc.translation_denture_to_cbct_mm: CENTROID_CONSISTENCY_FAILED")

            raw_resids = raw["marker_residuals_mm"]
            if type(raw_resids) is not tuple or len(raw_resids) != n_m:
                raise DualScanMarkerQCError("qc.marker_residuals_mm: INVALID_RESIDUAL_TUPLE")
            resids = tuple(
                _strict_plain_float(rv, f"qc.marker_residuals_mm[{idx}]", non_negative=True)
                for idx, rv in enumerate(raw_resids)
            )
            # Recompute exact per-marker residuals directly from stored marker clouds & rotation.
            err_chk = xc_den @ rot_np_chk.T - xc_pat
            res_abs_tol = 1.0e-10 * max(1.0, span)
            for idx in range(n_m):
                exp_ri = math.hypot(float(err_chk[idx, 0]), float(err_chk[idx, 1]), float(err_chk[idx, 2]))
                if not math.isclose(resids[idx], exp_ri, rel_tol=1.0e-8, abs_tol=res_abs_tol):
                    raise DualScanMarkerQCError("qc.marker_residuals_mm: RECOMPUTATION_MISMATCH")

            fre = _strict_plain_float(raw["fre_rms_mm"], "qc.fre_rms_mm", non_negative=True)
            max_res = _strict_plain_float(raw["max_marker_residual_mm"], "qc.max_marker_residual_mm", non_negative=True)
            est_fle = _strict_plain_float(raw["estimated_fle_rms_mm"], "qc.estimated_fle_rms_mm", non_negative=True)
            eff_fle = _strict_plain_float(raw["effective_fle_rms_mm"], "qc.effective_fle_rms_mm", non_negative=True)

            exp_fre = math.sqrt(math.fsum(r * r for r in resids) / float(n_m))
            exp_max_res = max(resids)
            exp_fle = exp_fre * math.sqrt(float(n_m) / float(n_m - 2))
            exp_eff_fle = max(exp_fle, min_fle_floor)
            fre_tol = _boundary_tol(max_fre_thr)
            if not math.isclose(fre, exp_fre, rel_tol=1.0e-9, abs_tol=1.0e-12):
                raise DualScanMarkerQCError("qc.fre_rms_mm: RESIDUAL_RMS_MISMATCH")
            if (fre > max_fre_thr + fre_tol) != (exp_fre > max_fre_thr + fre_tol):
                raise DualScanMarkerQCError("qc.fre_rms_mm: THRESHOLD_BOUNDARY_SPOOF")
            if not math.isclose(max_res, exp_max_res, rel_tol=1.0e-12, abs_tol=1.0e-15):
                raise DualScanMarkerQCError("qc.max_marker_residual_mm: MAX_RESIDUAL_MISMATCH")
            if not math.isclose(est_fle, exp_fle, rel_tol=1.0e-9, abs_tol=1.0e-12):
                raise DualScanMarkerQCError("qc.estimated_fle_rms_mm: FITZPATRICK_FLE_IDENTITY_MISMATCH")
            if not math.isclose(eff_fle, exp_eff_fle, rel_tol=1.0e-9, abs_tol=1.0e-12):
                raise DualScanMarkerQCError("qc.effective_fle_rms_mm: FLE_FLOOR_MISMATCH")

            if max_mm > 2.0 * max_res + 1.0e-7 * max(1.0, span, max_res):
                raise DualScanMarkerQCError("qc.marker_residuals_mm: CONTRADICTS_PAIRWISE_LENGTH_MISMATCH")

            if n_t == 0:
                if (
                    raw["target_lever_arm_factors"] != ()
                    or raw["predicted_target_tre_mm"] != ()
                    or raw["max_predicted_tre_mm"] is not None
                ):
                    raise DualScanMarkerQCError("qc.predicted_target_tre_mm: EXPECTED_EMPTY_WHEN_NO_TARGETS")
                levers_list: List[float] = []
                tres_list: List[float] = []
                max_tre_val: Optional[float] = None
            else:
                raw_levers = raw["target_lever_arm_factors"]
                raw_tres = raw["predicted_target_tre_mm"]
                if (
                    type(raw_levers) is not tuple
                    or len(raw_levers) != n_t
                    or type(raw_tres) is not tuple
                    or len(raw_tres) != n_t
                ):
                    raise DualScanMarkerQCError("qc.predicted_target_tre_mm: INVALID_TARGET_TUPLE_LENGTH")
                inv_sqrt_nm2 = 1.0 / math.sqrt(float(n_m - 2))
                min_gamma = inv_sqrt_nm2 * (1.0 - 1.0e-9)
                levers_list = []
                tres_list = []
                for t_idx in range(n_t):
                    gm = _strict_plain_float(
                        raw_levers[t_idx],
                        f"qc.target_lever_arm_factors[{t_idx}]",
                        non_negative=True,
                        max_abs=None,
                    )
                    if gm < min_gamma:
                        raise DualScanMarkerQCError("qc.target_lever_arm_factors: BELOW_FITZPATRICK_CENTROID_BOUND")
                    # Recompute exact Fitzpatrick lever-arm factor from stored target point & marker PCA.
                    t_pt = tgt_pts[t_idx]
                    qx = (t_pt[0] - exp_pat_c0[0]) - exp_pat_dc[0]
                    qy = (t_pt[1] - exp_pat_c0[1]) - exp_pat_dc[1]
                    qz = (t_pt[2] - exp_pat_c0[2]) - exp_pat_dc[2]
                    c0 = axes[0][0] * qx + axes[0][1] * qy + axes[0][2] * qz
                    c1 = axes[1][0] * qx + axes[1][1] * qy + axes[1][2] * qz
                    c2 = axes[2][0] * qx + axes[2][1] * qy + axes[2][2] * qz
                    rho_chk = math.hypot(
                        math.hypot(c1, c2) / radii[0],
                        math.hypot(c0, c2) / radii[1],
                        math.hypot(c0, c1) / radii[2],
                    )
                    exp_gm = math.hypot(1.0, rho_chk / _SQRT_3) * inv_sqrt_nm2
                    if not math.isclose(gm, exp_gm, rel_tol=1.0e-8, abs_tol=1.0e-10):
                        raise DualScanMarkerQCError("qc.target_lever_arm_factors: RECOMPUTATION_MISMATCH")

                    tm = _strict_plain_float(
                        raw_tres[t_idx],
                        f"qc.predicted_target_tre_mm[{t_idx}]",
                        non_negative=True,
                    )
                    exp_tm = (
                        fre * exp_gm
                        if eff_fle <= est_fle
                        else eff_fle * math.hypot(1.0, rho_chk / _SQRT_3) * inv_sqrt_n
                    )
                    if not math.isclose(tm, exp_tm, rel_tol=1.0e-8, abs_tol=1.0e-10):
                        raise DualScanMarkerQCError("qc.predicted_target_tre_mm: LEVER_ARM_IDENTITY_MISMATCH")
                    levers_list.append(gm)
                    tres_list.append(tm)
                max_tre_val = _strict_plain_float(
                    raw["max_predicted_tre_mm"],
                    "qc.max_predicted_tre_mm",
                    non_negative=True,
                )
                exp_max_tre = max(tres_list)
                tre_tol = _boundary_tol(max_tre_thr)
                if not math.isclose(max_tre_val, exp_max_tre, rel_tol=1.0e-12, abs_tol=1.0e-15):
                    raise DualScanMarkerQCError("qc.max_predicted_tre_mm: MAX_TRE_MISMATCH")
                if (max_tre_val > max_tre_thr + tre_tol) != any(t > max_tre_thr + tre_tol for t in tres_list):
                    raise DualScanMarkerQCError("qc.max_predicted_tre_mm: THRESHOLD_BOUNDARY_SPOOF")

            kabsch_det_out = kabsch_det
            rot_out = [list(rot[0]), list(rot[1]), list(rot[2])]
            trans_out = [trans[0], trans[1], trans[2]]
            tf_out = [list(tf[0]), list(tf[1]), list(tf[2]), list(tf[3])]
            resids_out = list(resids)
            fre_out = fre
            max_res_out = max_res
            fle_out = est_fle
            eff_fle_out = eff_fle
            levers_out = levers_list
            tres_out = tres_list
            max_tre_out = max_tre_val

        # Reconstruct exact canonical failure_reasons with scale-aware boundary tolerance.
        if n_m < min_cnt_thr:
            expected_reasons.append("INSUFFICIENT_MARKERS")
        if min_sp < min_sp_thr - _boundary_tol(min_sp_thr):
            expected_reasons.append("COINCIDENT_OR_TOO_CLOSE_MARKERS")
        if rank_underdetermined or thick < min_thick_thr - _boundary_tol(min_thick_thr):
            expected_reasons.append("COLLINEAR_OR_COPLANAR_MARKERS")
        if max_mm > max_mm_thr + _boundary_tol(max_mm_thr):
            expected_reasons.append("CORRESPONDENCE_LENGTH_MISMATCH")
        if (not rank_underdetermined) and raw["reflection_detected"]:
            expected_reasons.append("REFLECTION_DETECTED")
        if (not rank_underdetermined) and (fre_out is not None) and (fre_out > max_fre_thr + _boundary_tol(max_fre_thr)):
            expected_reasons.append("FRE_EXCEEDED")
        if (
            (not rank_underdetermined)
            and (n_t >= 1)
            and (max_tre_out is not None)
            and (max_tre_out > max_tre_thr + _boundary_tol(max_tre_thr))
        ):
            expected_reasons.append("PREDICTED_TRE_EXCEEDED")
        if span < min_span_thr - _boundary_tol(min_span_thr):
            expected_reasons.append("MARKER_SPAN_INSUFFICIENT")

    exp_reasons_tuple = tuple(expected_reasons)
    exp_passed = len(exp_reasons_tuple) == 0
    exp_status = "PASS" if exp_passed else "FAIL"

    if reasons != exp_reasons_tuple:
        raise DualScanMarkerQCError("qc.failure_reasons: CONTRADICTS_MEASURED_GEOMETRY")
    if raw["passed"] is not exp_passed or raw["status"] != exp_status:
        raise DualScanMarkerQCError("qc.status: CONTRADICTS_FAILURE_REASONS")

    return {
        "case_id": clean_case_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": exp_status,
        "passed": exp_passed,
        "failure_reasons": list(exp_reasons_tuple),
        "n_cbct_markers": n_p,
        "n_denture_markers": n_d,
        "n_target_points": n_t,
        "cbct_markers_lps": [list(pt) for pt in cbct_pts],
        "denture_markers_lps": [list(pt) for pt in den_pts],
        "target_implant_points_lps": [list(pt) for pt in tgt_pts],
        "min_pairwise_marker_spacing_mm": min_sp_out,
        "max_pairwise_length_mismatch_mm": max_mm_out,
        "marker_convex_span_mm": span_out,
        "non_coplanar_thickness_mm": thick_out,
        "cbct_centroid_lps": cbct_c_out,
        "denture_centroid_lps": den_c_out,
        "pca_singular_values_mm": pca_p_out,
        "denture_pca_singular_values_mm": pca_d_out,
        "principal_axes_lps": axes_out,
        "principal_radii_mm": radii_out,
        "reflection_detected": bool(raw["reflection_detected"]),
        "kabsch_unconstrained_det": kabsch_det_out,
        "rotation_denture_to_cbct_lps": rot_out,
        "translation_denture_to_cbct_mm": trans_out,
        "transform_denture_to_cbct_lps": tf_out,
        "marker_residuals_mm": resids_out,
        "fre_rms_mm": fre_out,
        "max_marker_residual_mm": max_res_out,
        "estimated_fle_rms_mm": fle_out,
        "min_fle_rms_mm": min_fle_floor,
        "effective_fle_rms_mm": eff_fle_out,
        "target_lever_arm_factors": levers_out,
        "predicted_target_tre_mm": tres_out,
        "max_predicted_tre_mm": max_tre_out,
        "thresholds": {
            "min_marker_count": min_cnt_thr,
            "min_pairwise_marker_spacing_mm": min_sp_thr,
            "max_pairwise_length_mismatch_mm": max_mm_thr,
            "max_fre_rms_mm": max_fre_thr,
            "max_predicted_tre_mm": max_tre_thr,
            "min_marker_convex_span_mm": min_span_thr,
            "min_non_coplanar_thickness_mm": min_thick_thr,
        },
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
    }


def _verify_qc_instance(inst: object) -> None:
    payload = _verify_and_serialize_qc_instance(inst)
    try:
        _guard_clean_payload(payload, allow_dicom_geometry_keys=True, allow_iso_utc=False)
    except PhiF06GuardError as exc:
        _raise_guard(exc)


def _two_pass_centered(pts: List[Vec3], label: str) -> Tuple[Vec3, Vec3, Vec3, np.ndarray]:
    """Two-pass compensated centroid centering preserving ``SE(3) 1000 mm`` precision."""
    n = float(len(pts))
    c0_x = math.fsum(p[0] for p in pts) / n
    c0_y = math.fsum(p[1] for p in pts) / n
    c0_z = math.fsum(p[2] for p in pts) / n
    if not (math.isfinite(c0_x) and math.isfinite(c0_y) and math.isfinite(c0_z)):
        raise DualScanMarkerQCError(f"{label}: NON_FINITE_CENTROID")

    r0 = [(p[0] - c0_x, p[1] - c0_y, p[2] - c0_z) for p in pts]
    dc_x = math.fsum(r[0] for r in r0) / n
    dc_y = math.fsum(r[1] for r in r0) / n
    dc_z = math.fsum(r[2] for r in r0) / n
    if not (math.isfinite(dc_x) and math.isfinite(dc_y) and math.isfinite(dc_z)):
        raise DualScanMarkerQCError(f"{label}: NON_FINITE_CENTROID_RESIDUAL")

    cx, cy, cz = c0_x + dc_x, c0_y + dc_y, c0_z + dc_z
    if not (
        math.isfinite(cx)
        and math.isfinite(cy)
        and math.isfinite(cz)
        and abs(cx) <= _MAX_COORD_MM
        and abs(cy) <= _MAX_COORD_MM
        and abs(cz) <= _MAX_COORD_MM
    ):
        raise DualScanMarkerQCError(f"{label}: CENTROID_OUT_OF_RANGE")

    xc = np.array([[r[0] - dc_x, r[1] - dc_y, r[2] - dc_z] for r in r0], dtype=np.float64)
    if not np.all(np.isfinite(xc)):
        raise DualScanMarkerQCError(f"{label}: NON_FINITE_CENTERED_COORDS")
    return (cx, cy, cz), (c0_x, c0_y, c0_z), (dc_x, dc_y, dc_z), xc


def _pca_svd_pow2(xc: np.ndarray, label: str) -> Tuple[Vec3, Mat3x3, np.ndarray, float]:
    """Compute ``SO(3)``-invariant, mantissa-lossless power-of-two scaled 3D PCA SVD."""
    frob_sq = math.fsum(float(v) * float(v) for v in xc.flat)
    if not math.isfinite(frob_sq):
        raise DualScanMarkerQCError(f"{label}: PCA_FROBENIUS_OVERFLOW")
    frob = math.sqrt(frob_sq)
    if frob <= 0.0:
        ident: Mat3x3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        return (0.0, 0.0, 0.0), ident, xc.copy(), 1.0

    _, exp2 = math.frexp(frob)
    inv_scale = math.ldexp(1.0, -exp2)
    scale = math.ldexp(1.0, exp2)
    xc_scaled = xc * inv_scale
    if not np.all(np.isfinite(xc_scaled)):
        raise DualScanMarkerQCError(f"{label}: PCA_SCALING_FAILED")

    try:
        _, s_scaled, vt = np.linalg.svd(xc_scaled, full_matrices=False)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        raise DualScanMarkerQCError(f"{label}: PCA_SVD_FAILED") from None

    if s_scaled.shape != (3,) or vt.shape != (3, 3):
        raise DualScanMarkerQCError(f"{label}: PCA_SVD_SHAPE_INVALID")
    if not (np.all(np.isfinite(s_scaled)) and np.all(np.isfinite(vt))):
        raise DualScanMarkerQCError(f"{label}: PCA_SVD_NON_FINITE")

    axes_np = vt.copy()
    axes_tuple_raw: Mat3x3 = (
        (float(axes_np[0, 0]), float(axes_np[0, 1]), float(axes_np[0, 2])),
        (float(axes_np[1, 0]), float(axes_np[1, 1]), float(axes_np[1, 2])),
        (float(axes_np[2, 0]), float(axes_np[2, 1]), float(axes_np[2, 2])),
    )
    if _det3x3_exact(axes_tuple_raw) < 0.0:
        axes_np[2] = -axes_np[2]

    axes_tuple: Mat3x3 = (
        (float(axes_np[0, 0]), float(axes_np[0, 1]), float(axes_np[0, 2])),
        (float(axes_np[1, 0]), float(axes_np[1, 1]), float(axes_np[1, 2])),
        (float(axes_np[2, 0]), float(axes_np[2, 1]), float(axes_np[2, 2])),
    )
    s0 = max(0.0, float(s_scaled[0]) * scale)
    s1 = max(0.0, min(s0, float(s_scaled[1]) * scale))
    s2 = max(0.0, min(s1, float(s_scaled[2]) * scale))
    if not (math.isfinite(s0) and math.isfinite(s1) and math.isfinite(s2)):
        raise DualScanMarkerQCError(f"{label}: PCA_SINGULAR_VALUE_OVERFLOW")
    return (s0, s1, s2), axes_tuple, xc_scaled, scale


def evaluate_dual_scan_marker_registration_qc(
    patient_markers_lps: object,
    denture_markers_lps: object,
    *,
    target_implant_points_lps: object = (),
    thresholds: DualScanMarkerThresholds,
    case_id: str = "DS-46",
    min_fle_rms_mm: float = 0.0,
) -> DualScanMarkerRegistrationQC:
    """Evaluate edentulous Dual-Scan radiographic denture marker registration QC in ``CBCT_LPS``.

    Performs:
    1. Fail-closed ``(N, 3)`` array, finite coordinate, scalar-type, and ``ivn.phi_f06_guard``
       ``case_id`` & ``thresholds`` validation.
    2. Exact pairwise Euclidean distance matrix invariants across patient & denture markers
       (detecting swapped/mis-matched correspondences BEFORE Kabsch fitting, too-close/duplicate
       markers, and insufficient 3D convex hull span).
    3. Two-pass compensated centroid centering & power-of-two scaled 3D PCA singular values
       ``s1 >= s2 >= s3``, verifying non-coplanar thickness ``2 * min(s3_pat, s3_den) / sqrt(N)``
       and principal inertia RMS radii ``f_k``.
    4. Proper-rotation ``SO(3)`` Kabsch SVD (``det(R) = +1``, verified via ``ivn.frames.assert_rigid``),
       flagging ``REFLECTION_DETECTED`` whenever unconstrained orthogonal Procrustes prefers an
       improper reflection (``det(U @ Vt) < 0`` with non-degenerate 3rd cross-covariance mode).
    5. Exact centered FRE RMS (``mm``), unbiased Fitzpatrick (1998) FLE RMS estimate
       ``FRE * sqrt(N / (N - 2))``, and predicted spatial TRE (``mm``) at every supplied
       ``target_implant_points_lps``.
    """
    try:
        clean_case_id = _guard_clean_id(
            case_id,
            field_name="case_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        _raise_guard(exc)
        raise AssertionError("unreachable")

    thr_raw = _verify_thresholds_instance(thresholds)
    min_cnt_thr = int(thr_raw["min_marker_count"])  # type: ignore[arg-type]
    min_sp_thr = float(thr_raw["min_pairwise_marker_spacing_mm"])  # type: ignore[arg-type]
    max_mm_thr = float(thr_raw["max_pairwise_length_mismatch_mm"])  # type: ignore[arg-type]
    max_fre_thr = float(thr_raw["max_fre_rms_mm"])  # type: ignore[arg-type]
    max_tre_thr = float(thr_raw["max_predicted_tre_mm"])  # type: ignore[arg-type]
    min_span_thr = float(thr_raw["min_marker_convex_span_mm"])  # type: ignore[arg-type]
    min_thick_thr = float(thr_raw["min_non_coplanar_thickness_mm"])  # type: ignore[arg-type]
    min_fle_floor = _strict_exact_real(min_fle_rms_mm, "min_fle_rms_mm", non_negative=True)

    pat_pts = _coerce_points_n3(patient_markers_lps, "patient_markers_lps")
    den_pts = _coerce_points_n3(denture_markers_lps, "denture_markers_lps")
    tgt_pts = _coerce_points_n3(target_implant_points_lps, "target_implant_points_lps")

    n_p = len(pat_pts)
    n_d = len(den_pts)
    n_t = len(tgt_pts)

    if n_p != n_d or n_p < 3:
        early_reasons: List[str] = []
        if min(n_p, n_d) < min_cnt_thr:
            early_reasons.append("INSUFFICIENT_MARKERS")
        if n_p != n_d:
            early_reasons.append("MARKER_COUNT_MISMATCH")
        return DualScanMarkerRegistrationQC(
            case_id=clean_case_id,
            n_cbct_markers=n_p,
            n_denture_markers=n_d,
            n_target_points=n_t,
            thresholds=thresholds,
            cbct_markers_lps=tuple(pat_pts),
            denture_markers_lps=tuple(den_pts),
            target_implant_points_lps=tuple(tgt_pts),
            min_pairwise_marker_spacing_mm=None,
            max_pairwise_length_mismatch_mm=None,
            marker_convex_span_mm=None,
            non_coplanar_thickness_mm=None,
            cbct_centroid_lps=None,
            denture_centroid_lps=None,
            pca_singular_values_mm=None,
            denture_pca_singular_values_mm=None,
            principal_axes_lps=None,
            principal_radii_mm=None,
            reflection_detected=False,
            kabsch_unconstrained_det=None,
            rotation_denture_to_cbct_lps=None,
            translation_denture_to_cbct_mm=None,
            transform_denture_to_cbct_lps=None,
            marker_residuals_mm=None,
            fre_rms_mm=None,
            max_marker_residual_mm=None,
            estimated_fle_rms_mm=None,
            target_lever_arm_factors=() if n_t == 0 else None,
            predicted_target_tre_mm=() if n_t == 0 else None,
            max_predicted_tre_mm=None,
            passed=False,
            status="FAIL",
            failure_reasons=tuple(early_reasons),
            min_fle_rms_mm=min_fle_floor,
            effective_fle_rms_mm=None,
        )

    n_m = n_p
    inv_sqrt_n = 1.0 / math.sqrt(float(n_m))

    # 1. Two-pass compensated centroids & centered coordinates (eliminating 1000 mm cancellation).
    pat_c, pat_c0, pat_dc, xc_pat = _two_pass_centered(pat_pts, "patient_markers_lps")
    den_c, _, _, xc_den = _two_pass_centered(den_pts, "denture_markers_lps")

    # 2. Exact pairwise Euclidean distance invariants computed on two-pass centered coordinates.
    min_d_pat = math.inf
    min_d_den = math.inf
    max_d_pat = 0.0
    max_d_den = 0.0
    max_mismatch = 0.0

    for i in range(n_m - 1):
        px_i, py_i, pz_i = float(xc_pat[i, 0]), float(xc_pat[i, 1]), float(xc_pat[i, 2])
        dx_i, dy_i, dz_i = float(xc_den[i, 0]), float(xc_den[i, 1]), float(xc_den[i, 2])
        for j in range(i + 1, n_m):
            dp = math.hypot(
                px_i - float(xc_pat[j, 0]),
                py_i - float(xc_pat[j, 1]),
                pz_i - float(xc_pat[j, 2]),
            )
            dd = math.hypot(
                dx_i - float(xc_den[j, 0]),
                dy_i - float(xc_den[j, 1]),
                dz_i - float(xc_den[j, 2]),
            )
            if not (math.isfinite(dp) and math.isfinite(dd)):
                raise DualScanMarkerQCError("markers: PAIRWISE_DISTANCE_OVERFLOW")
            if dp < min_d_pat:
                min_d_pat = dp
            if dd < min_d_den:
                min_d_den = dd
            if dp > max_d_pat:
                max_d_pat = dp
            if dd > max_d_den:
                max_d_den = dd
            diff = abs(dp - dd)
            if diff > max_mismatch:
                max_mismatch = diff

    min_spacing = min(min_d_pat, min_d_den)
    convex_span = min(max_d_pat, max_d_den)

    # 3. Exact 3D PCA singular values & principal inertia radii around two-pass centroids.
    sv_pat, axes_pat, xc_pat_scaled, _ = _pca_svd_pow2(xc_pat, "patient_markers_lps")
    sv_den, _, xc_den_scaled, _ = _pca_svd_pow2(xc_den, "denture_markers_lps")

    non_coplanar_thickness = 2.0 * min(sv_pat[2], sv_den[2]) * inv_sqrt_n

    f1 = math.hypot(sv_pat[1], sv_pat[2]) * inv_sqrt_n
    f2 = math.hypot(sv_pat[0], sv_pat[2]) * inv_sqrt_n
    f3 = math.hypot(sv_pat[0], sv_pat[1]) * inv_sqrt_n
    principal_radii: Vec3 = (f1, f2, f3)

    f1_den = math.hypot(sv_den[1], sv_den[2]) * inv_sqrt_n
    rank_underdetermined = (
        f1 <= _COLLINEAR_RADIUS_EPS * max(1.0, sv_pat[0])
        or f1_den <= _COLLINEAR_RADIUS_EPS * max(1.0, sv_den[0])
    )

    reflection_detected = False
    kabsch_det_opt: Optional[float] = None
    rot_opt: Optional[Mat3x3] = None
    trans_opt: Optional[Vec3] = None
    tf_opt: Optional[Mat4x4] = None
    residuals_opt: Optional[Tuple[float, ...]] = None
    fre_opt: Optional[float] = None
    max_res_opt: Optional[float] = None
    fle_opt: Optional[float] = None
    eff_fle_opt: Optional[float] = None
    levers_opt: Optional[Tuple[float, ...]] = () if n_t == 0 else None
    tres_opt: Optional[Tuple[float, ...]] = () if n_t == 0 else None
    max_tre_opt: Optional[float] = None

    if not rank_underdetermined:
        # 4. Proper-rotation SO(3) Kabsch SVD on power-of-two normalized centered clouds.
        cross_cov = xc_pat_scaled.T @ xc_den_scaled
        if cross_cov.shape != (3, 3) or not np.all(np.isfinite(cross_cov)):
            raise DualScanMarkerQCError("kabsch: NON_FINITE_CROSS_COVARIANCE")
        try:
            u_mat, sv_cov, vt_mat = np.linalg.svd(cross_cov, full_matrices=False)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            raise DualScanMarkerQCError("kabsch: SVD_FAILED") from None
        if u_mat.shape != (3, 3) or sv_cov.shape != (3,) or vt_mat.shape != (3, 3):
            raise DualScanMarkerQCError("kabsch: SVD_SHAPE_INVALID")
        if not (np.all(np.isfinite(u_mat)) and np.all(np.isfinite(sv_cov)) and np.all(np.isfinite(vt_mat))):
            raise DualScanMarkerQCError("kabsch: SVD_NON_FINITE")

        uv_raw = u_mat @ vt_mat
        uv_tuple: Mat3x3 = (
            (float(uv_raw[0, 0]), float(uv_raw[0, 1]), float(uv_raw[0, 2])),
            (float(uv_raw[1, 0]), float(uv_raw[1, 1]), float(uv_raw[1, 2])),
            (float(uv_raw[2, 0]), float(uv_raw[2, 1]), float(uv_raw[2, 2])),
        )
        det_uv = _det3x3_exact(uv_tuple)
        kabsch_det_opt = float(det_uv)

        reflection_detected = bool(
            det_uv < 0.0 and float(sv_cov[2]) > _REFLECTION_SV_REL_EPS * max(float(sv_cov[0]), 1.0e-30)
        )

        u_proper = u_mat.copy()
        if det_uv < 0.0:
            u_proper[:, 2] = -u_proper[:, 2]
        rot_np = u_proper @ vt_mat
        rot_tuple: Mat3x3 = (
            (float(rot_np[0, 0]), float(rot_np[0, 1]), float(rot_np[0, 2])),
            (float(rot_np[1, 0]), float(rot_np[1, 1]), float(rot_np[1, 2])),
            (float(rot_np[2, 0]), float(rot_np[2, 1]), float(rot_np[2, 2])),
        )
        det_proper = _det3x3_exact(rot_tuple)
        if not (0.9999 < det_proper < 1.0001) or _ortho3x3_max_err(rot_tuple) > 1.0e-6:
            raise DualScanMarkerQCError("kabsch: IMPROPER_OR_NON_ORTHOGONAL_ROTATION")

        tx = pat_c[0] - (rot_tuple[0][0] * den_c[0] + rot_tuple[0][1] * den_c[1] + rot_tuple[0][2] * den_c[2])
        ty = pat_c[1] - (rot_tuple[1][0] * den_c[0] + rot_tuple[1][1] * den_c[1] + rot_tuple[1][2] * den_c[2])
        tz = pat_c[2] - (rot_tuple[2][0] * den_c[0] + rot_tuple[2][1] * den_c[1] + rot_tuple[2][2] * den_c[2])
        if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz)):
            raise DualScanMarkerQCError("kabsch: TRANSLATION_OVERFLOW")
        if max(abs(tx), abs(ty), abs(tz)) > _MAX_COORD_MM:
            raise DualScanMarkerQCError("kabsch: TRANSLATION_OUT_OF_RANGE")

        tf_np = np.eye(4, dtype=np.float64)
        tf_np[:3, :3] = rot_np
        tf_np[0, 3] = tx
        tf_np[1, 3] = ty
        tf_np[2, 3] = tz
        try:
            _frames_assert_rigid(tf_np, name="transform_denture_to_cbct_lps")
        except FrameError:
            raise DualScanMarkerQCError("kabsch: ASSERT_RIGID_FAILED") from None

        rot_opt = rot_tuple
        trans_opt = (float(tx), float(ty), float(tz))
        tf_opt = (
            (rot_tuple[0][0], rot_tuple[0][1], rot_tuple[0][2], float(tx)),
            (rot_tuple[1][0], rot_tuple[1][1], rot_tuple[1][2], float(ty)),
            (rot_tuple[2][0], rot_tuple[2][1], rot_tuple[2][2], float(tz)),
            (0.0, 0.0, 0.0, 1.0),
        )

        # 5. Exact centered residuals & FRE RMS (immune to 1000 mm translation cancellation).
        err_mat = xc_den @ rot_np.T - xc_pat
        if not np.all(np.isfinite(err_mat)):
            raise DualScanMarkerQCError("kabsch: NON_FINITE_RESIDUALS")
        res_list: List[float] = []
        for idx in range(n_m):
            ri = math.hypot(float(err_mat[idx, 0]), float(err_mat[idx, 1]), float(err_mat[idx, 2]))
            if not math.isfinite(ri) or ri > _MAX_COORD_MM:
                raise DualScanMarkerQCError("kabsch: RESIDUAL_OVERFLOW")
            res_list.append(ri)
        residuals_opt = tuple(res_list)
        fre_rms = math.sqrt(math.fsum(r * r for r in res_list) / float(n_m))
        max_res = max(res_list)
        est_fle = fre_rms * math.sqrt(float(n_m) / float(n_m - 2))
        eff_fle = max(est_fle, min_fle_floor)
        if not (
            math.isfinite(fre_rms)
            and math.isfinite(max_res)
            and math.isfinite(est_fle)
            and math.isfinite(eff_fle)
            and fre_rms <= _MAX_COORD_MM
            and est_fle <= _MAX_COORD_MM
            and eff_fle <= _MAX_COORD_MM
        ):
            raise DualScanMarkerQCError("kabsch: FRE_OR_FLE_OVERFLOW")
        fre_opt = float(fre_rms)
        max_res_opt = float(max_res)
        fle_opt = float(est_fle)
        eff_fle_opt = float(eff_fle)

        # 6. Exact Fitzpatrick, West & Maurer (IEEE TMI 1998) predicted TRE at target implant points.
        if n_t >= 1:
            inv_sqrt_nm2 = 1.0 / math.sqrt(float(n_m - 2))
            levers_calc: List[float] = []
            tres_calc: List[float] = []
            for t_pt in tgt_pts:
                # Two-pass compensated offset relative to patient marker centroid.
                qx = (t_pt[0] - pat_c0[0]) - pat_dc[0]
                qy = (t_pt[1] - pat_c0[1]) - pat_dc[1]
                qz = (t_pt[2] - pat_c0[2]) - pat_dc[2]
                if not (math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
                    raise DualScanMarkerQCError("target_implant_points_lps: OFFSET_OVERFLOW")

                c0 = axes_pat[0][0] * qx + axes_pat[0][1] * qy + axes_pat[0][2] * qz
                c1 = axes_pat[1][0] * qx + axes_pat[1][1] * qy + axes_pat[1][2] * qz
                c2 = axes_pat[2][0] * qx + axes_pat[2][1] * qy + axes_pat[2][2] * qz
                if not (math.isfinite(c0) and math.isfinite(c1) and math.isfinite(c2)):
                    raise DualScanMarkerQCError("target_implant_points_lps: PROJECTION_OVERFLOW")

                d0 = math.hypot(c1, c2)
                d1 = math.hypot(c0, c2)
                d2 = math.hypot(c0, c1)
                r0_ratio = d0 / f1
                r1_ratio = d1 / f2
                r2_ratio = d2 / f3
                if not (math.isfinite(r0_ratio) and math.isfinite(r1_ratio) and math.isfinite(r2_ratio)):
                    raise DualScanMarkerQCError("target_implant_points_lps: LEVER_RATIO_OVERFLOW")

                rho = math.hypot(r0_ratio, r1_ratio, r2_ratio)
                factor_1_rho = math.hypot(1.0, rho / _SQRT_3)
                gamma = factor_1_rho * inv_sqrt_nm2
                tre_val = fre_rms * gamma if eff_fle <= est_fle else eff_fle * factor_1_rho * inv_sqrt_n
                if not (math.isfinite(gamma) and math.isfinite(tre_val)) or tre_val > _MAX_COORD_MM:
                    raise DualScanMarkerQCError("target_implant_points_lps: PREDICTED_TRE_OVERFLOW")
                levers_calc.append(float(gamma))
                tres_calc.append(float(tre_val))

            levers_opt = tuple(levers_calc)
            tres_opt = tuple(tres_calc)
            max_tre_opt = max(tres_calc)

    # 7. Assemble exact closed failure_reasons in canonical order with scale-aware boundary tolerance.
    reasons_out: List[str] = []
    if n_m < min_cnt_thr:
        reasons_out.append("INSUFFICIENT_MARKERS")
    if min_spacing < min_sp_thr - _boundary_tol(min_sp_thr):
        reasons_out.append("COINCIDENT_OR_TOO_CLOSE_MARKERS")
    if rank_underdetermined or non_coplanar_thickness < min_thick_thr - _boundary_tol(min_thick_thr):
        reasons_out.append("COLLINEAR_OR_COPLANAR_MARKERS")
    if max_mismatch > max_mm_thr + _boundary_tol(max_mm_thr):
        reasons_out.append("CORRESPONDENCE_LENGTH_MISMATCH")
    if (not rank_underdetermined) and reflection_detected:
        reasons_out.append("REFLECTION_DETECTED")
    if (not rank_underdetermined) and (fre_opt is not None) and (fre_opt > max_fre_thr + _boundary_tol(max_fre_thr)):
        reasons_out.append("FRE_EXCEEDED")
    if (
        (not rank_underdetermined)
        and (n_t >= 1)
        and (max_tre_opt is not None)
        and (max_tre_opt > max_tre_thr + _boundary_tol(max_tre_thr))
    ):
        reasons_out.append("PREDICTED_TRE_EXCEEDED")
    if convex_span < min_span_thr - _boundary_tol(min_span_thr):
        reasons_out.append("MARKER_SPAN_INSUFFICIENT")

    passed_flag = len(reasons_out) == 0
    status_str = "PASS" if passed_flag else "FAIL"

    return DualScanMarkerRegistrationQC(
        case_id=clean_case_id,
        n_cbct_markers=n_p,
        n_denture_markers=n_d,
        n_target_points=n_t,
        thresholds=thresholds,
        cbct_markers_lps=tuple(pat_pts),
        denture_markers_lps=tuple(den_pts),
        target_implant_points_lps=tuple(tgt_pts),
        min_pairwise_marker_spacing_mm=float(min_spacing),
        max_pairwise_length_mismatch_mm=float(max_mismatch),
        marker_convex_span_mm=float(convex_span),
        non_coplanar_thickness_mm=float(non_coplanar_thickness),
        cbct_centroid_lps=pat_c,
        denture_centroid_lps=den_c,
        pca_singular_values_mm=sv_pat,
        denture_pca_singular_values_mm=sv_den,
        principal_axes_lps=axes_pat,
        principal_radii_mm=principal_radii,
        reflection_detected=reflection_detected,
        kabsch_unconstrained_det=kabsch_det_opt,
        rotation_denture_to_cbct_lps=rot_opt,
        translation_denture_to_cbct_mm=trans_opt,
        transform_denture_to_cbct_lps=tf_opt,
        marker_residuals_mm=residuals_opt,
        fre_rms_mm=fre_opt,
        max_marker_residual_mm=max_res_opt,
        estimated_fle_rms_mm=fle_opt,
        target_lever_arm_factors=levers_opt,
        predicted_target_tre_mm=tres_opt,
        max_predicted_tre_mm=max_tre_opt,
        passed=passed_flag,
        status=status_str,
        failure_reasons=tuple(reasons_out),
        min_fle_rms_mm=min_fle_floor,
        effective_fle_rms_mm=eff_fle_opt,
    )
