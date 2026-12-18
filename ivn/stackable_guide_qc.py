"""V2-140 (BSP-M6-06 / BSP-M7-08): Stackable Full-Arch Bone-Reduction & Implant Guide
Multi-Piece Registration Alignment, Stack-Height & Prosthetic Conversion Clearance QC
in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical or vendor defaults: every tolerance and acceptance threshold
  MUST be supplied explicitly by the caller via :class:`StackableGuideThresholds`.
- Verifies rigid multi-piece seating alignment across the Base/Bone-Reduction Guide,
  Carrier/Osteotomy Guide, and Prosthetic Conversion Guide coupled via vertical pins,
  magnet sockets, or dovetail slots:
  1. Exact pairwise anchor position mismatch ``max |base_i - carrier_i|`` and proper-rotation
     ``SO(3)`` Kabsch fit (validated via ``ivn.frames.assert_rigid``), flagging
     ``IMPROPER_REFLECTION_DETECTED`` when a mirrored carrier is paired with the base.
  2. Exact 2D projected anchor convex-hull area (``anchor_tripod_area_mm2``) and max span
     (``anchor_tripod_span_mm``) perpendicular to the shared insertion axis.
  3. Exact max pairwise indexing-anchor axis divergence (deg) catching non-parallel binding pins.
  4. Exact signed bone-reduction plane clearance for every planned implant platform
     ``dot(platform - plane_point, -occlusal_normal)`` ensuring platforms sit safely below
     the reduction cut plane. Wave20 SG-1: when the caller supplies BOTH per-platform
     ``implant_platform_axes_lps`` and ``implant_platform_radii_mm`` the clearance is the exact
     highest-rim clearance of the tilted circular platform
     ``(plane_point - c).n - r * |a x n|`` (== ``r * sqrt(1 - (a.n)^2)``) and
     ``platform_rim_clearance_checked=True``. Omitting both keeps the legacy point (centre-only)
     model with ``platform_rim_clearance_checked=False`` so callers can REQUIRE rim-checked
     clearance; supplying only one of them (or mismatched lengths / zero axis / negative or
     non-finite radius) fails closed with ``StackableGuideError``.
  5. Total assembled stack height and inter-tier contact seating gap verification.
- 100% ``SE(3) 1000 mm`` invariant (< 1e-11) with scale-aware ULP boundary consistency
  (``1e-9 * max(1.0, abs(thr))``) and direction norms scale-guarded against ``1e200`` and
  subnormal ``1e-320`` vectors.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from collections import UserList, deque
from dataclasses import dataclass, fields as _dc_fields
import math
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import unicodedata

import numpy as np

from ivn.frames import FrameError, assert_rigid
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "StackableGuideError",
    "ALLOWED_COUPLING_KINDS",
    "ALLOWED_COUPLING_KIND_SET",
    "STACKABLE_GUIDE_FAILURE_REASONS",
    "STACKABLE_GUIDE_FAILURE_REASON_SET",
    "IndexingAnchorSpec",
    "BoneReductionPlaneSpec",
    "StackableGuideThresholds",
    "StackableGuideAssemblyQC",
    "evaluate_stackable_guide_assembly_qc",
]

# Bound module-load guard references so post-import attribute monkeypatching on
# ivn.phi_f06_guard or ivn.frames cannot weaken validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_DICOM_GEOMETRY_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)
_assert_rigid = assert_rigid

ALLOWED_COUPLING_KINDS: Tuple[str, ...] = (
    "vertical_pin",
    "magnet_socket",
    "dovetail_slot",
)
ALLOWED_COUPLING_KIND_SET: FrozenSet[str] = frozenset(ALLOWED_COUPLING_KINDS)

STACKABLE_GUIDE_FAILURE_REASONS: Tuple[str, ...] = (
    "INSUFFICIENT_INDEXING_ANCHORS",
    "ANCHOR_MISMATCH_EXCEEDED",
    "ANCHOR_AXIS_DIVERGENCE_EXCEEDED",
    "ANCHOR_TRIPOD_SPAN_INSUFFICIENT",
    "ANCHOR_TRIPOD_AREA_INSUFFICIENT",
    "BONE_REDUCTION_CLEARANCE_VIOLATION",
    "STACK_HEIGHT_EXCEEDED",
    "INTER_TIER_SEATING_GAP_EXCEEDED",
    "IMPROPER_REFLECTION_DETECTED",
)
STACKABLE_GUIDE_FAILURE_REASON_SET: FrozenSet[str] = frozenset(STACKABLE_GUIDE_FAILURE_REASONS)

_MAX_ANCHORS = 512
_MAX_IMPLANT_PLATFORMS = 512
_MAX_AXIS_DIVERGENCE_THRESHOLD_DEG = 180.0

# Scale-aware ULP boundary consistency tolerance absorbing float64 SE(3) 1000 mm roundoff.
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-12
_LINEAR_2D_SV_REL_TOL = 1e-6
_COV_2D_SV_REL_TOL = 1e-12
_NONCOPLANAR_3D_SV_REL_TOL = 2e-2
_NONCOPLANAR_3D_COV_REL_TOL = 4e-4
_NONCOPLANAR_3D_SV_AMBIGUITY_MIN = 1e-2
_NONCOPLANAR_3D_COV_AMBIGUITY_MIN = 1e-4
_RANK_ROUNDOFF_REL_BAND = 1e-6
_REFLECTION_RMS_SEP_REL_TOL = 1e-6
_AMBIGUOUS_MIRROR_RMS_DOMINANCE = 0.5
_MIN_AXIS_MEAN_NORM = 1e-3

_ALLOWED_NUMPY_INT_TYPES = frozenset(
    {
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.intc,
        np.longlong,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.uintc,
        np.ulonglong,
    }
)
_ALLOWED_NUMPY_FLOAT_TYPES = frozenset(
    {
        np.float16,
        np.float32,
        np.float64,
    }
)
_ALLOWED_NUMPY_SCALAR_TYPES = _ALLOWED_NUMPY_INT_TYPES | _ALLOWED_NUMPY_FLOAT_TYPES


class StackableGuideError(ValueError):
    """Fail-closed zero-echo domain error for stackable surgical guide assembly QC."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _canonical_id_key(identifier: str) -> str:
    return unicodedata.normalize("NFKC", identifier)


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        cleaned = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideError(str(exc)) from None
    if cleaned in _DICOM_GEOMETRY_KEYS:
        raise StackableGuideError(f"{field_name}: PHI_MARKER_DETECTED")
    return cleaned


def _coerce_finite_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise StackableGuideError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_SCALAR_TYPES:
        raise StackableGuideError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise StackableGuideError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out):
        raise StackableGuideError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(out)


def _coerce_strict_int(value: object, label: str) -> int:
    """Accept exact Python int or concrete NumPy integer scalar (reject bool/float/subclasses)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise StackableGuideError(f"{label}: INVALID_INT_TYPE")
    if vtype is not int and vtype not in _ALLOWED_NUMPY_INT_TYPES:
        raise StackableGuideError(f"{label}: INVALID_INT_TYPE")
    return int(value)  # type: ignore[arg-type]


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise StackableGuideError(f"{label}: INVALID_FLOAT_FIELD")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise StackableGuideError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise StackableGuideError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(value: object, label: str) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool ndarray of length 3 and return plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise StackableGuideError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]"),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise StackableGuideError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]"),  # type: ignore[index]
        )
    raise StackableGuideError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise StackableGuideError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]"),
        _require_exact_float(value[1], f"{label}[1]"),
        _require_exact_float(value[2], f"{label}[2]"),
    )


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-320 underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise StackableGuideError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise StackableGuideError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise StackableGuideError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not math.isfinite(val):
        raise StackableGuideError("vec3: DOT_PRODUCT_OVERFLOW")
    return val


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz)):
        raise StackableGuideError("vec3: CROSS_PRODUCT_OVERFLOW")
    return (cx, cy, cz)


def _dist3(a: Tuple[float, float, float], b: Tuple[float, float, float], label: str) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise StackableGuideError(f"{label}: COORDINATE_DIFFERENCE_OVERFLOW")
    dist = math.hypot(dx, dy, dz)
    if not math.isfinite(dist):
        raise StackableGuideError(f"{label}: DISTANCE_OVERFLOW")
    return _clean_zero(dist)


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/vendor defaults)
# =============================================================================


def _validate_anchor_spec_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _ANCHOR_SPEC_FIELDS,
            label="anchor",
            expected_type=IndexingAnchorSpec,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideError(str(exc)) from None

    _guard_identifier(raw["anchor_id"], "anchor_id")
    base_pt = _require_exact_vec3(raw["base_point_lps"], "base_point_lps")
    carrier_pt = _require_exact_vec3(raw["carrier_point_lps"], "carrier_point_lps")
    _dist3(base_pt, carrier_pt, "anchor_mismatch")
    ax = _require_exact_vec3(raw["axis_lps"], "axis_lps")
    _safe_unit_vec3(ax, "axis_lps")
    rad = _require_exact_float(raw["nominal_radius_mm"], "nominal_radius_mm")
    if rad <= 0.0:
        raise StackableGuideError("nominal_radius_mm: MUST_BE_POSITIVE")
    kind = raw["coupling_kind"]
    if type(kind) is not str or kind not in ALLOWED_COUPLING_KIND_SET:
        raise StackableGuideError("coupling_kind: INVALID_COUPLING_KIND")
    return raw


def _validate_reduction_plane_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _REDUCTION_PLANE_FIELDS,
            label="reduction_plane",
            expected_type=BoneReductionPlaneSpec,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideError(str(exc)) from None

    _require_exact_vec3(raw["plane_point_lps"], "plane_point_lps")
    occ = _require_exact_vec3(raw["occlusal_normal_lps"], "occlusal_normal_lps")
    _safe_unit_vec3(occ, "occlusal_normal_lps")
    target_space = _require_exact_float(raw["target_restorative_space_mm"], "target_restorative_space_mm")
    if target_space <= 0.0:
        raise StackableGuideError("target_restorative_space_mm: MUST_BE_POSITIVE")
    return raw


def _validate_thresholds_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=StackableGuideThresholds,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideError(str(exc)) from None

    min_anc = _require_exact_int(raw["min_indexing_anchors"], "min_indexing_anchors")
    max_mis = _require_exact_float(raw["max_anchor_position_mismatch_mm"], "max_anchor_position_mismatch_mm")
    max_div = _require_exact_float(raw["max_anchor_axis_divergence_deg"], "max_anchor_axis_divergence_deg")
    min_span = _require_exact_float(raw["min_anchor_tripod_span_mm"], "min_anchor_tripod_span_mm")
    min_area = _require_exact_float(raw["min_anchor_tripod_area_mm2"], "min_anchor_tripod_area_mm2")
    min_clr = _require_exact_float(raw["min_reduction_plane_clearance_mm"], "min_reduction_plane_clearance_mm")
    max_h = _require_exact_float(raw["max_total_stack_height_mm"], "max_total_stack_height_mm")
    max_gap = _require_exact_float(raw["max_seating_gap_mm"], "max_seating_gap_mm")

    if not (1 <= min_anc <= _MAX_ANCHORS):
        raise StackableGuideError("min_indexing_anchors: OUT_OF_RANGE")
    if max_mis < 0.0:
        raise StackableGuideError("max_anchor_position_mismatch_mm: MUST_BE_NON_NEGATIVE")
    if not (0.0 <= max_div <= _MAX_AXIS_DIVERGENCE_THRESHOLD_DEG):
        raise StackableGuideError("max_anchor_axis_divergence_deg: OUT_OF_RANGE")
    if min_span <= 0.0:
        raise StackableGuideError("min_anchor_tripod_span_mm: MUST_BE_POSITIVE")
    if min_area <= 0.0:
        raise StackableGuideError("min_anchor_tripod_area_mm2: MUST_BE_POSITIVE")
    if min_clr < 0.0:
        raise StackableGuideError("min_reduction_plane_clearance_mm: MUST_BE_NON_NEGATIVE")
    if max_h <= 0.0:
        raise StackableGuideError("max_total_stack_height_mm: MUST_BE_POSITIVE")
    if max_gap < 0.0:
        raise StackableGuideError("max_seating_gap_mm: MUST_BE_NON_NEGATIVE")
    return raw


@dataclass(frozen=True)
class IndexingAnchorSpec:
    """Inter-tier indexing coupling specification between Base and Carrier guides in ``CBCT_LPS``."""

    anchor_id: str
    base_point_lps: Tuple[float, float, float]
    carrier_point_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    nominal_radius_mm: float
    coupling_kind: str = "vertical_pin"

    def __post_init__(self) -> None:
        if type(self) is not IndexingAnchorSpec:
            raise StackableGuideError("anchor: SUBCLASS_FORBIDDEN")
        aid = _guard_identifier(self.anchor_id, "anchor_id")
        b_pt = _coerce_vec3(self.base_point_lps, "base_point_lps")
        c_pt = _coerce_vec3(self.carrier_point_lps, "carrier_point_lps")
        ax = _coerce_vec3(self.axis_lps, "axis_lps")
        rad = _coerce_finite_float(self.nominal_radius_mm, "nominal_radius_mm")
        kind = self.coupling_kind
        if type(kind) is not str or kind not in ALLOWED_COUPLING_KIND_SET:
            raise StackableGuideError("coupling_kind: INVALID_COUPLING_KIND")
        object.__setattr__(self, "anchor_id", aid)
        object.__setattr__(self, "base_point_lps", b_pt)
        object.__setattr__(self, "carrier_point_lps", c_pt)
        object.__setattr__(self, "axis_lps", ax)
        object.__setattr__(self, "nominal_radius_mm", rad)
        _validate_anchor_spec_raw(self)

    def validate(self) -> None:
        _validate_anchor_spec_raw(self)


@dataclass(frozen=True)
class BoneReductionPlaneSpec:
    """Osteotomy bone-reduction cut plane and target prosthetic restorative space in ``CBCT_LPS``."""

    plane_point_lps: Tuple[float, float, float]
    occlusal_normal_lps: Tuple[float, float, float]
    target_restorative_space_mm: float

    def __post_init__(self) -> None:
        if type(self) is not BoneReductionPlaneSpec:
            raise StackableGuideError("reduction_plane: SUBCLASS_FORBIDDEN")
        p_pt = _coerce_vec3(self.plane_point_lps, "plane_point_lps")
        occ = _coerce_vec3(self.occlusal_normal_lps, "occlusal_normal_lps")
        space = _coerce_finite_float(self.target_restorative_space_mm, "target_restorative_space_mm")
        object.__setattr__(self, "plane_point_lps", p_pt)
        object.__setattr__(self, "occlusal_normal_lps", occ)
        object.__setattr__(self, "target_restorative_space_mm", space)
        _validate_reduction_plane_raw(self)

    def validate(self) -> None:
        _validate_reduction_plane_raw(self)


@dataclass(frozen=True)
class StackableGuideThresholds:
    """Explicit multi-piece stackable surgical guide QC thresholds supplied by caller/clinician."""

    min_indexing_anchors: int
    max_anchor_position_mismatch_mm: float
    max_anchor_axis_divergence_deg: float
    min_anchor_tripod_span_mm: float
    min_anchor_tripod_area_mm2: float
    min_reduction_plane_clearance_mm: float
    max_total_stack_height_mm: float
    max_seating_gap_mm: float

    def __post_init__(self) -> None:
        if type(self) is not StackableGuideThresholds:
            raise StackableGuideError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "min_indexing_anchors",
            _coerce_strict_int(self.min_indexing_anchors, "min_indexing_anchors"),
        )
        object.__setattr__(
            self,
            "max_anchor_position_mismatch_mm",
            _coerce_finite_float(self.max_anchor_position_mismatch_mm, "max_anchor_position_mismatch_mm"),
        )
        object.__setattr__(
            self,
            "max_anchor_axis_divergence_deg",
            _coerce_finite_float(self.max_anchor_axis_divergence_deg, "max_anchor_axis_divergence_deg"),
        )
        object.__setattr__(
            self,
            "min_anchor_tripod_span_mm",
            _coerce_finite_float(self.min_anchor_tripod_span_mm, "min_anchor_tripod_span_mm"),
        )
        object.__setattr__(
            self,
            "min_anchor_tripod_area_mm2",
            _coerce_finite_float(self.min_anchor_tripod_area_mm2, "min_anchor_tripod_area_mm2"),
        )
        object.__setattr__(
            self,
            "min_reduction_plane_clearance_mm",
            _coerce_finite_float(self.min_reduction_plane_clearance_mm, "min_reduction_plane_clearance_mm"),
        )
        object.__setattr__(
            self,
            "max_total_stack_height_mm",
            _coerce_finite_float(self.max_total_stack_height_mm, "max_total_stack_height_mm"),
        )
        object.__setattr__(
            self,
            "max_seating_gap_mm",
            _coerce_finite_float(self.max_seating_gap_mm, "max_seating_gap_mm"),
        )
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class StackableGuideAssemblyQC:
    """Self-verifying stackable full-arch bone-reduction & implant guide assembly QC report."""

    assembly_id: str
    anchors: Tuple[IndexingAnchorSpec, ...]
    reduction_plane: BoneReductionPlaneSpec
    implant_platforms_lps: Tuple[Tuple[float, float, float], ...]
    total_stack_height_mm: float
    inter_tier_seating_gap_mm: float
    thresholds: StackableGuideThresholds
    n_anchors: int
    n_implant_platforms: int
    shared_insertion_axis_lps: Tuple[float, float, float]
    per_anchor_position_mismatch_mm: Tuple[float, ...]
    max_anchor_position_mismatch_mm: Optional[float]
    kabsch_rms_mm: Optional[float]
    improper_reflection_detected: bool
    max_anchor_axis_divergence_deg: Optional[float]
    anchor_tripod_span_mm: Optional[float]
    anchor_tripod_area_mm2: Optional[float]
    per_platform_reduction_clearance_mm: Tuple[float, ...]
    min_reduction_plane_clearance_mm: float
    min_prosthetic_conversion_space_mm: float
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    # Wave20 SG-1: optional tilted-platform rim model (both or neither; see module docstring).
    implant_platform_axes_lps: Optional[Tuple[Tuple[float, float, float], ...]] = None
    implant_platform_radii_mm: Optional[Tuple[float, ...]] = None
    platform_rim_clearance_checked: bool = False
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        if type(self) is not StackableGuideAssemblyQC:
            raise StackableGuideError("stackable_guide_qc: SUBCLASS_FORBIDDEN")
        StackableGuideAssemblyQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _validate_strict_dataclass_dict(
                self,
                _QC_FIELDS,
                label="stackable_guide_qc",
                expected_type=StackableGuideAssemblyQC,
            )
        except PhiF06GuardError as exc:
            raise StackableGuideError(str(exc)) from None

        _guard_identifier(raw["assembly_id"], "assembly_id")

        raw_anchors = raw["anchors"]
        if type(raw_anchors) is not tuple or len(raw_anchors) > _MAX_ANCHORS:
            raise StackableGuideError("anchors: INVALID_TUPLE_OR_EXCEEDS_MAX")
        seen_canonical_ids: Set[str] = set()
        for anc in raw_anchors:
            anc_dict = _validate_anchor_spec_raw(anc)
            ckey = _canonical_id_key(anc_dict["anchor_id"])  # type: ignore[arg-type]
            if ckey in seen_canonical_ids:
                raise StackableGuideError("anchors: DUPLICATE_ANCHOR_ID")
            seen_canonical_ids.add(ckey)

        rp = raw["reduction_plane"]
        raw_rp = _validate_reduction_plane_raw(rp)

        raw_platforms = raw["implant_platforms_lps"]
        if (
            type(raw_platforms) is not tuple
            or len(raw_platforms) == 0
            or len(raw_platforms) > _MAX_IMPLANT_PLATFORMS
        ):
            raise StackableGuideError("implant_platforms_lps: INVALID_TUPLE_OR_EMPTY")
        platforms_exact: List[Tuple[float, float, float]] = []
        for idx, pt in enumerate(raw_platforms):
            platforms_exact.append(_require_exact_vec3(pt, f"implant_platforms_lps[{idx}]"))

        raw_axes = raw["implant_platform_axes_lps"]
        raw_radii = raw["implant_platform_radii_mm"]
        axes_exact: Optional[Tuple[Tuple[float, float, float], ...]] = None
        radii_exact: Optional[Tuple[float, ...]] = None
        if raw_axes is not None:
            if type(raw_axes) is not tuple:
                raise StackableGuideError("implant_platform_axes_lps: INVALID_TUPLE")
            axes_exact = tuple(
                _require_exact_vec3(ax, f"implant_platform_axes_lps[{idx}]") for idx, ax in enumerate(raw_axes)
            )
        if raw_radii is not None:
            if type(raw_radii) is not tuple:
                raise StackableGuideError("implant_platform_radii_mm: INVALID_TUPLE")
            radii_exact = tuple(
                _require_exact_float(rv, f"implant_platform_radii_mm[{idx}]") for idx, rv in enumerate(raw_radii)
            )
        _check_platform_rim_inputs(axes_exact, radii_exact, len(platforms_exact))
        rim_checked = _require_exact_bool(raw["platform_rim_clearance_checked"], "platform_rim_clearance_checked")
        if rim_checked is not (axes_exact is not None):
            raise StackableGuideError("platform_rim_clearance_checked: MISMATCH_RECOMPUTED")

        stack_h = _require_exact_float(raw["total_stack_height_mm"], "total_stack_height_mm")
        if stack_h <= 0.0:
            raise StackableGuideError("total_stack_height_mm: MUST_BE_POSITIVE")
        seating_gap = _require_exact_float(raw["inter_tier_seating_gap_mm"], "inter_tier_seating_gap_mm")
        if seating_gap < 0.0:
            raise StackableGuideError("inter_tier_seating_gap_mm: MUST_BE_NON_NEGATIVE")

        th = raw["thresholds"]
        _validate_thresholds_raw(th)

        n_anchors = _require_exact_int(raw["n_anchors"], "n_anchors")
        n_platforms = _require_exact_int(raw["n_implant_platforms"], "n_implant_platforms")
        shared_ax = _require_exact_vec3(raw["shared_insertion_axis_lps"], "shared_insertion_axis_lps")
        if abs(math.hypot(*shared_ax) - 1.0) > 1e-9:
            raise StackableGuideError("shared_insertion_axis_lps: NOT_UNIT_VECTOR")

        raw_per_anc = raw["per_anchor_position_mismatch_mm"]
        if type(raw_per_anc) is not tuple or len(raw_per_anc) != len(raw_anchors):
            raise StackableGuideError("per_anchor_position_mismatch_mm: LENGTH_MISMATCH")
        per_anc_floats: List[float] = []
        for idx, val in enumerate(raw_per_anc):
            vf = _require_exact_float(val, f"per_anchor_position_mismatch_mm[{idx}]")
            if vf < 0.0:
                raise StackableGuideError("per_anchor_position_mismatch_mm: NEGATIVE_VALUE")
            per_anc_floats.append(vf)

        improper_ref = _require_exact_bool(raw["improper_reflection_detected"], "improper_reflection_detected")

        raw_per_plat = raw["per_platform_reduction_clearance_mm"]
        if type(raw_per_plat) is not tuple or len(raw_per_plat) != len(platforms_exact):
            raise StackableGuideError("per_platform_reduction_clearance_mm: LENGTH_MISMATCH")
        per_plat_floats: List[float] = []
        for idx, val in enumerate(raw_per_plat):
            per_plat_floats.append(_require_exact_float(val, f"per_platform_reduction_clearance_mm[{idx}]"))

        min_clr = _require_exact_float(raw["min_reduction_plane_clearance_mm"], "min_reduction_plane_clearance_mm")
        min_conv = _require_exact_float(
            raw["min_prosthetic_conversion_space_mm"], "min_prosthetic_conversion_space_mm"
        )

        try:
            reasons = _validate_closed_failure_reasons(
                raw["failure_reasons"],
                STACKABLE_GUIDE_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise StackableGuideError(str(exc)) from None

        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise StackableGuideError("status: INVALID_STATUS")
        passed = _require_exact_bool(raw["passed"], "passed")

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise StackableGuideError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise StackableGuideError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise StackableGuideError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise StackableGuideError("review_mode: MUST_BE_DRAFT_AI")
        if raw["requires_doctor_confirmation"] is not True:
            raise StackableGuideError("requires_doctor_confirmation: MUST_BE_TRUE")

        # Full independent recomputation from inputs defeats every forged-PASS,
        # metric-nudge, reflection-masking, or dropped-platform/anchor tamper attempt.
        exp = _compute_stackable_qc_core(
            raw_anchors,
            rp,  # type: ignore[arg-type]
            tuple(platforms_exact),
            stack_h,
            seating_gap,
            th,  # type: ignore[arg-type]
            platform_axes=axes_exact,
            platform_radii=radii_exact,
        )

        if n_anchors != exp["n_anchors"] or n_platforms != exp["n_implant_platforms"]:
            raise StackableGuideError("counts: MISMATCH_RECOMPUTED")

        exp_shared = exp["shared_insertion_axis_lps"]
        for c_idx in range(3):
            if not _float_matches(shared_ax[c_idx], exp_shared[c_idx]):  # type: ignore[index]
                raise StackableGuideError("shared_insertion_axis_lps: MISMATCH_RECOMPUTED")

        for idx, (act_m, exp_m) in enumerate(zip(raw_per_anc, exp["per_anchor_position_mismatch_mm"])):  # type: ignore[arg-type]
            if not _float_matches(act_m, exp_m):
                raise StackableGuideError(f"per_anchor_position_mismatch_mm[{idx}]: MISMATCH_RECOMPUTED")

        opt_verified: Dict[str, Optional[float]] = {}
        for opt_key in (
            "max_anchor_position_mismatch_mm",
            "kabsch_rms_mm",
            "max_anchor_axis_divergence_deg",
            "anchor_tripod_span_mm",
            "anchor_tripod_area_mm2",
        ):
            act_v = raw[opt_key]
            exp_v = exp[opt_key]
            if exp_v is None:
                if act_v is not None:
                    raise StackableGuideError(f"{opt_key}: MUST_BE_NONE_WHEN_UNDEFINED")
                opt_verified[opt_key] = None
            else:
                act_f = _require_exact_float(act_v, opt_key)
                if act_f < 0.0:
                    raise StackableGuideError(f"{opt_key}: MUST_BE_NON_NEGATIVE")
                if opt_key == "max_anchor_axis_divergence_deg" and act_f > _MAX_AXIS_DIVERGENCE_THRESHOLD_DEG:
                    raise StackableGuideError(f"{opt_key}: OUT_OF_RANGE")
                if not _float_matches(act_f, exp_v):  # type: ignore[arg-type]
                    raise StackableGuideError(f"{opt_key}: MISMATCH_RECOMPUTED")
                opt_verified[opt_key] = act_f

        if len(per_anc_floats) >= 1 and opt_verified["max_anchor_position_mismatch_mm"] != max(per_anc_floats):
            raise StackableGuideError("max_anchor_position_mismatch_mm: AGGREGATE_MISMATCH")

        if improper_ref is not exp["improper_reflection_detected"]:
            raise StackableGuideError("improper_reflection_detected: MISMATCH_RECOMPUTED")

        for idx, (act_c, exp_c) in enumerate(zip(per_plat_floats, exp["per_platform_reduction_clearance_mm"])):  # type: ignore[arg-type]
            if not _float_matches(act_c, exp_c):
                raise StackableGuideError(f"per_platform_reduction_clearance_mm[{idx}]: MISMATCH_RECOMPUTED")

        if min_clr != min(per_plat_floats):
            raise StackableGuideError("min_reduction_plane_clearance_mm: AGGREGATE_MISMATCH")
        if not _float_matches(min_clr, exp["min_reduction_plane_clearance_mm"]):  # type: ignore[arg-type]
            raise StackableGuideError("min_reduction_plane_clearance_mm: MISMATCH_RECOMPUTED")
        rp_target_space = raw_rp["target_restorative_space_mm"]
        expected_conv = rp_target_space + min_clr  # type: ignore[operator]
        if not math.isfinite(expected_conv) or min_conv != expected_conv:
            raise StackableGuideError("min_prosthetic_conversion_space_mm: AGGREGATE_MISMATCH")
        if not _float_matches(min_conv, exp["min_prosthetic_conversion_space_mm"]):  # type: ignore[arg-type]
            raise StackableGuideError("min_prosthetic_conversion_space_mm: MISMATCH_RECOMPUTED")

        if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
            raise StackableGuideError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")


_ANCHOR_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(IndexingAnchorSpec))
_REDUCTION_PLANE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BoneReductionPlaneSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(StackableGuideThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(StackableGuideAssemblyQC))


# =============================================================================
# Analytical SE(3)-Invariant Stackable Guide Geometry & Kabsch Registration Core
# =============================================================================


def _orthonormal_plane_basis(
    w_hat: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Build deterministic right-handed orthonormal basis ``(e1, e2)`` with ``e1 x e2 = w_hat``."""
    wx, wy, wz = w_hat
    ax, ay, az = abs(wx), abs(wy), abs(wz)
    if ax <= ay and ax <= az:
        helper = (1.0, 0.0, 0.0)
    elif ay <= az:
        helper = (0.0, 1.0, 0.0)
    else:
        helper = (0.0, 0.0, 1.0)
    e1 = _safe_unit_vec3(_cross3(helper, w_hat), "plane_basis_e1")
    e2 = _safe_unit_vec3(_cross3(w_hat, e1), "plane_basis_e2")
    return e1, e2


def _two_pass_centered_points(pts: Sequence[Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Return cancellation-free ``(centroid, centered_pts)`` immune to 1000 mm translation drift."""
    arr = np.asarray(pts, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        c0 = np.mean(arr, axis=0, dtype=np.float64)
        rel0 = arr - c0
        if not (np.all(np.isfinite(c0)) and np.all(np.isfinite(rel0))):
            raise StackableGuideError("anchors: CENTROID_OVERFLOW")
        c = c0 + np.mean(rel0, axis=0, dtype=np.float64)
        centered = arr - c
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(centered))):
        raise StackableGuideError("anchors: CENTROID_OVERFLOW")
    return c, centered


def _convex_hull_area_2d(pts_2d: Sequence[Tuple[float, float]]) -> float:
    """Exact 2D convex-hull area (Andrew's monotone chain) returning 0.0 for collinear/clustered pins."""
    n = len(pts_2d)
    if n < 3:
        return 0.0
    sorted_pts = sorted(pts_2d)
    max_coord = max(max(abs(p[0]), abs(p[1])) for p in sorted_pts)
    if not math.isfinite(max_coord):
        raise StackableGuideError("anchors: TRIPOD_PROJECTION_OVERFLOW")
    if max_coord == 0.0:
        return 0.0
    dedup_eps = 1e-13 * max(1.0, max_coord)
    unique_pts: List[Tuple[float, float]] = [sorted_pts[0]]
    for pt in sorted_pts[1:]:
        prev = unique_pts[-1]
        if math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > dedup_eps:
            unique_pts.append(pt)
    if len(unique_pts) < 3:
        return 0.0

    def _cross2(
        o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]
    ) -> float:
        val = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        if not math.isfinite(val):
            raise StackableGuideError("anchors: TRIPOD_AREA_OVERFLOW")
        return val

    lower: List[Tuple[float, float]] = []
    for pt in unique_pts:
        while len(lower) >= 2 and _cross2(lower[-2], lower[-1], pt) <= 0.0:
            lower.pop()
        lower.append(pt)

    upper: List[Tuple[float, float]] = []
    for pt in reversed(unique_pts):
        while len(upper) >= 2 and _cross2(upper[-2], upper[-1], pt) <= 0.0:
            upper.pop()
        upper.append(pt)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0

    h0 = hull[0]
    twice_area_terms: List[float] = []
    for idx in range(1, len(hull) - 1):
        twice_area_terms.append(_cross2(h0, hull[idx], hull[idx + 1]))
    area = 0.5 * abs(math.fsum(twice_area_terms))
    if not math.isfinite(area):
        raise StackableGuideError("anchors: TRIPOD_AREA_OVERFLOW")
    return _clean_zero(area)


def _residual_rms(resid: np.ndarray, n_pts: int) -> float:
    """Compute scale-normalized RMS of (n, 3) residual vectors immune to overflow/underflow."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        max_abs = float(np.max(np.abs(resid))) if resid.size else 0.0
    if not math.isfinite(max_abs):
        raise StackableGuideError("anchors: KABSCH_RESIDUAL_OVERFLOW")
    if max_abs == 0.0:
        return 0.0
    scaled_sq: List[float] = []
    for i in range(n_pts):
        r0 = float(resid[i, 0]) / max_abs
        r1 = float(resid[i, 1]) / max_abs
        r2 = float(resid[i, 2]) / max_abs
        nrm = math.hypot(r0, r1, r2)
        scaled_sq.append(nrm * nrm)
    mean_scaled_sq = math.fsum(scaled_sq) / float(n_pts)
    if not math.isfinite(mean_scaled_sq) or mean_scaled_sq < 0.0:
        raise StackableGuideError("anchors: KABSCH_RESIDUAL_OVERFLOW")
    rms = max_abs * math.sqrt(mean_scaled_sq)
    if not math.isfinite(rms) or rms < 0.0:
        raise StackableGuideError("anchors: KABSCH_RESIDUAL_OVERFLOW")
    return _clean_zero(rms)


def _kabsch_so3_and_reflection(
    base_pts: Sequence[Tuple[float, float, float]],
    carrier_pts: Sequence[Tuple[float, float, float]],
    shared_axis_unit: Tuple[float, float, float],
) -> Tuple[float, bool]:
    """Compute proper-rotation ``SO(3)`` Kabsch RMS (validated via ``ivn.frames.assert_rigid``)
    and ``SE(3)``-invariant improper-reflection detection across both 2D insertion-plane and
    genuinely 3D non-coplanar anchor configurations.
    """
    c_base, x_centered = _two_pass_centered_points(base_pts)
    c_carrier, y_centered = _two_pass_centered_points(carrier_pts)
    n_pts = len(base_pts)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scale_x = float(np.max(np.abs(x_centered))) if x_centered.size else 0.0
        scale_y = float(np.max(np.abs(y_centered))) if y_centered.size else 0.0
    if not (math.isfinite(scale_x) and math.isfinite(scale_y)):
        raise StackableGuideError("anchors: KABSCH_COVARIANCE_OVERFLOW")

    if scale_x == 0.0 or scale_y == 0.0:
        r_so3 = np.eye(3, dtype=np.float64)
        r_orth = r_so3
        det_orth = 1.0
        s_vals = np.zeros(3, dtype=np.float64)
        x_norm = x_centered
        y_norm = y_centered
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x_norm = x_centered / scale_x
            y_norm = y_centered / scale_y
            h_3d = x_norm.T @ y_norm
        if not (np.all(np.isfinite(x_norm)) and np.all(np.isfinite(y_norm)) and np.all(np.isfinite(h_3d))):
            raise StackableGuideError("anchors: KABSCH_COVARIANCE_OVERFLOW")

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            try:
                u_mat, s_vals, vt_mat = np.linalg.svd(h_3d)
            except np.linalg.LinAlgError:
                raise StackableGuideError("anchors: KABSCH_SVD_NONFINITE") from None
            r_orth = vt_mat.T @ u_mat.T
            det_orth = float(np.linalg.det(r_orth))
        if not (np.all(np.isfinite(r_orth)) and np.all(np.isfinite(s_vals)) and math.isfinite(det_orth)):
            raise StackableGuideError("anchors: KABSCH_SVD_NONFINITE")

        d_sign = 1.0 if det_orth >= 0.0 else -1.0
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r_so3 = vt_mat.T @ np.diag([1.0, 1.0, d_sign]) @ u_mat.T

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        t_so3 = c_carrier - (r_so3 @ c_base)
    if not (np.all(np.isfinite(r_so3)) and np.all(np.isfinite(t_so3))):
        raise StackableGuideError("anchors: KABSCH_TRANSFORM_OVERFLOW")

    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = r_so3
    t_mat[:3, 3] = t_so3
    try:
        _assert_rigid(t_mat, name="stackable_kabsch_so3")
    except FrameError as exc:
        raise StackableGuideError("kabsch_so3: NON_RIGID_TRANSFORM") from exc

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        resid = y_centered - (x_centered @ r_so3.T)
    if not np.all(np.isfinite(resid)):
        raise StackableGuideError("anchors: KABSCH_RESIDUAL_OVERFLOW")
    kabsch_rms = _residual_rms(resid, n_pts)

    # Reflection check:
    # 1. Always evaluate 2D insertion-plane chirality perpendicular to shared_axis_unit using
    #    linear singular values (1e-6) and consistent squared covariance tolerance (1e-12) with
    #    a conservative relative roundoff band (1e-6): det_2d < 0 unconditionally flags
    #    IMPROPER_REFLECTION_DETECTED.
    # 2. For pure out-of-plane 3D reflections (det_orth < 0 while det_2d >= 0), guard both rank
    #    cutoffs with a relative roundoff band (1e-6) and add a conservative ambiguity band
    #    (linear SV ratio in [1e-2, 2e-2), covariance ratio in [1e-4, 4e-4)) evaluated by
    #    proper SO(3) vs improper O(3)\SO(3) RMS separation and reflection RMS dominance so
    #    sub-tolerance near-planar Z jitter never false-fires while true vertical mirrors remain
    #    caught stably across SE(3) 1000 mm transforms without boundary flips.
    improper = False
    if scale_x > 0.0 and scale_y > 0.0:
        rank_guard = 1.0 - _RANK_ROUNDOFF_REL_BAND
        e1, e2 = _orthonormal_plane_basis(shared_axis_unit)
        e_basis = np.array([e1, e2], dtype=np.float64).T  # (3, 2)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x_2d = x_norm @ e_basis
            y_2d = y_norm @ e_basis
        if not (np.all(np.isfinite(x_2d)) and np.all(np.isfinite(y_2d))):
            raise StackableGuideError("anchors: KABSCH_2D_PROJECTION_OVERFLOW")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scale_x2 = float(np.max(np.abs(x_2d))) if x_2d.size else 0.0
            scale_y2 = float(np.max(np.abs(y_2d))) if y_2d.size else 0.0
        if scale_x2 > 0.0 and scale_y2 > 0.0:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                x_2d_n = x_2d / scale_x2
                y_2d_n = y_2d / scale_y2
                h_2d = x_2d_n.T @ y_2d_n
                try:
                    sx = np.linalg.svd(x_2d_n, compute_uv=False)
                    sy = np.linalg.svd(y_2d_n, compute_uv=False)
                    u2, s2, vt2 = np.linalg.svd(h_2d)
                except np.linalg.LinAlgError:
                    raise StackableGuideError("anchors: KABSCH_SVD_NONFINITE") from None
            if not (
                np.all(np.isfinite(sx))
                and np.all(np.isfinite(sy))
                and np.all(np.isfinite(s2))
                and np.all(np.isfinite(u2))
                and np.all(np.isfinite(vt2))
            ):
                raise StackableGuideError("anchors: KABSCH_SVD_NONFINITE")
            sv2_thr = _LINEAR_2D_SV_REL_TOL * rank_guard
            cov2_thr = _COV_2D_SV_REL_TOL * rank_guard
            if (
                float(sx[0]) > 0.0
                and float(sx[1]) >= sv2_thr * float(sx[0])
                and float(sy[0]) > 0.0
                and float(sy[1]) >= sv2_thr * float(sy[0])
                and float(s2[0]) > 0.0
                and float(s2[1]) >= cov2_thr * float(s2[0])
            ):
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    det_2d = float(np.linalg.det(vt2.T @ u2.T))
                if not math.isfinite(det_2d):
                    raise StackableGuideError("anchors: KABSCH_SVD_NONFINITE")
                if det_2d < 0.0:
                    improper = True

        if not improper and det_orth < 0.0:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                try:
                    sx3 = np.linalg.svd(x_norm, compute_uv=False)
                    sy3 = np.linalg.svd(y_norm, compute_uv=False)
                except np.linalg.LinAlgError:
                    raise StackableGuideError("anchors: KABSCH_SVD_NONFINITE") from None
            if not (np.all(np.isfinite(sx3)) and np.all(np.isfinite(sy3))):
                raise StackableGuideError("anchors: KABSCH_SVD_NONFINITE")
            sx3_0_norm = float(sx3[0])
            sy3_0_norm = float(sy3[0])
            s_vals_0 = float(s_vals[0])
            if sx3_0_norm > 0.0 and sy3_0_norm > 0.0 and s_vals_0 > 0.0:
                sx3_2 = float(sx3[2])
                sy3_2 = float(sy3[2])
                s_vals_2 = float(s_vals[2])
                sv_clear_thr = _NONCOPLANAR_3D_SV_REL_TOL * rank_guard
                cov_clear_thr = _NONCOPLANAR_3D_COV_REL_TOL * rank_guard
                sv_ambig_thr = _NONCOPLANAR_3D_SV_AMBIGUITY_MIN * rank_guard
                cov_ambig_thr = _NONCOPLANAR_3D_COV_AMBIGUITY_MIN * rank_guard
                is_clear_3d = (
                    sx3_2 >= sv_clear_thr * sx3_0_norm
                    and sy3_2 >= sv_clear_thr * sy3_0_norm
                    and s_vals_2 >= cov_clear_thr * s_vals_0
                )
                is_ambig_3d = (
                    not is_clear_3d
                    and sx3_2 >= sv_ambig_thr * sx3_0_norm
                    and sy3_2 >= sv_ambig_thr * sy3_0_norm
                    and s_vals_2 >= cov_ambig_thr * s_vals_0
                )
                if is_clear_3d or is_ambig_3d:
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        resid_orth = y_centered - (x_centered @ r_orth.T)
                    if not np.all(np.isfinite(resid_orth)):
                        raise StackableGuideError("anchors: KABSCH_RESIDUAL_OVERFLOW")
                    rms_orth = _residual_rms(resid_orth, n_pts)
                    sx3_0 = scale_x * sx3_0_norm
                    if not math.isfinite(sx3_0):
                        raise StackableGuideError("anchors: KABSCH_RESIDUAL_OVERFLOW")
                    rms_sep = kabsch_rms - rms_orth
                    rms_sep_min = _REFLECTION_RMS_SEP_REL_TOL * rank_guard * max(1.0, sx3_0)
                    if is_clear_3d:
                        if rms_sep >= rms_sep_min:
                            improper = True
                    elif (
                        rms_sep >= rms_sep_min
                        and kabsch_rms > 0.0
                        and rms_orth <= (_AMBIGUOUS_MIRROR_RMS_DOMINANCE + _RANK_ROUNDOFF_REL_BAND) * kabsch_rms
                    ):
                        improper = True

    return kabsch_rms, improper


def _check_platform_rim_inputs(
    axes: Optional[Tuple[Tuple[float, float, float], ...]],
    radii: Optional[Tuple[float, ...]],
    n_platforms: int,
) -> None:
    """Wave20 SG-1: both-or-neither, length-matched, non-zero axes, finite non-negative radii."""
    if axes is None and radii is None:
        return
    if axes is None or radii is None:
        raise StackableGuideError("implant_platform_rims: AXES_AND_RADII_MUST_BE_SUPPLIED_TOGETHER")
    if len(axes) != n_platforms or len(radii) != n_platforms:
        raise StackableGuideError("implant_platform_rims: LENGTH_MISMATCH_WITH_PLATFORMS")
    for idx, ax in enumerate(axes):
        _safe_unit_vec3(ax, f"implant_platform_axes_lps[{idx}]")
    for idx, rv in enumerate(radii):
        if not math.isfinite(rv) or rv < 0.0:
            raise StackableGuideError(f"implant_platform_radii_mm[{idx}]: MUST_BE_FINITE_NON_NEGATIVE")


def _compute_stackable_qc_core(
    anchors: Tuple[IndexingAnchorSpec, ...],
    reduction_plane: BoneReductionPlaneSpec,
    implant_platforms_lps: Tuple[Tuple[float, float, float], ...],
    total_stack_height_mm: float,
    inter_tier_seating_gap_mm: float,
    thresholds: StackableGuideThresholds,
    *,
    platform_axes: Optional[Tuple[Tuple[float, float, float], ...]] = None,
    platform_radii: Optional[Tuple[float, ...]] = None,
) -> Dict[str, object]:
    rp = object.__getattribute__(reduction_plane, "__dict__")
    th = object.__getattribute__(thresholds, "__dict__")

    plane_pt: Tuple[float, float, float] = rp["plane_point_lps"]
    n_occ = _safe_unit_vec3(rp["occlusal_normal_lps"], "occlusal_normal_lps")
    target_space: float = rp["target_restorative_space_mm"]

    n_anchors = len(anchors)
    n_platforms = len(implant_platforms_lps)

    unit_axes: List[Tuple[float, float, float]] = []
    base_pts: List[Tuple[float, float, float]] = []
    carrier_pts: List[Tuple[float, float, float]] = []
    mismatches: List[float] = []

    for idx, anc in enumerate(anchors):
        ad = object.__getattribute__(anc, "__dict__")
        b_pt: Tuple[float, float, float] = ad["base_point_lps"]
        c_pt: Tuple[float, float, float] = ad["carrier_point_lps"]
        u_ax = _safe_unit_vec3(ad["axis_lps"], f"anchors[{idx}].axis_lps")
        base_pts.append(b_pt)
        carrier_pts.append(c_pt)
        unit_axes.append(u_ax)
        mismatches.append(_dist3(b_pt, c_pt, f"anchors[{idx}].mismatch"))

    if n_anchors == 0:
        shared_axis = n_occ
    else:
        sum_x = math.fsum(u[0] for u in unit_axes)
        sum_y = math.fsum(u[1] for u in unit_axes)
        sum_z = math.fsum(u[2] for u in unit_axes)
        sum_norm = math.hypot(sum_x, sum_y, sum_z)
        axis_cutoff = _MIN_AXIS_MEAN_NORM * float(n_anchors)
        axis_tol = _BOUNDARY_REL_EPS * max(1.0, float(n_anchors))
        if math.isfinite(sum_norm) and sum_norm > axis_cutoff + axis_tol:
            shared_axis = _safe_unit_vec3((sum_x, sum_y, sum_z), "shared_insertion_axis_lps")
        else:
            shared_axis = n_occ

    max_mismatch: Optional[float] = _clean_zero(max(mismatches)) if n_anchors >= 1 else None

    # Exact max pairwise indexing-pin axis divergence (deg)
    max_axis_div: Optional[float]
    if n_anchors < 2:
        max_axis_div = None
    else:
        div_max = 0.0
        for i in range(n_anchors):
            ui = unit_axes[i]
            for j in range(i + 1, n_anchors):
                uj = unit_axes[j]
                sin_ij = math.hypot(*_cross3(ui, uj))
                cos_ij = _dot3(ui, uj)
                ang_deg = min(_MAX_AXIS_DIVERGENCE_THRESHOLD_DEG, max(0.0, math.degrees(math.atan2(sin_ij, cos_ij))))
                if ang_deg > div_max:
                    div_max = ang_deg
        max_axis_div = _clean_zero(div_max)

    # Exact 2D projected anchor span & convex-hull area perpendicular to shared_axis
    tripod_span: Optional[float]
    tripod_area: Optional[float]
    kabsch_rms: Optional[float]
    improper_reflection: bool

    if n_anchors < 2:
        tripod_span = None
        tripod_area = None
        kabsch_rms = None
        improper_reflection = False
    else:
        _c_base, x_centered = _two_pass_centered_points(base_pts)
        # Basis-free 2D projected pairwise span: ||(x_j - x_i)_perp|| = ||(x_j - x_i) x w_hat||
        span_max = 0.0
        for i in range(n_anchors):
            xi = (float(x_centered[i, 0]), float(x_centered[i, 1]), float(x_centered[i, 2]))
            for j in range(i + 1, n_anchors):
                xj = (float(x_centered[j, 0]), float(x_centered[j, 1]), float(x_centered[j, 2]))
                delta = (xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2])
                if not (math.isfinite(delta[0]) and math.isfinite(delta[1]) and math.isfinite(delta[2])):
                    raise StackableGuideError("anchors: TRIPOD_SPAN_OVERFLOW")
                d_perp = math.hypot(*_cross3(delta, shared_axis))
                if not math.isfinite(d_perp):
                    raise StackableGuideError("anchors: TRIPOD_SPAN_OVERFLOW")
                if d_perp > span_max:
                    span_max = d_perp
        tripod_span = _clean_zero(span_max)

        if n_anchors < 3:
            tripod_area = None
            kabsch_rms = None
            improper_reflection = False
        else:
            e1, e2 = _orthonormal_plane_basis(shared_axis)
            pts_2d: List[Tuple[float, float]] = []
            for i in range(n_anchors):
                xi = (float(x_centered[i, 0]), float(x_centered[i, 1]), float(x_centered[i, 2]))
                pts_2d.append((_dot3(xi, e1), _dot3(xi, e2)))
            tripod_area = _convex_hull_area_2d(pts_2d)
            kabsch_rms, improper_reflection = _kabsch_so3_and_reflection(base_pts, carrier_pts, shared_axis)

    # Exact signed bone-reduction plane clearance for every planned implant platform:
    # dot(platform - plane_point, -occlusal_normal) == (plane_point - platform) . occlusal_normal
    # (> 0 safely subcrestal below reduction cut; < 0 protruding above reduction cut).
    # Wave20 SG-1: with a per-platform axis a and radius r the highest rim point of the tilted
    # platform disk rises r * |a x n| above the centre along n, so the exact rim clearance is
    # (plane_point - c).n - r * |a x n|  (|a x n| == sqrt(1 - (a.n)^2), cancellation-free).
    _check_platform_rim_inputs(platform_axes, platform_radii, len(implant_platforms_lps))
    plat_clearances: List[float] = []
    for idx, plat in enumerate(implant_platforms_lps):
        dx = plane_pt[0] - plat[0]
        dy = plane_pt[1] - plat[1]
        dz = plane_pt[2] - plat[2]
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
            raise StackableGuideError(f"implant_platforms_lps[{idx}]: CLEARANCE_DIFFERENCE_OVERFLOW")
        centre_clr = _dot3((dx, dy, dz), n_occ)
        if platform_axes is not None and platform_radii is not None:
            a_hat = _safe_unit_vec3(platform_axes[idx], f"implant_platform_axes_lps[{idx}]")
            sin_tilt = min(1.0, math.hypot(*_cross3(a_hat, n_occ)))
            rim_clr = centre_clr - platform_radii[idx] * sin_tilt
            if not math.isfinite(rim_clr):
                raise StackableGuideError(f"implant_platforms_lps[{idx}]: RIM_CLEARANCE_OVERFLOW")
            signed_clr = _clean_zero(rim_clr)
        else:
            signed_clr = _clean_zero(centre_clr)
        plat_clearances.append(signed_clr)

    min_clr = _clean_zero(min(plat_clearances))
    min_conv_space = _clean_zero(target_space + min_clr)
    if not math.isfinite(min_conv_space):
        raise StackableGuideError("min_prosthetic_conversion_space_mm: NUMERIC_OVERFLOW")

    # Closed failure reason evaluation with scale-aware ULP boundary consistency
    reasons: List[str] = []
    if n_anchors < th["min_indexing_anchors"] or n_anchors < 3:
        reasons.append("INSUFFICIENT_INDEXING_ANCHORS")

    if max_mismatch is not None and (
        max_mismatch > th["max_anchor_position_mismatch_mm"] + _boundary_tol(th["max_anchor_position_mismatch_mm"])
    ):
        reasons.append("ANCHOR_MISMATCH_EXCEEDED")

    if max_axis_div is not None and (
        max_axis_div > th["max_anchor_axis_divergence_deg"] + _boundary_tol(th["max_anchor_axis_divergence_deg"])
    ):
        reasons.append("ANCHOR_AXIS_DIVERGENCE_EXCEEDED")

    if tripod_span is not None and (
        tripod_span < th["min_anchor_tripod_span_mm"] - _boundary_tol(th["min_anchor_tripod_span_mm"])
    ):
        reasons.append("ANCHOR_TRIPOD_SPAN_INSUFFICIENT")

    if tripod_area is not None and (
        tripod_area < th["min_anchor_tripod_area_mm2"] - _boundary_tol(th["min_anchor_tripod_area_mm2"])
    ):
        reasons.append("ANCHOR_TRIPOD_AREA_INSUFFICIENT")

    if min_clr < th["min_reduction_plane_clearance_mm"] - _boundary_tol(th["min_reduction_plane_clearance_mm"]):
        reasons.append("BONE_REDUCTION_CLEARANCE_VIOLATION")

    if total_stack_height_mm > th["max_total_stack_height_mm"] + _boundary_tol(th["max_total_stack_height_mm"]):
        reasons.append("STACK_HEIGHT_EXCEEDED")

    if inter_tier_seating_gap_mm > th["max_seating_gap_mm"] + _boundary_tol(th["max_seating_gap_mm"]):
        reasons.append("INTER_TIER_SEATING_GAP_EXCEEDED")

    if improper_reflection:
        reasons.append("IMPROPER_REFLECTION_DETECTED")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "n_anchors": n_anchors,
        "n_implant_platforms": n_platforms,
        "shared_insertion_axis_lps": shared_axis,
        "per_anchor_position_mismatch_mm": tuple(mismatches),
        "max_anchor_position_mismatch_mm": max_mismatch,
        "kabsch_rms_mm": kabsch_rms,
        "improper_reflection_detected": improper_reflection,
        "max_anchor_axis_divergence_deg": max_axis_div,
        "anchor_tripod_span_mm": tripod_span,
        "anchor_tripod_area_mm2": tripod_area,
        "per_platform_reduction_clearance_mm": tuple(plat_clearances),
        "min_reduction_plane_clearance_mm": min_clr,
        "min_prosthetic_conversion_space_mm": min_conv_space,
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "platform_rim_clearance_checked": platform_axes is not None,
    }


def _materialize_bounded_sequence(
    seq: object,
    *,
    max_len: int,
    allow_empty: bool,
    label: str,
) -> List[object]:
    stype = type(seq)
    if stype is UserList:
        try:
            raw_dict = object.__getattribute__(seq, "__dict__")
        except AttributeError:
            raise StackableGuideError(f"{label}: INVALID_SEQUENCE_CONTAINER") from None
        if type(raw_dict) is not dict:
            raise StackableGuideError(f"{label}: INVALID_SEQUENCE_CONTAINER")
        dict_keys = list(raw_dict.keys())
        if len(dict_keys) != 1 or type(dict_keys[0]) is not str or dict_keys[0] != "data":
            raise StackableGuideError(f"{label}: INVALID_SEQUENCE_CONTAINER")
        backing = raw_dict["data"]
        if type(backing) is not list:
            raise StackableGuideError(f"{label}: INVALID_SEQUENCE_CONTAINER")
        n_items = list.__len__(backing)
        if n_items < 0 or (not allow_empty and n_items == 0) or n_items > max_len:
            raise StackableGuideError(
                f"{label}: EXCEEDS_MAX_COUNT" if allow_empty else f"{label}: EMPTY_OR_EXCEEDS_MAX"
            )
        return list(backing)

    if stype not in (list, tuple, deque):
        raise StackableGuideError(f"{label}: INVALID_SEQUENCE_CONTAINER")
    n_items = len(seq)  # type: ignore[arg-type]
    if type(n_items) is not int or n_items < 0 or (not allow_empty and n_items == 0) or n_items > max_len:
        raise StackableGuideError(
            f"{label}: EXCEEDS_MAX_COUNT" if allow_empty else f"{label}: EMPTY_OR_EXCEEDS_MAX"
        )
    items = list(seq)  # type: ignore[call-overload]
    if len(items) != n_items or (not allow_empty and len(items) == 0) or len(items) > max_len:
        raise StackableGuideError(
            f"{label}: EXCEEDS_MAX_COUNT" if allow_empty else f"{label}: EMPTY_OR_EXCEEDS_MAX"
        )
    return items


def _coerce_anchors_sequence(anchors: object) -> Tuple[IndexingAnchorSpec, ...]:
    items = _materialize_bounded_sequence(
        anchors,
        max_len=_MAX_ANCHORS,
        allow_empty=True,
        label="anchors",
    )
    validated: List[IndexingAnchorSpec] = []
    seen_canonical: Set[str] = set()
    for item in items:
        ad = _validate_anchor_spec_raw(item)
        ckey = _canonical_id_key(ad["anchor_id"])  # type: ignore[arg-type]
        if ckey in seen_canonical:
            raise StackableGuideError("anchors: DUPLICATE_ANCHOR_ID")
        seen_canonical.add(ckey)
        validated.append(item)  # type: ignore[arg-type]
    return tuple(validated)


def _coerce_platforms_sequence(platforms: object) -> Tuple[Tuple[float, float, float], ...]:
    ptype = type(platforms)
    out: List[Tuple[float, float, float]] = []
    if ptype in (list, tuple, deque, UserList):
        items = _materialize_bounded_sequence(
            platforms,
            max_len=_MAX_IMPLANT_PLATFORMS,
            allow_empty=False,
            label="implant_platforms_lps",
        )
        for idx, pt in enumerate(items):
            out.append(_coerce_vec3(pt, f"implant_platforms_lps[{idx}]"))
        return tuple(out)
    if ptype is np.ndarray:
        arr = platforms
        if (
            arr.ndim != 2  # type: ignore[union-attr]
            or arr.shape[1] != 3  # type: ignore[union-attr]
            or arr.shape[0] == 0  # type: ignore[union-attr]
            or arr.shape[0] > _MAX_IMPLANT_PLATFORMS  # type: ignore[union-attr]
            or arr.dtype == np.bool_  # type: ignore[union-attr]
        ):
            raise StackableGuideError("implant_platforms_lps: INVALID_ARRAY_SHAPE_OR_DTYPE")
        for idx in range(arr.shape[0]):  # type: ignore[union-attr]
            out.append(_coerce_vec3(arr[idx], f"implant_platforms_lps[{idx}]"))  # type: ignore[index]
        return tuple(out)
    raise StackableGuideError("implant_platforms_lps: INVALID_SEQUENCE_CONTAINER")


def _coerce_platform_axes_sequence(axes: object) -> Optional[Tuple[Tuple[float, float, float], ...]]:
    if axes is None:
        return None
    out: List[Tuple[float, float, float]] = []
    if type(axes) is np.ndarray:
        arr = axes
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] > _MAX_IMPLANT_PLATFORMS or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise StackableGuideError("implant_platform_axes_lps: INVALID_ARRAY_SHAPE_OR_DTYPE")
        for idx in range(arr.shape[0]):  # type: ignore[union-attr]
            out.append(_coerce_vec3(arr[idx], f"implant_platform_axes_lps[{idx}]"))  # type: ignore[index]
        return tuple(out)
    items = _materialize_bounded_sequence(
        axes, max_len=_MAX_IMPLANT_PLATFORMS, allow_empty=True, label="implant_platform_axes_lps"
    )
    for idx, ax in enumerate(items):
        out.append(_coerce_vec3(ax, f"implant_platform_axes_lps[{idx}]"))
    return tuple(out)


def _coerce_platform_radii_sequence(radii: object) -> Optional[Tuple[float, ...]]:
    if radii is None:
        return None
    if type(radii) is np.ndarray:
        arr = radii
        if arr.ndim != 1 or arr.shape[0] > _MAX_IMPLANT_PLATFORMS or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise StackableGuideError("implant_platform_radii_mm: INVALID_ARRAY_SHAPE_OR_DTYPE")
        items: List[object] = [arr[idx] for idx in range(arr.shape[0])]  # type: ignore[index,union-attr]
    else:
        items = _materialize_bounded_sequence(
            radii, max_len=_MAX_IMPLANT_PLATFORMS, allow_empty=True, label="implant_platform_radii_mm"
        )
    return tuple(_coerce_finite_float(rv, f"implant_platform_radii_mm[{idx}]") for idx, rv in enumerate(items))


def evaluate_stackable_guide_assembly_qc(
    anchors: Sequence[IndexingAnchorSpec],
    *,
    reduction_plane: BoneReductionPlaneSpec,
    implant_platforms_lps: Sequence[Tuple[float, float, float]],
    total_stack_height_mm: float,
    inter_tier_seating_gap_mm: float,
    thresholds: StackableGuideThresholds,
    assembly_id: str = "STK-46",
    implant_platform_axes_lps: Optional[Sequence[Tuple[float, float, float]]] = None,
    implant_platform_radii_mm: Optional[Sequence[float]] = None,
) -> StackableGuideAssemblyQC:
    """Evaluate SE(3)-invariant multi-piece stackable surgical guide alignment, bone-reduction
    plane clearance, tripod seating geometry, and stack-height QC in ``CBCT_LPS`` (mm).

    Wave20 SG-1: pass BOTH ``implant_platform_axes_lps`` (one implant axis per platform, any
    non-zero length/sign) and ``implant_platform_radii_mm`` (platform radius, >= 0) to gate the
    exact tilted-platform highest-rim clearance; the result then carries
    ``platform_rim_clearance_checked=True``. Omitting both keeps the legacy centre-point model
    (``platform_rim_clearance_checked=False``); supplying only one fails closed.
    """
    clean_assembly_id = _guard_identifier(assembly_id, "assembly_id")
    _validate_reduction_plane_raw(reduction_plane)
    _validate_thresholds_raw(thresholds)

    anchors_tuple = _coerce_anchors_sequence(anchors)
    platforms_tuple = _coerce_platforms_sequence(implant_platforms_lps)
    axes_tuple = _coerce_platform_axes_sequence(implant_platform_axes_lps)
    radii_tuple = _coerce_platform_radii_sequence(implant_platform_radii_mm)
    _check_platform_rim_inputs(axes_tuple, radii_tuple, len(platforms_tuple))

    stack_h = _coerce_finite_float(total_stack_height_mm, "total_stack_height_mm")
    if stack_h <= 0.0:
        raise StackableGuideError("total_stack_height_mm: MUST_BE_POSITIVE")

    seating_gap = _coerce_finite_float(inter_tier_seating_gap_mm, "inter_tier_seating_gap_mm")
    if seating_gap < 0.0:
        raise StackableGuideError("inter_tier_seating_gap_mm: MUST_BE_NON_NEGATIVE")

    core = _compute_stackable_qc_core(
        anchors_tuple,
        reduction_plane,
        platforms_tuple,
        stack_h,
        seating_gap,
        thresholds,
        platform_axes=axes_tuple,
        platform_radii=radii_tuple,
    )
    return StackableGuideAssemblyQC(
        assembly_id=clean_assembly_id,
        anchors=anchors_tuple,
        reduction_plane=reduction_plane,
        implant_platforms_lps=platforms_tuple,
        total_stack_height_mm=stack_h,
        inter_tier_seating_gap_mm=seating_gap,
        thresholds=thresholds,
        n_anchors=core["n_anchors"],  # type: ignore[arg-type]
        n_implant_platforms=core["n_implant_platforms"],  # type: ignore[arg-type]
        shared_insertion_axis_lps=core["shared_insertion_axis_lps"],  # type: ignore[arg-type]
        per_anchor_position_mismatch_mm=core["per_anchor_position_mismatch_mm"],  # type: ignore[arg-type]
        max_anchor_position_mismatch_mm=core["max_anchor_position_mismatch_mm"],  # type: ignore[arg-type]
        kabsch_rms_mm=core["kabsch_rms_mm"],  # type: ignore[arg-type]
        improper_reflection_detected=core["improper_reflection_detected"],  # type: ignore[arg-type]
        max_anchor_axis_divergence_deg=core["max_anchor_axis_divergence_deg"],  # type: ignore[arg-type]
        anchor_tripod_span_mm=core["anchor_tripod_span_mm"],  # type: ignore[arg-type]
        anchor_tripod_area_mm2=core["anchor_tripod_area_mm2"],  # type: ignore[arg-type]
        per_platform_reduction_clearance_mm=core["per_platform_reduction_clearance_mm"],  # type: ignore[arg-type]
        min_reduction_plane_clearance_mm=core["min_reduction_plane_clearance_mm"],  # type: ignore[arg-type]
        min_prosthetic_conversion_space_mm=core["min_prosthetic_conversion_space_mm"],  # type: ignore[arg-type]
        status=core["status"],  # type: ignore[arg-type]
        passed=core["passed"],  # type: ignore[arg-type]
        failure_reasons=core["failure_reasons"],  # type: ignore[arg-type]
        implant_platform_axes_lps=axes_tuple,
        implant_platform_radii_mm=radii_tuple,
        platform_rim_clearance_checked=core["platform_rim_clearance_checked"],  # type: ignore[arg-type]
    )
