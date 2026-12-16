"""V2-146 (BSP-M2-06): CBCT Metal-Artifact / Beam-Hardening Scatter-Corridor &
Radiographic-Stent Fiducial Interference QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Purely geometric & strictly ``F06``-compliant: ZERO calibrated HU / gray-value
  density claims and ZERO hardcoded clinical or vendor tolerance defaults. Every
  acceptance threshold MUST be supplied explicitly by the caller.
- Always marks results as ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``.
- Exact continuous 3D geometry with zero sampling blind spots:
  * Cone-beam axial scatter flare zone around each metal source ``M_i``:
    ``H_i(rho) = h_i + tan(cone_beam_half_angle_deg) * max(0, rho - r_i)`` with
    exact piecewise linear/concave closed-form signed clearance and exact interval-union
    overlap fraction along every target corridor ``s in [0, 1]``.
  * Inter-metal photon-starvation streak-bridge corridors for every pair ``(M_i, M_j)``
    within ``max_inter_metal_bridge_span_mm`` whose cone-beam axial scatter slabs overlap
    along the inter-metal span, modeled as exact 3D capsules of radius ``min(r_i, r_j)``
    with exact continuous segment-to-segment capsule clearance.
- 100% ``SE(3) 1000 mm`` invariant (< 1e-11), permutation-invariant, scale-safe
  against ``1e200`` / ``1e-300`` direction vectors, and scale-aware ULP boundary
  consistent (``1e-9 * max(1.0, abs(thr))``).
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (zero duplicated regexes; bound at module load).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence as AbcSequence
from dataclasses import dataclass, fields as _dc_fields
import math
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "MetalArtifactError",
    "VALID_MATERIAL_KINDS",
    "VALID_TARGET_KINDS",
    "METAL_ARTIFACT_FAILURE_REASONS",
    "METAL_ARTIFACT_FAILURE_REASON_SET",
    "MetalSourceSpec",
    "CbctScanAxisSpec",
    "ArtifactTargetCorridorSpec",
    "MetalArtifactThresholds",
    "StreakBridgeCorridor",
    "TargetArtifactMeasurement",
    "MetalArtifactQC",
    "evaluate_metal_artifact_qc",
]

# Module-load guard bindings so post-import monkeypatching on ivn.phi_f06_guard
# cannot weaken identifier, dataclass, payload, or closed-enum validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict

VALID_MATERIAL_KINDS: FrozenSet[str] = frozenset(
    {
        "metal_restoration",
        "titanium_implant",
        "zirconia_crown",
        "amalgam_filling",
        "orthodontic_bracket",
    }
)

VALID_TARGET_KINDS: FrozenSet[str] = frozenset(
    {
        "planned_implant",
        "fiducial_marker",
        "vital_structure",
        "guide_seating_zone",
    }
)

_CORRIDOR_TARGET_KINDS: FrozenSet[str] = frozenset(
    {
        "planned_implant",
        "vital_structure",
        "guide_seating_zone",
    }
)

METAL_ARTIFACT_FAILURE_REASONS: Tuple[str, ...] = (
    "PLANNED_IMPLANT_IN_SCATTER_SLAB",
    "PLANNED_IMPLANT_IN_STREAK_BRIDGE",
    "FIDUCIAL_CONTAMINATED_BY_ARTIFACT",
    "VITAL_STRUCTURE_IN_SCATTER_ZONE",
    "CORRIDOR_SCATTER_OVERLAP_EXCEEDED",
)
METAL_ARTIFACT_FAILURE_REASON_SET: FrozenSet[str] = frozenset(METAL_ARTIFACT_FAILURE_REASONS)

_MAX_METAL_SOURCES = 256
_MAX_TARGETS = 256
_MAX_CONE_HALF_ANGLE_DEG_EXCL = 45.0
_MAX_COORD_MM = 1.0e60

# Scale-aware ULP boundary consistency tolerance (absorbs ~1e-13 SE(3) 1000 mm roundoff
# while failing closed on any genuine violation >= 1e-6).
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-12
_OVERLAP_PENETRATION_EPS = 1e-10
_NEAREST_TIE_REL_TOL = 1e-11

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


class MetalArtifactError(ValueError):
    """Fail-closed zero-echo domain error for CBCT metal-artifact interference QC."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _canon_id_key(value: str) -> str:
    """Canonical NFKC key unifying exact, NFC, NFD, and NFKC compatibility duplicates."""
    return unicodedata.normalize("NFKC", value)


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
        raise MetalArtifactError(str(exc)) from None


def _coerce_finite_float(value: object, label: str, *, max_abs: Optional[float] = None) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise MetalArtifactError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_SCALAR_TYPES:
        raise MetalArtifactError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise MetalArtifactError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out):
        raise MetalArtifactError(f"{label}: NON_FINITE_NUMBER")
    if max_abs is not None and abs(out) > max_abs:
        raise MetalArtifactError(f"{label}: NUMERIC_OUT_OF_RANGE")
    return _clean_zero(out)


def _coerce_nonneg_int(value: object, label: str) -> int:
    """Accept exact Python int or concrete NumPy integer scalar >= 0 (reject bool/float/subclasses)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise MetalArtifactError(f"{label}: INVALID_INT_TYPE")
    if vtype is not int and vtype not in _ALLOWED_NUMPY_INT_TYPES:
        raise MetalArtifactError(f"{label}: INVALID_INT_TYPE")
    out = int(value)  # type: ignore[arg-type]
    if out < 0 or out > 10**9:
        raise MetalArtifactError(f"{label}: INT_OUT_OF_RANGE")
    return out


def _require_exact_float(value: object, label: str, *, max_abs: Optional[float] = None) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise MetalArtifactError(f"{label}: INVALID_FLOAT_FIELD")
    if max_abs is not None and abs(value) > max_abs:
        raise MetalArtifactError(f"{label}: FLOAT_OUT_OF_RANGE")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise MetalArtifactError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise MetalArtifactError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool ndarray of length 3 and return plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise MetalArtifactError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise MetalArtifactError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    raise MetalArtifactError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = None,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise MetalArtifactError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]", max_abs=max_abs),
        _require_exact_float(value[1], f"{label}[1]", max_abs=max_abs),
        _require_exact_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-300/1e-320 subnormal underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise MetalArtifactError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise MetalArtifactError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise MetalArtifactError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise MetalArtifactError("geometry: VECTOR_SUBTRACTION_OVERFLOW")
    return (dx, dy, dz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not math.isfinite(val):
        raise MetalArtifactError("geometry: DOT_PRODUCT_OVERFLOW")
    return val


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz)):
        raise MetalArtifactError("geometry: CROSS_PRODUCT_OVERFLOW")
    return (cx, cy, cz)


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


# =============================================================================
# Strict Raw Dataclass Validators (Zero-Echo, Subclass & Descriptor Proof)
# =============================================================================


def _validate_metal_source_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _METAL_SOURCE_FIELDS,
            label="metal_source",
            expected_type=MetalSourceSpec,
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactError(str(exc)) from None
    _guard_identifier(raw["source_id"], "source_id")
    _require_exact_vec3(raw["center_lps"], "center_lps", max_abs=_MAX_COORD_MM)
    rad = _require_exact_float(raw["radius_mm"], "radius_mm", max_abs=_MAX_COORD_MM)
    hh = _require_exact_float(raw["axial_half_height_mm"], "axial_half_height_mm", max_abs=_MAX_COORD_MM)
    mk = raw["material_kind"]
    if rad <= 0.0:
        raise MetalArtifactError("radius_mm: MUST_BE_POSITIVE")
    if hh <= 0.0:
        raise MetalArtifactError("axial_half_height_mm: MUST_BE_POSITIVE")
    if type(mk) is not str or mk not in VALID_MATERIAL_KINDS:
        raise MetalArtifactError("material_kind: INVALID_MATERIAL_KIND")
    return raw


def _validate_scan_axis_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _SCAN_AXIS_FIELDS,
            label="scan_axis",
            expected_type=CbctScanAxisSpec,
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactError(str(exc)) from None
    _require_exact_vec3(raw["scan_origin_lps"], "scan_origin_lps", max_abs=_MAX_COORD_MM)
    # Direction vector intentionally allows 1e200 and subnormal 1e-300/1e-320 via scale-safe norm.
    sup = _require_exact_vec3(raw["superior_axis_lps"], "superior_axis_lps")
    _safe_unit_vec3(sup, "superior_axis_lps")
    ang = _require_exact_float(raw["cone_beam_half_angle_deg"], "cone_beam_half_angle_deg")
    if not (0.0 <= ang < _MAX_CONE_HALF_ANGLE_DEG_EXCL):
        raise MetalArtifactError("cone_beam_half_angle_deg: OUT_OF_RANGE")
    return raw


def _validate_target_spec_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _TARGET_SPEC_FIELDS,
            label="target",
            expected_type=ArtifactTargetCorridorSpec,
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactError(str(exc)) from None
    _guard_identifier(raw["target_id"], "target_id")
    tk = raw["target_kind"]
    if type(tk) is not str or tk not in VALID_TARGET_KINDS:
        raise MetalArtifactError("target_kind: INVALID_TARGET_KIND")
    start = _require_exact_vec3(raw["start_lps"], "start_lps", max_abs=_MAX_COORD_MM)
    end = _require_exact_vec3(raw["end_lps"], "end_lps", max_abs=_MAX_COORD_MM)
    _sub3(end, start)
    rad = _require_exact_float(raw["radius_mm"], "radius_mm", max_abs=_MAX_COORD_MM)
    if rad < 0.0:
        raise MetalArtifactError("radius_mm: MUST_BE_NON_NEGATIVE")
    return raw


def _validate_thresholds_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=MetalArtifactThresholds,
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactError(str(exc)) from None
    min_slab = _require_exact_float(
        raw["min_scatter_slab_clearance_mm"], "min_scatter_slab_clearance_mm", max_abs=_MAX_COORD_MM
    )
    min_bridge = _require_exact_float(
        raw["min_streak_bridge_clearance_mm"], "min_streak_bridge_clearance_mm", max_abs=_MAX_COORD_MM
    )
    max_ov = _require_exact_float(
        raw["max_corridor_scatter_overlap_fraction"], "max_corridor_scatter_overlap_fraction"
    )
    max_fid = _require_exact_int(
        raw["max_fiducial_streak_contamination_count"], "max_fiducial_streak_contamination_count"
    )
    max_span = _require_exact_float(
        raw["max_inter_metal_bridge_span_mm"], "max_inter_metal_bridge_span_mm", max_abs=_MAX_COORD_MM
    )
    if min_slab < 0.0:
        raise MetalArtifactError("min_scatter_slab_clearance_mm: MUST_BE_NON_NEGATIVE")
    if min_bridge < 0.0:
        raise MetalArtifactError("min_streak_bridge_clearance_mm: MUST_BE_NON_NEGATIVE")
    if not (0.0 <= max_ov <= 1.0):
        raise MetalArtifactError("max_corridor_scatter_overlap_fraction: OUT_OF_RANGE")
    if max_fid < 0 or max_fid > 10**9:
        raise MetalArtifactError("max_fiducial_streak_contamination_count: OUT_OF_RANGE")
    if max_span < 0.0:
        raise MetalArtifactError("max_inter_metal_bridge_span_mm: MUST_BE_NON_NEGATIVE")
    return raw


def _validate_bridge_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _BRIDGE_FIELDS,
            label="active_bridge",
            expected_type=StreakBridgeCorridor,
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactError(str(exc)) from None
    _guard_identifier(raw["source_a_id"], "source_a_id")
    _guard_identifier(raw["source_b_id"], "source_b_id")
    span = _require_exact_float(raw["span_mm"], "span_mm", max_abs=_MAX_COORD_MM)
    ax_d = _require_exact_float(raw["axial_delta_mm"], "axial_delta_mm", max_abs=_MAX_COORD_MM)
    rad = _require_exact_float(raw["radius_mm"], "radius_mm", max_abs=_MAX_COORD_MM)
    if span < 0.0 or ax_d < 0.0 or rad <= 0.0:
        raise MetalArtifactError("active_bridge: INVALID_GEOMETRY")
    return raw


def _validate_measurement_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _MEASUREMENT_FIELDS,
            label="per_target",
            expected_type=TargetArtifactMeasurement,
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactError(str(exc)) from None
    _guard_identifier(raw["target_id"], "target_id")
    tk = raw["target_kind"]
    if type(tk) is not str or tk not in VALID_TARGET_KINDS:
        raise MetalArtifactError("target_kind: INVALID_TARGET_KIND")
    length = _require_exact_float(raw["length_mm"], "length_mm", max_abs=_MAX_COORD_MM)
    if length < 0.0:
        raise MetalArtifactError("length_mm: MUST_BE_NON_NEGATIVE")
    slab_c = raw["min_scatter_slab_clearance_mm"]
    if slab_c is not None:
        _require_exact_float(slab_c, "min_scatter_slab_clearance_mm", max_abs=_MAX_COORD_MM)
    ns_id = raw["nearest_scatter_source_id"]
    if ns_id is not None:
        _guard_identifier(ns_id, "nearest_scatter_source_id")
    br_c = raw["min_streak_bridge_clearance_mm"]
    if br_c is not None:
        _require_exact_float(br_c, "min_streak_bridge_clearance_mm", max_abs=_MAX_COORD_MM)
    nb_pair = raw["nearest_streak_bridge_pair"]
    if nb_pair is not None:
        if type(nb_pair) is not tuple or len(nb_pair) != 2:
            raise MetalArtifactError("nearest_streak_bridge_pair: INVALID_PAIR")
        _guard_identifier(nb_pair[0], "nearest_streak_bridge_pair[0]")
        _guard_identifier(nb_pair[1], "nearest_streak_bridge_pair[1]")
    ov = _require_exact_float(raw["scatter_overlap_fraction"], "scatter_overlap_fraction")
    if not (0.0 <= ov <= 1.0):
        raise MetalArtifactError("scatter_overlap_fraction: OUT_OF_RANGE")
    _require_exact_bool(raw["contaminated"], "contaminated")
    return raw


# =============================================================================
# Public Frozen Dataclasses (ZERO Hardcoded Clinical / Vendor Thresholds)
# =============================================================================


@dataclass(frozen=True)
class MetalSourceSpec:
    """High-attenuation metallic restoration / implant / bracket source in ``CBCT_LPS`` (mm)."""

    source_id: str
    center_lps: Tuple[float, float, float]
    radius_mm: float
    axial_half_height_mm: float
    material_kind: str = "metal_restoration"

    def __post_init__(self) -> None:
        if type(self) is not MetalSourceSpec:
            raise MetalArtifactError("metal_source: SUBCLASS_FORBIDDEN")
        sid = _guard_identifier(self.source_id, "source_id")
        ctr = _coerce_vec3(self.center_lps, "center_lps", max_abs=_MAX_COORD_MM)
        rad = _coerce_finite_float(self.radius_mm, "radius_mm", max_abs=_MAX_COORD_MM)
        hh = _coerce_finite_float(self.axial_half_height_mm, "axial_half_height_mm", max_abs=_MAX_COORD_MM)
        mk = self.material_kind
        if type(mk) is not str or mk not in VALID_MATERIAL_KINDS:
            raise MetalArtifactError("material_kind: INVALID_MATERIAL_KIND")
        object.__setattr__(self, "source_id", sid)
        object.__setattr__(self, "center_lps", ctr)
        object.__setattr__(self, "radius_mm", rad)
        object.__setattr__(self, "axial_half_height_mm", hh)
        object.__setattr__(self, "material_kind", mk)
        _validate_metal_source_raw(self)

    def validate(self) -> None:
        _validate_metal_source_raw(self)


@dataclass(frozen=True)
class CbctScanAxisSpec:
    """CBCT gantry axial orientation and cone-beam half-angle in ``CBCT_LPS`` (mm)."""

    scan_origin_lps: Tuple[float, float, float]
    superior_axis_lps: Tuple[float, float, float]
    cone_beam_half_angle_deg: float

    def __post_init__(self) -> None:
        if type(self) is not CbctScanAxisSpec:
            raise MetalArtifactError("scan_axis: SUBCLASS_FORBIDDEN")
        orig = _coerce_vec3(self.scan_origin_lps, "scan_origin_lps", max_abs=_MAX_COORD_MM)
        sup = _coerce_vec3(self.superior_axis_lps, "superior_axis_lps")
        ang = _coerce_finite_float(self.cone_beam_half_angle_deg, "cone_beam_half_angle_deg")
        object.__setattr__(self, "scan_origin_lps", orig)
        object.__setattr__(self, "superior_axis_lps", sup)
        object.__setattr__(self, "cone_beam_half_angle_deg", ang)
        _validate_scan_axis_raw(self)

    def validate(self) -> None:
        _validate_scan_axis_raw(self)


@dataclass(frozen=True)
class ArtifactTargetCorridorSpec:
    """3D capsule / point-sphere target corridor evaluated against CBCT metal artifacts."""

    target_id: str
    target_kind: str
    start_lps: Tuple[float, float, float]
    end_lps: Tuple[float, float, float]
    radius_mm: float

    def __post_init__(self) -> None:
        if type(self) is not ArtifactTargetCorridorSpec:
            raise MetalArtifactError("target: SUBCLASS_FORBIDDEN")
        tid = _guard_identifier(self.target_id, "target_id")
        tk = self.target_kind
        if type(tk) is not str or tk not in VALID_TARGET_KINDS:
            raise MetalArtifactError("target_kind: INVALID_TARGET_KIND")
        start = _coerce_vec3(self.start_lps, "start_lps", max_abs=_MAX_COORD_MM)
        end = _coerce_vec3(self.end_lps, "end_lps", max_abs=_MAX_COORD_MM)
        rad = _coerce_finite_float(self.radius_mm, "radius_mm", max_abs=_MAX_COORD_MM)
        object.__setattr__(self, "target_id", tid)
        object.__setattr__(self, "target_kind", tk)
        object.__setattr__(self, "start_lps", start)
        object.__setattr__(self, "end_lps", end)
        object.__setattr__(self, "radius_mm", rad)
        _validate_target_spec_raw(self)

    def validate(self) -> None:
        _validate_target_spec_raw(self)


@dataclass(frozen=True)
class MetalArtifactThresholds:
    """Explicit caller-supplied geometric acceptance thresholds (ZERO hardcoded clinical defaults)."""

    min_scatter_slab_clearance_mm: float
    min_streak_bridge_clearance_mm: float
    max_corridor_scatter_overlap_fraction: float
    max_fiducial_streak_contamination_count: int
    max_inter_metal_bridge_span_mm: float

    def __post_init__(self) -> None:
        if type(self) is not MetalArtifactThresholds:
            raise MetalArtifactError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "min_scatter_slab_clearance_mm",
            _coerce_finite_float(
                self.min_scatter_slab_clearance_mm, "min_scatter_slab_clearance_mm", max_abs=_MAX_COORD_MM
            ),
        )
        object.__setattr__(
            self,
            "min_streak_bridge_clearance_mm",
            _coerce_finite_float(
                self.min_streak_bridge_clearance_mm, "min_streak_bridge_clearance_mm", max_abs=_MAX_COORD_MM
            ),
        )
        object.__setattr__(
            self,
            "max_corridor_scatter_overlap_fraction",
            _coerce_finite_float(
                self.max_corridor_scatter_overlap_fraction, "max_corridor_scatter_overlap_fraction"
            ),
        )
        object.__setattr__(
            self,
            "max_fiducial_streak_contamination_count",
            _coerce_nonneg_int(
                self.max_fiducial_streak_contamination_count, "max_fiducial_streak_contamination_count"
            ),
        )
        object.__setattr__(
            self,
            "max_inter_metal_bridge_span_mm",
            _coerce_finite_float(
                self.max_inter_metal_bridge_span_mm, "max_inter_metal_bridge_span_mm", max_abs=_MAX_COORD_MM
            ),
        )
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class StreakBridgeCorridor:
    """Active inter-metal photon-starvation streak-bridge capsule between two metal sources."""

    source_a_id: str
    source_b_id: str
    span_mm: float
    axial_delta_mm: float
    radius_mm: float

    def __post_init__(self) -> None:
        if type(self) is not StreakBridgeCorridor:
            raise MetalArtifactError("active_bridge: SUBCLASS_FORBIDDEN")
        _validate_bridge_raw(self)

    def validate(self) -> None:
        _validate_bridge_raw(self)


@dataclass(frozen=True)
class TargetArtifactMeasurement:
    """Exact continuous scatter-slab and streak-bridge telemetry for one target corridor."""

    target_id: str
    target_kind: str
    length_mm: float
    min_scatter_slab_clearance_mm: Optional[float]
    nearest_scatter_source_id: Optional[str]
    min_streak_bridge_clearance_mm: Optional[float]
    nearest_streak_bridge_pair: Optional[Tuple[str, str]]
    scatter_overlap_fraction: float
    contaminated: bool

    def __post_init__(self) -> None:
        if type(self) is not TargetArtifactMeasurement:
            raise MetalArtifactError("per_target: SUBCLASS_FORBIDDEN")
        _validate_measurement_raw(self)

    def validate(self) -> None:
        _validate_measurement_raw(self)


@dataclass(frozen=True)
class MetalArtifactQC:
    """Self-verifying CBCT metal-artifact scatter-corridor & fiducial interference QC report."""

    case_id: str
    scan_axis: CbctScanAxisSpec
    thresholds: MetalArtifactThresholds
    metal_sources: Tuple[MetalSourceSpec, ...]
    targets: Tuple[ArtifactTargetCorridorSpec, ...]
    active_bridges: Tuple[StreakBridgeCorridor, ...]
    per_target: Tuple[TargetArtifactMeasurement, ...]
    n_metal_sources: int
    n_targets: int
    n_active_streak_bridges: int
    n_fiducial_targets: int
    contaminated_fiducial_count: int
    min_scatter_slab_clearance_mm: Optional[float]
    min_streak_bridge_clearance_mm: Optional[float]
    max_corridor_scatter_overlap_fraction: float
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
        if type(self) is not MetalArtifactQC:
            raise MetalArtifactError("metal_artifact_qc: SUBCLASS_FORBIDDEN")
        MetalArtifactQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _validate_strict_dataclass_dict(
                self,
                _QC_FIELDS,
                label="metal_artifact_qc",
                expected_type=MetalArtifactQC,
            )
        except PhiF06GuardError as exc:
            raise MetalArtifactError(str(exc)) from None

        _guard_identifier(raw["case_id"], "case_id")

        scan_axis = raw["scan_axis"]
        _validate_scan_axis_raw(scan_axis)

        thresholds = raw["thresholds"]
        _validate_thresholds_raw(thresholds)

        raw_sources = raw["metal_sources"]
        if type(raw_sources) is not tuple or len(raw_sources) > _MAX_METAL_SOURCES:
            raise MetalArtifactError("metal_sources: INVALID_TUPLE_OR_EXCEEDS_MAX")
        seen_src_keys: set[str] = set()
        src_keys: List[Tuple[str, str]] = []
        for src in raw_sources:
            sd = _validate_metal_source_raw(src)
            sid = sd["source_id"]
            assert type(sid) is str
            ckey = _canon_id_key(sid)
            if ckey in seen_src_keys:
                raise MetalArtifactError("metal_sources: DUPLICATE_SOURCE_ID")
            seen_src_keys.add(ckey)
            src_keys.append((ckey, sid))
        if src_keys != sorted(src_keys):
            raise MetalArtifactError("metal_sources: NOT_CANONICALLY_SORTED")

        raw_targets = raw["targets"]
        if type(raw_targets) is not tuple or len(raw_targets) == 0 or len(raw_targets) > _MAX_TARGETS:
            raise MetalArtifactError("targets: INVALID_TUPLE_OR_COUNT")
        seen_tgt_keys: set[str] = set()
        tgt_keys: List[Tuple[str, str]] = []
        for tgt in raw_targets:
            td = _validate_target_spec_raw(tgt)
            tid = td["target_id"]
            assert type(tid) is str
            ckey = _canon_id_key(tid)
            if ckey in seen_tgt_keys:
                raise MetalArtifactError("targets: DUPLICATE_TARGET_ID")
            seen_tgt_keys.add(ckey)
            tgt_keys.append((ckey, tid))
        if tgt_keys != sorted(tgt_keys):
            raise MetalArtifactError("targets: NOT_CANONICALLY_SORTED")

        raw_bridges = raw["active_bridges"]
        if type(raw_bridges) is not tuple:
            raise MetalArtifactError("active_bridges: INVALID_TUPLE")
        for br in raw_bridges:
            _validate_bridge_raw(br)

        raw_per = raw["per_target"]
        if type(raw_per) is not tuple or len(raw_per) != len(raw_targets):
            raise MetalArtifactError("per_target: LENGTH_MISMATCH")
        for pm in raw_per:
            _validate_measurement_raw(pm)

        n_sources = _require_exact_int(raw["n_metal_sources"], "n_metal_sources")
        n_targets = _require_exact_int(raw["n_targets"], "n_targets")
        n_bridges = _require_exact_int(raw["n_active_streak_bridges"], "n_active_streak_bridges")
        n_fids = _require_exact_int(raw["n_fiducial_targets"], "n_fiducial_targets")
        contam_fids = _require_exact_int(raw["contaminated_fiducial_count"], "contaminated_fiducial_count")

        try:
            reasons = _validate_closed_failure_reasons(
                raw["failure_reasons"],
                METAL_ARTIFACT_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise MetalArtifactError(str(exc)) from None

        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise MetalArtifactError("status: INVALID_STATUS")
        passed = _require_exact_bool(raw["passed"], "passed")

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise MetalArtifactError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise MetalArtifactError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise MetalArtifactError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise MetalArtifactError("review_mode: MUST_BE_DRAFT_AI")
        if raw["requires_doctor_confirmation"] is not True:
            raise MetalArtifactError("requires_doctor_confirmation: MUST_BE_TRUE")
        if raw["phi_free"] is not True:
            raise MetalArtifactError("phi_free: MUST_BE_TRUE")

        # Independent full analytical recomputation from persisted canonical specs defeats
        # forged PASS, dataclasses.replace, nudged clearances/overlaps, or dropped bridges.
        exp = _compute_metal_artifact_core(raw_sources, scan_axis, raw_targets, thresholds)

        if (
            n_sources != exp["n_metal_sources"]
            or n_targets != exp["n_targets"]
            or n_bridges != exp["n_active_streak_bridges"]
            or n_fids != exp["n_fiducial_targets"]
            or contam_fids != exp["contaminated_fiducial_count"]
        ):
            raise MetalArtifactError("counts: MISMATCH_RECOMPUTED")

        exp_bridges = exp["active_bridges"]
        assert type(exp_bridges) is tuple
        if len(raw_bridges) != len(exp_bridges):
            raise MetalArtifactError("active_bridges: COUNT_MISMATCH")
        for idx, (ab, eb) in enumerate(zip(raw_bridges, exp_bridges)):
            ad = object.__getattribute__(ab, "__dict__")
            ed = object.__getattribute__(eb, "__dict__")
            if ad["source_a_id"] != ed["source_a_id"] or ad["source_b_id"] != ed["source_b_id"]:
                raise MetalArtifactError(f"active_bridges[{idx}]: PAIR_MISMATCH")
            for fkey in ("span_mm", "axial_delta_mm", "radius_mm"):
                if not _float_matches(ad[fkey], ed[fkey]):
                    raise MetalArtifactError(f"active_bridges[{idx}].{fkey}: MISMATCH_RECOMPUTED")

        for opt_key in ("min_scatter_slab_clearance_mm", "min_streak_bridge_clearance_mm"):
            av = raw[opt_key]
            ev = exp[opt_key]
            if ev is None:
                if av is not None:
                    raise MetalArtifactError(f"{opt_key}: MUST_BE_NONE")
            else:
                af = _require_exact_float(av, opt_key)
                if not _float_matches(af, ev):  # type: ignore[arg-type]
                    raise MetalArtifactError(f"{opt_key}: MISMATCH_RECOMPUTED")

        max_ov_actual = _require_exact_float(
            raw["max_corridor_scatter_overlap_fraction"], "max_corridor_scatter_overlap_fraction"
        )
        if not _float_matches(max_ov_actual, exp["max_corridor_scatter_overlap_fraction"]):  # type: ignore[arg-type]
            raise MetalArtifactError("max_corridor_scatter_overlap_fraction: MISMATCH_RECOMPUTED")

        exp_per = exp["per_target"]
        assert type(exp_per) is tuple
        for idx, (am_obj, em_obj) in enumerate(zip(raw_per, exp_per)):
            am = object.__getattribute__(am_obj, "__dict__")
            em = object.__getattribute__(em_obj, "__dict__")
            if (
                am["target_id"] != em["target_id"]
                or am["target_kind"] != em["target_kind"]
                or am["nearest_scatter_source_id"] != em["nearest_scatter_source_id"]
                or am["nearest_streak_bridge_pair"] != em["nearest_streak_bridge_pair"]
                or am["contaminated"] is not em["contaminated"]
            ):
                raise MetalArtifactError(f"per_target[{idx}]: MISMATCH_RECOMPUTED")
            for fkey in ("length_mm", "scatter_overlap_fraction"):
                if not _float_matches(am[fkey], em[fkey]):
                    raise MetalArtifactError(f"per_target[{idx}].{fkey}: MISMATCH_RECOMPUTED")
            for opt_fkey in ("min_scatter_slab_clearance_mm", "min_streak_bridge_clearance_mm"):
                av = am[opt_fkey]
                ev = em[opt_fkey]
                if ev is None:
                    if av is not None:
                        raise MetalArtifactError(f"per_target[{idx}].{opt_fkey}: MUST_BE_NONE")
                else:
                    if av is None or not _float_matches(av, ev):
                        raise MetalArtifactError(f"per_target[{idx}].{opt_fkey}: MISMATCH_RECOMPUTED")

        if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
            raise MetalArtifactError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")


_METAL_SOURCE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MetalSourceSpec))
_SCAN_AXIS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CbctScanAxisSpec))
_TARGET_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ArtifactTargetCorridorSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MetalArtifactThresholds))
_BRIDGE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(StreakBridgeCorridor))
_MEASUREMENT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(TargetArtifactMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MetalArtifactQC))


# =============================================================================
# Exact Continuous 3D Cone-Beam Scatter Slab & Streak-Bridge Geometry Engine
# =============================================================================


def _dedup_sorted_floats(values: List[float], tol: float = 1e-14) -> List[float]:
    if not values:
        return []
    ordered = sorted(values)
    out = [ordered[0]]
    for v in ordered[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return out


def _bisect_root(eval_fn, lo: float, hi: float, g_lo: float) -> float:
    """Guaranteed 60-step monotone bisection fallback on a sign-changing bracket."""
    a, b = lo, hi
    fa = g_lo
    for _ in range(60):
        mid = 0.5 * (a + b)
        fm = eval_fn(mid)
        if fm == 0.0 or (b - a) <= 1e-15:
            return mid
        if (fa < 0.0 and fm < 0.0) or (fa > 0.0 and fm > 0.0):
            a, fa = mid, fm
        else:
            b = mid
    return 0.5 * (a + b)


_GOLDEN_R = 0.5 * (math.sqrt(5.0) - 1.0)


def _concave_peak(eval_fn, lo: float, hi: float, g_lo: float, g_hi: float, seeds: List[float]) -> Tuple[float, float]:
    """Exact maximum of a concave function on [lo, hi] (analytic seeds + golden section, best-tracked).

    Golden-section search on a concave function converges to its unique maximiser without any
    discriminant or single-point test; tracking the best evaluation keeps the result monotone even
    on float64 noise plateaus near tangency, so the peak value is never under-estimated by more
    than evaluation rounding.
    """
    best_s, best_g = (lo, g_lo) if g_lo >= g_hi else (hi, g_hi)
    for sd in seeds:
        if math.isfinite(sd) and lo < sd < hi:
            gs = eval_fn(sd)
            if gs > best_g:
                best_s, best_g = sd, gs
    a, b = lo, hi
    c = b - _GOLDEN_R * (b - a)
    d = a + _GOLDEN_R * (b - a)
    fc = eval_fn(c)
    fd = eval_fn(d)
    for _ in range(90):
        if fc > best_g:
            best_s, best_g = c, fc
        if fd > best_g:
            best_s, best_g = d, fd
        if b - a <= 1e-16:
            break
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN_R * (b - a)
            fc = eval_fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN_R * (b - a)
            fd = eval_fn(d)
    return best_s, best_g


def _target_scatter_slab_analysis(
    start: Tuple[float, float, float],
    end: Tuple[float, float, float],
    target_radius: float,
    src_center: Tuple[float, float, float],
    src_radius: float,
    src_half_height: float,
    u_hat: Tuple[float, float, float],
    slope_k: float,
) -> Tuple[float, List[Tuple[float, float]]]:
    """Exact closed-form minimum signed scatter-slab clearance and overlap sub-intervals on [0, 1].

    For ``x(s) = start + s * (end - start)`` (``s in [0, 1]``):
      ``zeta(s) = (x(s) - src_center) . u_hat``
      ``rho(s)  = ||(x(s) - src_center) - zeta(s) * u_hat||``
      ``g(s)    = |zeta(s)| - (src_half_height + slope_k * max(0, rho(s) - src_radius)) - target_radius``

    Splitting ``[0, 1]`` at the exact roots of ``zeta(s) = 0`` and ``rho(s) = src_radius`` makes
    ``g(s)`` either affine (``rho <= src_radius``) or smooth concave (``rho >= src_radius``) on every
    sub-interval, so the global minimum occurs strictly at breakpoints and the overlap set
    ``{s in [0, 1] : g(s) < 0}`` is solved in closed form with zero sampling blind spots.
    """
    w0 = _sub3(start, src_center)
    v = _sub3(end, start)

    z0 = _dot3(w0, u_hat)
    dz = _dot3(v, u_hat)

    p0 = (w0[0] - z0 * u_hat[0], w0[1] - z0 * u_hat[1], w0[2] - z0 * u_hat[2])
    vp = (v[0] - dz * u_hat[0], v[1] - dz * u_hat[1], v[2] - dz * u_hat[2])

    a_coef = _dot3(vp, vp)
    b_coef = _dot3(p0, vp)
    c_coef = _dot3(p0, p0)
    cross_pv = _cross3(p0, vp)
    d_perp_sq = _dot3(cross_pv, cross_pv)

    def eval_g(s: float) -> float:
        zs = z0 + s * dz
        px = p0[0] + s * vp[0]
        py = p0[1] + s * vp[1]
        pz = p0[2] + s * vp[2]
        rho = math.hypot(px, py, pz)
        flare = slope_k * max(0.0, rho - src_radius) if slope_k > 0.0 else 0.0
        val = abs(zs) - src_half_height - flare - target_radius
        if not math.isfinite(val):
            raise MetalArtifactError("scatter_clearance: NON_FINITE_VALUE")
        return val

    seg_len = math.hypot(v[0], v[1], v[2])
    if seg_len == 0.0:
        g0 = eval_g(0.0)
        intervals = [(0.0, 1.0)] if g0 < -_OVERLAP_PENETRATION_EPS else []
        return _clean_zero(g0), intervals

    # 1. Exact non-smoothness breakpoints in (0, 1): zeta(s) = 0 and rho(s) = src_radius.
    bps: List[float] = [0.0, 1.0]
    if dz != 0.0:
        s_zero = -z0 / dz
        if 0.0 < s_zero < 1.0:
            bps.append(s_zero)

    if slope_k > 0.0 and a_coef > 0.0:
        disc_r = a_coef * (src_radius * src_radius) - d_perp_sq
        if disc_r >= 0.0:
            q_r = math.sqrt(max(0.0, disc_r))
            c_shift = c_coef - src_radius * src_radius
            u_r = -(b_coef + math.copysign(q_r, b_coef))
            if u_r != 0.0:
                r_roots = (u_r / a_coef, c_shift / u_r)
            else:
                r_roots = (0.0,)
            for rt in r_roots:
                if math.isfinite(rt) and 0.0 < rt < 1.0:
                    bps.append(rt)

    bps = _dedup_sorted_floats(bps, tol=1e-14)
    bps[0] = 0.0
    bps[-1] = 1.0

    # Global minimum over [0, 1] is guaranteed to occur at a breakpoint by piecewise concavity.
    bp_vals = [eval_g(bp) for bp in bps]
    min_clearance = min(bp_vals)

    # 2. Exact closed-form overlap sub-intervals on each smooth piece [t0, t1].
    intervals: List[Tuple[float, float]] = []
    h_tot = src_half_height + target_radius

    for idx in range(len(bps) - 1):
        t0 = bps[idx]
        t1 = bps[idx + 1]
        if t1 - t0 <= 1e-15:
            continue
        g0 = bp_vals[idx]
        g1 = bp_vals[idx + 1]

        # By concavity on [t0, t1], if both endpoints are >= -eps then g(s) >= -eps everywhere.
        if min(g0, g1) >= -_OVERLAP_PENETRATION_EPS:
            continue

        t_mid = 0.5 * (t0 + t1)
        z_mid = z0 + t_mid * dz
        sigma = 1.0 if z_mid >= 0.0 else -1.0
        alpha = sigma * dz
        beta = sigma * z0

        rho_mid = math.hypot(
            p0[0] + t_mid * vp[0],
            p0[1] + t_mid * vp[1],
            p0[2] + t_mid * vp[2],
        )

        # Case A: linear region (zero cone angle or inside core cylinder rho <= src_radius).
        if slope_k == 0.0 or rho_mid <= src_radius:
            delta = beta - h_tot
            if g0 <= 0.0 and g1 <= 0.0:
                intervals.append((t0, t1))
            else:
                # Opposite signs -> alpha != 0 and unique linear root inside (t0, t1).
                sr = -delta / alpha if alpha != 0.0 else t_mid
                sr = min(t1, max(t0, sr))
                if g0 < g1:
                    if sr > t0:
                        intervals.append((t0, sr))
                else:
                    if t1 > sr:
                        intervals.append((sr, t1))
            continue

        # Case B: exterior flare concave region g(s) = M(s) - k * rho(s), M(s) = alpha*s + gamma.
        gamma = beta - h_tot + slope_k * src_radius
        k2 = slope_k * slope_k
        c2 = alpha * alpha - k2 * a_coef
        c1 = alpha * gamma - k2 * b_coef
        c0 = gamma * gamma - k2 * c_coef

        # Cancellation-free discriminant: k^2 * (||gamma*vp - alpha*p0||^2 - k^2 * ||p0 x vp||^2).
        gv_x = gamma * vp[0] - alpha * p0[0]
        gv_y = gamma * vp[1] - alpha * p0[1]
        gv_z = gamma * vp[2] - alpha * p0[2]
        gv_sq = gv_x * gv_x + gv_y * gv_y + gv_z * gv_z
        disc4 = k2 * (gv_sq - k2 * d_perp_sq)
        scale_q = max(abs(c2), abs(c1), abs(c0))
        # Tangency-aware tolerance: disc4 is a difference of k^2*gv_sq and k^4*d_perp_sq, so its
        # rounding floor scales with those terms (not with scale_q^2) near cone-generatrix tangency.
        disc_tol = 1e-14 * max(scale_q * scale_q, k2 * gv_sq, k2 * k2 * d_perp_sq)

        cand_roots: List[float] = []
        if scale_q > 0.0:
            if abs(c2) <= 1e-13 * scale_q:
                if abs(c1) > 0.0:
                    cand_roots.append(-c0 / (2.0 * c1))
            elif disc4 >= -disc_tol:
                sq = math.sqrt(max(0.0, disc4))
                u_q = -(c1 + math.copysign(sq, c1))
                if u_q != 0.0:
                    cand_roots.append(u_q / c2)
                    cand_roots.append(c0 / u_q)
                else:
                    cand_roots.append(0.0)

        m_scale = max(1.0, abs(alpha), abs(gamma))
        valid_roots: List[float] = []
        for rt in cand_roots:
            if not math.isfinite(rt) or rt <= t0 or rt >= t1:
                continue
            if alpha * rt + gamma < -1e-10 * m_scale:
                continue
            # Safeguarded 2-step Newton polish to full float64 precision.
            for _ in range(2):
                g_cur = eval_g(rt)
                if abs(g_cur) <= 1e-14:
                    break
                rho_rt = math.hypot(
                    p0[0] + rt * vp[0],
                    p0[1] + rt * vp[1],
                    p0[2] + rt * vp[2],
                )
                if rho_rt <= 0.0:
                    break
                gp = alpha - slope_k * (a_coef * rt + b_coef) / rho_rt
                if abs(gp) <= 1e-12:
                    break
                rt_next = rt - g_cur / gp
                if t0 < rt_next < t1 and abs(eval_g(rt_next)) < abs(g_cur):
                    rt = rt_next
                else:
                    break
            valid_roots.append(rt)

        # Exact concave structure on [t0, t1]: {g < 0} = [t0, r_l) U (r_r, t1] around the unique
        # maximiser s_pk. The peak is located by _concave_peak (no discriminant gate, no single-point
        # test), so near-tangent arches can never silently drop or keep the whole interval.
        seeds = [0.5 * (t0 + t1)]
        if c2 < 0.0 and a_coef > 0.0:
            seeds.append(
                (
                    -b_coef
                    + math.copysign(
                        abs(alpha) * math.sqrt(max(0.0, d_perp_sq)) / math.sqrt(-c2),
                        alpha,
                    )
                    if alpha != 0.0
                    else -b_coef
                )
                / a_coef
            )
        s_pk, g_pk = _concave_peak(eval_g, t0, t1, g0, g1, seeds)
        # float64 evaluation floor of g on this piece (SE(3)-invariant local magnitudes only).
        rho_hi = max(src_radius, math.sqrt(max(0.0, c_coef)), math.sqrt(max(0.0, c_coef + 2.0 * b_coef + a_coef)))
        g_mag = max(abs(z0), abs(z0 + dz), h_tot, slope_k * rho_hi)
        peak_tol = 256.0 * 2.220446049250313e-16 * g_mag
        if g_pk <= peak_tol:
            # Peak indistinguishable from tangency: g <= 0 on all of [t0, t1] (min endpoint < -eps).
            intervals.append((t0, t1))
            continue
        if g0 < -_OVERLAP_PENETRATION_EPS:
            r_l = next((r for r in valid_roots if t0 < r < s_pk), None)
            if r_l is None:
                r_l = _bisect_root(eval_g, t0, s_pk, g0)
            if r_l > t0:
                intervals.append((t0, r_l))
        if g1 < -_OVERLAP_PENETRATION_EPS:
            r_r = next((r for r in valid_roots if s_pk < r < t1), None)
            if r_r is None:
                r_r = _bisect_root(eval_g, s_pk, t1, g_pk)
            if t1 > r_r:
                intervals.append((r_r, t1))

    return _clean_zero(min_clearance), intervals


def _merge_interval_union_length(intervals: List[Tuple[float, float]]) -> float:
    """Exact Lebesgue measure of the union of closed intervals in [0, 1] (never double-counts)."""
    if not intervals:
        return 0.0
    clamped = []
    for a, b in intervals:
        lo = max(0.0, min(1.0, a))
        hi = max(0.0, min(1.0, b))
        if hi > lo:
            clamped.append((lo, hi))
    if not clamped:
        return 0.0
    clamped.sort()
    cur_a, cur_b = clamped[0]
    total = 0.0
    for na, nb in clamped[1:]:
        if na <= cur_b:
            if nb > cur_b:
                cur_b = nb
        else:
            total += cur_b - cur_a
            cur_a, cur_b = na, nb
    total += cur_b - cur_a
    return _clean_zero(min(1.0, max(0.0, total)))


def _segment_segment_distance(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    q0: Tuple[float, float, float],
    q1: Tuple[float, float, float],
) -> float:
    """Exact cancellation-free 3D Euclidean distance between closed segments [p0, p1] and [q0, q1].

    Uses cross-product denominator and checks all 4 boundary edge projections plus the unique
    interior stationary point (if any) of the convex quadratic on [0, 1]^2, ensuring exactness
    across point, parallel, collinear, skew, and T-junction geometries with SE(3) invariance.
    """
    d1 = _sub3(p1, p0)
    d2 = _sub3(q1, q0)
    r = _sub3(p0, q0)

    a = _dot3(d1, d1)
    e = _dot3(d2, d2)
    f = _dot3(d2, r)
    c = _dot3(d1, r)

    def dist_at(s: float, t: float) -> float:
        dx = r[0] + s * d1[0] - t * d2[0]
        dy = r[1] + s * d1[1] - t * d2[1]
        dz = r[2] + s * d1[2] - t * d2[2]
        return math.hypot(dx, dy, dz)

    if a == 0.0 and e == 0.0:
        return math.hypot(r[0], r[1], r[2])
    if a == 0.0:
        t = min(1.0, max(0.0, f / e))
        return dist_at(0.0, t)
    if e == 0.0:
        s = min(1.0, max(0.0, -c / a))
        return dist_at(s, 0.0)

    b = _dot3(d1, d2)
    cross_d = _cross3(d1, d2)
    denom = _dot3(cross_d, cross_d)

    # 4 exact boundary edges of [0, 1]^2 (guaranteed to contain the optimum when parallel/coplanar).
    candidates = [
        dist_at(0.0, min(1.0, max(0.0, f / e))),
        dist_at(1.0, min(1.0, max(0.0, (f + b) / e))),
        dist_at(min(1.0, max(0.0, -c / a)), 0.0),
        dist_at(min(1.0, max(0.0, (b - c) / a)), 1.0),
    ]

    # Interior stationary point of strictly convex quadratic (skew non-parallel segments).
    if denom > 1e-24 * a * e:
        s_star = (b * f - c * e) / denom
        t_star = (a * f - b * c) / denom
        if 0.0 < s_star < 1.0 and 0.0 < t_star < 1.0:
            candidates.append(dist_at(s_star, t_star))

    best = min(candidates)
    if not math.isfinite(best):
        raise MetalArtifactError("segment_distance: NON_FINITE_VALUE")
    return _clean_zero(best)


def _compute_metal_artifact_core(
    sources: Tuple[MetalSourceSpec, ...],
    scan_axis: CbctScanAxisSpec,
    targets: Tuple[ArtifactTargetCorridorSpec, ...],
    thresholds: MetalArtifactThresholds,
) -> Dict[str, object]:
    """Deterministic SE(3)-invariant and permutation-invariant analytical QC core."""
    sa_d = object.__getattribute__(scan_axis, "__dict__")
    th_d = object.__getattribute__(thresholds, "__dict__")

    u_hat = _safe_unit_vec3(sa_d["superior_axis_lps"], "superior_axis_lps")
    slope_k = math.tan(math.radians(sa_d["cone_beam_half_angle_deg"]))

    min_slab_thr = th_d["min_scatter_slab_clearance_mm"]
    min_bridge_thr = th_d["min_streak_bridge_clearance_mm"]
    max_ov_thr = th_d["max_corridor_scatter_overlap_fraction"]
    max_fid_cnt = th_d["max_fiducial_streak_contamination_count"]
    max_span_thr = th_d["max_inter_metal_bridge_span_mm"]

    tol_slab = _boundary_tol(min_slab_thr)
    tol_bridge = _boundary_tol(min_bridge_thr)
    tol_ov = _boundary_tol(max_ov_thr)
    tol_span = _boundary_tol(max_span_thr)

    src_dicts = [object.__getattribute__(s, "__dict__") for s in sources]
    n_sources = len(src_dicts)

    # 1. Enumerate active inter-metal photon-starvation streak-bridge corridors.
    active_bridges: List[StreakBridgeCorridor] = []
    bridge_geom: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float, Tuple[str, str]]] = []

    for i in range(n_sources):
        si = src_dicts[i]
        ci = si["center_lps"]
        ri = si["radius_mm"]
        hi = si["axial_half_height_mm"]
        id_i = si["source_id"]
        for j in range(i + 1, n_sources):
            sj = src_dicts[j]
            cj = sj["center_lps"]
            rj = sj["radius_mm"]
            hj = sj["axial_half_height_mm"]
            id_j = sj["source_id"]

            diff = _sub3(cj, ci)
            span_mm = math.hypot(diff[0], diff[1], diff[2])
            if not math.isfinite(span_mm):
                raise MetalArtifactError("metal_sources: PAIRWISE_SPAN_OVERFLOW")
            if span_mm > max_span_thr + tol_span:
                continue

            z_ij = _dot3(diff, u_hat)
            dz_ij = abs(z_ij)
            px = diff[0] - z_ij * u_hat[0]
            py = diff[1] - z_ij * u_hat[1]
            pz = diff[2] - z_ij * u_hat[2]
            rho_ij = math.hypot(px, py, pz)

            # Exact inter-metal cone-beam scatter slab overlap condition along [r_i, rho_ij - r_j].
            slab_pair_limit = hi + hj + (slope_k * max(0.0, rho_ij - ri - rj) if slope_k > 0.0 else 0.0)
            if dz_ij <= slab_pair_limit + _boundary_tol(slab_pair_limit):
                br_rad = min(ri, rj)
                active_bridges.append(
                    StreakBridgeCorridor(
                        source_a_id=id_i,
                        source_b_id=id_j,
                        span_mm=_clean_zero(span_mm),
                        axial_delta_mm=_clean_zero(dz_ij),
                        radius_mm=br_rad,
                    )
                )
                bridge_geom.append((ci, cj, br_rad, (id_i, id_j)))

    # 2. Evaluate every target corridor against all scatter slabs and active streak bridges.
    per_target: List[TargetArtifactMeasurement] = []
    n_fiducials = 0
    contaminated_fiducials = 0

    implant_in_slab = False
    implant_in_bridge = False
    vital_in_scatter = False
    corridor_overlap_exceeded = False

    overall_min_slab: Optional[float] = None
    overall_min_bridge: Optional[float] = None
    overall_max_corridor_ov = 0.0

    for tgt in targets:
        td = object.__getattribute__(tgt, "__dict__")
        tid = td["target_id"]
        tkind = td["target_kind"]
        start = td["start_lps"]
        end = td["end_lps"]
        t_rad = td["radius_mm"]

        seg_v = _sub3(end, start)
        t_len = _clean_zero(math.hypot(seg_v[0], seg_v[1], seg_v[2]))

        # Scatter slab evaluation across all metal sources
        best_slab: Optional[float] = None
        best_slab_src: Optional[str] = None
        best_slab_src_val: Optional[float] = None
        overlap_intervals: List[Tuple[float, float]] = []

        for si in src_dicts:
            c_slab, ivs = _target_scatter_slab_analysis(
                start,
                end,
                t_rad,
                si["center_lps"],
                si["radius_mm"],
                si["axial_half_height_mm"],
                u_hat,
                slope_k,
            )
            overlap_intervals.extend(ivs)
            if best_slab is None:
                best_slab = c_slab
                best_slab_src = si["source_id"]
                best_slab_src_val = c_slab
            else:
                assert best_slab_src_val is not None
                if c_slab < best_slab_src_val - _NEAREST_TIE_REL_TOL * max(1.0, abs(best_slab_src_val)):
                    best_slab_src = si["source_id"]
                    best_slab_src_val = c_slab
                if c_slab < best_slab:
                    best_slab = c_slab

        overlap_frac = _merge_interval_union_length(overlap_intervals) if n_sources > 0 else 0.0

        # Streak bridge evaluation across all active inter-metal bridges
        best_bridge: Optional[float] = None
        best_bridge_pair: Optional[Tuple[str, str]] = None
        best_bridge_pair_val: Optional[float] = None

        for ci, cj, br_rad, pair_ids in bridge_geom:
            seg_d = _segment_segment_distance(ci, cj, start, end)
            c_br = _clean_zero(seg_d - (br_rad + t_rad))
            if best_bridge is None:
                best_bridge = c_br
                best_bridge_pair = pair_ids
                best_bridge_pair_val = c_br
            else:
                assert best_bridge_pair_val is not None
                if c_br < best_bridge_pair_val - _NEAREST_TIE_REL_TOL * max(1.0, abs(best_bridge_pair_val)):
                    best_bridge_pair = pair_ids
                    best_bridge_pair_val = c_br
                if c_br < best_bridge:
                    best_bridge = c_br

        slab_viol = best_slab is not None and best_slab < min_slab_thr - tol_slab
        bridge_viol = best_bridge is not None and best_bridge < min_bridge_thr - tol_bridge
        ov_viol = (tkind in _CORRIDOR_TARGET_KINDS) and (overlap_frac > max_ov_thr + tol_ov)

        if tkind == "planned_implant":
            if slab_viol:
                implant_in_slab = True
            if bridge_viol:
                implant_in_bridge = True
            if ov_viol:
                corridor_overlap_exceeded = True
            contaminated = slab_viol or bridge_viol or ov_viol
        elif tkind == "fiducial_marker":
            n_fiducials += 1
            contaminated = slab_viol or bridge_viol
            if contaminated:
                contaminated_fiducials += 1
        elif tkind == "vital_structure":
            if slab_viol or bridge_viol:
                vital_in_scatter = True
            if ov_viol:
                corridor_overlap_exceeded = True
            contaminated = slab_viol or bridge_viol or ov_viol
        else:
            # guide_seating_zone
            if ov_viol:
                corridor_overlap_exceeded = True
            contaminated = ov_viol

        if tkind in _CORRIDOR_TARGET_KINDS and overlap_frac > overall_max_corridor_ov:
            overall_max_corridor_ov = overlap_frac
        if best_slab is not None and (overall_min_slab is None or best_slab < overall_min_slab):
            overall_min_slab = best_slab
        if best_bridge is not None and (overall_min_bridge is None or best_bridge < overall_min_bridge):
            overall_min_bridge = best_bridge

        per_target.append(
            TargetArtifactMeasurement(
                target_id=tid,
                target_kind=tkind,
                length_mm=t_len,
                min_scatter_slab_clearance_mm=_clean_zero(best_slab) if best_slab is not None else None,
                nearest_scatter_source_id=best_slab_src,
                min_streak_bridge_clearance_mm=_clean_zero(best_bridge) if best_bridge is not None else None,
                nearest_streak_bridge_pair=best_bridge_pair,
                scatter_overlap_fraction=overlap_frac,
                contaminated=contaminated,
            )
        )

    # 3. Canonical closed failure-reason tuple.
    reasons: List[str] = []
    if implant_in_slab:
        reasons.append("PLANNED_IMPLANT_IN_SCATTER_SLAB")
    if implant_in_bridge:
        reasons.append("PLANNED_IMPLANT_IN_STREAK_BRIDGE")
    if contaminated_fiducials > max_fid_cnt:
        reasons.append("FIDUCIAL_CONTAMINATED_BY_ARTIFACT")
    if vital_in_scatter:
        reasons.append("VITAL_STRUCTURE_IN_SCATTER_ZONE")
    if corridor_overlap_exceeded:
        reasons.append("CORRIDOR_SCATTER_OVERLAP_EXCEEDED")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0

    return {
        "active_bridges": tuple(active_bridges),
        "per_target": tuple(per_target),
        "n_metal_sources": n_sources,
        "n_targets": len(targets),
        "n_active_streak_bridges": len(active_bridges),
        "n_fiducial_targets": n_fiducials,
        "contaminated_fiducial_count": contaminated_fiducials,
        "min_scatter_slab_clearance_mm": _clean_zero(overall_min_slab) if overall_min_slab is not None else None,
        "min_streak_bridge_clearance_mm": _clean_zero(overall_min_bridge) if overall_min_bridge is not None else None,
        "max_corridor_scatter_overlap_fraction": _clean_zero(overall_max_corridor_ov),
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def evaluate_metal_artifact_qc(
    metal_sources: Sequence[MetalSourceSpec],
    *,
    scan_axis: CbctScanAxisSpec,
    targets: Sequence[ArtifactTargetCorridorSpec],
    thresholds: MetalArtifactThresholds,
    case_id: str = "MAR-46",
) -> MetalArtifactQC:
    """Evaluate 3D CBCT metal-artifact cone-beam scatter slabs, streak bridges, and fiducial QC.

    - Handles empty ``metal_sources = ()`` cleanly -> ``status="PASS"``, ``0.0`` scatter overlap,
      ``0`` contaminated fiducials, and ``None`` clearance metrics.
    - Fail-closed on empty ``targets``, duplicate NFC/NFD/NFKC ``source_id`` or ``target_id``,
      non-finite / invalid inputs, or PHI/DICOM/F06 string violations (zero echo).
    - Canonicalizes source and target ordering by NFKC key for strict permutation invariance.
    """
    clean_case_id = _guard_identifier(case_id, "case_id")
    _validate_scan_axis_raw(scan_axis)
    _validate_thresholds_raw(thresholds)

    if isinstance(metal_sources, (str, bytes, bytearray, Mapping)) or not isinstance(metal_sources, AbcSequence):
        raise MetalArtifactError("metal_sources: INVALID_SEQUENCE")
    n_src = len(metal_sources)
    if n_src > _MAX_METAL_SOURCES:
        raise MetalArtifactError("metal_sources: EXCEEDS_MAX_COUNT")

    validated_sources: List[Tuple[str, str, MetalSourceSpec]] = []
    seen_src_keys: set[str] = set()
    for idx in range(n_src):
        item = metal_sources[idx]
        sd = _validate_metal_source_raw(item)
        sid = sd["source_id"]
        assert type(sid) is str
        ckey = _canon_id_key(sid)
        if ckey in seen_src_keys:
            raise MetalArtifactError("metal_sources: DUPLICATE_SOURCE_ID")
        seen_src_keys.add(ckey)
        validated_sources.append((ckey, sid, item))
    validated_sources.sort(key=lambda row: (row[0], row[1]))
    sources_tuple = tuple(row[2] for row in validated_sources)

    if isinstance(targets, (str, bytes, bytearray, Mapping)) or not isinstance(targets, AbcSequence):
        raise MetalArtifactError("targets: INVALID_SEQUENCE")
    n_tgt = len(targets)
    if n_tgt == 0:
        raise MetalArtifactError("targets: MUST_BE_NON_EMPTY")
    if n_tgt > _MAX_TARGETS:
        raise MetalArtifactError("targets: EXCEEDS_MAX_COUNT")

    validated_targets: List[Tuple[str, str, ArtifactTargetCorridorSpec]] = []
    seen_tgt_keys: set[str] = set()
    for idx in range(n_tgt):
        item = targets[idx]
        td = _validate_target_spec_raw(item)
        tid = td["target_id"]
        assert type(tid) is str
        ckey = _canon_id_key(tid)
        if ckey in seen_tgt_keys:
            raise MetalArtifactError("targets: DUPLICATE_TARGET_ID")
        seen_tgt_keys.add(ckey)
        validated_targets.append((ckey, tid, item))
    validated_targets.sort(key=lambda row: (row[0], row[1]))
    targets_tuple = tuple(row[2] for row in validated_targets)

    core = _compute_metal_artifact_core(sources_tuple, scan_axis, targets_tuple, thresholds)
    return MetalArtifactQC(
        case_id=clean_case_id,
        scan_axis=scan_axis,
        thresholds=thresholds,
        metal_sources=sources_tuple,
        targets=targets_tuple,
        active_bridges=core["active_bridges"],  # type: ignore[arg-type]
        per_target=core["per_target"],  # type: ignore[arg-type]
        n_metal_sources=core["n_metal_sources"],  # type: ignore[arg-type]
        n_targets=core["n_targets"],  # type: ignore[arg-type]
        n_active_streak_bridges=core["n_active_streak_bridges"],  # type: ignore[arg-type]
        n_fiducial_targets=core["n_fiducial_targets"],  # type: ignore[arg-type]
        contaminated_fiducial_count=core["contaminated_fiducial_count"],  # type: ignore[arg-type]
        min_scatter_slab_clearance_mm=core["min_scatter_slab_clearance_mm"],  # type: ignore[arg-type]
        min_streak_bridge_clearance_mm=core["min_streak_bridge_clearance_mm"],  # type: ignore[arg-type]
        max_corridor_scatter_overlap_fraction=core["max_corridor_scatter_overlap_fraction"],  # type: ignore[arg-type]
        status=core["status"],  # type: ignore[arg-type]
        passed=core["passed"],  # type: ignore[arg-type]
        failure_reasons=core["failure_reasons"],  # type: ignore[arg-type]
    )
