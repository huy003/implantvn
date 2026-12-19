"""S3-DOD5: Full-Arch Stackable Surgical Guide Multi-Tier CAD & Fixation-Pin Planner (CBCT_LPS, mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.

Pure Python / NumPy / SciPy geometric planning engine (Python 3.9+ AST clean, zero Qt/VTK/network
imports) aligned with ``ivn.stackable_guide_qc``, ``ivn.fixation_pin_qc``, ``ivn.bone_reduction_qc``,
``ivn.frames``, and ``ivn.guide`` conventions in ``CBCT_LPS`` (mm):

1. :func:`plan_fixation_anchor_pins` — Deterministic, SE(3)-invariant buccal fixation anchor-pin
   placement planner maximizing tripod/quadrilateral stabilization span across anterior midline and
   bilateral canine/premolar stations while enforcing exact 3D cylinder-to-cylinder clearance against
   every planned implant and exact 3D clearance against every anatomical hazard (IAN / mental
   foramen / sinus floor / root). Fails closed (``status="INFEASIBLE"``) if fewer than 3
   collision-free pins can be placed.
2. :func:`design_stackable_guide_assembly` — Full-arch 4-tier stackable guide assembly generator
   along a single common passive seating axis (``seating_axis_lps``):
   - Tier 1 (``base_foundation_tier``): Pin-retained bone/mucosa foundation base carrying ``>= 3``
     fixation pin sleeves and ``>= 3`` keyed precision interlock sockets with asymmetric anti-rotation
     layout and oversized index key lug.
   - Tier 2 (``bone_reduction_tier``, optional): Mates onto Tier 1 defining the exact horizontal
     osteotomy cut window at ``reduction_plane_origin_lps`` / ``reduction_plane_z``.
   - Tier 3 (``implant_drilling_tier``): Mates onto Tier 1 carrying all planned implant guide sleeves
     (aligned with ``ivn.guide`` platform->apex convention) with exact 3D sleeve-to-lug and
     sleeve-to-pin-sleeve clearance verification.
   - Tier 4 (``prosthetic_pickup_tier``, optional): Mates onto Tier 1 for immediate interim
     prosthesis conversion pickup with vertical occlusal stop pins.
3. :func:`verify_anti_rotation_key` — Exact SE(3)-invariant permutation-matching proof verifying
   that rotating mating lugs by 180° (and standard non-identity symmetry angles or mirror flips)
   cannot seat into the base sockets within passive press-fit tolerance.

Governance:
- All outputs strictly carry ``draft_ai=True``, ``clinician_approval_required=True``,
  ``requires_doctor_confirmation=True``, ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``not_for_clinical_use=True``, and ``phi_free=True``.
- Zero clinical approval transitions; preset defaults mirror ``config/presets/guide_bsr_observed.json``
  explicitly labeled ``preset_source="bsr_observed"``.
- Clean-room BSR & OSS reference alignment (no GPL code, no BSR binaries/pseudocode copied):
  - BSR (``config/presets/guide_bsr_observed.json``, ``R_E``/``R_F``/``R_H``, ``R-11``/``R-14``/``R-16``):
    ``guide.thickness_mm=3.0``, ``guide.tube_gap_g_mm=0.2`` diameter gap (``0.10 mm`` radial),
    ``guide.lip_width_mm=0.5``, ``guide.sw_tube_wall_mm=2.7``, ``guide.offset_mm=0.2``,
    ``drill.defaults.drill_tip_mm=0.7``, ``defaultMaximumAllowedUndercut=0.1``, coronal-hemisphere
    draw-path validity (``dot(seating_axis, occlusal_normal) > 0``). Note BSR ships magnetic holder
    STLs (``MagneticHolderLower/Upper``) but does NOT validate fixation pins (``R-11`` p65, ``R-14``),
    so ``plan_fixation_anchor_pins`` + ``ivn.fixation_pin_qc`` closes that safety gap.
  - OSS ``Dental-CBCT-Viewer@3251032`` (MIT): ``src/core/guideValidate.ts`` (``MIN_WALL_MM=1.0``,
    ``MIN_DRILL_MM=1.8``, ``DRILL_OVERSHOOT_MM=2.0``, adjacent bore web error/warning),
    ``guideGeom.ts`` (stepped sleeve seat), ``guideBuilder.ts`` (``isHousingConnectedToBase``).
  - OSS ``Slicer-FSP@e016978`` (Apache-2.0): ``Modules/GenericImplCreator/Resources/Libraries/``
    ``Sleeved.json`` (``2.0/11.5``, ``Ring_OD=8.4, ID=4.8, H=6.0``) & ``Sleeveless.json``
    (``2.0/11.5``, ``Ring_OD=6.0, ID=2.5, H=6.0``) — never infer pin type from ``Ring_ID`` (``R-10``).
  - OSS ``dentistry-implant-planner@4934dc0`` (MIT): ``dentistry/plan_safety.py`` (conservative
    ``3.0 mm`` inter-implant / ``2.0 mm`` nerve clearance ethos).
  - ImplantVN presets: ``guide_sleeve_fit_qc_ivn.json`` (``export.min_surrounding_wall_mm=1.5``),
    ``guide_bridge_strength_qc_ivn.json`` (``min_inter_sleeve_bridge_wall_mm=1.2``),
    ``provisional_pickup_qc_ivn.json``, ``mua_drawpath_qc_ivn.json``.
- Reuses canonical zero-echo guards from ``ivn.phi_f06_guard`` bound at module load.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence as AbcSequence
from dataclasses import dataclass
import itertools
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from ivn.fixation_pin_qc import (
    FIXATION_PIN_FAILURE_REASONS,
    FixationPinError,
    FixationPinQC,
    FixationPinSpec as FixationPinQCSpec,
    FixationPinThresholds,
    PlannedImplantObstacleSpec,
    VitalPolylineObstacleSpec,
    evaluate_fixation_pin_qc,
)
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
)
from ivn.stackable_guide_qc import (
    ALLOWED_COUPLING_KIND_SET,
    BoneReductionPlaneSpec,
    IndexingAnchorSpec,
    StackableGuideAssemblyQC,
    StackableGuideError,
    StackableGuideThresholds,
    evaluate_stackable_guide_assembly_qc,
)

__all__ = [
    "StackableGuideCADError",
    "ALLOWED_SUPPORT_MODES",
    "FIXATION_PIN_PLAN_FAILURE_REASONS",
    "STACKABLE_ASSEMBLY_FAILURE_REASONS",
    "ImplantSolidSpec",
    "PlannedFixationPin",
    "FixationPinPlanResult",
    "PinSleeveSpec",
    "InterlockSocketSpec",
    "InterlockLugSpec",
    "AntiRotationKeyProof",
    "BaseFoundationTierSpec",
    "BoneReductionTierSpec",
    "ImplantGuideSleeveSpec",
    "ImplantDrillingTierSpec",
    "PickupPortSpec",
    "OcclusalStopPinSpec",
    "ProstheticPickupTierSpec",
    "StackableGuideDesignConfig",
    "StackableGuideAssembly",
    "cylinder_pair_distance_mm",
    "cylinder_to_point_distance_mm",
    "cylinder_to_segment_distance_mm",
    "verify_anti_rotation_key",
    "plan_fixation_anchor_pins",
    "design_stackable_guide_assembly",
]

# Bound canonical zero-echo guard references at import time so post-import
# attribute monkeypatching on ivn.phi_f06_guard cannot weaken checks.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_DICOM_GEOMETRY_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)

Vec3 = Tuple[float, float, float]

ALLOWED_SUPPORT_MODES: FrozenSet[str] = frozenset(
    {
        "bone_supported",
        "mucosa_supported",
        "bone_mucosa_hybrid",
    }
)

FIXATION_PIN_PLAN_FAILURE_REASONS: Tuple[str, ...] = (
    "INFEASIBLE",
    "INSUFFICIENT_CORRIDOR_SPACE",
    "IMPLANT_CLEARANCE_BLOCKED",
    "HAZARD_CLEARANCE_BLOCKED",
    "INTER_PIN_SPACING_BLOCKED",
    "TRIPOD_SPAN_INSUFFICIENT",
    "TRIPOD_AREA_INSUFFICIENT",
)
_FIXATION_PIN_PLAN_FAILURE_SET: FrozenSet[str] = frozenset(FIXATION_PIN_PLAN_FAILURE_REASONS)
FIXATION_PIN_PLAN_WARNINGS: Tuple[str, ...] = (
    "REQUESTED_PIN_COUNT_REDUCED",
    "COLLINEAR_PIN_TRIPOD",
)
_FIXATION_PIN_PLAN_WARNING_SET: FrozenSet[str] = frozenset(FIXATION_PIN_PLAN_WARNINGS)

STACKABLE_ASSEMBLY_FAILURE_REASONS: Tuple[str, ...] = (
    "PIN_PLAN_INFEASIBLE",
    "INTERLOCK_CLEARANCE_OUT_OF_RANGE",
    "INTERLOCK_LAYOUT_INFEASIBLE",
    "SLEEVE_TO_LUG_COLLISION",
    "SLEEVE_TO_PIN_SLEEVE_COLLISION",
    "SLEEVE_TO_SLEEVE_COLLISION",
    "SOCKET_TO_PIN_SLEEVE_COLLISION",
    "ANTI_ROTATION_KEY_FAILED",
    "STACK_HEIGHT_BUDGET_EXCEEDED",
    "BONE_REDUCTION_CLEARANCE_VIOLATION",
    "STACKABLE_QC_FAILED",
    "FIXATION_PIN_QC_FAILED",
)
_STACKABLE_ASSEMBLY_FAILURE_SET: FrozenSet[str] = frozenset(STACKABLE_ASSEMBLY_FAILURE_REASONS)

_ALLOWED_REAL_TYPES = (
    int,
    float,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
)
_ALLOWED_INT_TYPES = (
    int,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
)

_MAX_COORD_MM = 1.0e6
_MAX_LENGTH_MM = 1.0e4
_MAX_ARCH_POINTS = 4096
_MAX_IMPLANTS = 64
_MAX_HAZARD_POINTS = 2048
_MAX_HAZARD_POLYLINES = 128
_MAX_REQUESTED_PINS = 12
_BOUNDARY_REL_EPS = 1.0e-9
_CONTACT_TOL_MM = 1.0e-12
_GJK_EXACT_ERR_MM = 1.0e-13
_GJK_MAX_ITER = 256
_NON_IDENTITY_CHECK_ANGLES_DEG: Tuple[float, ...] = (60.0, 90.0, 120.0, 180.0, 240.0, 270.0)


class StackableGuideCADError(ValueError):
    """Fail-closed zero-echo domain error for stackable guide CAD and pin planning."""


# =============================================================================
# Strict Scalar, Vector & Identifier Helpers (Zero Echo, Scale-Safe)
# =============================================================================


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _clearance_passes(raw_signed_dist_mm: float, required_mm: float) -> bool:
    """Enforce an independent collision/contact veto even when ``required_mm == 0.0``."""
    return (raw_signed_dist_mm > _CONTACT_TOL_MM) and (
        raw_signed_dist_mm >= required_mm - _boundary_tol(required_mm)
    )


def _cylinder_seating_extrema(
    p0: np.ndarray,
    u: np.ndarray,
    length: float,
    radius: float,
    ref_origin: np.ndarray,
    seat_vec: np.ndarray,
) -> Tuple[float, float]:
    """Exact ``(min, max)`` projection of a finite cylinder onto ``seat_vec`` relative to ``ref_origin``."""
    e0 = float((p0 - ref_origin) @ seat_vec)
    e1 = float(((p0 + length * u) - ref_origin) @ seat_vec)
    r_ext = radius * float(np.linalg.norm(np.cross(u, seat_vec)))
    return min(e0, e1) - r_ext, max(e0, e1) + r_ext


def _guard_id(value: object, field_name: str) -> str:
    try:
        cleaned = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideCADError(str(exc)) from None
    if cleaned in _DICOM_GEOMETRY_KEYS:
        raise StackableGuideCADError(f"{field_name}: PHI_MARKER_DETECTED") from None
    return cleaned


def _coerce_float(
    value: object,
    label: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or vtype not in _ALLOWED_REAL_TYPES:
        raise StackableGuideCADError(f"{label}: INVALID_NUMERIC_TYPE") from None
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise StackableGuideCADError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out) or abs(out) > max_abs:
        raise StackableGuideCADError(f"{label}: NON_FINITE_OR_OUT_OF_RANGE") from None
    if positive and out <= 0.0:
        raise StackableGuideCADError(f"{label}: MUST_BE_POSITIVE") from None
    if non_negative and out < 0.0:
        raise StackableGuideCADError(f"{label}: MUST_BE_NON_NEGATIVE") from None
    return _clean_zero(out)


def _coerce_int(
    value: object,
    label: str,
    *,
    min_val: int,
    max_val: int,
) -> int:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or vtype not in _ALLOWED_INT_TYPES:
        raise StackableGuideCADError(f"{label}: INVALID_INT_TYPE") from None
    out = int(value)  # type: ignore[arg-type]
    if out < min_val or out > max_val:
        raise StackableGuideCADError(f"{label}: INT_OUT_OF_RANGE") from None
    return out


def _coerce_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise StackableGuideCADError(f"{label}: INVALID_BOOL_TYPE") from None
    return value


def _coerce_vec3(value: object, label: str, *, max_abs: float = _MAX_COORD_MM) -> Vec3:
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise StackableGuideCADError(f"{label}: VEC3_LENGTH_INVALID") from None
        return (
            _coerce_float(value[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_float(value[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_float(value[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if (
            arr.ndim != 1  # type: ignore[union-attr]
            or arr.shape[0] != 3  # type: ignore[union-attr]
            or arr.dtype == np.bool_  # type: ignore[union-attr]
            or arr.dtype.kind not in "fiu"  # type: ignore[union-attr]
        ):
            raise StackableGuideCADError(f"{label}: VEC3_ARRAY_INVALID") from None
        return (
            _coerce_float(arr[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_float(arr[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_float(arr[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    raise StackableGuideCADError(f"{label}: VEC3_CONTAINER_INVALID") from None


def _safe_unit_vec3(vec: Sequence[float], label: str) -> Vec3:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-320 underflow."""
    x = float(vec[0])
    y = float(vec[1])
    z = float(vec[2])
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise StackableGuideCADError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise StackableGuideCADError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise StackableGuideCADError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    return (ux, uy, uz)


def _coerce_points_nx3(
    value: object,
    label: str,
    *,
    min_rows: int = 0,
    max_rows: int = _MAX_ARCH_POINTS,
    max_abs: float = _MAX_COORD_MM,
) -> np.ndarray:
    if value is None:
        if min_rows > 0:
            raise StackableGuideCADError(f"{label}: REQUIRED_POINTS_ARRAY") from None
        return np.empty((0, 3), dtype=np.float64)
    vtype = type(value)
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 2 or arr.shape[1] != 3:  # type: ignore[union-attr]
            raise StackableGuideCADError(f"{label}: POINTS_SHAPE_INVALID") from None
        if arr.dtype == np.bool_ or arr.dtype.kind == "b":  # type: ignore[union-attr]
            raise StackableGuideCADError(f"{label}: BOOL_DTYPE_FORBIDDEN") from None
        n_rows = int(arr.shape[0])  # type: ignore[union-attr]
        if n_rows < min_rows or n_rows > max_rows:
            raise StackableGuideCADError(f"{label}: POINTS_COUNT_OUT_OF_RANGE") from None
        if n_rows == 0:
            return np.empty((0, 3), dtype=np.float64)
        if arr.dtype == object:  # type: ignore[union-attr]
            rows = [
                _coerce_vec3(
                    [arr[i, 0], arr[i, 1], arr[i, 2]],  # type: ignore[index]
                    f"{label}[{i}]",
                    max_abs=max_abs,
                )
                for i in range(n_rows)
            ]
            return np.asarray(rows, dtype=np.float64)
        if arr.dtype.kind not in "fiu":  # type: ignore[union-attr]
            raise StackableGuideCADError(f"{label}: POINTS_DTYPE_INVALID") from None
        with np.errstate(over="ignore", invalid="ignore"):
            out = np.asarray(arr, dtype=np.float64).copy()
        if not np.all(np.isfinite(out)) or float(np.max(np.abs(out))) > max_abs:
            raise StackableGuideCADError(f"{label}: NON_FINITE_OR_OUT_OF_RANGE") from None
        return out
    if vtype is list or vtype is tuple:
        n_rows = len(value)  # type: ignore[arg-type]
        if n_rows < min_rows or n_rows > max_rows:
            raise StackableGuideCADError(f"{label}: POINTS_COUNT_OUT_OF_RANGE") from None
        if n_rows == 0:
            return np.empty((0, 3), dtype=np.float64)
        rows = [
            _coerce_vec3(value[i], f"{label}[{i}]", max_abs=max_abs)  # type: ignore[index]
            for i in range(n_rows)
        ]
        return np.asarray(rows, dtype=np.float64)
    raise StackableGuideCADError(f"{label}: POINTS_CONTAINER_INVALID") from None


def _coerce_radii_1d(value: object, n_items: int, label: str) -> np.ndarray:
    if n_items == 0:
        if value is None:
            return np.empty((0,), dtype=np.float64)
        if type(value) in _ALLOWED_REAL_TYPES:
            _coerce_float(value, label, non_negative=True, max_abs=_MAX_LENGTH_MM)
            return np.empty((0,), dtype=np.float64)
        if type(value) in (list, tuple) and len(value) == 0:  # type: ignore[arg-type]
            return np.empty((0,), dtype=np.float64)
        if type(value) is np.ndarray and value.ndim == 1 and value.shape[0] == 0:  # type: ignore[union-attr]
            return np.empty((0,), dtype=np.float64)
        raise StackableGuideCADError(f"{label}: LENGTH_MISMATCH") from None
    if value is None:
        return np.zeros((n_items,), dtype=np.float64)
    if type(value) in _ALLOWED_REAL_TYPES:
        r = _coerce_float(value, label, non_negative=True, max_abs=_MAX_LENGTH_MM)
        return np.full((n_items,), r, dtype=np.float64)
    if type(value) is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != n_items or arr.dtype == np.bool_ or arr.dtype.kind == "b":  # type: ignore[union-attr]
            raise StackableGuideCADError(f"{label}: RADII_ARRAY_INVALID") from None
        vals = [
            _coerce_float(arr[i], f"{label}[{i}]", non_negative=True, max_abs=_MAX_LENGTH_MM)  # type: ignore[index]
            for i in range(n_items)
        ]
        return np.asarray(vals, dtype=np.float64)
    if type(value) in (list, tuple) and len(value) == n_items:  # type: ignore[arg-type]
        vals = [
            _coerce_float(value[i], f"{label}[{i}]", non_negative=True, max_abs=_MAX_LENGTH_MM)  # type: ignore[index]
            for i in range(n_items)
        ]
        return np.asarray(vals, dtype=np.float64)
    raise StackableGuideCADError(f"{label}: RADII_INVALID") from None


def _dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _to_vec3_tuple(arr: np.ndarray) -> Vec3:
    return (_clean_zero(float(arr[0])), _clean_zero(float(arr[1])), _clean_zero(float(arr[2])))


def _orthonormal_plane_basis(axis_unit: Vec3) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic right-handed basis (e1, e2) orthogonal to unit vector ``axis_unit``."""
    ax, ay, az = abs(axis_unit[0]), abs(axis_unit[1]), abs(axis_unit[2])
    if ax <= ay and ax <= az:
        helper = (1.0, 0.0, 0.0)
    elif ay <= az:
        helper = (0.0, 1.0, 0.0)
    else:
        helper = (0.0, 0.0, 1.0)
    e1 = np.asarray(_safe_unit_vec3(_cross3(helper, axis_unit), "basis_e1"), dtype=np.float64)
    w = np.asarray(axis_unit, dtype=np.float64)
    e2 = np.asarray(_safe_unit_vec3(tuple(np.cross(w, e1)), "basis_e2"), dtype=np.float64)
    return e1, e2


def _convex_hull_area_2d(pts_2d: Sequence[Tuple[float, float]]) -> float:
    """Exact 2D convex-hull area via Andrew's monotone chain (SE(3)-invariant)."""
    if len(pts_2d) < 3:
        return 0.0
    sorted_pts = sorted(pts_2d)
    max_coord = max(max(abs(p[0]), abs(p[1])) for p in sorted_pts)
    if max_coord == 0.0:
        return 0.0
    eps = 1.0e-13 * max(1.0, max_coord)
    uniq: List[Tuple[float, float]] = [sorted_pts[0]]
    for pt in sorted_pts[1:]:
        if math.hypot(pt[0] - uniq[-1][0], pt[1] - uniq[-1][1]) > eps:
            uniq.append(pt)
    if len(uniq) < 3:
        return 0.0

    def _c2(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for pt in uniq:
        while len(lower) >= 2 and _c2(lower[-2], lower[-1], pt) <= 0.0:
            lower.pop()
        lower.append(pt)
    upper: List[Tuple[float, float]] = []
    for pt in reversed(uniq):
        while len(upper) >= 2 and _c2(upper[-2], upper[-1], pt) <= 0.0:
            upper.pop()
        upper.append(pt)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0
    h0 = hull[0]
    area = 0.5 * abs(math.fsum(_c2(h0, hull[i], hull[i + 1]) for i in range(1, len(hull) - 1)))
    return _clean_zero(area)


def _planar_span_and_area(pts: Sequence[Vec3], normal_unit: Vec3) -> Tuple[float, float, float]:
    """Return exact SE(3)-invariant ``(max_span_mm, min_pair_dist_mm, convex_hull_area_mm2)``."""
    n = len(pts)
    if n < 2:
        return 0.0, 0.0, 0.0
    w = np.asarray(normal_unit, dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64)
    c0 = np.mean(arr, axis=0, dtype=np.float64)
    c = c0 + np.mean(arr - c0, axis=0, dtype=np.float64)
    rel = arr - c
    max_span = 0.0
    min_pair = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            d = rel[j] - rel[i]
            d_perp = float(np.linalg.norm(np.cross(d, w)))
            if d_perp > max_span:
                max_span = d_perp
            if d_perp < min_pair:
                min_pair = d_perp
    if n < 3:
        return _clean_zero(max_span), _clean_zero(min_pair), 0.0
    e1, e2 = _orthonormal_plane_basis(normal_unit)
    pts_2d = [(float(rel[i] @ e1), float(rel[i] @ e2)) for i in range(n)]
    area = _convex_hull_area_2d(pts_2d)
    return _clean_zero(max_span), _clean_zero(min_pair), area


def _json_clean_payload(payload: Dict[str, Any], label: str) -> Dict[str, Any]:
    """Validate zero-PHI / F06 compliance and strict ``allow_nan=False`` JSON roundtrip."""
    try:
        _validate_clean_nested_payload(payload)
    except PhiF06GuardError as exc:
        raise StackableGuideCADError(f"{label}: {exc}") from None
    try:
        encoded = json.dumps(payload, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError):
        raise StackableGuideCADError(f"{label}: JSON_SERIALIZATION_FAILED") from None
    return json.loads(encoded)


# =============================================================================
# Exact SE(3)-Invariant 3D Finite Cylinder Distance Core
# =============================================================================


def _cylinder_signed_distance_local(
    pt: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    radius_mm: float,
) -> float:
    t = float(pt @ u)
    perp = pt - t * u
    rho = float(np.linalg.norm(perp))
    d_side = rho - radius_mm
    d_cap = max(-t, t - length_mm)
    if d_side <= 0.0 and d_cap <= 0.0:
        return max(d_side, d_cap)
    return math.hypot(max(0.0, d_side), max(0.0, d_cap))


def _project_point_onto_cylinder_local(
    pt: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    radius_mm: float,
) -> np.ndarray:
    t = float(pt @ u)
    perp = pt - t * u
    rho = float(np.linalg.norm(perp))
    t_c = min(max(t, 0.0), length_mm)
    if rho <= radius_mm:
        return t_c * u + perp
    return t_c * u + (radius_mm / rho) * perp


def _cylinder_support_local(
    d: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    radius_mm: float,
) -> np.ndarray:
    du = float(d @ u)
    base = length_mm * u if du > 0.0 else np.zeros(3, dtype=np.float64)
    dn = float(np.linalg.norm(d))
    if dn == 0.0:
        return base
    dp = d - du * u
    # Twice-orthogonalize so near-parallel directions (||dp|| ~ 1e-13 * ||d||)
    # cannot amplify float roundoff along u past the cylinder cap.
    dp = dp - float(dp @ u) * u
    npp = float(np.linalg.norm(dp))
    if npp <= 1.0e-12 * dn:
        return base
    return base + (radius_mm / npp) * dp


def _cp_segment_origin(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, List[int], List[float]]:
    ab = b - a
    den = float(ab @ ab)
    if den <= 0.0:
        return a, [0], [1.0]
    t = -float(a @ ab) / den
    if t <= 0.0:
        return a, [0], [1.0]
    if t >= 1.0:
        return b, [1], [1.0]
    return a + t * ab, [0, 1], [1.0 - t, t]


def _cp_triangle_origin(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> Tuple[np.ndarray, List[int], List[float]]:
    ab, ac, ao = b - a, c - a, -a
    d1, d2 = float(ab @ ao), float(ac @ ao)
    if d1 <= 0.0 and d2 <= 0.0:
        return a, [0], [1.0]
    bo = -b
    d3, d4 = float(ab @ bo), float(ac @ bo)
    if d3 >= 0.0 and d4 <= d3:
        return b, [1], [1.0]
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and d1 > d3:
        w = d1 / (d1 - d3)
        return a + w * ab, [0, 1], [1.0 - w, w]
    co = -c
    d5, d6 = float(ab @ co), float(ac @ co)
    if d6 >= 0.0 and d5 <= d6:
        return c, [2], [1.0]
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 and d2 > d6:
        w = d2 / (d2 - d6)
        return a + w * ac, [0, 2], [1.0 - w, w]
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0 and (d4 - d3 + d5 - d6) > 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), [1, 2], [1.0 - w, w]
    if va + vb + vc <= 0.0:
        edges = []
        pts = (a, b, c)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            p, keep, weights = _cp_segment_origin(pts[i], pts[j])
            edges.append((p, [(i, j)[k] for k in keep], weights))
        return min(edges, key=lambda edge: float(edge[0] @ edge[0]))
    denom = 1.0 / (va + vb + vc)
    weights = [va * denom, vb * denom, vc * denom]
    return a + ab * weights[1] + ac * weights[2], [0, 1, 2], weights


def _cp_tetra_origin(
    pts: List[np.ndarray],
) -> Tuple[Optional[np.ndarray], List[int], List[float]]:
    a, b, c, d = pts[0], pts[1], pts[2], pts[3]
    best_v: Optional[np.ndarray] = None
    best_vv = float("inf")
    best_keep = [0, 1, 2, 3]
    best_weights: List[float] = []
    volumes = [0.0] * 4
    outside = False
    for i0, i1, i2, opp in ((0, 1, 2, d), (0, 3, 1, c), (0, 2, 3, b), (1, 3, 2, a)):
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        n = np.cross(p1 - p0, p2 - p0)
        if float(n @ (opp - p0)) > 0.0:
            n = -n
        volumes[6 - i0 - i1 - i2] = float(n @ p0)
        if float(n @ -p0) > 0.0 or float(n @ (opp - p0)) == 0.0:
            outside = True
            vf, kl, weights = _cp_triangle_origin(p0, p1, p2)
            vv = float(vf @ vf)
            if vv < best_vv:
                best_vv, best_v = vv, vf
                imap = (i0, i1, i2)
                best_keep = [imap[k] for k in kl]
                best_weights = weights
    if outside:
        return best_v, best_keep, best_weights
    total = math.fsum(volumes)
    return None, [0, 1, 2, 3], [v / total for v in volumes]


def _closest_axis_pair(
    u: np.ndarray,
    length: float,
    rel: np.ndarray,
    v: np.ndarray,
    other_length: float,
) -> Tuple[np.ndarray, np.ndarray]:
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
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


def _brent_minimize_1d(fn: Any, a: float, b: float, tol: float = 1.0e-14, max_iter: int = 80) -> float:
    cg = 0.3819660112501051
    x = w = v = a + cg * (b - a)
    fx = fw = fv = fn(x)
    d = 0.0
    e = 0.0
    for _ in range(max_iter):
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1.0e-15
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


def cylinder_pair_distance_mm(
    p1_lps: Sequence[float],
    axis1_lps: Sequence[float],
    length1_mm: float,
    radius1_mm: float,
    p2_lps: Sequence[float],
    axis2_lps: Sequence[float],
    length2_mm: float,
    radius2_mm: float,
) -> float:
    """Exact SE(3)-invariant 3D Euclidean surface distance (``0.0`` if touching/overlapping)
    between two closed finite right circular cylinders in ``CBCT_LPS`` (mm).
    """
    p1 = np.asarray(_coerce_vec3(p1_lps, "p1_lps"), dtype=np.float64)
    p2 = np.asarray(_coerce_vec3(p2_lps, "p2_lps"), dtype=np.float64)
    u1 = np.asarray(_safe_unit_vec3(_coerce_vec3(axis1_lps, "axis1_lps"), "axis1_lps"), dtype=np.float64)
    u2 = np.asarray(_safe_unit_vec3(_coerce_vec3(axis2_lps, "axis2_lps"), "axis2_lps"), dtype=np.float64)
    l1 = _coerce_float(length1_mm, "length1_mm", positive=True, max_abs=_MAX_LENGTH_MM)
    l2 = _coerce_float(length2_mm, "length2_mm", positive=True, max_abs=_MAX_LENGTH_MM)
    r1 = _coerce_float(radius1_mm, "radius1_mm", positive=True, max_abs=_MAX_LENGTH_MM)
    r2 = _coerce_float(radius2_mm, "radius2_mm", positive=True, max_abs=_MAX_LENGTH_MM)
    return _cyl_pair_dist_fast(p1, u1, l1, r1, p2, u2, l2, r2)


def _cyl_pair_dist_fast(
    p1: np.ndarray,
    u1: np.ndarray,
    l1: float,
    r1: float,
    p2: np.ndarray,
    u2: np.ndarray,
    l2: float,
    r2: float,
) -> float:
    """Internal exact finite cylinder-to-cylinder distance on pre-validated float64 vectors."""
    rel = p2 - p1

    # Closed-form parallel / antiparallel branch (exact axial-radial rectangle distance).
    if float(np.linalg.norm(np.cross(u1, u2))) <= 1.0e-12:
        sgn = 1.0 if float(u1 @ u2) >= 0.0 else -1.0
        s0 = float(rel @ u1)
        d_perp = float(np.linalg.norm(rel - s0 * u1))
        lo2 = min(s0, s0 + sgn * l2)
        hi2 = max(s0, s0 + sgn * l2)
        axial_gap = max(0.0, max(lo2 - l1, -hi2))
        radial_gap = max(0.0, d_perp - (r1 + r2))
        dist = math.hypot(axial_gap, radial_gap)
        return 0.0 if dist <= _CONTACT_TOL_MM else _clean_zero(dist)

    def sup_pair(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        qa = _cylinder_support_local(d, u1, l1, r1)
        qb = rel + _cylinder_support_local(-d, u2, l2, r2)
        return qa - qb, qa, qb

    d0 = (0.5 * l1 * u1) - (rel + 0.5 * l2 * u2)
    if float(np.linalg.norm(d0)) < 1.0e-12:
        d0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w0, pa0, pb0 = sup_pair(d0)
    simplex: List[np.ndarray] = [w0]
    p1_list: List[np.ndarray] = [pa0]
    p2_list: List[np.ndarray] = [pb0]
    lambdas = [1.0]
    v = w0.copy()
    prev_vv = float("inf")
    for _ in range(_GJK_MAX_ITER):
        vv = float(v @ v)
        if vv <= 1.0e-24:
            return 0.0
        nv = math.sqrt(vv)
        w, pa, pb = sup_pair(-v)
        gap = vv + float(w @ -v)
        if gap < -1.0e-12 * nv:
            break
        if gap / nv <= _GJK_EXACT_ERR_MM:
            p_a = _project_point_onto_cylinder_local(np.dot(lambdas, p1_list), u1, l1, r1)
            p_b = rel + _project_point_onto_cylinder_local(np.dot(lambdas, p2_list) - rel, u2, l2, r2)
            dist_w = float(np.linalg.norm(p_a - p_b))
            if abs(dist_w - nv) <= 1.0e-12 * max(1.0, dist_w):
                return 0.0 if dist_w <= _CONTACT_TOL_MM else _clean_zero(dist_w)
            break
        if vv >= prev_vv * (1.0 - 1.0e-15) or any(float((w - s_) @ (w - s_)) <= 1.0e-28 for s_ in simplex):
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
                return 0.0
            v = vq
        simplex = [simplex[i] for i in keep]
        p1_list = [p1_list[i] for i in keep]
        p2_list = [p2_list[i] for i in keep]

    # Guard against degenerate-simplex cancellation in GJK weights by projecting witnesses onto C1/C2.
    gjk_raw_1 = np.dot(lambdas, p1_list)
    gjk_raw_2 = np.dot(lambdas, p2_list)
    gjk_pair = (
        _project_point_onto_cylinder_local(gjk_raw_1, u1, l1, r1),
        rel + _project_point_onto_cylinder_local(gjk_raw_2 - rel, u2, l2, r2),
    )
    axis_pair = _closest_axis_pair(u1, l1, rel, u2, l2)
    brent1_seed: List[Any] = [float("inf"), axis_pair[0], axis_pair[1]]

    def _sd_along_1(s: float) -> float:
        q2 = rel + _project_point_onto_cylinder_local(s * u1 - rel, u2, l2, r2)
        sd = _cylinder_signed_distance_local(q2, u1, l1, r1)
        if sd < brent1_seed[0]:
            brent1_seed[0] = sd
            brent1_seed[1] = _project_point_onto_cylinder_local(q2, u1, l1, r1)
            brent1_seed[2] = q2
        return sd

    rmax = 2.0 * (r1 + r2)
    t1_a = float(rel @ u1)
    t1_b = float((rel + l2 * u2) @ u1)
    bps1 = sorted(
        {
            0.0,
            l1,
            min(l1, max(0.0, min(t1_a, t1_b) - rmax)),
            min(l1, max(0.0, max(t1_a, t1_b) + rmax)),
            min(l1, max(0.0, t1_a)),
            min(l1, max(0.0, t1_b)),
            min(l1, max(0.0, float(axis_pair[0] @ u1))),
        }
    )
    if _brent_minimize_1d(_sd_along_1, 0.0, l1) <= _CONTACT_TOL_MM:
        return 0.0
    for a_seg, b_seg in zip(bps1, bps1[1:]):
        if b_seg > a_seg and _brent_minimize_1d(_sd_along_1, a_seg, b_seg) <= _CONTACT_TOL_MM:
            return 0.0

    brent2_seed: List[Any] = [float("inf"), axis_pair[0], axis_pair[1]]

    def _sd_along_2(s: float) -> float:
        q1 = _project_point_onto_cylinder_local(rel + s * u2, u1, l1, r1)
        sd = _cylinder_signed_distance_local(q1 - rel, u2, l2, r2)
        if sd < brent2_seed[0]:
            brent2_seed[0] = sd
            brent2_seed[1] = q1
            brent2_seed[2] = rel + _project_point_onto_cylinder_local(q1 - rel, u2, l2, r2)
        return sd

    t2_a = float((-rel) @ u2)
    t2_b = float((l1 * u1 - rel) @ u2)
    bps2 = sorted(
        {
            0.0,
            l2,
            min(l2, max(0.0, min(t2_a, t2_b) - rmax)),
            min(l2, max(0.0, max(t2_a, t2_b) + rmax)),
            min(l2, max(0.0, t2_a)),
            min(l2, max(0.0, t2_b)),
            min(l2, max(0.0, float((axis_pair[1] - rel) @ u2))),
        }
    )
    if _brent_minimize_1d(_sd_along_2, 0.0, l2) <= _CONTACT_TOL_MM:
        return 0.0
    for a_seg, b_seg in zip(bps2, bps2[1:]):
        if b_seg > a_seg and _brent_minimize_1d(_sd_along_2, a_seg, b_seg) <= _CONTACT_TOL_MM:
            return 0.0

    seeds = (
        (brent1_seed[1], brent1_seed[2]),
        (brent2_seed[1], brent2_seed[2]),
        axis_pair,
        gjk_pair,
    )
    best_dist = min(float(np.linalg.norm(pa_s - pb_s)) for pa_s, pb_s in seeds)
    if best_dist <= _CONTACT_TOL_MM:
        return 0.0
    for cur_p1, cur_p2 in seeds:
        for _ in range(256):
            nxt_p2 = rel + _project_point_onto_cylinder_local(cur_p1 - rel, u2, l2, r2)
            nxt_p1 = _project_point_onto_cylinder_local(nxt_p2, u1, l1, r1)
            diff = nxt_p1 - nxt_p2
            dist = float(np.linalg.norm(diff))
            if dist <= _CONTACT_TOL_MM:
                return 0.0
            if dist < best_dist:
                best_dist = dist
            d_dir = diff / dist
            w_sup, _, _ = sup_pair(-d_dir)
            if dist - float(w_sup @ d_dir) <= _GJK_EXACT_ERR_MM:
                break
            step1, step2 = nxt_p1 - cur_p1, nxt_p2 - cur_p2
            if float(step1 @ step1) + float(step2 @ step2) <= 1.0e-30:
                break
            cur_p1, cur_p2 = nxt_p1, nxt_p2
    return 0.0 if best_dist <= _CONTACT_TOL_MM else _clean_zero(max(0.0, best_dist))


def cylinder_to_point_distance_mm(
    p0_lps: Sequence[float],
    axis_lps: Sequence[float],
    length_mm: float,
    radius_mm: float,
    point_lps: Sequence[float],
    point_radius_mm: float = 0.0,
) -> float:
    """Exact closed-form distance from a closed finite cylinder to a point (or hazard sphere)."""
    p0 = np.asarray(_coerce_vec3(p0_lps, "p0_lps"), dtype=np.float64)
    u = np.asarray(_safe_unit_vec3(_coerce_vec3(axis_lps, "axis_lps"), "axis_lps"), dtype=np.float64)
    length = _coerce_float(length_mm, "length_mm", positive=True, max_abs=_MAX_LENGTH_MM)
    radius = _coerce_float(radius_mm, "radius_mm", positive=True, max_abs=_MAX_LENGTH_MM)
    pt = np.asarray(_coerce_vec3(point_lps, "point_lps"), dtype=np.float64)
    prad = _coerce_float(point_radius_mm, "point_radius_mm", non_negative=True, max_abs=_MAX_LENGTH_MM)
    sd = _cylinder_signed_distance_local(pt - p0, u, length, radius) - prad
    return 0.0 if sd <= _CONTACT_TOL_MM else _clean_zero(sd)


def _segment_hits_cylinder_local(
    q0: np.ndarray,
    q1: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    radius_mm: float,
) -> bool:
    dq = q1 - q0
    t0 = float(q0 @ u)
    dt = float(dq @ u)
    s_lo, s_hi = 0.0, 1.0
    if abs(dt) <= 1.0e-15:
        if t0 < -1.0e-12 or t0 > length_mm + 1.0e-12:
            return False
    else:
        a = -t0 / dt
        b = (length_mm - t0) / dt
        if a > b:
            a, b = b, a
        s_lo = max(s_lo, a)
        s_hi = min(s_hi, b)
        if s_lo > s_hi + 1.0e-12:
            return False
        if s_lo > s_hi:
            s_lo = s_hi = 0.5 * (s_lo + s_hi)
    p0 = q0 - t0 * u
    dp = dq - dt * u
    qa = float(dp @ dp)
    qb = float(p0 @ dp)
    s_min = s_lo if qa <= 1.0e-24 else min(max(-qb / qa, s_lo), s_hi)
    v_min = p0 + s_min * dp
    return float(v_min @ v_min) <= (radius_mm + _CONTACT_TOL_MM) ** 2


def cylinder_to_segment_distance_mm(
    p0_lps: Sequence[float],
    axis_lps: Sequence[float],
    length_mm: float,
    radius_mm: float,
    seg_a_lps: Sequence[float],
    seg_b_lps: Sequence[float],
    safety_radius_mm: float = 0.0,
) -> float:
    """Exact distance from a closed finite cylinder to a 3D segment (minus safety radius)."""
    p0 = np.asarray(_coerce_vec3(p0_lps, "p0_lps"), dtype=np.float64)
    u = np.asarray(_safe_unit_vec3(_coerce_vec3(axis_lps, "axis_lps"), "axis_lps"), dtype=np.float64)
    length = _coerce_float(length_mm, "length_mm", positive=True, max_abs=_MAX_LENGTH_MM)
    radius = _coerce_float(radius_mm, "radius_mm", positive=True, max_abs=_MAX_LENGTH_MM)
    sa = np.asarray(_coerce_vec3(seg_a_lps, "seg_a_lps"), dtype=np.float64)
    sb = np.asarray(_coerce_vec3(seg_b_lps, "seg_b_lps"), dtype=np.float64)
    srad = _coerce_float(safety_radius_mm, "safety_radius_mm", non_negative=True, max_abs=_MAX_LENGTH_MM)
    return _cyl_seg_dist_fast(p0, u, length, radius, sa, sb, srad)


def _cyl_seg_dist_fast(
    p0: np.ndarray,
    u: np.ndarray,
    length: float,
    radius: float,
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    safety_radius: float,
) -> float:
    qa = seg_a - p0
    qb = seg_b - p0
    if _segment_hits_cylinder_local(qa, qb, u, length, radius):
        return 0.0
    edge = qb - qa
    if float(edge @ edge) <= 1.0e-24:
        sd = _cylinder_signed_distance_local(qa, u, length, radius) - safety_radius
        return 0.0 if sd <= _CONTACT_TOL_MM else _clean_zero(sd)

    def _fn(s: float) -> float:
        return _cylinder_signed_distance_local(qa + s * edge, u, length, radius)

    dist = _brent_minimize_1d(_fn, 0.0, 1.0, tol=1.0e-14) - safety_radius
    return 0.0 if dist <= _CONTACT_TOL_MM else _clean_zero(max(0.0, dist))


# =============================================================================
# Public Frozen Dataclasses (Zero Clinical Approval, JSON-Serializable)
# =============================================================================


@dataclass(frozen=True)
class ImplantSolidSpec:
    """Planned dental implant solid in ``CBCT_LPS`` (mm).

    ``axis_lps`` follows ``ivn.guide`` convention: unit vector pointing platform -> apex.
    """

    site_id: str
    platform_lps: Vec3
    axis_lps: Vec3
    diameter_mm: float
    length_mm: float

    def __post_init__(self) -> None:
        if type(self) is not ImplantSolidSpec:
            raise StackableGuideCADError("implant: SUBCLASS_FORBIDDEN") from None
        sid = _guard_id(self.site_id, "site_id")
        plat = _coerce_vec3(self.platform_lps, "platform_lps")
        axis = _safe_unit_vec3(_coerce_vec3(self.axis_lps, "axis_lps"), "axis_lps")
        diam = _coerce_float(self.diameter_mm, "diameter_mm", positive=True, max_abs=50.0)
        length = _coerce_float(self.length_mm, "length_mm", positive=True, max_abs=100.0)
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "axis_lps", axis)
        object.__setattr__(self, "diameter_mm", diam)
        object.__setattr__(self, "length_mm", length)

    @property
    def radius_mm(self) -> float:
        return self.diameter_mm / 2.0

    @property
    def apex_lps(self) -> Vec3:
        return (
            _clean_zero(self.platform_lps[0] + self.length_mm * self.axis_lps[0]),
            _clean_zero(self.platform_lps[1] + self.length_mm * self.axis_lps[1]),
            _clean_zero(self.platform_lps[2] + self.length_mm * self.axis_lps[2]),
        )

    def to_implant_obstacle_spec(self) -> PlannedImplantObstacleSpec:
        return PlannedImplantObstacleSpec(
            site_id=self.site_id,
            coronal_center_lps=self.platform_lps,
            apical_center_lps=self.apex_lps,
            coronal_radius_mm=self.radius_mm,
            apical_radius_mm=self.radius_mm,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "site_id": self.site_id,
            "platform_lps": list(self.platform_lps),
            "axis_lps": list(self.axis_lps),
            "apex_lps": list(self.apex_lps),
            "diameter_mm": self.diameter_mm,
            "length_mm": self.length_mm,
        }


@dataclass(frozen=True)
class PlannedFixationPin:
    """Single buccal fixation anchor-pin trajectory proposed in ``CBCT_LPS`` (mm)."""

    pin_id: str
    station_label: str
    station_u: float
    apical_offset_mm: float
    bone_entry_lps: Vec3
    entry_point_lps: Vec3
    tip_point_lps: Vec3
    axis_entry_to_tip_lps: Vec3
    pin_diameter_mm: float
    pin_length_mm: float
    sleeve_to_bone_offset_mm: float
    drill_tip_overextend_mm: float
    min_implant_clearance_mm: Optional[float]
    min_hazard_clearance_mm: Optional[float]

    def to_fixation_pin_qc_spec(self) -> FixationPinQCSpec:
        return FixationPinQCSpec(
            pin_id=self.pin_id,
            entry_point_lps=self.entry_point_lps,
            axis_entry_to_tip_lps=self.axis_entry_to_tip_lps,
            pin_radius_mm=self.pin_diameter_mm / 2.0,
            sleeve_to_bone_offset_mm=self.sleeve_to_bone_offset_mm,
            drilling_depth_mm=self.pin_length_mm,
            drill_tip_overextend_mm=self.drill_tip_overextend_mm,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pin_id": self.pin_id,
            "station_label": self.station_label,
            "station_u": self.station_u,
            "apical_offset_mm": self.apical_offset_mm,
            "bone_entry_lps": list(self.bone_entry_lps),
            "entry_point_lps": list(self.entry_point_lps),
            "tip_point_lps": list(self.tip_point_lps),
            "axis_entry_to_tip_lps": list(self.axis_entry_to_tip_lps),
            "pin_diameter_mm": self.pin_diameter_mm,
            "pin_length_mm": self.pin_length_mm,
            "sleeve_to_bone_offset_mm": self.sleeve_to_bone_offset_mm,
            "drill_tip_overextend_mm": self.drill_tip_overextend_mm,
            "min_implant_clearance_mm": self.min_implant_clearance_mm,
            "min_hazard_clearance_mm": self.min_hazard_clearance_mm,
        }


@dataclass(frozen=True)
class FixationPinPlanResult:
    """Result of automatic bilateral buccal fixation anchor-pin placement planning."""

    case_id: str
    status: str  # "FEASIBLE" | "INFEASIBLE"
    feasible: bool
    requested_pin_count: int
    n_pins: int
    pins: Tuple[PlannedFixationPin, ...]
    min_implant_clearance_mm: Optional[float]
    min_hazard_clearance_mm: Optional[float]
    min_inter_pin_clearance_mm: Optional[float]
    tripod_span_mm: Optional[float]
    tripod_area_mm2: Optional[float]
    required_implant_clearance_mm: float
    required_hazard_clearance_mm: float
    required_inter_pin_clearance_mm: float
    n_candidates_evaluated: int
    n_candidates_feasible: int
    failure_reasons: Tuple[str, ...]
    warnings: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    draft_ai: bool = True
    clinician_approval_required: bool = True
    requires_doctor_confirmation: bool = True
    not_for_clinical_use: bool = True
    phi_free: bool = True

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "case_id": self.case_id,
            "status": self.status,
            "feasible": self.feasible,
            "requested_pin_count": self.requested_pin_count,
            "n_pins": self.n_pins,
            "pins": [p.to_dict() for p in self.pins],
            "min_implant_clearance_mm": self.min_implant_clearance_mm,
            "min_hazard_clearance_mm": self.min_hazard_clearance_mm,
            "min_inter_pin_clearance_mm": self.min_inter_pin_clearance_mm,
            "tripod_span_mm": self.tripod_span_mm,
            "tripod_area_mm2": self.tripod_area_mm2,
            "required_implant_clearance_mm": self.required_implant_clearance_mm,
            "required_hazard_clearance_mm": self.required_hazard_clearance_mm,
            "required_inter_pin_clearance_mm": self.required_inter_pin_clearance_mm,
            "n_candidates_evaluated": self.n_candidates_evaluated,
            "n_candidates_feasible": self.n_candidates_feasible,
            "failure_reasons": list(self.failure_reasons),
            "warnings": list(self.warnings),
            "frame": self.frame,
            "units": self.units,
            "evidence_tier": self.evidence_tier,
            "review_mode": self.review_mode,
            "draft_ai": self.draft_ai,
            "clinician_approval_required": self.clinician_approval_required,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
            "not_for_clinical_use": self.not_for_clinical_use,
            "phi_free": self.phi_free,
        }
        return _json_clean_payload(payload, "fixation_pin_plan")


@dataclass(frozen=True)
class PinSleeveSpec:
    """Fixation pin sleeve geometry mounted on Tier 1 base foundation."""

    sleeve_id: str
    pin_id: str
    entry_lps: Vec3
    bone_face_lps: Vec3
    axis_entry_to_tip_lps: Vec3
    inner_diameter_mm: float
    outer_diameter_mm: float
    height_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sleeve_id": self.sleeve_id,
            "pin_id": self.pin_id,
            "entry_lps": list(self.entry_lps),
            "bone_face_lps": list(self.bone_face_lps),
            "axis_entry_to_tip_lps": list(self.axis_entry_to_tip_lps),
            "inner_diameter_mm": self.inner_diameter_mm,
            "outer_diameter_mm": self.outer_diameter_mm,
            "height_mm": self.height_mm,
        }


@dataclass(frozen=True)
class InterlockSocketSpec:
    """Precision keyed interlock socket on Tier 1 base foundation."""

    socket_id: str
    station_u: float
    coupling_kind: str
    socket_center_lps: Vec3  # Center on Tier 1 mating datum plane
    socket_base_lps: Vec3  # Bottom of socket bore along -seating_axis
    axis_lps: Vec3  # Common seating axis (pointing coronally)
    socket_inner_diameter_mm: float
    socket_outer_diameter_mm: float
    lug_diameter_mm: float
    radial_clearance_mm: float
    socket_depth_mm: float
    is_index_key: bool
    polarity_tag: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "socket_id": self.socket_id,
            "station_u": self.station_u,
            "coupling_kind": self.coupling_kind,
            "socket_center_lps": list(self.socket_center_lps),
            "socket_base_lps": list(self.socket_base_lps),
            "axis_lps": list(self.axis_lps),
            "socket_inner_diameter_mm": self.socket_inner_diameter_mm,
            "socket_outer_diameter_mm": self.socket_outer_diameter_mm,
            "lug_diameter_mm": self.lug_diameter_mm,
            "radial_clearance_mm": self.radial_clearance_mm,
            "socket_depth_mm": self.socket_depth_mm,
            "is_index_key": self.is_index_key,
            "polarity_tag": self.polarity_tag,
        }


@dataclass(frozen=True)
class InterlockLugSpec:
    """Mating keyed interlock lug on Tiers 2, 3, or 4 engaging a Tier 1 socket."""

    lug_id: str
    socket_id: str
    tier_index: int
    coupling_kind: str
    lug_center_lps: Vec3  # Center on mating datum plane
    lug_base_lps: Vec3  # Apical insertion tip inside socket
    lug_top_lps: Vec3  # Top of structural lug boss on upper tier
    axis_lps: Vec3
    lug_diameter_mm: float
    radial_clearance_mm: float
    insertion_depth_mm: float
    boss_height_mm: float
    is_index_key: bool
    polarity_tag: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lug_id": self.lug_id,
            "socket_id": self.socket_id,
            "tier_index": self.tier_index,
            "coupling_kind": self.coupling_kind,
            "lug_center_lps": list(self.lug_center_lps),
            "lug_base_lps": list(self.lug_base_lps),
            "lug_top_lps": list(self.lug_top_lps),
            "axis_lps": list(self.axis_lps),
            "lug_diameter_mm": self.lug_diameter_mm,
            "radial_clearance_mm": self.radial_clearance_mm,
            "insertion_depth_mm": self.insertion_depth_mm,
            "boss_height_mm": self.boss_height_mm,
            "is_index_key": self.is_index_key,
            "polarity_tag": self.polarity_tag,
        }


@dataclass(frozen=True)
class AntiRotationKeyProof:
    """SE(3)-invariant proof that keyed interlock lugs cannot seat rotated or mirrored."""

    n_interlocks: int
    has_size_index_key: bool
    key_socket_id: Optional[str]
    key_diameter_delta_mm: float
    tolerance_mm: float
    rotation_180_min_max_mismatch_mm: float
    rotation_180_size_key_mismatch_mm: Optional[float]  # None when size key makes all matches impossible
    rotation_180_blocked: bool
    geometry_blocks_180: bool
    size_key_blocks_180: bool
    blocked_rotation_angles_deg: Tuple[float, ...]
    unblocked_rotation_angles_deg: Tuple[float, ...]
    mirror_min_max_mismatch_mm: float
    mirror_reflection_blocked: bool
    anti_rotation_verified: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_interlocks": self.n_interlocks,
            "has_size_index_key": self.has_size_index_key,
            "key_socket_id": self.key_socket_id,
            "key_diameter_delta_mm": self.key_diameter_delta_mm,
            "tolerance_mm": self.tolerance_mm,
            "rotation_180_min_max_mismatch_mm": self.rotation_180_min_max_mismatch_mm,
            "rotation_180_size_key_mismatch_mm": self.rotation_180_size_key_mismatch_mm,
            "rotation_180_blocked": self.rotation_180_blocked,
            "geometry_blocks_180": self.geometry_blocks_180,
            "size_key_blocks_180": self.size_key_blocks_180,
            "blocked_rotation_angles_deg": list(self.blocked_rotation_angles_deg),
            "unblocked_rotation_angles_deg": list(self.unblocked_rotation_angles_deg),
            "mirror_min_max_mismatch_mm": self.mirror_min_max_mismatch_mm,
            "mirror_reflection_blocked": self.mirror_reflection_blocked,
            "anti_rotation_verified": self.anti_rotation_verified,
        }


@dataclass(frozen=True)
class BaseFoundationTierSpec:
    """Tier 1: Pin-retained bone/mucosa foundation base with pin sleeves and interlock sockets."""

    tier_id: str
    tier_index: int
    support_mode: str
    seating_axis_lps: Vec3
    foundation_height_mm: float
    base_bottom_origin_lps: Vec3
    mating_datum_origin_lps: Vec3
    wall_thickness_mm: float
    fixation_pins: Tuple[PlannedFixationPin, ...]
    pin_sleeves: Tuple[PinSleeveSpec, ...]
    interlock_sockets: Tuple[InterlockSocketSpec, ...]
    arch_band_inner_lps: Tuple[Vec3, ...]
    arch_band_outer_lps: Tuple[Vec3, ...]
    min_socket_to_pin_sleeve_clearance_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier_id": self.tier_id,
            "tier_index": self.tier_index,
            "support_mode": self.support_mode,
            "seating_axis_lps": list(self.seating_axis_lps),
            "foundation_height_mm": self.foundation_height_mm,
            "base_bottom_origin_lps": list(self.base_bottom_origin_lps),
            "mating_datum_origin_lps": list(self.mating_datum_origin_lps),
            "wall_thickness_mm": self.wall_thickness_mm,
            "fixation_pins": [p.to_dict() for p in self.fixation_pins],
            "pin_sleeves": [s.to_dict() for s in self.pin_sleeves],
            "interlock_sockets": [k.to_dict() for k in self.interlock_sockets],
            "arch_band_inner_lps": [list(p) for p in self.arch_band_inner_lps],
            "arch_band_outer_lps": [list(p) for p in self.arch_band_outer_lps],
            "min_socket_to_pin_sleeve_clearance_mm": self.min_socket_to_pin_sleeve_clearance_mm,
        }


@dataclass(frozen=True)
class BoneReductionTierSpec:
    """Tier 2 (optional): Osteotomy guide defining the horizontal bone-reduction cut window."""

    tier_id: str
    tier_index: int
    enabled: bool
    seating_axis_lps: Vec3
    mating_lugs: Tuple[InterlockLugSpec, ...]
    reduction_plane_origin_lps: Vec3
    occlusal_normal_lps: Vec3
    reduction_plane_z_mm: float
    cut_window_height_mm: float
    cut_window_offset_from_datum_mm: float
    cut_window_inner_lps: Tuple[Vec3, ...]
    cut_window_outer_lps: Tuple[Vec3, ...]
    tier_height_mm: float
    stack_top_offset_mm: float
    per_platform_reduction_clearance_mm: Tuple[float, ...]
    min_platform_reduction_clearance_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier_id": self.tier_id,
            "tier_index": self.tier_index,
            "enabled": self.enabled,
            "seating_axis_lps": list(self.seating_axis_lps),
            "mating_lugs": [lg.to_dict() for lg in self.mating_lugs],
            "reduction_plane_origin_lps": list(self.reduction_plane_origin_lps),
            "occlusal_normal_lps": list(self.occlusal_normal_lps),
            "reduction_plane_z_mm": self.reduction_plane_z_mm,
            "cut_window_height_mm": self.cut_window_height_mm,
            "cut_window_offset_from_datum_mm": self.cut_window_offset_from_datum_mm,
            "cut_window_inner_lps": [list(p) for p in self.cut_window_inner_lps],
            "cut_window_outer_lps": [list(p) for p in self.cut_window_outer_lps],
            "tier_height_mm": self.tier_height_mm,
            "stack_top_offset_mm": self.stack_top_offset_mm,
            "per_platform_reduction_clearance_mm": list(self.per_platform_reduction_clearance_mm),
            "min_platform_reduction_clearance_mm": self.min_platform_reduction_clearance_mm,
        }


@dataclass(frozen=True)
class ImplantGuideSleeveSpec:
    """Single planned implant guide sleeve aligned with ``ivn.guide`` conventions."""

    site_id: str
    platform_lps: Vec3
    axis_lps: Vec3  # platform -> apex
    bottom_center_lps: Vec3
    center_lps: Vec3
    top_center_lps: Vec3
    reference_point_lps: Vec3
    inner_diameter_mm: float
    outer_diameter_mm: float
    height_mm: float
    offset_mm: float
    lip_diameter_mm: Optional[float]
    lip_height_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "site_id": self.site_id,
            "platform_lps": list(self.platform_lps),
            "axis_lps": list(self.axis_lps),
            "bottom_center_lps": list(self.bottom_center_lps),
            "center_lps": list(self.center_lps),
            "top_center_lps": list(self.top_center_lps),
            "reference_point_lps": list(self.reference_point_lps),
            "inner_diameter_mm": self.inner_diameter_mm,
            "outer_diameter_mm": self.outer_diameter_mm,
            "height_mm": self.height_mm,
            "offset_mm": self.offset_mm,
            "lip_diameter_mm": self.lip_diameter_mm,
            "lip_height_mm": self.lip_height_mm,
        }


@dataclass(frozen=True)
class ImplantDrillingTierSpec:
    """Tier 3: Implant drilling guide carrying all planned implant sleeves and mating lugs."""

    tier_id: str
    tier_index: int
    seating_axis_lps: Vec3
    mating_lugs: Tuple[InterlockLugSpec, ...]
    implant_sleeves: Tuple[ImplantGuideSleeveSpec, ...]
    sleeve_centers_lps: Tuple[Vec3, ...]
    sleeve_axes_lps: Tuple[Vec3, ...]
    sleeve_outer_diameters_mm: Tuple[float, ...]
    sleeve_inner_diameters_mm: Tuple[float, ...]
    sleeve_heights_mm: Tuple[float, ...]
    min_sleeve_to_lug_clearance_mm: float
    min_sleeve_to_pin_sleeve_clearance_mm: float
    min_sleeve_to_sleeve_clearance_mm: Optional[float]
    tier_height_mm: float
    stack_top_offset_mm: float
    all_sleeves_connected_to_base: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier_id": self.tier_id,
            "tier_index": self.tier_index,
            "seating_axis_lps": list(self.seating_axis_lps),
            "mating_lugs": [lg.to_dict() for lg in self.mating_lugs],
            "implant_sleeves": [s.to_dict() for s in self.implant_sleeves],
            "sleeve_centers_lps": [list(p) for p in self.sleeve_centers_lps],
            "sleeve_axes_lps": [list(a) for a in self.sleeve_axes_lps],
            "sleeve_outer_diameters_mm": list(self.sleeve_outer_diameters_mm),
            "sleeve_inner_diameters_mm": list(self.sleeve_inner_diameters_mm),
            "sleeve_heights_mm": list(self.sleeve_heights_mm),
            "min_sleeve_to_lug_clearance_mm": self.min_sleeve_to_lug_clearance_mm,
            "min_sleeve_to_pin_sleeve_clearance_mm": self.min_sleeve_to_pin_sleeve_clearance_mm,
            "min_sleeve_to_sleeve_clearance_mm": self.min_sleeve_to_sleeve_clearance_mm,
            "tier_height_mm": self.tier_height_mm,
            "stack_top_offset_mm": self.stack_top_offset_mm,
            "all_sleeves_connected_to_base": self.all_sleeves_connected_to_base,
        }


@dataclass(frozen=True)
class PickupPortSpec:
    """Prosthetic conversion pickup port opening aligned coronally above an implant platform."""

    port_id: str
    site_id: str
    port_center_lps: Vec3
    axis_lps: Vec3  # Coronal emergence direction (-implant_axis)
    port_diameter_mm: float
    port_height_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "port_id": self.port_id,
            "site_id": self.site_id,
            "port_center_lps": list(self.port_center_lps),
            "axis_lps": list(self.axis_lps),
            "port_diameter_mm": self.port_diameter_mm,
            "port_height_mm": self.port_height_mm,
        }


@dataclass(frozen=True)
class OcclusalStopPinSpec:
    """Vertical occlusal stop pin seating immediate interim prosthesis at exact VDO."""

    stop_id: str
    station_u: float
    base_lps: Vec3
    tip_lps: Vec3
    axis_lps: Vec3
    diameter_mm: float
    height_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stop_id": self.stop_id,
            "station_u": self.station_u,
            "base_lps": list(self.base_lps),
            "tip_lps": list(self.tip_lps),
            "axis_lps": list(self.axis_lps),
            "diameter_mm": self.diameter_mm,
            "height_mm": self.height_mm,
        }


@dataclass(frozen=True)
class ProstheticPickupTierSpec:
    """Tier 4 (optional): Immediate interim prosthesis pickup tier with vertical occlusal stop pins."""

    tier_id: str
    tier_index: int
    enabled: bool
    seating_axis_lps: Vec3
    mating_lugs: Tuple[InterlockLugSpec, ...]
    pickup_ports: Tuple[PickupPortSpec, ...]
    occlusal_stop_pins: Tuple[OcclusalStopPinSpec, ...]
    tier_height_mm: float
    stack_top_offset_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier_id": self.tier_id,
            "tier_index": self.tier_index,
            "enabled": self.enabled,
            "seating_axis_lps": list(self.seating_axis_lps),
            "mating_lugs": [lg.to_dict() for lg in self.mating_lugs],
            "pickup_ports": [p.to_dict() for p in self.pickup_ports],
            "occlusal_stop_pins": [s.to_dict() for s in self.occlusal_stop_pins],
            "tier_height_mm": self.tier_height_mm,
            "stack_top_offset_mm": self.stack_top_offset_mm,
        }


@dataclass(frozen=True)
class StackableGuideDesignConfig:
    """Transparent configurable design parameters for full-arch stackable guide CAD.

    Defaults for guide wall and common sleeve dimensions mirror
    ``config/presets/guide_bsr_observed.json`` (``preset_source="bsr_observed"``) and always
    require clinician confirmation before any clinical approval.
    """

    preset_source: str = "bsr_observed"
    support_mode: str = "bone_supported"
    coupling_kind: str = "magnet_socket"
    # Fixation pins (pin_sleeve_wall_mm=1.5 aligns with guide_sleeve_fit_qc_ivn.json export wall;
    # Slicer-FSP Sleeveless.json uses 1.75 mm wall, Ring_OD=6.0, Ring_ID=2.5, Ring_H=6.0;
    # pin_drill_tip_overextend_mm defaults 0.0 matching fixation_pin_qc.py; BSR uses 0.7 mm, DenCT 2.0 mm).
    pin_diameter_mm: float = 2.0
    pin_length_mm: float = 10.0
    buccal_surface_offset_mm: float = 0.0
    pin_sleeve_to_bone_offset_mm: float = 2.0
    pin_sleeve_wall_mm: float = 1.5
    pin_sleeve_clearance_mm: float = 0.10
    pin_drill_tip_overextend_mm: float = 0.0
    min_pin_implant_clearance_mm: float = 2.0
    min_pin_hazard_clearance_mm: float = 2.0
    min_inter_pin_clearance_mm: float = 3.0
    candidate_apical_offsets_mm: Tuple[float, ...] = (0.0,)
    # Tier 1 base & interlocks (interlock_clearance_mm=0.10 radial == BSR GuideTubeDistance 0.20 mm diameter gap)
    base_wall_thickness_mm: float = 3.0
    base_flange_margin_mm: float = 1.5
    interlock_count: int = 3
    interlock_lug_diameter_mm: float = 4.0
    interlock_key_diameter_delta_mm: float = 1.0
    interlock_clearance_mm: float = 0.10
    min_interlock_clearance_mm: float = 0.05
    max_interlock_clearance_mm: float = 0.15
    interlock_socket_depth_mm: float = 5.0
    interlock_socket_wall_mm: float = 1.5
    interlock_lug_boss_height_mm: float = 4.0
    interlock_buccal_offset_mm: float = 8.5
    interlock_max_buccal_offset_mm: float = 20.0
    interlock_buccal_step_mm: float = 0.5
    # Inter-tier alignment QC limits
    max_anchor_position_mismatch_mm: float = 0.15
    max_anchor_axis_divergence_deg: float = 1.0
    min_anchor_tripod_span_mm: float = 15.0
    min_anchor_tripod_area_mm2: float = 25.0
    max_seating_gap_mm: float = 0.20
    # Tier 2 bone reduction
    reduction_cut_window_height_mm: float = 2.5
    reduction_cut_window_margin_mm: float = 4.0
    min_reduction_plane_clearance_mm: float = 0.0
    target_restorative_space_mm: float = 15.0
    # Tier 3 implant sleeves (guide_bsr_observed defaults: id=4.95, od=6.95, h=4.0, offset=9.0; lip_width=0.5)
    sleeve_inner_diameter_mm: float = 4.95
    sleeve_outer_diameter_mm: float = 6.95
    sleeve_height_mm: float = 4.0
    sleeve_offset_mm: float = 9.0
    sleeve_lip_diameter_mm: Optional[float] = None
    sleeve_lip_height_mm: float = 0.0
    min_sleeve_to_lug_clearance_mm: float = 2.0
    min_sleeve_to_pin_sleeve_clearance_mm: float = 1.0
    # Inter-sleeve bridge web warning threshold (guide_bridge_strength_qc_ivn.json: 1.2 mm; DenCT MIN_WALL_MM: 1.0 mm)
    min_inter_sleeve_bridge_wall_mm: float = 1.2
    # Printability warning bounds (Dental-CBCT-Viewer guideValidate.ts: MIN_WALL_MM=1.0, MIN_DRILL_MM=1.8)
    min_printable_wall_mm: float = 1.0
    min_guided_drill_diameter_mm: float = 1.8
    # Tier 4 prosthetic pickup
    pickup_port_diameter_mm: float = 6.0
    pickup_port_height_mm: float = 8.0
    pickup_port_offset_mm: float = 2.0
    occlusal_stop_count: int = 3
    occlusal_stop_diameter_mm: float = 3.0
    occlusal_stop_height_mm: float = 10.0
    # Overall intraoperative stack-height budget
    max_total_stack_height_mm: float = 40.0
    # Fixation-pin bone-mesh QC parameters (used when bone mesh supplied; draft_ai, doctor confirmation required)
    min_pin_bone_engagement_mm: float = 2.0
    max_pin_lingual_protrusion_mm: float = 2.0
    max_pin_entry_skive_angle_deg: float = 45.0

    def __post_init__(self) -> None:
        _guard_id(self.preset_source, "preset_source")
        if type(self.support_mode) is not str or self.support_mode not in ALLOWED_SUPPORT_MODES:
            raise StackableGuideCADError("support_mode: INVALID_SUPPORT_MODE") from None
        if type(self.coupling_kind) is not str or self.coupling_kind not in ALLOWED_COUPLING_KIND_SET:
            raise StackableGuideCADError("coupling_kind: INVALID_COUPLING_KIND") from None
        for name in (
            "pin_diameter_mm",
            "pin_length_mm",
            "pin_sleeve_wall_mm",
            "pin_sleeve_clearance_mm",
            "base_wall_thickness_mm",
            "base_flange_margin_mm",
            "interlock_lug_diameter_mm",
            "interlock_key_diameter_delta_mm",
            "interlock_clearance_mm",
            "min_interlock_clearance_mm",
            "max_interlock_clearance_mm",
            "interlock_socket_depth_mm",
            "interlock_socket_wall_mm",
            "interlock_lug_boss_height_mm",
            "interlock_buccal_offset_mm",
            "interlock_max_buccal_offset_mm",
            "interlock_buccal_step_mm",
            "min_anchor_tripod_span_mm",
            "min_anchor_tripod_area_mm2",
            "reduction_cut_window_height_mm",
            "reduction_cut_window_margin_mm",
            "target_restorative_space_mm",
            "sleeve_inner_diameter_mm",
            "sleeve_outer_diameter_mm",
            "sleeve_height_mm",
            "pickup_port_diameter_mm",
            "pickup_port_height_mm",
            "occlusal_stop_diameter_mm",
            "occlusal_stop_height_mm",
            "max_total_stack_height_mm",
        ):
            val = _coerce_float(getattr(self, name), name, positive=True, max_abs=500.0)
            object.__setattr__(self, name, val)
        for name in (
            "buccal_surface_offset_mm",
            "pin_sleeve_to_bone_offset_mm",
            "pin_drill_tip_overextend_mm",
            "min_pin_implant_clearance_mm",
            "min_pin_hazard_clearance_mm",
            "min_inter_pin_clearance_mm",
            "max_anchor_position_mismatch_mm",
            "max_seating_gap_mm",
            "min_reduction_plane_clearance_mm",
            "sleeve_offset_mm",
            "sleeve_lip_height_mm",
            "min_sleeve_to_lug_clearance_mm",
            "min_sleeve_to_pin_sleeve_clearance_mm",
            "min_inter_sleeve_bridge_wall_mm",
            "min_printable_wall_mm",
            "min_guided_drill_diameter_mm",
            "pickup_port_offset_mm",
            "min_pin_bone_engagement_mm",
            "max_pin_lingual_protrusion_mm",
        ):
            val = _coerce_float(getattr(self, name), name, non_negative=True, max_abs=500.0)
            object.__setattr__(self, name, val)
        skive_deg = _coerce_float(
            self.max_pin_entry_skive_angle_deg, "max_pin_entry_skive_angle_deg", non_negative=True, max_abs=90.0
        )
        object.__setattr__(self, "max_pin_entry_skive_angle_deg", skive_deg)
        div_deg = _coerce_float(self.max_anchor_axis_divergence_deg, "max_anchor_axis_divergence_deg", non_negative=True, max_abs=180.0)
        object.__setattr__(self, "max_anchor_axis_divergence_deg", div_deg)
        object.__setattr__(self, "interlock_count", _coerce_int(self.interlock_count, "interlock_count", min_val=3, max_val=8))
        object.__setattr__(self, "occlusal_stop_count", _coerce_int(self.occlusal_stop_count, "occlusal_stop_count", min_val=3, max_val=8))
        if self.min_interlock_clearance_mm > self.max_interlock_clearance_mm:
            raise StackableGuideCADError("interlock_clearance_bounds: MIN_EXCEEDS_MAX") from None
        if self.interlock_max_buccal_offset_mm < self.interlock_buccal_offset_mm:
            raise StackableGuideCADError("interlock_buccal_offset: MAX_LT_MIN") from None
        n_sweep = int(
            math.floor((self.interlock_max_buccal_offset_mm - self.interlock_buccal_offset_mm) / self.interlock_buccal_step_mm)
        ) + 1
        if n_sweep > 1000:
            raise StackableGuideCADError("interlock_buccal_step_mm: SWEEP_STEPS_EXCEED_MAX") from None
        if self.sleeve_outer_diameter_mm <= self.sleeve_inner_diameter_mm:
            raise StackableGuideCADError("sleeve_outer_diameter_mm: MUST_EXCEED_INNER") from None
        if self.sleeve_lip_diameter_mm is not None:
            lip_d = _coerce_float(self.sleeve_lip_diameter_mm, "sleeve_lip_diameter_mm", positive=True, max_abs=100.0)
            if lip_d <= self.sleeve_outer_diameter_mm:
                raise StackableGuideCADError("sleeve_lip_diameter_mm: MUST_EXCEED_OUTER") from None
            if self.sleeve_lip_height_mm <= 0.0:
                raise StackableGuideCADError("sleeve_lip_height_mm: MUST_BE_POSITIVE_WITH_LIP") from None
            object.__setattr__(self, "sleeve_lip_diameter_mm", lip_d)
        elif self.sleeve_lip_height_mm != 0.0:
            raise StackableGuideCADError("sleeve_lip_height_mm: MUST_BE_ZERO_WITHOUT_LIP") from None
        if type(self.candidate_apical_offsets_mm) not in (tuple, list) or len(self.candidate_apical_offsets_mm) == 0:
            raise StackableGuideCADError("candidate_apical_offsets_mm: EMPTY_OR_INVALID") from None
        offsets = tuple(
            _coerce_float(x, f"candidate_apical_offsets_mm[{i}]", max_abs=50.0)
            for i, x in enumerate(self.candidate_apical_offsets_mm)
        )
        object.__setattr__(self, "candidate_apical_offsets_mm", offsets)


@dataclass(frozen=True)
class StackableGuideAssembly:
    """Complete 4-tier full-arch stackable surgical guide assembly & cross-contract QC summary."""

    assembly_id: str
    status: str  # "PASS" | "FAIL"
    passed: bool
    preset_source: str
    seating_axis_lps: Vec3
    occlusal_normal_lps: Vec3
    interlock_seating_clearance_mm: float
    interlock_clearance_in_spec: bool
    anti_rotation_proof: Optional[AntiRotationKeyProof]
    base_foundation_tier: Optional[BaseFoundationTierSpec]
    bone_reduction_tier: Optional[BoneReductionTierSpec]
    implant_drilling_tier: Optional[ImplantDrillingTierSpec]
    prosthetic_pickup_tier: Optional[ProstheticPickupTierSpec]
    phase_stack_heights_mm: Dict[str, float]
    total_stack_height_mm: float
    max_total_stack_height_mm: float
    stackable_guide_qc_status: Optional[str]
    stackable_guide_qc_passed: Optional[bool]
    stackable_guide_qc_reasons: Tuple[str, ...]
    stackable_guide_qc_summary: Optional[Dict[str, Any]]
    fixation_pin_qc_status: str  # "PASS" | "FAIL" | "NOT_RUN_NO_BONE_MESH"
    fixation_pin_qc_passed: Optional[bool]
    fixation_pin_qc_reasons: Tuple[str, ...]
    fixation_pin_qc_summary: Optional[Dict[str, Any]]
    pin_plan: FixationPinPlanResult
    reduction_plane_source: str
    failure_reasons: Tuple[str, ...]
    warnings: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    draft_ai: bool = True
    clinician_approval_required: bool = True
    requires_doctor_confirmation: bool = True
    not_for_clinical_use: bool = True
    phi_free: bool = True
    reference_alignment: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        (
            "bsr_observed",
            (
                "guide_bsr_observed",
                "R-02_R-03_bsr_dossier",
                "R-11_bsr_exhaustion_blueskyplan",
                "R-14_blueskyplan_deep_l3",
                "R-16_blueskyplan_l3_part3",
                "blue_kb_findings_R_E_R_F_R_H",
            ),
        ),
        (
            "oss_clean_room",
            (
                "Dental-CBCT-Viewer@3251032 MIT guideValidate guideGeom guideBuilder",
                "Slicer-FSP@e016978 Apache-2.0 Sleeved Sleeveless SurgicalGuide",
                "dentistry-implant-planner@4934dc0 MIT plan_safety",
            ),
        ),
        (
            "ivn_presets",
            (
                "guide_sleeve_fit_qc_ivn",
                "guide_bridge_strength_qc_ivn",
                "provisional_pickup_qc_ivn",
                "mua_drawpath_qc_ivn",
            ),
        ),
    )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "assembly_id": self.assembly_id,
            "status": self.status,
            "passed": self.passed,
            "preset_source": self.preset_source,
            "seating_axis_lps": list(self.seating_axis_lps),
            "occlusal_normal_lps": list(self.occlusal_normal_lps),
            "interlock_seating_clearance_mm": self.interlock_seating_clearance_mm,
            "interlock_clearance_in_spec": self.interlock_clearance_in_spec,
            "anti_rotation_proof": (
                None if self.anti_rotation_proof is None else self.anti_rotation_proof.to_dict()
            ),
            "base_foundation_tier": (
                None if self.base_foundation_tier is None else self.base_foundation_tier.to_dict()
            ),
            "bone_reduction_tier": (
                None if self.bone_reduction_tier is None else self.bone_reduction_tier.to_dict()
            ),
            "implant_drilling_tier": (
                None if self.implant_drilling_tier is None else self.implant_drilling_tier.to_dict()
            ),
            "prosthetic_pickup_tier": (
                None if self.prosthetic_pickup_tier is None else self.prosthetic_pickup_tier.to_dict()
            ),
            "phase_stack_heights_mm": dict(self.phase_stack_heights_mm),
            "total_stack_height_mm": self.total_stack_height_mm,
            "max_total_stack_height_mm": self.max_total_stack_height_mm,
            "stackable_guide_qc_status": self.stackable_guide_qc_status,
            "stackable_guide_qc_passed": self.stackable_guide_qc_passed,
            "stackable_guide_qc_reasons": list(self.stackable_guide_qc_reasons),
            "stackable_guide_qc_summary": self.stackable_guide_qc_summary,
            "fixation_pin_qc_status": self.fixation_pin_qc_status,
            "fixation_pin_qc_passed": self.fixation_pin_qc_passed,
            "fixation_pin_qc_reasons": list(self.fixation_pin_qc_reasons),
            "fixation_pin_qc_summary": self.fixation_pin_qc_summary,
            "pin_plan": self.pin_plan.to_dict(),
            "reduction_plane_source": self.reduction_plane_source,
            "failure_reasons": list(self.failure_reasons),
            "warnings": list(self.warnings),
            "frame": self.frame,
            "units": self.units,
            "evidence_tier": self.evidence_tier,
            "review_mode": self.review_mode,
            "draft_ai": self.draft_ai,
            "clinician_approval_required": self.clinician_approval_required,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
            "not_for_clinical_use": self.not_for_clinical_use,
            "phi_free": self.phi_free,
            "reference_alignment": {k: list(v) for k, v in self.reference_alignment},
        }
        return _json_clean_payload(payload, "stackable_guide_assembly")


# =============================================================================
# Arch Centerline Parameterization & Input Coercion Helpers (SE(3)-Invariant)
# =============================================================================


class _ArchCurve:
    """Arc-length parameterized dental arch curve with orthogonalized buccal outward normals."""

    def __init__(
        self,
        points: np.ndarray,
        buccal_normals: np.ndarray,
        occlusal_normal: Vec3,
    ) -> None:
        if points.shape != buccal_normals.shape or points.shape[0] < 3:
            raise StackableGuideCADError("arch_centerline_lps: SHAPE_MISMATCH_OR_TOO_FEW_POINTS") from None
        n = int(points.shape[0])
        seg_vecs = np.diff(points, axis=0)
        seg_lens = np.linalg.norm(seg_vecs, axis=1)
        if not np.all(np.isfinite(seg_lens)) or np.any(seg_lens <= 1.0e-9):
            raise StackableGuideCADError("arch_centerline_lps: DEGENERATE_SEGMENT") from None
        arc_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = float(arc_s[-1])
        if not math.isfinite(total_len) or total_len <= 1.0e-6:
            raise StackableGuideCADError("arch_centerline_lps: ZERO_ARC_LENGTH") from None

        occ = np.asarray(occlusal_normal, dtype=np.float64)
        buccal_unit = np.empty_like(buccal_normals)
        for i in range(n):
            raw_b = np.asarray(_safe_unit_vec3(buccal_normals[i], f"buccal_normals_lps[{i}]"), dtype=np.float64)
            perp_b = raw_b - float(raw_b @ occ) * occ
            if float(np.linalg.norm(perp_b)) <= 1.0e-6:
                raise StackableGuideCADError(f"buccal_normals_lps[{i}]: COLLINEAR_WITH_OCCLUSAL_NORMAL") from None
            buccal_unit[i] = np.asarray(
                _safe_unit_vec3(tuple(perp_b), f"buccal_normals_lps[{i}]"),
                dtype=np.float64,
            )

        self.points = points
        self.buccal_unit = buccal_unit
        self.occlusal = occ
        self.arc_s = arc_s
        self.arc_u = arc_s / total_len
        self.total_length = total_len

    def sample(self, u: float) -> Tuple[np.ndarray, np.ndarray]:
        u_c = min(1.0, max(0.0, float(u)))
        s = u_c * self.total_length
        idx = int(np.searchsorted(self.arc_s, s, side="right")) - 1
        idx = max(0, min(len(self.points) - 2, idx))
        s0 = float(self.arc_s[idx])
        s1 = float(self.arc_s[idx + 1])
        alpha = 0.0 if s1 <= s0 else (s - s0) / (s1 - s0)
        pt = (1.0 - alpha) * self.points[idx] + alpha * self.points[idx + 1]
        b_mix = (1.0 - alpha) * self.buccal_unit[idx] + alpha * self.buccal_unit[idx + 1]
        b_perp = b_mix - float(b_mix @ self.occlusal) * self.occlusal
        if float(np.linalg.norm(b_perp)) <= 1.0e-6:
            b_perp = self.buccal_unit[idx]
        b_hat = np.asarray(_safe_unit_vec3(tuple(b_perp), "arch_buccal_interp"), dtype=np.float64)
        return pt, b_hat

    def project_point_to_u(self, point: np.ndarray) -> float:
        """SE(3)-invariant closest-point projection onto the arch polyline returning normalized u."""
        best_d2 = float("inf")
        best_u = 0.5
        for i in range(len(self.points) - 1):
            a = self.points[i]
            b = self.points[i + 1]
            ab = b - a
            den = float(ab @ ab)
            t = 0.0 if den <= 0.0 else min(1.0, max(0.0, float((point - a) @ ab) / den))
            proj = a + t * ab
            diff = point - proj
            d2 = float(diff @ diff)
            if d2 < best_d2:
                best_d2 = d2
                s = float(self.arc_s[i]) + t * float(self.arc_s[i + 1] - self.arc_s[i])
                best_u = s / self.total_length
        return best_u

    def project_point_detail(
        self, point: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
        """SE(3)-invariant projection onto the arch polyline orthogonal to ``occlusal``.

        Returns ``(proj_pt, proj_b_hat, proj_u, lat_excess_mm, dz_mm, db_mm)``.
        """
        best_d2 = float("inf")
        best_res = (
            self.points[0],
            self.buccal_unit[0],
            0.0,
            float("inf"),
            0.0,
            0.0,
        )
        occ = self.occlusal
        for i in range(len(self.points) - 1):
            a = self.points[i]
            b = self.points[i + 1]
            ab = b - a
            ab_plane = ab - float(ab @ occ) * occ
            den = float(ab_plane @ ab_plane)
            rel_a = point - a
            rel_a_plane = rel_a - float(rel_a @ occ) * occ
            t = 0.0 if den <= 1.0e-18 else min(1.0, max(0.0, float(rel_a_plane @ ab_plane) / den))
            proj = a + t * ab
            diff = point - proj
            dz = float(diff @ occ)
            diff_plane = diff - dz * occ
            d2 = float(diff_plane @ diff_plane)
            if d2 < best_d2:
                best_d2 = d2
                b_mix = (1.0 - t) * self.buccal_unit[i] + t * self.buccal_unit[i + 1]
                b_perp = b_mix - float(b_mix @ occ) * occ
                if float(np.linalg.norm(b_perp)) <= 1.0e-6:
                    b_perp = self.buccal_unit[i]
                b_hat = b_perp / float(np.linalg.norm(b_perp))
                db = float(diff_plane @ b_hat)
                lat_vec = diff_plane - db * b_hat
                lat_excess = float(np.linalg.norm(lat_vec))
                s = float(self.arc_s[i]) + t * float(self.arc_s[i + 1] - self.arc_s[i])
                best_res = (proj, b_hat, s / self.total_length, lat_excess, dz, db)
        return best_res

    def centroid(self) -> np.ndarray:
        c0 = np.mean(self.points, axis=0, dtype=np.float64)
        return c0 + np.mean(self.points - c0, axis=0, dtype=np.float64)


def _coerce_implants(planned_implants: object) -> Tuple[ImplantSolidSpec, ...]:
    if isinstance(planned_implants, (str, bytes, bytearray, Mapping)) or not isinstance(planned_implants, AbcSequence):
        raise StackableGuideCADError("planned_implants: INVALID_SEQUENCE") from None
    if len(planned_implants) > _MAX_IMPLANTS:
        raise StackableGuideCADError("planned_implants: EXCEEDS_MAX_COUNT") from None
    specs: List[ImplantSolidSpec] = []
    seen_ids: Set[str] = set()
    for idx, item in enumerate(planned_implants):
        if isinstance(item, ImplantSolidSpec):
            spec = item
        elif isinstance(item, Mapping):
            has_p1 = "platform" in item
            has_p2 = "platform_lps" in item
            if has_p1 == has_p2:
                raise StackableGuideCADError(f"planned_implants[{idx}]: NEED_EXACTLY_ONE_PLATFORM_KEY") from None
            has_a1 = "axis" in item
            has_a2 = "axis_lps" in item
            if has_a1 == has_a2:
                raise StackableGuideCADError(f"planned_implants[{idx}]: NEED_EXACTLY_ONE_AXIS_KEY") from None
            has_d1 = "diameter" in item
            has_d2 = "diameter_mm" in item
            if has_d1 == has_d2:
                raise StackableGuideCADError(f"planned_implants[{idx}]: NEED_EXACTLY_ONE_DIAMETER_KEY") from None
            has_l1 = "length" in item
            has_l2 = "length_mm" in item
            if has_l1 == has_l2:
                raise StackableGuideCADError(f"planned_implants[{idx}]: NEED_EXACTLY_ONE_LENGTH_KEY") from None
            raw_id = item.get("site_id", item.get("id", f"IMP-{idx + 1}"))
            spec = ImplantSolidSpec(
                site_id=_guard_id(raw_id, f"planned_implants[{idx}].site_id"),
                platform_lps=item["platform"] if has_p1 else item["platform_lps"],  # type: ignore[arg-type]
                axis_lps=item["axis"] if has_a1 else item["axis_lps"],  # type: ignore[arg-type]
                diameter_mm=item["diameter"] if has_d1 else item["diameter_mm"],  # type: ignore[arg-type]
                length_mm=item["length"] if has_l1 else item["length_mm"],  # type: ignore[arg-type]
            )
        elif (
            hasattr(item, "platform_lps")
            and hasattr(item, "axis_lps")
            and hasattr(item, "diameter_mm")
            and hasattr(item, "length_mm")
        ):
            raw_id = getattr(item, "site_id", getattr(item, "id", f"IMP-{idx + 1}"))
            spec = ImplantSolidSpec(
                site_id=_guard_id(raw_id, f"planned_implants[{idx}].site_id"),
                platform_lps=getattr(item, "platform_lps"),
                axis_lps=getattr(item, "axis_lps"),
                diameter_mm=getattr(item, "diameter_mm"),
                length_mm=getattr(item, "length_mm"),
            )
        else:
            raise StackableGuideCADError(f"planned_implants[{idx}]: INVALID_IMPLANT_SPEC") from None
        if spec.site_id in seen_ids:
            raise StackableGuideCADError("planned_implants: DUPLICATE_SITE_ID") from None
        seen_ids.add(spec.site_id)
        specs.append(spec)
    return tuple(specs)


def _coerce_hazard_polylines(hazard_polylines: object) -> Tuple[VitalPolylineObstacleSpec, ...]:
    if hazard_polylines is None:
        return ()
    if isinstance(hazard_polylines, (str, bytes, bytearray, Mapping)) or not isinstance(hazard_polylines, AbcSequence):
        raise StackableGuideCADError("hazard_polylines: INVALID_SEQUENCE") from None
    if len(hazard_polylines) > _MAX_HAZARD_POLYLINES:
        raise StackableGuideCADError("hazard_polylines: EXCEEDS_MAX_COUNT") from None
    out: List[VitalPolylineObstacleSpec] = []
    seen: Set[str] = set()
    for idx, item in enumerate(hazard_polylines):
        if isinstance(item, VitalPolylineObstacleSpec):
            spec = item
        elif type(item) is tuple and len(item) == 2:
            pts_arr = _coerce_points_nx3(item[0], f"hazard_polylines[{idx}].points", min_rows=2, max_rows=4096)
            srad = _coerce_float(item[1], f"hazard_polylines[{idx}].safety_radius_mm", non_negative=True, max_abs=50.0)
            try:
                spec = VitalPolylineObstacleSpec(
                    structure_id=f"HAZ-{idx + 1}",
                    structure_kind="ian_canal",
                    points_lps=tuple(_to_vec3_tuple(pts_arr[k]) for k in range(len(pts_arr))),
                    safety_radius_mm=srad,
                )
            except FixationPinError as exc:
                raise StackableGuideCADError(str(exc)) from None
        else:
            raise StackableGuideCADError(f"hazard_polylines[{idx}]: INVALID_POLYLINE_SPEC") from None
        if spec.structure_id in seen:
            raise StackableGuideCADError("hazard_polylines: DUPLICATE_STRUCTURE_ID") from None
        seen.add(spec.structure_id)
        out.append(spec)
    return tuple(out)


def _station_label_from_u(u: float) -> str:
    if abs(u - 0.5) <= 0.14:
        return "anterior_midline"
    if u < 0.25:
        return "right_posterior_premolar"
    if u < 0.36:
        return "right_canine"
    if u > 0.75:
        return "left_posterior_premolar"
    return "left_canine"


# =============================================================================
# Anti-Rotation Key Proof (SE(3)-Invariant Bipartite Matching)
# =============================================================================


def _rotate_2d_about_axis(
    points: np.ndarray,
    centroid: np.ndarray,
    axis_unit: np.ndarray,
    angle_deg: float,
) -> np.ndarray:
    """Rotate 3D points rigidly around ``centroid`` about ``axis_unit`` by ``angle_deg`` (Rodrigues)."""
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    rel = points - centroid
    dot_ax = (rel @ axis_unit)[:, None] * axis_unit
    cross_ax = np.cross(axis_unit[None, :], rel)
    return centroid + rel * c + cross_ax * s + dot_ax * (1.0 - c)


def _mirror_in_plane(
    points: np.ndarray,
    centroid: np.ndarray,
    e1: np.ndarray,
) -> np.ndarray:
    """Reflect 3D points across the plane perpendicular to ``e1`` passing through ``centroid``."""
    rel = points - centroid
    return centroid + rel - 2.0 * (rel @ e1)[:, None] * e1


def _min_max_assignment_mm(
    cost_matrix: np.ndarray,
    size_compatible: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Return exact minimum over permutations pi of max_i cost_matrix[i, pi(i)],
    or ``None`` if no size-compatible bijection exists.
    """
    n = int(cost_matrix.shape[0])
    if n == 0:
        return None
    if n <= 7:
        best = float("inf")
        found = False
        for perm in itertools.permutations(range(n)):
            if size_compatible is not None and not all(bool(size_compatible[i, perm[i]]) for i in range(n)):
                continue
            found = True
            mm = max(float(cost_matrix[i, perm[i]]) for i in range(n))
            if mm < best:
                best = mm
        return _clean_zero(best) if found else None

    # Bottleneck assignment via sorted threshold binary search + Hungarian feasibility check.
    if size_compatible is not None:
        valid_vals = sorted({float(cost_matrix[i, j]) for i in range(n) for j in range(n) if size_compatible[i, j]})
    else:
        valid_vals = sorted({float(cost_matrix[i, j]) for i in range(n) for j in range(n)})
    if not valid_vals:
        return None

    big = 1.0e6
    lo, hi = 0, len(valid_vals) - 1
    best_idx: Optional[int] = None
    while lo <= hi:
        mid = (lo + hi) // 2
        thr = valid_vals[mid]
        mat = np.where(cost_matrix <= thr, 0.0, big)
        if size_compatible is not None:
            mat = np.where(size_compatible, mat, big)
        row_ind, col_ind = linear_sum_assignment(mat)
        if float(mat[row_ind, col_ind].max()) < big * 0.5:
            best_idx = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return None if best_idx is None else _clean_zero(valid_vals[best_idx])


def _coerce_real_sequence_1d(value: object, expected_len: Optional[int], label: str, *, positive: bool = False, non_negative: bool = False, max_abs: float = 100.0) -> np.ndarray:
    """Strictly coerce exact list/tuple/1D-ndarray of real scalars (rejects generators/dicts/str/bool)."""
    vtype = type(value)
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.dtype == np.bool_ or arr.dtype.kind == "b":  # type: ignore[union-attr]
            raise StackableGuideCADError(f"{label}: INVALID_ARRAY") from None
        n_items = int(arr.shape[0])  # type: ignore[union-attr]
        if expected_len is not None and n_items != expected_len:
            raise StackableGuideCADError(f"{label}: LENGTH_MISMATCH") from None
        vals = [
            _coerce_float(arr[i], f"{label}[{i}]", positive=positive, non_negative=non_negative, max_abs=max_abs)  # type: ignore[index]
            for i in range(n_items)
        ]
        return np.asarray(vals, dtype=np.float64)
    if vtype is tuple or vtype is list:
        n_items = len(value)  # type: ignore[arg-type]
        if expected_len is not None and n_items != expected_len:
            raise StackableGuideCADError(f"{label}: LENGTH_MISMATCH") from None
        vals = [
            _coerce_float(value[i], f"{label}[{i}]", positive=positive, non_negative=non_negative, max_abs=max_abs)  # type: ignore[index]
            for i in range(n_items)
        ]
        return np.asarray(vals, dtype=np.float64)
    raise StackableGuideCADError(f"{label}: INVALID_SEQUENCE_CONTAINER") from None


def _min_enclosing_circle_radius_2d(pts: Sequence[Tuple[float, float]]) -> float:
    """Exact deterministic radius of the smallest enclosing circle for 2D displacement vectors."""
    n = len(pts)
    if n <= 1:
        return 0.0
    ox, oy = pts[0]
    shifted = [(px - ox, py - oy) for px, py in pts]
    scale2 = max(1.0e-24, max(x * x + y * y for x, y in shifted))
    tol_r2 = 1.0e-12 * scale2
    best_r2 = float("inf")

    def _try_circle(cx: float, cy: float, r2: float) -> None:
        nonlocal best_r2
        if r2 >= best_r2:
            return
        limit = r2 + tol_r2
        for px, py in shifted:
            dx = px - cx
            dy = py - cy
            if dx * dx + dy * dy > limit:
                return
        best_r2 = r2

    for i in range(n):
        xi, yi = shifted[i]
        for j in range(i + 1, n):
            xj, yj = shifted[j]
            cx = 0.5 * (xi + xj)
            cy = 0.5 * (yi + yj)
            _try_circle(cx, cy, (xi - cx) * (xi - cx) + (yi - cy) * (yi - cy))

    for i in range(n):
        ax, ay = shifted[i]
        for j in range(i + 1, n):
            bx, by = shifted[j]
            for k in range(j + 1, n):
                cx0, cy0 = shifted[k]
                d = 2.0 * (ax * (by - cy0) + bx * (cy0 - ay) + cx0 * (ay - by))
                if abs(d) <= 1.0e-18 * scale2:
                    continue
                a2 = ax * ax + ay * ay
                b2 = bx * bx + by * by
                c2 = cx0 * cx0 + cy0 * cy0
                ux = (a2 * (by - cy0) + b2 * (cy0 - ay) + c2 * (ay - by)) / d
                uy = (a2 * (cx0 - bx) + b2 * (ax - cx0) + c2 * (bx - ax)) / d
                _try_circle(ux, uy, (ax - ux) * (ax - ux) + (ay - uy) * (ay - uy))

    return 0.0 if (best_r2 == float("inf") or best_r2 <= 0.0) else math.sqrt(best_r2)


_MAX_EXACT_TRANSLATION_CENTERS = 256


def _extract_exact_matching_radius(
    t_xy: np.ndarray,
    disp_2d: np.ndarray,
    edge_mask: np.ndarray,
    ax_err: np.ndarray,
    r_eff: float,
    geom_eps: float,
) -> Optional[float]:
    """Check if translation ``t_xy`` admits a perfect bipartite matching within ``r_eff``
    and return its exact smallest-enclosing-circle + axial mismatch radius.
    """
    n = int(disp_2d.shape[0])
    d_t = np.hypot(disp_2d[:, :, 0] - t_xy[0], disp_2d[:, :, 1] - t_xy[1])
    active = edge_mask & (d_t <= r_eff + geom_eps)
    if not (bool(np.all(np.any(active, axis=1))) and bool(np.all(np.any(active, axis=0)))):
        return None
    graph = csr_matrix(active.astype(np.int8))
    perm = maximum_bipartite_matching(graph, perm_type="column")
    if int(np.min(perm)) < 0:
        return None
    matched_disp = [(float(disp_2d[i, perm[i], 0]), float(disp_2d[i, perm[i], 1])) for i in range(n)]
    max_ax = max(float(ax_err[i, perm[i]]) for i in range(n))
    return _clean_zero(max(_min_enclosing_circle_radius_2d(matched_disp), max_ax))


def _exact_translation_feasible_radius(
    disp_2d: np.ndarray,
    disp_norm: np.ndarray,
    ax_err: np.ndarray,
    size_compat: Optional[np.ndarray],
    r_mm: float,
) -> Tuple[bool, Optional[float]]:
    """Exact polynomial-time arrangement test for whether some 2D translation ``t`` seats
    all ``n`` lugs within ``r_mm`` (with exact smallest-enclosing-circle certification).

    For equal-radius closed disks ``D_k = {t : ||t - v_k|| <= r}``, every nonempty finite
    intersection contains a disk center (when only one center is active) or a pairwise
    circle-circle intersection point. By zero-mean symmetry, every feasible ``t`` satisfies
    ``||t|| <= r``. Raises ``StackableGuideCADError`` if the candidate center arrangement
    exceeds ``_MAX_EXACT_TRANSLATION_CENTERS`` rather than returning an unproved ``False``.
    """
    r_eff = max(0.0, float(r_mm)) + _boundary_tol(r_mm)
    geom_eps = 1.0e-12 * max(1.0, r_eff)
    edge_mask = (ax_err <= r_eff + geom_eps) & (disp_norm <= 2.0 * r_eff + geom_eps)
    if size_compat is not None:
        edge_mask = edge_mask & size_compat
    if not (bool(np.all(np.any(edge_mask, axis=1))) and bool(np.all(np.any(edge_mask, axis=0)))):
        return False, None

    best_cert: Optional[float] = None

    def _try_witness(t_xy: np.ndarray) -> bool:
        nonlocal best_cert
        rad = _extract_exact_matching_radius(t_xy, disp_2d, edge_mask, ax_err, r_eff, geom_eps)
        if rad is None:
            return False
        if best_cert is None or rad < best_cert:
            best_cert = rad
        return rad <= r_eff

    # 1. Test zero shift first (handles exact/near-centered symmetries immediately).
    if _try_witness(np.zeros(2, dtype=np.float64)):
        return True, best_cert

    # 2. Collect deduplicated displacement centers from candidate edges.
    rows, cols = np.nonzero(edge_mask)
    raw_centers = disp_2d[rows, cols]
    dedup_tol = 1.0e-13 * max(1.0, r_eff)
    centers_list: List[np.ndarray] = []
    for k in range(len(raw_centers)):
        cand = raw_centers[k]
        if not any(float(np.hypot(cand[0] - prev[0], cand[1] - prev[1])) <= dedup_tol for prev in centers_list):
            centers_list.append(cand)
    n_centers = len(centers_list)
    if n_centers > _MAX_EXACT_TRANSLATION_CENTERS:
        raise StackableGuideCADError("verify_anti_rotation_key: TRANSLATION_PROOF_BUDGET_EXCEEDED") from None
    centers = np.asarray(centers_list, dtype=np.float64)

    # 3. Test every center inside ||t|| <= r_eff.
    center_norms = np.hypot(centers[:, 0], centers[:, 1])
    for k in range(n_centers):
        if center_norms[k] <= r_eff + geom_eps:
            if _try_witness(centers[k]):
                return True, best_cert

    # 4. Test exact pairwise circle-circle intersections (and lens midpoints) inside ||t|| <= r_eff.
    for a in range(n_centers):
        va = centers[a]
        for b in range(a + 1, n_centers):
            dv = centers[b] - va
            d = float(math.hypot(float(dv[0]), float(dv[1])))
            if d <= dedup_tol or d > 2.0 * r_eff + geom_eps:
                continue
            mid = va + 0.5 * dv
            if float(math.hypot(float(mid[0]), float(mid[1]))) <= r_eff + geom_eps:
                if _try_witness(mid):
                    return True, best_cert
            h2 = r_eff * r_eff - 0.25 * d * d
            if h2 > 0.0:
                h = math.sqrt(h2)
                inv_d = h / d
                px = -float(dv[1]) * inv_d
                py = float(dv[0]) * inv_d
                for sgn in (1.0, -1.0):
                    tw = np.array([float(mid[0]) + sgn * px, float(mid[1]) + sgn * py], dtype=np.float64)
                    if float(math.hypot(float(tw[0]), float(tw[1]))) <= r_eff + geom_eps:
                        if _try_witness(tw):
                            return True, best_cert

    return False, None


def _min_max_assignment_with_shift_mm(
    pts_t: np.ndarray,
    pts: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    axis: np.ndarray,
    size_compatible: Optional[np.ndarray],
    tol: float,
) -> Optional[float]:
    """Exact centroid-fixed bottleneck distance, refined with exact 2D in-plane translation
    feasibility across the full supported socket count ``n in [3, 32]`` whenever centroid-fixed
    matching is within ``2 * tol`` (since mean(pts_t - pts) == 0 guarantees no shift can seat
    if ``centroid_mm > 2 * tol``).
    """
    diff = pts_t[:, None, :] - pts[None, :, :]
    cost = np.linalg.norm(diff, axis=2)
    centroid_mm = _min_max_assignment_mm(cost, size_compatible=size_compatible)
    if centroid_mm is None:
        return None
    tol_eps = _boundary_tol(tol)
    two_tol = 2.0 * tol + tol_eps
    if centroid_mm > two_tol:
        return centroid_mm

    n = int(pts.shape[0])
    if n <= 7:
        best = centroid_mm
        for perm in itertools.permutations(range(n)):
            if size_compatible is not None and not all(bool(size_compatible[i, perm[i]]) for i in range(n)):
                continue
            if max(float(cost[i, perm[i]]) for i in range(n)) > two_tol:
                continue
            disp_2d = []
            max_ax = 0.0
            for i in range(n):
                dv = pts_t[i] - pts[perm[i]]
                disp_2d.append((float(dv @ e1), float(dv @ e2)))
                ax_err = abs(float(dv @ axis))
                if ax_err > max_ax:
                    max_ax = ax_err
            shifted_mm = _clean_zero(max(_min_enclosing_circle_radius_2d(disp_2d), max_ax))
            if shifted_mm < best:
                best = shifted_mm
        return _clean_zero(best)

    # Exact polynomial-time 2D translation arrangement proof for n in [8, 32].
    disp_2d_arr = np.empty((n, n, 2), dtype=np.float64)
    disp_2d_arr[:, :, 0] = diff @ e1
    disp_2d_arr[:, :, 1] = diff @ e2
    disp_norm = np.hypot(disp_2d_arr[:, :, 0], disp_2d_arr[:, :, 1])
    ax_err_arr = np.abs(diff @ axis)

    feasible, cert_r = _exact_translation_feasible_radius(
        disp_2d_arr, disp_norm, ax_err_arr, size_compatible, tol
    )
    if not feasible:
        # Prove exact optimal radius strictly above tol via binary search when affordable,
        # otherwise return the tight centroid-fixed lower-bounded value (>= 2*tol_check).
        hi = centroid_mm
        lo = tol
        best_r = centroid_mm
        for _ in range(32):
            if hi - lo <= 1.0e-9 * max(1.0, tol):
                break
            mid = 0.5 * (lo + hi)
            try:
                ok_m, cert_m = _exact_translation_feasible_radius(
                    disp_2d_arr, disp_norm, ax_err_arr, size_compatible, mid
                )
            except StackableGuideCADError:
                return _clean_zero(max(best_r, tol + 2.0 * tol_eps))
            if ok_m and cert_m is not None:
                best_r = min(best_r, cert_m)
                hi = min(mid, cert_m)
            else:
                lo = mid
        return _clean_zero(max(best_r, lo))

    # Certify exact global minimum <= cert_r via binary search over [0.5 * centroid_mm, cert_r].
    assert cert_r is not None
    lo = 0.5 * centroid_mm
    hi = min(cert_r, tol)
    best_r = cert_r
    for _ in range(32):
        if hi - lo <= 1.0e-9 * max(1.0, hi):
            break
        mid = 0.5 * (lo + hi)
        ok_m, cert_m = _exact_translation_feasible_radius(
            disp_2d_arr, disp_norm, ax_err_arr, size_compatible, mid
        )
        if ok_m and cert_m is not None:
            best_r = min(best_r, cert_m)
            hi = min(mid, cert_m)
        else:
            lo = mid
    return _clean_zero(best_r)


def verify_anti_rotation_key(
    socket_centers_lps: Sequence[Sequence[float]],
    socket_inner_diameters_mm: Sequence[float],
    lug_diameters_mm: Sequence[float],
    seating_axis_lps: Sequence[float],
    *,
    tolerance_mm: float,
    socket_ids: Optional[Sequence[str]] = None,
    check_angles_deg: Sequence[float] = _NON_IDENTITY_CHECK_ANGLES_DEG,
) -> AntiRotationKeyProof:
    """Prove that rotating mating lugs by 180° (and all exact pairwise-aligned non-identity
    symmetry angles / exact mirror-reflection planes) fails to seat into the Tier 1 interlock
    sockets within passive tolerance.
    """
    pts = _coerce_points_nx3(socket_centers_lps, "socket_centers_lps", min_rows=3, max_rows=32)
    n = int(pts.shape[0])
    sock_d = _coerce_real_sequence_1d(socket_inner_diameters_mm, n, "socket_inner_diameters_mm", positive=True, max_abs=100.0)
    lug_d = _coerce_real_sequence_1d(lug_diameters_mm, n, "lug_diameters_mm", positive=True, max_abs=100.0)
    angles_arr = _coerce_real_sequence_1d(check_angles_deg, None, "check_angles_deg", max_abs=360.0)
    tol = _coerce_float(tolerance_mm, "tolerance_mm", non_negative=True, max_abs=10.0)
    axis_t = _safe_unit_vec3(_coerce_vec3(seating_axis_lps, "seating_axis_lps"), "seating_axis_lps")
    axis = np.asarray(axis_t, dtype=np.float64)

    if socket_ids is not None:
        if type(socket_ids) not in (tuple, list) or len(socket_ids) != n:
            raise StackableGuideCADError("verify_anti_rotation_key: SOCKET_IDS_LENGTH_MISMATCH") from None
        ids = [_guard_id(sid, f"socket_ids[{i}]") for i, sid in enumerate(socket_ids)]
    else:
        ids = [f"SOCK-{i + 1}" for i in range(n)]

    # Identity fit check: every lug must physically fit its own mating socket.
    tol_eps = _boundary_tol(tol)
    if bool(np.any(lug_d > sock_d + tol_eps)):
        raise StackableGuideCADError("verify_anti_rotation_key: LUG_EXCEEDS_OWN_SOCKET") from None

    # Size compatibility matrix: lug i physically enters socket j iff lug_d[i] <= sock_d[j] + eps.
    size_compat = lug_d[:, None] <= (sock_d[None, :] + tol_eps)
    key_delta = float(np.max(lug_d) - np.min(lug_d))
    # True size index key requires at least one lug physically blocked from entering at least one socket.
    has_size_key = bool(not np.all(size_compat))
    if has_size_key:
        blocked_counts = [int(np.sum(~size_compat[i])) for i in range(n)]
        key_idx: Optional[int] = max(range(n), key=lambda i: (blocked_counts[i], float(lug_d[i]), -i))
    else:
        key_idx = None
    key_sid = ids[key_idx] if key_idx is not None else None

    c0 = np.mean(pts, axis=0, dtype=np.float64)
    centroid = c0 + np.mean(pts - c0, axis=0, dtype=np.float64)
    e1, e2 = _orthonormal_plane_basis(axis_t)

    def _eval_transformed(pts_t: np.ndarray) -> Tuple[float, Optional[float], bool, bool, bool]:
        geom_mm = _min_max_assignment_with_shift_mm(pts_t, pts, e1, e2, axis, None, tol)
        size_mm = _min_max_assignment_with_shift_mm(pts_t, pts, e1, e2, axis, size_compat, tol)
        assert geom_mm is not None
        geom_blocks = geom_mm > tol + tol_eps
        size_blocks = (size_mm is None) or (size_mm > tol + tol_eps)
        # Physical block occurs if position OR diameter key prevents simultaneous seating.
        blocked = geom_blocks or size_blocks
        return geom_mm, size_mm, blocked, geom_blocks, size_blocks

    pts_180 = _rotate_2d_about_axis(pts, centroid, axis, 180.0)
    mm_180, size_mm_180, blk_180, geom_blk_180, size_blk_180 = _eval_transformed(pts_180)
    size_only_blocks_180 = (not geom_blk_180) and size_blk_180
    if key_idx is not None:
        other_fit = any(bool(size_compat[key_idx, j]) for j in range(n) if j != key_idx)
        size_key_blocks_180 = (not other_fit) or size_only_blocks_180 or (size_mm_180 is None) or (
            size_mm_180 > mm_180 + tol_eps
        )
    else:
        size_key_blocks_180 = False

    blocked_angles: List[float] = []
    unblocked_angles: List[float] = []
    checked_mod: List[float] = []
    for ang_raw in angles_arr:
        ang = float(ang_raw)
        ang_mod = ang % 360.0
        if ang_mod <= 1.0e-6 or ang_mod >= 360.0 - 1.0e-6:
            continue
        checked_mod.append(ang_mod)
        pts_rot = _rotate_2d_about_axis(pts, centroid, axis, ang)
        _, _, is_blk, _, _ = _eval_transformed(pts_rot)
        if is_blk:
            blocked_angles.append(_clean_zero(ang))
        else:
            unblocked_angles.append(_clean_zero(ang))

    # Exact SE(3)-invariant pairwise-aligned candidate rotation angles: catches arbitrary k-fold
    # symmetries (e.g., 72 deg regular pentagon, 45 deg octagon, 360/7 deg heptagon) that fixed
    # angle grids miss.
    rel = pts - centroid
    q_plane = rel - (rel @ axis)[:, None] * axis
    q_norms = np.linalg.norm(q_plane, axis=1)
    for i in range(n):
        if q_norms[i] <= 1.0e-9:
            continue
        for j in range(n):
            if i == j or not bool(size_compat[i, j]) or q_norms[j] <= 1.0e-9:
                continue
            cross_ax = float(np.cross(q_plane[i], q_plane[j]) @ axis)
            dot_ij = float(q_plane[i] @ q_plane[j])
            ang_ij = math.degrees(math.atan2(cross_ax, dot_ij)) % 360.0
            if ang_ij <= 1.0e-4 or ang_ij >= 360.0 - 1.0e-4:
                continue
            if any(min(abs(ang_ij - prev), 360.0 - abs(ang_ij - prev)) <= 1.0e-3 for prev in checked_mod):
                continue
            checked_mod.append(ang_ij)
            pts_rot = _rotate_2d_about_axis(pts, centroid, axis, ang_ij)
            _, _, is_blk, _, _ = _eval_transformed(pts_rot)
            if not is_blk:
                unblocked_angles.append(_clean_zero(round(ang_ij, 6)))

    # Exact SE(3)-invariant in-plane mirror-reflection normals (zero coordinate-grid dependence):
    # every symmetry reflection either swaps a pair (i, j) (normal || q_j - q_i) or fixes socket i
    # (normal || axis x q_i).
    mirror_normals: List[np.ndarray] = []
    for i in range(n):
        if q_norms[i] > 1.0e-9:
            n_perp = np.cross(axis, q_plane[i])
            np_len = float(np.linalg.norm(n_perp))
            if np_len > 1.0e-9:
                mirror_normals.append(n_perp / np_len)
        for j in range(i + 1, n):
            v_diff = q_plane[j] - q_plane[i]
            vd_len = float(np.linalg.norm(v_diff))
            if vd_len > 1.0e-9:
                mirror_normals.append(v_diff / vd_len)

    best_mirror_mm = float("inf")
    best_mirror_blocked = True
    for n_ref in mirror_normals:
        pts_mir = _mirror_in_plane(pts, centroid, n_ref)
        mir_mm, _, mir_blk, _, _ = _eval_transformed(pts_mir)
        if mir_mm < best_mirror_mm:
            best_mirror_mm = mir_mm
        if not mir_blk:
            best_mirror_blocked = False
    if best_mirror_mm == float("inf"):
        best_mirror_mm = 0.0
        best_mirror_blocked = False

    verified = blk_180 and (len(unblocked_angles) == 0) and best_mirror_blocked
    return AntiRotationKeyProof(
        n_interlocks=n,
        has_size_index_key=has_size_key,
        key_socket_id=key_sid,
        key_diameter_delta_mm=_clean_zero(key_delta),
        tolerance_mm=tol,
        rotation_180_min_max_mismatch_mm=_clean_zero(mm_180),
        rotation_180_size_key_mismatch_mm=(None if size_mm_180 is None else _clean_zero(size_mm_180)),
        rotation_180_blocked=blk_180,
        geometry_blocks_180=geom_blk_180,
        size_key_blocks_180=size_key_blocks_180,
        blocked_rotation_angles_deg=tuple(blocked_angles),
        unblocked_rotation_angles_deg=tuple(unblocked_angles),
        mirror_min_max_mismatch_mm=_clean_zero(best_mirror_mm),
        mirror_reflection_blocked=best_mirror_blocked,
        anti_rotation_verified=verified,
    )


# =============================================================================
# 1. Fixation Anchor-Pin Placement Planner
# =============================================================================


@dataclass
class _PinCandidate:
    u: float
    apical_offset_mm: float
    bone_entry: np.ndarray
    entry_point: np.ndarray
    tip_point: np.ndarray
    axis_inward: np.ndarray
    total_len: float
    pin_radius: float
    min_implant_clr: Optional[float]
    min_hazard_clr: Optional[float]
    min_safety_margin: float


def _score_pin_subset(
    chosen: Sequence[_PinCandidate],
    occlusal_unit: Vec3,
    *,
    min_inter_pin_entry_spacing: float,
) -> float:
    entries = [_to_vec3_tuple(c.bone_entry) for c in chosen]
    span, min_pair, area = _planar_span_and_area(entries, occlusal_unit)
    mean_u_err = abs(math.fsum(c.u for c in chosen) / float(len(chosen)) - 0.5)
    min_margin = min(c.min_safety_margin for c in chosen)
    capped_margin = min(max(0.0, min_margin), 3.0)
    apical_pen = math.fsum(abs(c.apical_offset_mm) for c in chosen)
    spacing_term = min_pair if min_pair >= min_inter_pin_entry_spacing else min_pair * 0.25
    return area + 4.0 * spacing_term + 2.0 * span + 1.5 * capped_margin - 5.0 * mean_u_err - 0.5 * apical_pen


def _select_diverse_pool(
    candidates: Sequence[_PinCandidate],
    max_pool: int,
) -> List[_PinCandidate]:
    """Deterministically retain every contiguous feasible corridor's extremes and best-margin anchor."""
    if len(candidates) <= max_pool:
        return list(candidates)
    # Sort strictly by SE(3)-invariant (apical_offset_mm, u).
    ordered = sorted(candidates, key=lambda c: (abs(c.apical_offset_mm), c.apical_offset_mm, c.u))
    picked: List[_PinCandidate] = []
    used_idx: Set[int] = set()

    # Group contiguous corridors per apical offset.
    by_off: Dict[float, List[Tuple[int, _PinCandidate]]] = {}
    for idx, cand in enumerate(ordered):
        by_off.setdefault(cand.apical_offset_mm, []).append((idx, cand))

    for off_key in sorted(by_off.keys(), key=lambda v: (abs(v), v)):
        group = sorted(by_off[off_key], key=lambda item: item[1].u)
        corridors: List[List[Tuple[int, _PinCandidate]]] = [[group[0]]]
        for item in group[1:]:
            if item[1].u - corridors[-1][-1][1].u <= 0.045:
                corridors[-1].append(item)
            else:
                corridors.append([item])
        for corr in corridors:
            best_item = max(corr, key=lambda it: (it[1].min_safety_margin, -abs(it[1].u - 0.5), -it[1].u))
            for pick in (corr[0], corr[-1], best_item):
                if pick[0] not in used_idx and len(picked) < max_pool:
                    used_idx.add(pick[0])
                    picked.append(pick[1])

    # Fill remaining slots maximizing arc-length coverage across all candidates.
    remaining = [(i, c) for i, c in enumerate(ordered) if i not in used_idx]
    while len(picked) < max_pool and remaining:
        best_pos = 0
        best_key = (-1.0, -1.0, -1.0)
        for pos, (_, cand) in enumerate(remaining):
            min_du = min(abs(cand.u - p.u) + 0.02 * abs(cand.apical_offset_mm - p.apical_offset_mm) for p in picked)
            key = (min_du, cand.min_safety_margin, -abs(cand.u - 0.5))
            if key > best_key:
                best_key = key
                best_pos = pos
        idx_sel, cand_sel = remaining.pop(best_pos)
        used_idx.add(idx_sel)
        picked.append(cand_sel)

    return sorted(picked, key=lambda c: (c.u, c.apical_offset_mm))


def _greedy_compatible_subset(
    candidates: Sequence[_PinCandidate],
    k: int,
    compat_fn: Any,
    occlusal_unit: Vec3,
    min_entry_spacing: float,
) -> List[_PinCandidate]:
    """Deterministic SE(3)-invariant greedy selection maximizing stabilization span."""
    if not candidates:
        return []
    n = len(candidates)
    # Seed with the farthest mutually compatible pair (breaking ties by safety margin and arch symmetry).
    best_pair: Optional[Tuple[int, int]] = None
    best_pair_key = (-1.0, -1.0, -1.0, 0.0)
    w = np.asarray(occlusal_unit, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if not compat_fn(candidates[i], candidates[j]):
                continue
            d_perp = float(np.linalg.norm(np.cross(candidates[j].bone_entry - candidates[i].bone_entry, w)))
            margin = min(candidates[i].min_safety_margin, candidates[j].min_safety_margin)
            sym = -abs(0.5 * (candidates[i].u + candidates[j].u) - 0.5)
            key = (d_perp, min(margin, 3.0), sym, -candidates[i].u)
            if key > best_pair_key:
                best_pair_key = key
                best_pair = (i, j)
    if best_pair is None:
        return [max(candidates, key=lambda c: (c.min_safety_margin, -abs(c.u - 0.5), -c.u))]

    chosen_idx = [best_pair[0], best_pair[1]]
    while len(chosen_idx) < k:
        best_next: Optional[int] = None
        best_score = -float("inf")
        for i in range(n):
            if i in chosen_idx:
                continue
            if all(compat_fn(candidates[i], candidates[j]) for j in chosen_idx):
                sc = _score_pin_subset(
                    [candidates[m] for m in chosen_idx] + [candidates[i]],
                    occlusal_unit,
                    min_inter_pin_entry_spacing=min_entry_spacing,
                )
                if sc > best_score:
                    best_score = sc
                    best_next = i
        if best_next is None:
            break
        chosen_idx.append(best_next)

    # Deterministic 1-opt coordinate swap polish when k pins were obtained.
    if len(chosen_idx) == k:
        cur_score = _score_pin_subset(
            [candidates[m] for m in chosen_idx],
            occlusal_unit,
            min_inter_pin_entry_spacing=min_entry_spacing,
        )
        for _ in range(3):
            improved = False
            for slot in range(k):
                others = [chosen_idx[m] for m in range(k) if m != slot]
                for i in range(n):
                    if i in chosen_idx:
                        continue
                    if not all(compat_fn(candidates[i], candidates[j]) for j in others):
                        continue
                    trial = [candidates[m] for m in others] + [candidates[i]]
                    sc = _score_pin_subset(trial, occlusal_unit, min_inter_pin_entry_spacing=min_entry_spacing)
                    if sc > cur_score + 1.0e-9:
                        chosen_idx[slot] = i
                        cur_score = sc
                        improved = True
                        break
            if not improved:
                break

    return [candidates[m] for m in chosen_idx]


def plan_fixation_anchor_pins(
    arch_centerline_lps: Any,
    buccal_normals_lps: Any,
    occlusal_normal_lps: Any,
    planned_implants: Sequence[Any],
    hazard_points_lps: Any = (),
    *,
    requested_pin_count: int = 3,
    pin_diameter_mm: float = 2.0,
    pin_length_mm: float = 10.0,
    buccal_surface_offset_mm: float = 0.0,
    sleeve_to_bone_offset_mm: float = 2.0,
    drill_tip_overextend_mm: float = 0.0,
    min_implant_clearance_mm: float = 2.0,
    min_hazard_clearance_mm: float = 2.0,
    min_inter_pin_clearance_mm: float = 3.0,
    min_inter_pin_entry_spacing_mm: Optional[float] = None,
    min_tripod_span_mm: float = 10.0,
    min_tripod_area_mm2: float = 0.0,
    hazard_radii_mm: Any = 0.0,
    hazard_polylines: Sequence[Any] = (),
    candidate_apical_offsets_mm: Sequence[float] = (0.0,),
    n_arch_samples: int = 61,
    case_id: str = "PIN-PLAN",
) -> FixationPinPlanResult:
    """Automatically propose ``>= 3`` well-distributed buccal fixation anchor-pin trajectories
    in ``CBCT_LPS`` (mm), maximizing tripod/quadrilateral stabilization span while enforcing
    exact 3D cylinder-to-cylinder clearance to every planned implant and every anatomical hazard.

    Fails closed (``status="INFEASIBLE"``, ``feasible=False``, ``pins=()``) whenever fewer than
    3 collision-free pins can be placed or tripod stabilization constraints cannot be satisfied.
    """
    clean_case_id = _guard_id(case_id, "case_id")
    req_k = _coerce_int(requested_pin_count, "requested_pin_count", min_val=3, max_val=_MAX_REQUESTED_PINS)
    pin_d = _coerce_float(pin_diameter_mm, "pin_diameter_mm", positive=True, max_abs=20.0)
    pin_l = _coerce_float(pin_length_mm, "pin_length_mm", positive=True, max_abs=60.0)
    buc_off = _coerce_float(buccal_surface_offset_mm, "buccal_surface_offset_mm", non_negative=True, max_abs=30.0)
    slv_off = _coerce_float(sleeve_to_bone_offset_mm, "sleeve_to_bone_offset_mm", non_negative=True, max_abs=30.0)
    tip_over = _coerce_float(drill_tip_overextend_mm, "drill_tip_overextend_mm", non_negative=True, max_abs=20.0)
    req_imp_clr = _coerce_float(min_implant_clearance_mm, "min_implant_clearance_mm", non_negative=True, max_abs=50.0)
    req_haz_clr = _coerce_float(min_hazard_clearance_mm, "min_hazard_clearance_mm", non_negative=True, max_abs=50.0)
    req_pin_clr = _coerce_float(min_inter_pin_clearance_mm, "min_inter_pin_clearance_mm", non_negative=True, max_abs=50.0)
    if min_inter_pin_entry_spacing_mm is None:
        req_entry_spacing = max(req_pin_clr + pin_d, 5.0)
    else:
        req_entry_spacing = _coerce_float(
            min_inter_pin_entry_spacing_mm, "min_inter_pin_entry_spacing_mm", non_negative=True, max_abs=100.0
        )
    req_span = _coerce_float(min_tripod_span_mm, "min_tripod_span_mm", non_negative=True, max_abs=200.0)
    req_area = _coerce_float(min_tripod_area_mm2, "min_tripod_area_mm2", non_negative=True, max_abs=10000.0)
    n_samples = _coerce_int(n_arch_samples, "n_arch_samples", min_val=9, max_val=241)

    if type(candidate_apical_offsets_mm) not in (tuple, list) or len(candidate_apical_offsets_mm) == 0:
        raise StackableGuideCADError("candidate_apical_offsets_mm: EMPTY_OR_INVALID") from None
    apical_offsets = tuple(
        _coerce_float(x, f"candidate_apical_offsets_mm[{i}]", max_abs=50.0)
        for i, x in enumerate(candidate_apical_offsets_mm)
    )

    arch_pts = _coerce_points_nx3(arch_centerline_lps, "arch_centerline_lps", min_rows=3, max_rows=_MAX_ARCH_POINTS)
    buccal_raw = _coerce_points_nx3(buccal_normals_lps, "buccal_normals_lps", min_rows=3, max_rows=_MAX_ARCH_POINTS)
    occ_unit = _safe_unit_vec3(_coerce_vec3(occlusal_normal_lps, "occlusal_normal_lps"), "occlusal_normal_lps")
    arch = _ArchCurve(arch_pts, buccal_raw, occ_unit)

    implants = _coerce_implants(planned_implants)
    imp_cyls = [
        (
            np.asarray(imp.platform_lps, dtype=np.float64),
            np.asarray(imp.axis_lps, dtype=np.float64),
            imp.length_mm,
            imp.radius_mm,
        )
        for imp in implants
    ]

    haz_pts = _coerce_points_nx3(hazard_points_lps, "hazard_points_lps", min_rows=0, max_rows=_MAX_HAZARD_POINTS)
    haz_radii = _coerce_radii_1d(hazard_radii_mm, int(haz_pts.shape[0]), "hazard_radii_mm")
    haz_polys = _coerce_hazard_polylines(hazard_polylines)
    poly_arrays = [
        (np.asarray(hp.points_lps, dtype=np.float64), float(hp.safety_radius_mm))
        for hp in haz_polys
    ]
    has_hazards = (len(haz_pts) > 0) or (len(poly_arrays) > 0)

    # Build deterministic SE(3)-invariant candidate stations u in [0.02, 0.98], enriched with
    # exact midline (0.5) and midpoints between consecutive projected implants.
    u_set: List[float] = [0.02 + 0.96 * (i / float(n_samples - 1)) for i in range(n_samples)]
    u_set.append(0.5)
    if len(implants) >= 2:
        imp_us = sorted(arch.project_point_to_u(np.asarray(imp.platform_lps, dtype=np.float64)) for imp in implants)
        for a_u, b_u in zip(imp_us, imp_us[1:]):
            u_set.append(0.5 * (a_u + b_u))
        if imp_us[0] > 0.04:
            u_set.append(0.5 * imp_us[0])
        if imp_us[-1] < 0.96:
            u_set.append(0.5 * (imp_us[-1] + 1.0))

    u_set.sort()
    u_unique: List[float] = [u_set[0]]
    for u_val in u_set[1:]:
        if u_val - u_unique[-1] > 1.0e-4:
            u_unique.append(u_val)

    pin_radius = pin_d / 2.0
    total_pin_len = slv_off + pin_l + tip_over
    occ_vec = np.asarray(occ_unit, dtype=np.float64)

    n_evaluated = 0
    blocked_by_implant = 0
    blocked_by_hazard = 0
    feasible_cands: List[_PinCandidate] = []

    for ap_off in apical_offsets:
        for u_val in u_unique:
            n_evaluated += 1
            c_pt, b_hat = arch.sample(u_val)
            bone_entry = c_pt + buc_off * b_hat - ap_off * occ_vec
            entry_pt = bone_entry + slv_off * b_hat
            u_inward = -b_hat
            tip_pt = entry_pt + total_pin_len * u_inward

            # Check exact 3D cylinder-to-cylinder clearance against EVERY planned implant.
            min_imp_clr: Optional[float] = None
            imp_ok = True
            for p_imp, a_imp, l_imp, r_imp in imp_cyls:
                d_clr = _cyl_pair_dist_fast(entry_pt, u_inward, total_pin_len, pin_radius, p_imp, a_imp, l_imp, r_imp)
                if min_imp_clr is None or d_clr < min_imp_clr:
                    min_imp_clr = d_clr
                if not _clearance_passes(d_clr, req_imp_clr):
                    imp_ok = False
                    break
            if not imp_ok:
                blocked_by_implant += 1
                continue

            # Check exact 3D clearance against EVERY hazard point and polyline.
            min_haz_clr: Optional[float] = None
            haz_ok = True
            for hi in range(len(haz_pts)):
                raw_sd = _cylinder_signed_distance_local(haz_pts[hi] - entry_pt, u_inward, total_pin_len, pin_radius) - float(haz_radii[hi])
                d_h = 0.0 if raw_sd <= _CONTACT_TOL_MM else _clean_zero(raw_sd)
                if min_haz_clr is None or d_h < min_haz_clr:
                    min_haz_clr = d_h
                if not _clearance_passes(raw_sd, req_haz_clr):
                    haz_ok = False
                    break
            if haz_ok:
                for poly_arr, srad in poly_arrays:
                    for m in range(len(poly_arr) - 1):
                        d_seg = _cyl_seg_dist_fast(
                            entry_pt, u_inward, total_pin_len, pin_radius, poly_arr[m], poly_arr[m + 1], srad
                        )
                        if min_haz_clr is None or d_seg < min_haz_clr:
                            min_haz_clr = d_seg
                        if not _clearance_passes(d_seg, req_haz_clr):
                            haz_ok = False
                            break
                    if not haz_ok:
                        break
            if not haz_ok:
                blocked_by_hazard += 1
                continue

            margins: List[float] = []
            if min_imp_clr is not None:
                margins.append(min_imp_clr - req_imp_clr)
            if min_haz_clr is not None:
                margins.append(min_haz_clr - req_haz_clr)
            min_margin = min(margins) if margins else 3.0

            feasible_cands.append(
                _PinCandidate(
                    u=u_val,
                    apical_offset_mm=ap_off,
                    bone_entry=bone_entry,
                    entry_point=entry_pt,
                    tip_point=tip_pt,
                    axis_inward=u_inward,
                    total_len=total_pin_len,
                    pin_radius=pin_radius,
                    min_implant_clr=(None if min_imp_clr is None else _clean_zero(min_imp_clr)),
                    min_hazard_clr=(None if min_haz_clr is None else _clean_zero(min_haz_clr)),
                    min_safety_margin=_clean_zero(min_margin),
                )
            )

    def _infeasible_result(reasons: List[str]) -> FixationPinPlanResult:
        ordered_reasons = tuple(r for r in FIXATION_PIN_PLAN_FAILURE_REASONS if r in set(reasons))
        return FixationPinPlanResult(
            case_id=clean_case_id,
            status="INFEASIBLE",
            feasible=False,
            requested_pin_count=req_k,
            n_pins=0,
            pins=(),
            min_implant_clearance_mm=None,
            min_hazard_clearance_mm=None,
            min_inter_pin_clearance_mm=None,
            tripod_span_mm=None,
            tripod_area_mm2=None,
            required_implant_clearance_mm=req_imp_clr,
            required_hazard_clearance_mm=req_haz_clr,
            required_inter_pin_clearance_mm=req_pin_clr,
            n_candidates_evaluated=n_evaluated,
            n_candidates_feasible=len(feasible_cands),
            failure_reasons=ordered_reasons,
            warnings=(),
        )

    if len(feasible_cands) < 3:
        fail_reasons = ["INFEASIBLE", "INSUFFICIENT_CORRIDOR_SPACE"]
        if blocked_by_implant > 0:
            fail_reasons.append("IMPLANT_CLEARANCE_BLOCKED")
        if blocked_by_hazard > 0:
            fail_reasons.append("HAZARD_CLEARANCE_BLOCKED")
        return _infeasible_result(fail_reasons)

    # Compatibility cache for mutual inter-pin clearance & bone-entry spacing.
    pair_cache: Dict[Tuple[int, int], bool] = {}
    cand_id = {id(c): idx for idx, c in enumerate(feasible_cands)}

    def _compat(a: _PinCandidate, b: _PinCandidate) -> bool:
        ia, ib = cand_id[id(a)], cand_id[id(b)]
        if ia == ib:
            return False
        key = (ia, ib) if ia < ib else (ib, ia)
        hit = pair_cache.get(key)
        if hit is not None:
            return hit
        entry_dist = float(np.linalg.norm(b.bone_entry - a.bone_entry))
        if entry_dist < req_entry_spacing - _boundary_tol(req_entry_spacing):
            pair_cache[key] = False
            return False
        d_pair = _cyl_pair_dist_fast(
            a.entry_point, a.axis_inward, a.total_len, a.pin_radius,
            b.entry_point, b.axis_inward, b.total_len, b.pin_radius,
        )
        ok = _clearance_passes(d_pair, req_pin_clr)
        pair_cache[key] = ok
        return ok

    # Try target pin count req_k first, stepping down cleanly only to >= 3 if needed.
    chosen: List[_PinCandidate] = []
    warnings: List[str] = []
    for target_k in range(min(req_k, len(feasible_cands)), 2, -1):
        best_subset: Optional[List[_PinCandidate]] = None
        best_score = -float("inf")
        if target_k == 3:
            pool = _select_diverse_pool(feasible_cands, 24)
            m = len(pool)
            for i in range(m):
                for j in range(i + 1, m):
                    if not _compat(pool[i], pool[j]):
                        continue
                    for l_idx in range(j + 1, m):
                        if not (_compat(pool[i], pool[l_idx]) and _compat(pool[j], pool[l_idx])):
                            continue
                        sub = [pool[i], pool[j], pool[l_idx]]
                        sc = _score_pin_subset(sub, occ_unit, min_inter_pin_entry_spacing=req_entry_spacing)
                        if sc > best_score:
                            best_score = sc
                            best_subset = sub
        elif target_k == 4:
            pool = _select_diverse_pool(feasible_cands, 18)
            m = len(pool)
            for i in range(m):
                for j in range(i + 1, m):
                    if not _compat(pool[i], pool[j]):
                        continue
                    for l_idx in range(j + 1, m):
                        if not (_compat(pool[i], pool[l_idx]) and _compat(pool[j], pool[l_idx])):
                            continue
                        for q_idx in range(l_idx + 1, m):
                            if not (
                                _compat(pool[i], pool[q_idx])
                                and _compat(pool[j], pool[q_idx])
                                and _compat(pool[l_idx], pool[q_idx])
                            ):
                                continue
                            sub = [pool[i], pool[j], pool[l_idx], pool[q_idx]]
                            sc = _score_pin_subset(sub, occ_unit, min_inter_pin_entry_spacing=req_entry_spacing)
                            if sc > best_score:
                                best_score = sc
                                best_subset = sub

        # Fallback full-pool greedy pass ensures pruning never drops a valid clique.
        greedy_sub = _greedy_compatible_subset(feasible_cands, target_k, _compat, occ_unit, req_entry_spacing)
        if len(greedy_sub) == target_k:
            sc_g = _score_pin_subset(greedy_sub, occ_unit, min_inter_pin_entry_spacing=req_entry_spacing)
            if best_subset is None or sc_g > best_score:
                best_subset = greedy_sub

        if best_subset is not None and len(best_subset) == target_k:
            chosen = sorted(best_subset, key=lambda c: (c.u, c.apical_offset_mm))
            break

    if len(chosen) < 3:
        fail_reasons = ["INFEASIBLE", "INTER_PIN_SPACING_BLOCKED"]
        if blocked_by_implant > 0:
            fail_reasons.append("IMPLANT_CLEARANCE_BLOCKED")
        if blocked_by_hazard > 0:
            fail_reasons.append("HAZARD_CLEARANCE_BLOCKED")
        return _infeasible_result(fail_reasons)

    if len(chosen) < req_k:
        warnings.append("REQUESTED_PIN_COUNT_REDUCED")

    # Compute exact final tripod/quadrilateral metrics and enforce span/area bounds.
    entries = [_to_vec3_tuple(c.bone_entry) for c in chosen]
    span_mm, _, area_mm2 = _planar_span_and_area(entries, occ_unit)

    min_pair_clr = float("inf")
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            d_ij = _cyl_pair_dist_fast(
                chosen[i].entry_point, chosen[i].axis_inward, chosen[i].total_len, chosen[i].pin_radius,
                chosen[j].entry_point, chosen[j].axis_inward, chosen[j].total_len, chosen[j].pin_radius,
            )
            if d_ij < min_pair_clr:
                min_pair_clr = d_ij

    span_area_fails: List[str] = []
    if span_mm < req_span - _boundary_tol(req_span):
        span_area_fails.append("TRIPOD_SPAN_INSUFFICIENT")
    if area_mm2 < req_area - _boundary_tol(req_area):
        span_area_fails.append("TRIPOD_AREA_INSUFFICIENT")
    if span_area_fails:
        return _infeasible_result(["INFEASIBLE"] + span_area_fails)

    if area_mm2 <= 1.0e-6:
        warnings.append("COLLINEAR_PIN_TRIPOD")

    planned_pins = tuple(
        PlannedFixationPin(
            pin_id=f"PIN-{idx + 1}",
            station_label=_station_label_from_u(cand.u),
            station_u=_clean_zero(cand.u),
            apical_offset_mm=_clean_zero(cand.apical_offset_mm),
            bone_entry_lps=_to_vec3_tuple(cand.bone_entry),
            entry_point_lps=_to_vec3_tuple(cand.entry_point),
            tip_point_lps=_to_vec3_tuple(cand.tip_point),
            axis_entry_to_tip_lps=_to_vec3_tuple(cand.axis_inward),
            pin_diameter_mm=pin_d,
            pin_length_mm=pin_l,
            sleeve_to_bone_offset_mm=slv_off,
            drill_tip_overextend_mm=tip_over,
            min_implant_clearance_mm=cand.min_implant_clr,
            min_hazard_clearance_mm=cand.min_hazard_clr,
        )
        for idx, cand in enumerate(chosen)
    )

    min_imp_all: Optional[float] = None
    if implants:
        min_imp_all = _clean_zero(
            min(p.min_implant_clearance_mm for p in planned_pins if p.min_implant_clearance_mm is not None)
        )
    min_haz_all: Optional[float] = None
    if has_hazards:
        min_haz_all = _clean_zero(
            min(p.min_hazard_clearance_mm for p in planned_pins if p.min_hazard_clearance_mm is not None)
        )

    return FixationPinPlanResult(
        case_id=clean_case_id,
        status="FEASIBLE",
        feasible=True,
        requested_pin_count=req_k,
        n_pins=len(planned_pins),
        pins=planned_pins,
        min_implant_clearance_mm=min_imp_all,
        min_hazard_clearance_mm=min_haz_all,
        min_inter_pin_clearance_mm=_clean_zero(min_pair_clr),
        tripod_span_mm=span_mm,
        tripod_area_mm2=area_mm2,
        required_implant_clearance_mm=req_imp_clr,
        required_hazard_clearance_mm=req_haz_clr,
        required_inter_pin_clearance_mm=req_pin_clr,
        n_candidates_evaluated=n_evaluated,
        n_candidates_feasible=len(feasible_cands),
        failure_reasons=(),
        warnings=tuple(warnings),
    )


# =============================================================================
# 2. Multi-Tier Stackable Guide Assembly CAD Engine
# =============================================================================


def _asymmetric_interlock_us(count: int) -> Tuple[float, ...]:
    """Return strongly asymmetric, non-centrosymmetric normalized arc stations ``u in (0, 1)``."""
    if count == 3:
        return (0.14, 0.40, 0.86)
    if count == 4:
        return (0.12, 0.36, 0.69, 0.88)
    # Deterministic asymmetric progression for 5..8 interlocks (avoids uniform 1/k spacing).
    raw = [0.10 + 0.80 * ((i / float(count - 1)) ** 1.18) for i in range(count)]
    return tuple(round(v, 4) for v in raw)


def _sleeve_cylinders_for_clearance(sleeve: ImplantGuideSleeveSpec) -> List[Tuple[np.ndarray, np.ndarray, float, float]]:
    """Return (origin, coronal_up_unit, height, radius) solid cylinders for body + optional lip."""
    bot = np.asarray(sleeve.bottom_center_lps, dtype=np.float64)
    up = -np.asarray(sleeve.axis_lps, dtype=np.float64)
    cyls = [(bot, up, sleeve.height_mm, sleeve.outer_diameter_mm / 2.0)]
    if sleeve.lip_diameter_mm is not None and sleeve.lip_height_mm > 0.0:
        top = np.asarray(sleeve.top_center_lps, dtype=np.float64)
        cyls.append((top, up, sleeve.lip_height_mm, sleeve.lip_diameter_mm / 2.0))
    return cyls


def _build_band_polylines(
    arch: _ArchCurve,
    elev_s: float,
    ref_origin: np.ndarray,
    seat_vec: np.ndarray,
    inner_offset_mm: float,
    outer_offset_mm: float,
    n_pts: int = 25,
) -> Tuple[Tuple[Vec3, ...], Tuple[Vec3, ...]]:
    inner: List[Vec3] = []
    outer: List[Vec3] = []
    for i in range(n_pts):
        u = i / float(n_pts - 1)
        pt, b_hat = arch.sample(u)
        cur_s = float((pt - ref_origin) @ seat_vec)
        base_pt = pt + (elev_s - cur_s) * seat_vec
        b_plane = b_hat - float(b_hat @ seat_vec) * seat_vec
        if float(np.linalg.norm(b_plane)) <= 1.0e-6:
            raise StackableGuideCADError("seating_axis_lps: BUCCAL_NORMAL_COLLINEAR_WITH_SEATING_AXIS") from None
        b_plane = b_plane / float(np.linalg.norm(b_plane))
        inner.append(_to_vec3_tuple(base_pt - inner_offset_mm * b_plane))
        outer.append(_to_vec3_tuple(base_pt + outer_offset_mm * b_plane))
    return tuple(inner), tuple(outer)


def _sanitize_and_validate_caller_pin_plan(
    pin_plan: FixationPinPlanResult,
    arch: _ArchCurve,
    implants: Sequence[ImplantSolidSpec],
    haz_pts: np.ndarray,
    haz_radii: np.ndarray,
    haz_polys: Sequence[VitalPolylineObstacleSpec],
    occ_unit: Vec3,
    cfg: StackableGuideDesignConfig,
    *,
    req_imp_clr: float,
    req_haz_clr: float,
    req_pin_clr: float,
    req_span_mm: float,
) -> Tuple[FixationPinPlanResult, bool, Tuple[str, ...]]:
    """Strictly validate ALL metadata, return an immutable pure-tuple snapshot with freshly
    recomputed clearances/span/area, and verify safety clearances plus arch attachment.

    Raises ``StackableGuideCADError`` on forged/malformed/PHI/provenance fields; returns
    ``(sanitized_snapshot, feasible_and_safe, extra_warnings)``.
    """
    if type(pin_plan) is not FixationPinPlanResult:
        raise StackableGuideCADError("fixation_pin_plan: INVALID_RESULT_TYPE") from None
    clean_case_id = _guard_id(pin_plan.case_id, "fixation_pin_plan.case_id")

    if type(pin_plan.status) is not str or pin_plan.status not in ("FEASIBLE", "INFEASIBLE"):
        raise StackableGuideCADError("fixation_pin_plan.status: INVALID_STATUS") from None
    is_feasible = _coerce_bool(pin_plan.feasible, "fixation_pin_plan.feasible")
    if is_feasible != (pin_plan.status == "FEASIBLE"):
        raise StackableGuideCADError("fixation_pin_plan.status: INCONSISTENT_WITH_FEASIBLE") from None

    # Validate governance & provenance flags strictly before either return path.
    if type(pin_plan.frame) is not str or pin_plan.frame != "CBCT_LPS":
        raise StackableGuideCADError("fixation_pin_plan.frame: MUST_BE_CBCT_LPS") from None
    if type(pin_plan.units) is not str or pin_plan.units != "mm":
        raise StackableGuideCADError("fixation_pin_plan.units: MUST_BE_MM") from None
    if type(pin_plan.evidence_tier) is not str or pin_plan.evidence_tier != "ESTIMATED":
        raise StackableGuideCADError("fixation_pin_plan.evidence_tier: MUST_BE_ESTIMATED") from None
    if type(pin_plan.review_mode) is not str or pin_plan.review_mode != "draft_ai":
        raise StackableGuideCADError("fixation_pin_plan.review_mode: MUST_BE_DRAFT_AI") from None
    for flag_name in (
        "draft_ai",
        "clinician_approval_required",
        "requires_doctor_confirmation",
        "not_for_clinical_use",
        "phi_free",
    ):
        if _coerce_bool(getattr(pin_plan, flag_name), f"fixation_pin_plan.{flag_name}") is not True:
            raise StackableGuideCADError(f"fixation_pin_plan.{flag_name}: MUST_BE_TRUE") from None

    req_k = _coerce_int(pin_plan.requested_pin_count, "fixation_pin_plan.requested_pin_count", min_val=3, max_val=_MAX_REQUESTED_PINS)
    n_pins = _coerce_int(pin_plan.n_pins, "fixation_pin_plan.n_pins", min_val=0, max_val=_MAX_REQUESTED_PINS)
    if type(pin_plan.pins) is not tuple or len(pin_plan.pins) != n_pins:
        raise StackableGuideCADError("fixation_pin_plan.pins: COUNT_MISMATCH") from None
    n_eval = _coerce_int(pin_plan.n_candidates_evaluated, "fixation_pin_plan.n_candidates_evaluated", min_val=0, max_val=1_000_000)
    n_cand_feas = _coerce_int(pin_plan.n_candidates_feasible, "fixation_pin_plan.n_candidates_feasible", min_val=0, max_val=n_eval)

    try:
        clean_failures = _validate_closed_failure_reasons(
            pin_plan.failure_reasons, _FIXATION_PIN_PLAN_FAILURE_SET, field_name="fixation_pin_plan.failure_reasons"
        )
        clean_warnings = _validate_closed_failure_reasons(
            pin_plan.warnings, _FIXATION_PIN_PLAN_WARNING_SET, field_name="fixation_pin_plan.warnings"
        )
    except PhiF06GuardError as exc:
        raise StackableGuideCADError(str(exc)) from None

    if is_feasible:
        if n_pins < 3 or n_pins > req_k or n_cand_feas < n_pins:
            raise StackableGuideCADError("fixation_pin_plan: INVALID_FEASIBLE_COUNTS") from None
        if clean_failures:
            raise StackableGuideCADError("fixation_pin_plan.failure_reasons: MUST_BE_EMPTY_WHEN_FEASIBLE") from None
    else:
        if n_pins != 0 or not clean_failures:
            raise StackableGuideCADError("fixation_pin_plan: INVALID_INFEASIBLE_STATE") from None
    if "REQUESTED_PIN_COUNT_REDUCED" in clean_warnings and ((not is_feasible) or n_pins >= req_k):
        raise StackableGuideCADError("fixation_pin_plan.warnings: INCONSISTENT_PIN_COUNT_WARNING") from None

    # Type-validate caller threshold & measurement fields before discarding/recomputing measurements.
    for fld in ("required_implant_clearance_mm", "required_hazard_clearance_mm", "required_inter_pin_clearance_mm"):
        _coerce_float(getattr(pin_plan, fld), f"fixation_pin_plan.{fld}", non_negative=True, max_abs=500.0)
    for opt_fld, opt_max in (
        ("min_implant_clearance_mm", _MAX_LENGTH_MM),
        ("min_hazard_clearance_mm", _MAX_LENGTH_MM),
        ("min_inter_pin_clearance_mm", _MAX_LENGTH_MM),
        ("tripod_span_mm", _MAX_COORD_MM),
        ("tripod_area_mm2", _MAX_COORD_MM * _MAX_COORD_MM),
    ):
        opt_val = getattr(pin_plan, opt_fld)
        if opt_val is not None:
            _coerce_float(opt_val, f"fixation_pin_plan.{opt_fld}", non_negative=True, max_abs=opt_max)

    if not is_feasible:
        infeas_snap = FixationPinPlanResult(
            case_id=clean_case_id,
            status="INFEASIBLE",
            feasible=False,
            requested_pin_count=req_k,
            n_pins=0,
            pins=(),
            min_implant_clearance_mm=None,
            min_hazard_clearance_mm=None,
            min_inter_pin_clearance_mm=None,
            tripod_span_mm=None,
            tripod_area_mm2=None,
            required_implant_clearance_mm=req_imp_clr,
            required_hazard_clearance_mm=req_haz_clr,
            required_inter_pin_clearance_mm=req_pin_clr,
            n_candidates_evaluated=n_eval,
            n_candidates_feasible=n_cand_feas,
            failure_reasons=clean_failures,
            warnings=clean_warnings,
        )
        return infeas_snap, False, ()

    seen_ids: Set[str] = set()
    cyls: List[Tuple[np.ndarray, np.ndarray, float, float, Vec3]] = []
    pin_meta: List[Tuple[str, str, float, float, Vec3, Vec3, Vec3, Vec3, float, float, float, float]] = []
    occ_vec = np.asarray(occ_unit, dtype=np.float64)
    min_dir_cos = math.cos(math.radians(30.0))
    max_band_buccal_pre = max(
        cfg.base_wall_thickness_mm,
        cfg.buccal_surface_offset_mm + cfg.pin_sleeve_to_bone_offset_mm,
        cfg.interlock_max_buccal_offset_mm + cfg.interlock_socket_wall_mm,
    )
    arch_attached = True
    extra_warnings: List[str] = []

    for idx, p_item in enumerate(pin_plan.pins):
        if type(p_item) is not PlannedFixationPin:
            raise StackableGuideCADError(f"fixation_pin_plan.pins[{idx}]: INVALID_TYPE") from None
        pid = _guard_id(p_item.pin_id, f"fixation_pin_plan.pins[{idx}].pin_id")
        if pid in seen_ids:
            raise StackableGuideCADError("fixation_pin_plan.pins: DUPLICATE_PIN_ID") from None
        seen_ids.add(pid)
        slabel = _guard_id(p_item.station_label, f"fixation_pin_plan.pins[{idx}].station_label")
        stu = _coerce_float(p_item.station_u, f"pins[{idx}].station_u", non_negative=True, max_abs=1.0)
        ap_off = _coerce_float(p_item.apical_offset_mm, f"pins[{idx}].apical_offset_mm", max_abs=50.0)
        bone_e = np.asarray(_coerce_vec3(p_item.bone_entry_lps, f"pins[{idx}].bone_entry_lps"), dtype=np.float64)
        entry_p = np.asarray(_coerce_vec3(p_item.entry_point_lps, f"pins[{idx}].entry_point_lps"), dtype=np.float64)
        tip_p = np.asarray(_coerce_vec3(p_item.tip_point_lps, f"pins[{idx}].tip_point_lps"), dtype=np.float64)
        p_u_raw = _coerce_vec3(p_item.axis_entry_to_tip_lps, f"pins[{idx}].axis_entry_to_tip_lps")
        p_u = np.asarray(_safe_unit_vec3(p_u_raw, f"pins[{idx}].axis_entry_to_tip_lps"), dtype=np.float64)
        if abs(math.hypot(*p_u_raw) - 1.0) > 1.0e-6:
            raise StackableGuideCADError(f"pins[{idx}].axis_entry_to_tip_lps: NOT_UNIT_VECTOR") from None
        p_d = _coerce_float(p_item.pin_diameter_mm, f"pins[{idx}].pin_diameter_mm", positive=True, max_abs=20.0)
        p_len = _coerce_float(p_item.pin_length_mm, f"pins[{idx}].pin_length_mm", positive=True, max_abs=60.0)
        slv_off = _coerce_float(p_item.sleeve_to_bone_offset_mm, f"pins[{idx}].sleeve_to_bone_offset_mm", non_negative=True, max_abs=30.0)
        tip_over = _coerce_float(p_item.drill_tip_overextend_mm, f"pins[{idx}].drill_tip_overextend_mm", non_negative=True, max_abs=20.0)
        if p_item.min_implant_clearance_mm is not None:
            _coerce_float(p_item.min_implant_clearance_mm, f"pins[{idx}].min_implant_clearance_mm", non_negative=True, max_abs=_MAX_LENGTH_MM)
        if p_item.min_hazard_clearance_mm is not None:
            _coerce_float(p_item.min_hazard_clearance_mm, f"pins[{idx}].min_hazard_clearance_mm", non_negative=True, max_abs=_MAX_LENGTH_MM)

        total_l = slv_off + p_len + tip_over
        if float(np.linalg.norm(bone_e - (entry_p + slv_off * p_u))) > 1.0e-3:
            raise StackableGuideCADError(f"pins[{idx}].bone_entry_lps: INCONSISTENT_WITH_ENTRY_AND_OFFSET") from None
        if float(np.linalg.norm(tip_p - (entry_p + total_l * p_u))) > 1.0e-3:
            raise StackableGuideCADError(f"pins[{idx}].tip_point_lps: INCONSISTENT_WITH_ENTRY_AND_LENGTH") from None

        # Verify trajectory against its arch station, buccal direction, and arch envelope.
        c_u, b_u = arch.sample(stu)
        dz_u = float((bone_e - c_u) @ occ_vec)
        proj_pt, proj_b_hat, _, lat_excess, _, db = arch.project_point_detail(bone_e)
        p_slv_r = (p_d + 2.0 * cfg.pin_sleeve_clearance_mm + 2.0 * cfg.pin_sleeve_wall_mm) / 2.0
        station_drift = float(np.linalg.norm((proj_pt - c_u) - float((proj_pt - c_u) @ occ_vec) * occ_vec))
        if (
            abs(dz_u + ap_off) > 1.0e-2
            or lat_excess > p_slv_r + _boundary_tol(p_slv_r)
            or station_drift > max(3.0, p_slv_r) + _boundary_tol(max(3.0, p_slv_r))
            or db < -cfg.base_wall_thickness_mm - _boundary_tol(cfg.base_wall_thickness_mm)
            or db > max_band_buccal_pre + _boundary_tol(max_band_buccal_pre)
            or float(p_u @ (-proj_b_hat)) < min_dir_cos
            or float(p_u @ (-b_u)) < min_dir_cos
        ):
            arch_attached = False

        bone_t = _to_vec3_tuple(bone_e)
        entry_t = _to_vec3_tuple(entry_p)
        tip_t = _to_vec3_tuple(tip_p)
        pu_t = _to_vec3_tuple(p_u)
        cyls.append((entry_p, p_u, total_l, p_d / 2.0, bone_t))
        pin_meta.append((pid, slabel, stu, ap_off, bone_t, entry_t, tip_t, pu_t, p_d, p_len, slv_off, tip_over))

    has_hazards = (len(haz_pts) > 0) or (len(haz_polys) > 0)
    poly_arrays = [(np.asarray(hp.points_lps, dtype=np.float64), float(hp.safety_radius_mm)) for hp in haz_polys]

    # Recompute exact clearances against ACTUAL implants, hazards, and pins (discarding stale values).
    safe = arch_attached
    if not arch_attached:
        extra_warnings.append("PIN_DETACHED_FROM_ARCH_FOUNDATION")
    sanitized_pins: List[PlannedFixationPin] = []
    min_imp_all: Optional[float] = None
    min_haz_all: Optional[float] = None

    for (p_o, p_u, p_l, p_r, _), meta in zip(cyls, pin_meta):
        pin_min_imp: Optional[float] = None
        for imp in implants:
            d_pi = _cyl_pair_dist_fast(
                p_o, p_u, p_l, p_r,
                np.asarray(imp.platform_lps, dtype=np.float64),
                np.asarray(imp.axis_lps, dtype=np.float64),
                imp.length_mm,
                imp.radius_mm,
            )
            if pin_min_imp is None or d_pi < pin_min_imp:
                pin_min_imp = d_pi
            if not _clearance_passes(d_pi, req_imp_clr):
                safe = False
        if pin_min_imp is not None:
            pin_min_imp = _clean_zero(pin_min_imp)
            if min_imp_all is None or pin_min_imp < min_imp_all:
                min_imp_all = pin_min_imp

        pin_min_haz: Optional[float] = None
        for hi in range(len(haz_pts)):
            raw_sd = _cylinder_signed_distance_local(haz_pts[hi] - p_o, p_u, p_l, p_r) - float(haz_radii[hi])
            d_h = 0.0 if raw_sd <= _CONTACT_TOL_MM else _clean_zero(raw_sd)
            if pin_min_haz is None or d_h < pin_min_haz:
                pin_min_haz = d_h
            if not _clearance_passes(raw_sd, req_haz_clr):
                safe = False
        for poly_arr, srad in poly_arrays:
            for m in range(len(poly_arr) - 1):
                d_seg = _cyl_seg_dist_fast(p_o, p_u, p_l, p_r, poly_arr[m], poly_arr[m + 1], srad)
                if pin_min_haz is None or d_seg < pin_min_haz:
                    pin_min_haz = d_seg
                if not _clearance_passes(d_seg, req_haz_clr):
                    safe = False
        if pin_min_haz is not None:
            pin_min_haz = _clean_zero(pin_min_haz)
            if min_haz_all is None or pin_min_haz < min_haz_all:
                min_haz_all = pin_min_haz

        sanitized_pins.append(
            PlannedFixationPin(
                pin_id=meta[0],
                station_label=meta[1],
                station_u=meta[2],
                apical_offset_mm=meta[3],
                bone_entry_lps=meta[4],
                entry_point_lps=meta[5],
                tip_point_lps=meta[6],
                axis_entry_to_tip_lps=meta[7],
                pin_diameter_mm=meta[8],
                pin_length_mm=meta[9],
                sleeve_to_bone_offset_mm=meta[10],
                drill_tip_overextend_mm=meta[11],
                min_implant_clearance_mm=pin_min_imp,
                min_hazard_clearance_mm=(pin_min_haz if has_hazards else None),
            )
        )

    min_pair_clr = float("inf")
    for i in range(len(cyls)):
        pi_o, pi_u, pi_l, pi_r, _ = cyls[i]
        for j in range(i + 1, len(cyls)):
            pj_o, pj_u, pj_l, pj_r, _ = cyls[j]
            d_ij = _cyl_pair_dist_fast(pi_o, pi_u, pi_l, pi_r, pj_o, pj_u, pj_l, pj_r)
            if d_ij < min_pair_clr:
                min_pair_clr = d_ij
            if not _clearance_passes(d_ij, req_pin_clr):
                safe = False

    span_mm, _, area_mm2 = _planar_span_and_area([c[4] for c in cyls], occ_unit)
    if span_mm < req_span_mm - _boundary_tol(req_span_mm):
        safe = False
    if area_mm2 < cfg.min_anchor_tripod_area_mm2 - _boundary_tol(cfg.min_anchor_tripod_area_mm2):
        safe = False

    snapshot = FixationPinPlanResult(
        case_id=clean_case_id,
        status="FEASIBLE",
        feasible=True,
        requested_pin_count=req_k,
        n_pins=len(sanitized_pins),
        pins=tuple(sanitized_pins),
        min_implant_clearance_mm=min_imp_all,
        min_hazard_clearance_mm=(min_haz_all if has_hazards else None),
        min_inter_pin_clearance_mm=_clean_zero(min_pair_clr),
        tripod_span_mm=span_mm,
        tripod_area_mm2=area_mm2,
        required_implant_clearance_mm=req_imp_clr,
        required_hazard_clearance_mm=req_haz_clr,
        required_inter_pin_clearance_mm=req_pin_clr,
        n_candidates_evaluated=n_eval,
        n_candidates_feasible=n_cand_feas,
        failure_reasons=(),
        warnings=clean_warnings,
    )
    return snapshot, safe, tuple(extra_warnings)


def _select_tier4_occlusal_stops(
    arch: _ArchCurve,
    *,
    stop_count: int,
    stop_diameter_mm: float,
    stop_height_mm: float,
    nominal_buccal_offset_mm: float,
    lingual_reach_mm: float,
    buccal_reach_mm: float,
    s_datum: float,
    arch_ref: np.ndarray,
    seat_vec: np.ndarray,
    seat_unit: Vec3,
    implants: Sequence[ImplantSolidSpec],
    obstacle_cyls: Sequence[Tuple[np.ndarray, np.ndarray, float, float]],
) -> Tuple[Tuple[OcclusalStopPinSpec, ...], bool]:
    """Select ``stop_count`` deterministic, SE(3)-invariant vertical occlusal stop pins seated on
    the Tier 1 foundation band without colliding with pickup ports, mating lugs, pin sleeves,
    or one another.
    """
    stop_r = stop_diameter_mm / 2.0
    min_b = -lingual_reach_mm + stop_r
    max_b = buccal_reach_mm - stop_r
    pref_b = min(max(nominal_buccal_offset_mm, min_b), max_b) if max_b >= min_b else nominal_buccal_offset_mm

    def _build_stop_cand(u_val: float, b_off: float) -> Optional[Tuple[float, float, np.ndarray, np.ndarray, float]]:
        pt, b_hat = arch.sample(u_val)
        b_plane = b_hat - float(b_hat @ seat_vec) * seat_vec
        bp_norm = float(np.linalg.norm(b_plane))
        if bp_norm <= 1.0e-6:
            return None
        b_plane = b_plane / bp_norm
        cur_s = float((pt - arch_ref) @ seat_vec)
        base = pt + (s_datum - cur_s) * seat_vec + b_off * b_plane
        min_obs = float("inf")
        for p_o, u_o, h_o, r_o in obstacle_cyls:
            d = _cyl_pair_dist_fast(base, seat_vec, stop_height_mm, stop_r, p_o, u_o, h_o, r_o)
            if d < min_obs:
                min_obs = d
        return (u_val, b_off, base, base + stop_height_mm * seat_vec, min_obs)

    def _stops_from_cands(cands: Sequence[Tuple[float, float, np.ndarray, np.ndarray, float]]) -> Tuple[OcclusalStopPinSpec, ...]:
        ordered = sorted(cands, key=lambda c: (c[0], c[1]))
        return tuple(
            OcclusalStopPinSpec(
                stop_id=f"STOP-{idx + 1}",
                station_u=_clean_zero(c[0]),
                base_lps=_to_vec3_tuple(c[2]),
                tip_lps=_to_vec3_tuple(c[3]),
                axis_lps=seat_unit,
                diameter_mm=stop_diameter_mm,
                height_mm=stop_height_mm,
            )
            for idx, c in enumerate(ordered)
        )

    def _pair_min_clear(cands: Sequence[Tuple[float, float, np.ndarray, np.ndarray, float]]) -> float:
        if len(cands) < 2:
            return float("inf")
        best = float("inf")
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                d = _cyl_pair_dist_fast(
                    cands[i][2], seat_vec, stop_height_mm, stop_r,
                    cands[j][2], seat_vec, stop_height_mm, stop_r,
                )
                if d < best:
                    best = d
        return best

    # 1. Try canonical well-spread nominal stations first when cleanly clear (>= 0.5 mm).
    nominal_us = (0.15, 0.50, 0.85) if stop_count == 3 else tuple(
        0.08 + 0.84 * (i / float(stop_count - 1)) for i in range(stop_count)
    )
    nominal_cands_raw = [_build_stop_cand(u_v, pref_b) for u_v in nominal_us]
    nominal_cands = [c for c in nominal_cands_raw if c is not None]
    if (
        len(nominal_cands) == stop_count
        and min(c[4] for c in nominal_cands) >= 0.5 - _boundary_tol(0.5)
        and _pair_min_clear(nominal_cands) >= 0.5 - _boundary_tol(0.5)
    ):
        return _stops_from_cands(nominal_cands), True

    # 2. Deterministic SE(3)-invariant candidate pool spanning the Tier 1 band.
    u_grid = [0.04 + 0.92 * (i / 46.0) for i in range(47)] + list(nominal_us)
    if len(implants) >= 2:
        imp_us = sorted(arch.project_point_to_u(np.asarray(imp.platform_lps, dtype=np.float64)) for imp in implants)
        for a_u, b_u in zip(imp_us, imp_us[1:]):
            u_grid.append(0.5 * (a_u + b_u))
    u_grid.sort()
    u_uniq = [u_grid[0]]
    for u_v in u_grid[1:]:
        if u_v - u_uniq[-1] > 1.0e-3:
            u_uniq.append(u_v)

    b_offs: List[float] = [pref_b]
    if max_b >= min_b:
        for cand_b in (0.0, min_b, max_b, pref_b + 1.5, pref_b - 1.5, pref_b + 3.0):
            if min_b - 1.0e-9 <= cand_b <= max_b + 1.0e-9:
                clamped = min(max(cand_b, min_b), max_b)
                if all(abs(clamped - prev) > 0.25 for prev in b_offs):
                    b_offs.append(_clean_zero(clamped))

    all_cands: List[Tuple[float, float, np.ndarray, np.ndarray, float]] = []
    for u_v in u_uniq:
        for b_off in b_offs:
            c = _build_stop_cand(u_v, b_off)
            if c is not None and c[4] > _CONTACT_TOL_MM:
                all_cands.append(c)

    def _pick_subset(pool: List[Tuple[float, float, np.ndarray, np.ndarray, float]], min_pair_gap: float) -> Optional[List[Tuple[float, float, np.ndarray, np.ndarray, float]]]:
        if len(pool) < stop_count:
            return None
        # Retain the best buccal offset at each u station first for clean SE(3)-invariant spread.
        by_u: Dict[float, Tuple[float, float, np.ndarray, np.ndarray, float]] = {}
        for c in pool:
            prev = by_u.get(c[0])
            key_c = (min(c[4], 2.0), -abs(c[1] - pref_b))
            if prev is None or key_c > (min(prev[4], 2.0), -abs(prev[1] - pref_b)):
                by_u[c[0]] = c
        ordered = [by_u[u_k] for u_k in sorted(by_u.keys())]
        # If distinct u stations aren't enough, append remaining valid candidates.
        if len(ordered) < stop_count:
            used = {(c[0], c[1]) for c in ordered}
            ordered.extend(c for c in pool if (c[0], c[1]) not in used)

        n_ord = len(ordered)
        if n_ord < stop_count:
            return None

        def _ok_pair(a: Tuple[float, float, np.ndarray, np.ndarray, float], b: Tuple[float, float, np.ndarray, np.ndarray, float]) -> bool:
            d = _cyl_pair_dist_fast(a[2], seat_vec, stop_height_mm, stop_r, b[2], seat_vec, stop_height_mm, stop_r)
            return (d > _CONTACT_TOL_MM) and (d >= min_pair_gap - _boundary_tol(min_pair_gap))

        # Seed with farthest compatible pair, then greedily maximize tripod/polygon area + span.
        best_pair: Optional[Tuple[int, int]] = None
        best_pkey = (-1.0, -1.0, -1.0, 0.0)
        for i in range(n_ord):
            for j in range(i + 1, n_ord):
                if not _ok_pair(ordered[i], ordered[j]):
                    continue
                d_perp = float(np.linalg.norm(np.cross(ordered[j][2] - ordered[i][2], seat_vec)))
                sym = -abs(0.5 * (ordered[i][0] + ordered[j][0]) - 0.5)
                clr = min(ordered[i][4], ordered[j][4], 2.0)
                pk = (d_perp, sym, clr, -ordered[i][0])
                if pk > best_pkey:
                    best_pkey = pk
                    best_pair = (i, j)
        if best_pair is None:
            return None
        chosen_idx = [best_pair[0], best_pair[1]]
        while len(chosen_idx) < stop_count:
            best_nxt: Optional[int] = None
            best_sc = (-1.0, -1.0, -1.0, -1.0)
            for i in range(n_ord):
                if i in chosen_idx:
                    continue
                if not all(_ok_pair(ordered[i], ordered[j]) for j in chosen_idx):
                    continue
                trial = [ordered[m] for m in chosen_idx] + [ordered[i]]
                span, min_p, area = _planar_span_and_area([_to_vec3_tuple(c[2]) for c in trial], seat_unit)
                clr_m = min(min(c[4] for c in trial), 2.0)
                sc = (area + 2.0 * span + 3.0 * min_p, clr_m, -abs(math.fsum(c[0] for c in trial) / len(trial) - 0.5), -ordered[i][0])
                if sc > best_sc:
                    best_sc = sc
                    best_nxt = i
            if best_nxt is None:
                return None
            chosen_idx.append(best_nxt)
        return [ordered[m] for m in chosen_idx]

    # Prefer >= 0.5 mm clearance, then relax only down to strict non-contact (> _CONTACT_TOL_MM).
    pool_05 = [c for c in all_cands if c[4] >= 0.5 - _boundary_tol(0.5)]
    picked = _pick_subset(pool_05, 0.5)
    if picked is None:
        picked = _pick_subset(all_cands, 0.0)
    if picked is not None:
        return _stops_from_cands(picked), True

    # Diagnostic fallback so the returned object still surfaces the closest nominal geometry.
    return _stops_from_cands(nominal_cands), False


def _make_mating_lugs(
    sockets: Sequence[InterlockSocketSpec],
    *,
    tier_index: int,
    tier_tag: str,
    seat_vec: np.ndarray,
    boss_height_mm: float,
) -> Tuple[InterlockLugSpec, ...]:
    lugs: List[InterlockLugSpec] = []
    for idx, sock in enumerate(sockets):
        center = np.asarray(sock.socket_center_lps, dtype=np.float64)
        base = center - sock.socket_depth_mm * seat_vec
        top = center + boss_height_mm * seat_vec
        lugs.append(
            InterlockLugSpec(
                lug_id=f"{tier_tag}-LUG-{idx + 1}",
                socket_id=sock.socket_id,
                tier_index=tier_index,
                coupling_kind=sock.coupling_kind,
                lug_center_lps=sock.socket_center_lps,
                lug_base_lps=_to_vec3_tuple(base),
                lug_top_lps=_to_vec3_tuple(top),
                axis_lps=sock.axis_lps,
                lug_diameter_mm=sock.lug_diameter_mm,
                radial_clearance_mm=sock.radial_clearance_mm,
                insertion_depth_mm=sock.socket_depth_mm,
                boss_height_mm=boss_height_mm,
                is_index_key=sock.is_index_key,
                polarity_tag=sock.polarity_tag,
            )
        )
    return tuple(lugs)


def design_stackable_guide_assembly(
    arch_centerline_lps: Any,
    buccal_normals_lps: Any,
    occlusal_normal_lps: Any,
    planned_implants: Sequence[Any],
    hazard_points_lps: Any = (),
    *,
    seating_axis_lps: Optional[Any] = None,
    reduction_plane_z: Optional[float] = None,
    reduction_plane_origin_lps: Optional[Any] = None,
    include_bone_reduction_tier: Optional[bool] = None,
    include_prosthetic_pickup_tier: bool = False,
    fixation_pin_plan: Optional[FixationPinPlanResult] = None,
    requested_pin_count: int = 3,
    config: Optional[StackableGuideDesignConfig] = None,
    hazard_radii_mm: Any = 0.0,
    hazard_polylines: Sequence[Any] = (),
    bone_vertices_lps: Optional[Any] = None,
    bone_faces: Optional[Any] = None,
    fixation_pin_thresholds: Optional[FixationPinThresholds] = None,
    assembly_id: str = "STK-FULL-ARCH",
) -> StackableGuideAssembly:
    """Design a 4-tier full-arch stackable surgical guide assembly in ``CBCT_LPS`` (mm).

    Cross-checks directly against ``ivn.stackable_guide_qc.evaluate_stackable_guide_assembly_qc``
    (including Wave20 SG-1 tilted-platform rim clearance) and, when ``bone_vertices_lps`` +
    ``bone_faces`` are provided, against ``ivn.fixation_pin_qc.evaluate_fixation_pin_qc``.
    """
    clean_assembly_id = _guard_id(assembly_id, "assembly_id")
    cfg = StackableGuideDesignConfig() if config is None else config
    if type(cfg) is not StackableGuideDesignConfig:
        raise StackableGuideCADError("config: MUST_BE_STACKABLE_GUIDE_DESIGN_CONFIG") from None
    req_k = _coerce_int(requested_pin_count, "requested_pin_count", min_val=3, max_val=_MAX_REQUESTED_PINS)
    inc_pickup = _coerce_bool(include_prosthetic_pickup_tier, "include_prosthetic_pickup_tier")

    if (bone_vertices_lps is None) != (bone_faces is None):
        raise StackableGuideCADError("bone_mesh: VERTICES_AND_FACES_MUST_BE_SUPPLIED_TOGETHER") from None
    if fixation_pin_thresholds is not None and type(fixation_pin_thresholds) is not FixationPinThresholds:
        raise StackableGuideCADError("fixation_pin_thresholds: INVALID_TYPE") from None

    if reduction_plane_z is not None and reduction_plane_origin_lps is not None:
        raise StackableGuideCADError("reduction_plane: SUPPLY_EITHER_Z_OR_ORIGIN_NOT_BOTH") from None

    has_plane_arg = (reduction_plane_z is not None) or (reduction_plane_origin_lps is not None)
    if include_bone_reduction_tier is None:
        inc_reduction = has_plane_arg
    else:
        inc_reduction = _coerce_bool(include_bone_reduction_tier, "include_bone_reduction_tier")
        if inc_reduction and not has_plane_arg:
            raise StackableGuideCADError("bone_reduction_tier: REDUCTION_PLANE_REQUIRED") from None
        if not inc_reduction and has_plane_arg:
            raise StackableGuideCADError("bone_reduction_tier: PLANE_SUPPLIED_WHILE_DISABLED") from None

    arch_pts = _coerce_points_nx3(arch_centerline_lps, "arch_centerline_lps", min_rows=3, max_rows=_MAX_ARCH_POINTS)
    buccal_raw = _coerce_points_nx3(buccal_normals_lps, "buccal_normals_lps", min_rows=3, max_rows=_MAX_ARCH_POINTS)
    occ_unit = _safe_unit_vec3(_coerce_vec3(occlusal_normal_lps, "occlusal_normal_lps"), "occlusal_normal_lps")
    arch = _ArchCurve(arch_pts, buccal_raw, occ_unit)

    if seating_axis_lps is None:
        seat_unit = occ_unit
    else:
        seat_unit = _safe_unit_vec3(_coerce_vec3(seating_axis_lps, "seating_axis_lps"), "seating_axis_lps")
        if _dot3(seat_unit, occ_unit) <= 1.0e-6:
            raise StackableGuideCADError("seating_axis_lps: MUST_POINT_IN_CORONAL_HEMISPHERE") from None

    implants = _coerce_implants(planned_implants)
    if len(implants) == 0:
        raise StackableGuideCADError("planned_implants: AT_LEAST_ONE_IMPLANT_REQUIRED") from None

    haz_pts = _coerce_points_nx3(hazard_points_lps, "hazard_points_lps", min_rows=0, max_rows=_MAX_HAZARD_POINTS)
    haz_radii = _coerce_radii_1d(hazard_radii_mm, int(haz_pts.shape[0]), "hazard_radii_mm")
    haz_polys = _coerce_hazard_polylines(hazard_polylines)
    seat_vec = np.asarray(seat_unit, dtype=np.float64)
    occ_vec = np.asarray(occ_unit, dtype=np.float64)
    arch_ref = arch.centroid()

    # Validate passive press-fit interlock clearance strictly against configured bounds (0.05..0.15 mm default).
    interlock_clr = cfg.interlock_clearance_mm
    clr_in_spec = (
        cfg.min_interlock_clearance_mm - _boundary_tol(cfg.min_interlock_clearance_mm)
        <= interlock_clr
        <= cfg.max_interlock_clearance_mm + _boundary_tol(cfg.max_interlock_clearance_mm)
    )
    failure_set: Set[str] = set()
    warnings: List[str] = []
    if not clr_in_spec:
        failure_set.add("INTERLOCK_CLEARANCE_OUT_OF_RANGE")

    # Resolve bone reduction plane origin (explicit 3D origin preferred for full SE(3) invariance).
    red_plane_origin: Optional[np.ndarray] = None
    red_plane_source = "derived_platform_tangent_no_tier2"
    if inc_reduction:
        if reduction_plane_origin_lps is not None:
            red_plane_origin = np.asarray(
                _coerce_vec3(reduction_plane_origin_lps, "reduction_plane_origin_lps"), dtype=np.float64
            )
            red_plane_source = "caller_plane_origin_lps"
        else:
            rz = _coerce_float(reduction_plane_z, "reduction_plane_z", max_abs=_MAX_COORD_MM)
            red_plane_origin = np.array([float(arch_ref[0]), float(arch_ref[1]), rz], dtype=np.float64)
            red_plane_source = "caller_reduction_plane_z"

    # Precompute pin sleeve dimensions so planned pin spacing avoids overlapping Tier 1 sleeves.
    pin_sleeve_id = cfg.pin_diameter_mm + 2.0 * cfg.pin_sleeve_clearance_mm
    pin_sleeve_od = pin_sleeve_id + 2.0 * cfg.pin_sleeve_wall_mm

    # Effective planning/validation thresholds: when no bone mesh is given, caller QC thresholds
    # still tighten the geometric check; when bone mesh IS given and a caller plan is supplied,
    # Step 1 checks cfg and Step 7 enforces fixation_pin_thresholds across BOTH points & polylines.
    if fixation_pin_thresholds is not None and (fixation_pin_plan is None or bone_vertices_lps is None):
        plan_imp_clr = max(cfg.min_pin_implant_clearance_mm, fixation_pin_thresholds.min_implant_clearance_mm)
        plan_haz_clr = max(cfg.min_pin_hazard_clearance_mm, fixation_pin_thresholds.min_vital_structure_clearance_mm)
        plan_pin_clr = max(cfg.min_inter_pin_clearance_mm, fixation_pin_thresholds.min_inter_pin_clearance_mm)
        plan_span_mm = max(cfg.min_anchor_tripod_span_mm, fixation_pin_thresholds.min_pin_spread_span_mm)
    else:
        plan_imp_clr = cfg.min_pin_implant_clearance_mm
        plan_haz_clr = cfg.min_pin_hazard_clearance_mm
        plan_pin_clr = cfg.min_inter_pin_clearance_mm
        plan_span_mm = cfg.min_anchor_tripod_span_mm

    # Step 1: Plan or strictly validate and snapshot buccal fixation anchor pins.
    caller_plan_supplied = fixation_pin_plan is not None
    if fixation_pin_plan is None:
        pin_plan = plan_fixation_anchor_pins(
            arch_pts,
            buccal_raw,
            occ_unit,
            implants,
            haz_pts,
            requested_pin_count=req_k,
            pin_diameter_mm=cfg.pin_diameter_mm,
            pin_length_mm=cfg.pin_length_mm,
            buccal_surface_offset_mm=cfg.buccal_surface_offset_mm,
            sleeve_to_bone_offset_mm=cfg.pin_sleeve_to_bone_offset_mm,
            drill_tip_overextend_mm=cfg.pin_drill_tip_overextend_mm,
            min_implant_clearance_mm=plan_imp_clr,
            min_hazard_clearance_mm=plan_haz_clr,
            min_inter_pin_clearance_mm=plan_pin_clr,
            min_inter_pin_entry_spacing_mm=max(plan_pin_clr + cfg.pin_diameter_mm, pin_sleeve_od, 5.0),
            min_tripod_span_mm=plan_span_mm,
            min_tripod_area_mm2=cfg.min_anchor_tripod_area_mm2,
            hazard_radii_mm=haz_radii,
            hazard_polylines=haz_polys,
            candidate_apical_offsets_mm=cfg.candidate_apical_offsets_mm,
            case_id=f"{clean_assembly_id}-PINS",
        )
    else:
        pin_plan, plan_ok, plan_extra_warnings = _sanitize_and_validate_caller_pin_plan(
            fixation_pin_plan,
            arch,
            implants,
            haz_pts,
            haz_radii,
            haz_polys,
            occ_unit,
            cfg,
            req_imp_clr=plan_imp_clr,
            req_haz_clr=plan_haz_clr,
            req_pin_clr=plan_pin_clr,
            req_span_mm=plan_span_mm,
        )
        warnings.extend(plan_extra_warnings)
        if not plan_ok:
            failure_set.add("PIN_PLAN_INFEASIBLE")

    warnings.extend(pin_plan.warnings)
    if (not pin_plan.feasible) or pin_plan.n_pins < 3 or ("PIN_PLAN_INFEASIBLE" in failure_set):
        failure_set.add("PIN_PLAN_INFEASIBLE")
        ordered_fail = tuple(r for r in STACKABLE_ASSEMBLY_FAILURE_REASONS if r in failure_set)
        return StackableGuideAssembly(
            assembly_id=clean_assembly_id,
            status="FAIL",
            passed=False,
            preset_source=cfg.preset_source,
            seating_axis_lps=seat_unit,
            occlusal_normal_lps=occ_unit,
            interlock_seating_clearance_mm=interlock_clr,
            interlock_clearance_in_spec=clr_in_spec,
            anti_rotation_proof=None,
            base_foundation_tier=None,
            bone_reduction_tier=None,
            implant_drilling_tier=None,
            prosthetic_pickup_tier=None,
            phase_stack_heights_mm={},
            total_stack_height_mm=0.0,
            max_total_stack_height_mm=cfg.max_total_stack_height_mm,
            stackable_guide_qc_status=None,
            stackable_guide_qc_passed=None,
            stackable_guide_qc_reasons=(),
            stackable_guide_qc_summary=None,
            fixation_pin_qc_status="NOT_RUN_NO_BONE_MESH" if bone_vertices_lps is None else "FAIL",
            fixation_pin_qc_passed=None if bone_vertices_lps is None else False,
            fixation_pin_qc_reasons=(),
            fixation_pin_qc_summary=None,
            pin_plan=pin_plan,
            reduction_plane_source=red_plane_source,
            failure_reasons=ordered_fail,
            warnings=tuple(warnings),
        )

    # Step 2: Construct Tier 3 implant guide sleeve geometry (aligned with ivn.guide).
    implant_sleeves: List[ImplantGuideSleeveSpec] = []
    for imp in implants:
        p = np.asarray(imp.platform_lps, dtype=np.float64)
        a = np.asarray(imp.axis_lps, dtype=np.float64)
        bot = p - cfg.sleeve_offset_mm * a
        top = p - (cfg.sleeve_offset_mm + cfg.sleeve_height_mm) * a
        mid = 0.5 * (bot + top)
        ref_pt = p - (cfg.sleeve_offset_mm + cfg.sleeve_height_mm + cfg.sleeve_lip_height_mm) * a
        implant_sleeves.append(
            ImplantGuideSleeveSpec(
                site_id=imp.site_id,
                platform_lps=imp.platform_lps,
                axis_lps=imp.axis_lps,
                bottom_center_lps=_to_vec3_tuple(bot),
                center_lps=_to_vec3_tuple(mid),
                top_center_lps=_to_vec3_tuple(top),
                reference_point_lps=_to_vec3_tuple(ref_pt),
                inner_diameter_mm=cfg.sleeve_inner_diameter_mm,
                outer_diameter_mm=cfg.sleeve_outer_diameter_mm,
                height_mm=cfg.sleeve_height_mm,
                offset_mm=cfg.sleeve_offset_mm,
                lip_diameter_mm=cfg.sleeve_lip_diameter_mm,
                lip_height_mm=cfg.sleeve_lip_height_mm,
            )
        )

    # Compute Tier 1 vertical elevation span around fixation pin sleeves along seating axis
    # using each sleeve's ACTUAL outer radius (including custom caller pin diameters).
    pin_sleeves: List[PinSleeveSpec] = []
    pin_sleeve_cyls: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
    pin_lo_elevs: List[float] = []
    pin_hi_elevs: List[float] = []
    pin_sleeve_extended = False
    for idx, pin in enumerate(pin_plan.pins):
        bone_face = np.asarray(pin.bone_entry_lps, dtype=np.float64)
        u_in = np.asarray(pin.axis_entry_to_tip_lps, dtype=np.float64)
        slv_h = max(pin.sleeve_to_bone_offset_mm, 1.5)
        if pin.sleeve_to_bone_offset_mm < 1.5:
            pin_sleeve_extended = True
        # If sleeve_to_bone_offset_mm < 1.5 mm, sleeve collar extends slightly outward for rigidity.
        outer_face = bone_face - slv_h * u_in
        p_slv_id = pin.pin_diameter_mm + 2.0 * cfg.pin_sleeve_clearance_mm
        p_slv_od = p_slv_id + 2.0 * cfg.pin_sleeve_wall_mm
        p_slv_r = p_slv_od / 2.0
        pin_sleeves.append(
            PinSleeveSpec(
                sleeve_id=f"PSLV-{idx + 1}",
                pin_id=pin.pin_id,
                entry_lps=_to_vec3_tuple(outer_face),
                bone_face_lps=pin.bone_entry_lps,
                axis_entry_to_tip_lps=pin.axis_entry_to_tip_lps,
                inner_diameter_mm=p_slv_id,
                outer_diameter_mm=p_slv_od,
                height_mm=slv_h,
            )
        )
        pin_sleeve_cyls.append((outer_face, u_in, slv_h, p_slv_r))
        p_lo, p_hi = _cylinder_seating_extrema(outer_face, u_in, slv_h, p_slv_r, arch_ref, seat_vec)
        pin_lo_elevs.append(p_lo)
        pin_hi_elevs.append(p_hi)

    if pin_sleeve_extended:
        warnings.append("PIN_SLEEVE_EXTENDS_PAST_ENTRY")

    # Verify fixation pin sleeves never overlap each other on Tier 1.
    for i in range(len(pin_sleeve_cyls)):
        pi_o, pi_u, pi_h, pi_r = pin_sleeve_cyls[i]
        for j in range(i + 1, len(pin_sleeve_cyls)):
            pj_o, pj_u, pj_h, pj_r = pin_sleeve_cyls[j]
            if _cyl_pair_dist_fast(pi_o, pi_u, pi_h, pi_r, pj_o, pj_u, pj_h, pj_r) <= _CONTACT_TOL_MM:
                failure_set.add("PIN_PLAN_INFEASIBLE")
                if "PIN_SLEEVE_OVERLAP" not in warnings:
                    warnings.append("PIN_SLEEVE_OVERLAP")
                break

    s_base_bot = min(pin_lo_elevs) - cfg.base_flange_margin_mm
    s_datum = max(pin_hi_elevs) + cfg.base_flange_margin_mm
    foundation_h = max(s_datum - s_base_bot, cfg.interlock_socket_depth_mm + 1.0)
    s_datum = s_base_bot + foundation_h

    base_bot_origin = arch_ref + s_base_bot * seat_vec
    datum_origin = arch_ref + s_datum * seat_vec

    # Precompute implant guide sleeve solid cylinders (body + optional lip) for exact 3D checks.
    all_imp_sleeve_cyls: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
    sleeve_top_elevs: List[float] = []
    for slv in implant_sleeves:
        cyls_s = _sleeve_cylinders_for_clearance(slv)
        all_imp_sleeve_cyls.extend(cyls_s)
        for p_slv, u_slv, h_slv, r_slv in cyls_s:
            _, s_hi = _cylinder_seating_extrema(p_slv, u_slv, h_slv, r_slv, arch_ref, seat_vec)
            sleeve_top_elevs.append(s_hi)

    # Tier 3 vertical envelope along seating axis including full tilted cylinder & lip radii.
    s_t3_top = max(max(sleeve_top_elevs), s_datum + cfg.interlock_lug_boss_height_mm)
    t3_height = max(s_t3_top - s_datum, cfg.base_wall_thickness_mm)
    s_t3_top = s_datum + t3_height

    # Step 3: Place >= 3 strongly asymmetric keyed interlock sockets/lugs with adaptive buccal offset.
    n_interlocks = cfg.interlock_count
    lug_us = _asymmetric_interlock_us(n_interlocks)
    # Place the oversized anti-rotation index key off-midline (index 1 for 3..4 lugs, index 2 otherwise).
    key_idx = 1 if n_interlocks <= 4 else 2

    std_lug_d = cfg.interlock_lug_diameter_mm
    key_lug_d = std_lug_d + cfg.interlock_key_diameter_delta_mm
    lug_diameters = [key_lug_d if i == key_idx else std_lug_d for i in range(n_interlocks)]
    sock_inner_diameters = [d + 2.0 * interlock_clr for d in lug_diameters]
    sock_outer_diameters = [d + 2.0 * cfg.interlock_socket_wall_mm for d in sock_inner_diameters]

    lug_col_lo = s_datum - cfg.interlock_socket_depth_mm
    lug_col_len = cfg.interlock_socket_depth_mm + max(cfg.interlock_lug_boss_height_mm, 1.0)
    full_t3_lug_len = cfg.interlock_socket_depth_mm + t3_height
    sock_len = cfg.interlock_socket_depth_mm

    chosen_offset = cfg.interlock_buccal_offset_mm
    chosen_sockets: List[InterlockSocketSpec] = []
    best_min_slv_lug = -1.0
    best_min_sock_pslv = -1.0
    best_min_sock_sock = -1.0
    layout_found = False

    n_steps = int(
        math.floor((cfg.interlock_max_buccal_offset_mm - cfg.interlock_buccal_offset_mm) / cfg.interlock_buccal_step_mm)
    ) + 1
    if n_steps > 1000:
        raise StackableGuideCADError("interlock_buccal_step_mm: SWEEP_STEPS_EXCEED_MAX") from None
    for step_i in range(max(1, n_steps)):
        cand_off = min(
            cfg.interlock_max_buccal_offset_mm,
            cfg.interlock_buccal_offset_mm + step_i * cfg.interlock_buccal_step_mm,
        )
        cand_sockets: List[InterlockSocketSpec] = []
        min_slv_lug = float("inf")
        min_sock_pslv = float("inf")

        for i, u_val in enumerate(lug_us):
            pt, b_hat = arch.sample(u_val)
            b_plane = b_hat - float(b_hat @ seat_vec) * seat_vec
            if float(np.linalg.norm(b_plane)) <= 1.0e-6:
                raise StackableGuideCADError("seating_axis_lps: BUCCAL_NORMAL_COLLINEAR_WITH_SEATING_AXIS") from None
            b_plane = b_plane / float(np.linalg.norm(b_plane))
            cur_s = float((pt - arch_ref) @ seat_vec)
            datum_pt = pt + (s_datum - cur_s) * seat_vec + cand_off * b_plane
            sock_base = datum_pt - sock_len * seat_vec
            lug_r = lug_diameters[i] / 2.0
            sock_r_out = sock_outer_diameters[i] / 2.0

            # Check exact 3D cylinder clearance against EVERY implant sleeve (+ lip) across full Tier 3 lug span.
            for p_slv, u_slv, h_slv, r_slv in all_imp_sleeve_cyls:
                d_sl = _cyl_pair_dist_fast(
                    sock_base, seat_vec, max(lug_col_len, full_t3_lug_len), lug_r,
                    p_slv, u_slv, h_slv, r_slv,
                )
                if d_sl < min_slv_lug:
                    min_slv_lug = d_sl

            # Check exact 3D cylinder clearance between Tier 1 socket housing and every fixation pin sleeve.
            for p_ps, u_ps, h_ps, r_ps in pin_sleeve_cyls:
                d_sp = _cyl_pair_dist_fast(
                    sock_base, seat_vec, sock_len, sock_r_out,
                    p_ps, u_ps, h_ps, r_ps,
                )
                if d_sp < min_sock_pslv:
                    min_sock_pslv = d_sp

            is_key = i == key_idx
            cand_sockets.append(
                InterlockSocketSpec(
                    socket_id=f"SOCK-{i + 1}",
                    station_u=_clean_zero(u_val),
                    coupling_kind=cfg.coupling_kind,
                    socket_center_lps=_to_vec3_tuple(datum_pt),
                    socket_base_lps=_to_vec3_tuple(sock_base),
                    axis_lps=seat_unit,
                    socket_inner_diameter_mm=_clean_zero(sock_inner_diameters[i]),
                    socket_outer_diameter_mm=_clean_zero(sock_outer_diameters[i]),
                    lug_diameter_mm=_clean_zero(lug_diameters[i]),
                    radial_clearance_mm=interlock_clr,
                    socket_depth_mm=cfg.interlock_socket_depth_mm,
                    is_index_key=is_key,
                    polarity_tag="index_key_large" if is_key else "standard",
                )
            )

        # Check pairwise interlock socket outer-housing clearance so sockets never overlap.
        min_sock_sock = float("inf")
        for i in range(len(cand_sockets)):
            si = cand_sockets[i]
            pi_base = np.asarray(si.socket_base_lps, dtype=np.float64)
            ri_out = si.socket_outer_diameter_mm / 2.0
            for j in range(i + 1, len(cand_sockets)):
                sj = cand_sockets[j]
                pj_base = np.asarray(sj.socket_base_lps, dtype=np.float64)
                rj_out = sj.socket_outer_diameter_mm / 2.0
                d_ss = _cyl_pair_dist_fast(pi_base, seat_vec, sock_len, ri_out, pj_base, seat_vec, sock_len, rj_out)
                if d_ss < min_sock_sock:
                    min_sock_sock = d_ss

        # Keep best candidate encountered (for diagnostic reporting even on fail).
        if min(min_slv_lug, min_sock_pslv, min_sock_sock) > min(best_min_slv_lug, best_min_sock_pslv, best_min_sock_sock):
            best_min_slv_lug = min_slv_lug
            best_min_sock_pslv = min_sock_pslv
            best_min_sock_sock = min_sock_sock
            chosen_sockets = cand_sockets
            chosen_offset = cand_off

        if (
            _clearance_passes(min_slv_lug, cfg.min_sleeve_to_lug_clearance_mm)
            and min_sock_pslv > _CONTACT_TOL_MM
            and min_sock_sock > _CONTACT_TOL_MM
        ):
            layout_found = True
            best_min_slv_lug = min_slv_lug
            best_min_sock_pslv = min_sock_pslv
            best_min_sock_sock = min_sock_sock
            chosen_sockets = cand_sockets
            chosen_offset = cand_off
            break

    if not layout_found:
        if not _clearance_passes(best_min_slv_lug, cfg.min_sleeve_to_lug_clearance_mm):
            failure_set.add("SLEEVE_TO_LUG_COLLISION")
        if best_min_sock_pslv <= _CONTACT_TOL_MM:
            failure_set.add("SOCKET_TO_PIN_SLEEVE_COLLISION")
        if best_min_sock_sock <= _CONTACT_TOL_MM:
            warnings.append("INTERLOCK_SOCKET_OVERLAP")
        failure_set.add("INTERLOCK_LAYOUT_INFEASIBLE")

    # Check implant sleeve vs fixation pin sleeve clearance.
    min_slv_pslv = float("inf")
    for p_slv, u_slv, h_slv, r_slv in all_imp_sleeve_cyls:
        for p_ps, u_ps, h_ps, r_ps in pin_sleeve_cyls:
            d_ip = _cyl_pair_dist_fast(p_slv, u_slv, h_slv, r_slv, p_ps, u_ps, h_ps, r_ps)
            if d_ip < min_slv_pslv:
                min_slv_pslv = d_ip
    if not _clearance_passes(min_slv_pslv, cfg.min_sleeve_to_pin_sleeve_clearance_mm):
        failure_set.add("SLEEVE_TO_PIN_SLEEVE_COLLISION")

    # Pairwise implant sleeve-to-sleeve clearance & printability checks (Dental-CBCT-Viewer guideValidate.ts
    # & guide_bridge_strength_qc_ivn.json: error on bore overlap <= 0, warning on thin web < 1.2 mm).
    min_slv_slv: Optional[float] = None
    if len(implant_sleeves) >= 2:
        best_ss = float("inf")
        for i in range(len(implant_sleeves)):
            cyls_i = _sleeve_cylinders_for_clearance(implant_sleeves[i])
            for j in range(i + 1, len(implant_sleeves)):
                cyls_j = _sleeve_cylinders_for_clearance(implant_sleeves[j])
                for pi, ui, hi, ri in cyls_i:
                    for pj, uj, hj, rj in cyls_j:
                        d_ss = _cyl_pair_dist_fast(pi, ui, hi, ri, pj, uj, hj, rj)
                        if d_ss < best_ss:
                            best_ss = d_ss
        min_slv_slv = _clean_zero(best_ss)
        if min_slv_slv <= _CONTACT_TOL_MM:
            failure_set.add("SLEEVE_TO_SLEEVE_COLLISION")
        elif min_slv_slv < cfg.min_inter_sleeve_bridge_wall_mm - _boundary_tol(cfg.min_inter_sleeve_bridge_wall_mm):
            warnings.append("INTER_SLEEVE_BRIDGE_THIN")

    # Printability guard warnings (Dental-CBCT-Viewer guideValidate.ts: MIN_WALL_MM=1.0, MIN_DRILL_MM=1.8).
    if cfg.base_wall_thickness_mm < cfg.min_printable_wall_mm - _boundary_tol(cfg.min_printable_wall_mm):
        warnings.append("THIN_BASE_WALL")
    if cfg.pin_sleeve_wall_mm < cfg.min_printable_wall_mm - _boundary_tol(cfg.min_printable_wall_mm):
        warnings.append("THIN_PIN_SLEEVE_WALL")
    if cfg.interlock_socket_wall_mm < cfg.min_printable_wall_mm - _boundary_tol(cfg.min_printable_wall_mm):
        warnings.append("THIN_SOCKET_WALL")
    min_pin_sleeve_id = min(ps.inner_diameter_mm for ps in pin_sleeves)
    if min_pin_sleeve_id < cfg.min_guided_drill_diameter_mm - _boundary_tol(cfg.min_guided_drill_diameter_mm):
        warnings.append("NARROW_PIN_CHANNEL")

    # Sleeve-to-base directional connectivity check (clean-room port of guideBuilder.ts
    # isHousingConnectedToBase rule with asymmetric buccal vs lingual band reach, SE(3)-invariant).
    buccal_reach = max(cfg.base_wall_thickness_mm, chosen_offset + cfg.interlock_socket_wall_mm)
    lingual_reach = cfg.base_wall_thickness_mm
    all_connected = True
    for slv in implant_sleeves:
        slv_r = (slv.lip_diameter_mm if slv.lip_diameter_mm is not None else slv.outer_diameter_mm) / 2.0
        p_bot = np.asarray(slv.bottom_center_lps, dtype=np.float64)
        p_top = np.asarray(slv.reference_point_lps, dtype=np.float64)
        min_band_gap = float("inf")
        for seg_i in range(len(arch.points) - 1):
            a_pt = arch.points[seg_i]
            ab_vec = arch.points[seg_i + 1] - a_pt
            ab_perp = ab_vec - float(ab_vec @ seat_vec) * seat_vec
            den_ab = float(ab_perp @ ab_perp)
            b_seg = 0.5 * (arch.buccal_unit[seg_i] + arch.buccal_unit[seg_i + 1])
            b_plane_seg = b_seg - float(b_seg @ seat_vec) * seat_vec
            bp_norm = float(np.linalg.norm(b_plane_seg))
            if bp_norm <= 1.0e-6:
                continue
            b_plane_seg = b_plane_seg / bp_norm
            for probe in (p_bot, p_top):
                rel_p = (probe - a_pt) - float((probe - a_pt) @ seat_vec) * seat_vec
                t_p = 0.0 if den_ab <= 1.0e-18 else min(1.0, max(0.0, float(rel_p @ ab_perp) / den_ab))
                delta = rel_p - t_p * ab_perp
                signed_b = float(delta @ b_plane_seg)
                lat_sq = max(0.0, float(delta @ delta) - signed_b * signed_b)
                if signed_b > buccal_reach:
                    excess_b = signed_b - buccal_reach
                elif signed_b < -lingual_reach:
                    excess_b = -lingual_reach - signed_b
                else:
                    excess_b = 0.0
                gap_band = math.hypot(excess_b, math.sqrt(lat_sq))
                if gap_band < min_band_gap:
                    min_band_gap = gap_band
        if min_band_gap > slv_r + _boundary_tol(slv_r):
            all_connected = False
            break
    if not all_connected:
        warnings.append("DISCONNECTED_SLEEVE_HOUSING")

    # Step 4: Verify asymmetric anti-rotation index key proof.
    anti_rot = verify_anti_rotation_key(
        [s.socket_center_lps for s in chosen_sockets],
        [s.socket_inner_diameter_mm for s in chosen_sockets],
        [s.lug_diameter_mm for s in chosen_sockets],
        seat_unit,
        tolerance_mm=interlock_clr,
        socket_ids=[s.socket_id for s in chosen_sockets],
    )
    if not anti_rot.anti_rotation_verified:
        failure_set.add("ANTI_ROTATION_KEY_FAILED")

    # Step 5: Assemble Tier 1, optional Tier 2, Tier 3, and optional Tier 4.
    base_buccal_reach = max(
        cfg.base_wall_thickness_mm,
        cfg.buccal_surface_offset_mm + cfg.pin_sleeve_to_bone_offset_mm,
        chosen_offset + cfg.interlock_socket_wall_mm,
    )
    base_inner, base_outer = _build_band_polylines(
        arch,
        s_base_bot + 0.5 * foundation_h,
        arch_ref,
        seat_vec,
        inner_offset_mm=cfg.base_wall_thickness_mm,
        outer_offset_mm=base_buccal_reach,
    )
    # Re-verify caller fixation pin attachment against the ACTUAL Tier 1 foundation band.
    if caller_plan_supplied:
        for pin in pin_plan.pins:
            bone_e = np.asarray(pin.bone_entry_lps, dtype=np.float64)
            _, _, _, lat_excess, _, db = arch.project_point_detail(bone_e)
            p_slv_r = (pin.pin_diameter_mm + 2.0 * cfg.pin_sleeve_clearance_mm + 2.0 * cfg.pin_sleeve_wall_mm) / 2.0
            if (
                lat_excess > p_slv_r + _boundary_tol(p_slv_r)
                or db < -cfg.base_wall_thickness_mm - _boundary_tol(cfg.base_wall_thickness_mm)
                or db > base_buccal_reach + _boundary_tol(base_buccal_reach)
            ):
                failure_set.add("PIN_PLAN_INFEASIBLE")
                if "PIN_DETACHED_FROM_ARCH_FOUNDATION" not in warnings:
                    warnings.append("PIN_DETACHED_FROM_ARCH_FOUNDATION")
                break
    tier1 = BaseFoundationTierSpec(
        tier_id="tier1_base_foundation",
        tier_index=1,
        support_mode=cfg.support_mode,
        seating_axis_lps=seat_unit,
        foundation_height_mm=_clean_zero(foundation_h),
        base_bottom_origin_lps=_to_vec3_tuple(base_bot_origin),
        mating_datum_origin_lps=_to_vec3_tuple(datum_origin),
        wall_thickness_mm=cfg.base_wall_thickness_mm,
        fixation_pins=pin_plan.pins,
        pin_sleeves=tuple(pin_sleeves),
        interlock_sockets=tuple(chosen_sockets),
        arch_band_inner_lps=base_inner,
        arch_band_outer_lps=base_outer,
        min_socket_to_pin_sleeve_clearance_mm=_clean_zero(max(0.0, best_min_sock_pslv)) if best_min_sock_pslv != float("inf") else 0.0,
    )

    phase_heights: Dict[str, float] = {"base_only": _clean_zero(foundation_h)}

    # Prepare BoneReductionPlaneSpec for cross-contract stackable_guide_qc.
    plat_tuples = tuple(imp.platform_lps for imp in implants)
    plat_axes = tuple(imp.axis_lps for imp in implants)
    plat_radii = tuple(imp.radius_mm for imp in implants)

    if inc_reduction:
        assert red_plane_origin is not None
        qc_plane_origin = _to_vec3_tuple(red_plane_origin)
    else:
        # Derive reference tangent plane at highest tilted implant rim along occlusal normal.
        highest_rim_s = max(
            float((np.asarray(imp.platform_lps, dtype=np.float64) - arch_ref) @ occ_vec)
            + imp.radius_mm * min(1.0, float(np.linalg.norm(np.cross(np.asarray(imp.axis_lps, dtype=np.float64), occ_vec))))
            for imp in implants
        )
        qc_plane_origin = _to_vec3_tuple(arch_ref + (highest_rim_s + cfg.min_reduction_plane_clearance_mm) * occ_vec)

    red_plane_spec = BoneReductionPlaneSpec(
        plane_point_lps=qc_plane_origin,
        occlusal_normal_lps=occ_unit,
        target_restorative_space_mm=cfg.target_restorative_space_mm,
    )

    # Tier 3 (mandatory implant drilling tier).
    t3_lugs = _make_mating_lugs(
        chosen_sockets,
        tier_index=3,
        tier_tag="T3",
        seat_vec=seat_vec,
        boss_height_mm=cfg.interlock_lug_boss_height_mm,
    )
    t3_stack_h = _clean_zero(foundation_h + t3_height)
    phase_heights["with_implant_drilling"] = t3_stack_h
    tier3 = ImplantDrillingTierSpec(
        tier_id="tier3_implant_drilling",
        tier_index=3,
        seating_axis_lps=seat_unit,
        mating_lugs=t3_lugs,
        implant_sleeves=tuple(implant_sleeves),
        sleeve_centers_lps=tuple(s.center_lps for s in implant_sleeves),
        sleeve_axes_lps=tuple(s.axis_lps for s in implant_sleeves),
        sleeve_outer_diameters_mm=tuple(s.outer_diameter_mm for s in implant_sleeves),
        sleeve_inner_diameters_mm=tuple(s.inner_diameter_mm for s in implant_sleeves),
        sleeve_heights_mm=tuple(s.height_mm for s in implant_sleeves),
        min_sleeve_to_lug_clearance_mm=_clean_zero(best_min_slv_lug),
        min_sleeve_to_pin_sleeve_clearance_mm=_clean_zero(min_slv_pslv),
        min_sleeve_to_sleeve_clearance_mm=min_slv_slv,
        tier_height_mm=_clean_zero(t3_height),
        stack_top_offset_mm=t3_stack_h,
        all_sleeves_connected_to_base=all_connected,
    )

    # Tier 4 (optional prosthetic pickup tier).
    tier4: Optional[ProstheticPickupTierSpec] = None
    if inc_pickup:
        t4_lugs = _make_mating_lugs(
            chosen_sockets,
            tier_index=4,
            tier_tag="T4",
            seat_vec=seat_vec,
            boss_height_mm=cfg.interlock_lug_boss_height_mm,
        )
        ports: List[PickupPortSpec] = []
        port_cyls: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
        port_tops: List[float] = []
        for idx, imp in enumerate(implants):
            p = np.asarray(imp.platform_lps, dtype=np.float64)
            coronal_ax = -np.asarray(imp.axis_lps, dtype=np.float64)
            port_base = p + cfg.pickup_port_offset_mm * coronal_ax
            port_ctr = port_base + 0.5 * cfg.pickup_port_height_mm * coronal_ax
            port_r = cfg.pickup_port_diameter_mm / 2.0
            _, port_hi = _cylinder_seating_extrema(
                port_base, coronal_ax, cfg.pickup_port_height_mm, port_r, arch_ref, seat_vec
            )
            port_tops.append(port_hi)
            port_cyls.append((port_base, coronal_ax, cfg.pickup_port_height_mm, port_r))
            ports.append(
                PickupPortSpec(
                    port_id=f"PORT-{idx + 1}",
                    site_id=imp.site_id,
                    port_center_lps=_to_vec3_tuple(port_ctr),
                    axis_lps=_to_vec3_tuple(coronal_ax),
                    port_diameter_mm=cfg.pickup_port_diameter_mm,
                    port_height_mm=cfg.pickup_port_height_mm,
                )
            )
        t4_lug_cyls: List[Tuple[np.ndarray, np.ndarray, float, float]] = [
            (
                np.asarray(lg.lug_base_lps, dtype=np.float64),
                seat_vec,
                lg.insertion_depth_mm + lg.boss_height_mm,
                lg.lug_diameter_mm / 2.0,
            )
            for lg in t4_lugs
        ]
        stops, stops_feasible = _select_tier4_occlusal_stops(
            arch,
            stop_count=cfg.occlusal_stop_count,
            stop_diameter_mm=cfg.occlusal_stop_diameter_mm,
            stop_height_mm=cfg.occlusal_stop_height_mm,
            nominal_buccal_offset_mm=cfg.base_wall_thickness_mm + 1.5,
            lingual_reach_mm=cfg.base_wall_thickness_mm,
            buccal_reach_mm=base_buccal_reach,
            s_datum=s_datum,
            arch_ref=arch_ref,
            seat_vec=seat_vec,
            seat_unit=seat_unit,
            implants=implants,
            obstacle_cyls=port_cyls + t4_lug_cyls + pin_sleeve_cyls,
        )
        stop_cyls: List[Tuple[np.ndarray, np.ndarray, float, float]] = []
        stop_tops: List[float] = []
        for stop in stops:
            s_base = np.asarray(stop.base_lps, dtype=np.float64)
            s_r = stop.diameter_mm / 2.0
            stop_cyls.append((s_base, seat_vec, stop.height_mm, s_r))
            _, stop_hi = _cylinder_seating_extrema(s_base, seat_vec, stop.height_mm, s_r, arch_ref, seat_vec)
            stop_tops.append(stop_hi)

        # Verify Tier 4 solid occupancy across ports, stops, mating lugs, and pin sleeves.
        def _flag_t4(warn_code: str) -> None:
            failure_set.add("INTERLOCK_LAYOUT_INFEASIBLE")
            if warn_code not in warnings:
                warnings.append(warn_code)

        if not stops_feasible or len(stops) != cfg.occlusal_stop_count:
            _flag_t4("TIER4_STOP_LAYOUT_INFEASIBLE")
        for p_o, p_u, p_h, p_r in port_cyls:
            for s_o, s_u, s_h, s_r in stop_cyls:
                if _cyl_pair_dist_fast(p_o, p_u, p_h, p_r, s_o, s_u, s_h, s_r) <= _CONTACT_TOL_MM:
                    _flag_t4("TIER4_PICKUP_STOP_COLLISION")
            for l_o, l_u, l_h, l_r in t4_lug_cyls:
                if _cyl_pair_dist_fast(p_o, p_u, p_h, p_r, l_o, l_u, l_h, l_r) <= _CONTACT_TOL_MM:
                    _flag_t4("TIER4_PORT_LUG_COLLISION")
            for ps_o, ps_u, ps_h, ps_r in pin_sleeve_cyls:
                if _cyl_pair_dist_fast(p_o, p_u, p_h, p_r, ps_o, ps_u, ps_h, ps_r) <= _CONTACT_TOL_MM:
                    _flag_t4("TIER4_PORT_PIN_SLEEVE_COLLISION")
        for i in range(len(port_cyls)):
            pi_o, pi_u, pi_h, pi_r = port_cyls[i]
            for j in range(i + 1, len(port_cyls)):
                pj_o, pj_u, pj_h, pj_r = port_cyls[j]
                if _cyl_pair_dist_fast(pi_o, pi_u, pi_h, pi_r, pj_o, pj_u, pj_h, pj_r) <= _CONTACT_TOL_MM:
                    _flag_t4("TIER4_PORT_PORT_COLLISION")
        for s_o, s_u, s_h, s_r in stop_cyls:
            for l_o, l_u, l_h, l_r in t4_lug_cyls:
                if _cyl_pair_dist_fast(s_o, s_u, s_h, s_r, l_o, l_u, l_h, l_r) <= _CONTACT_TOL_MM:
                    _flag_t4("TIER4_STOP_LUG_COLLISION")
            for ps_o, ps_u, ps_h, ps_r in pin_sleeve_cyls:
                if _cyl_pair_dist_fast(s_o, s_u, s_h, s_r, ps_o, ps_u, ps_h, ps_r) <= _CONTACT_TOL_MM:
                    _flag_t4("TIER4_STOP_PIN_SLEEVE_COLLISION")
        for i in range(len(stop_cyls)):
            si_o, si_u, si_h, si_r = stop_cyls[i]
            for j in range(i + 1, len(stop_cyls)):
                sj_o, sj_u, sj_h, sj_r = stop_cyls[j]
                if _cyl_pair_dist_fast(si_o, si_u, si_h, si_r, sj_o, sj_u, sj_h, sj_r) <= _CONTACT_TOL_MM:
                    _flag_t4("TIER4_STOP_COLLISION")

        s_t4_top = max(max(port_tops), max(stop_tops, default=s_datum), s_datum + cfg.interlock_lug_boss_height_mm)
        t4_height = max(s_t4_top - s_datum, cfg.interlock_lug_boss_height_mm)
        t4_stack_h = _clean_zero(foundation_h + t4_height)
        phase_heights["with_prosthetic_pickup"] = t4_stack_h
        tier4 = ProstheticPickupTierSpec(
            tier_id="tier4_prosthetic_pickup",
            tier_index=4,
            enabled=True,
            seating_axis_lps=seat_unit,
            mating_lugs=t4_lugs,
            pickup_ports=tuple(ports),
            occlusal_stop_pins=tuple(stops),
            tier_height_mm=_clean_zero(t4_height),
            stack_top_offset_mm=t4_stack_h,
        )

    # Precompute Tier 2 cut window & datum clearance invariantly w.r.t. tangential shifts
    # of ``red_plane_origin`` (checking all window vertices, Tier 1 top footprint, and socket rims).
    t2_offset_from_datum = 0.0
    t2_height = 0.0
    cut_inner: Tuple[Vec3, ...] = ()
    cut_outer: Tuple[Vec3, ...] = ()
    if inc_reduction:
        assert red_plane_origin is not None
        cut_inner, cut_outer = _build_band_polylines(
            arch,
            0.0,
            red_plane_origin,
            occ_vec,
            inner_offset_mm=cfg.reduction_cut_window_margin_mm,
            outer_offset_mm=cfg.reduction_cut_window_margin_mm + cfg.base_wall_thickness_mm,
        )
        t1_top_shift = 0.5 * foundation_h * seat_vec
        cos_tilt = float(occ_vec @ seat_vec)
        sin_tilt = float(np.linalg.norm(np.cross(seat_vec, occ_vec)))

        elevs_above_datum: List[float] = [
            float((np.asarray(w, dtype=np.float64) - datum_origin) @ seat_vec)
            for w in cut_inner + cut_outer
        ]
        for q_mid in base_inner + base_outer:
            q_top = np.asarray(q_mid, dtype=np.float64) + t1_top_shift
            elevs_above_datum.append(-float((q_top - red_plane_origin) @ occ_vec) * cos_tilt)
        for sock in chosen_sockets:
            c_s = np.asarray(sock.socket_center_lps, dtype=np.float64)
            r_out = sock.socket_outer_diameter_mm / 2.0
            d_occ = float((c_s - red_plane_origin) @ occ_vec)
            elevs_above_datum.append(-(d_occ + r_out * sin_tilt) * cos_tilt)
            elevs_above_datum.append(-(d_occ - r_out * sin_tilt) * cos_tilt)

        t2_offset_from_datum = min(elevs_above_datum)
        t2_max_offset = max(elevs_above_datum)
        if t2_offset_from_datum < -_boundary_tol(cfg.interlock_socket_depth_mm):
            failure_set.add("BONE_REDUCTION_CLEARANCE_VIOLATION")
            warnings.append("REDUCTION_PLANE_BELOW_TIER1_DATUM")
        t2_height = max(
            t2_max_offset + cfg.reduction_cut_window_height_mm,
            cfg.interlock_lug_boss_height_mm,
            cfg.reduction_cut_window_height_mm,
        )
        phase_heights["with_bone_reduction"] = _clean_zero(foundation_h + t2_height)

    total_stack_h = _clean_zero(max(phase_heights.values()))
    if total_stack_h > cfg.max_total_stack_height_mm + _boundary_tol(cfg.max_total_stack_height_mm):
        failure_set.add("STACK_HEIGHT_BUDGET_EXCEEDED")

    # Step 6: Cross-contract QC via ivn.stackable_guide_qc (with Wave20 SG-1 tilted-rim check!).
    qc_anchors = tuple(
        IndexingAnchorSpec(
            anchor_id=sock.socket_id,
            base_point_lps=sock.socket_center_lps,
            carrier_point_lps=lug.lug_center_lps,
            axis_lps=seat_unit,
            nominal_radius_mm=lug.lug_diameter_mm / 2.0,
            coupling_kind=sock.coupling_kind,
        )
        for sock, lug in zip(chosen_sockets, t3_lugs)
    )
    sqc_thresholds = StackableGuideThresholds(
        min_indexing_anchors=3,
        max_anchor_position_mismatch_mm=cfg.max_anchor_position_mismatch_mm,
        max_anchor_axis_divergence_deg=cfg.max_anchor_axis_divergence_deg,
        min_anchor_tripod_span_mm=cfg.min_anchor_tripod_span_mm,
        min_anchor_tripod_area_mm2=cfg.min_anchor_tripod_area_mm2,
        min_reduction_plane_clearance_mm=cfg.min_reduction_plane_clearance_mm,
        max_total_stack_height_mm=cfg.max_total_stack_height_mm,
        max_seating_gap_mm=cfg.max_seating_gap_mm,
    )
    try:
        sqc: StackableGuideAssemblyQC = evaluate_stackable_guide_assembly_qc(
            qc_anchors,
            reduction_plane=red_plane_spec,
            implant_platforms_lps=plat_tuples,
            total_stack_height_mm=total_stack_h,
            inter_tier_seating_gap_mm=interlock_clr,
            thresholds=sqc_thresholds,
            assembly_id=clean_assembly_id,
            implant_platform_axes_lps=plat_axes,
            implant_platform_radii_mm=plat_radii,
        )
    except StackableGuideError as exc:
        raise StackableGuideCADError(f"stackable_guide_qc: {exc}") from None

    sqc_summary: Dict[str, Any] = {
        "status": sqc.status,
        "passed": sqc.passed,
        "failure_reasons": list(sqc.failure_reasons),
        "n_anchors": sqc.n_anchors,
        "max_anchor_position_mismatch_mm": sqc.max_anchor_position_mismatch_mm,
        "kabsch_rms_mm": sqc.kabsch_rms_mm,
        "improper_reflection_detected": sqc.improper_reflection_detected,
        "max_anchor_axis_divergence_deg": sqc.max_anchor_axis_divergence_deg,
        "anchor_tripod_span_mm": sqc.anchor_tripod_span_mm,
        "anchor_tripod_area_mm2": sqc.anchor_tripod_area_mm2,
        "min_reduction_plane_clearance_mm": sqc.min_reduction_plane_clearance_mm,
        "min_prosthetic_conversion_space_mm": sqc.min_prosthetic_conversion_space_mm,
        "platform_rim_clearance_checked": sqc.platform_rim_clearance_checked,
    }
    if not sqc.passed:
        failure_set.add("STACKABLE_QC_FAILED")
        if "BONE_REDUCTION_CLEARANCE_VIOLATION" in sqc.failure_reasons:
            failure_set.add("BONE_REDUCTION_CLEARANCE_VIOLATION")

    # Build Tier 2 now using exact Wave20 SG-1 rim clearances from stackable_guide_qc.
    tier2: Optional[BoneReductionTierSpec] = None
    if inc_reduction:
        assert red_plane_origin is not None
        t2_lugs = _make_mating_lugs(
            chosen_sockets,
            tier_index=2,
            tier_tag="T2",
            seat_vec=seat_vec,
            boss_height_mm=cfg.interlock_lug_boss_height_mm,
        )
        tier2 = BoneReductionTierSpec(
            tier_id="tier2_bone_reduction",
            tier_index=2,
            enabled=True,
            seating_axis_lps=seat_unit,
            mating_lugs=t2_lugs,
            reduction_plane_origin_lps=_to_vec3_tuple(red_plane_origin),
            occlusal_normal_lps=occ_unit,
            reduction_plane_z_mm=_clean_zero(float(red_plane_origin[2])),
            cut_window_height_mm=cfg.reduction_cut_window_height_mm,
            cut_window_offset_from_datum_mm=_clean_zero(t2_offset_from_datum),
            cut_window_inner_lps=cut_inner,
            cut_window_outer_lps=cut_outer,
            tier_height_mm=_clean_zero(t2_height),
            stack_top_offset_mm=_clean_zero(foundation_h + t2_height),
            per_platform_reduction_clearance_mm=sqc.per_platform_reduction_clearance_mm,
            min_platform_reduction_clearance_mm=sqc.min_reduction_plane_clearance_mm,
        )

    # Step 7: Optional cross-contract QC via ivn.fixation_pin_qc when closed bone mesh is supplied.
    fp_qc_status = "NOT_RUN_NO_BONE_MESH"
    fp_qc_passed: Optional[bool] = None
    fp_qc_reasons: Tuple[str, ...] = ()
    fp_qc_summary: Optional[Dict[str, Any]] = None

    if bone_vertices_lps is not None and bone_faces is not None:
        if fixation_pin_thresholds is None:
            fp_th = FixationPinThresholds(
                min_pin_count=3,
                min_bone_engagement_mm=cfg.min_pin_bone_engagement_mm,
                max_lingual_protrusion_mm=cfg.max_pin_lingual_protrusion_mm,
                max_entry_skive_angle_deg=cfg.max_pin_entry_skive_angle_deg,
                min_implant_clearance_mm=cfg.min_pin_implant_clearance_mm,
                min_vital_structure_clearance_mm=cfg.min_pin_hazard_clearance_mm,
                min_inter_pin_clearance_mm=cfg.min_inter_pin_clearance_mm,
                min_pin_spread_span_mm=cfg.min_anchor_tripod_span_mm,
            )
            th_source = "config_derived_draft_ai"
        else:
            if type(fixation_pin_thresholds) is not FixationPinThresholds:
                raise StackableGuideCADError("fixation_pin_thresholds: INVALID_TYPE") from None
            fp_th = fixation_pin_thresholds
            th_source = "caller"
        try:
            fp_qc: FixationPinQC = evaluate_fixation_pin_qc(
                tuple(p.to_fixation_pin_qc_spec() for p in pin_plan.pins),
                bone_vertices_lps=bone_vertices_lps,
                bone_faces=bone_faces,
                planned_implants=tuple(imp.to_implant_obstacle_spec() for imp in implants),
                vital_structures=haz_polys,
                thresholds=fp_th,
                case_id=f"{clean_assembly_id}-FQC",
            )
        except FixationPinError as exc:
            raise StackableGuideCADError(f"fixation_pin_qc: {exc}") from None
        fp_qc_status = fp_qc.status
        fp_qc_passed = fp_qc.passed
        fp_reasons_set: Set[str] = set(fp_qc.failure_reasons)
        combined_vit_min = fp_qc.min_vital_structure_clearance_mm

        # Enforce caller QC vital-structure clearance limit across point hazards too (matching
        # polyline QC semantics) and report the combined measured minimum.
        if len(haz_pts) > 0:
            pt_min_clr: Optional[float] = None
            pt_violated = False
            for pin in pin_plan.pins:
                p_o = np.asarray(pin.entry_point_lps, dtype=np.float64)
                p_u = np.asarray(pin.axis_entry_to_tip_lps, dtype=np.float64)
                p_l = pin.sleeve_to_bone_offset_mm + pin.pin_length_mm + pin.drill_tip_overextend_mm
                p_r = pin.pin_diameter_mm / 2.0
                for hi in range(len(haz_pts)):
                    raw_sd = _cylinder_signed_distance_local(haz_pts[hi] - p_o, p_u, p_l, p_r) - float(haz_radii[hi])
                    d_h = 0.0 if raw_sd <= _CONTACT_TOL_MM else _clean_zero(raw_sd)
                    if pt_min_clr is None or d_h < pt_min_clr:
                        pt_min_clr = d_h
                    if not _clearance_passes(raw_sd, fp_th.min_vital_structure_clearance_mm):
                        pt_violated = True
            if pt_min_clr is not None:
                combined_vit_min = (
                    pt_min_clr if combined_vit_min is None else _clean_zero(min(combined_vit_min, pt_min_clr))
                )
            if pt_violated:
                fp_reasons_set.add("VITAL_STRUCTURE_CLEARANCE_VIOLATION")
                fp_qc_passed = False
                fp_qc_status = "FAIL"

        fp_qc_reasons = tuple(r for r in FIXATION_PIN_FAILURE_REASONS if r in fp_reasons_set)
        fp_qc_summary = {
            "status": fp_qc_status,
            "passed": fp_qc_passed,
            "failure_reasons": list(fp_qc_reasons),
            "thresholds_source": th_source,
            "bone_mesh_valid": fp_qc.bone_mesh_valid,
            "n_pins": fp_qc.n_pins,
            "min_bone_engagement_mm": fp_qc.min_bone_engagement_mm,
            "max_lingual_protrusion_mm": fp_qc.max_lingual_protrusion_mm,
            "max_entry_skive_angle_deg": fp_qc.max_entry_skive_angle_deg,
            "min_implant_clearance_mm": fp_qc.min_implant_clearance_mm,
            "min_vital_structure_clearance_mm": combined_vit_min,
            "min_inter_pin_clearance_mm": fp_qc.min_inter_pin_clearance_mm,
            "pin_spread_span_mm": fp_qc.pin_spread_span_mm,
        }
        if not fp_qc_passed:
            failure_set.add("FIXATION_PIN_QC_FAILED")

    ordered_failures = tuple(r for r in STACKABLE_ASSEMBLY_FAILURE_REASONS if r in failure_set)
    try:
        _validate_closed_failure_reasons(
            ordered_failures, _STACKABLE_ASSEMBLY_FAILURE_SET, field_name="failure_reasons"
        )
    except PhiF06GuardError as exc:
        raise StackableGuideCADError(str(exc)) from None

    passed = len(ordered_failures) == 0
    return StackableGuideAssembly(
        assembly_id=clean_assembly_id,
        status="PASS" if passed else "FAIL",
        passed=passed,
        preset_source=cfg.preset_source,
        seating_axis_lps=seat_unit,
        occlusal_normal_lps=occ_unit,
        interlock_seating_clearance_mm=interlock_clr,
        interlock_clearance_in_spec=clr_in_spec,
        anti_rotation_proof=anti_rot,
        base_foundation_tier=tier1,
        bone_reduction_tier=tier2,
        implant_drilling_tier=tier3,
        prosthetic_pickup_tier=tier4,
        phase_stack_heights_mm=phase_heights,
        total_stack_height_mm=total_stack_h,
        max_total_stack_height_mm=cfg.max_total_stack_height_mm,
        stackable_guide_qc_status=sqc.status,
        stackable_guide_qc_passed=sqc.passed,
        stackable_guide_qc_reasons=sqc.failure_reasons,
        stackable_guide_qc_summary=sqc_summary,
        fixation_pin_qc_status=fp_qc_status,
        fixation_pin_qc_passed=fp_qc_passed,
        fixation_pin_qc_reasons=fp_qc_reasons,
        fixation_pin_qc_summary=fp_qc_summary,
        pin_plan=pin_plan,
        reduction_plane_source=red_plane_source,
        failure_reasons=ordered_failures,
        warnings=tuple(warnings),
    )
