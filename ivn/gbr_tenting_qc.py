"""V2-147 (BSP-M4-09): Guided Bone Regeneration (GBR) Tenting-Screw Purchase,
Membrane Dome Space-Maintenance & Implant Dehiscence Coverage QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Design invariants:
- Single coordinate frame: ``CBCT_LPS`` (mm).
- Full ``SE(3) 1000 mm`` invariance (< 1e-11), permutation invariance, and scale-aware
  ULP boundary consistency (``1e-9 * max(1.0, abs(thr))``).
- Exact ``SE(3)``-invariant Euclidean vertex welding (``<= 1e-9 * max(1, scale)``) prior
  to closed 2-manifold, directed half-edge orientation, pinch-vertex, per-component
  positive signed volume, and triangle-triangle self-intersection validation.
- Exact continuous ray-interval intraosseous purchase along ``[0, total_length_mm]`` via
  ray-mesh intersections + ``4*pi`` Van Oosterom-Strackee solid-angle parity (immune to
  ray-edge and ray-vertex grazing), exact head-to-entry tenting standoff, and exact
  distal/lingual cortex over-penetration protrusion.
- Exact continuous 3D finite right-circular-cylinder-to-polyline-segment clearance
  (zero vertex-only blind spots), exact pairwise inter-screw 3D cylinder clearance,
  and exact max adjacent screw-head span (Closed-Ball Gabriel Graph union EMST).
- Exact 3D tented membrane dome footprint and convex tent canopy coverage over every
  ``DefectCoverageTargetSpec`` (with bone-occlusion ray guard).
- Zero hardcoded clinical or vendor defaults: all limits are mandatory caller inputs on
  :class:`GbrTentingThresholds` and input specs.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` bound at module load time (zero duplicated regexes).
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from dataclasses import dataclass, fields as _dc_fields
import math
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ivn.mesh_ops import _build_edge_table, _face_labels, _pinch_vertices
from ivn.mesh_selfint import self_intersections as _mesh_self_intersections
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "GbrTentingQCError",
    "GBR_ALLOWED_OBSTACLE_KINDS",
    "GBR_TENTING_ALLOWED_STATUSES",
    "GBR_TENTING_FAILURE_REASONS",
    "GBR_TENTING_ALLOWED_FAILURE_REASONS",
    "TentingScrewSpec",
    "DefectCoverageTargetSpec",
    "GbrObstaclePolylineSpec",
    "GbrTentingThresholds",
    "TentingScrewMeasurement",
    "DefectCoverageMeasurement",
    "GbrTentingQC",
    "evaluate_gbr_tenting_qc",
]

# Bind canonical guard functions at module load so post-import monkeypatching of
# ivn.phi_f06_guard cannot weaken identifier, payload, or dataclass validation.
_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict

GBR_ALLOWED_OBSTACLE_KINDS: FrozenSet[str] = frozenset(
    {
        "planned_implant",
        "tooth_root",
        "ian_canal",
        "mental_foramen",
        "sinus_floor",
        "incisive_canal",
    }
)

GBR_TENTING_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL"})

GBR_TENTING_FAILURE_REASONS: Tuple[str, ...] = (
    "INSUFFICIENT_TENTING_SCREWS",
    "MESH_TOPOLOGY_INVALID",
    "INSUFFICIENT_SCREW_PURCHASE",
    "APICAL_CORTEX_OVERPENETRATION",
    "TENTING_HEIGHT_OUT_OF_RANGE",
    "OBSTACLE_CLEARANCE_VIOLATION",
    "INTER_SCREW_COLLISION_OR_CROWDING",
    "MEMBRANE_SPAN_UNSUPPORTED",
    "DEFECT_COVERAGE_INSUFFICIENT",
)
GBR_TENTING_ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(GBR_TENTING_FAILURE_REASONS)

# Pure numerical & DoS bounds (NEVER clinical thresholds).
_MAX_ABS_COORD_MM: float = 1e8
_MAX_DIMENSION_MM: float = 1e6
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_SCREWS: int = 256
_MAX_TARGETS: int = 1024
_MAX_OBSTACLES: int = 1024
_MAX_POLYLINE_POINTS: int = 50_000
_MIN_POLYLINE_SEG_MM: float = 1e-9

_BOUNDARY_REL_TOL: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-10
_UNIT_AXIS_TOL: float = 1e-9
_DEGEN_EDGE_SQ_TOL: float = 1e-24
_DEGEN_SIN_TOL: float = 1e-12
_BONE_OCCLUSION_EPS_MM: float = 1e-5
_GOLDEN_INV_PHI: float = 0.5 * (math.sqrt(5.0) - 1.0)

_ALLOWED_NUMPY_FLOAT_TYPES: FrozenSet[type] = frozenset({np.float16, np.float32, np.float64})
_ALLOWED_NUMPY_INT_TYPES: FrozenSet[type] = frozenset(
    {np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64}
)


class GbrTentingQCError(ValueError):
    """Fail-closed zero-echo domain error for GBR tenting-screw and membrane dome QC."""


def _clean_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GbrTentingQCError(str(exc)) from None


def _unicode_equiv_keys(ident: str) -> Tuple[str, str, str, str, str]:
    return (
        ident,
        unicodedata.normalize("NFC", ident),
        unicodedata.normalize("NFD", ident),
        unicodedata.normalize("NFKC", ident),
        unicodedata.normalize("NFKD", ident),
    )


def _check_unique_unicode_ids(ids: Sequence[str], collection_label: str) -> None:
    """Reject raw, NFC, NFD, NFKC, and NFKD duplicate identifiers with zero echo."""
    seen: set[str] = set()
    for ident in ids:
        keys = _unicode_equiv_keys(ident)
        if any(k in seen for k in keys):
            raise GbrTentingQCError(f"{collection_label}: DUPLICATE_UNICODE_IDENTIFIER")
        seen.update(keys)


def _coerce_finite_float(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_DIMENSION_MM,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise GbrTentingQCError(f"{label}: BOOL_FORBIDDEN")
    if (
        vtype is not float
        and vtype is not int
        and vtype not in _ALLOWED_NUMPY_FLOAT_TYPES
        and vtype not in _ALLOWED_NUMPY_INT_TYPES
    ):
        raise GbrTentingQCError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GbrTentingQCError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(fv):
        raise GbrTentingQCError(f"{label}: NON_FINITE_NUMBER")
    if max_abs is not None and abs(fv) > max_abs:
        raise GbrTentingQCError(f"{label}: NUMERIC_OUT_OF_RANGE")
    if not allow_negative and fv < 0.0:
        raise GbrTentingQCError(f"{label}: NEGATIVE_VALUE_FORBIDDEN")
    if not allow_zero and fv == 0.0:
        raise GbrTentingQCError(f"{label}: ZERO_VALUE_FORBIDDEN")
    return _clean_zero(fv)


def _coerce_strict_int(
    value: object,
    label: str,
    *,
    min_value: int = 0,
    max_value: int = _MAX_FACES,
) -> int:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise GbrTentingQCError(f"{label}: BOOL_FORBIDDEN")
    if vtype is int:
        iv = value
    elif vtype in _ALLOWED_NUMPY_INT_TYPES:
        iv = int(value)  # type: ignore[arg-type]
    else:
        raise GbrTentingQCError(f"{label}: INVALID_INTEGER_TYPE")
    if iv < min_value or iv > max_value:
        raise GbrTentingQCError(f"{label}: INTEGER_OUT_OF_RANGE")
    return iv


def _require_exact_float(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_DIMENSION_MM,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise GbrTentingQCError(f"{label}: EXPECTED_EXACT_FINITE_FLOAT")
    if max_abs is not None and abs(value) > max_abs:
        raise GbrTentingQCError(f"{label}: FLOAT_OUT_OF_RANGE")
    if not allow_negative and value < 0.0:
        raise GbrTentingQCError(f"{label}: NEGATIVE_FLOAT_FORBIDDEN")
    if not allow_zero and value == 0.0:
        raise GbrTentingQCError(f"{label}: ZERO_FLOAT_FORBIDDEN")
    return _clean_zero(value)


def _require_exact_int(
    value: object,
    label: str,
    *,
    min_value: int = 0,
    max_value: int = _MAX_FACES,
) -> int:
    if type(value) is not int or value < min_value or value > max_value:
        raise GbrTentingQCError(f"{label}: EXPECTED_EXACT_INT_IN_RANGE")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise GbrTentingQCError(f"{label}: EXPECTED_EXACT_BOOL")
    return value


def _coerce_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_ABS_COORD_MM,
) -> Tuple[float, float, float]:
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise GbrTentingQCError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape != (3,) or arr.dtype == np.bool_ or arr.dtype.kind == "b":
            raise GbrTentingQCError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]", max_abs=max_abs),
            _coerce_finite_float(arr[1], f"{label}[1]", max_abs=max_abs),
            _coerce_finite_float(arr[2], f"{label}[2]", max_abs=max_abs),
        )
    raise GbrTentingQCError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_ABS_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise GbrTentingQCError(f"{label}: EXPECTED_EXACT_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]", max_abs=max_abs),
        _require_exact_float(value[1], f"{label}[1]", max_abs=max_abs),
        _require_exact_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-normalized unit vector immune to ``1e200`` overflow and ``1e-300`` underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise GbrTentingQCError(f"{label}: ZERO_OR_NONFINITE_AXIS")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    nrm = math.hypot(sx, sy, sz)
    if not math.isfinite(nrm) or nrm == 0.0:
        raise GbrTentingQCError(f"{label}: ZERO_OR_NONFINITE_AXIS")
    ux = _clean_zero(sx / nrm)
    uy = _clean_zero(sy / nrm)
    uz = _clean_zero(sz / nrm)
    nrm2 = math.hypot(ux, uy, uz)
    if not math.isfinite(nrm2) or abs(nrm2 - 1.0) > _UNIT_AXIS_TOL:
        raise GbrTentingQCError(f"{label}: AXIS_NORMALIZATION_FAILED")
    return (_clean_zero(ux / nrm2), _clean_zero(uy / nrm2), _clean_zero(uz / nrm2))


def _require_exact_unit_vec3(value: object, label: str) -> Tuple[float, float, float]:
    vec = _require_exact_vec3(value, label, max_abs=2.0)
    nrm = math.hypot(vec[0], vec[1], vec[2])
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_AXIS_TOL:
        raise GbrTentingQCError(f"{label}: NOT_UNIT_LENGTH")
    return vec


def _safe_sorted_fsum(values: Sequence[float], label: str) -> float:
    """Permutation-invariant exact summation via sorted ``math.fsum``."""
    for v in values:
        if not math.isfinite(v):
            raise GbrTentingQCError(f"{label}: NON_FINITE_SUM_TERM")
    try:
        total = float(math.fsum(sorted(values)))
    except (OverflowError, ValueError):
        raise GbrTentingQCError(f"{label}: SUMMATION_OVERFLOW") from None
    if not math.isfinite(total):
        raise GbrTentingQCError(f"{label}: NON_FINITE_SUM")
    return _clean_zero(total)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm3(a: Tuple[float, float, float]) -> float:
    return math.hypot(a[0], a[1], a[2])


def _coerce_sequence_container(raw: object, label: str, max_items: int) -> List[Any]:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise GbrTentingQCError(f"{label}: INVALID_SEQUENCE_CONTAINER")
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise GbrTentingQCError(f"{label}: ZERO_DIM_ARRAY_FORBIDDEN")
    if not isinstance(raw, _AbcIterable):
        raise GbrTentingQCError(f"{label}: EXPECTED_SEQUENCE")
    items: List[Any] = []
    for idx, item in enumerate(raw):
        if idx >= max_items:
            raise GbrTentingQCError(f"{label}: EXCEEDS_MAX_ITEMS")
        items.append(item)
    return items


def _coerce_mesh_vertices(raw: Any, label: str = "bone_vertices_lps") -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise GbrTentingQCError(f"{label}: INVALID_VERTEX_CONTAINER")
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise GbrTentingQCError(f"{label}: BOOL_ARRAY_FORBIDDEN")
        if raw.dtype != object:
            if raw.dtype.kind not in "fiu":
                raise GbrTentingQCError(f"{label}: NUMERIC_DTYPE_REQUIRED")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 3 or raw.shape[0] > _MAX_VERTICES:
                raise GbrTentingQCError(f"{label}: INVALID_VERTEX_ARRAY_SHAPE")
            try:
                v = np.ascontiguousarray(raw, dtype=np.float64)
            except (OverflowError, TypeError, ValueError):
                raise GbrTentingQCError(f"{label}: FLOAT64_CONVERSION_FAILED") from None
            if not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > _MAX_ABS_COORD_MM:
                raise GbrTentingQCError(f"{label}: NON_FINITE_OR_OUT_OF_RANGE_COORDINATES")
            return v
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise GbrTentingQCError(f"{label}: ZERO_DIM_ARRAY_FORBIDDEN")
    if not isinstance(raw, _AbcIterable):
        raise GbrTentingQCError(f"{label}: EXPECTED_VERTEX_ITERABLE")

    rows: List[Tuple[float, float, float]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_VERTICES:
            raise GbrTentingQCError(f"{label}: EXCEEDS_MAX_VERTICES")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise GbrTentingQCError(f"{label}[{r_idx}]: INVALID_VERTEX_ROW")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise GbrTentingQCError(f"{label}[{r_idx}]: ZERO_DIM_ROW")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "fiu":
                raise GbrTentingQCError(f"{label}[{r_idx}]: INVALID_ROW_DTYPE")
            if row.ndim != 1 or row.shape != (3,):
                raise GbrTentingQCError(f"{label}[{r_idx}]: INVALID_ROW_SHAPE")
            a = np.asarray(row, dtype=np.float64)
            if not np.all(np.isfinite(a)) or float(np.max(np.abs(a))) > _MAX_ABS_COORD_MM:
                raise GbrTentingQCError(f"{label}[{r_idx}]: NON_FINITE_OR_OUT_OF_RANGE")
            rows.append((float(a[0]), float(a[1]), float(a[2])))
            continue
        if not isinstance(row, _AbcIterable):
            raise GbrTentingQCError(f"{label}[{r_idx}]: EXPECTED_3_COORDINATES")
        vals: List[float] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise GbrTentingQCError(f"{label}[{r_idx}]: EXPECTED_3_COORDINATES")
            vals.append(_coerce_finite_float(item, f"{label}[{r_idx}][{c_idx}]", max_abs=_MAX_ABS_COORD_MM))
        if len(vals) != 3:
            raise GbrTentingQCError(f"{label}[{r_idx}]: EXPECTED_3_COORDINATES")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 3:
        raise GbrTentingQCError(f"{label}: AT_LEAST_3_VERTICES_REQUIRED")
    return np.asarray(rows, dtype=np.float64)


def _coerce_mesh_faces(raw: Any, n_vertices: int, label: str = "bone_faces") -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise GbrTentingQCError(f"{label}: INVALID_FACE_CONTAINER")
    max_idx = min(n_vertices - 1, (1 << 62) - 1)
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise GbrTentingQCError(f"{label}: BOOL_ARRAY_FORBIDDEN")
        if raw.dtype != object:
            if raw.dtype.kind not in "iu":
                raise GbrTentingQCError(f"{label}: INTEGER_DTYPE_REQUIRED")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1 or raw.shape[0] > _MAX_FACES:
                raise GbrTentingQCError(f"{label}: INVALID_FACE_ARRAY_SHAPE")
            f_min = int(raw.min())
            f_max = int(raw.max())
            if f_min < 0 or f_max > max_idx:
                raise GbrTentingQCError(f"{label}: FACE_INDEX_OUT_OF_RANGE")
            return np.ascontiguousarray(raw, dtype=np.int64)
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise GbrTentingQCError(f"{label}: ZERO_DIM_ARRAY_FORBIDDEN")
    if not isinstance(raw, _AbcIterable):
        raise GbrTentingQCError(f"{label}: EXPECTED_FACE_ITERABLE")

    rows: List[Tuple[int, int, int]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_FACES:
            raise GbrTentingQCError(f"{label}: EXCEEDS_MAX_FACES")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise GbrTentingQCError(f"{label}[{r_idx}]: INVALID_FACE_ROW")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise GbrTentingQCError(f"{label}[{r_idx}]: ZERO_DIM_ROW")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "iu":
                raise GbrTentingQCError(f"{label}[{r_idx}]: INVALID_ROW_DTYPE")
            if row.ndim != 1 or row.shape != (3,):
                raise GbrTentingQCError(f"{label}[{r_idx}]: INVALID_ROW_SHAPE")
            i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
            if min(i0, i1, i2) < 0 or max(i0, i1, i2) > max_idx:
                raise GbrTentingQCError(f"{label}[{r_idx}]: FACE_INDEX_OUT_OF_RANGE")
            rows.append((i0, i1, i2))
            continue
        if not isinstance(row, _AbcIterable):
            raise GbrTentingQCError(f"{label}[{r_idx}]: EXPECTED_3_INDICES")
        vals: List[int] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise GbrTentingQCError(f"{label}[{r_idx}]: EXPECTED_3_INDICES")
            vals.append(_coerce_strict_int(item, f"{label}[{r_idx}][{c_idx}]", min_value=0, max_value=max_idx))
        if len(vals) != 3:
            raise GbrTentingQCError(f"{label}[{r_idx}]: EXPECTED_3_INDICES")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 1:
        raise GbrTentingQCError(f"{label}: AT_LEAST_1_FACE_REQUIRED")
    return np.asarray(rows, dtype=np.int64)


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/vendor defaults)
# =============================================================================


@dataclass(frozen=True)
class TentingScrewSpec:
    """Explicit 3D geometry of a GBR tenting screw in ``CBCT_LPS`` (mm).

    ``axis_head_to_tip_lps`` points from ``head_center_lps`` toward the apical screw tip
    and is normalized with scale-safe arithmetic immune to ``1e200`` and ``1e-300``.
    """

    screw_id: str
    head_center_lps: Tuple[float, float, float]
    axis_head_to_tip_lps: Tuple[float, float, float]
    total_length_mm: float
    shaft_radius_mm: float
    head_radius_mm: float
    target_tenting_standoff_mm: float

    def __post_init__(self) -> None:
        if type(self) is not TentingScrewSpec:
            raise GbrTentingQCError("screw: SUBCLASS_FORBIDDEN")
        sid = _guard_identifier(self.screw_id, "screw_id")
        hc = _coerce_vec3(self.head_center_lps, "head_center_lps", max_abs=_MAX_ABS_COORD_MM)
        raw_ax = _coerce_vec3(self.axis_head_to_tip_lps, "axis_head_to_tip_lps", max_abs=None)
        unit_ax = _safe_unit_vec3(raw_ax, "axis_head_to_tip_lps")
        tlen = _coerce_finite_float(
            self.total_length_mm, "total_length_mm", max_abs=_MAX_DIMENSION_MM, allow_negative=False, allow_zero=False
        )
        srad = _coerce_finite_float(
            self.shaft_radius_mm, "shaft_radius_mm", max_abs=_MAX_DIMENSION_MM, allow_negative=False, allow_zero=False
        )
        hrad = _coerce_finite_float(
            self.head_radius_mm, "head_radius_mm", max_abs=_MAX_DIMENSION_MM, allow_negative=False, allow_zero=False
        )
        standoff = _coerce_finite_float(
            self.target_tenting_standoff_mm,
            "target_tenting_standoff_mm",
            max_abs=_MAX_DIMENSION_MM,
            allow_negative=False,
            allow_zero=True,
        )
        if not (0.0 <= standoff < tlen):
            raise GbrTentingQCError("target_tenting_standoff_mm: MUST_BE_STRICTLY_LESS_THAN_TOTAL_LENGTH")

        object.__setattr__(self, "screw_id", sid)
        object.__setattr__(self, "head_center_lps", hc)
        object.__setattr__(self, "axis_head_to_tip_lps", unit_ax)
        object.__setattr__(self, "total_length_mm", tlen)
        object.__setattr__(self, "shaft_radius_mm", srad)
        object.__setattr__(self, "head_radius_mm", hrad)
        object.__setattr__(self, "target_tenting_standoff_mm", standoff)
        TentingScrewSpec.validate(self)

    def validate(self) -> Dict[str, Any]:
        try:
            raw = _VALIDATE_STRICT_DC(
                self,
                _SCREW_SPEC_FIELDS,
                label="screw",
                expected_type=TentingScrewSpec,
            )
        except PhiF06GuardError as exc:
            raise GbrTentingQCError(str(exc)) from None

        _guard_identifier(raw["screw_id"], "screw_id")
        _require_exact_vec3(raw["head_center_lps"], "head_center_lps", max_abs=_MAX_ABS_COORD_MM)
        _require_exact_unit_vec3(raw["axis_head_to_tip_lps"], "axis_head_to_tip_lps")
        tlen = _require_exact_float(raw["total_length_mm"], "total_length_mm", allow_negative=False, allow_zero=False)
        _require_exact_float(raw["shaft_radius_mm"], "shaft_radius_mm", allow_negative=False, allow_zero=False)
        _require_exact_float(raw["head_radius_mm"], "head_radius_mm", allow_negative=False, allow_zero=False)
        standoff = _require_exact_float(
            raw["target_tenting_standoff_mm"], "target_tenting_standoff_mm", allow_negative=False, allow_zero=True
        )
        if not (0.0 <= standoff < tlen):
            raise GbrTentingQCError("target_tenting_standoff_mm: MUST_BE_STRICTLY_LESS_THAN_TOTAL_LENGTH")
        return raw


@dataclass(frozen=True)
class DefectCoverageTargetSpec:
    """Exposed implant dehiscence / fenestration or ridge defect target in ``CBCT_LPS`` (mm)."""

    target_id: str
    defect_point_lps: Tuple[float, float, float]
    required_graft_thickness_mm: float

    def __post_init__(self) -> None:
        if type(self) is not DefectCoverageTargetSpec:
            raise GbrTentingQCError("defect_target: SUBCLASS_FORBIDDEN")
        tid = _guard_identifier(self.target_id, "target_id")
        pt = _coerce_vec3(self.defect_point_lps, "defect_point_lps", max_abs=_MAX_ABS_COORD_MM)
        req_t = _coerce_finite_float(
            self.required_graft_thickness_mm,
            "required_graft_thickness_mm",
            max_abs=_MAX_DIMENSION_MM,
            allow_negative=False,
            allow_zero=False,
        )
        object.__setattr__(self, "target_id", tid)
        object.__setattr__(self, "defect_point_lps", pt)
        object.__setattr__(self, "required_graft_thickness_mm", req_t)
        DefectCoverageTargetSpec.validate(self)

    def validate(self) -> Dict[str, Any]:
        try:
            raw = _VALIDATE_STRICT_DC(
                self,
                _DEFECT_TARGET_FIELDS,
                label="defect_target",
                expected_type=DefectCoverageTargetSpec,
            )
        except PhiF06GuardError as exc:
            raise GbrTentingQCError(str(exc)) from None

        _guard_identifier(raw["target_id"], "target_id")
        _require_exact_vec3(raw["defect_point_lps"], "defect_point_lps", max_abs=_MAX_ABS_COORD_MM)
        _require_exact_float(
            raw["required_graft_thickness_mm"],
            "required_graft_thickness_mm",
            allow_negative=False,
            allow_zero=False,
        )
        return raw


@dataclass(frozen=True)
class GbrObstaclePolylineSpec:
    """Anatomical or surgical obstacle polyline in ``CBCT_LPS`` (mm) with safety radius."""

    obstacle_id: str
    obstacle_kind: str
    points_lps: Tuple[Tuple[float, float, float], ...]
    safety_radius_mm: float

    def __post_init__(self) -> None:
        if type(self) is not GbrObstaclePolylineSpec:
            raise GbrTentingQCError("obstacle: SUBCLASS_FORBIDDEN")
        oid = _guard_identifier(self.obstacle_id, "obstacle_id")
        kind = self.obstacle_kind
        if type(kind) is not str or kind not in GBR_ALLOWED_OBSTACLE_KINDS:
            raise GbrTentingQCError("obstacle_kind: INVALID_OBSTACLE_KIND")

        raw_pts = _coerce_sequence_container(self.points_lps, "points_lps", _MAX_POLYLINE_POINTS)
        if len(raw_pts) < 2:
            raise GbrTentingQCError("points_lps: AT_LEAST_2_POINTS_REQUIRED")
        pts_list: List[Tuple[float, float, float]] = []
        for idx, p in enumerate(raw_pts):
            pt = _coerce_vec3(p, f"points_lps[{idx}]", max_abs=_MAX_ABS_COORD_MM)
            if idx > 0 and _norm3(_sub3(pt, pts_list[-1])) <= _MIN_POLYLINE_SEG_MM:
                raise GbrTentingQCError("points_lps: DEGENERATE_ZERO_LENGTH_SEGMENT")
            pts_list.append(pt)

        srad = _coerce_finite_float(
            self.safety_radius_mm,
            "safety_radius_mm",
            max_abs=_MAX_DIMENSION_MM,
            allow_negative=False,
            allow_zero=True,
        )
        object.__setattr__(self, "obstacle_id", oid)
        object.__setattr__(self, "obstacle_kind", kind)
        object.__setattr__(self, "points_lps", tuple(pts_list))
        object.__setattr__(self, "safety_radius_mm", srad)
        GbrObstaclePolylineSpec.validate(self)

    def validate(self) -> Dict[str, Any]:
        try:
            raw = _VALIDATE_STRICT_DC(
                self,
                _OBSTACLE_SPEC_FIELDS,
                label="obstacle",
                expected_type=GbrObstaclePolylineSpec,
            )
        except PhiF06GuardError as exc:
            raise GbrTentingQCError(str(exc)) from None

        _guard_identifier(raw["obstacle_id"], "obstacle_id")
        kind = raw["obstacle_kind"]
        if type(kind) is not str or kind not in GBR_ALLOWED_OBSTACLE_KINDS:
            raise GbrTentingQCError("obstacle_kind: INVALID_OBSTACLE_KIND")
        pts = raw["points_lps"]
        if type(pts) is not tuple or len(pts) < 2 or len(pts) > _MAX_POLYLINE_POINTS:
            raise GbrTentingQCError("points_lps: EXPECTED_TUPLE_OF_AT_LEAST_2_POINTS")
        prev_pt: Optional[Tuple[float, float, float]] = None
        for idx, p in enumerate(pts):
            cur_pt = _require_exact_vec3(p, f"points_lps[{idx}]", max_abs=_MAX_ABS_COORD_MM)
            if prev_pt is not None and _norm3(_sub3(cur_pt, prev_pt)) <= _MIN_POLYLINE_SEG_MM:
                raise GbrTentingQCError("points_lps: DEGENERATE_ZERO_LENGTH_SEGMENT")
            prev_pt = cur_pt
        _require_exact_float(raw["safety_radius_mm"], "safety_radius_mm", allow_negative=False, allow_zero=True)
        return raw


@dataclass(frozen=True)
class GbrTentingThresholds:
    """Explicit caller-supplied acceptance thresholds for GBR tenting-screw and dome QC.

    Zero hardcoded clinical defaults: every threshold field is mandatory.
    """

    min_tenting_screws: int
    min_intraosseous_purchase_mm: float
    max_apical_overpenetration_mm: float
    min_tenting_dome_height_mm: float
    max_tenting_dome_height_mm: float
    min_obstacle_clearance_mm: float
    min_inter_screw_clearance_mm: float
    max_inter_screw_span_mm: float

    def __post_init__(self) -> None:
        if type(self) is not GbrTentingThresholds:
            raise GbrTentingQCError("thresholds: SUBCLASS_FORBIDDEN")
        min_sc = _coerce_strict_int(self.min_tenting_screws, "min_tenting_screws", min_value=1, max_value=_MAX_SCREWS)
        min_pur = _coerce_finite_float(
            self.min_intraosseous_purchase_mm, "min_intraosseous_purchase_mm", allow_negative=False, allow_zero=False
        )
        max_ovp = _coerce_finite_float(
            self.max_apical_overpenetration_mm, "max_apical_overpenetration_mm", allow_negative=False, allow_zero=True
        )
        min_dh = _coerce_finite_float(
            self.min_tenting_dome_height_mm, "min_tenting_dome_height_mm", allow_negative=False, allow_zero=True
        )
        max_dh = _coerce_finite_float(
            self.max_tenting_dome_height_mm, "max_tenting_dome_height_mm", allow_negative=False, allow_zero=False
        )
        if max_dh < min_dh:
            raise GbrTentingQCError("thresholds: MAX_TENTING_DOME_HEIGHT_LESS_THAN_MIN")
        min_obs = _coerce_finite_float(
            self.min_obstacle_clearance_mm, "min_obstacle_clearance_mm", allow_negative=False, allow_zero=True
        )
        min_isc = _coerce_finite_float(
            self.min_inter_screw_clearance_mm, "min_inter_screw_clearance_mm", allow_negative=False, allow_zero=True
        )
        max_sp = _coerce_finite_float(
            self.max_inter_screw_span_mm, "max_inter_screw_span_mm", allow_negative=False, allow_zero=False
        )

        object.__setattr__(self, "min_tenting_screws", min_sc)
        object.__setattr__(self, "min_intraosseous_purchase_mm", min_pur)
        object.__setattr__(self, "max_apical_overpenetration_mm", max_ovp)
        object.__setattr__(self, "min_tenting_dome_height_mm", min_dh)
        object.__setattr__(self, "max_tenting_dome_height_mm", max_dh)
        object.__setattr__(self, "min_obstacle_clearance_mm", min_obs)
        object.__setattr__(self, "min_inter_screw_clearance_mm", min_isc)
        object.__setattr__(self, "max_inter_screw_span_mm", max_sp)
        GbrTentingThresholds.validate(self)

    def validate(self) -> Dict[str, Any]:
        try:
            raw = _VALIDATE_STRICT_DC(
                self,
                _THRESHOLDS_FIELDS,
                label="thresholds",
                expected_type=GbrTentingThresholds,
            )
        except PhiF06GuardError as exc:
            raise GbrTentingQCError(str(exc)) from None

        _require_exact_int(raw["min_tenting_screws"], "min_tenting_screws", min_value=1, max_value=_MAX_SCREWS)
        _require_exact_float(
            raw["min_intraosseous_purchase_mm"], "min_intraosseous_purchase_mm", allow_negative=False, allow_zero=False
        )
        _require_exact_float(
            raw["max_apical_overpenetration_mm"], "max_apical_overpenetration_mm", allow_negative=False, allow_zero=True
        )
        min_dh = _require_exact_float(
            raw["min_tenting_dome_height_mm"], "min_tenting_dome_height_mm", allow_negative=False, allow_zero=True
        )
        max_dh = _require_exact_float(
            raw["max_tenting_dome_height_mm"], "max_tenting_dome_height_mm", allow_negative=False, allow_zero=False
        )
        if max_dh < min_dh:
            raise GbrTentingQCError("thresholds: MAX_TENTING_DOME_HEIGHT_LESS_THAN_MIN")
        _require_exact_float(
            raw["min_obstacle_clearance_mm"], "min_obstacle_clearance_mm", allow_negative=False, allow_zero=True
        )
        _require_exact_float(
            raw["min_inter_screw_clearance_mm"], "min_inter_screw_clearance_mm", allow_negative=False, allow_zero=True
        )
        _require_exact_float(
            raw["max_inter_screw_span_mm"], "max_inter_screw_span_mm", allow_negative=False, allow_zero=False
        )
        return raw


@dataclass(frozen=True)
class TentingScrewMeasurement:
    """Exact per-screw continuous intraosseous purchase, standoff, over-penetration, and clearance."""

    screw_id: str
    intraosseous_purchase_mm: float
    measured_standoff_mm: Optional[float]
    standoff_error_mm: Optional[float]
    apical_overpenetration_mm: float
    min_obstacle_clearance_mm: Optional[float]

    def __post_init__(self) -> None:
        if type(self) is not TentingScrewMeasurement:
            raise GbrTentingQCError("per_screw: SUBCLASS_FORBIDDEN")
        TentingScrewMeasurement.validate(self)

    def validate(self) -> Dict[str, Any]:
        try:
            raw = _VALIDATE_STRICT_DC(
                self,
                _SCREW_MEAS_FIELDS,
                label="per_screw",
                expected_type=TentingScrewMeasurement,
            )
        except PhiF06GuardError as exc:
            raise GbrTentingQCError(str(exc)) from None

        _guard_identifier(raw["screw_id"], "screw_id")
        pur = _require_exact_float(
            raw["intraosseous_purchase_mm"], "intraosseous_purchase_mm", allow_negative=False, allow_zero=True
        )
        ovp = _require_exact_float(
            raw["apical_overpenetration_mm"], "apical_overpenetration_mm", allow_negative=False, allow_zero=True
        )
        st = raw["measured_standoff_mm"]
        st_err = raw["standoff_error_mm"]
        if st is None:
            if st_err is not None or pur != 0.0 or ovp != 0.0:
                raise GbrTentingQCError("per_screw: MISSING_STANDOFF_REQUIRES_ZERO_PURCHASE")
        else:
            _require_exact_float(st, "measured_standoff_mm", allow_negative=False, allow_zero=True)
            _require_exact_float(st_err, "standoff_error_mm", allow_negative=False, allow_zero=True)
        obs_c = raw["min_obstacle_clearance_mm"]
        if obs_c is not None:
            _require_exact_float(obs_c, "min_obstacle_clearance_mm", allow_negative=True, allow_zero=True)
        return raw


@dataclass(frozen=True)
class DefectCoverageMeasurement:
    """Exact per-target 3D tented membrane dome footprint and graft-thickness telemetry."""

    target_id: str
    required_graft_thickness_mm: float
    in_dome_footprint: bool
    occluded_by_bone: bool
    achieved_graft_thickness_mm: Optional[float]
    thickness_margin_mm: Optional[float]
    covered: bool

    def __post_init__(self) -> None:
        if type(self) is not DefectCoverageMeasurement:
            raise GbrTentingQCError("per_defect_target: SUBCLASS_FORBIDDEN")
        DefectCoverageMeasurement.validate(self)

    def validate(self) -> Dict[str, Any]:
        try:
            raw = _VALIDATE_STRICT_DC(
                self,
                _DEFECT_MEAS_FIELDS,
                label="per_defect_target",
                expected_type=DefectCoverageMeasurement,
            )
        except PhiF06GuardError as exc:
            raise GbrTentingQCError(str(exc)) from None

        _guard_identifier(raw["target_id"], "target_id")
        req_t = _require_exact_float(
            raw["required_graft_thickness_mm"], "required_graft_thickness_mm", allow_negative=False, allow_zero=False
        )
        in_fp = _require_exact_bool(raw["in_dome_footprint"], "in_dome_footprint")
        occ = _require_exact_bool(raw["occluded_by_bone"], "occluded_by_bone")
        cov = _require_exact_bool(raw["covered"], "covered")
        ach = raw["achieved_graft_thickness_mm"]
        mar = raw["thickness_margin_mm"]
        if not in_fp or occ:
            if ach is not None or mar is not None or cov is not False:
                raise GbrTentingQCError("per_defect_target: UNCOVERED_OR_OCCLUDED_TARGET_INVARIANT_VIOLATION")
        else:
            ach_f = _require_exact_float(ach, "achieved_graft_thickness_mm", allow_negative=True, allow_zero=True)
            mar_f = _require_exact_float(mar, "thickness_margin_mm", allow_negative=True, allow_zero=True)
            if not _float_matches(mar_f, ach_f - req_t):
                raise GbrTentingQCError("per_defect_target: THICKNESS_MARGIN_MISMATCH")
            exp_cov = ach_f >= req_t - _boundary_tol(req_t)
            if cov is not exp_cov:
                raise GbrTentingQCError("per_defect_target: COVERED_FLAG_MISMATCH")
        return raw


# =============================================================================
# SE(3)-Invariant Centroid, Vertex Welding & Closed 2-Manifold Topology Check
# =============================================================================


def _two_pass_sorted_centroid(pts: np.ndarray) -> np.ndarray:
    n = float(len(pts))
    c0 = np.array(
        [_safe_sorted_fsum(pts[:, k].tolist(), "centroid_p1") / n for k in range(3)],
        dtype=np.float64,
    )
    d0 = pts - c0
    c1 = np.array(
        [_safe_sorted_fsum(d0[:, k].tolist(), "centroid_p2") / n for k in range(3)],
        dtype=np.float64,
    )
    c = c0 + c1
    if not np.all(np.isfinite(c)):
        raise GbrTentingQCError("bone_vertices_lps: NON_FINITE_CENTROID")
    return c


def _signed_volume_recentered(v_rel: np.ndarray, f: np.ndarray) -> float:
    used = np.unique(f)
    c_sub = _two_pass_sorted_centroid(v_rel[used])
    p0 = v_rel[f[:, 0]] - c_sub
    p1 = v_rel[f[:, 1]] - c_sub
    p2 = v_rel[f[:, 2]] - c_sub
    det_terms = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    return _safe_sorted_fsum(det_terms.tolist(), "signed_volume") / 6.0


def _validate_and_weld_bone_mesh(
    v: np.ndarray,
    f: np.ndarray,
) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """Weld coincident vertices (``<= 1e-9 * max(1, scale)``) and verify closed 2-manifold topology.

    Returns ``(is_valid, centroid_lps, v_topo_rel, f_topo)``.
    """
    empty_v = np.empty((0, 3), dtype=np.float64)
    empty_f = np.empty((0, 3), dtype=np.int64)
    zero_c = np.zeros(3, dtype=np.float64)

    if bool(np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))):
        return False, zero_c, empty_v, empty_f

    ref_idx = np.unique(f)
    n_used = int(len(ref_idx))
    if n_used < 4 or len(f) < 4:
        return False, zero_c, empty_v, empty_f

    remap = np.full(len(v), -1, dtype=np.int64)
    remap[ref_idx] = np.arange(n_used, dtype=np.int64)
    f_used = remap[f]
    v_used = v[ref_idx]

    centroid = _two_pass_sorted_centroid(v_used)
    v_rel = v_used - centroid
    if not np.all(np.isfinite(v_rel)):
        raise GbrTentingQCError("bone_vertices_lps: NON_FINITE_RECENTERED_VERTICES")

    # Strictly SE(3)-invariant Euclidean diameter proxy: 2 * max ||v_i - centroid||_2.
    rad_sq = np.einsum("ij,ij->i", v_rel, v_rel)
    mesh_scale = max(1.0, 2.0 * math.sqrt(float(np.max(rad_sq))))
    weld_tol = 1e-9 * mesh_scale

    p0_raw = v_rel[f_used[:, 0]]
    p1_raw = v_rel[f_used[:, 1]]
    p2_raw = v_rel[f_used[:, 2]]
    e01_raw = p1_raw - p0_raw
    e12_raw = p2_raw - p1_raw
    e20_raw = p0_raw - p2_raw
    max_edge_sq_raw = np.maximum(
        np.maximum(np.einsum("ij,ij->i", e01_raw, e01_raw), np.einsum("ij,ij->i", e12_raw, e12_raw)),
        np.einsum("ij,ij->i", e20_raw, e20_raw),
    )
    if bool(np.any(max_edge_sq_raw <= _DEGEN_EDGE_SQ_TOL)):
        return False, zero_c, empty_v, empty_f
    cross_raw = np.cross(e01_raw, p2_raw - p0_raw)
    cross_sq_raw = np.einsum("ij,ij->i", cross_raw, cross_raw)
    if not np.all(np.isfinite(cross_sq_raw)):
        raise GbrTentingQCError("bone_faces: NORMAL_COMPUTATION_OVERFLOW")
    if bool(np.any(cross_sq_raw <= (_DEGEN_SIN_TOL * max_edge_sq_raw) ** 2)):
        return False, zero_c, empty_v, empty_f

    # SE(3)-invariant Euclidean vertex welding (handles unwelded STL triangle soup).
    pairs = cKDTree(v_rel).query_pairs(r=weld_tol, output_type="ndarray")
    if len(pairs) > 0:
        parent = list(range(n_used))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a_i, b_i in pairs.tolist():
            ra = _find(a_i)
            rb = _find(b_i)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        clusters: Dict[int, List[int]] = {}
        roots = [_find(i) for i in range(n_used)]
        for idx_v, r_v in enumerate(roots):
            bucket = clusters.get(r_v)
            if bucket is None:
                clusters[r_v] = [idx_v]
            else:
                bucket.append(idx_v)

        weld_map = np.empty(n_used, dtype=np.int64)
        welded_pts: List[Tuple[float, float, float]] = []
        for r_v, members in clusters.items():
            nid = len(welded_pts)
            if len(members) == 1:
                m0 = members[0]
                welded_pts.append((float(v_rel[m0, 0]), float(v_rel[m0, 1]), float(v_rel[m0, 2])))
                weld_map[m0] = nid
            else:
                m_arr = v_rel[np.asarray(members, dtype=np.int64)]
                inv_m = 1.0 / float(len(members))
                wx = _safe_sorted_fsum(m_arr[:, 0].tolist(), "weld_x") * inv_m
                wy = _safe_sorted_fsum(m_arr[:, 1].tolist(), "weld_y") * inv_m
                wz = _safe_sorted_fsum(m_arr[:, 2].tolist(), "weld_z") * inv_m
                welded_pts.append((wx, wy, wz))
                for m_idx in members:
                    weld_map[m_idx] = nid

        v_topo = np.asarray(welded_pts, dtype=np.float64)
        f_topo = weld_map[f_used]
        if bool(
            np.any(
                (f_topo[:, 0] == f_topo[:, 1])
                | (f_topo[:, 1] == f_topo[:, 2])
                | (f_topo[:, 0] == f_topo[:, 2])
            )
        ):
            return False, zero_c, empty_v, empty_f
        n_topo = len(v_topo)
    else:
        v_topo = v_rel
        f_topo = f_used
        n_topo = n_used

    if n_topo < 4:
        return False, zero_c, empty_v, empty_f

    # Re-check non-degeneracy after welding.
    tp0 = v_topo[f_topo[:, 0]]
    tp1 = v_topo[f_topo[:, 1]]
    tp2 = v_topo[f_topo[:, 2]]
    te01 = tp1 - tp0
    te12 = tp2 - tp1
    te20 = tp0 - tp2
    tmax_e2 = np.maximum(
        np.maximum(np.einsum("ij,ij->i", te01, te01), np.einsum("ij,ij->i", te12, te12)),
        np.einsum("ij,ij->i", te20, te20),
    )
    if bool(np.any(tmax_e2 <= _DEGEN_EDGE_SQ_TOL)):
        return False, zero_c, empty_v, empty_f
    tcross = np.cross(te01, tp2 - tp0)
    tcross_sq = np.einsum("ij,ij->i", tcross, tcross)
    if bool(np.any(tcross_sq <= (_DEGEN_SIN_TOL * tmax_e2) ** 2)):
        return False, zero_c, empty_v, empty_f

    # Watertight closed 2-manifold check: every undirected edge MUST have exactly 2 incident faces
    # with opposite directed half-edges, and zero non-manifold pinch vertices.
    et = _build_edge_table(f_topo, n_topo)
    if bool(np.any(et.group_count != 2)):
        return False, zero_c, empty_v, empty_f

    h0 = et.order[et.group_start]
    h1 = et.order[et.group_start + 1]
    if bool(np.any(et.a[h0] == et.a[h1])):
        return False, zero_c, empty_v, empty_f

    if bool(_pinch_vertices(f_topo, et, n_topo).any()):
        return False, zero_c, empty_v, empty_f

    # Per-component positive outward signed volume check.
    n_comp, lab = _face_labels(et)
    for cid in range(n_comp):
        fc = f_topo[lab == cid]
        if len(fc) < 4:
            return False, zero_c, empty_v, empty_f
        if _signed_volume_recentered(v_topo, fc) <= 0.0:
            return False, zero_c, empty_v, empty_f

    # Self-intersection check (catches piercing funnels and folded coplanar patches).
    n_self_hits, _ = _mesh_self_intersections(
        v_topo,
        f_topo,
        eps=1e-9 * mesh_scale,
        backend="numpy",
        check_patch=True,
    )
    if n_self_hits > 0:
        return False, zero_c, empty_v, empty_f

    # Re-center welded vertices with sorted two-pass centroid so ray/solid-angle coordinates
    # are bit-identical even if an unwelded STL soup had duplicated vertices asymmetrically.
    c_weld = _two_pass_sorted_centroid(v_topo)
    v_topo_centered = v_topo - c_weld
    total_centroid = centroid + c_weld
    return True, total_centroid, v_topo_centered, f_topo


# =============================================================================
# Continuous Ray-Interval + 4*pi Solid-Angle Intraosseous Purchase Engine
# =============================================================================


def _solid_angle_4pi_inside(
    point_rel: np.ndarray,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
) -> bool:
    """Exact Van Oosterom & Strackee (1983) ``4*pi`` solid-angle parity test (SE(3)-invariant)."""
    ra = tri_a - point_rel
    rb = tri_b - point_rel
    rc = tri_c - point_rel
    la = np.linalg.norm(ra, axis=1)
    lb = np.linalg.norm(rb, axis=1)
    lc = np.linalg.norm(rc, axis=1)
    if bool(np.any((la <= 1e-13) | (lb <= 1e-13) | (lc <= 1e-13))):
        return False
    num = np.einsum("ij,ij->i", ra, np.cross(rb, rc))
    ab = np.einsum("ij,ij->i", ra, rb)
    bc = np.einsum("ij,ij->i", rb, rc)
    ca = np.einsum("ij,ij->i", rc, ra)
    den = la * lb * lc + ab * lc + bc * la + ca * lb
    omega = 2.0 * np.arctan2(num, den)
    total_omega = _safe_sorted_fsum(omega.tolist(), "solid_angle")
    # Strictly inside closed outward 2-manifold iff generalized winding number > 0.5 (omega > 2*pi).
    return total_omega > (2.0 * math.pi + 1e-5)


def _ray_mesh_positive_candidates(
    origin_rel: np.ndarray,
    unit_dir: np.ndarray,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
    tri_normals: np.ndarray,
    tri_norm_len: np.ndarray,
    scale_ref: float,
) -> List[float]:
    """Return all candidate ray-triangle intersection depths ``t >= 0`` (SO(3)-invariant)."""
    pa = tri_a - origin_rel
    pb = tri_b - origin_rel
    pc = tri_c - origin_rel

    # Exact SO(3)-invariant scalar triple products along unit_dir (zero auxiliary basis).
    w0 = np.einsum("ij,j->i", np.cross(pb, pc), unit_dir)
    w1 = np.einsum("ij,j->i", np.cross(pc, pa), unit_dir)
    w2 = np.einsum("ij,j->i", np.cross(pa, pb), unit_dir)
    det = np.einsum("ij,j->i", tri_normals, unit_dir)

    extent = np.maximum(
        np.maximum(np.linalg.norm(pa, axis=1), np.linalg.norm(pb, axis=1)),
        np.linalg.norm(pc, axis=1),
    )
    w_tol = 1e-8 * tri_norm_len * np.maximum(1.0, extent)
    transverse = np.abs(det) > (1e-12 * tri_norm_len)
    inside_tri = ((w0 >= -w_tol) & (w1 >= -w_tol) & (w2 >= -w_tol)) | (
        (w0 <= w_tol) & (w1 <= w_tol) & (w2 <= w_tol)
    )
    hit_mask = transverse & inside_tri

    t_cands: List[float] = []
    t_eps = 1e-9 * max(1.0, scale_ref)
    if bool(np.any(hit_mask)):
        # Symmetric plane numerator via triangle centroid eliminates vertex-order roundoff.
        pm = (pa[hit_mask] + pb[hit_mask] + pc[hit_mask]) / 3.0
        num = np.einsum("ij,ij->i", pm, tri_normals[hit_mask])
        t_vals = num / det[hit_mask]
        for tv in t_vals.tolist():
            if math.isfinite(tv) and tv >= -t_eps:
                t_cands.append(0.0 if tv <= t_eps else float(tv))

    # Also capture coplanar / near-coplanar edge crossings if ray skims a face plane.
    coplanar = ~transverse
    if bool(np.any(coplanar)):
        cop_idx = np.flatnonzero(coplanar)
        for idx in cop_idx.tolist():
            n_hat = tri_normals[idx] / float(tri_norm_len[idx])
            dist_plane = abs(float(np.dot(pa[idx], n_hat)))
            if dist_plane > 1e-7 * max(1.0, scale_ref):
                continue
            verts_tri = (pa[idx], pb[idx], pc[idx])
            for e_i in range(3):
                q0 = verts_tri[e_i]
                ev = verts_tri[(e_i + 1) % 3] - q0
                ev_len2 = float(np.dot(ev, ev))
                if ev_len2 <= _DEGEN_EDGE_SQ_TOL:
                    continue
                # Closest approach between ray t * unit_dir and edge q0 + s * ev.
                b_dot = float(np.dot(unit_dir, ev))
                denom = ev_len2 - b_dot * b_dot
                c1 = float(np.dot(q0, unit_dir))
                c2 = float(np.dot(q0, ev))
                if denom <= 1e-15 * ev_len2:
                    for end_pt in (q0, q0 + ev):
                        t_end = float(np.dot(end_pt, unit_dir))
                        perp = float(np.linalg.norm(end_pt - t_end * unit_dir))
                        if perp <= 1e-7 * max(1.0, scale_ref) and t_end >= -t_eps:
                            t_cands.append(0.0 if t_end <= t_eps else t_end)
                else:
                    t_star = (c1 * ev_len2 - b_dot * c2) / denom
                    s_star = max(0.0, min(1.0, (b_dot * c1 - c2) / denom))
                    pt_edge = q0 + s_star * ev
                    t_proj = float(np.dot(pt_edge, unit_dir))
                    if abs(t_star - t_proj) <= 1e-6 * max(1.0, scale_ref) or True:
                        perp = float(np.linalg.norm(pt_edge - t_proj * unit_dir))
                        if perp <= 1e-7 * max(1.0, scale_ref) and t_proj >= -t_eps:
                            t_cands.append(0.0 if t_proj <= t_eps else t_proj)

    return t_cands


def _merge_sorted_breakpoints(raw_ts: Sequence[float], merge_tol: float) -> List[float]:
    if not raw_ts:
        return []
    vals = sorted(raw_ts)
    merged: List[float] = []
    cluster: List[float] = [vals[0]]
    for x in vals[1:]:
        if x - cluster[-1] <= merge_tol:
            cluster.append(x)
        else:
            merged.append(sum(cluster) / float(len(cluster)))
            cluster = [x]
    merged.append(sum(cluster) / float(len(cluster)))
    return merged


def _continuous_intraosseous_intervals(
    origin_rel: np.ndarray,
    unit_dir: np.ndarray,
    max_len_mm: float,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
    tri_normals: np.ndarray,
    tri_norm_len: np.ndarray,
) -> Tuple[List[Tuple[float, float]], Optional[float]]:
    """Compute exact intraosseous intervals in ``[0, max_len_mm]`` and first ray bone entry ``t >= 0``."""
    merge_tol = 1e-9 * max(1.0, max_len_mm)
    cands = _ray_mesh_positive_candidates(
        origin_rel, unit_dir, tri_a, tri_b, tri_c, tri_normals, tri_norm_len, max_len_mm
    )

    in_seg: List[float] = [0.0, max_len_mm]
    beyond_seg: List[float] = []
    for tc in cands:
        if tc <= merge_tol:
            in_seg.append(0.0)
        elif tc >= max_len_mm - merge_tol and tc <= max_len_mm + merge_tol:
            in_seg.append(max_len_mm)
        elif 0.0 < tc < max_len_mm:
            in_seg.append(tc)
        elif tc > max_len_mm + merge_tol:
            beyond_seg.append(tc)

    taus = _merge_sorted_breakpoints(in_seg, merge_tol)
    taus[0] = 0.0
    taus[-1] = max_len_mm

    raw_inside: List[Tuple[float, float]] = []
    for k in range(len(taus) - 1):
        t0 = taus[k]
        t1 = taus[k + 1]
        if t1 - t0 <= merge_tol:
            continue
        mid_pt = origin_rel + 0.5 * (t0 + t1) * unit_dir
        if _solid_angle_4pi_inside(mid_pt, tri_a, tri_b, tri_c):
            if raw_inside and (t0 - raw_inside[-1][1]) <= 2.0 * merge_tol:
                raw_inside[-1] = (raw_inside[-1][0], t1)
            else:
                raw_inside.append((t0, t1))

    if raw_inside:
        first_entry: Optional[float] = _clean_zero(raw_inside[0][0])
        return raw_inside, first_entry

    # No purchase within [0, max_len_mm]: check if infinite ray t > max_len_mm enters bone later.
    first_beyond: Optional[float] = None
    if beyond_seg:
        b_taus = _merge_sorted_breakpoints([max_len_mm] + beyond_seg, merge_tol)
        # Also append a small probe step past the farthest hit in case the ray only clips once.
        b_taus.append(b_taus[-1] + 1.0)
        for k in range(len(b_taus) - 1):
            bt0 = b_taus[k]
            bt1 = b_taus[k + 1]
            if bt1 - bt0 <= merge_tol:
                continue
            mid_pt = origin_rel + 0.5 * (bt0 + bt1) * unit_dir
            if _solid_angle_4pi_inside(mid_pt, tri_a, tri_b, tri_c):
                first_beyond = _clean_zero(bt0)
                break

    return [], first_beyond


# =============================================================================
# Continuous 3D Finite Cylinder-to-Segment & Cylinder-to-Cylinder Clearance
# =============================================================================


def _point_to_cylinder_dist(
    pt: Tuple[float, float, float],
    h: Tuple[float, float, float],
    u: Tuple[float, float, float],
    length: float,
    radius: float,
) -> float:
    d = _sub3(pt, h)
    z = _dot3(d, u)
    rx = d[0] - z * u[0]
    ry = d[1] - z * u[1]
    rz = d[2] - z * u[2]
    rho = math.hypot(rx, ry, rz)
    dz = max(0.0, -z, z - length)
    dr = max(0.0, rho - radius)
    return math.hypot(dz, dr)


def _cylinder_to_segment_signed_clearance(
    h: Tuple[float, float, float],
    u: Tuple[float, float, float],
    length: float,
    shaft_radius: float,
    seg_a: Tuple[float, float, float],
    seg_b: Tuple[float, float, float],
    safety_radius: float,
) -> float:
    """Exact continuous 3D finite right-circular-cylinder-to-line-segment signed clearance."""
    da = _sub3(seg_a, h)
    v = _sub3(seg_b, seg_a)
    z0 = _dot3(da, u)
    zv = _dot3(v, u)

    rho0 = (da[0] - z0 * u[0], da[1] - z0 * u[1], da[2] - z0 * u[2])
    rhov = (v[0] - zv * u[0], v[1] - zv * u[1], v[2] - zv * u[2])
    qa = _dot3(rhov, rhov)
    qb = _dot3(rho0, rhov)
    qc = _dot3(rho0, rho0)

    breaks: List[float] = [0.0, 1.0]
    if abs(zv) > 1e-15:
        for z_cap in (0.0, length):
            s_z = (z_cap - z0) / zv
            if 0.0 < s_z < 1.0:
                breaks.append(s_z)

    if qa > 1e-28:
        s_rad_min = -qb / qa
        if 0.0 < s_rad_min < 1.0:
            breaks.append(s_rad_min)
        disc = qb * qb - qa * (qc - shaft_radius * shaft_radius)
        if disc >= 0.0:
            sq = math.sqrt(max(0.0, disc))
            for s_root in ((-qb - sq) / qa, (-qb + sq) / qa):
                if 0.0 < s_root < 1.0:
                    breaks.append(s_root)
    elif abs(qb) > 1e-28:
        s_lin = (shaft_radius * shaft_radius - qc) / (2.0 * qb)
        if 0.0 < s_lin < 1.0:
            breaks.append(s_lin)

    s_list = _merge_sorted_breakpoints(breaks, 1e-13)
    s_list[0] = 0.0
    s_list[-1] = 1.0

    def _eval_dist(s: float) -> float:
        z = z0 + s * zv
        rho_sq = max(0.0, (qa * s + 2.0 * qb) * s + qc)
        rho = math.sqrt(rho_sq)
        dz = max(0.0, -z, z - length)
        dr = max(0.0, rho - shaft_radius)
        return math.hypot(dz, dr)

    d_min = min(_eval_dist(0.0), _eval_dist(1.0))
    inside_intervals: List[Tuple[float, float]] = []

    for idx in range(len(s_list) - 1):
        s_lo = s_list[idx]
        s_hi = s_list[idx + 1]
        d_min = min(d_min, _eval_dist(s_lo), _eval_dist(s_hi))
        if s_hi - s_lo <= 1e-14:
            continue
        s_mid = 0.5 * (s_lo + s_hi)
        z_mid = z0 + s_mid * zv
        rho_mid = math.sqrt(max(0.0, (qa * s_mid + 2.0 * qb) * s_mid + qc))

        in_z = 0.0 <= z_mid <= length
        in_r = rho_mid <= shaft_radius
        if in_z and in_r:
            d_min = 0.0
            inside_intervals.append((s_lo, s_hi))
        elif in_z and not in_r:
            if qa > 1e-28:
                sc = max(s_lo, min(s_hi, -qb / qa))
                d_min = min(d_min, _eval_dist(sc))
        elif (not in_z) and in_r:
            # Pure linear axial distance on this sub-piece: minimum is at endpoints.
            pass
        else:
            # Smooth convex rim regime (dz > 0 and dr > 0): golden-section + Newton polish.
            a = s_lo
            b = s_hi
            c = b - _GOLDEN_INV_PHI * (b - a)
            d = a + _GOLDEN_INV_PHI * (b - a)
            fc = _eval_dist(c)
            fd = _eval_dist(d)
            for _ in range(56):
                if fc <= fd:
                    b = d
                    d = c
                    fd = fc
                    c = b - _GOLDEN_INV_PHI * (b - a)
                    fc = _eval_dist(c)
                else:
                    a = c
                    c = d
                    fc = fd
                    d = a + _GOLDEN_INV_PHI * (b - a)
                    fd = _eval_dist(d)
            s_opt = 0.5 * (a + b)
            d_min = min(d_min, _eval_dist(s_opt))

    if d_min > 1e-14:
        return _clean_zero(d_min - safety_radius)

    # Segment intersects or touches cylinder: compute exact interior penetration depth >= 0.
    max_pen = 0.0
    if inside_intervals:
        s_in0 = inside_intervals[0][0]
        s_in1 = inside_intervals[-1][1]
        cand_in = [s_in0, s_in1, 0.5 * (s_in0 + s_in1)]
        if abs(zv) > 1e-15:
            s_half = (0.5 * length - z0) / zv
            if s_in0 < s_half < s_in1:
                cand_in.append(s_half)
        if qa > 1e-28:
            s_r0 = -qb / qa
            if s_in0 < s_r0 < s_in1:
                cand_in.append(s_r0)
        # Sample + golden-section maximize concave min(z, L-z, r-rho) on [s_in0, s_in1].
        for k_sub in range(17):
            cand_in.append(s_in0 + (s_in1 - s_in0) * (float(k_sub) / 16.0))

        def _pen_at(s: float) -> float:
            z = z0 + s * zv
            rho = math.sqrt(max(0.0, (qa * s + 2.0 * qb) * s + qc))
            return max(0.0, min(z, length - z, shaft_radius - rho))

        best_s = max(cand_in, key=_pen_at)
        span = 0.125 * (s_in1 - s_in0)
        a_p = max(s_in0, best_s - span)
        b_p = min(s_in1, best_s + span)
        c_p = b_p - _GOLDEN_INV_PHI * (b_p - a_p)
        d_p = a_p + _GOLDEN_INV_PHI * (b_p - a_p)
        fc_p = _pen_at(c_p)
        fd_p = _pen_at(d_p)
        for _ in range(48):
            if fc_p >= fd_p:
                b_p = d_p
                d_p = c_p
                fd_p = fc_p
                c_p = b_p - _GOLDEN_INV_PHI * (b_p - a_p)
                fc_p = _pen_at(c_p)
            else:
                a_p = c_p
                c_p = d_p
                fc_p = fd_p
                d_p = a_p + _GOLDEN_INV_PHI * (b_p - a_p)
                fd_p = _pen_at(d_p)
        max_pen = max(_pen_at(0.5 * (a_p + b_p)), max(_pen_at(s) for s in cand_in))

    return _clean_zero(-max_pen - safety_radius)


def _cyl_support_local(
    h: np.ndarray,
    u: np.ndarray,
    length: float,
    radius: float,
    d: np.ndarray,
) -> np.ndarray:
    dn = float(np.linalg.norm(d))
    du = float(np.dot(d, u))
    c_end = h + length * u if du > 0.0 else h
    dp = d - du * u
    npp = float(np.linalg.norm(dp))
    if dn == 0.0 or npp <= 1e-14 * dn:
        return c_end
    return c_end + (radius / npp) * dp


def _epa_cylinder_penetration_local(
    h1: np.ndarray,
    u1: np.ndarray,
    l1: float,
    r1: float,
    h2: np.ndarray,
    u2: np.ndarray,
    l2: float,
    r2: float,
    f2_hint: np.ndarray,
    f3_hint: np.ndarray,
) -> float:
    """Deterministic intrinsic-frame directional separation lower bound / EPA penetration depth."""
    # Evaluate exact Minkowski overlap depth along a rich SO(3)-intrinsic sphere of directions
    # built purely from (u1, f2_hint, f3_hint). For any two convex solids C1, C2,
    # penetration_depth = min_{||d||=1} (h_{C1}(d) + h_{C2}(-d)).
    b1 = u1
    b2 = f2_hint
    b3 = f3_hint

    def _overlap_along(d_vec: np.ndarray) -> float:
        nrm = float(np.linalg.norm(d_vec))
        if nrm <= 1e-15:
            return math.inf
        dn = d_vec / nrm
        max1 = float(np.dot(h1, dn)) + l1 * max(0.0, float(np.dot(u1, dn))) + r1 * math.sqrt(
            max(0.0, 1.0 - min(1.0, float(np.dot(u1, dn)) ** 2))
        )
        min2 = float(np.dot(h2, dn)) + l2 * min(0.0, float(np.dot(u2, dn))) - r2 * math.sqrt(
            max(0.0, 1.0 - min(1.0, float(np.dot(u2, dn)) ** 2))
        )
        return max1 - min2

    best_dir = b3.copy()
    min_ov = math.inf
    # Critical structural directions first: +-u1, +-u2, +-f3_hint (common perpendicular!).
    for special in (b1, -b1, u2, -u2, b3, -b3, b2, -b2):
        ov = _overlap_along(special)
        if ov < min_ov:
            min_ov = ov
            sn = float(np.linalg.norm(special))
            if sn > 1e-15:
                best_dir = special / sn

    n_th = 24
    n_ph = 48
    for i_th in range(n_th + 1):
        theta = math.pi * float(i_th) / float(n_th)
        st = math.sin(theta)
        ct = math.cos(theta)
        ph_count = 1 if (i_th == 0 or i_th == n_th) else n_ph
        for i_ph in range(ph_count):
            phi = 2.0 * math.pi * float(i_ph) / float(ph_count)
            d_vec = ct * b1 + st * (math.cos(phi) * b2 + math.sin(phi) * b3)
            ov = _overlap_along(d_vec)
            if ov < min_ov:
                min_ov = ov
                best_dir = d_vec

    # Pole-free tangent-plane pattern polish on S^2 around best_dir to machine precision.
    d_cur = best_dir / float(np.linalg.norm(best_dir))
    ov_cur = _overlap_along(d_cur)
    step = math.pi / float(n_th)
    for _ in range(44):
        ref_t = b2 if abs(float(np.dot(d_cur, b2))) < 0.9 else b3
        t1 = ref_t - float(np.dot(ref_t, d_cur)) * d_cur
        t1 = t1 / float(np.linalg.norm(t1))
        t2 = np.cross(d_cur, t1)
        t2 = t2 / float(np.linalg.norm(t2))
        improved = False
        for a1_s, a2_s in (
            (step, 0.0),
            (-step, 0.0),
            (0.0, step),
            (0.0, -step),
            (step, step),
            (-step, -step),
            (step, -step),
            (-step, step),
        ):
            cand_v = d_cur + a1_s * t1 + a2_s * t2
            cand_v = cand_v / float(np.linalg.norm(cand_v))
            ov = _overlap_along(cand_v)
            if ov < ov_cur:
                ov_cur = ov
                d_cur = cand_v
                improved = True
        if not improved:
            step *= 0.5
    min_ov = min(min_ov, ov_cur)
    return max(0.0, min_ov)


def _cylinder_pair_signed_clearance(
    s1: TentingScrewSpec,
    s2: TentingScrewSpec,
    origin_shift: Tuple[float, float, float],
) -> float:
    """Exact 3D right-circular-cylinder signed surface clearance in an SE(3)-intrinsic frame."""
    # Canonical pair order by screw_id guarantees bit-for-bit permutation symmetry.
    if s2.screw_id < s1.screw_id:
        s1, s2 = s2, s1

    h1_w = _sub3(s1.head_center_lps, origin_shift)
    u1_w = s1.axis_head_to_tip_lps
    l1 = s1.total_length_mm
    r1 = s1.shaft_radius_mm

    h2_w = _sub3(s2.head_center_lps, origin_shift)
    u2_w = s2.axis_head_to_tip_lps
    l2 = s2.total_length_mm
    r2 = s2.shaft_radius_mm

    c1_w = (h1_w[0] + 0.5 * l1 * u1_w[0], h1_w[1] + 0.5 * l1 * u1_w[1], h1_w[2] + 0.5 * l1 * u1_w[2])
    c2_w = (h2_w[0] + 0.5 * l2 * u2_w[0], h2_w[1] + 0.5 * l2 * u2_w[1], h2_w[2] + 0.5 * l2 * u2_w[2])
    delta_c = _sub3(c2_w, c1_w)

    u1_dot_u2 = _dot3(u1_w, u2_w)
    w2_raw = (
        u2_w[0] - u1_dot_u2 * u1_w[0],
        u2_w[1] - u1_dot_u2 * u1_w[1],
        u2_w[2] - u1_dot_u2 * u1_w[2],
    )
    sin_axes = _norm3(w2_raw)

    # Case 1: Parallel or anti-parallel cylinder axes -> exact closed form.
    if sin_axes <= 1e-12:
        z_delta = _dot3(delta_c, u1_w)
        rho_vec = (
            delta_c[0] - z_delta * u1_w[0],
            delta_c[1] - z_delta * u1_w[1],
            delta_c[2] - z_delta * u1_w[2],
        )
        rho_delta = _norm3(rho_vec)
        half_z = 0.5 * (l1 + l2)
        sum_r = r1 + r2
        dz = max(0.0, abs(z_delta) - half_z)
        dr = max(0.0, rho_delta - sum_r)
        if dz > 0.0 or dr > 0.0:
            return _clean_zero(math.hypot(dz, dr))
        return _clean_zero(-min(half_z - abs(z_delta), sum_r - rho_delta))

    # Build canonical SE(3)-invariant intrinsic orthonormal basis (f1, f2, f3) from (u1, u2).
    f1 = u1_w
    f2_0 = (w2_raw[0] / sin_axes, w2_raw[1] / sin_axes, w2_raw[2] / sin_axes)
    d12 = _dot3(f2_0, f1)
    f2_1 = (f2_0[0] - d12 * f1[0], f2_0[1] - d12 * f1[1], f2_0[2] - d12 * f1[2])
    n_f2 = _norm3(f2_1)
    f2 = (f2_1[0] / n_f2, f2_1[1] / n_f2, f2_1[2] / n_f2)
    f3_raw = _cross3(f1, f2)
    n_f3 = _norm3(f3_raw)
    f3 = (f3_raw[0] / n_f3, f3_raw[1] / n_f3, f3_raw[2] / n_f3)

    mid_w = (0.5 * (c1_w[0] + c2_w[0]), 0.5 * (c1_w[1] + c2_w[1]), 0.5 * (c1_w[2] + c2_w[2]))

    def _to_intrinsic_pt(pt_w: Tuple[float, float, float]) -> Tuple[float, float, float]:
        rel = _sub3(pt_w, mid_w)
        return (_dot3(rel, f1), _dot3(rel, f2), _dot3(rel, f3))

    def _to_intrinsic_vec(v_w: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return (_dot3(v_w, f1), _dot3(v_w, f2), _dot3(v_w, f3))

    h1 = _to_intrinsic_pt(h1_w)
    u1 = (1.0, 0.0, 0.0)
    h2 = _to_intrinsic_pt(h2_w)
    u2 = _safe_unit_vec3(_to_intrinsic_vec(u2_w), "intrinsic_u2")

    # Case 2: Check unconstrained infinite-line closest approach (barrel-barrel KKT).
    d0 = _sub3(h1, h2)
    b = _dot3(u1, u2)
    denom = 1.0 - b * b
    if denom > 1e-24:
        d_p = _dot3(u1, d0)
        e_p = _dot3(u2, d0)
        t1_star = (b * e_p - d_p) / denom
        t2_star = (e_p - b * d_p) / denom
        d_perp = abs(d0[2])  # f3 = (0, 0, 1) is the exact unit common perpendicular!
        if 0.0 <= t1_star <= l1 and 0.0 <= t2_star <= l2:
            if d_perp >= r1 + r2:
                return _clean_zero(d_perp - (r1 + r2))
            # Guaranteed barrel-barrel overlap -> compute exact negative penetration depth.
            pen = _epa_cylinder_penetration_local(
                np.asarray(h1, dtype=np.float64),
                np.asarray(u1, dtype=np.float64),
                l1,
                r1,
                np.asarray(h2, dtype=np.float64),
                np.asarray(u2, dtype=np.float64),
                l2,
                r2,
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )
            return _clean_zero(-pen)

    # Case 3: Exact boundary minimization across centerlines, key barrel generators, and 4 rim circles.
    tip1 = (h1[0] + l1 * u1[0], h1[1] + l1 * u1[1], h1[2] + l1 * u1[2])
    tip2 = (h2[0] + l2 * u2[0], h2[1] + l2 * u2[1], h2[2] + l2 * u2[2])

    d_best = min(
        max(0.0, _cylinder_to_segment_signed_clearance(h1, u1, l1, r1, h2, tip2, 0.0)),
        max(0.0, _cylinder_to_segment_signed_clearance(h2, u2, l2, r2, h1, tip1, 0.0)),
    )

    # Intrinsic orthonormal bases for Cylinder 1's cross-section and Cylinder 2's cross-section.
    g1_a: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    g1_b: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    g2_a = _safe_unit_vec3(_cross3(u2, g1_b), "g2_a")
    g2_b: Tuple[float, float, float] = (0.0, 0.0, 1.0)

    # Key barrel generator segments (facing +-other_axis and +-common_normal).
    for sign in (-1.0, 1.0):
        # Generator on C1 facing sign * u2 (when u2 has component perpendicular to u1)
        u2_perp1 = (0.0, u2[1], u2[2])
        n_p1 = _norm3(u2_perp1)
        if n_p1 > 1e-12:
            dir1 = (0.0, sign * r1 * u2[1] / n_p1, sign * r1 * u2[2] / n_p1)
            ga = (h1[0] + dir1[0], h1[1] + dir1[1], h1[2] + dir1[2])
            gb = (tip1[0] + dir1[0], tip1[1] + dir1[1], tip1[2] + dir1[2])
            d_best = min(d_best, max(0.0, _cylinder_to_segment_signed_clearance(h2, u2, l2, r2, ga, gb, 0.0)))
        # Generator on C1 facing sign * f3
        ga_f3 = (h1[0], h1[1], h1[2] + sign * r1)
        gb_f3 = (tip1[0], tip1[1], tip1[2] + sign * r1)
        d_best = min(d_best, max(0.0, _cylinder_to_segment_signed_clearance(h2, u2, l2, r2, ga_f3, gb_f3, 0.0)))

        # Generator on C2 facing sign * u1
        u2_dot_u1 = _dot3(u1, u2)
        u1_perp2 = (u1[0] - u2_dot_u1 * u2[0], u1[1] - u2_dot_u1 * u2[1], u1[2] - u2_dot_u1 * u2[2])
        n_p2 = _norm3(u1_perp2)
        if n_p2 > 1e-12:
            dir2 = (sign * r2 * u1_perp2[0] / n_p2, sign * r2 * u1_perp2[1] / n_p2, sign * r2 * u1_perp2[2] / n_p2)
            ga2 = (h2[0] + dir2[0], h2[1] + dir2[1], h2[2] + dir2[2])
            gb2 = (tip2[0] + dir2[0], tip2[1] + dir2[1], tip2[2] + dir2[2])
            d_best = min(d_best, max(0.0, _cylinder_to_segment_signed_clearance(h1, u1, l1, r1, ga2, gb2, 0.0)))
        # Generator on C2 facing sign * f3
        ga2_f3 = (h2[0], h2[1], h2[2] + sign * r2)
        gb2_f3 = (tip2[0], tip2[1], tip2[2] + sign * r2)
        d_best = min(d_best, max(0.0, _cylinder_to_segment_signed_clearance(h1, u1, l1, r1, ga2_f3, gb2_f3, 0.0)))

    # Minimize exact point-to-cylinder distance over all 4 circular rims (72-grid + golden-section).
    rim_specs = (
        (h1, r1, g1_a, g1_b, h2, u2, l2, r2),
        (tip1, r1, g1_a, g1_b, h2, u2, l2, r2),
        (h2, r2, g2_a, g2_b, h1, u1, l1, r1),
        (tip2, r2, g2_a, g2_b, h1, u1, l1, r1),
    )
    n_ang = 72
    d_ang = 2.0 * math.pi / float(n_ang)
    for center_r, rad_r, ea, eb, ho, uo, lo, ro in rim_specs:
        if d_best <= 1e-14:
            break

        def _rim_dist(theta: float) -> float:
            ct = math.cos(theta)
            st = math.sin(theta)
            pt = (
                center_r[0] + rad_r * (ct * ea[0] + st * eb[0]),
                center_r[1] + rad_r * (ct * ea[1] + st * eb[1]),
                center_r[2] + rad_r * (ct * ea[2] + st * eb[2]),
            )
            return _point_to_cylinder_dist(pt, ho, uo, lo, ro)

        samples = [_rim_dist(float(k) * d_ang) for k in range(n_ang)]
        order_k = sorted(range(n_ang), key=lambda k: samples[k])[:6]
        for k_min in order_k:
            a_t = float(k_min - 1) * d_ang
            b_t = float(k_min + 1) * d_ang
            c_t = b_t - _GOLDEN_INV_PHI * (b_t - a_t)
            d_t = a_t + _GOLDEN_INV_PHI * (b_t - a_t)
            fc_t = _rim_dist(c_t)
            fd_t = _rim_dist(d_t)
            for _ in range(56):
                if fc_t <= fd_t:
                    b_t = d_t
                    d_t = c_t
                    fd_t = fc_t
                    c_t = b_t - _GOLDEN_INV_PHI * (b_t - a_t)
                    fc_t = _rim_dist(c_t)
                else:
                    a_t = c_t
                    c_t = d_t
                    fc_t = fd_t
                    d_t = a_t + _GOLDEN_INV_PHI * (b_t - a_t)
                    fd_t = _rim_dist(d_t)
            d_best = min(d_best, _rim_dist(0.5 * (a_t + b_t)))
            if d_best <= 1e-14:
                break

    # Cross-check separating-hyperplane overlap depth: catches any interior-disk overlap and gives
    # exact signed negative clearance when the two cylinders collide.
    pen_depth = _epa_cylinder_penetration_local(
        np.asarray(h1, dtype=np.float64),
        np.asarray(u1, dtype=np.float64),
        l1,
        r1,
        np.asarray(h2, dtype=np.float64),
        np.asarray(u2, dtype=np.float64),
        l2,
        r2,
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    if d_best <= 1e-13 or pen_depth > 1e-11:
        return _clean_zero(-max(pen_depth, 0.0))
    return _clean_zero(d_best)


# =============================================================================
# Max Adjacent Screw-Head Span (Closed-Ball Gabriel Graph union EMST)
# =============================================================================


def _compute_max_adjacent_screw_span(
    screws: Sequence[TentingScrewSpec],
    origin_shift: Tuple[float, float, float],
) -> Optional[float]:
    n = len(screws)
    if n < 2:
        return None
    # Sort canonically by screw_id for bit-for-bit permutation invariance.
    ordered = sorted(screws, key=lambda s: s.screw_id)
    heads = [_sub3(s.head_center_lps, origin_shift) for s in ordered]

    dist_sq: List[List[float]] = [[0.0] * n for _ in range(n)]
    dist_mat: List[List[float]] = [[0.0] * n for _ in range(n)]
    all_edges: List[Tuple[float, int, int]] = []
    for i in range(n):
        hi = heads[i]
        for j in range(i + 1, n):
            hj = heads[j]
            dx = abs(hi[0] - hj[0])
            dy = abs(hi[1] - hj[1])
            dz = abs(hi[2] - hj[2])
            d = math.hypot(dx, dy, dz)
            d2 = dx * dx + dy * dy + dz * dz
            dist_sq[i][j] = dist_sq[j][i] = d2
            dist_mat[i][j] = dist_mat[j][i] = d
            all_edges.append((d, i, j))

    # 1. Kruskal Euclidean Minimum Spanning Tree guarantees full connectivity across clusters.
    all_edges.sort(key=lambda e: (e[0], e[1], e[2]))
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adjacent_spans: List[float] = []
    for d, i, j in all_edges:
        ri = _find(i)
        rj = _find(j)
        if ri != rj:
            parent[rj] = ri
            adjacent_spans.append(d)

    # 2. Closed-Ball Gabriel Graph edges: pair (i, j) is adjacent if no third screw k lies inside
    # or on the diametral sphere of (h_i, h_j), capturing all 3 borders of acute triangle domes
    # while excluding non-adjacent chords along multi-screw ridges and 90-deg grid diagonals.
    for i in range(n):
        for j in range(i + 1, n):
            dij2 = dist_sq[i][j]
            tol2 = 1e-9 * max(1.0, dij2)
            is_gabriel = True
            for k in range(n):
                if k == i or k == j:
                    continue
                if dist_sq[i][k] + dist_sq[j][k] <= dij2 + tol2:
                    is_gabriel = False
                    break
            if is_gabriel:
                adjacent_spans.append(dist_mat[i][j])

    return _clean_zero(max(adjacent_spans)) if adjacent_spans else 0.0


# =============================================================================
# 3D Tented Membrane Dome Canopy & Defect Coverage Engine
# =============================================================================


def _compute_coherent_dome_axis(screws: Sequence[TentingScrewSpec]) -> Optional[Tuple[float, float, float]]:
    if not screws:
        return None
    sx = _safe_sorted_fsum([-s.axis_head_to_tip_lps[0] for s in screws], "dome_axis_x")
    sy = _safe_sorted_fsum([-s.axis_head_to_tip_lps[1] for s in screws], "dome_axis_y")
    sz = _safe_sorted_fsum([-s.axis_head_to_tip_lps[2] for s in screws], "dome_axis_z")
    nrm = math.hypot(sx, sy, sz)
    if not math.isfinite(nrm) or nrm <= 1e-6:
        return None
    dome_ax = _safe_unit_vec3((sx, sy, sz), "dome_axis_lps")
    # Every screw must have a positive outward tenting component along dome_ax (no opposing screws).
    for s in screws:
        outward_cos = -_dot3(s.axis_head_to_tip_lps, dome_ax)
        if outward_cos <= 1e-3:
            return None
    return dome_ax


def _evaluate_dome_canopy_at_target(
    target_rel: Tuple[float, float, float],
    screws: Sequence[TentingScrewSpec],
    origin_shift: Tuple[float, float, float],
    dome_axis: Tuple[float, float, float],
) -> Tuple[bool, Optional[float]]:
    """Evaluate exact convex-hull membrane dome footprint membership and canopy height ``H_dome``.

    Uses pure 3D scalar triple products and Euclidean projections in ``dome_axis^perp`` (zero
    auxiliary 2D world basis, zero ``QhullError`` on 1, 2, or collinear multi-screw ridges).
    Returns ``(in_footprint, canopy_height_above_target_mm)``.
    """
    ordered = sorted(screws, key=lambda s: s.screw_id)
    k_cnt = len(ordered)
    if k_cnt == 0:
        return False, None

    h_target = _dot3(target_rel, dome_axis)
    d_perp = (
        target_rel[0] - h_target * dome_axis[0],
        target_rel[1] - h_target * dome_axis[1],
        target_rel[2] - h_target * dome_axis[2],
    )

    p_perp: List[Tuple[float, float, float]] = []
    heights: List[float] = []
    eff_radii: List[float] = []
    for s in ordered:
        h_rel = _sub3(s.head_center_lps, origin_shift)
        hi = _dot3(h_rel, dome_axis)
        pi = (
            h_rel[0] - hi * dome_axis[0],
            h_rel[1] - hi * dome_axis[1],
            h_rel[2] - hi * dome_axis[2],
        )
        cos_out = max(0.0, -_dot3(s.axis_head_to_tip_lps, dome_axis))
        p_perp.append(pi)
        heights.append(hi)
        eff_radii.append(s.head_radius_mm * cos_out)

    max_r = max(eff_radii)
    fp_tol = _boundary_tol(max_r)

    # 1. Exact check for membership inside center convex hull conv({p_perp[i]}) -> upper convex hull height.
    best_center_h: Optional[float] = None

    for i in range(k_cnt):
        if _norm3(_sub3(d_perp, p_perp[i])) <= 1e-11:
            if best_center_h is None or heights[i] > best_center_h:
                best_center_h = heights[i]

    for i in range(k_cnt):
        pi = p_perp[i]
        for j in range(i + 1, k_cnt):
            eij = _sub3(p_perp[j], pi)
            len2 = _dot3(eij, eij)
            if len2 <= 1e-20:
                continue
            s_param = _dot3(_sub3(d_perp, pi), eij) / len2
            if -1e-11 <= s_param <= 1.0 + 1e-11:
                s_cl = max(0.0, min(1.0, s_param))
                proj = (pi[0] + s_cl * eij[0], pi[1] + s_cl * eij[1], pi[2] + s_cl * eij[2])
                if _norm3(_sub3(d_perp, proj)) <= 1e-9 * max(1.0, math.sqrt(len2)):
                    h_seg = (1.0 - s_cl) * heights[i] + s_cl * heights[j]
                    if best_center_h is None or h_seg > best_center_h:
                        best_center_h = h_seg

    if k_cnt >= 3:
        for i in range(k_cnt):
            pi = p_perp[i]
            for j in range(i + 1, k_cnt):
                pj = p_perp[j]
                eij = _sub3(pj, pi)
                for m in range(j + 1, k_cnt):
                    pm = p_perp[m]
                    eim = _sub3(pm, pi)
                    det2 = _dot3(dome_axis, _cross3(eij, eim))
                    max_e2 = max(_dot3(eij, eij), _dot3(eim, eim), _dot3(_sub3(pm, pj), _sub3(pm, pj)))
                    if abs(det2) <= 1e-11 * max(1.0, max_e2):
                        continue
                    inv_det = 1.0 / det2
                    wi = _dot3(dome_axis, _cross3(_sub3(pj, d_perp), _sub3(pm, d_perp))) * inv_det
                    wj = _dot3(dome_axis, _cross3(_sub3(pm, d_perp), _sub3(pi, d_perp))) * inv_det
                    wm = 1.0 - wi - wj
                    bary_tol = 1e-10
                    if wi >= -bary_tol and wj >= -bary_tol and wm >= -bary_tol:
                        c0 = max(0.0, wi)
                        c1 = max(0.0, wj)
                        c2 = max(0.0, wm)
                        cs = c0 + c1 + c2
                        h_tri = (c0 * heights[i] + c1 * heights[j] + c2 * heights[m]) / cs
                        if best_center_h is None or h_tri > best_center_h:
                            best_center_h = h_tri

    if best_center_h is not None:
        return True, _clean_zero(best_center_h - h_target)

    # 2. Peripheral screw-head collar: exact membership in single head disks & pairwise bitangent
    # convex capsules conv(B(p_i, r_i) union B(p_j, r_j)).
    best_collar_h: Optional[float] = None
    best_collar_dist: float = math.inf

    for i in range(k_cnt):
        d_i = _norm3(_sub3(d_perp, p_perp[i]))
        if d_i <= eff_radii[i] + fp_tol:
            if d_i < best_collar_dist - 1e-12 or (
                abs(d_i - best_collar_dist) <= 1e-12
                and (best_collar_h is None or heights[i] > best_collar_h)
            ):
                best_collar_dist = d_i
                best_collar_h = heights[i]

    for i in range(k_cnt):
        pi = p_perp[i]
        ri = eff_radii[i]
        for j in range(i + 1, k_cnt):
            pj = p_perp[j]
            rj = eff_radii[j]
            eij = _sub3(pj, pi)
            dij = _norm3(eij)
            if dij <= 1e-12:
                continue
            rel = _sub3(d_perp, pi)
            u_coord = _dot3(rel, eij) / dij
            v_sq = max(0.0, _dot3(rel, rel) - u_coord * u_coord)
            v_coord = math.sqrt(v_sq)
            dr = rj - ri
            if abs(dr) >= dij:
                continue
            tan_beta = dr / math.sqrt(max(1e-30, dij * dij - dr * dr))
            s_tan = max(0.0, min(1.0, (u_coord + v_coord * tan_beta) / dij))
            gap = math.hypot(u_coord - s_tan * dij, v_coord) - ((1.0 - s_tan) * ri + s_tan * rj)
            if gap <= fp_tol:
                s_axis = max(0.0, min(1.0, u_coord / dij))
                d_axis = math.hypot(u_coord - s_axis * dij, v_coord)
                h_cap = (1.0 - s_tan) * heights[i] + s_tan * heights[j]
                if d_axis < best_collar_dist - 1e-12 or (
                    abs(d_axis - best_collar_dist) <= 1e-12
                    and (best_collar_h is None or h_cap > best_collar_h)
                ):
                    best_collar_dist = d_axis
                    best_collar_h = h_cap

    if best_collar_h is not None:
        return True, _clean_zero(best_collar_h - h_target)
    return False, None


# =============================================================================
# Independent Screw / Obstacle / Dome / Verdict Verification Helpers
# =============================================================================


def _compute_screw_obstacle_and_dome_independent(
    screws: Tuple[TentingScrewSpec, ...],
    defect_targets: Tuple[DefectCoverageTargetSpec, ...],
    obstacles: Tuple[GbrObstaclePolylineSpec, ...],
) -> Dict[str, Any]:
    """Recompute all bone-independent geometric metrics directly from specs (tamper-proof)."""
    n_sc = len(screws)
    n_ob = len(obstacles)
    if n_sc > 0:
        # Use sorted mean of screw heads as SE(3)-equivariant reference shift.
        inv_n = 1.0 / float(n_sc)
        origin_shift = (
            _safe_sorted_fsum([s.head_center_lps[0] for s in screws], "sc_cx") * inv_n,
            _safe_sorted_fsum([s.head_center_lps[1] for s in screws], "sc_cy") * inv_n,
            _safe_sorted_fsum([s.head_center_lps[2] for s in screws], "sc_cz") * inv_n,
        )
    else:
        origin_shift = (0.0, 0.0, 0.0)

    per_screw_obs: List[Optional[float]] = []
    min_obs_all: Optional[float] = None
    for s in screws:
        h_s = _sub3(s.head_center_lps, origin_shift)
        if n_ob == 0:
            per_screw_obs.append(None)
        else:
            s_min = math.inf
            for ob in obstacles:
                pts = ob.points_lps
                for seg_i in range(len(pts) - 1):
                    pa = _sub3(pts[seg_i], origin_shift)
                    pb = _sub3(pts[seg_i + 1], origin_shift)
                    c_val = _cylinder_to_segment_signed_clearance(
                        h_s,
                        s.axis_head_to_tip_lps,
                        s.total_length_mm,
                        s.shaft_radius_mm,
                        pa,
                        pb,
                        ob.safety_radius_mm,
                    )
                    if c_val < s_min:
                        s_min = c_val
            s_min_clean = _clean_zero(s_min)
            per_screw_obs.append(s_min_clean)
            if min_obs_all is None or s_min_clean < min_obs_all:
                min_obs_all = s_min_clean

    min_inter_sc: Optional[float] = None
    if n_sc >= 2:
        best_isc = math.inf
        for i in range(n_sc):
            for j in range(i + 1, n_sc):
                c_pair = _cylinder_pair_signed_clearance(screws[i], screws[j], origin_shift)
                if c_pair < best_isc:
                    best_isc = c_pair
        min_inter_sc = _clean_zero(best_isc)

    max_span = _compute_max_adjacent_screw_span(screws, origin_shift)
    dome_axis = _compute_coherent_dome_axis(screws)

    dome_targets: List[Tuple[bool, Optional[float]]] = []
    for dt in defect_targets:
        if dome_axis is None:
            dome_targets.append((False, None))
        else:
            t_rel = _sub3(dt.defect_point_lps, origin_shift)
            dome_targets.append(_evaluate_dome_canopy_at_target(t_rel, screws, origin_shift, dome_axis))

    return {
        "per_screw_min_obs": per_screw_obs,
        "min_obstacle_clearance_mm": min_obs_all,
        "min_inter_screw_clearance_mm": min_inter_sc,
        "max_inter_screw_span_mm": max_span,
        "dome_axis_lps": dome_axis,
        "dome_targets": dome_targets,
    }


def _expected_reasons_and_status(
    *,
    n_screws: int,
    n_obstacles: int,
    n_defect_targets: int,
    mesh_topology_valid: bool,
    any_missing_standoff: bool,
    min_intraosseous_purchase_mm: Optional[float],
    max_apical_overpenetration_mm: Optional[float],
    min_tenting_standoff_mm: Optional[float],
    max_tenting_standoff_mm: Optional[float],
    min_obstacle_clearance_mm: Optional[float],
    min_inter_screw_clearance_mm: Optional[float],
    max_inter_screw_span_mm: Optional[float],
    all_defects_covered: bool,
    thresholds: GbrTentingThresholds,
) -> Tuple[Tuple[str, ...], str, bool]:
    reasons: List[str] = []
    if n_screws < thresholds.min_tenting_screws:
        reasons.append("INSUFFICIENT_TENTING_SCREWS")
    if not mesh_topology_valid:
        reasons.append("MESH_TOPOLOGY_INVALID")
        return tuple(reasons), "FAIL", False

    if n_screws >= 1:
        assert min_intraosseous_purchase_mm is not None
        assert max_apical_overpenetration_mm is not None
        if min_intraosseous_purchase_mm < thresholds.min_intraosseous_purchase_mm - _boundary_tol(
            thresholds.min_intraosseous_purchase_mm
        ):
            reasons.append("INSUFFICIENT_SCREW_PURCHASE")
        if max_apical_overpenetration_mm > thresholds.max_apical_overpenetration_mm + _boundary_tol(
            thresholds.max_apical_overpenetration_mm
        ):
            reasons.append("APICAL_CORTEX_OVERPENETRATION")
        if (
            any_missing_standoff
            or min_tenting_standoff_mm is None
            or max_tenting_standoff_mm is None
            or min_tenting_standoff_mm
            < thresholds.min_tenting_dome_height_mm - _boundary_tol(thresholds.min_tenting_dome_height_mm)
            or max_tenting_standoff_mm
            > thresholds.max_tenting_dome_height_mm + _boundary_tol(thresholds.max_tenting_dome_height_mm)
        ):
            reasons.append("TENTING_HEIGHT_OUT_OF_RANGE")

    if n_screws >= 1 and n_obstacles >= 1:
        assert min_obstacle_clearance_mm is not None
        if min_obstacle_clearance_mm < thresholds.min_obstacle_clearance_mm - _boundary_tol(
            thresholds.min_obstacle_clearance_mm
        ):
            reasons.append("OBSTACLE_CLEARANCE_VIOLATION")

    if n_screws >= 2:
        assert min_inter_screw_clearance_mm is not None
        assert max_inter_screw_span_mm is not None
        if min_inter_screw_clearance_mm < thresholds.min_inter_screw_clearance_mm - _boundary_tol(
            thresholds.min_inter_screw_clearance_mm
        ):
            reasons.append("INTER_SCREW_COLLISION_OR_CROWDING")
        if max_inter_screw_span_mm > thresholds.max_inter_screw_span_mm + _boundary_tol(
            thresholds.max_inter_screw_span_mm
        ):
            reasons.append("MEMBRANE_SPAN_UNSUPPORTED")

    if n_defect_targets >= 1 and not all_defects_covered:
        reasons.append("DEFECT_COVERAGE_INSUFFICIENT")

    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


# =============================================================================
# Self-Verifying GbrTentingQC Report Dataclass
# =============================================================================


@dataclass(frozen=True)
class GbrTentingQC:
    """Self-verifying 3D GBR tenting-screw purchase, clearance, and membrane dome QC report."""

    case_id: str
    thresholds: GbrTentingThresholds
    screws: Tuple[TentingScrewSpec, ...]
    defect_targets: Tuple[DefectCoverageTargetSpec, ...]
    obstacles: Tuple[GbrObstaclePolylineSpec, ...]
    mesh_topology_valid: bool
    n_bone_vertices: int
    n_bone_faces: int
    n_screws: int
    n_defect_targets: int
    n_obstacles: int
    dome_axis_lps: Optional[Tuple[float, float, float]]
    per_screw: Tuple[TentingScrewMeasurement, ...]
    per_defect_target: Tuple[DefectCoverageMeasurement, ...]
    min_intraosseous_purchase_mm: Optional[float]
    max_apical_overpenetration_mm: Optional[float]
    min_tenting_standoff_mm: Optional[float]
    max_tenting_standoff_mm: Optional[float]
    min_obstacle_clearance_mm: Optional[float]
    min_inter_screw_clearance_mm: Optional[float]
    max_inter_screw_span_mm: Optional[float]
    min_defect_graft_thickness_mm: Optional[float]
    min_defect_thickness_margin_mm: Optional[float]
    all_defects_covered: bool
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
        if type(self) is not GbrTentingQC:
            raise GbrTentingQCError("gbr_tenting_qc: SUBCLASS_FORBIDDEN")
        GbrTentingQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(
                self,
                _QC_FIELDS,
                label="gbr_tenting_qc",
                expected_type=GbrTentingQC,
            )
            _VALIDATE_CLEAN_ID(raw["case_id"], field_name="case_id")
            reasons = _VALIDATE_CLOSED_REASONS(
                raw["failure_reasons"],
                GBR_TENTING_ALLOWED_FAILURE_REASONS,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise GbrTentingQCError(str(exc)) from None

        thr = raw["thresholds"]
        if type(thr) is not GbrTentingThresholds:
            raise GbrTentingQCError("thresholds: EXPECTED_EXACT_GBR_TENTING_THRESHOLDS")
        GbrTentingThresholds.validate(thr)

        raw_screws = raw["screws"]
        if type(raw_screws) is not tuple or len(raw_screws) > _MAX_SCREWS:
            raise GbrTentingQCError("screws: INVALID_TUPLE")
        screw_ids: List[str] = []
        for s in raw_screws:
            if type(s) is not TentingScrewSpec:
                raise GbrTentingQCError("screws: EXPECTED_EXACT_TENTING_SCREW_SPEC")
            sd = TentingScrewSpec.validate(s)
            screw_ids.append(sd["screw_id"])
        _check_unique_unicode_ids(screw_ids, "screws")

        raw_targets = raw["defect_targets"]
        if type(raw_targets) is not tuple or len(raw_targets) > _MAX_TARGETS:
            raise GbrTentingQCError("defect_targets: INVALID_TUPLE")
        target_ids: List[str] = []
        for dt in raw_targets:
            if type(dt) is not DefectCoverageTargetSpec:
                raise GbrTentingQCError("defect_targets: EXPECTED_EXACT_DEFECT_COVERAGE_TARGET_SPEC")
            dtd = DefectCoverageTargetSpec.validate(dt)
            target_ids.append(dtd["target_id"])
        _check_unique_unicode_ids(target_ids, "defect_targets")

        raw_obstacles = raw["obstacles"]
        if type(raw_obstacles) is not tuple or len(raw_obstacles) > _MAX_OBSTACLES:
            raise GbrTentingQCError("obstacles: INVALID_TUPLE")
        obstacle_ids: List[str] = []
        for ob in raw_obstacles:
            if type(ob) is not GbrObstaclePolylineSpec:
                raise GbrTentingQCError("obstacles: EXPECTED_EXACT_GBR_OBSTACLE_POLYLINE_SPEC")
            obd = GbrObstaclePolylineSpec.validate(ob)
            obstacle_ids.append(obd["obstacle_id"])
        _check_unique_unicode_ids(obstacle_ids, "obstacles")

        topo_ok = _require_exact_bool(raw["mesh_topology_valid"], "mesh_topology_valid")
        _require_exact_int(raw["n_bone_vertices"], "n_bone_vertices", min_value=3, max_value=_MAX_VERTICES)
        _require_exact_int(raw["n_bone_faces"], "n_bone_faces", min_value=1, max_value=_MAX_FACES)
        n_sc = _require_exact_int(raw["n_screws"], "n_screws", min_value=0, max_value=_MAX_SCREWS)
        n_dt = _require_exact_int(raw["n_defect_targets"], "n_defect_targets", min_value=0, max_value=_MAX_TARGETS)
        n_ob = _require_exact_int(raw["n_obstacles"], "n_obstacles", min_value=0, max_value=_MAX_OBSTACLES)
        if n_sc != len(raw_screws) or n_dt != len(raw_targets) or n_ob != len(raw_obstacles):
            raise GbrTentingQCError("counts: LENGTH_MISMATCH")

        all_cov = _require_exact_bool(raw["all_defects_covered"], "all_defects_covered")
        passed = _require_exact_bool(raw["passed"], "passed")
        status = raw["status"]
        if type(status) is not str or status not in GBR_TENTING_ALLOWED_STATUSES:
            raise GbrTentingQCError("status: INVALID_STATUS")

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise GbrTentingQCError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise GbrTentingQCError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise GbrTentingQCError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise GbrTentingQCError("review_mode: MUST_BE_DRAFT_AI")
        if _require_exact_bool(raw["requires_doctor_confirmation"], "requires_doctor_confirmation") is not True:
            raise GbrTentingQCError("requires_doctor_confirmation: MUST_BE_TRUE")
        if _require_exact_bool(raw["phi_free"], "phi_free") is not True:
            raise GbrTentingQCError("phi_free: MUST_BE_TRUE")

        raw_per_sc = raw["per_screw"]
        raw_per_dt = raw["per_defect_target"]
        if type(raw_per_sc) is not tuple or type(raw_per_dt) is not tuple:
            raise GbrTentingQCError("telemetry_tuples: EXPECTED_TUPLE")

        opt_metric_keys = (
            "min_intraosseous_purchase_mm",
            "max_apical_overpenetration_mm",
            "min_tenting_standoff_mm",
            "max_tenting_standoff_mm",
            "min_obstacle_clearance_mm",
            "min_inter_screw_clearance_mm",
            "max_inter_screw_span_mm",
            "min_defect_graft_thickness_mm",
            "min_defect_thickness_margin_mm",
        )

        if not topo_ok:
            if len(raw_per_sc) != 0 or len(raw_per_dt) != 0 or raw["dome_axis_lps"] is not None:
                raise GbrTentingQCError("mesh_topology_valid=False: TELEMETRY_MUST_BE_EMPTY")
            if all_cov is not False:
                raise GbrTentingQCError("mesh_topology_valid=False: ALL_DEFECTS_COVERED_MUST_BE_FALSE")
            for mk in opt_metric_keys:
                if raw[mk] is not None:
                    raise GbrTentingQCError(f"{mk}: MUST_BE_NONE_WHEN_MESH_INVALID")
            exp_reasons, exp_status, exp_passed = _expected_reasons_and_status(
                n_screws=n_sc,
                n_obstacles=n_ob,
                n_defect_targets=n_dt,
                mesh_topology_valid=False,
                any_missing_standoff=False,
                min_intraosseous_purchase_mm=None,
                max_apical_overpenetration_mm=None,
                min_tenting_standoff_mm=None,
                max_tenting_standoff_mm=None,
                min_obstacle_clearance_mm=None,
                min_inter_screw_clearance_mm=None,
                max_inter_screw_span_mm=None,
                all_defects_covered=False,
                thresholds=thr,
            )
            if reasons != exp_reasons or status != exp_status or passed is not exp_passed:
                raise GbrTentingQCError("verdict: MISMATCH_WHEN_MESH_INVALID")
            return

        # Mesh topology valid -> independently recompute all screw/obstacle/inter-screw/span/dome invariants!
        if len(raw_per_sc) != n_sc or len(raw_per_dt) != n_dt:
            raise GbrTentingQCError("telemetry_tuples: LENGTH_MISMATCH")

        indep = _compute_screw_obstacle_and_dome_independent(raw_screws, raw_targets, raw_obstacles)

        dome_ax = raw["dome_axis_lps"]
        exp_dome_ax = indep["dome_axis_lps"]
        if exp_dome_ax is None:
            if dome_ax is not None:
                raise GbrTentingQCError("dome_axis_lps: MUST_BE_NONE")
        else:
            ax_v = _require_exact_unit_vec3(dome_ax, "dome_axis_lps")
            for k_c in range(3):
                if not _float_matches(ax_v[k_c], exp_dome_ax[k_c]):
                    raise GbrTentingQCError("dome_axis_lps: MISMATCH_RECOMPUTED")

        purchases: List[float] = []
        overpens: List[float] = []
        standoffs: List[float] = []
        any_missing_standoff = False

        for idx, (s_spec, s_meas, exp_obs_min) in enumerate(
            zip(raw_screws, raw_per_sc, indep["per_screw_min_obs"])
        ):
            if type(s_meas) is not TentingScrewMeasurement:
                raise GbrTentingQCError(f"per_screw[{idx}]: INVALID_TYPE")
            smd = TentingScrewMeasurement.validate(s_meas)
            if smd["screw_id"] != s_spec.screw_id:
                raise GbrTentingQCError(f"per_screw[{idx}]: SCREW_ID_MISMATCH")
            pur = smd["intraosseous_purchase_mm"]
            ovp = smd["apical_overpenetration_mm"]
            st = smd["measured_standoff_mm"]
            st_err = smd["standoff_error_mm"]
            tlen = s_spec.total_length_mm
            if pur > tlen + 1e-11 or ovp > tlen + 1e-11:
                raise GbrTentingQCError(f"per_screw[{idx}]: EXCEEDS_TOTAL_LENGTH")
            if pur > 0.0:
                if st is None or st_err is None:
                    raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_REQUIRED_WHEN_PURCHASE_POSITIVE")
                if st >= tlen + 1e-11 or not _float_matches(st + pur + ovp, tlen):
                    raise GbrTentingQCError(f"per_screw[{idx}]: SHAFT_LENGTH_CONSERVATION_VIOLATED")
                exp_err = _clean_zero(abs(st - s_spec.target_tenting_standoff_mm))
                if not _float_matches(st_err, exp_err):
                    raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_ERROR_MISMATCH")
                standoffs.append(st)
            else:
                if ovp != 0.0:
                    raise GbrTentingQCError(f"per_screw[{idx}]: OVERPENETRATION_WITHOUT_PURCHASE")
                if st is None:
                    any_missing_standoff = True
                else:
                    if st < tlen - 1e-9:
                        raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_INSIDE_SHAFT_WITHOUT_PURCHASE")
                    exp_err = _clean_zero(abs(st - s_spec.target_tenting_standoff_mm))
                    assert st_err is not None
                    if not _float_matches(st_err, exp_err):
                        raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_ERROR_MISMATCH")
                    standoffs.append(st)

            actual_obs = smd["min_obstacle_clearance_mm"]
            if exp_obs_min is None:
                if actual_obs is not None:
                    raise GbrTentingQCError(f"per_screw[{idx}]: OBSTACLE_CLEARANCE_MUST_BE_NONE")
            else:
                if actual_obs is None or not _float_matches(actual_obs, exp_obs_min):
                    raise GbrTentingQCError(f"per_screw[{idx}]: OBSTACLE_CLEARANCE_MISMATCH_RECOMPUTED")

            purchases.append(pur)
            overpens.append(ovp)

        def _check_opt_float(key: str, exp_v: Optional[float], *, allow_neg: bool = True) -> Optional[float]:
            act_v = raw[key]
            if exp_v is None:
                if act_v is not None:
                    raise GbrTentingQCError(f"{key}: MUST_BE_NONE")
                return None
            af = _require_exact_float(act_v, key, allow_negative=allow_neg, allow_zero=True)
            if not _float_matches(af, exp_v):
                raise GbrTentingQCError(f"{key}: MISMATCH_RECOMPUTED")
            return af

        exp_min_pur = min(purchases) if purchases else None
        exp_max_ovp = max(overpens) if overpens else None
        exp_min_st = min(standoffs) if standoffs else None
        exp_max_st = max(standoffs) if standoffs else None

        _check_opt_float("min_intraosseous_purchase_mm", exp_min_pur, allow_neg=False)
        _check_opt_float("max_apical_overpenetration_mm", exp_max_ovp, allow_neg=False)
        _check_opt_float("min_tenting_standoff_mm", exp_min_st, allow_neg=False)
        _check_opt_float("max_tenting_standoff_mm", exp_max_st, allow_neg=False)
        _check_opt_float("min_obstacle_clearance_mm", indep["min_obstacle_clearance_mm"], allow_neg=True)
        _check_opt_float("min_inter_screw_clearance_mm", indep["min_inter_screw_clearance_mm"], allow_neg=True)
        _check_opt_float("max_inter_screw_span_mm", indep["max_inter_screw_span_mm"], allow_neg=False)

        ach_thicknesses: List[float] = []
        ach_margins: List[float] = []
        exp_all_cov = True
        for idx, (dt_spec, dt_meas, (exp_in_fp, exp_canopy_th)) in enumerate(
            zip(raw_targets, raw_per_dt, indep["dome_targets"])
        ):
            if type(dt_meas) is not DefectCoverageMeasurement:
                raise GbrTentingQCError(f"per_defect_target[{idx}]: INVALID_TYPE")
            dmd = DefectCoverageMeasurement.validate(dt_meas)
            if dmd["target_id"] != dt_spec.target_id or not _float_matches(
                dmd["required_graft_thickness_mm"], dt_spec.required_graft_thickness_mm
            ):
                raise GbrTentingQCError(f"per_defect_target[{idx}]: SPEC_MISMATCH")
            if dmd["in_dome_footprint"] is not exp_in_fp:
                raise GbrTentingQCError(f"per_defect_target[{idx}]: FOOTPRINT_MISMATCH_RECOMPUTED")
            if exp_in_fp and not dmd["occluded_by_bone"]:
                assert exp_canopy_th is not None
                assert dmd["achieved_graft_thickness_mm"] is not None
                assert dmd["thickness_margin_mm"] is not None
                if not _float_matches(dmd["achieved_graft_thickness_mm"], exp_canopy_th):
                    raise GbrTentingQCError(f"per_defect_target[{idx}]: GRAFT_THICKNESS_MISMATCH_RECOMPUTED")
                ach_thicknesses.append(dmd["achieved_graft_thickness_mm"])
                ach_margins.append(dmd["thickness_margin_mm"])
            if not dmd["covered"]:
                exp_all_cov = False

        if all_cov is not exp_all_cov:
            raise GbrTentingQCError("all_defects_covered: MISMATCH_RECOMPUTED")

        exp_min_dt_th = min(ach_thicknesses) if (n_dt > 0 and len(ach_thicknesses) == n_dt) else None
        exp_min_dt_mar = min(ach_margins) if (n_dt > 0 and len(ach_margins) == n_dt) else None
        _check_opt_float("min_defect_graft_thickness_mm", exp_min_dt_th, allow_neg=True)
        _check_opt_float("min_defect_thickness_margin_mm", exp_min_dt_mar, allow_neg=True)

        exp_reasons, exp_status, exp_passed = _expected_reasons_and_status(
            n_screws=n_sc,
            n_obstacles=n_ob,
            n_defect_targets=n_dt,
            mesh_topology_valid=True,
            any_missing_standoff=any_missing_standoff,
            min_intraosseous_purchase_mm=exp_min_pur,
            max_apical_overpenetration_mm=exp_max_ovp,
            min_tenting_standoff_mm=exp_min_st,
            max_tenting_standoff_mm=exp_max_st,
            min_obstacle_clearance_mm=indep["min_obstacle_clearance_mm"],
            min_inter_screw_clearance_mm=indep["min_inter_screw_clearance_mm"],
            max_inter_screw_span_mm=indep["max_inter_screw_span_mm"],
            all_defects_covered=exp_all_cov,
            thresholds=thr,
        )
        if reasons != exp_reasons or status != exp_status or passed is not exp_passed:
            raise GbrTentingQCError("verdict: STATUS_OR_FAILURE_REASONS_MISMATCH_RECOMPUTED")


_SCREW_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(TentingScrewSpec))
_DEFECT_TARGET_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(DefectCoverageTargetSpec))
_OBSTACLE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GbrObstaclePolylineSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GbrTentingThresholds))
_SCREW_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(TentingScrewMeasurement))
_DEFECT_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(DefectCoverageMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GbrTentingQC))


# =============================================================================
# Public Entry Point
# =============================================================================


def evaluate_gbr_tenting_qc(
    screws: Sequence[TentingScrewSpec],
    *,
    bone_vertices_lps: Any,
    bone_faces: Any,
    defect_targets: Sequence[DefectCoverageTargetSpec] = (),
    obstacles: Sequence[GbrObstaclePolylineSpec] = (),
    thresholds: GbrTentingThresholds,
    case_id: str = "GBR-21",
) -> GbrTentingQC:
    """Evaluate 3D GBR tenting-screw bone purchase, clearances, and membrane dome coverage QC."""
    clean_case_id = _guard_identifier(case_id, "case_id")

    if type(thresholds) is not GbrTentingThresholds:
        raise GbrTentingQCError("thresholds: EXPECTED_EXACT_GBR_TENTING_THRESHOLDS")
    GbrTentingThresholds.validate(thresholds)

    screw_items = _coerce_sequence_container(screws, "screws", _MAX_SCREWS)
    screw_list: List[TentingScrewSpec] = []
    screw_ids: List[str] = []
    for idx, sc in enumerate(screw_items):
        if type(sc) is not TentingScrewSpec:
            raise GbrTentingQCError(f"screws[{idx}]: EXPECTED_EXACT_TENTING_SCREW_SPEC")
        sd = TentingScrewSpec.validate(sc)
        screw_list.append(sc)
        screw_ids.append(sd["screw_id"])
    _check_unique_unicode_ids(screw_ids, "screws")
    screws_tuple = tuple(screw_list)

    target_items = _coerce_sequence_container(defect_targets, "defect_targets", _MAX_TARGETS)
    target_list: List[DefectCoverageTargetSpec] = []
    target_ids: List[str] = []
    for idx, dt in enumerate(target_items):
        if type(dt) is not DefectCoverageTargetSpec:
            raise GbrTentingQCError(f"defect_targets[{idx}]: EXPECTED_EXACT_DEFECT_COVERAGE_TARGET_SPEC")
        dtd = DefectCoverageTargetSpec.validate(dt)
        target_list.append(dt)
        target_ids.append(dtd["target_id"])
    _check_unique_unicode_ids(target_ids, "defect_targets")
    targets_tuple = tuple(target_list)

    obstacle_items = _coerce_sequence_container(obstacles, "obstacles", _MAX_OBSTACLES)
    obstacle_list: List[GbrObstaclePolylineSpec] = []
    obstacle_ids: List[str] = []
    for idx, ob in enumerate(obstacle_items):
        if type(ob) is not GbrObstaclePolylineSpec:
            raise GbrTentingQCError(f"obstacles[{idx}]: EXPECTED_EXACT_GBR_OBSTACLE_POLYLINE_SPEC")
        obd = GbrObstaclePolylineSpec.validate(ob)
        obstacle_list.append(ob)
        obstacle_ids.append(obd["obstacle_id"])
    _check_unique_unicode_ids(obstacle_ids, "obstacles")
    obstacles_tuple = tuple(obstacle_list)

    v_bone = _coerce_mesh_vertices(bone_vertices_lps, "bone_vertices_lps")
    f_bone = _coerce_mesh_faces(bone_faces, len(v_bone), "bone_faces")

    n_sc = len(screws_tuple)
    n_dt = len(targets_tuple)
    n_ob = len(obstacles_tuple)

    topo_valid, bone_centroid, v_topo, f_topo = _validate_and_weld_bone_mesh(v_bone, f_bone)
    if not topo_valid:
        reasons, status, passed = _expected_reasons_and_status(
            n_screws=n_sc,
            n_obstacles=n_ob,
            n_defect_targets=n_dt,
            mesh_topology_valid=False,
            any_missing_standoff=False,
            min_intraosseous_purchase_mm=None,
            max_apical_overpenetration_mm=None,
            min_tenting_standoff_mm=None,
            max_tenting_standoff_mm=None,
            min_obstacle_clearance_mm=None,
            min_inter_screw_clearance_mm=None,
            max_inter_screw_span_mm=None,
            all_defects_covered=False,
            thresholds=thresholds,
        )
        return GbrTentingQC(
            case_id=clean_case_id,
            thresholds=thresholds,
            screws=screws_tuple,
            defect_targets=targets_tuple,
            obstacles=obstacles_tuple,
            mesh_topology_valid=False,
            n_bone_vertices=int(len(v_bone)),
            n_bone_faces=int(len(f_bone)),
            n_screws=n_sc,
            n_defect_targets=n_dt,
            n_obstacles=n_ob,
            dome_axis_lps=None,
            per_screw=(),
            per_defect_target=(),
            min_intraosseous_purchase_mm=None,
            max_apical_overpenetration_mm=None,
            min_tenting_standoff_mm=None,
            max_tenting_standoff_mm=None,
            min_obstacle_clearance_mm=None,
            min_inter_screw_clearance_mm=None,
            max_inter_screw_span_mm=None,
            min_defect_graft_thickness_mm=None,
            min_defect_thickness_margin_mm=None,
            all_defects_covered=False,
            status=status,
            passed=passed,
            failure_reasons=reasons,
        )

    tri_a = v_topo[f_topo[:, 0]]
    tri_b = v_topo[f_topo[:, 1]]
    tri_c = v_topo[f_topo[:, 2]]
    tri_normals = np.cross(tri_b - tri_a, tri_c - tri_a)
    tri_norm_len = np.linalg.norm(tri_normals, axis=1)

    indep = _compute_screw_obstacle_and_dome_independent(screws_tuple, targets_tuple, obstacles_tuple)

    per_screw_meas: List[TentingScrewMeasurement] = []
    purchases: List[float] = []
    overpens: List[float] = []
    standoffs: List[float] = []
    any_missing_standoff = False

    for s_spec, s_obs_min in zip(screws_tuple, indep["per_screw_min_obs"]):
        h_rel = np.asarray(s_spec.head_center_lps, dtype=np.float64) - bone_centroid
        u_dir = np.asarray(s_spec.axis_head_to_tip_lps, dtype=np.float64)
        tlen = s_spec.total_length_mm

        intervals, first_entry = _continuous_intraosseous_intervals(
            h_rel, u_dir, tlen, tri_a, tri_b, tri_c, tri_normals, tri_norm_len
        )

        if intervals:
            a1 = _clean_zero(max(0.0, min(tlen, intervals[0][0])))
            pur_raw = _safe_sorted_fsum([b - a for a, b in intervals], "purchase_intervals")
            pur = _clean_zero(max(0.0, min(tlen - a1, pur_raw)))
            ovp = _clean_zero(max(0.0, (tlen - a1) - pur))
            standoff: Optional[float] = a1
            st_err: Optional[float] = _clean_zero(abs(a1 - s_spec.target_tenting_standoff_mm))
            standoffs.append(a1)
        else:
            pur = 0.0
            ovp = 0.0
            if first_entry is not None:
                standoff = _clean_zero(max(tlen, first_entry))
                st_err = _clean_zero(abs(standoff - s_spec.target_tenting_standoff_mm))
                standoffs.append(standoff)
            else:
                standoff = None
                st_err = None
                any_missing_standoff = True

        purchases.append(pur)
        overpens.append(ovp)
        per_screw_meas.append(
            TentingScrewMeasurement(
                screw_id=s_spec.screw_id,
                intraosseous_purchase_mm=pur,
                measured_standoff_mm=standoff,
                standoff_error_mm=st_err,
                apical_overpenetration_mm=ovp,
                min_obstacle_clearance_mm=s_obs_min,
            )
        )

    dome_axis = indep["dome_axis_lps"]
    dome_ax_arr = np.asarray(dome_axis, dtype=np.float64) if dome_axis is not None else None

    per_target_meas: List[DefectCoverageMeasurement] = []
    ach_thicknesses: List[float] = []
    ach_margins: List[float] = []
    all_cov = True

    for dt_spec, (in_fp, canopy_th) in zip(targets_tuple, indep["dome_targets"]):
        req_t = dt_spec.required_graft_thickness_mm
        if not in_fp or canopy_th is None or dome_ax_arr is None:
            all_cov = False
            per_target_meas.append(
                DefectCoverageMeasurement(
                    target_id=dt_spec.target_id,
                    required_graft_thickness_mm=req_t,
                    in_dome_footprint=False,
                    occluded_by_bone=False,
                    achieved_graft_thickness_mm=None,
                    thickness_margin_mm=None,
                    covered=False,
                )
            )
            continue

        # Check whether solid residual bone occludes the graft path between defect_point and canopy.
        occluded = False
        if canopy_th > _BONE_OCCLUSION_EPS_MM:
            d_rel = np.asarray(dt_spec.defect_point_lps, dtype=np.float64) - bone_centroid
            occ_intervals, _ = _continuous_intraosseous_intervals(
                d_rel, dome_ax_arr, canopy_th, tri_a, tri_b, tri_c, tri_normals, tri_norm_len
            )
            occ_len = _safe_sorted_fsum([b - a for a, b in occ_intervals], "occlusion_intervals")
            if occ_len > _BONE_OCCLUSION_EPS_MM:
                occluded = True

        if occluded:
            all_cov = False
            per_target_meas.append(
                DefectCoverageMeasurement(
                    target_id=dt_spec.target_id,
                    required_graft_thickness_mm=req_t,
                    in_dome_footprint=True,
                    occluded_by_bone=True,
                    achieved_graft_thickness_mm=None,
                    thickness_margin_mm=None,
                    covered=False,
                )
            )
        else:
            margin = _clean_zero(canopy_th - req_t)
            cov = canopy_th >= req_t - _boundary_tol(req_t)
            if not cov:
                all_cov = False
            ach_thicknesses.append(canopy_th)
            ach_margins.append(margin)
            per_target_meas.append(
                DefectCoverageMeasurement(
                    target_id=dt_spec.target_id,
                    required_graft_thickness_mm=req_t,
                    in_dome_footprint=True,
                    occluded_by_bone=False,
                    achieved_graft_thickness_mm=canopy_th,
                    thickness_margin_mm=margin,
                    covered=cov,
                )
            )

    min_pur = min(purchases) if purchases else None
    max_ovp = max(overpens) if overpens else None
    min_st = min(standoffs) if standoffs else None
    max_st = max(standoffs) if standoffs else None
    min_dt_th = min(ach_thicknesses) if (n_dt > 0 and len(ach_thicknesses) == n_dt) else None
    min_dt_mar = min(ach_margins) if (n_dt > 0 and len(ach_margins) == n_dt) else None

    reasons, status, passed = _expected_reasons_and_status(
        n_screws=n_sc,
        n_obstacles=n_ob,
        n_defect_targets=n_dt,
        mesh_topology_valid=True,
        any_missing_standoff=any_missing_standoff,
        min_intraosseous_purchase_mm=min_pur,
        max_apical_overpenetration_mm=max_ovp,
        min_tenting_standoff_mm=min_st,
        max_tenting_standoff_mm=max_st,
        min_obstacle_clearance_mm=indep["min_obstacle_clearance_mm"],
        min_inter_screw_clearance_mm=indep["min_inter_screw_clearance_mm"],
        max_inter_screw_span_mm=indep["max_inter_screw_span_mm"],
        all_defects_covered=all_cov,
        thresholds=thresholds,
    )

    return GbrTentingQC(
        case_id=clean_case_id,
        thresholds=thresholds,
        screws=screws_tuple,
        defect_targets=targets_tuple,
        obstacles=obstacles_tuple,
        mesh_topology_valid=True,
        n_bone_vertices=int(len(v_bone)),
        n_bone_faces=int(len(f_bone)),
        n_screws=n_sc,
        n_defect_targets=n_dt,
        n_obstacles=n_ob,
        dome_axis_lps=dome_axis,
        per_screw=tuple(per_screw_meas),
        per_defect_target=tuple(per_target_meas),
        min_intraosseous_purchase_mm=min_pur,
        max_apical_overpenetration_mm=max_ovp,
        min_tenting_standoff_mm=min_st,
        max_tenting_standoff_mm=max_st,
        min_obstacle_clearance_mm=indep["min_obstacle_clearance_mm"],
        min_inter_screw_clearance_mm=indep["min_inter_screw_clearance_mm"],
        max_inter_screw_span_mm=indep["max_inter_screw_span_mm"],
        min_defect_graft_thickness_mm=min_dt_th,
        min_defect_thickness_margin_mm=min_dt_mar,
        all_defects_covered=all_cov,
        status=status,
        passed=passed,
        failure_reasons=reasons,
    )
