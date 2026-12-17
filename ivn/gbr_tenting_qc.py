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

from collections import OrderedDict
from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from dataclasses import dataclass, fields as _dc_fields
from fractions import Fraction
from itertools import combinations
import hashlib
import math
import struct
import unicodedata
import weakref
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ivn.guide_bridge_strength_qc import _compute_pair_clearance_raw as _cylinder_distance_bounds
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


def _lower_boundary_tol(thr: float) -> float:
    """Lower-bound tolerance that never cancels a small strictly positive minimum."""
    bt = _boundary_tol(thr)
    if thr > 0.0:
        return min(bt, 0.5 * thr)
    return bt


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


_HEX_LOWER_CHARS: FrozenSet[str] = frozenset("0123456789abcdef")
_DEKKER_SPLIT: float = float((1 << 27) + 1)


def _is_valid_sha256_hex(value: object) -> bool:
    if type(value) is not str or len(value) != 64:
        return False
    return all(ch in _HEX_LOWER_CHARS for ch in value)


def _two_prod(a: float, b: float) -> Tuple[float, float]:
    """Exact IEEE-754 float64 Dekker two-product (a * b = p + err) for Python 3.9+."""
    p = a * b
    ca = _DEKKER_SPLIT * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = _DEKKER_SPLIT * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def _exact_dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    """Cancellation-safe dot product using exact two-product expansion + ``math.fsum``."""
    p0, e0 = _two_prod(a[0], b[0])
    p1, e1 = _two_prod(a[1], b[1])
    p2, e2 = _two_prod(a[2], b[2])
    return _clean_zero(float(math.fsum((p0, p1, p2, e0, e1, e2))))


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
    """Exact per-screw continuous intraosseous purchase, standoff, void gap, over-penetration, and clearances.

    ``min_obstacle_clearance_mm`` is shaft-cylinder-only; ``min_head_obstacle_clearance_mm`` is
    the separate 3D head-disk envelope clearance to obstacles.
    """

    screw_id: str
    intraosseous_purchase_mm: float
    measured_standoff_mm: Optional[float]
    standoff_error_mm: Optional[float]
    apical_overpenetration_mm: float
    min_obstacle_clearance_mm: Optional[float]
    internal_void_gap_mm: float = 0.0
    min_head_obstacle_clearance_mm: Optional[float] = None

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
        gap = _require_exact_float(
            raw["internal_void_gap_mm"], "internal_void_gap_mm", allow_negative=False, allow_zero=True
        )
        st = raw["measured_standoff_mm"]
        st_err = raw["standoff_error_mm"]
        if st is None:
            if st_err is not None or pur != 0.0 or ovp != 0.0 or gap != 0.0:
                raise GbrTentingQCError("per_screw: MISSING_STANDOFF_REQUIRES_ZERO_PURCHASE")
        else:
            _require_exact_float(st, "measured_standoff_mm", allow_negative=False, allow_zero=True)
            _require_exact_float(st_err, "standoff_error_mm", allow_negative=False, allow_zero=True)
            if pur == 0.0 and (ovp != 0.0 or gap != 0.0):
                raise GbrTentingQCError("per_screw: NONZERO_VOID_OR_OVERPEN_WITHOUT_PURCHASE")
        obs_c = raw["min_obstacle_clearance_mm"]
        if obs_c is not None:
            _require_exact_float(obs_c, "min_obstacle_clearance_mm", allow_negative=True, allow_zero=True)
        head_obs_c = raw["min_head_obstacle_clearance_mm"]
        if head_obs_c is not None:
            _require_exact_float(head_obs_c, "min_head_obstacle_clearance_mm", allow_negative=True, allow_zero=True)
        if (obs_c is None) != (head_obs_c is None):
            raise GbrTentingQCError("per_screw: OBSTACLE_CLEARANCE_PAIR_PRESENCE_MISMATCH")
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
            exp_cov = ach_f > 0.0 and ach_f >= req_t - _lower_boundary_tol(req_t)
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
) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray, float]:
    """Weld coincident vertices (``<= 1e-9 * max(1, scale)``) and verify closed 2-manifold topology.

    Enforces exact alternating cavity orientation across nested non-intersecting components:
    even nesting depth (outer solid shell) requires positive outward signed volume, odd nesting
    depth (internal cavity) requires negative inward signed volume; inconsistent nested outward
    shells are rejected fail-closed.

    Returns ``(is_valid, centroid_lps, v_topo_rel, f_topo, mesh_scale)``.
    """
    empty_v = np.empty((0, 3), dtype=np.float64)
    empty_f = np.empty((0, 3), dtype=np.int64)
    zero_c = np.zeros(3, dtype=np.float64)

    if bool(np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))):
        return False, zero_c, empty_v, empty_f, 1.0

    ref_idx = np.unique(f)
    n_used = int(len(ref_idx))
    if n_used < 4 or len(f) < 4:
        return False, zero_c, empty_v, empty_f, 1.0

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
        return False, zero_c, empty_v, empty_f, 1.0
    cross_raw = np.cross(e01_raw, p2_raw - p0_raw)
    cross_sq_raw = np.einsum("ij,ij->i", cross_raw, cross_raw)
    if not np.all(np.isfinite(cross_sq_raw)):
        raise GbrTentingQCError("bone_faces: NORMAL_COMPUTATION_OVERFLOW")
    if bool(np.any(cross_sq_raw <= (_DEGEN_SIN_TOL * max_edge_sq_raw) ** 2)):
        return False, zero_c, empty_v, empty_f, 1.0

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
            return False, zero_c, empty_v, empty_f, 1.0
        n_topo = len(v_topo)
    else:
        v_topo = v_rel
        f_topo = f_used
        n_topo = n_used

    if n_topo < 4:
        return False, zero_c, empty_v, empty_f, 1.0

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
        return False, zero_c, empty_v, empty_f, 1.0
    tcross = np.cross(te01, tp2 - tp0)
    tcross_sq = np.einsum("ij,ij->i", tcross, tcross)
    if bool(np.any(tcross_sq <= (_DEGEN_SIN_TOL * tmax_e2) ** 2)):
        return False, zero_c, empty_v, empty_f, 1.0

    # Watertight closed 2-manifold check: every undirected edge MUST have exactly 2 incident faces
    # with opposite directed half-edges, and zero non-manifold pinch vertices.
    et = _build_edge_table(f_topo, n_topo)
    if bool(np.any(et.group_count != 2)):
        return False, zero_c, empty_v, empty_f, 1.0

    h0 = et.order[et.group_start]
    h1 = et.order[et.group_start + 1]
    if bool(np.any(et.a[h0] == et.a[h1])):
        return False, zero_c, empty_v, empty_f, 1.0

    if bool(_pinch_vertices(f_topo, et, n_topo).any()):
        return False, zero_c, empty_v, empty_f, 1.0

    # Self-intersection check (catches piercing funnels, folded patches, and intersecting shells).
    n_self_hits, _ = _mesh_self_intersections(
        v_topo,
        f_topo,
        eps=1e-9 * mesh_scale,
        backend="numpy",
        check_patch=True,
    )
    if n_self_hits > 0:
        return False, zero_c, empty_v, empty_f, 1.0

    # Per-component signed volume and strict alternating cavity-nesting orientation verification.
    n_comp, lab = _face_labels(et)
    comp_faces: List[np.ndarray] = []
    comp_vols: List[float] = []
    comp_centers: List[np.ndarray] = []
    comp_rads: List[float] = []
    comp_sample_pts: List[np.ndarray] = []
    for cid in range(n_comp):
        fc = f_topo[lab == cid]
        if len(fc) < 4:
            return False, zero_c, empty_v, empty_f, 1.0
        vol = _signed_volume_recentered(v_topo, fc)
        if not math.isfinite(vol) or abs(vol) <= 1e-18:
            return False, zero_c, empty_v, empty_f, 1.0
        used_c = np.unique(fc)
        v_c = v_topo[used_c]
        ctr_c = _two_pass_sorted_centroid(v_c)
        rad_c = math.sqrt(float(np.max(np.einsum("ij,ij->i", v_c - ctr_c, v_c - ctr_c))))
        comp_faces.append(fc)
        comp_vols.append(vol)
        comp_centers.append(ctr_c)
        comp_rads.append(rad_c)
        comp_sample_pts.append(v_c[0])

    if n_comp == 1:
        if comp_vols[0] <= 0.0:
            return False, zero_c, empty_v, empty_f, 1.0
    else:
        comp_tris: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for j in range(n_comp):
            pj = comp_sample_pts[j]
            vj_abs = abs(comp_vols[j])
            depth = 0
            for i in range(n_comp):
                if i == j or abs(comp_vols[i]) <= vj_abs:
                    continue
                if float(np.linalg.norm(pj - comp_centers[i])) > comp_rads[i] + 1e-6 * mesh_scale:
                    continue
                tri_i = comp_tris.get(i)
                if tri_i is None:
                    fi = comp_faces[i]
                    tri_i = (v_topo[fi[:, 0]], v_topo[fi[:, 1]], v_topo[fi[:, 2]])
                    comp_tris[i] = tri_i
                omega_ij = _solid_angle_4pi_value(pj, tri_i[0], tri_i[1], tri_i[2])
                if not math.isfinite(omega_ij):
                    return False, zero_c, empty_v, empty_f, 1.0
                abs_w = abs(omega_ij)
                if abs(abs_w - 4.0 * math.pi) <= 0.25 * math.pi:
                    depth += 1
                elif abs_w > 0.25 * math.pi:
                    return False, zero_c, empty_v, empty_f, 1.0
            if (depth % 2 == 0 and comp_vols[j] <= 0.0) or (depth % 2 == 1 and comp_vols[j] >= 0.0):
                return False, zero_c, empty_v, empty_f, 1.0

    # Re-center welded vertices with sorted two-pass centroid so ray/solid-angle coordinates
    # are bit-identical even if an unwelded STL soup had duplicated vertices asymmetrically.
    c_weld = _two_pass_sorted_centroid(v_topo)
    v_topo_centered = v_topo - c_weld
    total_centroid = centroid + c_weld
    topo_rad_sq = np.einsum("ij,ij->i", v_topo_centered, v_topo_centered)
    topo_scale = max(1.0, 2.0 * math.sqrt(float(np.max(topo_rad_sq))))
    return True, total_centroid, v_topo_centered, f_topo, topo_scale


# =============================================================================
# Continuous Ray-Interval + On-Surface Guard + 4*pi Solid-Angle Purchase Engine
# =============================================================================


def _point_to_triangle_dist(
    p: Tuple[float, float, float],
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
    c: Tuple[float, float, float],
) -> float:
    """Exact 3D Euclidean distance from point ``p`` to closed triangle ``(a, b, c)`` (Ericson 5.1.5)."""
    ab = _sub3(b, a)
    ac = _sub3(c, a)
    ap = _sub3(p, a)
    d1 = _dot3(ab, ap)
    d2 = _dot3(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return _norm3(ap)

    bp = _sub3(p, b)
    d3 = _dot3(ab, bp)
    d4 = _dot3(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return _norm3(bp)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if denom != 0.0 else 0.0
        q = (a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2])
        return _norm3(_sub3(p, q))

    cp = _sub3(p, c)
    d5 = _dot3(ab, cp)
    d6 = _dot3(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return _norm3(cp)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if denom != 0.0 else 0.0
        q = (a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2])
        return _norm3(_sub3(p, q))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        num = d4 - d3
        denom = num + (d5 - d6)
        w = num / denom if denom != 0.0 else 0.0
        bc = _sub3(c, b)
        q = (b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2])
        return _norm3(_sub3(p, q))

    denom = va + vb + vc
    if denom == 0.0:
        return min(_norm3(ap), _norm3(bp), _norm3(cp))
    inv_d = 1.0 / denom
    v = vb * inv_d
    w = vc * inv_d
    q = (
        a[0] + v * ab[0] + w * ac[0],
        a[1] + v * ab[1] + w * ac[1],
        a[2] + v * ab[2] + w * ac[2],
    )
    return _norm3(_sub3(p, q))


def _is_point_on_mesh_surface(
    point_rel: np.ndarray,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
    tri_center: np.ndarray,
    tri_rad: np.ndarray,
    surf_tol: float,
) -> bool:
    """Strictly SE(3)-invariant exact test whether ``point_rel`` lies within ``surf_tol`` of any triangle."""
    dists_c = np.linalg.norm(tri_center - point_rel, axis=1)
    cand_idx = np.flatnonzero(dists_c <= tri_rad + surf_tol)
    if len(cand_idx) == 0:
        return False
    pt = (float(point_rel[0]), float(point_rel[1]), float(point_rel[2]))
    for idx in cand_idx.tolist():
        a = (float(tri_a[idx, 0]), float(tri_a[idx, 1]), float(tri_a[idx, 2]))
        b = (float(tri_b[idx, 0]), float(tri_b[idx, 1]), float(tri_b[idx, 2]))
        c = (float(tri_c[idx, 0]), float(tri_c[idx, 1]), float(tri_c[idx, 2]))
        if _point_to_triangle_dist(pt, a, b, c) <= surf_tol:
            return True
    return False


def _solid_angle_4pi_value(
    point_rel: np.ndarray,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
) -> float:
    """Exact Van Oosterom & Strackee (1983) signed solid angle in ``[-4*pi*k, 4*pi*k]`` (SE(3)-invariant)."""
    ra = tri_a - point_rel
    rb = tri_b - point_rel
    rc = tri_c - point_rel
    la = np.linalg.norm(ra, axis=1)
    lb = np.linalg.norm(rb, axis=1)
    lc = np.linalg.norm(rc, axis=1)
    if bool(np.any((la <= 1e-13) | (lb <= 1e-13) | (lc <= 1e-13))):
        return math.nan
    num = np.einsum("ij,ij->i", ra, np.cross(rb, rc))
    ab = np.einsum("ij,ij->i", ra, rb)
    bc = np.einsum("ij,ij->i", rb, rc)
    ca = np.einsum("ij,ij->i", rc, ra)
    den = la * lb * lc + ab * lc + bc * la + ca * lb
    omega = 2.0 * np.arctan2(num, den)
    return _safe_sorted_fsum(omega.tolist(), "solid_angle")


def _classify_bone_point(
    point_rel: np.ndarray,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
    tri_center: np.ndarray,
    tri_rad: np.ndarray,
    surf_tol: float,
) -> Optional[bool]:
    """True for bone, False for exterior, None for surface contact or uncertain winding."""
    if _is_point_on_mesh_surface(point_rel, tri_a, tri_b, tri_c, tri_center, tri_rad, surf_tol):
        return None
    total_omega = _solid_angle_4pi_value(point_rel, tri_a, tri_b, tri_c)
    if not math.isfinite(total_omega):
        return None
    # Strictly inside valid outward/cavity-oriented closed 2-manifold iff total solid angle == 4*pi.
    if abs(total_omega - 4.0 * math.pi) <= 0.25 * math.pi:
        return True
    if abs(total_omega) <= 0.25 * math.pi:
        return False
    return None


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
    t_eps = max(1e-11, 4.0 * math.ulp(scale_ref))
    if bool(np.any(hit_mask)):
        # Symmetric plane numerator via triangle centroid eliminates vertex-order roundoff.
        pm = (pa[hit_mask] + pb[hit_mask] + pc[hit_mask]) / 3.0
        num = np.einsum("ij,ij->i", pm, tri_normals[hit_mask])
        t_vals = num / det[hit_mask]
        for tv in t_vals.tolist():
            if math.isfinite(tv) and tv >= -t_eps:
                t_cands.append(0.0 if tv <= t_eps else float(tv))

    # Capture coplanar / near-coplanar edge crossings cleanly without cancellation.
    near_coplanar = np.abs(det) <= (1e-7 * tri_norm_len)
    if bool(np.any(near_coplanar)):
        cop_idx = np.flatnonzero(near_coplanar)
        cop_tol = 1e-7 * max(1.0, scale_ref)
        for idx in cop_idx.tolist():
            n_hat = tri_normals[idx] / float(tri_norm_len[idx])
            dist_plane = abs(float(np.dot(pa[idx], n_hat)))
            if dist_plane > cop_tol:
                continue
            verts_tri = (pa[idx], pb[idx], pc[idx])
            for e_i in range(3):
                q0 = verts_tri[e_i]
                ev = verts_tri[(e_i + 1) % 3] - q0
                ev_len2 = float(np.dot(ev, ev))
                if ev_len2 <= _DEGEN_EDGE_SQ_TOL:
                    continue
                b_dot = float(np.dot(unit_dir, ev))
                ev_perp = ev - b_dot * unit_dir
                denom = float(np.dot(ev_perp, ev_perp))
                if denom <= 1e-18 * ev_len2:
                    for end_pt in (q0, q0 + ev):
                        t_end = float(np.dot(end_pt, unit_dir))
                        perp = float(np.linalg.norm(end_pt - t_end * unit_dir))
                        if perp <= cop_tol and t_end >= -t_eps:
                            t_cands.append(0.0 if t_end <= t_eps else t_end)
                else:
                    q0_perp = q0 - float(np.dot(q0, unit_dir)) * unit_dir
                    s_star = max(0.0, min(1.0, -float(np.dot(q0_perp, ev_perp)) / denom))
                    pt_edge = q0 + s_star * ev
                    t_proj = float(np.dot(pt_edge, unit_dir))
                    perp = float(np.linalg.norm(pt_edge - t_proj * unit_dir))
                    if perp <= cop_tol and t_proj >= -t_eps:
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
    tri_center: np.ndarray,
    tri_rad: np.ndarray,
    mesh_scale: float,
    *,
    occlusion: bool = False,
) -> Tuple[List[Tuple[float, float]], Optional[float]]:
    """Return strict purchase intervals, or possible obstruction intervals for a coverage ray."""
    merge_tol = max(1e-11, 4.0 * math.ulp(max_len_mm))
    cands = _ray_mesh_positive_candidates(
        origin_rel, unit_dir, tri_a, tri_b, tri_c, tri_normals, tri_norm_len, max_len_mm
    )
    # Cluster duplicate mesh hits only. The shaft endpoint is not a measured cortex exit.
    hits = _merge_sorted_breakpoints(cands, merge_tol)
    taus = [0.0] + [t for t in hits if 0.0 < t < max_len_mm] + [max_len_mm]
    beyond_seg = [t for t in hits if t > max_len_mm]

    raw_inside: List[Tuple[float, float]] = []
    for k in range(len(taus) - 1):
        t0 = taus[k]
        t1 = taus[k + 1]
        seg_dt = t1 - t0
        if seg_dt <= merge_tol:
            continue
        mid_pt = origin_rel + 0.5 * (t0 + t1) * unit_dir
        surf_tol = max(1e-11, min(1e-8 * mesh_scale, 0.1 * seg_dt))
        if occlusion:
            # Resolve near-face winding down to roundoff. Residual uncertainty cannot
            # earn purchase or certify empty membrane space.
            surf_tol = max(1e-11, 32.0 * math.ulp(mesh_scale))
        inside = _classify_bone_point(mid_pt, tri_a, tri_b, tri_c, tri_center, tri_rad, surf_tol)
        if inside is True or (occlusion and inside is None):
            if raw_inside and (t0 - raw_inside[-1][1]) <= 2.0 * merge_tol:
                raw_inside[-1] = (raw_inside[-1][0], t1)
            else:
                raw_inside.append((t0, t1))

    if raw_inside:
        first_entry: Optional[float] = _clean_zero(raw_inside[0][0])
        return raw_inside, first_entry

    # No purchase within [0, max_len_mm]: check if infinite ray t > max_len_mm enters strictly interior bone later.
    first_beyond: Optional[float] = None
    if beyond_seg and not occlusion:
        b_taus = _merge_sorted_breakpoints([max_len_mm] + beyond_seg, merge_tol)
        b_taus.append(b_taus[-1] + 1.0)
        for k in range(len(b_taus) - 1):
            bt0 = b_taus[k]
            bt1 = b_taus[k + 1]
            b_dt = bt1 - bt0
            if b_dt <= merge_tol:
                continue
            mid_pt = origin_rel + 0.5 * (bt0 + bt1) * unit_dir
            surf_tol = max(1e-11, min(1e-8 * mesh_scale, 0.1 * b_dt))
            if _classify_bone_point(mid_pt, tri_a, tri_b, tri_c, tri_center, tri_rad, surf_tol):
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
    dz = abs(z) if length == 0.0 else max(0.0, -z, z - length)
    dr = max(0.0, rho - radius)
    return math.hypot(dz, dr)


def _project_point_onto_cylinder(
    pt: Tuple[float, float, float],
    h: Tuple[float, float, float],
    u: Tuple[float, float, float],
    length: float,
    radius: float,
) -> Tuple[float, float, float]:
    """Exact Euclidean projection of ``pt`` onto right-circular cylinder or disk (``length == 0``)."""
    d = _sub3(pt, h)
    z_raw = _dot3(d, u)
    z_cl = 0.0 if length == 0.0 else max(0.0, min(length, z_raw))
    rx = d[0] - z_raw * u[0]
    ry = d[1] - z_raw * u[1]
    rz = d[2] - z_raw * u[2]
    rho = math.hypot(rx, ry, rz)
    if rho > radius and rho > 0.0:
        sc = radius / rho
        rx *= sc
        ry *= sc
        rz *= sc
    return (
        h[0] + z_cl * u[0] + rx,
        h[1] + z_cl * u[1] + ry,
        h[2] + z_cl * u[2] + rz,
    )


def _cylinder_to_segment_signed_clearance(
    h: Tuple[float, float, float],
    u: Tuple[float, float, float],
    length: float,
    radius: float,
    seg_a: Tuple[float, float, float],
    seg_b: Tuple[float, float, float],
    safety_radius: float,
) -> float:
    """Exact cancellation-free 3D finite cylinder (or disk when ``length == 0``) to segment signed clearance."""
    half_l = 0.5 * length
    c = (h[0] + half_l * u[0], h[1] + half_l * u[1], h[2] + half_l * u[2])

    v = _sub3(seg_b, seg_a)
    seg_len = _norm3(v)
    if seg_len <= 1e-15:
        d_pt = _point_to_cylinder_dist(seg_a, h, u, length, radius)
        if d_pt > 1e-14:
            return _clean_zero(d_pt - safety_radius)
        rel_p = _sub3(seg_a, c)
        zp = _dot3(rel_p, u)
        rhop = _norm3((rel_p[0] - zp * u[0], rel_p[1] - zp * u[1], rel_p[2] - zp * u[2]))
        if length == 0.0:
            pen_pt = max(0.0, radius - rhop)
        else:
            pen_pt = max(0.0, min(half_l + zp, half_l - zp, radius - rhop))
        return _clean_zero(-pen_pt - safety_radius)

    v_hat = _safe_unit_vec3(v, "segment_dir")

    # Re-anchor at the closest point. If binary64 endpoint roundoff can exceed
    # the numerical budget, project the original binary inputs as exact rationals
    # and round only the local residual. Keep both endpoint distances independent.
    offset = tuple(half_l * component for component in u)
    a_rel = _sub3(_sub3(seg_a, h), offset)
    b_rel = _sub3(_sub3(seg_b, h), offset)
    if math.ulp(max(seg_len, _norm3(a_rel), _norm3(b_rel))) > 1e-12:
        delta = [Fraction(b) - Fraction(a) for a, b in zip(seg_a, seg_b)]
        anchor = [Fraction(a) - Fraction(x) - Fraction(half_l) * Fraction(d)
                  for a, x, d in zip(seg_a, h, u)]
        fraction = -sum(x * d for x, d in zip(anchor, delta)) / sum(d * d for d in delta)
        fraction = max(0, min(1, fraction))
        d0 = tuple(float(x + fraction * d) for x, d in zip(anchor, delta))
        tau_min = -float(fraction) * seg_len
        tau_max = float(1 - fraction) * seg_len
    else:
        t_c = max(0.0, min(seg_len, -_dot3(a_rel, v_hat)))
        tau_min = -t_c
        tau_max = seg_len - t_c
        if t_c <= tau_max:
            d0 = tuple(x + t_c * v for x, v in zip(a_rel, v_hat))
        else:
            d0 = tuple(x - tau_max * v for x, v in zip(b_rel, v_hat))

    # Orthogonal axial + radial decomposition: rho(tau) = hypot(d_perp, sigma * (tau - tau_rad)).
    z0 = _dot3(d0, u)
    zv = _dot3(v_hat, u)
    rho0 = (d0[0] - z0 * u[0], d0[1] - z0 * u[1], d0[2] - z0 * u[2])
    rhov = (v_hat[0] - zv * u[0], v_hat[1] - zv * u[1], v_hat[2] - zv * u[2])
    sigma = _norm3(rhov)
    if sigma > 1e-14:
        er0 = (rhov[0] / sigma, rhov[1] / sigma, rhov[2] / sigma)
        eu = _dot3(er0, u)
        er1 = (er0[0] - eu * u[0], er0[1] - eu * u[1], er0[2] - eu * u[2])
        n_er1 = _norm3(er1)
        e_r = (er1[0] / n_er1, er1[1] / n_er1, er1[2] / n_er1)
        alpha0 = _dot3(rho0, e_r)
        tau_rad = -alpha0 / sigma
        rp0 = (rho0[0] - alpha0 * e_r[0], rho0[1] - alpha0 * e_r[1], rho0[2] - alpha0 * e_r[2])
        # Second Gram-Schmidt pass against u and e_r guarantees machine-precision orthogonality.
        pu = _dot3(rp0, u)
        pe = _dot3(rp0, e_r)
        rp1 = (
            rp0[0] - pu * u[0] - pe * e_r[0],
            rp0[1] - pu * u[1] - pe * e_r[1],
            rp0[2] - pu * u[2] - pe * e_r[2],
        )
        d_perp = _norm3(rp1)
    else:
        sigma = 0.0
        tau_rad = 0.0
        d_perp = _norm3(rho0)

    def _rho_at(tau: float) -> float:
        return math.hypot(d_perp, sigma * (tau - tau_rad)) if sigma > 0.0 else d_perp

    def _eval_dist(tau: float) -> float:
        z = z0 + tau * zv
        dz = abs(z) if length == 0.0 else max(0.0, abs(z) - half_l)
        dr = max(0.0, _rho_at(tau) - radius)
        return math.hypot(dz, dr)

    breaks: List[float] = [tau_min, tau_max]
    if abs(zv) > 1e-15:
        z_caps = (0.0,) if length == 0.0 else (-half_l, 0.0, half_l)
        for z_cap in z_caps:
            t_z = (z_cap - z0) / zv
            if tau_min < t_z < tau_max:
                breaks.append(t_z)

    if sigma > 0.0:
        if tau_min < tau_rad < tau_max:
            breaks.append(tau_rad)
        if d_perp <= radius:
            dtau = math.sqrt(max(0.0, (radius - d_perp) * (radius + d_perp))) / sigma
            for t_r in (tau_rad - dtau, tau_rad + dtau):
                if tau_min < t_r < tau_max:
                    breaks.append(t_r)

    scale_cyl = max(1.0, length, radius)
    t_list = _merge_sorted_breakpoints(breaks, 1e-12 * scale_cyl)
    t_list[0] = tau_min
    t_list[-1] = tau_max

    d_min = min(_eval_dist(tau_min), _eval_dist(tau_max))
    inside_intervals: List[Tuple[float, float]] = []

    for idx in range(len(t_list) - 1):
        t_lo = t_list[idx]
        t_hi = t_list[idx + 1]
        d_min = min(d_min, _eval_dist(t_lo), _eval_dist(t_hi))
        if t_hi - t_lo <= 1e-13 * scale_cyl:
            continue
        t_mid = 0.5 * (t_lo + t_hi)
        z_mid = z0 + t_mid * zv
        rho_mid = _rho_at(t_mid)

        in_z = (abs(z_mid) <= 1e-11 * scale_cyl) if length == 0.0 else (abs(z_mid) <= half_l)
        in_r = rho_mid <= radius
        if in_z and in_r:
            d_min = 0.0
            inside_intervals.append((t_lo, t_hi))
        elif in_z and not in_r:
            if sigma > 0.0:
                tc = max(t_lo, min(t_hi, tau_rad))
                d_min = min(d_min, _eval_dist(tc))
        elif (not in_z) and in_r:
            # Pure linear axial distance on this sub-piece: minimum is at endpoints.
            pass
        else:
            # Smooth convex rim regime (dz > 0 and dr > 0): golden-section search to machine precision.
            a = t_lo
            b = t_hi
            c_g = b - _GOLDEN_INV_PHI * (b - a)
            d_g = a + _GOLDEN_INV_PHI * (b - a)
            fc = _eval_dist(c_g)
            fd = _eval_dist(d_g)
            stop_w = 1e-13 * scale_cyl
            for _ in range(120):
                if b - a <= stop_w:
                    break
                if fc <= fd:
                    b = d_g
                    d_g = c_g
                    fd = fc
                    c_g = b - _GOLDEN_INV_PHI * (b - a)
                    fc = _eval_dist(c_g)
                else:
                    a = c_g
                    c_g = d_g
                    fc = fd
                    d_g = a + _GOLDEN_INV_PHI * (b - a)
                    fd = _eval_dist(d_g)
            d_min = min(d_min, _eval_dist(0.5 * (a + b)))

    if d_min > 1e-14:
        return _clean_zero(d_min - safety_radius)

    # Segment intersects or touches cylinder/disk: compute exact interior penetration depth >= 0.
    max_pen = 0.0
    if length == 0.0:
        # Zero-thickness head disk: minimize rho over the exact disk-plane intersection interval
        # |z0 + tau * zv| <= disk_z_tol (immune to 0/0 noise when segment is coplanar under SE(3)).
        disk_z_tol = 1e-11 * scale_cyl
        if abs(zv) <= 1e-13:
            if abs(z0) <= disk_z_tol:
                t_best = max(tau_min, min(tau_max, tau_rad)) if sigma > 0.0 else tau_min
                max_pen = max(0.0, radius - _rho_at(t_best))
        else:
            ta_z = (-disk_z_tol - z0) / zv
            tb_z = (disk_z_tol - z0) / zv
            tz_lo = max(tau_min, min(ta_z, tb_z))
            tz_hi = min(tau_max, max(ta_z, tb_z))
            if tz_lo <= tz_hi:
                t_best = max(tz_lo, min(tz_hi, tau_rad)) if sigma > 0.0 else 0.5 * (tz_lo + tz_hi)
                max_pen = max(0.0, radius - _rho_at(t_best))
        return _clean_zero(-max_pen - safety_radius)

    if inside_intervals:
        t_in0 = inside_intervals[0][0]
        t_in1 = inside_intervals[-1][1]

        def _pen_at(tau: float) -> float:
            z = z0 + tau * zv
            return max(0.0, min(half_l + z, half_l - z, radius - _rho_at(tau)))

        cand_in: List[float] = [t_in0, t_in1, 0.5 * (t_in0 + t_in1)]
        if abs(zv) > 1e-15:
            t_half = -z0 / zv
            if t_in0 < t_half < t_in1:
                cand_in.append(t_half)
        if sigma > 0.0 and t_in0 < tau_rad < t_in1:
            cand_in.append(tau_rad)

        # Objective _pen_at is concave on [t_in0, t_in1] -> golden-section finds exact global max.
        a_p = t_in0
        b_p = t_in1
        c_p = b_p - _GOLDEN_INV_PHI * (b_p - a_p)
        d_p = a_p + _GOLDEN_INV_PHI * (b_p - a_p)
        fc_p = _pen_at(c_p)
        fd_p = _pen_at(d_p)
        stop_p = 1e-13 * scale_cyl
        for _ in range(96):
            if b_p - a_p <= stop_p:
                break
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
        max_pen = max(_pen_at(0.5 * (a_p + b_p)), max(_pen_at(t_s) for t_s in cand_in))

    return _clean_zero(-max_pen - safety_radius)


def _cyl_support_tuple(
    h: Tuple[float, float, float],
    u: Tuple[float, float, float],
    length: float,
    radius: float,
    d: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Exact support point of finite right-circular cylinder or disk (``length == 0``) along ``d``."""
    du = _dot3(d, u)
    if length > 0.0 and du > 0.0:
        cx, cy, cz = h[0] + length * u[0], h[1] + length * u[1], h[2] + length * u[2]
    else:
        cx, cy, cz = h
    dpx = d[0] - du * u[0]
    dpy = d[1] - du * u[1]
    dpz = d[2] - du * u[2]
    # Near a cap normal, scaling the tiny transverse component to the rim
    # would also magnify residual axial roundoff. Keep the point on the cap.
    for _ in range(2):
        residual = _dot3((dpx, dpy, dpz), u)
        dpx -= residual * u[0]
        dpy -= residual * u[1]
        dpz -= residual * u[2]
    npp = math.hypot(dpx, dpy, dpz)
    dn = _norm3(d)
    if dn == 0.0 or npp <= 1e-14 * dn:
        return (cx, cy, cz)
    sc = radius / npp
    return (cx + sc * dpx, cy + sc * dpy, cz + sc * dpz)


def _gjk_closest_simplex(
    simplex: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]],
) -> Tuple[
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
    List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]],
]:
    """Exact closest point to origin on conv(simplex) for 1..4 vertices with witness points."""
    m = len(simplex)
    best_dist = math.inf
    best_v = simplex[0][0]
    best_p1 = simplex[0][1]
    best_p2 = simplex[0][2]
    best_active = [simplex[0]]

    # 1. Vertices
    for i in range(m):
        wi, p1i, p2i = simplex[i]
        di = _norm3(wi)
        if di < best_dist:
            best_dist = di
            best_v, best_p1, best_p2 = wi, p1i, p2i
            best_active = [simplex[i]]

    # 2. Edges
    if m >= 2:
        for i in range(m):
            wi, p1i, p2i = simplex[i]
            for j in range(i + 1, m):
                wj, p1j, p2j = simplex[j]
                e = _sub3(wj, wi)
                e2 = _dot3(e, e)
                if e2 <= 1e-30:
                    continue
                t = -_dot3(wi, e) / e2
                if 0.0 < t < 1.0:
                    s = 1.0 - t
                    vc = (s * wi[0] + t * wj[0], s * wi[1] + t * wj[1], s * wi[2] + t * wj[2])
                    dc = _norm3(vc)
                    if dc < best_dist:
                        best_dist = dc
                        best_v = vc
                        best_p1 = (s * p1i[0] + t * p1j[0], s * p1i[1] + t * p1j[1], s * p1i[2] + t * p1j[2])
                        best_p2 = (s * p2i[0] + t * p2j[0], s * p2i[1] + t * p2j[1], s * p2i[2] + t * p2j[2])
                        best_active = [simplex[i], simplex[j]]

    # 3. Triangles
    if m >= 3:
        for i in range(m):
            wi, p1i, p2i = simplex[i]
            for j in range(i + 1, m):
                wj, p1j, p2j = simplex[j]
                e1 = _sub3(wj, wi)
                a11 = _dot3(e1, e1)
                for k in range(j + 1, m):
                    wk, p1k, p2k = simplex[k]
                    e2 = _sub3(wk, wi)
                    a12 = _dot3(e1, e2)
                    a22 = _dot3(e2, e2)
                    det = a11 * a22 - a12 * a12
                    if det <= 1e-30 * max(1.0, a11 * a22):
                        continue
                    r1 = -_dot3(wi, e1)
                    r2 = -_dot3(wi, e2)
                    t1 = (a22 * r1 - a12 * r2) / det
                    t2 = (a11 * r2 - a12 * r1) / det
                    t0 = 1.0 - t1 - t2
                    if t0 > 0.0 and t1 > 0.0 and t2 > 0.0:
                        vc = (
                            t0 * wi[0] + t1 * wj[0] + t2 * wk[0],
                            t0 * wi[1] + t1 * wj[1] + t2 * wk[1],
                            t0 * wi[2] + t1 * wj[2] + t2 * wk[2],
                        )
                        dc = _norm3(vc)
                        if dc < best_dist:
                            best_dist = dc
                            best_v = vc
                            best_p1 = (
                                t0 * p1i[0] + t1 * p1j[0] + t2 * p1k[0],
                                t0 * p1i[1] + t1 * p1j[1] + t2 * p1k[1],
                                t0 * p1i[2] + t1 * p1j[2] + t2 * p1k[2],
                            )
                            best_p2 = (
                                t0 * p2i[0] + t1 * p2j[0] + t2 * p2k[0],
                                t0 * p2i[1] + t1 * p2j[1] + t2 * p2k[1],
                                t0 * p2i[2] + t1 * p2j[2] + t2 * p2k[2],
                            )
                            best_active = [simplex[i], simplex[j], simplex[k]]

    # 4. Tetrahedron (checks origin containment directly)
    if m == 4:
        w0, p10, p20 = simplex[0]
        w1, p11, p21 = simplex[1]
        w2, p12, p22 = simplex[2]
        w3, p13, p23 = simplex[3]
        e1 = _sub3(w1, w0)
        e2 = _sub3(w2, w0)
        e3 = _sub3(w3, w0)
        c23 = _cross3(e2, e3)
        det = _dot3(e1, c23)
        scale_t = max(1.0, _norm3(e1) * _norm3(e2) * _norm3(e3))
        if abs(det) > 1e-30 * scale_t:
            rhs = (-w0[0], -w0[1], -w0[2])
            inv_d = 1.0 / det
            t1 = _dot3(rhs, c23) * inv_d
            t2 = _dot3(e1, _cross3(rhs, e3)) * inv_d
            t3 = _dot3(e1, _cross3(e2, rhs)) * inv_d
            t0 = 1.0 - t1 - t2 - t3
            if min(t0, t1, t2, t3) >= -1e-12:
                w_cl = [max(0.0, t0), max(0.0, t1), max(0.0, t2), max(0.0, t3)]
                ws = sum(w_cl)
                if ws > 0.0:
                    w_cl = [x / ws for x in w_cl]
                    vc = (
                        w_cl[0] * w0[0] + w_cl[1] * w1[0] + w_cl[2] * w2[0] + w_cl[3] * w3[0],
                        w_cl[0] * w0[1] + w_cl[1] * w1[1] + w_cl[2] * w2[1] + w_cl[3] * w3[1],
                        w_cl[0] * w0[2] + w_cl[1] * w1[2] + w_cl[2] * w2[2] + w_cl[3] * w3[2],
                    )
                    dc = _norm3(vc)
                    if dc < best_dist:
                        best_dist = dc
                        best_v = vc
                        best_p1 = (
                            w_cl[0] * p10[0] + w_cl[1] * p11[0] + w_cl[2] * p12[0] + w_cl[3] * p13[0],
                            w_cl[0] * p10[1] + w_cl[1] * p11[1] + w_cl[2] * p12[1] + w_cl[3] * p13[1],
                            w_cl[0] * p10[2] + w_cl[1] * p11[2] + w_cl[2] * p12[2] + w_cl[3] * p13[2],
                        )
                        best_p2 = (
                            w_cl[0] * p20[0] + w_cl[1] * p21[0] + w_cl[2] * p22[0] + w_cl[3] * p23[0],
                            w_cl[0] * p20[1] + w_cl[1] * p21[1] + w_cl[2] * p22[1] + w_cl[3] * p23[1],
                            w_cl[0] * p20[2] + w_cl[1] * p21[2] + w_cl[2] * p22[2] + w_cl[3] * p23[2],
                        )
                        best_active = [simplex[idx_s] for idx_s in range(4) if w_cl[idx_s] > 0.0]

    return best_v, best_p1, best_p2, best_active


def _gjk_certified_cyl_distance(
    h1: Tuple[float, float, float],
    u1: Tuple[float, float, float],
    l1: float,
    r1: float,
    h2: Tuple[float, float, float],
    u2: Tuple[float, float, float],
    l2: float,
    r2: float,
    init_dir: Tuple[float, float, float],
) -> Tuple[bool, float]:
    """Exact GJK + alternating-projection distance solver with certified separation or certified intersection.

    Returns ``(certified_intersects, exact_distance)``. Never claims intersection without verifying
    an explicit common witness point ``p*`` with ``dist(p*, C1) <= 1e-11`` and ``dist(p*, C2) <= 1e-11``.
    """

    def _sup_m(d: Tuple[float, float, float]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        q1 = _cyl_support_tuple(h1, u1, l1, r1, d)
        q2 = _cyl_support_tuple(h2, u2, l2, r2, (-d[0], -d[1], -d[2]))
        return _sub3(q1, q2), q1, q2

    def _is_certified_witness(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> bool:
        mid = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]), 0.5 * (p1[2] + p2[2]))
        return (
            _point_to_cylinder_dist(mid, h1, u1, l1, r1) <= 1e-11
            and _point_to_cylinder_dist(mid, h2, u2, l2, r2) <= 1e-11
        )

    d0 = init_dir if _norm3(init_dir) > 1e-12 else (0.0, 0.0, 1.0)
    simplex = [_sup_m((-d0[0], -d0[1], -d0[2]))]

    best_dist = math.inf
    best_p1 = simplex[0][1]
    best_p2 = simplex[0][2]
    best_lb = -math.inf

    for _ in range(160):
        v, p1, p2, active = _gjk_closest_simplex(simplex)
        dist = _norm3(v)
        if dist < best_dist:
            best_dist = dist
            best_p1 = p1
            best_p2 = p2
        if dist <= 1e-13:
            if _is_certified_witness(p1, p2):
                return True, 0.0
            break
        inv_d = 1.0 / dist
        n_hat = (v[0] * inv_d, v[1] * inv_d, v[2] * inv_d)
        w, q1, q2 = _sup_m((-n_hat[0], -n_hat[1], -n_hat[2]))
        lb = _dot3(n_hat, w)
        if lb > best_lb:
            best_lb = lb
        if dist - lb <= 1e-13 * max(1.0, dist):
            break
        if any(_norm3(_sub3(w, a[0])) <= 1e-14 * max(1.0, dist) for a in active):
            break
        simplex = active + [(w, q1, q2)]

    # Polish with exact alternating projection onto both convex cylinders/disks if duality gap remains.
    if best_dist > 1e-13 and (best_dist - best_lb) > 1e-12 * max(1.0, best_dist):
        p1_c = best_p1
        p2_c = best_p2
        for _ in range(256):
            p1_c = _project_point_onto_cylinder(p2_c, h1, u1, l1, r1)
            p2_c = _project_point_onto_cylinder(p1_c, h2, u2, l2, r2)
            diff = _sub3(p1_c, p2_c)
            d_c = _norm3(diff)
            if d_c < best_dist:
                best_dist = d_c
                best_p1 = p1_c
                best_p2 = p2_c
            if d_c <= 1e-13:
                if _is_certified_witness(p1_c, p2_c):
                    return True, 0.0
                break
            inv_dc = 1.0 / d_c
            nh = (diff[0] * inv_dc, diff[1] * inv_dc, diff[2] * inv_dc)
            w_p, _, _ = _sup_m((-nh[0], -nh[1], -nh[2]))
            lb_p = _dot3(nh, w_p)
            if lb_p > best_lb:
                best_lb = lb_p
            if d_c - best_lb <= 1e-13 * max(1.0, d_c):
                break

    # A pair of nearby witnesses is an upper bound only. A separating
    # support plane must independently close the gap before reporting space.
    if best_lb > 0.0 and best_dist - best_lb <= 1e-12 * max(1.0, best_dist):
        return False, _clean_zero(best_dist)
    if best_dist <= 1e-11 and _is_certified_witness(best_p1, best_p2):
        return True, 0.0
    raise GbrTentingQCError("INTER_SCREW_CLEARANCE_UNRESOLVED")


def _epa_cylinder_penetration_local(
    h1: np.ndarray,
    u1: np.ndarray,
    l1: float,
    r1: float,
    h2: np.ndarray,
    u2: np.ndarray,
    l2: float,
    r2: float,
    b1: np.ndarray,
    b2: np.ndarray,
    b3: np.ndarray,
) -> float:
    """Antipodally symmetric intrinsic-frame EPA penetration depth (called ONLY on certified intersections)."""

    def _overlap_along(d_vec: np.ndarray) -> float:
        nrm = float(np.linalg.norm(d_vec))
        if nrm <= 1e-15:
            return math.inf
        dn = d_vec / nrm
        du1 = float(np.dot(u1, dn))
        du2 = float(np.dot(u2, dn))
        max1 = float(np.dot(h1, dn)) + l1 * max(0.0, du1) + r1 * math.sqrt(max(0.0, 1.0 - min(1.0, du1 * du1)))
        min2 = float(np.dot(h2, dn)) + l2 * min(0.0, du2) - r2 * math.sqrt(max(0.0, 1.0 - min(1.0, du2 * du2)))
        return max1 - min2

    best_dirs: List[Tuple[float, np.ndarray]] = []
    # Antipodally symmetric structural directions: invariant to (C1, C2) swap and screw_id.
    for special in (b1, -b1, b2, -b2, b3, -b3, u1, -u1, u2, -u2):
        sn = float(np.linalg.norm(special))
        if sn <= 1e-15:
            continue
        dn = special / sn
        best_dirs.append((_overlap_along(dn), dn))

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
            best_dirs.append((ov, d_vec))

    best_dirs.sort(key=lambda item: item[0])
    min_ov = best_dirs[0][0]

    # Polish the top 4 grid seeds on S^2 to avoid local minima while keeping swap symmetry.
    for seed_ov, seed_dir in best_dirs[:4]:
        d_cur = seed_dir / float(np.linalg.norm(seed_dir))
        ov_cur = seed_ov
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
        if ov_cur < min_ov:
            min_ov = ov_cur

    return max(0.0, min_ov)


def _barrel_rim_clearance(
    h: Tuple[float, float, float], u: Tuple[float, float, float], length: float, radius: float,
    other: Tuple[float, float, float], v: Tuple[float, float, float], span: float, r: float,
) -> Optional[float]:
    """Resolve barrel/rim contact by projecting the other end disks normal to u.

    In this plane the disks become ellipses. A nearest projected rim point
    certifies a signed gap only if it supports the entire other cylinder and
    the corresponding barrel point lies between the end planes.
    """
    if length == 0.0:
        return None
    major = _safe_unit_vec3(_cross3(u, v), "ellipse_major")
    minor = _cross3(major, u)
    a = r
    b = r * abs(_dot3(u, v))
    for end in ((0.0, span) if span else (0.0,)):
        center = tuple(x + end * y for x, y in zip(_sub3(other, h), v))
        x, y = _dot3(center, major), _dot3(center, minor)
        if b > 0.0 and math.hypot(x / a, y / b) <= 1.0:
            continue
        if b == 0.0 and y == 0.0 and abs(x) <= a:
            continue
        # Lagrange multiplier for the nearest point on an ellipse.
        # The norm decreases monotonically from >1 to <=1 over this bracket.
        lo, hi = 0.0, math.hypot(a * x, b * y)
        for _ in range(64):
            lam = 0.5 * (lo + hi)
            if lam == 0.0:
                break
            if math.hypot(a * x / (a * a + lam), b * y / (b * b + lam)) > 1.0:
                lo = lam
            else:
                hi = lam
        if hi == 0.0:
            continue
        nx, ny = x * hi / (a * a + hi), y * hi / (b * b + hi)
        rho = math.hypot(nx, ny)
        if rho == 0.0:
            continue
        n = tuple((nx * e + ny * f) / rho for e, f in zip(major, minor))
        # Use the true support of the whole cylinder. If the opposite end
        # is closer, this end's projected ellipse alone proves nothing.
        q = _cyl_support_tuple(_sub3(other, h), v, span, r, tuple(-z for z in n))
        axial = _dot3(q, u)
        radial = tuple(z - axial * d for z, d in zip(q, u))
        distance = _norm3(radial)
        support = _dot3(q, n)
        if support < 0.0 or abs(distance - support) > 1e-12:
            continue
        gap = support - radius
        # For penetration, a ball of radius -gap about q must fit inside
        # the barrel. This gives the matching lower bound on translation.
        if min(axial, length - axial) >= max(0.0, -gap):
            return _clean_zero(gap)
    return None


def _cylinder_pair_signed_clearance_geom(
    h1_w: Tuple[float, float, float],
    u1_w: Tuple[float, float, float],
    l1: float,
    r1: float,
    h2_w: Tuple[float, float, float],
    u2_w: Tuple[float, float, float],
    l2: float,
    r2: float,
) -> float:
    """Exact ID-independent, SE(3)-invariant 3D cylinder/disk pair signed surface clearance."""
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

    # Case 1: Parallel or anti-parallel axes -> exact closed form (handles cylinders & coplanar disks).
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
        if half_z == 0.0 and dz <= 1e-11 * max(1.0, sum_r, rho_delta):
            dz = 0.0
        dr = max(0.0, rho_delta - sum_r)
        if dz > 0.0 or dr > 0.0:
            return _clean_zero(math.hypot(dz, dr))
        if half_z == 0.0:
            return _clean_zero(-(sum_r - rho_delta))
        return _clean_zero(-min(half_z - abs(z_delta), sum_r - rho_delta))

    # Build geometrically symmetric intrinsic orthonormal basis (e1, e2, e3) from (u1, u2) ONLY:
    # swapping (1, 2) preserves e1 and negates (e2, e3) -> zero screw_id dependence & exact swap symmetry.
    v_sum = (u1_w[0] + u2_w[0], u1_w[1] + u2_w[1], u1_w[2] + u2_w[2])
    v_diff = (u1_w[0] - u2_w[0], u1_w[1] - u2_w[1], u1_w[2] - u2_w[2])
    if _norm3(v_sum) >= _norm3(v_diff):
        e1 = _safe_unit_vec3(v_sum, "sym_e1")
        d_proj = _dot3(v_diff, e1)
        v_diff_orth = (v_diff[0] - d_proj * e1[0], v_diff[1] - d_proj * e1[1], v_diff[2] - d_proj * e1[2])
        e2 = _safe_unit_vec3(v_diff_orth, "sym_e2")
    else:
        e2 = _safe_unit_vec3(v_diff, "sym_e2")
        s_proj = _dot3(v_sum, e2)
        v_sum_orth = (v_sum[0] - s_proj * e2[0], v_sum[1] - s_proj * e2[1], v_sum[2] - s_proj * e2[2])
        e1 = _safe_unit_vec3(v_sum_orth, "sym_e1")
    e3 = _safe_unit_vec3(_cross3(e1, e2), "sym_e3")

    mid_w = (0.5 * (c1_w[0] + c2_w[0]), 0.5 * (c1_w[1] + c2_w[1]), 0.5 * (c1_w[2] + c2_w[2]))

    def _to_sym_pt(pt_w: Tuple[float, float, float]) -> Tuple[float, float, float]:
        rel = _sub3(pt_w, mid_w)
        return (_dot3(rel, e1), _dot3(rel, e2), _dot3(rel, e3))

    def _to_sym_vec(v_w: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return (_dot3(v_w, e1), _dot3(v_w, e2), _dot3(v_w, e3))

    h1 = _to_sym_pt(h1_w)
    u1 = _safe_unit_vec3(_to_sym_vec(u1_w), "sym_u1")
    h2 = _to_sym_pt(h2_w)
    u2 = _safe_unit_vec3(_to_sym_vec(u2_w), "sym_u2")
    c1 = (h1[0] + 0.5 * l1 * u1[0], h1[1] + 0.5 * l1 * u1[1], h1[2] + 0.5 * l1 * u1[2])
    c2 = (h2[0] + 0.5 * l2 * u2[0], h2[1] + 0.5 * l2 * u2[1], h2[2] + 0.5 * l2 * u2[2])

    # Case 2: Exact barrel-to-barrel KKT fast path when both cylinders have positive length.
    if l1 > 0.0 and l2 > 0.0:
        d0 = _sub3(h1, h2)
        b = _dot3(u1, u2)
        denom = 1.0 - b * b
        if denom > 1e-24:
            d_p = _dot3(u1, d0)
            e_p = _dot3(u2, d0)
            t1_star = (b * e_p - d_p) / denom
            t2_star = (e_p - b * d_p) / denom
            d_perp = abs(d0[2])  # e3 = (0, 0, 1) is the exact unit common perpendicular!
            if 0.0 <= t1_star <= l1 and 0.0 <= t2_star <= l2:
                if d_perp >= r1 + r2:
                    return _clean_zero(d_perp - (r1 + r2))
                pen = _epa_cylinder_penetration_local(
                    np.asarray(h1, dtype=np.float64),
                    np.asarray(u1, dtype=np.float64),
                    l1,
                    r1,
                    np.asarray(h2, dtype=np.float64),
                    np.asarray(u2, dtype=np.float64),
                    l2,
                    r2,
                    np.array([1.0, 0.0, 0.0], dtype=np.float64),
                    np.array([0.0, 1.0, 0.0], dtype=np.float64),
                    np.array([0.0, 0.0, 1.0], dtype=np.float64),
                )
                return _clean_zero(-pen)

    # Case 3: A barrel tangent to a rim has a nonsmooth support function.
    # Resolve it before iterative distance or sampled penetration estimates.
    gap = _barrel_rim_clearance(h1, u1, l1, r1, h2, u2, l2, r2)
    if gap is None:
        gap = _barrel_rim_clearance(h2, u2, l2, r2, h1, u1, l1, r1)
    if gap is not None:
        return gap

    # Case 4: V2-167 minimizes each end disk against the other cylinder by
    # rim-angle bisection. Zero full length represents a head disk. Use the
    # separating plane only when the matching witness closes the duality gap.
    _, _, lower, upper, overlap, certified = _cylinder_distance_bounds(
        c1, u1, r1, l1, c2, u2, r2, l2
    )
    if certified and not overlap and 0.0 < lower <= upper:
        return lower

    # Case 5: Unsigned bounds cannot establish penetration. Require a common
    # witness or independent converged separation bounds before proceeding.
    intersects, exact_dist = _gjk_certified_cyl_distance(h1, u1, l1, r1, h2, u2, l2, r2, _sub3(c1, c2))
    if not intersects:
        return _clean_zero(exact_dist)

    pen_depth = _epa_cylinder_penetration_local(
        np.asarray(h1, dtype=np.float64),
        np.asarray(u1, dtype=np.float64),
        l1,
        r1,
        np.asarray(h2, dtype=np.float64),
        np.asarray(u2, dtype=np.float64),
        l2,
        r2,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    return _clean_zero(-max(pen_depth, 0.0))


def _cylinder_pair_signed_clearance(
    s1: TentingScrewSpec,
    s2: TentingScrewSpec,
    origin_shift: Tuple[float, float, float],
) -> float:
    """Exact 3D shaft-to-shaft right-circular-cylinder signed surface clearance (ID-independent)."""
    h1_w = _sub3(s1.head_center_lps, origin_shift)
    h2_w = _sub3(s2.head_center_lps, origin_shift)
    return _cylinder_pair_signed_clearance_geom(
        h1_w,
        s1.axis_head_to_tip_lps,
        s1.total_length_mm,
        s1.shaft_radius_mm,
        h2_w,
        s2.axis_head_to_tip_lps,
        s2.total_length_mm,
        s2.shaft_radius_mm,
    )


def _screw_head_pair_signed_clearance(
    s1: TentingScrewSpec,
    s2: TentingScrewSpec,
    origin_shift: Tuple[float, float, float],
) -> float:
    """Exact 3D head-disk envelope signed clearance between two screws (head-head and head-shaft)."""
    h1_w = _sub3(s1.head_center_lps, origin_shift)
    h2_w = _sub3(s2.head_center_lps, origin_shift)
    u1_w = s1.axis_head_to_tip_lps
    u2_w = s2.axis_head_to_tip_lps
    c_hh = _cylinder_pair_signed_clearance_geom(
        h1_w, u1_w, 0.0, s1.head_radius_mm, h2_w, u2_w, 0.0, s2.head_radius_mm
    )
    c_h1s2 = _cylinder_pair_signed_clearance_geom(
        h1_w, u1_w, 0.0, s1.head_radius_mm, h2_w, u2_w, s2.total_length_mm, s2.shaft_radius_mm
    )
    c_h2s1 = _cylinder_pair_signed_clearance_geom(
        h2_w, u2_w, 0.0, s2.head_radius_mm, h1_w, u1_w, s1.total_length_mm, s1.shaft_radius_mm
    )
    return _clean_zero(min(c_hh, c_h1s2, c_h2s1))


# =============================================================================
# Max Adjacent Screw-Head Span (Closed-Ball Gabriel Graph union EMST)
# =============================================================================


def _compute_max_adjacent_screw_span(
    screws: Sequence[TentingScrewSpec],
) -> Optional[float]:
    n = len(screws)
    if n < 2:
        return None
    # Sort canonically by screw_id for bit-for-bit permutation invariance.
    ordered = sorted(screws, key=lambda s: s.screw_id)
    # Work directly on point differences so recentering cannot change their sign.
    heads = [s.head_center_lps for s in ordered]
    coord_ulp = [max(math.ulp(x) for x in h) for h in heads]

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

    # 2. Closed-Ball Gabriel Graph edges via exact Thales inner-product sign predicate:
    # h_k lies inside or on the diametral sphere of (h_i, h_j) iff (h_i - h_k) . (h_j - h_k) <= 0.
    for i in range(n):
        hi = heads[i]
        for j in range(i + 1, n):
            hj = heads[j]
            is_gabriel = True
            for k in range(n):
                if k == i or k == j:
                    continue
                hk = heads[k]
                u_vec = _sub3(hi, hk)
                v_vec = _sub3(hj, hk)
                nu = _norm3(u_vec)
                nv = _norm3(v_vec)
                if nu <= 1e-14 or nv <= 1e-14:
                    is_gabriel = False
                    break
                dot_uv = _exact_dot3(u_vec, v_vec)
                # Only absorb roundoff from the input pose and vector subtractions.
                # A relative tolerance on the sphere radius erases resolved positive dots.
                tol_uv = (2.0 * max(coord_ulp[i], coord_ulp[j], coord_ulp[k]) * (nu + nv)
                          + 4.0 * math.ulp(nu * nv))
                if dot_uv <= tol_uv:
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

    # At a fixed set of convex weights the footprint is a disk with the
    # weighted center AND radius. An upper hull face needs at most three
    # supports (a point, a segment or a triangle in its supporting plane).
    best_h = max((heights[i] for i in range(k_cnt)
                  if _norm3(_sub3(d_perp, p_perp[i])) <= eff_radii[i] + fp_tol), default=None)
    by_height = sorted(range(k_cnt), key=heights.__getitem__)
    for i, j in combinations(by_height, 2):
        if best_h is not None and best_h >= heights[j]:
            continue
        edge = _sub3(p_perp[j], p_perp[i])
        dij = _norm3(edge)
        rel = _sub3(d_perp, p_perp[i])
        ri = eff_radii[i]
        dr = eff_radii[j] - ri
        # Minimize gap to find a feasible weight, including nested disks.
        if dr <= -dij:
            feasible = 0.0
        elif dr >= dij:
            continue  # the larger, higher disk was already checked
        else:
            direction = tuple(x / dij for x in edge)
            u = _dot3(rel, direction)
            v = _norm3(_cross3(rel, direction))
            slope = dr / math.sqrt((dij - dr) * (dij + dr))
            feasible = max(0.0, min(1.0, (u + v * slope) / dij))

        def gap(weight: float) -> float:
            return math.hypot(*(x - weight * y for x, y in zip(rel, edge))) - (ri + weight * dr)

        if gap(feasible) > fp_tol:
            continue
        # The gap is convex. Move toward the higher disk up to the last
        # feasible weight, without adding the footprint tolerance to its radius.
        outside = 1.0
        for _ in range(54):
            mid = 0.5 * (feasible + outside)
            if gap(mid) <= 0.0:
                feasible = mid
            else:
                outside = mid
        pair_h = heights[i] + feasible * (heights[j] - heights[i])
        if best_h is None or pair_h > best_h:
            best_h = pair_h

    def triangle_height(a, b, c, i, j, k) -> Optional[float]:
        ab, ac, ad = _sub3(b, a), _sub3(c, a), _sub3(d_perp, a)
        det = _dot3(dome_axis, _cross3(ab, ac))
        if abs(det) <= 1e-14 * _norm3(ab) * _norm3(ac):
            return None
        wj = _dot3(dome_axis, _cross3(ad, ac)) / det
        wk = _dot3(dome_axis, _cross3(ab, ad)) / det
        wi = 1.0 - wj - wk
        if min(wi, wj, wk) < -1e-12:
            return None
        wi, wj, wk = max(0.0, wi), max(0.0, wj), max(0.0, wk)
        return (wi * heights[i] + wj * heights[j] + wk * heights[k]) / (wi + wj + wk)

    for i, j, k in combinations(by_height, 3):
        if best_h is not None and best_h >= heights[k]:
            continue
        a, b, c = p_perp[i], p_perp[j], p_perp[k]
        # A horizontal face may include interior points of all three disks.
        center_h = triangle_height(a, b, c, i, j, k)
        if center_h is not None and (best_h is None or center_h > best_h):
            best_h = center_h
        if heights[k] == heights[i]:
            continue
        # For a sloping supporting plane the three tangent rims share
        # an outward unit direction n. Interpolate the low/high disks to
        # the middle height, then solve n.(b-interpolated_center) = delta_r.
        w = (heights[j] - heights[i]) / (heights[k] - heights[i])
        delta = tuple(y - (x + w * (z - x)) for x, y, z in zip(a, b, c))
        delta_r = eff_radii[i] + w * (eff_radii[k] - eff_radii[i]) - eff_radii[j]
        length = _norm3(delta)
        if length == 0.0 or abs(delta_r) > length:
            continue
        e = tuple(x / length for x in delta)
        f = _cross3(dome_axis, e)
        cosine = delta_r / length
        sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
        for sign in (-1.0, 1.0):
            n = tuple(cosine * x + sign * sine * y for x, y in zip(e, f))
            rims = [tuple(x + eff_radii[m] * y for x, y in zip(p_perp[m], n)) for m in (i, j, k)]
            h = triangle_height(*rims, i, j, k)
            if h is not None and (best_h is None or h > best_h):
                best_h = h

    if best_h is not None:
        return True, _clean_zero(best_h - h_target)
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
    per_screw_head_obs: List[Optional[float]] = []
    min_obs_all: Optional[float] = None
    min_head_obs_all: Optional[float] = None
    for s in screws:
        if n_ob == 0:
            per_screw_obs.append(None)
            per_screw_head_obs.append(None)
        else:
            s_min = math.inf
            h_min = math.inf
            for ob in obstacles:
                pts = ob.points_lps
                for seg_i in range(len(pts) - 1):
                    # Preserve original endpoints for the adaptive exact projection.
                    # Recentring here would round away the distant anchor residual.
                    pa, pb = pts[seg_i], pts[seg_i + 1]
                    c_val = _cylinder_to_segment_signed_clearance(
                        s.head_center_lps,
                        s.axis_head_to_tip_lps,
                        s.total_length_mm,
                        s.shaft_radius_mm,
                        pa,
                        pb,
                        ob.safety_radius_mm,
                    )
                    if c_val < s_min:
                        s_min = c_val
                    ch_val = _cylinder_to_segment_signed_clearance(
                        s.head_center_lps,
                        s.axis_head_to_tip_lps,
                        0.0,
                        s.head_radius_mm,
                        pa,
                        pb,
                        ob.safety_radius_mm,
                    )
                    if ch_val < h_min:
                        h_min = ch_val
            s_min_clean = _clean_zero(s_min)
            h_min_clean = _clean_zero(h_min)
            per_screw_obs.append(s_min_clean)
            per_screw_head_obs.append(h_min_clean)
            if min_obs_all is None or s_min_clean < min_obs_all:
                min_obs_all = s_min_clean
            if min_head_obs_all is None or h_min_clean < min_head_obs_all:
                min_head_obs_all = h_min_clean

    min_inter_sc: Optional[float] = None
    min_inter_sc_head: Optional[float] = None
    if n_sc >= 2:
        best_isc = math.inf
        best_isc_head = math.inf
        for i in range(n_sc):
            for j in range(i + 1, n_sc):
                c_pair = _cylinder_pair_signed_clearance(screws[i], screws[j], origin_shift)
                if c_pair < best_isc:
                    best_isc = c_pair
                ch_pair = _screw_head_pair_signed_clearance(screws[i], screws[j], origin_shift)
                if ch_pair < best_isc_head:
                    best_isc_head = ch_pair
        min_inter_sc = _clean_zero(best_isc)
        min_inter_sc_head = _clean_zero(best_isc_head)

    max_span = _compute_max_adjacent_screw_span(screws)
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
        "per_screw_min_head_obs": per_screw_head_obs,
        "min_obstacle_clearance_mm": min_obs_all,
        "min_head_obstacle_clearance_mm": min_head_obs_all,
        "min_inter_screw_clearance_mm": min_inter_sc,
        "min_inter_screw_head_clearance_mm": min_inter_sc_head,
        "max_inter_screw_span_mm": max_span,
        "dome_axis_lps": dome_axis,
        "dome_targets": dome_targets,
    }


# =============================================================================
# Trusted Source Bone-Geometry Binding & Independent Bone Recomputation
# =============================================================================


class _TrustedBoneRecord:
    """Immutable validated source bone-mesh record bound by canonical SHA-256."""

    __slots__ = (
        "sha256",
        "n_vertices",
        "n_faces",
        "topo_valid",
        "bone_centroid",
        "tri_a",
        "tri_b",
        "tri_c",
        "tri_normals",
        "tri_norm_len",
        "tri_center",
        "tri_rad",
        "mesh_scale",
        "nbytes",
    )

    def __init__(
        self,
        *,
        sha256: str,
        n_vertices: int,
        n_faces: int,
        topo_valid: bool,
        bone_centroid: np.ndarray,
        tri_a: np.ndarray,
        tri_b: np.ndarray,
        tri_c: np.ndarray,
        tri_normals: np.ndarray,
        tri_norm_len: np.ndarray,
        tri_center: np.ndarray,
        tri_rad: np.ndarray,
        mesh_scale: float,
    ) -> None:
        self.sha256 = sha256
        self.n_vertices = n_vertices
        self.n_faces = n_faces
        self.topo_valid = topo_valid
        for arr in (bone_centroid, tri_a, tri_b, tri_c, tri_normals, tri_norm_len, tri_center, tri_rad):
            arr.flags.writeable = False
        self.bone_centroid = bone_centroid
        self.tri_a = tri_a
        self.tri_b = tri_b
        self.tri_c = tri_c
        self.tri_normals = tri_normals
        self.tri_norm_len = tri_norm_len
        self.tri_center = tri_center
        self.tri_rad = tri_rad
        self.mesh_scale = mesh_scale
        self.nbytes = int(
            bone_centroid.nbytes
            + tri_a.nbytes
            + tri_b.nbytes
            + tri_c.nbytes
            + tri_normals.nbytes
            + tri_norm_len.nbytes
            + tri_center.nbytes
            + tri_rad.nbytes
        )


def _compute_bone_mesh_sha256(v_bone: np.ndarray, f_bone: np.ndarray) -> str:
    v_clean = np.where(v_bone == 0.0, 0.0, v_bone)
    v_le = np.ascontiguousarray(v_clean, dtype="<f8")
    f_le = np.ascontiguousarray(f_bone, dtype="<i8")
    h = hashlib.sha256()
    h.update(b"ivn.gbr_tenting_qc.bone_mesh.v1\x00")
    h.update(struct.pack("<QQ", int(len(v_le)), int(len(f_le))))
    h.update(v_le.tobytes())
    h.update(f_le.tobytes())
    return h.hexdigest()


def _build_trusted_bone_record(v_bone: np.ndarray, f_bone: np.ndarray, sha: str) -> _TrustedBoneRecord:
    topo_valid, bone_centroid, v_topo, f_topo, mesh_scale = _validate_and_weld_bone_mesh(v_bone, f_bone)
    if topo_valid:
        tri_a = np.ascontiguousarray(v_topo[f_topo[:, 0]], dtype=np.float64)
        tri_b = np.ascontiguousarray(v_topo[f_topo[:, 1]], dtype=np.float64)
        tri_c = np.ascontiguousarray(v_topo[f_topo[:, 2]], dtype=np.float64)
        tri_normals = np.ascontiguousarray(np.cross(tri_b - tri_a, tri_c - tri_a), dtype=np.float64)
        tri_norm_len = np.ascontiguousarray(np.linalg.norm(tri_normals, axis=1), dtype=np.float64)
        tri_center = np.ascontiguousarray((tri_a + tri_b + tri_c) / 3.0, dtype=np.float64)
        tri_rad = np.ascontiguousarray(
            np.maximum(
                np.maximum(
                    np.linalg.norm(tri_a - tri_center, axis=1),
                    np.linalg.norm(tri_b - tri_center, axis=1),
                ),
                np.linalg.norm(tri_c - tri_center, axis=1),
            ),
            dtype=np.float64,
        )
        bc = np.ascontiguousarray(bone_centroid, dtype=np.float64)
    else:
        bc = np.zeros(3, dtype=np.float64)
        tri_a = np.empty((0, 3), dtype=np.float64)
        tri_b = np.empty((0, 3), dtype=np.float64)
        tri_c = np.empty((0, 3), dtype=np.float64)
        tri_normals = np.empty((0, 3), dtype=np.float64)
        tri_norm_len = np.empty((0,), dtype=np.float64)
        tri_center = np.empty((0, 3), dtype=np.float64)
        tri_rad = np.empty((0,), dtype=np.float64)
    return _TrustedBoneRecord(
        sha256=sha,
        n_vertices=int(len(v_bone)),
        n_faces=int(len(f_bone)),
        topo_valid=bool(topo_valid),
        bone_centroid=bc,
        tri_a=tri_a,
        tri_b=tri_b,
        tri_c=tri_c,
        tri_normals=tri_normals,
        tri_norm_len=tri_norm_len,
        tri_center=tri_center,
        tri_rad=tri_rad,
        mesh_scale=float(mesh_scale),
    )


def _make_trusted_bone_store() -> Tuple[
    Callable[[np.ndarray, np.ndarray], _TrustedBoneRecord],
    Callable[[str], Optional[_TrustedBoneRecord]],
    Callable[[object, str], None],
]:
    """Create process-private closure store binding verified source bone meshes by SHA-256."""
    max_entries = 64
    max_cache_bytes = 192 * 1024 * 1024
    lru_cache: "OrderedDict[str, _TrustedBoneRecord]" = OrderedDict()
    pinned: Dict[str, List[Any]] = {}  # sha -> [record, refcount]
    cache_bytes = 0

    def _evict_lru() -> None:
        nonlocal cache_bytes
        while lru_cache and (len(lru_cache) > max_entries or cache_bytes > max_cache_bytes):
            _, old_rec = lru_cache.popitem(last=False)
            cache_bytes -= old_rec.nbytes

    def _put_lru(rec: _TrustedBoneRecord) -> None:
        nonlocal cache_bytes
        if rec.sha256 in pinned:
            return
        if rec.sha256 in lru_cache:
            lru_cache.move_to_end(rec.sha256)
            return
        lru_cache[rec.sha256] = rec
        cache_bytes += rec.nbytes
        _evict_lru()

    def _lookup(sha: str) -> Optional[_TrustedBoneRecord]:
        if not _is_valid_sha256_hex(sha):
            return None
        pin_entry = pinned.get(sha)
        if pin_entry is not None:
            return pin_entry[0]
        rec = lru_cache.get(sha)
        if rec is not None:
            lru_cache.move_to_end(sha)
        return rec

    def _register(v_bone: np.ndarray, f_bone: np.ndarray) -> _TrustedBoneRecord:
        sha = _compute_bone_mesh_sha256(v_bone, f_bone)
        existing = _lookup(sha)
        if existing is not None:
            return existing
        rec = _build_trusted_bone_record(v_bone, f_bone, sha)
        _put_lru(rec)
        return rec

    def _unpin(sha: str) -> None:
        entry = pinned.get(sha)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            rec = entry[0]
            del pinned[sha]
            if rec.nbytes <= 64 * 1024 * 1024:
                _put_lru(rec)

    def _pin(qc_obj: object, sha: str) -> None:
        nonlocal cache_bytes
        entry = pinned.get(sha)
        if entry is not None:
            entry[1] += 1
        else:
            rec = lru_cache.pop(sha, None)
            if rec is None:
                return
            cache_bytes -= rec.nbytes
            pinned[sha] = [rec, 1]
        weakref.finalize(qc_obj, _unpin, sha)

    return _register, _lookup, _pin


_REGISTER_BONE_MESH, _LOOKUP_BONE_RECORD, _PIN_QC_BONE_RECORD = _make_trusted_bone_store()


def _compute_bone_dependent_evidence(
    rec: _TrustedBoneRecord,
    screws: Tuple[TentingScrewSpec, ...],
    defect_targets: Tuple[DefectCoverageTargetSpec, ...],
    indep: Dict[str, Any],
) -> Dict[str, Any]:
    """Recompute every bone-dependent screw purchase/gap/overpenetration and target occlusion from ``rec``."""
    per_screw_bone: List[Dict[str, Any]] = []
    any_missing_standoff = False

    for s_spec in screws:
        h_rel = np.asarray(s_spec.head_center_lps, dtype=np.float64) - rec.bone_centroid
        u_dir = np.asarray(s_spec.axis_head_to_tip_lps, dtype=np.float64)
        tlen = s_spec.total_length_mm

        intervals, first_entry = _continuous_intraosseous_intervals(
            h_rel,
            u_dir,
            tlen,
            rec.tri_a,
            rec.tri_b,
            rec.tri_c,
            rec.tri_normals,
            rec.tri_norm_len,
            rec.tri_center,
            rec.tri_rad,
            rec.mesh_scale,
        )

        if intervals:
            a1 = _clean_zero(max(0.0, min(tlen, intervals[0][0])))
            b_last = _clean_zero(max(a1, min(tlen, intervals[-1][1])))
            pur_raw = _safe_sorted_fsum([b - a for a, b in intervals], "purchase_intervals")
            pur = _clean_zero(max(0.0, min(b_last - a1, pur_raw)))
            gap = _clean_zero(max(0.0, (b_last - a1) - pur))
            ovp = _clean_zero(max(0.0, tlen - b_last))
            standoff: Optional[float] = a1
            st_err: Optional[float] = _clean_zero(abs(a1 - s_spec.target_tenting_standoff_mm))
        else:
            pur = 0.0
            gap = 0.0
            ovp = 0.0
            if first_entry is not None:
                standoff = _clean_zero(max(tlen, first_entry))
                st_err = _clean_zero(abs(standoff - s_spec.target_tenting_standoff_mm))
            else:
                standoff = None
                st_err = None
                any_missing_standoff = True

        per_screw_bone.append(
            {
                "intraosseous_purchase_mm": pur,
                "measured_standoff_mm": standoff,
                "standoff_error_mm": st_err,
                "internal_void_gap_mm": gap,
                "apical_overpenetration_mm": ovp,
            }
        )

    dome_axis = indep["dome_axis_lps"]
    dome_ax_arr = np.asarray(dome_axis, dtype=np.float64) if dome_axis is not None else None
    per_target_occluded: List[bool] = []
    for dt_spec, (in_fp, canopy_th) in zip(defect_targets, indep["dome_targets"]):
        if not in_fp or canopy_th is None or dome_ax_arr is None:
            per_target_occluded.append(False)
            continue
        occluded = False
        if canopy_th > _BONE_OCCLUSION_EPS_MM:
            d_rel = np.asarray(dt_spec.defect_point_lps, dtype=np.float64) - rec.bone_centroid
            occ_intervals, _ = _continuous_intraosseous_intervals(
                d_rel,
                dome_ax_arr,
                canopy_th,
                rec.tri_a,
                rec.tri_b,
                rec.tri_c,
                rec.tri_normals,
                rec.tri_norm_len,
                rec.tri_center,
                rec.tri_rad,
                rec.mesh_scale,
                occlusion=True,
            )
            occ_len = _safe_sorted_fsum([b - a for a, b in occ_intervals], "occlusion_intervals")
            if occ_len > _BONE_OCCLUSION_EPS_MM:
                occluded = True
        per_target_occluded.append(occluded)

    return {
        "per_screw_bone": per_screw_bone,
        "any_missing_standoff": any_missing_standoff,
        "per_target_occluded": per_target_occluded,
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
    min_head_obstacle_clearance_mm: Optional[float],
    min_inter_screw_clearance_mm: Optional[float],
    min_inter_screw_head_clearance_mm: Optional[float],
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
        if (
            min_intraosseous_purchase_mm <= 0.0
            or min_intraosseous_purchase_mm
            < thresholds.min_intraosseous_purchase_mm - _lower_boundary_tol(thresholds.min_intraosseous_purchase_mm)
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
            < thresholds.min_tenting_dome_height_mm - _lower_boundary_tol(thresholds.min_tenting_dome_height_mm)
            or max_tenting_standoff_mm
            > thresholds.max_tenting_dome_height_mm + _boundary_tol(thresholds.max_tenting_dome_height_mm)
        ):
            reasons.append("TENTING_HEIGHT_OUT_OF_RANGE")

    if n_screws >= 1 and n_obstacles >= 1:
        assert min_obstacle_clearance_mm is not None
        assert min_head_obstacle_clearance_mm is not None
        obs_thr = thresholds.min_obstacle_clearance_mm
        obs_tol = _lower_boundary_tol(obs_thr)
        if min_obstacle_clearance_mm < obs_thr - obs_tol or min_head_obstacle_clearance_mm < obs_thr - obs_tol:
            reasons.append("OBSTACLE_CLEARANCE_VIOLATION")

    if n_screws >= 2:
        assert min_inter_screw_clearance_mm is not None
        assert min_inter_screw_head_clearance_mm is not None
        assert max_inter_screw_span_mm is not None
        isc_thr = thresholds.min_inter_screw_clearance_mm
        if (
            min_inter_screw_clearance_mm < isc_thr - _lower_boundary_tol(isc_thr)
            or min_inter_screw_head_clearance_mm < -_boundary_tol(0.0)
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
    """Self-verifying 3D GBR tenting-screw purchase, clearance, and membrane dome QC report.

    Clearance scope:
    - ``min_obstacle_clearance_mm`` & ``min_inter_screw_clearance_mm`` are shaft-cylinder-only.
    - ``min_head_obstacle_clearance_mm`` & ``min_inter_screw_head_clearance_mm`` check the
      separate 3D screw-head disk envelope.
    """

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
    min_head_obstacle_clearance_mm: Optional[float]
    min_inter_screw_clearance_mm: Optional[float]
    min_inter_screw_head_clearance_mm: Optional[float]
    max_inter_screw_span_mm: Optional[float]
    min_defect_graft_thickness_mm: Optional[float]
    min_defect_thickness_margin_mm: Optional[float]
    all_defects_covered: bool
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    bone_mesh_sha256: str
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
        n_bv = _require_exact_int(raw["n_bone_vertices"], "n_bone_vertices", min_value=3, max_value=_MAX_VERTICES)
        n_bf = _require_exact_int(raw["n_bone_faces"], "n_bone_faces", min_value=1, max_value=_MAX_FACES)
        # Closed 2-manifold in R^3 requires at least 4 vertices and 4 faces (minimal tetrahedron).
        if topo_ok and (n_bv < 4 or n_bf < 4):
            raise GbrTentingQCError("mesh_topology_valid: IMPOSSIBLE_CLOSED_MANIFOLD_COUNTS")

        bone_sha = raw["bone_mesh_sha256"]
        if not _is_valid_sha256_hex(bone_sha):
            raise GbrTentingQCError("bone_mesh_sha256: INVALID_SHA256_HEX")
        bone_rec = _LOOKUP_BONE_RECORD(bone_sha)
        if bone_rec is None:
            raise GbrTentingQCError("bone_mesh_sha256: UNVERIFIABLE_BONE_GEOMETRY")
        if n_bv != bone_rec.n_vertices or n_bf != bone_rec.n_faces or topo_ok is not bone_rec.topo_valid:
            raise GbrTentingQCError("bone_mesh: TOPOLOGY_OR_COUNTS_MISMATCH_TRUSTED_GEOMETRY")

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
            "min_head_obstacle_clearance_mm",
            "min_inter_screw_clearance_mm",
            "min_inter_screw_head_clearance_mm",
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
                min_head_obstacle_clearance_mm=None,
                min_inter_screw_clearance_mm=None,
                min_inter_screw_head_clearance_mm=None,
                max_inter_screw_span_mm=None,
                all_defects_covered=False,
                thresholds=thr,
            )
            if reasons != exp_reasons or status != exp_status or passed is not exp_passed:
                raise GbrTentingQCError("verdict: MISMATCH_WHEN_MESH_INVALID")
            return

        # Mesh topology valid -> independently recompute BOTH bone-independent AND bone-dependent metrics!
        if len(raw_per_sc) != n_sc or len(raw_per_dt) != n_dt:
            raise GbrTentingQCError("telemetry_tuples: LENGTH_MISMATCH")

        indep = _compute_screw_obstacle_and_dome_independent(raw_screws, raw_targets, raw_obstacles)
        bone_ev = _compute_bone_dependent_evidence(bone_rec, raw_screws, raw_targets, indep)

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
        any_missing_standoff = bone_ev["any_missing_standoff"]

        for idx, (s_spec, s_meas, exp_obs_min, exp_head_obs_min, exp_bone) in enumerate(
            zip(
                raw_screws,
                raw_per_sc,
                indep["per_screw_min_obs"],
                indep["per_screw_min_head_obs"],
                bone_ev["per_screw_bone"],
            )
        ):
            if type(s_meas) is not TentingScrewMeasurement:
                raise GbrTentingQCError(f"per_screw[{idx}]: INVALID_TYPE")
            smd = TentingScrewMeasurement.validate(s_meas)
            if smd["screw_id"] != s_spec.screw_id:
                raise GbrTentingQCError(f"per_screw[{idx}]: SCREW_ID_MISMATCH")
            pur = smd["intraosseous_purchase_mm"]
            gap = smd["internal_void_gap_mm"]
            ovp = smd["apical_overpenetration_mm"]
            st = smd["measured_standoff_mm"]
            st_err = smd["standoff_error_mm"]
            tlen = s_spec.total_length_mm
            if pur > tlen + 1e-11 or gap > tlen + 1e-11 or ovp > tlen + 1e-11:
                raise GbrTentingQCError(f"per_screw[{idx}]: EXCEEDS_TOTAL_LENGTH")

            if not _float_matches(pur, exp_bone["intraosseous_purchase_mm"]):
                raise GbrTentingQCError(f"per_screw[{idx}]: PURCHASE_MISMATCH_RECOMPUTED")
            if not _float_matches(gap, exp_bone["internal_void_gap_mm"]):
                raise GbrTentingQCError(f"per_screw[{idx}]: INTERNAL_VOID_GAP_MISMATCH_RECOMPUTED")
            if not _float_matches(ovp, exp_bone["apical_overpenetration_mm"]):
                raise GbrTentingQCError(f"per_screw[{idx}]: OVERPENETRATION_MISMATCH_RECOMPUTED")
            exp_st = exp_bone["measured_standoff_mm"]
            exp_st_err = exp_bone["standoff_error_mm"]
            if exp_st is None:
                if st is not None or st_err is not None:
                    raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_MISMATCH_RECOMPUTED")
            else:
                if st is None or st_err is None or not _float_matches(st, exp_st) or not _float_matches(st_err, exp_st_err):
                    raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_MISMATCH_RECOMPUTED")

            if pur > 0.0:
                if st is None or st_err is None:
                    raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_REQUIRED_WHEN_PURCHASE_POSITIVE")
                if st >= tlen + 1e-11 or not _float_matches(st + pur + gap + ovp, tlen):
                    raise GbrTentingQCError(f"per_screw[{idx}]: SHAFT_LENGTH_CONSERVATION_VIOLATED")
                exp_err = _clean_zero(abs(st - s_spec.target_tenting_standoff_mm))
                if not _float_matches(st_err, exp_err):
                    raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_ERROR_MISMATCH")
            else:
                if ovp != 0.0 or gap != 0.0:
                    raise GbrTentingQCError(f"per_screw[{idx}]: OVERPENETRATION_OR_GAP_WITHOUT_PURCHASE")
                if st is not None:
                    if st < tlen - 1e-9:
                        raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_INSIDE_SHAFT_WITHOUT_PURCHASE")
                    exp_err = _clean_zero(abs(st - s_spec.target_tenting_standoff_mm))
                    assert st_err is not None
                    if not _float_matches(st_err, exp_err):
                        raise GbrTentingQCError(f"per_screw[{idx}]: STANDOFF_ERROR_MISMATCH")

            actual_obs = smd["min_obstacle_clearance_mm"]
            actual_head_obs = smd["min_head_obstacle_clearance_mm"]
            if exp_obs_min is None:
                if actual_obs is not None or actual_head_obs is not None:
                    raise GbrTentingQCError(f"per_screw[{idx}]: OBSTACLE_CLEARANCE_MUST_BE_NONE")
            else:
                if actual_obs is None or not _float_matches(actual_obs, exp_obs_min):
                    raise GbrTentingQCError(f"per_screw[{idx}]: OBSTACLE_CLEARANCE_MISMATCH_RECOMPUTED")
                if actual_head_obs is None or not _float_matches(actual_head_obs, exp_head_obs_min):
                    raise GbrTentingQCError(f"per_screw[{idx}]: HEAD_OBSTACLE_CLEARANCE_MISMATCH_RECOMPUTED")

            # Row tolerances apply to serialization only, never to the verdict.
            purchases.append(exp_bone["intraosseous_purchase_mm"])
            overpens.append(exp_bone["apical_overpenetration_mm"])
            if exp_st is not None:
                standoffs.append(exp_st)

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
        _check_opt_float("min_head_obstacle_clearance_mm", indep["min_head_obstacle_clearance_mm"], allow_neg=True)
        _check_opt_float("min_inter_screw_clearance_mm", indep["min_inter_screw_clearance_mm"], allow_neg=True)
        _check_opt_float(
            "min_inter_screw_head_clearance_mm", indep["min_inter_screw_head_clearance_mm"], allow_neg=True
        )
        _check_opt_float("max_inter_screw_span_mm", indep["max_inter_screw_span_mm"], allow_neg=False)

        ach_thicknesses: List[float] = []
        ach_margins: List[float] = []
        exp_all_cov = True
        for idx, (dt_spec, dt_meas, (exp_in_fp, exp_canopy_th), exp_occ) in enumerate(
            zip(raw_targets, raw_per_dt, indep["dome_targets"], bone_ev["per_target_occluded"])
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
            if dmd["occluded_by_bone"] is not exp_occ:
                raise GbrTentingQCError(f"per_defect_target[{idx}]: BONE_OCCLUSION_MISMATCH_RECOMPUTED")
            if exp_in_fp and not exp_occ:
                assert exp_canopy_th is not None
                assert dmd["achieved_graft_thickness_mm"] is not None
                assert dmd["thickness_margin_mm"] is not None
                if not _float_matches(dmd["achieved_graft_thickness_mm"], exp_canopy_th):
                    raise GbrTentingQCError(f"per_defect_target[{idx}]: GRAFT_THICKNESS_MISMATCH_RECOMPUTED")
                req = dt_spec.required_graft_thickness_mm
                margin = exp_canopy_th - req
                if not _float_matches(dmd["thickness_margin_mm"], margin):
                    raise GbrTentingQCError(f"per_defect_target[{idx}]: MARGIN_MISMATCH_RECOMPUTED")
                ach_thicknesses.append(exp_canopy_th)
                ach_margins.append(margin)
                covered = exp_canopy_th > 0.0 and exp_canopy_th >= req - _lower_boundary_tol(req)
            else:
                covered = False
            if dmd["covered"] is not covered:
                raise GbrTentingQCError(f"per_defect_target[{idx}]: COVERED_MISMATCH_RECOMPUTED")
            exp_all_cov = exp_all_cov and covered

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
            min_head_obstacle_clearance_mm=indep["min_head_obstacle_clearance_mm"],
            min_inter_screw_clearance_mm=indep["min_inter_screw_clearance_mm"],
            min_inter_screw_head_clearance_mm=indep["min_inter_screw_head_clearance_mm"],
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

    bone_rec = _REGISTER_BONE_MESH(v_bone, f_bone)
    if not bone_rec.topo_valid:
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
            min_head_obstacle_clearance_mm=None,
            min_inter_screw_clearance_mm=None,
            min_inter_screw_head_clearance_mm=None,
            max_inter_screw_span_mm=None,
            all_defects_covered=False,
            thresholds=thresholds,
        )
        qc_invalid = GbrTentingQC(
            case_id=clean_case_id,
            thresholds=thresholds,
            screws=screws_tuple,
            defect_targets=targets_tuple,
            obstacles=obstacles_tuple,
            mesh_topology_valid=False,
            n_bone_vertices=bone_rec.n_vertices,
            n_bone_faces=bone_rec.n_faces,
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
            min_head_obstacle_clearance_mm=None,
            min_inter_screw_clearance_mm=None,
            min_inter_screw_head_clearance_mm=None,
            max_inter_screw_span_mm=None,
            min_defect_graft_thickness_mm=None,
            min_defect_thickness_margin_mm=None,
            all_defects_covered=False,
            status=status,
            passed=passed,
            failure_reasons=reasons,
            bone_mesh_sha256=bone_rec.sha256,
        )
        _PIN_QC_BONE_RECORD(qc_invalid, bone_rec.sha256)
        return qc_invalid

    indep = _compute_screw_obstacle_and_dome_independent(screws_tuple, targets_tuple, obstacles_tuple)
    bone_ev = _compute_bone_dependent_evidence(bone_rec, screws_tuple, targets_tuple, indep)

    per_screw_meas: List[TentingScrewMeasurement] = []
    purchases: List[float] = []
    overpens: List[float] = []
    standoffs: List[float] = []
    any_missing_standoff = bone_ev["any_missing_standoff"]

    for s_spec, s_obs_min, s_head_obs_min, b_row in zip(
        screws_tuple,
        indep["per_screw_min_obs"],
        indep["per_screw_min_head_obs"],
        bone_ev["per_screw_bone"],
    ):
        pur = b_row["intraosseous_purchase_mm"]
        gap = b_row["internal_void_gap_mm"]
        ovp = b_row["apical_overpenetration_mm"]
        standoff = b_row["measured_standoff_mm"]
        st_err = b_row["standoff_error_mm"]
        if standoff is not None:
            standoffs.append(standoff)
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
                internal_void_gap_mm=gap,
                min_head_obstacle_clearance_mm=s_head_obs_min,
            )
        )

    dome_axis = indep["dome_axis_lps"]

    per_target_meas: List[DefectCoverageMeasurement] = []
    ach_thicknesses: List[float] = []
    ach_margins: List[float] = []
    all_cov = True

    for dt_spec, (in_fp, canopy_th), occluded in zip(
        targets_tuple, indep["dome_targets"], bone_ev["per_target_occluded"]
    ):
        req_t = dt_spec.required_graft_thickness_mm
        if not in_fp or canopy_th is None or dome_axis is None:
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
            cov = canopy_th > 0.0 and canopy_th >= req_t - _lower_boundary_tol(req_t)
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
        min_head_obstacle_clearance_mm=indep["min_head_obstacle_clearance_mm"],
        min_inter_screw_clearance_mm=indep["min_inter_screw_clearance_mm"],
        min_inter_screw_head_clearance_mm=indep["min_inter_screw_head_clearance_mm"],
        max_inter_screw_span_mm=indep["max_inter_screw_span_mm"],
        all_defects_covered=all_cov,
        thresholds=thresholds,
    )

    qc_out = GbrTentingQC(
        case_id=clean_case_id,
        thresholds=thresholds,
        screws=screws_tuple,
        defect_targets=targets_tuple,
        obstacles=obstacles_tuple,
        mesh_topology_valid=True,
        n_bone_vertices=bone_rec.n_vertices,
        n_bone_faces=bone_rec.n_faces,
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
        min_head_obstacle_clearance_mm=indep["min_head_obstacle_clearance_mm"],
        min_inter_screw_clearance_mm=indep["min_inter_screw_clearance_mm"],
        min_inter_screw_head_clearance_mm=indep["min_inter_screw_head_clearance_mm"],
        max_inter_screw_span_mm=indep["max_inter_screw_span_mm"],
        min_defect_graft_thickness_mm=min_dt_th,
        min_defect_thickness_margin_mm=min_dt_mar,
        all_defects_covered=all_cov,
        status=status,
        passed=passed,
        failure_reasons=reasons,
        bone_mesh_sha256=bone_rec.sha256,
    )
    _PIN_QC_BONE_RECORD(qc_out, bone_rec.sha256)
    return qc_out
