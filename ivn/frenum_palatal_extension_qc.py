"""V2-160 (BSP-M6-14): Full-Arch Surgical Guide Soft-Tissue Frenum Relief,
Mental-Foramen Flange Clearance & Posterior Palatal Vibrating-Line Extension QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Design invariants:
- Single coordinate frame: ``CBCT_LPS`` (mm).
- Zero hardcoded clinical or vendor defaults: every clearance, margin, over-extension,
  edge-thickness, and flange-depth threshold MUST be supplied explicitly by the caller.
- Full ``SE(3) 1000 mm`` invariance (< 1e-11), vertex/face/polyline permutation invariance,
  and scale-aware ULP boundary consistency (``1e-9 * max(1.0, abs(thr))``).
- Exact closed, manifold, positively oriented, self-intersection-free guide mesh check via
  ``SO(3)``-invariant Euclidean vertex welding (``<= 1e-9 * max(1, scale)``) +
  ``ivn.mesh_selfint.self_intersections(..., check_patch=True)``.
- Exact continuous 3D triangle-to-polyline-segment distance (Ericson Voronoi point-to-triangle,
  near-parallel-safe segment-to-segment, rational-fallback ``TriangleBVH`` transverse hit, and
  Van Oosterom & Strackee solid-angle winding number for buried-interior polylines — zero
  vertex-only blind spots!).
- Scale-safe unit direction normalization immune to ``1e200`` overflow and ``1e-320`` subnormal
  underflow for posterior palatal vibrating-line planes.
- Canonical zero-echo PHI / DICOM / Vietnamese / F06 / dataclass-dict / closed failure-reason
  guards imported and bound at module load directly from ``ivn.phi_f06_guard`` (zero duplicated
  regexes, NFC/NFD/NFKC duplicate identifier rejection).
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
    "FrenumPalatalExtensionQCError",
    "ALLOWED_ANATOMY_KINDS",
    "FRENUM_PALATAL_ALLOWED_STATUSES",
    "FRENUM_PALATAL_FAILURE_REASONS",
    "FRENUM_PALATAL_ALLOWED_FAILURE_REASONS",
    "AnatomicalReliefPolylineSpec",
    "VibratingLinePlaneSpec",
    "FrenumPalatalThresholds",
    "ReliefClearanceMeasurement",
    "FrenumPalatalExtensionQC",
    "evaluate_frenum_palatal_extension_qc",
]

# Bound module-load references so post-import monkeypatching on ivn.phi_f06_guard,
# ivn.mesh_selfint, math, or unicodedata cannot weaken validation.
_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_DICOM_GEOM_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)
_UNIDATA_NORM = unicodedata.normalize
_ISFINITE = math.isfinite
_HYPOT = math.hypot
_ISCLOSE = math.isclose
_FSUM = math.fsum
_LOG = math.log
_LOG1P = math.log1p
_PI = math.pi
_SELF_INTERSECTIONS = self_intersections
_TRIANGLE_BVH_CLS = TriangleBVH

ALLOWED_ANATOMY_KINDS: FrozenSet[str] = frozenset(
    {
        "labial_frenum",
        "buccal_frenum",
        "lingual_frenum",
        "mental_nerve_emergence",
        "mylohyoid_ridge",
        "hamular_notch",
    }
)
_MENTAL_ANATOMY_KIND: str = "mental_nerve_emergence"

FRENUM_PALATAL_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL"})

FRENUM_PALATAL_FAILURE_REASONS: Tuple[str, ...] = (
    "MESH_TOPOLOGY_INVALID",
    "FRENUM_IMPINGEMENT_VIOLATION",
    "MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION",
    "POSTERIOR_VIBRATING_LINE_OVEREXTENSION",
    "FLANGE_EDGE_TOO_THIN",
    "FLANGE_DEPTH_EXCEEDED",
)
FRENUM_PALATAL_ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(FRENUM_PALATAL_FAILURE_REASONS)

# Pure numerical / DoS safety bounds (NEVER clinical thresholds).
_MAX_ABS_COORD_MM: float = 1e9
_MAX_ABS_THRESHOLD: float = 1e9
# Derived geometric bounds aligned with [-_MAX_ABS_COORD_MM, +_MAX_ABS_COORD_MM]^3:
# max distance <= 2*sqrt(3)*1e9 (~3.464e9 mm), max volume <= (2e9)^3 = 8e27 mm^3,
# max total area over <= 4e6 faces <= 1e26 mm^2.
_MAX_ABS_DISTANCE_MM: float = 1e10
_MAX_SURFACE_AREA_MM2: float = 1e26
_MAX_VOLUME_MM3: float = 1e28
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_RELIEF_STRUCTURES: int = 512
_MAX_POLYLINE_POINTS: int = 100_000
_UNIT_AXIS_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9
_DEGEN_EDGE_SQ_TOL: float = 1e-24
_DEGEN_SIN_TOL: float = 1e-12
_WELD_REL_TOL: float = 1e-9

_ALLOWED_NP_FLOAT_TYPES: Tuple[type, ...] = (np.floating,)
_ALLOWED_NP_INT_TYPES: Tuple[type, ...] = (np.integer,)


class FrenumPalatalExtensionQCError(ValueError):
    """Fail-closed zero-echo domain error for frenum relief & palatal extension QC."""


# =============================================================================
# Strict Scalar, Identifier, Vector, Polyline, and Mesh Coercion Helpers
# =============================================================================


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _canonical_id_key(ident: str) -> str:
    """Canonical NFC/NFD/NFKC equivalence key for duplicate identifier rejection."""
    return _UNIDATA_NORM("NFKC", ident)


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        clean = _VALIDATE_CLEAN_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionQCError(str(exc)) from None
    if clean in _DICOM_GEOM_KEYS:
        raise FrenumPalatalExtensionQCError(f"{field_name}: PHI_MARKER_DETECTED")
    return clean


def _strict_float(
    value: Any,
    name: str,
    *,
    exact_float: bool = False,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_ABS_THRESHOLD,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_NUMERIC_TYPE")
    vtype = type(value)
    if exact_float:
        if vtype is not float:
            raise FrenumPalatalExtensionQCError(f"{name}: INVALID_FLOAT_FIELD")
        fv = value
    else:
        if vtype is float or vtype is int:
            try:
                fv = float(value)
            except (OverflowError, ValueError, TypeError):
                raise FrenumPalatalExtensionQCError(f"{name}: NUMERIC_OVERFLOW_OR_INVALID") from None
        elif isinstance(value, (_ALLOWED_NP_FLOAT_TYPES, _ALLOWED_NP_INT_TYPES)) and vtype.__module__ == "numpy":
            try:
                fv = float(value)
            except (OverflowError, ValueError, TypeError):
                raise FrenumPalatalExtensionQCError(f"{name}: NUMERIC_OVERFLOW_OR_INVALID") from None
        else:
            raise FrenumPalatalExtensionQCError(f"{name}: INVALID_NUMERIC_TYPE")
    if not _ISFINITE(fv):
        raise FrenumPalatalExtensionQCError(f"{name}: NON_FINITE_NUMBER")
    if max_abs is not None and abs(fv) > max_abs:
        raise FrenumPalatalExtensionQCError(f"{name}: NUMERIC_OUT_OF_RANGE")
    if not allow_negative and (fv < 0.0 or (fv == 0.0 and not allow_zero)):
        raise FrenumPalatalExtensionQCError(f"{name}: VALUE_OUT_OF_DOMAIN")
    return _clean_zero(fv)


def _strict_int(
    value: Any,
    name: str,
    *,
    exact_int: bool = False,
    min_value: int = 0,
    max_value: int = _MAX_FACES,
) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_INT_TYPE")
    vtype = type(value)
    if exact_int:
        if vtype is not int:
            raise FrenumPalatalExtensionQCError(f"{name}: INVALID_INT_FIELD")
        iv = value
    else:
        if vtype is int:
            iv = value
        elif isinstance(value, _ALLOWED_NP_INT_TYPES) and vtype.__module__ == "numpy":
            try:
                iv = int(value)
            except (OverflowError, ValueError, TypeError):
                raise FrenumPalatalExtensionQCError(f"{name}: INVALID_INT_VALUE") from None
        else:
            raise FrenumPalatalExtensionQCError(f"{name}: INVALID_INT_TYPE")
    if iv < min_value or iv > max_value:
        raise FrenumPalatalExtensionQCError(f"{name}: INT_OUT_OF_RANGE")
    return iv


def _strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_BOOL_FIELD")
    return value


def _safe_fsum(values: Sequence[float], name: str) -> float:
    for x in values:
        if not _ISFINITE(x):
            raise FrenumPalatalExtensionQCError(f"{name}: NON_FINITE_SUM_TERM")
    try:
        total = float(_FSUM(values))
    except (OverflowError, ValueError):
        raise FrenumPalatalExtensionQCError(f"{name}: SUM_OVERFLOW") from None
    if not _ISFINITE(total):
        raise FrenumPalatalExtensionQCError(f"{name}: NON_FINITE_SUM")
    return _clean_zero(total)


def _coerce_vec3(
    raw: Any,
    name: str,
    *,
    exact_tuple_of_floats: bool = False,
    max_abs: Optional[float] = _MAX_ABS_COORD_MM,
) -> Tuple[float, float, float]:
    if exact_tuple_of_floats:
        if type(raw) is not tuple or len(raw) != 3:
            raise FrenumPalatalExtensionQCError(f"{name}: INVALID_VEC3_TUPLE")
        return (
            _strict_float(raw[0], f"{name}[0]", exact_float=True, allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[1], f"{name}[1]", exact_float=True, allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[2], f"{name}[2]", exact_float=True, allow_negative=True, allow_zero=True, max_abs=max_abs),
        )
    vtype = type(raw)
    if vtype is tuple or vtype is list:
        if len(raw) != 3:
            raise FrenumPalatalExtensionQCError(f"{name}: VEC3_LENGTH_INVALID")
        return (
            _strict_float(raw[0], f"{name}[0]", allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[1], f"{name}[1]", allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[2], f"{name}[2]", allow_negative=True, allow_zero=True, max_abs=max_abs),
        )
    if vtype is np.ndarray:
        if raw.ndim != 1 or raw.shape != (3,) or raw.dtype == np.bool_ or raw.dtype.kind == "b":
            raise FrenumPalatalExtensionQCError(f"{name}: VEC3_ARRAY_INVALID")
        return (
            _strict_float(raw[0], f"{name}[0]", allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[1], f"{name}[1]", allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[2], f"{name}[2]", allow_negative=True, allow_zero=True, max_abs=max_abs),
        )
    raise FrenumPalatalExtensionQCError(f"{name}: VEC3_CONTAINER_INVALID")


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-320 subnormal underflow."""
    x, y, z = vec
    if not (_ISFINITE(x) and _ISFINITE(y) and _ISFINITE(z)):
        raise FrenumPalatalExtensionQCError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale == 0.0:
        raise FrenumPalatalExtensionQCError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = _HYPOT(sx, sy, sz)
    if not _ISFINITE(norm) or norm == 0.0:
        raise FrenumPalatalExtensionQCError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (_ISFINITE(ux) and _ISFINITE(uy) and _ISFINITE(uz)):
        raise FrenumPalatalExtensionQCError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _coerce_polyline_points(raw: Any, name: str) -> Tuple[Tuple[float, float, float], ...]:
    vtype = type(raw)
    if vtype is np.ndarray:
        if raw.dtype == np.bool_ or raw.dtype.kind == "b":
            raise FrenumPalatalExtensionQCError(f"{name}: BOOL_ARRAY_FORBIDDEN")
        if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 2 or raw.shape[0] > _MAX_POLYLINE_POINTS:
            raise FrenumPalatalExtensionQCError(f"{name}: INVALID_POLYLINE_SHAPE")
        if raw.dtype != object:
            if raw.dtype.kind not in "fiu":
                raise FrenumPalatalExtensionQCError(f"{name}: INVALID_POLYLINE_DTYPE")
            try:
                arr = np.ascontiguousarray(raw, dtype=np.float64)
            except (OverflowError, ValueError, TypeError):
                raise FrenumPalatalExtensionQCError(f"{name}: FLOAT64_CONVERSION_FAILED") from None
            if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _MAX_ABS_COORD_MM:
                raise FrenumPalatalExtensionQCError(f"{name}: NON_FINITE_OR_OUT_OF_RANGE")
            return tuple(
                (_clean_zero(float(row[0])), _clean_zero(float(row[1])), _clean_zero(float(row[2])))
                for row in arr
            )
        rows_obj: List[Tuple[float, float, float]] = []
        for idx in range(raw.shape[0]):
            rows_obj.append(
                (
                    _strict_float(raw[idx, 0], f"{name}[{idx}][0]", allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_COORD_MM),
                    _strict_float(raw[idx, 1], f"{name}[{idx}][1]", allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_COORD_MM),
                    _strict_float(raw[idx, 2], f"{name}[{idx}][2]", allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_COORD_MM),
                )
            )
        return tuple(rows_obj)

    if vtype is not tuple and vtype is not list:
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_POLYLINE_CONTAINER")
    n_pts = len(raw)
    if n_pts < 2 or n_pts > _MAX_POLYLINE_POINTS:
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_POLYLINE_LENGTH")
    out: List[Tuple[float, float, float]] = []
    for idx, pt in enumerate(raw):
        out.append(_coerce_vec3(pt, f"{name}[{idx}]", max_abs=_MAX_ABS_COORD_MM))
    return tuple(out)


def _coerce_vertices(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset, np.ma.MaskedArray)):
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_VERTICES_CONTAINER")
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise FrenumPalatalExtensionQCError(f"{name}: BOOL_ARRAY_FORBIDDEN")
        if raw.dtype != object:
            if raw.dtype.kind not in "fiu":
                raise FrenumPalatalExtensionQCError(f"{name}: INVALID_VERTICES_DTYPE")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 3 or raw.shape[0] > _MAX_VERTICES:
                raise FrenumPalatalExtensionQCError(f"{name}: INVALID_VERTICES_SHAPE")
            try:
                v = np.ascontiguousarray(raw, dtype=np.float64)
            except (OverflowError, ValueError, TypeError):
                raise FrenumPalatalExtensionQCError(f"{name}: FLOAT64_CONVERSION_FAILED") from None
            if not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > _MAX_ABS_COORD_MM:
                raise FrenumPalatalExtensionQCError(f"{name}: NON_FINITE_OR_OUT_OF_RANGE")
            return v
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise FrenumPalatalExtensionQCError(f"{name}: ZERO_DIM_ARRAY_INVALID")
    if not isinstance(raw, _AbcIterable):
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_VERTICES_ITERABLE")

    rows: List[Tuple[float, float, float]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_VERTICES:
            raise FrenumPalatalExtensionQCError(f"{name}: VERTICES_LIMIT_EXCEEDED")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset, np.ma.MaskedArray)):
            raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_VERTEX_ROW")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: ZERO_DIM_ARRAY_INVALID")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "fiu":
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_VERTEX_DTYPE")
            if row.ndim != 1 or row.shape != (3,):
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_VERTEX_SHAPE")
            try:
                arr = np.asarray(row, dtype=np.float64)
            except (OverflowError, ValueError, TypeError):
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: FLOAT64_CONVERSION_FAILED") from None
            if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _MAX_ABS_COORD_MM:
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: NON_FINITE_OR_OUT_OF_RANGE")
            rows.append((float(arr[0]), float(arr[1]), float(arr[2])))
            continue
        if not isinstance(row, _AbcIterable):
            raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_VERTEX_ROW")
        vals: List[float] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_VERTEX_LENGTH")
            vals.append(
                _strict_float(
                    item,
                    f"{name}[{r_idx}][{c_idx}]",
                    allow_negative=True,
                    allow_zero=True,
                    max_abs=_MAX_ABS_COORD_MM,
                )
            )
        if len(vals) != 3:
            raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_VERTEX_LENGTH")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 3:
        raise FrenumPalatalExtensionQCError(f"{name}: TOO_FEW_VERTICES")
    return np.asarray(rows, dtype=np.float64)


def _coerce_faces(raw: Any, n_vertices: int, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset, np.ma.MaskedArray)):
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_FACES_CONTAINER")
    max_idx = min(n_vertices - 1, (1 << 62) - 1)
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise FrenumPalatalExtensionQCError(f"{name}: BOOL_ARRAY_FORBIDDEN")
        if raw.dtype != object:
            if raw.dtype.kind not in "iu":
                raise FrenumPalatalExtensionQCError(f"{name}: INVALID_FACES_DTYPE")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1 or raw.shape[0] > _MAX_FACES:
                raise FrenumPalatalExtensionQCError(f"{name}: INVALID_FACES_SHAPE")
            f_min = int(raw.min())
            f_max = int(raw.max())
            if f_min < 0 or f_max > max_idx:
                raise FrenumPalatalExtensionQCError(f"{name}: FACE_INDEX_OUT_OF_RANGE")
            return np.ascontiguousarray(raw, dtype=np.int64)
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise FrenumPalatalExtensionQCError(f"{name}: ZERO_DIM_ARRAY_INVALID")
    if not isinstance(raw, _AbcIterable):
        raise FrenumPalatalExtensionQCError(f"{name}: INVALID_FACES_ITERABLE")

    rows: List[Tuple[int, int, int]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_FACES:
            raise FrenumPalatalExtensionQCError(f"{name}: FACES_LIMIT_EXCEEDED")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset, np.ma.MaskedArray)):
            raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_FACE_ROW")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: ZERO_DIM_ARRAY_INVALID")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "iu":
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_FACE_DTYPE")
            if row.ndim != 1 or row.shape != (3,):
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_FACE_SHAPE")
            r0, r1, r2 = int(row[0]), int(row[1]), int(row[2])
            if min(r0, r1, r2) < 0 or max(r0, r1, r2) > max_idx:
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: FACE_INDEX_OUT_OF_RANGE")
            rows.append((r0, r1, r2))
            continue
        if not isinstance(row, _AbcIterable):
            raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_FACE_ROW")
        vals: List[int] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_FACE_LENGTH")
            vals.append(_strict_int(item, f"{name}[{r_idx}][{c_idx}]", min_value=0, max_value=max_idx))
        if len(vals) != 3:
            raise FrenumPalatalExtensionQCError(f"{name}[{r_idx}]: INVALID_FACE_LENGTH")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 1:
        raise FrenumPalatalExtensionQCError(f"{name}: TOO_FEW_FACES")
    return np.asarray(rows, dtype=np.int64)


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/vendor defaults)
# =============================================================================


@dataclass(frozen=True)
class AnatomicalReliefPolylineSpec:
    """Anatomical soft-tissue or neurovascular relief polyline in ``CBCT_LPS`` (mm).

    Zero hardcoded clinical defaults: ``required_clearance_mm > 0`` is mandatory.
    """

    relief_id: str
    anatomy_kind: str
    points_lps: Tuple[Tuple[float, float, float], ...]
    required_clearance_mm: float

    def __post_init__(self) -> None:
        if type(self) is not AnatomicalReliefPolylineSpec:
            raise FrenumPalatalExtensionQCError("relief_spec: SUBCLASS_FORBIDDEN")
        rid = _guard_identifier(self.relief_id, "relief_id")
        kind = self.anatomy_kind
        if type(kind) is not str or kind not in ALLOWED_ANATOMY_KINDS:
            raise FrenumPalatalExtensionQCError("anatomy_kind: INVALID_ANATOMY_KIND")
        pts = _coerce_polyline_points(self.points_lps, "points_lps")
        req = _strict_float(self.required_clearance_mm, "required_clearance_mm", allow_negative=False, allow_zero=False)
        object.__setattr__(self, "relief_id", rid)
        object.__setattr__(self, "anatomy_kind", kind)
        object.__setattr__(self, "points_lps", pts)
        object.__setattr__(self, "required_clearance_mm", req)
        AnatomicalReliefPolylineSpec.validate(self)

    def validate(self) -> None:
        _validate_relief_spec_raw(self)


def _validate_relief_spec_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _RELIEF_SPEC_FIELDS,
            label="relief_spec",
            expected_type=AnatomicalReliefPolylineSpec,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionQCError(str(exc)) from None
    _guard_identifier(raw["relief_id"], "relief_id")
    kind = raw["anatomy_kind"]
    if type(kind) is not str or kind not in ALLOWED_ANATOMY_KINDS:
        raise FrenumPalatalExtensionQCError("anatomy_kind: INVALID_ANATOMY_KIND")
    pts = raw["points_lps"]
    if type(pts) is not tuple or len(pts) < 2 or len(pts) > _MAX_POLYLINE_POINTS:
        raise FrenumPalatalExtensionQCError("points_lps: INVALID_POLYLINE_TUPLE")
    for idx, pt in enumerate(pts):
        _coerce_vec3(pt, f"points_lps[{idx}]", exact_tuple_of_floats=True, max_abs=_MAX_ABS_COORD_MM)
    _strict_float(
        raw["required_clearance_mm"],
        "required_clearance_mm",
        exact_float=True,
        allow_negative=False,
        allow_zero=False,
    )
    return raw


@dataclass(frozen=True)
class VibratingLinePlaneSpec:
    """Posterior palatal vibrating-line termination plane in ``CBCT_LPS`` (mm).

    ``anterior_normal_lps`` points anteriorly (scale-norm safe on ``1e200`` / ``1e-320``),
    so any guide point ``p`` with ``dot(p - plane_point_lps, anterior_normal_lps) < 0``
    over-extends posteriorly past the vibrating line.
    """

    plane_point_lps: Tuple[float, float, float]
    anterior_normal_lps: Tuple[float, float, float]
    enforce_posterior_limit: bool = True

    def __post_init__(self) -> None:
        if type(self) is not VibratingLinePlaneSpec:
            raise FrenumPalatalExtensionQCError("vibrating_line: SUBCLASS_FORBIDDEN")
        pt = _coerce_vec3(self.plane_point_lps, "plane_point_lps", max_abs=_MAX_ABS_COORD_MM)
        # Allow arbitrary finite magnitudes on direction vector (1e200 / 1e-320 safe!).
        n_raw = _coerce_vec3(self.anterior_normal_lps, "anterior_normal_lps", max_abs=None)
        _safe_unit_vec3(n_raw, "anterior_normal_lps")
        enf = _strict_bool(self.enforce_posterior_limit, "enforce_posterior_limit")
        object.__setattr__(self, "plane_point_lps", pt)
        object.__setattr__(self, "anterior_normal_lps", n_raw)
        object.__setattr__(self, "enforce_posterior_limit", enf)
        VibratingLinePlaneSpec.validate(self)

    def unit_anterior_normal_lps(self) -> Tuple[float, float, float]:
        raw = _validate_vibrating_line_raw(self)
        return _safe_unit_vec3(raw["anterior_normal_lps"], "anterior_normal_lps")

    def validate(self) -> None:
        _validate_vibrating_line_raw(self)


def _validate_vibrating_line_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _VIBRATING_LINE_FIELDS,
            label="vibrating_line",
            expected_type=VibratingLinePlaneSpec,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionQCError(str(exc)) from None
    _coerce_vec3(raw["plane_point_lps"], "plane_point_lps", exact_tuple_of_floats=True, max_abs=_MAX_ABS_COORD_MM)
    n_vec = _coerce_vec3(raw["anterior_normal_lps"], "anterior_normal_lps", exact_tuple_of_floats=True, max_abs=None)
    _safe_unit_vec3(n_vec, "anterior_normal_lps")
    _strict_bool(raw["enforce_posterior_limit"], "enforce_posterior_limit")
    return raw


@dataclass(frozen=True)
class FrenumPalatalThresholds:
    """Explicit caller-supplied tolerances for frenum relief & palatal extension QC.

    Zero hardcoded clinical or vendor defaults: every threshold field is mandatory.
    """

    min_frenum_clearance_margin_mm: float
    min_mental_emergence_clearance_mm: float
    max_posterior_palatal_overextension_mm: float
    min_flange_edge_thickness_mm: float
    max_flange_extension_depth_mm: float

    def __post_init__(self) -> None:
        if type(self) is not FrenumPalatalThresholds:
            raise FrenumPalatalExtensionQCError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "min_frenum_clearance_margin_mm",
            _strict_float(self.min_frenum_clearance_margin_mm, "thresholds.min_frenum_clearance_margin_mm", allow_negative=False, allow_zero=True),
        )
        object.__setattr__(
            self,
            "min_mental_emergence_clearance_mm",
            _strict_float(self.min_mental_emergence_clearance_mm, "thresholds.min_mental_emergence_clearance_mm", allow_negative=False, allow_zero=True),
        )
        object.__setattr__(
            self,
            "max_posterior_palatal_overextension_mm",
            _strict_float(self.max_posterior_palatal_overextension_mm, "thresholds.max_posterior_palatal_overextension_mm", allow_negative=False, allow_zero=True),
        )
        object.__setattr__(
            self,
            "min_flange_edge_thickness_mm",
            _strict_float(self.min_flange_edge_thickness_mm, "thresholds.min_flange_edge_thickness_mm", allow_negative=False, allow_zero=False),
        )
        object.__setattr__(
            self,
            "max_flange_extension_depth_mm",
            _strict_float(self.max_flange_extension_depth_mm, "thresholds.max_flange_extension_depth_mm", allow_negative=False, allow_zero=False),
        )
        FrenumPalatalThresholds.validate(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


def _validate_thresholds_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=FrenumPalatalThresholds,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionQCError(str(exc)) from None
    _strict_float(raw["min_frenum_clearance_margin_mm"], "thresholds.min_frenum_clearance_margin_mm", exact_float=True, allow_negative=False, allow_zero=True)
    _strict_float(raw["min_mental_emergence_clearance_mm"], "thresholds.min_mental_emergence_clearance_mm", exact_float=True, allow_negative=False, allow_zero=True)
    _strict_float(raw["max_posterior_palatal_overextension_mm"], "thresholds.max_posterior_palatal_overextension_mm", exact_float=True, allow_negative=False, allow_zero=True)
    _strict_float(raw["min_flange_edge_thickness_mm"], "thresholds.min_flange_edge_thickness_mm", exact_float=True, allow_negative=False, allow_zero=False)
    _strict_float(raw["max_flange_extension_depth_mm"], "thresholds.max_flange_extension_depth_mm", exact_float=True, allow_negative=False, allow_zero=False)
    return raw


@dataclass(frozen=True)
class ReliefClearanceMeasurement:
    """Continuous 3D mesh-to-polyline clearance measurement for one anatomical structure."""

    relief_id: str
    anatomy_kind: str
    required_clearance_mm: float
    measured_clearance_mm: float
    clearance_margin_mm: float
    impinged: bool

    def __post_init__(self) -> None:
        if type(self) is not ReliefClearanceMeasurement:
            raise FrenumPalatalExtensionQCError("per_structure: SUBCLASS_FORBIDDEN")
        raw = _validate_measurement_raw(self)
        object.__setattr__(self, "required_clearance_mm", _clean_zero(raw["required_clearance_mm"]))
        object.__setattr__(self, "measured_clearance_mm", _clean_zero(raw["measured_clearance_mm"]))
        object.__setattr__(self, "clearance_margin_mm", _clean_zero(raw["clearance_margin_mm"]))

    def validate(self) -> None:
        _validate_measurement_raw(self)


def _validate_measurement_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _MEASUREMENT_FIELDS,
            label="per_structure",
            expected_type=ReliefClearanceMeasurement,
        )
    except PhiF06GuardError as exc:
        raise FrenumPalatalExtensionQCError(str(exc)) from None
    _guard_identifier(raw["relief_id"], "relief_id")
    kind = raw["anatomy_kind"]
    if type(kind) is not str or kind not in ALLOWED_ANATOMY_KINDS:
        raise FrenumPalatalExtensionQCError("per_structure.anatomy_kind: INVALID_ANATOMY_KIND")
    req = _strict_float(raw["required_clearance_mm"], "per_structure.required_clearance_mm", exact_float=True, allow_negative=False, allow_zero=False)
    meas = _strict_float(raw["measured_clearance_mm"], "per_structure.measured_clearance_mm", exact_float=True, allow_negative=False, allow_zero=True, max_abs=_MAX_ABS_DISTANCE_MM)
    margin = _strict_float(raw["clearance_margin_mm"], "per_structure.clearance_margin_mm", exact_float=True, allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_DISTANCE_MM)
    _strict_bool(raw["impinged"], "per_structure.impinged")
    exp_margin = _clean_zero(meas - req)
    if not _ISCLOSE(margin, exp_margin, rel_tol=1e-14, abs_tol=1e-14):
        raise FrenumPalatalExtensionQCError("per_structure.clearance_margin_mm: INCONSISTENT_WITH_CLEARANCE")
    return raw


def _structure_is_impinged(
    *,
    anatomy_kind: str,
    required_clearance_mm: float,
    measured_clearance_mm: float,
    clearance_margin_mm: float,
    min_frenum_clearance_margin_mm: float,
    min_mental_emergence_clearance_mm: float,
) -> bool:
    _ = clearance_margin_mm
    true_margin = _clean_zero(measured_clearance_mm - required_clearance_mm)
    if anatomy_kind == _MENTAL_ANATOMY_KIND:
        return (
            measured_clearance_mm < min_mental_emergence_clearance_mm - _boundary_tol(min_mental_emergence_clearance_mm)
            or true_margin < -_boundary_tol(required_clearance_mm)
        )
    return true_margin < min_frenum_clearance_margin_mm - _boundary_tol(min_frenum_clearance_margin_mm)


def _expected_failure_reasons_and_status(
    *,
    mesh_topology_valid: bool,
    frenum_impinged: bool,
    mental_impinged: bool,
    vibrating_line_enforced: bool,
    posterior_palatal_overextension_mm: Optional[float],
    flange_edge_thickness_mm: float,
    flange_extension_depth_mm: float,
    thr_raw: Dict[str, Any],
) -> Tuple[Tuple[str, ...], str, bool]:
    if not mesh_topology_valid:
        return ("MESH_TOPOLOGY_INVALID",), "FAIL", False
    reasons: List[str] = []
    thr_post_over = thr_raw["max_posterior_palatal_overextension_mm"]
    thr_edge_thick = thr_raw["min_flange_edge_thickness_mm"]
    thr_max_depth = thr_raw["max_flange_extension_depth_mm"]

    if frenum_impinged:
        reasons.append("FRENUM_IMPINGEMENT_VIOLATION")
    if mental_impinged:
        reasons.append("MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION")
    if (
        vibrating_line_enforced
        and posterior_palatal_overextension_mm is not None
        and posterior_palatal_overextension_mm > thr_post_over + _boundary_tol(thr_post_over)
    ):
        reasons.append("POSTERIOR_VIBRATING_LINE_OVEREXTENSION")
    if flange_edge_thickness_mm < thr_edge_thick - _boundary_tol(thr_edge_thick):
        reasons.append("FLANGE_EDGE_TOO_THIN")
    if flange_extension_depth_mm > thr_max_depth + _boundary_tol(thr_max_depth):
        reasons.append("FLANGE_DEPTH_EXCEEDED")

    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


@dataclass(frozen=True)
class FrenumPalatalExtensionQC:
    """Self-verifying QC report for surgical guide frenum relief & palatal extension."""

    case_id: str
    thresholds: FrenumPalatalThresholds
    mesh_topology_valid: bool
    n_guide_vertices: int
    n_guide_faces: int
    n_relief_structures: int
    n_frenum_structures: int
    n_mental_emergence_structures: int
    vibrating_line_enforced: bool
    vibrating_line_normal_unit_lps: Optional[Tuple[float, float, float]]
    guide_surface_area_mm2: Optional[float]
    guide_volume_mm3: Optional[float]
    min_frenum_clearance_mm: Optional[float]
    min_frenum_margin_mm: Optional[float]
    min_mental_emergence_clearance_mm: Optional[float]
    min_mental_emergence_margin_mm: Optional[float]
    posterior_palatal_overextension_mm: Optional[float]
    flange_edge_thickness_mm: float
    flange_extension_depth_mm: float
    per_structure: Tuple[ReliefClearanceMeasurement, ...]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        FrenumPalatalExtensionQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(
                self,
                _QC_FIELDS,
                label="frenum_palatal_qc",
                expected_type=FrenumPalatalExtensionQC,
            )
            reasons = _VALIDATE_CLOSED_REASONS(
                raw["failure_reasons"],
                FRENUM_PALATAL_ALLOWED_FAILURE_REASONS,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise FrenumPalatalExtensionQCError(str(exc)) from None
        clean_case_id = _guard_identifier(raw["case_id"], "case_id")

        thr_raw = _validate_thresholds_raw(raw["thresholds"])

        topo_ok = _strict_bool(raw["mesh_topology_valid"], "mesh_topology_valid")
        vib_enforced = _strict_bool(raw["vibrating_line_enforced"], "vibrating_line_enforced")
        passed_val = _strict_bool(raw["passed"], "passed")
        req_doc = _strict_bool(raw["requires_doctor_confirmation"], "requires_doctor_confirmation")
        phi_free = _strict_bool(raw["phi_free"], "phi_free")

        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise FrenumPalatalExtensionQCError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise FrenumPalatalExtensionQCError("review_mode: MUST_BE_DRAFT_AI")
        if req_doc is not True:
            raise FrenumPalatalExtensionQCError("requires_doctor_confirmation: MUST_BE_TRUE")
        if phi_free is not True:
            raise FrenumPalatalExtensionQCError("phi_free: MUST_BE_TRUE")

        n_gv = _strict_int(raw["n_guide_vertices"], "n_guide_vertices", exact_int=True, min_value=3, max_value=_MAX_VERTICES)
        n_gf = _strict_int(raw["n_guide_faces"], "n_guide_faces", exact_int=True, min_value=1, max_value=_MAX_FACES)
        n_rel = _strict_int(raw["n_relief_structures"], "n_relief_structures", exact_int=True, min_value=0, max_value=_MAX_RELIEF_STRUCTURES)
        n_frn = _strict_int(raw["n_frenum_structures"], "n_frenum_structures", exact_int=True, min_value=0, max_value=_MAX_RELIEF_STRUCTURES)
        n_mnt = _strict_int(raw["n_mental_emergence_structures"], "n_mental_emergence_structures", exact_int=True, min_value=0, max_value=_MAX_RELIEF_STRUCTURES)
        if n_frn + n_mnt != n_rel:
            raise FrenumPalatalExtensionQCError("relief_counts: SUM_MISMATCH")

        flange_thick = _strict_float(raw["flange_edge_thickness_mm"], "flange_edge_thickness_mm", exact_float=True, allow_negative=False, allow_zero=True)
        flange_depth = _strict_float(raw["flange_extension_depth_mm"], "flange_extension_depth_mm", exact_float=True, allow_negative=False, allow_zero=True)

        vib_norm_raw = raw["vibrating_line_normal_unit_lps"]
        if vib_norm_raw is None:
            if vib_enforced is not False:
                raise FrenumPalatalExtensionQCError("vibrating_line_enforced: MUST_BE_FALSE_WITHOUT_PLANE")
        else:
            vn = _coerce_vec3(vib_norm_raw, "vibrating_line_normal_unit_lps", exact_tuple_of_floats=True, max_abs=2.0)
            vn_norm = _HYPOT(vn[0], vn[1], vn[2])
            if not _ISFINITE(vn_norm) or abs(vn_norm - 1.0) > _UNIT_AXIS_TOL:
                raise FrenumPalatalExtensionQCError("vibrating_line_normal_unit_lps: NOT_UNIT_VECTOR")

        per_raw = raw["per_structure"]
        if type(per_raw) is not tuple:
            raise FrenumPalatalExtensionQCError("per_structure: MUST_BE_TUPLE")

        geom_metric_keys = (
            "guide_surface_area_mm2",
            "guide_volume_mm3",
            "min_frenum_clearance_mm",
            "min_frenum_margin_mm",
            "min_mental_emergence_clearance_mm",
            "min_mental_emergence_margin_mm",
            "posterior_palatal_overextension_mm",
        )

        post_over: Optional[float]
        frenum_impinged = False
        mental_impinged = False
        relief_ids_payload: List[str] = []

        if not topo_ok:
            if len(per_raw) != 0:
                raise FrenumPalatalExtensionQCError("per_structure: MUST_BE_EMPTY_WHEN_TOPOLOGY_INVALID")
            for mk in geom_metric_keys:
                if raw[mk] is not None:
                    raise FrenumPalatalExtensionQCError(f"{mk}: MUST_BE_NONE_WHEN_TOPOLOGY_INVALID")
            post_over = None
        else:
            if n_gv < 4 or n_gf < 4 or (n_gf % 2 != 0):
                raise FrenumPalatalExtensionQCError("mesh_counts: CLOSED_MESH_REQUIRES_AT_LEAST_4_VERTICES_AND_EVEN_FACES")
            area = _strict_float(raw["guide_surface_area_mm2"], "guide_surface_area_mm2", exact_float=True, allow_negative=False, allow_zero=False, max_abs=_MAX_SURFACE_AREA_MM2)
            vol = _strict_float(raw["guide_volume_mm3"], "guide_volume_mm3", exact_float=True, allow_negative=False, allow_zero=False, max_abs=_MAX_VOLUME_MM3)
            # Exact homogeneous scale-invariant 3D isoperimetric inequality: 36 * pi * V^2 <= A^3 * (1 + 1e-6).
            log_iso = _LOG(36.0 * _PI) + 2.0 * _LOG(vol) - 3.0 * _LOG(area)
            if not _ISFINITE(log_iso) or log_iso > _LOG1P(1e-6):
                raise FrenumPalatalExtensionQCError("guide_volume_mm3: VIOLATES_3D_ISOPERIMETRIC_BOUND")

            if len(per_raw) != n_rel:
                raise FrenumPalatalExtensionQCError("per_structure: LENGTH_MISMATCH")

            seen_canon_rids: set[str] = set()
            frenum_dists: List[float] = []
            frenum_margins: List[float] = []
            mental_dists: List[float] = []
            mental_margins: List[float] = []

            for idx, item in enumerate(per_raw):
                md = _validate_measurement_raw(item)
                rid = md["relief_id"]
                ckey = _canonical_id_key(rid)
                if ckey in seen_canon_rids:
                    raise FrenumPalatalExtensionQCError(f"per_structure[{idx}]: DUPLICATE_RELIEF_ID")
                seen_canon_rids.add(ckey)
                relief_ids_payload.append(rid)

                exp_imp = _structure_is_impinged(
                    anatomy_kind=md["anatomy_kind"],
                    required_clearance_mm=md["required_clearance_mm"],
                    measured_clearance_mm=md["measured_clearance_mm"],
                    clearance_margin_mm=md["clearance_margin_mm"],
                    min_frenum_clearance_margin_mm=thr_raw["min_frenum_clearance_margin_mm"],
                    min_mental_emergence_clearance_mm=thr_raw["min_mental_emergence_clearance_mm"],
                )
                if md["impinged"] is not exp_imp:
                    raise FrenumPalatalExtensionQCError(f"per_structure[{idx}].impinged: CONTRADICTS_THRESHOLDS")

                if md["anatomy_kind"] == _MENTAL_ANATOMY_KIND:
                    mental_dists.append(_clean_zero(md["measured_clearance_mm"]))
                    mental_margins.append(_clean_zero(md["clearance_margin_mm"]))
                    if exp_imp:
                        mental_impinged = True
                else:
                    frenum_dists.append(_clean_zero(md["measured_clearance_mm"]))
                    frenum_margins.append(_clean_zero(md["clearance_margin_mm"]))
                    if exp_imp:
                        frenum_impinged = True

            if len(frenum_dists) != n_frn or len(mental_dists) != n_mnt:
                raise FrenumPalatalExtensionQCError("relief_counts: MISMATCH_WITH_PER_STRUCTURE")

            if n_frn == 0:
                if raw["min_frenum_clearance_mm"] is not None or raw["min_frenum_margin_mm"] is not None:
                    raise FrenumPalatalExtensionQCError("min_frenum_metrics: MUST_BE_NONE_WHEN_NO_FRENUM")
            else:
                min_fc = _strict_float(raw["min_frenum_clearance_mm"], "min_frenum_clearance_mm", exact_float=True, allow_negative=False, allow_zero=True, max_abs=_MAX_ABS_DISTANCE_MM)
                min_frn_margin = _strict_float(raw["min_frenum_margin_mm"], "min_frenum_margin_mm", exact_float=True, allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_DISTANCE_MM)
                exp_fc = min(frenum_dists)
                exp_fm = min(frenum_margins)
                if min_fc != exp_fc:
                    raise FrenumPalatalExtensionQCError("min_frenum_clearance_mm: MISMATCH_PER_STRUCTURE")
                if min_frn_margin != exp_fm:
                    raise FrenumPalatalExtensionQCError("min_frenum_margin_mm: MISMATCH_PER_STRUCTURE")

            if n_mnt == 0:
                if raw["min_mental_emergence_clearance_mm"] is not None or raw["min_mental_emergence_margin_mm"] is not None:
                    raise FrenumPalatalExtensionQCError("min_mental_metrics: MUST_BE_NONE_WHEN_NO_MENTAL")
            else:
                min_mc = _strict_float(raw["min_mental_emergence_clearance_mm"], "min_mental_emergence_clearance_mm", exact_float=True, allow_negative=False, allow_zero=True, max_abs=_MAX_ABS_DISTANCE_MM)
                min_mm = _strict_float(raw["min_mental_emergence_margin_mm"], "min_mental_emergence_margin_mm", exact_float=True, allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_DISTANCE_MM)
                exp_mc = min(mental_dists)
                exp_mm = min(mental_margins)
                if min_mc != exp_mc:
                    raise FrenumPalatalExtensionQCError("min_mental_emergence_clearance_mm: MISMATCH_PER_STRUCTURE")
                if min_mm != exp_mm:
                    raise FrenumPalatalExtensionQCError("min_mental_emergence_margin_mm: MISMATCH_PER_STRUCTURE")

            if vib_norm_raw is None:
                if raw["posterior_palatal_overextension_mm"] is not None:
                    raise FrenumPalatalExtensionQCError("posterior_palatal_overextension_mm: MUST_BE_NONE_WITHOUT_PLANE")
                post_over = None
            else:
                post_over = _strict_float(
                    raw["posterior_palatal_overextension_mm"],
                    "posterior_palatal_overextension_mm",
                    exact_float=True,
                    allow_negative=False,
                    allow_zero=True,
                    max_abs=_MAX_ABS_DISTANCE_MM,
                )

        exp_reasons, exp_status, exp_passed = _expected_failure_reasons_and_status(
            mesh_topology_valid=topo_ok,
            frenum_impinged=frenum_impinged,
            mental_impinged=mental_impinged,
            vibrating_line_enforced=vib_enforced,
            posterior_palatal_overextension_mm=post_over,
            flange_edge_thickness_mm=flange_thick,
            flange_extension_depth_mm=flange_depth,
            thr_raw=thr_raw,
        )
        status_val = raw["status"]
        if type(status_val) is not str or status_val not in FRENUM_PALATAL_ALLOWED_STATUSES or status_val != exp_status:
            raise FrenumPalatalExtensionQCError("status: CONTRADICTS_METRICS_AND_THRESHOLDS")
        if passed_val is not exp_passed:
            raise FrenumPalatalExtensionQCError("passed: CONTRADICTS_METRICS_AND_THRESHOLDS")
        if reasons != exp_reasons:
            raise FrenumPalatalExtensionQCError("failure_reasons: CONTRADICTS_METRICS_AND_THRESHOLDS")

        try:
            _VALIDATE_CLEAN_PAYLOAD(
                {
                    "case_id": clean_case_id,
                    "status": status_val,
                    "failure_reasons": list(reasons),
                    "relief_ids": relief_ids_payload,
                },
                allow_dicom_geometry_keys=False,
                allow_iso_utc=False,
            )
        except PhiF06GuardError as exc:
            raise FrenumPalatalExtensionQCError(str(exc)) from None


_RELIEF_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(AnatomicalReliefPolylineSpec))
_VIBRATING_LINE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(VibratingLinePlaneSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FrenumPalatalThresholds))
_MEASUREMENT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ReliefClearanceMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FrenumPalatalExtensionQC))


# =============================================================================
# SE(3)-Invariant Closed Mesh Welding, Topology, & Self-Intersection Validation
# =============================================================================


def _two_pass_centroid(pts: np.ndarray) -> np.ndarray:
    n = float(len(pts))
    c0 = np.array([_safe_fsum(pts[:, k].tolist(), "centroid") / n for k in range(3)], dtype=np.float64)
    d0 = pts - c0
    c1 = np.array([_safe_fsum(d0[:, k].tolist(), "centroid_corr") / n for k in range(3)], dtype=np.float64)
    c = c0 + c1
    if not np.all(np.isfinite(c)):
        raise FrenumPalatalExtensionQCError("mesh_centroid: NON_FINITE")
    return c


def _validate_and_weld_closed_guide_mesh(
    v: np.ndarray,
    f: np.ndarray,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[float], Optional[float]]:
    """Validate a closed, manifold, positively oriented, self-intersection-free guide mesh.

    Uses ``SO(3)``-invariant Euclidean vertex welding (``<= 1e-9 * max(1, scale)``) via
    ``cKDTree`` + exact cluster mean, then checks:
    - no duplicate vertex indices per face, no degenerate triangles,
    - every edge shared by EXACTLY 2 faces (closed + manifold) with opposite half-edges,
    - no non-manifold pinch vertices,
    - every connected component has strictly positive signed volume,
    - zero self-intersections via ``ivn.mesh_selfint.self_intersections(..., check_patch=True)``.
    """
    if bool(np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))):
        return False, None, None, None, None, None

    ref_idx = np.unique(f)
    n_used = int(len(ref_idx))
    if n_used < 4 or len(f) < 4:
        return False, None, None, None, None, None

    remap = np.full(len(v), -1, dtype=np.int64)
    remap[ref_idx] = np.arange(n_used, dtype=np.int64)
    f_used = remap[f]
    v_used = v[ref_idx]
    centroid = _two_pass_centroid(v_used)
    v_rel = v_used - centroid
    if not np.all(np.isfinite(v_rel)):
        raise FrenumPalatalExtensionQCError("guide_vertices_lps: NON_FINITE_RECENTERED")

    # Early non-degeneracy check before welding.
    p0 = v_rel[f_used[:, 0]]
    p1 = v_rel[f_used[:, 1]]
    p2 = v_rel[f_used[:, 2]]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    max_edge_sq = np.maximum(
        np.maximum(np.einsum("ij,ij->i", e01, e01), np.einsum("ij,ij->i", e12, e12)),
        np.einsum("ij,ij->i", e20, e20),
    )
    if bool(np.any(max_edge_sq <= _DEGEN_EDGE_SQ_TOL)):
        return False, None, None, None, None, None
    cross = np.cross(e01, p2 - p0)
    cross_sq = np.einsum("ij,ij->i", cross, cross)
    if not np.all(np.isfinite(cross_sq)):
        raise FrenumPalatalExtensionQCError("guide_mesh: NORMAL_OVERFLOW")
    if bool(np.any(cross_sq <= (_DEGEN_SIN_TOL * max_edge_sq) ** 2)):
        return False, None, None, None, None, None

    # SO(3)-invariant Euclidean scale: bounding-sphere diameter around centroid.
    radii_sq = np.einsum("ij,ij->i", v_rel, v_rel)
    max_r = math.sqrt(max(0.0, float(np.max(radii_sq))))
    mesh_scale = max(1.0, 2.0 * max_r)
    weld_tol = _WELD_REL_TOL * mesh_scale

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

        roots = [_find(i) for i in range(n_used)]
        cluster_members: Dict[int, List[int]] = {}
        for idx_v, r_v in enumerate(roots):
            cluster_members.setdefault(r_v, []).append(idx_v)

        weld_map = np.empty(n_used, dtype=np.int64)
        welded_coords: List[Tuple[float, float, float]] = []
        for nid, (_root_id, members) in enumerate(cluster_members.items()):
            for m_idx in members:
                weld_map[m_idx] = nid
            if len(members) == 1:
                row = v_rel[members[0]]
                welded_coords.append((float(row[0]), float(row[1]), float(row[2])))
            else:
                m_pts = v_rel[np.asarray(members, dtype=np.int64)]
                inv_cnt = 1.0 / float(len(members))
                welded_coords.append(
                    (
                        _safe_fsum(m_pts[:, 0].tolist(), "weld_mean") * inv_cnt,
                        _safe_fsum(m_pts[:, 1].tolist(), "weld_mean") * inv_cnt,
                        _safe_fsum(m_pts[:, 2].tolist(), "weld_mean") * inv_cnt,
                    )
                )

        f_topo = weld_map[f_used]
        if bool(
            np.any(
                (f_topo[:, 0] == f_topo[:, 1])
                | (f_topo[:, 1] == f_topo[:, 2])
                | (f_topo[:, 0] == f_topo[:, 2])
            )
        ):
            return False, None, None, None, None, None
        v_topo = np.asarray(welded_coords, dtype=np.float64)
        n_topo = len(welded_coords)
        if n_topo < 4:
            return False, None, None, None, None, None

        # Re-verify face non-degeneracy on welded coordinates.
        wp0 = v_topo[f_topo[:, 0]]
        wp1 = v_topo[f_topo[:, 1]]
        wp2 = v_topo[f_topo[:, 2]]
        we01 = wp1 - wp0
        we12 = wp2 - wp1
        we20 = wp0 - wp2
        wmax_sq = np.maximum(
            np.maximum(np.einsum("ij,ij->i", we01, we01), np.einsum("ij,ij->i", we12, we12)),
            np.einsum("ij,ij->i", we20, we20),
        )
        if bool(np.any(wmax_sq <= _DEGEN_EDGE_SQ_TOL)):
            return False, None, None, None, None, None
        wcross = np.cross(we01, wp2 - wp0)
        wcross_sq = np.einsum("ij,ij->i", wcross, wcross)
        if not np.all(np.isfinite(wcross_sq)) or bool(np.any(wcross_sq <= (_DEGEN_SIN_TOL * wmax_sq) ** 2)):
            return False, None, None, None, None, None
    else:
        f_topo = f_used
        v_topo = v_rel
        n_topo = n_used
        wcross_sq = cross_sq

    # Closed + manifold edge check: EVERY undirected edge must have EXACTLY 2 incident faces.
    et = _build_edge_table(f_topo, n_topo)
    if bool(np.any(et.group_count != 2)):
        return False, None, None, None, None, None

    # Consistent outward orientation: the two half-edges along every edge must run in opposite directions.
    h0 = et.order[et.group_start]
    h1 = et.order[et.group_start + 1]
    if bool(np.any(et.a[h0] == et.a[h1])):
        return False, None, None, None, None, None

    # No non-manifold pinch vertices (single fan per vertex).
    if bool(_pinch_vertices(f_topo, et, n_topo).any()):
        return False, None, None, None, None, None

    # Every closed connected component must have strictly positive signed outward volume.
    n_comp, lab = _face_labels(et)
    comp_vols: List[float] = []
    comp_face_lists: List[np.ndarray] = []
    comp_vert_lists: List[np.ndarray] = []
    for cid in range(n_comp):
        fc = f_topo[lab == cid]
        used_c = np.unique(fc)
        cc = _two_pass_centroid(v_topo[used_c])
        cp0 = v_topo[fc[:, 0]] - cc
        cp1 = v_topo[fc[:, 1]] - cc
        cp2 = v_topo[fc[:, 2]] - cc
        det_terms = np.einsum("ij,ij->i", cp0, np.cross(cp1, cp2))
        vol_c = _safe_fsum(det_terms.tolist(), "component_volume") / 6.0
        if vol_c <= 0.0:
            return False, None, None, None, None, None
        comp_vols.append(vol_c)
        if n_comp > 1:
            comp_face_lists.append(fc)
            comp_vert_lists.append(used_c)

    total_vol = _safe_fsum(comp_vols, "guide_volume")
    if not _ISFINITE(total_vol) or total_vol <= 0.0:
        return False, None, None, None, None, None

    # Self-intersection check (exact rational Möller + coplanar positive-area overlap check).
    try:
        n_hits, _n_cops = _SELF_INTERSECTIONS(v_topo, f_topo, check_patch=True)
    except ValueError:
        return False, None, None, None, None, None
    if int(n_hits) > 0:
        return False, None, None, None, None, None

    # Reject nested concentric outward shells (volume double-counting) and inter-component
    # vertex-to-face/edge kissing (non-manifold contact without shared vertices).
    if n_comp > 1:
        comp_tris = [v_topo[fc] for fc in comp_face_lists]
        comp_tlo = [tr.min(axis=1) for tr in comp_tris]
        comp_thi = [tr.max(axis=1) for tr in comp_tris]
        comp_lo = [tlo.min(axis=0) for tlo in comp_tlo]
        comp_hi = [thi.max(axis=0) for thi in comp_thi]
        kiss_tol_sq = weld_tol * weld_tol

        for cid in range(n_comp):
            lo_c, hi_c = comp_lo[cid], comp_hi[cid]
            pts_c = v_topo[comp_vert_lists[cid]]
            for oid in range(n_comp):
                if oid == cid:
                    continue
                lo_o, hi_o = comp_lo[oid], comp_hi[oid]
                if bool(np.any(lo_c > hi_o + weld_tol) or np.any(lo_o > hi_c + weld_tol)):
                    continue

                # 1. Inter-component vertex-to-face/edge kissing check (distance <= weld_tol).
                in_o = np.all((pts_c >= lo_o - weld_tol) & (pts_c <= hi_o + weld_tol), axis=1)
                if bool(np.any(in_o)):
                    tlo_o = comp_tlo[oid]
                    thi_o = comp_thi[oid]
                    tri_o = comp_tris[oid]
                    for pt in pts_c[in_o]:
                        cand = np.flatnonzero(
                            np.all((pt[None, :] >= tlo_o - weld_tol) & (pt[None, :] <= thi_o + weld_tol), axis=1)
                        )
                        if cand.size > 0:
                            if float(np.min(_point_to_triangles_dist_sq(pt, tri_o[cand]))) <= kiss_tol_sq:
                                return False, None, None, None, None, None

                # 2. Nested concentric outward shell check (winding number > 0.5).
                p_rep = pts_c[0]
                if bool(np.all((p_rep >= lo_o - weld_tol) & (p_rep <= hi_o + weld_tol))):
                    if _generalized_winding_number(p_rep, comp_tris[oid]) > 0.5:
                        return False, None, None, None, None, None

    # Recenter welded mesh once more on unique welded vertices so centroid is independent of
    # duplicate vertex multiplicity (e.g. STL soup vs indexed mesh -> bit-identical centering!).
    c_weld_shift = _two_pass_centroid(v_topo)
    v_final = v_topo - c_weld_shift
    centroid_final = centroid + c_weld_shift

    face_areas = 0.5 * np.sqrt(np.maximum(0.0, wcross_sq))
    total_area = _safe_fsum(face_areas.tolist(), "guide_surface_area")
    if not _ISFINITE(total_area) or total_area <= 0.0:
        return False, None, None, None, None, None

    return True, v_final, f_topo, centroid_final, _clean_zero(total_area), _clean_zero(total_vol)


# =============================================================================
# Exact Continuous 3D Triangle-to-Polyline-Segment Distance Engine
# =============================================================================


def _point_to_triangles_dist_sq(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Exact vectorized squared Euclidean distance from point ``p`` to triangles ``tri``.

    Always computes exact clamped squared distances to all 3 edges (covering all 3 vertices)
    and combines via ``np.minimum`` with the feasible interior orthogonal projection (strict
    convex combination ``v_f >= 0, w_f >= 0, v_f + w_f <= 1``). This eliminates sliver-triangle
    catastrophic cancellation overestimates AND prevents infeasible underestimates.
    """
    a = tri[:, 0, :]
    b = tri[:, 1, :]
    c = tri[:, 2, :]
    ab = b - a
    bc = c - b
    ca = a - c
    ac = c - a

    # Exact squared distance to all 3 edges (and vertices via clamping to [0, 1]).
    ap = p[None, :] - a
    ab_sq = np.einsum("ij,ij->i", ab, ab)
    t_ab = np.where(
        ab_sq > 0.0,
        np.clip(np.einsum("ij,ij->i", ap, ab) / np.where(ab_sq > 0.0, ab_sq, 1.0), 0.0, 1.0),
        0.0,
    )
    d_ab = ap - ab * t_ab[:, None]
    edge_min_sq = np.maximum(0.0, np.einsum("ij,ij->i", d_ab, d_ab))

    bp = p[None, :] - b
    bc_sq = np.einsum("ij,ij->i", bc, bc)
    t_bc = np.where(
        bc_sq > 0.0,
        np.clip(np.einsum("ij,ij->i", bp, bc) / np.where(bc_sq > 0.0, bc_sq, 1.0), 0.0, 1.0),
        0.0,
    )
    d_bc = bp - bc * t_bc[:, None]
    edge_min_sq = np.minimum(edge_min_sq, np.maximum(0.0, np.einsum("ij,ij->i", d_bc, d_bc)))

    cp = p[None, :] - c
    ca_sq = np.einsum("ij,ij->i", ca, ca)
    t_ca = np.where(
        ca_sq > 0.0,
        np.clip(np.einsum("ij,ij->i", cp, ca) / np.where(ca_sq > 0.0, ca_sq, 1.0), 0.0, 1.0),
        0.0,
    )
    d_ca = cp - ca * t_ca[:, None]
    edge_min_sq = np.minimum(edge_min_sq, np.maximum(0.0, np.einsum("ij,ij->i", d_ca, d_ca)))

    # Interior orthogonal projection via plane-projected cross-product barycentric coords.
    # Evaluating ||ap - v_f*ab - w_f*ac||^2 on strictly feasible convex weights guarantees
    # a true in-triangle witness (no infeasible underestimates), while np.minimum with
    # edge_min_sq mathematically prevents sliver cancellation overestimates.
    n = np.cross(ab, ac)
    n_sq = np.einsum("ij,ij->i", n, n)
    n_norm = np.sqrt(np.maximum(0.0, n_sq))
    safe_n = np.isfinite(n_norm) & (n_norm > 0.0)
    safe_n_val = np.where(safe_n, n_norm, 1.0)
    n_unit = np.where(safe_n[:, None], n / safe_n_val[:, None], 0.0)

    h_plane = np.einsum("ij,ij->i", ap, n_unit)
    ap_plane = ap - h_plane[:, None] * n_unit
    v_f = np.where(safe_n, np.einsum("ij,ij->i", np.cross(ap_plane, ac), n_unit) / safe_n_val, -1.0)
    w_f = np.where(safe_n, np.einsum("ij,ij->i", np.cross(ab, ap_plane), n_unit) / safe_n_val, -1.0)

    valid_face = (
        safe_n
        & np.isfinite(v_f)
        & np.isfinite(w_f)
        & (v_f >= 0.0)
        & (w_f >= 0.0)
        & (v_f + w_f <= 1.0)
    )
    if np.any(valid_face):
        vf_s = np.where(valid_face, v_f, 0.0)
        wf_s = np.where(valid_face, w_f, 0.0)
        diff_face = ap - ab * vf_s[:, None] - ac * wf_s[:, None]
        face_dist_sq = np.maximum(0.0, np.einsum("ij,ij->i", diff_face, diff_face))
        edge_min_sq = np.where(valid_face, np.minimum(edge_min_sq, face_dist_sq), edge_min_sq)

    return edge_min_sq


def _segment_to_segments_dist_sq(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> np.ndarray:
    """Exact vectorized squared Euclidean distance from segment ``[p0, p1]`` to segments ``[q0, q1]``."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0[None, :] - q0

    a = float(np.dot(d1, d1))
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("j,ij->i", d1, r)
    b = np.einsum("j,ij->i", d1, d2)

    denom = a * e - b * b
    non_par = denom > 1e-18 * np.maximum(a * e, 1e-30)
    s = np.where(non_par, np.clip((b * f - c * e) / np.where(non_par, denom, 1.0), 0.0, 1.0), 0.0)
    t_nom = b * s + f
    e_pos = e > 0.0
    m_t_lo = t_nom < 0.0
    m_t_hi = t_nom > e
    m_t_mid = (~m_t_lo) & (~m_t_hi) & e_pos

    t = np.where(m_t_hi, 1.0, np.where(m_t_mid, t_nom / np.where(e_pos, e, 1.0), 0.0))
    if a > 0.0:
        s = np.where(m_t_lo, np.clip(-c / a, 0.0, 1.0), s)
        s = np.where(m_t_hi, np.clip((b - c) / a, 0.0, 1.0), s)
    else:
        s = np.zeros_like(e)

    diff = r + s[:, None] * d1[None, :] - t[:, None] * d2
    best_sq = np.maximum(0.0, np.einsum("ij,ij->i", diff, diff))

    # Endpoint-to-other-segment candidates eliminate catastrophic cancellation for nearly parallel segments.
    t0 = np.where(e_pos, np.clip(f / np.where(e_pos, e, 1.0), 0.0, 1.0), 0.0)
    diff_p0 = r - t0[:, None] * d2
    best_sq = np.minimum(best_sq, np.maximum(0.0, np.einsum("ij,ij->i", diff_p0, diff_p0)))

    t1 = np.where(e_pos, np.clip((f + b) / np.where(e_pos, e, 1.0), 0.0, 1.0), 0.0)
    diff_p1 = (r + d1[None, :]) - t1[:, None] * d2
    best_sq = np.minimum(best_sq, np.maximum(0.0, np.einsum("ij,ij->i", diff_p1, diff_p1)))

    if a > 0.0:
        s0 = np.clip(-c / a, 0.0, 1.0)
        diff_q0 = r + s0[:, None] * d1[None, :]
        best_sq = np.minimum(best_sq, np.maximum(0.0, np.einsum("ij,ij->i", diff_q0, diff_q0)))

        s1 = np.clip((b - c) / a, 0.0, 1.0)
        diff_q1 = (r - d2) + s1[:, None] * d1[None, :]
        best_sq = np.minimum(best_sq, np.maximum(0.0, np.einsum("ij,ij->i", diff_q1, diff_q1)))

    return best_sq


def _generalized_winding_number(p: np.ndarray, tri: np.ndarray) -> float:
    """Exact SE(3)-invariant Van Oosterom & Strackee (1983) solid-angle winding number."""
    ra = tri[:, 0, :] - p[None, :]
    rb = tri[:, 1, :] - p[None, :]
    rc = tri[:, 2, :] - p[None, :]
    la = np.linalg.norm(ra, axis=1)
    lb = np.linalg.norm(rb, axis=1)
    lc = np.linalg.norm(rc, axis=1)
    num = np.einsum("ij,ij->i", ra, np.cross(rb, rc))
    den = (
        la * lb * lc
        + np.einsum("ij,ij->i", ra, rb) * lc
        + np.einsum("ij,ij->i", rb, rc) * la
        + np.einsum("ij,ij->i", rc, ra) * lb
    )
    omega = 2.0 * np.arctan2(num, den)
    return _safe_fsum(omega.tolist(), "winding_number") / (4.0 * _PI)


def _polyline_to_closed_mesh_distance(
    pts_rel: np.ndarray,
    tri: np.ndarray,
    tlo: np.ndarray,
    thi: np.ndarray,
    r_max_sq: float,
    bvh: TriangleBVH,
    v_tree: cKDTree,
) -> float:
    """Exact continuous 3D distance from a polyline to a closed positively oriented mesh.

    Returns ``0.0`` whenever any segment intersects/touches the mesh surface OR lies inside
    the enclosed solid volume (generalized winding number > 0.5).
    """
    v_dists, _ = v_tree.query(pts_rel, k=1)
    best_dist = float(np.min(v_dists))
    if not _ISFINITE(best_dist):
        raise FrenumPalatalExtensionQCError("polyline_distance: NON_FINITE_UPPER_BOUND")
    if best_dist == 0.0:
        return 0.0

    n_pts = len(pts_rel)
    for idx in range(n_pts - 1):
        p0 = pts_rel[idx]
        p1 = pts_rel[idx + 1]
        seg_dir = p1 - p0
        seg_len_sq = float(np.dot(seg_dir, seg_dir))

        if seg_len_sq > 0.0:
            hit_ids, _ = bvh.intersections(p0, seg_dir, mode="segment")
            if len(hit_ids) > 0:
                return 0.0

        slo = np.minimum(p0, p1)
        shi = np.maximum(p0, p1)
        dx = np.maximum(0.0, np.maximum(slo[None, :] - thi, tlo - shi[None, :]))
        aabb_dist_sq = np.einsum("ij,ij->i", dx, dx)
        pad_ub = best_dist + 1e-9 * max(1.0, best_dist)
        cand = np.flatnonzero(aabb_dist_sq <= pad_ub * pad_ub)
        if cand.size == 0:
            continue

        ctri = tri[cand]
        seg_min_sq = float(np.min(_point_to_triangles_dist_sq(p0, ctri)))
        if seg_len_sq > 0.0:
            seg_min_sq = min(seg_min_sq, float(np.min(_point_to_triangles_dist_sq(p1, ctri))))
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            edge_sq = _segment_to_segments_dist_sq(p0, p1, ctri[:, e0, :], ctri[:, e1, :])
            seg_min_sq = min(seg_min_sq, float(np.min(edge_sq)))

        seg_min = math.sqrt(max(0.0, seg_min_sq))
        if seg_min < best_dist:
            best_dist = seg_min
        if best_dist == 0.0:
            return 0.0

    # Check if the polyline is buried strictly inside the closed guide volume.
    if best_dist > 0.0:
        probe_indices = range(n_pts) if n_pts <= 64 else (0, n_pts - 1)
        sphere_limit = r_max_sq * (1.0 + 1e-9)
        for p_idx in probe_indices:
            pt = pts_rel[p_idx]
            if float(np.dot(pt, pt)) <= sphere_limit:
                if _generalized_winding_number(pt, tri) > 0.5:
                    return 0.0

    return _clean_zero(best_dist)


# =============================================================================
# Public QC Evaluator
# =============================================================================


def evaluate_frenum_palatal_extension_qc(
    guide_vertices_lps: Any,
    guide_faces: Any,
    *,
    relief_structures: Sequence[AnatomicalReliefPolylineSpec],
    vibrating_line: Optional[VibratingLinePlaneSpec],
    flange_edge_thickness_mm: float,
    flange_extension_depth_mm: float,
    thresholds: FrenumPalatalThresholds,
    case_id: str = "FRN-MAX-1",
) -> FrenumPalatalExtensionQC:
    """Evaluate surgical guide soft-tissue frenum relief, mental-emergence clearance,
    posterior palatal vibrating-line extension, and flange edge/depth QC in ``CBCT_LPS`` (mm).

    Fail-closed on malformed inputs, PHI/DICOM/F06 leaks, NFC/NFD/NFKC duplicate relief IDs,
    and open/inverted/non-manifold/self-intersecting guide meshes.
    """
    clean_case_id = _guard_identifier(case_id, "case_id")
    thr_raw = _validate_thresholds_raw(thresholds)
    flange_thick = _strict_float(flange_edge_thickness_mm, "flange_edge_thickness_mm", allow_negative=False, allow_zero=True)
    flange_depth = _strict_float(flange_extension_depth_mm, "flange_extension_depth_mm", allow_negative=False, allow_zero=True)

    if type(relief_structures) not in (list, tuple):
        raise FrenumPalatalExtensionQCError("relief_structures: MUST_BE_LIST_OR_TUPLE")
    if len(relief_structures) > _MAX_RELIEF_STRUCTURES:
        raise FrenumPalatalExtensionQCError("relief_structures: MAX_COUNT_EXCEEDED")

    validated_specs: List[Dict[str, Any]] = []
    seen_canon_rids: set[str] = set()
    n_frenum = 0
    n_mental = 0
    for idx, spec in enumerate(relief_structures):
        s_raw = _validate_relief_spec_raw(spec)
        ckey = _canonical_id_key(s_raw["relief_id"])
        if ckey in seen_canon_rids:
            raise FrenumPalatalExtensionQCError(f"relief_structures[{idx}]: DUPLICATE_RELIEF_ID")
        seen_canon_rids.add(ckey)
        if s_raw["anatomy_kind"] == _MENTAL_ANATOMY_KIND:
            n_mental += 1
        else:
            n_frenum += 1
        validated_specs.append(s_raw)

    vib_enforced = False
    vib_unit_normal: Optional[Tuple[float, float, float]] = None
    vib_point: Optional[Tuple[float, float, float]] = None
    if vibrating_line is not None:
        vib_raw = _validate_vibrating_line_raw(vibrating_line)
        vib_unit_normal = _safe_unit_vec3(vib_raw["anterior_normal_lps"], "vibrating_line.anterior_normal_lps")
        vib_point = vib_raw["plane_point_lps"]
        vib_enforced = bool(vib_raw["enforce_posterior_limit"])

    v_arr = _coerce_vertices(guide_vertices_lps, "guide_vertices_lps")
    f_arr = _coerce_faces(guide_faces, len(v_arr), "guide_faces")

    topo_ok, v_rel, f_topo, centroid, area_mm2, vol_mm3 = _validate_and_weld_closed_guide_mesh(v_arr, f_arr)
    if not topo_ok or v_rel is None or f_topo is None or centroid is None:
        return FrenumPalatalExtensionQC(
            case_id=clean_case_id,
            thresholds=thresholds,
            mesh_topology_valid=False,
            n_guide_vertices=int(len(v_arr)),
            n_guide_faces=int(len(f_arr)),
            n_relief_structures=len(validated_specs),
            n_frenum_structures=n_frenum,
            n_mental_emergence_structures=n_mental,
            vibrating_line_enforced=vib_enforced,
            vibrating_line_normal_unit_lps=vib_unit_normal,
            guide_surface_area_mm2=None,
            guide_volume_mm3=None,
            min_frenum_clearance_mm=None,
            min_frenum_margin_mm=None,
            min_mental_emergence_clearance_mm=None,
            min_mental_emergence_margin_mm=None,
            posterior_palatal_overextension_mm=None,
            flange_edge_thickness_mm=flange_thick,
            flange_extension_depth_mm=flange_depth,
            per_structure=(),
            status="FAIL",
            passed=False,
            failure_reasons=("MESH_TOPOLOGY_INVALID",),
        )

    # Exact continuous 3D triangle-to-polyline-segment clearances.
    tri = v_rel[f_topo]
    tlo = tri.min(axis=1)
    thi = tri.max(axis=1)
    r_max_sq = float(np.max(np.einsum("ij,ij->i", v_rel, v_rel)))
    bvh = _TRIANGLE_BVH_CLS(v_rel, f_topo)
    v_tree = cKDTree(v_rel)

    measurements: List[ReliefClearanceMeasurement] = []
    frenum_dists: List[float] = []
    frenum_margins: List[float] = []
    mental_dists: List[float] = []
    mental_margins: List[float] = []
    frenum_impinged = False
    mental_impinged = False

    # Evaluate in deterministic canonical ID order for bit-identical permutation invariance.
    validated_specs.sort(key=lambda s: (_canonical_id_key(s["relief_id"]), s["relief_id"]))

    for s_raw in validated_specs:
        pts_arr = np.asarray(s_raw["points_lps"], dtype=np.float64)
        pts_rel = pts_arr - centroid[None, :]
        if not np.all(np.isfinite(pts_rel)):
            raise FrenumPalatalExtensionQCError("points_lps: NON_FINITE_RECENTERED")
        dist_mm = _polyline_to_closed_mesh_distance(pts_rel, tri, tlo, thi, r_max_sq, bvh, v_tree)
        req_mm = s_raw["required_clearance_mm"]
        margin_mm = _clean_zero(dist_mm - req_mm)
        kind = s_raw["anatomy_kind"]
        impinged = _structure_is_impinged(
            anatomy_kind=kind,
            required_clearance_mm=req_mm,
            measured_clearance_mm=dist_mm,
            clearance_margin_mm=margin_mm,
            min_frenum_clearance_margin_mm=thr_raw["min_frenum_clearance_margin_mm"],
            min_mental_emergence_clearance_mm=thr_raw["min_mental_emergence_clearance_mm"],
        )
        measurements.append(
            ReliefClearanceMeasurement(
                relief_id=s_raw["relief_id"],
                anatomy_kind=kind,
                required_clearance_mm=req_mm,
                measured_clearance_mm=dist_mm,
                clearance_margin_mm=margin_mm,
                impinged=impinged,
            )
        )
        if kind == _MENTAL_ANATOMY_KIND:
            mental_dists.append(dist_mm)
            mental_margins.append(margin_mm)
            if impinged:
                mental_impinged = True
        else:
            frenum_dists.append(dist_mm)
            frenum_margins.append(margin_mm)
            if impinged:
                frenum_impinged = True

    min_frenum_clearance = _clean_zero(min(frenum_dists)) if frenum_dists else None
    min_frenum_margin = _clean_zero(min(frenum_margins)) if frenum_margins else None
    min_mental_clearance = _clean_zero(min(mental_dists)) if mental_dists else None
    min_mental_margin = _clean_zero(min(mental_margins)) if mental_margins else None

    # Exact posterior palatal vibrating-line over-extension over all welded mesh vertices.
    posterior_over: Optional[float] = None
    if vib_unit_normal is not None and vib_point is not None:
        p_plane_rel = np.asarray(vib_point, dtype=np.float64) - centroid
        n_arr = np.asarray(vib_unit_normal, dtype=np.float64)
        signed_post = np.einsum("ij,j->i", p_plane_rel[None, :] - v_rel, n_arr)
        if not np.all(np.isfinite(signed_post)):
            raise FrenumPalatalExtensionQCError("posterior_palatal_overextension_mm: NON_FINITE")
        posterior_over = _clean_zero(max(0.0, float(np.max(signed_post))))

    reasons, status, passed = _expected_failure_reasons_and_status(
        mesh_topology_valid=True,
        frenum_impinged=frenum_impinged,
        mental_impinged=mental_impinged,
        vibrating_line_enforced=vib_enforced,
        posterior_palatal_overextension_mm=posterior_over,
        flange_edge_thickness_mm=flange_thick,
        flange_extension_depth_mm=flange_depth,
        thr_raw=thr_raw,
    )

    return FrenumPalatalExtensionQC(
        case_id=clean_case_id,
        thresholds=thresholds,
        mesh_topology_valid=True,
        n_guide_vertices=int(len(v_rel)),
        n_guide_faces=int(len(f_topo)),
        n_relief_structures=len(validated_specs),
        n_frenum_structures=n_frenum,
        n_mental_emergence_structures=n_mental,
        vibrating_line_enforced=vib_enforced,
        vibrating_line_normal_unit_lps=vib_unit_normal,
        guide_surface_area_mm2=area_mm2,
        guide_volume_mm3=vol_mm3,
        min_frenum_clearance_mm=min_frenum_clearance,
        min_frenum_margin_mm=min_frenum_margin,
        min_mental_emergence_clearance_mm=min_mental_clearance,
        min_mental_emergence_margin_mm=min_mental_margin,
        posterior_palatal_overextension_mm=posterior_over,
        flange_edge_thickness_mm=flange_thick,
        flange_extension_depth_mm=flange_depth,
        per_structure=tuple(measurements),
        status=status,
        passed=passed,
        failure_reasons=reasons,
    )
