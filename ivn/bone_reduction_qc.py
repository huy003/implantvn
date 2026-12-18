"""V2-143: Surgical Bone-Reduction & Alveoloplasty Plateau Width, Residual Height
to Vital Structures & Occlusal Leveling QC (BSP-M4-07 / BSP-M6-07).

RESEARCH ONLY — NOT FOR CLINICAL USE.

Design & governance invariants:
- Pure geometry on closed 3-D alveolar bone meshes and vital-structure polylines in LPS (mm).
- ZERO hardcoded clinical or vendor thresholds: all acceptance limits are required explicit
  caller parameters via :class:`BoneReductionThresholds`.
- Exact SE(3) 1000 mm rigid-transform invariance (< 1e-11), site-permutation invariance, and
  scale-aware ULP boundary classification tolerance ``1e-9 * max(1.0, abs(threshold))``.
- Reuses canonical ``ivn.phi_f06_guard`` directly (zero duplicated PHI / DICOM / F06 regexes).
- Scaled-norm safe against ``1e200`` normals; recursively rejects ``bool`` / ``np.bool_`` /
  ``10**400`` / ``NaN`` / ``Inf`` / subclassed numeric & string types before ``np.asarray``.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields as _dc_fields
from decimal import Decimal, localcontext
import math
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from ivn.mesh_ops import _build_edge_table, _face_labels, _pinch_vertices
from ivn.mesh_selfint import self_intersections
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "BoneReductionQCError",
    "BONE_REDUCTION_ALLOWED_STATUSES",
    "BONE_REDUCTION_ALLOWED_VITAL_KINDS",
    "BONE_REDUCTION_ALLOWED_FAILURE_REASONS",
    "BONE_REDUCTION_FAILURE_REASON_ORDER",
    "AlveoloplastyPlaneSpec",
    "ReductionSiteSpec",
    "VitalStructurePolylineSpec",
    "BoneReductionThresholds",
    "SiteReductionMetrics",
    "BoneReductionQC",
    "evaluate_bone_reduction_qc",
]


class BoneReductionQCError(ValueError):
    """Fail-closed domain or validation error for bone-reduction alveoloplasty QC."""


class _MeshTopologyInvalidSignal(BoneReductionQCError):
    """Internal fail-closed signal when planar cross-section winding violates valid solid topology."""


BONE_REDUCTION_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

BONE_REDUCTION_ALLOWED_VITAL_KINDS: FrozenSet[str] = frozenset(
    {
        "ian_canal",
        "mental_foramen",
        "sinus_floor",
        "nasal_floor",
        "incisive_canal",
    }
)

BONE_REDUCTION_FAILURE_REASON_ORDER: Tuple[str, ...] = (
    "MESH_TOPOLOGY_INVALID",
    "NO_REDUCTION_PLANE_INTERSECTION",
    "PLATEAU_WIDTH_INSUFFICIENT",
    "BUCCOLINGUAL_WALL_MARGIN_INSUFFICIENT",
    "PLATEAU_AREA_INSUFFICIENT",
    "RESIDUAL_BONE_HEIGHT_INSUFFICIENT",
    "VITAL_STRUCTURE_CLEARANCE_VIOLATION",
    "PLANE_OCCLUSAL_TILT_EXCEEDED",
    "REDUCTION_DEPTH_EXCEEDED",
)

BONE_REDUCTION_ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(BONE_REDUCTION_FAILURE_REASON_ORDER)

_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_SITES: int = 256
_MAX_VITAL_STRUCTURES: int = 128
_MAX_POLYLINE_POINTS: int = 4096
_MAX_CONTAINER_NODES: int = 500_000
_MAX_COORD_MM: float = 1e9
_MAX_NORMAL_MAG: float = 1e305
_MAX_METRIC_MAG: float = 1e9
_UNIT_NORM_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9
_DEGEN_EDGE_SQ_TOL: float = 1e-24
_DEGEN_SIN_TOL: float = 1e-10

_EXACT_REAL_SCALAR_TYPES = (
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
_EXACT_INT_SCALAR_TYPES = (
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


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _safe_fsum(values: Sequence[float], label: str) -> float:
    try:
        out = math.fsum(values)
    except (ValueError, OverflowError, TypeError):
        raise BoneReductionQCError(f"{label}: non-finite summation overflow") from None
    if not math.isfinite(out):
        raise BoneReductionQCError(f"{label}: non-finite summation result")
    return out


def _coerce_strict_float(
    value: Any,
    label: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_METRIC_MAG,
    exact_plain_float: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise BoneReductionQCError(f"{label}: boolean or None is not allowed")
    if exact_plain_float:
        if type(value) is not float:
            raise BoneReductionQCError(f"{label}: expected exact plain float")
        out = value
    else:
        if type(value) is np.ndarray:
            if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
                raise BoneReductionQCError(f"{label}: expected scalar finite real number")
            value = value.item()
            if isinstance(value, (bool, np.bool_)):
                raise BoneReductionQCError(f"{label}: boolean scalar is not allowed")
        if type(value) not in _EXACT_REAL_SCALAR_TYPES:
            raise BoneReductionQCError(f"{label}: expected standard finite real scalar")
        try:
            out = float(value)
        except (OverflowError, ValueError, TypeError):
            raise BoneReductionQCError(f"{label}: numeric value out of float64 range") from None
    if not math.isfinite(out) or abs(out) > max_abs:
        raise BoneReductionQCError(f"{label}: non-finite or out-of-range float")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise BoneReductionQCError(f"{label}: value outside valid domain")
    return 0.0 if out == 0.0 else out


def _coerce_strict_int(
    value: Any,
    label: str,
    *,
    min_value: int = 0,
    max_value: int = _MAX_FACES,
    exact_plain_int: bool = False,
) -> int:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise BoneReductionQCError(f"{label}: boolean or None is not allowed")
    if exact_plain_int:
        if type(value) is not int:
            raise BoneReductionQCError(f"{label}: expected exact plain int")
        out = value
    else:
        if type(value) is np.ndarray:
            if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
                raise BoneReductionQCError(f"{label}: expected scalar integer")
            value = value.item()
            if isinstance(value, (bool, np.bool_)):
                raise BoneReductionQCError(f"{label}: boolean scalar is not allowed")
        if type(value) not in _EXACT_INT_SCALAR_TYPES:
            raise BoneReductionQCError(f"{label}: expected standard integer scalar")
        try:
            out = int(value)
        except (OverflowError, ValueError, TypeError):
            raise BoneReductionQCError(f"{label}: integer conversion failed") from None
    if out < min_value or out > max_value:
        raise BoneReductionQCError(f"{label}: integer out of valid range")
    return out


def _iter_bounded_items(seq: Any, label: str, max_items: int, counter: List[int]) -> List[Any]:
    counter[0] += 1
    if counter[0] > _MAX_CONTAINER_NODES:
        raise BoneReductionQCError(f"{label}: container traversal node limit exceeded")
    if seq is None or isinstance(seq, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset, np.ma.MaskedArray)):
        raise BoneReductionQCError(f"{label}: expected ordered numeric sequence")
    if type(seq) is np.ndarray:
        if seq.ndim == 0 or seq.dtype == bool or seq.dtype.kind == "b":
            raise BoneReductionQCError(f"{label}: boolean or 0-D array is not allowed")
        if len(seq) > max_items:
            raise BoneReductionQCError(f"{label}: sequence length exceeds bound")
        return list(seq)
    if not isinstance(seq, Iterable):
        raise BoneReductionQCError(f"{label}: expected iterable sequence")
    out: List[Any] = []
    for item in seq:
        counter[0] += 1
        if counter[0] > _MAX_CONTAINER_NODES or len(out) >= max_items:
            raise BoneReductionQCError(f"{label}: sequence exceeds maximum bound")
        out.append(item)
    return out


def _coerce_vec3(
    value: Any,
    label: str,
    *,
    max_abs: float = _MAX_COORD_MM,
    exact_plain_tuple: bool = False,
) -> Tuple[float, float, float]:
    if exact_plain_tuple:
        if type(value) is not tuple or len(value) != 3:
            raise BoneReductionQCError(f"{label}: expected 3-tuple of exact floats")
        return (
            _coerce_strict_float(value[0], f"{label}[0]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
            _coerce_strict_float(value[1], f"{label}[1]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
            _coerce_strict_float(value[2], f"{label}[2]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
        )
    counter = [0]
    items = _iter_bounded_items(value, label, 3, counter)
    if len(items) != 3:
        raise BoneReductionQCError(f"{label}: expected 3-element vector")
    return (
        _coerce_strict_float(items[0], f"{label}[0]", allow_negative=True, max_abs=max_abs),
        _coerce_strict_float(items[1], f"{label}[1]", allow_negative=True, max_abs=max_abs),
        _coerce_strict_float(items[2], f"{label}[2]", allow_negative=True, max_abs=max_abs),
    )


def _scaled_norm3(vec: Tuple[float, float, float]) -> float:
    x, y, z = vec
    m = max(abs(x), abs(y), abs(z))
    if not math.isfinite(m) or m == 0.0:
        return 0.0
    sx, sy, sz = x / m, y / m, z / m
    sn = math.hypot(sx, sy, sz)
    prod = m * sn
    return prod if math.isfinite(prod) else math.inf


def _normalize_vec3_scaled(value: Any, label: str) -> Tuple[float, float, float]:
    x, y, z = _coerce_vec3(value, label, max_abs=_MAX_NORMAL_MAG)
    m = max(abs(x), abs(y), abs(z))
    if not math.isfinite(m) or m == 0.0:
        raise BoneReductionQCError(f"{label}: zero-length direction vector")
    sx, sy, sz = x / m, y / m, z / m
    sn = math.hypot(sx, sy, sz)
    if not math.isfinite(sn) or sn <= 0.0:
        raise BoneReductionQCError(f"{label}: non-finite direction norm")
    ux, uy, uz = sx / sn, sy / sn, sz / sn
    return (
        0.0 if ux == 0.0 else ux,
        0.0 if uy == 0.0 else uy,
        0.0 if uz == 0.0 else uz,
    )


def _check_unit_vec3(value: Any, label: str) -> Tuple[float, float, float]:
    vec = _coerce_vec3(value, label, max_abs=2.0, exact_plain_tuple=True)
    nrm = _scaled_norm3(vec)
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_NORM_TOL:
        raise BoneReductionQCError(f"{label}: expected unit-length 3-D vector")
    return vec


def _angle_deg_between_unit_vectors(u: Tuple[float, float, float], v: Tuple[float, float, float]) -> float:
    cx = u[1] * v[2] - u[2] * v[1]
    cy = u[2] * v[0] - u[0] * v[2]
    cz = u[0] * v[1] - u[1] * v[0]
    cross_n = math.hypot(cx, cy, cz)
    dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
    ang = math.degrees(math.atan2(cross_n, dot))
    if not math.isfinite(ang):
        raise BoneReductionQCError("non-finite angle between plane normals")
    return 0.0 if ang == 0.0 else ang


def _validate_clean_id_domain(value: Any, field_name: str) -> str:
    try:
        return validate_clean_identifier(value, field_name=field_name)
    except PhiF06GuardError as exc:
        raise BoneReductionQCError(str(exc)) from None


def _nfc_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _extract_mesh_arrays(vertices_lps: Any, faces: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Recursively validate vertices (N, 3) float64 and faces (F, 3) int64 before NumPy coercion."""
    v_arr = _extract_2d_table(vertices_lps, "bone_vertices_lps", indices=False, min_rows=4, max_rows=_MAX_VERTICES)
    f_arr = _extract_2d_table(faces, "bone_faces", indices=True, min_rows=4, max_rows=_MAX_FACES)
    n_v = int(v_arr.shape[0])
    if int(f_arr.min()) < 0 or int(f_arr.max()) >= n_v:
        raise BoneReductionQCError("bone_faces: face vertex index out of bounds")
    return v_arr, f_arr


def _extract_2d_table(
    values: Any,
    label: str,
    *,
    indices: bool,
    min_rows: int,
    max_rows: int,
) -> np.ndarray:
    if values is None or isinstance(
        values, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset, np.ma.MaskedArray)
    ):
        raise BoneReductionQCError(f"{label}: expected 2-D numeric container")

    if type(values) is np.ndarray:
        raw = values
        if raw.ndim != 2 or int(raw.shape[1]) != 3:
            raise BoneReductionQCError(f"{label}: expected shape (N, 3)")
        n_rows = int(raw.shape[0])
        if n_rows < min_rows or n_rows > max_rows:
            raise BoneReductionQCError(f"{label}: row count out of bounds")
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise BoneReductionQCError(f"{label}: boolean arrays are not allowed")
        if raw.dtype == object:
            rows_obj: List[List[Any]] = []
            for r_idx in range(n_rows):
                row_vals = raw[r_idx]
                if indices:
                    rows_obj.append(
                        [
                            _coerce_strict_int(row_vals[c], f"{label}[{r_idx},{c}]", min_value=0, max_value=_MAX_VERTICES)
                            for c in range(3)
                        ]
                    )
                else:
                    rows_obj.append(
                        [
                            _coerce_strict_float(
                                row_vals[c], f"{label}[{r_idx},{c}]", allow_negative=True, max_abs=_MAX_COORD_MM
                            )
                            for c in range(3)
                        ]
                    )
            return np.asarray(rows_obj, dtype=np.int64 if indices else np.float64)
        if indices:
            if raw.dtype.kind not in ("i", "u"):
                raise BoneReductionQCError(f"{label}: expected integer face array")
            if raw.dtype == np.uint64 and bool(np.any(raw > np.uint64(_MAX_VERTICES))):
                raise BoneReductionQCError(f"{label}: face index exceeds maximum bound")
            arr_i = np.asarray(raw, dtype=np.int64)
            return arr_i.copy()
        if raw.dtype.kind not in ("i", "u", "f"):
            raise BoneReductionQCError(f"{label}: expected numeric vertex array")
        if raw.dtype == np.uint64 and bool(np.any(raw > np.uint64(1_000_000_000))):
            raise BoneReductionQCError(f"{label}: vertex coordinate exceeds maximum magnitude")
        arr_f = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr_f)) or float(np.max(np.abs(arr_f))) > _MAX_COORD_MM:
            raise BoneReductionQCError(f"{label}: non-finite or out-of-range vertex coordinates")
        return arr_f.copy()

    counter = [0]
    outer = _iter_bounded_items(values, label, max_rows, counter)
    if len(outer) < min_rows:
        raise BoneReductionQCError(f"{label}: insufficient rows")
    rows_out: List[List[Any]] = []
    for r_idx, row_item in enumerate(outer):
        row_elems = _iter_bounded_items(row_item, f"{label}[{r_idx}]", 3, counter)
        if len(row_elems) != 3:
            raise BoneReductionQCError(f"{label}[{r_idx}]: expected 3 elements")
        if indices:
            rows_out.append(
                [
                    _coerce_strict_int(row_elems[c], f"{label}[{r_idx},{c}]", min_value=0, max_value=_MAX_VERTICES)
                    for c in range(3)
                ]
            )
        else:
            rows_out.append(
                [
                    _coerce_strict_float(
                        row_elems[c], f"{label}[{r_idx},{c}]", allow_negative=True, max_abs=_MAX_COORD_MM
                    )
                    for c in range(3)
                ]
            )
    return np.asarray(rows_out, dtype=np.int64 if indices else np.float64)


# =============================================================================
# Public frozen dataclasses
# =============================================================================


@dataclass(frozen=True)
class AlveoloplastyPlaneSpec:
    """Surgical osteotomy bone-reduction plane specification in LPS (mm)."""

    plane_id: str
    origin_lps: Tuple[float, float, float]
    coronal_normal_lps: Tuple[float, float, float]
    occlusal_normal_lps: Tuple[float, float, float]

    def __post_init__(self) -> None:
        clean_id = _validate_clean_id_domain(self.plane_id, "plane_id")
        origin = _coerce_vec3(self.origin_lps, "origin_lps", max_abs=_MAX_COORD_MM)
        coronal = _normalize_vec3_scaled(self.coronal_normal_lps, "coronal_normal_lps")
        occlusal = _normalize_vec3_scaled(self.occlusal_normal_lps, "occlusal_normal_lps")
        object.__setattr__(self, "plane_id", clean_id)
        object.__setattr__(self, "origin_lps", origin)
        object.__setattr__(self, "coronal_normal_lps", coronal)
        object.__setattr__(self, "occlusal_normal_lps", occlusal)
        self.validate()

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self, _PLANE_SPEC_FIELDS, label="plane_spec", expected_type=AlveoloplastyPlaneSpec
            )
        except PhiF06GuardError as exc:
            raise BoneReductionQCError(str(exc)) from None
        _validate_clean_id_domain(raw["plane_id"], "plane_id")
        _coerce_vec3(raw["origin_lps"], "origin_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        _check_unit_vec3(raw["coronal_normal_lps"], "coronal_normal_lps")
        _check_unit_vec3(raw["occlusal_normal_lps"], "occlusal_normal_lps")


@dataclass(frozen=True)
class ReductionSiteSpec:
    """Planned implant site specification evaluated on the alveoloplasty reduction plateau."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    buccolingual_dir_lps: Tuple[float, float, float]
    planned_implant_diameter_mm: float
    planned_implant_length_mm: float

    def __post_init__(self) -> None:
        clean_id = _validate_clean_id_domain(self.site_id, "site_id")
        plat = _coerce_vec3(self.platform_lps, "platform_lps", max_abs=_MAX_COORD_MM)
        bl_dir = _normalize_vec3_scaled(self.buccolingual_dir_lps, "buccolingual_dir_lps")
        diam = _coerce_strict_float(
            self.planned_implant_diameter_mm, "planned_implant_diameter_mm", allow_negative=False, allow_zero=False, max_abs=50.0
        )
        length = _coerce_strict_float(
            self.planned_implant_length_mm, "planned_implant_length_mm", allow_negative=False, allow_zero=False, max_abs=100.0
        )
        object.__setattr__(self, "site_id", clean_id)
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "buccolingual_dir_lps", bl_dir)
        object.__setattr__(self, "planned_implant_diameter_mm", diam)
        object.__setattr__(self, "planned_implant_length_mm", length)
        self.validate()

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self, _SITE_SPEC_FIELDS, label="site_spec", expected_type=ReductionSiteSpec
            )
        except PhiF06GuardError as exc:
            raise BoneReductionQCError(str(exc)) from None
        _validate_clean_id_domain(raw["site_id"], "site_id")
        _coerce_vec3(raw["platform_lps"], "platform_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        _check_unit_vec3(raw["buccolingual_dir_lps"], "buccolingual_dir_lps")
        _coerce_strict_float(
            raw["planned_implant_diameter_mm"],
            "planned_implant_diameter_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=50.0,
            exact_plain_float=True,
        )
        _coerce_strict_float(
            raw["planned_implant_length_mm"],
            "planned_implant_length_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=100.0,
            exact_plain_float=True,
        )


@dataclass(frozen=True)
class VitalStructurePolylineSpec:
    """Vital neurovascular / sinus anatomical polyline with explicit safety radius in LPS (mm)."""

    structure_id: str
    structure_kind: str
    points_lps: Tuple[Tuple[float, float, float], ...]
    safety_radius_mm: float

    def __post_init__(self) -> None:
        clean_id = _validate_clean_id_domain(self.structure_id, "structure_id")
        if type(self.structure_kind) is not str or self.structure_kind not in BONE_REDUCTION_ALLOWED_VITAL_KINDS:
            raise BoneReductionQCError("structure_kind: invalid vital structure kind")
        counter = [0]
        raw_pts = _iter_bounded_items(self.points_lps, "points_lps", _MAX_POLYLINE_POINTS, counter)
        if len(raw_pts) < 2:
            raise BoneReductionQCError("points_lps: polyline must contain at least 2 points")
        pts = tuple(_coerce_vec3(pt, f"points_lps[{i}]", max_abs=_MAX_COORD_MM) for i, pt in enumerate(raw_pts))
        rad = _coerce_strict_float(
            self.safety_radius_mm, "safety_radius_mm", allow_negative=False, allow_zero=True, max_abs=50.0
        )
        object.__setattr__(self, "structure_id", clean_id)
        object.__setattr__(self, "points_lps", pts)
        object.__setattr__(self, "safety_radius_mm", rad)
        self.validate()

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self, _VITAL_SPEC_FIELDS, label="vital_structure", expected_type=VitalStructurePolylineSpec
            )
        except PhiF06GuardError as exc:
            raise BoneReductionQCError(str(exc)) from None
        _validate_clean_id_domain(raw["structure_id"], "structure_id")
        kind = raw["structure_kind"]
        if type(kind) is not str or kind not in BONE_REDUCTION_ALLOWED_VITAL_KINDS:
            raise BoneReductionQCError("structure_kind: invalid vital structure kind")
        pts = raw["points_lps"]
        if type(pts) is not tuple or len(pts) < 2 or len(pts) > _MAX_POLYLINE_POINTS:
            raise BoneReductionQCError("points_lps: expected tuple of >= 2 3-D points")
        for i, pt in enumerate(pts):
            _coerce_vec3(pt, f"points_lps[{i}]", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        _coerce_strict_float(
            raw["safety_radius_mm"],
            "safety_radius_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=50.0,
            exact_plain_float=True,
        )


@dataclass(frozen=True)
class BoneReductionThresholds:
    """Explicit caller-supplied clinical acceptance thresholds (zero hardcoded defaults)."""

    min_plateau_width_mm: float
    min_buccolingual_wall_margin_mm: float
    min_plateau_area_mm2: float
    min_residual_bone_height_mm: float
    min_vital_structure_clearance_mm: float
    max_plane_occlusal_tilt_deg: float
    max_bone_reduction_depth_mm: float

    def __post_init__(self) -> None:
        w = _coerce_strict_float(self.min_plateau_width_mm, "min_plateau_width_mm", allow_zero=False)
        m = _coerce_strict_float(self.min_buccolingual_wall_margin_mm, "min_buccolingual_wall_margin_mm", allow_zero=True)
        a = _coerce_strict_float(self.min_plateau_area_mm2, "min_plateau_area_mm2", allow_zero=False)
        h = _coerce_strict_float(self.min_residual_bone_height_mm, "min_residual_bone_height_mm", allow_zero=False)
        v = _coerce_strict_float(self.min_vital_structure_clearance_mm, "min_vital_structure_clearance_mm", allow_zero=True)
        t = _coerce_strict_float(
            self.max_plane_occlusal_tilt_deg, "max_plane_occlusal_tilt_deg", allow_zero=True, max_abs=90.0
        )
        d = _coerce_strict_float(self.max_bone_reduction_depth_mm, "max_bone_reduction_depth_mm", allow_zero=True)
        object.__setattr__(self, "min_plateau_width_mm", w)
        object.__setattr__(self, "min_buccolingual_wall_margin_mm", m)
        object.__setattr__(self, "min_plateau_area_mm2", a)
        object.__setattr__(self, "min_residual_bone_height_mm", h)
        object.__setattr__(self, "min_vital_structure_clearance_mm", v)
        object.__setattr__(self, "max_plane_occlusal_tilt_deg", t)
        object.__setattr__(self, "max_bone_reduction_depth_mm", d)
        self.validate()

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self, _THRESHOLDS_FIELDS, label="thresholds", expected_type=BoneReductionThresholds
            )
        except PhiF06GuardError as exc:
            raise BoneReductionQCError(str(exc)) from None
        _coerce_strict_float(raw["min_plateau_width_mm"], "min_plateau_width_mm", allow_zero=False, exact_plain_float=True)
        _coerce_strict_float(
            raw["min_buccolingual_wall_margin_mm"], "min_buccolingual_wall_margin_mm", allow_zero=True, exact_plain_float=True
        )
        _coerce_strict_float(raw["min_plateau_area_mm2"], "min_plateau_area_mm2", allow_zero=False, exact_plain_float=True)
        _coerce_strict_float(
            raw["min_residual_bone_height_mm"], "min_residual_bone_height_mm", allow_zero=False, exact_plain_float=True
        )
        _coerce_strict_float(
            raw["min_vital_structure_clearance_mm"], "min_vital_structure_clearance_mm", allow_zero=True, exact_plain_float=True
        )
        _coerce_strict_float(
            raw["max_plane_occlusal_tilt_deg"],
            "max_plane_occlusal_tilt_deg",
            allow_zero=True,
            max_abs=90.0,
            exact_plain_float=True,
        )
        _coerce_strict_float(
            raw["max_bone_reduction_depth_mm"], "max_bone_reduction_depth_mm", allow_zero=True, exact_plain_float=True
        )


@dataclass(frozen=True)
class SiteReductionMetrics:
    """Measured alveoloplasty plateau, wall margin, vertical bone & vital-clearance metrics for one site."""

    site_id: str
    planned_implant_diameter_mm: float
    planned_implant_length_mm: float
    plateau_width_mm: float
    buccolingual_wall_margin_mm: float
    residual_bone_height_mm: float
    bone_reduction_depth_mm: float
    vital_structure_clearance_mm: Optional[float]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self, _SITE_METRICS_FIELDS, label="site_metrics", expected_type=SiteReductionMetrics
            )
        except PhiF06GuardError as exc:
            raise BoneReductionQCError(str(exc)) from None
        _validate_clean_id_domain(raw["site_id"], "site_id")
        diam = _coerce_strict_float(
            raw["planned_implant_diameter_mm"],
            "planned_implant_diameter_mm",
            allow_zero=False,
            max_abs=50.0,
            exact_plain_float=True,
        )
        _coerce_strict_float(
            raw["planned_implant_length_mm"],
            "planned_implant_length_mm",
            allow_zero=False,
            max_abs=100.0,
            exact_plain_float=True,
        )
        width = _coerce_strict_float(raw["plateau_width_mm"], "plateau_width_mm", allow_zero=True, exact_plain_float=True)
        margin = _coerce_strict_float(
            raw["buccolingual_wall_margin_mm"],
            "buccolingual_wall_margin_mm",
            allow_negative=True,
            allow_zero=True,
            exact_plain_float=True,
        )
        res_h = _coerce_strict_float(
            raw["residual_bone_height_mm"], "residual_bone_height_mm", allow_zero=True, exact_plain_float=True
        )
        _coerce_strict_float(
            raw["bone_reduction_depth_mm"], "bone_reduction_depth_mm", allow_zero=True, exact_plain_float=True
        )
        v_clr = raw["vital_structure_clearance_mm"]
        if v_clr is not None:
            _coerce_strict_float(
                v_clr,
                "vital_structure_clearance_mm",
                allow_negative=True,
                allow_zero=True,
                exact_plain_float=True,
            )
        # Exact geometric bound: min(d_buccal, d_lingual) <= plateau_width / 2 => margin <= (width - diam) / 2.
        if margin > 0.5 * (width - diam):
            raise BoneReductionQCError("buccolingual_wall_margin_mm exceeds geometric half-width bound")
        if width == 0.0 and res_h > 0.0:
            raise BoneReductionQCError("residual_bone_height_mm must be 0.0 when site misses reduction plateau")


def _recompute_expected_classification(
    *,
    mesh_topology_valid: bool,
    has_plane_intersection: bool,
    n_vital_structures: int,
    plateau_area_mm2: Optional[float],
    min_plateau_width_mm: Optional[float],
    min_buccolingual_wall_margin_mm: Optional[float],
    min_residual_bone_height_mm: Optional[float],
    max_bone_reduction_depth_mm: Optional[float],
    min_vital_structure_clearance_mm: Optional[float],
    plane_occlusal_tilt_deg: float,
    thresholds: BoneReductionThresholds,
) -> Tuple[Tuple[str, ...], str, bool]:
    if not mesh_topology_valid:
        return ("MESH_TOPOLOGY_INVALID",), "FAIL", False
    if not has_plane_intersection:
        return ("NO_REDUCTION_PLANE_INTERSECTION",), "UNKNOWN", False
    assert (
        plateau_area_mm2 is not None
        and min_plateau_width_mm is not None
        and min_buccolingual_wall_margin_mm is not None
        and min_residual_bone_height_mm is not None
        and max_bone_reduction_depth_mm is not None
    )
    reasons: List[str] = []
    if min_plateau_width_mm < thresholds.min_plateau_width_mm - _boundary_tol(thresholds.min_plateau_width_mm):
        reasons.append("PLATEAU_WIDTH_INSUFFICIENT")
    if (
        min_buccolingual_wall_margin_mm
        < thresholds.min_buccolingual_wall_margin_mm - _boundary_tol(thresholds.min_buccolingual_wall_margin_mm)
    ):
        reasons.append("BUCCOLINGUAL_WALL_MARGIN_INSUFFICIENT")
    if plateau_area_mm2 < thresholds.min_plateau_area_mm2 - _boundary_tol(thresholds.min_plateau_area_mm2):
        reasons.append("PLATEAU_AREA_INSUFFICIENT")
    if (
        min_residual_bone_height_mm
        < thresholds.min_residual_bone_height_mm - _boundary_tol(thresholds.min_residual_bone_height_mm)
    ):
        reasons.append("RESIDUAL_BONE_HEIGHT_INSUFFICIENT")
    if n_vital_structures > 0:
        assert min_vital_structure_clearance_mm is not None
        if (
            min_vital_structure_clearance_mm
            < thresholds.min_vital_structure_clearance_mm - _boundary_tol(thresholds.min_vital_structure_clearance_mm)
        ):
            reasons.append("VITAL_STRUCTURE_CLEARANCE_VIOLATION")
    if plane_occlusal_tilt_deg > thresholds.max_plane_occlusal_tilt_deg + _boundary_tol(thresholds.max_plane_occlusal_tilt_deg):
        reasons.append("PLANE_OCCLUSAL_TILT_EXCEEDED")
    if max_bone_reduction_depth_mm > thresholds.max_bone_reduction_depth_mm + _boundary_tol(thresholds.max_bone_reduction_depth_mm):
        reasons.append("REDUCTION_DEPTH_EXCEEDED")
    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


@dataclass(frozen=True)
class BoneReductionQC:
    """Self-verifying alveoloplasty bone-reduction QC result."""

    case_id: str
    plane_id: str
    coronal_normal_lps: Tuple[float, float, float]
    occlusal_normal_lps: Tuple[float, float, float]
    thresholds: BoneReductionThresholds
    mesh_topology_valid: bool
    has_plane_intersection: bool
    n_bone_faces: int
    n_sites: int
    n_vital_structures: int
    n_cross_section_loops: int
    plane_occlusal_tilt_deg: float
    plateau_area_mm2: Optional[float]
    min_plateau_width_mm: Optional[float]
    min_buccolingual_wall_margin_mm: Optional[float]
    min_residual_bone_height_mm: Optional[float]
    max_bone_reduction_depth_mm: Optional[float]
    min_vital_structure_clearance_mm: Optional[float]
    site_metrics: Tuple[SiteReductionMetrics, ...]
    passed: bool
    status: str
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(self, _QC_FIELDS, label="bone_reduction_qc", expected_type=BoneReductionQC)
        except PhiF06GuardError as exc:
            raise BoneReductionQCError(str(exc)) from None

        _validate_clean_id_domain(raw["case_id"], "case_id")
        _validate_clean_id_domain(raw["plane_id"], "plane_id")

        n_cut = _check_unit_vec3(raw["coronal_normal_lps"], "coronal_normal_lps")
        n_occ = _check_unit_vec3(raw["occlusal_normal_lps"], "occlusal_normal_lps")

        thr = raw["thresholds"]
        if type(thr) is not BoneReductionThresholds:
            raise BoneReductionQCError("thresholds: expected exact BoneReductionThresholds")
        BoneReductionThresholds.validate(thr)

        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise BoneReductionQCError("evidence_tier: must be 'ESTIMATED'")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise BoneReductionQCError("review_mode: must be 'draft_ai'")
        if type(raw["requires_doctor_confirmation"]) is not bool or raw["requires_doctor_confirmation"] is not True:
            raise BoneReductionQCError("requires_doctor_confirmation: must be True")
        if type(raw["phi_free"]) is not bool or raw["phi_free"] is not True:
            raise BoneReductionQCError("phi_free: must be True")

        topo_ok = raw["mesh_topology_valid"]
        has_ix = raw["has_plane_intersection"]
        passed_v = raw["passed"]
        if type(topo_ok) is not bool or type(has_ix) is not bool or type(passed_v) is not bool:
            raise BoneReductionQCError("status flags must be exact bool")
        if not topo_ok and has_ix:
            raise BoneReductionQCError("has_plane_intersection cannot be True when mesh_topology_valid is False")

        n_faces = _coerce_strict_int(
            raw["n_bone_faces"], "n_bone_faces", min_value=4, max_value=_MAX_FACES, exact_plain_int=True
        )
        n_sites = _coerce_strict_int(raw["n_sites"], "n_sites", min_value=1, max_value=_MAX_SITES, exact_plain_int=True)
        n_vitals = _coerce_strict_int(
            raw["n_vital_structures"], "n_vital_structures", min_value=0, max_value=_MAX_VITAL_STRUCTURES, exact_plain_int=True
        )
        n_loops = _coerce_strict_int(
            raw["n_cross_section_loops"], "n_cross_section_loops", min_value=0, max_value=_MAX_FACES, exact_plain_int=True
        )

        tilt_deg = _coerce_strict_float(
            raw["plane_occlusal_tilt_deg"], "plane_occlusal_tilt_deg", allow_zero=True, max_abs=180.0, exact_plain_float=True
        )
        exp_tilt = _angle_deg_between_unit_vectors(n_cut, n_occ)
        if abs(tilt_deg - exp_tilt) > 1e-10:
            raise BoneReductionQCError("plane_occlusal_tilt_deg does not match plane normals")

        status = raw["status"]
        if type(status) is not str or status not in BONE_REDUCTION_ALLOWED_STATUSES:
            raise BoneReductionQCError("status: invalid QC status")
        try:
            reasons = validate_closed_failure_reasons(
                raw["failure_reasons"], BONE_REDUCTION_ALLOWED_FAILURE_REASONS, field_name="failure_reasons"
            )
        except PhiF06GuardError as exc:
            raise BoneReductionQCError(str(exc)) from None

        site_items = raw["site_metrics"]
        if type(site_items) is not tuple:
            raise BoneReductionQCError("site_metrics: expected tuple of SiteReductionMetrics")

        p_area = raw["plateau_area_mm2"]
        min_w = raw["min_plateau_width_mm"]
        min_m = raw["min_buccolingual_wall_margin_mm"]
        min_h = raw["min_residual_bone_height_mm"]
        max_d = raw["max_bone_reduction_depth_mm"]
        min_v = raw["min_vital_structure_clearance_mm"]

        cls_min_w: Optional[float] = None
        cls_min_m: Optional[float] = None
        cls_min_h: Optional[float] = None
        cls_max_d: Optional[float] = None
        cls_min_v: Optional[float] = None

        if not topo_ok or not has_ix:
            if n_loops != 0 or len(site_items) != 0:
                raise BoneReductionQCError("cross-section loops and site_metrics must be empty without valid intersection")
            if any(x is not None for x in (p_area, min_w, min_m, min_h, max_d, min_v)):
                raise BoneReductionQCError("geometric metrics must be None without valid plane intersection")
        else:
            if n_loops < 1 or n_loops > n_faces // 3:
                raise BoneReductionQCError("n_cross_section_loops out of geometric bounds for n_bone_faces")
            if len(site_items) != n_sites:
                raise BoneReductionQCError("site_metrics length must equal n_sites")

            p_area = _coerce_strict_float(p_area, "plateau_area_mm2", allow_zero=False, exact_plain_float=True)
            min_w = _coerce_strict_float(min_w, "min_plateau_width_mm", allow_zero=True, exact_plain_float=True)
            min_m = _coerce_strict_float(
                min_m, "min_buccolingual_wall_margin_mm", allow_negative=True, allow_zero=True, exact_plain_float=True
            )
            min_h = _coerce_strict_float(min_h, "min_residual_bone_height_mm", allow_zero=True, exact_plain_float=True)
            max_d = _coerce_strict_float(max_d, "max_bone_reduction_depth_mm", allow_zero=True, exact_plain_float=True)

            if n_vitals == 0:
                if min_v is not None:
                    raise BoneReductionQCError("min_vital_structure_clearance_mm must be None when n_vital_structures == 0")
            else:
                min_v = _coerce_strict_float(
                    min_v, "min_vital_structure_clearance_mm", allow_negative=True, allow_zero=True, exact_plain_float=True
                )

            seen_site_keys: set[str] = set()
            site_ids_order: List[str] = []
            for item in site_items:
                if type(item) is not SiteReductionMetrics:
                    raise BoneReductionQCError("site_metrics: expected exact SiteReductionMetrics element")
                SiteReductionMetrics.validate(item)
                sk = _nfc_key(item.site_id)
                if sk in seen_site_keys:
                    raise BoneReductionQCError("site_metrics: duplicate site_id detected")
                seen_site_keys.add(sk)
                site_ids_order.append(item.site_id)
                if n_vitals == 0 and item.vital_structure_clearance_mm is not None:
                    raise BoneReductionQCError("site vital_structure_clearance_mm must be None when n_vital_structures == 0")
                if n_vitals > 0 and item.vital_structure_clearance_mm is None:
                    raise BoneReductionQCError("site vital_structure_clearance_mm required when n_vital_structures > 0")

            if site_ids_order != sorted(site_ids_order):
                raise BoneReductionQCError("site_metrics must be canonically sorted by site_id")

            exp_min_w = min(s.plateau_width_mm for s in site_items)
            exp_min_m = min(s.buccolingual_wall_margin_mm for s in site_items)
            exp_min_m_capped = min(
                min(s.buccolingual_wall_margin_mm, 0.5 * (s.plateau_width_mm - s.planned_implant_diameter_mm))
                for s in site_items
            )
            exp_min_h = min(s.residual_bone_height_mm for s in site_items)
            exp_max_d = max(s.bone_reduction_depth_mm for s in site_items)
            if abs(min_w - exp_min_w) > 1e-12:
                raise BoneReductionQCError("min_plateau_width_mm does not match site_metrics")
            if abs(min_m - exp_min_m) > 1e-12:
                raise BoneReductionQCError("min_buccolingual_wall_margin_mm does not match site_metrics")
            if abs(min_h - exp_min_h) > 1e-12:
                raise BoneReductionQCError("min_residual_bone_height_mm does not match site_metrics")
            # Wave19 P1 BR-1: the aggregate also covers every cut-component bone vertex, so it may
            # exceed the per-site ray maximum but can NEVER be below it.  Classification uses the
            # (larger) reported aggregate, so this lower-bound check stays fail-closed.
            if max_d < exp_max_d - 1e-12:
                raise BoneReductionQCError("max_bone_reduction_depth_mm does not match site_metrics")
            cls_min_w = exp_min_w
            cls_min_m = exp_min_m_capped
            cls_min_h = exp_min_h
            cls_max_d = max(max_d, exp_max_d)
            if n_vitals > 0:
                exp_min_v = min(float(s.vital_structure_clearance_mm) for s in site_items if s.vital_structure_clearance_mm is not None)
                assert min_v is not None
                if abs(min_v - exp_min_v) > 1e-12:
                    raise BoneReductionQCError("min_vital_structure_clearance_mm does not match site_metrics")
                cls_min_v = exp_min_v

        exp_reasons, exp_status, exp_passed = _recompute_expected_classification(
            mesh_topology_valid=topo_ok,
            has_plane_intersection=has_ix,
            n_vital_structures=n_vitals,
            plateau_area_mm2=p_area,
            min_plateau_width_mm=cls_min_w,
            min_buccolingual_wall_margin_mm=cls_min_m,
            min_residual_bone_height_mm=cls_min_h,
            max_bone_reduction_depth_mm=cls_max_d,
            min_vital_structure_clearance_mm=cls_min_v,
            plane_occlusal_tilt_deg=exp_tilt,
            thresholds=thr,
        )
        if reasons != exp_reasons or status != exp_status or passed_v != exp_passed:
            raise BoneReductionQCError("status, passed, or failure_reasons inconsistent with measured metrics")


_PLANE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(AlveoloplastyPlaneSpec))
_SITE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ReductionSiteSpec))
_VITAL_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(VitalStructurePolylineSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BoneReductionThresholds))
_SITE_METRICS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SiteReductionMetrics))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BoneReductionQC))


# =============================================================================
# Closed-manifold topology & self-intersection validation (with STL-soup weld)
# =============================================================================


def _two_pass_centroid(v: np.ndarray) -> np.ndarray:
    c0 = np.mean(v, axis=0)
    return c0 + np.mean(v - c0, axis=0)


def _signed_volume_shifted(v: np.ndarray, f: np.ndarray) -> float:
    used = np.unique(f)
    c = _two_pass_centroid(v[used])
    p0 = v[f[:, 0]] - c
    p1 = v[f[:, 1]] - c
    p2 = v[f[:, 2]] - c
    det_terms = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    return _safe_fsum(det_terms.tolist(), "signed_volume") / 6.0


def _solid_angle_winding_3d(point: np.ndarray, verts: np.ndarray, comp_faces: np.ndarray) -> float:
    """Exact 3-D generalized winding number via Van Oosterom & Strackee (1983) solid angles."""
    u = verts[comp_faces[:, 0]] - point[None, :]
    v = verts[comp_faces[:, 1]] - point[None, :]
    w = verts[comp_faces[:, 2]] - point[None, :]
    nu = np.linalg.norm(u, axis=1)
    nv = np.linalg.norm(v, axis=1)
    nw = np.linalg.norm(w, axis=1)
    if bool(np.any((nu <= 1e-15) | (nv <= 1e-15) | (nw <= 1e-15))):
        return 1.0
    vw_cross = np.cross(v, w)
    num = np.einsum("ij,ij->i", u, vw_cross)
    den = (
        nu * nv * nw
        + np.einsum("ij,ij->i", u, v) * nw
        + np.einsum("ij,ij->i", v, w) * nu
        + np.einsum("ij,ij->i", w, u) * nv
    )
    omega = 2.0 * np.arctan2(num, den)
    return _safe_fsum(omega.tolist(), "solid_angle_winding_3d") / (4.0 * math.pi)


def _validate_and_weld_closed_bone_mesh(v: np.ndarray, f: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Validate closed outward manifold topology and zero self-intersections, returning welded (v, f) or None."""
    if bool(np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))):
        return None
    ref_idx = np.unique(f)
    n_used = int(len(ref_idx))
    if n_used < 4:
        return None
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[ref_idx] = np.arange(n_used, dtype=np.int64)
    f_used = remap[f]
    v_used = v[ref_idx]
    c = _two_pass_centroid(v_used)
    v_rel = v_used - c
    if not np.all(np.isfinite(v_rel)):
        raise BoneReductionQCError("non-finite recentered bone mesh coordinates")

    p0 = v_rel[f_used[:, 0]]
    p1 = v_rel[f_used[:, 1]]
    p2 = v_rel[f_used[:, 2]]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    l01_sq = np.einsum("ij,ij->i", e01, e01)
    l12_sq = np.einsum("ij,ij->i", e12, e12)
    l20_sq = np.einsum("ij,ij->i", e20, e20)
    max_edge_sq = np.maximum(np.maximum(l01_sq, l12_sq), l20_sq)
    if bool(np.any(max_edge_sq <= _DEGEN_EDGE_SQ_TOL)):
        return None
    cross = np.cross(e01, p2 - p0)
    cross_sq = np.einsum("ij,ij->i", cross, cross)
    if not np.all(np.isfinite(cross_sq)):
        raise BoneReductionQCError("overflow computing bone triangle normals")
    if bool(np.any(cross_sq <= (_DEGEN_SIN_TOL * max_edge_sq) ** 2)):
        return None

    # SO(3)-invariant coincident-vertex welding via cKDTree (handles STL-soup meshes cleanly).
    v_min = v_rel.min(axis=0)
    v_max = v_rel.max(axis=0)
    mesh_scale = max(1.0, float(np.linalg.norm(v_max - v_min)))
    weld_tol = 1e-9 * mesh_scale
    from scipy.spatial import cKDTree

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
        uniq_roots: Dict[int, int] = {}
        weld_map = np.empty(n_used, dtype=np.int64)
        rep_indices: List[int] = []
        for idx_v, r_v in enumerate(roots):
            nid = uniq_roots.get(r_v)
            if nid is None:
                nid = len(rep_indices)
                uniq_roots[r_v] = nid
                rep_indices.append(idx_v)
            weld_map[idx_v] = nid
        f_topo = weld_map[f_used]
        if bool(
            np.any(
                (f_topo[:, 0] == f_topo[:, 1])
                | (f_topo[:, 1] == f_topo[:, 2])
                | (f_topo[:, 0] == f_topo[:, 2])
            )
        ):
            return None
        rep_arr = np.asarray(rep_indices, dtype=np.int64)
        v_topo_rel = v_rel[rep_arr]
        v_topo_lps = v_used[rep_arr]
        n_topo = len(rep_indices)
    else:
        f_topo = f_used
        v_topo_rel = v_rel
        v_topo_lps = v_used
        n_topo = n_used

    et = _build_edge_table(f_topo, n_topo)
    # Alveoloplasty requires a CLOSED, water-tight, manifold bone solid (every edge count == 2).
    if bool(np.any(et.group_count != 2)):
        return None
    starts = et.group_start
    h0 = et.order[starts]
    h1 = et.order[starts + 1]
    if bool(np.any(et.a[h0] == et.a[h1])):
        return None
    if bool(_pinch_vertices(f_topo, et, n_topo).any()):
        return None

    n_comp, lab = _face_labels(et)
    for cid in range(n_comp):
        fc = f_topo[lab == cid]
        if len(fc) == 0:
            continue
        vol_c = _signed_volume_shifted(v_topo_rel, fc)
        if vol_c <= 0.0:
            return None

    try:
        n_si_hits, _ = self_intersections(v_topo_rel, f_topo, check_patch=True)
    except ValueError:
        return None
    if n_si_hits > 0:
        return None

    # Reject nested/overlapping closed shells (e.g., concentric outward trabecular/duplicate shells):
    # test one representative vertex per component against every other component whose AABB encloses it.
    if n_comp > 1:
        comp_faces_list: List[np.ndarray] = []
        comp_bmin = np.empty((n_comp, 3), dtype=np.float64)
        comp_bmax = np.empty((n_comp, 3), dtype=np.float64)
        comp_rep = np.empty((n_comp, 3), dtype=np.float64)
        for cid in range(n_comp):
            fc = f_topo[lab == cid]
            comp_faces_list.append(fc)
            vc = v_topo_rel[np.unique(fc)]
            comp_bmin[cid] = vc.min(axis=0)
            comp_bmax[cid] = vc.max(axis=0)
            comp_rep[cid] = vc[0]

        aabb_tol = 1e-9 * mesh_scale
        order_rep_x = np.argsort(comp_rep[:, 0], kind="mergesort")
        sorted_rep_x = comp_rep[order_rep_x, 0]
        for outer_cid in range(n_comp):
            outer_bmin = comp_bmin[outer_cid] - aabb_tol
            outer_bmax = comp_bmax[outer_cid] + aabb_tol
            lo_pos = int(np.searchsorted(sorted_rep_x, outer_bmin[0], side="left"))
            hi_pos = int(np.searchsorted(sorted_rep_x, outer_bmax[0], side="right"))
            for pos_inner in range(lo_pos, hi_pos):
                inner_cid = int(order_rep_x[pos_inner])
                if inner_cid == outer_cid:
                    continue
                p_rep = comp_rep[inner_cid]
                if not bool(np.all((p_rep >= outer_bmin) & (p_rep <= outer_bmax))):
                    continue
                w3d = _solid_angle_winding_3d(p_rep, v_topo_rel, comp_faces_list[outer_cid])
                if abs(w3d) > 0.5:
                    return None

    return v_topo_lps, f_topo


# =============================================================================
# Exact 3-D plane slicing, 2-D plateau geometry, vertical rays & 3-D segments
# =============================================================================


def _orthonormal_plane_basis(n_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic right-handed orthonormal basis (e_u, e_v) with e_u x e_v = n_hat."""
    idx_min = int(np.argmin(np.abs(n_hat)))
    ref = np.zeros(3, dtype=np.float64)
    ref[idx_min] = 1.0
    e_u = ref - float(np.dot(ref, n_hat)) * n_hat
    e_u = e_u / math.hypot(float(e_u[0]), float(e_u[1]), float(e_u[2]))
    e_v = np.cross(n_hat, e_u)
    e_v = e_v / math.hypot(float(e_v[0]), float(e_v[1]), float(e_v[2]))
    return e_u, e_v


def _plane_coplanar_tol(v_topo: np.ndarray, v_rel_plane: np.ndarray) -> float:
    """SE(3)-invariant near-plane / collinearity tolerance scaled to float64 coordinate magnitude."""
    coord_scale = max(1.0, float(np.max(np.linalg.norm(v_topo, axis=1))))
    rel_scale = max(1.0, float(np.max(np.linalg.norm(v_rel_plane, axis=1))))
    return max(1e-10, 1e-13 * coord_scale, 1e-13 * rel_scale)


def _slice_closed_mesh_by_plane(
    v_rel_plane: np.ndarray,
    faces: np.ndarray,
    e_u: np.ndarray,
    e_v: np.ndarray,
    n_hat: np.ndarray,
    *,
    plane_tol: float = 1e-10,
) -> Optional[Tuple[List[Tuple[np.ndarray, np.ndarray, float]], float]]:
    """Exact apical-side half-open triangle-plane slice at h = v_rel_plane · n_hat == 0^-.

    Vertices within ``plane_tol`` of the cut plane (``h >= -plane_tol``) are classified on the
    coronal/non-apical side so coplanar cavity roofs flush with the cut plane are excluded
    consistently with vertical apical-support rays under SE(3) roundoff.

    Returns ``(loops, total_signed_area_mm2)`` where each loop is ``(u_pts, v_pts, area_signed)``
    with outer loops CCW (positive area) and internal cavity loops CW (negative area), or ``None``
    if the plane does not strictly intersect the solid bone interior.
    """
    h = v_rel_plane @ n_hat
    mesh_span = max(1.0, float(np.max(h) - np.min(h)))
    graze_tol = max(1e-9 * mesh_span, 10.0 * plane_tol)
    if float(np.min(h)) >= -graze_tol or float(np.max(h)) <= graze_tol:
        return None

    # Consistent apical-side vertex predicate: strictly below (-plane_tol) vs on/above plane.
    below_v = h < -plane_tol
    h_interp = np.where(below_v, h, np.maximum(h, 0.0))

    b_tri = below_v[faces]
    n_below = b_tri.sum(axis=1)
    active_idx = np.flatnonzero((n_below > 0) & (n_below < 3))
    if len(active_idx) < 3:
        return None
    active = faces[active_idx]
    below = b_tri[active_idx]
    after = np.roll(below, -1, axis=1)
    n_verts = int(v_rel_plane.shape[0])

    def _cross(mask: np.ndarray, reverse: bool) -> Tuple[np.ndarray, np.ndarray]:
        i, j = np.nonzero(mask)
        low = active[i, j]
        high = active[i, (j + 1) % 3]
        if reverse:
            low, high = high, low
        h_lo = h_interp[low]
        h_hi = h_interp[high]
        denom = h_hi - h_lo
        if bool(np.any(denom <= 0.0)) or not np.all(np.isfinite(denom)):
            raise BoneReductionQCError("degenerate plane-edge intersection denominator")
        t = np.where(h_hi == 0.0, 1.0, (-h_lo) / denom)
        pts3 = v_rel_plane[low] + t[:, None] * (v_rel_plane[high] - v_rel_plane[low])
        if not np.all(np.isfinite(pts3)):
            raise BoneReductionQCError("non-finite plane-edge intersection point")
        pts2 = np.column_stack((pts3 @ e_u, pts3 @ e_v))
        keys = low.astype(np.int64) * n_verts + high.astype(np.int64)
        return pts2, keys

    # For right-handed (e_u, e_v, n_hat) with e_u x e_v = +n_hat, orient segments from
    # (~below & after) -> (below & ~after) so outer boundaries are CCW (+area) and holes CW (-area).
    p_start, start_keys = _cross(~below & after, True)
    p_end, end_keys = _cross(below & ~after, False)
    if len(p_start) < 3 or len(p_start) != len(p_end):
        return None

    edge_map: Dict[int, int] = {}
    for idx_e, k_val in enumerate(start_keys.tolist()):
        if k_val in edge_map:
            return None
        edge_map[k_val] = idx_e
    if set(edge_map.keys()) != set(end_keys.tolist()):
        return None

    loops_out: List[Tuple[np.ndarray, np.ndarray, float]] = []
    max_steps = len(edge_map) + 1
    steps = 0
    while edge_map:
        steps += 1
        if steps > max_steps:
            raise BoneReductionQCError("cross-section loop chaining exceeded bound")
        start_k = next(iter(edge_map))
        cur_k = start_k
        seg_ids: List[int] = []
        while cur_k in edge_map:
            e_idx = edge_map.pop(cur_k)
            seg_ids.append(e_idx)
            cur_k = int(end_keys[e_idx])
        if cur_k != start_k or len(seg_ids) < 3:
            return None
        idx_arr = np.asarray(seg_ids, dtype=np.int64)
        u_p = p_start[idx_arr, 0]
        v_p = p_start[idx_arr, 1]
        u_q = p_end[idx_arr, 0]
        v_q = p_end[idx_arr, 1]
        u0 = float(u_p[0])
        v0 = float(v_p[0])
        cross_terms = (u_p - u0) * (v_q - v0) - (u_q - u0) * (v_p - v0)
        area_s = 0.5 * _safe_fsum(cross_terms.tolist(), "loop_signed_area")
        if abs(area_s) <= 1e-12:
            continue
        loops_out.append((u_p, v_p, area_s))

    if not loops_out:
        return None
    _validate_2d_cross_section_loop_winding(loops_out)
    total_area = _safe_fsum([lp[2] for lp in loops_out], "plateau_area_mm2")
    if total_area <= 1e-12:
        return None
    return loops_out, total_area


def _point_to_loop_min_dist_sq_2d(qu: float, qv: float, ub_p: np.ndarray, vb_p: np.ndarray) -> float:
    ub_q = np.roll(ub_p, -1)
    vb_q = np.roll(vb_p, -1)
    du = ub_q - ub_p
    dv = vb_q - vb_p
    len_sq = du * du + dv * dv
    rel_u = qu - ub_p
    rel_v = qv - vb_p
    t = np.where(len_sq > 0.0, np.clip((rel_u * du + rel_v * dv) / np.where(len_sq > 0.0, len_sq, 1.0), 0.0, 1.0), 0.0)
    err_u = rel_u - t * du
    err_v = rel_v - t * dv
    return float(np.min(err_u * err_u + err_v * err_v))


def _validate_2d_cross_section_loop_winding(
    loops_out: Sequence[Tuple[np.ndarray, np.ndarray, float]],
) -> None:
    """Enforce valid 2-D solid cross-section winding in {0, 1} everywhere (rejecting winding > 1 or < 0)."""
    n_loops = len(loops_out)
    if n_loops == 0:
        return
    if n_loops == 1:
        if loops_out[0][2] <= 0.0:
            raise _MeshTopologyInvalidSignal("inverted 2-D cross-section loop")
        return

    bmin_u = np.array([float(np.min(lp[0])) for lp in loops_out], dtype=np.float64)
    bmax_u = np.array([float(np.max(lp[0])) for lp in loops_out], dtype=np.float64)
    bmin_v = np.array([float(np.min(lp[1])) for lp in loops_out], dtype=np.float64)
    bmax_v = np.array([float(np.max(lp[1])) for lp in loops_out], dtype=np.float64)
    span_2d = max(1.0, float(np.max(bmax_u) - np.min(bmin_u)), float(np.max(bmax_v) - np.min(bmin_v)))
    bbox_tol = 1e-9 * span_2d
    touch_sq_tol = (1e-11 * span_2d) ** 2

    for idx_a, (u_a, v_a, area_a) in enumerate(loops_out):
        exp_ext_winding = 0 if area_a > 0.0 else 1
        u_a_next = np.roll(u_a, -1)
        v_a_next = np.roll(v_a, -1)
        edge_len_sq = (u_a_next - u_a) ** 2 + (v_a_next - v_a) ** 2
        edge_order = np.argsort(-edge_len_sq, kind="mergesort")

        chosen_uv: Optional[Tuple[float, float]] = None
        for idx_e in edge_order[: min(8, len(edge_order))].tolist():
            cand_u = 0.5 * float(u_a[idx_e] + u_a_next[idx_e])
            cand_v = 0.5 * float(v_a[idx_e] + v_a_next[idx_e])
            touches_other = False
            for idx_b in range(n_loops):
                if idx_b == idx_a:
                    continue
                if (
                    cand_u < bmin_u[idx_b] - bbox_tol
                    or cand_u > bmax_u[idx_b] + bbox_tol
                    or cand_v < bmin_v[idx_b] - bbox_tol
                    or cand_v > bmax_v[idx_b] + bbox_tol
                ):
                    continue
                if _point_to_loop_min_dist_sq_2d(cand_u, cand_v, loops_out[idx_b][0], loops_out[idx_b][1]) <= touch_sq_tol:
                    touches_other = True
                    break
            if not touches_other:
                chosen_uv = (cand_u, cand_v)
                break

        if chosen_uv is None:
            raise _MeshTopologyInvalidSignal("overlapping 2-D cross-section loops")

        qu, qv = chosen_uv
        ext_winding = 0
        for idx_b in range(n_loops):
            if idx_b == idx_a:
                continue
            if (
                qu < bmin_u[idx_b] - bbox_tol
                or qu > bmax_u[idx_b] + bbox_tol
                or qv < bmin_v[idx_b] - bbox_tol
                or qv > bmax_v[idx_b] + bbox_tol
            ):
                continue
            ub_p, vb_p = loops_out[idx_b][0], loops_out[idx_b][1]
            ub_q = np.roll(ub_p, -1)
            vb_q = np.roll(vb_p, -1)
            du0 = ub_p - qu
            dv0 = vb_p - qv
            du1 = ub_q - qu
            dv1 = vb_q - qv
            ang = _safe_fsum(
                np.arctan2(du0 * dv1 - dv0 * du1, du0 * du1 + dv0 * dv1).tolist(),
                "loop_winding_2d",
            )
            ext_winding += int(round(ang / (2.0 * math.pi)))

        # Both exterior winding (ext_winding) and interior winding (ext_winding + (+1 if area_a>0 else -1))
        # must lie strictly in {0, 1}; nested outward loops yield interior winding >= 2.
        if ext_winding != exp_ext_winding:
            raise _MeshTopologyInvalidSignal("invalid 2-D cross-section loop winding")


def _scanline_side_intervals(
    loop_sr: Sequence[Tuple[np.ndarray, np.ndarray]],
    r_tol: float,
    side: int,
) -> List[Tuple[float, float]]:
    """Compute exact 1-D solid intervals along r = 0^- (side < 0) or r = 0^+ (side > 0).

    The two half-space limits ``r < -r_tol`` and ``r > +r_tol`` are exact duals under scanline
    reversal ``bl_uv -> -bl_uv``; intersecting both sides conservatively splits any collinear
    hole/boundary span identically in both scan directions and under SE(3) roundoff.
    """
    crossings: List[Tuple[float, int]] = []
    for s_p, r_p in loop_sr:
        if side < 0:
            in_side = r_p < -r_tol
            r_interp = np.where(in_side, r_p, np.maximum(r_p, 0.0))
            in_next = np.roll(in_side, -1)
            dn = in_next & ~in_side
            up = in_side & ~in_next
        else:
            in_side = r_p > r_tol
            r_interp = np.where(in_side, r_p, np.minimum(r_p, 0.0))
            in_next = np.roll(in_side, -1)
            dn = ~in_next & in_side
            up = ~in_side & in_next

        s_q = np.roll(s_p, -1)
        r_q = np.roll(r_interp, -1)
        for mask, w_delta in ((dn, 1), (up, -1)):
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                continue
            rp_i = r_interp[idx]
            rq_i = r_q[idx]
            sp_i = s_p[idx]
            sq_i = s_q[idx]
            denom = rq_i - rp_i
            safe_denom = np.where(denom != 0.0, denom, 1.0)
            s_hits = np.where(
                rp_i == 0.0,
                sp_i,
                np.where(rq_i == 0.0, sq_i, sp_i + (-rp_i) * (sq_i - sp_i) / safe_denom),
            )
            for s_val in s_hits.tolist():
                crossings.append((float(s_val), w_delta))

    # Break exact position ties with exit (-1) before entry (+1) so touching hole/notch corners
    # conservatively split the scanline rather than bridging across air.
    crossings.sort(key=lambda pair: (pair[0], pair[1]))
    intervals: List[Tuple[float, float]] = []
    winding = 0
    enter_s: Optional[float] = None
    for s_val, w_delta in crossings:
        prev_w = winding
        winding += w_delta
        if prev_w <= 0 and winding > 0:
            enter_s = s_val
        elif prev_w > 0 and winding <= 0 and enter_s is not None:
            if s_val - enter_s > 1e-12:
                intervals.append((enter_s, s_val))
            enter_s = None
    return intervals


def _intersect_sorted_intervals(
    a_list: Sequence[Tuple[float, float]],
    b_list: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    i = 0
    j = 0
    na = len(a_list)
    nb = len(b_list)
    while i < na and j < nb:
        lo = a_list[i][0] if a_list[i][0] >= b_list[j][0] else b_list[j][0]
        hi = a_list[i][1] if a_list[i][1] <= b_list[j][1] else b_list[j][1]
        if hi - lo > 1e-12:
            out.append((lo, hi))
        if a_list[i][1] < b_list[j][1]:
            i += 1
        else:
            j += 1
    return out


def _site_buccolingual_plateau_metrics(
    loops: Sequence[Tuple[np.ndarray, np.ndarray, float]],
    site_uv: Tuple[float, float],
    bl_uv: Tuple[float, float],
    implant_diameter_mm: float,
    *,
    collinear_tol: float = 1e-10,
) -> Tuple[float, float, bool]:
    """Exact 2-D scanline-polygon intersection along the site's buccolingual line.

    Intersects both transverse half-space limits ``r = 0^-`` and ``r = 0^+`` (with ``collinear_tol``)
    so any hole/boundary span collinear with the scanline conservatively splits the interval with
    identical results regardless of scan direction (``±bl_uv``) or SE(3) pose.

    Returns ``(plateau_width_mm, buccolingual_wall_margin_mm, site_inside_plateau)``.
    """
    su, sv = site_uv
    du, dv = bl_uv
    # Perpendicular unit normal to buccolingual line in plane coordinates.
    nu, nv = -dv, du

    loop_sr: List[Tuple[np.ndarray, np.ndarray]] = []
    min_dist_to_boundary = math.inf

    for u_pts, v_pts, _area_s in loops:
        u_rel = u_pts - su
        v_rel = v_pts - sv
        s_p = u_rel * du + v_rel * dv
        r_p = u_rel * nu + v_rel * nv
        s_q = np.roll(s_p, -1)
        r_q = np.roll(r_p, -1)
        loop_sr.append((s_p, r_p))

        # Also track exact 2-D distance from origin (0, 0) to every polygon edge for outside-site margin.
        ds = s_q - s_p
        dr = r_q - r_p
        seg_len_sq = ds * ds + dr * dr
        t_proj = np.where(
            seg_len_sq > 0.0,
            np.clip(-(s_p * ds + r_p * dr) / np.where(seg_len_sq > 0.0, seg_len_sq, 1.0), 0.0, 1.0),
            0.0,
        )
        cs = s_p + t_proj * ds
        cr = r_p + t_proj * dr
        d_edge = float(np.min(np.hypot(cs, cr)))
        if d_edge < min_dist_to_boundary:
            min_dist_to_boundary = d_edge

    iv_minus = _scanline_side_intervals(loop_sr, collinear_tol, -1)
    iv_plus = _scanline_side_intervals(loop_sr, collinear_tol, +1)
    intervals = _intersect_sorted_intervals(iv_minus, iv_plus)

    eps_in = 1e-11
    best_match: Optional[Tuple[float, float]] = None
    for a_i, b_i in intervals:
        if a_i <= eps_in and b_i >= -eps_in:
            d_buccal = max(0.0, b_i)
            d_lingual = max(0.0, -a_i)
            width = max(0.0, b_i - a_i)
            margin = min(
                min(d_buccal, d_lingual) - 0.5 * implant_diameter_mm,
                0.5 * (width - implant_diameter_mm),
            )
            cand = (margin, width)
            if best_match is None or cand < best_match:
                best_match = cand
    if best_match is not None:
        return best_match[1], best_match[0], True

    # Site lies strictly outside the cut bone plateau -> width = 0, negative margin.
    out_dist = 0.0 if not math.isfinite(min_dist_to_boundary) else max(0.0, min_dist_to_boundary)
    return 0.0, -out_dist - 0.5 * implant_diameter_mm, False


def _site_vertical_bone_depths(
    v_rel_plane: np.ndarray,
    faces: np.ndarray,
    e_u: np.ndarray,
    e_v: np.ndarray,
    n_hat: np.ndarray,
    site_uv: Tuple[float, float],
    site_inside_plateau: bool,
    *,
    plane_tol: float = 1e-10,
) -> Tuple[float, float]:
    """Exact continuous vertical ray-mesh intersections at site (u, v) along ±n_hat.

    Returns ``(residual_bone_height_mm, bone_reduction_depth_mm)``.
    """
    su, sv = site_uv
    u_all = v_rel_plane @ e_u - su
    v_all = v_rel_plane @ e_v - sv
    h_all = v_rel_plane @ n_hat

    u_tri = u_all[faces]
    v_tri = v_all[faces]
    bbox_tol = 1e-9
    cand = np.flatnonzero(
        (u_tri.min(axis=1) <= bbox_tol)
        & (u_tri.max(axis=1) >= -bbox_tol)
        & (v_tri.min(axis=1) <= bbox_tol)
        & (v_tri.max(axis=1) >= -bbox_tol)
    )
    if len(cand) == 0:
        return 0.0, 0.0

    f_c = faces[cand]
    u0, u1, u2 = u_all[f_c[:, 0]], u_all[f_c[:, 1]], u_all[f_c[:, 2]]
    v0, v1, v2 = v_all[f_c[:, 0]], v_all[f_c[:, 1]], v_all[f_c[:, 2]]
    h0, h1, h2 = h_all[f_c[:, 0]], h_all[f_c[:, 1]], h_all[f_c[:, 2]]

    # Signed 2-D area (2*A = dot(tri_normal, n_hat)): > 0 upward-facing, < 0 downward-facing.
    # Scale-invariant cosine filter skips vertical faces under SE(3) 1000 mm coordinate roundoff.
    det = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
    p0_c = v_rel_plane[f_c[:, 0]]
    n_tri = np.cross(v_rel_plane[f_c[:, 1]] - p0_c, v_rel_plane[f_c[:, 2]] - p0_c)
    n_tri_norm = np.linalg.norm(n_tri, axis=1)
    non_vert = np.abs(det) > 1e-10 * n_tri_norm
    if not bool(np.any(non_vert)):
        return 0.0, 0.0

    u0, u1, u2 = u0[non_vert], u1[non_vert], u2[non_vert]
    v0, v1, v2 = v0[non_vert], v1[non_vert], v2[non_vert]
    h0, h1, h2 = h0[non_vert], h1[non_vert], h2[non_vert]
    det = det[non_vert]

    # Exact barycentric coordinates of (0, 0) in each candidate triangle's 2-D projection.
    inv_det = 1.0 / det
    l1 = (-u0 * (v2 - v0) + v0 * (u2 - u0)) * inv_det
    l2 = (u0 * (v1 - v0) - v0 * (u1 - u0)) * inv_det
    l0 = 1.0 - l1 - l2

    bary_tol = 1e-10
    hit_mask = (l0 >= -bary_tol) & (l1 >= -bary_tol) & (l2 >= -bary_tol)
    if not bool(np.any(hit_mask)):
        return 0.0, 0.0

    h_hits = l0[hit_mask] * h0[hit_mask] + l1[hit_mask] * h1[hit_mask] + l2[hit_mask] * h2[hit_mask]
    det_hits = det[hit_mask]

    # Coronal excised bone depth above cut plane: topmost upward-facing exit hit (h > plane_tol, det > 0).
    coronal_hits = h_hits[(h_hits > plane_tol) & (det_hits > 0.0)]
    reduction_depth = float(np.max(coronal_hits)) if len(coronal_hits) > 0 else 0.0

    # Apical residual bone height below cut plane using the exact same apical-side plane_tol convention:
    # - Any downward-facing exit (det < 0) at h <= +plane_tol (including coplanar cavity roofs within
    #   [-plane_tol, +plane_tol]) immediately terminates contiguous apical bone support.
    # - Any upward-facing entry (det > 0) strictly between -plane_tol and the closest exit proves
    #   the ray crossed an air void / unresolved support -> fail closed to 0.0.
    if not site_inside_plateau:
        residual_height = 0.0
    else:
        apical_exits = h_hits[(h_hits <= plane_tol) & (det_hits < 0.0)]
        if len(apical_exits) == 0:
            residual_height = 0.0
        else:
            h_exit = float(np.max(apical_exits))
            if h_exit >= -plane_tol:
                residual_height = 0.0
            else:
                void_entries = h_hits[(h_hits < -plane_tol) & (h_hits > h_exit + plane_tol) & (det_hits > 0.0)]
                if len(void_entries) > 0:
                    residual_height = 0.0
                else:
                    residual_height = max(0.0, -h_exit)

    return max(0.0, residual_height), max(0.0, reduction_depth)


def _cut_component_max_reduction_depth(
    v_rel_plane: np.ndarray,
    faces: np.ndarray,
    n_hat: np.ndarray,
    *,
    plane_tol: float,
) -> float:
    """Wave19 P1 BR-1: ``max(0, max_v n_hat . (v - p_anchor))`` over all vertices of every
    edge-connected bone component that the reduction plane actually cuts (vertices strictly on
    both sides beyond ``plane_tol``).  Components entirely apical to the plane contribute 0.

    The bone mesh is assumed to be the cropped alveolar ROI (as for the plateau slice and the
    half-space vital-structure check): all bone of a cut component coronal to the plane is excised.
    """
    if faces.shape[0] == 0:
        return 0.0
    h_all = v_rel_plane @ n_hat
    h_tri = h_all[faces]
    f_hmax = h_tri.max(axis=1)
    f_hmin = h_tri.min(axis=1)
    n_comp, lab = _face_labels(_build_edge_table(faces, int(v_rel_plane.shape[0])))
    c_hmax = np.full(n_comp, -np.inf, dtype=np.float64)
    c_hmin = np.full(n_comp, np.inf, dtype=np.float64)
    np.maximum.at(c_hmax, lab, f_hmax)
    np.minimum.at(c_hmin, lab, f_hmin)
    cut = (c_hmax > plane_tol) & (c_hmin < -plane_tol)
    if not bool(np.any(cut)):
        return 0.0
    depth = float(np.max(c_hmax[cut]))
    if not math.isfinite(depth):
        raise BoneReductionQCError("non-finite cut-component reduction depth")
    return max(0.0, depth)


def _seg_to_seg_distance_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> float:
    """Exact continuous 3-D Euclidean distance between closed line segments [p0, p1] and [q0, q1]."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-24

    if a <= eps and e <= eps:
        return math.hypot(float(r[0]), float(r[1]), float(r[2]))
    if a <= eps:
        s = 0.0
        t = min(1.0, max(0.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = min(1.0, max(0.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > eps * max(1.0, a * e):
                s = min(1.0, max(0.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t_nom = b * s + f
            if t_nom < 0.0:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            elif t_nom > e:
                t = 1.0
                s = min(1.0, max(0.0, (b - c) / a))
            else:
                t = t_nom / e

    diff = (p0 + s * d1) - (q0 + t * d2)
    return math.hypot(float(diff[0]), float(diff[1]), float(diff[2]))


def _citardauq_roots(a_q: float, b_half: float, c_q: float) -> List[float]:
    """Numerically stable roots of ``a_q * tau^2 + 2 * b_half * tau + c_q = 0``."""
    scale_q = max(abs(a_q), abs(b_half), abs(c_q))
    if scale_q == 0.0 or not math.isfinite(scale_q):
        return []
    a_s = a_q / scale_q
    b_s = b_half / scale_q
    c_s = c_q / scale_q
    if a_s == 0.0:
        if b_s != 0.0:
            r_lin = -0.5 * c_s / b_s
            return [r_lin] if math.isfinite(r_lin) else []
        return []
    disc = b_s * b_s - a_s * c_s
    if disc < 0.0:
        if disc >= -1e-14:
            disc = 0.0
        else:
            return []
    sqrt_d = math.sqrt(disc)
    q_term = -(b_s + (sqrt_d if b_s >= 0.0 else -sqrt_d))
    if q_term == 0.0:
        return [0.0]
    roots: List[float] = []
    try:
        r1 = q_term / a_s
    except OverflowError:
        r1 = math.nan
    if math.isfinite(r1):
        roots.append(r1)
    try:
        r2 = c_s / q_term
    except OverflowError:
        r2 = math.nan
    if math.isfinite(r2):
        roots.append(r2)
    return roots


def _flat_cylinder_to_segment_signed_distance_3d(
    p_top_rel: np.ndarray,
    n_hat: np.ndarray,
    length_mm: float,
    radius_mm: float,
    q0: np.ndarray,
    q1: np.ndarray,
) -> float:
    """Exact continuous 3-D signed distance from a finite flat-capped solid cylinder to segment [q0, q1].

    Cylinder axis spans ``[p_top_rel - length_mm * n_hat, p_top_rel]`` with radius ``radius_mm > 0``.
    Returns strictly positive Euclidean separation outside the solid cylinder, ``0.0`` on its boundary
    (lateral wall, circular rims, or flat caps), and negative penetration depth inside the cylinder.
    """
    half_len = 0.5 * length_mm
    p_mid = p_top_rel - half_len * n_hat
    d0 = q0 - p_mid
    d1 = q1 - p_mid
    z0 = float(np.dot(d0, n_hat))
    z1 = float(np.dot(d1, n_hat))
    dz_seg = z1 - z0
    w0 = d0 - z0 * n_hat
    w1 = d1 - z1 * n_hat
    dw = w1 - w0

    def _sdf_at(t_val: float) -> float:
        tc = 0.0 if t_val <= 0.0 else (1.0 if t_val >= 1.0 else t_val)
        om = 1.0 - tc
        wt = om * w0 + tc * w1
        wt = wt - float(np.dot(wt, n_hat)) * n_hat
        zt = om * z0 + tc * z1
        rt = math.hypot(float(wt[0]), float(wt[1]), float(wt[2]))
        dr = rt - radius_mm
        dz = abs(zt) - half_len
        if dr > 0.0 and dz > 0.0:
            return math.hypot(dr, dz)
        if dr > 0.0:
            return dr
        if dz > 0.0:
            return dz
        return dr if dr >= dz else dz

    breakpoints: List[float] = [0.0, 1.0]
    extra_candidates: List[float] = []

    if abs(dz_seg) > 0.0:
        for z_target in (-half_len, 0.0, half_len):
            tz = (z_target - z0) / dz_seg
            if math.isfinite(tz) and 0.0 < tz < 1.0:
                breakpoints.append(tz)

    a_rad = float(np.dot(dw, dw))
    b_rad0 = float(np.dot(w0, dw))
    if a_rad > 0.0:
        t_free = -b_rad0 / a_rad
        t_c = 0.0 if t_free <= 0.0 else (1.0 if t_free >= 1.0 else t_free)
    else:
        t_c = 0.0
    if 0.0 < t_c < 1.0:
        extra_candidates.append(t_c)

    om_tc = 1.0 - t_c
    wc = om_tc * w0 + t_c * w1
    wc = wc - float(np.dot(wc, n_hat)) * n_hat
    rc = math.hypot(float(wc[0]), float(wc[1]), float(wc[2]))
    bc = float(np.dot(wc, dw))
    zc = om_tc * z0 + t_c * z1

    # Radial wall crossings r(t) == R.
    for tau in _citardauq_roots(a_rad, bc, (rc - radius_mm) * (rc + radius_mm)):
        tr = t_c + tau
        if 0.0 < tr < 1.0:
            breakpoints.append(tr)

    # Interior SDF ridge crossings r(t) - R == +-z(t) - H.
    for sig in (1.0, -1.0):
        k0 = (radius_mm - half_len) + sig * zc
        k1 = sig * dz_seg
        for tau in _citardauq_roots(a_rad - k1 * k1, bc - k0 * k1, (rc - k0) * (rc + k0)):
            tridge = t_c + tau
            if 0.0 < tridge < 1.0:
                extra_candidates.append(tridge)

    bp_sorted = sorted(breakpoints)
    uniq_bp: List[float] = [bp_sorted[0]]
    for tb in bp_sorted[1:]:
        if tb - uniq_bp[-1] > 1e-14:
            uniq_bp.append(tb)
    if uniq_bp[-1] < 1.0:
        uniq_bp[-1] = 1.0

    # Exterior rim corner intervals (r > R and |z| > H): strictly convex squared distance to 3-D circle.
    for idx_bp in range(len(uniq_bp) - 1):
        ta = uniq_bp[idx_bp]
        tb = uniq_bp[idx_bp + 1]
        tm = 0.5 * (ta + tb)
        om_m = 1.0 - tm
        wm = om_m * w0 + tm * w1
        rm = math.hypot(float(wm[0]), float(wm[1]), float(wm[2]))
        zm = om_m * z0 + tm * z1
        if rm > radius_mm and abs(zm) > half_len:
            sig_z = 1.0 if zm >= 0.0 else -1.0

            def _rim_grad(tv: float, _sig: float = sig_z) -> Tuple[float, float]:
                om_v = 1.0 - tv
                wt_v = om_v * w0 + tv * w1
                rt_v = math.hypot(float(wt_v[0]), float(wt_v[1]), float(wt_v[2]))
                zt_v = om_v * z0 + tv * z1
                w_dot_dw = float(np.dot(wt_v, dw))
                if rt_v <= 0.0:
                    return (_sig * zt_v - half_len) * (_sig * dz_seg), dz_seg * dz_seg
                inv_r = 1.0 / rt_v
                ratio = radius_mm * inv_r
                g_val = (1.0 - ratio) * w_dot_dw + (_sig * zt_v - half_len) * (_sig * dz_seg)
                gp_val = a_rad * max(0.0, 1.0 - ratio) + ratio * (w_dot_dw * inv_r) ** 2 + dz_seg * dz_seg
                return g_val, gp_val

            ga, _ = _rim_grad(ta)
            gb, _ = _rim_grad(tb)
            if ga < 0.0 < gb:
                lo, hi = ta, tb
                cur = tm
                for _ in range(40):
                    gv, gpv = _rim_grad(cur)
                    if gv == 0.0:
                        break
                    if gv < 0.0:
                        lo = cur
                    else:
                        hi = cur
                    if hi - lo <= 1e-15:
                        cur = 0.5 * (lo + hi)
                        break
                    nxt = cur - gv / gpv if gpv > 0.0 else 0.5 * (lo + hi)
                    if not (lo < nxt < hi):
                        nxt = 0.5 * (lo + hi)
                    cur = nxt
                extra_candidates.append(cur)
        else:
            extra_candidates.append(tm)

    all_t = uniq_bp + extra_candidates
    best_t = 0.0
    best_d = math.inf
    for tv in all_t:
        dv = _sdf_at(tv)
        if dv < best_d:
            best_d = dv
            best_t = tv

    # Final local golden-section polish exploiting global convexity of cylinder SDF along [q0, q1].
    t_sorted_all = sorted(set(0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t) for t in all_t))
    if len(t_sorted_all) >= 2:
        pos_b = int(np.searchsorted(np.asarray(t_sorted_all, dtype=np.float64), best_t))
        lo_g = t_sorted_all[max(0, pos_b - 1)]
        hi_g = t_sorted_all[min(len(t_sorted_all) - 1, pos_b + 1)]
        if hi_g - lo_g > 1e-15:
            inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
            c_g = hi_g - inv_phi * (hi_g - lo_g)
            d_g = lo_g + inv_phi * (hi_g - lo_g)
            fc_g = _sdf_at(c_g)
            fd_g = _sdf_at(d_g)
            for _ in range(32):
                if hi_g - lo_g <= 1e-15:
                    break
                if fc_g <= fd_g:
                    hi_g = d_g
                    d_g = c_g
                    fd_g = fc_g
                    c_g = hi_g - inv_phi * (hi_g - lo_g)
                    fc_g = _sdf_at(c_g)
                else:
                    lo_g = c_g
                    c_g = d_g
                    fc_g = fd_g
                    d_g = lo_g + inv_phi * (hi_g - lo_g)
                    fd_g = _sdf_at(d_g)
            gm = _sdf_at(0.5 * (lo_g + hi_g))
            if gm < best_d:
                best_d = gm

    return best_d


def _compute_vital_structure_clearances(
    sites_sorted: Sequence[ReductionSiteSpec],
    site_on_plane_rel: Sequence[np.ndarray],
    vital_structures: Sequence[VitalStructurePolylineSpec],
    anchor: np.ndarray,
    n_hat: np.ndarray,
    site_subcrestal_depth_mm: Optional[Sequence[float]] = None,
) -> List[Optional[float]]:
    """Compute exact continuous flat-capped implant-cylinder to vital-polyline clearance per site in mm.

    Wave19 P0 BR-2: the hazard cylinder for each site spans from the cut plane down to the TRUE
    planned apex.  ``site_subcrestal_depth_mm[i] = max(0, -n_hat . (platform - p_anchor))`` extends
    the cylinder apically by the planned subcrestal depth, so a platform planned 3 mm below the cut
    plane is evaluated with its true apex (and the osteotomy channel above it) instead of being
    silently lifted onto the plane.  A platform coronal to the plane keeps the plane-seated
    cylinder (deeper apex than the literal coronal platform), which can never be less conservative.
    """
    depths = (
        [0.0 for _ in sites_sorted]
        if site_subcrestal_depth_mm is None
        else [float(d) for d in site_subcrestal_depth_mm]
    )
    if len(depths) != len(sites_sorted) or any((not math.isfinite(d)) or d < 0.0 for d in depths):
        raise BoneReductionQCError("invalid site subcrestal depth vector")
    if not vital_structures:
        return [None for _ in sites_sorted]

    # Pre-shift vital structure vertices relative to projected plane anchor for SE(3) & 1e8 sliding invariance.
    vital_segs: List[Tuple[np.ndarray, np.ndarray, float]] = []
    global_plane_min_clr = math.inf
    for vs in vital_structures:
        pts_rel = np.asarray(vs.points_lps, dtype=np.float64) - anchor[None, :]
        h_pts = pts_rel @ n_hat
        # Signed clearance to cut plane: negative whenever any point rises coronal to the cut plane.
        plane_clr = -float(np.max(h_pts)) - vs.safety_radius_mm
        if plane_clr < global_plane_min_clr:
            global_plane_min_clr = plane_clr
        for k in range(len(pts_rel) - 1):
            vital_segs.append((pts_rel[k], pts_rel[k + 1], vs.safety_radius_mm))

    out: List[Optional[float]] = []
    for site, p_top_rel, sub_d in zip(sites_sorted, site_on_plane_rel, depths):
        r_imp = 0.5 * site.planned_implant_diameter_mm
        hazard_len = site.planned_implant_length_mm + sub_d
        best_clr = global_plane_min_clr
        for a_seg, b_seg, rad in vital_segs:
            d_seg = (
                _flat_cylinder_to_segment_signed_distance_3d(
                    p_top_rel,
                    n_hat,
                    hazard_len,
                    r_imp,
                    a_seg,
                    b_seg,
                )
                - rad
            )
            if d_seg < best_clr:
                best_clr = d_seg
        out.append(0.0 if best_clr == 0.0 else float(best_clr))
    return out


# =============================================================================
# Public evaluator
# =============================================================================


def evaluate_bone_reduction_qc(
    bone_vertices_lps: Any,
    bone_faces: Any,
    *,
    plane_spec: AlveoloplastyPlaneSpec,
    sites: Sequence[ReductionSiteSpec],
    vital_structures: Sequence[VitalStructurePolylineSpec],
    thresholds: BoneReductionThresholds,
    case_id: str = "ALV-ALLON4",
) -> BoneReductionQC:
    """Evaluate 3-D surgical bone-reduction & alveoloplasty QC in LPS (mm).

    Slices the closed alveolar bone mesh directly by ``plane_spec`` (``n · (p - p0) = 0``),
    measures exact Green's-theorem cross-section plateau area, per-site buccolingual plateau
    width & cortical wall margin, vertical residual bone height & excised reduction depth,
    continuous 3-D vital-structure polyline clearance, and occlusal leveling tilt.
    """
    clean_case_id = _validate_clean_id_domain(case_id, "case_id")

    if type(plane_spec) is not AlveoloplastyPlaneSpec:
        raise BoneReductionQCError("plane_spec: expected exact AlveoloplastyPlaneSpec")
    AlveoloplastyPlaneSpec.validate(plane_spec)

    if type(thresholds) is not BoneReductionThresholds:
        raise BoneReductionQCError("thresholds: expected exact BoneReductionThresholds")
    BoneReductionThresholds.validate(thresholds)

    # Validate sites sequence strictly (non-empty, exact type, no NFC/NFD duplicates).
    counter = [0]
    raw_sites = _iter_bounded_items(sites, "sites", _MAX_SITES, counter)
    if len(raw_sites) < 1:
        raise BoneReductionQCError("sites: at least one ReductionSiteSpec is required")
    seen_site_keys: set[str] = set()
    validated_sites: List[ReductionSiteSpec] = []
    for idx_s, s_obj in enumerate(raw_sites):
        if type(s_obj) is not ReductionSiteSpec:
            raise BoneReductionQCError(f"sites[{idx_s}]: expected exact ReductionSiteSpec")
        ReductionSiteSpec.validate(s_obj)
        sk = _nfc_key(s_obj.site_id)
        if sk in seen_site_keys:
            raise BoneReductionQCError("sites: duplicate site_id detected (NFKC)")
        seen_site_keys.add(sk)
        validated_sites.append(s_obj)

    # Canonical ordering by site_id guarantees strict site-permutation invariance.
    sites_sorted = sorted(validated_sites, key=lambda s: s.site_id)

    # Validate vital_structures sequence strictly (may be empty, no duplicate NFC/NFD structure_id).
    raw_vitals = _iter_bounded_items(vital_structures, "vital_structures", _MAX_VITAL_STRUCTURES, counter)
    seen_vital_keys: set[str] = set()
    validated_vitals: List[VitalStructurePolylineSpec] = []
    for idx_v, v_obj in enumerate(raw_vitals):
        if type(v_obj) is not VitalStructurePolylineSpec:
            raise BoneReductionQCError(f"vital_structures[{idx_v}]: expected exact VitalStructurePolylineSpec")
        VitalStructurePolylineSpec.validate(v_obj)
        vk = _nfc_key(v_obj.structure_id)
        if vk in seen_vital_keys:
            raise BoneReductionQCError("vital_structures: duplicate structure_id detected (NFKC)")
        seen_vital_keys.add(vk)
        validated_vitals.append(v_obj)

    # Validate site buccolingual directions are not parallel to coronal_normal_lps.
    origin = np.asarray(plane_spec.origin_lps, dtype=np.float64)
    n_hat = np.asarray(plane_spec.coronal_normal_lps, dtype=np.float64)
    e_u, e_v = _orthonormal_plane_basis(n_hat)

    site_bl_uv: List[Tuple[float, float]] = []
    for s_obj in sites_sorted:
        bl_vec = np.asarray(s_obj.buccolingual_dir_lps, dtype=np.float64)
        bl_proj = bl_vec - float(np.dot(bl_vec, n_hat)) * n_hat
        bl_norm = math.hypot(float(bl_proj[0]), float(bl_proj[1]), float(bl_proj[2]))
        if not math.isfinite(bl_norm) or bl_norm < 1e-6:
            raise BoneReductionQCError("site buccolingual_dir_lps is parallel to coronal_normal_lps")
        bl_unit = bl_proj / bl_norm
        site_bl_uv.append((float(np.dot(bl_unit, e_u)), float(np.dot(bl_unit, e_v))))

    # Validate bone mesh arrays (rejects bool/NaN/Inf/10**400/OOB) before topology check.
    v_arr, f_arr = _extract_mesh_arrays(bone_vertices_lps, bone_faces)
    n_bone_faces = int(f_arr.shape[0])
    tilt_deg = _angle_deg_between_unit_vectors(plane_spec.coronal_normal_lps, plane_spec.occlusal_normal_lps)

    welded = _validate_and_weld_closed_bone_mesh(v_arr, f_arr)
    if welded is None:
        return BoneReductionQC(
            case_id=clean_case_id,
            plane_id=plane_spec.plane_id,
            coronal_normal_lps=plane_spec.coronal_normal_lps,
            occlusal_normal_lps=plane_spec.occlusal_normal_lps,
            thresholds=thresholds,
            mesh_topology_valid=False,
            has_plane_intersection=False,
            n_bone_faces=n_bone_faces,
            n_sites=len(sites_sorted),
            n_vital_structures=len(validated_vitals),
            n_cross_section_loops=0,
            plane_occlusal_tilt_deg=tilt_deg,
            plateau_area_mm2=None,
            min_plateau_width_mm=None,
            min_buccolingual_wall_margin_mm=None,
            min_residual_bone_height_mm=None,
            max_bone_reduction_depth_mm=None,
            min_vital_structure_clearance_mm=None,
            site_metrics=(),
            passed=False,
            status="FAIL",
            failure_reasons=("MESH_TOPOLOGY_INVALID",),
        )

    v_topo, f_topo = welded
    # Project welded bone centroid onto the cut plane in 80-digit exact arithmetic so tangential
    # plane-origin sliding (e.g. 1e8 mm) loses zero intermediate dot-product or coordinate precision.
    c_bone = _two_pass_centroid(v_topo)
    with localcontext() as _dec_ctx:
        _dec_ctx.prec = 80
        d_origin_bone = float(
            sum(
                (Decimal.from_float(float(origin[k])) - Decimal.from_float(float(c_bone[k])))
                * Decimal.from_float(float(n_hat[k]))
                for k in range(3)
            )
        )
    if not math.isfinite(d_origin_bone):
        raise BoneReductionQCError("non-finite plane-anchor projection offset")
    p_anchor = c_bone + d_origin_bone * n_hat
    v_rel_plane = v_topo - p_anchor[None, :]
    if not np.all(np.isfinite(v_rel_plane)):
        raise BoneReductionQCError("non-finite plane-relative bone mesh coordinates")

    plane_tol = _plane_coplanar_tol(v_topo, v_rel_plane)

    site_on_plane_rel: List[np.ndarray] = []
    site_uv_list: List[Tuple[float, float]] = []
    site_subcrestal_depth: List[float] = []
    for s_obj in sites_sorted:
        p_rel = np.asarray(s_obj.platform_lps, dtype=np.float64) - p_anchor
        h_platform = float(np.dot(p_rel, n_hat))
        p_plane_rel = p_rel - h_platform * n_hat
        site_on_plane_rel.append(p_plane_rel)
        # Projected (u, v) is used ONLY for the plateau cross-section / vertical ray lookups.
        site_uv_list.append((float(np.dot(p_plane_rel, e_u)), float(np.dot(p_plane_rel, e_v))))
        # Wave19 P0 BR-2: keep the true planned subcrestal depth for the vital hazard cylinder
        # (|h| within the float64 coplanarity tolerance is treated as on-plane roundoff).
        if not math.isfinite(h_platform):
            raise BoneReductionQCError("non-finite site platform plane offset")
        site_subcrestal_depth.append(-h_platform if h_platform < -plane_tol else 0.0)
    try:
        sliced = _slice_closed_mesh_by_plane(v_rel_plane, f_topo, e_u, e_v, n_hat, plane_tol=plane_tol)
    except _MeshTopologyInvalidSignal:
        return BoneReductionQC(
            case_id=clean_case_id,
            plane_id=plane_spec.plane_id,
            coronal_normal_lps=plane_spec.coronal_normal_lps,
            occlusal_normal_lps=plane_spec.occlusal_normal_lps,
            thresholds=thresholds,
            mesh_topology_valid=False,
            has_plane_intersection=False,
            n_bone_faces=n_bone_faces,
            n_sites=len(sites_sorted),
            n_vital_structures=len(validated_vitals),
            n_cross_section_loops=0,
            plane_occlusal_tilt_deg=tilt_deg,
            plateau_area_mm2=None,
            min_plateau_width_mm=None,
            min_buccolingual_wall_margin_mm=None,
            min_residual_bone_height_mm=None,
            max_bone_reduction_depth_mm=None,
            min_vital_structure_clearance_mm=None,
            site_metrics=(),
            passed=False,
            status="FAIL",
            failure_reasons=("MESH_TOPOLOGY_INVALID",),
        )
    if sliced is None:
        return BoneReductionQC(
            case_id=clean_case_id,
            plane_id=plane_spec.plane_id,
            coronal_normal_lps=plane_spec.coronal_normal_lps,
            occlusal_normal_lps=plane_spec.occlusal_normal_lps,
            thresholds=thresholds,
            mesh_topology_valid=True,
            has_plane_intersection=False,
            n_bone_faces=n_bone_faces,
            n_sites=len(sites_sorted),
            n_vital_structures=len(validated_vitals),
            n_cross_section_loops=0,
            plane_occlusal_tilt_deg=tilt_deg,
            plateau_area_mm2=None,
            min_plateau_width_mm=None,
            min_buccolingual_wall_margin_mm=None,
            min_residual_bone_height_mm=None,
            max_bone_reduction_depth_mm=None,
            min_vital_structure_clearance_mm=None,
            site_metrics=(),
            passed=False,
            status="UNKNOWN",
            failure_reasons=("NO_REDUCTION_PLANE_INTERSECTION",),
        )

    loops, plateau_area = sliced
    vital_clrs = _compute_vital_structure_clearances(
        sites_sorted, site_on_plane_rel, validated_vitals, p_anchor, n_hat, site_subcrestal_depth
    )

    site_metrics_list: List[SiteReductionMetrics] = []
    for s_obj, s_uv, bl_uv, v_clr in zip(sites_sorted, site_uv_list, site_bl_uv, vital_clrs):
        width_mm, margin_mm, inside = _site_buccolingual_plateau_metrics(
            loops, s_uv, bl_uv, s_obj.planned_implant_diameter_mm, collinear_tol=plane_tol
        )
        res_h_mm, red_d_mm = _site_vertical_bone_depths(
            v_rel_plane, f_topo, e_u, e_v, n_hat, s_uv, inside, plane_tol=plane_tol
        )
        site_metrics_list.append(
            SiteReductionMetrics(
                site_id=s_obj.site_id,
                planned_implant_diameter_mm=s_obj.planned_implant_diameter_mm,
                planned_implant_length_mm=s_obj.planned_implant_length_mm,
                plateau_width_mm=float(width_mm),
                buccolingual_wall_margin_mm=float(margin_mm),
                residual_bone_height_mm=float(res_h_mm),
                bone_reduction_depth_mm=float(red_d_mm),
                vital_structure_clearance_mm=v_clr,
            )
        )

    site_metrics_tup = tuple(site_metrics_list)
    min_w = min(s.plateau_width_mm for s in site_metrics_tup)
    min_m = min(s.buccolingual_wall_margin_mm for s in site_metrics_tup)
    min_h = min(s.residual_bone_height_mm for s in site_metrics_tup)
    # Wave19 P1 BR-1: the excised depth is the max over the site rays AND every vertex of each bone
    # component the plane cuts, so a bony peak removed between sites is never under-reported.
    max_d = max(
        max(s.bone_reduction_depth_mm for s in site_metrics_tup),
        _cut_component_max_reduction_depth(v_rel_plane, f_topo, n_hat, plane_tol=plane_tol),
    )
    min_v: Optional[float] = (
        min(float(s.vital_structure_clearance_mm) for s in site_metrics_tup if s.vital_structure_clearance_mm is not None)
        if validated_vitals
        else None
    )

    reasons, status, passed = _recompute_expected_classification(
        mesh_topology_valid=True,
        has_plane_intersection=True,
        n_vital_structures=len(validated_vitals),
        plateau_area_mm2=float(plateau_area),
        min_plateau_width_mm=float(min_w),
        min_buccolingual_wall_margin_mm=float(min_m),
        min_residual_bone_height_mm=float(min_h),
        max_bone_reduction_depth_mm=float(max_d),
        min_vital_structure_clearance_mm=min_v,
        plane_occlusal_tilt_deg=float(tilt_deg),
        thresholds=thresholds,
    )

    return BoneReductionQC(
        case_id=clean_case_id,
        plane_id=plane_spec.plane_id,
        coronal_normal_lps=plane_spec.coronal_normal_lps,
        occlusal_normal_lps=plane_spec.occlusal_normal_lps,
        thresholds=thresholds,
        mesh_topology_valid=True,
        has_plane_intersection=True,
        n_bone_faces=n_bone_faces,
        n_sites=len(sites_sorted),
        n_vital_structures=len(validated_vitals),
        n_cross_section_loops=len(loops),
        plane_occlusal_tilt_deg=float(tilt_deg),
        plateau_area_mm2=float(plateau_area),
        min_plateau_width_mm=float(min_w),
        min_buccolingual_wall_margin_mm=float(min_m),
        min_residual_bone_height_mm=float(min_h),
        max_bone_reduction_depth_mm=float(max_d),
        min_vital_structure_clearance_mm=min_v,
        site_metrics=site_metrics_tup,
        passed=passed,
        status=status,
        failure_reasons=reasons,
    )
