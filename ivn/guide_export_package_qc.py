"""V2-156 (BSP-M6-12): Surgical Guide STL Print-Export Package Integrity,
PHI-Free Embossed Tag Legibility & Sleeve-BOM Manifest QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical, printer, resin, or sleeve-BOM tolerances: every acceptance
  threshold MUST be supplied explicitly via :class:`GuideExportPackageThresholds`.
- Never claims printer calibration (``printer_calibration_verified=False``) or L7
  clinical approval (``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``).
- ``SE(3) 1000 mm`` metric invariance (< 1e-11) via two-pass centroid recentering,
  Euclidean vertex welding (``<= 1e-9 * max(1, scale)``), exact Green's divergence
  volume via ``math.fsum``, exact convex-hull 3D diameter, exact generalized solid-angle
  winding number, unbounded through-hole centerline & cylinder clearance, and exact
  axial event-interval 2D planar-arrangement bore enclosure + sloped-wall extrema.
- Binary STL float32 quantization safety gate (``np.asarray(v, dtype=np.float32)``)
  detecting collapsed faces, normal flips (``dot(n64, n32) <= 0``), volume-sign
  reversals, seam cracks, float32 self-intersections, and float32 dimensional-limit
  crossings (volume, extent, and bore openness/radius tolerance) on the exported STL.
- Trust boundary: module-load-bound stdlib primitives, pure-Python canonical JSON
  serialization (bypassing mutable ``json.dumps`` / ``json.JSONEncoder`` /
  ``json._default_encoder``), and private ``_validate_*_impl`` guards protect against
  accidental in-process tampering, dataclass/dict/str spoofing, and post-import
  monkeypatching of stdlib/guard modules within a normal Python process. They are
  tamper-evident software integrity checks, NOT an OS/hardware boundary against an
  attacker with arbitrary process-memory, bytecode, or C-API write privileges.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 / dataclass-dict /
  closed-failure-reason guards directly from ``ivn.phi_f06_guard`` bound at module load
  (zero duplicated regexes) and exact Möller self-intersection / BVH from
  ``ivn.mesh_selfint``.
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping, Sequence as _AbcSequence
from dataclasses import dataclass, fields as _dc_fields
import hashlib
import math
import operator
import re
import struct
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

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
    "GuideExportPackageError",
    "GUIDE_EXPORT_FAILURE_REASONS",
    "GUIDE_EXPORT_FAILURE_REASON_SET",
    "EmbossedGuideLabelSpec",
    "GuideSleeveBomEntry",
    "GuideExportPackageThresholds",
    "SleeveBoreMatchResult",
    "GuideExportPackageQC",
    "sleeve_axis_unit_and_length",
    "evaluate_guide_export_package_qc",
]

# Bind canonical guard, stdlib, math, numpy, scipy, and mesh primitives at import time
# so post-import monkeypatching cannot weaken validation or bypass security/geometry checks.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_DICOM_GEOMETRY_ALLOWLIST_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)
_self_intersections = self_intersections
_TriangleBVH = TriangleBVH

_sha256 = hashlib.sha256
_struct_pack = struct.pack
_unicodedata_normalize = unicodedata.normalize
_itemgetter0 = operator.itemgetter(0)
_str_translate = str.translate
_str_encode = str.encode
_str_join_comma = ",".join
_float_repr = float.__repr__
_int_str = int.__str__
_sorted = sorted
_dict_items = dict.items
_JSON_ESCAPE_MAP: Dict[int, str] = {
    0x22: '\\"',
    0x5C: "\\\\",
    0x08: "\\b",
    0x0C: "\\f",
    0x0A: "\\n",
    0x0D: "\\r",
    0x09: "\\t",
}
for _cp_j in range(0x20):
    if _cp_j not in _JSON_ESCAPE_MAP:
        _JSON_ESCAPE_MAP[_cp_j] = f"\\u{_cp_j:04x}"
_JSON_STR_TRANS: Dict[int, str] = str.maketrans(_JSON_ESCAPE_MAP)
_math_isfinite = math.isfinite
_math_hypot = math.hypot
_math_fsum = math.fsum
_math_sqrt = math.sqrt
_math_atan2 = math.atan2
_math_cos = math.cos
_math_sin = math.sin
_math_copysign = math.copysign
_MATH_PI = math.pi
_MATH_TWO_PI = 2.0 * math.pi
_MATH_INF = math.inf

_NP_NDARRAY = np.ndarray
_NP_FLOAT64 = np.float64
_NP_FLOAT32 = np.float32
_NP_INT64 = np.int64
_NP_INT8 = np.int8
_NP_BOOL = np.bool_
_NP_DTYPE_BOOL = np.dtype(bool)
_np_dtype = np.dtype
_np_array = np.array
_np_asarray = np.asarray
_np_ascontiguousarray = np.ascontiguousarray
_np_arange = np.arange
_np_empty = np.empty
_np_zeros = np.zeros
_np_ones = np.ones
_np_full = np.full
_np_all = np.all
_np_any = np.any
_np_isfinite = np.isfinite
_np_iscomplexobj = np.iscomplexobj
_np_cross = np.cross
_np_dot = np.dot
_np_einsum = np.einsum
_np_norm = np.linalg.norm
_np_eigh = np.linalg.eigh
_np_unique = np.unique
_np_median = np.median
_np_hypot = np.hypot
_np_flatnonzero = np.flatnonzero
_np_where = np.where
_np_concatenate = np.concatenate
_np_lexsort = np.lexsort
_np_sort = np.sort
_np_argsort = np.argsort
_np_array_equal = np.array_equal
_np_spacing = np.spacing
_np_minimum = np.minimum
_np_maximum = np.maximum
_np_sum = np.sum
_np_max = np.max
_np_min = np.min
_np_abs = np.abs
_np_diff = np.diff
_np_arctan2 = np.arctan2
_np_cos = np.cos
_np_sin = np.sin
_np_clip = np.clip
_np_add_at = np.add.at
_np_errstate = np.errstate

_ConvexHull = ConvexHull
_QhullError = QhullError
_cKDTree = cKDTree
_coo_matrix = coo_matrix
_connected_components = connected_components

# Unicode dash/minus lookalikes folded to ASCII '-' for site_id deduplication (synced with phi_f06_guard).
_DEDUP_DASH_MAP: Dict[int, str] = str.maketrans(
    {cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)}
)
_PAYLOAD_MAX_NODES = 20_000

GUIDE_EXPORT_FAILURE_REASONS: Tuple[str, ...] = (
    "MESH_TOPOLOGY_INVALID",
    "STL_FLOAT32_QUANTIZATION_DEGRADATION",
    "MESH_VOLUME_OUT_OF_RANGE",
    "BOUNDING_BOX_EXCEEDED",
    "INSUFFICIENT_BOM_SLEEVES",
    "SLEEVE_BORE_MISSING_OR_OBSTRUCTED",
    "SLEEVE_BORE_RADIUS_MISMATCH",
    "EMBOSS_CHARACTER_TOO_SMALL",
    "EMBOSS_RELIEF_DEPTH_OUT_OF_RANGE",
    "EMBOSS_STROKE_TOO_THIN",
)
GUIDE_EXPORT_FAILURE_REASON_SET: FrozenSet[str] = frozenset(GUIDE_EXPORT_FAILURE_REASONS)

# Pure numerical / DoS safety bounds (NEVER clinical defaults).
_MAX_VERTICES = 2_000_000
_MAX_FACES = 4_000_000
_MAX_CONTAINER_NODES = 12_000_000
_MAX_CONTAINER_DEPTH = 6
_MAX_BOM_SLEEVES = 512
_MAX_MESH_COORD_MM = 1e9
_MAX_THRESHOLD_MAG = 1e12
_BOUNDARY_REL_EPS = 1e-9
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_ALLOWED_NUMPY_SCALAR_TYPES = frozenset(
    t
    for t in (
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
    )
    if not (np.dtype(t).kind == "u" and np.dtype(t).itemsize == 8)
)
_ALLOWED_INT_SCALAR_TYPES = frozenset(
    t for t in _ALLOWED_NUMPY_SCALAR_TYPES if np.dtype(t).kind in "iu"
)


class GuideExportPackageError(ValueError):
    """Fail-closed zero-echo domain error for surgical guide print-export package QC."""


def _clean_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _btol(thr: float) -> float:
    """Scale-aware ULP boundary tolerance: ``1e-9 * max(1.0, abs(thr))``."""
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _is_forbidden_uint64_dtype(dt: np.dtype) -> bool:
    return dt.kind == "u" and dt.itemsize == 8


def _guard_id(value: object, field_name: str) -> str:
    try:
        clean = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageError(str(exc)) from None
    if clean in _DICOM_GEOMETRY_ALLOWLIST_KEYS:
        raise GuideExportPackageError(f"{field_name}: PHI_MARKER_DETECTED")
    return clean


def _normalize_dedup_key(text: str) -> str:
    """Fold NFC/NFD/NFKC + Unicode dash/minus lookalikes + casefold for site-ID deduplication."""
    norm = _unicodedata_normalize("NFKC", _unicodedata_normalize("NFC", text))
    return norm.translate(_DEDUP_DASH_MAP).casefold()


def _coerce_float(
    value: object,
    label: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = True,
    max_abs: Optional[float] = None,
) -> float:
    vtype = type(value)
    if vtype is bool or vtype is _NP_BOOL:
        raise GuideExportPackageError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_SCALAR_TYPES:
        raise GuideExportPackageError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GuideExportPackageError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not _math_isfinite(out):
        raise GuideExportPackageError(f"{label}: NON_FINITE_NUMBER")
    if max_abs is not None and abs(out) > max_abs:
        raise GuideExportPackageError(f"{label}: MAGNITUDE_EXCEEDS_SAFE_LIMIT")
    if not allow_negative and out < 0.0:
        raise GuideExportPackageError(f"{label}: MUST_BE_NON_NEGATIVE")
    if not allow_zero and out <= 0.0:
        raise GuideExportPackageError(f"{label}: MUST_BE_POSITIVE")
    return _clean_zero(out)


def _coerce_int(
    value: object,
    label: str,
    *,
    min_val: int = 0,
    max_val: int = _MAX_BOM_SLEEVES,
) -> int:
    vtype = type(value)
    if vtype is bool or vtype is _NP_BOOL:
        raise GuideExportPackageError(f"{label}: INVALID_INT_TYPE")
    if vtype is not int and vtype not in _ALLOWED_INT_SCALAR_TYPES:
        raise GuideExportPackageError(f"{label}: INVALID_INT_TYPE")
    try:
        out = int(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GuideExportPackageError(f"{label}: INT_OVERFLOW_OR_INVALID") from None
    if out < min_val or out > max_val:
        raise GuideExportPackageError(f"{label}: INT_OUT_OF_RANGE")
    return out


def _coerce_vec3(value: object, label: str, *, max_abs: Optional[float] = None) -> Tuple[float, float, float]:
    if type(value) is _NP_NDARRAY:
        if (
            value.dtype == _NP_DTYPE_BOOL
            or _is_forbidden_uint64_dtype(value.dtype)
            or _np_iscomplexobj(value)
            or value.dtype.kind not in "fiu"
        ):
            raise GuideExportPackageError(f"{label}: INVALID_VECTOR_DTYPE")
        if value.shape != (3,):
            raise GuideExportPackageError(f"{label}: INVALID_VECTOR_SHAPE")
        items: Sequence[object] = [value[0].item(), value[1].item(), value[2].item()]
    elif type(value) in (tuple, list):
        if len(value) != 3:
            raise GuideExportPackageError(f"{label}: INVALID_VECTOR_SHAPE")
        items = value
    else:
        raise GuideExportPackageError(f"{label}: INVALID_VECTOR_CONTAINER")
    return (
        _coerce_float(items[0], f"{label}[0]", max_abs=max_abs),
        _coerce_float(items[1], f"{label}[1]", max_abs=max_abs),
        _coerce_float(items[2], f"{label}[2]", max_abs=max_abs),
    )


def _req_float(val: object, label: str) -> float:
    if type(val) is not float or not _math_isfinite(val):
        raise GuideExportPackageError(f"{label}: INVALID_EXACT_FLOAT")
    if val == 0.0 and _math_copysign(1.0, val) < 0.0:
        raise GuideExportPackageError(f"{label}: NEGATIVE_ZERO_REJECTED")
    return val


def _req_int(val: object, label: str) -> int:
    if type(val) is not int:
        raise GuideExportPackageError(f"{label}: INVALID_EXACT_INT")
    return val


def _req_bool(val: object, label: str) -> bool:
    if type(val) is not bool:
        raise GuideExportPackageError(f"{label}: INVALID_EXACT_BOOL")
    return val


def _req_vec3_exact(val: object, label: str) -> Tuple[float, float, float]:
    if type(val) is not tuple or len(val) != 3:
        raise GuideExportPackageError(f"{label}: INVALID_EXACT_VEC3")
    return (
        _req_float(val[0], f"{label}[0]"),
        _req_float(val[1], f"{label}[1]"),
        _req_float(val[2], f"{label}[2]"),
    )


def _req_hex64(val: object, label: str) -> str:
    if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
        raise GuideExportPackageError(f"{label}: INVALID_SHA256_HEX")
    return val


def _safe_fsum(values: Any) -> float:
    arr = _np_asarray(values, dtype=_NP_FLOAT64).ravel()
    if arr.size == 0:
        return 0.0
    if not _np_all(_np_isfinite(arr)):
        raise GuideExportPackageError("GEOMETRIC_SUM_NON_FINITE")
    try:
        total = float(_math_fsum(arr.tolist()))
    except (OverflowError, ValueError):
        raise GuideExportPackageError("GEOMETRIC_SUM_OVERFLOW") from None
    if not _math_isfinite(total):
        raise GuideExportPackageError("GEOMETRIC_SUM_NON_FINITE")
    return _clean_zero(total)


def _scaled_delta_unit_and_length(
    entry: Tuple[float, float, float],
    exit_: Tuple[float, float, float],
    label: str,
) -> Tuple[Tuple[float, float, float], float]:
    """Scale-guarded unit axis and length from entry to exit (safe on 1e200 and 1e-320)."""
    dx = exit_[0] - entry[0]
    dy = exit_[1] - entry[1]
    dz = exit_[2] - entry[2]
    if not (_math_isfinite(dx) and _math_isfinite(dy) and _math_isfinite(dz)):
        raise GuideExportPackageError(f"{label}: NON_FINITE_AXIS_DELTA")
    scale = max(abs(dx), abs(dy), abs(dz))
    if not _math_isfinite(scale) or scale == 0.0:
        raise GuideExportPackageError(f"{label}: ZERO_LENGTH_SLEEVE_AXIS")
    sx, sy, sz = dx / scale, dy / scale, dz / scale
    n_scaled = _math_hypot(sx, sy, sz)
    if not _math_isfinite(n_scaled) or n_scaled == 0.0:
        raise GuideExportPackageError(f"{label}: DEGENERATE_SLEEVE_AXIS")
    ux = _clean_zero(sx / n_scaled)
    uy = _clean_zero(sy / n_scaled)
    uz = _clean_zero(sz / n_scaled)
    length = scale * n_scaled
    if not (_math_isfinite(ux) and _math_isfinite(uy) and _math_isfinite(uz) and _math_isfinite(length)):
        raise GuideExportPackageError(f"{label}: NON_FINITE_SLEEVE_AXIS_NORM")
    return (ux, uy, uz), length


def _orthonormal_basis(u_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = _np_array([1.0, 0.0, 0.0], dtype=_NP_FLOAT64)
    if abs(float(_np_dot(u_vec, ref))) > 0.9:
        ref = _np_array([0.0, 1.0, 0.0], dtype=_NP_FLOAT64)
    e1 = ref - float(_np_dot(ref, u_vec)) * u_vec
    e1 = e1 / _math_hypot(float(e1[0]), float(e1[1]), float(e1[2]))
    e2 = _np_cross(u_vec, e1)
    e2 = e2 / _math_hypot(float(e2[0]), float(e2[1]), float(e2[2]))
    return e1, e2


# =============================================================================
# Strict array coercion (rejects bool, uint64 / >u8, subclasses, NaN/Inf, 10**400)
# =============================================================================
def _materialize_real_nested(obj: object, label: str, *, depth: int, counter: List[int]) -> Any:
    counter[0] += 1
    if counter[0] > _MAX_CONTAINER_NODES or depth > _MAX_CONTAINER_DEPTH:
        raise GuideExportPackageError(f"{label}: CONTAINER_LIMIT_EXCEEDED")
    if isinstance(obj, (str, bytes, bytearray, _AbcMapping, set, frozenset)) or obj is None:
        raise GuideExportPackageError(f"{label}: INVALID_CONTAINER_TYPE")
    vtype = type(obj)
    if vtype is bool or vtype is _NP_BOOL:
        raise GuideExportPackageError(f"{label}: BOOL_NOT_ALLOWED")
    if vtype in (int, float) or vtype in _ALLOWED_NUMPY_SCALAR_TYPES:
        return _coerce_float(obj, label, max_abs=_MAX_MESH_COORD_MM)
    if isinstance(obj, _NP_NDARRAY):
        if vtype is not _NP_NDARRAY:
            raise GuideExportPackageError(f"{label}: NDARRAY_SUBCLASS_REJECTED")
        if (
            obj.dtype == _NP_DTYPE_BOOL
            or _is_forbidden_uint64_dtype(obj.dtype)
            or _np_iscomplexobj(obj)
            or obj.dtype.kind not in "fiu"
        ):
            raise GuideExportPackageError(f"{label}: INVALID_ARRAY_DTYPE")
        counter[0] += int(obj.size)
        if counter[0] > _MAX_CONTAINER_NODES:
            raise GuideExportPackageError(f"{label}: CONTAINER_LIMIT_EXCEEDED")
        arr = obj.astype(_NP_FLOAT64, copy=True)
        if not _np_all(_np_isfinite(arr)) or (arr.size > 0 and float(_np_max(_np_abs(arr))) > _MAX_MESH_COORD_MM):
            raise GuideExportPackageError(f"{label}: NON_FINITE_OR_OUT_OF_BOUNDS")
        return arr.tolist()
    if vtype in (list, tuple):
        return [_materialize_real_nested(it, label, depth=depth + 1, counter=counter) for it in obj]
    raise GuideExportPackageError(f"{label}: UNSUPPORTED_CONTAINER_OR_SCALAR")


def _materialize_int_nested(obj: object, label: str, *, depth: int, counter: List[int]) -> Any:
    counter[0] += 1
    if counter[0] > _MAX_CONTAINER_NODES or depth > _MAX_CONTAINER_DEPTH:
        raise GuideExportPackageError(f"{label}: CONTAINER_LIMIT_EXCEEDED")
    if isinstance(obj, (str, bytes, bytearray, _AbcMapping, set, frozenset)) or obj is None:
        raise GuideExportPackageError(f"{label}: INVALID_CONTAINER_TYPE")
    vtype = type(obj)
    if vtype is bool or vtype is _NP_BOOL:
        raise GuideExportPackageError(f"{label}: BOOL_NOT_ALLOWED")
    if vtype is int or vtype in _ALLOWED_INT_SCALAR_TYPES:
        return _coerce_int(obj, label, min_val=0, max_val=_MAX_VERTICES)
    if isinstance(obj, _NP_NDARRAY):
        if vtype is not _NP_NDARRAY:
            raise GuideExportPackageError(f"{label}: NDARRAY_SUBCLASS_REJECTED")
        if obj.dtype == _NP_DTYPE_BOOL or _is_forbidden_uint64_dtype(obj.dtype) or obj.dtype.kind not in "iu":
            raise GuideExportPackageError(f"{label}: INVALID_INDEX_DTYPE")
        counter[0] += int(obj.size)
        if counter[0] > _MAX_CONTAINER_NODES:
            raise GuideExportPackageError(f"{label}: CONTAINER_LIMIT_EXCEEDED")
        return obj.astype(_NP_INT64, copy=True).tolist()
    if vtype in (list, tuple):
        return [_materialize_int_nested(it, label, depth=depth + 1, counter=counter) for it in obj]
    raise GuideExportPackageError(f"{label}: UNSUPPORTED_INDEX_CONTAINER_OR_SCALAR")


def _coerce_vertices_n3(vertices: object, label: str = "guide_vertices_lps") -> np.ndarray:
    if type(vertices) is _NP_NDARRAY:
        if (
            vertices.dtype == _NP_DTYPE_BOOL
            or _is_forbidden_uint64_dtype(vertices.dtype)
            or _np_iscomplexobj(vertices)
            or vertices.dtype.kind not in "fiu"
        ):
            raise GuideExportPackageError(f"{label}: INVALID_ARRAY_DTYPE")
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 4 or vertices.shape[0] > _MAX_VERTICES:
            raise GuideExportPackageError(f"{label}: INVALID_VERTICES_SHAPE")
        arr = vertices.astype(_NP_FLOAT64, copy=True)
    else:
        raw = _materialize_real_nested(vertices, label, depth=0, counter=[0])
        try:
            arr = _np_asarray(raw, dtype=_NP_FLOAT64)
        except (TypeError, ValueError):
            raise GuideExportPackageError(f"{label}: RAGGED_OR_INVALID_VERTICES") from None
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 4 or arr.shape[0] > _MAX_VERTICES:
            raise GuideExportPackageError(f"{label}: INVALID_VERTICES_SHAPE")
    if not _np_all(_np_isfinite(arr)) or float(_np_max(_np_abs(arr))) > _MAX_MESH_COORD_MM:
        raise GuideExportPackageError(f"{label}: NON_FINITE_OR_OUT_OF_BOUNDS")
    arr = _np_where(arr == 0.0, 0.0, arr)
    return arr


def _coerce_faces_m3(faces: object, n_verts: int, label: str = "guide_faces") -> np.ndarray:
    if type(faces) is _NP_NDARRAY:
        if faces.dtype == _NP_DTYPE_BOOL or _is_forbidden_uint64_dtype(faces.dtype) or faces.dtype.kind not in "iu":
            raise GuideExportPackageError(f"{label}: INVALID_INDEX_DTYPE")
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] < 4 or faces.shape[0] > _MAX_FACES:
            raise GuideExportPackageError(f"{label}: INVALID_FACES_SHAPE")
        arr = faces.astype(_NP_INT64, copy=True)
    else:
        raw = _materialize_int_nested(faces, label, depth=0, counter=[0])
        try:
            arr = _np_asarray(raw, dtype=_NP_INT64)
        except (TypeError, ValueError):
            raise GuideExportPackageError(f"{label}: RAGGED_OR_INVALID_FACES") from None
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 4 or arr.shape[0] > _MAX_FACES:
            raise GuideExportPackageError(f"{label}: INVALID_FACES_SHAPE")
    if int(arr.min()) < 0 or int(arr.max()) >= n_verts:
        raise GuideExportPackageError(f"{label}: FACE_INDEX_OUT_OF_RANGE")
    return arr


# =============================================================================
# Frozen self-verifying dataclasses (zero hardcoded clinical defaults)
# =============================================================================
@dataclass(frozen=True)
class EmbossedGuideLabelSpec:
    """Specification for the physical embossed case-tag text on the surgical guide."""

    label_text: str
    character_height_mm: float
    relief_depth_mm: float
    stroke_width_mm: float

    def __post_init__(self) -> None:
        if type(self) is not EmbossedGuideLabelSpec:
            raise GuideExportPackageError("embossed_label: SUBCLASS_REJECTED")
        clean_text = _guard_id(self.label_text, "embossed_label.label_text")
        ch = _coerce_float(
            self.character_height_mm,
            "embossed_label.character_height_mm",
            allow_zero=False,
            allow_negative=False,
            max_abs=_MAX_THRESHOLD_MAG,
        )
        rd = _coerce_float(
            self.relief_depth_mm,
            "embossed_label.relief_depth_mm",
            allow_zero=False,
            allow_negative=False,
            max_abs=_MAX_THRESHOLD_MAG,
        )
        sw = _coerce_float(
            self.stroke_width_mm,
            "embossed_label.stroke_width_mm",
            allow_zero=False,
            allow_negative=False,
            max_abs=_MAX_THRESHOLD_MAG,
        )
        object.__setattr__(self, "label_text", clean_text)
        object.__setattr__(self, "character_height_mm", ch)
        object.__setattr__(self, "relief_depth_mm", rd)
        object.__setattr__(self, "stroke_width_mm", sw)
        _validate_label_impl(self)

    def validate(self) -> Dict[str, Any]:
        return _validate_label_impl(self)


def _validate_label_impl(inst: object) -> Dict[str, Any]:
    try:
        snap = _validate_strict_dataclass_dict(
            inst,
            _LABEL_FIELDS,
            label="embossed_label",
            expected_type=EmbossedGuideLabelSpec,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageError(str(exc)) from None
    clean_text = _guard_id(snap["label_text"], "embossed_label.label_text")
    ch = _req_float(snap["character_height_mm"], "embossed_label.character_height_mm")
    rd = _req_float(snap["relief_depth_mm"], "embossed_label.relief_depth_mm")
    sw = _req_float(snap["stroke_width_mm"], "embossed_label.stroke_width_mm")
    if ch <= 0.0 or rd <= 0.0 or sw <= 0.0 or max(ch, rd, sw) > _MAX_THRESHOLD_MAG:
        raise GuideExportPackageError("embossed_label: OUT_OF_RANGE")
    return {
        "label_text": clean_text,
        "character_height_mm": ch,
        "relief_depth_mm": rd,
        "stroke_width_mm": sw,
    }


@dataclass(frozen=True)
class GuideSleeveBomEntry:
    """Single Bill-of-Materials sleeve entry paired with its target coaxial bore in CBCT_LPS (mm)."""

    site_id: str
    catalog_ref: str
    entry_lps: Tuple[float, float, float]
    exit_lps: Tuple[float, float, float]
    expected_bore_radius_mm: float
    sleeve_height_mm: float

    def __post_init__(self) -> None:
        if type(self) is not GuideSleeveBomEntry:
            raise GuideExportPackageError("sleeve_bom_entry: SUBCLASS_REJECTED")
        sid = _guard_id(self.site_id, "sleeve_bom.site_id")
        cref = _guard_id(self.catalog_ref, "sleeve_bom.catalog_ref")
        en = _coerce_vec3(self.entry_lps, "sleeve_bom.entry_lps")
        ex = _coerce_vec3(self.exit_lps, "sleeve_bom.exit_lps")
        _scaled_delta_unit_and_length(en, ex, "sleeve_bom.axis")
        rad = _coerce_float(
            self.expected_bore_radius_mm,
            "sleeve_bom.expected_bore_radius_mm",
            allow_zero=False,
            allow_negative=False,
            max_abs=_MAX_THRESHOLD_MAG,
        )
        ht = _coerce_float(
            self.sleeve_height_mm,
            "sleeve_bom.sleeve_height_mm",
            allow_zero=False,
            allow_negative=False,
            max_abs=_MAX_THRESHOLD_MAG,
        )
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "catalog_ref", cref)
        object.__setattr__(self, "entry_lps", en)
        object.__setattr__(self, "exit_lps", ex)
        object.__setattr__(self, "expected_bore_radius_mm", rad)
        object.__setattr__(self, "sleeve_height_mm", ht)
        _validate_bom_entry_impl(self)

    def validate(self) -> Dict[str, Any]:
        return _validate_bom_entry_impl(self)


def _validate_bom_entry_impl(inst: object) -> Dict[str, Any]:
    try:
        snap = _validate_strict_dataclass_dict(
            inst,
            _BOM_FIELDS,
            label="sleeve_bom_entry",
            expected_type=GuideSleeveBomEntry,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageError(str(exc)) from None
    sid = _guard_id(snap["site_id"], "sleeve_bom.site_id")
    cref = _guard_id(snap["catalog_ref"], "sleeve_bom.catalog_ref")
    en = _req_vec3_exact(snap["entry_lps"], "sleeve_bom.entry_lps")
    ex = _req_vec3_exact(snap["exit_lps"], "sleeve_bom.exit_lps")
    _scaled_delta_unit_and_length(en, ex, "sleeve_bom.axis")
    rad = _req_float(snap["expected_bore_radius_mm"], "sleeve_bom.expected_bore_radius_mm")
    ht = _req_float(snap["sleeve_height_mm"], "sleeve_bom.sleeve_height_mm")
    if rad <= 0.0 or ht <= 0.0 or max(rad, ht) > _MAX_THRESHOLD_MAG:
        raise GuideExportPackageError("sleeve_bom_entry: OUT_OF_RANGE")
    return {
        "site_id": sid,
        "catalog_ref": cref,
        "entry_lps": en,
        "exit_lps": ex,
        "expected_bore_radius_mm": rad,
        "sleeve_height_mm": ht,
    }


def sleeve_axis_unit_and_length(entry: GuideSleeveBomEntry) -> Tuple[Tuple[float, float, float], float]:
    """Return scale-guarded unit bore axis and segment length from ``entry_lps`` to ``exit_lps``."""
    snap = _validate_bom_entry_impl(entry)
    return _scaled_delta_unit_and_length(snap["entry_lps"], snap["exit_lps"], "sleeve_bom.axis")


@dataclass(frozen=True)
class GuideExportPackageThresholds:
    """Caller-supplied manufacturing acceptance thresholds (zero clinical/vendor defaults)."""

    min_mesh_volume_mm3: float
    max_mesh_volume_mm3: float
    max_bbox_extent_mm: float
    min_emboss_char_height_mm: float
    min_emboss_relief_depth_mm: float
    max_emboss_relief_depth_mm: float
    min_emboss_stroke_width_mm: float
    max_bore_radius_error_mm: float
    min_bom_sleeve_count: int

    def __post_init__(self) -> None:
        if type(self) is not GuideExportPackageThresholds:
            raise GuideExportPackageError("thresholds: SUBCLASS_REJECTED")
        min_v = _coerce_float(
            self.min_mesh_volume_mm3, "thresholds.min_mesh_volume_mm3",
            allow_zero=False, allow_negative=False, max_abs=_MAX_THRESHOLD_MAG,
        )
        max_v = _coerce_float(
            self.max_mesh_volume_mm3, "thresholds.max_mesh_volume_mm3",
            allow_zero=False, allow_negative=False, max_abs=_MAX_THRESHOLD_MAG,
        )
        max_ext = _coerce_float(
            self.max_bbox_extent_mm, "thresholds.max_bbox_extent_mm",
            allow_zero=False, allow_negative=False, max_abs=_MAX_THRESHOLD_MAG,
        )
        min_ch = _coerce_float(
            self.min_emboss_char_height_mm, "thresholds.min_emboss_char_height_mm",
            allow_zero=False, allow_negative=False, max_abs=_MAX_THRESHOLD_MAG,
        )
        min_rd = _coerce_float(
            self.min_emboss_relief_depth_mm, "thresholds.min_emboss_relief_depth_mm",
            allow_zero=False, allow_negative=False, max_abs=_MAX_THRESHOLD_MAG,
        )
        max_rd = _coerce_float(
            self.max_emboss_relief_depth_mm, "thresholds.max_emboss_relief_depth_mm",
            allow_zero=False, allow_negative=False, max_abs=_MAX_THRESHOLD_MAG,
        )
        min_sw = _coerce_float(
            self.min_emboss_stroke_width_mm, "thresholds.min_emboss_stroke_width_mm",
            allow_zero=False, allow_negative=False, max_abs=_MAX_THRESHOLD_MAG,
        )
        max_br = _coerce_float(
            self.max_bore_radius_error_mm, "thresholds.max_bore_radius_error_mm",
            allow_zero=True, allow_negative=False, max_abs=_MAX_THRESHOLD_MAG,
        )
        min_cnt = _coerce_int(
            self.min_bom_sleeve_count, "thresholds.min_bom_sleeve_count",
            min_val=0, max_val=_MAX_BOM_SLEEVES,
        )
        object.__setattr__(self, "min_mesh_volume_mm3", min_v)
        object.__setattr__(self, "max_mesh_volume_mm3", max_v)
        object.__setattr__(self, "max_bbox_extent_mm", max_ext)
        object.__setattr__(self, "min_emboss_char_height_mm", min_ch)
        object.__setattr__(self, "min_emboss_relief_depth_mm", min_rd)
        object.__setattr__(self, "max_emboss_relief_depth_mm", max_rd)
        object.__setattr__(self, "min_emboss_stroke_width_mm", min_sw)
        object.__setattr__(self, "max_bore_radius_error_mm", max_br)
        object.__setattr__(self, "min_bom_sleeve_count", min_cnt)
        _validate_thresholds_impl(self)

    def validate(self) -> Dict[str, Any]:
        return _validate_thresholds_impl(self)


def _validate_thresholds_impl(inst: object) -> Dict[str, Any]:
    try:
        snap = _validate_strict_dataclass_dict(
            inst,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=GuideExportPackageThresholds,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageError(str(exc)) from None
    min_v = _req_float(snap["min_mesh_volume_mm3"], "thresholds.min_mesh_volume_mm3")
    max_v = _req_float(snap["max_mesh_volume_mm3"], "thresholds.max_mesh_volume_mm3")
    max_ext = _req_float(snap["max_bbox_extent_mm"], "thresholds.max_bbox_extent_mm")
    min_ch = _req_float(snap["min_emboss_char_height_mm"], "thresholds.min_emboss_char_height_mm")
    min_rd = _req_float(snap["min_emboss_relief_depth_mm"], "thresholds.min_emboss_relief_depth_mm")
    max_rd = _req_float(snap["max_emboss_relief_depth_mm"], "thresholds.max_emboss_relief_depth_mm")
    min_sw = _req_float(snap["min_emboss_stroke_width_mm"], "thresholds.min_emboss_stroke_width_mm")
    max_br = _req_float(snap["max_bore_radius_error_mm"], "thresholds.max_bore_radius_error_mm")
    min_cnt = _req_int(snap["min_bom_sleeve_count"], "thresholds.min_bom_sleeve_count")
    if (
        min_v <= 0.0
        or max_v < min_v
        or max_ext <= 0.0
        or min_ch <= 0.0
        or min_rd <= 0.0
        or max_rd < min_rd
        or min_sw <= 0.0
        or max_br < 0.0
        or not (0 <= min_cnt <= _MAX_BOM_SLEEVES)
        or max(min_v, max_v, max_ext, min_ch, min_rd, max_rd, min_sw, max_br) > _MAX_THRESHOLD_MAG
    ):
        raise GuideExportPackageError("thresholds: INVALID_RANGE")
    return {
        "min_mesh_volume_mm3": min_v,
        "max_mesh_volume_mm3": max_v,
        "max_bbox_extent_mm": max_ext,
        "min_emboss_char_height_mm": min_ch,
        "min_emboss_relief_depth_mm": min_rd,
        "max_emboss_relief_depth_mm": max_rd,
        "min_emboss_stroke_width_mm": min_sw,
        "max_bore_radius_error_mm": max_br,
        "min_bom_sleeve_count": min_cnt,
    }


@dataclass(frozen=True)
class SleeveBoreMatchResult:
    """Measured coaxial sleeve-bore clearance & radius match for one BOM entry."""

    site_id: str
    catalog_ref: str
    expected_bore_radius_mm: float
    measured_bore_min_radius_mm: Optional[float]
    measured_bore_max_radius_mm: Optional[float]
    measured_bore_median_radius_mm: Optional[float]
    bore_radius_error_mm: Optional[float]
    bore_open_and_unobstructed: bool
    bore_radius_within_tolerance: bool
    n_bore_wall_samples: int

    def __post_init__(self) -> None:
        _validate_sleeve_match_impl(self)

    def validate(self) -> Dict[str, Any]:
        return _validate_sleeve_match_impl(self)


def _validate_sleeve_match_impl(inst: object) -> Dict[str, Any]:
    try:
        snap = _validate_strict_dataclass_dict(
            inst,
            _SLEEVE_MEAS_FIELDS,
            label="per_sleeve_entry",
            expected_type=SleeveBoreMatchResult,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageError(str(exc)) from None
    sid = _guard_id(snap["site_id"], "per_sleeve.site_id")
    cref = _guard_id(snap["catalog_ref"], "per_sleeve.catalog_ref")
    exp_r = _req_float(snap["expected_bore_radius_mm"], "per_sleeve.expected_bore_radius_mm")
    if exp_r <= 0.0:
        raise GuideExportPackageError("per_sleeve.expected_bore_radius_mm: MUST_BE_POSITIVE")
    is_open = _req_bool(snap["bore_open_and_unobstructed"], "per_sleeve.bore_open_and_unobstructed")
    in_tol = _req_bool(snap["bore_radius_within_tolerance"], "per_sleeve.bore_radius_within_tolerance")
    n_samp = _req_int(snap["n_bore_wall_samples"], "per_sleeve.n_bore_wall_samples")
    if n_samp < 0 or n_samp > _MAX_FACES:
        raise GuideExportPackageError("per_sleeve.n_bore_wall_samples: OUT_OF_RANGE")

    r_min = snap["measured_bore_min_radius_mm"]
    r_max = snap["measured_bore_max_radius_mm"]
    r_med = snap["measured_bore_median_radius_mm"]
    r_err = snap["bore_radius_error_mm"]

    if not is_open:
        if r_min is not None or r_max is not None or r_med is not None or r_err is not None:
            raise GuideExportPackageError("per_sleeve: OBSTRUCTED_MUST_HAVE_NONE_RADII")
        if in_tol or n_samp != 0:
            raise GuideExportPackageError("per_sleeve: OBSTRUCTED_INCONSISTENT_FLAGS")
        return {
            "site_id": sid,
            "catalog_ref": cref,
            "expected_bore_radius_mm": exp_r,
            "measured_bore_min_radius_mm": None,
            "measured_bore_max_radius_mm": None,
            "measured_bore_median_radius_mm": None,
            "bore_radius_error_mm": None,
            "bore_open_and_unobstructed": False,
            "bore_radius_within_tolerance": False,
            "n_bore_wall_samples": 0,
        }

    r_min_f = _req_float(r_min, "per_sleeve.measured_bore_min_radius_mm")
    r_max_f = _req_float(r_max, "per_sleeve.measured_bore_max_radius_mm")
    r_med_f = _req_float(r_med, "per_sleeve.measured_bore_median_radius_mm")
    r_err_f = _req_float(r_err, "per_sleeve.bore_radius_error_mm")
    if r_min_f <= 0.0 or r_max_f < r_min_f - 1e-12 or not (r_min_f - 1e-12 <= r_med_f <= r_max_f + 1e-12):
        raise GuideExportPackageError("per_sleeve: INCONSISTENT_RADIUS_BOUNDS")
    exp_err = max(abs(r_min_f - exp_r), abs(r_max_f - exp_r))
    if abs(r_err_f - exp_err) > 1e-9 * max(1.0, exp_r, r_max_f) or n_samp < 3:
        raise GuideExportPackageError("per_sleeve: BORE_RADIUS_ERROR_MISMATCH")
    return {
        "site_id": sid,
        "catalog_ref": cref,
        "expected_bore_radius_mm": exp_r,
        "measured_bore_min_radius_mm": r_min_f,
        "measured_bore_max_radius_mm": r_max_f,
        "measured_bore_median_radius_mm": r_med_f,
        "bore_radius_error_mm": r_err_f,
        "bore_open_and_unobstructed": True,
        "bore_radius_within_tolerance": in_tol,
        "n_bore_wall_samples": n_samp,
    }


def _canonical_json_encode(obj: Any, _depth: int = 0) -> str:
    """Pure-Python canonical JSON encoder bound at import time.

    Bit-for-bit equivalent to ``json.dumps(obj, sort_keys=True, separators=(",", ":"),
    allow_nan=False, ensure_ascii=False)`` while bypassing mutable ``json`` /
    ``json.JSONEncoder`` / ``json._default_encoder`` methods entirely.
    """
    if _depth > 32:
        raise ValueError("JSON_MAX_DEPTH_EXCEEDED")
    if obj is None:
        return "null"
    t = type(obj)
    if t is bool:
        return "true" if obj else "false"
    if t is int:
        return _int_str(obj)
    if t is float:
        if not _math_isfinite(obj):
            raise ValueError("JSON_NON_FINITE_FLOAT")
        return _float_repr(obj)
    if t is str:
        return '"' + _str_translate(obj, _JSON_STR_TRANS) + '"'
    if t is list or t is tuple:
        return "[" + _str_join_comma(_canonical_json_encode(it, _depth + 1) for it in obj) + "]"
    if t is dict:
        items = list(_dict_items(obj))
        for k, _ in items:
            if type(k) is not str:
                raise ValueError("JSON_NON_STR_KEY")
        items = _sorted(items, key=_itemgetter0)
        return (
            "{"
            + _str_join_comma(
                '"' + _str_translate(k, _JSON_STR_TRANS) + '":' + _canonical_json_encode(v, _depth + 1)
                for k, v in items
            )
            + "}"
        )
    raise ValueError("JSON_UNSUPPORTED_TYPE")


def _compute_manifest_sha256_impl(manifest_core: Dict[str, Any]) -> str:
    encoded = _str_encode(_canonical_json_encode(manifest_core), "utf-8")
    return _sha256(encoded).hexdigest()


_canon_manifest_sha256 = _compute_manifest_sha256_impl


def _compute_manifest_sha256(manifest_core: Dict[str, Any]) -> str:
    return _canon_manifest_sha256(manifest_core)


def _seg_penetrates_cylinder(
    en_a: Tuple[float, float, float],
    ex_a: Tuple[float, float, float],
    r_a: float,
    en_b: Tuple[float, float, float],
    ex_b: Tuple[float, float, float],
) -> bool:
    """Return True if segment [en_b, ex_b] enters finite cylinder (en_a -> ex_a, radius r_a)."""
    if r_a <= 0.0 or not _math_isfinite(r_a):
        return False
    u_t, seg_len_a = _scaled_delta_unit_and_length(en_a, ex_a, "bore_overlap.axis")
    ux, uy, uz = u_t
    d0x = en_b[0] - en_a[0]
    d0y = en_b[1] - en_a[1]
    d0z = en_b[2] - en_a[2]
    dbx = ex_b[0] - en_b[0]
    dby = ex_b[1] - en_b[1]
    dbz = ex_b[2] - en_b[2]
    if not (
        _math_isfinite(d0x)
        and _math_isfinite(d0y)
        and _math_isfinite(d0z)
        and _math_isfinite(dbx)
        and _math_isfinite(dby)
        and _math_isfinite(dbz)
    ):
        return False
    z0 = d0x * ux + d0y * uy + d0z * uz
    dz = dbx * ux + dby * uy + dbz * uz
    if not (_math_isfinite(z0) and _math_isfinite(dz)):
        return False
    eps_z = 1e-6 * max(1.0, seg_len_a)
    if abs(dz) <= 1e-15:
        if z0 < -eps_z or z0 > seg_len_a + eps_z:
            return False
        s_lo, s_hi = 0.0, 1.0
    else:
        sa = (-eps_z - z0) / dz
        sb = (seg_len_a + eps_z - z0) / dz
        s_lo = max(0.0, min(sa, sb))
        s_hi = min(1.0, max(sa, sb))
        if s_lo > s_hi:
            return False
    q0x = d0x - z0 * ux
    q0y = d0y - z0 * uy
    q0z = d0z - z0 * uz
    qdx = dbx - dz * ux
    qdy = dby - dz * uy
    qdz = dbz - dz * uz
    qd_scale = max(abs(qdx), abs(qdy), abs(qdz))
    if not _math_isfinite(qd_scale) or qd_scale <= 1e-12 * max(1.0, seg_len_a, r_a):
        s_star = s_lo
    else:
        sx, sy, sz = qdx / qd_scale, qdy / qd_scale, qdz / qd_scale
        qd2_s = sx * sx + sy * sy + sz * sz
        num_s = -(q0x * sx + q0y * sy + q0z * sz) / qd_scale
        if not (_math_isfinite(qd2_s) and qd2_s > 0.0 and _math_isfinite(num_s)):
            s_star = s_lo
        else:
            s_star = max(s_lo, min(s_hi, num_s / qd2_s))
    rx = q0x + s_star * qdx
    ry = q0y + s_star * qdy
    rz = q0z + s_star * qdz
    if not (_math_isfinite(rx) and _math_isfinite(ry) and _math_isfinite(rz)):
        return False
    r_dist = _math_hypot(rx, ry, rz)
    return r_dist < r_a - 1e-9 * max(1.0, r_a)


def _line_traverses_cylinder(
    en_a: Tuple[float, float, float],
    ex_a: Tuple[float, float, float],
    r_a: float,
    en_b: Tuple[float, float, float],
    ex_b: Tuple[float, float, float],
) -> bool:
    """Return True if infinite axis line of B passes strictly inside open cylinder A across [0, len_a]."""
    if r_a <= 0.0 or not _math_isfinite(r_a):
        return False
    u_a, seg_len_a = _scaled_delta_unit_and_length(en_a, ex_a, "bore_overlap.axis")
    u_b, _ = _scaled_delta_unit_and_length(en_b, ex_b, "bore_overlap.axis")
    ux, uy, uz = u_a
    vx, vy, vz = u_b
    dot_ab = ux * vx + uy * vy + uz * vz
    if not _math_isfinite(dot_ab) or abs(dot_ab) <= 1e-6:
        return False
    d0x = en_b[0] - en_a[0]
    d0y = en_b[1] - en_a[1]
    d0z = en_b[2] - en_a[2]
    if not (_math_isfinite(d0x) and _math_isfinite(d0y) and _math_isfinite(d0z)):
        return False
    z0 = d0x * ux + d0y * uy + d0z * uz
    if not _math_isfinite(z0):
        return False
    t0 = -z0 / dot_ab
    t1 = (seg_len_a - z0) / dot_ab
    if not (_math_isfinite(t0) and _math_isfinite(t1)):
        return False
    p0x = d0x + t0 * vx
    p0y = d0y + t0 * vy
    p0z = d0z + t0 * vz
    p1x = d0x + t1 * vx - seg_len_a * ux
    p1y = d0y + t1 * vy - seg_len_a * uy
    p1z = d0z + t1 * vz - seg_len_a * uz
    if not (
        _math_isfinite(p0x)
        and _math_isfinite(p0y)
        and _math_isfinite(p0z)
        and _math_isfinite(p1x)
        and _math_isfinite(p1y)
        and _math_isfinite(p1z)
    ):
        return False
    a0 = p0x * ux + p0y * uy + p0z * uz
    a1 = p1x * ux + p1y * uy + p1z * uz
    if not (_math_isfinite(a0) and _math_isfinite(a1)):
        return False
    q0x, q0y, q0z = p0x - a0 * ux, p0y - a0 * uy, p0z - a0 * uz
    q1x, q1y, q1z = p1x - a1 * ux, p1y - a1 * uy, p1z - a1 * uz
    if not (
        _math_isfinite(q0x)
        and _math_isfinite(q0y)
        and _math_isfinite(q0z)
        and _math_isfinite(q1x)
        and _math_isfinite(q1y)
        and _math_isfinite(q1z)
    ):
        return False
    r0 = _math_hypot(q0x, q0y, q0z)
    r1 = _math_hypot(q1x, q1y, q1z)
    r_lim = r_a - 1e-9 * max(1.0, r_a)
    return _math_isfinite(r0) and _math_isfinite(r1) and (r0 < r_lim) and (r1 < r_lim)


def _bore_axes_cylinders_overlap(
    en_a: Tuple[float, float, float],
    ex_a: Tuple[float, float, float],
    r_a: float,
    en_b: Tuple[float, float, float],
    ex_b: Tuple[float, float, float],
    r_b: float,
) -> bool:
    """Return True if either bore axis penetrates or coaxially traverses the other's open cylinder (SE(3) invariant)."""
    return (
        _seg_penetrates_cylinder(en_a, ex_a, r_a, en_b, ex_b)
        or _seg_penetrates_cylinder(en_b, ex_b, r_b, en_a, ex_a)
        or _line_traverses_cylinder(en_a, ex_a, r_a, en_b, ex_b)
        or _line_traverses_cylinder(en_b, ex_b, r_b, en_a, ex_a)
    )


def _build_manifest_core_dict(
    *,
    case_id: str,
    label_dict: Dict[str, Any],
    bom_dicts: List[Dict[str, Any]],
    th_dict: Dict[str, Any],
    per_sleeve_dicts: List[Dict[str, Any]],
    n_vertices_raw: int,
    n_vertices_welded: int,
    n_faces: int,
    is_watertight_manifold: bool,
    n_self_intersections: int,
    stl_float32_collapsed_faces: int,
    stl_float32_normal_flips: int,
    stl_float32_volume_sign_flipped: bool,
    stl_float32_safe: bool,
    mesh_volume_mm3: float,
    max_extent_mm: float,
    n_bom_sleeves: int,
    n_open_matched_sleeves: int,
    max_bore_radius_error_mm: Optional[float],
    mesh_sha256: str,
    status: str,
    passed: bool,
    failure_reasons: Tuple[str, ...],
) -> Dict[str, Any]:
    return {
        "schema": "implantvn.guide_export_package_qc.v1",
        "frame": "CBCT_LPS",
        "units": "mm",
        "case_id": case_id,
        "embossed_label": label_dict,
        "sleeve_bom": [
            {
                "site_id": b["site_id"],
                "catalog_ref": b["catalog_ref"],
                "entry_lps": list(b["entry_lps"]),
                "exit_lps": list(b["exit_lps"]),
                "expected_bore_radius_mm": b["expected_bore_radius_mm"],
                "sleeve_height_mm": b["sleeve_height_mm"],
            }
            for b in bom_dicts
        ],
        "thresholds": th_dict,
        "per_sleeve": per_sleeve_dicts,
        "n_vertices_raw": n_vertices_raw,
        "n_vertices_welded": n_vertices_welded,
        "n_faces": n_faces,
        "is_watertight_manifold": is_watertight_manifold,
        "n_self_intersections": n_self_intersections,
        "stl_float32_collapsed_faces": stl_float32_collapsed_faces,
        "stl_float32_normal_flips": stl_float32_normal_flips,
        "stl_float32_volume_sign_flipped": stl_float32_volume_sign_flipped,
        "stl_float32_safe": stl_float32_safe,
        "mesh_volume_mm3": mesh_volume_mm3,
        "max_extent_mm": max_extent_mm,
        "n_bom_sleeves": n_bom_sleeves,
        "n_open_matched_sleeves": n_open_matched_sleeves,
        "max_bore_radius_error_mm": max_bore_radius_error_mm,
        "mesh_sha256": mesh_sha256,
        "status": status,
        "passed": passed,
        "failure_reasons": list(failure_reasons),
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "printer_calibration_verified": False,
        "phi_free": True,
        "not_for_clinical_use": True,
    }


def _evaluate_verdict(
    *,
    is_watertight_manifold: bool,
    n_self_intersections: int,
    stl_float32_safe: bool,
    mesh_volume_mm3: float,
    max_extent_mm: float,
    n_bom_sleeves: int,
    per_sleeve_dicts: List[Dict[str, Any]],
    label_dict: Dict[str, Any],
    th_dict: Dict[str, Any],
) -> Tuple[Tuple[str, ...], bool, str]:
    reasons: List[str] = []
    if (not is_watertight_manifold) or n_self_intersections > 0:
        reasons.append("MESH_TOPOLOGY_INVALID")
    if not stl_float32_safe:
        reasons.append("STL_FLOAT32_QUANTIZATION_DEGRADATION")

    min_v = th_dict["min_mesh_volume_mm3"]
    max_v = th_dict["max_mesh_volume_mm3"]
    if mesh_volume_mm3 < min_v - _btol(min_v) or mesh_volume_mm3 > max_v + _btol(max_v):
        reasons.append("MESH_VOLUME_OUT_OF_RANGE")

    max_ext_thr = th_dict["max_bbox_extent_mm"]
    if max_extent_mm > max_ext_thr + _btol(max_ext_thr):
        reasons.append("BOUNDING_BOX_EXCEEDED")

    if n_bom_sleeves < th_dict["min_bom_sleeve_count"]:
        reasons.append("INSUFFICIENT_BOM_SLEEVES")

    if any(not row["bore_open_and_unobstructed"] for row in per_sleeve_dicts):
        reasons.append("SLEEVE_BORE_MISSING_OR_OBSTRUCTED")

    max_br_thr = th_dict["max_bore_radius_error_mm"]
    if any(
        row["bore_open_and_unobstructed"]
        and row["bore_radius_error_mm"] is not None
        and row["bore_radius_error_mm"] > max_br_thr + _btol(max_br_thr)
        for row in per_sleeve_dicts
    ):
        reasons.append("SLEEVE_BORE_RADIUS_MISMATCH")

    min_ch = th_dict["min_emboss_char_height_mm"]
    if label_dict["character_height_mm"] < min_ch - _btol(min_ch):
        reasons.append("EMBOSS_CHARACTER_TOO_SMALL")

    min_rd = th_dict["min_emboss_relief_depth_mm"]
    max_rd = th_dict["max_emboss_relief_depth_mm"]
    rd = label_dict["relief_depth_mm"]
    if rd < min_rd - _btol(min_rd) or rd > max_rd + _btol(max_rd):
        reasons.append("EMBOSS_RELIEF_DEPTH_OUT_OF_RANGE")

    min_sw = th_dict["min_emboss_stroke_width_mm"]
    if label_dict["stroke_width_mm"] < min_sw - _btol(min_sw):
        reasons.append("EMBOSS_STROKE_TOO_THIN")

    r_tuple = tuple(reasons)
    passed = len(r_tuple) == 0
    return r_tuple, passed, ("PASS" if passed else "FAIL")


@dataclass(frozen=True)
class GuideExportPackageQC:
    """Tamper-evident pre-print QC & manifest digest for a surgical guide STL + BOM package."""

    case_id: str
    embossed_label: EmbossedGuideLabelSpec
    sleeve_bom: Tuple[GuideSleeveBomEntry, ...]
    thresholds: GuideExportPackageThresholds
    per_sleeve: Tuple[SleeveBoreMatchResult, ...]
    n_vertices_raw: int
    n_vertices_welded: int
    n_faces: int
    is_watertight_manifold: bool
    n_self_intersections: int
    stl_float32_collapsed_faces: int
    stl_float32_normal_flips: int
    stl_float32_volume_sign_flipped: bool
    stl_float32_safe: bool
    mesh_volume_mm3: float
    max_extent_mm: float
    n_bom_sleeves: int
    n_open_matched_sleeves: int
    max_bore_radius_error_mm: Optional[float]
    mesh_sha256: str
    manifest_sha256: str
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    printer_calibration_verified: bool = False
    phi_free: bool = True
    not_for_clinical_use: bool = True

    def __post_init__(self) -> None:
        _validate_qc_impl(self)

    def validate(self) -> Dict[str, Any]:
        return _validate_qc_impl(self)


def _validate_qc_impl(inst: object) -> Dict[str, Any]:
    try:
        snap = _validate_strict_dataclass_dict(
            inst,
            _QC_FIELDS,
            label="guide_export_package_qc",
            expected_type=GuideExportPackageQC,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageError(str(exc)) from None

    case_id = _guard_id(snap["case_id"], "case_id")
    if type(snap["embossed_label"]) is not EmbossedGuideLabelSpec:
        raise GuideExportPackageError("embossed_label: INVALID_TYPE")
    label_dict = _validate_label_impl(snap["embossed_label"])
    if type(snap["thresholds"]) is not GuideExportPackageThresholds:
        raise GuideExportPackageError("thresholds: INVALID_TYPE")
    th_dict = _validate_thresholds_impl(snap["thresholds"])

    raw_bom = snap["sleeve_bom"]
    if type(raw_bom) is not tuple or len(raw_bom) > _MAX_BOM_SLEEVES:
        raise GuideExportPackageError("sleeve_bom: INVALID_TUPLE")
    bom_dicts: List[Dict[str, Any]] = []
    seen_sids: set = set()
    for entry in raw_bom:
        if type(entry) is not GuideSleeveBomEntry:
            raise GuideExportPackageError("sleeve_bom: INVALID_ENTRY_TYPE")
        bd = _validate_bom_entry_impl(entry)
        dk = _normalize_dedup_key(bd["site_id"])
        if dk in seen_sids:
            raise GuideExportPackageError("sleeve_bom: DUPLICATE_SITE_ID")
        seen_sids.add(dk)
        bom_dicts.append(bd)

    raw_per = snap["per_sleeve"]
    if type(raw_per) is not tuple or len(raw_per) != len(bom_dicts):
        raise GuideExportPackageError("per_sleeve: INVALID_TUPLE_OR_LENGTH_MISMATCH")
    per_dicts: List[Dict[str, Any]] = []
    max_br_thr = th_dict["max_bore_radius_error_mm"]
    for bd, pm in zip(bom_dicts, raw_per):
        if type(pm) is not SleeveBoreMatchResult:
            raise GuideExportPackageError("per_sleeve: INVALID_ENTRY_TYPE")
        pd = _validate_sleeve_match_impl(pm)
        if (
            pd["site_id"] != bd["site_id"]
            or pd["catalog_ref"] != bd["catalog_ref"]
            or pd["expected_bore_radius_mm"] != bd["expected_bore_radius_mm"]
        ):
            raise GuideExportPackageError("per_sleeve: BOM_CROSS_FIELD_MISMATCH")
        if pd["bore_open_and_unobstructed"]:
            exp_in_tol = pd["bore_radius_error_mm"] <= max_br_thr + _btol(max_br_thr)
            if pd["bore_radius_within_tolerance"] is not exp_in_tol:
                raise GuideExportPackageError("per_sleeve: TOLERANCE_FLAG_MISMATCH")
        per_dicts.append(pd)

    # Distinct physical bore sanity check: two open matched bores cannot have one axis piercing the other's bore cylinder.
    open_site_idxs = [idx for idx, row in enumerate(per_dicts) if row["bore_open_and_unobstructed"]]
    for p_i in range(len(open_site_idxs)):
        ia = open_site_idxs[p_i]
        en_a = bom_dicts[ia]["entry_lps"]
        ex_a = bom_dicts[ia]["exit_lps"]
        r_a = float(per_dicts[ia]["measured_bore_min_radius_mm"])
        for p_j in range(p_i + 1, len(open_site_idxs)):
            ib = open_site_idxs[p_j]
            en_b = bom_dicts[ib]["entry_lps"]
            ex_b = bom_dicts[ib]["exit_lps"]
            r_b = float(per_dicts[ib]["measured_bore_min_radius_mm"])
            if _bore_axes_cylinders_overlap(en_a, ex_a, r_a, en_b, ex_b, r_b):
                raise GuideExportPackageError("per_sleeve: DUPLICATE_PHYSICAL_BORE_OVERLAP")

    n_v_raw = _req_int(snap["n_vertices_raw"], "n_vertices_raw")
    n_v_weld = _req_int(snap["n_vertices_welded"], "n_vertices_welded")
    n_f = _req_int(snap["n_faces"], "n_faces")
    if n_v_raw < 4 or n_v_raw > _MAX_VERTICES or n_v_weld < 1 or n_v_weld > n_v_raw or n_f < 4 or n_f > _MAX_FACES:
        raise GuideExportPackageError("mesh_counts: OUT_OF_RANGE")

    is_wt = _req_bool(snap["is_watertight_manifold"], "is_watertight_manifold")
    n_si = _req_int(snap["n_self_intersections"], "n_self_intersections")
    if n_si < 0 or n_si > _MAX_FACES * _MAX_FACES:
        raise GuideExportPackageError("n_self_intersections: OUT_OF_RANGE")

    f32_col = _req_int(snap["stl_float32_collapsed_faces"], "stl_float32_collapsed_faces")
    f32_flp = _req_int(snap["stl_float32_normal_flips"], "stl_float32_normal_flips")
    f32_vfl = _req_bool(snap["stl_float32_volume_sign_flipped"], "stl_float32_volume_sign_flipped")
    f32_ok = _req_bool(snap["stl_float32_safe"], "stl_float32_safe")
    if f32_col < 0 or f32_col > n_f or f32_flp < 0 or f32_flp > n_f:
        raise GuideExportPackageError("stl_float32_counts: OUT_OF_RANGE")
    if f32_ok and ((f32_col > 0) or (f32_flp > 0) or f32_vfl):
        raise GuideExportPackageError("stl_float32_safe: MISMATCH_COUNTS")

    vol = _req_float(snap["mesh_volume_mm3"], "mesh_volume_mm3")
    ext = _req_float(snap["max_extent_mm"], "max_extent_mm")
    if ext < 0.0:
        raise GuideExportPackageError("max_extent_mm: NEGATIVE")
    if is_wt and vol <= 0.0:
        raise GuideExportPackageError("mesh_volume_mm3: WATERTIGHT_MUST_BE_POSITIVE")

    n_bom = _req_int(snap["n_bom_sleeves"], "n_bom_sleeves")
    n_open = _req_int(snap["n_open_matched_sleeves"], "n_open_matched_sleeves")
    if n_bom != len(bom_dicts):
        raise GuideExportPackageError("n_bom_sleeves: COUNT_MISMATCH")
    exp_open = sum(1 for row in per_dicts if row["bore_open_and_unobstructed"] and row["bore_radius_within_tolerance"])
    if n_open != exp_open:
        raise GuideExportPackageError("n_open_matched_sleeves: COUNT_MISMATCH")

    open_errs = [row["bore_radius_error_mm"] for row in per_dicts if row["bore_open_and_unobstructed"]]
    exp_max_err = _clean_zero(float(max(open_errs))) if open_errs else None
    act_max_err = snap["max_bore_radius_error_mm"]
    act_max_err_val: Optional[float]
    if exp_max_err is None:
        if act_max_err is not None:
            raise GuideExportPackageError("max_bore_radius_error_mm: MUST_BE_NONE")
        act_max_err_val = None
    else:
        act_max_err_f = _req_float(act_max_err, "max_bore_radius_error_mm")
        if act_max_err_f != exp_max_err:
            raise GuideExportPackageError("max_bore_radius_error_mm: MISMATCH")
        act_max_err_val = act_max_err_f

    mesh_sha = _req_hex64(snap["mesh_sha256"], "mesh_sha256")
    manifest_sha = _req_hex64(snap["manifest_sha256"], "manifest_sha256")

    status_val = snap["status"]
    passed_val = _req_bool(snap["passed"], "passed")
    if type(status_val) is not str or status_val not in ("PASS", "FAIL"):
        raise GuideExportPackageError("status: INVALID_STATUS")
    try:
        reasons_val = _validate_closed_failure_reasons(
            snap["failure_reasons"],
            GUIDE_EXPORT_FAILURE_REASON_SET,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageError(str(exc)) from None

    exp_reasons, exp_passed, exp_status = _evaluate_verdict(
        is_watertight_manifold=is_wt,
        n_self_intersections=n_si,
        stl_float32_safe=f32_ok,
        mesh_volume_mm3=vol,
        max_extent_mm=ext,
        n_bom_sleeves=n_bom,
        per_sleeve_dicts=per_dicts,
        label_dict=label_dict,
        th_dict=th_dict,
    )
    if reasons_val != exp_reasons or passed_val is not exp_passed or status_val != exp_status:
        raise GuideExportPackageError("verdict: STATUS_OR_FAILURE_REASONS_MISMATCH")

    if (
        type(snap["evidence_tier"]) is not str
        or snap["evidence_tier"] != "ESTIMATED"
        or type(snap["review_mode"]) is not str
        or snap["review_mode"] != "draft_ai"
        or snap["requires_doctor_confirmation"] is not True
        or snap["printer_calibration_verified"] is not False
        or snap["phi_free"] is not True
        or snap["not_for_clinical_use"] is not True
    ):
        raise GuideExportPackageError("safety_labels: TAMPERED")

    core = _build_manifest_core_dict(
        case_id=case_id,
        label_dict=label_dict,
        bom_dicts=bom_dicts,
        th_dict=th_dict,
        per_sleeve_dicts=per_dicts,
        n_vertices_raw=n_v_raw,
        n_vertices_welded=n_v_weld,
        n_faces=n_f,
        is_watertight_manifold=is_wt,
        n_self_intersections=n_si,
        stl_float32_collapsed_faces=f32_col,
        stl_float32_normal_flips=f32_flp,
        stl_float32_volume_sign_flipped=f32_vfl,
        stl_float32_safe=f32_ok,
        mesh_volume_mm3=vol,
        max_extent_mm=ext,
        n_bom_sleeves=n_bom,
        n_open_matched_sleeves=n_open,
        max_bore_radius_error_mm=act_max_err_val,
        mesh_sha256=mesh_sha,
        status=status_val,
        passed=passed_val,
        failure_reasons=reasons_val,
    )
    exp_manifest_sha = _canon_manifest_sha256(core)
    if manifest_sha != exp_manifest_sha:
        raise GuideExportPackageError("manifest_sha256: DIGEST_MISMATCH")
    return core


_LABEL_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(EmbossedGuideLabelSpec))
_BOM_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideSleeveBomEntry))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideExportPackageThresholds))
_SLEEVE_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveBoreMatchResult))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideExportPackageQC))


# =============================================================================
# Core Geometric & Quantization Engines (100% SE(3) 1000 mm invariant)
# =============================================================================
def _compute_mesh_sha256(v_raw: np.ndarray, f_raw: np.ndarray) -> str:
    h = _sha256()
    h.update(_struct_pack("<QQ", int(v_raw.shape[0]), int(f_raw.shape[0])))
    h.update(_np_ascontiguousarray(v_raw, dtype="<f8").tobytes())
    h.update(_np_ascontiguousarray(f_raw, dtype="<i8").tobytes())
    return h.hexdigest()


def _weld_vertices_se3_invariant(
    v_centered: np.ndarray, f_raw: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray]:
    """SE(3)-invariant Euclidean vertex welding (<= 1e-9 * max(1, scale)) on referenced vertices."""
    used_v, inv_f = _np_unique(f_raw.ravel(), return_inverse=True)
    v_u = v_centered[used_v]
    f_u = inv_f.reshape(-1, 3).astype(_NP_INT64)
    n_u = int(v_u.shape[0])
    scale = max(1.0, float(_np_max(_np_norm(v_u, axis=1))) * 2.0)
    weld_tol = 1e-9 * scale

    pairs = _cKDTree(v_u).query_pairs(r=weld_tol)
    if not pairs:
        collapsed0 = bool(
            _np_any((f_u[:, 0] == f_u[:, 1]) | (f_u[:, 1] == f_u[:, 2]) | (f_u[:, 2] == f_u[:, 0]))
        )
        canon0 = _np_arange(n_u, dtype=_NP_INT64)
        return v_u, f_u, collapsed0, used_v, canon0

    parent = list(range(n_u))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a_i, b_i in pairs:
        ra, rb = _find(int(a_i)), _find(int(b_i))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = _np_array([_find(i) for i in range(n_u)], dtype=_NP_INT64)
    uniq_r, canon = _np_unique(roots, return_inverse=True)
    n_vc = int(uniq_r.size)
    v_weld = _np_zeros((n_vc, 3), dtype=_NP_FLOAT64)
    cnt = _np_zeros(n_vc, dtype=_NP_INT64)
    _np_add_at(v_weld, canon, v_u)
    _np_add_at(cnt, canon, 1)
    v_weld /= cnt[:, None]
    f_weld = canon[f_u].astype(_NP_INT64, copy=False)
    collapsed = bool(
        _np_any((f_weld[:, 0] == f_weld[:, 1]) | (f_weld[:, 1] == f_weld[:, 2]) | (f_weld[:, 2] == f_weld[:, 0]))
    )
    return v_weld, f_weld, collapsed, used_v, canon.astype(_NP_INT64, copy=False)


def _check_closed_manifold_and_volume(
    v_weld: np.ndarray, f_weld: np.ndarray, collapsed_on_weld: bool
) -> Tuple[bool, int, float, Optional[np.ndarray]]:
    """Verify closed watertight manifold, consistent orientation, positive non-nested component volumes, 0 self-intersections."""
    n_f = int(f_weld.shape[0])
    n_v = int(v_weld.shape[0])
    tri = v_weld[f_weld]
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    fn = _np_cross(v1 - v0, v2 - v0)
    area2 = _np_norm(fn, axis=1)
    vol6 = _np_einsum("ij,ij->i", v0, _np_cross(v1, v2))
    total_signed_vol = _safe_fsum(vol6) / 6.0

    if collapsed_on_weld or not _np_all(_np_isfinite(area2)) or _np_any(area2 <= 1e-12):
        return False, 0, total_signed_vol, None

    # Duplicate triangles (same sorted vertex triple)
    f_sorted = _np_sort(f_weld, axis=1)
    fs_ord = _np_lexsort((f_sorted[:, 2], f_sorted[:, 1], f_sorted[:, 0]))
    fs_s = f_sorted[fs_ord]
    has_dup_tri = bool(
        n_f > 1
        and _np_any(
            (fs_s[1:, 0] == fs_s[:-1, 0]) & (fs_s[1:, 1] == fs_s[:-1, 1]) & (fs_s[1:, 2] == fs_s[:-1, 2])
        )
    )

    gu = _np_concatenate((f_weld[:, 0], f_weld[:, 1], f_weld[:, 2]))
    gw = _np_concatenate((f_weld[:, 1], f_weld[:, 2], f_weld[:, 0]))
    fid = _np_concatenate(
        (_np_arange(n_f, dtype=_NP_INT64), _np_arange(n_f, dtype=_NP_INT64), _np_arange(n_f, dtype=_NP_INT64))
    )

    lo = _np_minimum(gu, gw)
    hi = _np_maximum(gu, gw)
    order = _np_lexsort((hi, lo))
    slo, shi = lo[order], hi[order]
    diff_e = (slo[1:] != slo[:-1]) | (shi[1:] != shi[:-1]) if len(order) > 1 else _np_empty(0, dtype=bool)
    starts = _np_flatnonzero(_np_concatenate((_np_array([True]), diff_e, _np_array([True]))))
    counts = _np_diff(starts)
    edges_closed_manifold = bool(_np_all(counts == 2))

    # Duplicate directed half-edges (inconsistent face winding)
    d_ord = _np_lexsort((gw, gu))
    du, dw = gu[d_ord], gw[d_ord]
    has_dup_halfedge = bool(len(d_ord) > 1 and _np_any((du[1:] == du[:-1]) & (dw[1:] == dw[:-1])))

    # Vertex-link single closed cycle check (rejects pinch vertices)
    vertex_links_ok = True
    if edges_closed_manifold and not has_dup_halfedge and not has_dup_tri:
        links: List[Dict[int, List[int]]] = [{} for _ in range(n_v)]
        for a_i, b_i, c_i in f_weld.tolist():
            for u_v, n1_v, n2_v in ((a_i, b_i, c_i), (b_i, c_i, a_i), (c_i, a_i, b_i)):
                lu = links[u_v]
                lu.setdefault(n1_v, []).append(n2_v)
                lu.setdefault(n2_v, []).append(n1_v)
        for lu in links:
            if not lu:
                continue
            if any(len(nbs) != 2 for nbs in lu.values()):
                vertex_links_ok = False
                break
            seen: set = set()
            st = [next(iter(lu))]
            while st:
                cur = st.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                st.extend(lu[cur])
            if len(seen) != len(lu):
                vertex_links_ok = False
                break
    else:
        vertex_links_ok = False

    # Per-component positive signed volume check (every closed shell must be positively oriented)
    comp_vols_ok = False
    comp_labels_out: Optional[np.ndarray] = None
    n_comp_int = 0
    if edges_closed_manifold and not has_dup_halfedge and not has_dup_tri and vertex_links_ok:
        g2 = starts[:-1][counts == 2]
        f1 = fid[order[g2]]
        f2 = fid[order[g2 + 1]]
        rows = _np_concatenate((f1, f2))
        cols = _np_concatenate((f2, f1))
        adj = _coo_matrix((_np_ones(rows.size, dtype=_NP_INT8), (rows, cols)), shape=(n_f, n_f))
        n_comp, labels = _connected_components(adj, directed=False)
        n_comp_int = int(n_comp)
        comp_labels_out = labels
        comp_vols: List[float] = []
        comp_vols_ok = True
        for cid in range(n_comp_int):
            fc = f_weld[labels == cid]
            vc = v_weld[_np_unique(fc.ravel())]
            cc = vc.mean(axis=0)
            cc = cc + (vc - cc).mean(axis=0)
            cv0 = v_weld[fc[:, 0]] - cc
            cv1 = v_weld[fc[:, 1]] - cc
            cv2 = v_weld[fc[:, 2]] - cc
            cvol = _safe_fsum(_np_einsum("ij,ij->i", cv0, _np_cross(cv1, cv2))) / 6.0
            if cvol <= 1e-12:
                comp_vols_ok = False
                break
            comp_vols.append(cvol)
        if comp_vols_ok:
            total_signed_vol = _safe_fsum(comp_vols)

    # Exact Möller self-intersection check (check_patch=True catches vertex-touching & coplanar overlaps)
    try:
        n_si, _ = _self_intersections(v_weld, f_weld, backend="numpy", check_patch=True)
    except (ValueError, TypeError):
        return False, 0, total_signed_vol, comp_labels_out

    is_wt = bool(
        edges_closed_manifold
        and (not has_dup_halfedge)
        and (not has_dup_tri)
        and vertex_links_ok
        and comp_vols_ok
        and (n_si == 0)
    )

    # Reject nested positive shells (W >= 2 double-material interiors that corrupt SLA slicers & double-count volume)
    if is_wt and comp_labels_out is not None and n_comp_int > 1:
        comp_faces: List[np.ndarray] = []
        comp_lo: List[np.ndarray] = []
        comp_hi: List[np.ndarray] = []
        comp_rep: List[np.ndarray] = []
        for cid in range(n_comp_int):
            fc = f_weld[comp_labels_out == cid]
            vc = v_weld[_np_unique(fc.ravel())]
            comp_faces.append(fc)
            comp_lo.append(vc.min(axis=0))
            comp_hi.append(vc.max(axis=0))
            comp_rep.append(vc[0])
        for i in range(n_comp_int):
            pi = comp_rep[i]
            for j in range(n_comp_int):
                if i == j:
                    continue
                if bool(_np_all(pi >= comp_lo[j])) and bool(_np_all(pi <= comp_hi[j])):
                    fcj = comp_faces[j]
                    wn = _winding_number_point(pi, v_weld[fcj[:, 0]], v_weld[fcj[:, 1]], v_weld[fcj[:, 2]])
                    if abs(wn) >= 0.5:
                        is_wt = False
                        break
            if not is_wt:
                break

    return is_wt, int(n_si), float(total_signed_vol), comp_labels_out


def _check_stl_float32_quantization(
    v_raw: np.ndarray,
    f_raw: np.ndarray,
    vol64: float,
    comp_labels: Optional[np.ndarray] = None,
    *,
    used_v: Optional[np.ndarray] = None,
    weld_canon: Optional[np.ndarray] = None,
    f_weld: Optional[np.ndarray] = None,
    is_wt_f64: bool = False,
) -> Tuple[int, int, bool, bool, Optional[Dict[str, Any]]]:
    """Simulate binary STL ``<f4`` vertex quantization on referenced vertices.

    Detects collapsed faces, normal flips (``dot(n64, n32) <= 0``), global/per-component
    volume-sign reversals, unwelded midpoint seam cracking, and ``<f4``-induced self-intersections
    or manifold breakdown while ignoring unreferenced outlier vertices. Also returns ``f32_ctx``
    for downstream dimensional-limit verification on the exported ``<f4`` geometry.
    """
    if used_v is None:
        used_v_arr, inv_f = _np_unique(f_raw.ravel(), return_inverse=True)
        f_u = inv_f.reshape(-1, 3).astype(_NP_INT64)
    else:
        used_v_arr = used_v
        _, inv_f = _np_unique(f_raw.ravel(), return_inverse=True)
        f_u = inv_f.reshape(-1, 3).astype(_NP_INT64)

    v_u = v_raw[used_v_arr]
    with _np_errstate(over="ignore", invalid="ignore"):
        v32_u = _np_asarray(v_u, dtype=_NP_FLOAT32)
    if not _np_all(_np_isfinite(v32_u)):
        return int(f_raw.shape[0]), 0, True, False, None

    v32_64 = v32_u.astype(_NP_FLOAT64)
    max_v32_shift = 0.0 if _np_array_equal(v32_64, v_u) else float(_np_max(_np_norm(v32_64 - v_u, axis=1)))
    c64 = v_u.mean(axis=0)
    c64 = c64 + (v_u - c64).mean(axis=0)
    v64_c = v_u - c64[None, :]

    c32 = v32_64.mean(axis=0)
    c32 = c32 + (v32_64 - c32).mean(axis=0)
    v32_c = v32_64 - c32[None, :]

    t64 = v64_c[f_u]
    t32 = v32_c[f_u]
    n64 = _np_cross(t64[:, 1] - t64[:, 0], t64[:, 2] - t64[:, 0])
    n32 = _np_cross(t32[:, 1] - t32[:, 0], t32[:, 2] - t32[:, 0])
    l64 = _np_norm(n64, axis=1)
    l32 = _np_norm(n32, axis=1)

    valid64 = l64 > 1e-18
    collapsed = valid64 & (l32 <= 1e-15 * _np_maximum(1.0, l64))
    flipped = valid64 & (~collapsed) & (_np_einsum("ij,ij->i", n64, n32) <= 0.0)

    n_col = int(_np_sum(collapsed))
    n_flp = int(_np_sum(flipped))

    vol32 = _safe_fsum(_np_einsum("ij,ij->i", t32[:, 0], _np_cross(t32[:, 1], t32[:, 2]))) / 6.0
    vol32_out = vol32
    vol_sign_flip = bool((vol64 > 1e-12 and vol32 <= 0.0) or (vol64 < -1e-12 and vol32 >= 0.0))

    # Also catch per-component float32 pancake collapse or volume-sign reversal on closed multi-shell meshes
    if (not vol_sign_flip) and comp_labels is not None and comp_labels.shape[0] == f_u.shape[0]:
        comp_vols32: List[float] = []
        for cid in _np_unique(comp_labels).tolist():
            cm = comp_labels == cid
            f_c = f_u[cm]
            uv = _np_unique(f_c.ravel())
            c6 = v_u[uv].mean(axis=0)
            c6 = c6 + (v_u[uv] - c6).mean(axis=0)
            tc6 = v_u[f_c] - c6[None, None, :]
            v6_c = _safe_fsum(_np_einsum("ij,ij->i", tc6[:, 0], _np_cross(tc6[:, 1], tc6[:, 2]))) / 6.0
            c3 = v32_64[uv].mean(axis=0)
            c3 = c3 + (v32_64[uv] - c3).mean(axis=0)
            tc3 = v32_64[f_c] - c3[None, None, :]
            v3_c = _safe_fsum(_np_einsum("ij,ij->i", tc3[:, 0], _np_cross(tc3[:, 1], tc3[:, 2]))) / 6.0
            if (v6_c > 1e-12 and v3_c <= 1e-15) or (v6_c < -1e-12 and v3_c >= -1e-15):
                vol_sign_flip = True
                break
            comp_vols32.append(v3_c)
        if not vol_sign_flip and comp_vols32:
            vol32_out = _safe_fsum(comp_vols32)

    f32_topo_ok = True
    v32_wc_out: Optional[np.ndarray] = None
    f32_w_out: Optional[np.ndarray] = None
    c32_w_out: Optional[np.ndarray] = None
    comp_labels32_out: Optional[np.ndarray] = None

    if is_wt_f64 and (n_col == 0) and (n_flp == 0) and (not vol_sign_flip):
        v32_clean = _np_where(v32_u == 0.0, _NP_FLOAT32(0.0), v32_u)
        if weld_canon is not None and f_weld is not None and weld_canon.shape[0] == v32_clean.shape[0]:
            n_vc = int(_np_max(weld_canon)) + 1
            rep32 = _np_empty((n_vc, 3), dtype=_NP_FLOAT32)
            rep32[weld_canon] = v32_clean
            # Unwelded STL midpoint seam cracking: copies of a welded vertex quantize to distinct <f4 coords!
            if bool(_np_any(v32_clean != rep32[weld_canon])):
                f32_topo_ok = False
            else:
                uniq32, inv32 = _np_unique(rep32, axis=0, return_inverse=True)
                f32_w = inv32[f_weld].astype(_NP_INT64, copy=False)
                v32_w64 = uniq32.astype(_NP_FLOAT64)
                c32_w = v32_w64.mean(axis=0)
                c32_w = c32_w + (v32_w64 - c32_w).mean(axis=0)
                v32_wc = v32_w64 - c32_w[None, :]
                if int(uniq32.shape[0]) < n_vc:
                    col32 = bool(
                        _np_any(
                            (f32_w[:, 0] == f32_w[:, 1])
                            | (f32_w[:, 1] == f32_w[:, 2])
                            | (f32_w[:, 2] == f32_w[:, 0])
                        )
                    )
                    wt32, si32, vol32_wt, comp32 = _check_closed_manifold_and_volume(v32_wc, f32_w, col32)
                    if (not wt32) or si32 > 0:
                        f32_topo_ok = False
                    else:
                        vol32_out = vol32_wt
                        comp_labels32_out = comp32
                else:
                    try:
                        si32, _ = _self_intersections(v32_wc, f32_w, backend="numpy", check_patch=True)
                        if int(si32) > 0:
                            f32_topo_ok = False
                    except (ValueError, TypeError):
                        f32_topo_ok = False
                    comp_labels32_out = comp_labels
                if f32_topo_ok:
                    v32_wc_out = v32_wc
                    f32_w_out = f32_w
                    c32_w_out = c32_w

    safe = (n_col == 0) and (n_flp == 0) and (not vol_sign_flip) and f32_topo_ok
    f32_ctx: Optional[Dict[str, Any]] = None
    if safe and max_v32_shift > 0.0:
        if v32_wc_out is None:
            v32_wc_out = v32_c
            f32_w_out = f_u
            c32_w_out = c32
            comp_labels32_out = None
        f32_ctx = {
            "max_shift": max_v32_shift,
            "vol32": float(vol32_out),
            "v32_wc": v32_wc_out,
            "f32_w": f32_w_out,
            "c32_w": c32_w_out,
            "comp_labels32": comp_labels32_out,
        }
    return n_col, n_flp, vol_sign_flip, safe, f32_ctx


def _se3_invariant_max_extent_mm(v_weld: np.ndarray) -> float:
    """Exact SE(3)-invariant 3D diameter (ConvexHull + coplanar PCA 2D hull fallback + O(M) tiled max)."""
    n_v = int(v_weld.shape[0])
    if n_v < 2:
        return 0.0
    pts = v_weld
    if n_v > 64:
        try:
            hull = _ConvexHull(v_weld)
            pts = v_weld[_np_unique(hull.vertices)]
        except _QhullError:
            c0 = v_weld.mean(axis=0)
            vc = v_weld - c0[None, :]
            cov = vc.T @ vc
            evals, evecs = _np_eigh(cov)
            if float(evals[2]) <= 0.0:
                return _clean_zero(float(_np_max(_np_norm(v_weld - v_weld[0:1], axis=1))))
            proj2 = vc @ evecs[:, [2, 1]]
            try:
                hull2 = _ConvexHull(proj2)
                pts = v_weld[_np_unique(hull2.vertices)]
            except _QhullError:
                # 1D collinear or near-collinear set: collect extremal indices along PCA axes,
                # diagonals, and two-pass farthest points (exact diameter in O(N) memory).
                idx_set = set()
                dirs = [
                    evecs[:, 2],
                    evecs[:, 1],
                    evecs[:, 0],
                    evecs[:, 2] + evecs[:, 1],
                    evecs[:, 2] - evecs[:, 1],
                    evecs[:, 2] + evecs[:, 0],
                    evecs[:, 2] - evecs[:, 0],
                ]
                for dv in dirs:
                    pr = vc @ dv
                    idx_set.add(int(pr.argmin()))
                    idx_set.add(int(pr.argmax()))
                for seed in list(idx_set):
                    d2_s = _np_einsum("ij,ij->i", v_weld - v_weld[seed], v_weld - v_weld[seed])
                    idx_set.add(int(d2_s.argmax()))
                pts = v_weld[sorted(idx_set)]

    # Exact O(M) memory tiled pairwise Euclidean max over extreme hull vertices (<= 6.3 MB peak)
    m = int(pts.shape[0])
    if m < 2:
        return 0.0
    if m > 1024:
        r2_ord = _np_einsum("ij,ij->i", pts, pts)
        pts = pts[r2_ord.argsort()[::-1]]
    tile = 512
    max_d2 = 0.0
    tile_slices = [pts[i0 : i0 + tile] for i0 in range(0, m, tile)]
    tile_centers = [blk.mean(axis=0) for blk in tile_slices]
    tile_radii = [
        _math_sqrt(max(0.0, float(_np_max(_np_einsum("ij,ij->i", blk - c[None, :], blk - c[None, :])))))
        for blk, c in zip(tile_slices, tile_centers)
    ]
    n_tiles = len(tile_slices)
    for ti in range(n_tiles):
        a = tile_slices[ti]
        ca, ra = tile_centers[ti], tile_radii[ti]
        for tj in range(ti, n_tiles):
            if max_d2 > 0.0:
                dc = ca - tile_centers[tj]
                upper = _math_hypot(float(dc[0]), float(dc[1]), float(dc[2])) + ra + tile_radii[tj]
                if upper * upper <= max_d2:
                    continue
            b = tile_slices[tj]
            diff = a[:, None, :] - b[None, :, :]
            d2 = _np_einsum("ijk,ijk->ij", diff, diff)
            cur = float(_np_max(d2))
            if cur > max_d2:
                max_d2 = cur

    max_d = _math_sqrt(max(0.0, max_d2))
    if not _math_isfinite(max_d):
        raise GuideExportPackageError("max_extent_mm: NON_FINITE")
    return _clean_zero(max_d)


def _winding_number_point(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Exact SE(3)-invariant Van Oosterom-Strackee generalized solid-angle winding number."""
    ra = a - p[None, :]
    rb = b - p[None, :]
    rc = c - p[None, :]
    la = _np_norm(ra, axis=1)
    lb = _np_norm(rb, axis=1)
    lc = _np_norm(rc, axis=1)
    num = _np_einsum("ij,ij->i", ra, _np_cross(rb, rc))
    den = (
        la * lb * lc
        + _np_einsum("ij,ij->i", ra, rb) * lc
        + _np_einsum("ij,ij->i", rb, rc) * la
        + _np_einsum("ij,ij->i", rc, ra) * lb
    )
    solid_angles = 2.0 * _np_arctan2(num, den)
    return _safe_fsum(solid_angles) / (4.0 * _MATH_PI)


def _clip_poly_z_slab(
    pts: List[Tuple[float, float, float]], bound: float, *, keep_ge: bool
) -> List[Tuple[float, float, float]]:
    n_p = len(pts)
    if n_p == 0:
        return []
    out: List[Tuple[float, float, float]] = []
    for i in range(n_p):
        pa = pts[i]
        pb = pts[(i + 1) % n_p]
        va, vb = pa[2], pb[2]
        in_a = (va >= bound) if keep_ge else (va <= bound)
        in_b = (vb >= bound) if keep_ge else (vb <= bound)
        if in_a:
            out.append(pa)
        if in_a != in_b:
            dv = vb - va
            if abs(dv) > 1e-18:
                t = max(0.0, min(1.0, (bound - va) / dv))
                out.append((pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]), bound))
    return out


def _origin_dist_to_convex_poly_2d(poly_xy: List[Tuple[float, float]]) -> Tuple[float, float]:
    """Exact SO(2)-invariant continuous min & max Euclidean distance from (0, 0) to a 2D convex polygon."""
    k = len(poly_xy)
    r_max = max(_math_hypot(x, y) for x, y in poly_xy)
    if k == 1:
        return r_max, r_max

    scale2 = max(1.0, r_max * r_max)
    r_min = _MATH_INF
    qx, qy = 0.0, 0.0
    crs: List[float] = []
    for i in range(k):
        x0, y0 = poly_xy[i]
        x1, y1 = poly_xy[(i + 1) % k]
        ex, ey = x1 - x0, y1 - y0
        crs.append(x0 * y1 - y0 * x1)
        e2 = ex * ex + ey * ey
        if e2 <= 1e-24 * scale2:
            px, py = x0, y0
        else:
            t = max(0.0, min(1.0, -(x0 * ex + y0 * ey) / e2))
            px, py = x0 + t * ex, y0 + t * ey
        d = _math_hypot(px, py)
        if d < r_min:
            r_min = d
            qx, qy = px, py

    if r_min == 0.0:
        return 0.0, r_max

    # Supporting hyperplane separation: if (0, 0) lies strictly outside convex P, the closest
    # boundary point q* separates (0, 0) from P with dot(p_i, q*) >= ||q*||^2 = r_min^2 > 0 for all i.
    # This makes external collinear/radial walls immune to O(r^2 * eps64) area/cross cancellation.
    min_proj = min(x * qx + y * qy for x, y in poly_xy)
    if min_proj >= 0.5 * r_min * r_min:
        return r_min, r_max

    # Centered signed 2D area around poly_xy[0] + strict consistent edge orientation matching area2.
    ax, ay = poly_xy[0]
    area2 = 0.0
    for i in range(1, k - 1):
        ux = poly_xy[i][0] - ax
        uy = poly_xy[i][1] - ay
        vx = poly_xy[i + 1][0] - ax
        vy = poly_xy[i + 1][1] - ay
        area2 += ux * vy - uy * vx

    area_tol = 1e-12 * max(r_max * r_max, 1e-24)
    if abs(area2) > area_tol:
        sgn = 1.0 if area2 > 0.0 else -1.0
        cr_tol = 1e-12 * max(1.0, r_max * r_max)
        has_strict_pos = False
        all_consistent = True
        for cr in crs:
            scr = sgn * cr
            if scr < -cr_tol:
                all_consistent = False
                break
            if scr > cr_tol:
                has_strict_pos = True
        if all_consistent and has_strict_pos:
            return 0.0, r_max

    return r_min, r_max


def _dist_origin_to_seg_2d(ax: float, ay: float, bx: float, by: float) -> float:
    ex, ey = bx - ax, by - ay
    e2 = ex * ex + ey * ey
    if e2 <= 1e-24 * max(1.0, ax * ax + ay * ay, bx * bx + by * by):
        return _math_hypot(ax, ay)
    t = max(0.0, min(1.0, -(ax * ex + ay * ey) / e2))
    return _math_hypot(ax + t * ex, ay + t * ey)


def _build_z_event_intervals(
    z_vals: np.ndarray,
    z_start: float,
    z_end: float,
    z_tol: float,
) -> Tuple[List[Tuple[float, float, float, float]], float]:
    """Partition ``[z_start, z_end]`` into vertex-free open intervals between clustered axial mesh events.

    Each returned tuple ``(z_mid, clip_lo, clip_hi, width)`` places ``z_mid`` strictly inside
    the vertex-free open gap between consecutive z-clusters (guaranteeing SE(3)-invariant
    straddling predicates with zero boundary vertex ties), while ``[clip_lo, clip_hi]`` preserves
    exact boundary vertex rings for continuous triangle radial-extrema measurement.
    """
    if z_end <= z_start:
        return [], 0.0
    in_rng = z_vals[(z_vals >= z_start - z_tol) & (z_vals <= z_end + z_tol)]
    all_z = _np_concatenate((in_rng, _np_array([z_start, z_end], dtype=_NP_FLOAT64)))
    zs = _np_sort(all_z)
    clusters: List[Tuple[float, float]] = []
    cur_lo = float(zs[0])
    cur_hi = cur_lo
    max_w = 10.0 * z_tol
    for z_v in zs[1:].tolist():
        if (z_v - cur_hi <= z_tol) and (z_v - cur_lo <= max_w):
            cur_hi = z_v
        else:
            clusters.append((cur_lo, cur_hi))
            cur_lo = z_v
            cur_hi = z_v
    clusters.append((cur_lo, cur_hi))

    intervals: List[Tuple[float, float, float, float]] = []
    total_covered = 0.0
    for k in range(len(clusters) - 1):
        gap_lo = clusters[k][1]
        gap_hi = clusters[k + 1][0]
        if gap_hi <= z_start or gap_lo >= z_end:
            continue
        s_lo = max(z_start, gap_lo)
        s_hi = min(z_end, gap_hi)
        if s_hi <= s_lo:
            continue
        z_mid = 0.5 * (s_lo + s_hi)
        clip_lo = max(z_start, clusters[k][0])
        clip_hi = min(z_end, clusters[k + 1][1])
        w = s_hi - s_lo
        intervals.append((z_mid, clip_lo, clip_hi, w))
        total_covered += w
    return intervals, total_covered


def _check_bore_slice_2d(
    z_s: float,
    *,
    cand_fids: np.ndarray,
    f_weld: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    fn_nx: np.ndarray,
    fn_ny: np.ndarray,
    comp_labels: Optional[np.ndarray],
    r_capture: float,
) -> Optional[Tuple[set, Optional[int], float, float]]:
    """Exact 2D planar-arrangement visibility sweep at slice ``z = z_s`` (NumPy-vectorized).

    Verifies continuous 360-degree inward bore enclosure (including sloped/beveled walls via
    normalized 2D inward normal) with zero open-air wedges, zero silhouette radial jump
    discontinuities, single connected bore component, and zero concentric detached outer shells.
    """
    if cand_fids.size < 3:
        return None
    fc = f_weld[cand_fids]
    fz_c = vz[fc]
    above = fz_c > z_s
    n_ab = above.sum(axis=1)
    straddle_idx = _np_flatnonzero((n_ab == 1) | (n_ab == 2))
    n_strad = int(straddle_idx.size)
    if n_strad < 3:
        return None

    s_fids = cand_fids[straddle_idx]
    s_fc = fc[straddle_idx]
    s_ab = above[straddle_idx]
    s_nab = n_ab[straddle_idx]

    lone_mask = _np_where((s_nab == 1)[:, None], s_ab, ~s_ab)
    lone_k = lone_mask.argmax(axis=1)
    o1_k = (lone_k + 1) % 3
    o2_k = (lone_k + 2) % 3
    rows = _np_arange(n_strad, dtype=_NP_INT64)
    i_l = s_fc[rows, lone_k]
    i_1 = s_fc[rows, o1_k]
    i_2 = s_fc[rows, o2_k]

    # Canonical vertex-index order ensures bit-identical intersection coordinates across shared edges.
    u1 = _np_minimum(i_l, i_1)
    v1 = _np_maximum(i_l, i_1)
    u2 = _np_minimum(i_l, i_2)
    v2 = _np_maximum(i_l, i_2)

    zu1 = vz[u1]
    dz1 = vz[v1] - zu1
    zero1 = dz1 == 0.0
    safe_dz1 = _np_where(zero1, 1.0, dz1)
    t1 = _np_where(zero1, 0.0, _np_clip((z_s - zu1) / safe_dz1, 0.0, 1.0))
    ax_all = vx[u1] + t1 * (vx[v1] - vx[u1])
    ay_all = vy[u1] + t1 * (vy[v1] - vy[u1])

    zu2 = vz[u2]
    dz2 = vz[v2] - zu2
    zero2 = dz2 == 0.0
    safe_dz2 = _np_where(zero2, 1.0, dz2)
    t2 = _np_where(zero2, 0.0, _np_clip((z_s - zu2) / safe_dz2, 0.0, 1.0))
    bx_all = vx[u2] + t2 * (vx[v2] - vx[u2])
    by_all = vy[u2] + t2 * (vy[v2] - vy[u2])

    seg_len_min = 1e-13 * max(1.0, r_capture)
    ex_all = bx_all - ax_all
    ey_all = by_all - ay_all
    keep_len = _np_hypot(ex_all, ey_all) > seg_len_min
    if not bool(_np_any(keep_len)):
        return None

    ax_k = ax_all[keep_len]
    ay_k = ay_all[keep_len]
    bx_k = bx_all[keep_len]
    by_k = by_all[keep_len]
    ex_k = ex_all[keep_len]
    ey_k = ey_all[keep_len]

    e2 = ex_k * ex_k + ey_k * ey_k
    sc2 = _np_maximum(1.0, _np_maximum(ax_k * ax_k + ay_k * ay_k, bx_k * bx_k + by_k * by_k))
    small_e2 = e2 <= 1e-24 * sc2
    safe_e2 = _np_where(small_e2, 1.0, e2)
    t_seg = _np_where(small_e2, 0.0, _np_clip(-(ax_k * ex_k + ay_k * ey_k) / safe_e2, 0.0, 1.0))
    r_seg = _np_where(
        small_e2,
        _np_hypot(ax_k, ay_k),
        _np_hypot(ax_k + t_seg * ex_k, ay_k + t_seg * ey_k),
    )
    if bool(_np_any(r_seg <= 1e-6)):
        return None

    keep_cap = r_seg <= r_capture
    if int(keep_cap.sum()) < 3:
        return None

    seg_ax = ax_k[keep_cap]
    seg_ay = ay_k[keep_cap]
    seg_bx = bx_k[keep_cap]
    seg_by = by_k[keep_cap]
    seg_ex = ex_k[keep_cap]
    seg_ey = ey_k[keep_cap]
    seg_r = r_seg[keep_cap]
    seg_fi = s_fids[keep_len][keep_cap]
    seg_nx = fn_nx[seg_fi]
    seg_ny = fn_ny[seg_fi]
    seg_cid = comp_labels[seg_fi] if comp_labels is not None else _np_zeros(seg_fi.size, dtype=_NP_INT64)
    m_seg = int(seg_fi.size)

    # Deduplicate endpoint angles cyclically (100% SO(2) invariant, exact greedy parity).
    end_th_all = _np_sort(_np_concatenate((_np_arctan2(seg_ay, seg_ax), _np_arctan2(seg_by, seg_bx))))
    ang_eps = 1e-10
    uniq_mask = _np_empty(end_th_all.size, dtype=_NP_BOOL)
    uniq_mask[0] = True
    uniq_mask[1:] = end_th_all[1:] > end_th_all[:-1]
    u_th = end_th_all[uniq_mask]
    if u_th.size > 1 and bool(_np_all(_np_diff(u_th) > ang_eps)):
        th0_arr = u_th
    else:
        dedup_th: List[float] = [float(u_th[0])]
        for th_v in u_th[1:].tolist():
            if th_v - dedup_th[-1] > ang_eps:
                dedup_th.append(th_v)
        th0_arr = _np_asarray(dedup_th, dtype=_NP_FLOAT64)

    n_keep = int(th0_arr.size)
    while n_keep > 1 and (float(th0_arr[0]) + _MATH_TWO_PI) - float(th0_arr[n_keep - 1]) <= ang_eps:
        n_keep -= 1
    if n_keep < 3:
        return None
    if n_keep != int(th0_arr.size):
        th0_arr = th0_arr[:n_keep]
    n_w = n_keep

    th1_arr = _np_empty(n_w, dtype=_NP_FLOAT64)
    th1_arr[:-1] = th0_arr[1:]
    th1_arr[-1] = th0_arr[0] + _MATH_TWO_PI
    dth_arr = th1_arr - th0_arr
    th_mid = 0.5 * (th0_arr + th1_arr)
    dx_arr = _np_cos(th_mid)
    dy_arr = _np_sin(th_mid)

    seg_nxy = _np_hypot(seg_nx, seg_ny)
    has_other_cids = False
    other_cids_arr: Optional[np.ndarray] = None
    if comp_labels is not None:
        uniq_cids = _np_unique(seg_cid)
        has_other_cids = uniq_cids.size > 1
    else:
        uniq_cids = _np_zeros(1, dtype=_NP_INT64)

    # Chunked exact vectorized ray-segment visibility across all elementary angular wedges.
    best_k = _np_empty(n_w, dtype=_NP_INT64)
    slice_bore_cid: Optional[int] = None
    other_inward_ang: Dict[int, float] = {}

    chunk = 256 if m_seg <= 1024 else max(1, min(256, 262144 // m_seg))
    with _np_errstate(divide="ignore", invalid="ignore"):
        for w0 in range(0, n_w, chunk):
            w1 = min(n_w, w0 + chunk)
            dx = dx_arr[w0:w1, None]
            dy = dy_arr[w0:w1, None]
            cA = seg_ax[None, :] * dy - seg_ay[None, :] * dx
            cB = seg_bx[None, :] * dy - seg_by[None, :] * dx
            strad = (cA > 0.0) != (cB > 0.0)
            denom = cA - cB
            safe_den = _np_where(strad, denom, 1.0)
            s = _np_where(strad, cA / safe_den, 0.0)
            px = seg_ax[None, :] + s * seg_ex[None, :]
            py = seg_ay[None, :] + s * seg_ey[None, :]
            t_hit = px * dx + py * dy
            valid = strad & (t_hit > 0.0) & (t_hit <= r_capture)
            t_masked = _np_where(valid, t_hit, _MATH_INF)
            k_min = t_masked.argmin(axis=1)
            row_c = _np_arange(w1 - w0, dtype=_NP_INT64)
            tb_arr = t_masked[row_c, k_min]

            if not bool(_np_all(_np_isfinite(tb_arr))):
                # Open-air angular wedge -> bore is NOT continuously 360-degree enclosed!
                return None

            # Closest visible cross-section boundary must face INWARD in 2D (handles sloped/beveled walls!).
            nxy_b = seg_nxy[k_min]
            if bool(_np_any(nxy_b <= 1e-12)):
                return None
            inw_2d = -(seg_nx[k_min] * dx_arr[w0:w1] + seg_ny[k_min] * dy_arr[w0:w1]) / nxy_b
            if bool(_np_any(inw_2d <= 1e-6)):
                return None

            cid_b_arr = seg_cid[k_min]
            if slice_bore_cid is None:
                slice_bore_cid = int(cid_b_arr[0])
            if bool(_np_any(cid_b_arr != slice_bore_cid)):
                return None

            best_k[w0:w1] = k_min

            # Check behind closest bore wall for any concentric detached shell (other component enclosing axis).
            if has_other_cids:
                behind_mask = valid & (t_hit > (tb_arr[:, None] + 1e-9)) & (seg_cid[None, :] != slice_bore_cid)
                if bool(_np_any(behind_mask)):
                    inw_o_all = -(dx * seg_nx[None, :] + dy * seg_ny[None, :])
                    bw_mask = behind_mask & (inw_o_all > 0.0)
                    if bool(_np_any(bw_mask)):
                        if other_cids_arr is None:
                            other_cids_arr = uniq_cids[uniq_cids != slice_bore_cid]
                        d_w_chunk = dth_arr[w0:w1]
                        for ocid_v in other_cids_arr.tolist():
                            oc_cols = seg_cid == ocid_v
                            oc_hit = _np_any(bw_mask[:, oc_cols], axis=1)
                            if bool(_np_any(oc_hit)):
                                other_inward_ang[ocid_v] = other_inward_ang.get(ocid_v, 0.0) + float(
                                    _np_sum(d_w_chunk[oc_hit])
                                )

    if has_other_cids:
        for ang_sum in other_inward_ang.values():
            if ang_sum >= _MATH_PI - 1e-6:
                return None

    # Verify closed continuous radial profile across all adjacent wedges (zero silhouette jumps!).
    ax_w = seg_ax[best_k]
    ay_w = seg_ay[best_k]
    bx_w = seg_bx[best_k]
    by_w = seg_by[best_k]
    ex_w = seg_ex[best_k]
    ey_w = seg_ey[best_k]

    ex0 = _np_cos(th0_arr)
    ey0 = _np_sin(th0_arr)
    ex1 = _np_empty(n_w, dtype=_NP_FLOAT64)
    ey1 = _np_empty(n_w, dtype=_NP_FLOAT64)
    ex1[:-1] = ex0[1:]
    ey1[:-1] = ey0[1:]
    ex1[-1] = ex0[0]
    ey1[-1] = ey0[0]

    with _np_errstate(divide="ignore", invalid="ignore"):
        cA0 = ax_w * ey0 - ay_w * ex0
        cB0 = bx_w * ey0 - by_w * ex0
        den0 = cA0 - cB0
        deg0 = _np_abs(den0) <= 1e-18
        s0 = _np_where(
            deg0,
            _np_where(_np_abs(cA0) <= _np_abs(cB0), 0.0, 1.0),
            _np_clip(cA0 / _np_where(deg0, 1.0, den0), 0.0, 1.0),
        )
        r_starts = _np_hypot(ax_w + s0 * ex_w, ay_w + s0 * ey_w)

        cA1 = ax_w * ey1 - ay_w * ex1
        cB1 = bx_w * ey1 - by_w * ex1
        den1 = cA1 - cB1
        deg1 = _np_abs(den1) <= 1e-18
        s1 = _np_where(
            deg1,
            _np_where(_np_abs(cA1) <= _np_abs(cB1), 0.0, 1.0),
            _np_clip(cA1 / _np_where(deg1, 1.0, den1), 0.0, 1.0),
        )
        r_ends = _np_hypot(ax_w + s1 * ex_w, ay_w + s1 * ey_w)

    r_prev = _np_empty(n_w, dtype=_NP_FLOAT64)
    r_prev[0] = r_ends[-1]
    r_prev[1:] = r_ends[:-1]
    if bool(_np_any(_np_abs(r_starts - r_prev) > _np_maximum(1e-4, 1e-4 * _np_maximum(r_starts, r_prev)))):
        return None

    r_slice_min = float(_np_min(seg_r[best_k]))
    r_slice_max = float(_np_max(_np_maximum(r_starts, r_ends)))
    slice_wall_fids = set(seg_fi[_np_unique(best_k)].tolist())
    return slice_wall_fids, slice_bore_cid, r_slice_min, r_slice_max


def _other_component_encloses_origin_at_z(
    z_s: float,
    *,
    other_fids: np.ndarray,
    f_weld: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    fn_nx: np.ndarray,
    fn_ny: np.ndarray,
) -> bool:
    """Return True if another disconnected component's inward-facing walls enclose the bore axis (>= pi) at z = z_s."""
    fc = f_weld[other_fids]
    fz_c = vz[fc]
    above = fz_c > z_s
    n_ab = above.sum(axis=1)
    straddle_idx = _np_flatnonzero((n_ab == 1) | (n_ab == 2))
    if straddle_idx.size < 2:
        return False

    intervals: List[Tuple[float, float]] = []
    for local_i in straddle_idx.tolist():
        fi = int(other_fids[local_i])
        tri_idx = (int(fc[local_i, 0]), int(fc[local_i, 1]), int(fc[local_i, 2]))
        ab_t = (bool(above[local_i, 0]), bool(above[local_i, 1]), bool(above[local_i, 2]))
        if int(n_ab[local_i]) == 1:
            lone_k = 0 if ab_t[0] else (1 if ab_t[1] else 2)
        else:
            lone_k = 0 if (not ab_t[0]) else (1 if (not ab_t[1]) else 2)
        i_l, i_1, i_2 = tri_idx[lone_k], tri_idx[(lone_k + 1) % 3], tri_idx[(lone_k + 2) % 3]

        pts_e: List[Tuple[float, float]] = []
        for u_i, v_i in ((i_l, i_1), (i_l, i_2)):
            if u_i > v_i:
                u_i, v_i = v_i, u_i
            zu, zv = float(vz[u_i]), float(vz[v_i])
            dz_e = zv - zu
            t_e = 0.0 if dz_e == 0.0 else max(0.0, min(1.0, (z_s - zu) / dz_e))
            pts_e.append(
                (
                    float(vx[u_i]) + t_e * (float(vx[v_i]) - float(vx[u_i])),
                    float(vy[u_i]) + t_e * (float(vy[v_i]) - float(vy[u_i])),
                )
            )
        ax, ay = pts_e[0]
        bx, by = pts_e[1]
        if _math_hypot(bx - ax, by - ay) <= 1e-12:
            continue
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        if -(float(fn_nx[fi]) * mx + float(fn_ny[fi]) * my) <= 0.0:
            continue
        th_a = _math_atan2(ay, ax)
        if th_a < 0.0:
            th_a += _MATH_TWO_PI
        dth = _math_atan2(ax * by - ay * bx, ax * bx + ay * by)
        lo_a = th_a if dth >= 0.0 else th_a + dth
        hi_a = th_a + dth if dth >= 0.0 else th_a
        if lo_a < 0.0:
            intervals.append((lo_a + _MATH_TWO_PI, _MATH_TWO_PI))
            intervals.append((0.0, hi_a))
        elif hi_a > _MATH_TWO_PI:
            intervals.append((lo_a, _MATH_TWO_PI))
            intervals.append((0.0, hi_a - _MATH_TWO_PI))
        else:
            intervals.append((lo_a, hi_a))

    if not intervals:
        return False
    intervals.sort()
    merged_ang = 0.0
    cur_lo, cur_hi = intervals[0]
    for lo_a, hi_a in intervals[1:]:
        if lo_a <= cur_hi + 1e-12:
            if hi_a > cur_hi:
                cur_hi = hi_a
        else:
            merged_ang += cur_hi - cur_lo
            cur_lo, cur_hi = lo_a, hi_a
    merged_ang += cur_hi - cur_lo
    return merged_ang >= _MATH_PI - 1e-6


def _make_obstructed_sleeve_result(bom: Dict[str, Any]) -> SleeveBoreMatchResult:
    return SleeveBoreMatchResult(
        site_id=bom["site_id"],
        catalog_ref=bom["catalog_ref"],
        expected_bore_radius_mm=bom["expected_bore_radius_mm"],
        measured_bore_min_radius_mm=None,
        measured_bore_max_radius_mm=None,
        measured_bore_median_radius_mm=None,
        bore_radius_error_mm=None,
        bore_open_and_unobstructed=False,
        bore_radius_within_tolerance=False,
        n_bore_wall_samples=0,
    )


def _triangle_cylinder_depth_span(
    tri_pts: List[Tuple[float, float, float]], r_neigh: float
) -> Optional[Tuple[float, float]]:
    """Exact SO(2)/SE(3)-invariant axial depth span of ``tri_pts`` inside ``{x^2 + y^2 <= r_neigh^2, depth >= 0}``."""
    poly = _clip_poly_z_slab(tri_pts, 0.0, keep_ge=True)
    if not poly:
        return None
    poly_xy = [(p[0], p[1]) for p in poly]
    r_p_min, r_p_max = _origin_dist_to_convex_poly_2d(poly_xy)
    r_tol = 1e-9 * max(1.0, r_neigh)
    if r_p_min > r_neigh + r_tol:
        return None
    if r_p_max <= r_neigh + r_tol:
        ds = [p[2] for p in poly]
        return max(0.0, min(ds)), max(0.0, max(ds))

    r_eff = r_neigh + r_tol
    r2 = r_eff * r_eff
    cand_d: List[float] = []
    for px, py, pd in poly:
        if px * px + py * py <= r2:
            cand_d.append(pd)

    n_p = len(poly)
    for k in range(n_p):
        xa, ya, da = poly[k]
        xb, yb, db = poly[(k + 1) % n_p]
        dx, dy, dd = xb - xa, yb - ya, db - da
        a = dx * dx + dy * dy
        if a <= 1e-24 * max(1.0, r2):
            continue
        b = xa * dx + ya * dy
        cr = xa * dy - ya * dx
        disc = a * r2 - cr * cr
        if disc >= 0.0:
            sq = _math_sqrt(max(0.0, disc))
            t_lo = max(0.0, (-b - sq) / a)
            t_hi = min(1.0, (-b + sq) / a)
            if t_lo <= t_hi:
                cand_d.append(da + t_lo * dd)
                cand_d.append(da + t_hi * dd)
        else:
            t_st = max(0.0, min(1.0, -b / a))
            px_s, py_s = xa + t_st * dx, ya + t_st * dy
            if px_s * px_s + py_s * py_s <= r2:
                cand_d.append(da + t_st * dd)

    (x0, y0, d0), (x1, y1, d1), (x2, y2, d2) = tri_pts[0], tri_pts[1], tri_pts[2]
    ux, uy, ud = x1 - x0, y1 - y0, d1 - d0
    wx, wy, wd = x2 - x0, y2 - y0, d2 - d0
    nx = uy * wd - ud * wy
    ny = ud * wx - ux * wd
    nd = ux * wy - uy * wx
    n_len = _math_hypot(nx, ny, nd)
    if n_len > 0.0 and abs(nd) > 1e-12 * n_len:
        nxy = _math_hypot(nx, ny)
        if nxy <= 1e-15 * n_len:
            cand_d.append(poly[0][2])
        else:
            for sgn in (-1.0, 1.0):
                xs = sgn * r_neigh * (nx / nxy)
                ys = sgn * r_neigh * (ny / nxy)
                d_poly, _ = _origin_dist_to_convex_poly_2d([(px - xs, py - ys) for px, py in poly_xy])
                if d_poly <= r_tol:
                    ds_val = d0 - (nx * (xs - x0) + ny * (ys - y0)) / nd
                    cand_d.append(max(0.0, ds_val))

    if not cand_d:
        return None
    return max(0.0, min(cand_d)), max(0.0, max(cand_d))


def _continuous_exit_depth(
    f_weld: np.ndarray,
    seed_fids: FrozenSet[int],
    shell_mask: Optional[np.ndarray],
    vx: np.ndarray,
    vy: np.ndarray,
    depth: np.ndarray,
    r_neigh: float,
    margin: float,
    z_tol: float,
) -> float:
    """Extend local exterior clearance along near-axis connected shell until first open-air axial gap."""
    cand_fids = (
        _np_flatnonzero(shell_mask)
        if shell_mask is not None
        else _np_arange(int(f_weld.shape[0]), dtype=_NP_INT64)
    )
    if cand_fids.size == 0 or not seed_fids:
        return margin
    fc = f_weld[cand_fids]
    if float(depth[fc].max()) <= margin:
        return margin

    r_tol = 1e-9 * max(1.0, r_neigh)
    r_bound = r_neigh + r_tol
    fx_c = vx[fc]
    fy_c = vy[fc]
    in_box = (
        (fx_c.max(axis=1) >= -r_bound)
        & (fx_c.min(axis=1) <= r_bound)
        & (fy_c.max(axis=1) >= -r_bound)
        & (fy_c.min(axis=1) <= r_bound)
    )
    box_fids = cand_fids[in_box]
    if box_fids.size == 0:
        return margin

    near_set: set = set()
    by_edge: Dict[Tuple[int, int], List[int]] = {}
    edge_ok_cache: Dict[Tuple[int, int], bool] = {}

    def _edge_in_neigh(u_i: int, v_i: int) -> Tuple[Tuple[int, int], bool]:
        ek = (u_i, v_i) if u_i < v_i else (v_i, u_i)
        ok = edge_ok_cache.get(ek)
        if ok is None:
            ok = (
                _dist_origin_to_seg_2d(
                    float(vx[ek[0]]), float(vy[ek[0]]), float(vx[ek[1]]), float(vy[ek[1]])
                )
                <= r_bound
            )
            edge_ok_cache[ek] = ok
        return ek, ok

    for fi in box_fids.tolist():
        a_i, b_i, c_i = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
        if fi not in seed_fids:
            r_tri, _ = _origin_dist_to_convex_poly_2d(
                [
                    (float(vx[a_i]), float(vy[a_i])),
                    (float(vx[b_i]), float(vy[b_i])),
                    (float(vx[c_i]), float(vy[c_i])),
                ]
            )
            if r_tri > r_bound:
                continue
        near_set.add(fi)
        for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
            ek, ok = _edge_in_neigh(u_i, v_i)
            if ok:
                by_edge.setdefault(ek, []).append(fi)

    visited: set = {fi for fi in seed_fids if fi in near_set}
    if not visited:
        return margin
    pending: List[int] = list(visited)
    while pending and by_edge:
        cur = pending.pop()
        a_i, b_i, c_i = int(f_weld[cur, 0]), int(f_weld[cur, 1]), int(f_weld[cur, 2])
        for u_i, v_i in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
            ek = (u_i, v_i) if u_i < v_i else (v_i, u_i)
            for nb in by_edge.pop(ek, ()):
                if nb not in visited:
                    visited.add(nb)
                    pending.append(nb)

    ext_vis: List[int] = []
    max_vis_d = 0.0
    for fi in visited:
        d_hi_f = max(
            float(depth[f_weld[fi, 0]]),
            float(depth[f_weld[fi, 1]]),
            float(depth[f_weld[fi, 2]]),
        )
        if d_hi_f > 0.0:
            ext_vis.append(fi)
            if d_hi_f > max_vis_d:
                max_vis_d = d_hi_f
    if not ext_vis or max_vis_d <= margin:
        return margin

    spans: List[Tuple[float, float]] = []
    for fi in ext_vis:
        i0, i1, i2 = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
        sp = _triangle_cylinder_depth_span(
            [
                (float(vx[i0]), float(vy[i0]), float(depth[i0])),
                (float(vx[i1]), float(vy[i1]), float(depth[i1])),
                (float(vx[i2]), float(vy[i2]), float(depth[i2])),
            ],
            r_neigh,
        )
        if sp is not None:
            spans.append(sp)
    if not spans:
        return margin
    spans.sort()
    gap_tol = max(1e-6, 10.0 * z_tol)
    if spans[0][0] > gap_tol:
        return margin
    reached = spans[0][1]
    for d_lo, d_hi in spans[1:]:
        if d_lo > reached + gap_tol:
            break
        if d_hi > reached:
            reached = d_hi
    return max(margin, reached)


def _quantized_rim_wall_faces(
    wall: FrozenSet[int],
    candidates: np.ndarray,
    faces: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    fn_nx: np.ndarray,
    fn_ny: np.ndarray,
    src_zmin: np.ndarray,
    src_zmax: np.ndarray,
    seg_len: float,
    z_tol: float,
    r_shoulder_max: float,
) -> FrozenSet[int]:
    """Follow inward exterior-rim wall faces across shared edges (bridging flat counterbore shoulders)."""
    def edges(fi: int):
        a, b, c = faces[fi].tolist()
        for i, j in ((a, b), (b, c), (c, a)):
            yield (i, j) if i < j else (j, i)

    by_edge: Dict[Tuple[int, int], List[int]] = {}
    measurable: set = set()
    flat_cap_tol = 10.0 * z_tol
    for fi in candidates.tolist():
        if fi in wall:
            continue
        s_lo = float(src_zmin[fi])
        s_hi = float(src_zmax[fi])
        if not (s_hi <= flat_cap_tol or s_lo >= seg_len - flat_cap_tol):
            continue
        tri = faces[fi]
        if s_hi - s_lo > flat_cap_tol:
            if float(fn_nx[fi]) * float(vx[tri].mean()) + float(fn_ny[fi]) * float(vy[tri].mean()) >= 0.0:
                continue
            measurable.add(fi)
        else:
            if max(_math_hypot(float(vx[v]), float(vy[v])) for v in tri.tolist()) > r_shoulder_max:
                continue
        for edge in edges(fi):
            by_edge.setdefault(edge, []).append(fi)

    visited = set(wall)
    found = set(wall)
    pending = list(wall)
    while pending and by_edge:
        for edge in edges(pending.pop()):
            for fi in by_edge.pop(edge, ()):
                if fi not in visited:
                    visited.add(fi)
                    pending.append(fi)
                    if fi in measurable:
                        found.add(fi)
    return frozenset(found)


def _evaluate_sleeve_bore(
    bom: Dict[str, Any],
    *,
    v_weld: np.ndarray,
    f_weld: np.ndarray,
    fn_unit: np.ndarray,
    comp_labels: Optional[np.ndarray],
    centroid: np.ndarray,
    bvh: _TriangleBVH,
    is_watertight: bool,
    max_bore_err_thr: float,
    rim_tol_override: float = 0.0,
    extra_wall_fids: Optional[FrozenSet[int]] = None,
    source_z_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[SleeveBoreMatchResult, FrozenSet[int], Optional[int]]:
    """Continuous full-length coaxial sleeve-bore openness, enclosure & radial match check (SE(3) 1000 mm invariant).

    Verifies:
    1. Unbounded centerline through-hole exit on BOTH coronal & apical ends (``mode='line'``) + winding number.
    2. Continuous 360-degree single-component enclosure across EVERY vertex-free axial interval between mesh events.
    3. Exact continuous triangle-to-axis radial extrema over all visible bore wall faces (including sloped/beveled faces).
    4. Unbounded-radius concentric detached-component rejection across full component axial overlap (SO(2)/SE(3) invariant).
    5. Two-zone 3D cylinder clearance: strict interior ``r_min_val - clear_tol`` + approach/exit through the enclosing wall
       allowable bore envelope ``min(r_min_val, exp_r - max_bore_err_thr) - clear_tol``.
    """
    sid = bom["site_id"]
    cref = bom["catalog_ref"]
    exp_r = bom["expected_bore_radius_mm"]
    sleeve_h = bom["sleeve_height_mm"]
    en_raw = bom["entry_lps"]
    ex_raw = bom["exit_lps"]
    u_tuple, seg_len = _scaled_delta_unit_and_length(en_raw, ex_raw, f"sleeve[{sid}].axis")

    # Reject coordinates outside mesh space before subtraction
    if max(abs(c) for c in en_raw) > _MAX_MESH_COORD_MM or max(abs(c) for c in ex_raw) > _MAX_MESH_COORD_MM:
        raise GuideExportPackageError(f"sleeve[{sid}]: COORDINATE_EXCEEDS_MESH_BOUNDS")

    def _obstructed() -> Tuple[SleeveBoreMatchResult, FrozenSet[int], Optional[int]]:
        return _make_obstructed_sleeve_result(bom), frozenset(), None

    # Guard sub-ULP / extreme-tiny axes (prevents cancellation/overflow in TriangleBVH) & required sleeve height.
    u_vec = _np_array(u_tuple, dtype=_NP_FLOAT64)
    axis_vec = u_vec * seg_len
    if (
        (not _math_isfinite(seg_len))
        or seg_len < 1e-6
        or (not _np_all(_np_isfinite(axis_vec)))
        or float(_np_max(_np_abs(axis_vec))) < 1e-9
        or seg_len < sleeve_h - _btol(sleeve_h)
    ):
        return _obstructed()

    p_en = _np_array(en_raw, dtype=_NP_FLOAT64) - centroid

    # 1. Unbounded centerline through-hole exit check on BOTH coronal & apical ends (catches blind floors at ANY depth!).
    _, hit_t = bvh.intersections(p_en, u_vec, mode="line")
    if hit_t.size > 0:
        return _obstructed()

    # 2. Exact winding-number solid check on watertight meshes (belt-and-suspenders alongside unbounded line check).
    if is_watertight:
        tri_a = v_weld[f_weld[:, 0]]
        tri_b = v_weld[f_weld[:, 1]]
        tri_c = v_weld[f_weld[:, 2]]
        for zp in (0.0, 0.50 * seg_len, seg_len):
            pt = p_en + zp * u_vec
            wn = _winding_number_point(pt, tri_a, tri_b, tri_c)
            if wn >= 0.5:
                return _obstructed()

    # 3. Local bore frame & exact conservative 3D AABB candidate selection.
    e1, e2 = _orthonormal_basis(u_vec)
    rel = v_weld - p_en[None, :]
    vz = rel @ u_vec
    vx = rel @ e1
    vy = rel @ e2
    z_tol = 1e-9 * max(1.0, seg_len)

    fz = vz[f_weld]
    fz_min = fz.min(axis=1)
    fz_max = fz.max(axis=1)
    in_slab = (fz_max >= -z_tol) & (fz_min <= seg_len + z_tol)
    if not bool(_np_any(in_slab)):
        return _obstructed()

    r_capture = max(4.0 * exp_r, exp_r + max_bore_err_thr + 6.0)
    fx = vx[f_weld]
    fy = vy[f_weld]
    in_xy = (
        (fx.max(axis=1) >= -r_capture)
        & (fx.min(axis=1) <= r_capture)
        & (fy.max(axis=1) >= -r_capture)
        & (fy.min(axis=1) <= r_capture)
    )
    cand_fids = _np_flatnonzero(in_slab & in_xy)
    if cand_fids.size < 3:
        return _obstructed()

    # 4. Exact axial event-interval 2D planar-arrangement sweep over ALL vertex-free intervals of [0.0, seg_len].
    # Primary float64 evaluation ALWAYS keeps rim_tol = 0.0 (strictly SE(3)-invariant using only z_tol/_btol);
    # rim_tol_override > 0.0 is passed EXCLUSIVELY by the binary-STL <f4 quantization recheck and reserved
    # strictly for missing axial end-coverage, while any enclosing quantized rim interval measures its wall directly.
    rim_tol = max(0.0, float(rim_tol_override))
    if seg_len - rim_tol <= rim_tol + z_tol:
        rim_tol = 0.0
    z_req_lo = rim_tol
    z_req_hi = seg_len - rim_tol
    cov_tol = max(1e-6, _btol(seg_len))

    slice_cand_fids = cand_fids
    if rim_tol > 0.0 and source_z_bounds is not None:
        # Exclude flat horizontal source caps/shoulders whose <f4 axial span comes solely from rounding.
        src_zmin_all, src_zmax_all = source_z_bounds
        non_flat_mask = (src_zmax_all[cand_fids] - src_zmin_all[cand_fids]) > 10.0 * z_tol
        slice_cand_fids = cand_fids[non_flat_mask]
        if slice_cand_fids.size < 3:
            return _obstructed()

    cand_vids = _np_unique(f_weld[slice_cand_fids].ravel())
    z_intervals, total_covered = _build_z_event_intervals(vz[cand_vids], 0.0, seg_len, z_tol)
    if not z_intervals:
        return _obstructed()
    if rim_tol <= 0.0 and total_covered < seg_len - cov_tol:
        return _obstructed()

    fn_nx = fn_unit @ e1
    fn_ny = fn_unit @ e2

    c_zmin = fz_min[slice_cand_fids]
    c_zmax = fz_max[slice_cand_fids]
    n_cand = int(slice_cand_fids.size)
    enter_ord = _np_argsort(c_zmin).tolist()
    exit_ord = _np_argsort(c_zmax).tolist()
    enter_ptr = 0
    exit_ptr = 0
    active_local: set = set()

    bore_cid: Optional[int] = None
    face_r_min: Dict[int, float] = {}
    face_r_max: Dict[int, float] = {}
    wall_z_min = _MATH_INF
    wall_z_max = -_MATH_INF
    slice_records: List[Optional[Tuple[set, Optional[int], float, float]]] = []

    for z_mid, _, _, _ in z_intervals:
        while enter_ptr < n_cand and float(c_zmin[enter_ord[enter_ptr]]) < z_mid:
            active_local.add(enter_ord[enter_ptr])
            enter_ptr += 1
        while exit_ptr < n_cand and float(c_zmax[exit_ord[exit_ptr]]) <= z_mid:
            active_local.discard(exit_ord[exit_ptr])
            exit_ptr += 1
        if len(active_local) < 3:
            if rim_tol <= 0.0:
                return _obstructed()
            slice_records.append(None)
            continue

        active_fids = slice_cand_fids[_np_asarray(sorted(active_local), dtype=_NP_INT64)]
        sl = _check_bore_slice_2d(
            z_mid,
            cand_fids=active_fids,
            f_weld=f_weld,
            vx=vx,
            vy=vy,
            vz=vz,
            fn_nx=fn_nx,
            fn_ny=fn_ny,
            comp_labels=comp_labels,
            r_capture=r_capture,
        )
        if sl is None and rim_tol <= 0.0:
            return _obstructed()
        slice_records.append(sl)

    if rim_tol <= 0.0:
        first_ok = 0
        last_ok = len(z_intervals) - 1
    else:
        ok_indices = [k for k, sl in enumerate(slice_records) if sl is not None]
        if not ok_indices:
            return _obstructed()
        first_ok = ok_indices[0]
        last_ok = ok_indices[-1]
        if len(ok_indices) != (last_ok - first_ok + 1):
            return _obstructed()
        enc_lo = z_intervals[first_ok][1]
        enc_hi = z_intervals[last_ok][2]
        enc_cov = sum(z_intervals[k][3] for k in range(first_ok, last_ok + 1))
        if enc_lo > z_req_lo + cov_tol or enc_hi < z_req_hi - cov_tol or enc_cov < (enc_hi - enc_lo) - cov_tol:
            return _obstructed()

    for iv_idx in range(first_ok, last_ok + 1):
        _, clip_lo, clip_hi, _ = z_intervals[iv_idx]
        sl = slice_records[iv_idx]
        if sl is None:
            return _obstructed()
        w_fids, s_cid, r_smin, _ = sl
        if not _math_isfinite(r_smin) or r_smin <= 1e-6:
            return _obstructed()
        if comp_labels is not None:
            if bore_cid is None:
                bore_cid = s_cid
            elif s_cid != bore_cid:
                return _obstructed()

        # Exact continuous radial extrema across every visible bore-wall triangle clipped to [m_clip_lo, m_clip_hi]
        # (extends outermost enclosing intervals to exact [0.0, seg_len] so full coronal/apical rims are measured!).
        m_clip_lo = 0.0 if iv_idx == first_ok else clip_lo
        m_clip_hi = seg_len if iv_idx == last_ok else clip_hi
        for fi in w_fids:
            i0, i1, i2 = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
            tri_pts = [
                (float(vx[i0]), float(vy[i0]), float(vz[i0])),
                (float(vx[i1]), float(vy[i1]), float(vz[i1])),
                (float(vx[i2]), float(vy[i2]), float(vz[i2])),
            ]
            poly = _clip_poly_z_slab(tri_pts, m_clip_lo, keep_ge=True)
            if len(poly) < 3:
                continue
            poly = _clip_poly_z_slab(poly, m_clip_hi, keep_ge=False)
            if len(poly) < 3:
                continue
            r_min_t, r_max_t = _origin_dist_to_convex_poly_2d([(p[0], p[1]) for p in poly])
            if r_min_t <= 1e-6:
                return _obstructed()
            if fi in face_r_min:
                if r_min_t < face_r_min[fi]:
                    face_r_min[fi] = r_min_t
                if r_max_t > face_r_max[fi]:
                    face_r_max[fi] = r_max_t
            else:
                face_r_min[fi] = r_min_t
                face_r_max[fi] = r_max_t
            z_lo_p = min(p[2] for p in poly)
            z_hi_p = max(p[2] for p in poly)
            if z_lo_p < wall_z_min:
                wall_z_min = z_lo_p
            if z_hi_p > wall_z_max:
                wall_z_max = z_hi_p

    if extra_wall_fids:
        if rim_tol > 0.0 and source_z_bounds is not None:
            # Also follow edge-connected inward exterior-rim walls (bridging flat counterbore shoulders)
            # in case oblique <f4 rounding shifts only part of a rim flare/step across [0.0, seg_len].
            src_zmin, src_zmax = source_z_bounds
            r_shoulder_max = min(r_capture, max(2.0 * exp_r, exp_r + max_bore_err_thr + 2.5))
            extra_wall_fids = _quantized_rim_wall_faces(
                extra_wall_fids | frozenset(face_r_min.keys()),
                cand_fids,
                f_weld,
                vx,
                vy,
                fn_nx,
                fn_ny,
                src_zmin,
                src_zmax,
                seg_len,
                z_tol,
                r_shoulder_max,
            )
        for fi in extra_wall_fids:
            i0, i1, i2 = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
            tri_pts = [
                (float(vx[i0]), float(vy[i0]), float(vz[i0])),
                (float(vx[i1]), float(vy[i1]), float(vz[i1])),
                (float(vx[i2]), float(vy[i2]), float(vz[i2])),
            ]
            poly = _clip_poly_z_slab(tri_pts, 0.0, keep_ge=True)
            if len(poly) < 3:
                continue
            poly = _clip_poly_z_slab(poly, seg_len, keep_ge=False)
            if len(poly) < 3:
                continue
            r_min_t, r_max_t = _origin_dist_to_convex_poly_2d([(p[0], p[1]) for p in poly])
            if r_min_t <= 1e-6:
                return _obstructed()
            if fi in face_r_min:
                if r_min_t < face_r_min[fi]:
                    face_r_min[fi] = r_min_t
                if r_max_t > face_r_max[fi]:
                    face_r_max[fi] = r_max_t
            else:
                face_r_min[fi] = r_min_t
                face_r_max[fi] = r_max_t
            z_lo_p = min(p[2] for p in poly)
            z_hi_p = max(p[2] for p in poly)
            if z_lo_p < wall_z_min:
                wall_z_min = z_lo_p
            if z_hi_p > wall_z_max:
                wall_z_max = z_hi_p

    if len(face_r_min) < 3:
        return _obstructed()

    # Verify axial bore-wall height spans the full required sleeve_height_mm (strictly _btol in float64).
    h_tol = _btol(sleeve_h) if rim_tol <= 0.0 else max(_btol(sleeve_h), 2.0 * rim_tol)
    if (wall_z_max - wall_z_min) < sleeve_h - h_tol:
        return _obstructed()

    # 4b. Unbounded-radius concentric floating-collar check across the FULL axial overlap of every other component!
    if comp_labels is not None and bore_cid is not None:
        bore_comp_mask = comp_labels == bore_cid
        bore_z_lo = min(0.0, float(fz_min[bore_comp_mask].min()))
        bore_z_hi = max(seg_len, float(fz_max[bore_comp_mask].max()))
        other_cids = _np_unique(comp_labels[~bore_comp_mask]).tolist()
        for ocid in other_cids:
            o_fids = _np_flatnonzero(comp_labels == ocid)
            if o_fids.size < 3:
                continue
            o_z_lo = float(fz_min[o_fids].min())
            o_z_hi = float(fz_max[o_fids].max())
            ov_lo = max(bore_z_lo, o_z_lo)
            ov_hi = min(bore_z_hi, o_z_hi)
            if ov_hi <= ov_lo + z_tol:
                continue
            o_ov_fids = o_fids[(fz_max[o_fids] >= ov_lo - z_tol) & (fz_min[o_fids] <= ov_hi + z_tol)]
            if o_ov_fids.size < 3:
                continue
            o_vids = _np_unique(f_weld[o_ov_fids].ravel())
            # Exact SO(2)/SE(3)-invariant angular-cone pre-filter: if all vertices lie strictly in a convex
            # angular sector of span < pi - 1e-4 (max cyclic gap > pi + 1e-4), the entire component convex hull
            # lies in that sector and cannot enclose >= pi - 1e-6 around the bore axis at any z.
            o_vx = vx[o_vids]
            o_vy = vy[o_vids]
            if float(_np_min(_np_hypot(o_vx, o_vy))) > 1e-9:
                o_th = _np_sort(_np_arctan2(o_vy, o_vx))
                if o_th.size >= 2:
                    o_gaps = _np_diff(o_th)
                    o_wrap_gap = float(o_th[0] + _MATH_TWO_PI - o_th[-1])
                    if max(float(_np_max(o_gaps)), o_wrap_gap) > _MATH_PI + 1e-4:
                        continue
            # Include exact z-coordinates where edges of o_ov_fids cross 0/45/90/135-deg lines so even
            # sheared/slanted detached rings cannot hide enclosure strictly between vertex z-levels.
            o_fc = f_weld[o_ov_fids]
            o_event_zs: List[np.ndarray] = [vz[o_vids]]
            o_diag_p = vx + vy
            o_diag_m = vx - vy
            for ea_k, eb_k in ((0, 1), (1, 2), (2, 0)):
                ia_e = o_fc[:, ea_k]
                ib_e = o_fc[:, eb_k]
                za_e = vz[ia_e]
                zb_e = vz[ib_e]
                for coord_arr in (vx, vy, o_diag_p, o_diag_m):
                    ca = coord_arr[ia_e]
                    cb = coord_arr[ib_e]
                    cr = (ca < 0.0) != (cb < 0.0)
                    if bool(_np_any(cr)):
                        dca = cb[cr] - ca[cr]
                        nz_d = _np_abs(dca) > 1e-18
                        if bool(_np_any(nz_d)):
                            t_cr = -ca[cr][nz_d] / dca[nz_d]
                            z_cr = za_e[cr][nz_d] + t_cr * (zb_e[cr][nz_d] - za_e[cr][nz_d])
                            o_event_zs.append(z_cr)
            o_intervals, _ = _build_z_event_intervals(_np_concatenate(o_event_zs), ov_lo, ov_hi, z_tol)
            if not o_intervals:
                continue
            oz_min = fz_min[o_ov_fids]
            oz_max = fz_max[o_ov_fids]
            n_o = int(o_ov_fids.size)
            o_ent = _np_argsort(oz_min).tolist()
            o_ext = _np_argsort(oz_max).tolist()
            o_ep = 0
            o_xp = 0
            o_act: set = set()
            for z_m, _, _, _ in o_intervals:
                while o_ep < n_o and float(oz_min[o_ent[o_ep]]) < z_m:
                    o_act.add(o_ent[o_ep])
                    o_ep += 1
                while o_xp < n_o and float(oz_max[o_ext[o_xp]]) <= z_m:
                    o_act.discard(o_ext[o_xp])
                    o_xp += 1
                if len(o_act) < 2:
                    continue
                act_o_fids = o_ov_fids[_np_asarray(sorted(o_act), dtype=_NP_INT64)]
                if _other_component_encloses_origin_at_z(
                    z_m,
                    other_fids=act_o_fids,
                    f_weld=f_weld,
                    vx=vx,
                    vy=vy,
                    vz=vz,
                    fn_nx=fn_nx,
                    fn_ny=fn_ny,
                ):
                    return _obstructed()

    r_min_val = min(face_r_min.values())
    r_max_val = max(face_r_max.values())

    # 5. Two-zone 3D cylinder clearance check against ANY intruding face (100% SE(3) invariant):
    #    (a) Interior [z1_lo, z1_hi] strictly enforces r_min_val - clear_tol (catches diaphragms,
    #        oblique piercing rods, and off-axis pins even under loose bore-radius tolerances).
    #    (b) Local approach/exit and any continuous tunnel beyond it enforce the allowable
    #        bore clearance envelope min(r_min_val, exp_r - max_bore_err_thr) - clear_tol so valid
    #        unstructured/marching-cubes/tapered through-bores pass while flush/blind/pinhole floors
    #        fail and distant cross-arch anatomy is not spuriously intersected.
    clear_tol = 1e-5 * max(1.0, r_min_val)
    r_clear_in = r_min_val - clear_tol
    z1_lo = z_tol
    z1_hi = seg_len - z_tol
    if r_clear_in > 0.0 and z1_hi > z1_lo:
        in_z1 = (fz_max >= z1_lo) & (fz_min <= z1_hi)
        in_xy1 = (
            (fx.max(axis=1) >= -r_clear_in)
            & (fx.min(axis=1) <= r_clear_in)
            & (fy.max(axis=1) >= -r_clear_in)
            & (fy.min(axis=1) <= r_clear_in)
        )
        for fi in _np_flatnonzero(in_z1 & in_xy1).tolist():
            i0, i1, i2 = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
            tri_pts = [
                (float(vx[i0]), float(vy[i0]), float(vz[i0])),
                (float(vx[i1]), float(vy[i1]), float(vz[i1])),
                (float(vx[i2]), float(vy[i2]), float(vz[i2])),
            ]
            poly = _clip_poly_z_slab(tri_pts, z1_lo, keep_ge=True)
            if len(poly) < 3:
                continue
            poly = _clip_poly_z_slab(poly, z1_hi, keep_ge=False)
            if len(poly) < 3:
                continue
            r_tri_min, _ = _origin_dist_to_convex_poly_2d([(p[0], p[1]) for p in poly])
            if r_tri_min < r_clear_in:
                return _obstructed()

    r_allow_env = exp_r - max_bore_err_thr
    if r_allow_env <= 0.0:
        r_allow_env = 0.5 * r_min_val
    r_clear_ext = min(r_min_val, r_allow_env) - clear_tol
    ext_margin = max(seg_len, 2.0 * exp_r)
    z2_lo = -ext_margin
    z2_hi = seg_len + ext_margin
    if r_clear_ext > 0.0:
        shell_mask = bore_comp_mask if (comp_labels is not None and bore_cid is not None) else None
        ext_z_lo = bore_z_lo if shell_mask is not None else float(fz_min.min())
        ext_z_hi = bore_z_hi if shell_mask is not None else float(fz_max.max())
        if ext_z_lo < z2_lo or ext_z_hi > z2_hi:
            seed_wall = frozenset(face_r_min.keys())
            r_neigh = max(3.0 * exp_r, r_max_val + 3.5)
            if ext_z_lo < z2_lo:
                z2_lo = -_continuous_exit_depth(
                    f_weld, seed_wall, shell_mask, vx, vy, -vz, r_neigh, ext_margin, z_tol
                )
            if ext_z_hi > z2_hi:
                z2_hi = seg_len + _continuous_exit_depth(
                    f_weld, seed_wall, shell_mask, vx, vy, vz - seg_len, r_neigh, ext_margin, z_tol
                )
        in_z2 = (fz_max >= z2_lo) & (fz_min <= z2_hi)
        in_xy2 = (
            (fx.max(axis=1) >= -r_clear_ext)
            & (fx.min(axis=1) <= r_clear_ext)
            & (fy.max(axis=1) >= -r_clear_ext)
            & (fy.min(axis=1) <= r_clear_ext)
        )
        for fi in _np_flatnonzero(in_z2 & in_xy2).tolist():
            i0, i1, i2 = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
            tri_pts = [
                (float(vx[i0]), float(vy[i0]), float(vz[i0])),
                (float(vx[i1]), float(vy[i1]), float(vz[i1])),
                (float(vx[i2]), float(vy[i2]), float(vz[i2])),
            ]
            poly = _clip_poly_z_slab(tri_pts, z2_lo, keep_ge=True)
            if len(poly) < 3:
                continue
            poly = _clip_poly_z_slab(poly, z2_hi, keep_ge=False)
            if len(poly) < 3:
                continue
            r_tri_min, _ = _origin_dist_to_convex_poly_2d([(p[0], p[1]) for p in poly])
            if r_tri_min < r_clear_ext:
                return _obstructed()

    wall_r_mids = [0.5 * (face_r_min[fi] + face_r_max[fi]) for fi in face_r_min]
    r_med_val = float(_np_median(_np_asarray(wall_r_mids, dtype=_NP_FLOAT64)))
    r_med_val = min(r_max_val, max(r_min_val, r_med_val))
    err_val = max(abs(r_min_val - exp_r), abs(r_max_val - exp_r))
    in_tol = err_val <= max_bore_err_thr + _btol(max_bore_err_thr)

    res = SleeveBoreMatchResult(
        site_id=sid,
        catalog_ref=cref,
        expected_bore_radius_mm=exp_r,
        measured_bore_min_radius_mm=_clean_zero(float(r_min_val)),
        measured_bore_max_radius_mm=_clean_zero(float(r_max_val)),
        measured_bore_median_radius_mm=_clean_zero(float(r_med_val)),
        bore_radius_error_mm=_clean_zero(float(err_val)),
        bore_open_and_unobstructed=True,
        bore_radius_within_tolerance=bool(in_tol),
        n_bore_wall_samples=int(len(face_r_min)),
    )
    return res, frozenset(face_r_min.keys()), bore_cid


def evaluate_guide_export_package_qc(
    guide_vertices_lps: Any,
    guide_faces: Any,
    *,
    embossed_label: EmbossedGuideLabelSpec,
    sleeve_bom: Sequence[GuideSleeveBomEntry],
    thresholds: GuideExportPackageThresholds,
    case_id: str = "EXP-46",
) -> GuideExportPackageQC:
    """Evaluate final pre-print surgical guide STL + embossed tag + sleeve BOM integrity QC.

    All coordinates are in ``CBCT_LPS`` (mm). Returns a self-verifying, tamper-evident
    :class:`GuideExportPackageQC` with deterministic ``mesh_sha256`` and ``manifest_sha256``.
    """
    return _EVAL_GUIDE_EXPORT_PACKAGE_QC_IMPL_BOUND(
        guide_vertices_lps,
        guide_faces,
        embossed_label=embossed_label,
        sleeve_bom=sleeve_bom,
        thresholds=thresholds,
        case_id=case_id,
    )


def _evaluate_guide_export_package_qc_impl(
    guide_vertices_lps: Any,
    guide_faces: Any,
    *,
    embossed_label: EmbossedGuideLabelSpec,
    sleeve_bom: Sequence[GuideSleeveBomEntry],
    thresholds: GuideExportPackageThresholds,
    case_id: str = "EXP-46",
    _skip_bore_indices: FrozenSet[int] = frozenset(),
) -> GuideExportPackageQC:
    clean_case_id = _guard_id(case_id, "case_id")
    if type(embossed_label) is not EmbossedGuideLabelSpec:
        raise GuideExportPackageError("embossed_label: INVALID_TYPE")
    label_dict = _validate_label_impl(embossed_label)

    if type(thresholds) is not GuideExportPackageThresholds:
        raise GuideExportPackageError("thresholds: INVALID_TYPE")
    th_dict = _validate_thresholds_impl(thresholds)

    if type(sleeve_bom) not in (tuple, list):
        raise GuideExportPackageError("sleeve_bom: MUST_BE_TUPLE_OR_LIST")
    if len(sleeve_bom) > _MAX_BOM_SLEEVES:
        raise GuideExportPackageError("sleeve_bom: TOO_MANY_ENTRIES")
    bom_list: List[GuideSleeveBomEntry] = []
    bom_dicts: List[Dict[str, Any]] = []
    seen_sids: set = set()
    for entry in sleeve_bom:
        if type(entry) is not GuideSleeveBomEntry:
            raise GuideExportPackageError("sleeve_bom: INVALID_ENTRY_TYPE")
        bd = _validate_bom_entry_impl(entry)
        dk = _normalize_dedup_key(bd["site_id"])
        if dk in seen_sids:
            raise GuideExportPackageError("sleeve_bom: DUPLICATE_SITE_ID")
        seen_sids.add(dk)
        bom_list.append(entry)
        bom_dicts.append(bd)

    if type(_skip_bore_indices) is not frozenset or not all(
        type(idx_s) is int and 0 <= idx_s < len(bom_dicts) for idx_s in _skip_bore_indices
    ):
        raise GuideExportPackageError("_skip_bore_indices: INVALID_SKIP_INDICES")

    v_raw = _coerce_vertices_n3(guide_vertices_lps, "guide_vertices_lps")
    f_raw = _coerce_faces_m3(guide_faces, int(v_raw.shape[0]), "guide_faces")
    mesh_sha256 = _compute_mesh_sha256(v_raw, f_raw)

    # Two-pass centroid recentering on referenced vertices for SE(3) 1000 mm invariance
    used_v = _np_unique(f_raw.ravel())
    v_ref = v_raw[used_v]
    c1 = v_ref.mean(axis=0)
    centroid = c1 + (v_ref - c1).mean(axis=0)
    v_centered = v_raw - centroid[None, :]

    # 1. SE(3)-invariant Euclidean vertex welding & topology / self-intersection / nested-shell gate
    v_weld, f_weld, collapsed_on_weld, used_v_w, weld_canon = _weld_vertices_se3_invariant(v_centered, f_raw)
    is_wt, n_si, signed_vol, comp_labels = _check_closed_manifold_and_volume(v_weld, f_weld, collapsed_on_weld)

    # 2. Binary STL float32 quantization safety gate (quantizes referenced world v_raw directly!)
    f32_col, f32_flp, f32_vfl, f32_safe, f32_ctx = _check_stl_float32_quantization(
        v_raw,
        f_raw,
        signed_vol,
        comp_labels,
        used_v=used_v_w,
        weld_canon=weld_canon,
        f_weld=f_weld,
        is_wt_f64=is_wt,
    )

    # 3. SE(3)-invariant 3D bounding extent (exact convex-hull / PCA 2D hull diameter)
    max_extent = _se3_invariant_max_extent_mm(v_weld)

    # 4. Continuous coaxial sleeve-bore verification + 1-to-1 distinct physical bore matching across BOM sites
    per_sleeve_results: List[SleeveBoreMatchResult] = []
    per_sleeve_dicts: List[Dict[str, Any]] = []
    valid_f_orig: Optional[np.ndarray] = None
    raw_matches_out: List[Tuple[SleeveBoreMatchResult, FrozenSet[int], Optional[int]]] = []
    if bom_dicts:
        t_w = v_weld[f_weld]
        fn_raw = _np_cross(t_w[:, 1] - t_w[:, 0], t_w[:, 2] - t_w[:, 0])
        fn_len = _np_norm(fn_raw, axis=1)
        valid_f = fn_len > 1e-12
        if bool(_np_any(valid_f)):
            valid_f_orig = _np_flatnonzero(valid_f)
            f_bvh = f_weld[valid_f]
            fn_unit = fn_raw[valid_f] / fn_len[valid_f, None]
            comp_labels_bvh = comp_labels[valid_f] if comp_labels is not None else None
            bvh = _TriangleBVH(v_weld, f_bvh)
            raw_matches: List[Tuple[SleeveBoreMatchResult, FrozenSet[int], Optional[int]]] = []
            skip_set = _skip_bore_indices
            for b_idx, bd in enumerate(bom_dicts):
                if b_idx in skip_set:
                    raw_matches.append((_make_obstructed_sleeve_result(bd), frozenset(), None))
                    continue
                raw_matches.append(
                    _evaluate_sleeve_bore(
                        bd,
                        v_weld=v_weld,
                        f_weld=f_bvh,
                        fn_unit=fn_unit,
                        comp_labels=comp_labels_bvh,
                        centroid=centroid,
                        bvh=bvh,
                        is_watertight=is_wt,
                        max_bore_err_thr=th_dict["max_bore_radius_error_mm"],
                    )
                )

            # Enforce strict 1-to-1 distinct physical bore assignment across BOM sites (SE(3)-invariant order).
            open_indices = [idx for idx, (rm, _, _) in enumerate(raw_matches) if rm.bore_open_and_unobstructed]
            if len(open_indices) > 1:
                wall_edges_map: Dict[int, FrozenSet[Tuple[int, int]]] = {}
                mids_map: Dict[int, np.ndarray] = {}
                for idx in open_indices:
                    _, wfids, _ = raw_matches[idx]
                    e_set = set()
                    for fi in wfids:
                        a_v, b_v, c_v = int(f_bvh[fi, 0]), int(f_bvh[fi, 1]), int(f_bvh[fi, 2])
                        e_set.add((a_v, b_v) if a_v < b_v else (b_v, a_v))
                        e_set.add((b_v, c_v) if b_v < c_v else (c_v, b_v))
                        e_set.add((c_v, a_v) if c_v < a_v else (a_v, c_v))
                    wall_edges_map[idx] = frozenset(e_set)
                    en_i = bom_dicts[idx]["entry_lps"]
                    ex_i = bom_dicts[idx]["exit_lps"]
                    mids_map[idx] = (
                        0.5 * (_np_array(en_i, dtype=_NP_FLOAT64) + _np_array(ex_i, dtype=_NP_FLOAT64)) - centroid
                    )

                def _bores_conflict(ia: int, ib: int) -> bool:
                    ra, wfa, cida = raw_matches[ia]
                    rb, wfb, cidb = raw_matches[ib]
                    if wfa & wfb:
                        return True
                    if wall_edges_map[ia] & wall_edges_map[ib]:
                        return True
                    if _bore_axes_cylinders_overlap(
                        bom_dicts[ia]["entry_lps"],
                        bom_dicts[ia]["exit_lps"],
                        float(ra.measured_bore_max_radius_mm or 0.0),
                        bom_dicts[ib]["entry_lps"],
                        bom_dicts[ib]["exit_lps"],
                        float(rb.measured_bore_max_radius_mm or 0.0),
                    ):
                        return True
                    # Same connected shell & continuous unobstructed 360-degree tunnel between midpoints
                    # across ALL vertex-free axial event intervals -> same physical through-bore.
                    if cida is not None and cida == cidb:
                        d_mid = mids_map[ib] - mids_map[ia]
                        d_norm = _math_hypot(float(d_mid[0]), float(d_mid[1]), float(d_mid[2]))
                        if d_norm > 1e-9:
                            _, ht_m = bvh.intersections(mids_map[ia], d_mid, mode="segment")
                            if ht_m.size == 0:
                                u_m = d_mid / d_norm
                                e1_m, e2_m = _orthonormal_basis(u_m)
                                rel_m = v_weld - mids_map[ia][None, :]
                                vz_m = rel_m @ u_m
                                vx_m = rel_m @ e1_m
                                vy_m = rel_m @ e2_m
                                z_tol_m = 1e-9 * max(1.0, d_norm)
                                r_cap_m = max(
                                    4.0 * max(bom_dicts[ia]["expected_bore_radius_mm"], bom_dicts[ib]["expected_bore_radius_mm"]),
                                    float(ra.measured_bore_max_radius_mm or 0.0)
                                    + float(rb.measured_bore_max_radius_mm or 0.0)
                                    + 6.0,
                                )
                                fz_m = vz_m[f_bvh]
                                fz_m_min = fz_m.min(axis=1)
                                fz_m_max = fz_m.max(axis=1)
                                fx_m = vx_m[f_bvh]
                                fy_m = vy_m[f_bvh]
                                cand_m = _np_flatnonzero(
                                    (fz_m_max >= -z_tol_m)
                                    & (fz_m_min <= d_norm + z_tol_m)
                                    & (fx_m.max(axis=1) >= -r_cap_m)
                                    & (fx_m.min(axis=1) <= r_cap_m)
                                    & (fy_m.max(axis=1) >= -r_cap_m)
                                    & (fy_m.min(axis=1) <= r_cap_m)
                                )
                                if cand_m.size >= 3:
                                    cand_vids_m = _np_unique(f_bvh[cand_m].ravel())
                                    z_ivs_m, cov_m = _build_z_event_intervals(
                                        vz_m[cand_vids_m], 0.0, d_norm, z_tol_m
                                    )
                                    if z_ivs_m and cov_m >= d_norm - max(1e-6, _btol(d_norm)):
                                        fn_nx_m = fn_unit @ e1_m
                                        fn_ny_m = fn_unit @ e2_m
                                        cm_zmin = fz_m_min[cand_m]
                                        cm_zmax = fz_m_max[cand_m]
                                        n_cm = int(cand_m.size)
                                        ent_m = _np_argsort(cm_zmin).tolist()
                                        ext_m = _np_argsort(cm_zmax).tolist()
                                        ep_m = 0
                                        xp_m = 0
                                        act_m: set = set()
                                        all_enclosed = True
                                        for z_mid_m, _, _, _ in z_ivs_m:
                                            while ep_m < n_cm and float(cm_zmin[ent_m[ep_m]]) < z_mid_m:
                                                act_m.add(ent_m[ep_m])
                                                ep_m += 1
                                            while xp_m < n_cm and float(cm_zmax[ext_m[xp_m]]) <= z_mid_m:
                                                act_m.discard(ext_m[xp_m])
                                                xp_m += 1
                                            if len(act_m) < 3:
                                                all_enclosed = False
                                                break
                                            act_fids_m = cand_m[_np_asarray(sorted(act_m), dtype=_NP_INT64)]
                                            sl_m = _check_bore_slice_2d(
                                                z_mid_m,
                                                cand_fids=act_fids_m,
                                                f_weld=f_bvh,
                                                vx=vx_m,
                                                vy=vy_m,
                                                vz=vz_m,
                                                fn_nx=fn_nx_m,
                                                fn_ny=fn_ny_m,
                                                comp_labels=comp_labels_bvh,
                                                r_capture=r_cap_m,
                                            )
                                            if sl_m is None or sl_m[1] != cida:
                                                all_enclosed = False
                                                break
                                        if all_enclosed:
                                            return True
                    return False

                ordered_open = sorted(
                    open_indices,
                    key=lambda idx: (0 if raw_matches[idx][0].bore_radius_within_tolerance else 1, idx),
                )
                accepted_open: List[int] = []
                rejected_dup: set = set()
                for idx in ordered_open:
                    if any(_bores_conflict(idx, acc) for acc in accepted_open):
                        rejected_dup.add(idx)
                    else:
                        accepted_open.append(idx)
                for idx in rejected_dup:
                    raw_matches[idx] = (_make_obstructed_sleeve_result(bom_dicts[idx]), frozenset(), None)

            raw_matches_out = raw_matches
            for res, _, _ in raw_matches:
                per_sleeve_results.append(res)
                per_sleeve_dicts.append(_validate_sleeve_match_impl(res))
        else:
            for bd in bom_dicts:
                res = _make_obstructed_sleeve_result(bd)
                per_sleeve_results.append(res)
                per_sleeve_dicts.append(_validate_sleeve_match_impl(res))

    # 4b. Exported binary STL <f4 dimensional-limit recheck (catches float32 rounding crossing tolerance/clearance limits!).
    if f32_safe and f32_ctx is not None:
        max_shift = float(f32_ctx["max_shift"])
        min_v = th_dict["min_mesh_volume_mm3"]
        max_v = th_dict["max_mesh_volume_mm3"]
        if (min_v - _btol(min_v) <= signed_vol <= max_v + _btol(max_v)):
            vol32_val = float(f32_ctx["vol32"])
            if vol32_val < min_v - _btol(min_v) or vol32_val > max_v + _btol(max_v):
                f32_safe = False

        max_ext_thr = th_dict["max_bbox_extent_mm"]
        if f32_safe and max_extent <= max_ext_thr + _btol(max_ext_thr):
            if max_extent + 2.05 * max_shift > max_ext_thr + _btol(max_ext_thr):
                ext32_val = _se3_invariant_max_extent_mm(f32_ctx["v32_wc"])
                if ext32_val > max_ext_thr + _btol(max_ext_thr):
                    f32_safe = False

        max_br_thr = th_dict["max_bore_radius_error_mm"]
        if f32_safe and per_sleeve_results:
            # Recheck ALL open in-tolerance sleeves whenever max_shift > 0.0 so sloped-rim
            # (|dr/dz| >> 1) and clearance <f4 crossings can never bypass the <f4 gate.
            recheck_idxs = [
                idx
                for idx, res in enumerate(per_sleeve_results)
                if res.bore_open_and_unobstructed and res.bore_radius_within_tolerance
            ]
            if recheck_idxs:
                v32_wc = f32_ctx["v32_wc"]
                f32_w = f32_ctx["f32_w"]
                c32_w = f32_ctx["c32_w"]
                comp32 = f32_ctx["comp_labels32"]
                t32_w = v32_wc[f32_w]
                fn32_raw = _np_cross(t32_w[:, 1] - t32_w[:, 0], t32_w[:, 2] - t32_w[:, 0])
                fn32_len = _np_norm(fn32_raw, axis=1)
                valid32_f = fn32_len > 1e-12
                if not bool(_np_any(valid32_f)):
                    f32_safe = False
                else:
                    f32_bvh = f32_w[valid32_f]
                    fn32_unit = fn32_raw[valid32_f] / fn32_len[valid32_f, None]
                    comp32_bvh = comp32[valid32_f] if comp32 is not None else None
                    bvh32 = _TriangleBVH(v32_wc, f32_bvh)
                    orig_to_f32_bvh = _np_full(int(f32_w.shape[0]), -1, dtype=_NP_INT64)
                    orig_to_f32_bvh[valid32_f] = _np_arange(int(f32_bvh.shape[0]), dtype=_NP_INT64)
                    d_cent32 = c32_w - centroid
                    for idx in recheck_idxs:
                        rim_tol_f32 = 0.0
                        extra_wf32: Optional[FrozenSet[int]] = None
                        source_z_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
                        if valid_f_orig is not None and idx < len(raw_matches_out):
                            w_fids64 = raw_matches_out[idx][1]
                            if w_fids64:
                                orig_fids_arr = valid_f_orig[_np_asarray(sorted(w_fids64), dtype=_NP_INT64)]
                                f32_mapped = orig_to_f32_bvh[orig_fids_arr]
                                if bool(_np_any(f32_mapped < 0)):
                                    f32_safe = False
                                    break
                                extra_wf32 = frozenset(int(x) for x in f32_mapped.tolist())
                                u_t32, seg_len32 = _scaled_delta_unit_and_length(
                                    bom_dicts[idx]["entry_lps"],
                                    bom_dicts[idx]["exit_lps"],
                                    f"sleeve[{bom_dicts[idx]['site_id']}].axis",
                                )
                                u_v32 = _np_array(u_t32, dtype=_NP_FLOAT64)
                                dp_tri = (
                                    v32_wc[f32_w[orig_fids_arr]] - v_weld[f_weld[orig_fids_arr]]
                                ) + d_cent32[None, None, :]
                                max_wall_dz = float(_np_max(_np_abs(_np_einsum("ijk,k->ij", dp_tri, u_v32))))
                                z_tol32 = 1e-9 * max(1.0, seg_len32)
                                if max_wall_dz > z_tol32:
                                    rim_tol_f32 = min(0.001 * seg_len32, max_wall_dz + z_tol32)
                                    p_en64 = _np_array(bom_dicts[idx]["entry_lps"], dtype=_NP_FLOAT64) - centroid
                                    source_z = ((v_weld - p_en64[None, :]) @ u_v32)[f_weld[valid32_f]]
                                    source_z_bounds = (source_z.min(axis=1), source_z.max(axis=1))
                        res32, _, _ = _evaluate_sleeve_bore(
                            bom_dicts[idx],
                            v_weld=v32_wc,
                            f_weld=f32_bvh,
                            fn_unit=fn32_unit,
                            comp_labels=comp32_bvh,
                            centroid=c32_w,
                            bvh=bvh32,
                            is_watertight=is_wt,
                            max_bore_err_thr=max_br_thr,
                            rim_tol_override=rim_tol_f32,
                            extra_wall_fids=extra_wf32,
                            source_z_bounds=source_z_bounds,
                        )
                        if (not res32.bore_open_and_unobstructed) or (not res32.bore_radius_within_tolerance):
                            f32_safe = False
                            break

    n_bom = len(bom_dicts)
    n_open_matched = sum(
        1 for row in per_sleeve_dicts if row["bore_open_and_unobstructed"] and row["bore_radius_within_tolerance"]
    )
    open_errs = [row["bore_radius_error_mm"] for row in per_sleeve_dicts if row["bore_open_and_unobstructed"]]
    max_bore_err: Optional[float] = _clean_zero(float(max(open_errs))) if open_errs else None

    reasons_tuple, passed, status_str = _evaluate_verdict(
        is_watertight_manifold=is_wt,
        n_self_intersections=n_si,
        stl_float32_safe=f32_safe,
        mesh_volume_mm3=signed_vol,
        max_extent_mm=max_extent,
        n_bom_sleeves=n_bom,
        per_sleeve_dicts=per_sleeve_dicts,
        label_dict=label_dict,
        th_dict=th_dict,
    )

    manifest_core = _build_manifest_core_dict(
        case_id=clean_case_id,
        label_dict=label_dict,
        bom_dicts=bom_dicts,
        th_dict=th_dict,
        per_sleeve_dicts=per_sleeve_dicts,
        n_vertices_raw=int(v_raw.shape[0]),
        n_vertices_welded=int(v_weld.shape[0]),
        n_faces=int(f_raw.shape[0]),
        is_watertight_manifold=is_wt,
        n_self_intersections=n_si,
        stl_float32_collapsed_faces=f32_col,
        stl_float32_normal_flips=f32_flp,
        stl_float32_volume_sign_flipped=f32_vfl,
        stl_float32_safe=f32_safe,
        mesh_volume_mm3=_clean_zero(float(signed_vol)),
        max_extent_mm=_clean_zero(float(max_extent)),
        n_bom_sleeves=n_bom,
        n_open_matched_sleeves=n_open_matched,
        max_bore_radius_error_mm=max_bore_err,
        mesh_sha256=mesh_sha256,
        status=status_str,
        passed=passed,
        failure_reasons=reasons_tuple,
    )

    # Validate entire manifest payload (replacing verified 64-hex digests so random hex bytes never false-trigger)
    check_manifest = dict(manifest_core)
    check_manifest["mesh_sha256"] = "sha256_verified"
    try:
        _validate_clean_nested_payload(
            check_manifest,
            max_nodes=_PAYLOAD_MAX_NODES,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageError(str(exc)) from None

    manifest_sha256 = _canon_manifest_sha256(manifest_core)

    return GuideExportPackageQC(
        case_id=clean_case_id,
        embossed_label=embossed_label,
        sleeve_bom=tuple(bom_list),
        thresholds=thresholds,
        per_sleeve=tuple(per_sleeve_results),
        n_vertices_raw=int(v_raw.shape[0]),
        n_vertices_welded=int(v_weld.shape[0]),
        n_faces=int(f_raw.shape[0]),
        is_watertight_manifold=is_wt,
        n_self_intersections=n_si,
        stl_float32_collapsed_faces=f32_col,
        stl_float32_normal_flips=f32_flp,
        stl_float32_volume_sign_flipped=f32_vfl,
        stl_float32_safe=f32_safe,
        mesh_volume_mm3=_clean_zero(float(signed_vol)),
        max_extent_mm=_clean_zero(float(max_extent)),
        n_bom_sleeves=n_bom,
        n_open_matched_sleeves=n_open_matched,
        max_bore_radius_error_mm=max_bore_err,
        mesh_sha256=mesh_sha256,
        manifest_sha256=manifest_sha256,
        status=status_str,
        passed=passed,
        failure_reasons=reasons_tuple,
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        printer_calibration_verified=False,
        phi_free=True,
        not_for_clinical_use=True,
    )


_EVAL_GUIDE_EXPORT_PACKAGE_QC_IMPL_BOUND = _evaluate_guide_export_package_qc_impl
