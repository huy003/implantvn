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
  winding number, and continuous coaxial triangle-to-axis bore clearance.
- Binary STL float32 quantization safety gate (``np.asarray(v, dtype=np.float32)``)
  detecting collapsed faces, normal flips (``dot(n64, n32) <= 0``), and volume-sign
  reversals that occur during binary STL export.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 / dataclass-dict /
  closed-failure-reason guards directly from ``ivn.phi_f06_guard`` bound at module load
  (zero duplicated regexes) and exact Möller self-intersection / BVH from
  ``ivn.mesh_selfint``.
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping, Sequence as _AbcSequence
from dataclasses import dataclass, fields as _dc_fields
import hashlib
import json
import math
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

_json_dumps = json.dumps
_sha256 = hashlib.sha256
_struct_pack = struct.pack
_unicodedata_normalize = unicodedata.normalize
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
_np_minimum = np.minimum
_np_maximum = np.maximum
_np_sum = np.sum
_np_max = np.max
_np_min = np.min
_np_abs = np.abs
_np_diff = np.diff
_np_arctan2 = np.arctan2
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


def _compute_manifest_sha256(manifest_core: Dict[str, Any]) -> str:
    encoded = _json_dumps(
        manifest_core,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    ).encode("utf-8")
    return _sha256(encoded).hexdigest()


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
    exp_manifest_sha = _compute_manifest_sha256(core)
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
) -> Tuple[int, int, bool, bool]:
    """Simulate binary STL ``<f4`` vertex quantization on referenced vertices.

    Detects collapsed faces, normal flips (``dot(n64, n32) <= 0``), global/per-component
    volume-sign reversals, unwelded midpoint seam cracking, and ``<f4``-induced self-intersections
    or manifold breakdown while ignoring unreferenced outlier vertices.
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
        return int(f_raw.shape[0]), 0, True, False

    v32_64 = v32_u.astype(_NP_FLOAT64)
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
    vol_sign_flip = bool((vol64 > 1e-12 and vol32 <= 0.0) or (vol64 < -1e-12 and vol32 >= 0.0))

    # Also catch per-component float32 pancake collapse or volume-sign reversal on closed multi-shell meshes
    if (not vol_sign_flip) and comp_labels is not None and comp_labels.shape[0] == f_u.shape[0]:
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

    f32_topo_ok = True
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
                    wt32, si32, _, _ = _check_closed_manifold_and_volume(v32_wc, f32_w, col32)
                    if (not wt32) or si32 > 0:
                        f32_topo_ok = False
                else:
                    try:
                        si32, _ = _self_intersections(v32_wc, f32_w, backend="numpy", check_patch=True)
                        if int(si32) > 0:
                            f32_topo_ok = False
                    except (ValueError, TypeError):
                        f32_topo_ok = False

    safe = (n_col == 0) and (n_flp == 0) and (not vol_sign_flip) and f32_topo_ok
    return n_col, n_flp, vol_sign_flip, safe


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
    """Exact 2D planar-arrangement visibility sweep at slice ``z = z_s``.

    Verifies continuous 360-degree inward bore enclosure with zero open-air wedges, zero
    silhouette radial jump discontinuities, single connected bore component, and zero
    concentric detached outer shells enclosing the bore axis.
    """
    fc = f_weld[cand_fids]
    fz_c = vz[fc]
    above = fz_c > z_s
    n_ab = above.sum(axis=1)
    straddle_idx = _np_flatnonzero((n_ab == 1) | (n_ab == 2))
    if straddle_idx.size < 3:
        return None

    seg_ax_l: List[float] = []
    seg_ay_l: List[float] = []
    seg_bx_l: List[float] = []
    seg_by_l: List[float] = []
    seg_nx_l: List[float] = []
    seg_ny_l: List[float] = []
    seg_fi_l: List[int] = []
    seg_cid_l: List[int] = []
    end_thetas: List[float] = []

    seg_len_min = 1e-13 * max(1.0, r_capture)
    for local_i in straddle_idx.tolist():
        fi = int(cand_fids[local_i])
        tri_idx = (int(fc[local_i, 0]), int(fc[local_i, 1]), int(fc[local_i, 2]))
        ab_t = (bool(above[local_i, 0]), bool(above[local_i, 1]), bool(above[local_i, 2]))
        if int(n_ab[local_i]) == 1:
            lone_k = 0 if ab_t[0] else (1 if ab_t[1] else 2)
        else:
            lone_k = 0 if (not ab_t[0]) else (1 if (not ab_t[1]) else 2)
        o1_k = (lone_k + 1) % 3
        o2_k = (lone_k + 2) % 3
        i_l, i_1, i_2 = tri_idx[lone_k], tri_idx[o1_k], tri_idx[o2_k]

        # Canonical vertex-index order ensures bit-identical intersection coordinates across shared edges.
        pts_e: List[Tuple[float, float]] = []
        for u_i, v_i in ((i_l, i_1), (i_l, i_2)):
            if u_i > v_i:
                u_i, v_i = v_i, u_i
            zu, zv = float(vz[u_i]), float(vz[v_i])
            dz_e = zv - zu
            if dz_e == 0.0:
                t_e = 0.0
            else:
                t_e = max(0.0, min(1.0, (z_s - zu) / dz_e))
            px = float(vx[u_i]) + t_e * (float(vx[v_i]) - float(vx[u_i]))
            py = float(vy[u_i]) + t_e * (float(vy[v_i]) - float(vy[u_i]))
            pts_e.append((px, py))

        ax, ay = pts_e[0]
        bx, by = pts_e[1]
        if _math_hypot(bx - ax, by - ay) <= seg_len_min:
            continue

        r_seg = _dist_origin_to_seg_2d(ax, ay, bx, by)
        if r_seg <= 1e-6:
            return None
        if r_seg > r_capture:
            continue

        seg_ax_l.append(ax)
        seg_ay_l.append(ay)
        seg_bx_l.append(bx)
        seg_by_l.append(by)
        seg_nx_l.append(float(fn_nx[fi]))
        seg_ny_l.append(float(fn_ny[fi]))
        seg_fi_l.append(fi)
        seg_cid_l.append(int(comp_labels[fi]) if comp_labels is not None else 0)
        end_thetas.append(_math_atan2(ay, ax))
        end_thetas.append(_math_atan2(by, bx))

    m_seg = len(seg_fi_l)
    if m_seg < 3:
        return None

    # Deduplicate endpoint angles cyclically (100% SO(2) invariant).
    end_thetas.sort()
    dedup_th: List[float] = [end_thetas[0]]
    ang_eps = 1e-11
    for th in end_thetas[1:]:
        if th - dedup_th[-1] > ang_eps:
            dedup_th.append(th)
    while len(dedup_th) > 1 and (dedup_th[0] + _MATH_TWO_PI) - dedup_th[-1] <= ang_eps:
        dedup_th.pop()
    n_w = len(dedup_th)
    if n_w < 3:
        return None

    th0_arr = _np_asarray(dedup_th, dtype=_NP_FLOAT64)
    th1_arr = _np_empty(n_w, dtype=_NP_FLOAT64)
    th1_arr[:-1] = th0_arr[1:]
    th1_arr[-1] = th0_arr[0] + _MATH_TWO_PI
    dth_arr = th1_arr - th0_arr
    th_mid = 0.5 * (th0_arr + th1_arr)
    dx_arr = _np_asarray([_math_cos(float(t)) for t in th_mid], dtype=_NP_FLOAT64)
    dy_arr = _np_asarray([_math_sin(float(t)) for t in th_mid], dtype=_NP_FLOAT64)

    seg_ax = _np_asarray(seg_ax_l, dtype=_NP_FLOAT64)
    seg_ay = _np_asarray(seg_ay_l, dtype=_NP_FLOAT64)
    seg_bx = _np_asarray(seg_bx_l, dtype=_NP_FLOAT64)
    seg_by = _np_asarray(seg_by_l, dtype=_NP_FLOAT64)
    seg_nx = _np_asarray(seg_nx_l, dtype=_NP_FLOAT64)
    seg_ny = _np_asarray(seg_ny_l, dtype=_NP_FLOAT64)
    seg_cid = _np_asarray(seg_cid_l, dtype=_NP_INT64)

    # Chunked exact vectorized ray-segment visibility across all elementary angular wedges.
    best_k = _np_empty(n_w, dtype=_NP_INT64)
    slice_bore_cid: Optional[int] = None
    other_inward_ang: Dict[int, float] = {}
    slice_wall_fids: set = set()
    r_slice_min = _MATH_INF
    r_slice_max = 0.0

    chunk = 256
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
        px = seg_ax[None, :] + s * (seg_bx[None, :] - seg_ax[None, :])
        py = seg_ay[None, :] + s * (seg_by[None, :] - seg_ay[None, :])
        t_hit = px * dx + py * dy
        valid = strad & (t_hit > 0.0) & (t_hit <= r_capture)
        t_masked = _np_where(valid, t_hit, _MATH_INF)
        k_min = t_masked.argmin(axis=1)

        for loc in range(w1 - w0):
            wj = w0 + loc
            kb = int(k_min[loc])
            tb = float(t_masked[loc, kb])
            if not _math_isfinite(tb):
                # Open-air angular wedge -> bore is NOT continuously 360-degree enclosed!
                return None
            # Closest visible boundary must face INWARD toward bore axis.
            inw = -(float(seg_nx[kb]) * float(dx_arr[wj]) + float(seg_ny[kb]) * float(dy_arr[wj]))
            if inw <= 0.5:
                return None
            cid_b = int(seg_cid[kb])
            if slice_bore_cid is None:
                slice_bore_cid = cid_b
            elif cid_b != slice_bore_cid:
                return None

            best_k[wj] = kb
            slice_wall_fids.add(seg_fi_l[kb])

            # Check behind closest bore wall for any concentric detached shell (other component enclosing axis).
            if comp_labels is not None:
                behind_mask = valid[loc] & (t_hit[loc] > tb + 1e-9) & (seg_cid != cid_b)
                if bool(_np_any(behind_mask)):
                    b_idxs = _np_flatnonzero(behind_mask)
                    d_w = float(dth_arr[wj])
                    seen_cids_wedge: set = set()
                    for bi in b_idxs.tolist():
                        ocid = int(seg_cid[bi])
                        if ocid in seen_cids_wedge:
                            continue
                        inw_o = -(float(seg_nx[bi]) * float(dx_arr[wj]) + float(seg_ny[bi]) * float(dy_arr[wj]))
                        if inw_o > 0.0:
                            seen_cids_wedge.add(ocid)
                            other_inward_ang[ocid] = other_inward_ang.get(ocid, 0.0) + d_w

    if comp_labels is not None:
        for ang_sum in other_inward_ang.values():
            if ang_sum >= _MATH_PI - 1e-6:
                return None

    # Verify closed continuous radial profile across all adjacent wedges (zero silhouette jumps!).
    r_starts = _np_empty(n_w, dtype=_NP_FLOAT64)
    r_ends = _np_empty(n_w, dtype=_NP_FLOAT64)
    for wj in range(n_w):
        kb = int(best_k[wj])
        ax, ay = float(seg_ax[kb]), float(seg_ay[kb])
        bx, by = float(seg_bx[kb]), float(seg_by[kb])
        for edge_idx, th_e in ((0, float(th0_arr[wj])), (1, float(th1_arr[wj]))):
            ex_d, ey_d = _math_cos(th_e), _math_sin(th_e)
            cA_e = ax * ey_d - ay * ex_d
            cB_e = bx * ey_d - by * ex_d
            den_e = cA_e - cB_e
            if abs(den_e) <= 1e-18:
                s_e = 0.0 if abs(cA_e) <= abs(cB_e) else 1.0
            else:
                s_e = max(0.0, min(1.0, cA_e / den_e))
            rx_e = ax + s_e * (bx - ax)
            ry_e = ay + s_e * (by - ay)
            r_e = _math_hypot(rx_e, ry_e)
            if edge_idx == 0:
                r_starts[wj] = r_e
            else:
                r_ends[wj] = r_e
        r_seg_w = _dist_origin_to_seg_2d(ax, ay, bx, by)
        if r_seg_w < r_slice_min:
            r_slice_min = r_seg_w
        r_max_w = max(float(r_starts[wj]), float(r_ends[wj]))
        if r_max_w > r_slice_max:
            r_slice_max = r_max_w

    for wj in range(n_w):
        r_prev = float(r_ends[(wj - 1) % n_w])
        r_cur = float(r_starts[wj])
        if abs(r_cur - r_prev) > max(1e-4, 1e-4 * max(r_cur, r_prev)):
            return None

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
) -> SleeveBoreMatchResult:
    """Continuous full-length coaxial sleeve-bore openness, enclosure & radial match check (SE(3) 1000 mm invariant)."""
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

    def _obstructed() -> SleeveBoreMatchResult:
        return SleeveBoreMatchResult(
            site_id=sid,
            catalog_ref=cref,
            expected_bore_radius_mm=exp_r,
            measured_bore_min_radius_mm=None,
            measured_bore_max_radius_mm=None,
            measured_bore_median_radius_mm=None,
            bore_radius_error_mm=None,
            bore_open_and_unobstructed=False,
            bore_radius_within_tolerance=False,
            n_bore_wall_samples=0,
        )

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

    # 1. Exact centerline obstruction check slightly past BOTH entry & exit (catches flush blind-hole caps!).
    eps_ext = min(0.01 * seg_len, 0.05)
    ray_o = p_en - eps_ext * u_vec
    ray_d = (seg_len + 2.0 * eps_ext) * u_vec
    if not _np_all(_np_isfinite(ray_d)) or float(_np_max(_np_abs(ray_d))) < 1e-9:
        return _obstructed()
    _, hit_t = bvh.intersections(ray_o, ray_d, mode="segment")
    if hit_t.size > 0:
        return _obstructed()

    # 2. Exact winding-number solid check on watertight meshes (including flush & just-outside entry/exit!).
    if is_watertight:
        tri_a = v_weld[f_weld[:, 0]]
        tri_b = v_weld[f_weld[:, 1]]
        tri_c = v_weld[f_weld[:, 2]]
        z_probes = (
            -0.5 * eps_ext,
            0.0,
            0.25 * seg_len,
            0.50 * seg_len,
            0.75 * seg_len,
            seg_len,
            seg_len + 0.5 * eps_ext,
        )
        for zp in z_probes:
            pt = p_en + zp * u_vec
            wn = _winding_number_point(pt, tri_a, tri_b, tri_c)
            if wn >= 0.5:
                return _obstructed()

    # 3. Full-length cylindrical candidate selection using exact conservative 3D AABB (NO vertex-distance bias!).
    e1, e2 = _orthonormal_basis(u_vec)
    rel = v_weld - p_en[None, :]
    vz = rel @ u_vec
    vx = rel @ e1
    vy = rel @ e2
    eps_z = min(0.01 * seg_len, 0.05)
    z_slab_lo = -eps_z
    z_slab_hi = seg_len + eps_z

    fz = vz[f_weld]
    in_slab = (fz.max(axis=1) >= z_slab_lo) & (fz.min(axis=1) <= z_slab_hi)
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

    # 4. Exact 11-slice 2D planar-arrangement 360-degree enclosure, continuity & concentric-shell verification.
    fn_nx = fn_unit @ e1
    fn_ny = fn_unit @ e2
    slice_fracs = (0.001, 0.02, 0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 0.98, 0.999)
    slice_wall_fids: set = set()
    bore_cid: Optional[int] = None
    r_slice_min = _MATH_INF

    for frac in slice_fracs:
        sl = _check_bore_slice_2d(
            frac * seg_len,
            cand_fids=cand_fids,
            f_weld=f_weld,
            vx=vx,
            vy=vy,
            vz=vz,
            fn_nx=fn_nx,
            fn_ny=fn_ny,
            comp_labels=comp_labels,
            r_capture=r_capture,
        )
        if sl is None:
            return _obstructed()
        w_fids, s_cid, r_smin, _ = sl
        if comp_labels is not None:
            if bore_cid is None:
                bore_cid = s_cid
            elif s_cid != bore_cid:
                return _obstructed()
        slice_wall_fids.update(w_fids)
        if r_smin < r_slice_min:
            r_slice_min = r_smin

    if not _math_isfinite(r_slice_min) or r_slice_min <= 1e-6:
        return _obstructed()

    # 4b. Unbounded-radius concentric floating-collar check (even if an outer oversized bore has r > r_capture!).
    if comp_labels is not None and bore_cid is not None:
        other_mask = in_slab & (comp_labels != bore_cid)
        if bool(_np_any(other_mask)):
            z_mid = 0.5 * seg_len
            for ocid in _np_unique(comp_labels[other_mask]).tolist():
                o_fids = _np_flatnonzero(in_slab & (comp_labels == ocid))
                if o_fids.size < 3:
                    continue
                fx_o = fx[o_fids]
                fy_o = fy[o_fids]
                if float(fx_o.min()) < 0.0 < float(fx_o.max()) and float(fy_o.min()) < 0.0 < float(fy_o.max()):
                    if _other_component_encloses_origin_at_z(
                        z_mid,
                        other_fids=o_fids,
                        f_weld=f_weld,
                        vx=vx,
                        vy=vy,
                        vz=vz,
                        fn_nx=fn_nx,
                        fn_ny=fn_ny,
                    ):
                        return _obstructed()

    # 5. Continuous full-length 3D triangle clearance & bore-wall radius/height aggregation across [-eps_z, L + eps_z].
    wall_r_mins: List[float] = []
    wall_r_maxs: List[float] = []
    wall_r_mids: List[float] = []
    wall_thetas: List[float] = []
    wall_z_min = _MATH_INF
    wall_z_max = -_MATH_INF

    for fi in cand_fids.tolist():
        i0, i1, i2 = int(f_weld[fi, 0]), int(f_weld[fi, 1]), int(f_weld[fi, 2])
        tri_pts = [
            (float(vx[i0]), float(vy[i0]), float(vz[i0])),
            (float(vx[i1]), float(vy[i1]), float(vz[i1])),
            (float(vx[i2]), float(vy[i2]), float(vz[i2])),
        ]
        # Full extended slab [-eps_z, seg_len + eps_z] catches flush/near-flush caps & between-slice diaphragms/pins.
        poly_ext = _clip_poly_z_slab(tri_pts, z_slab_lo, keep_ge=True)
        if len(poly_ext) < 3:
            continue
        poly_ext = _clip_poly_z_slab(poly_ext, z_slab_hi, keep_ge=False)
        if len(poly_ext) < 3:
            continue

        poly_ext_xy = [(p[0], p[1]) for p in poly_ext]
        r_min_ext, _ = _origin_dist_to_convex_poly_2d(poly_ext_xy)
        if r_min_ext > r_capture:
            continue
        if r_min_ext <= 1e-6:
            return _obstructed()

        if comp_labels is not None and bore_cid is not None and int(comp_labels[fi]) != bore_cid:
            # Another connected shell intruding inside the open bore anywhere in [-eps_z, L + eps_z]!
            if r_min_ext < r_slice_min - 1e-5 * max(1.0, r_slice_min):
                return _obstructed()
            continue

        cx_e = sum(p[0] for p in poly_ext) / len(poly_ext)
        cy_e = sum(p[1] for p in poly_ext) / len(poly_ext)
        cr_e = _math_hypot(cx_e, cy_e)
        if cr_e <= 1e-9:
            return _obstructed()

        nx_f = float(fn_nx[fi])
        ny_f = float(fn_ny[fi])
        inward_cos_e = -(nx_f * cx_e + ny_f * cy_e) / cr_e

        z_min_e = min(p[2] for p in poly_ext)
        z_max_e = max(p[2] for p in poly_ext)
        if inward_cos_e <= 0.5:
            # Non-inward face (end cap, diaphragm, baffle, or side face of protrusion) penetrating strictly inside bore!
            if z_min_e > 0.001 * seg_len and z_max_e < 0.999 * seg_len:
                if r_min_ext < r_slice_min - 1e-5 * max(1.0, r_slice_min):
                    return _obstructed()
            else:
                if r_min_ext < r_slice_min - 1e-4 * max(1.0, r_slice_min):
                    return _obstructed()
            continue

        # Measure true bore wall over exact [0.0, seg_len] span.
        poly = _clip_poly_z_slab(tri_pts, 0.0, keep_ge=True)
        if len(poly) < 3:
            continue
        poly = _clip_poly_z_slab(poly, seg_len, keep_ge=False)
        if len(poly) < 3:
            continue

        poly_xy = [(p[0], p[1]) for p in poly]
        r_min_t, r_max_t = _origin_dist_to_convex_poly_2d(poly_xy)
        if r_min_t > r_capture:
            continue
        if r_min_t <= 1e-6:
            return _obstructed()

        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        cz = sum(p[2] for p in poly) / len(poly)
        cr = _math_hypot(cx, cy)
        if cr <= 1e-9:
            return _obstructed()

        if fi not in slice_wall_fids:
            # Check line-of-sight unobstructed from clipped centroid to bore axis for between-slice wall faces.
            p_c_w = p_en + cx * e1 + cy * e2 + cz * u_vec
            p_ax_w = p_en + cz * u_vec
            seg_dir = p_ax_w - p_c_w
            seg_norm = _math_hypot(float(seg_dir[0]), float(seg_dir[1]), float(seg_dir[2]))
            if seg_norm <= 1e-9 or float(_np_max(_np_abs(seg_dir))) <= 1e-12:
                return _obstructed()
            eps_t = min(1e-3, 1e-4 / seg_norm)
            h_ids, h_ts = bvh.intersections(p_c_w, seg_dir, mode="segment")
            if bool(_np_any((h_ids != fi) & (h_ts > eps_t) & (h_ts < 1.0 - 1e-7))):
                continue

        wall_r_mins.append(r_min_t)
        wall_r_maxs.append(r_max_t)
        wall_r_mids.append(0.5 * (r_min_t + r_max_t))
        wall_thetas.append(_math_atan2(cy, cx))
        z_lo_p = min(p[2] for p in poly)
        z_hi_p = max(p[2] for p in poly)
        if z_lo_p < wall_z_min:
            wall_z_min = z_lo_p
        if z_hi_p > wall_z_max:
            wall_z_max = z_hi_p

    if len(wall_r_mins) < 3:
        return _obstructed()

    # Verify axial bore-wall height spans the full required sleeve_height_mm.
    if (wall_z_max - wall_z_min) < sleeve_h - max(1e-6, _btol(sleeve_h)):
        return _obstructed()

    # Belt-and-suspenders SO(3)-invariant azimuthal gap check using explicit +2*pi wrap (NEVER % (2*pi)!).
    wall_thetas.sort()
    n_th = len(wall_thetas)
    max_gap_ang = (wall_thetas[0] + _MATH_TWO_PI) - wall_thetas[-1]
    for k in range(n_th - 1):
        gap = wall_thetas[k + 1] - wall_thetas[k]
        if gap > max_gap_ang:
            max_gap_ang = gap
    if max_gap_ang >= _MATH_PI - 1e-6:
        return _obstructed()

    r_min_val = min(wall_r_mins)
    r_max_val = max(wall_r_maxs)
    r_med_val = float(_np_median(_np_asarray(wall_r_mids, dtype=_NP_FLOAT64)))
    r_med_val = min(r_max_val, max(r_min_val, r_med_val))
    err_val = max(abs(r_min_val - exp_r), abs(r_max_val - exp_r))
    in_tol = err_val <= max_bore_err_thr + _btol(max_bore_err_thr)

    return SleeveBoreMatchResult(
        site_id=sid,
        catalog_ref=cref,
        expected_bore_radius_mm=exp_r,
        measured_bore_min_radius_mm=_clean_zero(float(r_min_val)),
        measured_bore_max_radius_mm=_clean_zero(float(r_max_val)),
        measured_bore_median_radius_mm=_clean_zero(float(r_med_val)),
        bore_radius_error_mm=_clean_zero(float(err_val)),
        bore_open_and_unobstructed=True,
        bore_radius_within_tolerance=bool(in_tol),
        n_bore_wall_samples=int(len(wall_r_mins)),
    )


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
    f32_col, f32_flp, f32_vfl, f32_safe = _check_stl_float32_quantization(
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

    # 4. Continuous coaxial sleeve-bore verification for every BOM entry
    per_sleeve_results: List[SleeveBoreMatchResult] = []
    per_sleeve_dicts: List[Dict[str, Any]] = []
    if bom_dicts:
        t_w = v_weld[f_weld]
        fn_raw = _np_cross(t_w[:, 1] - t_w[:, 0], t_w[:, 2] - t_w[:, 0])
        fn_len = _np_norm(fn_raw, axis=1)
        valid_f = fn_len > 1e-12
        if bool(_np_any(valid_f)):
            f_bvh = f_weld[valid_f]
            fn_unit = fn_raw[valid_f] / fn_len[valid_f, None]
            comp_labels_bvh = comp_labels[valid_f] if comp_labels is not None else None
            bvh = _TriangleBVH(v_weld, f_bvh)
            for bd in bom_dicts:
                res = _evaluate_sleeve_bore(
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
                per_sleeve_results.append(res)
                per_sleeve_dicts.append(_validate_sleeve_match_impl(res))
        else:
            for bd in bom_dicts:
                res = SleeveBoreMatchResult(
                    site_id=bd["site_id"],
                    catalog_ref=bd["catalog_ref"],
                    expected_bore_radius_mm=bd["expected_bore_radius_mm"],
                    measured_bore_min_radius_mm=None,
                    measured_bore_max_radius_mm=None,
                    measured_bore_median_radius_mm=None,
                    bore_radius_error_mm=None,
                    bore_open_and_unobstructed=False,
                    bore_radius_within_tolerance=False,
                    n_bore_wall_samples=0,
                )
                per_sleeve_results.append(res)
                per_sleeve_dicts.append(_validate_sleeve_match_impl(res))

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

    manifest_sha256 = _compute_manifest_sha256(manifest_core)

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
