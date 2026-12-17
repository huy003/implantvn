"""V2-149 (BSP-M6-10): Surgical Guide 3D-Printing Build-Plate Orientation,
Intaglio- & Sleeve-Bore-Free Support-Pin Placement & Overhang Printability QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Design invariants:
- Single coordinate frame: ``CBCT_LPS`` (mm).
- Zero hardcoded clinical, printer, or resin defaults: all build-envelope,
  overhang-angle, standoff, island-area, and keepout clearance thresholds MUST
  be supplied explicitly by the caller.
- Never claims printer calibration (``printer_calibration_verified=False``) or
  L7 clinical approval (``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``).
- Rigid-motion and permutation stability:
  - Two-pass ``math.fsum`` centroid recentering + exact ``cKDTree`` Euclidean
    vertex welding (no world-axis grid rounding).
  - Exact 2D convex-hull rotating-calipers plate-relative enclosing rectangle in
    the build-plate plane perpendicular to ``build_up_dir_lps``.
  - Exact continuous 3D segment-to-triangle distance (Möller-Trumbore piercing +
    endpoint-to-triangle + edge-to-edge) against all intaglio triangles.
  - Exact continuous 3D segment-to-finite-right-cylinder clearance against all
    sleeve keepouts.
  - Exact downward-facing overhang angle & level-set local-minimum print island
    detection + triangle-clipped Voronoi overhang distances.
  - Direction normalization scale-guarded against ``1e200`` / ``1e-320``.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` bound
  at module load (with local glued-label checks).
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from dataclasses import dataclass, field, fields as _dc_fields
import hashlib
import hmac
import json
import math
import os
import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from ivn.mesh_selfint import self_intersections as _mesh_self_intersections
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "GuidePrintSupportQCError",
    "GUIDE_PRINT_SUPPORT_ALLOWED_STATUSES",
    "GUIDE_PRINT_SUPPORT_FAILURE_REASONS",
    "GUIDE_PRINT_SUPPORT_FAILURE_REASON_SET",
    "BuildOrientationSpec",
    "SleeveKeepoutSpec",
    "SupportPinSpec",
    "GuidePrintSupportThresholds",
    "GuidePrintSupportQC",
    "evaluate_guide_print_support_qc",
]

# Private immutable bindings captured at import time so post-import attribute
# monkeypatching on ivn.phi_f06_guard or stdlib cannot bypass validation.
_PHI_GUARD_ERROR = PhiF06GuardError
_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_SELF_INTERSECTIONS = _mesh_self_intersections
_ISFINITE = math.isfinite
_HYPOT = math.hypot
_FSUM = math.fsum
_ATAN2 = math.atan2
_DEGREES = math.degrees
_NORMALIZE_UNICODE = unicodedata.normalize

GUIDE_PRINT_SUPPORT_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL"})
GUIDE_PRINT_SUPPORT_FAILURE_REASONS: Tuple[str, ...] = (
    "MESH_TOPOLOGY_INVALID",
    "BUILD_ENVELOPE_EXCEEDED",
    "SUPPORT_CONTACT_INVALID",
    "SUCTION_CUP_CAVITY_DETECTED",
    "BUILD_PLATE_STANDOFF_VIOLATION",
    "SUPPORT_INTRUDES_INTAGLIO",
    "SUPPORT_INTRUDES_SLEEVE_BORE",
    "UNSUPPORTED_PRINT_ISLAND",
    "OVERHANG_SUPPORT_SPACING_EXCEEDED",
    "SUPPORT_STRUT_ANGLE_EXCEEDED",
)
GUIDE_PRINT_SUPPORT_FAILURE_REASON_SET: FrozenSet[str] = frozenset(GUIDE_PRINT_SUPPORT_FAILURE_REASONS)

# Pure numerical & DoS safety limits (NEVER clinical or printer defaults).
_MAX_ABS_COORD_MM: float = 1e9
_MAX_ABS_THRESHOLD: float = 1e9
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_KEEPOUTS: int = 512
_MAX_SUPPORTS: int = 4096
_MIN_AXIS_LEN_MM: float = 1e-6
_UNIT_AXIS_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9
_WELD_REL_TOL: float = 1e-9
_LEVEL_SET_REL_TOL: float = 1e-7
_PLATE_CONTACT_TOL_MM: float = 1e-6
_MIN_COMPONENT_VOLUME_MM3: float = 1e-12
_DEGEN_AREA_REL_TOL: float = 1e-18
_DEGEN_EDGE_SQ_TOL: float = 1e-24
_PROVENANCE_KEY = os.urandom(32)
_JSON_DUMPS = json.dumps

_ALLOWED_NP_SCALAR_TYPES: FrozenSet[type] = frozenset(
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


class GuidePrintSupportQCError(ValueError):
    """Fail-closed zero-echo domain error for surgical guide 3D-print support & orientation QC."""


# =============================================================================
# Strict zero-echo scalar, vector, identifier, and array validation helpers
# =============================================================================


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


_DICOM_TAG_PATTERN = re.compile(
    r"\((?:0x)?[0-9a-f]{4},(?:0x)?[0-9a-f]{4}\)"
    r"|(?:0x)?(?:00(?:02|08|10|12|16|18|20|28|32|38|40|42)|3006)[\W_]*(?:0x)?[0-9a-f]{4}"
)
_GLUED_HU_PATTERN = re.compile(
    r"(?-i:(?<![A-Za-z])(?!(?:[CcKkNnPpTt]|[Aa]rc)hu(?![a-z]))"
    r"[A-Za-z][a-z]+(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))"
)
_COMPACT_DENSITY_PATTERN = re.compile(r"sitehu|d[1-5]bone")


def _build_id_guard(
    *,
    _validate=_VALIDATE_CLEAN_ID,
    _phi_err=_PHI_GUARD_ERROR,
    _qc_err=GuidePrintSupportQCError,
    _norm=_NORMALIZE_UNICODE,
    _dicom_search=_DICOM_TAG_PATTERN.search,
    _hu_search=_GLUED_HU_PATTERN.search,
    _compact_search=_COMPACT_DENSITY_PATTERN.search,
):
    def _guard_id_impl(value: object, field_name: str) -> str:
        if type(value) is not str:
            raise _qc_err(f"{field_name}: EXPECTED_EXACT_STR")
        try:
            clean = _validate(
                value,
                field_name=field_name,
                ascii_only=False,
                max_len=128,
                allow_iso_utc=False,
            )
        except _phi_err as exc:
            code = "INVALID_IDENTIFIER"
            if type(exc) is _phi_err and len(exc.args) == 1 and type(exc.args[0]) is str:
                if exc.args[0].endswith(": FORBIDDEN_UNICODE_CATEGORY"):
                    code = "FORBIDDEN_UNICODE_CATEGORY"
            raise _qc_err(f"{field_name}: {code}") from None
        nfkc = _norm("NFKC", clean)
        folded = nfkc.casefold()
        if _dicom_search("".join(folded.split())):
            raise _qc_err(f"{field_name}: PHI_MARKER_DETECTED")
        compact = "".join(c for c in folded if c.isalnum())
        if _hu_search(nfkc) or _hu_search(folded) or _compact_search(compact):
            raise _qc_err(f"{field_name}: FORBIDDEN_LABEL")
        return clean

    return _guard_id_impl


_guard_id = _build_id_guard()


def _canon_id_key(clean_id: str) -> str:
    return _NORMALIZE_UNICODE("NFKC", clean_id).casefold()


def _strict_float(
    value: object,
    name: str,
    *,
    exact_float: bool = False,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_ABS_THRESHOLD,
) -> float:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or isinstance(value, (bool, np.bool_)):
        raise GuidePrintSupportQCError(f"{name}: INVALID_NUMERIC_TYPE")
    if exact_float:
        if vtype is not float:
            raise GuidePrintSupportQCError(f"{name}: EXPECTED_EXACT_FLOAT")
        fv = value
    else:
        if vtype is float or vtype is int or vtype in _ALLOWED_NP_SCALAR_TYPES:
            try:
                fv = float(value)
            except (OverflowError, ValueError, TypeError):
                raise GuidePrintSupportQCError(f"{name}: NUMERIC_OVERFLOW_OR_INVALID") from None
        else:
            raise GuidePrintSupportQCError(f"{name}: INVALID_NUMERIC_TYPE")
    if not _ISFINITE(fv):
        raise GuidePrintSupportQCError(f"{name}: NON_FINITE_NUMERIC")
    if max_abs is not None and abs(fv) > max_abs:
        raise GuidePrintSupportQCError(f"{name}: NUMERIC_OUT_OF_RANGE")
    if not allow_negative and (fv < 0.0 or (fv == 0.0 and not allow_zero)):
        raise GuidePrintSupportQCError(f"{name}: NUMERIC_OUT_OF_DOMAIN")
    return _clean_zero(fv)


def _strict_int(
    value: object,
    name: str,
    *,
    exact_int: bool = False,
    min_value: int = 0,
    max_value: int = _MAX_FACES,
) -> int:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or isinstance(value, (bool, np.bool_)):
        raise GuidePrintSupportQCError(f"{name}: INVALID_INT_TYPE")
    if exact_int:
        if vtype is not int:
            raise GuidePrintSupportQCError(f"{name}: EXPECTED_EXACT_INT")
        iv = value
    else:
        if vtype is int:
            iv = value
        elif isinstance(value, np.integer) and vtype in _ALLOWED_NP_SCALAR_TYPES:
            iv = int(value)
        else:
            raise GuidePrintSupportQCError(f"{name}: INVALID_INT_TYPE")
    if iv < min_value or iv > max_value:
        raise GuidePrintSupportQCError(f"{name}: INT_OUT_OF_RANGE")
    return iv


def _strict_vec3(
    value: object,
    name: str,
    *,
    exact_tuple: bool = False,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_ABS_COORD_MM,
) -> Tuple[float, float, float]:
    if exact_tuple:
        if type(value) is not tuple or len(value) != 3:
            raise GuidePrintSupportQCError(f"{name}: EXPECTED_EXACT_VEC3_TUPLE")
        items: Sequence[object] = value
    else:
        if isinstance(value, (str, bytes, bytearray, _AbcMapping)):
            raise GuidePrintSupportQCError(f"{name}: INVALID_VEC3_CONTAINER")
        if type(value) is np.ndarray:
            if value.dtype == np.bool_ or value.dtype.kind not in "iuf" or value.shape != (3,):
                raise GuidePrintSupportQCError(f"{name}: INVALID_VEC3_ARRAY")
            items = (value[0], value[1], value[2])
        elif type(value) is tuple or type(value) is list:
            if len(value) != 3:
                raise GuidePrintSupportQCError(f"{name}: INVALID_VEC3_LENGTH")
            items = value
        else:
            raise GuidePrintSupportQCError(f"{name}: INVALID_VEC3_CONTAINER")
    return (
        _strict_float(
            items[0], f"{name}[0]", exact_float=exact_tuple, allow_negative=allow_negative, allow_zero=allow_zero, max_abs=max_abs
        ),
        _strict_float(
            items[1], f"{name}[1]", exact_float=exact_tuple, allow_negative=allow_negative, allow_zero=allow_zero, max_abs=max_abs
        ),
        _strict_float(
            items[2], f"{name}[2]", exact_float=exact_tuple, allow_negative=allow_negative, allow_zero=allow_zero, max_abs=max_abs
        ),
    )


def _safe_unit_vec3(value: object, name: str, *, exact_unit_tuple: bool = False) -> Tuple[float, float, float]:
    """Normalize a 3D vector safely across extreme magnitudes (1e200, 1e-320) without overflow/underflow."""
    x, y, z = _strict_vec3(value, name, exact_tuple=exact_unit_tuple, allow_negative=True, allow_zero=True, max_abs=None)
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale == 0.0:
        raise GuidePrintSupportQCError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    sn = _HYPOT(sx, sy, sz)
    if not _ISFINITE(sn) or sn == 0.0:
        raise GuidePrintSupportQCError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    if exact_unit_tuple:
        raw_norm = scale * sn
        if not _ISFINITE(raw_norm) or abs(raw_norm - 1.0) > _UNIT_AXIS_TOL:
            raise GuidePrintSupportQCError(f"{name}: NON_UNIT_DIRECTION")
    ux = _clean_zero(sx / sn)
    uy = _clean_zero(sy / sn)
    uz = _clean_zero(sz / sn)
    if not (_ISFINITE(ux) and _ISFINITE(uy) and _ISFINITE(uz)):
        raise GuidePrintSupportQCError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    un = _HYPOT(ux, uy, uz)
    if not _ISFINITE(un) or abs(un - 1.0) > 1e-9:
        raise GuidePrintSupportQCError(f"{name}: NON_UNIT_DIRECTION")
    return (ux, uy, uz)


def _reject_nested_bool_or_subclass(obj: object, name: str, *, allow_float: bool) -> None:
    """Recursively reject bool/np.bool_ and numeric subclasses in non-ndarray Python containers."""
    if isinstance(obj, np.ma.MaskedArray):
        raise GuidePrintSupportQCError(f"{name}: MASKED_ARRAY_FORBIDDEN")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise GuidePrintSupportQCError(f"{name}: BOOL_ARRAY_FORBIDDEN")
        if allow_float:
            if obj.dtype.kind not in "iuf":
                raise GuidePrintSupportQCError(f"{name}: INVALID_ARRAY_DTYPE")
        else:
            if obj.dtype.kind not in "iu":
                raise GuidePrintSupportQCError(f"{name}: INVALID_INT_ARRAY_DTYPE")
        return
    if isinstance(obj, (str, bytes, bytearray, _AbcMapping)):
        raise GuidePrintSupportQCError(f"{name}: INVALID_CONTAINER")
    if not isinstance(obj, _AbcIterable):
        raise GuidePrintSupportQCError(f"{name}: INVALID_CONTAINER")
    stack: List[object] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, np.ma.MaskedArray):
            raise GuidePrintSupportQCError(f"{name}: MASKED_ARRAY_FORBIDDEN")
        if isinstance(cur, np.ndarray):
            if cur.dtype == np.bool_ or cur.dtype.kind not in ("iuf" if allow_float else "iu"):
                raise GuidePrintSupportQCError(f"{name}: INVALID_ARRAY_DTYPE")
            continue
        if isinstance(cur, (str, bytes, bytearray, _AbcMapping)):
            raise GuidePrintSupportQCError(f"{name}: INVALID_CONTAINER")
        if isinstance(cur, _AbcIterable):
            for item in cur:
                t = type(item)
                if t is bool or t is np.bool_ or isinstance(item, (bool, np.bool_)):
                    raise GuidePrintSupportQCError(f"{name}: BOOL_ELEMENT_FORBIDDEN")
                if t is int or (allow_float and t is float) or t in _ALLOWED_NP_SCALAR_TYPES:
                    if not allow_float and isinstance(item, (float, np.floating)):
                        raise GuidePrintSupportQCError(f"{name}: FLOAT_IN_INT_ARRAY")
                    continue
                if isinstance(item, _AbcIterable) and not isinstance(item, (str, bytes, bytearray, _AbcMapping)):
                    stack.append(item)
                else:
                    raise GuidePrintSupportQCError(f"{name}: INVALID_ELEMENT_TYPE")


def _coerce_vertices_lps(vertices_lps: object) -> np.ndarray:
    _reject_nested_bool_or_subclass(vertices_lps, "guide_vertices_lps", allow_float=True)
    try:
        arr = np.asarray(vertices_lps, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise GuidePrintSupportQCError("guide_vertices_lps: ARRAY_COERCION_FAILED") from None
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 4:
        raise GuidePrintSupportQCError("guide_vertices_lps: INVALID_SHAPE")
    if arr.shape[0] > _MAX_VERTICES:
        raise GuidePrintSupportQCError("guide_vertices_lps: MAX_VERTICES_EXCEEDED")
    if not bool(np.all(np.isfinite(arr))):
        raise GuidePrintSupportQCError("guide_vertices_lps: NON_FINITE_COORDINATE")
    if float(np.max(np.abs(arr))) > _MAX_ABS_COORD_MM:
        raise GuidePrintSupportQCError("guide_vertices_lps: COORDINATE_OUT_OF_RANGE")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _coerce_faces(faces: object, n_verts: int) -> np.ndarray:
    _reject_nested_bool_or_subclass(faces, "guide_faces", allow_float=False)
    try:
        raw = np.asarray(faces)
    except (TypeError, ValueError, OverflowError):
        raise GuidePrintSupportQCError("guide_faces: ARRAY_COERCION_FAILED") from None
    if raw.dtype == np.bool_ or raw.dtype.kind not in "iu":
        raise GuidePrintSupportQCError("guide_faces: INVALID_INT_ARRAY_DTYPE")
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 4:
        raise GuidePrintSupportQCError("guide_faces: INVALID_SHAPE")
    if raw.shape[0] > _MAX_FACES:
        raise GuidePrintSupportQCError("guide_faces: MAX_FACES_EXCEEDED")
    if raw.dtype == np.uint64 and bool(np.any(raw >= np.uint64(n_verts))):
        raise GuidePrintSupportQCError("guide_faces: FACE_INDEX_OUT_OF_RANGE")
    try:
        arr = np.ascontiguousarray(raw, dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        raise GuidePrintSupportQCError("guide_faces: INT64_COERCION_FAILED") from None
    if int(np.min(arr)) < 0 or int(np.max(arr)) >= n_verts:
        raise GuidePrintSupportQCError("guide_faces: FACE_INDEX_OUT_OF_RANGE")
    return arr


def _coerce_intaglio_indices(indices: object, n_faces: int) -> np.ndarray:
    if isinstance(indices, (str, bytes, bytearray, _AbcMapping)):
        raise GuidePrintSupportQCError("intaglio_face_indices: INVALID_CONTAINER")
    _reject_nested_bool_or_subclass(indices, "intaglio_face_indices", allow_float=False)
    try:
        raw = np.asarray(indices)
    except (TypeError, ValueError, OverflowError):
        raise GuidePrintSupportQCError("intaglio_face_indices: ARRAY_COERCION_FAILED") from None
    if raw.dtype == np.bool_ or raw.dtype.kind not in "iu":
        raise GuidePrintSupportQCError("intaglio_face_indices: INVALID_INT_ARRAY_DTYPE")
    if raw.ndim != 1 or raw.shape[0] == 0:
        raise GuidePrintSupportQCError("intaglio_face_indices: MUST_BE_NONEMPTY_1D")
    if raw.shape[0] > n_faces:
        raise GuidePrintSupportQCError("intaglio_face_indices: EXCEEDS_FACE_COUNT")
    if raw.dtype == np.uint64 and bool(np.any(raw >= np.uint64(n_faces))):
        raise GuidePrintSupportQCError("intaglio_face_indices: INDEX_OUT_OF_RANGE")
    arr = np.ascontiguousarray(raw, dtype=np.int64)
    if int(np.min(arr)) < 0 or int(np.max(arr)) >= n_faces:
        raise GuidePrintSupportQCError("intaglio_face_indices: INDEX_OUT_OF_RANGE")
    uniq = np.unique(arr)
    if uniq.shape[0] != arr.shape[0]:
        raise GuidePrintSupportQCError("intaglio_face_indices: DUPLICATE_FACE_INDEX")
    return uniq


# =============================================================================
# Frozen dataclasses (zero hardcoded clinical/printer defaults)
# =============================================================================


@dataclass(frozen=True)
class BuildOrientationSpec:
    """Build-plate coordinate frame and printer envelope in ``CBCT_LPS`` (mm)."""

    build_origin_lps: Tuple[float, float, float]
    build_up_dir_lps: Tuple[float, float, float]
    build_volume_xyz_mm: Tuple[float, float, float]

    def __post_init__(self) -> None:
        origin = _strict_vec3(self.build_origin_lps, "build_origin_lps", max_abs=_MAX_ABS_COORD_MM)
        up = _safe_unit_vec3(self.build_up_dir_lps, "build_up_dir_lps", exact_unit_tuple=False)
        vol = _strict_vec3(
            self.build_volume_xyz_mm,
            "build_volume_xyz_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_ABS_THRESHOLD,
        )
        object.__setattr__(self, "build_origin_lps", origin)
        object.__setattr__(self, "build_up_dir_lps", up)
        object.__setattr__(self, "build_volume_xyz_mm", vol)
        BuildOrientationSpec.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _ORIENTATION_FIELDS,
                label="orientation",
                expected_type=BuildOrientationSpec,
            )
        except _PHI_GUARD_ERROR:
            raise GuidePrintSupportQCError("INVALID_QC_FIELDS") from None
        _strict_vec3(d["build_origin_lps"], "build_origin_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
        _safe_unit_vec3(d["build_up_dir_lps"], "build_up_dir_lps", exact_unit_tuple=True)
        _strict_vec3(
            d["build_volume_xyz_mm"],
            "build_volume_xyz_mm",
            exact_tuple=True,
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_ABS_THRESHOLD,
        )


@dataclass(frozen=True)
class SleeveKeepoutSpec:
    """Cylindrical surgical-guide metal sleeve bore keepout zone in ``CBCT_LPS`` (mm)."""

    sleeve_id: str
    entry_lps: Tuple[float, float, float]
    exit_lps: Tuple[float, float, float]
    bore_radius_mm: float
    keepout_radial_margin_mm: float

    def __post_init__(self) -> None:
        sid = _guard_id(self.sleeve_id, "sleeve_id")
        entry = _strict_vec3(self.entry_lps, "entry_lps", max_abs=_MAX_ABS_COORD_MM)
        exit_p = _strict_vec3(self.exit_lps, "exit_lps", max_abs=_MAX_ABS_COORD_MM)
        br = _strict_float(self.bore_radius_mm, "bore_radius_mm", allow_negative=False, allow_zero=False)
        km = _strict_float(self.keepout_radial_margin_mm, "keepout_radial_margin_mm", allow_negative=False, allow_zero=True)
        seg_len = _HYPOT(exit_p[0] - entry[0], exit_p[1] - entry[1], exit_p[2] - entry[2])
        if not _ISFINITE(seg_len) or seg_len <= _MIN_AXIS_LEN_MM:
            raise GuidePrintSupportQCError("sleeve_keepout: DEGENERATE_SLEEVE_AXIS")
        object.__setattr__(self, "sleeve_id", sid)
        object.__setattr__(self, "entry_lps", entry)
        object.__setattr__(self, "exit_lps", exit_p)
        object.__setattr__(self, "bore_radius_mm", br)
        object.__setattr__(self, "keepout_radial_margin_mm", km)
        SleeveKeepoutSpec.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _SLEEVE_FIELDS,
                label="sleeve_keepout",
                expected_type=SleeveKeepoutSpec,
            )
        except _PHI_GUARD_ERROR:
            raise GuidePrintSupportQCError("INVALID_QC_FIELDS") from None
        _guard_id(d["sleeve_id"], "sleeve_id")
        entry = _strict_vec3(d["entry_lps"], "entry_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
        exit_p = _strict_vec3(d["exit_lps"], "exit_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
        _strict_float(d["bore_radius_mm"], "bore_radius_mm", exact_float=True, allow_negative=False, allow_zero=False)
        _strict_float(
            d["keepout_radial_margin_mm"],
            "keepout_radial_margin_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        seg_len = _HYPOT(exit_p[0] - entry[0], exit_p[1] - entry[1], exit_p[2] - entry[2])
        if not _ISFINITE(seg_len) or seg_len <= _MIN_AXIS_LEN_MM:
            raise GuidePrintSupportQCError("sleeve_keepout: DEGENERATE_SLEEVE_AXIS")


@dataclass(frozen=True)
class SupportPinSpec:
    """Single 3D-printer SLA/DLP support strut specification in ``CBCT_LPS`` (mm)."""

    support_id: str
    tip_lps: Tuple[float, float, float]
    base_lps: Tuple[float, float, float]
    tip_radius_mm: float

    def __post_init__(self) -> None:
        sid = _guard_id(self.support_id, "support_id")
        tip = _strict_vec3(self.tip_lps, "tip_lps", max_abs=_MAX_ABS_COORD_MM)
        base = _strict_vec3(self.base_lps, "base_lps", max_abs=_MAX_ABS_COORD_MM)
        tr = _strict_float(self.tip_radius_mm, "tip_radius_mm", allow_negative=False, allow_zero=False)
        seg_len = _HYPOT(tip[0] - base[0], tip[1] - base[1], tip[2] - base[2])
        if not _ISFINITE(seg_len) or seg_len <= _MIN_AXIS_LEN_MM:
            raise GuidePrintSupportQCError("support_pin: DEGENERATE_STRUT_LENGTH")
        object.__setattr__(self, "support_id", sid)
        object.__setattr__(self, "tip_lps", tip)
        object.__setattr__(self, "base_lps", base)
        object.__setattr__(self, "tip_radius_mm", tr)
        SupportPinSpec.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _SUPPORT_FIELDS,
                label="support_pin",
                expected_type=SupportPinSpec,
            )
        except _PHI_GUARD_ERROR:
            raise GuidePrintSupportQCError("INVALID_QC_FIELDS") from None
        _guard_id(d["support_id"], "support_id")
        tip = _strict_vec3(d["tip_lps"], "tip_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
        base = _strict_vec3(d["base_lps"], "base_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
        _strict_float(d["tip_radius_mm"], "tip_radius_mm", exact_float=True, allow_negative=False, allow_zero=False)
        seg_len = _HYPOT(tip[0] - base[0], tip[1] - base[1], tip[2] - base[2])
        if not _ISFINITE(seg_len) or seg_len <= _MIN_AXIS_LEN_MM:
            raise GuidePrintSupportQCError("support_pin: DEGENERATE_STRUT_LENGTH")


@dataclass(frozen=True)
class GuidePrintSupportThresholds:
    """Caller-supplied SLA/DLP guide printability & support placement thresholds (zero defaults)."""

    max_unsupported_overhang_deg: float
    min_support_spacing_for_overhang_mm: float
    min_intaglio_support_clearance_mm: float
    min_sleeve_bore_support_clearance_mm: float
    min_build_plate_standoff_mm: float
    max_unsupported_island_area_mm2: float
    max_support_tip_angle_from_vertical_deg: float

    def __post_init__(self) -> None:
        ov_deg = _strict_float(
            self.max_unsupported_overhang_deg, "max_unsupported_overhang_deg", allow_negative=False, allow_zero=False, max_abs=90.0
        )
        if ov_deg >= 90.0:
            raise GuidePrintSupportQCError("max_unsupported_overhang_deg: MUST_BE_STRICTLY_BELOW_90")
        sp_mm = _strict_float(
            self.min_support_spacing_for_overhang_mm,
            "min_support_spacing_for_overhang_mm",
            allow_negative=False,
            allow_zero=False,
        )
        int_clr = _strict_float(
            self.min_intaglio_support_clearance_mm,
            "min_intaglio_support_clearance_mm",
            allow_negative=False,
            allow_zero=True,
        )
        slv_clr = _strict_float(
            self.min_sleeve_bore_support_clearance_mm,
            "min_sleeve_bore_support_clearance_mm",
            allow_negative=False,
            allow_zero=True,
        )
        standoff = _strict_float(
            self.min_build_plate_standoff_mm,
            "min_build_plate_standoff_mm",
            allow_negative=False,
            allow_zero=True,
        )
        isl_area = _strict_float(
            self.max_unsupported_island_area_mm2,
            "max_unsupported_island_area_mm2",
            allow_negative=False,
            allow_zero=True,
        )
        strut_deg = _strict_float(
            self.max_support_tip_angle_from_vertical_deg,
            "max_support_tip_angle_from_vertical_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if strut_deg >= 90.0:
            raise GuidePrintSupportQCError("max_support_tip_angle_from_vertical_deg: MUST_BE_STRICTLY_BELOW_90")

        object.__setattr__(self, "max_unsupported_overhang_deg", ov_deg)
        object.__setattr__(self, "min_support_spacing_for_overhang_mm", sp_mm)
        object.__setattr__(self, "min_intaglio_support_clearance_mm", int_clr)
        object.__setattr__(self, "min_sleeve_bore_support_clearance_mm", slv_clr)
        object.__setattr__(self, "min_build_plate_standoff_mm", standoff)
        object.__setattr__(self, "max_unsupported_island_area_mm2", isl_area)
        object.__setattr__(self, "max_support_tip_angle_from_vertical_deg", strut_deg)
        GuidePrintSupportThresholds.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _THRESHOLD_FIELDS,
                label="thresholds",
                expected_type=GuidePrintSupportThresholds,
            )
        except _PHI_GUARD_ERROR:
            raise GuidePrintSupportQCError("INVALID_QC_FIELDS") from None
        ov_deg = _strict_float(
            d["max_unsupported_overhang_deg"],
            "max_unsupported_overhang_deg",
            exact_float=True,
            allow_negative=False,
            allow_zero=False,
            max_abs=90.0,
        )
        if ov_deg >= 90.0:
            raise GuidePrintSupportQCError("max_unsupported_overhang_deg: MUST_BE_STRICTLY_BELOW_90")
        _strict_float(
            d["min_support_spacing_for_overhang_mm"],
            "min_support_spacing_for_overhang_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=False,
        )
        _strict_float(
            d["min_intaglio_support_clearance_mm"],
            "min_intaglio_support_clearance_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        _strict_float(
            d["min_sleeve_bore_support_clearance_mm"],
            "min_sleeve_bore_support_clearance_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        _strict_float(
            d["min_build_plate_standoff_mm"],
            "min_build_plate_standoff_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        _strict_float(
            d["max_unsupported_island_area_mm2"],
            "max_unsupported_island_area_mm2",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        strut_deg = _strict_float(
            d["max_support_tip_angle_from_vertical_deg"],
            "max_support_tip_angle_from_vertical_deg",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if strut_deg >= 90.0:
            raise GuidePrintSupportQCError("max_support_tip_angle_from_vertical_deg: MUST_BE_STRICTLY_BELOW_90")


def _compute_expected_outcome(
    *,
    mesh_topology_valid: bool,
    orientation: BuildOrientationSpec,
    thresholds: GuidePrintSupportThresholds,
    n_sleeve_keepouts: int,
    n_support_pins: int,
    n_contacting_supports: int,
    suction_cup_detected: Optional[bool],
    build_min_height_mm: Optional[float],
    build_max_height_mm: Optional[float],
    n_overhang_faces: int,
    n_unsupported_islands: int,
    unsupported_island_area_mm2: float,
    guide_horizontal_extents_mm: Optional[Tuple[float, float]],
    guide_min_height_mm: Optional[float],
    guide_max_height_mm: Optional[float],
    min_intaglio_support_clearance_mm: Optional[float],
    min_sleeve_bore_support_clearance_mm: Optional[float],
    max_overhang_to_support_mm: Optional[float],
    max_support_strut_angle_deg: Optional[float],
) -> Tuple[Optional[bool], Tuple[str, ...], str, bool]:
    if not mesh_topology_valid:
        return None, ("MESH_TOPOLOGY_INVALID",), "FAIL", False

    assert guide_horizontal_extents_mm is not None
    assert guide_min_height_mm is not None
    assert guide_max_height_mm is not None

    bx, by, bz = orientation.build_volume_xyz_mm
    b_long = max(bx, by)
    b_short = min(bx, by)
    g_long, g_short = guide_horizontal_extents_mm
    fits_xy = (g_long <= b_long + _btol(b_long)) and (g_short <= b_short + _btol(b_short))
    assert build_min_height_mm is not None and build_max_height_mm is not None
    fits_z = build_min_height_mm >= -_PLATE_CONTACT_TOL_MM and build_max_height_mm <= bz + _btol(bz)
    attached = n_support_pins == n_contacting_supports
    fits_env = bool(fits_xy and fits_z and attached)

    reasons: List[str] = []
    if not (fits_xy and fits_z):
        reasons.append("BUILD_ENVELOPE_EXCEEDED")
    if not attached:
        reasons.append("SUPPORT_CONTACT_INVALID")
    if suction_cup_detected:
        reasons.append("SUCTION_CUP_CAVITY_DETECTED")
    if guide_min_height_mm < thresholds.min_build_plate_standoff_mm - _btol(thresholds.min_build_plate_standoff_mm):
        reasons.append("BUILD_PLATE_STANDOFF_VIOLATION")
    if n_support_pins > 0:
        assert min_intaglio_support_clearance_mm is not None
        if min_intaglio_support_clearance_mm <= thresholds.min_intaglio_support_clearance_mm + _btol(thresholds.min_intaglio_support_clearance_mm):
            reasons.append("SUPPORT_INTRUDES_INTAGLIO")
        if n_sleeve_keepouts > 0:
            assert min_sleeve_bore_support_clearance_mm is not None
            if min_sleeve_bore_support_clearance_mm <= thresholds.min_sleeve_bore_support_clearance_mm + _btol(thresholds.min_sleeve_bore_support_clearance_mm):
                reasons.append("SUPPORT_INTRUDES_SLEEVE_BORE")
    if n_unsupported_islands > 0 and (
        thresholds.max_unsupported_island_area_mm2 == 0.0
        or unsupported_island_area_mm2
        > thresholds.max_unsupported_island_area_mm2 + _btol(thresholds.max_unsupported_island_area_mm2)
    ):
        reasons.append("UNSUPPORTED_PRINT_ISLAND")
    if n_overhang_faces > 0:
        if n_contacting_supports == 0:
            reasons.append("OVERHANG_SUPPORT_SPACING_EXCEEDED")
        else:
            assert max_overhang_to_support_mm is not None
            if max_overhang_to_support_mm > thresholds.min_support_spacing_for_overhang_mm + _btol(
                thresholds.min_support_spacing_for_overhang_mm
            ):
                reasons.append("OVERHANG_SUPPORT_SPACING_EXCEEDED")
    if n_support_pins > 0:
        assert max_support_strut_angle_deg is not None
        if max_support_strut_angle_deg > thresholds.max_support_tip_angle_from_vertical_deg + _btol(
            thresholds.max_support_tip_angle_from_vertical_deg
        ):
            reasons.append("SUPPORT_STRUT_ANGLE_EXCEEDED")

    passed = len(reasons) == 0
    return fits_env, tuple(reasons), ("PASS" if passed else "FAIL"), passed


@dataclass(frozen=True)
class GuidePrintSupportQC:
    """Process-bound SLA/DLP build-orientation and support-pin QC result.

    Horizontal extents describe the complete guide and supports at the
    best-fitting yaw. Guide heights exclude pins for the standoff test.
    A cup flag indicates a geometric drainage risk, not a force estimate.
    """

    case_id: str
    orientation: BuildOrientationSpec
    thresholds: GuidePrintSupportThresholds
    mesh_topology_valid: bool
    n_vertices_welded: int
    n_faces: int
    n_intaglio_faces: int
    n_sleeve_keepouts: int
    n_support_pins: int
    n_contacting_supports: int
    suction_cup_detected: Optional[bool]
    build_min_height_mm: Optional[float]
    build_max_height_mm: Optional[float]
    n_overhang_faces: int
    overhang_area_mm2: float
    n_print_islands: int
    n_unsupported_islands: int
    unsupported_island_area_mm2: float
    guide_horizontal_extents_mm: Optional[Tuple[float, float]]
    guide_min_height_mm: Optional[float]
    guide_max_height_mm: Optional[float]
    fits_build_envelope: Optional[bool]
    min_intaglio_support_clearance_mm: Optional[float]
    min_sleeve_bore_support_clearance_mm: Optional[float]
    max_overhang_to_support_mm: Optional[float]
    max_support_strut_angle_deg: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    _input_digest: str = field(repr=False)
    _provenance_seal: str = field(repr=False)
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    printer_calibration_verified: bool = False
    phi_free: bool = True

    def __post_init__(self) -> None:
        GuidePrintSupportQC.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _QC_FIELDS,
                label="guide_print_support_qc",
                expected_type=GuidePrintSupportQC,
            )
        except _PHI_GUARD_ERROR:
            raise GuidePrintSupportQCError("INVALID_QC_FIELDS") from None

        _guard_id(d["case_id"], "case_id")

        orient = d["orientation"]
        if type(orient) is not BuildOrientationSpec:
            raise GuidePrintSupportQCError("orientation: EXPECTED_EXACT_BUILD_ORIENTATION_SPEC")
        BuildOrientationSpec.validate(orient)

        thr = d["thresholds"]
        if type(thr) is not GuidePrintSupportThresholds:
            raise GuidePrintSupportQCError("thresholds: EXPECTED_EXACT_THRESHOLDS")
        GuidePrintSupportThresholds.validate(thr)

        topo_ok = d["mesh_topology_valid"]
        if type(topo_ok) is not bool:
            raise GuidePrintSupportQCError("mesh_topology_valid: EXPECTED_EXACT_BOOL")

        n_vw = _strict_int(d["n_vertices_welded"], "n_vertices_welded", exact_int=True, min_value=0, max_value=_MAX_VERTICES)
        n_f = _strict_int(d["n_faces"], "n_faces", exact_int=True, min_value=4, max_value=_MAX_FACES)
        n_int = _strict_int(d["n_intaglio_faces"], "n_intaglio_faces", exact_int=True, min_value=1, max_value=n_f)
        n_slv = _strict_int(d["n_sleeve_keepouts"], "n_sleeve_keepouts", exact_int=True, min_value=0, max_value=_MAX_KEEPOUTS)
        n_sup = _strict_int(d["n_support_pins"], "n_support_pins", exact_int=True, min_value=0, max_value=_MAX_SUPPORTS)
        n_contact = _strict_int(d["n_contacting_supports"], "n_contacting_supports", exact_int=True, max_value=n_sup)
        cup = d["suction_cup_detected"]
        build_min = d["build_min_height_mm"]
        build_max = d["build_max_height_mm"]
        n_ov = _strict_int(d["n_overhang_faces"], "n_overhang_faces", exact_int=True, min_value=0, max_value=n_f)
        ov_area = _strict_float(d["overhang_area_mm2"], "overhang_area_mm2", exact_float=True, allow_negative=False, allow_zero=True)
        n_isl = _strict_int(d["n_print_islands"], "n_print_islands", exact_int=True, min_value=0, max_value=n_f)
        n_un_isl = _strict_int(d["n_unsupported_islands"], "n_unsupported_islands", exact_int=True, min_value=0, max_value=n_isl)
        un_isl_area = _strict_float(
            d["unsupported_island_area_mm2"], "unsupported_island_area_mm2", exact_float=True, allow_negative=False, allow_zero=True
        )

        # Governance fields (tamper-proof)
        if type(d["evidence_tier"]) is not str or d["evidence_tier"] != "ESTIMATED":
            raise GuidePrintSupportQCError("evidence_tier: MUST_BE_ESTIMATED")
        if type(d["review_mode"]) is not str or d["review_mode"] != "draft_ai":
            raise GuidePrintSupportQCError("review_mode: MUST_BE_DRAFT_AI")
        if d["requires_doctor_confirmation"] is not True or type(d["requires_doctor_confirmation"]) is not bool:
            raise GuidePrintSupportQCError("requires_doctor_confirmation: MUST_BE_TRUE")
        if d["printer_calibration_verified"] is not False or type(d["printer_calibration_verified"]) is not bool:
            raise GuidePrintSupportQCError("printer_calibration_verified: MUST_BE_FALSE")
        if d["phi_free"] is not True or type(d["phi_free"]) is not bool:
            raise GuidePrintSupportQCError("phi_free: MUST_BE_TRUE")

        status = d["status"]
        if type(status) is not str or status not in GUIDE_PRINT_SUPPORT_ALLOWED_STATUSES:
            raise GuidePrintSupportQCError("status: INVALID_STATUS")
        passed = d["passed"]
        if type(passed) is not bool:
            raise GuidePrintSupportQCError("passed: EXPECTED_EXACT_BOOL")
        try:
            reasons = _VALIDATE_CLOSED_REASONS(
                d["failure_reasons"],
                GUIDE_PRINT_SUPPORT_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except _PHI_GUARD_ERROR:
            raise GuidePrintSupportQCError("INVALID_QC_FIELDS") from None

        horiz = d["guide_horizontal_extents_mm"]
        h_min = d["guide_min_height_mm"]
        h_max = d["guide_max_height_mm"]
        fits_env = d["fits_build_envelope"]
        int_clr = d["min_intaglio_support_clearance_mm"]
        slv_clr = d["min_sleeve_bore_support_clearance_mm"]
        ov_dist = d["max_overhang_to_support_mm"]
        st_ang = d["max_support_strut_angle_deg"]

        if not topo_ok:
            if n_contact or cup is not None or build_min is not None or build_max is not None:
                raise GuidePrintSupportQCError("invalid_topology: UNEXPECTED_BUILD_METRICS")
            if any(
                x is not None
                for x in (horiz, h_min, h_max, fits_env, int_clr, slv_clr, ov_dist, st_ang)
            ):
                raise GuidePrintSupportQCError("invalid_topology_metrics: MUST_BE_NONE")
            if n_ov != 0 or ov_area != 0.0 or n_isl != 0 or n_un_isl != 0 or un_isl_area != 0.0:
                raise GuidePrintSupportQCError("invalid_topology_counts: MUST_BE_ZERO")
        else:
            if n_vw < 4:
                raise GuidePrintSupportQCError("n_vertices_welded: CLOSED_MESH_REQUIRES_AT_LEAST_4")
            if type(horiz) is not tuple or len(horiz) != 2:
                raise GuidePrintSupportQCError("guide_horizontal_extents_mm: EXPECTED_2_TUPLE")
            g_long = _strict_float(horiz[0], "guide_horizontal_extents_mm[0]", exact_float=True, allow_negative=False, allow_zero=False)
            g_short = _strict_float(horiz[1], "guide_horizontal_extents_mm[1]", exact_float=True, allow_negative=False, allow_zero=False)
            if g_long + 1e-12 < g_short:
                raise GuidePrintSupportQCError("guide_horizontal_extents_mm: MUST_BE_ORDERED_DESCENDING")
            h_min_f = _strict_float(h_min, "guide_min_height_mm", exact_float=True, allow_negative=True, allow_zero=True)
            h_max_f = _strict_float(h_max, "guide_max_height_mm", exact_float=True, allow_negative=True, allow_zero=True)
            if h_max_f <= h_min_f:
                raise GuidePrintSupportQCError("guide_height: MAX_MUST_EXCEED_MIN")
            if type(fits_env) is not bool:
                raise GuidePrintSupportQCError("fits_build_envelope: EXPECTED_EXACT_BOOL")
            if (n_ov == 0) != (ov_area == 0.0):
                raise GuidePrintSupportQCError("overhang_area_mm2: INCONSISTENT_WITH_OVERHANG_COUNT")
            if (n_un_isl == 0) != (un_isl_area == 0.0):
                raise GuidePrintSupportQCError("unsupported_island_area_mm2: INCONSISTENT_WITH_ISLAND_COUNT")

            if type(cup) is not bool:
                raise GuidePrintSupportQCError("suction_cup_detected: EXPECTED_EXACT_BOOL")
            _strict_float(build_min, "build_min_height_mm", exact_float=True, allow_negative=True)
            _strict_float(build_max, "build_max_height_mm", exact_float=True, allow_negative=True)
            if (build_min > h_min or build_max < h_max
                    or (not n_sup and (build_min != h_min or build_max != h_max))
                    or (n_contact and build_min > _PLATE_CONTACT_TOL_MM)):
                raise GuidePrintSupportQCError("build_heights: INCONSISTENT_EXTENTS")
            if not n_contact and n_isl != n_un_isl:
                raise GuidePrintSupportQCError("n_unsupported_islands: NO_CONTACTING_SUPPORTS")
            if n_sup == 0:
                if int_clr is not None or slv_clr is not None or ov_dist is not None or st_ang is not None:
                    raise GuidePrintSupportQCError("zero_supports_metrics: MUST_BE_NONE")
            else:
                _strict_float(int_clr, "min_intaglio_support_clearance_mm", exact_float=True, allow_negative=True, allow_zero=True)
                if n_slv == 0:
                    if slv_clr is not None:
                        raise GuidePrintSupportQCError("min_sleeve_bore_support_clearance_mm: MUST_BE_NONE_WHEN_NO_SLEEVES")
                else:
                    _strict_float(
                        slv_clr, "min_sleeve_bore_support_clearance_mm", exact_float=True, allow_negative=True, allow_zero=True
                    )
                if n_ov == 0 or n_contact == 0:
                    if ov_dist is not None:
                        raise GuidePrintSupportQCError("max_overhang_to_support_mm: MUST_BE_NONE_WHEN_NO_OVERHANGS")
                else:
                    _strict_float(ov_dist, "max_overhang_to_support_mm", exact_float=True, allow_negative=False, allow_zero=True)
                ang_f = _strict_float(st_ang, "max_support_strut_angle_deg", exact_float=True, allow_negative=False, allow_zero=True, max_abs=180.0)
                if ang_f > 180.0:
                    raise GuidePrintSupportQCError("max_support_strut_angle_deg: EXCEEDS_180")

        exp_fits, exp_reasons, exp_status, exp_passed = _compute_expected_outcome(
            mesh_topology_valid=topo_ok,
            orientation=orient,
            thresholds=thr,
            n_sleeve_keepouts=n_slv,
            n_support_pins=n_sup,
            n_contacting_supports=n_contact,
            suction_cup_detected=cup,
            build_min_height_mm=build_min,
            build_max_height_mm=build_max,
            n_overhang_faces=n_ov,
            n_unsupported_islands=n_un_isl,
            unsupported_island_area_mm2=un_isl_area,
            guide_horizontal_extents_mm=horiz,
            guide_min_height_mm=h_min,
            guide_max_height_mm=h_max,
            min_intaglio_support_clearance_mm=int_clr,
            min_sleeve_bore_support_clearance_mm=slv_clr,
            max_overhang_to_support_mm=ov_dist,
            max_support_strut_angle_deg=st_ang,
        )
        if fits_env is not exp_fits:
            raise GuidePrintSupportQCError("fits_build_envelope: INCONSISTENT_WITH_EXTENTS")
        if reasons != exp_reasons:
            raise GuidePrintSupportQCError("failure_reasons: INCONSISTENT_WITH_METRICS")
        if status != exp_status or passed is not exp_passed:
            raise GuidePrintSupportQCError("status: INCONSISTENT_WITH_FAILURE_REASONS")

        if not _verify_provenance(d):
            raise GuidePrintSupportQCError("INVALID_PROVENANCE")


def _seal_result(data: Dict[str, Any]) -> str:
    payload = {k: v for k, v in data.items() if k != "_provenance_seal"}
    for key in ("orientation", "thresholds"):
        payload[key] = object.__getattribute__(payload[key], "__dict__")
    encoded = _JSON_DUMPS(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hmac.new(_PROVENANCE_KEY, encoded, "sha256").hexdigest()


def _verify_provenance(data: Dict[str, Any]) -> bool:
    # Only called after strict validation of all public fields and nested specs.
    for key in ("_input_digest", "_provenance_seal"):
        if type(data[key]) is not str or not re.fullmatch("[a-f0-9]{64}", data[key]):
            return False
    return hmac.compare_digest(data["_provenance_seal"], _seal_result(data))


def _evaluated_result(**data: Any) -> GuidePrintSupportQC:
    # Bind the immutable result, including governance defaults, to this process
    # and the exact evaluated geometry. Neither seal nor digest goes to the UI.
    for f in _dc_fields(GuidePrintSupportQC):
        if f.name not in data and f.name != "_provenance_seal":
            data[f.name] = f.default
    return GuidePrintSupportQC(**data, _provenance_seal=_seal_result(data))


_ORIENTATION_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BuildOrientationSpec))
_SLEEVE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveKeepoutSpec))
_SUPPORT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SupportPinSpec))
_THRESHOLD_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuidePrintSupportThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuidePrintSupportQC))


# =============================================================================
# Exact SE(3)-invariant mesh welding, topology validation & geometry kernels
# =============================================================================


def _two_pass_mean3(pts: np.ndarray) -> np.ndarray:
    """Cancellation-free 2-pass centroid via exact math.fsum."""
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros(3, dtype=np.float64)
    c0 = np.array([_FSUM(pts[:, j].tolist()) / n for j in range(3)], dtype=np.float64)
    delta = pts - c0[None, :]
    c1 = np.array([_FSUM(delta[:, j].tolist()) / n for j in range(3)], dtype=np.float64)
    return c0 + c1


def _orthonormal_basis_from_up(up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(up[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(up, helper)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(up, e1)
    e2 = e2 / float(np.linalg.norm(e2))
    return e1, e2


def _weld_vertices_se3(v_rel: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """SE(3)-invariant Euclidean vertex welding via cKDTree query_pairs + Union-Find."""
    used = np.unique(faces)
    v_used = np.ascontiguousarray(v_rel[used], dtype=np.float64)
    scale = float(np.max(np.linalg.norm(v_used, axis=1)))
    if not _ISFINITE(scale) or scale <= 0.0:
        return v_used.copy(), faces.copy(), 0.0
    weld_tol = _WELD_REL_TOL * max(1.0, scale)

    n_v = int(v_rel.shape[0])
    n_u = int(used.shape[0])
    used_remap = np.full(n_v, -1, dtype=np.int64)
    used_remap[used] = np.arange(n_u, dtype=np.int64)
    f_comp = np.ascontiguousarray(used_remap[faces], dtype=np.int64)

    tree = cKDTree(v_used)
    pairs = tree.query_pairs(r=weld_tol, output_type="ndarray")
    if pairs.shape[0] == 0:
        return v_used, f_comp, scale

    parent = list(range(n_u))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a_i, b_i in pairs.tolist():
        ra, rb = _find(a_i), _find(b_i)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    groups: Dict[int, List[int]] = {}
    for uid in range(n_u):
        groups.setdefault(_find(uid), []).append(uid)

    roots = sorted(groups.keys())
    root_to_new: Dict[int, int] = {r: idx for idx, r in enumerate(roots)}
    v_new = np.empty((len(roots), 3), dtype=np.float64)
    for idx, r in enumerate(roots):
        members = groups[r]
        if len(members) == 1:
            v_new[idx] = v_used[members[0]]
        else:
            v_new[idx] = _two_pass_mean3(v_used[np.asarray(members, dtype=np.int64)])

    remap_u = np.empty(n_u, dtype=np.int64)
    for uid in range(n_u):
        remap_u[uid] = root_to_new[_find(uid)]
    f_new = np.ascontiguousarray(remap_u[f_comp], dtype=np.int64)
    return v_new, f_new, scale


def _generalized_winding_numbers(pts: np.ndarray, v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Exact Van Oosterom & Strackee solid-angle generalized winding number at ``pts (K, 3)``."""
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    out = np.empty(pts.shape[0], dtype=np.float64)
    inv_4pi = 1.0 / (4.0 * math.pi)
    for k in range(pts.shape[0]):
        p = pts[k]
        a = v0 - p
        b = v1 - p
        c = v2 - p
        la = np.linalg.norm(a, axis=1)
        lb = np.linalg.norm(b, axis=1)
        lc = np.linalg.norm(c, axis=1)
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("ij,ij->i", a, b) * lc
            + np.einsum("ij,ij->i", b, c) * la
            + np.einsum("ij,ij->i", c, a) * lb
        )
        omega = 2.0 * np.arctan2(num, den)
        out[k] = _FSUM(omega.tolist()) * inv_4pi
    return out


def _validate_closed_guide_topology(
    v_welded: np.ndarray, f_welded: np.ndarray, scale: float
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """Validate closed, manifold, outward-oriented, non-self-intersecting, non-nested guide mesh.

    Returns ``(is_valid, unit_normals, areas)``.
    """
    n_v = int(v_welded.shape[0])
    n_f = int(f_welded.shape[0])
    empty_n = np.empty((0, 3), dtype=np.float64)
    empty_a = np.empty((0,), dtype=np.float64)

    if n_v < 4 or n_f < 4 or scale <= 0.0:
        return False, empty_n, empty_a

    # Distinct vertex indices per triangle
    if bool(
        np.any(
            (f_welded[:, 0] == f_welded[:, 1])
            | (f_welded[:, 1] == f_welded[:, 2])
            | (f_welded[:, 2] == f_welded[:, 0])
        )
    ):
        return False, empty_n, empty_a

    # Non-degenerate triangle areas & edges
    v0 = v_welded[f_welded[:, 0]]
    v1 = v_welded[f_welded[:, 1]]
    v2 = v_welded[f_welded[:, 2]]
    e01 = v1 - v0
    e02 = v2 - v0
    e12 = v2 - v1
    if (
        float(np.min(np.einsum("ij,ij->i", e01, e01))) <= _DEGEN_EDGE_SQ_TOL
        or float(np.min(np.einsum("ij,ij->i", e02, e02))) <= _DEGEN_EDGE_SQ_TOL
        or float(np.min(np.einsum("ij,ij->i", e12, e12))) <= _DEGEN_EDGE_SQ_TOL
    ):
        return False, empty_n, empty_a

    cross = np.cross(e01, e02)
    cross_norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * cross_norm
    min_area = _DEGEN_AREA_REL_TOL * max(1.0, scale * scale)
    if not bool(np.all(np.isfinite(areas))) or float(np.min(areas)) <= min_area:
        return False, empty_n, empty_a
    unit_normals = cross / cross_norm[:, None]

    # Watertight, 2-manifold edges & consistent directed half-edge orientation
    d0 = f_welded[:, [0, 1]]
    d1 = f_welded[:, [1, 2]]
    d2 = f_welded[:, [2, 0]]
    directed = np.vstack((d0, d1, d2))
    undirected = np.sort(directed, axis=1)
    u_keys = (undirected[:, 0].astype(np.uint64) << np.uint64(32)) | undirected[:, 1].astype(np.uint64)
    _, u_counts = np.unique(u_keys, return_counts=True)
    if bool(np.any(u_counts != 2)):
        return False, empty_n, empty_a
    d_keys = (directed[:, 0].astype(np.uint64) << np.uint64(32)) | directed[:, 1].astype(np.uint64)
    if int(np.unique(d_keys).shape[0]) != 3 * n_f:
        return False, empty_n, empty_a

    # Exact pinch / non-manifold vertex check: every vertex's incident faces must form 1 closed umbrella cycle
    v_next: List[Dict[int, int]] = [{} for _ in range(n_v)]
    for fid in range(n_f):
        a_i, b_i, c_i = int(f_welded[fid, 0]), int(f_welded[fid, 1]), int(f_welded[fid, 2])
        if b_i in v_next[a_i] or c_i in v_next[b_i] or a_i in v_next[c_i]:
            return False, empty_n, empty_a
        v_next[a_i][b_i] = c_i
        v_next[b_i][c_i] = a_i
        v_next[c_i][a_i] = b_i
    for vid in range(n_v):
        ring = v_next[vid]
        if not ring:
            continue
        start = next(iter(ring))
        cur = start
        steps = 0
        limit = len(ring)
        while steps < limit:
            nxt = ring.get(cur)
            if nxt is None:
                return False, empty_n, empty_a
            cur = nxt
            steps += 1
            if cur == start:
                break
        if cur != start or steps != limit:
            return False, empty_n, empty_a

    # Per-component positive signed volume check (rejects inverted shells)
    face_ids = np.tile(np.arange(n_f, dtype=np.int64), 3)
    order = np.argsort(u_keys, kind="mergesort")
    paired = face_ids[order].reshape(-1, 2)
    rows = np.concatenate((paired[:, 0], paired[:, 1]))
    cols = np.concatenate((paired[:, 1], paired[:, 0]))
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
    n_comp, comp_labels = connected_components(adj, directed=False)

    comp_face_lists: List[np.ndarray] = []
    for cid in range(n_comp):
        cf = f_welded[comp_labels == cid]
        comp_face_lists.append(cf)
        cv0 = v_welded[cf[:, 0]]
        cv1 = v_welded[cf[:, 1]]
        cv2 = v_welded[cf[:, 2]]
        vol6 = np.einsum("ij,ij->i", cv0, np.cross(cv1, cv2))
        vol = _FSUM(vol6.tolist()) / 6.0
        if not _ISFINITE(vol) or vol <= _MIN_COMPONENT_VOLUME_MM3:
            return False, empty_n, empty_a

    # Self-intersection check (exact check_patch=True)
    si_eps = 1e-9 * max(2.0 * scale, 1.0)
    try:
        n_si, _ = _SELF_INTERSECTIONS(v_welded, f_welded, eps=si_eps, check_patch=True)
    except (ValueError, TypeError):
        return False, empty_n, empty_a
    if int(n_si) > 0:
        return False, empty_n, empty_a

    # Reject strictly nested outward shells on multi-component meshes (winding > 0.5 inside another)
    if n_comp >= 2:
        for i_c in range(n_comp):
            cf_i = comp_face_lists[i_c]
            sample_pt = np.mean(v_welded[cf_i[0]], axis=0, keepdims=True)
            for j_c in range(n_comp):
                if i_c == j_c:
                    continue
                w_val = float(_generalized_winding_numbers(sample_pt, v_welded, comp_face_lists[j_c])[0])
                if not _ISFINITE(w_val) or abs(w_val) > 0.5:
                    return False, empty_n, empty_a

    return True, unit_normals, areas


def _caliper_events(xy: np.ndarray, radii: np.ndarray) -> List[float]:
    """Outward normals where the extreme point of the convex hull of disks changes."""
    # For active disk i, disk j starts beating it when (p_j-p_i).u = r_i-r_j
    # with positive angular derivative. Skip concentric and contained pairs.
    events = [0.0, math.pi / 2]
    angle = 0.0
    while angle < math.tau:
        u = np.array([math.cos(angle), math.sin(angle)])
        scores = xy @ u + radii
        tied = np.flatnonzero(scores >= scores.max() - 1e-11)
        i = tied[np.argmax(xy[tied] @ np.array([-u[1], u[0]]))]
        delta = xy - xy[i]
        lengths = np.hypot(delta[:, 0], delta[:, 1])
        dr = radii[i] - radii
        crossing = lengths > np.abs(dr)
        roots = (np.arctan2(delta[crossing, 1], delta[crossing, 0])
                 - np.arccos(dr[crossing] / lengths[crossing])) % math.tau
        later = roots[roots > angle + 1e-13]
        if not len(later):
            break
        angle = float(later.min())
        events.append(angle % (math.pi / 2))
    return sorted(set(events))


def _plate_extents(guide_xy: np.ndarray, pin_xy: np.ndarray, radii: np.ndarray,
                   plate: Tuple[float, float, float]) -> Tuple[float, float]:
    """Minimize the larger occupied plate fraction over all free yaw angles.

    Between caliper events each width is A cos(t) + B sin(t) + C and
    concave (the extreme centers have nonnegative projected separation).
    Thus only endpoints and crossings of the two normalized widths matter.
    """
    try:
        hull = guide_xy[ConvexHull(guide_xy).vertices]
    except (QhullError, ValueError):
        hull = guide_xy
    xy = np.vstack((hull, pin_xy))
    r = np.concatenate((np.zeros(len(hull)), radii))
    events = _caliper_events(xy, r)
    best = (math.inf, math.inf, math.inf)

    def widths(t: float) -> np.ndarray:
        c, s = math.cos(t), math.sin(t)
        return xy @ np.array([[c, -s], [s, c]])

    def consider(t: float) -> None:
        nonlocal best
        projections = widths(t)
        spans = (projections + r[:, None]).max(axis=0) + (r[:, None] - projections).max(axis=0)
        long, short = sorted(map(float, spans), reverse=True)
        ratio = max(long / max(plate[:2]), short / min(plate[:2]))
        best = min(best, (ratio, long, short))

    for start, end in zip(events, events[1:]):
        consider(start)
        projections = widths((start + end) / 2)
        hi = (projections + r[:, None]).argmax(axis=0)
        lo = (r[:, None] - projections).argmax(axis=0)
        dx, dy = xy[hi] - xy[lo]
        offsets = r[hi] + r[lo]
        for bx, by in (plate[:2], plate[1::-1]):
            a, b = by * dx - bx * np.array([dy[1], -dy[0]])
            c = by * offsets[0] - bx * offsets[1]
            length = _HYPOT(a, b)
            if length > 0 and abs(c) <= length:
                phase = _ATAN2(b, a)
                half = math.acos(-c / length)
                for root in ((phase + half) % math.tau, (phase - half) % math.tau):
                    if start < root < end:
                        consider(root)
    return best[1], best[2]


# =============================================================================
# Exact continuous 3D segment-to-triangle & segment-to-cylinder kernels
# =============================================================================


def _point_to_triangles_dist_vec(p: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Exact Voronoi-region Euclidean distance from point ``p (3,)`` to triangles ``(M, 3)``."""
    ab = v1 - v0
    ac = v2 - v0
    ap = p[None, :] - v0

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p[None, :] - v1
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p[None, :] - v2
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    closest = np.empty_like(v0)
    done = np.zeros(v0.shape[0], dtype=bool)

    m1 = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(m1):
        closest[m1] = v0[m1]
        done |= m1

    m2 = (~done) & (d3 >= 0.0) & (d4 <= d3)
    if np.any(m2):
        closest[m2] = v1[m2]
        done |= m2

    m3 = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m3):
        denom = d1[m3] - d3[m3]
        t = np.where(denom > 0.0, d1[m3] / np.where(denom > 0.0, denom, 1.0), 0.0)
        closest[m3] = v0[m3] + t[:, None] * ab[m3]
        done |= m3

    m4 = (~done) & (d6 >= 0.0) & (d5 <= d6)
    if np.any(m4):
        closest[m4] = v2[m4]
        done |= m4

    m5 = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m5):
        denom = d2[m5] - d6[m5]
        w = np.where(denom > 0.0, d2[m5] / np.where(denom > 0.0, denom, 1.0), 0.0)
        closest[m5] = v0[m5] + w[:, None] * ac[m5]
        done |= m5

    m6 = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m6):
        num = d4[m6] - d3[m6]
        denom = num + (d5[m6] - d6[m6])
        w = np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), 0.0)
        closest[m6] = v1[m6] + w[:, None] * (v2[m6] - v1[m6])
        done |= m6

    m7 = ~done
    if np.any(m7):
        denom = va[m7] + vb[m7] + vc[m7]
        safe = np.where(denom > 0.0, denom, 1.0)
        vv = vb[m7] / safe
        ww = vc[m7] / safe
        closest[m7] = v0[m7] + vv[:, None] * ab[m7] + ww[:, None] * ac[m7]

    diff = p[None, :] - closest
    return np.sqrt(np.maximum(np.einsum("ij,ij->i", diff, diff), 0.0))


def _segment_to_segments_dist_vec(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    """Exact Ericson §5.1.9 Euclidean distance between segment ``[p1, q1]`` and segments ``[p2, q2] (M, 3)``."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1[None, :] - p2
    a = float(np.dot(d1, d1))
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = r @ d1
    b = d2 @ d1

    safe_a = a if a > 0.0 else 1.0
    safe_e = np.where(e > 0.0, e, 1.0)
    cross = np.cross(d1[None, :], d2)
    denom = np.einsum("ij,ij->i", cross, cross)
    well = (a > 0.0) & (e > 0.0) & (denom > 1e-12 * a * e)
    safe_denom = np.where(well, denom, 1.0)

    s = np.where(well, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)
    t_num = b * s + f
    t = np.empty_like(s)
    below = t_num < 0.0
    above = t_num > e
    mid = ~(below | above)
    if np.any(below):
        t[below] = 0.0
        s[below] = np.clip(-c[below] / safe_a, 0.0, 1.0)
    if np.any(above):
        t[above] = 1.0
        s[above] = np.clip((b[above] - c[above]) / safe_a, 0.0, 1.0)
    if np.any(mid):
        t[mid] = t_num[mid] / safe_e[mid]

    # Exact fallback for parallel/near-parallel pairs: evaluate all 4 endpoint projections
    ill = ~well
    if np.any(ill):
        idx = np.flatnonzero(ill)
        d_best = np.full(idx.shape[0], np.inf, dtype=np.float64)
        for s_end in (0.0, 1.0):
            pt = p1 + s_end * d1
            w = pt[None, :] - p2[idx]
            tt = np.where(e[idx] > 0.0, np.clip(np.einsum("ij,ij->i", w, d2[idx]) / safe_e[idx], 0.0, 1.0), 0.0)
            diff_e = w - tt[:, None] * d2[idx]
            d_best = np.minimum(d_best, np.sqrt(np.maximum(np.einsum("ij,ij->i", diff_e, diff_e), 0.0)))
        for t_end, pt_arr in ((0.0, p2[idx]), (1.0, q2[idx])):
            w = pt_arr - p1[None, :]
            ss = np.clip((w @ d1) / safe_a, 0.0, 1.0) if a > 0.0 else np.zeros(idx.shape[0], dtype=np.float64)
            diff_e = w - ss[:, None] * d1[None, :]
            d_best = np.minimum(d_best, np.sqrt(np.maximum(np.einsum("ij,ij->i", diff_e, diff_e), 0.0)))
        c1 = p1[None, :] + s[:, None] * d1[None, :]
        c2 = p2 + t[:, None] * d2
        diff = c1 - c2
        out = np.sqrt(np.maximum(np.einsum("ij,ij->i", diff, diff), 0.0))
        out[idx] = np.minimum(out[idx], d_best)
        return out

    c1 = p1[None, :] + s[:, None] * d1[None, :]
    c2 = p2 + t[:, None] * d2
    diff = c1 - c2
    return np.sqrt(np.maximum(np.einsum("ij,ij->i", diff, diff), 0.0))


def _segment_intersects_triangles_vec(
    p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray
) -> bool:
    """Exact Möller-Trumbore segment-triangle piercing test across ``(M, 3)`` triangles."""
    seg = p1 - p0
    seg_len = float(np.linalg.norm(seg))
    if seg_len <= 0.0:
        return False
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(seg[None, :], e2)
    det = np.einsum("ij,ij->i", e1, h)
    # Non-parallel triangles
    scale_det = 1e-12 * seg_len * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    valid = np.abs(det) > scale_det
    if not np.any(valid):
        return False
    inv_det = 1.0 / det[valid]
    s = p0[None, :] - v0[valid]
    u = inv_det * np.einsum("ij,ij->i", s, h[valid])
    q = np.cross(s, e1[valid])
    v = inv_det * (q @ seg)
    t = inv_det * np.einsum("ij,ij->i", e2[valid], q)
    eps = 1e-12
    hit = (u >= -eps) & (v >= -eps) & ((u + v) <= 1.0 + eps) & (t >= -eps) & (t <= 1.0 + eps)
    return bool(np.any(hit))


def _segment_to_triangles_min_dist(
    p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray
) -> float:
    """Exact continuous 3D Euclidean distance from segment ``[p0, p1]`` to triangle set."""
    if v0.shape[0] == 0:
        return math.inf
    if _segment_intersects_triangles_vec(p0, p1, v0, v1, v2):
        return 0.0
    d_p0 = float(np.min(_point_to_triangles_dist_vec(p0, v0, v1, v2)))
    if d_p0 <= 1e-15:
        return 0.0
    d_p1 = float(np.min(_point_to_triangles_dist_vec(p1, v0, v1, v2)))
    best = min(d_p0, d_p1)
    if best <= 1e-15:
        return 0.0
    for ea, eb in ((v0, v1), (v1, v2), (v2, v0)):
        d_edge = float(np.min(_segment_to_segments_dist_vec(p0, p1, ea, eb)))
        if d_edge < best:
            best = d_edge
            if best <= 1e-15:
                return 0.0
    return _clean_zero(best)


def _segment_to_finite_cylinder_signed_dist(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    cyl_entry: np.ndarray,
    cyl_exit: np.ndarray,
    cyl_radius: float,
) -> float:
    """Exact continuous minimum signed distance from segment ``[seg_a, seg_b]`` to finite closed cylinder.

    Negative when segment enters cylinder interior; positive when strictly outside.
    Global minimum over ``t in [0, 1]`` is found to ``< 1e-13 mm`` by splitting at all
    critical axial/radial knots and running 65-step golden-section minimization on each piece.
    """
    c_vec = cyl_exit - cyl_entry
    c_len = float(np.linalg.norm(c_vec))
    u_c = c_vec / c_len
    d_seg = seg_b - seg_a

    def _sd_at(t: float) -> float:
        x = seg_a + t * d_seg
        rel = x - cyl_entry
        s = float(np.dot(rel, u_c))
        perp = rel - s * u_c
        rho = float(np.linalg.norm(perp))
        d_ax = max(0.0, -s, s - c_len)
        d_rad = max(0.0, rho - cyl_radius)
        if d_ax == 0.0 and d_rad == 0.0:
            return -min(cyl_radius - rho, s, c_len - s)
        return _HYPOT(d_ax, d_rad)

    knots: List[float] = [0.0, 1.0]
    s0 = float(np.dot(seg_a - cyl_entry, u_c))
    ds = float(np.dot(d_seg, u_c))
    if abs(ds) > 1e-15:
        for s_target in (0.0, c_len):
            tk = (s_target - s0) / ds
            if 0.0 < tk < 1.0:
                knots.append(tk)
    # Closest radial approach to infinite cylinder axis
    r0 = (seg_a - cyl_entry) - s0 * u_c
    dr = d_seg - ds * u_c
    dr2 = float(np.dot(dr, dr))
    if dr2 > 1e-24:
        tr = -float(np.dot(r0, dr)) / dr2
        if 0.0 < tr < 1.0:
            knots.append(tr)
    knots.sort()

    # Deduplicate knots
    uniq_knots: List[float] = [knots[0]]
    for tk in knots[1:]:
        if tk - uniq_knots[-1] > 1e-14:
            uniq_knots.append(tk)
    if uniq_knots[-1] < 1.0:
        uniq_knots.append(1.0)

    best = min(_sd_at(tk) for tk in uniq_knots)
    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    inv_phi2 = (3.0 - math.sqrt(5.0)) * 0.5
    for idx in range(len(uniq_knots) - 1):
        a = uniq_knots[idx]
        b = uniq_knots[idx + 1]
        if b - a <= 1e-14:
            continue
        c_pt = a + inv_phi2 * (b - a)
        d_pt = a + inv_phi * (b - a)
        fc = _sd_at(c_pt)
        fd = _sd_at(d_pt)
        for _ in range(65):
            if fc <= fd:
                b = d_pt
                d_pt = c_pt
                fd = fc
                c_pt = a + inv_phi2 * (b - a)
                fc = _sd_at(c_pt)
            else:
                a = c_pt
                c_pt = d_pt
                fc = fd
                d_pt = a + inv_phi * (b - a)
                fd = _sd_at(d_pt)
        val = min(fc, fd, _sd_at(0.5 * (a + b)))
        if val < best:
            best = val
    return _clean_zero(best)


# =============================================================================
# Overhang & local-minimum print island detection
# =============================================================================


def _worst_tip_distance(triangle: np.ndarray, tree: cKDTree) -> float:
    """Exact maximum of nearest-tip distance on one closed triangle.

    Clip each tip's 3D Voronoi cell to the triangle. Within a cell the
    distance is convex, so a maximum occurs at a clipped polygon vertex.
    """
    distances, nearest = tree.query(triangle)
    worst = float(max(distances))
    if np.all(nearest == nearest[0]):
        return worst
    center = triangle.mean(axis=0)
    radius = float(np.linalg.norm(triangle - center, axis=1).max())
    # A site farther than d(center) + 2R cannot win anywhere on the face.
    candidates = tree.query_ball_point(center, tree.query(center)[0] + 2 * radius + 1e-10)
    sites = tree.data[candidates]
    for site in sites:
        # Signed bisector tests are affine along every polygon edge.
        poly = triangle
        directions = sites - site
        offsets = np.einsum("ij,ij->i", directions, directions) / 2
        side = directions @ (triangle - site).T - offsets[:, None]
        if np.any(side.min(axis=1) > 0):
            continue
        for j in np.flatnonzero(side.max(axis=1) > 0):
            signed = (poly - site) @ directions[j] - offsets[j]
            clipped = []
            for i, value in enumerate(signed):
                prev = signed[i - 1]
                if (prev > 0) != (value > 0):
                    clipped.append(poly[i - 1] + (poly[i] - poly[i - 1]) * (prev / (prev - value)))
                if value <= 0:
                    clipped.append(poly[i])
            if not clipped:
                poly = None
                break
            poly = np.asarray(clipped)
        if poly is not None:
            worst = max(worst, float(tree.query(poly)[0].max()))
    return worst


def _detect_overhangs_and_islands(
    v_rel: np.ndarray,
    faces: np.ndarray,
    unit_normals: np.ndarray,
    areas: np.ndarray,
    up: np.ndarray,
    origin_rel: np.ndarray,
    scale: float,
    support_tips_rel: np.ndarray,
    tip_radii: np.ndarray,
    thresholds: GuidePrintSupportThresholds,
) -> Tuple[int, float, int, int, float, Optional[float], bool]:
    """Detect downward overhang triangles, local-minimum print islands, and worst overhang spacing."""
    n_v = int(v_rel.shape[0])
    n_f = int(faces.shape[0])
    z_v = (v_rel - origin_rel[None, :]) @ up
    neg_up = -up
    dot_down = unit_normals @ neg_up
    cross_down = np.linalg.norm(np.cross(unit_normals, neg_up[None, :]), axis=1)
    theta_down_deg = np.degrees(np.arctan2(cross_down, dot_down))
    overhang_deg = 90.0 - theta_down_deg

    ov_thr = thresholds.max_unsupported_overhang_deg
    ov_mask = overhang_deg > (ov_thr + _btol(ov_thr))
    n_ov = int(np.count_nonzero(ov_mask))
    ov_area = _clean_zero(_FSUM(areas[ov_mask].tolist())) if n_ov > 0 else 0.0

    # Build vertex adjacency from mesh edges
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    all_e = np.vstack((e01, e12, e20))
    u_e = np.unique(np.sort(all_e, axis=1), axis=0)

    # Level-set equivalence components (vertices at equal height within SE(3)-invariant eps_z)
    eps_z = _LEVEL_SET_REL_TOL * max(1.0, scale)
    dz_e = np.abs(z_v[u_e[:, 0]] - z_v[u_e[:, 1]])
    same_lvl = dz_e <= eps_z
    eq_e = u_e[same_lvl]
    if eq_e.shape[0] > 0:
        eq_rows = np.concatenate((eq_e[:, 0], eq_e[:, 1]))
        eq_cols = np.concatenate((eq_e[:, 1], eq_e[:, 0]))
        eq_g = csr_matrix((np.ones(len(eq_rows), dtype=np.int8), (eq_rows, eq_cols)), shape=(n_v, n_v))
        n_lvl, lvl_labels = connected_components(eq_g, directed=False)
    else:
        n_lvl = n_v
        lvl_labels = np.arange(n_v, dtype=np.int64)

    # Mark level components that have ANY edge neighbor strictly below them
    has_lower = np.zeros(n_lvl, dtype=bool)
    diff_e = u_e[~same_lvl]
    if diff_e.shape[0] > 0:
        za = z_v[diff_e[:, 0]]
        zb = z_v[diff_e[:, 1]]
        a_higher = za > zb + eps_z
        b_higher = zb > za + eps_z
        if np.any(a_higher):
            has_lower[lvl_labels[diff_e[a_higher, 0]]] = True
        if np.any(b_higher):
            has_lower[lvl_labels[diff_e[b_higher, 1]]] = True

    # Build vertex -> incident faces list
    vert_to_faces: List[List[int]] = [[] for _ in range(n_v)]
    for fid in range(n_f):
        a, b, c = int(faces[fid, 0]), int(faces[fid, 1]), int(faces[fid, 2])
        vert_to_faces[a].append(fid)
        vert_to_faces[b].append(fid)
        vert_to_faces[c].append(fid)

    # Edge-adjacency among overhang faces to collect connected overhang islands
    ov_adj: Dict[int, List[int]] = {}
    if n_ov > 0:
        ov_ids = np.flatnonzero(ov_mask)
        edge_to_ov: Dict[Tuple[int, int], List[int]] = {}
        for fid in ov_ids.tolist():
            a, b, c = int(faces[fid, 0]), int(faces[fid, 1]), int(faces[fid, 2])
            for p_i, q_i in ((a, b), (b, c), (c, a)):
                ek = (p_i, q_i) if p_i < q_i else (q_i, p_i)
                edge_to_ov.setdefault(ek, []).append(fid)
        for flist in edge_to_ov.values():
            if len(flist) == 2:
                f0, f1 = flist[0], flist[1]
                ov_adj.setdefault(f0, []).append(f1)
                ov_adj.setdefault(f1, []).append(f0)

    # Identify local-minimum print islands (raised off build plate > _PLATE_CONTACT_TOL_MM)
    min_lvl_ids = np.flatnonzero(~has_lower)
    cup_detected = False
    has_supports = support_tips_rel.shape[0] > 0
    tip_tree = cKDTree(support_tips_rel) if has_supports else None

    lvl_to_verts: Dict[int, List[int]] = {}
    for vid in range(n_v):
        lid = int(lvl_labels[vid])
        if not has_lower[lid]:
            lvl_to_verts.setdefault(lid, []).append(vid)

    n_islands = 0
    n_unsup_islands = 0
    unsup_face_set: set[int] = set()

    for lid in min_lvl_ids.tolist():
        vids = lvl_to_verts.get(lid)
        if not vids:
            continue
        v_arr = np.asarray(vids, dtype=np.int64)
        z_basin = float(np.min(z_v[v_arr]))
        # A raised rim blocks drainage when a local minimum of the surface
        # faces upward into free space (solid below, air above). A level path
        # to a drain joins this component to a lower edge and excludes it from
        # min_lvl_ids. Distinguish upward-facing cavity floors from incident
        # inward-leaning ("bottleneck") walls, and probe strictly below sharp
        # mixed-normal minima via generalized winding number.
        incident = {fid for vid in vids for fid in vert_to_faces[vid]}
        flat_faces = [fid for fid in incident if np.all(lvl_labels[faces[fid]] == lid)]
        down_faces = {fid for fid in incident if dot_down[fid] > 1e-9}
        is_cup_basin = False
        if flat_faces:
            if any(dot_down[fid] < -1e-9 for fid in flat_faces):
                is_cup_basin = True
        elif not down_faces:
            if any(dot_down[fid] < -1e-9 for fid in incident):
                is_cup_basin = True
        elif any(dot_down[fid] < -1e-9 for fid in incident):
            v0 = int(v_arr[int(np.argmin(z_v[v_arr]))])
            p0 = v_rel[v0]
            non_inc = np.ones(n_f, dtype=bool)
            non_inc[vert_to_faces[v0]] = False
            if np.any(non_inc):
                other_f = faces[non_inc]
                d_other = float(np.min(_point_to_triangles_dist_vec(p0, *v_rel[other_f.T])))
                delta = 0.25 * d_other
            else:
                delta = 0.25 * max(1.0, scale)
            if delta > 0.0:
                probe = (p0 - delta * up)[None, :]
                is_cup_basin = bool(_generalized_winding_numbers(probe, v_rel, faces)[0] > 0.5)
        if is_cup_basin:
            cup_detected = True
            continue
        if not down_faces:
            continue
        if abs(z_basin) <= _PLATE_CONTACT_TOL_MM:
            continue

        # Expand through edge-adjacent overhang faces belonging to the same basin
        island_faces = set(down_faces)
        queue = [fid for fid in down_faces if bool(ov_mask[fid])]
        while queue:
            cur = queue.pop()
            for nb in ov_adj.get(cur, ()):
                if nb not in island_faces:
                    island_faces.add(nb)
                    queue.append(nb)

        n_islands += 1
        # Contact must reach this particular minimum (point, ridge or
        # flat patch). Nearby tips on a different island do not anchor it.
        edges = eq_e[lvl_labels[eq_e[:, 0]] == lid]
        flat = [fid for fid in flat_faces if fid in down_faces]
        is_supported = False
        for tip, radius in zip(support_tips_rel, tip_radii):
            limit = radius + _PLATE_CONTACT_TOL_MM
            if np.min(np.linalg.norm(v_rel[v_arr] - tip, axis=1)) <= limit:
                is_supported = True
                break
            if len(edges):
                a, b = v_rel[edges.T]
                ab = b - a
                t = np.einsum("ij,ij->i", tip - a, ab) / np.einsum("ij,ij->i", ab, ab)
                closest = a + np.clip(t, 0, 1)[:, None] * ab
                if np.min(np.linalg.norm(closest - tip, axis=1)) <= limit:
                    is_supported = True
                    break
            if flat and np.min(_point_to_triangles_dist_vec(tip, *v_rel[faces[flat].T])) <= limit:
                is_supported = True
                break

        if not is_supported:
            n_unsup_islands += 1
            unsup_face_set.update(island_faces)

    unsup_island_area = (
        _clean_zero(_FSUM([float(areas[fid]) for fid in sorted(unsup_face_set)]))
        if unsup_face_set
        else 0.0
    )

    max_ov_dist = None
    if n_ov and tip_tree is not None:
        max_ov_dist = max(_worst_tip_distance(v_rel[face], tip_tree) for face in faces[ov_mask])

    return n_ov, ov_area, n_islands, n_unsup_islands, unsup_island_area, max_ov_dist, cup_detected


# =============================================================================
# Public QC evaluator
# =============================================================================


def _snapshot_spec(item: Any, cls: type, fields: FrozenSet[str]) -> Any:
    """Detach immutable scalar and tuple values before resuming an iterable."""
    try:
        raw = _VALIDATE_STRICT_DC(item, fields, label="spec", expected_type=cls)
    except _PHI_GUARD_ERROR:
        raise GuidePrintSupportQCError("INVALID_SPEC_FIELDS") from None
    snapshot = object.__new__(cls)
    vars(snapshot).update(raw)
    cls.validate(snapshot)
    return snapshot


def evaluate_guide_print_support_qc(
    guide_vertices_lps: object,
    guide_faces: object,
    *,
    intaglio_face_indices: Sequence[int],
    orientation: BuildOrientationSpec,
    sleeve_keepouts: Iterable[SleeveKeepoutSpec],
    support_pins: Iterable[SupportPinSpec],
    thresholds: GuidePrintSupportThresholds,
    case_id: str = "PRT-46",
) -> GuidePrintSupportQC:
    """Evaluate SLA/DLP surgical guide build-plate orientation & support-pin printability QC.

    All coordinates are in ``CBCT_LPS`` (mm). Zero hardcoded clinical or printer
    defaults; every parameter in ``orientation`` and ``thresholds`` is mandatory.
    Fails closed with :class:`GuidePrintSupportQCError` on invalid input types,
    duplicate IDs, PHI/F06 leaks, or malformed arrays; returns a structured
    ``FAIL`` result with ``MESH_TOPOLOGY_INVALID`` on open/inverted/non-manifold/
    self-intersecting/nested guide meshes.
    """
    clean_case_id = _guard_id(case_id, "case_id")

    if type(orientation) is not BuildOrientationSpec:
        raise GuidePrintSupportQCError("orientation: EXPECTED_EXACT_BUILD_ORIENTATION_SPEC")
    orientation = _snapshot_spec(orientation, BuildOrientationSpec, _ORIENTATION_FIELDS)

    if type(thresholds) is not GuidePrintSupportThresholds:
        raise GuidePrintSupportQCError("thresholds: EXPECTED_EXACT_THRESHOLDS")
    thresholds = _snapshot_spec(thresholds, GuidePrintSupportThresholds, _THRESHOLD_FIELDS)

    # Validate sleeve_keepouts sequence & NFC/NFD/NFKC canonical uniqueness
    if isinstance(sleeve_keepouts, (str, bytes, bytearray, _AbcMapping)) or not isinstance(sleeve_keepouts, _AbcIterable):
        raise GuidePrintSupportQCError("sleeve_keepouts: INVALID_SEQUENCE")
    keepouts_list: List[SleeveKeepoutSpec] = []
    seen_sleeves: set[str] = set()
    for item in sleeve_keepouts:
        if len(keepouts_list) >= _MAX_KEEPOUTS:
            raise GuidePrintSupportQCError("sleeve_keepouts: MAX_KEEPOUTS_EXCEEDED")
        if type(item) is not SleeveKeepoutSpec:
            raise GuidePrintSupportQCError("sleeve_keepouts: EXPECTED_EXACT_SLEEVE_KEEPOUT_SPEC")
        item = _snapshot_spec(item, SleeveKeepoutSpec, _SLEEVE_FIELDS)
        ck = _canon_id_key(item.sleeve_id)
        if ck in seen_sleeves:
            raise GuidePrintSupportQCError("sleeve_keepouts: DUPLICATE_SLEEVE_ID")
        seen_sleeves.add(ck)
        keepouts_list.append(item)

    # Validate support_pins sequence & NFC/NFD/NFKC canonical uniqueness
    if isinstance(support_pins, (str, bytes, bytearray, _AbcMapping)) or not isinstance(support_pins, _AbcIterable):
        raise GuidePrintSupportQCError("support_pins: INVALID_SEQUENCE")
    supports_list: List[SupportPinSpec] = []
    seen_supports: set[str] = set()
    for item in support_pins:
        if len(supports_list) >= _MAX_SUPPORTS:
            raise GuidePrintSupportQCError("support_pins: MAX_SUPPORTS_EXCEEDED")
        if type(item) is not SupportPinSpec:
            raise GuidePrintSupportQCError("support_pins: EXPECTED_EXACT_SUPPORT_PIN_SPEC")
        item = _snapshot_spec(item, SupportPinSpec, _SUPPORT_FIELDS)
        ck = _canon_id_key(item.support_id)
        if ck in seen_supports:
            raise GuidePrintSupportQCError("support_pins: DUPLICATE_SUPPORT_ID")
        seen_supports.add(ck)
        supports_list.append(item)

    verts = _coerce_vertices_lps(guide_vertices_lps)
    faces = _coerce_faces(guide_faces, int(verts.shape[0]))
    intaglio_idx = _coerce_intaglio_indices(intaglio_face_indices, int(faces.shape[0]))

    # Two-pass centroid recentering for SE(3) 1000 mm cancellation immunity
    used_verts = verts[np.unique(faces)]
    centroid = _two_pass_mean3(used_verts)
    v_rel_raw = verts - centroid[None, :]

    v_welded, f_welded, scale = _weld_vertices_se3(v_rel_raw, faces)
    topo_ok, unit_normals, areas = _validate_closed_guide_topology(v_welded, f_welded, scale)

    n_f = int(f_welded.shape[0])
    n_int = int(intaglio_idx.shape[0])
    n_slv = len(keepouts_list)
    n_sup = len(supports_list)

    digest = hashlib.sha256()
    for array in (verts, faces, intaglio_idx):
        digest.update(str((array.dtype, array.shape)).encode("ascii"))
        digest.update(np.ascontiguousarray(array))
    for specs in (keepouts_list, supports_list):
        digest.update(_JSON_DUMPS([vars(item) for item in specs], sort_keys=True, allow_nan=False).encode("utf-8"))

    if not topo_ok:
        return _evaluated_result(
            _input_digest=digest.hexdigest(),
            case_id=clean_case_id,
            orientation=orientation,
            thresholds=thresholds,
            mesh_topology_valid=False,
            n_vertices_welded=int(v_welded.shape[0]),
            n_faces=n_f,
            n_intaglio_faces=n_int,
            n_sleeve_keepouts=n_slv,
            n_support_pins=n_sup,
            n_contacting_supports=0,
            suction_cup_detected=None,
            build_min_height_mm=None,
            build_max_height_mm=None,
            n_overhang_faces=0,
            overhang_area_mm2=0.0,
            n_print_islands=0,
            n_unsupported_islands=0,
            unsupported_island_area_mm2=0.0,
            guide_horizontal_extents_mm=None,
            guide_min_height_mm=None,
            guide_max_height_mm=None,
            fits_build_envelope=None,
            min_intaglio_support_clearance_mm=None,
            min_sleeve_bore_support_clearance_mm=None,
            max_overhang_to_support_mm=None,
            max_support_strut_angle_deg=None,
            status="FAIL",
            passed=False,
            failure_reasons=("MESH_TOPOLOGY_INVALID",),
        )

    up = np.asarray(orientation.build_up_dir_lps, dtype=np.float64)
    origin_rel = np.asarray(orientation.build_origin_lps, dtype=np.float64) - centroid
    e1, e2 = _orthonormal_basis_from_up(up)

    # 1. Build-plate standoff & SE(3)-invariant build-envelope extents
    rel_from_origin = v_welded - origin_rel[None, :]
    z_coords = rel_from_origin @ up
    g_min_h = _clean_zero(float(np.min(z_coords)))
    g_max_h = _clean_zero(float(np.max(z_coords)))
    # The projected strut is a capsule, i.e. the hull of its endpoint disks.
    # Its base is cut flat on the plate. Keep guide-only standoff separate.
    basis = np.column_stack((e1, e2))
    radii = np.array([p.tip_radius_mm for p in supports_list])
    endpoints = np.array([(p.tip_lps, p.base_lps) for p in supports_list]).reshape(-1, 2, 3) - centroid
    g_horiz = _plate_extents(v_welded @ basis, endpoints.reshape(-1, 3) @ basis,
                             radii.repeat(2), orientation.build_volume_xyz_mm)
    build_min, build_max = g_min_h, g_max_h
    contacting = np.zeros(n_sup, dtype=bool)
    if n_sup:
        heights = (endpoints - origin_rel) @ up
        build_min = min(build_min, float(heights.min()))
        build_max = max(build_max, float(heights[:, 1].max()), float((heights[:, 0] + radii).max()))
        downward = f_welded[unit_normals @ up < -1e-9]
        down_tri = v_welded[downward.T]

    # 2. Exact continuous support-to-intaglio clearance, sleeve-bore clearance, and strut angle
    int_v0 = v_welded[f_welded[intaglio_idx, 0]]
    int_v1 = v_welded[f_welded[intaglio_idx, 1]]
    int_v2 = v_welded[f_welded[intaglio_idx, 2]]

    if n_sup > 0:
        min_int_clr = math.inf
        min_slv_clr: Optional[float] = math.inf if n_slv > 0 else None
        max_ang = 0.0
        tips_rel = endpoints[:, 0]

        slv_entries = [np.asarray(k.entry_lps, dtype=np.float64) - centroid for k in keepouts_list]
        slv_exits = [np.asarray(k.exit_lps, dtype=np.float64) - centroid for k in keepouts_list]
        slv_radii = [k.bore_radius_mm + k.keepout_radial_margin_mm for k in keepouts_list]

        for idx_s, pin in enumerate(supports_list):
            tip_r, base_r = endpoints[idx_s]
            tip_z, base_z = heights[idx_s]
            if abs(base_z) <= _PLATE_CONTACT_TOL_MM and tip_z > base_z and len(downward):
                gap = float(_point_to_triangles_dist_vec(tip_r, *down_tri).min())
                contacting[idx_s] = gap <= pin.tip_radius_mm + _PLATE_CONTACT_TOL_MM

            # Exact continuous 3D segment-to-intaglio-triangle clearance
            d_int = _segment_to_triangles_min_dist(base_r, tip_r, int_v0, int_v1, int_v2) - pin.tip_radius_mm
            if d_int < min_int_clr:
                min_int_clr = d_int

            # Exact continuous 3D segment-to-finite-cylinder sleeve bore clearance
            if min_slv_clr is not None:
                for c_en, c_ex, c_rad in zip(slv_entries, slv_exits, slv_radii):
                    d_cyl = _segment_to_finite_cylinder_signed_dist(base_r, tip_r, c_en, c_ex, c_rad) - pin.tip_radius_mm
                    if d_cyl < min_slv_clr:
                        min_slv_clr = d_cyl

            # Support strut inclination from vertical (+build_up_dir_lps) via Kahan atan2 (zero loss near 0/180 deg)
            strut_vec = tip_r - base_r
            strut_u = np.asarray(_safe_unit_vec3(strut_vec, "support_strut"), dtype=np.float64)
            sin_a = float(np.linalg.norm(np.cross(strut_u, up)))
            cos_a = float(np.dot(strut_u, up))
            ang_deg = _DEGREES(_ATAN2(sin_a, cos_a))
            if ang_deg > max_ang:
                max_ang = ang_deg

        min_int_out: Optional[float] = _clean_zero(min_int_clr)
        min_slv_out: Optional[float] = None if min_slv_clr is None else _clean_zero(min_slv_clr)
        max_ang_out: Optional[float] = _clean_zero(max_ang)
    else:
        tips_rel = np.empty((0, 3), dtype=np.float64)
        min_int_out = None
        min_slv_out = None
        max_ang_out = None

    # 3. Overhang triangles, local-minimum print islands, and worst overhang support spacing
    n_contact = int(contacting.sum())
    n_ov, ov_area, n_isl, n_un_isl, un_isl_area, max_ov_dist, cup = _detect_overhangs_and_islands(
        v_welded,
        f_welded,
        unit_normals,
        areas,
        up,
        origin_rel,
        scale,
        tips_rel[contacting],
        radii[contacting],
        thresholds,
    )

    fits_env, reasons, status, passed = _compute_expected_outcome(
        mesh_topology_valid=True,
        orientation=orientation,
        thresholds=thresholds,
        n_sleeve_keepouts=n_slv,
        n_support_pins=n_sup,
        n_contacting_supports=n_contact,
        suction_cup_detected=cup,
        build_min_height_mm=build_min,
        build_max_height_mm=build_max,
        n_overhang_faces=n_ov,
        n_unsupported_islands=n_un_isl,
        unsupported_island_area_mm2=un_isl_area,
        guide_horizontal_extents_mm=g_horiz,
        guide_min_height_mm=g_min_h,
        guide_max_height_mm=g_max_h,
        min_intaglio_support_clearance_mm=min_int_out,
        min_sleeve_bore_support_clearance_mm=min_slv_out,
        max_overhang_to_support_mm=max_ov_dist,
        max_support_strut_angle_deg=max_ang_out,
    )

    return _evaluated_result(
        _input_digest=digest.hexdigest(),
        case_id=clean_case_id,
        orientation=orientation,
        thresholds=thresholds,
        mesh_topology_valid=True,
        n_vertices_welded=int(v_welded.shape[0]),
        n_faces=n_f,
        n_intaglio_faces=n_int,
        n_sleeve_keepouts=n_slv,
        n_support_pins=n_sup,
        n_contacting_supports=n_contact,
        suction_cup_detected=cup,
        build_min_height_mm=build_min,
        build_max_height_mm=build_max,
        n_overhang_faces=n_ov,
        overhang_area_mm2=ov_area,
        n_print_islands=n_isl,
        n_unsupported_islands=n_un_isl,
        unsupported_island_area_mm2=un_isl_area,
        guide_horizontal_extents_mm=g_horiz,
        guide_min_height_mm=g_min_h,
        guide_max_height_mm=g_max_h,
        fits_build_envelope=fits_env,
        min_intaglio_support_clearance_mm=min_int_out,
        min_sleeve_bore_support_clearance_mm=min_slv_out,
        max_overhang_to_support_mm=max_ov_dist,
        max_support_strut_angle_deg=max_ang_out,
        status=status,
        passed=passed,
        failure_reasons=reasons,
    )
