"""V2-144 (BSP-M4-08 / BSP-M7-11): Bone-Level vs Tissue-Level Implant Platform
Subcrestal Sink, Platform-Switching & Inter-Implant / Tooth-to-Implant Papilla
Preservation QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.

Coordinate & clinical sign conventions (``CBCT_LPS``, mm):
- ``platform_center_lps`` is the coronal prosthetic platform center of the fixture.
- ``axis_apical_to_coronal_lps`` points apically-to-coronally (toward the occlusal plane).
- Circumferential crestal bone sink at azimuth ``theta`` around the platform rim
  ``r = platform_radius_mm`` is ``s_crest(theta) = (q_crest(theta) - platform_center_lps) . u_axis``:
  - Positive ``s_crest`` = subcrestal seating (bone crest lies coronal to platform).
  - Negative ``s_crest`` = supracrestal seating (platform lies coronal to bone crest).
- For ``fixture_type == "bone_level"``:
  - Verifies 360-degree continuous sink bounds ``[min_subcrestal_sink_mm, max_subcrestal_sink_mm]``
    and platform-switching horizontal step-in
    ``platform_radius_mm - abutment_connection_radius_mm >= min_platform_switch_offset_mm``.
- For ``fixture_type == "tissue_level"``:
  - The smooth transmucosal collar extends apically from ``platform_center_lps`` by
    ``polished_collar_height_mm``. Exposed supracrestal polished collar height above the
    highest 360-degree circumferential bone crest is
    ``min(polished_collar_height_mm, -max_subcrestal_sink_mm)`` and must be
    ``>= min_tissue_level_supracrestal_collar_mm``.

Design invariants:
- Zero hardcoded clinical or vendor defaults: every threshold is mandatory on
  :class:`CrestalPlatformThresholds`.
- Exact continuous 360-degree analytical rim upper-envelope + exact 2D buccal plane section
  (zero coarse angular/ray grids -> ``< 1e-11 mm`` ``SE(3) 1000 mm`` invariance).
- Canonical zero-echo PHI / DICOM / F06 validation plus local checks for
  compound density labels and numeric tag pairs at every identifier boundary.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from dataclasses import dataclass, fields as _dc_fields
from hashlib import sha256 as _SHA256
import hmac
from json import dumps as _json_dumps
import math
import os
import re
import secrets
from typing import Any, Dict, Final, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata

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
    "PapillaPlatformQCError",
    "FAILURE_REASONS",
    "PAPILLA_PLATFORM_FAILURE_REASONS",
    "PAPILLA_PLATFORM_ALLOWED_FAILURE_REASONS",
    "PAPILLA_PLATFORM_ALLOWED_FIXTURE_TYPES",
    "PAPILLA_PLATFORM_ALLOWED_STATUSES",
    "PlatformFixtureSpec",
    "AdjacentToothRefSpec",
    "CrestalPlatformThresholds",
    "FixtureCrestalMeasurement",
    "InterImplantSpacingMeasurement",
    "ImplantToToothPapillaMeasurement",
    "PapillaPlatformQC",
    "evaluate_papilla_platform_qc",
]

# Bound module-load references so post-import monkeypatching cannot weaken validation.
_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_HMAC_NEW = hmac.new
_HMAC_COMPARE_DIGEST = hmac.compare_digest
_OS_GETPID = os.getpid

PAPILLA_PLATFORM_FAILURE_REASONS: Tuple[str, ...] = (
    "MESH_TOPOLOGY_INVALID",
    "NO_CRESTAL_BONE_OVERLAP",
    "PLATFORM_SINK_TOO_SHALLOW",
    "PLATFORM_SINK_TOO_DEEP",
    "TISSUE_LEVEL_COLLAR_SUBMERGED",
    "PLATFORM_SWITCH_OFFSET_INSUFFICIENT",
    "INTER_IMPLANT_CRESTAL_SPACING_VIOLATION",
    "IMPLANT_TO_TOOTH_SPACING_VIOLATION",
    "PAPILLA_CONTACT_TO_CREST_EXCEEDED",
    "BUCCAL_COLLAR_WALL_TOO_THIN",
    "BUCCAL_COLLAR_WALL_UNAVAILABLE",
    "PAPILLA_EVIDENCE_UNAVAILABLE",
)
FAILURE_REASONS: Tuple[str, ...] = PAPILLA_PLATFORM_FAILURE_REASONS
PAPILLA_PLATFORM_ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(PAPILLA_PLATFORM_FAILURE_REASONS)
PAPILLA_PLATFORM_ALLOWED_FIXTURE_TYPES: FrozenSet[str] = frozenset({"bone_level", "tissue_level"})
PAPILLA_PLATFORM_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

# Pure numerical / DoS bounds (NEVER clinical thresholds).
_MAX_ABS_COORD_MM: float = 1e9
_MAX_ABS_THRESHOLD: float = 1e9
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_MAX_FIXTURES: int = 128
_MAX_TEETH: int = 128
_BOUNDARY_REL_TOL: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-9
_REVERIFY_ABS_TOL: float = 1e-9
_UNIT_AXIS_TOL: float = 1e-6
_DEGEN_EDGE_SQ_TOL: float = 1e-24
_DEGEN_SIN_TOL: float = 1e-12
_TWO_PI: float = 2.0 * math.pi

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
_ALLOWED_NP_INT_TYPES: FrozenSet[type] = frozenset(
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


class PapillaPlatformQCError(ValueError):
    """Fail-closed domain error for peri-implant crestal platform & papilla QC."""


# =============================================================================
# Strict scalar, vector, identifier, and mesh validation (bool / 1e200 / 10**400 safe)
# =============================================================================


def _clean_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _float_matches(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=_REVERIFY_REL_TOL, abs_tol=_REVERIFY_ABS_TOL)


# Preserve case and word boundaries for compounds so Vietnamese labels survive.
_LOCAL_COMPOUND_MARKER: Final = re.compile(
    r"(?-i:(?<![A-Za-z])(?!(?:[cknpt]|arc)hu(?![a-z]))[a-z]{2,}(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))"
)
# In the compact pass each half of a DICOM pair can have its own hex prefix.
_LOCAL_ID_MARKER: Final = re.compile(
    r"sitehu|d[1-5]bone|(?:0x)?(?:00(?:02|08|10|12|16|18|20|28|32|38|40|42)|3006)(?:0x)?[0-9a-f]{4}"
)


def _has_local_id_marker(
    clean: str, *, _normalize=unicodedata.normalize,
    _compound=_LOCAL_COMPOUND_MARKER.search, _compact=_LOCAL_ID_MARKER.search,
) -> bool:
    normalized = _normalize("NFKC", clean)
    compact = "".join(ch for ch in normalized.casefold() if ch.isalnum())
    return _compound(normalized) is not None or _compact(compact) is not None


def _guard_id(value: object, field_name: str, *, _has_marker=_has_local_id_marker) -> str:
    try:
        clean = _VALIDATE_CLEAN_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None
    if _has_marker(clean):
        raise PapillaPlatformQCError("identifier: PHI_OR_F06_FORBIDDEN")
    return clean


def _nfc_key(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _strict_float(
    value: Any,
    name: str,
    *,
    exact_float: bool = False,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_ABS_THRESHOLD,
) -> float:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or isinstance(value, (bool, np.bool_)):
        raise PapillaPlatformQCError(f"{name}: INVALID_NUMERIC_TYPE")
    if exact_float:
        if vtype is not float:
            raise PapillaPlatformQCError(f"{name}: EXPECTED_EXACT_FLOAT")
        fv = value
    else:
        if vtype is float or vtype is int or vtype in _ALLOWED_NP_SCALAR_TYPES:
            try:
                fv = float(value)
            except (OverflowError, ValueError, TypeError):
                raise PapillaPlatformQCError(f"{name}: NUMERIC_OVERFLOW_OR_INVALID") from None
        else:
            raise PapillaPlatformQCError(f"{name}: INVALID_NUMERIC_TYPE")
    if not math.isfinite(fv):
        raise PapillaPlatformQCError(f"{name}: NON_FINITE_NUMBER")
    if max_abs is not None and abs(fv) > max_abs:
        raise PapillaPlatformQCError(f"{name}: VALUE_OUT_OF_RANGE")
    if not allow_negative and (fv < 0.0 or (fv == 0.0 and not allow_zero)):
        raise PapillaPlatformQCError(f"{name}: VALUE_OUT_OF_DOMAIN")
    return _clean_zero(fv)


def _strict_int(
    value: Any,
    name: str,
    *,
    exact_int: bool = False,
    min_value: int = 0,
    max_value: int = _MAX_FACES,
) -> int:
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or isinstance(value, (bool, np.bool_)):
        raise PapillaPlatformQCError(f"{name}: INVALID_INT_TYPE")
    if exact_int:
        if vtype is not int:
            raise PapillaPlatformQCError(f"{name}: EXPECTED_EXACT_INT")
        iv = value
    else:
        if vtype is int:
            iv = value
        elif vtype in _ALLOWED_NP_INT_TYPES:
            try:
                iv = int(value)
            except (OverflowError, ValueError, TypeError):
                raise PapillaPlatformQCError(f"{name}: INVALID_INT") from None
        else:
            raise PapillaPlatformQCError(f"{name}: INVALID_INT_TYPE")
    if iv < min_value or iv > max_value:
        raise PapillaPlatformQCError(f"{name}: INT_OUT_OF_RANGE")
    return iv


def _strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise PapillaPlatformQCError(f"{name}: EXPECTED_EXACT_BOOL")
    return value


def _coerce_vec3(
    raw: Any,
    name: str,
    *,
    exact_tuple: bool = False,
    max_abs: Optional[float] = _MAX_ABS_COORD_MM,
) -> Tuple[float, float, float]:
    if exact_tuple:
        if type(raw) is not tuple or len(raw) != 3:
            raise PapillaPlatformQCError(f"{name}: EXPECTED_EXACT_VEC3_TUPLE")
        return (
            _strict_float(raw[0], f"{name}[0]", exact_float=True, allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[1], f"{name}[1]", exact_float=True, allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[2], f"{name}[2]", exact_float=True, allow_negative=True, allow_zero=True, max_abs=max_abs),
        )
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise PapillaPlatformQCError(f"{name}: EXPECTED_VEC3")
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise PapillaPlatformQCError(f"{name}: BOOL_ARRAY_FORBIDDEN")
        if raw.ndim != 1 or raw.shape != (3,):
            raise PapillaPlatformQCError(f"{name}: EXPECTED_SHAPE_3")
        return (
            _strict_float(raw[0], f"{name}[0]", allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[1], f"{name}[1]", allow_negative=True, allow_zero=True, max_abs=max_abs),
            _strict_float(raw[2], f"{name}[2]", allow_negative=True, allow_zero=True, max_abs=max_abs),
        )
    if isinstance(raw, np.ndarray):
        raise PapillaPlatformQCError(f"{name}: ARRAY_SUBCLASS_FORBIDDEN")
    if not isinstance(raw, _AbcIterable):
        raise PapillaPlatformQCError(f"{name}: EXPECTED_VEC3")
    vals: List[float] = []
    for idx, item in enumerate(raw):
        if idx >= 3:
            raise PapillaPlatformQCError(f"{name}: EXPECTED_EXACTLY_3_ELEMENTS")
        vals.append(_strict_float(item, f"{name}[{idx}]", allow_negative=True, allow_zero=True, max_abs=max_abs))
    if len(vals) != 3:
        raise PapillaPlatformQCError(f"{name}: EXPECTED_EXACTLY_3_ELEMENTS")
    return (vals[0], vals[1], vals[2])


def _safe_unit_vec3(vec: Tuple[float, float, float], name: str) -> Tuple[float, float, float]:
    """Scale-safe, idempotent unit normalization immune to 1e200 overflow and 1e-300 underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise PapillaPlatformQCError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    # Preserve already-unit vectors without introducing 1-ULP drift across re-validation.
    if scale <= 1.0:
        sq = x * x + y * y + z * z
        if math.isfinite(sq) and abs(sq - 1.0) <= 4e-16:
            return (_clean_zero(x), _clean_zero(y), _clean_zero(z))
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise PapillaPlatformQCError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise PapillaPlatformQCError(f"{name}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _safe_fsum(values: Sequence[float], name: str) -> float:
    for v in values:
        if not math.isfinite(v):
            raise PapillaPlatformQCError(f"{name}: NON_FINITE_SUM_TERM")
    try:
        out = float(math.fsum(values))
    except (OverflowError, ValueError):
        raise PapillaPlatformQCError(f"{name}: SUM_OVERFLOW") from None
    if not math.isfinite(out):
        raise PapillaPlatformQCError(f"{name}: NON_FINITE_SUM")
    return _clean_zero(out)


def _coerce_vertices(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise PapillaPlatformQCError(f"{name}: EXPECTED_VERTEX_ARRAY")
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise PapillaPlatformQCError(f"{name}: BOOL_ARRAY_FORBIDDEN")
        if raw.dtype != object:
            if raw.dtype.kind not in "fiu":
                raise PapillaPlatformQCError(f"{name}: EXPECTED_NUMERIC_DTYPE")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 3 or raw.shape[0] > _MAX_VERTICES:
                raise PapillaPlatformQCError(f"{name}: INVALID_VERTEX_SHAPE")
            try:
                v = np.ascontiguousarray(raw, dtype=np.float64)
            except (OverflowError, ValueError, TypeError):
                raise PapillaPlatformQCError(f"{name}: VERTEX_CONVERSION_FAILED") from None
            if not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > _MAX_ABS_COORD_MM:
                raise PapillaPlatformQCError(f"{name}: NON_FINITE_OR_OUT_OF_RANGE_VERTICES")
            return v
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise PapillaPlatformQCError(f"{name}: SCALAR_ARRAY_INVALID")
    if not isinstance(raw, _AbcIterable):
        raise PapillaPlatformQCError(f"{name}: EXPECTED_ITERABLE_VERTICES")

    rows: List[Tuple[float, float, float]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_VERTICES:
            raise PapillaPlatformQCError(f"{name}: VERTEX_COUNT_EXCEEDS_MAX")
        rows.append(_coerce_vec3(row, f"{name}[{r_idx}]", max_abs=_MAX_ABS_COORD_MM))
    if len(rows) < 3:
        raise PapillaPlatformQCError(f"{name}: MINIMUM_3_VERTICES_REQUIRED")
    return np.asarray(rows, dtype=np.float64)


def _coerce_faces(raw: Any, n_vertices: int, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise PapillaPlatformQCError(f"{name}: EXPECTED_FACE_ARRAY")
    max_idx = min(n_vertices - 1, (1 << 62) - 1)
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise PapillaPlatformQCError(f"{name}: BOOL_ARRAY_FORBIDDEN")
        if raw.dtype != object:
            if raw.dtype.kind not in "iu":
                raise PapillaPlatformQCError(f"{name}: EXPECTED_INTEGER_DTYPE")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1 or raw.shape[0] > _MAX_FACES:
                raise PapillaPlatformQCError(f"{name}: INVALID_FACE_SHAPE")
            if int(raw.min()) < 0 or int(raw.max()) > max_idx:
                raise PapillaPlatformQCError(f"{name}: FACE_INDEX_OUT_OF_RANGE")
            return np.ascontiguousarray(raw, dtype=np.int64)
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise PapillaPlatformQCError(f"{name}: SCALAR_ARRAY_INVALID")
    if not isinstance(raw, _AbcIterable):
        raise PapillaPlatformQCError(f"{name}: EXPECTED_ITERABLE_FACES")

    rows: List[Tuple[int, int, int]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_FACES:
            raise PapillaPlatformQCError(f"{name}: FACE_COUNT_EXCEEDS_MAX")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise PapillaPlatformQCError(f"{name}[{r_idx}]: EXPECTED_3_INDICES")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise PapillaPlatformQCError(f"{name}[{r_idx}]: SCALAR_ARRAY_INVALID")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "iu":
                raise PapillaPlatformQCError(f"{name}[{r_idx}]: INVALID_INDEX_DTYPE")
            if row.ndim != 1 or row.shape != (3,):
                raise PapillaPlatformQCError(f"{name}[{r_idx}]: EXPECTED_3_INDICES")
            i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
            if min(i0, i1, i2) < 0 or max(i0, i1, i2) > max_idx:
                raise PapillaPlatformQCError(f"{name}[{r_idx}]: FACE_INDEX_OUT_OF_RANGE")
            rows.append((i0, i1, i2))
            continue
        if not isinstance(row, _AbcIterable):
            raise PapillaPlatformQCError(f"{name}[{r_idx}]: EXPECTED_3_INDICES")
        vals: List[int] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise PapillaPlatformQCError(f"{name}[{r_idx}]: EXPECTED_EXACTLY_3_INDICES")
            vals.append(_strict_int(item, f"{name}[{r_idx}][{c_idx}]", min_value=0, max_value=max_idx))
        if len(vals) != 3:
            raise PapillaPlatformQCError(f"{name}[{r_idx}]: EXPECTED_EXACTLY_3_INDICES")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 1:
        raise PapillaPlatformQCError(f"{name}: MINIMUM_1_FACE_REQUIRED")
    return np.asarray(rows, dtype=np.int64)


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/vendor defaults)
# =============================================================================


@dataclass(frozen=True)
class PlatformFixtureSpec:
    """Implant platform specification in ``CBCT_LPS`` (mm).

    ``platform_center_lps`` is the coronal prosthetic platform center;
    ``axis_apical_to_coronal_lps`` points apically-to-coronally (scaled-norm safe against
    ``1e200`` and ``1e-300``). For ``tissue_level`` fixtures, ``polished_collar_height_mm``
    extends apically from ``platform_center_lps`` to the rough-smooth junction.
    """

    site_id: str
    fixture_type: str
    platform_center_lps: Tuple[float, float, float]
    axis_apical_to_coronal_lps: Tuple[float, float, float]
    platform_radius_mm: float
    abutment_connection_radius_mm: float
    polished_collar_height_mm: float = 0.0

    def __post_init__(self) -> None:
        if type(self) is not PlatformFixtureSpec:
            raise PapillaPlatformQCError("fixture: SUBCLASS_FORBIDDEN")
        sid = _guard_id(self.site_id, "site_id")
        ft = self.fixture_type
        if type(ft) is not str or ft not in PAPILLA_PLATFORM_ALLOWED_FIXTURE_TYPES:
            raise PapillaPlatformQCError("fixture_type: MUST_BE_BONE_LEVEL_OR_TISSUE_LEVEL")
        ctr = _coerce_vec3(self.platform_center_lps, "platform_center_lps", max_abs=_MAX_ABS_COORD_MM)
        # Allow arbitrary finite direction magnitudes (including 1e200 / 1e-300) via scaled norm.
        ax = _coerce_vec3(self.axis_apical_to_coronal_lps, "axis_apical_to_coronal_lps", max_abs=None)
        _safe_unit_vec3(ax, "axis_apical_to_coronal_lps")
        r_plat = _strict_float(self.platform_radius_mm, "platform_radius_mm", allow_negative=False, allow_zero=False)
        r_abut = _strict_float(
            self.abutment_connection_radius_mm, "abutment_connection_radius_mm", allow_negative=False, allow_zero=False
        )
        collar = _strict_float(
            self.polished_collar_height_mm, "polished_collar_height_mm", allow_negative=False, allow_zero=True
        )
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "fixture_type", ft)
        object.__setattr__(self, "platform_center_lps", ctr)
        object.__setattr__(self, "axis_apical_to_coronal_lps", ax)
        object.__setattr__(self, "platform_radius_mm", r_plat)
        object.__setattr__(self, "abutment_connection_radius_mm", r_abut)
        object.__setattr__(self, "polished_collar_height_mm", collar)
        PlatformFixtureSpec.validate(self)

    def validate(self) -> None:
        _validate_fixture_raw(self)


@dataclass(frozen=True)
class AdjacentToothRefSpec:
    """Adjacent natural tooth crestal, root-surface & optional proximal contact reference."""

    tooth_id: str
    cej_crest_point_lps: Tuple[float, float, float]
    root_surface_point_lps: Tuple[float, float, float]
    contact_point_lps: Optional[Tuple[float, float, float]] = None

    def __post_init__(self) -> None:
        if type(self) is not AdjacentToothRefSpec:
            raise PapillaPlatformQCError("adjacent_tooth: SUBCLASS_FORBIDDEN")
        tid = _guard_id(self.tooth_id, "tooth_id")
        cej = _coerce_vec3(self.cej_crest_point_lps, "cej_crest_point_lps", max_abs=_MAX_ABS_COORD_MM)
        root = _coerce_vec3(self.root_surface_point_lps, "root_surface_point_lps", max_abs=_MAX_ABS_COORD_MM)
        contact: Optional[Tuple[float, float, float]]
        if self.contact_point_lps is None:
            contact = None
        else:
            contact = _coerce_vec3(self.contact_point_lps, "contact_point_lps", max_abs=_MAX_ABS_COORD_MM)
        object.__setattr__(self, "tooth_id", tid)
        object.__setattr__(self, "cej_crest_point_lps", cej)
        object.__setattr__(self, "root_surface_point_lps", root)
        object.__setattr__(self, "contact_point_lps", contact)
        AdjacentToothRefSpec.validate(self)

    def validate(self) -> None:
        _validate_tooth_raw(self)


@dataclass(frozen=True)
class CrestalPlatformThresholds:
    """Explicit caller-supplied crestal platform, spacing, papilla & buccal wall thresholds.

    Zero hardcoded clinical or vendor defaults: every threshold field is mandatory.
    """

    min_subcrestal_sink_mm: float
    max_subcrestal_sink_mm: float
    min_tissue_level_supracrestal_collar_mm: float
    min_platform_switch_offset_mm: float
    min_implant_to_implant_crestal_mm: float
    min_implant_to_tooth_crestal_mm: float
    max_contact_to_bone_crest_papilla_mm: float
    min_buccal_collar_wall_mm: float

    def __post_init__(self) -> None:
        if type(self) is not CrestalPlatformThresholds:
            raise PapillaPlatformQCError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "min_subcrestal_sink_mm",
            _strict_float(self.min_subcrestal_sink_mm, "min_subcrestal_sink_mm", allow_negative=True, allow_zero=True),
        )
        object.__setattr__(
            self,
            "max_subcrestal_sink_mm",
            _strict_float(self.max_subcrestal_sink_mm, "max_subcrestal_sink_mm", allow_negative=True, allow_zero=True),
        )
        for fname in (
            "min_tissue_level_supracrestal_collar_mm",
            "min_platform_switch_offset_mm",
            "min_implant_to_implant_crestal_mm",
            "min_implant_to_tooth_crestal_mm",
            "max_contact_to_bone_crest_papilla_mm",
            "min_buccal_collar_wall_mm",
        ):
            val = object.__getattribute__(self, fname)
            object.__setattr__(self, fname, _strict_float(val, fname, allow_negative=False, allow_zero=True))
        CrestalPlatformThresholds.validate(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class FixtureCrestalMeasurement:
    """Exact per-fixture 360-degree crestal sink, collar, platform-switch & buccal wall QC."""

    site_id: str
    fixture_type: str
    platform_radius_mm: float
    abutment_connection_radius_mm: float
    polished_collar_height_mm: float
    platform_switch_offset_mm: float
    has_crestal_bone_overlap: bool
    min_subcrestal_sink_mm: Optional[float]
    max_subcrestal_sink_mm: Optional[float]
    min_supracrestal_collar_mm: Optional[float]
    buccal_collar_wall_mm: Optional[float]
    failure_reasons: Tuple[str, ...]
    passed: bool

    def __post_init__(self) -> None:
        if type(self) is not FixtureCrestalMeasurement:
            raise PapillaPlatformQCError("per_fixture: SUBCLASS_FORBIDDEN")
        FixtureCrestalMeasurement.validate(self)

    def validate(self) -> None:
        _validate_per_fixture_raw(self)


@dataclass(frozen=True)
class InterImplantSpacingMeasurement:
    """Pair spacing and papilla evidence. Only a complete passing pair has passed=True."""

    site_id_a: str
    site_id_b: str
    center_to_center_horizontal_mm: float
    edge_to_edge_crestal_mm: float
    spacing_passed: bool
    contact_point_lps: Optional[Tuple[float, float, float]]
    contact_to_bone_crest_mm: Optional[float]
    papilla_height_passed: Optional[bool]
    passed: bool

    def __post_init__(self) -> None:
        if type(self) is not InterImplantSpacingMeasurement:
            raise PapillaPlatformQCError("inter_implant_spacing: SUBCLASS_FORBIDDEN")
        InterImplantSpacingMeasurement.validate(self)

    def validate(self) -> None:
        _validate_pair_raw(self)


@dataclass(frozen=True)
class ImplantToToothPapillaMeasurement:
    """Exact implant-to-adjacent-tooth horizontal root clearance & contact-to-crest height."""

    site_id: str
    tooth_id: str
    edge_to_root_surface_mm: float
    contact_to_bone_crest_mm: Optional[float]
    spacing_passed: bool
    papilla_height_passed: Optional[bool]

    def __post_init__(self) -> None:
        if type(self) is not ImplantToToothPapillaMeasurement:
            raise PapillaPlatformQCError("implant_to_tooth: SUBCLASS_FORBIDDEN")
        ImplantToToothPapillaMeasurement.validate(self)

    def validate(self) -> None:
        _validate_tooth_meas_raw(self)


@dataclass(frozen=True)
class PapillaPlatformQC:
    """QC report whose mesh and measurements can be authenticated in the evaluating process."""

    case_id: str
    thresholds: CrestalPlatformThresholds
    buccal_dir_lps: Tuple[float, float, float]
    fixtures: Tuple[PlatformFixtureSpec, ...]
    adjacent_teeth: Tuple[AdjacentToothRefSpec, ...]
    mesh_topology_valid: bool
    has_crestal_bone_overlap: bool
    n_bone_vertices: int
    n_bone_faces: int
    n_fixtures: int
    n_adjacent_teeth: int
    per_fixture: Tuple[FixtureCrestalMeasurement, ...]
    inter_implant_spacings: Tuple[InterImplantSpacingMeasurement, ...]
    implant_to_tooth_measurements: Tuple[ImplantToToothPapillaMeasurement, ...]
    min_bone_level_sink_mm: Optional[float]
    max_bone_level_sink_mm: Optional[float]
    min_tissue_level_supracrestal_collar_mm: Optional[float]
    min_platform_switch_offset_mm: Optional[float]
    min_inter_implant_crestal_mm: Optional[float]
    min_implant_to_tooth_crestal_mm: Optional[float]
    max_contact_to_bone_crest_papilla_mm: Optional[float]
    min_buccal_collar_wall_mm: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True
    bone_mesh_digest: str = ""
    _provenance_seal: str = ""

    def __post_init__(self) -> None:
        if type(self) is not PapillaPlatformQC:
            raise PapillaPlatformQCError("papilla_platform_qc: SUBCLASS_FORBIDDEN")
        PapillaPlatformQC.validate(self)

    def validate(self) -> None:
        raw = _validate_qc_raw(self)
        if not _verify_provenance(raw):
            raise PapillaPlatformQCError("papilla_platform_qc: INVALID_PROVENANCE")


_PROVENANCE_KEY = secrets.token_bytes(32)


def _provenance_payload(raw: Dict[str, Any], *, _getpid=_OS_GETPID, _dumps=_json_dumps) -> bytes:
    # Only serialize strictly validated primitives and raw dataclass storage.
    # Reports are local to the evaluating process, including across fork.
    data = {k: v for k, v in raw.items() if k != "_provenance_seal"}
    return _dumps(
        [_getpid(), data], default=lambda obj: object.__getattribute__(obj, "__dict__"),
        allow_nan=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


_PROVENANCE_PAYLOAD = _provenance_payload


def _report_seal(
    raw: Dict[str, Any], *, _payload=_PROVENANCE_PAYLOAD, _new=_HMAC_NEW, _sha256=_SHA256,
) -> str:
    return _new(_PROVENANCE_KEY, _payload(raw), _sha256).hexdigest()


def _verify_provenance(
    raw: Dict[str, Any], *, _seal=_report_seal, _compare=_HMAC_COMPARE_DIGEST,
) -> bool:
    seal, digest = raw["_provenance_seal"], raw["bone_mesh_digest"]
    if any(type(v) is not str or len(v) != 64 or not v.isascii() for v in (seal, digest)):
        return False
    return _compare(_seal(raw), seal)


_FIXTURE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PlatformFixtureSpec))
_TOOTH_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(AdjacentToothRefSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrestalPlatformThresholds))
_PER_FIXTURE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixtureCrestalMeasurement))
_PAIR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(InterImplantSpacingMeasurement))
_TOOTH_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ImplantToToothPapillaMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PapillaPlatformQC))


# =============================================================================
# Strict Raw Dataclass Validators & Independent Cross-Verification
# =============================================================================


def _validate_fixture_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(obj, _FIXTURE_FIELDS, label="fixture", expected_type=PlatformFixtureSpec)
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None
    _guard_id(raw["site_id"], "site_id")
    ft = raw["fixture_type"]
    if type(ft) is not str or ft not in PAPILLA_PLATFORM_ALLOWED_FIXTURE_TYPES:
        raise PapillaPlatformQCError("fixture_type: INVALID_FIXTURE_TYPE")
    _coerce_vec3(raw["platform_center_lps"], "platform_center_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
    ax = _coerce_vec3(raw["axis_apical_to_coronal_lps"], "axis_apical_to_coronal_lps", exact_tuple=True, max_abs=None)
    _safe_unit_vec3(ax, "axis_apical_to_coronal_lps")
    r_plat = _strict_float(
        raw["platform_radius_mm"], "platform_radius_mm", exact_float=True, allow_negative=False, allow_zero=False
    )
    r_abut = _strict_float(
        raw["abutment_connection_radius_mm"],
        "abutment_connection_radius_mm",
        exact_float=True,
        allow_negative=False,
        allow_zero=False,
    )
    if r_abut > r_plat:
        raise PapillaPlatformQCError("abutment_connection_radius_mm: EXCEEDS_PLATFORM_RADIUS")
    _strict_float(
        raw["polished_collar_height_mm"],
        "polished_collar_height_mm",
        exact_float=True,
        allow_negative=False,
        allow_zero=True,
    )
    return raw


def _validate_tooth_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(obj, _TOOTH_FIELDS, label="adjacent_tooth", expected_type=AdjacentToothRefSpec)
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None
    _guard_id(raw["tooth_id"], "tooth_id")
    _coerce_vec3(raw["cej_crest_point_lps"], "cej_crest_point_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
    _coerce_vec3(raw["root_surface_point_lps"], "root_surface_point_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
    if raw["contact_point_lps"] is not None:
        _coerce_vec3(raw["contact_point_lps"], "contact_point_lps", exact_tuple=True, max_abs=_MAX_ABS_COORD_MM)
    return raw


def _validate_thresholds_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj, _THRESHOLDS_FIELDS, label="thresholds", expected_type=CrestalPlatformThresholds
        )
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None
    min_s = _strict_float(
        raw["min_subcrestal_sink_mm"], "min_subcrestal_sink_mm", exact_float=True, allow_negative=True, allow_zero=True
    )
    max_s = _strict_float(
        raw["max_subcrestal_sink_mm"], "max_subcrestal_sink_mm", exact_float=True, allow_negative=True, allow_zero=True
    )
    if min_s > max_s:
        raise PapillaPlatformQCError("thresholds: MIN_SUBCRESTAL_SINK_EXCEEDS_MAX")
    for fname in (
        "min_tissue_level_supracrestal_collar_mm",
        "min_platform_switch_offset_mm",
        "min_implant_to_implant_crestal_mm",
        "min_implant_to_tooth_crestal_mm",
        "max_contact_to_bone_crest_papilla_mm",
        "min_buccal_collar_wall_mm",
    ):
        _strict_float(raw[fname], f"thresholds.{fname}", exact_float=True, allow_negative=False, allow_zero=True)
    return raw


def _validate_per_fixture_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj, _PER_FIXTURE_FIELDS, label="per_fixture", expected_type=FixtureCrestalMeasurement
        )
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None
    _guard_id(raw["site_id"], "per_fixture.site_id")
    ft = raw["fixture_type"]
    if type(ft) is not str or ft not in PAPILLA_PLATFORM_ALLOWED_FIXTURE_TYPES:
        raise PapillaPlatformQCError("per_fixture.fixture_type: INVALID")
    r_plat = _strict_float(
        raw["platform_radius_mm"], "per_fixture.platform_radius_mm", exact_float=True, allow_negative=False, allow_zero=False
    )
    r_abut = _strict_float(
        raw["abutment_connection_radius_mm"],
        "per_fixture.abutment_connection_radius_mm",
        exact_float=True,
        allow_negative=False,
        allow_zero=False,
    )
    if r_abut > r_plat:
        raise PapillaPlatformQCError("per_fixture: ABUTMENT_RADIUS_EXCEEDS_PLATFORM")
    collar = _strict_float(
        raw["polished_collar_height_mm"],
        "per_fixture.polished_collar_height_mm",
        exact_float=True,
        allow_negative=False,
        allow_zero=True,
    )
    ps_off = _strict_float(
        raw["platform_switch_offset_mm"],
        "per_fixture.platform_switch_offset_mm",
        exact_float=True,
        allow_negative=False,
        allow_zero=True,
    )
    if not _float_matches(ps_off, r_plat - r_abut):
        raise PapillaPlatformQCError("per_fixture.platform_switch_offset_mm: MISMATCH")
    has_ov = _strict_bool(raw["has_crestal_bone_overlap"], "per_fixture.has_crestal_bone_overlap")
    passed = _strict_bool(raw["passed"], "per_fixture.passed")
    try:
        reasons = _VALIDATE_CLOSED_REASONS(
            raw["failure_reasons"], PAPILLA_PLATFORM_ALLOWED_FAILURE_REASONS, field_name="per_fixture.failure_reasons"
        )
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None

    if not has_ov:
        for k in ("min_subcrestal_sink_mm", "max_subcrestal_sink_mm", "min_supracrestal_collar_mm", "buccal_collar_wall_mm"):
            if raw[k] is not None:
                raise PapillaPlatformQCError(f"per_fixture.{k}: MUST_BE_NONE_WITHOUT_OVERLAP")
        if reasons != ("NO_CRESTAL_BONE_OVERLAP",) or passed is not False:
            raise PapillaPlatformQCError("per_fixture: INVALID_NO_OVERLAP_STATUS")
    else:
        min_sink = _strict_float(
            raw["min_subcrestal_sink_mm"],
            "per_fixture.min_subcrestal_sink_mm",
            exact_float=True,
            allow_negative=True,
            allow_zero=True,
        )
        max_sink = _strict_float(
            raw["max_subcrestal_sink_mm"],
            "per_fixture.max_subcrestal_sink_mm",
            exact_float=True,
            allow_negative=True,
            allow_zero=True,
        )
        if min_sink > max_sink + 1e-12:
            raise PapillaPlatformQCError("per_fixture: MIN_SINK_EXCEEDS_MAX_SINK")
        if raw["buccal_collar_wall_mm"] is None:
            if "BUCCAL_COLLAR_WALL_UNAVAILABLE" not in reasons:
                raise PapillaPlatformQCError("per_fixture: MISSING_WALL_EVIDENCE")
        else:
            _strict_float(
                raw["buccal_collar_wall_mm"], "per_fixture.buccal_collar_wall_mm",
                exact_float=True, allow_negative=True, allow_zero=True,
            )
        if ft == "tissue_level":
            sup = _strict_float(
                raw["min_supracrestal_collar_mm"],
                "per_fixture.min_supracrestal_collar_mm",
                exact_float=True,
                allow_negative=True,
                allow_zero=True,
            )
            exp_sup = min(collar, -max_sink)
            if not _float_matches(sup, exp_sup):
                raise PapillaPlatformQCError("per_fixture.min_supracrestal_collar_mm: MISMATCH")
        else:
            if raw["min_supracrestal_collar_mm"] is not None:
                raise PapillaPlatformQCError("per_fixture.min_supracrestal_collar_mm: MUST_BE_NONE_FOR_BONE_LEVEL")
        if passed is not (len(reasons) == 0):
            raise PapillaPlatformQCError("per_fixture.passed: CONTRADICTS_FAILURE_REASONS")
    return raw


def _validate_pair_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj, _PAIR_FIELDS, label="inter_implant_spacing", expected_type=InterImplantSpacingMeasurement
        )
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None
    _guard_id(raw["site_id_a"], "inter_implant_spacing.site_id_a")
    _guard_id(raw["site_id_b"], "inter_implant_spacing.site_id_b")
    _strict_float(
        raw["center_to_center_horizontal_mm"],
        "inter_implant_spacing.center_to_center_horizontal_mm",
        exact_float=True,
        allow_negative=False,
        allow_zero=True,
    )
    _strict_float(
        raw["edge_to_edge_crestal_mm"],
        "inter_implant_spacing.edge_to_edge_crestal_mm",
        exact_float=True,
        allow_negative=True,
        allow_zero=True,
    )
    spacing_ok = _strict_bool(raw["spacing_passed"], "inter_implant_spacing.spacing_passed")
    contact = raw["contact_point_lps"]
    if contact is not None:
        _coerce_vec3(contact, "inter_implant_spacing.contact_point_lps", exact_tuple=True)
    height = raw["contact_to_bone_crest_mm"]
    pap_ok = raw["papilla_height_passed"]
    if height is None:
        if pap_ok is not None:
            raise PapillaPlatformQCError("inter_implant_spacing: MISSING_HEIGHT")
    else:
        if contact is None:
            raise PapillaPlatformQCError("inter_implant_spacing: MISSING_CONTACT")
        _strict_float(height, "inter_implant_spacing.height", exact_float=True, allow_negative=False, allow_zero=False)
        _strict_bool(pap_ok, "inter_implant_spacing.papilla_height_passed")
    if raw["passed"] is not (spacing_ok and pap_ok is True):
        raise PapillaPlatformQCError("inter_implant_spacing: INCONSISTENT_VERDICT")
    return raw


def _validate_tooth_meas_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj, _TOOTH_MEAS_FIELDS, label="implant_to_tooth", expected_type=ImplantToToothPapillaMeasurement
        )
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None
    _guard_id(raw["site_id"], "implant_to_tooth.site_id")
    _guard_id(raw["tooth_id"], "implant_to_tooth.tooth_id")
    _strict_float(
        raw["edge_to_root_surface_mm"],
        "implant_to_tooth.edge_to_root_surface_mm",
        exact_float=True,
        allow_negative=True,
        allow_zero=True,
    )
    _strict_bool(raw["spacing_passed"], "implant_to_tooth.spacing_passed")
    c2b = raw["contact_to_bone_crest_mm"]
    pap_ok = raw["papilla_height_passed"]
    if c2b is None:
        if pap_ok is not None:
            raise PapillaPlatformQCError("implant_to_tooth.papilla_height_passed: MUST_BE_NONE_WHEN_NO_CONTACT")
    else:
        _strict_float(
            c2b, "implant_to_tooth.contact_to_bone_crest_mm", exact_float=True, allow_negative=False, allow_zero=False
        )
        _strict_bool(pap_ok, "implant_to_tooth.papilla_height_passed")
    return raw


def _compute_pair_horizontal_distance(
    p_a: Tuple[float, float, float],
    u_a: Tuple[float, float, float],
    p_b: Tuple[float, float, float],
    u_b: Tuple[float, float, float],
) -> float:
    """SE(3)- and permutation-invariant horizontal platform separation orthogonal to mean axis."""
    dx = p_b[0] - p_a[0]
    dy = p_b[1] - p_a[1]
    dz = p_b[2] - p_a[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise PapillaPlatformQCError("fixtures: PAIRWISE_COORD_OVERFLOW")
    sx = u_a[0] + u_b[0]
    sy = u_a[1] + u_b[1]
    sz = u_a[2] + u_b[2]
    sn = math.hypot(sx, sy, sz)
    if sn > 1e-12:
        um = (sx / sn, sy / sn, sz / sn)
    else:
        # Antiparallel axes: projection onto u_a == projection onto u_b (still symmetric).
        um = u_a
    proj = dx * um[0] + dy * um[1] + dz * um[2]
    hx = dx - proj * um[0]
    hy = dy - proj * um[1]
    hz = dz - proj * um[2]
    d_h = math.hypot(hx, hy, hz)
    if not math.isfinite(d_h):
        raise PapillaPlatformQCError("fixtures: PAIRWISE_DISTANCE_OVERFLOW")
    return _clean_zero(d_h)


def _compute_tooth_horizontal_clearance(
    p_fix: Tuple[float, float, float],
    u_fix: Tuple[float, float, float],
    r_plat: float,
    root_pt: Tuple[float, float, float],
) -> float:
    """SE(3)-invariant horizontal distance from fixture platform rim to adjacent root surface."""
    dx = root_pt[0] - p_fix[0]
    dy = root_pt[1] - p_fix[1]
    dz = root_pt[2] - p_fix[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise PapillaPlatformQCError("adjacent_tooth: COORD_OVERFLOW")
    proj = dx * u_fix[0] + dy * u_fix[1] + dz * u_fix[2]
    hx = dx - proj * u_fix[0]
    hy = dy - proj * u_fix[1]
    hz = dz - proj * u_fix[2]
    d_h = math.hypot(hx, hy, hz)
    if not math.isfinite(d_h):
        raise PapillaPlatformQCError("adjacent_tooth: DISTANCE_OVERFLOW")
    return _clean_zero(d_h - r_plat)


def _orthogonal_buccal_unit(
    buccal_unit: Tuple[float, float, float],
    u_axis: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Project global buccal direction orthogonally onto fixture horizontal plane."""
    dot_bu = _dot3(buccal_unit, u_axis)
    bx = buccal_unit[0] - dot_bu * u_axis[0]
    by = buccal_unit[1] - dot_bu * u_axis[1]
    bz = buccal_unit[2] - dot_bu * u_axis[2]
    nrm = math.hypot(bx, by, bz)
    if not math.isfinite(nrm) or nrm <= 1e-9:
        raise PapillaPlatformQCError("buccal_dir_lps: COLLINEAR_WITH_FIXTURE_AXIS")
    bx, by, bz = bx / nrm, by / nrm, bz / nrm
    # Second Gram-Schmidt pass guarantees orthogonality to machine precision.
    dot2 = bx * u_axis[0] + by * u_axis[1] + bz * u_axis[2]
    bx -= dot2 * u_axis[0]
    by -= dot2 * u_axis[1]
    bz -= dot2 * u_axis[2]
    nrm2 = math.hypot(bx, by, bz)
    if not math.isfinite(nrm2) or nrm2 <= 1e-9:
        raise PapillaPlatformQCError("buccal_dir_lps: COLLINEAR_WITH_FIXTURE_AXIS")
    return (_clean_zero(bx / nrm2), _clean_zero(by / nrm2), _clean_zero(bz / nrm2))


def _expected_fixture_reasons(
    *,
    fixture_type: str,
    platform_switch_offset_mm: float,
    has_crestal_bone_overlap: bool,
    min_subcrestal_sink_mm: Optional[float],
    max_subcrestal_sink_mm: Optional[float],
    min_supracrestal_collar_mm: Optional[float],
    buccal_collar_wall_mm: Optional[float],
    th: Dict[str, Any],
) -> Tuple[str, ...]:
    if not has_crestal_bone_overlap:
        return ("NO_CRESTAL_BONE_OVERLAP",)
    assert min_subcrestal_sink_mm is not None and max_subcrestal_sink_mm is not None
    reasons: List[str] = []
    if fixture_type == "bone_level":
        if min_subcrestal_sink_mm < th["min_subcrestal_sink_mm"] - _boundary_tol(th["min_subcrestal_sink_mm"]):
            reasons.append("PLATFORM_SINK_TOO_SHALLOW")
        if max_subcrestal_sink_mm > th["max_subcrestal_sink_mm"] + _boundary_tol(th["max_subcrestal_sink_mm"]):
            reasons.append("PLATFORM_SINK_TOO_DEEP")
        if platform_switch_offset_mm < th["min_platform_switch_offset_mm"] - _boundary_tol(
            th["min_platform_switch_offset_mm"]
        ):
            reasons.append("PLATFORM_SWITCH_OFFSET_INSUFFICIENT")
    else:
        assert min_supracrestal_collar_mm is not None
        if min_supracrestal_collar_mm < th["min_tissue_level_supracrestal_collar_mm"] - _boundary_tol(
            th["min_tissue_level_supracrestal_collar_mm"]
        ):
            reasons.append("TISSUE_LEVEL_COLLAR_SUBMERGED")
    if buccal_collar_wall_mm is None:
        reasons.append("BUCCAL_COLLAR_WALL_UNAVAILABLE")
    elif buccal_collar_wall_mm < th["min_buccal_collar_wall_mm"] - _boundary_tol(th["min_buccal_collar_wall_mm"]):
        reasons.append("BUCCAL_COLLAR_WALL_TOO_THIN")
    return tuple(r for r in PAPILLA_PLATFORM_FAILURE_REASONS if r in reasons)


def _overall_status(reasons: Tuple[str, ...]) -> str:
    if not reasons:
        return "PASS"
    # Definite violations retain precedence over incomplete evidence.
    missing = {"BUCCAL_COLLAR_WALL_UNAVAILABLE", "PAPILLA_EVIDENCE_UNAVAILABLE"}
    return "UNKNOWN" if missing.issuperset(reasons) else "FAIL"


def _validate_qc_raw(obj: object) -> Dict[str, Any]:
    try:
        raw = _VALIDATE_STRICT_DC(obj, _QC_FIELDS, label="papilla_platform_qc", expected_type=PapillaPlatformQC)
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None

    _guard_id(raw["case_id"], "case_id")
    th = _validate_thresholds_raw(raw["thresholds"])

    b_dir = _coerce_vec3(raw["buccal_dir_lps"], "buccal_dir_lps", exact_tuple=True, max_abs=2.0)
    b_norm = math.hypot(b_dir[0], b_dir[1], b_dir[2])
    if not math.isfinite(b_norm) or abs(b_norm - 1.0) > _UNIT_AXIS_TOL:
        raise PapillaPlatformQCError("buccal_dir_lps: NOT_UNIT_VECTOR")

    raw_fixtures = raw["fixtures"]
    if type(raw_fixtures) is not tuple or len(raw_fixtures) < 1 or len(raw_fixtures) > _MAX_FIXTURES:
        raise PapillaPlatformQCError("fixtures: INVALID_TUPLE_OR_COUNT")
    fix_dicts: List[Dict[str, Any]] = []
    fix_units: List[Tuple[float, float, float]] = []
    seen_fix_nfc: set[str] = set()
    sort_keys_fix: List[Tuple[str, str]] = []
    for f_obj in raw_fixtures:
        fd = _validate_fixture_raw(f_obj)
        sid = fd["site_id"]
        nfc = _nfc_key(sid)
        if nfc in seen_fix_nfc:
            raise PapillaPlatformQCError("fixtures: DUPLICATE_SITE_ID")
        seen_fix_nfc.add(nfc)
        sort_keys_fix.append((nfc, sid))
        u_ax = _safe_unit_vec3(fd["axis_apical_to_coronal_lps"], "axis_apical_to_coronal_lps")
        _orthogonal_buccal_unit(b_dir, u_ax)
        fix_dicts.append(fd)
        fix_units.append(u_ax)
    if sort_keys_fix != sorted(sort_keys_fix):
        raise PapillaPlatformQCError("fixtures: NOT_CANONICALLY_SORTED")

    raw_teeth = raw["adjacent_teeth"]
    if type(raw_teeth) is not tuple or len(raw_teeth) > _MAX_TEETH:
        raise PapillaPlatformQCError("adjacent_teeth: INVALID_TUPLE_OR_COUNT")
    tooth_dicts: List[Dict[str, Any]] = []
    seen_tooth_nfc: set[str] = set()
    sort_keys_tooth: List[Tuple[str, str]] = []
    for t_obj in raw_teeth:
        td = _validate_tooth_raw(t_obj)
        tid = td["tooth_id"]
        nfc = _nfc_key(tid)
        if nfc in seen_tooth_nfc:
            raise PapillaPlatformQCError("adjacent_teeth: DUPLICATE_TOOTH_ID")
        seen_tooth_nfc.add(nfc)
        sort_keys_tooth.append((nfc, tid))
        tooth_dicts.append(td)
    if sort_keys_tooth != sorted(sort_keys_tooth):
        raise PapillaPlatformQCError("adjacent_teeth: NOT_CANONICALLY_SORTED")

    topo_ok = _strict_bool(raw["mesh_topology_valid"], "mesh_topology_valid")
    has_ov = _strict_bool(raw["has_crestal_bone_overlap"], "has_crestal_bone_overlap")
    passed = _strict_bool(raw["passed"], "passed")
    req_doc = _strict_bool(raw["requires_doctor_confirmation"], "requires_doctor_confirmation")
    phi_free = _strict_bool(raw["phi_free"], "phi_free")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise PapillaPlatformQCError("frame: MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise PapillaPlatformQCError("units: MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise PapillaPlatformQCError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise PapillaPlatformQCError("review_mode: MUST_BE_DRAFT_AI")
    if req_doc is not True:
        raise PapillaPlatformQCError("requires_doctor_confirmation: MUST_BE_TRUE")
    if phi_free is not True:
        raise PapillaPlatformQCError("phi_free: MUST_BE_TRUE")

    _strict_int(raw["n_bone_vertices"], "n_bone_vertices", exact_int=True, min_value=4 if topo_ok else 3, max_value=_MAX_VERTICES)
    _strict_int(raw["n_bone_faces"], "n_bone_faces", exact_int=True, min_value=4 if topo_ok else 1, max_value=_MAX_FACES)
    n_fix = _strict_int(raw["n_fixtures"], "n_fixtures", exact_int=True, min_value=1, max_value=_MAX_FIXTURES)
    n_teeth = _strict_int(raw["n_adjacent_teeth"], "n_adjacent_teeth", exact_int=True, min_value=0, max_value=_MAX_TEETH)
    if n_fix != len(fix_dicts) or n_teeth != len(tooth_dicts):
        raise PapillaPlatformQCError("counts: MISMATCH_WITH_INPUT_TUPLES")

    try:
        reasons = _VALIDATE_CLOSED_REASONS(
            raw["failure_reasons"], PAPILLA_PLATFORM_ALLOWED_FAILURE_REASONS, field_name="failure_reasons"
        )
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None

    status = raw["status"]
    if type(status) is not str or status not in PAPILLA_PLATFORM_ALLOWED_STATUSES:
        raise PapillaPlatformQCError("status: INVALID_STATUS")

    raw_per = raw["per_fixture"]
    raw_pairs = raw["inter_implant_spacings"]
    raw_tmeas = raw["implant_to_tooth_measurements"]
    if type(raw_per) is not tuple or type(raw_pairs) is not tuple or type(raw_tmeas) is not tuple:
        raise PapillaPlatformQCError("measurements: MUST_BE_TUPLES")

    agg_keys = (
        "min_bone_level_sink_mm",
        "max_bone_level_sink_mm",
        "min_tissue_level_supracrestal_collar_mm",
        "min_platform_switch_offset_mm",
        "min_inter_implant_crestal_mm",
        "min_implant_to_tooth_crestal_mm",
        "max_contact_to_bone_crest_papilla_mm",
        "min_buccal_collar_wall_mm",
    )

    if not topo_ok:
        if has_ov is not False or len(raw_per) != 0 or len(raw_pairs) != 0 or len(raw_tmeas) != 0:
            raise PapillaPlatformQCError("mesh_topology_valid=False: MEASUREMENTS_MUST_BE_EMPTY")
        for k in agg_keys:
            if raw[k] is not None:
                raise PapillaPlatformQCError(f"{k}: MUST_BE_NONE_WHEN_TOPOLOGY_INVALID")
        if status != "FAIL" or passed is not False or reasons != ("MESH_TOPOLOGY_INVALID",):
            raise PapillaPlatformQCError("verdict: MISMATCH_FOR_TOPOLOGY_INVALID")
        return raw

    if len(raw_per) != n_fix:
        raise PapillaPlatformQCError("per_fixture: LENGTH_MISMATCH")
    per_dicts: List[Dict[str, Any]] = []
    for idx, (pf_obj, fd) in enumerate(zip(raw_per, fix_dicts)):
        pfd = _validate_per_fixture_raw(pf_obj)
        if (
            pfd["site_id"] != fd["site_id"]
            or pfd["fixture_type"] != fd["fixture_type"]
            or not _float_matches(pfd["platform_radius_mm"], fd["platform_radius_mm"])
            or not _float_matches(pfd["abutment_connection_radius_mm"], fd["abutment_connection_radius_mm"])
            or not _float_matches(pfd["polished_collar_height_mm"], fd["polished_collar_height_mm"])
        ):
            raise PapillaPlatformQCError(f"per_fixture[{idx}]: MISMATCH_WITH_FIXTURE_SPEC")
        exp_pf_reasons = _expected_fixture_reasons(
            fixture_type=pfd["fixture_type"],
            platform_switch_offset_mm=pfd["platform_switch_offset_mm"],
            has_crestal_bone_overlap=pfd["has_crestal_bone_overlap"],
            min_subcrestal_sink_mm=pfd["min_subcrestal_sink_mm"],
            max_subcrestal_sink_mm=pfd["max_subcrestal_sink_mm"],
            min_supracrestal_collar_mm=pfd["min_supracrestal_collar_mm"],
            buccal_collar_wall_mm=pfd["buccal_collar_wall_mm"],
            th=th,
        )
        if pfd["failure_reasons"] != exp_pf_reasons or pfd["passed"] is not (len(exp_pf_reasons) == 0):
            raise PapillaPlatformQCError(f"per_fixture[{idx}]: VERDICT_MISMATCH")
        per_dicts.append(pfd)

    all_overlap = all(pfd["has_crestal_bone_overlap"] for pfd in per_dicts)
    if has_ov is not all_overlap:
        raise PapillaPlatformQCError("has_crestal_bone_overlap: CONTRADICTS_PER_FIXTURE")

    if not has_ov:
        if len(raw_pairs) != 0 or len(raw_tmeas) != 0:
            raise PapillaPlatformQCError("no_overlap: PAIR_AND_TOOTH_MEASUREMENTS_MUST_BE_EMPTY")
        for k in agg_keys:
            if raw[k] is not None:
                raise PapillaPlatformQCError(f"{k}: MUST_BE_NONE_WITHOUT_OVERLAP")
        if status != "UNKNOWN" or passed is not False or reasons != ("NO_CRESTAL_BONE_OVERLAP",):
            raise PapillaPlatformQCError("verdict: MUST_BE_UNKNOWN_NO_CRESTAL_BONE_OVERLAP")
        return raw

    # Cross-verify pairwise inter-implant spacings from fixtures.
    exp_n_pairs = (n_fix * (n_fix - 1)) // 2
    if len(raw_pairs) != exp_n_pairs:
        raise PapillaPlatformQCError("inter_implant_spacings: LENGTH_MISMATCH")
    pair_idx = 0
    min_pair_edge: Optional[float] = None
    any_pair_fail = False
    max_papilla_h: Optional[float] = None
    any_papilla_fail = False
    missing_papilla = False
    max_pap_thr = th["max_contact_to_bone_crest_papilla_mm"]
    for i in range(n_fix):
        for j in range(i + 1, n_fix):
            pd = _validate_pair_raw(raw_pairs[pair_idx])
            pair_idx += 1
            if pd["site_id_a"] != fix_dicts[i]["site_id"] or pd["site_id_b"] != fix_dicts[j]["site_id"]:
                raise PapillaPlatformQCError("inter_implant_spacings: PAIR_ID_ORDER_MISMATCH")
            exp_c2c = _compute_pair_horizontal_distance(
                fix_dicts[i]["platform_center_lps"],
                fix_units[i],
                fix_dicts[j]["platform_center_lps"],
                fix_units[j],
            )
            exp_edge = _clean_zero(exp_c2c - fix_dicts[i]["platform_radius_mm"] - fix_dicts[j]["platform_radius_mm"])
            exp_p_ok = exp_edge >= th["min_implant_to_implant_crestal_mm"] - _boundary_tol(
                th["min_implant_to_implant_crestal_mm"]
            )
            if not _float_matches(pd["center_to_center_horizontal_mm"], exp_c2c):
                raise PapillaPlatformQCError("inter_implant_spacings: C2C_MISMATCH")
            if not _float_matches(pd["edge_to_edge_crestal_mm"], exp_edge):
                raise PapillaPlatformQCError("inter_implant_spacings: EDGE_MISMATCH")
            height = pd["contact_to_bone_crest_mm"]
            if height is None:
                missing_papilla = True
            else:
                pap_ok = height <= max_pap_thr + _boundary_tol(max_pap_thr)
                if pd["papilla_height_passed"] is not pap_ok:
                    raise PapillaPlatformQCError("inter_implant_spacings: PAPILLA_PASSED_MISMATCH")
                any_papilla_fail |= not pap_ok
                if max_papilla_h is None or height > max_papilla_h:
                    max_papilla_h = height
            if pd["spacing_passed"] is not exp_p_ok:
                raise PapillaPlatformQCError("inter_implant_spacings: PASSED_MISMATCH")
            if not exp_p_ok:
                any_pair_fail = True
            if min_pair_edge is None or pd["edge_to_edge_crestal_mm"] < min_pair_edge:
                min_pair_edge = pd["edge_to_edge_crestal_mm"]

    # Cross-verify implant-to-tooth spacing and papilla heights.
    exp_n_tmeas = n_fix * n_teeth
    if len(raw_tmeas) != exp_n_tmeas:
        raise PapillaPlatformQCError("implant_to_tooth_measurements: LENGTH_MISMATCH")

    # Precompute nearest fixture(s) per tooth for contact-to-crest association.
    tooth_min_edge: List[float] = []
    edge_matrix: List[List[float]] = []
    for t_idx, td in enumerate(tooth_dicts):
        edges_t: List[float] = []
        for f_idx, fd in enumerate(fix_dicts):
            edges_t.append(
                _compute_tooth_horizontal_clearance(
                    fd["platform_center_lps"],
                    fix_units[f_idx],
                    fd["platform_radius_mm"],
                    td["root_surface_point_lps"],
                )
            )
        edge_matrix.append(edges_t)
        tooth_min_edge.append(min(edges_t))

    tm_idx = 0
    min_tooth_edge: Optional[float] = None
    any_tooth_spacing_fail = False
    for f_idx, fd in enumerate(fix_dicts):
        for t_idx, td in enumerate(tooth_dicts):
            tmd = _validate_tooth_meas_raw(raw_tmeas[tm_idx])
            tm_idx += 1
            if tmd["site_id"] != fd["site_id"] or tmd["tooth_id"] != td["tooth_id"]:
                raise PapillaPlatformQCError("implant_to_tooth_measurements: ID_ORDER_MISMATCH")
            exp_edge = edge_matrix[t_idx][f_idx]
            if not _float_matches(tmd["edge_to_root_surface_mm"], exp_edge):
                raise PapillaPlatformQCError("implant_to_tooth_measurements: EDGE_MISMATCH")
            exp_sp_ok = exp_edge >= th["min_implant_to_tooth_crestal_mm"] - _boundary_tol(
                th["min_implant_to_tooth_crestal_mm"]
            )
            if tmd["spacing_passed"] is not exp_sp_ok:
                raise PapillaPlatformQCError("implant_to_tooth_measurements: SPACING_PASSED_MISMATCH")
            if not exp_sp_ok:
                any_tooth_spacing_fail = True
            if min_tooth_edge is None or tmd["edge_to_root_surface_mm"] < min_tooth_edge:
                min_tooth_edge = tmd["edge_to_root_surface_mm"]

            is_nearest = abs(exp_edge - tooth_min_edge[t_idx]) <= _REVERIFY_ABS_TOL
            c2b = tmd["contact_to_bone_crest_mm"]
            if is_nearest and c2b is None:
                missing_papilla = True
            elif is_nearest and td["contact_point_lps"] is not None:
                # Independent lower bound from CEJ crest: since interproximal crest <= s_cej,
                # actual contact_to_bone_crest_mm must be >= (contact - cej) . u_fix - tol.
                c_pt = td["contact_point_lps"]
                cej_pt = td["cej_crest_point_lps"]
                min_possible_c2b = (
                    (c_pt[0] - cej_pt[0]) * fix_units[f_idx][0]
                    + (c_pt[1] - cej_pt[1]) * fix_units[f_idx][1]
                    + (c_pt[2] - cej_pt[2]) * fix_units[f_idx][2]
                )
                if min_possible_c2b <= 0.0:
                    raise PapillaPlatformQCError("implant_to_tooth_measurements: INVERTED_CONTACT")
                if c2b < min_possible_c2b - _REVERIFY_ABS_TOL - _REVERIFY_REL_TOL * max(1.0, abs(min_possible_c2b)):
                    raise PapillaPlatformQCError("implant_to_tooth_measurements: CONTACT_HEIGHT_BELOW_CEJ_LOWER_BOUND")
                exp_pap_ok = c2b <= th["max_contact_to_bone_crest_papilla_mm"] + _boundary_tol(
                    th["max_contact_to_bone_crest_papilla_mm"]
                )
                if tmd["papilla_height_passed"] is not exp_pap_ok:
                    raise PapillaPlatformQCError("implant_to_tooth_measurements: PAPILLA_PASSED_MISMATCH")
                if not exp_pap_ok:
                    any_papilla_fail = True
                if max_papilla_h is None or c2b > max_papilla_h:
                    max_papilla_h = c2b
            else:
                if c2b is not None or tmd["papilla_height_passed"] is not None:
                    raise PapillaPlatformQCError("implant_to_tooth_measurements: UNEXPECTED_CONTACT_TO_CREST")

    # Cross-verify report-level aggregates.
    bl_rows = [pfd for pfd in per_dicts if pfd["fixture_type"] == "bone_level"]
    tl_rows = [pfd for pfd in per_dicts if pfd["fixture_type"] == "tissue_level"]
    exp_aggs: Dict[str, Optional[float]] = {
        "min_bone_level_sink_mm": min(r["min_subcrestal_sink_mm"] for r in bl_rows) if bl_rows else None,
        "max_bone_level_sink_mm": max(r["max_subcrestal_sink_mm"] for r in bl_rows) if bl_rows else None,
        "min_tissue_level_supracrestal_collar_mm": (
            min(r["min_supracrestal_collar_mm"] for r in tl_rows) if tl_rows else None
        ),
        "min_platform_switch_offset_mm": (
            min(r["platform_switch_offset_mm"] for r in bl_rows) if bl_rows else None
        ),
        "min_inter_implant_crestal_mm": min_pair_edge,
        "min_implant_to_tooth_crestal_mm": min_tooth_edge,
        "max_contact_to_bone_crest_papilla_mm": max_papilla_h,
        "min_buccal_collar_wall_mm": (
            None if any(r["buccal_collar_wall_mm"] is None for r in per_dicts)
            else min(r["buccal_collar_wall_mm"] for r in per_dicts)
        ),
    }
    for k, exp_v in exp_aggs.items():
        act_v = raw[k]
        if exp_v is None:
            if act_v is not None:
                raise PapillaPlatformQCError(f"{k}: MUST_BE_NONE")
        else:
            af = _strict_float(act_v, k, exact_float=True, allow_negative=True, allow_zero=True)
            if not _float_matches(af, exp_v):
                raise PapillaPlatformQCError(f"{k}: AGGREGATE_MISMATCH")

    # Cross-verify canonical report-level failure_reasons, passed, status.
    reason_set: set[str] = set()
    for pfd in per_dicts:
        reason_set.update(pfd["failure_reasons"])
    if any_pair_fail:
        reason_set.add("INTER_IMPLANT_CRESTAL_SPACING_VIOLATION")
    if any_tooth_spacing_fail:
        reason_set.add("IMPLANT_TO_TOOTH_SPACING_VIOLATION")
    if missing_papilla:
        reason_set.add("PAPILLA_EVIDENCE_UNAVAILABLE")
    if any_papilla_fail:
        reason_set.add("PAPILLA_CONTACT_TO_CREST_EXCEEDED")
    exp_reasons = tuple(r for r in PAPILLA_PLATFORM_FAILURE_REASONS if r in reason_set)
    exp_passed = len(exp_reasons) == 0
    exp_status = _overall_status(exp_reasons)

    if reasons != exp_reasons or passed is not exp_passed or status != exp_status:
        raise PapillaPlatformQCError("verdict: STATUS_OR_FAILURE_REASONS_MISMATCH")

    # Defense-in-depth clean nested payload check via canonical guard.
    try:
        _VALIDATE_CLEAN_PAYLOAD(
            {
                "case_id": raw["case_id"],
                "status": status,
                "failure_reasons": list(reasons),
                "site_ids": [fd["site_id"] for fd in fix_dicts],
                "tooth_ids": [td["tooth_id"] for td in tooth_dicts],
            }
        )
    except PhiF06GuardError as exc:
        raise PapillaPlatformQCError(str(exc)) from None

    return raw


# =============================================================================
# Bone Mesh Topology Validation (Euclidean cKDTree Weld + Closed Outward Manifold + Self-Intersection)
# =============================================================================


def _two_pass_centroid(pts: np.ndarray) -> np.ndarray:
    n = float(len(pts))
    c0 = np.array([_safe_fsum(pts[:, k].tolist(), "centroid") / n for k in range(3)], dtype=np.float64)
    d0 = pts - c0
    c1 = np.array([_safe_fsum(d0[:, k].tolist(), "centroid_corr") / n for k in range(3)], dtype=np.float64)
    c = c0 + c1
    if not np.all(np.isfinite(c)):
        raise PapillaPlatformQCError("bone_mesh: NON_FINITE_CENTROID")
    return c


def _signed_volume_shifted(v: np.ndarray, f: np.ndarray) -> float:
    used = np.unique(f)
    c = _two_pass_centroid(v[used])
    p0 = v[f[:, 0]] - c
    p1 = v[f[:, 1]] - c
    p2 = v[f[:, 2]] - c
    det_terms = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    return _safe_fsum(det_terms.tolist(), "signed_volume") / 6.0


def _check_bone_mesh_topology(v: np.ndarray, f: np.ndarray) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
    """Verify bone mesh is a Euclidean-welded closed outward manifold with positive volume & 0 self-intersections."""
    if bool(np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))):
        return False, None, None

    ref_idx = np.unique(f)
    n_used = int(len(ref_idx))
    if n_used < 4 or len(f) < 4:
        return False, None, None
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[ref_idx] = np.arange(n_used, dtype=np.int64)
    f_used = remap[f]
    v_used = v[ref_idx]
    c = _two_pass_centroid(v_used)
    v_rel = v_used - c
    if not np.all(np.isfinite(v_rel)):
        raise PapillaPlatformQCError("bone_mesh: NON_FINITE_RECENTERED_VERTICES")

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
        return False, None, None

    cross = np.cross(e01, p2 - p0)
    cross_sq = np.einsum("ij,ij->i", cross, cross)
    if not np.all(np.isfinite(cross_sq)):
        raise PapillaPlatformQCError("bone_mesh: NORMAL_OVERFLOW")
    if bool(np.any(cross_sq <= (_DEGEN_SIN_TOL * max_edge_sq) ** 2)):
        return False, None, None

    # SO(3)-invariant Euclidean vertex welding via cKDTree.
    rad_scale = float(np.sqrt(np.max(np.einsum("ij,ij->i", v_rel, v_rel))))
    mesh_scale = max(1.0, 2.0 * rad_scale)
    weld_tol = 1e-9 * mesh_scale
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
            return False, None, None
        rep_arr = np.asarray(rep_indices, dtype=np.int64)
        v_topo = v_rel[rep_arr]
        v_welded_world = v_used[rep_arr]
        n_topo = len(rep_indices)
    else:
        f_topo = f_used
        v_topo = v_rel
        v_welded_world = v_used
        n_topo = n_used

    et = _build_edge_table(f_topo, n_topo)
    # Closed manifold: every undirected edge must have EXACTLY 2 incident faces.
    if bool(np.any(et.group_count != 2)):
        return False, None, None

    # Consistent outward orientation across every shared edge.
    starts = et.group_start
    h0 = et.order[starts]
    h1 = et.order[starts + 1]
    if bool(np.any(et.a[h0] == et.a[h1])):
        return False, None, None

    # Reject non-manifold pinch vertices (> 1 face fan).
    if bool(_pinch_vertices(f_topo, et, n_topo).any()):
        return False, None, None

    # Every closed connected component must have strictly positive signed volume.
    n_comp, lab = _face_labels(et)
    for cid in range(n_comp):
        fc = f_topo[lab == cid]
        if len(fc) == 0:
            continue
        if _signed_volume_shifted(v_topo, fc) <= 0.0:
            return False, None, None

    # Reject self-intersecting shells with SO(3)-invariant epsilon on recentered mesh.
    si_eps = 1e-9 * mesh_scale
    n_hits, _n_cop = _mesh_self_intersections(v_topo, f_topo, eps=si_eps, backend="numpy", check_patch=True)
    if n_hits > 0:
        return False, None, None

    return True, v_welded_world, f_topo


# =============================================================================
# Exact Continuous 360-Degree Rim Crestal Elevation, Point Elevation & Buccal Wall
# =============================================================================


def _ortho_basis_for_axis(u_hat: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.array(u_hat, dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(ref @ u) * u
    e1 = e1 / math.hypot(float(e1[0]), float(e1[1]), float(e1[2]))
    e1 = e1 - float(e1 @ u) * u
    e1 = e1 / math.hypot(float(e1[0]), float(e1[1]), float(e1[2]))
    e2 = np.cross(u, e1)
    e2 = e2 / math.hypot(float(e2[0]), float(e2[1]), float(e2[2]))
    return e1, e2, u


def _point_in_ccw_tri_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    tol_scale: float,
) -> bool:
    """Exact 2D CCW triangle containment with edge-length-scaled tolerance."""
    e0 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if e0 < -tol_scale * math.hypot(bx - ax, by - ay):
        return False
    e1 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
    if e1 < -tol_scale * math.hypot(cx - bx, cy - by):
        return False
    e2 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
    if e2 < -tol_scale * math.hypot(ax - cx, ay - cy):
        return False
    return True


def _edge_circle_angles(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    radius: float,
) -> List[float]:
    dx = bx - ax
    dy = by - ay
    a_coef = dx * dx + dy * dy
    if a_coef <= 1e-24:
        return []
    b_coef = ax * dx + ay * dy
    c_coef = ax * ax + ay * ay - radius * radius
    disc = b_coef * b_coef - a_coef * c_coef
    if disc < -1e-18 * a_coef * max(1.0, radius * radius):
        return []
    sd = math.sqrt(max(0.0, disc))
    out: List[float] = []
    for t_raw in ((-b_coef - sd) / a_coef, (-b_coef + sd) / a_coef):
        if -1e-11 <= t_raw <= 1.0 + 1e-11:
            t = 0.0 if t_raw < 0.0 else (1.0 if t_raw > 1.0 else t_raw)
            px = ax + t * dx
            py = ay + t * dy
            ang = math.atan2(py, px) % _TWO_PI
            out.append(ang)
    return out


def _dedup_sorted_angles(angles: List[float], tol: float = 1e-11) -> List[float]:
    if not angles:
        return []
    arr = sorted(a % _TWO_PI for a in angles)
    out: List[float] = [arr[0]]
    for a in arr[1:]:
        if a - out[-1] > tol:
            out.append(a)
    if len(out) >= 2 and (_TWO_PI - out[-1] + out[0]) <= tol:
        out.pop()
    return out


def _prepare_upward_triangles_local(
    v_local: np.ndarray,
    f_bone: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return upward-facing triangles in local (x, y, s) frame with exact affine height coefficients."""
    p0 = v_local[f_bone[:, 0]]
    p1 = v_local[f_bone[:, 1]]
    p2 = v_local[f_bone[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    cnorm = np.linalg.norm(cross, axis=1)
    up_mask = (cnorm > 1e-18) & (cross[:, 2] > 1e-12 * cnorm)
    if not bool(np.any(up_mask)):
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty1 = np.empty((0,), dtype=np.float64)
        return empty3, empty3, empty3, empty1, empty1, empty1, empty1, empty1
    q0 = p0[up_mask]
    q1 = p1[up_mask]
    q2 = p2[up_mask]
    nc = cross[up_mask]
    ns = nc[:, 2]
    alpha = -nc[:, 0] / ns
    beta = -nc[:, 1] / ns
    gamma = (
        (q0[:, 2] + q1[:, 2] + q2[:, 2])
        - alpha * (q0[:, 0] + q1[:, 0] + q2[:, 0])
        - beta * (q0[:, 1] + q1[:, 1] + q2[:, 1])
    ) / 3.0
    xmin = np.minimum(np.minimum(q0[:, 0], q1[:, 0]), q2[:, 0])
    xmax = np.maximum(np.maximum(q0[:, 0], q1[:, 0]), q2[:, 0])
    ymin = np.minimum(np.minimum(q0[:, 1], q1[:, 1]), q2[:, 1])
    ymax = np.maximum(np.maximum(q0[:, 1], q1[:, 1]), q2[:, 1])
    # Pack AABB into 2 arrays for convenience? Keep separate for clarity.
    return q0, q1, q2, alpha, beta, gamma, np.column_stack((xmin, ymin)), np.column_stack((xmax, ymax))


def _circumferential_rim_sink_extrema(
    q0: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    gamma: np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    radius: float,
) -> Optional[Tuple[float, float]]:
    """Exact continuous 360-degree upper-envelope min/max crest elevation on circle r == radius.

    Returns ``None`` if any arc lacks upward-facing bone coverage.
    Zero angular discretization error -> machine-precision SE(3) 1000 mm invariance.
    """
    if len(q0) == 0:
        return None
    pad = 1e-9 * max(1.0, radius)
    cand_mask = (
        (aabb_max[:, 0] >= -radius - pad)
        & (aabb_min[:, 0] <= radius + pad)
        & (aabb_max[:, 1] >= -radius - pad)
        & (aabb_min[:, 1] <= radius + pad)
    )
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) == 0:
        return None

    # Each covered arc is (lo, hi, alpha, beta, gamma) with 0 <= lo < hi <= 2*pi.
    arcs: List[Tuple[float, float, float, float, float]] = []
    tol_pt = 1e-11

    for idx in cand_idx.tolist():
        ax, ay = float(q0[idx, 0]), float(q0[idx, 1])
        bx, by = float(q1[idx, 0]), float(q1[idx, 1])
        cx, cy = float(q2[idx, 0]), float(q2[idx, 1])
        al = float(alpha[idx])
        be = float(beta[idx])
        ga = float(gamma[idx])

        raw_angles: List[float] = []
        raw_angles.extend(_edge_circle_angles(ax, ay, bx, by, radius))
        raw_angles.extend(_edge_circle_angles(bx, by, cx, cy, radius))
        raw_angles.extend(_edge_circle_angles(cx, cy, ax, ay, radius))
        angs = _dedup_sorted_angles(raw_angles, tol=1e-11)

        if len(angs) < 2:
            test_ang = 0.0 if len(angs) == 0 else (angs[0] + math.pi) % _TWO_PI
            tx = radius * math.cos(test_ang)
            ty = radius * math.sin(test_ang)
            if _point_in_ccw_tri_2d(tx, ty, ax, ay, bx, by, cx, cy, tol_pt):
                arcs.append((0.0, _TWO_PI, al, be, ga))
            continue

        n_a = len(angs)
        for k in range(n_a):
            lo = angs[k]
            hi = angs[k + 1] if k + 1 < n_a else angs[0] + _TWO_PI
            if hi - lo <= 1e-13:
                continue
            mid = 0.5 * (lo + hi)
            mx = radius * math.cos(mid)
            my = radius * math.sin(mid)
            if _point_in_ccw_tri_2d(mx, my, ax, ay, bx, by, cx, cy, tol_pt):
                if hi <= _TWO_PI:
                    arcs.append((lo, hi, al, be, ga))
                else:
                    if _TWO_PI - lo > 1e-13:
                        arcs.append((lo, _TWO_PI, al, be, ga))
                    rem = hi - _TWO_PI
                    if rem > 1e-13:
                        arcs.append((0.0, rem, al, be, ga))

    if not arcs:
        return None

    # Build exact 1D upper-envelope break angles: all arc endpoints + exact pairwise crossings.
    # Include the seam even when no triangle covers theta=0.
    breaks: List[float] = [0.0, _TWO_PI]
    for lo, hi, _al, _be, _ga in arcs:
        breaks.append(lo)
        breaks.append(hi)

    n_arcs = len(arcs)
    for i in range(n_arcs):
        lo_i, hi_i, al_i, be_i, ga_i = arcs[i]
        for j in range(i + 1, n_arcs):
            lo_j, hi_j, al_j, be_j, ga_j = arcs[j]
            ov_lo = lo_i if lo_i >= lo_j else lo_j
            ov_hi = hi_i if hi_i <= hi_j else hi_j
            if ov_hi - ov_lo <= 1e-13:
                continue
            da = (al_i - al_j) * radius
            db = (be_i - be_j) * radius
            dc = ga_i - ga_j
            amp = math.hypot(da, db)
            if amp <= 1e-14:
                continue
            rhs = -dc / amp
            if -1.0 <= rhs <= 1.0:
                phi = math.atan2(db, da)
                delta = math.acos(max(-1.0, min(1.0, rhs)))
                for root in ((phi + delta) % _TWO_PI, (phi - delta) % _TWO_PI):
                    if ov_lo + 1e-13 < root < ov_hi - 1e-13:
                        breaks.append(root)

    breaks.sort()
    uniq_breaks: List[float] = [breaks[0]]
    for b in breaks[1:]:
        if b - uniq_breaks[-1] > 1e-12:
            uniq_breaks.append(b)

    min_s = math.inf
    max_s = -math.inf
    any_eval = False

    for k in range(len(uniq_breaks) - 1):
        b0 = uniq_breaks[k]
        b1 = uniq_breaks[k + 1]
        if b1 - b0 <= 1e-13:
            continue
        mid = 0.5 * (b0 + b1)
        cm = math.cos(mid)
        sm = math.sin(mid)
        best_val = -math.inf
        best_arc: Optional[Tuple[float, float, float]] = None
        for lo, hi, al, be, ga in arcs:
            if lo - 1e-13 <= mid <= hi + 1e-13:
                val = ga + radius * (al * cm + be * sm)
                if val > best_val:
                    best_val = val
                    best_arc = (al, be, ga)
        if best_arc is None:
            return None
        al, be, ga = best_arc
        any_eval = True
        cand_vals = [
            ga + radius * (al * math.cos(b0) + be * math.sin(b0)),
            ga + radius * (al * math.cos(b1) + be * math.sin(b1)),
        ]
        amp = radius * math.hypot(al, be)
        if amp > 1e-15:
            phi_max = math.atan2(be, al) % _TWO_PI
            phi_min = (phi_max + math.pi) % _TWO_PI
            if b0 < phi_max < b1:
                cand_vals.append(ga + amp)
            if b0 < phi_min < b1:
                cand_vals.append(ga - amp)
        for v_s in cand_vals:
            if not math.isfinite(v_s):
                raise PapillaPlatformQCError("rim_elevation: NON_FINITE_HEIGHT")
            if v_s < min_s:
                min_s = v_s
            if v_s > max_s:
                max_s = v_s

    if not any_eval or not (math.isfinite(min_s) and math.isfinite(max_s)):
        return None
    if min_s > max_s:
        min_s = max_s
    return (_clean_zero(min_s), _clean_zero(max_s))


def _bone_crest_height_at_xy(
    q0: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    gamma: np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    qx: float,
    qy: float,
) -> Optional[float]:
    """Exact upper-envelope bone elevation at local horizontal point ``(qx, qy)``."""
    if len(q0) == 0:
        return None
    pad = 1e-9 * max(1.0, math.hypot(qx, qy))
    cand_mask = (
        (aabb_min[:, 0] <= qx + pad)
        & (aabb_max[:, 0] >= qx - pad)
        & (aabb_min[:, 1] <= qy + pad)
        & (aabb_max[:, 1] >= qy - pad)
    )
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) == 0:
        return None
    best = -math.inf
    hit = False
    for idx in cand_idx.tolist():
        ax, ay = float(q0[idx, 0]), float(q0[idx, 1])
        bx, by = float(q1[idx, 0]), float(q1[idx, 1])
        cx, cy = float(q2[idx, 0]), float(q2[idx, 1])
        if _point_in_ccw_tri_2d(qx, qy, ax, ay, bx, by, cx, cy, 1e-11):
            s_val = float(gamma[idx]) + float(alpha[idx]) * qx + float(beta[idx]) * qy
            if not math.isfinite(s_val):
                raise PapillaPlatformQCError("interproximal_crest: NON_FINITE_HEIGHT")
            if s_val > best:
                best = s_val
            hit = True
    return _clean_zero(best) if hit else None


def _slice_plane_2d_segments(
    r_arr: np.ndarray,
    s_arr: np.ndarray,
    w_arr: np.ndarray,
    f_bone: np.ndarray,
    *,
    strict_gt: bool,
) -> List[Tuple[float, float, float, float]]:
    """Slice closed bone mesh with perturbed plane ``w = +0`` (or ``-0``) into exact 2D (r, s) segments."""
    pos = (w_arr > 0.0) if strict_gt else (w_arr >= 0.0)
    p0 = pos[f_bone[:, 0]]
    p1 = pos[f_bone[:, 1]]
    p2 = pos[f_bone[:, 2]]
    cross_mask = ~((p0 & p1 & p2) | (~p0 & ~p1 & ~p2))
    idx_cross = np.flatnonzero(cross_mask)
    if len(idx_cross) == 0:
        return []
    segs: List[Tuple[float, float, float, float]] = []
    for f_i in idx_cross.tolist():
        v0, v1, v2 = int(f_bone[f_i, 0]), int(f_bone[f_i, 1]), int(f_bone[f_i, 2])
        pts: List[Tuple[float, float]] = []
        for ia, ib in ((v0, v1), (v1, v2), (v2, v0)):
            if bool(pos[ia]) != bool(pos[ib]):
                # Canonicalize edge order so adjacent triangles sharing (ia, ib) yield bit-identical endpoints.
                e0, e1 = (ia, ib) if ia < ib else (ib, ia)
                wa = float(w_arr[e0])
                wb = float(w_arr[e1])
                denom = wa - wb
                t = 0.0 if denom == 0.0 else (wa / denom)
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                rp = float(r_arr[e0]) + t * (float(r_arr[e1]) - float(r_arr[e0]))
                sp = float(s_arr[e0]) + t * (float(s_arr[e1]) - float(s_arr[e0]))
                pts.append((rp, sp))
        if len(pts) == 2:
            segs.append((pts[0][0], pts[0][1], pts[1][0], pts[1][1]))
    return segs


def _horizontal_solid_intervals_at_s(
    segs: List[Tuple[float, float, float, float]],
    s_query: float,
) -> List[Tuple[float, float]]:
    """Exact even-odd horizontal solid intervals along ``r`` at height ``s_query``."""
    r_hits: List[float] = []
    for r0, s0, r1, s1 in segs:
        if (s0 <= s_query < s1) or (s1 <= s_query < s0):
            t = (s_query - s0) / (s1 - s0)
            r_hits.append(r0 + t * (r1 - r0))
    if len(r_hits) < 2 or len(r_hits) % 2:
        return []
    r_hits.sort()
    intervals: List[Tuple[float, float]] = []
    n_pairs = len(r_hits) // 2
    for k in range(n_pairs):
        intervals.append((r_hits[2 * k], r_hits[2 * k + 1]))
    return intervals


def _exact_limit_buccal_intervals_from_below(
    segs: List[Tuple[float, float, float, float]],
    s_lim: float,
) -> List[Tuple[float, float]]:
    """Exact analytical limit ``s -> s_lim^-`` without finite-offset bias on tapered walls."""
    s_below = [s for (_r0, s0, _r1, s1) in segs for s in (s0, s1) if s < s_lim - 1e-12]
    if not s_below:
        return []
    s_prev = max(s_below)
    s_mid = 0.5 * (s_prev + s_lim)
    crossing: List[Tuple[float, float]] = []
    for r0, s0, r1, s1 in segs:
        if (s0 <= s_mid < s1) or (s1 <= s_mid < s0):
            t_mid = (s_mid - s0) / (s1 - s0)
            r_mid = r0 + t_mid * (r1 - r0)
            t_lim = (s_lim - s0) / (s1 - s0)
            r_lim = r0 + t_lim * (r1 - r0)
            crossing.append((r_mid, r_lim))
    if len(crossing) < 2 or len(crossing) % 2:
        return []
    crossing.sort(key=lambda item: item[0])
    intervals: List[Tuple[float, float]] = []
    n_pairs = len(crossing) // 2
    for k in range(n_pairs):
        a = crossing[2 * k][1]
        b = crossing[2 * k + 1][1]
        intervals.append((min(a, b), max(a, b)))
    return intervals


def _buccal_wall_from_intervals(
    intervals: List[Tuple[float, float]],
    platform_radius_mm: float,
) -> Optional[float]:
    if not intervals:
        return None
    for a, b in intervals:
        if a <= 1e-11 and b >= -1e-11:
            return _clean_zero(b - platform_radius_mm)
    # Implant axis lies laterally outside bone at collar height: signed overhang relative to nearest lingual/buccal bone.
    left_bs = [b for _a, b in intervals if b < -1e-11]
    if left_bs:
        return _clean_zero(max(left_bs) - platform_radius_mm)
    return None


def _evaluate_buccal_wall_single_slice(
    segs: List[Tuple[float, float, float, float]],
    *,
    platform_radius_mm: float,
    fixture_type: str,
    polished_collar_height_mm: float,
) -> Optional[float]:
    if not segs:
        return None
    # Find bone top along implant axis r == 0 (check both half-open conventions for exact symmetry).
    s_axis_hits: List[float] = []
    for r0, s0, r1, s1 in segs:
        if (r0 <= 0.0 < r1) or (r1 <= 0.0 < r0):
            t = (0.0 - r0) / (r1 - r0)
            s_axis_hits.append(s0 + t * (s1 - s0))
    if not s_axis_hits:
        for r0, s0, r1, s1 in segs:
            if (r0 < 0.0 <= r1) or (r1 < 0.0 <= r0):
                t = (0.0 - r0) / (r1 - r0)
                s_axis_hits.append(s0 + t * (s1 - s0))

    s_top_axis: Optional[float] = max(s_axis_hits) if s_axis_hits else None

    if fixture_type == "bone_level":
        if s_top_axis is None:
            # Center not inside bone along axis; still evaluate at s == 0.0 directly to capture lateral dehiscence.
            ivs = _horizontal_solid_intervals_at_s(segs, 0.0)
            return _buccal_wall_from_intervals(ivs, platform_radius_mm)
        if 0.0 > s_top_axis + 1e-9:
            return None
        if abs(0.0 - s_top_axis) <= 1e-9:
            ivs = _exact_limit_buccal_intervals_from_below(segs, s_top_axis)
        else:
            ivs = _horizontal_solid_intervals_at_s(segs, 0.0)
        return _buccal_wall_from_intervals(ivs, platform_radius_mm)

    # Tissue-level: bone-engaging collar starts at crestal bone entry s_top_axis^-.
    if s_top_axis is None:
        ivs = _horizontal_solid_intervals_at_s(segs, -polished_collar_height_mm)
        return _buccal_wall_from_intervals(ivs, platform_radius_mm)
    ivs_crest = _exact_limit_buccal_intervals_from_below(segs, s_top_axis)
    wall_crest = _buccal_wall_from_intervals(ivs_crest, platform_radius_mm)
    s_rs = -polished_collar_height_mm
    if s_rs < s_top_axis - 1e-9:
        ivs_rs = _horizontal_solid_intervals_at_s(segs, s_rs)
        wall_rs = _buccal_wall_from_intervals(ivs_rs, platform_radius_mm)
        if wall_crest is None or wall_rs is None:
            return None
        return _clean_zero(min(wall_crest, wall_rs))
    return wall_crest


def _compute_buccal_collar_wall(
    v_rel: np.ndarray,
    f_bone: np.ndarray,
    *,
    world_scale: float,
    b_hat: Tuple[float, float, float],
    u_hat: Tuple[float, float, float],
    platform_radius_mm: float,
    fixture_type: str,
    polished_collar_height_mm: float,
) -> Optional[float]:
    w_hat = _cross3(u_hat, b_hat)
    b_arr = np.array(b_hat, dtype=np.float64)
    u_arr = np.array(u_hat, dtype=np.float64)
    w_arr_vec = np.array(w_hat, dtype=np.float64)

    r_coord = v_rel @ b_arr
    s_coord = v_rel @ u_arr
    w_coord = v_rel @ w_arr_vec

    # Translation cancellation and dot products perturb exact plane ties.
    # Snap only within roundoff, then use the same lower-inclusive half-open
    # rule in both slices (including at the bottom of the solid).
    eps = 32.0 * np.finfo(np.float64).eps * max(1.0, world_scale, float(np.max(np.abs(v_rel))))
    w_coord[np.abs(w_coord) <= eps] = 0.0
    r_coord[np.abs(r_coord) <= eps] = 0.0
    query = 0.0 if fixture_type == "bone_level" else -polished_collar_height_mm
    s_coord[np.abs(s_coord - query) <= eps] = query

    segs_pos = _slice_plane_2d_segments(r_coord, s_coord, w_coord, f_bone, strict_gt=True)
    wall_pos = _evaluate_buccal_wall_single_slice(
        segs_pos,
        platform_radius_mm=platform_radius_mm,
        fixture_type=fixture_type,
        polished_collar_height_mm=polished_collar_height_mm,
    )
    # If any vertex sits right on w == 0, evaluate both sides and take conservative min for SE(3) symmetry.
    if bool(np.any(w_coord == 0.0)):
        segs_neg = _slice_plane_2d_segments(r_coord, s_coord, w_coord, f_bone, strict_gt=False)
        wall_neg = _evaluate_buccal_wall_single_slice(
            segs_neg,
            platform_radius_mm=platform_radius_mm,
            fixture_type=fixture_type,
            polished_collar_height_mm=polished_collar_height_mm,
        )
        if wall_pos is None or wall_neg is None:
            return None
        return _clean_zero(min(wall_pos, wall_neg))
    return wall_pos


# =============================================================================
# Public Evaluation Entry Point
# =============================================================================


def _contact_height(
    contact: Optional[Tuple[float, float, float]],
    center: Tuple[float, float, float],
    frame: Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, ...]],
    cej: Optional[Tuple[float, float, float]] = None,
) -> Optional[float]:
    """Require bone directly under the contact and a coronal contact above both references."""
    if contact is None:
        return None
    e1, e2, axis, triangles = frame
    delta = np.subtract(contact, center)
    mesh = _bone_crest_height_at_xy(*triangles, float(delta @ e1), float(delta @ e2))
    if mesh is None:
        return None
    s_contact = float(delta @ axis)
    s_cej = mesh if cej is None else float(np.subtract(cej, center) @ axis)
    if s_contact <= max(mesh, s_cej) + _REVERIFY_ABS_TOL:
        return None
    return s_contact - min(mesh, s_cej)


def evaluate_papilla_platform_qc(
    fixtures: Sequence[PlatformFixtureSpec],
    *,
    bone_vertices_lps: Any,
    bone_faces: Any,
    buccal_dir_lps: Tuple[float, float, float],
    adjacent_teeth: Sequence[AdjacentToothRefSpec] = (),
    pair_contacts_lps: Optional[Dict[Tuple[str, str], Tuple[float, float, float]]] = None,
    thresholds: CrestalPlatformThresholds,
    case_id: str = "PAP-11",
) -> PapillaPlatformQC:
    """Evaluate peri-implant crestal seating, platform-switching, papilla & buccal wall QC.

    All thresholds are caller-supplied on ``thresholds`` (zero hardcoded clinical defaults).
    Supply one contact per unordered site-ID pair in ``pair_contacts_lps`` and one per
    adjacent tooth. For skew implants the larger of both axial heights is used.
    Missing evidence leaves spacing available but precludes an overall PASS.
    Returns a self-verifying :class:`PapillaPlatformQC` report with 100% ``SE(3) 1000 mm``
    invariance (``< 1e-11 mm``) and fixture/tooth permutation invariance.
    """
    clean_case_id = _guard_id(case_id, "case_id")

    if type(thresholds) is not CrestalPlatformThresholds:
        raise PapillaPlatformQCError("thresholds: EXPECTED_EXACT_CRESTAL_PLATFORM_THRESHOLDS")
    th = _validate_thresholds_raw(thresholds)

    b_raw = _coerce_vec3(buccal_dir_lps, "buccal_dir_lps", max_abs=None)
    b_unit = _safe_unit_vec3(b_raw, "buccal_dir_lps")

    # Materialize and validate fixtures (reject non-iterables, duplicates including NFC/NFD, empty).
    if isinstance(fixtures, (str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)) or not isinstance(
        fixtures, _AbcIterable
    ):
        raise PapillaPlatformQCError("fixtures: EXPECTED_SEQUENCE_OF_FIXTURE_SPECS")
    fix_list: List[PlatformFixtureSpec] = []
    seen_fix_nfc: set[str] = set()
    for idx, f_item in enumerate(fixtures):
        if idx >= _MAX_FIXTURES:
            raise PapillaPlatformQCError("fixtures: COUNT_EXCEEDS_MAX")
        if type(f_item) is not PlatformFixtureSpec:
            raise PapillaPlatformQCError(f"fixtures[{idx}]: EXPECTED_EXACT_PLATFORM_FIXTURE_SPEC")
        fd = _validate_fixture_raw(f_item)
        nfc = _nfc_key(fd["site_id"])
        if nfc in seen_fix_nfc:
            raise PapillaPlatformQCError("fixtures: DUPLICATE_SITE_ID")
        seen_fix_nfc.add(nfc)
        u_ax = _safe_unit_vec3(fd["axis_apical_to_coronal_lps"], "axis_apical_to_coronal_lps")
        _orthogonal_buccal_unit(b_unit, u_ax)
        fix_list.append(f_item)
    if not fix_list:
        raise PapillaPlatformQCError("fixtures: AT_LEAST_ONE_FIXTURE_REQUIRED")

    # Canonical sort guarantees 100% fixture-permutation invariance.
    fix_list.sort(key=lambda sp: (_nfc_key(sp.site_id), sp.site_id))
    fix_tuple = tuple(fix_list)

    contacts: Dict[FrozenSet[str], Tuple[float, float, float]] = {}
    if pair_contacts_lps is not None:
        if type(pair_contacts_lps) is not dict:
            raise PapillaPlatformQCError("pair_contacts_lps: EXPECTED_DICT")
        for key, point in pair_contacts_lps.items():
            if type(key) is not tuple or len(key) != 2:
                raise PapillaPlatformQCError("pair_contacts_lps: EXPECTED_SITE_PAIR")
            pair = frozenset(_nfc_key(_guard_id(k, "site_id")) for k in key)
            if len(pair) != 2 or not pair <= seen_fix_nfc or pair in contacts:
                raise PapillaPlatformQCError("pair_contacts_lps: INVALID_OR_DUPLICATE_PAIR")
            contacts[pair] = _coerce_vec3(point, "pair_contacts_lps")

    # Materialize and validate optional adjacent teeth.
    if isinstance(adjacent_teeth, (str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)) or not isinstance(
        adjacent_teeth, _AbcIterable
    ):
        raise PapillaPlatformQCError("adjacent_teeth: EXPECTED_SEQUENCE_OF_TOOTH_SPECS")
    tooth_list: List[AdjacentToothRefSpec] = []
    seen_tooth_nfc: set[str] = set()
    for idx, t_item in enumerate(adjacent_teeth):
        if idx >= _MAX_TEETH:
            raise PapillaPlatformQCError("adjacent_teeth: COUNT_EXCEEDS_MAX")
        if type(t_item) is not AdjacentToothRefSpec:
            raise PapillaPlatformQCError(f"adjacent_teeth[{idx}]: EXPECTED_EXACT_ADJACENT_TOOTH_REF_SPEC")
        td = _validate_tooth_raw(t_item)
        nfc = _nfc_key(td["tooth_id"])
        if nfc in seen_tooth_nfc:
            raise PapillaPlatformQCError("adjacent_teeth: DUPLICATE_TOOTH_ID")
        seen_tooth_nfc.add(nfc)
        tooth_list.append(t_item)
    tooth_list.sort(key=lambda sp: (_nfc_key(sp.tooth_id), sp.tooth_id))
    tooth_tuple = tuple(tooth_list)

    # Coerce and validate bone mesh arrays (fails closed on bool/NaN/Inf/1e200/10**400).
    v_bone = _coerce_vertices(bone_vertices_lps, "bone_vertices_lps")
    f_bone = _coerce_faces(bone_faces, len(v_bone), "bone_faces")
    # Snapshot caller-owned arrays before hashing and measuring the same mesh.
    if type(bone_vertices_lps) is np.ndarray and np.shares_memory(v_bone, bone_vertices_lps):
        v_bone = v_bone.copy()
    if type(bone_faces) is np.ndarray and np.shares_memory(f_bone, bone_faces):
        f_bone = f_bone.copy()
    mesh_hash = _SHA256()
    for arr, dtype in ((v_bone, "<f8"), (f_bone, "<i8")):
        mesh_hash.update(np.asarray(arr.shape, dtype="<i8").tobytes())
        mesh_hash.update(np.ascontiguousarray(arr, dtype=dtype))

    def make_report(**fields: Any) -> PapillaPlatformQC:
        fields.update(
            frame="CBCT_LPS", units="mm", evidence_tier="ESTIMATED", review_mode="draft_ai",
            requires_doctor_confirmation=True, phi_free=True, bone_mesh_digest=mesh_hash.hexdigest(),
        )
        return PapillaPlatformQC(**fields, _provenance_seal=_report_seal(fields))

    n_bone_v = int(len(v_bone))
    n_bone_f = int(len(f_bone))

    topo_ok, v_clean, f_clean = _check_bone_mesh_topology(v_bone, f_bone)
    if not topo_ok or v_clean is None or f_clean is None:
        return make_report(
            case_id=clean_case_id,
            thresholds=thresholds,
            buccal_dir_lps=b_unit,
            fixtures=fix_tuple,
            adjacent_teeth=tooth_tuple,
            mesh_topology_valid=False,
            has_crestal_bone_overlap=False,
            n_bone_vertices=n_bone_v,
            n_bone_faces=n_bone_f,
            n_fixtures=len(fix_tuple),
            n_adjacent_teeth=len(tooth_tuple),
            per_fixture=(),
            inter_implant_spacings=(),
            implant_to_tooth_measurements=(),
            min_bone_level_sink_mm=None,
            max_bone_level_sink_mm=None,
            min_tissue_level_supracrestal_collar_mm=None,
            min_platform_switch_offset_mm=None,
            min_inter_implant_crestal_mm=None,
            min_implant_to_tooth_crestal_mm=None,
            max_contact_to_bone_crest_papilla_mm=None,
            min_buccal_collar_wall_mm=None,
            status="FAIL",
            passed=False,
            failure_reasons=("MESH_TOPOLOGY_INVALID",),
        )

    # Evaluate each fixture in its own platform-centered local frame (SE(3) 1000 mm invariant).
    fix_units: List[Tuple[float, float, float]] = []
    fix_frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]] = []
    per_fixture_list: List[FixtureCrestalMeasurement] = []

    for sp in fix_tuple:
        u_ax = _safe_unit_vec3(sp.axis_apical_to_coronal_lps, "axis_apical_to_coronal_lps")
        b_hat = _orthogonal_buccal_unit(b_unit, u_ax)
        fix_units.append(u_ax)

        p_arr = np.array(sp.platform_center_lps, dtype=np.float64)
        v_rel = v_clean - p_arr
        e1, e2, u_arr = _ortho_basis_for_axis(u_ax)
        basis = np.column_stack((e1, e2, u_arr))
        v_local = v_rel @ basis
        up_pack = _prepare_upward_triangles_local(v_local, f_clean)
        fix_frames.append((e1, e2, u_arr, up_pack))

        rim_ext = _circumferential_rim_sink_extrema(
            up_pack[0],
            up_pack[1],
            up_pack[2],
            up_pack[3],
            up_pack[4],
            up_pack[5],
            up_pack[6],
            up_pack[7],
            sp.platform_radius_mm,
        )
        ps_off = _clean_zero(sp.platform_radius_mm - sp.abutment_connection_radius_mm)

        if rim_ext is None:
            per_fixture_list.append(
                FixtureCrestalMeasurement(
                    site_id=sp.site_id,
                    fixture_type=sp.fixture_type,
                    platform_radius_mm=sp.platform_radius_mm,
                    abutment_connection_radius_mm=sp.abutment_connection_radius_mm,
                    polished_collar_height_mm=sp.polished_collar_height_mm,
                    platform_switch_offset_mm=ps_off,
                    has_crestal_bone_overlap=False,
                    min_subcrestal_sink_mm=None,
                    max_subcrestal_sink_mm=None,
                    min_supracrestal_collar_mm=None,
                    buccal_collar_wall_mm=None,
                    failure_reasons=("NO_CRESTAL_BONE_OVERLAP",),
                    passed=False,
                )
            )
            continue

        min_sink, max_sink = rim_ext
        min_supra: Optional[float] = (
            _clean_zero(min(sp.polished_collar_height_mm, -max_sink))
            if sp.fixture_type == "tissue_level"
            else None
        )
        buccal_wall = _compute_buccal_collar_wall(
            v_rel,
            f_clean,
            world_scale=float(np.max(np.abs(p_arr))),
            b_hat=b_hat,
            u_hat=u_ax,
            platform_radius_mm=sp.platform_radius_mm,
            fixture_type=sp.fixture_type,
            polished_collar_height_mm=sp.polished_collar_height_mm,
        )
        pf_reasons = _expected_fixture_reasons(
            fixture_type=sp.fixture_type,
            platform_switch_offset_mm=ps_off,
            has_crestal_bone_overlap=True,
            min_subcrestal_sink_mm=min_sink,
            max_subcrestal_sink_mm=max_sink,
            min_supracrestal_collar_mm=min_supra,
            buccal_collar_wall_mm=buccal_wall,
            th=th,
        )
        per_fixture_list.append(
            FixtureCrestalMeasurement(
                site_id=sp.site_id,
                fixture_type=sp.fixture_type,
                platform_radius_mm=sp.platform_radius_mm,
                abutment_connection_radius_mm=sp.abutment_connection_radius_mm,
                polished_collar_height_mm=sp.polished_collar_height_mm,
                platform_switch_offset_mm=ps_off,
                has_crestal_bone_overlap=True,
                min_subcrestal_sink_mm=min_sink,
                max_subcrestal_sink_mm=max_sink,
                min_supracrestal_collar_mm=min_supra,
                buccal_collar_wall_mm=buccal_wall,
                failure_reasons=pf_reasons,
                passed=(len(pf_reasons) == 0),
            )
        )

    per_fixture_tuple = tuple(per_fixture_list)
    all_overlap = all(pf.has_crestal_bone_overlap for pf in per_fixture_tuple)
    if not all_overlap:
        return make_report(
            case_id=clean_case_id,
            thresholds=thresholds,
            buccal_dir_lps=b_unit,
            fixtures=fix_tuple,
            adjacent_teeth=tooth_tuple,
            mesh_topology_valid=True,
            has_crestal_bone_overlap=False,
            n_bone_vertices=n_bone_v,
            n_bone_faces=n_bone_f,
            n_fixtures=len(fix_tuple),
            n_adjacent_teeth=len(tooth_tuple),
            per_fixture=per_fixture_tuple,
            inter_implant_spacings=(),
            implant_to_tooth_measurements=(),
            min_bone_level_sink_mm=None,
            max_bone_level_sink_mm=None,
            min_tissue_level_supracrestal_collar_mm=None,
            min_platform_switch_offset_mm=None,
            min_inter_implant_crestal_mm=None,
            min_implant_to_tooth_crestal_mm=None,
            max_contact_to_bone_crest_papilla_mm=None,
            min_buccal_collar_wall_mm=None,
            status="UNKNOWN",
            passed=False,
            failure_reasons=("NO_CRESTAL_BONE_OVERLAP",),
        )

    # Pairwise horizontal inter-implant crestal spacing.
    pair_list: List[InterImplantSpacingMeasurement] = []
    n_fix = len(fix_tuple)
    min_pair_thr = th["min_implant_to_implant_crestal_mm"]
    min_pair_edge: Optional[float] = None
    any_pair_fail = False
    max_papilla_h: Optional[float] = None
    any_papilla_fail = False
    missing_papilla = False
    max_pap_thr = th["max_contact_to_bone_crest_papilla_mm"]
    for i in range(n_fix):
        for j in range(i + 1, n_fix):
            c2c = _compute_pair_horizontal_distance(
                fix_tuple[i].platform_center_lps,
                fix_units[i],
                fix_tuple[j].platform_center_lps,
                fix_units[j],
            )
            edge = _clean_zero(c2c - fix_tuple[i].platform_radius_mm - fix_tuple[j].platform_radius_mm)
            p_ok = edge >= min_pair_thr - _boundary_tol(min_pair_thr)
            if not p_ok:
                any_pair_fail = True
            if min_pair_edge is None or edge < min_pair_edge:
                min_pair_edge = edge
            pair = frozenset((_nfc_key(fix_tuple[i].site_id), _nfc_key(fix_tuple[j].site_id)))
            contact = contacts.get(pair)
            h_a = _contact_height(contact, fix_tuple[i].platform_center_lps, fix_frames[i])
            h_b = _contact_height(contact, fix_tuple[j].platform_center_lps, fix_frames[j])
            height = None if h_a is None or h_b is None else max(h_a, h_b)
            if height is None:
                missing_papilla = True
                pair_pap_ok = None
            else:
                pair_pap_ok = height <= max_pap_thr + _boundary_tol(max_pap_thr)
                any_papilla_fail |= not pair_pap_ok
                if max_papilla_h is None or height > max_papilla_h:
                    max_papilla_h = height
            pair_list.append(
                InterImplantSpacingMeasurement(
                    site_id_a=fix_tuple[i].site_id,
                    site_id_b=fix_tuple[j].site_id,
                    center_to_center_horizontal_mm=c2c,
                    edge_to_edge_crestal_mm=edge,
                    spacing_passed=p_ok,
                    contact_point_lps=contact,
                    contact_to_bone_crest_mm=height,
                    papilla_height_passed=pair_pap_ok,
                    passed=p_ok and pair_pap_ok is True,
                )
            )

    # Implant-to-adjacent-tooth horizontal clearance & interproximal papilla height.
    edge_matrix: List[List[float]] = []
    tooth_min_edge: List[float] = []
    for td in tooth_tuple:
        edges_t = [
            _compute_tooth_horizontal_clearance(
                fix_tuple[f_idx].platform_center_lps,
                fix_units[f_idx],
                fix_tuple[f_idx].platform_radius_mm,
                td.root_surface_point_lps,
            )
            for f_idx in range(n_fix)
        ]
        edge_matrix.append(edges_t)
        tooth_min_edge.append(min(edges_t))

    tmeas_list: List[ImplantToToothPapillaMeasurement] = []
    min_tooth_thr = th["min_implant_to_tooth_crestal_mm"]
    min_tooth_edge: Optional[float] = None
    any_tooth_spacing_fail = False

    for f_idx, sp in enumerate(fix_tuple):
        for t_idx, td in enumerate(tooth_tuple):
            edge = edge_matrix[t_idx][f_idx]
            sp_ok = edge >= min_tooth_thr - _boundary_tol(min_tooth_thr)
            if not sp_ok:
                any_tooth_spacing_fail = True
            if min_tooth_edge is None or edge < min_tooth_edge:
                min_tooth_edge = edge

            is_nearest = abs(edge - tooth_min_edge[t_idx]) <= _REVERIFY_ABS_TOL
            c2b: Optional[float] = None
            pap_ok: Optional[bool] = None
            if is_nearest:
                c2b = _contact_height(
                    td.contact_point_lps, sp.platform_center_lps, fix_frames[f_idx], td.cej_crest_point_lps
                )
                missing_papilla |= c2b is None
            if c2b is not None:
                pap_ok = c2b <= max_pap_thr + _boundary_tol(max_pap_thr)
                if not pap_ok:
                    any_papilla_fail = True
                if max_papilla_h is None or c2b > max_papilla_h:
                    max_papilla_h = c2b

            tmeas_list.append(
                ImplantToToothPapillaMeasurement(
                    site_id=sp.site_id,
                    tooth_id=td.tooth_id,
                    edge_to_root_surface_mm=edge,
                    contact_to_bone_crest_mm=c2b,
                    spacing_passed=sp_ok,
                    papilla_height_passed=pap_ok,
                )
            )

    bl_rows = [pf for pf in per_fixture_tuple if pf.fixture_type == "bone_level"]
    tl_rows = [pf for pf in per_fixture_tuple if pf.fixture_type == "tissue_level"]
    min_bl_sink: Optional[float] = (
        min(pf.min_subcrestal_sink_mm for pf in bl_rows if pf.min_subcrestal_sink_mm is not None) if bl_rows else None
    )
    max_bl_sink: Optional[float] = (
        max(pf.max_subcrestal_sink_mm for pf in bl_rows if pf.max_subcrestal_sink_mm is not None) if bl_rows else None
    )
    min_tl_supra: Optional[float] = (
        min(pf.min_supracrestal_collar_mm for pf in tl_rows if pf.min_supracrestal_collar_mm is not None)
        if tl_rows
        else None
    )
    min_ps_off: Optional[float] = min(pf.platform_switch_offset_mm for pf in bl_rows) if bl_rows else None
    walls = [pf.buccal_collar_wall_mm for pf in per_fixture_tuple if pf.buccal_collar_wall_mm is not None]
    min_buccal = min(walls) if len(walls) == n_fix else None

    reason_set: set[str] = set()
    for pf in per_fixture_tuple:
        reason_set.update(pf.failure_reasons)
    if any_pair_fail:
        reason_set.add("INTER_IMPLANT_CRESTAL_SPACING_VIOLATION")
    if any_tooth_spacing_fail:
        reason_set.add("IMPLANT_TO_TOOTH_SPACING_VIOLATION")
    if missing_papilla:
        reason_set.add("PAPILLA_EVIDENCE_UNAVAILABLE")
    if any_papilla_fail:
        reason_set.add("PAPILLA_CONTACT_TO_CREST_EXCEEDED")
    reasons_tuple = tuple(r for r in PAPILLA_PLATFORM_FAILURE_REASONS if r in reason_set)
    passed = len(reasons_tuple) == 0
    status = _overall_status(reasons_tuple)

    return make_report(
        case_id=clean_case_id,
        thresholds=thresholds,
        buccal_dir_lps=b_unit,
        fixtures=fix_tuple,
        adjacent_teeth=tooth_tuple,
        mesh_topology_valid=True,
        has_crestal_bone_overlap=True,
        n_bone_vertices=n_bone_v,
        n_bone_faces=n_bone_f,
        n_fixtures=len(fix_tuple),
        n_adjacent_teeth=len(tooth_tuple),
        per_fixture=per_fixture_tuple,
        inter_implant_spacings=tuple(pair_list),
        implant_to_tooth_measurements=tuple(tmeas_list),
        min_bone_level_sink_mm=min_bl_sink,
        max_bone_level_sink_mm=max_bl_sink,
        min_tissue_level_supracrestal_collar_mm=min_tl_supra,
        min_platform_switch_offset_mm=min_ps_off,
        min_inter_implant_crestal_mm=min_pair_edge,
        min_implant_to_tooth_crestal_mm=min_tooth_edge,
        max_contact_to_bone_crest_papilla_mm=max_papilla_h,
        min_buccal_collar_wall_mm=min_buccal,
        status=status,
        passed=passed,
        failure_reasons=reasons_tuple,
    )
