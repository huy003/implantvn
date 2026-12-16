"""V2-132 (BSP-M5-06 / BSP-M7-05): Angulated Screw-Channel (ASC) Emergence-Zone, Facial-Esthetic Exit & Restorative Wall-Thickness QC.

High-precision, ``SE(3) 1000 mm``-invariant screw-retained crown emergence-zone and minimum
restorative ceramic/zirconia wall-thickness verification engine (``ESTIMATED``, ``draft_ai``).

Key mathematical & safety properties:
- Zero hardcoded clinical or material defaults: all ASC angle, facial/incisal margin, exit cosine,
  channel length, and minimum ceramic wall thickness limits are explicitly supplied by the caller
  via :class:`AscImplantSiteSpec` and :class:`AscEmergenceThresholds`.
- Direct canonical reuse of :mod:`ivn.phi_f06_guard` (``validate_clean_identifier``,
  ``validate_clean_nested_payload``, ``validate_strict_dataclass_dict``,
  ``validate_closed_failure_reasons``, ``PhiF06GuardError``) with ZERO duplicated regexes.
- Full closed crown mesh topology gate: ``SE(3)``-invariant Euclidean vertex welding followed by
  strict edge/vertex 2-manifoldness, consistent half-edge winding, single-component positive signed
  volume, and exact Möller triangle-triangle + coplanar patch self-intersection checks
  (rejecting unwelded STL-soup inverted shells, folded self-intersecting shells, open/non-manifold
  meshes, and malformed/non-finite/overflowing coordinate arrays).
- Overflow-safe direction normalization (scaled norm safe up to ``1e308``, including ``1e200``)
  and intrinsic ``SE(3)``-covariant orthonormal bore & sagittal tooth frames with zero world-axis
  branch switches.
- Exact Simulation-of-Simplicity (SoS) topological centerline ray-solid interval tracing +
  Baerentzen-Aanaes angle-weighted exit pseudonormal + exact Sutherland-Hodgman axial-slab
  polygon clipping for continuous triangle-to-cylinder-segment restorative wall thickness
  (zero discrete ray blind spots, catching ``0.1 mm`` narrow facial concavities).
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields as _dc_fields
from fractions import Fraction
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ivn.mesh_selfint import self_intersections
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "ASC_FAILURE_REASONS_ORDER",
    "ASC_FAILURE_REASONS",
    "AscEmergenceQCError",
    "AscPhiF06Error",
    "AscImplantSiteSpec",
    "AscEmergenceThresholds",
    "AscEmergenceQC",
    "evaluate_asc_emergence_qc",
]


ASC_FAILURE_REASONS_ORDER: Tuple[str, ...] = (
    "ASC_ANGLE_EXCEEDED",
    "FACIAL_ESTHETIC_EXIT_VIOLATION",
    "RESTORATIVE_WALL_TOO_THIN",
    "CHANNEL_BLIND_OR_NO_EXIT",
    "CHANNEL_TOO_SHORT",
    "MESH_TOPOLOGY_INVALID",
)
ASC_FAILURE_REASONS: FrozenSet[str] = frozenset(ASC_FAILURE_REASONS_ORDER)


class AscEmergenceQCError(ValueError):
    """Fail-closed domain error for ASC emergence-zone & ceramic wall-thickness QC."""


class AscPhiF06Error(AscEmergenceQCError, PhiF06GuardError):
    """Zero-echo PHI / DICOM / F06 / strict-dataclass guard violation in ASC QC."""


_MAX_COORD_MM = 1.0e50
_MAX_DIM_MM = 1.0e6
_MAX_VERTS = 500_000
_MAX_FACES = 1_000_000
_WELD_TOL_MM = 1.0e-9
_DEGEN_AREA_TOL_MM2 = 1.0e-12
_MIN_SIGNED_VOL_MM3 = 1.0e-9
_UNIT_TOL = 1.0e-6
_COLLINEAR_SIN_TOL = 1.0e-8
_CAP_EPS_MM = 1.0e-6
_COS_CAP_ALIGN = math.cos(math.radians(35.0))

_FORBIDDEN_ID_LITERALS: FrozenSet[str] = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
        "true",
        "false",
    }
)

_INT_SCALAR_TYPES = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)
_REAL_SCALAR_TYPES = frozenset(
    set(_INT_SCALAR_TYPES)
    | {
        float,
        np.float16,
        np.float32,
        np.float64,
    }
)


def _ulp_tol(thr: float) -> float:
    """Scale-aware ULP boundary tolerance ``1e-9 * max(1.0, abs(thr))``."""
    return 1.0e-9 * max(1.0, abs(thr))


def _clean_identifier(value: object, field_name: str) -> str:
    """Validate an identifier strictly via canonical ``ivn.phi_f06_guard`` (zero echo, zero regex duplication)."""
    try:
        cleaned = validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise AscPhiF06Error(str(exc)) from None
    if cleaned.casefold() in _FORBIDDEN_ID_LITERALS:
        raise AscPhiF06Error(f"{field_name}: FORBIDDEN_LITERAL_IDENTIFIER")
    return cleaned


def _strict_real(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    """Convert built-in/NumPy real scalar (excluding bool and subclasses) to finite Python ``float``."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise AscEmergenceQCError(f"{name}: expected finite real number (not bool)")
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise AscEmergenceQCError(f"{name}: expected 0D real numeric scalar")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise AscEmergenceQCError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _REAL_SCALAR_TYPES:
        raise AscEmergenceQCError(f"{name}: expected built-in int/float or standard NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise AscEmergenceQCError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out):
        raise AscEmergenceQCError(f"{name}: must be finite float64")
    if max_abs is not None and abs(out) > max_abs:
        raise AscEmergenceQCError(f"{name}: magnitude exceeds domain bound")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise AscEmergenceQCError(f"{name}: out of valid domain")
    return 0.0 if out == 0.0 else out


def _strict_exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    if type(value) is not float:
        raise AscEmergenceQCError(f"{name}: expected exact float")
    if not math.isfinite(value):
        raise AscEmergenceQCError(f"{name}: expected finite float")
    if max_abs is not None and abs(value) > max_abs:
        raise AscEmergenceQCError(f"{name}: magnitude exceeds domain bound")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise AscEmergenceQCError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _strict_exact_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise AscEmergenceQCError(f"{name}: expected exact int")
    if value < min_value:
        raise AscEmergenceQCError(f"{name}: integer below minimum {min_value}")
    return value


def _strict_vec3(
    raw: Any,
    name: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise AscEmergenceQCError(f"{name}: expected 3D real vector")
    if isinstance(raw, np.ndarray):
        if type(raw) is not np.ndarray:
            raise AscEmergenceQCError(f"{name}: ndarray subclasses are forbidden")
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise AscEmergenceQCError(f"{name}: expected 1D length-3 real array")
        if raw.dtype.kind not in "iuf":
            raise AscEmergenceQCError(f"{name}: expected numeric array dtype")
        items = raw.tolist()
        vals = [_strict_real(items[i], f"{name}[{i}]", max_abs=max_abs) for i in range(3)]
        return (vals[0], vals[1], vals[2])
    if not isinstance(raw, Iterable):
        raise AscEmergenceQCError(f"{name}: expected 3-element iterable")
    vals_list: List[float] = []
    for idx, item in enumerate(raw):
        if idx >= 3:
            raise AscEmergenceQCError(f"{name}: expected exactly 3 elements")
        vals_list.append(_strict_real(item, f"{name}[{idx}]", max_abs=max_abs))
    if len(vals_list) != 3:
        raise AscEmergenceQCError(f"{name}: expected exactly 3 elements")
    return (vals_list[0], vals_list[1], vals_list[2])


def _safe_unit_vec3(vec: Sequence[float], name: str) -> np.ndarray:
    """Max-scaled Euclidean normalization safe against ``1e200``..``1e308`` overflow."""
    x = float(vec[0])
    y = float(vec[1])
    z = float(vec[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise AscEmergenceQCError(f"{name}: non-finite direction vector")
    vmax = max(abs(x), abs(y), abs(z))
    if not math.isfinite(vmax) or vmax <= 1.0e-12:
        raise AscEmergenceQCError(f"{name}: degenerate zero or near-zero direction vector")
    sx = x / vmax
    sy = y / vmax
    sz = z / vmax
    sn = math.hypot(sx, sy, sz)
    if not math.isfinite(sn) or sn <= 0.5:
        raise AscEmergenceQCError(f"{name}: failed scaled vector normalization")
    ux = 0.0 if sx == 0.0 else (sx / sn)
    uy = 0.0 if sy == 0.0 else (sy / sn)
    uz = 0.0 if sz == 0.0 else (sz / sn)
    arr = np.array([ux, uy, uz], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise AscEmergenceQCError(f"{name}: non-finite unit vector")
    return arr


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            float(a[1] * b[2] - a[2] * b[1]),
            float(a[2] * b[0] - a[0] * b[2]),
            float(a[0] * b[1] - a[1] * b[0]),
        ],
        dtype=np.float64,
    )


def _project_unit_orthogonal(axis_hat: np.ndarray, target_hat: np.ndarray, name: str) -> np.ndarray:
    """Project ``target_hat`` orthogonal to ``axis_hat`` via cancellation-free double cross product."""
    c = _cross3(axis_hat, target_hat)
    sin_theta = math.hypot(float(c[0]), float(c[1]), float(c[2]))
    if not math.isfinite(sin_theta) or sin_theta <= _COLLINEAR_SIN_TOL:
        raise AscEmergenceQCError(f"{name}: cannot be collinear with implant_axis_lps")
    perp = _cross3(c, axis_hat)
    return _safe_unit_vec3((float(perp[0]), float(perp[1]), float(perp[2])), name)


@dataclass(frozen=True)
class AscImplantSiteSpec:
    """Explicit angulated screw-channel implant site specification in ``CBCT_LPS`` (mm).

    Contains zero hardcoded clinical or material limits. ``implant_axis_lps`` points coronally
    from ``platform_lps`` toward the crown emergence surface so that
    ``P_pivot = platform_lps + pivot_offset_coronal_mm * unit(implant_axis_lps)``.
    """

    site_id: str
    platform_lps: Tuple[float, float, float]
    implant_axis_lps: Tuple[float, float, float]
    facial_normal_lps: Tuple[float, float, float]
    screw_channel_radius_mm: float
    pivot_offset_coronal_mm: float
    asc_angle_deg: float
    asc_tilt_direction_lps: Optional[Tuple[float, float, float]] = None
    is_esthetic_zone: bool = True

    def __post_init__(self) -> None:
        if type(self) is not AscImplantSiteSpec:
            raise AscPhiF06Error("site_spec: INVALID_DATACLASS_DICT")
        _clean_identifier(self.site_id, "site_id")
        plat = _strict_vec3(self.platform_lps, "platform_lps", max_abs=_MAX_COORD_MM)
        imp_raw = _strict_vec3(self.implant_axis_lps, "implant_axis_lps", max_abs=None)
        fac_raw = _strict_vec3(self.facial_normal_lps, "facial_normal_lps", max_abs=None)
        imp_hat = _safe_unit_vec3(imp_raw, "implant_axis_lps")
        fac_hat = _safe_unit_vec3(fac_raw, "facial_normal_lps")
        _project_unit_orthogonal(imp_hat, fac_hat, "facial_normal_lps")

        rad = _strict_real(
            self.screw_channel_radius_mm,
            "screw_channel_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )
        piv_off = _strict_real(
            self.pivot_offset_coronal_mm,
            "pivot_offset_coronal_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        ang = _strict_real(
            self.asc_angle_deg,
            "asc_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if ang >= 90.0:
            raise AscEmergenceQCError("asc_angle_deg: must lie in [0.0, 90.0)")

        tilt_clean: Optional[Tuple[float, float, float]]
        if self.asc_tilt_direction_lps is None:
            tilt_clean = None
        else:
            tilt_clean = _strict_vec3(self.asc_tilt_direction_lps, "asc_tilt_direction_lps", max_abs=None)
            tilt_hat = _safe_unit_vec3(tilt_clean, "asc_tilt_direction_lps")
            _project_unit_orthogonal(imp_hat, tilt_hat, "asc_tilt_direction_lps")

        if type(self.is_esthetic_zone) is not bool:
            raise AscEmergenceQCError("is_esthetic_zone: must be exact bool")

        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "implant_axis_lps", imp_raw)
        object.__setattr__(self, "facial_normal_lps", fac_raw)
        object.__setattr__(self, "screw_channel_radius_mm", rad)
        object.__setattr__(self, "pivot_offset_coronal_mm", piv_off)
        object.__setattr__(self, "asc_angle_deg", ang)
        object.__setattr__(self, "asc_tilt_direction_lps", tilt_clean)
        AscImplantSiteSpec.validate(self)

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self,
                _SITE_SPEC_FIELDS,
                label="site_spec",
                expected_type=AscImplantSiteSpec,
            )
        except PhiF06GuardError as exc:
            raise AscPhiF06Error(str(exc)) from None

        _clean_identifier(raw["site_id"], "site_id")
        plat = raw["platform_lps"]
        if type(plat) is not tuple or len(plat) != 3:
            raise AscEmergenceQCError("platform_lps: expected 3-tuple of exact floats")
        for i in range(3):
            _strict_exact_float(plat[i], f"platform_lps[{i}]", max_abs=_MAX_COORD_MM)

        imp = raw["implant_axis_lps"]
        if type(imp) is not tuple or len(imp) != 3:
            raise AscEmergenceQCError("implant_axis_lps: expected 3-tuple of exact floats")
        imp_t = tuple(_strict_exact_float(imp[i], f"implant_axis_lps[{i}]", max_abs=None) for i in range(3))
        imp_hat = _safe_unit_vec3(imp_t, "implant_axis_lps")

        fac = raw["facial_normal_lps"]
        if type(fac) is not tuple or len(fac) != 3:
            raise AscEmergenceQCError("facial_normal_lps: expected 3-tuple of exact floats")
        fac_t = tuple(_strict_exact_float(fac[i], f"facial_normal_lps[{i}]", max_abs=None) for i in range(3))
        fac_hat = _safe_unit_vec3(fac_t, "facial_normal_lps")
        _project_unit_orthogonal(imp_hat, fac_hat, "facial_normal_lps")

        _strict_exact_float(
            raw["screw_channel_radius_mm"],
            "screw_channel_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )
        _strict_exact_float(
            raw["pivot_offset_coronal_mm"],
            "pivot_offset_coronal_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        ang = _strict_exact_float(
            raw["asc_angle_deg"],
            "asc_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if ang >= 90.0:
            raise AscEmergenceQCError("asc_angle_deg: must lie in [0.0, 90.0)")

        tilt = raw["asc_tilt_direction_lps"]
        if tilt is not None:
            if type(tilt) is not tuple or len(tilt) != 3:
                raise AscEmergenceQCError("asc_tilt_direction_lps: expected 3-tuple of exact floats or None")
            tilt_t = tuple(
                _strict_exact_float(tilt[i], f"asc_tilt_direction_lps[{i}]", max_abs=None) for i in range(3)
            )
            tilt_hat = _safe_unit_vec3(tilt_t, "asc_tilt_direction_lps")
            _project_unit_orthogonal(imp_hat, tilt_hat, "asc_tilt_direction_lps")

        if type(raw["is_esthetic_zone"]) is not bool:
            raise AscEmergenceQCError("is_esthetic_zone: expected exact bool")


_SITE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(AscImplantSiteSpec))


@dataclass(frozen=True)
class AscEmergenceThresholds:
    """Explicit caller-supplied ASC emergence & ceramic wall-thickness limits (zero defaults)."""

    max_allowed_asc_angle_deg: float
    min_facial_margin_from_incisal_mm: float
    min_ceramic_wall_thickness_mm: float
    max_exit_facial_cos: float
    min_channel_length_mm: float

    def __post_init__(self) -> None:
        if type(self) is not AscEmergenceThresholds:
            raise AscPhiF06Error("thresholds: INVALID_DATACLASS_DICT")
        max_ang = _strict_real(
            self.max_allowed_asc_angle_deg,
            "max_allowed_asc_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if max_ang >= 90.0:
            raise AscEmergenceQCError("max_allowed_asc_angle_deg: must lie in [0.0, 90.0)")
        min_fac = _strict_real(
            self.min_facial_margin_from_incisal_mm,
            "min_facial_margin_from_incisal_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        min_wall = _strict_real(
            self.min_ceramic_wall_thickness_mm,
            "min_ceramic_wall_thickness_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )
        max_cos = _strict_real(
            self.max_exit_facial_cos,
            "max_exit_facial_cos",
            allow_negative=True,
            allow_zero=True,
            max_abs=1.0,
        )
        min_len = _strict_real(
            self.min_channel_length_mm,
            "min_channel_length_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )
        object.__setattr__(self, "max_allowed_asc_angle_deg", max_ang)
        object.__setattr__(self, "min_facial_margin_from_incisal_mm", min_fac)
        object.__setattr__(self, "min_ceramic_wall_thickness_mm", min_wall)
        object.__setattr__(self, "max_exit_facial_cos", max_cos)
        object.__setattr__(self, "min_channel_length_mm", min_len)
        AscEmergenceThresholds.validate(self)

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self,
                _THRESHOLDS_FIELDS,
                label="thresholds",
                expected_type=AscEmergenceThresholds,
            )
        except PhiF06GuardError as exc:
            raise AscPhiF06Error(str(exc)) from None

        max_ang = _strict_exact_float(
            raw["max_allowed_asc_angle_deg"],
            "max_allowed_asc_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if max_ang >= 90.0:
            raise AscEmergenceQCError("max_allowed_asc_angle_deg: must lie in [0.0, 90.0)")
        _strict_exact_float(
            raw["min_facial_margin_from_incisal_mm"],
            "min_facial_margin_from_incisal_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        _strict_exact_float(
            raw["min_ceramic_wall_thickness_mm"],
            "min_ceramic_wall_thickness_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )
        _strict_exact_float(
            raw["max_exit_facial_cos"],
            "max_exit_facial_cos",
            allow_negative=True,
            allow_zero=True,
            max_abs=1.0,
        )
        _strict_exact_float(
            raw["min_channel_length_mm"],
            "min_channel_length_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )


_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(AscEmergenceThresholds))


def _exact_unit_tuple3(raw_val: Any, name: str) -> Tuple[float, float, float]:
    if type(raw_val) is not tuple or len(raw_val) != 3:
        raise AscEmergenceQCError(f"{name}: expected 3-tuple of exact unit floats")
    vals = tuple(_strict_exact_float(raw_val[i], f"{name}[{i}]", max_abs=2.0) for i in range(3))
    nrm = math.hypot(vals[0], vals[1], vals[2])
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise AscEmergenceQCError(f"{name}: expected unit vector")
    return vals


def _exact_coord_tuple3(raw_val: Any, name: str) -> Tuple[float, float, float]:
    if type(raw_val) is not tuple or len(raw_val) != 3:
        raise AscEmergenceQCError(f"{name}: expected 3-tuple of exact floats")
    return tuple(_strict_exact_float(raw_val[i], f"{name}[{i}]", max_abs=_MAX_COORD_MM) for i in range(3))


@dataclass(frozen=True)
class AscEmergenceQC:
    """Self-verifying ``SE(3)``-invariant ASC emergence-zone & ceramic wall-thickness QC record."""

    case_id: str
    site_id: str
    is_esthetic_zone: bool
    platform_lps: Tuple[float, float, float]
    pivot_lps: Tuple[float, float, float]
    implant_axis_lps: Tuple[float, float, float]
    asc_axis_lps: Tuple[float, float, float]
    facial_normal_lps: Tuple[float, float, float]
    screw_channel_radius_mm: float
    pivot_offset_coronal_mm: float
    asc_angle_deg: float
    max_allowed_asc_angle_deg: float
    min_facial_margin_from_incisal_mm: float
    min_ceramic_wall_thickness_mm: float
    max_exit_facial_cos: float
    min_channel_length_mm: float
    mesh_topology_valid: bool
    channel_exits_crown: bool
    n_welded_vertices: int
    n_crown_faces: int
    exit_point_lps: Optional[Tuple[float, float, float]]
    exit_normal_lps: Optional[Tuple[float, float, float]]
    exit_facial_cos: Optional[float]
    facial_incisal_margin_mm: Optional[float]
    channel_length_mm: Optional[float]
    min_wall_thickness_mm: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        AscEmergenceQC.validate(self)

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self,
                _ASC_QC_FIELDS,
                label="AscEmergenceQC",
                expected_type=AscEmergenceQC,
            )
        except PhiF06GuardError as exc:
            raise AscPhiF06Error(str(exc)) from None

        _clean_identifier(raw["case_id"], "case_id")
        _clean_identifier(raw["site_id"], "site_id")

        ev_tier = raw["evidence_tier"]
        rev_mode = raw["review_mode"]
        req_doc = raw["requires_doctor_confirmation"]
        if type(ev_tier) is not str or ev_tier != "ESTIMATED":
            raise AscEmergenceQCError("evidence_tier: must be exact 'ESTIMATED'")
        if type(rev_mode) is not str or rev_mode != "draft_ai":
            raise AscEmergenceQCError("review_mode: must be exact 'draft_ai'")
        if type(req_doc) is not bool or req_doc is not True:
            raise AscEmergenceQCError("requires_doctor_confirmation: must be True")

        is_est = raw["is_esthetic_zone"]
        if type(is_est) is not bool:
            raise AscEmergenceQCError("is_esthetic_zone: must be exact bool")

        plat = _exact_coord_tuple3(raw["platform_lps"], "platform_lps")
        piv = _exact_coord_tuple3(raw["pivot_lps"], "pivot_lps")
        imp = _exact_unit_tuple3(raw["implant_axis_lps"], "implant_axis_lps")
        asc = _exact_unit_tuple3(raw["asc_axis_lps"], "asc_axis_lps")
        fac = _exact_unit_tuple3(raw["facial_normal_lps"], "facial_normal_lps")

        imp_arr = np.array(imp, dtype=np.float64)
        asc_arr = np.array(asc, dtype=np.float64)
        fac_arr = np.array(fac, dtype=np.float64)
        c_if = _cross3(imp_arr, fac_arr)
        if math.hypot(float(c_if[0]), float(c_if[1]), float(c_if[2])) <= _COLLINEAR_SIN_TOL:
            raise AscEmergenceQCError("facial_normal_lps: collinear with implant_axis_lps")

        _strict_exact_float(
            raw["screw_channel_radius_mm"],
            "screw_channel_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )
        piv_off = _strict_exact_float(
            raw["pivot_offset_coronal_mm"],
            "pivot_offset_coronal_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        asc_ang = _strict_exact_float(
            raw["asc_angle_deg"],
            "asc_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if asc_ang >= 90.0:
            raise AscEmergenceQCError("asc_angle_deg: must lie in [0.0, 90.0)")

        # Algebraic check 1: pivot_lps == platform_lps + pivot_offset_coronal_mm * implant_axis_lps
        exp_piv = (
            plat[0] + piv_off * imp[0],
            plat[1] + piv_off * imp[1],
            plat[2] + piv_off * imp[2],
        )
        piv_scale = max(1.0, abs(plat[0]), abs(plat[1]), abs(plat[2]), piv_off)
        piv_err = math.hypot(piv[0] - exp_piv[0], piv[1] - exp_piv[1], piv[2] - exp_piv[2])
        if piv_err > 1.0e-6 * piv_scale:
            raise AscEmergenceQCError("pivot_lps: contradicts platform_lps + pivot_offset_coronal_mm * implant_axis_lps")

        # Algebraic check 2: angle(implant_axis_lps, asc_axis_lps) == asc_angle_deg
        c_ia = _cross3(imp_arr, asc_arr)
        sin_ia = math.hypot(float(c_ia[0]), float(c_ia[1]), float(c_ia[2]))
        cos_ia = float(imp_arr[0] * asc_arr[0] + imp_arr[1] * asc_arr[1] + imp_arr[2] * asc_arr[2])
        measured_ang = math.degrees(math.atan2(sin_ia, cos_ia))
        if abs(measured_ang - asc_ang) > 1.0e-5:
            raise AscEmergenceQCError("asc_axis_lps: geometric tilt angle contradicts asc_angle_deg")

        max_ang = _strict_exact_float(
            raw["max_allowed_asc_angle_deg"],
            "max_allowed_asc_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if max_ang >= 90.0:
            raise AscEmergenceQCError("max_allowed_asc_angle_deg: must lie in [0.0, 90.0)")
        min_fac = _strict_exact_float(
            raw["min_facial_margin_from_incisal_mm"],
            "min_facial_margin_from_incisal_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        min_wall_req = _strict_exact_float(
            raw["min_ceramic_wall_thickness_mm"],
            "min_ceramic_wall_thickness_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )
        max_cos_req = _strict_exact_float(
            raw["max_exit_facial_cos"],
            "max_exit_facial_cos",
            allow_negative=True,
            allow_zero=True,
            max_abs=1.0,
        )
        min_len_req = _strict_exact_float(
            raw["min_channel_length_mm"],
            "min_channel_length_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_DIM_MM,
        )

        topo_ok = raw["mesh_topology_valid"]
        exits_ok = raw["channel_exits_crown"]
        if type(topo_ok) is not bool:
            raise AscEmergenceQCError("mesh_topology_valid: expected exact bool")
        if type(exits_ok) is not bool:
            raise AscEmergenceQCError("channel_exits_crown: expected exact bool")

        n_wv = _strict_exact_int(raw["n_welded_vertices"], "n_welded_vertices", min_value=0)
        n_cf = _strict_exact_int(raw["n_crown_faces"], "n_crown_faces", min_value=0)

        status = raw["status"]
        passed = raw["passed"]
        if type(passed) is not bool:
            raise AscEmergenceQCError("passed: expected exact bool")
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise AscEmergenceQCError("status: expected exact 'PASS' or 'FAIL'")

        try:
            reasons = validate_closed_failure_reasons(
                raw["failure_reasons"],
                ASC_FAILURE_REASONS,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise AscPhiF06Error(str(exc)) from None

        angle_exceeded = asc_ang > max_ang + _ulp_tol(max_ang)
        exp_reasons: List[str] = []
        if angle_exceeded:
            exp_reasons.append("ASC_ANGLE_EXCEEDED")

        exit_pt_raw = raw["exit_point_lps"]
        exit_nrm_raw = raw["exit_normal_lps"]
        exit_cos_raw = raw["exit_facial_cos"]
        fac_mrg_raw = raw["facial_incisal_margin_mm"]
        ch_len_raw = raw["channel_length_mm"]
        min_wall_raw = raw["min_wall_thickness_mm"]

        if not topo_ok:
            if exits_ok is not False:
                raise AscEmergenceQCError("channel_exits_crown: must be False when mesh_topology_valid is False")
            if (
                exit_pt_raw is not None
                or exit_nrm_raw is not None
                or exit_cos_raw is not None
                or fac_mrg_raw is not None
                or ch_len_raw is not None
                or min_wall_raw is not None
            ):
                raise AscEmergenceQCError("measured metrics must all be None when mesh_topology_valid is False")
            exp_reasons.append("MESH_TOPOLOGY_INVALID")
        elif not exits_ok:
            if n_wv < 4 or n_cf < 4:
                raise AscEmergenceQCError("valid closed crown topology requires >= 4 welded vertices and >= 4 faces")
            if (
                exit_pt_raw is not None
                or exit_nrm_raw is not None
                or exit_cos_raw is not None
                or fac_mrg_raw is not None
                or ch_len_raw is not None
                or min_wall_raw is not None
            ):
                raise AscEmergenceQCError("measured metrics must all be None when channel_exits_crown is False")
            exp_reasons.append("CHANNEL_BLIND_OR_NO_EXIT")
        else:
            if n_wv < 4 or n_cf < 4:
                raise AscEmergenceQCError("valid closed crown topology requires >= 4 welded vertices and >= 4 faces")
            exit_pt = _exact_coord_tuple3(exit_pt_raw, "exit_point_lps")
            exit_nrm = _exact_unit_tuple3(exit_nrm_raw, "exit_normal_lps")
            exit_cos = _strict_exact_float(
                exit_cos_raw,
                "exit_facial_cos",
                allow_negative=True,
                allow_zero=True,
                max_abs=1.0,
            )
            fac_mrg = _strict_exact_float(
                fac_mrg_raw,
                "facial_incisal_margin_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_COORD_MM,
            )
            ch_len = _strict_exact_float(
                ch_len_raw,
                "channel_length_mm",
                allow_negative=False,
                allow_zero=False,
                max_abs=_MAX_COORD_MM,
            )
            min_wall = _strict_exact_float(
                min_wall_raw,
                "min_wall_thickness_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_COORD_MM,
            )

            # Algebraic check 3: exit_normal_lps must point outward along +asc_axis_lps
            dot_na = exit_nrm[0] * asc[0] + exit_nrm[1] * asc[1] + exit_nrm[2] * asc[2]
            if dot_na <= 1.0e-6:
                raise AscEmergenceQCError("exit_normal_lps: must have positive dot product with asc_axis_lps")

            # Algebraic check 4: exit_facial_cos == dot(exit_normal_lps, facial_normal_lps)
            exp_cos = max(-1.0, min(1.0, exit_nrm[0] * fac[0] + exit_nrm[1] * fac[1] + exit_nrm[2] * fac[2]))
            if abs(exit_cos - exp_cos) > 1.0e-6:
                raise AscEmergenceQCError("exit_facial_cos: contradicts dot(exit_normal_lps, facial_normal_lps)")

            # Algebraic check 5: exit_point_lps lies on forward ray pivot_lps + s * asc_axis_lps with s >= channel_length_mm
            dx = exit_pt[0] - piv[0]
            dy = exit_pt[1] - piv[1]
            dz = exit_pt[2] - piv[2]
            s_ray = dx * asc[0] + dy * asc[1] + dz * asc[2]
            ray_scale = max(1.0, abs(piv[0]), abs(piv[1]), abs(piv[2]), ch_len, abs(s_ray))
            if s_ray + 1.0e-6 * ray_scale < ch_len:
                raise AscEmergenceQCError("exit_point_lps: axial distance along asc_axis_lps < channel_length_mm")
            perp_x = dx - s_ray * asc[0]
            perp_y = dy - s_ray * asc[1]
            perp_z = dz - s_ray * asc[2]
            if math.hypot(perp_x, perp_y, perp_z) > 1.0e-5 * ray_scale:
                raise AscEmergenceQCError("exit_point_lps: does not lie on bore centerline ray from pivot_lps")

            if is_est and (
                exit_cos > max_cos_req + _ulp_tol(max_cos_req)
                or fac_mrg < min_fac - _ulp_tol(min_fac)
            ):
                exp_reasons.append("FACIAL_ESTHETIC_EXIT_VIOLATION")

            if min_wall < min_wall_req - _ulp_tol(min_wall_req):
                exp_reasons.append("RESTORATIVE_WALL_TOO_THIN")

            if ch_len < min_len_req - _ulp_tol(min_len_req):
                exp_reasons.append("CHANNEL_TOO_SHORT")

        exp_reasons_t = tuple(exp_reasons)
        exp_passed = len(exp_reasons_t) == 0
        exp_status = "PASS" if exp_passed else "FAIL"

        if reasons != exp_reasons_t or passed is not exp_passed or status != exp_status:
            raise AscEmergenceQCError(
                "AscEmergenceQC status/passed/failure_reasons contradict measured metrics and thresholds"
            )

        # Final nested JSON-type and PHI/F06 defense-in-depth check across raw fields.
        try:
            validate_clean_nested_payload(
                {
                    "case_id": raw["case_id"],
                    "site_id": raw["site_id"],
                    "status": status,
                    "evidence_tier": ev_tier,
                    "review_mode": rev_mode,
                    "failure_reasons": list(reasons),
                }
            )
        except PhiF06GuardError as exc:
            raise AscPhiF06Error(str(exc)) from None


_ASC_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(AscEmergenceQC))


def _sanitize_mesh_arrays(
    crown_vertices_lps: Any,
    crown_faces: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate finite ``(N >= 3, 3)`` float64 vertices and ``(M >= 1, 3)`` int64 faces fail-closed.

    Rejects ``None``, ``bool``, ``str``, ``ndarray`` subclasses, ``object``/boolean/complex dtypes
    containing invalid scalars, ``NaN``, ``Inf``, ``|coord| > 1e50`` (including ``1e200`` and
    ``10**400``), negative or out-of-range face indices, and unbounded generators.
    """
    if crown_vertices_lps is None or isinstance(
        crown_vertices_lps, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise AscEmergenceQCError("crown_vertices_lps: expected 2D (N, 3) finite real coordinate array")
    if crown_faces is None or isinstance(
        crown_faces, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise AscEmergenceQCError("crown_faces: expected 2D (M, 3) integer triangle index array")

    if isinstance(crown_vertices_lps, np.ndarray):
        if type(crown_vertices_lps) is not np.ndarray:
            raise AscEmergenceQCError("crown_vertices_lps: ndarray subclasses are forbidden")
        if (
            crown_vertices_lps.ndim != 2
            or crown_vertices_lps.shape[1] != 3
            or crown_vertices_lps.shape[0] < 3
            or crown_vertices_lps.shape[0] > _MAX_VERTS
        ):
            raise AscEmergenceQCError("crown_vertices_lps: expected shape (3 <= N <= 500000, 3)")
        if crown_vertices_lps.dtype == bool or crown_vertices_lps.dtype.kind == "b":
            raise AscEmergenceQCError("crown_vertices_lps: boolean dtype is forbidden")
        if crown_vertices_lps.dtype == object:
            flat_v = [_strict_real(x, "crown_vertices_lps", max_abs=_MAX_COORD_MM) for x in crown_vertices_lps.ravel()]
            V = np.asarray(flat_v, dtype=np.float64).reshape(crown_vertices_lps.shape)
        elif crown_vertices_lps.dtype.kind in "iuf":
            with np.errstate(over="ignore", invalid="ignore"):
                V = np.asarray(crown_vertices_lps, dtype=np.float64)
        else:
            raise AscEmergenceQCError("crown_vertices_lps: expected real numeric dtype")
    else:
        if not isinstance(crown_vertices_lps, Iterable):
            raise AscEmergenceQCError("crown_vertices_lps: expected sequence of 3D coordinates")
        v_rows: List[Tuple[float, float, float]] = []
        for idx, row in enumerate(crown_vertices_lps):
            if idx >= _MAX_VERTS:
                raise AscEmergenceQCError("crown_vertices_lps: exceeds maximum vertex count")
            v_rows.append(_strict_vec3(row, f"crown_vertices_lps[{idx}]", max_abs=_MAX_COORD_MM))
        if len(v_rows) < 3:
            raise AscEmergenceQCError("crown_vertices_lps: requires at least 3 vertices")
        V = np.asarray(v_rows, dtype=np.float64)

    if not np.all(np.isfinite(V)) or float(np.max(np.abs(V))) > _MAX_COORD_MM:
        raise AscEmergenceQCError("crown_vertices_lps: contains non-finite or out-of-range (>1e50) coordinates")

    n_verts = int(V.shape[0])

    if isinstance(crown_faces, np.ndarray):
        if type(crown_faces) is not np.ndarray:
            raise AscEmergenceQCError("crown_faces: ndarray subclasses are forbidden")
        if (
            crown_faces.ndim != 2
            or crown_faces.shape[1] != 3
            or crown_faces.shape[0] < 1
            or crown_faces.shape[0] > _MAX_FACES
        ):
            raise AscEmergenceQCError("crown_faces: expected shape (1 <= M <= 1000000, 3)")
        if crown_faces.dtype == bool or crown_faces.dtype.kind == "b":
            raise AscEmergenceQCError("crown_faces: boolean dtype is forbidden")
        if crown_faces.dtype == object:
            flat_f: List[int] = []
            for item in crown_faces.ravel():
                if isinstance(item, (bool, np.bool_)) or type(item) not in _INT_SCALAR_TYPES:
                    raise AscEmergenceQCError("crown_faces: expected exact integer indices")
                iv = int(item)
                if iv < 0 or iv >= n_verts:
                    raise AscEmergenceQCError("crown_faces: vertex index out of range")
                flat_f.append(iv)
            F = np.asarray(flat_f, dtype=np.int64).reshape(crown_faces.shape)
        elif crown_faces.dtype.kind == "u":
            if int(np.max(crown_faces)) >= n_verts:
                raise AscEmergenceQCError("crown_faces: unsigned vertex index out of range")
            F = np.asarray(crown_faces, dtype=np.int64)
        elif crown_faces.dtype.kind == "i":
            if int(np.min(crown_faces)) < 0 or int(np.max(crown_faces)) >= n_verts:
                raise AscEmergenceQCError("crown_faces: vertex index out of range")
            F = np.asarray(crown_faces, dtype=np.int64)
        else:
            raise AscEmergenceQCError("crown_faces: expected integer dtype (float/non-int forbidden)")
    else:
        if not isinstance(crown_faces, Iterable):
            raise AscEmergenceQCError("crown_faces: expected sequence of triangle index triples")
        f_rows: List[Tuple[int, int, int]] = []
        for idx, row in enumerate(crown_faces):
            if idx >= _MAX_FACES:
                raise AscEmergenceQCError("crown_faces: exceeds maximum face count")
            if row is None or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
                raise AscEmergenceQCError(f"crown_faces[{idx}]: expected 3-integer sequence")
            if not isinstance(row, Iterable):
                raise AscEmergenceQCError(f"crown_faces[{idx}]: expected 3-integer iterable")
            tri_idx: List[int] = []
            for j, elem in enumerate(row):
                if j >= 3:
                    raise AscEmergenceQCError(f"crown_faces[{idx}]: expected exactly 3 vertex indices")
                if isinstance(elem, (bool, np.bool_)) or type(elem) not in _INT_SCALAR_TYPES:
                    raise AscEmergenceQCError(f"crown_faces[{idx}][{j}]: expected exact integer index")
                iv = int(elem)
                if iv < 0 or iv >= n_verts:
                    raise AscEmergenceQCError(f"crown_faces[{idx}][{j}]: vertex index out of range")
                tri_idx.append(iv)
            if len(tri_idx) != 3:
                raise AscEmergenceQCError(f"crown_faces[{idx}]: expected exactly 3 vertex indices")
            f_rows.append((tri_idx[0], tri_idx[1], tri_idx[2]))
        if not f_rows:
            raise AscEmergenceQCError("crown_faces: requires at least 1 triangle")
        F = np.asarray(f_rows, dtype=np.int64)

    return V, F


def _weld_and_validate_closed_crown_mesh(
    V: np.ndarray,
    F: np.ndarray,
    platform_arr: np.ndarray,
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """Weld coincident vertices (``SE(3)``-invariant) and validate full closed outward manifold topology.

    Returns ``(is_valid, V_rel_welded, F_welded)`` where ``V_rel_welded = V_welded - platform_arr``.
    Rejects (returns ``is_valid=False``):
    - < 4 faces or < 4 welded vertices,
    - pre- or post-weld duplicate vertex indices per triangle or zero-area triangles,
    - open boundary edges (``count == 1``), non-manifold edges (``count > 2``),
    - duplicate directed half-edges (inconsistent orientation / Möbius / flipped face),
    - pinch-point non-manifold vertices (multiple disconnected face cycles sharing one vertex),
    - multiple disconnected surface components (``n_components != 1``),
    - inverted / zero-volume shell (``signed_volume <= 1e-9``), including unwelded STL-soup inverted shells,
    - folded / piercing / coplanar-overlapping self-intersecting shells.
    """
    if F.shape[0] < 4:
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Pre-weld duplicate index check
    if bool(np.any((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2]))):
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Shift to platform-relative coordinates BEFORE distances/areas/welding for SE(3) 1000 mm invariance.
    V_rel = np.asarray(V - platform_arr[None, :], dtype=np.float64)
    if not np.all(np.isfinite(V_rel)):
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Pre-weld zero-area check
    raw_tri = V_rel[F]
    raw_cross = np.cross(raw_tri[:, 1] - raw_tri[:, 0], raw_tri[:, 2] - raw_tri[:, 0])
    raw_areas = 0.5 * np.linalg.norm(raw_cross, axis=1)
    if not np.all(np.isfinite(raw_areas)) or bool(np.any(raw_areas <= _DEGEN_AREA_TOL_MM2)):
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Restrict to referenced vertices before Euclidean cKDTree welding so stray unreferenced points cannot perturb indices.
    used_orig, F_compact = np.unique(F.ravel(), return_inverse=True)
    F_compact = F_compact.reshape(-1, 3).astype(np.int64)
    V_used = V_rel[used_orig]
    n_used = int(V_used.shape[0])
    if n_used < 4:
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # SE(3)-invariant Euclidean vertex welding (r = 1e-9 mm).
    tree = cKDTree(V_used)
    pairs = tree.query_pairs(r=_WELD_TOL_MM, output_type="ndarray")
    if len(pairs) == 0:
        V_w = V_used
        F_w = F_compact
    else:
        parent = list(range(n_used))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a_idx, b_idx in pairs.tolist():
            ra, rb = _find(int(a_idx)), _find(int(b_idx))
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        roots = np.array([_find(i) for i in range(n_used)], dtype=np.int64)
        uniq_roots, remap = np.unique(roots, return_inverse=True)
        n_w = int(len(uniq_roots))
        if n_w < 4:
            return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

        counts = np.bincount(remap, minlength=n_w).astype(np.float64)
        V_w = np.zeros((n_w, 3), dtype=np.float64)
        for col in range(3):
            V_w[:, col] = np.bincount(remap, weights=V_used[:, col], minlength=n_w) / counts
        F_w = remap[F_compact].astype(np.int64)

    n_verts_w = int(V_w.shape[0])
    n_faces_w = int(F_w.shape[0])
    if n_verts_w < 4 or n_faces_w < 4:
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Post-weld degenerate / collapsed face check
    if bool(np.any((F_w[:, 0] == F_w[:, 1]) | (F_w[:, 1] == F_w[:, 2]) | (F_w[:, 0] == F_w[:, 2]))):
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    tri_w = V_w[F_w]
    cross_w = np.cross(tri_w[:, 1] - tri_w[:, 0], tri_w[:, 2] - tri_w[:, 0])
    areas_w = 0.5 * np.linalg.norm(cross_w, axis=1)
    if not np.all(np.isfinite(areas_w)) or bool(np.any(areas_w <= _DEGEN_AREA_TOL_MM2)):
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Half-edge & undirected edge manifoldness + consistent winding check:
    # Every directed half-edge (u -> v) must appear once, and its reverse (v -> u) must also appear once.
    half_edge_owner: Dict[Tuple[int, int], int] = {}
    vert_incident_faces: List[List[int]] = [[] for _ in range(n_verts_w)]
    f_list = F_w.tolist()
    for f_idx, (i0, i1, i2) in enumerate(f_list):
        vert_incident_faces[i0].append(f_idx)
        vert_incident_faces[i1].append(f_idx)
        vert_incident_faces[i2].append(f_idx)
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            he = (u, v)
            if he in half_edge_owner:
                return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
            half_edge_owner[he] = f_idx

    # Closed watertight opposite half-edge pairing + face adjacency
    face_adj: List[List[int]] = [[] for _ in range(n_faces_w)]
    for (u, v), f_idx in half_edge_owner.items():
        opp_f = half_edge_owner.get((v, u))
        if opp_f is None:
            return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
        face_adj[f_idx].append(opp_f)

    # Vertex 2-manifoldness check (reject hourglass / pinch-vertex non-manifolds)
    for v_idx, inc_faces in enumerate(vert_incident_faces):
        if not inc_faces:
            continue
        inc_set: Set[int] = set(inc_faces)
        # Walk face cycle around v_idx via directed half-edges incident to v_idx
        start_f = inc_faces[0]
        seen_v_faces: Set[int] = {start_f}
        q_vf: deque[int] = deque([start_f])
        while q_vf:
            cf = q_vf.popleft()
            a0, a1, a2 = f_list[cf]
            for eu, ev in ((a0, a1), (a1, a2), (a2, a0)):
                if eu == v_idx or ev == v_idx:
                    nf = half_edge_owner[(ev, eu)]
                    if nf in inc_set and nf not in seen_v_faces:
                        seen_v_faces.add(nf)
                        q_vf.append(nf)
        if len(seen_v_faces) != len(inc_set):
            return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Single connected component check
    visited = [False] * n_faces_w
    visited[0] = True
    bfs: deque[int] = deque([0])
    n_visited = 1
    while bfs:
        cur = bfs.popleft()
        for nb in face_adj[cur]:
            if not visited[nb]:
                visited[nb] = True
                n_visited += 1
                bfs.append(nb)
    if n_visited != n_faces_w:
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Cancellation-free local centroid-shifted signed volume check (rejects inverted shells!)
    c_mesh = np.mean(V_w, axis=0, dtype=np.float64)
    t_shifted = V_w[F_w] - c_mesh[None, None, :]
    tet_vols = np.einsum(
        "ij,ij->i",
        t_shifted[:, 0],
        np.cross(t_shifted[:, 1] - t_shifted[:, 0], t_shifted[:, 2] - t_shifted[:, 0]),
    )
    signed_vol = math.fsum(float(x) for x in tet_vols.tolist()) / 6.0
    if not math.isfinite(signed_vol) or signed_vol <= _MIN_SIGNED_VOL_MM3:
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    # Exact Möller + coplanar-patch self-intersection check on centered welded mesh (deterministic NumPy backend)
    try:
        n_self_hits, _ = self_intersections(V_w, F_w, check_patch=True, backend="numpy")
    except ValueError:
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    if n_self_hits > 0:
        return False, np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    return True, V_w, F_w


def _sos_edge_sign_at_origin(
    u_idx: int,
    v_idx: int,
    xu: float,
    yu: float,
    xv: float,
    yv: float,
) -> int:
    """Exact Edelsbrunner-Mücke SoS sign of ``det([[x_A - eps, x_B - eps], [y_A - eps^2, y_B - eps^2]])`` as ``eps -> 0+``.

    Evaluates canonically on ``(min(u, v), max(u, v))`` and flips sign when ``u > v`` so shared
    manifold edges have bit-exact opposite signs across adjacent triangles.
    """
    flip = 1
    if u_idx > v_idx:
        u_idx, v_idx = v_idx, u_idx
        xu, xv = xv, xu
        yu, yv = yv, yu
        flip = -1

    c0_f = xu * yv - yu * xv
    scale = max(abs(xu), abs(yu), abs(xv), abs(yv))
    bound = 64.0 * np.finfo(np.float64).eps * (scale * scale)
    if abs(c0_f) > bound:
        return flip if c0_f > 0.0 else -flip

    fxu, fyu = Fraction(xu), Fraction(yu)
    fxv, fyv = Fraction(xv), Fraction(yv)
    c0 = fxu * fyv - fyu * fxv
    if c0 != 0:
        return flip if c0 > 0 else -flip
    c1 = fyu - fyv
    if c1 != 0:
        return flip if c1 > 0 else -flip
    c2 = fxv - fxu
    if c2 != 0:
        return flip if c2 > 0 else -flip
    return 0


def _trace_bore_centerline_intervals(
    V_bore: np.ndarray,
    F_w: np.ndarray,
) -> List[Tuple[float, float, int, int]]:
    """Trace line ``(x=0, y=0, s in R)`` through closed outward 2-manifold ``(V_bore, F_w)``.

    Returns disjoint interior intervals ``[(s_enter, s_exit, f_enter, f_exit), ...]`` sorted by ``s``.
    """
    tri_xy = V_bore[F_w][:, :, :2]
    min_xy = np.min(tri_xy, axis=1)
    max_xy = np.max(tri_xy, axis=1)
    # Candidate triangles whose 2D AABB contains (0, 0) (with 1e-12 slack for SoS eps -> 0+)
    cand_ids = np.flatnonzero(
        (min_xy[:, 0] <= 1.0e-12)
        & (max_xy[:, 0] >= -1.0e-12)
        & (min_xy[:, 1] <= 1.0e-12)
        & (max_xy[:, 1] >= -1.0e-12)
    )
    if len(cand_ids) == 0:
        return []

    crossings: List[Tuple[float, int, int]] = []  # (s_hit, sign (+1 exit / -1 enter), face_idx)
    for f_id in cand_ids.tolist():
        i0, i1, i2 = int(F_w[f_id, 0]), int(F_w[f_id, 1]), int(F_w[f_id, 2])
        x0, y0, z0 = float(V_bore[i0, 0]), float(V_bore[i0, 1]), float(V_bore[i0, 2])
        x1, y1, z1 = float(V_bore[i1, 0]), float(V_bore[i1, 1]), float(V_bore[i1, 2])
        x2, y2, z2 = float(V_bore[i2, 0]), float(V_bore[i2, 1]), float(V_bore[i2, 2])

        # Skip strictly vertical triangles (zero 2D projected area in exact arithmetic)
        det_f = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        sc = max(abs(x0), abs(y0), abs(x1), abs(y1), abs(x2), abs(y2))
        if abs(det_f) <= 64.0 * np.finfo(np.float64).eps * (sc * sc):
            det_exact = (Fraction(x1) - Fraction(x0)) * (Fraction(y2) - Fraction(y0)) - (
                Fraction(y1) - Fraction(y0)
            ) * (Fraction(x2) - Fraction(x0))
            if det_exact == 0:
                continue

        s01 = _sos_edge_sign_at_origin(i0, i1, x0, y0, x1, y1)
        if s01 == 0:
            continue
        s12 = _sos_edge_sign_at_origin(i1, i2, x1, y1, x2, y2)
        if s12 != s01:
            continue
        s20 = _sos_edge_sign_at_origin(i2, i0, x2, y2, x0, y0)
        if s20 != s01:
            continue

        # Exact plane evaluation at (0, 0)
        w0 = x1 * y2 - y1 * x2
        w1 = x2 * y0 - y2 * x0
        w2 = x0 * y1 - y0 * x1
        denom = w0 + w1 + w2
        if abs(denom) > 64.0 * np.finfo(np.float64).eps * (sc * sc):
            s_hit = (w0 * z0 + w1 * z1 + w2 * z2) / denom
        else:
            fw0 = Fraction(x1) * Fraction(y2) - Fraction(y1) * Fraction(x2)
            fw1 = Fraction(x2) * Fraction(y0) - Fraction(y2) * Fraction(x0)
            fw2 = Fraction(x0) * Fraction(y1) - Fraction(y0) * Fraction(x1)
            fden = fw0 + fw1 + fw2
            if fden == 0:
                continue
            s_hit = float((fw0 * Fraction(z0) + fw1 * Fraction(z1) + fw2 * Fraction(z2)) / fden)

        crossings.append((float(s_hit), int(s01), int(f_id)))

    if not crossings:
        return []

    # Sort by s_hit, breaking exact ties so entry (-1) precedes exit (+1) on positive intervals
    crossings.sort(key=lambda item: (item[0], item[1]))
    if len(crossings) % 2 != 0:
        return []

    intervals: List[Tuple[float, float, int, int]] = []
    for k in range(0, len(crossings), 2):
        s_en, sgn_en, f_en = crossings[k]
        s_ex, sgn_ex, f_ex = crossings[k + 1]
        if sgn_en != -1 or sgn_ex != 1:
            return []
        if s_ex - s_en > 1.0e-12:
            intervals.append((s_en, s_ex, f_en, f_ex))
    return intervals


def _point_triangle_dist3d_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Exact 3D squared Euclidean distance from point ``p`` to triangle ``(a, b, c)`` (Ericson §5.1.5)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.dot(ap, ap))

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.dot(bp, bp))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        diff = p - (a + v * ab)
        return float(np.dot(diff, diff))

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.dot(cp, cp))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        diff = p - (a + w * ac)
        return float(np.dot(diff, diff))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        diff = p - (b + w * (c - b))
        return float(np.dot(diff, diff))

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    diff = p - (a + ab * v + ac * w)
    return float(np.dot(diff, diff))


def _angle_weighted_surface_normal_bore(
    p_hit_bore: np.ndarray,
    V_bore: np.ndarray,
    F_w: np.ndarray,
    face_normals_bore: np.ndarray,
    fallback_face_id: int,
    *,
    exiting: bool,
) -> np.ndarray:
    """Compute rotation- & triangulation-invariant Baerentzen-Aanaes angle-weighted pseudonormal at ``p_hit_bore``."""
    sign_dir = 1.0 if exiting else -1.0
    tol_dist = 1.0e-8
    tol_sq = tol_dist * tol_dist

    tri_all = V_bore[F_w]
    lo = np.min(tri_all, axis=1) - tol_dist
    hi = np.max(tri_all, axis=1) + tol_dist
    box_mask = (
        (lo[:, 0] <= p_hit_bore[0])
        & (hi[:, 0] >= p_hit_bore[0])
        & (lo[:, 1] <= p_hit_bore[1])
        & (hi[:, 1] >= p_hit_bore[1])
        & (lo[:, 2] <= p_hit_bore[2])
        & (hi[:, 2] >= p_hit_bore[2])
        & ((face_normals_bore[:, 2] * sign_dir) > 1.0e-9)
    )
    cand_faces: List[int] = []
    for fid in np.flatnonzero(box_mask).tolist():
        t = tri_all[fid]
        if _point_triangle_dist3d_sq(p_hit_bore, t[0], t[1], t[2]) <= tol_sq:
            cand_faces.append(int(fid))

    if not cand_faces:
        n_fb = face_normals_bore[fallback_face_id]
        return _safe_unit_vec3((float(n_fb[0]), float(n_fb[1]), float(n_fb[2])), "surface_normal")
    if len(cand_faces) == 1:
        n_only = face_normals_bore[cand_faces[0]]
        return _safe_unit_vec3((float(n_only[0]), float(n_only[1]), float(n_only[2])), "surface_normal")

    # Check if p_hit_bore lies on a shared vertex
    hit_vert_id: Optional[int] = None
    for fid in cand_faces:
        for vid in F_w[fid].tolist():
            dv = V_bore[vid] - p_hit_bore
            if float(np.dot(dv, dv)) <= tol_sq:
                hit_vert_id = int(vid)
                break
        if hit_vert_id is not None:
            break

    accum = np.zeros(3, dtype=np.float64)
    if hit_vert_id is not None:
        for fid in cand_faces:
            i0, i1, i2 = int(F_w[fid, 0]), int(F_w[fid, 1]), int(F_w[fid, 2])
            if i0 == hit_vert_id:
                va, vb, vc = V_bore[i0], V_bore[i1], V_bore[i2]
            elif i1 == hit_vert_id:
                va, vb, vc = V_bore[i1], V_bore[i2], V_bore[i0]
            elif i2 == hit_vert_id:
                va, vb, vc = V_bore[i2], V_bore[i0], V_bore[i1]
            else:
                accum += math.pi * face_normals_bore[fid]
                continue
            e1 = _safe_unit_vec3(tuple((vb - va).tolist()), "tip_e1")
            e2 = _safe_unit_vec3(tuple((vc - va).tolist()), "tip_e2")
            cr = _cross3(e1, e2)
            tip_angle = math.atan2(
                math.hypot(float(cr[0]), float(cr[1]), float(cr[2])),
                float(np.dot(e1, e2)),
            )
            accum += tip_angle * face_normals_bore[fid]
    else:
        for fid in cand_faces:
            accum += math.pi * face_normals_bore[fid]

    return _safe_unit_vec3((float(accum[0]), float(accum[1]), float(accum[2])), "surface_normal")


def _clip_polygon_halfspace(
    poly: List[Tuple[float, float, float]],
    eval_fn_vals: List[float],
) -> List[Tuple[float, float, float]]:
    """Sutherland-Hodgman 3D convex polygon clip to ``g(p) <= 0`` with symmetric endpoint interpolation."""
    n = len(poly)
    if n == 0:
        return []
    out: List[Tuple[float, float, float]] = []
    for idx in range(n):
        nxt = (idx + 1) % n
        pa, pb = poly[idx], poly[nxt]
        da, db = eval_fn_vals[idx], eval_fn_vals[nxt]
        a_in = da <= 0.0
        b_in = db <= 0.0
        if a_in:
            out.append(pa)
        if a_in != b_in and (n > 1 or idx == 0):
            # Canonical inside -> outside interpolation keeps shared-edge crossings bit-identical
            if a_in:
                p_in, d_in, p_out, d_out = pa, da, pb, db
            else:
                p_in, d_in, p_out, d_out = pb, db, pa, da
            denom = d_out - d_in
            t = 0.0 if denom <= 0.0 else max(0.0, min(1.0, (-d_in) / denom))
            out.append(
                (
                    p_in[0] + t * (p_out[0] - p_in[0]),
                    p_in[1] + t * (p_out[1] - p_in[1]),
                    p_in[2] + t * (p_out[2] - p_in[2]),
                )
            )
    return out


def _clip_poly_by_linear(
    poly: List[Tuple[float, float, float]],
    nx: float,
    ny: float,
    ns: float,
    offset: float,
) -> List[Tuple[float, float, float]]:
    """Clip 3D polygon to ``nx*x + ny*y + ns*s + offset <= 0``."""
    if not poly:
        return []
    vals = [nx * p[0] + ny * p[1] + ns * p[2] + offset for p in poly]
    if all(v > 0.0 for v in vals):
        return []
    if all(v <= 0.0 for v in vals):
        return poly
    return _clip_polygon_halfspace(poly, vals)


def _min_radial_dist_origin_to_convex_poly_xy(poly: List[Tuple[float, float, float]]) -> float:
    """Exact minimum 2D Euclidean distance from ``(0, 0)`` to the XY projection of convex 3D polygon ``poly``."""
    k = len(poly)
    if k == 0:
        return float("inf")
    if k == 1:
        return math.hypot(poly[0][0], poly[0][1])

    if k >= 3:
        # Check if (0, 0) lies inside the 2D convex projection
        area2 = 0.0
        all_nonneg = True
        all_nonpos = True
        for i in range(k):
            x0, y0, _ = poly[i]
            x1, y1, _ = poly[(i + 1) % k]
            cr = x0 * y1 - y0 * x1
            area2 += cr
            if cr < -1.0e-14:
                all_nonneg = False
            if cr > 1.0e-14:
                all_nonpos = False
        if abs(area2) > 1.0e-14 and (all_nonneg or all_nonpos):
            return 0.0

    best_sq = float("inf")
    n_edges = 1 if k == 2 else k
    for i in range(n_edges):
        ax, ay, _ = poly[i]
        bx, by, _ = poly[(i + 1) % k]
        dx = bx - ax
        dy = by - ay
        len_sq = dx * dx + dy * dy
        if len_sq <= 1.0e-24:
            d_sq = ax * ax + ay * ay
        else:
            t = -(ax * dx + ay * dy) / len_sq
            if t <= 0.0:
                qx, qy = ax, ay
            elif t >= 1.0:
                qx, qy = bx, by
            else:
                qx = ax + t * dx
                qy = ay + t * dy
            d_sq = qx * qx + qy * qy
        if d_sq < best_sq:
            best_sq = d_sq
    return math.sqrt(max(0.0, best_sq))


def _estimate_aperture_sagitta(
    V_bore: np.ndarray,
    F_w: np.ndarray,
    face_normals_bore: np.ndarray,
    cap_pt_bore: Tuple[float, float, float],
    cap_nrm_bore: np.ndarray,
    *,
    bore_radius_mm: float,
    channel_len_mm: float,
    exiting: bool,
) -> float:
    """Measure local convex-dome sagitta of aperture-aligned cap triangles within ``r <= 2 * R_bore``.

    Returns ``_CAP_EPS_MM`` (``1e-6 mm``) on any flat or concave cap/fossa plane, and caps the sagitta
    to ``<= min(0.5 * bore_radius_mm, 0.25 * channel_len_mm)`` on curved domes.
    """
    r_probe = 2.0 * bore_radius_mm
    nx, ny, ns = float(cap_nrm_bore[0]), float(cap_nrm_bore[1]), float(cap_nrm_bore[2])
    c_dot_p = nx * cap_pt_bore[0] + ny * cap_pt_bore[1] + ns * cap_pt_bore[2]
    axis_sign = 1.0 if exiting else -1.0

    align = face_normals_bore @ cap_nrm_bore
    cand_mask = (align >= _COS_CAP_ALIGN) & ((face_normals_bore[:, 2] * axis_sign) > 0.5)
    cand_ids = np.flatnonzero(cand_mask)
    if len(cand_ids) == 0:
        return _CAP_EPS_MM

    max_drop = 0.0
    s_cap = cap_pt_bore[2]
    s_window = max(bore_radius_mm * 2.0, 0.35 * channel_len_mm)
    for fid in cand_ids.tolist():
        p0 = tuple(float(v) for v in V_bore[F_w[fid, 0]])
        p1 = tuple(float(v) for v in V_bore[F_w[fid, 1]])
        p2 = tuple(float(v) for v in V_bore[F_w[fid, 2]])
        # Quick AABB filter in (x, y, s) around the aperture
        if (
            min(p0[0], p1[0], p2[0]) > r_probe
            or max(p0[0], p1[0], p2[0]) < -r_probe
            or min(p0[1], p1[1], p2[1]) > r_probe
            or max(p0[1], p1[1], p2[1]) < -r_probe
            or min(p0[2], p1[2], p2[2]) > s_cap + s_window
            or max(p0[2], p1[2], p2[2]) < s_cap - s_window
        ):
            continue
        # Clip triangle to axial proximity and square box [-r_probe, r_probe]^2 around bore
        poly: List[Tuple[float, float, float]] = [p0, p1, p2]
        poly = _clip_poly_by_linear(poly, 1.0, 0.0, 0.0, -r_probe)
        poly = _clip_poly_by_linear(poly, -1.0, 0.0, 0.0, -r_probe)
        poly = _clip_poly_by_linear(poly, 0.0, 1.0, 0.0, -r_probe)
        poly = _clip_poly_by_linear(poly, 0.0, -1.0, 0.0, -r_probe)
        if not poly:
            continue
        if _min_radial_dist_origin_to_convex_poly_xy(poly) > r_probe:
            continue
        for vx, vy, vs in poly:
            r_v = math.hypot(vx, vy)
            if r_v <= r_probe + 1.0e-9:
                # Drop below tangent plane along -cap_nrm_bore
                drop = -(nx * vx + ny * vy + ns * vs - c_dot_p)
                if drop > max_drop:
                    max_drop = drop

    cap_limit = min(0.5 * bore_radius_mm, 0.25 * channel_len_mm)
    return min(max_drop, cap_limit) + _CAP_EPS_MM


def _has_coronal_screwdriver_obstruction(
    V_bore: np.ndarray,
    F_w: np.ndarray,
    s_out: float,
    exit_nrm_bore: np.ndarray,
    bore_radius_mm: float,
) -> bool:
    """Return True if an overhanging crown structure above the exit aperture blocks cylindrical screwdriver access."""
    cos_exit = float(exit_nrm_bore[2])
    sin_exit = math.hypot(float(exit_nrm_bore[0]), float(exit_nrm_bore[1]))
    tan_exit = sin_exit / max(cos_exit, 1.0e-6)
    s_clear = s_out + bore_radius_mm * tan_exit + 1.0e-4
    nx, ny, ns = float(exit_nrm_bore[0]), float(exit_nrm_bore[1]), float(exit_nrm_bore[2])
    plane_offset = -(ns * s_out + 0.25 * bore_radius_mm)

    tri_all = V_bore[F_w]
    s_max_tri = np.max(tri_all[:, :, 2], axis=1)
    cand_ids = np.flatnonzero(s_max_tri > s_clear)
    r_inner = max(0.0, bore_radius_mm - 1.0e-5)
    for fid in cand_ids.tolist():
        poly: List[Tuple[float, float, float]] = [
            tuple(float(v) for v in V_bore[F_w[fid, 0]]),
            tuple(float(v) for v in V_bore[F_w[fid, 1]]),
            tuple(float(v) for v in V_bore[F_w[fid, 2]]),
        ]
        # Keep points strictly coronal to s_clear AND strictly outside the exit plane
        poly = _clip_poly_by_linear(poly, 0.0, 0.0, -1.0, s_clear)
        poly = _clip_poly_by_linear(poly, -nx, -ny, -ns, -plane_offset)
        if poly and _min_radial_dist_origin_to_convex_poly_xy(poly) < r_inner:
            return True
    return False


def _compute_continuous_min_wall_thickness(
    V_bore: np.ndarray,
    F_w: np.ndarray,
    face_normals_bore: np.ndarray,
    *,
    s_in: float,
    s_out: float,
    has_entry_surface: bool,
    entry_nrm_bore: Optional[np.ndarray],
    exit_nrm_bore: np.ndarray,
    bore_radius_mm: float,
) -> float:
    """Exact continuous minimum restorative wall thickness over the Sutherland-Hodgman axial bore slab."""
    channel_len = s_out - s_in
    eps_s = min(_CAP_EPS_MM, 0.05 * channel_len)
    s_lo = (s_in + eps_s) if has_entry_surface else s_in
    s_hi = s_out - eps_s

    delta_exit = _estimate_aperture_sagitta(
        V_bore,
        F_w,
        face_normals_bore,
        (0.0, 0.0, s_out),
        exit_nrm_bore,
        bore_radius_mm=bore_radius_mm,
        channel_len_mm=channel_len,
        exiting=True,
    )
    nx_ex, ny_ex, ns_ex = float(exit_nrm_bore[0]), float(exit_nrm_bore[1]), float(exit_nrm_bore[2])
    # (q - (0,0,s_out)) . n_exit <= -delta_exit  <=>  nx*x + ny*y + ns*s + (-ns*s_out + delta_exit) <= 0
    off_ex = -ns_ex * s_out + delta_exit

    has_in_clip = False
    nx_in = ny_in = ns_in = off_in = 0.0
    if has_entry_surface and entry_nrm_bore is not None:
        has_in_clip = True
        delta_in = _estimate_aperture_sagitta(
            V_bore,
            F_w,
            face_normals_bore,
            (0.0, 0.0, s_in),
            entry_nrm_bore,
            bore_radius_mm=bore_radius_mm,
            channel_len_mm=channel_len,
            exiting=False,
        )
        nx_in, ny_in, ns_in = float(entry_nrm_bore[0]), float(entry_nrm_bore[1]), float(entry_nrm_bore[2])
        off_in = -ns_in * s_in + delta_in

    align_ex = face_normals_bore @ exit_nrm_bore
    is_exit_cap_face = (align_ex >= _COS_CAP_ALIGN) & (face_normals_bore[:, 2] > 0.25)

    if has_in_clip and entry_nrm_bore is not None:
        align_in = face_normals_bore @ entry_nrm_bore
        is_entry_cap_face = (align_in >= _COS_CAP_ALIGN) & (face_normals_bore[:, 2] < -0.25)
    else:
        is_entry_cap_face = np.zeros(len(F_w), dtype=bool)

    tri_s = V_bore[F_w][:, :, 2]
    cand_ids = np.flatnonzero((np.max(tri_s, axis=1) >= s_lo) & (np.min(tri_s, axis=1) <= s_hi))

    min_radial = float("inf")
    n_clipped = 0
    for fid in cand_ids.tolist():
        poly: List[Tuple[float, float, float]] = [
            tuple(float(v) for v in V_bore[F_w[fid, 0]]),
            tuple(float(v) for v in V_bore[F_w[fid, 1]]),
            tuple(float(v) for v in V_bore[F_w[fid, 2]]),
        ]
        # Sutherland-Hodgman axial bore slab [s_lo, s_hi]
        poly = _clip_poly_by_linear(poly, 0.0, 0.0, -1.0, s_lo)
        poly = _clip_poly_by_linear(poly, 0.0, 0.0, 1.0, -s_hi)
        if not poly:
            continue
        if bool(is_exit_cap_face[fid]):
            poly = _clip_poly_by_linear(poly, nx_ex, ny_ex, ns_ex, off_ex)
            if not poly:
                continue
        if bool(is_entry_cap_face[fid]):
            poly = _clip_poly_by_linear(poly, nx_in, ny_in, ns_in, off_in)
            if not poly:
                continue
        n_clipped += 1
        r_d = _min_radial_dist_origin_to_convex_poly_xy(poly)
        if r_d < min_radial:
            min_radial = r_d
            if min_radial <= bore_radius_mm:
                # Cannot be smaller than 0.0 wall thickness once perforated
                pass

    # Fallback pure mid-slab safety net if an ultra-shallow cap trimmed every face
    if n_clipped == 0 or not math.isfinite(min_radial):
        s_mid_lo = s_in + 0.05 * channel_len
        s_mid_hi = s_out - 0.05 * channel_len
        for fid in cand_ids.tolist():
            poly = [
                tuple(float(v) for v in V_bore[F_w[fid, 0]]),
                tuple(float(v) for v in V_bore[F_w[fid, 1]]),
                tuple(float(v) for v in V_bore[F_w[fid, 2]]),
            ]
            poly = _clip_poly_by_linear(poly, 0.0, 0.0, -1.0, s_mid_lo)
            poly = _clip_poly_by_linear(poly, 0.0, 0.0, 1.0, -s_mid_hi)
            if poly:
                r_d = _min_radial_dist_origin_to_convex_poly_xy(poly)
                if r_d < min_radial:
                    min_radial = r_d

    if not math.isfinite(min_radial):
        return 0.0
    wall = max(0.0, min_radial - bore_radius_mm)
    return 0.0 if wall == 0.0 else float(wall)


def _compute_facial_incisal_margin_mm(
    V_rel: np.ndarray,
    F_w: np.ndarray,
    face_normals_lps: np.ndarray,
    *,
    p_exit_rel: np.ndarray,
    implant_axis_hat: np.ndarray,
    facial_normal_hat: np.ndarray,
    max_exit_facial_cos: float,
    bore_radius_mm: float,
) -> float:
    """Compute exact continuous sagittal distance from the bore exit rim to the facial-incisal edge.

    Constructs the intrinsic ``SE(3)``-covariant tooth frame ``(m_hat, f_hat, c_hat)`` from
    ``facial_normal_hat`` and ``implant_axis_hat``, slices the closed crown mesh with the sagittal
    plane ``m = m_exit`` passing through ``P_exit``, locates the coronal-most facial-incisal crest
    ``(f_FI, c_FI)`` on the sagittal tooth contour, and returns
    ``max(0.0, hypot(f_FI - f_exit, c_FI - c_exit) - bore_radius_mm)``.
    """
    # c_hat: coronal tooth axis orthogonal to facial_normal_hat (exact +Z on upright teeth even with tilted implants)
    c_hat = _project_unit_orthogonal(facial_normal_hat, implant_axis_hat, "coronal_tooth_axis")
    if float(np.dot(c_hat, implant_axis_hat)) < 0.0:
        c_hat = -c_hat
    m_hat = _safe_unit_vec3(tuple(_cross3(facial_normal_hat, c_hat).tolist()), "mesiodistal_axis")

    m_coords = V_rel @ m_hat
    f_coords = V_rel @ facial_normal_hat
    c_coords = V_rel @ c_hat

    m_exit = float(np.dot(p_exit_rel, m_hat))
    f_exit = float(np.dot(p_exit_rel, facial_normal_hat))
    c_exit = float(np.dot(p_exit_rel, c_hat))

    tri_m = m_coords[F_w]
    straddle = np.flatnonzero((np.min(tri_m, axis=1) <= m_exit + 1.0e-12) & (np.max(tri_m, axis=1) >= m_exit - 1.0e-12))

    cos_fac_all = face_normals_lps @ facial_normal_hat
    cos_cor_all = np.abs(face_normals_lps @ c_hat)

    facial_wall_pts: List[Tuple[float, float]] = []
    pos_facial_pts: List[Tuple[float, float]] = []
    all_slice_pts: List[Tuple[float, float]] = []

    for fid in straddle.tolist():
        cf_val = float(cos_fac_all[fid])
        is_fac_wall = (cf_val > float(cos_cor_all[fid])) and (cf_val > 1.0e-6)
        is_pos_fac = cf_val > max(max_exit_facial_cos, 1.0e-6) if max_exit_facial_cos < 0.99 else (cf_val > 1.0e-6)
        idxs = (int(F_w[fid, 0]), int(F_w[fid, 1]), int(F_w[fid, 2]))
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            ia, ib = idxs[e0], idxs[e1]
            # Canonical vertex ordering keeps intersection identical across shared edges
            if ia > ib:
                ia, ib = ib, ia
            ma, mb = float(m_coords[ia]), float(m_coords[ib])
            da = ma - m_exit
            db = mb - m_exit
            if abs(da) <= 1.0e-12 and abs(db) <= 1.0e-12:
                pts_edge = [
                    (float(f_coords[ia]), float(c_coords[ia])),
                    (float(f_coords[ib]), float(c_coords[ib])),
                ]
            elif (da <= 0.0 <= db) or (db <= 0.0 <= da):
                denom = mb - ma
                t = 0.0 if abs(denom) <= 1.0e-24 else max(0.0, min(1.0, (m_exit - ma) / denom))
                fp = float(f_coords[ia]) + t * (float(f_coords[ib]) - float(f_coords[ia]))
                cp = float(c_coords[ia]) + t * (float(c_coords[ib]) - float(c_coords[ia]))
                pts_edge = [(fp, cp)]
            else:
                continue
            all_slice_pts.extend(pts_edge)
            if is_fac_wall:
                facial_wall_pts.extend(pts_edge)
            if is_pos_fac:
                pos_facial_pts.extend(pts_edge)

    candidates = facial_wall_pts if facial_wall_pts else (pos_facial_pts if pos_facial_pts else all_slice_pts)
    if not candidates:
        return 0.0

    c_max = max(pt[1] for pt in candidates)
    top_facial = [pt for pt in candidates if pt[1] >= c_max - 1.0e-9]
    f_fi, c_fi = max(top_facial, key=lambda pt: (pt[0], pt[1]))

    dist = math.hypot(f_fi - f_exit, c_fi - c_exit) - bore_radius_mm
    out = max(0.0, dist)
    return 0.0 if out == 0.0 else float(out)


def evaluate_asc_emergence_qc(
    site_spec: AscImplantSiteSpec,
    crown_vertices_lps: Any,
    crown_faces: Any,
    *,
    thresholds: AscEmergenceThresholds,
    case_id: str = "ASC-11",
) -> AscEmergenceQC:
    """Evaluate ``SE(3) 1000 mm``-invariant ASC emergence-zone, facial exit & ceramic wall-thickness QC."""
    if type(site_spec) is not AscImplantSiteSpec:
        raise AscPhiF06Error("site_spec: INVALID_DATACLASS_DICT")
    AscImplantSiteSpec.validate(site_spec)

    if type(thresholds) is not AscEmergenceThresholds:
        raise AscPhiF06Error("thresholds: INVALID_DATACLASS_DICT")
    AscEmergenceThresholds.validate(thresholds)

    clean_case_id = _clean_identifier(case_id, "case_id")

    V_raw, F_raw = _sanitize_mesh_arrays(crown_vertices_lps, crown_faces)

    plat_arr = np.array(site_spec.platform_lps, dtype=np.float64)
    imp_hat = _safe_unit_vec3(site_spec.implant_axis_lps, "implant_axis_lps")
    fac_hat = _safe_unit_vec3(site_spec.facial_normal_lps, "facial_normal_lps")

    if site_spec.asc_tilt_direction_lps is None:
        neg_fac = np.array([-float(fac_hat[0]), -float(fac_hat[1]), -float(fac_hat[2])], dtype=np.float64)
        tilt_perp_hat = _project_unit_orthogonal(imp_hat, neg_fac, "palatal_tilt_direction")
    else:
        tilt_hat = _safe_unit_vec3(site_spec.asc_tilt_direction_lps, "asc_tilt_direction_lps")
        tilt_perp_hat = _project_unit_orthogonal(imp_hat, tilt_hat, "asc_tilt_direction_lps")

    alpha_rad = math.radians(site_spec.asc_angle_deg)
    u_raw = math.cos(alpha_rad) * imp_hat + math.sin(alpha_rad) * tilt_perp_hat
    u_asc_hat = _safe_unit_vec3(tuple(u_raw.tolist()), "asc_axis_lps")

    # Intrinsic SE(3)-covariant right-handed orthonormal bore basis (e1_hat, e2_hat, u_asc_hat)
    e2_hat = _safe_unit_vec3(tuple(_cross3(imp_hat, tilt_perp_hat).tolist()), "bore_e2")
    e1_hat = _safe_unit_vec3(tuple(_cross3(e2_hat, u_asc_hat).tolist()), "bore_e1")

    piv_delta = site_spec.pivot_offset_coronal_mm * imp_hat
    piv_arr = plat_arr + piv_delta
    if not np.all(np.isfinite(piv_arr)) or float(np.max(np.abs(piv_arr))) > _MAX_COORD_MM:
        raise AscEmergenceQCError("pivot_lps: coordinate overflow")

    plat_t = (float(plat_arr[0]), float(plat_arr[1]), float(plat_arr[2]))
    piv_t = (float(piv_arr[0]), float(piv_arr[1]), float(piv_arr[2]))
    imp_t = (float(imp_hat[0]), float(imp_hat[1]), float(imp_hat[2]))
    asc_t = (float(u_asc_hat[0]), float(u_asc_hat[1]), float(u_asc_hat[2]))
    fac_t = (float(fac_hat[0]), float(fac_hat[1]), float(fac_hat[2]))

    angle_exceeded = site_spec.asc_angle_deg > (
        thresholds.max_allowed_asc_angle_deg + _ulp_tol(thresholds.max_allowed_asc_angle_deg)
    )

    topo_ok, V_rel, F_w = _weld_and_validate_closed_crown_mesh(V_raw, F_raw, plat_arr)
    if not topo_ok:
        reasons_bad_topo: List[str] = []
        if angle_exceeded:
            reasons_bad_topo.append("ASC_ANGLE_EXCEEDED")
        reasons_bad_topo.append("MESH_TOPOLOGY_INVALID")
        return AscEmergenceQC(
            case_id=clean_case_id,
            site_id=site_spec.site_id,
            is_esthetic_zone=site_spec.is_esthetic_zone,
            platform_lps=plat_t,
            pivot_lps=piv_t,
            implant_axis_lps=imp_t,
            asc_axis_lps=asc_t,
            facial_normal_lps=fac_t,
            screw_channel_radius_mm=site_spec.screw_channel_radius_mm,
            pivot_offset_coronal_mm=site_spec.pivot_offset_coronal_mm,
            asc_angle_deg=site_spec.asc_angle_deg,
            max_allowed_asc_angle_deg=thresholds.max_allowed_asc_angle_deg,
            min_facial_margin_from_incisal_mm=thresholds.min_facial_margin_from_incisal_mm,
            min_ceramic_wall_thickness_mm=thresholds.min_ceramic_wall_thickness_mm,
            max_exit_facial_cos=thresholds.max_exit_facial_cos,
            min_channel_length_mm=thresholds.min_channel_length_mm,
            mesh_topology_valid=False,
            channel_exits_crown=False,
            n_welded_vertices=0,
            n_crown_faces=int(F_raw.shape[0]),
            exit_point_lps=None,
            exit_normal_lps=None,
            exit_facial_cos=None,
            facial_incisal_margin_mm=None,
            channel_length_mm=None,
            min_wall_thickness_mm=None,
            status="FAIL",
            passed=False,
            failure_reasons=tuple(reasons_bad_topo),
        )

    n_wv = int(V_rel.shape[0])
    n_cf = int(F_w.shape[0])

    # Express vertices in pivot-centered intrinsic bore frame (x_b, y_b, s_b)
    Q_piv = V_rel - piv_delta[None, :]
    R_bore_frame = np.column_stack((e1_hat, e2_hat, u_asc_hat))
    V_bore = Q_piv @ R_bore_frame

    # Unit face normals in both LPS (translation-free V_rel) and bore frame
    tri_rel = V_rel[F_w]
    raw_fn_lps = np.cross(tri_rel[:, 1] - tri_rel[:, 0], tri_rel[:, 2] - tri_rel[:, 0])
    fn_norms = np.linalg.norm(raw_fn_lps, axis=1)
    face_normals_lps = raw_fn_lps / fn_norms[:, None]
    face_normals_bore = face_normals_lps @ R_bore_frame

    # Trace exact SoS interior intervals along centerline (x=0, y=0, s in R) and restrict to s >= 0
    full_intervals = _trace_bore_centerline_intervals(V_bore, F_w)
    fwd_intervals: List[Tuple[float, float, int, int, bool]] = []
    for s_en, s_ex, f_en, f_ex in full_intervals:
        if s_ex <= 1.0e-9:
            continue
        if s_en >= -1.0e-9:
            s_in_clip = max(0.0, s_en)
            has_entry_surf = True
        else:
            s_in_clip = 0.0
            has_entry_surf = False
        if s_ex - s_in_clip > 1.0e-9:
            fwd_intervals.append((s_in_clip, s_ex, f_en, f_ex, has_entry_surf))

    # Channel exits cleanly iff there is exactly 1 unobstructed forward traversal interval
    channel_clean_exit = len(fwd_intervals) == 1
    s_in = s_out = 0.0
    f_enter_id = f_exit_id = 0
    has_entry_surface = False
    exit_nrm_bore = np.zeros(3, dtype=np.float64)
    entry_nrm_bore: Optional[np.ndarray] = None

    if channel_clean_exit:
        s_in, s_out, f_enter_id, f_exit_id, has_entry_surface = fwd_intervals[0]
        exit_nrm_bore = _angle_weighted_surface_normal_bore(
            np.array([0.0, 0.0, s_out], dtype=np.float64),
            V_bore,
            F_w,
            face_normals_bore,
            f_exit_id,
            exiting=True,
        )
        if float(exit_nrm_bore[2]) <= 1.0e-6:
            channel_clean_exit = False
        elif _has_coronal_screwdriver_obstruction(
            V_bore,
            F_w,
            s_out,
            exit_nrm_bore,
            site_spec.screw_channel_radius_mm,
        ):
            channel_clean_exit = False

    if not channel_clean_exit:
        reasons_blind: List[str] = []
        if angle_exceeded:
            reasons_blind.append("ASC_ANGLE_EXCEEDED")
        reasons_blind.append("CHANNEL_BLIND_OR_NO_EXIT")
        return AscEmergenceQC(
            case_id=clean_case_id,
            site_id=site_spec.site_id,
            is_esthetic_zone=site_spec.is_esthetic_zone,
            platform_lps=plat_t,
            pivot_lps=piv_t,
            implant_axis_lps=imp_t,
            asc_axis_lps=asc_t,
            facial_normal_lps=fac_t,
            screw_channel_radius_mm=site_spec.screw_channel_radius_mm,
            pivot_offset_coronal_mm=site_spec.pivot_offset_coronal_mm,
            asc_angle_deg=site_spec.asc_angle_deg,
            max_allowed_asc_angle_deg=thresholds.max_allowed_asc_angle_deg,
            min_facial_margin_from_incisal_mm=thresholds.min_facial_margin_from_incisal_mm,
            min_ceramic_wall_thickness_mm=thresholds.min_ceramic_wall_thickness_mm,
            max_exit_facial_cos=thresholds.max_exit_facial_cos,
            min_channel_length_mm=thresholds.min_channel_length_mm,
            mesh_topology_valid=True,
            channel_exits_crown=False,
            n_welded_vertices=n_wv,
            n_crown_faces=n_cf,
            exit_point_lps=None,
            exit_normal_lps=None,
            exit_facial_cos=None,
            facial_incisal_margin_mm=None,
            channel_length_mm=None,
            min_wall_thickness_mm=None,
            status="FAIL",
            passed=False,
            failure_reasons=tuple(reasons_blind),
        )

    if has_entry_surface:
        entry_nrm_bore = _angle_weighted_surface_normal_bore(
            np.array([0.0, 0.0, s_in], dtype=np.float64),
            V_bore,
            F_w,
            face_normals_bore,
            f_enter_id,
            exiting=False,
        )

    # Map exit normal and exit point back to CBCT_LPS
    exit_nrm_lps_vec = (
        float(exit_nrm_bore[0]) * e1_hat
        + float(exit_nrm_bore[1]) * e2_hat
        + float(exit_nrm_bore[2]) * u_asc_hat
    )
    exit_nrm_lps = _safe_unit_vec3(tuple(exit_nrm_lps_vec.tolist()), "exit_normal_lps")
    exit_nrm_t = (float(exit_nrm_lps[0]), float(exit_nrm_lps[1]), float(exit_nrm_lps[2]))

    p_exit_rel = piv_delta + s_out * u_asc_hat
    p_exit_lps = plat_arr + p_exit_rel
    exit_pt_t = (float(p_exit_lps[0]), float(p_exit_lps[1]), float(p_exit_lps[2]))

    exit_facial_cos = max(-1.0, min(1.0, float(np.dot(exit_nrm_lps, fac_hat))))
    if exit_facial_cos == 0.0:
        exit_facial_cos = 0.0

    facial_incisal_margin_mm = _compute_facial_incisal_margin_mm(
        V_rel,
        F_w,
        face_normals_lps,
        p_exit_rel=p_exit_rel,
        implant_axis_hat=imp_hat,
        facial_normal_hat=fac_hat,
        max_exit_facial_cos=thresholds.max_exit_facial_cos,
        bore_radius_mm=site_spec.screw_channel_radius_mm,
    )

    channel_length_mm = float(s_out - s_in)

    min_wall_thickness_mm = _compute_continuous_min_wall_thickness(
        V_bore,
        F_w,
        face_normals_bore,
        s_in=s_in,
        s_out=s_out,
        has_entry_surface=has_entry_surface,
        entry_nrm_bore=entry_nrm_bore,
        exit_nrm_bore=exit_nrm_bore,
        bore_radius_mm=site_spec.screw_channel_radius_mm,
    )

    reasons: List[str] = []
    if angle_exceeded:
        reasons.append("ASC_ANGLE_EXCEEDED")
    if site_spec.is_esthetic_zone and (
        exit_facial_cos > thresholds.max_exit_facial_cos + _ulp_tol(thresholds.max_exit_facial_cos)
        or facial_incisal_margin_mm
        < thresholds.min_facial_margin_from_incisal_mm - _ulp_tol(thresholds.min_facial_margin_from_incisal_mm)
    ):
        reasons.append("FACIAL_ESTHETIC_EXIT_VIOLATION")
    if min_wall_thickness_mm < (
        thresholds.min_ceramic_wall_thickness_mm - _ulp_tol(thresholds.min_ceramic_wall_thickness_mm)
    ):
        reasons.append("RESTORATIVE_WALL_TOO_THIN")
    if channel_length_mm < (
        thresholds.min_channel_length_mm - _ulp_tol(thresholds.min_channel_length_mm)
    ):
        reasons.append("CHANNEL_TOO_SHORT")

    reasons_t = tuple(reasons)
    passed = len(reasons_t) == 0
    status = "PASS" if passed else "FAIL"

    return AscEmergenceQC(
        case_id=clean_case_id,
        site_id=site_spec.site_id,
        is_esthetic_zone=site_spec.is_esthetic_zone,
        platform_lps=plat_t,
        pivot_lps=piv_t,
        implant_axis_lps=imp_t,
        asc_axis_lps=asc_t,
        facial_normal_lps=fac_t,
        screw_channel_radius_mm=site_spec.screw_channel_radius_mm,
        pivot_offset_coronal_mm=site_spec.pivot_offset_coronal_mm,
        asc_angle_deg=site_spec.asc_angle_deg,
        max_allowed_asc_angle_deg=thresholds.max_allowed_asc_angle_deg,
        min_facial_margin_from_incisal_mm=thresholds.min_facial_margin_from_incisal_mm,
        min_ceramic_wall_thickness_mm=thresholds.min_ceramic_wall_thickness_mm,
        max_exit_facial_cos=thresholds.max_exit_facial_cos,
        min_channel_length_mm=thresholds.min_channel_length_mm,
        mesh_topology_valid=True,
        channel_exits_crown=True,
        n_welded_vertices=n_wv,
        n_crown_faces=n_cf,
        exit_point_lps=exit_pt_t,
        exit_normal_lps=exit_nrm_t,
        exit_facial_cos=exit_facial_cos,
        facial_incisal_margin_mm=facial_incisal_margin_mm,
        channel_length_mm=channel_length_mm,
        min_wall_thickness_mm=min_wall_thickness_mm,
        status=status,
        passed=passed,
        failure_reasons=reasons_t,
    )
