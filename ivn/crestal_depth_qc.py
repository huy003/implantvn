"""V2-133 (BSP-M5-07 / BSP-M8-02): Circumferential Crestal Platform Depth,
Sloped-Ridge Bone Exposure & Supracrestal Soft-Tissue Height QC.

Continuous, ``SE(3) 1000 mm``-invariant implant crestal seating depth, sloped-ridge bone-profiling
overhang, and biological-width supracrestal soft-tissue height QC engine (``ESTIMATED``,
``draft_ai``).

Key mathematical & governance invariants:
- Zero hardcoded clinical defaults: every biological, prosthetic, and hardware limit is supplied
  explicitly by the caller via :class:`CrestalDepthThresholds` and :class:`CrestalPlatformSpec`.
- Exact continuous circle-to-triangle edge & interior-arc intersection along the 360° implant
  platform perimeter ``r = platform_radius_mm`` (zero coarse discrete azimuth blind spots): catches
  even a ``0.15 mm`` buccal bone dehiscence notch at any irrational azimuth to machine precision,
  along with exact continuous disk-triangle minimum vertical supracrestal soft-tissue height along
  ``-axis_coronal_to_apical_lps``.
- Scaled-norm finite unit-axis normalization safe against ``1e200`` / ``1e-200`` overflow/underflow.
- Strict fail-closed mesh topology gate: validates raw arrays (rejecting NaN/Inf/bool/``1e200``/
  ``10**400``/subclasses/generators), welds coincident vertices BEFORE degenerate-face, manifold,
  directed half-edge orientation, per-component positive closed signed-volume, and self-intersection
  checks, while supporting both valid open crestal/IOS shells and valid closed bone/mucosa volumes.
- Scale-aware ULP boundary consistency ``1e-9 * max(1.0, abs(thr))`` shared identically across
  evaluator, self-verifying :meth:`CrestalPlatformDepthQC.validate`, and chairside diagnostics.
- Reuses canonical :mod:`ivn.phi_f06_guard` directly (zero duplicated PHI / DICOM / F06 regexes).
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields as _dc_fields
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "CrestalDepthQCError",
    "CRESTAL_DEPTH_FAILURE_REASONS",
    "VALID_IMPLANT_TYPES",
    "CrestalPlatformSpec",
    "CrestalDepthThresholds",
    "CrestalPlatformDepthQC",
    "evaluate_crestal_platform_depth_qc",
]


class CrestalDepthQCError(ValueError):
    """Fail-closed domain error for invalid specs, thresholds, meshes, forged QC objects, or PHI/F06 leaks."""


CRESTAL_DEPTH_FAILURE_REASONS: FrozenSet[str] = frozenset(
    {
        "CRESTAL_EXPOSURE_EXCEEDED",
        "INSUFFICIENT_SUBCRESTAL_DEPTH",
        "EXCESSIVE_SUBCRESTAL_DEPTH",
        "SLOPED_RIDGE_ASYMMETRY_EXCEEDED",
        "BONE_PROFILING_REQUIRED",
        "SUPRACRESTAL_TISSUE_INSUFFICIENT",
        "MESH_TOPOLOGY_INVALID",
        "NO_CRESTAL_SURFACE_COVERAGE",
    }
)

VALID_IMPLANT_TYPES: FrozenSet[str] = frozenset({"bone_level", "tissue_level"})

_MAX_COORD_MM = 1.0e100
_MAX_RADIUS_MM = 1.0e6
_UNIT_TOL = 1e-6
_DEGEN_AREA_TOL = 1e-12
_WELD_TOL = 1e-12
_EPS_GEOM = 1e-12
_TWO_PI = 2.0 * math.pi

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


def _ulp_tol(threshold: float) -> float:
    """Scale-aware ULP boundary tolerance shared across evaluator, validator, and step wrapper."""
    return 1e-9 * max(1.0, abs(threshold))


def _check_clean_id(value: Any, field_name: str) -> str:
    try:
        return validate_clean_identifier(value, field_name=field_name)
    except PhiF06GuardError as exc:
        raise CrestalDepthQCError(str(exc)) from None


def _check_dataclass_dict(inst: Any, expected_fields: FrozenSet[str], *, label: str, expected_type: type) -> Dict[str, Any]:
    try:
        return validate_strict_dataclass_dict(
            inst,
            expected_fields,
            label=label,
            expected_type=expected_type,
        )
    except PhiF06GuardError as exc:
        raise CrestalDepthQCError(str(exc)) from None


def _check_failure_reasons(reasons: Any, *, field_name: str = "failure_reasons") -> Tuple[str, ...]:
    try:
        return validate_closed_failure_reasons(
            reasons,
            CRESTAL_DEPTH_FAILURE_REASONS,
            field_name=field_name,
        )
    except PhiF06GuardError as exc:
        raise CrestalDepthQCError(str(exc)) from None


def _strict_real(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise CrestalDepthQCError(f"{name}: expected finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise CrestalDepthQCError(f"{name}: expected scalar finite real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise CrestalDepthQCError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _REAL_SCALAR_TYPES:
        raise CrestalDepthQCError(f"{name}: expected built-in int/float or standard NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise CrestalDepthQCError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out):
        raise CrestalDepthQCError(f"{name}: must be finite")
    if max_abs is not None and abs(out) > max_abs:
        raise CrestalDepthQCError(f"{name}: exceeds safe magnitude bound")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise CrestalDepthQCError(f"{name}: out of valid domain")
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
        raise CrestalDepthQCError(f"{name}: expected exact float")
    if not math.isfinite(value):
        raise CrestalDepthQCError(f"{name}: must be finite")
    if max_abs is not None and abs(value) > max_abs:
        raise CrestalDepthQCError(f"{name}: exceeds safe magnitude bound")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise CrestalDepthQCError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _strict_exact_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise CrestalDepthQCError(f"{name}: expected exact int")
    if value < min_value:
        raise CrestalDepthQCError(f"{name}: integer below minimum {min_value}")
    return value


def _strict_vec3(
    raw: Any,
    name: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise CrestalDepthQCError(f"{name}: expected 3D real coordinate sequence")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise CrestalDepthQCError(f"{name}: expected 1D length-3 numeric array (not bool)")
        if raw.dtype == object:
            vals = [_strict_real(v, f"{name}[{i}]", max_abs=max_abs) for i, v in enumerate(raw)]
        elif raw.dtype.kind in "iuf":
            vals = [_strict_real(v, f"{name}[{i}]", max_abs=max_abs) for i, v in enumerate(raw.tolist())]
        else:
            raise CrestalDepthQCError(f"{name}: expected real numeric array")
        return (vals[0], vals[1], vals[2])
    if not isinstance(raw, Iterable):
        raise CrestalDepthQCError(f"{name}: expected iterable of 3 real numbers")
    vals: List[float] = []
    for idx, item in enumerate(raw):
        if idx >= 3:
            raise CrestalDepthQCError(f"{name}: expected exactly 3 real numbers")
        vals.append(_strict_real(item, f"{name}[{idx}]", max_abs=max_abs))
    if len(vals) != 3:
        raise CrestalDepthQCError(f"{name}: expected exactly 3 real numbers")
    return (vals[0], vals[1], vals[2])


def _scaled_normalize_vec3(vec: Tuple[float, float, float], name: str) -> Tuple[float, float, float]:
    """Overflow/underflow-safe scaled-norm unit normalization (safe on ``1e200`` and ``1e-200``)."""
    ax, ay, az = vec
    scale = max(abs(ax), abs(ay), abs(az))
    if not math.isfinite(scale) or scale == 0.0:
        raise CrestalDepthQCError(f"{name}: expected non-zero finite 3D vector")
    sx = ax / scale
    sy = ay / scale
    sz = az / scale
    nrm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(nrm) or nrm <= 0.0:
        raise CrestalDepthQCError(f"{name}: failed scaled-norm normalization")
    ux = sx / nrm
    uy = sy / nrm
    uz = sz / nrm
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise CrestalDepthQCError(f"{name}: non-finite normalized vector")
    return (
        0.0 if ux == 0.0 else ux,
        0.0 if uy == 0.0 else uy,
        0.0 if uz == 0.0 else uz,
    )


def _assert_scaled_unit_vec3(raw: Any, name: str) -> Tuple[float, float, float]:
    """Validate an exact 3-tuple of exact floats with scaled-norm unit length (never overflows on ``1e200``)."""
    if type(raw) is not tuple or len(raw) != 3:
        raise CrestalDepthQCError(f"{name}: must be a 3-tuple of exact floats")
    ax = _strict_exact_float(raw[0], f"{name}[0]", max_abs=None)
    ay = _strict_exact_float(raw[1], f"{name}[1]", max_abs=None)
    az = _strict_exact_float(raw[2], f"{name}[2]", max_abs=None)
    scale = max(abs(ax), abs(ay), abs(az))
    if not math.isfinite(scale) or scale < 0.5 or scale > 2.0:
        raise CrestalDepthQCError(f"{name}: axis is not unit length")
    sx = ax / scale
    sy = ay / scale
    sz = az / scale
    nrm = scale * math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise CrestalDepthQCError(f"{name}: axis is not unit length")
    return (ax, ay, az)


def _build_orthonormal_frame(c_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal basis ``(u_hat, v_hat, c_hat)`` with ``u x v = c``."""
    ax = abs(float(c_hat[0]))
    ay = abs(float(c_hat[1]))
    az = abs(float(c_hat[2]))
    if ax <= ay and ax <= az:
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif ay <= az:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_raw = np.cross(helper, c_hat)
    u_unit = _scaled_normalize_vec3((float(u_raw[0]), float(u_raw[1]), float(u_raw[2])), "frame_u")
    u_hat = np.array(u_unit, dtype=np.float64)
    v_raw = np.cross(c_hat, u_hat)
    v_unit = _scaled_normalize_vec3((float(v_raw[0]), float(v_raw[1]), float(v_raw[2])), "frame_v")
    v_hat = np.array(v_unit, dtype=np.float64)
    return u_hat, v_hat, c_hat


def _two_pass_mean(pts: np.ndarray) -> np.ndarray:
    c0 = np.mean(pts, axis=0, dtype=np.float64)
    return c0 + np.mean(pts - c0, axis=0, dtype=np.float64)


def _safe_fsum(values: Iterable[float], name: str) -> float:
    try:
        total = math.fsum(float(x) for x in values)
    except (TypeError, ValueError, OverflowError):
        raise CrestalDepthQCError(f"{name}: summation overflow") from None
    if not math.isfinite(total):
        raise CrestalDepthQCError(f"{name}: non-finite sum")
    return total


# ---------------------------------------------------------------------------
# Public Frozen Dataclasses (Zero Hardcoded Clinical Defaults)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CrestalPlatformSpec:
    """Implant platform reference specification in ``CBCT_LPS`` (mm).

    ``axis_coronal_to_apical_lps`` points from coronal (occlusal/oral) toward apical (into bone);
    it is normalized via overflow/underflow-safe scaled norm (safe against ``1e200`` and ``1e-200``).
    """

    site_id: str
    platform_center_lps: Tuple[float, float, float]
    axis_coronal_to_apical_lps: Tuple[float, float, float]
    platform_radius_mm: float
    implant_type: str = "bone_level"
    collar_polished_height_mm: float = 0.0

    def __post_init__(self) -> None:
        if type(self) is not CrestalPlatformSpec:
            raise CrestalDepthQCError("CrestalPlatformSpec subclasses are forbidden")
        clean_sid = _check_clean_id(self.site_id, "site_id")
        center = _strict_vec3(self.platform_center_lps, "platform_center_lps", max_abs=_MAX_COORD_MM)
        # Allow any finite 3D direction (including 1e200 / 1e-200) and normalize safely via scaled norm!
        raw_axis = _strict_vec3(self.axis_coronal_to_apical_lps, "axis_coronal_to_apical_lps", max_abs=None)
        unit_axis = _scaled_normalize_vec3(raw_axis, "axis_coronal_to_apical_lps")
        rad = _strict_real(
            self.platform_radius_mm,
            "platform_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        if type(self.implant_type) is not str or self.implant_type not in VALID_IMPLANT_TYPES:
            raise CrestalDepthQCError("implant_type must be exact str in {'bone_level', 'tissue_level'}")
        collar = _strict_real(
            self.collar_polished_height_mm,
            "collar_polished_height_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        object.__setattr__(self, "site_id", clean_sid)
        object.__setattr__(self, "platform_center_lps", center)
        object.__setattr__(self, "axis_coronal_to_apical_lps", unit_axis)
        object.__setattr__(self, "platform_radius_mm", rad)
        object.__setattr__(self, "collar_polished_height_mm", collar)
        CrestalPlatformSpec.validate(self)

    def validate(self) -> None:
        _check_dataclass_dict(self, _PLATFORM_SPEC_FIELDS, label="platform_spec", expected_type=CrestalPlatformSpec)
        _check_clean_id(self.site_id, "site_id")
        if type(self.platform_center_lps) is not tuple or len(self.platform_center_lps) != 3:
            raise CrestalDepthQCError("platform_center_lps must be a 3-tuple of exact floats")
        for idx in range(3):
            _strict_exact_float(self.platform_center_lps[idx], f"platform_center_lps[{idx}]")
        _assert_scaled_unit_vec3(self.axis_coronal_to_apical_lps, "axis_coronal_to_apical_lps")
        _strict_exact_float(
            self.platform_radius_mm,
            "platform_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        if type(self.implant_type) is not str or self.implant_type not in VALID_IMPLANT_TYPES:
            raise CrestalDepthQCError("implant_type must be exact str in {'bone_level', 'tissue_level'}")
        _strict_exact_float(
            self.collar_polished_height_mm,
            "collar_polished_height_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )


_PLATFORM_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrestalPlatformSpec))


@dataclass(frozen=True)
class CrestalDepthThresholds:
    """Explicit caller-supplied crestal depth & soft-tissue biological limits (zero hardcoded defaults)."""

    min_subcrestal_depth_mm: float
    max_subcrestal_depth_mm: float
    max_crestal_exposure_mm: float
    max_circumferential_slope_delta_mm: float
    min_supracrestal_soft_tissue_mm: float
    max_bone_profiler_overhang_mm: float

    def __post_init__(self) -> None:
        if type(self) is not CrestalDepthThresholds:
            raise CrestalDepthQCError("CrestalDepthThresholds subclasses are forbidden")
        min_d = _strict_real(
            self.min_subcrestal_depth_mm,
            "min_subcrestal_depth_mm",
            allow_negative=True,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        max_d = _strict_real(
            self.max_subcrestal_depth_mm,
            "max_subcrestal_depth_mm",
            allow_negative=True,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        if max_d < min_d:
            raise CrestalDepthQCError("max_subcrestal_depth_mm must be >= min_subcrestal_depth_mm")
        max_exp = _strict_real(
            self.max_crestal_exposure_mm,
            "max_crestal_exposure_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        max_slope = _strict_real(
            self.max_circumferential_slope_delta_mm,
            "max_circumferential_slope_delta_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        min_st = _strict_real(
            self.min_supracrestal_soft_tissue_mm,
            "min_supracrestal_soft_tissue_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        max_bp = _strict_real(
            self.max_bone_profiler_overhang_mm,
            "max_bone_profiler_overhang_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        object.__setattr__(self, "min_subcrestal_depth_mm", min_d)
        object.__setattr__(self, "max_subcrestal_depth_mm", max_d)
        object.__setattr__(self, "max_crestal_exposure_mm", max_exp)
        object.__setattr__(self, "max_circumferential_slope_delta_mm", max_slope)
        object.__setattr__(self, "min_supracrestal_soft_tissue_mm", min_st)
        object.__setattr__(self, "max_bone_profiler_overhang_mm", max_bp)
        CrestalDepthThresholds.validate(self)

    def validate(self) -> None:
        _check_dataclass_dict(self, _THRESHOLDS_FIELDS, label="thresholds", expected_type=CrestalDepthThresholds)
        min_d = _strict_exact_float(
            self.min_subcrestal_depth_mm,
            "min_subcrestal_depth_mm",
            allow_negative=True,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        max_d = _strict_exact_float(
            self.max_subcrestal_depth_mm,
            "max_subcrestal_depth_mm",
            allow_negative=True,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        if max_d < min_d:
            raise CrestalDepthQCError("max_subcrestal_depth_mm < min_subcrestal_depth_mm")
        _strict_exact_float(
            self.max_crestal_exposure_mm,
            "max_crestal_exposure_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        _strict_exact_float(
            self.max_circumferential_slope_delta_mm,
            "max_circumferential_slope_delta_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        _strict_exact_float(
            self.min_supracrestal_soft_tissue_mm,
            "min_supracrestal_soft_tissue_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        _strict_exact_float(
            self.max_bone_profiler_overhang_mm,
            "max_bone_profiler_overhang_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )


_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrestalDepthThresholds))


def _evaluate_clinical_reasons(
    *,
    min_depth: float,
    max_depth: float,
    exposure: float,
    slope_delta: float,
    overhang: float,
    mucosa_evaluated: bool,
    soft_tissue_height: Optional[float],
    thresholds: CrestalDepthThresholds,
) -> Tuple[str, bool, Tuple[str, ...]]:
    """Canonical scale-aware ULP decision rule shared by evaluator and validator."""
    reasons: List[str] = []
    if exposure > thresholds.max_crestal_exposure_mm + _ulp_tol(thresholds.max_crestal_exposure_mm):
        reasons.append("CRESTAL_EXPOSURE_EXCEEDED")
    if min_depth < thresholds.min_subcrestal_depth_mm - _ulp_tol(thresholds.min_subcrestal_depth_mm):
        reasons.append("INSUFFICIENT_SUBCRESTAL_DEPTH")
    if max_depth > thresholds.max_subcrestal_depth_mm + _ulp_tol(thresholds.max_subcrestal_depth_mm):
        reasons.append("EXCESSIVE_SUBCRESTAL_DEPTH")
    if slope_delta > thresholds.max_circumferential_slope_delta_mm + _ulp_tol(
        thresholds.max_circumferential_slope_delta_mm
    ):
        reasons.append("SLOPED_RIDGE_ASYMMETRY_EXCEEDED")
    if overhang > thresholds.max_bone_profiler_overhang_mm + _ulp_tol(thresholds.max_bone_profiler_overhang_mm):
        reasons.append("BONE_PROFILING_REQUIRED")
    if mucosa_evaluated:
        if soft_tissue_height is None:
            reasons.append("NO_CRESTAL_SURFACE_COVERAGE")
        elif soft_tissue_height < thresholds.min_supracrestal_soft_tissue_mm - _ulp_tol(
            thresholds.min_supracrestal_soft_tissue_mm
        ):
            reasons.append("SUPRACRESTAL_TISSUE_INSUFFICIENT")

    reasons_t = tuple(reasons)
    if not reasons_t:
        return "PASS", True, ()
    if reasons_t == ("NO_CRESTAL_SURFACE_COVERAGE",):
        return "UNKNOWN", False, reasons_t
    return "FAIL", False, reasons_t


@dataclass(frozen=True)
class CrestalPlatformDepthQC:
    """Self-verifying ``SE(3)``-invariant crestal platform depth & soft-tissue height QC (``draft_ai``)."""

    case_id: str
    site_id: str
    implant_type: str
    collar_polished_height_mm: float
    platform_center_lps: Tuple[float, float, float]
    axis_coronal_to_apical_lps: Tuple[float, float, float]
    platform_radius_mm: float
    thresholds: CrestalDepthThresholds
    n_crest_triangles_hit: int
    perimeter_coverage_fraction: float
    min_subcrestal_depth_mm: Optional[float]
    mean_subcrestal_depth_mm: Optional[float]
    max_subcrestal_depth_mm: Optional[float]
    max_crestal_exposure_mm: Optional[float]
    circumferential_slope_delta_mm: Optional[float]
    bone_profiler_overhang_mm: Optional[float]
    mucosa_evaluated: bool
    n_mucosa_triangles_hit: int
    supracrestal_soft_tissue_height_mm: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        CrestalPlatformDepthQC.validate(self)

    def validate(self) -> None:
        _check_dataclass_dict(self, _QC_FIELDS, label="qc", expected_type=CrestalPlatformDepthQC)

        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise CrestalDepthQCError("evidence_tier must be 'ESTIMATED'")
        if type(self.review_mode) is not str or self.review_mode != "draft_ai":
            raise CrestalDepthQCError("review_mode must be 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise CrestalDepthQCError("requires_doctor_confirmation must be True")

        _check_clean_id(self.case_id, "case_id")
        _check_clean_id(self.site_id, "site_id")

        if type(self.implant_type) is not str or self.implant_type not in VALID_IMPLANT_TYPES:
            raise CrestalDepthQCError("implant_type must be exact str in {'bone_level', 'tissue_level'}")
        _strict_exact_float(
            self.collar_polished_height_mm,
            "collar_polished_height_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )

        if type(self.platform_center_lps) is not tuple or len(self.platform_center_lps) != 3:
            raise CrestalDepthQCError("platform_center_lps must be a 3-tuple of exact floats")
        for idx in range(3):
            _strict_exact_float(self.platform_center_lps[idx], f"platform_center_lps[{idx}]")
        _assert_scaled_unit_vec3(self.axis_coronal_to_apical_lps, "axis_coronal_to_apical_lps")

        _strict_exact_float(
            self.platform_radius_mm,
            "platform_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )

        _check_dataclass_dict(
            self.thresholds,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=CrestalDepthThresholds,
        )
        CrestalDepthThresholds.validate(self.thresholds)

        n_crest = _strict_exact_int(self.n_crest_triangles_hit, "n_crest_triangles_hit", min_value=0)
        cov = _strict_exact_float(
            self.perimeter_coverage_fraction,
            "perimeter_coverage_fraction",
            allow_negative=False,
            allow_zero=True,
            max_abs=1.0,
        )
        if cov > 1.0:
            raise CrestalDepthQCError("perimeter_coverage_fraction must be in [0.0, 1.0]")

        if type(self.mucosa_evaluated) is not bool:
            raise CrestalDepthQCError("mucosa_evaluated must be exact bool")
        n_mucosa = _strict_exact_int(self.n_mucosa_triangles_hit, "n_mucosa_triangles_hit", min_value=0)

        if type(self.passed) is not bool:
            raise CrestalDepthQCError("passed must be exact bool")
        if type(self.status) is not str or self.status not in ("PASS", "FAIL", "UNKNOWN"):
            raise CrestalDepthQCError("status must be exact str in {'PASS', 'FAIL', 'UNKNOWN'}")
        reasons = _check_failure_reasons(self.failure_reasons, field_name="failure_reasons")

        if n_crest == 0:
            if (
                cov != 0.0
                or self.min_subcrestal_depth_mm is not None
                or self.mean_subcrestal_depth_mm is not None
                or self.max_subcrestal_depth_mm is not None
                or self.max_crestal_exposure_mm is not None
                or self.circumferential_slope_delta_mm is not None
                or self.bone_profiler_overhang_mm is not None
                or n_mucosa != 0
                or self.supracrestal_soft_tissue_height_mm is not None
            ):
                raise CrestalDepthQCError(
                    "all measured crestal/mucosa metrics must be None and coverage/hits == 0 when n_crest_triangles_hit == 0"
                )
            if self.passed is not False:
                raise CrestalDepthQCError("passed must be False when n_crest_triangles_hit == 0")
            if self.status == "UNKNOWN":
                if reasons != ("NO_CRESTAL_SURFACE_COVERAGE",):
                    raise CrestalDepthQCError(
                        "UNKNOWN status must have failure_reasons == ('NO_CRESTAL_SURFACE_COVERAGE',)"
                    )
            elif self.status == "FAIL":
                if reasons != ("MESH_TOPOLOGY_INVALID",):
                    raise CrestalDepthQCError(
                        "FAIL status with 0 crest hits must have failure_reasons == ('MESH_TOPOLOGY_INVALID',)"
                    )
            else:
                raise CrestalDepthQCError("PASS status forbidden when n_crest_triangles_hit == 0")
            return

        min_d = _strict_exact_float(self.min_subcrestal_depth_mm, "min_subcrestal_depth_mm")
        mean_d = _strict_exact_float(self.mean_subcrestal_depth_mm, "mean_subcrestal_depth_mm")
        max_d = _strict_exact_float(self.max_subcrestal_depth_mm, "max_subcrestal_depth_mm")
        exp_m = _strict_exact_float(self.max_crestal_exposure_mm, "max_crestal_exposure_mm", allow_negative=False)
        slope_m = _strict_exact_float(
            self.circumferential_slope_delta_mm,
            "circumferential_slope_delta_mm",
            allow_negative=False,
        )
        over_m = _strict_exact_float(
            self.bone_profiler_overhang_mm,
            "bone_profiler_overhang_mm",
            allow_negative=False,
        )

        if min_d > mean_d or mean_d > max_d:
            raise CrestalDepthQCError("subcrestal depth metrics violate strict min <= mean <= max")

        id_tol_min = 1e-12 * max(1.0, abs(min_d))
        id_tol_max = 1e-12 * max(1.0, abs(max_d))
        id_tol_delta = 1e-12 * max(1.0, abs(min_d), abs(max_d))
        if abs(exp_m - max(0.0, -min_d)) > id_tol_min:
            raise CrestalDepthQCError("max_crestal_exposure_mm contradicts max(0.0, -min_subcrestal_depth_mm)")
        if abs(slope_m - (max_d - min_d)) > id_tol_delta:
            raise CrestalDepthQCError("circumferential_slope_delta_mm contradicts max - min")
        if abs(over_m - max(0.0, max_d)) > id_tol_max:
            raise CrestalDepthQCError("bone_profiler_overhang_mm contradicts max(0.0, max_subcrestal_depth_mm)")

        st_h: Optional[float]
        if not self.mucosa_evaluated:
            if n_mucosa != 0 or self.supracrestal_soft_tissue_height_mm is not None:
                raise CrestalDepthQCError("mucosa metrics must be 0/None when mucosa_evaluated is False")
            st_h = None
        else:
            if n_mucosa == 0:
                if self.supracrestal_soft_tissue_height_mm is not None:
                    raise CrestalDepthQCError("supracrestal_soft_tissue_height_mm must be None when n_mucosa_triangles_hit == 0")
                st_h = None
            else:
                st_h = _strict_exact_float(
                    self.supracrestal_soft_tissue_height_mm,
                    "supracrestal_soft_tissue_height_mm",
                )

        exp_status, exp_passed, exp_reasons = _evaluate_clinical_reasons(
            min_depth=min_d,
            max_depth=max_d,
            exposure=exp_m,
            slope_delta=slope_m,
            overhang=over_m,
            mucosa_evaluated=self.mucosa_evaluated,
            soft_tissue_height=st_h,
            thresholds=self.thresholds,
        )
        if reasons != exp_reasons or self.passed is not exp_passed or self.status != exp_status:
            raise CrestalDepthQCError(
                "CrestalPlatformDepthQC status/passed/failure_reasons contradict measured metrics"
            )


_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrestalPlatformDepthQC))


# ---------------------------------------------------------------------------
# Mesh Validation + Coincident-Vertex Welding
# ---------------------------------------------------------------------------

def _validate_and_weld_mesh(
    vertices_lps: Any,
    faces: Any,
    label: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate triangle mesh fail-closed, weld coincident vertices, and return ``(V, F, is_closed_face)``.

    Steps (strict order):
    1. Reject non-sequence/bool/object-poisoned/NaN/Inf/``1e200``/``10**400``/out-of-range inputs.
    2. Reject repeated raw vertex indices in any face.
    3. Weld exact & sub-``1e-12 mm`` coincident vertices BEFORE degenerate, manifold, directed
       half-edge orientation, per-component closed signed-volume, and self-intersection checks
       (catching STL-soup disguised non-manifold edges, flipped faces, and inverted closed shells).
    """
    if vertices_lps is None or isinstance(
        vertices_lps, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise CrestalDepthQCError(f"{label}_vertices_lps must be a 2D (N, 3) finite numeric array")
    if faces is None or isinstance(faces, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise CrestalDepthQCError(f"{label}_faces must be a 2D (M, 3) integer index array")

    if isinstance(vertices_lps, np.ndarray):
        raw_v = vertices_lps
        if raw_v.ndim != 2 or raw_v.shape[1] != 3 or raw_v.shape[0] < 3:
            raise CrestalDepthQCError(f"{label}_vertices_lps must have shape (N >= 3, 3)")
        if raw_v.dtype == bool or raw_v.dtype.kind == "b":
            raise CrestalDepthQCError(f"{label}_vertices_lps cannot have boolean dtype")
        if raw_v.dtype == object:
            flat_v = [_strict_real(x, f"{label}_vertices_lps", max_abs=_MAX_COORD_MM) for x in raw_v.ravel()]
            V_raw = np.asarray(flat_v, dtype=np.float64).reshape(raw_v.shape)
        elif raw_v.dtype.kind in "iuf":
            with np.errstate(over="ignore", invalid="ignore"):
                V_raw = np.asarray(raw_v, dtype=np.float64)
        else:
            raise CrestalDepthQCError(f"{label}_vertices_lps must have real numeric dtype")
    else:
        if not isinstance(vertices_lps, Sequence):
            raise CrestalDepthQCError(f"{label}_vertices_lps must be a 2D ndarray or sequence of 3D points")
        if len(vertices_lps) < 3:
            raise CrestalDepthQCError(f"{label}_vertices_lps must have shape (N >= 3, 3)")
        v_rows = [_strict_vec3(row, f"{label}_vertices_lps[{i}]", max_abs=_MAX_COORD_MM) for i, row in enumerate(vertices_lps)]
        V_raw = np.asarray(v_rows, dtype=np.float64)

    if not np.all(np.isfinite(V_raw)) or float(np.max(np.abs(V_raw))) > _MAX_COORD_MM:
        raise CrestalDepthQCError(f"{label}_vertices_lps contains non-finite or extreme coordinates")

    n_v_raw = int(V_raw.shape[0])

    if isinstance(faces, np.ndarray):
        raw_f = faces
        if raw_f.ndim != 2 or raw_f.shape[1] != 3 or raw_f.shape[0] < 1:
            raise CrestalDepthQCError(f"{label}_faces must have shape (M >= 1, 3)")
        if raw_f.dtype == bool or raw_f.dtype.kind == "b":
            raise CrestalDepthQCError(f"{label}_faces cannot have boolean dtype")
        if raw_f.dtype == object:
            flat_f: List[int] = []
            for x in raw_f.ravel():
                if isinstance(x, (bool, np.bool_)) or type(x) not in _INT_SCALAR_TYPES:
                    raise CrestalDepthQCError(f"{label}_faces must contain exact integer indices")
                iv = int(x)
                if iv < 0 or iv >= n_v_raw:
                    raise CrestalDepthQCError(f"{label}_faces contains out-of-range vertex index")
                flat_f.append(iv)
            try:
                F_raw = np.asarray(flat_f, dtype=np.int64).reshape(raw_f.shape)
            except (OverflowError, TypeError, ValueError):
                raise CrestalDepthQCError(f"{label}_faces contains invalid integer index") from None
        elif raw_f.dtype.kind in "iu":
            if int(np.min(raw_f)) < 0 or int(np.max(raw_f)) >= n_v_raw:
                raise CrestalDepthQCError(f"{label}_faces contains out-of-range vertex index")
            try:
                F_raw = np.asarray(raw_f, dtype=np.int64)
            except (OverflowError, TypeError, ValueError):
                raise CrestalDepthQCError(f"{label}_faces contains invalid integer index") from None
        else:
            raise CrestalDepthQCError(f"{label}_faces must have integer dtype")
    else:
        if not isinstance(faces, Sequence):
            raise CrestalDepthQCError(f"{label}_faces must be a 2D ndarray or sequence of 3-index triangles")
        if len(faces) < 1:
            raise CrestalDepthQCError(f"{label}_faces must have shape (M >= 1, 3)")
        f_rows: List[Tuple[int, int, int]] = []
        for fi, row in enumerate(faces):
            if (
                row is None
                or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset))
                or not isinstance(row, Iterable)
            ):
                raise CrestalDepthQCError(f"{label}_faces[{fi}]: expected 3 integer indices")
            idxs: List[int] = []
            for k_idx, item in enumerate(row):
                if k_idx >= 3:
                    raise CrestalDepthQCError(f"{label}_faces[{fi}]: expected exactly 3 integer indices")
                if isinstance(item, (bool, np.bool_)) or type(item) not in _INT_SCALAR_TYPES:
                    raise CrestalDepthQCError(f"{label}_faces[{fi}]: expected exact integer index")
                iv = int(item)
                if iv < 0 or iv >= n_v_raw:
                    raise CrestalDepthQCError(f"{label}_faces[{fi}]: out-of-range vertex index")
                idxs.append(iv)
            if len(idxs) != 3:
                raise CrestalDepthQCError(f"{label}_faces[{fi}]: expected exactly 3 integer indices")
            f_rows.append((idxs[0], idxs[1], idxs[2]))
        try:
            F_raw = np.asarray(f_rows, dtype=np.int64)
        except (OverflowError, TypeError, ValueError):
            raise CrestalDepthQCError(f"{label}_faces contains invalid integer index") from None

    if int(np.min(F_raw)) < 0 or int(np.max(F_raw)) >= n_v_raw:
        raise CrestalDepthQCError(f"{label}_faces contains out-of-range vertex index")
    if np.any((F_raw[:, 0] == F_raw[:, 1]) | (F_raw[:, 1] == F_raw[:, 2]) | (F_raw[:, 2] == F_raw[:, 0])):
        raise CrestalDepthQCError(f"{label}_faces contains degenerate face with repeated vertex index")

    # Compact to referenced vertices and weld exact + sub-1e-12 mm coincident vertices.
    V_norm = np.where(V_raw == 0.0, 0.0, V_raw)
    used_raw, F_compact = np.unique(F_raw.ravel(), return_inverse=True)
    F_compact = F_compact.reshape(F_raw.shape).astype(np.int64, copy=False)
    V_used = V_norm[used_raw]

    V_welded, inv_exact = np.unique(V_used, axis=0, return_inverse=True)
    inv_exact = np.asarray(inv_exact, dtype=np.int64).reshape(-1)
    F = inv_exact[F_compact]
    V = np.ascontiguousarray(V_welded, dtype=np.float64)

    # Also weld sub-1e-12 mm coincident vertices (after recentering for SE(3) 1000 mm invariance).
    v_origin = _two_pass_mean(V)
    if not np.all(np.isfinite(v_origin)):
        raise CrestalDepthQCError(f"{label} mesh centroid is non-finite")
    with np.errstate(over="ignore", invalid="ignore"):
        Vc = V - v_origin
    if not np.all(np.isfinite(Vc)):
        raise CrestalDepthQCError(f"{label} recentered mesh vertices overflowed float64")

    if len(V) >= 2:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        pairs = cKDTree(Vc).query_pairs(_WELD_TOL, output_type="ndarray")
        if pairs.shape[0] > 0:
            n_cur = int(V.shape[0])
            g_w = coo_matrix(
                (np.ones(pairs.shape[0], dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                shape=(n_cur, n_cur),
            )
            n_comp_w, lab_w = connected_components(g_w, directed=False)
            cnt_w = np.bincount(lab_w, minlength=n_comp_w).astype(np.float64)
            Vc_new = (
                np.stack([np.bincount(lab_w, weights=Vc[:, c], minlength=n_comp_w) for c in range(3)], axis=1)
                / cnt_w[:, None]
            )
            V = np.ascontiguousarray(Vc_new + v_origin, dtype=np.float64)
            Vc = np.ascontiguousarray(Vc_new, dtype=np.float64)
            F = lab_w[F].astype(np.int64, copy=False)

    n_v = int(V.shape[0])
    n_f = int(F.shape[0])
    if n_v < 3 or n_f < 1:
        raise CrestalDepthQCError(f"{label} mesh collapsed after welding coincident vertices")

    # Fail-closed degenerate face check AFTER welding (never silently drop bad faces!).
    if np.any((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])):
        raise CrestalDepthQCError(f"{label} mesh contains degenerate face with coincident vertices")

    with np.errstate(over="ignore", invalid="ignore"):
        e1 = Vc[F[:, 1]] - Vc[F[:, 0]]
        e2 = Vc[F[:, 2]] - Vc[F[:, 0]]
        cr = np.cross(e1, e2)
        twice_area = np.linalg.norm(cr, axis=1)
    if not np.all(np.isfinite(twice_area)) or np.any(twice_area <= 2.0 * _DEGEN_AREA_TOL):
        raise CrestalDepthQCError(f"{label} mesh contains degenerate zero-area triangle")

    # Full manifoldness + directed half-edge orientation + per-component closed signed volume.
    d01 = F[:, [0, 1]]
    d12 = F[:, [1, 2]]
    d20 = F[:, [2, 0]]
    dir_edges = np.concatenate([d01, d12, d20], axis=0)
    undir_edges = np.sort(dir_edges, axis=1)
    face_ids_all = np.tile(np.arange(n_f, dtype=np.int64), 3)

    if n_v <= 3_000_000_000:
        dir_keys = dir_edges[:, 0] * n_v + dir_edges[:, 1]
        s_dir = np.sort(dir_keys)
        if len(s_dir) > 1 and np.any(s_dir[1:] == s_dir[:-1]):
            raise CrestalDepthQCError(
                f"{label} mesh has duplicate directed half-edge (inconsistent winding or non-manifold)"
            )
        undir_keys = undir_edges[:, 0] * n_v + undir_edges[:, 1]
        order = np.argsort(undir_keys, kind="mergesort")
        s_keys = undir_keys[order]
        diff_mask = np.empty(len(s_keys), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = s_keys[1:] != s_keys[:-1]
    else:
        d_order = np.lexsort((dir_edges[:, 1], dir_edges[:, 0]))
        s_dir = dir_edges[d_order]
        if len(s_dir) > 1 and np.any((s_dir[1:, 0] == s_dir[:-1, 0]) & (s_dir[1:, 1] == s_dir[:-1, 1])):
            raise CrestalDepthQCError(
                f"{label} mesh has duplicate directed half-edge (inconsistent winding or non-manifold)"
            )
        order = np.lexsort((undir_edges[:, 1], undir_edges[:, 0]))
        s_u = undir_edges[order]
        diff_mask = np.empty(len(s_u), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = (s_u[1:, 0] != s_u[:-1, 0]) | (s_u[1:, 1] != s_u[:-1, 1])

    run_starts = np.flatnonzero(diff_mask)
    run_counts = np.diff(np.append(run_starts, len(order)))
    if np.any(run_counts > 2):
        raise CrestalDepthQCError(f"{label} mesh contains non-manifold edge shared by > 2 faces")

    sorted_fids = face_ids_all[order]
    has_boundary_face = np.zeros(n_f, dtype=bool)
    bnd_runs = run_counts == 1
    if np.any(bnd_runs):
        has_boundary_face[sorted_fids[run_starts[bnd_runs]]] = True

    is_closed_face = np.zeros(n_f, dtype=bool)
    cnt2_starts = run_starts[run_counts == 2]
    if len(cnt2_starts) > 0:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        fa = sorted_fids[cnt2_starts]
        fb = sorted_fids[cnt2_starts + 1]
        rows = np.concatenate([fa, fb])
        cols = np.concatenate([fb, fa])
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
        n_comp, comp_labels = connected_components(adj, directed=False)
        for cid in range(int(n_comp)):
            c_mask = comp_labels == cid
            if np.any(has_boundary_face[c_mask]):
                continue
            cf = F[c_mask]
            if len(cf) < 4:
                raise CrestalDepthQCError(f"{label} mesh contains degenerate closed component with < 4 faces")
            c_vidx = np.unique(cf)
            c_origin = _two_pass_mean(Vc[c_vidx])
            if not np.all(np.isfinite(c_origin)):
                raise CrestalDepthQCError(f"{label} mesh closed component centroid is non-finite")
            with np.errstate(over="ignore", invalid="ignore"):
                a_c = Vc[cf[:, 0]] - c_origin
                b_c = Vc[cf[:, 1]] - c_origin
                c_c = Vc[cf[:, 2]] - c_origin
                vol_terms = np.einsum("ij,ij->i", a_c, np.cross(b_c, c_c))
            signed_vol = _safe_fsum(vol_terms, f"{label}_signed_volume") / 6.0
            if not math.isfinite(signed_vol) or signed_vol <= 0.0:
                raise CrestalDepthQCError(
                    f"{label} mesh closed component has non-positive signed volume (inverted normals)"
                )
            is_closed_face[c_mask] = True

    # Full self-intersection check on welded recentered mesh (both open and closed components!).
    from ivn.mesh_selfint import self_intersections

    try:
        n_hits, _ = self_intersections(Vc, F, backend="numpy", check_patch=True)
    except Exception:
        raise CrestalDepthQCError(f"{label} mesh self-intersection check failed") from None
    if int(n_hits) > 0:
        raise CrestalDepthQCError(f"{label} mesh is self-intersecting (invalid surface topology)")

    return V, F, is_closed_face


# ---------------------------------------------------------------------------
# Exact Continuous Circle-to-Triangle & Disk-to-Triangle Geometry
# ---------------------------------------------------------------------------

def _segment_circle_roots_stable(
    px: float,
    py: float,
    qx: float,
    qy: float,
    radius: float,
) -> List[float]:
    """Cancellation-free exact roots ``t in [0, 1]`` where ``|P + t(Q - P)| == radius``."""
    dx = qx - px
    dy = qy - py
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-14:
        return []
    inv_len = 1.0 / seg_len
    ux = dx * inv_len
    uy = dy * inv_len
    # Closest point on infinite line to origin: t_s = -(P . u) along unit direction u.
    s_mid = -(px * ux + py * uy)
    d_perp = abs(px * uy - py * ux)
    tol_r = 1e-12 * max(1.0, radius)
    if d_perp > radius + tol_r:
        return []
    if d_perp >= radius:
        ds = 0.0
    else:
        ds = math.sqrt((radius - d_perp) * (radius + d_perp))
    t1 = (s_mid - ds) * inv_len
    t2 = (s_mid + ds) * inv_len
    roots: List[float] = []
    for t in (t1, t2):
        if -1e-12 <= t <= 1.0 + 1e-12:
            tc = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            if not any(abs(tc - r) <= 1e-12 for r in roots):
                roots.append(tc)
    roots.sort()
    return roots


def _segment_min_dist_origin(px: float, py: float, qx: float, qy: float) -> float:
    dx = qx - px
    dy = qy - py
    a = dx * dx + dy * dy
    if a <= 1e-28:
        return math.hypot(px, py)
    t = -(px * dx + py * dy) / a
    if t <= 0.0:
        return math.hypot(px, py)
    if t >= 1.0:
        return math.hypot(qx, qy)
    return math.hypot(px + t * dx, py + t * dy)


def _tri_min_dist_origin(
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    u2: float,
    v2: float,
    det2: float,
) -> float:
    if abs(det2) > 1e-24 and _point_in_tri_2d(0.0, 0.0, u0, v0, u1, v1, u2, v2, det2, tol=1e-11):
        return 0.0
    return min(
        _segment_min_dist_origin(u0, v0, u1, v1),
        _segment_min_dist_origin(u1, v1, u2, v2),
        _segment_min_dist_origin(u2, v2, u0, v0),
    )


def _point_in_tri_2d(
    px: float,
    py: float,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    u2: float,
    v2: float,
    det2: float,
    *,
    tol: float = 1e-10,
) -> bool:
    inv_d = 1.0 / det2
    w1 = ((px - u0) * (v2 - v0) - (py - v0) * (u2 - u0)) * inv_d
    w2 = ((u1 - u0) * (py - v0) - (v1 - v0) * (px - u0)) * inv_d
    w0 = 1.0 - w1 - w2
    return (w0 >= -tol) and (w1 >= -tol) and (w2 >= -tol)


def _h_bary_clamped(
    px: float,
    py: float,
    u0: float,
    v0: float,
    h0: float,
    u1: float,
    v1: float,
    h1: float,
    u2: float,
    v2: float,
    h2: float,
    inv_det2: float,
) -> float:
    w1 = ((px - u0) * (v2 - v0) - (py - v0) * (u2 - u0)) * inv_det2
    w2 = ((u1 - u0) * (py - v0) - (v1 - v0) * (px - u0)) * inv_det2
    w0 = 1.0 - w1 - w2
    if w0 < 0.0:
        w0 = 0.0
    if w1 < 0.0:
        w1 = 0.0
    if w2 < 0.0:
        w2 = 0.0
    s = w0 + w1 + w2
    if s <= 0.0:
        return (h0 + h1 + h2) / 3.0
    return (w0 * h0 + w1 * h1 + w2 * h2) / s


def _sinc(x: float) -> float:
    ax = abs(x)
    if ax < 1e-4:
        x2 = x * x
        return 1.0 - x2 * (1.0 / 6.0 - x2 / 120.0)
    return math.sin(x) / x


def _split_arc_to_0_2pi(theta_a: float, theta_b: float) -> List[Tuple[float, float]]:
    """Normalize an arc ``[theta_a, theta_b]`` (length <= 2*pi) into disjoint intervals in ``[0, 2*pi]``."""
    span = theta_b - theta_a
    if span <= 0.0:
        return []
    if span >= _TWO_PI - 1e-12:
        return [(0.0, _TWO_PI)]
    a = theta_a % _TWO_PI
    b = a + span
    if b <= _TWO_PI:
        return [(a, b)]
    return [(a, _TWO_PI), (0.0, b - _TWO_PI)]


def _merge_arc_union_rad(intervals: List[Tuple[float, float]]) -> float:
    """Exact total angular length (radians in ``[0, 2*pi]``) of the union of arc intervals."""
    if not intervals:
        return 0.0
    sorted_iv = sorted(intervals)
    cur_a, cur_b = sorted_iv[0]
    total = 0.0
    for a, b in sorted_iv[1:]:
        if a <= cur_b + 1e-12:
            if b > cur_b:
                cur_b = b
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    if total < 0.0:
        return 0.0
    if total > _TWO_PI:
        return _TWO_PI
    return total


def _intersect_triangle_with_circle_exact(
    u0: float,
    v0: float,
    h0: float,
    u1: float,
    v1: float,
    h1: float,
    u2: float,
    v2: float,
    h2: float,
    radius: float,
) -> Optional[Tuple[float, float, List[Tuple[float, float]], float, float]]:
    """Exact continuous intersection of 3D triangle with circular perimeter cylinder ``u^2 + v^2 == radius^2``.

    Returns ``(h_min, h_max, arc_intervals_0_2pi, total_arc_rad, integral_h_dtheta)`` or ``None``
    when the triangle does not intersect the perimeter circle (rejecting single-point exterior grazing).
    """
    du1, dv1, dh1 = u1 - u0, v1 - v0, h1 - h0
    du2, dv2, dh2 = u2 - u0, v2 - v0, h2 - h0
    nx = dv1 * dh2 - dh1 * dv2
    ny = dh1 * du2 - du1 * dh2
    det2 = du1 * dv2 - dv1 * du2
    n_len = math.hypot(nx, ny, det2)
    if not math.isfinite(n_len) or n_len <= 2.0 * _DEGEN_AREA_TOL:
        return None

    cos_tilt = abs(det2) / n_len
    inner_margin = radius - 1e-9 * max(1.0, radius)
    # By strict convexity of the disk D_radius, any triangle with a non-degenerate arc or interior
    # chord crossing S^1_radius MUST contain a point strictly inside r < radius. Rejecting triangles
    # with min_dist >= inner_margin eliminates SE(3) 1000 mm tangent-grazing sqrt(delta/R) artifacts
    # uniformly for all radii.
    if _tri_min_dist_origin(u0, v0, u1, v1, u2, v2, det2) >= inner_margin:
        return None

    verts = ((u0, v0, h0), (u1, v1, h1), (u2, v2, h2))
    edges = ((verts[0], verts[1]), (verts[1], verts[2]), (verts[2], verts[0]))

    # Collect exact edge-circle intersections (angle in [-pi, pi), exact edge-interpolated h).
    edge_hits: List[Tuple[float, float]] = []
    for (ax, ay, ah), (bx, by, bh) in edges:
        for t in _segment_circle_roots_stable(ax, ay, bx, by, radius):
            ix = ax if t == 0.0 else (bx if t == 1.0 else ax + t * (bx - ax))
            iy = ay if t == 0.0 else (by if t == 1.0 else ay + t * (by - ay))
            ih = ah if t == 0.0 else (bh if t == 1.0 else ah + t * (bh - ah))
            edge_hits.append((math.atan2(iy, ix), ih))

    # Case 1: Pure or near-vertical triangle (no division by det2).
    if cos_tilt <= 1e-9 or abs(det2) <= 1e-12 * max(1.0, du1 * du1 + dv1 * dv1, du2 * du2 + dv2 * dv2):
        # Include any vertex lying right on the perimeter circle (e.g. vertical edge on cylinder).
        tol_r = 1e-9 * max(1.0, radius)
        for vx, vy, vh in verts:
            if abs(math.hypot(vx, vy) - radius) <= tol_r:
                edge_hits.append((math.atan2(vy, vx), vh))
        if not edge_hits:
            return None
        hs = [h for _, h in edge_hits]
        return min(hs), max(hs), [], 0.0, 0.0

    # Case 2: Non-vertical triangle — exact affine h(u, v) = g_u * u + g_v * v + h_const.
    inv_det2 = 1.0 / det2
    g_u = (dh1 * dv2 - dh2 * dv1) * inv_det2
    g_v = (du1 * dh2 - du2 * dh1) * inv_det2
    g_norm = math.hypot(g_u, g_v)

    # Group/deduplicate edge-circle intersection angles on [-pi, pi) (keeping min/max h if coincident).
    edge_hits.sort(key=lambda item: item[0])
    unique_ang: List[float] = []
    unique_h_lo: List[float] = []
    unique_h_hi: List[float] = []
    ang_tol = 1e-11
    for ang, hv in edge_hits:
        if unique_ang and abs(ang - unique_ang[-1]) <= ang_tol:
            if hv < unique_h_lo[-1]:
                unique_h_lo[-1] = hv
            if hv > unique_h_hi[-1]:
                unique_h_hi[-1] = hv
        else:
            unique_ang.append(ang)
            unique_h_lo.append(hv)
            unique_h_hi.append(hv)
    # Merge wrap-around near -pi / +pi.
    if len(unique_ang) >= 2 and abs((unique_ang[0] + _TWO_PI) - unique_ang[-1]) <= ang_tol:
        if unique_h_lo[-1] < unique_h_lo[0]:
            unique_h_lo[0] = unique_h_lo[-1]
        if unique_h_hi[-1] > unique_h_hi[0]:
            unique_h_hi[0] = unique_h_hi[-1]
        unique_ang.pop()
        unique_h_lo.pop()
        unique_h_hi.pop()

    # Subcase 2a: No edge crosses the circle -> either full circle S^1_R is strictly inside T_2D, or disjoint.
    if not unique_ang:
        if _point_in_tri_2d(radius, 0.0, u0, v0, u1, v1, u2, v2, det2, tol=1e-10) and _point_in_tri_2d(
            -radius, 0.0, u0, v0, u1, v1, u2, v2, det2, tol=1e-10
        ):
            h_ctr = _h_bary_clamped(0.0, 0.0, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2)
            if g_norm > 1e-15:
                inv_g = radius / g_norm
                h_neg = _h_bary_clamped(
                    -g_u * inv_g, -g_v * inv_g, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2
                )
                h_pos = _h_bary_clamped(
                    g_u * inv_g, g_v * inv_g, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2
                )
                tri_h_min = min(h_neg, h_pos)
                tri_h_max = max(h_neg, h_pos)
            else:
                tri_h_min = h_ctr
                tri_h_max = h_ctr
            return tri_h_min, tri_h_max, [(0.0, _TWO_PI)], _TWO_PI, _TWO_PI * h_ctr
        return None

    # Subcase 2b: Partition S^1_R into m open arcs and test each arc midpoint in T_2D.
    m = len(unique_ang)
    theta_pos = math.atan2(g_v, g_u) if g_norm > 1e-15 else 0.0
    theta_neg = math.atan2(-g_v, -g_u) if g_norm > 1e-15 else 0.0

    cand_h: List[float] = []
    arc_intervals: List[Tuple[float, float]] = []
    total_arc = 0.0
    total_int_h = 0.0

    for k in range(m):
        ta = unique_ang[k]
        nxt = (k + 1) % m
        tb = unique_ang[nxt] if nxt > 0 else unique_ang[0] + _TWO_PI
        dtheta = tb - ta
        if dtheta <= 1e-9:
            continue

        t_mid = 0.5 * (ta + tb)
        mx = radius * math.cos(t_mid)
        my = radius * math.sin(t_mid)
        if not _point_in_tri_2d(mx, my, u0, v0, u1, v1, u2, v2, det2, tol=1e-10):
            continue

        # Accepted continuous arc [ta, tb] inside T_2D!
        h_a_lo, h_a_hi = unique_h_lo[k], unique_h_hi[k]
        h_b_lo, h_b_hi = unique_h_lo[nxt], unique_h_hi[nxt]
        arc_hs = [h_a_lo, h_a_hi, h_b_lo, h_b_hi]

        if g_norm > 1e-15:
            for phi in (theta_pos, theta_neg):
                rel_phi = (phi - ta) % _TWO_PI
                if 1e-12 < rel_phi < dtheta - 1e-12:
                    ex = radius * math.cos(phi)
                    ey = radius * math.sin(phi)
                    arc_hs.append(_h_bary_clamped(ex, ey, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2))

        arc_min = min(arc_hs)
        arc_max = max(arc_hs)
        cand_h.append(arc_min)
        cand_h.append(arc_max)

        # Cancellation-free exact arc integral of affine h(theta) over [ta, tb].
        h_mid = _h_bary_clamped(mx, my, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2)
        half_dt = 0.5 * dtheta
        one_minus_sinc = 1.0 - _sinc(half_dt)
        arc_mean = h_mid - one_minus_sinc * (g_u * mx + g_v * my)
        if arc_mean < arc_min:
            arc_mean = arc_min
        elif arc_mean > arc_max:
            arc_mean = arc_max

        arc_intervals.extend(_split_arc_to_0_2pi(ta, tb))
        total_arc += dtheta
        total_int_h += dtheta * arc_mean

    if not cand_h:
        return None
    return min(cand_h), max(cand_h), arc_intervals, total_arc, total_int_h


def _min_height_triangle_in_disk_exact(
    u0: float,
    v0: float,
    h0: float,
    u1: float,
    v1: float,
    h1: float,
    u2: float,
    v2: float,
    h2: float,
    radius: float,
) -> Optional[float]:
    """Exact continuous minimum axial height ``h`` of 3D triangle over closed platform disk ``u^2 + v^2 <= radius^2``.

    Rejects exterior single-point tangent grazing consistently across ``SE(3) 1000 mm`` poses.
    """
    du1, dv1, dh1 = u1 - u0, v1 - v0, h1 - h0
    du2, dv2, dh2 = u2 - u0, v2 - v0, h2 - h0
    nx = dv1 * dh2 - dh1 * dv2
    ny = dh1 * du2 - du1 * dh2
    det2 = du1 * dv2 - dv1 * du2
    n_len = math.hypot(nx, ny, det2)
    if not math.isfinite(n_len) or n_len <= 2.0 * _DEGEN_AREA_TOL:
        return None

    inner_margin = radius - 1e-9 * max(1.0, radius)
    if _tri_min_dist_origin(u0, v0, u1, v1, u2, v2, det2) >= inner_margin:
        return None

    r2 = radius * radius
    tol_r2 = r2 + 1e-12 * max(1.0, r2)
    verts = ((u0, v0, h0), (u1, v1, h1), (u2, v2, h2))
    edges = ((verts[0], verts[1]), (verts[1], verts[2]), (verts[2], verts[0]))

    cand_h: List[float] = []
    for ux, vx, hx in verts:
        if ux * ux + vx * vx <= tol_r2:
            cand_h.append(hx)
    for (ax, ay, ah), (bx, by, bh) in edges:
        for t in _segment_circle_roots_stable(ax, ay, bx, by, radius):
            cand_h.append(ah if t == 0.0 else (bh if t == 1.0 else ah + t * (bh - ah)))

    cos_tilt = abs(det2) / n_len
    if cos_tilt > 1e-9 and abs(det2) > 1e-12 * max(1.0, du1 * du1 + dv1 * dv1, du2 * du2 + dv2 * dv2):
        inv_det2 = 1.0 / det2
        g_u = (dh1 * dv2 - dh2 * dv1) * inv_det2
        g_v = (du1 * dh2 - du2 * dh1) * inv_det2
        g_norm = math.hypot(g_u, g_v)
        if g_norm > 1e-15:
            inv_g = radius / g_norm
            ex = -g_u * inv_g
            ey = -g_v * inv_g
            if _point_in_tri_2d(ex, ey, u0, v0, u1, v1, u2, v2, det2, tol=1e-10):
                cand_h.append(_h_bary_clamped(ex, ey, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2))
        elif _point_in_tri_2d(0.0, 0.0, u0, v0, u1, v1, u2, v2, det2, tol=1e-10):
            cand_h.append(_h_bary_clamped(0.0, 0.0, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2))
        if not cand_h and _point_in_tri_2d(0.0, 0.0, u0, v0, u1, v1, u2, v2, det2, tol=1e-10):
            h_ctr = _h_bary_clamped(0.0, 0.0, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2)
            cand_h.append(h_ctr - radius * g_norm)

    if not cand_h:
        return None
    return min(cand_h)


# ---------------------------------------------------------------------------
# Public Evaluator
# ---------------------------------------------------------------------------

def evaluate_crestal_platform_depth_qc(
    platform_spec: CrestalPlatformSpec,
    bone_crest_vertices_lps: Any,
    bone_crest_faces: Any,
    *,
    thresholds: CrestalDepthThresholds,
    mucosa_vertices_lps: Any = None,
    mucosa_faces: Any = None,
    case_id: str = "CRD-46",
) -> CrestalPlatformDepthQC:
    """Evaluate exact continuous 360° crestal platform depth, bone-profiling overhang & soft-tissue height.

    100% ``SE(3) 1000 mm``-invariant: recenters all mesh vertices at ``platform_spec.platform_center_lps``
    in ``float64`` prior to projecting into the implant platform frame ``(u, v, c)`` with coronal unit
    vector ``c_hat = -axis_coronal_to_apical_lps``, where positive ``h = (X - P0) . c_hat`` denotes
    subcrestal bone depth coronal to the platform and negative ``h`` denotes supracrestal exposure.
    """
    if type(platform_spec) is not CrestalPlatformSpec:
        raise CrestalDepthQCError("platform_spec must be exact CrestalPlatformSpec")
    CrestalPlatformSpec.validate(platform_spec)

    if type(thresholds) is not CrestalDepthThresholds:
        raise CrestalDepthQCError("thresholds must be exact CrestalDepthThresholds")
    CrestalDepthThresholds.validate(thresholds)

    clean_case_id = _check_clean_id(case_id, "case_id")

    has_mv = mucosa_vertices_lps is not None
    has_mf = mucosa_faces is not None
    if has_mv != has_mf:
        raise CrestalDepthQCError("mucosa_vertices_lps and mucosa_faces must both be provided or both be None")
    mucosa_provided = has_mv and has_mf

    # Always validate both meshes fail-closed before any early coverage return!
    Vb, Fb, b_closed = _validate_and_weld_mesh(bone_crest_vertices_lps, bone_crest_faces, "bone_crest")
    Vm: Optional[np.ndarray] = None
    Fm: Optional[np.ndarray] = None
    m_closed: Optional[np.ndarray] = None
    if mucosa_provided:
        Vm, Fm, m_closed = _validate_and_weld_mesh(mucosa_vertices_lps, mucosa_faces, "mucosa")

    plat_arr = np.array(platform_spec.platform_center_lps, dtype=np.float64)
    a_hat = np.array(platform_spec.axis_coronal_to_apical_lps, dtype=np.float64)
    # Coronal unit vector (pointing from platform up toward oral cavity / mucosa / bone crest above platform).
    c_hat = -a_hat
    u_hat, v_hat, c_hat = _build_orthonormal_frame(c_hat)
    radius = float(platform_spec.platform_radius_mm)

    # Recenter bone crest vertices at platform_center_lps FIRST in float64 for SE(3) 1000 mm invariance!
    with np.errstate(over="ignore", invalid="ignore"):
        rel_b = Vb - plat_arr
        ub = rel_b @ u_hat
        vb = rel_b @ v_hat
        hb = rel_b @ c_hat
    if not (np.all(np.isfinite(ub)) and np.all(np.isfinite(vb)) and np.all(np.isfinite(hb))):
        raise CrestalDepthQCError("non-finite local platform projections on bone_crest")

    # Vectorized broadphase for triangles whose 2D AABB can intersect the circle r == radius.
    ub_t = ub[Fb]
    vb_t = vb[Fb]
    b_cand_mask = (
        (np.min(ub_t, axis=1) <= radius + _EPS_GEOM)
        & (np.max(ub_t, axis=1) >= -radius - _EPS_GEOM)
        & (np.min(vb_t, axis=1) <= radius + _EPS_GEOM)
        & (np.max(vb_t, axis=1) >= -radius - _EPS_GEOM)
    )
    b_cand_indices = np.flatnonzero(b_cand_mask)

    n_crest_hit = 0
    global_h_min = float("inf")
    global_h_max = float("-inf")
    all_arc_intervals: List[Tuple[float, float]] = []
    total_arc_rad = 0.0
    total_h_arc_int = 0.0
    fallback_vert_hs: List[float] = []

    for fi in b_cand_indices.tolist():
        i0, i1, i2 = int(Fb[fi, 0]), int(Fb[fi, 1]), int(Fb[fi, 2])
        u0, v0, h0 = float(ub[i0]), float(vb[i0]), float(hb[i0])
        u1, v1, h1 = float(ub[i1]), float(vb[i1]), float(hb[i1])
        u2, v2, h2 = float(ub[i2]), float(vb[i2]), float(hb[i2])

        # On closed solid bone meshes, select only coronal-facing crestal faces (n . c_hat > 0),
        # culling apical basal jaw cortex (n . c_hat < 0) and vertical side walls.
        if bool(b_closed[fi]):
            du1, dv1, dh1 = u1 - u0, v1 - v0, h1 - h0
            du2, dv2, dh2 = u2 - u0, v2 - v0, h2 - h0
            nx = dv1 * dh2 - dh1 * dv2
            ny = dh1 * du2 - du1 * dh2
            nz = du1 * dv2 - dv1 * du2
            n_len = math.hypot(nx, ny, nz)
            if not math.isfinite(n_len) or n_len <= 2.0 * _DEGEN_AREA_TOL:
                raise CrestalDepthQCError("degenerate triangle normal on bone_crest")
            if (nz / n_len) <= 1e-12:
                continue

        hit = _intersect_triangle_with_circle_exact(u0, v0, h0, u1, v1, h1, u2, v2, h2, radius)
        if hit is None:
            continue
        tri_h_min, tri_h_max, tri_arcs, tri_arc_len, tri_h_int = hit
        n_crest_hit += 1
        if tri_h_min < global_h_min:
            global_h_min = tri_h_min
        if tri_h_max > global_h_max:
            global_h_max = tri_h_max
        if tri_arc_len > 0.0:
            all_arc_intervals.extend(tri_arcs)
            total_arc_rad += tri_arc_len
            total_h_arc_int += tri_h_int
        else:
            fallback_vert_hs.append(0.5 * (tri_h_min + tri_h_max))

    # Fail-closed UNKNOWN when bone_crest mesh does not cover/intersect the platform perimeter!
    if n_crest_hit == 0:
        return CrestalPlatformDepthQC(
            case_id=clean_case_id,
            site_id=platform_spec.site_id,
            implant_type=platform_spec.implant_type,
            collar_polished_height_mm=platform_spec.collar_polished_height_mm,
            platform_center_lps=platform_spec.platform_center_lps,
            axis_coronal_to_apical_lps=platform_spec.axis_coronal_to_apical_lps,
            platform_radius_mm=platform_spec.platform_radius_mm,
            thresholds=thresholds,
            n_crest_triangles_hit=0,
            perimeter_coverage_fraction=0.0,
            min_subcrestal_depth_mm=None,
            mean_subcrestal_depth_mm=None,
            max_subcrestal_depth_mm=None,
            max_crestal_exposure_mm=None,
            circumferential_slope_delta_mm=None,
            bone_profiler_overhang_mm=None,
            mucosa_evaluated=mucosa_provided,
            n_mucosa_triangles_hit=0,
            supracrestal_soft_tissue_height_mm=None,
            status="UNKNOWN",
            passed=False,
            failure_reasons=("NO_CRESTAL_SURFACE_COVERAGE",),
        )

    union_arc_rad = _merge_arc_union_rad(all_arc_intervals)
    cov_frac = min(1.0, max(0.0, union_arc_rad / _TWO_PI))
    if total_arc_rad > 0.0:
        mean_h = total_h_arc_int / total_arc_rad
    elif fallback_vert_hs:
        mean_h = sum(fallback_vert_hs) / float(len(fallback_vert_hs))
    else:
        mean_h = global_h_min
    if mean_h < global_h_min:
        mean_h = global_h_min
    elif mean_h > global_h_max:
        mean_h = global_h_max

    min_depth = 0.0 if global_h_min == 0.0 else float(global_h_min)
    mean_depth = 0.0 if mean_h == 0.0 else float(mean_h)
    max_depth = 0.0 if global_h_max == 0.0 else float(global_h_max)
    max_exposure = max(0.0, -min_depth)
    slope_delta = max(0.0, max_depth - min_depth)
    profiler_overhang = max(0.0, max_depth)

    # Evaluate exact continuous minimum vertical supracrestal soft-tissue height when mucosa is provided.
    n_mucosa_hit = 0
    soft_tissue_h: Optional[float] = None
    if mucosa_provided and Vm is not None and Fm is not None and m_closed is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            rel_m = Vm - plat_arr
            um = rel_m @ u_hat
            vm = rel_m @ v_hat
            hm = rel_m @ c_hat
        if not (np.all(np.isfinite(um)) and np.all(np.isfinite(vm)) and np.all(np.isfinite(hm))):
            raise CrestalDepthQCError("non-finite local platform projections on mucosa")

        um_t = um[Fm]
        vm_t = vm[Fm]
        m_cand_mask = (
            (np.min(um_t, axis=1) <= radius + _EPS_GEOM)
            & (np.max(um_t, axis=1) >= -radius - _EPS_GEOM)
            & (np.min(vm_t, axis=1) <= radius + _EPS_GEOM)
            & (np.max(vm_t, axis=1) >= -radius - _EPS_GEOM)
        )
        m_cand_indices = np.flatnonzero(m_cand_mask)

        min_m_h = float("inf")
        for fi in m_cand_indices.tolist():
            i0, i1, i2 = int(Fm[fi, 0]), int(Fm[fi, 1]), int(Fm[fi, 2])
            u0, v0, h0 = float(um[i0]), float(vm[i0]), float(hm[i0])
            u1, v1, h1 = float(um[i1]), float(vm[i1]), float(hm[i1])
            u2, v2, h2 = float(um[i2]), float(vm[i2]), float(hm[i2])

            # On closed opposing mucosa volumes, keep faces facing the platform (n . c_hat < 0),
            # culling the outer back-faces facing away from the platform (n . c_hat >= 0).
            if bool(m_closed[fi]):
                du1, dv1, dh1 = u1 - u0, v1 - v0, h1 - h0
                du2, dv2, dh2 = u2 - u0, v2 - v0, h2 - h0
                nx = dv1 * dh2 - dh1 * dv2
                ny = dh1 * du2 - du1 * dh2
                nz = du1 * dv2 - dv1 * du2
                n_len = math.hypot(nx, ny, nz)
                if not math.isfinite(n_len) or n_len <= 2.0 * _DEGEN_AREA_TOL:
                    raise CrestalDepthQCError("degenerate triangle normal on mucosa")
                if (nz / n_len) >= -1e-12:
                    continue

            tri_min = _min_height_triangle_in_disk_exact(u0, v0, h0, u1, v1, h1, u2, v2, h2, radius)
            if tri_min is None:
                continue
            n_mucosa_hit += 1
            if tri_min < min_m_h:
                min_m_h = tri_min

        if n_mucosa_hit > 0:
            soft_tissue_h = 0.0 if min_m_h == 0.0 else float(min_m_h)

    status, passed, reasons = _evaluate_clinical_reasons(
        min_depth=min_depth,
        max_depth=max_depth,
        exposure=max_exposure,
        slope_delta=slope_delta,
        overhang=profiler_overhang,
        mucosa_evaluated=mucosa_provided,
        soft_tissue_height=soft_tissue_h,
        thresholds=thresholds,
    )

    return CrestalPlatformDepthQC(
        case_id=clean_case_id,
        site_id=platform_spec.site_id,
        implant_type=platform_spec.implant_type,
        collar_polished_height_mm=platform_spec.collar_polished_height_mm,
        platform_center_lps=platform_spec.platform_center_lps,
        axis_coronal_to_apical_lps=platform_spec.axis_coronal_to_apical_lps,
        platform_radius_mm=platform_spec.platform_radius_mm,
        thresholds=thresholds,
        n_crest_triangles_hit=n_crest_hit,
        perimeter_coverage_fraction=float(cov_frac),
        min_subcrestal_depth_mm=min_depth,
        mean_subcrestal_depth_mm=mean_depth,
        max_subcrestal_depth_mm=max_depth,
        max_crestal_exposure_mm=float(max_exposure),
        circumferential_slope_delta_mm=float(slope_delta),
        bone_profiler_overhang_mm=float(profiler_overhang),
        mucosa_evaluated=mucosa_provided,
        n_mucosa_triangles_hit=n_mucosa_hit,
        supracrestal_soft_tissue_height_mm=soft_tissue_h,
        status=status,
        passed=passed,
        failure_reasons=reasons,
    )
