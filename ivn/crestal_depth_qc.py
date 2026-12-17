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
# Geometric non-degeneracy floor for circumferential arc coverage (1e-4 = 0.036 deg of 360 deg):
# strictly above float64/float32 near-vertical wall roundoff (dy = 1e-9..1e-5 mm) so near-vertical
# sheets never falsely PASS or flip PASS/UNKNOWN across SE(3) 1000 mm poses, while preserving any
# genuine crestal bone facet (>= 0.1 deg).
# Conservative SE(3)-invariant equality roundoff band (1e-11 = 1e-7 * floor): strictly wider than
# float64 SE(3) 1000 mm arc-sum drift (~1e-14..1e-12) so exact-floor walls fail closed
# deterministically (9/9 UNKNOWN) while genuinely above-floor coverage (e.g. 1.000001 * floor)
# stays 9/9 PASS.
_MIN_NONDEGEN_PERIMETER_COVERAGE_FRAC = 1e-4
_COVERAGE_FLOOR_ROUNDOFF_EPS = 1e-11
_EFFECTIVE_MIN_PERIMETER_COVERAGE_FRAC = (
    _MIN_NONDEGEN_PERIMETER_COVERAGE_FRAC + _COVERAGE_FLOOR_ROUNDOFF_EPS
)
_UNIT_ROUNDOFF_F64 = 0.5 * math.ulp(1.0)
_WORLD_COORD_UNC_FACTOR = 1.15
_LOCAL_PROJ_UNC_FACTOR = 4.0


def _effective_coverage_floor(coverage_uncertainty_fraction: float) -> float:
    """Effective non-degenerate coverage floor incorporating geometric intersection angular uncertainty."""
    return _MIN_NONDEGEN_PERIMETER_COVERAGE_FRAC + max(
        _COVERAGE_FLOOR_ROUNDOFF_EPS,
        coverage_uncertainty_fraction,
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
        _validate_platform_spec_obj(self)


_PLATFORM_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrestalPlatformSpec))


def _validate_platform_spec_obj(spec: Any) -> Dict[str, Any]:
    """Module-private monkeypatch-proof validator for :class:`CrestalPlatformSpec`."""
    raw = _check_dataclass_dict(spec, _PLATFORM_SPEC_FIELDS, label="platform_spec", expected_type=CrestalPlatformSpec)
    _check_clean_id(raw["site_id"], "site_id")
    plat = raw["platform_center_lps"]
    if type(plat) is not tuple or len(plat) != 3:
        raise CrestalDepthQCError("platform_center_lps must be a 3-tuple of exact floats")
    for idx in range(3):
        _strict_exact_float(plat[idx], f"platform_center_lps[{idx}]")
    _assert_scaled_unit_vec3(raw["axis_coronal_to_apical_lps"], "axis_coronal_to_apical_lps")
    _strict_exact_float(
        raw["platform_radius_mm"],
        "platform_radius_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_RADIUS_MM,
    )
    imp_type = raw["implant_type"]
    if type(imp_type) is not str or imp_type not in VALID_IMPLANT_TYPES:
        raise CrestalDepthQCError("implant_type must be exact str in {'bone_level', 'tissue_level'}")
    _strict_exact_float(
        raw["collar_polished_height_mm"],
        "collar_polished_height_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    return raw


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
        _validate_thresholds_obj(self)


_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrestalDepthThresholds))


def _validate_thresholds_obj(thr: Any) -> Dict[str, Any]:
    """Module-private monkeypatch-proof validator for :class:`CrestalDepthThresholds`."""
    raw = _check_dataclass_dict(thr, _THRESHOLDS_FIELDS, label="thresholds", expected_type=CrestalDepthThresholds)
    min_d = _strict_exact_float(
        raw["min_subcrestal_depth_mm"],
        "min_subcrestal_depth_mm",
        allow_negative=True,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    max_d = _strict_exact_float(
        raw["max_subcrestal_depth_mm"],
        "max_subcrestal_depth_mm",
        allow_negative=True,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    if max_d < min_d:
        raise CrestalDepthQCError("max_subcrestal_depth_mm < min_subcrestal_depth_mm")
    _strict_exact_float(
        raw["max_crestal_exposure_mm"],
        "max_crestal_exposure_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    _strict_exact_float(
        raw["max_circumferential_slope_delta_mm"],
        "max_circumferential_slope_delta_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    _strict_exact_float(
        raw["min_supracrestal_soft_tissue_mm"],
        "min_supracrestal_soft_tissue_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    _strict_exact_float(
        raw["max_bone_profiler_overhang_mm"],
        "max_bone_profiler_overhang_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    return raw


def _evaluate_clinical_reasons(
    *,
    min_depth: float,
    max_depth: float,
    exposure: float,
    slope_delta: float,
    overhang: float,
    perimeter_coverage_fraction: float,
    perimeter_coverage_uncertainty_fraction: float = 0.0,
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
    if (
        perimeter_coverage_fraction <= _effective_coverage_floor(perimeter_coverage_uncertainty_fraction)
        and "NO_CRESTAL_SURFACE_COVERAGE" not in reasons
    ):
        reasons.append("NO_CRESTAL_SURFACE_COVERAGE")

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
    perimeter_coverage_uncertainty_fraction: float = 0.0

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

        _validate_thresholds_obj(self.thresholds)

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
        cov_unc = _strict_exact_float(
            self.perimeter_coverage_uncertainty_fraction,
            "perimeter_coverage_uncertainty_fraction",
            allow_negative=False,
            allow_zero=True,
            max_abs=1.0,
        )
        if cov_unc > 1.0:
            raise CrestalDepthQCError("perimeter_coverage_uncertainty_fraction must be in [0.0, 1.0]")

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
                or cov_unc != 0.0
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
        max_d = _strict_exact_float(self.max_subcrestal_depth_mm, "max_subcrestal_depth_mm")
        if cov <= _effective_coverage_floor(cov_unc):
            if self.mean_subcrestal_depth_mm is not None:
                raise CrestalDepthQCError(
                    "mean_subcrestal_depth_mm must be None when perimeter_coverage_fraction is at or below effective uncertainty floor"
                )
            if min_d > max_d:
                raise CrestalDepthQCError("subcrestal depth metrics violate strict min <= max")
        else:
            mean_d = _strict_exact_float(self.mean_subcrestal_depth_mm, "mean_subcrestal_depth_mm")
            if min_d > mean_d or mean_d > max_d:
                raise CrestalDepthQCError("subcrestal depth metrics violate strict min <= mean <= max")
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
            perimeter_coverage_fraction=cov,
            perimeter_coverage_uncertainty_fraction=cov_unc,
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
    tol_r = min(1e-12 * max(1.0, radius), 1e-6 * radius)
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
            if not any(abs(tc - r) <= 1e-14 for r in roots):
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


# Arc record for 1D exact upper-envelope resolution over [0, 2*pi):
# (a, b, tri_id, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2, g_u, g_v, unc_a, unc_b)
_ArcPiece = Tuple[
    float, float, int,
    float, float, float,
    float, float, float,
    float, float, float,
    float, float, float,
    float, float,
]
# Vertical/ultra-steep hit record: (angle_0_2pi, h_lo, h_hi, tri_id)
_VertHit = Tuple[float, float, float, int]


def _exact_circle_root_angular_uncertainty(d_perp: float, radius: float, eps_d: float) -> float:
    """Exact cancellation-free angular perturbation bound at a circle-line intersection.

    Evaluates ``acos(max(-R, min(R, d_perp) - eps_d) / R) - acos(min(R, d_perp) / R)`` via a
    rationalized ``atan2`` identity: scales as ``eps_d / sqrt(R^2 - d_perp^2)`` near tangency,
    stays finite and exact at exact tangency (``sqrt(2 * eps_d / R)``), and equals
    ``asin(eps_d / R)`` at ``d_perp == 0``.
    """
    if eps_d <= 0.0 or radius <= 0.0:
        return 0.0
    d = min(max(d_perp, 0.0), radius)
    if eps_d >= d + radius:
        return math.pi
    d_lo = d - eps_d
    u = d / radius
    u_lo = d_lo / radius
    one_minus_u = max(0.0, (radius - d) / radius)
    one_minus_u_lo = max(0.0, (radius - d_lo) / radius)
    s = math.sqrt(one_minus_u * (1.0 + u))
    s_hi = math.sqrt(one_minus_u_lo * (1.0 + u_lo))
    cos_diff = u_lo * u + s_hi * s
    if u_lo > 0.0:
        denom_sub = s_hi * u + u_lo * s
        if denom_sub > 0.0:
            du = (d - d_lo) / radius
            sin_diff = (du * (u + u_lo)) / denom_sub
            return math.atan2(sin_diff, cos_diff)
    sin_diff = s_hi * u - u_lo * s
    return math.atan2(sin_diff, cos_diff)


def _merge_arc_union_uncertainty_rad(pieces: List[_ArcPiece]) -> float:
    """Total angular uncertainty (radians) across exterior boundary endpoints of the covered union."""
    if not pieces:
        return 0.0
    sorted_iv = sorted((p[0], p[1], p[15], p[16]) for p in pieces)
    merged: List[Tuple[float, float, float, float]] = []
    cur_a, cur_b, cur_ua, cur_ub = sorted_iv[0]
    for a, b, ua, ub in sorted_iv[1:]:
        if a <= cur_b + 1e-12:
            if a <= cur_a + 1e-12 and ua > cur_ua:
                cur_ua = ua
            if b > cur_b + 1e-12:
                cur_b = b
                cur_ub = ub
            elif b >= cur_b - 1e-12 and ub > cur_ub:
                cur_ub = ub
        else:
            merged.append((cur_a, cur_b, cur_ua, cur_ub))
            cur_a, cur_b, cur_ua, cur_ub = a, b, ua, ub
    merged.append((cur_a, cur_b, cur_ua, cur_ub))

    if len(merged) >= 2 and merged[0][0] <= 1e-12 and merged[-1][1] >= _TWO_PI - 1e-12:
        first = merged[0]
        last = merged[-1]
        merged[0] = (last[0], first[1] + _TWO_PI, last[2], first[3])
        merged.pop()
    if len(merged) == 1 and (merged[0][1] - merged[0][0]) >= _TWO_PI - 1e-12:
        return 0.0
    return math.fsum((ua + ub) for _, _, ua, ub in merged)


def _extract_triangle_circle_pieces(
    tri_id: int,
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
    w0_err: Tuple[float, float, float],
    w1_err: Tuple[float, float, float],
    w2_err: Tuple[float, float, float],
    plat_err: Tuple[float, float, float],
    plat_radial_err: float,
    u_hat: np.ndarray,
    v_hat: np.ndarray,
) -> Tuple[List[_ArcPiece], List[_VertHit]]:
    """Extract exact continuous circle-perimeter arc pieces and/or near-vertical hits on ``r == radius``.

    Closes BOTH the tiny-radius ``inner_margin`` underflow (strictly relative ``radius * (1 - 1e-9)``)
    and the near-vertical wall dead zone between Case 1 (``cos_tilt <= 1e-9``) and Case 2
    (``dtheta`` down to ``1e-14``, plus exact edge-hit fallback when steep crossings merge),
    while propagating exact per-intersection angular uncertainty bounds near tangency.
    """
    du1, dv1, dh1 = u1 - u0, v1 - v0, h1 - h0
    du2, dv2, dh2 = u2 - u0, v2 - v0, h2 - h0
    nx = dv1 * dh2 - dh1 * dv2
    ny = dh1 * du2 - du1 * dh2
    det2 = du1 * dv2 - dv1 * du2
    n_len = math.hypot(nx, ny, det2)
    if not math.isfinite(n_len) or n_len <= 2.0 * _DEGEN_AREA_TOL:
        return [], []

    cos_tilt = abs(det2) / n_len
    inner_margin = radius * (1.0 - 1e-9)
    # By strict convexity of the disk D_radius, any triangle with a non-degenerate arc or interior
    # chord crossing S^1_radius MUST contain a point strictly inside r < radius. Rejecting triangles
    # with min_dist >= inner_margin eliminates SE(3) 1000 mm tangent-grazing sqrt(delta/R) artifacts
    # uniformly for all radii (including ultra-tiny radii 0 < radius <= 1e-9).
    if _tri_min_dist_origin(u0, v0, u1, v1, u2, v2, det2) >= inner_margin:
        return [], []

    verts = ((u0, v0, h0, w0_err), (u1, v1, h1, w1_err), (u2, v2, h2, w2_err))
    edges = ((verts[0], verts[1]), (verts[1], verts[2]), (verts[2], verts[0]))

    # Collect exact edge-circle intersections (angle in [-pi, pi), exact edge-interpolated h,
    # and exact geometric angular uncertainty dtheta near tangency).
    edge_hits: List[Tuple[float, float, float]] = []
    for (ax, ay, ah, wa_err), (bx, by, bh, wb_err) in edges:
        roots = _segment_circle_roots_stable(ax, ay, bx, by, radius)
        if not roots:
            continue
        dx_e = bx - ax
        dy_e = by - ay
        seg_len = math.hypot(dx_e, dy_e)
        d_perp = abs(ax * dy_e - ay * dx_e) / seg_len if seg_len > 1e-14 else radius
        # Project the coordinate half-ULPs onto the edge normal in world space.
        # A segment point is a convex combination of its endpoints, whereas
        # subtracting the center can add its rounding in the opposite direction.
        normal = np.abs((dy_e * u_hat - dx_e * v_hat) / seg_len)
        edge_err = max(float(normal @ wa_err), float(normal @ wb_err))
        center_err = min(float(normal @ plat_err), plat_radial_err)
        world_err = max(
            edge_err + center_err,
            _WORLD_COORD_UNC_FACTOR * max(math.hypot(*wa_err), math.hypot(*wb_err), math.hypot(*plat_err)),
        )
        local_scale = max(radius, math.hypot(ax, ay, ah), math.hypot(bx, by, bh))
        # Allow for both the local dot product and the radial distance calculation.
        eps_d = world_err + _LOCAL_PROJ_UNC_FACTOR * _UNIT_ROUNDOFF_F64 * (local_scale + radius)
        root_dtheta = _exact_circle_root_angular_uncertainty(d_perp, radius, eps_d)
        for t in roots:
            ix = ax if t == 0.0 else (bx if t == 1.0 else ax + t * dx_e)
            iy = ay if t == 0.0 else (by if t == 1.0 else ay + t * dy_e)
            ih = ah if t == 0.0 else (bh if t == 1.0 else ah + t * (bh - ah))
            edge_hits.append((math.atan2(iy, ix), ih, root_dtheta))

    def _pack_vertical_hits(hits: List[Tuple[float, float]]) -> List[_VertHit]:
        if not hits:
            return []
        hs = sorted((ang % _TWO_PI, hv) for ang, hv in hits)
        grouped: List[_VertHit] = []
        ang_g_tol = 1e-9
        cur_ang, cur_lo, cur_hi = hs[0][0], hs[0][1], hs[0][1]
        for ang, hv in hs[1:]:
            if abs(ang - cur_ang) <= ang_g_tol:
                if hv < cur_lo:
                    cur_lo = hv
                if hv > cur_hi:
                    cur_hi = hv
            else:
                grouped.append((cur_ang, cur_lo, cur_hi, tri_id))
                cur_ang, cur_lo, cur_hi = ang, hv, hv
        grouped.append((cur_ang, cur_lo, cur_hi, tri_id))
        if len(grouped) >= 2 and abs((grouped[0][0] + _TWO_PI) - grouped[-1][0]) <= ang_g_tol:
            g0 = grouped[0]
            gl = grouped[-1]
            grouped[0] = (g0[0], min(g0[1], gl[1]), max(g0[2], gl[2]), tri_id)
            grouped.pop()
        return grouped

    # Case 1: Pure or near-vertical triangle (no division by det2).
    if cos_tilt <= 1e-9 or abs(det2) <= 1e-12 * max(1.0, du1 * du1 + dv1 * dv1, du2 * du2 + dv2 * dv2):
        vert_only_hits: List[Tuple[float, float]] = [(ang, hv) for ang, hv, _ in edge_hits]
        tol_r = 1e-9 * radius
        for vx, vy, vh, _ in verts:
            if abs(math.hypot(vx, vy) - radius) <= tol_r:
                vert_only_hits.append((math.atan2(vy, vx), vh))
        return [], _pack_vertical_hits(vert_only_hits)

    # Case 2: Non-vertical triangle — exact affine h(u, v) = g_u * u + g_v * v + h_const.
    inv_det2 = 1.0 / det2
    g_u = (dh1 * dv2 - dh2 * dv1) * inv_det2
    g_v = (du1 * dh2 - du2 * dh1) * inv_det2

    # Group/deduplicate edge-circle intersection angles on [-pi, pi) (keeping min/max h & max uncertainty).
    edge_hits.sort(key=lambda item: item[0])
    unique_ang: List[float] = []
    unique_h_lo: List[float] = []
    unique_h_hi: List[float] = []
    unique_unc: List[float] = []
    ang_tol = 1e-13
    for ang, hv, unc in edge_hits:
        if unique_ang and abs(ang - unique_ang[-1]) <= ang_tol:
            if hv < unique_h_lo[-1]:
                unique_h_lo[-1] = hv
            if hv > unique_h_hi[-1]:
                unique_h_hi[-1] = hv
            if unc > unique_unc[-1]:
                unique_unc[-1] = unc
        else:
            unique_ang.append(ang)
            unique_h_lo.append(hv)
            unique_h_hi.append(hv)
            unique_unc.append(unc)
    # Merge wrap-around near -pi / +pi.
    if len(unique_ang) >= 2 and abs((unique_ang[0] + _TWO_PI) - unique_ang[-1]) <= ang_tol:
        if unique_h_lo[-1] < unique_h_lo[0]:
            unique_h_lo[0] = unique_h_lo[-1]
        if unique_h_hi[-1] > unique_h_hi[0]:
            unique_h_hi[0] = unique_h_hi[-1]
        if unique_unc[-1] > unique_unc[0]:
            unique_unc[0] = unique_unc[-1]
        unique_ang.pop()
        unique_h_lo.pop()
        unique_h_hi.pop()
        unique_unc.pop()

    # Subcase 2a: No edge crosses the circle -> either full circle S^1_R is strictly inside T_2D, or disjoint.
    if not unique_ang:
        if _point_in_tri_2d(radius, 0.0, u0, v0, u1, v1, u2, v2, det2, tol=1e-10) and _point_in_tri_2d(
            -radius, 0.0, u0, v0, u1, v1, u2, v2, det2, tol=1e-10
        ):
            return [
                (0.0, _TWO_PI, tri_id, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2, g_u, g_v, 0.0, 0.0)
            ], []
        return [], []

    # Subcase 2b: Partition S^1_R into m open arcs and test each arc midpoint in T_2D.
    m = len(unique_ang)
    pieces: List[_ArcPiece] = []
    tiny_steep_hits: List[Tuple[float, float]] = []

    for k in range(m):
        ta = unique_ang[k]
        nxt = (k + 1) % m
        tb = unique_ang[nxt] if nxt > 0 else unique_ang[0] + _TWO_PI
        dtheta = tb - ta
        t_mid = 0.5 * (ta + tb)
        mx = radius * math.cos(t_mid)
        my = radius * math.sin(t_mid)
        if not _point_in_tri_2d(mx, my, u0, v0, u1, v1, u2, v2, det2, tol=1e-10):
            continue

        if dtheta <= 1e-14:
            tiny_steep_hits.append((ta, unique_h_lo[k]))
            tiny_steep_hits.append((ta, unique_h_hi[k]))
            tiny_steep_hits.append((tb, unique_h_lo[nxt]))
            tiny_steep_hits.append((tb, unique_h_hi[nxt]))
            continue

        ua = unique_unc[k]
        ub = unique_unc[nxt]
        splits = _split_arc_to_0_2pi(ta, tb)
        if len(splits) == 1:
            sa, sb = splits[0]
            if sb - sa > 1e-14:
                is_full = (sb - sa) >= _TWO_PI - 1e-12
                pieces.append(
                    (
                        sa, sb, tri_id, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2, g_u, g_v,
                        0.0 if is_full else ua,
                        0.0 if is_full else ub,
                    )
                )
        elif len(splits) == 2:
            (sa1, sb1), (sa2, sb2) = splits
            keep1 = (sb1 - sa1) > 1e-14
            keep2 = (sb2 - sa2) > 1e-14
            if keep1:
                pieces.append(
                    (
                        sa1, sb1, tri_id, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2, g_u, g_v,
                        ua,
                        0.0 if keep2 else ub,
                    )
                )
            if keep2:
                pieces.append(
                    (
                        sa2, sb2, tri_id, u0, v0, h0, u1, v1, h1, u2, v2, h2, inv_det2, g_u, g_v,
                        0.0 if keep1 else ua,
                        ub,
                    )
                )

    if pieces:
        return pieces, []

    # Near-vertical fallback: if crossings merged within ang_tol (distinct h span) or fell below 1e-14 rad,
    # never drop a real steep-wall crossing!
    if tiny_steep_hits:
        return [], _pack_vertical_hits(tiny_steep_hits)
    for k in range(m):
        if unique_h_hi[k] - unique_h_lo[k] > 1e-15:
            tiny_steep_hits.append((unique_ang[k], unique_h_lo[k]))
            tiny_steep_hits.append((unique_ang[k], unique_h_hi[k]))
    if tiny_steep_hits:
        return [], _pack_vertical_hits(tiny_steep_hits)
    return [], []


def _resolve_crest_upper_envelope(
    pieces: List[_ArcPiece],
    vert_hits: List[_VertHit],
    radius: float,
) -> Tuple[int, float, float, Optional[float], float, float]:
    """Exact 1D upper-envelope ``h_crest(theta) = max_i h_i(theta)`` over ``S^1_R = [0, 2*pi)``.

    Resolves multi-layer occlusion (e.g., intact alveolar crest over lingual undercut / basal flare or
    sinus roof) without double-counting overlapping azimuths in ``mean_subcrestal_depth_mm``.
    Returns ``(n_crest_triangles_hit, coverage_fraction, min_h, mean_h, max_h, coverage_uncertainty_fraction)``.
    """
    hit_tri_ids: set[int] = set()
    global_h_min = float("inf")
    global_h_max = float("-inf")
    env_total_arc = 0.0
    env_total_h_int = 0.0

    # Sort arcs by start angle so pairwise overlap search is O(N) on single-layer rims.
    sorted_pieces = sorted(pieces, key=lambda item: (item[0], item[1]))
    n_p = len(sorted_pieces)

    if n_p > 0:
        events: List[float] = []
        for p in sorted_pieces:
            events.append(p[0])
            events.append(p[1])

        # Exact pairwise intersection angles where h_p(theta) == h_q(theta) on overlapping arcs.
        for i in range(n_p):
            p = sorted_pieces[i]
            pa, pb = p[0], p[1]
            gu_p, gv_p = p[13], p[14]
            for j in range(i + 1, n_p):
                q = sorted_pieces[j]
                qa, qb = q[0], q[1]
                if qa >= pb - 1e-14:
                    break
                lo = pa if pa > qa else qa
                hi = pb if pb < qb else qb
                if hi - lo <= 1e-14:
                    continue
                tm = 0.5 * (lo + hi)
                mx = radius * math.cos(tm)
                my = radius * math.sin(tm)
                hp_m = _h_bary_clamped(mx, my, p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12])
                hq_m = _h_bary_clamped(mx, my, q[3], q[4], q[5], q[6], q[7], q[8], q[9], q[10], q[11], q[12])
                cp = hp_m - (gu_p * mx + gv_p * my)
                cq = hq_m - (q[13] * mx + q[14] * my)
                dA = (gu_p - q[13]) * radius
                dB = (gv_p - q[14]) * radius
                dC = cp - cq
                mag = math.hypot(dA, dB)
                if mag > 1e-15 and abs(dC) <= mag * (1.0 + 1e-12):
                    ratio = -dC / mag
                    if ratio < -1.0:
                        ratio = -1.0
                    elif ratio > 1.0:
                        ratio = 1.0
                    phi = math.atan2(dB, dA)
                    alpha = math.acos(ratio)
                    for r_ang in ((phi + alpha) % _TWO_PI, (phi - alpha) % _TWO_PI):
                        if lo + 1e-14 < r_ang < hi - 1e-14:
                            events.append(r_ang)

        events.sort()
        uniq_ev: List[float] = [events[0]]
        for ev in events[1:]:
            if ev - uniq_ev[-1] > 1e-15:
                uniq_ev.append(ev)

        # Sweep disjoint elementary intervals [e_k, e_{k+1}] and integrate the unique upper winner.
        active_start = 0
        for k in range(len(uniq_ev) - 1):
            ea = uniq_ev[k]
            eb = uniq_ev[k + 1]
            dtheta = eb - ea
            if dtheta <= 1e-14:
                continue
            t_mid = 0.5 * (ea + eb)
            mx = radius * math.cos(t_mid)
            my = radius * math.sin(t_mid)

            while active_start < n_p and sorted_pieces[active_start][1] < ea:
                active_start += 1

            best_p: Optional[_ArcPiece] = None
            best_h_mid = float("-inf")
            for idx in range(active_start, n_p):
                p = sorted_pieces[idx]
                if p[0] > t_mid:
                    break
                if p[1] < t_mid:
                    continue
                hp_mid = _h_bary_clamped(mx, my, p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12])
                if hp_mid > best_h_mid:
                    best_h_mid = hp_mid
                    best_p = p

            if best_p is None:
                continue

            ax = radius * math.cos(ea)
            ay = radius * math.sin(ea)
            bx = radius * math.cos(eb)
            by = radius * math.sin(eb)
            ha = _h_bary_clamped(
                ax, ay, best_p[3], best_p[4], best_p[5], best_p[6], best_p[7], best_p[8],
                best_p[9], best_p[10], best_p[11], best_p[12],
            )
            hb = _h_bary_clamped(
                bx, by, best_p[3], best_p[4], best_p[5], best_p[6], best_p[7], best_p[8],
                best_p[9], best_p[10], best_p[11], best_p[12],
            )
            sub_hs = [ha, hb, best_h_mid]
            gu_b, gv_b = best_p[13], best_p[14]
            g_norm = math.hypot(gu_b, gv_b)
            if g_norm > 1e-15:
                for phi_ex in (math.atan2(gv_b, gu_b) % _TWO_PI, math.atan2(-gv_b, -gu_b) % _TWO_PI):
                    if ea + 1e-14 < phi_ex < eb - 1e-14:
                        ex = radius * math.cos(phi_ex)
                        ey = radius * math.sin(phi_ex)
                        sub_hs.append(
                            _h_bary_clamped(
                                ex, ey, best_p[3], best_p[4], best_p[5], best_p[6], best_p[7], best_p[8],
                                best_p[9], best_p[10], best_p[11], best_p[12],
                            )
                        )

            sub_min = min(sub_hs)
            sub_max = max(sub_hs)
            if sub_min < global_h_min:
                global_h_min = sub_min
            if sub_max > global_h_max:
                global_h_max = sub_max

            one_minus_sinc = 1.0 - _sinc(0.5 * dtheta)
            arc_mean = best_h_mid - one_minus_sinc * (gu_b * mx + gv_b * my)
            if arc_mean < sub_min:
                arc_mean = sub_min
            elif arc_mean > sub_max:
                arc_mean = sub_max

            env_total_arc += dtheta
            env_total_h_int += dtheta * arc_mean
            hit_tri_ids.add(best_p[2])

    # Include unoccluded vertical / ultra-steep wall hits (discarding any buried beneath an upper roof,
    # checking both sides (ang - eps, ang + eps) mod 2*pi for full SE(3) invariance across the 0/2*pi seam).
    def _roof_height_at(theta_q: float) -> Optional[float]:
        qx = radius * math.cos(theta_q)
        qy = radius * math.sin(theta_q)
        best_h: Optional[float] = None
        for p in sorted_pieces:
            if p[0] > theta_q:
                break
            if p[1] >= theta_q:
                hp = _h_bary_clamped(qx, qy, p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12])
                if best_h is None or hp > best_h:
                    best_h = hp
        return best_h

    for ang, h_lo, h_hi, tid in vert_hits:
        occluded = False
        if n_p > 0:
            h_minus = _roof_height_at((ang - 1e-9) % _TWO_PI)
            h_plus = _roof_height_at((ang + 1e-9) % _TWO_PI)
            if (
                h_minus is not None
                and h_plus is not None
                and h_minus > h_hi + 1e-9
                and h_plus > h_hi + 1e-9
            ):
                occluded = True
        if occluded:
            continue
        hit_tri_ids.add(tid)
        if h_lo < global_h_min:
            global_h_min = h_lo
        if h_hi > global_h_max:
            global_h_max = h_hi

    n_hit = len(hit_tri_ids)
    if n_hit == 0:
        return 0, 0.0, 0.0, None, 0.0, 0.0

    cov_frac = min(1.0, max(0.0, env_total_arc / _TWO_PI))
    cov_unc = min(1.0, max(0.0, _merge_arc_union_uncertainty_rad(sorted_pieces) / _TWO_PI)) if n_p > 0 else 0.0
    if not math.isfinite(cov_unc):
        cov_unc = 1.0
    cov_unc = 0.0 if cov_unc == 0.0 else float(cov_unc)

    mean_h: Optional[float]
    if env_total_arc > 0.0 and cov_frac > _effective_coverage_floor(cov_unc):
        mean_val = env_total_h_int / env_total_arc
        if mean_val < global_h_min:
            mean_val = global_h_min
        elif mean_val > global_h_max:
            mean_val = global_h_max
        mean_h = mean_val
    else:
        cov_frac = 0.0
        mean_h = None
    return n_hit, cov_frac, global_h_min, mean_h, global_h_max, cov_unc


def _poly_area_2d(poly: Sequence[Tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    x0, y0 = poly[0]
    for i in range(1, n - 1):
        x1, y1 = poly[i]
        x2, y2 = poly[i + 1]
        acc += (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    return 0.5 * abs(acc)


def _clip_poly_halfplane(
    poly: Sequence[Tuple[float, float]],
    ax: float,
    ay: float,
    bx: float,
    by: float,
    *,
    keep_left: bool,
    eps_len: float = 1e-14,
) -> List[Tuple[float, float]]:
    """Exact Sutherland-Hodgman clip of a 2D convex polygon against directed line ``A -> B``."""
    n = len(poly)
    if n < 3:
        return []
    dx = bx - ax
    dy = by - ay
    elen = math.hypot(dx, dy)
    if elen <= eps_len:
        return list(poly)
    inv_l = 1.0 / elen
    sign = 1.0 if keep_left else -1.0

    out: List[Tuple[float, float]] = []
    px, py = poly[-1]
    sp = sign * ((dx * (py - ay) - dy * (px - ax)) * inv_l)
    in_p = sp >= -eps_len

    for cx, cy in poly:
        sc = sign * ((dx * (cy - ay) - dy * (cx - ax)) * inv_l)
        in_c = sc >= -eps_len
        if in_c:
            if not in_p:
                denom = sp - sc
                t = 0.0 if abs(denom) <= 1e-30 else max(0.0, min(1.0, sp / denom))
                ix = px + t * (cx - px)
                iy = py + t * (cy - py)
                if not out or math.hypot(ix - out[-1][0], iy - out[-1][1]) > eps_len:
                    out.append((ix, iy))
            if not out or math.hypot(cx - out[-1][0], cy - out[-1][1]) > eps_len:
                out.append((cx, cy))
        elif in_p:
            denom = sp - sc
            t = 0.0 if abs(denom) <= 1e-30 else max(0.0, min(1.0, sp / denom))
            ix = px + t * (cx - px)
            iy = py + t * (cy - py)
            if not out or math.hypot(ix - out[-1][0], iy - out[-1][1]) > eps_len:
                out.append((ix, iy))
        px, py, sp, in_p = cx, cy, sc, in_c

    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps_len:
        out.pop()
    return out


def _intersect_convex_with_ccw_tri(
    poly: Sequence[Tuple[float, float]],
    t0: Tuple[float, float],
    t1: Tuple[float, float],
    t2: Tuple[float, float],
    eps_len: float = 1e-14,
) -> List[Tuple[float, float]]:
    cur: List[Tuple[float, float]] = list(poly)
    for (ax, ay), (bx, by) in ((t0, t1), (t1, t2), (t2, t0)):
        cur = _clip_poly_halfplane(cur, ax, ay, bx, by, keep_left=True, eps_len=eps_len)
        if len(cur) < 3:
            return []
    return cur


def _subtract_ccw_tri_from_convex(
    poly: Sequence[Tuple[float, float]],
    t0: Tuple[float, float],
    t1: Tuple[float, float],
    t2: Tuple[float, float],
    area_eps: float,
    eps_len: float = 1e-14,
) -> List[List[Tuple[float, float]]]:
    """Exact disjoint convex partition of ``poly \\ T`` (at most 3 convex pieces)."""
    rem: List[Tuple[float, float]] = list(poly)
    out: List[List[Tuple[float, float]]] = []
    for (ax, ay), (bx, by) in ((t0, t1), (t1, t2), (t2, t0)):
        if len(rem) < 3:
            break
        outside = _clip_poly_halfplane(rem, ax, ay, bx, by, keep_left=False, eps_len=eps_len)
        if len(outside) >= 3 and _poly_area_2d(outside) > area_eps:
            out.append(outside)
        rem = _clip_poly_halfplane(rem, ax, ay, bx, by, keep_left=True, eps_len=eps_len)
    return out


def _clip_poly_to_square(
    poly: Sequence[Tuple[float, float]],
    half: float,
    eps_len: float = 1e-14,
) -> List[Tuple[float, float]]:
    cur: List[Tuple[float, float]] = list(poly)
    box_edges = (
        ((-half, -half), (half, -half)),
        ((half, -half), (half, half)),
        ((half, half), (-half, half)),
        ((-half, half), (-half, -half)),
    )
    for (ax, ay), (bx, by) in box_edges:
        cur = _clip_poly_halfplane(cur, ax, ay, bx, by, keep_left=True, eps_len=eps_len)
        if len(cur) < 3:
            return []
    return cur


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

    Rejects exterior single-point tangent grazing consistently across ``SE(3) 1000 mm`` poses and
    preserves strictly positive ``inner_margin`` for all ``radius > 0``.
    """
    du1, dv1, dh1 = u1 - u0, v1 - v0, h1 - h0
    du2, dv2, dh2 = u2 - u0, v2 - v0, h2 - h0
    nx = dv1 * dh2 - dh1 * dv2
    ny = dh1 * du2 - du1 * dh2
    det2 = du1 * dv2 - dv1 * du2
    n_len = math.hypot(nx, ny, det2)
    if not math.isfinite(n_len) or n_len <= 2.0 * _DEGEN_AREA_TOL:
        return None

    inner_margin = radius * (1.0 - 1e-9)
    if _tri_min_dist_origin(u0, v0, u1, v1, u2, v2, det2) >= inner_margin:
        return None

    r2 = radius * radius
    tol_r2 = r2 * (1.0 + 1e-12)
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


def _evaluate_mucosa_upper_envelope_min(
    nonvert_tris: List[Tuple[float, float, float, float, float, float, float, float, float, float, float]],
    vert_hits: List[Tuple[float, float, float, float, float, float, float, float, float, float]],
    radius: float,
) -> Tuple[int, Optional[float]]:
    """Exact 2D upper-envelope minimum oral mucosa height over ``D_R`` (eliminating occluded sub-layers).

    Each item in ``nonvert_tris`` is ``(u0, v0, h0, u1, v1, h1, u2, v2, h2, det2, tri_min)`` with
    vertices already oriented CCW in ``(u, v)`` (``det2 > 0``).
    """
    n_nv = len(nonvert_tris)
    area_eps = 1e-15 * (radius * radius)
    eps_len = min(1e-14, 1e-6 * radius)
    box_half = radius * (1.0 + 1e-6)

    # Precompute 2D AABBs clipped to the platform disk bounding box.
    aabbs: List[Tuple[float, float, float, float]] = []
    for t in nonvert_tris:
        u_lo = max(-box_half, min(t[0], t[3], t[6]))
        u_hi = min(box_half, max(t[0], t[3], t[6]))
        v_lo = max(-box_half, min(t[1], t[4], t[7]))
        v_hi = min(box_half, max(t[1], t[4], t[7]))
        aabbs.append((u_lo, u_hi, v_lo, v_hi))

    occluders: List[List[int]] = [[] for _ in range(n_nv)]
    for i in range(n_nv):
        ti = nonvert_tris[i]
        ai = aabbs[i]
        poly_i = ((ti[0], ti[1]), (ti[3], ti[4]), (ti[6], ti[7]))
        inv_di = 1.0 / ti[9]
        for j in range(i + 1, n_nv):
            aj = aabbs[j]
            if ai[1] < aj[0] or aj[1] < ai[0] or ai[3] < aj[2] or aj[3] < ai[2]:
                continue
            tj = nonvert_tris[j]
            ov = _intersect_convex_with_ccw_tri(
                poly_i, (tj[0], tj[1]), (tj[3], tj[4]), (tj[6], tj[7]), eps_len=eps_len
            )
            if len(ov) < 3 or _poly_area_2d(ov) <= area_eps:
                continue
            ov_box = _clip_poly_to_square(ov, box_half, eps_len=eps_len)
            if len(ov_box) < 3 or _poly_area_2d(ov_box) <= area_eps:
                continue
            qu = sum(pt[0] for pt in ov_box) / float(len(ov_box))
            qv = sum(pt[1] for pt in ov_box) / float(len(ov_box))
            hi_q = _h_bary_clamped(qu, qv, ti[0], ti[1], ti[2], ti[3], ti[4], ti[5], ti[6], ti[7], ti[8], inv_di)
            hj_q = _h_bary_clamped(qu, qv, tj[0], tj[1], tj[2], tj[3], tj[4], tj[5], tj[6], tj[7], tj[8], 1.0 / tj[9])
            if hj_q > hi_q + 1e-11:
                occluders[i].append(j)
            elif hi_q > hj_q + 1e-11:
                occluders[j].append(i)

    n_hit = 0
    min_h = float("inf")
    for i, ti in enumerate(nonvert_tris):
        if not occluders[i]:
            n_hit += 1
            if ti[10] < min_h:
                min_h = ti[10]
            continue

        vis_polys: List[List[Tuple[float, float]]] = [
            _clip_poly_to_square(((ti[0], ti[1]), (ti[3], ti[4]), (ti[6], ti[7])), box_half, eps_len=eps_len)
        ]
        vis_polys = [p for p in vis_polys if len(p) >= 3 and _poly_area_2d(p) > area_eps]
        for j in occluders[i]:
            if not vis_polys:
                break
            tj = nonvert_tris[j]
            t0, t1, t2 = (tj[0], tj[1]), (tj[3], tj[4]), (tj[6], tj[7])
            next_polys: List[List[Tuple[float, float]]] = []
            for vp in vis_polys:
                next_polys.extend(_subtract_ccw_tri_from_convex(vp, t0, t1, t2, area_eps, eps_len=eps_len))
            vis_polys = next_polys

        if not vis_polys:
            continue

        inv_di = 1.0 / ti[9]
        tri_vis_min = float("inf")
        tri_any_vis = False
        for vp in vis_polys:
            p0 = vp[0]
            h_p0 = _h_bary_clamped(p0[0], p0[1], ti[0], ti[1], ti[2], ti[3], ti[4], ti[5], ti[6], ti[7], ti[8], inv_di)
            for m in range(1, len(vp) - 1):
                p1, p2 = vp[m], vp[m + 1]
                h_p1 = _h_bary_clamped(p1[0], p1[1], ti[0], ti[1], ti[2], ti[3], ti[4], ti[5], ti[6], ti[7], ti[8], inv_di)
                h_p2 = _h_bary_clamped(p2[0], p2[1], ti[0], ti[1], ti[2], ti[3], ti[4], ti[5], ti[6], ti[7], ti[8], inv_di)
                sub_min = _min_height_triangle_in_disk_exact(
                    p0[0], p0[1], h_p0, p1[0], p1[1], h_p1, p2[0], p2[1], h_p2, radius
                )
                if sub_min is not None:
                    tri_any_vis = True
                    if sub_min < tri_vis_min:
                        tri_vis_min = sub_min
        if tri_any_vis:
            n_hit += 1
            if tri_vis_min < min_h:
                min_h = tri_vis_min

    # Include unoccluded open vertical mucosa walls.
    for u0, v0, h0, u1, v1, h1, u2, v2, h2, v_min in vert_hits:
        v_max = max(h0, h1, h2)
        # Check if the centroid of the vertical wall's disk intersection is strictly buried below an upper layer.
        r2 = radius * radius
        pts_in: List[Tuple[float, float]] = []
        for ux, vx in ((u0, v0), (u1, v1), (u2, v2)):
            if ux * ux + vx * vx <= r2 * (1.0 + 1e-12):
                pts_in.append((ux, vx))
        for (ax, ay), (bx, by) in (((u0, v0), (u1, v1)), ((u1, v1), (u2, v2)), ((u2, v2), (u0, v0))):
            for t in _segment_circle_roots_stable(ax, ay, bx, by, radius):
                pts_in.append((ax + t * (bx - ax), ay + t * (by - ay)))
        occluded_v = False
        if pts_in and n_nv > 0:
            all_covered = True
            for px, py in pts_in:
                covered_pt = False
                for tj in nonvert_tris:
                    if _point_in_tri_2d(px, py, tj[0], tj[1], tj[3], tj[4], tj[6], tj[7], tj[9], tol=1e-10):
                        hj = _h_bary_clamped(
                            px, py, tj[0], tj[1], tj[2], tj[3], tj[4], tj[5], tj[6], tj[7], tj[8], 1.0 / tj[9]
                        )
                        if hj > v_max + 1e-9:
                            covered_pt = True
                            break
                if not covered_pt:
                    all_covered = False
                    break
            occluded_v = all_covered
        if occluded_v:
            continue
        n_hit += 1
        if v_min < min_h:
            min_h = v_min

    if n_hit == 0:
        return 0, None
    return n_hit, (0.0 if min_h == 0.0 else float(min_h))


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
    raw_spec = _validate_platform_spec_obj(platform_spec)

    if type(thresholds) is not CrestalDepthThresholds:
        raise CrestalDepthQCError("thresholds must be exact CrestalDepthThresholds")
    _validate_thresholds_obj(thresholds)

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

    plat_center: Tuple[float, float, float] = raw_spec["platform_center_lps"]
    axis_unit: Tuple[float, float, float] = raw_spec["axis_coronal_to_apical_lps"]
    radius = float(raw_spec["platform_radius_mm"])
    spec_site_id: str = raw_spec["site_id"]
    spec_implant_type: str = raw_spec["implant_type"]
    spec_collar_h: float = float(raw_spec["collar_polished_height_mm"])

    plat_arr = np.array(plat_center, dtype=np.float64)
    a_hat = np.array(axis_unit, dtype=np.float64)
    # Coronal unit vector (pointing from platform up toward oral cavity / mucosa / bone crest above platform).
    c_hat = -a_hat
    u_hat, v_hat, c_hat = _build_orthonormal_frame(c_hat)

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

    crest_pieces: List[_ArcPiece] = []
    crest_vert_hits: List[_VertHit] = []

    def _half_ulps(point: np.ndarray) -> Tuple[float, float, float]:
        x, y, z = point
        return 0.5 * math.ulp(x), 0.5 * math.ulp(y), 0.5 * math.ulp(z)

    plat_err = _half_ulps(plat_arr)
    # Model the scalar center projection at the world magnitude with the
    # existing padding. Keep the original 3D error guard independently.
    plat_radial_err = _WORLD_COORD_UNC_FACTOR * 0.5 * math.ulp(math.hypot(*plat_center))
    v_ulp_cache: Dict[int, Tuple[float, float, float]] = {}

    def _vertex_world_err(vi: int) -> Tuple[float, float, float]:
        err = v_ulp_cache.get(vi)
        if err is None:
            err = _half_ulps(Vb[vi])
            v_ulp_cache[vi] = err
        return err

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

        tri_pieces, tri_vhits = _extract_triangle_circle_pieces(
            fi,
            u0, v0, h0,
            u1, v1, h1,
            u2, v2, h2,
            radius,
            _vertex_world_err(i0),
            _vertex_world_err(i1),
            _vertex_world_err(i2),
            plat_err,
            plat_radial_err,
            u_hat,
            v_hat,
        )
        if tri_pieces:
            crest_pieces.extend(tri_pieces)
        if tri_vhits:
            crest_vert_hits.extend(tri_vhits)

    n_crest_hit, cov_frac, global_h_min, mean_h, global_h_max, cov_unc = _resolve_crest_upper_envelope(
        crest_pieces, crest_vert_hits, radius
    )

    # Fail-closed UNKNOWN when bone_crest mesh does not cover/intersect the platform perimeter!
    if n_crest_hit == 0:
        return CrestalPlatformDepthQC(
            case_id=clean_case_id,
            site_id=spec_site_id,
            implant_type=spec_implant_type,
            collar_polished_height_mm=spec_collar_h,
            platform_center_lps=plat_center,
            axis_coronal_to_apical_lps=axis_unit,
            platform_radius_mm=radius,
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

    min_depth = 0.0 if global_h_min == 0.0 else float(global_h_min)
    mean_depth: Optional[float] = None if mean_h is None else (0.0 if mean_h == 0.0 else float(mean_h))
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

        muc_nonvert: List[Tuple[float, float, float, float, float, float, float, float, float, float, float]] = []
        muc_vert: List[Tuple[float, float, float, float, float, float, float, float, float, float]] = []
        for fi in m_cand_indices.tolist():
            i0, i1, i2 = int(Fm[fi, 0]), int(Fm[fi, 1]), int(Fm[fi, 2])
            u0, v0, h0 = float(um[i0]), float(vm[i0]), float(hm[i0])
            u1, v1, h1 = float(um[i1]), float(vm[i1]), float(hm[i1])
            u2, v2, h2 = float(um[i2]), float(vm[i2]), float(hm[i2])

            du1, dv1, dh1 = u1 - u0, v1 - v0, h1 - h0
            du2, dv2, dh2 = u2 - u0, v2 - v0, h2 - h0
            nx = dv1 * dh2 - dh1 * dv2
            ny = dh1 * du2 - du1 * dh2
            nz = du1 * dv2 - dv1 * du2
            n_len = math.hypot(nx, ny, nz)
            if not math.isfinite(n_len) or n_len <= 2.0 * _DEGEN_AREA_TOL:
                raise CrestalDepthQCError("degenerate triangle normal on mucosa")

            # On closed gingival/IOS mucosa volumes (solid alveolar ridge models or soft-tissue slabs),
            # select coronal/oral-facing faces (n . c_hat > 0), culling apical model bases and
            # periosteal bone-facing undersides (n . c_hat <= 0).
            if bool(m_closed[fi]) and (nz / n_len) <= 1e-12:
                continue

            tri_min = _min_height_triangle_in_disk_exact(u0, v0, h0, u1, v1, h1, u2, v2, h2, radius)
            if tri_min is None:
                continue

            cos_tilt = abs(nz) / n_len
            if cos_tilt > 1e-9 and abs(nz) > 1e-12 * max(1.0, du1 * du1 + dv1 * dv1, du2 * du2 + dv2 * dv2):
                if nz > 0.0:
                    muc_nonvert.append((u0, v0, h0, u1, v1, h1, u2, v2, h2, nz, tri_min))
                else:
                    muc_nonvert.append((u0, v0, h0, u2, v2, h2, u1, v1, h1, -nz, tri_min))
            else:
                muc_vert.append((u0, v0, h0, u1, v1, h1, u2, v2, h2, tri_min))

        n_mucosa_hit, soft_tissue_h = _evaluate_mucosa_upper_envelope_min(muc_nonvert, muc_vert, radius)

    status, passed, reasons = _evaluate_clinical_reasons(
        min_depth=min_depth,
        max_depth=max_depth,
        exposure=max_exposure,
        slope_delta=slope_delta,
        overhang=profiler_overhang,
        perimeter_coverage_fraction=float(cov_frac),
        perimeter_coverage_uncertainty_fraction=float(cov_unc),
        mucosa_evaluated=mucosa_provided,
        soft_tissue_height=soft_tissue_h,
        thresholds=thresholds,
    )

    return CrestalPlatformDepthQC(
        case_id=clean_case_id,
        site_id=spec_site_id,
        implant_type=spec_implant_type,
        collar_polished_height_mm=spec_collar_h,
        platform_center_lps=plat_center,
        axis_coronal_to_apical_lps=axis_unit,
        platform_radius_mm=radius,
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
        perimeter_coverage_uncertainty_fraction=float(cov_unc),
    )
