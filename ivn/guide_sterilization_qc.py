"""V2-158 (BSP-M6-13): Surgical Guide Sterilization Thermal-Warpage, Autoclave vs
Cold-Disinfection Resin Compatibility & Dimensional Tolerance Budget QC.

``SE(3) 1000 mm``-invariant, zero-default post-processing sterilization compatibility and
anisotropic thermal-warpage dimensional fit budget QC engine (``ESTIMATED``, ``draft_ai``).

Key mathematical & governance invariants:
- Zero hardcoded clinical, resin, or sterilization defaults: every resin thermal rating,
  sterilization protocol parameter, and dimensional tolerance threshold MUST be supplied
  explicitly by the caller.
- Scale-guarded ``math.frexp``/``math.ldexp`` unit-axis normalization safe across the entire
  finite ``float64`` exponent range including ``1e200`` and subnormal ``1e-320`` vectors.
- Exact ``SE(3) 1000 mm``-invariant (``< 1e-11``) and sleeve-point-permutation-invariant
  anisotropic thermal arch-span drift decomposition (cancellation-free orthogonal projection
  ``d_perp = d - (d . b_hat) * b_hat``), cumulative press-fit sleeve-bore thermal distortion,
  residual intaglio seating-gap clearance interval budget, and thermal buckling wall thickness.
- Self-verifying frozen dataclasses with module-private monkeypatch-proof validation that
  independently recomputes EVERY thermal & dimensional metric and failure reason from persisted
  specs, rejecting forged ``PASS``, ``EvilStr``/``EvilFloat``/``EvilInt``, subclasses, class
  ``@property`` shadowing, and extra ``__dict__`` attributes.
- Canonical :mod:`ivn.phi_f06_guard` plus local checks for numeric DICOM tags and glued density labels.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import math
import re
from typing import Any, Dict, Final, FrozenSet, List, Optional, Tuple
import unicodedata

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "GuideSterilizationQCError",
    "STERILIZATION_METHODS",
    "GUIDE_STERILIZATION_FAILURE_REASONS",
    "GUIDE_STERILIZATION_FAILURE_REASON_SET",
    "GuideResinThermalProfileSpec",
    "SterilizationCycleSpec",
    "GuideSterilizationGeometrySpec",
    "GuideSterilizationThresholds",
    "GuideSterilizationQC",
    "evaluate_guide_sterilization_qc",
]

# Bound module-load guard references so post-import monkeypatching of ivn.phi_f06_guard cannot weaken checks.
_validate_clean_identifier = validate_clean_identifier
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict

STERILIZATION_METHODS: FrozenSet[str] = frozenset(
    {
        "steam_134c",
        "steam_121c",
        "cold_chemical",
        "h2o2_plasma",
        "eto_gas",
    }
)

GUIDE_STERILIZATION_FAILURE_REASONS: Tuple[str, ...] = (
    "STERILIZATION_METHOD_INCOMPATIBLE",
    "STERILIZATION_TEMP_EXCEEDED",
    "STERILIZATION_EXPOSURE_EXCEEDED",
    "STERILIZATION_CYCLES_EXCEEDED",
    "GUIDE_WALL_TOO_THIN_FOR_STERILIZATION",
    "ARCH_SPAN_WARPAGE_EXCEEDED",
    "SLEEVE_BORE_WARPAGE_EXCEEDED",
    "INTAGLIO_CLEARANCE_BUDGET_VIOLATION",
)
GUIDE_STERILIZATION_FAILURE_REASON_SET: FrozenSet[str] = frozenset(GUIDE_STERILIZATION_FAILURE_REASONS)

_MAX_SLEEVE_POINTS = 512
_ANCHOR_EPS_MM = 1e-9  # Numerical coincidence only, not a clinical spacing threshold.
_MAX_COORD_MM = 1.0e100
_MAX_DIM_MM = 1.0e6
_MAX_TEMP_C = 1.0e6
_MIN_TEMP_C = -273.15
_MAX_EXPOSURE_MIN = 1.0e6
_MAX_CYCLES = 1_000_000
_MAX_WARPAGE_PCT = 100.0
_UNIT_TOL = 1e-6
_REVERIFY_REL_TOL = 1e-11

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


class GuideSterilizationQCError(ValueError):
    """Fail-closed domain error for invalid sterilization specs, forged QC objects, or PHI/F06 leaks."""


def _ulp_tol(threshold: float) -> float:
    """Scale-aware ULP boundary tolerance shared across evaluator, validator, and Slicer step wrapper."""
    return 1e-9 * max(1.0, abs(threshold))


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


# Each DICOM group and element can carry its own hex prefix.
_STERILIZATION_ID_MARKER: Final = re.compile(
    r"\((?:0x)?[0-9a-f]{4},(?:0x)?[0-9a-f]{4}\)"
    r"|(?:0x)?(?:00(?:02|08|10|12|16|18|20|28|32|38|40|42)|3006)[\W_]*(?:0x)?[0-9a-f]{4}"
)
_STERILIZATION_COMPOUND_MARKER: Final = re.compile(
    r"sitehu|d[1-5]bone"
    r"|(?-i:(?<![A-Za-z])(?!(?:[cknpt]|arc)hu(?![a-z]))[a-z]{2,}(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))"
)


def _identifier_violation(
    value: str, *, _normalize=unicodedata.normalize,
    _dicom=_STERILIZATION_ID_MARKER.search, _density=_STERILIZATION_COMPOUND_MARKER.search,
) -> Optional[str]:
    """Bind both searches at import for ingress and independent diagnostics."""
    folded = _normalize("NFKC", value).casefold()
    if _dicom("".join(folded.split())):
        return "PHI_MARKER_DETECTED"
    # Keep word boundaries intact for Vietnamese labels such as khu_1 and thu_2.
    if _density(folded):
        return "F06_DENSITY_CLAIM_DETECTED"
    return None


def _check_clean_id(value: Any, field_name: str) -> str:
    try:
        clean = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideSterilizationQCError(str(exc)) from None
    violation = _identifier_violation(clean)
    if violation:
        raise GuideSterilizationQCError(f"{field_name}: {violation}")
    return clean


def _check_dataclass_dict(
    inst: Any,
    expected_fields: FrozenSet[str],
    *,
    label: str,
    expected_type: type,
) -> Dict[str, Any]:
    try:
        return _validate_strict_dataclass_dict(
            inst,
            expected_fields,
            label=label,
            expected_type=expected_type,
        )
    except PhiF06GuardError as exc:
        raise GuideSterilizationQCError(str(exc)) from None


def _check_failure_reasons(reasons: Any, *, field_name: str = "failure_reasons") -> Tuple[str, ...]:
    try:
        return _validate_closed_failure_reasons(
            reasons,
            GUIDE_STERILIZATION_FAILURE_REASON_SET,
            field_name=field_name,
        )
    except PhiF06GuardError as exc:
        raise GuideSterilizationQCError(str(exc)) from None


def _strict_real(
    value: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    min_inclusive: bool = True,
    max_val: Optional[float] = _MAX_DIM_MM,
) -> float:
    if value is None or isinstance(value, (bool, np.bool_)):
        raise GuideSterilizationQCError(f"{name}: expected finite real number (not bool)")
    # Only plain arrays may be unboxed. MaskedArray.item() discards the mask.
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise GuideSterilizationQCError(f"{name}: expected scalar finite real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise GuideSterilizationQCError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _REAL_SCALAR_TYPES:
        raise GuideSterilizationQCError(f"{name}: expected built-in int/float or standard NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise GuideSterilizationQCError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out):
        raise GuideSterilizationQCError(f"{name}: must be finite")
    if min_val is not None:
        if min_inclusive and out < min_val:
            raise GuideSterilizationQCError(f"{name}: below valid domain minimum")
        if not min_inclusive and out <= min_val:
            raise GuideSterilizationQCError(f"{name}: must exceed valid domain minimum")
    if max_val is not None and out > max_val:
        raise GuideSterilizationQCError(f"{name}: exceeds safe domain maximum")
    if max_val is not None and min_val is None and abs(out) > max_val:
        raise GuideSterilizationQCError(f"{name}: exceeds safe magnitude bound")
    return _clean_zero(out)


def _strict_int(value: Any, name: str, *, min_val: int = 1, max_val: int = _MAX_CYCLES) -> int:
    if value is None or isinstance(value, (bool, np.bool_)):
        raise GuideSterilizationQCError(f"{name}: expected integer (not bool)")
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise GuideSterilizationQCError(f"{name}: expected scalar integer")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise GuideSterilizationQCError(f"{name}: expected integer (not bool)")
    if type(value) not in _INT_SCALAR_TYPES:
        raise GuideSterilizationQCError(f"{name}: expected exact integer scalar")
    try:
        iv = int(value)
    except (TypeError, ValueError, OverflowError):
        raise GuideSterilizationQCError(f"{name}: invalid integer") from None
    if iv < min_val or iv > max_val:
        raise GuideSterilizationQCError(f"{name}: integer out of valid domain")
    return iv


def _strict_exact_float(
    value: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    min_inclusive: bool = True,
    max_val: Optional[float] = _MAX_DIM_MM,
) -> float:
    if type(value) is not float:
        raise GuideSterilizationQCError(f"{name}: expected exact float")
    if not math.isfinite(value):
        raise GuideSterilizationQCError(f"{name}: must be finite")
    if min_val is not None:
        if min_inclusive and value < min_val:
            raise GuideSterilizationQCError(f"{name}: below valid domain minimum")
        if not min_inclusive and value <= min_val:
            raise GuideSterilizationQCError(f"{name}: must exceed valid domain minimum")
    if max_val is not None and value > max_val:
        raise GuideSterilizationQCError(f"{name}: exceeds safe domain maximum")
    if max_val is not None and min_val is None and abs(value) > max_val:
        raise GuideSterilizationQCError(f"{name}: exceeds safe magnitude bound")
    return _clean_zero(value)


def _strict_exact_int(value: Any, name: str, *, min_val: int = 0, max_val: int = _MAX_CYCLES) -> int:
    if type(value) is not int:
        raise GuideSterilizationQCError(f"{name}: expected exact int")
    if value < min_val or value > max_val:
        raise GuideSterilizationQCError(f"{name}: integer out of valid domain")
    return value


def _strict_vec3(raw: Any, name: str, *, max_abs: Optional[float] = _MAX_COORD_MM) -> Tuple[float, float, float]:
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise GuideSterilizationQCError(f"{name}: expected 1D length-3 numeric array (not bool)")
        if raw.dtype == object:
            vals = [_strict_real(v, f"{name}[{i}]", max_val=max_abs) for i, v in enumerate(raw)]
        elif raw.dtype.kind in "iuf":
            vals = [_strict_real(v, f"{name}[{i}]", max_val=max_abs) for i, v in enumerate(raw.tolist())]
        else:
            raise GuideSterilizationQCError(f"{name}: expected real numeric array")
        return (vals[0], vals[1], vals[2])
    if type(raw) not in (tuple, list):
        raise GuideSterilizationQCError(f"{name}: expected tuple, list, or 1D ndarray of 3 real numbers")
    if len(raw) != 3:
        raise GuideSterilizationQCError(f"{name}: expected exactly 3 real numbers")
    vals = [_strict_real(raw[i], f"{name}[{i}]", max_val=max_abs) for i in range(3)]
    return (vals[0], vals[1], vals[2])


def _scaled_normalize_vec3(vec: Tuple[float, float, float], name: str) -> Tuple[float, float, float]:
    """Exact power-of-two ``frexp``/``ldexp`` scaled-norm unit normalization.

    Safe across the entire finite ``float64`` exponent range from subnormal ``5e-324`` / ``1e-320``
    up to ``1e200`` / ``1e308`` with zero overflow, zero underflow, and zero extra scaling roundoff.
    """
    ax, ay, az = vec
    scale = max(abs(ax), abs(ay), abs(az))
    if not math.isfinite(scale) or scale == 0.0:
        raise GuideSterilizationQCError(f"{name}: expected non-zero finite 3D vector")
    _, exp = math.frexp(scale)
    sx = math.ldexp(ax, -exp)
    sy = math.ldexp(ay, -exp)
    sz = math.ldexp(az, -exp)
    nrm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(nrm) or nrm <= 0.0:
        raise GuideSterilizationQCError(f"{name}: failed scaled-norm normalization")
    ux = sx / nrm
    uy = sy / nrm
    uz = sz / nrm
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise GuideSterilizationQCError(f"{name}: non-finite normalized vector")
    return (_clean_zero(ux), _clean_zero(uy), _clean_zero(uz))


def _assert_scaled_unit_vec3(raw: Any, name: str) -> Tuple[float, float, float]:
    """Validate an exact 3-tuple of exact floats with unit length (overflow/underflow safe)."""
    if type(raw) is not tuple or len(raw) != 3:
        raise GuideSterilizationQCError(f"{name}: must be a 3-tuple of exact floats")
    ax = _strict_exact_float(raw[0], f"{name}[0]", max_val=None)
    ay = _strict_exact_float(raw[1], f"{name}[1]", max_val=None)
    az = _strict_exact_float(raw[2], f"{name}[2]", max_val=None)
    scale = max(abs(ax), abs(ay), abs(az))
    if not math.isfinite(scale) or scale < 0.5 or scale > 2.0:
        raise GuideSterilizationQCError(f"{name}: axis is not unit length")
    _, exp = math.frexp(scale)
    sx = math.ldexp(ax, -exp)
    sy = math.ldexp(ay, -exp)
    sz = math.ldexp(az, -exp)
    nrm = math.ldexp(math.sqrt(sx * sx + sy * sy + sz * sz), exp)
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise GuideSterilizationQCError(f"{name}: axis is not unit length")
    return (ax, ay, az)


def _coerce_allowed_methods(raw: Any) -> Tuple[str, ...]:
    if type(raw) not in (tuple, list) or len(raw) == 0:
        raise GuideSterilizationQCError("allowed_methods must be a non-empty tuple or list of exact str")
    if len(raw) > len(STERILIZATION_METHODS):
        raise GuideSterilizationQCError("allowed_methods contains duplicate or excessive entries")
    seen: set[str] = set()
    out: List[str] = []
    for idx, item in enumerate(raw):
        if type(item) is not str or item not in STERILIZATION_METHODS:
            raise GuideSterilizationQCError(f"allowed_methods[{idx}]: invalid sterilization method")
        if item in seen:
            raise GuideSterilizationQCError("allowed_methods contains duplicate sterilization method")
        seen.add(item)
        out.append(item)
    return tuple(out)


def _coerce_sleeve_points(raw: Any) -> Tuple[Tuple[float, float, float], ...]:
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 2 or raw.shape[1] != 3:
            raise GuideSterilizationQCError("sleeve_points_lps ndarray must have shape (N >= 1, 3) and numeric dtype")
    elif type(raw) not in (tuple, list):
        raise GuideSterilizationQCError("sleeve_points_lps must be an exact tuple, list, or 2D ndarray")
    n_pts = len(raw)
    if n_pts < 1 or n_pts > _MAX_SLEEVE_POINTS:
        raise GuideSterilizationQCError(f"sleeve_points_lps count must be in 1..{_MAX_SLEEVE_POINTS}")
    return tuple(_strict_vec3(raw[i], f"sleeve_points_lps[{i}]", max_abs=_MAX_COORD_MM) for i in range(n_pts))


# ---------------------------------------------------------------------------
# Public Frozen Dataclasses (Zero Hardcoded Clinical / Vendor Defaults)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GuideResinThermalProfileSpec:
    """Caller-supplied surgical-guide resin thermal certification & anisotropic warpage profile."""

    resin_code: str
    allowed_methods: Tuple[str, ...]
    max_certified_temp_c: float
    max_certified_exposure_min: float
    max_certified_cycles: int
    linear_thermal_warpage_pct_xy: float
    linear_thermal_warpage_pct_z: float
    min_autoclave_wall_mm: float

    def __post_init__(self) -> None:
        if type(self) is not GuideResinThermalProfileSpec:
            raise GuideSterilizationQCError("GuideResinThermalProfileSpec subclasses are forbidden")
        clean_code = _check_clean_id(self.resin_code, "resin_code")
        methods = _coerce_allowed_methods(self.allowed_methods)
        max_t = _strict_real(
            self.max_certified_temp_c,
            "max_certified_temp_c",
            min_val=_MIN_TEMP_C,
            min_inclusive=False,
            max_val=_MAX_TEMP_C,
        )
        max_exp = _strict_real(
            self.max_certified_exposure_min,
            "max_certified_exposure_min",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_EXPOSURE_MIN,
        )
        max_cyc = _strict_int(self.max_certified_cycles, "max_certified_cycles", min_val=1, max_val=_MAX_CYCLES)
        pct_xy = _strict_real(
            self.linear_thermal_warpage_pct_xy,
            "linear_thermal_warpage_pct_xy",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_WARPAGE_PCT,
        )
        pct_z = _strict_real(
            self.linear_thermal_warpage_pct_z,
            "linear_thermal_warpage_pct_z",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_WARPAGE_PCT,
        )
        min_wall = _strict_real(
            self.min_autoclave_wall_mm,
            "min_autoclave_wall_mm",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        object.__setattr__(self, "resin_code", clean_code)
        object.__setattr__(self, "allowed_methods", methods)
        object.__setattr__(self, "max_certified_temp_c", max_t)
        object.__setattr__(self, "max_certified_exposure_min", max_exp)
        object.__setattr__(self, "max_certified_cycles", max_cyc)
        object.__setattr__(self, "linear_thermal_warpage_pct_xy", pct_xy)
        object.__setattr__(self, "linear_thermal_warpage_pct_z", pct_z)
        object.__setattr__(self, "min_autoclave_wall_mm", min_wall)
        _validate_resin_profile_obj(self)

    def validate(self) -> None:
        _validate_resin_profile_obj(self)


_RESIN_PROFILE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideResinThermalProfileSpec))


def _validate_resin_profile_obj(obj: Any) -> Dict[str, Any]:
    raw = _check_dataclass_dict(
        obj,
        _RESIN_PROFILE_FIELDS,
        label="resin_profile",
        expected_type=GuideResinThermalProfileSpec,
    )
    _check_clean_id(raw["resin_code"], "resin_code")
    methods = raw["allowed_methods"]
    if type(methods) is not tuple or len(methods) == 0 or len(methods) > len(STERILIZATION_METHODS):
        raise GuideSterilizationQCError("allowed_methods must be a non-empty tuple of valid sterilization methods")
    seen: set[str] = set()
    for idx, item in enumerate(methods):
        if type(item) is not str or item not in STERILIZATION_METHODS or item in seen:
            raise GuideSterilizationQCError(f"allowed_methods[{idx}]: invalid or duplicate method")
        seen.add(item)
    _strict_exact_float(
        raw["max_certified_temp_c"],
        "max_certified_temp_c",
        min_val=_MIN_TEMP_C,
        min_inclusive=False,
        max_val=_MAX_TEMP_C,
    )
    _strict_exact_float(
        raw["max_certified_exposure_min"],
        "max_certified_exposure_min",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_EXPOSURE_MIN,
    )
    _strict_exact_int(raw["max_certified_cycles"], "max_certified_cycles", min_val=1, max_val=_MAX_CYCLES)
    _strict_exact_float(
        raw["linear_thermal_warpage_pct_xy"],
        "linear_thermal_warpage_pct_xy",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_WARPAGE_PCT,
    )
    _strict_exact_float(
        raw["linear_thermal_warpage_pct_z"],
        "linear_thermal_warpage_pct_z",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_WARPAGE_PCT,
    )
    _strict_exact_float(
        raw["min_autoclave_wall_mm"],
        "min_autoclave_wall_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    return raw


@dataclass(frozen=True)
class SterilizationCycleSpec:
    """Caller-supplied clinic sterilization protocol cycle parameters."""

    cycle_id: str
    method: str
    peak_temp_c: float
    exposure_min: float
    planned_cycles: int

    def __post_init__(self) -> None:
        if type(self) is not SterilizationCycleSpec:
            raise GuideSterilizationQCError("SterilizationCycleSpec subclasses are forbidden")
        clean_cid = _check_clean_id(self.cycle_id, "cycle_id")
        if type(self.method) is not str or self.method not in STERILIZATION_METHODS:
            raise GuideSterilizationQCError("method must be exact str in STERILIZATION_METHODS")
        peak_t = _strict_real(
            self.peak_temp_c,
            "peak_temp_c",
            min_val=_MIN_TEMP_C,
            min_inclusive=False,
            max_val=_MAX_TEMP_C,
        )
        exp_m = _strict_real(
            self.exposure_min,
            "exposure_min",
            min_val=0.0,
            min_inclusive=False,
            max_val=_MAX_EXPOSURE_MIN,
        )
        n_cyc = _strict_int(self.planned_cycles, "planned_cycles", min_val=1, max_val=_MAX_CYCLES)
        object.__setattr__(self, "cycle_id", clean_cid)
        object.__setattr__(self, "peak_temp_c", peak_t)
        object.__setattr__(self, "exposure_min", exp_m)
        object.__setattr__(self, "planned_cycles", n_cyc)
        _validate_cycle_obj(self)

    def validate(self) -> None:
        _validate_cycle_obj(self)


_CYCLE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SterilizationCycleSpec))


def _validate_cycle_obj(obj: Any) -> Dict[str, Any]:
    raw = _check_dataclass_dict(obj, _CYCLE_FIELDS, label="cycle", expected_type=SterilizationCycleSpec)
    _check_clean_id(raw["cycle_id"], "cycle_id")
    meth = raw["method"]
    if type(meth) is not str or meth not in STERILIZATION_METHODS:
        raise GuideSterilizationQCError("method must be exact str in STERILIZATION_METHODS")
    peak = _strict_exact_float(
        raw["peak_temp_c"],
        "peak_temp_c",
        min_val=_MIN_TEMP_C,
        min_inclusive=False,
        max_val=_MAX_TEMP_C,
    )
    # The two steam method identifiers encode exact temperatures. Other
    # methods carry no numeric setpoint and use the supplied resin limits.
    if (meth == "steam_121c" and peak != 121.0) or (meth == "steam_134c" and peak != 134.0):
        raise GuideSterilizationQCError("peak_temp_c contradicts steam method")
    _strict_exact_float(
        raw["exposure_min"],
        "exposure_min",
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_EXPOSURE_MIN,
    )
    _strict_exact_int(raw["planned_cycles"], "planned_cycles", min_val=1, max_val=_MAX_CYCLES)
    return raw


@dataclass(frozen=True)
class GuideSterilizationGeometrySpec:
    """Surgical guide sleeve-anchor geometry, build orientation, bore & wall dimensions in ``CBCT_LPS``."""

    site_id: str
    sleeve_points_lps: Tuple[Tuple[float, float, float], ...]
    build_up_axis_lps: Tuple[float, float, float]
    nominal_sleeve_bore_diameter_mm: float
    nominal_intaglio_offset_mm: float
    min_guide_wall_thickness_mm: float

    def __post_init__(self) -> None:
        if type(self) is not GuideSterilizationGeometrySpec:
            raise GuideSterilizationQCError("GuideSterilizationGeometrySpec subclasses are forbidden")
        clean_sid = _check_clean_id(self.site_id, "site_id")
        pts = _coerce_sleeve_points(self.sleeve_points_lps)
        raw_axis = _strict_vec3(self.build_up_axis_lps, "build_up_axis_lps", max_abs=None)
        unit_axis = _scaled_normalize_vec3(raw_axis, "build_up_axis_lps")
        bore = _strict_real(
            self.nominal_sleeve_bore_diameter_mm,
            "nominal_sleeve_bore_diameter_mm",
            min_val=0.0,
            min_inclusive=False,
            max_val=_MAX_DIM_MM,
        )
        offset = _strict_real(
            self.nominal_intaglio_offset_mm,
            "nominal_intaglio_offset_mm",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        wall = _strict_real(
            self.min_guide_wall_thickness_mm,
            "min_guide_wall_thickness_mm",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        object.__setattr__(self, "site_id", clean_sid)
        object.__setattr__(self, "sleeve_points_lps", pts)
        object.__setattr__(self, "build_up_axis_lps", unit_axis)
        object.__setattr__(self, "nominal_sleeve_bore_diameter_mm", bore)
        object.__setattr__(self, "nominal_intaglio_offset_mm", offset)
        object.__setattr__(self, "min_guide_wall_thickness_mm", wall)
        _validate_geometry_obj(self)

    def validate(self) -> None:
        _validate_geometry_obj(self)


_GEOMETRY_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideSterilizationGeometrySpec))


def _validate_geometry_obj(obj: Any) -> Dict[str, Any]:
    raw = _check_dataclass_dict(obj, _GEOMETRY_FIELDS, label="geometry", expected_type=GuideSterilizationGeometrySpec)
    _check_clean_id(raw["site_id"], "site_id")
    pts = raw["sleeve_points_lps"]
    if type(pts) is not tuple or len(pts) < 1 or len(pts) > _MAX_SLEEVE_POINTS:
        raise GuideSterilizationQCError(f"sleeve_points_lps must be tuple of 1..{_MAX_SLEEVE_POINTS} 3D float tuples")
    for idx, pt in enumerate(pts):
        if type(pt) is not tuple or len(pt) != 3:
            raise GuideSterilizationQCError(f"sleeve_points_lps[{idx}]: must be 3-tuple of exact floats")
        for c in range(3):
            _strict_exact_float(pt[c], f"sleeve_points_lps[{idx}][{c}]", max_val=_MAX_COORD_MM)
        if any(math.dist(pt, pts[j]) <= _ANCHOR_EPS_MM for j in range(idx)):
            raise GuideSterilizationQCError("sleeve_points_lps: coincident anchors")
    _assert_scaled_unit_vec3(raw["build_up_axis_lps"], "build_up_axis_lps")
    _strict_exact_float(
        raw["nominal_sleeve_bore_diameter_mm"],
        "nominal_sleeve_bore_diameter_mm",
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_DIM_MM,
    )
    _strict_exact_float(
        raw["nominal_intaglio_offset_mm"],
        "nominal_intaglio_offset_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    _strict_exact_float(
        raw["min_guide_wall_thickness_mm"],
        "min_guide_wall_thickness_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    return raw


@dataclass(frozen=True)
class GuideSterilizationThresholds:
    """Explicit caller-supplied sterilization dimensional & wall-margin limits (zero hardcoded defaults)."""

    max_arch_span_drift_mm: float
    max_sleeve_bore_drift_mm: float
    min_residual_intaglio_clearance_mm: float
    max_residual_intaglio_clearance_mm: float
    min_wall_safety_margin_mm: float

    def __post_init__(self) -> None:
        if type(self) is not GuideSterilizationThresholds:
            raise GuideSterilizationQCError("GuideSterilizationThresholds subclasses are forbidden")
        max_arch = _strict_real(
            self.max_arch_span_drift_mm,
            "max_arch_span_drift_mm",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        max_bore = _strict_real(
            self.max_sleeve_bore_drift_mm,
            "max_sleeve_bore_drift_mm",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        min_clr = _strict_real(
            self.min_residual_intaglio_clearance_mm,
            "min_residual_intaglio_clearance_mm",
            min_val=-_MAX_DIM_MM,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        max_clr = _strict_real(
            self.max_residual_intaglio_clearance_mm,
            "max_residual_intaglio_clearance_mm",
            min_val=-_MAX_DIM_MM,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        if max_clr < min_clr:
            raise GuideSterilizationQCError(
                "max_residual_intaglio_clearance_mm must be >= min_residual_intaglio_clearance_mm"
            )
        min_margin = _strict_real(
            self.min_wall_safety_margin_mm,
            "min_wall_safety_margin_mm",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        object.__setattr__(self, "max_arch_span_drift_mm", max_arch)
        object.__setattr__(self, "max_sleeve_bore_drift_mm", max_bore)
        object.__setattr__(self, "min_residual_intaglio_clearance_mm", min_clr)
        object.__setattr__(self, "max_residual_intaglio_clearance_mm", max_clr)
        object.__setattr__(self, "min_wall_safety_margin_mm", min_margin)
        _validate_thresholds_obj(self)

    def validate(self) -> None:
        _validate_thresholds_obj(self)


_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideSterilizationThresholds))


def _validate_thresholds_obj(obj: Any) -> Dict[str, Any]:
    raw = _check_dataclass_dict(obj, _THRESHOLDS_FIELDS, label="thresholds", expected_type=GuideSterilizationThresholds)
    _strict_exact_float(
        raw["max_arch_span_drift_mm"],
        "max_arch_span_drift_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    _strict_exact_float(
        raw["max_sleeve_bore_drift_mm"],
        "max_sleeve_bore_drift_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    min_clr = _strict_exact_float(
        raw["min_residual_intaglio_clearance_mm"],
        "min_residual_intaglio_clearance_mm",
        min_val=-_MAX_DIM_MM,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    max_clr = _strict_exact_float(
        raw["max_residual_intaglio_clearance_mm"],
        "max_residual_intaglio_clearance_mm",
        min_val=-_MAX_DIM_MM,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    if max_clr < min_clr:
        raise GuideSterilizationQCError(
            "max_residual_intaglio_clearance_mm < min_residual_intaglio_clearance_mm"
        )
    _strict_exact_float(
        raw["min_wall_safety_margin_mm"],
        "min_wall_safety_margin_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    return raw


# ---------------------------------------------------------------------------
# Pure SE(3)-Invariant Thermal & Dimensional Physics Core
# ---------------------------------------------------------------------------

def _projection_roundoff_mm(
    point_norm: float, span: float, axis: Tuple[float, float, float],
) -> float:
    """Bound translation and projection noise before multiplying by strain."""
    # A coordinate axis selects components directly without cancellation.
    if axis.count(0.0) == 2:
        return 0.0
    # Two rounded endpoints plus the dot product and orthogonal subtraction.
    return math.ulp(1.0) * (point_norm + 8.0 * span)


def _compute_metrics_and_verdict(
    raw_resin: Dict[str, Any],
    raw_cycle: Dict[str, Any],
    raw_geom: Dict[str, Any],
    raw_thr: Dict[str, Any],
) -> Dict[str, Any]:
    """Exact ``SE(3) 1000 mm``-invariant thermal & anisotropic dimensional warpage evaluation."""
    pts: Tuple[Tuple[float, float, float], ...] = raw_geom["sleeve_points_lps"]
    bx, by, bz = raw_geom["build_up_axis_lps"]
    pct_xy = float(raw_resin["linear_thermal_warpage_pct_xy"])
    pct_z = float(raw_resin["linear_thermal_warpage_pct_z"])
    n_cycles = int(raw_cycle["planned_cycles"])

    strain_xy = (pct_xy / 100.0) * float(n_cycles)
    strain_z = (pct_z / 100.0) * float(n_cycles)

    n_pts = len(pts)
    max_arch_span_mm = 0.0
    max_arch_drift_mm = 0.0
    if n_pts >= 2:
        norms = [math.hypot(*p) for p in pts]
        for i in range(n_pts - 1):
            xi, yi, zi = pts[i]
            for j in range(i + 1, n_pts):
                # Subtract endpoints directly to avoid another rounding at a global centroid.
                xj, yj, zj = pts[j]
                dx, dy, dz = xj - xi, yj - yi, zj - zi
                proj_z = dx * bx + dy * by + dz * bz
                d_z = abs(proj_z)
                # Cancellation-free orthogonal projection in XY plane perpendicular to build_up_axis_lps.
                px = dx - proj_z * bx
                py = dy - proj_z * by
                pz = dz - proj_z * bz
                d_xy = math.hypot(px, py, pz)
                span_ij = math.hypot(dx, dy, dz)
                noise = _projection_roundoff_mm(max(norms[i], norms[j]), span_ij, raw_geom["build_up_axis_lps"])
                # Only the smaller component can be a projection residual.
                if d_xy < d_z and d_xy <= noise:
                    d_xy = 0.0
                elif d_z < d_xy and d_z <= noise:
                    d_z = 0.0
                drift_ij = math.hypot(d_xy * strain_xy, d_z * strain_z)
                if not (math.isfinite(span_ij) and math.isfinite(drift_ij)):
                    raise GuideSterilizationQCError("arch span thermal drift overflowed float64")
                if span_ij > max_arch_span_mm:
                    max_arch_span_mm = span_ij
                if drift_ij > max_arch_drift_mm:
                    max_arch_drift_mm = drift_ij

    max_strain = max(strain_xy, strain_z)
    bore_diam = float(raw_geom["nominal_sleeve_bore_diameter_mm"])
    sleeve_bore_drift_mm = bore_diam * max_strain
    if not math.isfinite(sleeve_bore_drift_mm):
        raise GuideSterilizationQCError("sleeve_bore_drift_mm overflowed float64")

    nom_offset = float(raw_geom["nominal_intaglio_offset_mm"])
    res_clr_min = nom_offset - max_arch_drift_mm
    res_clr_max = nom_offset + max_arch_drift_mm
    if not (math.isfinite(res_clr_min) and math.isfinite(res_clr_max)):
        raise GuideSterilizationQCError("residual intaglio clearance overflowed float64")

    req_min_wall = float(raw_resin["min_autoclave_wall_mm"]) + float(raw_thr["min_wall_safety_margin_mm"])
    if not math.isfinite(req_min_wall):
        raise GuideSterilizationQCError("required_min_wall_mm overflowed float64")

    reasons: List[str] = []
    if raw_cycle["method"] not in raw_resin["allowed_methods"]:
        reasons.append("STERILIZATION_METHOD_INCOMPATIBLE")
    max_cert_t = float(raw_resin["max_certified_temp_c"])
    if float(raw_cycle["peak_temp_c"]) > max_cert_t + _ulp_tol(max_cert_t):
        reasons.append("STERILIZATION_TEMP_EXCEEDED")
    max_cert_exp = float(raw_resin["max_certified_exposure_min"])
    exposure_slack = _ulp_tol(max_cert_exp) if max_cert_exp > 0.0 else 0.0
    if float(raw_cycle["exposure_min"]) > max_cert_exp + exposure_slack:
        reasons.append("STERILIZATION_EXPOSURE_EXCEEDED")
    if n_cycles > int(raw_resin["max_certified_cycles"]):
        reasons.append("STERILIZATION_CYCLES_EXCEEDED")
    if float(raw_geom["min_guide_wall_thickness_mm"]) < req_min_wall - _ulp_tol(req_min_wall):
        reasons.append("GUIDE_WALL_TOO_THIN_FOR_STERILIZATION")
    # Positive budgets have the same tolerance in every pose. Zero rejects any resolved drift.
    max_arch_thr = float(raw_thr["max_arch_span_drift_mm"])
    arch_slack = _ulp_tol(max_arch_thr) if max_arch_thr > 0.0 else 0.0
    if max_arch_drift_mm > max_arch_thr + arch_slack:
        reasons.append("ARCH_SPAN_WARPAGE_EXCEEDED")
    max_bore_thr = float(raw_thr["max_sleeve_bore_drift_mm"])
    if sleeve_bore_drift_mm > max_bore_thr + _ulp_tol(max_bore_thr):
        reasons.append("SLEEVE_BORE_WARPAGE_EXCEEDED")
    min_clr_thr = float(raw_thr["min_residual_intaglio_clearance_mm"])
    max_clr_thr = float(raw_thr["max_residual_intaglio_clearance_mm"])
    if (
        res_clr_min < min_clr_thr - _ulp_tol(min_clr_thr)
        or res_clr_max > max_clr_thr + _ulp_tol(max_clr_thr)
    ):
        reasons.append("INTAGLIO_CLEARANCE_BUDGET_VIOLATION")

    reasons_t = tuple(reasons)
    passed = len(reasons_t) == 0
    status = "PASS" if passed else "FAIL"
    return {
        "n_sleeves": n_pts,
        "max_arch_span_mm": _clean_zero(float(max_arch_span_mm)),
        "max_arch_span_drift_mm": _clean_zero(float(max_arch_drift_mm)),
        "sleeve_bore_drift_mm": _clean_zero(float(sleeve_bore_drift_mm)),
        "residual_intaglio_clearance_min_mm": _clean_zero(float(res_clr_min)),
        "residual_intaglio_clearance_max_mm": _clean_zero(float(res_clr_max)),
        "required_min_wall_mm": _clean_zero(float(req_min_wall)),
        "status": status,
        "passed": passed,
        "failure_reasons": reasons_t,
    }


@dataclass(frozen=True)
class GuideSterilizationQC:
    """Self-verifying ``SE(3)``-invariant surgical guide sterilization & thermal-warpage QC (``draft_ai``)."""

    case_id: str
    site_id: str
    resin_profile: GuideResinThermalProfileSpec
    cycle: SterilizationCycleSpec
    geometry: GuideSterilizationGeometrySpec
    thresholds: GuideSterilizationThresholds
    n_sleeves: int
    max_arch_span_mm: float
    max_arch_span_drift_mm: float
    sleeve_bore_drift_mm: float
    residual_intaglio_clearance_min_mm: float
    residual_intaglio_clearance_max_mm: float
    required_min_wall_mm: float
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        _validate_qc_obj(self)

    def validate(self) -> None:
        _validate_qc_obj(self)


_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideSterilizationQC))


def _validate_qc_obj(obj: Any) -> Dict[str, Any]:
    """Module-private monkeypatch-proof validator that fully recomputes all metrics from persisted specs."""
    raw = _check_dataclass_dict(obj, _QC_FIELDS, label="qc", expected_type=GuideSterilizationQC)

    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GuideSterilizationQCError("evidence_tier must be 'ESTIMATED'")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GuideSterilizationQCError("review_mode must be 'draft_ai'")
    if type(raw["requires_doctor_confirmation"]) is not bool or raw["requires_doctor_confirmation"] is not True:
        raise GuideSterilizationQCError("requires_doctor_confirmation must be True")

    _check_clean_id(raw["case_id"], "case_id")
    sid = _check_clean_id(raw["site_id"], "site_id")

    raw_resin = _validate_resin_profile_obj(raw["resin_profile"])
    raw_cycle = _validate_cycle_obj(raw["cycle"])
    raw_geom = _validate_geometry_obj(raw["geometry"])
    raw_thr = _validate_thresholds_obj(raw["thresholds"])

    if sid != raw_geom["site_id"]:
        raise GuideSterilizationQCError("site_id contradicts geometry.site_id")

    n_sleeves = _strict_exact_int(raw["n_sleeves"], "n_sleeves", min_val=1, max_val=_MAX_SLEEVE_POINTS)
    max_span = _strict_exact_float(raw["max_arch_span_mm"], "max_arch_span_mm", min_val=0.0, max_val=None)
    max_drift = _strict_exact_float(
        raw["max_arch_span_drift_mm"], "max_arch_span_drift_mm", min_val=0.0, max_val=None
    )
    bore_drift = _strict_exact_float(
        raw["sleeve_bore_drift_mm"], "sleeve_bore_drift_mm", min_val=0.0, max_val=None
    )
    clr_min = _strict_exact_float(
        raw["residual_intaglio_clearance_min_mm"],
        "residual_intaglio_clearance_min_mm",
        min_val=None,
        max_val=None,
    )
    clr_max = _strict_exact_float(
        raw["residual_intaglio_clearance_max_mm"],
        "residual_intaglio_clearance_max_mm",
        min_val=None,
        max_val=None,
    )
    req_wall = _strict_exact_float(
        raw["required_min_wall_mm"], "required_min_wall_mm", min_val=0.0, max_val=None
    )
    if type(raw["passed"]) is not bool:
        raise GuideSterilizationQCError("passed must be exact bool")
    if type(raw["status"]) is not str or raw["status"] not in ("PASS", "FAIL"):
        raise GuideSterilizationQCError("status must be exact str in {'PASS', 'FAIL'}")
    reasons = _check_failure_reasons(raw["failure_reasons"], field_name="failure_reasons")

    expected = _compute_metrics_and_verdict(raw_resin, raw_cycle, raw_geom, raw_thr)
    if n_sleeves != expected["n_sleeves"]:
        raise GuideSterilizationQCError("n_sleeves contradicts geometry.sleeve_points_lps")

    for field_name, actual_val in (
        ("max_arch_span_mm", max_span),
        ("max_arch_span_drift_mm", max_drift),
        ("sleeve_bore_drift_mm", bore_drift),
        ("residual_intaglio_clearance_min_mm", clr_min),
        ("residual_intaglio_clearance_max_mm", clr_max),
        ("required_min_wall_mm", req_wall),
    ):
        exp_val = float(expected[field_name])
        tol = _REVERIFY_REL_TOL * max(1.0, abs(exp_val))
        if abs(actual_val - exp_val) > tol:
            raise GuideSterilizationQCError(f"{field_name} contradicts persisted sterilization specs")

    if (
        reasons != expected["failure_reasons"]
        or raw["passed"] is not expected["passed"]
        or raw["status"] != expected["status"]
    ):
        raise GuideSterilizationQCError("status/passed/failure_reasons contradict persisted sterilization specs")
    return raw


# ---------------------------------------------------------------------------
# Public Evaluator
# ---------------------------------------------------------------------------

def evaluate_guide_sterilization_qc(
    resin_profile: GuideResinThermalProfileSpec,
    cycle: SterilizationCycleSpec,
    geometry: GuideSterilizationGeometrySpec,
    *,
    thresholds: GuideSterilizationThresholds,
    case_id: str = "STR-46",
) -> GuideSterilizationQC:
    """Evaluate surgical guide sterilization protocol compatibility & anisotropic thermal-warpage budget."""
    raw_resin = _validate_resin_profile_obj(resin_profile)
    raw_cycle = _validate_cycle_obj(cycle)
    raw_geom = _validate_geometry_obj(geometry)
    raw_thr = _validate_thresholds_obj(thresholds)
    clean_case_id = _check_clean_id(case_id, "case_id")

    computed = _compute_metrics_and_verdict(raw_resin, raw_cycle, raw_geom, raw_thr)
    return GuideSterilizationQC(
        case_id=clean_case_id,
        site_id=raw_geom["site_id"],
        resin_profile=resin_profile,
        cycle=cycle,
        geometry=geometry,
        thresholds=thresholds,
        n_sleeves=int(computed["n_sleeves"]),
        max_arch_span_mm=float(computed["max_arch_span_mm"]),
        max_arch_span_drift_mm=float(computed["max_arch_span_drift_mm"]),
        sleeve_bore_drift_mm=float(computed["sleeve_bore_drift_mm"]),
        residual_intaglio_clearance_min_mm=float(computed["residual_intaglio_clearance_min_mm"]),
        residual_intaglio_clearance_max_mm=float(computed["residual_intaglio_clearance_max_mm"]),
        required_min_wall_mm=float(computed["required_min_wall_mm"]),
        status=str(computed["status"]),
        passed=bool(computed["passed"]),
        failure_reasons=tuple(computed["failure_reasons"]),
    )
