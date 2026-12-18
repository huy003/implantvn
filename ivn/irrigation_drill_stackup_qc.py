"""V2-152: SE(3) 1000 mm-invariant surgical guide irrigation vent & guided-drill axial stack-up QC.

Implements BSP-M6-11 thermal-protection irrigation window alignment & worst-case cumulative guided-drill
axial depth overshoot / angular-play kinematic QC:
- Estimated opening from a declared clear radial span and vent geometry between sleeve exit and crest
  (unblocked ``effective_vent_height_mm``, ``effective_vent_open_area_mm2``, cylindrical
  ``effective_vent_arc_deg``, signed ``vent_to_sleeve_exit_alignment_mm`` &
  ``vent_axial_offset_from_crest_mm``, remaining sleeve/guide collar wall check).
- Exact guided-bur angular play ``theta_play = atan2(2 * sleeve_radial_play_mm, guided_sleeve_height_mm)``,
  total drill reach (larger of planned reach including bevel and physical stop-to-tip minus key),
  apical lateral tip play, and stable half-angle axial shortening ``2 * L_reach * sin^2(theta_play / 2)``.
- Exact worst-case linear & RSS cumulative axial depth overshoot stack-up verified against
  ``planned_apical_vital_clearance_mm`` to catch nominal-safe clearances defeated by tolerance stack-up.
- No clinical or vendor defaults. Canonical ``ivn.phi_f06_guard`` plus local F06 checks.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import math
import re
import unicodedata
from typing import Any, Callable, Dict, Final, FrozenSet, List, Optional, Tuple

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError as _PhiF06GuardError,
    validate_clean_identifier as _guard_clean_identifier,
    validate_closed_failure_reasons as _guard_closed_failure_reasons,
    validate_strict_dataclass_dict as _guard_strict_dataclass_dict,
)

__all__ = [
    "IrrigationDrillStackupError",
    "IRRIGATION_STACKUP_FAILURE_REASONS",
    "IRRIGATION_STACKUP_FAILURE_REASON_SET",
    "SleeveIrrigationVentSpec",
    "DrillStackupToleranceSpec",
    "IrrigationStackupThresholds",
    "IrrigationDrillStackupQC",
    "evaluate_irrigation_drill_stackup_qc",
]

IRRIGATION_STACKUP_FAILURE_REASONS: Tuple[str, ...] = (
    "IRRIGATION_VENT_MISSING",
    "IRRIGATION_VENT_TOO_SMALL",
    "IRRIGATION_VENT_MISALIGNED_FROM_CREST",
    "SLEEVE_WALL_WEAKENED_BY_VENT",
    "DRILL_STOP_PLAN_MISMATCH",
    "CUMULATIVE_OVERSHOOT_EXCEEDED",
    "WORST_CASE_VITAL_CLEARANCE_VIOLATION",
    "DRILL_ANGULAR_PLAY_EXCEEDED",
    "APICAL_LATERAL_PLAY_EXCEEDED",
)
IRRIGATION_STACKUP_FAILURE_REASON_SET: FrozenSet[str] = frozenset(IRRIGATION_STACKUP_FAILURE_REASONS)

_MAX_COORD_MM = 1.0e6
_MAX_GEOM_MM = 1.0e4
_MIN_SLEEVE_LEN_MM = 1.0e-3
_METRIC_VERIFY_TOL = 1.0e-12

# Concrete NumPy types only. In particular timedelta64 is an np.integer subclass.
_REAL_SCALAR_TYPES = (int, float) + tuple(dict.fromkeys(
    np.dtype(code).type for code in np.typecodes["AllInteger"] + np.typecodes["Float"]
    if np.dtype(code).kind in "iuf"
))
_GLUED_F06: Final = re.compile(r"sitehu|d[1-5]bone")
_COMPOUND_F06: Final = re.compile(
    r"(?-i:(?<![A-Za-z])(?!(?:[cknpt]|arc)hu(?![a-z]))[a-z]{2,}(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))"
)
_DICOM_TAG: Final = re.compile(
    r"(?:0x)?(?:00(?:02|08|10|12|16|18|20|28|32|38|40|42)|3006)[\W_]*(?:0x)?[0-9a-f]{4}",
    re.IGNORECASE,
)


class IrrigationDrillStackupError(ValueError):
    """Fail-closed validation or kinematic error in irrigation vent & drill stack-up QC."""


def _boundary_tol(threshold: float) -> float:
    """Scale-aware roundoff slack applied symmetrically to every threshold comparison."""
    return 1.0e-12 * max(1.0, abs(threshold))


# Absolute slack of the physical upper bound on the remaining collar wall.
_WALL_REMAINING_BOUND_SLACK_MM = 1.0e-9


def _wall_remaining_upper_bound_mm(
    sleeve_inner_radius_mm: float, sleeve_outer_radius_mm: float, sleeve_length_mm: float
) -> float:
    """Largest physically possible remaining wall around the vent.

    ``sleeve_wall_remaining_mm`` is the sleeve/guide *collar* wall left around
    the vent: it may be the radial wall (outer - inner) or an axial collar
    ligament. A collar cannot retain more material than the sleeve body
    itself, so the claim is bounded by the larger of the radial wall and the
    sleeve length. Anything above is an impossible caller claim.
    """
    return max(sleeve_outer_radius_mm - sleeve_inner_radius_mm, sleeve_length_mm)


def _reject_glued_f06(
    value: str, *, _normalize=unicodedata.normalize, _compound=_COMPOUND_F06.search,
    _dicom=_DICOM_TAG.search, _glued=_GLUED_F06.search,
) -> None:
    """Bind the same local checks for identifier intake and diagnostics export."""
    normalized = _normalize("NFKC", value)
    # Preserve word boundaries and case for Vietnamese labels and ARCH-U1.
    # Only the original unambiguous markers can safely ignore all separators.
    if (_compound(normalized) or _dicom(normalized)
            or _glued("".join(c for c in normalized.casefold() if c.isalnum()))):
        raise IrrigationDrillStackupError("Forbidden identifier")


def _clean_id(
    value: Any, field_name: str, *, max_len: int = 128, _reject=_reject_glued_f06,
) -> str:
    try:
        clean = _guard_clean_identifier(value, field_name=field_name, max_len=max_len)
        _reject(clean)
        return clean
    except _PhiF06GuardError as exc:
        raise IrrigationDrillStackupError(str(exc)) from None


def _strict_real(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if value is None or isinstance(value, (bool, np.bool_)):
        raise IrrigationDrillStackupError(f"{name}: expected finite real number (not bool)")
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise IrrigationDrillStackupError(f"{name}: expected scalar finite real number")
        value = value.item()
    if not any(type(value) is cls for cls in _REAL_SCALAR_TYPES):
        raise IrrigationDrillStackupError(f"{name}: expected built-in int/float or NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise IrrigationDrillStackupError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > max_abs:
        raise IrrigationDrillStackupError(f"{name}: must be finite and within safe magnitude bound")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise IrrigationDrillStackupError(f"{name}: out of valid domain")
    return 0.0 if out == 0.0 else out


def _strict_exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value) or abs(value) > max_abs:
        raise IrrigationDrillStackupError(f"{name}: expected finite exact float within bound")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise IrrigationDrillStackupError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _extract_3_items(raw: Any, name: str) -> Tuple[Any, Any, Any]:
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise IrrigationDrillStackupError(f"{name}: expected 1D length-3 numeric array (not bool)")
        if raw.dtype == object:
            return (raw[0], raw[1], raw[2])
        if raw.dtype.kind in "iuf":
            items = raw.tolist()
            return (items[0], items[1], items[2])
        raise IrrigationDrillStackupError(f"{name}: expected real numeric array")
    if type(raw) not in (tuple, list):
        raise IrrigationDrillStackupError(f"{name}: expected exact tuple, list, or 1D numpy ndarray of 3 reals")
    if len(raw) != 3:
        raise IrrigationDrillStackupError(f"{name}: expected exactly 3 real values")
    return (raw[0], raw[1], raw[2])


def _strict_point3(raw: Any, name: str) -> Tuple[float, float, float]:
    a, b, c = _extract_3_items(raw, name)
    return (
        _strict_real(a, f"{name}[0]", max_abs=_MAX_COORD_MM),
        _strict_real(b, f"{name}[1]", max_abs=_MAX_COORD_MM),
        _strict_real(c, f"{name}[2]", max_abs=_MAX_COORD_MM),
    )


def _verify_point3_tuple(raw: Any, name: str) -> Tuple[float, float, float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise IrrigationDrillStackupError(f"{name}: expected 3-tuple of exact floats")
    return (
        _strict_exact_float(raw[0], f"{name}[0]", max_abs=_MAX_COORD_MM),
        _strict_exact_float(raw[1], f"{name}[1]", max_abs=_MAX_COORD_MM),
        _strict_exact_float(raw[2], f"{name}[2]", max_abs=_MAX_COORD_MM),
    )


def _scaled_norm3(vec: Tuple[float, float, float]) -> float:
    """Scale-safe Euclidean 3-norm immune to 1e200 overflow and 1e-320 subnormal underflow."""
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise IrrigationDrillStackupError("Non-finite 3D vector in norm calculation")
    m = max(abs(x), abs(y), abs(z))
    if m == 0.0:
        return 0.0
    sx, sy, sz = x / m, y / m, z / m
    root = math.sqrt(sx * sx + sy * sy + sz * sz)
    out = m * root
    if not math.isfinite(out):
        raise IrrigationDrillStackupError("3D Euclidean norm overflowed float64")
    return out


def _scaled_unit_vec3(vec: Tuple[float, float, float], name: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-320 subnormal underflow."""
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise IrrigationDrillStackupError(f"{name}: non-finite 3D direction vector")
    m = max(abs(x), abs(y), abs(z))
    if m == 0.0:
        raise IrrigationDrillStackupError(f"{name}: degenerate zero 3D direction vector")
    sx, sy, sz = x / m, y / m, z / m
    nrm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(nrm) or nrm <= 0.0:
        raise IrrigationDrillStackupError(f"{name}: degenerate 3D direction vector")
    ux, uy, uz = sx / nrm, sy / nrm, sz / nrm
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise IrrigationDrillStackupError(f"{name}: non-finite unit vector")
    return (0.0 if ux == 0.0 else ux, 0.0 if uy == 0.0 else uy, 0.0 if uz == 0.0 else uz)


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise IrrigationDrillStackupError("3D point subtraction overflowed float64")
    return (dx, dy, dz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not math.isfinite(val):
        raise IrrigationDrillStackupError("3D dot product overflowed float64")
    return 0.0 if val == 0.0 else val


def _radial_distance(delta: Tuple[float, float, float], axis: Tuple[float, float, float]) -> float:
    axial = _dot3(delta, axis)
    return math.hypot(*(d - axial * u for d, u in zip(delta, axis)))


@dataclass(frozen=True)
class SleeveIrrigationVentSpec:
    """Window width is arc length on the outer cylinder.

    vent_clear_radial_span_mm is the verified unobstructed radial cut length
    centered at the vent, over its entire width and height. It must bridge
    the outer wall to the lumen without crossing the axis. The center must
    lie in the wall or within one wall thickness outside the outer surface.
    Unknown path evidence cannot establish QC.
    """

    site_id: str
    sleeve_coronal_lps: Tuple[float, float, float]
    sleeve_apical_lps: Tuple[float, float, float]
    bone_crest_entry_lps: Tuple[float, float, float]
    sleeve_inner_radius_mm: float
    sleeve_outer_radius_mm: float
    has_irrigation_vent: bool
    vent_center_lps: Optional[Tuple[float, float, float]]
    vent_width_mm: float
    vent_height_mm: float
    sleeve_wall_remaining_mm: float
    vent_clear_radial_span_mm: Optional[float]

    def __post_init__(self) -> None:
        if type(self) is not SleeveIrrigationVentSpec:
            raise IrrigationDrillStackupError("SleeveIrrigationVentSpec subclasses are forbidden")
        cid = _clean_id(self.site_id, "site_id")
        p_cor = _strict_point3(self.sleeve_coronal_lps, "sleeve_coronal_lps")
        p_api = _strict_point3(self.sleeve_apical_lps, "sleeve_apical_lps")
        p_crest = _strict_point3(self.bone_crest_entry_lps, "bone_crest_entry_lps")
        r_in = _strict_real(
            self.sleeve_inner_radius_mm, "sleeve_inner_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM
        )
        r_out = _strict_real(
            self.sleeve_outer_radius_mm, "sleeve_outer_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM
        )
        if r_out <= r_in:
            raise IrrigationDrillStackupError("sleeve_outer_radius_mm must be strictly greater than sleeve_inner_radius_mm")
        if type(self.has_irrigation_vent) is not bool:
            raise IrrigationDrillStackupError("has_irrigation_vent must be exact bool")
        v_ctr: Optional[Tuple[float, float, float]]
        if self.vent_center_lps is None:
            if self.has_irrigation_vent:
                raise IrrigationDrillStackupError("vent_center_lps is required when has_irrigation_vent is True")
            v_ctr = None
        else:
            v_ctr = _strict_point3(self.vent_center_lps, "vent_center_lps")
        v_w = _strict_real(self.vent_width_mm, "vent_width_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
        v_h = _strict_real(self.vent_height_mm, "vent_height_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
        w_rem = _strict_real(
            self.sleeve_wall_remaining_mm,
            "sleeve_wall_remaining_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )

        span = self.vent_clear_radial_span_mm
        if span is not None:
            span = _strict_real(span, "vent_clear_radial_span_mm", allow_negative=False, max_abs=_MAX_GEOM_MM)
        object.__setattr__(self, "vent_clear_radial_span_mm", span)
        object.__setattr__(self, "site_id", cid)
        object.__setattr__(self, "sleeve_coronal_lps", p_cor)
        object.__setattr__(self, "sleeve_apical_lps", p_api)
        object.__setattr__(self, "bone_crest_entry_lps", p_crest)
        object.__setattr__(self, "sleeve_inner_radius_mm", r_in)
        object.__setattr__(self, "sleeve_outer_radius_mm", r_out)
        object.__setattr__(self, "vent_center_lps", v_ctr)
        object.__setattr__(self, "vent_width_mm", v_w)
        object.__setattr__(self, "vent_height_mm", v_h)
        object.__setattr__(self, "sleeve_wall_remaining_mm", w_rem)
        SleeveIrrigationVentSpec.validate(self)

    def validate(self) -> None:
        try:
            _guard_strict_dataclass_dict(self, _VENT_SPEC_FIELDS, label="SleeveIrrigationVentSpec", expected_type=SleeveIrrigationVentSpec)
        except _PhiF06GuardError as exc:
            raise IrrigationDrillStackupError(str(exc)) from None
        _clean_id(self.site_id, "site_id")
        p_cor = _verify_point3_tuple(self.sleeve_coronal_lps, "sleeve_coronal_lps")
        p_api = _verify_point3_tuple(self.sleeve_apical_lps, "sleeve_apical_lps")
        p_crest = _verify_point3_tuple(self.bone_crest_entry_lps, "bone_crest_entry_lps")
        r_in = _strict_exact_float(
            self.sleeve_inner_radius_mm, "sleeve_inner_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM
        )
        r_out = _strict_exact_float(
            self.sleeve_outer_radius_mm, "sleeve_outer_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM
        )
        if r_out <= r_in:
            raise IrrigationDrillStackupError("sleeve_outer_radius_mm must be > sleeve_inner_radius_mm")
        if type(self.has_irrigation_vent) is not bool:
            raise IrrigationDrillStackupError("has_irrigation_vent must be exact bool")
        if self.vent_center_lps is None:
            if self.has_irrigation_vent:
                raise IrrigationDrillStackupError("vent_center_lps is required when has_irrigation_vent is True")
        else:
            _verify_point3_tuple(self.vent_center_lps, "vent_center_lps")
        _strict_exact_float(self.vent_width_mm, "vent_width_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
        _strict_exact_float(self.vent_height_mm, "vent_height_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
        _strict_exact_float(
            self.sleeve_wall_remaining_mm, "sleeve_wall_remaining_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM
        )
        if self.vent_clear_radial_span_mm is None:
            if self.has_irrigation_vent:
                raise IrrigationDrillStackupError("Unknown radial irrigation path")
        else:
            _strict_exact_float(
                self.vent_clear_radial_span_mm, "vent_clear_radial_span_mm",
                allow_negative=False, max_abs=_MAX_GEOM_MM,
            )
        sleeve_vec = _sub3(p_api, p_cor)
        sleeve_len = _scaled_norm3(sleeve_vec)
        if sleeve_len < _MIN_SLEEVE_LEN_MM:
            raise IrrigationDrillStackupError("sleeve_coronal_lps and sleeve_apical_lps are degenerate")
        if self.sleeve_wall_remaining_mm > (
            _wall_remaining_upper_bound_mm(r_in, r_out, sleeve_len) + _WALL_REMAINING_BOUND_SLACK_MM
        ):
            raise IrrigationDrillStackupError("sleeve_wall_remaining_mm exceeds the physical sleeve/collar wall")
        u_drill = _scaled_unit_vec3(sleeve_vec, "sleeve_axis")
        crest_delta = _sub3(p_crest, p_api)
        if _radial_distance(crest_delta, u_drill) > 1.0e-9:
            raise IrrigationDrillStackupError("bone_crest_entry_lps must lie on the sleeve axis")
        if _dot3(crest_delta, u_drill) < 0.0:
            raise IrrigationDrillStackupError("bone_crest_entry_lps must lie at or apical to sleeve_apical_lps")


_VENT_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveIrrigationVentSpec))


@dataclass(frozen=True)
class DrillStackupToleranceSpec:
    """Nominal stop-to-tip includes key, coronal-to-crest distance, depth and bevel.

    The planned osteotomy depth excludes the bevel. The key height is measured
    above the coronal face of the sleeve and is zero for a keyless setup.
    """

    planned_osteotomy_depth_mm: float
    drill_stop_to_tip_mm: float
    drill_key_height_mm: float
    drill_tip_bevel_mm: float
    guide_seating_axial_tol_mm: float
    sleeve_bonding_axial_tol_mm: float
    key_and_stop_machining_tol_mm: float
    sleeve_radial_play_mm: float
    guided_sleeve_height_mm: float
    planned_apical_vital_clearance_mm: float

    def __post_init__(self) -> None:
        if type(self) is not DrillStackupToleranceSpec:
            raise IrrigationDrillStackupError("DrillStackupToleranceSpec subclasses are forbidden")
        depth = _strict_real(
            self.planned_osteotomy_depth_mm,
            "planned_osteotomy_depth_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_GEOM_MM,
        )
        for name in ("drill_stop_to_tip_mm", "drill_key_height_mm"):
            value = _strict_real(getattr(self, name), name, allow_negative=False, max_abs=_MAX_GEOM_MM)
            object.__setattr__(self, name, value)
        bevel = _strict_real(
            self.drill_tip_bevel_mm, "drill_tip_bevel_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM
        )
        seating = _strict_real(
            self.guide_seating_axial_tol_mm,
            "guide_seating_axial_tol_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        bonding = _strict_real(
            self.sleeve_bonding_axial_tol_mm,
            "sleeve_bonding_axial_tol_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        stop_tol = _strict_real(
            self.key_and_stop_machining_tol_mm,
            "key_and_stop_machining_tol_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        r_play = _strict_real(
            self.sleeve_radial_play_mm, "sleeve_radial_play_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM
        )
        g_h = _strict_real(
            self.guided_sleeve_height_mm,
            "guided_sleeve_height_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_GEOM_MM,
        )
        vital_c = _strict_real(
            self.planned_apical_vital_clearance_mm,
            "planned_apical_vital_clearance_mm",
            allow_negative=True,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        object.__setattr__(self, "planned_osteotomy_depth_mm", depth)
        object.__setattr__(self, "drill_tip_bevel_mm", bevel)
        object.__setattr__(self, "guide_seating_axial_tol_mm", seating)
        object.__setattr__(self, "sleeve_bonding_axial_tol_mm", bonding)
        object.__setattr__(self, "key_and_stop_machining_tol_mm", stop_tol)
        object.__setattr__(self, "sleeve_radial_play_mm", r_play)
        object.__setattr__(self, "guided_sleeve_height_mm", g_h)
        object.__setattr__(self, "planned_apical_vital_clearance_mm", vital_c)
        DrillStackupToleranceSpec.validate(self)

    def validate(self) -> None:
        try:
            _guard_strict_dataclass_dict(
                self, _STACKUP_SPEC_FIELDS, label="DrillStackupToleranceSpec", expected_type=DrillStackupToleranceSpec
            )
        except _PhiF06GuardError as exc:
            raise IrrigationDrillStackupError(str(exc)) from None
        _strict_exact_float(
            self.planned_osteotomy_depth_mm,
            "planned_osteotomy_depth_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_GEOM_MM,
        )
        for name in (
            "drill_stop_to_tip_mm",
            "drill_key_height_mm",
            "drill_tip_bevel_mm",
            "guide_seating_axial_tol_mm",
            "sleeve_bonding_axial_tol_mm",
            "key_and_stop_machining_tol_mm",
            "sleeve_radial_play_mm",
        ):
            _strict_exact_float(getattr(self, name), name, allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
        if self.drill_stop_to_tip_mm <= self.drill_key_height_mm:
            raise IrrigationDrillStackupError("Stop-to-tip length must exceed key height")
        _strict_exact_float(
            self.guided_sleeve_height_mm,
            "guided_sleeve_height_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_GEOM_MM,
        )
        _strict_exact_float(
            self.planned_apical_vital_clearance_mm,
            "planned_apical_vital_clearance_mm",
            allow_negative=True,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )


_STACKUP_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(DrillStackupToleranceSpec))


@dataclass(frozen=True)
class IrrigationStackupThresholds:
    """Explicit caller-supplied thermal irrigation & drill stack-up acceptance thresholds."""

    min_vent_height_mm: float
    min_vent_width_mm: float
    min_vent_open_area_mm2: float
    max_vent_axial_offset_from_crest_mm: float
    min_sleeve_wall_around_vent_mm: float
    min_worst_case_vital_clearance_mm: float
    max_cumulative_axial_overshoot_mm: float
    max_angular_play_deg: float
    max_apical_lateral_play_mm: float

    def __post_init__(self) -> None:
        if type(self) is not IrrigationStackupThresholds:
            raise IrrigationDrillStackupError("IrrigationStackupThresholds subclasses are forbidden")
        min_vh = _strict_real(self.min_vent_height_mm, "min_vent_height_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
        min_vw = _strict_real(self.min_vent_width_mm, "min_vent_width_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
        min_va = _strict_real(
            self.min_vent_open_area_mm2, "min_vent_open_area_mm2", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM * _MAX_GEOM_MM
        )
        max_vo = _strict_real(
            self.max_vent_axial_offset_from_crest_mm,
            "max_vent_axial_offset_from_crest_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        min_sw = _strict_real(
            self.min_sleeve_wall_around_vent_mm,
            "min_sleeve_wall_around_vent_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        min_vc = _strict_real(
            self.min_worst_case_vital_clearance_mm,
            "min_worst_case_vital_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        max_ov = _strict_real(
            self.max_cumulative_axial_overshoot_mm,
            "max_cumulative_axial_overshoot_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        max_ap = _strict_real(self.max_angular_play_deg, "max_angular_play_deg", allow_negative=False, allow_zero=True, max_abs=90.0)
        if max_ap >= 90.0:
            raise IrrigationDrillStackupError("max_angular_play_deg must be in [0, 90)")
        max_lp = _strict_real(
            self.max_apical_lateral_play_mm, "max_apical_lateral_play_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM
        )
        object.__setattr__(self, "min_vent_height_mm", min_vh)
        object.__setattr__(self, "min_vent_width_mm", min_vw)
        object.__setattr__(self, "min_vent_open_area_mm2", min_va)
        object.__setattr__(self, "max_vent_axial_offset_from_crest_mm", max_vo)
        object.__setattr__(self, "min_sleeve_wall_around_vent_mm", min_sw)
        object.__setattr__(self, "min_worst_case_vital_clearance_mm", min_vc)
        object.__setattr__(self, "max_cumulative_axial_overshoot_mm", max_ov)
        object.__setattr__(self, "max_angular_play_deg", max_ap)
        object.__setattr__(self, "max_apical_lateral_play_mm", max_lp)
        IrrigationStackupThresholds.validate(self)

    def validate(self) -> None:
        try:
            _guard_strict_dataclass_dict(
                self, _THRESHOLDS_FIELDS, label="IrrigationStackupThresholds", expected_type=IrrigationStackupThresholds
            )
        except _PhiF06GuardError as exc:
            raise IrrigationDrillStackupError(str(exc)) from None
        for name in (
            "min_vent_height_mm",
            "min_vent_width_mm",
            "max_vent_axial_offset_from_crest_mm",
            "min_sleeve_wall_around_vent_mm",
            "min_worst_case_vital_clearance_mm",
            "max_cumulative_axial_overshoot_mm",
            "max_apical_lateral_play_mm",
        ):
            _strict_exact_float(getattr(self, name), name, allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)
        _strict_exact_float(
            self.min_vent_open_area_mm2,
            "min_vent_open_area_mm2",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM * _MAX_GEOM_MM,
        )
        max_ap = _strict_exact_float(
            self.max_angular_play_deg, "max_angular_play_deg", allow_negative=False, allow_zero=True, max_abs=90.0
        )
        if max_ap >= 90.0:
            raise IrrigationDrillStackupError("max_angular_play_deg must be in [0, 90)")


_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(IrrigationStackupThresholds))


def _evaluate_failure_reasons(
    *,
    stop_mismatch: bool,
    has_vent: bool,
    raw_vent_height_mm: float,
    effective_vent_height_mm: float,
    effective_vent_width_mm: float,
    effective_vent_open_area_mm2: float,
    vent_axial_offset_from_crest_mm: Optional[float],
    sleeve_wall_remaining_mm: float,
    cumulative_axial_overshoot_linear_mm: float,
    worst_case_vital_clearance_mm: float,
    angular_play_deg: float,
    apical_lateral_play_mm: float,
    thresholds: IrrigationStackupThresholds,
    _tol: Callable[[float], float] = _boundary_tol,
) -> Tuple[str, ...]:
    """Use the import-bound geometry tolerance and exact scalar safety limits."""
    reasons: List[str] = []
    if not has_vent:
        reasons.append("IRRIGATION_VENT_MISSING")
    else:
        if (
            effective_vent_height_mm <= 0.0
            or effective_vent_width_mm <= 0.0
            or effective_vent_open_area_mm2 <= 0.0
            or effective_vent_height_mm < thresholds.min_vent_height_mm - _tol(thresholds.min_vent_height_mm)
            or effective_vent_width_mm < thresholds.min_vent_width_mm - _tol(thresholds.min_vent_width_mm)
            or effective_vent_open_area_mm2 < thresholds.min_vent_open_area_mm2 - _tol(thresholds.min_vent_open_area_mm2)
        ):
            reasons.append("IRRIGATION_VENT_TOO_SMALL")
        off_val = 0.0 if vent_axial_offset_from_crest_mm is None else abs(vent_axial_offset_from_crest_mm)
        if (
            off_val > thresholds.max_vent_axial_offset_from_crest_mm + _tol(thresholds.max_vent_axial_offset_from_crest_mm)
            or (raw_vent_height_mm > 0.0 and effective_vent_height_mm <= 1.0e-12)
        ):
            reasons.append("IRRIGATION_VENT_MISALIGNED_FROM_CREST")
        if sleeve_wall_remaining_mm < thresholds.min_sleeve_wall_around_vent_mm - _tol(thresholds.min_sleeve_wall_around_vent_mm):
            reasons.append("SLEEVE_WALL_WEAKENED_BY_VENT")

    if stop_mismatch:
        reasons.append("DRILL_STOP_PLAN_MISMATCH")
    if cumulative_axial_overshoot_linear_mm > (
        thresholds.max_cumulative_axial_overshoot_mm + _tol(thresholds.max_cumulative_axial_overshoot_mm)
    ):
        reasons.append("CUMULATIVE_OVERSHOOT_EXCEEDED")
    if worst_case_vital_clearance_mm < (
        thresholds.min_worst_case_vital_clearance_mm - _tol(thresholds.min_worst_case_vital_clearance_mm)
    ):
        reasons.append("WORST_CASE_VITAL_CLEARANCE_VIOLATION")
    if angular_play_deg > thresholds.max_angular_play_deg + _tol(thresholds.max_angular_play_deg):
        reasons.append("DRILL_ANGULAR_PLAY_EXCEEDED")
    if apical_lateral_play_mm > thresholds.max_apical_lateral_play_mm + _tol(thresholds.max_apical_lateral_play_mm):
        reasons.append("APICAL_LATERAL_PLAY_EXCEEDED")

    return tuple(reasons)


def _compute_irrigation_drill_stackup(
    vent_spec: SleeveIrrigationVentSpec,
    stackup_spec: DrillStackupToleranceSpec,
    thresholds: IrrigationStackupThresholds,
    *,
    _tol: Callable[[float], float] = _boundary_tol,
    _reasons: Callable[..., Tuple[str, ...]] = _evaluate_failure_reasons,
) -> Dict[str, Any]:
    """Deterministic SE(3) 1000 mm-invariant irrigation vent & drill stack-up engine."""
    p_cor = vent_spec.sleeve_coronal_lps
    p_api = vent_spec.sleeve_apical_lps
    p_crest = vent_spec.bone_crest_entry_lps

    # Recenter relative to p_api first so 1000 mm rigid translations cancel cleanly.
    sleeve_vec = _sub3(p_api, p_cor)
    sleeve_len = _scaled_norm3(sleeve_vec)
    u_drill = _scaled_unit_vec3(sleeve_vec, "sleeve_axis")

    if stackup_spec.guided_sleeve_height_mm > sleeve_len + _tol(sleeve_len):
        raise IrrigationDrillStackupError("Guided height exceeds physical sleeve length")
    if vent_spec.sleeve_wall_remaining_mm > (
        _wall_remaining_upper_bound_mm(vent_spec.sleeve_inner_radius_mm, vent_spec.sleeve_outer_radius_mm, sleeve_len)
        + _WALL_REMAINING_BOUND_SLACK_MM
    ):
        raise IrrigationDrillStackupError("sleeve_wall_remaining_mm exceeds the physical sleeve/collar wall")
    cor_to_crest = _dot3(_sub3(p_crest, p_cor), u_drill)
    api_to_crest_axial = _dot3(_sub3(p_crest, p_api), u_drill)

    if not vent_spec.has_irrigation_vent:
        eff_h = 0.0
        eff_w = 0.0
        eff_area = 0.0
        eff_arc = 0.0
        vent_to_exit: Optional[float] = None
        vent_off_crest: Optional[float] = None
    else:
        assert vent_spec.vent_center_lps is not None
        p_vent = vent_spec.vent_center_lps
        s_vent = _dot3(_sub3(p_vent, p_api), u_drill)
        vent_to_exit = 0.0 if s_vent == 0.0 else float(s_vent)
        off_crest = _dot3(_sub3(p_vent, p_crest), u_drill)
        vent_off_crest = 0.0 if off_crest == 0.0 else float(off_crest)

        # Clip the window to the exit-to-crest interval and the clear
        # radial channel to the two cylindrical wall surfaces.
        span = vent_spec.vent_clear_radial_span_mm
        if span is None:
            raise IrrigationDrillStackupError("Unknown radial irrigation path")
        rho = _radial_distance(_sub3(p_vent, p_api), u_drill)
        radius = vent_spec.sleeve_outer_radius_mm
        inner = vent_spec.sleeve_inner_radius_mm
        wall = radius - inner
        tol = _tol(radius)
        radial_start = rho - span / 2
        # A rigid translation rounds both endpoints before projection. Snap an
        # axis contact only within two coordinate ULPs, capped by geometry tolerance.
        coord_ulp = math.ulp(max(map(abs, p_cor + p_api + p_vent)))
        if abs(radial_start) <= min(tol, 2 * coord_ulp):
            radial_start = 0.0
        # A long span cannot establish connectivity from a remote center.
        # Allow an adjacent external cut, bounded by the actual wall thickness.
        connected = (
            rho > 0.0 and span > 0.0
            and inner - tol <= rho <= radius + wall + tol
            and 0.0 <= radial_start <= inner + tol
            and rho + span / 2 >= radius - tol
        )
        half_h = 0.5 * vent_spec.vent_height_mm
        unblocked_lo = max(0.0, s_vent - half_h)
        unblocked_hi = min(api_to_crest_axial, s_vent + half_h)
        eff_h = max(0.0, unblocked_hi - unblocked_lo) if connected else 0.0
        eff_w = min(vent_spec.vent_width_mm, math.tau * radius) if eff_h > 0.0 else 0.0
        eff_area = eff_w * eff_h
        if eff_h <= 0.0 or eff_w <= 0.0:
            eff_arc = 0.0
        else:
            eff_arc = min(360.0, math.degrees(eff_w / vent_spec.sleeve_outer_radius_mm))

    # Guided-drill angular play & apical lateral tip play kinematics
    theta_play_rad = math.atan2(2.0 * stackup_spec.sleeve_radial_play_mm, stackup_spec.guided_sleeve_height_mm)
    angular_play_deg = math.degrees(theta_play_rad)

    planned_reach = cor_to_crest + stackup_spec.planned_osteotomy_depth_mm + stackup_spec.drill_tip_bevel_mm
    actual_reach = stackup_spec.drill_stop_to_tip_mm - stackup_spec.drill_key_height_mm
    delta = actual_reach - planned_reach
    stop_mismatch = abs(delta) > _tol(planned_reach)
    # A short drill cannot earn a clearance credit. Count any excess once,
    # as a deterministic offset in both the linear and RSS estimates.
    excess = max(0.0, delta) if stop_mismatch else 0.0
    l_reach = planned_reach + excess
    lever_arm = max(0.0, l_reach - 0.5 * stackup_spec.guided_sleeve_height_mm)
    apical_lateral_play_mm = stackup_spec.sleeve_radial_play_mm + lever_arm * math.tan(theta_play_rad)
    # Stable half-angle identity: L * (1 - cos(theta)) == 2 * L * sin^2(theta / 2)
    sin_half = math.sin(0.5 * theta_play_rad)
    angular_axial_shortening_mm = 2.0 * l_reach * (sin_half * sin_half)

    # Worst-case linear & RSS cumulative axial overshoot stack-up
    overshoot_linear = (
        excess + stackup_spec.drill_tip_bevel_mm
        + stackup_spec.guide_seating_axial_tol_mm
        + stackup_spec.sleeve_bonding_axial_tol_mm
        + stackup_spec.key_and_stop_machining_tol_mm
    )
    overshoot_rss = excess + stackup_spec.drill_tip_bevel_mm + math.hypot(
        stackup_spec.guide_seating_axial_tol_mm,
        stackup_spec.sleeve_bonding_axial_tol_mm,
        stackup_spec.key_and_stop_machining_tol_mm,
    )
    worst_vital_clear = stackup_spec.planned_apical_vital_clearance_mm - overshoot_linear

    reasons_t = _reasons(
        _tol=_tol,
        stop_mismatch=stop_mismatch,
        has_vent=vent_spec.has_irrigation_vent,
        raw_vent_height_mm=vent_spec.vent_height_mm,
        effective_vent_height_mm=eff_h,
        effective_vent_width_mm=eff_w,
        effective_vent_open_area_mm2=eff_area,
        vent_axial_offset_from_crest_mm=vent_off_crest,
        sleeve_wall_remaining_mm=vent_spec.sleeve_wall_remaining_mm,
        cumulative_axial_overshoot_linear_mm=overshoot_linear,
        worst_case_vital_clearance_mm=worst_vital_clear,
        angular_play_deg=angular_play_deg,
        apical_lateral_play_mm=apical_lateral_play_mm,
        thresholds=thresholds,
    )
    passed = len(reasons_t) == 0

    def _clean_z(v: float) -> float:
        return 0.0 if v == 0.0 else float(v)

    return {
        "sleeve_length_mm": _clean_z(sleeve_len),
        "sleeve_exit_to_crest_axial_mm": _clean_z(api_to_crest_axial),
        "coronal_to_crest_mm": _clean_z(cor_to_crest),
        "total_drill_reach_mm": _clean_z(l_reach),
        "effective_vent_height_mm": _clean_z(eff_h),
        "effective_vent_width_mm": _clean_z(eff_w),
        "effective_vent_open_area_mm2": _clean_z(eff_area),
        "effective_vent_arc_deg": _clean_z(eff_arc),
        "vent_to_sleeve_exit_alignment_mm": vent_to_exit,
        "vent_axial_offset_from_crest_mm": vent_off_crest,
        "angular_play_deg": _clean_z(angular_play_deg),
        "angular_play_axial_shortening_mm": _clean_z(angular_axial_shortening_mm),
        "apical_lateral_play_mm": _clean_z(apical_lateral_play_mm),
        "cumulative_axial_overshoot_linear_mm": _clean_z(overshoot_linear),
        "cumulative_axial_overshoot_rss_mm": _clean_z(overshoot_rss),
        "worst_case_vital_clearance_mm": _clean_z(worst_vital_clear),
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "failure_reasons": reasons_t,
    }


@dataclass(frozen=True)
class IrrigationDrillStackupQC:
    """Self-verifying SE(3) 1000 mm-invariant irrigation vent & drill stack-up QC result."""

    case_id: str
    vent_spec: SleeveIrrigationVentSpec
    stackup_spec: DrillStackupToleranceSpec
    thresholds: IrrigationStackupThresholds
    sleeve_length_mm: float
    sleeve_exit_to_crest_axial_mm: float
    coronal_to_crest_mm: float
    total_drill_reach_mm: float
    effective_vent_height_mm: float
    effective_vent_width_mm: float
    effective_vent_open_area_mm2: float
    effective_vent_arc_deg: float
    vent_to_sleeve_exit_alignment_mm: Optional[float]
    vent_axial_offset_from_crest_mm: Optional[float]
    angular_play_deg: float
    angular_play_axial_shortening_mm: float
    apical_lateral_play_mm: float
    cumulative_axial_overshoot_linear_mm: float
    cumulative_axial_overshoot_rss_mm: float
    worst_case_vital_clearance_mm: float
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        IrrigationDrillStackupQC.validate(self)

    def validate(self) -> None:
        """Fail-closed non-polymorphic structural & full analytical self-verification."""
        try:
            _guard_strict_dataclass_dict(
                self, _QC_FIELDS, label="IrrigationDrillStackupQC", expected_type=IrrigationDrillStackupQC
            )
        except _PhiF06GuardError as exc:
            raise IrrigationDrillStackupError(str(exc)) from None

        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise IrrigationDrillStackupError("evidence_tier must be 'ESTIMATED'")
        if type(self.review_mode) is not str or self.review_mode != "draft_ai":
            raise IrrigationDrillStackupError("review_mode must be 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise IrrigationDrillStackupError("requires_doctor_confirmation must be True")

        _clean_id(self.case_id, "case_id")

        if type(self.vent_spec) is not SleeveIrrigationVentSpec:
            raise IrrigationDrillStackupError("vent_spec must be exact SleeveIrrigationVentSpec")
        SleeveIrrigationVentSpec.validate(self.vent_spec)

        if type(self.stackup_spec) is not DrillStackupToleranceSpec:
            raise IrrigationDrillStackupError("stackup_spec must be exact DrillStackupToleranceSpec")
        DrillStackupToleranceSpec.validate(self.stackup_spec)

        if type(self.thresholds) is not IrrigationStackupThresholds:
            raise IrrigationDrillStackupError("thresholds must be exact IrrigationStackupThresholds")
        IrrigationStackupThresholds.validate(self.thresholds)

        try:
            _guard_closed_failure_reasons(
                self.failure_reasons, IRRIGATION_STACKUP_FAILURE_REASON_SET, field_name="failure_reasons"
            )
        except _PhiF06GuardError as exc:
            raise IrrigationDrillStackupError(str(exc)) from None

        if type(self.passed) is not bool:
            raise IrrigationDrillStackupError("passed must be exact bool")
        if type(self.status) is not str or self.status not in ("PASS", "FAIL"):
            raise IrrigationDrillStackupError("status must be exact 'PASS' or 'FAIL'")

        exp = _compute_irrigation_drill_stackup(self.vent_spec, self.stackup_spec, self.thresholds)

        got_metrics: Dict[str, Any] = {}
        for fname in (
            "sleeve_length_mm",
            "sleeve_exit_to_crest_axial_mm",
            "coronal_to_crest_mm",
            "total_drill_reach_mm",
            "effective_vent_height_mm",
            "effective_vent_width_mm",
            "effective_vent_open_area_mm2",
            "effective_vent_arc_deg",
            "angular_play_deg",
            "angular_play_axial_shortening_mm",
            "apical_lateral_play_mm",
            "cumulative_axial_overshoot_linear_mm",
            "cumulative_axial_overshoot_rss_mm",
            "worst_case_vital_clearance_mm",
        ):
            ev = float(exp[fname])
            gv = _strict_exact_float(getattr(self, fname), fname, max_abs=_MAX_COORD_MM * _MAX_COORD_MM)
            if abs(gv - ev) > _METRIC_VERIFY_TOL * max(1.0, abs(ev)):
                raise IrrigationDrillStackupError(f"{fname} contradicts persisted specs")
            got_metrics[fname] = gv

        for opt_name in ("vent_to_sleeve_exit_alignment_mm", "vent_axial_offset_from_crest_mm"):
            ev_opt = exp[opt_name]
            gv_opt = getattr(self, opt_name)
            if ev_opt is None:
                if gv_opt is not None:
                    raise IrrigationDrillStackupError(f"{opt_name} must be None when irrigation vent is absent")
                got_metrics[opt_name] = None
            else:
                gv_f = _strict_exact_float(gv_opt, opt_name, max_abs=_MAX_COORD_MM)
                if abs(gv_f - float(ev_opt)) > _METRIC_VERIFY_TOL * max(1.0, abs(float(ev_opt))):
                    raise IrrigationDrillStackupError(f"{opt_name} contradicts persisted specs")
                got_metrics[opt_name] = gv_f

        stored_reasons = _evaluate_failure_reasons(
            stop_mismatch="DRILL_STOP_PLAN_MISMATCH" in exp["failure_reasons"],
            has_vent=self.vent_spec.has_irrigation_vent,
            raw_vent_height_mm=self.vent_spec.vent_height_mm,
            effective_vent_height_mm=got_metrics["effective_vent_height_mm"],
            effective_vent_width_mm=got_metrics["effective_vent_width_mm"],
            effective_vent_open_area_mm2=got_metrics["effective_vent_open_area_mm2"],
            vent_axial_offset_from_crest_mm=got_metrics["vent_axial_offset_from_crest_mm"],
            sleeve_wall_remaining_mm=self.vent_spec.sleeve_wall_remaining_mm,
            cumulative_axial_overshoot_linear_mm=got_metrics["cumulative_axial_overshoot_linear_mm"],
            worst_case_vital_clearance_mm=got_metrics["worst_case_vital_clearance_mm"],
            angular_play_deg=got_metrics["angular_play_deg"],
            apical_lateral_play_mm=got_metrics["apical_lateral_play_mm"],
            thresholds=self.thresholds,
        )
        if stored_reasons != exp["failure_reasons"]:
            raise IrrigationDrillStackupError("Stored scalar metrics contradict failure_reasons across threshold boundary")

        if self.status != exp["status"] or self.passed is not exp["passed"] or self.failure_reasons != exp["failure_reasons"]:
            raise IrrigationDrillStackupError("IrrigationDrillStackupQC verdict contradicts recomputed metrics")


_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(IrrigationDrillStackupQC))


def evaluate_irrigation_drill_stackup_qc(
    vent_spec: SleeveIrrigationVentSpec,
    stackup_spec: DrillStackupToleranceSpec,
    *,
    thresholds: IrrigationStackupThresholds,
    case_id: str = "IRR-46",
) -> IrrigationDrillStackupQC:
    """Evaluate SE(3) 1000 mm-invariant irrigation window alignment & guided-drill axial stack-up QC."""
    clean_case_id = _clean_id(case_id, "case_id")

    if type(vent_spec) is not SleeveIrrigationVentSpec:
        raise IrrigationDrillStackupError("vent_spec must be exact SleeveIrrigationVentSpec")
    SleeveIrrigationVentSpec.validate(vent_spec)

    if type(stackup_spec) is not DrillStackupToleranceSpec:
        raise IrrigationDrillStackupError("stackup_spec must be exact DrillStackupToleranceSpec")
    DrillStackupToleranceSpec.validate(stackup_spec)

    if type(thresholds) is not IrrigationStackupThresholds:
        raise IrrigationDrillStackupError("thresholds must be exact IrrigationStackupThresholds")
    IrrigationStackupThresholds.validate(thresholds)

    res = _compute_irrigation_drill_stackup(vent_spec, stackup_spec, thresholds)
    return IrrigationDrillStackupQC(
        case_id=clean_case_id,
        vent_spec=vent_spec,
        stackup_spec=stackup_spec,
        thresholds=thresholds,
        sleeve_length_mm=res["sleeve_length_mm"],
        sleeve_exit_to_crest_axial_mm=res["sleeve_exit_to_crest_axial_mm"],
        coronal_to_crest_mm=res["coronal_to_crest_mm"],
        total_drill_reach_mm=res["total_drill_reach_mm"],
        effective_vent_height_mm=res["effective_vent_height_mm"],
        effective_vent_width_mm=res["effective_vent_width_mm"],
        effective_vent_open_area_mm2=res["effective_vent_open_area_mm2"],
        effective_vent_arc_deg=res["effective_vent_arc_deg"],
        vent_to_sleeve_exit_alignment_mm=res["vent_to_sleeve_exit_alignment_mm"],
        vent_axial_offset_from_crest_mm=res["vent_axial_offset_from_crest_mm"],
        angular_play_deg=res["angular_play_deg"],
        angular_play_axial_shortening_mm=res["angular_play_axial_shortening_mm"],
        apical_lateral_play_mm=res["apical_lateral_play_mm"],
        cumulative_axial_overshoot_linear_mm=res["cumulative_axial_overshoot_linear_mm"],
        cumulative_axial_overshoot_rss_mm=res["cumulative_axial_overshoot_rss_mm"],
        worst_case_vital_clearance_mm=res["worst_case_vital_clearance_mm"],
        status=res["status"],
        passed=res["passed"],
        failure_reasons=res["failure_reasons"],
    )
