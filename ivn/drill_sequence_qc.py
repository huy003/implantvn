"""V2-112: Guided osteotomy step-up diameter progression, irrigation & step-energy QC.

Research-only geometric and kinematic verification engine (``BSP-M6-05`` / ``BSP-M9-01``).

Design invariants:
- Pure Python stdlib + canonical ``ivn.phi_f06_guard`` (Python 3.9+ AST clean).
- Zero hardcoded clinical thresholds: every diameter-jump, underprep/overprep, sleeve
  clearance/play, irrigation clearance, RPM, and overdrill limit is supplied explicitly
  by the caller/kit catalog.
- Strictly geometric & kinematic (NEVER assumes calibrated HU, CBCT gray-value density,
  or Misch / Lekholm-Zarb bone classes; enforces F06 via ``ivn.phi_f06_guard``).
- Exact rational (``fractions.Fraction`` via shortest decimal round-trip) boundary checks
  so exact threshold equalities never flip due to IEEE-754 ``1e-16`` roundoff and 1-ULP
  exceedances always fail closed.
- Fail closed on non-finite values, ``bool`` / ``EvilInt`` / ``EvilFloat`` / ``EvilStr``,
  overflow magnitudes (``1e200``, ``10**400``), invalid container types, forged/subclassed
  dataclasses, and PHI / DICOM PS3.15 / F06 leaks with zero input echo.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
from fractions import Fraction
import math
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "DrillSequenceQCError",
    "PhiF06GuardError",
    "OSTEOTOMY_SEQUENCE_FAILURE_REASONS",
    "OSTEOTOMY_SEQUENCE_ALLOWED_FAILURE_REASONS",
    "OsteotomyDrillStep",
    "OsteotomySequenceThresholds",
    "OsteotomySequenceQC",
    "evaluate_guided_osteotomy_sequence_qc",
]


class DrillSequenceQCError(ValueError):
    """Fail-closed geometric, type, or tamper-integrity error for osteotomy sequence QC."""


OSTEOTOMY_SEQUENCE_FAILURE_REASONS: Tuple[str, ...] = (
    "EMPTY_SEQUENCE",
    "NON_MONOTONIC_DIAMETER",
    "DIAMETER_STEP_JUMP_EXCEEDED",
    "FINAL_DIAMETER_OUT_OF_RANGE",
    "TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET",
    "SLEEVE_INTERFERENCE",
    "SLEEVE_EXCESSIVE_PLAY",
    "IRRIGATION_MISSING_OR_BLOCKED",
    "RPM_EXCEEDED",
    "DUPLICATE_STEP_INDEX",
)
OSTEOTOMY_SEQUENCE_ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(
    OSTEOTOMY_SEQUENCE_FAILURE_REASONS
)

_MAX_STEPS: int = 256
_MAX_STEP_INDEX: int = 1_000_000
_MAX_FINITE_MM: float = 1_000_000.0
_MAX_FINITE_RPM: float = 1_000_000.0
_PI_OVER_4: float = math.pi / 4.0
_HALF: Fraction = Fraction(1, 2)
_PI_REL_TOL: float = 1e-12
_PI_ABS_TOL: float = 1e-12


def _strict_nonneg_int(value: object, field_name: str, *, max_value: int = _MAX_STEP_INDEX) -> int:
    """Validate an exact built-in ``int`` in ``[0, max_value]`` (rejects bool/EvilInt/10**400)."""
    if type(value) is not int:
        raise DrillSequenceQCError(f"{field_name}: exact built-in int required")
    if value < 0 or value > max_value:
        raise DrillSequenceQCError(f"{field_name}: integer out of bounded range [0, {max_value}]")
    return value


def _strict_bool(value: object, field_name: str) -> bool:
    """Validate an exact built-in ``bool``."""
    if type(value) is not bool:
        raise DrillSequenceQCError(f"{field_name}: exact built-in bool required")
    return value


def _strict_real(
    value: object,
    field_name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    max_value: float = _MAX_FINITE_MM,
    require_float_type: bool = False,
) -> float:
    """Validate a bounded finite real number; rejects bool/EvilInt/EvilFloat/NaN/Inf/1e200/10**400."""
    val_type = type(value)
    if require_float_type:
        if val_type is not float:
            raise DrillSequenceQCError(f"{field_name}: exact built-in float required")
        fv = value  # type: ignore[assignment]
    elif val_type is int:
        iv = value  # type: ignore[assignment]
        if abs(iv) > max_value:
            raise DrillSequenceQCError(f"{field_name}: magnitude exceeds finite bound {max_value}")
        fv = float(iv)
    elif val_type is float:
        fv = value  # type: ignore[assignment]
    else:
        raise DrillSequenceQCError(f"{field_name}: exact built-in int or float required")

    if not math.isfinite(fv):
        raise DrillSequenceQCError(f"{field_name}: non-finite float rejected")
    if require_float_type and fv == 0.0 and math.copysign(1.0, fv) < 0.0:
        raise DrillSequenceQCError(f"{field_name}: negative zero forbidden")
    if abs(fv) > max_value:
        raise DrillSequenceQCError(f"{field_name}: magnitude exceeds finite bound {max_value}")
    if not allow_negative:
        if allow_zero and fv < 0.0:
            raise DrillSequenceQCError(f"{field_name}: must be >= 0")
        if not allow_zero and fv <= 0.0:
            raise DrillSequenceQCError(f"{field_name}: must be > 0")
    if fv == 0.0:
        return 0.0
    return fv


def _dec_frac(value: float) -> Fraction:
    """Convert a validated finite float to its exact shortest decimal rational."""
    return Fraction(str(float(value)))


def _canonical_float(value: Fraction, field_name: str) -> float:
    """Convert an exact rational to canonical finite float (normalizing -0.0 -> 0.0)."""
    try:
        fv = float(value)
    except OverflowError:
        raise DrillSequenceQCError(f"{field_name}: rational conversion overflowed float64") from None
    if not math.isfinite(fv):
        raise DrillSequenceQCError(f"{field_name}: non-finite derived float")
    return 0.0 if fv == 0.0 else fv


def _exact_float_equal(actual: object, expected: float, field_name: str) -> None:
    """Verify exact built-in float equality with canonical +0.0 sign."""
    if type(actual) is not float or not math.isfinite(actual):
        raise DrillSequenceQCError(f"{field_name}: exact finite float required")
    if actual == 0.0 and math.copysign(1.0, actual) < 0.0:
        raise DrillSequenceQCError(f"{field_name}: negative zero forbidden")
    if actual != expected:
        raise DrillSequenceQCError(f"{field_name}: value mismatch vs exact recomputation")


def _pi_float_close(actual: object, expected: float, field_name: str) -> None:
    """Verify exact built-in float matches pi-scaled geometric recomputation within 1e-12."""
    if type(actual) is not float or not math.isfinite(actual):
        raise DrillSequenceQCError(f"{field_name}: exact finite float required")
    if actual == 0.0 and math.copysign(1.0, actual) < 0.0:
        raise DrillSequenceQCError(f"{field_name}: negative zero forbidden")
    if not math.isclose(actual, expected, rel_tol=_PI_REL_TOL, abs_tol=_PI_ABS_TOL):
        raise DrillSequenceQCError(f"{field_name}: pi-scaled metric mismatch vs recomputation")


@dataclass(frozen=True)
class OsteotomyDrillStep:
    """Single guided osteotomy drilling step (strictly geometric/kinematic, CBCT_LPS mm).

    ``is_countersink`` defaults to ``False``; setting ``is_countersink=True`` explicitly
    marks a coronal flare/countersink drill so a wider countersink may precede a narrower
    full-depth drill without triggering ``NON_MONOTONIC_DIAMETER``, while non-countersink
    osteotomy progression remains strictly monotonic non-decreasing.
    """

    step_index: int
    drill_id: str
    diameter_mm: float
    target_depth_mm: float
    sleeve_inner_diameter_mm: float
    rpm: float
    has_internal_or_external_irrigation: bool
    irrigation_clearance_radial_mm: float
    is_countersink: bool = False

    def __post_init__(self) -> None:
        if type(self) is not OsteotomyDrillStep:
            raise PhiF06GuardError("step: INVALID_DATACLASS_DICT")
        object.__setattr__(self, "diameter_mm", _strict_real(self.diameter_mm, "diameter_mm"))
        object.__setattr__(self, "target_depth_mm", _strict_real(self.target_depth_mm, "target_depth_mm"))
        object.__setattr__(
            self,
            "sleeve_inner_diameter_mm",
            _strict_real(self.sleeve_inner_diameter_mm, "sleeve_inner_diameter_mm"),
        )
        object.__setattr__(self, "rpm", _strict_real(self.rpm, "rpm", max_value=_MAX_FINITE_RPM))
        object.__setattr__(
            self,
            "irrigation_clearance_radial_mm",
            _strict_real(
                self.irrigation_clearance_radial_mm,
                "irrigation_clearance_radial_mm",
                allow_zero=True,
            ),
        )
        OsteotomyDrillStep.validate(self)

    def validate(self) -> None:
        """Fail-closed validation of dataclass integrity, identifiers, and numeric bounds."""
        raw = validate_strict_dataclass_dict(
            self, _STEP_FIELDS, label="step", expected_type=OsteotomyDrillStep
        )
        _strict_nonneg_int(raw["step_index"], "step.step_index")
        validate_clean_identifier(raw["drill_id"], field_name="step.drill_id")
        _strict_real(raw["diameter_mm"], "step.diameter_mm", require_float_type=True)
        _strict_real(raw["target_depth_mm"], "step.target_depth_mm", require_float_type=True)
        _strict_real(
            raw["sleeve_inner_diameter_mm"],
            "step.sleeve_inner_diameter_mm",
            require_float_type=True,
        )
        _strict_real(
            raw["rpm"],
            "step.rpm",
            max_value=_MAX_FINITE_RPM,
            require_float_type=True,
        )
        _strict_bool(
            raw["has_internal_or_external_irrigation"],
            "step.has_internal_or_external_irrigation",
        )
        _strict_real(
            raw["irrigation_clearance_radial_mm"],
            "step.irrigation_clearance_radial_mm",
            allow_zero=True,
            require_float_type=True,
        )
        _strict_bool(raw["is_countersink"], "step.is_countersink")


@dataclass(frozen=True)
class OsteotomySequenceThresholds:
    """Explicit caller-/kit-supplied geometric and kinematic limits (ZERO clinical defaults).

    All numerical bounds must be provided explicitly by the caller or kit catalog:
    - ``min_final_underprep_mm``: maximum permitted under-preparation below
      ``planned_implant_diameter_mm`` (lower bound ``planned - min_final_underprep_mm``).
    - ``max_final_overprep_mm``: maximum permitted over-preparation above
      ``planned_implant_diameter_mm`` (upper bound ``planned + max_final_overprep_mm``).
    - ``min_sleeve_radial_clearance_mm`` / ``max_sleeve_radial_play_mm``: allowed closed
      interval for ``0.5 * (sleeve_inner_diameter_mm - diameter_mm)``.
    """

    max_diameter_step_jump_mm: float
    min_final_underprep_mm: float
    max_final_overprep_mm: float
    min_sleeve_radial_clearance_mm: float
    max_sleeve_radial_play_mm: float
    min_irrigation_clearance_mm: float
    max_rpm: float
    require_irrigation: bool = True

    def __post_init__(self) -> None:
        if type(self) is not OsteotomySequenceThresholds:
            raise PhiF06GuardError("thresholds: INVALID_DATACLASS_DICT")
        object.__setattr__(
            self,
            "max_diameter_step_jump_mm",
            _strict_real(self.max_diameter_step_jump_mm, "max_diameter_step_jump_mm", allow_zero=True),
        )
        object.__setattr__(
            self,
            "min_final_underprep_mm",
            _strict_real(self.min_final_underprep_mm, "min_final_underprep_mm", allow_zero=True),
        )
        object.__setattr__(
            self,
            "max_final_overprep_mm",
            _strict_real(self.max_final_overprep_mm, "max_final_overprep_mm", allow_zero=True),
        )
        object.__setattr__(
            self,
            "min_sleeve_radial_clearance_mm",
            _strict_real(
                self.min_sleeve_radial_clearance_mm,
                "min_sleeve_radial_clearance_mm",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "max_sleeve_radial_play_mm",
            _strict_real(
                self.max_sleeve_radial_play_mm,
                "max_sleeve_radial_play_mm",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "min_irrigation_clearance_mm",
            _strict_real(
                self.min_irrigation_clearance_mm,
                "min_irrigation_clearance_mm",
                allow_zero=True,
            ),
        )
        object.__setattr__(
            self,
            "max_rpm",
            _strict_real(self.max_rpm, "max_rpm", max_value=_MAX_FINITE_RPM),
        )
        OsteotomySequenceThresholds.validate(self)

    def validate(self) -> None:
        """Fail-closed validation of threshold dataclass integrity and interval consistency."""
        raw = validate_strict_dataclass_dict(
            self, _THRESHOLD_FIELDS, label="thresholds", expected_type=OsteotomySequenceThresholds
        )
        _strict_real(
            raw["max_diameter_step_jump_mm"],
            "thresholds.max_diameter_step_jump_mm",
            allow_zero=True,
            require_float_type=True,
        )
        _strict_real(
            raw["min_final_underprep_mm"],
            "thresholds.min_final_underprep_mm",
            allow_zero=True,
            require_float_type=True,
        )
        _strict_real(
            raw["max_final_overprep_mm"],
            "thresholds.max_final_overprep_mm",
            allow_zero=True,
            require_float_type=True,
        )
        min_clr = _strict_real(
            raw["min_sleeve_radial_clearance_mm"],
            "thresholds.min_sleeve_radial_clearance_mm",
            allow_zero=True,
            require_float_type=True,
        )
        max_play = _strict_real(
            raw["max_sleeve_radial_play_mm"],
            "thresholds.max_sleeve_radial_play_mm",
            allow_zero=True,
            require_float_type=True,
        )
        if _dec_frac(min_clr) > _dec_frac(max_play):
            raise DrillSequenceQCError(
                "thresholds: min_sleeve_radial_clearance_mm must be <= max_sleeve_radial_play_mm"
            )
        _strict_real(
            raw["min_irrigation_clearance_mm"],
            "thresholds.min_irrigation_clearance_mm",
            allow_zero=True,
            require_float_type=True,
        )
        _strict_real(
            raw["max_rpm"],
            "thresholds.max_rpm",
            max_value=_MAX_FINITE_RPM,
            require_float_type=True,
        )
        _strict_bool(raw["require_irrigation"], "thresholds.require_irrigation")


_STEP_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(OsteotomyDrillStep))
_THRESHOLD_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(OsteotomySequenceThresholds))


def _compute_sequence_metrics(
    steps: Tuple[OsteotomyDrillStep, ...],
    *,
    planned_implant_diameter_mm: float,
    planned_implant_length_mm: float,
    max_apical_overdrill_allowance_mm: float,
    thresholds: OsteotomySequenceThresholds,
    min_required_depth_mm: Optional[float] = None,
) -> Dict[str, object]:
    """Compute all exact-rational geometric/kinematic QC metrics and closed failure reasons."""
    planned_d_f = _dec_frac(planned_implant_diameter_mm)
    planned_l_f = _dec_frac(planned_implant_length_mm)
    overdrill_f = _dec_frac(max_apical_overdrill_allowance_mm)
    underprep_f = _dec_frac(thresholds.min_final_underprep_mm)
    overprep_f = _dec_frac(thresholds.max_final_overprep_mm)

    min_allowed_final_f = planned_d_f - underprep_f
    if min_allowed_final_f <= 0:
        raise DrillSequenceQCError(
            "min_final_underprep_mm must be strictly less than planned_implant_diameter_mm"
        )
    max_allowed_final_f = planned_d_f + overprep_f
    max_allowed_depth_f = planned_l_f + overdrill_f
    min_req_depth_f = planned_l_f if min_required_depth_mm is None else _dec_frac(min_required_depth_mm)
    if min_req_depth_f <= 0 or min_req_depth_f > max_allowed_depth_f:
        raise DrillSequenceQCError(
            "min_target_depth_mm must be > 0 and <= planned_implant_length_mm + max_apical_overdrill_allowance_mm"
        )

    min_allowed_final_mm = _canonical_float(min_allowed_final_f, "min_allowed_final_diameter_mm")
    max_allowed_final_mm = _canonical_float(max_allowed_final_f, "max_allowed_final_diameter_mm")
    max_allowed_depth_mm = _canonical_float(max_allowed_depth_f, "max_allowed_depth_mm")
    min_req_depth_out_mm = _canonical_float(min_req_depth_f, "min_required_depth_mm")

    n_steps = len(steps)
    if n_steps == 0:
        return {
            "status": "FAIL",
            "passed": False,
            "n_steps": 0,
            "step_diameter_jumps_mm": (),
            "step_diameter_sq_increments_mm2": (),
            "step_area_removal_ratios": (),
            "step_annular_areas_mm2": (),
            "step_removed_volumes_mm3": (),
            "step_energy_indices_mm3_rpm": (),
            "sleeve_radial_clearances_mm": (),
            "final_diameter_mm": None,
            "min_allowed_final_diameter_mm": min_allowed_final_mm,
            "max_allowed_final_diameter_mm": max_allowed_final_mm,
            "max_diameter_step_jump_mm_measured": None,
            "max_area_removal_ratio_measured": None,
            "max_target_depth_mm_measured": None,
            "min_required_depth_mm": min_req_depth_out_mm,
            "max_allowed_depth_mm": max_allowed_depth_mm,
            "min_sleeve_radial_clearance_mm_measured": None,
            "max_sleeve_radial_clearance_mm_measured": None,
            "min_irrigation_clearance_mm_measured": None,
            "all_steps_irrigated": False,
            "max_rpm_measured": None,
            "cumulative_removed_volume_mm3": 0.0,
            "cumulative_step_energy_index_mm3_rpm": 0.0,
            "step_index_unique_passed": False,
            "monotonic_diameter_passed": False,
            "diameter_step_jump_passed": False,
            "final_diameter_passed": False,
            "target_depth_ceiling_passed": False,
            "target_depth_reach_passed": False,
            "target_depth_passed": False,
            "sleeve_interference_passed": False,
            "sleeve_play_passed": False,
            "irrigation_passed": False,
            "rpm_passed": False,
            "failure_reasons": ("EMPTY_SEQUENCE",),
        }

    # Check step indices: duplicates -> DUPLICATE_STEP_INDEX failure code;
    # distinct but non-increasing order -> fail closed with DrillSequenceQCError.
    indices = [s.step_index for s in steps]
    has_duplicate_index = len(set(indices)) != n_steps
    if not has_duplicate_index:
        for i in range(1, n_steps):
            if indices[i] <= indices[i - 1]:
                raise DrillSequenceQCError(
                    "steps: step_index values must be strictly increasing"
                )
    step_index_unique_passed = not has_duplicate_index

    max_jump_thresh_f = _dec_frac(thresholds.max_diameter_step_jump_mm)
    min_sleeve_clr_f = _dec_frac(thresholds.min_sleeve_radial_clearance_mm)
    max_sleeve_play_f = _dec_frac(thresholds.max_sleeve_radial_play_mm)
    min_irrig_clr_f = _dec_frac(thresholds.min_irrigation_clearance_mm)
    max_rpm_f = _dec_frac(thresholds.max_rpm)

    d_fracs = [_dec_frac(s.diameter_mm) for s in steps]
    depth_fracs = [_dec_frac(s.target_depth_mm) for s in steps]
    sleeve_id_fracs = [_dec_frac(s.sleeve_inner_diameter_mm) for s in steps]
    rpm_fracs = [_dec_frac(s.rpm) for s in steps]
    irrig_fracs = [_dec_frac(s.irrigation_clearance_radial_mm) for s in steps]

    # Exact piecewise-constant stepped-cylinder axial grid for incremental removed volume
    # and effective apical/body cavity diameter verification (including required apical station).
    unique_depths = sorted({Fraction(0), min_req_depth_f, *depth_fracs})
    slab_max_d: List[Fraction] = [Fraction(0)] * (len(unique_depths) - 1)
    slab_max_d_sq: List[Fraction] = [Fraction(0)] * (len(unique_depths) - 1)
    slab_max_non_cs_d: List[Fraction] = [Fraction(0)] * (len(unique_depths) - 1)
    req_slab_idx = next(
        idx_z for idx_z in range(len(slab_max_d)) if unique_depths[idx_z + 1] == min_req_depth_f
    )

    non_cs_depths = [depth_fracs[k] for k, st in enumerate(steps) if not st.is_countersink]
    first_pilot_d_f: Optional[Fraction] = next(
        (d_fracs[k] for k, st in enumerate(steps) if not st.is_countersink),
        None,
    )
    max_non_cs_depth_f: Optional[Fraction] = max(non_cs_depths) if non_cs_depths else None
    max_non_cs_d_f: Optional[Fraction] = (
        max(d_fracs[k] for k, st in enumerate(steps) if not st.is_countersink)
        if non_cs_depths
        else None
    )
    coronal_half_l_f = _HALF * planned_l_f
    coronal_limit_f: Optional[Fraction] = (
        min(coronal_half_l_f, _HALF * max_non_cs_depth_f)
        if max_non_cs_depth_f is not None
        else None
    )

    step_jumps: List[float] = []
    step_d_sq_incs: List[float] = []
    step_area_ratios: List[float] = []
    step_annular_areas: List[float] = []
    step_removed_vols: List[float] = []
    step_energy_indices: List[float] = []
    sleeve_clearances: List[float] = []

    monotonic_ok = True
    jump_ok = True
    depth_ok = True
    sleeve_interference_ok = True
    sleeve_play_ok = True
    irrigation_ok = True
    rpm_ok = True

    max_positive_jump_f = Fraction(0)
    max_positive_area_ratio_f = Fraction(0)
    max_depth_f = depth_fracs[0]
    min_rc_f: Optional[Fraction] = None
    max_rc_f: Optional[Fraction] = None
    min_irrig_f = irrig_fracs[0]
    max_rpm_obs_f = rpm_fracs[0]
    all_irrigated = True

    total_d_sq_vol_f = Fraction(0)
    total_d_sq_vol_rpm_f = Fraction(0)

    last_non_cs_d: Optional[Fraction] = None
    prev_was_valid_cs = False

    for i, step in enumerate(steps):
        d_f = d_fracs[i]
        d_sq_f = d_f * d_f
        dep_f = depth_fracs[i]
        rpm_f = rpm_fracs[i]
        irrig_f = irrig_fracs[i]

        # Consecutive transitions
        if i > 0:
            prev_d_f = d_fracs[i - 1]
            prev_d_sq_f = prev_d_f * prev_d_f

            jump_f = d_f - prev_d_f
            inc_d_sq_f = d_sq_f - prev_d_sq_f
            ratio_f = inc_d_sq_f / d_sq_f

            step_jumps.append(_canonical_float(jump_f, f"step_diameter_jumps_mm[{i - 1}]"))
            step_d_sq_incs.append(
                _canonical_float(inc_d_sq_f, f"step_diameter_sq_increments_mm2[{i - 1}]")
            )
            step_area_ratios.append(_canonical_float(ratio_f, f"step_area_removal_ratios[{i - 1}]"))

            if jump_f > max_positive_jump_f:
                max_positive_jump_f = jump_f
            if ratio_f > max_positive_area_ratio_f:
                max_positive_area_ratio_f = ratio_f
            if jump_f > max_jump_thresh_f:
                jump_ok = False

        # Strictly coronal countersink rules + monotonic/jump/area-ratio progression checks.
        cur_is_valid_cs = False
        if step.is_countersink:
            # Coronal countersink exception: must follow a non-countersink pilot drill,
            # cannot be stacked consecutively, and must remain strictly coronal (shallower
            # than planned implant length, full body depth, and coronal half-depth).
            cur_is_valid_cs = (
                (last_non_cs_d is not None)
                and (i > 0 and not steps[i - 1].is_countersink)
                and (max_non_cs_depth_f is not None)
                and (coronal_limit_f is not None)
                and (dep_f < planned_l_f)
                and (dep_f < max_non_cs_depth_f)
                and (dep_f <= coronal_limit_f)
            )
            if not cur_is_valid_cs:
                monotonic_ok = False
            if i > 0 and d_f < d_fracs[i - 1]:
                monotonic_ok = False
            if last_non_cs_d is not None:
                cs_body_jump_f = d_f - last_non_cs_d
                if cs_body_jump_f < 0:
                    monotonic_ok = False
                if cs_body_jump_f > max_positive_jump_f:
                    max_positive_jump_f = cs_body_jump_f
                if cs_body_jump_f > max_jump_thresh_f:
                    jump_ok = False
                cs_body_ratio_f = (d_sq_f - last_non_cs_d * last_non_cs_d) / d_sq_f
                if cs_body_ratio_f > max_positive_area_ratio_f:
                    max_positive_area_ratio_f = cs_body_ratio_f
        else:
            if i > 0 and d_f < d_fracs[i - 1]:
                excused = (
                    prev_was_valid_cs
                    and (last_non_cs_d is not None)
                    and (d_f >= last_non_cs_d)
                )
                if not excused:
                    monotonic_ok = False
            if last_non_cs_d is not None:
                non_cs_jump_f = d_f - last_non_cs_d
                if non_cs_jump_f < 0:
                    monotonic_ok = False
                if non_cs_jump_f > max_positive_jump_f:
                    max_positive_jump_f = non_cs_jump_f
                if non_cs_jump_f > max_jump_thresh_f:
                    jump_ok = False
                non_cs_ratio_f = (d_sq_f - last_non_cs_d * last_non_cs_d) / d_sq_f
                if non_cs_ratio_f > max_positive_area_ratio_f:
                    max_positive_area_ratio_f = non_cs_ratio_f
            last_non_cs_d = d_f
        prev_was_valid_cs = cur_is_valid_cs

        # Exact stepped-cylinder incremental volume, per-slab jump/area-ratio & non-negative annular area.
        step_d_sq_vol_f = Fraction(0)
        step_eff_inc_d_sq_f = Fraction(0)
        for s_idx in range(len(slab_max_d_sq)):
            z_lo = unique_depths[s_idx]
            z_hi = unique_depths[s_idx + 1]
            if z_hi <= dep_f and d_sq_f > slab_max_d_sq[s_idx]:
                prev_slab_d = slab_max_d[s_idx]
                prev_slab_d_sq = slab_max_d_sq[s_idx]
                slab_inc_d_sq = d_sq_f - prev_slab_d_sq
                if prev_slab_d > 0:
                    slab_jump_f = d_f - prev_slab_d
                    slab_ratio_f = slab_inc_d_sq / d_sq_f
                    if slab_jump_f > max_positive_jump_f:
                        max_positive_jump_f = slab_jump_f
                    if slab_jump_f > max_jump_thresh_f:
                        jump_ok = False
                    if slab_ratio_f > max_positive_area_ratio_f:
                        max_positive_area_ratio_f = slab_ratio_f
                elif i > 0 and (first_pilot_d_f is None or d_f > first_pilot_d_f):
                    if d_f > max_positive_jump_f:
                        max_positive_jump_f = d_f
                    if d_f > max_jump_thresh_f:
                        jump_ok = False
                    if Fraction(1) > max_positive_area_ratio_f:
                        max_positive_area_ratio_f = Fraction(1)
                if slab_inc_d_sq > step_eff_inc_d_sq_f:
                    step_eff_inc_d_sq_f = slab_inc_d_sq
                step_d_sq_vol_f += slab_inc_d_sq * (z_hi - z_lo)
                slab_max_d[s_idx] = d_f
                slab_max_d_sq[s_idx] = d_sq_f
            if (not step.is_countersink) and z_hi <= dep_f and d_f > slab_max_non_cs_d[s_idx]:
                slab_max_non_cs_d[s_idx] = d_f
        ann_area = (
            0.0
            if step_eff_inc_d_sq_f == 0
            else _canonical_float(step_eff_inc_d_sq_f, f"step_annular_areas_mm2[{i}]") * _PI_OVER_4
        )
        if not math.isfinite(ann_area):
            raise DrillSequenceQCError(f"step_annular_areas_mm2[{i}]: non-finite area")
        step_annular_areas.append(0.0 if ann_area == 0.0 else ann_area)
        step_d_sq_vol_rpm_f = step_d_sq_vol_f * rpm_f
        total_d_sq_vol_f += step_d_sq_vol_f
        total_d_sq_vol_rpm_f += step_d_sq_vol_rpm_f

        vol_i = (
            0.0
            if step_d_sq_vol_f == 0
            else _canonical_float(step_d_sq_vol_f, f"step_removed_volumes_mm3[{i}]") * _PI_OVER_4
        )
        energy_i = (
            0.0
            if step_d_sq_vol_rpm_f == 0
            else _canonical_float(step_d_sq_vol_rpm_f, f"step_energy_indices_mm3_rpm[{i}]")
            * _PI_OVER_4
        )
        if not (math.isfinite(vol_i) and math.isfinite(energy_i)):
            raise DrillSequenceQCError(f"steps[{i}]: non-finite volume or step energy index")
        step_removed_vols.append(0.0 if vol_i == 0.0 else vol_i)
        step_energy_indices.append(0.0 if energy_i == 0.0 else energy_i)

        # Target depth budget check
        if dep_f > max_depth_f:
            max_depth_f = dep_f
        if dep_f > max_allowed_depth_f:
            depth_ok = False

        # Exact radial sleeve clearance = 0.5 * (sleeve_inner_diameter - drill_diameter)
        rc_f = _HALF * (sleeve_id_fracs[i] - d_f)
        sleeve_clearances.append(_canonical_float(rc_f, f"sleeve_radial_clearances_mm[{i}]"))
        if min_rc_f is None or rc_f < min_rc_f:
            min_rc_f = rc_f
        if max_rc_f is None or rc_f > max_rc_f:
            max_rc_f = rc_f
        if rc_f < min_sleeve_clr_f:
            sleeve_interference_ok = False
        if rc_f > max_sleeve_play_f:
            sleeve_play_ok = False

        # Irrigation check
        if not step.has_internal_or_external_irrigation:
            all_irrigated = False
        if irrig_f < min_irrig_f:
            min_irrig_f = irrig_f
        if thresholds.require_irrigation:
            if (not step.has_internal_or_external_irrigation) or irrig_f < min_irrig_clr_f:
                irrigation_ok = False

        # RPM check
        if rpm_f > max_rpm_obs_f:
            max_rpm_obs_f = rpm_f
        if rpm_f > max_rpm_f:
            rpm_ok = False

    # Effective full-depth / apical osteotomy body diameter & required apical reach check:
    # Requires at least one non-countersink body drill reaching min_req_depth_f (the required
    # apical station req_slab_idx) AND reaching max_depth_f; checks non-countersink diameter at
    # the required apical station and ensures no drill over-prepared the apical body zone.
    apical_non_cs_d_f = slab_max_non_cs_d[req_slab_idx]
    depth_ceiling_ok = depth_ok
    depth_reach_ok = apical_non_cs_d_f > 0
    target_depth_ok = depth_ceiling_ok and depth_reach_ok

    has_non_cs_reaching_max_depth = any(
        (not st.is_countersink) and depth_fracs[k] == max_depth_f
        for k, st in enumerate(steps)
    )
    if (
        (not depth_reach_ok)
        or (not has_non_cs_reaching_max_depth)
        or (coronal_limit_f is None)
        or (max_non_cs_d_f is None)
    ):
        final_d_f: Optional[Fraction] = None
        final_diameter_ok = False
    else:
        apical_d_f = apical_non_cs_d_f
        apical_body_slabs = [
            slab_max_d[s_idx]
            for s_idx in range(len(slab_max_d))
            if unique_depths[s_idx + 1] > coronal_limit_f
        ]
        apical_body_d_max_f = max(apical_body_slabs) if apical_body_slabs else apical_d_f
        overprep_d_f = apical_body_d_max_f if apical_body_d_max_f > max_non_cs_d_f else max_non_cs_d_f
        final_d_f = overprep_d_f if overprep_d_f > max_allowed_final_f else apical_d_f
        final_diameter_ok = (
            (min_allowed_final_f <= apical_d_f <= max_allowed_final_f)
            and (overprep_d_f <= max_allowed_final_f)
        )

    cum_vol = (
        0.0
        if total_d_sq_vol_f == 0
        else _canonical_float(total_d_sq_vol_f, "cumulative_removed_volume_mm3") * _PI_OVER_4
    )
    cum_energy = (
        0.0
        if total_d_sq_vol_rpm_f == 0
        else _canonical_float(total_d_sq_vol_rpm_f, "cumulative_step_energy_index_mm3_rpm")
        * _PI_OVER_4
    )
    if not (math.isfinite(cum_vol) and math.isfinite(cum_energy)):
        raise DrillSequenceQCError("cumulative removed volume or energy index is non-finite")

    reasons: List[str] = []
    if not monotonic_ok:
        reasons.append("NON_MONOTONIC_DIAMETER")
    if not jump_ok:
        reasons.append("DIAMETER_STEP_JUMP_EXCEEDED")
    if not final_diameter_ok:
        reasons.append("FINAL_DIAMETER_OUT_OF_RANGE")
    if not depth_ceiling_ok:
        reasons.append("TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET")
    if not sleeve_interference_ok:
        reasons.append("SLEEVE_INTERFERENCE")
    if not sleeve_play_ok:
        reasons.append("SLEEVE_EXCESSIVE_PLAY")
    if not irrigation_ok:
        reasons.append("IRRIGATION_MISSING_OR_BLOCKED")
    if not rpm_ok:
        reasons.append("RPM_EXCEEDED")
    if not step_index_unique_passed:
        reasons.append("DUPLICATE_STEP_INDEX")

    passed = len(reasons) == 0
    status = "PASS" if passed else "FAIL"

    assert min_rc_f is not None and max_rc_f is not None
    return {
        "status": status,
        "passed": passed,
        "n_steps": n_steps,
        "step_diameter_jumps_mm": tuple(step_jumps),
        "step_diameter_sq_increments_mm2": tuple(step_d_sq_incs),
        "step_area_removal_ratios": tuple(step_area_ratios),
        "step_annular_areas_mm2": tuple(step_annular_areas),
        "step_removed_volumes_mm3": tuple(step_removed_vols),
        "step_energy_indices_mm3_rpm": tuple(step_energy_indices),
        "sleeve_radial_clearances_mm": tuple(sleeve_clearances),
        "final_diameter_mm": (
            None if final_d_f is None else _canonical_float(final_d_f, "final_diameter_mm")
        ),
        "min_allowed_final_diameter_mm": min_allowed_final_mm,
        "max_allowed_final_diameter_mm": max_allowed_final_mm,
        "max_diameter_step_jump_mm_measured": _canonical_float(
            max_positive_jump_f, "max_diameter_step_jump_mm_measured"
        ),
        "max_area_removal_ratio_measured": _canonical_float(
            max_positive_area_ratio_f, "max_area_removal_ratio_measured"
        ),
        "max_target_depth_mm_measured": _canonical_float(
            max_depth_f, "max_target_depth_mm_measured"
        ),
        "min_required_depth_mm": min_req_depth_out_mm,
        "max_allowed_depth_mm": max_allowed_depth_mm,
        "min_sleeve_radial_clearance_mm_measured": _canonical_float(
            min_rc_f, "min_sleeve_radial_clearance_mm_measured"
        ),
        "max_sleeve_radial_clearance_mm_measured": _canonical_float(
            max_rc_f, "max_sleeve_radial_clearance_mm_measured"
        ),
        "min_irrigation_clearance_mm_measured": _canonical_float(
            min_irrig_f, "min_irrigation_clearance_mm_measured"
        ),
        "all_steps_irrigated": all_irrigated,
        "max_rpm_measured": _canonical_float(max_rpm_obs_f, "max_rpm_measured"),
        "cumulative_removed_volume_mm3": 0.0 if cum_vol == 0.0 else cum_vol,
        "cumulative_step_energy_index_mm3_rpm": 0.0 if cum_energy == 0.0 else cum_energy,
        "step_index_unique_passed": step_index_unique_passed,
        "monotonic_diameter_passed": monotonic_ok,
        "diameter_step_jump_passed": jump_ok,
        "final_diameter_passed": final_diameter_ok,
        "target_depth_ceiling_passed": depth_ceiling_ok,
        "target_depth_reach_passed": depth_reach_ok,
        "target_depth_passed": target_depth_ok,
        "sleeve_interference_passed": sleeve_interference_ok,
        "sleeve_play_passed": sleeve_play_ok,
        "irrigation_passed": irrigation_ok,
        "rpm_passed": rpm_ok,
        "failure_reasons": tuple(reasons),
    }


@dataclass(frozen=True)
class OsteotomySequenceQC:
    """Self-verifying guided osteotomy step-up sequence QC result (``ESTIMATED`` / ``draft_ai``)."""

    site_id: str
    status: str
    passed: bool
    n_steps: int
    steps: Tuple[OsteotomyDrillStep, ...]
    planned_implant_diameter_mm: float
    planned_implant_length_mm: float
    max_apical_overdrill_allowance_mm: float
    thresholds: OsteotomySequenceThresholds
    step_diameter_jumps_mm: Tuple[float, ...]
    step_diameter_sq_increments_mm2: Tuple[float, ...]
    step_area_removal_ratios: Tuple[float, ...]
    step_annular_areas_mm2: Tuple[float, ...]
    step_removed_volumes_mm3: Tuple[float, ...]
    step_energy_indices_mm3_rpm: Tuple[float, ...]
    sleeve_radial_clearances_mm: Tuple[float, ...]
    final_diameter_mm: Optional[float]
    min_allowed_final_diameter_mm: float
    max_allowed_final_diameter_mm: float
    max_diameter_step_jump_mm_measured: Optional[float]
    max_area_removal_ratio_measured: Optional[float]
    max_target_depth_mm_measured: Optional[float]
    max_allowed_depth_mm: float
    min_sleeve_radial_clearance_mm_measured: Optional[float]
    max_sleeve_radial_clearance_mm_measured: Optional[float]
    min_irrigation_clearance_mm_measured: Optional[float]
    all_steps_irrigated: bool
    max_rpm_measured: Optional[float]
    cumulative_removed_volume_mm3: float
    cumulative_step_energy_index_mm3_rpm: float
    step_index_unique_passed: bool
    monotonic_diameter_passed: bool
    diameter_step_jump_passed: bool
    final_diameter_passed: bool
    target_depth_passed: bool
    sleeve_interference_passed: bool
    sleeve_play_passed: bool
    irrigation_passed: bool
    rpm_passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True
    min_required_depth_mm: float = 0.0
    target_depth_ceiling_passed: bool = False
    target_depth_reach_passed: bool = False

    def __post_init__(self) -> None:
        OsteotomySequenceQC.validate(self)

    def validate(self) -> None:
        """Fail-closed tamper verification using canonical ``ivn.phi_f06_guard`` + exact recomputation."""
        raw = validate_strict_dataclass_dict(
            self, _QC_FIELDS, label="osteotomy_sequence_qc", expected_type=OsteotomySequenceQC
        )

        # Governance locks (AI never approves).
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise DrillSequenceQCError("osteotomy_sequence_qc.evidence_tier must be 'ESTIMATED'")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise DrillSequenceQCError("osteotomy_sequence_qc.review_mode must be 'draft_ai'")
        if type(raw["requires_doctor_confirmation"]) is not bool or raw["requires_doctor_confirmation"] is not True:
            raise DrillSequenceQCError(
                "osteotomy_sequence_qc.requires_doctor_confirmation must be True"
            )
        if type(raw["phi_free"]) is not bool or raw["phi_free"] is not True:
            raise DrillSequenceQCError("osteotomy_sequence_qc.phi_free must be True")

        validate_clean_identifier(raw["site_id"], field_name="site_id")
        reasons = validate_closed_failure_reasons(
            raw["failure_reasons"],
            OSTEOTOMY_SEQUENCE_ALLOWED_FAILURE_REASONS,
            field_name="failure_reasons",
        )

        raw_steps = raw["steps"]
        if type(raw_steps) is not tuple or len(raw_steps) > _MAX_STEPS:
            raise DrillSequenceQCError("osteotomy_sequence_qc.steps must be a bounded exact tuple")
        for idx, step in enumerate(raw_steps):
            validate_strict_dataclass_dict(
                step, _STEP_FIELDS, label=f"steps[{idx}]", expected_type=OsteotomyDrillStep
            )
            OsteotomyDrillStep.validate(step)

        raw_thresh = raw["thresholds"]
        validate_strict_dataclass_dict(
            raw_thresh,
            _THRESHOLD_FIELDS,
            label="thresholds",
            expected_type=OsteotomySequenceThresholds,
        )
        OsteotomySequenceThresholds.validate(raw_thresh)

        planned_d = _strict_real(
            raw["planned_implant_diameter_mm"],
            "planned_implant_diameter_mm",
            require_float_type=True,
        )
        planned_l = _strict_real(
            raw["planned_implant_length_mm"],
            "planned_implant_length_mm",
            require_float_type=True,
        )
        overdrill = _strict_real(
            raw["max_apical_overdrill_allowance_mm"],
            "max_apical_overdrill_allowance_mm",
            allow_zero=True,
            require_float_type=True,
        )
        min_req_d = _strict_real(
            raw["min_required_depth_mm"],
            "min_required_depth_mm",
            require_float_type=True,
        )

        expected = _compute_sequence_metrics(
            raw_steps,
            planned_implant_diameter_mm=planned_d,
            planned_implant_length_mm=planned_l,
            max_apical_overdrill_allowance_mm=overdrill,
            thresholds=raw_thresh,
            min_required_depth_mm=min_req_d,
        )
        if type(expected) is not dict or not _EXPECTED_METRIC_KEYS.issubset(expected.keys()):
            raise DrillSequenceQCError("osteotomy_sequence_qc: incomplete recomputed metrics")

        # Exact integer & governance status/boolean verification.
        if type(raw["n_steps"]) is not int or raw["n_steps"] != expected["n_steps"]:
            raise DrillSequenceQCError("osteotomy_sequence_qc.n_steps mismatch")
        if type(raw["status"]) is not str or raw["status"] != expected["status"]:
            raise DrillSequenceQCError("osteotomy_sequence_qc.status mismatch")
        if type(raw["passed"]) is not bool or raw["passed"] is not expected["passed"]:
            raise DrillSequenceQCError("osteotomy_sequence_qc.passed mismatch")
        if reasons != expected["failure_reasons"]:
            raise DrillSequenceQCError(
                "osteotomy_sequence_qc.failure_reasons does not match exact recomputed failures"
            )

        for bool_name in (
            "all_steps_irrigated",
            "step_index_unique_passed",
            "monotonic_diameter_passed",
            "diameter_step_jump_passed",
            "final_diameter_passed",
            "target_depth_ceiling_passed",
            "target_depth_reach_passed",
            "target_depth_passed",
            "sleeve_interference_passed",
            "sleeve_play_passed",
            "irrigation_passed",
            "rpm_passed",
        ):
            if type(raw[bool_name]) is not bool or raw[bool_name] is not expected[bool_name]:
                raise DrillSequenceQCError(f"osteotomy_sequence_qc.{bool_name} mismatch")

        # Exact rational-derived tuple verification.
        for tup_name in (
            "step_diameter_jumps_mm",
            "step_diameter_sq_increments_mm2",
            "step_area_removal_ratios",
            "sleeve_radial_clearances_mm",
        ):
            actual_tup = raw[tup_name]
            exp_tup = expected[tup_name]
            assert isinstance(exp_tup, tuple)
            if type(actual_tup) is not tuple or len(actual_tup) != len(exp_tup):
                raise DrillSequenceQCError(f"osteotomy_sequence_qc.{tup_name} must be exact tuple")
            for idx, (a_val, e_val) in enumerate(zip(actual_tup, exp_tup)):
                _exact_float_equal(a_val, e_val, f"{tup_name}[{idx}]")

        # Pi-scaled tuple verification.
        for tup_name in (
            "step_annular_areas_mm2",
            "step_removed_volumes_mm3",
            "step_energy_indices_mm3_rpm",
        ):
            actual_tup = raw[tup_name]
            exp_tup = expected[tup_name]
            assert isinstance(exp_tup, tuple)
            if type(actual_tup) is not tuple or len(actual_tup) != len(exp_tup):
                raise DrillSequenceQCError(f"osteotomy_sequence_qc.{tup_name} must be exact tuple")
            for idx, (a_val, e_val) in enumerate(zip(actual_tup, exp_tup)):
                _pi_float_close(a_val, e_val, f"{tup_name}[{idx}]")

        # Exact rational-derived scalar verification.
        for scalar_name in (
            "min_allowed_final_diameter_mm",
            "max_allowed_final_diameter_mm",
            "min_required_depth_mm",
            "max_allowed_depth_mm",
        ):
            _exact_float_equal(raw[scalar_name], expected[scalar_name], scalar_name)  # type: ignore[arg-type]

        for opt_name in (
            "final_diameter_mm",
            "max_diameter_step_jump_mm_measured",
            "max_area_removal_ratio_measured",
            "max_target_depth_mm_measured",
            "min_sleeve_radial_clearance_mm_measured",
            "max_sleeve_radial_clearance_mm_measured",
            "min_irrigation_clearance_mm_measured",
            "max_rpm_measured",
        ):
            exp_val = expected[opt_name]
            act_val = raw[opt_name]
            if exp_val is None:
                if act_val is not None:
                    raise DrillSequenceQCError(f"osteotomy_sequence_qc.{opt_name} must be None")
            else:
                _exact_float_equal(act_val, exp_val, opt_name)  # type: ignore[arg-type]

        _pi_float_close(
            raw["cumulative_removed_volume_mm3"],
            expected["cumulative_removed_volume_mm3"],  # type: ignore[arg-type]
            "cumulative_removed_volume_mm3",
        )
        _pi_float_close(
            raw["cumulative_step_energy_index_mm3_rpm"],
            expected["cumulative_step_energy_index_mm3_rpm"],  # type: ignore[arg-type]
            "cumulative_step_energy_index_mm3_rpm",
        )


_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(OsteotomySequenceQC))
_EXPECTED_METRIC_KEYS: FrozenSet[str] = _QC_FIELDS - {
    "site_id",
    "steps",
    "planned_implant_diameter_mm",
    "planned_implant_length_mm",
    "max_apical_overdrill_allowance_mm",
    "thresholds",
    "evidence_tier",
    "review_mode",
    "requires_doctor_confirmation",
    "phi_free",
}


def evaluate_guided_osteotomy_sequence_qc(
    steps: Sequence[OsteotomyDrillStep],
    *,
    planned_implant_diameter_mm: float,
    planned_implant_length_mm: float,
    max_apical_overdrill_allowance_mm: float,
    thresholds: OsteotomySequenceThresholds,
    site_id: str = "IMP-46",
    min_target_depth_mm: Optional[float] = None,
) -> OsteotomySequenceQC:
    """Evaluate guided osteotomy step-up diameter progression, sleeve clearance, irrigation & RPM QC.

    Strictly geometric & kinematic with ZERO hardcoded clinical defaults:
    - Enforces exact ``list``/``tuple`` container and exact dataclass types (rejects subclasses,
      ``EvilStr``/``EvilInt``/``EvilFloat``, ``bool``, ``NaN``, ``Inf``, ``1e200``, ``10**400``).
    - Validates ``site_id`` and every ``step.drill_id`` via canonical ``ivn.phi_f06_guard``
      (zero-echo PHI / DICOM PS3.15 / Vietnamese PII / F06 guard).
    - Uses exact ``Fraction`` boundary arithmetic so threshold equalities never flip by ``1e-16``.
    - Empty sequence returns a fail-closed ``OsteotomySequenceQC`` with ``("EMPTY_SEQUENCE",)``.
    """
    if type(steps) not in (list, tuple):
        raise DrillSequenceQCError("steps must be an exact built-in list or tuple")
    if len(steps) > _MAX_STEPS:
        raise DrillSequenceQCError(f"steps count exceeds maximum allowed ({_MAX_STEPS})")

    clean_site_id = validate_clean_identifier(site_id, field_name="site_id")

    validated_steps: List[OsteotomyDrillStep] = []
    for idx, step in enumerate(steps):
        validate_strict_dataclass_dict(
            step, _STEP_FIELDS, label=f"steps[{idx}]", expected_type=OsteotomyDrillStep
        )
        OsteotomyDrillStep.validate(step)
        validated_steps.append(step)

    validate_strict_dataclass_dict(
        thresholds,
        _THRESHOLD_FIELDS,
        label="thresholds",
        expected_type=OsteotomySequenceThresholds,
    )
    OsteotomySequenceThresholds.validate(thresholds)

    planned_d = _strict_real(planned_implant_diameter_mm, "planned_implant_diameter_mm")
    planned_l = _strict_real(planned_implant_length_mm, "planned_implant_length_mm")
    overdrill = _strict_real(
        max_apical_overdrill_allowance_mm,
        "max_apical_overdrill_allowance_mm",
        allow_zero=True,
    )
    min_req_d = (
        planned_l
        if min_target_depth_mm is None
        else _strict_real(min_target_depth_mm, "min_target_depth_mm")
    )

    step_tuple = tuple(validated_steps)
    metrics = _compute_sequence_metrics(
        step_tuple,
        planned_implant_diameter_mm=planned_d,
        planned_implant_length_mm=planned_l,
        max_apical_overdrill_allowance_mm=overdrill,
        thresholds=thresholds,
        min_required_depth_mm=min_req_d,
    )

    return OsteotomySequenceQC(
        site_id=clean_site_id,
        status=metrics["status"],  # type: ignore[arg-type]
        passed=metrics["passed"],  # type: ignore[arg-type]
        n_steps=metrics["n_steps"],  # type: ignore[arg-type]
        steps=step_tuple,
        planned_implant_diameter_mm=planned_d,
        planned_implant_length_mm=planned_l,
        max_apical_overdrill_allowance_mm=overdrill,
        thresholds=thresholds,
        step_diameter_jumps_mm=metrics["step_diameter_jumps_mm"],  # type: ignore[arg-type]
        step_diameter_sq_increments_mm2=metrics["step_diameter_sq_increments_mm2"],  # type: ignore[arg-type]
        step_area_removal_ratios=metrics["step_area_removal_ratios"],  # type: ignore[arg-type]
        step_annular_areas_mm2=metrics["step_annular_areas_mm2"],  # type: ignore[arg-type]
        step_removed_volumes_mm3=metrics["step_removed_volumes_mm3"],  # type: ignore[arg-type]
        step_energy_indices_mm3_rpm=metrics["step_energy_indices_mm3_rpm"],  # type: ignore[arg-type]
        sleeve_radial_clearances_mm=metrics["sleeve_radial_clearances_mm"],  # type: ignore[arg-type]
        final_diameter_mm=metrics["final_diameter_mm"],  # type: ignore[arg-type]
        min_allowed_final_diameter_mm=metrics["min_allowed_final_diameter_mm"],  # type: ignore[arg-type]
        max_allowed_final_diameter_mm=metrics["max_allowed_final_diameter_mm"],  # type: ignore[arg-type]
        max_diameter_step_jump_mm_measured=metrics["max_diameter_step_jump_mm_measured"],  # type: ignore[arg-type]
        max_area_removal_ratio_measured=metrics["max_area_removal_ratio_measured"],  # type: ignore[arg-type]
        max_target_depth_mm_measured=metrics["max_target_depth_mm_measured"],  # type: ignore[arg-type]
        max_allowed_depth_mm=metrics["max_allowed_depth_mm"],  # type: ignore[arg-type]
        min_sleeve_radial_clearance_mm_measured=metrics["min_sleeve_radial_clearance_mm_measured"],  # type: ignore[arg-type]
        max_sleeve_radial_clearance_mm_measured=metrics["max_sleeve_radial_clearance_mm_measured"],  # type: ignore[arg-type]
        min_irrigation_clearance_mm_measured=metrics["min_irrigation_clearance_mm_measured"],  # type: ignore[arg-type]
        all_steps_irrigated=metrics["all_steps_irrigated"],  # type: ignore[arg-type]
        max_rpm_measured=metrics["max_rpm_measured"],  # type: ignore[arg-type]
        cumulative_removed_volume_mm3=metrics["cumulative_removed_volume_mm3"],  # type: ignore[arg-type]
        cumulative_step_energy_index_mm3_rpm=metrics["cumulative_step_energy_index_mm3_rpm"],  # type: ignore[arg-type]
        step_index_unique_passed=metrics["step_index_unique_passed"],  # type: ignore[arg-type]
        monotonic_diameter_passed=metrics["monotonic_diameter_passed"],  # type: ignore[arg-type]
        diameter_step_jump_passed=metrics["diameter_step_jump_passed"],  # type: ignore[arg-type]
        final_diameter_passed=metrics["final_diameter_passed"],  # type: ignore[arg-type]
        target_depth_passed=metrics["target_depth_passed"],  # type: ignore[arg-type]
        sleeve_interference_passed=metrics["sleeve_interference_passed"],  # type: ignore[arg-type]
        sleeve_play_passed=metrics["sleeve_play_passed"],  # type: ignore[arg-type]
        irrigation_passed=metrics["irrigation_passed"],  # type: ignore[arg-type]
        rpm_passed=metrics["rpm_passed"],  # type: ignore[arg-type]
        failure_reasons=metrics["failure_reasons"],  # type: ignore[arg-type]
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        phi_free=True,
        min_required_depth_mm=metrics["min_required_depth_mm"],  # type: ignore[arg-type]
        target_depth_ceiling_passed=metrics["target_depth_ceiling_passed"],  # type: ignore[arg-type]
        target_depth_reach_passed=metrics["target_depth_reach_passed"],  # type: ignore[arg-type]
    )
