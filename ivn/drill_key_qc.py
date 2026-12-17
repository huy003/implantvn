"""V2-116: Guided Drill-Key / Spoon-Handle Collision & Inter-Occlusal Mouth-Opening Clearance QC.

Implements ``BSP-M6-05`` / ``BSP-M9-01`` verification in ``CBCT_LPS`` (mm):
1. Exact rational (``Fraction`` / ``Decimal``) vertical stack kinematics for both initial drill-tip
   engagement at the top of the sleeve/key stack and full osteotomy seating (with optional drill stop),
   guaranteeing ULP-safe exact boundary comparisons that never flip under ``SE(3) 1000 mm``.
2. Continuous exact 3D triangle-to-solid-cylinder signed clearance for both the ``drill_key`` collar
   envelope and the axial-stroke ``handpiece_head`` envelope via Sutherland-Hodgman axial slab
   clipping + convex disk/slab KKT minimization (zero discrete ray-grid blind spots, ``< 1e-11 mm``
   ``SE(3) 1000 mm`` invariance).
3. Fail-closed validation via canonical ``ivn.phi_f06_guard`` (zero duplicated PHI/DICOM/F06 regexes,
   zero hardcoded clinical thresholds, zero untrusted input echo).

Coordinate convention (matching ``ivn.decision.model.ImplantPlan``, ``ivn.guide``, ``ivn.drill_protocol``):
- ``platform_lps`` is the 3D implant platform center in ``CBCT_LPS`` (mm).
- ``axis_lps`` is the unit osteotomy / drilling insertion direction (``platform -> apex``).
- Coronal stack heights above ``platform_lps`` extend along ``coronal_dir_lps = -axis_lps``:
  - Guide sleeve spans coronal stations ``[sleeve_offset_mm - sleeve_height_mm, sleeve_offset_mm]``.
  - Drill-key / spoon collar envelope spans ``[sleeve_offset_mm, sleeve_offset_mm + drill_key_height_mm]``
    with outer radius ``drill_key_outer_radius_mm``.
  - Contra-angle handpiece head sweeps ``[sleeve_offset_mm + drill_key_height_mm + min(drill_stop_thickness_mm, drill_total_length_mm), required_entry_height_mm]``
    with outer radius ``handpiece_head_radius_mm``.
- ``key_approach_dir_lps`` (when supplied) is the drill-key insertion vector measured against ``+axis_lps``
  (``0 deg`` when aligned coaxially with the osteotomy insertion path).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from fractions import Fraction
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ivn.mesh_ops import MeshOpsError, mesh_topology_report
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

# Immutable import-time bindings so monkeypatching module/class attributes cannot bypass validation.
_ORIG_VALIDATE_CLEAN_ID = validate_clean_identifier
_ORIG_VALIDATE_NESTED = validate_clean_nested_payload
_ORIG_VALIDATE_DC_DICT = validate_strict_dataclass_dict
_ORIG_VALIDATE_REASONS = validate_closed_failure_reasons

__all__ = [
    "PhiF06GuardError",
    "DrillKeyQCError",
    "ALLOWED_FAILURE_REASONS",
    "FAILURE_REASON_ORDER",
    "ALLOWED_ADJACENT_MESH_SCOPES",
    "GuidedHandpieceStackSpec",
    "MouthOpeningClearanceThresholds",
    "GuidedMouthOpeningAndKeyQC",
    "evaluate_guided_mouth_opening_and_key_qc",
]


class DrillKeyQCError(ValueError):
    """Fail-closed zero-echo geometric or contract validation error for drill-key & mouth-opening QC."""


FAILURE_REASON_ORDER: Tuple[str, ...] = (
    "MOUTH_OPENING_INSUFFICIENT",
    "OPENING_MARGIN_BELOW_MIN",
    "DRILL_KEY_ADJACENT_COLLISION",
    "HANDPIECE_ADJACENT_COLLISION",
    "DRILL_LENGTH_BELOW_STACK_MINIMUM",
    "KEY_INSERTION_TILT_EXCEEDED",
    "MESH_TOPOLOGY_INVALID",
)

ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(FAILURE_REASON_ORDER)

ALLOWED_ADJACENT_MESH_SCOPES: FrozenSet[str] = frozenset(
    {
        "not_evaluated",
        "invalid_topology",
        "closed_solid",
        "open_surface_only",
        "mixed_closed_and_open",
    }
)

# Numerical / overflow safety bounds (NOT clinical thresholds).
_MAX_GEOM_MAG_MM = 1_000_000.0
_MIN_AXIS_NORM = 1e-9
_UNIT_NORM_TOL = 1e-9
_FACE_AREA_TOL_MM2 = 1e-12
_BOUNDARY_TOL_REL = 1e-9
_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) * 0.5

_ALLOWED_NUMPY_REAL_TYPES = (
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
)
_ALLOWED_NUMPY_INT_TYPES = (
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
)


def _is_exact_real_scalar(val: object) -> bool:
    t = type(val)
    if t is float or t is int:
        return True
    return t in _ALLOWED_NUMPY_REAL_TYPES


def _is_exact_int_scalar(val: object) -> bool:
    t = type(val)
    if t is int:
        return True
    return t in _ALLOWED_NUMPY_INT_TYPES


def _strict_float(
    val: object,
    field_name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    max_abs: float = _MAX_GEOM_MAG_MM,
    require_plain_float: bool = False,
) -> float:
    if require_plain_float:
        if type(val) is not float:
            raise DrillKeyQCError(f"{field_name}: INVALID_SCALAR_TYPE")
    elif not _is_exact_real_scalar(val):
        raise DrillKeyQCError(f"{field_name}: INVALID_SCALAR_TYPE")
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise DrillKeyQCError(f"{field_name}: NON_FINITE_OR_OVERFLOW_SCALAR") from None
    if not math.isfinite(out) or abs(out) > max_abs:
        raise DrillKeyQCError(f"{field_name}: NON_FINITE_OR_OVERFLOW_SCALAR")
    if not allow_negative:
        if allow_zero:
            if out < 0.0:
                raise DrillKeyQCError(f"{field_name}: NEGATIVE_VALUE_FORBIDDEN")
        elif out <= 0.0:
            raise DrillKeyQCError(f"{field_name}: NON_POSITIVE_VALUE_FORBIDDEN")
    return 0.0 if out == 0.0 else out


def _coerce_vec3(
    vec: object,
    field_name: str,
    *,
    require_plain_tuple: bool = False,
) -> Tuple[float, float, float]:
    t = type(vec)
    if require_plain_tuple:
        if t is not tuple or len(vec) != 3:  # type: ignore[arg-type]
            raise DrillKeyQCError(f"{field_name}: INVALID_VEC3_TUPLE")
        items = vec  # type: ignore[assignment]
        return (
            _strict_float(
                items[0], f"{field_name}[0]", allow_zero=True, allow_negative=True, require_plain_float=True
            ),
            _strict_float(
                items[1], f"{field_name}[1]", allow_zero=True, allow_negative=True, require_plain_float=True
            ),
            _strict_float(
                items[2], f"{field_name}[2]", allow_zero=True, allow_negative=True, require_plain_float=True
            ),
        )

    if t is np.ndarray:
        arr = vec  # type: ignore[assignment]
        if arr.ndim != 1 or arr.shape != (3,) or arr.dtype == np.dtype(bool) or arr.dtype.kind not in "fiu":
            raise DrillKeyQCError(f"{field_name}: INVALID_VEC3_ARRAY")
        raw_list = [arr[0], arr[1], arr[2]]
    elif t is tuple or t is list:
        if len(vec) != 3:  # type: ignore[arg-type]
            raise DrillKeyQCError(f"{field_name}: INVALID_VEC3_LENGTH")
        raw_list = [vec[0], vec[1], vec[2]]  # type: ignore[index]
    else:
        raise DrillKeyQCError(f"{field_name}: INVALID_VEC3_CONTAINER")

    return (
        _strict_float(raw_list[0], f"{field_name}[0]", allow_zero=True, allow_negative=True),
        _strict_float(raw_list[1], f"{field_name}[1]", allow_zero=True, allow_negative=True),
        _strict_float(raw_list[2], f"{field_name}[2]", allow_zero=True, allow_negative=True),
    )


def _normalize_unit_vec3(
    vec: object,
    field_name: str,
    *,
    require_already_unit: bool = False,
) -> Tuple[float, float, float]:
    x, y, z = _coerce_vec3(vec, field_name, require_plain_tuple=require_already_unit)
    norm = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(norm) or norm <= _MIN_AXIS_NORM or norm > _MAX_GEOM_MAG_MM:
        raise DrillKeyQCError(f"{field_name}: DEGENERATE_AXIS_VECTOR")
    if require_already_unit:
        if abs(norm - 1.0) > _UNIT_NORM_TOL:
            raise DrillKeyQCError(f"{field_name}: NON_UNIT_AXIS_VECTOR")
        return (x, y, z)
    if abs(norm - 1.0) <= 1e-15:
        return (x, y, z)
    ux, uy, uz = x / norm, y / norm, z / norm
    return (
        0.0 if ux == 0.0 else float(ux),
        0.0 if uy == 0.0 else float(uy),
        0.0 if uz == 0.0 else float(uz),
    )


def _dec_frac(val: float) -> Fraction:
    """Exact decimal rational conversion of a finite IEEE-754 float."""
    return Fraction(str(float(val)))


def _boundary_tol(thr: float) -> float:
    """Scale-aware ULP boundary tolerance for 3D float64 coordinate-derived metrics (SE(3) 1000 mm safe)."""
    return _BOUNDARY_TOL_REL * max(1.0, abs(float(thr)))


def _clean_3d_metric(val: float) -> float:
    """Validate finiteness and normalize -0.0 -> 0.0 without artificial stair-step quantization."""
    out = float(val)
    if not math.isfinite(out):
        raise DrillKeyQCError("metric: NON_FINITE_COMPUTED_METRIC")
    return 0.0 if out == 0.0 else out


@dataclass(frozen=True)
class GuidedHandpieceStackSpec:
    """Explicit guided drill-key + drill + contra-angle handpiece stack geometry in ``CBCT_LPS`` (mm).

    Zero hardcoded clinical defaults: all kit dimensions must be supplied explicitly by the caller
    (only ``drill_stop_thickness_mm`` defaults to ``0.0`` when no external drill-stop collar is used).
    """

    site_id: str
    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    sleeve_offset_mm: float
    sleeve_height_mm: float
    drill_key_height_mm: float
    drill_key_outer_radius_mm: float
    drill_total_length_mm: float
    handpiece_head_height_mm: float
    handpiece_head_radius_mm: float
    drill_stop_thickness_mm: float = 0.0

    def __post_init__(self) -> None:
        raw = _ORIG_VALIDATE_DC_DICT(
            self,
            _STACK_SPEC_FIELDS,
            label="stack_spec",
            expected_type=_ORIG_STACK_CLS,
        )
        clean_id = _ORIG_VALIDATE_CLEAN_ID(
            raw["site_id"],
            field_name="site_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
        plat = _coerce_vec3(raw["platform_lps"], "platform_lps")
        axis = _normalize_unit_vec3(raw["axis_lps"], "axis_lps")
        s_off = _strict_float(raw["sleeve_offset_mm"], "sleeve_offset_mm")
        s_h = _strict_float(raw["sleeve_height_mm"], "sleeve_height_mm")
        if _dec_frac(s_h) > _dec_frac(s_off):
            raise DrillKeyQCError("sleeve_height_mm: EXCEEDS_SLEEVE_OFFSET_BELOW_PLATFORM")
        k_h = _strict_float(raw["drill_key_height_mm"], "drill_key_height_mm", allow_zero=True)
        k_r = _strict_float(raw["drill_key_outer_radius_mm"], "drill_key_outer_radius_mm")
        d_len = _strict_float(raw["drill_total_length_mm"], "drill_total_length_mm")
        hp_h = _strict_float(raw["handpiece_head_height_mm"], "handpiece_head_height_mm")
        hp_r = _strict_float(raw["handpiece_head_radius_mm"], "handpiece_head_radius_mm")
        stop_h = _strict_float(raw["drill_stop_thickness_mm"], "drill_stop_thickness_mm", allow_zero=True)

        object.__setattr__(self, "site_id", clean_id)
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "axis_lps", axis)
        object.__setattr__(self, "sleeve_offset_mm", s_off)
        object.__setattr__(self, "sleeve_height_mm", s_h)
        object.__setattr__(self, "drill_key_height_mm", k_h)
        object.__setattr__(self, "drill_key_outer_radius_mm", k_r)
        object.__setattr__(self, "drill_total_length_mm", d_len)
        object.__setattr__(self, "handpiece_head_height_mm", hp_h)
        object.__setattr__(self, "handpiece_head_radius_mm", hp_r)
        object.__setattr__(self, "drill_stop_thickness_mm", stop_h)

    def validate(self) -> None:
        _ORIG_VALIDATE_STACK_FN(self)


_ORIG_STACK_CLS = GuidedHandpieceStackSpec
_STACK_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(GuidedHandpieceStackSpec))


def _validate_stack_spec_dict(spec: object) -> Dict[str, object]:
    raw = _ORIG_VALIDATE_DC_DICT(
        spec,
        _STACK_SPEC_FIELDS,
        label="stack_spec",
        expected_type=_ORIG_STACK_CLS,
    )
    _ORIG_VALIDATE_CLEAN_ID(
        raw["site_id"],
        field_name="site_id",
        ascii_only=False,
        max_len=128,
        allow_iso_utc=False,
    )
    _coerce_vec3(raw["platform_lps"], "platform_lps", require_plain_tuple=True)
    _normalize_unit_vec3(raw["axis_lps"], "axis_lps", require_already_unit=True)
    s_off = _strict_float(raw["sleeve_offset_mm"], "sleeve_offset_mm", require_plain_float=True)
    s_h = _strict_float(raw["sleeve_height_mm"], "sleeve_height_mm", require_plain_float=True)
    if _dec_frac(s_h) > _dec_frac(s_off):
        raise DrillKeyQCError("sleeve_height_mm: EXCEEDS_SLEEVE_OFFSET_BELOW_PLATFORM")
    _strict_float(
        raw["drill_key_height_mm"], "drill_key_height_mm", allow_zero=True, require_plain_float=True
    )
    _strict_float(
        raw["drill_key_outer_radius_mm"], "drill_key_outer_radius_mm", require_plain_float=True
    )
    _strict_float(raw["drill_total_length_mm"], "drill_total_length_mm", require_plain_float=True)
    _strict_float(
        raw["handpiece_head_height_mm"], "handpiece_head_height_mm", require_plain_float=True
    )
    _strict_float(
        raw["handpiece_head_radius_mm"], "handpiece_head_radius_mm", require_plain_float=True
    )
    _strict_float(
        raw["drill_stop_thickness_mm"],
        "drill_stop_thickness_mm",
        allow_zero=True,
        require_plain_float=True,
    )
    return raw


_ORIG_VALIDATE_STACK_FN = _validate_stack_spec_dict


@dataclass(frozen=True)
class MouthOpeningClearanceThresholds:
    """Caller-supplied patient mouth-opening and adjacent-tooth clearance thresholds (zero defaults)."""

    available_inter_arch_opening_mm: float
    min_opening_margin_mm: float
    min_adjacent_tooth_clearance_mm: float
    max_insertion_tilt_for_key_deg: float

    def __post_init__(self) -> None:
        raw = _ORIG_VALIDATE_DC_DICT(
            self,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=_ORIG_THR_CLS,
        )
        avail = _strict_float(
            raw["available_inter_arch_opening_mm"], "available_inter_arch_opening_mm"
        )
        min_margin = _strict_float(
            raw["min_opening_margin_mm"], "min_opening_margin_mm", allow_zero=True
        )
        min_adj = _strict_float(
            raw["min_adjacent_tooth_clearance_mm"],
            "min_adjacent_tooth_clearance_mm",
            allow_zero=True,
        )
        max_tilt = _strict_float(
            raw["max_insertion_tilt_for_key_deg"],
            "max_insertion_tilt_for_key_deg",
            allow_zero=True,
            max_abs=90.0,
        )
        object.__setattr__(self, "available_inter_arch_opening_mm", avail)
        object.__setattr__(self, "min_opening_margin_mm", min_margin)
        object.__setattr__(self, "min_adjacent_tooth_clearance_mm", min_adj)
        object.__setattr__(self, "max_insertion_tilt_for_key_deg", max_tilt)

    def validate(self) -> None:
        _ORIG_VALIDATE_THR_FN(self)


_ORIG_THR_CLS = MouthOpeningClearanceThresholds
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(MouthOpeningClearanceThresholds))


def _validate_thresholds_dict(thr: object) -> Dict[str, object]:
    raw = _ORIG_VALIDATE_DC_DICT(
        thr,
        _THRESHOLDS_FIELDS,
        label="thresholds",
        expected_type=_ORIG_THR_CLS,
    )
    _strict_float(
        raw["available_inter_arch_opening_mm"],
        "available_inter_arch_opening_mm",
        require_plain_float=True,
    )
    _strict_float(
        raw["min_opening_margin_mm"],
        "min_opening_margin_mm",
        allow_zero=True,
        require_plain_float=True,
    )
    _strict_float(
        raw["min_adjacent_tooth_clearance_mm"],
        "min_adjacent_tooth_clearance_mm",
        allow_zero=True,
        require_plain_float=True,
    )
    _strict_float(
        raw["max_insertion_tilt_for_key_deg"],
        "max_insertion_tilt_for_key_deg",
        allow_zero=True,
        max_abs=90.0,
        require_plain_float=True,
    )
    return raw


_ORIG_VALIDATE_THR_FN = _validate_thresholds_dict


def _compute_exact_stack_rationals(
    spec_dict: Dict[str, object],
    thr_dict: Dict[str, object],
) -> Tuple[Fraction, Fraction, Fraction, Fraction, Fraction]:
    f_off = _dec_frac(spec_dict["sleeve_offset_mm"])  # type: ignore[arg-type]
    f_key_h = _dec_frac(spec_dict["drill_key_height_mm"])  # type: ignore[arg-type]
    f_drill_len = _dec_frac(spec_dict["drill_total_length_mm"])  # type: ignore[arg-type]
    f_hp_h = _dec_frac(spec_dict["handpiece_head_height_mm"])  # type: ignore[arg-type]
    f_stop_h = _dec_frac(spec_dict["drill_stop_thickness_mm"])  # type: ignore[arg-type]
    f_avail = _dec_frac(thr_dict["available_inter_arch_opening_mm"])  # type: ignore[arg-type]

    f_eng = f_off + f_key_h + f_drill_len + f_hp_h
    f_seat = f_off + f_key_h + f_stop_h + f_hp_h
    f_req = f_eng if f_eng >= f_seat else f_seat
    f_stack_min = f_off + f_key_h + f_stop_h
    f_margin = f_avail - f_req
    return f_eng, f_seat, f_req, f_stack_min, f_margin


@dataclass(frozen=True)
class GuidedMouthOpeningAndKeyQC:
    """Self-verifying guided mouth-opening, drill-key, and contra-angle handpiece clearance QC result."""

    site_id: str
    stack_spec: GuidedHandpieceStackSpec
    thresholds: MouthOpeningClearanceThresholds
    engagement_height_mm: float
    seated_height_mm: float
    required_entry_height_mm: float
    stack_minimum_drill_length_mm: float
    opening_margin_mm: float
    drill_key_min_clearance_mm: Optional[float]
    handpiece_min_clearance_mm: Optional[float]
    key_insertion_tilt_deg: Optional[float]
    adjacent_mesh_evaluated: bool
    mesh_topology_valid: bool
    passed: bool
    status: str
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True
    drill_key_solid_overlap: bool = False
    handpiece_solid_overlap: bool = False
    adjacent_mesh_scope: str = "not_evaluated"

    def __post_init__(self) -> None:
        _ORIG_VALIDATE_QC_FN(self)

    def validate(self) -> None:
        """Enforce strict dataclass ``__dict__``, PHI/F06 hygiene, closed reason codes, and exact kinematics."""
        _ORIG_VALIDATE_QC_FN(self)

    def to_clean_dict(self) -> Dict[str, Any]:
        """Serialize to a verified, PHI-free, ``allow_nan=False`` JSON-ready plain ``dict``."""
        raw = _ORIG_VALIDATE_QC_FN(self)
        payload: Dict[str, Any] = {
            "site_id": raw["site_id"],
            "frame": raw["frame"],
            "engagement_height_mm": raw["engagement_height_mm"],
            "seated_height_mm": raw["seated_height_mm"],
            "required_entry_height_mm": raw["required_entry_height_mm"],
            "stack_minimum_drill_length_mm": raw["stack_minimum_drill_length_mm"],
            "opening_margin_mm": raw["opening_margin_mm"],
            "drill_key_min_clearance_mm": raw["drill_key_min_clearance_mm"],
            "handpiece_min_clearance_mm": raw["handpiece_min_clearance_mm"],
            "drill_key_solid_overlap": raw["drill_key_solid_overlap"],
            "handpiece_solid_overlap": raw["handpiece_solid_overlap"],
            "adjacent_mesh_scope": raw["adjacent_mesh_scope"],
            "key_insertion_tilt_deg": raw["key_insertion_tilt_deg"],
            "adjacent_mesh_evaluated": raw["adjacent_mesh_evaluated"],
            "mesh_topology_valid": raw["mesh_topology_valid"],
            "passed": raw["passed"],
            "status": raw["status"],
            "failure_reasons": list(raw["failure_reasons"]),  # type: ignore[arg-type]
            "evidence_tier": raw["evidence_tier"],
            "review_mode": raw["review_mode"],
            "requires_doctor_confirmation": raw["requires_doctor_confirmation"],
            "phi_free": raw["phi_free"],
        }
        _ORIG_VALIDATE_NESTED(payload)
        return payload


_ORIG_QC_CLS = GuidedMouthOpeningAndKeyQC
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(GuidedMouthOpeningAndKeyQC))


def _validate_qc_instance(qc_obj: object) -> Dict[str, object]:
    raw = _ORIG_VALIDATE_DC_DICT(
        qc_obj,
        _QC_FIELDS,
        label="qc",
        expected_type=_ORIG_QC_CLS,
    )
    clean_site = _ORIG_VALIDATE_CLEAN_ID(
        raw["site_id"],
        field_name="site_id",
        ascii_only=False,
        max_len=128,
        allow_iso_utc=False,
    )

    spec_dict = _ORIG_VALIDATE_STACK_FN(raw["stack_spec"])
    thr_dict = _ORIG_VALIDATE_THR_FN(raw["thresholds"])

    if clean_site != spec_dict["site_id"]:
        raise DrillKeyQCError("site_id: MISMATCH_WITH_STACK_SPEC_SITE_ID")

    reasons = _ORIG_VALIDATE_REASONS(
        raw["failure_reasons"],
        ALLOWED_FAILURE_REASONS,
        field_name="failure_reasons",
    )

    for bfield in (
        "adjacent_mesh_evaluated",
        "mesh_topology_valid",
        "drill_key_solid_overlap",
        "handpiece_solid_overlap",
        "passed",
        "requires_doctor_confirmation",
        "phi_free",
    ):
        if type(raw[bfield]) is not bool:
            raise DrillKeyQCError(f"{bfield}: INVALID_BOOL_TYPE")

    mesh_scope = raw["adjacent_mesh_scope"]
    if type(mesh_scope) is not str or mesh_scope not in ALLOWED_ADJACENT_MESH_SCOPES:
        raise DrillKeyQCError("adjacent_mesh_scope: INVALID_MESH_SCOPE")

    if raw["requires_doctor_confirmation"] is not True:
        raise DrillKeyQCError("requires_doctor_confirmation: MUST_BE_TRUE")
    if raw["phi_free"] is not True:
        raise DrillKeyQCError("phi_free: MUST_BE_TRUE")
    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise DrillKeyQCError("frame: MUST_BE_CBCT_LPS")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise DrillKeyQCError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise DrillKeyQCError("review_mode: MUST_BE_DRAFT_AI")
    if type(raw["status"]) is not str or raw["status"] not in ("PASS", "FAIL"):
        raise DrillKeyQCError("status: INVALID_STATUS_VALUE")

    f_eng, f_seat, f_req, f_stack_min, f_margin = _compute_exact_stack_rationals(
        spec_dict, thr_dict
    )
    exp_eng = 0.0 if float(f_eng) == 0.0 else float(f_eng)
    exp_seat = 0.0 if float(f_seat) == 0.0 else float(f_seat)
    exp_req = 0.0 if float(f_req) == 0.0 else float(f_req)
    exp_stack_min = 0.0 if float(f_stack_min) == 0.0 else float(f_stack_min)
    exp_margin = 0.0 if float(f_margin) == 0.0 else float(f_margin)

    eng = _strict_float(raw["engagement_height_mm"], "engagement_height_mm", require_plain_float=True)
    seat = _strict_float(raw["seated_height_mm"], "seated_height_mm", require_plain_float=True)
    req = _strict_float(raw["required_entry_height_mm"], "required_entry_height_mm", require_plain_float=True)
    stack_min = _strict_float(
        raw["stack_minimum_drill_length_mm"],
        "stack_minimum_drill_length_mm",
        require_plain_float=True,
    )
    margin = _strict_float(
        raw["opening_margin_mm"],
        "opening_margin_mm",
        allow_zero=True,
        allow_negative=True,
        max_abs=4.0 * _MAX_GEOM_MAG_MM,
        require_plain_float=True,
    )

    if (
        eng != exp_eng
        or seat != exp_seat
        or req != exp_req
        or stack_min != exp_stack_min
        or margin != exp_margin
    ):
        raise DrillKeyQCError("qc: STACK_HEIGHT_OR_MARGIN_TAMPERED")

    adj_eval = bool(raw["adjacent_mesh_evaluated"])
    topo_ok = bool(raw["mesh_topology_valid"])
    key_ov = bool(raw["drill_key_solid_overlap"])
    hp_ov = bool(raw["handpiece_solid_overlap"])
    key_clr_raw = raw["drill_key_min_clearance_mm"]
    hp_clr_raw = raw["handpiece_min_clearance_mm"]

    key_clr: Optional[float] = None
    hp_clr: Optional[float] = None
    if not adj_eval:
        if (
            not topo_ok
            or key_clr_raw is not None
            or hp_clr_raw is not None
            or key_ov
            or hp_ov
            or mesh_scope != "not_evaluated"
        ):
            raise DrillKeyQCError("qc: UNEVALUATED_MESH_FIELDS_INCONSISTENT")
    elif not topo_ok:
        if (
            key_clr_raw is not None
            or hp_clr_raw is not None
            or key_ov
            or hp_ov
            or mesh_scope != "invalid_topology"
        ):
            raise DrillKeyQCError("qc: INVALID_TOPOLOGY_MUST_NOT_HAVE_CLEARANCES")
    else:
        if mesh_scope not in ("closed_solid", "open_surface_only", "mixed_closed_and_open"):
            raise DrillKeyQCError("qc: EVALUATED_MESH_SCOPE_INCONSISTENT")
        if key_clr_raw is None or hp_clr_raw is None:
            raise DrillKeyQCError("qc: MISSING_ADJACENT_CLEARANCES")
        key_clr = _strict_float(
            key_clr_raw,
            "drill_key_min_clearance_mm",
            allow_zero=True,
            allow_negative=True,
            max_abs=4.0 * _MAX_GEOM_MAG_MM,
            require_plain_float=True,
        )
        hp_clr = _strict_float(
            hp_clr_raw,
            "handpiece_min_clearance_mm",
            allow_zero=True,
            allow_negative=True,
            max_abs=4.0 * _MAX_GEOM_MAG_MM,
            require_plain_float=True,
        )
        key_r = float(spec_dict["drill_key_outer_radius_mm"])  # type: ignore[arg-type]
        key_h = float(spec_dict["drill_key_height_mm"])  # type: ignore[arg-type]
        hp_r = float(spec_dict["handpiece_head_radius_mm"])  # type: ignore[arg-type]
        f_dl_b = _dec_frac(spec_dict["drill_total_length_mm"])  # type: ignore[arg-type]
        f_stop_b = _dec_frac(spec_dict["drill_stop_thickness_mm"])  # type: ignore[arg-type]
        f_hph_b = _dec_frac(spec_dict["handpiece_head_height_mm"])  # type: ignore[arg-type]
        hp_span = float(abs(f_dl_b - f_stop_b) + f_hph_b)
        key_lb = -min(key_r, 0.5 * key_h) - 1e-9 if key_h > 0.0 else -1e-9
        hp_lb = -min(hp_r, 0.5 * hp_span) - 1e-9 if hp_span > 0.0 else -1e-9
        if key_clr < key_lb or hp_clr < hp_lb:
            raise DrillKeyQCError("qc: CLEARANCE_BELOW_PHYSICAL_CYLINDER_BOUND")
        if (key_clr < -1e-9 and not key_ov) or (key_clr > 1e-9 and key_ov):
            raise DrillKeyQCError("qc: DRILL_KEY_SOLID_OVERLAP_WITNESS_INCONSISTENT")
        if (hp_clr < -1e-9 and not hp_ov) or (hp_clr > 1e-9 and hp_ov):
            raise DrillKeyQCError("qc: HANDPIECE_SOLID_OVERLAP_WITNESS_INCONSISTENT")
        if mesh_scope == "open_surface_only":
            if (key_clr >= 0.0 and key_ov) or (hp_clr >= 0.0 and hp_ov):
                raise DrillKeyQCError("qc: OPEN_SURFACE_CANNOT_CLAIM_ENCLOSED_SOLID_OVERLAP")

    tilt_raw = raw["key_insertion_tilt_deg"]
    tilt_deg: Optional[float] = None
    if tilt_raw is not None:
        tilt_deg = _strict_float(
            tilt_raw,
            "key_insertion_tilt_deg",
            allow_zero=True,
            allow_negative=False,
            max_abs=180.0,
            require_plain_float=True,
        )

    f_min_margin = _dec_frac(thr_dict["min_opening_margin_mm"])  # type: ignore[arg-type]
    min_adj_mm = float(thr_dict["min_adjacent_tooth_clearance_mm"])  # type: ignore[arg-type]
    max_tilt_deg = float(thr_dict["max_insertion_tilt_for_key_deg"])  # type: ignore[arg-type]
    f_drill_len = _dec_frac(spec_dict["drill_total_length_mm"])  # type: ignore[arg-type]
    adj_tol = _boundary_tol(min_adj_mm)
    tilt_tol = _boundary_tol(max_tilt_deg)

    exp_reasons: List[str] = []
    if f_margin < 0:
        exp_reasons.append("MOUTH_OPENING_INSUFFICIENT")
    if f_margin < f_min_margin:
        exp_reasons.append("OPENING_MARGIN_BELOW_MIN")
    if adj_eval and topo_ok and key_clr is not None and (key_ov or key_clr < min_adj_mm - adj_tol):
        exp_reasons.append("DRILL_KEY_ADJACENT_COLLISION")
    if adj_eval and topo_ok and hp_clr is not None and (hp_ov or hp_clr < min_adj_mm - adj_tol):
        exp_reasons.append("HANDPIECE_ADJACENT_COLLISION")
    if f_drill_len < f_stack_min:
        exp_reasons.append("DRILL_LENGTH_BELOW_STACK_MINIMUM")
    if tilt_deg is not None and tilt_deg > max_tilt_deg + tilt_tol:
        exp_reasons.append("KEY_INSERTION_TILT_EXCEEDED")
    if adj_eval and not topo_ok:
        exp_reasons.append("MESH_TOPOLOGY_INVALID")

    exp_tuple = tuple(exp_reasons)
    exp_passed = len(exp_tuple) == 0
    exp_status = "PASS" if exp_passed else "FAIL"

    if reasons != exp_tuple or raw["passed"] is not exp_passed or raw["status"] != exp_status:
        raise DrillKeyQCError("qc: VERDICT_OR_FAILURE_REASONS_TAMPERED")
    return raw


_ORIG_VALIDATE_QC_FN = _validate_qc_instance


# ---------------------------------------------------------------------------
# Strict Adjacent-Teeth Mesh Array & Topology Validation
# ---------------------------------------------------------------------------


def _coerce_strict_vertices_2d(vertices_lps: object) -> np.ndarray:
    t = type(vertices_lps)
    if t is np.ndarray:
        arr = vertices_lps  # type: ignore[assignment]
        if arr.dtype == np.dtype(bool) or arr.dtype.kind not in "fiu":
            raise DrillKeyQCError("adjacent_teeth_vertices_lps: INVALID_VERTEX_DTYPE")
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise DrillKeyQCError("adjacent_teeth_vertices_lps: INVALID_VERTEX_SHAPE")
        v = np.asarray(arr, dtype=np.float64)
    elif t is list or t is tuple:
        rows: List[Tuple[float, float, float]] = []
        for idx, row in enumerate(vertices_lps):  # type: ignore[arg-type]
            rows.append(_coerce_vec3(row, f"adjacent_teeth_vertices_lps[{idx}]"))
        if not rows:
            return np.empty((0, 3), dtype=np.float64)
        v = np.asarray(rows, dtype=np.float64)
    else:
        raise DrillKeyQCError("adjacent_teeth_vertices_lps: INVALID_VERTEX_CONTAINER")

    if not np.all(np.isfinite(v)):
        raise DrillKeyQCError("adjacent_teeth_vertices_lps: NON_FINITE_VERTEX_COORDINATE")
    if v.size > 0 and float(np.max(np.abs(v))) > _MAX_GEOM_MAG_MM:
        raise DrillKeyQCError("adjacent_teeth_vertices_lps: VERTEX_COORDINATE_OVERFLOW")
    return np.ascontiguousarray(v, dtype=np.float64)


def _coerce_strict_faces_2d(faces: object) -> np.ndarray:
    t = type(faces)
    if t is np.ndarray:
        arr = faces  # type: ignore[assignment]
        if arr.dtype == np.dtype(bool) or arr.dtype.kind not in "iu":
            raise DrillKeyQCError("adjacent_teeth_faces: INVALID_FACE_DTYPE")
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise DrillKeyQCError("adjacent_teeth_faces: INVALID_FACE_SHAPE")
        if arr.dtype == np.dtype(np.uint64) and arr.size > 0 and int(arr.max()) > (2**63 - 1):
            raise DrillKeyQCError("adjacent_teeth_faces: FACE_INDEX_OVERFLOW")
        return np.ascontiguousarray(arr, dtype=np.int64)
    if t is list or t is tuple:
        rows: List[Tuple[int, int, int]] = []
        for idx, row in enumerate(faces):  # type: ignore[arg-type]
            rt = type(row)
            if rt is np.ndarray:
                if row.ndim != 1 or row.shape != (3,) or row.dtype == np.dtype(bool) or row.dtype.kind not in "iu":
                    raise DrillKeyQCError(f"adjacent_teeth_faces[{idx}]: INVALID_FACE_ROW")
                r_items = [row[0], row[1], row[2]]
            elif rt is list or rt is tuple:
                if len(row) != 3:
                    raise DrillKeyQCError(f"adjacent_teeth_faces[{idx}]: INVALID_FACE_ROW_LENGTH")
                r_items = [row[0], row[1], row[2]]
            else:
                raise DrillKeyQCError(f"adjacent_teeth_faces[{idx}]: INVALID_FACE_ROW_CONTAINER")
            tri_ints: List[int] = []
            for c_idx, val in enumerate(r_items):
                if not _is_exact_int_scalar(val):
                    raise DrillKeyQCError(f"adjacent_teeth_faces[{idx}][{c_idx}]: INVALID_FACE_INDEX_TYPE")
                ival = int(val)
                if abs(ival) > (2**62):
                    raise DrillKeyQCError(f"adjacent_teeth_faces[{idx}][{c_idx}]: FACE_INDEX_OVERFLOW")
                tri_ints.append(ival)
            rows.append((tri_ints[0], tri_ints[1], tri_ints[2]))
        if not rows:
            return np.empty((0, 3), dtype=np.int64)
        return np.ascontiguousarray(np.asarray(rows, dtype=np.int64), dtype=np.int64)
    raise DrillKeyQCError("adjacent_teeth_faces: INVALID_FACE_CONTAINER")


def _analyze_adjacent_mesh_topology(
    v: np.ndarray,
    f: np.ndarray,
) -> Tuple[bool, np.ndarray, np.ndarray, List[np.ndarray], bool]:
    """Verify open/closed 2-manifold topology and extract welded outward closed components + open-surface flag."""
    empty_v = np.empty((0, 3), dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)
    n_v = int(len(v))
    n_f = int(len(f))
    if n_v < 3 or n_f < 1:
        return False, empty_v, zero3, [], False
    if int(f.min()) < 0 or int(f.max()) >= n_v:
        return False, empty_v, zero3, [], False

    # Recenter referenced vertices in float64 (SE(3) 1000 mm invariant) and weld coincident vertices
    # (<= 1e-9 * max(1, scale)) so unwelded STL-soup inverted/duplicate/closed meshes are resolved cleanly.
    used_v, f_inv = np.unique(f, return_inverse=True)
    pts_used = v[used_v]
    origin = np.mean(pts_used, axis=0)
    origin = origin + np.mean(pts_used - origin, axis=0)
    v_w = np.ascontiguousarray(pts_used - origin[None, :], dtype=np.float64)
    if not np.all(np.isfinite(v_w)):
        return False, empty_v, zero3, [], False
    f_w = np.ascontiguousarray(f_inv.reshape(-1, 3), dtype=np.int64)
    n_u = int(len(v_w))

    scale = max(1.0, float(np.max(np.linalg.norm(v_w, axis=1)))) if len(v_w) > 0 else 1.0
    weld_tol = 1e-9 * scale
    if n_u > 1:
        tree = cKDTree(v_w)
        try:
            pairs = tree.query_pairs(r=weld_tol, output_type="ndarray")
        except TypeError:
            pairs_set = tree.query_pairs(r=weld_tol)
            pairs = (
                np.asarray(list(pairs_set), dtype=np.int64).reshape(-1, 2)
                if pairs_set
                else np.empty((0, 2), dtype=np.int64)
            )
        if len(pairs) > 0:
            p_rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
            p_cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
            g = csr_matrix((np.ones(len(p_rows), dtype=np.int8), (p_rows, p_cols)), shape=(n_u, n_u))
            n_welded, v_map = connected_components(g, directed=False)
            v_sum = np.zeros((int(n_welded), 3), dtype=np.float64)
            np.add.at(v_sum, v_map, v_w)
            v_cnt = np.bincount(v_map, minlength=int(n_welded)).astype(np.float64)
            v_w = np.ascontiguousarray(v_sum / v_cnt[:, None], dtype=np.float64)
            f_w = np.ascontiguousarray(v_map[f_w], dtype=np.int64)

    # Reject duplicate vertex-triple faces (catches unwelded duplicate faces & 2-face zero-volume pancakes).
    if len(np.unique(np.sort(f_w, axis=1), axis=0)) < n_f:
        return False, empty_v, zero3, [], False

    try:
        topo = mesh_topology_report(v_w, f_w, area_tol_mm2=_FACE_AREA_TOL_MM2)
    except MeshOpsError:
        return False, empty_v, zero3, [], False

    if (
        topo.n_index_degenerate_faces > 0
        or topo.n_zero_area_faces > 0
        or topo.n_nonmanifold_edges > 0
        or topo.n_inconsistent_edges > 0
        or topo.n_pinch_vertices > 0
        or topo.n_nonmanifold_vertices > 0
    ):
        return False, empty_v, zero3, [], False

    # Reject scale-relative collinear sliver triangles as well.
    p0, p1, p2 = v_w[f_w[:, 0]], v_w[f_w[:, 1]], v_w[f_w[:, 2]]
    ab = p1 - p0
    ac = p2 - p0
    bc = p2 - p1
    with np.errstate(over="ignore", invalid="ignore"):
        twice_area = np.linalg.norm(np.cross(ab, ac), axis=1)
        max_edge = np.maximum(
            np.maximum(np.linalg.norm(ab, axis=1), np.linalg.norm(ac, axis=1)),
            np.linalg.norm(bc, axis=1),
        )
    if not (np.all(np.isfinite(twice_area)) and np.all(np.isfinite(max_edge))):
        return False, empty_v, zero3, [], False
    if np.any(twice_area <= 1e-12 * max_edge * max_edge):
        return False, empty_v, zero3, [], False

    # Extract every closed 2-manifold edge-connected component and verify positive outward signed volume
    # (so an inverted closed tooth shell cannot hide beside an open IOS surface patch).
    closed_components: List[np.ndarray] = []
    has_open_surfaces = n_f < 4
    if n_f >= 4:
        e01 = np.sort(f_w[:, [0, 1]], axis=1)
        e12 = np.sort(f_w[:, [1, 2]], axis=1)
        e20 = np.sort(f_w[:, [2, 0]], axis=1)
        edges_all = np.concatenate([e01, e12, e20], axis=0)
        face_ids_all = np.tile(np.arange(n_f, dtype=np.int64), 3)
        order = np.lexsort((edges_all[:, 1], edges_all[:, 0]))
        sorted_edges = edges_all[order]
        diff_mask = np.empty(len(sorted_edges), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = (sorted_edges[1:, 0] != sorted_edges[:-1, 0]) | (
            sorted_edges[1:, 1] != sorted_edges[:-1, 1]
        )
        run_starts = np.flatnonzero(diff_mask)
        run_counts = np.diff(np.append(run_starts, len(order)))
        sorted_fids = face_ids_all[order]

        open_face = np.zeros(n_f, dtype=bool)
        for st, cnt in zip(run_starts[run_counts != 2].tolist(), run_counts[run_counts != 2].tolist()):
            open_face[sorted_fids[st : st + cnt]] = True
        has_open_surfaces = bool(np.any(open_face))

        cnt2_starts = run_starts[run_counts == 2]
        if len(cnt2_starts) > 0:
            fa = sorted_fids[cnt2_starts]
            fb = sorted_fids[cnt2_starts + 1]
            rows = np.concatenate([fa, fb])
            cols = np.concatenate([fb, fa])
            adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
            n_comp, comp_labels = connected_components(adj, directed=False)
            for cid in range(int(n_comp)):
                c_mask = comp_labels == cid
                if np.any(open_face[c_mask]):
                    has_open_surfaces = True
                    continue
                cf = f_w[c_mask]
                if len(cf) < 4:
                    has_open_surfaces = True
                    continue
                c_vidx = np.unique(cf)
                c_origin = np.mean(v_w[c_vidx], axis=0)
                c_origin = c_origin + np.mean(v_w[c_vidx] - c_origin, axis=0)
                a_c = v_w[cf[:, 0]] - c_origin
                b_c = v_w[cf[:, 1]] - c_origin
                c_c = v_w[cf[:, 2]] - c_origin
                vol6 = math.fsum(np.einsum("ij,ij->i", a_c, np.cross(b_c, c_c)).tolist())
                if not math.isfinite(vol6) or vol6 <= 0.0:
                    return False, empty_v, zero3, [], False
                closed_components.append(np.ascontiguousarray(cf, dtype=np.int64))
        else:
            has_open_surfaces = True

    return True, v_w, origin, closed_components, has_open_surfaces


def _check_adjacent_mesh_topology(v: np.ndarray, f: np.ndarray) -> bool:
    """Verify open or closed 2-manifold surface topology + outward closed-component volumes (welding STL soups)."""
    return _analyze_adjacent_mesh_topology(v, f)[0]


# ---------------------------------------------------------------------------
# Continuous Exact 3D Triangle-to-Solid-Cylinder Signed Clearance Engine
# (Sutherland-Hodgman Axial Slab Clipping + Convex KKT Disk/Slab Minimization)
# ---------------------------------------------------------------------------


def _point_cylinder_sdf_single(
    q: np.ndarray,
    u_hat: np.ndarray,
    s_lo: float,
    s_hi: float,
    radius: float,
) -> float:
    s = float(np.dot(q, u_hat))
    r_vec = q - s * u_hat
    rho = float(np.linalg.norm(r_vec))
    if s_hi <= s_lo:
        return math.hypot(max(rho - radius, 0.0), abs(s - s_lo))
    d_rho = rho - radius
    d_s = max(s_lo - s, s - s_hi)
    return min(max(d_rho, d_s), 0.0) + math.hypot(max(d_rho, 0.0), max(d_s, 0.0))


def _points_cylinder_sdf_batch(
    pts: np.ndarray,
    u_hat: np.ndarray,
    s_lo: float,
    s_hi: float,
    radius: float,
) -> np.ndarray:
    s = pts @ u_hat
    r_vec = pts - s[:, None] * u_hat[None, :]
    rho = np.linalg.norm(r_vec, axis=1)
    if s_hi <= s_lo:
        return np.hypot(np.maximum(rho - radius, 0.0), np.abs(s - s_lo))
    d_rho = rho - radius
    d_s = np.maximum(s_lo - s, s - s_hi)
    return np.minimum(np.maximum(d_rho, d_s), 0.0) + np.hypot(
        np.maximum(d_rho, 0.0), np.maximum(d_s, 0.0)
    )


def _closest_point_on_triangle_3d(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact Voronoi-region projection of point ``p`` onto triangle ``(a, b, c)`` (Ericson §5.1.5)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b)

    denom = va + vb + vc
    if denom <= 0.0:
        return a
    v = vb / denom
    w = vc / denom
    return a + ab * v + ac * w


def _clip_poly_axial_halfspace(
    poly: List[Tuple[np.ndarray, np.ndarray, float]],
    u_hat: np.ndarray,
    bound: float,
    keep_ge: bool,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """Exact Sutherland-Hodgman clip of 3D polygon ``(q, r_vec, s)`` against ``s >= bound`` or ``s <= bound``."""
    if not poly:
        return []
    out: List[Tuple[np.ndarray, np.ndarray, float]] = []
    n = len(poly)
    for i in range(n):
        qa, _ra, sa = poly[i]
        qb, rb, sb = poly[(i + 1) % n]
        in_a = (sa >= bound) if keep_ge else (sa <= bound)
        in_b = (sb >= bound) if keep_ge else (sb <= bound)
        if in_a and in_b:
            out.append((qb, rb, sb))
        elif in_a and not in_b:
            denom = sb - sa
            t = 0.0 if denom == 0.0 else max(0.0, min(1.0, (bound - sa) / denom))
            qm = qa + t * (qb - qa)
            out.append((qm, qm - bound * u_hat, bound))
        elif not in_a and in_b:
            denom = sb - sa
            t = 0.0 if denom == 0.0 else max(0.0, min(1.0, (bound - sa) / denom))
            qm = qa + t * (qb - qa)
            out.append((qm, qm - bound * u_hat, bound))
            out.append((qb, rb, sb))
    return out


def _min_dist_origin_convex_poly_3d(poly_r: List[np.ndarray], u_hat: np.ndarray) -> float:
    """Exact SO(3)-invariant minimum Euclidean distance from 0 to convex polygon ``poly_r`` in ``u_hat^perp``."""
    m = len(poly_r)
    if m == 0:
        return math.inf
    clean: List[np.ndarray] = []
    for p in poly_r:
        if not clean:
            clean.append(p)
        else:
            diff = p - clean[-1]
            if float(np.dot(diff, diff)) > 1e-28:
                clean.append(p)
    while len(clean) > 1:
        diff_w = clean[-1] - clean[0]
        if float(np.dot(diff_w, diff_w)) <= 1e-28:
            clean.pop()
        else:
            break
    mc = len(clean)
    if mc == 1:
        return min(float(np.linalg.norm(p)) for p in poly_r)
    min_d = math.inf
    edges: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(mc):
        ra = clean[i]
        rb = clean[(i + 1) % mc]
        d = rb - ra
        dd = float(np.dot(d, d))
        if dd <= 1e-28:
            dist = float(np.linalg.norm(ra))
        else:
            t = max(0.0, min(1.0, -float(np.dot(ra, d)) / dd))
            dist = float(np.linalg.norm(ra + t * d))
        if dist < min_d:
            min_d = dist
        edges.append((ra, d))
    if mc >= 3:
        r0 = clean[0]
        area2 = 0.0
        for i in range(1, mc - 1):
            area2 += float(np.dot(np.cross(clean[i] - r0, clean[i + 1] - r0), u_hat))
        if abs(area2) > 0.0:
            sgn = 1.0 if area2 > 0.0 else -1.0
            if all(float(np.dot(np.cross(ra, d), u_hat)) * sgn > 0.0 for ra, d in edges):
                return 0.0
    return min_d


def _min_dist_segment_to_cap_disk(
    ra: np.ndarray,
    sa: float,
    rb: np.ndarray,
    sb: float,
    s_cap: float,
    radius: float,
) -> float:
    """Exact 1D convex minimum of distance from segment ``[(ra, sa), (rb, sb)]`` to cap disk ``{s=s_cap, rho<=radius}``."""
    dr = rb - ra
    ds = sb - sa
    a_coef = float(np.dot(dr, dr))
    b_coef = float(np.dot(ra, dr))
    c_coef = float(np.dot(ra, ra)) - radius * radius

    cuts: List[float] = [0.0, 1.0]
    if a_coef > 1e-28:
        disc = b_coef * b_coef - a_coef * c_coef
        if disc >= 0.0:
            sq = math.sqrt(max(0.0, disc))
            for root in ((-b_coef - sq) / a_coef, (-b_coef + sq) / a_coef):
                if 0.0 < root < 1.0:
                    cuts.append(root)
    cuts.sort()

    def _eval_dist(t_val: float) -> float:
        rho_t = float(np.linalg.norm(ra + t_val * dr))
        return math.hypot(max(rho_t - radius, 0.0), abs(sa + t_val * ds - s_cap))

    best = min(_eval_dist(c_val) for c_val in cuts)

    for k in range(len(cuts) - 1):
        u0, v0 = cuts[k], cuts[k + 1]
        if v0 - u0 <= 1e-15:
            continue
        t_mid = 0.5 * (u0 + v0)
        if float(np.linalg.norm(ra + t_mid * dr)) <= radius:
            # Inside rho <= radius, distance is linear |sa + t*ds - s_cap| -> minimum already at endpoints.
            continue

        def _half_deriv_sq(t_val: float) -> float:
            r_t = ra + t_val * dr
            rho_t = float(np.linalg.norm(r_t))
            if rho_t <= radius:
                return (sa + t_val * ds - s_cap) * ds
            return (1.0 - radius / rho_t) * float(np.dot(r_t, dr)) + (sa + t_val * ds - s_cap) * ds

        du = _half_deriv_sq(u0)
        dv = _half_deriv_sq(v0)
        if du < 0.0 < dv:
            lo, hi = u0, v0
            for _ in range(54):
                m_t = 0.5 * (lo + hi)
                if _half_deriv_sq(m_t) <= 0.0:
                    lo = m_t
                else:
                    hi = m_t
            best = min(best, _eval_dist(0.5 * (lo + hi)))
    return best


def _slice_poly_min_rho(
    poly: List[Tuple[np.ndarray, np.ndarray, float]],
    s0: float,
) -> float:
    """Exact minimum radial norm ``||r||`` along horizontal slice ``poly cap {s = s0}``."""
    pts_r: List[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        _qa, ra, sa = poly[i]
        _qb, rb, sb = poly[(i + 1) % n]
        if abs(sa - s0) <= 1e-14:
            pts_r.append(ra)
        if (sa < s0 < sb) or (sb < s0 < sa):
            t = (s0 - sa) / (sb - sa)
            pts_r.append(ra + t * (rb - ra))
    if not pts_r:
        return math.inf
    if len(pts_r) == 1:
        return float(np.linalg.norm(pts_r[0]))
    r0 = pts_r[0]
    r_far = max(pts_r, key=lambda x: float(np.dot(x - r0, x - r0)))
    r_other = max(pts_r, key=lambda x: float(np.dot(x - r_far, x - r_far)))
    d = r_other - r_far
    dd = float(np.dot(d, d))
    if dd <= 1e-28:
        return float(np.linalg.norm(r_far))
    t = max(0.0, min(1.0, -float(np.dot(r_far, d)) / dd))
    return float(np.linalg.norm(r_far + t * d))


def _exact_triangle_cylinder_signed_clearance(
    q0: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    u_hat: np.ndarray,
    s_lo: float,
    s_hi: float,
    radius: float,
) -> float:
    """Exact continuous minimum Euclidean signed clearance from 3D triangle ``(q0, q1, q2)`` to solid cylinder."""
    tri: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for q in (q0, q1, q2):
        sq = float(np.dot(q, u_hat))
        tri.append((q, q - sq * u_hat, sq))

    best = min(_point_cylinder_sdf_single(q, u_hat, s_lo, s_hi, radius) for q in (q0, q1, q2))

    n_vec = np.cross(q1 - q0, q2 - q0)
    n_norm = float(np.linalg.norm(n_vec))
    n_perp = n_vec - float(np.dot(n_vec, u_hat)) * u_hat
    n_perp_norm = float(np.linalg.norm(n_perp))

    # 1. Upper cap half-space: s >= s_hi
    poly_hi = _clip_poly_axial_halfspace(tri, u_hat, s_hi, True)
    if poly_hi:
        m_hi = len(poly_hi)
        for i in range(m_hi):
            _qa, ra, sa = poly_hi[i]
            _qb, rb, sb = poly_hi[(i + 1) % m_hi]
            best = min(best, _min_dist_segment_to_cap_disk(ra, sa, rb, sb, s_hi, radius))
        if n_perp_norm > 1e-14 * max(n_norm, 1e-30):
            r_dir = n_perp / n_perp_norm
            for sgn in (-1.0, 1.0):
                y_rim = s_hi * u_hat + (sgn * radius) * r_dir
                q_proj = _closest_point_on_triangle_3d(y_rim, q0, q1, q2)
                best = min(best, _point_cylinder_sdf_single(q_proj, u_hat, s_lo, s_hi, radius))
        else:
            rho_m = _min_dist_origin_convex_poly_3d([pt[1] for pt in poly_hi], u_hat)
            s_avg = sum(pt[2] for pt in poly_hi) / float(m_hi)
            best = min(best, math.hypot(max(rho_m - radius, 0.0), max(s_avg - s_hi, 0.0)))

    # 2. Lower cap half-space: s <= s_lo
    poly_lo = _clip_poly_axial_halfspace(tri, u_hat, s_lo, False)
    if poly_lo:
        m_lo = len(poly_lo)
        for i in range(m_lo):
            _qa, ra, sa = poly_lo[i]
            _qb, rb, sb = poly_lo[(i + 1) % m_lo]
            best = min(best, _min_dist_segment_to_cap_disk(ra, sa, rb, sb, s_lo, radius))
        if n_perp_norm > 1e-14 * max(n_norm, 1e-30):
            r_dir = n_perp / n_perp_norm
            for sgn in (-1.0, 1.0):
                y_rim = s_lo * u_hat + (sgn * radius) * r_dir
                q_proj = _closest_point_on_triangle_3d(y_rim, q0, q1, q2)
                best = min(best, _point_cylinder_sdf_single(q_proj, u_hat, s_lo, s_hi, radius))
        else:
            rho_m = _min_dist_origin_convex_poly_3d([pt[1] for pt in poly_lo], u_hat)
            s_avg = sum(pt[2] for pt in poly_lo) / float(m_lo)
            best = min(best, math.hypot(max(rho_m - radius, 0.0), max(s_lo - s_avg, 0.0)))

    # 3. Axial slab: s_lo <= s <= s_hi
    poly_mid = _clip_poly_axial_halfspace(
        _clip_poly_axial_halfspace(tri, u_hat, s_lo, True),
        u_hat,
        s_hi,
        False,
    )
    if poly_mid:
        rho_m = _min_dist_origin_convex_poly_3d([pt[1] for pt in poly_mid], u_hat)
        if s_hi <= s_lo:
            best = min(best, max(rho_m - radius, 0.0))
        elif rho_m >= radius:
            best = min(best, rho_m - radius)
        else:
            s_vals = [pt[2] for pt in poly_mid]
            s_min, s_max = min(s_vals), max(s_vals)
            if s_max - s_min <= 1e-13:
                s0 = 0.5 * (s_min + s_max)
                best = min(best, max(rho_m - radius, s_lo - s0, s0 - s_hi))
            else:
                breaks = set(s_vals)
                s_mid_cyl = 0.5 * (s_lo + s_hi)
                if s_min < s_mid_cyl < s_max:
                    breaks.add(s_mid_cyl)
                nu = float(np.dot(n_vec, u_hat))
                if abs(nu) > 1e-14 * max(n_norm, 1e-30):
                    s_ax = float(np.dot(q0, n_vec)) / nu
                    if s_min <= s_ax <= s_max:
                        breaks.add(s_ax)
                b_sorted = sorted(breaks)

                def _psi(sv: float) -> float:
                    return max(_slice_poly_min_rho(poly_mid, sv) - radius, s_lo - sv, sv - s_hi)

                for sv in b_sorted:
                    best = min(best, _psi(sv))

                for k in range(len(b_sorted) - 1):
                    a_s, b_s = b_sorted[k], b_sorted[k + 1]
                    if b_s - a_s <= 1e-14:
                        continue
                    c_s = b_s - _GOLDEN_RATIO * (b_s - a_s)
                    d_s = a_s + _GOLDEN_RATIO * (b_s - a_s)
                    fc = _psi(c_s)
                    fd = _psi(d_s)
                    for _ in range(64):
                        if fc <= fd:
                            b_s, d_s, fd = d_s, c_s, fc
                            c_s = b_s - _GOLDEN_RATIO * (b_s - a_s)
                            fc = _psi(c_s)
                        else:
                            a_s, c_s, fc = c_s, d_s, fd
                            d_s = a_s + _GOLDEN_RATIO * (b_s - a_s)
                            fd = _psi(d_s)
                    best = min(best, min(fc, fd))

    return best


def _point_strictly_inside_closed_component_3d(
    p_w: np.ndarray,
    v_w: np.ndarray,
    comp_faces: np.ndarray,
) -> bool:
    """Exact SO(3)-invariant Van Oosterom-Strackee solid-angle containment test for an outward closed component."""
    ra = v_w[comp_faces[:, 0]] - p_w[None, :]
    rb = v_w[comp_faces[:, 1]] - p_w[None, :]
    rc = v_w[comp_faces[:, 2]] - p_w[None, :]
    with np.errstate(over="ignore", invalid="ignore"):
        la = np.linalg.norm(ra, axis=1)
        lb = np.linalg.norm(rb, axis=1)
        lc = np.linalg.norm(rc, axis=1)
        if float(np.min(np.minimum(np.minimum(la, lb), lc))) <= 1e-12:
            return False
        det = np.einsum("ij,ij->i", ra, np.cross(rb, rc))
        denom = (
            la * lb * lc
            + np.einsum("ij,ij->i", ra, rb) * lc
            + np.einsum("ij,ij->i", rb, rc) * la
            + np.einsum("ij,ij->i", rc, ra) * lb
        )
        omega = 2.0 * np.arctan2(det, denom)
    if not np.all(np.isfinite(omega)):
        return False
    winding = math.fsum(omega.tolist()) / (4.0 * math.pi)
    return math.isfinite(winding) and winding > 0.5


def _point_near_component_boundary_3d(
    p_w: np.ndarray,
    v_w: np.ndarray,
    comp_faces: np.ndarray,
    tol: float,
) -> bool:
    """Return True iff point ``p_w`` lies within Euclidean distance ``tol`` of any triangle in ``comp_faces``."""
    a = v_w[comp_faces[:, 0]]
    b = v_w[comp_faces[:, 1]]
    c = v_w[comp_faces[:, 2]]
    bmin = np.minimum(np.minimum(a, b), c) - tol
    bmax = np.maximum(np.maximum(a, b), c) + tol
    cand = np.flatnonzero(np.all((p_w[None, :] >= bmin) & (p_w[None, :] <= bmax), axis=1))
    tol2 = tol * tol
    for fi in cand.tolist():
        q = _closest_point_on_triangle_3d(p_w, a[fi], b[fi], c[fi])
        d = q - p_w
        if float(np.dot(d, d)) <= tol2:
            return True
    return False


def _build_plane_basis_3d(u_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal basis ``(e1, e2)`` perpendicular to ``u_hat`` (``e1 x e2 = u_hat``)."""
    ax0, ax1, ax2 = abs(float(u_hat[0])), abs(float(u_hat[1])), abs(float(u_hat[2]))
    if ax0 <= ax1 and ax0 <= ax2:
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif ax1 <= ax2:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = np.cross(helper, u_hat)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(u_hat, e1)
    e2 = e2 / float(np.linalg.norm(e2))
    return e1, e2


def _extract_symbolic_section_segments_2d(
    va: np.ndarray,
    vb: np.ndarray,
    vc: np.ndarray,
    sa: np.ndarray,
    sb: np.ndarray,
    sc: np.ndarray,
    p_center: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    s_0: float,
    eps_s: float,
    scale: float,
    *,
    above_strict: bool,
) -> np.ndarray:
    """Extract exact CCW closed 1-cycle 2D boundary segments of limiting plane section ``s = s_0 ± 0^+``.

    Using symbolic perturbation ``above = (s > s_0 + eps_s)`` for ``s_0 + 0^+`` and
    ``above = (s >= s_0 - eps_s)`` for ``s_0 - 0^+``, every crossing triangle of an outward closed
    2-manifold contributes exactly one directed edge ``p_(above->below) -> p_(below->above)`` with
    the solid interior strictly on its left. Shared straddling edges use canonical ``lo -> hi``
    interpolation so endpoints match bit-for-bit across adjacent faces, yielding a closed 1-cycle
    even across horizontal creases, coplanar faces, and non-convex cavities.
    """
    if above_strict:
        ab_a = sa > s_0 + eps_s
        ab_b = sb > s_0 + eps_s
        ab_c = sc > s_0 + eps_s
    else:
        ab_a = sa >= s_0 - eps_s
        ab_b = sb >= s_0 - eps_s
        ab_c = sc >= s_0 - eps_s

    cross_mask = ~((ab_a == ab_b) & (ab_b == ab_c))
    cross_idx = np.flatnonzero(cross_mask)
    if len(cross_idx) == 0:
        return np.empty((0, 4), dtype=np.float64)

    min_seg_len = 1e-14 * scale
    segs: List[Tuple[float, float, float, float]] = []
    for k in cross_idx.tolist():
        verts_k = (va[k], vb[k], vc[k])
        svals_k = (float(sa[k]), float(sb[k]), float(sc[k]))
        ab_k = (bool(ab_a[k]), bool(ab_b[k]), bool(ab_c[k]))
        p_start: Optional[np.ndarray] = None
        p_end: Optional[np.ndarray] = None
        for e_idx in range(3):
            nxt = (e_idx + 1) % 3
            if ab_k[e_idx] == ab_k[nxt]:
                continue
            vi, si = verts_k[e_idx], svals_k[e_idx]
            vj, sj = verts_k[nxt], svals_k[nxt]
            if abs(si - s_0) <= eps_s:
                pt = vi
            elif abs(sj - s_0) <= eps_s:
                pt = vj
            elif si < sj:
                t = (s_0 - si) / (sj - si)
                pt = vi + t * (vj - vi)
            else:
                t = (s_0 - sj) / (si - sj)
                pt = vj + t * (vi - vj)
            if ab_k[e_idx]:
                p_start = pt
            else:
                p_end = pt
        if p_start is None or p_end is None:
            continue
        ds = p_start - p_center
        de = p_end - p_center
        x0 = float(np.dot(ds, e1))
        y0 = float(np.dot(ds, e2))
        x1 = float(np.dot(de, e1))
        y1 = float(np.dot(de, e2))
        if math.hypot(x1 - x0, y1 - y0) > min_seg_len:
            segs.append((x0, y0, x1, y1))

    if not segs:
        return np.empty((0, 4), dtype=np.float64)
    return np.asarray(segs, dtype=np.float64)


def _winding_number_2d(qx: float, qy: float, segs: np.ndarray) -> float:
    """Exact 2D winding number of a closed directed 1-cycle ``segs`` around ``(qx, qy)``."""
    dx0 = segs[:, 0] - qx
    dy0 = segs[:, 1] - qy
    dx1 = segs[:, 2] - qx
    dy1 = segs[:, 3] - qy
    cross = dx0 * dy1 - dy0 * dx1
    dot = dx0 * dx1 + dy0 * dy1
    angles = np.arctan2(cross, dot)
    return math.fsum(angles.tolist()) / (2.0 * math.pi)


def _clip_segment_to_open_disk_2d(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    r_eff: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Numerically stable clip of directed segment ``(x0, y0) -> (x1, y1)`` to open disk ``r < r_eff``."""
    dx = x1 - x0
    dy = y1 - y0
    a = dx * dx + dy * dy
    if a <= 1e-28:
        return None
    t_closest = -(x0 * dx + y0 * dy) / a
    px = x0 + t_closest * dx
    py = y0 + t_closest * dy
    rem = r_eff * r_eff - (px * px + py * py)
    if rem <= 0.0:
        return None
    half_dt = math.sqrt(rem / a)
    t0 = max(0.0, t_closest - half_dt)
    t1 = min(1.0, t_closest + half_dt)
    if t1 <= t0 + 1e-14:
        return None
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _disk_interior_penetrates_closed_component_3d(
    v_w: np.ndarray,
    comp_faces: np.ndarray,
    u_hat: np.ndarray,
    s_0: float,
    radius: float,
) -> bool:
    """Exact SO(3)-invariant test whether open disk ``{s = s_0, rho < radius}`` intersects closed solid interior.

    Handles keyless disks (``drill_key_height_mm == 0.0``) and ultra-thin slabs (``<= 1e-9 mm``)
    across arbitrary polyhedra including horizontal creases, acute ridges, coplanar caps, and cavities:
    1. Broad-phase axial span cull (rejects solids wholly above/below or merely resting on ``s = s_0``).
    2. Exact 3D Van Oosterom-Strackee solid-angle containment of disk center ``s_0 * u_hat``.
    3. Exact symbolic limiting 2D plane sections ``P_+ = lim_{d->0+} (Omega ∩ {s = s_0 + d})`` and
       ``P_- = lim_{d->0+} (Omega ∩ {s = s_0 - d})``; a point ``q`` in ``{s = s_0}`` lies in
       ``int(Omega)`` iff it lies strictly inside ``int(P_+) ∩ int(P_-)`` (eliminating all exterior
       tangencies and one-sided coplanar touches).
    4. Fast O(M) clipped-edge inward-normal witness pass, followed by complete exact 2D vertical-slab
       arrangement decomposition of ``(∂P_+ ∪ ∂P_-) ∩ D(0, r_eff)`` with exact 2D winding + 3D
       Van Oosterom-Strackee solid-angle certification.
    """
    c_vidx = np.unique(comp_faces)
    cv = v_w[c_vidx]
    s_cv = cv @ u_hat
    scale = max(1.0, radius)
    eps_s = 1e-10 * scale
    eps_r = min(1e-10 * scale, 1e-4 * radius)
    r_eff = radius - eps_r
    if r_eff <= 0.0:
        return False
    if float(np.max(s_cv)) <= s_0 + eps_s or float(np.min(s_cv)) >= s_0 - eps_s:
        return False

    p_center = s_0 * u_hat
    if not np.any(p_center < np.min(cv, axis=0) - 1e-9) and not np.any(
        p_center > np.max(cv, axis=0) + 1e-9
    ):
        if not _point_near_component_boundary_3d(p_center, v_w, comp_faces, 1e-11):
            if _point_strictly_inside_closed_component_3d(p_center, v_w, comp_faces):
                return True

    a = v_w[comp_faces[:, 0]]
    b = v_w[comp_faces[:, 1]]
    c = v_w[comp_faces[:, 2]]
    sa = a @ u_hat
    sb = b @ u_hat
    sc = c @ u_hat
    smin = np.minimum(np.minimum(sa, sb), sc)
    smax = np.maximum(np.maximum(sa, sb), sc)

    band_idx = np.flatnonzero((smin <= s_0 + eps_s) & (smax >= s_0 - eps_s))
    if len(band_idx) == 0:
        return False

    ba, bb, bc = a[band_idx], b[band_idx], c[band_idx]
    bsa, bsb, bsc = sa[band_idx], sb[band_idx], sc[band_idx]
    e1, e2 = _build_plane_basis_3d(u_hat)

    segs_pos = _extract_symbolic_section_segments_2d(
        ba, bb, bc, bsa, bsb, bsc, p_center, e1, e2, s_0, eps_s, scale, above_strict=True
    )
    if len(segs_pos) == 0:
        return False
    segs_neg = _extract_symbolic_section_segments_2d(
        ba, bb, bc, bsa, bsb, bsc, p_center, e1, e2, s_0, eps_s, scale, above_strict=False
    )
    if len(segs_neg) == 0:
        return False

    r_eff2 = r_eff * r_eff
    slab_tol = 1e-12 * scale
    bnd_tol = 1e-11

    def _classify_disk_point_3d(qx: float, qy: float) -> int:
        """Classify 2D disk point ``(qx, qy)``: +1 certified interior, -1 certified exterior, 0 uncertified."""
        p_q = p_center + qx * e1 + qy * e2
        if _point_near_component_boundary_3d(p_q, v_w, comp_faces, bnd_tol):
            return 0
        if _point_strictly_inside_closed_component_3d(p_q, v_w, comp_faces):
            return 1
        return -1

    def _confirm_disk_point_inside(qx: float, qy: float) -> bool:
        if qx * qx + qy * qy >= r_eff2:
            return False
        if _winding_number_2d(qx, qy, segs_pos) <= 0.5:
            return False
        if _winding_number_2d(qx, qy, segs_neg) <= 0.5:
            return False
        return _classify_disk_point_3d(qx, qy) == 1

    # Project all vertices within the plane slab |s - s_0| <= eps_s once so both the enclosed-disk
    # witness generator and the vertical-slab arrangement avoid isolated surface contacts.
    on_plane_v = cv[np.abs(s_cv - s_0) <= eps_s]
    obs_xy: Optional[np.ndarray] = None
    obs_x_in: List[float] = []
    obs_y_in: List[float] = []
    if len(on_plane_v) > 0:
        dv_on = on_plane_v - p_center[None, :]
        vx_on = dv_on @ e1
        vy_on = dv_on @ e2
        r2_on = vx_on * vx_on + vy_on * vy_on
        in_v = r2_on < r_eff2
        if np.any(in_v):
            obs_x_in = vx_on[in_v].tolist()
            obs_y_in = vy_on[in_v].tolist()
        obs_lim = r_eff + 1e-6 * scale
        near_v = r2_on <= obs_lim * obs_lim
        if np.any(near_v):
            obs_xy = np.column_stack((vx_on[near_v], vy_on[near_v]))

    clipped_in: List[Tuple[float, float, float, float]] = []
    for seg_arr in (segs_pos, segs_neg):
        for row in seg_arr.tolist():
            cl = _clip_segment_to_open_disk_2d(row[0], row[1], row[2], row[3], r_eff)
            if cl is not None:
                clipped_in.append(cl)

    if not clipped_in:
        # No boundary edge of P_+ or P_- enters D(0, r_eff): if either limiting section excludes D,
        # D lies strictly outside int(Omega) (preserving rim & resting-face exterior tangencies).
        if _winding_number_2d(0.0, 0.0, segs_pos) <= 0.5 or _winding_number_2d(0.0, 0.0, segs_neg) <= 0.5:
            return False

        # Both limiting sections wholly enclose D(0, r_eff): systematically generate interior witness
        # points strictly away from ALL projected on-plane vertices via largest Cartesian X/Y gaps
        # and polar (radial x angular) gaps, ranked by exact 2D clearance to contacts and disk rim.
        cand_pts: List[Tuple[float, float]] = [
            (0.0, 0.0),
            (0.5 * r_eff, 0.0),
            (-0.5 * r_eff, 0.0),
            (0.0, 0.5 * r_eff),
            (0.0, -0.5 * r_eff),
        ]
        inner_lim = 0.9 * r_eff

        def _top_axis_gaps(coords: List[float], max_keep: int) -> List[Tuple[float, float]]:
            vals = [-r_eff, r_eff] + coords
            vals.sort()
            uniq: List[float] = []
            for v_val in vals:
                if v_val < -r_eff or v_val > r_eff:
                    continue
                if not uniq or v_val - uniq[-1] > slab_tol:
                    uniq.append(v_val)
            gaps: List[Tuple[float, float]] = []
            for idx_g in range(len(uniq) - 1):
                ca = max(uniq[idx_g], -inner_lim)
                cb = min(uniq[idx_g + 1], inner_lim)
                w_g = cb - ca
                if w_g > slab_tol:
                    mid_g = 0.5 * (ca + cb)
                    span_perp = math.sqrt(max(0.0, r_eff2 - mid_g * mid_g))
                    if span_perp > slab_tol:
                        score_g = min(0.5 * w_g, 0.5 * span_perp)
                        gaps.append((score_g, mid_g))
            gaps.sort(key=lambda item: item[0], reverse=True)
            return gaps[:max_keep]

        x_gaps = _top_axis_gaps(obs_x_in, 8)
        y_gaps = _top_axis_gaps(obs_y_in, 8)
        for _, xm_g in x_gaps:
            y_lim_g = math.sqrt(max(0.0, r_eff2 - xm_g * xm_g))
            cand_pts.append((xm_g, 0.0))
            cand_pts.append((xm_g, 0.35 * y_lim_g))
            cand_pts.append((xm_g, -0.35 * y_lim_g))
        for _, ym_g in y_gaps:
            x_lim_g = math.sqrt(max(0.0, r_eff2 - ym_g * ym_g))
            cand_pts.append((0.0, ym_g))
            cand_pts.append((0.35 * x_lim_g, ym_g))
            cand_pts.append((-0.35 * x_lim_g, ym_g))
        for _, xm_g in x_gaps[:4]:
            for _, ym_g in y_gaps[:4]:
                if xm_g * xm_g + ym_g * ym_g < r_eff2:
                    cand_pts.append((xm_g, ym_g))

        # Polar (radial annulus x angular gap) witnesses immune to any axis-aligned contact grid.
        rad_vals: List[float] = [0.0, r_eff]
        ang_vals: List[float] = []
        if obs_xy is not None:
            for ox, oy in obs_xy.tolist():
                rr = math.hypot(ox, oy)
                if rr < r_eff:
                    rad_vals.append(rr)
                if rr > slab_tol:
                    ang_vals.append(math.atan2(oy, ox))
        rad_vals.sort()
        r_uniq: List[float] = []
        for rv in rad_vals:
            if not r_uniq or rv - r_uniq[-1] > slab_tol:
                r_uniq.append(rv)
        r_gaps = sorted(
            (
                (r_uniq[k + 1] - r_uniq[k], 0.5 * (r_uniq[k] + r_uniq[k + 1]))
                for k in range(len(r_uniq) - 1)
                if r_uniq[k + 1] - r_uniq[k] > slab_tol
            ),
            key=lambda item: item[0],
            reverse=True,
        )[:4]
        if ang_vals:
            ang_vals.sort()
            a_uniq: List[float] = []
            for av in ang_vals:
                if not a_uniq or av - a_uniq[-1] > 1e-12:
                    a_uniq.append(av)
            two_pi = 2.0 * math.pi
            a_gaps: List[Tuple[float, float]] = []
            n_au = len(a_uniq)
            for k in range(n_au):
                ta = a_uniq[k]
                tb = a_uniq[k + 1] if k + 1 < n_au else a_uniq[0] + two_pi
                if tb - ta > 1e-12:
                    a_gaps.append((tb - ta, 0.5 * (ta + tb)))
            a_gaps.sort(key=lambda item: item[0], reverse=True)
            th_cands = [th for _, th in a_gaps[:4]]
            if len(th_cands) < 4 and th_cands:
                base_th = th_cands[0]
                th_cands.extend([base_th + 0.5 * math.pi, base_th + math.pi, base_th + 1.5 * math.pi])
        else:
            th_cands = [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]
        for _, rm in r_gaps:
            if 0.0 < rm < r_eff:
                for th in th_cands[:4]:
                    cand_pts.append((rm * math.cos(th), rm * math.sin(th)))

        # Rank all interior candidates by exact 2D clearance from on-plane contacts and disk rim.
        valid_cands = [(qx, qy) for qx, qy in cand_pts if qx * qx + qy * qy < r_eff2]
        if valid_cands:
            c_arr = np.asarray(valid_cands, dtype=np.float64)
            rim_clr = r_eff - np.hypot(c_arr[:, 0], c_arr[:, 1])
            if obs_xy is not None and len(obs_xy) > 0:
                dx_m = c_arr[:, 0:1] - obs_xy[None, :, 0]
                dy_m = c_arr[:, 1:2] - obs_xy[None, :, 1]
                obs_clr = np.min(np.hypot(dx_m, dy_m), axis=1)
                tot_clr = np.minimum(rim_clr, obs_clr)
            else:
                tot_clr = rim_clr
            order_c = np.argsort(-tot_clr, kind="mergesort")
            certified_exterior = False
            n_ext_cert = 0
            for ci in order_c.tolist():
                qx, qy = valid_cands[ci]
                verdict = _classify_disk_point_3d(qx, qy)
                if verdict > 0:
                    return True
                if verdict < 0:
                    certified_exterior = True
                    n_ext_cert += 1
                    if n_ext_cert >= 8:
                        break
            if certified_exterior:
                return False
        # Fail closed: both limiting sections wholly enclose D(0, r_eff) and no interior point
        # could be certified exterior away from the solid boundary.
        return True

    # Fast O(M) clipped-edge inward-normal witness pass (immediately certifies almost all penetrations,
    # including acute horizontal creases where edges meet at a single vertex inside the disk).
    for cx0, cy0, cx1, cy1 in clipped_in:
        dx = cx1 - cx0
        dy = cy1 - cy0
        seg_l = math.hypot(dx, dy)
        if seg_l <= slab_tol:
            continue
        mx = 0.5 * (cx0 + cx1)
        my = 0.5 * (cy0 + cy1)
        gap = r_eff - math.hypot(mx, my)
        if gap <= slab_tol:
            continue
        nx = -dy / seg_l
        ny = dx / seg_l
        for frac in (0.5, 1e-2, 1e-4, 1e-6):
            step = frac * gap
            if _confirm_disk_point_inside(mx + step * nx, my + step * ny):
                return True

    # Complete exact 2D vertical-slab arrangement decomposition of (∂P_+ ∪ ∂P_-) ∩ D(0, r_eff):
    # guarantees zero false negatives even for crossing thin strips or ultra-narrow acute regions.
    arr_in = np.asarray(clipped_in, dtype=np.float64)
    n_in = len(arr_in)
    seg_xmin = np.minimum(arr_in[:, 0], arr_in[:, 2])
    seg_xmax = np.maximum(arr_in[:, 0], arr_in[:, 2])
    seg_ymin = np.minimum(arr_in[:, 1], arr_in[:, 3])
    seg_ymax = np.maximum(arr_in[:, 1], arr_in[:, 3])
    seg_dx = arr_in[:, 2] - arr_in[:, 0]
    seg_dy = arr_in[:, 3] - arr_in[:, 1]

    x_crit: List[float] = [-r_eff, r_eff]
    x_crit.extend(arr_in[:, 0].tolist())
    x_crit.extend(arr_in[:, 2].tolist())

    # Include on-plane vertices strictly inside D(0, r_eff) so no slab midpoint hits an isolated vertex.
    if obs_x_in:
        x_crit.extend(obs_x_in)

    # Sweep-line pairwise proper segment intersections inside D(0, r_eff).
    ord_x = np.argsort(seg_xmin, kind="mergesort")
    x0_l = arr_in[:, 0].tolist()
    y0_l = arr_in[:, 1].tolist()
    dx_l = seg_dx.tolist()
    dy_l = seg_dy.tolist()
    xmin_l = seg_xmin.tolist()
    xmax_l = seg_xmax.tolist()
    ymin_l = seg_ymin.tolist()
    ymax_l = seg_ymax.tolist()
    det_tol = 1e-24 * scale * scale
    ord_l = ord_x.tolist()
    for pos_i in range(n_in):
        i = ord_l[pos_i]
        ixmax = xmax_l[i]
        iymin = ymin_l[i]
        iymax = ymax_l[i]
        ax0, ay0 = x0_l[i], y0_l[i]
        dax, day = dx_l[i], dy_l[i]
        for pos_j in range(pos_i + 1, n_in):
            j = ord_l[pos_j]
            if xmin_l[j] > ixmax:
                break
            if ymax_l[j] < iymin or ymin_l[j] > iymax:
                continue
            dbx, dby = dx_l[j], dy_l[j]
            denom = dax * dby - day * dbx
            if abs(denom) <= det_tol:
                continue
            rx = x0_l[j] - ax0
            ry = y0_l[j] - ay0
            t_a = (rx * dby - ry * dbx) / denom
            t_b = (rx * day - ry * dax) / denom
            if 0.0 < t_a < 1.0 and 0.0 < t_b < 1.0:
                ix = ax0 + t_a * dax
                iy = ay0 + t_a * day
                if ix * ix + iy * iy < r_eff2:
                    x_crit.append(ix)

    x_crit.sort()
    x_uniq: List[float] = []
    for xv in x_crit:
        if xv < -r_eff or xv > r_eff:
            continue
        if not x_uniq or xv - x_uniq[-1] > slab_tol:
            x_uniq.append(xv)

    for k in range(len(x_uniq) - 1):
        xa = x_uniq[k]
        xb = x_uniq[k + 1]
        if xb - xa <= slab_tol:
            continue
        xm = 0.5 * (xa + xb)
        y_lim_sq = r_eff2 - xm * xm
        if y_lim_sq <= 0.0:
            continue
        y_lim = math.sqrt(y_lim_sq)
        if y_lim <= slab_tol:
            continue
        ys: List[float] = [-y_lim, y_lim]
        act = np.flatnonzero((seg_xmin < xm) & (seg_xmax > xm))
        if len(act) > 0:
            y_cross = arr_in[act, 1] + ((xm - arr_in[act, 0]) / seg_dx[act]) * seg_dy[act]
            in_y = (y_cross > -y_lim) & (y_cross < y_lim)
            if np.any(in_y):
                ys.extend(y_cross[in_y].tolist())
        ys.sort()
        y_uniq: List[float] = []
        for yv in ys:
            if not y_uniq or yv - y_uniq[-1] > slab_tol:
                y_uniq.append(yv)
        for j in range(len(y_uniq) - 1):
            ya = y_uniq[j]
            yb = y_uniq[j + 1]
            if yb - ya <= slab_tol:
                continue
            ym = 0.5 * (ya + yb)
            if xm * xm + ym * ym >= r_eff2:
                continue
            if _winding_number_2d(xm, ym, segs_pos) <= 0.5 or _winding_number_2d(xm, ym, segs_neg) <= 0.5:
                continue
            verdict = _classify_disk_point_3d(xm, ym)
            if verdict > 0:
                return True
            if verdict == 0:
                # Midpoint landed near an isolated boundary contact or crease: probe offset points
                # inside the same open cell and fail closed if a macroscopic enclosed cell cannot be certified exterior.
                cell_ext = False
                for px_c, py_c in (
                    (xm, ya + 0.25 * (yb - ya)),
                    (xm, ya + 0.75 * (yb - ya)),
                    (xa + 0.25 * (xb - xa), ym),
                    (xa + 0.75 * (xb - xa), ym),
                ):
                    if px_c * px_c + py_c * py_c >= r_eff2:
                        continue
                    v_sub = _classify_disk_point_3d(px_c, py_c)
                    if v_sub > 0:
                        return True
                    if v_sub < 0:
                        cell_ext = True
                        break
                if not cell_ext and min(xb - xa, yb - ya) > 1e-9 * scale:
                    return True

    return False


def _min_mesh_cylinder_signed_clearance(
    rel_verts: np.ndarray,
    faces: np.ndarray,
    u_hat: np.ndarray,
    *,
    s_lo: float,
    s_hi: float,
    radius: float,
    welded_rel_verts: Optional[np.ndarray] = None,
    closed_components: Optional[List[np.ndarray]] = None,
) -> Tuple[float, bool]:
    """Exact minimum signed clearance & solid-interior overlap witness (boundary + closed-component containment)."""
    used_v = np.unique(faces)
    sdf_v = _points_cylinder_sdf_batch(rel_verts[used_v], u_hat, s_lo, s_hi, radius)
    best = float(np.min(sdf_v))

    q0_all = rel_verts[faces[:, 0]]
    q1_all = rel_verts[faces[:, 1]]
    q2_all = rel_verts[faces[:, 2]]
    centroids = (q0_all + q1_all + q2_all) * (1.0 / 3.0)
    sdf_c = _points_cylinder_sdf_batch(centroids, u_hat, s_lo, s_hi, radius)
    c_min = float(np.min(sdf_c))
    if c_min < best:
        best = c_min

    rad0 = np.linalg.norm(q0_all - centroids, axis=1)
    rad1 = np.linalg.norm(q1_all - centroids, axis=1)
    rad2 = np.linalg.norm(q2_all - centroids, axis=1)
    circ_r = np.maximum(np.maximum(rad0, rad1), rad2)

    s_all = rel_verts @ u_hat
    sf = s_all[faces]
    s_tri_min = np.min(sf, axis=1)
    s_tri_max = np.max(sf, axis=1)
    axial_lb = np.maximum(s_lo - s_tri_max, s_tri_min - s_hi)
    lower_bounds = np.maximum(sdf_c - circ_r, axial_lb)

    cand_idx = np.flatnonzero(lower_bounds < best + 1e-11)
    if cand_idx.size > 1:
        cand_idx = cand_idx[np.argsort(lower_bounds[cand_idx], kind="mergesort")]

    for idx_i in cand_idx.tolist():
        if float(lower_bounds[idx_i]) >= best - 1e-13:
            continue
        d_tri = _exact_triangle_cylinder_signed_clearance(
            q0_all[idx_i],
            q1_all[idx_i],
            q2_all[idx_i],
            u_hat,
            s_lo,
            s_hi,
            radius,
        )
        if d_tri < best:
            best = d_tri

    solid_overlap = best < -1e-12
    # Test solid interior containment on every outward closed component:
    # - For keyless disks (s_hi <= s_lo) and ultra-thin slabs (s_hi - s_lo <= 1e-9 mm), test exact
    #   disk-interior penetration (center containment + plane-slice intersection + crease probes) so
    #   rim-tangent enclosed, bisecting, and piercing tooth solids ALWAYS flag solid_overlap=True.
    # - For finite-height cylinders (s_hi - s_lo > 1e-9 mm), test center containment whenever
    #   best > deepest_inside + 1e-12 (guarded against evaluating solid angle on the component boundary).
    if welded_rel_verts is not None and closed_components:
        cyl_half_h = max(0.0, 0.5 * (s_hi - s_lo))
        deepest_inside = -min(radius, cyl_half_h) if s_hi > s_lo else 0.0
        s_mid = 0.5 * (s_lo + s_hi)
        if (s_hi - s_lo) <= 1e-9:
            for cf in closed_components:
                if _disk_interior_penetrates_closed_component_3d(
                    welded_rel_verts, cf, u_hat, s_mid, radius
                ):
                    solid_overlap = True
                    if deepest_inside < best:
                        best = deepest_inside
                    break
        elif best > deepest_inside + 1e-12:
            p_center_rel = s_mid * u_hat
            for cf in closed_components:
                # Broad-phase AABB containment check in platform-relative coordinates before exact solid angle.
                cv = welded_rel_verts[np.unique(cf)]
                if np.any(p_center_rel < np.min(cv, axis=0) - 1e-9) or np.any(
                    p_center_rel > np.max(cv, axis=0) + 1e-9
                ):
                    continue
                if _point_near_component_boundary_3d(p_center_rel, welded_rel_verts, cf, 1e-12):
                    continue
                if _point_strictly_inside_closed_component_3d(p_center_rel, welded_rel_verts, cf):
                    solid_overlap = True
                    if deepest_inside < best:
                        best = deepest_inside
                    break

    return _clean_3d_metric(best), solid_overlap


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def evaluate_guided_mouth_opening_and_key_qc(
    stack_spec: GuidedHandpieceStackSpec,
    *,
    thresholds: MouthOpeningClearanceThresholds,
    adjacent_teeth_vertices_lps: Optional[Any] = None,
    adjacent_teeth_faces: Optional[Any] = None,
    key_approach_dir_lps: Optional[Any] = None,
) -> GuidedMouthOpeningAndKeyQC:
    """Evaluate posterior/guided surgical mouth-opening clearance, drill-key tilt, and 3D adjacent-tooth collisions.

    All stack dimensions and clinical thresholds must be supplied explicitly by the caller via
    :class:`GuidedHandpieceStackSpec` and :class:`MouthOpeningClearanceThresholds`.
    """
    spec_dict = _ORIG_VALIDATE_STACK_FN(stack_spec)
    thr_dict = _ORIG_VALIDATE_THR_FN(thresholds)

    if (adjacent_teeth_vertices_lps is None) != (adjacent_teeth_faces is None):
        raise DrillKeyQCError("adjacent_teeth_mesh: VERTICES_AND_FACES_MUST_BOTH_BE_PROVIDED_OR_NONE")

    tilt_deg: Optional[float] = None
    if key_approach_dir_lps is not None:
        approach_hat = np.asarray(
            _normalize_unit_vec3(key_approach_dir_lps, "key_approach_dir_lps"),
            dtype=np.float64,
        )
        axis_hat = np.asarray(spec_dict["axis_lps"], dtype=np.float64)
        cross_norm = float(np.linalg.norm(np.cross(approach_hat, axis_hat)))
        dot_val = float(np.dot(approach_hat, axis_hat))
        raw_tilt = math.degrees(math.atan2(cross_norm, dot_val))
        tilt_deg = _clean_3d_metric(raw_tilt)

    f_eng, f_seat, f_req, f_stack_min, f_margin = _compute_exact_stack_rationals(spec_dict, thr_dict)
    eng_mm = 0.0 if float(f_eng) == 0.0 else float(f_eng)
    seat_mm = 0.0 if float(f_seat) == 0.0 else float(f_seat)
    req_mm = 0.0 if float(f_req) == 0.0 else float(f_req)
    stack_min_mm = 0.0 if float(f_stack_min) == 0.0 else float(f_stack_min)
    margin_mm = 0.0 if float(f_margin) == 0.0 else float(f_margin)

    adj_eval = adjacent_teeth_vertices_lps is not None
    topo_valid = True
    key_clr_mm: Optional[float] = None
    hp_clr_mm: Optional[float] = None
    key_solid_overlap = False
    hp_solid_overlap = False
    mesh_scope = "not_evaluated"

    if adj_eval:
        v_arr = _coerce_strict_vertices_2d(adjacent_teeth_vertices_lps)
        f_arr = _coerce_strict_faces_2d(adjacent_teeth_faces)
        topo_valid, v_w, weld_origin, closed_comps, has_open_surf = _analyze_adjacent_mesh_topology(
            v_arr, f_arr
        )
        if not topo_valid:
            mesh_scope = "invalid_topology"
        else:
            if closed_comps and has_open_surf:
                mesh_scope = "mixed_closed_and_open"
            elif closed_comps:
                mesh_scope = "closed_solid"
            else:
                mesh_scope = "open_surface_only"

            platform = np.asarray(spec_dict["platform_lps"], dtype=np.float64)
            axis_apical = np.asarray(spec_dict["axis_lps"], dtype=np.float64)
            u_coronal = -axis_apical

            # Subtract platform BEFORE any inner product so ||t|| = 1000 mm cancels exactly.
            with np.errstate(over="ignore", invalid="ignore"):
                rel_v = np.ascontiguousarray(v_arr - platform[None, :], dtype=np.float64)
                origin_rel = weld_origin - platform
                welded_rel_v = np.ascontiguousarray(v_w + origin_rel[None, :], dtype=np.float64)
            if not (np.all(np.isfinite(rel_v)) and np.all(np.isfinite(welded_rel_v))):
                raise DrillKeyQCError("adjacent_teeth_vertices_lps: RELATIVE_COORDINATE_OVERFLOW")

            s_off = float(spec_dict["sleeve_offset_mm"])  # type: ignore[arg-type]
            k_h = float(spec_dict["drill_key_height_mm"])  # type: ignore[arg-type]
            k_r = float(spec_dict["drill_key_outer_radius_mm"])  # type: ignore[arg-type]
            d_len = float(spec_dict["drill_total_length_mm"])  # type: ignore[arg-type]
            stop_h = float(spec_dict["drill_stop_thickness_mm"])  # type: ignore[arg-type]
            hp_r = float(spec_dict["handpiece_head_radius_mm"])  # type: ignore[arg-type]

            key_s_lo = float(_dec_frac(s_off))
            key_s_hi = float(_dec_frac(s_off) + _dec_frac(k_h))
            hp_s_lo = float(
                _dec_frac(s_off) + _dec_frac(k_h) + min(_dec_frac(stop_h), _dec_frac(d_len))
            )
            hp_s_hi = req_mm

            key_clr_mm, key_solid_overlap = _min_mesh_cylinder_signed_clearance(
                rel_v,
                f_arr,
                u_coronal,
                s_lo=key_s_lo,
                s_hi=key_s_hi,
                radius=k_r,
                welded_rel_verts=welded_rel_v,
                closed_components=closed_comps,
            )
            hp_clr_mm, hp_solid_overlap = _min_mesh_cylinder_signed_clearance(
                rel_v,
                f_arr,
                u_coronal,
                s_lo=hp_s_lo,
                s_hi=hp_s_hi,
                radius=hp_r,
                welded_rel_verts=welded_rel_v,
                closed_components=closed_comps,
            )

    f_min_margin = _dec_frac(thr_dict["min_opening_margin_mm"])  # type: ignore[arg-type]
    min_adj_mm = float(thr_dict["min_adjacent_tooth_clearance_mm"])  # type: ignore[arg-type]
    max_tilt_deg = float(thr_dict["max_insertion_tilt_for_key_deg"])  # type: ignore[arg-type]
    f_drill_len = _dec_frac(spec_dict["drill_total_length_mm"])  # type: ignore[arg-type]
    adj_tol = _boundary_tol(min_adj_mm)
    tilt_tol = _boundary_tol(max_tilt_deg)

    reasons_list: List[str] = []
    if f_margin < 0:
        reasons_list.append("MOUTH_OPENING_INSUFFICIENT")
    if f_margin < f_min_margin:
        reasons_list.append("OPENING_MARGIN_BELOW_MIN")
    if (
        adj_eval
        and topo_valid
        and key_clr_mm is not None
        and (key_solid_overlap or key_clr_mm < min_adj_mm - adj_tol)
    ):
        reasons_list.append("DRILL_KEY_ADJACENT_COLLISION")
    if (
        adj_eval
        and topo_valid
        and hp_clr_mm is not None
        and (hp_solid_overlap or hp_clr_mm < min_adj_mm - adj_tol)
    ):
        reasons_list.append("HANDPIECE_ADJACENT_COLLISION")
    if f_drill_len < f_stack_min:
        reasons_list.append("DRILL_LENGTH_BELOW_STACK_MINIMUM")
    if tilt_deg is not None and tilt_deg > max_tilt_deg + tilt_tol:
        reasons_list.append("KEY_INSERTION_TILT_EXCEEDED")
    if adj_eval and not topo_valid:
        reasons_list.append("MESH_TOPOLOGY_INVALID")

    reasons_tuple = tuple(reasons_list)
    passed = len(reasons_tuple) == 0
    status = "PASS" if passed else "FAIL"

    return _ORIG_QC_CLS(
        site_id=str(spec_dict["site_id"]),
        stack_spec=stack_spec,
        thresholds=thresholds,
        engagement_height_mm=eng_mm,
        seated_height_mm=seat_mm,
        required_entry_height_mm=req_mm,
        stack_minimum_drill_length_mm=stack_min_mm,
        opening_margin_mm=margin_mm,
        drill_key_min_clearance_mm=key_clr_mm,
        handpiece_min_clearance_mm=hp_clr_mm,
        key_insertion_tilt_deg=tilt_deg,
        adjacent_mesh_evaluated=adj_eval,
        mesh_topology_valid=topo_valid,
        passed=passed,
        status=status,
        failure_reasons=reasons_tuple,
        frame="CBCT_LPS",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        phi_free=True,
        drill_key_solid_overlap=key_solid_overlap,
        handpiece_solid_overlap=hp_solid_overlap,
        adjacent_mesh_scope=mesh_scope,
    )
