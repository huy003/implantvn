"""V2-142 (BSP-M5-10 / BSP-M7-12): Anatomical & clinical Crown-to-Implant (C/I)
ratio, off-axis occlusal load eccentricity lever-arm, load angulation, and
crestal-fulcrum bending lever-index biomechanics QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical/vendor defaults: every acceptance limit in
  :class:`CrownImplantRatioThresholds` MUST be supplied explicitly by the caller.
- Never claims L7 clinical approval (``evidence_tier="ESTIMATED"``,
  ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``).
- 100% ``SE(3) 1000 mm`` invariant (< 1e-11) and scale-aware ULP boundary stable
  (``1e-9 * max(1.0, abs(thr))``).
- Direction normalization is scale-safe against ``1e200`` and subnormal ``1e-300``
  vectors; rejects zero/non-finite axes, apical occlusal contacts, and
  ``crestal_bone_loss_mm >= implant_length_mm``.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (zero duplicated regexes; bound at module load).
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import math
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "CrownImplantRatioError",
    "CROWN_IMPLANT_RATIO_FAILURE_REASONS",
    "CROWN_IMPLANT_RATIO_FAILURE_REASON_SET",
    "CrownImplantBiomechSpec",
    "CrownImplantRatioThresholds",
    "CrownImplantRatioQC",
    "evaluate_crown_implant_ratio_qc",
]

# Bind canonical guards at import time so post-import monkeypatching on
# ivn.phi_f06_guard cannot weaken validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict

CROWN_IMPLANT_RATIO_FAILURE_REASONS: Tuple[str, ...] = (
    "ANATOMICAL_CI_RATIO_EXCEEDED",
    "CLINICAL_CI_RATIO_EXCEEDED",
    "OCCLUSAL_ECCENTRICITY_EXCEEDED",
    "ECCENTRICITY_TO_DIAMETER_EXCEEDED",
    "OFF_AXIS_LOAD_ANGLE_EXCEEDED",
    "BENDING_LEVER_INDEX_EXCEEDED",
    "INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE",
)
CROWN_IMPLANT_RATIO_FAILURE_REASON_SET: FrozenSet[str] = frozenset(
    CROWN_IMPLANT_RATIO_FAILURE_REASONS
)

# Internal numerical / DoS bounds (NOT clinical defaults).
_MAX_COORD_MM = 1e6
_MAX_IMPLANT_LENGTH_MM = 1e3
_MAX_IMPLANT_RADIUS_MM = 1e2
_MAX_CROWN_VERTICES = 250_000
_MAX_THR_RATIO = 1e3
_MAX_THR_MM = 1e3
_MAX_THR_ANGLE_DEG = 90.0
_MAX_THR_LEVER_INDEX = 1e4
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-11

_ALLOWED_NUMPY_SCALAR_TYPES = frozenset(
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


class CrownImplantRatioError(ValueError):
    """Fail-closed zero-echo domain error for Crown-to-Implant ratio and off-axis biomechanics QC."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _btol(threshold: float) -> float:
    """Scale-aware ULP boundary tolerance absorbing float64 SE(3) 1000 mm roundoff."""
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        return _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise CrownImplantRatioError(str(exc)) from None


def _coerce_finite_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise CrownImplantRatioError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_SCALAR_TYPES:
        raise CrownImplantRatioError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise CrownImplantRatioError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out):
        raise CrownImplantRatioError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(out)


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise CrownImplantRatioError(f"{label}: INVALID_FLOAT_FIELD")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise CrownImplantRatioError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise CrownImplantRatioError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool ndarray of length 3 and return plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise CrownImplantRatioError(f"{label}: VEC3_LENGTH_INVALID")
        out = (
            _coerce_finite_float(value[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]"),  # type: ignore[index]
        )
    elif vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise CrownImplantRatioError(f"{label}: VEC3_ARRAY_INVALID")
        out = (
            _coerce_finite_float(arr[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]"),  # type: ignore[index]
        )
    else:
        raise CrownImplantRatioError(f"{label}: VEC3_CONTAINER_INVALID")

    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise CrownImplantRatioError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _require_exact_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise CrownImplantRatioError(f"{label}: INVALID_VEC3_TUPLE")
    out = (
        _require_exact_float(value[0], f"{label}[0]"),
        _require_exact_float(value[1], f"{label}[1]"),
        _require_exact_float(value[2], f"{label}[2]"),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise CrownImplantRatioError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _coerce_crown_vertices(
    value: object,
) -> Optional[Tuple[Tuple[float, float, float], ...]]:
    if value is None:
        return None
    vtype = type(value)
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.dtype == np.bool_ or np.ma.isMaskedArray(arr):  # type: ignore[union-attr]
            raise CrownImplantRatioError("crown_vertices_lps: INVALID_VERTEX_ARRAY")
        if arr.dtype.kind not in "iuf":  # type: ignore[union-attr]
            raise CrownImplantRatioError("crown_vertices_lps: INVALID_VERTEX_DTYPE")
        n = int(arr.shape[0])  # type: ignore[union-attr]
        if n == 0 or n > _MAX_CROWN_VERTICES:
            raise CrownImplantRatioError("crown_vertices_lps: INVALID_VERTEX_COUNT")
        arr_f = arr.astype(np.float64, copy=False)  # type: ignore[union-attr]
        if not np.isfinite(arr_f).all() or float(np.max(np.abs(arr_f))) > _MAX_COORD_MM:
            raise CrownImplantRatioError("crown_vertices_lps: NON_FINITE_OR_OUT_OF_RANGE")
        return tuple(
            (_clean_zero(float(row[0])), _clean_zero(float(row[1])), _clean_zero(float(row[2])))
            for row in arr_f.tolist()
        )
    if vtype in (tuple, list):
        n = len(value)  # type: ignore[arg-type]
        if n == 0 or n > _MAX_CROWN_VERTICES:
            raise CrownImplantRatioError("crown_vertices_lps: INVALID_VERTEX_COUNT")
        return tuple(
            _coerce_vec3(row, f"crown_vertices_lps[{idx}]", max_abs=_MAX_COORD_MM)
            for idx, row in enumerate(value)  # type: ignore[arg-type]
        )
    raise CrownImplantRatioError("crown_vertices_lps: INVALID_CONTAINER")


def _require_exact_crown_vertices(
    value: object,
) -> Optional[Tuple[Tuple[float, float, float], ...]]:
    if value is None:
        return None
    if type(value) is not tuple:
        raise CrownImplantRatioError("crown_vertices_lps: INVALID_TUPLE")
    n = len(value)
    if n == 0 or n > _MAX_CROWN_VERTICES:
        raise CrownImplantRatioError("crown_vertices_lps: INVALID_VERTEX_COUNT")
    return tuple(
        _require_exact_vec3(row, f"crown_vertices_lps[{idx}]", max_abs=_MAX_COORD_MM)
        for idx, row in enumerate(value)
    )


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-300 underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise CrownImplantRatioError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise CrownImplantRatioError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise CrownImplantRatioError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.fsum((a[0] * b[0], a[1] * b[1], a[2] * b[2]))


def _cross3(
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


# ---------------------------------------------------------------------------
# Frozen Dataclasses (ZERO hardcoded clinical/vendor defaults)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CrownImplantBiomechSpec:
    """Single-site crown-implant biomechanical geometry specification in ``CBCT_LPS`` (mm)."""

    site_id: str
    platform_center_lps: Tuple[float, float, float]
    axis_apical_to_coronal_lps: Tuple[float, float, float]
    implant_length_mm: float
    implant_radius_mm: float
    occlusal_contact_point_lps: Tuple[float, float, float]
    occlusal_force_dir_lps: Tuple[float, float, float]
    crestal_bone_loss_mm: float = 0.0
    crown_vertices_lps: Optional[Tuple[Tuple[float, float, float], ...]] = None

    def __post_init__(self) -> None:
        sid = _guard_identifier(self.site_id, "site_spec.site_id")
        plat = _coerce_vec3(self.platform_center_lps, "site_spec.platform_center_lps", max_abs=_MAX_COORD_MM)
        axis_raw = _coerce_vec3(
            self.axis_apical_to_coronal_lps, "site_spec.axis_apical_to_coronal_lps", max_abs=None
        )
        u_axis = _safe_unit_vec3(axis_raw, "site_spec.axis_apical_to_coronal_lps")

        imp_len = _coerce_finite_float(self.implant_length_mm, "site_spec.implant_length_mm")
        if not (0.0 < imp_len <= _MAX_IMPLANT_LENGTH_MM):
            raise CrownImplantRatioError("site_spec.implant_length_mm: OUT_OF_RANGE")

        imp_rad = _coerce_finite_float(self.implant_radius_mm, "site_spec.implant_radius_mm")
        if not (0.0 < imp_rad <= _MAX_IMPLANT_RADIUS_MM):
            raise CrownImplantRatioError("site_spec.implant_radius_mm: OUT_OF_RANGE")

        contact = _coerce_vec3(
            self.occlusal_contact_point_lps, "site_spec.occlusal_contact_point_lps", max_abs=_MAX_COORD_MM
        )
        force_raw = _coerce_vec3(self.occlusal_force_dir_lps, "site_spec.occlusal_force_dir_lps", max_abs=None)
        _safe_unit_vec3(force_raw, "site_spec.occlusal_force_dir_lps")

        bone_loss = _coerce_finite_float(self.crestal_bone_loss_mm, "site_spec.crestal_bone_loss_mm")
        if not (0.0 <= bone_loss < imp_len):
            raise CrownImplantRatioError("site_spec.crestal_bone_loss_mm: OUT_OF_RANGE")

        d_contact = (contact[0] - plat[0], contact[1] - plat[1], contact[2] - plat[2])
        if _dot3(d_contact, u_axis) <= 0.0:
            raise CrownImplantRatioError("site_spec.occlusal_contact_point_lps: NOT_CORONAL_TO_PLATFORM")

        crown_verts = _coerce_crown_vertices(self.crown_vertices_lps)

        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "platform_center_lps", plat)
        object.__setattr__(self, "axis_apical_to_coronal_lps", axis_raw)
        object.__setattr__(self, "implant_length_mm", imp_len)
        object.__setattr__(self, "implant_radius_mm", imp_rad)
        object.__setattr__(self, "occlusal_contact_point_lps", contact)
        object.__setattr__(self, "occlusal_force_dir_lps", force_raw)
        object.__setattr__(self, "crestal_bone_loss_mm", bone_loss)
        object.__setattr__(self, "crown_vertices_lps", crown_verts)

    def validate(self) -> None:
        _validate_site_spec_direct(self)


@dataclass(frozen=True)
class CrownImplantRatioThresholds:
    """Explicit caller-supplied C/I ratio and off-axis biomechanics thresholds (ZERO defaults)."""

    max_anatomical_ci_ratio: float
    max_clinical_ci_ratio: float
    max_occlusal_eccentricity_mm: float
    max_occlusal_eccentricity_to_diameter_ratio: float
    max_off_axis_load_angle_deg: float
    max_normalized_bending_lever_index: float
    min_engaged_intraosseous_length_mm: float

    def __post_init__(self) -> None:
        max_anat = _coerce_finite_float(self.max_anatomical_ci_ratio, "thresholds.max_anatomical_ci_ratio")
        if not (0.0 < max_anat <= _MAX_THR_RATIO):
            raise CrownImplantRatioError("thresholds.max_anatomical_ci_ratio: OUT_OF_RANGE")

        max_clin = _coerce_finite_float(self.max_clinical_ci_ratio, "thresholds.max_clinical_ci_ratio")
        if not (0.0 < max_clin <= _MAX_THR_RATIO):
            raise CrownImplantRatioError("thresholds.max_clinical_ci_ratio: OUT_OF_RANGE")

        max_ecc = _coerce_finite_float(
            self.max_occlusal_eccentricity_mm, "thresholds.max_occlusal_eccentricity_mm"
        )
        if not (0.0 <= max_ecc <= _MAX_THR_MM):
            raise CrownImplantRatioError("thresholds.max_occlusal_eccentricity_mm: OUT_OF_RANGE")

        max_ed = _coerce_finite_float(
            self.max_occlusal_eccentricity_to_diameter_ratio,
            "thresholds.max_occlusal_eccentricity_to_diameter_ratio",
        )
        if not (0.0 <= max_ed <= _MAX_THR_RATIO):
            raise CrownImplantRatioError("thresholds.max_occlusal_eccentricity_to_diameter_ratio: OUT_OF_RANGE")

        max_ang = _coerce_finite_float(
            self.max_off_axis_load_angle_deg, "thresholds.max_off_axis_load_angle_deg"
        )
        if not (0.0 <= max_ang <= _MAX_THR_ANGLE_DEG):
            raise CrownImplantRatioError("thresholds.max_off_axis_load_angle_deg: OUT_OF_RANGE")

        max_lever = _coerce_finite_float(
            self.max_normalized_bending_lever_index, "thresholds.max_normalized_bending_lever_index"
        )
        if not (0.0 <= max_lever <= _MAX_THR_LEVER_INDEX):
            raise CrownImplantRatioError("thresholds.max_normalized_bending_lever_index: OUT_OF_RANGE")

        min_anch = _coerce_finite_float(
            self.min_engaged_intraosseous_length_mm, "thresholds.min_engaged_intraosseous_length_mm"
        )
        if not (0.0 < min_anch <= _MAX_IMPLANT_LENGTH_MM):
            raise CrownImplantRatioError("thresholds.min_engaged_intraosseous_length_mm: OUT_OF_RANGE")

        object.__setattr__(self, "max_anatomical_ci_ratio", max_anat)
        object.__setattr__(self, "max_clinical_ci_ratio", max_clin)
        object.__setattr__(self, "max_occlusal_eccentricity_mm", max_ecc)
        object.__setattr__(self, "max_occlusal_eccentricity_to_diameter_ratio", max_ed)
        object.__setattr__(self, "max_off_axis_load_angle_deg", max_ang)
        object.__setattr__(self, "max_normalized_bending_lever_index", max_lever)
        object.__setattr__(self, "min_engaged_intraosseous_length_mm", min_anch)

    def validate(self) -> None:
        _validate_thresholds_direct(self)


@dataclass(frozen=True)
class CrownImplantRatioQC:
    """Self-verifying Crown-to-Implant ratio and off-axis occlusal lever-arm QC result."""

    case_id: str
    site_id: str
    site_spec: CrownImplantBiomechSpec
    thresholds: CrownImplantRatioThresholds
    anatomical_crown_height_mm: float
    clinical_crown_height_mm: float
    engaged_intraosseous_length_mm: float
    anatomical_ci_ratio: float
    clinical_ci_ratio: float
    occlusal_eccentricity_mm: float
    eccentricity_to_diameter_ratio: float
    off_axis_load_angle_deg: float
    normalized_bending_lever_index: float
    crown_vertex_count: int
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        _validate_qc_result_direct(self)

    def validate(self) -> None:
        _validate_qc_result_direct(self)


_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrownImplantBiomechSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrownImplantRatioThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CrownImplantRatioQC))


# ---------------------------------------------------------------------------
# Direct __dict__ Validators (immune to .validate monkeypatching)
# ---------------------------------------------------------------------------

def _validate_site_spec_direct(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _SPEC_FIELDS,
            label="site_spec",
            expected_type=CrownImplantBiomechSpec,
        )
    except PhiF06GuardError as exc:
        raise CrownImplantRatioError(str(exc)) from None

    sid = _guard_identifier(raw["site_id"], "site_spec.site_id")
    plat = _require_exact_vec3(raw["platform_center_lps"], "site_spec.platform_center_lps", max_abs=_MAX_COORD_MM)
    axis_raw = _require_exact_vec3(
        raw["axis_apical_to_coronal_lps"], "site_spec.axis_apical_to_coronal_lps", max_abs=None
    )
    u_axis = _safe_unit_vec3(axis_raw, "site_spec.axis_apical_to_coronal_lps")

    imp_len = _require_exact_float(raw["implant_length_mm"], "site_spec.implant_length_mm")
    if not (0.0 < imp_len <= _MAX_IMPLANT_LENGTH_MM):
        raise CrownImplantRatioError("site_spec.implant_length_mm: OUT_OF_RANGE")

    imp_rad = _require_exact_float(raw["implant_radius_mm"], "site_spec.implant_radius_mm")
    if not (0.0 < imp_rad <= _MAX_IMPLANT_RADIUS_MM):
        raise CrownImplantRatioError("site_spec.implant_radius_mm: OUT_OF_RANGE")

    contact = _require_exact_vec3(
        raw["occlusal_contact_point_lps"], "site_spec.occlusal_contact_point_lps", max_abs=_MAX_COORD_MM
    )
    force_raw = _require_exact_vec3(raw["occlusal_force_dir_lps"], "site_spec.occlusal_force_dir_lps", max_abs=None)
    f_unit = _safe_unit_vec3(force_raw, "site_spec.occlusal_force_dir_lps")

    bone_loss = _require_exact_float(raw["crestal_bone_loss_mm"], "site_spec.crestal_bone_loss_mm")
    if not (0.0 <= bone_loss < imp_len):
        raise CrownImplantRatioError("site_spec.crestal_bone_loss_mm: OUT_OF_RANGE")

    d_contact = (contact[0] - plat[0], contact[1] - plat[1], contact[2] - plat[2])
    if _dot3(d_contact, u_axis) <= 0.0:
        raise CrownImplantRatioError("site_spec.occlusal_contact_point_lps: NOT_CORONAL_TO_PLATFORM")

    crown_verts = _require_exact_crown_vertices(raw["crown_vertices_lps"])
    return {
        "site_id": sid,
        "platform_center_lps": plat,
        "axis_unit_lps": u_axis,
        "implant_length_mm": imp_len,
        "implant_radius_mm": imp_rad,
        "occlusal_contact_point_lps": contact,
        "force_unit_lps": f_unit,
        "crestal_bone_loss_mm": bone_loss,
        "crown_vertices_lps": crown_verts,
    }


def _validate_thresholds_direct(obj: object) -> Dict[str, float]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=CrownImplantRatioThresholds,
        )
    except PhiF06GuardError as exc:
        raise CrownImplantRatioError(str(exc)) from None

    max_anat = _require_exact_float(raw["max_anatomical_ci_ratio"], "thresholds.max_anatomical_ci_ratio")
    max_clin = _require_exact_float(raw["max_clinical_ci_ratio"], "thresholds.max_clinical_ci_ratio")
    max_ecc = _require_exact_float(raw["max_occlusal_eccentricity_mm"], "thresholds.max_occlusal_eccentricity_mm")
    max_ed = _require_exact_float(
        raw["max_occlusal_eccentricity_to_diameter_ratio"],
        "thresholds.max_occlusal_eccentricity_to_diameter_ratio",
    )
    max_ang = _require_exact_float(raw["max_off_axis_load_angle_deg"], "thresholds.max_off_axis_load_angle_deg")
    max_lever = _require_exact_float(
        raw["max_normalized_bending_lever_index"], "thresholds.max_normalized_bending_lever_index"
    )
    min_anch = _require_exact_float(
        raw["min_engaged_intraosseous_length_mm"], "thresholds.min_engaged_intraosseous_length_mm"
    )

    if not (0.0 < max_anat <= _MAX_THR_RATIO) or not (0.0 < max_clin <= _MAX_THR_RATIO):
        raise CrownImplantRatioError("thresholds: CI_RATIO_OUT_OF_RANGE")
    if not (0.0 <= max_ecc <= _MAX_THR_MM) or not (0.0 <= max_ed <= _MAX_THR_RATIO):
        raise CrownImplantRatioError("thresholds: ECCENTRICITY_OUT_OF_RANGE")
    if not (0.0 <= max_ang <= _MAX_THR_ANGLE_DEG) or not (0.0 <= max_lever <= _MAX_THR_LEVER_INDEX):
        raise CrownImplantRatioError("thresholds: ANGLE_OR_LEVER_OUT_OF_RANGE")
    if not (0.0 < min_anch <= _MAX_IMPLANT_LENGTH_MM):
        raise CrownImplantRatioError("thresholds.min_engaged_intraosseous_length_mm: OUT_OF_RANGE")

    return {
        "max_anatomical_ci_ratio": max_anat,
        "max_clinical_ci_ratio": max_clin,
        "max_occlusal_eccentricity_mm": max_ecc,
        "max_occlusal_eccentricity_to_diameter_ratio": max_ed,
        "max_off_axis_load_angle_deg": max_ang,
        "max_normalized_bending_lever_index": max_lever,
        "min_engaged_intraosseous_length_mm": min_anch,
    }


# ---------------------------------------------------------------------------
# Pure SE(3)-Invariant Crown-Implant Biomechanics Computation
# ---------------------------------------------------------------------------

def _compute_crown_implant_biomechanics(
    spec_clean: Dict[str, object],
    th: Dict[str, float],
) -> Dict[str, object]:
    plat: Tuple[float, float, float] = spec_clean["platform_center_lps"]  # type: ignore[assignment]
    u_axis: Tuple[float, float, float] = spec_clean["axis_unit_lps"]  # type: ignore[assignment]
    imp_len = float(spec_clean["implant_length_mm"])  # type: ignore[arg-type]
    imp_rad = float(spec_clean["implant_radius_mm"])  # type: ignore[arg-type]
    contact: Tuple[float, float, float] = spec_clean["occlusal_contact_point_lps"]  # type: ignore[assignment]
    f_unit: Tuple[float, float, float] = spec_clean["force_unit_lps"]  # type: ignore[assignment]
    bone_loss = float(spec_clean["crestal_bone_loss_mm"])  # type: ignore[arg-type]
    crown_verts: Optional[Tuple[Tuple[float, float, float], ...]] = spec_clean["crown_vertices_lps"]  # type: ignore[assignment]

    # Exact SE(3)-invariant relative contact vector (cancels any 1000 mm world offset)
    d_c = (contact[0] - plat[0], contact[1] - plat[1], contact[2] - plat[2])
    h_contact = _dot3(d_c, u_axis)
    if not math.isfinite(h_contact) or h_contact <= 0.0:
        raise CrownImplantRatioError("site_spec.occlusal_contact_point_lps: NOT_CORONAL_TO_PLATFORM")

    h_anat = h_contact
    v_count = 0
    if crown_verts is not None:
        v_count = len(crown_verts)
        for v in crown_verts:
            dv = (v[0] - plat[0], v[1] - plat[1], v[2] - plat[2])
            hv = _dot3(dv, u_axis)
            if hv > h_anat:
                h_anat = hv
    h_anat = _clean_zero(h_anat)

    l_clin = _clean_zero(imp_len - bone_loss)
    if not math.isfinite(l_clin) or l_clin <= 0.0:
        raise CrownImplantRatioError("site_spec: NON_POSITIVE_INTRAOSSEOUS_LENGTH")

    h_clin = _clean_zero(h_anat + bone_loss)
    anat_ci = _clean_zero(h_anat / imp_len)
    clin_ci = _clean_zero(h_clin / l_clin)

    # Exact perpendicular radial lever-arm distance from implant long axis
    d_perp = (
        d_c[0] - h_contact * u_axis[0],
        d_c[1] - h_contact * u_axis[1],
        d_c[2] - h_contact * u_axis[2],
    )
    r_ecc = _clean_zero(math.hypot(d_perp[0], d_perp[1], d_perp[2]))
    ecc_to_diam = _clean_zero(r_ecc / (2.0 * imp_rad))

    # Exact off-axis load angle alpha = angle(-occlusal_force_dir, axis_apical_to_coronal) via atan2
    f_up = (-f_unit[0], -f_unit[1], -f_unit[2])
    c_fu = _cross3(f_up, u_axis)
    sin_mag = math.hypot(c_fu[0], c_fu[1], c_fu[2])
    cos_val = _dot3(f_up, u_axis)
    alpha_rad = math.atan2(sin_mag, cos_val)
    alpha_deg = _clean_zero(math.degrees(alpha_rad))

    # Dimensionless bending lever index at first bone-to-implant contact crest fulcrum:
    # For compressive loads (0 <= alpha <= 90 deg), abs(cos(alpha)) == cos(alpha) exactly;
    # for non-compressive (> 90 deg), abs(cos(alpha)) remains strictly conservative.
    m_norm = _clean_zero((r_ecc * abs(math.cos(alpha_rad)) + h_clin * math.sin(alpha_rad)) / imp_rad)

    for metric_val in (h_anat, h_clin, l_clin, anat_ci, clin_ci, r_ecc, ecc_to_diam, alpha_deg, m_norm):
        if not math.isfinite(metric_val):
            raise CrownImplantRatioError("metrics: NON_FINITE_COMPUTED_METRIC")

    # Closed failure enum evaluation with scale-aware ULP boundary tolerance
    reasons: List[str] = []
    if anat_ci > th["max_anatomical_ci_ratio"] + _btol(th["max_anatomical_ci_ratio"]):
        reasons.append("ANATOMICAL_CI_RATIO_EXCEEDED")
    if clin_ci > th["max_clinical_ci_ratio"] + _btol(th["max_clinical_ci_ratio"]):
        reasons.append("CLINICAL_CI_RATIO_EXCEEDED")
    if r_ecc > th["max_occlusal_eccentricity_mm"] + _btol(th["max_occlusal_eccentricity_mm"]):
        reasons.append("OCCLUSAL_ECCENTRICITY_EXCEEDED")
    if ecc_to_diam > th["max_occlusal_eccentricity_to_diameter_ratio"] + _btol(
        th["max_occlusal_eccentricity_to_diameter_ratio"]
    ):
        reasons.append("ECCENTRICITY_TO_DIAMETER_EXCEEDED")
    if alpha_deg > th["max_off_axis_load_angle_deg"] + _btol(th["max_off_axis_load_angle_deg"]):
        reasons.append("OFF_AXIS_LOAD_ANGLE_EXCEEDED")
    if m_norm > th["max_normalized_bending_lever_index"] + _btol(th["max_normalized_bending_lever_index"]):
        reasons.append("BENDING_LEVER_INDEX_EXCEEDED")
    if l_clin < th["min_engaged_intraosseous_length_mm"] - _btol(th["min_engaged_intraosseous_length_mm"]):
        reasons.append("INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE")

    passed = len(reasons) == 0
    return {
        "site_id": spec_clean["site_id"],
        "anatomical_crown_height_mm": h_anat,
        "clinical_crown_height_mm": h_clin,
        "engaged_intraosseous_length_mm": l_clin,
        "anatomical_ci_ratio": anat_ci,
        "clinical_ci_ratio": clin_ci,
        "occlusal_eccentricity_mm": r_ecc,
        "eccentricity_to_diameter_ratio": ecc_to_diam,
        "off_axis_load_angle_deg": alpha_deg,
        "normalized_bending_lever_index": m_norm,
        "crown_vertex_count": v_count,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "failure_reasons": tuple(reasons),
    }


def _validate_qc_result_direct(qc_obj: object) -> None:
    try:
        raw = _validate_strict_dataclass_dict(
            qc_obj,
            _QC_FIELDS,
            label="crown_implant_qc",
            expected_type=CrownImplantRatioQC,
        )
    except PhiF06GuardError as exc:
        raise CrownImplantRatioError(str(exc)) from None

    _guard_identifier(raw["case_id"], "case_id")
    site_id = _guard_identifier(raw["site_id"], "site_id")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise CrownImplantRatioError("frame: MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise CrownImplantRatioError("units: MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise CrownImplantRatioError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise CrownImplantRatioError("review_mode: MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise CrownImplantRatioError("requires_doctor_confirmation: MUST_BE_TRUE")

    spec_clean = _validate_site_spec_direct(raw["site_spec"])
    th_clean = _validate_thresholds_direct(raw["thresholds"])

    if site_id != spec_clean["site_id"]:
        raise CrownImplantRatioError("site_id: MISMATCH_SITE_SPEC")

    try:
        reasons = _validate_closed_failure_reasons(
            raw["failure_reasons"],
            CROWN_IMPLANT_RATIO_FAILURE_REASON_SET,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise CrownImplantRatioError(str(exc)) from None

    status = raw["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise CrownImplantRatioError("status: INVALID_STATUS")
    passed = _require_exact_bool(raw["passed"], "passed")
    v_count = _require_exact_int(raw["crown_vertex_count"], "crown_vertex_count")

    exp = _compute_crown_implant_biomechanics(spec_clean, th_clean)

    if v_count != exp["crown_vertex_count"]:
        raise CrownImplantRatioError("crown_vertex_count: MISMATCH_RECOMPUTED")

    for fkey in (
        "anatomical_crown_height_mm",
        "clinical_crown_height_mm",
        "engaged_intraosseous_length_mm",
        "anatomical_ci_ratio",
        "clinical_ci_ratio",
        "occlusal_eccentricity_mm",
        "eccentricity_to_diameter_ratio",
        "off_axis_load_angle_deg",
        "normalized_bending_lever_index",
    ):
        af = _require_exact_float(raw[fkey], fkey)
        if not _fmatch(af, float(exp[fkey])):  # type: ignore[arg-type]
            raise CrownImplantRatioError(f"{fkey}: MISMATCH_RECOMPUTED")

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise CrownImplantRatioError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def evaluate_crown_implant_ratio_qc(
    site_spec: CrownImplantBiomechSpec,
    *,
    thresholds: CrownImplantRatioThresholds,
    case_id: str = "CIR-46",
) -> CrownImplantRatioQC:
    """Evaluate anatomical/clinical C/I ratio, occlusal eccentricity, and bending lever index QC.

    Parameters:
        site_spec: :class:`CrownImplantBiomechSpec` in ``CBCT_LPS`` (mm).
        thresholds: Explicit :class:`CrownImplantRatioThresholds` (ZERO clinical defaults).
        case_id: Clean PHI/F06-free identifier (default ``"CIR-46"``).

    Returns:
        Self-verifying :class:`CrownImplantRatioQC` (always ``ESTIMATED`` / ``draft_ai``,
        ``requires_doctor_confirmation=True``).
    """
    clean_case_id = _guard_identifier(case_id, "case_id")
    spec_clean = _validate_site_spec_direct(site_spec)
    th_clean = _validate_thresholds_direct(thresholds)
    res = _compute_crown_implant_biomechanics(spec_clean, th_clean)

    return CrownImplantRatioQC(
        case_id=clean_case_id,
        site_id=str(res["site_id"]),
        site_spec=site_spec,
        thresholds=thresholds,
        anatomical_crown_height_mm=float(res["anatomical_crown_height_mm"]),  # type: ignore[arg-type]
        clinical_crown_height_mm=float(res["clinical_crown_height_mm"]),  # type: ignore[arg-type]
        engaged_intraosseous_length_mm=float(res["engaged_intraosseous_length_mm"]),  # type: ignore[arg-type]
        anatomical_ci_ratio=float(res["anatomical_ci_ratio"]),  # type: ignore[arg-type]
        clinical_ci_ratio=float(res["clinical_ci_ratio"]),  # type: ignore[arg-type]
        occlusal_eccentricity_mm=float(res["occlusal_eccentricity_mm"]),  # type: ignore[arg-type]
        eccentricity_to_diameter_ratio=float(res["eccentricity_to_diameter_ratio"]),  # type: ignore[arg-type]
        off_axis_load_angle_deg=float(res["off_axis_load_angle_deg"]),  # type: ignore[arg-type]
        normalized_bending_lever_index=float(res["normalized_bending_lever_index"]),  # type: ignore[arg-type]
        crown_vertex_count=int(res["crown_vertex_count"]),  # type: ignore[arg-type]
        status=str(res["status"]),
        passed=bool(res["passed"]),
        failure_reasons=res["failure_reasons"],  # type: ignore[arg-type]
    )
