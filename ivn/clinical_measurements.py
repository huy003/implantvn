"""Chairside 3D clinical measurement engine in ``CBCT_LPS`` (mm) — DoD #9.

Implements four Blue Sky Plan-style, strictly ``SE(3)``-invariant clinical measurement
primitives plus a stateful annotation store with bounded undo/redo and strict
``dibix.measurements.v1`` JSON serialization ready for ``.ivnsess.json`` embedding:

1. :class:`LinearRulerMeasurement` (:func:`measure_3d_distance`)
2. :class:`AngleProtractorMeasurement` (:func:`measure_3point_angle`)
3. :class:`HazardDistanceProbe` (:func:`measure_point_to_hazard_curve`)
4. :class:`RidgeCrossSectionCaliper` (:func:`measure_ridge_caliper`)
5. :class:`MeasurementAnnotationSet` (add/remove/rename/clear/undo/redo/transform_se3/JSON)

Design invariants:
- Single coordinate frame ``CBCT_LPS`` (mm). Rigid transforms validated and applied
  exclusively through :mod:`ivn.frames` (no ad-hoc coordinate sign flips).
- Zero-echo PHI, DICOM PS3.15, path, long-digit-run, and F06 bone-density validation
  delegated to :mod:`ivn.phi_f06_guard`.
- Pure Python + NumPy only (Python 3.9+ AST clean, no Qt/VTK/network, local preset read at import).
- Fail closed on NaN/Inf, bools, degenerate geometry, non-rigid transforms, tampered
  scalars, unknown/missing schema fields, and PHI/F06 strings.
- Research prototype: ridge caliper sizing recommendations are strictly marked
  ``estimated_only=True`` and ``clinician_approval_required=True``.
- Clean-room BSR parity alignment (``docs/research/R-08_bsr_exhaustion_part1.md``,
  ``R-14_blueskyplan_deep_l3.md``, ``R-16_blueskyplan_l3_part3.md``, ``R-18``,
  ``R-26``, ``R-32``; ``config/presets/canal_bsr_observed.json`` observed manual
  example nerve radius ``1.25 mm``, ``requires_doctor_confirmation=true``;
  ``config/presets/socket_engagement_qc_ivn.json`` ``1.5 mm`` buccal plate,
  ``ivn_estimated_no_bsr_formula`` — R-08 confirms BSR has no bone/ridge caliper
  threshold; ``real_case_unlock_TEMPLATE.json`` T20 / BSR ``CImplantValidator``
  ``0x140b2ade0`` ``2.0 mm`` nerve safety margin).
  Euclidean distance and view-independent ``atan2`` ``[0, 180]`` deg angle follow
  R-08/R-14/R-32 (failing closed on degenerate vectors rather than returning 0).
  Cross-checked against cloned MIT/Apache OSS references (clean-room math only,
  no code copied): ``dentistry-implant-planner/dentistry/plan_safety.py``
  (``SAFETY_MARGIN_MM=2.00``, ``ADJACENT_MARGIN_MM=1.50``, ``TIGHT_BAND_MM=0.50``),
  ``dentistry/ridge.py`` (CBCT gain ``0.47x-2.60x``, fail-closed),
  ``web/js/62-plan-ruler.js`` (metric cross-section only),
  ``Dental-CBCT-Viewer/src/core/safety.ts`` (``distPointToSegment3``),
  ``src/core/measureStats.ts`` (angle; upgraded to ``atan2`` + fail-closed), and
  ``DentCraft/crates/dentcraft-design/src/crown.rs`` (``polyline_distance``;
  guarded here against zero/subnormal segments).
  Default ``hazard_radius_mm`` stays ``0.0`` (centerline) unless the caller
  explicitly supplies a curve radius such as ``1.25 mm``; uncalibrated HU/GV
  density claims remain strictly rejected by :mod:`ivn.phi_f06_guard` (F06).
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import frames
from .phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_pseudonymous_id,
)

__all__ = [
    "SCHEMA_VERSION",
    "FRAME_ID",
    "UNIT",
    "SAFETY_BANDS",
    "DEFAULT_SAFETY_MARGIN_MM",
    "DEFAULT_MIN_BONE_PLATE_MM",
    "DEFAULT_APICAL_SAFETY_MARGIN_MM",
    "ClinicalMeasurementError",
    "LinearRulerMeasurement",
    "AngleProtractorMeasurement",
    "HazardDistanceProbe",
    "RidgeCrossSectionCaliper",
    "ClinicalMeasurement",
    "MeasurementAnnotationSet",
    "measure_3d_distance",
    "measure_3point_angle",
    "measure_point_to_hazard_curve",
    "measure_ridge_caliper",
    "measurement_from_dict",
]

SCHEMA_VERSION = "dibix.measurements.v1"
FRAME_ID = "CBCT_LPS"
UNIT = "mm"
SAFETY_BANDS: FrozenSet[str] = frozenset({"SAFE", "CAUTION", "DANGER_BREACH"})

_MIN_LENGTH_MM = 1.0e-6
_MAX_COORD_MM = 1.0e12
_MAX_RADIUS_MM = 1.0e6
_MAX_POLYLINE_POINTS = 100_000
_MAX_ITEMS = 4096
_MAX_TOTAL_POLYLINE_POINTS = 200_000
_MAX_HISTORY_LIMIT = 1024
_MAX_SEQ = 99_999_999
_MAX_LABEL_LEN = 128
_UNIT_TOL = 1.0e-6
_REL_CONSISTENCY_TOL = 1.0e-6
_ABS_CONSISTENCY_TOL = 1.0e-6
_ANGLE_CONSISTENCY_TOL_DEG = 1.0e-6
_AUTO_ID_RE = re.compile(r"\Ameas-([0-9]{1,8})\Z")

_EXACT_INT_TYPES: FrozenSet[type] = frozenset(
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
_EXACT_REAL_TYPES: FrozenSet[type] = frozenset(
    set(_EXACT_INT_TYPES) | {float, np.float16, np.float32, np.float64}
)

_LINEAR_KEYS: FrozenSet[str] = frozenset(
    {
        "measurement_type",
        "measurement_id",
        "label",
        "p1_lps",
        "p2_lps",
        "distance_mm",
        "reference_up_lps",
        "vertical_mm",
        "horizontal_mm",
        "signed_vertical_mm",
        "frame_id",
        "unit",
    }
)
_ANGLE_KEYS: FrozenSet[str] = frozenset(
    {
        "measurement_type",
        "measurement_id",
        "label",
        "p_a_lps",
        "vertex_lps",
        "p_c_lps",
        "angle_deg",
        "leg_a_mm",
        "leg_c_mm",
        "frame_id",
        "unit",
    }
)
_HAZARD_KEYS: FrozenSet[str] = frozenset(
    {
        "measurement_type",
        "measurement_id",
        "label",
        "point_lps",
        "polyline_lps",
        "closest_lps",
        "closest_segment_index",
        "closest_segment_t",
        "center_distance_mm",
        "hazard_radius_mm",
        "surface_clearance_mm",
        "safety_margin_mm",
        "caution_margin_mm",
        "safety_band",
        "penetrates_hazard",
        "frame_id",
        "unit",
    }
)
_RIDGE_KEYS: FrozenSet[str] = frozenset(
    {
        "measurement_type",
        "measurement_id",
        "label",
        "crest_lps",
        "buccal_lps",
        "lingual_lps",
        "floor_lps",
        "occlusal_up_lps",
        "ridge_width_mm",
        "vertical_height_mm",
        "raw_buccolingual_3d_mm",
        "raw_crest_floor_3d_mm",
        "min_bone_plate_mm",
        "apical_safety_margin_mm",
        "recommended_max_diameter_mm",
        "recommended_max_length_mm",
        "has_positive_envelope",
        "estimated_only",
        "clinician_approval_required",
        "frame_id",
        "unit",
    }
)
_SET_KEYS: FrozenSet[str] = frozenset(
    {
        "schema",
        "frame_id",
        "unit",
        "max_history",
        "next_seq",
        "items",
    }
)


class ClinicalMeasurementError(ValueError):
    """Fail-closed domain error for invalid clinical measurements, transforms, or PHI/F06 leaks."""


Point3 = Tuple[float, float, float]


# ---------------------------------------------------------------------------
# Strict validation and overflow-safe Euclidean helpers
# ---------------------------------------------------------------------------
def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _consistency_tol(scale_value: float) -> float:
    return _REL_CONSISTENCY_TOL * max(1.0, abs(scale_value))


def _as_finite_float(
    value: object,
    name: str,
    *,
    json_strict: bool = False,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    vtype = type(value)
    if json_strict:
        if vtype is not int and vtype is not float:
            raise ClinicalMeasurementError(f"{name}: expected JSON number (int or float)")
    elif vtype not in _EXACT_REAL_TYPES:
        raise ClinicalMeasurementError(f"{name}: expected finite real number (no bool/str/complex)")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ClinicalMeasurementError(f"{name}: cannot convert to float") from exc
    if not math.isfinite(out):
        raise ClinicalMeasurementError(f"{name}: value must be finite")
    if min_value is not None:
        if strict_min:
            if out <= min_value:
                raise ClinicalMeasurementError(f"{name}: must be > {min_value}")
        else:
            if out < min_value:
                raise ClinicalMeasurementError(f"{name}: must be >= {min_value}")
    if max_value is not None and out > max_value:
        raise ClinicalMeasurementError(f"{name}: exceeds maximum {max_value}")
    return _clean_zero(out)


def _measurement_defaults() -> Tuple[float, float]:
    """Use the literature section only, separate from BP!141453bf0 imaging parameters.

    LIT_THRESHOLDS #1 (DOI 10.1111/clr.13309) and #6 (DOI 10.1111/clr.14029,
    10.1902/annals.2000.5.1.119). The symmetric caliper reserves the larger wall
    on both sides. The apical default is for IAN, override for other hazards.
    """
    path = Path(__file__).resolve().parents[1] / "config" / "presets" / "bone_limits_bsr_observed.json"
    params = json.loads(path.read_text(encoding="utf-8"))["clinical_measurements"]
    if (params["preset_source"] != "literature" or params["requires_doctor_confirmation"] is not True
            or not params["ian_sources"] or not params["wall_sources"]):
        raise ClinicalMeasurementError("Missing clinical measurement preset provenance")

    def mm(key: str) -> float:
        return _as_finite_float(params[key], key, json_strict=True, min_value=0.0, strict_min=True)

    return mm("ian_margin_mm"), max(mm("buccal_wall_mm"), mm("lingual_wall_mm"))


DEFAULT_SAFETY_MARGIN_MM, DEFAULT_MIN_BONE_PLATE_MM = _measurement_defaults()
DEFAULT_APICAL_SAFETY_MARGIN_MM = DEFAULT_SAFETY_MARGIN_MM


def _as_exact_int(
    value: object,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    if type(value) is not int:
        raise ClinicalMeasurementError(f"{name}: expected exact int (no bool/float)")
    if min_value is not None and value < min_value:
        raise ClinicalMeasurementError(f"{name}: must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ClinicalMeasurementError(f"{name}: must be <= {max_value}")
    return value


def _as_exact_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ClinicalMeasurementError(f"{name}: expected exact bool")
    return value


def _as_point3(value: object, name: str, *, json_strict: bool = False) -> Point3:
    if json_strict:
        if type(value) is not list or len(value) != 3:
            raise ClinicalMeasurementError(f"{name}: expected JSON list of 3 finite numbers")
        coords = tuple(
            _as_finite_float(
                item,
                f"{name}[{idx}]",
                json_strict=True,
                min_value=-_MAX_COORD_MM,
                max_value=_MAX_COORD_MM,
            )
            for idx, item in enumerate(value)
        )
        return (coords[0], coords[1], coords[2])

    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise ClinicalMeasurementError(f"{name}: expected 3 coordinates")
        raw_items = value
    elif vtype is np.ndarray:
        if value.ndim != 1 or value.shape != (3,):  # type: ignore[attr-defined]
            raise ClinicalMeasurementError(f"{name}: expected ndarray shape (3,)")
        if value.dtype.kind not in "iuf":  # type: ignore[attr-defined]
            raise ClinicalMeasurementError(f"{name}: ndarray must have real numeric dtype")
        raw_items = value.tolist()  # type: ignore[attr-defined]
    else:
        raise ClinicalMeasurementError(f"{name}: expected tuple, list, or 1D ndarray of length 3")

    coords = tuple(
        _as_finite_float(
            item,
            f"{name}[{idx}]",
            min_value=-_MAX_COORD_MM,
            max_value=_MAX_COORD_MM,
        )
        for idx, item in enumerate(raw_items)  # type: ignore[arg-type]
    )
    return (coords[0], coords[1], coords[2])


def _as_polyline(value: object, name: str, *, json_strict: bool = False) -> Tuple[Point3, ...]:
    if json_strict:
        if type(value) is not list:
            raise ClinicalMeasurementError(f"{name}: expected JSON list of 3D points")
        if len(value) < 2:
            raise ClinicalMeasurementError(f"{name}: polyline requires at least 2 points")
        if len(value) > _MAX_POLYLINE_POINTS:
            raise ClinicalMeasurementError(f"{name}: exceeds max polyline length {_MAX_POLYLINE_POINTS}")
        return tuple(_as_point3(pt, f"{name}[{idx}]", json_strict=True) for idx, pt in enumerate(value))

    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) < 2:  # type: ignore[arg-type]
            raise ClinicalMeasurementError(f"{name}: polyline requires at least 2 points")
        if len(value) > _MAX_POLYLINE_POINTS:  # type: ignore[arg-type]
            raise ClinicalMeasurementError(f"{name}: exceeds max polyline length {_MAX_POLYLINE_POINTS}")
        return tuple(_as_point3(pt, f"{name}[{idx}]") for idx, pt in enumerate(value))  # type: ignore[arg-type]
    if vtype is np.ndarray:
        if value.ndim != 2 or value.shape[1] != 3:  # type: ignore[attr-defined]
            raise ClinicalMeasurementError(f"{name}: expected ndarray shape (N, 3)")
        if value.shape[0] < 2:  # type: ignore[attr-defined]
            raise ClinicalMeasurementError(f"{name}: polyline requires at least 2 points")
        if value.shape[0] > _MAX_POLYLINE_POINTS:  # type: ignore[attr-defined]
            raise ClinicalMeasurementError(f"{name}: exceeds max polyline length {_MAX_POLYLINE_POINTS}")
        if value.dtype.kind not in "iuf":  # type: ignore[attr-defined]
            raise ClinicalMeasurementError(f"{name}: ndarray must have real numeric dtype")
        arr = np.asarray(value, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ClinicalMeasurementError(f"{name}: contains NaN or Inf")
        if float(np.max(np.abs(arr))) > _MAX_COORD_MM:
            raise ClinicalMeasurementError(f"{name}: coordinate exceeds max magnitude {_MAX_COORD_MM}")
        return tuple(
            (_clean_zero(float(row[0])), _clean_zero(float(row[1])), _clean_zero(float(row[2])))
            for row in arr
        )
    raise ClinicalMeasurementError(f"{name}: expected tuple, list, or (N, 3) ndarray")


def _safe_norm3(vec: np.ndarray, name: str) -> float:
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ClinicalMeasurementError(f"{name}: vector must be finite shape (3,)")
    scale = float(np.max(np.abs(vec)))
    if not math.isfinite(scale):
        raise ClinicalMeasurementError(f"{name}: vector magnitude is not finite")
    if scale == 0.0:
        return 0.0
    scaled = vec / scale
    sn = float(math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2])))
    norm = scale * sn
    if not math.isfinite(norm):
        raise ClinicalMeasurementError(f"{name}: vector norm overflow")
    return _clean_zero(norm)


def _safe_unit3(vec: np.ndarray, name: str, *, min_norm: float = _MIN_LENGTH_MM) -> Tuple[np.ndarray, float]:
    norm = _safe_norm3(vec, name)
    if norm <= min_norm:
        raise ClinicalMeasurementError(f"{name}: degenerate zero-length vector")
    scale = float(np.max(np.abs(vec)))
    scaled = vec / scale
    sn = float(math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2])))
    unit = scaled / sn
    if not np.all(np.isfinite(unit)):
        raise ClinicalMeasurementError(f"{name}: unit vector is not finite")
    unorm = float(math.hypot(float(unit[0]), float(unit[1]), float(unit[2])))
    if not math.isfinite(unorm) or abs(unorm - 1.0) > 1.0e-9:
        raise ClinicalMeasurementError(f"{name}: failed unit normalization")
    return unit, norm


def _validate_unit_tuple(vec: Point3, name: str) -> Point3:
    arr = np.asarray(vec, dtype=np.float64)
    norm = _safe_norm3(arr, name)
    if abs(norm - 1.0) > _UNIT_TOL:
        raise ClinicalMeasurementError(f"{name}: must be a unit vector")
    return vec


def _validate_label(label: object, *, field_name: str = "label") -> str:
    try:
        return validate_clean_identifier(
            label,
            field_name=field_name,
            ascii_only=False,
            max_len=_MAX_LABEL_LEN,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
            allow_clinician_title=False,
        )
    except PhiF06GuardError as exc:
        raise ClinicalMeasurementError(str(exc)) from None


def _validate_optional_id(measurement_id: object, *, required: bool = False) -> Optional[str]:
    if measurement_id is None:
        if required:
            raise ClinicalMeasurementError("measurement_id: required non-empty pseudonymous id")
        return None
    try:
        return validate_pseudonymous_id(
            measurement_id,
            field_name="measurement_id",
            max_len=_MAX_LABEL_LEN,
            allow_dot=True,
        )
    except PhiF06GuardError as exc:
        raise ClinicalMeasurementError(str(exc)) from None


def _validate_frame_and_unit(frame_id: object, unit: object) -> None:
    if type(frame_id) is not str or frame_id != FRAME_ID:
        raise ClinicalMeasurementError(f"frame_id: must be {FRAME_ID!r}")
    if type(unit) is not str or unit != UNIT:
        raise ClinicalMeasurementError(f"unit: must be {UNIT!r}")


def _validate_strict_dict_keys(obj: object, expected_keys: FrozenSet[str], name: str) -> Dict[str, Any]:
    if type(obj) is not dict:
        raise ClinicalMeasurementError(f"{name}: expected exact dict")
    keys = list(obj.keys())
    if not all(type(k) is str for k in keys):
        raise ClinicalMeasurementError(f"{name}: all keys must be exact str")
    key_set = set(keys)
    if key_set != expected_keys:
        unknown = sorted(key_set - expected_keys)
        missing = sorted(expected_keys - key_set)
        parts: List[str] = []
        if unknown:
            parts.append(f"unknown={len(unknown)}")
        if missing:
            parts.append(f"missing={len(missing)}")
        raise ClinicalMeasurementError(f"{name}: schema key mismatch ({', '.join(parts)})")
    return obj


def _validate_rigid_4x4(transform_4x4: object) -> np.ndarray:
    try:
        mat = frames._as_matrix_4x4(transform_4x4, name="transform_se3")
        frames.assert_rigid(mat, name="transform_se3")
    except frames.FrameError as exc:
        raise ClinicalMeasurementError(f"transform_se3: {exc}") from exc
    return mat


def _apply_rigid_point(mat: np.ndarray, pt: Point3, name: str) -> Point3:
    try:
        out = frames.apply(mat, np.asarray(pt, dtype=np.float64))[0]
    except frames.FrameError as exc:
        raise ClinicalMeasurementError(f"{name}: {exc}") from exc
    coords = tuple(
        _as_finite_float(
            float(out[idx]),
            f"{name}[{idx}]",
            min_value=-_MAX_COORD_MM,
            max_value=_MAX_COORD_MM,
        )
        for idx in range(3)
    )
    return (coords[0], coords[1], coords[2])


def _apply_rigid_points(mat: np.ndarray, pts: Tuple[Point3, ...], name: str) -> Tuple[Point3, ...]:
    try:
        out = frames.apply(mat, np.asarray(pts, dtype=np.float64))
    except frames.FrameError as exc:
        raise ClinicalMeasurementError(f"{name}: {exc}") from exc
    if not np.all(np.isfinite(out)):
        raise ClinicalMeasurementError(f"{name}: non-finite coordinates after transform")
    if float(np.max(np.abs(out))) > _MAX_COORD_MM:
        raise ClinicalMeasurementError(f"{name}: coordinate exceeds max magnitude {_MAX_COORD_MM}")
    return tuple(
        (_clean_zero(float(row[0])), _clean_zero(float(row[1])), _clean_zero(float(row[2])))
        for row in out
    )


def _apply_rigid_unit_dir(mat: np.ndarray, unit_vec: Point3, name: str) -> Point3:
    rot = mat[:3, :3]
    arr = np.asarray(unit_vec, dtype=np.float64)
    out = rot @ arr
    unit_out, _ = _safe_unit3(out, name)
    return (
        _clean_zero(float(unit_out[0])),
        _clean_zero(float(unit_out[1])),
        _clean_zero(float(unit_out[2])),
    )


def _closest_point_on_polyline(
    point: np.ndarray,
    poly: np.ndarray,
) -> Tuple[int, float, Point3, float]:
    """Exact analytical point-to-polyline projection (overflow-safe, deterministic tie-break)."""
    qa = poly[:-1]
    qb = poly[1:]
    ab = qb - qa
    seg_max = np.max(np.abs(ab), axis=1)
    nonzero = seg_max > 0.0
    safe_max = np.where(nonzero, seg_max, 1.0)
    ab_s = ab / safe_max[:, None]
    ab_len_s = np.sqrt(np.sum(ab_s * ab_s, axis=1))
    seg_len = seg_max * ab_len_s
    total_len = float(np.sum(seg_len))
    if not math.isfinite(total_len) or total_len <= _MIN_LENGTH_MM:
        raise ClinicalMeasurementError("polyline_lps: degenerate zero-length curve")

    safe_len_s = np.where(ab_len_s > 0.0, ab_len_s, 1.0)
    u = ab_s / safe_len_s[:, None]
    w = point[None, :] - qa
    proj_len = np.sum(w * u, axis=1)
    safe_seg_len = np.where(seg_len > 0.0, seg_len, 1.0)
    interior = nonzero & (proj_len > 0.0) & (proj_len < seg_len)
    t_arr = np.where(nonzero & (proj_len >= seg_len), 1.0, 0.0)
    np.divide(proj_len, safe_seg_len, out=t_arr, where=interior)
    if not np.all(np.isfinite(t_arr)):
        raise ClinicalMeasurementError("hazard_distance: non-finite segment parameter")

    proj = qa + t_arr[:, None] * ab
    proj = np.where((t_arr == 0.0)[:, None], qa, np.where((t_arr == 1.0)[:, None], qb, proj))

    diff = point[None, :] - proj
    diff_max = np.max(np.abs(diff), axis=1)
    safe_dmax = np.where(diff_max > 0.0, diff_max, 1.0)
    diff_s = diff / safe_dmax[:, None]
    dists = diff_max * np.sqrt(np.sum(diff_s * diff_s, axis=1))
    if not np.all(np.isfinite(dists)):
        raise ClinicalMeasurementError("hazard_distance: non-finite segment distance")

    best_idx = int(np.argmin(dists))
    best_t = _clean_zero(float(t_arr[best_idx]))
    best_dist = _clean_zero(float(dists[best_idx]))
    best_pt = (
        _clean_zero(float(proj[best_idx, 0])),
        _clean_zero(float(proj[best_idx, 1])),
        _clean_zero(float(proj[best_idx, 2])),
    )
    return best_idx, best_t, best_pt, best_dist


def _classify_safety_band(
    surface_clearance_mm: float,
    safety_margin_mm: float,
    caution_margin_mm: float,
) -> str:
    if surface_clearance_mm < 0.0:
        return "DANGER_BREACH"
    if surface_clearance_mm >= safety_margin_mm:
        return "SAFE"
    if surface_clearance_mm >= caution_margin_mm:
        return "CAUTION"
    return "DANGER_BREACH"


def _reject_json_constant(token: str) -> Any:
    raise ClinicalMeasurementError(f"JSON: non-finite numeric constant forbidden ({token!r})")


def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ClinicalMeasurementError("JSON: duplicate object key forbidden")
        out[key] = val
    return out


# ---------------------------------------------------------------------------
# Measurement Primitives (all frozen dataclasses in CBCT_LPS mm)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LinearRulerMeasurement:
    """Exact 3D Euclidean ruler in ``CBCT_LPS`` (mm) with optional frame decomposition."""

    p1_lps: Point3
    p2_lps: Point3
    distance_mm: float
    label: str = "Linear Ruler"
    measurement_id: Optional[str] = None
    reference_up_lps: Optional[Point3] = None
    vertical_mm: Optional[float] = None
    horizontal_mm: Optional[float] = None
    signed_vertical_mm: Optional[float] = None
    frame_id: str = FRAME_ID
    unit: str = UNIT
    measurement_type: str = "linear_ruler"

    def __post_init__(self) -> None:
        _validate_frame_and_unit(self.frame_id, self.unit)
        if type(self.measurement_type) is not str or self.measurement_type != "linear_ruler":
            raise ClinicalMeasurementError("measurement_type: must be 'linear_ruler'")
        p1 = _as_point3(self.p1_lps, "p1_lps")
        p2 = _as_point3(self.p2_lps, "p2_lps")
        lbl = _validate_label(self.label, field_name="label")
        mid = _validate_optional_id(self.measurement_id, required=False)
        dist = _as_finite_float(self.distance_mm, "distance_mm", min_value=_MIN_LENGTH_MM, strict_min=True)

        delta = np.asarray(p2, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
        recomputed_dist = _safe_norm3(delta, "delta_lps")
        if recomputed_dist <= _MIN_LENGTH_MM:
            raise ClinicalMeasurementError("p1_lps/p2_lps: coincident zero-length segment")
        if abs(dist - recomputed_dist) > _consistency_tol(recomputed_dist):
            raise ClinicalMeasurementError("distance_mm: inconsistent with endpoints")

        ref_up: Optional[Point3] = None
        vert: Optional[float] = None
        horiz: Optional[float] = None
        signed_vert: Optional[float] = None

        has_decomp = any(
            v is not None for v in (self.reference_up_lps, self.vertical_mm, self.horizontal_mm, self.signed_vertical_mm)
        )
        if has_decomp:
            if any(
                v is None for v in (self.reference_up_lps, self.vertical_mm, self.horizontal_mm, self.signed_vertical_mm)
            ):
                raise ClinicalMeasurementError("frame decomposition fields must all be set or all be None")
            ref_up = _validate_unit_tuple(_as_point3(self.reference_up_lps, "reference_up_lps"), "reference_up_lps")
            vert = _as_finite_float(self.vertical_mm, "vertical_mm", min_value=0.0)
            horiz = _as_finite_float(self.horizontal_mm, "horizontal_mm", min_value=0.0)
            signed_vert = _as_finite_float(self.signed_vertical_mm, "signed_vertical_mm")

            u_arr = np.asarray(ref_up, dtype=np.float64)
            rec_signed = _clean_zero(float(np.dot(delta, u_arr)))
            rec_vert = abs(rec_signed)
            rec_horiz = _safe_norm3(delta - rec_signed * u_arr, "horizontal_vec")
            tol = _consistency_tol(recomputed_dist)
            if abs(signed_vert - rec_signed) > tol:
                raise ClinicalMeasurementError("signed_vertical_mm: inconsistent with reference_up_lps")
            if abs(vert - rec_vert) > tol:
                raise ClinicalMeasurementError("vertical_mm: inconsistent with reference_up_lps")
            if abs(horiz - rec_horiz) > tol:
                raise ClinicalMeasurementError("horizontal_mm: inconsistent with reference_up_lps")

        object.__setattr__(self, "p1_lps", p1)
        object.__setattr__(self, "p2_lps", p2)
        object.__setattr__(self, "distance_mm", dist)
        object.__setattr__(self, "label", lbl)
        object.__setattr__(self, "measurement_id", mid)
        object.__setattr__(self, "reference_up_lps", ref_up)
        object.__setattr__(self, "vertical_mm", vert)
        object.__setattr__(self, "horizontal_mm", horiz)
        object.__setattr__(self, "signed_vertical_mm", signed_vert)

    def transformed_se3(self, transform_4x4: object) -> "LinearRulerMeasurement":
        """Return a rigidly transformed copy preserving all scalar invariants."""
        mat = _validate_rigid_4x4(transform_4x4)
        new_p1 = _apply_rigid_point(mat, self.p1_lps, "p1_lps")
        new_p2 = _apply_rigid_point(mat, self.p2_lps, "p2_lps")
        new_up = (
            _apply_rigid_unit_dir(mat, self.reference_up_lps, "reference_up_lps")
            if self.reference_up_lps is not None
            else None
        )
        return LinearRulerMeasurement(
            p1_lps=new_p1,
            p2_lps=new_p2,
            distance_mm=self.distance_mm,
            label=self.label,
            measurement_id=self.measurement_id,
            reference_up_lps=new_up,
            vertical_mm=self.vertical_mm,
            horizontal_mm=self.horizontal_mm,
            signed_vertical_mm=self.signed_vertical_mm,
            frame_id=self.frame_id,
            unit=self.unit,
            measurement_type=self.measurement_type,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "measurement_type": self.measurement_type,
            "measurement_id": self.measurement_id,
            "label": self.label,
            "p1_lps": list(self.p1_lps),
            "p2_lps": list(self.p2_lps),
            "distance_mm": self.distance_mm,
            "reference_up_lps": list(self.reference_up_lps) if self.reference_up_lps is not None else None,
            "vertical_mm": self.vertical_mm,
            "horizontal_mm": self.horizontal_mm,
            "signed_vertical_mm": self.signed_vertical_mm,
            "frame_id": self.frame_id,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, data: object, *, require_id: bool = False) -> "LinearRulerMeasurement":
        obj = _validate_strict_dict_keys(data, _LINEAR_KEYS, "LinearRulerMeasurement")
        if type(obj["measurement_type"]) is not str or obj["measurement_type"] != "linear_ruler":
            raise ClinicalMeasurementError("measurement_type: must be 'linear_ruler'")
        mid = _validate_optional_id(obj["measurement_id"], required=require_id)
        ref_raw = obj["reference_up_lps"]
        ref_up = _as_point3(ref_raw, "reference_up_lps", json_strict=True) if ref_raw is not None else None
        vert = _as_finite_float(obj["vertical_mm"], "vertical_mm", json_strict=True) if obj["vertical_mm"] is not None else None
        horiz = _as_finite_float(obj["horizontal_mm"], "horizontal_mm", json_strict=True) if obj["horizontal_mm"] is not None else None
        signed_vert = (
            _as_finite_float(obj["signed_vertical_mm"], "signed_vertical_mm", json_strict=True)
            if obj["signed_vertical_mm"] is not None
            else None
        )
        return cls(
            p1_lps=_as_point3(obj["p1_lps"], "p1_lps", json_strict=True),
            p2_lps=_as_point3(obj["p2_lps"], "p2_lps", json_strict=True),
            distance_mm=_as_finite_float(obj["distance_mm"], "distance_mm", json_strict=True),
            label=_validate_label(obj["label"], field_name="label"),
            measurement_id=mid,
            reference_up_lps=ref_up,
            vertical_mm=vert,
            horizontal_mm=horiz,
            signed_vertical_mm=signed_vert,
            frame_id=obj["frame_id"],
            unit=obj["unit"],
            measurement_type=obj["measurement_type"],
        )


@dataclass(frozen=True)
class AngleProtractorMeasurement:
    """Numerically stable 3-point angle protractor in ``[0.0, 180.0]`` degrees."""

    p_a_lps: Point3
    vertex_lps: Point3
    p_c_lps: Point3
    angle_deg: float
    leg_a_mm: float
    leg_c_mm: float
    label: str = "Angle Protractor"
    measurement_id: Optional[str] = None
    frame_id: str = FRAME_ID
    unit: str = UNIT
    measurement_type: str = "angle_protractor"

    def __post_init__(self) -> None:
        _validate_frame_and_unit(self.frame_id, self.unit)
        if type(self.measurement_type) is not str or self.measurement_type != "angle_protractor":
            raise ClinicalMeasurementError("measurement_type: must be 'angle_protractor'")
        pa = _as_point3(self.p_a_lps, "p_a_lps")
        vx = _as_point3(self.vertex_lps, "vertex_lps")
        pc = _as_point3(self.p_c_lps, "p_c_lps")
        lbl = _validate_label(self.label, field_name="label")
        mid = _validate_optional_id(self.measurement_id, required=False)
        angle = _as_finite_float(self.angle_deg, "angle_deg", min_value=0.0, max_value=180.0)
        leg_a = _as_finite_float(self.leg_a_mm, "leg_a_mm", min_value=_MIN_LENGTH_MM, strict_min=True)
        leg_c = _as_finite_float(self.leg_c_mm, "leg_c_mm", min_value=_MIN_LENGTH_MM, strict_min=True)

        rec_angle, rec_la, rec_lc = _compute_3point_angle(pa, vx, pc)
        if abs(leg_a - rec_la) > _consistency_tol(rec_la):
            raise ClinicalMeasurementError("leg_a_mm: inconsistent with endpoints")
        if abs(leg_c - rec_lc) > _consistency_tol(rec_lc):
            raise ClinicalMeasurementError("leg_c_mm: inconsistent with endpoints")
        if abs(angle - rec_angle) > _ANGLE_CONSISTENCY_TOL_DEG:
            raise ClinicalMeasurementError("angle_deg: inconsistent with endpoints")

        object.__setattr__(self, "p_a_lps", pa)
        object.__setattr__(self, "vertex_lps", vx)
        object.__setattr__(self, "p_c_lps", pc)
        object.__setattr__(self, "angle_deg", angle)
        object.__setattr__(self, "leg_a_mm", leg_a)
        object.__setattr__(self, "leg_c_mm", leg_c)
        object.__setattr__(self, "label", lbl)
        object.__setattr__(self, "measurement_id", mid)

    def transformed_se3(self, transform_4x4: object) -> "AngleProtractorMeasurement":
        """Return a rigidly transformed copy preserving all scalar invariants."""
        mat = _validate_rigid_4x4(transform_4x4)
        return AngleProtractorMeasurement(
            p_a_lps=_apply_rigid_point(mat, self.p_a_lps, "p_a_lps"),
            vertex_lps=_apply_rigid_point(mat, self.vertex_lps, "vertex_lps"),
            p_c_lps=_apply_rigid_point(mat, self.p_c_lps, "p_c_lps"),
            angle_deg=self.angle_deg,
            leg_a_mm=self.leg_a_mm,
            leg_c_mm=self.leg_c_mm,
            label=self.label,
            measurement_id=self.measurement_id,
            frame_id=self.frame_id,
            unit=self.unit,
            measurement_type=self.measurement_type,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "measurement_type": self.measurement_type,
            "measurement_id": self.measurement_id,
            "label": self.label,
            "p_a_lps": list(self.p_a_lps),
            "vertex_lps": list(self.vertex_lps),
            "p_c_lps": list(self.p_c_lps),
            "angle_deg": self.angle_deg,
            "leg_a_mm": self.leg_a_mm,
            "leg_c_mm": self.leg_c_mm,
            "frame_id": self.frame_id,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, data: object, *, require_id: bool = False) -> "AngleProtractorMeasurement":
        obj = _validate_strict_dict_keys(data, _ANGLE_KEYS, "AngleProtractorMeasurement")
        if type(obj["measurement_type"]) is not str or obj["measurement_type"] != "angle_protractor":
            raise ClinicalMeasurementError("measurement_type: must be 'angle_protractor'")
        mid = _validate_optional_id(obj["measurement_id"], required=require_id)
        return cls(
            p_a_lps=_as_point3(obj["p_a_lps"], "p_a_lps", json_strict=True),
            vertex_lps=_as_point3(obj["vertex_lps"], "vertex_lps", json_strict=True),
            p_c_lps=_as_point3(obj["p_c_lps"], "p_c_lps", json_strict=True),
            angle_deg=_as_finite_float(obj["angle_deg"], "angle_deg", json_strict=True),
            leg_a_mm=_as_finite_float(obj["leg_a_mm"], "leg_a_mm", json_strict=True),
            leg_c_mm=_as_finite_float(obj["leg_c_mm"], "leg_c_mm", json_strict=True),
            label=_validate_label(obj["label"], field_name="label"),
            measurement_id=mid,
            frame_id=obj["frame_id"],
            unit=obj["unit"],
            measurement_type=obj["measurement_type"],
        )


@dataclass(frozen=True)
class HazardDistanceProbe:
    """Exact analytical point-to-polyline hazard curve clearance probe in ``CBCT_LPS`` (mm)."""

    point_lps: Point3
    polyline_lps: Tuple[Point3, ...]
    closest_lps: Point3
    closest_segment_index: int
    closest_segment_t: float
    center_distance_mm: float
    hazard_radius_mm: float
    surface_clearance_mm: float
    safety_margin_mm: float
    caution_margin_mm: float
    safety_band: str
    penetrates_hazard: bool
    label: str = "Hazard Distance"
    measurement_id: Optional[str] = None
    frame_id: str = FRAME_ID
    unit: str = UNIT
    measurement_type: str = "hazard_distance"

    def __post_init__(self) -> None:
        _validate_frame_and_unit(self.frame_id, self.unit)
        if type(self.measurement_type) is not str or self.measurement_type != "hazard_distance":
            raise ClinicalMeasurementError("measurement_type: must be 'hazard_distance'")
        pt = _as_point3(self.point_lps, "point_lps")
        poly = _as_polyline(self.polyline_lps, "polyline_lps")
        closest = _as_point3(self.closest_lps, "closest_lps")
        seg_idx = _as_exact_int(
            self.closest_segment_index,
            "closest_segment_index",
            min_value=0,
            max_value=len(poly) - 2,
        )
        seg_t = _as_finite_float(self.closest_segment_t, "closest_segment_t", min_value=0.0, max_value=1.0)
        center_dist = _as_finite_float(self.center_distance_mm, "center_distance_mm", min_value=0.0)
        haz_r = _as_finite_float(
            self.hazard_radius_mm, "hazard_radius_mm", min_value=0.0, max_value=_MAX_RADIUS_MM
        )
        clearance = _as_finite_float(self.surface_clearance_mm, "surface_clearance_mm")
        safety_m = _as_finite_float(
            self.safety_margin_mm,
            "safety_margin_mm",
            min_value=0.0,
            max_value=_MAX_RADIUS_MM,
            strict_min=True,
        )
        caution_m = _as_finite_float(
            self.caution_margin_mm,
            "caution_margin_mm",
            min_value=0.0,
            max_value=safety_m,
        )
        if type(self.safety_band) is not str or self.safety_band not in SAFETY_BANDS:
            raise ClinicalMeasurementError("safety_band: invalid clinical safety band")
        penetrates = _as_exact_bool(self.penetrates_hazard, "penetrates_hazard")
        lbl = _validate_label(self.label, field_name="label")
        mid = _validate_optional_id(self.measurement_id, required=False)

        pt_arr = np.asarray(pt, dtype=np.float64)
        poly_arr = np.asarray(poly, dtype=np.float64)
        closest_arr = np.asarray(closest, dtype=np.float64)

        seg_a = poly_arr[seg_idx]
        seg_b = poly_arr[seg_idx + 1]
        seg_len = _safe_norm3(seg_b - seg_a, "closest_segment")
        if seg_len == 0.0 and seg_t != 0.0:
            raise ClinicalMeasurementError("closest_segment_t: must be 0.0 on zero-length segment")
        interp = seg_a + seg_t * (seg_b - seg_a)
        closest_tol = 1.0e-12 * max(
            1.0,
            seg_len,
            float(np.max(np.abs(seg_a))),
            float(np.max(np.abs(seg_b))),
        )
        if _safe_norm3(closest_arr - interp, "closest_error") > closest_tol:
            raise ClinicalMeasurementError("closest_lps: inconsistent with segment index and parameter")

        stored_pt_dist = _safe_norm3(pt_arr - closest_arr, "point_to_closest")
        if abs(center_dist - stored_pt_dist) > _consistency_tol(stored_pt_dist):
            raise ClinicalMeasurementError("center_distance_mm: inconsistent with closest_lps")

        _, _, _, rec_dist = _closest_point_on_polyline(pt_arr, poly_arr)
        if abs(center_dist - rec_dist) > _consistency_tol(rec_dist):
            raise ClinicalMeasurementError("center_distance_mm: not the minimum distance to polyline_lps")

        expected_clearance = _clean_zero(center_dist - haz_r)
        if abs(clearance - expected_clearance) > 1.0e-12 * max(1.0, abs(center_dist), haz_r):
            raise ClinicalMeasurementError("surface_clearance_mm: inconsistent with center distance and radius")

        expected_band = _classify_safety_band(expected_clearance, safety_m, caution_m)
        if (
            self.safety_band != expected_band
            or _classify_safety_band(clearance, safety_m, caution_m) != expected_band
        ):
            raise ClinicalMeasurementError("safety_band: inconsistent with surface_clearance_mm and margins")
        expected_pen = expected_clearance < 0.0
        if penetrates is not expected_pen or (clearance < 0.0) is not expected_pen:
            raise ClinicalMeasurementError("penetrates_hazard: inconsistent with surface_clearance_mm")

        object.__setattr__(self, "point_lps", pt)
        object.__setattr__(self, "polyline_lps", poly)
        object.__setattr__(self, "closest_lps", closest)
        object.__setattr__(self, "closest_segment_index", seg_idx)
        object.__setattr__(self, "closest_segment_t", seg_t)
        object.__setattr__(self, "center_distance_mm", center_dist)
        object.__setattr__(self, "hazard_radius_mm", haz_r)
        object.__setattr__(self, "surface_clearance_mm", clearance)
        object.__setattr__(self, "safety_margin_mm", safety_m)
        object.__setattr__(self, "caution_margin_mm", caution_m)
        object.__setattr__(self, "penetrates_hazard", penetrates)
        object.__setattr__(self, "label", lbl)
        object.__setattr__(self, "measurement_id", mid)

    def transformed_se3(self, transform_4x4: object) -> "HazardDistanceProbe":
        """Return a rigidly transformed copy preserving all scalar invariants."""
        mat = _validate_rigid_4x4(transform_4x4)
        return HazardDistanceProbe(
            point_lps=_apply_rigid_point(mat, self.point_lps, "point_lps"),
            polyline_lps=_apply_rigid_points(mat, self.polyline_lps, "polyline_lps"),
            closest_lps=_apply_rigid_point(mat, self.closest_lps, "closest_lps"),
            closest_segment_index=self.closest_segment_index,
            closest_segment_t=self.closest_segment_t,
            center_distance_mm=self.center_distance_mm,
            hazard_radius_mm=self.hazard_radius_mm,
            surface_clearance_mm=self.surface_clearance_mm,
            safety_margin_mm=self.safety_margin_mm,
            caution_margin_mm=self.caution_margin_mm,
            safety_band=self.safety_band,
            penetrates_hazard=self.penetrates_hazard,
            label=self.label,
            measurement_id=self.measurement_id,
            frame_id=self.frame_id,
            unit=self.unit,
            measurement_type=self.measurement_type,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "measurement_type": self.measurement_type,
            "measurement_id": self.measurement_id,
            "label": self.label,
            "point_lps": list(self.point_lps),
            "polyline_lps": [list(pt) for pt in self.polyline_lps],
            "closest_lps": list(self.closest_lps),
            "closest_segment_index": self.closest_segment_index,
            "closest_segment_t": self.closest_segment_t,
            "center_distance_mm": self.center_distance_mm,
            "hazard_radius_mm": self.hazard_radius_mm,
            "surface_clearance_mm": self.surface_clearance_mm,
            "safety_margin_mm": self.safety_margin_mm,
            "caution_margin_mm": self.caution_margin_mm,
            "safety_band": self.safety_band,
            "penetrates_hazard": self.penetrates_hazard,
            "frame_id": self.frame_id,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, data: object, *, require_id: bool = False) -> "HazardDistanceProbe":
        obj = _validate_strict_dict_keys(data, _HAZARD_KEYS, "HazardDistanceProbe")
        if type(obj["measurement_type"]) is not str or obj["measurement_type"] != "hazard_distance":
            raise ClinicalMeasurementError("measurement_type: must be 'hazard_distance'")
        mid = _validate_optional_id(obj["measurement_id"], required=require_id)
        return cls(
            point_lps=_as_point3(obj["point_lps"], "point_lps", json_strict=True),
            polyline_lps=_as_polyline(obj["polyline_lps"], "polyline_lps", json_strict=True),
            closest_lps=_as_point3(obj["closest_lps"], "closest_lps", json_strict=True),
            closest_segment_index=_as_exact_int(obj["closest_segment_index"], "closest_segment_index"),
            closest_segment_t=_as_finite_float(obj["closest_segment_t"], "closest_segment_t", json_strict=True),
            center_distance_mm=_as_finite_float(obj["center_distance_mm"], "center_distance_mm", json_strict=True),
            hazard_radius_mm=_as_finite_float(obj["hazard_radius_mm"], "hazard_radius_mm", json_strict=True),
            surface_clearance_mm=_as_finite_float(
                obj["surface_clearance_mm"], "surface_clearance_mm", json_strict=True
            ),
            safety_margin_mm=_as_finite_float(obj["safety_margin_mm"], "safety_margin_mm", json_strict=True),
            caution_margin_mm=_as_finite_float(obj["caution_margin_mm"], "caution_margin_mm", json_strict=True),
            safety_band=obj["safety_band"],
            penetrates_hazard=_as_exact_bool(obj["penetrates_hazard"], "penetrates_hazard"),
            label=_validate_label(obj["label"], field_name="label"),
            measurement_id=mid,
            frame_id=obj["frame_id"],
            unit=obj["unit"],
            measurement_type=obj["measurement_type"],
        )


@dataclass(frozen=True)
class RidgeCrossSectionCaliper:
    """Blue Sky Plan-style dual ridge caliper (ESTIMATED, clinician approval required)."""

    crest_lps: Point3
    buccal_lps: Point3
    lingual_lps: Point3
    floor_lps: Point3
    occlusal_up_lps: Point3
    ridge_width_mm: float
    vertical_height_mm: float
    raw_buccolingual_3d_mm: float
    raw_crest_floor_3d_mm: float
    min_bone_plate_mm: float
    apical_safety_margin_mm: float
    recommended_max_diameter_mm: Optional[float]
    recommended_max_length_mm: Optional[float]
    has_positive_envelope: bool
    estimated_only: bool = True
    clinician_approval_required: bool = True
    label: str = "Ridge Caliper"
    measurement_id: Optional[str] = None
    frame_id: str = FRAME_ID
    unit: str = UNIT
    measurement_type: str = "ridge_caliper"

    def __post_init__(self) -> None:
        _validate_frame_and_unit(self.frame_id, self.unit)
        if type(self.measurement_type) is not str or self.measurement_type != "ridge_caliper":
            raise ClinicalMeasurementError("measurement_type: must be 'ridge_caliper'")
        if type(self.estimated_only) is not bool or self.estimated_only is not True:
            raise ClinicalMeasurementError("estimated_only: must strictly be True")
        if type(self.clinician_approval_required) is not bool or self.clinician_approval_required is not True:
            raise ClinicalMeasurementError("clinician_approval_required: must strictly be True")

        crest = _as_point3(self.crest_lps, "crest_lps")
        buccal = _as_point3(self.buccal_lps, "buccal_lps")
        lingual = _as_point3(self.lingual_lps, "lingual_lps")
        floor = _as_point3(self.floor_lps, "floor_lps")
        up = _validate_unit_tuple(_as_point3(self.occlusal_up_lps, "occlusal_up_lps"), "occlusal_up_lps")
        lbl = _validate_label(self.label, field_name="label")
        mid = _validate_optional_id(self.measurement_id, required=False)

        plate = _as_finite_float(
            self.min_bone_plate_mm, "min_bone_plate_mm", min_value=0.0, max_value=_MAX_RADIUS_MM, strict_min=True
        )
        apical = _as_finite_float(
            self.apical_safety_margin_mm,
            "apical_safety_margin_mm",
            min_value=0.0,
            max_value=_MAX_RADIUS_MM,
            strict_min=True,
        )
        width = _as_finite_float(self.ridge_width_mm, "ridge_width_mm", min_value=_MIN_LENGTH_MM, strict_min=True)
        height = _as_finite_float(
            self.vertical_height_mm, "vertical_height_mm", min_value=_MIN_LENGTH_MM, strict_min=True
        )
        raw_bl = _as_finite_float(
            self.raw_buccolingual_3d_mm, "raw_buccolingual_3d_mm", min_value=_MIN_LENGTH_MM, strict_min=True
        )
        raw_cf = _as_finite_float(
            self.raw_crest_floor_3d_mm, "raw_crest_floor_3d_mm", min_value=_MIN_LENGTH_MM, strict_min=True
        )
        has_env = _as_exact_bool(self.has_positive_envelope, "has_positive_envelope")

        (
            rec_width,
            rec_height,
            rec_raw_bl,
            rec_raw_cf,
        ) = _compute_ridge_scalars(crest, buccal, lingual, floor, up)
        if abs(width - rec_width) > _consistency_tol(rec_raw_bl):
            raise ClinicalMeasurementError("ridge_width_mm: inconsistent with buccal/lingual landmarks")
        if abs(height - rec_height) > _consistency_tol(rec_raw_cf):
            raise ClinicalMeasurementError("vertical_height_mm: inconsistent with crest/floor landmarks")
        if abs(raw_bl - rec_raw_bl) > _consistency_tol(rec_raw_bl):
            raise ClinicalMeasurementError("raw_buccolingual_3d_mm: inconsistent with buccal/lingual landmarks")
        if abs(raw_cf - rec_raw_cf) > _consistency_tol(rec_raw_cf):
            raise ClinicalMeasurementError("raw_crest_floor_3d_mm: inconsistent with crest/floor landmarks")

        avail_d = width - 2.0 * plate
        if avail_d > 0.0:
            if self.recommended_max_diameter_mm is None:
                raise ClinicalMeasurementError("recommended_max_diameter_mm: missing positive value")
            rec_d = _as_finite_float(
                self.recommended_max_diameter_mm,
                "recommended_max_diameter_mm",
                min_value=0.0,
                strict_min=True,
            )
            if abs(rec_d - avail_d) > _consistency_tol(width) or rec_d > avail_d + 1.0e-9 * max(1.0, width):
                raise ClinicalMeasurementError("recommended_max_diameter_mm: violates bone plate margin")
        else:
            if self.recommended_max_diameter_mm is not None:
                raise ClinicalMeasurementError("recommended_max_diameter_mm: must be None when width <= 2*plate")
            rec_d = None

        avail_l = height - apical
        if avail_l > 0.0:
            if self.recommended_max_length_mm is None:
                raise ClinicalMeasurementError("recommended_max_length_mm: missing positive value")
            rec_l = _as_finite_float(
                self.recommended_max_length_mm,
                "recommended_max_length_mm",
                min_value=0.0,
                strict_min=True,
            )
            if abs(rec_l - avail_l) > _consistency_tol(height) or rec_l > avail_l + 1.0e-9 * max(1.0, height):
                raise ClinicalMeasurementError("recommended_max_length_mm: violates apical safety margin")
        else:
            if self.recommended_max_length_mm is not None:
                raise ClinicalMeasurementError("recommended_max_length_mm: must be None when height <= margin")
            rec_l = None

        expected_env = rec_d is not None and rec_l is not None
        if has_env is not expected_env:
            raise ClinicalMeasurementError("has_positive_envelope: inconsistent with recommended envelope")

        object.__setattr__(self, "crest_lps", crest)
        object.__setattr__(self, "buccal_lps", buccal)
        object.__setattr__(self, "lingual_lps", lingual)
        object.__setattr__(self, "floor_lps", floor)
        object.__setattr__(self, "occlusal_up_lps", up)
        object.__setattr__(self, "ridge_width_mm", width)
        object.__setattr__(self, "vertical_height_mm", height)
        object.__setattr__(self, "raw_buccolingual_3d_mm", raw_bl)
        object.__setattr__(self, "raw_crest_floor_3d_mm", raw_cf)
        object.__setattr__(self, "min_bone_plate_mm", plate)
        object.__setattr__(self, "apical_safety_margin_mm", apical)
        object.__setattr__(self, "recommended_max_diameter_mm", rec_d)
        object.__setattr__(self, "recommended_max_length_mm", rec_l)
        object.__setattr__(self, "has_positive_envelope", has_env)
        object.__setattr__(self, "label", lbl)
        object.__setattr__(self, "measurement_id", mid)

    def transformed_se3(self, transform_4x4: object) -> "RidgeCrossSectionCaliper":
        """Return a rigidly transformed copy preserving all scalar invariants."""
        mat = _validate_rigid_4x4(transform_4x4)
        return RidgeCrossSectionCaliper(
            crest_lps=_apply_rigid_point(mat, self.crest_lps, "crest_lps"),
            buccal_lps=_apply_rigid_point(mat, self.buccal_lps, "buccal_lps"),
            lingual_lps=_apply_rigid_point(mat, self.lingual_lps, "lingual_lps"),
            floor_lps=_apply_rigid_point(mat, self.floor_lps, "floor_lps"),
            occlusal_up_lps=_apply_rigid_unit_dir(mat, self.occlusal_up_lps, "occlusal_up_lps"),
            ridge_width_mm=self.ridge_width_mm,
            vertical_height_mm=self.vertical_height_mm,
            raw_buccolingual_3d_mm=self.raw_buccolingual_3d_mm,
            raw_crest_floor_3d_mm=self.raw_crest_floor_3d_mm,
            min_bone_plate_mm=self.min_bone_plate_mm,
            apical_safety_margin_mm=self.apical_safety_margin_mm,
            recommended_max_diameter_mm=self.recommended_max_diameter_mm,
            recommended_max_length_mm=self.recommended_max_length_mm,
            has_positive_envelope=self.has_positive_envelope,
            estimated_only=self.estimated_only,
            clinician_approval_required=self.clinician_approval_required,
            label=self.label,
            measurement_id=self.measurement_id,
            frame_id=self.frame_id,
            unit=self.unit,
            measurement_type=self.measurement_type,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "measurement_type": self.measurement_type,
            "measurement_id": self.measurement_id,
            "label": self.label,
            "crest_lps": list(self.crest_lps),
            "buccal_lps": list(self.buccal_lps),
            "lingual_lps": list(self.lingual_lps),
            "floor_lps": list(self.floor_lps),
            "occlusal_up_lps": list(self.occlusal_up_lps),
            "ridge_width_mm": self.ridge_width_mm,
            "vertical_height_mm": self.vertical_height_mm,
            "raw_buccolingual_3d_mm": self.raw_buccolingual_3d_mm,
            "raw_crest_floor_3d_mm": self.raw_crest_floor_3d_mm,
            "min_bone_plate_mm": self.min_bone_plate_mm,
            "apical_safety_margin_mm": self.apical_safety_margin_mm,
            "recommended_max_diameter_mm": self.recommended_max_diameter_mm,
            "recommended_max_length_mm": self.recommended_max_length_mm,
            "has_positive_envelope": self.has_positive_envelope,
            "estimated_only": self.estimated_only,
            "clinician_approval_required": self.clinician_approval_required,
            "frame_id": self.frame_id,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, data: object, *, require_id: bool = False) -> "RidgeCrossSectionCaliper":
        obj = _validate_strict_dict_keys(data, _RIDGE_KEYS, "RidgeCrossSectionCaliper")
        if type(obj["measurement_type"]) is not str or obj["measurement_type"] != "ridge_caliper":
            raise ClinicalMeasurementError("measurement_type: must be 'ridge_caliper'")
        mid = _validate_optional_id(obj["measurement_id"], required=require_id)
        raw_d = obj["recommended_max_diameter_mm"]
        raw_l = obj["recommended_max_length_mm"]
        rec_d = _as_finite_float(raw_d, "recommended_max_diameter_mm", json_strict=True) if raw_d is not None else None
        rec_l = _as_finite_float(raw_l, "recommended_max_length_mm", json_strict=True) if raw_l is not None else None
        return cls(
            crest_lps=_as_point3(obj["crest_lps"], "crest_lps", json_strict=True),
            buccal_lps=_as_point3(obj["buccal_lps"], "buccal_lps", json_strict=True),
            lingual_lps=_as_point3(obj["lingual_lps"], "lingual_lps", json_strict=True),
            floor_lps=_as_point3(obj["floor_lps"], "floor_lps", json_strict=True),
            occlusal_up_lps=_as_point3(obj["occlusal_up_lps"], "occlusal_up_lps", json_strict=True),
            ridge_width_mm=_as_finite_float(obj["ridge_width_mm"], "ridge_width_mm", json_strict=True),
            vertical_height_mm=_as_finite_float(obj["vertical_height_mm"], "vertical_height_mm", json_strict=True),
            raw_buccolingual_3d_mm=_as_finite_float(
                obj["raw_buccolingual_3d_mm"], "raw_buccolingual_3d_mm", json_strict=True
            ),
            raw_crest_floor_3d_mm=_as_finite_float(
                obj["raw_crest_floor_3d_mm"], "raw_crest_floor_3d_mm", json_strict=True
            ),
            min_bone_plate_mm=_as_finite_float(obj["min_bone_plate_mm"], "min_bone_plate_mm", json_strict=True),
            apical_safety_margin_mm=_as_finite_float(
                obj["apical_safety_margin_mm"], "apical_safety_margin_mm", json_strict=True
            ),
            recommended_max_diameter_mm=rec_d,
            recommended_max_length_mm=rec_l,
            has_positive_envelope=_as_exact_bool(obj["has_positive_envelope"], "has_positive_envelope"),
            estimated_only=_as_exact_bool(obj["estimated_only"], "estimated_only"),
            clinician_approval_required=_as_exact_bool(
                obj["clinician_approval_required"], "clinician_approval_required"
            ),
            label=_validate_label(obj["label"], field_name="label"),
            measurement_id=mid,
            frame_id=obj["frame_id"],
            unit=obj["unit"],
            measurement_type=obj["measurement_type"],
        )


ClinicalMeasurement = Union[
    LinearRulerMeasurement,
    AngleProtractorMeasurement,
    HazardDistanceProbe,
    RidgeCrossSectionCaliper,
]

_EXACT_MEASUREMENT_TYPES: FrozenSet[type] = frozenset(
    {
        LinearRulerMeasurement,
        AngleProtractorMeasurement,
        HazardDistanceProbe,
        RidgeCrossSectionCaliper,
    }
)


# ---------------------------------------------------------------------------
# Internal pure compute helpers
# ---------------------------------------------------------------------------
def _compute_3point_angle(p_a: Point3, vertex: Point3, p_c: Point3) -> Tuple[float, float, float]:
    va = np.asarray(p_a, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    vc = np.asarray(p_c, dtype=np.float64) - np.asarray(vertex, dtype=np.float64)
    u_hat, len_a = _safe_unit3(va, "leg_a")
    v_hat, len_c = _safe_unit3(vc, "leg_c")
    cross_vec = np.cross(u_hat, v_hat)
    sin_mag = _safe_norm3(cross_vec, "cross_uv")
    cos_val = float(np.dot(u_hat, v_hat))
    angle_rad = math.atan2(sin_mag, cos_val)
    angle_deg = math.degrees(angle_rad)
    if not math.isfinite(angle_deg):
        raise ClinicalMeasurementError("angle_deg: non-finite angle result")
    angle_deg = min(180.0, max(0.0, _clean_zero(angle_deg)))
    return angle_deg, len_a, len_c


def _compute_ridge_scalars(
    crest: Point3,
    buccal: Point3,
    lingual: Point3,
    floor: Point3,
    up_unit: Point3,
) -> Tuple[float, float, float, float]:
    u_arr = np.asarray(up_unit, dtype=np.float64)
    bl = np.asarray(buccal, dtype=np.float64) - np.asarray(lingual, dtype=np.float64)
    cf = np.asarray(crest, dtype=np.float64) - np.asarray(floor, dtype=np.float64)

    raw_bl = _safe_norm3(bl, "raw_buccolingual_3d")
    raw_cf = _safe_norm3(cf, "raw_crest_floor_3d")
    bl_horiz = bl - float(np.dot(bl, u_arr)) * u_arr
    width = _safe_norm3(bl_horiz, "ridge_width")
    height = _clean_zero(float(np.dot(cf, u_arr)))
    if width <= _MIN_LENGTH_MM:
        raise ClinicalMeasurementError("buccal_lps/lingual_lps: degenerate zero horizontal ridge width")
    if height <= _MIN_LENGTH_MM:
        raise ClinicalMeasurementError(
            "crest_lps/floor_lps: crest must lie strictly coronal to floor along occlusal_up_lps"
        )
    return width, height, raw_bl, raw_cf


# ---------------------------------------------------------------------------
# Public factory functions
# ---------------------------------------------------------------------------
def measure_3d_distance(
    p1_lps: Sequence[float],
    p2_lps: Sequence[float],
    label: str = "Linear Ruler",
    *,
    reference_up_lps: Optional[Sequence[float]] = None,
    measurement_id: Optional[str] = None,
) -> LinearRulerMeasurement:
    """Measure exact 3D Euclidean distance in ``CBCT_LPS`` (mm).

    When ``reference_up_lps`` is supplied (any non-zero finite direction vector in
    ``CBCT_LPS``), also decomposes the displacement into ``vertical_mm``,
    ``signed_vertical_mm``, and perpendicular ``horizontal_mm``.
    """
    p1 = _as_point3(p1_lps, "p1_lps")
    p2 = _as_point3(p2_lps, "p2_lps")
    lbl = _validate_label(label, field_name="label")
    mid = _validate_optional_id(measurement_id, required=False)

    delta = np.asarray(p2, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    dist = _safe_norm3(delta, "delta_lps")
    if dist <= _MIN_LENGTH_MM:
        raise ClinicalMeasurementError("p1_lps/p2_lps: coincident zero-length segment")

    ref_up: Optional[Point3] = None
    vert: Optional[float] = None
    horiz: Optional[float] = None
    signed_vert: Optional[float] = None
    if reference_up_lps is not None:
        up_raw = _as_point3(reference_up_lps, "reference_up_lps")
        up_unit, _ = _safe_unit3(np.asarray(up_raw, dtype=np.float64), "reference_up_lps")
        ref_up = (
            _clean_zero(float(up_unit[0])),
            _clean_zero(float(up_unit[1])),
            _clean_zero(float(up_unit[2])),
        )
        signed_vert = _clean_zero(float(np.dot(delta, up_unit)))
        vert = abs(signed_vert)
        horiz = _safe_norm3(delta - signed_vert * up_unit, "horizontal_vec")

    return LinearRulerMeasurement(
        p1_lps=p1,
        p2_lps=p2,
        distance_mm=dist,
        label=lbl,
        measurement_id=mid,
        reference_up_lps=ref_up,
        vertical_mm=vert,
        horizontal_mm=horiz,
        signed_vertical_mm=signed_vert,
    )


def measure_3point_angle(
    p_a_lps: Sequence[float],
    vertex_lps: Sequence[float],
    p_c_lps: Sequence[float],
    label: str = "Angle Protractor",
    *,
    measurement_id: Optional[str] = None,
) -> AngleProtractorMeasurement:
    """Measure the exact 3-point angle at ``vertex_lps`` using ``atan2(||u x v||, u . v)``."""
    pa = _as_point3(p_a_lps, "p_a_lps")
    vx = _as_point3(vertex_lps, "vertex_lps")
    pc = _as_point3(p_c_lps, "p_c_lps")
    lbl = _validate_label(label, field_name="label")
    mid = _validate_optional_id(measurement_id, required=False)
    angle_deg, len_a, len_c = _compute_3point_angle(pa, vx, pc)
    return AngleProtractorMeasurement(
        p_a_lps=pa,
        vertex_lps=vx,
        p_c_lps=pc,
        angle_deg=angle_deg,
        leg_a_mm=len_a,
        leg_c_mm=len_c,
        label=lbl,
        measurement_id=mid,
    )


def measure_point_to_hazard_curve(
    point_lps: Sequence[float],
    polyline_lps: Sequence[Sequence[float]],
    hazard_radius_mm: float = 0.0,
    safety_margin_mm: float = DEFAULT_SAFETY_MARGIN_MM,
    label: str = "Hazard Distance",
    *,
    caution_margin_mm: Optional[float] = None,
    measurement_id: Optional[str] = None,
) -> HazardDistanceProbe:
    """Compute exact analytical point-to-polyline closest point, clearance, and safety band.

    Default bands when ``safety_margin_mm=2.0`` and ``caution_margin_mm=None``:
    - ``"SAFE"``: ``surface_clearance_mm >= 2.0``
    - ``"CAUTION"``: ``1.0 <= surface_clearance_mm < 2.0``
    - ``"DANGER_BREACH"``: ``surface_clearance_mm < 1.0`` (including ``< 0.0``)
    """
    pt = _as_point3(point_lps, "point_lps")
    poly = _as_polyline(polyline_lps, "polyline_lps")
    haz_r = _as_finite_float(
        hazard_radius_mm, "hazard_radius_mm", min_value=0.0, max_value=_MAX_RADIUS_MM
    )
    safety_m = _as_finite_float(
        safety_margin_mm,
        "safety_margin_mm",
        min_value=0.0,
        max_value=_MAX_RADIUS_MM,
        strict_min=True,
    )
    if caution_margin_mm is None:
        caution_m = _clean_zero(0.5 * safety_m)
    else:
        caution_m = _as_finite_float(
            caution_margin_mm, "caution_margin_mm", min_value=0.0, max_value=safety_m
        )
    lbl = _validate_label(label, field_name="label")
    mid = _validate_optional_id(measurement_id, required=False)

    seg_idx, seg_t, closest_pt, center_dist = _closest_point_on_polyline(
        np.asarray(pt, dtype=np.float64),
        np.asarray(poly, dtype=np.float64),
    )
    clearance = _clean_zero(center_dist - haz_r)
    band = _classify_safety_band(clearance, safety_m, caution_m)
    return HazardDistanceProbe(
        point_lps=pt,
        polyline_lps=poly,
        closest_lps=closest_pt,
        closest_segment_index=seg_idx,
        closest_segment_t=seg_t,
        center_distance_mm=center_dist,
        hazard_radius_mm=haz_r,
        surface_clearance_mm=clearance,
        safety_margin_mm=safety_m,
        caution_margin_mm=caution_m,
        safety_band=band,
        penetrates_hazard=(clearance < 0.0),
        label=lbl,
        measurement_id=mid,
    )


def measure_ridge_caliper(
    crest_lps: Sequence[float],
    buccal_lps: Sequence[float],
    lingual_lps: Sequence[float],
    floor_lps: Sequence[float],
    occlusal_up_lps: Sequence[float],
    label: str = "Ridge Caliper",
    *,
    min_bone_plate_mm: float = DEFAULT_MIN_BONE_PLATE_MM,
    apical_safety_margin_mm: float = DEFAULT_APICAL_SAFETY_MARGIN_MM,
    measurement_id: Optional[str] = None,
) -> RidgeCrossSectionCaliper:
    """Compute Blue Sky Plan-style dual ridge caliper in ``CBCT_LPS`` (mm).

    ``occlusal_up_lps`` points coronally (from apical ``floor_lps`` toward ``crest_lps``):
    - ``ridge_width_mm`` is the conservative buccolingual projection perpendicular to ``occlusal_up_lps``.
    - ``vertical_height_mm`` is ``(crest_lps - floor_lps) . occlusal_up_hat`` (must be ``> 0``).
    - ``recommended_max_diameter_mm`` is ``ridge_width_mm - 2 * min_bone_plate_mm`` (default ``3.0 mm``
      total deduction for ``1.5 mm`` buccal + lingual plates), or ``None`` if non-positive.
    - ``recommended_max_length_mm`` is ``vertical_height_mm - apical_safety_margin_mm`` (default
      ``2.0 mm`` apical margin), or ``None`` if non-positive.

    Strictly marked ``estimated_only=True`` and ``clinician_approval_required=True``.
    """
    crest = _as_point3(crest_lps, "crest_lps")
    buccal = _as_point3(buccal_lps, "buccal_lps")
    lingual = _as_point3(lingual_lps, "lingual_lps")
    floor = _as_point3(floor_lps, "floor_lps")
    up_raw = _as_point3(occlusal_up_lps, "occlusal_up_lps")
    up_arr, _ = _safe_unit3(np.asarray(up_raw, dtype=np.float64), "occlusal_up_lps")
    up_unit: Point3 = (
        _clean_zero(float(up_arr[0])),
        _clean_zero(float(up_arr[1])),
        _clean_zero(float(up_arr[2])),
    )
    plate = _as_finite_float(
        min_bone_plate_mm, "min_bone_plate_mm", min_value=0.0, max_value=_MAX_RADIUS_MM, strict_min=True
    )
    apical = _as_finite_float(
        apical_safety_margin_mm,
        "apical_safety_margin_mm",
        min_value=0.0,
        max_value=_MAX_RADIUS_MM,
        strict_min=True,
    )
    lbl = _validate_label(label, field_name="label")
    mid = _validate_optional_id(measurement_id, required=False)

    width, height, raw_bl, raw_cf = _compute_ridge_scalars(crest, buccal, lingual, floor, up_unit)
    avail_d = width - 2.0 * plate
    rec_d: Optional[float] = _clean_zero(avail_d) if avail_d > 0.0 else None
    avail_l = height - apical
    rec_l: Optional[float] = _clean_zero(avail_l) if avail_l > 0.0 else None
    has_env = rec_d is not None and rec_l is not None

    return RidgeCrossSectionCaliper(
        crest_lps=crest,
        buccal_lps=buccal,
        lingual_lps=lingual,
        floor_lps=floor,
        occlusal_up_lps=up_unit,
        ridge_width_mm=width,
        vertical_height_mm=height,
        raw_buccolingual_3d_mm=raw_bl,
        raw_crest_floor_3d_mm=raw_cf,
        min_bone_plate_mm=plate,
        apical_safety_margin_mm=apical,
        recommended_max_diameter_mm=rec_d,
        recommended_max_length_mm=rec_l,
        has_positive_envelope=has_env,
        estimated_only=True,
        clinician_approval_required=True,
        label=lbl,
        measurement_id=mid,
    )


def measurement_from_dict(data: object, *, require_id: bool = False) -> ClinicalMeasurement:
    """Deserialize a single measurement dict into its strict frozen dataclass."""
    if type(data) is not dict:
        raise ClinicalMeasurementError("measurement: expected exact dict")
    if not all(type(k) is str for k in data.keys()):
        raise ClinicalMeasurementError("measurement: all keys must be exact str")
    if "measurement_type" not in data:
        raise ClinicalMeasurementError("measurement: missing 'measurement_type'")
    mtype = data["measurement_type"]
    if type(mtype) is not str:
        raise ClinicalMeasurementError("measurement_type: expected exact str")
    if mtype == "linear_ruler":
        return LinearRulerMeasurement.from_dict(data, require_id=require_id)
    if mtype == "angle_protractor":
        return AngleProtractorMeasurement.from_dict(data, require_id=require_id)
    if mtype == "hazard_distance":
        return HazardDistanceProbe.from_dict(data, require_id=require_id)
    if mtype == "ridge_caliper":
        return RidgeCrossSectionCaliper.from_dict(data, require_id=require_id)
    raise ClinicalMeasurementError("measurement_type: unsupported type")


# ---------------------------------------------------------------------------
# Stateful Measurement Annotation Store with bounded undo/redo & JSON I/O
# ---------------------------------------------------------------------------
class MeasurementAnnotationSet:
    """Stateful clinical measurement annotation store with bounded undo/redo and JSON round-trip.

    Every mutating operation validates inputs completely before modifying state or history
    (strong exception safety). Stored annotations are immutable frozen dataclasses.
    """

    def __init__(
        self,
        *,
        max_history: int = 64,
        items: Sequence[ClinicalMeasurement] = (),
        _next_seq: int = 1,
    ) -> None:
        self._max_history = _as_exact_int(
            max_history, "max_history", min_value=1, max_value=_MAX_HISTORY_LIMIT
        )
        self._next_seq = _as_exact_int(_next_seq, "next_seq", min_value=1, max_value=_MAX_SEQ)
        self._undo_stack: List[Tuple[ClinicalMeasurement, ...]] = []
        self._redo_stack: List[Tuple[ClinicalMeasurement, ...]] = []

        if type(items) is not tuple and type(items) is not list:
            raise ClinicalMeasurementError("items: expected tuple or list of measurements")
        if len(items) > _MAX_ITEMS:
            raise ClinicalMeasurementError(f"items: exceeds maximum count {_MAX_ITEMS}")
        stored: List[ClinicalMeasurement] = []
        seen_ids: set[str] = set()
        total_poly_pts = 0
        for raw_item in items:
            item = self._prepare_for_store(raw_item, seen_ids)
            if isinstance(item, HazardDistanceProbe):
                total_poly_pts += len(item.polyline_lps)
                if total_poly_pts > _MAX_TOTAL_POLYLINE_POINTS:
                    raise ClinicalMeasurementError(
                        f"polyline_lps: total points exceed {_MAX_TOTAL_POLYLINE_POINTS}"
                    )
            seen_ids.add(str(item.measurement_id))
            stored.append(item)
        self._items: Tuple[ClinicalMeasurement, ...] = tuple(stored)

    def _allocate_id(self, existing_ids: set[str]) -> str:
        while True:
            if self._next_seq >= _MAX_SEQ:
                raise ClinicalMeasurementError("measurement_id: auto sequence exhausted")
            candidate = f"meas-{self._next_seq:04d}"
            self._next_seq += 1
            if candidate not in existing_ids:
                return str(_validate_optional_id(candidate, required=True))

    def _bump_seq_for_id(self, measurement_id: str) -> None:
        match = _AUTO_ID_RE.fullmatch(measurement_id)
        if match is not None:
            seq_val = int(match.group(1))
            if seq_val >= self._next_seq:
                if seq_val >= _MAX_SEQ:
                    raise ClinicalMeasurementError("measurement_id: auto sequence overflow")
                self._next_seq = seq_val + 1

    def _prepare_for_store(
        self,
        measurement: object,
        existing_ids: set[str],
    ) -> ClinicalMeasurement:
        if type(measurement) not in _EXACT_MEASUREMENT_TYPES:
            raise ClinicalMeasurementError("measurement: unsupported or subclass measurement type")
        typed: ClinicalMeasurement = measurement  # type: ignore[assignment]
        _validate_label(typed.label, field_name="label")
        if typed.measurement_id is None:
            mid = self._allocate_id(existing_ids)
            return dataclasses.replace(typed, measurement_id=mid)
        mid = str(_validate_optional_id(typed.measurement_id, required=True))
        if mid in existing_ids:
            raise ClinicalMeasurementError("measurement_id: duplicate id in annotation set")
        self._bump_seq_for_id(mid)
        return typed

    def _push_undo(self) -> None:
        self._undo_stack.append(self._items)
        while len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _find_index(self, measurement_id: object) -> int:
        mid = str(_validate_optional_id(measurement_id, required=True))
        for idx, item in enumerate(self._items):
            if item.measurement_id == mid:
                return idx
        raise ClinicalMeasurementError("measurement_id: not found in annotation set")

    @property
    def items(self) -> Tuple[ClinicalMeasurement, ...]:
        return self._items

    @property
    def max_history(self) -> int:
        return self._max_history

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    @property
    def undo_depth(self) -> int:
        return len(self._undo_stack)

    @property
    def redo_depth(self) -> int:
        return len(self._redo_stack)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[ClinicalMeasurement]:
        return iter(self._items)

    def __contains__(self, measurement_id: object) -> bool:
        if type(measurement_id) is not str:
            return False
        return any(item.measurement_id == measurement_id for item in self._items)

    def get(self, measurement_id: str) -> ClinicalMeasurement:
        """Fetch an annotation by ID, failing closed if missing or invalid."""
        return self._items[self._find_index(measurement_id)]

    def add(self, measurement: ClinicalMeasurement) -> ClinicalMeasurement:
        """Validate and append a measurement, returning the stored record with assigned ID."""
        if len(self._items) >= _MAX_ITEMS:
            raise ClinicalMeasurementError(f"items: exceeds maximum count {_MAX_ITEMS}")
        saved_seq = self._next_seq
        existing_ids = {str(item.measurement_id) for item in self._items}
        try:
            stored = self._prepare_for_store(measurement, existing_ids)
            if isinstance(stored, HazardDistanceProbe):
                total_poly_pts = len(stored.polyline_lps) + sum(
                    len(it.polyline_lps) for it in self._items if isinstance(it, HazardDistanceProbe)
                )
                if total_poly_pts > _MAX_TOTAL_POLYLINE_POINTS:
                    raise ClinicalMeasurementError(
                        f"polyline_lps: total points exceed {_MAX_TOTAL_POLYLINE_POINTS}"
                    )
        except Exception:
            self._next_seq = saved_seq
            raise
        self._push_undo()
        self._items = self._items + (stored,)
        return stored

    def remove(self, measurement_id: str) -> ClinicalMeasurement:
        """Remove and return the annotation matching ``measurement_id``."""
        idx = self._find_index(measurement_id)
        removed = self._items[idx]
        self._push_undo()
        self._items = self._items[:idx] + self._items[idx + 1 :]
        return removed

    def rename(self, measurement_id: str, label: str) -> ClinicalMeasurement:
        """Rename an annotation after zero-echo PHI/F06 validation."""
        idx = self._find_index(measurement_id)
        clean_label = _validate_label(label, field_name="label")
        current = self._items[idx]
        if current.label == clean_label:
            return current
        updated = dataclasses.replace(current, label=clean_label)
        self._push_undo()
        self._items = self._items[:idx] + (updated,) + self._items[idx + 1 :]
        return updated

    def clear(self) -> int:
        """Remove all annotations (pushing one undo snapshot if non-empty)."""
        count = len(self._items)
        if count == 0:
            return 0
        self._push_undo()
        self._items = ()
        return count

    def undo(self) -> bool:
        """Revert to the previous annotation snapshot. Returns False when history is empty."""
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._items)
        while len(self._redo_stack) > self._max_history:
            self._redo_stack.pop(0)
        self._items = self._undo_stack.pop()
        return True

    def redo(self) -> bool:
        """Re-apply an undone snapshot. Returns False when redo stack is empty."""
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._items)
        while len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        self._items = self._redo_stack.pop()
        return True

    def transform_se3(self, transform_4x4: object) -> None:
        """Rigidly transform every stored annotation via ``ivn.frames`` preserving scalar invariants."""
        mat = _validate_rigid_4x4(transform_4x4)
        if not self._items:
            return
        transformed = tuple(item.transformed_se3(mat) for item in self._items)
        self._push_undo()
        self._items = transformed

    def to_dict(self) -> Dict[str, Any]:
        """Serialize deterministically to the ``dibix.measurements.v1`` schema dict."""
        payload: Dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "frame_id": FRAME_ID,
            "unit": UNIT,
            "max_history": self._max_history,
            "next_seq": self._next_seq,
            "items": [item.to_dict() for item in self._items],
        }
        total_coords = sum(
            len(item.polyline_lps) if isinstance(item, HazardDistanceProbe) else 4
            for item in self._items
        )
        max_nodes = max(10_000, 32 * total_coords + 256)
        try:
            validate_clean_nested_payload(
                payload,
                max_depth=8,
                max_nodes=max_nodes,
                allow_dicom_geometry_keys=False,
                allow_iso_utc=False,
            )
            json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        except PhiF06GuardError as exc:
            raise ClinicalMeasurementError(str(exc)) from None
        except (TypeError, ValueError) as exc:
            raise ClinicalMeasurementError("serialization: non-JSON or non-finite value") from exc
        return payload

    def to_json(self, *, indent: Optional[int] = 2) -> str:
        """Serialize deterministically to strict JSON (``allow_nan=False``)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_dict(cls, data: object) -> "MeasurementAnnotationSet":
        """Deserialize and strictly validate a ``dibix.measurements.v1`` schema dict."""
        obj = _validate_strict_dict_keys(data, _SET_KEYS, "MeasurementAnnotationSet")
        if type(obj["schema"]) is not str or obj["schema"] != SCHEMA_VERSION:
            raise ClinicalMeasurementError(f"schema: must be {SCHEMA_VERSION!r}")
        _validate_frame_and_unit(obj["frame_id"], obj["unit"])
        max_history = _as_exact_int(
            obj["max_history"], "max_history", min_value=1, max_value=_MAX_HISTORY_LIMIT
        )
        next_seq = _as_exact_int(obj["next_seq"], "next_seq", min_value=1, max_value=_MAX_SEQ)
        raw_items = obj["items"]
        if type(raw_items) is not list:
            raise ClinicalMeasurementError("items: expected exact JSON list")
        if len(raw_items) > _MAX_ITEMS:
            raise ClinicalMeasurementError(f"items: exceeds maximum count {_MAX_ITEMS}")

        total_poly_pts = 0
        total_coords = 0
        for entry in raw_items:
            if type(entry) is dict and type(entry.get("polyline_lps")) is list:
                poly_len = len(entry["polyline_lps"])
                if poly_len > _MAX_POLYLINE_POINTS:
                    raise ClinicalMeasurementError(
                        f"polyline_lps: exceeds max polyline length {_MAX_POLYLINE_POINTS}"
                    )
                total_poly_pts += poly_len
                if total_poly_pts > _MAX_TOTAL_POLYLINE_POINTS:
                    raise ClinicalMeasurementError(
                        f"polyline_lps: total points exceed {_MAX_TOTAL_POLYLINE_POINTS}"
                    )
                total_coords += poly_len
            else:
                total_coords += 4
        max_nodes = max(10_000, 32 * total_coords + 256)
        try:
            validate_clean_nested_payload(
                obj,
                max_depth=8,
                max_nodes=max_nodes,
                allow_dicom_geometry_keys=False,
                allow_iso_utc=False,
            )
        except PhiF06GuardError as exc:
            raise ClinicalMeasurementError(str(exc)) from None

        parsed_items: List[ClinicalMeasurement] = []
        seen_ids: set[str] = set()
        for entry in raw_items:
            item = measurement_from_dict(entry, require_id=True)
            mid = str(item.measurement_id)
            if mid in seen_ids:
                raise ClinicalMeasurementError("measurement_id: duplicate id in annotation set")
            match = _AUTO_ID_RE.fullmatch(mid)
            if match is not None and int(match.group(1)) >= next_seq:
                raise ClinicalMeasurementError("next_seq: inconsistent with stored auto id")
            seen_ids.add(mid)
            parsed_items.append(item)

        return cls(max_history=max_history, items=tuple(parsed_items), _next_seq=next_seq)

    @classmethod
    def from_json(cls, raw_json: object) -> "MeasurementAnnotationSet":
        """Parse and strictly validate a ``dibix.measurements.v1`` JSON string."""
        if type(raw_json) is not str:
            raise ClinicalMeasurementError("JSON: expected exact str")
        try:
            parsed = json.loads(
                raw_json,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
        except ClinicalMeasurementError:
            raise
        except (TypeError, ValueError, RecursionError) as exc:
            raise ClinicalMeasurementError("JSON: malformed payload") from exc
        return cls.from_dict(parsed)
