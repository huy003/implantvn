"""V2-123 (BSP-M6-01 / BSP-M6-04): Chairside 3D Slicer logic wrapper for SLA/DLP
anisotropic resin shrinkage compensation, sleeve-bore ovality & cross-arch span QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``, and
  ``printer_calibration_verified=False``.
- NEVER mutates ``review_graph``.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from ivn.guide_shrinkage_qc import (
    GuidePrintToleranceThresholds,
    GuideResinShrinkageQC,
    GuideShrinkageError,
    ResinShrinkageModelSpec,
    SHRINKAGE_QC_FAILURE_REASON_SET,
    SleeveBorePrintSpec,
    SleeveShrinkageMeasurement,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph

__all__ = [
    "GuideShrinkageStepError",
    "guide_resin_shrinkage_diagnostics",
]

# Bind canonical guards and schema invariants at import time so post-import monkeypatching
# on ivn.phi_f06_guard or ivn.guide_shrinkage_qc cannot weaken verification.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_ALLOWED_REASONS: FrozenSet[str] = frozenset(SHRINKAGE_QC_FAILURE_REASON_SET)

_MODEL_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ResinShrinkageModelSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuidePrintToleranceThresholds))
_SLEEVE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveBorePrintSpec))
_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveShrinkageMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideResinShrinkageQC))

_MIN_SHRINKAGE_PCT = 0.0
_MAX_SHRINKAGE_PCT_EXCL = 20.0
_MIN_CURE_BLEED_MM = -0.5
_MAX_CURE_BLEED_MM = 1.0
_MAX_ANGULAR_THR_DEG = 90.0
_MAX_SLEEVES = 512
_BOUNDARY_REL_EPS = 1e-12
_REVERIFY_REL_TOL = 1e-12
_COMPENSATION_RESIDUAL_LIMIT = 1e-12


class GuideShrinkageStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside resin-shrinkage diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _guard_id(value: object, field_name: str) -> str:
    try:
        return _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageStepError(str(exc)) from None


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise GuideShrinkageStepError(f"{label}: INVALID_FLOAT")
    return value


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise GuideShrinkageStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise GuideShrinkageStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise GuideShrinkageStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]"),
        _req_float(value[1], f"{label}[1]"),
        _req_float(value[2], f"{label}[2]"),
    )


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise GuideShrinkageStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise GuideShrinkageStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise GuideShrinkageStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _independent_recompute(
    sleeves_dicts: List[Dict[str, Any]],
    ms: Dict[str, Any],
    th: Dict[str, Any],
    precomp: bool,
) -> Dict[str, Any]:
    """Independent analytical recomputation immune to monkeypatching of ivn.guide_shrinkage_qc."""
    n_hat = _safe_unit3(ms["build_normal_lps"], "build_normal_lps")
    s_xy_raw = ms["xy_shrinkage_percent"] / 100.0
    s_z_raw = ms["z_shrinkage_percent"] / 100.0
    lam_xy_raw = 1.0 - s_xy_raw
    lam_z_raw = 1.0 - s_z_raw

    n_arr = np.asarray(n_hat, dtype=np.float64)
    nn_t = np.outer(n_arr, n_arr)
    eye3 = np.eye(3, dtype=np.float64)
    f_mat = lam_xy_raw * eye3 + (lam_z_raw - lam_xy_raw) * nn_t
    f_inv = (1.0 / lam_xy_raw) * eye3 + ((1.0 / lam_z_raw) - (1.0 / lam_xy_raw)) * nn_t
    if not (np.all(np.isfinite(f_mat)) and np.all(np.isfinite(f_inv))):
        raise GuideShrinkageStepError("shrinkage_matrix: NON_FINITE")
    comp_res = _clean_zero(float(np.max(np.abs(f_mat @ f_inv - eye3))))
    if not math.isfinite(comp_res) or comp_res >= _COMPENSATION_RESIDUAL_LIMIT:
        raise GuideShrinkageStepError("compensation_residual: EXCEEDS_LIMIT")

    b_xy = ms["xy_cure_bleed_mm"]
    b_z = ms["z_cure_bleed_mm"]
    s_xy = 0.0 if precomp else s_xy_raw
    s_z = 0.0 if precomp else s_z_raw
    lam_xy = 1.0 - s_xy
    lam_z = 1.0 - s_z

    n_sleeves = len(sleeves_dicts)
    if n_sleeves == 0:
        return {
            "n_sleeves": 0,
            "n_pairs": 0,
            "per_sleeve": [],
            "max_bore_radial_error_mm": None,
            "max_bore_ovality_mm": None,
            "max_cross_arch_span_drift_mm": None,
            "min_post_cure_wall_thickness_mm": None,
            "max_angular_axis_drift_deg": None,
            "max_nominal_cross_arch_span_mm": None,
            "compensation_residual_norm": comp_res,
            "failure_reasons": ("EMPTY_SLEEVE_SET",),
            "passed": False,
            "status": "FAIL",
        }

    per_expected: List[Dict[str, Any]] = []
    centers: List[Tuple[float, float, float]] = []
    any_occluded = False
    max_rad_err = 0.0
    max_ovality = 0.0
    min_wall_post = math.inf
    max_ang_drift = 0.0

    for sd in sleeves_dicts:
        sid = sd["site_id"]
        center = sd["center_lps"]
        u_hat = _safe_unit3(sd["axis_lps"], "axis_lps")
        r0 = sd["nominal_bore_radius_mm"]
        w0 = sd["nominal_wall_thickness_mm"]
        centers.append(center)

        cos_t = _dot3(u_hat, n_hat)
        sin_t = math.hypot(*_cross3(u_hat, n_hat))
        tilt_deg = math.degrees(math.atan2(sin_t, abs(cos_t)))
        cos2 = cos_t * cos_t
        sin2 = sin_t * sin_t

        rho = math.hypot(lam_xy * sin_t, lam_z * cos_t)
        if precomp or (s_xy == s_z):
            cured_u = u_hat
            ang_drift_deg = 0.0
            cos2_cured = cos2
            sin2_cured = sin2
        else:
            delta_lam = lam_z - lam_xy
            vx = lam_xy * u_hat[0] + delta_lam * cos_t * n_hat[0]
            vy = lam_xy * u_hat[1] + delta_lam * cos_t * n_hat[1]
            vz = lam_xy * u_hat[2] + delta_lam * cos_t * n_hat[2]
            cured_u = _safe_unit3((vx, vy, vz), "cured_axis_lps")
            u_dot_up = (lam_xy * sin2 + lam_z * cos2) / rho
            u_cross_up = abs(s_z - s_xy) * sin_t * abs(cos_t) / rho
            ang_drift_deg = math.degrees(math.atan2(u_cross_up, u_dot_up))
            cos_tp = _dot3(cured_u, n_hat)
            sin_tp = math.hypot(*_cross3(cured_u, n_hat))
            cos2_cured = cos_tp * cos_tp
            sin2_cured = sin_tp * sin_tp

        alpha_1 = lam_xy
        alpha_2 = (lam_xy * lam_z) / rho
        b_1 = b_xy
        b_2 = b_xy * cos2_cured + b_z * sin2_cured

        a1_minus_r0 = -r0 * s_xy
        a2_scale_delta = (
            lam_xy * lam_xy * s_z * (2.0 - s_z) * sin2
            + lam_z * lam_z * s_xy * (2.0 - s_xy) * cos2
        ) / (rho * (lam_xy * lam_z + rho))
        a2_minus_r0 = -r0 * a2_scale_delta

        dr_1 = a1_minus_r0 - b_1
        dr_2 = a2_minus_r0 - b_2
        r1_raw = r0 + dr_1
        r2_raw = r0 + dr_2

        a1_minus_a2 = r0 * ((lam_xy * (lam_xy + lam_z) * (s_z - s_xy) * sin2) / (rho * (rho + lam_z)))
        r1_minus_r2 = a1_minus_a2 + (b_z - b_xy) * sin2_cured

        if not (math.isfinite(r1_raw) and math.isfinite(r2_raw) and math.isfinite(r1_minus_r2)):
            raise GuideShrinkageStepError("sleeve_metrics: NON_FINITE")

        occluded = (r1_raw <= 0.0) or (r2_raw <= 0.0)
        if occluded:
            any_occluded = True
        r_min = _clean_zero(max(0.0, min(r1_raw, r2_raw)))
        r_max = _clean_zero(max(0.0, max(r1_raw, r2_raw)))
        rad_err = _clean_zero(max(abs(dr_1), abs(dr_2)))
        ovality = _clean_zero(2.0 * abs(r1_minus_r2))
        w1 = max(0.0, w0 * alpha_1 - 2.0 * max(0.0, -b_1))
        w2 = max(0.0, w0 * alpha_2 - 2.0 * max(0.0, -b_2))
        w_post = _clean_zero(min(w1, w2))

        if not (
            math.isfinite(r_min)
            and math.isfinite(r_max)
            and math.isfinite(rad_err)
            and math.isfinite(ovality)
            and math.isfinite(w_post)
            and math.isfinite(ang_drift_deg)
            and math.isfinite(tilt_deg)
        ):
            raise GuideShrinkageStepError("sleeve_metrics: NON_FINITE")

        per_expected.append(
            {
                "site_id": sid,
                "tilt_to_build_normal_deg": _clean_zero(tilt_deg),
                "nominal_bore_radius_mm": r0,
                "cured_bore_min_radius_mm": r_min,
                "cured_bore_max_radius_mm": r_max,
                "bore_radial_error_mm": rad_err,
                "bore_ovality_mm": ovality,
                "nominal_wall_thickness_mm": w0,
                "post_cure_min_wall_thickness_mm": w_post,
                "axis_angular_drift_deg": _clean_zero(ang_drift_deg),
                "cured_axis_lps": cured_u,
                "bore_occluded": occluded,
            }
        )
        if rad_err > max_rad_err:
            max_rad_err = rad_err
        if ovality > max_ovality:
            max_ovality = ovality
        if w_post < min_wall_post:
            min_wall_post = w_post
        if ang_drift_deg > max_ang_drift:
            max_ang_drift = ang_drift_deg

    n_pairs = (n_sleeves * (n_sleeves - 1)) // 2
    max_span_drift = 0.0
    max_nom_span = 0.0
    for i in range(n_sleeves):
        ci = centers[i]
        for j in range(i + 1, n_sleeves):
            cj = centers[j]
            dx, dy, dz = cj[0] - ci[0], cj[1] - ci[1], cj[2] - ci[2]
            if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
                raise GuideShrinkageStepError("center_lps: PAIRWISE_OVERFLOW")
            d_nom = math.hypot(dx, dy, dz)
            if not math.isfinite(d_nom):
                raise GuideShrinkageStepError("center_lps: PAIRWISE_OVERFLOW")
            if d_nom > max_nom_span:
                max_nom_span = d_nom
            if d_nom == 0.0 or precomp or (s_xy == 0.0 and s_z == 0.0):
                drift = 0.0
            else:
                d_hat = _safe_unit3((dx, dy, dz), "pairwise_span")
                c_p = _dot3(d_hat, n_hat)
                s_p = math.hypot(*_cross3(d_hat, n_hat))
                scale_p = math.hypot(lam_xy * s_p, lam_z * c_p)
                drift = d_nom * (
                    (s_xy * (2.0 - s_xy) * s_p * s_p + s_z * (2.0 - s_z) * c_p * c_p) / (1.0 + scale_p)
                )
                if not math.isfinite(drift):
                    raise GuideShrinkageStepError("span_drift: NON_FINITE")
            if drift > max_span_drift:
                max_span_drift = drift

    reasons: List[str] = []
    if any_occluded or (
        max_rad_err > th["max_sleeve_bore_radial_error_mm"] + _btol(th["max_sleeve_bore_radial_error_mm"])
    ):
        reasons.append("SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE")
    if max_ovality > th["max_sleeve_bore_ovality_mm"] + _btol(th["max_sleeve_bore_ovality_mm"]):
        reasons.append("SLEEVE_BORE_OVALITY_EXCEEDED")
    if max_span_drift > th["max_cross_arch_span_drift_mm"] + _btol(th["max_cross_arch_span_drift_mm"]):
        reasons.append("CROSS_ARCH_SPAN_DRIFT_EXCEEDED")
    if min_wall_post < th["min_post_cure_wall_thickness_mm"] - _btol(th["min_post_cure_wall_thickness_mm"]):
        reasons.append("POST_CURE_WALL_TOO_THIN")
    if max_ang_drift > th["max_angular_axis_drift_deg"] + _btol(th["max_angular_axis_drift_deg"]):
        reasons.append("SLEEVE_AXIS_ANGULAR_DRIFT_EXCEEDED")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "n_sleeves": n_sleeves,
        "n_pairs": n_pairs,
        "per_sleeve": per_expected,
        "max_bore_radial_error_mm": _clean_zero(max_rad_err),
        "max_bore_ovality_mm": _clean_zero(max_ovality),
        "max_cross_arch_span_drift_mm": _clean_zero(max_span_drift),
        "min_post_cure_wall_thickness_mm": _clean_zero(min_wall_post),
        "max_angular_axis_drift_deg": _clean_zero(max_ang_drift),
        "max_nominal_cross_arch_span_mm": _clean_zero(max_nom_span),
        "compensation_residual_norm": comp_res,
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def guide_resin_shrinkage_diagnostics(
    qc_result: GuideResinShrinkageQC,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON summary.

    - Re-verifies every dataclass ``__dict__``, exact runtime type, closed failure reason,
      and full analytical resin-shrinkage math independently (catching forged structs even
      if ``GuideResinShrinkageQC.validate`` is monkeypatched to a no-op).
    - NEVER mutates ``review_graph`` and NEVER claims printer calibration or clinical approval.
    - Guarantees zero-echo PHI / DICOM / Vietnamese / F06 protection and ``allow_nan=False`` JSON.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None and not isinstance(review_graph, ReviewGraph):
        raise GuideShrinkageStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")

    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc_result,
            _QC_FIELDS,
            label="qc_result",
            expected_type=GuideResinShrinkageQC,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageStepError(str(exc)) from None

    # Validate nested model_spec strictly from __dict__
    try:
        raw_ms = _validate_strict_dataclass_dict(
            raw_qc["model_spec"],
            _MODEL_FIELDS,
            label="model_spec",
            expected_type=ResinShrinkageModelSpec,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageStepError(str(exc)) from None

    resin_profile_id = _guard_id(raw_ms["resin_profile_id"], "resin_profile_id")
    s_xy_pct = _req_float(raw_ms["xy_shrinkage_percent"], "xy_shrinkage_percent")
    s_z_pct = _req_float(raw_ms["z_shrinkage_percent"], "z_shrinkage_percent")
    b_xy = _req_float(raw_ms["xy_cure_bleed_mm"], "xy_cure_bleed_mm")
    b_z = _req_float(raw_ms["z_cure_bleed_mm"], "z_cure_bleed_mm")
    n_vec = _req_vec3(raw_ms["build_normal_lps"], "build_normal_lps")
    if not (_MIN_SHRINKAGE_PCT <= s_xy_pct < _MAX_SHRINKAGE_PCT_EXCL):
        raise GuideShrinkageStepError("xy_shrinkage_percent: OUT_OF_RANGE")
    if not (_MIN_SHRINKAGE_PCT <= s_z_pct < _MAX_SHRINKAGE_PCT_EXCL):
        raise GuideShrinkageStepError("z_shrinkage_percent: OUT_OF_RANGE")
    if not (_MIN_CURE_BLEED_MM <= b_xy <= _MAX_CURE_BLEED_MM):
        raise GuideShrinkageStepError("xy_cure_bleed_mm: OUT_OF_RANGE")
    if not (_MIN_CURE_BLEED_MM <= b_z <= _MAX_CURE_BLEED_MM):
        raise GuideShrinkageStepError("z_cure_bleed_mm: OUT_OF_RANGE")
    n_unit = _safe_unit3(n_vec, "build_normal_lps")
    ms_clean: Dict[str, Any] = {
        "resin_profile_id": resin_profile_id,
        "xy_shrinkage_percent": s_xy_pct,
        "z_shrinkage_percent": s_z_pct,
        "xy_cure_bleed_mm": b_xy,
        "z_cure_bleed_mm": b_z,
        "build_normal_lps": n_vec,
    }

    # Validate nested thresholds strictly from __dict__
    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=GuidePrintToleranceThresholds,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageStepError(str(exc)) from None

    max_rad_thr = _req_float(raw_th["max_sleeve_bore_radial_error_mm"], "max_sleeve_bore_radial_error_mm")
    max_ov_thr = _req_float(raw_th["max_sleeve_bore_ovality_mm"], "max_sleeve_bore_ovality_mm")
    max_span_thr = _req_float(raw_th["max_cross_arch_span_drift_mm"], "max_cross_arch_span_drift_mm")
    min_wall_thr = _req_float(raw_th["min_post_cure_wall_thickness_mm"], "min_post_cure_wall_thickness_mm")
    max_ang_thr = _req_float(raw_th["max_angular_axis_drift_deg"], "max_angular_axis_drift_deg")
    if max_rad_thr < 0.0 or max_ov_thr < 0.0 or max_span_thr < 0.0 or min_wall_thr <= 0.0:
        raise GuideShrinkageStepError("thresholds: OUT_OF_RANGE")
    if not (0.0 <= max_ang_thr <= _MAX_ANGULAR_THR_DEG):
        raise GuideShrinkageStepError("max_angular_axis_drift_deg: OUT_OF_RANGE")
    th_clean: Dict[str, Any] = {
        "max_sleeve_bore_radial_error_mm": max_rad_thr,
        "max_sleeve_bore_ovality_mm": max_ov_thr,
        "max_cross_arch_span_drift_mm": max_span_thr,
        "min_post_cure_wall_thickness_mm": min_wall_thr,
        "max_angular_axis_drift_deg": max_ang_thr,
    }

    guide_id = _guard_id(raw_qc["guide_id"], "guide_id")
    precomp = _req_bool(raw_qc["precompensated"], "precompensated")

    raw_sleeves = raw_qc["sleeves"]
    if type(raw_sleeves) is not tuple or len(raw_sleeves) > _MAX_SLEEVES:
        raise GuideShrinkageStepError("sleeves: INVALID_TUPLE")
    sleeves_clean: List[Dict[str, Any]] = []
    seen_sids: set[str] = set()
    for idx, sl in enumerate(raw_sleeves):
        try:
            sd = _validate_strict_dataclass_dict(
                sl,
                _SLEEVE_FIELDS,
                label=f"sleeves[{idx}]",
                expected_type=SleeveBorePrintSpec,
            )
        except PhiF06GuardError as exc:
            raise GuideShrinkageStepError(str(exc)) from None
        sid = _guard_id(sd["site_id"], f"sleeves[{idx}].site_id")
        if sid in seen_sids:
            raise GuideShrinkageStepError("sleeves: DUPLICATE_SITE_ID")
        seen_sids.add(sid)
        ctr = _req_vec3(sd["center_lps"], f"sleeves[{idx}].center_lps")
        ax = _req_vec3(sd["axis_lps"], f"sleeves[{idx}].axis_lps")
        _safe_unit3(ax, f"sleeves[{idx}].axis_lps")
        r0 = _req_float(sd["nominal_bore_radius_mm"], f"sleeves[{idx}].nominal_bore_radius_mm")
        w0 = _req_float(sd["nominal_wall_thickness_mm"], f"sleeves[{idx}].nominal_wall_thickness_mm")
        if r0 <= 0.0 or w0 <= 0.0:
            raise GuideShrinkageStepError(f"sleeves[{idx}]: NON_POSITIVE_NOMINAL_GEOMETRY")
        sleeves_clean.append(
            {
                "site_id": sid,
                "center_lps": ctr,
                "axis_lps": ax,
                "nominal_bore_radius_mm": r0,
                "nominal_wall_thickness_mm": w0,
            }
        )

    raw_per = raw_qc["per_sleeve"]
    if type(raw_per) is not tuple or len(raw_per) != len(sleeves_clean):
        raise GuideShrinkageStepError("per_sleeve: LENGTH_MISMATCH")

    # Validate closed failure reasons and clinical/safety invariants
    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise GuideShrinkageStepError("status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], "passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise GuideShrinkageStepError("frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise GuideShrinkageStepError("units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise GuideShrinkageStepError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise GuideShrinkageStepError("review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise GuideShrinkageStepError("requires_doctor_confirmation: MUST_BE_TRUE")
    if raw_qc["printer_calibration_verified"] is not False:
        raise GuideShrinkageStepError("printer_calibration_verified: MUST_BE_FALSE")

    # Also invoke class-level validate (defense-in-depth when unpatched).
    try:
        GuideResinShrinkageQC.validate(qc_result)
    except (GuideShrinkageError, PhiF06GuardError) as exc:
        raise GuideShrinkageStepError(str(exc)) from None

    # Full independent analytical verification (immune to validate monkeypatching).
    exp = _independent_recompute(sleeves_clean, ms_clean, th_clean, precomp)

    n_sleeves = _req_int(raw_qc["n_sleeves"], "n_sleeves")
    n_pairs = _req_int(raw_qc["n_pairs"], "n_pairs")
    comp_res = _req_float(raw_qc["compensation_residual_norm"], "compensation_residual_norm")
    if n_sleeves != exp["n_sleeves"] or n_pairs != exp["n_pairs"]:
        raise GuideShrinkageStepError("counts: MISMATCH_RECOMPUTED")
    if not _fmatch(comp_res, exp["compensation_residual_norm"]) or comp_res >= _COMPENSATION_RESIDUAL_LIMIT:
        raise GuideShrinkageStepError("compensation_residual_norm: MISMATCH_OR_EXCEEDED")

    metrics_out: Dict[str, Optional[float]] = {}
    for mkey in (
        "max_bore_radial_error_mm",
        "max_bore_ovality_mm",
        "max_cross_arch_span_drift_mm",
        "min_post_cure_wall_thickness_mm",
        "max_angular_axis_drift_deg",
        "max_nominal_cross_arch_span_mm",
    ):
        actual_v = raw_qc[mkey]
        exp_v = exp[mkey]
        if exp_v is None:
            if actual_v is not None:
                raise GuideShrinkageStepError(f"{mkey}: MUST_BE_NONE_WHEN_EMPTY")
            metrics_out[mkey] = None
        else:
            af = _req_float(actual_v, mkey)
            if not _fmatch(af, exp_v):
                raise GuideShrinkageStepError(f"{mkey}: MISMATCH_RECOMPUTED")
            metrics_out[mkey] = af

    per_sleeve_out: List[Dict[str, Any]] = []
    for idx, (pm, em) in enumerate(zip(raw_per, exp["per_sleeve"])):
        try:
            am = _validate_strict_dataclass_dict(
                pm,
                _MEAS_FIELDS,
                label=f"per_sleeve[{idx}]",
                expected_type=SleeveShrinkageMeasurement,
            )
        except PhiF06GuardError as exc:
            raise GuideShrinkageStepError(str(exc)) from None
        a_sid = _guard_id(am["site_id"], f"per_sleeve[{idx}].site_id")
        a_occ = _req_bool(am["bore_occluded"], f"per_sleeve[{idx}].bore_occluded")
        if a_sid != em["site_id"] or a_occ is not em["bore_occluded"]:
            raise GuideShrinkageStepError(f"per_sleeve[{idx}]: MISMATCH_RECOMPUTED")
        a_axis = _req_vec3(am["cured_axis_lps"], f"per_sleeve[{idx}].cured_axis_lps")
        for c_idx in range(3):
            if not _fmatch(a_axis[c_idx], em["cured_axis_lps"][c_idx]):
                raise GuideShrinkageStepError(f"per_sleeve[{idx}].cured_axis_lps: MISMATCH_RECOMPUTED")
        row: Dict[str, Any] = {
            "site_id": a_sid,
            "bore_occluded": a_occ,
            "cured_axis_lps": [a_axis[0], a_axis[1], a_axis[2]],
        }
        for fkey in (
            "tilt_to_build_normal_deg",
            "nominal_bore_radius_mm",
            "cured_bore_min_radius_mm",
            "cured_bore_max_radius_mm",
            "bore_radial_error_mm",
            "bore_ovality_mm",
            "nominal_wall_thickness_mm",
            "post_cure_min_wall_thickness_mm",
            "axis_angular_drift_deg",
        ):
            av = _req_float(am[fkey], f"per_sleeve[{idx}].{fkey}")
            if not _fmatch(av, em[fkey]):
                raise GuideShrinkageStepError(f"per_sleeve[{idx}].{fkey}: MISMATCH_RECOMPUTED")
            row[fkey] = av
        per_sleeve_out.append(row)

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise GuideShrinkageStepError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    payload: Dict[str, Any] = {
        "diagnostics_kind": "guide_resin_shrinkage_and_ovality_qc",
        "case_tag": clean_case_tag,
        "guide_id": guide_id,
        "resin_profile_id": resin_profile_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "precompensated": precomp,
        "n_sleeves": n_sleeves,
        "n_pairs": n_pairs,
        "compensation_residual_norm": comp_res,
        "model_spec": {
            "resin_profile_id": resin_profile_id,
            "xy_shrinkage_percent": s_xy_pct,
            "z_shrinkage_percent": s_z_pct,
            "xy_cure_bleed_mm": b_xy,
            "z_cure_bleed_mm": b_z,
            "build_normal_unit_lps": [n_unit[0], n_unit[1], n_unit[2]],
        },
        "thresholds": th_clean,
        "metrics": metrics_out,
        "per_sleeve": per_sleeve_out,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "printer_calibration_verified": False,
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
    }

    try:
        _validate_clean_nested_payload(
            payload,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideShrinkageStepError(str(exc)) from None

    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise GuideShrinkageStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
