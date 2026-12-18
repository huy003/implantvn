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


# =============================================================================
# Wave 26 Slice 6 (#211 ADAPTER-GUIDE-SHRINKAGE-QC):
# Chairside GuidePipelineResult Adapter, Hardened Zero-Echo Preset Loader,
# Strict ReviewGraph Validator & Clinical-Honesty Status Formatter
# =============================================================================

from collections.abc import (  # noqa: E402
    Mapping as _a211_Mapping,
)
import copyreg as _a211_copyreg  # noqa: E402
from dataclasses import (  # noqa: E402
    FrozenInstanceError as _a211_FrozenInstanceError,
    fields as _a211_dc_fields,
)
import os as _a211_os_mod  # noqa: E402
from pathlib import (  # noqa: E402
    Path as _a211_Path,
)
import stat as _a211_stat_mod  # noqa: E402
import sys as _a211_sys_mod  # noqa: E402
from typing import (  # noqa: E402
    Union as _a211_Union,
    get_type_hints as _a211_get_type_hints,
)

from ivn.guide_shrinkage_qc import (  # noqa: E402
    evaluate_guide_resin_shrinkage_qc as _a211_EVAL_SHRINKAGE_QC,
)
from ivn.review import (  # noqa: E402
    ALLOWED as _a211_REVIEW_ALLOWED,
    Artifact as _a211_Artifact,
    ReviewGraph as _a211_ORIG_REVIEW_GRAPH,
    _AuditLogList as _a211_AuditLogList,
)

# Module-load private bindings immune to post-import monkeypatching.
_a211_JSON_LOADS = json.loads
_a211_JSON_DUMPS = json.dumps
_a211_JSON_DECODE_ERROR = json.JSONDecodeError
_a211_ISFINITE = math.isfinite
_a211_HYPOT = math.hypot
_a211_COPYSIGN = math.copysign
_a211_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a211_VALIDATE_CLEAN_TEXT_ID = _validate_clean_identifier
_a211_MODEL_SPEC_CLS = ResinShrinkageModelSpec
_a211_THRESHOLDS_CLS = GuidePrintToleranceThresholds
_a211_SLEEVE_SPEC_CLS = SleeveBorePrintSpec
_a211_QC_CLS = GuideResinShrinkageQC
_a211_QC_ERROR_CLS = GuideShrinkageError
_a211_DIAGNOSTICS_FN = guide_resin_shrinkage_diagnostics

_a211_ORIG_RG_LOG_PROP = _a211_ORIG_REVIEW_GRAPH.__dict__.get("log")
_a211_GRAPH_FIELDS: Dict[str, type] = {
    "a": dict,
    "_events": list,
    "_log_entries": _a211_AuditLogList,
    "_artifact_specs": dict,
    "_chain_bindings": dict,
    "_retired_decision_seals": set,
    "_version_bump_ns": dict,
    "_graph_nonce": str,
}
_a211_ARTIFACT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _a211_dc_fields(_a211_Artifact))
_a211_REVIEW_STATES: FrozenSet[str] = frozenset(_a211_REVIEW_ALLOWED)


def _a211_storage_layout(cls: type) -> Tuple[type, Tuple[type, ...], Tuple[Tuple[type, Dict[str, Any]], ...]]:
    _a211_copyreg._slotnames(cls)
    try:
        _a211_get_type_hints(cls)
    except Exception:
        pass
    mro = type.__getattribute__(cls, "__mro__")
    entries = tuple(
        (base, dict(vars(base))) for base in mro if base is not object and base is not list
    )
    return cls, mro, entries


_a211_REVIEW_LAYOUTS = tuple(
    _a211_storage_layout(cls) for cls in (_a211_ORIG_REVIEW_GRAPH, _a211_AuditLogList, _a211_Artifact)
)

DEFAULT_GUIDE_SHRINKAGE_QC_PRESET: _a211_Path = (
    _a211_Path(__file__).resolve().parents[4] / "config" / "presets" / "guide_shrinkage_qc_ivn.json"
)
_a211_MAX_PRESET_BYTES: int = 65536
_a211_MAX_DISCLAIMER_CHARS: int = 1024
_a211_MAX_GUIDE_SLEEVES: int = 64
_a211_MAX_COORD_MM: float = 1.0e100
_a211_MAX_PARAM_MM: float = 1.0e6
_a211_SEAT_MATCH_TOL_MM: float = 1.0e-6
_a211_MIN_MEAN_AXIS_NORM: float = 1.0e-6
_a211_MIN_SLEEVE_SEP_MM: float = 1.0e-9

_a211_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a211_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
    {
        "schema_version",
        "preset_id",
        "preset_source",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "disclaimer_vi",
        "assumptions",
        "parameters",
    }
)
_a211_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "resin_profile_id",
        "xy_shrinkage_percent",
        "z_shrinkage_percent",
        "xy_cure_bleed_mm",
        "z_cure_bleed_mm",
        "default_precompensated",
    }
)
_a211_SLEEVE_PLACEMENT_KEYS: FrozenSet[str] = frozenset(
    {
        "sleeve",
        "axis_lps",
        "platform_lps",
        "bottom_center_lps",
        "top_center_lps",
        "reference_point_lps",
    }
)
_a211_SLEEVE_SPEC_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "inner_diameter_mm",
        "outer_diameter_mm",
        "height_mm",
        "offset_mm",
        "lip",
    }
)
_a211_LIP_SPEC_DICT_KEYS: FrozenSet[str] = frozenset({"diameter_mm", "height_mm"})
_a211_SEAT_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "seat_diameter_mm",
        "channel_diameter_mm",
        "opening_side",
        "shoulder_from_bottom_mm",
    }
)
_a211_ALLOWED_OPENING_SIDES: FrozenSet[str] = frozenset({"coronal", "apical"})
_a211_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }
)
_a211_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})

_a211_REASON_DRILL_STOP: str = "DRILL_STOP_HOUSING_NOT_MODELED"
_a211_REASON_PRINTER_UNVERIFIED: str = "PRINTER_CALIBRATION_UNVERIFIED"
_a211_REASON_RESIN_UNVERIFIED: str = "RESIN_IFU_LOT_UNVERIFIED"
_a211_REASON_BUILD_NORMAL_ASSUMED: str = "BUILD_NORMAL_ASSUMED"
_a211_REASON_SINGLE_ANCHOR: str = "CROSS_ARCH_SPAN_SINGLE_ANCHOR"
_a211_ALLOWED_ADAPTER_REASONS: FrozenSet[str] = frozenset(
    {
        _a211_REASON_DRILL_STOP,
        _a211_REASON_PRINTER_UNVERIFIED,
        _a211_REASON_RESIN_UNVERIFIED,
        _a211_REASON_BUILD_NORMAL_ASSUMED,
        _a211_REASON_SINGLE_ANCHOR,
    }
)

_a211_UNKNOWN_SHRINKAGE_QC_STATUS: str = (
    "QC co ngót nhựa in SLA hoặc DLP và độ méo lỗ ống dẫn: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_GUIDE_SHRINKAGE_QC_PRESET",
    "GuideShrinkageQCPreset",
    "load_guide_shrinkage_qc_preset",
    "evaluate_guide_result_shrinkage_qc",
    "format_guide_shrinkage_qc_status",
]


class GuideShrinkageQCPreset:
    """Validated immutable chairside preset for SLA/DLP guide resin shrinkage and ovality QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "resin_profile_id",
        "xy_shrinkage_percent",
        "z_shrinkage_percent",
        "xy_cure_bleed_mm",
        "z_cure_bleed_mm",
        "default_precompensated",
        "thresholds",
        "disclaimer_vi",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    )

    def __init__(
        self,
        schema_version: int,
        preset_id: str,
        preset_source: str,
        resin_profile_id: str,
        xy_shrinkage_percent: float,
        z_shrinkage_percent: float,
        xy_cure_bleed_mm: float,
        z_cure_bleed_mm: float,
        default_precompensated: bool,
        thresholds: GuidePrintToleranceThresholds,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "resin_profile_id", resin_profile_id)
        object.__setattr__(self, "xy_shrinkage_percent", xy_shrinkage_percent)
        object.__setattr__(self, "z_shrinkage_percent", z_shrinkage_percent)
        object.__setattr__(self, "xy_cure_bleed_mm", xy_cure_bleed_mm)
        object.__setattr__(self, "z_cure_bleed_mm", z_cure_bleed_mm)
        object.__setattr__(self, "default_precompensated", default_precompensated)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise _a211_FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise _a211_FrozenInstanceError(f"cannot delete field {name!r}")

    def _as_tuple(self) -> Tuple[Any, ...]:
        return tuple(getattr(self, slot) for slot in self.__slots__)

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(f"{slot}={getattr(self, slot)!r}" for slot in self.__slots__)
        return f"{self.__class__.__name__}({parts})"


def _a211_clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _a211_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a211_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a211_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a211_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a211_plain_dict(value: Any) -> bool:
    return type(value) is dict and all(type(k) is str for k in value)


def _a211_check_review_layouts() -> None:
    for cls, expected, entries in _a211_REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise GuideShrinkageStepError("review_graph: INVALID_CLASS_LAYOUT")
        for base, originals in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (
                not all(type(k) is str for k in namespace)
                or (cls is _a211_AuditLogList and "_owner" in namespace)
                or namespace.keys() != originals.keys()
                or any(namespace[k] is not v for k, v in originals.items())
            ):
                raise GuideShrinkageStepError("review_graph: INVALID_CLASS_MEMBER")


def _a211_check_review_artifacts(artifacts: dict, specs: dict) -> None:
    if not _a211_plain_dict(artifacts) or not _a211_plain_dict(specs) or artifacts.keys() != specs.keys():
        raise GuideShrinkageStepError("review_graph: INVALID_KEYS")
    for aid, artifact in artifacts.items():
        if type(artifact) is not _a211_Artifact:
            raise GuideShrinkageStepError("review_graph: INVALID_ARTIFACT")
        state = object.__getattribute__(artifact, "__dict__")
        if not _a211_plain_dict(state) or state.keys() != _a211_ARTIFACT_FIELDS:
            raise GuideShrinkageStepError("review_graph: INVALID_ARTIFACT")
        spec, deps = specs[aid], state["depends_on"]
        if (
            type(state["id"]) is not str
            or state["id"] != aid
            or not aid
            or type(state["kind"]) is not str
            or not state["kind"]
            or type(state["version"]) is not int
            or state["version"] < 1
            or type(state["state"]) is not str
            or state["state"] not in _a211_REVIEW_STATES
            or type(deps) is not list
            or any(type(d) is not str for d in deps)
            or type(spec) is not tuple
            or len(spec) != 2
            or type(spec[0]) is not str
            or type(spec[1]) is not tuple
            or any(type(d) is not str for d in spec[1])
            or spec != (state["kind"], tuple(deps))
        ):
            raise GuideShrinkageStepError("review_graph: INVALID_ARTIFACT")


def _a211_validate_review_graph_strict(graph: object) -> None:
    """Strictly validate ReviewGraph storage without invoking graph or log descriptors."""
    _a211_check_review_layouts()
    if graph is None:
        return
    if type(graph) is not _a211_ORIG_REVIEW_GRAPH or type(_a211_ORIG_RG_LOG_PROP) is not property:
        raise GuideShrinkageStepError("review_graph: INVALID_GRAPH_OR_LOG_DESCRIPTOR")
    raw = object.__getattribute__(graph, "__dict__")
    if (
        not _a211_plain_dict(raw)
        or raw.keys() != _a211_GRAPH_FIELDS.keys()
        or any(type(raw[k]) is not cls for k, cls in _a211_GRAPH_FIELDS.items())
    ):
        raise GuideShrinkageStepError("review_graph: INVALID_FIELDS")

    _a211_check_review_artifacts(raw["a"], raw["_artifact_specs"])
    nonce = raw["_graph_nonce"]
    bumps = raw["_version_bump_ns"]
    if (
        len(nonce) != 32
        or any(c not in "0123456789abcdef" for c in nonce)
        or not _a211_plain_dict(bumps)
        or any(type(ns) is not int or ns < 0 for ns in bumps.values())
        or any(type(seal) is not str for seal in raw["_retired_decision_seals"])
    ):
        raise GuideShrinkageStepError("review_graph: INVALID_METADATA")

    for chain, record in raw["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _a211_plain_dict(record):
            raise GuideShrinkageStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (
                type(pair) is not tuple
                or len(pair) != 2
                or type(pair[0]) is not str
                or type(pair[1]) is not int
                or pair[1] < 1
            ):
                raise GuideShrinkageStepError("review_graph: INVALID_BINDING")

    log = raw["_log_entries"]
    storage = object.__getattribute__(log, "__dict__")
    if not _a211_plain_dict(storage) or storage.keys() != {"_owner"} or storage["_owner"] is not graph:
        raise GuideShrinkageStepError("review_graph: INVALID_LOG_OWNER")
    events = raw["_events"]
    if list.__len__(log) != list.__len__(events):
        raise GuideShrinkageStepError("review_graph: INVALID_LOG_LENGTH")
    for records in (events, log):
        if not all(_a211_plain_dict(entry) for entry in list.__iter__(records)):
            raise GuideShrinkageStepError("review_graph: INVALID_RECORD")


def _a211_reject_non_finite_preset_constant(_token: str) -> Any:
    raise GuideShrinkageStepError("guide_shrinkage_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a211_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a211_preset_exact_float(
    value: object,
    *,
    min_value: float,
    min_inclusive: bool,
    max_value: float,
    max_inclusive: bool,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: NUMERIC_OVERFLOW") from None
    if not _a211_ISFINITE(fv):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a211_COPYSIGN(1.0, fv) < 0.0:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: NEGATIVE_ZERO_REJECTED")
    if min_inclusive:
        if fv < min_value:
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if fv <= min_value:
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: PARAMETER_OUT_OF_RANGE")
    if max_inclusive:
        if fv > max_value:
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if fv >= max_value:
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: PARAMETER_OUT_OF_RANGE")
    return _a211_clean_zero(fv)


def _a211_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a211_MAX_DISCLAIMER_CHARS:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_DISCLAIMER")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_DISCLAIMER")
    try:
        return _a211_VALIDATE_CLEAN_TEXT_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a211_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a211_PHI_F06_GUARD_ERROR:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_DISCLAIMER") from None


def _a211_is_macos_root_alias(path: _a211_Path) -> bool:
    return _a211_sys_mod.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a211_assert_not_symlink_or_junction(cur: _a211_Path) -> None:
    if _a211_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a211_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a211_os_mod.lstat(cur)
    except GuideShrinkageStepError:
        raise
    except OSError:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a211_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a211_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: SYMLINK_PATH_REJECTED")


def _a211_assert_no_symlink_chain(path: _a211_Path) -> None:
    """Reject symlinks or junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a211_Path] = None
        for part in path.parts:
            cur = _a211_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a211_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a211_Path.cwd() / path
        except OSError:
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a211_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a211_assert_not_symlink_or_junction(cur_abs)


def _a211_read_regular_preset_text(path: _a211_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a211_assert_no_symlink_chain(path)
    try:
        lst = _a211_os_mod.lstat(path)
    except OSError:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a211_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a211_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a211_stat_mod.S_ISREG(lst.st_mode)
    ):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a211_MAX_PRESET_BYTES:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a211_os_mod.lstat(resolved)
    except OSError:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a211_stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a211_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a211_stat_mod.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a211_MAX_PRESET_BYTES:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a211_os_mod.O_RDONLY | getattr(_a211_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _a211_os_mod.open(_a211_os_mod.fspath(path), flags)
    except OSError:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a211_os_mod.fstat(fd)
        if (
            not _a211_stat_mod.S_ISREG(fst.st_mode)
            or fst.st_size > _a211_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a211_os_mod.read(fd, _a211_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a211_MAX_PRESET_BYTES:
                raise GuideShrinkageStepError("guide_shrinkage_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except GuideShrinkageStepError:
        raise
    except OSError:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a211_os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_UTF8") from None


def load_guide_shrinkage_qc_preset(
    preset_path: Optional[_a211_Union[_a211_Path, str, _a211_os_mod.PathLike]] = None,
) -> GuideShrinkageQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/guide_shrinkage_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_GUIDE_SHRINKAGE_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: EMPTY_PRESET_PATH")
        path = _a211_Path(preset_path)
    elif isinstance(preset_path, _a211_os_mod.PathLike):
        try:
            raw_fspath = _a211_os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise GuideShrinkageStepError("guide_shrinkage_qc_preset: EMPTY_PRESET_PATH")
        path = _a211_Path(raw_fspath)
    else:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_PRESET_PATH")

    text = _a211_read_regular_preset_text(path)
    try:
        raw = _a211_JSON_LOADS(
            text,
            parse_constant=_a211_reject_non_finite_preset_constant,
            object_pairs_hook=_a211_reject_duplicate_preset_keys,
        )
    except GuideShrinkageStepError:
        raise
    except (_a211_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a211_PRESET_TOP_KEYS:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a211_is_valid_preset_token(preset_id):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _a211_VALIDATE_CLEAN_TEXT_ID(
            preset_id,
            field_name="preset_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a211_PHI_F06_GUARD_ERROR:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a211_ALLOWED_PRESET_SOURCES:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a211_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a211_PRESET_ASSUMPTIONS_KEYS:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    resin_profile_id = assumptions["resin_profile_id"]
    if not _a211_is_valid_preset_token(resin_profile_id):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_RESIN_PROFILE_ID")
    try:
        resin_profile_id = _a211_VALIDATE_CLEAN_TEXT_ID(
            resin_profile_id,
            field_name="resin_profile_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a211_PHI_F06_GUARD_ERROR:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_RESIN_PROFILE_ID") from None

    xy_shrink = _a211_preset_exact_float(
        assumptions["xy_shrinkage_percent"],
        min_value=_MIN_SHRINKAGE_PCT,
        min_inclusive=True,
        max_value=_MAX_SHRINKAGE_PCT_EXCL,
        max_inclusive=False,
    )
    z_shrink = _a211_preset_exact_float(
        assumptions["z_shrinkage_percent"],
        min_value=_MIN_SHRINKAGE_PCT,
        min_inclusive=True,
        max_value=_MAX_SHRINKAGE_PCT_EXCL,
        max_inclusive=False,
    )
    xy_bleed = _a211_preset_exact_float(
        assumptions["xy_cure_bleed_mm"],
        min_value=_MIN_CURE_BLEED_MM,
        min_inclusive=True,
        max_value=_MAX_CURE_BLEED_MM,
        max_inclusive=True,
    )
    z_bleed = _a211_preset_exact_float(
        assumptions["z_cure_bleed_mm"],
        min_value=_MIN_CURE_BLEED_MM,
        min_inclusive=True,
        max_value=_MAX_CURE_BLEED_MM,
        max_inclusive=True,
    )
    default_precomp = assumptions["default_precompensated"]
    if type(default_precomp) is not bool or default_precomp is not False:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: DEFAULT_PRECOMPENSATED_MUST_BE_FALSE")

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THRESHOLDS_FIELDS:
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_PARAMETERS_SECTION")

    max_rad = _a211_preset_exact_float(
        params["max_sleeve_bore_radial_error_mm"],
        min_value=0.0,
        min_inclusive=True,
        max_value=_a211_MAX_PARAM_MM,
        max_inclusive=True,
    )
    max_ov = _a211_preset_exact_float(
        params["max_sleeve_bore_ovality_mm"],
        min_value=0.0,
        min_inclusive=True,
        max_value=_a211_MAX_PARAM_MM,
        max_inclusive=True,
    )
    max_span = _a211_preset_exact_float(
        params["max_cross_arch_span_drift_mm"],
        min_value=0.0,
        min_inclusive=True,
        max_value=_a211_MAX_PARAM_MM,
        max_inclusive=True,
    )
    min_wall = _a211_preset_exact_float(
        params["min_post_cure_wall_thickness_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_a211_MAX_PARAM_MM,
        max_inclusive=True,
    )
    max_ang = _a211_preset_exact_float(
        params["max_angular_axis_drift_deg"],
        min_value=0.0,
        min_inclusive=True,
        max_value=_MAX_ANGULAR_THR_DEG,
        max_inclusive=True,
    )

    try:
        # Probe upstream model validation on a unit normal at load time.
        _a211_MODEL_SPEC_CLS(
            resin_profile_id=resin_profile_id,
            xy_shrinkage_percent=xy_shrink,
            z_shrinkage_percent=z_shrink,
            xy_cure_bleed_mm=xy_bleed,
            z_cure_bleed_mm=z_bleed,
            build_normal_lps=(0.0, 0.0, 1.0),
        )
        thresholds = _a211_THRESHOLDS_CLS(
            max_sleeve_bore_radial_error_mm=max_rad,
            max_sleeve_bore_ovality_mm=max_ov,
            max_cross_arch_span_drift_mm=max_span,
            min_post_cure_wall_thickness_mm=min_wall,
            max_angular_axis_drift_deg=max_ang,
        )
    except (_a211_QC_ERROR_CLS, ValueError, TypeError):
        raise GuideShrinkageStepError("guide_shrinkage_qc_preset: INVALID_THRESHOLDS") from None

    return GuideShrinkageQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        resin_profile_id=resin_profile_id,
        xy_shrinkage_percent=xy_shrink,
        z_shrinkage_percent=z_shrink,
        xy_cure_bleed_mm=xy_bleed,
        z_cure_bleed_mm=z_bleed,
        default_precompensated=False,
        thresholds=thresholds,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a211_coerce_adapter_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise GuideShrinkageStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a211_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise GuideShrinkageStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GuideShrinkageStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _a211_ISFINITE(fv):
        raise GuideShrinkageStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _a211_clean_zero(fv)


def _a211_coerce_adapter_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _a211_MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce exact tuple, list, or 1D non-bool ndarray of length 3 into plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
        and callable(getattr(value, "tolist", None))
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise GuideShrinkageStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise GuideShrinkageStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise GuideShrinkageStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise GuideShrinkageStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a211_coerce_adapter_float(raw_seq[0], code_prefix),
        _a211_coerce_adapter_float(raw_seq[1], code_prefix),
        _a211_coerce_adapter_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise GuideShrinkageStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a211_safe_unit3(vec: Tuple[float, float, float], code_prefix: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _a211_ISFINITE(scale) or scale == 0.0:
        raise GuideShrinkageStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = _a211_HYPOT(sx, sy, sz)
    if not _a211_ISFINITE(norm) or norm == 0.0:
        raise GuideShrinkageStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _a211_clean_zero(sx / norm)
    uy = _a211_clean_zero(sy / norm)
    uz = _a211_clean_zero(sz / norm)
    if not (_a211_ISFINITE(ux) and _a211_ISFINITE(uy) and _a211_ISFINITE(uz)):
        raise GuideShrinkageStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _a211_cross_check_seat(
    seat_obj: Any,
    seat_md: Any,
) -> Optional[Tuple[float, float, str, float]]:
    """Verify ``result.guide.seats[i]`` matches ``metadata['guide_parameters']['seats'][i]``."""
    if seat_obj is None:
        if seat_md is not None:
            raise GuideShrinkageStepError("seats: SEAT_METADATA_MISMATCH")
        return None
    if not _a211_plain_dict(seat_md) or set(seat_md.keys()) != _a211_SEAT_DICT_KEYS:
        raise GuideShrinkageStepError("seats: INVALID_SEAT_METADATA")

    try:
        obj_seat_d = _a211_coerce_adapter_float(getattr(seat_obj, "seat_diameter_mm"), "seats.seat_diameter_mm")
        obj_chan_d = _a211_coerce_adapter_float(getattr(seat_obj, "channel_diameter_mm"), "seats.channel_diameter_mm")
        obj_shoulder = _a211_coerce_adapter_float(
            getattr(seat_obj, "shoulder_from_bottom_mm"), "seats.shoulder_from_bottom_mm"
        )
        obj_opening = getattr(seat_obj, "opening_side")
    except AttributeError:
        raise GuideShrinkageStepError("seats: INVALID_SEAT_OBJECT") from None

    md_seat_d = _a211_coerce_adapter_float(seat_md["seat_diameter_mm"], "seats.seat_diameter_mm")
    md_chan_d = _a211_coerce_adapter_float(seat_md["channel_diameter_mm"], "seats.channel_diameter_mm")
    md_shoulder = _a211_coerce_adapter_float(
        seat_md["shoulder_from_bottom_mm"], "seats.shoulder_from_bottom_mm"
    )
    md_opening = seat_md["opening_side"]

    if (
        type(obj_opening) is not str
        or obj_opening not in _a211_ALLOWED_OPENING_SIDES
        or type(md_opening) is not str
        or obj_opening != md_opening
    ):
        raise GuideShrinkageStepError("seats: SEAT_OPENING_MISMATCH")
    if (
        abs(obj_seat_d - md_seat_d) > _a211_SEAT_MATCH_TOL_MM
        or abs(obj_chan_d - md_chan_d) > _a211_SEAT_MATCH_TOL_MM
        or abs(obj_shoulder - md_shoulder) > _a211_SEAT_MATCH_TOL_MM
    ):
        raise GuideShrinkageStepError("seats: SEAT_PARAMETER_MISMATCH")
    if obj_chan_d <= 0.0 or obj_seat_d <= obj_chan_d or obj_shoulder < 0.0:
        raise GuideShrinkageStepError("seats: INVALID_SEAT_DIMENSIONS")
    return obj_seat_d, obj_chan_d, obj_opening, obj_shoulder


def _a211_check_source_seat_match(
    seat_info: Optional[Tuple[float, float, str, float]],
    ss_seat: Any,
) -> None:
    if ss_seat is None:
        return
    if seat_info is None:
        raise GuideShrinkageStepError("sleeve_sources: SEAT_MISMATCH")
    if not _a211_plain_dict(ss_seat) or set(ss_seat.keys()) != _a211_SEAT_DICT_KEYS:
        raise GuideShrinkageStepError("sleeve_sources: INVALID_SEAT_METADATA")
    ss_seat_d = _a211_coerce_adapter_float(ss_seat["seat_diameter_mm"], "sleeve_sources.seat_diameter_mm")
    ss_chan_d = _a211_coerce_adapter_float(ss_seat["channel_diameter_mm"], "sleeve_sources.channel_diameter_mm")
    ss_shoulder = _a211_coerce_adapter_float(
        ss_seat["shoulder_from_bottom_mm"], "sleeve_sources.shoulder_from_bottom_mm"
    )
    ss_opening = ss_seat["opening_side"]
    if (
        type(ss_opening) is not str
        or ss_opening != seat_info[2]
        or abs(ss_seat_d - seat_info[0]) > _a211_SEAT_MATCH_TOL_MM
        or abs(ss_chan_d - seat_info[1]) > _a211_SEAT_MATCH_TOL_MM
        or abs(ss_shoulder - seat_info[3]) > _a211_SEAT_MATCH_TOL_MM
    ):
        raise GuideShrinkageStepError("sleeve_sources: SEAT_MISMATCH")


def _a211_compute_adapter_reasons(
    *,
    printer_calibration_verified: bool,
    resin_ifu_lot_verified: bool,
    build_normal_assumed: bool,
    n_sleeves: int,
) -> Tuple[str, ...]:
    reasons: List[str] = []
    if not printer_calibration_verified:
        reasons.append(_a211_REASON_PRINTER_UNVERIFIED)
    if not resin_ifu_lot_verified:
        reasons.append(_a211_REASON_RESIN_UNVERIFIED)
    if build_normal_assumed:
        reasons.append(_a211_REASON_BUILD_NORMAL_ASSUMED)
    if n_sleeves == 1:
        reasons.append(_a211_REASON_SINGLE_ANCHOR)
    return tuple(reasons)


def _a211_resolve_effective_verdict(
    upstream_status: str,
    upstream_reasons: Tuple[str, ...],
    adapter_reasons: Tuple[str, ...],
) -> Tuple[str, bool, Tuple[str, ...]]:
    """Shared Wave 26 X-5 downgrade rule (used identically by adapter and formatter)."""
    combined: List[str] = []
    seen: set = set()
    for token in (*upstream_reasons, *adapter_reasons):
        if token not in seen:
            seen.add(token)
            combined.append(token)
    if upstream_status == "FAIL":
        effective_status = "FAIL"
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
    else:
        effective_status = "PASS"
    effective_passed = effective_status == "PASS"
    return effective_status, effective_passed, tuple(combined)


def evaluate_guide_result_shrinkage_qc(
    result: Any,
    *,
    verified_model_spec: Optional[ResinShrinkageModelSpec] = None,
    precompensated: Optional[bool] = None,
    printer_calibration_verified: bool = False,
    resin_ifu_lot_verified: bool = False,
    build_normal_lps: Optional[Any] = None,
    preset_path: Optional[_a211_Union[_a211_Path, str, _a211_os_mod.PathLike]] = None,
    case_tag: str = "guide_step7_shrink",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-123 SLA/DLP guide shrinkage and ovality QC.

    - Strictly read-only on ``result.metadata`` and ``review_graph`` (enforcing strict
      ``ReviewGraph`` class layout and storage verification before upstream diagnostics).
    - Reads sleeve dimensions strictly from nested ``md["sleeves"][i]["sleeve"][...]``
      and passes stored ``axis_lps`` (platform -> apex) without sign negation.
    - Returns a non-raising ``UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)`` bundle on
      drill-stop guides where carved housing dimensions differ from ``md["sleeves"]``.
    - Enforces Rule 5 anti-forgery (rejects ``printer_calibration_verified=True``,
      ``resin_ifu_lot_verified=True``, or ``precompensated=True`` without an explicit
      exact ``ResinShrinkageModelSpec``) and preserves upstream ``printer_calibration_verified=False``.
    """
    try:
        clean_case_tag = _a211_VALIDATE_CLEAN_TEXT_ID(
            case_tag,
            field_name="case_tag",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a211_PHI_F06_GUARD_ERROR:
        raise GuideShrinkageStepError("case_tag: INVALID_CASE_TAG") from None

    # Opus 211-1 & X-8: strict ReviewGraph validation BEFORE diagnostics (and when None).
    _a211_validate_review_graph_strict(review_graph)

    # Opus X-4: strict built-in bool flags (reject 1, 0, np.bool_).
    if type(printer_calibration_verified) is not bool:
        raise GuideShrinkageStepError("printer_calibration_verified: INVALID_FLAG_TYPE")
    if type(resin_ifu_lot_verified) is not bool:
        raise GuideShrinkageStepError("resin_ifu_lot_verified: INVALID_FLAG_TYPE")
    if precompensated is not None and type(precompensated) is not bool:
        raise GuideShrinkageStepError("precompensated: INVALID_FLAG_TYPE")

    preset = load_guide_shrinkage_qc_preset(preset_path)
    eff_precompensated = preset.default_precompensated if precompensated is None else precompensated

    # Validate explicit verified_model_spec when supplied.
    raw_vms: Optional[Dict[str, Any]] = None
    if verified_model_spec is not None:
        if type(verified_model_spec) is not _a211_MODEL_SPEC_CLS:
            raise GuideShrinkageStepError("verified_model_spec: INVALID_MODEL_SPEC")
        try:
            raw_vms = _validate_strict_dataclass_dict(
                verified_model_spec,
                _MODEL_FIELDS,
                label="verified_model_spec",
                expected_type=_a211_MODEL_SPEC_CLS,
            )
            _a211_MODEL_SPEC_CLS.validate(verified_model_spec)
        except (_a211_QC_ERROR_CLS, _a211_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideShrinkageStepError("verified_model_spec: INVALID_MODEL_SPEC") from None

    # Opus 211-3 & 211-4: anti-forgery guard on verification flags and precompensation.
    if (printer_calibration_verified or resin_ifu_lot_verified or eff_precompensated) and raw_vms is None:
        raise GuideShrinkageStepError("shrinkage_verification: VERIFIED_MODEL_SPEC_REQUIRED")

    # Validate GuidePipelineResult structure (read-only).
    guide = getattr(result, "guide", None)
    seats_guide = getattr(guide, "seats", None)
    md = getattr(result, "metadata", None)
    if guide is None or not _a211_plain_dict(md):
        raise GuideShrinkageStepError("result: INVALID_GUIDE_RESULT")

    gp = md.get("guide_parameters")
    if not _a211_plain_dict(gp):
        raise GuideShrinkageStepError("guide_parameters: INVALID_METADATA")

    thickness_mm = _a211_coerce_adapter_float(gp.get("thickness_mm"), "guide_parameters.thickness_mm")
    if not (0.0 < thickness_mm <= _a211_MAX_PARAM_MM):
        raise GuideShrinkageStepError("guide_parameters.thickness_mm: OUT_OF_RANGE")
    offset_mm = _a211_coerce_adapter_float(gp.get("offset_mm"), "guide_parameters.offset_mm")
    if not (0.0 <= offset_mm <= _a211_MAX_PARAM_MM):
        raise GuideShrinkageStepError("guide_parameters.offset_mm: OUT_OF_RANGE")
    bore_gap_mm = _a211_coerce_adapter_float(gp.get("bore_gap_mm"), "guide_parameters.bore_gap_mm")
    if not (0.0 <= bore_gap_mm <= _a211_MAX_PARAM_MM):
        raise GuideShrinkageStepError("guide_parameters.bore_gap_mm: OUT_OF_RANGE")

    n_sleeves_gp = gp.get("n_sleeves")
    if type(n_sleeves_gp) is not int or not (1 <= n_sleeves_gp <= _a211_MAX_GUIDE_SLEEVES):
        raise GuideShrinkageStepError("guide_parameters.n_sleeves: OUT_OF_RANGE")

    sleeves_md = md.get("sleeves")
    seats_gp = gp.get("seats")
    if (
        type(sleeves_md) is not list
        or type(seats_guide) not in (tuple, list)
        or type(seats_gp) not in (list, tuple)
        or len(sleeves_md) != n_sleeves_gp
        or len(seats_guide) != n_sleeves_gp
        or len(seats_gp) != n_sleeves_gp
    ):
        raise GuideShrinkageStepError("sleeves: COUNT_OR_TYPE_MISMATCH")

    sleeve_sources = md.get("sleeve_sources")
    if sleeve_sources is not None:
        if (
            type(sleeve_sources) not in (list, tuple)
            or len(sleeve_sources) != n_sleeves_gp
            or any(not _a211_plain_dict(entry) for entry in sleeve_sources)
        ):
            raise GuideShrinkageStepError("sleeve_sources: INVALID_SLEEVE_SOURCES")

    # Opus X-3: Drill-stop housings are not modeled by md["sleeves"]; return non-raising UNKNOWN.
    is_drill_stop = "drill_stop" in md
    if not is_drill_stop and sleeve_sources is not None:
        for idx in range(n_sleeves_gp):
            if seats_gp[idx] is not None and sleeve_sources[idx].get("seat") is None:
                is_drill_stop = True
                break

    eff_resin_profile_id = (
        str(raw_vms["resin_profile_id"]) if raw_vms is not None else preset.resin_profile_id
    )

    if is_drill_stop:
        drill_stop_reasons: Tuple[str, ...] = (_a211_REASON_DRILL_STOP,)
        return {
            "qc": None,
            "diagnostics": None,
            "upstream_status": None,
            "status": "UNKNOWN",
            "passed": False,
            "failure_reasons": drill_stop_reasons,
            "adapter_reasons": drill_stop_reasons,
            "preset_id": preset.preset_id,
            "preset_source": preset.preset_source,
            "resin_profile_id": eff_resin_profile_id,
            "precompensated": eff_precompensated,
            "caller_attested_printer_calibration": printer_calibration_verified,
            "caller_attested_resin_ifu_lot": resin_ifu_lot_verified,
            "build_normal_assumed": False,
            "drill_stop_detected": True,
            "n_sleeves": n_sleeves_gp,
            "frame": "CBCT_LPS",
            "units": "mm",
            "evidence_tier": "ESTIMATED",
            "review_mode": "draft_ai",
            "requires_doctor_confirmation": True,
            "review_graph_attached": review_graph is not None,
            "review_graph_mutated": False,
            "disclaimer_vi": preset.disclaimer_vi,
        }

    # Resolve body wall thickness from min_thickness_mm when present, else thickness_mm.
    raw_min_t = md.get("min_thickness_mm")
    if raw_min_t is not None:
        body_wall_mm = _a211_coerce_adapter_float(raw_min_t, "min_thickness_mm")
        if not (0.0 < body_wall_mm <= _a211_MAX_PARAM_MM):
            raise GuideShrinkageStepError("min_thickness_mm: OUT_OF_RANGE")
    else:
        body_wall_mm = thickness_mm

    # Extract per-sleeve specs strictly from nested md["sleeves"][i]["sleeve"][...] (Opus X-2).
    sleeve_specs: List[SleeveBorePrintSpec] = []
    sleeve_centers: List[Tuple[float, float, float]] = []
    sleeve_axes: List[Tuple[float, float, float]] = []

    for idx in range(n_sleeves_gp):
        s_md = sleeves_md[idx]
        if not _a211_plain_dict(s_md) or set(s_md.keys()) != _a211_SLEEVE_PLACEMENT_KEYS:
            raise GuideShrinkageStepError("sleeves: INVALID_PLACEMENT_ENTRY")

        slv = s_md["sleeve"]
        if not _a211_plain_dict(slv) or set(slv.keys()) != _a211_SLEEVE_SPEC_DICT_KEYS:
            raise GuideShrinkageStepError("sleeves: INVALID_SLEEVE_SPEC_ENTRY")

        inner_d = _a211_coerce_adapter_float(slv["inner_diameter_mm"], "sleeves.inner_diameter_mm")
        outer_d = _a211_coerce_adapter_float(slv["outer_diameter_mm"], "sleeves.outer_diameter_mm")
        height_mm = _a211_coerce_adapter_float(slv["height_mm"], "sleeves.height_mm")
        slv_offset_mm = _a211_coerce_adapter_float(slv["offset_mm"], "sleeves.offset_mm")
        if (
            not (0.0 < inner_d <= _a211_MAX_PARAM_MM)
            or not (inner_d < outer_d <= _a211_MAX_PARAM_MM)
            or not (0.0 < height_mm <= _a211_MAX_PARAM_MM)
            or not (0.0 <= slv_offset_mm <= _a211_MAX_PARAM_MM)
        ):
            raise GuideShrinkageStepError("sleeves: INVALID_SLEEVE_DIMENSIONS")

        lip = slv["lip"]
        if lip is not None:
            if not _a211_plain_dict(lip) or set(lip.keys()) != _a211_LIP_SPEC_DICT_KEYS:
                raise GuideShrinkageStepError("sleeves: INVALID_LIP_METADATA")
            lip_d = _a211_coerce_adapter_float(lip["diameter_mm"], "sleeves.lip.diameter_mm")
            lip_h = _a211_coerce_adapter_float(lip["height_mm"], "sleeves.lip.height_mm")
            if not (outer_d < lip_d <= _a211_MAX_PARAM_MM) or not (0.0 < lip_h <= _a211_MAX_PARAM_MM):
                raise GuideShrinkageStepError("sleeves: INVALID_LIP_DIMENSIONS")

        _a211_coerce_adapter_vec3(s_md["platform_lps"], "sleeves.platform_lps")
        _a211_coerce_adapter_vec3(s_md["reference_point_lps"], "sleeves.reference_point_lps")
        bottom_lps = _a211_coerce_adapter_vec3(s_md["bottom_center_lps"], "sleeves.bottom_center_lps")
        top_lps = _a211_coerce_adapter_vec3(s_md["top_center_lps"], "sleeves.top_center_lps")

        # Opus 211-2: preserve axis_lps sign as stored (platform -> apex), no negation.
        axis_raw = _a211_coerce_adapter_vec3(s_md["axis_lps"], "sleeves.axis_lps", max_abs=None)
        axis_unit = _a211_safe_unit3(axis_raw, "sleeves.axis_lps")

        center_lps = (
            _a211_clean_zero(0.5 * (bottom_lps[0] + top_lps[0])),
            _a211_clean_zero(0.5 * (bottom_lps[1] + top_lps[1])),
            _a211_clean_zero(0.5 * (bottom_lps[2] + top_lps[2])),
        )
        if not all(_a211_ISFINITE(c) for c in center_lps):
            raise GuideShrinkageStepError("sleeves: NON_FINITE_CENTER")

        seat_info = _a211_cross_check_seat(seats_guide[idx], seats_gp[idx])
        if sleeve_sources is not None:
            _a211_check_source_seat_match(seat_info, sleeve_sources[idx].get("seat"))

        bore_d = seat_info[0] if seat_info is not None else (inner_d + bore_gap_mm)
        nominal_bore_radius = _a211_clean_zero(0.5 * bore_d)
        collar_wall = _a211_clean_zero(0.5 * (outer_d - bore_d))
        if not _a211_ISFINITE(nominal_bore_radius) or nominal_bore_radius <= 0.0:
            raise GuideShrinkageStepError("sleeves: INVALID_BORE_RADIUS")
        if not _a211_ISFINITE(collar_wall) or collar_wall <= 0.0:
            raise GuideShrinkageStepError("sleeves: NON_POSITIVE_COLLAR_WALL")
        nominal_wall = _a211_clean_zero(min(collar_wall, body_wall_mm))

        try:
            sl_spec = _a211_SLEEVE_SPEC_CLS(
                site_id=f"SLV-{idx + 1:02d}",
                center_lps=center_lps,
                axis_lps=axis_unit,
                nominal_bore_radius_mm=nominal_bore_radius,
                nominal_wall_thickness_mm=nominal_wall,
            )
        except (_a211_QC_ERROR_CLS, ValueError, TypeError):
            raise GuideShrinkageStepError("sleeves: INVALID_SLEEVE_PRINT_SPEC") from None

        sleeve_specs.append(sl_spec)
        sleeve_centers.append(center_lps)
        sleeve_axes.append(axis_unit)

    # Reject coincident multi-sleeve centers.
    for i in range(n_sleeves_gp):
        ci = sleeve_centers[i]
        for j in range(i + 1, n_sleeves_gp):
            cj = sleeve_centers[j]
            dist = _a211_HYPOT(cj[0] - ci[0], cj[1] - ci[1], cj[2] - ci[2])
            if not _a211_ISFINITE(dist) or dist <= _a211_MIN_SLEEVE_SEP_MM:
                raise GuideShrinkageStepError("sleeves: COINCIDENT_SLEEVE_CENTERS")

    # Resolve SE(3)-covariant build_normal_lps (Opus 211-3).
    if build_normal_lps is not None:
        bn_raw = _a211_coerce_adapter_vec3(build_normal_lps, "build_normal_lps", max_abs=None)
        eff_build_normal = _a211_safe_unit3(bn_raw, "build_normal_lps")
        build_normal_assumed = False
    else:
        build_normal_assumed = True
        ins_raw = md.get("insertion")
        if ins_raw is not None:
            if not _a211_plain_dict(ins_raw):
                raise GuideShrinkageStepError("insertion: INVALID_INSERTION_METADATA")
            ins_dir_raw = ins_raw.get("direction")
        else:
            ins_dir_raw = None

        if ins_dir_raw is not None:
            ins_vec = _a211_coerce_adapter_vec3(ins_dir_raw, "insertion.direction", max_abs=None)
            ins_u = _a211_safe_unit3(ins_vec, "insertion.direction")
            eff_build_normal = (
                _a211_clean_zero(-ins_u[0]),
                _a211_clean_zero(-ins_u[1]),
                _a211_clean_zero(-ins_u[2]),
            )
        else:
            inv_n = 1.0 / float(n_sleeves_gp)
            mx = sum(-ax[0] for ax in sleeve_axes) * inv_n
            my = sum(-ax[1] for ax in sleeve_axes) * inv_n
            mz = sum(-ax[2] for ax in sleeve_axes) * inv_n
            mnorm = _a211_HYPOT(mx, my, mz)
            if not _a211_ISFINITE(mnorm) or mnorm < _a211_MIN_MEAN_AXIS_NORM:
                raise GuideShrinkageStepError("build_normal_lps: DEGENERATE_MEAN_AXIS")
            eff_build_normal = _a211_safe_unit3((mx, my, mz), "build_normal_lps")

    try:
        if raw_vms is not None:
            eff_model_spec = _a211_MODEL_SPEC_CLS(
                resin_profile_id=raw_vms["resin_profile_id"],
                xy_shrinkage_percent=raw_vms["xy_shrinkage_percent"],
                z_shrinkage_percent=raw_vms["z_shrinkage_percent"],
                xy_cure_bleed_mm=raw_vms["xy_cure_bleed_mm"],
                z_cure_bleed_mm=raw_vms["z_cure_bleed_mm"],
                build_normal_lps=eff_build_normal,
            )
        else:
            eff_model_spec = _a211_MODEL_SPEC_CLS(
                resin_profile_id=preset.resin_profile_id,
                xy_shrinkage_percent=preset.xy_shrinkage_percent,
                z_shrinkage_percent=preset.z_shrinkage_percent,
                xy_cure_bleed_mm=preset.xy_cure_bleed_mm,
                z_cure_bleed_mm=preset.z_cure_bleed_mm,
                build_normal_lps=eff_build_normal,
            )
    except (_a211_QC_ERROR_CLS, ValueError, TypeError):
        raise GuideShrinkageStepError("model_spec: INVALID_MODEL_SPEC") from None

    try:
        qc = _a211_EVAL_SHRINKAGE_QC(
            tuple(sleeve_specs),
            model_spec=eff_model_spec,
            thresholds=preset.thresholds,
            precompensated=eff_precompensated,
            guide_id=clean_case_tag,
        )
    except (_a211_QC_ERROR_CLS, ValueError, TypeError):
        raise GuideShrinkageStepError("guide_shrinkage_qc: EVALUATION_FAILED") from None

    # Pass the exact same ReviewGraph object through to diagnostics (Opus 211-1).
    diag = _a211_DIAGNOSTICS_FN(qc, case_tag=clean_case_tag, review_graph=review_graph)

    try:
        _a211_JSON_DUMPS(diag, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise GuideShrinkageStepError("diagnostics: JSON_SERIALIZATION_FAILED") from None

    # Verify upstream governance invariants remain untouched.
    if (
        qc.printer_calibration_verified is not False
        or diag.get("printer_calibration_verified") is not False
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
    ):
        raise GuideShrinkageStepError("diagnostics: GOVERNANCE_INVARIANT_VIOLATION")

    upstream_status = diag["status"]
    upstream_reasons = tuple(diag["failure_reasons"])
    adapter_reasons = _a211_compute_adapter_reasons(
        printer_calibration_verified=printer_calibration_verified,
        resin_ifu_lot_verified=resin_ifu_lot_verified,
        build_normal_assumed=build_normal_assumed,
        n_sleeves=n_sleeves_gp,
    )
    effective_status, effective_passed, effective_reasons = _a211_resolve_effective_verdict(
        upstream_status,
        upstream_reasons,
        adapter_reasons,
    )

    return {
        "qc": qc,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "passed": effective_passed,
        "failure_reasons": effective_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "resin_profile_id": eff_model_spec.resin_profile_id,
        "precompensated": eff_precompensated,
        "caller_attested_printer_calibration": printer_calibration_verified,
        "caller_attested_resin_ifu_lot": resin_ifu_lot_verified,
        "build_normal_assumed": build_normal_assumed,
        "drill_stop_detected": False,
        "n_sleeves": n_sleeves_gp,
        "frame": "CBCT_LPS",
        "units": "mm",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a211_validate_status_lines(lines: Tuple[str, ...]) -> Optional[str]:
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return None
        try:
            _a211_VALIDATE_CLEAN_TEXT_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a211_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a211_PHI_F06_GUARD_ERROR:
            return None
    return "\n".join(lines)


def format_guide_shrinkage_qc_status(
    bundle: Optional[_a211_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for SLA/DLP guide shrinkage QC.

    - Re-verifies Wave 26 X-5 downgrade consistency and governance flags independently.
    - Handles both standard shrinkage QC bundles and non-raising drill-stop UNKNOWN bundles.
    - Zero forward/back slashes, zero micro symbols, and full F06/PHI validation on every line.
    - Fails closed to static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` on any tamper or error.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a211_Mapping):
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    resin_profile_id = bundle.get("resin_profile_id")
    caller_cal = bundle.get("caller_attested_printer_calibration")
    caller_ifu = bundle.get("caller_attested_resin_ifu_lot")
    precomp = bundle.get("precompensated")
    build_normal_assumed = bundle.get("build_normal_assumed")
    drill_stop_detected = bundle.get("drill_stop_detected")
    n_sleeves = bundle.get("n_sleeves")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    frame = bundle.get("frame")
    units = bundle.get("units")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_doc = bundle.get("requires_doctor_confirmation")

    if (
        type(preset_source) is not str
        or preset_source not in _a211_ALLOWED_PRESET_SOURCES
        or type(resin_profile_id) is not str
        or not resin_profile_id
        or len(resin_profile_id) > 128
        or "/" in resin_profile_id
        or "\\" in resin_profile_id
        or "\u00b5" in resin_profile_id
        or "\u03bc" in resin_profile_id
        or type(caller_cal) is not bool
        or type(caller_ifu) is not bool
        or type(precomp) is not bool
        or type(build_normal_assumed) is not bool
        or type(drill_stop_detected) is not bool
        or type(n_sleeves) is not int
        or not (1 <= n_sleeves <= _a211_MAX_GUIDE_SLEEVES)
        or type(bundle_status) is not str
        or bundle_status not in ("PASS", "FAIL", "UNKNOWN")
        or type(bundle_passed) is not bool
        or type(bundle_reasons) not in (list, tuple)
        or type(bundle_adapter_reasons) not in (list, tuple)
        or type(frame) is not str
        or frame != "CBCT_LPS"
        or type(units) is not str
        or units != "mm"
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or req_doc is not True
    ):
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    try:
        _a211_validate_preset_disclaimer(disclaimer_vi)
        _a211_VALIDATE_CLEAN_TEXT_ID(
            resin_profile_id,
            field_name="resin_profile_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except (GuideShrinkageStepError, _a211_PHI_F06_GUARD_ERROR):
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    if drill_stop_detected:
        if (
            bundle.get("diagnostics") is not None
            or bundle.get("qc") is not None
            or bundle.get("upstream_status") is not None
            or build_normal_assumed is not False
            or bundle_status != "UNKNOWN"
            or bundle_passed is not False
            or tuple(bundle_adapter_reasons) != (_a211_REASON_DRILL_STOP,)
            or tuple(bundle_reasons) != (_a211_REASON_DRILL_STOP,)
        ):
            return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

        ds_line1 = (
            f"QC co ngót nhựa in SLA hoặc DLP và độ méo lỗ ống dẫn: UNKNOWN ({_a211_REASON_DRILL_STOP}) · "
            f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
        )
        ds_line2 = (
            f"Phát hiện cấu hình cữ chặn mũi khoan trên {n_sleeves} ống dẫn · "
            f"Hình học vỏ hốc cữ chặn chưa được mô hình hóa từ metadata ống gốc · "
            f"Lý do: {_a211_REASON_DRILL_STOP}"
        )
        ds_line3 = (
            f"Hồ sơ nhựa {resin_profile_id} · Không tự động suy luận độ dày vách hay sai lệch co ngót "
            f"cho vỏ hốc cữ chặn — cần bác sĩ kiểm tra trực tiếp và xác nhận."
        )
        validated_ds = _a211_validate_status_lines((ds_line1, ds_line2, ds_line3))
        return validated_ds if validated_ds is not None else _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    diag = bundle.get("diagnostics")
    upstream_status = bundle.get("upstream_status")
    if type(diag) is not dict or type(upstream_status) is not str:
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    if (
        diag.get("printer_calibration_verified") is not False
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("frame") != "CBCT_LPS"
        or diag.get("units") != "mm"
        or diag.get("n_sleeves") != n_sleeves
        or diag.get("precompensated") is not precomp
        or diag.get("resin_profile_id") != resin_profile_id
    ):
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    diag_status = diag.get("status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("failure_reasons")
    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or upstream_status != diag_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or type(diag_reasons) not in (list, tuple)
        or any(type(r) is not str or r not in _ALLOWED_REASONS for r in diag_reasons)
    ):
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (diag_status == "FAIL" and len(diag_reasons) == 0):
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    if any(type(r) is not str or r not in _a211_ALLOWED_ADAPTER_REASONS for r in bundle_adapter_reasons):
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    expected_adapter_reasons = _a211_compute_adapter_reasons(
        printer_calibration_verified=caller_cal,
        resin_ifu_lot_verified=caller_ifu,
        build_normal_assumed=build_normal_assumed,
        n_sleeves=n_sleeves,
    )
    expected_status, expected_passed, expected_reasons = _a211_resolve_effective_verdict(
        diag_status,
        tuple(diag_reasons),
        expected_adapter_reasons,
    )

    if (
        bundle_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
        or tuple(bundle_reasons) != expected_reasons
    ):
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    metrics = diag.get("metrics")
    if type(metrics) is not dict:
        return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    max_rad = metrics.get("max_bore_radial_error_mm")
    max_ov = metrics.get("max_bore_ovality_mm")
    max_span = metrics.get("max_cross_arch_span_drift_mm")
    min_wall = metrics.get("min_post_cure_wall_thickness_mm")
    max_ang = metrics.get("max_angular_axis_drift_deg")
    max_nom_span = metrics.get("max_nominal_cross_arch_span_mm")

    for val in (max_rad, max_ov, max_span, min_wall, max_ang, max_nom_span):
        if type(val) is not float or not _a211_ISFINITE(val) or val < 0.0:
            return _a211_UNKNOWN_SHRINKAGE_QC_STATUS

    status_badge = (
        f"UNKNOWN ({', '.join(expected_reasons)})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"QC co ngót nhựa in SLA hoặc DLP và độ méo lỗ ống dẫn: {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )
    reasons_suffix = f" · Lý do: {', '.join(expected_reasons)}" if expected_reasons else ""
    line2 = (
        f"Sai số bán kính lỗ lớn nhất: {max_rad:.3f} mm · "
        f"Độ méo bầu dục lớn nhất: {max_ov:.3f} mm · "
        f"Sai lệch nhịp cung hàm: {max_span:.3f} mm · "
        f"Vách sau trùng hợp nhỏ nhất: {min_wall:.2f} mm · "
        f"Lệch góc trục lớn nhất: {max_ang:.2f} độ{reasons_suffix}"
    )

    precomp_phrase = "đã bù tỷ lệ trước in" if precomp else "chưa bù tỷ lệ trước in"
    cal_phrase = (
        "người gọi tự xác nhận hiệu chuẩn máy in"
        if caller_cal
        else "chưa xác minh hiệu chuẩn máy in"
    )
    ifu_phrase = (
        "người gọi tự xác nhận lô nhựa IFU"
        if caller_ifu
        else "chưa xác minh lô nhựa IFU"
    )
    bn_phrase = (
        "pháp tuyến bàn in giả định theo hướng lắp"
        if build_normal_assumed
        else "pháp tuyến bàn in do người gọi cung cấp"
    )
    anchor_phrase = (
        ", chỉ có 1 ống dẫn nên chưa kiểm chứng nhịp ngang cung hàm"
        if n_sleeves == 1
        else ""
    )
    line3 = (
        f"Hồ sơ nhựa {resin_profile_id} ({precomp_phrase}): "
        f"{cal_phrase}, {ifu_phrase}, {bn_phrase}{anchor_phrase} — cần bác sĩ xác nhận."
    )

    validated = _a211_validate_status_lines((line1, line2, line3))
    return validated if validated is not None else _a211_UNKNOWN_SHRINKAGE_QC_STATUS
