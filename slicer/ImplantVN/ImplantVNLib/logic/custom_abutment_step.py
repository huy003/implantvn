"""V2-137 (BSP-M7-07 / BSP-M8-04): Chairside 3D Slicer logic wrapper for Custom Ti-Base /
Hybrid Abutment gingival cuff height, cement-line depth, emergence-flare & anti-rotation
indexing clearance QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates ``review_graph``.
- Rejects NFC/NFD (and NFKC) duplicate ``site_id`` entries across sites with zero echo.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from ivn.custom_abutment_qc import (
    CUSTOM_ABUTMENT_FAILURE_REASON_SET,
    CustomAbutmentError,
    CustomAbutmentQC,
    CustomAbutmentSpec,
    CustomAbutmentThresholds,
    INDEXING_GEOMETRIES,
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
    "CustomAbutmentStepError",
    "custom_abutment_diagnostics",
]

# Bind canonical guards and schema sets at import time so post-import monkeypatching
# on ivn.phi_f06_guard, ivn.custom_abutment_qc, or json cannot weaken verification.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_JSON_DUMPS = json.dumps

_ALLOWED_REASONS: FrozenSet[str] = frozenset(CUSTOM_ABUTMENT_FAILURE_REASON_SET)
_ALLOWED_INDEXING: FrozenSet[str] = frozenset(INDEXING_GEOMETRIES)

_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CustomAbutmentSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CustomAbutmentThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CustomAbutmentQC))

_MAX_SITES = 64
_MAX_COORD_MM = 1.0e100
_MAX_DIM_MM = 1.0e6
_MAX_FLARE_THR_DEG = 90.0
_MAX_MARGIN_POINTS = 4096
_UNIT_TOL = 1e-6
_COVERAGE_COMPLETE_TOL = 1e-4
_BOUNDARY_REL_TOL = 1e-9
_REVERIFY_REL_TOL = 1e-9
_SE3_COND_SCALE_FLOOR_MM = 2000.0
_SE3_COND_ULP_FACTOR = 8.0 * 2.220446049250313e-16


class CustomAbutmentStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside custom-abutment QC diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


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
        raise CustomAbutmentStepError(str(exc)) from None


def _req_float(
    value: object,
    label: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise CustomAbutmentStepError(f"{label}: INVALID_FLOAT")
    if max_abs is not None and abs(value) > max_abs:
        raise CustomAbutmentStepError(f"{label}: MAGNITUDE_EXCEEDS_BOUND")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise CustomAbutmentStepError(f"{label}: OUT_OF_DOMAIN")
    return _clean_zero(value)


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise CustomAbutmentStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise CustomAbutmentStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]", max_abs=max_abs),
        _req_float(value[1], f"{label}[1]", max_abs=max_abs),
        _req_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise CustomAbutmentStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise CustomAbutmentStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise CustomAbutmentStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _build_frame(w_hat: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.array(w_hat, dtype=np.float64)
    ax, ay, az = abs(w_hat[0]), abs(w_hat[1]), abs(w_hat[2])
    if ax <= ay and ax <= az:
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif ay <= az:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_raw = np.cross(helper, w)
    u_hat = np.array(_safe_unit3((float(u_raw[0]), float(u_raw[1]), float(u_raw[2])), "frame_u"), dtype=np.float64)
    v_raw = np.cross(w, u_hat)
    v_hat = np.array(_safe_unit3((float(v_raw[0]), float(v_raw[1]), float(v_raw[2])), "frame_v"), dtype=np.float64)
    return u_hat, v_hat, w


def _pt_to_seg_dist_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    ex = bx - ax
    ey = by - ay
    len2 = ex * ex + ey * ey
    if len2 <= 1e-24:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * ex + (py - ay) * ey) / len2
    if t <= 0.0:
        return math.hypot(px - ax, py - ay)
    if t >= 1.0:
        return math.hypot(px - bx, py - by)
    return math.hypot(px - (ax + t * ex), py - (ay + t * ey))


def _segs_intersect_or_touch_2d(
    p1x: float,
    p1y: float,
    p2x: float,
    p2y: float,
    q1x: float,
    q1y: float,
    q2x: float,
    q2y: float,
    tol: float = 1e-10,
) -> bool:
    px = p2x - p1x
    py = p2y - p1y
    qx = q2x - q1x
    qy = q2y - q1y
    lp = math.hypot(px, py)
    lq = math.hypot(qx, qy)
    if lp <= 1e-15 or lq <= 1e-15:
        return True
    dq1 = (px * (q1y - p1y) - py * (q1x - p1x)) / lp
    dq2 = (px * (q2y - p1y) - py * (q2x - p1x)) / lp
    dp1 = (qx * (p1y - q1y) - qy * (p1x - q1x)) / lq
    dp2 = (qx * (p2y - q1y) - qy * (p2x - q1x)) / lq
    if ((dq1 > 0.0 and dq2 < 0.0) or (dq1 < 0.0 and dq2 > 0.0)) and (
        (dp1 > 0.0 and dp2 < 0.0) or (dp1 < 0.0 and dp2 > 0.0)
    ):
        return True
    if (
        _pt_to_seg_dist_2d(q1x, q1y, p1x, p1y, p2x, p2y) <= tol
        or _pt_to_seg_dist_2d(q2x, q2y, p1x, p1y, p2x, p2y) <= tol
        or _pt_to_seg_dist_2d(p1x, p1y, q1x, q1y, q2x, q2y) <= tol
        or _pt_to_seg_dist_2d(p2x, p2y, q1x, q1y, q2x, q2y) <= tol
    ):
        return True
    return False


def _independent_spec_curve_metrics(
    plat: Tuple[float, float, float],
    w_hat: Tuple[float, float, float],
    p_rad: float,
    curve: Tuple[Tuple[float, float, float], ...],
) -> Tuple[float, float]:
    """Independently recompute exact margin perimeter and max emergence flare angle from spec."""
    if len(curve) == 0:
        return _clean_zero(2.0 * math.pi * p_rad), 0.0

    u_hat, v_hat, w_arr = _build_frame(w_hat)
    plat_arr = np.array(plat, dtype=np.float64)
    pts_arr = np.asarray(curve, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        rel = pts_arr - plat_arr[None, :]
        u_c = rel @ u_hat
        v_c = rel @ v_hat
        z_c = rel @ w_arr
    if not (np.all(np.isfinite(u_c)) and np.all(np.isfinite(v_c)) and np.all(np.isfinite(z_c))):
        raise CustomAbutmentStepError("margin_curve_lps: NON_FINITE_PROJECTION")

    k = len(curve)
    for idx_v in range(k):
        if float(z_c[idx_v]) < -1e-9:
            raise CustomAbutmentStepError("margin_curve_lps: SUB_PLATFORM_Z_NEGATIVE")

    segs: List[Tuple[int, int, float]] = []
    lens: List[float] = []
    for i in range(k):
        j = (i + 1) % k
        slen = math.hypot(float(u_c[j] - u_c[i]), float(v_c[j] - v_c[i]), float(z_c[j] - z_c[i]))
        if not math.isfinite(slen):
            raise CustomAbutmentStepError("margin_curve_lps: SEGMENT_OVERFLOW")
        if slen <= 1e-12:
            continue
        segs.append((i, j, slen))
        lens.append(slen)
    if len(segs) < 3:
        raise CustomAbutmentStepError("margin_curve_lps: DEGENERATE_LOOP")
    perim = math.fsum(lens)
    if not math.isfinite(perim) or perim <= 1e-9:
        raise CustomAbutmentStepError("margin_curve_lps: ZERO_PERIMETER")

    spec_scale = max(
        _SE3_COND_SCALE_FLOOR_MM,
        p_rad,
        max(abs(c) for c in plat),
        max(max(abs(c) for c in pt) for pt in curve),
    )
    dr_nom_tol = 0.75 * _SE3_COND_ULP_FACTOR * spec_scale

    max_flare = 0.0

    def _flare_at(u_v: float, v_v: float, z_v: float) -> float:
        r_v = math.hypot(u_v, v_v)
        if not math.isfinite(r_v) or r_v <= 1e-9:
            raise CustomAbutmentStepError("margin_curve_lps: VERTEX_ON_AXIS")
        z_eff = 0.0 if z_v < 0.0 else z_v
        dr = r_v - p_rad
        if dr <= dr_nom_tol:
            return 0.0
        return max(0.0, math.degrees(math.atan2(dr, z_eff)))

    m_segs = len(segs)
    seg_2d: List[Tuple[float, float, float, float, float, float, float, float]] = []
    angle_terms: List[float] = []
    for ia, ib, _sl in segs:
        ua, va, za = float(u_c[ia]), float(v_c[ia]), float(z_c[ia])
        ub, vb, zb = float(u_c[ib]), float(v_c[ib]), float(z_c[ib])
        for fl in (_flare_at(ua, va, za), _flare_at(ub, vb, zb)):
            if fl > max_flare:
                max_flare = fl
        eu = ub - ua
        ev = vb - va
        len2_2d = eu * eu + ev * ev
        if not math.isfinite(len2_2d) or len2_2d <= 1e-18:
            raise CustomAbutmentStepError("margin_curve_lps: VERTICAL_OR_DEGENERATE_2D_SEGMENT")
        t_cl = -(ua * eu + va * ev) / len2_2d
        if t_cl < 0.0:
            t_cl = 0.0
        elif t_cl > 1.0:
            t_cl = 1.0
        if math.hypot(ua + t_cl * eu, va + t_cl * ev) <= 1e-9:
            raise CustomAbutmentStepError("margin_curve_lps: SEGMENT_CROSSES_ABUTMENT_AXIS")
        seg_2d.append(
            (
                ua,
                va,
                ub,
                vb,
                ua if ua <= ub else ub,
                ub if ua <= ub else ua,
                va if va <= vb else vb,
                vb if va <= vb else va,
            )
        )
        angle_terms.append(math.atan2(ua * vb - va * ub, ua * ub + va * vb))

    for s_idx in range(m_segs):
        ua, va, ub, vb, _u0, _u1, _v0, _v1 = seg_2d[s_idx]
        ub2, vb2, uc, vc, _u2, _u3, _v2, _v3 = seg_2d[(s_idx + 1) % m_segs]
        e1x, e1y = ub - ua, vb - va
        e2x, e2y = uc - ub2, vc - vb2
        l1 = math.hypot(e1x, e1y)
        l2 = math.hypot(e2x, e2y)
        if ((e1x * e2x + e1y * e2y) / (l1 * l2)) <= -1.0 + 1e-12:
            raise CustomAbutmentStepError("margin_curve_lps: SELF_INTERSECTING_2D_LOOP")

    order_u = sorted(range(m_segs), key=lambda idx: seg_2d[idx][4])
    for pos_a in range(m_segs):
        idx_a = order_u[pos_a]
        p1x, p1y, p2x, p2y, _u0a, u1a, v0a, v1a = seg_2d[idx_a]
        for pos_b in range(pos_a + 1, m_segs):
            idx_b = order_u[pos_b]
            q1x, q1y, q2x, q2y, u0b, _u1b, v0b, v1b = seg_2d[idx_b]
            if u0b > u1a + 1e-10:
                break
            if v1a < v0b - 1e-10 or v1b < v0a - 1e-10:
                continue
            if (idx_a + 1) % m_segs == idx_b or (idx_b + 1) % m_segs == idx_a:
                continue
            if _segs_intersect_or_touch_2d(p1x, p1y, p2x, p2y, q1x, q1y, q2x, q2y):
                raise CustomAbutmentStepError("margin_curve_lps: SELF_INTERSECTING_2D_LOOP")

    total_wind_rad = math.fsum(angle_terms)
    if not math.isfinite(total_wind_rad):
        raise CustomAbutmentStepError("margin_curve_lps: NON_FINITE_WINDING")
    wind_turns = round(total_wind_rad / (2.0 * math.pi))
    if abs(total_wind_rad - wind_turns * 2.0 * math.pi) > 1e-6 or abs(wind_turns) != 1:
        raise CustomAbutmentStepError("margin_curve_lps: MUST_ENCLOSE_ABUTMENT_AXIS")

    return _clean_zero(perim), _clean_zero(max_flare)


def _independent_verdict(
    *,
    sub_d: float,
    sup_e: float,
    flare_deg: float,
    blanch: float,
    chim_h: float,
    idx_geom: str,
    idx_clr: Optional[float],
    is_esthetic: bool,
    th: Dict[str, float],
) -> Tuple[str, bool, Tuple[str, ...]]:
    reasons: List[str] = []
    if sub_d > th["max_subgingival_cement_depth_mm"] + _btol(th["max_subgingival_cement_depth_mm"]):
        reasons.append("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL")
    if is_esthetic and (
        sup_e > th["max_supragingival_margin_exposure_mm"] + _btol(th["max_supragingival_margin_exposure_mm"])
    ):
        reasons.append("MARGIN_EXPOSED_SUPRAGINGIVAL")
    if chim_h < th["min_chimney_retention_height_mm"] - _btol(th["min_chimney_retention_height_mm"]):
        reasons.append("CHIMNEY_RETENTION_TOO_SHORT")
    if flare_deg > th["max_emergence_flare_angle_deg"] + _btol(th["max_emergence_flare_angle_deg"]):
        reasons.append("EMERGENCE_FLARE_ANGLE_EXCEEDED")
    if idx_geom != "non_engaging":
        if idx_clr is None:
            # Wave20 P1-3: unmeasured anti-rotation fit is never certified.
            reasons.append("INDEXING_CLEARANCE_UNVERIFIED")
        elif (
            idx_clr < th["min_indexing_clearance_mm"] - _btol(th["min_indexing_clearance_mm"])
            or idx_clr > th["max_indexing_clearance_mm"] + _btol(th["max_indexing_clearance_mm"])
        ):
            reasons.append("INDEXING_CLEARANCE_OUT_OF_RANGE")
    if blanch > th["max_soft_tissue_blanching_mm"] + _btol(th["max_soft_tissue_blanching_mm"]):
        reasons.append("SOFT_TISSUE_OVERCOMPRESSION")

    reasons_t = tuple(reasons)
    passed = len(reasons_t) == 0
    if passed:
        return "PASS", True, reasons_t
    if reasons_t == ("INDEXING_CLEARANCE_UNVERIFIED",):
        return "UNKNOWN", False, reasons_t
    return "FAIL", False, reasons_t


def _independent_coverage_unknown_reasons(idx_geom: str, idx_clr: Optional[float]) -> Tuple[str, ...]:
    if idx_geom != "non_engaging" and idx_clr is None:
        return ("NO_GINGIVAL_SURFACE_OVERLAP", "INDEXING_CLEARANCE_UNVERIFIED")
    return ("NO_GINGIVAL_SURFACE_OVERLAP",)


def _verify_and_serialize_site_qc(qc: object, idx: int) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Independently verify exact types, __dict__, spec math, thresholds, and verdict (monkeypatch-proof)."""
    prefix = f"qc_results[{idx}]"
    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc,
            _QC_FIELDS,
            label=prefix,
            expected_type=CustomAbutmentQC,
        )
    except PhiF06GuardError as exc:
        raise CustomAbutmentStepError(str(exc)) from None

    # Validate nested abutment_spec strictly from __dict__
    try:
        raw_spec = _validate_strict_dataclass_dict(
            raw_qc["abutment_spec"],
            _SPEC_FIELDS,
            label=f"{prefix}.abutment_spec",
            expected_type=CustomAbutmentSpec,
        )
    except PhiF06GuardError as exc:
        raise CustomAbutmentStepError(str(exc)) from None

    spec_sid = _guard_id(raw_spec["site_id"], f"{prefix}.abutment_spec.site_id")
    plat = _req_vec3(raw_spec["platform_center_lps"], f"{prefix}.platform_center_lps")
    ax = _req_vec3(raw_spec["axis_apical_to_coronal_lps"], f"{prefix}.axis_apical_to_coronal_lps", max_abs=None)
    ax_unit = _safe_unit3(ax, f"{prefix}.axis_apical_to_coronal_lps")
    ax_nrm = math.hypot(ax[0], ax[1], ax[2])
    if not math.isfinite(ax_nrm) or abs(ax_nrm - 1.0) > _UNIT_TOL:
        raise CustomAbutmentStepError(f"{prefix}.axis_apical_to_coronal_lps: NOT_UNIT_LENGTH")

    p_rad = _req_float(
        raw_spec["platform_radius_mm"],
        f"{prefix}.platform_radius_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )
    cuff_h = _req_float(
        raw_spec["gingival_cuff_height_mm"],
        f"{prefix}.gingival_cuff_height_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    spec_chim_h = _req_float(
        raw_spec["chimney_height_mm"],
        f"{prefix}.chimney_height_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )
    spec_chim_r = _req_float(
        raw_spec["chimney_radius_mm"],
        f"{prefix}.chimney_radius_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )
    spec_idx_geom = raw_spec["indexing_geometry"]
    if type(spec_idx_geom) is not str or spec_idx_geom not in _ALLOWED_INDEXING:
        raise CustomAbutmentStepError(f"{prefix}.indexing_geometry: INVALID_ENUM")
    spec_idx_clr: Optional[float] = None
    if raw_spec["indexing_radial_clearance_mm"] is not None:
        spec_idx_clr = _req_float(
            raw_spec["indexing_radial_clearance_mm"],
            f"{prefix}.indexing_radial_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )

    m_curve = raw_spec["margin_curve_lps"]
    if type(m_curve) is not tuple or len(m_curve) > _MAX_MARGIN_POINTS or (0 < len(m_curve) < 3):
        raise CustomAbutmentStepError(f"{prefix}.margin_curve_lps: INVALID_TUPLE")
    checked_curve: Tuple[Tuple[float, float, float], ...] = tuple(
        _req_vec3(pt, f"{prefix}.margin_curve_lps[{pi}]") for pi, pt in enumerate(m_curve)
    )
    exp_perim, exp_flare = _independent_spec_curve_metrics(plat, ax_unit, p_rad, checked_curve)

    # Validate nested thresholds strictly from __dict__
    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label=f"{prefix}.thresholds",
            expected_type=CustomAbutmentThresholds,
        )
    except PhiF06GuardError as exc:
        raise CustomAbutmentStepError(str(exc)) from None

    th_clean: Dict[str, float] = {
        "max_subgingival_cement_depth_mm": _req_float(
            raw_th["max_subgingival_cement_depth_mm"],
            f"{prefix}.max_subgingival_cement_depth_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        ),
        "max_supragingival_margin_exposure_mm": _req_float(
            raw_th["max_supragingival_margin_exposure_mm"],
            f"{prefix}.max_supragingival_margin_exposure_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        ),
        "min_chimney_retention_height_mm": _req_float(
            raw_th["min_chimney_retention_height_mm"],
            f"{prefix}.min_chimney_retention_height_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        ),
        "max_emergence_flare_angle_deg": _req_float(
            raw_th["max_emergence_flare_angle_deg"],
            f"{prefix}.max_emergence_flare_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_FLARE_THR_DEG,
        ),
        "min_indexing_clearance_mm": _req_float(
            raw_th["min_indexing_clearance_mm"],
            f"{prefix}.min_indexing_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        ),
        "max_indexing_clearance_mm": _req_float(
            raw_th["max_indexing_clearance_mm"],
            f"{prefix}.max_indexing_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        ),
        "max_soft_tissue_blanching_mm": _req_float(
            raw_th["max_soft_tissue_blanching_mm"],
            f"{prefix}.max_soft_tissue_blanching_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        ),
    }
    if th_clean["max_indexing_clearance_mm"] < th_clean["min_indexing_clearance_mm"]:
        raise CustomAbutmentStepError(f"{prefix}.thresholds: MAX_INDEXING_LESS_THAN_MIN")

    # Invoke class-level validate as defense-in-depth when unpatched.
    try:
        CustomAbutmentQC.validate(qc)  # type: ignore[arg-type]
    except (CustomAbutmentError, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise CustomAbutmentStepError(f"{prefix}: CLASS_VALIDATION_FAILED") from None

    # Governance & top-level fields
    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise CustomAbutmentStepError(f"{prefix}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise CustomAbutmentStepError(f"{prefix}.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise CustomAbutmentStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise CustomAbutmentStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise CustomAbutmentStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")

    case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")
    site_id = _guard_id(raw_qc["site_id"], f"{prefix}.site_id")
    if site_id != spec_sid:
        raise CustomAbutmentStepError(f"{prefix}.site_id: MISMATCH_WITH_SPEC")

    is_esthetic = _req_bool(raw_qc["is_esthetic_zone"], f"{prefix}.is_esthetic_zone")
    used_explicit = _req_bool(raw_qc["used_explicit_margin_curve"], f"{prefix}.used_explicit_margin_curve")
    if used_explicit is not (len(checked_curve) > 0):
        raise CustomAbutmentStepError(f"{prefix}.used_explicit_margin_curve: MISMATCH_WITH_SPEC")

    perim = _req_float(
        raw_qc["margin_perimeter_mm"], f"{prefix}.margin_perimeter_mm", allow_negative=False, allow_zero=False
    )
    if not _fmatch(perim, exp_perim):
        raise CustomAbutmentStepError(f"{prefix}.margin_perimeter_mm: MISMATCH_RECOMPUTED")

    cov = _req_float(
        raw_qc["margin_coverage_fraction"],
        f"{prefix}.margin_coverage_fraction",
        allow_negative=False,
        allow_zero=True,
        max_abs=1.0 + 1e-9,
    )
    flare_deg = _req_float(
        raw_qc["max_emergence_flare_angle_deg"],
        f"{prefix}.max_emergence_flare_angle_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=180.0,
    )
    if not _fmatch(flare_deg, exp_flare):
        raise CustomAbutmentStepError(f"{prefix}.max_emergence_flare_angle_deg: MISMATCH_RECOMPUTED")

    chim_h = _req_float(
        raw_qc["chimney_height_mm"],
        f"{prefix}.chimney_height_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_DIM_MM,
    )
    if not _fmatch(chim_h, spec_chim_h):
        raise CustomAbutmentStepError(f"{prefix}.chimney_height_mm: MISMATCH_WITH_SPEC")

    idx_geom = raw_qc["indexing_geometry"]
    if type(idx_geom) is not str or idx_geom != spec_idx_geom:
        raise CustomAbutmentStepError(f"{prefix}.indexing_geometry: MISMATCH_WITH_SPEC")

    idx_clr: Optional[float]
    if raw_qc["indexing_radial_clearance_mm"] is None or spec_idx_clr is None:
        if raw_qc["indexing_radial_clearance_mm"] is not None or spec_idx_clr is not None:
            raise CustomAbutmentStepError(f"{prefix}.indexing_radial_clearance_mm: MISMATCH_WITH_SPEC")
        idx_clr = None
    else:
        idx_clr = _req_float(
            raw_qc["indexing_radial_clearance_mm"],
            f"{prefix}.indexing_radial_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        if not _fmatch(idx_clr, spec_idx_clr):
            raise CustomAbutmentStepError(f"{prefix}.indexing_radial_clearance_mm: MISMATCH_WITH_SPEC")

    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name=f"{prefix}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise CustomAbutmentStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL", "UNKNOWN"):
        raise CustomAbutmentStepError(f"{prefix}.status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], f"{prefix}.passed")

    sub_raw = raw_qc["max_subgingival_cement_depth_mm"]
    sup_raw = raw_qc["max_supragingival_margin_exposure_mm"]
    mean_raw = raw_qc["mean_cement_margin_depth_mm"]
    blanch_raw = raw_qc["max_soft_tissue_blanching_mm"]

    sub_out: Optional[float]
    sup_out: Optional[float]
    mean_out: Optional[float]
    blanch_out: Optional[float]

    if status == "UNKNOWN" and "NO_GINGIVAL_SURFACE_OVERLAP" in reasons:
        if (
            passed is not False
            or reasons != _independent_coverage_unknown_reasons(idx_geom, idx_clr)
            or cov >= 1.0 - _COVERAGE_COMPLETE_TOL
            or sub_raw is not None
            or sup_raw is not None
            or mean_raw is not None
            or blanch_raw is not None
        ):
            raise CustomAbutmentStepError(f"{prefix}: UNKNOWN_STATE_INCONSISTENT")
        sub_out = sup_out = mean_out = blanch_out = None
    elif reasons == ("MESH_TOPOLOGY_INVALID",):
        if (
            status != "FAIL"
            or passed is not False
            or cov != 0.0
            or sub_raw is not None
            or sup_raw is not None
            or mean_raw is not None
            or blanch_raw is not None
        ):
            raise CustomAbutmentStepError(f"{prefix}: TOPOLOGY_INVALID_STATE_INCONSISTENT")
        sub_out = sup_out = mean_out = blanch_out = None
    else:
        if cov < 1.0 - _COVERAGE_COMPLETE_TOL:
            raise CustomAbutmentStepError(f"{prefix}: INCOMPLETE_COVERAGE_MUST_BE_UNKNOWN")
        sub_out = _req_float(
            sub_raw, f"{prefix}.max_subgingival_cement_depth_mm", allow_negative=False, allow_zero=True
        )
        sup_out = _req_float(
            sup_raw, f"{prefix}.max_supragingival_margin_exposure_mm", allow_negative=False, allow_zero=True
        )
        mean_out = _req_float(mean_raw, f"{prefix}.mean_cement_margin_depth_mm")
        blanch_out = _req_float(
            blanch_raw, f"{prefix}.max_soft_tissue_blanching_mm", allow_negative=False, allow_zero=True
        )
        if mean_out < -sup_out - 1e-9 or mean_out > sub_out + 1e-9:
            raise CustomAbutmentStepError(f"{prefix}.mean_cement_margin_depth_mm: OUTSIDE_EXTREMA")
        exp_status, exp_passed, exp_reasons = _independent_verdict(
            sub_d=sub_out,
            sup_e=sup_out,
            flare_deg=flare_deg,
            blanch=blanch_out,
            chim_h=chim_h,
            idx_geom=idx_geom,
            idx_clr=idx_clr,
            is_esthetic=is_esthetic,
            th=th_clean,
        )
        if status != exp_status or passed is not exp_passed or reasons != exp_reasons:
            raise CustomAbutmentStepError(f"{prefix}: INDEPENDENT_VERDICT_MISMATCH")

    row: Dict[str, Any] = {
        "case_id": case_id,
        "site_id": site_id,
        "status": status,
        "passed": passed,
        "is_esthetic_zone": is_esthetic,
        "used_explicit_margin_curve": used_explicit,
        "platform_center_lps": [plat[0], plat[1], plat[2]],
        "axis_apical_to_coronal_lps": [ax_unit[0], ax_unit[1], ax_unit[2]],
        "platform_radius_mm": p_rad,
        "gingival_cuff_height_mm": cuff_h,
        "chimney_height_mm": chim_h,
        "chimney_radius_mm": spec_chim_r,
        "indexing_geometry": idx_geom,
        "indexing_radial_clearance_mm": idx_clr,
        "margin_perimeter_mm": perim,
        "margin_coverage_fraction": cov,
        "max_subgingival_cement_depth_mm": sub_out,
        "max_supragingival_margin_exposure_mm": sup_out,
        "mean_cement_margin_depth_mm": mean_out,
        "max_emergence_flare_angle_deg": flare_deg,
        "max_soft_tissue_blanching_mm": blanch_out,
        "thresholds": th_clean,
        "failure_reasons": list(reasons),
    }
    return row, reasons


def custom_abutment_diagnostics(
    qc_results: Sequence[CustomAbutmentQC],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON summary.

    - Re-verifies every dataclass ``__dict__``, exact runtime type, spec-derived geometry,
      threshold verdict, and closed failure reason independently (catching forged structs even
      when ``CustomAbutmentQC.validate`` and ``ivn.phi_f06_guard`` are monkeypatched to no-ops).
    - Rejects NFC/NFD (and NFKC) duplicate ``site_id`` entries across ``qc_results`` with zero echo.
    - Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
      ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates ``review_graph``.
    """
    clean_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None and type(review_graph) is not ReviewGraph:
        raise CustomAbutmentStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")

    if type(qc_results) not in (list, tuple):
        raise CustomAbutmentStepError("qc_results: EXPECTED_LIST_OR_TUPLE")
    if len(qc_results) > _MAX_SITES:
        raise CustomAbutmentStepError("qc_results: EXCEEDS_MAX_SITES")

    site_rows: List[Dict[str, Any]] = []
    seen_nfc: Set[str] = set()
    seen_nfkc: Set[str] = set()
    blocking_reasons: List[str] = []

    n_passed = 0
    n_failed = 0
    n_unknown = 0
    overall_max_sub: Optional[float] = None
    overall_max_sup: Optional[float] = None
    overall_max_flare: Optional[float] = None
    overall_max_blanch: Optional[float] = None

    for idx, qc in enumerate(qc_results):
        row, reasons = _verify_and_serialize_site_qc(qc, idx)
        sid = str(row["site_id"])
        sid_nfc = unicodedata.normalize("NFC", sid)
        sid_nfkc = unicodedata.normalize("NFKC", sid)
        if sid_nfc in seen_nfc or sid_nfkc in seen_nfkc:
            raise CustomAbutmentStepError(f"qc_results[{idx}]: DUPLICATE_SITE_ID")
        seen_nfc.add(sid_nfc)
        seen_nfkc.add(sid_nfkc)
        site_rows.append(row)

        st = row["status"]
        if st == "PASS":
            n_passed += 1
        elif st == "FAIL":
            n_failed += 1
        else:
            n_unknown += 1

        for r in reasons:
            if r not in blocking_reasons:
                blocking_reasons.append(r)

        sv = row["max_subgingival_cement_depth_mm"]
        if sv is not None and (overall_max_sub is None or sv > overall_max_sub):
            overall_max_sub = sv
        ev = row["max_supragingival_margin_exposure_mm"]
        if ev is not None and (overall_max_sup is None or ev > overall_max_sup):
            overall_max_sup = ev
        fv = row["max_emergence_flare_angle_deg"]
        if overall_max_flare is None or fv > overall_max_flare:
            overall_max_flare = fv
        bv = row["max_soft_tissue_blanching_mm"]
        if bv is not None and (overall_max_blanch is None or bv > overall_max_blanch):
            overall_max_blanch = bv

    if not site_rows:
        overall_status = "UNKNOWN"
        blocking_reasons.append("NO_GINGIVAL_SURFACE_OVERLAP")
    elif n_failed > 0:
        overall_status = "FAIL"
    elif n_unknown > 0:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "diagnostics_kind": "custom_abutment_emergence_and_cement_margin_qc",
        "case_tag": clean_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
        "n_sites": len(site_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_unknown": n_unknown,
        "max_subgingival_cement_depth_mm_overall": overall_max_sub,
        "max_supragingival_margin_exposure_mm_overall": overall_max_sup,
        "max_emergence_flare_angle_deg_overall": overall_max_flare,
        "max_soft_tissue_blanching_mm_overall": overall_max_blanch,
        "blocking_reasons": blocking_reasons,
        "sites": site_rows,
    }

    try:
        _validate_clean_nested_payload(
            payload,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise CustomAbutmentStepError(str(exc)) from None

    try:
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise CustomAbutmentStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
