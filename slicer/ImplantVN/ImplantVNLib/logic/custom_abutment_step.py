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


# =============================================================================
# Wave 25 Slice 1 (#198): Hardened Preset Loader, Pure-NumPy Gingival ROI Crop,
# Step 6 Ti-Base Adapter & Plain-Text Vietnamese Status Formatter
# =============================================================================

from dataclasses import dataclass  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402
import stat  # noqa: E402
import sys  # noqa: E402
from typing import Mapping, Union  # noqa: E402

from ivn.custom_abutment_qc import (  # noqa: E402
    evaluate_custom_abutment_qc as _EVALUATE_CUSTOM_ABUTMENT_QC,
)

# Bind callables and types at module load time for post-import monkeypatch immunity.
_JSON_LOADS = json.loads
_CustomAbutmentSpec = CustomAbutmentSpec
_CustomAbutmentThresholds = CustomAbutmentThresholds
_CustomAbutmentError = CustomAbutmentError
_PhiF06GuardError = PhiF06GuardError
_CUSTOM_ABUTMENT_DIAGNOSTICS = custom_abutment_diagnostics

DEFAULT_CUSTOM_ABUTMENT_QC_PRESET: Path = (
    Path(__file__).resolve().parents[4] / "config" / "presets" / "custom_abutment_qc_ivn.json"
)
_MAX_PRESET_BYTES: int = 65536
_MAX_DISCLAIMER_CHARS: int = 1024
_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "nominal_gingival_cuff_height_mm",
        "default_indexing_geometry",
        "esthetic_zone_max_tooth_number",
        "gingival_roi_radial_padding_mm",
        "gingival_roi_axial_padding_mm",
    }
)
_ALLOWED_ENGAGING_INDEXING: FrozenSet[str] = frozenset(
    g for g in _ALLOWED_INDEXING if g != "non_engaging"
)
_MIN_ROI_RADIAL_PADDING_MM: float = 3.5
_MAX_ROI_PADDING_MM: float = 50.0
_VALID_PERMANENT_FDI: FrozenSet[int] = frozenset(
    list(range(11, 19))
    + list(range(21, 29))
    + list(range(31, 39))
    + list(range(41, 49))
)
_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_MIN_DIRECTION_NORM: float = 1e-12

_UNKNOWN_ABUTMENT_QC_STATUS: str = (
    "QC trụ phục hình Ti-base: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)
_MISSING_IOS_ABUTMENT_QC_STATUS: str = (
    "QC trụ phục hình Ti-base: UNKNOWN (QC_UNAVAILABLE) · "
    "chưa có bề mặt nướu IOS đã ghép · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_CUSTOM_ABUTMENT_QC_PRESET",
    "CustomAbutmentQCPreset",
    "load_custom_abutment_qc_preset",
    "crop_gingival_mesh_roi",
    "evaluate_draft_custom_abutment_qc",
    "format_custom_abutment_qc_status",
]


@dataclass(frozen=True)
class CustomAbutmentQCPreset:
    """Validated chairside preset for Step 6 Custom Ti-Base / Hybrid Abutment QC."""

    schema_version: int
    preset_id: str
    preset_source: str
    thresholds: CustomAbutmentThresholds
    nominal_gingival_cuff_height_mm: float
    default_indexing_geometry: str
    esthetic_zone_max_tooth_number: int
    gingival_roi_radial_padding_mm: float
    gingival_roi_axial_padding_mm: float
    disclaimer_vi: str
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True


def _is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _reject_non_finite_preset_constant(_token: str) -> Any:
    raise CustomAbutmentStepError("custom_abutment_qc_preset: NON_FINITE_JSON_CONSTANT")


def _reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise CustomAbutmentStepError("custom_abutment_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    min_value: float = 0.0,
    max_value: float,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: NUMERIC_OVERFLOW") from None
    if not math.isfinite(fv):
        raise CustomAbutmentStepError("custom_abutment_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and math.copysign(1.0, fv) < 0.0:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: NEGATIVE_ZERO_REJECTED")
    if fv > max_value:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < min_value:
            raise CustomAbutmentStepError("custom_abutment_qc_preset: PARAMETER_BELOW_MIN")
    else:
        if fv <= 0.0 or fv < min_value:
            raise CustomAbutmentStepError("custom_abutment_qc_preset: NON_POSITIVE_OR_BELOW_MIN")
    return _clean_zero(fv)


def _validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _MAX_DISCLAIMER_CHARS:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: DISCLAIMER_TOO_LONG")
    try:
        return _validate_clean_identifier(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PhiF06GuardError:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _is_macos_root_alias(path: Path) -> bool:
    return sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _assert_not_symlink_or_junction(cur: Path) -> None:
    if _is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise CustomAbutmentStepError("custom_abutment_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise CustomAbutmentStepError("custom_abutment_qc_preset: SYMLINK_PATH_REJECTED")
        lst = os.lstat(cur)
    except CustomAbutmentStepError:
        raise
    except OSError:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: UNREADABLE_PRESET_FILE") from None
    if stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: SYMLINK_PATH_REJECTED")


def _assert_no_symlink_chain(path: Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[Path] = None
        for part in path.parts:
            cur = Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _assert_not_symlink_or_junction(cur)
        try:
            anchored = Path.cwd() / path
        except OSError:
            raise CustomAbutmentStepError("custom_abutment_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _assert_not_symlink_or_junction(cur_abs)


def _read_regular_preset_text(path: Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _assert_no_symlink_chain(path)
    try:
        lst = os.lstat(path)
    except OSError:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not stat.S_ISREG(lst.st_mode)
    ):
        raise CustomAbutmentStepError("custom_abutment_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _MAX_PRESET_BYTES:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = os.lstat(resolved)
    except OSError:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not stat.S_ISREG(rst.st_mode)
    ):
        raise CustomAbutmentStepError("custom_abutment_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _MAX_PRESET_BYTES:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_size > _MAX_PRESET_BYTES:
            raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_PRESET_BYTES:
                raise CustomAbutmentStepError("custom_abutment_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except CustomAbutmentStepError:
        raise
    except OSError:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_UTF8") from None


def load_custom_abutment_qc_preset(
    preset_path: Optional[Union[Path, str, os.PathLike]] = None,
) -> CustomAbutmentQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/custom_abutment_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_CUSTOM_ABUTMENT_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise CustomAbutmentStepError("custom_abutment_qc_preset: EMPTY_PRESET_PATH")
        path = Path(preset_path)
    elif isinstance(preset_path, os.PathLike):
        try:
            raw_fspath = os.fspath(preset_path)
        except (TypeError, ValueError):
            raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str or not raw_fspath or not raw_fspath.strip():
            raise CustomAbutmentStepError("custom_abutment_qc_preset: EMPTY_PRESET_PATH")
        path = Path(raw_fspath)
    else:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_PRESET_PATH")

    text = _read_regular_preset_text(path)
    try:
        raw = _JSON_LOADS(
            text,
            parse_constant=_reject_non_finite_preset_constant,
            object_pairs_hook=_reject_duplicate_preset_keys,
        )
    except CustomAbutmentStepError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError, TypeError):
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _PRESET_TOP_KEYS:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _is_valid_preset_token(preset_id):
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_PRESET_ID")
    preset_id = _guard_id(preset_id, "preset_id")

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _ALLOWED_PRESET_SOURCES:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise CustomAbutmentStepError("custom_abutment_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise CustomAbutmentStepError("custom_abutment_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise CustomAbutmentStepError("custom_abutment_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise CustomAbutmentStepError("custom_abutment_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _PRESET_ASSUMPTIONS_KEYS:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    nom_cuff = _preset_exact_float(
        assumptions["nominal_gingival_cuff_height_mm"],
        allow_zero=True,
        min_value=0.0,
        max_value=_MAX_DIM_MM,
    )
    def_idx_geom = assumptions["default_indexing_geometry"]
    if type(def_idx_geom) is not str or def_idx_geom not in _ALLOWED_ENGAGING_INDEXING:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_DEFAULT_INDEXING_GEOMETRY")
    est_max_tooth = assumptions["esthetic_zone_max_tooth_number"]
    if type(est_max_tooth) is not int or not (1 <= est_max_tooth <= 8):
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_ESTHETIC_ZONE_MAX_TOOTH")
    roi_rad_pad = _preset_exact_float(
        assumptions["gingival_roi_radial_padding_mm"],
        allow_zero=False,
        min_value=_MIN_ROI_RADIAL_PADDING_MM,
        max_value=_MAX_ROI_PADDING_MM,
    )
    roi_ax_pad = _preset_exact_float(
        assumptions["gingival_roi_axial_padding_mm"],
        allow_zero=False,
        min_value=0.0,
        max_value=_MAX_ROI_PADDING_MM,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THRESHOLDS_FIELDS:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_PARAMETERS_SECTION")

    max_sub = _preset_exact_float(
        params["max_subgingival_cement_depth_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    max_sup = _preset_exact_float(
        params["max_supragingival_margin_exposure_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    min_chim = _preset_exact_float(
        params["min_chimney_retention_height_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    max_flare = _preset_exact_float(
        params["max_emergence_flare_angle_deg"], allow_zero=True, max_value=_MAX_FLARE_THR_DEG
    )
    min_idx = _preset_exact_float(
        params["min_indexing_clearance_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    max_idx = _preset_exact_float(
        params["max_indexing_clearance_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    max_blanch = _preset_exact_float(
        params["max_soft_tissue_blanching_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )

    if max_idx < min_idx:
        raise CustomAbutmentStepError("custom_abutment_qc_preset: MAX_INDEXING_LESS_THAN_MIN")

    try:
        thresholds = _CustomAbutmentThresholds(
            max_subgingival_cement_depth_mm=max_sub,
            max_supragingival_margin_exposure_mm=max_sup,
            min_chimney_retention_height_mm=min_chim,
            max_emergence_flare_angle_deg=max_flare,
            min_indexing_clearance_mm=min_idx,
            max_indexing_clearance_mm=max_idx,
            max_soft_tissue_blanching_mm=max_blanch,
        )
    except (_CustomAbutmentError, ValueError, TypeError):
        raise CustomAbutmentStepError("custom_abutment_qc_preset: INVALID_THRESHOLDS") from None

    return CustomAbutmentQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        nominal_gingival_cuff_height_mm=nom_cuff,
        default_indexing_geometry=def_idx_geom,
        esthetic_zone_max_tooth_number=est_max_tooth,
        gingival_roi_radial_padding_mm=roi_rad_pad,
        gingival_roi_axial_padding_mm=roi_ax_pad,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _coerce_adapter_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise CustomAbutmentStepError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise CustomAbutmentStepError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise CustomAbutmentStepError(f"{label}: INVALID_NUMERIC_VALUE") from None
    if not math.isfinite(fv):
        raise CustomAbutmentStepError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _coerce_adapter_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce a duck-typed 3-vector (tuple, list, or 1D non-bool ndarray) into plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif callable(getattr(value, "tolist", None)) and getattr(value, "ndim", None) == 1:
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        if shape != (3,) or str(dtype) == "bool":
            raise CustomAbutmentStepError(f"{label}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise CustomAbutmentStepError(f"{label}: INVALID_VEC3")
    else:
        raise CustomAbutmentStepError(f"{label}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise CustomAbutmentStepError(f"{label}: INVALID_VEC3")
    out = (
        _coerce_adapter_float(raw_seq[0], f"{label}[0]"),
        _coerce_adapter_float(raw_seq[1], f"{label}[1]"),
        _coerce_adapter_float(raw_seq[2], f"{label}[2]"),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise CustomAbutmentStepError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _normalize_adapter_dir(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    raw_norm = math.hypot(vec[0], vec[1], vec[2])
    if not math.isfinite(raw_norm) or raw_norm <= _MIN_DIRECTION_NORM:
        raise CustomAbutmentStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return _safe_unit3(vec, label)


def _coerce_mesh_vertices(vertices: Any, label: str) -> np.ndarray:
    if vertices is None:
        raise CustomAbutmentStepError(f"{label}: MISSING_VERTICES")
    try:
        arr_raw = np.asarray(vertices)
    except (TypeError, ValueError):
        raise CustomAbutmentStepError(f"{label}: INVALID_VERTICES") from None
    if arr_raw.ndim != 2 or arr_raw.shape[1] != 3 or arr_raw.shape[0] < 3:
        raise CustomAbutmentStepError(f"{label}: INVALID_VERTICES_SHAPE")
    if arr_raw.dtype.kind not in ("i", "u", "f"):
        raise CustomAbutmentStepError(f"{label}: INVALID_VERTICES_DTYPE")
    arr = np.asarray(arr_raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise CustomAbutmentStepError(f"{label}: NON_FINITE_VERTICES")
    return arr


def _coerce_mesh_faces(faces: Any, n_verts: int, label: str) -> np.ndarray:
    if faces is None:
        raise CustomAbutmentStepError(f"{label}: MISSING_FACES")
    try:
        arr_raw = np.asarray(faces)
    except (TypeError, ValueError):
        raise CustomAbutmentStepError(f"{label}: INVALID_FACES") from None
    if arr_raw.ndim != 2 or arr_raw.shape[1] != 3 or arr_raw.shape[0] < 1:
        raise CustomAbutmentStepError(f"{label}: INVALID_FACES_SHAPE")
    if arr_raw.dtype.kind not in ("i", "u"):
        raise CustomAbutmentStepError(f"{label}: INVALID_FACES_DTYPE")
    arr = np.asarray(arr_raw, dtype=np.int64)
    if int(np.min(arr)) < 0 or int(np.max(arr)) >= n_verts:
        raise CustomAbutmentStepError(f"{label}: FACE_INDEX_OUT_OF_BOUNDS")
    return arr


def crop_gingival_mesh_roi(
    gingival_vertices_lps: Any,
    gingival_faces: Any,
    *,
    platform_center_lps: Sequence[float],
    axis_apical_to_coronal_lps: Sequence[float],
    platform_radius_mm: float,
    gingival_cuff_height_mm: float,
    radial_padding_mm: float = _MIN_ROI_RADIAL_PADDING_MM,
    axial_padding_mm: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy local cylindrical ROI crop around ``(platform_center_lps, axis_apical_to_coronal_lps)``.

    - Keeps a triangle ONLY when ALL 3 vertices fall inside the cylinder
      ``r_perp <= platform_radius_mm + radial_padding_mm`` and
      ``z_axial in [-axial_padding_mm, gingival_cuff_height_mm + axial_padding_mm]``.
    - Enforces ``radial_padding_mm >= 3.5`` mm so coverage gaps are never crop artifacts.
    - Compacts referenced vertices ONLY by integer index — ZERO welding, ZERO repair,
      and ZERO dropping of non-manifold or self-intersecting faces inside the ROI.
    - Fails closed with ``CustomAbutmentStepError`` if fewer than 1 face remains.
    """
    plat = _coerce_adapter_vec3(platform_center_lps, "platform_center_lps", max_abs=_MAX_COORD_MM)
    ax_raw = _coerce_adapter_vec3(axis_apical_to_coronal_lps, "axis_apical_to_coronal_lps", max_abs=None)
    ax_unit = _normalize_adapter_dir(ax_raw, "axis_apical_to_coronal_lps")

    p_rad = _coerce_adapter_float(platform_radius_mm, "platform_radius_mm")
    if not (0.0 < p_rad <= _MAX_DIM_MM):
        raise CustomAbutmentStepError("platform_radius_mm: OUT_OF_RANGE")
    cuff_h = _coerce_adapter_float(gingival_cuff_height_mm, "gingival_cuff_height_mm")
    if not (0.0 <= cuff_h <= _MAX_DIM_MM):
        raise CustomAbutmentStepError("gingival_cuff_height_mm: OUT_OF_RANGE")
    rad_pad = _coerce_adapter_float(radial_padding_mm, "radial_padding_mm")
    if not (_MIN_ROI_RADIAL_PADDING_MM <= rad_pad <= _MAX_ROI_PADDING_MM):
        raise CustomAbutmentStepError("radial_padding_mm: OUT_OF_RANGE")
    ax_pad = _coerce_adapter_float(axial_padding_mm, "axial_padding_mm")
    if not (0.0 < ax_pad <= _MAX_ROI_PADDING_MM):
        raise CustomAbutmentStepError("axial_padding_mm: OUT_OF_RANGE")

    v_arr = _coerce_mesh_vertices(gingival_vertices_lps, "gingival_vertices_lps")
    f_arr = _coerce_mesh_faces(gingival_faces, int(v_arr.shape[0]), "gingival_faces")

    u_hat, v_hat, w_arr = _build_frame(ax_unit)
    plat_arr = np.array(plat, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        rel = v_arr - plat_arr[None, :]
        z_v = rel @ w_arr
        r_v = np.hypot(rel @ u_hat, rel @ v_hat)
    if not (np.all(np.isfinite(z_v)) and np.all(np.isfinite(r_v))):
        raise CustomAbutmentStepError("gingival_roi: NON_FINITE_PROJECTION")

    r_limit = p_rad + rad_pad
    z_min = -ax_pad
    z_max = cuff_h + ax_pad
    vert_in = (r_v <= r_limit) & (z_v >= z_min) & (z_v <= z_max)
    face_in = vert_in[f_arr[:, 0]] & vert_in[f_arr[:, 1]] & vert_in[f_arr[:, 2]]
    if not bool(np.any(face_in)):
        raise CustomAbutmentStepError("gingival_roi: EMPTY_ROI_MESH")

    kept_faces_orig = f_arr[face_in]
    used_verts, inverse = np.unique(kept_faces_orig, return_inverse=True)
    roi_verts = np.ascontiguousarray(v_arr[used_verts], dtype=np.float64)
    roi_faces = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int64)
    return roi_verts, roi_faces


def evaluate_draft_custom_abutment_qc(
    *,
    platform_center_lps: Sequence[float],
    axis_apical_to_coronal_lps: Sequence[float],
    tibase_vertices_lps: Any,
    gingival_vertices_lps: Any,
    gingival_faces: Any,
    platform_diameter_mm: Optional[float] = None,
    screw_channel_enabled: bool = False,
    screw_channel_diameter_mm: Optional[float] = None,
    site_fdi: Optional[int] = None,
    fdi_confirmed: bool = False,
    manual_axis_origin: bool = False,
    preset_path: Optional[Union[Path, str, os.PathLike]] = None,
    case_tag: str = "step6_abutment_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate draft Custom Ti-Base / Hybrid Abutment QC for Step 6 ``ProstheticPanel._on_tibase``.

    Clinical honesty & safety invariants:
    - Gingival surface MUST be the registered IOS mesh (cropped to a local cylindrical ROI via
      pure NumPy keeping faces only if all 3 vertices lie inside, with zero repair or welding).
    - ``margin_curve_lps`` is ALWAYS ``()`` in this slice (analytic cuff at ``r=platform_radius``
      and ``z=preset.nominal_gingival_cuff_height_mm``).
    - Unconfirmed FDI (``fdi_confirmed=False`` or ``site_fdi is None``) ALWAYS forces
      ``is_esthetic_zone=True`` (stricter supragingival exposure rule).
    - Engaging ``indexing_geometry=preset.default_indexing_geometry`` (never ``"non_engaging"``)
      with ``indexing_radial_clearance_mm=None`` (never fabricated -> ``INDEXING_CLEARANCE_UNVERIFIED``).
    - Never mutates ``review_graph`` and fails closed with zero-echo errors.
    """
    if type(fdi_confirmed) is not bool:
        raise CustomAbutmentStepError("fdi_confirmed: INVALID_BOOL_FIELD")
    if type(manual_axis_origin) is not bool:
        raise CustomAbutmentStepError("manual_axis_origin: INVALID_BOOL_FIELD")
    if type(screw_channel_enabled) is not bool:
        raise CustomAbutmentStepError("screw_channel_enabled: INVALID_BOOL_FIELD")

    if fdi_confirmed:
        if type(site_fdi) is not int or site_fdi not in _VALID_PERMANENT_FDI:
            raise CustomAbutmentStepError("site_fdi: INVALID_PERMANENT_FDI")
    elif site_fdi is not None:
        if type(site_fdi) is not int or site_fdi not in _VALID_PERMANENT_FDI:
            raise CustomAbutmentStepError("site_fdi: INVALID_PERMANENT_FDI")

    preset = load_custom_abutment_qc_preset(preset_path)
    idx_geom = preset.default_indexing_geometry
    if idx_geom == "non_engaging" or idx_geom not in _ALLOWED_ENGAGING_INDEXING:
        raise CustomAbutmentStepError("custom_abutment_qc: NON_ENGAGING_FORBIDDEN")
    assert idx_geom != "non_engaging"

    plat = _coerce_adapter_vec3(platform_center_lps, "platform_center_lps", max_abs=_MAX_COORD_MM)
    ax_raw = _coerce_adapter_vec3(axis_apical_to_coronal_lps, "axis_apical_to_coronal_lps", max_abs=None)
    ax_unit = _normalize_adapter_dir(ax_raw, "axis_apical_to_coronal_lps")

    tv_arr = _coerce_mesh_vertices(tibase_vertices_lps, "tibase_vertices_lps")
    u_hat, v_hat, w_arr = _build_frame(ax_unit)
    plat_arr = np.array(plat, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        rel_tv = tv_arr - plat_arr[None, :]
        z_tv = rel_tv @ w_arr
        r_tv = np.hypot(rel_tv @ u_hat, rel_tv @ v_hat)
    if not (np.all(np.isfinite(z_tv)) and np.all(np.isfinite(r_tv))):
        raise CustomAbutmentStepError("tibase_vertices_lps: NON_FINITE_PROJECTION")

    z_min_tv = float(np.min(z_tv))
    z_max_tv = float(np.max(z_tv))
    z_span_tv = max(z_max_tv - z_min_tv, 1e-6)
    chimney_height_mm = _clean_zero(z_max_tv - max(0.0, z_min_tv))
    if not (0.0 < chimney_height_mm <= _MAX_DIM_MM):
        raise CustomAbutmentStepError("chimney_height_mm: OUT_OF_RANGE")

    if platform_diameter_mm is not None:
        p_diam = _coerce_adapter_float(platform_diameter_mm, "platform_diameter_mm")
        if not (0.0 < p_diam <= 2.0 * _MAX_DIM_MM):
            raise CustomAbutmentStepError("platform_diameter_mm: OUT_OF_RANGE")
        platform_radius_mm = _clean_zero(0.5 * p_diam)
    else:
        base_band = z_tv <= (z_min_tv + max(0.25, 0.15 * z_span_tv))
        base_r = float(np.max(r_tv[base_band])) if bool(np.any(base_band)) else float(np.max(r_tv))
        if base_r <= 0.0:
            base_r = float(np.max(r_tv))
        platform_radius_mm = _clean_zero(base_r)
    if not (0.0 < platform_radius_mm <= _MAX_DIM_MM):
        raise CustomAbutmentStepError("platform_radius_mm: OUT_OF_RANGE")

    chimney_radius_mm: float
    if screw_channel_enabled and screw_channel_diameter_mm is not None:
        ch_d = _coerce_adapter_float(screw_channel_diameter_mm, "screw_channel_diameter_mm")
        if ch_d > 0.0:
            chimney_radius_mm = _clean_zero(0.5 * ch_d)
        else:
            top_band = z_tv >= (z_max_tv - max(0.25, 0.15 * z_span_tv))
            chimney_radius_mm = _clean_zero(
                float(np.max(r_tv[top_band])) if bool(np.any(top_band)) else float(np.max(r_tv))
            )
    else:
        top_band = z_tv >= (z_max_tv - max(0.25, 0.15 * z_span_tv))
        chimney_radius_mm = _clean_zero(
            float(np.max(r_tv[top_band])) if bool(np.any(top_band)) else float(np.max(r_tv))
        )
    if not (0.0 < chimney_radius_mm <= _MAX_DIM_MM):
        raise CustomAbutmentStepError("chimney_radius_mm: OUT_OF_RANGE")

    # 198-3: Unconfirmed FDI ALWAYS forces is_esthetic_zone=True (stricter check).
    if fdi_confirmed and site_fdi is not None:
        is_esthetic_zone = (site_fdi % 10) <= preset.esthetic_zone_max_tooth_number
        site_id = f"FDI-{site_fdi}"
        case_id = f"STEP6-FDI-{site_fdi}"
    else:
        is_esthetic_zone = True
        site_id = f"FDI-{site_fdi}" if site_fdi is not None else "SITE-UNCONFIRMED"
        case_id = f"STEP6-FDI-{site_fdi}" if site_fdi is not None else "STEP6-ABUTMENT-UNCONFIRMED"

    roi_verts, roi_faces = crop_gingival_mesh_roi(
        gingival_vertices_lps,
        gingival_faces,
        platform_center_lps=plat,
        axis_apical_to_coronal_lps=ax_unit,
        platform_radius_mm=platform_radius_mm,
        gingival_cuff_height_mm=preset.nominal_gingival_cuff_height_mm,
        radial_padding_mm=preset.gingival_roi_radial_padding_mm,
        axial_padding_mm=preset.gingival_roi_axial_padding_mm,
    )

    # X-2: Exact plain Python float 3-tuples; 198-2: margin_curve_lps=() ALWAYS;
    # 198-4: indexing_radial_clearance_mm=None ALWAYS.
    plat_exact = tuple(float(x) for x in plat)
    axis_exact = tuple(float(x) for x in ax_unit)
    try:
        spec = _CustomAbutmentSpec(
            site_id=site_id,
            platform_center_lps=plat_exact,
            axis_apical_to_coronal_lps=axis_exact,
            platform_radius_mm=float(platform_radius_mm),
            gingival_cuff_height_mm=float(preset.nominal_gingival_cuff_height_mm),
            chimney_height_mm=float(chimney_height_mm),
            chimney_radius_mm=float(chimney_radius_mm),
            indexing_geometry=idx_geom,
            indexing_radial_clearance_mm=None,
            margin_curve_lps=(),
        )
        qc = _EVALUATE_CUSTOM_ABUTMENT_QC(
            spec,
            roi_verts,
            roi_faces,
            thresholds=preset.thresholds,
            is_esthetic_zone=is_esthetic_zone,
            case_id=case_id,
        )
    except (_CustomAbutmentError, ValueError, TypeError):
        raise CustomAbutmentStepError("custom_abutment_qc: EVALUATION_FAILED") from None

    diag = _CUSTOM_ABUTMENT_DIAGNOSTICS((qc,), case_tag=case_tag, review_graph=review_graph)
    return {
        "qc": qc,
        "diagnostics": diag,
        "site_fdi": site_fdi,
        "fdi_confirmed": fdi_confirmed,
        "is_esthetic_zone": is_esthetic_zone,
        "manual_axis_origin": manual_axis_origin,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "nominal_gingival_cuff_height_mm": preset.nominal_gingival_cuff_height_mm,
        "indexing_geometry": idx_geom,
        "indexing_radial_clearance_mm": None,
        "used_explicit_margin_curve": False,
        "roi_face_count": int(roi_faces.shape[0]),
        "roi_vertex_count": int(roi_verts.shape[0]),
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_custom_abutment_qc_status(
    bundle: Optional[Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for Step 6 Custom Ti-Base Abutment QC.

    - Zero forward slashes and zero F06 banned tokens (validated against ``ivn.phi_f06_guard``).
    - Discloses unmeasured anti-rotation indexing clearance (``None``), nominal gingival cuff
      height without explicit margin curve, illustrative CAD Ti-base dimensions, unconfirmed FDI,
      and manual-axis platform origin when applicable.
    - Fails closed to a static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` line on any error.
    """
    if error_code == "MISSING_REGISTERED_IOS":
        return _MISSING_IOS_ABUTMENT_QC_STATUS
    if bundle is None or error_code is not None or not isinstance(bundle, Mapping):
        return _UNKNOWN_ABUTMENT_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    cuff_h = bundle.get("nominal_gingival_cuff_height_mm")
    fdi_confirmed = bundle.get("fdi_confirmed")
    manual_axis_origin = bundle.get("manual_axis_origin")
    is_esthetic_zone = bundle.get("is_esthetic_zone")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _ALLOWED_PRESET_SOURCES
        or type(cuff_h) is not float
        or not math.isfinite(cuff_h)
        or cuff_h < 0.0
        or type(fdi_confirmed) is not bool
        or type(manual_axis_origin) is not bool
        or type(is_esthetic_zone) is not bool
    ):
        return _UNKNOWN_ABUTMENT_QC_STATUS

    try:
        _validate_preset_disclaimer(disclaimer_vi)
    except CustomAbutmentStepError:
        return _UNKNOWN_ABUTMENT_QC_STATUS

    status = diag.get("status")
    if type(status) is not str or status not in ("PASS", "FAIL", "UNKNOWN"):
        return _UNKNOWN_ABUTMENT_QC_STATUS

    reasons = diag.get("blocking_reasons")
    if not isinstance(reasons, (list, tuple)) or any(
        type(r) is not str or r not in _ALLOWED_REASONS for r in reasons
    ):
        return _UNKNOWN_ABUTMENT_QC_STATUS

    sites = diag.get("sites")
    if not isinstance(sites, list) or len(sites) != 1 or type(sites[0]) is not dict:
        return _UNKNOWN_ABUTMENT_QC_STATUS
    site_row = sites[0]

    chim_h = site_row.get("chimney_height_mm")
    flare = site_row.get("max_emergence_flare_angle_deg")
    cov = site_row.get("margin_coverage_fraction")
    sub_d = site_row.get("max_subgingival_cement_depth_mm")
    sup_e = site_row.get("max_supragingival_margin_exposure_mm")
    blanch = site_row.get("max_soft_tissue_blanching_mm")

    for req_val in (chim_h, flare, cov):
        if type(req_val) is not float or not math.isfinite(req_val):
            return _UNKNOWN_ABUTMENT_QC_STATUS
    for opt_val in (sub_d, sup_e, blanch):
        if opt_val is not None and (type(opt_val) is not float or not math.isfinite(opt_val)):
            return _UNKNOWN_ABUTMENT_QC_STATUS

    fdi_suffix = "" if fdi_confirmed else " · FDI chưa xác nhận"
    axis_suffix = " · tâm platform theo trục chọn tay" if manual_axis_origin else ""
    line1 = (
        f"QC trụ phục hình Ti-base: {status} · ESTIMATED · draft_ai · "
        f"nguồn {preset_source} · cần bác sĩ xác nhận{fdi_suffix}{axis_suffix}"
    )

    sub_txt = f"{sub_d:.2f} mm" if sub_d is not None else "chưa đo"
    sup_txt = f"{sup_e:.2f} mm" if sup_e is not None else "chưa đo"
    blanch_txt = f"{blanch:.2f} mm" if blanch is not None else "chưa đo"
    zone_txt = "vùng thẩm mỹ" if is_esthetic_zone else "vùng răng sau"
    reasons_suffix = f" · Lý do: {', '.join(reasons)}" if reasons else ""
    line2 = (
        f"Sâu xi măng dưới nướu: {sub_txt} · Lộ bờ trên nướu: {sup_txt} · "
        f"Ống khói: {chim_h:.2f} mm · Góc loe: {flare:.1f} độ · "
        f"Chèn mô mềm: {blanch_txt} · Phủ nướu: {100.0 * cov:.1f}% ({zone_txt}){reasons_suffix}"
    )

    disclosures: List[str] = [
        "khe chống xoay chưa đo",
        f"cổ nướu danh định {cuff_h:.1f} mm (không dùng đường viền khép kín)",
        "kích thước Ti-base minh họa",
    ]
    if not fdi_confirmed:
        disclosures.append("vùng thẩm mỹ bật mặc định do FDI chưa xác nhận")
    if manual_axis_origin:
        disclosures.append("tâm platform theo trục chọn tay")
    line3 = "Giả định chưa đo: " + ", ".join(disclosures) + " — cần bác sĩ xác nhận."
    return "\n".join((line1, line2, line3))

