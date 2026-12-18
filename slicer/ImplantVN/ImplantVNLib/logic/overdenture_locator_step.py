"""V2-148 (BSP-M7-13): Chairside 3D Slicer pure-Python logic wrapper for removable
implant-supported overdenture Locator / stud attachment divergence, insertion-path
tolerance & prosthetic housing-space QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``approval="not_approved"``, ``phi_free=True``,
  and ``not_for_clinical_use=True``.
- NEVER mutates ``ReviewGraph`` (rejects non-``ReviewGraph`` objects and verifies exact
  read-only containers).
- Binds canonical zero-echo guards from ``ivn.phi_f06_guard`` (zero duplicated regexes),
  ``json.dumps``, ``unicodedata.normalize``, and dataclass schemas at module load, and
  independently recomputes every geometric invariant from raw validated ``__dict__``
  snapshots (immune to monkeypatching of ``OverdentureLocatorQC.validate``,
  ``ivn.phi_f06_guard``, or ``json.dumps``).
- Enforces NFC/NFD/NFKC duplicate rejection for both per-case ``site_id``s and
  cross-case ``case_id``s.
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata as _unicodedata_mod

from ivn.overdenture_locator_qc import (
    LocatorAttachmentMeasurement as _MEAS_CLS,
    LocatorAttachmentSpec as _ATT_CLS,
    OVERDENTURE_ALLOWED_ATTACHMENT_KINDS as _ALLOWED_KINDS,
    OVERDENTURE_ALLOWED_SIDES as _ALLOWED_SIDES,
    OVERDENTURE_INSERTION_PATH_MODES as _ALLOWED_PATH_MODES,
    OVERDENTURE_LOCATOR_FAILURE_REASONS as _CANONICAL_REASONS,
    OVERDENTURE_LOCATOR_FAILURE_REASON_SET as _ALLOWED_REASONS,
    OverdentureArchFrameSpec as _ARCH_FRAME_CLS,
    OverdentureLocatorError as _CORE_ERROR_CLS,
    OverdentureLocatorQC as _QC_CLS,
    OverdentureLocatorThresholds as _THR_CLS,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph as _REVIEW_GRAPH_CLS, _AuditLogList as _AUDIT_LOG_LIST_CLS

__all__ = [
    "OverdentureLocatorStepError",
    "overdenture_locator_diagnostics",
]

# Private module-load bindings immune to post-import attribute monkeypatching.
_JSON_DUMPS = _json_mod.dumps
_UNICODEDATA_NORM = _unicodedata_mod.normalize
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_ATAN2 = _math_mod.atan2
_DEGREES = _math_mod.degrees
_FSUM = _math_mod.fsum
_PI = _math_mod.pi

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict

_ALLOWED_REASON_SET: FrozenSet[str] = frozenset(_ALLOWED_REASONS)
_CANONICAL_REASON_ORDER: Tuple[str, ...] = tuple(_CANONICAL_REASONS)
_ALLOWED_SIDE_SET: FrozenSet[str] = frozenset(_ALLOWED_SIDES)
_ALLOWED_KIND_SET: FrozenSet[str] = frozenset(_ALLOWED_KINDS)
_ALLOWED_MODE_SET: FrozenSet[str] = frozenset(_ALLOWED_PATH_MODES)

_ATT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ATT_CLS))
_FRAME_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ARCH_FRAME_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_MEAS_CLS))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))

_MAX_CASES: int = 64
_MAX_ATTACHMENTS: int = 64
_MAX_COORD_MM: float = 1.0e100
_MAX_DIM_MM: float = 1.0e6
_UNIT_NORM_TOL: float = 1e-9
_ORTHO_DOT_TOL: float = 1e-9
_HEMISPHERE_COS_TOL: float = 1e-12
_HINGE_HORIZ_MIN_MM: float = 1e-12
_KKT_DUAL_TOL: float = 1e-9
_ANGLE_TIE_TOL_RAD: float = 1e-12
_BOUNDARY_REL_EPS: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-11


class OverdentureLocatorStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside overdenture Locator diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _canon_key(text: str) -> str:
    return _UNICODEDATA_NORM("NFKC", text)


def _guard_id(value: object, field_name: str) -> str:
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorStepError(str(exc)) from None


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not _ISFINITE(value):
        raise OverdentureLocatorStepError(f"{label}: INVALID_FLOAT")
    return _clean_zero(value)


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise OverdentureLocatorStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise OverdentureLocatorStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise OverdentureLocatorStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]"),
        _req_float(value[1], f"{label}[1]"),
        _req_float(value[2], f"{label}[2]"),
    )


def _req_coord_vec3(value: object, label: str) -> Tuple[float, float, float]:
    vec = _req_vec3(value, label)
    if max(abs(vec[0]), abs(vec[1]), abs(vec[2])) > _MAX_COORD_MM:
        raise OverdentureLocatorStepError(f"{label}: COORD_OUT_OF_RANGE")
    return vec


def _req_unit_vec3(value: object, label: str) -> Tuple[float, float, float]:
    vec = _req_vec3(value, label)
    nrm = _HYPOT(vec[0], vec[1], vec[2])
    if not _ISFINITE(nrm) or abs(nrm - 1.0) > _UNIT_NORM_TOL:
        raise OverdentureLocatorStepError(f"{label}: NOT_UNIT_VECTOR")
    return vec


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale == 0.0:
        raise OverdentureLocatorStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    if not (_ISFINITE(sx) and _ISFINITE(sy) and _ISFINITE(sz)):
        raise OverdentureLocatorStepError(f"{label}: DIRECTION_OVERFLOW")
    norm = _HYPOT(sx, sy, sz)
    if not _ISFINITE(norm) or norm == 0.0:
        raise OverdentureLocatorStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = _clean_zero(sx / norm), _clean_zero(sy / norm), _clean_zero(sz / norm)
    if not (_ISFINITE(ux) and _ISFINITE(uy) and _ISFINITE(uz)):
        raise OverdentureLocatorStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not _ISFINITE(val):
        raise OverdentureLocatorStepError("geometry: DOT_NONFINITE")
    return val


def _cross3(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    if not (_ISFINITE(cx) and _ISFINITE(cy) and _ISFINITE(cz)):
        raise OverdentureLocatorStepError("geometry: CROSS_NONFINITE")
    return (_clean_zero(cx), _clean_zero(cy), _clean_zero(cz))


def _sub3(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    if not (_ISFINITE(dx) and _ISFINITE(dy) and _ISFINITE(dz)):
        raise OverdentureLocatorStepError("geometry: DIFF_NONFINITE")
    return (_clean_zero(dx), _clean_zero(dy), _clean_zero(dz))


def _angle_rad(u: Tuple[float, float, float], v: Tuple[float, float, float]) -> float:
    dm = _HYPOT(u[0] - v[0], u[1] - v[1], u[2] - v[2])
    dp = _HYPOT(u[0] + v[0], u[1] + v[1], u[2] + v[2])
    if not (_ISFINITE(dm) and _ISFINITE(dp)) or (dm == 0.0 and dp == 0.0):
        raise OverdentureLocatorStepError("angle: DEGENERATE_OR_NONFINITE")
    ang = 2.0 * _ATAN2(dm, dp)
    if not _ISFINITE(ang):
        raise OverdentureLocatorStepError("angle: NONFINITE")
    return _clean_zero(ang)


def _refine_triplet(
    ua: Tuple[float, float, float],
    ub: Tuple[float, float, float],
    uc: Tuple[float, float, float],
    c_init: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    c_cur = c_init
    for _ in range(3):
        da = _sub3(ua, c_cur)
        db = _sub3(ub, c_cur)
        dc = _sub3(uc, c_cur)
        la = _HYPOT(da[0], da[1], da[2])
        lb = _HYPOT(db[0], db[1], db[2])
        lc = _HYPOT(dc[0], dc[1], dc[2])
        if not (_ISFINITE(la) and _ISFINITE(lb) and _ISFINITE(lc)) or la == 0.0 or lb == 0.0 or lc == 0.0:
            break
        r1 = lb - la
        r2 = lc - la
        err0 = max(abs(r1), abs(r2))
        if not _ISFINITE(err0) or err0 <= 1e-16:
            break
        da_dot_c = _dot3(da, c_cur)
        t1_raw = (
            da[0] - da_dot_c * c_cur[0],
            da[1] - da_dot_c * c_cur[1],
            da[2] - da_dot_c * c_cur[2],
        )
        if _HYPOT(t1_raw[0], t1_raw[1], t1_raw[2]) == 0.0:
            break
        t1 = _safe_unit3(t1_raw, "t1")
        t2 = _safe_unit3(_cross3(c_cur, t1), "t2")
        wa = (da[0] / la, da[1] / la, da[2] / la)
        wb = (db[0] / lb, db[1] / lb, db[2] / lb)
        wc = (dc[0] / lc, dc[1] / lc, dc[2] / lc)
        g1 = _sub3(wb, wa)
        g2 = _sub3(wc, wa)
        j11, j12 = _dot3(g1, t1), _dot3(g1, t2)
        j21, j22 = _dot3(g2, t1), _dot3(g2, t2)
        jdet = j11 * j22 - j12 * j21
        if not _ISFINITE(jdet) or abs(jdet) <= 1e-14:
            break
        a1 = (j22 * r1 - j12 * r2) / jdet
        a2 = (-j21 * r1 + j11 * r2) / jdet
        if not (_ISFINITE(a1) and _ISFINITE(a2)):
            break
        c_try_raw = (
            c_cur[0] + a1 * t1[0] + a2 * t2[0],
            c_cur[1] + a1 * t1[1] + a2 * t2[1],
            c_cur[2] + a1 * t1[2] + a2 * t2[2],
        )
        if _HYPOT(c_try_raw[0], c_try_raw[1], c_try_raw[2]) == 0.0:
            break
        c_try = _safe_unit3(c_try_raw, "c_try")
        if _dot3(c_try, c_cur) <= 0.0:
            break
        la_n = _HYPOT(*_sub3(ua, c_try))
        lb_n = _HYPOT(*_sub3(ub, c_try))
        lc_n = _HYPOT(*_sub3(uc, c_try))
        err_n = max(abs(lb_n - la_n), abs(lc_n - la_n))
        if _ISFINITE(err_n) and err_n < err0:
            c_cur = c_try
        else:
            break
    return c_cur


def _independent_minimax_axis(
    units: List[Tuple[float, float, float]],
) -> Tuple[Tuple[float, float, float], float]:
    n_vec = len(units)
    if n_vec < 1:
        raise OverdentureLocatorStepError("minimax: EMPTY")
    if n_vec == 1:
        return units[0], 0.0
    if all(_angle_rad(units[i], units[0]) == 0.0 for i in range(1, n_vec)):
        return units[0], 0.0

    candidates: List[Tuple[Tuple[float, float, float], Tuple[int, ...]]] = []
    for i in range(n_vec):
        ui = units[i]
        for j in range(i + 1, n_vec):
            uj = units[j]
            s = (ui[0] + uj[0], ui[1] + uj[1], ui[2] + uj[2])
            ns = _HYPOT(s[0], s[1], s[2])
            if _ISFINITE(ns) and ns > _HEMISPHERE_COS_TOL:
                candidates.append((_safe_unit3(s, "pair"), (i, j)))

    if n_vec >= 3:
        for i in range(n_vec):
            ua = units[i]
            for j in range(i + 1, n_vec):
                ub = units[j]
                dab = _sub3(ub, ua)
                for k in range(j + 1, n_vec):
                    uc = units[k]
                    dac = _sub3(uc, ua)
                    n_raw = _cross3(dab, dac)
                    if max(abs(n_raw[0]), abs(n_raw[1]), abs(n_raw[2])) == 0.0:
                        continue
                    c_cand = _safe_unit3(n_raw, "triplet")
                    s_dot = _dot3(c_cand, ua) + _dot3(c_cand, ub) + _dot3(c_cand, uc)
                    if not _ISFINITE(s_dot) or abs(s_dot) <= 3.0 * _HEMISPHERE_COS_TOL:
                        continue
                    if s_dot < 0.0:
                        c_cand = (_clean_zero(-c_cand[0]), _clean_zero(-c_cand[1]), _clean_zero(-c_cand[2]))
                    if (
                        _dot3(c_cand, ua) <= _HEMISPHERE_COS_TOL
                        or _dot3(c_cand, ub) <= _HEMISPHERE_COS_TOL
                        or _dot3(c_cand, uc) <= _HEMISPHERE_COS_TOL
                    ):
                        continue
                    candidates.append((_refine_triplet(ua, ub, uc, c_cand), (i, j, k)))

    if not candidates:
        raise OverdentureLocatorStepError("minimax: NO_OPEN_HEMISPHERE_PATH")

    best_axis: Optional[Tuple[float, float, float]] = None
    best_alpha = _math_mod.inf
    best_sup: Tuple[int, ...] = ()

    for c_cand, sup in candidates:
        if any((not _ISFINITE(d)) or d <= _HEMISPHERE_COS_TOL for d in (_dot3(c_cand, u) for u in units)):
            continue
        angles = [_angle_rad(u, c_cand) for u in units]
        max_ang = max(angles)
        if not _ISFINITE(max_ang) or max_ang >= 0.5 * _PI - _HEMISPHERE_COS_TOL:
            continue
        if best_axis is not None:
            tie_tol = min(_ANGLE_TIE_TOL_RAD, max(4e-16, 1e-6 * min(max_ang, best_alpha)))
            if max_ang > best_alpha + tie_tol:
                continue
            if abs(max_ang - best_alpha) <= tie_tol and len(sup) >= len(best_sup):
                continue
        kkt_tol = min(1e-9, max(1e-15, 1e-6 * max_ang))
        if any(angles[s_idx] < max_ang - kkt_tol for s_idx in sup):
            continue
        if len(sup) == 2:
            if 0.5 * _angle_rad(units[sup[0]], units[sup[1]]) < max_ang - kkt_tol:
                continue
        elif len(sup) == 3:
            w_list: List[Tuple[float, float, float]] = []
            w_ok = True
            for s_idx in sup:
                ds = _sub3(units[s_idx], c_cand)
                ds_dot = _dot3(ds, c_cand)
                ws_raw = (
                    ds[0] - ds_dot * c_cand[0],
                    ds[1] - ds_dot * c_cand[1],
                    ds[2] - ds_dot * c_cand[2],
                )
                if _HYPOT(ws_raw[0], ws_raw[1], ws_raw[2]) == 0.0:
                    w_ok = False
                    break
                w_list.append(_safe_unit3(ws_raw, "kkt"))
            if not w_ok:
                continue
            sa = _dot3(_cross3(w_list[1], w_list[2]), c_cand)
            sb = _dot3(_cross3(w_list[2], w_list[0]), c_cand)
            sc = _dot3(_cross3(w_list[0], w_list[1]), c_cand)
            tot = sa + sb + sc
            if not (_ISFINITE(sa) and _ISFINITE(sb) and _ISFINITE(sc) and _ISFINITE(tot)):
                continue
            if abs(tot) <= 1e-12 or min(sa / tot, sb / tot, sc / tot) < -_KKT_DUAL_TOL:
                continue
        best_axis = c_cand
        best_alpha = max_ang
        best_sup = sup

    if best_axis is None or not _ISFINITE(best_alpha) or best_alpha >= 0.5 * _PI:
        raise OverdentureLocatorStepError("minimax: NO_OPEN_HEMISPHERE_PATH")

    best_unit = _safe_unit3(best_axis, "common_insertion_axis_lps")
    exact_max = max(_angle_rad(u, best_unit) for u in units)
    if not (_ISFINITE(exact_max) and 0.0 <= exact_max < 0.5 * _PI):
        raise OverdentureLocatorStepError("minimax: NO_OPEN_HEMISPHERE_PATH")
    return best_unit, _clean_zero(exact_max)


def _reach_bl(stack_h: float, hous_r: float, cos_t: float, sin_t: float) -> float:
    """Independent worst-case horizontal housing reach (Wave20 P1-2; mirrors core support function)."""
    diag = _HYPOT(stack_h, hous_r)
    if sin_t * diag >= stack_h:
        return diag
    return stack_h * sin_t + hous_r * abs(cos_t)


def _independent_recompute(
    atts_clean: List[Dict[str, Any]],
    af_clean: Dict[str, Any],
    th_clean: Dict[str, Any],
    pref_unit: Optional[Tuple[float, float, float]],
) -> Dict[str, Any]:
    """Independent full analytical recomputation immune to monkeypatching of core module."""
    origin: Tuple[float, float, float] = af_clean["origin_lps"]
    e_ant: Tuple[float, float, float] = af_clean["anterior_dir_lps"]
    e_occ: Tuple[float, float, float] = af_clean["occlusal_normal_lps"]
    e_lat = _safe_unit3(_cross3(e_occ, e_ant), "lateral_dir_lps")
    opp_offset: float = af_clean["opposing_occlusal_plane_offset_mm"]
    flange_hw: float = af_clean["available_flange_half_width_mm"]

    n_att = len(atts_clean)
    min_cnt: int = th_clean["min_attachment_count"]

    if n_att == 0:
        reasons_empty: List[str] = ["INSUFFICIENT_ATTACHMENTS"]
        if min_cnt >= 2:
            reasons_empty.append("MISSING_BILATERAL_RETENTION")
        ip_mode = "preferred_axis" if pref_unit is not None else "unavailable"
        return {
            "per_attachment": [],
            "n_attachments": 0,
            "n_pairs": 0,
            "has_bilateral_retention": False,
            "insertion_path_mode": ip_mode,
            "common_insertion_axis_lps": pref_unit,
            "max_individual_divergence_deg": None,
            "max_pairwise_divergence_deg": None,
            "min_pairwise_span_mm": None,
            "max_pairwise_span_mm": None,
            "hinge_line_tilt_deg": None,
            "platform_height_step_mm": None,
            "min_acrylic_overhead_clearance_mm": None,
            "min_housing_flange_wall_mm": None,
            "failure_reasons": tuple(reasons_empty),
            "passed": False,
            "status": "FAIL",
        }

    units: List[Tuple[float, float, float]] = [ad["axis_apical_to_coronal_lps"] for ad in atts_clean]
    platforms: List[Tuple[float, float, float]] = [ad["platform_lps"] for ad in atts_clean]

    if pref_unit is not None:
        common_axis = pref_unit
        ip_mode = "preferred_axis"
    else:
        common_axis, _alpha = _independent_minimax_axis(units)
        ip_mode = "minimax_spherical_cap"

    per_exp: List[Dict[str, Any]] = []
    heights: List[float] = []
    left_rel: List[Tuple[float, float, float]] = []
    right_rel: List[Tuple[float, float, float]] = []
    max_ind_div = 0.0
    min_overhead = _math_mod.inf
    min_flange = _math_mod.inf

    for ad, plat, ax in zip(atts_clean, platforms, units):
        div_deg = _clean_zero(_DEGREES(_angle_rad(ax, common_axis)))
        rel = _sub3(plat, origin)
        plat_h = _clean_zero(_dot3(rel, e_occ))
        heights.append(plat_h)
        stack_h = _clean_zero(ad["cuff_height_mm"] + ad["housing_height_mm"])
        # Wave20 P1-2: independent tilt-aware housing rim overhead & conservative flange wall (mirrors core).
        hous_r = ad["housing_outer_radius_mm"]
        cos_t = _dot3(ax, e_occ)
        sin_t = _HYPOT(*_cross3(ax, e_occ))
        overhead = _clean_zero(opp_offset - (plat_h + max(0.0, stack_h * cos_t) + hous_r * sin_t))
        flange_w = _clean_zero(flange_hw - _reach_bl(stack_h, hous_r, cos_t, sin_t))
        per_exp.append(
            {
                "site_id": ad["site_id"],
                "side": ad["side"],
                "attachment_kind": ad["attachment_kind"],
                "individual_divergence_deg": div_deg,
                "platform_occlusal_height_mm": plat_h,
                "total_stack_height_mm": stack_h,
                "acrylic_overhead_clearance_mm": overhead,
                "housing_flange_wall_mm": flange_w,
            }
        )
        if div_deg > max_ind_div:
            max_ind_div = div_deg
        if overhead < min_overhead:
            min_overhead = overhead
        if flange_w < min_flange:
            min_flange = flange_w
        if ad["side"] == "left":
            left_rel.append(rel)
        elif ad["side"] == "right":
            right_rel.append(rel)

    has_bilat = (len(left_rel) > 0) and (len(right_rel) > 0)
    plat_step = _clean_zero(max(heights) - min(heights))
    n_pairs = (n_att * (n_att - 1)) // 2

    max_pair_div: Optional[float]
    min_pair_span: Optional[float]
    max_pair_span: Optional[float]
    if n_att >= 2:
        mpd = 0.0
        min_sp = _math_mod.inf
        max_sp = 0.0
        for i in range(n_att):
            for j in range(i + 1, n_att):
                p_div = _clean_zero(_DEGREES(_angle_rad(units[i], units[j])))
                diff_ij = _sub3(platforms[j], platforms[i])
                sp_ij = _HYPOT(diff_ij[0], diff_ij[1], diff_ij[2])
                if p_div > mpd:
                    mpd = p_div
                if sp_ij < min_sp:
                    min_sp = sp_ij
                if sp_ij > max_sp:
                    max_sp = sp_ij
        max_pair_div = _clean_zero(mpd)
        min_pair_span = _clean_zero(min_sp)
        max_pair_span = _clean_zero(max_sp)
    else:
        max_pair_div = None
        min_pair_span = None
        max_pair_span = None

    hinge_tilt: Optional[float]
    hinge_degen = False
    if has_bilat:
        nl = float(len(left_rel))
        nr = float(len(right_rel))
        c_l = (
            _FSUM(p[0] for p in left_rel) / nl,
            _FSUM(p[1] for p in left_rel) / nl,
            _FSUM(p[2] for p in left_rel) / nl,
        )
        c_r = (
            _FSUM(p[0] for p in right_rel) / nr,
            _FSUM(p[1] for p in right_rel) / nr,
            _FSUM(p[2] for p in right_rel) / nr,
        )
        v_lr = _sub3(c_l, c_r)
        d_ant = _dot3(v_lr, e_ant)
        d_lat = _dot3(v_lr, e_lat)
        horiz = _HYPOT(d_ant, d_lat)
        if horiz <= _HINGE_HORIZ_MIN_MM:
            hinge_tilt = None
            hinge_degen = True
        else:
            hinge_tilt = _clean_zero(_DEGREES(_ATAN2(abs(d_ant), abs(d_lat))))
    else:
        hinge_tilt = None

    reasons: List[str] = []
    if n_att < min_cnt:
        reasons.append("INSUFFICIENT_ATTACHMENTS")
    if min_cnt >= 2 and not has_bilat:
        reasons.append("MISSING_BILATERAL_RETENTION")
    if max_ind_div > th_clean["max_individual_divergence_deg"] + _btol(
        th_clean["max_individual_divergence_deg"]
    ):
        reasons.append("INDIVIDUAL_DIVERGENCE_EXCEEDED")
    if max_pair_div is not None and (
        max_pair_div
        > th_clean["max_pairwise_divergence_deg"] + _btol(th_clean["max_pairwise_divergence_deg"])
    ):
        reasons.append("PAIRWISE_DIVERGENCE_EXCEEDED")
    if min_pair_span is not None and max_pair_span is not None:
        if (
            min_pair_span
            < th_clean["min_inter_attachment_span_mm"]
            - _btol(th_clean["min_inter_attachment_span_mm"])
            or max_pair_span
            > th_clean["max_inter_attachment_span_mm"]
            + _btol(th_clean["max_inter_attachment_span_mm"])
        ):
            reasons.append("INTER_ATTACHMENT_SPAN_OUT_OF_RANGE")
    if has_bilat and (
        hinge_degen
        or (
            hinge_tilt is not None
            and hinge_tilt
            > th_clean["max_hinge_line_tilt_deg"] + _btol(th_clean["max_hinge_line_tilt_deg"])
        )
    ):
        reasons.append("HINGE_LINE_ASYMMETRY_EXCEEDED")
    if plat_step > th_clean["max_platform_height_step_mm"] + _btol(
        th_clean["max_platform_height_step_mm"]
    ):
        reasons.append("PLATFORM_HEIGHT_STEP_EXCEEDED")
    if min_overhead < th_clean["min_acrylic_overhead_clearance_mm"] - _btol(
        th_clean["min_acrylic_overhead_clearance_mm"]
    ):
        reasons.append("INSUFFICIENT_HOUSING_VERTICAL_SPACE")
    if min_flange < th_clean["min_housing_flange_wall_mm"] - _btol(
        th_clean["min_housing_flange_wall_mm"]
    ):
        reasons.append("HOUSING_FLANGE_WALL_TOO_THIN")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "per_attachment": per_exp,
        "n_attachments": n_att,
        "n_pairs": n_pairs,
        "has_bilateral_retention": has_bilat,
        "insertion_path_mode": ip_mode,
        "common_insertion_axis_lps": common_axis,
        "max_individual_divergence_deg": _clean_zero(max_ind_div),
        "max_pairwise_divergence_deg": max_pair_div,
        "min_pairwise_span_mm": min_pair_span,
        "max_pairwise_span_mm": max_pair_span,
        "hinge_line_tilt_deg": hinge_tilt,
        "platform_height_step_mm": plat_step,
        "min_acrylic_overhead_clearance_mm": _clean_zero(min_overhead),
        "min_housing_flange_wall_mm": _clean_zero(min_flange),
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise OverdentureLocatorStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    try:
        artifacts = object.__getattribute__(review_graph, "a")
        log_entries = object.__getattribute__(review_graph, "log")
    except AttributeError:
        raise OverdentureLocatorStepError("review_graph: MALFORMED_STATE") from None
    if type(artifacts) is not dict or type(log_entries) not in (list, _AUDIT_LOG_LIST_CLS):
        raise OverdentureLocatorStepError("review_graph: MALFORMED_CONTAINERS")
    return {"attached": True, "mutated": False}


def _verify_and_serialize_case(qc_obj: Any, idx: int) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    prefix = f"qc_results[{idx}]"
    try:
        raw_qc = _VALIDATE_STRICT_DC(
            qc_obj,
            _QC_FIELDS,
            label=prefix,
            expected_type=_QC_CLS,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")

    # Validate arch_frame strictly from __dict__.
    try:
        raw_af = _VALIDATE_STRICT_DC(
            raw_qc["arch_frame"],
            _FRAME_FIELDS,
            label=f"{prefix}.arch_frame",
            expected_type=_ARCH_FRAME_CLS,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorStepError(str(exc)) from None

    origin = _req_coord_vec3(raw_af["origin_lps"], f"{prefix}.arch_frame.origin_lps")
    e_ant = _req_unit_vec3(raw_af["anterior_dir_lps"], f"{prefix}.arch_frame.anterior_dir_lps")
    e_occ = _req_unit_vec3(raw_af["occlusal_normal_lps"], f"{prefix}.arch_frame.occlusal_normal_lps")
    if abs(_dot3(e_ant, e_occ)) > _ORTHO_DOT_TOL:
        raise OverdentureLocatorStepError(f"{prefix}.arch_frame: BASIS_NOT_ORTHONORMAL")
    e_lat = _safe_unit3(_cross3(e_occ, e_ant), f"{prefix}.arch_frame.lateral_dir_lps")

    opp_off = _req_float(
        raw_af["opposing_occlusal_plane_offset_mm"],
        f"{prefix}.arch_frame.opposing_occlusal_plane_offset_mm",
    )
    flange_hw = _req_float(
        raw_af["available_flange_half_width_mm"],
        f"{prefix}.arch_frame.available_flange_half_width_mm",
    )
    if not (0.0 < opp_off <= _MAX_DIM_MM) or not (0.0 < flange_hw <= _MAX_DIM_MM):
        raise OverdentureLocatorStepError(f"{prefix}.arch_frame: DIMENSION_OUT_OF_RANGE")

    af_clean: Dict[str, Any] = {
        "origin_lps": origin,
        "anterior_dir_lps": e_ant,
        "lateral_dir_lps": e_lat,
        "occlusal_normal_lps": e_occ,
        "opposing_occlusal_plane_offset_mm": opp_off,
        "available_flange_half_width_mm": flange_hw,
    }

    # Validate thresholds strictly from __dict__.
    try:
        raw_th = _VALIDATE_STRICT_DC(
            raw_qc["thresholds"],
            _THR_FIELDS,
            label=f"{prefix}.thresholds",
            expected_type=_THR_CLS,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorStepError(str(exc)) from None

    min_cnt = _req_int(raw_th["min_attachment_count"], f"{prefix}.thresholds.min_attachment_count")
    if not (1 <= min_cnt <= _MAX_ATTACHMENTS):
        raise OverdentureLocatorStepError(f"{prefix}.thresholds.min_attachment_count: OUT_OF_RANGE")
    max_ind_t = _req_float(raw_th["max_individual_divergence_deg"], f"{prefix}.thresholds.max_ind")
    max_pair_t = _req_float(raw_th["max_pairwise_divergence_deg"], f"{prefix}.thresholds.max_pair")
    min_sp_t = _req_float(raw_th["min_inter_attachment_span_mm"], f"{prefix}.thresholds.min_span")
    max_sp_t = _req_float(raw_th["max_inter_attachment_span_mm"], f"{prefix}.thresholds.max_span")
    max_hinge_t = _req_float(raw_th["max_hinge_line_tilt_deg"], f"{prefix}.thresholds.max_hinge")
    max_step_t = _req_float(raw_th["max_platform_height_step_mm"], f"{prefix}.thresholds.max_step")
    min_over_t = _req_float(
        raw_th["min_acrylic_overhead_clearance_mm"], f"{prefix}.thresholds.min_overhead"
    )
    min_wall_t = _req_float(raw_th["min_housing_flange_wall_mm"], f"{prefix}.thresholds.min_wall")

    if (
        not (0.0 <= max_ind_t <= 90.0)
        or not (0.0 <= max_pair_t <= 180.0)
        or not (0.0 <= min_sp_t <= _MAX_DIM_MM)
        or not (0.0 < max_sp_t <= _MAX_DIM_MM)
        or max_sp_t < min_sp_t
        or not (0.0 <= max_hinge_t <= 90.0)
        or not (0.0 <= max_step_t <= _MAX_DIM_MM)
        or not (0.0 <= min_over_t <= _MAX_DIM_MM)
        or not (0.0 <= min_wall_t <= _MAX_DIM_MM)
    ):
        raise OverdentureLocatorStepError(f"{prefix}.thresholds: OUT_OF_RANGE")

    th_clean: Dict[str, Any] = {
        "min_attachment_count": min_cnt,
        "max_individual_divergence_deg": max_ind_t,
        "max_pairwise_divergence_deg": max_pair_t,
        "min_inter_attachment_span_mm": min_sp_t,
        "max_inter_attachment_span_mm": max_sp_t,
        "max_hinge_line_tilt_deg": max_hinge_t,
        "max_platform_height_step_mm": max_step_t,
        "min_acrylic_overhead_clearance_mm": min_over_t,
        "min_housing_flange_wall_mm": min_wall_t,
    }

    pref_raw = raw_qc["preferred_insertion_axis_lps"]
    pref_unit: Optional[Tuple[float, float, float]]
    if pref_raw is None:
        pref_unit = None
    else:
        pref_unit = _req_unit_vec3(pref_raw, f"{prefix}.preferred_insertion_axis_lps")

    # Validate attachments tuple + NFC/NFD/NFKC duplicate site_id rejection + canonical order.
    raw_atts = raw_qc["attachments"]
    if type(raw_atts) is not tuple or len(raw_atts) > _MAX_ATTACHMENTS:
        raise OverdentureLocatorStepError(f"{prefix}.attachments: INVALID_TUPLE")

    atts_clean: List[Dict[str, Any]] = []
    seen_site_keys: set[str] = set()
    sort_keys: List[Tuple[str, str]] = []
    for a_idx, att in enumerate(raw_atts):
        try:
            ad = _VALIDATE_STRICT_DC(
                att,
                _ATT_FIELDS,
                label=f"{prefix}.attachments[{a_idx}]",
                expected_type=_ATT_CLS,
            )
        except PhiF06GuardError as exc:
            raise OverdentureLocatorStepError(str(exc)) from None
        sid = _guard_id(ad["site_id"], f"{prefix}.attachments[{a_idx}].site_id")
        ck = _canon_key(sid)
        if ck in seen_site_keys:
            raise OverdentureLocatorStepError(f"{prefix}.attachments: DUPLICATE_SITE_ID")
        seen_site_keys.add(ck)
        sort_keys.append((ck, sid))

        plat = _req_coord_vec3(ad["platform_lps"], f"{prefix}.attachments[{a_idx}].platform_lps")
        ax = _req_unit_vec3(
            ad["axis_apical_to_coronal_lps"],
            f"{prefix}.attachments[{a_idx}].axis_apical_to_coronal_lps",
        )
        side = ad["side"]
        if type(side) is not str or side not in _ALLOWED_SIDE_SET:
            raise OverdentureLocatorStepError(f"{prefix}.attachments[{a_idx}].side: INVALID_SIDE")
        kind = ad["attachment_kind"]
        if type(kind) is not str or kind not in _ALLOWED_KIND_SET:
            raise OverdentureLocatorStepError(
                f"{prefix}.attachments[{a_idx}].attachment_kind: INVALID_KIND"
            )
        cuff_h = _req_float(ad["cuff_height_mm"], f"{prefix}.attachments[{a_idx}].cuff_height_mm")
        hous_h = _req_float(
            ad["housing_height_mm"], f"{prefix}.attachments[{a_idx}].housing_height_mm"
        )
        hous_r = _req_float(
            ad["housing_outer_radius_mm"], f"{prefix}.attachments[{a_idx}].housing_outer_radius_mm"
        )
        if (
            not (0.0 <= cuff_h <= _MAX_DIM_MM)
            or not (0.0 < hous_h <= _MAX_DIM_MM)
            or not (0.0 < hous_r <= _MAX_DIM_MM)
        ):
            raise OverdentureLocatorStepError(
                f"{prefix}.attachments[{a_idx}]: DIMENSION_OUT_OF_RANGE"
            )
        atts_clean.append(
            {
                "site_id": sid,
                "platform_lps": plat,
                "axis_apical_to_coronal_lps": ax,
                "side": side,
                "cuff_height_mm": cuff_h,
                "housing_height_mm": hous_h,
                "housing_outer_radius_mm": hous_r,
                "attachment_kind": kind,
            }
        )

    if sort_keys != sorted(sort_keys):
        raise OverdentureLocatorStepError(f"{prefix}.attachments: NON_CANONICAL_ORDER")

    raw_per = raw_qc["per_attachment"]
    if type(raw_per) is not tuple or len(raw_per) != len(atts_clean):
        raise OverdentureLocatorStepError(f"{prefix}.per_attachment: LENGTH_MISMATCH")

    # Validate closed failure reasons & governance markers.
    try:
        reasons = _VALIDATE_CLOSED_REASONS(
            raw_qc["failure_reasons"],
            _ALLOWED_REASON_SET,
            field_name=f"{prefix}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise OverdentureLocatorStepError(f"{prefix}.status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], f"{prefix}.passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise OverdentureLocatorStepError(f"{prefix}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise OverdentureLocatorStepError(f"{prefix}.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise OverdentureLocatorStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise OverdentureLocatorStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise OverdentureLocatorStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")
    if raw_qc["phi_free"] is not True:
        raise OverdentureLocatorStepError(f"{prefix}.phi_free: MUST_BE_TRUE")

    # Defense-in-depth class-level validation (when unpatched; strictly zero-echo).
    try:
        _QC_CLS.validate(qc_obj)
    except (_CORE_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise OverdentureLocatorStepError(f"{prefix}: CORE_VALIDATION_FAILED") from None

    # Full independent analytical recomputation (cannot be bypassed by validate monkeypatching).
    exp = _independent_recompute(atts_clean, af_clean, th_clean, pref_unit)

    n_att = _req_int(raw_qc["n_attachments"], f"{prefix}.n_attachments")
    n_pairs = _req_int(raw_qc["n_pairs"], f"{prefix}.n_pairs")
    has_bilat = _req_bool(raw_qc["has_bilateral_retention"], f"{prefix}.has_bilateral_retention")
    ip_mode = raw_qc["insertion_path_mode"]
    if type(ip_mode) is not str or ip_mode not in _ALLOWED_MODE_SET:
        raise OverdentureLocatorStepError(f"{prefix}.insertion_path_mode: INVALID_MODE")

    if (
        n_att != exp["n_attachments"]
        or n_pairs != exp["n_pairs"]
        or has_bilat is not exp["has_bilateral_retention"]
        or ip_mode != exp["insertion_path_mode"]
    ):
        raise OverdentureLocatorStepError(f"{prefix}: SUMMARY_FLAGS_MISMATCH")

    common_ax_raw = raw_qc["common_insertion_axis_lps"]
    exp_ax = exp["common_insertion_axis_lps"]
    common_ax_out: Optional[List[float]]
    if exp_ax is None:
        if common_ax_raw is not None:
            raise OverdentureLocatorStepError(f"{prefix}.common_insertion_axis_lps: MUST_BE_NONE")
        common_ax_out = None
    else:
        ax_v = _req_unit_vec3(common_ax_raw, f"{prefix}.common_insertion_axis_lps")
        for c_idx in range(3):
            if not _fmatch(ax_v[c_idx], exp_ax[c_idx]):
                raise OverdentureLocatorStepError(
                    f"{prefix}.common_insertion_axis_lps: MISMATCH_RECOMPUTED"
                )
        common_ax_out = [ax_v[0], ax_v[1], ax_v[2]]

    metrics_out: Dict[str, Optional[float]] = {}
    for mkey in (
        "max_individual_divergence_deg",
        "max_pairwise_divergence_deg",
        "min_pairwise_span_mm",
        "max_pairwise_span_mm",
        "hinge_line_tilt_deg",
        "platform_height_step_mm",
        "min_acrylic_overhead_clearance_mm",
        "min_housing_flange_wall_mm",
    ):
        av = raw_qc[mkey]
        ev = exp[mkey]
        if ev is None:
            if av is not None:
                raise OverdentureLocatorStepError(f"{prefix}.{mkey}: MUST_BE_NONE")
            metrics_out[mkey] = None
        else:
            af_val = _req_float(av, f"{prefix}.{mkey}")
            if not _fmatch(af_val, ev):
                raise OverdentureLocatorStepError(f"{prefix}.{mkey}: MISMATCH_RECOMPUTED")
            metrics_out[mkey] = af_val

    per_out: List[Dict[str, Any]] = []
    for m_idx, (pm, em) in enumerate(zip(raw_per, exp["per_attachment"])):
        try:
            am = _VALIDATE_STRICT_DC(
                pm,
                _MEAS_FIELDS,
                label=f"{prefix}.per_attachment[{m_idx}]",
                expected_type=_MEAS_CLS,
            )
        except PhiF06GuardError as exc:
            raise OverdentureLocatorStepError(str(exc)) from None
        a_sid = _guard_id(am["site_id"], f"{prefix}.per_attachment[{m_idx}].site_id")
        a_side = am["side"]
        a_kind = am["attachment_kind"]
        if (
            a_sid != em["site_id"]
            or type(a_side) is not str
            or a_side != em["side"]
            or type(a_kind) is not str
            or a_kind != em["attachment_kind"]
        ):
            raise OverdentureLocatorStepError(f"{prefix}.per_attachment[{m_idx}]: IDENTITY_MISMATCH")
        row_m: Dict[str, Any] = {
            "site_id": a_sid,
            "side": a_side,
            "attachment_kind": a_kind,
        }
        for fkey in (
            "individual_divergence_deg",
            "platform_occlusal_height_mm",
            "total_stack_height_mm",
            "acrylic_overhead_clearance_mm",
            "housing_flange_wall_mm",
        ):
            fv = _req_float(am[fkey], f"{prefix}.per_attachment[{m_idx}].{fkey}")
            if not _fmatch(fv, em[fkey]):
                raise OverdentureLocatorStepError(
                    f"{prefix}.per_attachment[{m_idx}].{fkey}: MISMATCH_RECOMPUTED"
                )
            row_m[fkey] = fv
        per_out.append(row_m)

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise OverdentureLocatorStepError(f"{prefix}: VERDICT_MISMATCH_RECOMPUTED")

    case_row: Dict[str, Any] = {
        "case_id": case_id,
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "n_attachments": n_att,
        "n_pairs": n_pairs,
        "has_bilateral_retention": has_bilat,
        "insertion_path_mode": ip_mode,
        "common_insertion_axis_lps": common_ax_out,
        "preferred_insertion_axis_lps": (
            None if pref_unit is None else [pref_unit[0], pref_unit[1], pref_unit[2]]
        ),
        "arch_frame": {
            "origin_lps": [origin[0], origin[1], origin[2]],
            "anterior_dir_lps": [e_ant[0], e_ant[1], e_ant[2]],
            "lateral_dir_lps": [e_lat[0], e_lat[1], e_lat[2]],
            "occlusal_normal_lps": [e_occ[0], e_occ[1], e_occ[2]],
            "opposing_occlusal_plane_offset_mm": opp_off,
            "available_flange_half_width_mm": flange_hw,
        },
        "thresholds": th_clean,
        "metrics": metrics_out,
        "per_attachment": per_out,
    }
    return case_row, reasons


def overdenture_locator_diagnostics(
    qc_results: Sequence[Any],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON summary.

    - Accepts an exact ``list`` or ``tuple`` of :class:`ivn.overdenture_locator_qc.OverdentureLocatorQC`.
    - Independently re-verifies every dataclass ``__dict__``, exact runtime type, closed
      failure code, NFC/NFD/NFKC unique IDs, and full analytical biomechanics & housing-space
      geometry (survives monkeypatching of ``OverdentureLocatorQC.validate``,
      ``ivn.phi_f06_guard``, and ``json.dumps``).
    - NEVER mutates ``review_graph`` and enforces ``ESTIMATED`` / ``draft_ai`` /
      ``requires_doctor_confirmation=True`` / ``phi_free=True`` / ``allow_nan=False`` JSON.
    """
    clean_tag = _guard_id(case_tag, "case_tag")
    rg_info = _inspect_review_graph_readonly(review_graph)

    if type(qc_results) not in (list, tuple):
        raise OverdentureLocatorStepError("qc_results: INVALID_SEQUENCE_TYPE")
    if len(qc_results) > _MAX_CASES:
        raise OverdentureLocatorStepError("qc_results: EXCEEDS_MAX_CASES")

    case_rows: List[Dict[str, Any]] = []
    seen_case_keys: set[str] = set()
    blocking_set: set[str] = set()
    n_passed = 0
    n_failed = 0

    max_ind_all: Optional[float] = None
    max_pair_all: Optional[float] = None
    min_span_all: Optional[float] = None
    max_span_all: Optional[float] = None
    max_hinge_all: Optional[float] = None
    max_step_all: Optional[float] = None
    min_over_all: Optional[float] = None
    min_wall_all: Optional[float] = None

    for idx, qc_item in enumerate(qc_results):
        row, reasons = _verify_and_serialize_case(qc_item, idx)
        ck = _canon_key(row["case_id"])
        if ck in seen_case_keys:
            raise OverdentureLocatorStepError("qc_results: DUPLICATE_CASE_ID")
        seen_case_keys.add(ck)
        case_rows.append(row)

        if row["passed"]:
            n_passed += 1
        else:
            n_failed += 1
        for r in reasons:
            blocking_set.add(r)

        m = row["metrics"]
        if m["max_individual_divergence_deg"] is not None:
            v = m["max_individual_divergence_deg"]
            max_ind_all = v if max_ind_all is None else max(max_ind_all, v)
        if m["max_pairwise_divergence_deg"] is not None:
            v = m["max_pairwise_divergence_deg"]
            max_pair_all = v if max_pair_all is None else max(max_pair_all, v)
        if m["min_pairwise_span_mm"] is not None:
            v = m["min_pairwise_span_mm"]
            min_span_all = v if min_span_all is None else min(min_span_all, v)
        if m["max_pairwise_span_mm"] is not None:
            v = m["max_pairwise_span_mm"]
            max_span_all = v if max_span_all is None else max(max_span_all, v)
        if m["hinge_line_tilt_deg"] is not None:
            v = m["hinge_line_tilt_deg"]
            max_hinge_all = v if max_hinge_all is None else max(max_hinge_all, v)
        if m["platform_height_step_mm"] is not None:
            v = m["platform_height_step_mm"]
            max_step_all = v if max_step_all is None else max(max_step_all, v)
        if m["min_acrylic_overhead_clearance_mm"] is not None:
            v = m["min_acrylic_overhead_clearance_mm"]
            min_over_all = v if min_over_all is None else min(min_over_all, v)
        if m["min_housing_flange_wall_mm"] is not None:
            v = m["min_housing_flange_wall_mm"]
            min_wall_all = v if min_wall_all is None else min(min_wall_all, v)

    if not case_rows:
        overall_status = "FAIL"
        blocking_set.add("INSUFFICIENT_ATTACHMENTS")
    elif n_failed > 0:
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    blocking_reasons = [code for code in _CANONICAL_REASON_ORDER if code in blocking_set]

    payload: Dict[str, Any] = {
        "diagnostics_kind": "overdenture_locator_retention_qc",
        "case_tag": clean_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "n_cases": len(case_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "blocking_reasons": blocking_reasons,
        "summary": {
            "max_individual_divergence_deg": max_ind_all,
            "max_pairwise_divergence_deg": max_pair_all,
            "min_pairwise_span_mm": min_span_all,
            "max_pairwise_span_mm": max_span_all,
            "max_hinge_line_tilt_deg": max_hinge_all,
            "max_platform_height_step_mm": max_step_all,
            "min_acrylic_overhead_clearance_mm": min_over_all,
            "min_housing_flange_wall_mm": min_wall_all,
        },
        "cases": case_rows,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": rg_info["attached"],
        "review_graph_mutated": rg_info["mutated"],
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(
            payload,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise OverdentureLocatorStepError(str(exc)) from None

    try:
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise OverdentureLocatorStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload


# =============================================================================
# Wave 26 Slice 3 (#208 ADAPTER-OVERDENTURE-LOCATOR-QC):
# Hardened Preset Loader, Multi-Implant Pose Adapter & Chairside Status Formatter
# =============================================================================

from collections.abc import Iterable as _a208_Iterable, Mapping as _a208_Mapping  # noqa: E402
import os as _a208_os  # noqa: E402
from pathlib import Path as _a208_Path  # noqa: E402
import stat as _a208_stat  # noqa: E402
import sys as _a208_sys  # noqa: E402
from typing import Union as _a208_Union  # noqa: E402

from ivn.overdenture_locator_qc import (  # noqa: E402
    evaluate_overdenture_locator_qc as _a208_EVAL_OVERDENTURE_QC,
)

# Module-load bindings immune to post-import attribute monkeypatching (zero collision with L1-1134).
_a208_JSON_LOADS = _json_mod.loads
_a208_JSON_DECODE_ERROR = _json_mod.JSONDecodeError
_a208_COPYSIGN = _math_mod.copysign
_a208_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a208_OVERDENTURE_DIAGNOSTICS = overdenture_locator_diagnostics

DEFAULT_OVERDENTURE_LOCATOR_QC_PRESET: _a208_Path = (
    _a208_Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "overdenture_locator_qc_ivn.json"
)
_a208_MAX_PRESET_BYTES: int = 65536
_a208_MAX_DISCLAIMER_CHARS: int = 1024
_a208_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a208_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a208_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "attachment_kind",
        "assumed_cuff_height_mm",
        "housing_height_mm",
        "housing_outer_radius_mm",
        "assumed_opposing_occlusal_plane_offset_mm",
        "assumed_available_flange_half_width_mm",
    }
)
_a208_MANDIBLE_FDI_SEQ: Tuple[int, ...] = (
    48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38
)
_a208_MAXILLA_FDI_SEQ: Tuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28
)
_a208_MANDIBLE_FDI_ORDER: Dict[int, int] = {
    fdi: idx for idx, fdi in enumerate(_a208_MANDIBLE_FDI_SEQ)
}
_a208_MAXILLA_FDI_ORDER: Dict[int, int] = {
    fdi: idx for idx, fdi in enumerate(_a208_MAXILLA_FDI_SEQ)
}
_a208_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_a208_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a208_MIN_DIRECTION_NORM: float = 1e-12
_a208_COINCIDENT_PLATFORM_TOL_MM: float = 1e-6
_a208_COLLINEAR_SIN_TOL: float = 1e-6
_a208_MIN_ADAPTER_IMPLANTS: int = 1
_a208_MAX_ADAPTER_IMPLANTS: int = 16
_a208_ALLOWED_ORDERING_MODES: FrozenSet[str] = frozenset({"canonical_fdi_arch", "caller_sequence"})
_a208_MISSING_SENTINEL: object = object()

_a208_REASON_FRAME_ASSUMED: str = "OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES"
_a208_REASON_CUFF_UNMEASURED: str = "MUCOSAL_CUFF_HEIGHT_UNMEASURED"
_a208_REASON_OPPOSING_UNMEASURED: str = "OPPOSING_OCCLUSAL_SPACE_UNMEASURED"
_a208_REASON_FLANGE_UNMEASURED: str = "DENTURE_FLANGE_WIDTH_UNMEASURED"
_a208_ADAPTER_REASON_ORDER: Tuple[str, ...] = (
    _a208_REASON_FRAME_ASSUMED,
    _a208_REASON_CUFF_UNMEASURED,
    _a208_REASON_OPPOSING_UNMEASURED,
    _a208_REASON_FLANGE_UNMEASURED,
)
_a208_ADAPTER_REASON_SET: FrozenSet[str] = frozenset(_a208_ADAPTER_REASON_ORDER)

_a208_UNKNOWN_QC_STATUS: str = (
    "QC hàm phủ Locator (trục lắp và không gian vỏ kim loại): UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_OVERDENTURE_LOCATOR_QC_PRESET",
    "OverdentureLocatorQCPreset",
    "load_overdenture_locator_qc_preset",
    "evaluate_multi_implant_overdenture_locator_qc",
    "format_overdenture_locator_qc_status",
]


class OverdentureLocatorQCPreset:
    """Validated immutable chairside preset for removable overdenture Locator attachment QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "attachment_kind",
        "assumed_cuff_height_mm",
        "housing_height_mm",
        "housing_outer_radius_mm",
        "assumed_opposing_occlusal_plane_offset_mm",
        "assumed_available_flange_half_width_mm",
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
        thresholds: _THR_CLS,
        attachment_kind: str,
        assumed_cuff_height_mm: float,
        housing_height_mm: float,
        housing_outer_radius_mm: float,
        assumed_opposing_occlusal_plane_offset_mm: float,
        assumed_available_flange_half_width_mm: float,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        _set = object.__setattr__
        _set(self, "schema_version", schema_version)
        _set(self, "preset_id", preset_id)
        _set(self, "preset_source", preset_source)
        _set(self, "thresholds", thresholds)
        _set(self, "attachment_kind", attachment_kind)
        _set(self, "assumed_cuff_height_mm", assumed_cuff_height_mm)
        _set(self, "housing_height_mm", housing_height_mm)
        _set(self, "housing_outer_radius_mm", housing_outer_radius_mm)
        _set(
            self,
            "assumed_opposing_occlusal_plane_offset_mm",
            assumed_opposing_occlusal_plane_offset_mm,
        )
        _set(
            self,
            "assumed_available_flange_half_width_mm",
            assumed_available_flange_half_width_mm,
        )
        _set(self, "disclaimer_vi", disclaimer_vi)
        _set(self, "frame", frame)
        _set(self, "units", units)
        _set(self, "evidence_tier", evidence_tier)
        _set(self, "review_mode", review_mode)
        _set(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("OverdentureLocatorQCPreset is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("OverdentureLocatorQCPreset is immutable")

    def _a208_as_tuple(self) -> Tuple[Any, ...]:
        return tuple(object.__getattribute__(self, f) for f in self.__slots__)

    def __eq__(self, other: object) -> bool:
        if type(other) is not OverdentureLocatorQCPreset:
            return NotImplemented
        return self._a208_as_tuple() == other._a208_as_tuple()

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{f}={object.__getattribute__(self, f)!r}" for f in self.__slots__
        )
        return f"OverdentureLocatorQCPreset({parts})"


def _a208_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a208_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a208_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a208_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a208_reject_non_finite_preset_constant(_token: str) -> Any:
    raise OverdentureLocatorStepError("overdenture_locator_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a208_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise OverdentureLocatorStepError("overdenture_locator_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a208_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    min_value: float = 0.0,
    max_value: float,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: INVALID_NUMERIC_PARAMETER"
        )
    try:
        fv = float(value)
    except OverflowError:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: NUMERIC_OVERFLOW"
        ) from None
    if not _ISFINITE(fv):
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a208_COPYSIGN(1.0, fv) < 0.0:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: NEGATIVE_ZERO_REJECTED")
    if fv > max_value:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < min_value:
            raise OverdentureLocatorStepError("overdenture_locator_qc_preset: PARAMETER_BELOW_MIN")
    else:
        if fv <= 0.0 or fv < min_value:
            raise OverdentureLocatorStepError(
                "overdenture_locator_qc_preset: NON_POSITIVE_OR_BELOW_MIN"
            )
    return _clean_zero(fv)


def _a208_preset_exact_int(
    value: object,
    *,
    min_value: int,
    max_value: int,
) -> int:
    """Validate built-in int (rejecting bool/float/subclasses) with static error."""
    if type(value) is not int:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: INVALID_INT_PARAMETER")
    if value < min_value or value > max_value:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: INT_PARAMETER_OUT_OF_RANGE"
        )
    return value


def _a208_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a208_MAX_DISCLAIMER_CHARS:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: DISCLAIMER_POLICY_REJECTED"
        )
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a208_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a208_PHI_F06_GUARD_ERROR:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: DISCLAIMER_POLICY_REJECTED"
        ) from None


def _a208_is_macos_root_alias(path: _a208_Path) -> bool:
    return (
        _a208_sys.platform == "darwin"
        and path.is_absolute()
        and str(path) in ("/var", "/tmp", "/etc")
    )


def _a208_assert_not_symlink_or_junction(cur: _a208_Path) -> None:
    if _a208_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise OverdentureLocatorStepError(
                "overdenture_locator_qc_preset: SYMLINK_PATH_REJECTED"
            )
        is_junction = getattr(_a208_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise OverdentureLocatorStepError(
                "overdenture_locator_qc_preset: SYMLINK_PATH_REJECTED"
            )
        lst = _a208_os.lstat(cur)
    except OverdentureLocatorStepError:
        raise
    except OSError:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    if (
        _a208_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a208_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: SYMLINK_PATH_REJECTED")


def _a208_assert_no_symlink_chain(path: _a208_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a208_Path] = None
        for part in path.parts:
            cur = _a208_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a208_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a208_Path.cwd() / path
        except OSError:
            raise OverdentureLocatorStepError(
                "overdenture_locator_qc_preset: UNREADABLE_PRESET_FILE"
            ) from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a208_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a208_assert_not_symlink_or_junction(cur_abs)


def _a208_read_regular_preset_text(path: _a208_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with TOCTOU & zero-echo checks."""
    _a208_assert_no_symlink_chain(path)
    try:
        lst = _a208_os.lstat(path)
    except OSError:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None

    if (
        _a208_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a208_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a208_stat.S_ISREG(lst.st_mode)
    ):
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a208_MAX_PRESET_BYTES:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a208_os.lstat(resolved)
    except OSError:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    if (
        _a208_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a208_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a208_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a208_MAX_PRESET_BYTES:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a208_os.O_RDONLY | getattr(_a208_os, "O_NOFOLLOW", 0)
    try:
        fd = _a208_os.open(_a208_os.fspath(path), flags)
    except OSError:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: UNABLE_TO_OPEN_PRESET"
        ) from None

    try:
        fst = _a208_os.fstat(fd)
        if (
            not _a208_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a208_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise OverdentureLocatorStepError(
                "overdenture_locator_qc_preset: INVALID_FILE_DESCRIPTOR"
            )
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a208_os.read(fd, _a208_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a208_MAX_PRESET_BYTES:
                raise OverdentureLocatorStepError(
                    "overdenture_locator_qc_preset: PRESET_FILE_TOO_LARGE"
                )
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except OverdentureLocatorStepError:
        raise
    except OSError:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    finally:
        try:
            _a208_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: INVALID_UTF8") from None


def load_overdenture_locator_qc_preset(
    preset_path: Optional[_a208_Union[_a208_Path, str, _a208_os.PathLike]] = None,
) -> OverdentureLocatorQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/overdenture_locator_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_OVERDENTURE_LOCATOR_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise OverdentureLocatorStepError("overdenture_locator_qc_preset: EMPTY_PRESET_PATH")
        path = _a208_Path(preset_path)
    elif isinstance(preset_path, _a208_os.PathLike):
        try:
            raw_fspath = _a208_os.fspath(preset_path)
        except (TypeError, ValueError):
            raise OverdentureLocatorStepError(
                "overdenture_locator_qc_preset: INVALID_PRESET_PATH"
            ) from None
        if type(raw_fspath) is not str:
            raise OverdentureLocatorStepError("overdenture_locator_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise OverdentureLocatorStepError("overdenture_locator_qc_preset: EMPTY_PRESET_PATH")
        path = _a208_Path(raw_fspath)
    else:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: INVALID_PRESET_PATH")

    text = _a208_read_regular_preset_text(path)
    try:
        raw = _a208_JSON_LOADS(
            text,
            parse_constant=_a208_reject_non_finite_preset_constant,
            object_pairs_hook=_a208_reject_duplicate_preset_keys,
        )
    except OverdentureLocatorStepError:
        raise
    except (_a208_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: INVALID_JSON_SYNTAX"
        ) from None

    if type(raw) is not dict:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a208_PRESET_TOP_KEYS:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: UNSUPPORTED_SCHEMA_VERSION"
        )

    preset_id = raw["preset_id"]
    if not _a208_is_valid_preset_token(preset_id):
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _VALIDATE_CLEAN_ID(
            preset_id,
            field_name="preset_id",
            ascii_only=False,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a208_PHI_F06_GUARD_ERROR:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: INVALID_PRESET_ID"
        ) from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a208_ALLOWED_PRESET_SOURCES:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED"
        )
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI"
        )
    if raw["requires_doctor_confirmation"] is not True:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: CONFIRMATION_MUST_BE_TRUE"
        )

    disclaimer_vi = _a208_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a208_PRESET_ASSUMPTIONS_KEYS:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: INVALID_ASSUMPTIONS_SECTION"
        )

    att_kind = assumptions["attachment_kind"]
    if type(att_kind) is not str or att_kind not in _ALLOWED_KIND_SET:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: INVALID_ATTACHMENT_KIND"
        )
    assumed_cuff_h = _a208_preset_exact_float(
        assumptions["assumed_cuff_height_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    housing_h = _a208_preset_exact_float(
        assumptions["housing_height_mm"], allow_zero=False, max_value=_MAX_DIM_MM
    )
    housing_r = _a208_preset_exact_float(
        assumptions["housing_outer_radius_mm"], allow_zero=False, max_value=_MAX_DIM_MM
    )
    assumed_opp_off = _a208_preset_exact_float(
        assumptions["assumed_opposing_occlusal_plane_offset_mm"],
        allow_zero=False,
        max_value=_MAX_DIM_MM,
    )
    assumed_flange_hw = _a208_preset_exact_float(
        assumptions["assumed_available_flange_half_width_mm"],
        allow_zero=False,
        max_value=_MAX_DIM_MM,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: INVALID_PARAMETERS_SECTION"
        )

    min_att_cnt = _a208_preset_exact_int(
        params["min_attachment_count"], min_value=1, max_value=_MAX_ATTACHMENTS
    )
    max_ind_div = _a208_preset_exact_float(
        params["max_individual_divergence_deg"], allow_zero=True, max_value=90.0
    )
    max_pair_div = _a208_preset_exact_float(
        params["max_pairwise_divergence_deg"], allow_zero=True, max_value=180.0
    )
    min_span = _a208_preset_exact_float(
        params["min_inter_attachment_span_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    max_span = _a208_preset_exact_float(
        params["max_inter_attachment_span_mm"], allow_zero=False, max_value=_MAX_DIM_MM
    )
    if max_span < min_span:
        raise OverdentureLocatorStepError("overdenture_locator_qc_preset: MAX_SPAN_LESS_THAN_MIN")
    max_hinge = _a208_preset_exact_float(
        params["max_hinge_line_tilt_deg"], allow_zero=True, max_value=90.0
    )
    max_step = _a208_preset_exact_float(
        params["max_platform_height_step_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    min_over = _a208_preset_exact_float(
        params["min_acrylic_overhead_clearance_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )
    min_wall = _a208_preset_exact_float(
        params["min_housing_flange_wall_mm"], allow_zero=True, max_value=_MAX_DIM_MM
    )

    try:
        thresholds = _THR_CLS(
            min_attachment_count=min_att_cnt,
            max_individual_divergence_deg=max_ind_div,
            max_pairwise_divergence_deg=max_pair_div,
            min_inter_attachment_span_mm=min_span,
            max_inter_attachment_span_mm=max_span,
            max_hinge_line_tilt_deg=max_hinge,
            max_platform_height_step_mm=max_step,
            min_acrylic_overhead_clearance_mm=min_over,
            min_housing_flange_wall_mm=min_wall,
        )
    except (_CORE_ERROR_CLS, _a208_PHI_F06_GUARD_ERROR, ValueError, TypeError):
        raise OverdentureLocatorStepError(
            "overdenture_locator_qc_preset: INVALID_THRESHOLDS"
        ) from None

    return OverdentureLocatorQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        attachment_kind=att_kind,
        assumed_cuff_height_mm=assumed_cuff_h,
        housing_height_mm=housing_h,
        housing_outer_radius_mm=housing_r,
        assumed_opposing_occlusal_plane_offset_mm=assumed_opp_off,
        assumed_available_flange_half_width_mm=assumed_flange_hw,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a208_coerce_float(value: object, code_prefix: str) -> float:
    """Accept Python int/float or duck-typed NumPy numeric scalar (pure stdlib; rejects bool)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    mod_name = getattr(vtype, "__module__", "")
    if vtype not in (int, float) and not (
        (mod_name == "numpy" or mod_name.startswith("numpy."))
        and vtype.__name__ in _a208_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _ISFINITE(fv):
        raise OverdentureLocatorStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _a208_coerce_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce tuple, list, or duck-typed 1D (3,) numeric NumPy ndarray into plain float 3-tuple."""
    vtype = type(value)
    mod_name = getattr(vtype, "__module__", "")
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_VEC3")
        out = (
            _a208_coerce_float(value[0], code_prefix),  # type: ignore[index]
            _a208_coerce_float(value[1], code_prefix),  # type: ignore[index]
            _a208_coerce_float(value[2], code_prefix),  # type: ignore[index]
        )
    elif (
        (mod_name == "numpy" or mod_name.startswith("numpy."))
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_VEC3")
        try:
            elems = tuple(value)  # type: ignore[arg-type]
        except TypeError:
            raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_VEC3") from None
        if len(elems) != 3:
            raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_VEC3")
        out = (
            _a208_coerce_float(elems[0], code_prefix),
            _a208_coerce_float(elems[1], code_prefix),
            _a208_coerce_float(elems[2], code_prefix),
        )
    else:
        raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_VEC3")

    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise OverdentureLocatorStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a208_normalize_dir(
    vec: Tuple[float, float, float], code_prefix: str
) -> Tuple[float, float, float]:
    """Scale-safe unit normalization rejecting vectors with norm <= 1e-12."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale <= _a208_MIN_DIRECTION_NORM:
        raw_norm = _HYPOT(x, y, z)
        if not _ISFINITE(raw_norm) or raw_norm <= _a208_MIN_DIRECTION_NORM:
            raise OverdentureLocatorStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    if not (_ISFINITE(sx) and _ISFINITE(sy) and _ISFINITE(sz)):
        raise OverdentureLocatorStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    sn = _HYPOT(sx, sy, sz)
    if not _ISFINITE(sn) or sn <= 0.0:
        raise OverdentureLocatorStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = _clean_zero(sx / sn), _clean_zero(sy / sn), _clean_zero(sz / sn)
    if not (_ISFINITE(ux) and _ISFINITE(uy) and _ISFINITE(uz)):
        raise OverdentureLocatorStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _a208_extract_site_entry(entry: Any) -> Tuple[Any, Any]:
    try:
        if type(entry) in (tuple, list):
            if len(entry) != 2:
                raise OverdentureLocatorStepError("sites: INVALID_SITE_ENTRY")
            raw_id, pose = entry[0], entry[1]
        elif (
            entry is not None
            and getattr(entry, "pose", _a208_MISSING_SENTINEL) is not _a208_MISSING_SENTINEL
        ):
            raw_id = getattr(entry, "fdi", _a208_MISSING_SENTINEL)
            if raw_id is _a208_MISSING_SENTINEL or raw_id is None:
                raw_id = getattr(entry, "site_id", _a208_MISSING_SENTINEL)
            pose = getattr(entry, "pose")
        elif (
            entry is not None
            and getattr(entry, "platform_lps", _a208_MISSING_SENTINEL) is not _a208_MISSING_SENTINEL
        ):
            raw_id = getattr(entry, "fdi", _a208_MISSING_SENTINEL)
            if raw_id is _a208_MISSING_SENTINEL or raw_id is None:
                raw_id = getattr(entry, "site_id", _a208_MISSING_SENTINEL)
            pose = entry
        else:
            raise OverdentureLocatorStepError("sites: INVALID_SITE_ENTRY")
    except OverdentureLocatorStepError:
        raise
    except Exception:
        raise OverdentureLocatorStepError("sites: INVALID_SITE_ENTRY") from None

    if raw_id is _a208_MISSING_SENTINEL or pose is None:
        raise OverdentureLocatorStepError("sites: INVALID_SITE_ENTRY")
    return raw_id, pose


def _a208_fdi_default_side(fdi: int) -> str:
    quadrant = fdi // 10
    if quadrant in (1, 4):
        return "right"
    if quadrant in (2, 3):
        return "left"
    raise OverdentureLocatorStepError("sites: INVALID_PERMANENT_FDI")


def _a208_resolve_per_site_mapping_index(
    key: Any,
    fdi_to_idx: Dict[int, int],
    canon_id_to_idx: Dict[str, int],
    code_prefix: str,
) -> int:
    if type(key) is int:
        idx_opt = fdi_to_idx.get(key)
    elif type(key) is str:
        try:
            clean_key = _VALIDATE_CLEAN_ID(
                key,
                field_name="site_key",
                ascii_only=False,
                max_len=128,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a208_PHI_F06_GUARD_ERROR:
            raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_SITE_KEY") from None
        idx_opt = canon_id_to_idx.get(_canon_key(clean_key))
    else:
        raise OverdentureLocatorStepError(f"{code_prefix}: INVALID_SITE_KEY")
    if idx_opt is None:
        raise OverdentureLocatorStepError(f"{code_prefix}: UNKNOWN_SITE_KEY")
    return idx_opt


def _a208_resolve_site_cuffs(
    measured_cuff_heights_mm: Any,
    parsed_sites: List[Dict[str, Any]],
) -> List[float]:
    n = len(parsed_sites)
    if isinstance(measured_cuff_heights_mm, _a208_Mapping):
        if len(measured_cuff_heights_mm) != n:
            raise OverdentureLocatorStepError("measured_cuff_heights_mm: SITE_COUNT_MISMATCH")
        fdi_to_idx: Dict[int, int] = {}
        canon_id_to_idx: Dict[str, int] = {}
        for idx, rec in enumerate(parsed_sites):
            if rec["fdi"] is not None:
                fdi_to_idx[rec["fdi"]] = idx
            canon_id_to_idx[_canon_key(rec["site_id"])] = idx

        resolved: Dict[int, float] = {}
        for key, raw_cuff in measured_cuff_heights_mm.items():
            idx_val = _a208_resolve_per_site_mapping_index(
                key, fdi_to_idx, canon_id_to_idx, "measured_cuff_heights_mm"
            )
            if idx_val in resolved:
                raise OverdentureLocatorStepError("measured_cuff_heights_mm: DUPLICATE_SITE_KEY")
            cuff = _a208_coerce_float(raw_cuff, "measured_cuff_heights_mm")
            if cuff < 0.0 or cuff > _MAX_DIM_MM:
                raise OverdentureLocatorStepError("measured_cuff_heights_mm: OUT_OF_RANGE")
            resolved[idx_val] = cuff
        if len(resolved) != n:
            raise OverdentureLocatorStepError("measured_cuff_heights_mm: MISSING_SITE_CUFF")
        return [resolved[i] for i in range(n)]

    if type(measured_cuff_heights_mm) in (tuple, list):
        if len(measured_cuff_heights_mm) != n:
            raise OverdentureLocatorStepError("measured_cuff_heights_mm: LENGTH_MISMATCH")
        out: List[float] = []
        for raw_cuff in measured_cuff_heights_mm:
            cuff = _a208_coerce_float(raw_cuff, "measured_cuff_heights_mm")
            if cuff < 0.0 or cuff > _MAX_DIM_MM:
                raise OverdentureLocatorStepError("measured_cuff_heights_mm: OUT_OF_RANGE")
            out.append(cuff)
        return out

    raise OverdentureLocatorStepError("measured_cuff_heights_mm: INVALID_TYPE")


def _a208_resolve_site_sides(
    site_sides: Any,
    parsed_sites: List[Dict[str, Any]],
) -> List[str]:
    n = len(parsed_sites)
    if isinstance(site_sides, _a208_Mapping):
        if len(site_sides) != n:
            raise OverdentureLocatorStepError("site_sides: SITE_COUNT_MISMATCH")
        fdi_to_idx: Dict[int, int] = {}
        canon_id_to_idx: Dict[str, int] = {}
        for idx, rec in enumerate(parsed_sites):
            if rec["fdi"] is not None:
                fdi_to_idx[rec["fdi"]] = idx
            canon_id_to_idx[_canon_key(rec["site_id"])] = idx

        resolved: Dict[int, str] = {}
        for key, raw_side in site_sides.items():
            idx_val = _a208_resolve_per_site_mapping_index(
                key, fdi_to_idx, canon_id_to_idx, "site_sides"
            )
            if idx_val in resolved:
                raise OverdentureLocatorStepError("site_sides: DUPLICATE_SITE_KEY")
            if type(raw_side) is not str or raw_side not in _ALLOWED_SIDE_SET:
                raise OverdentureLocatorStepError("site_sides: INVALID_SIDE")
            resolved[idx_val] = raw_side
        if len(resolved) != n:
            raise OverdentureLocatorStepError("site_sides: MISSING_SITE_SIDE")
        return [resolved[i] for i in range(n)]

    if type(site_sides) in (tuple, list):
        if len(site_sides) != n:
            raise OverdentureLocatorStepError("site_sides: LENGTH_MISMATCH")
        out: List[str] = []
        for raw_side in site_sides:
            if type(raw_side) is not str or raw_side not in _ALLOWED_SIDE_SET:
                raise OverdentureLocatorStepError("site_sides: INVALID_SIDE")
            out.append(raw_side)
        return out

    raise OverdentureLocatorStepError("site_sides: INVALID_TYPE")


def evaluate_multi_implant_overdenture_locator_qc(
    sites: Sequence[Any],
    *,
    measured_cuff_heights_mm: Optional[_a208_Union[_a208_Mapping[Any, float], Sequence[float]]] = None,
    measured_opposing_occlusal_plane_offset_mm: Optional[float] = None,
    measured_available_flange_half_width_mm: Optional[float] = None,
    housing_height_mm: Optional[float] = None,
    housing_outer_radius_mm: Optional[float] = None,
    attachment_kind: Optional[str] = None,
    site_sides: Optional[_a208_Union[_a208_Mapping[Any, str], Sequence[str]]] = None,
    anterior_dir_lps: Optional[Sequence[float]] = None,
    occlusal_normal_lps: Optional[Sequence[float]] = None,
    preferred_insertion_axis_lps: Optional[Sequence[float]] = None,
    preset_path: Optional[_a208_Union[_a208_Path, str, _a208_os.PathLike]] = None,
    case_tag: str = "step7_overdenture_locator_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-stdlib chairside adapter for V2-148 overdenture Locator attachment QC.

    Geometry & sign conventions:
    - ``EditPose.axis_lps`` / ``ImplantPlan.axis_lps`` points platform -> apex; this adapter
      normalizes and negates each site axis into ``axis_apical_to_coronal_lps``.
    - ``arch_frame.origin_lps`` is the centroid of all attachment ``platform_lps`` points.
    - ``measured_opposing_occlusal_plane_offset_mm`` is measured strictly from
      ``origin_lps`` (the platform centroid) along ``+occlusal_normal_lps`` (``+e_occ``),
      so a vertical attachment at height ``plat_h = dot(platform - origin, e_occ)`` with
      stack ``cuff + housing`` has overhead clearance
      ``measured_opposing_occlusal_plane_offset_mm - (plat_h + stack)``.
    - The arch lateral basis ``e_lat = normalize(e_occ x e_ant)`` is NEVER derived from
      ``c_left - c_right``; hinge-line asymmetry is always evaluated against the true
      anterior direction ``e_ant``.

    Rule 5 (Clinical Honesty — No Forged PASS):
    - Closed ``adapter_reasons`` in fixed order:
      1. ``OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES`` (either ``anterior_dir_lps`` or
         ``occlusal_normal_lps`` omitted and defaulted to FDI CBCT axes).
      2. ``MUCOSAL_CUFF_HEIGHT_UNMEASURED`` (``measured_cuff_heights_mm is None``).
      3. ``OPPOSING_OCCLUSAL_SPACE_UNMEASURED``
         (``measured_opposing_occlusal_plane_offset_mm is None``).
      4. ``DENTURE_FLANGE_WIDTH_UNMEASURED``
         (``measured_available_flange_half_width_mm is None``).
    - Upstream ``FAIL`` always stays ``FAIL`` with upstream ``failure_reasons`` preserved
      unchanged (and unmeasured ``adapter_reasons`` still recorded for disclosure).
    - Upstream ``PASS`` is downgraded to ``UNKNOWN`` whenever ``adapter_reasons`` is
      non-empty; ``PASS`` is reachable ONLY when all 4 measurements/frame inputs are
      explicitly provided.
    - Custom string site IDs require explicit ``site_sides``, ``anterior_dir_lps``, and
      ``occlusal_normal_lps`` (fail closed if omitted).
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(
            case_tag,
            field_name="case_tag",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a208_PHI_F06_GUARD_ERROR:
        raise OverdentureLocatorStepError("case_tag: INVALID_CASE_TAG") from None

    preset = load_overdenture_locator_qc_preset(preset_path)

    if housing_height_mm is None:
        eff_hous_h = preset.housing_height_mm
    else:
        eff_hous_h = _a208_coerce_float(housing_height_mm, "housing_height_mm")
        if not (0.0 < eff_hous_h <= _MAX_DIM_MM):
            raise OverdentureLocatorStepError("housing_height_mm: OUT_OF_RANGE")

    if housing_outer_radius_mm is None:
        eff_hous_r = preset.housing_outer_radius_mm
    else:
        eff_hous_r = _a208_coerce_float(housing_outer_radius_mm, "housing_outer_radius_mm")
        if not (0.0 < eff_hous_r <= _MAX_DIM_MM):
            raise OverdentureLocatorStepError("housing_outer_radius_mm: OUT_OF_RANGE")

    if attachment_kind is None:
        eff_kind = preset.attachment_kind
    else:
        if type(attachment_kind) is not str or attachment_kind not in _ALLOWED_KIND_SET:
            raise OverdentureLocatorStepError("attachment_kind: INVALID_ATTACHMENT_KIND")
        eff_kind = attachment_kind

    if measured_opposing_occlusal_plane_offset_mm is None:
        opposing_space_measured = False
        eff_opp_offset = preset.assumed_opposing_occlusal_plane_offset_mm
    else:
        opposing_space_measured = True
        eff_opp_offset = _a208_coerce_float(
            measured_opposing_occlusal_plane_offset_mm,
            "measured_opposing_occlusal_plane_offset_mm",
        )
        if not (0.0 < eff_opp_offset <= _MAX_DIM_MM):
            raise OverdentureLocatorStepError(
                "measured_opposing_occlusal_plane_offset_mm: OUT_OF_RANGE"
            )

    if measured_available_flange_half_width_mm is None:
        flange_width_measured = False
        eff_flange_hw = preset.assumed_available_flange_half_width_mm
    else:
        flange_width_measured = True
        eff_flange_hw = _a208_coerce_float(
            measured_available_flange_half_width_mm,
            "measured_available_flange_half_width_mm",
        )
        if not (0.0 < eff_flange_hw <= _MAX_DIM_MM):
            raise OverdentureLocatorStepError(
                "measured_available_flange_half_width_mm: OUT_OF_RANGE"
            )

    eff_pref_axis: Optional[Tuple[float, float, float]]
    if preferred_insertion_axis_lps is None:
        eff_pref_axis = None
    else:
        eff_pref_axis = _a208_normalize_dir(
            _a208_coerce_vec3(
                preferred_insertion_axis_lps, "preferred_insertion_axis_lps", max_abs=None
            ),
            "preferred_insertion_axis_lps",
        )

    # Bounded sites extraction (reject non-sequences & enforce 1 <= n <= 16).
    if (
        sites is None
        or isinstance(sites, (bool, str, bytes, bytearray, _a208_Mapping, set, frozenset))
        or not isinstance(sites, _a208_Iterable)
    ):
        raise OverdentureLocatorStepError("sites: EXPECTED_ORDERED_SEQUENCE")

    raw_items: List[Any] = []
    for item in sites:
        if len(raw_items) >= _a208_MAX_ADAPTER_IMPLANTS:
            raise OverdentureLocatorStepError("overdenture_locator_qc: TOO_MANY_IMPLANTS")
        raw_items.append(item)
    if len(raw_items) < _a208_MIN_ADAPTER_IMPLANTS:
        raise OverdentureLocatorStepError("overdenture_locator_qc: AT_LEAST_1_IMPLANT_REQUIRED")

    parsed_sites: List[Dict[str, Any]] = []
    seen_site_keys: set = set()
    seen_arches: set = set()
    has_fdi = False
    has_custom = False

    for item in raw_items:
        raw_id, pose = _a208_extract_site_entry(item)
        if type(raw_id) is int:
            has_fdi = True
            if raw_id in _a208_MANDIBLE_FDI_ORDER:
                arch = "mandible"
                order_key = _a208_MANDIBLE_FDI_ORDER[raw_id]
            elif raw_id in _a208_MAXILLA_FDI_ORDER:
                arch = "maxilla"
                order_key = _a208_MAXILLA_FDI_ORDER[raw_id]
            else:
                raise OverdentureLocatorStepError("sites: INVALID_PERMANENT_FDI")
            seen_arches.add(arch)
            site_id = f"FDI-{raw_id}"
            fdi_val: Optional[int] = raw_id
            default_side: Optional[str] = _a208_fdi_default_side(raw_id)
        elif type(raw_id) is str:
            has_custom = True
            try:
                site_id = _VALIDATE_CLEAN_ID(
                    raw_id,
                    field_name="site_id",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _a208_PHI_F06_GUARD_ERROR:
                raise OverdentureLocatorStepError("sites: INVALID_SITE_ID") from None
            order_key = len(parsed_sites)
            fdi_val = None
            default_side = None
        else:
            raise OverdentureLocatorStepError("sites: INVALID_SITE_ID")

        if has_fdi and has_custom:
            raise OverdentureLocatorStepError("sites: MIXED_FDI_AND_CUSTOM_IDS")
        if len(seen_arches) > 1:
            raise OverdentureLocatorStepError("sites: MIXED_ARCH_FDI_REJECTED")

        ck = _canon_key(site_id)
        if ck in seen_site_keys:
            raise OverdentureLocatorStepError("sites: DUPLICATE_SITE_ID")
        seen_site_keys.add(ck)

        try:
            raw_plat = getattr(pose, "platform_lps", None)
            raw_axis = getattr(pose, "axis_lps", None)
        except Exception:
            raise OverdentureLocatorStepError("sites: INVALID_SITE_ENTRY") from None
        plat = _a208_coerce_vec3(raw_plat, "pose.platform_lps", max_abs=_MAX_COORD_MM)
        axis_raw = _a208_coerce_vec3(raw_axis, "pose.axis_lps", max_abs=None)
        axis_unit = _a208_normalize_dir(axis_raw, "pose.axis_lps")
        # EditPose / ImplantPlan axis_lps points platform -> apex; negate to apical -> coronal.
        u_coronal = (
            _clean_zero(-axis_unit[0]),
            _clean_zero(-axis_unit[1]),
            _clean_zero(-axis_unit[2]),
        )

        parsed_sites.append(
            {
                "fdi": fdi_val,
                "site_id": site_id,
                "order_key": order_key,
                "default_side": default_side,
                "platform_lps": plat,
                "axis_coronal_lps": u_coronal,
            }
        )

    # Reject coincident platforms (<= 1e-6 mm).
    n_sites = len(parsed_sites)
    for i in range(n_sites):
        pi = parsed_sites[i]["platform_lps"]
        for j in range(i + 1, n_sites):
            pj = parsed_sites[j]["platform_lps"]
            dist_ij = _HYPOT(pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2])
            if not _ISFINITE(dist_ij) or dist_ij <= _a208_COINCIDENT_PLATFORM_TOL_MM:
                raise OverdentureLocatorStepError("overdenture_locator_qc: COINCIDENT_PLATFORMS")

    # Resolve positional per-site measurements & sides BEFORE canonical FDI sorting.
    if measured_cuff_heights_mm is None:
        cuff_height_measured = False
        site_cuffs = [preset.assumed_cuff_height_mm] * n_sites
    else:
        cuff_height_measured = True
        site_cuffs = _a208_resolve_site_cuffs(measured_cuff_heights_mm, parsed_sites)

    if site_sides is None:
        if has_custom:
            raise OverdentureLocatorStepError("site_sides: REQUIRED_FOR_CUSTOM_SITES")
        resolved_sides = [str(r["default_side"]) for r in parsed_sites]
    else:
        resolved_sides = _a208_resolve_site_sides(site_sides, parsed_sites)

    for rec, cuff_val, side_val in zip(parsed_sites, site_cuffs, resolved_sides):
        rec["cuff_height_mm"] = cuff_val
        rec["side"] = side_val

    if has_fdi:
        ordered_sites = sorted(parsed_sites, key=lambda r: r["order_key"])
        ordering_mode = "canonical_fdi_arch"
        arch_label = next(iter(seen_arches))
    else:
        ordered_sites = parsed_sites
        ordering_mode = "caller_sequence"
        arch_label = "custom"

    # Arch frame: origin_lps = platform centroid; custom sites require explicit directions.
    if has_custom and (anterior_dir_lps is None or occlusal_normal_lps is None):
        raise OverdentureLocatorStepError(
            "arch_frame: EXPLICIT_FRAME_REQUIRED_FOR_CUSTOM_SITES"
        )

    n_f = float(len(ordered_sites))
    origin_lps = (
        _clean_zero(_FSUM(r["platform_lps"][0] for r in ordered_sites) / n_f),
        _clean_zero(_FSUM(r["platform_lps"][1] for r in ordered_sites) / n_f),
        _clean_zero(_FSUM(r["platform_lps"][2] for r in ordered_sites) / n_f),
    )
    if (
        not all(_ISFINITE(c) for c in origin_lps)
        or max(abs(origin_lps[0]), abs(origin_lps[1]), abs(origin_lps[2])) > _MAX_COORD_MM
    ):
        raise OverdentureLocatorStepError("arch_frame: ORIGIN_OUT_OF_RANGE")

    occlusal_frame_explicit = (anterior_dir_lps is not None) and (occlusal_normal_lps is not None)

    if occlusal_normal_lps is None:
        e_occ = (0.0, 0.0, 1.0) if arch_label == "mandible" else (0.0, 0.0, -1.0)
    else:
        e_occ = _a208_normalize_dir(
            _a208_coerce_vec3(occlusal_normal_lps, "occlusal_normal_lps", max_abs=None),
            "occlusal_normal_lps",
        )

    if anterior_dir_lps is None:
        ant_raw = (0.0, -1.0, 0.0)
    else:
        ant_raw = _a208_normalize_dir(
            _a208_coerce_vec3(anterior_dir_lps, "anterior_dir_lps", max_abs=None),
            "anterior_dir_lps",
        )

    # Project ant_raw orthogonal to e_occ (never derive e_lat from c_left - c_right).
    lat_raw = _cross3(e_occ, ant_raw)
    sin_ang = _HYPOT(lat_raw[0], lat_raw[1], lat_raw[2])
    if not _ISFINITE(sin_ang) or sin_ang <= _a208_COLLINEAR_SIN_TOL:
        raise OverdentureLocatorStepError("arch_frame: COLLINEAR_BASIS_VECTORS")
    e_lat = _safe_unit3(lat_raw, "arch_frame")
    e_ant = _safe_unit3(_cross3(e_lat, e_occ), "arch_frame")

    # P2-1: Fail closed if any negated site axis fails to point coronally along +e_occ.
    for rec in ordered_sites:
        if _dot3(rec["axis_coronal_lps"], e_occ) <= 0.0:
            raise OverdentureLocatorStepError("overdenture_locator_qc: AXIS_NOT_CORONAL") from None

    # Build upstream specs & evaluate (X-4: wrap all upstream errors into static codes).
    try:
        arch_frame = _ARCH_FRAME_CLS(
            origin_lps=origin_lps,
            anterior_dir_lps=e_ant,
            occlusal_normal_lps=e_occ,
            opposing_occlusal_plane_offset_mm=eff_opp_offset,
            available_flange_half_width_mm=eff_flange_hw,
        )
        attachments = tuple(
            _ATT_CLS(
                site_id=rec["site_id"],
                platform_lps=rec["platform_lps"],
                axis_apical_to_coronal_lps=rec["axis_coronal_lps"],
                side=rec["side"],
                cuff_height_mm=rec["cuff_height_mm"],
                housing_height_mm=eff_hous_h,
                housing_outer_radius_mm=eff_hous_r,
                attachment_kind=eff_kind,
            )
            for rec in ordered_sites
        )
        qc = _a208_EVAL_OVERDENTURE_QC(
            attachments,
            arch_frame=arch_frame,
            thresholds=preset.thresholds,
            preferred_insertion_axis_lps=eff_pref_axis,
            case_id=clean_case_tag,
        )
    except _CORE_ERROR_CLS as exc:
        if "OPEN_HEMISPHERE" in str(exc):
            raise OverdentureLocatorStepError(
                "overdenture_locator_qc: NO_OPEN_HEMISPHERE_PATH"
            ) from None
        raise OverdentureLocatorStepError("overdenture_locator_qc: EVALUATION_FAILED") from None
    except (OverdentureLocatorStepError, _a208_PHI_F06_GUARD_ERROR, ValueError, TypeError):
        raise OverdentureLocatorStepError("overdenture_locator_qc: EVALUATION_FAILED") from None

    # 208-4: Pass (qc,) 1-tuple to diagnostics; NEVER pass adapter_reasons into diagnostics.
    try:
        diag = _a208_OVERDENTURE_DIAGNOSTICS(
            (qc,), case_tag=clean_case_tag, review_graph=review_graph
        )
    except OverdentureLocatorStepError:
        raise
    except (_CORE_ERROR_CLS, _a208_PHI_F06_GUARD_ERROR, ValueError, TypeError):
        raise OverdentureLocatorStepError("overdenture_locator_qc: DIAGNOSTICS_FAILED") from None

    # 208-1 & X-5: Apply closed Rule 5 adapter reasons AFTER diagnostics in fixed order.
    adapter_reasons_list: List[str] = []
    if not occlusal_frame_explicit:
        adapter_reasons_list.append(_a208_REASON_FRAME_ASSUMED)
    if not cuff_height_measured:
        adapter_reasons_list.append(_a208_REASON_CUFF_UNMEASURED)
    if not opposing_space_measured:
        adapter_reasons_list.append(_a208_REASON_OPPOSING_UNMEASURED)
    if not flange_width_measured:
        adapter_reasons_list.append(_a208_REASON_FLANGE_UNMEASURED)
    adapter_reasons = tuple(adapter_reasons_list)

    if diag["status"] == "FAIL":
        effective_status = "FAIL"
        effective_passed = False
        effective_failure_reasons = tuple(diag["blocking_reasons"])
    elif adapter_reasons:
        effective_status = "UNKNOWN"
        effective_passed = False
        effective_failure_reasons = adapter_reasons
    else:
        effective_status = "PASS"
        effective_passed = True
        effective_failure_reasons = ()

    return {
        "qc": qc,
        "diagnostics": diag,
        "status": effective_status,
        "passed": effective_passed,
        "failure_reasons": effective_failure_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "arch": arch_label,
        "ordering_mode": ordering_mode,
        "ordered_site_ids": tuple(r["site_id"] for r in ordered_sites),
        "occlusal_frame_explicit": occlusal_frame_explicit,
        "cuff_height_measured": cuff_height_measured,
        "opposing_space_measured": opposing_space_measured,
        "flange_width_measured": flange_width_measured,
        "attachment_kind": eff_kind,
        "housing_height_mm": eff_hous_h,
        "housing_outer_radius_mm": eff_hous_r,
        "opposing_occlusal_plane_offset_mm": eff_opp_offset,
        "available_flange_half_width_mm": eff_flange_hw,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_overdenture_locator_qc_status(
    bundle: Optional[_a208_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for overdenture Locator QC.

    - Zero slashes, zero micro symbols, zero F06 banned tokens (re-verified per output line).
    - Independently re-verifies Rule 5 downgrade consistency against ``diagnostics`` so
      tampered bundles fail closed to static ``UNKNOWN (QC_UNAVAILABLE)``.
    - Always discloses unmeasured/assumed ``adapter_reasons`` on line 3, including on
      upstream ``FAIL`` (``FAIL tính trên giá trị giả định``).
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a208_Mapping):
        return _a208_UNKNOWN_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    ordering_mode = bundle.get("ordering_mode")
    occlusal_frame_explicit = bundle.get("occlusal_frame_explicit")
    cuff_height_measured = bundle.get("cuff_height_measured")
    opposing_space_measured = bundle.get("opposing_space_measured")
    flange_width_measured = bundle.get("flange_width_measured")
    att_kind = bundle.get("attachment_kind")
    hous_h = bundle.get("housing_height_mm")
    hous_r = bundle.get("housing_outer_radius_mm")
    opp_off = bundle.get("opposing_occlusal_plane_offset_mm")
    flange_hw = bundle.get("available_flange_half_width_mm")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _a208_ALLOWED_PRESET_SOURCES
        or type(ordering_mode) is not str
        or ordering_mode not in _a208_ALLOWED_ORDERING_MODES
        or type(occlusal_frame_explicit) is not bool
        or type(cuff_height_measured) is not bool
        or type(opposing_space_measured) is not bool
        or type(flange_width_measured) is not bool
        or type(att_kind) is not str
        or att_kind not in _ALLOWED_KIND_SET
        or type(bundle_status) is not str
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
    ):
        return _a208_UNKNOWN_QC_STATUS

    for val in (hous_h, hous_r, opp_off, flange_hw):
        if type(val) is not float or not _ISFINITE(val) or not (0.0 < val <= _MAX_DIM_MM):
            return _a208_UNKNOWN_QC_STATUS

    try:
        _a208_validate_preset_disclaimer(disclaimer_vi)
    except OverdentureLocatorStepError:
        return _a208_UNKNOWN_QC_STATUS

    diag_status = diag.get("status")
    diag_passed = diag.get("passed")
    if type(diag_status) is not str or diag_status not in ("PASS", "FAIL"):
        return _a208_UNKNOWN_QC_STATUS
    if type(diag_passed) is not bool or diag_passed is not (diag_status == "PASS"):
        return _a208_UNKNOWN_QC_STATUS

    diag_reasons = diag.get("blocking_reasons")
    if not isinstance(diag_reasons, (list, tuple)) or any(
        type(r) is not str or r not in _ALLOWED_REASON_SET for r in diag_reasons
    ):
        return _a208_UNKNOWN_QC_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (
        diag_status == "FAIL" and len(diag_reasons) == 0
    ):
        return _a208_UNKNOWN_QC_STATUS

    cases = diag.get("cases")
    if type(cases) is not list or len(cases) != 1 or type(cases[0]) is not dict:
        return _a208_UNKNOWN_QC_STATUS
    case_row = cases[0]
    case_reasons = case_row.get("failure_reasons")
    if not isinstance(case_reasons, (list, tuple)) or tuple(case_reasons) != tuple(diag_reasons):
        return _a208_UNKNOWN_QC_STATUS

    arch_frame_row = case_row.get("arch_frame")
    if type(arch_frame_row) is not dict:
        return _a208_UNKNOWN_QC_STATUS
    af_opp = arch_frame_row.get("opposing_occlusal_plane_offset_mm")
    af_flange = arch_frame_row.get("available_flange_half_width_mm")
    if (
        type(af_opp) is not float
        or type(af_flange) is not float
        or not _fmatch(af_opp, opp_off)
        or not _fmatch(af_flange, flange_hw)
    ):
        return _a208_UNKNOWN_QC_STATUS

    # Independently re-verify Rule 5 downgrade consistency (blocks tampered PASS bundles).
    exp_adapter_list: List[str] = []
    if not occlusal_frame_explicit:
        exp_adapter_list.append(_a208_REASON_FRAME_ASSUMED)
    if not cuff_height_measured:
        exp_adapter_list.append(_a208_REASON_CUFF_UNMEASURED)
    if not opposing_space_measured:
        exp_adapter_list.append(_a208_REASON_OPPOSING_UNMEASURED)
    if not flange_width_measured:
        exp_adapter_list.append(_a208_REASON_FLANGE_UNMEASURED)
    expected_adapter_reasons = tuple(exp_adapter_list)

    if diag_status == "FAIL":
        expected_status = "FAIL"
        expected_passed = False
        expected_reasons = tuple(diag_reasons)
    elif expected_adapter_reasons:
        expected_status = "UNKNOWN"
        expected_passed = False
        expected_reasons = expected_adapter_reasons
    else:
        expected_status = "PASS"
        expected_passed = True
        expected_reasons = ()

    if (
        bundle_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
        or tuple(bundle_reasons) != expected_reasons
    ):
        return _a208_UNKNOWN_QC_STATUS

    metrics = case_row.get("metrics")
    if type(metrics) is not dict:
        return _a208_UNKNOWN_QC_STATUS

    max_ind = metrics.get("max_individual_divergence_deg")
    max_pair = metrics.get("max_pairwise_divergence_deg")
    min_span = metrics.get("min_pairwise_span_mm")
    max_span = metrics.get("max_pairwise_span_mm")
    hinge_tilt = metrics.get("hinge_line_tilt_deg")
    plat_step = metrics.get("platform_height_step_mm")
    min_over = metrics.get("min_acrylic_overhead_clearance_mm")
    min_wall = metrics.get("min_housing_flange_wall_mm")

    for req_nonneg in (max_ind, plat_step):
        if type(req_nonneg) is not float or not _ISFINITE(req_nonneg) or req_nonneg < 0.0:
            return _a208_UNKNOWN_QC_STATUS
    for req_signed in (min_over, min_wall):
        if type(req_signed) is not float or not _ISFINITE(req_signed):
            return _a208_UNKNOWN_QC_STATUS
    for opt_nonneg in (max_pair, min_span, max_span, hinge_tilt):
        if opt_nonneg is not None and (
            type(opt_nonneg) is not float or not _ISFINITE(opt_nonneg) or opt_nonneg < 0.0
        ):
            return _a208_UNKNOWN_QC_STATUS
    if (min_span is None) != (max_span is None):
        return _a208_UNKNOWN_QC_STATUS

    status_badge = (
        f"UNKNOWN ({', '.join(expected_adapter_reasons)})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"QC hàm phủ Locator (trục lắp và không gian vỏ kim loại): {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    pair_txt = f"{max_pair:.1f} độ" if max_pair is not None else "không có"
    span_txt = (
        f"{min_span:.1f}-{max_span:.1f} mm"
        if (min_span is not None and max_span is not None)
        else "không có"
    )
    hinge_txt = f"{hinge_tilt:.1f} độ" if hinge_tilt is not None else "chưa đủ hai bên"
    reasons_suffix = f" · Lý do: {', '.join(expected_reasons)}" if expected_reasons else ""
    line2 = (
        f"Phân kỳ lớn nhất: {max_ind:.1f} độ (cặp {pair_txt}) · "
        f"Nhịp liên trụ: {span_txt} · "
        f"Lệch bản lề trước-sau: {hinge_txt} · "
        f"Chênh cao bệ: {plat_step:.2f} mm · "
        f"Khoảng hở nhựa trên vỏ: {min_over:.2f} mm · "
        f"Vách nền hàm: {min_wall:.2f} mm{reasons_suffix}"
    )

    unmeasured_parts: List[str] = []
    if not occlusal_frame_explicit:
        unmeasured_parts.append("hệ trục mặt nhai giả định theo trục CBCT (chưa xác nhận tư thế đầu)")
    if not cuff_height_measured:
        unmeasured_parts.append("chiều cao cổ xuyên nướu giả định (chưa đo bề dày niêm mạc)")
    if not opposing_space_measured:
        unmeasured_parts.append(
            f"khoảng hở mặt nhai đối diện {opp_off:.1f} mm giả định (chưa đo khoảng liên hàm)"
        )
    if not flange_width_measured:
        unmeasured_parts.append(
            f"nửa bề rộng nền hàm {flange_hw:.2f} mm giả định (chưa đo bề rộng nền hàm)"
        )

    order_phrase = (
        "; thứ tự vị trí theo trình tự đầu vào tùy chỉnh"
        if ordering_mode == "caller_sequence"
        else ""
    )
    housing_phrase = f"vỏ kim loại cao {hous_h:.2f} mm bán kính {hous_r:.2f} mm ({att_kind})"
    if expected_status == "FAIL" and unmeasured_parts:
        line3 = (
            f"Cảnh báo: FAIL tính trên giá trị giả định ({', '.join(expected_adapter_reasons)}): "
            f"{'; '.join(unmeasured_parts)}; {housing_phrase}{order_phrase} — cần bác sĩ xác nhận."
        )
    elif unmeasured_parts:
        line3 = (
            f"Giả định chưa đo ({', '.join(expected_adapter_reasons)}): "
            f"{'; '.join(unmeasured_parts)}; {housing_phrase}{order_phrase} — cần bác sĩ xác nhận."
        )
    else:
        line3 = (
            f"Thông số đã đo đầu vào: khung mặt nhai xác nhận, cổ xuyên nướu đã đo, "
            f"khoảng mặt nhai đối diện {opp_off:.1f} mm, nửa bề rộng nền hàm {flange_hw:.2f} mm, "
            f"{housing_phrase}{order_phrase} — cần bác sĩ xác nhận."
        )

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a208_UNKNOWN_QC_STATUS
        try:
            _VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a208_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a208_PHI_F06_GUARD_ERROR:
            return _a208_UNKNOWN_QC_STATUS

    return "\n".join(lines)
