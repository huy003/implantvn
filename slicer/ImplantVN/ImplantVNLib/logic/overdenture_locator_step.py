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
