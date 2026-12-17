"""V2-141: Pure-Python chairside wrapper for Multi-Unit Abutment draw-path & screw-clearance QC.

Produces tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON diagnostics
(``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``,
``phi_free=True``) reusing canonical ``ivn.phi_f06_guard`` with zero duplicated regexes and
100% ``ReviewGraph`` immutability.
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
import unicodedata

import numpy as np

from ivn.mua_drawpath_qc import (
    MUA_DRAWPATH_FAILURE_REASON_SET,
    MuaDrawPathError,
    MuaDrawPathQC,
    MuaDrawPathThresholds,
    MuaSiteSpec,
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
    "MuaDrawPathStepError",
    "mua_drawpath_diagnostics",
]

# Pin canonical guards, types, and schema field sets at import time so post-import monkeypatching
# on ivn.mua_drawpath_qc or ivn.phi_f06_guard cannot bypass verification or forge a PASS.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_ALLOWED_REASONS: FrozenSet[str] = frozenset(MUA_DRAWPATH_FAILURE_REASON_SET)
_ReviewGraph = ReviewGraph
_MuaDrawPathQC = MuaDrawPathQC
_MuaSiteSpec = MuaSiteSpec
_MuaDrawPathThresholds = MuaDrawPathThresholds

_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaDrawPathQC))
_SITE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaSiteSpec))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaDrawPathThresholds))
_MAX_SITES = 64
_MAX_COORD_MM = 1.0e5
_MAX_GEOM_MM = 1.0e4
_MAX_DERIVED_COORD_MM = _MAX_COORD_MM + _MAX_GEOM_MM
_MAX_METRIC_MM = 4.0 * (_MAX_COORD_MM + _MAX_GEOM_MM)
_UNIT_TOL = 1.0e-6
_METRIC_TOL = 1.0e-12
_DRAW_PATH_OPT_TOL = 1.0e-11
_DRAW_PATH_PREF_TOL = 1.0e-12

# Unicode dash/minus variants normalized to ASCII '-' (synced with ivn.phi_f06_guard._DASH_MAP).
_SITE_ID_DASH_MAP: Dict[int, str] = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}


class MuaDrawPathStepError(ValueError):
    """Fail-closed validation error in chairside MUA draw-path diagnostics wrapper."""


def _step_normalize_site_id_key(sid: str) -> str:
    return unicodedata.normalize("NFKC", sid).translate(_SITE_ID_DASH_MAP)


def _clean_tag(value: Any, field_name: str) -> str:
    try:
        return _validate_clean_identifier(value, field_name=field_name, max_len=128, allow_iso_utc=False)
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value) or abs(value) > max_abs:
        raise MuaDrawPathStepError(f"{name}: expected finite exact float within valid bound")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise MuaDrawPathStepError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _verify_point3(raw: Any, name: str, *, max_abs: float = _MAX_COORD_MM) -> List[float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise MuaDrawPathStepError(f"{name}: expected 3-tuple of exact floats")
    return [_exact_float(raw[i], f"{name}[{i}]", max_abs=max_abs) for i in range(3)]


def _verify_unit3(raw: Any, name: str) -> List[float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise MuaDrawPathStepError(f"{name}: expected 3-tuple of exact unit floats")
    vals = [_exact_float(raw[i], f"{name}[{i}]", max_abs=2.0) for i in range(3)]
    nrm = math.hypot(vals[0], vals[1], vals[2])
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise MuaDrawPathStepError(f"{name}: not unit length")
    return vals


def _step_boundary_tol(threshold: float) -> float:
    return 1.0e-9 * max(1.0, abs(float(threshold)))


def _step_unit_angle_rad(u: np.ndarray, v: np.ndarray) -> float:
    d_minus = u - v
    d_plus = u + v
    n_minus = math.hypot(float(d_minus[0]), float(d_minus[1]), float(d_minus[2]))
    n_plus = math.hypot(float(d_plus[0]), float(d_plus[1]), float(d_plus[2]))
    return 2.0 * math.atan2(n_minus, n_plus)


def _step_two_pass_mean(pts: np.ndarray) -> np.ndarray:
    c0 = np.mean(pts, axis=0, dtype=np.float64)
    return c0 + np.mean(pts - c0, axis=0, dtype=np.float64)


def _step_rodrigues_rotate_axis(
    implant_axis: np.ndarray,
    angle_deg: float,
    azimuth_dir: Optional[np.ndarray],
) -> np.ndarray:
    if angle_deg == 0.0:
        return implant_axis.copy()
    if azimuth_dir is None:
        raise MuaDrawPathStepError("mua_azimuth_dir_lps required for angled MUA")
    proj = float(np.dot(azimuth_dir, implant_axis))
    t_perp = azimuth_dir - proj * implant_axis
    t_nrm = math.hypot(float(t_perp[0]), float(t_perp[1]), float(t_perp[2]))
    if not math.isfinite(t_nrm) or t_nrm <= 1.0e-6:
        raise MuaDrawPathStepError("mua_azimuth_dir_lps collinear with implant_axis_lps")
    t_hat = t_perp / t_nrm
    k_vec = np.cross(implant_axis, t_hat)
    k_nrm = math.hypot(float(k_vec[0]), float(k_vec[1]), float(k_vec[2]))
    if not math.isfinite(k_nrm) or k_nrm <= 1.0e-9:
        raise MuaDrawPathStepError("Degenerate Rodrigues axis for MUA rotation")
    k_hat = k_vec / k_nrm
    theta = math.radians(angle_deg)
    c_t = math.cos(theta)
    s_t = math.sin(theta)
    rot = implant_axis * c_t + np.cross(k_hat, implant_axis) * s_t + k_hat * float(np.dot(k_hat, implant_axis)) * (1.0 - c_t)
    r_nrm = math.hypot(float(rot[0]), float(rot[1]), float(rot[2]))
    if not math.isfinite(r_nrm) or r_nrm <= 1.0e-12:
        raise MuaDrawPathStepError("Degenerate rotated MUA axis")
    return rot / r_nrm


def _step_segment_segment_distance_3d(
    p0: np.ndarray,
    d0: np.ndarray,
    len0: float,
    p1: np.ndarray,
    d1: np.ndarray,
    len1: float,
) -> float:
    """Local cancellation-free 3D segment-segment distance immune to core module monkeypatching."""
    w = p0 - p1
    d0_sq = float(np.dot(d0, d0))
    d1_sq = float(np.dot(d1, d1))
    dist = math.inf

    c_vec = np.cross(d0, d1)
    sin_th = math.hypot(float(c_vec[0]), float(c_vec[1]), float(c_vec[2]))
    if sin_th > 1.0e-15:
        n_hat = c_vec / sin_th
        e0 = np.cross(d1, n_hat)
        e1 = np.cross(d0, n_hat)
        s = -float(np.dot(w, e0)) / sin_th
        t = -float(np.dot(w, e1)) / sin_th
        if 0.0 <= s <= len0 and 0.0 <= t <= len1:
            df = w + s * d0 - t * d1
            dist = math.hypot(float(df[0]), float(df[1]), float(df[2]))
        if d1_sq > 0.0:
            sc = min(len0, max(0.0, s))
            tc = min(len1, max(0.0, float(np.dot(w + sc * d0, d1)) / d1_sq))
            df = w + sc * d0 - tc * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
        if d0_sq > 0.0:
            tc = min(len1, max(0.0, t))
            sc = min(len0, max(0.0, float(np.dot(tc * d1 - w, d0)) / d0_sq))
            df = w + sc * d0 - tc * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd

    for cs in (0.0, len0):
        for ct in (0.0, len1):
            df = w + cs * d0 - ct * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
    if d1_sq > 0.0:
        for cs in (0.0, len0):
            ct = min(len1, max(0.0, float(np.dot(w + cs * d0, d1)) / d1_sq))
            df = w + cs * d0 - ct * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
    if d0_sq > 0.0:
        for ct in (0.0, len1):
            cs = min(len0, max(0.0, float(np.dot(ct * d1 - w, d0)) / d0_sq))
            df = w + cs * d0 - ct * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
    return dist


def _step_solve_minimax_spherical_cap(unit_axes: List[np.ndarray]) -> Tuple[np.ndarray, float]:
    """Local vectorized exact minimax spherical-cap solver immune to core module monkeypatching."""
    # Even a near-duplicate can be the outermost endpoint of the diameter.
    u_mat = np.unique(np.asarray(unit_axes, dtype=np.float64), axis=0)
    m = len(u_mat)
    if m == 1:
        return u_mat[0].copy(), 0.0

    # Half the diameter is a lower bound. If the pair attains it, its midpoint
    # is unique even when a tilted interior axis has the same rounded score.
    i2, j2 = np.triu_indices(m, k=1)
    minus = u_mat[i2] - u_mat[j2]
    plus = u_mat[i2] + u_mat[j2]
    half_angles = np.arctan2(np.linalg.norm(minus, axis=1), np.linalg.norm(plus, axis=1))
    far = int(np.argmax(half_angles))
    half_angle = float(half_angles[far])
    hemisphere_limit = 0.5 * math.pi - 1.0e-9
    if half_angle >= hemisphere_limit:
        raise MuaDrawPathStepError("MUA prosthetic axes do not lie within an open hemisphere")
    midpoint = plus[far]
    if half_angle > math.pi / 4:
        # Remove length roundoff amplified by a nearly antipodal sum.
        chord = minus[far]
        midpoint = midpoint - chord * (np.dot(midpoint, chord) / np.dot(chord, chord))
    midpoint = midpoint / np.linalg.norm(midpoint)
    radius = max(_step_unit_angle_rad(u, midpoint) for u in u_mat)
    roundoff = 16.0 * np.finfo(np.float64).eps
    if radius < hemisphere_limit and radius <= half_angle + roundoff:
        return midpoint, radius

    # Otherwise the minimum requires an acute triangle with all three
    # vertices on the enclosing boundary. Keep its indices through filtering.
    cand_batches: List[np.ndarray] = []
    support_batches: List[np.ndarray] = []
    if m >= 3:
        i_parts: List[np.ndarray] = []
        j_parts: List[np.ndarray] = []
        k_parts: List[np.ndarray] = []
        for i in range(m - 2):
            jj, kk = np.triu_indices(m - i - 1, k=1)
            i_parts.append(np.full(jj.shape[0], i, dtype=np.intp))
            j_parts.append(jj + (i + 1))
            k_parts.append(kk + (i + 1))
        ti = np.concatenate(i_parts)
        tj = np.concatenate(j_parts)
        tk = np.concatenate(k_parts)

        ui = u_mat[ti]
        uj = u_mat[tj]
        uk = u_mat[tk]
        e_ij = uj - ui
        e_ik = uk - ui
        e_jk = uk - uj
        d_i = np.sum(e_ij * e_ik, axis=1)
        d_j = -np.sum(e_ij * e_jk, axis=1)
        d_k = np.sum(e_ik * e_jk, axis=1)
        acute = (d_i > 0.0) & (d_j > 0.0) & (d_k > 0.0)
        if np.any(acute):
            ui = ui[acute]
            uj = uj[acute]
            uk = uk[acute]
            l_ij = np.linalg.norm(e_ij[acute], axis=1)
            l_ik = np.linalg.norm(e_ik[acute], axis=1)
            l_jk = np.linalg.norm(e_jk[acute], axis=1)
            max_edge = np.maximum(l_ij, np.maximum(l_ik, l_jk))
            min_edge = np.minimum(l_ij, np.minimum(l_ik, l_jk))
            nondeg = min_edge > 1.0e-15
            if np.any(nondeg):
                ui, uj, uk = ui[nondeg], uj[nondeg], uk[nondeg]
                l_ij, l_ik, l_jk = l_ij[nondeg], l_ik[nondeg], l_jk[nondeg]
                max_edge = max_edge[nondeg]
                triples = np.column_stack((ti, tj, tk))[acute][nondeg]

                v0 = ui.copy()
                v1 = uj.copy()
                v2_arr = uk.copy()
                m_ik = (l_ik >= l_jk) & (l_ik >= l_ij)
                v0[m_ik] = uj[m_ik]
                v1[m_ik] = uk[m_ik]
                v2_arr[m_ik] = ui[m_ik]
                m_ij = (l_ij > l_jk) & (l_ij > l_ik)
                v0[m_ij] = uk[m_ij]
                v1[m_ij] = ui[m_ij]
                v2_arr[m_ij] = uj[m_ij]

                small_mask = max_edge < 0.25
                if np.any(small_mask):
                    s0, s1, s2 = v0[small_mask], v1[small_mask], v2_arr[small_mask]
                    m_sum = s0 + s1 + s2
                    m_nrm = np.linalg.norm(m_sum, axis=1)
                    ok_m = m_nrm > 1.0e-12
                    if np.any(ok_m):
                        s0, s1, s2 = s0[ok_m], s1[ok_m], s2[ok_m]
                        m_sum = m_sum[ok_m]
                        m_hat = m_sum / m_nrm[ok_m, None]
                        e_ref = s2 - s1
                        t1 = e_ref - np.sum(e_ref * m_hat, axis=1)[:, None] * m_hat
                        t1_n = np.linalg.norm(t1, axis=1)
                        ok_t = t1_n > 1.0e-15
                        if np.any(ok_t):
                            s0, s1, s2 = s0[ok_t], s1[ok_t], s2[ok_t]
                            m_hat = m_hat[ok_t]
                            m_sum = m_sum[ok_t]
                            b1 = t1[ok_t] / t1_n[ok_t, None]
                            b2 = np.cross(m_hat, b1)

                            d0 = s0 - m_hat
                            d1 = s1 - m_hat
                            d2 = s2 - m_hat
                            den0 = 2.0 - 0.5 * np.sum(d0 * d0, axis=1)
                            den1 = 2.0 - 0.5 * np.sum(d1 * d1, axis=1)
                            den2 = 2.0 - 0.5 * np.sum(d2 * d2, axis=1)
                            x0p = np.sum(d0 * b1, axis=1) / den0
                            y0p = np.sum(d0 * b2, axis=1) / den0
                            x1p = np.sum(d1 * b1, axis=1) / den1
                            y1p = np.sum(d1 * b2, axis=1) / den1
                            x2p = np.sum(d2 * b1, axis=1) / den2
                            y2p = np.sum(d2 * b2, axis=1) / den2

                            ax_v = x1p - x0p
                            ay_v = y1p - y0p
                            bx_v = x2p - x0p
                            by_v = y2p - y0p
                            det = 2.0 * (ax_v * by_v - ay_v * bx_v)
                            a2 = ax_v * ax_v + ay_v * ay_v
                            b2sq = bx_v * bx_v + by_v * by_v
                            ok_det = np.abs(det) > 1.0e-12 * np.sqrt(a2 * b2sq)
                            if np.any(ok_det):
                                ax_v, ay_v = ax_v[ok_det], ay_v[ok_det]
                                bx_v, by_v = bx_v[ok_det], by_v[ok_det]
                                a2, b2sq, det = a2[ok_det], b2sq[ok_det], det[ok_det]
                                x0p, y0p = x0p[ok_det], y0p[ok_det]
                                b1, b2, m_hat, m_sum = (
                                    b1[ok_det],
                                    b2[ok_det],
                                    m_hat[ok_det],
                                    m_sum[ok_det],
                                )
                                ox = (a2 * by_v - b2sq * ay_v) / det
                                oy = (b2sq * ax_v - a2 * bx_v) / det
                                xc = x0p + ox
                                yc = y0p + oy
                                r2 = ox * ox + oy * oy
                                c_tilde = (
                                    (2.0 * xc)[:, None] * b1
                                    + (2.0 * yc)[:, None] * b2
                                    + (1.0 - xc * xc - yc * yc + r2)[:, None] * m_hat
                                )
                                cn = np.linalg.norm(c_tilde, axis=1)
                                ok_c = cn > 1.0e-15
                                if np.any(ok_c):
                                    c_hat = c_tilde[ok_c] / cn[ok_c, None]
                                    flip = np.sum(c_hat * m_sum[ok_c], axis=1) < 0.0
                                    c_hat[flip] = -c_hat[flip]
                                    cand_batches.append(c_hat)
                                    rows = np.flatnonzero(small_mask)[ok_m][ok_t][ok_det][ok_c]
                                    support_batches.append(triples[rows])

                large_mask = ~small_mask
                if np.any(large_mask):
                    l0, l1, l2 = v0[large_mask], v1[large_mask], v2_arr[large_mask]
                    e1 = l1 - l0
                    e2 = l2 - l0
                    e1u = e1 / np.linalg.norm(e1, axis=1)[:, None]
                    e2u = e2 / np.linalg.norm(e2, axis=1)[:, None]
                    cr = np.cross(e1u, e2u)
                    cn = np.linalg.norm(cr, axis=1)
                    ok_c = cn > 1.0e-12
                    if np.any(ok_c):
                        c_hat = cr[ok_c] / cn[ok_c, None]
                        tri_sum = l0[ok_c] + l1[ok_c] + l2[ok_c]
                        flip = np.sum(c_hat * tri_sum, axis=1) < 0.0
                        c_hat[flip] = -c_hat[flip]
                        cand_batches.append(c_hat)
                        support_batches.append(triples[large_mask][ok_c])

    if not cand_batches:
        raise MuaDrawPathStepError("No supported open-hemisphere draw path")
    cands = np.vstack(cand_batches)
    supports = np.vstack(support_batches)
    n_cands = cands.shape[0]
    chunk = 4096

    # Compare chord lengths directly to retain precision for tiny cones.
    # An interior triangle can tie the minimax score but cannot support it.
    supported = np.empty(n_cands, dtype=bool)
    for start in range(0, n_cands, chunk):
        end = min(n_cands, start + chunk)
        diff = cands[start:end, None, :] - u_mat[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        boundary = np.take_along_axis(d2, supports[start:end], axis=1)
        gap = np.sqrt(np.max(d2, axis=1)) - np.sqrt(np.min(boundary, axis=1))
        supported[start:end] = gap <= roundoff

    keep_idx = np.flatnonzero(supported)
    if not keep_idx.size:
        raise MuaDrawPathStepError("No supported open-hemisphere draw path")
    c_keep = cands[keep_idx]

    n_keep = c_keep.shape[0]
    max_angs = np.empty(n_keep, dtype=np.float64)
    for start in range(0, n_keep, chunk):
        end = min(n_keep, start + chunk)
        dm = c_keep[start:end, None, :] - u_mat[None, :, :]
        dp = c_keep[start:end, None, :] + u_mat[None, :, :]
        angs = 2.0 * np.arctan2(np.linalg.norm(dm, axis=2), np.linalg.norm(dp, axis=2))
        max_angs[start:end] = np.max(angs, axis=1)

    best_pos = int(np.argmin(max_angs))
    best_ang = float(max_angs[best_pos])
    best_cand = c_keep[best_pos]

    if not math.isfinite(best_ang) or best_ang >= hemisphere_limit:
        raise MuaDrawPathStepError("MUA prosthetic axes do not lie within an open hemisphere")

    dists_to_best = np.linalg.norm(c_keep - best_cand[None, :], axis=1)
    near_mask = (max_angs <= best_ang + 1.0e-14) & (dists_to_best <= 1.0e-12)
    if np.any(near_mask):
        avg = np.sum(c_keep[near_mask], axis=0)
        an = math.hypot(float(avg[0]), float(avg[1]), float(avg[2]))
        if an > 0.5:
            d_opt = avg / an
            d_ang = max(_step_unit_angle_rad(u, d_opt) for u in u_mat)
            if d_ang <= best_ang + 1.0e-14:
                return d_opt, d_ang

    return best_cand.copy(), best_ang


def _step_evaluate_failure_reasons(
    *,
    max_site_div: float,
    max_pair_div: float,
    min_edge_clear: float,
    min_drv_clear: float,
    plat_step: float,
    max_arch_span: float,
    thr_dict: Dict[str, Any],
) -> Tuple[str, ...]:
    reasons: List[str] = []
    t_site = float(thr_dict["max_site_divergence_from_draw_path_deg"])
    t_pair = float(thr_dict["max_pairwise_mua_divergence_deg"])
    t_edge = float(thr_dict["min_inter_mua_edge_clearance_mm"])
    t_drv = float(thr_dict["min_screw_driver_clearance_mm"])
    t_step = float(thr_dict["max_platform_plane_step_mm"])
    t_span = float(thr_dict["min_arch_span_mm"])
    if max_site_div > t_site + _step_boundary_tol(t_site):
        reasons.append("DRAW_PATH_DIVERGENCE_EXCEEDED")
    if max_pair_div > t_pair + _step_boundary_tol(t_pair):
        reasons.append("PAIRWISE_MUA_DIVERGENCE_EXCEEDED")
    if min_edge_clear < t_edge - _step_boundary_tol(t_edge):
        reasons.append("MUA_PLATFORM_COLLISION_OR_CROWDING")
    if min_drv_clear < t_drv - _step_boundary_tol(t_drv):
        reasons.append("DRIVER_ACCESS_CONFLICT")
    if plat_step > t_step + _step_boundary_tol(t_step):
        reasons.append("PLATFORM_HEIGHT_STEP_EXCEEDED")
    if max_arch_span < t_span - _step_boundary_tol(t_span):
        reasons.append("ARCH_SPAN_INSUFFICIENT")
    return tuple(reasons)


def _step_independent_recompute(
    site_dicts: List[Dict[str, Any]],
    thr_dict: Dict[str, Any],
    preferred_draw_path_lps: Optional[Tuple[float, float, float]],
) -> Dict[str, Any]:
    """Independent analytical recomputation from verified raw __dict__ fields (monkeypatch-proof)."""
    n = len(site_dicts)
    mua_axes: List[np.ndarray] = []
    mua_plats: List[np.ndarray] = []
    for sd in site_dicts:
        ax_imp = np.asarray(sd["implant_axis_lps"], dtype=np.float64)
        az_raw = sd["mua_azimuth_dir_lps"]
        az_arr = None if az_raw is None else np.asarray(az_raw, dtype=np.float64)
        u_mua = _step_rodrigues_rotate_axis(ax_imp, float(sd["mua_nominal_angle_deg"]), az_arr)
        p_imp = np.asarray(sd["implant_platform_lps"], dtype=np.float64)
        q_mua = p_imp + float(sd["mua_collar_height_mm"]) * u_mua
        if not np.all(np.isfinite(q_mua)):
            raise MuaDrawPathStepError("Computed MUA coronal platform coordinates overflowed float64")
        mua_axes.append(u_mua)
        mua_plats.append(q_mua)

    axes_t = tuple(
        (
            0.0 if float(u[0]) == 0.0 else float(u[0]),
            0.0 if float(u[1]) == 0.0 else float(u[1]),
            0.0 if float(u[2]) == 0.0 else float(u[2]),
        )
        for u in mua_axes
    )
    plats_t = tuple(
        (
            0.0 if float(q[0]) == 0.0 else float(q[0]),
            0.0 if float(q[1]) == 0.0 else float(q[1]),
            0.0 if float(q[2]) == 0.0 else float(q[2]),
        )
        for q in mua_plats
    )

    if n < 2:
        return {
            "mua_axes_lps": axes_t,
            "mua_platforms_lps": plats_t,
            "optimal_draw_path_lps": None,
            "per_site_divergence_deg": (),
            "max_site_divergence_deg": None,
            "max_pairwise_divergence_deg": None,
            "min_inter_mua_edge_clearance_mm": None,
            "min_driver_cylinder_clearance_mm": None,
            "platform_plane_step_mm": None,
            "arch_span_mm": None,
            "status": "FAIL",
            "passed": False,
            "failure_reasons": ("INSUFFICIENT_MUA_SITES",),
        }

    if preferred_draw_path_lps is not None:
        draw_arr = np.asarray(preferred_draw_path_lps, dtype=np.float64)
    else:
        draw_arr, _best_rad = _step_solve_minimax_spherical_cap(mua_axes)

    per_site_divs: List[float] = []
    for u in mua_axes:
        ang_deg = math.degrees(_step_unit_angle_rad(u, draw_arr))
        per_site_divs.append(0.0 if ang_deg == 0.0 else ang_deg)
    max_site_div = max(per_site_divs)

    q_mat = np.vstack(mua_plats)
    q_mean = _step_two_pass_mean(q_mat)
    q_rel = q_mat - q_mean[None, :]
    if not np.all(np.isfinite(q_rel)):
        raise MuaDrawPathStepError("Recentered MUA platform coordinates overflowed float64")

    max_pair_div = 0.0
    min_edge_clear = math.inf
    min_drv_clear = math.inf
    max_arch_span = 0.0

    for i in range(n):
        ui = mua_axes[i]
        qi = q_rel[i]
        ri = float(site_dicts[i]["mua_platform_radius_mm"])
        sri = float(site_dicts[i]["prosthetic_screw_head_radius_mm"])
        dli = float(site_dicts[i]["driver_access_length_mm"])
        for j in range(i + 1, n):
            uj = mua_axes[j]
            qj = q_rel[j]
            rj = float(site_dicts[j]["mua_platform_radius_mm"])
            srj = float(site_dicts[j]["prosthetic_screw_head_radius_mm"])
            dlj = float(site_dicts[j]["driver_access_length_mm"])

            p_div = math.degrees(_step_unit_angle_rad(ui, uj))
            if p_div > max_pair_div:
                max_pair_div = p_div

            delta = qj - qi
            center_d = math.hypot(float(delta[0]), float(delta[1]), float(delta[2]))
            edge_clear = center_d - (ri + rj)
            if edge_clear < min_edge_clear:
                min_edge_clear = edge_clear

            delta_perp = delta - float(np.dot(delta, draw_arr)) * draw_arr
            span_ij = math.hypot(float(delta_perp[0]), float(delta_perp[1]), float(delta_perp[2]))
            if span_ij > max_arch_span:
                max_arch_span = span_ij

            seg_d = _step_segment_segment_distance_3d(qi, ui, dli, qj, uj, dlj)
            drv_clear = seg_d - (sri + srj)
            if drv_clear < min_drv_clear:
                min_drv_clear = drv_clear

    proj_h = q_rel @ draw_arr
    plat_step = float(np.max(proj_h) - np.min(proj_h))
    if plat_step < 0.0:
        plat_step = 0.0

    reasons_t = _step_evaluate_failure_reasons(
        max_site_div=max_site_div,
        max_pair_div=max_pair_div,
        min_edge_clear=min_edge_clear,
        min_drv_clear=min_drv_clear,
        plat_step=plat_step,
        max_arch_span=max_arch_span,
        thr_dict=thr_dict,
    )
    passed = len(reasons_t) == 0
    return {
        "mua_axes_lps": axes_t,
        "mua_platforms_lps": plats_t,
        "optimal_draw_path_lps": (
            0.0 if float(draw_arr[0]) == 0.0 else float(draw_arr[0]),
            0.0 if float(draw_arr[1]) == 0.0 else float(draw_arr[1]),
            0.0 if float(draw_arr[2]) == 0.0 else float(draw_arr[2]),
        ),
        "per_site_divergence_deg": tuple(per_site_divs),
        "max_site_divergence_deg": float(max_site_div),
        "max_pairwise_divergence_deg": float(max_pair_div),
        "min_inter_mua_edge_clearance_mm": float(min_edge_clear),
        "min_driver_cylinder_clearance_mm": float(min_drv_clear),
        "platform_plane_step_mm": float(plat_step),
        "arch_span_mm": float(max_arch_span),
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "failure_reasons": reasons_t,
    }


def mua_drawpath_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON MUA QC summary.

    Independently verifies dataclass identity, ``__dict__`` integrity, governance invariants, and
    recomputes every geometric metric & failure reason locally from persisted ``sites`` and
    ``thresholds`` so monkeypatching ``MuaDrawPathQC.validate`` or private helpers on
    ``ivn.mua_drawpath_qc`` can never forge a ``PASS``.
    NEVER mutates ``review_graph``.
    """
    clean_tag = _clean_tag(case_tag, "case_tag")

    if review_graph is not None:
        if type(review_graph) is not _ReviewGraph:
            raise MuaDrawPathStepError("review_graph must be an exact ReviewGraph instance or None")

    # 1. Strict dataclass dict & non-polymorphic type checks (zero echo)
    try:
        qc_dict = _validate_strict_dataclass_dict(
            qc_result, _QC_FIELDS, label="qc_result", expected_type=_MuaDrawPathQC
        )
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None

    # 2. Class-level validate (defense-in-depth, NOT relied upon alone!)
    try:
        _MuaDrawPathQC.validate(qc_result)
    except (MuaDrawPathError, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise MuaDrawPathStepError("qc_result failed class-level validation (0 echo)") from None

    # 3. Independent monkeypatch-proof verification of governance, specs, and full recomputed geometry
    if type(qc_dict["evidence_tier"]) is not str or qc_dict["evidence_tier"] != "ESTIMATED":
        raise MuaDrawPathStepError("qc_result.evidence_tier must be 'ESTIMATED'")
    if type(qc_dict["review_mode"]) is not str or qc_dict["review_mode"] != "draft_ai":
        raise MuaDrawPathStepError("qc_result.review_mode must be 'draft_ai'")
    if type(qc_dict["requires_doctor_confirmation"]) is not bool or qc_dict["requires_doctor_confirmation"] is not True:
        raise MuaDrawPathStepError("qc_result.requires_doctor_confirmation must be True")

    clean_case_id = _clean_tag(qc_dict["case_id"], "qc_result.case_id")

    thresholds = qc_dict["thresholds"]
    try:
        thr_dict = _validate_strict_dataclass_dict(
            thresholds, _THR_FIELDS, label="qc_result.thresholds", expected_type=_MuaDrawPathThresholds
        )
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None
    try:
        _MuaDrawPathThresholds.validate(thresholds)
    except (MuaDrawPathError, PhiF06GuardError, ValueError, TypeError):
        raise MuaDrawPathStepError("qc_result.thresholds invalid") from None

    # Independent threshold domain check (immune even if MuaDrawPathThresholds.validate is monkeypatched)
    if _exact_float(
        thr_dict["max_site_divergence_from_draw_path_deg"],
        "thresholds.max_site_divergence_from_draw_path_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=90.0,
    ) >= 90.0:
        raise MuaDrawPathStepError("thresholds.max_site_divergence_from_draw_path_deg must be < 90")
    if _exact_float(
        thr_dict["max_pairwise_mua_divergence_deg"],
        "thresholds.max_pairwise_mua_divergence_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=180.0,
    ) >= 180.0:
        raise MuaDrawPathStepError("thresholds.max_pairwise_mua_divergence_deg must be < 180")
    for k_thr in (
        "min_inter_mua_edge_clearance_mm",
        "min_screw_driver_clearance_mm",
        "max_platform_plane_step_mm",
        "min_arch_span_mm",
    ):
        _exact_float(thr_dict[k_thr], f"thresholds.{k_thr}", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)

    pref_draw = qc_dict["preferred_draw_path_lps"]
    if pref_draw is not None:
        _verify_unit3(pref_draw, "qc_result.preferred_draw_path_lps")

    sites = qc_dict["sites"]
    if type(sites) is not tuple or len(sites) > _MAX_SITES:
        raise MuaDrawPathStepError("qc_result.sites must be a tuple of 0..64 MuaSiteSpec")

    seen_nfkc: set[str] = set()
    validated_site_dicts: List[Dict[str, Any]] = []
    for idx, site in enumerate(sites):
        try:
            s_dict = _validate_strict_dataclass_dict(
                site, _SITE_FIELDS, label=f"qc_result.sites[{idx}]", expected_type=_MuaSiteSpec
            )
        except PhiF06GuardError as exc:
            raise MuaDrawPathStepError(str(exc)) from None
        try:
            _MuaSiteSpec.validate(site)
        except (MuaDrawPathError, PhiF06GuardError, ValueError, TypeError):
            raise MuaDrawPathStepError(f"qc_result.sites[{idx}] invalid") from None
        # Independent site domain check (immune even if MuaSiteSpec.validate is monkeypatched)
        sid = _clean_tag(s_dict["site_id"], f"qc_result.sites[{idx}].site_id")
        norm_sid = _step_normalize_site_id_key(sid)
        if norm_sid in seen_nfkc:
            raise MuaDrawPathStepError("qc_result.sites contains duplicate site_id (0 echo)")
        seen_nfkc.add(norm_sid)
        _verify_point3(s_dict["implant_platform_lps"], f"sites[{idx}].implant_platform_lps", max_abs=_MAX_COORD_MM)
        ax_s = _verify_unit3(s_dict["implant_axis_lps"], f"sites[{idx}].implant_axis_lps")
        ang_s = _exact_float(
            s_dict["mua_nominal_angle_deg"],
            f"sites[{idx}].mua_nominal_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if ang_s >= 90.0:
            raise MuaDrawPathStepError(f"sites[{idx}].mua_nominal_angle_deg must be < 90")
        az_s = s_dict["mua_azimuth_dir_lps"]
        if az_s is None:
            if ang_s > 0.0:
                raise MuaDrawPathStepError(f"sites[{idx}].mua_azimuth_dir_lps required for angled MUA")
        else:
            az_v = _verify_unit3(az_s, f"sites[{idx}].mua_azimuth_dir_lps")
            if ang_s > 0.0:
                dot_ax = ax_s[0] * az_v[0] + ax_s[1] * az_v[1] + ax_s[2] * az_v[2]
                px = az_v[0] - dot_ax * ax_s[0]
                py = az_v[1] - dot_ax * ax_s[1]
                pz = az_v[2] - dot_ax * ax_s[2]
                if math.hypot(px, py, pz) <= 1.0e-6:
                    raise MuaDrawPathStepError(f"sites[{idx}].mua_azimuth_dir_lps collinear with implant_axis_lps")
        _exact_float(
            s_dict["mua_collar_height_mm"],
            f"sites[{idx}].mua_collar_height_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        for k_pos in ("mua_platform_radius_mm", "prosthetic_screw_head_radius_mm", "driver_access_length_mm"):
            _exact_float(s_dict[k_pos], f"sites[{idx}].{k_pos}", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM)
        validated_site_dicts.append(s_dict)

    try:
        reasons_t = _validate_closed_failure_reasons(
            qc_dict["failure_reasons"], _ALLOWED_REASONS, field_name="qc_result.failure_reasons"
        )
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None

    if type(qc_dict["passed"]) is not bool:
        raise MuaDrawPathStepError("qc_result.passed must be exact bool")
    if type(qc_dict["status"]) is not str or qc_dict["status"] not in ("PASS", "FAIL"):
        raise MuaDrawPathStepError("qc_result.status must be 'PASS' or 'FAIL'")

    # 4. Local independent geometry recomputation (100% immune to ivn.mua_drawpath_qc monkeypatching)
    try:
        exp = _step_independent_recompute(validated_site_dicts, thr_dict, pref_draw)
    except MuaDrawPathStepError:
        raise
    except (MuaDrawPathError, ValueError, TypeError):
        raise MuaDrawPathStepError("qc_result geometry recomputation failed") from None

    if (
        qc_dict["status"] != exp["status"]
        or qc_dict["passed"] is not exp["passed"]
        or reasons_t != exp["failure_reasons"]
    ):
        raise MuaDrawPathStepError("qc_result verdict contradicts recomputed geometry")

    got_axes = qc_dict["mua_axes_lps"]
    if type(got_axes) is not tuple or len(got_axes) != len(exp["mua_axes_lps"]):
        raise MuaDrawPathStepError("qc_result.mua_axes_lps length or type mismatch")
    for idx, (ga, ea) in enumerate(zip(got_axes, exp["mua_axes_lps"])):
        gv = _verify_unit3(ga, f"qc_result.mua_axes_lps[{idx}]")
        if math.hypot(gv[0] - ea[0], gv[1] - ea[1], gv[2] - ea[2]) > _METRIC_TOL:
            raise MuaDrawPathStepError(f"qc_result.mua_axes_lps[{idx}] contradicts site specification")

    got_plats = qc_dict["mua_platforms_lps"]
    if type(got_plats) is not tuple or len(got_plats) != len(exp["mua_platforms_lps"]):
        raise MuaDrawPathStepError("qc_result.mua_platforms_lps length or type mismatch")
    for idx, (gp, ep) in enumerate(zip(got_plats, exp["mua_platforms_lps"])):
        pv = _verify_point3(gp, f"qc_result.mua_platforms_lps[{idx}]", max_abs=_MAX_DERIVED_COORD_MM)
        scale_p = max(1.0, math.hypot(ep[0], ep[1], ep[2]))
        if math.hypot(pv[0] - ep[0], pv[1] - ep[1], pv[2] - ep[2]) > _METRIC_TOL * scale_p:
            raise MuaDrawPathStepError(f"qc_result.mua_platforms_lps[{idx}] contradicts site specification")

    if len(sites) < 2:
        for k in (
            "optimal_draw_path_lps",
            "max_site_divergence_deg",
            "max_pairwise_divergence_deg",
            "min_inter_mua_edge_clearance_mm",
            "min_driver_cylinder_clearance_mm",
            "platform_plane_step_mm",
            "arch_span_mm",
        ):
            if qc_dict[k] is not None:
                raise MuaDrawPathStepError(f"qc_result.{k} must be None with < 2 sites")
        if qc_dict["per_site_divergence_deg"] != ():
            raise MuaDrawPathStepError("qc_result.per_site_divergence_deg must be empty with < 2 sites")
        opt_draw_out: Optional[List[float]] = None
    else:
        got_d = _verify_unit3(qc_dict["optimal_draw_path_lps"], "qc_result.optimal_draw_path_lps")
        exp_d = exp["optimal_draw_path_lps"]
        draw_tol = _DRAW_PATH_PREF_TOL if pref_draw is not None else _DRAW_PATH_OPT_TOL
        if math.hypot(got_d[0] - exp_d[0], got_d[1] - exp_d[1], got_d[2] - exp_d[2]) > draw_tol:
            raise MuaDrawPathStepError("qc_result.optimal_draw_path_lps contradicts recomputed draw path")
        opt_draw_out = [float(exp_d[0]), float(exp_d[1]), float(exp_d[2])]

        per_div = qc_dict["per_site_divergence_deg"]
        if type(per_div) is not tuple or len(per_div) != len(sites):
            raise MuaDrawPathStepError("qc_result.per_site_divergence_deg mismatch")
        got_divs: List[float] = []
        for idx, (gd, ed) in enumerate(zip(per_div, exp["per_site_divergence_deg"])):
            dv = _exact_float(gd, f"per_site_divergence_deg[{idx}]", allow_negative=False, allow_zero=True, max_abs=180.0)
            if abs(dv - ed) > _METRIC_TOL * max(1.0, abs(ed)):
                raise MuaDrawPathStepError(f"qc_result.per_site_divergence_deg[{idx}] mismatch")
            got_divs.append(dv)

        got_m: Dict[str, float] = {}
        for field_name, allow_neg, max_bound in (
            ("max_site_divergence_deg", False, 180.0),
            ("max_pairwise_divergence_deg", False, 180.0),
            ("min_inter_mua_edge_clearance_mm", True, _MAX_METRIC_MM),
            ("min_driver_cylinder_clearance_mm", True, _MAX_METRIC_MM),
            ("platform_plane_step_mm", False, _MAX_METRIC_MM),
            ("arch_span_mm", False, _MAX_METRIC_MM),
        ):
            ev = float(exp[field_name])
            gv = _exact_float(
                qc_dict[field_name],
                f"qc_result.{field_name}",
                allow_negative=allow_neg,
                allow_zero=True,
                max_abs=max_bound,
            )
            if abs(gv - ev) > _METRIC_TOL * max(1.0, abs(ev)):
                raise MuaDrawPathStepError(f"qc_result.{field_name} contradicts recomputed geometry")
            got_m[field_name] = gv

        if got_m["max_site_divergence_deg"] != max(got_divs):
            raise MuaDrawPathStepError("qc_result.max_site_divergence_deg must equal exact max(per_site_divergence_deg)")
        if (
            _step_evaluate_failure_reasons(
                max_site_div=got_m["max_site_divergence_deg"],
                max_pair_div=got_m["max_pairwise_divergence_deg"],
                min_edge_clear=got_m["min_inter_mua_edge_clearance_mm"],
                min_drv_clear=got_m["min_driver_cylinder_clearance_mm"],
                plat_step=got_m["platform_plane_step_mm"],
                max_arch_span=got_m["arch_span_mm"],
                thr_dict=thr_dict,
            )
            != exp["failure_reasons"]
        ):
            raise MuaDrawPathStepError("qc_result stored scalar metrics contradict failure_reasons")

    site_rows: List[Dict[str, Any]] = []
    for idx, s_dict in enumerate(validated_site_dicts):
        s_div: Optional[float] = None if len(sites) < 2 else float(exp["per_site_divergence_deg"][idx])
        site_rows.append(
            {
                "site_id": s_dict["site_id"],
                "implant_platform_lps": [float(x) for x in s_dict["implant_platform_lps"]],
                "implant_axis_lps": [float(x) for x in s_dict["implant_axis_lps"]],
                "mua_nominal_angle_deg": float(s_dict["mua_nominal_angle_deg"]),
                "mua_collar_height_mm": float(s_dict["mua_collar_height_mm"]),
                "mua_platform_radius_mm": float(s_dict["mua_platform_radius_mm"]),
                "prosthetic_screw_head_radius_mm": float(s_dict["prosthetic_screw_head_radius_mm"]),
                "driver_access_length_mm": float(s_dict["driver_access_length_mm"]),
                "mua_axis_lps": [float(x) for x in exp["mua_axes_lps"][idx]],
                "mua_platform_lps": [float(x) for x in exp["mua_platforms_lps"][idx]],
                "divergence_from_draw_path_deg": s_div,
            }
        )

    payload: Dict[str, Any] = {
        "diagnostics_kind": "mua_drawpath_qc",
        "case_tag": clean_tag,
        "case_id": clean_case_id,
        "status": exp["status"],
        "passed": exp["passed"],
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "n_sites": len(sites),
        "optimal_draw_path_lps": opt_draw_out,
        "max_site_divergence_deg": None if len(sites) < 2 else float(exp["max_site_divergence_deg"]),
        "max_pairwise_divergence_deg": None if len(sites) < 2 else float(exp["max_pairwise_divergence_deg"]),
        "min_inter_mua_edge_clearance_mm": None if len(sites) < 2 else float(exp["min_inter_mua_edge_clearance_mm"]),
        "min_driver_cylinder_clearance_mm": None if len(sites) < 2 else float(exp["min_driver_cylinder_clearance_mm"]),
        "platform_plane_step_mm": None if len(sites) < 2 else float(exp["platform_plane_step_mm"]),
        "arch_span_mm": None if len(sites) < 2 else float(exp["arch_span_mm"]),
        "thresholds": {
            "max_site_divergence_from_draw_path_deg": float(thr_dict["max_site_divergence_from_draw_path_deg"]),
            "max_pairwise_mua_divergence_deg": float(thr_dict["max_pairwise_mua_divergence_deg"]),
            "min_inter_mua_edge_clearance_mm": float(thr_dict["min_inter_mua_edge_clearance_mm"]),
            "min_screw_driver_clearance_mm": float(thr_dict["min_screw_driver_clearance_mm"]),
            "max_platform_plane_step_mm": float(thr_dict["max_platform_plane_step_mm"]),
            "min_arch_span_mm": float(thr_dict["min_arch_span_mm"]),
        },
        "failure_reasons": list(reasons_t),
        "sites": site_rows,
    }

    try:
        _validate_clean_nested_payload(payload, allow_iso_utc=False)
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None

    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
