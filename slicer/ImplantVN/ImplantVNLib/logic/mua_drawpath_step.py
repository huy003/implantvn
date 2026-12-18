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


# ---------------------------------------------------------------------------
# Wave 26 Slice 2 (#207): Preset loader, multi-implant adapter & chairside formatter
# ---------------------------------------------------------------------------

from collections.abc import (
    Iterable as _a207_Iterable,
    Mapping as _a207_Mapping,
    Sequence as _a207_Sequence,
)
from dataclasses import dataclass as _a207_dataclass
import os as _a207_os
from pathlib import Path as _a207_Path
import stat as _a207_stat
import sys as _a207_sys
from typing import Union as _a207_Union

from ivn.mua_drawpath_qc import evaluate_mua_drawpath_qc as _a207_EVAL_MUA_QC

# Module-load bindings immune to post-import monkeypatching (X-2 / X-3).
_a207_VALIDATE_CLEAN_ID = _validate_clean_identifier
_a207_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a207_JSON_LOADS = json.loads
_a207_JSON_DUMPS = json.dumps
_a207_MUA_ERROR = MuaDrawPathError
_a207_MUA_SITE_SPEC = _MuaSiteSpec
_a207_MUA_THRESHOLDS = _MuaDrawPathThresholds
_a207_MUA_DIAGNOSTICS = mua_drawpath_diagnostics

DEFAULT_MUA_DRAWPATH_QC_PRESET: _a207_Path = (
    _a207_Path(__file__).resolve().parents[4] / "config" / "presets" / "mua_drawpath_qc_ivn.json"
)
_a207_MAX_PRESET_BYTES: int = 65536
_a207_MAX_DISCLAIMER_CHARS: int = 1024
_a207_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a207_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a207_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "assumed_mua_nominal_angle_deg",
        "assumed_mua_collar_height_mm",
        "mua_platform_radius_mm",
        "prosthetic_screw_head_radius_mm",
        "driver_access_length_mm",
    }
)
_a207_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_a207_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a207_MIN_DIRECTION_NORM: float = 1e-12
_a207_COINCIDENT_PLATFORM_TOL_MM: float = 1e-6
_a207_COLLINEAR_AZIMUTH_TOL: float = 1e-6
_a207_MIN_ADAPTER_SITES: int = 1
_a207_MAX_ADAPTER_SITES: int = 16
_a207_MAX_COLLAR_HEIGHT_MM: float = 10.0
_a207_MAX_PLATFORM_RADIUS_MM: float = 20.0
_a207_MAX_DRIVER_LENGTH_MM: float = 200.0
_a207_MISSING_SENTINEL: object = object()

# Canonical Right-to-Left permanent FDI arch ordering.
_a207_MANDIBLE_FDI_ORDER: Dict[int, int] = {
    fdi: idx
    for idx, fdi in enumerate(
        (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)
    )
}
_a207_MAXILLA_FDI_ORDER: Dict[int, int] = {
    fdi: idx
    for idx, fdi in enumerate(
        (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28)
    )
}
_a207_ALLOWED_ORDERING_MODES: FrozenSet[str] = frozenset({"canonical_fdi_arch", "caller_sequence"})

_a207_REASON_COLLAR_UNMEASURED: str = "MUA_COLLAR_HEIGHT_UNMEASURED"
_a207_REASON_ANGLES_UNCONFIRMED: str = "MUA_SITE_ANGLES_UNCONFIRMED"
_a207_UNKNOWN_MUA_QC_STATUS: str = (
    "QC trục lắp và khe hở tua-vít MUA: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__.extend(
    [
        "DEFAULT_MUA_DRAWPATH_QC_PRESET",
        "MuaDrawPathQCPreset",
        "load_mua_drawpath_qc_preset",
        "evaluate_multi_implant_mua_drawpath_qc",
        "format_mua_drawpath_qc_status",
    ]
)


@_a207_dataclass(frozen=True)
class MuaDrawPathQCPreset:
    """Validated chairside preset for multi-implant MUA draw-path & screw-clearance QC."""

    schema_version: int
    preset_id: str
    preset_source: str
    thresholds: MuaDrawPathThresholds
    assumed_mua_nominal_angle_deg: float
    assumed_mua_collar_height_mm: float
    mua_platform_radius_mm: float
    prosthetic_screw_head_radius_mm: float
    driver_access_length_mm: float
    disclaimer_vi: str
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True


def _a207_clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _a207_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a207_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a207_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a207_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a207_reject_non_finite_preset_constant(_token: str) -> Any:
    raise MuaDrawPathStepError("mua_drawpath_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a207_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a207_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    min_value: float = 0.0,
    max_value: float,
    strict_upper: bool = False,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: NUMERIC_OVERFLOW") from None
    if not math.isfinite(fv):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and math.copysign(1.0, fv) < 0.0:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: NEGATIVE_ZERO_REJECTED")
    if (fv >= max_value) if strict_upper else (fv > max_value):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < min_value:
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: PARAMETER_BELOW_MIN")
    else:
        if fv <= 0.0 or fv < min_value:
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: NON_POSITIVE_OR_BELOW_MIN")
    return _a207_clean_zero(fv)


def _a207_has_forbidden_prose_char(text: str) -> bool:
    return ("/" in text) or ("\\" in text) or ("\u00b5" in text) or ("\u03bc" in text)


def _a207_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a207_MAX_DISCLAIMER_CHARS:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: DISCLAIMER_TOO_LONG")
    if _a207_has_forbidden_prose_char(value):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        return _a207_VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a207_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a207_PHI_F06_GUARD_ERROR:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _a207_is_macos_root_alias(path: _a207_Path) -> bool:
    return _a207_sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a207_assert_not_symlink_or_junction(cur: _a207_Path) -> None:
    if _a207_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a207_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a207_os.lstat(cur)
    except MuaDrawPathStepError:
        raise
    except OSError:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _a207_stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _a207_WINDOWS_SYMLINK_REPARSE_TAGS:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: SYMLINK_PATH_REJECTED")


def _a207_assert_no_symlink_chain(path: _a207_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a207_Path] = None
        for part in path.parts:
            cur = _a207_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a207_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a207_Path.cwd() / path
        except OSError:
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a207_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a207_assert_not_symlink_or_junction(cur_abs)


def _a207_read_regular_preset_text(path: _a207_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with TOCTOU inode checks."""
    _a207_assert_no_symlink_chain(path)
    try:
        lst = _a207_os.lstat(path)
    except OSError:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a207_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a207_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a207_stat.S_ISREG(lst.st_mode)
    ):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a207_MAX_PRESET_BYTES:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a207_os.lstat(resolved)
    except OSError:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a207_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a207_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a207_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a207_MAX_PRESET_BYTES:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a207_os.O_RDONLY | getattr(_a207_os, "O_NOFOLLOW", 0)
    try:
        fd = _a207_os.open(_a207_os.fspath(path), flags)
    except OSError:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a207_os.fstat(fd)
        if (
            not _a207_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a207_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a207_os.read(fd, _a207_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a207_MAX_PRESET_BYTES:
                raise MuaDrawPathStepError("mua_drawpath_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except MuaDrawPathStepError:
        raise
    except OSError:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a207_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_UTF8") from None


def load_mua_drawpath_qc_preset(
    preset_path: Optional[_a207_Union[_a207_Path, str, _a207_os.PathLike]] = None,
) -> MuaDrawPathQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/mua_drawpath_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_MUA_DRAWPATH_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: EMPTY_PRESET_PATH")
        path = _a207_Path(preset_path)
    elif isinstance(preset_path, _a207_os.PathLike):
        try:
            raw_fspath = _a207_os.fspath(preset_path)
        except (TypeError, ValueError):
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise MuaDrawPathStepError("mua_drawpath_qc_preset: EMPTY_PRESET_PATH")
        path = _a207_Path(raw_fspath)
    else:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_PRESET_PATH")

    text = _a207_read_regular_preset_text(path)
    try:
        raw = _a207_JSON_LOADS(
            text,
            parse_constant=_a207_reject_non_finite_preset_constant,
            object_pairs_hook=_a207_reject_duplicate_preset_keys,
        )
    except MuaDrawPathStepError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError, TypeError):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a207_PRESET_TOP_KEYS:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a207_is_valid_preset_token(preset_id):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _a207_VALIDATE_CLEAN_ID(
            preset_id,
            field_name="preset_id",
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a207_PHI_F06_GUARD_ERROR:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a207_ALLOWED_PRESET_SOURCES:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a207_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a207_PRESET_ASSUMPTIONS_KEYS:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    assumed_angle = _a207_preset_exact_float(
        assumptions["assumed_mua_nominal_angle_deg"],
        allow_zero=True,
        min_value=0.0,
        max_value=90.0,
        strict_upper=True,
    )
    if assumed_angle != 0.0:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: ASSUMED_MUA_ANGLE_MUST_BE_ZERO")

    assumed_collar = _a207_preset_exact_float(
        assumptions["assumed_mua_collar_height_mm"],
        allow_zero=False,
        min_value=0.0,
        max_value=_a207_MAX_COLLAR_HEIGHT_MM,
    )
    plat_r = _a207_preset_exact_float(
        assumptions["mua_platform_radius_mm"],
        allow_zero=False,
        min_value=0.0,
        max_value=_a207_MAX_PLATFORM_RADIUS_MM,
    )
    screw_r = _a207_preset_exact_float(
        assumptions["prosthetic_screw_head_radius_mm"],
        allow_zero=False,
        min_value=0.0,
        max_value=_a207_MAX_PLATFORM_RADIUS_MM,
    )
    if screw_r >= plat_r:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: SCREW_HEAD_RADIUS_NOT_LESS_THAN_PLATFORM")
    drv_len = _a207_preset_exact_float(
        assumptions["driver_access_length_mm"],
        allow_zero=False,
        min_value=0.0,
        max_value=_a207_MAX_DRIVER_LENGTH_MM,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_PARAMETERS_SECTION")

    max_site_div = _a207_preset_exact_float(
        params["max_site_divergence_from_draw_path_deg"],
        allow_zero=True,
        min_value=0.0,
        max_value=90.0,
        strict_upper=True,
    )
    max_pair_div = _a207_preset_exact_float(
        params["max_pairwise_mua_divergence_deg"],
        allow_zero=True,
        min_value=0.0,
        max_value=180.0,
        strict_upper=True,
    )
    min_edge = _a207_preset_exact_float(
        params["min_inter_mua_edge_clearance_mm"],
        allow_zero=True,
        min_value=0.0,
        max_value=_MAX_GEOM_MM,
    )
    min_drv = _a207_preset_exact_float(
        params["min_screw_driver_clearance_mm"],
        allow_zero=True,
        min_value=0.0,
        max_value=_MAX_GEOM_MM,
    )
    max_step = _a207_preset_exact_float(
        params["max_platform_plane_step_mm"],
        allow_zero=True,
        min_value=0.0,
        max_value=_MAX_GEOM_MM,
    )
    min_span = _a207_preset_exact_float(
        params["min_arch_span_mm"],
        allow_zero=True,
        min_value=0.0,
        max_value=_MAX_GEOM_MM,
    )

    try:
        thresholds = _a207_MUA_THRESHOLDS(
            max_site_divergence_from_draw_path_deg=max_site_div,
            max_pairwise_mua_divergence_deg=max_pair_div,
            min_inter_mua_edge_clearance_mm=min_edge,
            min_screw_driver_clearance_mm=min_drv,
            max_platform_plane_step_mm=max_step,
            min_arch_span_mm=min_span,
        )
    except (_a207_MUA_ERROR, MuaDrawPathStepError, _a207_PHI_F06_GUARD_ERROR, ValueError, TypeError):
        raise MuaDrawPathStepError("mua_drawpath_qc_preset: INVALID_THRESHOLDS") from None

    return MuaDrawPathQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_mua_nominal_angle_deg=assumed_angle,
        assumed_mua_collar_height_mm=assumed_collar,
        mua_platform_radius_mm=plat_r,
        prosthetic_screw_head_radius_mm=screw_r,
        driver_access_length_mm=drv_len,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a207_coerce_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy real scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise MuaDrawPathStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float):
        is_np_scalar = (
            (vtype.__module__ == "numpy" or vtype.__module__.startswith("numpy."))
            and vtype.__name__ in _a207_ALLOWED_SCALAR_TYPE_NAMES
            and getattr(np, vtype.__name__, None) is vtype
        )
        if not is_np_scalar:
            raise MuaDrawPathStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise MuaDrawPathStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not math.isfinite(fv):
        raise MuaDrawPathStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _a207_clean_zero(fv)


def _a207_coerce_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce duck-typed 3-vector (tuple, list, or 1D non-bool ndarray) into plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif vtype is np.ndarray:
        if value.ndim != 1 or value.shape != (3,) or value.dtype == bool or value.dtype.kind not in ("i", "u", "f"):
            raise MuaDrawPathStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()
        if type(raw_seq) is not list:
            raise MuaDrawPathStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise MuaDrawPathStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise MuaDrawPathStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a207_coerce_float(raw_seq[0], code_prefix),
        _a207_coerce_float(raw_seq[1], code_prefix),
        _a207_coerce_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise MuaDrawPathStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a207_normalize_dir(vec: Tuple[float, float, float], code_prefix: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization rejecting norms <= 1e-12."""
    m = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    if not math.isfinite(m) or m <= 0.0:
        raise MuaDrawPathStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = vec[0] / m, vec[1] / m, vec[2] / m
    sn = math.hypot(sx, sy, sz)
    if not math.isfinite(sn) or sn <= 0.0:
        raise MuaDrawPathStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    if m * sn <= _a207_MIN_DIRECTION_NORM:
        raise MuaDrawPathStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = sx / sn, sy / sn, sz / sn
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise MuaDrawPathStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (_a207_clean_zero(ux), _a207_clean_zero(uy), _a207_clean_zero(uz))


def _a207_extract_site_entry(entry: Any) -> Tuple[Any, Any]:
    if type(entry) in (tuple, list):
        if len(entry) != 2:
            raise MuaDrawPathStepError("sites: INVALID_SITE_ENTRY")
        raw_id, pose = entry[0], entry[1]
    elif entry is not None and getattr(entry, "pose", _a207_MISSING_SENTINEL) is not _a207_MISSING_SENTINEL:
        raw_id = getattr(entry, "fdi", _a207_MISSING_SENTINEL)
        if raw_id is _a207_MISSING_SENTINEL or raw_id is None:
            raw_id = getattr(entry, "site_id", _a207_MISSING_SENTINEL)
        pose = getattr(entry, "pose")
    elif entry is not None and getattr(entry, "platform_lps", _a207_MISSING_SENTINEL) is not _a207_MISSING_SENTINEL:
        raw_id = getattr(entry, "fdi", _a207_MISSING_SENTINEL)
        if raw_id is _a207_MISSING_SENTINEL or raw_id is None:
            raw_id = getattr(entry, "site_id", _a207_MISSING_SENTINEL)
        pose = entry
    else:
        raise MuaDrawPathStepError("sites: INVALID_SITE_ENTRY")

    if raw_id is _a207_MISSING_SENTINEL or pose is None:
        raise MuaDrawPathStepError("sites: INVALID_SITE_ENTRY")
    return raw_id, pose


def _a207_lookup_site_key(
    key: Any,
    fdi_to_idx: Dict[int, int],
    id_to_idx: Dict[str, int],
    code_prefix: str,
) -> int:
    if type(key) is int:
        idx_opt = fdi_to_idx.get(key)
    elif type(key) is str:
        try:
            clean_key = _a207_VALIDATE_CLEAN_ID(
                key,
                field_name="site_key",
                max_len=128,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a207_PHI_F06_GUARD_ERROR:
            raise MuaDrawPathStepError(f"{code_prefix}: INVALID_SITE_KEY") from None
        idx_opt = id_to_idx.get(clean_key)
    else:
        raise MuaDrawPathStepError(f"{code_prefix}: INVALID_SITE_KEY")
    if idx_opt is None:
        raise MuaDrawPathStepError(f"{code_prefix}: UNKNOWN_SITE_KEY")
    return idx_opt


def _a207_resolve_per_site_floats(
    raw_input: Any,
    parsed_sites: List[Dict[str, Any]],
    *,
    code_prefix: str,
    allow_zero: bool,
    max_value: float,
    strict_upper: bool = False,
) -> List[float]:
    n = len(parsed_sites)
    fdi_to_idx: Dict[int, int] = {}
    id_to_idx: Dict[str, int] = {}
    for idx, rec in enumerate(parsed_sites):
        if rec["fdi"] is not None:
            fdi_to_idx[rec["fdi"]] = idx
        id_to_idx[rec["site_id"]] = idx

    def _validate_val(v: Any) -> float:
        fv = _a207_coerce_float(v, code_prefix)
        if allow_zero:
            if fv < 0.0:
                raise MuaDrawPathStepError(f"{code_prefix}: OUT_OF_RANGE")
        else:
            if fv <= 0.0:
                raise MuaDrawPathStepError(f"{code_prefix}: OUT_OF_RANGE")
        if (fv >= max_value) if strict_upper else (fv > max_value):
            raise MuaDrawPathStepError(f"{code_prefix}: OUT_OF_RANGE")
        return fv

    if isinstance(raw_input, _a207_Mapping):
        if len(raw_input) != n:
            raise MuaDrawPathStepError(f"{code_prefix}: SITE_COUNT_MISMATCH")
        resolved: Dict[int, float] = {}
        for key, raw_v in raw_input.items():
            idx_val = _a207_lookup_site_key(key, fdi_to_idx, id_to_idx, code_prefix)
            if idx_val in resolved:
                raise MuaDrawPathStepError(f"{code_prefix}: DUPLICATE_SITE_KEY")
            resolved[idx_val] = _validate_val(raw_v)
        if len(resolved) != n:
            raise MuaDrawPathStepError(f"{code_prefix}: MISSING_SITE_ENTRY")
        return [resolved[i] for i in range(n)]

    if type(raw_input) in (tuple, list):
        if len(raw_input) != n:
            raise MuaDrawPathStepError(f"{code_prefix}: LENGTH_MISMATCH")
        return [_validate_val(v) for v in raw_input]

    raise MuaDrawPathStepError(f"{code_prefix}: INVALID_TYPE")


def _a207_resolve_per_site_azimuths(
    raw_input: Any,
    parsed_sites: List[Dict[str, Any]],
) -> List[Optional[Tuple[float, float, float]]]:
    n = len(parsed_sites)
    code_prefix = "site_mua_azimuth_dirs_lps"
    fdi_to_idx: Dict[int, int] = {}
    id_to_idx: Dict[str, int] = {}
    for idx, rec in enumerate(parsed_sites):
        if rec["fdi"] is not None:
            fdi_to_idx[rec["fdi"]] = idx
        id_to_idx[rec["site_id"]] = idx

    def _validate_dir(v: Any) -> Optional[Tuple[float, float, float]]:
        if v is None:
            return None
        vec = _a207_coerce_vec3(v, code_prefix, max_abs=None)
        return _a207_normalize_dir(vec, code_prefix)

    if isinstance(raw_input, _a207_Mapping):
        if len(raw_input) > n:
            raise MuaDrawPathStepError(f"{code_prefix}: SITE_COUNT_MISMATCH")
        resolved: Dict[int, Optional[Tuple[float, float, float]]] = {}
        for key, raw_v in raw_input.items():
            idx_val = _a207_lookup_site_key(key, fdi_to_idx, id_to_idx, code_prefix)
            if idx_val in resolved:
                raise MuaDrawPathStepError(f"{code_prefix}: DUPLICATE_SITE_KEY")
            resolved[idx_val] = _validate_dir(raw_v)
        return [resolved.get(i, None) for i in range(n)]

    if type(raw_input) in (tuple, list):
        if len(raw_input) != n:
            raise MuaDrawPathStepError(f"{code_prefix}: LENGTH_MISMATCH")
        return [_validate_dir(v) for v in raw_input]

    raise MuaDrawPathStepError(f"{code_prefix}: INVALID_TYPE")


def evaluate_multi_implant_mua_drawpath_qc(
    sites: _a207_Sequence[Any],
    *,
    measured_collar_heights_mm: Optional[
        _a207_Union[_a207_Mapping[Any, float], _a207_Sequence[float]]
    ] = None,
    site_mua_angles_deg: Optional[
        _a207_Union[_a207_Mapping[Any, float], _a207_Sequence[float]]
    ] = None,
    site_mua_azimuth_dirs_lps: Optional[
        _a207_Union[
            _a207_Mapping[Any, Optional[_a207_Sequence[float]]],
            _a207_Sequence[Optional[_a207_Sequence[float]]],
        ]
    ] = None,
    mua_platform_radius_mm: Optional[float] = None,
    prosthetic_screw_head_radius_mm: Optional[float] = None,
    driver_access_length_mm: Optional[float] = None,
    preferred_draw_path_lps: Optional[_a207_Sequence[float]] = None,
    preset_path: Optional[_a207_Union[_a207_Path, str, _a207_os.PathLike]] = None,
    case_tag: str = "step7_mua_drawpath_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-141 Multi-Unit Abutment draw-path & screw-clearance QC.

    - Converts platform-to-apex ``EditPose.axis_lps`` / ``ImplantPlan.axis_lps`` into coronal
      emergence vectors ``u_coronal = -normalize(axis_lps)`` required by ``ivn.mua_drawpath_qc``.
    - Aligns positional per-site sequences (``measured_collar_heights_mm``, ``site_mua_angles_deg``,
      ``site_mua_azimuth_dirs_lps``) with caller ``sites`` order BEFORE canonical Right-to-Left FDI
      arch sorting.
    - Enforces Rule 5 clinical honesty: omitted ``measured_collar_heights_mm`` or omitted
      ``site_mua_angles_deg`` computes with preset assumptions but downgrades upstream ``PASS`` to
      ``UNKNOWN`` with closed ``adapter_reasons`` in fixed order
      ``("MUA_COLLAR_HEIGHT_UNMEASURED", "MUA_SITE_ANGLES_UNCONFIRMED")``. Upstream ``FAIL`` stays
      ``FAIL`` with upstream ``failure_reasons`` preserved and ``adapter_reasons`` disclosed.
    - Never mutates ``review_graph`` and fails closed with static zero-echo errors.
    """
    try:
        clean_case_tag = _a207_VALIDATE_CLEAN_ID(
            case_tag,
            field_name="case_tag",
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a207_PHI_F06_GUARD_ERROR:
        raise MuaDrawPathStepError("case_tag: INVALID_CASE_TAG") from None

    if review_graph is not None and type(review_graph) is not _ReviewGraph:
        raise MuaDrawPathStepError("review_graph: INVALID_REVIEW_GRAPH")

    preset = load_mua_drawpath_qc_preset(preset_path)

    if mua_platform_radius_mm is None:
        eff_plat_r = preset.mua_platform_radius_mm
    else:
        eff_plat_r = _a207_coerce_float(mua_platform_radius_mm, "mua_platform_radius_mm")
        if eff_plat_r <= 0.0 or eff_plat_r > _a207_MAX_PLATFORM_RADIUS_MM:
            raise MuaDrawPathStepError("mua_platform_radius_mm: OUT_OF_RANGE")

    if prosthetic_screw_head_radius_mm is None:
        eff_screw_r = preset.prosthetic_screw_head_radius_mm
    else:
        eff_screw_r = _a207_coerce_float(prosthetic_screw_head_radius_mm, "prosthetic_screw_head_radius_mm")
        if eff_screw_r <= 0.0 or eff_screw_r > _a207_MAX_PLATFORM_RADIUS_MM:
            raise MuaDrawPathStepError("prosthetic_screw_head_radius_mm: OUT_OF_RANGE")

    if eff_screw_r >= eff_plat_r:
        raise MuaDrawPathStepError("mua_drawpath_qc: SCREW_HEAD_RADIUS_NOT_LESS_THAN_PLATFORM")

    if driver_access_length_mm is None:
        eff_drv_len = preset.driver_access_length_mm
    else:
        eff_drv_len = _a207_coerce_float(driver_access_length_mm, "driver_access_length_mm")
        if eff_drv_len <= 0.0 or eff_drv_len > _a207_MAX_DRIVER_LENGTH_MM:
            raise MuaDrawPathStepError("driver_access_length_mm: OUT_OF_RANGE")

    eff_pref_draw: Optional[Tuple[float, float, float]] = None
    if preferred_draw_path_lps is not None:
        pref_raw = _a207_coerce_vec3(preferred_draw_path_lps, "preferred_draw_path_lps", max_abs=None)
        eff_pref_draw = _a207_normalize_dir(pref_raw, "preferred_draw_path_lps")

    if (
        sites is None
        or isinstance(sites, (bool, str, bytes, bytearray, _a207_Mapping, set, frozenset))
        or not isinstance(sites, _a207_Iterable)
    ):
        raise MuaDrawPathStepError("sites: EXPECTED_ORDERED_SEQUENCE")

    raw_items: List[Any] = []
    for item in sites:
        if len(raw_items) >= _a207_MAX_ADAPTER_SITES:
            raise MuaDrawPathStepError("mua_drawpath_qc: TOO_MANY_SITES")
        raw_items.append(item)
    if len(raw_items) < _a207_MIN_ADAPTER_SITES:
        raise MuaDrawPathStepError("mua_drawpath_qc: EMPTY_SITES")

    parsed_sites: List[Dict[str, Any]] = []
    seen_site_keys: set = set()
    seen_arches: set = set()
    has_fdi = False
    has_custom = False

    for item in raw_items:
        raw_id, pose = _a207_extract_site_entry(item)
        if type(raw_id) is int:
            has_fdi = True
            if raw_id in _a207_MANDIBLE_FDI_ORDER:
                arch = "mandible"
                order_key = _a207_MANDIBLE_FDI_ORDER[raw_id]
            elif raw_id in _a207_MAXILLA_FDI_ORDER:
                arch = "maxilla"
                order_key = _a207_MAXILLA_FDI_ORDER[raw_id]
            else:
                raise MuaDrawPathStepError("sites: INVALID_PERMANENT_FDI")
            seen_arches.add(arch)
            site_id = f"FDI-{raw_id}"
            fdi_val: Optional[int] = raw_id
        elif type(raw_id) is str:
            has_custom = True
            try:
                site_id = _a207_VALIDATE_CLEAN_ID(
                    raw_id,
                    field_name="site_id",
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _a207_PHI_F06_GUARD_ERROR:
                raise MuaDrawPathStepError("sites: INVALID_SITE_ID") from None
            order_key = len(parsed_sites)
            fdi_val = None
        else:
            raise MuaDrawPathStepError("sites: INVALID_SITE_ID")

        if has_fdi and has_custom:
            raise MuaDrawPathStepError("sites: MIXED_FDI_AND_CUSTOM_IDS")
        if len(seen_arches) > 1:
            raise MuaDrawPathStepError("sites: MIXED_ARCH_FDI_REJECTED")

        dup_key = _step_normalize_site_id_key(site_id)
        if dup_key in seen_site_keys:
            raise MuaDrawPathStepError("sites: DUPLICATE_SITE_ID")
        seen_site_keys.add(dup_key)

        plat = _a207_coerce_vec3(getattr(pose, "platform_lps", None), "pose.platform_lps", max_abs=_MAX_COORD_MM)
        axis_raw = _a207_coerce_vec3(getattr(pose, "axis_lps", None), "pose.axis_lps", max_abs=None)
        axis_unit = _a207_normalize_dir(axis_raw, "pose.axis_lps")
        # EditPose / ImplantPlan axis_lps points platform -> apex; negate to apical -> coronal for MUA engine.
        u_coronal = (
            _a207_clean_zero(-axis_unit[0]),
            _a207_clean_zero(-axis_unit[1]),
            _a207_clean_zero(-axis_unit[2]),
        )

        for prev in parsed_sites:
            pp = prev["platform_lps"]
            if math.hypot(plat[0] - pp[0], plat[1] - pp[1], plat[2] - pp[2]) <= _a207_COINCIDENT_PLATFORM_TOL_MM:
                raise MuaDrawPathStepError("mua_drawpath_qc: COINCIDENT_PLATFORMS")

        parsed_sites.append(
            {
                "fdi": fdi_val,
                "site_id": site_id,
                "order_key": order_key,
                "platform_lps": plat,
                "axis_coronal_lps": u_coronal,
            }
        )

    # Resolve per-site sequences BEFORE canonical FDI sorting so positional indices match caller order.
    if measured_collar_heights_mm is None:
        collar_heights_measured = False
        collar_heights = [preset.assumed_mua_collar_height_mm] * len(parsed_sites)
    else:
        collar_heights_measured = True
        collar_heights = _a207_resolve_per_site_floats(
            measured_collar_heights_mm,
            parsed_sites,
            code_prefix="measured_collar_heights_mm",
            allow_zero=False,
            max_value=_a207_MAX_COLLAR_HEIGHT_MM,
            strict_upper=False,
        )

    if site_mua_angles_deg is None:
        site_angles_confirmed = False
        mua_angles = [preset.assumed_mua_nominal_angle_deg] * len(parsed_sites)
    else:
        site_angles_confirmed = True
        mua_angles = _a207_resolve_per_site_floats(
            site_mua_angles_deg,
            parsed_sites,
            code_prefix="site_mua_angles_deg",
            allow_zero=True,
            max_value=90.0,
            strict_upper=True,
        )

    if site_mua_azimuth_dirs_lps is None:
        mua_azimuths: List[Optional[Tuple[float, float, float]]] = [None] * len(parsed_sites)
    else:
        mua_azimuths = _a207_resolve_per_site_azimuths(site_mua_azimuth_dirs_lps, parsed_sites)

    for rec, collar_h, ang_deg, az_dir in zip(parsed_sites, collar_heights, mua_angles, mua_azimuths):
        if ang_deg > 0.0:
            if az_dir is None:
                raise MuaDrawPathStepError("mua_drawpath_qc: MISSING_OR_COLLINEAR_MUA_AZIMUTH")
            u_cor = rec["axis_coronal_lps"]
            dot_au = az_dir[0] * u_cor[0] + az_dir[1] * u_cor[1] + az_dir[2] * u_cor[2]
            perp_nrm = math.hypot(
                az_dir[0] - dot_au * u_cor[0],
                az_dir[1] - dot_au * u_cor[1],
                az_dir[2] - dot_au * u_cor[2],
            )
            if not math.isfinite(perp_nrm) or perp_nrm <= _a207_COLLINEAR_AZIMUTH_TOL:
                raise MuaDrawPathStepError("mua_drawpath_qc: MISSING_OR_COLLINEAR_MUA_AZIMUTH")
        rec["mua_collar_height_mm"] = collar_h
        rec["mua_nominal_angle_deg"] = ang_deg
        rec["mua_azimuth_dir_lps"] = az_dir

    if has_fdi:
        ordered_sites = sorted(parsed_sites, key=lambda r: r["order_key"])
        ordering_mode = "canonical_fdi_arch"
        arch_label = next(iter(seen_arches))
    else:
        ordered_sites = parsed_sites
        ordering_mode = "caller_sequence"
        arch_label = "custom"

    ordered_specs: List[MuaSiteSpec] = []
    for rec in ordered_sites:
        try:
            spec = _a207_MUA_SITE_SPEC(
                site_id=rec["site_id"],
                implant_platform_lps=rec["platform_lps"],
                implant_axis_lps=rec["axis_coronal_lps"],
                mua_nominal_angle_deg=rec["mua_nominal_angle_deg"],
                mua_azimuth_dir_lps=rec["mua_azimuth_dir_lps"],
                mua_collar_height_mm=rec["mua_collar_height_mm"],
                mua_platform_radius_mm=eff_plat_r,
                prosthetic_screw_head_radius_mm=eff_screw_r,
                driver_access_length_mm=eff_drv_len,
            )
        except (_a207_MUA_ERROR, MuaDrawPathStepError, _a207_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise MuaDrawPathStepError("mua_drawpath_qc: INVALID_SITE_SPEC") from None
        ordered_specs.append(spec)

    try:
        qc = _a207_EVAL_MUA_QC(
            tuple(ordered_specs),
            thresholds=preset.thresholds,
            preferred_draw_path_lps=eff_pref_draw,
            case_id=clean_case_tag,
        )
    except _a207_MUA_ERROR as exc:
        if "hemisphere" in str(exc).lower():
            raise MuaDrawPathStepError("mua_drawpath_qc: NON_HEMISPHERE_MUA_AXES") from None
        raise MuaDrawPathStepError("mua_drawpath_qc: EVALUATION_FAILED") from None
    except (MuaDrawPathStepError, _a207_PHI_F06_GUARD_ERROR, ValueError, TypeError):
        raise MuaDrawPathStepError("mua_drawpath_qc: EVALUATION_FAILED") from None

    try:
        diag = _a207_MUA_DIAGNOSTICS(qc, case_tag=clean_case_tag, review_graph=review_graph)
    except (_a207_MUA_ERROR, MuaDrawPathStepError, _a207_PHI_F06_GUARD_ERROR, ValueError, TypeError):
        raise MuaDrawPathStepError("mua_drawpath_qc: DIAGNOSTICS_FAILED") from None

    # Rule 5 / 207-2 / X-5: fixed-order adapter_reasons; FAIL preserved; PASS downgraded if unmeasured.
    adapter_reason_list: List[str] = []
    if not collar_heights_measured:
        adapter_reason_list.append(_a207_REASON_COLLAR_UNMEASURED)
    if not site_angles_confirmed:
        adapter_reason_list.append(_a207_REASON_ANGLES_UNCONFIRMED)
    adapter_reasons: Tuple[str, ...] = tuple(adapter_reason_list)

    if diag["status"] == "FAIL":
        effective_status = "FAIL"
        effective_passed = False
        effective_failure_reasons = tuple(diag["failure_reasons"])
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
        "ordered_site_ids": tuple(s.site_id for s in ordered_specs),
        "collar_heights_measured": collar_heights_measured,
        "site_angles_confirmed": site_angles_confirmed,
        "assumed_mua_collar_height_mm": preset.assumed_mua_collar_height_mm,
        "assumed_mua_nominal_angle_deg": preset.assumed_mua_nominal_angle_deg,
        "mua_platform_radius_mm": eff_plat_r,
        "prosthetic_screw_head_radius_mm": eff_screw_r,
        "driver_access_length_mm": eff_drv_len,
        "preferred_draw_path_used": eff_pref_draw is not None,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_mua_drawpath_qc_status(
    bundle: Optional[_a207_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for multi-implant MUA draw-path QC.

    - Independently re-verifies Rule 5 downgrade consistency (blocks tampered PASS bundles).
    - Discloses unmeasured assumptions on line 3 even when ``status == "FAIL"`` (X-5).
    - Validates every output line via module-bound ``validate_clean_identifier`` with zero
      slashes, micro symbols, or F06 banned tokens; fails closed to static ``UNKNOWN (QC_UNAVAILABLE)``.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a207_Mapping):
        return _a207_UNKNOWN_MUA_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    ordering_mode = bundle.get("ordering_mode")
    collar_measured = bundle.get("collar_heights_measured")
    angles_confirmed = bundle.get("site_angles_confirmed")
    pref_draw_used = bundle.get("preferred_draw_path_used")
    assumed_collar_h = bundle.get("assumed_mua_collar_height_mm")
    assumed_angle_deg = bundle.get("assumed_mua_nominal_angle_deg")
    plat_r = bundle.get("mua_platform_radius_mm")
    screw_r = bundle.get("prosthetic_screw_head_radius_mm")
    drv_len = bundle.get("driver_access_length_mm")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _a207_ALLOWED_PRESET_SOURCES
        or type(ordering_mode) is not str
        or ordering_mode not in _a207_ALLOWED_ORDERING_MODES
        or type(collar_measured) is not bool
        or type(angles_confirmed) is not bool
        or type(pref_draw_used) is not bool
        or type(bundle_status) is not str
        or bundle_status not in ("PASS", "FAIL", "UNKNOWN")
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
    ):
        return _a207_UNKNOWN_MUA_QC_STATUS

    if (
        type(assumed_collar_h) is not float
        or not math.isfinite(assumed_collar_h)
        or not (0.0 < assumed_collar_h <= _a207_MAX_COLLAR_HEIGHT_MM)
        or type(assumed_angle_deg) is not float
        or not math.isfinite(assumed_angle_deg)
        or assumed_angle_deg != 0.0
        or type(plat_r) is not float
        or not math.isfinite(plat_r)
        or not (0.0 < plat_r <= _a207_MAX_PLATFORM_RADIUS_MM)
        or type(screw_r) is not float
        or not math.isfinite(screw_r)
        or not (0.0 < screw_r < plat_r)
        or type(drv_len) is not float
        or not math.isfinite(drv_len)
        or not (0.0 < drv_len <= _a207_MAX_DRIVER_LENGTH_MM)
    ):
        return _a207_UNKNOWN_MUA_QC_STATUS

    try:
        _a207_validate_preset_disclaimer(disclaimer_vi)
    except MuaDrawPathStepError:
        return _a207_UNKNOWN_MUA_QC_STATUS

    diag_status = diag.get("status")
    diag_passed = diag.get("passed")
    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
    ):
        return _a207_UNKNOWN_MUA_QC_STATUS

    diag_reasons = diag.get("failure_reasons")
    if not isinstance(diag_reasons, (list, tuple)) or any(
        type(r) is not str or r not in _ALLOWED_REASONS for r in diag_reasons
    ):
        return _a207_UNKNOWN_MUA_QC_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (diag_status == "FAIL" and len(diag_reasons) == 0):
        return _a207_UNKNOWN_MUA_QC_STATUS

    n_sites = diag.get("n_sites")
    site_rows = diag.get("sites")
    if (
        type(n_sites) is not int
        or not (_a207_MIN_ADAPTER_SITES <= n_sites <= _a207_MAX_ADAPTER_SITES)
        or type(site_rows) is not list
        or len(site_rows) != n_sites
    ):
        return _a207_UNKNOWN_MUA_QC_STATUS

    for row in site_rows:
        if type(row) is not dict:
            return _a207_UNKNOWN_MUA_QC_STATUS
        row_h = row.get("mua_collar_height_mm")
        row_a = row.get("mua_nominal_angle_deg")
        if (
            type(row_h) is not float
            or not math.isfinite(row_h)
            or not (0.0 < row_h <= _a207_MAX_COLLAR_HEIGHT_MM)
            or type(row_a) is not float
            or not math.isfinite(row_a)
            or not (0.0 <= row_a < 90.0)
        ):
            return _a207_UNKNOWN_MUA_QC_STATUS
        if not collar_measured and row_h != assumed_collar_h:
            return _a207_UNKNOWN_MUA_QC_STATUS
        if not angles_confirmed and row_a != 0.0:
            return _a207_UNKNOWN_MUA_QC_STATUS

    # Independently re-verify Rule 5 downgrade consistency.
    exp_adapter_list: List[str] = []
    if not collar_measured:
        exp_adapter_list.append(_a207_REASON_COLLAR_UNMEASURED)
    if not angles_confirmed:
        exp_adapter_list.append(_a207_REASON_ANGLES_UNCONFIRMED)
    expected_adapter_reasons: Tuple[str, ...] = tuple(exp_adapter_list)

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
        return _a207_UNKNOWN_MUA_QC_STATUS

    max_site_div = diag.get("max_site_divergence_deg")
    max_pair_div = diag.get("max_pairwise_divergence_deg")
    min_edge = diag.get("min_inter_mua_edge_clearance_mm")
    min_drv = diag.get("min_driver_cylinder_clearance_mm")
    plat_step = diag.get("platform_plane_step_mm")
    arch_span = diag.get("arch_span_mm")

    if n_sites < 2:
        if diag_status != "FAIL" or tuple(diag_reasons) != ("INSUFFICIENT_MUA_SITES",):
            return _a207_UNKNOWN_MUA_QC_STATUS
        if any(v is not None for v in (max_site_div, max_pair_div, min_edge, min_drv, plat_step, arch_span)):
            return _a207_UNKNOWN_MUA_QC_STATUS
        line2 = f"Số vị trí MUA: {n_sites} (cần tối thiểu 2 vị trí) · Lý do: {', '.join(expected_reasons)}"
    else:
        for val, allow_neg in (
            (max_site_div, False),
            (max_pair_div, False),
            (min_edge, True),
            (min_drv, True),
            (plat_step, False),
            (arch_span, False),
        ):
            if type(val) is not float or not math.isfinite(val) or (not allow_neg and val < 0.0):
                return _a207_UNKNOWN_MUA_QC_STATUS
        reasons_suffix = f" · Lý do: {', '.join(expected_reasons)}" if expected_reasons else ""
        line2 = (
            f"Lệch trục lắp lớn nhất: {max_site_div:.1f} độ · "
            f"Lệch cặp MUA lớn nhất: {max_pair_div:.1f} độ · "
            f"Khe hở viền MUA: {min_edge:.2f} mm · "
            f"Khe hở tua-vít: {min_drv:.2f} mm · "
            f"Chênh cao bệ: {plat_step:.2f} mm · "
            f"Nhịp cung: {arch_span:.1f} mm{reasons_suffix}"
        )

    status_badge = (
        f"UNKNOWN ({', '.join(expected_adapter_reasons)})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"QC trục lắp và khe hở tua-vít MUA: {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    line3_parts: List[str] = []
    if collar_measured:
        line3_parts.append("chiều cao cổ MUA đã nhập đo thực tế")
    else:
        line3_parts.append(
            f"chiều cao cổ trụ xuyên nướu {assumed_collar_h:.1f} mm là giả định CHƯA ĐO ({_a207_REASON_COLLAR_UNMEASURED})"
        )
    if angles_confirmed:
        line3_parts.append("góc trụ MUA đã xác nhận")
    else:
        line3_parts.append(
            f"góc trụ MUA danh định {assumed_angle_deg:.1f} độ chưa xác nhận ({_a207_REASON_ANGLES_UNCONFIRMED})"
        )
    line3_parts.append(
        f"bán kính bệ MUA {plat_r:.2f} mm, đầu vít {screw_r:.2f} mm, trục tua-vít {drv_len:.1f} mm"
    )
    if ordering_mode == "caller_sequence":
        line3_parts.append("thứ tự vị trí theo trình tự đầu vào tùy chỉnh")

    if expected_status == "FAIL" and expected_adapter_reasons:
        line3_prefix = "FAIL tính trên giá trị giả định: "
    else:
        line3_prefix = "Giả định: "
    line3 = line3_prefix + ", ".join(line3_parts) + " — cần bác sĩ xác nhận."

    lines = (line1, line2, line3)
    for line in lines:
        if _a207_has_forbidden_prose_char(line):
            return _a207_UNKNOWN_MUA_QC_STATUS
        try:
            _a207_VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a207_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a207_PHI_F06_GUARD_ERROR:
            return _a207_UNKNOWN_MUA_QC_STATUS

    return "\n".join(lines)
