"""V2-146 (BSP-M2-06): Chairside 3D Slicer logic wrapper for CBCT metal-artifact
cone-beam scatter-corridor & radiographic-stent fiducial interference QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Pure-Python (zero ``slicer`` / ``qt`` dependencies; Python 3.9+ AST clean).
- Strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON.
- Explicitly enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates ``review_graph``.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` bound at module load
  (zero duplicated regexes) and rejects NFC/NFD/NFKC duplicate ``case_id`` / ``target_id`` /
  ``source_id`` entries.
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata

from ivn.metal_artifact_qc import (
    ArtifactTargetCorridorSpec,
    CbctScanAxisSpec,
    METAL_ARTIFACT_FAILURE_REASONS,
    METAL_ARTIFACT_FAILURE_REASON_SET,
    MetalArtifactError,
    MetalArtifactQC,
    MetalArtifactThresholds,
    MetalSourceSpec,
    StreakBridgeCorridor,
    TargetArtifactMeasurement,
    VALID_MATERIAL_KINDS,
    VALID_TARGET_KINDS,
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
    "MetalArtifactStepError",
    "metal_artifact_diagnostics",
]

# Module-load bindings so post-import monkeypatching on ivn.phi_f06_guard,
# ivn.metal_artifact_qc, ivn.review, or json cannot bypass validation.
_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_JSON_DUMPS = json.dumps

_QC_CLS = MetalArtifactQC
_QC_ERR_CLS = MetalArtifactError
_SRC_CLS = MetalSourceSpec
_AXIS_CLS = CbctScanAxisSpec
_TGT_CLS = ArtifactTargetCorridorSpec
_THR_CLS = MetalArtifactThresholds
_BRIDGE_CLS = StreakBridgeCorridor
_MEAS_CLS = TargetArtifactMeasurement
_REVIEW_GRAPH_CLS = ReviewGraph

_ALLOWED_MATERIALS: FrozenSet[str] = frozenset(VALID_MATERIAL_KINDS)
_ALLOWED_TARGET_KINDS: FrozenSet[str] = frozenset(VALID_TARGET_KINDS)
_CORRIDOR_KINDS: FrozenSet[str] = frozenset({"planned_implant", "vital_structure", "guide_seating_zone"})
_CANON_REASONS_ORDER: Tuple[str, ...] = tuple(METAL_ARTIFACT_FAILURE_REASONS)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(METAL_ARTIFACT_FAILURE_REASON_SET)

_SRC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MetalSourceSpec))
_AXIS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CbctScanAxisSpec))
_TGT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ArtifactTargetCorridorSpec))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MetalArtifactThresholds))
_BRIDGE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(StreakBridgeCorridor))
_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(TargetArtifactMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MetalArtifactQC))

_MAX_CASES = 64
_MAX_METAL_SOURCES = 256
_MAX_TARGETS = 256
_MAX_CONE_HALF_ANGLE_DEG_EXCL = 45.0
_MAX_COORD_MM = 1.0e60

_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-12
_OVERLAP_PENETRATION_EPS = 1e-10
_NEAREST_TIE_REL_TOL = 1e-11


class MetalArtifactStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside CBCT metal-artifact diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _canon_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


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
        raise MetalArtifactStepError(str(exc)) from None


def _req_float(value: object, label: str, *, max_abs: Optional[float] = None) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise MetalArtifactStepError(f"{label}: INVALID_FLOAT")
    if max_abs is not None and abs(value) > max_abs:
        raise MetalArtifactStepError(f"{label}: FLOAT_OUT_OF_RANGE")
    return value


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise MetalArtifactStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise MetalArtifactStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(value: object, label: str, *, max_abs: Optional[float] = None) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise MetalArtifactStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]", max_abs=max_abs),
        _req_float(value[1], f"{label}[1]", max_abs=max_abs),
        _req_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise MetalArtifactStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise MetalArtifactStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = _clean_zero(sx / norm), _clean_zero(sy / norm), _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise MetalArtifactStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise MetalArtifactStepError("geometry: VECTOR_OVERFLOW")
    return (dx, dy, dz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not math.isfinite(val):
        raise MetalArtifactStepError("geometry: DOT_OVERFLOW")
    return val


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz)):
        raise MetalArtifactStepError("geometry: CROSS_OVERFLOW")
    return (cx, cy, cz)


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _dedup_sorted(vals: List[float], tol: float = 1e-14) -> List[float]:
    if not vals:
        return []
    s = sorted(vals)
    out = [s[0]]
    for v in s[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return out


def _bisect(fn, lo: float, hi: float, g_lo: float) -> float:
    a, b, fa = lo, hi, g_lo
    for _ in range(60):
        mid = 0.5 * (a + b)
        fm = fn(mid)
        if fm == 0.0 or (b - a) <= 1e-15:
            return mid
        if (fa < 0.0 and fm < 0.0) or (fa > 0.0 and fm > 0.0):
            a, fa = mid, fm
        else:
            b = mid
    return 0.5 * (a + b)


_GOLDEN_R = 0.5 * (math.sqrt(5.0) - 1.0)


def _cpeak(fn, lo: float, hi: float, g_lo: float, g_hi: float, seeds: List[float]) -> Tuple[float, float]:
    """Independent concave-peak finder (analytic seeds + best-tracked golden section)."""
    best_s, best_g = (lo, g_lo) if g_lo >= g_hi else (hi, g_hi)
    for sd in seeds:
        if math.isfinite(sd) and lo < sd < hi:
            gs = fn(sd)
            if gs > best_g:
                best_s, best_g = sd, gs
    a, b = lo, hi
    c = b - _GOLDEN_R * (b - a)
    d = a + _GOLDEN_R * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(90):
        if fc > best_g:
            best_s, best_g = c, fc
        if fd > best_g:
            best_s, best_g = d, fd
        if b - a <= 1e-16:
            break
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN_R * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN_R * (b - a)
            fd = fn(d)
    return best_s, best_g


def _slab_clearance_and_intervals(
    start: Tuple[float, float, float],
    end: Tuple[float, float, float],
    t_rad: float,
    src_c: Tuple[float, float, float],
    src_r: float,
    src_h: float,
    u_hat: Tuple[float, float, float],
    slope_k: float,
) -> Tuple[float, List[Tuple[float, float]]]:
    """Independent closed-form scatter-slab clearance and overlap solver (monkeypatch-proof)."""
    w0 = _sub3(start, src_c)
    v = _sub3(end, start)
    z0 = _dot3(w0, u_hat)
    dz = _dot3(v, u_hat)
    p0 = (w0[0] - z0 * u_hat[0], w0[1] - z0 * u_hat[1], w0[2] - z0 * u_hat[2])
    vp = (v[0] - dz * u_hat[0], v[1] - dz * u_hat[1], v[2] - dz * u_hat[2])

    a_coef = _dot3(vp, vp)
    b_coef = _dot3(p0, vp)
    c_coef = _dot3(p0, p0)
    cpv = _cross3(p0, vp)
    d_perp_sq = _dot3(cpv, cpv)

    def eval_g(s: float) -> float:
        zs = z0 + s * dz
        rho = math.hypot(p0[0] + s * vp[0], p0[1] + s * vp[1], p0[2] + s * vp[2])
        flare = slope_k * max(0.0, rho - src_r) if slope_k > 0.0 else 0.0
        val = abs(zs) - src_h - flare - t_rad
        if not math.isfinite(val):
            raise MetalArtifactStepError("scatter_clearance: NON_FINITE")
        return val

    if math.hypot(v[0], v[1], v[2]) == 0.0:
        g0 = eval_g(0.0)
        return _clean_zero(g0), ([(0.0, 1.0)] if g0 < -_OVERLAP_PENETRATION_EPS else [])

    bps: List[float] = [0.0, 1.0]
    if dz != 0.0:
        sz = -z0 / dz
        if 0.0 < sz < 1.0:
            bps.append(sz)
    if slope_k > 0.0 and a_coef > 0.0:
        disc_r = a_coef * (src_r * src_r) - d_perp_sq
        if disc_r >= 0.0:
            q_r = math.sqrt(max(0.0, disc_r))
            c_sh = c_coef - src_r * src_r
            u_r = -(b_coef + math.copysign(q_r, b_coef))
            r_roots = (u_r / a_coef, c_sh / u_r) if u_r != 0.0 else (0.0,)
            for rt in r_roots:
                if math.isfinite(rt) and 0.0 < rt < 1.0:
                    bps.append(rt)

    bps = _dedup_sorted(bps, tol=1e-14)
    bps[0] = 0.0
    bps[-1] = 1.0
    bp_vals = [eval_g(bp) for bp in bps]
    min_c = min(bp_vals)

    ivs: List[Tuple[float, float]] = []
    h_tot = src_h + t_rad
    for idx in range(len(bps) - 1):
        t0, t1 = bps[idx], bps[idx + 1]
        if t1 - t0 <= 1e-15:
            continue
        g0, g1 = bp_vals[idx], bp_vals[idx + 1]
        if min(g0, g1) >= -_OVERLAP_PENETRATION_EPS:
            continue

        t_mid = 0.5 * (t0 + t1)
        sigma = 1.0 if (z0 + t_mid * dz) >= 0.0 else -1.0
        alpha = sigma * dz
        beta = sigma * z0
        rho_mid = math.hypot(p0[0] + t_mid * vp[0], p0[1] + t_mid * vp[1], p0[2] + t_mid * vp[2])

        if slope_k == 0.0 or rho_mid <= src_r:
            if g0 <= 0.0 and g1 <= 0.0:
                ivs.append((t0, t1))
            else:
                sr = -(beta - h_tot) / alpha if alpha != 0.0 else t_mid
                sr = min(t1, max(t0, sr))
                if g0 < g1:
                    if sr > t0:
                        ivs.append((t0, sr))
                elif t1 > sr:
                    ivs.append((sr, t1))
            continue

        gamma = beta - h_tot + slope_k * src_r
        k2 = slope_k * slope_k
        c2 = alpha * alpha - k2 * a_coef
        c1 = alpha * gamma - k2 * b_coef
        c0 = gamma * gamma - k2 * c_coef
        gv_x = gamma * vp[0] - alpha * p0[0]
        gv_y = gamma * vp[1] - alpha * p0[1]
        gv_z = gamma * vp[2] - alpha * p0[2]
        disc4 = k2 * (gv_x * gv_x + gv_y * gv_y + gv_z * gv_z - k2 * d_perp_sq)
        scale_q = max(abs(c2), abs(c1), abs(c0))
        disc_tol = 1e-14 * max(scale_q * scale_q, k2 * (gv_x * gv_x + gv_y * gv_y + gv_z * gv_z), k2 * k2 * d_perp_sq)

        cand: List[float] = []
        if scale_q > 0.0:
            if abs(c2) <= 1e-13 * scale_q:
                if abs(c1) > 0.0:
                    cand.append(-c0 / (2.0 * c1))
            elif disc4 >= -disc_tol:
                sq = math.sqrt(max(0.0, disc4))
                u_q = -(c1 + math.copysign(sq, c1))
                if u_q != 0.0:
                    cand.append(u_q / c2)
                    cand.append(c0 / u_q)
                else:
                    cand.append(0.0)

        m_scale = max(1.0, abs(alpha), abs(gamma))
        vroots: List[float] = []
        for rt in cand:
            if not math.isfinite(rt) or rt <= t0 or rt >= t1:
                continue
            if alpha * rt + gamma < -1e-10 * m_scale:
                continue
            for _ in range(2):
                g_cur = eval_g(rt)
                if abs(g_cur) <= 1e-14:
                    break
                rho_rt = math.hypot(p0[0] + rt * vp[0], p0[1] + rt * vp[1], p0[2] + rt * vp[2])
                if rho_rt <= 0.0:
                    break
                gp = alpha - slope_k * (a_coef * rt + b_coef) / rho_rt
                if abs(gp) <= 1e-12:
                    break
                rt_n = rt - g_cur / gp
                if t0 < rt_n < t1 and abs(eval_g(rt_n)) < abs(g_cur):
                    rt = rt_n
                else:
                    break
            vroots.append(rt)

        seeds = [0.5 * (t0 + t1)]
        if c2 < 0.0 and a_coef > 0.0:
            seeds.append(
                (
                    -b_coef + math.copysign(abs(alpha) * math.sqrt(max(0.0, d_perp_sq)) / math.sqrt(-c2), alpha)
                    if alpha != 0.0
                    else -b_coef
                )
                / a_coef
            )
        s_pk, g_pk = _cpeak(eval_g, t0, t1, g0, g1, seeds)
        rho_hi = max(src_r, math.sqrt(max(0.0, c_coef)), math.sqrt(max(0.0, c_coef + 2.0 * b_coef + a_coef)))
        g_mag = max(abs(z0), abs(z0 + dz), h_tot, slope_k * rho_hi)
        if g_pk <= 256.0 * 2.220446049250313e-16 * g_mag:
            ivs.append((t0, t1))
            continue
        if g0 < -_OVERLAP_PENETRATION_EPS:
            r_l = next((r for r in vroots if t0 < r < s_pk), None)
            if r_l is None:
                r_l = _bisect(eval_g, t0, s_pk, g0)
            if r_l > t0:
                ivs.append((t0, r_l))
        if g1 < -_OVERLAP_PENETRATION_EPS:
            r_r = next((r for r in vroots if s_pk < r < t1), None)
            if r_r is None:
                r_r = _bisect(eval_g, s_pk, t1, g_pk)
            if t1 > r_r:
                ivs.append((r_r, t1))

    return _clean_zero(min_c), ivs


def _merge_union_len(ivs: List[Tuple[float, float]]) -> float:
    if not ivs:
        return 0.0
    clamped = [(max(0.0, min(1.0, a)), max(0.0, min(1.0, b))) for a, b in ivs]
    clamped = [(a, b) for a, b in clamped if b > a]
    if not clamped:
        return 0.0
    clamped.sort()
    ca, cb = clamped[0]
    total = 0.0
    for na, nb in clamped[1:]:
        if na <= cb:
            if nb > cb:
                cb = nb
        else:
            total += cb - ca
            ca, cb = na, nb
    total += cb - ca
    return _clean_zero(min(1.0, max(0.0, total)))


def _seg_seg_dist(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    q0: Tuple[float, float, float],
    q1: Tuple[float, float, float],
) -> float:
    d1 = _sub3(p1, p0)
    d2 = _sub3(q1, q0)
    r = _sub3(p0, q0)
    a = _dot3(d1, d1)
    e = _dot3(d2, d2)
    f = _dot3(d2, r)
    c = _dot3(d1, r)

    def d_at(s: float, t: float) -> float:
        return math.hypot(r[0] + s * d1[0] - t * d2[0], r[1] + s * d1[1] - t * d2[1], r[2] + s * d1[2] - t * d2[2])

    if a == 0.0 and e == 0.0:
        return math.hypot(r[0], r[1], r[2])
    if a == 0.0:
        return d_at(0.0, min(1.0, max(0.0, f / e)))
    if e == 0.0:
        return d_at(min(1.0, max(0.0, -c / a)), 0.0)

    b = _dot3(d1, d2)
    cd = _cross3(d1, d2)
    denom = _dot3(cd, cd)
    cands = [
        d_at(0.0, min(1.0, max(0.0, f / e))),
        d_at(1.0, min(1.0, max(0.0, (f + b) / e))),
        d_at(min(1.0, max(0.0, -c / a)), 0.0),
        d_at(min(1.0, max(0.0, (b - c) / a)), 1.0),
    ]
    if denom > 1e-24 * a * e:
        s_s = (b * f - c * e) / denom
        t_s = (a * f - b * c) / denom
        if 0.0 < s_s < 1.0 and 0.0 < t_s < 1.0:
            cands.append(d_at(s_s, t_s))
    return _clean_zero(min(cands))


def _independent_recompute_case(
    src_list: List[Dict[str, Any]],
    axis_d: Dict[str, Any],
    tgt_list: List[Dict[str, Any]],
    thr_d: Dict[str, Any],
) -> Dict[str, Any]:
    """Independent full analytical recomputation immune to monkeypatching ivn.metal_artifact_qc."""
    u_hat = _safe_unit3(axis_d["superior_axis_lps"], "superior_axis_lps")
    slope_k = math.tan(math.radians(axis_d["cone_beam_half_angle_deg"]))

    min_slab_thr = thr_d["min_scatter_slab_clearance_mm"]
    min_bridge_thr = thr_d["min_streak_bridge_clearance_mm"]
    max_ov_thr = thr_d["max_corridor_scatter_overlap_fraction"]
    max_fid_cnt = thr_d["max_fiducial_streak_contamination_count"]
    max_span_thr = thr_d["max_inter_metal_bridge_span_mm"]

    tol_slab = _btol(min_slab_thr)
    tol_bridge = _btol(min_bridge_thr)
    tol_ov = _btol(max_ov_thr)
    tol_span = _btol(max_span_thr)

    n_src = len(src_list)
    bridges_exp: List[Dict[str, Any]] = []
    bridge_geom: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float, Tuple[str, str]]] = []
    for i in range(n_src):
        si = src_list[i]
        ci, ri, hi, id_i = si["center_lps"], si["radius_mm"], si["axial_half_height_mm"], si["source_id"]
        for j in range(i + 1, n_src):
            sj = src_list[j]
            cj, rj, hj, id_j = sj["center_lps"], sj["radius_mm"], sj["axial_half_height_mm"], sj["source_id"]
            diff = _sub3(cj, ci)
            span_mm = math.hypot(diff[0], diff[1], diff[2])
            if not math.isfinite(span_mm):
                raise MetalArtifactStepError("metal_sources: PAIRWISE_SPAN_OVERFLOW")
            if span_mm > max_span_thr + tol_span:
                continue
            z_ij = _dot3(diff, u_hat)
            dz_ij = abs(z_ij)
            rho_ij = math.hypot(diff[0] - z_ij * u_hat[0], diff[1] - z_ij * u_hat[1], diff[2] - z_ij * u_hat[2])
            slab_lim = hi + hj + (slope_k * max(0.0, rho_ij - ri - rj) if slope_k > 0.0 else 0.0)
            if dz_ij <= slab_lim + _btol(slab_lim):
                br_rad = min(ri, rj)
                bridges_exp.append(
                    {
                        "source_a_id": id_i,
                        "source_b_id": id_j,
                        "span_mm": _clean_zero(span_mm),
                        "axial_delta_mm": _clean_zero(dz_ij),
                        "radius_mm": br_rad,
                    }
                )
                bridge_geom.append((ci, cj, br_rad, (id_i, id_j)))

    per_exp: List[Dict[str, Any]] = []
    n_fids = 0
    contam_fids = 0
    imp_slab = False
    imp_br = False
    vit_scat = False
    ov_exc = False
    overall_min_slab: Optional[float] = None
    overall_min_br: Optional[float] = None
    overall_max_ov = 0.0

    for td in tgt_list:
        tid, tkind = td["target_id"], td["target_kind"]
        start, end, t_rad = td["start_lps"], td["end_lps"], td["radius_mm"]
        seg_v = _sub3(end, start)
        t_len = _clean_zero(math.hypot(seg_v[0], seg_v[1], seg_v[2]))

        best_slab: Optional[float] = None
        best_src: Optional[str] = None
        best_src_val: Optional[float] = None
        ivs_all: List[Tuple[float, float]] = []
        for si in src_list:
            c_s, ivs = _slab_clearance_and_intervals(
                start, end, t_rad, si["center_lps"], si["radius_mm"], si["axial_half_height_mm"], u_hat, slope_k
            )
            ivs_all.extend(ivs)
            if best_slab is None:
                best_slab = c_s
                best_src = si["source_id"]
                best_src_val = c_s
            else:
                assert best_src_val is not None
                if c_s < best_src_val - _NEAREST_TIE_REL_TOL * max(1.0, abs(best_src_val)):
                    best_src = si["source_id"]
                    best_src_val = c_s
                if c_s < best_slab:
                    best_slab = c_s

        ov_frac = _merge_union_len(ivs_all) if n_src > 0 else 0.0

        best_br: Optional[float] = None
        best_pair: Optional[Tuple[str, str]] = None
        best_pair_val: Optional[float] = None
        for ci, cj, br_rad, pair_ids in bridge_geom:
            c_br = _clean_zero(_seg_seg_dist(ci, cj, start, end) - (br_rad + t_rad))
            if best_br is None:
                best_br = c_br
                best_pair = pair_ids
                best_pair_val = c_br
            else:
                assert best_pair_val is not None
                if c_br < best_pair_val - _NEAREST_TIE_REL_TOL * max(1.0, abs(best_pair_val)):
                    best_pair = pair_ids
                    best_pair_val = c_br
                if c_br < best_br:
                    best_br = c_br

        slab_v = best_slab is not None and best_slab < min_slab_thr - tol_slab
        br_v = best_br is not None and best_br < min_bridge_thr - tol_bridge
        ov_v = (tkind in _CORRIDOR_KINDS) and (ov_frac > max_ov_thr + tol_ov)

        if tkind == "planned_implant":
            if slab_v:
                imp_slab = True
            if br_v:
                imp_br = True
            if ov_v:
                ov_exc = True
            contam = slab_v or br_v or ov_v
        elif tkind == "fiducial_marker":
            n_fids += 1
            contam = slab_v or br_v
            if contam:
                contam_fids += 1
        elif tkind == "vital_structure":
            if slab_v or br_v:
                vit_scat = True
            if ov_v:
                ov_exc = True
            contam = slab_v or br_v or ov_v
        else:
            if ov_v:
                ov_exc = True
            contam = ov_v

        if tkind in _CORRIDOR_KINDS and ov_frac > overall_max_ov:
            overall_max_ov = ov_frac
        if best_slab is not None and (overall_min_slab is None or best_slab < overall_min_slab):
            overall_min_slab = best_slab
        if best_br is not None and (overall_min_br is None or best_br < overall_min_br):
            overall_min_br = best_br

        per_exp.append(
            {
                "target_id": tid,
                "target_kind": tkind,
                "length_mm": t_len,
                "min_scatter_slab_clearance_mm": _clean_zero(best_slab) if best_slab is not None else None,
                "nearest_scatter_source_id": best_src,
                "min_streak_bridge_clearance_mm": _clean_zero(best_br) if best_br is not None else None,
                "nearest_streak_bridge_pair": best_pair,
                "scatter_overlap_fraction": ov_frac,
                "contaminated": contam,
            }
        )

    reasons: List[str] = []
    if imp_slab:
        reasons.append("PLANNED_IMPLANT_IN_SCATTER_SLAB")
    if imp_br:
        reasons.append("PLANNED_IMPLANT_IN_STREAK_BRIDGE")
    if contam_fids > max_fid_cnt:
        reasons.append("FIDUCIAL_CONTAMINATED_BY_ARTIFACT")
    if vit_scat:
        reasons.append("VITAL_STRUCTURE_IN_SCATTER_ZONE")
    if ov_exc:
        reasons.append("CORRIDOR_SCATTER_OVERLAP_EXCEEDED")

    reasons_t = tuple(reasons)
    passed = len(reasons_t) == 0
    return {
        "u_hat": u_hat,
        "active_bridges": bridges_exp,
        "per_target": per_exp,
        "n_metal_sources": n_src,
        "n_targets": len(tgt_list),
        "n_active_streak_bridges": len(bridges_exp),
        "n_fiducial_targets": n_fids,
        "contaminated_fiducial_count": contam_fids,
        "min_scatter_slab_clearance_mm": _clean_zero(overall_min_slab) if overall_min_slab is not None else None,
        "min_streak_bridge_clearance_mm": _clean_zero(overall_min_br) if overall_min_br is not None else None,
        "max_corridor_scatter_overlap_fraction": _clean_zero(overall_max_ov),
        "failure_reasons": reasons_t,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def _verify_and_serialize_case(
    qc: object,
    idx: int,
    seen_case_keys: set[str],
    seen_global_target_keys: set[str],
) -> Dict[str, Any]:
    prefix = f"qc_results[{idx}]"
    try:
        raw_qc = _VALIDATE_STRICT_DC(qc, _QC_FIELDS, label=prefix, expected_type=_QC_CLS)
    except PhiF06GuardError as exc:
        raise MetalArtifactStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")
    case_key = _canon_key(case_id)
    if case_key in seen_case_keys:
        raise MetalArtifactStepError(f"{prefix}: DUPLICATE_CASE_ID")
    seen_case_keys.add(case_key)

    # Validate scan_axis strictly from __dict__
    try:
        raw_axis = _VALIDATE_STRICT_DC(
            raw_qc["scan_axis"], _AXIS_FIELDS, label=f"{prefix}.scan_axis", expected_type=_AXIS_CLS
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactStepError(str(exc)) from None
    scan_origin = _req_vec3(raw_axis["scan_origin_lps"], f"{prefix}.scan_origin_lps", max_abs=_MAX_COORD_MM)
    sup_axis = _req_vec3(raw_axis["superior_axis_lps"], f"{prefix}.superior_axis_lps")
    u_unit = _safe_unit3(sup_axis, f"{prefix}.superior_axis_lps")
    cone_deg = _req_float(raw_axis["cone_beam_half_angle_deg"], f"{prefix}.cone_beam_half_angle_deg")
    if not (0.0 <= cone_deg < _MAX_CONE_HALF_ANGLE_DEG_EXCL):
        raise MetalArtifactStepError(f"{prefix}.cone_beam_half_angle_deg: OUT_OF_RANGE")
    axis_clean: Dict[str, Any] = {
        "scan_origin_lps": scan_origin,
        "superior_axis_lps": sup_axis,
        "cone_beam_half_angle_deg": cone_deg,
    }

    # Validate thresholds strictly from __dict__
    try:
        raw_thr = _VALIDATE_STRICT_DC(
            raw_qc["thresholds"], _THR_FIELDS, label=f"{prefix}.thresholds", expected_type=_THR_CLS
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactStepError(str(exc)) from None
    min_slab_thr = _req_float(
        raw_thr["min_scatter_slab_clearance_mm"], f"{prefix}.min_scatter_slab_clearance_mm", max_abs=_MAX_COORD_MM
    )
    min_br_thr = _req_float(
        raw_thr["min_streak_bridge_clearance_mm"], f"{prefix}.min_streak_bridge_clearance_mm", max_abs=_MAX_COORD_MM
    )
    max_ov_thr = _req_float(
        raw_thr["max_corridor_scatter_overlap_fraction"], f"{prefix}.max_corridor_scatter_overlap_fraction"
    )
    max_fid_thr = _req_int(
        raw_thr["max_fiducial_streak_contamination_count"], f"{prefix}.max_fiducial_streak_contamination_count"
    )
    max_span_thr = _req_float(
        raw_thr["max_inter_metal_bridge_span_mm"], f"{prefix}.max_inter_metal_bridge_span_mm", max_abs=_MAX_COORD_MM
    )
    if (
        min_slab_thr < 0.0
        or min_br_thr < 0.0
        or not (0.0 <= max_ov_thr <= 1.0)
        or max_fid_thr < 0
        or max_fid_thr > 10**9
        or max_span_thr < 0.0
    ):
        raise MetalArtifactStepError(f"{prefix}.thresholds: OUT_OF_RANGE")
    thr_clean: Dict[str, Any] = {
        "min_scatter_slab_clearance_mm": min_slab_thr,
        "min_streak_bridge_clearance_mm": min_br_thr,
        "max_corridor_scatter_overlap_fraction": max_ov_thr,
        "max_fiducial_streak_contamination_count": max_fid_thr,
        "max_inter_metal_bridge_span_mm": max_span_thr,
    }

    # Validate metal_sources strictly from __dict__ with NFKC duplicate rejection
    raw_sources = raw_qc["metal_sources"]
    if type(raw_sources) is not tuple or len(raw_sources) > _MAX_METAL_SOURCES:
        raise MetalArtifactStepError(f"{prefix}.metal_sources: INVALID_TUPLE")
    src_clean: List[Dict[str, Any]] = []
    seen_src_keys: set[str] = set()
    src_order_keys: List[Tuple[str, str]] = []
    for s_idx, src in enumerate(raw_sources):
        try:
            sd = _VALIDATE_STRICT_DC(
                src, _SRC_FIELDS, label=f"{prefix}.metal_sources[{s_idx}]", expected_type=_SRC_CLS
            )
        except PhiF06GuardError as exc:
            raise MetalArtifactStepError(str(exc)) from None
        sid = _guard_id(sd["source_id"], f"{prefix}.metal_sources[{s_idx}].source_id")
        skey = _canon_key(sid)
        if skey in seen_src_keys:
            raise MetalArtifactStepError(f"{prefix}.metal_sources: DUPLICATE_SOURCE_ID")
        seen_src_keys.add(skey)
        src_order_keys.append((skey, sid))
        ctr = _req_vec3(sd["center_lps"], f"{prefix}.metal_sources[{s_idx}].center_lps", max_abs=_MAX_COORD_MM)
        rad = _req_float(sd["radius_mm"], f"{prefix}.metal_sources[{s_idx}].radius_mm", max_abs=_MAX_COORD_MM)
        hh = _req_float(
            sd["axial_half_height_mm"], f"{prefix}.metal_sources[{s_idx}].axial_half_height_mm", max_abs=_MAX_COORD_MM
        )
        mk = sd["material_kind"]
        if rad <= 0.0 or hh <= 0.0:
            raise MetalArtifactStepError(f"{prefix}.metal_sources[{s_idx}]: NON_POSITIVE_GEOMETRY")
        if type(mk) is not str or mk not in _ALLOWED_MATERIALS:
            raise MetalArtifactStepError(f"{prefix}.metal_sources[{s_idx}]: INVALID_MATERIAL_KIND")
        src_clean.append(
            {
                "source_id": sid,
                "center_lps": ctr,
                "radius_mm": rad,
                "axial_half_height_mm": hh,
                "material_kind": mk,
            }
        )
    if src_order_keys != sorted(src_order_keys):
        raise MetalArtifactStepError(f"{prefix}.metal_sources: NOT_CANONICALLY_SORTED")

    # Validate targets strictly from __dict__ with per-case AND cross-case NFKC duplicate rejection
    raw_targets = raw_qc["targets"]
    if type(raw_targets) is not tuple or len(raw_targets) == 0 or len(raw_targets) > _MAX_TARGETS:
        raise MetalArtifactStepError(f"{prefix}.targets: INVALID_TUPLE")
    tgt_clean: List[Dict[str, Any]] = []
    seen_tgt_keys: set[str] = set()
    tgt_order_keys: List[Tuple[str, str]] = []
    for t_idx, tgt in enumerate(raw_targets):
        try:
            td = _VALIDATE_STRICT_DC(
                tgt, _TGT_FIELDS, label=f"{prefix}.targets[{t_idx}]", expected_type=_TGT_CLS
            )
        except PhiF06GuardError as exc:
            raise MetalArtifactStepError(str(exc)) from None
        tid = _guard_id(td["target_id"], f"{prefix}.targets[{t_idx}].target_id")
        tkey = _canon_key(tid)
        if tkey in seen_tgt_keys or tkey in seen_global_target_keys:
            raise MetalArtifactStepError(f"{prefix}.targets: DUPLICATE_TARGET_ID")
        seen_tgt_keys.add(tkey)
        seen_global_target_keys.add(tkey)
        tgt_order_keys.append((tkey, tid))
        tk = td["target_kind"]
        if type(tk) is not str or tk not in _ALLOWED_TARGET_KINDS:
            raise MetalArtifactStepError(f"{prefix}.targets[{t_idx}]: INVALID_TARGET_KIND")
        start = _req_vec3(td["start_lps"], f"{prefix}.targets[{t_idx}].start_lps", max_abs=_MAX_COORD_MM)
        end = _req_vec3(td["end_lps"], f"{prefix}.targets[{t_idx}].end_lps", max_abs=_MAX_COORD_MM)
        _sub3(end, start)
        trad = _req_float(td["radius_mm"], f"{prefix}.targets[{t_idx}].radius_mm", max_abs=_MAX_COORD_MM)
        if trad < 0.0:
            raise MetalArtifactStepError(f"{prefix}.targets[{t_idx}]: NEGATIVE_RADIUS")
        tgt_clean.append(
            {
                "target_id": tid,
                "target_kind": tk,
                "start_lps": start,
                "end_lps": end,
                "radius_mm": trad,
            }
        )
    if tgt_order_keys != sorted(tgt_order_keys):
        raise MetalArtifactStepError(f"{prefix}.targets: NOT_CANONICALLY_SORTED")

    # Closed failure reasons and clinical/safety governance invariants
    try:
        reasons = _VALIDATE_CLOSED_REASONS(
            raw_qc["failure_reasons"], _ALLOWED_REASONS, field_name=f"{prefix}.failure_reasons"
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise MetalArtifactStepError(f"{prefix}.status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], f"{prefix}.passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise MetalArtifactStepError(f"{prefix}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise MetalArtifactStepError(f"{prefix}.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise MetalArtifactStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise MetalArtifactStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise MetalArtifactStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")
    if raw_qc["phi_free"] is not True:
        raise MetalArtifactStepError(f"{prefix}.phi_free: MUST_BE_TRUE")

    # Defense-in-depth class-level validate (when unpatched).
    try:
        _QC_CLS.validate(qc)  # type: ignore[arg-type]
    except (_QC_ERR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise MetalArtifactStepError(f"{prefix}: CLASS_VALIDATION_FAILED") from None

    # Full independent analytical recomputation (immune to validate monkeypatching).
    exp = _independent_recompute_case(src_clean, axis_clean, tgt_clean, thr_clean)

    n_src = _req_int(raw_qc["n_metal_sources"], f"{prefix}.n_metal_sources")
    n_tgt = _req_int(raw_qc["n_targets"], f"{prefix}.n_targets")
    n_br = _req_int(raw_qc["n_active_streak_bridges"], f"{prefix}.n_active_streak_bridges")
    n_fid = _req_int(raw_qc["n_fiducial_targets"], f"{prefix}.n_fiducial_targets")
    contam_fid = _req_int(raw_qc["contaminated_fiducial_count"], f"{prefix}.contaminated_fiducial_count")
    if (
        n_src != exp["n_metal_sources"]
        or n_tgt != exp["n_targets"]
        or n_br != exp["n_active_streak_bridges"]
        or n_fid != exp["n_fiducial_targets"]
        or contam_fid != exp["contaminated_fiducial_count"]
    ):
        raise MetalArtifactStepError(f"{prefix}.counts: MISMATCH_RECOMPUTED")

    raw_bridges = raw_qc["active_bridges"]
    if type(raw_bridges) is not tuple or len(raw_bridges) != len(exp["active_bridges"]):
        raise MetalArtifactStepError(f"{prefix}.active_bridges: LENGTH_MISMATCH")
    bridges_out: List[Dict[str, Any]] = []
    for b_idx, (ab_obj, eb) in enumerate(zip(raw_bridges, exp["active_bridges"])):
        try:
            ab = _VALIDATE_STRICT_DC(
                ab_obj, _BRIDGE_FIELDS, label=f"{prefix}.active_bridges[{b_idx}]", expected_type=_BRIDGE_CLS
            )
        except PhiF06GuardError as exc:
            raise MetalArtifactStepError(str(exc)) from None
        sa_id = _guard_id(ab["source_a_id"], f"{prefix}.active_bridges[{b_idx}].source_a_id")
        sb_id = _guard_id(ab["source_b_id"], f"{prefix}.active_bridges[{b_idx}].source_b_id")
        if sa_id != eb["source_a_id"] or sb_id != eb["source_b_id"]:
            raise MetalArtifactStepError(f"{prefix}.active_bridges[{b_idx}]: PAIR_MISMATCH")
        sp_v = _req_float(ab["span_mm"], f"{prefix}.active_bridges[{b_idx}].span_mm")
        ad_v = _req_float(ab["axial_delta_mm"], f"{prefix}.active_bridges[{b_idx}].axial_delta_mm")
        rd_v = _req_float(ab["radius_mm"], f"{prefix}.active_bridges[{b_idx}].radius_mm")
        if not (_fmatch(sp_v, eb["span_mm"]) and _fmatch(ad_v, eb["axial_delta_mm"]) and _fmatch(rd_v, eb["radius_mm"])):
            raise MetalArtifactStepError(f"{prefix}.active_bridges[{b_idx}]: METRIC_MISMATCH")
        bridges_out.append(
            {
                "source_a_id": sa_id,
                "source_b_id": sb_id,
                "span_mm": sp_v,
                "axial_delta_mm": ad_v,
                "radius_mm": rd_v,
            }
        )

    opt_metrics: Dict[str, Optional[float]] = {}
    for mkey in ("min_scatter_slab_clearance_mm", "min_streak_bridge_clearance_mm"):
        av = raw_qc[mkey]
        ev = exp[mkey]
        if ev is None:
            if av is not None:
                raise MetalArtifactStepError(f"{prefix}.{mkey}: MUST_BE_NONE")
            opt_metrics[mkey] = None
        else:
            af = _req_float(av, f"{prefix}.{mkey}")
            if not _fmatch(af, ev):
                raise MetalArtifactStepError(f"{prefix}.{mkey}: MISMATCH_RECOMPUTED")
            opt_metrics[mkey] = af

    max_ov_val = _req_float(
        raw_qc["max_corridor_scatter_overlap_fraction"], f"{prefix}.max_corridor_scatter_overlap_fraction"
    )
    if not _fmatch(max_ov_val, exp["max_corridor_scatter_overlap_fraction"]):
        raise MetalArtifactStepError(f"{prefix}.max_corridor_scatter_overlap_fraction: MISMATCH_RECOMPUTED")

    raw_per = raw_qc["per_target"]
    if type(raw_per) is not tuple or len(raw_per) != len(exp["per_target"]):
        raise MetalArtifactStepError(f"{prefix}.per_target: LENGTH_MISMATCH")
    per_target_out: List[Dict[str, Any]] = []
    for p_idx, (pm_obj, em) in enumerate(zip(raw_per, exp["per_target"])):
        try:
            am = _VALIDATE_STRICT_DC(
                pm_obj, _MEAS_FIELDS, label=f"{prefix}.per_target[{p_idx}]", expected_type=_MEAS_CLS
            )
        except PhiF06GuardError as exc:
            raise MetalArtifactStepError(str(exc)) from None
        a_tid = _guard_id(am["target_id"], f"{prefix}.per_target[{p_idx}].target_id")
        a_tk = am["target_kind"]
        a_contam = _req_bool(am["contaminated"], f"{prefix}.per_target[{p_idx}].contaminated")
        if (
            a_tid != em["target_id"]
            or type(a_tk) is not str
            or a_tk != em["target_kind"]
            or a_contam is not em["contaminated"]
        ):
            raise MetalArtifactStepError(f"{prefix}.per_target[{p_idx}]: MISMATCH_RECOMPUTED")

        a_len = _req_float(am["length_mm"], f"{prefix}.per_target[{p_idx}].length_mm")
        a_ov = _req_float(am["scatter_overlap_fraction"], f"{prefix}.per_target[{p_idx}].scatter_overlap_fraction")
        if not (_fmatch(a_len, em["length_mm"]) and _fmatch(a_ov, em["scatter_overlap_fraction"])):
            raise MetalArtifactStepError(f"{prefix}.per_target[{p_idx}]: METRIC_MISMATCH")

        a_nsrc = am["nearest_scatter_source_id"]
        if a_nsrc != em["nearest_scatter_source_id"] or (a_nsrc is not None and type(a_nsrc) is not str):
            raise MetalArtifactStepError(f"{prefix}.per_target[{p_idx}].nearest_scatter_source_id: MISMATCH")
        a_npair = am["nearest_streak_bridge_pair"]
        if a_npair != em["nearest_streak_bridge_pair"]:
            raise MetalArtifactStepError(f"{prefix}.per_target[{p_idx}].nearest_streak_bridge_pair: MISMATCH")
        if a_npair is not None:
            if type(a_npair) is not tuple or len(a_npair) != 2 or type(a_npair[0]) is not str or type(a_npair[1]) is not str:
                raise MetalArtifactStepError(f"{prefix}.per_target[{p_idx}].nearest_streak_bridge_pair: INVALID_TYPE")

        row_opt: Dict[str, Optional[float]] = {}
        for fkey in ("min_scatter_slab_clearance_mm", "min_streak_bridge_clearance_mm"):
            av = am[fkey]
            ev = em[fkey]
            if ev is None:
                if av is not None:
                    raise MetalArtifactStepError(f"{prefix}.per_target[{p_idx}].{fkey}: MUST_BE_NONE")
                row_opt[fkey] = None
            else:
                af = _req_float(av, f"{prefix}.per_target[{p_idx}].{fkey}")
                if not _fmatch(af, ev):
                    raise MetalArtifactStepError(f"{prefix}.per_target[{p_idx}].{fkey}: MISMATCH")
                row_opt[fkey] = af

        per_target_out.append(
            {
                "target_id": a_tid,
                "target_kind": a_tk,
                "length_mm": a_len,
                "min_scatter_slab_clearance_mm": row_opt["min_scatter_slab_clearance_mm"],
                "nearest_scatter_source_id": a_nsrc,
                "min_streak_bridge_clearance_mm": row_opt["min_streak_bridge_clearance_mm"],
                "nearest_streak_bridge_pair": list(a_npair) if a_npair is not None else None,
                "scatter_overlap_fraction": a_ov,
                "contaminated": a_contam,
            }
        )

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise MetalArtifactStepError(f"{prefix}.verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    return {
        "case_id": case_id,
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "scan_axis": {
            "scan_origin_lps": [scan_origin[0], scan_origin[1], scan_origin[2]],
            "superior_axis_unit_lps": [u_unit[0], u_unit[1], u_unit[2]],
            "cone_beam_half_angle_deg": cone_deg,
        },
        "thresholds": thr_clean,
        "n_metal_sources": n_src,
        "n_targets": n_tgt,
        "n_active_streak_bridges": n_br,
        "n_fiducial_targets": n_fid,
        "contaminated_fiducial_count": contam_fid,
        "min_scatter_slab_clearance_mm": opt_metrics["min_scatter_slab_clearance_mm"],
        "min_streak_bridge_clearance_mm": opt_metrics["min_streak_bridge_clearance_mm"],
        "max_corridor_scatter_overlap_fraction": max_ov_val,
        "active_bridges": bridges_out,
        "per_target": per_target_out,
    }


def metal_artifact_diagnostics(
    qc_results: Sequence[MetalArtifactQC],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON diagnostics summary.

    - Re-verifies every ``MetalArtifactQC`` dataclass ``__dict__``, exact runtime types, closed
      failure reasons, canonical NFC/NFD/NFKC ID uniqueness (across ``case_id``, ``target_id``,
      and per-case ``source_id``), and full continuous 3D cone-beam scatter & streak-bridge math
      independently (surviving monkeypatching of ``MetalArtifactQC.validate`` and
      ``ivn.phi_f06_guard``).
    - Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
      ``requires_doctor_confirmation=True``, ``phi_free=True``, and ``allow_nan=False`` JSON.
    - NEVER mutates ``review_graph``.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None and type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise MetalArtifactStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")

    if type(qc_results) not in (list, tuple):
        raise MetalArtifactStepError("qc_results: INVALID_SEQUENCE_TYPE")
    if len(qc_results) == 0:
        raise MetalArtifactStepError("qc_results: EMPTY_QC_RESULTS")
    if len(qc_results) > _MAX_CASES:
        raise MetalArtifactStepError("qc_results: EXCEEDS_MAX_COUNT")

    seen_case_keys: set[str] = set()
    seen_global_target_keys: set[str] = set()
    case_rows: List[Dict[str, Any]] = []

    reason_set: set[str] = set()
    n_passed = 0
    n_failed = 0
    total_sources = 0
    total_targets = 0
    total_bridges = 0
    total_contam_fids = 0
    overall_min_slab: Optional[float] = None
    overall_min_bridge: Optional[float] = None
    overall_max_ov = 0.0

    for idx, qc in enumerate(qc_results):
        row = _verify_and_serialize_case(qc, idx, seen_case_keys, seen_global_target_keys)
        case_rows.append(row)
        if row["passed"] is True:
            n_passed += 1
        else:
            n_failed += 1
        for code in row["failure_reasons"]:
            reason_set.add(code)
        total_sources += row["n_metal_sources"]
        total_targets += row["n_targets"]
        total_bridges += row["n_active_streak_bridges"]
        total_contam_fids += row["contaminated_fiducial_count"]

        ms = row["min_scatter_slab_clearance_mm"]
        if ms is not None and (overall_min_slab is None or ms < overall_min_slab):
            overall_min_slab = ms
        mb = row["min_streak_bridge_clearance_mm"]
        if mb is not None and (overall_min_bridge is None or mb < overall_min_bridge):
            overall_min_bridge = mb
        ov = row["max_corridor_scatter_overlap_fraction"]
        if ov > overall_max_ov:
            overall_max_ov = ov

    overall_status = "PASS" if n_failed == 0 else "FAIL"
    blocking_reasons = [code for code in _CANON_REASONS_ORDER if code in reason_set]

    payload: Dict[str, Any] = {
        "diagnostics_kind": "cbct_metal_artifact_scatter_qc",
        "case_tag": clean_case_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": overall_status,
        "overall_status": overall_status,
        "passed": overall_status == "PASS",
        "blocking_reasons": blocking_reasons,
        "n_cases": len(case_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "total_metal_sources": total_sources,
        "total_targets": total_targets,
        "total_active_streak_bridges": total_bridges,
        "total_contaminated_fiducials": total_contam_fids,
        "min_scatter_slab_clearance_mm_overall": overall_min_slab,
        "min_streak_bridge_clearance_mm_overall": overall_min_bridge,
        "max_corridor_scatter_overlap_fraction_overall": _clean_zero(overall_max_ov),
        "cases": case_rows,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(
            payload,
            max_nodes=max(10_000, 32 * (total_targets + total_bridges + len(case_rows) + 1)),
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise MetalArtifactStepError(str(exc)) from None

    try:
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise MetalArtifactStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
