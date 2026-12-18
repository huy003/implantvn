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
    lip_l = math.sqrt(1.0 + slope_k * slope_k) if slope_k > 0.0 else 1.0

    def eval_g(s: float) -> float:
        zs = z0 + s * dz
        rho = math.hypot(p0[0] + s * vp[0], p0[1] + s * vp[1], p0[2] + s * vp[2])
        flare = slope_k * max(0.0, rho - src_r) if slope_k > 0.0 else 0.0
        # Wave20 P1-1: Lipschitz-normalised Euclidean lower bound phi / sqrt(1 + k^2) - t (mirrors core).
        val = (abs(zs) - src_h - flare) / lip_l - t_rad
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
    h_tot = src_h + t_rad * lip_l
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
        rho_0 = math.hypot(p0[0] + t0 * vp[0], p0[1] + t0 * vp[1], p0[2] + t0 * vp[2])
        rho_1 = math.hypot(p0[0] + t1 * vp[0], p0[1] + t1 * vp[1], p0[2] + t1 * vp[2])

        if slope_k == 0.0 or (rho_0 <= src_r and rho_1 <= src_r):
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

        c2 = alpha * alpha - (slope_k * slope_k) * a_coef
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
        if g0 < 0.0:
            r_l = _bisect(eval_g, t0, s_pk, g0)
            if r_l > t0:
                ivs.append((t0, r_l))
        if g1 < 0.0:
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


# =============================================================================
# Wave 27 Slice 5 (#218 ADAPTER-METAL-ARTIFACT-QC):
# Hardened Zero-Echo Preset Loader, Chairside CBCT Adapter, Read-Only
# ReviewGraph Validator & Clinical-Honesty Status Formatter (V2-146)
# =============================================================================

from collections.abc import Mapping as _a218_Mapping  # noqa: E402
from dataclasses import FrozenInstanceError as _a218_FrozenInstanceError  # noqa: E402
import os as _a218_os_mod  # noqa: E402
from pathlib import Path as _a218_Path  # noqa: E402
import stat as _a218_stat_mod  # noqa: E402
import sys as _a218_sys_mod  # noqa: E402
from typing import Union as _a218_Union  # noqa: E402

from ivn.metal_artifact_qc import (  # noqa: E402
    evaluate_metal_artifact_qc as _a218_EVAL_METAL_ARTIFACT_QC,
)
from ivn.review import _AuditLogList as _a218_AUDIT_LOG_LIST_CLS  # noqa: E402

# Private module-load bindings immune to post-import monkeypatching.
_a218_JSON_LOADS = json.loads
_a218_JSON_DECODE_ERROR = json.JSONDecodeError
_a218_ISFINITE = math.isfinite
_a218_HYPOT = math.hypot
_a218_COPYSIGN = math.copysign
_a218_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a218_DIAGNOSTICS_FN = metal_artifact_diagnostics

_a218_RG_ORIG_LOG_DESC = type.__getattribute__(_REVIEW_GRAPH_CLS, "__dict__").get("log")
_a218_RG_ORIG_DICT_DESC = type.__getattribute__(_REVIEW_GRAPH_CLS, "__dict__").get("__dict__")
_a218_RG_DICT_DESC_TYPE = type(_a218_RG_ORIG_DICT_DESC)

DEFAULT_METAL_ARTIFACT_QC_PRESET: _a218_Path = (
    _a218_Path(__file__).resolve().parents[4] / "config" / "presets" / "metal_artifact_qc_ivn.json"
)
_a218_MAX_PRESET_BYTES: int = 65536
_a218_MAX_DISCLAIMER_CHARS: int = 1024
_a218_MAX_PARAM_MM: float = 1.0e6
_a218_MAX_ASSUMED_RADIUS_MM: float = 25.0
_a218_MAX_FIDUCIAL_CONTAM_COUNT: int = 256
_a218_MAX_ADAPTER_METAL_SOURCES: int = 64
_a218_MAX_AFFINE_SPACING_MM: float = 50.0
_a218_MAX_VOLUME_DIM: int = 1_000_000
_a218_AFFINE_RIGID_TOL: float = 1.0e-5
_a218_AFFINE_BOTTOM_TOL: float = 1.0e-9

_a218_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a218_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a218_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "assumed_cone_beam_half_angle_deg",
        "assumed_implant_corridor_radius_mm",
        "assumed_fiducial_radius_mm",
    }
)
_a218_TARGET_REQUIRED_DICT_KEYS: FrozenSet[str] = frozenset(
    {"target_id", "target_kind", "start_lps", "end_lps"}
)
_a218_SOURCE_REQUIRED_DICT_KEYS: FrozenSet[str] = frozenset(
    {"source_id", "center_lps", "radius_mm", "axial_half_height_mm"}
)
_a218_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_a218_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})

_a218_REASON_SCAN_AXIS_AFFINE: str = "CBCT_SCAN_AXIS_CONE_ANGLE_ASSUMED"
_a218_REASON_SCAN_AXIS_UNVERIFIED: str = "CBCT_SCAN_AXIS_UNVERIFIED"
_a218_REASON_METAL_UNSURVEYED: str = "METAL_SOURCES_UNSURVEYED"
_a218_REASON_METAL_UNVERIFIED: str = "METAL_SEGMENTATION_UNVERIFIED"
_a218_REASON_TARGET_RADII_ASSUMED: str = "TARGET_CORRIDOR_RADIUS_ASSUMED"

_a218_ALLOWED_ADAPTER_REASONS: FrozenSet[str] = frozenset(
    {
        _a218_REASON_SCAN_AXIS_AFFINE,
        _a218_REASON_SCAN_AXIS_UNVERIFIED,
        _a218_REASON_METAL_UNSURVEYED,
        _a218_REASON_METAL_UNVERIFIED,
        _a218_REASON_TARGET_RADII_ASSUMED,
    }
)

_a218_UNKNOWN_METAL_QC_STATUS: str = (
    "QC vùng bóng nhiễu tán xạ và cầu vệt kim loại CBCT: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận"
)

__all__.extend(
    [
        "DEFAULT_METAL_ARTIFACT_QC_PRESET",
        "MetalArtifactQCPreset",
        "load_metal_artifact_qc_preset",
        "evaluate_cbct_metal_artifact_qc",
        "format_metal_artifact_qc_status",
    ]
)


class MetalArtifactQCPreset:
    """Validated immutable chairside preset for CBCT metal-artifact scatter & streak-bridge QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "assumed_cone_beam_half_angle_deg",
        "assumed_implant_corridor_radius_mm",
        "assumed_fiducial_radius_mm",
        "disclaimer_vi",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("MetalArtifactQCPreset cannot be subclassed")

    def __init__(
        self,
        schema_version: int,
        preset_id: str,
        preset_source: str,
        thresholds: MetalArtifactThresholds,
        assumed_cone_beam_half_angle_deg: float,
        assumed_implant_corridor_radius_mm: float,
        assumed_fiducial_radius_mm: float,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        if type(self) is not MetalArtifactQCPreset:
            raise TypeError("MetalArtifactQCPreset cannot be subclassed")
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "assumed_cone_beam_half_angle_deg", assumed_cone_beam_half_angle_deg)
        object.__setattr__(self, "assumed_implant_corridor_radius_mm", assumed_implant_corridor_radius_mm)
        object.__setattr__(self, "assumed_fiducial_radius_mm", assumed_fiducial_radius_mm)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise _a218_FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise _a218_FrozenInstanceError(f"cannot delete field {name!r}")

    def _as_tuple(self) -> Tuple[Any, ...]:
        return tuple(getattr(self, slot) for slot in self.__slots__)

    def __eq__(self, other: object) -> bool:
        if type(other) is not MetalArtifactQCPreset:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(f"{slot}={getattr(self, slot)!r}" for slot in self.__slots__)
        return f"{self.__class__.__name__}({parts})"


def _a218_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a218_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a218_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a218_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a218_reject_non_finite_preset_constant(_token: str) -> Any:
    raise MetalArtifactStepError("metal_artifact_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a218_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise MetalArtifactStepError("metal_artifact_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a218_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    max_value: float,
    strict_less_than_max: bool = False,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise MetalArtifactStepError("metal_artifact_qc_preset: NUMERIC_OVERFLOW") from None
    if not _a218_ISFINITE(fv):
        raise MetalArtifactStepError("metal_artifact_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a218_COPYSIGN(1.0, fv) < 0.0:
        raise MetalArtifactStepError("metal_artifact_qc_preset: NEGATIVE_ZERO_REJECTED")
    if strict_less_than_max:
        if fv >= max_value:
            raise MetalArtifactStepError("metal_artifact_qc_preset: PARAMETER_OUT_OF_RANGE")
    elif abs(fv) > max_value:
        raise MetalArtifactStepError("metal_artifact_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise MetalArtifactStepError("metal_artifact_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise MetalArtifactStepError("metal_artifact_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _clean_zero(fv)


def _a218_preset_exact_int(value: object, *, min_value: int, max_value: int) -> int:
    """Validate exact built-in int (rejecting bool/float/subclasses) with static error."""
    if type(value) is not int:
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_INT_PARAMETER")
    if value < min_value or value > max_value:
        raise MetalArtifactStepError("metal_artifact_qc_preset: PARAMETER_OUT_OF_RANGE")
    return value


def _a218_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a218_MAX_DISCLAIMER_CHARS:
        raise MetalArtifactStepError("metal_artifact_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise MetalArtifactStepError("metal_artifact_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a218_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a218_PHI_F06_GUARD_ERROR:
        raise MetalArtifactStepError("metal_artifact_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _a218_is_macos_root_alias(path: _a218_Path) -> bool:
    return _a218_sys_mod.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a218_assert_not_symlink_or_junction(cur: _a218_Path) -> None:
    if _a218_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise MetalArtifactStepError("metal_artifact_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a218_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise MetalArtifactStepError("metal_artifact_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a218_os_mod.lstat(cur)
    except MetalArtifactStepError:
        raise
    except OSError:
        raise MetalArtifactStepError("metal_artifact_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _a218_stat_mod.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _a218_WINDOWS_SYMLINK_REPARSE_TAGS:
        raise MetalArtifactStepError("metal_artifact_qc_preset: SYMLINK_PATH_REJECTED")


def _a218_assert_no_symlink_chain(path: _a218_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a218_Path] = None
        for part in path.parts:
            cur = _a218_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a218_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a218_Path.cwd() / path
        except OSError:
            raise MetalArtifactStepError("metal_artifact_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a218_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a218_assert_not_symlink_or_junction(cur_abs)


def _a218_read_regular_preset_text(path: _a218_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a218_assert_no_symlink_chain(path)
    try:
        lst = _a218_os_mod.lstat(path)
    except OSError:
        raise MetalArtifactStepError("metal_artifact_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a218_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a218_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a218_stat_mod.S_ISREG(lst.st_mode)
    ):
        raise MetalArtifactStepError("metal_artifact_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a218_MAX_PRESET_BYTES:
        raise MetalArtifactStepError("metal_artifact_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a218_os_mod.lstat(resolved)
    except OSError:
        raise MetalArtifactStepError("metal_artifact_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a218_stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a218_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a218_stat_mod.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise MetalArtifactStepError("metal_artifact_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a218_MAX_PRESET_BYTES:
        raise MetalArtifactStepError("metal_artifact_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a218_os_mod.O_RDONLY | getattr(_a218_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _a218_os_mod.open(_a218_os_mod.fspath(path), flags)
    except OSError:
        raise MetalArtifactStepError("metal_artifact_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a218_os_mod.fstat(fd)
        if (
            not _a218_stat_mod.S_ISREG(fst.st_mode)
            or fst.st_size > _a218_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a218_os_mod.read(fd, _a218_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a218_MAX_PRESET_BYTES:
                raise MetalArtifactStepError("metal_artifact_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except MetalArtifactStepError:
        raise
    except OSError:
        raise MetalArtifactStepError("metal_artifact_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a218_os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_UTF8") from None


def load_metal_artifact_qc_preset(
    preset_path: Optional[_a218_Union[_a218_Path, str, _a218_os_mod.PathLike]] = None,
) -> MetalArtifactQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/metal_artifact_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_METAL_ARTIFACT_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise MetalArtifactStepError("metal_artifact_qc_preset: EMPTY_PRESET_PATH")
        path = _a218_Path(preset_path)
    elif isinstance(preset_path, _a218_os_mod.PathLike):
        try:
            raw_fspath = _a218_os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise MetalArtifactStepError("metal_artifact_qc_preset: EMPTY_PRESET_PATH")
        path = _a218_Path(raw_fspath)
    else:
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_PRESET_PATH")

    text = _a218_read_regular_preset_text(path)
    try:
        raw = _a218_JSON_LOADS(
            text,
            parse_constant=_a218_reject_non_finite_preset_constant,
            object_pairs_hook=_a218_reject_duplicate_preset_keys,
        )
    except MetalArtifactStepError:
        raise
    except (_a218_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise MetalArtifactStepError("metal_artifact_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a218_PRESET_TOP_KEYS:
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise MetalArtifactStepError("metal_artifact_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a218_is_valid_preset_token(preset_id):
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _VALIDATE_CLEAN_ID(
            preset_id,
            field_name="preset_id",
            ascii_only=False,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a218_PHI_F06_GUARD_ERROR:
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a218_ALLOWED_PRESET_SOURCES:
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise MetalArtifactStepError("metal_artifact_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise MetalArtifactStepError("metal_artifact_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise MetalArtifactStepError("metal_artifact_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise MetalArtifactStepError("metal_artifact_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise MetalArtifactStepError("metal_artifact_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a218_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a218_PRESET_ASSUMPTIONS_KEYS:
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    assumed_cone_deg = _a218_preset_exact_float(
        assumptions["assumed_cone_beam_half_angle_deg"],
        allow_zero=False,
        max_value=_MAX_CONE_HALF_ANGLE_DEG_EXCL,
        strict_less_than_max=True,
    )
    assumed_implant_r = _a218_preset_exact_float(
        assumptions["assumed_implant_corridor_radius_mm"],
        allow_zero=False,
        max_value=_a218_MAX_ASSUMED_RADIUS_MM,
    )
    assumed_fiducial_r = _a218_preset_exact_float(
        assumptions["assumed_fiducial_radius_mm"],
        allow_zero=False,
        max_value=_a218_MAX_ASSUMED_RADIUS_MM,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_PARAMETERS_SECTION")

    min_slab = _a218_preset_exact_float(
        params["min_scatter_slab_clearance_mm"],
        allow_zero=True,
        max_value=_a218_MAX_PARAM_MM,
    )
    min_bridge = _a218_preset_exact_float(
        params["min_streak_bridge_clearance_mm"],
        allow_zero=True,
        max_value=_a218_MAX_PARAM_MM,
    )
    max_overlap = _a218_preset_exact_float(
        params["max_corridor_scatter_overlap_fraction"],
        allow_zero=True,
        max_value=1.0,
    )
    max_fid_count = _a218_preset_exact_int(
        params["max_fiducial_streak_contamination_count"],
        min_value=0,
        max_value=_a218_MAX_FIDUCIAL_CONTAM_COUNT,
    )
    max_bridge_span = _a218_preset_exact_float(
        params["max_inter_metal_bridge_span_mm"],
        allow_zero=True,
        max_value=_a218_MAX_PARAM_MM,
    )

    try:
        thresholds = _THR_CLS(
            min_scatter_slab_clearance_mm=min_slab,
            min_streak_bridge_clearance_mm=min_bridge,
            max_corridor_scatter_overlap_fraction=max_overlap,
            max_fiducial_streak_contamination_count=max_fid_count,
            max_inter_metal_bridge_span_mm=max_bridge_span,
        )
    except (_QC_ERR_CLS, ValueError, TypeError):
        raise MetalArtifactStepError("metal_artifact_qc_preset: INVALID_THRESHOLDS") from None

    return MetalArtifactQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_cone_beam_half_angle_deg=assumed_cone_deg,
        assumed_implant_corridor_radius_mm=assumed_implant_r,
        assumed_fiducial_radius_mm=assumed_fiducial_r,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a218_verify_review_graph(review_graph: Any) -> Dict[str, Any]:
    """Read-only inspection of optional ``ReviewGraph`` (NEVER invokes descriptors or mutates state)."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise MetalArtifactStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    for base in type.__getattribute__(_REVIEW_GRAPH_CLS, "__mro__"):
        if base is object:
            break
        cls_dict = type.__getattribute__(base, "__dict__")
        if "__dict__" in cls_dict:
            dict_desc = cls_dict["__dict__"]
            if base is _REVIEW_GRAPH_CLS:
                if dict_desc is not _a218_RG_ORIG_DICT_DESC:
                    raise MetalArtifactStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
            elif type(dict_desc) is not _a218_RG_DICT_DESC_TYPE:
                raise MetalArtifactStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
        if "a" in cls_dict or "_log_entries" in cls_dict:
            raise MetalArtifactStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
        if "log" in cls_dict and not (base is _REVIEW_GRAPH_CLS and cls_dict["log"] is _a218_RG_ORIG_LOG_DESC):
            raise MetalArtifactStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
    try:
        raw_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise MetalArtifactStepError("review_graph: MALFORMED_STATE") from None
    if type(raw_dict) is not dict or not all(type(k) is str for k in raw_dict.keys()):
        raise MetalArtifactStepError("review_graph: MALFORMED_STATE")
    if "a" not in raw_dict:
        raise MetalArtifactStepError("review_graph: MALFORMED_STATE")
    artifacts = raw_dict["a"]
    if "_log_entries" in raw_dict:
        log_entries = raw_dict["_log_entries"]
    elif "log" in raw_dict:
        log_entries = raw_dict["log"]
    else:
        raise MetalArtifactStepError("review_graph: MALFORMED_STATE")
    if type(artifacts) is not dict or type(log_entries) not in (list, _a218_AUDIT_LOG_LIST_CLS):
        raise MetalArtifactStepError("review_graph: MALFORMED_CONTAINERS")
    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": int(len(log_entries)),
    }


def _a218_coerce_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise MetalArtifactStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a218_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise MetalArtifactStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise MetalArtifactStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _a218_ISFINITE(fv):
        raise MetalArtifactStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _a218_coerce_vec3(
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
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
        and callable(getattr(value, "tolist", None))
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise MetalArtifactStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise MetalArtifactStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise MetalArtifactStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise MetalArtifactStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a218_coerce_float(raw_seq[0], code_prefix),
        _a218_coerce_float(raw_seq[1], code_prefix),
        _a218_coerce_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise MetalArtifactStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a218_coerce_affine_4x4(value: object) -> Tuple[Tuple[float, float, float, float], ...]:
    """Coerce duck-typed 4x4 affine matrix (nested tuple/list or 2D non-bool ndarray)."""
    vtype = type(value)
    raw_rows: Any
    if vtype is tuple or vtype is list:
        raw_rows = value
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 2
        and getattr(value, "shape", None) == (4, 4)
        and callable(getattr(value, "tolist", None))
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise MetalArtifactStepError("volume_affine_lps: INVALID_AFFINE_TYPE")
        raw_rows = value.tolist()  # type: ignore[union-attr]
        if type(raw_rows) is not list:
            raise MetalArtifactStepError("volume_affine_lps: INVALID_AFFINE_TYPE")
    else:
        raise MetalArtifactStepError("volume_affine_lps: INVALID_AFFINE_TYPE")

    if len(raw_rows) != 4:
        raise MetalArtifactStepError("volume_affine_lps: INVALID_AFFINE_SHAPE")
    rows: List[Tuple[float, float, float, float]] = []
    for row in raw_rows:
        if type(row) not in (tuple, list) or len(row) != 4:
            raise MetalArtifactStepError("volume_affine_lps: INVALID_AFFINE_SHAPE")
        rows.append(
            (
                _a218_coerce_float(row[0], "volume_affine_lps"),
                _a218_coerce_float(row[1], "volume_affine_lps"),
                _a218_coerce_float(row[2], "volume_affine_lps"),
                _a218_coerce_float(row[3], "volume_affine_lps"),
            )
        )
    return tuple(rows)


def _a218_validate_volume_shape_zyx(volume_shape_zyx: Any) -> Tuple[int, int, int]:
    """Validate optional ``volume_shape_zyx`` as 3 exact positive Python ints."""
    if type(volume_shape_zyx) not in (tuple, list) or len(volume_shape_zyx) != 3:
        raise MetalArtifactStepError("volume_shape_zyx: INVALID_VOLUME_SHAPE")
    dims: List[int] = []
    for d in volume_shape_zyx:
        if type(d) is not int or d <= 0 or d > _a218_MAX_VOLUME_DIM:
            raise MetalArtifactStepError("volume_shape_zyx: INVALID_VOLUME_SHAPE")
        dims.append(d)
    return (dims[0], dims[1], dims[2])


def _a218_derive_scan_axis_from_affine(
    volume_affine_lps: Any,
    assumed_cone_beam_half_angle_deg: float,
) -> CbctScanAxisSpec:
    """Validate a right-handed rigid 4x4 CBCT affine and derive ``CbctScanAxisSpec``."""
    m = _a218_coerce_affine_4x4(volume_affine_lps)
    if (
        abs(m[3][0]) > _a218_AFFINE_BOTTOM_TOL
        or abs(m[3][1]) > _a218_AFFINE_BOTTOM_TOL
        or abs(m[3][2]) > _a218_AFFINE_BOTTOM_TOL
        or abs(m[3][3] - 1.0) > _a218_AFFINE_BOTTOM_TOL
    ):
        raise MetalArtifactStepError("volume_affine_lps: INVALID_BOTTOM_ROW")

    origin = (m[0][3], m[1][3], m[2][3])
    if max(abs(origin[0]), abs(origin[1]), abs(origin[2])) > _MAX_COORD_MM:
        raise MetalArtifactStepError("volume_affine_lps: ORIGIN_OUT_OF_RANGE")

    cols = (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )
    unit_cols: List[Tuple[float, float, float]] = []
    for col in cols:
        sp = _a218_HYPOT(col[0], col[1], col[2])
        if not _a218_ISFINITE(sp) or sp <= 0.0 or sp > _a218_MAX_AFFINE_SPACING_MM:
            raise MetalArtifactStepError("volume_affine_lps: INVALID_VOXEL_SPACING")
        u = (_clean_zero(col[0] / sp), _clean_zero(col[1] / sp), _clean_zero(col[2] / sp))
        if not (_a218_ISFINITE(u[0]) and _a218_ISFINITE(u[1]) and _a218_ISFINITE(u[2])):
            raise MetalArtifactStepError("volume_affine_lps: NON_ORTHONORMAL_AFFINE")
        unit_cols.append(u)

    r0, r1, r2 = unit_cols[0], unit_cols[1], unit_cols[2]
    for i in range(3):
        for j in range(3):
            expected = 1.0 if i == j else 0.0
            if abs(_dot3(unit_cols[i], unit_cols[j]) - expected) > _a218_AFFINE_RIGID_TOL:
                raise MetalArtifactStepError("volume_affine_lps: NON_ORTHONORMAL_AFFINE")

    det_r = _dot3(r0, _cross3(r1, r2))
    if not _a218_ISFINITE(det_r) or abs(det_r - 1.0) > _a218_AFFINE_RIGID_TOL:
        raise MetalArtifactStepError("volume_affine_lps: NON_RIGHT_HANDED_AFFINE")

    try:
        return _AXIS_CLS(
            scan_origin_lps=origin,
            superior_axis_lps=r2,
            cone_beam_half_angle_deg=assumed_cone_beam_half_angle_deg,
        )
    except (_QC_ERR_CLS, ValueError, TypeError):
        raise MetalArtifactStepError("volume_affine_lps: INVALID_SCAN_AXIS_SPEC") from None


def _a218_parse_explicit_scan_axis(scan_axis: Any) -> CbctScanAxisSpec:
    if type(scan_axis) is _AXIS_CLS:
        try:
            raw = _VALIDATE_STRICT_DC(
                scan_axis,
                _AXIS_FIELDS,
                label="scan_axis",
                expected_type=_AXIS_CLS,
            )
        except _a218_PHI_F06_GUARD_ERROR:
            raise MetalArtifactStepError("scan_axis: INVALID_SCAN_AXIS_SPEC") from None
        orig = _a218_coerce_vec3(raw["scan_origin_lps"], "scan_axis.scan_origin_lps", max_abs=_MAX_COORD_MM)
        sup = _a218_coerce_vec3(raw["superior_axis_lps"], "scan_axis.superior_axis_lps", max_abs=None)
        _safe_unit3(sup, "scan_axis.superior_axis_lps")
        ang = _a218_coerce_float(raw["cone_beam_half_angle_deg"], "scan_axis.cone_beam_half_angle_deg")
        if not (0.0 <= ang < _MAX_CONE_HALF_ANGLE_DEG_EXCL):
            raise MetalArtifactStepError("scan_axis: CONE_ANGLE_OUT_OF_RANGE")
        return scan_axis

    if type(scan_axis) is dict:
        if set(scan_axis.keys()) != _AXIS_FIELDS:
            raise MetalArtifactStepError("scan_axis: INVALID_SCAN_AXIS_SPEC")
        orig = _a218_coerce_vec3(scan_axis["scan_origin_lps"], "scan_axis.scan_origin_lps", max_abs=_MAX_COORD_MM)
        sup = _a218_coerce_vec3(scan_axis["superior_axis_lps"], "scan_axis.superior_axis_lps", max_abs=None)
        _safe_unit3(sup, "scan_axis.superior_axis_lps")
        ang = _a218_coerce_float(scan_axis["cone_beam_half_angle_deg"], "scan_axis.cone_beam_half_angle_deg")
        if not (0.0 <= ang < _MAX_CONE_HALF_ANGLE_DEG_EXCL):
            raise MetalArtifactStepError("scan_axis: CONE_ANGLE_OUT_OF_RANGE")
        try:
            return _AXIS_CLS(
                scan_origin_lps=orig,
                superior_axis_lps=sup,
                cone_beam_half_angle_deg=ang,
            )
        except (_QC_ERR_CLS, ValueError, TypeError):
            raise MetalArtifactStepError("scan_axis: INVALID_SCAN_AXIS_SPEC") from None

    raise MetalArtifactStepError("scan_axis: INVALID_SCAN_AXIS_SPEC")


def _a218_parse_targets(
    targets: Any,
    preset: MetalArtifactQCPreset,
) -> Tuple[Tuple[ArtifactTargetCorridorSpec, ...], bool]:
    if type(targets) not in (list, tuple):
        raise MetalArtifactStepError("targets: INVALID_SEQUENCE_TYPE")
    n_tgt = len(targets)
    if n_tgt == 0:
        raise MetalArtifactStepError("targets: EMPTY_TARGETS")
    if n_tgt > _MAX_TARGETS:
        raise MetalArtifactStepError("targets: TOO_MANY_TARGETS")

    resolved: List[ArtifactTargetCorridorSpec] = []
    seen_keys: set[str] = set()
    target_radii_assumed = False

    for item in targets:
        if type(item) is _TGT_CLS:
            try:
                raw = _VALIDATE_STRICT_DC(
                    item,
                    _TGT_FIELDS,
                    label="target",
                    expected_type=_TGT_CLS,
                )
                clean_tid = _VALIDATE_CLEAN_ID(
                    raw["target_id"],
                    field_name="target_id",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _a218_PHI_F06_GUARD_ERROR:
                raise MetalArtifactStepError("targets: INVALID_TARGET_SPEC") from None
            tk = raw["target_kind"]
            if type(tk) is not str or tk not in _ALLOWED_TARGET_KINDS:
                raise MetalArtifactStepError("targets: INVALID_TARGET_KIND")
            _a218_coerce_vec3(raw["start_lps"], "targets.start_lps", max_abs=_MAX_COORD_MM)
            _a218_coerce_vec3(raw["end_lps"], "targets.end_lps", max_abs=_MAX_COORD_MM)
            rad = _a218_coerce_float(raw["radius_mm"], "targets.radius_mm")
            if rad < 0.0 or rad > _MAX_COORD_MM:
                raise MetalArtifactStepError("targets: INVALID_TARGET_RADIUS")
            spec = item
        elif type(item) is dict:
            keys = set(item.keys())
            if not _a218_TARGET_REQUIRED_DICT_KEYS.issubset(keys) or not keys.issubset(_TGT_FIELDS):
                raise MetalArtifactStepError("targets: INVALID_TARGET_SPEC")
            try:
                clean_tid = _VALIDATE_CLEAN_ID(
                    item["target_id"],
                    field_name="target_id",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _a218_PHI_F06_GUARD_ERROR:
                raise MetalArtifactStepError("targets: INVALID_TARGET_ID") from None
            tk = item["target_kind"]
            if type(tk) is not str or tk not in _ALLOWED_TARGET_KINDS:
                raise MetalArtifactStepError("targets: INVALID_TARGET_KIND")
            start = _a218_coerce_vec3(item["start_lps"], "targets.start_lps", max_abs=_MAX_COORD_MM)
            end = _a218_coerce_vec3(item["end_lps"], "targets.end_lps", max_abs=_MAX_COORD_MM)
            raw_rad = item.get("radius_mm")
            if raw_rad is None:
                if tk == "planned_implant":
                    rad = preset.assumed_implant_corridor_radius_mm
                    target_radii_assumed = True
                elif tk == "fiducial_marker":
                    rad = preset.assumed_fiducial_radius_mm
                    target_radii_assumed = True
                else:
                    raise MetalArtifactStepError("targets: EXPLICIT_RADIUS_REQUIRED")
            else:
                rad = _a218_coerce_float(raw_rad, "targets.radius_mm")
                if rad < 0.0 or rad > _MAX_COORD_MM:
                    raise MetalArtifactStepError("targets: INVALID_TARGET_RADIUS")
            try:
                spec = _TGT_CLS(
                    target_id=clean_tid,
                    target_kind=tk,
                    start_lps=start,
                    end_lps=end,
                    radius_mm=rad,
                )
            except (_QC_ERR_CLS, ValueError, TypeError):
                raise MetalArtifactStepError("targets: INVALID_TARGET_SPEC") from None
        else:
            raise MetalArtifactStepError("targets: INVALID_TARGET_SPEC")

        ckey = _canon_key(clean_tid)
        if ckey in seen_keys:
            raise MetalArtifactStepError("targets: DUPLICATE_TARGET_ID")
        seen_keys.add(ckey)
        resolved.append(spec)

    return tuple(resolved), target_radii_assumed


def _a218_parse_metal_sources(metal_sources: Any) -> Tuple[MetalSourceSpec, ...]:
    if type(metal_sources) not in (list, tuple):
        raise MetalArtifactStepError("metal_sources: INVALID_SEQUENCE_TYPE")
    if len(metal_sources) > _a218_MAX_ADAPTER_METAL_SOURCES:
        raise MetalArtifactStepError("metal_sources: TOO_MANY_METAL_SOURCES")

    resolved: List[MetalSourceSpec] = []
    seen_keys: set[str] = set()

    for item in metal_sources:
        if type(item) is _SRC_CLS:
            try:
                raw = _VALIDATE_STRICT_DC(
                    item,
                    _SRC_FIELDS,
                    label="metal_source",
                    expected_type=_SRC_CLS,
                )
                clean_sid = _VALIDATE_CLEAN_ID(
                    raw["source_id"],
                    field_name="source_id",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _a218_PHI_F06_GUARD_ERROR:
                raise MetalArtifactStepError("metal_sources: INVALID_METAL_SOURCE_SPEC") from None
            _a218_coerce_vec3(raw["center_lps"], "metal_sources.center_lps", max_abs=_MAX_COORD_MM)
            rad = _a218_coerce_float(raw["radius_mm"], "metal_sources.radius_mm")
            hh = _a218_coerce_float(raw["axial_half_height_mm"], "metal_sources.axial_half_height_mm")
            mk = raw["material_kind"]
            if rad <= 0.0 or rad > _MAX_COORD_MM or hh <= 0.0 or hh > _MAX_COORD_MM:
                raise MetalArtifactStepError("metal_sources: INVALID_METAL_SOURCE_GEOMETRY")
            if type(mk) is not str or mk not in _ALLOWED_MATERIALS:
                raise MetalArtifactStepError("metal_sources: INVALID_MATERIAL_KIND")
            spec = item
        elif type(item) is dict:
            keys = set(item.keys())
            if not _a218_SOURCE_REQUIRED_DICT_KEYS.issubset(keys) or not keys.issubset(_SRC_FIELDS):
                raise MetalArtifactStepError("metal_sources: INVALID_METAL_SOURCE_SPEC")
            try:
                clean_sid = _VALIDATE_CLEAN_ID(
                    item["source_id"],
                    field_name="source_id",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _a218_PHI_F06_GUARD_ERROR:
                raise MetalArtifactStepError("metal_sources: INVALID_SOURCE_ID") from None
            center = _a218_coerce_vec3(item["center_lps"], "metal_sources.center_lps", max_abs=_MAX_COORD_MM)
            rad = _a218_coerce_float(item["radius_mm"], "metal_sources.radius_mm")
            hh = _a218_coerce_float(item["axial_half_height_mm"], "metal_sources.axial_half_height_mm")
            if rad <= 0.0 or rad > _MAX_COORD_MM or hh <= 0.0 or hh > _MAX_COORD_MM:
                raise MetalArtifactStepError("metal_sources: INVALID_METAL_SOURCE_GEOMETRY")
            mk = item.get("material_kind", "metal_restoration")
            if type(mk) is not str or mk not in _ALLOWED_MATERIALS:
                raise MetalArtifactStepError("metal_sources: INVALID_MATERIAL_KIND")
            try:
                spec = _SRC_CLS(
                    source_id=clean_sid,
                    center_lps=center,
                    radius_mm=rad,
                    axial_half_height_mm=hh,
                    material_kind=mk,
                )
            except (_QC_ERR_CLS, ValueError, TypeError):
                raise MetalArtifactStepError("metal_sources: INVALID_METAL_SOURCE_SPEC") from None
        else:
            raise MetalArtifactStepError("metal_sources: INVALID_METAL_SOURCE_SPEC")

        ckey = _canon_key(clean_sid)
        if ckey in seen_keys:
            raise MetalArtifactStepError("metal_sources: DUPLICATE_SOURCE_ID")
        seen_keys.add(ckey)
        resolved.append(spec)

    return tuple(resolved)


def _a218_compute_adapter_reasons(
    *,
    scan_axis_from_affine: bool,
    scan_axis_calibrated: bool,
    metal_sources_surveyed: bool,
    metal_segmentation_verified: bool,
    target_radii_assumed: bool,
) -> Tuple[str, ...]:
    reasons: List[str] = []
    if scan_axis_from_affine:
        reasons.append(_a218_REASON_SCAN_AXIS_AFFINE)
    elif not scan_axis_calibrated:
        reasons.append(_a218_REASON_SCAN_AXIS_UNVERIFIED)

    if not metal_sources_surveyed:
        reasons.append(_a218_REASON_METAL_UNSURVEYED)
    elif not metal_segmentation_verified:
        reasons.append(_a218_REASON_METAL_UNVERIFIED)

    if target_radii_assumed:
        reasons.append(_a218_REASON_TARGET_RADII_ASSUMED)
    return tuple(reasons)


def _a218_dedup_reasons(
    upstream_reasons: Sequence[str],
    adapter_reasons: Sequence[str],
) -> Tuple[str, ...]:
    out: List[str] = []
    for code in (*upstream_reasons, *adapter_reasons):
        if code not in out:
            out.append(code)
    return tuple(out)


def evaluate_cbct_metal_artifact_qc(
    targets: Sequence[Any],
    *,
    metal_sources: Optional[Sequence[Any]] = None,
    scan_axis: Optional[Any] = None,
    volume_affine_lps: Optional[Any] = None,
    volume_shape_zyx: Optional[Any] = None,
    scan_axis_calibrated: bool = False,
    metal_segmentation_verified: bool = False,
    preset_path: Optional[_a218_Union[_a218_Path, str, _a218_os_mod.PathLike]] = None,
    case_tag: str = "cbct_step1_mar",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-146 CBCT metal-artifact scatter & streak-bridge QC.

    - Preserves upstream ``qc`` and ``diagnostics`` verbatim without mutating ``diagnostics``.
    - Enforces Rule 5 downgrade (``FAIL > UNKNOWN > PASS``): unmeasured / assumed scan axis,
      unsurveyed or unverified metal sources, or assumed target corridor radii downgrade
      upstream ``PASS`` to ``UNKNOWN`` while preserving upstream ``FAIL``.
    - Enforces anti-forgery attestation flags, read-only ``ReviewGraph`` integrity, and
      static zero-echo errors (``from None``).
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
    except _a218_PHI_F06_GUARD_ERROR:
        raise MetalArtifactStepError("case_tag: INVALID_CASE_TAG") from None

    _a218_verify_review_graph(review_graph)

    if type(scan_axis_calibrated) is not bool:
        raise MetalArtifactStepError("scan_axis_calibrated: INVALID_BOOL")
    if type(metal_segmentation_verified) is not bool:
        raise MetalArtifactStepError("metal_segmentation_verified: INVALID_BOOL")

    if volume_shape_zyx is not None:
        _a218_validate_volume_shape_zyx(volume_shape_zyx)

    preset = load_metal_artifact_qc_preset(preset_path)

    if scan_axis is None and volume_affine_lps is None:
        raise MetalArtifactStepError("scan_axis: MISSING_SCAN_AXIS_OR_AFFINE")
    if scan_axis is not None and volume_affine_lps is not None:
        raise MetalArtifactStepError("scan_axis: AMBIGUOUS_SCAN_AXIS_INPUTS")
    if scan_axis_calibrated is True and scan_axis is None:
        raise MetalArtifactStepError("scan_axis: VERIFIED_SCAN_AXIS_REQUIRED")

    if scan_axis is not None:
        scan_axis_from_affine = False
        resolved_axis = _a218_parse_explicit_scan_axis(scan_axis)
    else:
        scan_axis_from_affine = True
        resolved_axis = _a218_derive_scan_axis_from_affine(
            volume_affine_lps,
            preset.assumed_cone_beam_half_angle_deg,
        )

    if metal_sources is None:
        if metal_segmentation_verified is True:
            raise MetalArtifactStepError("metal_sources: VERIFIED_METAL_SOURCES_REQUIRED")
        metal_sources_surveyed = False
        resolved_sources: Tuple[MetalSourceSpec, ...] = ()
    else:
        metal_sources_surveyed = True
        resolved_sources = _a218_parse_metal_sources(metal_sources)

    resolved_targets, target_radii_assumed = _a218_parse_targets(targets, preset)

    try:
        qc = _a218_EVAL_METAL_ARTIFACT_QC(
            resolved_sources,
            scan_axis=resolved_axis,
            targets=resolved_targets,
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except (_QC_ERR_CLS, _a218_PHI_F06_GUARD_ERROR, ValueError, TypeError, ArithmeticError):
        raise MetalArtifactStepError("metal_artifact_qc: EVALUATION_FAILED") from None

    diag = _a218_DIAGNOSTICS_FN((qc,), case_tag=clean_case_tag, review_graph=review_graph)

    upstream_status = diag["status"]
    upstream_reasons = tuple(diag["blocking_reasons"])
    adapter_reasons = _a218_compute_adapter_reasons(
        scan_axis_from_affine=scan_axis_from_affine,
        scan_axis_calibrated=scan_axis_calibrated,
        metal_sources_surveyed=metal_sources_surveyed,
        metal_segmentation_verified=metal_segmentation_verified,
        target_radii_assumed=target_radii_assumed,
    )

    if upstream_status == "FAIL":
        effective_status = "FAIL"
        effective_passed = False
        effective_failure_reasons = _a218_dedup_reasons(upstream_reasons, adapter_reasons)
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
        effective_passed = False
        effective_failure_reasons = _a218_dedup_reasons(upstream_reasons, adapter_reasons)
    else:
        effective_status = "PASS"
        effective_passed = True
        effective_failure_reasons = ()

    return {
        "qc": qc,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "passed": effective_passed,
        "adapter_reasons": adapter_reasons,
        "failure_reasons": effective_failure_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "frame": preset.frame,
        "units": preset.units,
        "evidence_tier": preset.evidence_tier,
        "review_mode": preset.review_mode,
        "requires_doctor_confirmation": preset.requires_doctor_confirmation,
        "scan_axis_from_affine": scan_axis_from_affine,
        "scan_axis_calibrated": scan_axis_calibrated,
        "metal_sources_surveyed": metal_sources_surveyed,
        "metal_segmentation_verified": metal_segmentation_verified,
        "target_radii_assumed": target_radii_assumed,
        "cone_beam_half_angle_deg": resolved_axis.cone_beam_half_angle_deg,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_metal_artifact_qc_status(
    bundle: Optional[_a218_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format tamper-evident 3-line Vietnamese chairside status for CBCT metal-artifact QC.

    - Re-verifies governance flags, ``disclaimer_vi``, upstream ``diagnostics`` invariants,
      attestation-vs-assumption consistency, recomputed ``adapter_reasons``, and Rule-5
      precedence (``FAIL > UNKNOWN > PASS``).
    - Validates every output line via ``validate_clean_identifier(..., allow_dicom_geometry_keys=False)``
      and rejects ``/``, ``\\``, ``\u00b5``, and ``\u03bc``.
    - Fails closed to static 1-line ``UNKNOWN (QC_UNAVAILABLE)`` on any error or tamper.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a218_Mapping):
        return _a218_UNKNOWN_METAL_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_id = bundle.get("preset_id")
    preset_source = bundle.get("preset_source")
    frame = bundle.get("frame")
    units = bundle.get("units")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_confirm = bundle.get("requires_doctor_confirmation")
    disclaimer_vi = bundle.get("disclaimer_vi")

    scan_axis_from_affine = bundle.get("scan_axis_from_affine")
    scan_axis_calibrated = bundle.get("scan_axis_calibrated")
    metal_sources_surveyed = bundle.get("metal_sources_surveyed")
    metal_segmentation_verified = bundle.get("metal_segmentation_verified")
    target_radii_assumed = bundle.get("target_radii_assumed")
    cone_deg = bundle.get("cone_beam_half_angle_deg")

    bundle_upstream_status = bundle.get("upstream_status")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    bundle_failure_reasons = bundle.get("failure_reasons")

    if (
        type(diag) is not dict
        or not _a218_is_valid_preset_token(preset_id)
        or type(preset_source) is not str
        or preset_source not in _a218_ALLOWED_PRESET_SOURCES
        or type(frame) is not str
        or frame != "CBCT_LPS"
        or type(units) is not str
        or units != "mm"
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or req_confirm is not True
        or type(scan_axis_from_affine) is not bool
        or type(scan_axis_calibrated) is not bool
        or type(metal_sources_surveyed) is not bool
        or type(metal_segmentation_verified) is not bool
        or type(target_radii_assumed) is not bool
        or type(cone_deg) is not float
        or not _a218_ISFINITE(cone_deg)
        or not (0.0 <= cone_deg < _MAX_CONE_HALF_ANGLE_DEG_EXCL)
        or type(bundle_upstream_status) is not str
        or type(bundle_status) is not str
        or type(bundle_passed) is not bool
        or not isinstance(bundle_adapter_reasons, (list, tuple))
        or not isinstance(bundle_failure_reasons, (list, tuple))
    ):
        return _a218_UNKNOWN_METAL_QC_STATUS

    # Reject impossible attestation combinations.
    if scan_axis_from_affine and scan_axis_calibrated:
        return _a218_UNKNOWN_METAL_QC_STATUS
    if (not metal_sources_surveyed) and metal_segmentation_verified:
        return _a218_UNKNOWN_METAL_QC_STATUS

    try:
        _a218_validate_preset_disclaimer(disclaimer_vi)
        _VALIDATE_CLEAN_ID(
            preset_id,
            field_name="preset_id",
            ascii_only=False,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except (MetalArtifactStepError, _a218_PHI_F06_GUARD_ERROR):
        return _a218_UNKNOWN_METAL_QC_STATUS

    # Validate upstream diagnostics governance & invariants.
    if (
        diag.get("diagnostics_kind") != "cbct_metal_artifact_scatter_qc"
        or diag.get("frame") != "CBCT_LPS"
        or diag.get("units") != "mm"
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
        or diag.get("not_for_clinical_use") is not True
        or diag.get("review_graph_mutated") is not False
    ):
        return _a218_UNKNOWN_METAL_QC_STATUS

    diag_status = diag.get("status")
    diag_overall = diag.get("overall_status")
    diag_passed = diag.get("passed")
    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or diag_overall != diag_status
        or diag_passed is not (diag_status == "PASS")
    ):
        return _a218_UNKNOWN_METAL_QC_STATUS

    n_cases = diag.get("n_cases")
    n_passed = diag.get("n_passed")
    n_failed = diag.get("n_failed")
    cases = diag.get("cases")
    if (
        type(n_cases) is not int
        or n_cases != 1
        or type(n_passed) is not int
        or type(n_failed) is not int
        or n_passed + n_failed != 1
        or (n_failed == 0) is not (diag_status == "PASS")
        or type(cases) is not list
        or len(cases) != 1
        or type(cases[0]) is not dict
    ):
        return _a218_UNKNOWN_METAL_QC_STATUS

    case0 = cases[0]
    diag_reasons = diag.get("blocking_reasons")
    case0_reasons = case0.get("failure_reasons")
    if (
        not isinstance(diag_reasons, (list, tuple))
        or not isinstance(case0_reasons, (list, tuple))
        or any(type(r) is not str or r not in _ALLOWED_REASONS for r in diag_reasons)
        or tuple(diag_reasons) != tuple(case0_reasons)
        or case0.get("status") != diag_status
        or case0.get("passed") is not (diag_status == "PASS")
    ):
        return _a218_UNKNOWN_METAL_QC_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (diag_status == "FAIL" and len(diag_reasons) == 0):
        return _a218_UNKNOWN_METAL_QC_STATUS

    case0_axis = case0.get("scan_axis")
    if type(case0_axis) is not dict:
        return _a218_UNKNOWN_METAL_QC_STATUS
    case0_cone = case0_axis.get("cone_beam_half_angle_deg")
    if type(case0_cone) is not float or not _a218_ISFINITE(case0_cone) or not _fmatch(case0_cone, cone_deg):
        return _a218_UNKNOWN_METAL_QC_STATUS

    n_src = diag.get("total_metal_sources")
    n_tgt = diag.get("total_targets")
    n_br = diag.get("total_active_streak_bridges")
    n_contam_fid = diag.get("total_contaminated_fiducials")
    min_slab = diag.get("min_scatter_slab_clearance_mm_overall")
    min_bridge = diag.get("min_streak_bridge_clearance_mm_overall")
    max_ov = diag.get("max_corridor_scatter_overlap_fraction_overall")

    if (
        type(n_src) is not int
        or n_src < 0
        or n_src > _a218_MAX_ADAPTER_METAL_SOURCES
        or type(n_tgt) is not int
        or n_tgt < 1
        or n_tgt > _MAX_TARGETS
        or type(n_br) is not int
        or n_br < 0
        or type(n_contam_fid) is not int
        or n_contam_fid < 0
        or type(max_ov) is not float
        or not _a218_ISFINITE(max_ov)
        or not (0.0 <= max_ov <= 1.0)
    ):
        return _a218_UNKNOWN_METAL_QC_STATUS

    if (not metal_sources_surveyed) and n_src != 0:
        return _a218_UNKNOWN_METAL_QC_STATUS
    if n_src == 0 and (min_slab is not None or min_bridge is not None or n_br != 0 or max_ov != 0.0):
        return _a218_UNKNOWN_METAL_QC_STATUS
    if min_slab is not None and (type(min_slab) is not float or not _a218_ISFINITE(min_slab)):
        return _a218_UNKNOWN_METAL_QC_STATUS
    if min_bridge is not None and (type(min_bridge) is not float or not _a218_ISFINITE(min_bridge)):
        return _a218_UNKNOWN_METAL_QC_STATUS

    # Cross-check optional qc object when present.
    qc_obj = bundle.get("qc")
    if qc_obj is not None:
        if type(qc_obj) is not _QC_CLS:
            return _a218_UNKNOWN_METAL_QC_STATUS
        try:
            raw_qc = _VALIDATE_STRICT_DC(qc_obj, _QC_FIELDS, label="qc", expected_type=_QC_CLS)
        except _a218_PHI_F06_GUARD_ERROR:
            return _a218_UNKNOWN_METAL_QC_STATUS
        if (
            raw_qc.get("status") != diag_status
            or raw_qc.get("passed") is not (diag_status == "PASS")
            or raw_qc.get("failure_reasons") != tuple(diag_reasons)
        ):
            return _a218_UNKNOWN_METAL_QC_STATUS

    # Independently recompute adapter_reasons & Rule-5 verdict from bundle flags (X-D).
    expected_adapter_reasons = _a218_compute_adapter_reasons(
        scan_axis_from_affine=scan_axis_from_affine,
        scan_axis_calibrated=scan_axis_calibrated,
        metal_sources_surveyed=metal_sources_surveyed,
        metal_segmentation_verified=metal_segmentation_verified,
        target_radii_assumed=target_radii_assumed,
    )
    if any(type(r) is not str or r not in _a218_ALLOWED_ADAPTER_REASONS for r in bundle_adapter_reasons):
        return _a218_UNKNOWN_METAL_QC_STATUS
    if tuple(bundle_adapter_reasons) != expected_adapter_reasons:
        return _a218_UNKNOWN_METAL_QC_STATUS

    if diag_status == "FAIL":
        expected_status = "FAIL"
        expected_passed = False
        expected_failure_reasons = _a218_dedup_reasons(diag_reasons, expected_adapter_reasons)
    elif len(expected_adapter_reasons) > 0:
        expected_status = "UNKNOWN"
        expected_passed = False
        expected_failure_reasons = _a218_dedup_reasons(diag_reasons, expected_adapter_reasons)
    else:
        expected_status = "PASS"
        expected_passed = True
        expected_failure_reasons = ()

    if (
        bundle_upstream_status != diag_status
        or bundle_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_failure_reasons) != expected_failure_reasons
    ):
        return _a218_UNKNOWN_METAL_QC_STATUS

    if expected_status == "UNKNOWN":
        badge = f"UNKNOWN ({', '.join(expected_adapter_reasons)})" if expected_adapter_reasons else "UNKNOWN"
    else:
        badge = expected_status

    line1 = (
        f"QC vùng bóng nhiễu tán xạ và cầu vệt kim loại CBCT: {badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    slab_txt = "không áp dụng" if min_slab is None else f"{min_slab:.2f} mm"
    bridge_txt = "không áp dụng" if min_bridge is None else f"{min_bridge:.2f} mm"
    ov_pct = max_ov * 100.0
    reasons_suffix = f" · Lý do: {', '.join(expected_failure_reasons)}" if expected_failure_reasons else ""
    line2 = (
        f"Nguồn kim loại: {n_src} · "
        f"Mục tiêu: {n_tgt} · "
        f"Cầu vệt hoạt động: {n_br} · "
        f"Mốc nhiễm nhiễu: {n_contam_fid} · "
        f"Khoảng hở vùng tán xạ nhỏ nhất: {slab_txt} · "
        f"Khoảng hở cầu vệt nhỏ nhất: {bridge_txt} · "
        f"Chồng lấn tán xạ lớn nhất: {ov_pct:.1f}%{reasons_suffix}"
    )

    if scan_axis_from_affine:
        axis_phrase = f"trục quét và góc mở chùm tia {cone_deg:.1f} độ giả định từ biến đổi tọa độ CBCT"
    elif not scan_axis_calibrated:
        axis_phrase = f"trục quét và góc mở chùm tia {cone_deg:.1f} độ chưa xác minh"
    else:
        axis_phrase = f"trục quét và góc mở chùm tia {cone_deg:.1f} độ đã xác minh"

    if not metal_sources_surveyed:
        metal_phrase = "nguồn kim loại chưa khảo sát"
    elif not metal_segmentation_verified:
        metal_phrase = "phân đoạn nguồn kim loại chưa xác minh"
    else:
        metal_phrase = "nguồn kim loại đã xác minh"

    radius_phrase = (
        "bán kính hành lang mục tiêu dùng giá trị giả định"
        if target_radii_assumed
        else "bán kính hành lang mục tiêu do người dùng cung cấp"
    )
    line3_head = "Giả định" if expected_adapter_reasons else "Xác nhận đầu vào"
    line3 = f"{line3_head}: {axis_phrase}, {metal_phrase}, {radius_phrase} — cần bác sĩ xác nhận."

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a218_UNKNOWN_METAL_QC_STATUS
        try:
            _VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a218_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a218_PHI_F06_GUARD_ERROR:
            return _a218_UNKNOWN_METAL_QC_STATUS

    return "\n".join(lines)

