"""V2-145 (BSP-M6-08): Chairside 3D Slicer logic wrapper for surgical guide lateral
fixation-pin (anchor-pin) trajectory, bicortical purchase & safety-corridor QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Read-only with independent validation, PHI guards and ``allow_nan=False`` JSON.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``, and
  ``not_for_clinical_use=True``.
- NEVER mutates ``review_graph`` and strictly validates exact ``ReviewGraph`` runtime
  type and ``__dict__`` key hygiene (rejects subclasses and ``EvilStr`` keys).
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from ivn.fixation_pin_qc import (
    FIXATION_PIN_FAILURE_REASONS,
    FIXATION_PIN_FAILURE_REASON_SET,
    FixationPinError,
    FixationPinMeasurement,
    FixationPinPairMeasurement,
    FixationPinQC,
    FixationPinSpec,
    FixationPinThresholds,
    PlannedImplantObstacleSpec,
    VITAL_STRUCTURE_KINDS,
    VitalPolylineObstacleSpec,
    _verify_provenance,
)
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    _CONFUSABLE_MAP,
    _DASH_MAP,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph

_RG_FIELDS = frozenset(ReviewGraph().__dict__.keys())
_RG_LOG_PROP = ReviewGraph.__dict__.get("log")
_RG_DICT_DESCRIPTOR = ReviewGraph.__dict__["__dict__"]
if "_log_entries" in _RG_FIELDS:
    from ivn.review import _AuditLogList as _RG_LOG_TYPE

    _RG_LOG_KEY = "_log_entries"
else:
    _RG_LOG_TYPE = list
    _RG_LOG_KEY = "log"

__all__ = [
    "FixationPinStepError",
    "fixation_pin_diagnostics",
]

# Bind canonical guards and schema invariants at import time so post-import monkeypatching
# on ivn.phi_f06_guard or ivn.fixation_pin_qc cannot weaken verification.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_DISALLOWED_DICOM_GEOM_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)

_ALLOWED_REASONS_TUPLE: Tuple[str, ...] = tuple(FIXATION_PIN_FAILURE_REASONS)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(FIXATION_PIN_FAILURE_REASON_SET)
_ALLOWED_VITAL_KINDS: FrozenSet[str] = frozenset(VITAL_STRUCTURE_KINDS)

_PIN_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinSpec))
_IMP_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PlannedImplantObstacleSpec))
_VIT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(VitalPolylineObstacleSpec))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinThresholds))
_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinMeasurement))
_PAIR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinPairMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(FixationPinQC))

_MAX_PINS = 32
_MAX_OBSTACLES = 128
_MAX_POLYLINE_POINTS = 4096
_MAX_COORD_MM = 1e6
_MAX_LENGTH_MM = 1e4
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-9
_GJK_MAX_ITER = 256
_GJK_EXACT_ERR_MM = 1e-13
_CONTACT_TOL_MM = 1e-12


class FixationPinStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside fixation-pin diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float, rel_tol: float = _REVERIFY_REL_TOL) -> bool:
    return abs(actual - expected) <= rel_tol * max(1.0, abs(expected))


def _norm_key(identifier: str) -> str:
    mapped = identifier.translate(_CONFUSABLE_MAP).translate(_DASH_MAP)
    key = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", mapped))
    return key.casefold().replace("i\u0307", "i")


def _guard_id(value: object, field_name: str) -> str:
    try:
        out = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise FixationPinStepError(str(exc)) from None
    if out in _DISALLOWED_DICOM_GEOM_KEYS:
        raise FixationPinStepError(f"{field_name}: PHI_MARKER_DETECTED") from None
    return out


def _req_float(value: object, label: str, *, max_abs: Optional[float] = None) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise FixationPinStepError(f"{label}: INVALID_FLOAT") from None
    if max_abs is not None and abs(value) > max_abs:
        raise FixationPinStepError(f"{label}: EXCEEDS_SAFE_RANGE") from None
    return value


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise FixationPinStepError(f"{label}: INVALID_INT") from None
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise FixationPinStepError(f"{label}: INVALID_BOOL") from None
    return value


def _req_vec3(value: object, label: str, *, max_abs: Optional[float] = None) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise FixationPinStepError(f"{label}: INVALID_VEC3") from None
    return (
        _req_float(value[0], f"{label}[0]", max_abs=max_abs),
        _req_float(value[1], f"{label}[1]", max_abs=max_abs),
        _req_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise FixationPinStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise FixationPinStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise FixationPinStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION") from None
    return (ux, uy, uz)


def _validate_review_graph_strict(review_graph: object) -> None:
    """Strictly verify ReviewGraph runtime type & __dict__ key hygiene without mutating it."""
    if type(review_graph) is not ReviewGraph:
        raise FixationPinStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE") from None
    schema = ReviewGraph.__dict__
    if (
        schema.get("__dict__") is not _RG_DICT_DESCRIPTOR
        or schema.get("log") is not _RG_LOG_PROP
        or (_RG_LOG_KEY == "_log_entries" and type(_RG_LOG_PROP) is not property)
        or any(key in schema for key in _RG_FIELDS)
    ):
        raise FixationPinStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR") from None
    try:
        rg_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise FixationPinStepError("review_graph: INVALID_REVIEW_GRAPH_DICT") from None
    if type(rg_dict) is not dict:
        raise FixationPinStepError("review_graph: INVALID_REVIEW_GRAPH_DICT") from None
    if not all(type(k) is str for k in rg_dict.keys()):
        raise FixationPinStepError("review_graph: INVALID_REVIEW_GRAPH_DICT_KEYS") from None
    if rg_dict.keys() != _RG_FIELDS:
        raise FixationPinStepError("review_graph: INVALID_REVIEW_GRAPH_DICT_FIELDS") from None
    if (
        type(rg_dict["a"]) is not dict
        or any(type(key) is not str for key in rg_dict["a"])
        or type(rg_dict[_RG_LOG_KEY]) is not _RG_LOG_TYPE
        or ("_events" in _RG_FIELDS and type(rg_dict["_events"]) is not list)
    ):
        raise FixationPinStepError("review_graph: INVALID_REVIEW_GRAPH_STATE") from None


# =============================================================================
# Independent Clearance Mirror (Immune to Core Module Monkeypatching)
# =============================================================================


def _frustum_sd_mirror(pt: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> float:
    t = float(pt[0] * u[0] + pt[1] * u[1] + pt[2] * u[2])
    px = float(pt[0]) - t * float(u[0])
    py = float(pt[1]) - t * float(u[1])
    pz = float(pt[2]) - t * float(u[2])
    rho = math.hypot(px, py, pz)
    d0 = math.hypot(max(0.0, rho - r0), t)
    d2 = math.hypot(max(0.0, rho - r1), t - length_mm)
    dr = r1 - r0
    seg_l2 = dr * dr + length_mm * length_mm
    s = min(max(((rho - r0) * dr + t * length_mm) / seg_l2, 0.0), 1.0)
    d1 = math.hypot(rho - (r0 + s * dr), t - s * length_mm)
    dist = min(d0, d1, d2)
    if 0.0 < t < length_mm and rho < r0 + dr * (t / length_mm):
        return -dist
    return dist


def _project_frustum_mirror(pt: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> np.ndarray:
    t = float(np.dot(pt, u))
    perp = pt - t * u
    rho = float(np.linalg.norm(perp))
    dr = r1 - r0
    if 0.0 <= t <= length_mm and rho <= r0 + dr * (t / length_mm):
        return pt.copy()
    q = perp / rho if rho > 0.0 else np.zeros(3, dtype=np.float64)
    r_c0 = min(rho, r0)
    best_d = math.hypot(rho - r_c0, t)
    best_t, best_r = 0.0, r_c0
    r_c2 = min(rho, r1)
    d2 = math.hypot(rho - r_c2, t - length_mm)
    if d2 < best_d:
        best_d, best_t, best_r = d2, length_mm, r_c2
    seg_l2 = dr * dr + length_mm * length_mm
    s = min(max(((rho - r0) * dr + t * length_mm) / seg_l2, 0.0), 1.0)
    r_c1 = r0 + s * dr
    t_c1 = s * length_mm
    if math.hypot(rho - r_c1, t - t_c1) < best_d:
        best_t, best_r = t_c1, r_c1
    return best_t * u + best_r * q


def _frustum_support_mirror(d: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> np.ndarray:
    c1 = u * length_mm
    dn = float(np.linalg.norm(d))
    du = float(np.dot(d, u))
    dp = d - du * u
    npp = float(np.linalg.norm(dp))
    if dn == 0.0 or npp <= 1e-14 * dn:
        return c1 if du > 0.0 else np.zeros(3, dtype=np.float64)
    q = dp / npp
    p0 = r0 * q
    p1 = c1 + r1 * q
    return p0 if float(np.dot(p0, d)) >= float(np.dot(p1, d)) else p1


def _cp_seg_mirror(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, List[int], List[float]]:
    ab = b - a
    den = float(np.dot(ab, ab))
    if den <= 0.0:
        return a, [0], [1.0]
    t = -float(np.dot(a, ab)) / den
    if t <= 0.0:
        return a, [0], [1.0]
    if t >= 1.0:
        return b, [1], [1.0]
    return a + t * ab, [0, 1], [1.0 - t, t]


def _cp_tri_mirror(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, List[int], List[float]]:
    ab, ac, ao = b - a, c - a, -a
    d1, d2 = float(np.dot(ab, ao)), float(np.dot(ac, ao))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, [0], [1.0]
    bo = -b
    d3, d4 = float(np.dot(ab, bo)), float(np.dot(ac, bo))
    if d3 >= 0.0 and d4 <= d3:
        return b, [1], [1.0]
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and d1 > d3:
        w = d1 / (d1 - d3)
        return a + w * ab, [0, 1], [1.0 - w, w]
    co = -c
    d5, d6 = float(np.dot(ab, co)), float(np.dot(ac, co))
    if d6 >= 0.0 and d5 <= d6:
        return c, [2], [1.0]
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0 and d2 > d6:
        w = d2 / (d2 - d6)
        return a + w * ac, [0, 2], [1.0 - w, w]
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0 and d4 - d3 + d5 - d6 > 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), [1, 2], [1.0 - w, w]
    if va + vb + vc <= 0.0:
        # Collinear simplex. Take the best edge and retain its witness indices.
        edges = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            p, keep, weights = _cp_seg_mirror((a, b, c)[i], (a, b, c)[j])
            edges.append((p, [(i, j)[k] for k in keep], weights))
        return min(edges, key=lambda edge: float(edge[0] @ edge[0]))
    denom = 1.0 / (va + vb + vc)
    weights = [va * denom, vb * denom, vc * denom]
    return a + ab * weights[1] + ac * weights[2], [0, 1, 2], weights


def _cp_tet_mirror(pts: List[np.ndarray]) -> Tuple[Optional[np.ndarray], List[int], List[float]]:
    a, b, c, d = pts[0], pts[1], pts[2], pts[3]
    best_v: Optional[np.ndarray] = None
    best_vv = float("inf")
    best_keep = [0, 1, 2, 3]
    best_weights: List[float] = []
    volumes = [0.0] * 4
    outside = False
    for i0, i1, i2, opp in ((0, 1, 2, d), (0, 3, 1, c), (0, 2, 3, b), (1, 3, 2, a)):
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        n = np.cross(p1 - p0, p2 - p0)
        if float(np.dot(n, opp - p0)) > 0.0:
            n = -n
        volumes[6 - i0 - i1 - i2] = float(n @ p0)
        if float(np.dot(n, -p0)) > 0.0 or float(n @ (opp - p0)) == 0.0:
            outside = True
            vf, kl, weights = _cp_tri_mirror(p0, p1, p2)
            vv = float(np.dot(vf, vf))
            if vv < best_vv:
                best_vv, best_v = vv, vf
                imap = (i0, i1, i2)
                best_keep = [imap[k] for k in kl]
                best_weights = weights
    if outside:
        return best_v, best_keep, best_weights
    total = math.fsum(volumes)
    return None, [0, 1, 2, 3], [v / total for v in volumes]


def _axis_pair_mirror(
    u: np.ndarray, length: float, rel: np.ndarray, v: np.ndarray, other_length: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closest segment witnesses in the first pin's local frame."""
    # Test all four boundary minima and the unconstrained skew-line minimum.
    # Cross products avoid cancellation in 1 - (u dot v)**2 near parallel.
    pairs = []
    for s in (0.0, length):
        t = min(other_length, max(0.0, float((s * u - rel) @ v)))
        pairs.append((s * u, rel + t * v))
    for t in (0.0, other_length):
        s = min(length, max(0.0, float((rel + t * v) @ u)))
        pairs.append((s * u, rel + t * v))
    n = np.cross(u, v)
    denom = float(n @ n)
    if denom > 0.0:
        s = float(np.cross(rel, v) @ n) / denom
        t = float(np.cross(rel, u) @ n) / denom
        if 0.0 <= s <= length and 0.0 <= t <= other_length:
            pairs.append((s * u, rel + t * v))
    return min(pairs, key=lambda pair: float(np.linalg.norm(pair[0] - pair[1])))


def _pt_seg_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    if den <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = min(max(((px - ax) * dx + (py - ay) * dy) / den, 0.0), 1.0)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _frustum_pair_mirror(
    p1: np.ndarray, u1: np.ndarray, L1: float, r10: float, r11: float,
    p2: np.ndarray, u2: np.ndarray, L2: float, r20: float, r21: float,
) -> Tuple[float, bool]:
    rel = p2 - p1
    if float(np.linalg.norm(np.cross(u1, u2))) <= 1e-12:
        sgn = 1.0 if float(np.dot(u1, u2)) >= 0.0 else -1.0
        s0 = float(np.dot(rel, u1))
        d_perp = float(np.linalg.norm(rel - s0 * u1))
        t2_a, t2_b = s0, s0 + sgn * L2
        if t2_a <= t2_b:
            lo2, hi2, ra2, rb2 = t2_a, t2_b, r20, r21
        else:
            lo2, hi2, ra2, rb2 = t2_b, t2_a, r21, r20
        ov_lo, ov_hi = max(0.0, lo2), min(L1, hi2)
        if ov_lo <= ov_hi:
            for tc in (ov_lo, ov_hi):
                rr1 = r10 + (r11 - r10) * (tc / L1)
                rr2 = ra2 + (rb2 - ra2) * ((tc - lo2) / max(hi2 - lo2, 1e-15))
                if d_perp <= rr1 + rr2 + _CONTACT_TOL_MM:
                    return 0.0, True
        poly1 = [(0.0, -r10), (0.0, r10), (L1, r11), (L1, -r11)]
        poly2 = [(lo2, d_perp - ra2), (lo2, d_perp + ra2), (hi2, d_perp + rb2), (hi2, d_perp - rb2)]
        best = float("inf")
        for px, py in poly1:
            for k in range(4):
                best = min(best, _pt_seg_2d(px, py, poly2[k][0], poly2[k][1], poly2[(k + 1) % 4][0], poly2[(k + 1) % 4][1]))
        for px, py in poly2:
            for k in range(4):
                best = min(best, _pt_seg_2d(px, py, poly1[k][0], poly1[k][1], poly1[(k + 1) % 4][0], poly1[(k + 1) % 4][1]))
        return _clean_zero(max(0.0, best)), best <= _CONTACT_TOL_MM

    def sup(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        qa = _frustum_support_mirror(d, u1, L1, r10, r11)
        qb = rel + _frustum_support_mirror(-d, u2, L2, r20, r21)
        return qa - qb, qa, qb

    d0 = (0.5 * L1 * u1) - (rel + 0.5 * L2 * u2)
    if float(np.linalg.norm(d0)) < 1e-12:
        d0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w0, pa0, pb0 = sup(d0)
    simplex = [w0]
    p1_list = [pa0]
    p2_list = [pb0]
    lambdas = [1.0]
    v = w0.copy()
    prev_vv = float("inf")
    nv = float(np.linalg.norm(v))
    for _ in range(_GJK_MAX_ITER):
        vv = float(np.dot(v, v))
        if vv <= 1e-24:
            return 0.0, True
        nv = math.sqrt(vv)
        w, pa, pb = sup(-v)
        gap = vv + float(np.dot(w, -v))
        if gap / nv <= _GJK_EXACT_ERR_MM:
            return _clean_zero(nv), nv <= _CONTACT_TOL_MM
        if vv >= prev_vv * (1.0 - 1e-15) or any(float(np.dot(w - s_, w - s_)) <= 1e-28 for s_ in simplex):
            break
        prev_vv = vv
        simplex.append(w)
        p1_list.append(pa)
        p2_list.append(pb)
        n = len(simplex)
        if n == 2:
            v, keep, lambdas = _cp_seg_mirror(simplex[0], simplex[1])
        elif n == 3:
            v, keep, lambdas = _cp_tri_mirror(simplex[0], simplex[1], simplex[2])
        else:
            vq, keep, lambdas = _cp_tet_mirror(simplex)
            if vq is None:
                return 0.0, True
            v = vq
        simplex = [simplex[i] for i in keep]
        p1_list = [p1_list[i] for i in keep]
        p2_list = [p2_list[i] for i in keep]

    # The simplex weights must follow the retained vertices on both solids.
    # An end-cap start alone converges too slowly for near-parallel shafts.
    gjk_pair = (np.dot(lambdas, p1_list), np.dot(lambdas, p2_list))
    axis_pair = _axis_pair_mirror(u1, L1, rel, u2, L2)

    brent1_seed: List[Any] = [float("inf"), axis_pair[0], axis_pair[1]]

    def _sd_along_1(s: float) -> float:
        q2 = rel + _project_frustum_mirror(s * u1 - rel, u2, L2, r20, r21)
        sd = _frustum_sd_mirror(q2, u1, L1, r10, r11)
        if sd < brent1_seed[0]:
            brent1_seed[0] = sd
            brent1_seed[1] = _project_frustum_mirror(q2, u1, L1, r10, r11)
            brent1_seed[2] = q2
        return sd

    rmax = r10 + r11 + r20 + r21
    t1_a = float(np.dot(rel, u1))
    t1_b = float(np.dot(rel + L2 * u2, u1))
    bps1 = sorted(
        {
            0.0,
            L1,
            min(L1, max(0.0, min(t1_a, t1_b) - rmax)),
            min(L1, max(0.0, max(t1_a, t1_b) + rmax)),
            min(L1, max(0.0, t1_a)),
            min(L1, max(0.0, t1_b)),
            min(L1, max(0.0, float(np.dot(axis_pair[0], u1)))),
        }
    )
    if _brent_mirror(_sd_along_1, 0.0, L1) <= _CONTACT_TOL_MM:
        return 0.0, True
    for a_seg, b_seg in zip(bps1, bps1[1:]):
        if b_seg > a_seg and _brent_mirror(_sd_along_1, a_seg, b_seg) <= _CONTACT_TOL_MM:
            return 0.0, True

    brent2_seed: List[Any] = [float("inf"), axis_pair[0], axis_pair[1]]

    def _sd_along_2(s: float) -> float:
        q1 = _project_frustum_mirror(rel + s * u2, u1, L1, r10, r11)
        sd = _frustum_sd_mirror(q1 - rel, u2, L2, r20, r21)
        if sd < brent2_seed[0]:
            brent2_seed[0] = sd
            brent2_seed[1] = q1
            brent2_seed[2] = rel + _project_frustum_mirror(q1 - rel, u2, L2, r20, r21)
        return sd

    t2_a = float(np.dot(-rel, u2))
    t2_b = float(np.dot(L1 * u1 - rel, u2))
    bps2 = sorted(
        {
            0.0,
            L2,
            min(L2, max(0.0, min(t2_a, t2_b) - rmax)),
            min(L2, max(0.0, max(t2_a, t2_b) + rmax)),
            min(L2, max(0.0, t2_a)),
            min(L2, max(0.0, t2_b)),
            min(L2, max(0.0, float(np.dot(axis_pair[1] - rel, u2)))),
        }
    )
    if _brent_mirror(_sd_along_2, 0.0, L2) <= _CONTACT_TOL_MM:
        return 0.0, True
    for a_seg, b_seg in zip(bps2, bps2[1:]):
        if b_seg > a_seg and _brent_mirror(_sd_along_2, a_seg, b_seg) <= _CONTACT_TOL_MM:
            return 0.0, True

    seeds = (
        (brent1_seed[1], brent1_seed[2]),
        (brent2_seed[1], brent2_seed[2]),
        axis_pair,
        gjk_pair,
    )
    best_dist = min(float(np.linalg.norm(pa_s - pb_s)) for pa_s, pb_s in seeds)
    if best_dist <= _CONTACT_TOL_MM:
        return 0.0, True
    for cur_p1, cur_p2 in seeds:
        for _ in range(256):
            nxt_p2 = rel + _project_frustum_mirror(cur_p1 - rel, u2, L2, r20, r21)
            nxt_p1 = _project_frustum_mirror(nxt_p2, u1, L1, r10, r11)
            diff = nxt_p1 - nxt_p2
            dist = float(np.linalg.norm(diff))
            if dist <= _CONTACT_TOL_MM:
                return 0.0, True
            if dist < best_dist:
                best_dist = dist
            d_dir = diff / dist
            w_sup, _, _ = sup(-d_dir)
            if dist - float(np.dot(w_sup, d_dir)) <= _GJK_EXACT_ERR_MM:
                break
            step1, step2 = nxt_p1 - cur_p1, nxt_p2 - cur_p2
            if float(np.dot(step1, step1)) + float(np.dot(step2, step2)) <= 1e-30:
                break
            cur_p1, cur_p2 = nxt_p1, nxt_p2
    return _clean_zero(max(0.0, best_dist)), best_dist <= _CONTACT_TOL_MM


def _brent_mirror(fn, a: float, b: float) -> float:
    cg = 0.3819660112501051
    x = w = v = a + cg * (b - a)
    fx = fw = fv = fn(x)
    d = e = 0.0
    for _ in range(80):
        xm = 0.5 * (a + b)
        tol1 = 1e-14 * abs(x) + 1e-15
        tol2 = 2.0 * tol1
        if abs(x - xm) <= (tol2 - 0.5 * (b - a)):
            break
        use_golden = True
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            etemp = e
            e = d
            if abs(p) < abs(0.5 * q * etemp) and p > q * (a - x) and p < q * (b - x):
                d = p / q
                u_pt = x + d
                if (u_pt - a) < tol2 or (b - u_pt) < tol2:
                    d = tol1 if xm >= x else -tol1
                use_golden = False
        if use_golden:
            e = (a - x) if x >= xm else (b - x)
            d = cg * e
        u_pt = (x + d) if abs(d) >= tol1 else (x + (tol1 if d > 0.0 else -tol1))
        fu = fn(u_pt)
        if fu <= fx:
            if u_pt >= x:
                a = x
            else:
                b = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u_pt, fu
        else:
            if u_pt < x:
                a = u_pt
            else:
                b = u_pt
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u_pt, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u_pt, fu
    return min(fx, fn(a), fn(b))


def _seg_hits_cyl_mirror(q0: np.ndarray, q1: np.ndarray, u: np.ndarray, length_mm: float, radius: float) -> bool:
    dq = q1 - q0
    t0 = float(np.dot(q0, u))
    dt = float(np.dot(dq, u))
    s_lo, s_hi = 0.0, 1.0
    if abs(dt) <= 1e-15:
        if t0 < -1e-12 or t0 > length_mm + 1e-12:
            return False
    else:
        a, b = -t0 / dt, (length_mm - t0) / dt
        if a > b:
            a, b = b, a
        s_lo, s_hi = max(s_lo, a), min(s_hi, b)
        if s_lo > s_hi + 1e-12:
            return False
        if s_lo > s_hi:
            s_lo = s_hi = 0.5 * (s_lo + s_hi)
    p0, dp = q0 - t0 * u, dq - dt * u
    qa, qb = float(np.dot(dp, dp)), float(np.dot(p0, dp))
    s_min = s_lo if qa <= 1e-24 else min(max(-qb / qa, s_lo), s_hi)
    v_min = p0 + s_min * dp
    return float(np.dot(v_min, v_min)) <= (radius + _CONTACT_TOL_MM) ** 2


def _pin_cyl_mirror(pin_c: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, float, float]:
    p0 = np.asarray(pin_c["entry_point_lps"], dtype=np.float64)
    u = np.asarray(pin_c["axis_unit_lps"], dtype=np.float64)
    total_len = pin_c["sleeve_to_bone_offset_mm"] + pin_c["drilling_depth_mm"] + pin_c["drill_tip_overextend_mm"]
    return p0, u, total_len, pin_c["pin_radius_mm"]


def _pin_to_implants_mirror(pin_c: Dict[str, Any], imps_c: Sequence[Dict[str, Any]]) -> Tuple[float, bool]:
    p0, u, plen, prad = _pin_cyl_mirror(pin_c)
    best = float("inf")
    for imp in imps_c:
        c0 = np.asarray(imp["coronal_center_lps"], dtype=np.float64)
        c1 = np.asarray(imp["apical_center_lps"], dtype=np.float64)
        dv = c1 - c0
        ilen = float(np.linalg.norm(dv))
        u_imp = dv / ilen
        d, col = _frustum_pair_mirror(p0, u, plen, prad, prad, c0, u_imp, ilen, imp["coronal_radius_mm"], imp["apical_radius_mm"])
        if col:
            return 0.0, True
        if d < best:
            best = d
    return _clean_zero(best), False


def _pin_to_vitals_mirror(pin_c: Dict[str, Any], vits_c: Sequence[Dict[str, Any]]) -> Tuple[float, bool]:
    p0, u, plen, prad = _pin_cyl_mirror(pin_c)
    best = float("inf")
    for vit in vits_c:
        arr = np.asarray(vit["points_lps"], dtype=np.float64)
        srad = vit["safety_radius_mm"]
        for m in range(len(arr) - 1):
            qa = arr[m] - p0
            qb = arr[m + 1] - p0
            if _seg_hits_cyl_mirror(qa, qb, u, plen, prad):
                d_cyl = 0.0
            else:
                edge = qb - qa
                if float(np.dot(edge, edge)) <= 1e-24:
                    d_cyl = max(0.0, _frustum_sd_mirror(qa, u, plen, prad, prad))
                else:
                    d_cyl = max(
                        0.0,
                        _brent_mirror(lambda s, _qa=qa, _e=edge: _frustum_sd_mirror(_qa + s * _e, u, plen, prad, prad), 0.0, 1.0),
                    )
            gap = d_cyl - srad
            if gap <= _CONTACT_TOL_MM:
                return 0.0, True
            if gap < best:
                best = gap
    return _clean_zero(best), False


def _pin_pair_mirror(
    a_c: Dict[str, Any], b_c: Dict[str, Any], entry_a: Optional[float], entry_b: Optional[float],
) -> Tuple[float, bool, float]:
    pa, ua, la, ra = _pin_cyl_mirror(a_c)
    pb, ub, lb, rb = _pin_cyl_mirror(b_c)
    d, col = _frustum_pair_mirror(pa, ua, la, ra, ra, pb, ub, lb, rb, rb)
    if entry_a is None or entry_b is None:
        return d, col, 0.0
    anchor_a = pa + entry_a * ua
    anchor_b = pb + entry_b * ub
    span = _clean_zero(float(np.linalg.norm(anchor_b - anchor_a)))
    return d, col, span


def _derive_pin_reasons_mirror(
    *,
    bone_eng: float,
    lingual_protr: float,
    skive_deg: Optional[float],
    imp_clr: Optional[float],
    imp_col: bool,
    vit_clr: Optional[float],
    vit_col: bool,
    th: Dict[str, Any],
) -> Tuple[str, ...]:
    found: Set[str] = set()
    if bone_eng <= 0.0 or bone_eng < th["min_bone_engagement_mm"] - _btol(th["min_bone_engagement_mm"]):
        found.add("INSUFFICIENT_BONE_ENGAGEMENT")
    if lingual_protr > th["max_lingual_protrusion_mm"] + _btol(th["max_lingual_protrusion_mm"]):
        found.add("LINGUAL_CORTEX_OVERPENETRATION")
    if skive_deg is None or (
        skive_deg > th["max_entry_skive_angle_deg"] + _btol(th["max_entry_skive_angle_deg"])
    ):
        found.add("ENTRY_SKIVE_ANGLE_EXCEEDED")
    if imp_clr is not None and (
        imp_col or imp_clr < th["min_implant_clearance_mm"] - _btol(th["min_implant_clearance_mm"])
    ):
        found.add("IMPLANT_CLEARANCE_VIOLATION")
    if vit_clr is not None and (
        vit_col
        or vit_clr < th["min_vital_structure_clearance_mm"] - _btol(th["min_vital_structure_clearance_mm"])
    ):
        found.add("VITAL_STRUCTURE_CLEARANCE_VIOLATION")
    return tuple(r for r in _ALLOWED_REASONS_TUPLE if r in found)


def fixation_pin_diagnostics(
    qc_result: FixationPinQC,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON summary.

    - Re-verifies every dataclass ``__dict__``, exact runtime type, NFC/NFD unique IDs,
      closed 9-code failure reasons, pin-to-implant / pin-to-vital / inter-pin clearances,
      pin spread span, and status/passed verdicts independently (immune to monkeypatching
      of ``FixationPinQC.validate`` or ``ivn.phi_f06_guard``).
    - NEVER mutates ``review_graph`` and NEVER claims clinical approval.
    - Guarantees zero-echo PHI / DICOM / Vietnamese / F06 protection and ``allow_nan=False`` JSON.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None:
        _validate_review_graph_strict(review_graph)

    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc_result,
            _QC_FIELDS,
            label="qc_result",
            expected_type=FixationPinQC,
        )
    except PhiF06GuardError as exc:
        raise FixationPinStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], "case_id")

    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THR_FIELDS,
            label="thresholds",
            expected_type=FixationPinThresholds,
        )
    except PhiF06GuardError as exc:
        raise FixationPinStepError(str(exc)) from None

    min_pin_count = _req_int(raw_th["min_pin_count"], "thresholds.min_pin_count")
    if min_pin_count < 1 or min_pin_count > _MAX_PINS:
        raise FixationPinStepError("thresholds.min_pin_count: OUT_OF_RANGE") from None
    th_clean: Dict[str, Any] = {"min_pin_count": min_pin_count}
    for tkey in (
        "min_bone_engagement_mm",
        "max_lingual_protrusion_mm",
        "min_implant_clearance_mm",
        "min_vital_structure_clearance_mm",
        "min_inter_pin_clearance_mm",
        "min_pin_spread_span_mm",
    ):
        tv = _req_float(raw_th[tkey], f"thresholds.{tkey}", max_abs=_MAX_COORD_MM)
        if tv < 0.0:
            raise FixationPinStepError(f"thresholds.{tkey}: MUST_BE_NON_NEGATIVE") from None
        th_clean[tkey] = _clean_zero(tv)
    skive_thr = _req_float(raw_th["max_entry_skive_angle_deg"], "thresholds.max_entry_skive_angle_deg", max_abs=90.0)
    if not (0.0 <= skive_thr <= 90.0):
        raise FixationPinStepError("thresholds.max_entry_skive_angle_deg: OUT_OF_RANGE") from None
    th_clean["max_entry_skive_angle_deg"] = _clean_zero(skive_thr)

    raw_pins = raw_qc["pins"]
    if type(raw_pins) is not tuple or len(raw_pins) > _MAX_PINS:
        raise FixationPinStepError("pins: INVALID_TUPLE_OR_COUNT") from None
    pins_clean: List[Dict[str, Any]] = []
    seen_pins: Set[str] = set()
    for idx, pin in enumerate(raw_pins):
        try:
            pd = _validate_strict_dataclass_dict(pin, _PIN_FIELDS, label=f"pins[{idx}]", expected_type=FixationPinSpec)
        except PhiF06GuardError as exc:
            raise FixationPinStepError(str(exc)) from None
        pid = _guard_id(pd["pin_id"], f"pins[{idx}].pin_id")
        nk = _norm_key(pid)
        if nk in seen_pins:
            raise FixationPinStepError("pins: DUPLICATE_PIN_ID") from None
        seen_pins.add(nk)
        entry = _req_vec3(pd["entry_point_lps"], f"pins[{idx}].entry_point_lps", max_abs=_MAX_COORD_MM)
        ax_raw = _req_vec3(pd["axis_entry_to_tip_lps"], f"pins[{idx}].axis_entry_to_tip_lps")
        ax_u = _safe_unit3(ax_raw, f"pins[{idx}].axis_entry_to_tip_lps")
        prad = _req_float(pd["pin_radius_mm"], f"pins[{idx}].pin_radius_mm", max_abs=_MAX_LENGTH_MM)
        off = _req_float(pd["sleeve_to_bone_offset_mm"], f"pins[{idx}].sleeve_to_bone_offset_mm", max_abs=_MAX_LENGTH_MM)
        depth = _req_float(pd["drilling_depth_mm"], f"pins[{idx}].drilling_depth_mm", max_abs=_MAX_LENGTH_MM)
        over = _req_float(pd["drill_tip_overextend_mm"], f"pins[{idx}].drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
        if prad <= 0.0 or off < 0.0 or depth <= 0.0 or over < 0.0:
            raise FixationPinStepError(f"pins[{idx}]: INVALID_DIMENSIONS") from None
        pins_clean.append(
            {
                "pin_id": pid,
                "entry_point_lps": entry,
                "axis_unit_lps": ax_u,
                "pin_radius_mm": prad,
                "sleeve_to_bone_offset_mm": off,
                "drilling_depth_mm": depth,
                "drill_tip_overextend_mm": over,
            }
        )

    raw_imps = raw_qc["planned_implants"]
    if type(raw_imps) is not tuple or len(raw_imps) > _MAX_OBSTACLES:
        raise FixationPinStepError("planned_implants: INVALID_TUPLE_OR_COUNT") from None
    imps_clean: List[Dict[str, Any]] = []
    seen_imps: Set[str] = set()
    for idx, imp in enumerate(raw_imps):
        try:
            imd = _validate_strict_dataclass_dict(
                imp, _IMP_FIELDS, label=f"planned_implants[{idx}]", expected_type=PlannedImplantObstacleSpec
            )
        except PhiF06GuardError as exc:
            raise FixationPinStepError(str(exc)) from None
        sid = _guard_id(imd["site_id"], f"planned_implants[{idx}].site_id")
        nk = _norm_key(sid)
        if nk in seen_imps:
            raise FixationPinStepError("planned_implants: DUPLICATE_SITE_ID") from None
        seen_imps.add(nk)
        c0 = _req_vec3(imd["coronal_center_lps"], f"planned_implants[{idx}].coronal_center_lps", max_abs=_MAX_COORD_MM)
        c1 = _req_vec3(imd["apical_center_lps"], f"planned_implants[{idx}].apical_center_lps", max_abs=_MAX_COORD_MM)
        if math.hypot(c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]) <= 1e-9:
            raise FixationPinStepError(f"planned_implants[{idx}]: DEGENERATE_IMPLANT_AXIS") from None
        r0 = _req_float(imd["coronal_radius_mm"], f"planned_implants[{idx}].coronal_radius_mm", max_abs=_MAX_LENGTH_MM)
        r1 = _req_float(imd["apical_radius_mm"], f"planned_implants[{idx}].apical_radius_mm", max_abs=_MAX_LENGTH_MM)
        if r0 <= 0.0 or r1 <= 0.0:
            raise FixationPinStepError(f"planned_implants[{idx}]: RADII_MUST_BE_POSITIVE") from None
        imps_clean.append(
            {
                "site_id": sid,
                "coronal_center_lps": c0,
                "apical_center_lps": c1,
                "coronal_radius_mm": r0,
                "apical_radius_mm": r1,
            }
        )

    raw_vits = raw_qc["vital_structures"]
    if type(raw_vits) is not tuple or len(raw_vits) > _MAX_OBSTACLES:
        raise FixationPinStepError("vital_structures: INVALID_TUPLE_OR_COUNT") from None
    vits_clean: List[Dict[str, Any]] = []
    seen_vits: Set[str] = set()
    for idx, vit in enumerate(raw_vits):
        try:
            vd = _validate_strict_dataclass_dict(
                vit, _VIT_FIELDS, label=f"vital_structures[{idx}]", expected_type=VitalPolylineObstacleSpec
            )
        except PhiF06GuardError as exc:
            raise FixationPinStepError(str(exc)) from None
        vid = _guard_id(vd["structure_id"], f"vital_structures[{idx}].structure_id")
        nk = _norm_key(vid)
        if nk in seen_vits:
            raise FixationPinStepError("vital_structures: DUPLICATE_STRUCTURE_ID") from None
        seen_vits.add(nk)
        kind = vd["structure_kind"]
        if type(kind) is not str or kind not in _ALLOWED_VITAL_KINDS:
            raise FixationPinStepError(f"vital_structures[{idx}].structure_kind: INVALID") from None
        pts = vd["points_lps"]
        if type(pts) is not tuple or len(pts) < 2 or len(pts) > _MAX_POLYLINE_POINTS:
            raise FixationPinStepError(f"vital_structures[{idx}].points_lps: INVALID") from None
        clean_pts = tuple(_req_vec3(pt, f"vital_structures[{idx}].points_lps[{pi}]", max_abs=_MAX_COORD_MM) for pi, pt in enumerate(pts))
        if math.fsum(math.dist(a, b) for a, b in zip(clean_pts, clean_pts[1:])) <= 1e-9:
            raise FixationPinStepError("vital_structure: DEGENERATE_POLYLINE") from None
        srad = _req_float(vd["safety_radius_mm"], f"vital_structures[{idx}].safety_radius_mm", max_abs=_MAX_LENGTH_MM)
        if srad < 0.0:
            raise FixationPinStepError(f"vital_structures[{idx}].safety_radius_mm: NEGATIVE") from None
        vits_clean.append(
            {
                "structure_id": vid,
                "structure_kind": kind,
                "points_lps": clean_pts,
                "safety_radius_mm": srad,
            }
        )

    n_pins = _req_int(raw_qc["n_pins"], "n_pins")
    n_pairs = _req_int(raw_qc["n_pairs"], "n_pairs")
    n_imps = _req_int(raw_qc["n_planned_implants"], "n_planned_implants")
    n_vits = _req_int(raw_qc["n_vital_structures"], "n_vital_structures")
    if n_pins != len(pins_clean) or n_imps != len(imps_clean) or n_vits != len(vits_clean):
        raise FixationPinStepError("counts: MISMATCH") from None

    mesh_valid = _req_bool(raw_qc["bone_mesh_valid"], "bone_mesh_valid")
    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise FixationPinStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise FixationPinStepError("status: INVALID_STATUS") from None
    passed = _req_bool(raw_qc["passed"], "passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise FixationPinStepError("frame: MUST_BE_CBCT_LPS") from None
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise FixationPinStepError("units: MUST_BE_MM") from None
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise FixationPinStepError("evidence_tier: MUST_BE_ESTIMATED") from None
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise FixationPinStepError("review_mode: MUST_BE_DRAFT_AI") from None
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise FixationPinStepError("requires_doctor_confirmation: MUST_BE_TRUE") from None

    # Defense-in-depth class-level validate call (when unpatched)
    try:
        FixationPinQC.validate(qc_result)
    except (FixationPinError, PhiF06GuardError) as exc:
        raise FixationPinStepError(str(exc)) from None

    raw_per = raw_qc["per_pin"]
    raw_pairs = raw_qc["pairwise"]
    if type(raw_per) is not tuple or type(raw_pairs) is not tuple:
        raise FixationPinStepError("measurements: MUST_BE_TUPLES") from None

    metric_keys = (
        "min_bone_engagement_mm",
        "max_lingual_protrusion_mm",
        "max_entry_skive_angle_deg",
        "min_implant_clearance_mm",
        "min_vital_structure_clearance_mm",
        "min_inter_pin_clearance_mm",
        "pin_spread_span_mm",
    )
    per_out: List[Dict[str, Any]] = []
    pair_out: List[Dict[str, Any]] = []
    metrics_out: Dict[str, Optional[float]] = {}

    if not mesh_valid:
        if len(raw_per) != 0 or len(raw_pairs) != 0 or n_pairs != 0:
            raise FixationPinStepError("invalid_mesh: MEASUREMENTS_MUST_BE_EMPTY") from None
        for mkey in metric_keys:
            if raw_qc[mkey] is not None:
                raise FixationPinStepError(f"{mkey}: MUST_BE_NONE_WHEN_MESH_INVALID") from None
            metrics_out[mkey] = None
        exp_bad: List[str] = []
        if n_pins < min_pin_count:
            exp_bad.append("INSUFFICIENT_FIXATION_PINS")
        exp_bad.append("MESH_TOPOLOGY_INVALID")
        if reasons != tuple(exp_bad) or passed is not False or status != "FAIL":
            raise FixationPinStepError("invalid_mesh: MUST_FAIL_WITH_MESH_TOPOLOGY_INVALID") from None
    elif n_pins == 0:
        if len(raw_per) != 0 or len(raw_pairs) != 0 or n_pairs != 0:
            raise FixationPinStepError("empty_pins: MEASUREMENTS_MUST_BE_EMPTY") from None
        for mkey in metric_keys:
            if raw_qc[mkey] is not None:
                raise FixationPinStepError(f"{mkey}: MUST_BE_NONE_WHEN_EMPTY") from None
            metrics_out[mkey] = None
        if reasons != ("INSUFFICIENT_FIXATION_PINS",) or passed is not False or status != "FAIL":
            raise FixationPinStepError("empty_pins: MUST_FAIL_WITH_INSUFFICIENT_FIXATION_PINS") from None
    else:
        exp_n_pairs = (n_pins * (n_pins - 1)) // 2
        if len(raw_per) != n_pins or n_pairs != exp_n_pairs or len(raw_pairs) != exp_n_pairs:
            raise FixationPinStepError("measurements: LENGTH_MISMATCH") from None

        top_reason_set: Set[str] = set()
        if n_pins < min_pin_count:
            top_reason_set.add("INSUFFICIENT_FIXATION_PINS")

        engs: List[float] = []
        protrs: List[float] = []
        skives: List[float] = []
        imp_clrs: List[float] = []
        vit_clrs: List[float] = []

        for idx, (pc, pm) in enumerate(zip(pins_clean, raw_per)):
            try:
                am = _validate_strict_dataclass_dict(
                    pm, _MEAS_FIELDS, label=f"per_pin[{idx}]", expected_type=FixationPinMeasurement
                )
            except PhiF06GuardError as exc:
                raise FixationPinStepError(str(exc)) from None
            m_pid = _guard_id(am["pin_id"], f"per_pin[{idx}].pin_id")
            if m_pid != pc["pin_id"]:
                raise FixationPinStepError(f"per_pin[{idx}]: PIN_ID_MISMATCH") from None
            m_ax = _req_vec3(am["axis_unit_lps"], f"per_pin[{idx}].axis_unit_lps", max_abs=2.0)
            if abs(math.hypot(*m_ax) - 1.0) > 1e-9:
                raise FixationPinStepError(f"per_pin[{idx}].axis_unit_lps: NOT_UNIT_VECTOR") from None
            for c_i in range(3):
                if not _fmatch(m_ax[c_i], pc["axis_unit_lps"][c_i], rel_tol=1e-9):
                    raise FixationPinStepError(f"per_pin[{idx}].axis_unit_lps: MISMATCH") from None
            m_pr = _req_float(am["pin_radius_mm"], f"per_pin[{idx}].pin_radius_mm", max_abs=_MAX_LENGTH_MM)
            m_off = _req_float(am["sleeve_to_bone_offset_mm"], f"per_pin[{idx}].sleeve_to_bone_offset_mm", max_abs=_MAX_LENGTH_MM)
            m_dep = _req_float(am["drilling_depth_mm"], f"per_pin[{idx}].drilling_depth_mm", max_abs=_MAX_LENGTH_MM)
            m_ov = _req_float(am["drill_tip_overextend_mm"], f"per_pin[{idx}].drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
            if (
                not _fmatch(m_pr, pc["pin_radius_mm"], rel_tol=1e-12)
                or not _fmatch(m_off, pc["sleeve_to_bone_offset_mm"], rel_tol=1e-12)
                or not _fmatch(m_dep, pc["drilling_depth_mm"], rel_tol=1e-12)
                or not _fmatch(m_ov, pc["drill_tip_overextend_mm"], rel_tol=1e-12)
            ):
                raise FixationPinStepError(f"per_pin[{idx}]: DIMENSIONS_MISMATCH") from None

            has_entry = _req_bool(am["has_bone_entry"], f"per_pin[{idx}].has_bone_entry")
            b_eng = _req_float(am["bone_engagement_mm"], f"per_pin[{idx}].bone_engagement_mm", max_abs=2.0 * _MAX_LENGTH_MM)
            l_protr = _req_float(am["lingual_protrusion_mm"], f"per_pin[{idx}].lingual_protrusion_mm", max_abs=3.0 * _MAX_LENGTH_MM)
            if b_eng < 0.0 or l_protr < 0.0 or b_eng > m_dep + m_ov + 1e-9 or l_protr > m_off + m_dep + m_ov + 1e-9:
                raise FixationPinStepError(f"per_pin[{idx}]: BONE_METRIC_OUT_OF_RANGE") from None

            sk_raw = am["entry_skive_angle_deg"]
            entry_t = am["bone_entry_t_mm"]
            if not has_entry:
                if b_eng != 0.0 or l_protr != 0.0 or sk_raw is not None or entry_t is not None:
                    raise FixationPinStepError(f"per_pin[{idx}]: NONZERO_BONE_METRIC_WITHOUT_ENTRY") from None
                sk_v: Optional[float] = None
            else:
                sk_v = _req_float(sk_raw, f"per_pin[{idx}].entry_skive_angle_deg", max_abs=90.0)
                if not (0.0 <= sk_v <= 90.0):
                    raise FixationPinStepError(f"per_pin[{idx}].entry_skive_angle_deg: OUT_OF_RANGE") from None
                skives.append(sk_v)
                entry_t = _req_float(entry_t, f"per_pin[{idx}].bone_entry_t_mm")
                end = m_off + m_dep + m_ov
                max_sum = (end - entry_t) if b_eng > 0.0 else end
                if not 0.0 <= entry_t < end or b_eng + l_protr > max_sum + 1e-9:
                    raise FixationPinStepError(f"per_pin[{idx}].bone_entry_t_mm: OUT_OF_RANGE") from None

            imp_col = _req_bool(am["implant_collision"], f"per_pin[{idx}].implant_collision")
            imp_clr_raw = am["min_implant_clearance_mm"]
            if n_imps == 0:
                if imp_clr_raw is not None or imp_col is not False:
                    raise FixationPinStepError(f"per_pin[{idx}]: UNEXPECTED_IMPLANT_CLEARANCE") from None
                imp_clr: Optional[float] = None
            else:
                imp_clr = _req_float(imp_clr_raw, f"per_pin[{idx}].min_implant_clearance_mm", max_abs=_MAX_COORD_MM)
                exp_ic, exp_icol = _pin_to_implants_mirror(pc, imps_clean)
                if imp_col is not exp_icol or not _fmatch(imp_clr, exp_ic, rel_tol=1e-9):
                    raise FixationPinStepError(f"per_pin[{idx}]: IMPLANT_CLEARANCE_MISMATCH_RECOMPUTED") from None
                imp_clrs.append(imp_clr)

            vit_col = _req_bool(am["vital_collision"], f"per_pin[{idx}].vital_collision")
            vit_clr_raw = am["min_vital_structure_clearance_mm"]
            if n_vits == 0:
                if vit_clr_raw is not None or vit_col is not False:
                    raise FixationPinStepError(f"per_pin[{idx}]: UNEXPECTED_VITAL_CLEARANCE") from None
                vit_clr: Optional[float] = None
            else:
                vit_clr = _req_float(vit_clr_raw, f"per_pin[{idx}].min_vital_structure_clearance_mm", max_abs=_MAX_COORD_MM)
                exp_vc, exp_vcol = _pin_to_vitals_mirror(pc, vits_clean)
                if vit_col is not exp_vcol or not _fmatch(vit_clr, exp_vc, rel_tol=1e-9):
                    raise FixationPinStepError(f"per_pin[{idx}]: VITAL_CLEARANCE_MISMATCH_RECOMPUTED") from None
                vit_clrs.append(vit_clr)

            try:
                m_reasons = _validate_closed_failure_reasons(
                    am["failure_reasons"], _ALLOWED_REASONS, field_name=f"per_pin[{idx}].failure_reasons"
                )
            except PhiF06GuardError as exc:
                raise FixationPinStepError(str(exc)) from None
            m_passed = _req_bool(am["passed"], f"per_pin[{idx}].passed")

            exp_pin_reasons = _derive_pin_reasons_mirror(
                bone_eng=b_eng,
                lingual_protr=l_protr,
                skive_deg=sk_v,
                imp_clr=imp_clr,
                imp_col=imp_col,
                vit_clr=vit_clr,
                vit_col=vit_col,
                th=th_clean,
            )
            if m_reasons != exp_pin_reasons or m_passed is not (len(exp_pin_reasons) == 0):
                raise FixationPinStepError(f"per_pin[{idx}]: VERDICT_CONTRADICTS_METRICS") from None
            top_reason_set.update(exp_pin_reasons)

            engs.append(b_eng)
            protrs.append(l_protr)
            per_out.append(
                {
                    "pin_id": m_pid,
                    "axis_unit_lps": [_clean_zero(m_ax[0]), _clean_zero(m_ax[1]), _clean_zero(m_ax[2])],
                    "pin_radius_mm": _clean_zero(m_pr),
                    "sleeve_to_bone_offset_mm": _clean_zero(m_off),
                    "drilling_depth_mm": _clean_zero(m_dep),
                    "drill_tip_overextend_mm": _clean_zero(m_ov),
                    "has_bone_entry": has_entry,
                    "bone_entry_t_mm": entry_t,
                    "bone_engagement_mm": _clean_zero(b_eng),
                    "lingual_protrusion_mm": _clean_zero(l_protr),
                    "entry_skive_angle_deg": _clean_zero(sk_v) if sk_v is not None else None,
                    "min_implant_clearance_mm": _clean_zero(imp_clr) if imp_clr is not None else None,
                    "implant_collision": imp_col,
                    "min_vital_structure_clearance_mm": _clean_zero(vit_clr) if vit_clr is not None else None,
                    "vital_collision": vit_col,
                    "failure_reasons": list(m_reasons),
                    "passed": m_passed,
                }
            )

        p_idx = 0
        min_pair_clr: Optional[float] = None
        max_spread = 0.0
        for i in range(n_pins):
            for j in range(i + 1, n_pins):
                try:
                    ap = _validate_strict_dataclass_dict(
                        raw_pairs[p_idx], _PAIR_FIELDS, label=f"pairwise[{p_idx}]", expected_type=FixationPinPairMeasurement
                    )
                except PhiF06GuardError as exc:
                    raise FixationPinStepError(str(exc)) from None
                pa_id = _guard_id(ap["pin_a"], f"pairwise[{p_idx}].pin_a")
                pb_id = _guard_id(ap["pin_b"], f"pairwise[{p_idx}].pin_b")
                if pa_id != pins_clean[i]["pin_id"] or pb_id != pins_clean[j]["pin_id"]:
                    raise FixationPinStepError(f"pairwise[{p_idx}]: PIN_PAIR_MISMATCH") from None
                p_clr = _req_float(ap["min_clearance_mm"], f"pairwise[{p_idx}].min_clearance_mm", max_abs=_MAX_COORD_MM)
                p_col = _req_bool(ap["collision"], f"pairwise[{p_idx}].collision")
                p_span = _req_float(ap["entry_span_mm"], f"pairwise[{p_idx}].entry_span_mm", max_abs=2.0 * _MAX_COORD_MM)
                exp_clr, exp_col, exp_span = _pin_pair_mirror(
                    pins_clean[i], pins_clean[j], per_out[i]["bone_entry_t_mm"], per_out[j]["bone_entry_t_mm"]
                )
                if p_col is not exp_col or not _fmatch(p_clr, exp_clr, rel_tol=1e-9):
                    raise FixationPinStepError(f"pairwise[{p_idx}]: CLEARANCE_MISMATCH_RECOMPUTED") from None
                if not _fmatch(p_span, exp_span, rel_tol=1e-9):
                    raise FixationPinStepError(f"pairwise[{p_idx}]: SPAN_MISMATCH_RECOMPUTED") from None
                if min_pair_clr is None or p_clr < min_pair_clr:
                    min_pair_clr = p_clr
                if p_span > max_spread:
                    max_spread = p_span
                if p_col or p_clr < th_clean["min_inter_pin_clearance_mm"] - _btol(th_clean["min_inter_pin_clearance_mm"]):
                    top_reason_set.add("INTER_PIN_COLLISION_OR_CROWDING")
                pair_out.append(
                    {
                        "pin_a": pa_id,
                        "pin_b": pb_id,
                        "min_clearance_mm": _clean_zero(p_clr),
                        "collision": p_col,
                        "entry_span_mm": _clean_zero(p_span),
                    }
                )
                p_idx += 1

        if max_spread < th_clean["min_pin_spread_span_mm"] - _btol(th_clean["min_pin_spread_span_mm"]):
            top_reason_set.add("PIN_SPREAD_SPAN_INSUFFICIENT")

        agg_expected: Dict[str, Optional[float]] = {
            "min_bone_engagement_mm": min(engs),
            "max_lingual_protrusion_mm": max(protrs),
            "max_entry_skive_angle_deg": max(skives) if skives else None,
            "min_implant_clearance_mm": min(imp_clrs) if n_imps > 0 else None,
            "min_vital_structure_clearance_mm": min(vit_clrs) if n_vits > 0 else None,
            "min_inter_pin_clearance_mm": min_pair_clr,
            "pin_spread_span_mm": max_spread,
        }
        for mkey, exp_v in agg_expected.items():
            act_v = raw_qc[mkey]
            if exp_v is None:
                if act_v is not None:
                    raise FixationPinStepError(f"{mkey}: MUST_BE_NONE") from None
                metrics_out[mkey] = None
            else:
                af = _req_float(act_v, mkey, max_abs=2.0 * _MAX_COORD_MM)
                if not _fmatch(af, exp_v, rel_tol=1e-12):
                    raise FixationPinStepError(f"{mkey}: AGGREGATE_MISMATCH") from None
                metrics_out[mkey] = _clean_zero(af)

        exp_top_reasons = tuple(r for r in _ALLOWED_REASONS_TUPLE if r in top_reason_set)
        exp_passed = len(exp_top_reasons) == 0
        exp_status = "PASS" if exp_passed else "FAIL"
        if reasons != exp_top_reasons or passed is not exp_passed or status != exp_status:
            raise FixationPinStepError("verdict: STATUS_OR_REASONS_CONTRADICT_METRICS") from None

    if not _verify_provenance(raw_qc):
        raise FixationPinStepError("qc_result: INVALID_PROVENANCE") from None

    payload: Dict[str, Any] = {
        "diagnostics_kind": "surgical_guide_fixation_pin_qc",
        "case_tag": clean_case_tag,
        "case_id": case_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "n_pins": n_pins,
        "n_pairs": n_pairs,
        "n_planned_implants": n_imps,
        "n_vital_structures": n_vits,
        "bone_mesh_valid": mesh_valid,
        "thresholds": th_clean,
        "metrics": metrics_out,
        "per_pin": per_out,
        "pairwise": pair_out,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
    }

    # Project only the exact closed failure code "LINGUAL_CORTEX_OVERPENETRATION" inside
    # failure_reasons lists (already strictly validated against _ALLOWED_REASONS) so canonical
    # F06 "cort" stem detection never false-positives on the schema enum while EVERY caller-
    # supplied string passes through validate_clean_nested_payload completely untouched.
    def _project_for_nested_guard(obj: Any, *, in_reasons: bool = False) -> Any:
        if type(obj) is dict:
            return {k: _project_for_nested_guard(v, in_reasons=(k == "failure_reasons")) for k, v in obj.items()}
        if type(obj) is list:
            return [_project_for_nested_guard(item, in_reasons=in_reasons) for item in obj]
        if in_reasons and type(obj) is str and obj == "LINGUAL_CORTEX_OVERPENETRATION":
            return "LINGUAL_WALL_OVERPENETRATION"
        return obj

    try:
        _validate_clean_nested_payload(
            _project_for_nested_guard(payload),
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise FixationPinStepError(str(exc)) from None

    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise FixationPinStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
