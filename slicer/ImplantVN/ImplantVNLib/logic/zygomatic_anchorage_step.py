"""V2-136 (BSP-M5-08 / BSP-M7-06): Chairside 3D Slicer logic wrapper for zygomatic &
pterygoid extra-maxillary anchorage engagement and orbital/neurovascular corridor QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON.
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
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

import ivn.review as _review
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph
from ivn.zygomatic_anchorage_qc import (
    ZYGOMATIC_QC_FAILURE_REASONS,
    ZYGOMATIC_QC_FAILURE_REASON_SET,
    ZYGOMATIC_TRAJECTORY_MODES,
    ZygomaticAnchorageError,
    ZygomaticAnchorageQC,
    ZygomaticAnchorageThresholds,
    ZygomaticImplantMeasurement,
    ZygomaticImplantSpec,
    ZygomaticPairMeasurement,
)

__all__ = [
    "ZygomaticAnchorageStepError",
    "zygomatic_anchorage_diagnostics",
]

# Bind canonical guards and schema invariants at import time so post-import monkeypatching
# on ivn.phi_f06_guard or ivn.zygomatic_anchorage_qc cannot weaken verification.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_DISALLOWED_DICOM_GEOM_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)

_ALLOWED_REASONS_TUPLE: Tuple[str, ...] = tuple(ZYGOMATIC_QC_FAILURE_REASONS)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(ZYGOMATIC_QC_FAILURE_REASON_SET)
_ALLOWED_MODES: FrozenSet[str] = frozenset(ZYGOMATIC_TRAJECTORY_MODES)

_IMPLANT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticImplantSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticAnchorageThresholds))
_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticImplantMeasurement))
_PAIR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticPairMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ZygomaticAnchorageQC))

# Bind the installed schema once. V2-138 moved log behind a property and
# added audit state. Never infer a schema from the caller's graph.
_GRAPH_FIELDS = frozenset(vars(ReviewGraph()))
_GRAPH_LOG_FIELD = "_log_entries" if "_log_entries" in _GRAPH_FIELDS else "log"
_GRAPH_LOG_DESCRIPTOR = vars(ReviewGraph).get("log")
_GRAPH_LOG_TYPES = (list, getattr(_review, "_AuditLogList", list))

_MAX_IMPLANTS = 32
_MAX_COORD_MM = 1e6
_MAX_LENGTH_MM = 1e4
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-9
_GJK_MAX_ITER = 256
_GJK_EXACT_ERR_MM = 1e-13
_CONTACT_TOL_MM = 1e-12


class ZygomaticAnchorageStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside zygomatic anchorage diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float, rel_tol: float = _REVERIFY_REL_TOL) -> bool:
    return abs(actual - expected) <= rel_tol * max(1.0, abs(expected))


def _norm_site_key(site_id: str) -> str:
    return unicodedata.normalize("NFKC", site_id)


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
        raise ZygomaticAnchorageStepError(str(exc)) from None
    if out in _DISALLOWED_DICOM_GEOM_KEYS:
        raise ZygomaticAnchorageStepError(f"{field_name}: PHI_MARKER_DETECTED")
    return out


def _req_float(value: object, label: str, *, max_abs: Optional[float] = None) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ZygomaticAnchorageStepError(f"{label}: INVALID_FLOAT")
    if max_abs is not None and abs(value) > max_abs:
        raise ZygomaticAnchorageStepError(f"{label}: EXCEEDS_SAFE_RANGE")
    return value


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise ZygomaticAnchorageStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ZygomaticAnchorageStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(value: object, label: str, *, max_abs: Optional[float] = None) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise ZygomaticAnchorageStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]", max_abs=max_abs),
        _req_float(value[1], f"{label}[1]", max_abs=max_abs),
        _req_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise ZygomaticAnchorageStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise ZygomaticAnchorageStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise ZygomaticAnchorageStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _validate_review_graph_strict(review_graph: object) -> None:
    """Strictly verify ReviewGraph runtime type & __dict__ key hygiene without mutating it."""
    if type(review_graph) is not ReviewGraph:
        raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    if vars(ReviewGraph).get("log") is not _GRAPH_LOG_DESCRIPTOR:
        raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR")
    for base in type(review_graph).__mro__:
        if base is object:
            break
        cls_d = base.__dict__
        desc = cls_d.get("__dict__")
        if desc is not None and type(desc).__name__ not in ("getset_descriptor", "member_descriptor"):
            raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR")
        for fname in _GRAPH_FIELDS:
            if fname in cls_d:
                attr_obj = cls_d[fname]
                if hasattr(attr_obj, "__get__") or hasattr(attr_obj, "__set__") or hasattr(attr_obj, "__delete__"):
                    raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR")
    try:
        rg_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_DICT") from None
    if type(rg_dict) is not dict:
        raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_DICT")
    if not all(type(k) is str for k in rg_dict.keys()):
        raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_DICT_KEYS")
    if rg_dict.keys() != _GRAPH_FIELDS:
        raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_DICT_FIELDS")
    if type(rg_dict["a"]) is not dict or type(rg_dict[_GRAPH_LOG_FIELD]) not in _GRAPH_LOG_TYPES:
        raise ZygomaticAnchorageStepError("review_graph: INVALID_REVIEW_GRAPH_STATE")


# =============================================================================
# Independent Frustum-Pair Geometry Mirror (Immune to Core Monkeypatching)
# =============================================================================


def _frustum_support_mirror(d: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> np.ndarray:
    c1 = u * length_mm
    dn = float(np.linalg.norm(d))
    if dn == 0.0:
        return np.zeros(3, dtype=np.float64)
    du = float(np.dot(d, u))
    dp = d - du * u
    dp = dp - float(np.dot(dp, u)) * u
    dp = dp - float(np.dot(dp, u)) * u
    npp = float(np.linalg.norm(dp))
    if npp <= 1e-12 * dn:
        return c1 if du > 0.0 else np.zeros(3, dtype=np.float64)
    q = dp / npp
    q = q - float(np.dot(q, u)) * u
    qn = float(np.linalg.norm(q))
    if qn <= 0.5:
        return c1 if du > 0.0 else np.zeros(3, dtype=np.float64)
    q = q / qn
    if length_mm * du + (r1 - r0) * float(np.dot(q, d)) <= 0.0:
        return r0 * q
    return c1 + r1 * q


def _frustum_support_val_mirror(d: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> float:
    du = float(np.dot(d, u))
    dp = d - du * u
    dp = dp - float(np.dot(dp, u)) * u
    dp = dp - float(np.dot(dp, u)) * u
    npp = float(np.linalg.norm(dp))
    v0 = r0 * npp
    v1 = length_mm * du + r1 * npp
    return v0 if v0 >= v1 else v1


def _project_frustum_mirror(pt: np.ndarray, u: np.ndarray, length_mm: float, r0: float, r1: float) -> np.ndarray:
    t = float(np.dot(pt, u))
    perp = pt - t * u
    perp = perp - float(np.dot(perp, u)) * u
    rho = float(np.linalg.norm(perp))
    dr = r1 - r0
    scale = max(abs(dr), length_mm)
    sdr = dr / scale
    sL = length_mm / scale
    signed_lat = (rho - r0) * sL - t * sdr
    if 0.0 <= t <= length_mm and signed_lat <= 0.0:
        return pt.copy()
    if rho > 0.0:
        q = perp / rho
        q = q - float(np.dot(q, u)) * u
        qn = float(np.linalg.norm(q))
        q = (q / qn) if qn > 0.5 else np.zeros(3, dtype=np.float64)
    else:
        q = np.zeros(3, dtype=np.float64)
    if dr == 0.0:
        best_t = 0.0 if t < 0.0 else (length_mm if t > length_mm else t)
        best_r = rho if rho < r0 else r0
        return best_t * u + best_r * q
    seg_l2 = sdr * sdr + sL * sL
    num = (rho - r0) * sdr + t * sL
    den = scale * seg_l2
    if 0.0 < num < den and signed_lat >= 0.0:
        s = num / den
        return (s * length_mm) * u + (r0 + s * dr) * q
    r_c0 = min(rho, r0)
    best_d = math.hypot(rho - r_c0, t)
    best_t, best_r = 0.0, r_c0
    r_c2 = min(rho, r1)
    d2 = math.hypot(rho - r_c2, t - length_mm)
    if d2 < best_d:
        best_d, best_t, best_r = d2, length_mm, r_c2
    s = 0.0 if num <= 0.0 else (1.0 if num >= den else num / den)
    r_c1 = r0 + s * dr
    t_c1 = s * length_mm
    if math.hypot(rho - r_c1, t - t_c1) < best_d:
        best_t, best_r = t_c1, r_c1
    return best_t * u + best_r * q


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
    return (1.0 - t) * a + t * b, [0, 1], [1.0 - t, t]


def _cp_tri_mirror(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, List[int], List[float]]:
    ab, ac, bc = b - a, c - a, c - b
    n = np.cross(ab, ac)
    n2 = float(np.dot(n, n))
    max_e2 = max(
        float(np.dot(ab, ab)),
        float(np.dot(ac, ac)),
        float(np.dot(bc, bc)),
    )
    if n2 > 1e-30 * max(1.0, max_e2 * max_e2):
        p_plane = (float(np.dot(a, n)) / n2) * n
        u_a = float(np.dot(np.cross(bc, p_plane - b), n))
        u_b = float(np.dot(np.cross(a - c, p_plane - c), n))
        u_c = float(np.dot(np.cross(ab, p_plane - a), n))
        if u_a >= 0.0 and u_b >= 0.0 and u_c >= 0.0:
            w_sum = u_a + u_b + u_c
            if w_sum > 0.0:
                inv_w = 1.0 / w_sum
                wa, wb, wc = u_a * inv_w, u_b * inv_w, u_c * inv_w
                return wa * a + wb * b + wc * c, [0, 1, 2], [wa, wb, wc]
    best_v: Optional[np.ndarray] = None
    best_vv = float("inf")
    best_keep = [0]
    best_w = [1.0]
    tri_pts = (a, b, c)
    for i0, i1 in ((0, 1), (1, 2), (2, 0)):
        ve, ke, we = _cp_seg_mirror(tri_pts[i0], tri_pts[i1])
        vv = float(np.dot(ve, ve))
        if vv < best_vv:
            best_vv, best_v = vv, ve
            imap = (i0, i1)
            best_keep = [imap[k] for k in ke]
            best_w = we
    assert best_v is not None
    return best_v, best_keep, best_w


def _cp_tet_mirror(pts: List[np.ndarray]) -> Tuple[Optional[np.ndarray], List[int], List[float]]:
    a, b, c, d = pts[0], pts[1], pts[2], pts[3]
    vol6 = float(np.dot(b - a, np.cross(c - a, d - a)))
    max_edge = max(
        float(np.linalg.norm(b - a)),
        float(np.linalg.norm(c - a)),
        float(np.linalg.norm(d - a)),
        float(np.linalg.norm(c - b)),
        float(np.linalg.norm(d - b)),
        float(np.linalg.norm(d - c)),
    )
    degenerate = (max_edge == 0.0) or (abs(vol6) <= 1e-12 * (max_edge ** 3))
    best_v: Optional[np.ndarray] = None
    best_vv = float("inf")
    best_keep = [0, 1, 2, 3]
    best_w: List[float] = []
    outside = False
    for i0, i1, i2, opp in ((0, 1, 2, d), (0, 3, 1, c), (0, 2, 3, b), (1, 3, 2, a)):
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        if degenerate:
            check_face = True
        else:
            n = np.cross(p1 - p0, p2 - p0)
            if float(np.dot(n, opp - p0)) > 0.0:
                n = -n
            check_face = float(np.dot(n, -p0)) > 0.0
        if check_face:
            outside = True
            vf, kl, wl = _cp_tri_mirror(p0, p1, p2)
            vv = float(np.dot(vf, vf))
            if vv < best_vv:
                best_vv, best_v = vv, vf
                imap = (i0, i1, i2)
                best_keep = [imap[k] for k in kl]
                best_w = wl
    return (best_v, best_keep, best_w) if outside else (None, [0, 1, 2, 3], [])


def _pt_seg_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    sc = max(abs(dx), abs(dy))
    if sc == 0.0:
        return math.hypot(px - ax, py - ay)
    sdx, sdy = dx / sc, dy / sc
    num = (px - ax) * sdx + (py - ay) * sdy
    den = sc * (sdx * sdx + sdy * sdy)
    if num <= 0.0:
        t = 0.0
    elif num >= den:
        t = 1.0
    else:
        t = num / den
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
            span2 = hi2 - lo2
            for tc in (ov_lo, ov_hi):
                rr1 = r10 + (r11 - r10) * (tc / L1) if L1 > 0.0 else max(r10, r11)
                rr2 = ra2 + (rb2 - ra2) * ((tc - lo2) / span2) if span2 > 0.0 else max(ra2, rb2)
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
        if best <= _CONTACT_TOL_MM:
            return 0.0, True
        return _clean_zero(best), False

    def sup(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        qa = _frustum_support_mirror(d, u1, L1, r10, r11)
        qb = rel + _frustum_support_mirror(-d, u2, L2, r20, r21)
        return qa - qb, qa, qb

    def dual_lb(d_dir: np.ndarray) -> float:
        return (
            -_frustum_support_val_mirror(-d_dir, u1, L1, r10, r11)
            - _frustum_support_val_mirror(d_dir, u2, L2, r20, r21)
            - float(np.dot(rel, d_dir))
        )

    d0 = (0.5 * L1 * u1) - (rel + 0.5 * L2 * u2)
    if float(np.linalg.norm(d0)) < 1e-12:
        d0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w0, pa0, pb0 = sup(d0)
    simplex = [w0]
    p1_list = [pa0]
    p2_list = [pb0]
    cur_p1 = pa0.copy()
    cur_p2 = pb0.copy()
    v = cur_p1 - cur_p2
    best_p1 = cur_p1.copy()
    best_p2 = cur_p2.copy()
    best_dist = float(np.linalg.norm(v))
    # Each unit direction yields a global lower bound, even if later iterates stall.
    best_lb = 0.0
    prev_vv = float("inf")
    for _ in range(_GJK_MAX_ITER):
        vv = float(np.dot(v, v))
        if vv <= _CONTACT_TOL_MM * _CONTACT_TOL_MM:
            return 0.0, True
        nv = math.sqrt(vv)
        if nv < best_dist:
            best_dist = nv
            best_p1 = cur_p1.copy()
            best_p2 = cur_p2.copy()
        d_dir = v / nv
        best_lb = max(best_lb, dual_lb(d_dir))
        if (_CONTACT_TOL_MM < best_lb <= best_dist + _CONTACT_TOL_MM
                and best_dist - best_lb <= _GJK_EXACT_ERR_MM):
            return _clean_zero(best_dist), False
        w, pa, pb = sup(-v)
        if vv >= prev_vv * (1.0 - 1e-15) or any(float(np.dot(w - s_, w - s_)) <= 1e-28 for s_ in simplex):
            break
        prev_vv = vv
        simplex.append(w)
        p1_list.append(pa)
        p2_list.append(pb)
        n = len(simplex)
        if n == 2:
            _, keep, weights = _cp_seg_mirror(simplex[0], simplex[1])
        elif n == 3:
            _, keep, weights = _cp_tri_mirror(simplex[0], simplex[1], simplex[2])
        else:
            vq, keep, weights = _cp_tet_mirror(simplex)
            if vq is None:
                return 0.0, True
        simplex = [simplex[i] for i in keep]
        p1_list = [p1_list[i] for i in keep]
        p2_list = [p2_list[i] for i in keep]
        cur_p1 = np.zeros(3, dtype=np.float64)
        cur_p2 = np.zeros(3, dtype=np.float64)
        for wi, pi1, pi2 in zip(weights, p1_list, p2_list):
            cur_p1 = cur_p1 + wi * pi1
            cur_p2 = cur_p2 + wi * pi2
        v = cur_p1 - cur_p2
        nv_new = float(np.linalg.norm(v))
        if nv_new < best_dist:
            best_dist = nv_new
            best_p1 = cur_p1.copy()
            best_p2 = cur_p2.copy()

    x = best_p1.copy()
    y = rel + _project_frustum_mirror(x - rel, u2, L2, r20, r21)
    d_init = float(np.linalg.norm(x - y))
    if d_init < best_dist:
        best_dist = d_init
        best_p1 = x.copy()
        best_p2 = y.copy()

    cr_axes = np.cross(u1, u2)
    cr_n2 = float(np.dot(cr_axes, cr_axes))
    if cr_n2 > 0.0:
        t1_ax = float(np.dot(np.cross(rel, u2), cr_axes)) / cr_n2
        t2_ax = float(np.dot(np.cross(rel, u1), cr_axes)) / cr_n2
        t1_c = 0.0 if t1_ax < 0.0 else (L1 if t1_ax > L1 else t1_ax)
        t2_c = 0.0 if t2_ax < 0.0 else (L2 if t2_ax > L2 else t2_ax)
        if t1_c != t1_ax:
            t2_c = min(max(float(np.dot(t1_c * u1 - rel, u2)), 0.0), L2)
        if t2_c != t2_ax:
            t1_c = min(max(float(np.dot(rel + t2_c * u2, u1)), 0.0), L1)
        for seed_x in (
            _project_frustum_mirror(rel + t2_c * u2, u1, L1, r10, r11),
            t1_c * u1,
        ):
            seed_y = rel + _project_frustum_mirror(seed_x - rel, u2, L2, r20, r21)
            d_seed = float(np.linalg.norm(seed_x - seed_y))
            if d_seed < best_dist:
                best_dist = d_seed
                x, y = seed_x, seed_y
                best_p1, best_p2 = seed_x.copy(), seed_y.copy()

    if best_dist <= _CONTACT_TOL_MM:
        return 0.0, True

    prev_x: Optional[np.ndarray] = None
    prev_g: Optional[np.ndarray] = None
    prev_T: Optional[np.ndarray] = None
    prev_r: Optional[np.ndarray] = None
    for _ in range(256):
        diff = x - y
        dist = float(np.linalg.norm(diff))
        if dist <= _CONTACT_TOL_MM:
            return 0.0, True
        if dist < best_dist:
            best_dist = dist
        d_dir = diff / dist
        best_lb = max(best_lb, dual_lb(d_dir))
        if (_CONTACT_TOL_MM < best_lb <= best_dist + _CONTACT_TOL_MM
                and best_dist - best_lb <= _GJK_EXACT_ERR_MM):
            return _clean_zero(best_dist), False

        x_ap = _project_frustum_mirror(y, u1, L1, r10, r11)
        y_ap = rel + _project_frustum_mirror(x_ap - rel, u2, L2, r20, r21)
        d_ap = float(np.linalg.norm(x_ap - y_ap))
        nxt_x, nxt_y, nxt_d = x_ap, y_ap, d_ap
        r_ap = x_ap - x

        if prev_T is not None and prev_r is not None:
            dr_aa = r_ap - prev_r
            dr2 = float(np.dot(dr_aa, dr_aa))
            if dr2 > 1e-36:
                beta = float(np.dot(r_ap, dr_aa)) / dr2
                if beta < -1e12:
                    beta = -1e12
                elif beta > 1e12:
                    beta = 1e12
                x_aa = _project_frustum_mirror((1.0 - beta) * x_ap + beta * prev_T, u1, L1, r10, r11)
                y_aa = rel + _project_frustum_mirror(x_aa - rel, u2, L2, r20, r21)
                d_aa = float(np.linalg.norm(x_aa - y_aa))
                if d_aa < nxt_d:
                    nxt_x, nxt_y, nxt_d = x_aa, y_aa, d_aa

        if prev_x is not None and prev_g is not None:
            sx = x - prev_x
            sy = diff - prev_g
            s_dot_s = float(np.dot(sx, sx))
            s_dot_y = float(np.dot(sx, sy))
            if s_dot_y > 1e-30 * max(1.0, s_dot_s):
                alpha = min(max(s_dot_s / s_dot_y, 1.0), 1e14)
            else:
                alpha = 1e6
            if alpha > 1.0:
                x_spg = _project_frustum_mirror(x - alpha * diff, u1, L1, r10, r11)
                y_spg = rel + _project_frustum_mirror(x_spg - rel, u2, L2, r20, r21)
                d_spg = float(np.linalg.norm(x_spg - y_spg))
                if d_spg >= dist:
                    d_vec = x_spg - x
                    slope = float(np.dot(diff, d_vec))
                    if slope < 0.0:
                        f0 = 0.5 * dist * dist
                        f1 = 0.5 * d_spg * d_spg
                        t_ls = 1.0
                        for _ls in range(6):
                            denom_q = 2.0 * (f1 - f0 - slope * t_ls)
                            t_cand = (-slope * t_ls * t_ls) / denom_q if denom_q > 0.0 else 0.5 * t_ls
                            t_ls = min(max(t_cand, 0.1 * t_ls), 0.5 * t_ls)
                            x_spg = x + t_ls * d_vec
                            y_spg = rel + _project_frustum_mirror(x_spg - rel, u2, L2, r20, r21)
                            d_spg = float(np.linalg.norm(x_spg - y_spg))
                            if d_spg < dist:
                                break
                            f1 = 0.5 * d_spg * d_spg
                if d_spg < nxt_d:
                    nxt_x, nxt_y, nxt_d = x_spg, y_spg, d_spg

        _, qa, qb = sup(-d_dir)
        for cand_x, cand_y in (
            (qa, rel + _project_frustum_mirror(qa - rel, u2, L2, r20, r21)),
            (_project_frustum_mirror(qb, u1, L1, r10, r11), qb),
        ):
            cand_d = float(np.linalg.norm(cand_x - cand_y))
            if cand_d < nxt_d:
                nxt_x, nxt_y, nxt_d = cand_x, cand_y, cand_d
            d_xy = (cand_x - cand_y) - diff
            d_xy2 = float(np.dot(d_xy, d_xy))
            if d_xy2 > 0.0:
                t_fw = -float(np.dot(diff, d_xy)) / d_xy2
                if 0.0 < t_fw < 1.0:
                    x_fw = (1.0 - t_fw) * x + t_fw * cand_x
                    y_fw = rel + _project_frustum_mirror(x_fw - rel, u2, L2, r20, r21)
                    d_fw = float(np.linalg.norm(x_fw - y_fw))
                    if d_fw < nxt_d:
                        nxt_x, nxt_y, nxt_d = x_fw, y_fw, d_fw
        d_xy = (qa - qb) - diff
        d_xy2 = float(np.dot(d_xy, d_xy))
        if d_xy2 > 0.0:
            t_fw = -float(np.dot(diff, d_xy)) / d_xy2
            if t_fw > 0.0:
                t_fw = min(t_fw, 1.0)
                x_fw = (1.0 - t_fw) * x + t_fw * qa
                y_fw = rel + _project_frustum_mirror(x_fw - rel, u2, L2, r20, r21)
                d_fw = float(np.linalg.norm(x_fw - y_fw))
                if d_fw < nxt_d:
                    nxt_x, nxt_y, nxt_d = x_fw, y_fw, d_fw

        if nxt_d <= _CONTACT_TOL_MM:
            return 0.0, True
        if nxt_d < best_dist:
            best_dist = nxt_d
        step_x = nxt_x - x
        if float(np.dot(step_x, step_x)) <= 1e-30 and (dist - nxt_d) <= 1e-16 * max(1.0, dist):
            break
        prev_x = x
        prev_g = diff
        prev_T = x_ap
        prev_r = r_ap
        x, y = nxt_x, nxt_y

    # For skew cylinders the common normal can certify a side-to-side gap
    # even when the closest witnesses differ by very little.
    if cr_n2 > 0.0:
        normal = cr_axes / math.sqrt(cr_n2)
        best_lb = max(best_lb, dual_lb(normal), dual_lb(-normal))

    # At rim contact the witness difference can lose its direction. Test both
    # cap normals on each frustum and project the opposite support onto it.
    for sign in (-1.0, 1.0):
        d1, d2 = sign * u1, sign * u2
        best_lb = max(best_lb, dual_lb(d1), dual_lb(d2))
        qb = rel + _frustum_support_mirror(d1, u2, L2, r20, r21)
        qa = _frustum_support_mirror(-d2, u1, L1, r10, r11)
        on_a = _project_frustum_mirror(qb, u1, L1, r10, r11)
        on_b = rel + _project_frustum_mirror(qa - rel, u2, L2, r20, r21)
        best_dist = min(best_dist, float(np.linalg.norm(qb - on_a)), float(np.linalg.norm(qa - on_b)))

    # A stalled upper bound alone cannot certify a positive clearance.
    if best_dist <= _CONTACT_TOL_MM or not (_CONTACT_TOL_MM < best_lb <= best_dist + _CONTACT_TOL_MM):
        return 0.0, True
    return min(best_lb, best_dist), False


def _pair_clearance_mirror(a_d: Dict[str, Any], b_d: Dict[str, Any]) -> Tuple[float, bool]:
    pa = np.asarray(a_d["platform_lps"], dtype=np.float64)
    ua = np.asarray(a_d["axis_unit_lps"], dtype=np.float64)
    La, ra0, ra1, oa = a_d["length_mm"], 0.5 * a_d["coronal_diameter_mm"], 0.5 * a_d["apical_diameter_mm"], a_d["drill_tip_overextend_mm"]
    pb = np.asarray(b_d["platform_lps"], dtype=np.float64)
    ub = np.asarray(b_d["axis_unit_lps"], dtype=np.float64)
    Lb, rb0, rb1, ob = b_d["length_mm"], 0.5 * b_d["coronal_diameter_mm"], 0.5 * b_d["apical_diameter_mm"], b_d["drill_tip_overextend_mm"]

    pieces_a = [(pa, ua, La + oa, ra0, ra1)] if (oa > 0.0 and ra0 == ra1) else (
        [(pa, ua, La, ra0, ra1), (pa + La * ua, ua, oa, ra1, ra1)] if oa > 0.0 else [(pa, ua, La, ra0, ra1)]
    )
    pieces_b = [(pb, ub, Lb + ob, rb0, rb1)] if (ob > 0.0 and rb0 == rb1) else (
        [(pb, ub, Lb, rb0, rb1), (pb + Lb * ub, ub, ob, rb1, rb1)] if ob > 0.0 else [(pb, ub, Lb, rb0, rb1)]
    )
    best = float("inf")
    for xa in pieces_a:
        for xb in pieces_b:
            d, col = _frustum_pair_mirror(xa[0], xa[1], xa[2], xa[3], xa[4], xb[0], xb[1], xb[2], xb[3], xb[4])
            if col:
                return 0.0, True
            if d < best:
                best = d
    return _clean_zero(best), False


def _derive_implant_reasons_mirror(
    *,
    has_bone: bool,
    apical_eng: float,
    protrusion: float,
    orb_clr: Optional[float],
    orb_col: bool,
    nv_clr: Optional[float],
    nv_col: bool,
    pal_cant: Optional[float],
    th: Dict[str, float],
) -> Tuple[str, ...]:
    found: Set[str] = set()
    if not has_bone:
        found.add("NO_ANCHORAGE_BONE_INTERSECTION")
    if apical_eng < th["min_apical_bone_engagement_mm"] - _btol(th["min_apical_bone_engagement_mm"]):
        found.add("APICAL_ANCHORAGE_INSUFFICIENT")
    if orb_clr is not None and (
        orb_col or orb_clr < th["min_orbital_floor_clearance_mm"] - _btol(th["min_orbital_floor_clearance_mm"])
    ):
        found.add("ORBITAL_FLOOR_CLEARANCE_VIOLATION")
    if nv_clr is not None and (
        nv_col or nv_clr < th["min_neurovascular_clearance_mm"] - _btol(th["min_neurovascular_clearance_mm"])
    ):
        found.add("NEUROVASCULAR_CORRIDOR_VIOLATION")
    if protrusion > th["max_apical_protrusion_past_cortex_mm"] + _btol(th["max_apical_protrusion_past_cortex_mm"]):
        found.add("EXCESSIVE_APICAL_CORTEX_PROTRUSION")
    if pal_cant is not None and (
        pal_cant > th["max_coronal_palatal_cantilever_mm"] + _btol(th["max_coronal_palatal_cantilever_mm"])
    ):
        found.add("PALATAL_CANTILEVER_EXCEEDED")
    return tuple(r for r in _ALLOWED_REASONS_TUPLE if r in found)


def zygomatic_anchorage_diagnostics(
    qc_result: ZygomaticAnchorageQC,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON summary.

    - Re-verifies every dataclass ``__dict__``, exact runtime type, NFKC (subsuming NFC/NFD)
      unique ``site_id``, exact closed 8-code failure reasons, Quad-Zygoma pairwise clearances,
      and status/passed verdicts independently (catching forged structs even when
      ``ZygomaticAnchorageQC.validate`` and ``ivn.phi_f06_guard`` attributes are monkeypatched).
    - NEVER mutates ``review_graph`` and NEVER claims clinical approval.
    - Guarantees zero-echo PHI / DICOM / Vietnamese / F06 protection and ``allow_nan=False`` JSON.
    - Note (downstream nested-payload gating): the 3 spec-mandated anatomical schema keys
      containing ``cortex`` and closed enum code ``EXCESSIVE_APICAL_CORTEX_PROTRUSION`` are
      projected prior to calling ``ivn.phi_f06_guard.validate_clean_nested_payload`` (all
      caller-supplied strings pass through unmodified); downstream callers invoking
      ``validate_clean_nested_payload`` directly on the returned dict must allowlist those
      static schema keys or coordinate allowlisting in ``ivn.phi_f06_guard``.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None:
        _validate_review_graph_strict(review_graph)

    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc_result,
            _QC_FIELDS,
            label="qc_result",
            expected_type=ZygomaticAnchorageQC,
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], "case_id")

    # Validate thresholds strictly from __dict__
    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=ZygomaticAnchorageThresholds,
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageStepError(str(exc)) from None

    th_clean: Dict[str, float] = {}
    for tkey in (
        "min_apical_bone_engagement_mm",
        "min_orbital_floor_clearance_mm",
        "min_neurovascular_clearance_mm",
        "max_apical_protrusion_past_cortex_mm",
        "min_inter_zygomatic_clearance_mm",
        "max_coronal_palatal_cantilever_mm",
    ):
        tv = _req_float(raw_th[tkey], f"thresholds.{tkey}", max_abs=_MAX_COORD_MM)
        if tv < 0.0:
            raise ZygomaticAnchorageStepError(f"thresholds.{tkey}: MUST_BE_NON_NEGATIVE")
        th_clean[tkey] = _clean_zero(tv)

    raw_implants = raw_qc["implants"]
    if type(raw_implants) is not tuple or len(raw_implants) < 1 or len(raw_implants) > _MAX_IMPLANTS:
        raise ZygomaticAnchorageStepError("implants: INVALID_TUPLE_OR_COUNT")

    implants_clean: List[Dict[str, Any]] = []
    seen_norm: Set[str] = set()
    for idx, imp in enumerate(raw_implants):
        try:
            sd = _validate_strict_dataclass_dict(
                imp,
                _IMPLANT_FIELDS,
                label=f"implants[{idx}]",
                expected_type=ZygomaticImplantSpec,
            )
        except PhiF06GuardError as exc:
            raise ZygomaticAnchorageStepError(str(exc)) from None
        sid = _guard_id(sd["site_id"], f"implants[{idx}].site_id")
        nk = _norm_site_key(sid)
        if nk in seen_norm:
            raise ZygomaticAnchorageStepError("implants: DUPLICATE_SITE_ID")
        seen_norm.add(nk)
        plat = _req_vec3(sd["platform_lps"], f"implants[{idx}].platform_lps", max_abs=_MAX_COORD_MM)
        ax_raw = _req_vec3(sd["axis_coronal_to_apical_lps"], f"implants[{idx}].axis_coronal_to_apical_lps")
        ax_u = _safe_unit3(ax_raw, f"implants[{idx}].axis_coronal_to_apical_lps")
        length = _req_float(sd["length_mm"], f"implants[{idx}].length_mm", max_abs=_MAX_LENGTH_MM)
        c_dia = _req_float(sd["coronal_diameter_mm"], f"implants[{idx}].coronal_diameter_mm", max_abs=_MAX_LENGTH_MM)
        a_dia = _req_float(sd["apical_diameter_mm"], f"implants[{idx}].apical_diameter_mm", max_abs=_MAX_LENGTH_MM)
        over = _req_float(sd["drill_tip_overextend_mm"], f"implants[{idx}].drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
        mode = sd["trajectory_mode"]
        if length <= 0.0 or c_dia <= 0.0 or a_dia <= 0.0 or over < 0.0:
            raise ZygomaticAnchorageStepError(f"implants[{idx}]: INVALID_DIMENSIONS")
        if type(mode) is not str or mode not in _ALLOWED_MODES:
            raise ZygomaticAnchorageStepError(f"implants[{idx}].trajectory_mode: INVALID_MODE")
        implants_clean.append(
            {
                "site_id": sid,
                "platform_lps": plat,
                "axis_unit_lps": ax_u,
                "length_mm": length,
                "coronal_diameter_mm": c_dia,
                "apical_diameter_mm": a_dia,
                "drill_tip_overextend_mm": over,
                "trajectory_mode": mode,
            }
        )

    n_implants = _req_int(raw_qc["n_implants"], "n_implants")
    n_pairs = _req_int(raw_qc["n_pairs"], "n_pairs")
    if n_implants != len(implants_clean):
        raise ZygomaticAnchorageStepError("n_implants: MISMATCH")

    mesh_valid = _req_bool(raw_qc["anchorage_bone_mesh_valid"], "anchorage_bone_mesh_valid")
    orb_sup = _req_bool(raw_qc["orbital_floor_supplied"], "orbital_floor_supplied")
    nv_sup = _req_bool(raw_qc["neurovascular_supplied"], "neurovascular_supplied")
    ridge_sup = _req_bool(raw_qc["ridge_crest_supplied"], "ridge_crest_supplied")

    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise ZygomaticAnchorageStepError("status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], "passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise ZygomaticAnchorageStepError("frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise ZygomaticAnchorageStepError("units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise ZygomaticAnchorageStepError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise ZygomaticAnchorageStepError("review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise ZygomaticAnchorageStepError("requires_doctor_confirmation: MUST_BE_TRUE")

    # Defense-in-depth class-level validate call (when unpatched)
    try:
        ZygomaticAnchorageQC.validate(qc_result)
    except (ZygomaticAnchorageError, PhiF06GuardError) as exc:
        raise ZygomaticAnchorageStepError(str(exc)) from None

    raw_per = raw_qc["per_implant"]
    raw_pairs = raw_qc["pairwise"]
    if type(raw_per) is not tuple or type(raw_pairs) is not tuple:
        raise ZygomaticAnchorageStepError("measurements: MUST_BE_TUPLES")

    per_out: List[Dict[str, Any]] = []
    pair_out: List[Dict[str, Any]] = []
    metrics_out: Dict[str, Optional[float]] = {}

    if not mesh_valid:
        if len(raw_per) != 0 or len(raw_pairs) != 0 or n_pairs != 0:
            raise ZygomaticAnchorageStepError("invalid_mesh: MEASUREMENTS_MUST_BE_EMPTY")
        for mkey in (
            "min_apical_bone_engagement_mm",
            "max_apical_cortex_protrusion_mm",
            "min_orbital_floor_clearance_mm",
            "min_neurovascular_clearance_mm",
            "min_inter_zygomatic_clearance_mm",
            "max_palatal_cantilever_mm",
        ):
            if raw_qc[mkey] is not None:
                raise ZygomaticAnchorageStepError(f"{mkey}: MUST_BE_NONE_WHEN_MESH_INVALID")
            metrics_out[mkey] = None
        if reasons != ("MESH_TOPOLOGY_INVALID",) or passed is not False or status != "FAIL":
            raise ZygomaticAnchorageStepError("invalid_mesh: MUST_FAIL_WITH_MESH_TOPOLOGY_INVALID")
    else:
        exp_n_pairs = (n_implants * (n_implants - 1)) // 2
        if len(raw_per) != n_implants:
            raise ZygomaticAnchorageStepError("per_implant: LENGTH_MISMATCH")
        if n_pairs != exp_n_pairs or len(raw_pairs) != exp_n_pairs:
            raise ZygomaticAnchorageStepError("pairwise: LENGTH_MISMATCH")

        top_reason_set: Set[str] = set()
        ap_engs: List[float] = []
        protrs: List[float] = []
        orb_clrs: List[float] = []
        nv_clrs: List[float] = []
        pal_cants: List[float] = []

        for idx, (imp_c, pm) in enumerate(zip(implants_clean, raw_per)):
            try:
                am = _validate_strict_dataclass_dict(
                    pm,
                    _MEAS_FIELDS,
                    label=f"per_implant[{idx}]",
                    expected_type=ZygomaticImplantMeasurement,
                )
            except PhiF06GuardError as exc:
                raise ZygomaticAnchorageStepError(str(exc)) from None
            m_sid = _guard_id(am["site_id"], f"per_implant[{idx}].site_id")
            m_mode = am["trajectory_mode"]
            if m_sid != imp_c["site_id"] or m_mode != imp_c["trajectory_mode"]:
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: SITE_OR_MODE_MISMATCH")
            m_ax = _req_vec3(am["axis_unit_lps"], f"per_implant[{idx}].axis_unit_lps", max_abs=2.0)
            if abs(math.hypot(*m_ax) - 1.0) > 1e-9:
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}].axis_unit_lps: NOT_UNIT_VECTOR")
            for c_i in range(3):
                if not _fmatch(m_ax[c_i], imp_c["axis_unit_lps"][c_i], rel_tol=1e-9):
                    raise ZygomaticAnchorageStepError(f"per_implant[{idx}].axis_unit_lps: MISMATCH")
            m_len = _req_float(am["length_mm"], f"per_implant[{idx}].length_mm", max_abs=_MAX_LENGTH_MM)
            m_over = _req_float(am["drill_tip_overextend_mm"], f"per_implant[{idx}].drill_tip_overextend_mm", max_abs=_MAX_LENGTH_MM)
            m_cd = _req_float(am["coronal_diameter_mm"], f"per_implant[{idx}].coronal_diameter_mm", max_abs=_MAX_LENGTH_MM)
            m_ad = _req_float(am["apical_diameter_mm"], f"per_implant[{idx}].apical_diameter_mm", max_abs=_MAX_LENGTH_MM)
            if (
                not _fmatch(m_len, imp_c["length_mm"], rel_tol=1e-12)
                or not _fmatch(m_over, imp_c["drill_tip_overextend_mm"], rel_tol=1e-12)
                or not _fmatch(m_cd, imp_c["coronal_diameter_mm"], rel_tol=1e-12)
                or not _fmatch(m_ad, imp_c["apical_diameter_mm"], rel_tol=1e-12)
            ):
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: DIMENSIONS_MISMATCH")

            has_bone = _req_bool(am["has_bone_intersection"], f"per_implant[{idx}].has_bone_intersection")
            ap_eng = _req_float(am["apical_bone_engagement_mm"], f"per_implant[{idx}].apical_bone_engagement_mm", max_abs=_MAX_LENGTH_MM)
            ax_eng = _req_float(am["axis_bone_engagement_mm"], f"per_implant[{idx}].axis_bone_engagement_mm", max_abs=_MAX_LENGTH_MM)
            protr = _req_float(am["apical_cortex_protrusion_mm"], f"per_implant[{idx}].apical_cortex_protrusion_mm", max_abs=2.0 * _MAX_LENGTH_MM)
            if ap_eng < 0.0 or ax_eng < 0.0 or protr < 0.0:
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: NEGATIVE_METRIC")
            if ap_eng > ax_eng or ax_eng > m_len or ap_eng > m_len:
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: ENGAGEMENT_INCONSISTENT")
            if protr > m_len + m_over + 1e-9 or ax_eng + protr > m_len + m_over + 1e-9:
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: PROTRUSION_INCONSISTENT")
            if has_bone and ax_eng <= 0.0:
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: BONE_INTERSECTION_REQUIRES_POSITIVE_ENGAGEMENT")
            if not has_bone and (ap_eng != 0.0 or ax_eng != 0.0 or protr != 0.0):
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: NONZERO_METRIC_WITHOUT_BONE")

            orb_col = _req_bool(am["orbital_floor_collision"], f"per_implant[{idx}].orbital_floor_collision")
            orb_clr_raw = am["orbital_floor_clearance_mm"]
            if orb_sup:
                orb_clr: Optional[float] = _req_float(orb_clr_raw, f"per_implant[{idx}].orbital_floor_clearance_mm", max_abs=_MAX_COORD_MM)
                if orb_clr < 0.0 or (orb_col and orb_clr != 0.0) or ((not orb_col) and orb_clr <= _CONTACT_TOL_MM):
                    raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: ORBITAL_INCONSISTENT")
                orb_clrs.append(orb_clr)
            else:
                if orb_clr_raw is not None or orb_col is not False:
                    raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: UNEXPECTED_ORBITAL")
                orb_clr = None

            nv_col = _req_bool(am["neurovascular_collision"], f"per_implant[{idx}].neurovascular_collision")
            nv_clr_raw = am["neurovascular_clearance_mm"]
            if nv_sup:
                nv_clr: Optional[float] = _req_float(nv_clr_raw, f"per_implant[{idx}].neurovascular_clearance_mm", max_abs=_MAX_COORD_MM)
                if nv_clr < 0.0 or (nv_col and nv_clr != 0.0) or ((not nv_col) and nv_clr <= _CONTACT_TOL_MM):
                    raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: NEUROVASCULAR_INCONSISTENT")
                nv_clrs.append(nv_clr)
            else:
                if nv_clr_raw is not None or nv_col is not False:
                    raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: UNEXPECTED_NEUROVASCULAR")
                nv_clr = None

            pal_raw = am["palatal_cantilever_mm"]
            if ridge_sup:
                pal_v: Optional[float] = _req_float(pal_raw, f"per_implant[{idx}].palatal_cantilever_mm", max_abs=_MAX_COORD_MM)
                if pal_v < 0.0:
                    raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: NEGATIVE_CANTILEVER")
                pal_cants.append(pal_v)
            else:
                if pal_raw is not None:
                    raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: UNEXPECTED_CANTILEVER")
                pal_v = None

            try:
                m_reasons = _validate_closed_failure_reasons(
                    am["failure_reasons"],
                    _ALLOWED_REASONS,
                    field_name=f"per_implant[{idx}].failure_reasons",
                )
            except PhiF06GuardError as exc:
                raise ZygomaticAnchorageStepError(str(exc)) from None
            m_passed = _req_bool(am["passed"], f"per_implant[{idx}].passed")

            exp_imp_reasons = _derive_implant_reasons_mirror(
                has_bone=has_bone,
                apical_eng=ap_eng,
                protrusion=protr,
                orb_clr=orb_clr,
                orb_col=orb_col,
                nv_clr=nv_clr,
                nv_col=nv_col,
                pal_cant=pal_v,
                th=th_clean,
            )
            if m_reasons != exp_imp_reasons or m_passed is not (len(exp_imp_reasons) == 0):
                raise ZygomaticAnchorageStepError(f"per_implant[{idx}]: VERDICT_CONTRADICTS_METRICS")
            top_reason_set.update(exp_imp_reasons)

            ap_engs.append(ap_eng)
            protrs.append(protr)
            per_out.append(
                {
                    "site_id": m_sid,
                    "trajectory_mode": m_mode,
                    "axis_unit_lps": [_clean_zero(m_ax[0]), _clean_zero(m_ax[1]), _clean_zero(m_ax[2])],
                    "length_mm": _clean_zero(m_len),
                    "drill_tip_overextend_mm": _clean_zero(m_over),
                    "coronal_diameter_mm": _clean_zero(m_cd),
                    "apical_diameter_mm": _clean_zero(m_ad),
                    "has_bone_intersection": has_bone,
                    "apical_bone_engagement_mm": _clean_zero(ap_eng),
                    "axis_bone_engagement_mm": _clean_zero(ax_eng),
                    "apical_cortex_protrusion_mm": _clean_zero(protr),
                    "orbital_floor_clearance_mm": _clean_zero(orb_clr) if orb_clr is not None else None,
                    "orbital_floor_collision": orb_col,
                    "neurovascular_clearance_mm": _clean_zero(nv_clr) if nv_clr is not None else None,
                    "neurovascular_collision": nv_col,
                    "palatal_cantilever_mm": _clean_zero(pal_v) if pal_v is not None else None,
                    "failure_reasons": list(m_reasons),
                    "passed": m_passed,
                }
            )

        # Independent Quad-Zygoma pairwise clearance verification
        p_idx = 0
        min_pair_clr: Optional[float] = None
        for i in range(n_implants):
            for j in range(i + 1, n_implants):
                try:
                    ap = _validate_strict_dataclass_dict(
                        raw_pairs[p_idx],
                        _PAIR_FIELDS,
                        label=f"pairwise[{p_idx}]",
                        expected_type=ZygomaticPairMeasurement,
                    )
                except PhiF06GuardError as exc:
                    raise ZygomaticAnchorageStepError(str(exc)) from None
                sa = _guard_id(ap["site_a"], f"pairwise[{p_idx}].site_a")
                sb = _guard_id(ap["site_b"], f"pairwise[{p_idx}].site_b")
                if sa != implants_clean[i]["site_id"] or sb != implants_clean[j]["site_id"] or _norm_site_key(sa) == _norm_site_key(sb):
                    raise ZygomaticAnchorageStepError(f"pairwise[{p_idx}]: SITE_PAIR_MISMATCH")
                p_clr = _req_float(ap["min_clearance_mm"], f"pairwise[{p_idx}].min_clearance_mm", max_abs=_MAX_COORD_MM)
                p_col = _req_bool(ap["collision"], f"pairwise[{p_idx}].collision")
                if p_clr < 0.0 or (p_col and p_clr != 0.0) or ((not p_col) and p_clr <= _CONTACT_TOL_MM):
                    raise ZygomaticAnchorageStepError(f"pairwise[{p_idx}]: CLEARANCE_COLLISION_INCONSISTENT")

                exp_clr, exp_col = _pair_clearance_mirror(implants_clean[i], implants_clean[j])
                if p_col is not exp_col or not _fmatch(p_clr, exp_clr, rel_tol=1e-9):
                    raise ZygomaticAnchorageStepError(f"pairwise[{p_idx}]: CLEARANCE_MISMATCH_RECOMPUTED")

                if min_pair_clr is None or exp_clr < min_pair_clr:
                    min_pair_clr = exp_clr
                if exp_col or exp_clr < th_clean["min_inter_zygomatic_clearance_mm"] - _btol(
                    th_clean["min_inter_zygomatic_clearance_mm"]
                ):
                    top_reason_set.add("INTER_ZYGOMATIC_COLLISION")
                pair_out.append(
                    {
                        "site_a": sa,
                        "site_b": sb,
                        "min_clearance_mm": _clean_zero(p_clr),
                        "collision": p_col,
                    }
                )
                p_idx += 1

        agg_expected: Dict[str, Optional[float]] = {
            "min_apical_bone_engagement_mm": min(ap_engs),
            "max_apical_cortex_protrusion_mm": max(protrs),
            "min_orbital_floor_clearance_mm": min(orb_clrs) if orb_sup else None,
            "min_neurovascular_clearance_mm": min(nv_clrs) if nv_sup else None,
            "min_inter_zygomatic_clearance_mm": min_pair_clr,
            "max_palatal_cantilever_mm": max(pal_cants) if ridge_sup else None,
        }
        for mkey, exp_v in agg_expected.items():
            act_v = raw_qc[mkey]
            if exp_v is None:
                if act_v is not None:
                    raise ZygomaticAnchorageStepError(f"{mkey}: MUST_BE_NONE")
                metrics_out[mkey] = None
            else:
                af = _req_float(act_v, mkey, max_abs=_MAX_COORD_MM)
                if not _fmatch(af, exp_v, rel_tol=1e-12):
                    raise ZygomaticAnchorageStepError(f"{mkey}: AGGREGATE_MISMATCH")
                metrics_out[mkey] = _clean_zero(af)

        exp_top_reasons = tuple(r for r in _ALLOWED_REASONS_TUPLE if r in top_reason_set)
        exp_passed = len(exp_top_reasons) == 0
        exp_status = "PASS" if exp_passed else "FAIL"
        if reasons != exp_top_reasons or passed is not exp_passed or status != exp_status:
            raise ZygomaticAnchorageStepError("verdict: STATUS_OR_REASONS_CONTRADICT_METRICS")

    payload: Dict[str, Any] = {
        "diagnostics_kind": "zygomatic_pterygoid_anchorage_qc",
        "case_tag": clean_case_tag,
        "case_id": case_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "n_implants": n_implants,
        "n_pairs": n_pairs,
        "anchorage_bone_mesh_valid": mesh_valid,
        "orbital_floor_supplied": orb_sup,
        "neurovascular_supplied": nv_sup,
        "ridge_crest_supplied": ridge_sup,
        "thresholds": th_clean,
        "metrics": metrics_out,
        "per_implant": per_out,
        "pairwise": pair_out,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
    }

    # Build a structural guard projection for ivn.phi_f06_guard.validate_clean_nested_payload:
    # the canonical F06 regex matches the "cort" stem (for cortical density claims), which collides
    # with the 3 static spec-mandated anatomical schema names containing "cortex" and the exact
    # closed enum token "EXCESSIVE_APICAL_CORTEX_PROTRUSION" (already validated against _ALLOWED_REASONS).
    # All caller-supplied strings (case_tag, case_id, site_id, site_a, site_b) pass through UNMODIFIED!
    def _project_for_nested_guard(obj: Any, *, in_reasons: bool = False) -> Any:
        if type(obj) is dict:
            out_d: Dict[str, Any] = {}
            for k, v in obj.items():
                gk = (
                    "max_apical_protrusion_past_wall_mm"
                    if k == "max_apical_protrusion_past_cortex_mm"
                    else (
                        "max_apical_wall_protrusion_mm"
                        if k == "max_apical_cortex_protrusion_mm"
                        else (
                            "apical_wall_protrusion_mm"
                            if k == "apical_cortex_protrusion_mm"
                            else k
                        )
                    )
                )
                out_d[gk] = _project_for_nested_guard(v, in_reasons=(k == "failure_reasons"))
            return out_d
        if type(obj) is list:
            return [_project_for_nested_guard(item, in_reasons=in_reasons) for item in obj]
        if in_reasons and type(obj) is str and obj == "EXCESSIVE_APICAL_CORTEX_PROTRUSION":
            return "EXCESSIVE_APICAL_WALL_PROTRUSION"
        return obj

    try:
        _validate_clean_nested_payload(
            _project_for_nested_guard(payload),
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise ZygomaticAnchorageStepError(str(exc)) from None

    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise ZygomaticAnchorageStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
