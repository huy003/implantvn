"""V2-167 (BSP-M6-15): Chairside 3D Slicer logic wrapper for surgical guide
inter-sleeve resin bridge wall strength & distal free-end cantilever wing
flexural deflection QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Pure-Python, strictly read-only, tamper-proof, PHI-free,
  ``allow_nan=False`` JSON diagnostics.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``, and
  ``mechanical_test_verified=False``.
- NEVER mutates ``review_graph``.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly
  from ``ivn.phi_f06_guard`` (zero duplicated regexes). Module-load bindings
  protect fail-closed safety invariants against post-import monkeypatching
  (forging ``PASS`` or admitting ``NaN``/``Inf``/PHI); note that the shared
  ``ivn.phi_f06_guard.validate_clean_nested_payload`` guard still consults
  ``math.isfinite`` at call time, so patching ``math.isfinite`` to ``False``
  fails closed on payload serialization (availability only).
- Independently recomputes every 3D cylinder-to-cylinder bridge wall clearance
  (retaining certified primal-dual ``[lb, ub]`` bounds and failing closed on
  ambiguous contact or threshold intervals) and Euler-Bernoulli cantilever beam
  metric from validated raw dataclass ``__dict__`` snapshots, defeating
  monkeypatched ``.validate()`` or core helpers, and rejects NFC/NFD/NFKC
  duplicate case/site/wing identifiers.
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import unicodedata as _unicodedata_mod

import numpy as _np_mod

from ivn.guide_bridge_strength_qc import (
    CantileverWingMeasurement as _WING_MEAS_CLS,
    DistalCantileverWingSpec as _WING_CLS,
    GUIDE_BRIDGE_STRENGTH_FAILURE_REASONS as _CANONICAL_REASONS,
    GUIDE_BRIDGE_STRENGTH_FAILURE_REASON_SET as _ALLOWED_REASONS,
    GuideBridgeStrengthError as _QC_ERROR_CLS,
    GuideBridgeStrengthQC as _QC_CLS,
    GuideBridgeStrengthThresholds as _THR_CLS,
    GuideResinMechanicsSpec as _RESIN_CLS,
    GuideSleeveHousingSpec as _HOUSING_CLS,
    InterSleeveBridgePairMeasurement as _PAIR_MEAS_CLS,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    ReviewGraph as _REVIEW_GRAPH_CLS,
    _AuditLogList as _AUDIT_LOG_LIST_CLS,
)
_RG_ORIG_LOG_DESC = type.__getattribute__(_REVIEW_GRAPH_CLS, "__dict__").get("log")

__all__ = [
    "GuideBridgeStrengthStepError",
    "guide_bridge_strength_diagnostics",
]

# Private module-load bindings protecting fail-closed safety invariants against
# post-import monkeypatching (shared ivn.phi_f06_guard payload checks still
# consult math.isfinite at call time and fail closed if patched to False).
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_SQRT = _math_mod.sqrt
_SIN = _math_mod.sin
_COS = _math_mod.cos
_ACOS = _math_mod.acos
_ATAN2 = _math_mod.atan2
_DEGREES = _math_mod.degrees
_PI = _math_mod.pi
_HALF_PI = 0.5 * _PI
_UNICODEDATA_NORMALIZE = _unicodedata_mod.normalize
_NP_ARRAY = _np_mod.array
_NP_DOT = _np_mod.dot
_NP_CROSS = _np_mod.cross
_NP_FLOAT64 = _np_mod.float64
_RG_ORIG_DICT_DESC = type.__getattribute__(_REVIEW_GRAPH_CLS, "__dict__").get("__dict__")
_RG_DICT_DESC_TYPE = type(_RG_ORIG_DICT_DESC)

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons

_REASON_ORDER: Tuple[str, ...] = tuple(_CANONICAL_REASONS)
_REASON_SET: FrozenSet[str] = frozenset(_ALLOWED_REASONS)

_RESIN_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_RESIN_CLS))
_HOUSING_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_HOUSING_CLS))
_WING_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_WING_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_PAIR_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_PAIR_MEAS_CLS))
_WING_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_WING_MEAS_CLS))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))

_MAX_COORD_MM: float = 1e6
_MAX_GEOM_SIZE_MM: float = 1e3
_MAX_MODULUS_MPA: float = 1e7
_MAX_STRENGTH_MPA: float = 1e6
_MAX_LOAD_N: float = 1e5
_MAX_STRESS_RATIO_THR: float = 1e3
_MAX_SUPPORT_TEETH: int = 64
_MIN_WING_SPAN_MM: float = 1e-9
_MAX_HOUSINGS: int = 32
_MAX_WINGS: int = 32
_MAX_CASES: int = 64
_MAX_PAIRS: int = (_MAX_HOUSINGS * (_MAX_HOUSINGS - 1)) // 2
_MAX_CASE_NODES: int = 64 + 8 * _MAX_PAIRS + 16 * _MAX_WINGS
_MAX_DIAG_PAYLOAD_NODES: int = 64 + _MAX_CASES * _MAX_CASE_NODES

_BOUNDARY_REL_TOL: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-11
_CERT_REL_TOL: float = 1e-12
_PARALLEL_SIN_TOL: float = 1e-15
_CYL_OVERLAP_TOL_MM: float = 1e-13


class GuideBridgeStrengthStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside bridge-strength diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _canon_key(clean_id: str) -> str:
    return _UNICODEDATA_NORMALIZE("NFKC", clean_id)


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
        raise GuideBridgeStrengthStepError(str(exc)) from None


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not _ISFINITE(value):
        raise GuideBridgeStrengthStepError(f"{label}: INVALID_FLOAT")
    return _clean_zero(value)


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise GuideBridgeStrengthStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise GuideBridgeStrengthStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(value: object, label: str, *, max_abs: Optional[float]) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise GuideBridgeStrengthStepError(f"{label}: INVALID_VEC3")
    out = (
        _req_float(value[0], f"{label}[0]"),
        _req_float(value[1], f"{label}[1]"),
        _req_float(value[2], f"{label}[2]"),
    )
    if max_abs is not None and any(abs(c) > max_abs for c in out):
        raise GuideBridgeStrengthStepError(f"{label}: COORD_OUT_OF_RANGE")
    return out


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale == 0.0:
        raise GuideBridgeStrengthStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = _HYPOT(sx, sy, sz)
    if not _ISFINITE(norm) or norm == 0.0:
        raise GuideBridgeStrengthStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (_ISFINITE(ux) and _ISFINITE(uy) and _ISFINITE(uz)):
        raise GuideBridgeStrengthStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * abs(thr)


def _fmatch(actual: float, expected: float) -> bool:
    if expected == 0.0:
        return actual == 0.0
    return abs(actual - expected) <= _REVERIFY_REL_TOL * abs(expected)


# =============================================================================
# Independent Analytical Solver (Immune to Core Module Monkeypatching)
# =============================================================================


def _proj_a(qx: float, qy: float, qz: float, r_a: float, h_a: float) -> Tuple[float, float, float]:
    px = -h_a if qx < -h_a else (h_a if qx > h_a else qx)
    rho = _HYPOT(qy, qz)
    if rho > r_a:
        return (px, r_a * (qy / rho), r_a * (qz / rho))
    return (px, qy, qz)


def _proj_b(
    px: float,
    py: float,
    pz: float,
    dx: float,
    dy: float,
    dz: float,
    c: float,
    s: float,
    r_b: float,
    h_b: float,
) -> Tuple[float, float, float]:
    rx, ry, rz = px - dx, py - dy, pz - dz
    t_raw = rx * c + ry * s
    t = -h_b if t_raw < -h_b else (h_b if t_raw > h_b else t_raw)
    wv = -rx * s + ry * c
    wz = rz
    rho = _HYPOT(wv, wz)
    if rho > r_b:
        wv = r_b * (wv / rho)
        wz = r_b * (wz / rho)
    return (dx + t * c - wv * s, dy + t * s + wv * c, dz + wz)


def _sup_a(nx: float, ny: float, nz: float, r_a: float, h_a: float) -> Tuple[float, float, float]:
    ax = h_a if nx >= 0.0 else -h_a
    rho = _HYPOT(ny, nz)
    if rho > 1e-300:
        return (ax, r_a * (ny / rho), r_a * (nz / rho))
    return (ax, 0.0, 0.0)


def _sup_b(
    nx: float,
    ny: float,
    nz: float,
    dx: float,
    dy: float,
    dz: float,
    c: float,
    s: float,
    r_b: float,
    h_b: float,
) -> Tuple[float, float, float]:
    dot = nx * c + ny * s
    t = h_b if dot >= 0.0 else -h_b
    wv = -nx * s + ny * c
    wz = nz
    rho = _HYPOT(wv, wz)
    if rho > 1e-300:
        rv = r_b * (wv / rho)
        rz = r_b * (wz / rho)
        return (dx + t * c - rv * s, dy + t * s + rv * c, dz + rz)
    return (dx + t * c, dy + t * s, dz)


def _cp_seg(a: Any, b: Any) -> Tuple[Any, List[int], List[float]]:
    ab = b - a
    d = float(_NP_DOT(ab, ab))
    if d <= 1e-30:
        return a.copy(), [0], [1.0]
    t = -float(_NP_DOT(a, ab)) / d
    if t <= 0.0:
        return a.copy(), [0], [1.0]
    if t >= 1.0:
        return b.copy(), [1], [1.0]
    return a + t * ab, [0, 1], [1.0 - t, t]


def _cp_tri(a: Any, b: Any, c: Any) -> Tuple[Any, List[int], List[float]]:
    ab, ac, ao = b - a, c - a, -a
    d1, d2 = float(_NP_DOT(ab, ao)), float(_NP_DOT(ac, ao))
    if d1 <= 0.0 and d2 <= 0.0:
        return a.copy(), [0], [1.0]
    bo = -b
    d3, d4 = float(_NP_DOT(ab, bo)), float(_NP_DOT(ac, bo))
    if d3 >= 0.0 and d4 <= d3:
        return b.copy(), [1], [1.0]
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab, [0, 1], [1.0 - v, v]
    co = -c
    d5, d6 = float(_NP_DOT(ab, co)), float(_NP_DOT(ac, co))
    if d6 >= 0.0 and d5 <= d6:
        return c.copy(), [2], [1.0]
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac, [0, 2], [1.0 - w, w]
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), [1, 2], [1.0 - w, w]
    denom = va + vb + vc
    if denom <= 1e-30:
        best_q, best_keep, best_w = _cp_seg(a, b)
        best_d2 = float(_NP_DOT(best_q, best_q))
        for p0, p1, idx_map in ((a, c, (0, 2)), (b, c, (1, 2))):
            q_e, k_e, w_e = _cp_seg(p0, p1)
            d2_e = float(_NP_DOT(q_e, q_e))
            if d2_e < best_d2:
                best_q = q_e
                best_d2 = d2_e
                best_keep = [idx_map[m] for m in k_e]
                best_w = w_e
        return best_q, best_keep, best_w
    den = 1.0 / denom
    v, w = vb * den, vc * den
    return a + v * ab + w * ac, [0, 1, 2], [1.0 - v - w, v, w]


def _cp_tet(pts: List[Any]) -> Tuple[Optional[Any], List[int], List[float]]:
    best_p: Optional[Any] = None
    best_d2 = float("inf")
    best_k: List[int] = [0, 1, 2, 3]
    best_w: List[float] = [0.25, 0.25, 0.25, 0.25]
    inside = True
    for i, j, k, opp in ((0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2), (1, 3, 2, 0)):
        pi, pj, pk, po = pts[i], pts[j], pts[k], pts[opp]
        n = _NP_CROSS(pj - pi, pk - pi)
        po_vec = po - pi
        s_opp = float(_NP_DOT(n, po_vec))
        s_o = float(_NP_DOT(n, -pi))
        n2 = float(_NP_DOT(n, n))
        po2 = float(_NP_DOT(po_vec, po_vec))
        deg_tol = max(1e-24, 1e-14 * _SQRT(n2 * po2))
        if abs(s_opp) <= deg_tol or s_opp * s_o < 0.0:
            inside = False
            q, keep, w = _cp_tri(pi, pj, pk)
            d2 = float(_NP_DOT(q, q))
            if d2 < best_d2:
                best_p, best_d2 = q, d2
                best_k = [[i, j, k][m] for m in keep]
                best_w = w
    if inside or best_p is None or best_d2 <= 1e-30:
        return None, best_k, best_w
    return best_p, best_k, best_w


def _spg_step(
    q_init: Tuple[float, float, float],
    r_a: float,
    h_a: float,
    r_b: float,
    h_b: float,
    dx: float,
    dy: float,
    dz: float,
    c: float,
    s: float,
    best_u: float,
    best_l: float,
    max_iter: int,
) -> Tuple[float, float, Tuple[float, float, float], Tuple[float, float, float]]:
    qx, qy, qz = q_init
    px, py, pz = _proj_a(qx, qy, qz, r_a, h_a)
    gx, gy, gz = qx - px, qy - py, qz - pz
    best_q = (qx, qy, qz)
    alpha = 1.0
    for it in range(max_iter):
        u = _HYPOT(gx, gy, gz)
        if u < best_u:
            best_u = u
            best_q = (qx, qy, qz)
        if best_u <= _CYL_OVERLAP_TOL_MM:
            return 0.0, 0.0, best_q, (0.0, 0.0, 0.0)
        nx, ny, nz = gx / u, gy / u, gz / u
        sa = _sup_a(nx, ny, nz, r_a, h_a)
        sb = _sup_b(-nx, -ny, -nz, dx, dy, dz, c, s, r_b, h_b)
        lb = (sb[0] - sa[0]) * nx + (sb[1] - sa[1]) * ny + (sb[2] - sa[2]) * nz
        if lb > best_l:
            best_l = lb
        if best_u - best_l <= 1e-13 * max(1.0, best_u):
            return best_u, best_l, best_q, (gx, gy, gz)
        f_cur = 0.5 * u * u
        step = alpha
        accepted = False
        tx, ty, tz = qx, qy, qz
        tpx, tpy, tpz = px, py, pz
        tgx, tgy, tgz = gx, gy, gz
        for _ in range(20):
            tx, ty, tz = _proj_b(
                qx - step * gx, qy - step * gy, qz - step * gz, dx, dy, dz, c, s, r_b, h_b
            )
            tpx, tpy, tpz = _proj_a(tx, ty, tz, r_a, h_a)
            tgx, tgy, tgz = tx - tpx, ty - tpy, tz - tpz
            if 0.5 * (tgx * tgx + tgy * tgy + tgz * tgz) < f_cur:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            tx, ty, tz = _proj_b(px, py, pz, dx, dy, dz, c, s, r_b, h_b)
            tpx, tpy, tpz = _proj_a(tx, ty, tz, r_a, h_a)
            tgx, tgy, tgz = tx - tpx, ty - tpy, tz - tpz
        dqx, dqy, dqz = tx - qx, ty - qy, tz - qz
        dgx, dgy, dgz = tgx - gx, tgy - gy, tgz - gz
        s_dot_y = dqx * dgx + dqy * dgy + dqz * dgz
        if s_dot_y > 1e-32:
            if it % 2 == 0:
                alpha = (dqx * dqx + dqy * dqy + dqz * dqz) / s_dot_y
            else:
                alpha = s_dot_y / max(1e-32, dgx * dgx + dgy * dgy + dgz * dgz)
            alpha = max(1.0, min(alpha, 1e12))
        else:
            alpha = 1.0
        qx, qy, qz = tx, ty, tz
        px, py, pz = tpx, tpy, tpz
        gx, gy, gz = tgx, tgy, tgz
    return best_u, best_l, best_q, (gx, gy, gz)


def _indep_dual_phi(
    nx: float,
    ny: float,
    nz: float,
    r_a: float,
    h_a: float,
    r_b: float,
    h_b: float,
    dx: float,
    dy: float,
    dz: float,
    c: float,
    s: float,
) -> float:
    norm = _HYPOT(nx, ny, nz)
    if norm <= 1e-300:
        return -float("inf")
    ux, uy, uz = nx / norm, ny / norm, nz / norm
    pa = h_a * abs(ux) + r_a * _HYPOT(uy, uz)
    nb_ax = c * ux + s * uy
    nb_rad = _HYPOT(-s * ux + c * uy, uz)
    pb = h_b * abs(nb_ax) + r_b * nb_rad
    return (ux * dx + uy * dy + uz * dz) - pa - pb


def _indep_disk_to_std_cyl(
    x0x: float,
    x0y: float,
    x0z: float,
    v1x: float,
    v1y: float,
    r_disk: float,
    r_cyl: float,
    h_cyl: float,
) -> Tuple[float, Tuple[float, float, float], Tuple[float, float, float], List[Tuple[float, float, float]]]:
    ax0z = abs(x0z)
    sign_z0 = 1.0 if x0z > 0.0 else (-1.0 if x0z < 0.0 else 0.0)

    def _eval_u_w(
        u: float, w: float
    ) -> Tuple[float, Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float]:
        qx = x0x + u * v1x
        qy = x0y + u * v1y
        if ax0z <= w:
            qz = 0.0
            sz = 0.0
        else:
            qz = x0z - sign_z0 * w
            sz = sign_z0
        px = -h_cyl if qx < -h_cyl else (h_cyl if qx > h_cyl else qx)
        ex = qx - px
        rho = _HYPOT(qy, qz)
        if rho > r_cyl:
            er = rho - r_cyl
            inv_rho = 1.0 / rho
            ry = qy * inv_rho
            rz = qz * inv_rho
            ey = er * ry
            ez = er * rz
            py = r_cyl * ry
            pz = r_cyl * rz
            d = _HYPOT(ex, er)
        else:
            ey = 0.0
            ez = 0.0
            py = qy
            pz = qz
            d = abs(ex)
        return d, (qx, qy, qz), (px, py, pz), (ex, ey, ez), sz

    def _safe_w(u: float) -> float:
        ratio = max(-1.0, min(1.0, u / r_disk))
        return r_disk * _SQRT(max(0.0, (1.0 - ratio) * (1.0 + ratio)))

    best_d = float("inf")
    best_q = (x0x, x0y, x0z)
    best_p = (0.0, 0.0, 0.0)
    cand_e: List[Tuple[float, float, float]] = []

    def _consider(u: float, w: float) -> Tuple[float, Tuple[float, float, float]]:
        nonlocal best_d, best_q, best_p
        d, q, p, e, _ = _eval_u_w(u, w)
        if d < best_d:
            best_d, best_q, best_p = d, q, p
        return d, e

    if abs(v1x) > 1e-300:
        u1 = (-h_cyl - x0x) / v1x
        u2 = (h_cyl - x0x) / v1x
        if u1 > u2:
            u1, u2 = u2, u1
        u_lo = max(-r_disk, u1)
        u_hi = min(r_disk, u2)
    else:
        if abs(x0x) <= h_cyl:
            u_lo, u_hi = -r_disk, r_disk
        else:
            u_lo, u_hi = 1.0, -1.0

    if u_lo <= u_hi:
        for uc in (u_lo, u_hi, 0.5 * (u_lo + u_hi)):
            _consider(uc, _safe_w(uc))
        if u_lo <= 0.0 <= u_hi:
            _consider(0.0, r_disk)
        if best_d <= _CYL_OVERLAP_TOL_MM:
            return 0.0, best_q, best_p, []

        if abs(v1y) <= 1e-300:
            uc = 0.0 if u_lo <= 0.0 <= u_hi else (u_lo if u_lo > 0.0 else u_hi)
            _consider(uc, _safe_w(uc))
        else:
            t_lo = _ACOS(max(-1.0, min(1.0, -u_lo / r_disk)))
            t_hi = _ACOS(max(-1.0, min(1.0, -u_hi / r_disk)))
            if t_lo > t_hi:
                t_lo, t_hi = t_hi, t_lo
            lo, hi = t_lo, t_hi
            for _ in range(62):
                mid = 0.5 * (lo + hi)
                st = _SIN(mid)
                ct = _COS(mid)
                u = -r_disk * ct
                w = r_disk * st
                qy = x0y + u * v1y
                if ax0z <= w:
                    qz = 0.0
                    sz = 0.0
                else:
                    qz = x0z - sign_z0 * w
                    sz = sign_z0
                deriv = qy * v1y * st - sz * qz * ct
                if deriv == 0.0:
                    lo = hi = mid
                    break
                if deriv < 0.0:
                    lo = mid
                else:
                    hi = mid
            mid = 0.5 * (lo + hi)
            uc = max(u_lo, min(u_hi, -r_disk * _COS(mid)))
            _consider(uc, r_disk * _SIN(mid))
            u_qy0 = -x0y / v1y
            if u_lo <= u_qy0 <= u_hi:
                _consider(u_qy0, _safe_w(u_qy0))

        if best_d <= _CYL_OVERLAP_TOL_MM:
            return 0.0, best_q, best_p, []

    _, e_l = _consider(-r_disk, 0.0)
    _, e_r = _consider(r_disk, 0.0)
    _, e_0 = _consider(0.0, r_disk)
    cand_e.extend((e_l, e_r, e_0))

    lo, hi = 0.0, _PI
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        st = _SIN(mid)
        ct = _COS(mid)
        u = -r_disk * ct
        w = r_disk * st
        d, q, p, (ex, ey, ez), sz = _eval_u_w(u, w)
        if d < best_d:
            best_d, best_q, best_p = d, q, p
        if best_d <= _CYL_OVERLAP_TOL_MM:
            return 0.0, best_q, best_p, []
        deriv = (ex * v1x + ey * v1y) * st - sz * ez * ct
        if deriv == 0.0:
            lo = hi = mid
            break
        if deriv < 0.0:
            lo = mid
        else:
            hi = mid
    for th in (lo, 0.5 * (lo + hi), hi):
        _, e_end = _consider(-r_disk * _COS(th), r_disk * _SIN(th))
        cand_e.append(e_end)
    cand_e.append((best_q[0] - best_p[0], best_q[1] - best_p[1], best_q[2] - best_p[2]))
    return best_d, best_q, best_p, cand_e


def _indep_cyl_dist_intrinsic(
    r_a: float,
    h_a: float,
    r_b: float,
    h_b: float,
    dx: float,
    dy: float,
    dz: float,
    c: float,
    s: float,
) -> Tuple[float, float]:
    best_u = float("inf")
    best_l = 0.0
    best_p: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    best_q: Tuple[float, float, float] = (dx, dy, dz)
    cand_normals: List[Tuple[float, float, float]] = [
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (c, s, 0.0),
        (-c, -s, 0.0),
    ]

    def _upd(d: float, p: Tuple[float, float, float], q: Tuple[float, float, float]) -> None:
        nonlocal best_u, best_p, best_q
        if d < best_u:
            best_u, best_p, best_q = d, p, q

    tb_star = -dy / s
    ta_star = dx + tb_star * c
    if abs(ta_star) <= h_a and abs(tb_star) <= h_b:
        if dz <= r_a + r_b:
            z0 = 0.5 * (max(-r_a, dz - r_b) + min(r_a, dz + r_b))
            p_int = (ta_star, 0.0, z0)
            q_int = _proj_b(p_int[0], p_int[1], p_int[2], dx, dy, dz, c, s, r_b, h_b)
            d_int = _HYPOT(q_int[0] - p_int[0], q_int[1] - p_int[1], q_int[2] - p_int[2])
            _upd(d_int, p_int, q_int)
        else:
            p_int = (ta_star, 0.0, r_a)
            q_int = (dx + tb_star * c, dy + tb_star * s, dz - r_b)
            d_int = _HYPOT(q_int[0] - p_int[0], q_int[1] - p_int[1], q_int[2] - p_int[2])
            _upd(d_int, p_int, q_int)

    if best_u <= _CYL_OVERLAP_TOL_MM:
        return 0.0, 0.0

    for sig in (-1.0, 1.0):
        d_db, q_db, p_db, es_db = _indep_disk_to_std_cyl(
            dx + sig * h_b * c, dy + sig * h_b * s, dz, -s, c, r_b, r_a, h_a
        )
        _upd(d_db, p_db, q_db)
        if best_u <= _CYL_OVERLAP_TOL_MM:
            return 0.0, 0.0
        cand_normals.extend(es_db)

    dpx = -(dx * c + dy * s)
    dpy = dx * s - dy * c
    dpz = -dz
    for sig in (-1.0, 1.0):
        d_da, p_loc, q_loc, es_loc = _indep_disk_to_std_cyl(
            dpx + sig * h_a * c, dpy - sig * h_a * s, dpz, s, c, r_a, r_b, h_b
        )
        p_da = (dx + p_loc[0] * c - p_loc[1] * s, dy + p_loc[0] * s + p_loc[1] * c, dz + p_loc[2])
        q_da = (dx + q_loc[0] * c - q_loc[1] * s, dy + q_loc[0] * s + q_loc[1] * c, dz + q_loc[2])
        _upd(d_da, p_da, q_da)
        if best_u <= _CYL_OVERLAP_TOL_MM:
            return 0.0, 0.0
        for el in es_loc:
            cand_normals.append((-(el[0] * c - el[1] * s), -(el[0] * s + el[1] * c), -el[2]))

    gx, gy, gz = best_q[0] - best_p[0], best_q[1] - best_p[1], best_q[2] - best_p[2]
    cand_normals.append((gx, gy, gz))
    gn = _HYPOT(gx, gy, gz)
    if gn > 1e-300:
        nx, ny, nz = gx / gn, gy / gn, gz / gn
        cand_normals.append((0.0, ny, nz))
        nb_ax = c * nx + s * ny
        cand_normals.append((nx - nb_ax * c, ny - nb_ax * s, nz))

    for nn in cand_normals:
        lb = _indep_dual_phi(nn[0], nn[1], nn[2], r_a, h_a, r_b, h_b, dx, dy, dz, c, s)
        if lb > best_l:
            best_l = lb
    best_l = max(0.0, min(best_l, best_u))
    if best_u - best_l <= 1e-13 * max(1.0, best_u):
        return _clean_zero(best_l), _clean_zero(best_u)

    best_u, best_l, best_q, _ = _spg_step(
        best_q, r_a, h_a, r_b, h_b, dx, dy, dz, c, s, best_u, best_l, 60
    )
    if best_u <= _CYL_OVERLAP_TOL_MM:
        return 0.0, 0.0
    best_l = max(0.0, min(best_l, best_u))
    if best_u - best_l <= 1e-13 * max(1.0, best_u):
        return _clean_zero(best_l), _clean_zero(best_u)

    def _sup(vx: float, vy: float, vz: float) -> Tuple[Any, Tuple[float, float, float]]:
        bx, by, bz = _sup_b(vx, vy, vz, dx, dy, dz, c, s, r_b, h_b)
        ax, ay, az = _sup_a(-vx, -vy, -vz, r_a, h_a)
        return _NP_ARRAY([bx - ax, by - ay, bz - az], dtype=_NP_FLOAT64), (bx, by, bz)

    p_best = _proj_a(best_q[0], best_q[1], best_q[2], r_a, h_a)
    v = _NP_ARRAY(
        [best_q[0] - p_best[0], best_q[1] - p_best[1], best_q[2] - p_best[2]],
        dtype=_NP_FLOAT64,
    )
    w0, b0 = _sup(-float(v[0]), -float(v[1]), -float(v[2]))
    simp_w: List[Any] = [v.copy(), w0]
    simp_b: List[Tuple[float, float, float]] = [best_q, b0]
    v, keep, weights = _cp_seg(simp_w[0], simp_w[1])
    simp_w = [simp_w[i] for i in keep]
    simp_b = [simp_b[i] for i in keep]

    for _ in range(200):
        vv = float(_NP_DOT(v, v))
        if vv <= _CYL_OVERLAP_TOL_MM * _CYL_OVERLAP_TOL_MM:
            return 0.0, 0.0
        nv = _SQRT(vv)
        if nv < best_u:
            best_u = nv
            best_q = (
                sum(weights[i] * simp_b[i][0] for i in range(len(keep))),
                sum(weights[i] * simp_b[i][1] for i in range(len(keep))),
                sum(weights[i] * simp_b[i][2] for i in range(len(keep))),
            )
        w, bw = _sup(-float(v[0]), -float(v[1]), -float(v[2]))
        lb = float(_NP_DOT(w, v)) / nv
        if lb > best_l:
            best_l = lb
        lb_phi = _indep_dual_phi(float(v[0]), float(v[1]), float(v[2]), r_a, h_a, r_b, h_b, dx, dy, dz, c, s)
        if lb_phi > best_l:
            best_l = lb_phi
        best_l = max(0.0, min(best_l, best_u))
        if best_u - best_l <= 1e-13 * max(1.0, best_u):
            return _clean_zero(best_l), _clean_zero(best_u)
        w_tol = 1e-28 * max(1.0, float(_NP_DOT(w, w)))
        if any(float(_NP_DOT(w - s_, w - s_)) <= w_tol for s_ in simp_w):
            break
        simp_w.append(w)
        simp_b.append(bw)
        n_s = len(simp_w)
        if n_s == 2:
            v, keep, weights = _cp_seg(simp_w[0], simp_w[1])
        elif n_s == 3:
            v, keep, weights = _cp_tri(simp_w[0], simp_w[1], simp_w[2])
        else:
            vq, keep, weights = _cp_tet(simp_w)
            if vq is None:
                return 0.0, 0.0
            v = vq
        simp_w = [simp_w[i] for i in keep]
        simp_b = [simp_b[i] for i in keep]

    best_u, best_l, _, g_fin = _spg_step(
        best_q, r_a, h_a, r_b, h_b, dx, dy, dz, c, s, best_u, best_l, 60
    )
    if best_u <= _CYL_OVERLAP_TOL_MM:
        return 0.0, 0.0
    lb_fin = _indep_dual_phi(g_fin[0], g_fin[1], g_fin[2], r_a, h_a, r_b, h_b, dx, dy, dz, c, s)
    if lb_fin > best_l:
        best_l = lb_fin
    best_l = max(0.0, min(best_l, best_u))
    return _clean_zero(best_l), _clean_zero(best_u)


def _indep_pair_clearance(
    c_a: Tuple[float, float, float],
    u_a: Tuple[float, float, float],
    r_a: float,
    h_a_full: float,
    c_b: Tuple[float, float, float],
    u_b: Tuple[float, float, float],
    r_b: float,
    h_b_full: float,
) -> Tuple[float, float, float, float, bool, bool]:
    delta = (c_b[0] - c_a[0], c_b[1] - c_a[1], c_b[2] - c_a[2])
    center_dist = _clean_zero(_HYPOT(delta[0], delta[1], delta[2]))
    h_a = 0.5 * h_a_full
    h_b = 0.5 * h_b_full

    cos_raw = _dot3(u_a, u_b)
    if cos_raw < 0.0:
        u_b_al = (-u_b[0], -u_b[1], -u_b[2])
        cos_al = -cos_raw
    else:
        u_b_al = u_b
        cos_al = cos_raw

    cross = _cross3(u_a, u_b_al)
    sin_al = _HYPOT(cross[0], cross[1], cross[2])
    norm_cs = _HYPOT(cos_al, sin_al)
    if norm_cs > 0.0:
        c_int = cos_al / norm_cs
        s_int = sin_al / norm_cs
    else:
        c_int = 1.0
        s_int = 0.0
    angle_deg = _clean_zero(_DEGREES(_ATAN2(s_int, c_int)))

    def _parallel_clearance() -> Tuple[float, float, float, float, bool, bool]:
        d_par = _dot3(delta, u_a)
        d_perp_vec = (
            delta[0] - d_par * u_a[0],
            delta[1] - d_par * u_a[1],
            delta[2] - d_par * u_a[2],
        )
        d_perp = _HYPOT(d_perp_vec[0], d_perp_vec[1], d_perp_vec[2])
        g_par = max(0.0, abs(d_par) - (h_a + h_b))
        g_perp = max(0.0, d_perp - (r_a + r_b))
        clr_par = _clean_zero(_HYPOT(g_par, g_perp))
        ov_par = clr_par <= _CYL_OVERLAP_TOL_MM
        if ov_par:
            clr_par = 0.0
        return center_dist, angle_deg, clr_par, clr_par, ov_par, True

    if sin_al <= _PARALLEL_SIN_TOL or s_int <= _PARALLEL_SIN_TOL:
        return _parallel_clearance()

    e1 = u_a
    e3_raw = (cross[0] / sin_al, cross[1] / sin_al, cross[2] / sin_al)
    e3_dot = _dot3(e3_raw, e1)
    e3_orth = (
        e3_raw[0] - e3_dot * e1[0],
        e3_raw[1] - e3_dot * e1[1],
        e3_raw[2] - e3_dot * e1[2],
    )
    e3_norm = _HYPOT(e3_orth[0], e3_orth[1], e3_orth[2])
    if e3_norm <= 1e-6:
        return _parallel_clearance()
    e3 = (e3_orth[0] / e3_norm, e3_orth[1] / e3_norm, e3_orth[2] / e3_norm)
    e2_raw = _cross3(e3, e1)
    e2_norm = _HYPOT(e2_raw[0], e2_raw[1], e2_raw[2])
    if e2_norm <= 1e-6:
        return _parallel_clearance()
    e2 = (e2_raw[0] / e2_norm, e2_raw[1] / e2_norm, e2_raw[2] / e2_norm)

    dx = _dot3(delta, e1)
    dy = _dot3(delta, e2)
    dz = abs(_dot3(delta, e3))
    lb, ub = _indep_cyl_dist_intrinsic(r_a, h_a, r_b, h_b, dx, dy, dz, c_int, s_int)
    lb = _clean_zero(max(0.0, min(lb, ub)))
    ub = _clean_zero(max(0.0, ub))
    certified = (ub - lb) <= _CERT_REL_TOL * max(1.0, ub)
    overlapping = (ub <= _CYL_OVERLAP_TOL_MM) or (lb <= _CYL_OVERLAP_TOL_MM)
    if overlapping:
        return center_dist, angle_deg, 0.0, 0.0 if ub <= _CYL_OVERLAP_TOL_MM else ub, True, certified
    return center_dist, angle_deg, lb, ub, False, certified


def _independent_recompute(
    resin: Dict[str, Any],
    housings: List[Dict[str, Any]],
    wings: List[Dict[str, Any]],
    thr: Dict[str, Any],
) -> Dict[str, Any]:
    e_mpa: float = resin["flexural_modulus_mpa"]
    sig_f_mpa: float = resin["flexural_strength_mpa"]

    min_wall_thr: float = thr["min_inter_sleeve_bridge_wall_mm"]
    max_span_thr: float = thr["max_cantilever_wing_span_mm"]
    max_defl_thr: float = thr["max_wing_deflection_mm"]
    max_apex_thr: float = thr["max_induced_apical_error_mm"]
    max_sr_thr: float = thr["max_wing_bending_stress_ratio"]
    min_teeth_thr: int = thr["min_supporting_teeth_for_free_end"]

    wall_tol = _btol(min_wall_thr)
    span_tol = _btol(max_span_thr)
    defl_tol = _btol(max_defl_thr)
    apex_tol = _btol(max_apex_thr)
    sr_tol = _btol(max_sr_thr)

    s_housings = sorted(housings, key=lambda h: (_canon_key(h["site_id"]), h["site_id"]))
    s_wings = sorted(wings, key=lambda w: (_canon_key(w["wing_id"]), w["wing_id"]))

    max_reach = max(h["drill_reach_to_apex_mm"] for h in s_housings)
    u_axes = [h["axis_unit_lps"] for h in s_housings]

    pair_rows: List[Dict[str, Any]] = []
    min_bridge_wall: Optional[float] = None
    bridge_wall_failed = False

    n_h = len(s_housings)
    for i in range(n_h):
        ha = s_housings[i]
        ua = u_axes[i]
        for j in range(i + 1, n_h):
            hb = s_housings[j]
            ub = u_axes[j]
            cd, ang, clr_lb, clr_ub, ov, certified = _indep_pair_clearance(
                ha["center_lps"],
                ua,
                ha["outer_housing_radius_mm"],
                ha["sleeve_height_mm"],
                hb["center_lps"],
                ub,
                hb["outer_housing_radius_mm"],
                hb["sleeve_height_mm"],
            )
            cutoff = min_wall_thr - wall_tol
            ok_pair = (not ov) and certified and (clr_lb >= cutoff) and (clr_ub >= cutoff)
            clr = clr_lb
            if not ok_pair:
                bridge_wall_failed = True
            if min_bridge_wall is None or clr < min_bridge_wall:
                min_bridge_wall = clr
            pair_rows.append(
                {
                    "site_id_a": ha["site_id"],
                    "site_id_b": hb["site_id"],
                    "center_distance_mm": cd,
                    "inter_axis_angle_deg": ang,
                    "bridge_wall_clearance_mm": clr,
                    "housings_overlapping": ov,
                    "passed_bridge_wall": ok_pair,
                }
            )

    wing_rows: List[Dict[str, Any]] = []
    max_span: Optional[float] = None
    max_defl: Optional[float] = None
    max_apex: Optional[float] = None
    max_sr: Optional[float] = None
    min_teeth_obs: Optional[int] = None

    span_failed = False
    defl_failed = False
    apex_failed = False
    stress_failed = False
    support_failed = False

    for wd in s_wings:
        anc = wd["anchor_fulcrum_lps"]
        lod = wd["loaded_sleeve_lps"]
        w_mm = wd["wing_width_mm"]
        t_mm = wd["wing_thickness_mm"]
        f_n = wd["axial_drill_load_n"]
        teeth = wd["supporting_tooth_count"]
        has_stop = wd["has_mucosa_stop_or_pin"]

        span = _clean_zero(_HYPOT(lod[0] - anc[0], lod[1] - anc[1], lod[2] - anc[2]))
        inertia = _clean_zero((w_mm * t_mm * t_mm * t_mm) / 12.0)
        sec_mod = _clean_zero((w_mm * t_mm * t_mm) / 6.0)
        if not (_ISFINITE(inertia) and inertia > 0.0 and _ISFINITE(sec_mod) and sec_mod > 0.0):
            raise GuideBridgeStrengthStepError("wing_section: INVALID_SECTION_MODULUS")
        ei = e_mpa * inertia
        if not (_ISFINITE(ei) and ei > 0.0):
            raise GuideBridgeStrengthStepError("wing_stiffness: INVALID_EI")

        delta = _clean_zero((f_n * span * span * span) / (3.0 * ei))
        theta_rad = _clean_zero((f_n * span * span) / (2.0 * ei))
        theta_deg = _clean_zero(_DEGREES(theta_rad))
        lat_apical = max_reach * _SIN(min(theta_rad, _HALF_PI))
        err_apex = _clean_zero(_HYPOT(delta, lat_apical))
        stress_mpa = _clean_zero((f_n * span) / sec_mod)
        stress_ratio = _clean_zero(stress_mpa / sig_f_mpa)

        for v in (delta, theta_rad, theta_deg, err_apex, stress_mpa, stress_ratio):
            if not (_ISFINITE(v) and v > 0.0):
                raise GuideBridgeStrengthStepError("wing_metrics: NON_FINITE_OR_NON_POSITIVE")

        ok_span = span <= max_span_thr + span_tol
        ok_defl = delta <= max_defl_thr + defl_tol
        ok_apex = err_apex <= max_apex_thr + apex_tol
        ok_stress = stress_ratio <= max_sr_thr + sr_tol
        ok_support = (teeth >= min_teeth_thr) or has_stop

        if not ok_span:
            span_failed = True
        if not ok_defl:
            defl_failed = True
        if not ok_apex:
            apex_failed = True
        if not ok_stress:
            stress_failed = True
        if not ok_support:
            support_failed = True

        if max_span is None or span > max_span:
            max_span = span
        if max_defl is None or delta > max_defl:
            max_defl = delta
        if max_apex is None or err_apex > max_apex:
            max_apex = err_apex
        if max_sr is None or stress_ratio > max_sr:
            max_sr = stress_ratio
        if min_teeth_obs is None or teeth < min_teeth_obs:
            min_teeth_obs = teeth

        wing_rows.append(
            {
                "wing_id": wd["wing_id"],
                "cantilever_span_mm": span,
                "moment_of_inertia_mm4": inertia,
                "section_modulus_mm3": sec_mod,
                "tip_deflection_mm": delta,
                "bending_slope_rad": theta_rad,
                "bending_slope_deg": theta_deg,
                "max_drill_reach_mm": max_reach,
                "induced_apical_error_mm": err_apex,
                "bending_stress_mpa": stress_mpa,
                "bending_stress_ratio": stress_ratio,
                "supporting_tooth_count": teeth,
                "has_mucosa_stop_or_pin": has_stop,
                "support_adequate": ok_support,
                "passed_wing": (ok_span and ok_defl and ok_apex and ok_stress and ok_support),
            }
        )

    reasons: List[str] = []
    if bridge_wall_failed:
        reasons.append("INTER_SLEEVE_BRIDGE_TOO_THIN")
    if span_failed:
        reasons.append("CANTILEVER_WING_SPAN_EXCEEDED")
    if defl_failed:
        reasons.append("CANTILEVER_WING_DEFLECTION_EXCEEDED")
    if apex_failed:
        reasons.append("INDUCED_APICAL_DEVIATION_EXCEEDED")
    if stress_failed:
        reasons.append("WING_BENDING_STRESS_EXCEEDED")
    if support_failed:
        reasons.append("INSUFFICIENT_FREE_END_SUPPORT")

    passed = len(reasons) == 0
    return {
        "n_housings": n_h,
        "n_housing_pairs": len(pair_rows),
        "n_wings": len(wing_rows),
        "max_drill_reach_mm": max_reach,
        "min_inter_sleeve_bridge_wall_mm": min_bridge_wall,
        "max_cantilever_wing_span_mm": max_span,
        "max_wing_deflection_mm": max_defl,
        "max_induced_apical_error_mm": max_apex,
        "max_wing_bending_stress_ratio": max_sr,
        "min_wing_supporting_teeth": min_teeth_obs,
        "per_pair": pair_rows,
        "per_wing": wing_rows,
        "failure_reasons": tuple(reasons),
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Read-only inspection of optional ``ReviewGraph`` (NEVER invokes descriptors or mutates state)."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise GuideBridgeStrengthStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    for base in type.__getattribute__(_REVIEW_GRAPH_CLS, "__mro__"):
        if base is object:
            break
        cls_dict = type.__getattribute__(base, "__dict__")
        if "__dict__" in cls_dict:
            dict_desc = cls_dict["__dict__"]
            if base is _REVIEW_GRAPH_CLS:
                if dict_desc is not _RG_ORIG_DICT_DESC:
                    raise GuideBridgeStrengthStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
            elif type(dict_desc) is not _RG_DICT_DESC_TYPE:
                raise GuideBridgeStrengthStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
        if "a" in cls_dict or "_log_entries" in cls_dict:
            raise GuideBridgeStrengthStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
        if "log" in cls_dict and not (base is _REVIEW_GRAPH_CLS and cls_dict["log"] is _RG_ORIG_LOG_DESC):
            raise GuideBridgeStrengthStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
    try:
        raw_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise GuideBridgeStrengthStepError("review_graph: MALFORMED_STATE") from None
    if type(raw_dict) is not dict or not all(type(k) is str for k in raw_dict.keys()):
        raise GuideBridgeStrengthStepError("review_graph: MALFORMED_STATE")
    if "a" not in raw_dict:
        raise GuideBridgeStrengthStepError("review_graph: MALFORMED_STATE")
    artifacts = raw_dict["a"]
    if "_log_entries" in raw_dict:
        log_entries = raw_dict["_log_entries"]
    elif "log" in raw_dict:
        log_entries = raw_dict["log"]
    else:
        raise GuideBridgeStrengthStepError("review_graph: MALFORMED_STATE")
    if type(artifacts) is not dict or type(log_entries) not in (list, _AUDIT_LOG_LIST_CLS):
        raise GuideBridgeStrengthStepError("review_graph: MALFORMED_CONTAINERS")
    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": int(len(log_entries)),
    }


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
        raise GuideBridgeStrengthStepError(str(exc)) from None

    # Validate nested resin spec directly from __dict__
    try:
        raw_resin = _VALIDATE_STRICT_DC(
            raw_qc["resin"],
            _RESIN_FIELDS,
            label=f"{prefix}.resin",
            expected_type=_RESIN_CLS,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthStepError(str(exc)) from None
    resin_code = _guard_id(raw_resin["resin_code"], f"{prefix}.resin.resin_code")
    e_mpa = _req_float(raw_resin["flexural_modulus_mpa"], f"{prefix}.resin.flexural_modulus_mpa")
    sig_mpa = _req_float(raw_resin["flexural_strength_mpa"], f"{prefix}.resin.flexural_strength_mpa")
    if not (0.0 < e_mpa <= _MAX_MODULUS_MPA) or not (0.0 < sig_mpa <= _MAX_STRENGTH_MPA):
        raise GuideBridgeStrengthStepError(f"{prefix}.resin: OUT_OF_RANGE")
    resin_clean: Dict[str, Any] = {
        "resin_code": resin_code,
        "flexural_modulus_mpa": e_mpa,
        "flexural_strength_mpa": sig_mpa,
    }

    # Validate nested thresholds directly from __dict__
    try:
        raw_thr = _VALIDATE_STRICT_DC(
            raw_qc["thresholds"],
            _THR_FIELDS,
            label=f"{prefix}.thresholds",
            expected_type=_THR_CLS,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthStepError(str(exc)) from None
    min_wall_thr = _req_float(
        raw_thr["min_inter_sleeve_bridge_wall_mm"], f"{prefix}.thresholds.min_inter_sleeve_bridge_wall_mm"
    )
    max_span_thr = _req_float(
        raw_thr["max_cantilever_wing_span_mm"], f"{prefix}.thresholds.max_cantilever_wing_span_mm"
    )
    max_defl_thr = _req_float(
        raw_thr["max_wing_deflection_mm"], f"{prefix}.thresholds.max_wing_deflection_mm"
    )
    max_apex_thr = _req_float(
        raw_thr["max_induced_apical_error_mm"], f"{prefix}.thresholds.max_induced_apical_error_mm"
    )
    max_sr_thr = _req_float(
        raw_thr["max_wing_bending_stress_ratio"], f"{prefix}.thresholds.max_wing_bending_stress_ratio"
    )
    min_teeth_thr = _req_int(
        raw_thr["min_supporting_teeth_for_free_end"], f"{prefix}.thresholds.min_supporting_teeth_for_free_end"
    )
    if (
        not (0.0 < min_wall_thr <= _MAX_GEOM_SIZE_MM)
        or not (0.0 < max_span_thr <= _MAX_GEOM_SIZE_MM)
        or not (0.0 < max_defl_thr <= _MAX_GEOM_SIZE_MM)
        or not (0.0 < max_apex_thr <= _MAX_GEOM_SIZE_MM)
        or not (0.0 < max_sr_thr <= _MAX_STRESS_RATIO_THR)
        or not (0 <= min_teeth_thr <= _MAX_SUPPORT_TEETH)
    ):
        raise GuideBridgeStrengthStepError(f"{prefix}.thresholds: OUT_OF_RANGE")
    thr_clean: Dict[str, Any] = {
        "min_inter_sleeve_bridge_wall_mm": min_wall_thr,
        "max_cantilever_wing_span_mm": max_span_thr,
        "max_wing_deflection_mm": max_defl_thr,
        "max_induced_apical_error_mm": max_apex_thr,
        "max_wing_bending_stress_ratio": max_sr_thr,
        "min_supporting_teeth_for_free_end": min_teeth_thr,
    }

    case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")

    # Validate housings directly from __dict__ with NFC/NFD/NFKC dup rejection
    raw_housings = raw_qc["housings"]
    if type(raw_housings) is not tuple or len(raw_housings) < 1 or len(raw_housings) > _MAX_HOUSINGS:
        raise GuideBridgeStrengthStepError(f"{prefix}.housings: INVALID_TUPLE_OR_COUNT")
    housings_clean: List[Dict[str, Any]] = []
    seen_site_keys: Set[str] = set()
    for h_idx, h in enumerate(raw_housings):
        try:
            hd = _VALIDATE_STRICT_DC(
                h,
                _HOUSING_FIELDS,
                label=f"{prefix}.housings[{h_idx}]",
                expected_type=_HOUSING_CLS,
            )
        except PhiF06GuardError as exc:
            raise GuideBridgeStrengthStepError(str(exc)) from None
        sid = _guard_id(hd["site_id"], f"{prefix}.housings[{h_idx}].site_id")
        skey = _canon_key(sid)
        if skey in seen_site_keys:
            raise GuideBridgeStrengthStepError(f"{prefix}.housings: DUPLICATE_SITE_ID")
        seen_site_keys.add(skey)
        ctr = _req_vec3(hd["center_lps"], f"{prefix}.housings[{h_idx}].center_lps", max_abs=_MAX_COORD_MM)
        ax = _req_vec3(hd["axis_lps"], f"{prefix}.housings[{h_idx}].axis_lps", max_abs=None)
        u_ax = _safe_unit3(ax, f"{prefix}.housings[{h_idx}].axis_lps")
        rad = _req_float(hd["outer_housing_radius_mm"], f"{prefix}.housings[{h_idx}].outer_housing_radius_mm")
        hgt = _req_float(hd["sleeve_height_mm"], f"{prefix}.housings[{h_idx}].sleeve_height_mm")
        reach = _req_float(hd["drill_reach_to_apex_mm"], f"{prefix}.housings[{h_idx}].drill_reach_to_apex_mm")
        if (
            not (0.0 < rad <= _MAX_GEOM_SIZE_MM)
            or not (0.0 < hgt <= _MAX_GEOM_SIZE_MM)
            or not (0.0 < reach <= _MAX_GEOM_SIZE_MM)
        ):
            raise GuideBridgeStrengthStepError(f"{prefix}.housings[{h_idx}]: OUT_OF_RANGE")
        housings_clean.append(
            {
                "site_id": sid,
                "center_lps": ctr,
                "axis_lps": ax,
                "axis_unit_lps": u_ax,
                "outer_housing_radius_mm": rad,
                "sleeve_height_mm": hgt,
                "drill_reach_to_apex_mm": reach,
            }
        )

    # Validate wings directly from __dict__ with NFC/NFD/NFKC dup rejection
    raw_wings = raw_qc["wings"]
    if type(raw_wings) is not tuple or len(raw_wings) > _MAX_WINGS:
        raise GuideBridgeStrengthStepError(f"{prefix}.wings: INVALID_TUPLE_OR_COUNT")
    if len(housings_clean) < 2 and len(raw_wings) == 0:
        raise GuideBridgeStrengthStepError(f"{prefix}: NO_BRIDGE_PAIRS_OR_WINGS_TO_EVALUATE")
    wings_clean: List[Dict[str, Any]] = []
    seen_wing_keys: Set[str] = set()
    for w_idx, w in enumerate(raw_wings):
        try:
            wd = _VALIDATE_STRICT_DC(
                w,
                _WING_FIELDS,
                label=f"{prefix}.wings[{w_idx}]",
                expected_type=_WING_CLS,
            )
        except PhiF06GuardError as exc:
            raise GuideBridgeStrengthStepError(str(exc)) from None
        wid = _guard_id(wd["wing_id"], f"{prefix}.wings[{w_idx}].wing_id")
        wkey = _canon_key(wid)
        if wkey in seen_wing_keys:
            raise GuideBridgeStrengthStepError(f"{prefix}.wings: DUPLICATE_WING_ID")
        seen_wing_keys.add(wkey)
        anc = _req_vec3(wd["anchor_fulcrum_lps"], f"{prefix}.wings[{w_idx}].anchor_fulcrum_lps", max_abs=_MAX_COORD_MM)
        lod = _req_vec3(wd["loaded_sleeve_lps"], f"{prefix}.wings[{w_idx}].loaded_sleeve_lps", max_abs=_MAX_COORD_MM)
        span_chk = _HYPOT(lod[0] - anc[0], lod[1] - anc[1], lod[2] - anc[2])
        if not _ISFINITE(span_chk) or span_chk <= _MIN_WING_SPAN_MM:
            raise GuideBridgeStrengthStepError(f"{prefix}.wings[{w_idx}]: DEGENERATE_SPAN")
        width = _req_float(wd["wing_width_mm"], f"{prefix}.wings[{w_idx}].wing_width_mm")
        thick = _req_float(wd["wing_thickness_mm"], f"{prefix}.wings[{w_idx}].wing_thickness_mm")
        load = _req_float(wd["axial_drill_load_n"], f"{prefix}.wings[{w_idx}].axial_drill_load_n")
        teeth = _req_int(wd["supporting_tooth_count"], f"{prefix}.wings[{w_idx}].supporting_tooth_count")
        stop = _req_bool(wd["has_mucosa_stop_or_pin"], f"{prefix}.wings[{w_idx}].has_mucosa_stop_or_pin")
        if (
            not (0.0 < width <= _MAX_GEOM_SIZE_MM)
            or not (0.0 < thick <= _MAX_GEOM_SIZE_MM)
            or not (0.0 < load <= _MAX_LOAD_N)
            or not (0 <= teeth <= _MAX_SUPPORT_TEETH)
        ):
            raise GuideBridgeStrengthStepError(f"{prefix}.wings[{w_idx}]: OUT_OF_RANGE")
        wings_clean.append(
            {
                "wing_id": wid,
                "anchor_fulcrum_lps": anc,
                "loaded_sleeve_lps": lod,
                "wing_width_mm": width,
                "wing_thickness_mm": thick,
                "axial_drill_load_n": load,
                "supporting_tooth_count": teeth,
                "has_mucosa_stop_or_pin": stop,
            }
        )

    # Validate closed failure reasons & governance markers
    try:
        reasons = _VALIDATE_CLOSED_REASONS(
            raw_qc["failure_reasons"],
            _REASON_SET,
            field_name=f"{prefix}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise GuideBridgeStrengthStepError(f"{prefix}.status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], f"{prefix}.passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise GuideBridgeStrengthStepError(f"{prefix}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise GuideBridgeStrengthStepError(f"{prefix}.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise GuideBridgeStrengthStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise GuideBridgeStrengthStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise GuideBridgeStrengthStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")
    if raw_qc["phi_free"] is not True:
        raise GuideBridgeStrengthStepError(f"{prefix}.phi_free: MUST_BE_TRUE")
    if raw_qc["mechanical_test_verified"] is not False:
        raise GuideBridgeStrengthStepError(f"{prefix}.mechanical_test_verified: MUST_BE_FALSE")

    # Defense-in-depth class-level validate call
    try:
        _QC_CLS.validate(qc_obj)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise GuideBridgeStrengthStepError(f"{prefix}: CLASS_VALIDATE_FAILED") from None

    # Full independent analytical recomputation (immune to validate/core monkeypatching!)
    exp = _independent_recompute(resin_clean, housings_clean, wings_clean, thr_clean)

    n_housings = _req_int(raw_qc["n_housings"], f"{prefix}.n_housings")
    n_pairs = _req_int(raw_qc["n_housing_pairs"], f"{prefix}.n_housing_pairs")
    n_wings = _req_int(raw_qc["n_wings"], f"{prefix}.n_wings")
    max_reach = _req_float(raw_qc["max_drill_reach_mm"], f"{prefix}.max_drill_reach_mm")
    if n_housings != exp["n_housings"] or n_pairs != exp["n_housing_pairs"] or n_wings != exp["n_wings"]:
        raise GuideBridgeStrengthStepError(f"{prefix}: COUNTS_MISMATCH_RECOMPUTED")
    if not _fmatch(max_reach, exp["max_drill_reach_mm"]):
        raise GuideBridgeStrengthStepError(f"{prefix}.max_drill_reach_mm: MISMATCH_RECOMPUTED")

    metrics_out: Dict[str, Any] = {"max_drill_reach_mm": max_reach}
    for mkey in (
        "min_inter_sleeve_bridge_wall_mm",
        "max_cantilever_wing_span_mm",
        "max_wing_deflection_mm",
        "max_induced_apical_error_mm",
        "max_wing_bending_stress_ratio",
    ):
        av = raw_qc[mkey]
        ev = exp[mkey]
        if ev is None:
            if av is not None:
                raise GuideBridgeStrengthStepError(f"{prefix}.{mkey}: MUST_BE_NONE")
            metrics_out[mkey] = None
        else:
            af = _req_float(av, f"{prefix}.{mkey}")
            if not _fmatch(af, ev):
                raise GuideBridgeStrengthStepError(f"{prefix}.{mkey}: MISMATCH_RECOMPUTED")
            metrics_out[mkey] = af

    av_teeth = raw_qc["min_wing_supporting_teeth"]
    ev_teeth = exp["min_wing_supporting_teeth"]
    if ev_teeth is None:
        if av_teeth is not None:
            raise GuideBridgeStrengthStepError(f"{prefix}.min_wing_supporting_teeth: MUST_BE_NONE")
        metrics_out["min_wing_supporting_teeth"] = None
    else:
        ai_teeth = _req_int(av_teeth, f"{prefix}.min_wing_supporting_teeth")
        if ai_teeth != ev_teeth:
            raise GuideBridgeStrengthStepError(f"{prefix}.min_wing_supporting_teeth: MISMATCH_RECOMPUTED")
        metrics_out["min_wing_supporting_teeth"] = ai_teeth

    # Verify per_pair rows strictly
    raw_per_pair = raw_qc["per_pair"]
    if type(raw_per_pair) is not tuple or len(raw_per_pair) != len(exp["per_pair"]):
        raise GuideBridgeStrengthStepError(f"{prefix}.per_pair: LENGTH_MISMATCH")
    per_pair_out: List[Dict[str, Any]] = []
    for p_idx, (ap, ep) in enumerate(zip(raw_per_pair, exp["per_pair"])):
        try:
            ad = _VALIDATE_STRICT_DC(
                ap,
                _PAIR_MEAS_FIELDS,
                label=f"{prefix}.per_pair[{p_idx}]",
                expected_type=_PAIR_MEAS_CLS,
            )
        except PhiF06GuardError as exc:
            raise GuideBridgeStrengthStepError(str(exc)) from None
        sa = _guard_id(ad["site_id_a"], f"{prefix}.per_pair[{p_idx}].site_id_a")
        sb = _guard_id(ad["site_id_b"], f"{prefix}.per_pair[{p_idx}].site_id_b")
        ov = _req_bool(ad["housings_overlapping"], f"{prefix}.per_pair[{p_idx}].housings_overlapping")
        ok_p = _req_bool(ad["passed_bridge_wall"], f"{prefix}.per_pair[{p_idx}].passed_bridge_wall")
        if sa != ep["site_id_a"] or sb != ep["site_id_b"] or ov is not ep["housings_overlapping"] or ok_p is not ep["passed_bridge_wall"]:
            raise GuideBridgeStrengthStepError(f"{prefix}.per_pair[{p_idx}]: MISMATCH_RECOMPUTED")
        row_p: Dict[str, Any] = {
            "site_id_a": sa,
            "site_id_b": sb,
            "housings_overlapping": ov,
            "passed_bridge_wall": ok_p,
        }
        for fk in ("center_distance_mm", "inter_axis_angle_deg", "bridge_wall_clearance_mm"):
            af = _req_float(ad[fk], f"{prefix}.per_pair[{p_idx}].{fk}")
            if not _fmatch(af, ep[fk]):
                raise GuideBridgeStrengthStepError(f"{prefix}.per_pair[{p_idx}].{fk}: MISMATCH_RECOMPUTED")
            row_p[fk] = af
        per_pair_out.append(row_p)

    # Verify per_wing rows strictly
    raw_per_wing = raw_qc["per_wing"]
    if type(raw_per_wing) is not tuple or len(raw_per_wing) != len(exp["per_wing"]):
        raise GuideBridgeStrengthStepError(f"{prefix}.per_wing: LENGTH_MISMATCH")
    per_wing_out: List[Dict[str, Any]] = []
    for w_idx, (aw, ew) in enumerate(zip(raw_per_wing, exp["per_wing"])):
        try:
            ad = _VALIDATE_STRICT_DC(
                aw,
                _WING_MEAS_FIELDS,
                label=f"{prefix}.per_wing[{w_idx}]",
                expected_type=_WING_MEAS_CLS,
            )
        except PhiF06GuardError as exc:
            raise GuideBridgeStrengthStepError(str(exc)) from None
        wid = _guard_id(ad["wing_id"], f"{prefix}.per_wing[{w_idx}].wing_id")
        tc = _req_int(ad["supporting_tooth_count"], f"{prefix}.per_wing[{w_idx}].supporting_tooth_count")
        hs = _req_bool(ad["has_mucosa_stop_or_pin"], f"{prefix}.per_wing[{w_idx}].has_mucosa_stop_or_pin")
        sa_ok = _req_bool(ad["support_adequate"], f"{prefix}.per_wing[{w_idx}].support_adequate")
        pw_ok = _req_bool(ad["passed_wing"], f"{prefix}.per_wing[{w_idx}].passed_wing")
        if (
            wid != ew["wing_id"]
            or tc != ew["supporting_tooth_count"]
            or hs is not ew["has_mucosa_stop_or_pin"]
            or sa_ok is not ew["support_adequate"]
            or pw_ok is not ew["passed_wing"]
        ):
            raise GuideBridgeStrengthStepError(f"{prefix}.per_wing[{w_idx}]: MISMATCH_RECOMPUTED")
        row_w: Dict[str, Any] = {
            "wing_id": wid,
            "supporting_tooth_count": tc,
            "has_mucosa_stop_or_pin": hs,
            "support_adequate": sa_ok,
            "passed_wing": pw_ok,
        }
        for fk in (
            "cantilever_span_mm",
            "moment_of_inertia_mm4",
            "section_modulus_mm3",
            "tip_deflection_mm",
            "bending_slope_rad",
            "bending_slope_deg",
            "max_drill_reach_mm",
            "induced_apical_error_mm",
            "bending_stress_mpa",
            "bending_stress_ratio",
        ):
            af = _req_float(ad[fk], f"{prefix}.per_wing[{w_idx}].{fk}")
            if not _fmatch(af, ew[fk]):
                raise GuideBridgeStrengthStepError(f"{prefix}.per_wing[{w_idx}].{fk}: MISMATCH_RECOMPUTED")
            row_w[fk] = af
        per_wing_out.append(row_w)

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise GuideBridgeStrengthStepError(f"{prefix}: VERDICT_MISMATCH_RECOMPUTED")

    case_row: Dict[str, Any] = {
        "case_id": case_id,
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "n_housings": n_housings,
        "n_housing_pairs": n_pairs,
        "n_wings": n_wings,
        "resin": resin_clean,
        "thresholds": thr_clean,
        "metrics": metrics_out,
        "per_pair": per_pair_out,
        "per_wing": per_wing_out,
    }
    return case_row, reasons


def guide_bridge_strength_diagnostics(
    qc_results: Sequence[Any],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, PHI-free,
    ``allow_nan=False`` JSON diagnostics summary for one or more
    :class:`ivn.guide_bridge_strength_qc.GuideBridgeStrengthQC` results.

    - Re-verifies every dataclass ``__dict__``, exact runtime type, closed failure
      reason, NFC/NFD/NFKC unique identifiers, and full analytical cylinder +
      Euler-Bernoulli beam mechanics independently.
    - Module-load bindings protect fail-closed safety invariants against
      post-import monkeypatching (forging ``PASS`` or admitting ``NaN``/``Inf``/PHI);
      shared ``ivn.phi_f06_guard.validate_clean_nested_payload`` still consults
      ``math.isfinite`` at call time, so patching ``math.isfinite`` to ``False``
      fails closed on payload serialization (availability only).
    - Always sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
      ``requires_doctor_confirmation=True``, ``phi_free=True``, and
      ``mechanical_test_verified=False``.
    - NEVER mutates ``review_graph``.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")
    rg_info = _inspect_review_graph_readonly(review_graph)

    if type(qc_results) not in (list, tuple):
        raise GuideBridgeStrengthStepError("qc_results: MUST_BE_EXACT_LIST_OR_TUPLE")
    if len(qc_results) < 1 or len(qc_results) > _MAX_CASES:
        raise GuideBridgeStrengthStepError("qc_results: INVALID_COUNT")

    case_rows: List[Dict[str, Any]] = []
    seen_case_keys: Set[str] = set()
    union_reasons: Set[str] = set()
    n_passed = 0
    n_failed = 0

    overall_min_wall: Optional[float] = None
    overall_max_span: Optional[float] = None
    overall_max_defl: Optional[float] = None
    overall_max_apex: Optional[float] = None
    overall_max_sr: Optional[float] = None

    for idx, qc in enumerate(qc_results):
        row, reasons = _verify_and_serialize_case(qc, idx)
        ckey = _canon_key(row["case_id"])
        if ckey in seen_case_keys:
            raise GuideBridgeStrengthStepError(f"qc_results[{idx}]: DUPLICATE_CASE_ID")
        seen_case_keys.add(ckey)
        case_rows.append(row)

        if row["passed"]:
            n_passed += 1
        else:
            n_failed += 1
        union_reasons.update(reasons)

        m = row["metrics"]
        mw = m["min_inter_sleeve_bridge_wall_mm"]
        if mw is not None and (overall_min_wall is None or mw < overall_min_wall):
            overall_min_wall = mw
        ms = m["max_cantilever_wing_span_mm"]
        if ms is not None and (overall_max_span is None or ms > overall_max_span):
            overall_max_span = ms
        md = m["max_wing_deflection_mm"]
        if md is not None and (overall_max_defl is None or md > overall_max_defl):
            overall_max_defl = md
        ma = m["max_induced_apical_error_mm"]
        if ma is not None and (overall_max_apex is None or ma > overall_max_apex):
            overall_max_apex = ma
        msr = m["max_wing_bending_stress_ratio"]
        if msr is not None and (overall_max_sr is None or msr > overall_max_sr):
            overall_max_sr = msr

    overall_reasons = [r for r in _REASON_ORDER if r in union_reasons]
    overall_passed = n_failed == 0
    overall_status = "PASS" if overall_passed else "FAIL"

    payload: Dict[str, Any] = {
        "diagnostics_kind": "guide_bridge_strength_and_cantilever_wing_qc",
        "case_tag": clean_case_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": overall_status,
        "overall_status": overall_status,
        "passed": overall_passed,
        "failure_reasons": overall_reasons,
        "n_cases": len(case_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "min_inter_sleeve_bridge_wall_mm_overall": overall_min_wall,
        "max_cantilever_wing_span_mm_overall": overall_max_span,
        "max_wing_deflection_mm_overall": overall_max_defl,
        "max_induced_apical_error_mm_overall": overall_max_apex,
        "max_wing_bending_stress_ratio_overall": overall_max_sr,
        "cases": case_rows,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "mechanical_test_verified": False,
        "not_for_clinical_use": True,
        "review_graph": rg_info,
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(
            payload,
            max_nodes=_MAX_DIAG_PAYLOAD_NODES,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthStepError(str(exc)) from None

    try:
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise GuideBridgeStrengthStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
