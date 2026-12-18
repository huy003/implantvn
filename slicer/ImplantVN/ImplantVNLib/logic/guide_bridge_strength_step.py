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


# =============================================================================
# Wave 27 Slice 7 (#220 ADAPTER-GUIDE-BRIDGE-STRENGTH-QC):
# Hardened zero-echo preset loader, GuidePipelineResult chairside adapter,
# stepped-lip / stepped-seat / drill-stop safeguards & Vietnamese formatter.
# =============================================================================

from collections.abc import Mapping as _a220_Mapping
from dataclasses import FrozenInstanceError as _a220_FrozenInstanceError
import os as _a220_os_mod
from pathlib import Path as _a220_Path
import stat as _a220_stat_mod
import sys as _a220_sys_mod
from typing import Union as _a220_Union

from ivn.guide_bridge_strength_qc import (
    evaluate_guide_bridge_strength_qc as _a220_EVAL_BRIDGE_QC,
)

_a220_JSON_LOADS = _json_mod.loads
_a220_JSON_DECODE_ERROR = _json_mod.JSONDecodeError
_a220_COPYSIGN = _math_mod.copysign
_a220_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a220_DIAGNOSTICS_FN = guide_bridge_strength_diagnostics
_a220_INSPECT_RG_FN = _inspect_review_graph_readonly
_a220_NP_BOOL = _np_mod.bool_
_a220_NP_NDARRAY = _np_mod.ndarray

DEFAULT_GUIDE_BRIDGE_STRENGTH_QC_PRESET: _a220_Path = (
    _a220_Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "guide_bridge_strength_qc_ivn.json"
)

_a220_MAX_PRESET_BYTES: int = 65536
_a220_MAX_DISCLAIMER_CHARS: int = 1024
_a220_MAX_IMPLANT_LENGTH_MM: float = 60.0
_a220_SEAT_MATCH_TOL_MM: float = 1.0e-6
_a220_ENDPOINT_BASE_TOL_MM: float = 1.0e-5
_a220_ENDPOINT_REL_TOL: float = 1.0e-6

_a220_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a220_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a220_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "assumed_resin_code",
        "assumed_flexural_modulus_mpa",
        "assumed_flexural_strength_mpa",
        "assumed_implant_length_mm",
    }
)
_a220_SLEEVE_PLACEMENT_KEYS: FrozenSet[str] = frozenset(
    {
        "sleeve",
        "axis_lps",
        "platform_lps",
        "bottom_center_lps",
        "top_center_lps",
        "reference_point_lps",
    }
)
_a220_SLEEVE_SPEC_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "inner_diameter_mm",
        "outer_diameter_mm",
        "height_mm",
        "offset_mm",
        "lip",
    }
)
_a220_LIP_SPEC_DICT_KEYS: FrozenSet[str] = frozenset({"diameter_mm", "height_mm"})
_a220_SEAT_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "seat_diameter_mm",
        "channel_diameter_mm",
        "opening_side",
        "shoulder_from_bottom_mm",
    }
)
_a220_ALLOWED_OPENING_SIDES: FrozenSet[str] = frozenset({"coronal", "apical"})
_a220_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_a220_ALLOWED_INT_TYPE_NAMES: FrozenSet[str] = frozenset(
    {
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
_a220_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})

_a220_REASON_DRILL_STOP: str = "DRILL_STOP_HOUSING_NOT_MODELED"
_a220_REASON_SINGLE_SLEEVE: str = "SINGLE_SLEEVE_NO_INTER_SLEEVE_BRIDGE"
_a220_REASON_RESIN_UNVERIFIED: str = "RESIN_MECHANICS_UNVERIFIED"
_a220_REASON_DRILL_REACH_ASSUMED: str = "DRILL_REACH_TO_APEX_ASSUMED"
_a220_REASON_WINGS_UNSURVEYED: str = "CANTILEVER_WINGS_UNSURVEYED"
_a220_REASON_LIP_AMBIGUOUS: str = "STEPPED_LIP_HOUSING_CLEARANCE_AMBIGUOUS"
_a220_REASON_STEPPED_SEAT: str = "STEPPED_SEAT_CAVITY_NOT_MODELED"

_a220_ALLOWED_ADAPTER_REASONS: FrozenSet[str] = frozenset(
    {
        _a220_REASON_DRILL_STOP,
        _a220_REASON_SINGLE_SLEEVE,
        _a220_REASON_RESIN_UNVERIFIED,
        _a220_REASON_DRILL_REACH_ASSUMED,
        _a220_REASON_WINGS_UNSURVEYED,
        _a220_REASON_LIP_AMBIGUOUS,
        _a220_REASON_STEPPED_SEAT,
    }
)

_a220_TITLE_PREFIX: str = "QC cầu nối nhựa giữa ống dẫn và cánh vươn tự do của máng hướng dẫn"
_a220_UNKNOWN_BRIDGE_QC_STATUS: str = (
    f"{_a220_TITLE_PREFIX}: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận"
)

__all__.extend(
    [
        "DEFAULT_GUIDE_BRIDGE_STRENGTH_QC_PRESET",
        "GuideBridgeStrengthQCPreset",
        "load_guide_bridge_strength_qc_preset",
        "evaluate_guide_result_bridge_strength_qc",
        "format_guide_bridge_strength_qc_status",
    ]
)


class GuideBridgeStrengthQCPreset:
    """Validated immutable chairside preset for surgical guide bridge strength & cantilever wing QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "assumed_resin_code",
        "assumed_flexural_modulus_mpa",
        "assumed_flexural_strength_mpa",
        "assumed_implant_length_mm",
        "disclaimer_vi",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("GuideBridgeStrengthQCPreset cannot be subclassed")

    def __init__(
        self,
        schema_version: int,
        preset_id: str,
        preset_source: str,
        thresholds: _THR_CLS,
        assumed_resin_code: str,
        assumed_flexural_modulus_mpa: float,
        assumed_flexural_strength_mpa: float,
        assumed_implant_length_mm: float,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        if type(self) is not GuideBridgeStrengthQCPreset:
            raise TypeError("GuideBridgeStrengthQCPreset cannot be subclassed")
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "assumed_resin_code", assumed_resin_code)
        object.__setattr__(self, "assumed_flexural_modulus_mpa", assumed_flexural_modulus_mpa)
        object.__setattr__(self, "assumed_flexural_strength_mpa", assumed_flexural_strength_mpa)
        object.__setattr__(self, "assumed_implant_length_mm", assumed_implant_length_mm)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise _a220_FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise _a220_FrozenInstanceError(f"cannot delete field {name!r}")

    def _as_tuple(self) -> Tuple[Any, ...]:
        return tuple(getattr(self, slot) for slot in self.__slots__)

    def __eq__(self, other: object) -> bool:
        if type(other) is not GuideBridgeStrengthQCPreset:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(f"{slot}={getattr(self, slot)!r}" for slot in self.__slots__)
        return f"{self.__class__.__name__}({parts})"


def _a220_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a220_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a220_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a220_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a220_plain_dict(value: Any) -> bool:
    return type(value) is dict and all(type(k) is str for k in value)


def _a220_has_forbidden_display_chars(text: str) -> bool:
    return ("/" in text) or ("\\" in text) or ("\u00b5" in text) or ("\u03bc" in text)


def _a220_reject_non_finite_preset_constant(_token: str) -> Any:
    raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a220_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a220_preset_exact_float(
    value: object,
    *,
    min_value: float,
    min_inclusive: bool,
    max_value: float,
    max_inclusive: bool,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: NUMERIC_OVERFLOW") from None
    if not _ISFINITE(fv):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a220_COPYSIGN(1.0, fv) < 0.0:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: NEGATIVE_ZERO_REJECTED")
    if min_inclusive:
        if fv < min_value:
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if fv <= min_value:
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: PARAMETER_OUT_OF_RANGE")
    if max_inclusive:
        if fv > max_value:
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if fv >= max_value:
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: PARAMETER_OUT_OF_RANGE")
    return _clean_zero(fv)


def _a220_preset_exact_int(value: object, *, min_value: int, max_value: int) -> int:
    if type(value) is not int:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_INT_PARAMETER")
    if value < min_value or value > max_value:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: PARAMETER_OUT_OF_RANGE")
    return value


def _a220_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a220_MAX_DISCLAIMER_CHARS or _a220_has_forbidden_display_chars(value):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_DISCLAIMER")
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a220_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a220_PHI_F06_GUARD_ERROR:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_DISCLAIMER") from None


def _a220_is_macos_root_alias(path: _a220_Path) -> bool:
    return (
        _a220_sys_mod.platform == "darwin"
        and path.is_absolute()
        and str(path) in ("/var", "/tmp", "/etc")
    )


def _a220_assert_not_symlink_or_junction(cur: _a220_Path) -> None:
    if _a220_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a220_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a220_os_mod.lstat(cur)
    except GuideBridgeStrengthStepError:
        raise
    except OSError:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a220_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a220_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: SYMLINK_PATH_REJECTED")


def _a220_assert_no_symlink_chain(path: _a220_Path) -> None:
    """Reject symlinks or junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a220_Path] = None
        for part in path.parts:
            cur = _a220_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a220_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a220_Path.cwd() / path
        except OSError:
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a220_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a220_assert_not_symlink_or_junction(cur_abs)


def _a220_read_regular_preset_text(path: _a220_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a220_assert_no_symlink_chain(path)
    try:
        lst = _a220_os_mod.lstat(path)
    except OSError:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a220_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a220_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a220_stat_mod.S_ISREG(lst.st_mode)
    ):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a220_MAX_PRESET_BYTES:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a220_os_mod.lstat(resolved)
    except OSError:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a220_stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a220_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a220_stat_mod.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a220_MAX_PRESET_BYTES:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a220_os_mod.O_RDONLY | getattr(_a220_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _a220_os_mod.open(_a220_os_mod.fspath(path), flags)
    except OSError:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a220_os_mod.fstat(fd)
        if (
            not _a220_stat_mod.S_ISREG(fst.st_mode)
            or fst.st_size > _a220_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a220_os_mod.read(fd, _a220_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a220_MAX_PRESET_BYTES:
                raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except GuideBridgeStrengthStepError:
        raise
    except OSError:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a220_os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_UTF8") from None


def load_guide_bridge_strength_qc_preset(
    preset_path: Optional[_a220_Union[_a220_Path, str, _a220_os_mod.PathLike]] = None,
) -> GuideBridgeStrengthQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/guide_bridge_strength_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_GUIDE_BRIDGE_STRENGTH_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: EMPTY_PRESET_PATH")
        path = _a220_Path(preset_path)
    elif isinstance(preset_path, _a220_os_mod.PathLike):
        try:
            raw_fspath = _a220_os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: EMPTY_PRESET_PATH")
        path = _a220_Path(raw_fspath)
    else:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_PRESET_PATH")

    text = _a220_read_regular_preset_text(path)
    try:
        raw = _a220_JSON_LOADS(
            text,
            parse_constant=_a220_reject_non_finite_preset_constant,
            object_pairs_hook=_a220_reject_duplicate_preset_keys,
        )
    except GuideBridgeStrengthStepError:
        raise
    except (_a220_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a220_PRESET_TOP_KEYS:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a220_is_valid_preset_token(preset_id):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _VALIDATE_CLEAN_ID(
            preset_id,
            field_name="preset_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a220_PHI_F06_GUARD_ERROR:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a220_ALLOWED_PRESET_SOURCES:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a220_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a220_PRESET_ASSUMPTIONS_KEYS:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    assumed_resin_code = assumptions["assumed_resin_code"]
    if not _a220_is_valid_preset_token(assumed_resin_code):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_ASSUMED_RESIN_CODE")
    try:
        assumed_resin_code = _VALIDATE_CLEAN_ID(
            assumed_resin_code,
            field_name="assumed_resin_code",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a220_PHI_F06_GUARD_ERROR:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_ASSUMED_RESIN_CODE") from None

    assumed_modulus_mpa = _a220_preset_exact_float(
        assumptions["assumed_flexural_modulus_mpa"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_MODULUS_MPA,
        max_inclusive=True,
    )
    assumed_strength_mpa = _a220_preset_exact_float(
        assumptions["assumed_flexural_strength_mpa"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_STRENGTH_MPA,
        max_inclusive=True,
    )
    assumed_implant_length_mm = _a220_preset_exact_float(
        assumptions["assumed_implant_length_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_a220_MAX_IMPLANT_LENGTH_MM,
        max_inclusive=True,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_PARAMETERS_SECTION")

    min_wall_mm = _a220_preset_exact_float(
        params["min_inter_sleeve_bridge_wall_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_GEOM_SIZE_MM,
        max_inclusive=True,
    )
    max_span_mm = _a220_preset_exact_float(
        params["max_cantilever_wing_span_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_GEOM_SIZE_MM,
        max_inclusive=True,
    )
    max_defl_mm = _a220_preset_exact_float(
        params["max_wing_deflection_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_GEOM_SIZE_MM,
        max_inclusive=True,
    )
    max_apex_mm = _a220_preset_exact_float(
        params["max_induced_apical_error_mm"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_GEOM_SIZE_MM,
        max_inclusive=True,
    )
    max_sr = _a220_preset_exact_float(
        params["max_wing_bending_stress_ratio"],
        min_value=0.0,
        min_inclusive=False,
        max_value=_MAX_STRESS_RATIO_THR,
        max_inclusive=True,
    )
    min_teeth = _a220_preset_exact_int(
        params["min_supporting_teeth_for_free_end"],
        min_value=0,
        max_value=_MAX_SUPPORT_TEETH,
    )

    try:
        _RESIN_CLS(
            resin_code=assumed_resin_code,
            flexural_modulus_mpa=assumed_modulus_mpa,
            flexural_strength_mpa=assumed_strength_mpa,
        )
        thresholds = _THR_CLS(
            min_inter_sleeve_bridge_wall_mm=min_wall_mm,
            max_cantilever_wing_span_mm=max_span_mm,
            max_wing_deflection_mm=max_defl_mm,
            max_induced_apical_error_mm=max_apex_mm,
            max_wing_bending_stress_ratio=max_sr,
            min_supporting_teeth_for_free_end=min_teeth,
        )
    except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc_preset: INVALID_THRESHOLDS") from None

    return GuideBridgeStrengthQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_resin_code=assumed_resin_code,
        assumed_flexural_modulus_mpa=assumed_modulus_mpa,
        assumed_flexural_strength_mpa=assumed_strength_mpa,
        assumed_implant_length_mm=assumed_implant_length_mm,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a220_coerce_adapter_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype is _a220_NP_BOOL or vtype.__name__ == "bool_":
        raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a220_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _ISFINITE(fv):
        raise GuideBridgeStrengthStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _a220_coerce_adapter_int(value: object, code_prefix: str) -> int:
    """Accept exact Python int or concrete NumPy integer scalar (reject bool/float/subclasses)."""
    vtype = type(value)
    if vtype is bool or vtype is _a220_NP_BOOL or vtype.__name__ == "bool_":
        raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_INT_TYPE")
    if vtype is int:
        return value  # type: ignore[return-value]
    if vtype.__module__.startswith("numpy") and vtype.__name__ in _a220_ALLOWED_INT_TYPE_NAMES:
        try:
            return int(value)  # type: ignore[arg-type]
        except (OverflowError, TypeError, ValueError):
            raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_INT_VALUE") from None
    raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_INT_TYPE")


def _a220_coerce_adapter_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce exact tuple, list, or 1D non-bool ndarray of length 3 into plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif (
        vtype is _a220_NP_NDARRAY
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
        and callable(getattr(value, "tolist", None))
    ):
        dtype = getattr(value, "dtype", None)
        if dtype == _a220_NP_BOOL or str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a220_coerce_adapter_float(raw_seq[0], code_prefix),
        _a220_coerce_adapter_float(raw_seq[1], code_prefix),
        _a220_coerce_adapter_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise GuideBridgeStrengthStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a220_validate_clean_resin_code(value: object, code_prefix: str) -> str:
    if type(value) is not str or not value or len(value) > 128 or _a220_has_forbidden_display_chars(value):
        raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_RESIN_SPEC")
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name="resin_code",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a220_PHI_F06_GUARD_ERROR:
        raise GuideBridgeStrengthStepError(f"{code_prefix}: INVALID_RESIN_SPEC") from None


def _a220_resolve_verified_resin(verified_resin: Any) -> _RESIN_CLS:
    if type(verified_resin) is _RESIN_CLS:
        try:
            raw_r = _VALIDATE_STRICT_DC(
                verified_resin,
                _RESIN_FIELDS,
                label="verified_resin",
                expected_type=_RESIN_CLS,
            )
            _RESIN_CLS.validate(verified_resin)
        except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideBridgeStrengthStepError("verified_resin: INVALID_RESIN_SPEC") from None
        clean_code = _a220_validate_clean_resin_code(raw_r["resin_code"], "verified_resin")
        e_mpa = _a220_coerce_adapter_float(raw_r["flexural_modulus_mpa"], "verified_resin")
        sig_mpa = _a220_coerce_adapter_float(raw_r["flexural_strength_mpa"], "verified_resin")
        try:
            return _RESIN_CLS(
                resin_code=clean_code,
                flexural_modulus_mpa=e_mpa,
                flexural_strength_mpa=sig_mpa,
            )
        except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideBridgeStrengthStepError("verified_resin: INVALID_RESIN_SPEC") from None

    if _a220_plain_dict(verified_resin) and set(verified_resin.keys()) == _RESIN_FIELDS:
        clean_code = _a220_validate_clean_resin_code(verified_resin["resin_code"], "verified_resin")
        e_mpa = _a220_coerce_adapter_float(verified_resin["flexural_modulus_mpa"], "verified_resin")
        sig_mpa = _a220_coerce_adapter_float(verified_resin["flexural_strength_mpa"], "verified_resin")
        try:
            return _RESIN_CLS(
                resin_code=clean_code,
                flexural_modulus_mpa=e_mpa,
                flexural_strength_mpa=sig_mpa,
            )
        except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideBridgeStrengthStepError("verified_resin: INVALID_RESIN_SPEC") from None

    raise GuideBridgeStrengthStepError("verified_resin: INVALID_RESIN_SPEC")


def _a220_resolve_cantilever_wings(cantilever_wings: Any) -> Tuple[bool, Tuple[_WING_CLS, ...]]:
    if cantilever_wings is None:
        return False, ()
    if type(cantilever_wings) not in (list, tuple):
        raise GuideBridgeStrengthStepError("cantilever_wings: MUST_BE_EXACT_LIST_OR_TUPLE")
    if len(cantilever_wings) > _MAX_WINGS:
        raise GuideBridgeStrengthStepError("cantilever_wings: EXCEEDS_MAX_COUNT")

    resolved: List[_WING_CLS] = []
    seen_wing_keys: Set[str] = set()
    for item in cantilever_wings:
        if type(item) is _WING_CLS:
            try:
                raw_w = _VALIDATE_STRICT_DC(
                    item,
                    _WING_FIELDS,
                    label="cantilever_wings",
                    expected_type=_WING_CLS,
                )
                _WING_CLS.validate(item)
                clean_wid = _VALIDATE_CLEAN_ID(
                    raw_w["wing_id"],
                    field_name="wing_id",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
                raise GuideBridgeStrengthStepError("cantilever_wings: INVALID_WING_SPEC") from None
            wing_obj = item
        elif _a220_plain_dict(item) and set(item.keys()) == _WING_FIELDS:
            try:
                clean_wid = _VALIDATE_CLEAN_ID(
                    item["wing_id"],
                    field_name="wing_id",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _a220_PHI_F06_GUARD_ERROR:
                raise GuideBridgeStrengthStepError("cantilever_wings: INVALID_WING_SPEC") from None
            anc = _a220_coerce_adapter_vec3(item["anchor_fulcrum_lps"], "cantilever_wings")
            lod = _a220_coerce_adapter_vec3(item["loaded_sleeve_lps"], "cantilever_wings")
            width = _a220_coerce_adapter_float(item["wing_width_mm"], "cantilever_wings")
            thick = _a220_coerce_adapter_float(item["wing_thickness_mm"], "cantilever_wings")
            load = _a220_coerce_adapter_float(item["axial_drill_load_n"], "cantilever_wings")
            teeth = _a220_coerce_adapter_int(item["supporting_tooth_count"], "cantilever_wings")
            stop = item["has_mucosa_stop_or_pin"]
            if type(stop) is not bool:
                raise GuideBridgeStrengthStepError("cantilever_wings: INVALID_WING_SPEC")
            try:
                wing_obj = _WING_CLS(
                    wing_id=clean_wid,
                    anchor_fulcrum_lps=anc,
                    loaded_sleeve_lps=lod,
                    wing_width_mm=width,
                    wing_thickness_mm=thick,
                    axial_drill_load_n=load,
                    supporting_tooth_count=teeth,
                    has_mucosa_stop_or_pin=stop,
                )
            except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
                raise GuideBridgeStrengthStepError("cantilever_wings: INVALID_WING_SPEC") from None
        else:
            raise GuideBridgeStrengthStepError("cantilever_wings: INVALID_WING_SPEC")

        wkey = _canon_key(clean_wid)
        if wkey in seen_wing_keys:
            raise GuideBridgeStrengthStepError("cantilever_wings: DUPLICATE_WING_ID")
        seen_wing_keys.add(wkey)
        resolved.append(wing_obj)

    return True, tuple(resolved)


def _a220_cross_check_seat(
    seat_obj: Any,
    seat_md: Any,
) -> Optional[Tuple[float, float, str, float]]:
    """Verify ``result.guide.seats[i]`` matches ``metadata['guide_parameters']['seats'][i]``."""
    if seat_obj is None:
        if seat_md is not None:
            raise GuideBridgeStrengthStepError("seats: SEAT_METADATA_MISMATCH")
        return None
    if not _a220_plain_dict(seat_md) or set(seat_md.keys()) != _a220_SEAT_DICT_KEYS:
        raise GuideBridgeStrengthStepError("seats: INVALID_SEAT_METADATA")

    try:
        obj_seat_d = _a220_coerce_adapter_float(getattr(seat_obj, "seat_diameter_mm"), "seats.seat_diameter_mm")
        obj_chan_d = _a220_coerce_adapter_float(getattr(seat_obj, "channel_diameter_mm"), "seats.channel_diameter_mm")
        obj_shoulder = _a220_coerce_adapter_float(
            getattr(seat_obj, "shoulder_from_bottom_mm"), "seats.shoulder_from_bottom_mm"
        )
        obj_opening = getattr(seat_obj, "opening_side")
    except AttributeError:
        raise GuideBridgeStrengthStepError("seats: INVALID_SEAT_OBJECT") from None

    md_seat_d = _a220_coerce_adapter_float(seat_md["seat_diameter_mm"], "seats.seat_diameter_mm")
    md_chan_d = _a220_coerce_adapter_float(seat_md["channel_diameter_mm"], "seats.channel_diameter_mm")
    md_shoulder = _a220_coerce_adapter_float(
        seat_md["shoulder_from_bottom_mm"], "seats.shoulder_from_bottom_mm"
    )
    md_opening = seat_md["opening_side"]

    if (
        type(obj_opening) is not str
        or obj_opening not in _a220_ALLOWED_OPENING_SIDES
        or type(md_opening) is not str
        or obj_opening != md_opening
    ):
        raise GuideBridgeStrengthStepError("seats: SEAT_OPENING_MISMATCH")
    if (
        abs(obj_seat_d - md_seat_d) > _a220_SEAT_MATCH_TOL_MM
        or abs(obj_chan_d - md_chan_d) > _a220_SEAT_MATCH_TOL_MM
        or abs(obj_shoulder - md_shoulder) > _a220_SEAT_MATCH_TOL_MM
    ):
        raise GuideBridgeStrengthStepError("seats: SEAT_PARAMETER_MISMATCH")
    if obj_chan_d <= 0.0 or obj_seat_d <= obj_chan_d or obj_shoulder < 0.0:
        raise GuideBridgeStrengthStepError("seats: INVALID_SEAT_DIMENSIONS")
    return obj_seat_d, obj_chan_d, obj_opening, obj_shoulder


def _a220_check_source_seat_match(
    seat_info: Optional[Tuple[float, float, str, float]],
    ss_seat: Any,
) -> None:
    if ss_seat is None:
        return
    if seat_info is None:
        raise GuideBridgeStrengthStepError("sleeve_sources: SEAT_MISMATCH")
    if not _a220_plain_dict(ss_seat) or set(ss_seat.keys()) != _a220_SEAT_DICT_KEYS:
        raise GuideBridgeStrengthStepError("sleeve_sources: INVALID_SEAT_METADATA")
    ss_seat_d = _a220_coerce_adapter_float(ss_seat["seat_diameter_mm"], "sleeve_sources.seat_diameter_mm")
    ss_chan_d = _a220_coerce_adapter_float(ss_seat["channel_diameter_mm"], "sleeve_sources.channel_diameter_mm")
    ss_shoulder = _a220_coerce_adapter_float(
        ss_seat["shoulder_from_bottom_mm"], "sleeve_sources.shoulder_from_bottom_mm"
    )
    ss_opening = ss_seat["opening_side"]
    if (
        type(ss_opening) is not str
        or ss_opening != seat_info[2]
        or abs(ss_seat_d - seat_info[0]) > _a220_SEAT_MATCH_TOL_MM
        or abs(ss_chan_d - seat_info[1]) > _a220_SEAT_MATCH_TOL_MM
        or abs(ss_shoulder - seat_info[3]) > _a220_SEAT_MATCH_TOL_MM
    ):
        raise GuideBridgeStrengthStepError("sleeve_sources: SEAT_MISMATCH")


def _a220_assert_segment_along_axis(
    p_apical: Tuple[float, float, float],
    p_coronal: Tuple[float, float, float],
    axis_unit: Tuple[float, float, float],
    expected_len_mm: float,
) -> None:
    """Verify ``p_apical - p_coronal == expected_len_mm * axis_unit`` within float64 SE(3) tolerance."""
    dx = p_apical[0] - p_coronal[0]
    dy = p_apical[1] - p_coronal[1]
    dz = p_apical[2] - p_coronal[2]
    dist = _HYPOT(dx, dy, dz)
    ex = dx - expected_len_mm * axis_unit[0]
    ey = dy - expected_len_mm * axis_unit[1]
    ez = dz - expected_len_mm * axis_unit[2]
    vec_err = _HYPOT(ex, ey, ez)
    tol = max(_a220_ENDPOINT_BASE_TOL_MM, _a220_ENDPOINT_REL_TOL * max(1.0, expected_len_mm))
    if (
        not _ISFINITE(dist)
        or not _ISFINITE(vec_err)
        or abs(dist - expected_len_mm) > tol
        or vec_err > tol
    ):
        raise GuideBridgeStrengthStepError("sleeves: INCONSISTENT_SLEEVE_ENDPOINTS")


def _a220_compute_adapter_reasons(
    *,
    resin_mechanics_verified: bool,
    drill_reach_assumed: bool,
    cantilever_wings_surveyed: bool,
    lip_clearance_ambiguous: bool,
    stepped_seat_detected: bool,
) -> Tuple[str, ...]:
    reasons: List[str] = []
    if not resin_mechanics_verified:
        reasons.append(_a220_REASON_RESIN_UNVERIFIED)
    if drill_reach_assumed:
        reasons.append(_a220_REASON_DRILL_REACH_ASSUMED)
    if not cantilever_wings_surveyed:
        reasons.append(_a220_REASON_WINGS_UNSURVEYED)
    if lip_clearance_ambiguous:
        reasons.append(_a220_REASON_LIP_AMBIGUOUS)
    if stepped_seat_detected:
        reasons.append(_a220_REASON_STEPPED_SEAT)
    return tuple(reasons)


def _a220_resolve_effective_verdict(
    upstream_status: str,
    upstream_reasons: Tuple[str, ...],
    adapter_reasons: Tuple[str, ...],
) -> Tuple[str, bool, Tuple[str, ...]]:
    """Shared Wave 27 X-5 downgrade rule (used identically by adapter and formatter)."""
    combined: List[str] = []
    seen: Set[str] = set()
    for token in (*upstream_reasons, *adapter_reasons):
        if token not in seen:
            seen.add(token)
            combined.append(token)
    if upstream_status == "FAIL":
        effective_status = "FAIL"
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
    else:
        effective_status = "PASS"
    effective_passed = effective_status == "PASS"
    return effective_status, effective_passed, tuple(combined)


def evaluate_guide_result_bridge_strength_qc(
    result: Any,
    *,
    verified_resin: Optional[Any] = None,
    implant_lengths_mm: Optional[Sequence[float]] = None,
    cantilever_wings: Optional[Sequence[Any]] = None,
    resin_mechanics_verified: bool = False,
    site_ids: Optional[Sequence[str]] = None,
    preset_path: Optional[_a220_Union[_a220_Path, str, _a220_os_mod.PathLike]] = None,
    case_tag: str = "guide_step7_bridge",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-167 surgical guide bridge strength & cantilever wing QC.

    - Strictly read-only on ``result.metadata`` and ``review_graph`` (zero mutation, zero
      echo of ``mesh_sha256``, ``prepared_digest``, ``guide_preset``, or ``footprint_points_lps``).
    - Detects drill-stop configurations via ``md["drill_stop"]``, ``guide.provenance["drill_stop"]``,
      or seat-without-source-seat and returns non-raising ``UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)``.
    - Returns non-raising ``UNKNOWN`` on single-sleeve zero-wing guides without fabricating wings.
    - Enforces stepped-lip bounding sandwich checks and stepped-seat cavity conservatism
      (``STEPPED_SEAT_CAVITY_NOT_MODELED``), preserving upstream ``FAIL`` verdicts verbatim.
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
    except _a220_PHI_F06_GUARD_ERROR:
        raise GuideBridgeStrengthStepError("case_tag: INVALID_CASE_TAG") from None

    _a220_INSPECT_RG_FN(review_graph)

    if type(resin_mechanics_verified) is not bool:
        raise GuideBridgeStrengthStepError("resin_mechanics_verified: INVALID_FLAG_TYPE")

    preset = load_guide_bridge_strength_qc_preset(preset_path)

    if verified_resin is None:
        if resin_mechanics_verified:
            raise GuideBridgeStrengthStepError("resin_verification: VERIFIED_RESIN_SPEC_REQUIRED")
        try:
            eff_resin = _RESIN_CLS(
                resin_code=preset.assumed_resin_code,
                flexural_modulus_mpa=preset.assumed_flexural_modulus_mpa,
                flexural_strength_mpa=preset.assumed_flexural_strength_mpa,
            )
        except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideBridgeStrengthStepError("resin: INVALID_ASSUMED_RESIN_SPEC") from None
    else:
        eff_resin = _a220_resolve_verified_resin(verified_resin)

    wings_surveyed, resolved_wings = _a220_resolve_cantilever_wings(cantilever_wings)

    # Validate GuidePipelineResult structure (read-only).
    guide = getattr(result, "guide", None)
    seats_guide = getattr(guide, "seats", None)
    md = getattr(result, "metadata", None)
    if guide is None or not _a220_plain_dict(md):
        raise GuideBridgeStrengthStepError("result: INVALID_GUIDE_RESULT")

    gp = md.get("guide_parameters")
    if not _a220_plain_dict(gp):
        raise GuideBridgeStrengthStepError("guide_parameters: INVALID_METADATA")

    n_sleeves_gp = gp.get("n_sleeves")
    if type(n_sleeves_gp) is not int or n_sleeves_gp < 1:
        raise GuideBridgeStrengthStepError("guide_parameters.n_sleeves: OUT_OF_RANGE")
    if n_sleeves_gp > _MAX_HOUSINGS:
        raise GuideBridgeStrengthStepError("sleeves: TOO_MANY_SLEEVES")

    sleeves_md = md.get("sleeves")
    seats_gp = gp.get("seats")
    if (
        type(sleeves_md) is not list
        or type(seats_guide) not in (tuple, list)
        or type(seats_gp) not in (list, tuple)
        or len(sleeves_md) != n_sleeves_gp
        or len(seats_guide) != n_sleeves_gp
        or len(seats_gp) != n_sleeves_gp
    ):
        raise GuideBridgeStrengthStepError("sleeves: COUNT_OR_TYPE_MISMATCH")

    sleeve_sources = md.get("sleeve_sources")
    if sleeve_sources is not None:
        if (
            type(sleeve_sources) not in (list, tuple)
            or len(sleeve_sources) != n_sleeves_gp
            or any(not _a220_plain_dict(entry) for entry in sleeve_sources)
        ):
            raise GuideBridgeStrengthStepError("sleeve_sources: INVALID_SLEEVE_SOURCES")

    # Validate optional site_ids early (zero-echo PHI protection even on early returns).
    if site_ids is not None:
        if type(site_ids) not in (list, tuple):
            raise GuideBridgeStrengthStepError("site_ids: MUST_BE_EXACT_LIST_OR_TUPLE")
        if len(site_ids) != n_sleeves_gp:
            raise GuideBridgeStrengthStepError("site_ids: LENGTH_MISMATCH")
        resolved_site_ids: List[str] = []
        seen_site_keys: Set[str] = set()
        for raw_sid in site_ids:
            try:
                clean_sid = _VALIDATE_CLEAN_ID(
                    raw_sid,
                    field_name="site_id",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=False,
                )
            except _a220_PHI_F06_GUARD_ERROR:
                raise GuideBridgeStrengthStepError("site_ids: INVALID_SITE_ID") from None
            skey = _canon_key(clean_sid)
            if skey in seen_site_keys:
                raise GuideBridgeStrengthStepError("site_ids: DUPLICATE_SITE_ID")
            seen_site_keys.add(skey)
            resolved_site_ids.append(clean_sid)
    else:
        resolved_site_ids = [f"SLV-{idx + 1:02d}" for idx in range(n_sleeves_gp)]

    # Validate optional implant_lengths_mm early.
    if implant_lengths_mm is not None:
        if type(implant_lengths_mm) not in (list, tuple):
            raise GuideBridgeStrengthStepError("implant_lengths_mm: MUST_BE_EXACT_LIST_OR_TUPLE")
        if len(implant_lengths_mm) != n_sleeves_gp:
            raise GuideBridgeStrengthStepError("implant_lengths_mm: LENGTH_MISMATCH")
        resolved_implant_lengths: List[float] = []
        for raw_len in implant_lengths_mm:
            imp_len = _a220_coerce_adapter_float(raw_len, "implant_lengths_mm")
            if not (0.0 < imp_len <= _a220_MAX_IMPLANT_LENGTH_MM):
                raise GuideBridgeStrengthStepError("implant_lengths_mm: OUT_OF_RANGE")
            resolved_implant_lengths.append(imp_len)
        implant_lengths_provided = True
    else:
        resolved_implant_lengths = [preset.assumed_implant_length_mm] * n_sleeves_gp
        implant_lengths_provided = False

    # Opus 220-4: Drill-stop detector (md["drill_stop"], guide.provenance["drill_stop"],
    # or seat-without-source-seat) -> non-raising UNKNOWN.
    guide_prov = getattr(guide, "provenance", None)
    is_drill_stop = ("drill_stop" in md) or (
        _a220_plain_dict(guide_prov) and "drill_stop" in guide_prov
    )
    if not is_drill_stop and sleeve_sources is not None:
        for idx in range(n_sleeves_gp):
            if seats_gp[idx] is not None and sleeve_sources[idx].get("seat") is None:
                is_drill_stop = True
                break

    if is_drill_stop:
        drill_stop_reasons: Tuple[str, ...] = (_a220_REASON_DRILL_STOP,)
        return {
            "qc": None,
            "diagnostics": None,
            "upstream_status": None,
            "status": "UNKNOWN",
            "passed": False,
            "failure_reasons": drill_stop_reasons,
            "adapter_reasons": drill_stop_reasons,
            "preset_id": preset.preset_id,
            "preset_source": preset.preset_source,
            "resin_code": eff_resin.resin_code,
            "caller_attested_resin_mechanics": resin_mechanics_verified,
            "implant_lengths_provided": implant_lengths_provided,
            "drill_reach_assumed": False,
            "cantilever_wings_surveyed": wings_surveyed,
            "lip_clearance_ambiguous": False,
            "stepped_seat_detected": False,
            "drill_stop_detected": True,
            "single_sleeve_no_wings": False,
            "n_sleeves": n_sleeves_gp,
            "n_wings": len(resolved_wings),
            "frame": "CBCT_LPS",
            "units": "mm",
            "evidence_tier": "ESTIMATED",
            "review_mode": "draft_ai",
            "requires_doctor_confirmation": True,
            "review_graph_attached": review_graph is not None,
            "review_graph_mutated": False,
            "disclaimer_vi": preset.disclaimer_vi,
        }

    # Extract and validate per-sleeve geometry, endpoints, lips, and seats.
    body_housings: List[_HOUSING_CLS] = []
    lip_bounding_housings: List[_HOUSING_CLS] = []
    parsed_seats: List[Optional[Tuple[float, float, str, float]]] = []
    has_any_lip = False

    for idx in range(n_sleeves_gp):
        s_md = sleeves_md[idx]
        if not _a220_plain_dict(s_md) or set(s_md.keys()) != _a220_SLEEVE_PLACEMENT_KEYS:
            raise GuideBridgeStrengthStepError("sleeves: INVALID_PLACEMENT_ENTRY")

        slv = s_md["sleeve"]
        if not _a220_plain_dict(slv) or set(slv.keys()) != _a220_SLEEVE_SPEC_DICT_KEYS:
            raise GuideBridgeStrengthStepError("sleeves: INVALID_SLEEVE_SPEC_ENTRY")

        inner_d = _a220_coerce_adapter_float(slv["inner_diameter_mm"], "sleeves.inner_diameter_mm")
        outer_d = _a220_coerce_adapter_float(slv["outer_diameter_mm"], "sleeves.outer_diameter_mm")
        height_mm = _a220_coerce_adapter_float(slv["height_mm"], "sleeves.height_mm")
        slv_offset_mm = _a220_coerce_adapter_float(slv["offset_mm"], "sleeves.offset_mm")
        if (
            not (0.0 < inner_d <= _MAX_GEOM_SIZE_MM)
            or not (inner_d < outer_d <= _MAX_GEOM_SIZE_MM)
            or not (0.0 < height_mm <= _MAX_GEOM_SIZE_MM)
            or not (0.0 <= slv_offset_mm <= _MAX_GEOM_SIZE_MM)
        ):
            raise GuideBridgeStrengthStepError("sleeves: INVALID_SLEEVE_DIMENSIONS")

        lip = slv["lip"]
        lip_d: Optional[float] = None
        lip_h: float = 0.0
        if lip is not None:
            if not _a220_plain_dict(lip) or set(lip.keys()) != _a220_LIP_SPEC_DICT_KEYS:
                raise GuideBridgeStrengthStepError("sleeves: INVALID_LIP_METADATA")
            lip_d = _a220_coerce_adapter_float(lip["diameter_mm"], "sleeves.lip.diameter_mm")
            lip_h = _a220_coerce_adapter_float(lip["height_mm"], "sleeves.lip.height_mm")
            if not (outer_d < lip_d <= _MAX_GEOM_SIZE_MM) or not (0.0 < lip_h <= _MAX_GEOM_SIZE_MM):
                raise GuideBridgeStrengthStepError("sleeves: INVALID_LIP_DIMENSIONS")
            has_any_lip = True

        platform_lps = _a220_coerce_adapter_vec3(s_md["platform_lps"], "sleeves.platform_lps")
        bottom_lps = _a220_coerce_adapter_vec3(s_md["bottom_center_lps"], "sleeves.bottom_center_lps")
        top_lps = _a220_coerce_adapter_vec3(s_md["top_center_lps"], "sleeves.top_center_lps")
        ref_lps = _a220_coerce_adapter_vec3(s_md["reference_point_lps"], "sleeves.reference_point_lps")
        axis_raw = _a220_coerce_adapter_vec3(s_md["axis_lps"], "sleeves.axis_lps", max_abs=None)
        axis_unit = _safe_unit3(axis_raw, "sleeves.axis_lps")

        _a220_assert_segment_along_axis(platform_lps, bottom_lps, axis_unit, slv_offset_mm)
        _a220_assert_segment_along_axis(bottom_lps, top_lps, axis_unit, height_mm)
        _a220_assert_segment_along_axis(top_lps, ref_lps, axis_unit, lip_h)

        seat_info = _a220_cross_check_seat(seats_guide[idx], seats_gp[idx])
        if sleeve_sources is not None:
            _a220_check_source_seat_match(seat_info, sleeve_sources[idx].get("seat"))
        parsed_seats.append(seat_info)

        center_lps = (
            _clean_zero(0.5 * (bottom_lps[0] + top_lps[0])),
            _clean_zero(0.5 * (bottom_lps[1] + top_lps[1])),
            _clean_zero(0.5 * (bottom_lps[2] + top_lps[2])),
        )
        reach_mm = _clean_zero(slv_offset_mm + height_mm + lip_h + resolved_implant_lengths[idx])
        if not (_ISFINITE(reach_mm) and 0.0 < reach_mm <= _MAX_GEOM_SIZE_MM):
            raise GuideBridgeStrengthStepError("sleeves: INVALID_DRILL_REACH")

        try:
            body_h = _HOUSING_CLS(
                site_id=resolved_site_ids[idx],
                center_lps=center_lps,
                axis_lps=axis_unit,
                outer_housing_radius_mm=_clean_zero(0.5 * outer_d),
                sleeve_height_mm=height_mm,
                drill_reach_to_apex_mm=reach_mm,
            )
        except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideBridgeStrengthStepError("sleeves: INVALID_HOUSING_SPEC") from None
        body_housings.append(body_h)

        bound_center_lps = (
            _clean_zero(0.5 * (bottom_lps[0] + ref_lps[0])),
            _clean_zero(0.5 * (bottom_lps[1] + ref_lps[1])),
            _clean_zero(0.5 * (bottom_lps[2] + ref_lps[2])),
        )
        bound_d = max(outer_d, lip_d) if lip_d is not None else outer_d
        bound_h_mm = _clean_zero(height_mm + lip_h)
        if not (_ISFINITE(bound_h_mm) and 0.0 < bound_h_mm <= _MAX_GEOM_SIZE_MM):
            raise GuideBridgeStrengthStepError("sleeves: INVALID_BOUNDING_HOUSING")
        try:
            bound_h = _HOUSING_CLS(
                site_id=resolved_site_ids[idx],
                center_lps=bound_center_lps,
                axis_lps=axis_unit,
                outer_housing_radius_mm=_clean_zero(0.5 * bound_d),
                sleeve_height_mm=bound_h_mm,
                drill_reach_to_apex_mm=reach_mm,
            )
        except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideBridgeStrengthStepError("sleeves: INVALID_BOUNDING_HOUSING") from None
        lip_bounding_housings.append(bound_h)

    stepped_seat_detected = any(st is not None for st in parsed_seats)

    # Single-sleeve zero-wing early non-raising UNKNOWN (do NOT fabricate a wing).
    if n_sleeves_gp == 1 and len(resolved_wings) == 0:
        early_reasons: Tuple[str, ...] = (
            (_a220_REASON_SINGLE_SLEEVE, _a220_REASON_WINGS_UNSURVEYED)
            if not wings_surveyed
            else (_a220_REASON_SINGLE_SLEEVE,)
        )
        return {
            "qc": None,
            "diagnostics": None,
            "upstream_status": None,
            "status": "UNKNOWN",
            "passed": False,
            "failure_reasons": early_reasons,
            "adapter_reasons": early_reasons,
            "preset_id": preset.preset_id,
            "preset_source": preset.preset_source,
            "resin_code": eff_resin.resin_code,
            "caller_attested_resin_mechanics": resin_mechanics_verified,
            "implant_lengths_provided": implant_lengths_provided,
            "drill_reach_assumed": False,
            "cantilever_wings_surveyed": wings_surveyed,
            "lip_clearance_ambiguous": False,
            "stepped_seat_detected": stepped_seat_detected,
            "drill_stop_detected": False,
            "single_sleeve_no_wings": True,
            "n_sleeves": 1,
            "n_wings": 0,
            "frame": "CBCT_LPS",
            "units": "mm",
            "evidence_tier": "ESTIMATED",
            "review_mode": "draft_ai",
            "requires_doctor_confirmation": True,
            "review_graph_attached": review_graph is not None,
            "review_graph_mutated": False,
            "disclaimer_vi": preset.disclaimer_vi,
        }

    # Evaluate upstream body cylinders + resolved cantilever wings.
    try:
        qc = _a220_EVAL_BRIDGE_QC(
            eff_resin,
            tuple(body_housings),
            resolved_wings,
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError, ArithmeticError):
        raise GuideBridgeStrengthStepError("guide_bridge_strength_qc: EVALUATION_FAILED") from None

    diag = _a220_DIAGNOSTICS_FN([qc], case_tag=clean_case_tag, review_graph=review_graph)

    try:
        _JSON_DUMPS(diag, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise GuideBridgeStrengthStepError("diagnostics: JSON_SERIALIZATION_FAILED") from None

    if (
        qc.mechanical_test_verified is not False
        or diag.get("mechanical_test_verified") is not False
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
        or diag.get("frame") != "CBCT_LPS"
        or diag.get("units") != "mm"
    ):
        raise GuideBridgeStrengthStepError("diagnostics: GOVERNANCE_INVARIANT_VIOLATION")

    upstream_status = diag["status"]
    upstream_reasons = tuple(diag["failure_reasons"])

    # Opus 220-2: Stepped-lip sandwich check (body PASS + lip-bounding FAIL -> UNKNOWN;
    # body FAIL + lip-bounding FAIL -> true FAIL preserved).
    lip_clearance_ambiguous = False
    if n_sleeves_gp >= 2 and has_any_lip:
        try:
            lip_qc = _a220_EVAL_BRIDGE_QC(
                eff_resin,
                tuple(lip_bounding_housings),
                (),
                thresholds=preset.thresholds,
                case_id=clean_case_tag,
            )
        except (_QC_ERROR_CLS, _a220_PHI_F06_GUARD_ERROR, ValueError, TypeError, ArithmeticError):
            raise GuideBridgeStrengthStepError("guide_bridge_strength_qc: LIP_BOUNDING_EVALUATION_FAILED") from None
        if (
            "INTER_SLEEVE_BRIDGE_TOO_THIN" not in upstream_reasons
            and "INTER_SLEEVE_BRIDGE_TOO_THIN" in lip_qc.failure_reasons
        ):
            lip_clearance_ambiguous = True

    # Opus T-2: DRILL_REACH_TO_APEX_ASSUMED only applies when wings exist or are unsurveyed.
    drill_reach_assumed = (not implant_lengths_provided) and (
        (not wings_surveyed) or (len(resolved_wings) > 0)
    )

    adapter_reasons = _a220_compute_adapter_reasons(
        resin_mechanics_verified=resin_mechanics_verified,
        drill_reach_assumed=drill_reach_assumed,
        cantilever_wings_surveyed=wings_surveyed,
        lip_clearance_ambiguous=lip_clearance_ambiguous,
        stepped_seat_detected=stepped_seat_detected,
    )
    effective_status, effective_passed, effective_reasons = _a220_resolve_effective_verdict(
        upstream_status,
        upstream_reasons,
        adapter_reasons,
    )

    return {
        "qc": qc,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "passed": effective_passed,
        "failure_reasons": effective_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "resin_code": eff_resin.resin_code,
        "caller_attested_resin_mechanics": resin_mechanics_verified,
        "implant_lengths_provided": implant_lengths_provided,
        "drill_reach_assumed": drill_reach_assumed,
        "cantilever_wings_surveyed": wings_surveyed,
        "lip_clearance_ambiguous": lip_clearance_ambiguous,
        "stepped_seat_detected": stepped_seat_detected,
        "drill_stop_detected": False,
        "single_sleeve_no_wings": False,
        "n_sleeves": n_sleeves_gp,
        "n_wings": len(resolved_wings),
        "frame": "CBCT_LPS",
        "units": "mm",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a220_validate_status_lines(lines: Tuple[str, ...]) -> Optional[str]:
    for line in lines:
        if _a220_has_forbidden_display_chars(line):
            return None
        try:
            _VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a220_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a220_PHI_F06_GUARD_ERROR:
            return None
    return "\n".join(lines)


def format_guide_bridge_strength_qc_status(
    bundle: Optional[_a220_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for guide bridge strength & cantilever wing QC.

    - Independently re-verifies governance fields, ``disclaimer_vi``, upstream diagnostics
      invariants, attestation-vs-assumption flags, and Wave 27 X-5 verdict precedence.
    - Enforces frozen Opus X-A Line-1 title, zero slashes / micro symbols, and F06 hygiene.
    - Fails closed to static 1-line ``UNKNOWN (QC_UNAVAILABLE)`` on any tamper or error.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a220_Mapping):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    resin_code = bundle.get("resin_code")
    caller_resin = bundle.get("caller_attested_resin_mechanics")
    implant_lengths_provided = bundle.get("implant_lengths_provided")
    drill_reach_assumed = bundle.get("drill_reach_assumed")
    wings_surveyed = bundle.get("cantilever_wings_surveyed")
    lip_ambiguous = bundle.get("lip_clearance_ambiguous")
    stepped_seat_detected = bundle.get("stepped_seat_detected")
    drill_stop_detected = bundle.get("drill_stop_detected")
    single_sleeve_no_wings = bundle.get("single_sleeve_no_wings")
    n_sleeves = bundle.get("n_sleeves")
    n_wings = bundle.get("n_wings")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    frame = bundle.get("frame")
    units = bundle.get("units")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_doc = bundle.get("requires_doctor_confirmation")

    if (
        type(preset_source) is not str
        or preset_source not in _a220_ALLOWED_PRESET_SOURCES
        or type(resin_code) is not str
        or not resin_code
        or len(resin_code) > 128
        or _a220_has_forbidden_display_chars(resin_code)
        or type(caller_resin) is not bool
        or type(implant_lengths_provided) is not bool
        or type(drill_reach_assumed) is not bool
        or type(wings_surveyed) is not bool
        or type(lip_ambiguous) is not bool
        or type(stepped_seat_detected) is not bool
        or type(drill_stop_detected) is not bool
        or type(single_sleeve_no_wings) is not bool
        or (drill_stop_detected and single_sleeve_no_wings)
        or type(n_sleeves) is not int
        or not (1 <= n_sleeves <= _MAX_HOUSINGS)
        or type(n_wings) is not int
        or not (0 <= n_wings <= _MAX_WINGS)
        or (not wings_surveyed and n_wings != 0)
        or type(bundle_status) is not str
        or bundle_status not in ("PASS", "FAIL", "UNKNOWN")
        or type(bundle_passed) is not bool
        or type(bundle_reasons) not in (list, tuple)
        or type(bundle_adapter_reasons) not in (list, tuple)
        or type(frame) is not str
        or frame != "CBCT_LPS"
        or type(units) is not str
        or units != "mm"
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or req_doc is not True
    ):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    try:
        _a220_validate_preset_disclaimer(disclaimer_vi)
        _VALIDATE_CLEAN_ID(
            resin_code,
            field_name="resin_code",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except (GuideBridgeStrengthStepError, _a220_PHI_F06_GUARD_ERROR):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    # 1. Drill-stop early-UNKNOWN path
    if drill_stop_detected:
        if (
            bundle.get("diagnostics") is not None
            or bundle.get("qc") is not None
            or bundle.get("upstream_status") is not None
            or drill_reach_assumed is not False
            or lip_ambiguous is not False
            or stepped_seat_detected is not False
            or bundle_status != "UNKNOWN"
            or bundle_passed is not False
            or tuple(bundle_adapter_reasons) != (_a220_REASON_DRILL_STOP,)
            or tuple(bundle_reasons) != (_a220_REASON_DRILL_STOP,)
        ):
            return _a220_UNKNOWN_BRIDGE_QC_STATUS

        ds_line1 = (
            f"{_a220_TITLE_PREFIX}: UNKNOWN ({_a220_REASON_DRILL_STOP}) · "
            f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
        )
        ds_line2 = (
            f"Phát hiện cấu hình cữ chặn mũi khoan trên {n_sleeves} ống dẫn · "
            f"Hình học vỏ hốc cữ chặn chưa được mô hình hóa · Lý do: {_a220_REASON_DRILL_STOP}"
        )
        ds_line3 = (
            f"Vật liệu nhựa {resin_code} · Không tự suy luận bề dày cầu nối cho vỏ hốc cữ chặn "
            "— cần bác sĩ kiểm tra trực tiếp và xác nhận."
        )
        validated_ds = _a220_validate_status_lines((ds_line1, ds_line2, ds_line3))
        return validated_ds if validated_ds is not None else _a220_UNKNOWN_BRIDGE_QC_STATUS

    # 2. Single-sleeve zero-wing early-UNKNOWN path
    if single_sleeve_no_wings:
        expected_early: Tuple[str, ...] = (
            (_a220_REASON_SINGLE_SLEEVE, _a220_REASON_WINGS_UNSURVEYED)
            if not wings_surveyed
            else (_a220_REASON_SINGLE_SLEEVE,)
        )
        if (
            n_sleeves != 1
            or n_wings != 0
            or bundle.get("diagnostics") is not None
            or bundle.get("qc") is not None
            or bundle.get("upstream_status") is not None
            or drill_reach_assumed is not False
            or lip_ambiguous is not False
            or bundle_status != "UNKNOWN"
            or bundle_passed is not False
            or tuple(bundle_adapter_reasons) != expected_early
            or tuple(bundle_reasons) != expected_early
        ):
            return _a220_UNKNOWN_BRIDGE_QC_STATUS

        reasons_joined = ", ".join(expected_early)
        ss_line1 = (
            f"{_a220_TITLE_PREFIX}: UNKNOWN ({reasons_joined}) · "
            f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
        )
        if not wings_surveyed:
            ss_line2 = (
                "Máng hướng dẫn có 1 ống dẫn và chưa khảo sát cánh vươn tự do nên chưa có cặp cầu nối để kiểm định · "
                f"Lý do: {reasons_joined}"
            )
        else:
            ss_line2 = (
                "Máng hướng dẫn có 1 ống dẫn và không có cánh vươn tự do phía xa nên không có cặp cầu nối để kiểm định · "
                f"Lý do: {reasons_joined}"
            )
        ss_line3 = (
            f"Vật liệu nhựa {resin_code} · Không tự tạo cánh vươn giả định trên máng 1 ống dẫn "
            "— cần bác sĩ kiểm tra trực tiếp và xác nhận."
        )
        validated_ss = _a220_validate_status_lines((ss_line1, ss_line2, ss_line3))
        return validated_ss if validated_ss is not None else _a220_UNKNOWN_BRIDGE_QC_STATUS

    # 3. Evaluated path (re-verify upstream diagnostics & X-D / X-5 invariants)
    if n_sleeves < 2 and n_wings == 0:
        return _a220_UNKNOWN_BRIDGE_QC_STATUS
    if lip_ambiguous and n_sleeves < 2:
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    expected_drill_reach_assumed = (not implant_lengths_provided) and (
        (not wings_surveyed) or (n_wings > 0)
    )
    if drill_reach_assumed is not expected_drill_reach_assumed:
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    diag = bundle.get("diagnostics")
    upstream_status = bundle.get("upstream_status")
    if type(diag) is not dict or type(upstream_status) is not str:
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    cases = diag.get("cases")
    if (
        diag.get("mechanical_test_verified") is not False
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
        or diag.get("frame") != "CBCT_LPS"
        or diag.get("units") != "mm"
        or diag.get("n_cases") != 1
        or type(cases) is not list
        or len(cases) != 1
        or type(cases[0]) is not dict
    ):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    case0 = cases[0]
    case0_resin = case0.get("resin")
    if (
        case0.get("n_housings") != n_sleeves
        or case0.get("n_wings") != n_wings
        or type(case0_resin) is not dict
        or case0_resin.get("resin_code") != resin_code
    ):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    diag_status = diag.get("status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("failure_reasons")
    case0_reasons = case0.get("failure_reasons")
    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or upstream_status != diag_status
        or diag.get("overall_status") != diag_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or case0.get("status") != diag_status
        or case0.get("passed") is not diag_passed
        or type(diag_reasons) not in (list, tuple)
        or type(case0_reasons) not in (list, tuple)
        or tuple(diag_reasons) != tuple(case0_reasons)
        or any(type(r) is not str or r not in _REASON_SET for r in diag_reasons)
    ):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (
        diag_status == "FAIL" and len(diag_reasons) == 0
    ):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    if any(type(r) is not str or r not in _a220_ALLOWED_ADAPTER_REASONS for r in bundle_adapter_reasons):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    expected_adapter_reasons = _a220_compute_adapter_reasons(
        resin_mechanics_verified=caller_resin,
        drill_reach_assumed=expected_drill_reach_assumed,
        cantilever_wings_surveyed=wings_surveyed,
        lip_clearance_ambiguous=lip_ambiguous,
        stepped_seat_detected=stepped_seat_detected,
    )
    expected_status, expected_passed, expected_reasons = _a220_resolve_effective_verdict(
        diag_status,
        tuple(diag_reasons),
        expected_adapter_reasons,
    )

    if (
        bundle_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
        or tuple(bundle_reasons) != expected_reasons
    ):
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    metrics = case0.get("metrics")
    if type(metrics) is not dict:
        return _a220_UNKNOWN_BRIDGE_QC_STATUS

    min_wall = metrics.get("min_inter_sleeve_bridge_wall_mm")
    max_span = metrics.get("max_cantilever_wing_span_mm")
    max_defl = metrics.get("max_wing_deflection_mm")
    max_apex = metrics.get("max_induced_apical_error_mm")
    max_sr = metrics.get("max_wing_bending_stress_ratio")

    if n_sleeves >= 2:
        if type(min_wall) is not float or not _ISFINITE(min_wall) or min_wall < 0.0:
            return _a220_UNKNOWN_BRIDGE_QC_STATUS
        wall_part = f"Bề dày cầu nối nhỏ nhất: {min_wall:.2f} mm"
    else:
        if min_wall is not None:
            return _a220_UNKNOWN_BRIDGE_QC_STATUS
        wall_part = "Số cặp ống dẫn: 0"

    if n_wings > 0:
        for val in (max_span, max_defl, max_apex, max_sr):
            if type(val) is not float or not _ISFINITE(val) or val <= 0.0:
                return _a220_UNKNOWN_BRIDGE_QC_STATUS
        wing_part = (
            f"Nhịp cánh vươn lớn nhất: {max_span:.2f} mm · "
            f"Độ võng lớn nhất: {max_defl:.3f} mm · "
            f"Sai lệch chóp ước tính: {max_apex:.3f} mm · "
            f"Tỷ số ứng suất uốn: {max_sr:.2f}"
        )
    else:
        if any(v is not None for v in (max_span, max_defl, max_apex, max_sr)):
            return _a220_UNKNOWN_BRIDGE_QC_STATUS
        wing_part = "Số cánh vươn tự do: 0"

    status_badge = (
        f"UNKNOWN ({', '.join(expected_reasons)})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"{_a220_TITLE_PREFIX}: {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )
    reasons_suffix = f" · Lý do: {', '.join(expected_reasons)}" if expected_reasons else ""
    line2 = f"{wall_part} · {wing_part}{reasons_suffix}"

    resin_phrase = (
        "người gọi tự xác nhận cơ tính nhựa"
        if caller_resin
        else "chưa xác minh cơ tính nhựa in"
    )
    if expected_drill_reach_assumed:
        reach_phrase = "chiều sâu mũi khoan tới chóp giả định theo preset"
    elif implant_lengths_provided:
        reach_phrase = "chiều dài implant do người gọi cung cấp"
    else:
        reach_phrase = "không dùng cánh vươn nên không phụ thuộc chiều sâu chóp"
    wing_phrase = (
        "chưa khảo sát cánh vươn tự do"
        if not wings_surveyed
        else f"đã khảo sát {n_wings} cánh vươn tự do"
    )
    lip_phrase = (
        " · khoảng hở vành bậc ống dẫn chưa đủ chứng cứ kết luận"
        if lip_ambiguous
        else ""
    )
    seat_phrase = (
        " · hốc vai bậc ống dẫn chưa được mô hình hóa hình học"
        if stepped_seat_detected
        else ""
    )
    line3 = (
        f"Vật liệu nhựa {resin_code}: "
        f"{resin_phrase} · {reach_phrase} · {wing_phrase}{lip_phrase}{seat_phrase} — cần bác sĩ xác nhận."
    )

    validated = _a220_validate_status_lines((line1, line2, line3))
    return validated if validated is not None else _a220_UNKNOWN_BRIDGE_QC_STATUS
