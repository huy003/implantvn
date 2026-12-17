"""V2-167 (BSP-M6-15): Surgical guide inter-sleeve resin bridge wall strength,
resin cross-section mechanics & distal free-end cantilever wing flexural
deflection QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical, resin, or vendor defaults: every flexural modulus,
  flexural strength, and acceptance threshold MUST be supplied explicitly by
  the caller.
- Never claims laboratory mechanical-test certification
  (``mechanical_test_verified=False``) or clinical approval
  (``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``).
- Exact continuous 3D cylinder-to-cylinder minimum inter-housing resin bridge
  wall clearance over ``[-sleeve_height/2, +sleeve_height/2]`` solved in an
  intrinsic ``SE(3)``-invariant canonical frame (< 1e-11 invariance at 1000 mm).
- Exact Euler-Bernoulli rectangular cantilever beam mechanics for distal
  free-end guide wings:
    * Span ``L = ||loaded_sleeve_lps - anchor_fulcrum_lps||`` (mm)
    * Second moment of area ``I = w * t^3 / 12`` (mm^4)
    * Section modulus ``Z = w * t^2 / 6`` (mm^3)
    * Tip flexural deflection ``delta = F * L^3 / (3 * E * I)`` (mm)
    * Tip bending slope ``theta = F * L^2 / (2 * E * I)`` (rad)
    * Induced apical osteotomy error
      ``err_apex = hypot(delta, max_reach * sin(min(theta, pi / 2)))`` (mm),
      exact for all small/moderate bending (``theta <= pi/2``) and monotonically
      non-decreasing under extreme over-deflection (``theta > pi/2``).
    * Bending stress ratio ``(F * L / Z) / flexural_strength_mpa``
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly
  from ``ivn.phi_f06_guard`` (zero duplicated regexes). Module-load bindings
  protect fail-closed safety invariants against post-import monkeypatching
  (forging ``PASS`` or admitting ``NaN``/``Inf``/PHI); note that the shared
  ``ivn.phi_f06_guard.validate_clean_nested_payload`` guard still consults
  ``math.isfinite`` at call time, so patching ``math.isfinite`` to ``False``
  fails closed on payload serialization (availability only).
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import json as _json_mod
import math as _math_mod
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata as _unicodedata_mod

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "GuideBridgeStrengthError",
    "GUIDE_BRIDGE_STRENGTH_FAILURE_REASONS",
    "GUIDE_BRIDGE_STRENGTH_FAILURE_REASON_SET",
    "GuideResinMechanicsSpec",
    "GuideSleeveHousingSpec",
    "DistalCantileverWingSpec",
    "GuideBridgeStrengthThresholds",
    "InterSleeveBridgePairMeasurement",
    "CantileverWingMeasurement",
    "GuideBridgeStrengthQC",
    "compute_cylinder_pair_wall_clearance_mm",
    "evaluate_guide_bridge_strength_qc",
]

# Bound module-load references so post-import monkeypatching cannot weaken
# fail-closed validation, geometry, or serialization safety invariants.
_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons
_JSON_DUMPS = _json_mod.dumps
_UNICODEDATA_NORMALIZE = _unicodedata_mod.normalize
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
_NP_ARRAY = np.array
_NP_DOT = np.dot
_NP_CROSS = np.cross
_NP_FLOAT64 = np.float64
_NP_BOOL = np.bool_
_NP_NDARRAY = np.ndarray

GUIDE_BRIDGE_STRENGTH_FAILURE_REASONS: Tuple[str, ...] = (
    "INTER_SLEEVE_BRIDGE_TOO_THIN",
    "CANTILEVER_WING_SPAN_EXCEEDED",
    "CANTILEVER_WING_DEFLECTION_EXCEEDED",
    "INDUCED_APICAL_DEVIATION_EXCEEDED",
    "WING_BENDING_STRESS_EXCEEDED",
    "INSUFFICIENT_FREE_END_SUPPORT",
)
GUIDE_BRIDGE_STRENGTH_FAILURE_REASON_SET: FrozenSet[str] = frozenset(
    GUIDE_BRIDGE_STRENGTH_FAILURE_REASONS
)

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
_MAX_PAIRS: int = (_MAX_HOUSINGS * (_MAX_HOUSINGS - 1)) // 2
_MAX_PAYLOAD_NODES: int = 64 + 8 * _MAX_PAIRS + 16 * _MAX_WINGS

# Scale-aware ULP boundary tolerance absorbing float64 SE(3) 1000 mm roundoff
# while remaining strictly proportional for sub-unit thresholds.
_BOUNDARY_REL_TOL: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-11
_CERT_REL_TOL: float = 1e-12
_PARALLEL_SIN_TOL: float = 1e-15
_CYL_OVERLAP_TOL_MM: float = 1e-13

_ALLOWED_NUMPY_SCALAR_TYPES = frozenset(
    {
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    }
)
_ALLOWED_NUMPY_INT_TYPES = frozenset(
    {
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    }
)


class GuideBridgeStrengthError(ValueError):
    """Fail-closed zero-echo domain error for surgical guide bridge & cantilever QC."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _canonical_id_key(clean_id: str) -> str:
    """Canonical NFKC key catching NFC, NFD, and NFKC duplicate identifiers."""
    return _UNICODEDATA_NORMALIZE("NFKC", clean_id)


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None


def _coerce_finite_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype is _NP_BOOL:
        raise GuideBridgeStrengthError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_SCALAR_TYPES:
        raise GuideBridgeStrengthError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GuideBridgeStrengthError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not _ISFINITE(out):
        raise GuideBridgeStrengthError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(out)


def _coerce_exact_int(value: object, label: str) -> int:
    """Accept exact Python int or concrete NumPy integer scalar (reject bool/float/subclasses)."""
    vtype = type(value)
    if vtype is bool or vtype is _NP_BOOL:
        raise GuideBridgeStrengthError(f"{label}: INVALID_INT_TYPE")
    if vtype is int:
        return value  # type: ignore[return-value]
    if vtype in _ALLOWED_NUMPY_INT_TYPES:
        return int(value)  # type: ignore[arg-type]
    raise GuideBridgeStrengthError(f"{label}: INVALID_INT_TYPE")


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not _ISFINITE(value):
        raise GuideBridgeStrengthError(f"{label}: INVALID_FLOAT_FIELD")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise GuideBridgeStrengthError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise GuideBridgeStrengthError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(value: object, label: str, *, max_abs: Optional[float]) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool/non-object ndarray of length 3."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise GuideBridgeStrengthError(f"{label}: VEC3_LENGTH_INVALID")
        out = (
            _coerce_finite_float(value[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]"),  # type: ignore[index]
        )
    elif vtype is _NP_NDARRAY:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == _NP_BOOL or arr.dtype == object:  # type: ignore[union-attr]
            raise GuideBridgeStrengthError(f"{label}: VEC3_ARRAY_INVALID")
        out = (
            _coerce_finite_float(arr[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]"),  # type: ignore[index]
        )
    else:
        raise GuideBridgeStrengthError(f"{label}: VEC3_CONTAINER_INVALID")
    if max_abs is not None and any(abs(c) > max_abs for c in out):
        raise GuideBridgeStrengthError(f"{label}: COORD_OUT_OF_RANGE")
    return out


def _require_exact_vec3(value: object, label: str, *, max_abs: Optional[float]) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise GuideBridgeStrengthError(f"{label}: INVALID_VEC3_TUPLE")
    out = (
        _require_exact_float(value[0], f"{label}[0]"),
        _require_exact_float(value[1], f"{label}[1]"),
        _require_exact_float(value[2], f"{label}[2]"),
    )
    if max_abs is not None and any(abs(c) > max_abs for c in out):
        raise GuideBridgeStrengthError(f"{label}: COORD_OUT_OF_RANGE")
    return out


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-320 subnormal underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(scale) or scale == 0.0:
        raise GuideBridgeStrengthError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = _HYPOT(sx, sy, sz)
    if not _ISFINITE(norm) or norm == 0.0:
        raise GuideBridgeStrengthError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (_ISFINITE(ux) and _ISFINITE(uy) and _ISFINITE(uz)):
        raise GuideBridgeStrengthError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_TOL * abs(threshold)


def _float_matches(actual: float, expected: float) -> bool:
    if expected == 0.0:
        return actual == 0.0
    return abs(actual - expected) <= _REVERIFY_REL_TOL * abs(expected)


# =============================================================================
# Exact Continuous 3D Cylinder-to-Cylinder Wall Clearance Solver
# =============================================================================


def _proj_cyl_a(qx: float, qy: float, qz: float, r_a: float, h_a: float) -> Tuple[float, float, float]:
    px = -h_a if qx < -h_a else (h_a if qx > h_a else qx)
    rho = _HYPOT(qy, qz)
    if rho > r_a:
        return (px, r_a * (qy / rho), r_a * (qz / rho))
    return (px, qy, qz)


def _proj_cyl_b(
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
    rx = px - dx
    ry = py - dy
    rz = pz - dz
    t_raw = rx * c + ry * s
    t = -h_b if t_raw < -h_b else (h_b if t_raw > h_b else t_raw)
    wv = -rx * s + ry * c
    wz = rz
    rho = _HYPOT(wv, wz)
    if rho > r_b:
        wv = r_b * (wv / rho)
        wz = r_b * (wz / rho)
    return (dx + t * c - wv * s, dy + t * s + wv * c, dz + wz)


def _sup_pt_a(nx: float, ny: float, nz: float, r_a: float, h_a: float) -> Tuple[float, float, float]:
    ax = h_a if nx >= 0.0 else -h_a
    rho = _HYPOT(ny, nz)
    if rho > 1e-300:
        return (ax, r_a * (ny / rho), r_a * (nz / rho))
    return (ax, 0.0, 0.0)


def _sup_pt_b(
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


def _cp_segment(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, List[int], List[float]]:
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


def _cp_triangle(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> Tuple[np.ndarray, List[int], List[float]]:
    ab = b - a
    ac = c - a
    ao = -a
    d1 = float(_NP_DOT(ab, ao))
    d2 = float(_NP_DOT(ac, ao))
    if d1 <= 0.0 and d2 <= 0.0:
        return a.copy(), [0], [1.0]
    bo = -b
    d3 = float(_NP_DOT(ab, bo))
    d4 = float(_NP_DOT(ac, bo))
    if d3 >= 0.0 and d4 <= d3:
        return b.copy(), [1], [1.0]
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab, [0, 1], [1.0 - v, v]
    co = -c
    d5 = float(_NP_DOT(ab, co))
    d6 = float(_NP_DOT(ac, co))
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
        best_q, best_keep, best_w = _cp_segment(a, b)
        best_d2 = float(_NP_DOT(best_q, best_q))
        for p0, p1, idx_map in ((a, c, (0, 2)), (b, c, (1, 2))):
            q_e, k_e, w_e = _cp_segment(p0, p1)
            d2_e = float(_NP_DOT(q_e, q_e))
            if d2_e < best_d2:
                best_q = q_e
                best_d2 = d2_e
                best_keep = [idx_map[m] for m in k_e]
                best_w = w_e
        return best_q, best_keep, best_w
    den = 1.0 / denom
    v = vb * den
    w = vc * den
    return a + v * ab + w * ac, [0, 1, 2], [1.0 - v - w, v, w]


def _cp_tetra(pts: List[np.ndarray]) -> Tuple[Optional[np.ndarray], List[int], List[float]]:
    best_p: Optional[np.ndarray] = None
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
            q, keep, w = _cp_triangle(pi, pj, pk)
            d2 = float(_NP_DOT(q, q))
            if d2 < best_d2:
                best_p = q
                best_d2 = d2
                best_k = [[i, j, k][m] for m in keep]
                best_w = w
    if inside or best_p is None or best_d2 <= 1e-30:
        return None, best_k, best_w
    return best_p, best_k, best_w


def _spg_polish(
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
    px, py, pz = _proj_cyl_a(qx, qy, qz, r_a, h_a)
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
        sa = _sup_pt_a(nx, ny, nz, r_a, h_a)
        sb = _sup_pt_b(-nx, -ny, -nz, dx, dy, dz, c, s, r_b, h_b)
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
            tx, ty, tz = _proj_cyl_b(
                qx - step * gx, qy - step * gy, qz - step * gz, dx, dy, dz, c, s, r_b, h_b
            )
            tpx, tpy, tpz = _proj_cyl_a(tx, ty, tz, r_a, h_a)
            tgx, tgy, tgz = tx - tpx, ty - tpy, tz - tpz
            if 0.5 * (tgx * tgx + tgy * tgy + tgz * tgz) < f_cur:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            tx, ty, tz = _proj_cyl_b(px, py, pz, dx, dy, dz, c, s, r_b, h_b)
            tpx, tpy, tpz = _proj_cyl_a(tx, ty, tz, r_a, h_a)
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


def _dual_phi(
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
    """Exact certified separating-plane dual lower bound ``Phi(n) <= dist(C_A, C_B)``."""
    norm = _HYPOT(nx, ny, nz)
    if norm <= 1e-300:
        return -float("inf")
    ux, uy, uz = nx / norm, ny / norm, nz / norm
    pa = h_a * abs(ux) + r_a * _HYPOT(uy, uz)
    nb_ax = c * ux + s * uy
    nb_rad = _HYPOT(-s * ux + c * uy, uz)
    pb = h_b * abs(nb_ax) + r_b * nb_rad
    return (ux * dx + uy * dy + uz * dz) - pa - pb


def _disk_to_std_cyl(
    x0x: float,
    x0y: float,
    x0z: float,
    v1x: float,
    v1y: float,
    r_disk: float,
    r_cyl: float,
    h_cyl: float,
) -> Tuple[float, Tuple[float, float, float], Tuple[float, float, float], List[Tuple[float, float, float]]]:
    """Exact minimum Euclidean distance from 2D circular disk
    ``D = {x0 + u*(v1x, v1y, 0) + v*(0, 0, 1) : u^2 + v^2 <= r_disk^2}``
    to standard cylinder ``C = [-h_cyl, h_cyl] x {y^2 + z^2 <= r_cyl^2}``.

    Analytically eliminates ``v`` to reduce to a 1D smooth convex problem on
    ``u in [-r_disk, +r_disk]``, solved to float64 precision via monotone
    derivative bisection in ``theta in [0, pi]`` (``u = -r_disk * cos(theta)``).
    """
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

    # 1. Exact signed overlap test on axial-feasible slice I_ax = [-r_disk, r_disk] cap {|x0x + u*v1x| <= h_cyl}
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

    # 2. Exact disjoint minimum of 0.5 * dist(q(u, v*(u)), C)^2 over [-r_disk, +r_disk]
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


def _cylinder_pair_distance_intrinsic(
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
    """Exact certified primal-dual bounds ``(lb, ub)`` on the minimum Euclidean
    distance between two non-parallel finite right circular cylinders in their
    SE(3)-invariant intrinsic orthonormal frame.

    Cylinder A: center (0, 0, 0), axis (1, 0, 0), radius r_a, half-height h_a.
    Cylinder B: center (dx, dy, dz), axis (c, s, 0) with c >= 0, s > 0, radius r_b, half-height h_b.
    """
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

    # Stage 0a: Exact analytical skew-axes interior closest point (lateral-lateral & interior overlap)
    tb_star = -dy / s
    ta_star = dx + tb_star * c
    if abs(ta_star) <= h_a and abs(tb_star) <= h_b:
        if dz <= r_a + r_b:
            z0 = 0.5 * (max(-r_a, dz - r_b) + min(r_a, dz + r_b))
            p_int = (ta_star, 0.0, z0)
            q_int = _proj_cyl_b(p_int[0], p_int[1], p_int[2], dx, dy, dz, c, s, r_b, h_b)
            d_int = _HYPOT(q_int[0] - p_int[0], q_int[1] - p_int[1], q_int[2] - p_int[2])
            _upd(d_int, p_int, q_int)
        else:
            p_int = (ta_star, 0.0, r_a)
            q_int = (dx + tb_star * c, dy + tb_star * s, dz - r_b)
            d_int = _HYPOT(q_int[0] - p_int[0], q_int[1] - p_int[1], q_int[2] - p_int[2])
            _upd(d_int, p_int, q_int)

    if best_u <= _CYL_OVERLAP_TOL_MM:
        return 0.0, 0.0

    # Stage 0b: Symmetric exact 1D-reduced end-cap disk vs cylinder subproblems
    # Disks D_B^-, D_B^+ vs Cylinder A
    for sig in (-1.0, 1.0):
        d_db, q_db, p_db, es_db = _disk_to_std_cyl(
            dx + sig * h_b * c, dy + sig * h_b * s, dz, -s, c, r_b, r_a, h_a
        )
        _upd(d_db, p_db, q_db)
        if best_u <= _CYL_OVERLAP_TOL_MM:
            return 0.0, 0.0
        cand_normals.extend(es_db)

    # Disks D_A^-, D_A^+ vs Cylinder B (in Cylinder B's orthonormal local frame)
    dpx = -(dx * c + dy * s)
    dpy = dx * s - dy * c
    dpz = -dz
    for sig in (-1.0, 1.0):
        d_da, p_loc, q_loc, es_loc = _disk_to_std_cyl(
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
        lb = _dual_phi(nn[0], nn[1], nn[2], r_a, h_a, r_b, h_b, dx, dy, dz, c, s)
        if lb > best_l:
            best_l = lb
    best_l = max(0.0, min(best_l, best_u))
    if best_u - best_l <= 1e-13 * max(1.0, best_u):
        return _clean_zero(best_l), _clean_zero(best_u)

    # Stage 1 (defensive fallback): SPG polish from Stage 0 best witness
    best_u, best_l, best_q, _ = _spg_polish(
        best_q, r_a, h_a, r_b, h_b, dx, dy, dz, c, s, best_u, best_l, 60
    )
    if best_u <= _CYL_OVERLAP_TOL_MM:
        return 0.0, 0.0
    best_l = max(0.0, min(best_l, best_u))
    if best_u - best_l <= 1e-13 * max(1.0, best_u):
        return _clean_zero(best_l), _clean_zero(best_u)

    # Stage 2 (defensive fallback): Exact GJK on K = B - A seeded from best witness pair
    def _sup(vx: float, vy: float, vz: float) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        bx, by, bz = _sup_pt_b(vx, vy, vz, dx, dy, dz, c, s, r_b, h_b)
        ax, ay, az = _sup_pt_a(-vx, -vy, -vz, r_a, h_a)
        return _NP_ARRAY([bx - ax, by - ay, bz - az], dtype=_NP_FLOAT64), (bx, by, bz)

    p_best = _proj_cyl_a(best_q[0], best_q[1], best_q[2], r_a, h_a)
    v = _NP_ARRAY(
        [best_q[0] - p_best[0], best_q[1] - p_best[1], best_q[2] - p_best[2]],
        dtype=_NP_FLOAT64,
    )
    w0, b0 = _sup(-float(v[0]), -float(v[1]), -float(v[2]))
    simp_w: List[np.ndarray] = [v.copy(), w0]
    simp_b: List[Tuple[float, float, float]] = [best_q, b0]
    v, keep, weights = _cp_segment(simp_w[0], simp_w[1])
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
        lb_phi = _dual_phi(float(v[0]), float(v[1]), float(v[2]), r_a, h_a, r_b, h_b, dx, dy, dz, c, s)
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
            v, keep, weights = _cp_segment(simp_w[0], simp_w[1])
        elif n_s == 3:
            v, keep, weights = _cp_triangle(simp_w[0], simp_w[1], simp_w[2])
        else:
            vq, keep, weights = _cp_tetra(simp_w)
            if vq is None:
                return 0.0, 0.0
            v = vq
        simp_w = [simp_w[i] for i in keep]
        simp_b = [simp_b[i] for i in keep]

    # Stage 3: Final SPG polish retaining BOTH lower and upper bounds
    best_u, best_l, _, g_fin = _spg_polish(
        best_q, r_a, h_a, r_b, h_b, dx, dy, dz, c, s, best_u, best_l, 60
    )
    if best_u <= _CYL_OVERLAP_TOL_MM:
        return 0.0, 0.0
    lb_fin = _dual_phi(g_fin[0], g_fin[1], g_fin[2], r_a, h_a, r_b, h_b, dx, dy, dz, c, s)
    if lb_fin > best_l:
        best_l = lb_fin
    best_l = max(0.0, min(best_l, best_u))
    return _clean_zero(best_l), _clean_zero(best_u)


def _compute_pair_clearance_raw(
    c_a: Tuple[float, float, float],
    u_a: Tuple[float, float, float],
    r_a: float,
    h_a_full: float,
    c_b: Tuple[float, float, float],
    u_b: Tuple[float, float, float],
    r_b: float,
    h_b_full: float,
) -> Tuple[float, float, float, float, bool, bool]:
    """Return ``(center_dist_mm, inter_axis_angle_deg, clearance_lb_mm, clearance_ub_mm, overlapping, certified)``."""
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

    # Build cancellation-free SE(3)-invariant orthonormal basis (e1, e2, e3)
    # directly from cross = u_a x u_b_al, re-orthogonalized against e1 = u_a.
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
    lb, ub = _cylinder_pair_distance_intrinsic(
        r_a, h_a, r_b, h_b, dx, dy, dz, c_int, s_int
    )
    lb = _clean_zero(max(0.0, min(lb, ub)))
    ub = _clean_zero(max(0.0, ub))
    certified = (ub - lb) <= _CERT_REL_TOL * max(1.0, ub)
    # Fail closed on ambiguous contact: non-overlap requires a certified positive lower bound.
    overlapping = (ub <= _CYL_OVERLAP_TOL_MM) or (lb <= _CYL_OVERLAP_TOL_MM)
    if overlapping:
        return center_dist, angle_deg, 0.0, 0.0 if ub <= _CYL_OVERLAP_TOL_MM else ub, True, certified
    return center_dist, angle_deg, lb, ub, False, certified


def compute_cylinder_pair_wall_clearance_mm(
    housing_a: GuideSleeveHousingSpec,
    housing_b: GuideSleeveHousingSpec,
) -> float:
    """Compute exact continuous 3D minimum outer-housing wall clearance (mm)
    between two sleeve housings over ``[-sleeve_height/2, +sleeve_height/2]``."""
    da = _validate_housing_spec_raw(housing_a, "housing_a")
    db = _validate_housing_spec_raw(housing_b, "housing_b")
    ua = _safe_unit_vec3(da["axis_lps"], "housing_a.axis_lps")  # type: ignore[arg-type]
    ub = _safe_unit_vec3(db["axis_lps"], "housing_b.axis_lps")  # type: ignore[arg-type]
    _, _, clearance_lb, _, _, _ = _compute_pair_clearance_raw(
        da["center_lps"],  # type: ignore[arg-type]
        ua,
        da["outer_housing_radius_mm"],  # type: ignore[arg-type]
        da["sleeve_height_mm"],  # type: ignore[arg-type]
        db["center_lps"],  # type: ignore[arg-type]
        ub,
        db["outer_housing_radius_mm"],  # type: ignore[arg-type]
        db["sleeve_height_mm"],  # type: ignore[arg-type]
    )
    return clearance_lb


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/resin defaults)
# =============================================================================


def _validate_resin_spec_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _RESIN_FIELDS,
            label="resin",
            expected_type=GuideResinMechanicsSpec,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None
    _guard_identifier(raw["resin_code"], "resin_code")
    e_mpa = _require_exact_float(raw["flexural_modulus_mpa"], "flexural_modulus_mpa")
    sig_mpa = _require_exact_float(raw["flexural_strength_mpa"], "flexural_strength_mpa")
    if not (0.0 < e_mpa <= _MAX_MODULUS_MPA):
        raise GuideBridgeStrengthError("flexural_modulus_mpa: OUT_OF_RANGE")
    if not (0.0 < sig_mpa <= _MAX_STRENGTH_MPA):
        raise GuideBridgeStrengthError("flexural_strength_mpa: OUT_OF_RANGE")
    return raw


def _validate_housing_spec_raw(obj: object, label: str = "housing") -> Dict[str, object]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _HOUSING_FIELDS,
            label=label,
            expected_type=GuideSleeveHousingSpec,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None
    _guard_identifier(raw["site_id"], f"{label}.site_id")
    _require_exact_vec3(raw["center_lps"], f"{label}.center_lps", max_abs=_MAX_COORD_MM)
    ax = _require_exact_vec3(raw["axis_lps"], f"{label}.axis_lps", max_abs=None)
    _safe_unit_vec3(ax, f"{label}.axis_lps")
    rad = _require_exact_float(raw["outer_housing_radius_mm"], f"{label}.outer_housing_radius_mm")
    hgt = _require_exact_float(raw["sleeve_height_mm"], f"{label}.sleeve_height_mm")
    reach = _require_exact_float(raw["drill_reach_to_apex_mm"], f"{label}.drill_reach_to_apex_mm")
    if not (0.0 < rad <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError(f"{label}.outer_housing_radius_mm: OUT_OF_RANGE")
    if not (0.0 < hgt <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError(f"{label}.sleeve_height_mm: OUT_OF_RANGE")
    if not (0.0 < reach <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError(f"{label}.drill_reach_to_apex_mm: OUT_OF_RANGE")
    return raw


def _validate_wing_spec_raw(obj: object, label: str = "wing") -> Dict[str, object]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _WING_FIELDS,
            label=label,
            expected_type=DistalCantileverWingSpec,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None
    _guard_identifier(raw["wing_id"], f"{label}.wing_id")
    anc = _require_exact_vec3(raw["anchor_fulcrum_lps"], f"{label}.anchor_fulcrum_lps", max_abs=_MAX_COORD_MM)
    lod = _require_exact_vec3(raw["loaded_sleeve_lps"], f"{label}.loaded_sleeve_lps", max_abs=_MAX_COORD_MM)
    span = _HYPOT(lod[0] - anc[0], lod[1] - anc[1], lod[2] - anc[2])
    if not _ISFINITE(span) or span <= _MIN_WING_SPAN_MM:
        raise GuideBridgeStrengthError(f"{label}: DEGENERATE_CANTILEVER_SPAN")
    width = _require_exact_float(raw["wing_width_mm"], f"{label}.wing_width_mm")
    thick = _require_exact_float(raw["wing_thickness_mm"], f"{label}.wing_thickness_mm")
    load = _require_exact_float(raw["axial_drill_load_n"], f"{label}.axial_drill_load_n")
    teeth = _require_exact_int(raw["supporting_tooth_count"], f"{label}.supporting_tooth_count")
    _require_exact_bool(raw["has_mucosa_stop_or_pin"], f"{label}.has_mucosa_stop_or_pin")
    if not (0.0 < width <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError(f"{label}.wing_width_mm: OUT_OF_RANGE")
    if not (0.0 < thick <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError(f"{label}.wing_thickness_mm: OUT_OF_RANGE")
    if not (0.0 < load <= _MAX_LOAD_N):
        raise GuideBridgeStrengthError(f"{label}.axial_drill_load_n: OUT_OF_RANGE")
    if not (0 <= teeth <= _MAX_SUPPORT_TEETH):
        raise GuideBridgeStrengthError(f"{label}.supporting_tooth_count: OUT_OF_RANGE")
    return raw


def _validate_thresholds_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=GuideBridgeStrengthThresholds,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None
    min_wall = _require_exact_float(raw["min_inter_sleeve_bridge_wall_mm"], "min_inter_sleeve_bridge_wall_mm")
    max_span = _require_exact_float(raw["max_cantilever_wing_span_mm"], "max_cantilever_wing_span_mm")
    max_defl = _require_exact_float(raw["max_wing_deflection_mm"], "max_wing_deflection_mm")
    max_apex = _require_exact_float(raw["max_induced_apical_error_mm"], "max_induced_apical_error_mm")
    max_sr = _require_exact_float(raw["max_wing_bending_stress_ratio"], "max_wing_bending_stress_ratio")
    min_teeth = _require_exact_int(raw["min_supporting_teeth_for_free_end"], "min_supporting_teeth_for_free_end")
    if not (0.0 < min_wall <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError("min_inter_sleeve_bridge_wall_mm: OUT_OF_RANGE")
    if not (0.0 < max_span <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError("max_cantilever_wing_span_mm: OUT_OF_RANGE")
    if not (0.0 < max_defl <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError("max_wing_deflection_mm: OUT_OF_RANGE")
    if not (0.0 < max_apex <= _MAX_GEOM_SIZE_MM):
        raise GuideBridgeStrengthError("max_induced_apical_error_mm: OUT_OF_RANGE")
    if not (0.0 < max_sr <= _MAX_STRESS_RATIO_THR):
        raise GuideBridgeStrengthError("max_wing_bending_stress_ratio: OUT_OF_RANGE")
    if not (0 <= min_teeth <= _MAX_SUPPORT_TEETH):
        raise GuideBridgeStrengthError("min_supporting_teeth_for_free_end: OUT_OF_RANGE")
    return raw


def _validate_pair_meas_raw(obj: object, label: str = "per_pair") -> Dict[str, object]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _PAIR_MEAS_FIELDS,
            label=label,
            expected_type=InterSleeveBridgePairMeasurement,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None
    _guard_identifier(raw["site_id_a"], f"{label}.site_id_a")
    _guard_identifier(raw["site_id_b"], f"{label}.site_id_b")
    cd = _require_exact_float(raw["center_distance_mm"], f"{label}.center_distance_mm")
    ang = _require_exact_float(raw["inter_axis_angle_deg"], f"{label}.inter_axis_angle_deg")
    clr = _require_exact_float(raw["bridge_wall_clearance_mm"], f"{label}.bridge_wall_clearance_mm")
    ov = _require_exact_bool(raw["housings_overlapping"], f"{label}.housings_overlapping")
    _require_exact_bool(raw["passed_bridge_wall"], f"{label}.passed_bridge_wall")
    if cd < 0.0 or clr < 0.0 or not (0.0 <= ang <= 90.0 + 1e-9):
        raise GuideBridgeStrengthError(f"{label}: METRIC_OUT_OF_RANGE")
    if ov and clr != 0.0:
        raise GuideBridgeStrengthError(f"{label}: OVERLAP_CLEARANCE_MISMATCH")
    return raw


def _validate_wing_meas_raw(obj: object, label: str = "per_wing") -> Dict[str, object]:
    try:
        raw = _VALIDATE_STRICT_DC(
            obj,
            _WING_MEAS_FIELDS,
            label=label,
            expected_type=CantileverWingMeasurement,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None
    _guard_identifier(raw["wing_id"], f"{label}.wing_id")
    for k in (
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
        v = _require_exact_float(raw[k], f"{label}.{k}")
        if v <= 0.0:
            raise GuideBridgeStrengthError(f"{label}.{k}: MUST_BE_POSITIVE")
    teeth = _require_exact_int(raw["supporting_tooth_count"], f"{label}.supporting_tooth_count")
    if not (0 <= teeth <= _MAX_SUPPORT_TEETH):
        raise GuideBridgeStrengthError(f"{label}.supporting_tooth_count: OUT_OF_RANGE")
    _require_exact_bool(raw["has_mucosa_stop_or_pin"], f"{label}.has_mucosa_stop_or_pin")
    _require_exact_bool(raw["support_adequate"], f"{label}.support_adequate")
    _require_exact_bool(raw["passed_wing"], f"{label}.passed_wing")
    return raw


@dataclass(frozen=True)
class GuideResinMechanicsSpec:
    """Explicit surgical guide resin mechanical properties (zero hardcoded defaults)."""

    resin_code: str
    flexural_modulus_mpa: float
    flexural_strength_mpa: float

    def __post_init__(self) -> None:
        if type(self) is not GuideResinMechanicsSpec:
            raise GuideBridgeStrengthError("resin: SUBCLASS_FORBIDDEN")
        code = _guard_identifier(self.resin_code, "resin_code")
        e_mpa = _coerce_finite_float(self.flexural_modulus_mpa, "flexural_modulus_mpa")
        sig_mpa = _coerce_finite_float(self.flexural_strength_mpa, "flexural_strength_mpa")
        object.__setattr__(self, "resin_code", code)
        object.__setattr__(self, "flexural_modulus_mpa", e_mpa)
        object.__setattr__(self, "flexural_strength_mpa", sig_mpa)
        _validate_resin_spec_raw(self)

    def validate(self) -> None:
        _validate_resin_spec_raw(self)


@dataclass(frozen=True)
class GuideSleeveHousingSpec:
    """Outer sleeve housing cylinder geometry in ``CBCT_LPS`` (mm)."""

    site_id: str
    center_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    outer_housing_radius_mm: float
    sleeve_height_mm: float
    drill_reach_to_apex_mm: float

    def __post_init__(self) -> None:
        if type(self) is not GuideSleeveHousingSpec:
            raise GuideBridgeStrengthError("housing: SUBCLASS_FORBIDDEN")
        sid = _guard_identifier(self.site_id, "site_id")
        ctr = _coerce_vec3(self.center_lps, "center_lps", max_abs=_MAX_COORD_MM)
        ax = _coerce_vec3(self.axis_lps, "axis_lps", max_abs=None)
        rad = _coerce_finite_float(self.outer_housing_radius_mm, "outer_housing_radius_mm")
        hgt = _coerce_finite_float(self.sleeve_height_mm, "sleeve_height_mm")
        reach = _coerce_finite_float(self.drill_reach_to_apex_mm, "drill_reach_to_apex_mm")
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "center_lps", ctr)
        object.__setattr__(self, "axis_lps", ax)
        object.__setattr__(self, "outer_housing_radius_mm", rad)
        object.__setattr__(self, "sleeve_height_mm", hgt)
        object.__setattr__(self, "drill_reach_to_apex_mm", reach)
        _validate_housing_spec_raw(self)

    def validate(self) -> None:
        _validate_housing_spec_raw(self)


@dataclass(frozen=True)
class DistalCantileverWingSpec:
    """Unsupported distal free-end guide wing geometry, drill load & tooth/pin anchorage."""

    wing_id: str
    anchor_fulcrum_lps: Tuple[float, float, float]
    loaded_sleeve_lps: Tuple[float, float, float]
    wing_width_mm: float
    wing_thickness_mm: float
    axial_drill_load_n: float
    supporting_tooth_count: int
    has_mucosa_stop_or_pin: bool

    def __post_init__(self) -> None:
        if type(self) is not DistalCantileverWingSpec:
            raise GuideBridgeStrengthError("wing: SUBCLASS_FORBIDDEN")
        wid = _guard_identifier(self.wing_id, "wing_id")
        anc = _coerce_vec3(self.anchor_fulcrum_lps, "anchor_fulcrum_lps", max_abs=_MAX_COORD_MM)
        lod = _coerce_vec3(self.loaded_sleeve_lps, "loaded_sleeve_lps", max_abs=_MAX_COORD_MM)
        width = _coerce_finite_float(self.wing_width_mm, "wing_width_mm")
        thick = _coerce_finite_float(self.wing_thickness_mm, "wing_thickness_mm")
        load = _coerce_finite_float(self.axial_drill_load_n, "axial_drill_load_n")
        teeth = _coerce_exact_int(self.supporting_tooth_count, "supporting_tooth_count")
        stop = _require_exact_bool(self.has_mucosa_stop_or_pin, "has_mucosa_stop_or_pin")
        object.__setattr__(self, "wing_id", wid)
        object.__setattr__(self, "anchor_fulcrum_lps", anc)
        object.__setattr__(self, "loaded_sleeve_lps", lod)
        object.__setattr__(self, "wing_width_mm", width)
        object.__setattr__(self, "wing_thickness_mm", thick)
        object.__setattr__(self, "axial_drill_load_n", load)
        object.__setattr__(self, "supporting_tooth_count", teeth)
        object.__setattr__(self, "has_mucosa_stop_or_pin", stop)
        _validate_wing_spec_raw(self)

    def validate(self) -> None:
        _validate_wing_spec_raw(self)


@dataclass(frozen=True)
class GuideBridgeStrengthThresholds:
    """Explicit structural bridge wall & cantilever wing acceptance thresholds (zero defaults)."""

    min_inter_sleeve_bridge_wall_mm: float
    max_cantilever_wing_span_mm: float
    max_wing_deflection_mm: float
    max_induced_apical_error_mm: float
    max_wing_bending_stress_ratio: float
    min_supporting_teeth_for_free_end: int

    def __post_init__(self) -> None:
        if type(self) is not GuideBridgeStrengthThresholds:
            raise GuideBridgeStrengthError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "min_inter_sleeve_bridge_wall_mm",
            _coerce_finite_float(self.min_inter_sleeve_bridge_wall_mm, "min_inter_sleeve_bridge_wall_mm"),
        )
        object.__setattr__(
            self,
            "max_cantilever_wing_span_mm",
            _coerce_finite_float(self.max_cantilever_wing_span_mm, "max_cantilever_wing_span_mm"),
        )
        object.__setattr__(
            self,
            "max_wing_deflection_mm",
            _coerce_finite_float(self.max_wing_deflection_mm, "max_wing_deflection_mm"),
        )
        object.__setattr__(
            self,
            "max_induced_apical_error_mm",
            _coerce_finite_float(self.max_induced_apical_error_mm, "max_induced_apical_error_mm"),
        )
        object.__setattr__(
            self,
            "max_wing_bending_stress_ratio",
            _coerce_finite_float(self.max_wing_bending_stress_ratio, "max_wing_bending_stress_ratio"),
        )
        object.__setattr__(
            self,
            "min_supporting_teeth_for_free_end",
            _coerce_exact_int(self.min_supporting_teeth_for_free_end, "min_supporting_teeth_for_free_end"),
        )
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class InterSleeveBridgePairMeasurement:
    """Exact pairwise 3D inter-sleeve outer-housing wall clearance telemetry."""

    site_id_a: str
    site_id_b: str
    center_distance_mm: float
    inter_axis_angle_deg: float
    bridge_wall_clearance_mm: float
    housings_overlapping: bool
    passed_bridge_wall: bool

    def __post_init__(self) -> None:
        if type(self) is not InterSleeveBridgePairMeasurement:
            raise GuideBridgeStrengthError("per_pair: SUBCLASS_FORBIDDEN")
        _validate_pair_meas_raw(self)

    def validate(self) -> None:
        _validate_pair_meas_raw(self)


@dataclass(frozen=True)
class CantileverWingMeasurement:
    """Exact per-wing Euler-Bernoulli flexural deflection, apical error & bending stress telemetry."""

    wing_id: str
    cantilever_span_mm: float
    moment_of_inertia_mm4: float
    section_modulus_mm3: float
    tip_deflection_mm: float
    bending_slope_rad: float
    bending_slope_deg: float
    max_drill_reach_mm: float
    induced_apical_error_mm: float
    bending_stress_mpa: float
    bending_stress_ratio: float
    supporting_tooth_count: int
    has_mucosa_stop_or_pin: bool
    support_adequate: bool
    passed_wing: bool

    def __post_init__(self) -> None:
        if type(self) is not CantileverWingMeasurement:
            raise GuideBridgeStrengthError("per_wing: SUBCLASS_FORBIDDEN")
        _validate_wing_meas_raw(self)

    def validate(self) -> None:
        _validate_wing_meas_raw(self)


def _validate_qc_impl(qc_obj: object) -> Dict[str, Any]:
    """Private module-bound validator immune to ``GuideBridgeStrengthQC.validate`` monkeypatching."""
    try:
        raw = _VALIDATE_STRICT_DC(
            qc_obj,
            _QC_FIELDS,
            label="guide_bridge_strength_qc",
            expected_type=GuideBridgeStrengthQC,
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None

    _guard_identifier(raw["case_id"], "case_id")
    resin_raw = _validate_resin_spec_raw(raw["resin"])
    thr_raw = _validate_thresholds_raw(raw["thresholds"])

    raw_housings = raw["housings"]
    if type(raw_housings) is not tuple or len(raw_housings) < 1 or len(raw_housings) > _MAX_HOUSINGS:
        raise GuideBridgeStrengthError("housings: INVALID_TUPLE_OR_COUNT")
    housing_dicts: List[Dict[str, object]] = []
    seen_site_keys: set[str] = set()
    for idx, h in enumerate(raw_housings):
        hd = _validate_housing_spec_raw(h, f"housings[{idx}]")
        ckey = _canonical_id_key(hd["site_id"])  # type: ignore[arg-type]
        if ckey in seen_site_keys:
            raise GuideBridgeStrengthError("housings: DUPLICATE_SITE_ID")
        seen_site_keys.add(ckey)
        housing_dicts.append(hd)

    raw_wings = raw["wings"]
    if type(raw_wings) is not tuple or len(raw_wings) > _MAX_WINGS:
        raise GuideBridgeStrengthError("wings: INVALID_TUPLE_OR_COUNT")
    if len(raw_housings) < 2 and len(raw_wings) == 0:
        raise GuideBridgeStrengthError("inputs: NO_BRIDGE_PAIRS_OR_WINGS_TO_EVALUATE")
    wing_dicts: List[Dict[str, object]] = []
    seen_wing_keys: set[str] = set()
    for idx, w in enumerate(raw_wings):
        wd = _validate_wing_spec_raw(w, f"wings[{idx}]")
        ckey = _canonical_id_key(wd["wing_id"])  # type: ignore[arg-type]
        if ckey in seen_wing_keys:
            raise GuideBridgeStrengthError("wings: DUPLICATE_WING_ID")
        seen_wing_keys.add(ckey)
        wing_dicts.append(wd)

    raw_per_pair = raw["per_pair"]
    if type(raw_per_pair) is not tuple:
        raise GuideBridgeStrengthError("per_pair: INVALID_TUPLE")
    pair_dicts: List[Dict[str, object]] = [
        _validate_pair_meas_raw(pm, f"per_pair[{idx}]") for idx, pm in enumerate(raw_per_pair)
    ]

    raw_per_wing = raw["per_wing"]
    if type(raw_per_wing) is not tuple:
        raise GuideBridgeStrengthError("per_wing: INVALID_TUPLE")
    wing_meas_dicts: List[Dict[str, object]] = [
        _validate_wing_meas_raw(wm, f"per_wing[{idx}]") for idx, wm in enumerate(raw_per_wing)
    ]

    n_housings = _require_exact_int(raw["n_housings"], "n_housings")
    n_pairs = _require_exact_int(raw["n_housing_pairs"], "n_housing_pairs")
    n_wings = _require_exact_int(raw["n_wings"], "n_wings")
    max_reach = _require_exact_float(raw["max_drill_reach_mm"], "max_drill_reach_mm")

    try:
        reasons = _VALIDATE_CLOSED_REASONS(
            raw["failure_reasons"],
            GUIDE_BRIDGE_STRENGTH_FAILURE_REASON_SET,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise GuideBridgeStrengthError(str(exc)) from None

    status = raw["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise GuideBridgeStrengthError("status: INVALID_STATUS")
    passed = _require_exact_bool(raw["passed"], "passed")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise GuideBridgeStrengthError("frame: MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise GuideBridgeStrengthError("units: MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GuideBridgeStrengthError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GuideBridgeStrengthError("review_mode: MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise GuideBridgeStrengthError("requires_doctor_confirmation: MUST_BE_TRUE")
    if raw["phi_free"] is not True:
        raise GuideBridgeStrengthError("phi_free: MUST_BE_TRUE")
    if raw["mechanical_test_verified"] is not False:
        raise GuideBridgeStrengthError("mechanical_test_verified: MUST_BE_FALSE")

    # Full independent recomputation from persisted (resin, thresholds, housings, wings)
    exp = _compute_bridge_strength_core(resin_raw, housing_dicts, wing_dicts, thr_raw)

    if n_housings != exp["n_housings"] or n_pairs != exp["n_housing_pairs"] or n_wings != exp["n_wings"]:
        raise GuideBridgeStrengthError("counts: MISMATCH_RECOMPUTED")
    if not _float_matches(max_reach, exp["max_drill_reach_mm"]):
        raise GuideBridgeStrengthError("max_drill_reach_mm: MISMATCH_RECOMPUTED")

    for key in (
        "min_inter_sleeve_bridge_wall_mm",
        "max_cantilever_wing_span_mm",
        "max_wing_deflection_mm",
        "max_induced_apical_error_mm",
        "max_wing_bending_stress_ratio",
    ):
        actual_val = raw[key]
        exp_val = exp[key]
        if exp_val is None:
            if actual_val is not None:
                raise GuideBridgeStrengthError(f"{key}: MUST_BE_NONE")
        else:
            a_f = _require_exact_float(actual_val, key)
            if not _float_matches(a_f, exp_val):
                raise GuideBridgeStrengthError(f"{key}: MISMATCH_RECOMPUTED")

    actual_min_teeth = raw["min_wing_supporting_teeth"]
    exp_min_teeth = exp["min_wing_supporting_teeth"]
    if exp_min_teeth is None:
        if actual_min_teeth is not None:
            raise GuideBridgeStrengthError("min_wing_supporting_teeth: MUST_BE_NONE")
    else:
        if _require_exact_int(actual_min_teeth, "min_wing_supporting_teeth") != exp_min_teeth:
            raise GuideBridgeStrengthError("min_wing_supporting_teeth: MISMATCH_RECOMPUTED")

    exp_pairs = exp["per_pair"]
    if len(pair_dicts) != len(exp_pairs):
        raise GuideBridgeStrengthError("per_pair: LENGTH_MISMATCH")
    for idx, (ad, ep) in enumerate(zip(pair_dicts, exp_pairs)):
        ed = object.__getattribute__(ep, "__dict__")
        if (
            ad["site_id_a"] != ed["site_id_a"]
            or ad["site_id_b"] != ed["site_id_b"]
            or ad["housings_overlapping"] is not ed["housings_overlapping"]
            or ad["passed_bridge_wall"] is not ed["passed_bridge_wall"]
        ):
            raise GuideBridgeStrengthError(f"per_pair[{idx}]: MISMATCH_RECOMPUTED")
        for fk in ("center_distance_mm", "inter_axis_angle_deg", "bridge_wall_clearance_mm"):
            if not _float_matches(ad[fk], ed[fk]):  # type: ignore[arg-type]
                raise GuideBridgeStrengthError(f"per_pair[{idx}].{fk}: MISMATCH_RECOMPUTED")

    exp_wings = exp["per_wing"]
    if len(wing_meas_dicts) != len(exp_wings):
        raise GuideBridgeStrengthError("per_wing: LENGTH_MISMATCH")
    for idx, (ad, ew) in enumerate(zip(wing_meas_dicts, exp_wings)):
        ed = object.__getattribute__(ew, "__dict__")
        if (
            ad["wing_id"] != ed["wing_id"]
            or ad["supporting_tooth_count"] != ed["supporting_tooth_count"]
            or ad["has_mucosa_stop_or_pin"] is not ed["has_mucosa_stop_or_pin"]
            or ad["support_adequate"] is not ed["support_adequate"]
            or ad["passed_wing"] is not ed["passed_wing"]
        ):
            raise GuideBridgeStrengthError(f"per_wing[{idx}]: MISMATCH_RECOMPUTED")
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
            if not _float_matches(ad[fk], ed[fk]):  # type: ignore[arg-type]
                raise GuideBridgeStrengthError(f"per_wing[{idx}].{fk}: MISMATCH_RECOMPUTED")

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise GuideBridgeStrengthError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    return {
        "raw": raw,
        "resin": resin_raw,
        "thresholds": thr_raw,
        "per_pair": pair_dicts,
        "per_wing": wing_meas_dicts,
    }


@dataclass(frozen=True)
class GuideBridgeStrengthQC:
    """Self-verifying surgical guide bridge wall & distal cantilever wing QC report."""

    case_id: str
    resin: GuideResinMechanicsSpec
    thresholds: GuideBridgeStrengthThresholds
    housings: Tuple[GuideSleeveHousingSpec, ...]
    wings: Tuple[DistalCantileverWingSpec, ...]
    per_pair: Tuple[InterSleeveBridgePairMeasurement, ...]
    per_wing: Tuple[CantileverWingMeasurement, ...]
    n_housings: int
    n_housing_pairs: int
    n_wings: int
    max_drill_reach_mm: float
    min_inter_sleeve_bridge_wall_mm: Optional[float]
    max_cantilever_wing_span_mm: Optional[float]
    max_wing_deflection_mm: Optional[float]
    max_induced_apical_error_mm: Optional[float]
    max_wing_bending_stress_ratio: Optional[float]
    min_wing_supporting_teeth: Optional[int]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True
    mechanical_test_verified: bool = False

    def __post_init__(self) -> None:
        if type(self) is not GuideBridgeStrengthQC:
            raise GuideBridgeStrengthError("guide_bridge_strength_qc: SUBCLASS_FORBIDDEN")
        _validate_qc_impl(self)

    def validate(self) -> None:
        _validate_qc_impl(self)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize a validated report to a strictly PHI-free, ``allow_nan=False`` JSON dict."""
        snap = _validate_qc_impl(self)
        raw = snap["raw"]
        r_d = snap["resin"]
        t_d = snap["thresholds"]
        pair_dicts = snap["per_pair"]
        wing_dicts = snap["per_wing"]
        payload: Dict[str, Any] = {
            "case_id": raw["case_id"],
            "frame": raw["frame"],
            "units": raw["units"],
            "status": raw["status"],
            "passed": raw["passed"],
            "failure_reasons": list(raw["failure_reasons"]),
            "n_housings": raw["n_housings"],
            "n_housing_pairs": raw["n_housing_pairs"],
            "n_wings": raw["n_wings"],
            "max_drill_reach_mm": raw["max_drill_reach_mm"],
            "min_inter_sleeve_bridge_wall_mm": raw["min_inter_sleeve_bridge_wall_mm"],
            "max_cantilever_wing_span_mm": raw["max_cantilever_wing_span_mm"],
            "max_wing_deflection_mm": raw["max_wing_deflection_mm"],
            "max_induced_apical_error_mm": raw["max_induced_apical_error_mm"],
            "max_wing_bending_stress_ratio": raw["max_wing_bending_stress_ratio"],
            "min_wing_supporting_teeth": raw["min_wing_supporting_teeth"],
            "resin": {
                "resin_code": r_d["resin_code"],
                "flexural_modulus_mpa": r_d["flexural_modulus_mpa"],
                "flexural_strength_mpa": r_d["flexural_strength_mpa"],
            },
            "thresholds": {
                "min_inter_sleeve_bridge_wall_mm": t_d["min_inter_sleeve_bridge_wall_mm"],
                "max_cantilever_wing_span_mm": t_d["max_cantilever_wing_span_mm"],
                "max_wing_deflection_mm": t_d["max_wing_deflection_mm"],
                "max_induced_apical_error_mm": t_d["max_induced_apical_error_mm"],
                "max_wing_bending_stress_ratio": t_d["max_wing_bending_stress_ratio"],
                "min_supporting_teeth_for_free_end": t_d["min_supporting_teeth_for_free_end"],
            },
            "per_pair": [
                {
                    "site_id_a": pd["site_id_a"],
                    "site_id_b": pd["site_id_b"],
                    "center_distance_mm": pd["center_distance_mm"],
                    "inter_axis_angle_deg": pd["inter_axis_angle_deg"],
                    "bridge_wall_clearance_mm": pd["bridge_wall_clearance_mm"],
                    "housings_overlapping": pd["housings_overlapping"],
                    "passed_bridge_wall": pd["passed_bridge_wall"],
                }
                for pd in pair_dicts
            ],
            "per_wing": [
                {
                    "wing_id": wd["wing_id"],
                    "cantilever_span_mm": wd["cantilever_span_mm"],
                    "moment_of_inertia_mm4": wd["moment_of_inertia_mm4"],
                    "section_modulus_mm3": wd["section_modulus_mm3"],
                    "tip_deflection_mm": wd["tip_deflection_mm"],
                    "bending_slope_rad": wd["bending_slope_rad"],
                    "bending_slope_deg": wd["bending_slope_deg"],
                    "max_drill_reach_mm": wd["max_drill_reach_mm"],
                    "induced_apical_error_mm": wd["induced_apical_error_mm"],
                    "bending_stress_mpa": wd["bending_stress_mpa"],
                    "bending_stress_ratio": wd["bending_stress_ratio"],
                    "supporting_tooth_count": wd["supporting_tooth_count"],
                    "has_mucosa_stop_or_pin": wd["has_mucosa_stop_or_pin"],
                    "support_adequate": wd["support_adequate"],
                    "passed_wing": wd["passed_wing"],
                }
                for wd in wing_dicts
            ],
            "evidence_tier": raw["evidence_tier"],
            "review_mode": raw["review_mode"],
            "requires_doctor_confirmation": raw["requires_doctor_confirmation"],
            "phi_free": raw["phi_free"],
            "mechanical_test_verified": raw["mechanical_test_verified"],
        }
        try:
            _VALIDATE_CLEAN_PAYLOAD(
                payload,
                max_nodes=_MAX_PAYLOAD_NODES,
                allow_dicom_geometry_keys=False,
                allow_iso_utc=False,
            )
        except PhiF06GuardError as exc:
            raise GuideBridgeStrengthError(str(exc)) from None
        try:
            _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
        except (TypeError, ValueError):
            raise GuideBridgeStrengthError("payload: JSON_SERIALIZATION_FAILED") from None
        return payload


_RESIN_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideResinMechanicsSpec))
_HOUSING_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideSleeveHousingSpec))
_WING_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(DistalCantileverWingSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideBridgeStrengthThresholds))
_PAIR_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(InterSleeveBridgePairMeasurement))
_WING_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CantileverWingMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideBridgeStrengthQC))


# =============================================================================
# Core Mechanics & Bridge Clearance Computation
# =============================================================================


def _compute_bridge_strength_core(
    resin_raw: Dict[str, object],
    housing_dicts: List[Dict[str, object]],
    wing_dicts: List[Dict[str, object]],
    thr_raw: Dict[str, object],
) -> Dict[str, Any]:
    e_mpa: float = resin_raw["flexural_modulus_mpa"]  # type: ignore[assignment]
    sig_f_mpa: float = resin_raw["flexural_strength_mpa"]  # type: ignore[assignment]

    min_wall_thr: float = thr_raw["min_inter_sleeve_bridge_wall_mm"]  # type: ignore[assignment]
    max_span_thr: float = thr_raw["max_cantilever_wing_span_mm"]  # type: ignore[assignment]
    max_defl_thr: float = thr_raw["max_wing_deflection_mm"]  # type: ignore[assignment]
    max_apex_thr: float = thr_raw["max_induced_apical_error_mm"]  # type: ignore[assignment]
    max_sr_thr: float = thr_raw["max_wing_bending_stress_ratio"]  # type: ignore[assignment]
    min_teeth_thr: int = thr_raw["min_supporting_teeth_for_free_end"]  # type: ignore[assignment]

    wall_tol = _boundary_tol(min_wall_thr)
    span_tol = _boundary_tol(max_span_thr)
    defl_tol = _boundary_tol(max_defl_thr)
    apex_tol = _boundary_tol(max_apex_thr)
    sr_tol = _boundary_tol(max_sr_thr)

    # Canonical sorting guarantees strict permutation invariance across housings & wings.
    sorted_housings = sorted(
        housing_dicts,
        key=lambda hd: (_canonical_id_key(hd["site_id"]), hd["site_id"]),  # type: ignore[arg-type]
    )
    sorted_wings = sorted(
        wing_dicts,
        key=lambda wd: (_canonical_id_key(wd["wing_id"]), wd["wing_id"]),  # type: ignore[arg-type]
    )

    max_reach = max(float(hd["drill_reach_to_apex_mm"]) for hd in sorted_housings)  # type: ignore[arg-type]
    unit_axes = [
        _safe_unit_vec3(hd["axis_lps"], f"housing[{i}].axis_lps")  # type: ignore[arg-type]
        for i, hd in enumerate(sorted_housings)
    ]

    # 1. Exact continuous 3D cylinder-to-cylinder minimum inter-housing wall clearance
    pair_meas: List[InterSleeveBridgePairMeasurement] = []
    min_bridge_wall: Optional[float] = None
    bridge_wall_failed = False

    n_h = len(sorted_housings)
    for i in range(n_h):
        ha = sorted_housings[i]
        ua = unit_axes[i]
        for j in range(i + 1, n_h):
            hb = sorted_housings[j]
            ub = unit_axes[j]
            cd, ang, clr_lb, clr_ub, ov, certified = _compute_pair_clearance_raw(
                ha["center_lps"],  # type: ignore[arg-type]
                ua,
                ha["outer_housing_radius_mm"],  # type: ignore[arg-type]
                ha["sleeve_height_mm"],  # type: ignore[arg-type]
                hb["center_lps"],  # type: ignore[arg-type]
                ub,
                hb["outer_housing_radius_mm"],  # type: ignore[arg-type]
                hb["sleeve_height_mm"],  # type: ignore[arg-type]
            )
            # Fail closed: require non-overlapping, certified interval [clr_lb, clr_ub],
            # AND conservative lower bound >= cutoff (never pass an uncertified or straddling interval).
            cutoff = min_wall_thr - wall_tol
            ok_pair = (not ov) and certified and (clr_lb >= cutoff) and (clr_ub >= cutoff)
            clr = clr_lb
            if not ok_pair:
                bridge_wall_failed = True
            if min_bridge_wall is None or clr < min_bridge_wall:
                min_bridge_wall = clr
            pair_meas.append(
                InterSleeveBridgePairMeasurement(
                    site_id_a=ha["site_id"],  # type: ignore[arg-type]
                    site_id_b=hb["site_id"],  # type: ignore[arg-type]
                    center_distance_mm=cd,
                    inter_axis_angle_deg=ang,
                    bridge_wall_clearance_mm=clr,
                    housings_overlapping=ov,
                    passed_bridge_wall=ok_pair,
                )
            )

    # 2. Exact Euler-Bernoulli rectangular cantilever wing mechanics
    wing_meas: List[CantileverWingMeasurement] = []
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

    half_pi = _HALF_PI
    for wd in sorted_wings:
        anc: Tuple[float, float, float] = wd["anchor_fulcrum_lps"]  # type: ignore[assignment]
        lod: Tuple[float, float, float] = wd["loaded_sleeve_lps"]  # type: ignore[assignment]
        w_mm: float = wd["wing_width_mm"]  # type: ignore[assignment]
        t_mm: float = wd["wing_thickness_mm"]  # type: ignore[assignment]
        f_n: float = wd["axial_drill_load_n"]  # type: ignore[assignment]
        teeth: int = wd["supporting_tooth_count"]  # type: ignore[assignment]
        has_stop: bool = wd["has_mucosa_stop_or_pin"]  # type: ignore[assignment]

        span = _clean_zero(_HYPOT(lod[0] - anc[0], lod[1] - anc[1], lod[2] - anc[2]))
        inertia = _clean_zero((w_mm * t_mm * t_mm * t_mm) / 12.0)
        sec_mod = _clean_zero((w_mm * t_mm * t_mm) / 6.0)
        if not (_ISFINITE(inertia) and inertia > 0.0 and _ISFINITE(sec_mod) and sec_mod > 0.0):
            raise GuideBridgeStrengthError("wing_section: NON_POSITIVE_OR_OVERFLOW_SECTION_MODULUS")

        ei = e_mpa * inertia
        if not (_ISFINITE(ei) and ei > 0.0):
            raise GuideBridgeStrengthError("wing_stiffness: NON_POSITIVE_OR_OVERFLOW_EI")

        delta = _clean_zero((f_n * span * span * span) / (3.0 * ei))
        theta_rad = _clean_zero((f_n * span * span) / (2.0 * ei))
        theta_deg = _clean_zero(_DEGREES(theta_rad))
        lateral_apical = max_reach * _SIN(min(theta_rad, half_pi))
        err_apex = _clean_zero(_HYPOT(delta, lateral_apical))
        stress_mpa = _clean_zero((f_n * span) / sec_mod)
        stress_ratio = _clean_zero(stress_mpa / sig_f_mpa)

        for val_name, val in (
            ("tip_deflection_mm", delta),
            ("bending_slope_rad", theta_rad),
            ("bending_slope_deg", theta_deg),
            ("induced_apical_error_mm", err_apex),
            ("bending_stress_mpa", stress_mpa),
            ("bending_stress_ratio", stress_ratio),
        ):
            if not (_ISFINITE(val) and val > 0.0):
                raise GuideBridgeStrengthError(f"{val_name}: NON_FINITE_OR_NON_POSITIVE")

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

        wing_meas.append(
            CantileverWingMeasurement(
                wing_id=wd["wing_id"],  # type: ignore[arg-type]
                cantilever_span_mm=span,
                moment_of_inertia_mm4=inertia,
                section_modulus_mm3=sec_mod,
                tip_deflection_mm=delta,
                bending_slope_rad=theta_rad,
                bending_slope_deg=theta_deg,
                max_drill_reach_mm=max_reach,
                induced_apical_error_mm=err_apex,
                bending_stress_mpa=stress_mpa,
                bending_stress_ratio=stress_ratio,
                supporting_tooth_count=teeth,
                has_mucosa_stop_or_pin=has_stop,
                support_adequate=ok_support,
                passed_wing=(ok_span and ok_defl and ok_apex and ok_stress and ok_support),
            )
        )

    # Canonical failure reason list (exact closed enum order)
    reasons_list: List[str] = []
    if bridge_wall_failed:
        reasons_list.append("INTER_SLEEVE_BRIDGE_TOO_THIN")
    if span_failed:
        reasons_list.append("CANTILEVER_WING_SPAN_EXCEEDED")
    if defl_failed:
        reasons_list.append("CANTILEVER_WING_DEFLECTION_EXCEEDED")
    if apex_failed:
        reasons_list.append("INDUCED_APICAL_DEVIATION_EXCEEDED")
    if stress_failed:
        reasons_list.append("WING_BENDING_STRESS_EXCEEDED")
    if support_failed:
        reasons_list.append("INSUFFICIENT_FREE_END_SUPPORT")

    passed = len(reasons_list) == 0
    return {
        "n_housings": n_h,
        "n_housing_pairs": len(pair_meas),
        "n_wings": len(wing_meas),
        "max_drill_reach_mm": max_reach,
        "min_inter_sleeve_bridge_wall_mm": min_bridge_wall,
        "max_cantilever_wing_span_mm": max_span,
        "max_wing_deflection_mm": max_defl,
        "max_induced_apical_error_mm": max_apex,
        "max_wing_bending_stress_ratio": max_sr,
        "min_wing_supporting_teeth": min_teeth_obs,
        "per_pair": tuple(pair_meas),
        "per_wing": tuple(wing_meas),
        "failure_reasons": tuple(reasons_list),
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def evaluate_guide_bridge_strength_qc(
    resin: GuideResinMechanicsSpec,
    housings: Sequence[GuideSleeveHousingSpec],
    wings: Sequence[DistalCantileverWingSpec],
    *,
    thresholds: GuideBridgeStrengthThresholds,
    case_id: str = "GBS-46",
) -> GuideBridgeStrengthQC:
    """Evaluate surgical guide inter-sleeve resin bridge wall clearance & distal
    free-end cantilever wing flexural deflection / apical error / bending stress QC.

    All resin moduli, strengths, and acceptance thresholds MUST be explicitly supplied
    by the caller (zero hardcoded clinical or vendor defaults).
    """
    clean_case_id = _guard_identifier(case_id, "case_id")
    resin_raw = _validate_resin_spec_raw(resin)
    thr_raw = _validate_thresholds_raw(thresholds)

    if type(housings) not in (list, tuple):
        raise GuideBridgeStrengthError("housings: MUST_BE_EXACT_LIST_OR_TUPLE")
    if len(housings) < 1 or len(housings) > _MAX_HOUSINGS:
        raise GuideBridgeStrengthError("housings: INVALID_COUNT")
    if type(wings) not in (list, tuple):
        raise GuideBridgeStrengthError("wings: MUST_BE_EXACT_LIST_OR_TUPLE")
    if len(wings) > _MAX_WINGS:
        raise GuideBridgeStrengthError("wings: EXCEEDS_MAX_COUNT")
    if len(housings) < 2 and len(wings) == 0:
        raise GuideBridgeStrengthError("inputs: NO_BRIDGE_PAIRS_OR_WINGS_TO_EVALUATE")

    housing_pairs: List[Tuple[Tuple[str, str], GuideSleeveHousingSpec, Dict[str, object]]] = []
    seen_site_keys: set[str] = set()
    for idx, h in enumerate(housings):
        hd = _validate_housing_spec_raw(h, f"housings[{idx}]")
        sid: str = hd["site_id"]  # type: ignore[assignment]
        ckey = _canonical_id_key(sid)
        if ckey in seen_site_keys:
            raise GuideBridgeStrengthError("housings: DUPLICATE_SITE_ID")
        seen_site_keys.add(ckey)
        housing_pairs.append(((ckey, sid), h, hd))
    housing_pairs.sort(key=lambda item: item[0])

    wing_pairs: List[Tuple[Tuple[str, str], DistalCantileverWingSpec, Dict[str, object]]] = []
    seen_wing_keys: set[str] = set()
    for idx, w in enumerate(wings):
        wd = _validate_wing_spec_raw(w, f"wings[{idx}]")
        wid: str = wd["wing_id"]  # type: ignore[assignment]
        ckey = _canonical_id_key(wid)
        if ckey in seen_wing_keys:
            raise GuideBridgeStrengthError("wings: DUPLICATE_WING_ID")
        seen_wing_keys.add(ckey)
        wing_pairs.append(((ckey, wid), w, wd))
    wing_pairs.sort(key=lambda item: item[0])

    sorted_housing_objs = tuple(item[1] for item in housing_pairs)
    sorted_housing_dicts = [item[2] for item in housing_pairs]
    sorted_wing_objs = tuple(item[1] for item in wing_pairs)
    sorted_wing_dicts = [item[2] for item in wing_pairs]

    res = _compute_bridge_strength_core(resin_raw, sorted_housing_dicts, sorted_wing_dicts, thr_raw)

    return GuideBridgeStrengthQC(
        case_id=clean_case_id,
        resin=resin,
        thresholds=thresholds,
        housings=sorted_housing_objs,
        wings=sorted_wing_objs,
        per_pair=res["per_pair"],
        per_wing=res["per_wing"],
        n_housings=res["n_housings"],
        n_housing_pairs=res["n_housing_pairs"],
        n_wings=res["n_wings"],
        max_drill_reach_mm=res["max_drill_reach_mm"],
        min_inter_sleeve_bridge_wall_mm=res["min_inter_sleeve_bridge_wall_mm"],
        max_cantilever_wing_span_mm=res["max_cantilever_wing_span_mm"],
        max_wing_deflection_mm=res["max_wing_deflection_mm"],
        max_induced_apical_error_mm=res["max_induced_apical_error_mm"],
        max_wing_bending_stress_ratio=res["max_wing_bending_stress_ratio"],
        min_wing_supporting_teeth=res["min_wing_supporting_teeth"],
        status=res["status"],
        passed=res["passed"],
        failure_reasons=res["failure_reasons"],
    )
