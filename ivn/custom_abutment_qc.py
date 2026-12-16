"""V2-137 (BSP-M7-07 / BSP-M8-04): Custom Ti-Base / Hybrid Abutment Gingival Cuff Height,
Cement-Line Depth, Emergence-Flare & Anti-Rotation Indexing Clearance QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical or vendor tolerance defaults in ``CustomAbutmentThresholds``:
  every cement-depth, margin-exposure, chimney-retention, emergence-flare, indexing-clearance,
  and soft-tissue blanching limit MUST be supplied explicitly by the caller.
- Never claims clinical approval (``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``).
- 100% ``SE(3) 1000 mm`` invariant (< 1e-11) with scale-aware ULP boundary consistency
  (``1e-9 * max(1.0, abs(thr))``) and scaled-norm unit axis normalization safe on ``1e200``
  and subnormal ``1e-300`` vectors.
- Exact continuous 3D circumferential cement-margin elevation checking (exact 2D segment-triangle
  clipping & exact analytical circle-triangle arc extrema/integrals with 1D coronal upper envelope;
  zero vertex-only blind spots) and exact continuous transmucosal sulcus-wall radial blanching.
- Full fail-closed gingival mesh topology gate welding coincident vertices via ``SE(3)``-invariant
  ``cKDTree`` clustering prior to manifold, directed half-edge orientation, pinched-vertex,
  per-component signed-volume, and Möller self-intersection checks.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence as AbcSequence
from dataclasses import dataclass, fields as _dc_fields
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ivn.mesh_selfint import self_intersections as _mesh_self_intersections
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "CustomAbutmentError",
    "CUSTOM_ABUTMENT_FAILURE_REASONS",
    "CUSTOM_ABUTMENT_FAILURE_REASON_SET",
    "INDEXING_GEOMETRIES",
    "CustomAbutmentSpec",
    "CustomAbutmentThresholds",
    "CustomAbutmentQC",
    "evaluate_custom_abutment_qc",
]

# Bound module-load guard references so post-import monkeypatching on ivn.phi_f06_guard
# cannot weaken validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict

CUSTOM_ABUTMENT_FAILURE_REASONS: Tuple[str, ...] = (
    "CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL",
    "MARGIN_EXPOSED_SUPRAGINGIVAL",
    "CHIMNEY_RETENTION_TOO_SHORT",
    "EMERGENCE_FLARE_ANGLE_EXCEEDED",
    "INDEXING_CLEARANCE_OUT_OF_RANGE",
    "SOFT_TISSUE_OVERCOMPRESSION",
    "MESH_TOPOLOGY_INVALID",
    "NO_GINGIVAL_SURFACE_OVERLAP",
)
CUSTOM_ABUTMENT_FAILURE_REASON_SET: FrozenSet[str] = frozenset(CUSTOM_ABUTMENT_FAILURE_REASONS)

INDEXING_GEOMETRIES: FrozenSet[str] = frozenset(
    {
        "internal_hex",
        "conical_hex",
        "trilobe",
        "non_engaging",
    }
)

_MAX_COORD_MM = 1.0e100
_MAX_DIM_MM = 1.0e6
_MAX_FLARE_THRESHOLD_DEG = 90.0
_MAX_MARGIN_POINTS = 4096
_UNIT_TOL = 1e-6
_DEGEN_AREA_TOL = 1e-12
_WELD_TOL_MM = 1e-9
_CLIP_TOL_MM = 1e-11
_COVERAGE_COMPLETE_TOL = 1e-4
_BOUNDARY_REL_TOL = 1e-9
_REVERIFY_REL_TOL = 1e-9
_CORONAL_MIN_ABS_NZ = 1e-5
_SULCUS_WALL_MAX_ABS_NZ = 0.85

_INT_SCALAR_TYPES: FrozenSet[type] = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)
_REAL_SCALAR_TYPES: FrozenSet[type] = frozenset(
    set(_INT_SCALAR_TYPES)
    | {
        float,
        np.float16,
        np.float32,
        np.float64,
    }
)


class CustomAbutmentError(ValueError):
    """Fail-closed zero-echo domain error for custom abutment / Ti-base emergence QC."""


def _clean_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _boundary_tol(threshold: float) -> float:
    """Scale-aware ULP boundary consistency tolerance."""
    return _BOUNDARY_REL_TOL * max(1.0, abs(threshold))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _guard_identifier(value: object, field_name: str) -> str:
    try:
        return _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise CustomAbutmentError(str(exc)) from None


def _coerce_finite_float(
    value: object,
    label: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    """Accept exact built-in int/float or concrete NumPy real scalar; reject bool/subclasses/NaN/Inf/overflow."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or value is None:
        raise CustomAbutmentError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 0 or arr.dtype == bool or arr.dtype.kind == "b":  # type: ignore[union-attr]
            raise CustomAbutmentError(f"{label}: INVALID_NUMERIC_TYPE")
        item = arr.item()  # type: ignore[union-attr]
        vtype = type(item)
        if vtype is bool or vtype is np.bool_:
            raise CustomAbutmentError(f"{label}: INVALID_NUMERIC_TYPE")
        value = item
    if vtype not in _REAL_SCALAR_TYPES:
        raise CustomAbutmentError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise CustomAbutmentError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if type(out) is not float or not math.isfinite(out):
        raise CustomAbutmentError(f"{label}: NON_FINITE_NUMBER")
    if max_abs is not None and abs(out) > max_abs:
        raise CustomAbutmentError(f"{label}: MAGNITUDE_EXCEEDS_SAFE_BOUND")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise CustomAbutmentError(f"{label}: OUT_OF_VALID_DOMAIN")
    return _clean_zero(out)


def _require_exact_float(
    value: object,
    label: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise CustomAbutmentError(f"{label}: INVALID_FLOAT_FIELD")
    if max_abs is not None and abs(value) > max_abs:
        raise CustomAbutmentError(f"{label}: MAGNITUDE_EXCEEDS_SAFE_BOUND")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise CustomAbutmentError(f"{label}: OUT_OF_VALID_DOMAIN")
    return _clean_zero(value)


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise CustomAbutmentError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool ndarray of length 3 and return plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise CustomAbutmentError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == bool or arr.dtype.kind == "b":  # type: ignore[union-attr]
            raise CustomAbutmentError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]", max_abs=max_abs),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]", max_abs=max_abs),  # type: ignore[index]
        )
    raise CustomAbutmentError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise CustomAbutmentError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]", max_abs=max_abs),
        _require_exact_float(value[1], f"{label}[1]", max_abs=max_abs),
        _require_exact_float(value[2], f"{label}[2]", max_abs=max_abs),
    )


def _safe_unit_vec3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to ``1e200`` overflow and ``1e-300`` underflow."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise CustomAbutmentError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise CustomAbutmentError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise CustomAbutmentError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _coerce_margin_curve(raw: object) -> Tuple[Tuple[float, float, float], ...]:
    """Accept empty container or sequence/ndarray of >=3 finite 3D points (max _MAX_MARGIN_POINTS)."""
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise CustomAbutmentError("margin_curve_lps: INVALID_CONTAINER")
    rtype = type(raw)
    if rtype is np.ndarray:
        arr = raw
        if arr.dtype == bool or arr.dtype.kind == "b":  # type: ignore[union-attr]
            raise CustomAbutmentError("margin_curve_lps: BOOL_ARRAY_FORBIDDEN")
        if arr.size == 0 and arr.shape in ((0,), (0, 3)):  # type: ignore[union-attr]
            return ()
        if arr.ndim != 2 or arr.shape[1] != 3:  # type: ignore[union-attr]
            raise CustomAbutmentError("margin_curve_lps: EXPECTED_SHAPE_K_3")
        k = int(arr.shape[0])  # type: ignore[union-attr]
        if k < 3 or k > _MAX_MARGIN_POINTS:
            raise CustomAbutmentError("margin_curve_lps: POINT_COUNT_OUT_OF_RANGE")
        pts = tuple(_coerce_vec3(arr[i], f"margin_curve_lps[{i}]") for i in range(k))  # type: ignore[index]
        return pts
    if rtype not in (tuple, list):
        raise CustomAbutmentError("margin_curve_lps: EXPECTED_TUPLE_LIST_OR_NDARRAY")
    k = len(raw)  # type: ignore[arg-type]
    if k == 0:
        return ()
    if k < 3 or k > _MAX_MARGIN_POINTS:
        raise CustomAbutmentError("margin_curve_lps: POINT_COUNT_OUT_OF_RANGE")
    return tuple(_coerce_vec3(raw[i], f"margin_curve_lps[{i}]") for i in range(k))  # type: ignore[index]


def _build_orthonormal_frame(w_hat: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal frame ``(u_hat, v_hat, w_hat)``."""
    w = np.array(w_hat, dtype=np.float64)
    ax, ay, az = abs(w_hat[0]), abs(w_hat[1]), abs(w_hat[2])
    if ax <= ay and ax <= az:
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif ay <= az:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_raw = np.cross(helper, w)
    u_hat = np.array(_safe_unit_vec3((float(u_raw[0]), float(u_raw[1]), float(u_raw[2])), "frame_u"), dtype=np.float64)
    v_raw = np.cross(w, u_hat)
    v_hat = np.array(_safe_unit_vec3((float(v_raw[0]), float(v_raw[1]), float(v_raw[2])), "frame_v"), dtype=np.float64)
    return u_hat, v_hat, w


def _two_pass_mean(pts: np.ndarray) -> np.ndarray:
    c0 = np.mean(pts, axis=0, dtype=np.float64)
    return c0 + np.mean(pts - c0, axis=0, dtype=np.float64)


def _safe_fsum(values: Iterable[float], label: str) -> float:
    try:
        total = math.fsum(float(x) for x in values)
    except (TypeError, ValueError, OverflowError):
        raise CustomAbutmentError(f"{label}: SUMMATION_OVERFLOW") from None
    if not math.isfinite(total):
        raise CustomAbutmentError(f"{label}: NON_FINITE_SUM")
    return total


def _point_to_seg_dist_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    ex = bx - ax
    ey = by - ay
    len2 = ex * ex + ey * ey
    if len2 <= 1e-24:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * ex + (py - ay) * ey) / len2
    if t <= 0.0:
        return math.hypot(px - ax, py - ay)
    if t >= 1.0:
        return math.hypot(px - bx, py - by)
    return math.hypot(px - (ax + t * ex), py - (ay + t * ey))


def _segments_intersect_or_touch_2d(
    p1x: float,
    p1y: float,
    p2x: float,
    p2y: float,
    q1x: float,
    q1y: float,
    q2x: float,
    q2y: float,
    tol: float = 1e-10,
) -> bool:
    """Exact SE(3)-invariant 2D closed segment-segment intersection or near-touch test."""
    px = p2x - p1x
    py = p2y - p1y
    qx = q2x - q1x
    qy = q2y - q1y
    lp = math.hypot(px, py)
    lq = math.hypot(qx, qy)
    if lp <= 1e-15 or lq <= 1e-15:
        return True
    dq1 = (px * (q1y - p1y) - py * (q1x - p1x)) / lp
    dq2 = (px * (q2y - p1y) - py * (q2x - p1x)) / lp
    dp1 = (qx * (p1y - q1y) - qy * (p1x - q1x)) / lq
    dp2 = (qx * (p2y - q1y) - qy * (p2x - q1x)) / lq
    if ((dq1 > 0.0 and dq2 < 0.0) or (dq1 < 0.0 and dq2 > 0.0)) and (
        (dp1 > 0.0 and dp2 < 0.0) or (dp1 < 0.0 and dp2 > 0.0)
    ):
        return True
    if (
        _point_to_seg_dist_2d(q1x, q1y, p1x, p1y, p2x, p2y) <= tol
        or _point_to_seg_dist_2d(q2x, q2y, p1x, p1y, p2x, p2y) <= tol
        or _point_to_seg_dist_2d(p1x, p1y, q1x, q1y, q2x, q2y) <= tol
        or _point_to_seg_dist_2d(p2x, p2y, q1x, q1y, q2x, q2y) <= tol
    ):
        return True
    return False


def _margin_curve_metrics_local(
    plat: Tuple[float, float, float],
    w_hat: Tuple[float, float, float],
    platform_radius_mm: float,
    gingival_cuff_height_mm: float,
    margin_curve_lps: Tuple[Tuple[float, float, float], ...],
) -> Tuple[float, float, Optional[np.ndarray], List[Tuple[int, int, float]]]:
    """Compute exact margin perimeter, exact max emergence flare angle (deg), local curve coords, and segments.

    Returns ``(perimeter_mm, max_flare_deg, local_pts_uvz_or_None, non_degen_segments)``.
    Every ``non_degen_segments`` entry is ``(idx_a, idx_b, seg_length_3d)``.
    Enforces ``z >= 0`` (no apical sub-platform margin), strictly off-axis non-crossing segments,
    simple non-self-intersecting 2D loop, and nonzero winding (``|winding| == 1``) around the implant axis.
    """
    if len(margin_curve_lps) == 0:
        perim = 2.0 * math.pi * platform_radius_mm
        # Analytical circular cuff at r = platform_radius_mm, z = gingival_cuff_height_mm -> flare = 0 deg.
        return _clean_zero(perim), 0.0, None, []

    u_hat, v_hat, w_arr = _build_orthonormal_frame(w_hat)
    plat_arr = np.array(plat, dtype=np.float64)
    pts_arr = np.asarray(margin_curve_lps, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        rel = pts_arr - plat_arr[None, :]
        u_c = rel @ u_hat
        v_c = rel @ v_hat
        z_c = rel @ w_arr
    if not (np.all(np.isfinite(u_c)) and np.all(np.isfinite(v_c)) and np.all(np.isfinite(z_c))):
        raise CustomAbutmentError("margin_curve_lps: NON_FINITE_LOCAL_PROJECTION")

    uvz = np.column_stack((u_c, v_c, z_c))
    k = int(uvz.shape[0])

    # Reject any sub-platform (apical z < 0) margin vertex cleanly (allowing 1e-9 SE(3) ULP noise at z == 0).
    for idx_v in range(k):
        if float(uvz[idx_v, 2]) < -1e-9:
            raise CustomAbutmentError("margin_curve_lps: SUB_PLATFORM_Z_NEGATIVE")

    # Build closed loop segments, skipping any duplicate closing vertex (P[-1] == P[0]) cleanly.
    segs: List[Tuple[int, int, float]] = []
    seg_lengths: List[float] = []
    for i in range(k):
        j = (i + 1) % k
        du = float(uvz[j, 0] - uvz[i, 0])
        dv = float(uvz[j, 1] - uvz[i, 1])
        dz = float(uvz[j, 2] - uvz[i, 2])
        seg_len = math.hypot(du, dv, dz)
        if not math.isfinite(seg_len):
            raise CustomAbutmentError("margin_curve_lps: SEGMENT_LENGTH_OVERFLOW")
        if seg_len <= 1e-12:
            continue
        segs.append((i, j, seg_len))
        seg_lengths.append(seg_len)

    if len(segs) < 3:
        raise CustomAbutmentError("margin_curve_lps: DEGENERATE_CLOSED_LOOP")

    perim = _safe_fsum(seg_lengths, "margin_perimeter_mm")
    if perim <= 1e-9:
        raise CustomAbutmentError("margin_curve_lps: ZERO_PERIMETER")

    # Verify every 2D segment is non-vertical, stays strictly off the implant axis (min dist > 1e-9),
    # forms a simple non-self-intersecting 2D loop enclosing (0, 0) with |winding| == 1,
    # and compute exact continuous max emergence flare angle.
    max_flare_deg = 0.0

    def _eval_flare_at(u_val: float, v_val: float, z_val: float) -> float:
        r_val = math.hypot(u_val, v_val)
        if not math.isfinite(r_val) or r_val <= 1e-9:
            raise CustomAbutmentError("margin_curve_lps: VERTEX_ON_ABUTMENT_AXIS")
        z_eff = 0.0 if z_val < 0.0 else z_val
        dr = r_val - platform_radius_mm
        if dr <= 0.0:
            return 0.0
        ang = math.degrees(math.atan2(dr, z_eff))
        return max(0.0, ang)

    m_segs = len(segs)
    seg_2d: List[Tuple[float, float, float, float, float, float, float, float]] = []
    angle_terms: List[float] = []
    for i, j, _slen in segs:
        ua, va, za = float(uvz[i, 0]), float(uvz[i, 1]), float(uvz[i, 2])
        ub, vb, zb = float(uvz[j, 0]), float(uvz[j, 1]), float(uvz[j, 2])
        fa = _eval_flare_at(ua, va, za)
        fb = _eval_flare_at(ub, vb, zb)
        if fa > max_flare_deg:
            max_flare_deg = fa
        if fb > max_flare_deg:
            max_flare_deg = fb

        eu = ub - ua
        ev = vb - va
        len2_2d = eu * eu + ev * ev
        if not math.isfinite(len2_2d) or len2_2d <= 1e-18:
            raise CustomAbutmentError("margin_curve_lps: VERTICAL_OR_DEGENERATE_2D_SEGMENT")
        t_cl = -(ua * eu + va * ev) / len2_2d
        if t_cl < 0.0:
            t_cl = 0.0
        elif t_cl > 1.0:
            t_cl = 1.0
        if math.hypot(ua + t_cl * eu, va + t_cl * ev) <= 1e-9:
            raise CustomAbutmentError("margin_curve_lps: SEGMENT_CROSSES_ABUTMENT_AXIS")

        seg_2d.append(
            (
                ua,
                va,
                ub,
                vb,
                ua if ua <= ub else ub,
                ub if ua <= ub else ua,
                va if va <= vb else vb,
                vb if va <= vb else va,
            )
        )
        angle_terms.append(math.atan2(ua * vb - va * ub, ua * ub + va * vb))

    # Reject 180-deg collinear fold-backs on adjacent cyclic segments.
    for s_idx in range(m_segs):
        ua, va, ub, vb, _u0, _u1, _v0, _v1 = seg_2d[s_idx]
        ub2, vb2, uc, vc, _u2, _u3, _v2, _v3 = seg_2d[(s_idx + 1) % m_segs]
        e1x, e1y = ub - ua, vb - va
        e2x, e2y = uc - ub2, vc - vb2
        l1 = math.hypot(e1x, e1y)
        l2 = math.hypot(e2x, e2y)
        if ((e1x * e2x + e1y * e2y) / (l1 * l2)) <= -1.0 + 1e-12:
            raise CustomAbutmentError("margin_curve_lps: SELF_INTERSECTING_2D_LOOP")

    # Sweep-line exact 2D non-adjacent segment intersection / self-touch check.
    order_u = sorted(range(m_segs), key=lambda idx: seg_2d[idx][4])
    for pos_a in range(m_segs):
        idx_a = order_u[pos_a]
        p1x, p1y, p2x, p2y, _u0a, u1a, v0a, v1a = seg_2d[idx_a]
        for pos_b in range(pos_a + 1, m_segs):
            idx_b = order_u[pos_b]
            q1x, q1y, q2x, q2y, u0b, _u1b, v0b, v1b = seg_2d[idx_b]
            if u0b > u1a + 1e-10:
                break
            if v1a < v0b - 1e-10 or v1b < v0a - 1e-10:
                continue
            if (idx_a + 1) % m_segs == idx_b or (idx_b + 1) % m_segs == idx_a:
                continue
            if _segments_intersect_or_touch_2d(p1x, p1y, p2x, p2y, q1x, q1y, q2x, q2y):
                raise CustomAbutmentError("margin_curve_lps: SELF_INTERSECTING_2D_LOOP")

    total_wind_rad = _safe_fsum(angle_terms, "margin_winding_rad")
    wind_turns = round(total_wind_rad / (2.0 * math.pi))
    if abs(total_wind_rad - wind_turns * 2.0 * math.pi) > 1e-6 or abs(wind_turns) != 1:
        raise CustomAbutmentError("margin_curve_lps: MUST_ENCLOSE_ABUTMENT_AXIS")

    return _clean_zero(perim), _clean_zero(max_flare_deg), uvz, segs


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/vendor threshold defaults)
# =============================================================================


def _validate_abutment_spec_raw(obj: object) -> Tuple[Dict[str, object], float, float]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _ABUTMENT_SPEC_FIELDS,
            label="abutment_spec",
            expected_type=CustomAbutmentSpec,
        )
    except PhiF06GuardError as exc:
        raise CustomAbutmentError(str(exc)) from None

    _guard_identifier(raw["site_id"], "site_id")
    plat = _require_exact_vec3(raw["platform_center_lps"], "platform_center_lps")
    ax = _require_exact_vec3(raw["axis_apical_to_coronal_lps"], "axis_apical_to_coronal_lps", max_abs=None)
    ax_unit = _safe_unit_vec3(ax, "axis_apical_to_coronal_lps")
    ax_norm = math.hypot(ax[0], ax[1], ax[2])
    if not math.isfinite(ax_norm) or abs(ax_norm - 1.0) > _UNIT_TOL:
        raise CustomAbutmentError("axis_apical_to_coronal_lps: NOT_UNIT_LENGTH")

    p_rad = _require_exact_float(
        raw["platform_radius_mm"], "platform_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_DIM_MM
    )
    cuff_h = _require_exact_float(
        raw["gingival_cuff_height_mm"],
        "gingival_cuff_height_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    _require_exact_float(
        raw["chimney_height_mm"], "chimney_height_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_DIM_MM
    )
    _require_exact_float(
        raw["chimney_radius_mm"], "chimney_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_DIM_MM
    )
    idx_geom = raw["indexing_geometry"]
    if type(idx_geom) is not str or idx_geom not in INDEXING_GEOMETRIES:
        raise CustomAbutmentError("indexing_geometry: INVALID_ENUM")
    _require_exact_float(
        raw["indexing_radial_clearance_mm"],
        "indexing_radial_clearance_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )

    m_curve = raw["margin_curve_lps"]
    if type(m_curve) is not tuple or len(m_curve) > _MAX_MARGIN_POINTS:
        raise CustomAbutmentError("margin_curve_lps: INVALID_TUPLE")
    if 0 < len(m_curve) < 3:
        raise CustomAbutmentError("margin_curve_lps: NEED_AT_LEAST_3_POINTS_OR_EMPTY")
    checked_curve: Tuple[Tuple[float, float, float], ...] = tuple(
        _require_exact_vec3(pt, f"margin_curve_lps[{i}]") for i, pt in enumerate(m_curve)
    )
    perim, max_flare, _uvz, _segs = _margin_curve_metrics_local(plat, ax_unit, p_rad, cuff_h, checked_curve)
    return raw, perim, max_flare


def _validate_thresholds_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=CustomAbutmentThresholds,
        )
    except PhiF06GuardError as exc:
        raise CustomAbutmentError(str(exc)) from None

    _require_exact_float(
        raw["max_subgingival_cement_depth_mm"],
        "max_subgingival_cement_depth_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    _require_exact_float(
        raw["max_supragingival_margin_exposure_mm"],
        "max_supragingival_margin_exposure_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    _require_exact_float(
        raw["min_chimney_retention_height_mm"],
        "min_chimney_retention_height_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    _require_exact_float(
        raw["max_emergence_flare_angle_deg"],
        "max_emergence_flare_angle_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_FLARE_THRESHOLD_DEG,
    )
    min_idx = _require_exact_float(
        raw["min_indexing_clearance_mm"],
        "min_indexing_clearance_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    max_idx = _require_exact_float(
        raw["max_indexing_clearance_mm"],
        "max_indexing_clearance_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    if max_idx < min_idx:
        raise CustomAbutmentError("max_indexing_clearance_mm: LESS_THAN_MIN")
    _require_exact_float(
        raw["max_soft_tissue_blanching_mm"],
        "max_soft_tissue_blanching_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_DIM_MM,
    )
    return raw


@dataclass(frozen=True)
class CustomAbutmentSpec:
    """Explicit custom Ti-Base / hybrid abutment geometry in ``CBCT_LPS`` (mm)."""

    site_id: str
    platform_center_lps: Tuple[float, float, float]
    axis_apical_to_coronal_lps: Tuple[float, float, float]
    platform_radius_mm: float
    gingival_cuff_height_mm: float
    chimney_height_mm: float
    chimney_radius_mm: float
    indexing_geometry: str = "internal_hex"
    indexing_radial_clearance_mm: float = 0.02
    margin_curve_lps: Tuple[Tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if type(self) is not CustomAbutmentSpec:
            raise CustomAbutmentError("abutment_spec: SUBCLASS_FORBIDDEN")
        sid = _guard_identifier(self.site_id, "site_id")
        plat = _coerce_vec3(self.platform_center_lps, "platform_center_lps", max_abs=_MAX_COORD_MM)
        ax_raw = _coerce_vec3(self.axis_apical_to_coronal_lps, "axis_apical_to_coronal_lps", max_abs=None)
        ax_unit = _safe_unit_vec3(ax_raw, "axis_apical_to_coronal_lps")
        p_rad = _coerce_finite_float(
            self.platform_radius_mm, "platform_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_DIM_MM
        )
        cuff_h = _coerce_finite_float(
            self.gingival_cuff_height_mm,
            "gingival_cuff_height_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        chim_h = _coerce_finite_float(
            self.chimney_height_mm, "chimney_height_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_DIM_MM
        )
        chim_r = _coerce_finite_float(
            self.chimney_radius_mm, "chimney_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_DIM_MM
        )
        if type(self.indexing_geometry) is not str or self.indexing_geometry not in INDEXING_GEOMETRIES:
            raise CustomAbutmentError("indexing_geometry: INVALID_ENUM")
        idx_clr = _coerce_finite_float(
            self.indexing_radial_clearance_mm,
            "indexing_radial_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        curve = _coerce_margin_curve(self.margin_curve_lps)
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "platform_center_lps", plat)
        object.__setattr__(self, "axis_apical_to_coronal_lps", ax_unit)
        object.__setattr__(self, "platform_radius_mm", p_rad)
        object.__setattr__(self, "gingival_cuff_height_mm", cuff_h)
        object.__setattr__(self, "chimney_height_mm", chim_h)
        object.__setattr__(self, "chimney_radius_mm", chim_r)
        object.__setattr__(self, "indexing_radial_clearance_mm", idx_clr)
        object.__setattr__(self, "margin_curve_lps", curve)
        _validate_abutment_spec_raw(self)

    def validate(self) -> None:
        _validate_abutment_spec_raw(self)


@dataclass(frozen=True)
class CustomAbutmentThresholds:
    """Explicit custom abutment acceptance limits supplied by caller (zero hardcoded clinical defaults)."""

    max_subgingival_cement_depth_mm: float
    max_supragingival_margin_exposure_mm: float
    min_chimney_retention_height_mm: float
    max_emergence_flare_angle_deg: float
    min_indexing_clearance_mm: float
    max_indexing_clearance_mm: float
    max_soft_tissue_blanching_mm: float

    def __post_init__(self) -> None:
        if type(self) is not CustomAbutmentThresholds:
            raise CustomAbutmentError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "max_subgingival_cement_depth_mm",
            _coerce_finite_float(
                self.max_subgingival_cement_depth_mm,
                "max_subgingival_cement_depth_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_DIM_MM,
            ),
        )
        object.__setattr__(
            self,
            "max_supragingival_margin_exposure_mm",
            _coerce_finite_float(
                self.max_supragingival_margin_exposure_mm,
                "max_supragingival_margin_exposure_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_DIM_MM,
            ),
        )
        object.__setattr__(
            self,
            "min_chimney_retention_height_mm",
            _coerce_finite_float(
                self.min_chimney_retention_height_mm,
                "min_chimney_retention_height_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_DIM_MM,
            ),
        )
        object.__setattr__(
            self,
            "max_emergence_flare_angle_deg",
            _coerce_finite_float(
                self.max_emergence_flare_angle_deg,
                "max_emergence_flare_angle_deg",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_FLARE_THRESHOLD_DEG,
            ),
        )
        object.__setattr__(
            self,
            "min_indexing_clearance_mm",
            _coerce_finite_float(
                self.min_indexing_clearance_mm,
                "min_indexing_clearance_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_DIM_MM,
            ),
        )
        object.__setattr__(
            self,
            "max_indexing_clearance_mm",
            _coerce_finite_float(
                self.max_indexing_clearance_mm,
                "max_indexing_clearance_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_DIM_MM,
            ),
        )
        object.__setattr__(
            self,
            "max_soft_tissue_blanching_mm",
            _coerce_finite_float(
                self.max_soft_tissue_blanching_mm,
                "max_soft_tissue_blanching_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_DIM_MM,
            ),
        )
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


def _compute_expected_verdict(
    *,
    max_subgingival_depth_mm: float,
    max_supragingival_exposure_mm: float,
    max_emergence_flare_deg: float,
    max_soft_tissue_blanching_mm: float,
    chimney_height_mm: float,
    indexing_geometry: str,
    indexing_radial_clearance_mm: float,
    is_esthetic_zone: bool,
    th: Dict[str, object],
) -> Tuple[str, bool, Tuple[str, ...]]:
    """Compute canonical closed failure reasons, passed flag, and status with scale-aware ULP boundary."""
    reasons: List[str] = []
    thr_sub = float(th["max_subgingival_cement_depth_mm"])  # type: ignore[arg-type]
    thr_sup = float(th["max_supragingival_margin_exposure_mm"])  # type: ignore[arg-type]
    thr_chim = float(th["min_chimney_retention_height_mm"])  # type: ignore[arg-type]
    thr_flare = float(th["max_emergence_flare_angle_deg"])  # type: ignore[arg-type]
    thr_idx_min = float(th["min_indexing_clearance_mm"])  # type: ignore[arg-type]
    thr_idx_max = float(th["max_indexing_clearance_mm"])  # type: ignore[arg-type]
    thr_blanch = float(th["max_soft_tissue_blanching_mm"])  # type: ignore[arg-type]

    if max_subgingival_depth_mm > thr_sub + _boundary_tol(thr_sub):
        reasons.append("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL")
    if is_esthetic_zone and (max_supragingival_exposure_mm > thr_sup + _boundary_tol(thr_sup)):
        reasons.append("MARGIN_EXPOSED_SUPRAGINGIVAL")
    if chimney_height_mm < thr_chim - _boundary_tol(thr_chim):
        reasons.append("CHIMNEY_RETENTION_TOO_SHORT")
    if max_emergence_flare_deg > thr_flare + _boundary_tol(thr_flare):
        reasons.append("EMERGENCE_FLARE_ANGLE_EXCEEDED")
    if indexing_geometry != "non_engaging":
        if (
            indexing_radial_clearance_mm < thr_idx_min - _boundary_tol(thr_idx_min)
            or indexing_radial_clearance_mm > thr_idx_max + _boundary_tol(thr_idx_max)
        ):
            reasons.append("INDEXING_CLEARANCE_OUT_OF_RANGE")
    if max_soft_tissue_blanching_mm > thr_blanch + _boundary_tol(thr_blanch):
        reasons.append("SOFT_TISSUE_OVERCOMPRESSION")

    reasons_t = tuple(reasons)
    passed = len(reasons_t) == 0
    return ("PASS" if passed else "FAIL"), passed, reasons_t


@dataclass(frozen=True)
class CustomAbutmentQC:
    """Self-verifying ``SE(3)``-invariant custom Ti-Base / hybrid abutment QC report (``draft_ai``)."""

    case_id: str
    site_id: str
    abutment_spec: CustomAbutmentSpec
    thresholds: CustomAbutmentThresholds
    is_esthetic_zone: bool
    used_explicit_margin_curve: bool
    margin_perimeter_mm: float
    margin_coverage_fraction: float
    max_subgingival_cement_depth_mm: Optional[float]
    max_supragingival_margin_exposure_mm: Optional[float]
    mean_cement_margin_depth_mm: Optional[float]
    max_emergence_flare_angle_deg: float
    max_soft_tissue_blanching_mm: Optional[float]
    chimney_height_mm: float
    indexing_geometry: str
    indexing_radial_clearance_mm: float
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        if type(self) is not CustomAbutmentQC:
            raise CustomAbutmentError("custom_abutment_qc: SUBCLASS_FORBIDDEN")
        CustomAbutmentQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _validate_strict_dataclass_dict(
                self,
                _QC_FIELDS,
                label="custom_abutment_qc",
                expected_type=CustomAbutmentQC,
            )
        except PhiF06GuardError as exc:
            raise CustomAbutmentError(str(exc)) from None

        _guard_identifier(raw["case_id"], "case_id")
        sid = _guard_identifier(raw["site_id"], "site_id")

        spec_dict, exp_perim, exp_flare = _validate_abutment_spec_raw(raw["abutment_spec"])
        th_dict = _validate_thresholds_raw(raw["thresholds"])

        if sid != spec_dict["site_id"]:
            raise CustomAbutmentError("site_id: MISMATCH_WITH_ABUTMENT_SPEC")

        is_esthetic = _require_exact_bool(raw["is_esthetic_zone"], "is_esthetic_zone")
        used_explicit = _require_exact_bool(raw["used_explicit_margin_curve"], "used_explicit_margin_curve")
        if used_explicit is not (len(spec_dict["margin_curve_lps"]) > 0):  # type: ignore[arg-type]
            raise CustomAbutmentError("used_explicit_margin_curve: MISMATCH_WITH_SPEC")

        perim = _require_exact_float(
            raw["margin_perimeter_mm"], "margin_perimeter_mm", allow_negative=False, allow_zero=False
        )
        if not _float_matches(perim, exp_perim):
            raise CustomAbutmentError("margin_perimeter_mm: MISMATCH_RECOMPUTED")

        cov = _require_exact_float(
            raw["margin_coverage_fraction"], "margin_coverage_fraction", allow_negative=False, allow_zero=True, max_abs=1.0 + 1e-9
        )
        flare_deg = _require_exact_float(
            raw["max_emergence_flare_angle_deg"],
            "max_emergence_flare_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=180.0,
        )
        if not _float_matches(flare_deg, exp_flare):
            raise CustomAbutmentError("max_emergence_flare_angle_deg: MISMATCH_RECOMPUTED")

        chim_h = _require_exact_float(
            raw["chimney_height_mm"], "chimney_height_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_DIM_MM
        )
        if not _float_matches(chim_h, float(spec_dict["chimney_height_mm"])):  # type: ignore[arg-type]
            raise CustomAbutmentError("chimney_height_mm: MISMATCH_WITH_SPEC")

        idx_geom = raw["indexing_geometry"]
        if type(idx_geom) is not str or idx_geom != spec_dict["indexing_geometry"]:
            raise CustomAbutmentError("indexing_geometry: MISMATCH_WITH_SPEC")

        idx_clr = _require_exact_float(
            raw["indexing_radial_clearance_mm"],
            "indexing_radial_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_DIM_MM,
        )
        if not _float_matches(idx_clr, float(spec_dict["indexing_radial_clearance_mm"])):  # type: ignore[arg-type]
            raise CustomAbutmentError("indexing_radial_clearance_mm: MISMATCH_WITH_SPEC")

        try:
            reasons = _validate_closed_failure_reasons(
                raw["failure_reasons"],
                CUSTOM_ABUTMENT_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise CustomAbutmentError(str(exc)) from None

        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL", "UNKNOWN"):
            raise CustomAbutmentError("status: INVALID_STATUS")
        passed = _require_exact_bool(raw["passed"], "passed")

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise CustomAbutmentError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise CustomAbutmentError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise CustomAbutmentError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise CustomAbutmentError("review_mode: MUST_BE_DRAFT_AI")
        if raw["requires_doctor_confirmation"] is not True:
            raise CustomAbutmentError("requires_doctor_confirmation: MUST_BE_TRUE")

        sub_raw = raw["max_subgingival_cement_depth_mm"]
        sup_raw = raw["max_supragingival_margin_exposure_mm"]
        mean_raw = raw["mean_cement_margin_depth_mm"]
        blanch_raw = raw["max_soft_tissue_blanching_mm"]

        if status == "UNKNOWN":
            if (
                passed is not False
                or reasons != ("NO_GINGIVAL_SURFACE_OVERLAP",)
                or cov >= 1.0 - _COVERAGE_COMPLETE_TOL
                or sub_raw is not None
                or sup_raw is not None
                or mean_raw is not None
                or blanch_raw is not None
            ):
                raise CustomAbutmentError("unknown_state: INCONSISTENT_FIELDS")
            return

        if reasons == ("MESH_TOPOLOGY_INVALID",):
            if (
                status != "FAIL"
                or passed is not False
                or cov != 0.0
                or sub_raw is not None
                or sup_raw is not None
                or mean_raw is not None
                or blanch_raw is not None
            ):
                raise CustomAbutmentError("topology_invalid_state: INCONSISTENT_FIELDS")
            return

        if cov < 1.0 - _COVERAGE_COMPLETE_TOL:
            raise CustomAbutmentError("margin_coverage_fraction: INCOMPLETE_COVERAGE_MUST_BE_UNKNOWN")

        sub_d = _require_exact_float(
            sub_raw, "max_subgingival_cement_depth_mm", allow_negative=False, allow_zero=True
        )
        sup_e = _require_exact_float(
            sup_raw, "max_supragingival_margin_exposure_mm", allow_negative=False, allow_zero=True
        )
        mean_d = _require_exact_float(mean_raw, "mean_cement_margin_depth_mm")
        blanch = _require_exact_float(
            blanch_raw, "max_soft_tissue_blanching_mm", allow_negative=False, allow_zero=True
        )

        if mean_d < -sup_e - 1e-9 or mean_d > sub_d + 1e-9:
            raise CustomAbutmentError("mean_cement_margin_depth_mm: OUTSIDE_EXTREMA_RANGE")

        exp_status, exp_passed, exp_reasons = _compute_expected_verdict(
            max_subgingival_depth_mm=sub_d,
            max_supragingival_exposure_mm=sup_e,
            max_emergence_flare_deg=flare_deg,
            max_soft_tissue_blanching_mm=blanch,
            chimney_height_mm=chim_h,
            indexing_geometry=idx_geom,
            indexing_radial_clearance_mm=idx_clr,
            is_esthetic_zone=is_esthetic,
            th=th_dict,
        )
        if status != exp_status or passed is not exp_passed or reasons != exp_reasons:
            raise CustomAbutmentError("verdict: STATUS_OR_REASONS_CONTRADICT_METRICS")


_ABUTMENT_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CustomAbutmentSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CustomAbutmentThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CustomAbutmentQC))


# =============================================================================
# Fail-Closed Gingival Mesh Welding & Topology Verification
# =============================================================================


def _parse_mesh_arrays(vertices_lps: Any, faces: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Parse vertices & faces strictly, rejecting bool, NaN/Inf, 1e200, 10**400, and out-of-range indices."""
    if vertices_lps is None or isinstance(
        vertices_lps, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise CustomAbutmentError("gingival_vertices_lps: INVALID_CONTAINER")
    if faces is None or isinstance(
        faces, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise CustomAbutmentError("gingival_faces: INVALID_CONTAINER")

    if isinstance(vertices_lps, np.ndarray):
        raw_v = vertices_lps
        if raw_v.ndim != 2 or raw_v.shape[1] != 3 or raw_v.shape[0] < 3:
            raise CustomAbutmentError("gingival_vertices_lps: EXPECTED_SHAPE_N_GE_3_BY_3")
        if raw_v.dtype == bool or raw_v.dtype.kind == "b":
            raise CustomAbutmentError("gingival_vertices_lps: BOOL_DTYPE_FORBIDDEN")
        if raw_v.dtype == object:
            flat_v = [_coerce_finite_float(x, "gingival_vertices_lps", max_abs=_MAX_COORD_MM) for x in raw_v.ravel()]
            v_arr = np.asarray(flat_v, dtype=np.float64).reshape(raw_v.shape)
        elif raw_v.dtype.kind in "iuf":
            with np.errstate(over="ignore", invalid="ignore"):
                v_arr = np.asarray(raw_v, dtype=np.float64)
        else:
            raise CustomAbutmentError("gingival_vertices_lps: NON_NUMERIC_DTYPE")
    else:
        if not isinstance(vertices_lps, AbcSequence):
            raise CustomAbutmentError("gingival_vertices_lps: EXPECTED_SEQUENCE_OR_NDARRAY")
        if len(vertices_lps) < 3:
            raise CustomAbutmentError("gingival_vertices_lps: EXPECTED_AT_LEAST_3_VERTICES")
        v_rows = [_coerce_vec3(row, f"gingival_vertices_lps[{i}]", max_abs=_MAX_COORD_MM) for i, row in enumerate(vertices_lps)]
        v_arr = np.asarray(v_rows, dtype=np.float64)

    if not np.all(np.isfinite(v_arr)) or float(np.max(np.abs(v_arr))) > _MAX_COORD_MM:
        raise CustomAbutmentError("gingival_vertices_lps: NON_FINITE_OR_EXTREME_COORDS")

    n_v = int(v_arr.shape[0])

    if isinstance(faces, np.ndarray):
        raw_f = faces
        if raw_f.ndim != 2 or raw_f.shape[1] != 3 or raw_f.shape[0] < 1:
            raise CustomAbutmentError("gingival_faces: EXPECTED_SHAPE_M_GE_1_BY_3")
        if raw_f.dtype == bool or raw_f.dtype.kind == "b":
            raise CustomAbutmentError("gingival_faces: BOOL_DTYPE_FORBIDDEN")
        if raw_f.dtype == object:
            flat_f: List[int] = []
            for x in raw_f.ravel():
                if isinstance(x, (bool, np.bool_)) or type(x) not in _INT_SCALAR_TYPES:
                    raise CustomAbutmentError("gingival_faces: INVALID_INDEX_TYPE")
                iv = int(x)
                if iv < 0 or iv >= n_v:
                    raise CustomAbutmentError("gingival_faces: INDEX_OUT_OF_RANGE")
                flat_f.append(iv)
            try:
                f_arr = np.asarray(flat_f, dtype=np.int64).reshape(raw_f.shape)
            except (OverflowError, TypeError, ValueError):
                raise CustomAbutmentError("gingival_faces: INDEX_OVERFLOW") from None
        elif raw_f.dtype.kind in "iu":
            if int(np.min(raw_f)) < 0 or int(np.max(raw_f)) >= n_v:
                raise CustomAbutmentError("gingival_faces: INDEX_OUT_OF_RANGE")
            try:
                f_arr = np.asarray(raw_f, dtype=np.int64)
            except (OverflowError, TypeError, ValueError):
                raise CustomAbutmentError("gingival_faces: INDEX_OVERFLOW") from None
        else:
            raise CustomAbutmentError("gingival_faces: NON_INTEGER_DTYPE")
    else:
        if not isinstance(faces, AbcSequence):
            raise CustomAbutmentError("gingival_faces: EXPECTED_SEQUENCE_OR_NDARRAY")
        if len(faces) < 1:
            raise CustomAbutmentError("gingival_faces: EXPECTED_AT_LEAST_1_FACE")
        f_rows: List[Tuple[int, int, int]] = []
        for fi, row in enumerate(faces):
            if (
                row is None
                or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset))
                or not isinstance(row, Iterable)
            ):
                raise CustomAbutmentError(f"gingival_faces[{fi}]: EXPECTED_3_INDICES")
            idxs: List[int] = []
            for k_idx, item in enumerate(row):
                if k_idx >= 3:
                    raise CustomAbutmentError(f"gingival_faces[{fi}]: EXPECTED_3_INDICES")
                if isinstance(item, (bool, np.bool_)) or type(item) not in _INT_SCALAR_TYPES:
                    raise CustomAbutmentError(f"gingival_faces[{fi}]: INVALID_INDEX_TYPE")
                iv = int(item)
                if iv < 0 or iv >= n_v:
                    raise CustomAbutmentError(f"gingival_faces[{fi}]: INDEX_OUT_OF_RANGE")
                idxs.append(iv)
            if len(idxs) != 3:
                raise CustomAbutmentError(f"gingival_faces[{fi}]: EXPECTED_3_INDICES")
            f_rows.append((idxs[0], idxs[1], idxs[2]))
        try:
            f_arr = np.asarray(f_rows, dtype=np.int64)
        except (OverflowError, TypeError, ValueError):
            raise CustomAbutmentError("gingival_faces: INDEX_OVERFLOW") from None

    if int(np.min(f_arr)) < 0 or int(np.max(f_arr)) >= n_v:
        raise CustomAbutmentError("gingival_faces: INDEX_OUT_OF_RANGE")
    if np.any((f_arr[:, 0] == f_arr[:, 1]) | (f_arr[:, 1] == f_arr[:, 2]) | (f_arr[:, 2] == f_arr[:, 0])):
        raise CustomAbutmentError("gingival_faces: REPEATED_VERTEX_INDEX")

    return v_arr, f_arr


def _weld_coincident_vertices(v_arr: np.ndarray, f_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """SE(3)-invariant coincident vertex welding (``r <= 1e-9 mm``) via recentered ``cKDTree`` + union-find."""
    used_v, inv_used = np.unique(f_arr.ravel(), return_inverse=True)
    v_used = v_arr[used_v]
    f_used = inv_used.reshape(-1, 3).astype(np.int64)
    n_u = int(v_used.shape[0])

    v_origin = _two_pass_mean(v_used)
    with np.errstate(over="ignore", invalid="ignore"):
        vc = v_used - v_origin
    if not np.all(np.isfinite(vc)):
        raise CustomAbutmentError("gingival_vertices_lps: RECENTER_OVERFLOW")

    tree = cKDTree(vc)
    pairs = tree.query_pairs(r=_WELD_TOL_MM)
    if not pairs:
        return v_used, f_used

    parent = list(range(n_u))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([_find(i) for i in range(n_u)], dtype=np.int64)
    uniq_roots, remap = np.unique(roots, return_inverse=True)
    n_new = int(len(uniq_roots))
    counts = np.bincount(remap, minlength=n_new).astype(np.float64)
    # Compute welded vertex positions as exact recentered cluster averages (SE(3) covariant).
    vc_sum = np.zeros((n_new, 3), dtype=np.float64)
    np.add.at(vc_sum, remap, vc)
    v_welded = v_origin + (vc_sum / counts[:, None])
    f_welded = remap[f_used].astype(np.int64)
    return v_welded, f_welded


def _check_pinched_vertices(f_arr: np.ndarray, n_v: int) -> None:
    """Reject non-manifold / pinched vertices whose incident faces form > 1 edge-adjacent fan."""
    n_f = int(f_arr.shape[0])
    # Map each undirected edge (min, max) -> list of incident face ids (max 2 already verified).
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    vert_faces: List[List[int]] = [[] for _ in range(n_v)]
    for fi in range(n_f):
        a, b, c = int(f_arr[fi, 0]), int(f_arr[fi, 1]), int(f_arr[fi, 2])
        vert_faces[a].append(fi)
        vert_faces[b].append(fi)
        vert_faces[c].append(fi)
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            lst = edge_faces.get(key)
            if lst is None:
                edge_faces[key] = [fi]
            else:
                lst.append(fi)

    for v_idx in range(n_v):
        inc = vert_faces[v_idx]
        m = len(inc)
        if m <= 1:
            continue
        inc_set = set(inc)
        # BFS over incident faces of v_idx connected via an edge containing v_idx.
        visited: Set[int] = {inc[0]}
        stack: List[int] = [inc[0]]
        while stack:
            cur = stack.pop()
            fa, fb, fc = int(f_arr[cur, 0]), int(f_arr[cur, 1]), int(f_arr[cur, 2])
            for other in (fa, fb, fc):
                if other == v_idx:
                    continue
                ekey = (v_idx, other) if v_idx < other else (other, v_idx)
                for nb in edge_faces[ekey]:
                    if nb != cur and nb in inc_set and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if len(visited) != m:
            raise CustomAbutmentError("gingival_mesh: PINCHED_NON_MANIFOLD_VERTEX")


def _weld_and_validate_gingival_mesh(
    vertices_lps: Any,
    faces: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate gingival triangle mesh fail-closed with coincident-vertex welding first.

    Returns ``(V_welded, F_welded, is_closed_face)``.
    """
    v_raw, f_raw = _parse_mesh_arrays(vertices_lps, faces)
    v_w, f_w = _weld_coincident_vertices(v_raw, f_raw)
    n_v = int(v_w.shape[0])
    n_f = int(f_w.shape[0])

    # Reject faces that collapsed or duplicated after coincident-vertex welding.
    if np.any((f_w[:, 0] == f_w[:, 1]) | (f_w[:, 1] == f_w[:, 2]) | (f_w[:, 2] == f_w[:, 0])):
        raise CustomAbutmentError("gingival_mesh: DEGENERATE_FACE_AFTER_WELDING")
    sorted_f = np.sort(f_w, axis=1)
    if n_f > 1:
        f_order = np.lexsort((sorted_f[:, 2], sorted_f[:, 1], sorted_f[:, 0]))
        sf = sorted_f[f_order]
        if np.any((sf[1:, 0] == sf[:-1, 0]) & (sf[1:, 1] == sf[:-1, 1]) & (sf[1:, 2] == sf[:-1, 2])):
            raise CustomAbutmentError("gingival_mesh: DUPLICATE_FACE_AFTER_WELDING")

    v_origin = _two_pass_mean(v_w)
    with np.errstate(over="ignore", invalid="ignore"):
        vc = v_w - v_origin
        e1 = vc[f_w[:, 1]] - vc[f_w[:, 0]]
        e2 = vc[f_w[:, 2]] - vc[f_w[:, 0]]
        twice_area = np.linalg.norm(np.cross(e1, e2), axis=1)
    if not np.all(np.isfinite(twice_area)) or np.any(twice_area <= 2.0 * _DEGEN_AREA_TOL):
        raise CustomAbutmentError("gingival_mesh: DEGENERATE_ZERO_AREA_TRIANGLE")

    # Directed half-edge orientation & undirected edge manifoldness (<= 2 faces per edge).
    dir_edges = np.concatenate([f_w[:, [0, 1]], f_w[:, [1, 2]], f_w[:, [2, 0]]], axis=0)
    undir_edges = np.sort(dir_edges, axis=1)
    face_ids_all = np.tile(np.arange(n_f, dtype=np.int64), 3)

    if n_v <= 3_000_000_000:
        dir_keys = dir_edges[:, 0] * n_v + dir_edges[:, 1]
        s_dir = np.sort(dir_keys)
        if len(s_dir) > 1 and np.any(s_dir[1:] == s_dir[:-1]):
            raise CustomAbutmentError("gingival_mesh: DUPLICATE_DIRECTED_HALF_EDGE")
        undir_keys = undir_edges[:, 0] * n_v + undir_edges[:, 1]
        order = np.argsort(undir_keys, kind="mergesort")
        s_keys = undir_keys[order]
        diff_mask = np.empty(len(s_keys), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = s_keys[1:] != s_keys[:-1]
    else:
        d_order = np.lexsort((dir_edges[:, 1], dir_edges[:, 0]))
        s_dir = dir_edges[d_order]
        if len(s_dir) > 1 and np.any((s_dir[1:, 0] == s_dir[:-1, 0]) & (s_dir[1:, 1] == s_dir[:-1, 1])):
            raise CustomAbutmentError("gingival_mesh: DUPLICATE_DIRECTED_HALF_EDGE")
        order = np.lexsort((undir_edges[:, 1], undir_edges[:, 0]))
        s_u = undir_edges[order]
        diff_mask = np.empty(len(s_u), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = (s_u[1:, 0] != s_u[:-1, 0]) | (s_u[1:, 1] != s_u[:-1, 1])

    run_starts = np.flatnonzero(diff_mask)
    run_counts = np.diff(np.append(run_starts, len(order)))
    if np.any(run_counts > 2):
        raise CustomAbutmentError("gingival_mesh: NON_MANIFOLD_EDGE")

    # Pinched / non-manifold vertex check on welded topology.
    _check_pinched_vertices(f_w, n_v)

    sorted_fids = face_ids_all[order]
    has_boundary_face = np.zeros(n_f, dtype=bool)
    bnd_runs = run_counts == 1
    if np.any(bnd_runs):
        has_boundary_face[sorted_fids[run_starts[bnd_runs]]] = True

    is_closed_face = np.zeros(n_f, dtype=bool)
    cnt2_starts = run_starts[run_counts == 2]
    if len(cnt2_starts) > 0:
        fa = sorted_fids[cnt2_starts]
        fb = sorted_fids[cnt2_starts + 1]
        rows = np.concatenate([fa, fb])
        cols = np.concatenate([fb, fa])
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
        n_comp, comp_labels = connected_components(adj, directed=False)
        for cid in range(int(n_comp)):
            c_mask = comp_labels == cid
            if np.any(has_boundary_face[c_mask]):
                continue
            cf = f_w[c_mask]
            if len(cf) < 4:
                raise CustomAbutmentError("gingival_mesh: DEGENERATE_CLOSED_COMPONENT")
            c_vidx = np.unique(cf)
            c_origin = _two_pass_mean(vc[c_vidx])
            if not np.all(np.isfinite(c_origin)):
                raise CustomAbutmentError("gingival_mesh: NON_FINITE_COMPONENT_CENTROID")
            with np.errstate(over="ignore", invalid="ignore"):
                a_c = vc[cf[:, 0]] - c_origin
                b_c = vc[cf[:, 1]] - c_origin
                c_c = vc[cf[:, 2]] - c_origin
                vol_terms = np.einsum("ij,ij->i", a_c, np.cross(b_c, c_c))
            signed_vol = _safe_fsum(vol_terms, "signed_volume") / 6.0
            if not math.isfinite(signed_vol) or signed_vol <= 0.0:
                raise CustomAbutmentError("gingival_mesh: INVERTED_CLOSED_COMPONENT_VOLUME")
            is_closed_face[c_mask] = True

    # Self-intersection gate on welded recentered mesh (catches both closed and open self-intersections).
    n_hits, _ = _mesh_self_intersections(vc, f_w, backend="numpy", check_patch=True)
    if int(n_hits) > 0:
        raise CustomAbutmentError("gingival_mesh: SELF_INTERSECTING_SURFACE")

    return v_w, f_w, is_closed_face


# =============================================================================
# Exact Continuous 2D / 3D Margin-to-Gingival Surface & Sulcus Blanching Math
# =============================================================================


def _point_in_ccw_tri_2d(
    px: float,
    py: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    tol_mm: float = _CLIP_TOL_MM,
) -> bool:
    """Exact mm-tolerance point-in-CCW-triangle test using unit inward edge normals."""
    for ax, ay, bx, by in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            return False
        s_dist = ((px - ax) * (-ey) + (py - ay) * ex) / elen
        if s_dist < -tol_mm:
            return False
    return True


def _clip_segment_to_ccw_tri_2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> Optional[Tuple[float, float]]:
    """Exact singularity-free Cyrus-Beck clipping of 2D segment ``A -> B`` against CCW triangle.

    Returns ``(t_enter, t_exit)`` in ``[0, 1]`` or ``None`` when disjoint.
    """
    t0 = 0.0
    t1 = 1.0
    tol = _CLIP_TOL_MM
    for p0x, p0y, p1x, p1y in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
        ex = p1x - p0x
        ey = p1y - p0y
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            return None
        nx = -ey / elen
        ny = ex / elen
        s_a = (ax - p0x) * nx + (ay - p0y) * ny
        s_b = (bx - p0x) * nx + (by - p0y) * ny
        if s_a < -tol and s_b < -tol:
            return None
        if s_a >= -tol and s_b >= -tol:
            continue
        denom = s_b - s_a
        if abs(denom) <= 1e-18:
            return None
        t_cross = -s_a / denom
        if t_cross < 0.0:
            t_cross = 0.0
        elif t_cross > 1.0:
            t_cross = 1.0
        if denom > 0.0:
            if t_cross > t0:
                t0 = t_cross
        else:
            if t_cross < t1:
                t1 = t_cross
        if t0 > t1 + 1e-10:
            return None

    if t0 > t1:
        tm = 0.5 * (t0 + t1)
        t0 = t1 = tm
    return t0, t1


def _segment_circle_roots(px: float, py: float, qx: float, qy: float, radius: float) -> List[float]:
    """Exact roots ``t in [0, 1]`` where ``|P + t(Q - P)| == radius``."""
    dx = qx - px
    dy = qy - py
    a = dx * dx + dy * dy
    if a <= 1e-24:
        return []
    b = 2.0 * (px * dx + py * dy)
    c = px * px + py * py - radius * radius
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        if disc >= -1e-11 * max(1.0, a * radius * radius):
            disc = 0.0
        else:
            return []
    sd = math.sqrt(disc)
    inv2a = 0.5 / a
    roots: List[float] = []
    for t in ((-b - sd) * inv2a, (-b + sd) * inv2a):
        if -1e-11 <= t <= 1.0 + 1e-11:
            tc = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            if not any(abs(tc - r) <= 1e-11 for r in roots):
                roots.append(tc)
    roots.sort()
    return roots


def _clamp_z(val: float, z_lo: float, z_hi: float) -> float:
    if val < z_lo:
        return z_lo
    if val > z_hi:
        return z_hi
    return val


def _prepare_coronal_surface_triangles(
    u_all: np.ndarray,
    v_all: np.ndarray,
    z_all: np.ndarray,
    f_arr: np.ndarray,
    is_closed_face: np.ndarray,
    r_max_bound: float,
) -> List[Tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]]:
    """Build coronal gingival surface triangle table for continuous elevation evaluation.

    Each tuple is ``(x0, y0, z0, x1, y1, z1, x2, y2, z2, h0, gu, gv, z_lo, z_hi)`` with CCW 2D vertices,
    planar elevation ``z(u, v) = clamp(h0 + gu * u + gv * v, z_lo, z_hi)``, and near-vertical walls
    (``|n_z| / |n| < 1e-5``) rejected so plane-gradient extrapolation cannot overshoot.
    On closed gingival components, downward-facing apical back faces and near-vertical walls
    (``n_z / |n| < 1e-5``) are culled.
    """
    u_tri = u_all[f_arr]
    v_tri = v_all[f_arr]
    pad = r_max_bound + 1e-6
    cand_mask = (
        (np.min(u_tri, axis=1) <= pad)
        & (np.max(u_tri, axis=1) >= -pad)
        & (np.min(v_tri, axis=1) <= pad)
        & (np.max(v_tri, axis=1) >= -pad)
    )
    cand_ids = np.flatnonzero(cand_mask)

    tris: List[Tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]] = []
    for fi in cand_ids.tolist():
        i0, i1, i2 = int(f_arr[fi, 0]), int(f_arr[fi, 1]), int(f_arr[fi, 2])
        x0, y0, z0 = float(u_all[i0]), float(v_all[i0]), float(z_all[i0])
        x1, y1, z1 = float(u_all[i1]), float(v_all[i1]), float(z_all[i1])
        x2, y2, z2 = float(u_all[i2]), float(v_all[i2]), float(z_all[i2])

        du1, dv1, dz1 = x1 - x0, y1 - y0, z1 - z0
        du2, dv2, dz2 = x2 - x0, y2 - y0, z2 - z0
        det2 = du1 * dv2 - dv1 * du2
        if abs(det2) <= 1e-12:
            continue

        # Signed z-component of unnormalized triangle normal equals det2.
        nx = dv1 * dz2 - dz1 * dv2
        ny = dz1 * du2 - du1 * dz2
        nz = det2
        nlen = math.hypot(nx, ny, nz)
        if nlen <= 1e-15:
            continue
        nz_unit = nz / nlen
        if bool(is_closed_face[fi]):
            if nz_unit < _CORONAL_MIN_ABS_NZ:
                continue
        else:
            if abs(nz_unit) < _CORONAL_MIN_ABS_NZ:
                continue

        if det2 < 0.0:
            x1, y1, z1, x2, y2, z2 = x2, y2, z2, x1, y1, z1
            du1, dv1, dz1 = x1 - x0, y1 - y0, z1 - z0
            du2, dv2, dz2 = x2 - x0, y2 - y0, z2 - z0
            det2 = -det2

        inv_det2 = 1.0 / det2
        gu = (dz1 * dv2 - dz2 * dv1) * inv_det2
        gv = (du1 * dz2 - du2 * dz1) * inv_det2
        h0 = z0 - gu * x0 - gv * y0
        if not (math.isfinite(gu) and math.isfinite(gv) and math.isfinite(h0)):
            continue
        z_lo = min(z0, z1, z2)
        z_hi = max(z0, z1, z2)
        tris.append((x0, y0, z0, x1, y1, z1, x2, y2, z2, h0, gu, gv, z_lo, z_hi))
    return tris


def _evaluate_polyline_margin_elevation(
    uvz: np.ndarray,
    segs: List[Tuple[int, int, float]],
    coronal_tris: List[Tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]],
    total_perimeter: float,
) -> Tuple[float, float, float, float]:
    """Exact continuous segment-to-surface elevation evaluation with 1D coronal upper envelope.

    Every triangle plane evaluation is strictly clamped to ``[min(z0, z1, z2), max(z0, z1, z2)]``
    so edge-tolerance clipping can never extrapolate above or below the triangle vertices.
    Returns ``(coverage_fraction, max_subgingival_depth, max_supragingival_exposure, mean_signed_depth)``.
    """
    covered_len = 0.0
    weighted_depth_sum = 0.0
    max_sub = 0.0
    max_sup = 0.0

    # Precompute 2D AABBs of coronal triangles for fast segment broadphase.
    n_t = len(coronal_tris)
    if n_t == 0:
        return 0.0, 0.0, 0.0, 0.0

    tri_u_min = [min(t[0], t[3], t[6]) for t in coronal_tris]
    tri_u_max = [max(t[0], t[3], t[6]) for t in coronal_tris]
    tri_v_min = [min(t[1], t[4], t[7]) for t in coronal_tris]
    tri_v_max = [max(t[1], t[4], t[7]) for t in coronal_tris]

    for idx_a, idx_b, seg_len in segs:
        ax, ay, az = float(uvz[idx_a, 0]), float(uvz[idx_a, 1]), float(uvz[idx_a, 2])
        bx, by, bz = float(uvz[idx_b, 0]), float(uvz[idx_b, 1]), float(uvz[idx_b, 2])
        su_min, su_max = (ax, bx) if ax <= bx else (bx, ax)
        sv_min, sv_max = (ay, by) if ay <= by else (by, ay)

        # Collect (t0, t1, a_lin, b_lin, z_lo, z_hi) where z_T(t) = clamp(a_lin + b_lin * t, z_lo, z_hi).
        pieces: List[Tuple[float, float, float, float, float, float]] = []
        point_hits: List[Tuple[float, float]] = []
        du = bx - ax
        dv = by - ay
        dz_m = bz - az

        for ti in range(n_t):
            if (
                tri_u_max[ti] < su_min - 1e-9
                or tri_u_min[ti] > su_max + 1e-9
                or tri_v_max[ti] < sv_min - 1e-9
                or tri_v_min[ti] > sv_max + 1e-9
            ):
                continue
            x0, y0, z0, x1, y1, _z1, x2, y2, _z2, _h0, gu, gv, z_lo, z_hi = coronal_tris[ti]
            clipped = _clip_segment_to_ccw_tri_2d(ax, ay, bx, by, x0, y0, x1, y1, x2, y2)
            if clipped is None:
                continue
            t0, t1 = clipped
            a_lin = z0 + gu * (ax - x0) + gv * (ay - y0)
            b_lin = gu * du + gv * dv
            if t1 - t0 <= 1e-12:
                tm = 0.5 * (t0 + t1)
                point_hits.append((tm, _clamp_z(a_lin + b_lin * tm, z_lo, z_hi)))
            else:
                zt0 = a_lin + b_lin * t0
                zt1 = a_lin + b_lin * t1
                if z_lo <= zt0 <= z_hi and z_lo <= zt1 <= z_hi:
                    pieces.append((t0, t1, a_lin, b_lin, z_lo, z_hi))
                elif zt0 >= z_hi and zt1 >= z_hi:
                    pieces.append((t0, t1, z_hi, 0.0, z_lo, z_hi))
                elif zt0 <= z_lo and zt1 <= z_lo:
                    pieces.append((t0, t1, z_lo, 0.0, z_lo, z_hi))
                else:
                    t_cuts = [t0, t1]
                    if abs(b_lin) > 1e-18:
                        for zbnd in (z_lo, z_hi):
                            tc = (zbnd - a_lin) / b_lin
                            if t0 + 1e-14 < tc < t1 - 1e-14:
                                t_cuts.append(tc)
                    t_cuts.sort()
                    for ci in range(len(t_cuts) - 1):
                        ca, cb = t_cuts[ci], t_cuts[ci + 1]
                        if cb - ca <= 1e-13:
                            continue
                        cm = 0.5 * (ca + cb)
                        zm = a_lin + b_lin * cm
                        if zm >= z_hi:
                            pieces.append((ca, cb, z_hi, 0.0, z_lo, z_hi))
                        elif zm <= z_lo:
                            pieces.append((ca, cb, z_lo, 0.0, z_lo, z_hi))
                        else:
                            pieces.append((ca, cb, a_lin, b_lin, z_lo, z_hi))

        if not pieces:
            continue

        # Collect exact breakpoints (endpoints + pairwise line intersections on overlapping intervals).
        raw_bps: List[float] = []
        for t0, t1, _al, _bl, _zlo, _zhi in pieces:
            raw_bps.append(t0)
            raw_bps.append(t1)
        m_p = len(pieces)
        for i in range(m_p):
            t0i, t1i, ai, bi, _zli, _zhi = pieces[i]
            for j in range(i + 1, m_p):
                t0j, t1j, aj, bj, _zlj, _zhj = pieces[j]
                lo = t0i if t0i >= t0j else t0j
                hi = t1i if t1i <= t1j else t1j
                if hi - lo <= 1e-12:
                    continue
                db = bi - bj
                if abs(db) > 1e-15:
                    tc = (aj - ai) / db
                    if lo + 1e-12 < tc < hi - 1e-12:
                        raw_bps.append(tc)

        raw_bps.sort()
        bps: List[float] = [raw_bps[0]]
        for bp in raw_bps[1:]:
            if bp - bps[-1] > 1e-12:
                bps.append(bp)

        for k_bp in range(len(bps) - 1):
            ta = bps[k_bp]
            tb = bps[k_bp + 1]
            dt = tb - ta
            if dt <= 1e-12:
                continue
            tm = 0.5 * (ta + tb)
            best_z = -math.inf
            best_a = 0.0
            best_b = 0.0
            best_zlo = 0.0
            best_zhi = 0.0
            found = False
            for t0, t1, a_lin, b_lin, z_lo, z_hi in pieces:
                if t0 <= tm + 1e-13 and tm <= t1 + 1e-13:
                    zm_tri = _clamp_z(a_lin + b_lin * tm, z_lo, z_hi)
                    if (not found) or (zm_tri > best_z):
                        found = True
                        best_z = zm_tri
                        best_a = a_lin
                        best_b = b_lin
                        best_zlo = z_lo
                        best_zhi = z_hi
            if not found:
                continue

            za_tri = _clamp_z(best_a + best_b * ta, best_zlo, best_zhi)
            zb_tri = _clamp_z(best_a + best_b * tb, best_zlo, best_zhi)
            da = za_tri - (az + dz_m * ta)
            db_val = zb_tri - (az + dz_m * tb)
            sub_loc = max(0.0, da, db_val)
            sup_loc = max(0.0, -da, -db_val)
            if sub_loc > max_sub:
                max_sub = sub_loc
            if sup_loc > max_sup:
                max_sup = sup_loc
            seg_piece_len = seg_len * dt
            covered_len += seg_piece_len
            weighted_depth_sum += seg_piece_len * 0.5 * (da + db_val)

        # Include exact point-contact peaks that lie strictly above/within covered domain.
        for tp, zp in point_hits:
            if any(t0 <= tp + 1e-11 and tp <= t1 + 1e-11 for t0, t1, _a, _b, _zl, _zh in pieces):
                # Only update if it sits above the upper envelope at tp
                env_z = max(
                    _clamp_z(a_lin + b_lin * tp, z_lo, z_hi)
                    for t0, t1, a_lin, b_lin, z_lo, z_hi in pieces
                    if t0 <= tp + 1e-11 and tp <= t1 + 1e-11
                )
                if zp > env_z:
                    d_pt = zp - (az + dz_m * tp)
                    if d_pt > max_sub:
                        max_sub = d_pt
                    if -d_pt > max_sup:
                        max_sup = -d_pt

    cov_frac = min(1.0, max(0.0, covered_len / total_perimeter)) if total_perimeter > 0.0 else 0.0
    if covered_len <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    mean_depth = weighted_depth_sum / covered_len
    if mean_depth > max_sub:
        mean_depth = max_sub
    elif mean_depth < -max_sup:
        mean_depth = -max_sup
    return _clean_zero(cov_frac), _clean_zero(max_sub), _clean_zero(max_sup), _clean_zero(mean_depth)


def _norm_angle_2pi(ang: float) -> float:
    two_pi = 2.0 * math.pi
    val = ang % two_pi
    if val >= two_pi:
        val = 0.0
    return val


def _evaluate_circular_cuff_margin_elevation(
    radius: float,
    cuff_z: float,
    coronal_tris: List[Tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float]],
) -> Tuple[float, float, float, float]:
    """Exact continuous circle-to-surface elevation evaluation with clamped plane evaluation & exact integral."""
    two_pi = 2.0 * math.pi
    if not coronal_tris:
        return 0.0, 0.0, 0.0, 0.0

    # Each arc entry is (a0, a1, h0, c_cos, c_sin, z_lo, z_hi) on [0, 2*pi] with a0 < a1.
    arcs: List[Tuple[float, float, float, float, float, float, float]] = []
    extra_bps: List[float] = []

    for x0, y0, _z0, x1, y1, _z1, x2, y2, _z2, h0, gu, gv, z_lo, z_hi in coronal_tris:
        # Quick 2D AABB reject against [-radius, radius]^2
        if (
            max(x0, x1, x2) < -radius - 1e-9
            or min(x0, x1, x2) > radius + 1e-9
            or max(y0, y1, y2) < -radius - 1e-9
            or min(y0, y1, y2) > radius + 1e-9
        ):
            continue

        c_cos = gu * radius
        c_sin = gv * radius

        # Collect exact circle-edge intersection angles + on-circle triangle vertices.
        raw_angs: List[float] = []
        for vx, vy in ((x0, y0), (x1, y1), (x2, y2)):
            if abs(math.hypot(vx, vy) - radius) <= 1e-9 * max(1.0, radius):
                raw_angs.append(_norm_angle_2pi(math.atan2(vy, vx)))
        for ax, ay, bx, by in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
            for t in _segment_circle_roots(ax, ay, bx, by, radius):
                px = ax + t * (bx - ax)
                py = ay + t * (by - ay)
                raw_angs.append(_norm_angle_2pi(math.atan2(py, px)))

        raw_angs.sort()
        angs: List[float] = []
        for ang in raw_angs:
            if not angs or abs(ang - angs[-1]) > 1e-10:
                angs.append(ang)
        if len(angs) >= 2 and abs((angs[0] + two_pi) - angs[-1]) <= 1e-10:
            angs.pop()

        tri_intervals: List[Tuple[float, float]] = []
        if len(angs) < 2:
            # Circle either completely inside triangle or disjoint (or single tangent point).
            probe_ang = (angs[0] + math.pi) if len(angs) == 1 else 0.0
            if _point_in_ccw_tri_2d(
                radius * math.cos(probe_ang), radius * math.sin(probe_ang), x0, y0, x1, y1, x2, y2
            ):
                tri_intervals.append((0.0, two_pi))
        else:
            m_a = len(angs)
            for k in range(m_a):
                a0 = angs[k]
                a1 = angs[k + 1] if (k + 1 < m_a) else (angs[0] + two_pi)
                if a1 - a0 <= 1e-11:
                    continue
                amid = 0.5 * (a0 + a1)
                if _point_in_ccw_tri_2d(radius * math.cos(amid), radius * math.sin(amid), x0, y0, x1, y1, x2, y2):
                    if a1 <= two_pi + 1e-12:
                        tri_intervals.append((a0, min(two_pi, a1)))
                    else:
                        if two_pi - a0 > 1e-11:
                            tri_intervals.append((a0, two_pi))
                        rem = a1 - two_pi
                        if rem > 1e-11:
                            tri_intervals.append((0.0, rem))

        if not tri_intervals:
            continue

        # Add exact interior gradient extrema angles and [z_lo, z_hi] clamp crossings as breakpoints.
        g_amp = math.hypot(c_cos, c_sin)
        ext_angles: List[float] = []
        if g_amp > 1e-15:
            phi_g = _norm_angle_2pi(math.atan2(c_sin, c_cos))
            ext_angles.append(phi_g)
            ext_angles.append(_norm_angle_2pi(phi_g + math.pi))
            for zbnd in (z_lo, z_hi):
                rhs_b = (zbnd - h0) / g_amp
                if -1.0 <= rhs_b <= 1.0:
                    d_ang = math.acos(max(-1.0, min(1.0, rhs_b)))
                    ext_angles.append(_norm_angle_2pi(phi_g + d_ang))
                    ext_angles.append(_norm_angle_2pi(phi_g - d_ang))

        for a0, a1 in tri_intervals:
            arcs.append((a0, a1, h0, c_cos, c_sin, z_lo, z_hi))
            for pe in ext_angles:
                if a0 + 1e-11 < pe < a1 - 1e-11:
                    extra_bps.append(pe)

    if not arcs:
        return 0.0, 0.0, 0.0, 0.0

    # Collect all breakpoints: arc endpoints, interior extrema, and pairwise exact curve crossings.
    raw_bps: List[float] = list(extra_bps)
    for a0, a1, _h0, _cc, _cs, _zl, _zh in arcs:
        raw_bps.append(a0)
        raw_bps.append(a1)

    m_arcs = len(arcs)
    for i in range(m_arcs):
        a0i, a1i, h0i, cci, csi, _zli, _zhi = arcs[i]
        for j in range(i + 1, m_arcs):
            a0j, a1j, h0j, ccj, csj, _zlj, _zhj = arcs[j]
            lo = a0i if a0i >= a0j else a0j
            hi = a1i if a1i <= a1j else a1j
            if hi - lo <= 1e-11:
                continue
            dh = h0i - h0j
            dc = cci - ccj
            ds = csi - csj
            amp = math.hypot(dc, ds)
            if amp <= 1e-15:
                continue
            rhs = -dh / amp
            if -1.0 <= rhs <= 1.0:
                base_ang = math.atan2(ds, dc)
                delta_ang = math.acos(max(-1.0, min(1.0, rhs)))
                for cand in (base_ang + delta_ang, base_ang - delta_ang):
                    phi_c = _norm_angle_2pi(cand)
                    if lo + 1e-11 < phi_c < hi - 1e-11:
                        raw_bps.append(phi_c)

    raw_bps.sort()
    bps: List[float] = [raw_bps[0]]
    for bp in raw_bps[1:]:
        if bp - bps[-1] > 1e-11:
            bps.append(bp)

    covered_rad = 0.0
    integral_depth = 0.0
    max_sub = 0.0
    max_sup = 0.0

    for k in range(len(bps) - 1):
        pa = bps[k]
        pb = bps[k + 1]
        dphi = pb - pa
        if dphi <= 1e-11:
            continue
        pmid = 0.5 * (pa + pb)
        cm = math.cos(pmid)
        sm = math.sin(pmid)
        best_z = -math.inf
        best_h0 = 0.0
        best_cc = 0.0
        best_cs = 0.0
        best_zlo = 0.0
        best_zhi = 0.0
        found = False
        for a0, a1, h0, cc, cs, z_lo, z_hi in arcs:
            if a0 <= pmid + 1e-12 and pmid <= a1 + 1e-12:
                zm = _clamp_z(h0 + cc * cm + cs * sm, z_lo, z_hi)
                if (not found) or (zm > best_z):
                    found = True
                    best_z = zm
                    best_h0 = h0
                    best_cc = cc
                    best_cs = cs
                    best_zlo = z_lo
                    best_zhi = z_hi
        if not found:
            continue

        za = _clamp_z(best_h0 + best_cc * math.cos(pa) + best_cs * math.sin(pa), best_zlo, best_zhi)
        zb = _clamp_z(best_h0 + best_cc * math.cos(pb) + best_cs * math.sin(pb), best_zlo, best_zhi)
        da = za - cuff_z
        db = zb - cuff_z
        sub_loc = max(0.0, da, db)
        sup_loc = max(0.0, -da, -db)
        if sub_loc > max_sub:
            max_sub = sub_loc
        if sup_loc > max_sup:
            max_sup = sup_loc

        # Exact analytical integral over [pa, pb], respecting [best_zlo, best_zhi] clamping.
        covered_rad += dphi
        raw_mid = best_h0 + best_cc * cm + best_cs * sm
        if raw_mid >= best_zhi:
            int_piece = (best_zhi - cuff_z) * dphi
        elif raw_mid <= best_zlo:
            int_piece = (best_zlo - cuff_z) * dphi
        else:
            int_piece = (
                (best_h0 - cuff_z) * dphi
                + best_cc * (math.sin(pb) - math.sin(pa))
                - best_cs * (math.cos(pb) - math.cos(pa))
            )
            lo_int = min(da, db) * dphi
            hi_int = max(da, db) * dphi
            if int_piece < lo_int:
                int_piece = lo_int
            elif int_piece > hi_int:
                int_piece = hi_int
        integral_depth += int_piece

    cov_frac = min(1.0, max(0.0, covered_rad / two_pi))
    if covered_rad <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    mean_depth = integral_depth / covered_rad
    if mean_depth > max_sub:
        mean_depth = max_sub
    elif mean_depth < -max_sup:
        mean_depth = -max_sup
    return _clean_zero(cov_frac), _clean_zero(max_sub), _clean_zero(max_sup), _clean_zero(mean_depth)


def _clip_poly3_halfspace(
    poly: List[Tuple[float, float, float]],
    eval_fn: Any,
) -> List[Tuple[float, float, float]]:
    """Sutherland-Hodgman clip of 3D convex polygon against halfspace ``eval_fn(p) >= -1e-12``."""
    if not poly:
        return []
    out: List[Tuple[float, float, float]] = []
    n = len(poly)
    tol = -1e-12
    for i in range(n):
        p_a = poly[i]
        p_b = poly[(i + 1) % n]
        fa = float(eval_fn(p_a))
        fb = float(eval_fn(p_b))
        in_a = fa >= tol
        in_b = fb >= tol
        if in_a and in_b:
            out.append(p_b)
        elif in_a and not in_b:
            denom = fa - fb
            if abs(denom) > 1e-18:
                t = max(0.0, min(1.0, fa / denom))
                out.append(
                    (
                        p_a[0] + t * (p_b[0] - p_a[0]),
                        p_a[1] + t * (p_b[1] - p_a[1]),
                        p_a[2] + t * (p_b[2] - p_a[2]),
                    )
                )
        elif (not in_a) and in_b:
            denom = fa - fb
            if abs(denom) > 1e-18:
                t = max(0.0, min(1.0, fa / denom))
                out.append(
                    (
                        p_a[0] + t * (p_b[0] - p_a[0]),
                        p_a[1] + t * (p_b[1] - p_a[1]),
                        p_a[2] + t * (p_b[2] - p_a[2]),
                    )
                )
            out.append(p_b)
    return out


def _closest_point_to_origin_on_seg3(
    p_a: Tuple[float, float, float],
    p_b: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    du = p_b[0] - p_a[0]
    dv = p_b[1] - p_a[1]
    denom = du * du + dv * dv
    if denom <= 1e-24:
        return p_a
    t = -(p_a[0] * du + p_a[1] * dv) / denom
    if t <= 0.0:
        return p_a
    if t >= 1.0:
        return p_b
    return (p_a[0] + t * du, p_a[1] + t * dv, p_a[2] + t * (p_b[2] - p_a[2]))


def _collect_axial_origin_zs(
    poly: List[Tuple[float, float, float]],
    p0: Tuple[float, float, float],
    nx: float,
    ny: float,
    nz: float,
    nlen: float,
) -> List[float]:
    """Return axial height(s) ``z`` where the 3D convex polygon ``poly`` intersects the axis ``(0, 0)``."""
    axial_zs: List[float] = []
    n_p = len(poly)
    if n_p == 0:
        return axial_zs

    for k in range(n_p):
        pa = poly[k]
        if math.hypot(pa[0], pa[1]) <= 1e-11:
            axial_zs.append(pa[2])
        if n_p >= 2:
            pb = poly[(k + 1) % n_p]
            q = _closest_point_to_origin_on_seg3(pa, pb)
            if math.hypot(q[0], q[1]) <= 1e-11:
                axial_zs.append(q[2])

    if n_p >= 3 and abs(nz) > 1e-12 * nlen:
        sgn_2d = 1.0 if nz > 0.0 else -1.0
        in_2d = True
        has_nondegen = False
        for k in range(n_p):
            pa = poly[k]
            pb = poly[(k + 1) % n_p]
            ex = pb[0] - pa[0]
            ey = pb[1] - pa[1]
            elen = math.hypot(ex, ey)
            if elen <= 1e-15:
                continue
            has_nondegen = True
            s_dist = sgn_2d * (pa[0] * pb[1] - pa[1] * pb[0]) / elen
            if s_dist < -1e-11:
                in_2d = False
                break
        if in_2d and has_nondegen:
            z_0 = p0[2] + (nx * p0[0] + ny * p0[1]) / nz
            if math.isfinite(z_0):
                z_lo_p = min(pt[2] for pt in poly)
                z_hi_p = max(pt[2] for pt in poly)
                axial_zs.append(_clamp_z(z_0, z_lo_p, z_hi_p))

    return axial_zs


def _evaluate_soft_tissue_blanching(
    u_all: np.ndarray,
    v_all: np.ndarray,
    z_all: np.ndarray,
    f_arr: np.ndarray,
    is_closed_face: np.ndarray,
    platform_radius_mm: float,
    gingival_cuff_height_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
) -> float:
    """Exact continuous radial soft-tissue blanching / overcompression of transmucosal sulcus wall triangles.

    Evaluates exact continuous radial intrusion ``r_emerg(z, theta) - r`` for every lateral gingival
    sulcus/mucosal wall triangle (``|n . w_hat| < 0.85``) clipped into the emergence height envelope
    ``0 <= z <= z_margin(theta)``, including strictly interior axial ``(0, 0)`` tissue obstructions.
    On watertight closed components, downward-facing apical/periosteal back-faces (``n_z / |n| < -1e-6``)
    and outward-facing exterior cast walls (``n_u * u + n_v * v >= 0`` away from the emergence axis)
    are culled cleanly so closed cast undersides never trigger phantom blanching.
    """
    if margin_uvz is None:
        r_m_max = platform_radius_mm
        z_m_max = gingival_cuff_height_mm
    else:
        r_verts = np.hypot(margin_uvz[:, 0], margin_uvz[:, 1])
        r_m_max = max(platform_radius_mm, float(np.max(r_verts)))
        z_m_max = max(0.0, float(np.max(margin_uvz[:, 2])))

    if z_m_max <= 1e-12:
        return 0.0

    # Vectorized broadphase for lateral gingival triangles intersecting cylinder r <= r_m_max, z in [0, z_m_max].
    u_tri = u_all[f_arr]
    v_tri = v_all[f_arr]
    z_tri = z_all[f_arr]
    pad = r_m_max + 1e-6
    cand_mask = (
        (np.min(u_tri, axis=1) <= pad)
        & (np.max(u_tri, axis=1) >= -pad)
        & (np.min(v_tri, axis=1) <= pad)
        & (np.max(v_tri, axis=1) >= -pad)
        & (np.max(z_tri, axis=1) >= -1e-9)
        & (np.min(z_tri, axis=1) <= z_m_max + 1e-9)
    )
    cand_ids = np.flatnonzero(cand_mask)
    if len(cand_ids) == 0:
        return 0.0

    # Precompute margin sector data when explicit margin_curve_lps is supplied.
    sectors: List[Tuple[float, float, float, float, float, float, float, float, float]] = []
    if margin_uvz is not None:
        for ia, ib, _slen in margin_segs:
            ua, va, za = float(margin_uvz[ia, 0]), float(margin_uvz[ia, 1]), float(margin_uvz[ia, 2])
            ub, vb, zb = float(margin_uvz[ib, 0]), float(margin_uvz[ib, 1]), float(margin_uvz[ib, 2])
            w_cross = ua * vb - va * ub
            if abs(w_cross) <= 1e-14:
                continue
            sgn = 1.0 if w_cross > 0.0 else -1.0
            sectors.append((ua, va, za, ub, vb, zb, ub - ua, vb - va, sgn))

    max_blanch = 0.0

    def _eval_axial_blanch_at_z(z_0: float) -> None:
        nonlocal max_blanch
        if z_0 < -1e-11 or z_0 > z_m_max + 1e-10:
            return
        z_cl = 0.0 if z_0 < 0.0 else z_0
        if margin_uvz is None:
            if z_cl <= gingival_cuff_height_mm + 1e-10:
                if platform_radius_mm > max_blanch:
                    max_blanch = platform_radius_mm
            return
        for ua, va, za, ub, vb, zb, eu, ev, _sgn in sectors:
            dz_m = zb - za
            z_hi_s = za if za >= zb else zb
            z_lo_s = zb if za >= zb else za
            if z_hi_s <= 1e-12 or z_hi_s < z_cl - 1e-10:
                continue
            lam_lo = 0.0
            lam_hi = 1.0
            if z_lo_s < z_cl:
                if abs(dz_m) <= 1e-15:
                    continue
                lam_cut = (z_cl - za) / dz_m
                lam_cut = 0.0 if lam_cut < 0.0 else (1.0 if lam_cut > 1.0 else lam_cut)
                if dz_m > 0.0:
                    lam_lo = lam_cut
                else:
                    lam_hi = lam_cut
            if lam_hi < lam_lo - 1e-12:
                continue
            if lam_lo > lam_hi:
                lam_lo = lam_hi = 0.5 * (lam_lo + lam_hi)

            cand_lams = [lam_lo, lam_hi]
            if abs(dz_m) > 1e-15 and lam_hi - lam_lo > 1e-12:
                c0 = ua * ua + va * va
                c1 = 2.0 * (ua * eu + va * ev)
                c2 = eu * eu + ev * ev
                p0_c = c1 * za - 2.0 * c0 * dz_m
                p1_c = 2.0 * c2 * za - c1 * dz_m
                k_c = 2.0 * platform_radius_mm * dz_m
                k2 = k_c * k_c
                q2 = p1_c * p1_c - k2 * c2
                q1 = 2.0 * p0_c * p1_c - k2 * c1
                q0 = p0_c * p0_c - k2 * c0
                q_scale = max(1.0, abs(q1), abs(q0))
                if abs(q2) <= 1e-14 * q_scale:
                    if abs(q1) > 1e-18:
                        rt = -q0 / q1
                        if lam_lo < rt < lam_hi:
                            cand_lams.append(rt)
                else:
                    disc = q1 * q1 - 4.0 * q2 * q0
                    if disc >= 0.0:
                        sd = math.sqrt(disc)
                        for rt in ((-q1 - sd) / (2.0 * q2), (-q1 + sd) / (2.0 * q2)):
                            if lam_lo < rt < lam_hi:
                                cand_lams.append(rt)

            for lam in cand_lams:
                z_m = za + lam * dz_m
                if z_m <= 1e-12 or z_cl > z_m + 1e-10:
                    continue
                r_m = math.hypot(ua + lam * eu, va + lam * ev)
                frac = min(1.0, max(0.0, z_cl / z_m))
                r_emerg = platform_radius_mm + frac * (r_m - platform_radius_mm)
                if r_emerg > max_blanch:
                    max_blanch = r_emerg

    for fi in cand_ids.tolist():
        i0, i1, i2 = int(f_arr[fi, 0]), int(f_arr[fi, 1]), int(f_arr[fi, 2])
        p0 = (float(u_all[i0]), float(v_all[i0]), float(z_all[i0]))
        p1 = (float(u_all[i1]), float(v_all[i1]), float(z_all[i1]))
        p2 = (float(u_all[i2]), float(v_all[i2]), float(z_all[i2]))

        # Check lateral wall orientation |n . w_hat| < _SULCUS_WALL_MAX_ABS_NZ.
        e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        nlen = math.hypot(nx, ny, nz)
        if nlen <= 1e-15:
            continue
        nx_u = nx / nlen
        ny_u = ny / nlen
        nz_u = nz / nlen
        if abs(nz_u) >= _SULCUS_WALL_MAX_ABS_NZ:
            continue

        is_closed = bool(is_closed_face[fi])
        if is_closed and nz_u < -1e-6:
            # Closed downward-facing apical/periosteal back-face cannot be an intruding lateral sulcus wall.
            continue

        # Exact Sutherland-Hodgman clip of triangle against vertical emergence band 0 <= z <= z_m_max.
        poly = _clip_poly3_halfspace([p0, p1, p2], lambda pt: pt[2])
        if not poly:
            continue
        poly = _clip_poly3_halfspace(poly, lambda pt: z_m_max - pt[2])
        if not poly:
            continue

        if is_closed:
            # Cull closed exterior cast walls pointing radially away from the emergence axis (n_u*u + n_v*v >= 0),
            # keeping only the inward-facing half (n_u*u + n_v*v <= 0) for sloped closed faces straddling the axis.
            if not any((nx_u * pt[0] + ny_u * pt[1]) < -1e-9 for pt in poly):
                continue
            poly = _clip_poly3_halfspace(
                poly, lambda pt, _nx=nx_u, _ny=ny_u: -(_nx * pt[0] + _ny * pt[1])
            )
            if not poly:
                continue

        # Catch strictly interior (and boundary/vertical) axial (0, 0) tissue obstructions!
        axial_zs = _collect_axial_origin_zs(poly, p0, nx, ny, nz, nlen)
        if axial_zs:
            z_ax_lo = min(axial_zs)
            z_ax_hi = max(axial_zs)
            _eval_axial_blanch_at_z(z_ax_lo)
            if z_ax_hi - z_ax_lo > 1e-12:
                _eval_axial_blanch_at_z(z_ax_hi)
                if margin_uvz is not None:
                    for ua, va, za, ub, vb, zb, _eu, _ev, _sgn in sectors:
                        if z_ax_lo - 1e-10 <= za <= z_ax_hi + 1e-10 and za > 1e-12:
                            r_a = math.hypot(ua, va)
                            if r_a > max_blanch:
                                max_blanch = r_a
                        if z_ax_lo - 1e-10 <= zb <= z_ax_hi + 1e-10 and zb > 1e-12:
                            r_b = math.hypot(ub, vb)
                            if r_b > max_blanch:
                                max_blanch = r_b

        if margin_uvz is None:
            # Analytical circular cuff of constant radius R_p for z in [0, gingival_cuff_height_mm].
            n_p = len(poly)
            for k in range(n_p):
                pa = poly[k]
                pb = poly[(k + 1) % n_p]
                for pt in (pa, _closest_point_to_origin_on_seg3(pa, pb)):
                    r_pt = math.hypot(pt[0], pt[1])
                    if r_pt < platform_radius_mm:
                        bl = platform_radius_mm - r_pt
                        if bl > max_blanch:
                            max_blanch = bl
            continue

        # Explicit closed margin polyline: clip wall polygon against each angular sector wedge cleanly.
        for ua, va, za, ub, vb, zb, eu, ev, sgn in sectors:
            # Quick check: does any vertex of poly fall near/inside the wedge half-spaces?
            poly_k = _clip_poly3_halfspace(poly, lambda pt, _ua=ua, _va=va, _s=sgn: _s * (_ua * pt[1] - _va * pt[0]))
            if not poly_k:
                continue
            poly_k = _clip_poly3_halfspace(poly_k, lambda pt, _ub=ub, _vb=vb, _s=sgn: _s * (pt[0] * _vb - pt[1] * _ub))
            if not poly_k:
                continue

            dz_m = zb - za

            def _sector_margin_rz(pt: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
                u_p, v_p = pt[0], pt[1]
                r_p = math.hypot(u_p, v_p)
                if r_p <= 1e-12:
                    return None
                denom = u_p * ev - v_p * eu
                if abs(denom) <= 1e-18:
                    return None
                lam = (ua * v_p - va * u_p) / denom
                if lam < -1e-9 or lam > 1.0 + 1e-9:
                    return None
                lam_c = 0.0 if lam < 0.0 else (1.0 if lam > 1.0 else lam)
                qx = ua + lam_c * eu
                qy = va + lam_c * ev
                r_m = (qx * u_p + qy * v_p) / r_p
                if r_m <= 0.0:
                    return None
                return r_m, za + lam_c * dz_m

            def _eval_blanch_pt(pt: Tuple[float, float, float]) -> None:
                nonlocal max_blanch
                if pt[2] < -1e-11:
                    return
                rz = _sector_margin_rz(pt)
                if rz is None:
                    return
                r_m, z_m = rz
                if z_m <= 1e-12 or pt[2] > z_m + 1e-10:
                    return
                frac = min(1.0, max(0.0, pt[2] / z_m))
                r_emerg = platform_radius_mm + frac * (r_m - platform_radius_mm)
                r_pt = math.hypot(pt[0], pt[1])
                bl = r_emerg - r_pt
                if bl > max_blanch:
                    max_blanch = bl

            def _roof_roots_on_seg(
                pa: Tuple[float, float, float],
                pb: Tuple[float, float, float],
            ) -> List[float]:
                du = pb[0] - pa[0]
                dv = pb[1] - pa[1]
                dz = pb[2] - pa[2]
                # Exact quadratic: (pa.z + t*dz - za)*(d0 + t*d1) - dz_m*(n0 + t*n1) = 0
                d0 = pa[0] * ev - pa[1] * eu
                d1 = du * ev - dv * eu
                n0 = ua * pa[1] - va * pa[0]
                n1 = ua * dv - va * du
                z0_off = pa[2] - za
                c2 = dz * d1
                c1 = z0_off * d1 + dz * d0 - dz_m * n1
                c0 = z0_off * d0 - dz_m * n0
                roots_out: List[float] = []
                scale_c = max(1.0, abs(c1), abs(c0))
                if abs(c2) <= 1e-14 * scale_c:
                    if abs(c1) > 1e-18:
                        rt = -c0 / c1
                        if -1e-11 <= rt <= 1.0 + 1e-11:
                            roots_out.append(max(0.0, min(1.0, rt)))
                else:
                    disc = c1 * c1 - 4.0 * c2 * c0
                    if disc >= -1e-12 * max(1.0, c1 * c1, abs(c2 * c0)):
                        sd = math.sqrt(max(0.0, disc))
                        q_cit = -0.5 * (c1 + math.copysign(sd, c1))
                        cands: List[float] = []
                        if abs(q_cit) > 1e-18:
                            cands.append(q_cit / c2)
                            cands.append(c0 / q_cit)
                        else:
                            cands.append(-0.5 * c1 / c2)
                        for rt in cands:
                            if -1e-11 <= rt <= 1.0 + 1e-11:
                                rc = max(0.0, min(1.0, rt))
                                if not any(abs(rc - r_ex) <= 1e-11 for r_ex in roots_out):
                                    roots_out.append(rc)
                roots_out.sort()
                return roots_out

            # Collect vertices inside roof, exact edge-roof crossings, and interior closest-to-origin points.
            roof_pts: List[Tuple[float, float, float]] = []
            in_pts: List[Tuple[float, float, float]] = []
            n_pk = len(poly_k)
            for k in range(n_pk):
                pa = poly_k[k]
                pb = poly_k[(k + 1) % n_pk]
                rza = _sector_margin_rz(pa)
                if rza is not None and pa[2] <= rza[1] + 1e-10:
                    in_pts.append(pa)
                    _eval_blanch_pt(pa)
                    if abs(pa[2] - rza[1]) <= 1e-9:
                        roof_pts.append(pa)

                raw_rts = _roof_roots_on_seg(pa, pb)
                inner_rts = [rt for rt in raw_rts if 1e-11 < rt < 1.0 - 1e-11]
                ts = [0.0] + inner_rts + [1.0]
                for rt in inner_rts:
                    rp = (pa[0] + rt * (pb[0] - pa[0]), pa[1] + rt * (pb[1] - pa[1]), pa[2] + rt * (pb[2] - pa[2]))
                    roof_pts.append(rp)
                    in_pts.append(rp)
                    _eval_blanch_pt(rp)
                for idx_s in range(len(ts) - 1):
                    t_s0, t_s1 = ts[idx_s], ts[idx_s + 1]
                    if t_s1 - t_s0 <= 1e-12:
                        continue
                    q0 = (pa[0] + t_s0 * (pb[0] - pa[0]), pa[1] + t_s0 * (pb[1] - pa[1]), pa[2] + t_s0 * (pb[2] - pa[2]))
                    q1 = (pa[0] + t_s1 * (pb[0] - pa[0]), pa[1] + t_s1 * (pb[1] - pa[1]), pa[2] + t_s1 * (pb[2] - pa[2]))
                    qc_seg = _closest_point_to_origin_on_seg3(q0, q1)
                    _eval_blanch_pt(qc_seg)

            # Check interior closest-point-to-origin along every top-rim chord between roof crossings!
            if len(roof_pts) >= 2:
                # Reference interior anchor in triangle below roof (for projecting curved roof chords cleanly onto T).
                if in_pts:
                    inv_m = 1.0 / float(len(in_pts))
                    c_in = (
                        sum(p[0] for p in in_pts) * inv_m,
                        sum(p[1] for p in in_pts) * inv_m,
                        sum(p[2] for p in in_pts) * inv_m,
                    )
                else:
                    c_in = roof_pts[0]
                for ri in range(len(roof_pts)):
                    for rj in range(ri + 1, len(roof_pts)):
                        q_chord = _closest_point_to_origin_on_seg3(roof_pts[ri], roof_pts[rj])
                        _eval_blanch_pt(q_chord)
                        # If scalloped roof curved slightly below chord midpoint, snap along in-triangle segment c_in -> q_chord.
                        rz_q = _sector_margin_rz(q_chord)
                        if rz_q is not None and q_chord[2] > rz_q[1] + 1e-10:
                            for rt in _roof_roots_on_seg(c_in, q_chord):
                                q_snap = (
                                    c_in[0] + rt * (q_chord[0] - c_in[0]),
                                    c_in[1] + rt * (q_chord[1] - c_in[1]),
                                    c_in[2] + rt * (q_chord[2] - c_in[2]),
                                )
                                _eval_blanch_pt(q_snap)

    return _clean_zero(max_blanch)


# =============================================================================
# Public Evaluation Entrypoint
# =============================================================================


def evaluate_custom_abutment_qc(
    abutment_spec: CustomAbutmentSpec,
    gingival_vertices_lps: Any,
    gingival_faces: Any,
    *,
    thresholds: CustomAbutmentThresholds,
    is_esthetic_zone: bool = True,
    case_id: str = "ABT-11",
) -> CustomAbutmentQC:
    """Evaluate exact ``SE(3) 1000 mm``-invariant custom Ti-Base / hybrid abutment QC in ``CBCT_LPS`` (mm).

    - Welds coincident vertices on the gingival mesh prior to full manifold, orientation,
      pinched-vertex, closed signed-volume, and Möller self-intersection checks.
    - Evaluates the exact continuous 3D circumferential cement-margin curve (explicit closed
      polyline ``margin_curve_lps`` or analytical circular cuff at ``r=platform_radius_mm``,
      ``z=gingival_cuff_height_mm``) against the coronal gingival surface envelope.
    - Fails closed ``status="UNKNOWN"`` with ``("NO_GINGIVAL_SURFACE_OVERLAP",)`` when the gingival
      surface does not fully cover the 360-degree cement-margin footprint.
    """
    spec_dict, margin_perim, max_flare_deg = _validate_abutment_spec_raw(abutment_spec)
    th_dict = _validate_thresholds_raw(thresholds)
    if type(is_esthetic_zone) is not bool:
        raise CustomAbutmentError("is_esthetic_zone: INVALID_BOOL")
    clean_case_id = _guard_identifier(case_id, "case_id")

    v_w, f_w, is_closed_face = _weld_and_validate_gingival_mesh(gingival_vertices_lps, gingival_faces)

    plat: Tuple[float, float, float] = spec_dict["platform_center_lps"]  # type: ignore[assignment]
    w_hat: Tuple[float, float, float] = _safe_unit_vec3(
        spec_dict["axis_apical_to_coronal_lps"],  # type: ignore[arg-type]
        "axis_apical_to_coronal_lps",
    )
    p_rad = float(spec_dict["platform_radius_mm"])  # type: ignore[arg-type]
    cuff_h = float(spec_dict["gingival_cuff_height_mm"])  # type: ignore[arg-type]
    chim_h = float(spec_dict["chimney_height_mm"])  # type: ignore[arg-type]
    idx_geom = str(spec_dict["indexing_geometry"])
    idx_clr = float(spec_dict["indexing_radial_clearance_mm"])  # type: ignore[arg-type]
    m_curve: Tuple[Tuple[float, float, float], ...] = spec_dict["margin_curve_lps"]  # type: ignore[assignment]
    used_explicit = len(m_curve) > 0

    u_hat, v_hat, w_arr = _build_orthonormal_frame(w_hat)
    plat_arr = np.array(plat, dtype=np.float64)

    # Recenter at platform_center_lps FIRST in float64 for machine-precision SE(3) 1000 mm invariance!
    with np.errstate(over="ignore", invalid="ignore"):
        rel = v_w - plat_arr[None, :]
        u_all = rel @ u_hat
        v_all = rel @ v_hat
        z_all = rel @ w_arr
    if not (np.all(np.isfinite(u_all)) and np.all(np.isfinite(v_all)) and np.all(np.isfinite(z_all))):
        raise CustomAbutmentError("gingival_vertices_lps: LOCAL_PROJECTION_OVERFLOW")

    _p2, _f2, margin_uvz, margin_segs = _margin_curve_metrics_local(plat, w_hat, p_rad, cuff_h, m_curve)
    if margin_uvz is None:
        r_bound = p_rad
    else:
        r_bound = max(p_rad, float(np.max(np.hypot(margin_uvz[:, 0], margin_uvz[:, 1]))))

    coronal_tris = _prepare_coronal_surface_triangles(u_all, v_all, z_all, f_w, is_closed_face, r_bound)

    if margin_uvz is None:
        cov_frac, max_sub, max_sup, mean_depth = _evaluate_circular_cuff_margin_elevation(
            p_rad, cuff_h, coronal_tris
        )
    else:
        cov_frac, max_sub, max_sup, mean_depth = _evaluate_polyline_margin_elevation(
            margin_uvz, margin_segs, coronal_tris, margin_perim
        )

    if cov_frac < 1.0 - _COVERAGE_COMPLETE_TOL:
        return CustomAbutmentQC(
            case_id=clean_case_id,
            site_id=str(spec_dict["site_id"]),
            abutment_spec=abutment_spec,
            thresholds=thresholds,
            is_esthetic_zone=is_esthetic_zone,
            used_explicit_margin_curve=used_explicit,
            margin_perimeter_mm=margin_perim,
            margin_coverage_fraction=cov_frac,
            max_subgingival_cement_depth_mm=None,
            max_supragingival_margin_exposure_mm=None,
            mean_cement_margin_depth_mm=None,
            max_emergence_flare_angle_deg=max_flare_deg,
            max_soft_tissue_blanching_mm=None,
            chimney_height_mm=chim_h,
            indexing_geometry=idx_geom,
            indexing_radial_clearance_mm=idx_clr,
            status="UNKNOWN",
            passed=False,
            failure_reasons=("NO_GINGIVAL_SURFACE_OVERLAP",),
        )

    max_blanch = _evaluate_soft_tissue_blanching(
        u_all, v_all, z_all, f_w, is_closed_face, p_rad, cuff_h, margin_uvz, margin_segs
    )

    status, passed, reasons = _compute_expected_verdict(
        max_subgingival_depth_mm=max_sub,
        max_supragingival_exposure_mm=max_sup,
        max_emergence_flare_deg=max_flare_deg,
        max_soft_tissue_blanching_mm=max_blanch,
        chimney_height_mm=chim_h,
        indexing_geometry=idx_geom,
        indexing_radial_clearance_mm=idx_clr,
        is_esthetic_zone=is_esthetic_zone,
        th=th_dict,
    )

    return CustomAbutmentQC(
        case_id=clean_case_id,
        site_id=str(spec_dict["site_id"]),
        abutment_spec=abutment_spec,
        thresholds=thresholds,
        is_esthetic_zone=is_esthetic_zone,
        used_explicit_margin_curve=used_explicit,
        margin_perimeter_mm=margin_perim,
        margin_coverage_fraction=cov_frac,
        max_subgingival_cement_depth_mm=max_sub,
        max_supragingival_margin_exposure_mm=max_sup,
        mean_cement_margin_depth_mm=mean_depth,
        max_emergence_flare_angle_deg=max_flare_deg,
        max_soft_tissue_blanching_mm=max_blanch,
        chimney_height_mm=chim_h,
        indexing_geometry=idx_geom,
        indexing_radial_clearance_mm=idx_clr,
        status=status,
        passed=passed,
        failure_reasons=reasons,
    )
