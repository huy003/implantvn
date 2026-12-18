"""V2-137 (BSP-M7-07 / BSP-M8-04): Custom Ti-Base / Hybrid Abutment Gingival Cuff Height,
Cement-Line Depth, Emergence-Flare & Anti-Rotation Indexing Clearance QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Zero hardcoded clinical or vendor tolerance defaults in ``CustomAbutmentThresholds``:
  every cement-depth, margin-exposure, chimney-retention, emergence-flare, indexing-clearance,
  and soft-tissue blanching limit MUST be supplied explicitly by the caller.
- Never claims clinical approval (``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``).
- Well-conditioned surfaces are ``SE(3) 1000 mm`` invariant (< 1e-11) with scale-aware ULP boundary
  consistency (``1e-9 * max(1.0, abs(thr))``) and scaled-norm unit axis normalization safe on ``1e200``
  and subnormal ``1e-300`` vectors; on steep ill-conditioned walls (``|grad z| >> 1``), high-precision
  ``Decimal`` evaluation removes internal amplification and explicit interval conditioning bounds fail
  closed whenever an active threshold falls inside the irreducible IEEE-754 coordinate uncertainty band.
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
from decimal import Decimal, localcontext as _decimal_localcontext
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
    # Wave20 P1-3: engaging indexing geometry without a caller-measured radial clearance.
    "INDEXING_CLEARANCE_UNVERIFIED",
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
_SULCUS_WALL_MAX_ABS_NZ = 0.85
_STEEP_GRAD_DEC_THRESHOLD = 100.0
_SE3_COND_SCALE_FLOOR_MM = 2000.0
_SE3_COND_ULP_FACTOR = 8.0 * 2.220446049250313e-16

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
) -> Tuple[float, float, float, float, Optional[np.ndarray], List[Tuple[int, int, float]]]:
    """Compute exact margin perimeter, exact max emergence flare angle (deg) + certified
    ``[flare_lo_deg, flare_hi_deg]`` conditioning interval, local curve coords, and segments.

    Returns ``(perimeter_mm, max_flare_deg, flare_lo_deg, flare_hi_deg, local_pts_uvz_or_None, non_degen_segments)``.
    Every ``non_degen_segments`` entry is ``(idx_a, idx_b, seg_length_3d)``.
    Enforces ``z >= 0`` (no apical sub-platform margin), strictly off-axis non-crossing segments,
    simple non-self-intersecting 2D loop, and nonzero winding (``|winding| == 1``) around the implant axis.
    """
    if len(margin_curve_lps) == 0:
        perim = 2.0 * math.pi * platform_radius_mm
        # Analytical circular cuff at r = platform_radius_mm, z = gingival_cuff_height_mm -> flare = 0 deg.
        return _clean_zero(perim), 0.0, 0.0, 0.0, None, []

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
    # and compute exact continuous max emergence flare angle + certified conditioning interval.
    spec_scale = max(
        _SE3_COND_SCALE_FLOOR_MM,
        platform_radius_mm,
        max(abs(c) for c in plat),
        max(max(abs(c) for c in pt) for pt in margin_curve_lps),
    )
    radial_unc = _SE3_COND_ULP_FACTOR * spec_scale
    dr_cert_flush = 0.375 * radial_unc
    dr_nom_tol = 0.75 * radial_unc
    dr_cert_flare = 1.5 * radial_unc
    flare_delta_c = 0.5 * radial_unc

    max_flare_deg = 0.0
    flare_lo_deg = 0.0
    flare_hi_deg = 0.0

    def _eval_flare_at(u_val: float, v_val: float, z_val: float) -> Tuple[float, float, float]:
        r_val = math.hypot(u_val, v_val)
        if not math.isfinite(r_val) or r_val <= 1e-9:
            raise CustomAbutmentError("margin_curve_lps: VERTEX_ON_ABUTMENT_AXIS")
        z_eff = 0.0 if z_val < 0.0 else z_val
        dr = r_val - platform_radius_mm
        if dr <= dr_nom_tol:
            fl_nom = 0.0
        else:
            fl_nom = max(0.0, math.degrees(math.atan2(dr, z_eff)))

        if dr <= dr_cert_flush:
            return fl_nom, 0.0, 0.0

        z_lo = 0.0 if z_eff <= flare_delta_c else (z_eff - flare_delta_c)
        fl_hi = max(0.0, math.degrees(math.atan2(dr + flare_delta_c, z_lo)))
        if dr <= dr_cert_flare:
            fl_lo = 0.0
        else:
            dr_lo = dr - flare_delta_c
            fl_lo = 0.0 if dr_lo <= 0.0 else max(0.0, math.degrees(math.atan2(dr_lo, z_eff + flare_delta_c)))
        return fl_nom, min(fl_lo, fl_nom), max(fl_hi, fl_nom)

    m_segs = len(segs)
    seg_2d: List[Tuple[float, float, float, float, float, float, float, float]] = []
    angle_terms: List[float] = []
    for i, j, _slen in segs:
        ua, va, za = float(uvz[i, 0]), float(uvz[i, 1]), float(uvz[i, 2])
        ub, vb, zb = float(uvz[j, 0]), float(uvz[j, 1]), float(uvz[j, 2])
        fa, fa_lo, fa_hi = _eval_flare_at(ua, va, za)
        fb, fb_lo, fb_hi = _eval_flare_at(ub, vb, zb)
        if fa > max_flare_deg:
            max_flare_deg = fa
        if fb > max_flare_deg:
            max_flare_deg = fb
        if fa_lo > flare_lo_deg:
            flare_lo_deg = fa_lo
        if fb_lo > flare_lo_deg:
            flare_lo_deg = fb_lo
        if fa_hi > flare_hi_deg:
            flare_hi_deg = fa_hi
        if fb_hi > flare_hi_deg:
            flare_hi_deg = fb_hi
        za_eff = 0.0 if za < 0.0 else za
        zb_eff = 0.0 if zb < 0.0 else zb
        if (za_eff < flare_delta_c < zb_eff) or (zb_eff < flare_delta_c < za_eff):
            tz_kink = (flare_delta_c - za_eff) / (zb_eff - za_eff)
            _fk, _fk_lo, fk_hi = _eval_flare_at(
                ua + tz_kink * (ub - ua), va + tz_kink * (vb - va), flare_delta_c
            )
            if fk_hi > flare_hi_deg:
                flare_hi_deg = fk_hi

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

    return (
        _clean_zero(perim),
        _clean_zero(max_flare_deg),
        _clean_zero(flare_lo_deg),
        _clean_zero(flare_hi_deg),
        uvz,
        segs,
    )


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
    if raw["indexing_radial_clearance_mm"] is not None:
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
    perim, max_flare, _fl_lo, _fl_hi, _uvz, _segs = _margin_curve_metrics_local(plat, ax_unit, p_rad, cuff_h, checked_curve)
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
    """Explicit custom Ti-Base / hybrid abutment geometry in ``CBCT_LPS`` (mm).

    ``indexing_radial_clearance_mm`` defaults to ``None`` (= NOT measured). Wave20 P1-3: the former
    fabricated ``0.02`` default silently certified an unmeasured anti-rotation fit; an engaging
    ``indexing_geometry`` (anything but ``"non_engaging"``) without a caller-measured clearance now
    fails closed with ``INDEXING_CLEARANCE_UNVERIFIED`` (``status="UNKNOWN"`` unless another measured
    reason already makes it ``FAIL``).
    """

    site_id: str
    platform_center_lps: Tuple[float, float, float]
    axis_apical_to_coronal_lps: Tuple[float, float, float]
    platform_radius_mm: float
    gingival_cuff_height_mm: float
    chimney_height_mm: float
    chimney_radius_mm: float
    indexing_geometry: str = "internal_hex"
    indexing_radial_clearance_mm: Optional[float] = None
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
        idx_clr: Optional[float] = None
        if self.indexing_radial_clearance_mm is not None:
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
    indexing_radial_clearance_mm: Optional[float],
    is_esthetic_zone: bool,
    th: Dict[str, object],
) -> Tuple[str, bool, Tuple[str, ...]]:
    """Compute canonical closed failure reasons, passed flag, and status with scale-aware ULP boundary.

    ``INDEXING_CLEARANCE_UNVERIFIED`` alone -> ``UNKNOWN`` (fail closed, never ``PASS``); any measured
    failure reason -> ``FAIL``.
    """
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
        if indexing_radial_clearance_mm is None:
            reasons.append("INDEXING_CLEARANCE_UNVERIFIED")
        elif (
            indexing_radial_clearance_mm < thr_idx_min - _boundary_tol(thr_idx_min)
            or indexing_radial_clearance_mm > thr_idx_max + _boundary_tol(thr_idx_max)
        ):
            reasons.append("INDEXING_CLEARANCE_OUT_OF_RANGE")
    if max_soft_tissue_blanching_mm > thr_blanch + _boundary_tol(thr_blanch):
        reasons.append("SOFT_TISSUE_OVERCOMPRESSION")

    reasons_t = tuple(reasons)
    passed = len(reasons_t) == 0
    if passed:
        return "PASS", True, reasons_t
    if reasons_t == ("INDEXING_CLEARANCE_UNVERIFIED",):
        return "UNKNOWN", False, reasons_t
    return "FAIL", False, reasons_t


def _coverage_unknown_reasons(indexing_geometry: str, indexing_radial_clearance_mm: Optional[float]) -> Tuple[str, ...]:
    """Closed reasons for the incomplete-gingival-coverage ``UNKNOWN`` state (Wave20 P1-3 aware)."""
    if indexing_geometry != "non_engaging" and indexing_radial_clearance_mm is None:
        return ("NO_GINGIVAL_SURFACE_OVERLAP", "INDEXING_CLEARANCE_UNVERIFIED")
    return ("NO_GINGIVAL_SURFACE_OVERLAP",)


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
    indexing_radial_clearance_mm: Optional[float]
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

        spec_idx_clr = spec_dict["indexing_radial_clearance_mm"]
        idx_clr: Optional[float]
        if raw["indexing_radial_clearance_mm"] is None or spec_idx_clr is None:
            if raw["indexing_radial_clearance_mm"] is not None or spec_idx_clr is not None:
                raise CustomAbutmentError("indexing_radial_clearance_mm: MISMATCH_WITH_SPEC")
            idx_clr = None
        else:
            idx_clr = _require_exact_float(
                raw["indexing_radial_clearance_mm"],
                "indexing_radial_clearance_mm",
                allow_negative=False,
                allow_zero=True,
                max_abs=_MAX_DIM_MM,
            )
            if not _float_matches(idx_clr, float(spec_idx_clr)):  # type: ignore[arg-type]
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

        if status == "UNKNOWN" and "NO_GINGIVAL_SURFACE_OVERLAP" in reasons:
            if (
                passed is not False
                or reasons != _coverage_unknown_reasons(idx_geom, idx_clr)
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate gingival triangle mesh fail-closed with coincident-vertex welding first.

    Returns ``(V_welded, F_welded, is_closed_face, closed_comp_id)`` where ``closed_comp_id``
    maps each face to its nonnegative watertight closed-component id (or ``-1`` for open faces).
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
    closed_comp_id = np.full(n_f, -1, dtype=np.int64)
    next_closed_cid = 0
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
            closed_comp_id[c_mask] = next_closed_cid
            next_closed_cid += 1

    # Self-intersection gate on welded recentered mesh (catches both closed and open self-intersections).
    n_hits, _ = _mesh_self_intersections(vc, f_w, backend="numpy", check_patch=True)
    if int(n_hits) > 0:
        raise CustomAbutmentError("gingival_mesh: SELF_INTERSECTING_SURFACE")

    return v_w, f_w, is_closed_face, closed_comp_id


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


def _circle_inside_ccw_tri_2d(
    radius: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    tol_mm: float = _CLIP_TOL_MM,
) -> bool:
    """Exact SE(3)-invariant test whether circle centered at ``(0, 0)`` of radius ``radius``
    lies completely inside CCW triangle ``(V0, V1, V2)``: iff ``s_dist((0, 0), edge_k) >= radius - tol_mm``
    for all three directed CCW edges ``k = 0, 1, 2``.
    """
    eff_tol = min(tol_mm, 1e-3 * radius)
    min_req = radius - eff_tol
    for ax, ay, bx, by in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            return False
        s_dist = (ax * ey - ay * ex) / elen
        if s_dist < min_req:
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
    tol_mm: float = _CLIP_TOL_MM,
    edge_tols: Optional[Tuple[float, float, float]] = None,
    exact_tol_cross: bool = False,
) -> Optional[Tuple[float, float]]:
    """Exact singularity-free Cyrus-Beck clipping of 2D segment ``A -> B`` against CCW triangle.

    Returns ``(t_enter, t_exit)`` in ``[0, 1]`` or ``None`` when disjoint.
    """
    t0 = 0.0
    t1 = 1.0
    for edge_idx, (p0x, p0y, p1x, p1y) in enumerate(((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0))):
        tol = tol_mm if edge_tols is None else edge_tols[edge_idx]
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
        t_cross = ((-tol - s_a) / denom) if exact_tol_cross else (-s_a / denom)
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
        if exact_tol_cross:
            if t0 >= t1:
                return None
        elif t0 > t1 + 1e-10:
            return None

    if t0 > t1:
        if exact_tol_cross:
            return None
        tm = 0.5 * (t0 + t1)
        t0 = t1 = tm
    return t0, t1


def _clip_segment_to_ccw_tri_2d_dec(
    d_ax: Decimal,
    d_ay: Decimal,
    d_bx: Decimal,
    d_by: Decimal,
    dx0: Decimal,
    dy0: Decimal,
    dx1: Decimal,
    dy1: Decimal,
    dx2: Decimal,
    dy2: Decimal,
    tol_mm: float = _CLIP_TOL_MM,
    edge_tols: Optional[Tuple[float, float, float]] = None,
    exact_tol_cross: bool = False,
) -> Optional[Tuple[Decimal, Decimal]]:
    """50-digit Decimal Cyrus-Beck clipping of 2D segment ``A -> B`` against a steep CCW triangle."""
    d0 = Decimal(0)
    d1 = Decimal(1)
    t0 = d0
    t1 = d1
    d_eps_len = Decimal("1e-25")
    d_eps_den = Decimal("1e-30")
    d_eps_ord = Decimal("1e-10")
    for edge_idx, (p0x, p0y, p1x, p1y) in enumerate(((dx0, dy0, dx1, dy1), (dx1, dy1, dx2, dy2), (dx2, dy2, dx0, dy0))):
        d_tol = Decimal(tol_mm if edge_tols is None else edge_tols[edge_idx])
        ex = p1x - p0x
        ey = p1y - p0y
        elen = (ex * ex + ey * ey).sqrt()
        if elen <= d_eps_len:
            return None
        nx = -ey / elen
        ny = ex / elen
        s_a = (d_ax - p0x) * nx + (d_ay - p0y) * ny
        s_b = (d_bx - p0x) * nx + (d_by - p0y) * ny
        if s_a < -d_tol and s_b < -d_tol:
            return None
        if s_a >= -d_tol and s_b >= -d_tol:
            continue
        denom = s_b - s_a
        if abs(denom) <= d_eps_den:
            return None
        t_cross = ((-d_tol - s_a) / denom) if exact_tol_cross else (-s_a / denom)
        if t_cross < d0:
            t_cross = d0
        elif t_cross > d1:
            t_cross = d1
        if denom > d0:
            if t_cross > t0:
                t0 = t_cross
        else:
            if t_cross < t1:
                t1 = t_cross
        if exact_tol_cross:
            if t0 >= t1:
                return None
        elif t0 > t1 + d_eps_ord:
            return None

    if t0 > t1:
        if exact_tol_cross:
            return None
        tm = (t0 + t1) * Decimal("0.5")
        t0 = t1 = tm
    return t0, t1


def _interval_union_length(intervals: List[Tuple[float, float]]) -> float:
    """Exact total length of the 1D union of half-open/closed intervals ``(a, b)``."""
    valid = [(a, b) for a, b in intervals if b > a]
    if not valid:
        return 0.0
    valid.sort()
    total = 0.0
    cur_a, cur_b = valid[0]
    for a, b in valid[1:]:
        if a <= cur_b:
            if b > cur_b:
                cur_b = b
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    return total


def _intersect_angle_intervals(
    a_list: List[Tuple[float, float]],
    b_list: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for a0, a1 in a_list:
        for b0, b1 in b_list:
            lo = a0 if a0 >= b0 else b0
            hi = a1 if a1 <= b1 else b1
            if hi > lo:
                out.append((lo, hi))
    return out


def _circle_tri_arcs_with_edge_tols(
    radius: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    edge_tols: Tuple[float, float, float],
) -> List[Tuple[float, float]]:
    """Exact angular intervals in ``[0, 2*pi]`` where circle ``r = radius`` satisfies
    ``s_k(phi) >= -edge_tols[k]`` for all 3 CCW edges of ``(V0, V1, V2)``.
    """
    two_pi = 2.0 * math.pi
    cur: List[Tuple[float, float]] = [(0.0, two_pi)]
    for (ax, ay, bx, by), tol_k in zip(
        ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)),
        edge_tols,
    ):
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            return []
        nx = -ey / elen
        ny = ex / elen
        s0 = (ax * ey - ay * ex) / elen
        c = -(s0 + tol_k) / radius
        if c <= -1.0:
            continue
        if c >= 1.0:
            return []
        theta = _norm_angle_2pi(math.atan2(ny, nx))
        if c >= 0.0:
            one_minus_c = max(0.0, (radius + s0 + tol_k) / radius)
            alpha = 2.0 * math.asin(min(1.0, math.sqrt(0.5 * one_minus_c)))
        else:
            one_plus_c = max(0.0, (radius - s0 - tol_k) / radius)
            alpha = math.pi - 2.0 * math.asin(min(1.0, math.sqrt(0.5 * one_plus_c)))
        if alpha <= 0.0:
            return []
        lo = theta - alpha
        hi = theta + alpha
        if lo < 0.0:
            edge_iv = [(0.0, hi), (lo + two_pi, two_pi)]
        elif hi > two_pi:
            edge_iv = [(0.0, hi - two_pi), (lo, two_pi)]
        else:
            edge_iv = [(lo, hi)]
        cur = _intersect_angle_intervals(cur, edge_iv)
        if not cur:
            return []
    return cur


def _segment_circle_roots(
    px: float,
    py: float,
    qx: float,
    qy: float,
    radius: float,
    *,
    tan_tol: Optional[float] = None,
) -> List[float]:
    """Exact cancellation-free roots ``t in [0, 1]`` where ``|P + t(Q - P)| == radius``.

    Canonicalizes undirected edge order ``(P, Q)`` before computing ``d_perp`` and ``dt`` so
    adjacent triangles sharing an edge in opposite winding directions obtain bit-identical circle
    intersections. Resolves near-zero discriminants symmetrically within ``tan_tol`` (default
    ``_CLIP_TOL_MM * max(1.0, radius)``).
    """
    swapped = (qx, qy) < (px, py)
    if swapped:
        p0x, p0y, p1x, p1y = qx, qy, px, py
    else:
        p0x, p0y, p1x, p1y = px, py, qx, qy
    dx = p1x - p0x
    dy = p1y - p0y
    a = dx * dx + dy * dy
    if a <= 1e-24:
        return []
    elen = math.sqrt(a)
    t_cl = -(p0x * dx + p0y * dy) / a
    d_perp = abs(p0x * dy - p0y * dx) / elen
    delta_r = radius - d_perp
    eff_tan_tol = (_CLIP_TOL_MM * max(1.0, radius)) if tan_tol is None else max(0.0, tan_tol)
    if delta_r < -eff_tan_tol:
        return []
    if delta_r <= eff_tan_tol:
        if -1e-11 <= t_cl <= 1.0 + 1e-11:
            tc = 0.0 if t_cl < 0.0 else (1.0 if t_cl > 1.0 else t_cl)
            return [1.0 - tc] if swapped else [tc]
        return []
    dt = math.sqrt(delta_r * (radius + d_perp)) / elen
    roots: List[float] = []
    for t in (t_cl - dt, t_cl + dt):
        if -1e-11 <= t <= 1.0 + 1e-11:
            tc = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            if not any(abs(tc - r) <= 1e-14 for r in roots):
                roots.append(tc)
    if swapped:
        roots = [1.0 - r for r in roots]
    roots.sort()
    return roots


def _clamp_z(val: float, z_lo: float, z_hi: float) -> float:
    if val < z_lo:
        return z_lo
    if val > z_hi:
        return z_hi
    return val


def _project_point_to_ccw_tri_2d(
    px: float,
    py: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> Tuple[float, float, float, float, bool]:
    """Exact 2D closest-point barycentric projection onto CCW triangle ``(V0, V1, V2)``.

    Returns ``(l0, l1, l2, dist_sq, is_inside)`` with ``l0, l1, l2 >= 0`` and ``l0 + l1 + l2 == 1``.
    Uses linear 2D cross-product half-space tests (never squaring ``det2``) so steep sliver triangles
    retain full precision with zero out-of-triangle extrapolation.
    """
    abx = x1 - x0
    aby = y1 - y0
    acx = x2 - x0
    acy = y2 - y0
    apx = px - x0
    apy = py - y0
    d1 = abx * apx + aby * apy
    d2 = acx * apx + acy * apy
    if d1 <= 0.0 and d2 <= 0.0:
        return 1.0, 0.0, 0.0, apx * apx + apy * apy, (apx == 0.0 and apy == 0.0)

    bpx = px - x1
    bpy = py - y1
    bcx = x2 - x1
    bcy = y2 - y1
    d3 = -(abx * bpx + aby * bpy)
    d4 = bcx * bpx + bcy * bpy
    if d3 <= 0.0 and d4 <= 0.0:
        return 0.0, 1.0, 0.0, bpx * bpx + bpy * bpy, (bpx == 0.0 and bpy == 0.0)

    cpx = px - x2
    cpy = py - y2
    d5 = -(acx * cpx + acy * cpy)
    d6 = -(bcx * cpx + bcy * cpy)
    if d5 <= 0.0 and d6 <= 0.0:
        return 0.0, 0.0, 1.0, cpx * cpx + cpy * cpy, (cpx == 0.0 and cpy == 0.0)

    w2 = abx * apy - aby * apx
    w0 = bcx * bpy - bcy * bpx
    w1 = (-acx) * cpy - (-acy) * cpx

    if w2 <= 0.0 and d1 >= 0.0 and d3 >= 0.0:
        len2 = abx * abx + aby * aby
        t = (d1 / len2) if len2 > 0.0 else 0.0
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        dx = px - (x0 + t * abx)
        dy = py - (y0 + t * aby)
        return 1.0 - t, t, 0.0, dx * dx + dy * dy, (w2 == 0.0)

    if w0 <= 0.0 and d4 >= 0.0 and d6 >= 0.0:
        len2 = bcx * bcx + bcy * bcy
        t = (d4 / len2) if len2 > 0.0 else 0.0
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        dx = px - (x1 + t * bcx)
        dy = py - (y1 + t * bcy)
        return 0.0, 1.0 - t, t, dx * dx + dy * dy, (w0 == 0.0)

    if w1 <= 0.0 and d5 >= 0.0 and d2 >= 0.0:
        len2 = acx * acx + acy * acy
        t = (d5 / len2) if len2 > 0.0 else 0.0
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        dx = px - (x2 - t * acx)
        dy = py - (y2 - t * acy)
        return t, 0.0, 1.0 - t, dx * dx + dy * dy, (w1 == 0.0)

    if w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0:
        denom = w0 + w1 + w2
        if denom > 0.0:
            inv_d = 1.0 / denom
            return w0 * inv_d, w1 * inv_d, w2 * inv_d, 0.0, True

    best_d2 = math.inf
    best_l0, best_l1, best_l2 = 1.0, 0.0, 0.0
    for ax_e, ay_e, ex, ey, ia, ib in (
        (x0, y0, abx, aby, 0, 1),
        (x1, y1, bcx, bcy, 1, 2),
        (x2, y2, -acx, -acy, 2, 0),
    ):
        len2 = ex * ex + ey * ey
        t = (((px - ax_e) * ex + (py - ay_e) * ey) / len2) if len2 > 0.0 else 0.0
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        dx = px - (ax_e + t * ex)
        dy = py - (ay_e + t * ey)
        d2_e = dx * dx + dy * dy
        if d2_e < best_d2:
            best_d2 = d2_e
            if ia == 0 and ib == 1:
                best_l0, best_l1, best_l2 = 1.0 - t, t, 0.0
            elif ia == 1 and ib == 2:
                best_l0, best_l1, best_l2 = 0.0, 1.0 - t, t
            else:
                best_l0, best_l1, best_l2 = t, 0.0, 1.0 - t
    return best_l0, best_l1, best_l2, best_d2, False


def _project_point_to_ccw_tri_2d_dec(
    px: Decimal,
    py: Decimal,
    x0: Decimal,
    y0: Decimal,
    x1: Decimal,
    y1: Decimal,
    x2: Decimal,
    y2: Decimal,
) -> Tuple[Decimal, Decimal, Decimal, Decimal, bool]:
    """50-digit Decimal closest-point barycentric projection onto CCW triangle ``(V0, V1, V2)``."""
    d0 = Decimal(0)
    d1_val = Decimal(1)
    abx = x1 - x0
    aby = y1 - y0
    acx = x2 - x0
    acy = y2 - y0
    apx = px - x0
    apy = py - y0
    d1 = abx * apx + aby * apy
    d2 = acx * apx + acy * apy
    if d1 <= d0 and d2 <= d0:
        return d1_val, d0, d0, apx * apx + apy * apy, (apx == d0 and apy == d0)

    bpx = px - x1
    bpy = py - y1
    bcx = x2 - x1
    bcy = y2 - y1
    d3 = -(abx * bpx + aby * bpy)
    d4 = bcx * bpx + bcy * bpy
    if d3 <= d0 and d4 <= d0:
        return d0, d1_val, d0, bpx * bpx + bpy * bpy, (bpx == d0 and bpy == d0)

    cpx = px - x2
    cpy = py - y2
    d5 = -(acx * cpx + acy * cpy)
    d6 = -(bcx * cpx + bcy * cpy)
    if d5 <= d0 and d6 <= d0:
        return d0, d0, d1_val, cpx * cpx + cpy * cpy, (cpx == d0 and cpy == d0)

    w2 = abx * apy - aby * apx
    w0 = bcx * bpy - bcy * bpx
    w1 = (-acx) * cpy - (-acy) * cpx

    if w2 <= d0 and d1 >= d0 and d3 >= d0:
        len2 = abx * abx + aby * aby
        t = (d1 / len2) if len2 > d0 else d0
        if t < d0:
            t = d0
        elif t > d1_val:
            t = d1_val
        dx = px - (x0 + t * abx)
        dy = py - (y0 + t * aby)
        return d1_val - t, t, d0, dx * dx + dy * dy, (w2 == d0)

    if w0 <= d0 and d4 >= d0 and d6 >= d0:
        len2 = bcx * bcx + bcy * bcy
        t = (d4 / len2) if len2 > d0 else d0
        if t < d0:
            t = d0
        elif t > d1_val:
            t = d1_val
        dx = px - (x1 + t * bcx)
        dy = py - (y1 + t * bcy)
        return d0, d1_val - t, t, dx * dx + dy * dy, (w0 == d0)

    if w1 <= d0 and d5 >= d0 and d2 >= d0:
        len2 = acx * acx + acy * acy
        t = (d5 / len2) if len2 > d0 else d0
        if t < d0:
            t = d0
        elif t > d1_val:
            t = d1_val
        dx = px - (x2 - t * acx)
        dy = py - (y2 - t * acy)
        return t, d0, d1_val - t, dx * dx + dy * dy, (w1 == d0)

    if w0 >= d0 and w1 >= d0 and w2 >= d0:
        denom = w0 + w1 + w2
        if denom > d0:
            return w0 / denom, w1 / denom, w2 / denom, d0, True

    best_d2: Optional[Decimal] = None
    best_l0, best_l1, best_l2 = d1_val, d0, d0
    for ax_e, ay_e, ex, ey, ia, ib in (
        (x0, y0, abx, aby, 0, 1),
        (x1, y1, bcx, bcy, 1, 2),
        (x2, y2, -acx, -acy, 2, 0),
    ):
        len2 = ex * ex + ey * ey
        t = (((px - ax_e) * ex + (py - ay_e) * ey) / len2) if len2 > d0 else d0
        if t < d0:
            t = d0
        elif t > d1_val:
            t = d1_val
        dx = px - (ax_e + t * ex)
        dy = py - (ay_e + t * ey)
        d2_e = dx * dx + dy * dy
        if best_d2 is None or d2_e < best_d2:
            best_d2 = d2_e
            if ia == 0 and ib == 1:
                best_l0, best_l1, best_l2 = d1_val - t, t, d0
            elif ia == 1 and ib == 2:
                best_l0, best_l1, best_l2 = d0, d1_val - t, t
            else:
                best_l0, best_l1, best_l2 = t, d0, d1_val - t
    return best_l0, best_l1, best_l2, (best_d2 if best_d2 is not None else d0), False


_SteepDecPlane = Tuple[
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
]
_CoronalTri = Tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    Optional[_SteepDecPlane],
]


def _eval_tri_z_bary(
    px: float,
    py: float,
    tri: _CoronalTri,
    *,
    d_pt: Optional[Tuple[Decimal, Decimal]] = None,
) -> Tuple[float, float, bool]:
    """Evaluate exact barycentrically clamped elevation on ``tri`` at closest 2D point ``Proj_T(p)``.

    Returns ``(z_clamped, dist_mm, is_inside)``. Guarantees zero out-of-triangle extrapolation.
    """
    x0, y0, z0, x1, y1, z1, x2, y2, z2, _h0, _gu, _gv, z_lo, z_hi, steep_dec = tri
    if steep_dec is not None:
        with _decimal_localcontext() as ctx:
            ctx.prec = 50
            dx0, dy0, dz0, dx1, dy1, dz1, dx2, dy2, dz2, _dgu, _dgv, dz_lo, dz_hi = steep_dec
            if d_pt is not None:
                dpx, dpy = d_pt
            else:
                dpx, dpy = Decimal(px), Decimal(py)
            l0, l1, l2, d2, is_in = _project_point_to_ccw_tri_2d_dec(dpx, dpy, dx0, dy0, dx1, dy1, dx2, dy2)
            z_d = l0 * dz0 + l1 * dz1 + l2 * dz2
            if z_d < dz_lo:
                z_d = dz_lo
            elif z_d > dz_hi:
                z_d = dz_hi
            return float(z_d), math.sqrt(max(0.0, float(d2))), is_in
    l0, l1, l2, d2, is_in = _project_point_to_ccw_tri_2d(px, py, x0, y0, x1, y1, x2, y2)
    z_val = _clamp_z(l0 * z0 + l1 * z1 + l2 * z2, z_lo, z_hi)
    return z_val, math.sqrt(max(0.0, d2)), is_in


def _tri_strict_contains_disk_2d(
    px: float,
    py: float,
    r: float,
    tri: _CoronalTri,
    *,
    d_pt: Optional[Tuple[Decimal, Decimal]] = None,
) -> bool:
    """Return True iff closed disk ``B((px, py), r)`` lies completely inside CCW triangle ``tri``."""
    x0, y0, _z0, x1, y1, _z1, x2, y2, _z2, _h0, _gu, _gv, _zlo, _zhi, steep_dec = tri
    if steep_dec is not None:
        with _decimal_localcontext() as ctx:
            ctx.prec = 50
            dx0, dy0, _dz0, dx1, dy1, _dz1, dx2, dy2, _dz2, _dgu, _dgv, _dzlo, _dzhi = steep_dec
            dpx, dpy = d_pt if d_pt is not None else (Decimal(px), Decimal(py))
            dr = Decimal(r)
            d_eps = Decimal("1e-25")
            for ax, ay, bx, by in ((dx0, dy0, dx1, dy1), (dx1, dy1, dx2, dy2), (dx2, dy2, dx0, dy0)):
                ex = bx - ax
                ey = by - ay
                elen = (ex * ex + ey * ey).sqrt()
                if elen <= d_eps:
                    return False
                s_dist = ((dpx - ax) * (-ey) + (dpy - ay) * ex) / elen
                if s_dist < dr:
                    return False
            return True
    for ax, ay, bx, by in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            return False
        s_dist = ((px - ax) * (-ey) + (py - ay) * ex) / elen
        if s_dist < r:
            return False
    return True


def _tri_z_range_in_disk_2d(
    px: float,
    py: float,
    r: float,
    tri: _CoronalTri,
    *,
    d_pt: Optional[Tuple[Decimal, Decimal]] = None,
) -> Optional[Tuple[float, float, Tuple[float, float], Tuple[float, float]]]:
    """Exact ``(z_min, z_max, q_min_xy, q_max_xy)`` of affine height ``z_T(q)`` on ``B(p, r) ∩ tri``.

    Returns ``None`` when ``dist(p, tri) > r`` (disjoint). Never extrapolates outside ``tri``.
    """
    x0, y0, z0, x1, y1, z1, x2, y2, z2, _h0, gu, gv, z_lo, z_hi, steep_dec = tri
    if steep_dec is not None:
        with _decimal_localcontext() as ctx:
            ctx.prec = 50
            dx0, dy0, dz0, dx1, dy1, dz1, dx2, dy2, dz2, dgu, dgv, dz_lo, dz_hi = steep_dec
            dpx, dpy = d_pt if d_pt is not None else (Decimal(px), Decimal(py))
            dr = Decimal(max(0.0, r))
            d0 = Decimal(0)
            d1 = Decimal(1)
            l0, l1, l2, d2, is_in = _project_point_to_ccw_tri_2d_dec(dpx, dpy, dx0, dy0, dx1, dy1, dx2, dy2)
            r_lim = dr * (d1 + Decimal("1e-12"))
            if d2 > r_lim * r_lim:
                return None
            q0x = l0 * dx0 + l1 * dx1 + l2 * dx2
            q0y = l0 * dy0 + l1 * dy1 + l2 * dy2
            z0_v = l0 * dz0 + l1 * dz1 + l2 * dz2
            if z0_v < dz_lo:
                z0_v = dz_lo
            elif z0_v > dz_hi:
                z0_v = dz_hi
            if dr <= d0:
                q0f = (float(q0x), float(q0y))
                zv = float(z0_v)
                return zv, zv, q0f, q0f
            g_norm_d = (dgu * dgu + dgv * dgv).sqrt()
            if is_in and _tri_strict_contains_disk_2d(px, py, r, tri, d_pt=(dpx, dpy)):
                if g_norm_d > Decimal("1e-25"):
                    ux = dgu / g_norm_d
                    uy = dgv / g_norm_d
                    z_mn = z0_v - g_norm_d * dr
                    z_mx = z0_v + g_norm_d * dr
                    if z_mn < dz_lo:
                        z_mn = dz_lo
                    if z_mx > dz_hi:
                        z_mx = dz_hi
                    return (
                        float(z_mn),
                        float(z_mx),
                        (float(dpx - dr * ux), float(dpy - dr * uy)),
                        (float(dpx + dr * ux), float(dpy + dr * uy)),
                    )
                pf = (float(dpx), float(dpy))
                zv = float(z0_v)
                return zv, zv, pf, pf

            cands_d: List[Tuple[Decimal, Decimal, Decimal]] = [(z0_v, q0x, q0y)]
            r2 = r_lim * r_lim
            for vx, vy, vz in ((dx0, dy0, dz0), (dx1, dy1, dz1), (dx2, dy2, dz2)):
                ddx = vx - dpx
                ddy = vy - dpy
                if ddx * ddx + ddy * ddy <= r2:
                    cands_d.append((vz, vx, vy))
            for ax, ay, az, bx, by, bz in (
                (dx0, dy0, dz0, dx1, dy1, dz1),
                (dx1, dy1, dz1, dx2, dy2, dz2),
                (dx2, dy2, dz2, dx0, dy0, dz0),
            ):
                ex = bx - ax
                ey = by - ay
                a_e = ex * ex + ey * ey
                if a_e <= Decimal("1e-50"):
                    continue
                elen = a_e.sqrt()
                rax = ax - dpx
                ray = ay - dpy
                t_cl = -(rax * ex + ray * ey) / a_e
                d_perp = abs(rax * ey - ray * ex) / elen
                if d_perp <= r_lim:
                    disc = (dr - d_perp) * (dr + d_perp)
                    dt = (disc.sqrt() / elen) if disc > d0 else d0
                    for tc in (t_cl - dt, t_cl + dt):
                        if -Decimal("1e-12") <= tc <= d1 + Decimal("1e-12"):
                            t_use = d0 if tc < d0 else (d1 if tc > d1 else tc)
                            qx = ax + t_use * ex
                            qy = ay + t_use * ey
                            qz = (d1 - t_use) * az + t_use * bz
                            cands_d.append((qz, qx, qy))
            if g_norm_d > Decimal("1e-25"):
                ux = dgu / g_norm_d
                uy = dgv / g_norm_d
                for sgn in (-d1, d1):
                    qx = dpx + sgn * dr * ux
                    qy = dpy + sgn * dr * uy
                    ql0, ql1, ql2, _qd2, q_in = _project_point_to_ccw_tri_2d_dec(
                        qx, qy, dx0, dy0, dx1, dy1, dx2, dy2
                    )
                    if q_in:
                        qz = ql0 * dz0 + ql1 * dz1 + ql2 * dz2
                        if qz < dz_lo:
                            qz = dz_lo
                        elif qz > dz_hi:
                            qz = dz_hi
                        cands_d.append((qz, qx, qy))
            mn_item = min(cands_d, key=lambda it: it[0])
            mx_item = max(cands_d, key=lambda it: it[0])
            return (
                float(mn_item[0]),
                float(mx_item[0]),
                (float(mn_item[1]), float(mn_item[2])),
                (float(mx_item[1]), float(mx_item[2])),
            )

    r_pos = max(0.0, r)
    l0, l1, l2, d2, is_in = _project_point_to_ccw_tri_2d(px, py, x0, y0, x1, y1, x2, y2)
    r_lim = r_pos * (1.0 + 1e-12)
    if d2 > r_lim * r_lim:
        return None
    q0x = l0 * x0 + l1 * x1 + l2 * x2
    q0y = l0 * y0 + l1 * y1 + l2 * y2
    z0_v = _clamp_z(l0 * z0 + l1 * z1 + l2 * z2, z_lo, z_hi)
    if r_pos <= 0.0:
        return z0_v, z0_v, (q0x, q0y), (q0x, q0y)
    g_norm = math.hypot(gu, gv)
    if is_in and _tri_strict_contains_disk_2d(px, py, r_pos, tri):
        if g_norm > 1e-15:
            ux = gu / g_norm
            uy = gv / g_norm
            return (
                _clamp_z(z0_v - g_norm * r_pos, z_lo, z_hi),
                _clamp_z(z0_v + g_norm * r_pos, z_lo, z_hi),
                (px - r_pos * ux, py - r_pos * uy),
                (px + r_pos * ux, py + r_pos * uy),
            )
        return z0_v, z0_v, (px, py), (px, py)

    cands: List[Tuple[float, float, float]] = [(z0_v, q0x, q0y)]
    r2 = r_lim * r_lim
    for vx, vy, vz in ((x0, y0, z0), (x1, y1, z1), (x2, y2, z2)):
        ddx = vx - px
        ddy = vy - py
        if ddx * ddx + ddy * ddy <= r2:
            cands.append((vz, vx, vy))
    for ax, ay, az, bx, by, bz in (
        (x0, y0, z0, x1, y1, z1),
        (x1, y1, z1, x2, y2, z2),
        (x2, y2, z2, x0, y0, z0),
    ):
        ex = bx - ax
        ey = by - ay
        a_e = ex * ex + ey * ey
        if a_e <= 1e-24:
            continue
        elen = math.sqrt(a_e)
        rax = ax - px
        ray = ay - py
        t_cl = -(rax * ex + ray * ey) / a_e
        d_perp = abs(rax * ey - ray * ex) / elen
        if d_perp <= r_lim:
            disc = (r_pos - d_perp) * (r_pos + d_perp)
            dt = (math.sqrt(disc) / elen) if disc > 0.0 else 0.0
            for tc in (t_cl - dt, t_cl + dt):
                if -1e-12 <= tc <= 1.0 + 1e-12:
                    t_use = 0.0 if tc < 0.0 else (1.0 if tc > 1.0 else tc)
                    qx = ax + t_use * ex
                    qy = ay + t_use * ey
                    qz = _clamp_z((1.0 - t_use) * az + t_use * bz, z_lo, z_hi)
                    cands.append((qz, qx, qy))
    if g_norm > 1e-15:
        ux = gu / g_norm
        uy = gv / g_norm
        for sgn in (-1.0, 1.0):
            qx = px + sgn * r_pos * ux
            qy = py + sgn * r_pos * uy
            ql0, ql1, ql2, _qd2, q_in = _project_point_to_ccw_tri_2d(qx, qy, x0, y0, x1, y1, x2, y2)
            if q_in:
                qz = _clamp_z(ql0 * z0 + ql1 * z1 + ql2 * z2, z_lo, z_hi)
                cands.append((qz, qx, qy))
    mn_item = min(cands, key=lambda it: it[0])
    mx_item = max(cands, key=lambda it: it[0])
    return mn_item[0], mx_item[0], (mn_item[1], mn_item[2]), (mx_item[1], mx_item[2])


def _point_env_z_bounds(
    px: float,
    py: float,
    best_ti: int,
    z_nom: float,
    pos_unc: float,
    cand_tis: List[int],
    coronal_tris: List[_CoronalTri],
    tri_aabbs: Tuple[List[float], List[float], List[float], List[float]],
    *,
    d_pt: Optional[Tuple[Decimal, Decimal]] = None,
    zone1_tis: Optional[Set[int]] = None,
    uncertain_tis: Optional[Set[int]] = None,
) -> Tuple[float, float, bool]:
    """Certified ``(z_env_lo, z_env_hi, winner_certified)`` over ``B((px, py), pos_unc)``.

    Never extrapolates out of any triangle; propagates boundary-crossing and near-tangent
    triangle transitions so steep cliffs and edge-inclusion switches cannot silently flip verdicts.
    """
    if pos_unc <= 0.0:
        return z_nom, z_nom, True

    tri_u_min, tri_u_max, tri_v_min, tri_v_max = tri_aabbs
    win_tri = coronal_tris[best_ti]
    win_uncertain = (uncertain_tis is not None) and (best_ti in uncertain_tis)
    win_rng = _tri_z_range_in_disk_2d(px, py, pos_unc, win_tri, d_pt=d_pt)
    z_lo = min(z_nom, win_rng[0]) if win_rng is not None else z_nom
    z_hi = max(z_nom, win_rng[1]) if win_rng is not None else z_nom
    pad_q = pos_unc * (1.0 + 1e-6) + 1e-12

    # Fast path: certified winner completely contains B(p, pos_unc).
    if (not win_uncertain) and _tri_strict_contains_disk_2d(px, py, pos_unc, win_tri, d_pt=d_pt):
        for ti in cand_tis:
            if ti == best_ti:
                continue
            if zone1_tis is not None and ti in zone1_tis:
                continue
            if (
                tri_u_max[ti] < px - pad_q
                or tri_u_min[ti] > px + pad_q
                or tri_v_max[ti] < py - pad_q
                or tri_v_min[ti] > py + pad_q
            ):
                continue
            if coronal_tris[ti][13] <= z_hi:
                continue
            rng_j = _tri_z_range_in_disk_2d(px, py, pos_unc, coronal_tris[ti], d_pt=d_pt)
            if rng_j is not None and rng_j[1] > z_hi:
                z_hi = rng_j[1]
        return z_lo, z_hi, True

    # Boundary or uncertain-winner path: gather every candidate triangle intersecting B(p, pos_unc).
    active_hits: List[Tuple[int, Tuple[float, float, Tuple[float, float], Tuple[float, float]]]] = []
    z1_hits: List[Tuple[int, Tuple[float, float, Tuple[float, float], Tuple[float, float]]]] = []
    for ti in cand_tis:
        if (
            tri_u_max[ti] < px - pad_q
            or tri_u_min[ti] > px + pad_q
            or tri_v_max[ti] < py - pad_q
            or tri_v_min[ti] > py + pad_q
        ):
            continue
        rng_j = (
            win_rng
            if ti == best_ti
            else _tri_z_range_in_disk_2d(px, py, pos_unc, coronal_tris[ti], d_pt=d_pt)
        )
        if rng_j is None:
            continue
        if zone1_tis is not None and ti in zone1_tis:
            z1_hits.append((ti, rng_j))
        else:
            active_hits.append((ti, rng_j))
            if rng_j[1] > z_hi:
                z_hi = rng_j[1]

    # Check if any certified triangle completely covers B(p, pos_unc).
    cert_full_lo: Optional[float] = None
    for ti, rng_j in active_hits:
        if uncertain_tis is not None and ti in uncertain_tis:
            continue
        if _tri_strict_contains_disk_2d(px, py, pos_unc, coronal_tris[ti], d_pt=d_pt):
            if cert_full_lo is None or rng_j[0] > cert_full_lo:
                cert_full_lo = rng_j[0]
    if cert_full_lo is not None:
        return cert_full_lo, z_hi, True

    # Otherwise B(p, pos_unc) exits individual certified triangles: probe boundary/extremal points.
    all_hits = active_hits + z1_hits
    probe_pts: List[Tuple[float, float, int, float]] = []
    for ti, rng_j in all_hits:
        probe_pts.append((rng_j[2][0], rng_j[2][1], ti, rng_j[0]))
        probe_pts.append((rng_j[3][0], rng_j[3][1], ti, rng_j[1]))

    # Add outward edge-exit points for every edge of win_tri within pos_unc of p.
    wx0, wy0, _wz0, wx1, wy1, _wz1, wx2, wy2, _wz2 = win_tri[:9]
    for ax, ay, bx, by in ((wx0, wy0, wx1, wy1), (wx1, wy1, wx2, wy2), (wx2, wy2, wx0, wy0)):
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            continue
        nx = -ey / elen
        ny = ex / elen
        s_d = (px - ax) * nx + (py - ay) * ny
        if s_d < pos_unc:
            probe_pts.append((px - pos_unc * nx, py - pos_unc * ny, -1, 0.0))

    for qx, qy, src_ti, src_z in probe_pts:
        cert_z = -math.inf
        any_cert = False
        any_z = -math.inf
        any_cov = False
        for ti, _rng_j in all_hits:
            is_z1 = zone1_tis is not None and ti in zone1_tis
            is_unc = uncertain_tis is not None and ti in uncertain_tis
            if ti == src_ti:
                z_q = src_z
                cov_q = True
            else:
                z_q, d_q, in_q = _eval_tri_z_bary(qx, qy, coronal_tris[ti])
                cov_q = in_q or (d_q <= 1e-14)
            if not cov_q:
                continue
            if (not is_z1) and (not is_unc):
                if (not any_cert) or (z_q > cert_z):
                    any_cert = True
                    cert_z = z_q
            if (not any_cov) or (z_q > any_z):
                any_cov = True
                any_z = z_q
        if any_cert:
            if cert_z < z_lo:
                z_lo = cert_z
        elif any_cov:
            if any_z < z_lo:
                z_lo = any_z
            if any_z > z_hi:
                z_hi = any_z

    winner_certified = not win_uncertain
    if win_uncertain:
        for ti, _rng_j in active_hits:
            if uncertain_tis is not None and ti in uncertain_tis:
                continue
            _zp, dp, inp = _eval_tri_z_bary(px, py, coronal_tris[ti], d_pt=d_pt)
            if inp or dp <= 1e-14:
                winner_certified = True
                break
    return z_lo, z_hi, winner_certified


def _proj_world_pt_dec(
    pt: Tuple[float, float, float],
    d_plat: Tuple[Decimal, Decimal, Decimal],
    d_uh: Tuple[Decimal, Decimal, Decimal],
    d_vh: Tuple[Decimal, Decimal, Decimal],
    d_wh: Tuple[Decimal, Decimal, Decimal],
) -> Tuple[Decimal, Decimal, Decimal]:
    rx = Decimal(pt[0]) - d_plat[0]
    ry = Decimal(pt[1]) - d_plat[1]
    rz = Decimal(pt[2]) - d_plat[2]
    return (
        rx * d_uh[0] + ry * d_uh[1] + rz * d_uh[2],
        rx * d_vh[0] + ry * d_vh[1] + rz * d_vh[2],
        rx * d_wh[0] + ry * d_wh[1] + rz * d_wh[2],
    )


def _prepare_coronal_surface_triangles(
    u_all: np.ndarray,
    v_all: np.ndarray,
    z_all: np.ndarray,
    f_arr: np.ndarray,
    is_closed_face: np.ndarray,
    r_max_bound: float,
    *,
    pos_unc: float = 0.0,
    v_world: Optional[np.ndarray] = None,
    plat: Optional[Tuple[float, float, float]] = None,
    u_hat: Optional[np.ndarray] = None,
    v_hat: Optional[np.ndarray] = None,
    w_arr: Optional[np.ndarray] = None,
) -> Tuple[List[_CoronalTri], List[Tuple[bool, bool, bool]]]:
    """Build coronal gingival surface triangle table and outer-boundary edge flags.

    Each triangle tuple is ``(x0, y0, z0, x1, y1, z1, x2, y2, z2, h0, gu, gv, z_lo, z_hi, steep_dec)``
    with CCW 2D vertices and clamped planar elevation ``z(u, v) = clamp(z0 + gu * (u - x0) + gv * (v - y0), z_lo, z_hi)``.
    Steep triangles (``hypot(gu, gv) > _STEEP_GRAD_DEC_THRESHOLD``) also carry a 50-digit ``Decimal``
    plane representation projected directly from world coordinates to eliminate internal float64 gradient
    amplification. Open surfaces retain every non-sliver triangle (``|det2| > 1e-13``), while closed
    components cull only downward-facing back-faces (``nz <= 0.0``).
    The parallel ``outer_edge_flags`` list marks each CCW edge ``(e0, e1, e2)`` as ``True`` iff no
    opposite-directed CCW coronal triangle shares that edge in 2D (open scan borders / silhouettes).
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

    have_world_frame = (
        v_world is not None
        and plat is not None
        and u_hat is not None
        and v_hat is not None
        and w_arr is not None
    )
    d_frame: Optional[
        Tuple[
            Tuple[Decimal, Decimal, Decimal],
            Tuple[Decimal, Decimal, Decimal],
            Tuple[Decimal, Decimal, Decimal],
            Tuple[Decimal, Decimal, Decimal],
        ]
    ] = None

    tris: List[_CoronalTri] = []
    tri_vids: List[Tuple[int, int, int]] = []
    dir_edge_max_alt: Dict[Tuple[int, int], float] = {}
    for fi in cand_ids.tolist():
        i0, i1, i2 = int(f_arr[fi, 0]), int(f_arr[fi, 1]), int(f_arr[fi, 2])
        x0, y0, z0 = float(u_all[i0]), float(v_all[i0]), float(z_all[i0])
        x1, y1, z1 = float(u_all[i1]), float(v_all[i1]), float(z_all[i1])
        x2, y2, z2 = float(u_all[i2]), float(v_all[i2]), float(z_all[i2])

        du1, dv1, dz1 = x1 - x0, y1 - y0, z1 - z0
        du2, dv2, dz2 = x2 - x0, y2 - y0, z2 - z0
        det2 = du1 * dv2 - dv1 * du2
        if abs(det2) <= 1e-13:
            continue
        # Signed z-component of unnormalized triangle normal equals det2.
        if bool(is_closed_face[fi]) and det2 <= 0.0:
            continue

        if det2 < 0.0:
            i1, i2 = i2, i1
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

        steep_dec: Optional[_SteepDecPlane] = None
        if math.hypot(gu, gv) > _STEEP_GRAD_DEC_THRESHOLD:
            with _decimal_localcontext() as ctx:
                ctx.prec = 50
                if have_world_frame:
                    if d_frame is None:
                        assert plat is not None and u_hat is not None and v_hat is not None and w_arr is not None
                        d_frame = (
                            (Decimal(plat[0]), Decimal(plat[1]), Decimal(plat[2])),
                            (Decimal(float(u_hat[0])), Decimal(float(u_hat[1])), Decimal(float(u_hat[2]))),
                            (Decimal(float(v_hat[0])), Decimal(float(v_hat[1])), Decimal(float(v_hat[2]))),
                            (Decimal(float(w_arr[0])), Decimal(float(w_arr[1])), Decimal(float(w_arr[2]))),
                        )
                    assert v_world is not None
                    d_plat, d_uh, d_vh, d_wh = d_frame
                    dx0, dy0, dz0_d = _proj_world_pt_dec(
                        (float(v_world[i0, 0]), float(v_world[i0, 1]), float(v_world[i0, 2])),
                        d_plat,
                        d_uh,
                        d_vh,
                        d_wh,
                    )
                    dx1, dy1, dz1_d = _proj_world_pt_dec(
                        (float(v_world[i1, 0]), float(v_world[i1, 1]), float(v_world[i1, 2])),
                        d_plat,
                        d_uh,
                        d_vh,
                        d_wh,
                    )
                    dx2, dy2, dz2_d = _proj_world_pt_dec(
                        (float(v_world[i2, 0]), float(v_world[i2, 1]), float(v_world[i2, 2])),
                        d_plat,
                        d_uh,
                        d_vh,
                        d_wh,
                    )
                else:
                    dx0, dy0, dz0_d = Decimal(x0), Decimal(y0), Decimal(z0)
                    dx1, dy1, dz1_d = Decimal(x1), Decimal(y1), Decimal(z1)
                    dx2, dy2, dz2_d = Decimal(x2), Decimal(y2), Decimal(z2)
                ddu1, ddv1, ddz1 = dx1 - dx0, dy1 - dy0, dz1_d - dz0_d
                ddu2, ddv2, ddz2 = dx2 - dx0, dy2 - dy0, dz2_d - dz0_d
                ddet2 = ddu1 * ddv2 - ddv1 * ddu2
                if abs(ddet2) > Decimal("1e-25"):
                    dgu = (ddz1 * ddv2 - ddz2 * ddv1) / ddet2
                    dgv = (ddu1 * ddz2 - ddu2 * ddz1) / ddet2
                    dz_lo_d = min(dz0_d, dz1_d, dz2_d)
                    dz_hi_d = max(dz0_d, dz1_d, dz2_d)
                    gu_d = float(dgu)
                    gv_d = float(dgv)
                    h0_d = float(dz0_d - dgu * dx0 - dgv * dy0)
                    if math.isfinite(gu_d) and math.isfinite(gv_d) and math.isfinite(h0_d):
                        gu, gv, h0 = gu_d, gv_d, h0_d
                        z_lo, z_hi = float(dz_lo_d), float(dz_hi_d)
                        steep_dec = (
                            dx0,
                            dy0,
                            dz0_d,
                            dx1,
                            dy1,
                            dz1_d,
                            dx2,
                            dy2,
                            dz2_d,
                            dgu,
                            dgv,
                            dz_lo_d,
                            dz_hi_d,
                        )

        tris.append((x0, y0, z0, x1, y1, z1, x2, y2, z2, h0, gu, gv, z_lo, z_hi, steep_dec))
        tri_vids.append((i0, i1, i2))
        for ea, eb, ax_e, ay_e, bx_e, by_e in (
            (i0, i1, x0, y0, x1, y1),
            (i1, i2, x1, y1, x2, y2),
            (i2, i0, x2, y2, x0, y0),
        ):
            elen = math.hypot(bx_e - ax_e, by_e - ay_e)
            alt = (det2 / elen) if elen > 1e-15 else 0.0
            ekey = (ea, eb)
            prev_alt = dir_edge_max_alt.get(ekey, 0.0)
            if alt > prev_alt:
                dir_edge_max_alt[ekey] = alt

    seam_min_alt = max(_CLIP_TOL_MM, 2.0 * pos_unc)
    outer_edge_flags: List[Tuple[bool, bool, bool]] = [
        (
            dir_edge_max_alt.get((i1, i0), 0.0) <= seam_min_alt,
            dir_edge_max_alt.get((i2, i1), 0.0) <= seam_min_alt,
            dir_edge_max_alt.get((i0, i2), 0.0) <= seam_min_alt,
        )
        for i0, i1, i2 in tri_vids
    ]
    return tris, outer_edge_flags


def _voronoi_split_segment_t_2d(
    t0: float,
    t1: float,
    ax: float,
    ay: float,
    du: float,
    dv: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> List[float]:
    """Return sorted breakpoints in ``[t0, t1]`` where ``p(t) = A + t*(B-A)`` crosses the
    3 edge lines or 6 vertex-edge Voronoi normal lines of CCW triangle ``(V0, V1, V2)``.

    On every resulting sub-interval ``[ca, cb]``, ``p(t) -> Proj_T(p(t))`` lies inside a single
    Voronoi region, so ``t -> z_T(Proj_T(p(t)))`` is strictly affine with zero extrapolation.
    """
    cuts: List[float] = [t0, t1]
    eps_t = 1e-13
    for p0x, p0y, p1x, p1y in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
        ex = p1x - p0x
        ey = p1y - p0y
        # Edge line: (p(t) - p0) x e = 0  <=>  (p(t) - p0) . (-ey, ex) = 0
        denom_e = du * (-ey) + dv * ex
        if abs(denom_e) > 1e-18:
            tc = -((ax - p0x) * (-ey) + (ay - p0y) * ex) / denom_e
            if t0 + eps_t < tc < t1 - eps_t:
                cuts.append(tc)
        # Vertex-edge normal lines at p0 and p1: (p(t) - pk) . (ex, ey) = 0
        denom_n = du * ex + dv * ey
        if abs(denom_n) > 1e-18:
            for pkx, pky in ((p0x, p0y), (p1x, p1y)):
                tc = -((ax - pkx) * ex + (ay - pky) * ey) / denom_n
                if t0 + eps_t < tc < t1 - eps_t:
                    cuts.append(tc)
    cuts.sort()
    out: List[float] = [cuts[0]]
    for c in cuts[1:]:
        if c - out[-1] > eps_t:
            out.append(c)
    if out[-1] < t1:
        out[-1] = t1
    return out


def _voronoi_split_segment_t_dec(
    t0: Decimal,
    t1: Decimal,
    d_ax: Decimal,
    d_ay: Decimal,
    d_du: Decimal,
    d_dv: Decimal,
    dx0: Decimal,
    dy0: Decimal,
    dx1: Decimal,
    dy1: Decimal,
    dx2: Decimal,
    dy2: Decimal,
) -> List[Decimal]:
    """50-digit Decimal Voronoi breakpoints in ``[t0, t1]`` for a steep triangle."""
    cuts: List[Decimal] = [t0, t1]
    eps_t = Decimal("1e-14")
    eps_d = Decimal("1e-30")
    for p0x, p0y, p1x, p1y in ((dx0, dy0, dx1, dy1), (dx1, dy1, dx2, dy2), (dx2, dy2, dx0, dy0)):
        ex = p1x - p0x
        ey = p1y - p0y
        denom_e = d_du * (-ey) + d_dv * ex
        if abs(denom_e) > eps_d:
            tc = -((d_ax - p0x) * (-ey) + (d_ay - p0y) * ex) / denom_e
            if t0 + eps_t < tc < t1 - eps_t:
                cuts.append(tc)
        denom_n = d_du * ex + d_dv * ey
        if abs(denom_n) > eps_d:
            for pkx, pky in ((p0x, p0y), (p1x, p1y)):
                tc = -((d_ax - pkx) * ex + (d_ay - pky) * ey) / denom_n
                if t0 + eps_t < tc < t1 - eps_t:
                    cuts.append(tc)
    cuts.sort()
    out: List[Decimal] = [cuts[0]]
    for c in cuts[1:]:
        if c - out[-1] > eps_t:
            out.append(c)
    if out[-1] < t1:
        out[-1] = t1
    return out


def _evaluate_polyline_margin_elevation(
    uvz: np.ndarray,
    segs: List[Tuple[int, int, float]],
    coronal_tris: List[_CoronalTri],
    total_perimeter: float,
    *,
    pos_unc: float = 0.0,
    tri_outer_edges: Optional[List[Tuple[bool, bool, bool]]] = None,
    margin_world: Optional[Tuple[Tuple[float, float, float], ...]] = None,
    plat: Optional[Tuple[float, float, float]] = None,
    u_hat: Optional[np.ndarray] = None,
    v_hat: Optional[np.ndarray] = None,
    w_arr: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, float, float, float, float, float, float, float]:
    """Exact continuous segment-to-surface elevation evaluation with 1D coronal upper envelope,
    exact 2D barycentric closest-point clamping (zero out-of-triangle extrapolation across slanted
    steep edges), and certified boundary-transition + open-border coverage conditioning bounds.

    Returns ``(cov_frac, cov_lo, cov_hi, max_sub, max_sup, mean_signed_depth, sub_lo, sub_hi, sup_lo, sup_hi)``.
    """
    covered_len = 0.0
    covered_len_lo = 0.0
    covered_len_hi = 0.0
    weighted_depth_sum = 0.0
    max_sub = 0.0
    max_sup = 0.0
    sub_lo = 0.0
    sub_hi = 0.0
    sup_lo = 0.0
    sup_hi = 0.0

    # Precompute 2D AABBs of coronal triangles for fast segment broadphase.
    n_t = len(coronal_tris)
    if n_t == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    tri_u_min = [min(t[0], t[3], t[6]) for t in coronal_tris]
    tri_u_max = [max(t[0], t[3], t[6]) for t in coronal_tris]
    tri_v_min = [min(t[1], t[4], t[7]) for t in coronal_tris]
    tri_v_max = [max(t[1], t[4], t[7]) for t in coronal_tris]
    tri_aabbs = (tri_u_min, tri_u_max, tri_v_min, tri_v_max)

    have_world_margin = (
        margin_world is not None
        and plat is not None
        and u_hat is not None
        and v_hat is not None
        and w_arr is not None
    )
    d_margin_uvz: Optional[List[Tuple[Decimal, Decimal, Decimal]]] = None

    def _get_d_seg_uv(i_a: int, i_b: int, ax_f: float, ay_f: float, bx_f: float, by_f: float) -> Tuple[Decimal, Decimal, Decimal, Decimal]:
        nonlocal d_margin_uvz
        if have_world_margin:
            if d_margin_uvz is None:
                assert margin_world is not None and plat is not None
                assert u_hat is not None and v_hat is not None and w_arr is not None
                d_plat = (Decimal(plat[0]), Decimal(plat[1]), Decimal(plat[2]))
                d_uh = (Decimal(float(u_hat[0])), Decimal(float(u_hat[1])), Decimal(float(u_hat[2])))
                d_vh = (Decimal(float(v_hat[0])), Decimal(float(v_hat[1])), Decimal(float(v_hat[2])))
                d_wh = (Decimal(float(w_arr[0])), Decimal(float(w_arr[1])), Decimal(float(w_arr[2])))
                d_margin_uvz = [_proj_world_pt_dec(pt_w, d_plat, d_uh, d_vh, d_wh) for pt_w in margin_world]
            d_ax_v, d_ay_v, _ = d_margin_uvz[i_a]
            d_bx_v, d_by_v, _ = d_margin_uvz[i_b]
            return d_ax_v, d_ay_v, d_bx_v, d_by_v
        return Decimal(ax_f), Decimal(ay_f), Decimal(bx_f), Decimal(by_f)

    seg_pad = max(1e-9, 4.0 * pos_unc)
    vtx_near_r = max(_CLIP_TOL_MM, pos_unc) * (1.0 + 1e-6)
    vtx_near_r2 = vtx_near_r * vtx_near_r

    for idx_a, idx_b, seg_len in segs:
        ax, ay, az = float(uvz[idx_a, 0]), float(uvz[idx_a, 1]), float(uvz[idx_a, 2])
        bx, by, bz = float(uvz[idx_b, 0]), float(uvz[idx_b, 1]), float(uvz[idx_b, 2])
        su_min, su_max = (ax, bx) if ax <= bx else (bx, ax)
        sv_min, sv_max = (ay, by) if ay <= by else (by, ay)

        # Each piece is (t0, t1, t_ref, z_ref, b_lin, z_lo_p, z_hi_p, ti, is_strict_in)
        # where z_T(Proj_T(p(t))) is strictly affine on [t0, t1] with zero extrapolation.
        pieces: List[Tuple[float, float, float, float, float, float, float, int, bool]] = []
        lo_cov_ivs: List[Tuple[float, float]] = []
        hi_cov_ivs: List[Tuple[float, float]] = []
        point_hits: List[Tuple[float, float, int]] = []
        extra_seg_bps: List[float] = []
        seg_cands: List[int] = []
        seg_has_steep = False
        du = bx - ax
        dv = by - ay
        dz_m = bz - az
        seg_len2 = du * du + dv * dv

        for ti in range(n_t):
            if (
                tri_u_max[ti] < su_min - seg_pad
                or tri_u_min[ti] > su_max + seg_pad
                or tri_v_max[ti] < sv_min - seg_pad
                or tri_v_min[ti] > sv_max + seg_pad
            ):
                continue
            seg_cands.append(ti)
            tri = coronal_tris[ti]
            x0, y0, z0, x1, y1, z1, x2, y2, z2, _h0, _gu, _gv, _zlo, _zhi, steep_dec = tri
            outer_e = tri_outer_edges[ti] if tri_outer_edges is not None else (False, False, False)
            has_outer = outer_e[0] or outer_e[1] or outer_e[2]
            nom_tols = (
                0.0 if outer_e[0] else _CLIP_TOL_MM,
                0.0 if outer_e[1] else _CLIP_TOL_MM,
                0.0 if outer_e[2] else _CLIP_TOL_MM,
            )

            # Add closest-approach parameters for triangle vertices within pos_unc of segment A->B.
            if seg_len2 > 1e-24 and pos_unc > 0.0:
                for vx, vy in ((x0, y0), (x1, y1), (x2, y2)):
                    tv = ((vx - ax) * du + (vy - ay) * dv) / seg_len2
                    if 1e-12 < tv < 1.0 - 1e-12:
                        dxv = vx - (ax + tv * du)
                        dyv = vy - (ay + tv * dv)
                        if dxv * dxv + dyv * dyv <= vtx_near_r2:
                            extra_seg_bps.append(tv)

            if steep_dec is not None:
                seg_has_steep = True
                with _decimal_localcontext() as ctx:
                    ctx.prec = 50
                    d_ax, d_ay, d_bx, d_by = _get_d_seg_uv(idx_a, idx_b, ax, ay, bx, by)
                    dx0, dy0, dz0_d, dx1, dy1, dz1_d, dx2, dy2, dz2_d, _dgu, _dgv, dz_lo_d, dz_hi_d = steep_dec
                    clipped_d = _clip_segment_to_ccw_tri_2d_dec(
                        d_ax, d_ay, d_bx, d_by, dx0, dy0, dx1, dy1, dx2, dy2, edge_tols=nom_tols
                    )
                    if has_outer and pos_unc > 0.0:
                        lo_tols = (
                            -pos_unc if outer_e[0] else _CLIP_TOL_MM,
                            -pos_unc if outer_e[1] else _CLIP_TOL_MM,
                            -pos_unc if outer_e[2] else _CLIP_TOL_MM,
                        )
                        hi_tols = (
                            pos_unc if outer_e[0] else _CLIP_TOL_MM,
                            pos_unc if outer_e[1] else _CLIP_TOL_MM,
                            pos_unc if outer_e[2] else _CLIP_TOL_MM,
                        )
                        lo_d = _clip_segment_to_ccw_tri_2d_dec(
                            d_ax, d_ay, d_bx, d_by, dx0, dy0, dx1, dy1, dx2, dy2, edge_tols=lo_tols, exact_tol_cross=True
                        )
                        if lo_d is not None:
                            lo_cov_ivs.append((float(lo_d[0]), float(lo_d[1])))
                        hi_d = _clip_segment_to_ccw_tri_2d_dec(
                            d_ax, d_ay, d_bx, d_by, dx0, dy0, dx1, dy1, dx2, dy2, edge_tols=hi_tols, exact_tol_cross=True
                        )
                        if hi_d is not None:
                            hi_cov_ivs.append((float(hi_d[0]), float(hi_d[1])))
                    elif clipped_d is not None:
                        t0_cf, t1_cf = float(clipped_d[0]), float(clipped_d[1])
                        if t1_cf > t0_cf:
                            lo_cov_ivs.append((t0_cf, t1_cf))
                            hi_cov_ivs.append((t0_cf, t1_cf))
                    if clipped_d is None:
                        continue
                    t0_d, t1_d = clipped_d
                    d_du = d_bx - d_ax
                    d_dv = d_by - d_ay
                    if float(t1_d - t0_d) <= 1e-12:
                        tm_d = (t0_d + t1_d) * Decimal("0.5")
                        dpx = d_ax + tm_d * d_du
                        dpy = d_ay + tm_d * d_dv
                        l0, l1, l2, _d2, is_in_p = _project_point_to_ccw_tri_2d_dec(
                            dpx, dpy, dx0, dy0, dx1, dy1, dx2, dy2
                        )
                        if is_in_p:
                            zp_d = l0 * dz0_d + l1 * dz1_d + l2 * dz2_d
                            if zp_d < dz_lo_d:
                                zp_d = dz_lo_d
                            elif zp_d > dz_hi_d:
                                zp_d = dz_hi_d
                            tm_f = float(tm_d)
                            point_hits.append((tm_f, float(zp_d), ti))
                            extra_seg_bps.append(tm_f)
                    else:
                        cuts_d = _voronoi_split_segment_t_dec(
                            t0_d, t1_d, d_ax, d_ay, d_du, d_dv, dx0, dy0, dx1, dy1, dx2, dy2
                        )
                        for ci in range(len(cuts_d) - 1):
                            ca_d, cb_d = cuts_d[ci], cuts_d[ci + 1]
                            dt_f = float(cb_d - ca_d)
                            if dt_f <= 1e-12:
                                continue
                            cm_d = (ca_d + cb_d) * Decimal("0.5")
                            la0, la1, la2, _da2, _ina = _project_point_to_ccw_tri_2d_dec(
                                d_ax + ca_d * d_du, d_ay + ca_d * d_dv, dx0, dy0, dx1, dy1, dx2, dy2
                            )
                            lb0, lb1, lb2, _db2, _inb = _project_point_to_ccw_tri_2d_dec(
                                d_ax + cb_d * d_du, d_ay + cb_d * d_dv, dx0, dy0, dx1, dy1, dx2, dy2
                            )
                            _lm0, _lm1, _lm2, _dm2, in_m = _project_point_to_ccw_tri_2d_dec(
                                d_ax + cm_d * d_du, d_ay + cm_d * d_dv, dx0, dy0, dx1, dy1, dx2, dy2
                            )
                            za_d = la0 * dz0_d + la1 * dz1_d + la2 * dz2_d
                            zb_d = lb0 * dz0_d + lb1 * dz1_d + lb2 * dz2_d
                            if za_d < dz_lo_d:
                                za_d = dz_lo_d
                            elif za_d > dz_hi_d:
                                za_d = dz_hi_d
                            if zb_d < dz_lo_d:
                                zb_d = dz_lo_d
                            elif zb_d > dz_hi_d:
                                zb_d = dz_hi_d
                            za_f = float(za_d)
                            zb_f = float(zb_d)
                            ca_f = float(ca_d)
                            cb_f = float(cb_d)
                            cm_f = 0.5 * (ca_f + cb_f)
                            z_ref_f = 0.5 * (za_f + zb_f)
                            b_lin_f = float((zb_d - za_d) / (cb_d - ca_d))
                            pieces.append(
                                (
                                    ca_f,
                                    cb_f,
                                    cm_f,
                                    z_ref_f,
                                    b_lin_f,
                                    min(za_f, zb_f),
                                    max(za_f, zb_f),
                                    ti,
                                    in_m,
                                )
                            )
            else:
                clipped = _clip_segment_to_ccw_tri_2d(
                    ax, ay, bx, by, x0, y0, x1, y1, x2, y2, edge_tols=nom_tols
                )
                if has_outer and pos_unc > 0.0:
                    lo_tols = (
                        -pos_unc if outer_e[0] else _CLIP_TOL_MM,
                        -pos_unc if outer_e[1] else _CLIP_TOL_MM,
                        -pos_unc if outer_e[2] else _CLIP_TOL_MM,
                    )
                    hi_tols = (
                        pos_unc if outer_e[0] else _CLIP_TOL_MM,
                        pos_unc if outer_e[1] else _CLIP_TOL_MM,
                        pos_unc if outer_e[2] else _CLIP_TOL_MM,
                    )
                    lo_c = _clip_segment_to_ccw_tri_2d(
                        ax, ay, bx, by, x0, y0, x1, y1, x2, y2, edge_tols=lo_tols, exact_tol_cross=True
                    )
                    if lo_c is not None:
                        lo_cov_ivs.append(lo_c)
                    hi_c = _clip_segment_to_ccw_tri_2d(
                        ax, ay, bx, by, x0, y0, x1, y1, x2, y2, edge_tols=hi_tols, exact_tol_cross=True
                    )
                    if hi_c is not None:
                        hi_cov_ivs.append(hi_c)
                elif clipped is not None and clipped[1] > clipped[0]:
                    lo_cov_ivs.append(clipped)
                    hi_cov_ivs.append(clipped)
                if clipped is None:
                    continue
                t0, t1 = clipped
                if t1 - t0 <= 1e-12:
                    t_ref = 0.5 * (t0 + t1)
                    zp, _dp, is_in_p = _eval_tri_z_bary(ax + t_ref * du, ay + t_ref * dv, tri)
                    if is_in_p:
                        point_hits.append((t_ref, zp, ti))
                        extra_seg_bps.append(t_ref)
                else:
                    cuts = _voronoi_split_segment_t_2d(t0, t1, ax, ay, du, dv, x0, y0, x1, y1, x2, y2)
                    for ci in range(len(cuts) - 1):
                        ca, cb = cuts[ci], cuts[ci + 1]
                        dt_c = cb - ca
                        if dt_c <= 1e-12:
                            continue
                        cm = 0.5 * (ca + cb)
                        za_f, _da, _ina = _eval_tri_z_bary(ax + ca * du, ay + ca * dv, tri)
                        zb_f, _db, _inb = _eval_tri_z_bary(ax + cb * du, ay + cb * dv, tri)
                        _zm_f, _dm, in_m = _eval_tri_z_bary(ax + cm * du, ay + cm * dv, tri)
                        pieces.append(
                            (
                                ca,
                                cb,
                                cm,
                                0.5 * (za_f + zb_f),
                                (zb_f - za_f) / dt_c,
                                min(za_f, zb_f),
                                max(za_f, zb_f),
                                ti,
                                in_m,
                            )
                        )

        covered_len_lo += seg_len * _interval_union_length(lo_cov_ivs)
        covered_len_hi += seg_len * _interval_union_length(hi_cov_ivs)

        if not pieces:
            continue

        # Collect exact breakpoints (endpoints + nearby vertices + pairwise line intersections).
        raw_bps: List[float] = list(extra_seg_bps)
        for t0, t1, _tr, _zr, _bl, _zlo, _zhi, _ti, _sin in pieces:
            raw_bps.append(t0)
            raw_bps.append(t1)
        m_p = len(pieces)
        for i in range(m_p):
            t0i, t1i, tri_ref, zri, bi, _zli, _zhi, _tii, _sini = pieces[i]
            for j in range(i + 1, m_p):
                t0j, t1j, trj_ref, zrj, bj, _zlj, _zhj, _tij, _sinj = pieces[j]
                lo = t0i if t0i >= t0j else t0j
                hi = t1i if t1i <= t1j else t1j
                if hi - lo <= 1e-12:
                    continue
                db = bi - bj
                if abs(db) > 1e-15:
                    t_ov = 0.5 * (lo + hi)
                    zi_ov = zri + bi * (t_ov - tri_ref)
                    zj_ov = zrj + bj * (t_ov - trj_ref)
                    tc = t_ov + (zj_ov - zi_ov) / db
                    if lo + 1e-12 < tc < hi - 1e-12:
                        raw_bps.append(tc)

        raw_bps.sort()
        bps: List[float] = [raw_bps[0]]
        for bp in raw_bps[1:]:
            if bp - bps[-1] > 1e-12:
                bps.append(bp)
        if bps[-1] < raw_bps[-1]:
            bps[-1] = raw_bps[-1]

        d_seg_vals: Optional[Tuple[Decimal, Decimal, Decimal, Decimal]] = None
        if seg_has_steep:
            with _decimal_localcontext() as ctx:
                ctx.prec = 50
                d_seg_vals = _get_d_seg_uv(idx_a, idx_b, ax, ay, bx, by)

        for k_bp in range(len(bps) - 1):
            ta = bps[k_bp]
            tb = bps[k_bp + 1]
            dt = tb - ta
            if dt <= 1e-12:
                continue
            tm = 0.5 * (ta + tb)

            # Strictly interior pieces always dominate exterior clip-tolerance halo overhangs;
            # halo overhangs act only as seam-watertightness fallback when no strict piece covers tm.
            best_z = -math.inf
            best_tref = 0.0
            best_zref = 0.0
            best_b = 0.0
            best_zlo = 0.0
            best_zhi = 0.0
            best_ti = -1
            best_strict = False
            found = False
            for t0, t1, t_ref, z_ref, b_lin, z_lo_p, z_hi_p, ti_p, is_strict in pieces:
                if t0 <= tm + 1e-13 and tm <= t1 + 1e-13:
                    if found and best_strict and (not is_strict):
                        continue
                    zm_tri = _clamp_z(z_ref + b_lin * (tm - t_ref), z_lo_p, z_hi_p)
                    if (not found) or (is_strict and not best_strict) or (zm_tri > best_z):
                        found = True
                        best_strict = is_strict
                        best_z = zm_tri
                        best_tref = t_ref
                        best_zref = z_ref
                        best_b = b_lin
                        best_zlo = z_lo_p
                        best_zhi = z_hi_p
                        best_ti = ti_p
            if not found:
                continue

            za_tri = _clamp_z(best_zref + best_b * (ta - best_tref), best_zlo, best_zhi)
            zb_tri = _clamp_z(best_zref + best_b * (tb - best_tref), best_zlo, best_zhi)
            z_ma = az + dz_m * ta
            z_mb = az + dz_m * tb
            da = za_tri - z_ma
            db_val = zb_tri - z_mb
            sub_loc = max(0.0, da, db_val)
            sup_loc = max(0.0, -da, -db_val)
            if sub_loc > max_sub:
                max_sub = sub_loc
            if sup_loc > max_sup:
                max_sup = sup_loc

            d_pta: Optional[Tuple[Decimal, Decimal]] = None
            d_ptb: Optional[Tuple[Decimal, Decimal]] = None
            d_ptm: Optional[Tuple[Decimal, Decimal]] = None
            if d_seg_vals is not None:
                with _decimal_localcontext() as ctx:
                    ctx.prec = 50
                    d_ax_s, d_ay_s, d_bx_s, d_by_s = d_seg_vals
                    d_du_s = d_bx_s - d_ax_s
                    d_dv_s = d_by_s - d_ay_s
                    d_ta = Decimal(ta)
                    d_tb = Decimal(tb)
                    d_tm = Decimal(tm)
                    d_pta = (d_ax_s + d_ta * d_du_s, d_ay_s + d_ta * d_dv_s)
                    d_ptb = (d_ax_s + d_tb * d_du_s, d_ay_s + d_tb * d_dv_s)
                    d_ptm = (d_ax_s + d_tm * d_du_s, d_ay_s + d_tm * d_dv_s)

            zm_tri = _clamp_z(best_zref + best_b * (tm - best_tref), best_zlo, best_zhi)
            z_mm = az + dz_m * tm
            z_margin_unc = 2.0 * pos_unc
            for t_ev, z_ev, zm_ev, d_ev in (
                (ta, za_tri, z_ma, d_pta),
                (tb, zb_tri, z_mb, d_ptb),
                (tm, zm_tri, z_mm, d_ptm),
            ):
                ze_lo, ze_hi, _ce = _point_env_z_bounds(
                    ax + t_ev * du,
                    ay + t_ev * dv,
                    best_ti,
                    z_ev,
                    pos_unc,
                    seg_cands,
                    coronal_tris,
                    tri_aabbs,
                    d_pt=d_ev,
                )
                de_lo = ze_lo - zm_ev - z_margin_unc
                de_hi = ze_hi - zm_ev + z_margin_unc
                if de_lo > sub_lo:
                    sub_lo = de_lo
                if de_hi > sub_hi:
                    sub_hi = de_hi
                if -de_hi > sup_lo:
                    sup_lo = -de_hi
                if -de_lo > sup_hi:
                    sup_hi = -de_lo

            seg_piece_len = seg_len * dt
            covered_len += seg_piece_len
            weighted_depth_sum += seg_piece_len * 0.5 * (da + db_val)

        # Include exact strict point-contact peaks that lie above the covered domain.
        for tp, zp, ti_p in point_hits:
            if any(t0 <= tp + 1e-11 and tp <= t1 + 1e-11 for t0, t1, _tr, _zr, _b, _zl, _zh, _ti, _sin in pieces):
                strict_cov = [
                    _clamp_z(z_ref + b_lin * (tp - t_ref), z_lo_p, z_hi_p)
                    for t0, t1, t_ref, z_ref, b_lin, z_lo_p, z_hi_p, _ti, is_strict in pieces
                    if is_strict and t0 <= tp + 1e-11 and tp <= t1 + 1e-11
                ]
                if strict_cov:
                    env_z = max(strict_cov)
                else:
                    env_z = max(
                        _clamp_z(z_ref + b_lin * (tp - t_ref), z_lo_p, z_hi_p)
                        for t0, t1, t_ref, z_ref, b_lin, z_lo_p, z_hi_p, _ti, _sin in pieces
                        if t0 <= tp + 1e-11 and tp <= t1 + 1e-11
                    )
                if zp > env_z:
                    z_mp = az + dz_m * tp
                    d_pt_val = zp - z_mp
                    if d_pt_val > max_sub:
                        max_sub = d_pt_val
                    if -d_pt_val > max_sup:
                        max_sup = -d_pt_val
                    d_ptp: Optional[Tuple[Decimal, Decimal]] = None
                    if d_seg_vals is not None:
                        with _decimal_localcontext() as ctx:
                            ctx.prec = 50
                            d_ax_s, d_ay_s, d_bx_s, d_by_s = d_seg_vals
                            d_tp = Decimal(tp)
                            d_ptp = (d_ax_s + d_tp * (d_bx_s - d_ax_s), d_ay_s + d_tp * (d_by_s - d_ay_s))
                    zp_lo, zp_hi, _cp = _point_env_z_bounds(
                        ax + tp * du,
                        ay + tp * dv,
                        ti_p,
                        zp,
                        pos_unc,
                        seg_cands,
                        coronal_tris,
                        tri_aabbs,
                        d_pt=d_ptp,
                    )
                    dp_lo = zp_lo - z_mp - 2.0 * pos_unc
                    dp_hi = zp_hi - z_mp + 2.0 * pos_unc
                    if dp_lo > sub_lo:
                        sub_lo = dp_lo
                    if dp_hi > sub_hi:
                        sub_hi = dp_hi
                    if -dp_hi > sup_lo:
                        sup_lo = -dp_hi
                    if -dp_lo > sup_hi:
                        sup_hi = -dp_lo

    cov_frac = min(1.0, max(0.0, covered_len / total_perimeter)) if total_perimeter > 0.0 else 0.0
    cov_lo = min(cov_frac, max(0.0, covered_len_lo / total_perimeter)) if total_perimeter > 0.0 else 0.0
    cov_hi = min(1.0, max(cov_frac, covered_len_hi / total_perimeter)) if total_perimeter > 0.0 else 0.0
    if covered_len <= 1e-12:
        return 0.0, _clean_zero(cov_lo), _clean_zero(cov_hi), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    mean_depth = weighted_depth_sum / covered_len
    if mean_depth > max_sub:
        mean_depth = max_sub
    elif mean_depth < -max_sup:
        mean_depth = -max_sup
    return (
        _clean_zero(cov_frac),
        _clean_zero(cov_lo),
        _clean_zero(cov_hi),
        _clean_zero(max_sub),
        _clean_zero(max_sup),
        _clean_zero(mean_depth),
        _clean_zero(sub_lo),
        _clean_zero(sub_hi),
        _clean_zero(sup_lo),
        _clean_zero(sup_hi),
    )


def _norm_angle_2pi(ang: float) -> float:
    two_pi = 2.0 * math.pi
    val = ang % two_pi
    if val >= two_pi:
        val = 0.0
    return val


def _evaluate_circular_cuff_margin_elevation(
    radius: float,
    cuff_z: float,
    coronal_tris: List[_CoronalTri],
    *,
    pos_unc: float = 0.0,
    tri_outer_edges: Optional[List[Tuple[bool, bool, bool]]] = None,
) -> Tuple[float, float, float, float, float, float, float, float, float, float]:
    """Exact continuous circle-to-surface elevation evaluation with exact 2D barycentric
    clamping, exact analytical integral, 3-zone radial tangency classification, and certified
    boundary/tangency + open-border coverage conditioning bounds.
    """
    two_pi = 2.0 * math.pi
    n_t = len(coronal_tris)
    if n_t == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # Three-zone radial tangency thresholds around SE(3) coordinate uncertainty:
    # - Zone 1 (rad_margin < r_out): certified 0-measure / disjoint exterior contact.
    # - Zone 2 (r_out <= rad_margin <= r_in): uncertain near-tangent transition band;
    #   both inclusion and exclusion are propagated into [sub_lo, sub_hi] and [sup_lo, sup_hi].
    # - Zone 3 (rad_margin > r_in): certified positive-length circular arc.
    base_unc = pos_unc if pos_unc > 0.0 else (_SE3_COND_ULP_FACTOR * _SE3_COND_SCALE_FLOOR_MM)
    r_out = min(0.5 * base_unc, 2.5e-4 * radius)
    tan_tol = min(1.5 * base_unc, 7.5e-4 * radius)
    r_in = min(2.5 * base_unc, 1.25e-3 * radius)
    aabb_pad = max(1e-9, 4.0 * max(pos_unc, r_in))

    tri_u_min = [min(t[0], t[3], t[6]) for t in coronal_tris]
    tri_u_max = [max(t[0], t[3], t[6]) for t in coronal_tris]
    tri_v_min = [min(t[1], t[4], t[7]) for t in coronal_tris]
    tri_v_max = [max(t[1], t[4], t[7]) for t in coronal_tris]
    tri_aabbs = (tri_u_min, tri_u_max, tri_v_min, tri_v_max)

    # Each arc entry is (a0, a1, ti, c_cos, c_sin) on [0, 2*pi] with a0 < a1.
    arcs: List[Tuple[float, float, int, float, float]] = []
    extra_bps: List[float] = []
    near_tis: List[int] = []
    eligible_tis: List[int] = []
    zone1_tis: Set[int] = set()
    uncertain_tis: Set[int] = set()
    uncertain_probes: List[Tuple[int, float]] = []
    narrow_arc_probes: List[Tuple[float, int]] = []
    cov_lo_ivs: List[Tuple[float, float]] = []
    cov_hi_ivs: List[Tuple[float, float]] = []
    hi_cov_pad = max(r_in, _CLIP_TOL_MM + pos_unc)

    for ti in range(n_t):
        if (
            tri_u_max[ti] < -radius - aabb_pad
            or tri_u_min[ti] > radius + aabb_pad
            or tri_v_max[ti] < -radius - aabb_pad
            or tri_v_min[ti] > radius + aabb_pad
        ):
            continue
        tri = coronal_tris[ti]
        x0, y0, z0, x1, y1, _z1, x2, y2, _z2, _h0, gu, gv, z_lo, z_hi, steep_dec = tri

        if steep_dec is not None:
            with _decimal_localcontext() as ctx:
                ctx.prec = 50
                dx0, dy0, _dz0, dx1, dy1, _dz1, dx2, dy2, _dz2, _dgu, _dgv, _dzlo, _dzhi = steep_dec
                d0 = Decimal(0)
                l0, l1, l2, d2_o, _in_o = _project_point_to_ccw_tri_2d_dec(
                    d0, d0, dx0, dy0, dx1, dy1, dx2, dy2
                )
                q0x_f = float(l0 * dx0 + l1 * dx1 + l2 * dx2)
                q0y_f = float(l0 * dy0 + l1 * dy1 + l2 * dy2)
                dist_o = float(d2_o.sqrt()) if d2_o > d0 else 0.0
            tx0, ty0, tx1, ty1, tx2, ty2 = x0, y0, x1, y1, x2, y2
            vx_list = ((tx0, ty0), (tx1, ty1), (tx2, ty2))
        else:
            l0, l1, l2, d2_o, _in_o = _project_point_to_ccw_tri_2d(0.0, 0.0, x0, y0, x1, y1, x2, y2)
            q0x_f = l0 * x0 + l1 * x1 + l2 * x2
            q0y_f = l0 * y0 + l1 * y1 + l2 * y2
            dist_o = math.sqrt(max(0.0, d2_o))
            tx0, ty0, tx1, ty1, tx2, ty2 = x0, y0, x1, y1, x2, y2
            vx_list = ((tx0, ty0), (tx1, ty1), (tx2, ty2))

        r_verts = [math.hypot(vx, vy) for vx, vy in vx_list]
        max_v_idx = 0
        if r_verts[1] > r_verts[max_v_idx]:
            max_v_idx = 1
        if r_verts[2] > r_verts[max_v_idx]:
            max_v_idx = 2
        max_r = r_verts[max_v_idx]

        pen = radius - dist_o
        protrude = max_r - radius
        if pen < -r_in or protrude < -r_in:
            continue

        near_tis.append(ti)
        outer_e = tri_outer_edges[ti] if tri_outer_edges is not None else (False, False, False)
        if pos_unc > 0.0:
            lo_e_tols = (
                -pos_unc if outer_e[0] else _CLIP_TOL_MM,
                -pos_unc if outer_e[1] else _CLIP_TOL_MM,
                -pos_unc if outer_e[2] else _CLIP_TOL_MM,
            )
            hi_e_tols = (
                hi_cov_pad if outer_e[0] else _CLIP_TOL_MM,
                hi_cov_pad if outer_e[1] else _CLIP_TOL_MM,
                hi_cov_pad if outer_e[2] else _CLIP_TOL_MM,
            )
            cov_lo_ivs.extend(_circle_tri_arcs_with_edge_tols(radius, tx0, ty0, tx1, ty1, tx2, ty2, lo_e_tols))
            cov_hi_ivs.extend(_circle_tri_arcs_with_edge_tols(radius, tx0, ty0, tx1, ty1, tx2, ty2, hi_e_tols))
        rad_margin = pen if pen <= protrude else protrude

        if rad_margin < r_out:
            zone1_tis.add(ti)
            continue

        if rad_margin <= r_in:
            uncertain_tis.add(ti)
            if pen <= protrude:
                if math.hypot(q0x_f, q0y_f) > 1e-15:
                    uncertain_probes.append((ti, _norm_angle_2pi(math.atan2(q0y_f, q0x_f))))
            else:
                mvx, mvy = vx_list[max_v_idx]
                if max_r > 1e-15:
                    uncertain_probes.append((ti, _norm_angle_2pi(math.atan2(mvy, mvx))))
            if rad_margin <= tan_tol:
                continue

        eligible_tis.append(ti)

        # Record near-tangent edge angles of active triangles so boundary-exit conditioning
        # always visits points where an edge approaches r = radius within r_in.
        for ax_e, ay_e, bx_e, by_e in ((tx0, ty0, tx1, ty1), (tx1, ty1, tx2, ty2), (tx2, ty2, tx0, ty0)):
            ex = bx_e - ax_e
            ey = by_e - ay_e
            len2 = ex * ex + ey * ey
            if len2 > 1e-24:
                tc = -(ax_e * ex + ay_e * ey) / len2
                tc = 0.0 if tc < 0.0 else (1.0 if tc > 1.0 else tc)
                qex = ax_e + tc * ex
                qey = ay_e + tc * ey
                re = math.hypot(qex, qey)
                if re > 1e-12 and abs(radius - re) <= r_in:
                    phi_e = _norm_angle_2pi(math.atan2(qey, qex))
                    extra_bps.append(phi_e)
                    narrow_arc_probes.append((phi_e, ti))

        tri_intervals: List[Tuple[float, float]] = []
        # Check complete circle containment first (handles inscribed tangencies like v_eq with cov=1.0).
        if _circle_inside_ccw_tri_2d(radius, tx0, ty0, tx1, ty1, tx2, ty2, tol_mm=tan_tol):
            tri_intervals.append((0.0, two_pi))
        else:
            raw_angs: List[float] = []
            for ax_e, ay_e, bx_e, by_e in ((tx0, ty0, tx1, ty1), (tx1, ty1, tx2, ty2), (tx2, ty2, tx0, ty0)):
                if (bx_e, by_e) < (ax_e, ay_e):
                    e0x, e0y, e1x, e1y = bx_e, by_e, ax_e, ay_e
                else:
                    e0x, e0y, e1x, e1y = ax_e, ay_e, bx_e, by_e
                for t in _segment_circle_roots(e0x, e0y, e1x, e1y, radius, tan_tol=tan_tol):
                    px_r = e0x + t * (e1x - e0x)
                    py_r = e0y + t * (e1y - e0y)
                    raw_angs.append(_norm_angle_2pi(math.atan2(py_r, px_r)))

            raw_angs.sort()
            angs: List[float] = []
            for ang in raw_angs:
                if not angs or abs(ang - angs[-1]) > 1e-14:
                    angs.append(ang)
                else:
                    amid_m = _norm_angle_2pi(0.5 * (angs[-1] + ang))
                    extra_bps.append(amid_m)
                    narrow_arc_probes.append((amid_m, ti))
            if len(angs) >= 2 and abs((angs[0] + two_pi) - angs[-1]) <= 1e-14:
                amid_w = _norm_angle_2pi(0.5 * (angs[-1] + angs[0] + two_pi))
                extra_bps.append(amid_w)
                narrow_arc_probes.append((amid_w, ti))
                angs.pop()

            if len(angs) == 1:
                extra_bps.append(angs[0])
                narrow_arc_probes.append((angs[0], ti))
            elif len(angs) >= 2:
                m_a = len(angs)
                for k in range(m_a):
                    a0 = angs[k]
                    a1 = angs[k + 1] if (k + 1 < m_a) else (angs[0] + two_pi)
                    gap = a1 - a0
                    if gap <= 0.0:
                        continue
                    amid = _norm_angle_2pi(0.5 * (a0 + a1))
                    _zm_chk, _dm_chk, in_m_chk = _eval_tri_z_bary(
                        radius * math.cos(amid), radius * math.sin(amid), tri
                    )
                    if gap <= 1e-9 and (in_m_chk or _dm_chk <= r_in):
                        extra_bps.append(amid)
                        narrow_arc_probes.append((amid, ti))
                    if in_m_chk and gap > 1e-13:
                        if a1 <= two_pi:
                            tri_intervals.append((a0, a1))
                        else:
                            if two_pi - a0 > 1e-15:
                                tri_intervals.append((a0, two_pi))
                            rem = a1 - two_pi
                            if rem > 1e-15:
                                tri_intervals.append((0.0, rem))

        # Record any protruding or near-circle vertex angle (r_v >= radius - r_in) not already
        # well inside a wide arc of this triangle so sharp Zone-3 lobes can never vanish.
        for idx_v, (vx, vy) in enumerate(vx_list):
            rv = r_verts[idx_v]
            if rv > 1e-12 and rv >= radius - r_in:
                phi_v = _norm_angle_2pi(math.atan2(vy, vx))
                if abs(radius - rv) <= r_in:
                    extra_bps.append(phi_v)
                    narrow_arc_probes.append((phi_v, ti))
                elif not any(a0 + 1e-9 < phi_v < a1 - 1e-9 for a0, a1 in tri_intervals):
                    _zv_chk, _dv_chk, in_v_chk = _eval_tri_z_bary(
                        radius * math.cos(phi_v), radius * math.sin(phi_v), tri
                    )
                    if in_v_chk or _dv_chk <= r_in:
                        extra_bps.append(phi_v)
                        narrow_arc_probes.append((phi_v, ti))

        if not tri_intervals:
            continue

        c_cos = gu * radius
        c_sin = gv * radius

        # Add exact interior gradient extrema angles and [z_lo, z_hi] clamp crossings as breakpoints
        # using vertex-relative formulation (zero h0 cancellation on arbitrarily steep walls).
        g_norm = math.hypot(gu, gv)
        ext_angles: List[float] = []
        if g_norm > 1e-15:
            phi_g = _norm_angle_2pi(math.atan2(gv, gu))
            ux_g = gu / g_norm
            uy_g = gv / g_norm
            ext_angles.append(phi_g)
            ext_angles.append(_norm_angle_2pi(phi_g + math.pi))
            for zbnd in (z_lo, z_hi):
                rhs_b = (ux_g * x0 + uy_g * y0 + (zbnd - z0) / g_norm) / radius
                if -1.0 - 1e-12 <= rhs_b <= 1.0 + 1e-12:
                    d_ang = math.acos(max(-1.0, min(1.0, rhs_b)))
                    ext_angles.append(_norm_angle_2pi(phi_g + d_ang))
                    ext_angles.append(_norm_angle_2pi(phi_g - d_ang))

        for a0, a1 in tri_intervals:
            arcs.append((a0, a1, ti, c_cos, c_sin))
            for pe in ext_angles:
                if a0 + 1e-13 < pe < a1 - 1e-13:
                    extra_bps.append(pe)

    cov_lo_raw = min(1.0, max(0.0, _interval_union_length(cov_lo_ivs) / two_pi)) if pos_unc > 0.0 else 0.0
    cov_hi_raw = min(1.0, max(0.0, _interval_union_length(cov_hi_ivs) / two_pi)) if pos_unc > 0.0 else 0.0

    if not arcs:
        return 0.0, _clean_zero(min(0.0, cov_lo_raw)), _clean_zero(cov_hi_raw), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # Collect all breakpoints: arc endpoints, interior extrema, near-tangent edges, and pairwise crossings.
    raw_bps: List[float] = list(extra_bps)
    for a0, a1, _ti, _cc, _cs in arcs:
        raw_bps.append(a0)
        raw_bps.append(a1)

    m_arcs = len(arcs)
    for i in range(m_arcs):
        a0i, a1i, tii, _cci, _csi = arcs[i]
        tri_i = coronal_tris[tii]
        x0i, y0i, z0i, gui, gvi = tri_i[0], tri_i[1], tri_i[2], tri_i[10], tri_i[11]
        for j in range(i + 1, m_arcs):
            a0j, a1j, tij, _ccj, _csj = arcs[j]
            lo = a0i if a0i >= a0j else a0j
            hi = a1i if a1i <= a1j else a1j
            if hi - lo <= 1e-13:
                continue
            tri_j = coronal_tris[tij]
            x0j, y0j, z0j, guj, gvj = tri_j[0], tri_j[1], tri_j[2], tri_j[10], tri_j[11]
            dgu = gui - guj
            dgv = gvi - gvj
            dg_norm = math.hypot(dgu, dgv)
            if dg_norm <= 1e-15:
                continue
            rhs = (
                (z0j - z0i) / dg_norm
                + (gui / dg_norm) * x0i
                + (gvi / dg_norm) * y0i
                - (guj / dg_norm) * x0j
                - (gvj / dg_norm) * y0j
            ) / radius
            if -1.0 - 1e-12 <= rhs <= 1.0 + 1e-12:
                base_ang = math.atan2(dgv, dgu)
                delta_ang = math.acos(max(-1.0, min(1.0, rhs)))
                for cand in (base_ang + delta_ang, base_ang - delta_ang):
                    phi_c = _norm_angle_2pi(cand)
                    if lo + 1e-13 < phi_c < hi - 1e-13:
                        raw_bps.append(phi_c)

    raw_bps.sort()
    bps: List[float] = [raw_bps[0]]
    for bp in raw_bps[1:]:
        if bp - bps[-1] > 1e-14:
            bps.append(bp)
    if bps[-1] < raw_bps[-1]:
        bps[-1] = raw_bps[-1]

    covered_rad = 0.0
    integral_depth = 0.0
    max_sub = 0.0
    max_sup = 0.0
    sub_lo = 0.0
    sub_hi = 0.0
    sup_lo = 0.0
    sup_hi = 0.0

    z_margin_unc = 2.0 * pos_unc

    for k in range(len(bps) - 1):
        pa = bps[k]
        pb = bps[k + 1]
        dphi = pb - pa
        if dphi <= 1e-13:
            continue
        pmid = 0.5 * (pa + pb)
        cm = math.cos(pmid)
        sm = math.sin(pmid)
        um = radius * cm
        vm = radius * sm
        tol_arc = min(1e-13, 0.2 * dphi)
        best_z = -math.inf
        best_ti = -1
        best_cc = 0.0
        best_cs = 0.0
        best_in_m = False
        found = False
        for a0, a1, ti_a, cc, cs in arcs:
            if a0 - tol_arc <= pmid <= a1 + tol_arc:
                zm, _dm, in_m = _eval_tri_z_bary(um, vm, coronal_tris[ti_a])
                if (not found) or (zm > best_z):
                    found = True
                    best_z = zm
                    best_ti = ti_a
                    best_cc = cc
                    best_cs = cs
                    best_in_m = in_m
        if not found:
            continue

        best_tri = coronal_tris[best_ti]
        ua = radius * math.cos(pa)
        va = radius * math.sin(pa)
        ub = radius * math.cos(pb)
        vb = radius * math.sin(pb)
        za, _da_d, _in_a = _eval_tri_z_bary(ua, va, best_tri)
        zb, _db_d, _in_b = _eval_tri_z_bary(ub, vb, best_tri)
        da = za - cuff_z
        db = zb - cuff_z
        sub_loc = max(0.0, da, db)
        sup_loc = max(0.0, -da, -db)
        if sub_loc > max_sub:
            max_sub = sub_loc
        if sup_loc > max_sup:
            max_sup = sup_loc

        for u_ev, v_ev, z_ev in ((ua, va, za), (ub, vb, zb), (um, vm, best_z)):
            ze_lo, ze_hi, cert_e = _point_env_z_bounds(
                u_ev,
                v_ev,
                best_ti,
                z_ev,
                pos_unc,
                near_tis,
                coronal_tris,
                tri_aabbs,
                zone1_tis=zone1_tis,
                uncertain_tis=uncertain_tis,
            )
            de_lo = ze_lo - cuff_z - z_margin_unc
            de_hi = ze_hi - cuff_z + z_margin_unc
            if de_hi > sub_hi:
                sub_hi = de_hi
            if -de_lo > sup_hi:
                sup_hi = -de_lo
            if cert_e:
                if de_lo > sub_lo:
                    sub_lo = de_lo
                if -de_hi > sup_lo:
                    sup_lo = -de_hi

        # Exact cancellation-free analytical integral over [pa, pb] respecting barycentric clamping.
        covered_rad += dphi
        best_zlo = best_tri[12]
        best_zhi = best_tri[13]
        if not best_in_m:
            int_piece = 0.5 * (da + db) * dphi
        elif best_z >= best_zhi:
            int_piece = (best_zhi - cuff_z) * dphi
        elif best_z <= best_zlo:
            int_piece = (best_zlo - cuff_z) * dphi
        else:
            h_half = 0.5 * dphi
            if abs(h_half) < 1e-4:
                h2 = h_half * h_half
                corr = -2.0 * h_half * h2 * (1.0 / 6.0 - h2 * (1.0 / 120.0 - h2 / 5040.0))
            else:
                corr = 2.0 * math.sin(h_half) - dphi
            int_piece = (best_z - cuff_z) * dphi + (best_cc * cm + best_cs * sm) * corr
            lo_int = min(da, db) * dphi
            hi_int = max(da, db) * dphi
            if int_piece < lo_int:
                int_piece = lo_int
            elif int_piece > hi_int:
                int_piece = hi_int
        integral_depth += int_piece

    # Evaluate exact point/narrow-chord envelope candidates (narrow multi-edge chords, merged roots,
    # near-tangent edges, and protruding vertices r_v >= radius - r_in) so razor-thin Zone-3 lobes
    # are always reflected in both nominal extrema and certified [sub_lo, sub_hi]/[sup_lo, sup_hi].
    if narrow_arc_probes:
        seen_probe_keys: Set[Tuple[int, int]] = set()
        for phi_p, ti_p in narrow_arc_probes:
            pkey = (ti_p, int(round(phi_p * 1e13)))
            if pkey in seen_probe_keys:
                continue
            seen_probe_keys.add(pkey)
            up = radius * math.cos(phi_p)
            vp = radius * math.sin(phi_p)
            best_zp = -math.inf
            best_tip = -1
            found_p = False
            for ti_c in eligible_tis:
                if (
                    tri_u_max[ti_c] < up - 1e-12
                    or tri_u_min[ti_c] > up + 1e-12
                    or tri_v_max[ti_c] < vp - 1e-12
                    or tri_v_min[ti_c] > vp + 1e-12
                ):
                    continue
                zc, dc, inc = _eval_tri_z_bary(up, vp, coronal_tris[ti_c])
                if inc or dc <= 1e-14:
                    if (not found_p) or (zc > best_zp):
                        found_p = True
                        best_zp = zc
                        best_tip = ti_c
            if found_p:
                dp_val = best_zp - cuff_z
                if dp_val > max_sub:
                    max_sub = dp_val
                if -dp_val > max_sup:
                    max_sup = -dp_val
                ze_lo, ze_hi, cert_e = _point_env_z_bounds(
                    up,
                    vp,
                    best_tip,
                    best_zp,
                    pos_unc,
                    near_tis,
                    coronal_tris,
                    tri_aabbs,
                    zone1_tis=zone1_tis,
                    uncertain_tis=uncertain_tis,
                )
                de_lo = ze_lo - cuff_z - z_margin_unc
                de_hi = ze_hi - cuff_z + z_margin_unc
                if de_hi > sub_hi:
                    sub_hi = de_hi
                if -de_lo > sup_hi:
                    sup_hi = -de_lo
                if cert_e:
                    if de_lo > sub_lo:
                        sub_lo = de_lo
                    if -de_hi > sup_lo:
                        sup_lo = -de_hi
            elif pos_unc > 0.0:
                rng_p = _tri_z_range_in_disk_2d(up, vp, pos_unc, coronal_tris[ti_p])
                if rng_p is not None:
                    cand_sub_hi = rng_p[1] - cuff_z + z_margin_unc
                    if cand_sub_hi > sub_hi:
                        sub_hi = cand_sub_hi
                    qmx, qmy = rng_p[2]
                    cert_cover_z = -math.inf
                    any_cert_cov = False
                    for ti_c in near_tis:
                        if ti_c in zone1_tis or ti_c in uncertain_tis:
                            continue
                        zc, dc, inc = _eval_tri_z_bary(qmx, qmy, coronal_tris[ti_c])
                        if inc or dc <= 1e-14:
                            if (not any_cert_cov) or (zc > cert_cover_z):
                                any_cert_cov = True
                                cert_cover_z = zc
                    eff_z_lo = cert_cover_z if (any_cert_cov and cert_cover_z > rng_p[0]) else rng_p[0]
                    cand_sup_hi = cuff_z - eff_z_lo + z_margin_unc
                    if cand_sup_hi > sup_hi:
                        sup_hi = cand_sup_hi

    # Propagate uncertain Zone 2 near-tangent triangles (including those below tan_tol excluded from arcs)
    # over the full radial band r_in so overhanging arcs can never vanish into silent false PASS.
    for ti_u, phi_u in uncertain_probes:
        pu = radius * math.cos(phi_u)
        pv = radius * math.sin(phi_u)
        rng_u = _tri_z_range_in_disk_2d(pu, pv, r_in, coronal_tris[ti_u])
        if rng_u is None:
            continue
        cand_sub_hi = rng_u[1] - cuff_z + z_margin_unc
        if cand_sub_hi > sub_hi:
            sub_hi = cand_sub_hi
        # Check whether rng_u's minimizer point q_min is uncovered by any higher certified triangle.
        qmx, qmy = rng_u[2]
        cert_cover_z = -math.inf
        any_cert_cov = False
        for ti_c in near_tis:
            if ti_c in zone1_tis or ti_c in uncertain_tis:
                continue
            zc, dc, inc = _eval_tri_z_bary(qmx, qmy, coronal_tris[ti_c])
            if inc or dc <= 1e-14:
                if (not any_cert_cov) or (zc > cert_cover_z):
                    any_cert_cov = True
                    cert_cover_z = zc
        eff_z_lo = cert_cover_z if (any_cert_cov and cert_cover_z > rng_u[0]) else rng_u[0]
        cand_sup_hi = cuff_z - eff_z_lo + z_margin_unc
        if cand_sup_hi > sup_hi:
            sup_hi = cand_sup_hi

    cov_frac = min(1.0, max(0.0, covered_rad / two_pi))
    cov_lo = min(cov_frac, cov_lo_raw) if pos_unc > 0.0 else cov_frac
    cov_hi = max(cov_frac, cov_hi_raw) if pos_unc > 0.0 else cov_frac
    if covered_rad <= 1e-12:
        return 0.0, _clean_zero(cov_lo), _clean_zero(cov_hi), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    mean_depth = integral_depth / covered_rad
    if mean_depth > max_sub:
        mean_depth = max_sub
    elif mean_depth < -max_sup:
        mean_depth = -max_sup
    return (
        _clean_zero(cov_frac),
        _clean_zero(cov_lo),
        _clean_zero(cov_hi),
        _clean_zero(max_sub),
        _clean_zero(max_sup),
        _clean_zero(mean_depth),
        _clean_zero(sub_lo),
        _clean_zero(sub_hi),
        _clean_zero(sup_lo),
        _clean_zero(sup_hi),
    )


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


def _brent_maximize_1d(
    fn: Any,
    a: float,
    b: float,
    *,
    tol: float = 1e-13,
    max_iter: int = 80,
) -> Tuple[float, float]:
    """Derivative-free Brent 1D maximization on ``[a, b]`` with golden-section fallback (< 1e-13)."""
    inv_phi2 = 0.3819660112501051  # (3 - sqrt(5)) / 2
    x = w = v = a + inv_phi2 * (b - a)
    fx = fw = fv = float(fn(x))
    d = 0.0
    e = 0.0
    for _ in range(max_iter):
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1e-14
        tol2 = 2.0 * tol1
        if abs(x - xm) <= tol2 - 0.5 * (b - a):
            break
        use_golden = True
        if abs(e) > tol1 and math.isfinite(fx) and math.isfinite(fw) and math.isfinite(fv):
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            denom_c2 = (v - x) * (w - x) * (v - w)
            if (r - q) * denom_c2 < 0.0:
                p = (x - v) * q - (x - w) * r
                q2 = 2.0 * (q - r)
                if q2 > 0.0:
                    p = -p
                else:
                    q2 = -q2
                etemp = e
                e = d
                if q2 > 0.0 and abs(p) < abs(0.5 * q2 * etemp) and p > q2 * (a - x) and p < q2 * (b - x):
                    d = p / q2
                    u = x + d
                    if (u - a) < tol2 or (b - u) < tol2:
                        d = tol1 if xm >= x else -tol1
                    use_golden = False
        if use_golden:
            e = (b - x) if x < xm else (a - x)
            d = inv_phi2 * e
        u = x + (d if abs(d) >= tol1 else (tol1 if d >= 0.0 else -tol1))
        if u < a:
            u = a
        elif u > b:
            u = b
        fu = float(fn(u))
        if fu >= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu >= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu >= fv or v == x or v == w:
                v, fv = u, fu
    return x, fx


def _maximize_1d_multi(
    fn: Any,
    lo: float,
    hi: float,
    *,
    n_grid: int = 24,
    extra_pts: Sequence[float] = (),
) -> float:
    """Global 1D maximization on ``[lo, hi]`` via multi-interval sampling + Brent refinement (< 1e-13)."""
    if hi - lo <= 1e-14:
        return max(float(fn(lo)), float(fn(hi)))
    pts: List[float] = [lo + (hi - lo) * (i / float(n_grid)) for i in range(n_grid + 1)]
    for ep in extra_pts:
        if lo < ep < hi:
            pts.append(ep)
    pts.sort()
    dedup_tol = 1e-13 * max(1.0, hi - lo)
    u_pts: List[float] = [pts[0]]
    for p in pts[1:]:
        if p - u_pts[-1] > dedup_tol:
            u_pts.append(p)
    if u_pts[-1] < hi:
        u_pts.append(hi)

    vals = [float(fn(p)) for p in u_pts]
    best = max(vals)
    m = len(u_pts)
    if m < 3:
        return best

    for idx in range(1, m - 1):
        if vals[idx] >= vals[idx - 1] and vals[idx] >= vals[idx + 1] and math.isfinite(vals[idx]):
            _, f_opt = _brent_maximize_1d(fn, u_pts[idx - 1], u_pts[idx + 1])
            if f_opt > best:
                best = f_opt
    if math.isfinite(vals[0]) and vals[0] >= vals[1]:
        _, f_opt = _brent_maximize_1d(fn, u_pts[0], u_pts[1])
        if f_opt > best:
            best = f_opt
    if math.isfinite(vals[-1]) and vals[-1] >= vals[-2]:
        _, f_opt = _brent_maximize_1d(fn, u_pts[-2], u_pts[-1])
        if f_opt > best:
            best = f_opt
    return best


def _point_in_poly3_plane(
    pt: Tuple[float, float, float],
    poly: List[Tuple[float, float, float]],
    nx_u: float,
    ny_u: float,
    nz_u: float,
    tol: float = 1e-9,
) -> bool:
    """Exact SE(3)-invariant 3D point-in-convex-polygon test on a plane with unit normal ``(nx_u, ny_u, nz_u)``."""
    n_p = len(poly)
    if n_p < 3:
        return False
    px, py, pz = pt
    has_edge = False
    for k in range(n_p):
        pa = poly[k]
        pb = poly[(k + 1) % n_p]
        ex = pb[0] - pa[0]
        ey = pb[1] - pa[1]
        ez = pb[2] - pa[2]
        elen = math.hypot(ex, ey, ez)
        if elen <= 1e-15:
            continue
        has_edge = True
        # Inward unit edge normal in the plane of poly: (n_u x e) / |e|.
        ix = ny_u * ez - nz_u * ey
        iy = nz_u * ex - nx_u * ez
        iz = nx_u * ey - ny_u * ex
        s_dist = ((px - pa[0]) * ix + (py - pa[1]) * iy + (pz - pa[2]) * iz) / elen
        if s_dist < -tol:
            return False
    return has_edge


def _point_in_margin_2d(
    u: float,
    v: float,
    platform_radius_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
    inset_tol: float = 0.0,
) -> bool:
    """Exact SE(3)-invariant 2D containment inside the circular cuff or explicit closed margin loop."""
    if margin_uvz is None:
        return math.hypot(u, v) <= platform_radius_mm - inset_tol
    ang_sum = 0.0
    for ia, ib, _slen in margin_segs:
        ua = float(margin_uvz[ia, 0]) - u
        va = float(margin_uvz[ia, 1]) - v
        ub = float(margin_uvz[ib, 0]) - u
        vb = float(margin_uvz[ib, 1]) - v
        if inset_tol > 0.0 and _point_to_seg_dist_2d(0.0, 0.0, ua, va, ub, vb) < inset_tol:
            return False
        ang_sum += math.atan2(ua * vb - va * ub, ua * ub + va * vb)
    return abs(ang_sum) > math.pi


def _ray_margin_2d_intervals(
    pu: float,
    pv: float,
    dx: float,
    dy: float,
    t_max: float,
    platform_radius_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
) -> List[Tuple[float, float]]:
    """Exact intervals ``(ta, tb)`` in ``(0, t_max)`` where ray ``(pu + t*dx, pv + t*dy)``
    lies strictly inside the 2D margin footprint.
    """
    if t_max <= 1e-9:
        return []
    if margin_uvz is None:
        r_eff = platform_radius_mm - min(1e-6, 1e-3 * platform_radius_mm)
        if r_eff <= 0.0:
            return []
        b = pu * dx + pv * dy
        c = pu * pu + pv * pv - r_eff * r_eff
        disc = b * b - c
        if disc <= 0.0:
            return []
        sd = math.sqrt(disc)
        t0 = max(0.0, -b - sd)
        t1 = min(t_max, -b + sd)
        if t1 - t0 <= 1e-9:
            return []
        return [(t0, t1)]

    ts: List[float] = [0.0]
    if math.isfinite(t_max):
        ts.append(t_max)
    for ia, ib, _slen in margin_segs:
        ax = float(margin_uvz[ia, 0])
        ay = float(margin_uvz[ia, 1])
        ex = float(margin_uvz[ib, 0]) - ax
        ey = float(margin_uvz[ib, 1]) - ay
        denom = dx * ey - dy * ex
        if abs(denom) <= 1e-15:
            continue
        rx = ax - pu
        ry = ay - pv
        t_ray = (rx * ey - ry * ex) / denom
        u_seg = (rx * dy - ry * dx) / denom
        if 1e-11 < t_ray < t_max - 1e-11 and -1e-10 <= u_seg <= 1.0 + 1e-10:
            ts.append(t_ray)

    ts.sort()
    uniq_ts: List[float] = [ts[0]]
    for t_val in ts[1:]:
        if t_val - uniq_ts[-1] > 1e-10:
            uniq_ts.append(t_val)

    out: List[Tuple[float, float]] = []
    for k in range(len(uniq_ts) - 1):
        ta = uniq_ts[k]
        tb = uniq_ts[k + 1]
        if tb - ta <= 1e-9:
            continue
        tm = 0.5 * (ta + tb)
        if _point_in_margin_2d(
            pu + tm * dx,
            pv + tm * dy,
            platform_radius_mm,
            margin_uvz,
            margin_segs,
            inset_tol=1e-7,
        ):
            out.append((ta, tb))
    return out


def _build_closed_comp_ray_data(
    u_all: np.ndarray,
    v_all: np.ndarray,
    z_all: np.ndarray,
    f_arr: np.ndarray,
    closed_comp_id: np.ndarray,
    cid: int,
) -> Dict[str, Any]:
    """Precompute local-frame triangle arrays and 2D projections for exact topology & ray queries on one closed component."""
    comp_fids = np.flatnonzero(closed_comp_id == cid)
    cf = f_arr[comp_fids]
    pts = np.column_stack((u_all, v_all, z_all))
    v0 = pts[cf[:, 0]]
    v1 = pts[cf[:, 1]]
    v2 = pts[cf[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    normals = np.cross(e1, e2)
    nlen = np.linalg.norm(normals, axis=1)
    safe_nlen = np.where(nlen > 1e-15, nlen, 1.0)
    n_unit = normals / safe_nlen[:, None]

    det2 = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    valid_2d = np.abs(det2) > 1e-13

    x0 = v0[:, 0].copy()
    y0 = v0[:, 1].copy()
    z0 = v0[:, 2].copy()
    x1 = v1[:, 0].copy()
    y1 = v1[:, 1].copy()
    z1 = v1[:, 2].copy()
    x2 = v2[:, 0].copy()
    y2 = v2[:, 1].copy()
    z2 = v2[:, 2].copy()
    flip = det2 < 0.0
    if np.any(flip):
        x1_f, y1_f, z1_f = x1[flip].copy(), y1[flip].copy(), z1[flip].copy()
        x1[flip], y1[flip], z1[flip] = x2[flip], y2[flip], z2[flip]
        x2[flip], y2[flip], z2[flip] = x1_f, y1_f, z1_f
    du1 = x1 - x0
    dv1 = y1 - y0
    dz1 = z1 - z0
    du2 = x2 - x0
    dv2 = y2 - y0
    dz2 = z2 - z0
    abs_det2 = np.abs(det2)
    safe_det2 = np.where(valid_2d, abs_det2, 1.0)
    gu = np.where(valid_2d, (dz1 * dv2 - dz2 * dv1) / safe_det2, 0.0)
    gv = np.where(valid_2d, (du1 * dz2 - du2 * dz1) / safe_det2, 0.0)
    z_lo = np.minimum(np.minimum(z0, z1), z2)
    z_hi = np.maximum(np.maximum(z0, z1), z2)
    u_min = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    u_max = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    v_min = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    v_max = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    return {
        "fids": comp_fids,
        "cf": cf,
        "pts": pts,
        "v0": v0,
        "v1": v1,
        "v2": v2,
        "e1": e1,
        "e2": e2,
        "n_unit": n_unit,
        "valid_2d": valid_2d,
        "x0": x0,
        "y0": y0,
        "z0": z0,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "gu": gu,
        "gv": gv,
        "z_lo": z_lo,
        "z_hi": z_hi,
        "u_min": u_min,
        "u_max": u_max,
        "v_min": v_min,
        "v_max": v_max,
    }


def _ray_horiz_first_hit_comp_detail(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    comp_data: Dict[str, Any],
    ignore_fids: Set[int],
) -> Tuple[float, int, float]:
    """First positive intersection ``(t, hit_local_idx, d_dot_n)`` with ``t > 1e-7`` along horizontal ray."""
    mask = (comp_data["z_lo"] <= oz + 1e-9) & (comp_data["z_hi"] >= oz - 1e-9)
    cand = np.flatnonzero(mask)
    if len(cand) == 0:
        return math.inf, -1, 0.0

    fids_c = comp_data["fids"][cand]
    if ignore_fids:
        keep = np.array([int(f) not in ignore_fids for f in fids_c.tolist()], dtype=bool)
        cand = cand[keep]
        if len(cand) == 0:
            return math.inf, -1, 0.0

    v0 = comp_data["v0"][cand]
    e1 = comp_data["e1"][cand]
    e2 = comp_data["e2"][cand]
    d_vec = np.array([dx, dy, 0.0], dtype=np.float64)
    orig = np.array([ox, oy, oz], dtype=np.float64)

    pvec = np.cross(d_vec[None, :], e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    non_par = np.abs(det) > 1e-14
    if not np.any(non_par):
        return math.inf, -1, 0.0

    cand_np = cand[non_par]
    v0 = v0[non_par]
    e1 = e1[non_par]
    e2 = e2[non_par]
    pvec = pvec[non_par]
    inv_det = 1.0 / det[non_par]

    tvec = orig[None, :] - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = (qvec @ d_vec) * inv_det
    t = np.einsum("ij,ij->i", e2, qvec) * inv_det

    hit = (t > 1e-7) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
    if not np.any(hit):
        return math.inf, -1, 0.0
    t_hits = t[hit]
    c_hits = cand_np[hit]
    idx_best = int(np.argmin(t_hits))
    hit_li = int(c_hits[idx_best])
    nu = comp_data["n_unit"][hit_li]
    d_dot_n = float(dx * nu[0] + dy * nu[1])
    return float(t_hits[idx_best]), hit_li, d_dot_n


def _ray_horiz_first_hit_comp(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    comp_data: Dict[str, Any],
    ignore_fids: Set[int],
) -> float:
    """First positive intersection ``t > 1e-7`` of horizontal ray ``(ox + t*dx, oy + t*dy, oz)`` with closed component."""
    t_hit, _hit_li, _dot = _ray_horiz_first_hit_comp_detail(ox, oy, oz, dx, dy, comp_data, ignore_fids)
    return t_hit


def _ray_up_first_hits_comp(
    qx: float,
    qy: float,
    qz: float,
    comp_data: Dict[str, Any],
) -> Tuple[bool, float, List[int]]:
    """Cast watertight vertical ray ``(qx, qy, qz + s)`` (``s > 1e-9``) against one closed component.

    Uses inclusive ``_CLIP_TOL_MM`` 2D CCW edge tests so rays never leak through shared triangle seams.
    """
    mask = (
        comp_data["valid_2d"]
        & (comp_data["u_min"] <= qx + 1e-9)
        & (comp_data["u_max"] >= qx - 1e-9)
        & (comp_data["v_min"] <= qy + 1e-9)
        & (comp_data["v_max"] >= qy - 1e-9)
        & (comp_data["z_hi"] >= qz + 1e-9)
    )
    cand = np.flatnonzero(mask)
    if len(cand) == 0:
        return False, math.inf, []

    x0_a = comp_data["x0"]
    y0_a = comp_data["y0"]
    z0_a = comp_data["z0"]
    x1_a = comp_data["x1"]
    y1_a = comp_data["y1"]
    x2_a = comp_data["x2"]
    y2_a = comp_data["y2"]
    gu_a = comp_data["gu"]
    gv_a = comp_data["gv"]
    zlo_a = comp_data["z_lo"]
    zhi_a = comp_data["z_hi"]

    hits: List[Tuple[float, int]] = []
    for li in cand.tolist():
        x0, y0 = float(x0_a[li]), float(y0_a[li])
        x1, y1 = float(x1_a[li]), float(y1_a[li])
        x2, y2 = float(x2_a[li]), float(y2_a[li])
        if not _point_in_ccw_tri_2d(qx, qy, x0, y0, x1, y1, x2, y2):
            continue
        zh = _clamp_z(
            float(z0_a[li]) + float(gu_a[li]) * (qx - x0) + float(gv_a[li]) * (qy - y0),
            float(zlo_a[li]),
            float(zhi_a[li]),
        )
        s = zh - qz
        if s > 1e-9:
            hits.append((s, li))

    if not hits:
        return False, math.inf, []
    s_min = min(h[0] for h in hits)
    near_ids = [li for s, li in hits if s <= s_min + 1e-7]
    return True, s_min, near_ids


def _poly2_area(poly: List[Tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        acc += ax * by - ay * bx
    return 0.5 * abs(acc)


def _clip_poly2_halfspace_lin(
    poly: List[Tuple[float, float]],
    a: float,
    b: float,
    c: float,
    tol: float = -1e-13,
) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman clip of 2D convex polygon against ``a*x + b*y + c >= tol``."""
    n = len(poly)
    if n < 3:
        return []
    out: List[Tuple[float, float]] = []
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        fa = a * ax + b * ay + c
        fb = a * bx + b * by + c
        in_a = fa >= tol
        in_b = fb >= tol
        if in_a and in_b:
            out.append((bx, by))
        elif in_a and not in_b:
            denom = fa - fb
            if abs(denom) > 1e-18:
                t = max(0.0, min(1.0, fa / denom))
                out.append((ax + t * (bx - ax), ay + t * (by - ay)))
        elif (not in_a) and in_b:
            denom = fa - fb
            if abs(denom) > 1e-18:
                t = max(0.0, min(1.0, fa / denom))
                out.append((ax + t * (bx - ax), ay + t * (by - ay)))
            out.append((bx, by))
    return out


def _clip_poly2_to_ccw_tri(
    poly: List[Tuple[float, float]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> List[Tuple[float, float]]:
    cur = poly
    for ax, ay, bx, by in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            return []
        nx_in = -ey / elen
        ny_in = ex / elen
        cur = _clip_poly2_halfspace_lin(cur, nx_in, ny_in, -(ax * nx_in + ay * ny_in))
        if len(cur) < 3:
            return []
    return cur


def _point_in_ccw_poly2(
    px: float,
    py: float,
    poly: List[Tuple[float, float]],
    tol: float = 0.0,
) -> bool:
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            continue
        s_dist = ((px - ax) * (-ey) + (py - ay) * ex) / elen
        if s_dist < -tol:
            return False
    return True


def _seg2_intersects_strict_margin(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    r_m_max: float,
    platform_radius_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
) -> bool:
    """Exact SE(3)-invariant test whether 2D segment ``(a -> b)`` enters strict interior of ``margin_2d``."""
    if margin_uvz is None:
        r_strict = platform_radius_mm - min(1e-7, 1e-4 * platform_radius_mm)
        if r_strict <= 0.0:
            return False
        return _point_to_seg_dist_2d(0.0, 0.0, ax, ay, bx, by) < r_strict

    inset = min(1e-7, 1e-4 * r_m_max)
    if _point_in_margin_2d(ax, ay, platform_radius_mm, margin_uvz, margin_segs, inset_tol=inset):
        return True
    if _point_in_margin_2d(bx, by, platform_radius_mm, margin_uvz, margin_segs, inset_tol=inset):
        return True
    dx = bx - ax
    dy = by - ay
    if dx * dx + dy * dy <= 1e-24:
        return False
    ts: List[float] = [0.0, 1.0]
    for ia, ib, _slen in margin_segs:
        mx = float(margin_uvz[ia, 0])
        my = float(margin_uvz[ia, 1])
        ex = float(margin_uvz[ib, 0]) - mx
        ey = float(margin_uvz[ib, 1]) - my
        denom = dx * ey - dy * ex
        if abs(denom) <= 1e-15:
            continue
        rx = mx - ax
        ry = my - ay
        t_s = (rx * ey - ry * ex) / denom
        u_m = (rx * dy - ry * dx) / denom
        if 1e-11 < t_s < 1.0 - 1e-11 and -1e-10 <= u_m <= 1.0 + 1e-10:
            ts.append(t_s)
    ts.sort()
    for k in range(len(ts) - 1):
        if ts[k + 1] - ts[k] <= 1e-11:
            continue
        tm = 0.5 * (ts[k] + ts[k + 1])
        if _point_in_margin_2d(
            ax + tm * dx,
            ay + tm * dy,
            platform_radius_mm,
            margin_uvz,
            margin_segs,
            inset_tol=inset,
        ):
            return True
    return False


def _seg3_intersects_strict_coronal_prism(
    pa: Tuple[float, float, float],
    pb: Tuple[float, float, float],
    r_m_max: float,
    platform_radius_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
) -> bool:
    """Return True iff 3D segment ``pa -> pb`` enters strict coronal prism ``int(margin_2d) x [-1e-9, +inf)``."""
    z_eps = -1e-9
    za, zb = pa[2], pb[2]
    if za < z_eps and zb < z_eps:
        return False
    ax, ay = pa[0], pa[1]
    bx, by = pb[0], pb[1]
    if za < z_eps:
        t = (z_eps - za) / (zb - za)
        ax = ax + t * (bx - ax)
        ay = ay + t * (by - ay)
    elif zb < z_eps:
        t = (z_eps - za) / (zb - za)
        bx = ax + t * (bx - ax)
        by = ay + t * (by - ay)
    return _seg2_intersects_strict_margin(ax, ay, bx, by, r_m_max, platform_radius_mm, margin_uvz, margin_segs)


def _poly2_intersects_strict_margin(
    poly: List[Tuple[float, float]],
    r_m_max: float,
    platform_radius_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
) -> bool:
    """Exact SE(3)-invariant test whether CCW convex 2D polygon ``poly`` intersects strict interior of ``margin_2d``."""
    n = len(poly)
    if n < 3 or _poly2_area(poly) <= 1e-13:
        return False
    if margin_uvz is None:
        r_strict = platform_radius_mm - min(1e-7, 1e-4 * platform_radius_mm)
        if r_strict <= 0.0:
            return False
        if _point_in_ccw_poly2(0.0, 0.0, poly, tol=1e-12):
            return True
        for i in range(n):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n]
            if _point_to_seg_dist_2d(0.0, 0.0, ax, ay, bx, by) < r_strict:
                return True
        return False

    inset = min(1e-7, 1e-4 * r_m_max)
    inv_n = 1.0 / float(n)
    cx = sum(pt[0] for pt in poly) * inv_n
    cy = sum(pt[1] for pt in poly) * inv_n
    if _point_in_margin_2d(cx, cy, platform_radius_mm, margin_uvz, margin_segs, inset_tol=inset):
        return True
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if _seg2_intersects_strict_margin(ax, ay, bx, by, r_m_max, platform_radius_mm, margin_uvz, margin_segs):
            return True
    for ia, _ib, _slen in margin_segs:
        mx = float(margin_uvz[ia, 0])
        my = float(margin_uvz[ia, 1])
        if _point_in_ccw_poly2(mx, my, poly, tol=-inset):
            return True
    return False


def _face_visible_from_above_in_prism(
    li: int,
    comp_data: Dict[str, Any],
    up_lids: List[int],
    r_m_max: float,
    platform_radius_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
) -> bool:
    """Exact 2D convex polygon visibility check from ``z = +inf`` inside ``int(margin_2d) x (1e-9, +inf)``.

    Because closed component ``comp_data`` is verified non-self-intersecting, any overlapping upward-facing
    triangle ``lj`` has strictly constant height sign ``z_j - z_i`` over ``int(T_i cap T_j)``, making
    sequential convex triangle subtraction exact and 100% triangulation-independent.
    """
    x0_a = comp_data["x0"]
    y0_a = comp_data["y0"]
    z0_a = comp_data["z0"]
    x1_a = comp_data["x1"]
    y1_a = comp_data["y1"]
    x2_a = comp_data["x2"]
    y2_a = comp_data["y2"]
    gu_a = comp_data["gu"]
    gv_a = comp_data["gv"]
    zlo_a = comp_data["z_lo"]
    zhi_a = comp_data["z_hi"]
    umin_a = comp_data["u_min"]
    umax_a = comp_data["u_max"]
    vmin_a = comp_data["v_min"]
    vmax_a = comp_data["v_max"]

    z_hi_i = float(zhi_a[li])
    if z_hi_i < -1e-9:
        return False
    ix0, iy0, iz0 = float(x0_a[li]), float(y0_a[li]), float(z0_a[li])
    ix1, iy1 = float(x1_a[li]), float(y1_a[li])
    ix2, iy2 = float(x2_a[li]), float(y2_a[li])
    igu, igv = float(gu_a[li]), float(gv_a[li])
    z_lo_i = float(zlo_a[li])

    poly_f: List[Tuple[float, float]] = [(ix0, iy0), (ix1, iy1), (ix2, iy2)]
    if z_lo_i < -1e-9:
        # Clip to z_i(u, v) >= -1e-9
        poly_f = _clip_poly2_halfspace_lin(poly_f, igu, igv, iz0 - igu * ix0 - igv * iy0 + 1e-9)
        if _poly2_area(poly_f) <= 1e-13:
            return False

    # Restrict to local bounding box [-box_r, box_r]^2 containing margin_2d.
    box_r = r_m_max + 1e-6
    for la, lb, lc in ((1.0, 0.0, box_r), (-1.0, 0.0, box_r), (0.0, 1.0, box_r), (0.0, -1.0, box_r)):
        poly_f = _clip_poly2_halfspace_lin(poly_f, la, lb, lc)
        if len(poly_f) < 3:
            return False

    if not _poly2_intersects_strict_margin(poly_f, r_m_max, platform_radius_mm, margin_uvz, margin_segs):
        return False

    pf_umin = min(p[0] for p in poly_f)
    pf_umax = max(p[0] for p in poly_f)
    pf_vmin = min(p[1] for p in poly_f)
    pf_vmax = max(p[1] for p in poly_f)

    rem_polys: List[List[Tuple[float, float]]] = [poly_f]
    for lj in up_lids:
        if lj == li:
            continue
        if float(zhi_a[lj]) <= z_lo_i - 1e-9:
            continue
        if (
            float(umax_a[lj]) < pf_umin - 1e-9
            or float(umin_a[lj]) > pf_umax + 1e-9
            or float(vmax_a[lj]) < pf_vmin - 1e-9
            or float(vmin_a[lj]) > pf_vmax + 1e-9
        ):
            continue
        jx0, jy0, jz0 = float(x0_a[lj]), float(y0_a[lj]), float(z0_a[lj])
        jx1, jy1 = float(x1_a[lj]), float(y1_a[lj])
        jx2, jy2 = float(x2_a[lj]), float(y2_a[lj])
        ov = _clip_poly2_to_ccw_tri(poly_f, jx0, jy0, jx1, jy1, jx2, jy2)
        if _poly2_area(ov) <= 1e-13:
            continue
        inv_ov = 1.0 / float(len(ov))
        uc = sum(p[0] for p in ov) * inv_ov
        vc = sum(p[1] for p in ov) * inv_ov
        zi_c = _clamp_z(iz0 + igu * (uc - ix0) + igv * (vc - iy0), z_lo_i, z_hi_i)
        zj_c = _clamp_z(
            jz0 + float(gu_a[lj]) * (uc - jx0) + float(gv_a[lj]) * (vc - jy0),
            float(zlo_a[lj]),
            float(zhi_a[lj]),
        )
        if zj_c <= zi_c + 1e-12:
            continue

        # Subtract CCW triangle lj from every remaining convex fragment.
        j_umin = min(jx0, jx1, jx2)
        j_umax = max(jx0, jx1, jx2)
        j_vmin = min(jy0, jy1, jy2)
        j_vmax = max(jy0, jy1, jy2)
        next_polys: List[List[Tuple[float, float]]] = []
        for poly in rem_polys:
            if (
                max(p[0] for p in poly) < j_umin - 1e-9
                or min(p[0] for p in poly) > j_umax + 1e-9
                or max(p[1] for p in poly) < j_vmin - 1e-9
                or min(p[1] for p in poly) > j_vmax + 1e-9
            ):
                next_polys.append(poly)
                continue
            cur = poly
            for ax, ay, bx, by in ((jx0, jy0, jx1, jy1), (jx1, jy1, jx2, jy2), (jx2, jy2, jx0, jy0)):
                ex, ey = bx - ax, by - ay
                elen = math.hypot(ex, ey)
                if elen <= 1e-15:
                    cur = []
                    break
                nx_in = -ey / elen
                ny_in = ex / elen
                c_in = -(ax * nx_in + ay * ny_in)
                out_part = _clip_poly2_halfspace_lin(cur, -nx_in, -ny_in, -c_in)
                if _poly2_intersects_strict_margin(
                    out_part, r_m_max, platform_radius_mm, margin_uvz, margin_segs
                ):
                    next_polys.append(out_part)
                cur = _clip_poly2_halfspace_lin(cur, nx_in, ny_in, c_in)
                if _poly2_area(cur) <= 1e-13:
                    break
        rem_polys = next_polys
        if not rem_polys:
            return False

    return len(rem_polys) > 0


def _point_reaches_oral_lumen_or_roots(
    qx: float,
    qy: float,
    qz: float,
    comp_data: Dict[str, Any],
    platform_radius_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
    uf_roots: List[int],
    oral_roots: Set[int],
    max_bounces: int = 8,
) -> Tuple[bool, List[int]]:
    """Return ``(reaches_oral, hit_roots)`` for free-space point ``Q`` inside ``margin_2d``.

    Verifies exterior parity (every near-tied upward hit has ``nz <= 1e-9`` so solid-interior points
    are rejected fail-closed) and succeeds whenever ``Q`` sees ``+inf`` directly or reaches any
    already-classified oral surface component via interior free-space climbs inside ``margin_2d``.
    """
    cur_x, cur_y, cur_z = qx, qy, qz
    n_unit = comp_data["n_unit"]
    fids = comp_data["fids"]
    touched_roots: List[int] = []
    for step_idx in range(max_bounces + 1):
        has_hit, s_min, near_ids = _ray_up_first_hits_comp(cur_x, cur_y, cur_z, comp_data)
        if not has_hit:
            return True, touched_roots
        if s_min <= 1e-7:
            return False, touched_roots
        # Exterior parity check: entering solid from exterior free space requires nz <= 1e-9 on ALL near-tied hits.
        if any(float(n_unit[li, 2]) > 1e-9 for li in near_ids):
            return False, touched_roots
        for li in near_ids:
            rt_hit = uf_roots[li]
            if step_idx == 0:
                touched_roots.append(rt_hit)
            if rt_hit in oral_roots:
                return True, touched_roots
        sum_nx = 0.0
        sum_ny = 0.0
        ignore_fids: Set[int] = set()
        for li in near_ids:
            nzh = float(n_unit[li, 2])
            if abs(nzh) >= _SULCUS_WALL_MAX_ABS_NZ or nzh >= 0.0:
                return False, touched_roots
            sum_nx += float(n_unit[li, 0])
            sum_ny += float(n_unit[li, 1])
            ignore_fids.add(int(fids[li]))
        nh_len = math.hypot(sum_nx, sum_ny)
        if nh_len <= 1e-12:
            return False, touched_roots
        dx = sum_nx / nh_len
        dy = sum_ny / nh_len
        hx, hy, hz = cur_x, cur_y, cur_z + s_min
        t_hit = _ray_horiz_first_hit_comp(hx, hy, hz, dx, dy, comp_data, ignore_fids)
        ivs = _ray_margin_2d_intervals(hx, hy, dx, dy, t_hit, platform_radius_mm, margin_uvz, margin_segs)
        if not ivs:
            return False, touched_roots
        ta, tb = ivs[0]
        t_mid = 0.5 * (ta + tb)
        if t_mid <= 1e-7:
            return False, touched_roots
        cur_x = hx + t_mid * dx
        cur_y = hy + t_mid * dy
        cur_z = hz
    return False, touched_roots


def _classify_closed_comp_oral_faces(
    comp_data: Dict[str, Any],
    r_m_max: float,
    z_m_max: float,
    platform_radius_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
) -> Set[int]:
    """Triangulation-independent, SE(3)-invariant oral-lumen face classifier for one watertight closed component.

    Applied uniformly to ALL candidate closed lateral faces (``nz_u < 0``, ``nz_u == 0``, and ``nz_u > 0``):
    1. Partitions faces into manifold surface-adjacent components across undirected mesh edges intersecting the
       strict coronal prism ``P+ = int(margin_2d) x (1e-9, +inf)`` (100% invariant to diagonal swaps / subdivision).
    2. Marks every surface component with any upward-facing face unobstructed from ``z = +inf`` inside ``P+``
       using exact 2D convex polygon subtraction (zero heuristic sampling).
    3. Bridges any remaining disconnected surface components across free space ``P+ cap Ext(C)`` (e.g., bulging
       sulci that temporarily exit ``margin_2d``) using watertight exterior-parity-verified horizontal/vertical
       rays and propagates ``oral`` reachability via BFS.
    Uncut closed cast undersides (including stepped vertical risers and undercut undersides sealed under an
    intact coronal roof) stay strictly disconnected from ``oral`` and return empty/excluded.
    """
    fids = comp_data["fids"]
    cf = comp_data["cf"]
    pts = comp_data["pts"]
    n_unit = comp_data["n_unit"]
    valid_2d = comp_data["valid_2d"]
    z_lo_a = comp_data["z_lo"]
    z_hi_a = comp_data["z_hi"]
    u_min_a = comp_data["u_min"]
    u_max_a = comp_data["u_max"]
    v_min_a = comp_data["v_min"]
    v_max_a = comp_data["v_max"]
    n_cf = int(len(fids))
    if n_cf == 0:
        return set()

    # Step 1: Surface-manifold adjacency over undirected edges intersecting strict coronal prism P+.
    parent = list(range(n_cf))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    edge_owner: Dict[Tuple[int, int], int] = {}
    pad = r_m_max + 1e-6
    for li in range(n_cf):
        va, vb, vc = int(cf[li, 0]), int(cf[li, 1]), int(cf[li, 2])
        for u_v, w_v in ((va, vb), (vb, vc), (vc, va)):
            ek = (u_v, w_v) if u_v < w_v else (w_v, u_v)
            prev = edge_owner.get(ek)
            if prev is None:
                edge_owner[ek] = li
            else:
                pa_arr = pts[u_v]
                pb_arr = pts[w_v]
                if (
                    max(float(pa_arr[2]), float(pb_arr[2])) >= -1e-9
                    and min(float(pa_arr[0]), float(pb_arr[0])) <= pad
                    and max(float(pa_arr[0]), float(pb_arr[0])) >= -pad
                    and min(float(pa_arr[1]), float(pb_arr[1])) <= pad
                    and max(float(pa_arr[1]), float(pb_arr[1])) >= -pad
                ):
                    if _seg3_intersects_strict_coronal_prism(
                        (float(pa_arr[0]), float(pa_arr[1]), float(pa_arr[2])),
                        (float(pb_arr[0]), float(pb_arr[1]), float(pb_arr[2])),
                        r_m_max,
                        platform_radius_mm,
                        margin_uvz,
                        margin_segs,
                    ):
                        _union(prev, li)

    uf_roots = [_find(li) for li in range(n_cf)]
    comp_members: Dict[int, List[int]] = {}
    for li, rt in enumerate(uf_roots):
        comp_members.setdefault(rt, []).append(li)

    # Step 2: Exact 2D convex polygon visibility from z = +inf inside P+ for upward-facing faces.
    up_mask = (
        valid_2d
        & (n_unit[:, 2] > 1e-9)
        & (z_hi_a >= -1e-9)
        & (u_min_a <= pad)
        & (u_max_a >= -pad)
        & (v_min_a <= pad)
        & (v_max_a >= -pad)
    )
    up_lids = np.flatnonzero(up_mask).tolist()

    up_by_root: Dict[int, List[int]] = {}
    for li in up_lids:
        up_by_root.setdefault(uf_roots[li], []).append(li)

    oral_roots: Set[int] = set()
    for rt, r_up_lids in up_by_root.items():
        # Highest faces first -> topmost coronal oral roof returns True in O(1) with 0 occluders!
        r_up_lids.sort(key=lambda idx_l: float(z_hi_a[idx_l]), reverse=True)
        for li in r_up_lids:
            if _face_visible_from_above_in_prism(
                li, comp_data, up_lids, r_m_max, platform_radius_mm, margin_uvz, margin_segs
            ):
                oral_roots.add(rt)
                break

    # Step 3: Watertight exterior-verified free-space bridges for any remaining components with candidate lateral faces.
    lat_mask = (
        (np.abs(n_unit[:, 2]) < _SULCUS_WALL_MAX_ABS_NZ)
        & (u_min_a <= pad)
        & (u_max_a >= -pad)
        & (v_min_a <= pad)
        & (v_max_a >= -pad)
        & (z_hi_a >= -1e-9)
        & (z_lo_a <= z_m_max + 1e-9)
    )
    unclassified_by_root: Dict[int, List[int]] = {}
    for li in np.flatnonzero(lat_mask).tolist():
        rt = uf_roots[li]
        if rt not in oral_roots:
            unclassified_by_root.setdefault(rt, []).append(li)

    if unclassified_by_root:
        bridge_adj: Dict[int, Set[int]] = {}
        v0_a = comp_data["v0"]
        v1_a = comp_data["v1"]
        v2_a = comp_data["v2"]

        def _add_bridge(ra: int, rb: int) -> None:
            if ra != rb:
                bridge_adj.setdefault(ra, set()).add(rb)
                bridge_adj.setdefault(rb, set()).add(ra)

        for rt, lat_lids in unclassified_by_root.items():
            if rt in oral_roots:
                continue
            found_oral = False
            for li in lat_lids:
                if found_oral:
                    break
                p0 = (float(v0_a[li, 0]), float(v0_a[li, 1]), float(v0_a[li, 2]))
                p1 = (float(v1_a[li, 0]), float(v1_a[li, 1]), float(v1_a[li, 2]))
                p2 = (float(v2_a[li, 0]), float(v2_a[li, 1]), float(v2_a[li, 2]))
                poly = _clip_poly3_halfspace([p0, p1, p2], lambda pt: pt[2])
                if not poly:
                    continue
                poly = _clip_poly3_halfspace(poly, lambda pt: z_m_max - pt[2])
                if not poly:
                    continue

                nx_u = float(n_unit[li, 0])
                ny_u = float(n_unit[li, 1])
                nz_u = float(n_unit[li, 2])
                nh_len = math.hypot(nx_u, ny_u)
                if nh_len <= 1e-12:
                    continue
                dx = nx_u / nh_len
                dy = ny_u / nh_len

                in_pts: List[Tuple[float, float, float]] = []
                n_p = len(poly)
                for k in range(n_p):
                    pa = poly[k]
                    pb = poly[(k + 1) % n_p]
                    if math.hypot(pa[0], pa[1]) <= r_m_max + 1e-9:
                        in_pts.append(pa)
                    q_cl = _closest_point_to_origin_on_seg3(pa, pb)
                    if math.hypot(q_cl[0], q_cl[1]) <= r_m_max + 1e-9:
                        in_pts.append(q_cl)
                    for rt_c in _segment_circle_roots(pa[0], pa[1], pb[0], pb[1], r_m_max):
                        in_pts.append(
                            (
                                pa[0] + rt_c * (pb[0] - pa[0]),
                                pa[1] + rt_c * (pb[1] - pa[1]),
                                pa[2] + rt_c * (pb[2] - pa[2]),
                            )
                        )
                for z_ax in _collect_axial_origin_zs(poly, p0, nx_u, ny_u, nz_u, 1.0):
                    in_pts.append((0.0, 0.0, z_ax))
                if not in_pts:
                    continue

                inv_m = 1.0 / float(len(in_pts))
                p_mid = (
                    sum(pt[0] for pt in in_pts) * inv_m,
                    sum(pt[1] for pt in in_pts) * inv_m,
                    sum(pt[2] for pt in in_pts) * inv_m,
                )
                p_closest = min(in_pts, key=lambda pt: pt[0] * pt[0] + pt[1] * pt[1])
                p_hi = max(in_pts, key=lambda pt: pt[2])

                def _blend_in(pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
                    return (
                        0.99 * pt[0] + 0.01 * p_mid[0],
                        0.99 * pt[1] + 0.01 * p_mid[1],
                        0.99 * pt[2] + 0.01 * p_mid[2],
                    )

                probes: List[Tuple[float, float, float]] = [p_mid, _blend_in(p_hi), _blend_in(p_closest)]
                ignore_self: Set[int] = {int(fids[li])}
                for pr in probes:
                    if found_oral:
                        break
                    t_hit_h, hit_li_h, hit_dot_h = _ray_horiz_first_hit_comp_detail(
                        pr[0], pr[1], pr[2], dx, dy, comp_data, ignore_self
                    )
                    ivs = _ray_margin_2d_intervals(
                        pr[0], pr[1], dx, dy, t_hit_h, platform_radius_mm, margin_uvz, margin_segs
                    )
                    if not ivs:
                        continue
                    # Horizontal bridge across free space inside margin_2d when ray reaches front side of hit_li_h.
                    if hit_li_h >= 0 and math.isfinite(t_hit_h) and hit_dot_h <= 1e-9:
                        last_ta, last_tb = ivs[-1]
                        if abs(last_tb - t_hit_h) <= 1e-7:
                            tm_h = 0.5 * (last_ta + last_tb)
                            h_hit, _s_h, near_h = _ray_up_first_hits_comp(
                                pr[0] + tm_h * dx, pr[1] + tm_h * dy, pr[2], comp_data
                            )
                            if (not h_hit) or all(float(n_unit[nj, 2]) <= 1e-9 for nj in near_h):
                                rt_h = uf_roots[hit_li_h]
                                _add_bridge(rt, rt_h)
                                if rt_h in oral_roots:
                                    oral_roots.add(rt)
                                    found_oral = True
                                    break

                    for ta, tb in ivs:
                        if found_oral:
                            break
                        span = tb - ta
                        eps_end = min(1e-6, 0.05 * span)
                        lo_t = ta + eps_end
                        hi_t = tb - eps_end
                        if hi_t < lo_t:
                            lo_t = hi_t = 0.5 * (ta + tb)
                        for frac in (0.5, 0.2, 0.8, 0.05, 0.95):
                            tq = lo_t + frac * (hi_t - lo_t)
                            qx = pr[0] + tq * dx
                            qy = pr[1] + tq * dy
                            reaches, hit_rts = _point_reaches_oral_lumen_or_roots(
                                qx,
                                qy,
                                pr[2],
                                comp_data,
                                platform_radius_mm,
                                margin_uvz,
                                margin_segs,
                                uf_roots,
                                oral_roots,
                            )
                            for hr in hit_rts:
                                _add_bridge(rt, hr)
                            if reaches:
                                oral_roots.add(rt)
                                found_oral = True
                                break

        # Propagate oral reachability transitively across all discovered free-space bridges.
        queue = list(oral_roots)
        while queue:
            cur_rt = queue.pop()
            for nb_rt in bridge_adj.get(cur_rt, ()):
                if nb_rt not in oral_roots:
                    oral_roots.add(nb_rt)
                    queue.append(nb_rt)

    return {int(fids[li]) for li in range(n_cf) if uf_roots[li] in oral_roots}


def _evaluate_soft_tissue_blanching(
    u_all: np.ndarray,
    v_all: np.ndarray,
    z_all: np.ndarray,
    f_arr: np.ndarray,
    is_closed_face: np.ndarray,
    closed_comp_id: np.ndarray,
    platform_radius_mm: float,
    gingival_cuff_height_mm: float,
    margin_uvz: Optional[np.ndarray],
    margin_segs: List[Tuple[int, int, float]],
) -> float:
    """Exact continuous radial soft-tissue blanching / overcompression of transmucosal sulcus wall triangles.

    Evaluates exact continuous radial intrusion ``r_emerg(z, theta) - r`` for every lateral gingival
    sulcus/mucosal wall triangle (``|n . w_hat| < 0.85``) clipped into the emergence height envelope
    ``0 <= z <= z_margin(theta)``, including strictly interior axial ``(0, 0)`` tissue obstructions,
    direct 1D maximization along every sub-roof clipped boundary segment ``q0 -> q1``, and direct 1D
    maximization along every exact in-triangle roof intersection curve ``z_T(lam) == z_m(lam)``.
    On watertight closed components, ALL candidate lateral faces (``nz_u < 0``, ``nz_u == 0``, and
    ``nz_u > 0``) are classified uniformly via triangulation-independent coronal-prism surface adjacency,
    exact 2D polygon visibility from ``+inf``, and exterior-verified free-space bridges so uncut cast
    undersides (including vertical stepped risers and undercut undersides) report ``0.0`` across all poses
    while constricted collars, eccentric sulci, tilted implants, and off-axis lobes report exact blanching.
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
    sectors: List[Tuple[float, float, float, float, float, float, float, float, float, float]] = []
    if margin_uvz is not None:
        for ia, ib, _slen in margin_segs:
            ua, va, za = float(margin_uvz[ia, 0]), float(margin_uvz[ia, 1]), float(margin_uvz[ia, 2])
            ub, vb, zb = float(margin_uvz[ib, 0]), float(margin_uvz[ib, 1]), float(margin_uvz[ib, 2])
            w_cross = ua * vb - va * ub
            if abs(w_cross) <= 1e-14:
                continue
            sgn = 1.0 if w_cross > 0.0 else -1.0
            r_sec_max = max(math.hypot(ua, va), math.hypot(ub, vb))
            sectors.append((ua, va, za, ub, vb, zb, ub - ua, vb - va, sgn, r_sec_max))

    comp_oral_cache: Dict[int, Set[int]] = {}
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
        for ua, va, za, ub, vb, zb, eu, ev, _sgn, _r_sec_max in sectors:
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

        # Exact Sutherland-Hodgman clip of triangle against vertical emergence band 0 <= z <= z_m_max.
        poly = _clip_poly3_halfspace([p0, p1, p2], lambda pt: pt[2])
        if not poly:
            continue
        poly = _clip_poly3_halfspace(poly, lambda pt: z_m_max - pt[2])
        if not poly:
            continue

        if bool(is_closed_face[fi]):
            cid = int(closed_comp_id[fi])
            oral_fids = comp_oral_cache.get(cid)
            if oral_fids is None:
                comp_data = _build_closed_comp_ray_data(u_all, v_all, z_all, f_arr, closed_comp_id, cid)
                oral_fids = _classify_closed_comp_oral_faces(
                    comp_data,
                    r_m_max,
                    z_m_max,
                    platform_radius_mm,
                    margin_uvz,
                    margin_segs,
                )
                comp_oral_cache[cid] = oral_fids
            if fi not in oral_fids:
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
                    for ua, va, za, ub, vb, zb, _eu, _ev, _sgn, _r_sec_max in sectors:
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

        d_plane = nx_u * p0[0] + ny_u * p0[1] + nz_u * p0[2]

        # Explicit closed margin polyline: clip wall polygon against each angular sector wedge cleanly.
        for ua, va, za, ub, vb, zb, eu, ev, sgn, r_sec_max in sectors:
            poly_k = _clip_poly3_halfspace(poly, lambda pt, _ua=ua, _va=va, _s=sgn: _s * (_ua * pt[1] - _va * pt[0]))
            if not poly_k:
                continue
            poly_k = _clip_poly3_halfspace(poly_k, lambda pt, _ub=ub, _vb=vb, _s=sgn: _s * (pt[0] * _vb - pt[1] * _ub))
            if not poly_k:
                continue

            dz_m = zb - za
            r_emerg_upper = max(platform_radius_mm, r_sec_max)
            e2_sec = eu * eu + ev * ev
            lam_rmin = -(ua * eu + va * ev) / e2_sec if e2_sec > 1e-24 else -1.0

            def _sector_margin_lam_rz(pt: Tuple[float, float, float]) -> Optional[Tuple[float, float, float]]:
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
                return lam_c, r_m, za + lam_c * dz_m

            def _blanch_val_pt(pt: Tuple[float, float, float]) -> float:
                if pt[2] < -1e-11:
                    return -math.inf
                lrz = _sector_margin_lam_rz(pt)
                if lrz is None:
                    return -math.inf
                _lam, r_m, z_m = lrz
                if z_m <= 1e-12 or pt[2] > z_m + 1e-10:
                    return -math.inf
                frac = min(1.0, max(0.0, pt[2] / z_m))
                r_emerg = platform_radius_mm + frac * (r_m - platform_radius_mm)
                return r_emerg - math.hypot(pt[0], pt[1])

            def _eval_blanch_pt(pt: Tuple[float, float, float]) -> None:
                nonlocal max_blanch
                bl = _blanch_val_pt(pt)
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

            # 1. Maximize B(u, v) directly along every sub-roof clipped boundary sub-segment q0 -> q1
            #    and collect exact roof-crossing parameters lam in [0, 1].
            roof_lams: List[float] = []
            n_pk = len(poly_k)
            for k in range(n_pk):
                pa = poly_k[k]
                pb = poly_k[(k + 1) % n_pk]
                lrza = _sector_margin_lam_rz(pa)
                if lrza is not None and pa[2] <= lrza[2] + 1e-10:
                    _eval_blanch_pt(pa)
                    if abs(pa[2] - lrza[2]) <= 1e-9:
                        roof_lams.append(lrza[0])

                raw_rts = _roof_roots_on_seg(pa, pb)
                inner_rts = [rt for rt in raw_rts if 1e-11 < rt < 1.0 - 1e-11]
                ts = [0.0] + inner_rts + [1.0]
                for rt in raw_rts:
                    rp = (
                        pa[0] + rt * (pb[0] - pa[0]),
                        pa[1] + rt * (pb[1] - pa[1]),
                        pa[2] + rt * (pb[2] - pa[2]),
                    )
                    lrz_rp = _sector_margin_lam_rz(rp)
                    if lrz_rp is not None:
                        roof_lams.append(lrz_rp[0])
                        _eval_blanch_pt(rp)

                for idx_s in range(len(ts) - 1):
                    t_s0, t_s1 = ts[idx_s], ts[idx_s + 1]
                    if t_s1 - t_s0 <= 1e-12:
                        continue
                    q0 = (
                        pa[0] + t_s0 * (pb[0] - pa[0]),
                        pa[1] + t_s0 * (pb[1] - pa[1]),
                        pa[2] + t_s0 * (pb[2] - pa[2]),
                    )
                    q1 = (
                        pa[0] + t_s1 * (pb[0] - pa[0]),
                        pa[1] + t_s1 * (pb[1] - pa[1]),
                        pa[2] + t_s1 * (pb[2] - pa[2]),
                    )
                    q_mid = (0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1]), 0.5 * (q0[2] + q1[2]))
                    lrz_mid = _sector_margin_lam_rz(q_mid)
                    if lrz_mid is None or q_mid[2] > lrz_mid[2] + 1e-10:
                        continue
                    _eval_blanch_pt(q0)
                    _eval_blanch_pt(q1)
                    qc_seg = _closest_point_to_origin_on_seg3(q0, q1)
                    _eval_blanch_pt(qc_seg)

                    r_min_seg = math.hypot(qc_seg[0], qc_seg[1])
                    if r_emerg_upper - r_min_seg <= max_blanch + 1e-12:
                        continue

                    dq_u = q1[0] - q0[0]
                    dq_v = q1[1] - q0[1]
                    dq_z = q1[2] - q0[2]
                    extra_s: List[float] = []
                    len2_q = dq_u * dq_u + dq_v * dq_v
                    if len2_q > 1e-24:
                        s_cl = -(q0[0] * dq_u + q0[1] * dq_v) / len2_q
                        if 0.0 < s_cl < 1.0:
                            extra_s.append(s_cl)
                            len_q = math.sqrt(len2_q)
                            if 1e-12 < r_min_seg < 0.1 * len_q:
                                d_s = r_min_seg / len_q
                                if s_cl - d_s > 0.0:
                                    extra_s.append(s_cl - d_s)
                                if s_cl + d_s < 1.0:
                                    extra_s.append(s_cl + d_s)
                    if 0.0 < lam_rmin < 1.0:
                        mu_r = ua + lam_rmin * eu
                        mv_r = va + lam_rmin * ev
                        den_s = dq_u * mv_r - dq_v * mu_r
                        if abs(den_s) > 1e-18:
                            s_lm = -(q0[0] * mv_r - q0[1] * mu_r) / den_s
                            if 0.0 < s_lm < 1.0:
                                extra_s.append(s_lm)

                    def _b_on_seg(
                        s_val: float,
                        _q0: Tuple[float, float, float] = q0,
                        _du: float = dq_u,
                        _dv: float = dq_v,
                        _dz: float = dq_z,
                    ) -> float:
                        return _blanch_val_pt(
                            (_q0[0] + s_val * _du, _q0[1] + s_val * _dv, _q0[2] + s_val * _dz)
                        )

                    b_seg_opt = _maximize_1d_multi(_b_on_seg, 0.0, 1.0, n_grid=24, extra_pts=extra_s)
                    if b_seg_opt > max_blanch:
                        max_blanch = b_seg_opt

            # 2. Maximize B_roof(lam) = (1 - alpha_r(lam)) * r_m(lam) directly along the exact
            #    in-triangle roof curve z_T(lam) == z_m(lam) inside poly_k (< 1e-13).
            if n_pk >= 3 and roof_lams:
                if abs(nz_u) > 1e-12 and abs(dz_m) > 1e-12:
                    z_orig = d_plane / nz_u
                    lam_orig = (z_orig - za) / dz_m
                    if 0.0 <= lam_orig <= 1.0 and _point_in_poly3_plane(
                        (0.0, 0.0, z_orig), poly_k, nx_u, ny_u, nz_u, tol=1e-9
                    ):
                        roof_lams.append(lam_orig)
                den_pole = nx_u * eu + ny_u * ev
                if abs(den_pole) > 1e-15:
                    lam_pole = -(nx_u * ua + ny_u * va) / den_pole
                    if 0.0 < lam_pole < 1.0:
                        roof_lams.append(lam_pole)

                roof_lams.sort()
                u_lams: List[float] = [roof_lams[0]]
                for lv in roof_lams[1:]:
                    if lv - u_lams[-1] > 1e-12:
                        u_lams.append(lv)

                for li in range(len(u_lams) - 1):
                    la = u_lams[li]
                    lb = u_lams[li + 1]
                    if lb - la <= 1e-12:
                        continue
                    lm = 0.5 * (la + lb)
                    mu_m = ua + lm * eu
                    mv_m = va + lm * ev
                    zm_m = za + lm * dz_m
                    if zm_m <= 1e-12:
                        continue
                    den_m = nx_u * mu_m + ny_u * mv_m
                    if abs(den_m) <= 1e-15:
                        continue
                    alpha_m = (d_plane - nz_u * zm_m) / den_m
                    if alpha_m < -1e-11:
                        continue
                    am_c = 0.0 if alpha_m < 0.0 else alpha_m
                    if not _point_in_poly3_plane(
                        (am_c * mu_m, am_c * mv_m, zm_m), poly_k, nx_u, ny_u, nz_u, tol=1e-9
                    ):
                        continue

                    r_m_ab = max(
                        math.hypot(ua + la * eu, va + la * ev),
                        math.hypot(ua + lb * eu, va + lb * ev),
                    )
                    if r_m_ab <= max_blanch + 1e-12:
                        continue

                    def _b_on_roof(lam_val: float) -> float:
                        mu = ua + lam_val * eu
                        mv = va + lam_val * ev
                        zm = za + lam_val * dz_m
                        if zm <= 1e-12:
                            return -math.inf
                        den = nx_u * mu + ny_u * mv
                        if abs(den) <= 1e-15:
                            return -math.inf
                        alpha_r = (d_plane - nz_u * zm) / den
                        if alpha_r < -1e-11:
                            return -math.inf
                        ac = 0.0 if alpha_r < 0.0 else alpha_r
                        if not _point_in_poly3_plane(
                            (ac * mu, ac * mv, zm), poly_k, nx_u, ny_u, nz_u, tol=1e-9
                        ):
                            return -math.inf
                        return (1.0 - ac) * math.hypot(mu, mv)

                    extra_l = (lam_rmin,) if (la < lam_rmin < lb) else ()
                    b_roof_opt = _maximize_1d_multi(_b_on_roof, la, lb, n_grid=24, extra_pts=extra_l)
                    if b_roof_opt > max_blanch:
                        max_blanch = b_roof_opt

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

    v_w, f_w, is_closed_face, closed_comp_id = _weld_and_validate_gingival_mesh(
        gingival_vertices_lps, gingival_faces
    )

    plat: Tuple[float, float, float] = spec_dict["platform_center_lps"]  # type: ignore[assignment]
    w_hat: Tuple[float, float, float] = _safe_unit_vec3(
        spec_dict["axis_apical_to_coronal_lps"],  # type: ignore[arg-type]
        "axis_apical_to_coronal_lps",
    )
    p_rad = float(spec_dict["platform_radius_mm"])  # type: ignore[arg-type]
    cuff_h = float(spec_dict["gingival_cuff_height_mm"])  # type: ignore[arg-type]
    chim_h = float(spec_dict["chimney_height_mm"])  # type: ignore[arg-type]
    idx_geom = str(spec_dict["indexing_geometry"])
    idx_clr_raw = spec_dict["indexing_radial_clearance_mm"]
    idx_clr: Optional[float] = None if idx_clr_raw is None else float(idx_clr_raw)  # type: ignore[arg-type]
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

    _p2, _f2, flare_lo_deg, flare_hi_deg, margin_uvz, margin_segs = _margin_curve_metrics_local(
        plat, w_hat, p_rad, cuff_h, m_curve
    )
    if margin_uvz is None:
        r_bound = p_rad
    else:
        r_bound = max(p_rad, float(np.max(np.hypot(margin_uvz[:, 0], margin_uvz[:, 1]))))

    coord_scale = max(
        _SE3_COND_SCALE_FLOOR_MM,
        float(np.max(np.abs(v_w))),
        max(abs(c) for c in plat),
    )
    if m_curve:
        coord_scale = max(coord_scale, max(max(abs(c) for c in pt) for pt in m_curve))
    pos_unc = _SE3_COND_ULP_FACTOR * coord_scale

    coronal_tris, tri_outer_edges = _prepare_coronal_surface_triangles(
        u_all,
        v_all,
        z_all,
        f_w,
        is_closed_face,
        r_bound,
        pos_unc=pos_unc,
        v_world=v_w,
        plat=plat,
        u_hat=u_hat,
        v_hat=v_hat,
        w_arr=w_arr,
    )

    if margin_uvz is None:
        cov_frac, cov_lo, cov_hi, max_sub, max_sup, mean_depth, sub_lo, sub_hi, sup_lo, sup_hi = (
            _evaluate_circular_cuff_margin_elevation(
                p_rad,
                cuff_h,
                coronal_tris,
                pos_unc=pos_unc,
                tri_outer_edges=tri_outer_edges,
            )
        )
    else:
        cov_frac, cov_lo, cov_hi, max_sub, max_sup, mean_depth, sub_lo, sub_hi, sup_lo, sup_hi = (
            _evaluate_polyline_margin_elevation(
                margin_uvz,
                margin_segs,
                coronal_tris,
                margin_perim,
                pos_unc=pos_unc,
                tri_outer_edges=tri_outer_edges,
                margin_world=m_curve,
                plat=plat,
                u_hat=u_hat,
                v_hat=v_hat,
                w_arr=w_arr,
            )
        )

    cov_thr = 1.0 - _COVERAGE_COMPLETE_TOL
    if cov_lo < cov_thr <= cov_hi:
        raise CustomAbutmentError("margin_coverage: ILL_CONDITIONED_COVERAGE_THRESHOLD_COMPARISON")

    if cov_frac < cov_thr:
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
            failure_reasons=_coverage_unknown_reasons(idx_geom, idx_clr),
        )

    # Fail closed explicitly whenever steep-wall or near-platform flare conditioning error makes an active threshold comparison indeterminate.
    thr_sub = float(th_dict["max_subgingival_cement_depth_mm"])  # type: ignore[arg-type]
    thr_sup = float(th_dict["max_supragingival_margin_exposure_mm"])  # type: ignore[arg-type]
    thr_flare = float(th_dict["max_emergence_flare_angle_deg"])  # type: ignore[arg-type]
    tol_sub = _boundary_tol(thr_sub)
    tol_sup = _boundary_tol(thr_sup)
    tol_flare = _boundary_tol(thr_flare)
    if (sub_hi - sub_lo) > 2.0 * tol_sub and sub_lo <= thr_sub + tol_sub < sub_hi:
        raise CustomAbutmentError("margin_elevation: ILL_CONDITIONED_SUBGINGIVAL_THRESHOLD_COMPARISON")
    if is_esthetic_zone and (sup_hi - sup_lo) > 2.0 * tol_sup and sup_lo <= thr_sup + tol_sup < sup_hi:
        raise CustomAbutmentError("margin_elevation: ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON")
    if (flare_hi_deg - flare_lo_deg) > 2.0 * tol_flare and flare_lo_deg <= thr_flare + tol_flare < flare_hi_deg:
        raise CustomAbutmentError("emergence_flare: ILL_CONDITIONED_FLARE_THRESHOLD_COMPARISON")

    max_blanch = _evaluate_soft_tissue_blanching(
        u_all, v_all, z_all, f_w, is_closed_face, closed_comp_id, p_rad, cuff_h, margin_uvz, margin_segs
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
