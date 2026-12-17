"""V2-157 (BSP-M3-07): Panoramic / Cross-Sectional CPR Arch-Curve Curvature Caustic
Fold-Over & Oblique Ridge-Width Projection Distortion QC in ``CBCT_LPS`` (mm).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Computes exact discrete Menger / circumcircle curvature ``kappa_i`` and minimum
  caustic fold-over radius ``R_min = 1 / max(kappa_i)`` along the occlusal-projected
  arch spline (with C1-continuous inscribed tangent-fillet capping for acute corners
  ``alpha >= 90 deg`` so sharp hairpins monotonically approach ``R -> 0``) and checks
  non-local CPR slab ribbon clearance (``dist <= 2 * half_slab_width_mm`` for arc-length
  separation ``>= pi * half_slab_width_mm``) so neither local nor opposing-limb CPR
  slices can self-intersect/fold over (``R_min <= half_slab_width_mm`` or
  ``R_min / half_slab_width_mm < min_caustic_safety_ratio``).
- Note: ``slice_thickness_mm`` on ``CprArchCurveSpec`` is validated as a positive
  finite scalar and preserved as informational reconstruction metadata (not gated by
  any hardcoded clinical threshold).
- Detects 2D segment-to-segment self-intersection and 180-degree fold-back kinks,
  turning kink angles, out-of-plane vertical waviness relative to the least-squares
  axial plane orthogonal to ``superior_axis_lps``, segment length sampling uniformity,
  and insufficient total arch length.
- Computes exact oblique cross-section cut angle ``theta`` (via 3D ``atan2``), ridge
  width exaggeration ``(1 / cos(theta) - 1) * 100%``, and true cosine-corrected
  buccolingual ridge width ``measured_buccolingual_width_mm * cos(theta)``.
- Zero hardcoded clinical/vendor defaults: every tolerance MUST be supplied explicitly.
- 100% ``SE(3) 1000 mm`` invariant (< 1e-11), site-permutation invariant, scaled-norm
  safe on ``1e200`` and subnormal ``1e-320`` vectors.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` (0 duplicated
  regexes, 0 ``re`` imports, module-load bound against monkeypatching).
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import fractions as _fractions_mod
from fractions import Fraction
import math
import sys
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

import ivn.phi_f06_guard as _phi_guard_mod
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "CprDistortionQCError",
    "CPR_DISTORTION_FAILURE_REASONS",
    "CPR_DISTORTION_FAILURE_REASON_SET",
    "CprArchCurveSpec",
    "CprSliceSiteCheckSpec",
    "CprDistortionThresholds",
    "CprSliceSiteResult",
    "CprDistortionQC",
    "evaluate_cpr_distortion_qc",
]

# Module-load bindings so post-import monkeypatching cannot bypass guards or math.
_ORIG_VALIDATE_CLEAN_IDENTIFIER = validate_clean_identifier
_ORIG_VALIDATE_CLEAN_IDENTIFIER_IMPL = getattr(_phi_guard_mod, "_validate_clean_identifier_impl")
_ORIG_PHI_FOLD_DIACRITICS = getattr(_phi_guard_mod, "_fold_diacritics_ascii")
_ORIG_PHI_FORBIDDEN_UNICODE = getattr(_phi_guard_mod, "_has_forbidden_unicode")
_ORIG_PHI_NON_LATIN = getattr(_phi_guard_mod, "_has_non_latin_script_letter")
_ORIG_PHI_PHONE_MATCH = getattr(_phi_guard_mod, "_has_phone_match")
_ORIG_VALIDATE_CLEAN_NESTED_PAYLOAD = validate_clean_nested_payload
_ORIG_VALIDATE_STRICT_DATACLASS_DICT = validate_strict_dataclass_dict
_ORIG_VALIDATE_CLOSED_FAILURE_REASONS = validate_closed_failure_reasons
_ORIG_DICOM_GEOMETRY_ALLOWLIST_OBJ = DICOM_GEOMETRY_ALLOWLIST_KEYS
_ORIG_DICOM_GEOMETRY_ALLOWLIST: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)
_ORIG_UNICODE_NORMALIZE = unicodedata.normalize
_ORIG_FRACTION = Fraction
_ORIG_MATH_ISFINITE = math.isfinite
_ORIG_MATH_HYPOT = math.hypot
_ORIG_MATH_ATAN2 = math.atan2
_ORIG_MATH_DEGREES = math.degrees
_ORIG_MATH_COS = math.cos
_ORIG_MATH_PI = float(math.pi)

CPR_DISTORTION_FAILURE_REASONS: Tuple[str, ...] = (
    "ARCH_CURVE_SELF_INTERSECTS",
    "CAUSTIC_SLICE_FOLDOVER_RISK",
    "ARCH_KINK_ANGLE_EXCEEDED",
    "ARCH_OUT_OF_PLANE_WAVINESS_EXCEEDED",
    "SLICE_OBLIQUITY_EXCEEDED",
    "RIDGE_WIDTH_EXAGGERATION_EXCEEDED",
    "SEGMENT_SAMPLING_NONUNIFORM",
    "ARCH_LENGTH_INSUFFICIENT",
)
CPR_DISTORTION_FAILURE_REASON_SET: FrozenSet[str] = frozenset(CPR_DISTORTION_FAILURE_REASONS)

_MAX_CONTROL_POINTS = 1024
_MAX_SITE_CHECKS = 512
_DEGENERATE_SEG_EPS = 1e-12
_COLLINEAR_CROSS_EPS = 1e-12
_COLLINEAR_MAX_EPS = 1e-6
_COLLINEAR_SCALE_NUM = 1e-11
_COLLINEAR_LEN_FLOOR = 1e-6
_FOLDBACK_DOT_LIMIT = -1.0 + 1e-12
_ACUTE_BLEND_DOT_HI = 0.1
_HAIRPIN_BISECTOR_DOT_MIN = 1e-6
_INTERSECT_PARAM_EPS = 1e-12
_NEAR_PARALLEL_EXACT_EPS = 1e-6
_HIGH_ASPECT_RATIO_EXACT = 1e3
_TIE_REL_EPS = 1e-9
_THETA_TIE_EPS = 1e-12
_COS_SINGULAR_EPS = 1e-12

# Scale-aware ULP boundary tolerance absorbing float64 SE(3) 1000 mm roundoff.
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-11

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


class CprDistortionQCError(ValueError):
    """Fail-closed zero-echo domain error for CPR curvature & obliquity distortion QC."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _btol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _norm_id_key(identifier: str) -> str:
    """Canonical NFC+NFKC duplicate key rejecting visually/canonically equivalent IDs."""
    return _ORIG_UNICODE_NORMALIZE("NFKC", _ORIG_UNICODE_NORMALIZE("NFC", identifier))


def _guard_id(value: object, field_name: str) -> str:
    try:
        cleaned = _ORIG_VALIDATE_CLEAN_IDENTIFIER(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise CprDistortionQCError(str(exc)) from None
    if cleaned in _ORIG_DICOM_GEOMETRY_ALLOWLIST:
        raise CprDistortionQCError(f"{field_name}: PHI_MARKER_DETECTED")
    return cleaned


def _coerce_finite_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise CprDistortionQCError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_SCALAR_TYPES:
        raise CprDistortionQCError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise CprDistortionQCError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not _ORIG_MATH_ISFINITE(out):
        raise CprDistortionQCError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(out)


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not _ORIG_MATH_ISFINITE(value):
        raise CprDistortionQCError(f"{label}: INVALID_FLOAT_FIELD")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise CprDistortionQCError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise CprDistortionQCError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(value: object, label: str) -> Tuple[float, float, float]:
    """Accept exact tuple, list, or 1D non-bool ndarray of length 3 -> plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise CprDistortionQCError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]"),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise CprDistortionQCError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]"),  # type: ignore[index]
        )
    raise CprDistortionQCError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise CprDistortionQCError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]"),
        _require_exact_float(value[1], f"{label}[1]"),
        _require_exact_float(value[2], f"{label}[2]"),
    )


def _coerce_control_points(value: object, label: str) -> Tuple[Tuple[float, float, float], ...]:
    """Accept exact tuple, list, or 2D (N, 3) non-bool ndarray of >= 3 finite 3D points."""
    vtype = type(value)
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise CprDistortionQCError(f"{label}: CONTROL_POINTS_ARRAY_INVALID")
        n_pts = int(arr.shape[0])  # type: ignore[union-attr]
        if n_pts < 3 or n_pts > _MAX_CONTROL_POINTS:
            raise CprDistortionQCError(f"{label}: CONTROL_POINTS_COUNT_INVALID")
        pts = tuple(
            (
                _coerce_finite_float(arr[i, 0], f"{label}[{i}][0]"),  # type: ignore[index]
                _coerce_finite_float(arr[i, 1], f"{label}[{i}][1]"),  # type: ignore[index]
                _coerce_finite_float(arr[i, 2], f"{label}[{i}][2]"),  # type: ignore[index]
            )
            for i in range(n_pts)
        )
        return pts
    if vtype is tuple or vtype is list:
        n_pts = len(value)  # type: ignore[arg-type]
        if n_pts < 3 or n_pts > _MAX_CONTROL_POINTS:
            raise CprDistortionQCError(f"{label}: CONTROL_POINTS_COUNT_INVALID")
        return tuple(
            _coerce_vec3(value[i], f"{label}[{i}]")  # type: ignore[index]
            for i in range(n_pts)
        )
    raise CprDistortionQCError(f"{label}: CONTROL_POINTS_CONTAINER_INVALID")


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-guarded 3D unit vector normalization safe on 1e200 and subnormal 1e-320 inputs."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ORIG_MATH_ISFINITE(scale) or scale == 0.0:
        raise CprDistortionQCError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = _ORIG_MATH_HYPOT(sx, sy, sz)
    if not _ORIG_MATH_ISFINITE(norm) or norm == 0.0:
        raise CprDistortionQCError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (_ORIG_MATH_ISFINITE(ux) and _ORIG_MATH_ISFINITE(uy) and _ORIG_MATH_ISFINITE(uz)):
        raise CprDistortionQCError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _orthonormal_occlusal_basis(
    u_sup: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Construct right-handed orthonormal basis (e1, e2) spanning the plane orthogonal to u_sup."""
    ax, ay, az = abs(u_sup[0]), abs(u_sup[1]), abs(u_sup[2])
    if ax <= ay and ax <= az:
        ref = (1.0, 0.0, 0.0)
    elif ay <= az:
        ref = (0.0, 1.0, 0.0)
    else:
        ref = (0.0, 0.0, 1.0)
    e1 = _ORIG_SAFE_UNIT3(_cross3(ref, u_sup), "occlusal_basis_e1")
    e2 = _ORIG_SAFE_UNIT3(_cross3(u_sup, e1), "occlusal_basis_e2")
    return (e1, e2)


def _segments_intersect_2d_exact(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
) -> bool:
    """Exact rational (fractions.Fraction) closed 2D segment intersection predicate."""
    frac = _ORIG_FRACTION
    ax, ay = frac(a[0]), frac(a[1])
    bx, by = frac(b[0]), frac(b[1])
    cx, cy = frac(c[0]), frac(c[1])
    dx, dy = frac(d[0]), frac(d[1])

    def _orient(px: Fraction, py: Fraction, qx: Fraction, qy: Fraction, rx: Fraction, ry: Fraction) -> int:
        val = (qx - px) * (ry - py) - (qy - py) * (rx - px)
        if val > 0:
            return 1
        if val < 0:
            return -1
        return 0

    def _on_seg(px: Fraction, py: Fraction, qx: Fraction, qy: Fraction, rx: Fraction, ry: Fraction) -> bool:
        return min(px, rx) <= qx <= max(px, rx) and min(py, ry) <= qy <= max(py, ry)

    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)

    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and _on_seg(ax, ay, cx, cy, bx, by):
        return True
    if o2 == 0 and _on_seg(ax, ay, dx, dy, bx, by):
        return True
    if o3 == 0 and _on_seg(cx, cy, ax, ay, dx, dy):
        return True
    if o4 == 0 and _on_seg(cx, cy, bx, by, dx, dy):
        return True
    return False


def _segments_intersect_2d(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
) -> bool:
    """Exact O(2)-invariant closed 2D segment intersection test (crossings, touches, overlaps)."""
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    l1 = _ORIG_MATH_HYPOT(rx, ry)
    l2 = _ORIG_MATH_HYPOT(sx, sy)
    if (
        not (_ORIG_MATH_ISFINITE(l1) and _ORIG_MATH_ISFINITE(l2))
        or l1 <= _DEGENERATE_SEG_EPS
        or l2 <= _DEGENERATE_SEG_EPS
    ):
        raise CprDistortionQCError("control_points_lps: DEGENERATE_OCCLUSAL_SEGMENT")

    # Fast O(2)-invariant midpoint bounding-circle rejection.
    mx1, my1 = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    mx2, my2 = 0.5 * (c[0] + d[0]), 0.5 * (c[1] + d[1])
    sum_half = 0.5 * (l1 + l2)
    if _ORIG_MATH_HYPOT(mx2 - mx1, my2 - my1) > sum_half + _TIE_REL_EPS * max(1.0, sum_half):
        return False

    # High aspect ratio fallback to exact Fraction arithmetic avoids catastrophic cancellation.
    min_len = min(l1, l2)
    max_len = max(l1, l2)
    if max_len > _HIGH_ASPECT_RATIO_EXACT * min_len:
        return _ORIG_SEGMENTS_INTERSECT_EXACT(a, b, c, d)

    u1x, u1y = rx / l1, ry / l1
    u2x, u2y = sx / l2, sy / l2
    denom_unit = u1x * u2y - u1y * u2x
    qx, qy = c[0] - a[0], c[1] - a[1]

    if abs(denom_unit) > _INTERSECT_PARAM_EPS:
        if abs(denom_unit) < _NEAR_PARALLEL_EXACT_EPS:
            return _ORIG_SEGMENTS_INTERSECT_EXACT(a, b, c, d)
        t = ((qx / l1) * u2y - (qy / l1) * u2x) / denom_unit
        u = ((qx / l2) * u1y - (qy / l2) * u1x) / denom_unit
        return (
            -_INTERSECT_PARAM_EPS <= t <= 1.0 + _INTERSECT_PARAM_EPS
            and -_INTERSECT_PARAM_EPS <= u <= 1.0 + _INTERSECT_PARAM_EPS
        )

    if _ORIG_SEGMENTS_INTERSECT_EXACT(a, b, c, d):
        return True

    # Parallel segments: check perpendicular distance from c to line a->b.
    perp = abs(qx * u1y - qy * u1x)
    if perp > _INTERSECT_PARAM_EPS * max(1.0, max_len):
        return False

    # Collinear: check 1D interval overlap along unit direction of a->b.
    t_c = (qx * u1x + qy * u1y) / l1
    t_d = ((d[0] - a[0]) * u1x + (d[1] - a[1]) * u1y) / l1
    lo = min(t_c, t_d)
    hi = max(t_c, t_d)
    return max(lo, 0.0) <= min(hi, 1.0) + _INTERSECT_PARAM_EPS


def _point_to_subseg_dist_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    dx: float,
    dy: float,
    ux: float,
    uy: float,
    slen: float,
    t_lo: float,
    t_hi: float,
) -> float:
    """Scale-safe 2D Euclidean distance from point (px, py) to sub-segment t in [t_lo, t_hi]."""
    t_raw = ((px - ax) * ux + (py - ay) * uy) / slen
    t_c = t_lo if t_raw <= t_lo else (t_hi if t_raw >= t_hi else t_raw)
    return _ORIG_MATH_HYPOT(px - (ax + t_c * dx), py - (ay + t_c * dy))


def _nonlocal_slab_foldover(
    q2d: List[Tuple[float, float]],
    seg_vecs: List[Tuple[float, float]],
    seg_lens: List[float],
    seg_units: List[Tuple[float, float]],
    half_w: float,
) -> bool:
    """Detect non-local CPR slab ribbon overlap (clearance <= 2*half_w for arc separation >= pi*half_w)."""
    n_segs = len(seg_lens)
    if n_segs < 2:
        return False
    arc_thresh = _ORIG_MATH_PI * half_w
    slab_diam = 2.0 * half_w
    if not (_ORIG_MATH_ISFINITE(arc_thresh) and _ORIG_MATH_ISFINITE(slab_diam)):
        return False
    limit = slab_diam + _ORIG_BTOL(slab_diam)
    if not _ORIG_MATH_ISFINITE(limit):
        return False

    cum_s: List[float] = [0.0]
    acc = 0.0
    for sl in seg_lens:
        acc += sl
        cum_s.append(acc)
    if acc < arc_thresh:
        return False

    mids: List[Tuple[float, float]] = [
        (0.5 * (q2d[k][0] + q2d[k + 1][0]), 0.5 * (q2d[k][1] + q2d[k + 1][1]))
        for k in range(n_segs)
    ]

    for i in range(n_segs - 1):
        a = q2d[i]
        b = q2d[i + 1]
        dix, diy = seg_vecs[i]
        uix, uiy = seg_units[i]
        li = seg_lens[i]
        s_i = cum_s[i]
        s_i1 = cum_s[i + 1]
        m1x, m1y = mids[i]

        for j in range(i + 1, n_segs):
            s_j = cum_s[j]
            s_j1 = cum_s[j + 1]
            if s_j1 - s_i < arc_thresh:
                continue

            lj = seg_lens[j]
            m2x, m2y = mids[j]
            max_reach = 0.5 * (li + lj) + limit
            if _ORIG_MATH_HYPOT(m2x - m1x, m2y - m1y) > max_reach + _TIE_REL_EPS * max(1.0, max_reach):
                continue

            c = q2d[j]
            d = q2d[j + 1]
            djx, djy = seg_vecs[j]
            ujx, ujy = seg_units[j]

            if s_j - s_i1 >= arc_thresh:
                if j >= i + 2 and _ORIG_SEGMENTS_INTERSECT(a, b, c, d):
                    return True
                d_min = min(
                    _ORIG_POINT_TO_SUBSEG_DIST(a[0], a[1], c[0], c[1], djx, djy, ujx, ujy, lj, 0.0, 1.0),
                    _ORIG_POINT_TO_SUBSEG_DIST(b[0], b[1], c[0], c[1], djx, djy, ujx, ujy, lj, 0.0, 1.0),
                    _ORIG_POINT_TO_SUBSEG_DIST(c[0], c[1], a[0], a[1], dix, diy, uix, uiy, li, 0.0, 1.0),
                    _ORIG_POINT_TO_SUBSEG_DIST(d[0], d[1], a[0], a[1], dix, diy, uix, uiy, li, 0.0, 1.0),
                )
                if d_min <= limit:
                    return True
                continue

            req_d = arc_thresh - (s_j - s_i)
            v_lo_0 = max(0.0, req_d / lj)
            if v_lo_0 <= 1.0:
                if _ORIG_POINT_TO_SUBSEG_DIST(a[0], a[1], c[0], c[1], djx, djy, ujx, ujy, lj, v_lo_0, 1.0) <= limit:
                    return True
            v_lo_1 = max(0.0, (req_d + li) / lj)
            if v_lo_1 <= 1.0:
                if _ORIG_POINT_TO_SUBSEG_DIST(b[0], b[1], c[0], c[1], djx, djy, ujx, ujy, lj, v_lo_1, 1.0) <= limit:
                    return True
            u_hi_0 = min(1.0, -req_d / li)
            if u_hi_0 >= 0.0:
                if _ORIG_POINT_TO_SUBSEG_DIST(c[0], c[1], a[0], a[1], dix, diy, uix, uiy, li, 0.0, u_hi_0) <= limit:
                    return True
            u_hi_1 = min(1.0, (lj - req_d) / li)
            if u_hi_1 >= 0.0:
                if _ORIG_POINT_TO_SUBSEG_DIST(d[0], d[1], a[0], a[1], dix, diy, uix, uiy, li, 0.0, u_hi_1) <= limit:
                    return True
            u_lo = max(0.0, -req_d / li)
            u_hi = min(1.0, (lj - req_d) / li)
            if u_lo <= u_hi:
                v_lo = max(0.0, min(1.0, (req_d + u_lo * li) / lj))
                v_hi = max(0.0, min(1.0, (req_d + u_hi * li) / lj))
                e0x = (c[0] + v_lo * djx) - (a[0] + u_lo * dix)
                e0y = (c[1] + v_lo * djy) - (a[1] + u_lo * diy)
                e1x = (c[0] + v_hi * djx) - (a[0] + u_hi * dix)
                e1y = (c[1] + v_hi * djy) - (a[1] + u_hi * diy)
                edx = e1x - e0x
                edy = e1y - e0y
                ed_len = _ORIG_MATH_HYPOT(edx, edy)
                if ed_len <= _DEGENERATE_SEG_EPS:
                    d_diag = _ORIG_MATH_HYPOT(e0x, e0y)
                else:
                    d_diag = _ORIG_POINT_TO_SUBSEG_DIST(
                        0.0, 0.0, e0x, e0y, edx, edy, edx / ed_len, edy / ed_len, ed_len, 0.0, 1.0
                    )
                if d_diag <= limit:
                    return True
    return False


def _validate_curve_geometry_inputs(
    pts: Tuple[Tuple[float, float, float], ...],
    u_sup: Tuple[float, float, float],
) -> None:
    """Validate finite relative differences and strictly positive 2D occlusal segment lengths."""
    e1, e2 = _ORIG_ORTHONORMAL_BASIS(u_sup)
    p0 = pts[0]
    prev_q: Optional[Tuple[float, float]] = None
    for idx, p in enumerate(pts):
        dx, dy, dz = p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]
        if not (_ORIG_MATH_ISFINITE(dx) and _ORIG_MATH_ISFINITE(dy) and _ORIG_MATH_ISFINITE(dz)):
            raise CprDistortionQCError("control_points_lps: RELATIVE_COORDINATE_OVERFLOW")
        qx = dx * e1[0] + dy * e1[1] + dz * e1[2]
        qy = dx * e2[0] + dy * e2[1] + dz * e2[2]
        if not (_ORIG_MATH_ISFINITE(qx) and _ORIG_MATH_ISFINITE(qy)):
            raise CprDistortionQCError("control_points_lps: NON_FINITE_PROJECTION")
        if idx > 0:
            prev_p = pts[idx - 1]
            d3 = _ORIG_MATH_HYPOT(p[0] - prev_p[0], p[1] - prev_p[1], p[2] - prev_p[2])
            if not _ORIG_MATH_ISFINITE(d3) or d3 <= _DEGENERATE_SEG_EPS:
                raise CprDistortionQCError("control_points_lps: DUPLICATE_CONSECUTIVE_POINT")
            assert prev_q is not None
            d2 = _ORIG_MATH_HYPOT(qx - prev_q[0], qy - prev_q[1])
            if not _ORIG_MATH_ISFINITE(d2) or d2 <= _DEGENERATE_SEG_EPS:
                raise CprDistortionQCError("control_points_lps: DEGENERATE_OCCLUSAL_SEGMENT")
        prev_q = (qx, qy)


@dataclass(frozen=True)
class CprArchCurveSpec:
    """Panoramic / cross-sectional CPR arch curve specification in ``CBCT_LPS`` (mm).

    ``slice_thickness_mm`` is validated as a strictly positive finite float and carried
    through as informational reconstruction metadata (not gated by hardcoded defaults).
    """

    curve_id: str
    control_points_lps: Tuple[Tuple[float, float, float], ...]
    superior_axis_lps: Tuple[float, float, float]
    half_slab_width_mm: float
    slice_thickness_mm: float

    def __post_init__(self) -> None:
        _ORIG_ASSERT_QC_INTEGRITY()
        if type(self) is not CprArchCurveSpec:
            raise CprDistortionQCError("curve_spec: INVALID_SUBCLASS")
        cid = _ORIG_GUARD_ID(self.curve_id, "curve_id")
        pts = _coerce_control_points(self.control_points_lps, "control_points_lps")
        sup = _coerce_vec3(self.superior_axis_lps, "superior_axis_lps")
        u_sup = _ORIG_SAFE_UNIT3(sup, "superior_axis_lps")
        half_w = _coerce_finite_float(self.half_slab_width_mm, "half_slab_width_mm")
        thick = _coerce_finite_float(self.slice_thickness_mm, "slice_thickness_mm")
        if half_w <= 0.0:
            raise CprDistortionQCError("half_slab_width_mm: MUST_BE_POSITIVE")
        if thick <= 0.0:
            raise CprDistortionQCError("slice_thickness_mm: MUST_BE_POSITIVE")
        _ORIG_VALIDATE_CURVE_GEOM(pts, u_sup)
        object.__setattr__(self, "curve_id", cid)
        object.__setattr__(self, "control_points_lps", pts)
        object.__setattr__(self, "superior_axis_lps", sup)
        object.__setattr__(self, "half_slab_width_mm", half_w)
        object.__setattr__(self, "slice_thickness_mm", thick)


@dataclass(frozen=True)
class CprSliceSiteCheckSpec:
    """Single anatomical ridge/implant site check along the CPR arch curve."""

    site_id: str
    site_point_lps: Tuple[float, float, float]
    local_ridge_tangent_lps: Tuple[float, float, float]
    measured_buccolingual_width_mm: float

    def __post_init__(self) -> None:
        _ORIG_ASSERT_QC_INTEGRITY()
        if type(self) is not CprSliceSiteCheckSpec:
            raise CprDistortionQCError("site_check: INVALID_SUBCLASS")
        sid = _ORIG_GUARD_ID(self.site_id, "site_id")
        pt = _coerce_vec3(self.site_point_lps, "site_point_lps")
        tan = _coerce_vec3(self.local_ridge_tangent_lps, "local_ridge_tangent_lps")
        _ORIG_SAFE_UNIT3(tan, "local_ridge_tangent_lps")
        width = _coerce_finite_float(
            self.measured_buccolingual_width_mm,
            "measured_buccolingual_width_mm",
        )
        if width <= 0.0:
            raise CprDistortionQCError("measured_buccolingual_width_mm: MUST_BE_POSITIVE")
        object.__setattr__(self, "site_id", sid)
        object.__setattr__(self, "site_point_lps", pt)
        object.__setattr__(self, "local_ridge_tangent_lps", tan)
        object.__setattr__(self, "measured_buccolingual_width_mm", width)


@dataclass(frozen=True)
class CprDistortionThresholds:
    """Explicit caller-supplied CPR curvature & obliquity QC acceptance thresholds (0 defaults)."""

    min_caustic_safety_ratio: float
    max_arch_kink_angle_deg: float
    max_out_of_plane_deviation_mm: float
    max_slice_obliquity_deg: float
    max_width_exaggeration_pct: float
    max_segment_length_ratio: float
    min_total_arch_length_mm: float

    def __post_init__(self) -> None:
        _ORIG_ASSERT_QC_INTEGRITY()
        if type(self) is not CprDistortionThresholds:
            raise CprDistortionQCError("thresholds: INVALID_SUBCLASS")
        min_caustic = _coerce_finite_float(self.min_caustic_safety_ratio, "min_caustic_safety_ratio")
        max_kink = _coerce_finite_float(self.max_arch_kink_angle_deg, "max_arch_kink_angle_deg")
        max_oop = _coerce_finite_float(
            self.max_out_of_plane_deviation_mm,
            "max_out_of_plane_deviation_mm",
        )
        max_obliq = _coerce_finite_float(self.max_slice_obliquity_deg, "max_slice_obliquity_deg")
        max_exag = _coerce_finite_float(self.max_width_exaggeration_pct, "max_width_exaggeration_pct")
        max_seg_ratio = _coerce_finite_float(
            self.max_segment_length_ratio,
            "max_segment_length_ratio",
        )
        min_arch_len = _coerce_finite_float(
            self.min_total_arch_length_mm,
            "min_total_arch_length_mm",
        )

        if min_caustic < 1.0:
            raise CprDistortionQCError("min_caustic_safety_ratio: MUST_BE_AT_LEAST_ONE")
        if not (0.0 <= max_kink < 180.0):
            raise CprDistortionQCError("max_arch_kink_angle_deg: OUT_OF_RANGE")
        if max_oop < 0.0:
            raise CprDistortionQCError("max_out_of_plane_deviation_mm: OUT_OF_RANGE")
        if not (0.0 <= max_obliq < 90.0):
            raise CprDistortionQCError("max_slice_obliquity_deg: OUT_OF_RANGE")
        if max_exag < 0.0:
            raise CprDistortionQCError("max_width_exaggeration_pct: OUT_OF_RANGE")
        if max_seg_ratio < 1.0:
            raise CprDistortionQCError("max_segment_length_ratio: MUST_BE_AT_LEAST_ONE")
        if min_arch_len <= 0.0:
            raise CprDistortionQCError("min_total_arch_length_mm: MUST_BE_POSITIVE")

        object.__setattr__(self, "min_caustic_safety_ratio", min_caustic)
        object.__setattr__(self, "max_arch_kink_angle_deg", max_kink)
        object.__setattr__(self, "max_out_of_plane_deviation_mm", max_oop)
        object.__setattr__(self, "max_slice_obliquity_deg", max_obliq)
        object.__setattr__(self, "max_width_exaggeration_pct", max_exag)
        object.__setattr__(self, "max_segment_length_ratio", max_seg_ratio)
        object.__setattr__(self, "min_total_arch_length_mm", min_arch_len)


@dataclass(frozen=True)
class CprSliceSiteResult:
    """Computed oblique-cut & cosine-corrected ridge-width diagnostic at one site."""

    site_id: str
    closest_segment_index: int
    distance_to_arch_mm: float
    obliquity_deg: float
    width_exaggeration_pct: Optional[float]
    measured_buccolingual_width_mm: float
    true_corrected_width_mm: float

    def __post_init__(self) -> None:
        _ORIG_ASSERT_QC_INTEGRITY()
        if type(self) is not CprSliceSiteResult:
            raise CprDistortionQCError("site_result: INVALID_SUBCLASS")
        _ORIG_GUARD_ID(self.site_id, "site_result.site_id")
        idx = _require_exact_int(self.closest_segment_index, "closest_segment_index")
        if idx < 0:
            raise CprDistortionQCError("closest_segment_index: OUT_OF_RANGE")
        dist = _require_exact_float(self.distance_to_arch_mm, "distance_to_arch_mm")
        obliq = _require_exact_float(self.obliquity_deg, "obliquity_deg")
        meas = _require_exact_float(self.measured_buccolingual_width_mm, "measured_buccolingual_width_mm")
        corr = _require_exact_float(self.true_corrected_width_mm, "true_corrected_width_mm")
        if dist < 0.0 or not (0.0 <= obliq <= 90.0) or meas <= 0.0 or corr < 0.0 or corr > meas:
            raise CprDistortionQCError("site_result: METRIC_OUT_OF_RANGE")
        if self.width_exaggeration_pct is not None:
            ex = _require_exact_float(self.width_exaggeration_pct, "width_exaggeration_pct")
            if ex < 0.0:
                raise CprDistortionQCError("width_exaggeration_pct: OUT_OF_RANGE")


def _compute_cpr_metrics(
    curve_spec: CprArchCurveSpec,
    site_checks: Tuple[CprSliceSiteCheckSpec, ...],
    thresholds: CprDistortionThresholds,
) -> Dict[str, Any]:
    """Exact SE(3)-invariant discrete CPR curvature, caustic & obliquity calculation."""
    pts = curve_spec.control_points_lps
    n_pts = len(pts)
    u_sup = _ORIG_SAFE_UNIT3(curve_spec.superior_axis_lps, "superior_axis_lps")
    e1, e2 = _ORIG_ORTHONORMAL_BASIS(u_sup)

    # Centroid-centered projection (translation-exact under SE(3) 1000 mm, overflow-safe at ~1e307).
    p0 = pts[0]
    rel0 = [(p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]) for p in pts]
    inv_n = 1.0 / float(n_pts)
    cx = sum(v[0] * inv_n for v in rel0)
    cy = sum(v[1] * inv_n for v in rel0)
    cz = sum(v[2] * inv_n for v in rel0)
    if not (_ORIG_MATH_ISFINITE(cx) and _ORIG_MATH_ISFINITE(cy) and _ORIG_MATH_ISFINITE(cz)):
        raise CprDistortionQCError("control_points_lps: CENTROID_OVERFLOW")
    centered = [(v[0] - cx, v[1] - cy, v[2] - cz) for v in rel0]

    q2d: List[Tuple[float, float]] = []
    max_oop = 0.0
    for c_vec in centered:
        h_val = abs(_dot3(c_vec, u_sup))
        if not _ORIG_MATH_ISFINITE(h_val):
            raise CprDistortionQCError("out_of_plane_deviation: NON_FINITE")
        if h_val > max_oop:
            max_oop = h_val
        qx_c = _dot3(c_vec, e1)
        qy_c = _dot3(c_vec, e2)
        if not (_ORIG_MATH_ISFINITE(qx_c) and _ORIG_MATH_ISFINITE(qy_c)):
            raise CprDistortionQCError("control_points_lps: NON_FINITE_PROJECTION")
        q2d.append((qx_c, qy_c))

    n_segs = n_pts - 1
    seg_vecs: List[Tuple[float, float]] = []
    seg_lens: List[float] = []
    seg_units: List[Tuple[float, float]] = []
    for i in range(n_segs):
        dx = q2d[i + 1][0] - q2d[i][0]
        dy = q2d[i + 1][1] - q2d[i][1]
        seg_len = _ORIG_MATH_HYPOT(dx, dy)
        if not _ORIG_MATH_ISFINITE(seg_len) or seg_len <= _DEGENERATE_SEG_EPS:
            raise CprDistortionQCError("control_points_lps: DEGENERATE_OCCLUSAL_SEGMENT")
        seg_vecs.append((dx, dy))
        seg_lens.append(seg_len)
        seg_units.append((dx / seg_len, dy / seg_len))

    min_seg = min(seg_lens)
    max_seg = max(seg_lens)
    seg_ratio = _clean_zero(max_seg / min_seg)
    total_arch_len = _clean_zero(sum(seg_lens))
    if not (_ORIG_MATH_ISFINITE(seg_ratio) and _ORIG_MATH_ISFINITE(total_arch_len)):
        raise CprDistortionQCError("control_points_lps: NON_FINITE_ARCH_LENGTH")

    # Interior vertex Menger circumcircle radii (with C1 acute tangent-fillet cap) & turning kinks.
    curve_self_intersects = False
    max_kink_deg = 0.0
    min_radius: Optional[float] = None
    for i in range(1, n_pts - 1):
        ux, uy = seg_units[i - 1]
        vx, vy = seg_units[i]
        cross_uv = abs(ux * vy - uy * vx)
        dot_uv = ux * vx + uy * vy
        kink_deg = _ORIG_MATH_DEGREES(_ORIG_MATH_ATAN2(cross_uv, dot_uv))
        if kink_deg > max_kink_deg:
            max_kink_deg = kink_deg

        wx = q2d[i + 1][0] - q2d[i - 1][0]
        wy = q2d[i + 1][1] - q2d[i - 1][1]
        chord = _ORIG_MATH_HYPOT(wx, wy)
        min_leg = min(seg_lens[i - 1], seg_lens[i])
        max_leg = max(seg_lens[i - 1], seg_lens[i])
        collinear_eps = min(
            _COLLINEAR_MAX_EPS,
            max(_COLLINEAR_CROSS_EPS, _COLLINEAR_SCALE_NUM / max(_COLLINEAR_LEN_FLOOR, min_leg)),
        )
        if dot_uv <= _FOLDBACK_DOT_LIMIT or chord <= _DEGENERATE_SEG_EPS * max_leg:
            curve_self_intersects = True
            min_radius = 0.0
        elif dot_uv <= 0.0:
            radius_i = (min_leg * cross_uv) / (2.0 * (1.0 - dot_uv))
            if not _ORIG_MATH_ISFINITE(radius_i):
                raise CprDistortionQCError("menger_radius: NON_FINITE")
            if min_radius is None or radius_i < min_radius:
                min_radius = radius_i
        elif cross_uv > collinear_eps:
            radius_menger = chord / (2.0 * cross_uv)
            if not _ORIG_MATH_ISFINITE(radius_menger):
                raise CprDistortionQCError("menger_radius: NON_FINITE")
            if dot_uv < _ACUTE_BLEND_DOT_HI:
                radius_fillet = (min_leg * cross_uv) / (2.0 * (1.0 - dot_uv))
                t_b = dot_uv / _ACUTE_BLEND_DOT_HI
                w_b = t_b * t_b * (3.0 - 2.0 * t_b)
                radius_i = radius_fillet + w_b * (radius_menger - radius_fillet)
            else:
                radius_i = radius_menger
            if not _ORIG_MATH_ISFINITE(radius_i):
                raise CprDistortionQCError("menger_radius: NON_FINITE")
            if min_radius is None or radius_i < min_radius:
                min_radius = radius_i

    # Exact 2D non-adjacent segment-to-segment self-intersection check.
    if not curve_self_intersects:
        for i in range(n_segs - 2):
            a = q2d[i]
            b = q2d[i + 1]
            for j in range(i + 2, n_segs):
                if _ORIG_SEGMENTS_INTERSECT(a, b, q2d[j], q2d[j + 1]):
                    curve_self_intersects = True
                    break
            if curve_self_intersects:
                break

    half_w = curve_spec.half_slab_width_mm
    nonlocal_slab_foldover = _ORIG_NONLOCAL_SLAB_FOLDOVER(q2d, seg_vecs, seg_lens, seg_units, half_w)

    caustic_ratio: Optional[float] = None
    if min_radius is not None:
        min_radius = _clean_zero(min_radius)
        caustic_ratio = _clean_zero(min_radius / half_w)
        if not _ORIG_MATH_ISFINITE(caustic_ratio):
            raise CprDistortionQCError("caustic_safety_ratio: NON_FINITE")

    # Canonical deterministic ordering for bit-for-bit site-permutation invariance.
    ordered_sites = sorted(
        site_checks,
        key=lambda sc: (_ORIG_NORM_ID_KEY(sc.site_id), sc.site_id),
    )

    per_site_results: List[CprSliceSiteResult] = []
    max_obliq_deg: Optional[float] = None
    max_exag_pct: Optional[float] = None
    any_singular_exag = False
    worst_true_width: Optional[float] = None

    for sc in ordered_sites:
        sp_rel = (
            (sc.site_point_lps[0] - p0[0]) - cx,
            (sc.site_point_lps[1] - p0[1]) - cy,
            (sc.site_point_lps[2] - p0[2]) - cz,
        )
        sqx = _dot3(sp_rel, e1)
        sqy = _dot3(sp_rel, e2)
        if not (_ORIG_MATH_ISFINITE(sqx) and _ORIG_MATH_ISFINITE(sqy)):
            raise CprDistortionQCError("site_point_lps: NON_FINITE_PROJECTION")

        # Project site onto every occlusal polyline segment (scale-safe, no length squaring).
        proj_info: List[Tuple[float, int, float]] = []
        min_dist = float("inf")
        for k in range(n_segs):
            ax, ay = q2d[k]
            dx, dy = seg_vecs[k]
            ux_k, uy_k = seg_units[k]
            t_raw = ((sqx - ax) * ux_k + (sqy - ay) * uy_k) / seg_lens[k]
            t_clamped = 0.0 if t_raw <= 0.0 else (1.0 if t_raw >= 1.0 else t_raw)
            px = ax + t_clamped * dx
            py = ay + t_clamped * dy
            dist_k = _ORIG_MATH_HYPOT(sqx - px, sqy - py)
            if not _ORIG_MATH_ISFINITE(dist_k):
                raise CprDistortionQCError("site_point_lps: NON_FINITE_DISTANCE")
            proj_info.append((dist_k, k, t_clamped))
            if dist_k < min_dist:
                min_dist = dist_k

        tie_tol = _TIE_REL_EPS * max(1.0, min_dist)
        tied = [info for info in proj_info if info[0] <= min_dist + tie_tol]

        # Build candidate local arch tangents: merge smooth vertex-sharing ties via bisector;
        # evaluate legs separately at acute/right-angle corners (dot <= 1e-6) to prevent 90-deg flip.
        candidate_tangents: List[Tuple[int, Tuple[float, float]]] = []
        used_indices: Set[int] = set()
        tied_by_idx = {info[1]: info for info in tied}
        for _, k_idx, t_val in tied:
            if k_idx in used_indices:
                continue
            if (
                t_val >= 1.0 - _TIE_REL_EPS
                and (k_idx + 1) in tied_by_idx
                and tied_by_idx[k_idx + 1][2] <= _TIE_REL_EPS
            ):
                u_prev = seg_units[k_idx]
                u_next = seg_units[k_idx + 1]
                dot_tie = u_prev[0] * u_next[0] + u_prev[1] * u_next[1]
                if dot_tie > _HAIRPIN_BISECTOR_DOT_MIN:
                    bx = u_prev[0] + u_next[0]
                    by = u_prev[1] + u_next[1]
                    b_norm = _ORIG_MATH_HYPOT(bx, by)
                    if b_norm > _DEGENERATE_SEG_EPS:
                        candidate_tangents.append((k_idx, (bx / b_norm, by / b_norm)))
                    else:
                        candidate_tangents.append((k_idx, u_prev))
                else:
                    candidate_tangents.append((k_idx, u_prev))
                    candidate_tangents.append((k_idx + 1, u_next))
                used_indices.add(k_idx)
                used_indices.add(k_idx + 1)
            else:
                candidate_tangents.append((k_idx, seg_units[k_idx]))
                used_indices.add(k_idx)

        r_hat = _ORIG_SAFE_UNIT3(sc.local_ridge_tangent_lps, "local_ridge_tangent_lps")

        # Conservative worst-case obliquity with canonical lowest-index tie-break for SE(3) stability.
        chosen_seg_idx = candidate_tangents[0][0]
        chosen_theta = -1.0
        for cand_seg_idx, (tx2, ty2) in candidate_tangents:
            t_arch_3d = (
                tx2 * e1[0] + ty2 * e2[0],
                tx2 * e1[1] + ty2 * e2[1],
                tx2 * e1[2] + ty2 * e2[2],
            )
            t_arch_unit = _ORIG_SAFE_UNIT3(t_arch_3d, "local_arch_tangent")
            cross_n = _ORIG_MATH_HYPOT(*_cross3(t_arch_unit, r_hat))
            abs_d = abs(_dot3(t_arch_unit, r_hat))
            theta_cand = _ORIG_MATH_ATAN2(cross_n, abs_d)
            if chosen_theta < 0.0 or theta_cand > chosen_theta + _THETA_TIE_EPS:
                chosen_theta = theta_cand
                chosen_seg_idx = cand_seg_idx

        obliq_deg = _clean_zero(_ORIG_MATH_DEGREES(chosen_theta))
        cos_theta = _ORIG_MATH_COS(chosen_theta)
        meas_w = sc.measured_buccolingual_width_mm
        if cos_theta <= _COS_SINGULAR_EPS:
            site_exag: Optional[float] = None
            true_w = 0.0
            any_singular_exag = True
        else:
            site_exag = _clean_zero(((1.0 / cos_theta) - 1.0) * 100.0)
            true_w = _clean_zero(meas_w * cos_theta)
            if not (_ORIG_MATH_ISFINITE(site_exag) and _ORIG_MATH_ISFINITE(true_w)):
                raise CprDistortionQCError("site_result: NON_FINITE_OBLIQUITY_METRIC")

        per_site_results.append(
            CprSliceSiteResult(
                site_id=sc.site_id,
                closest_segment_index=chosen_seg_idx,
                distance_to_arch_mm=_clean_zero(min_dist),
                obliquity_deg=obliq_deg,
                width_exaggeration_pct=site_exag,
                measured_buccolingual_width_mm=meas_w,
                true_corrected_width_mm=true_w,
            )
        )

        if max_obliq_deg is None or obliq_deg > max_obliq_deg:
            max_obliq_deg = obliq_deg
        if site_exag is not None and (max_exag_pct is None or site_exag > max_exag_pct):
            max_exag_pct = site_exag
        if worst_true_width is None or true_w < worst_true_width:
            worst_true_width = true_w

    if any_singular_exag:
        max_exag_pct = None

    # Closed deterministic failure-reason evaluation with scale-aware ULP tolerances.
    reasons: List[str] = []
    if curve_self_intersects:
        reasons.append("ARCH_CURVE_SELF_INTERSECTS")
    caustic_failed = nonlocal_slab_foldover
    if not caustic_failed and min_radius is not None:
        assert caustic_ratio is not None
        if (
            min_radius <= half_w + _ORIG_BTOL(half_w)
            or caustic_ratio < thresholds.min_caustic_safety_ratio - _ORIG_BTOL(thresholds.min_caustic_safety_ratio)
        ):
            caustic_failed = True
    if caustic_failed:
        reasons.append("CAUSTIC_SLICE_FOLDOVER_RISK")
    if max_kink_deg > thresholds.max_arch_kink_angle_deg + _ORIG_BTOL(thresholds.max_arch_kink_angle_deg):
        reasons.append("ARCH_KINK_ANGLE_EXCEEDED")
    if max_oop > thresholds.max_out_of_plane_deviation_mm + _ORIG_BTOL(thresholds.max_out_of_plane_deviation_mm):
        reasons.append("ARCH_OUT_OF_PLANE_WAVINESS_EXCEEDED")
    if max_obliq_deg is not None and (
        max_obliq_deg > thresholds.max_slice_obliquity_deg + _ORIG_BTOL(thresholds.max_slice_obliquity_deg)
    ):
        reasons.append("SLICE_OBLIQUITY_EXCEEDED")
    if any_singular_exag or (
        max_exag_pct is not None
        and max_exag_pct > thresholds.max_width_exaggeration_pct + _ORIG_BTOL(thresholds.max_width_exaggeration_pct)
    ):
        reasons.append("RIDGE_WIDTH_EXAGGERATION_EXCEEDED")
    if seg_ratio > thresholds.max_segment_length_ratio + _ORIG_BTOL(thresholds.max_segment_length_ratio):
        reasons.append("SEGMENT_SAMPLING_NONUNIFORM")
    if total_arch_len < thresholds.min_total_arch_length_mm - _ORIG_BTOL(thresholds.min_total_arch_length_mm):
        reasons.append("ARCH_LENGTH_INSUFFICIENT")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "n_control_points": n_pts,
        "n_sites": len(per_site_results),
        "curve_self_intersects": curve_self_intersects,
        "min_radius_of_curvature_mm": min_radius,
        "caustic_safety_ratio": caustic_ratio,
        "max_arch_kink_angle_deg": _clean_zero(max_kink_deg),
        "max_out_of_plane_deviation_mm": _clean_zero(max_oop),
        "max_slice_obliquity_deg": max_obliq_deg,
        "max_width_exaggeration_pct": max_exag_pct,
        "worst_true_corrected_width_mm": worst_true_width,
        "segment_length_ratio": seg_ratio,
        "total_arch_length_mm": total_arch_len,
        "per_site": tuple(per_site_results),
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def _assert_qc_module_integrity() -> None:
    """Fail closed if critical module helpers, math primitives, or guard functions were monkeypatched."""
    mod = sys.modules.get(__name__)
    if mod is None:
        raise CprDistortionQCError("module: INTEGRITY_CHECK_FAILED")
    live_pi = getattr(math, "pi", None)
    if (
        getattr(mod, "_assert_qc_module_integrity", None) is not _ORIG_ASSERT_QC_INTEGRITY
        or getattr(mod, "_compute_cpr_metrics", None) is not _ORIG_COMPUTE_CPR_METRICS
        or getattr(mod, "_clean_zero", None) is not _ORIG_CLEAN_ZERO
        or getattr(mod, "_btol", None) is not _ORIG_BTOL
        or getattr(mod, "_fmatch", None) is not _ORIG_FMATCH
        or getattr(mod, "_coerce_finite_float", None) is not _ORIG_COERCE_FINITE_FLOAT
        or getattr(mod, "_require_exact_float", None) is not _ORIG_REQUIRE_EXACT_FLOAT
        or getattr(mod, "_require_exact_int", None) is not _ORIG_REQUIRE_EXACT_INT
        or getattr(mod, "_require_exact_bool", None) is not _ORIG_REQUIRE_EXACT_BOOL
        or getattr(mod, "_coerce_vec3", None) is not _ORIG_COERCE_VEC3
        or getattr(mod, "_require_exact_vec3", None) is not _ORIG_REQUIRE_EXACT_VEC3
        or getattr(mod, "_coerce_control_points", None) is not _ORIG_COERCE_CONTROL_POINTS
        or getattr(mod, "_dot3", None) is not _ORIG_DOT3
        or getattr(mod, "_cross3", None) is not _ORIG_CROSS3
        or getattr(mod, "_safe_unit3", None) is not _ORIG_SAFE_UNIT3
        or getattr(mod, "_orthonormal_occlusal_basis", None) is not _ORIG_ORTHONORMAL_BASIS
        or getattr(mod, "_validate_curve_geometry_inputs", None) is not _ORIG_VALIDATE_CURVE_GEOM
        or getattr(mod, "_segments_intersect_2d", None) is not _ORIG_SEGMENTS_INTERSECT
        or getattr(mod, "_segments_intersect_2d_exact", None) is not _ORIG_SEGMENTS_INTERSECT_EXACT
        or getattr(mod, "_point_to_subseg_dist_2d", None) is not _ORIG_POINT_TO_SUBSEG_DIST
        or getattr(mod, "_nonlocal_slab_foldover", None) is not _ORIG_NONLOCAL_SLAB_FOLDOVER
        or getattr(mod, "_guard_id", None) is not _ORIG_GUARD_ID
        or getattr(mod, "_norm_id_key", None) is not _ORIG_NORM_ID_KEY
        or getattr(mod, "evaluate_cpr_distortion_qc", None) is not _ORIG_EVALUATE_CPR_DISTORTION_QC
        or getattr(mod, "CprArchCurveSpec", None) is not _ORIG_CURVE_SPEC_CLS
        or getattr(mod, "CprSliceSiteCheckSpec", None) is not _ORIG_SITE_SPEC_CLS
        or getattr(mod, "CprDistortionThresholds", None) is not _ORIG_THRESHOLDS_CLS
        or getattr(mod, "CprSliceSiteResult", None) is not _ORIG_SITE_RESULT_CLS
        or getattr(mod, "CprDistortionQC", None) is not _ORIG_QC_CLS
        or getattr(_ORIG_CURVE_SPEC_CLS, "__post_init__", None) is not _ORIG_CURVE_SPEC_POST_INIT
        or getattr(_ORIG_SITE_SPEC_CLS, "__post_init__", None) is not _ORIG_SITE_SPEC_POST_INIT
        or getattr(_ORIG_THRESHOLDS_CLS, "__post_init__", None) is not _ORIG_THRESHOLDS_POST_INIT
        or getattr(_ORIG_SITE_RESULT_CLS, "__post_init__", None) is not _ORIG_SITE_RESULT_POST_INIT
        or getattr(_ORIG_QC_CLS, "__post_init__", None) is not _ORIG_QC_POST_INIT
        or getattr(_ORIG_QC_CLS, "validate", None) is not _ORIG_VALIDATE_QC
        or getattr(math, "isfinite", None) is not _ORIG_MATH_ISFINITE
        or getattr(math, "hypot", None) is not _ORIG_MATH_HYPOT
        or getattr(math, "atan2", None) is not _ORIG_MATH_ATAN2
        or getattr(math, "degrees", None) is not _ORIG_MATH_DEGREES
        or getattr(math, "cos", None) is not _ORIG_MATH_COS
        or type(live_pi) is not float
        or live_pi != _ORIG_MATH_PI
        or getattr(_fractions_mod, "Fraction", None) is not _ORIG_FRACTION
        or getattr(unicodedata, "normalize", None) is not _ORIG_UNICODE_NORMALIZE
        or getattr(_phi_guard_mod, "validate_clean_identifier", None) is not _ORIG_VALIDATE_CLEAN_IDENTIFIER
        or getattr(_phi_guard_mod, "_validate_clean_identifier_impl", None) is not _ORIG_VALIDATE_CLEAN_IDENTIFIER_IMPL
        or getattr(_phi_guard_mod, "_fold_diacritics_ascii", None) is not _ORIG_PHI_FOLD_DIACRITICS
        or getattr(_phi_guard_mod, "_has_forbidden_unicode", None) is not _ORIG_PHI_FORBIDDEN_UNICODE
        or getattr(_phi_guard_mod, "_has_non_latin_script_letter", None) is not _ORIG_PHI_NON_LATIN
        or getattr(_phi_guard_mod, "_has_phone_match", None) is not _ORIG_PHI_PHONE_MATCH
        or getattr(_phi_guard_mod, "validate_clean_nested_payload", None) is not _ORIG_VALIDATE_CLEAN_NESTED_PAYLOAD
        or getattr(_phi_guard_mod, "validate_strict_dataclass_dict", None) is not _ORIG_VALIDATE_STRICT_DATACLASS_DICT
        or getattr(_phi_guard_mod, "validate_closed_failure_reasons", None) is not _ORIG_VALIDATE_CLOSED_FAILURE_REASONS
        or getattr(_phi_guard_mod, "DICOM_GEOMETRY_ALLOWLIST_KEYS", None) is not _ORIG_DICOM_GEOMETRY_ALLOWLIST_OBJ
    ):
        raise CprDistortionQCError("module: MONKEYPATCH_DETECTED")


@dataclass(frozen=True)
class CprDistortionQC:
    """Self-verifying CPR arch-curve caustic & oblique ridge-width distortion QC artifact."""

    case_id: str
    curve_spec: CprArchCurveSpec
    site_checks: Tuple[CprSliceSiteCheckSpec, ...]
    thresholds: CprDistortionThresholds
    n_control_points: int
    n_sites: int
    curve_self_intersects: bool
    min_radius_of_curvature_mm: Optional[float]
    caustic_safety_ratio: Optional[float]
    max_arch_kink_angle_deg: float
    max_out_of_plane_deviation_mm: float
    max_slice_obliquity_deg: Optional[float]
    max_width_exaggeration_pct: Optional[float]
    worst_true_corrected_width_mm: Optional[float]
    segment_length_ratio: float
    total_arch_length_mm: float
    per_site: Tuple[CprSliceSiteResult, ...]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str
    units: str
    evidence_tier: str
    review_mode: str
    requires_doctor_confirmation: bool
    phi_free: bool

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Independently re-verify every spec, metric, status, and invariant (fail-closed)."""
        _ORIG_ASSERT_QC_INTEGRITY()
        try:
            raw = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                self,
                _QC_FIELDS,
                label="cpr_distortion_qc",
                expected_type=CprDistortionQC,
            )
        except PhiF06GuardError as exc:
            raise CprDistortionQCError(str(exc)) from None

        _ORIG_GUARD_ID(raw["case_id"], "case_id")

        # Re-validate curve_spec directly from __dict__
        try:
            raw_curve = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                raw["curve_spec"],
                _CURVE_SPEC_FIELDS,
                label="curve_spec",
                expected_type=CprArchCurveSpec,
            )
        except PhiF06GuardError as exc:
            raise CprDistortionQCError(str(exc)) from None

        _ORIG_GUARD_ID(raw_curve["curve_id"], "curve_id")
        raw_pts = raw_curve["control_points_lps"]
        if type(raw_pts) is not tuple or not (3 <= len(raw_pts) <= _MAX_CONTROL_POINTS):
            raise CprDistortionQCError("control_points_lps: INVALID_TUPLE")
        clean_pts = tuple(_require_exact_vec3(p, f"control_points_lps[{i}]") for i, p in enumerate(raw_pts))
        clean_sup = _require_exact_vec3(raw_curve["superior_axis_lps"], "superior_axis_lps")
        u_sup = _ORIG_SAFE_UNIT3(clean_sup, "superior_axis_lps")
        half_w = _require_exact_float(raw_curve["half_slab_width_mm"], "half_slab_width_mm")
        thick = _require_exact_float(raw_curve["slice_thickness_mm"], "slice_thickness_mm")
        if half_w <= 0.0 or thick <= 0.0:
            raise CprDistortionQCError("curve_spec: NON_POSITIVE_SLAB_OR_THICKNESS")
        _ORIG_VALIDATE_CURVE_GEOM(clean_pts, u_sup)

        # Re-validate thresholds directly from __dict__
        try:
            raw_th = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                raw["thresholds"],
                _THRESHOLDS_FIELDS,
                label="thresholds",
                expected_type=CprDistortionThresholds,
            )
        except PhiF06GuardError as exc:
            raise CprDistortionQCError(str(exc)) from None

        th_min_caustic = _require_exact_float(raw_th["min_caustic_safety_ratio"], "min_caustic_safety_ratio")
        th_max_kink = _require_exact_float(raw_th["max_arch_kink_angle_deg"], "max_arch_kink_angle_deg")
        th_max_oop = _require_exact_float(raw_th["max_out_of_plane_deviation_mm"], "max_out_of_plane_deviation_mm")
        th_max_obliq = _require_exact_float(raw_th["max_slice_obliquity_deg"], "max_slice_obliquity_deg")
        th_max_exag = _require_exact_float(raw_th["max_width_exaggeration_pct"], "max_width_exaggeration_pct")
        th_max_seg = _require_exact_float(raw_th["max_segment_length_ratio"], "max_segment_length_ratio")
        th_min_len = _require_exact_float(raw_th["min_total_arch_length_mm"], "min_total_arch_length_mm")
        if (
            th_min_caustic < 1.0
            or not (0.0 <= th_max_kink < 180.0)
            or th_max_oop < 0.0
            or not (0.0 <= th_max_obliq < 90.0)
            or th_max_exag < 0.0
            or th_max_seg < 1.0
            or th_min_len <= 0.0
        ):
            raise CprDistortionQCError("thresholds: OUT_OF_RANGE")

        # Re-validate site_checks directly from __dict__ + NFC/NFD/NFKC dup rejection
        raw_sites = raw["site_checks"]
        if type(raw_sites) is not tuple or len(raw_sites) > _MAX_SITE_CHECKS:
            raise CprDistortionQCError("site_checks: INVALID_TUPLE")
        seen_site_keys: Set[str] = set()
        clean_sites: List[CprSliceSiteCheckSpec] = []
        for idx, sc in enumerate(raw_sites):
            try:
                raw_sc = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                    sc,
                    _SITE_SPEC_FIELDS,
                    label=f"site_checks[{idx}]",
                    expected_type=CprSliceSiteCheckSpec,
                )
            except PhiF06GuardError as exc:
                raise CprDistortionQCError(str(exc)) from None
            sid = _ORIG_GUARD_ID(raw_sc["site_id"], f"site_checks[{idx}].site_id")
            skey = _ORIG_NORM_ID_KEY(sid)
            if skey in seen_site_keys:
                raise CprDistortionQCError("site_checks: DUPLICATE_SITE_ID")
            seen_site_keys.add(skey)
            sp = _require_exact_vec3(raw_sc["site_point_lps"], f"site_checks[{idx}].site_point_lps")
            st = _require_exact_vec3(
                raw_sc["local_ridge_tangent_lps"],
                f"site_checks[{idx}].local_ridge_tangent_lps",
            )
            _ORIG_SAFE_UNIT3(st, f"site_checks[{idx}].local_ridge_tangent_lps")
            sw = _require_exact_float(
                raw_sc["measured_buccolingual_width_mm"],
                f"site_checks[{idx}].measured_buccolingual_width_mm",
            )
            if sw <= 0.0:
                raise CprDistortionQCError(f"site_checks[{idx}]: NON_POSITIVE_WIDTH")
            clean_sites.append(
                CprSliceSiteCheckSpec(
                    site_id=sid,
                    site_point_lps=sp,
                    local_ridge_tangent_lps=st,
                    measured_buccolingual_width_mm=sw,
                )
            )

        # Governance invariants
        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise CprDistortionQCError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise CprDistortionQCError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise CprDistortionQCError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise CprDistortionQCError("review_mode: MUST_BE_DRAFT_AI")
        if raw["requires_doctor_confirmation"] is not True:
            raise CprDistortionQCError("requires_doctor_confirmation: MUST_BE_TRUE")
        if raw["phi_free"] is not True:
            raise CprDistortionQCError("phi_free: MUST_BE_TRUE")

        try:
            reasons = _ORIG_VALIDATE_CLOSED_FAILURE_REASONS(
                raw["failure_reasons"],
                CPR_DISTORTION_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise CprDistortionQCError(str(exc)) from None

        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise CprDistortionQCError("status: INVALID_STATUS")
        passed = _require_exact_bool(raw["passed"], "passed")

        # Full analytical recomputation from clean rebuilt specs.
        clean_curve = CprArchCurveSpec(
            curve_id=raw_curve["curve_id"],  # type: ignore[arg-type]
            control_points_lps=clean_pts,
            superior_axis_lps=clean_sup,
            half_slab_width_mm=half_w,
            slice_thickness_mm=thick,
        )
        clean_thresholds = CprDistortionThresholds(
            min_caustic_safety_ratio=th_min_caustic,
            max_arch_kink_angle_deg=th_max_kink,
            max_out_of_plane_deviation_mm=th_max_oop,
            max_slice_obliquity_deg=th_max_obliq,
            max_width_exaggeration_pct=th_max_exag,
            max_segment_length_ratio=th_max_seg,
            min_total_arch_length_mm=th_min_len,
        )
        exp = _ORIG_COMPUTE_CPR_METRICS(clean_curve, tuple(clean_sites), clean_thresholds)

        if _require_exact_int(raw["n_control_points"], "n_control_points") != exp["n_control_points"]:
            raise CprDistortionQCError("n_control_points: MISMATCH_RECOMPUTED")
        if _require_exact_int(raw["n_sites"], "n_sites") != exp["n_sites"]:
            raise CprDistortionQCError("n_sites: MISMATCH_RECOMPUTED")
        if _require_exact_bool(raw["curve_self_intersects"], "curve_self_intersects") is not exp["curve_self_intersects"]:
            raise CprDistortionQCError("curve_self_intersects: MISMATCH_RECOMPUTED")

        for opt_key in (
            "min_radius_of_curvature_mm",
            "caustic_safety_ratio",
            "max_slice_obliquity_deg",
            "max_width_exaggeration_pct",
            "worst_true_corrected_width_mm",
        ):
            actual_v = raw[opt_key]
            exp_v = exp[opt_key]
            if exp_v is None:
                if actual_v is not None:
                    raise CprDistortionQCError(f"{opt_key}: MUST_BE_NONE")
            else:
                af = _require_exact_float(actual_v, opt_key)
                if not _ORIG_FMATCH(af, exp_v):
                    raise CprDistortionQCError(f"{opt_key}: MISMATCH_RECOMPUTED")

        for req_key in (
            "max_arch_kink_angle_deg",
            "max_out_of_plane_deviation_mm",
            "segment_length_ratio",
            "total_arch_length_mm",
        ):
            af = _require_exact_float(raw[req_key], req_key)
            if not _ORIG_FMATCH(af, exp[req_key]):
                raise CprDistortionQCError(f"{req_key}: MISMATCH_RECOMPUTED")

        raw_per_site = raw["per_site"]
        exp_per_site: Tuple[CprSliceSiteResult, ...] = exp["per_site"]
        if type(raw_per_site) is not tuple or len(raw_per_site) != len(exp_per_site):
            raise CprDistortionQCError("per_site: LENGTH_MISMATCH")
        for idx, (actual_sr, exp_sr) in enumerate(zip(raw_per_site, exp_per_site)):
            try:
                raw_sr = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                    actual_sr,
                    _SITE_RESULT_FIELDS,
                    label=f"per_site[{idx}]",
                    expected_type=CprSliceSiteResult,
                )
            except PhiF06GuardError as exc:
                raise CprDistortionQCError(str(exc)) from None
            sr_sid = _ORIG_GUARD_ID(raw_sr["site_id"], f"per_site[{idx}].site_id")
            if sr_sid != exp_sr.site_id:
                raise CprDistortionQCError(f"per_site[{idx}].site_id: MISMATCH_RECOMPUTED")
            if (
                _require_exact_int(raw_sr["closest_segment_index"], f"per_site[{idx}].closest_segment_index")
                != exp_sr.closest_segment_index
            ):
                raise CprDistortionQCError(f"per_site[{idx}].closest_segment_index: MISMATCH_RECOMPUTED")
            for fkey, ev in (
                ("distance_to_arch_mm", exp_sr.distance_to_arch_mm),
                ("obliquity_deg", exp_sr.obliquity_deg),
                ("measured_buccolingual_width_mm", exp_sr.measured_buccolingual_width_mm),
                ("true_corrected_width_mm", exp_sr.true_corrected_width_mm),
            ):
                av = _require_exact_float(raw_sr[fkey], f"per_site[{idx}].{fkey}")
                if not _ORIG_FMATCH(av, ev):
                    raise CprDistortionQCError(f"per_site[{idx}].{fkey}: MISMATCH_RECOMPUTED")
            actual_ex = raw_sr["width_exaggeration_pct"]
            if exp_sr.width_exaggeration_pct is None:
                if actual_ex is not None:
                    raise CprDistortionQCError(f"per_site[{idx}].width_exaggeration_pct: MUST_BE_NONE")
            else:
                av_ex = _require_exact_float(actual_ex, f"per_site[{idx}].width_exaggeration_pct")
                if not _ORIG_FMATCH(av_ex, exp_sr.width_exaggeration_pct):
                    raise CprDistortionQCError(f"per_site[{idx}].width_exaggeration_pct: MISMATCH_RECOMPUTED")

        if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
            raise CprDistortionQCError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")


def evaluate_cpr_distortion_qc(
    curve_spec: CprArchCurveSpec,
    *,
    site_checks: Sequence[CprSliceSiteCheckSpec] = (),
    thresholds: CprDistortionThresholds,
    case_id: str = "CPR-MAND",
) -> CprDistortionQC:
    """Evaluate panoramic / cross-sectional CPR caustic fold-over & ridge-width obliquity QC.

    ``curve_spec.slice_thickness_mm`` is validated as strictly positive finite metadata and
    is not gated against any hardcoded clinical thickness threshold.
    """
    _ORIG_ASSERT_QC_INTEGRITY()
    clean_case_id = _ORIG_GUARD_ID(case_id, "case_id")

    if type(curve_spec) is not CprArchCurveSpec:
        raise CprDistortionQCError("curve_spec: INVALID_TYPE")
    if type(thresholds) is not CprDistortionThresholds:
        raise CprDistortionQCError("thresholds: INVALID_TYPE")

    # Strictly re-verify curve_spec & thresholds __dict__ before computing metrics (guards post-init tampering).
    try:
        raw_curve = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
            curve_spec,
            _CURVE_SPEC_FIELDS,
            label="curve_spec",
            expected_type=CprArchCurveSpec,
        )
        raw_th = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
            thresholds,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=CprDistortionThresholds,
        )
    except PhiF06GuardError as exc:
        raise CprDistortionQCError(str(exc)) from None

    # Rebuild validated immutable specs so object.__setattr__ mutations cannot slip into math.
    raw_pts = raw_curve["control_points_lps"]
    if type(raw_pts) is not tuple or not (3 <= len(raw_pts) <= _MAX_CONTROL_POINTS):
        raise CprDistortionQCError("control_points_lps: INVALID_TUPLE")
    clean_curve = CprArchCurveSpec(
        curve_id=_ORIG_GUARD_ID(raw_curve["curve_id"], "curve_id"),
        control_points_lps=tuple(_require_exact_vec3(p, f"control_points_lps[{i}]") for i, p in enumerate(raw_pts)),
        superior_axis_lps=_require_exact_vec3(raw_curve["superior_axis_lps"], "superior_axis_lps"),
        half_slab_width_mm=_require_exact_float(raw_curve["half_slab_width_mm"], "half_slab_width_mm"),
        slice_thickness_mm=_require_exact_float(raw_curve["slice_thickness_mm"], "slice_thickness_mm"),
    )
    clean_thresholds = CprDistortionThresholds(
        min_caustic_safety_ratio=_require_exact_float(raw_th["min_caustic_safety_ratio"], "min_caustic_safety_ratio"),
        max_arch_kink_angle_deg=_require_exact_float(raw_th["max_arch_kink_angle_deg"], "max_arch_kink_angle_deg"),
        max_out_of_plane_deviation_mm=_require_exact_float(
            raw_th["max_out_of_plane_deviation_mm"],
            "max_out_of_plane_deviation_mm",
        ),
        max_slice_obliquity_deg=_require_exact_float(raw_th["max_slice_obliquity_deg"], "max_slice_obliquity_deg"),
        max_width_exaggeration_pct=_require_exact_float(
            raw_th["max_width_exaggeration_pct"],
            "max_width_exaggeration_pct",
        ),
        max_segment_length_ratio=_require_exact_float(raw_th["max_segment_length_ratio"], "max_segment_length_ratio"),
        min_total_arch_length_mm=_require_exact_float(raw_th["min_total_arch_length_mm"], "min_total_arch_length_mm"),
    )

    sc_type = type(site_checks)
    if sc_type is not tuple and sc_type is not list:
        raise CprDistortionQCError("site_checks: INVALID_SEQUENCE_TYPE")
    if len(site_checks) > _MAX_SITE_CHECKS:
        raise CprDistortionQCError("site_checks: MAX_SITE_COUNT_EXCEEDED")

    clean_sites: List[CprSliceSiteCheckSpec] = []
    seen_keys: Set[str] = set()
    for idx, sc in enumerate(site_checks):
        if type(sc) is not CprSliceSiteCheckSpec:
            raise CprDistortionQCError(f"site_checks[{idx}]: INVALID_TYPE")
        try:
            raw_sc = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                sc,
                _SITE_SPEC_FIELDS,
                label=f"site_checks[{idx}]",
                expected_type=CprSliceSiteCheckSpec,
            )
        except PhiF06GuardError as exc:
            raise CprDistortionQCError(str(exc)) from None
        sid = _ORIG_GUARD_ID(raw_sc["site_id"], f"site_checks[{idx}].site_id")
        skey = _ORIG_NORM_ID_KEY(sid)
        if skey in seen_keys:
            raise CprDistortionQCError("site_checks: DUPLICATE_SITE_ID")
        seen_keys.add(skey)
        clean_sites.append(
            CprSliceSiteCheckSpec(
                site_id=sid,
                site_point_lps=_require_exact_vec3(raw_sc["site_point_lps"], f"site_checks[{idx}].site_point_lps"),
                local_ridge_tangent_lps=_require_exact_vec3(
                    raw_sc["local_ridge_tangent_lps"],
                    f"site_checks[{idx}].local_ridge_tangent_lps",
                ),
                measured_buccolingual_width_mm=_require_exact_float(
                    raw_sc["measured_buccolingual_width_mm"],
                    f"site_checks[{idx}].measured_buccolingual_width_mm",
                ),
            )
        )

    sites_tuple = tuple(clean_sites)
    metrics = _ORIG_COMPUTE_CPR_METRICS(clean_curve, sites_tuple, clean_thresholds)

    qc = CprDistortionQC(
        case_id=clean_case_id,
        curve_spec=clean_curve,
        site_checks=sites_tuple,
        thresholds=clean_thresholds,
        n_control_points=metrics["n_control_points"],
        n_sites=metrics["n_sites"],
        curve_self_intersects=metrics["curve_self_intersects"],
        min_radius_of_curvature_mm=metrics["min_radius_of_curvature_mm"],
        caustic_safety_ratio=metrics["caustic_safety_ratio"],
        max_arch_kink_angle_deg=metrics["max_arch_kink_angle_deg"],
        max_out_of_plane_deviation_mm=metrics["max_out_of_plane_deviation_mm"],
        max_slice_obliquity_deg=metrics["max_slice_obliquity_deg"],
        max_width_exaggeration_pct=metrics["max_width_exaggeration_pct"],
        worst_true_corrected_width_mm=metrics["worst_true_corrected_width_mm"],
        segment_length_ratio=metrics["segment_length_ratio"],
        total_arch_length_mm=metrics["total_arch_length_mm"],
        per_site=metrics["per_site"],
        status=metrics["status"],
        passed=metrics["passed"],
        failure_reasons=metrics["failure_reasons"],
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        phi_free=True,
    )
    return qc


# Frozen field schemas & module-load identity pins for tamper/monkeypatch resistance.
_CURVE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprArchCurveSpec))
_SITE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprSliceSiteCheckSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprDistortionThresholds))
_SITE_RESULT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprSliceSiteResult))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprDistortionQC))

_ORIG_ASSERT_QC_INTEGRITY = _assert_qc_module_integrity
_ORIG_CLEAN_ZERO = _clean_zero
_ORIG_BTOL = _btol
_ORIG_FMATCH = _fmatch
_ORIG_COERCE_FINITE_FLOAT = _coerce_finite_float
_ORIG_REQUIRE_EXACT_FLOAT = _require_exact_float
_ORIG_REQUIRE_EXACT_INT = _require_exact_int
_ORIG_REQUIRE_EXACT_BOOL = _require_exact_bool
_ORIG_COERCE_VEC3 = _coerce_vec3
_ORIG_REQUIRE_EXACT_VEC3 = _require_exact_vec3
_ORIG_COERCE_CONTROL_POINTS = _coerce_control_points
_ORIG_DOT3 = _dot3
_ORIG_CROSS3 = _cross3
_ORIG_SAFE_UNIT3 = _safe_unit3
_ORIG_ORTHONORMAL_BASIS = _orthonormal_occlusal_basis
_ORIG_VALIDATE_CURVE_GEOM = _validate_curve_geometry_inputs
_ORIG_SEGMENTS_INTERSECT = _segments_intersect_2d
_ORIG_SEGMENTS_INTERSECT_EXACT = _segments_intersect_2d_exact
_ORIG_POINT_TO_SUBSEG_DIST = _point_to_subseg_dist_2d
_ORIG_NONLOCAL_SLAB_FOLDOVER = _nonlocal_slab_foldover
_ORIG_GUARD_ID = _guard_id
_ORIG_NORM_ID_KEY = _norm_id_key
_ORIG_COMPUTE_CPR_METRICS = _compute_cpr_metrics
_ORIG_EVALUATE_CPR_DISTORTION_QC = evaluate_cpr_distortion_qc
_ORIG_CURVE_SPEC_CLS = CprArchCurveSpec
_ORIG_SITE_SPEC_CLS = CprSliceSiteCheckSpec
_ORIG_THRESHOLDS_CLS = CprDistortionThresholds
_ORIG_SITE_RESULT_CLS = CprSliceSiteResult
_ORIG_QC_CLS = CprDistortionQC
_ORIG_CURVE_SPEC_POST_INIT = CprArchCurveSpec.__post_init__
_ORIG_SITE_SPEC_POST_INIT = CprSliceSiteCheckSpec.__post_init__
_ORIG_THRESHOLDS_POST_INIT = CprDistortionThresholds.__post_init__
_ORIG_SITE_RESULT_POST_INIT = CprSliceSiteResult.__post_init__
_ORIG_QC_POST_INIT = CprDistortionQC.__post_init__
_ORIG_VALIDATE_QC = CprDistortionQC.validate
