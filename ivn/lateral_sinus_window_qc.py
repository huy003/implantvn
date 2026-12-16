"""V2-162 (BSP-M4-10): Lateral Maxillary Sinus-Lift Osteotomy Window, PSAA Vessel
Clearance & Underwood Antral Septa Avoidance QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Pure Python + stdlib math/unicodedata/json (Python 3.9+ AST clean; zero GUI/Slicer/VTK imports).
- Strictly ``CBCT_LPS`` (mm), ``SE(3)`` rigid-motion invariant (``< 1e-11`` even at 1000+ mm shift),
  and permutation-invariant across vessels, obstacles, and polyline traversal direction.
- Exact continuous 3D segment-to-rounded-rectangle distance solver (NO vertex-only blind spots!).
- Zero hardcoded clinical or vendor defaults: every anatomical limit is caller-supplied.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` bound at module load
  (zero duplicated PHI/DICOM/F06 regexes).
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import unicodedata

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "ALLOWED_OBSTACLE_KINDS",
    "LATERAL_SINUS_WINDOW_FAILURE_REASONS",
    "LATERAL_SINUS_WINDOW_FAILURE_REASON_SET",
    "AntralSeptumObstacleSpec",
    "LateralSinusWindowError",
    "LateralSinusWindowQC",
    "LateralSinusWindowSpec",
    "LateralSinusWindowThresholds",
    "PsaaVesselCanalSpec",
    "evaluate_lateral_sinus_window_qc",
]

# Bind canonical zero-echo guards and stdlib primitives at module load so post-import
# monkeypatching on ivn.phi_f06_guard cannot weaken validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_validate_closed_failure_reasons = validate_closed_failure_reasons
_unicodedata_normalize = unicodedata.normalize
_json_dumps = json.dumps
_math_hypot = math.hypot
_math_isfinite = math.isfinite
_math_sqrt = math.sqrt
_MATH_PI = math.pi

ALLOWED_OBSTACLE_KINDS: FrozenSet[str] = frozenset(
    {
        "underwood_septum",
        "adjacent_tooth_root",
        "infraorbital_foramen",
    }
)

LATERAL_SINUS_WINDOW_FAILURE_REASONS: Tuple[str, ...] = (
    "WINDOW_WIDTH_OUT_OF_RANGE",
    "WINDOW_HEIGHT_OUT_OF_RANGE",
    "WINDOW_CORNER_RADIUS_TOO_SHARP",
    "INFERIOR_BORDER_HEIGHT_OUT_OF_RANGE",
    "PSAA_VESSEL_CLEARANCE_VIOLATION",
    "LARGE_PSAA_HEMORRHAGE_RISK",
    "ANTRAL_SEPTUM_INTERFERENCE",
    "ADJACENT_ROOT_CLEARANCE_VIOLATION",
    "LATERAL_WALL_TOO_THICK",
)
LATERAL_SINUS_WINDOW_FAILURE_REASON_SET: FrozenSet[str] = frozenset(
    LATERAL_SINUS_WINDOW_FAILURE_REASONS
)

_MAX_COORD_MM = 1.0e9
_MAX_DIM_MM = 1.0e6
_MAX_POLYLINE_POINTS = 4096
_MAX_VESSELS = 256
_MAX_OBSTACLES = 256
_COLLINEAR_PERP_MIN_NORM = 1.0e-6
_BOUNDARY_REL_TOL = 1.0e-9
_REVERIFY_REL_TOL = 1.0e-11
_KNOT_DEDUP_EPS = 1.0e-14
_BISECT_ITERS = 60


class LateralSinusWindowError(ValueError):
    """Fail-closed zero-echo error raised by lateral maxillary sinus-lift window QC."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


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
        raise LateralSinusWindowError(str(exc)) from None


def _canonical_id_key(value: str) -> str:
    """Canonical NFC/NFD/NFKC deduplication key."""
    return _unicodedata_normalize("NFKC", value).strip()


def _coerce_finite_float(value: object, label: str) -> float:
    if type(value) is bool or type(value) not in (int, float):
        raise LateralSinusWindowError(f"{label}: INVALID_NUMBER_TYPE")
    fval = float(value)
    if not _math_isfinite(fval):
        raise LateralSinusWindowError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(fval)


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not _math_isfinite(value):
        raise LateralSinusWindowError(f"{label}: INVALID_FLOAT")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise LateralSinusWindowError(f"{label}: INVALID_INT")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise LateralSinusWindowError(f"{label}: INVALID_BOOL")
    return value


def _coerce_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) not in (tuple, list) or len(value) != 3:
        raise LateralSinusWindowError(f"{label}: INVALID_VEC3")
    c0 = _coerce_finite_float(value[0], f"{label}[0]")
    c1 = _coerce_finite_float(value[1], f"{label}[1]")
    c2 = _coerce_finite_float(value[2], f"{label}[2]")
    if max_abs is not None and (abs(c0) > max_abs or abs(c1) > max_abs or abs(c2) > max_abs):
        raise LateralSinusWindowError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return (c0, c1, c2)


def _require_exact_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise LateralSinusWindowError(f"{label}: INVALID_VEC3")
    c0 = _require_exact_float(value[0], f"{label}[0]")
    c1 = _require_exact_float(value[1], f"{label}[1]")
    c2 = _require_exact_float(value[2], f"{label}[2]")
    if max_abs is not None and (abs(c0) > max_abs or abs(c1) > max_abs or abs(c2) > max_abs):
        raise LateralSinusWindowError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return (c0, c1, c2)


def _coerce_polyline(value: object, label: str) -> Tuple[Tuple[float, float, float], ...]:
    if type(value) not in (tuple, list):
        raise LateralSinusWindowError(f"{label}: INVALID_POLYLINE_TYPE")
    n_pts = len(value)
    if n_pts < 2 or n_pts > _MAX_POLYLINE_POINTS:
        raise LateralSinusWindowError(f"{label}: INVALID_POLYLINE_LENGTH")
    return tuple(_coerce_vec3(pt, f"{label}[{i}]", max_abs=_MAX_COORD_MM) for i, pt in enumerate(value))


def _require_exact_polyline(value: object, label: str) -> Tuple[Tuple[float, float, float], ...]:
    if type(value) is not tuple:
        raise LateralSinusWindowError(f"{label}: INVALID_POLYLINE_TYPE")
    n_pts = len(value)
    if n_pts < 2 or n_pts > _MAX_POLYLINE_POINTS:
        raise LateralSinusWindowError(f"{label}: INVALID_POLYLINE_LENGTH")
    return tuple(_require_exact_vec3(pt, f"{label}[{i}]", max_abs=_MAX_COORD_MM) for i, pt in enumerate(value))


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to overflow at 1e200 and underflow at 1e-320."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _math_isfinite(scale) or scale == 0.0:
        raise LateralSinusWindowError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = _math_hypot(sx, sy, sz)
    if not _math_isfinite(norm) or norm == 0.0:
        raise LateralSinusWindowError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (_math_isfinite(ux) and _math_isfinite(uy) and _math_isfinite(uz)):
        raise LateralSinusWindowError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _build_window_frame(
    buccal_normal_lps: Tuple[float, float, float],
    superior_dir_lps: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Construct right-handed orthonormal window frame ``(mesiodistal, superior, buccal)``."""
    b_hat = _safe_unit3(buccal_normal_lps, "buccal_normal_lps")
    s_raw = _safe_unit3(superior_dir_lps, "superior_dir_lps")
    proj = _dot3(s_raw, b_hat)
    s_perp = (
        s_raw[0] - proj * b_hat[0],
        s_raw[1] - proj * b_hat[1],
        s_raw[2] - proj * b_hat[2],
    )
    perp_norm = _math_hypot(s_perp[0], s_perp[1], s_perp[2])
    if not _math_isfinite(perp_norm) or perp_norm < _COLLINEAR_PERP_MIN_NORM:
        raise LateralSinusWindowError("window: COLLINEAR_WINDOW_AXES")
    s_hat = _safe_unit3(s_perp, "superior_dir_lps")
    m_hat = _safe_unit3(_cross3(s_hat, b_hat), "mesiodistal_dir_lps")
    return (m_hat, s_hat, b_hat)


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


# ---------------------------------------------------------------------------
# Exact continuous 3D segment-to-rounded-rectangle distance solver
# ---------------------------------------------------------------------------


def _point_to_rounded_rect_dist(
    x: float,
    y: float,
    z: float,
    core_hx: float,
    core_hy: float,
    corner_r: float,
) -> float:
    """Exact 3D Euclidean distance from local point ``(x, y, z)`` to rounded rectangle in ``z=0``."""
    qx = max(0.0, abs(x) - core_hx)
    qy = max(0.0, abs(y) - core_hy)
    d_xy = max(0.0, _math_hypot(qx, qy) - corner_r)
    return _math_hypot(d_xy, z)


def _segment_to_rounded_rect_dist_local(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    half_w: float,
    half_h: float,
    corner_r: float,
) -> float:
    """Exact continuous 3D distance from segment ``[p0, p1]`` to rounded rectangle in ``z=0``.

    The rounded rectangle is the Minkowski sum of the inner core rectangle
    ``[-core_hx, core_hx] x [-core_hy, core_hy] x {0}`` with a 2D disk of radius
    ``corner_r``. Because the patch is closed and convex, ``t -> dist(p(t), patch)^2``
    is convex on ``[0, 1]``. Splitting ``[0, 1]`` at all plane/edge/core/arc knots yields
    smooth sub-intervals where every region is solved either in exact closed form (interior,
    straight edges, ``r=0`` corners) or by 60-step bisection on the exact monotone
    analytical derivative (``r>0`` rounded corners), achieving ``< 1e-14`` accuracy with
    zero vertex-only blind spots.
    """
    # Canonicalize endpoint order so polyline reversal is bit-identical.
    if p1 < p0:
        a_pt, b_pt = p1, p0
    else:
        a_pt, b_pt = p0, p1

    ax, ay, az = a_pt
    dx = b_pt[0] - ax
    dy = b_pt[1] - ay
    dz = b_pt[2] - az

    core_hx = max(0.0, half_w - corner_r)
    core_hy = max(0.0, half_h - corner_r)

    if dx == 0.0 and dy == 0.0 and dz == 0.0:
        return _clean_zero(_point_to_rounded_rect_dist(ax, ay, az, core_hx, core_hy, corner_r))

    knots: List[float] = [0.0, 1.0]

    def _add_knot(t_val: float) -> None:
        if 0.0 < t_val < 1.0 and _math_isfinite(t_val):
            knots.append(t_val)

    # Plane z = 0 crossing
    if dz != 0.0:
        _add_knot(-az / dz)

    # Core and outer x-boundary crossings
    if dx != 0.0:
        for xb in (-half_w, -core_hx, core_hx, half_w):
            _add_knot((xb - ax) / dx)

    # Core and outer y-boundary crossings
    if dy != 0.0:
        for yb in (-half_h, -core_hy, core_hy, half_h):
            _add_knot((yb - ay) / dy)

    # Corner-arc crossings and closest-approach knots for all 4 corner centers
    q2 = dx * dx + dy * dy
    if q2 > 0.0:
        xs = (-core_hx, core_hx) if core_hx > 0.0 else (0.0,)
        ys = (-core_hy, core_hy) if core_hy > 0.0 else (0.0,)
        r_sq = corner_r * corner_r
        for cx in xs:
            u0 = ax - cx
            for cy in ys:
                v0 = ay - cy
                q1 = u0 * dx + v0 * dy
                _add_knot(-q1 / q2)
                if corner_r > 0.0:
                    q0 = u0 * u0 + v0 * v0 - r_sq
                    disc = q1 * q1 - q2 * q0
                    if disc >= 0.0:
                        s_disc = _math_sqrt(disc)
                        _add_knot((-q1 - s_disc) / q2)
                        _add_knot((-q1 + s_disc) / q2)

    knots.sort()
    unique_knots: List[float] = [knots[0]]
    for tk in knots[1:]:
        if tk - unique_knots[-1] > _KNOT_DEDUP_EPS:
            unique_knots.append(tk)
    if unique_knots[-1] != 1.0:
        unique_knots[-1] = 1.0

    def _eval_t(t_val: float) -> float:
        return _point_to_rounded_rect_dist(
            ax + t_val * dx,
            ay + t_val * dy,
            az + t_val * dz,
            core_hx,
            core_hy,
            corner_r,
        )

    best = _eval_t(0.0)
    for tk in unique_knots[1:]:
        d_k = _eval_t(tk)
        if d_k < best:
            best = d_k
    if best == 0.0:
        return 0.0

    # Solve each smooth open sub-interval (t_lo, t_hi).
    for idx in range(len(unique_knots) - 1):
        t_lo = unique_knots[idx]
        t_hi = unique_knots[idx + 1]
        t_mid = 0.5 * (t_lo + t_hi)
        xm = ax + t_mid * dx
        ym = ay + t_mid * dy

        qxm = max(0.0, abs(xm) - core_hx)
        qym = max(0.0, abs(ym) - core_hy)
        rho_m = _math_hypot(qxm, qym)
        if rho_m <= corner_r:
            # Inside rounded rectangle footprint: h(t) = |z(t)| is linear (z=0 already a knot).
            continue

        abs_xm = abs(xm)
        abs_ym = abs(ym)

        if abs_xm <= core_hx:
            # Top or bottom straight edge region: exact quadratic minimum.
            ey = half_h if ym > 0.0 else -half_h
            denom = dy * dy + dz * dz
            if denom > 0.0:
                t_star = -((ay - ey) * dy + az * dz) / denom
                if t_lo < t_star < t_hi:
                    d_s = _eval_t(t_star)
                    if d_s < best:
                        best = d_s
            continue

        if abs_ym <= core_hy:
            # Left or right straight edge region: exact quadratic minimum.
            ex = half_w if xm > 0.0 else -half_w
            denom = dx * dx + dz * dz
            if denom > 0.0:
                t_star = -((ax - ex) * dx + az * dz) / denom
                if t_lo < t_star < t_hi:
                    d_s = _eval_t(t_star)
                    if d_s < best:
                        best = d_s
            continue

        # Outer corner region: abs(x) > core_hx, abs(y) > core_hy, rho(t) > corner_r.
        cx = core_hx if xm > 0.0 else -core_hx
        cy = core_hy if ym > 0.0 else -core_hy

        if corner_r == 0.0:
            denom = dx * dx + dy * dy + dz * dz
            if denom > 0.0:
                t_star = -((ax - cx) * dx + (ay - cy) * dy + az * dz) / denom
                if t_lo < t_star < t_hi:
                    d_s = _eval_t(t_star)
                    if d_s < best:
                        best = d_s
            continue

        def _half_deriv(t_val: float) -> float:
            ux = (ax + t_val * dx) - cx
            uy = (ay + t_val * dy) - cy
            zt = az + t_val * dz
            rho = _math_hypot(ux, uy)
            if rho <= corner_r:
                # Right/left limit as rho -> corner_r+: (1 - r/rho) -> 0.
                return zt * dz
            return (1.0 - corner_r / rho) * (ux * dx + uy * dy) + zt * dz

        g_lo = _half_deriv(t_lo)
        g_hi = _half_deriv(t_hi)
        if g_lo < 0.0 < g_hi:
            lo = t_lo
            hi = t_hi
            for _ in range(_BISECT_ITERS):
                mid = 0.5 * (lo + hi)
                if _half_deriv(mid) < 0.0:
                    lo = mid
                else:
                    hi = mid
            t_star = 0.5 * (lo + hi)
            d_s = _eval_t(t_star)
            if d_s < best:
                best = d_s

    return _clean_zero(best)


def _polyline_to_rounded_rect_dist(
    points_lps: Tuple[Tuple[float, float, float], ...],
    center_lps: Tuple[float, float, float],
    m_hat: Tuple[float, float, float],
    s_hat: Tuple[float, float, float],
    b_hat: Tuple[float, float, float],
    half_w: float,
    half_h: float,
    corner_r: float,
) -> float:
    """Minimum exact continuous 3D distance from a polyline in ``CBCT_LPS`` to the window patch."""
    local_pts: List[Tuple[float, float, float]] = []
    for pt in points_lps:
        rel = _sub3(pt, center_lps)
        local_pts.append((_dot3(rel, m_hat), _dot3(rel, s_hat), _dot3(rel, b_hat)))

    min_d = math.inf
    for idx in range(len(local_pts) - 1):
        seg_d = _segment_to_rounded_rect_dist_local(
            local_pts[idx],
            local_pts[idx + 1],
            half_w,
            half_h,
            corner_r,
        )
        if seg_d < min_d:
            min_d = seg_d
            if min_d == 0.0:
                return 0.0
    return _clean_zero(min_d)


# ---------------------------------------------------------------------------
# Frozen dataclasses (ZERO hardcoded clinical/vendor defaults)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LateralSinusWindowSpec:
    """Planned lateral maxillary sinus-lift Caldwell-Luc osteotomy window in ``CBCT_LPS``."""

    window_id: str
    center_lps: Tuple[float, float, float]
    buccal_normal_lps: Tuple[float, float, float]
    superior_dir_lps: Tuple[float, float, float]
    width_mm: float
    height_mm: float
    corner_radius_mm: float
    lateral_wall_thickness_mm: float
    sinus_floor_plane_point_lps: Tuple[float, float, float]

    def __post_init__(self) -> None:
        if type(self) is not LateralSinusWindowSpec:
            raise LateralSinusWindowError("window: SUBCLASS_FORBIDDEN")
        wid = _guard_identifier(self.window_id, "window_id")
        ctr = _coerce_vec3(self.center_lps, "center_lps", max_abs=_MAX_COORD_MM)
        # Direction vectors remain unbounded so 1e200 and 1e-320 inputs normalize safely.
        bn = _coerce_vec3(self.buccal_normal_lps, "buccal_normal_lps", max_abs=None)
        sd = _coerce_vec3(self.superior_dir_lps, "superior_dir_lps", max_abs=None)
        w = _coerce_finite_float(self.width_mm, "width_mm")
        h = _coerce_finite_float(self.height_mm, "height_mm")
        r = _coerce_finite_float(self.corner_radius_mm, "corner_radius_mm")
        wall = _coerce_finite_float(self.lateral_wall_thickness_mm, "lateral_wall_thickness_mm")
        floor_pt = _coerce_vec3(
            self.sinus_floor_plane_point_lps,
            "sinus_floor_plane_point_lps",
            max_abs=_MAX_COORD_MM,
        )
        object.__setattr__(self, "window_id", wid)
        object.__setattr__(self, "center_lps", ctr)
        object.__setattr__(self, "buccal_normal_lps", bn)
        object.__setattr__(self, "superior_dir_lps", sd)
        object.__setattr__(self, "width_mm", w)
        object.__setattr__(self, "height_mm", h)
        object.__setattr__(self, "corner_radius_mm", r)
        object.__setattr__(self, "lateral_wall_thickness_mm", wall)
        object.__setattr__(self, "sinus_floor_plane_point_lps", floor_pt)
        _validate_window_spec_raw(self)

    def validate(self) -> None:
        _validate_window_spec_raw(self)

    def orthonormal_frame(
        self,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        raw = _validate_window_spec_raw(self)
        return _build_window_frame(raw["buccal_normal_lps"], raw["superior_dir_lps"])


@dataclass(frozen=True)
class PsaaVesselCanalSpec:
    """Posterior Superior Alveolar Artery (PSAA) canal polyline in ``CBCT_LPS``."""

    vessel_id: str
    points_lps: Tuple[Tuple[float, float, float], ...]
    vessel_diameter_mm: float
    is_intraosseous: bool = True

    def __post_init__(self) -> None:
        if type(self) is not PsaaVesselCanalSpec:
            raise LateralSinusWindowError("psaa_vessel: SUBCLASS_FORBIDDEN")
        vid = _guard_identifier(self.vessel_id, "vessel_id")
        pts = _coerce_polyline(self.points_lps, "points_lps")
        diam = _coerce_finite_float(self.vessel_diameter_mm, "vessel_diameter_mm")
        intra = _require_exact_bool(self.is_intraosseous, "is_intraosseous")
        object.__setattr__(self, "vessel_id", vid)
        object.__setattr__(self, "points_lps", pts)
        object.__setattr__(self, "vessel_diameter_mm", diam)
        object.__setattr__(self, "is_intraosseous", intra)
        _validate_vessel_spec_raw(self)

    def validate(self) -> None:
        _validate_vessel_spec_raw(self)


@dataclass(frozen=True)
class AntralSeptumObstacleSpec:
    """Underwood antral septum, adjacent tooth root, or infraorbital foramen obstacle."""

    septum_id: str
    obstacle_kind: str
    points_lps: Tuple[Tuple[float, float, float], ...]
    safety_radius_mm: float

    def __post_init__(self) -> None:
        if type(self) is not AntralSeptumObstacleSpec:
            raise LateralSinusWindowError("obstacle: SUBCLASS_FORBIDDEN")
        sid = _guard_identifier(self.septum_id, "septum_id")
        if type(self.obstacle_kind) is not str or self.obstacle_kind not in ALLOWED_OBSTACLE_KINDS:
            raise LateralSinusWindowError("obstacle_kind: INVALID_OBSTACLE_KIND")
        pts = _coerce_polyline(self.points_lps, "points_lps")
        rad = _coerce_finite_float(self.safety_radius_mm, "safety_radius_mm")
        object.__setattr__(self, "septum_id", sid)
        object.__setattr__(self, "obstacle_kind", self.obstacle_kind)
        object.__setattr__(self, "points_lps", pts)
        object.__setattr__(self, "safety_radius_mm", rad)
        _validate_obstacle_spec_raw(self)

    def validate(self) -> None:
        _validate_obstacle_spec_raw(self)


@dataclass(frozen=True)
class LateralSinusWindowThresholds:
    """Caller-supplied clinician QC thresholds (zero hardcoded defaults)."""

    min_window_width_mm: float
    max_window_width_mm: float
    min_window_height_mm: float
    max_window_height_mm: float
    min_corner_radius_mm: float
    min_inferior_border_above_floor_mm: float
    max_inferior_border_above_floor_mm: float
    min_psaa_clearance_mm: float
    max_safe_unmanaged_psaa_diameter_mm: float
    min_septum_and_root_clearance_mm: float
    max_lateral_wall_thickness_mm: float

    def __post_init__(self) -> None:
        if type(self) is not LateralSinusWindowThresholds:
            raise LateralSinusWindowError("thresholds: SUBCLASS_FORBIDDEN")
        for fname in _THRESHOLDS_FIELDS:
            val = _coerce_finite_float(object.__getattribute__(self, fname), fname)
            object.__setattr__(self, fname, val)
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


@dataclass(frozen=True)
class LateralSinusWindowQC:
    """Self-verifying lateral maxillary sinus-lift osteotomy window & PSAA clearance QC report."""

    case_id: str
    window: LateralSinusWindowSpec
    psaa_vessels: Tuple[PsaaVesselCanalSpec, ...]
    obstacles: Tuple[AntralSeptumObstacleSpec, ...]
    thresholds: LateralSinusWindowThresholds
    window_area_mm2: float
    inferior_border_height_above_floor_mm: float
    min_psaa_clearance_mm: Optional[float]
    max_psaa_diameter_mm: Optional[float]
    min_septum_clearance_mm: Optional[float]
    min_root_clearance_mm: Optional[float]
    min_foramen_clearance_mm: Optional[float]
    n_psaa_vessels: int
    n_obstacles: int
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        if type(self) is not LateralSinusWindowQC:
            raise LateralSinusWindowError("lateral_sinus_window_qc: SUBCLASS_FORBIDDEN")
        LateralSinusWindowQC.validate(self)

    def validate(self) -> None:
        try:
            raw = _validate_strict_dataclass_dict(
                self,
                _QC_FIELDS,
                label="lateral_sinus_window_qc",
                expected_type=LateralSinusWindowQC,
            )
        except PhiF06GuardError as exc:
            raise LateralSinusWindowError(str(exc)) from None

        _guard_identifier(raw["case_id"], "case_id")
        win_raw = _validate_window_spec_raw(raw["window"])
        th_raw = _validate_thresholds_raw(raw["thresholds"])

        raw_vessels = raw["psaa_vessels"]
        if type(raw_vessels) is not tuple or len(raw_vessels) > _MAX_VESSELS:
            raise LateralSinusWindowError("psaa_vessels: INVALID_TUPLE_OR_EXCEEDS_MAX")
        vessels_raw: List[Dict[str, Any]] = []
        seen_vessel_ids: Set[str] = set()
        for v_item in raw_vessels:
            vd = _validate_vessel_spec_raw(v_item)
            ckey = _canonical_id_key(vd["vessel_id"])
            if ckey in seen_vessel_ids:
                raise LateralSinusWindowError("psaa_vessels: DUPLICATE_VESSEL_ID")
            seen_vessel_ids.add(ckey)
            vessels_raw.append(vd)

        raw_obstacles = raw["obstacles"]
        if type(raw_obstacles) is not tuple or len(raw_obstacles) > _MAX_OBSTACLES:
            raise LateralSinusWindowError("obstacles: INVALID_TUPLE_OR_EXCEEDS_MAX")
        obstacles_raw: List[Dict[str, Any]] = []
        seen_obstacle_ids: Set[str] = set()
        for o_item in raw_obstacles:
            od = _validate_obstacle_spec_raw(o_item)
            ckey = _canonical_id_key(od["septum_id"])
            if ckey in seen_obstacle_ids:
                raise LateralSinusWindowError("obstacles: DUPLICATE_SEPTUM_ID")
            seen_obstacle_ids.add(ckey)
            obstacles_raw.append(od)

        area = _require_exact_float(raw["window_area_mm2"], "window_area_mm2")
        inf_h = _require_exact_float(
            raw["inferior_border_height_above_floor_mm"],
            "inferior_border_height_above_floor_mm",
        )
        n_v = _require_exact_int(raw["n_psaa_vessels"], "n_psaa_vessels")
        n_o = _require_exact_int(raw["n_obstacles"], "n_obstacles")

        try:
            reasons = _validate_closed_failure_reasons(
                raw["failure_reasons"],
                LATERAL_SINUS_WINDOW_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise LateralSinusWindowError(str(exc)) from None

        status = raw["status"]
        if type(status) is not str or status not in ("PASS", "FAIL"):
            raise LateralSinusWindowError("status: INVALID_STATUS")
        passed = _require_exact_bool(raw["passed"], "passed")

        if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
            raise LateralSinusWindowError("frame: MUST_BE_CBCT_LPS")
        if type(raw["units"]) is not str or raw["units"] != "mm":
            raise LateralSinusWindowError("units: MUST_BE_MM")
        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise LateralSinusWindowError("evidence_tier: MUST_BE_ESTIMATED")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise LateralSinusWindowError("review_mode: MUST_BE_DRAFT_AI")
        if raw["requires_doctor_confirmation"] is not True:
            raise LateralSinusWindowError("requires_doctor_confirmation: MUST_BE_TRUE")

        # Full independent recomputation from persisted specs defeats forged PASS,
        # dataclasses.replace, metric nudging, or dropped-vessel/obstacle attacks.
        exp = _compute_qc_core(win_raw, vessels_raw, obstacles_raw, th_raw)

        if n_v != exp["n_psaa_vessels"] or n_o != exp["n_obstacles"]:
            raise LateralSinusWindowError("counts: MISMATCH_RECOMPUTED")
        if not _float_matches(area, exp["window_area_mm2"]):
            raise LateralSinusWindowError("window_area_mm2: MISMATCH_RECOMPUTED")
        if not _float_matches(inf_h, exp["inferior_border_height_above_floor_mm"]):
            raise LateralSinusWindowError("inferior_border_height_above_floor_mm: MISMATCH_RECOMPUTED")

        for opt_key in (
            "min_psaa_clearance_mm",
            "max_psaa_diameter_mm",
            "min_septum_clearance_mm",
            "min_root_clearance_mm",
            "min_foramen_clearance_mm",
        ):
            actual_val = raw[opt_key]
            exp_val = exp[opt_key]
            if exp_val is None:
                if actual_val is not None:
                    raise LateralSinusWindowError(f"{opt_key}: MUST_BE_NONE")
            else:
                af = _require_exact_float(actual_val, opt_key)
                if not _float_matches(af, exp_val):
                    raise LateralSinusWindowError(f"{opt_key}: MISMATCH_RECOMPUTED")

        if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
            raise LateralSinusWindowError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    def to_dict(self) -> Dict[str, Any]:
        LateralSinusWindowQC.validate(self)
        raw = object.__getattribute__(self, "__dict__")
        win = object.__getattribute__(raw["window"], "__dict__")
        th = object.__getattribute__(raw["thresholds"], "__dict__")
        payload: Dict[str, Any] = {
            "case_id": raw["case_id"],
            "window_id": win["window_id"],
            "width_mm": win["width_mm"],
            "height_mm": win["height_mm"],
            "corner_radius_mm": win["corner_radius_mm"],
            "lateral_wall_thickness_mm": win["lateral_wall_thickness_mm"],
            "window_area_mm2": raw["window_area_mm2"],
            "inferior_border_height_above_floor_mm": raw["inferior_border_height_above_floor_mm"],
            "min_psaa_clearance_mm": raw["min_psaa_clearance_mm"],
            "max_psaa_diameter_mm": raw["max_psaa_diameter_mm"],
            "min_septum_clearance_mm": raw["min_septum_clearance_mm"],
            "min_root_clearance_mm": raw["min_root_clearance_mm"],
            "min_foramen_clearance_mm": raw["min_foramen_clearance_mm"],
            "n_psaa_vessels": raw["n_psaa_vessels"],
            "n_obstacles": raw["n_obstacles"],
            "status": raw["status"],
            "passed": raw["passed"],
            "failure_reasons": list(raw["failure_reasons"]),
            "thresholds": {k: th[k] for k in sorted(_THRESHOLDS_FIELDS)},
            "frame": raw["frame"],
            "units": raw["units"],
            "evidence_tier": raw["evidence_tier"],
            "review_mode": raw["review_mode"],
            "requires_doctor_confirmation": raw["requires_doctor_confirmation"],
        }
        try:
            _validate_clean_nested_payload(
                payload,
                allow_dicom_geometry_keys=False,
                allow_iso_utc=False,
            )
        except PhiF06GuardError as exc:
            raise LateralSinusWindowError(str(exc)) from None
        try:
            _json_dumps(payload, allow_nan=False, ensure_ascii=False)
        except (TypeError, ValueError):
            raise LateralSinusWindowError("payload: JSON_SERIALIZATION_FAILED") from None
        return payload


# Bind exact dataclass field sets at module load.
_WINDOW_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(LateralSinusWindowSpec))
_VESSEL_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PsaaVesselCanalSpec))
_OBSTACLE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(AntralSeptumObstacleSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(LateralSinusWindowThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(LateralSinusWindowQC))


def _validate_window_spec_raw(inst: object) -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            inst,
            _WINDOW_FIELDS,
            label="window",
            expected_type=LateralSinusWindowSpec,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowError(str(exc)) from None

    _guard_identifier(raw["window_id"], "window_id")
    _require_exact_vec3(raw["center_lps"], "center_lps", max_abs=_MAX_COORD_MM)
    bn = _require_exact_vec3(raw["buccal_normal_lps"], "buccal_normal_lps", max_abs=None)
    sd = _require_exact_vec3(raw["superior_dir_lps"], "superior_dir_lps", max_abs=None)
    _build_window_frame(bn, sd)

    w = _require_exact_float(raw["width_mm"], "width_mm")
    h = _require_exact_float(raw["height_mm"], "height_mm")
    r = _require_exact_float(raw["corner_radius_mm"], "corner_radius_mm")
    wall = _require_exact_float(raw["lateral_wall_thickness_mm"], "lateral_wall_thickness_mm")
    _require_exact_vec3(raw["sinus_floor_plane_point_lps"], "sinus_floor_plane_point_lps", max_abs=_MAX_COORD_MM)

    if w <= 0.0 or w > _MAX_DIM_MM:
        raise LateralSinusWindowError("width_mm: OUT_OF_DOMAIN")
    if h <= 0.0 or h > _MAX_DIM_MM:
        raise LateralSinusWindowError("height_mm: OUT_OF_DOMAIN")
    if r < 0.0 or 2.0 * r > min(w, h):
        raise LateralSinusWindowError("corner_radius_mm: EXCEEDS_HALF_MIN_DIMENSION")
    if wall <= 0.0 or wall > _MAX_DIM_MM:
        raise LateralSinusWindowError("lateral_wall_thickness_mm: OUT_OF_DOMAIN")
    return raw


def _validate_vessel_spec_raw(inst: object) -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            inst,
            _VESSEL_FIELDS,
            label="psaa_vessel",
            expected_type=PsaaVesselCanalSpec,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowError(str(exc)) from None

    _guard_identifier(raw["vessel_id"], "vessel_id")
    _require_exact_polyline(raw["points_lps"], "points_lps")
    diam = _require_exact_float(raw["vessel_diameter_mm"], "vessel_diameter_mm")
    if diam <= 0.0 or diam > _MAX_DIM_MM:
        raise LateralSinusWindowError("vessel_diameter_mm: OUT_OF_DOMAIN")
    _require_exact_bool(raw["is_intraosseous"], "is_intraosseous")
    return raw


def _validate_obstacle_spec_raw(inst: object) -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            inst,
            _OBSTACLE_FIELDS,
            label="obstacle",
            expected_type=AntralSeptumObstacleSpec,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowError(str(exc)) from None

    _guard_identifier(raw["septum_id"], "septum_id")
    kind = raw["obstacle_kind"]
    if type(kind) is not str or kind not in ALLOWED_OBSTACLE_KINDS:
        raise LateralSinusWindowError("obstacle_kind: INVALID_OBSTACLE_KIND")
    _require_exact_polyline(raw["points_lps"], "points_lps")
    rad = _require_exact_float(raw["safety_radius_mm"], "safety_radius_mm")
    if rad < 0.0 or rad > _MAX_DIM_MM:
        raise LateralSinusWindowError("safety_radius_mm: OUT_OF_DOMAIN")
    return raw


def _validate_thresholds_raw(inst: object) -> Dict[str, Any]:
    try:
        raw = _validate_strict_dataclass_dict(
            inst,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=LateralSinusWindowThresholds,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowError(str(exc)) from None

    vals: Dict[str, float] = {}
    for fname in _THRESHOLDS_FIELDS:
        vals[fname] = _require_exact_float(raw[fname], fname)

    if vals["min_window_width_mm"] <= 0.0 or vals["max_window_width_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowError("window_width_thresholds: OUT_OF_DOMAIN")
    if vals["min_window_width_mm"] > vals["max_window_width_mm"]:
        raise LateralSinusWindowError("window_width_thresholds: MIN_EXCEEDS_MAX")

    if vals["min_window_height_mm"] <= 0.0 or vals["max_window_height_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowError("window_height_thresholds: OUT_OF_DOMAIN")
    if vals["min_window_height_mm"] > vals["max_window_height_mm"]:
        raise LateralSinusWindowError("window_height_thresholds: MIN_EXCEEDS_MAX")

    if vals["min_corner_radius_mm"] < 0.0 or vals["min_corner_radius_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowError("min_corner_radius_mm: OUT_OF_DOMAIN")

    if (
        vals["min_inferior_border_above_floor_mm"] < 0.0
        or vals["max_inferior_border_above_floor_mm"] > _MAX_DIM_MM
    ):
        raise LateralSinusWindowError("inferior_border_thresholds: OUT_OF_DOMAIN")
    if vals["min_inferior_border_above_floor_mm"] > vals["max_inferior_border_above_floor_mm"]:
        raise LateralSinusWindowError("inferior_border_thresholds: MIN_EXCEEDS_MAX")

    if vals["min_psaa_clearance_mm"] < 0.0 or vals["min_psaa_clearance_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowError("min_psaa_clearance_mm: OUT_OF_DOMAIN")

    if (
        vals["max_safe_unmanaged_psaa_diameter_mm"] <= 0.0
        or vals["max_safe_unmanaged_psaa_diameter_mm"] > _MAX_DIM_MM
    ):
        raise LateralSinusWindowError("max_safe_unmanaged_psaa_diameter_mm: OUT_OF_DOMAIN")

    if (
        vals["min_septum_and_root_clearance_mm"] < 0.0
        or vals["min_septum_and_root_clearance_mm"] > _MAX_DIM_MM
    ):
        raise LateralSinusWindowError("min_septum_and_root_clearance_mm: OUT_OF_DOMAIN")

    if (
        vals["max_lateral_wall_thickness_mm"] <= 0.0
        or vals["max_lateral_wall_thickness_mm"] > _MAX_DIM_MM
    ):
        raise LateralSinusWindowError("max_lateral_wall_thickness_mm: OUT_OF_DOMAIN")

    return raw


def _compute_qc_core(
    win_raw: Dict[str, Any],
    vessels_raw: Sequence[Dict[str, Any]],
    obstacles_raw: Sequence[Dict[str, Any]],
    th_raw: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministic, SE(3)-invariant and permutation-invariant core QC computation."""
    center = win_raw["center_lps"]
    m_hat, s_hat, b_hat = _build_window_frame(
        win_raw["buccal_normal_lps"],
        win_raw["superior_dir_lps"],
    )
    w = win_raw["width_mm"]
    h = win_raw["height_mm"]
    r = win_raw["corner_radius_mm"]
    wall = win_raw["lateral_wall_thickness_mm"]
    floor_pt = win_raw["sinus_floor_plane_point_lps"]

    half_w = 0.5 * w
    half_h = 0.5 * h
    window_area = _clean_zero(w * h - (4.0 - _MATH_PI) * r * r)
    inferior_h = _clean_zero(_dot3(_sub3(center, floor_pt), s_hat) - half_h)

    min_psaa_clr: Optional[float] = None
    max_psaa_diam: Optional[float] = None
    psaa_clearance_violated = False
    large_psaa_hemorrhage_risk = False

    psaa_clr_thr = th_raw["min_psaa_clearance_mm"]
    psaa_clr_tol = _btol(psaa_clr_thr)
    psaa_diam_thr = th_raw["max_safe_unmanaged_psaa_diameter_mm"]
    psaa_diam_tol = _btol(psaa_diam_thr)

    for vd in vessels_raw:
        dist = _polyline_to_rounded_rect_dist(
            vd["points_lps"],
            center,
            m_hat,
            s_hat,
            b_hat,
            half_w,
            half_h,
            r,
        )
        diam = vd["vessel_diameter_mm"]
        clearance = _clean_zero(dist - 0.5 * diam)
        if min_psaa_clr is None or clearance < min_psaa_clr:
            min_psaa_clr = clearance
        if max_psaa_diam is None or diam > max_psaa_diam:
            max_psaa_diam = diam
        if clearance < psaa_clr_thr - psaa_clr_tol:
            psaa_clearance_violated = True
            if diam > psaa_diam_thr + psaa_diam_tol:
                large_psaa_hemorrhage_risk = True

    min_septum_clr: Optional[float] = None
    min_root_clr: Optional[float] = None
    min_foramen_clr: Optional[float] = None

    for od in obstacles_raw:
        dist = _polyline_to_rounded_rect_dist(
            od["points_lps"],
            center,
            m_hat,
            s_hat,
            b_hat,
            half_w,
            half_h,
            r,
        )
        clearance = _clean_zero(dist - od["safety_radius_mm"])
        kind = od["obstacle_kind"]
        if kind == "underwood_septum":
            if min_septum_clr is None or clearance < min_septum_clr:
                min_septum_clr = clearance
        elif kind == "adjacent_tooth_root":
            if min_root_clr is None or clearance < min_root_clr:
                min_root_clr = clearance
        elif kind == "infraorbital_foramen":
            if min_foramen_clr is None or clearance < min_foramen_clr:
                min_foramen_clr = clearance

    reasons: List[str] = []
    if (
        w < th_raw["min_window_width_mm"] - _btol(th_raw["min_window_width_mm"])
        or w > th_raw["max_window_width_mm"] + _btol(th_raw["max_window_width_mm"])
    ):
        reasons.append("WINDOW_WIDTH_OUT_OF_RANGE")

    if (
        h < th_raw["min_window_height_mm"] - _btol(th_raw["min_window_height_mm"])
        or h > th_raw["max_window_height_mm"] + _btol(th_raw["max_window_height_mm"])
    ):
        reasons.append("WINDOW_HEIGHT_OUT_OF_RANGE")

    if r < th_raw["min_corner_radius_mm"] - _btol(th_raw["min_corner_radius_mm"]):
        reasons.append("WINDOW_CORNER_RADIUS_TOO_SHARP")

    if (
        inferior_h
        < th_raw["min_inferior_border_above_floor_mm"]
        - _btol(th_raw["min_inferior_border_above_floor_mm"])
        or inferior_h
        > th_raw["max_inferior_border_above_floor_mm"]
        + _btol(th_raw["max_inferior_border_above_floor_mm"])
    ):
        reasons.append("INFERIOR_BORDER_HEIGHT_OUT_OF_RANGE")

    if psaa_clearance_violated:
        reasons.append("PSAA_VESSEL_CLEARANCE_VIOLATION")

    if large_psaa_hemorrhage_risk:
        reasons.append("LARGE_PSAA_HEMORRHAGE_RISK")

    obs_thr = th_raw["min_septum_and_root_clearance_mm"]
    obs_tol = _btol(obs_thr)
    if min_septum_clr is not None and min_septum_clr < obs_thr - obs_tol:
        reasons.append("ANTRAL_SEPTUM_INTERFERENCE")

    if (min_root_clr is not None and min_root_clr < obs_thr - obs_tol) or (
        min_foramen_clr is not None and min_foramen_clr < obs_thr - obs_tol
    ):
        reasons.append("ADJACENT_ROOT_CLEARANCE_VIOLATION")

    if wall > th_raw["max_lateral_wall_thickness_mm"] + _btol(th_raw["max_lateral_wall_thickness_mm"]):
        reasons.append("LATERAL_WALL_TOO_THICK")

    failure_reasons = tuple(reasons)
    passed = len(failure_reasons) == 0
    return {
        "window_area_mm2": window_area,
        "inferior_border_height_above_floor_mm": inferior_h,
        "min_psaa_clearance_mm": min_psaa_clr,
        "max_psaa_diameter_mm": max_psaa_diam,
        "min_septum_clearance_mm": min_septum_clr,
        "min_root_clearance_mm": min_root_clr,
        "min_foramen_clearance_mm": min_foramen_clr,
        "n_psaa_vessels": len(vessels_raw),
        "n_obstacles": len(obstacles_raw),
        "failure_reasons": failure_reasons,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def evaluate_lateral_sinus_window_qc(
    window: LateralSinusWindowSpec,
    *,
    psaa_vessels: Sequence[PsaaVesselCanalSpec] = (),
    obstacles: Sequence[AntralSeptumObstacleSpec] = (),
    thresholds: LateralSinusWindowThresholds,
    case_id: str = "LSW-16",
) -> LateralSinusWindowQC:
    """Evaluate a planned lateral maxillary sinus-lift osteotomy window against PSAA vessels,
    Underwood antral septa, adjacent tooth roots, infraorbital foramen, and anatomical bounds.
    """
    clean_case_id = _guard_identifier(case_id, "case_id")
    win_raw = _validate_window_spec_raw(window)
    th_raw = _validate_thresholds_raw(thresholds)

    if type(psaa_vessels) not in (tuple, list):
        raise LateralSinusWindowError("psaa_vessels: INVALID_SEQUENCE_TYPE")
    if len(psaa_vessels) > _MAX_VESSELS:
        raise LateralSinusWindowError("psaa_vessels: EXCEEDS_MAX")
    vessels_tuple = tuple(psaa_vessels)
    vessels_raw: List[Dict[str, Any]] = []
    seen_vessel_ids: Set[str] = set()
    for v_item in vessels_tuple:
        vd = _validate_vessel_spec_raw(v_item)
        ckey = _canonical_id_key(vd["vessel_id"])
        if ckey in seen_vessel_ids:
            raise LateralSinusWindowError("psaa_vessels: DUPLICATE_VESSEL_ID")
        seen_vessel_ids.add(ckey)
        vessels_raw.append(vd)

    if type(obstacles) not in (tuple, list):
        raise LateralSinusWindowError("obstacles: INVALID_SEQUENCE_TYPE")
    if len(obstacles) > _MAX_OBSTACLES:
        raise LateralSinusWindowError("obstacles: EXCEEDS_MAX")
    obstacles_tuple = tuple(obstacles)
    obstacles_raw: List[Dict[str, Any]] = []
    seen_obstacle_ids: Set[str] = set()
    for o_item in obstacles_tuple:
        od = _validate_obstacle_spec_raw(o_item)
        ckey = _canonical_id_key(od["septum_id"])
        if ckey in seen_obstacle_ids:
            raise LateralSinusWindowError("obstacles: DUPLICATE_SEPTUM_ID")
        seen_obstacle_ids.add(ckey)
        obstacles_raw.append(od)

    exp = _compute_qc_core(win_raw, vessels_raw, obstacles_raw, th_raw)

    return LateralSinusWindowQC(
        case_id=clean_case_id,
        window=window,
        psaa_vessels=vessels_tuple,
        obstacles=obstacles_tuple,
        thresholds=thresholds,
        window_area_mm2=exp["window_area_mm2"],
        inferior_border_height_above_floor_mm=exp["inferior_border_height_above_floor_mm"],
        min_psaa_clearance_mm=exp["min_psaa_clearance_mm"],
        max_psaa_diameter_mm=exp["max_psaa_diameter_mm"],
        min_septum_clearance_mm=exp["min_septum_clearance_mm"],
        min_root_clearance_mm=exp["min_root_clearance_mm"],
        min_foramen_clearance_mm=exp["min_foramen_clearance_mm"],
        n_psaa_vessels=exp["n_psaa_vessels"],
        n_obstacles=exp["n_obstacles"],
        status=exp["status"],
        passed=exp["passed"],
        failure_reasons=exp["failure_reasons"],
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )
