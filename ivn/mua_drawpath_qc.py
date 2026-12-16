"""V2-141: SE(3) 1000 mm-invariant Multi-Unit Abutment (MUA) draw-path & screw-clearance QC.

Implements full-arch / multi-implant angled & straight Multi-Unit Abutment (BSP-M5-08 / BSP-M7-09)
passive-fit draw-path verification:
- Exact Rodrigues rotation from tilted implant axis to corrected MUA prosthetic axis using caller-supplied
  nominal MUA angles and azimuth directions (zero hardcoded clinical or vendor defaults).
- Exact minimum-enclosing spherical cap center on S^2 (1-, 2-, and scale-invariant 3-point subsets with
  full-precision chord-angle metric and SO(3)/permutation-invariant tie averaging).
- Exact recentered pairwise MUA platform rim edge-to-edge clearance, exact analytical 3D segment-to-segment
  prosthetic screwdriver/access cylinder clearance, occlusal height step along the draw path, and
  transverse arch span.
- Tamper-proof self-verifying frozen dataclasses reusing canonical ``ivn.phi_f06_guard`` (zero duplicated
  PHI/DICOM/F06 regexes, zero echo).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields as _dc_fields
import math
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
import unicodedata

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "MuaDrawPathError",
    "MUA_DRAWPATH_FAILURE_REASONS",
    "MUA_DRAWPATH_FAILURE_REASON_SET",
    "MuaSiteSpec",
    "MuaDrawPathThresholds",
    "MuaDrawPathQC",
    "evaluate_mua_drawpath_qc",
]

MUA_DRAWPATH_FAILURE_REASONS: Tuple[str, ...] = (
    "INSUFFICIENT_MUA_SITES",
    "DRAW_PATH_DIVERGENCE_EXCEEDED",
    "PAIRWISE_MUA_DIVERGENCE_EXCEEDED",
    "MUA_PLATFORM_COLLISION_OR_CROWDING",
    "DRIVER_ACCESS_CONFLICT",
    "PLATFORM_HEIGHT_STEP_EXCEEDED",
    "ARCH_SPAN_INSUFFICIENT",
)
MUA_DRAWPATH_FAILURE_REASON_SET: FrozenSet[str] = frozenset(MUA_DRAWPATH_FAILURE_REASONS)

_MAX_MUA_SITES = 64
_MAX_COORD_MM = 1.0e5
_MAX_GEOM_MM = 1.0e4
_UNIT_TOL = 1.0e-6
_METRIC_VERIFY_TOL = 1.0e-12
_ANGLE_VERIFY_TOL = 1.0e-12

_REAL_SCALAR_TYPES = (
    int,
    float,
    np.integer,
    np.floating,
)


class MuaDrawPathError(ValueError):
    """Fail-closed validation or geometric error in MUA draw-path & screw-clearance QC."""


def _boundary_tol(threshold: float) -> float:
    """Scale-aware ULP boundary tolerance shared identically across evaluate, validate, and step."""
    return 1.0e-9 * max(1.0, abs(float(threshold)))


def _clean_id(value: Any, field_name: str, *, max_len: int = 128) -> str:
    try:
        return validate_clean_identifier(value, field_name=field_name, max_len=max_len)
    except PhiF06GuardError as exc:
        raise MuaDrawPathError(str(exc)) from None


def _strict_real(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if value is None or isinstance(value, (bool, np.bool_)):
        raise MuaDrawPathError(f"{name}: expected finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise MuaDrawPathError(f"{name}: expected scalar finite real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise MuaDrawPathError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _REAL_SCALAR_TYPES:
        raise MuaDrawPathError(f"{name}: expected built-in int/float or NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise MuaDrawPathError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > max_abs:
        raise MuaDrawPathError(f"{name}: must be finite and within safe magnitude bound")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise MuaDrawPathError(f"{name}: out of valid domain")
    return 0.0 if out == 0.0 else out


def _strict_unbounded_real(value: Any, name: str) -> float:
    """Parse finite real allowing large magnitudes (e.g. 1e200) for scale-safe unit-axis normalization."""
    if value is None or isinstance(value, (bool, np.bool_)):
        raise MuaDrawPathError(f"{name}: expected finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise MuaDrawPathError(f"{name}: expected scalar finite real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise MuaDrawPathError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _REAL_SCALAR_TYPES:
        raise MuaDrawPathError(f"{name}: expected built-in int/float or NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise MuaDrawPathError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out):
        raise MuaDrawPathError(f"{name}: must be finite")
    return 0.0 if out == 0.0 else out


def _strict_exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if type(value) is not float:
        raise MuaDrawPathError(f"{name}: expected exact float")
    if not math.isfinite(value) or abs(value) > max_abs:
        raise MuaDrawPathError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise MuaDrawPathError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _extract_3_items(raw: Any, name: str) -> Tuple[Any, Any, Any]:
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise MuaDrawPathError(f"{name}: expected 1D length-3 numeric array (not bool)")
        if raw.dtype == object:
            return (raw[0], raw[1], raw[2])
        if raw.dtype.kind in "iuf":
            items = raw.tolist()
            return (items[0], items[1], items[2])
        raise MuaDrawPathError(f"{name}: expected real numeric array")
    if type(raw) not in (tuple, list):
        raise MuaDrawPathError(f"{name}: expected exact tuple, list, or 1D numpy ndarray of 3 real values")
    if len(raw) != 3:
        raise MuaDrawPathError(f"{name}: expected exactly 3 real values")
    return (raw[0], raw[1], raw[2])


def _strict_point3(raw: Any, name: str) -> Tuple[float, float, float]:
    a, b, c = _extract_3_items(raw, name)
    return (
        _strict_real(a, f"{name}[0]", max_abs=_MAX_COORD_MM),
        _strict_real(b, f"{name}[1]", max_abs=_MAX_COORD_MM),
        _strict_real(c, f"{name}[2]", max_abs=_MAX_COORD_MM),
    )


def _scaled_unit_vec3(raw: Any, name: str) -> Tuple[float, float, float]:
    """Scale-safe unit normalization immune to 1e200 overflow and 1e-200 underflow."""
    a, b, c = _extract_3_items(raw, name)
    x = _strict_unbounded_real(a, f"{name}[0]")
    y = _strict_unbounded_real(b, f"{name}[1]")
    z = _strict_unbounded_real(c, f"{name}[2]")
    m = max(abs(x), abs(y), abs(z))
    if not math.isfinite(m) or m <= 1.0e-300:
        raise MuaDrawPathError(f"{name}: expected non-zero finite 3D direction vector")
    sx, sy, sz = x / m, y / m, z / m
    nrm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(nrm) or nrm <= 0.0:
        raise MuaDrawPathError(f"{name}: degenerate 3D direction vector")
    ux, uy, uz = sx / nrm, sy / nrm, sz / nrm
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise MuaDrawPathError(f"{name}: non-finite normalized direction vector")
    return (0.0 if ux == 0.0 else ux, 0.0 if uy == 0.0 else uy, 0.0 if uz == 0.0 else uz)


def _verify_unit_tuple3(raw: Any, name: str) -> Tuple[float, float, float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise MuaDrawPathError(f"{name}: must be a 3-tuple of exact unit floats")
    x = _strict_exact_float(raw[0], f"{name}[0]", max_abs=2.0)
    y = _strict_exact_float(raw[1], f"{name}[1]", max_abs=2.0)
    z = _strict_exact_float(raw[2], f"{name}[2]", max_abs=2.0)
    nrm = math.hypot(x, y, z)
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise MuaDrawPathError(f"{name}: must be unit length")
    return (x, y, z)


def _unit_angle_rad(u: np.ndarray, v: np.ndarray) -> float:
    """Full-precision chord angle in [0, pi] accurate near 0, pi/2, and pi."""
    d_minus = u - v
    d_plus = u + v
    n_minus = math.hypot(float(d_minus[0]), float(d_minus[1]), float(d_minus[2]))
    n_plus = math.hypot(float(d_plus[0]), float(d_plus[1]), float(d_plus[2]))
    return 2.0 * math.atan2(n_minus, n_plus)


def _two_pass_mean(pts: np.ndarray) -> np.ndarray:
    c0 = np.mean(pts, axis=0, dtype=np.float64)
    return c0 + np.mean(pts - c0, axis=0, dtype=np.float64)


def _rodrigues_rotate_axis(
    implant_axis: np.ndarray,
    angle_deg: float,
    azimuth_dir: Optional[np.ndarray],
) -> np.ndarray:
    """Exact Rodrigues rotation from ``implant_axis`` by ``angle_deg`` toward orthogonal component of ``azimuth_dir``."""
    if angle_deg == 0.0:
        return implant_axis.copy()
    if azimuth_dir is None:
        raise MuaDrawPathError("mua_azimuth_dir_lps is required when mua_nominal_angle_deg > 0")
    proj = float(np.dot(azimuth_dir, implant_axis))
    t_perp = azimuth_dir - proj * implant_axis
    t_nrm = math.hypot(float(t_perp[0]), float(t_perp[1]), float(t_perp[2]))
    if not math.isfinite(t_nrm) or t_nrm <= 1.0e-6:
        raise MuaDrawPathError("mua_azimuth_dir_lps must not be collinear with implant_axis_lps")
    t_hat = t_perp / t_nrm
    # Unit rotation axis k_hat = implant_axis x t_hat; Rodrigues R(k_hat, theta) @ implant_axis:
    k_vec = np.cross(implant_axis, t_hat)
    k_nrm = math.hypot(float(k_vec[0]), float(k_vec[1]), float(k_vec[2]))
    if not math.isfinite(k_nrm) or k_nrm <= 1.0e-9:
        raise MuaDrawPathError("Degenerate Rodrigues axis for MUA rotation")
    k_hat = k_vec / k_nrm
    theta = math.radians(angle_deg)
    c_t = math.cos(theta)
    s_t = math.sin(theta)
    rot = implant_axis * c_t + np.cross(k_hat, implant_axis) * s_t + k_hat * float(np.dot(k_hat, implant_axis)) * (1.0 - c_t)
    r_nrm = math.hypot(float(rot[0]), float(rot[1]), float(rot[2]))
    if not math.isfinite(r_nrm) or r_nrm <= 1.0e-12:
        raise MuaDrawPathError("Degenerate rotated MUA axis")
    return rot / r_nrm


def _segment_segment_distance_3d(
    p0: np.ndarray,
    d0: np.ndarray,
    len0: float,
    p1: np.ndarray,
    d1: np.ndarray,
    len1: float,
) -> float:
    """Exact analytical Euclidean distance between 3D segments ``p0 + s*d0`` (``[0, len0]``) & ``p1 + t*d1`` (``[0, len1]``)."""
    u = d0 * len0
    v = d1 * len1
    w = p0 - p1
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b

    eps_det = 1.0e-14 * max(1.0, a * c)
    if denom <= eps_det:
        # Parallel or degenerate segments: evaluate exact clamped endpoint projections.
        s_n = 0.0
        s_d = 1.0
        t_n = e
        t_d = c
    else:
        s_n = b * e - c * d
        s_d = denom
        t_n = a * e - b * d
        t_d = denom
        if s_n < 0.0:
            s_n = 0.0
            t_n = e
            t_d = c
        elif s_n > s_d:
            s_n = s_d
            t_n = e + b
            t_d = c

    if t_n < 0.0:
        t_n = 0.0
        if -d < 0.0:
            s_n = 0.0
        elif -d > a:
            s_n = s_d
        else:
            s_n = -d
            s_d = a
    elif t_n > t_d:
        t_n = t_d
        if (-d + b) < 0.0:
            s_n = 0.0
        elif (-d + b) > a:
            s_n = s_d
        else:
            s_n = -d + b
            s_d = a

    sc = 0.0 if (abs(s_n) <= 1.0e-18 or s_d <= 0.0) else min(1.0, max(0.0, s_n / s_d))
    tc = 0.0 if (abs(t_n) <= 1.0e-18 or t_d <= 0.0) else min(1.0, max(0.0, t_n / t_d))
    diff = w + sc * u - tc * v
    dist = math.hypot(float(diff[0]), float(diff[1]), float(diff[2]))

    # Exact endpoint-vs-segment cross-check guarantees zero parallel-branch drift.
    cand_pts = (
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (1.0, 1.0),
    )
    for cs, ct in cand_pts:
        df = w + cs * u - ct * v
        dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
        if dd < dist:
            dist = dd
    if c > 0.0:
        for cs in (0.0, 1.0):
            ct = min(1.0, max(0.0, float(np.dot(w + cs * u, v)) / c))
            df = w + cs * u - ct * v
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
    if a > 0.0:
        for ct in (0.0, 1.0):
            cs = min(1.0, max(0.0, float(np.dot(ct * v - w, u)) / a))
            df = w + cs * u - ct * v
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
    return dist


def _solve_minimax_spherical_cap(unit_axes: List[np.ndarray]) -> Tuple[np.ndarray, float]:
    """Exact global minimum-enclosing open-hemisphere spherical cap center on S^2.

    Uses scale-invariant normalized edge cross products for 3-point circumcenters (immune to
    sub-1e-8 rad equilateral cone cancellation), full-precision chord-angle objective, and
    SO(3)/permutation-invariant averaging of numerical ties.
    """
    unique: List[np.ndarray] = []
    for ax in unit_axes:
        if not any(math.hypot(*(ax - prev)) <= 1.0e-13 for prev in unique):
            unique.append(ax)

    m = len(unique)
    if m == 1:
        return unique[0].copy(), 0.0

    candidates: List[np.ndarray] = []
    # 1-point candidates
    for i in range(m):
        candidates.append(unique[i])

    # Mean direction candidate
    mean_v = np.zeros(3, dtype=np.float64)
    for u in unique:
        mean_v += u
    mn = math.hypot(float(mean_v[0]), float(mean_v[1]), float(mean_v[2]))
    if mn > 1.0e-12:
        candidates.append(mean_v / mn)

    # 2-point exact great-circle midpoints
    for i in range(m):
        ui = unique[i]
        for j in range(i + 1, m):
            mid = ui + unique[j]
            nrm = math.hypot(float(mid[0]), float(mid[1]), float(mid[2]))
            if nrm > 1.0e-12:
                candidates.append(mid / nrm)

    # 3-point exact scale-invariant spherical circumcenters
    for i in range(m):
        ui = unique[i]
        for j in range(i + 1, m):
            e1 = unique[j] - ui
            l1 = math.hypot(float(e1[0]), float(e1[1]), float(e1[2]))
            if l1 <= 1.0e-15:
                continue
            e1u = e1 / l1
            for k in range(j + 1, m):
                e2 = unique[k] - ui
                l2 = math.hypot(float(e2[0]), float(e2[1]), float(e2[2]))
                if l2 <= 1.0e-15:
                    continue
                e2u = e2 / l2
                cr = np.cross(e1u, e2u)
                cn = math.hypot(float(cr[0]), float(cr[1]), float(cr[2]))
                if cn <= 1.0e-12:
                    continue
                c_hat = cr / cn
                tri_sum = ui + unique[j] + unique[k]
                if float(np.dot(c_hat, tri_sum)) < 0.0:
                    c_hat = -c_hat
                candidates.append(c_hat)

    scored: List[Tuple[float, np.ndarray]] = []
    best_ang = math.inf
    for cand in candidates:
        mx = 0.0
        for u in unique:
            ang = _unit_angle_rad(u, cand)
            if ang > mx:
                mx = ang
        scored.append((mx, cand))
        if mx < best_ang:
            best_ang = mx

    if not math.isfinite(best_ang) or best_ang >= (0.5 * math.pi - 1.0e-9):
        raise MuaDrawPathError(
            "MUA prosthetic axes do not lie within an open hemisphere (< 90 deg half-angle); "
            "no unique passive draw path exists"
        )

    # SO(3)-equivariant & permutation-invariant tie resolution: average near-tied global minimizers.
    tie_eps = max(1.0e-13, 1.0e-12 * best_ang)
    avg = np.zeros(3, dtype=np.float64)
    n_ties = 0
    for ang, cand in scored:
        if ang <= best_ang + tie_eps:
            avg += cand
            n_ties += 1
    an = math.hypot(float(avg[0]), float(avg[1]), float(avg[2]))
    if n_ties >= 1 and an > 0.5:
        d_opt = avg / an
        d_ang = max(_unit_angle_rad(u, d_opt) for u in unique)
        if d_ang <= best_ang + 1.0e-12:
            return d_opt, d_ang

    # Fallback: single strict minimum candidate
    best_cand = min(scored, key=lambda pair: pair[0])[1]
    return best_cand.copy(), best_ang


@dataclass(frozen=True)
class MuaSiteSpec:
    """Explicit per-site implant & Multi-Unit Abutment specification (zero hardcoded clinical defaults)."""

    site_id: str
    implant_platform_lps: Tuple[float, float, float]
    implant_axis_lps: Tuple[float, float, float]
    mua_nominal_angle_deg: float
    mua_azimuth_dir_lps: Optional[Tuple[float, float, float]]
    mua_collar_height_mm: float
    mua_platform_radius_mm: float
    prosthetic_screw_head_radius_mm: float
    driver_access_length_mm: float

    def __post_init__(self) -> None:
        if type(self) is not MuaSiteSpec:
            raise MuaDrawPathError("MuaSiteSpec subclasses are forbidden")
        cid = _clean_id(self.site_id, "site_id")
        plat = _strict_point3(self.implant_platform_lps, "implant_platform_lps")
        ax = _scaled_unit_vec3(self.implant_axis_lps, "implant_axis_lps")
        ang = _strict_real(self.mua_nominal_angle_deg, "mua_nominal_angle_deg", allow_negative=False, allow_zero=True, max_abs=90.0)
        if ang >= 90.0:
            raise MuaDrawPathError("mua_nominal_angle_deg must be in [0, 90)")
        az_norm: Optional[Tuple[float, float, float]]
        if self.mua_azimuth_dir_lps is None:
            if ang > 0.0:
                raise MuaDrawPathError("mua_azimuth_dir_lps is required when mua_nominal_angle_deg > 0")
            az_norm = None
        else:
            az_raw = _scaled_unit_vec3(self.mua_azimuth_dir_lps, "mua_azimuth_dir_lps")
            if ang > 0.0:
                ax_arr = np.asarray(ax, dtype=np.float64)
                az_arr = np.asarray(az_raw, dtype=np.float64)
                t_perp = az_arr - float(np.dot(az_arr, ax_arr)) * ax_arr
                t_nrm = math.hypot(float(t_perp[0]), float(t_perp[1]), float(t_perp[2]))
                if not math.isfinite(t_nrm) or t_nrm <= 1.0e-6:
                    raise MuaDrawPathError("mua_azimuth_dir_lps must not be collinear with implant_axis_lps")
                t_u = t_perp / t_nrm
                az_norm = (
                    0.0 if float(t_u[0]) == 0.0 else float(t_u[0]),
                    0.0 if float(t_u[1]) == 0.0 else float(t_u[1]),
                    0.0 if float(t_u[2]) == 0.0 else float(t_u[2]),
                )
            else:
                az_norm = az_raw

        collar_h = _strict_real(
            self.mua_collar_height_mm, "mua_collar_height_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM
        )
        plat_r = _strict_real(
            self.mua_platform_radius_mm, "mua_platform_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM
        )
        screw_r = _strict_real(
            self.prosthetic_screw_head_radius_mm,
            "prosthetic_screw_head_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_GEOM_MM,
        )
        drv_len = _strict_real(
            self.driver_access_length_mm,
            "driver_access_length_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_GEOM_MM,
        )

        object.__setattr__(self, "site_id", cid)
        object.__setattr__(self, "implant_platform_lps", plat)
        object.__setattr__(self, "implant_axis_lps", ax)
        object.__setattr__(self, "mua_nominal_angle_deg", ang)
        object.__setattr__(self, "mua_azimuth_dir_lps", az_norm)
        object.__setattr__(self, "mua_collar_height_mm", collar_h)
        object.__setattr__(self, "mua_platform_radius_mm", plat_r)
        object.__setattr__(self, "prosthetic_screw_head_radius_mm", screw_r)
        object.__setattr__(self, "driver_access_length_mm", drv_len)
        MuaSiteSpec.validate(self)

    def validate(self) -> None:
        try:
            validate_strict_dataclass_dict(self, _SITE_SPEC_FIELDS, label="MuaSiteSpec", expected_type=MuaSiteSpec)
        except PhiF06GuardError as exc:
            raise MuaDrawPathError(str(exc)) from None
        _clean_id(self.site_id, "site_id")
        if type(self.implant_platform_lps) is not tuple or len(self.implant_platform_lps) != 3:
            raise MuaDrawPathError("implant_platform_lps must be a 3-tuple of exact floats")
        for i in range(3):
            _strict_exact_float(self.implant_platform_lps[i], f"implant_platform_lps[{i}]")
        ax = _verify_unit_tuple3(self.implant_axis_lps, "implant_axis_lps")
        ang = _strict_exact_float(
            self.mua_nominal_angle_deg, "mua_nominal_angle_deg", allow_negative=False, allow_zero=True, max_abs=90.0
        )
        if ang >= 90.0:
            raise MuaDrawPathError("mua_nominal_angle_deg must be in [0, 90)")
        if self.mua_azimuth_dir_lps is None:
            if ang > 0.0:
                raise MuaDrawPathError("mua_azimuth_dir_lps is required when mua_nominal_angle_deg > 0")
        else:
            az = _verify_unit_tuple3(self.mua_azimuth_dir_lps, "mua_azimuth_dir_lps")
            if ang > 0.0:
                ax_arr = np.asarray(ax, dtype=np.float64)
                az_arr = np.asarray(az, dtype=np.float64)
                t_perp = az_arr - float(np.dot(az_arr, ax_arr)) * ax_arr
                if math.hypot(float(t_perp[0]), float(t_perp[1]), float(t_perp[2])) <= 1.0e-6:
                    raise MuaDrawPathError("mua_azimuth_dir_lps collinear with implant_axis_lps")
        _strict_exact_float(
            self.mua_collar_height_mm, "mua_collar_height_mm", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM
        )
        _strict_exact_float(
            self.mua_platform_radius_mm, "mua_platform_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM
        )
        _strict_exact_float(
            self.prosthetic_screw_head_radius_mm,
            "prosthetic_screw_head_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_GEOM_MM,
        )
        _strict_exact_float(
            self.driver_access_length_mm,
            "driver_access_length_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_GEOM_MM,
        )


_SITE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaSiteSpec))


@dataclass(frozen=True)
class MuaDrawPathThresholds:
    """Explicit caller-supplied MUA passive-fit & driver-clearance thresholds (zero hardcoded defaults)."""

    max_site_divergence_from_draw_path_deg: float
    max_pairwise_mua_divergence_deg: float
    min_inter_mua_edge_clearance_mm: float
    min_screw_driver_clearance_mm: float
    max_platform_plane_step_mm: float
    min_arch_span_mm: float

    def __post_init__(self) -> None:
        if type(self) is not MuaDrawPathThresholds:
            raise MuaDrawPathError("MuaDrawPathThresholds subclasses are forbidden")
        max_div = _strict_real(
            self.max_site_divergence_from_draw_path_deg,
            "max_site_divergence_from_draw_path_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if max_div >= 90.0:
            raise MuaDrawPathError("max_site_divergence_from_draw_path_deg must be in [0, 90)")
        max_pair = _strict_real(
            self.max_pairwise_mua_divergence_deg,
            "max_pairwise_mua_divergence_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=180.0,
        )
        if max_pair >= 180.0:
            raise MuaDrawPathError("max_pairwise_mua_divergence_deg must be in [0, 180)")
        min_edge = _strict_real(
            self.min_inter_mua_edge_clearance_mm,
            "min_inter_mua_edge_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        min_drv = _strict_real(
            self.min_screw_driver_clearance_mm,
            "min_screw_driver_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        max_step = _strict_real(
            self.max_platform_plane_step_mm,
            "max_platform_plane_step_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        min_span = _strict_real(
            self.min_arch_span_mm,
            "min_arch_span_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        object.__setattr__(self, "max_site_divergence_from_draw_path_deg", max_div)
        object.__setattr__(self, "max_pairwise_mua_divergence_deg", max_pair)
        object.__setattr__(self, "min_inter_mua_edge_clearance_mm", min_edge)
        object.__setattr__(self, "min_screw_driver_clearance_mm", min_drv)
        object.__setattr__(self, "max_platform_plane_step_mm", max_step)
        object.__setattr__(self, "min_arch_span_mm", min_span)
        MuaDrawPathThresholds.validate(self)

    def validate(self) -> None:
        try:
            validate_strict_dataclass_dict(
                self, _THRESHOLDS_FIELDS, label="MuaDrawPathThresholds", expected_type=MuaDrawPathThresholds
            )
        except PhiF06GuardError as exc:
            raise MuaDrawPathError(str(exc)) from None
        max_div = _strict_exact_float(
            self.max_site_divergence_from_draw_path_deg,
            "max_site_divergence_from_draw_path_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if max_div >= 90.0:
            raise MuaDrawPathError("max_site_divergence_from_draw_path_deg must be in [0, 90)")
        max_pair = _strict_exact_float(
            self.max_pairwise_mua_divergence_deg,
            "max_pairwise_mua_divergence_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=180.0,
        )
        if max_pair >= 180.0:
            raise MuaDrawPathError("max_pairwise_mua_divergence_deg must be in [0, 180)")
        _strict_exact_float(
            self.min_inter_mua_edge_clearance_mm,
            "min_inter_mua_edge_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        _strict_exact_float(
            self.min_screw_driver_clearance_mm,
            "min_screw_driver_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        _strict_exact_float(
            self.max_platform_plane_step_mm,
            "max_platform_plane_step_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        _strict_exact_float(
            self.min_arch_span_mm,
            "min_arch_span_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )


_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaDrawPathThresholds))


def _evaluate_failure_reasons(
    *,
    max_site_div: float,
    max_pair_div: float,
    min_edge_clear: float,
    min_drv_clear: float,
    plat_step: float,
    max_arch_span: float,
    thresholds: MuaDrawPathThresholds,
) -> Tuple[str, ...]:
    """Evaluate closed failure-reason tuple using identical scale-aware boundary tolerances."""
    reasons: List[str] = []
    if max_site_div > thresholds.max_site_divergence_from_draw_path_deg + _boundary_tol(
        thresholds.max_site_divergence_from_draw_path_deg
    ):
        reasons.append("DRAW_PATH_DIVERGENCE_EXCEEDED")
    if max_pair_div > thresholds.max_pairwise_mua_divergence_deg + _boundary_tol(
        thresholds.max_pairwise_mua_divergence_deg
    ):
        reasons.append("PAIRWISE_MUA_DIVERGENCE_EXCEEDED")
    if min_edge_clear < thresholds.min_inter_mua_edge_clearance_mm - _boundary_tol(
        thresholds.min_inter_mua_edge_clearance_mm
    ):
        reasons.append("MUA_PLATFORM_COLLISION_OR_CROWDING")
    if min_drv_clear < thresholds.min_screw_driver_clearance_mm - _boundary_tol(
        thresholds.min_screw_driver_clearance_mm
    ):
        reasons.append("DRIVER_ACCESS_CONFLICT")
    if plat_step > thresholds.max_platform_plane_step_mm + _boundary_tol(thresholds.max_platform_plane_step_mm):
        reasons.append("PLATFORM_HEIGHT_STEP_EXCEEDED")
    if max_arch_span < thresholds.min_arch_span_mm - _boundary_tol(thresholds.min_arch_span_mm):
        reasons.append("ARCH_SPAN_INSUFFICIENT")
    return tuple(reasons)


def _compute_mua_geometry_and_verdict(
    sites: Tuple[MuaSiteSpec, ...],
    thresholds: MuaDrawPathThresholds,
    preferred_draw_path_lps: Optional[Tuple[float, float, float]],
) -> Dict[str, Any]:
    """Deterministic SE(3)-1000mm-invariant geometry engine shared by evaluate, validate, and step."""
    n = len(sites)
    if n < 2:
        return {
            "mua_axes_lps": tuple(
                tuple(
                    float(x)
                    for x in _rodrigues_rotate_axis(
                        np.asarray(s.implant_axis_lps, dtype=np.float64),
                        s.mua_nominal_angle_deg,
                        None if s.mua_azimuth_dir_lps is None else np.asarray(s.mua_azimuth_dir_lps, dtype=np.float64),
                    )
                )
                for s in sites
            ),
            "mua_platforms_lps": tuple(
                tuple(
                    float(x)
                    for x in (
                        np.asarray(s.implant_platform_lps, dtype=np.float64)
                        + s.mua_collar_height_mm
                        * _rodrigues_rotate_axis(
                            np.asarray(s.implant_axis_lps, dtype=np.float64),
                            s.mua_nominal_angle_deg,
                            None if s.mua_azimuth_dir_lps is None else np.asarray(s.mua_azimuth_dir_lps, dtype=np.float64),
                        )
                    )
                )
                for s in sites
            ),
            "optimal_draw_path_lps": None,
            "per_site_divergence_deg": (),
            "max_site_divergence_deg": None,
            "max_pairwise_divergence_deg": None,
            "min_inter_mua_edge_clearance_mm": None,
            "min_driver_cylinder_clearance_mm": None,
            "platform_plane_step_mm": None,
            "arch_span_mm": None,
            "status": "FAIL",
            "passed": False,
            "failure_reasons": ("INSUFFICIENT_MUA_SITES",),
        }

    mua_axes: List[np.ndarray] = []
    mua_plats: List[np.ndarray] = []
    for s in sites:
        ax_imp = np.asarray(s.implant_axis_lps, dtype=np.float64)
        az_arr = None if s.mua_azimuth_dir_lps is None else np.asarray(s.mua_azimuth_dir_lps, dtype=np.float64)
        u_mua = _rodrigues_rotate_axis(ax_imp, s.mua_nominal_angle_deg, az_arr)
        p_imp = np.asarray(s.implant_platform_lps, dtype=np.float64)
        q_mua = p_imp + s.mua_collar_height_mm * u_mua
        if not np.all(np.isfinite(q_mua)):
            raise MuaDrawPathError("Computed MUA coronal platform coordinates overflowed float64")
        mua_axes.append(u_mua)
        mua_plats.append(q_mua)

    if preferred_draw_path_lps is not None:
        draw_arr = np.asarray(preferred_draw_path_lps, dtype=np.float64)
    else:
        draw_arr, _best_rad = _solve_minimax_spherical_cap(mua_axes)

    per_site_divs: List[float] = []
    for u in mua_axes:
        ang_deg = math.degrees(_unit_angle_rad(u, draw_arr))
        per_site_divs.append(0.0 if ang_deg == 0.0 else ang_deg)
    max_site_div = max(per_site_divs)

    # Recenter all coronal MUA platform positions around two-pass mean FIRST (SE(3) 1000 mm safe!).
    q_mat = np.vstack(mua_plats)
    q_mean = _two_pass_mean(q_mat)
    q_rel = q_mat - q_mean[None, :]
    if not np.all(np.isfinite(q_rel)):
        raise MuaDrawPathError("Recentered MUA platform coordinates overflowed float64")

    max_pair_div = 0.0
    min_edge_clear = math.inf
    min_drv_clear = math.inf
    max_arch_span = 0.0

    for i in range(n):
        ui = mua_axes[i]
        qi = q_rel[i]
        ri = sites[i].mua_platform_radius_mm
        sri = sites[i].prosthetic_screw_head_radius_mm
        dli = sites[i].driver_access_length_mm
        for j in range(i + 1, n):
            uj = mua_axes[j]
            qj = q_rel[j]
            rj = sites[j].mua_platform_radius_mm
            srj = sites[j].prosthetic_screw_head_radius_mm
            dlj = sites[j].driver_access_length_mm

            p_div = math.degrees(_unit_angle_rad(ui, uj))
            if p_div > max_pair_div:
                max_pair_div = p_div

            delta = qj - qi
            center_d = math.hypot(float(delta[0]), float(delta[1]), float(delta[2]))
            edge_clear = center_d - (ri + rj)
            if edge_clear < min_edge_clear:
                min_edge_clear = edge_clear

            # Transverse arch span perpendicular to the prosthetic draw path
            delta_perp = delta - float(np.dot(delta, draw_arr)) * draw_arr
            span_ij = math.hypot(float(delta_perp[0]), float(delta_perp[1]), float(delta_perp[2]))
            if span_ij > max_arch_span:
                max_arch_span = span_ij

            # Exact 3D prosthetic driver-access capsule/cylinder clearance along [0, driver_access_length_mm]
            seg_d = _segment_segment_distance_3d(qi, ui, dli, qj, uj, dlj)
            drv_clear = seg_d - (sri + srj)
            if drv_clear < min_drv_clear:
                min_drv_clear = drv_clear

    proj_h = q_rel @ draw_arr
    plat_step = float(np.max(proj_h) - np.min(proj_h))
    if plat_step < 0.0:
        plat_step = 0.0

    reasons_t = _evaluate_failure_reasons(
        max_site_div=max_site_div,
        max_pair_div=max_pair_div,
        min_edge_clear=min_edge_clear,
        min_drv_clear=min_drv_clear,
        plat_step=plat_step,
        max_arch_span=max_arch_span,
        thresholds=thresholds,
    )
    passed = len(reasons_t) == 0
    return {
        "mua_axes_lps": tuple(
            (0.0 if float(u[0]) == 0.0 else float(u[0]), 0.0 if float(u[1]) == 0.0 else float(u[1]), 0.0 if float(u[2]) == 0.0 else float(u[2]))
            for u in mua_axes
        ),
        "mua_platforms_lps": tuple(
            (0.0 if float(q[0]) == 0.0 else float(q[0]), 0.0 if float(q[1]) == 0.0 else float(q[1]), 0.0 if float(q[2]) == 0.0 else float(q[2]))
            for q in mua_plats
        ),
        "optimal_draw_path_lps": (
            0.0 if float(draw_arr[0]) == 0.0 else float(draw_arr[0]),
            0.0 if float(draw_arr[1]) == 0.0 else float(draw_arr[1]),
            0.0 if float(draw_arr[2]) == 0.0 else float(draw_arr[2]),
        ),
        "per_site_divergence_deg": tuple(per_site_divs),
        "max_site_divergence_deg": float(max_site_div),
        "max_pairwise_divergence_deg": float(max_pair_div),
        "min_inter_mua_edge_clearance_mm": float(min_edge_clear),
        "min_driver_cylinder_clearance_mm": float(min_drv_clear),
        "platform_plane_step_mm": float(plat_step),
        "arch_span_mm": float(max_arch_span),
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "failure_reasons": reasons_t,
    }


@dataclass(frozen=True)
class MuaDrawPathQC:
    """Self-verifying SE(3)-invariant Multi-Unit Abutment draw-path & screw-clearance QC result."""

    case_id: str
    sites: Tuple[MuaSiteSpec, ...]
    thresholds: MuaDrawPathThresholds
    preferred_draw_path_lps: Optional[Tuple[float, float, float]]
    mua_axes_lps: Tuple[Tuple[float, float, float], ...]
    mua_platforms_lps: Tuple[Tuple[float, float, float], ...]
    optimal_draw_path_lps: Optional[Tuple[float, float, float]]
    per_site_divergence_deg: Tuple[float, ...]
    max_site_divergence_deg: Optional[float]
    max_pairwise_divergence_deg: Optional[float]
    min_inter_mua_edge_clearance_mm: Optional[float]
    min_driver_cylinder_clearance_mm: Optional[float]
    platform_plane_step_mm: Optional[float]
    arch_span_mm: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        MuaDrawPathQC.validate(self)

    def validate(self) -> None:
        """Fail-closed non-polymorphic structural & full geometric self-verification."""
        try:
            validate_strict_dataclass_dict(self, _QC_FIELDS, label="MuaDrawPathQC", expected_type=MuaDrawPathQC)
        except PhiF06GuardError as exc:
            raise MuaDrawPathError(str(exc)) from None

        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise MuaDrawPathError("evidence_tier must be 'ESTIMATED'")
        if type(self.review_mode) is not str or self.review_mode != "draft_ai":
            raise MuaDrawPathError("review_mode must be 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise MuaDrawPathError("requires_doctor_confirmation must be True")

        _clean_id(self.case_id, "case_id")

        if type(self.thresholds) is not MuaDrawPathThresholds:
            raise MuaDrawPathError("thresholds must be exact MuaDrawPathThresholds")
        MuaDrawPathThresholds.validate(self.thresholds)

        if self.preferred_draw_path_lps is not None:
            _verify_unit_tuple3(self.preferred_draw_path_lps, "preferred_draw_path_lps")

        if type(self.sites) is not tuple or len(self.sites) > _MAX_MUA_SITES:
            raise MuaDrawPathError(f"sites must be a tuple of 0..{_MAX_MUA_SITES} MuaSiteSpec")

        seen_nfc: set[str] = set()
        for idx, site in enumerate(self.sites):
            if type(site) is not MuaSiteSpec:
                raise MuaDrawPathError(f"sites[{idx}] must be exact MuaSiteSpec")
            MuaSiteSpec.validate(site)
            nfc_id = unicodedata.normalize("NFC", site.site_id)
            if nfc_id in seen_nfc:
                raise MuaDrawPathError("Duplicate site_id detected across MUA sites (NFC-normalized, 0 echo)")
            seen_nfc.add(nfc_id)

        try:
            validate_closed_failure_reasons(
                self.failure_reasons, MUA_DRAWPATH_FAILURE_REASON_SET, field_name="failure_reasons"
            )
        except PhiF06GuardError as exc:
            raise MuaDrawPathError(str(exc)) from None

        if type(self.passed) is not bool:
            raise MuaDrawPathError("passed must be exact bool")
        if type(self.status) is not str or self.status not in ("PASS", "FAIL"):
            raise MuaDrawPathError("status must be exact 'PASS' or 'FAIL'")

        # Recompute EVERY derived geometric metric & verdict from persisted canonical specs.
        exp = _compute_mua_geometry_and_verdict(self.sites, self.thresholds, self.preferred_draw_path_lps)

        if type(self.mua_axes_lps) is not tuple or len(self.mua_axes_lps) != len(exp["mua_axes_lps"]):
            raise MuaDrawPathError("mua_axes_lps length or type mismatch")
        for idx, (got_u, exp_u) in enumerate(zip(self.mua_axes_lps, exp["mua_axes_lps"])):
            gu = _verify_unit_tuple3(got_u, f"mua_axes_lps[{idx}]")
            if math.hypot(gu[0] - exp_u[0], gu[1] - exp_u[1], gu[2] - exp_u[2]) > _METRIC_VERIFY_TOL:
                raise MuaDrawPathError(f"mua_axes_lps[{idx}] contradicts site specification")

        if type(self.mua_platforms_lps) is not tuple or len(self.mua_platforms_lps) != len(exp["mua_platforms_lps"]):
            raise MuaDrawPathError("mua_platforms_lps length or type mismatch")
        for idx, (got_q, exp_q) in enumerate(zip(self.mua_platforms_lps, exp["mua_platforms_lps"])):
            if type(got_q) is not tuple or len(got_q) != 3:
                raise MuaDrawPathError(f"mua_platforms_lps[{idx}] invalid")
            gq = tuple(_strict_exact_float(got_q[k], f"mua_platforms_lps[{idx}][{k}]") for k in range(3))
            scale_q = max(1.0, math.hypot(exp_q[0], exp_q[1], exp_q[2]))
            if math.hypot(gq[0] - exp_q[0], gq[1] - exp_q[1], gq[2] - exp_q[2]) > _METRIC_VERIFY_TOL * scale_q:
                raise MuaDrawPathError(f"mua_platforms_lps[{idx}] contradicts site specification")

        if len(self.sites) < 2:
            if (
                self.optimal_draw_path_lps is not None
                or self.per_site_divergence_deg != ()
                or self.max_site_divergence_deg is not None
                or self.max_pairwise_divergence_deg is not None
                or self.min_inter_mua_edge_clearance_mm is not None
                or self.min_driver_cylinder_clearance_mm is not None
                or self.platform_plane_step_mm is not None
                or self.arch_span_mm is not None
            ):
                raise MuaDrawPathError("Metrics must be None/empty when fewer than 2 MUA sites")
        else:
            got_d = _verify_unit_tuple3(self.optimal_draw_path_lps, "optimal_draw_path_lps")
            exp_d = exp["optimal_draw_path_lps"]
            if math.hypot(got_d[0] - exp_d[0], got_d[1] - exp_d[1], got_d[2] - exp_d[2]) > 1.0e-7:
                raise MuaDrawPathError("optimal_draw_path_lps contradicts canonical draw path")

            if type(self.per_site_divergence_deg) is not tuple or len(self.per_site_divergence_deg) != len(self.sites):
                raise MuaDrawPathError("per_site_divergence_deg length or type mismatch")
            got_divs: List[float] = []
            for idx, (gd, ed) in enumerate(zip(self.per_site_divergence_deg, exp["per_site_divergence_deg"])):
                val = _strict_exact_float(gd, f"per_site_divergence_deg[{idx}]", allow_negative=False, allow_zero=True, max_abs=180.0)
                if abs(val - ed) > _ANGLE_VERIFY_TOL * max(1.0, abs(ed)):
                    raise MuaDrawPathError(f"per_site_divergence_deg[{idx}] contradicts geometry")
                got_divs.append(val)

            got_metrics: Dict[str, float] = {}
            for field_name, tol in (
                ("max_site_divergence_deg", _ANGLE_VERIFY_TOL),
                ("max_pairwise_divergence_deg", _ANGLE_VERIFY_TOL),
                ("min_inter_mua_edge_clearance_mm", _METRIC_VERIFY_TOL),
                ("min_driver_cylinder_clearance_mm", _METRIC_VERIFY_TOL),
                ("platform_plane_step_mm", _METRIC_VERIFY_TOL),
                ("arch_span_mm", _METRIC_VERIFY_TOL),
            ):
                got_v = _strict_exact_float(getattr(self, field_name), field_name)
                exp_v = float(exp[field_name])
                if abs(got_v - exp_v) > tol * max(1.0, abs(exp_v)):
                    raise MuaDrawPathError(f"{field_name} contradicts site geometry")
                got_metrics[field_name] = got_v

            if got_metrics["max_site_divergence_deg"] != max(got_divs):
                raise MuaDrawPathError("max_site_divergence_deg must equal exact max(per_site_divergence_deg)")
            stored_reasons = _evaluate_failure_reasons(
                max_site_div=got_metrics["max_site_divergence_deg"],
                max_pair_div=got_metrics["max_pairwise_divergence_deg"],
                min_edge_clear=got_metrics["min_inter_mua_edge_clearance_mm"],
                min_drv_clear=got_metrics["min_driver_cylinder_clearance_mm"],
                plat_step=got_metrics["platform_plane_step_mm"],
                max_arch_span=got_metrics["arch_span_mm"],
                thresholds=self.thresholds,
            )
            if stored_reasons != exp["failure_reasons"]:
                raise MuaDrawPathError("Stored scalar metrics contradict failure_reasons across threshold boundary")

        if self.status != exp["status"] or self.passed is not exp["passed"] or self.failure_reasons != exp["failure_reasons"]:
            raise MuaDrawPathError("MuaDrawPathQC status/passed/failure_reasons contradict measured metrics")


_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaDrawPathQC))


def evaluate_mua_drawpath_qc(
    sites: Sequence[MuaSiteSpec],
    *,
    thresholds: MuaDrawPathThresholds,
    preferred_draw_path_lps: Optional[Tuple[float, float, float]] = None,
    case_id: str = "MUA-ALLON4",
) -> MuaDrawPathQC:
    """Evaluate SE(3)-1000mm-invariant Multi-Unit Abutment draw-path & screw-head clearance QC.

    Zero hardcoded clinical defaults: all site parameters and ``thresholds`` are mandatory caller inputs.
    Fails closed with :class:`MuaDrawPathError` on invalid types/containers, duplicate NFC/NFD ``site_id``s,
    non-hemisphere axes (when ``preferred_draw_path_lps is None``), PHI/DICOM/F06 strings, or overflow.
    """
    clean_case_id = _clean_id(case_id, "case_id")

    if type(thresholds) is not MuaDrawPathThresholds:
        raise MuaDrawPathError("thresholds must be exact MuaDrawPathThresholds")
    MuaDrawPathThresholds.validate(thresholds)

    pref_unit: Optional[Tuple[float, float, float]] = None
    if preferred_draw_path_lps is not None:
        pref_unit = _scaled_unit_vec3(preferred_draw_path_lps, "preferred_draw_path_lps")

    if type(sites) not in (list, tuple):
        raise MuaDrawPathError("sites must be an exact list or tuple of MuaSiteSpec")
    if len(sites) > _MAX_MUA_SITES:
        raise MuaDrawPathError(f"sites exceeds maximum allowed count ({_MAX_MUA_SITES})")

    validated_sites: List[MuaSiteSpec] = []
    seen_nfc: set[str] = set()
    for idx, site in enumerate(sites):
        if type(site) is not MuaSiteSpec:
            raise MuaDrawPathError(f"sites[{idx}] must be exact MuaSiteSpec")
        MuaSiteSpec.validate(site)
        nfc_id = unicodedata.normalize("NFC", site.site_id)
        if nfc_id in seen_nfc:
            raise MuaDrawPathError("Duplicate site_id detected across MUA sites (NFC-normalized, 0 echo)")
        seen_nfc.add(nfc_id)
        validated_sites.append(site)

    sites_t = tuple(validated_sites)
    res = _compute_mua_geometry_and_verdict(sites_t, thresholds, pref_unit)
    return MuaDrawPathQC(
        case_id=clean_case_id,
        sites=sites_t,
        thresholds=thresholds,
        preferred_draw_path_lps=pref_unit,
        mua_axes_lps=res["mua_axes_lps"],
        mua_platforms_lps=res["mua_platforms_lps"],
        optimal_draw_path_lps=res["optimal_draw_path_lps"],
        per_site_divergence_deg=res["per_site_divergence_deg"],
        max_site_divergence_deg=res["max_site_divergence_deg"],
        max_pairwise_divergence_deg=res["max_pairwise_divergence_deg"],
        min_inter_mua_edge_clearance_mm=res["min_inter_mua_edge_clearance_mm"],
        min_driver_cylinder_clearance_mm=res["min_driver_cylinder_clearance_mm"],
        platform_plane_step_mm=res["platform_plane_step_mm"],
        arch_span_mm=res["arch_span_mm"],
        status=res["status"],
        passed=res["passed"],
        failure_reasons=res["failure_reasons"],
    )
