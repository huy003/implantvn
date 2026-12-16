"""V2-162 (BSP-M4-10): Chairside 3D Slicer logic wrapper for Lateral Maxillary Sinus-Lift
Osteotomy Window, PSAA Vessel Clearance & Underwood Antral Septa Avoidance QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Pure Python (zero ``slicer`` / ``vtk`` / ``qt`` imports; Python 3.9+ AST clean).
- Strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``approval="not_approved"``, and ``phi_free=True``.
- Independently recomputes EVERY geometric metric and failure verdict from persisted specs
  so monkeypatching ``ivn.lateral_sinus_window_qc`` or ``LateralSinusWindowQC.validate``
  cannot smuggle a forged PASS.
- NEVER mutates ``review_graph``.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` bound at module load
  (zero duplicated PHI/DICOM/F06 regexes).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union
import unicodedata

from ivn.lateral_sinus_window_qc import (
    ALLOWED_OBSTACLE_KINDS,
    LATERAL_SINUS_WINDOW_FAILURE_REASONS,
    LATERAL_SINUS_WINDOW_FAILURE_REASON_SET,
    AntralSeptumObstacleSpec,
    LateralSinusWindowQC,
    LateralSinusWindowSpec,
    LateralSinusWindowThresholds,
    PsaaVesselCanalSpec,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph

__all__ = [
    "LateralSinusWindowStepError",
    "lateral_sinus_window_diagnostics",
]

# Bind canonical guards, schema invariants, and stdlib primitives at module load so
# post-import monkeypatching on ivn.phi_f06_guard or ivn.lateral_sinus_window_qc cannot weaken checks.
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
_REVIEW_GRAPH_TYPE = ReviewGraph

_ALLOWED_OBSTACLES: FrozenSet[str] = frozenset(ALLOWED_OBSTACLE_KINDS)
_REASON_ORDER: Tuple[str, ...] = tuple(LATERAL_SINUS_WINDOW_FAILURE_REASONS)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(LATERAL_SINUS_WINDOW_FAILURE_REASON_SET)

_WINDOW_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(LateralSinusWindowSpec))
_VESSEL_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PsaaVesselCanalSpec))
_OBSTACLE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(AntralSeptumObstacleSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(LateralSinusWindowThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(LateralSinusWindowQC))

_MAX_WINDOWS = 64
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


class LateralSinusWindowStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside lateral sinus-lift window diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _guard_id(value: object, field_name: str) -> str:
    try:
        return _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowStepError(str(exc)) from None


def _canon_key(value: str) -> str:
    return _unicodedata_normalize("NFKC", value).strip()


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not _math_isfinite(value):
        raise LateralSinusWindowStepError(f"{label}: INVALID_FLOAT")
    return value


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise LateralSinusWindowStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise LateralSinusWindowStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise LateralSinusWindowStepError(f"{label}: INVALID_VEC3")
    c0 = _req_float(value[0], f"{label}[0]")
    c1 = _req_float(value[1], f"{label}[1]")
    c2 = _req_float(value[2], f"{label}[2]")
    if max_abs is not None and (abs(c0) > max_abs or abs(c1) > max_abs or abs(c2) > max_abs):
        raise LateralSinusWindowStepError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return (c0, c1, c2)


def _req_polyline(value: object, label: str) -> Tuple[Tuple[float, float, float], ...]:
    if type(value) is not tuple:
        raise LateralSinusWindowStepError(f"{label}: INVALID_POLYLINE_TYPE")
    if len(value) < 2 or len(value) > _MAX_POLYLINE_POINTS:
        raise LateralSinusWindowStepError(f"{label}: INVALID_POLYLINE_LENGTH")
    return tuple(_req_vec3(pt, f"{label}[{i}]", max_abs=_MAX_COORD_MM) for i, pt in enumerate(value))


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _math_isfinite(scale) or scale == 0.0:
        raise LateralSinusWindowStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = _math_hypot(sx, sy, sz)
    if not _math_isfinite(norm) or norm == 0.0:
        raise LateralSinusWindowStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = _clean_zero(sx / norm), _clean_zero(sy / norm), _clean_zero(sz / norm)
    if not (_math_isfinite(ux) and _math_isfinite(uy) and _math_isfinite(uz)):
        raise LateralSinusWindowStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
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


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _build_frame(
    buccal_normal_lps: Tuple[float, float, float],
    superior_dir_lps: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    b_hat = _safe_unit3(buccal_normal_lps, "buccal_normal_lps")
    s_raw = _safe_unit3(superior_dir_lps, "superior_dir_lps")
    proj = _dot3(s_raw, b_hat)
    s_perp = (
        s_raw[0] - proj * b_hat[0],
        s_raw[1] - proj * b_hat[1],
        s_raw[2] - proj * b_hat[2],
    )
    if _math_hypot(s_perp[0], s_perp[1], s_perp[2]) < _COLLINEAR_PERP_MIN_NORM:
        raise LateralSinusWindowStepError("window: COLLINEAR_WINDOW_AXES")
    s_hat = _safe_unit3(s_perp, "superior_dir_lps")
    m_hat = _safe_unit3(_cross3(s_hat, b_hat), "mesiodistal_dir_lps")
    return (m_hat, s_hat, b_hat)


def _point_to_rounded_rect_dist(
    x: float,
    y: float,
    z: float,
    core_hx: float,
    core_hy: float,
    corner_r: float,
) -> float:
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
    """Self-contained exact 3D segment-to-rounded-rectangle distance solver."""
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

    if dz != 0.0:
        _add_knot(-az / dz)
    if dx != 0.0:
        for xb in (-half_w, -core_hx, core_hx, half_w):
            _add_knot((xb - ax) / dx)
    if dy != 0.0:
        for yb in (-half_h, -core_hy, core_hy, half_h):
            _add_knot((yb - ay) / dy)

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

    for idx in range(len(unique_knots) - 1):
        t_lo = unique_knots[idx]
        t_hi = unique_knots[idx + 1]
        t_mid = 0.5 * (t_lo + t_hi)
        xm = ax + t_mid * dx
        ym = ay + t_mid * dy

        qxm = max(0.0, abs(xm) - core_hx)
        qym = max(0.0, abs(ym) - core_hy)
        if _math_hypot(qxm, qym) <= corner_r:
            continue

        if abs(xm) <= core_hx:
            ey = half_h if ym > 0.0 else -half_h
            denom = dy * dy + dz * dz
            if denom > 0.0:
                t_star = -((ay - ey) * dy + az * dz) / denom
                if t_lo < t_star < t_hi:
                    d_s = _eval_t(t_star)
                    if d_s < best:
                        best = d_s
            continue

        if abs(ym) <= core_hy:
            ex = half_w if xm > 0.0 else -half_w
            denom = dx * dx + dz * dz
            if denom > 0.0:
                t_star = -((ax - ex) * dx + az * dz) / denom
                if t_lo < t_star < t_hi:
                    d_s = _eval_t(t_star)
                    if d_s < best:
                        best = d_s
            continue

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
                return zt * dz
            return (1.0 - corner_r / rho) * (ux * dx + uy * dy) + zt * dz

        if _half_deriv(t_lo) < 0.0 < _half_deriv(t_hi):
            lo, hi = t_lo, t_hi
            for _ in range(_BISECT_ITERS):
                mid = 0.5 * (lo + hi)
                if _half_deriv(mid) < 0.0:
                    lo = mid
                else:
                    hi = mid
            d_s = _eval_t(0.5 * (lo + hi))
            if d_s < best:
                best = d_s

    return _clean_zero(best)


def _polyline_dist(
    pts: Tuple[Tuple[float, float, float], ...],
    center: Tuple[float, float, float],
    m_hat: Tuple[float, float, float],
    s_hat: Tuple[float, float, float],
    b_hat: Tuple[float, float, float],
    half_w: float,
    half_h: float,
    corner_r: float,
) -> float:
    local_pts = [
        (_dot3(_sub3(p, center), m_hat), _dot3(_sub3(p, center), s_hat), _dot3(_sub3(p, center), b_hat))
        for p in pts
    ]
    best = math.inf
    for i in range(len(local_pts) - 1):
        d = _segment_to_rounded_rect_dist_local(local_pts[i], local_pts[i + 1], half_w, half_h, corner_r)
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    return _clean_zero(best)


def _verify_and_serialize_window_qc(qc: object, idx: int) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Independently verify EVERY spec, metric, and verdict of a ``LateralSinusWindowQC``."""
    prefix = f"qc_results[{idx}]"
    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc,
            _QC_FIELDS,
            label=prefix,
            expected_type=LateralSinusWindowQC,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")

    # Strict validation of window spec
    try:
        win = _validate_strict_dataclass_dict(
            raw_qc["window"],
            _WINDOW_FIELDS,
            label=f"{prefix}.window",
            expected_type=LateralSinusWindowSpec,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowStepError(str(exc)) from None

    window_id = _guard_id(win["window_id"], f"{prefix}.window.window_id")
    center = _req_vec3(win["center_lps"], f"{prefix}.window.center_lps", max_abs=_MAX_COORD_MM)
    bn = _req_vec3(win["buccal_normal_lps"], f"{prefix}.window.buccal_normal_lps", max_abs=None)
    sd = _req_vec3(win["superior_dir_lps"], f"{prefix}.window.superior_dir_lps", max_abs=None)
    m_hat, s_hat, b_hat = _build_frame(bn, sd)

    w = _req_float(win["width_mm"], f"{prefix}.window.width_mm")
    h = _req_float(win["height_mm"], f"{prefix}.window.height_mm")
    r = _req_float(win["corner_radius_mm"], f"{prefix}.window.corner_radius_mm")
    wall = _req_float(win["lateral_wall_thickness_mm"], f"{prefix}.window.lateral_wall_thickness_mm")
    floor_pt = _req_vec3(
        win["sinus_floor_plane_point_lps"],
        f"{prefix}.window.sinus_floor_plane_point_lps",
        max_abs=_MAX_COORD_MM,
    )
    if w <= 0.0 or w > _MAX_DIM_MM:
        raise LateralSinusWindowStepError(f"{prefix}.window.width_mm: OUT_OF_DOMAIN")
    if h <= 0.0 or h > _MAX_DIM_MM:
        raise LateralSinusWindowStepError(f"{prefix}.window.height_mm: OUT_OF_DOMAIN")
    if r < 0.0 or 2.0 * r > min(w, h):
        raise LateralSinusWindowStepError(f"{prefix}.window.corner_radius_mm: EXCEEDS_HALF_MIN_DIMENSION")
    if wall <= 0.0 or wall > _MAX_DIM_MM:
        raise LateralSinusWindowStepError(f"{prefix}.window.lateral_wall_thickness_mm: OUT_OF_DOMAIN")

    # Strict validation of thresholds
    try:
        th_raw = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label=f"{prefix}.thresholds",
            expected_type=LateralSinusWindowThresholds,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowStepError(str(exc)) from None

    th: Dict[str, float] = {k: _req_float(th_raw[k], f"{prefix}.thresholds.{k}") for k in sorted(_THRESHOLDS_FIELDS)}
    if th["min_window_width_mm"] <= 0.0 or th["max_window_width_mm"] > _MAX_DIM_MM or th["min_window_width_mm"] > th["max_window_width_mm"]:
        raise LateralSinusWindowStepError(f"{prefix}.thresholds.width: INVALID")
    if th["min_window_height_mm"] <= 0.0 or th["max_window_height_mm"] > _MAX_DIM_MM or th["min_window_height_mm"] > th["max_window_height_mm"]:
        raise LateralSinusWindowStepError(f"{prefix}.thresholds.height: INVALID")
    if th["min_corner_radius_mm"] < 0.0 or th["min_corner_radius_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowStepError(f"{prefix}.thresholds.min_corner_radius_mm: INVALID")
    if (
        th["min_inferior_border_above_floor_mm"] < 0.0
        or th["max_inferior_border_above_floor_mm"] > _MAX_DIM_MM
        or th["min_inferior_border_above_floor_mm"] > th["max_inferior_border_above_floor_mm"]
    ):
        raise LateralSinusWindowStepError(f"{prefix}.thresholds.inferior_border: INVALID")
    if th["min_psaa_clearance_mm"] < 0.0 or th["min_psaa_clearance_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowStepError(f"{prefix}.thresholds.min_psaa_clearance_mm: INVALID")
    if th["max_safe_unmanaged_psaa_diameter_mm"] <= 0.0 or th["max_safe_unmanaged_psaa_diameter_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowStepError(f"{prefix}.thresholds.max_safe_unmanaged_psaa_diameter_mm: INVALID")
    if th["min_septum_and_root_clearance_mm"] < 0.0 or th["min_septum_and_root_clearance_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowStepError(f"{prefix}.thresholds.min_septum_and_root_clearance_mm: INVALID")
    if th["max_lateral_wall_thickness_mm"] <= 0.0 or th["max_lateral_wall_thickness_mm"] > _MAX_DIM_MM:
        raise LateralSinusWindowStepError(f"{prefix}.thresholds.max_lateral_wall_thickness_mm: INVALID")

    # Validate vessels + NFC/NFD/NFKC dedup
    raw_vessels = raw_qc["psaa_vessels"]
    if type(raw_vessels) is not tuple or len(raw_vessels) > _MAX_VESSELS:
        raise LateralSinusWindowStepError(f"{prefix}.psaa_vessels: INVALID_TUPLE_OR_EXCEEDS_MAX")
    vessels_clean: List[Dict[str, Any]] = []
    seen_vids: Set[str] = set()
    for v_idx, v_obj in enumerate(raw_vessels):
        try:
            vd = _validate_strict_dataclass_dict(
                v_obj,
                _VESSEL_FIELDS,
                label=f"{prefix}.psaa_vessels[{v_idx}]",
                expected_type=PsaaVesselCanalSpec,
            )
        except PhiF06GuardError as exc:
            raise LateralSinusWindowStepError(str(exc)) from None
        vid = _guard_id(vd["vessel_id"], f"{prefix}.psaa_vessels[{v_idx}].vessel_id")
        ckey = _canon_key(vid)
        if ckey in seen_vids:
            raise LateralSinusWindowStepError(f"{prefix}.psaa_vessels: DUPLICATE_VESSEL_ID")
        seen_vids.add(ckey)
        pts = _req_polyline(vd["points_lps"], f"{prefix}.psaa_vessels[{v_idx}].points_lps")
        diam = _req_float(vd["vessel_diameter_mm"], f"{prefix}.psaa_vessels[{v_idx}].vessel_diameter_mm")
        if diam <= 0.0 or diam > _MAX_DIM_MM:
            raise LateralSinusWindowStepError(f"{prefix}.psaa_vessels[{v_idx}].vessel_diameter_mm: OUT_OF_DOMAIN")
        intra = _req_bool(vd["is_intraosseous"], f"{prefix}.psaa_vessels[{v_idx}].is_intraosseous")
        vessels_clean.append({"vessel_id": vid, "points_lps": pts, "vessel_diameter_mm": diam, "is_intraosseous": intra})

    # Validate obstacles + NFC/NFD/NFKC dedup
    raw_obstacles = raw_qc["obstacles"]
    if type(raw_obstacles) is not tuple or len(raw_obstacles) > _MAX_OBSTACLES:
        raise LateralSinusWindowStepError(f"{prefix}.obstacles: INVALID_TUPLE_OR_EXCEEDS_MAX")
    obstacles_clean: List[Dict[str, Any]] = []
    seen_oids: Set[str] = set()
    for o_idx, o_obj in enumerate(raw_obstacles):
        try:
            od = _validate_strict_dataclass_dict(
                o_obj,
                _OBSTACLE_FIELDS,
                label=f"{prefix}.obstacles[{o_idx}]",
                expected_type=AntralSeptumObstacleSpec,
            )
        except PhiF06GuardError as exc:
            raise LateralSinusWindowStepError(str(exc)) from None
        oid = _guard_id(od["septum_id"], f"{prefix}.obstacles[{o_idx}].septum_id")
        ckey = _canon_key(oid)
        if ckey in seen_oids:
            raise LateralSinusWindowStepError(f"{prefix}.obstacles: DUPLICATE_SEPTUM_ID")
        seen_oids.add(ckey)
        kind = od["obstacle_kind"]
        if type(kind) is not str or kind not in _ALLOWED_OBSTACLES:
            raise LateralSinusWindowStepError(f"{prefix}.obstacles[{o_idx}].obstacle_kind: INVALID")
        pts = _req_polyline(od["points_lps"], f"{prefix}.obstacles[{o_idx}].points_lps")
        srad = _req_float(od["safety_radius_mm"], f"{prefix}.obstacles[{o_idx}].safety_radius_mm")
        if srad < 0.0 or srad > _MAX_DIM_MM:
            raise LateralSinusWindowStepError(f"{prefix}.obstacles[{o_idx}].safety_radius_mm: OUT_OF_DOMAIN")
        obstacles_clean.append({"septum_id": oid, "obstacle_kind": kind, "points_lps": pts, "safety_radius_mm": srad})

    # Validate metadata & closed failure reasons
    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise LateralSinusWindowStepError(f"{prefix}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise LateralSinusWindowStepError(f"{prefix}.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise LateralSinusWindowStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise LateralSinusWindowStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise LateralSinusWindowStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise LateralSinusWindowStepError(f"{prefix}.status: INVALID")
    passed = _req_bool(raw_qc["passed"], f"{prefix}.passed")
    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name=f"{prefix}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowStepError(str(exc)) from None

    # Independent analytical recomputation
    half_w = 0.5 * w
    half_h = 0.5 * h
    exp_area = _clean_zero(w * h - (4.0 - _MATH_PI) * r * r)
    exp_inf_h = _clean_zero(_dot3(_sub3(center, floor_pt), s_hat) - half_h)

    exp_min_psaa: Optional[float] = None
    exp_max_diam: Optional[float] = None
    psaa_viol = False
    large_hem = False
    psaa_clr_thr = th["min_psaa_clearance_mm"]
    psaa_clr_tol = _btol(psaa_clr_thr)
    psaa_diam_thr = th["max_safe_unmanaged_psaa_diameter_mm"]
    psaa_diam_tol = _btol(psaa_diam_thr)

    for vc in vessels_clean:
        d = _polyline_dist(vc["points_lps"], center, m_hat, s_hat, b_hat, half_w, half_h, r)
        diam = vc["vessel_diameter_mm"]
        clr = _clean_zero(d - 0.5 * diam)
        if exp_min_psaa is None or clr < exp_min_psaa:
            exp_min_psaa = clr
        if exp_max_diam is None or diam > exp_max_diam:
            exp_max_diam = diam
        if clr < psaa_clr_thr - psaa_clr_tol:
            psaa_viol = True
            if diam > psaa_diam_thr + psaa_diam_tol:
                large_hem = True

    exp_min_septum: Optional[float] = None
    exp_min_root: Optional[float] = None
    exp_min_foramen: Optional[float] = None
    for oc in obstacles_clean:
        d = _polyline_dist(oc["points_lps"], center, m_hat, s_hat, b_hat, half_w, half_h, r)
        clr = _clean_zero(d - oc["safety_radius_mm"])
        k = oc["obstacle_kind"]
        if k == "underwood_septum":
            if exp_min_septum is None or clr < exp_min_septum:
                exp_min_septum = clr
        elif k == "adjacent_tooth_root":
            if exp_min_root is None or clr < exp_min_root:
                exp_min_root = clr
        elif k == "infraorbital_foramen":
            if exp_min_foramen is None or clr < exp_min_foramen:
                exp_min_foramen = clr

    exp_reasons_list: List[str] = []
    if (
        w < th["min_window_width_mm"] - _btol(th["min_window_width_mm"])
        or w > th["max_window_width_mm"] + _btol(th["max_window_width_mm"])
    ):
        exp_reasons_list.append("WINDOW_WIDTH_OUT_OF_RANGE")
    if (
        h < th["min_window_height_mm"] - _btol(th["min_window_height_mm"])
        or h > th["max_window_height_mm"] + _btol(th["max_window_height_mm"])
    ):
        exp_reasons_list.append("WINDOW_HEIGHT_OUT_OF_RANGE")
    if r < th["min_corner_radius_mm"] - _btol(th["min_corner_radius_mm"]):
        exp_reasons_list.append("WINDOW_CORNER_RADIUS_TOO_SHARP")
    if (
        exp_inf_h < th["min_inferior_border_above_floor_mm"] - _btol(th["min_inferior_border_above_floor_mm"])
        or exp_inf_h > th["max_inferior_border_above_floor_mm"] + _btol(th["max_inferior_border_above_floor_mm"])
    ):
        exp_reasons_list.append("INFERIOR_BORDER_HEIGHT_OUT_OF_RANGE")
    if psaa_viol:
        exp_reasons_list.append("PSAA_VESSEL_CLEARANCE_VIOLATION")
    if large_hem:
        exp_reasons_list.append("LARGE_PSAA_HEMORRHAGE_RISK")

    obs_thr = th["min_septum_and_root_clearance_mm"]
    obs_tol = _btol(obs_thr)
    if exp_min_septum is not None and exp_min_septum < obs_thr - obs_tol:
        exp_reasons_list.append("ANTRAL_SEPTUM_INTERFERENCE")
    if (exp_min_root is not None and exp_min_root < obs_thr - obs_tol) or (
        exp_min_foramen is not None and exp_min_foramen < obs_thr - obs_tol
    ):
        exp_reasons_list.append("ADJACENT_ROOT_CLEARANCE_VIOLATION")
    if wall > th["max_lateral_wall_thickness_mm"] + _btol(th["max_lateral_wall_thickness_mm"]):
        exp_reasons_list.append("LATERAL_WALL_TOO_THICK")

    exp_reasons = tuple(exp_reasons_list)
    exp_passed = len(exp_reasons) == 0
    exp_status = "PASS" if exp_passed else "FAIL"

    # Cross-check persisted scalar metrics and verdict against independent recomputation
    if _req_int(raw_qc["n_psaa_vessels"], f"{prefix}.n_psaa_vessels") != len(vessels_clean):
        raise LateralSinusWindowStepError(f"{prefix}.n_psaa_vessels: MISMATCH_RECOMPUTED")
    if _req_int(raw_qc["n_obstacles"], f"{prefix}.n_obstacles") != len(obstacles_clean):
        raise LateralSinusWindowStepError(f"{prefix}.n_obstacles: MISMATCH_RECOMPUTED")

    act_area = _req_float(raw_qc["window_area_mm2"], f"{prefix}.window_area_mm2")
    if not _fmatch(act_area, exp_area):
        raise LateralSinusWindowStepError(f"{prefix}.window_area_mm2: MISMATCH_RECOMPUTED")
    act_inf_h = _req_float(
        raw_qc["inferior_border_height_above_floor_mm"],
        f"{prefix}.inferior_border_height_above_floor_mm",
    )
    if not _fmatch(act_inf_h, exp_inf_h):
        raise LateralSinusWindowStepError(f"{prefix}.inferior_border_height_above_floor_mm: MISMATCH_RECOMPUTED")

    checked_opt: Dict[str, Optional[float]] = {}
    for mkey, exp_v in (
        ("min_psaa_clearance_mm", exp_min_psaa),
        ("max_psaa_diameter_mm", exp_max_diam),
        ("min_septum_clearance_mm", exp_min_septum),
        ("min_root_clearance_mm", exp_min_root),
        ("min_foramen_clearance_mm", exp_min_foramen),
    ):
        act_v = raw_qc[mkey]
        if exp_v is None:
            if act_v is not None:
                raise LateralSinusWindowStepError(f"{prefix}.{mkey}: MUST_BE_NONE")
            checked_opt[mkey] = None
        else:
            af = _req_float(act_v, f"{prefix}.{mkey}")
            if not _fmatch(af, exp_v):
                raise LateralSinusWindowStepError(f"{prefix}.{mkey}: MISMATCH_RECOMPUTED")
            checked_opt[mkey] = af

    if reasons != exp_reasons or passed is not exp_passed or status != exp_status:
        raise LateralSinusWindowStepError(f"{prefix}.verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    row: Dict[str, Any] = {
        "case_id": case_id,
        "window_id": window_id,
        "status": status,
        "passed": passed,
        "width_mm": w,
        "height_mm": h,
        "corner_radius_mm": r,
        "lateral_wall_thickness_mm": wall,
        "window_area_mm2": act_area,
        "inferior_border_height_above_floor_mm": act_inf_h,
        "min_psaa_clearance_mm": checked_opt["min_psaa_clearance_mm"],
        "max_psaa_diameter_mm": checked_opt["max_psaa_diameter_mm"],
        "min_septum_clearance_mm": checked_opt["min_septum_clearance_mm"],
        "min_root_clearance_mm": checked_opt["min_root_clearance_mm"],
        "min_foramen_clearance_mm": checked_opt["min_foramen_clearance_mm"],
        "n_psaa_vessels": len(vessels_clean),
        "n_obstacles": len(obstacles_clean),
        "failure_reasons": list(reasons),
        "thresholds": th,
    }
    return row, reasons


def lateral_sinus_window_diagnostics(
    qc_results: Union[LateralSinusWindowQC, Sequence[LateralSinusWindowQC]],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False``
    chairside diagnostics JSON payload for lateral maxillary sinus-lift osteotomy window QC.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates ``review_graph``.
    """
    clean_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None and not isinstance(review_graph, _REVIEW_GRAPH_TYPE):
        raise LateralSinusWindowStepError("review_graph: MUST_BE_REVIEW_GRAPH_OR_NONE")

    if type(qc_results) is LateralSinusWindowQC:
        items: Tuple[Any, ...] = (qc_results,)
    elif type(qc_results) in (list, tuple):
        if len(qc_results) == 0:
            raise LateralSinusWindowStepError("qc_results: EMPTY_SEQUENCE")
        if len(qc_results) > _MAX_WINDOWS:
            raise LateralSinusWindowStepError("qc_results: EXCEEDS_MAX_WINDOWS")
        items = tuple(qc_results)
    else:
        raise LateralSinusWindowStepError("qc_results: INVALID_SEQUENCE_TYPE")

    window_rows: List[Dict[str, Any]] = []
    seen_window_keys: Set[str] = set()
    blocking_set: Set[str] = set()
    n_passed = 0
    n_failed = 0
    min_psaa_all: Optional[float] = None
    max_diam_all: Optional[float] = None
    min_septum_all: Optional[float] = None
    min_root_all: Optional[float] = None
    min_foramen_all: Optional[float] = None

    for idx, qc in enumerate(items):
        row, reasons = _verify_and_serialize_window_qc(qc, idx)
        wkey = _canon_key(row["window_id"])
        if wkey in seen_window_keys:
            raise LateralSinusWindowStepError("qc_results: DUPLICATE_WINDOW_ID")
        seen_window_keys.add(wkey)
        window_rows.append(row)

        if row["passed"]:
            n_passed += 1
        else:
            n_failed += 1
        blocking_set.update(reasons)

        v = row["min_psaa_clearance_mm"]
        if v is not None and (min_psaa_all is None or v < min_psaa_all):
            min_psaa_all = v
        v = row["max_psaa_diameter_mm"]
        if v is not None and (max_diam_all is None or v > max_diam_all):
            max_diam_all = v
        v = row["min_septum_clearance_mm"]
        if v is not None and (min_septum_all is None or v < min_septum_all):
            min_septum_all = v
        v = row["min_root_clearance_mm"]
        if v is not None and (min_root_all is None or v < min_root_all):
            min_root_all = v
        v = row["min_foramen_clearance_mm"]
        if v is not None and (min_foramen_all is None or v < min_foramen_all):
            min_foramen_all = v

    overall_passed = n_failed == 0
    overall_status = "PASS" if overall_passed else "FAIL"
    blocking_reasons = [code for code in _REASON_ORDER if code in blocking_set]

    payload: Dict[str, Any] = {
        "diagnostics_kind": "lateral_sinus_window_and_psaa_qc",
        "case_tag": clean_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_passed,
        "n_windows": len(window_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "min_psaa_clearance_mm_overall": min_psaa_all,
        "max_psaa_diameter_mm_overall": max_diam_all,
        "min_septum_clearance_mm_overall": min_septum_all,
        "min_root_clearance_mm_overall": min_root_all,
        "min_foramen_clearance_mm_overall": min_foramen_all,
        "blocking_reasons": blocking_reasons,
        "windows": window_rows,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
    }

    try:
        _validate_clean_nested_payload(
            payload,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise LateralSinusWindowStepError(str(exc)) from None

    try:
        _json_dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise LateralSinusWindowStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
