"""V2-151: Planned-vs-Actual 3D Guided Implant Placement Accuracy Deviation,
Vertical Depth Error & Anti-Rotation Clocking-Roll QC (BSP-M8-05).

RESEARCH ONLY — NOT FOR CLINICAL USE.

Design & governance invariants:
- Rigid-body kinematics in CBCT_LPS (mm), independent of site order. Each upper
  limit includes a numerical tolerance of ``1e-9 * max(1.0, abs(limit))``.
  Translating endpoints can round their differences. At the outer edge of that
  tolerance, even a one-ULP change can move a measurement across the cutoff.
- ZERO hardcoded clinical or vendor accuracy tolerances: all 9 thresholds are mandatory
  explicit caller inputs via :class:`PlacementDeviationThresholds`.
- Rodrigues transport along the shortest rotation, modulo ``360° / symmetry_fold``.
  Near opposite axes, rounding in the cross product can affect the rotation axis.
  Missing indices or unresolved antiparallel transport leave roll unmeasured
  and status UNKNOWN unless a measured deviation already warrants FAIL.
- Canonical PHI/F06 screening plus a local hexadecimal DICOM tag check.
- Scaled-norm safe on ``1e200`` and subnormal ``1e-320`` vectors; recursively rejects
  ``bool`` / ``np.bool_`` / ``UserList`` / ``deque`` / ``10**400`` / ``NaN`` / ``Inf`` /
  subclassed scalars & strings; rejects NFC/NFD/NFKC duplicate ``site_id``.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields as _dc_fields
import math as _math_mod
import re
import unicodedata as _unicodedata_mod
from typing import Any, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "PlacementDeviationQCError",
    "PLACEMENT_DEVIATION_ALLOWED_STATUSES",
    "PLACEMENT_DEVIATION_ALLOWED_SYMMETRY_FOLDS",
    "PLACEMENT_DEVIATION_FAILURE_REASON_ORDER",
    "PLACEMENT_DEVIATION_ALLOWED_FAILURE_REASONS",
    "ImplantPlacementPairSpec",
    "PlacementDeviationThresholds",
    "SitePlacementDeviation",
    "PlacementDeviationQC",
    "evaluate_placement_deviation_qc",
]

# Private module-load bindings so post-import monkeypatching cannot bypass guards or math.
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_ATAN2 = _math_mod.atan2
_DEGREES = _math_mod.degrees
_SQRT = _math_mod.sqrt
_FMOD = _math_mod.fmod
_FSUM = _math_mod.fsum
_NORMALIZE = _unicodedata_mod.normalize

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons


class PlacementDeviationQCError(ValueError):
    """Fail-closed domain or validation error for guided placement deviation QC."""


PLACEMENT_DEVIATION_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

PLACEMENT_DEVIATION_ALLOWED_SYMMETRY_FOLDS: FrozenSet[int] = frozenset({1, 2, 3, 4, 6, 8})

PLACEMENT_DEVIATION_FAILURE_REASON_ORDER: Tuple[str, ...] = (
    "CORONAL_3D_DEVIATION_EXCEEDED",
    "CORONAL_LATERAL_DEVIATION_EXCEEDED",
    "APICAL_3D_DEVIATION_EXCEEDED",
    "APICAL_LATERAL_DEVIATION_EXCEEDED",
    "VERTICAL_SHALLOW_SEATING_EXCEEDED",
    "VERTICAL_OVERDRILL_DEPTH_EXCEEDED",
    "ANGULAR_AXIS_DEVIATION_EXCEEDED",
    "INDEX_CLOCKING_ROLL_EXCEEDED",
    "IMPLANT_LENGTH_DISCREPANCY_EXCEEDED",
    "CLOCKING_INDEX_MISSING",
    "CLOCKING_TRANSPORT_AMBIGUOUS",
)

PLACEMENT_DEVIATION_ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(PLACEMENT_DEVIATION_FAILURE_REASON_ORDER)

_MAX_SITES: int = 256
_MAX_CONTAINER_NODES: int = 100_000
_MAX_COORD_MM: float = 1e9
_MAX_DIR_MAG: float = 1e305
_MAX_METRIC_MM: float = 1e9
_MIN_IMPLANT_LEN_MM: float = 1e-6
_UNIT_NORM_TOL: float = 1e-6
_ORTHO_TOL: float = 1e-6
_CROSS_EPS = 1e-12  # Unit axes, numerical resolution of the rotation plane.
_BOUNDARY_REL_TOL: float = 1e-9
_METRIC_MATCH_REL_TOL: float = 1e-9

_EXACT_REAL_SCALAR_TYPES = (
    int,
    float,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
)
_EXACT_INT_SCALAR_TYPES = (
    int,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
)


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _canonical_dup_key(text: str) -> str:
    return _NORMALIZE("NFKC", _NORMALIZE("NFC", text)).casefold()


# Also reject mixed prefixes, compact tags and separators inside a prefix.
_HEX_TAG = re.compile(
    r"(?:0[\W_]*x[\W_]*[0-9a-f]{4}[\W_]*(?:0[\W_]*x[\W_]*)?"
    r"|[0-9a-f]{4}[\W_]*0[\W_]*x[\W_]*)[0-9a-f]{4}"
)


def _validate_placement_identifier(value: Any, *, field_name: str) -> str:
    clean = _VALIDATE_CLEAN_ID(value, field_name=field_name)
    if _HEX_TAG.search(_canonical_dup_key(clean)):
        raise PhiF06GuardError("DICOM_IDENTIFIER_TAG")
    return clean


def _validate_clean_id_domain(value: Any, field_name: str) -> str:
    try:
        return _validate_placement_identifier(value, field_name=field_name)
    except PhiF06GuardError as exc:
        raise PlacementDeviationQCError(str(exc)) from None


def _coerce_strict_float(
    value: Any,
    label: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_METRIC_MM,
    exact_plain_float: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise PlacementDeviationQCError(f"{label}: boolean or None is not allowed")
    if exact_plain_float:
        if type(value) is not float:
            raise PlacementDeviationQCError(f"{label}: expected exact plain float")
        out = value
    else:
        if type(value) is np.ndarray:
            if value.ndim != 0 or value.dtype.kind not in ("i", "u", "f"):
                raise PlacementDeviationQCError(f"{label}: expected scalar finite real number")
            value = value.item()
            if isinstance(value, (bool, np.bool_)):
                raise PlacementDeviationQCError(f"{label}: boolean scalar is not allowed")
        if type(value) not in _EXACT_REAL_SCALAR_TYPES:
            raise PlacementDeviationQCError(f"{label}: expected standard finite real scalar")
        try:
            out = float(value)
        except (OverflowError, ValueError, TypeError):
            raise PlacementDeviationQCError(f"{label}: numeric value out of float64 range") from None
    if not _ISFINITE(out) or abs(out) > max_abs:
        raise PlacementDeviationQCError(f"{label}: non-finite or out-of-range float")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise PlacementDeviationQCError(f"{label}: value outside valid domain")
    return 0.0 if out == 0.0 else out


def _coerce_strict_int(
    value: Any,
    label: str,
    *,
    exact_plain_int: bool = False,
) -> int:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise PlacementDeviationQCError(f"{label}: boolean or None is not allowed")
    if exact_plain_int:
        if type(value) is not int:
            raise PlacementDeviationQCError(f"{label}: expected exact plain int")
        return value
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype.kind not in ("i", "u"):
            raise PlacementDeviationQCError(f"{label}: expected scalar integer")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise PlacementDeviationQCError(f"{label}: boolean scalar is not allowed")
    if type(value) not in _EXACT_INT_SCALAR_TYPES:
        raise PlacementDeviationQCError(f"{label}: expected standard integer scalar")
    try:
        return int(value)
    except (OverflowError, ValueError, TypeError):
        raise PlacementDeviationQCError(f"{label}: integer conversion failed") from None


def _iter_bounded_items(seq: Any, label: str, max_items: int, counter: List[int]) -> List[Any]:
    counter[0] += 1
    if counter[0] > _MAX_CONTAINER_NODES:
        raise PlacementDeviationQCError(f"{label}: container traversal limit exceeded")
    if seq is None or isinstance(
        seq, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset, np.ma.MaskedArray)
    ):
        raise PlacementDeviationQCError(f"{label}: expected ordered sequence")
    if type(seq) is np.ndarray:
        if seq.ndim == 0 or seq.dtype == bool or seq.dtype.kind == "b":
            raise PlacementDeviationQCError(f"{label}: boolean or 0-D array is not allowed")
        if len(seq) > max_items:
            raise PlacementDeviationQCError(f"{label}: sequence length exceeds bound")
        return list(seq)
    if not isinstance(seq, Iterable):
        raise PlacementDeviationQCError(f"{label}: expected iterable sequence")
    out: List[Any] = []
    for item in seq:
        counter[0] += 1
        if counter[0] > _MAX_CONTAINER_NODES or len(out) >= max_items:
            raise PlacementDeviationQCError(f"{label}: sequence exceeds maximum bound")
        out.append(item)
    return out


def _coerce_vec3(
    value: Any,
    label: str,
    *,
    max_abs: float = _MAX_COORD_MM,
    exact_plain_tuple: bool = False,
) -> Tuple[float, float, float]:
    if exact_plain_tuple:
        if type(value) is not tuple or len(value) != 3:
            raise PlacementDeviationQCError(f"{label}: expected 3-tuple of exact plain floats")
        return (
            _coerce_strict_float(value[0], f"{label}[0]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
            _coerce_strict_float(value[1], f"{label}[1]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
            _coerce_strict_float(value[2], f"{label}[2]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
        )
    if type(value) is np.ndarray:
        if value.shape != (3,) or value.dtype.kind not in ("i", "u", "f"):
            raise PlacementDeviationQCError(f"{label}: expected real numeric 3-vector")
    elif type(value) is not tuple and type(value) is not list:
        raise PlacementDeviationQCError(f"{label}: expected tuple, list or ndarray")
    if len(value) != 3:
        raise PlacementDeviationQCError(f"{label}: expected 3-element vector")
    try:
        return (
            _coerce_strict_float(value[0], f"{label}[0]", allow_negative=True, max_abs=max_abs),
            _coerce_strict_float(value[1], f"{label}[1]", allow_negative=True, max_abs=max_abs),
            _coerce_strict_float(value[2], f"{label}[2]", allow_negative=True, max_abs=max_abs),
        )
    except PlacementDeviationQCError:
        raise
    except Exception:
        raise PlacementDeviationQCError(f"{label}: invalid vector component") from None


def _scaled_norm3(x: float, y: float, z: float) -> float:
    """Overflow- and subnormal-underflow-safe 3-D Euclidean norm (safe on 1e200 and 1e-320)."""
    m = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(m) or m == 0.0:
        return 0.0
    sn = _HYPOT(x / m, y / m, z / m)
    prod = m * sn
    return prod if _ISFINITE(prod) else _math_mod.inf


def _normalize_vec3_scaled(x: float, y: float, z: float, label: str) -> Tuple[float, float, float]:
    """Scale-invariant unit-vector normalization safe on both 1e200 and subnormal 1e-320."""
    m = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(m) or m == 0.0:
        raise PlacementDeviationQCError(f"{label}: zero-length vector")
    sx, sy, sz = x / m, y / m, z / m
    sn = _HYPOT(sx, sy, sz)
    if not _ISFINITE(sn) or sn <= 0.0:
        raise PlacementDeviationQCError(f"{label}: non-finite vector norm")
    ux, uy, uz = sx / sn, sy / sn, sz / sn
    return (
        0.0 if ux == 0.0 else ux,
        0.0 if uy == 0.0 else uy,
        0.0 if uz == 0.0 else uz,
    )


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _orthogonalize_index_dir(
    raw_dir: Any,
    axis_unit: Tuple[float, float, float],
    label: str,
) -> Tuple[float, float, float]:
    """Normalize (scaled-norm safe on 1e200/1e-320) and orthogonally project index direction onto axis plane."""
    dx, dy, dz = _coerce_vec3(raw_dir, label, max_abs=_MAX_DIR_MAG)
    ux, uy, uz = _normalize_vec3_scaled(dx, dy, dz, label)
    proj = ux * axis_unit[0] + uy * axis_unit[1] + uz * axis_unit[2]
    px = ux - proj * axis_unit[0]
    py = uy - proj * axis_unit[1]
    pz = uz - proj * axis_unit[2]
    perp_n = _scaled_norm3(px, py, pz)
    if not _ISFINITE(perp_n) or perp_n < 1e-6:
        raise PlacementDeviationQCError(f"{label}: index direction is parallel to implant axis")
    return _normalize_vec3_scaled(px, py, pz, label)


def _safe_mean(values: Sequence[float]) -> float:
    out = _FSUM(values) / float(len(values))
    if not _ISFINITE(out):
        raise PlacementDeviationQCError("non-finite cohort mean")
    return 0.0 if out == 0.0 else out


def _safe_rms(values: Sequence[float]) -> float:
    m = max(abs(v) for v in values)
    if m == 0.0:
        return 0.0
    if not _ISFINITE(m):
        raise PlacementDeviationQCError("non-finite cohort RMS")
    mean_sq = _FSUM((v / m) ** 2 for v in values) / float(len(values))
    out = m * _SQRT(mean_sq)
    if not _ISFINITE(out):
        raise PlacementDeviationQCError("overflow computing cohort RMS")
    return 0.0 if out == 0.0 else out


_SiteMetrics = Tuple[
    float, float, float, float, float, float, float, float, float, float, float, Optional[float]
]


def _compute_site_metrics_from_spec(spec: ImplantPlacementPairSpec) -> _SiteMetrics:
    """Compute exact 3-D deviations, signed depth error, angular error & periodic clocking roll from spec."""
    vp = _sub3(spec.planned_apical_lps, spec.planned_coronal_lps)
    va = _sub3(spec.actual_apical_lps, spec.actual_coronal_lps)
    len_plan = _scaled_norm3(*vp)
    len_act = _scaled_norm3(*va)
    if not (_ISFINITE(len_plan) and _ISFINITE(len_act)) or len_plan < _MIN_IMPLANT_LEN_MM or len_act < _MIN_IMPLANT_LEN_MM:
        raise PlacementDeviationQCError("planned or actual implant length below minimum valid bound")
    u_plan = _normalize_vec3_scaled(*vp, "planned_axis")
    u_act = _normalize_vec3_scaled(*va, "actual_axis")
    len_disc = abs(len_act - len_plan)

    d_cor = _sub3(spec.actual_coronal_lps, spec.planned_coronal_lps)
    cor_3d = _scaled_norm3(*d_cor)
    dot_cor_u = _dot3(d_cor, u_plan)
    # Positive = coronal/shallow/proud; Negative = apical/over-drilled deep!
    signed_depth = -dot_cor_u
    shallow_mm = max(0.0, signed_depth)
    overdrill_mm = max(0.0, -signed_depth)
    cor_lat_vec = (
        d_cor[0] - dot_cor_u * u_plan[0],
        d_cor[1] - dot_cor_u * u_plan[1],
        d_cor[2] - dot_cor_u * u_plan[2],
    )
    cor_lat = _scaled_norm3(*cor_lat_vec)

    d_ap = _sub3(spec.actual_apical_lps, spec.planned_apical_lps)
    ap_3d = _scaled_norm3(*d_ap)
    dot_ap_u = _dot3(d_ap, u_plan)
    ap_lat_vec = (
        d_ap[0] - dot_ap_u * u_plan[0],
        d_ap[1] - dot_ap_u * u_plan[1],
        d_ap[2] - dot_ap_u * u_plan[2],
    )
    ap_lat = _scaled_norm3(*ap_lat_vec)

    cross_u = _cross3(u_plan, u_act)
    dot_u = _dot3(u_plan, u_act)
    sin_u = _scaled_norm3(*cross_u)
    ang_deg = _DEGREES(_ATAN2(sin_u, dot_u))

    clocking_deg: Optional[float] = None
    if spec.planned_index_dir_lps is not None and spec.actual_index_dir_lps is not None:
        idx_p = spec.planned_index_dir_lps
        idx_a = spec.actual_index_dir_lps
        # Rodrigues about the unit cross product avoids division by 1 + cos
        # near 180 degrees. Only parallel axes have a unique zero-tilt limit.
        idx_trans = None
        if sin_u > _CROSS_EPS:
            axis = tuple(v / sin_u for v in cross_u)
            tangent = _cross3(axis, idx_p)
            axial = (1.0 - dot_u) * _dot3(axis, idx_p)
            rotated = tuple(dot_u * idx_p[i] + sin_u * tangent[i] + axial * axis[i] for i in range(3))
            idx_trans = _normalize_vec3_scaled(*rotated, "transported_index_dir")
        elif dot_u > 0.0:
            idx_trans = idx_p
        if idx_trans is not None:
            raw_roll = _DEGREES(_ATAN2(_scaled_norm3(*_cross3(idx_trans, idx_a)), _dot3(idx_trans, idx_a)))
            period = 360.0 / float(spec.symmetry_fold)
            rem = _FMOD(abs(raw_roll), period)
            folded = min(rem, period - rem)
            clocking_deg = 0.0 if folded <= 1e-13 else folded

    vals = (len_plan, len_act, len_disc, cor_3d, cor_lat, signed_depth, shallow_mm, overdrill_mm, ap_3d, ap_lat, ang_deg)
    if not all(_ISFINITE(v) for v in vals) or (clocking_deg is not None and not _ISFINITE(clocking_deg)):
        raise PlacementDeviationQCError("non-finite placement deviation metric computed")
    return (
        0.0 if len_plan == 0.0 else len_plan,
        0.0 if len_act == 0.0 else len_act,
        0.0 if len_disc == 0.0 else len_disc,
        0.0 if cor_3d == 0.0 else cor_3d,
        0.0 if cor_lat == 0.0 else cor_lat,
        0.0 if signed_depth == 0.0 else signed_depth,
        0.0 if shallow_mm == 0.0 else shallow_mm,
        0.0 if overdrill_mm == 0.0 else overdrill_mm,
        0.0 if ap_3d == 0.0 else ap_3d,
        0.0 if ap_lat == 0.0 else ap_lat,
        0.0 if ang_deg == 0.0 else ang_deg,
        clocking_deg,
    )


# =============================================================================
# Public frozen dataclasses
# =============================================================================


@dataclass(frozen=True)
class ImplantPlacementPairSpec:
    """Planned vs actual post-op 3-D implant pose pair at one site in LPS (mm)."""

    site_id: str
    planned_coronal_lps: Tuple[float, float, float]
    planned_apical_lps: Tuple[float, float, float]
    actual_coronal_lps: Tuple[float, float, float]
    actual_apical_lps: Tuple[float, float, float]
    planned_index_dir_lps: Optional[Tuple[float, float, float]] = None
    actual_index_dir_lps: Optional[Tuple[float, float, float]] = None
    symmetry_fold: int = 1

    def __post_init__(self) -> None:
        clean_id = _validate_clean_id_domain(self.site_id, "site_id")
        p_cor = _coerce_vec3(self.planned_coronal_lps, "planned_coronal_lps", max_abs=_MAX_COORD_MM)
        p_ap = _coerce_vec3(self.planned_apical_lps, "planned_apical_lps", max_abs=_MAX_COORD_MM)
        a_cor = _coerce_vec3(self.actual_coronal_lps, "actual_coronal_lps", max_abs=_MAX_COORD_MM)
        a_ap = _coerce_vec3(self.actual_apical_lps, "actual_apical_lps", max_abs=_MAX_COORD_MM)

        vp = _sub3(p_ap, p_cor)
        va = _sub3(a_ap, a_cor)
        len_p = _scaled_norm3(*vp)
        len_a = _scaled_norm3(*va)
        if not (_ISFINITE(len_p) and _ISFINITE(len_a)) or len_p < _MIN_IMPLANT_LEN_MM or len_a < _MIN_IMPLANT_LEN_MM:
            raise PlacementDeviationQCError("planned and actual coronal/apical endpoints must be distinct (>= 1e-6 mm)")
        u_plan = _normalize_vec3_scaled(*vp, "planned_axis")
        u_act = _normalize_vec3_scaled(*va, "actual_axis")

        fold = _coerce_strict_int(self.symmetry_fold, "symmetry_fold")
        if fold not in PLACEMENT_DEVIATION_ALLOWED_SYMMETRY_FOLDS:
            raise PlacementDeviationQCError("symmetry_fold: must be in {1, 2, 3, 4, 6, 8}")

        if (self.planned_index_dir_lps is None) != (self.actual_index_dir_lps is None):
            raise PlacementDeviationQCError("planned_index_dir_lps and actual_index_dir_lps must both be set or both None")

        p_idx: Optional[Tuple[float, float, float]] = None
        a_idx: Optional[Tuple[float, float, float]] = None
        if self.planned_index_dir_lps is not None and self.actual_index_dir_lps is not None:
            p_idx = _orthogonalize_index_dir(self.planned_index_dir_lps, u_plan, "planned_index_dir_lps")
            a_idx = _orthogonalize_index_dir(self.actual_index_dir_lps, u_act, "actual_index_dir_lps")

        object.__setattr__(self, "site_id", clean_id)
        object.__setattr__(self, "planned_coronal_lps", p_cor)
        object.__setattr__(self, "planned_apical_lps", p_ap)
        object.__setattr__(self, "actual_coronal_lps", a_cor)
        object.__setattr__(self, "actual_apical_lps", a_ap)
        object.__setattr__(self, "planned_index_dir_lps", p_idx)
        object.__setattr__(self, "actual_index_dir_lps", a_idx)
        object.__setattr__(self, "symmetry_fold", fold)
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _PAIR_SPEC_FIELDS, label="pair_spec", expected_type=ImplantPlacementPairSpec)
        except PhiF06GuardError as exc:
            raise PlacementDeviationQCError(str(exc)) from None
        _validate_clean_id_domain(raw["site_id"], "site_id")
        p_cor = _coerce_vec3(raw["planned_coronal_lps"], "planned_coronal_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        p_ap = _coerce_vec3(raw["planned_apical_lps"], "planned_apical_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        a_cor = _coerce_vec3(raw["actual_coronal_lps"], "actual_coronal_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        a_ap = _coerce_vec3(raw["actual_apical_lps"], "actual_apical_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)

        vp = _sub3(p_ap, p_cor)
        va = _sub3(a_ap, a_cor)
        len_p = _scaled_norm3(*vp)
        len_a = _scaled_norm3(*va)
        if not (_ISFINITE(len_p) and _ISFINITE(len_a)) or len_p < _MIN_IMPLANT_LEN_MM or len_a < _MIN_IMPLANT_LEN_MM:
            raise PlacementDeviationQCError("planned and actual coronal/apical endpoints must be distinct (>= 1e-6 mm)")
        u_plan = _normalize_vec3_scaled(*vp, "planned_axis")
        u_act = _normalize_vec3_scaled(*va, "actual_axis")

        fold = _coerce_strict_int(raw["symmetry_fold"], "symmetry_fold", exact_plain_int=True)
        if fold not in PLACEMENT_DEVIATION_ALLOWED_SYMMETRY_FOLDS:
            raise PlacementDeviationQCError("symmetry_fold: must be in {1, 2, 3, 4, 6, 8}")

        p_idx = raw["planned_index_dir_lps"]
        a_idx = raw["actual_index_dir_lps"]
        if (p_idx is None) != (a_idx is None):
            raise PlacementDeviationQCError("planned_index_dir_lps and actual_index_dir_lps must both be set or both None")
        if p_idx is not None and a_idx is not None:
            p_u = _coerce_vec3(p_idx, "planned_index_dir_lps", max_abs=2.0, exact_plain_tuple=True)
            a_u = _coerce_vec3(a_idx, "actual_index_dir_lps", max_abs=2.0, exact_plain_tuple=True)
            if abs(_scaled_norm3(*p_u) - 1.0) > _UNIT_NORM_TOL or abs(_scaled_norm3(*a_u) - 1.0) > _UNIT_NORM_TOL:
                raise PlacementDeviationQCError("index direction vectors must be unit length")
            if abs(_dot3(p_u, u_plan)) > _ORTHO_TOL or abs(_dot3(a_u, u_act)) > _ORTHO_TOL:
                raise PlacementDeviationQCError("index direction vectors must be orthogonal to implant axes")


@dataclass(frozen=True)
class PlacementDeviationThresholds:
    """Mandatory explicit caller-supplied guided placement accuracy tolerances (zero defaults)."""

    max_coronal_3d_mm: float
    max_coronal_lateral_mm: float
    max_apical_3d_mm: float
    max_apical_lateral_mm: float
    max_shallow_depth_mm: float
    max_overdrill_depth_mm: float
    max_angular_deviation_deg: float
    max_clocking_roll_deg: float
    max_length_discrepancy_mm: float

    def __post_init__(self) -> None:
        c3 = _coerce_strict_float(self.max_coronal_3d_mm, "max_coronal_3d_mm", allow_zero=True)
        cl = _coerce_strict_float(self.max_coronal_lateral_mm, "max_coronal_lateral_mm", allow_zero=True)
        a3 = _coerce_strict_float(self.max_apical_3d_mm, "max_apical_3d_mm", allow_zero=True)
        al = _coerce_strict_float(self.max_apical_lateral_mm, "max_apical_lateral_mm", allow_zero=True)
        sh = _coerce_strict_float(self.max_shallow_depth_mm, "max_shallow_depth_mm", allow_zero=True)
        od = _coerce_strict_float(self.max_overdrill_depth_mm, "max_overdrill_depth_mm", allow_zero=True)
        ang = _coerce_strict_float(self.max_angular_deviation_deg, "max_angular_deviation_deg", allow_zero=True, max_abs=180.0)
        clk = _coerce_strict_float(self.max_clocking_roll_deg, "max_clocking_roll_deg", allow_zero=True, max_abs=180.0)
        ld = _coerce_strict_float(self.max_length_discrepancy_mm, "max_length_discrepancy_mm", allow_zero=True)
        object.__setattr__(self, "max_coronal_3d_mm", c3)
        object.__setattr__(self, "max_coronal_lateral_mm", cl)
        object.__setattr__(self, "max_apical_3d_mm", a3)
        object.__setattr__(self, "max_apical_lateral_mm", al)
        object.__setattr__(self, "max_shallow_depth_mm", sh)
        object.__setattr__(self, "max_overdrill_depth_mm", od)
        object.__setattr__(self, "max_angular_deviation_deg", ang)
        object.__setattr__(self, "max_clocking_roll_deg", clk)
        object.__setattr__(self, "max_length_discrepancy_mm", ld)
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(
                self, _THRESHOLDS_FIELDS, label="thresholds", expected_type=PlacementDeviationThresholds
            )
        except PhiF06GuardError as exc:
            raise PlacementDeviationQCError(str(exc)) from None
        _coerce_strict_float(raw["max_coronal_3d_mm"], "max_coronal_3d_mm", allow_zero=True, exact_plain_float=True)
        _coerce_strict_float(raw["max_coronal_lateral_mm"], "max_coronal_lateral_mm", allow_zero=True, exact_plain_float=True)
        _coerce_strict_float(raw["max_apical_3d_mm"], "max_apical_3d_mm", allow_zero=True, exact_plain_float=True)
        _coerce_strict_float(raw["max_apical_lateral_mm"], "max_apical_lateral_mm", allow_zero=True, exact_plain_float=True)
        _coerce_strict_float(raw["max_shallow_depth_mm"], "max_shallow_depth_mm", allow_zero=True, exact_plain_float=True)
        _coerce_strict_float(raw["max_overdrill_depth_mm"], "max_overdrill_depth_mm", allow_zero=True, exact_plain_float=True)
        _coerce_strict_float(
            raw["max_angular_deviation_deg"], "max_angular_deviation_deg", allow_zero=True, max_abs=180.0, exact_plain_float=True
        )
        _coerce_strict_float(
            raw["max_clocking_roll_deg"], "max_clocking_roll_deg", allow_zero=True, max_abs=180.0, exact_plain_float=True
        )
        _coerce_strict_float(
            raw["max_length_discrepancy_mm"], "max_length_discrepancy_mm", allow_zero=True, exact_plain_float=True
        )


@dataclass(frozen=True)
class SitePlacementDeviation:
    """Self-verifying per-site planned-vs-actual deviation record backed by its canonical spec."""

    spec: ImplantPlacementPairSpec
    site_id: str
    planned_length_mm: float
    actual_length_mm: float
    length_discrepancy_mm: float
    coronal_3d_mm: float
    coronal_lateral_mm: float
    signed_depth_error_mm: float
    shallow_depth_mm: float
    overdrill_depth_mm: float
    apical_3d_mm: float
    apical_lateral_mm: float
    angular_deviation_deg: float
    clocking_roll_deg: Optional[float]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        SitePlacementDeviation._validated_metrics(self)

    def _validated_metrics(self) -> _SiteMetrics:
        """Check persisted fields and return the measurements derived from geometry."""
        try:
            raw = _VALIDATE_STRICT_DC(self, _SITE_DEV_FIELDS, label="site_deviation", expected_type=SitePlacementDeviation)
        except PhiF06GuardError as exc:
            raise PlacementDeviationQCError(str(exc)) from None
        spec_obj = raw["spec"]
        if type(spec_obj) is not ImplantPlacementPairSpec:
            raise PlacementDeviationQCError("spec: expected exact ImplantPlacementPairSpec")
        ImplantPlacementPairSpec.validate(spec_obj)

        sid = _validate_clean_id_domain(raw["site_id"], "site_id")
        if sid != spec_obj.site_id:
            raise PlacementDeviationQCError("site_id does not match spec.site_id")

        metrics = _compute_site_metrics_from_spec(spec_obj)
        (
            exp_lp, exp_la, exp_ld,
            exp_c3, exp_cl, exp_sd, exp_sh, exp_od,
            exp_a3, exp_al, exp_ang, exp_clk,
        ) = metrics

        checks = (
            ("planned_length_mm", exp_lp, False, _MAX_METRIC_MM),
            ("actual_length_mm", exp_la, False, _MAX_METRIC_MM),
            ("length_discrepancy_mm", exp_ld, False, _MAX_METRIC_MM),
            ("coronal_3d_mm", exp_c3, False, _MAX_METRIC_MM),
            ("coronal_lateral_mm", exp_cl, False, _MAX_METRIC_MM),
            ("signed_depth_error_mm", exp_sd, True, _MAX_METRIC_MM),
            ("shallow_depth_mm", exp_sh, False, _MAX_METRIC_MM),
            ("overdrill_depth_mm", exp_od, False, _MAX_METRIC_MM),
            ("apical_3d_mm", exp_a3, False, _MAX_METRIC_MM),
            ("apical_lateral_mm", exp_al, False, _MAX_METRIC_MM),
            ("angular_deviation_deg", exp_ang, False, 180.0),
        )
        for fname, exp_val, allow_neg, max_abs in checks:
            got = _coerce_strict_float(raw[fname], fname, allow_negative=allow_neg, allow_zero=True, max_abs=max_abs, exact_plain_float=True)
            if abs(got - exp_val) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_val)):
                raise PlacementDeviationQCError(f"{fname}: tampered or inconsistent with persisted spec")

        clk_raw = raw["clocking_roll_deg"]
        if exp_clk is None:
            if clk_raw is not None:
                raise PlacementDeviationQCError("clocking_roll_deg must be None when transport is unavailable")
        else:
            got_clk = _coerce_strict_float(clk_raw, "clocking_roll_deg", allow_zero=True, max_abs=180.0, exact_plain_float=True)
            if abs(got_clk - exp_clk) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_clk)):
                raise PlacementDeviationQCError("clocking_roll_deg: tampered or inconsistent with persisted spec")
        return metrics


def _recompute_expected_classification(
    *,
    max_coronal_3d_mm: float,
    max_coronal_lateral_mm: float,
    max_apical_3d_mm: float,
    max_apical_lateral_mm: float,
    max_shallow_depth_mm: float,
    max_overdrill_depth_mm: float,
    max_angular_deviation_deg: float,
    max_clocking_roll_deg: Optional[float],
    max_length_discrepancy_mm: float,
    thresholds: PlacementDeviationThresholds,
    sites: Sequence[SitePlacementDeviation],
    n_measured: int,
) -> Tuple[Tuple[str, ...], str, bool]:
    reasons: List[str] = []
    if max_coronal_3d_mm > thresholds.max_coronal_3d_mm + _boundary_tol(thresholds.max_coronal_3d_mm):
        reasons.append("CORONAL_3D_DEVIATION_EXCEEDED")
    if max_coronal_lateral_mm > thresholds.max_coronal_lateral_mm + _boundary_tol(thresholds.max_coronal_lateral_mm):
        reasons.append("CORONAL_LATERAL_DEVIATION_EXCEEDED")
    if max_apical_3d_mm > thresholds.max_apical_3d_mm + _boundary_tol(thresholds.max_apical_3d_mm):
        reasons.append("APICAL_3D_DEVIATION_EXCEEDED")
    if max_apical_lateral_mm > thresholds.max_apical_lateral_mm + _boundary_tol(thresholds.max_apical_lateral_mm):
        reasons.append("APICAL_LATERAL_DEVIATION_EXCEEDED")
    if max_shallow_depth_mm > thresholds.max_shallow_depth_mm + _boundary_tol(thresholds.max_shallow_depth_mm):
        reasons.append("VERTICAL_SHALLOW_SEATING_EXCEEDED")
    if max_overdrill_depth_mm > thresholds.max_overdrill_depth_mm + _boundary_tol(thresholds.max_overdrill_depth_mm):
        reasons.append("VERTICAL_OVERDRILL_DEPTH_EXCEEDED")
    if max_angular_deviation_deg > thresholds.max_angular_deviation_deg + _boundary_tol(thresholds.max_angular_deviation_deg):
        reasons.append("ANGULAR_AXIS_DEVIATION_EXCEEDED")
    if (
        max_clocking_roll_deg is not None
        and max_clocking_roll_deg > thresholds.max_clocking_roll_deg + _boundary_tol(thresholds.max_clocking_roll_deg)
    ):
        reasons.append("INDEX_CLOCKING_ROLL_EXCEEDED")
    if max_length_discrepancy_mm > thresholds.max_length_discrepancy_mm + _boundary_tol(thresholds.max_length_discrepancy_mm):
        reasons.append("IMPLANT_LENGTH_DISCREPANCY_EXCEEDED")
    if reasons:
        return tuple(reasons), "FAIL", False
    # Every site has a fold and the clocking limit is mandatory, including fold 1.
    indexed = sum(site.spec.planned_index_dir_lps is not None for site in sites)
    if indexed < len(sites):
        reasons.append("CLOCKING_INDEX_MISSING")
    if n_measured < indexed:
        reasons.append("CLOCKING_TRANSPORT_AMBIGUOUS")
    return tuple(reasons), ("UNKNOWN" if reasons else "PASS"), not reasons


@dataclass(frozen=True)
class PlacementDeviationQC:
    """Self-verifying multi-site guided placement accuracy & clocking-roll QC result."""

    case_id: str
    thresholds: PlacementDeviationThresholds
    n_sites: int
    n_clocking_evaluated_sites: int
    site_results: Tuple[SitePlacementDeviation, ...]
    mean_coronal_3d_mm: float
    rms_coronal_3d_mm: float
    max_coronal_3d_mm: float
    mean_coronal_lateral_mm: float
    rms_coronal_lateral_mm: float
    max_coronal_lateral_mm: float
    mean_apical_3d_mm: float
    rms_apical_3d_mm: float
    max_apical_3d_mm: float
    mean_apical_lateral_mm: float
    rms_apical_lateral_mm: float
    max_apical_lateral_mm: float
    mean_signed_depth_error_mm: float
    rms_depth_error_mm: float
    max_shallow_depth_mm: float
    max_overdrill_depth_mm: float
    mean_angular_deviation_deg: float
    rms_angular_deviation_deg: float
    max_angular_deviation_deg: float
    mean_clocking_roll_deg: Optional[float]
    rms_clocking_roll_deg: Optional[float]
    max_clocking_roll_deg: Optional[float]
    max_length_discrepancy_mm: float
    passed: bool
    status: str
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _QC_FIELDS, label="placement_deviation_qc", expected_type=PlacementDeviationQC)
        except PhiF06GuardError as exc:
            raise PlacementDeviationQCError(str(exc)) from None

        _validate_clean_id_domain(raw["case_id"], "case_id")

        thr = raw["thresholds"]
        if type(thr) is not PlacementDeviationThresholds:
            raise PlacementDeviationQCError("thresholds: expected exact PlacementDeviationThresholds")
        PlacementDeviationThresholds.validate(thr)

        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise PlacementDeviationQCError("evidence_tier: must be 'ESTIMATED'")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise PlacementDeviationQCError("review_mode: must be 'draft_ai'")
        if type(raw["requires_doctor_confirmation"]) is not bool or raw["requires_doctor_confirmation"] is not True:
            raise PlacementDeviationQCError("requires_doctor_confirmation: must be True")
        if type(raw["phi_free"]) is not bool or raw["phi_free"] is not True:
            raise PlacementDeviationQCError("phi_free: must be True")

        n_sites = _coerce_strict_int(raw["n_sites"], "n_sites", exact_plain_int=True)
        n_clk = _coerce_strict_int(raw["n_clocking_evaluated_sites"], "n_clocking_evaluated_sites", exact_plain_int=True)
        if not (1 <= n_sites <= _MAX_SITES):
            raise PlacementDeviationQCError("n_sites out of valid range")
        if not (0 <= n_clk <= n_sites):
            raise PlacementDeviationQCError("n_clocking_evaluated_sites out of valid range")

        site_items = raw["site_results"]
        if type(site_items) is not tuple or len(site_items) != n_sites:
            raise PlacementDeviationQCError("site_results must be a tuple of length n_sites")

        seen_keys: set[str] = set()
        site_ids_order: List[str] = []
        c3_l: List[float] = []
        cl_l: List[float] = []
        a3_l: List[float] = []
        al_l: List[float] = []
        sd_l: List[float] = []
        sh_l: List[float] = []
        od_l: List[float] = []
        ang_l: List[float] = []
        clk_l: List[float] = []
        ld_l: List[float] = []

        for item in site_items:
            if type(item) is not SitePlacementDeviation:
                raise PlacementDeviationQCError("site_results: expected exact SitePlacementDeviation element")
            metrics = SitePlacementDeviation._validated_metrics(item)
            dk = _canonical_dup_key(item.site_id)
            if dk in seen_keys:
                raise PlacementDeviationQCError("site_results: duplicate site_id detected (NFC/NFD/NFKC)")
            seen_keys.add(dk)
            site_ids_order.append(item.site_id)
            # Stored metrics have a matching tolerance. Use geometry for all
            # aggregates and cutoffs so that tolerance cannot shift a verdict.
            _, _, ld, c3, cl, sd, sh, od, a3, al, ang, clk = metrics
            c3_l.append(c3)
            cl_l.append(cl)
            a3_l.append(a3)
            al_l.append(al)
            sd_l.append(sd)
            sh_l.append(sh)
            od_l.append(od)
            ang_l.append(ang)
            ld_l.append(ld)
            if clk is not None:
                clk_l.append(clk)

        if site_ids_order != sorted(site_ids_order):
            raise PlacementDeviationQCError("site_results must be canonically sorted by site_id")
        if len(clk_l) != n_clk:
            raise PlacementDeviationQCError("n_clocking_evaluated_sites does not match site_results")

        agg_checks = (
            ("mean_coronal_3d_mm", _safe_mean(c3_l), False, _MAX_METRIC_MM),
            ("rms_coronal_3d_mm", _safe_rms(c3_l), False, _MAX_METRIC_MM),
            ("max_coronal_3d_mm", max(c3_l), False, _MAX_METRIC_MM),
            ("mean_coronal_lateral_mm", _safe_mean(cl_l), False, _MAX_METRIC_MM),
            ("rms_coronal_lateral_mm", _safe_rms(cl_l), False, _MAX_METRIC_MM),
            ("max_coronal_lateral_mm", max(cl_l), False, _MAX_METRIC_MM),
            ("mean_apical_3d_mm", _safe_mean(a3_l), False, _MAX_METRIC_MM),
            ("rms_apical_3d_mm", _safe_rms(a3_l), False, _MAX_METRIC_MM),
            ("max_apical_3d_mm", max(a3_l), False, _MAX_METRIC_MM),
            ("mean_apical_lateral_mm", _safe_mean(al_l), False, _MAX_METRIC_MM),
            ("rms_apical_lateral_mm", _safe_rms(al_l), False, _MAX_METRIC_MM),
            ("max_apical_lateral_mm", max(al_l), False, _MAX_METRIC_MM),
            ("mean_signed_depth_error_mm", _safe_mean(sd_l), True, _MAX_METRIC_MM),
            ("rms_depth_error_mm", _safe_rms(sd_l), False, _MAX_METRIC_MM),
            ("max_shallow_depth_mm", max(sh_l), False, _MAX_METRIC_MM),
            ("max_overdrill_depth_mm", max(od_l), False, _MAX_METRIC_MM),
            ("mean_angular_deviation_deg", _safe_mean(ang_l), False, 180.0),
            ("rms_angular_deviation_deg", _safe_rms(ang_l), False, 180.0),
            ("max_angular_deviation_deg", max(ang_l), False, 180.0),
            ("max_length_discrepancy_mm", max(ld_l), False, _MAX_METRIC_MM),
        )
        for fname, exp_v, allow_neg, max_abs in agg_checks:
            got_v = _coerce_strict_float(raw[fname], fname, allow_negative=allow_neg, allow_zero=True, max_abs=max_abs, exact_plain_float=True)
            if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
                raise PlacementDeviationQCError(f"{fname}: inconsistent with site_results")

        max_clk: Optional[float]
        if n_clk == 0:
            if (
                raw["mean_clocking_roll_deg"] is not None
                or raw["rms_clocking_roll_deg"] is not None
                or raw["max_clocking_roll_deg"] is not None
            ):
                raise PlacementDeviationQCError("clocking aggregate metrics must be None when n_clocking_evaluated_sites == 0")
            max_clk = None
        else:
            exp_mean_clk = _safe_mean(clk_l)
            exp_rms_clk = _safe_rms(clk_l)
            exp_max_clk = max(clk_l)
            for fname, exp_v in (
                ("mean_clocking_roll_deg", exp_mean_clk),
                ("rms_clocking_roll_deg", exp_rms_clk),
                ("max_clocking_roll_deg", exp_max_clk),
            ):
                got_v = _coerce_strict_float(raw[fname], fname, allow_zero=True, max_abs=180.0, exact_plain_float=True)
                if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
                    raise PlacementDeviationQCError(f"{fname}: inconsistent with site_results")
            max_clk = exp_max_clk

        passed_v = raw["passed"]
        if type(passed_v) is not bool:
            raise PlacementDeviationQCError("passed: expected exact bool")
        status_v = raw["status"]
        if type(status_v) is not str or status_v not in PLACEMENT_DEVIATION_ALLOWED_STATUSES:
            raise PlacementDeviationQCError("status: invalid QC status")
        try:
            reasons_v = _VALIDATE_CLOSED_REASONS(
                raw["failure_reasons"], PLACEMENT_DEVIATION_ALLOWED_FAILURE_REASONS, field_name="failure_reasons"
            )
        except PhiF06GuardError as exc:
            raise PlacementDeviationQCError(str(exc)) from None

        exp_reasons, exp_status, exp_passed = _recompute_expected_classification(
            max_coronal_3d_mm=max(c3_l),
            max_coronal_lateral_mm=max(cl_l),
            max_apical_3d_mm=max(a3_l),
            max_apical_lateral_mm=max(al_l),
            max_shallow_depth_mm=max(sh_l),
            max_overdrill_depth_mm=max(od_l),
            max_angular_deviation_deg=max(ang_l),
            max_clocking_roll_deg=max_clk,
            max_length_discrepancy_mm=max(ld_l),
            thresholds=thr,
            sites=site_items,
            n_measured=len(clk_l),
        )
        if reasons_v != exp_reasons or status_v != exp_status or passed_v != exp_passed:
            raise PlacementDeviationQCError("status, passed, or failure_reasons inconsistent with measured deviations")


_PAIR_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ImplantPlacementPairSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PlacementDeviationThresholds))
_SITE_DEV_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SitePlacementDeviation))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PlacementDeviationQC))


# =============================================================================
# Public evaluator
# =============================================================================


def evaluate_placement_deviation_qc(
    pairs: Sequence[ImplantPlacementPairSpec],
    *,
    thresholds: PlacementDeviationThresholds,
    case_id: str = "DEV-46",
) -> PlacementDeviationQC:
    """Evaluate planned-vs-actual 3-D guided implant placement deviation, vertical depth
    error, and periodic anti-rotation clocking roll. PASS requires roll at every site.
    """
    clean_case_id = _validate_clean_id_domain(case_id, "case_id")

    if type(thresholds) is not PlacementDeviationThresholds:
        raise PlacementDeviationQCError("thresholds: expected exact PlacementDeviationThresholds")
    PlacementDeviationThresholds.validate(thresholds)

    counter = [0]
    try:
        raw_pairs = _iter_bounded_items(pairs, "pairs", _MAX_SITES, counter)
    except Exception:
        raise PlacementDeviationQCError("pairs: invalid or oversized sequence") from None
    if len(raw_pairs) < 1:
        raise PlacementDeviationQCError("pairs: at least one ImplantPlacementPairSpec is required")

    seen_keys: set[str] = set()
    validated_pairs: List[ImplantPlacementPairSpec] = []
    for idx, p_obj in enumerate(raw_pairs):
        if type(p_obj) is not ImplantPlacementPairSpec:
            raise PlacementDeviationQCError(f"pairs[{idx}]: expected exact ImplantPlacementPairSpec")
        ImplantPlacementPairSpec.validate(p_obj)
        dk = _canonical_dup_key(p_obj.site_id)
        if dk in seen_keys:
            raise PlacementDeviationQCError("pairs: duplicate site_id detected (NFC/NFD/NFKC)")
        seen_keys.add(dk)
        validated_pairs.append(p_obj)

    pairs_sorted = sorted(validated_pairs, key=lambda p: p.site_id)

    site_results_list: List[SitePlacementDeviation] = []
    for p_obj in pairs_sorted:
        (
            len_p, len_a, len_d,
            c3, cl, sd, sh, od,
            a3, al, ang, clk,
        ) = _compute_site_metrics_from_spec(p_obj)
        site_results_list.append(
            SitePlacementDeviation(
                spec=p_obj,
                site_id=p_obj.site_id,
                planned_length_mm=len_p,
                actual_length_mm=len_a,
                length_discrepancy_mm=len_d,
                coronal_3d_mm=c3,
                coronal_lateral_mm=cl,
                signed_depth_error_mm=sd,
                shallow_depth_mm=sh,
                overdrill_depth_mm=od,
                apical_3d_mm=a3,
                apical_lateral_mm=al,
                angular_deviation_deg=ang,
                clocking_roll_deg=clk,
            )
        )

    site_tup = tuple(site_results_list)
    c3_l = [s.coronal_3d_mm for s in site_tup]
    cl_l = [s.coronal_lateral_mm for s in site_tup]
    a3_l = [s.apical_3d_mm for s in site_tup]
    al_l = [s.apical_lateral_mm for s in site_tup]
    sd_l = [s.signed_depth_error_mm for s in site_tup]
    sh_l = [s.shallow_depth_mm for s in site_tup]
    od_l = [s.overdrill_depth_mm for s in site_tup]
    ang_l = [s.angular_deviation_deg for s in site_tup]
    ld_l = [s.length_discrepancy_mm for s in site_tup]
    clk_l = [s.clocking_roll_deg for s in site_tup if s.clocking_roll_deg is not None]

    mean_clk: Optional[float] = _safe_mean(clk_l) if clk_l else None
    rms_clk: Optional[float] = _safe_rms(clk_l) if clk_l else None
    max_clk: Optional[float] = max(clk_l) if clk_l else None

    reasons, status, passed = _recompute_expected_classification(
        max_coronal_3d_mm=max(c3_l),
        max_coronal_lateral_mm=max(cl_l),
        max_apical_3d_mm=max(a3_l),
        max_apical_lateral_mm=max(al_l),
        max_shallow_depth_mm=max(sh_l),
        max_overdrill_depth_mm=max(od_l),
        max_angular_deviation_deg=max(ang_l),
        max_clocking_roll_deg=max_clk,
        max_length_discrepancy_mm=max(ld_l),
        thresholds=thresholds,
        sites=site_tup,
        n_measured=len(clk_l),
    )

    return PlacementDeviationQC(
        case_id=clean_case_id,
        thresholds=thresholds,
        n_sites=len(site_tup),
        n_clocking_evaluated_sites=len(clk_l),
        site_results=site_tup,
        mean_coronal_3d_mm=_safe_mean(c3_l),
        rms_coronal_3d_mm=_safe_rms(c3_l),
        max_coronal_3d_mm=max(c3_l),
        mean_coronal_lateral_mm=_safe_mean(cl_l),
        rms_coronal_lateral_mm=_safe_rms(cl_l),
        max_coronal_lateral_mm=max(cl_l),
        mean_apical_3d_mm=_safe_mean(a3_l),
        rms_apical_3d_mm=_safe_rms(a3_l),
        max_apical_3d_mm=max(a3_l),
        mean_apical_lateral_mm=_safe_mean(al_l),
        rms_apical_lateral_mm=_safe_rms(al_l),
        max_apical_lateral_mm=max(al_l),
        mean_signed_depth_error_mm=_safe_mean(sd_l),
        rms_depth_error_mm=_safe_rms(sd_l),
        max_shallow_depth_mm=max(sh_l),
        max_overdrill_depth_mm=max(od_l),
        mean_angular_deviation_deg=_safe_mean(ang_l),
        rms_angular_deviation_deg=_safe_rms(ang_l),
        max_angular_deviation_deg=max(ang_l),
        mean_clocking_roll_deg=mean_clk,
        rms_clocking_roll_deg=rms_clk,
        max_clocking_roll_deg=max_clk,
        max_length_discrepancy_mm=max(ld_l),
        passed=passed,
        status=status,
        failure_reasons=reasons,
    )
