"""V2-163 (BSP-M7-16): Immediate All-on-X provisional denture-conversion pick-up cylinder QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Pure-Python/NumPy, deterministic, SE(3)-invariant (including ``||t|| = 1000 mm``), permutation-invariant
kinematic and restorative clearance QC for chairside temporary titanium pick-up cylinders seated on
multi-unit abutments (MUAs) or implant platforms during immediate-loading denture conversion.

Verifies every cylinder strictly against caller-supplied limits (zero hardcoded clinical or vendor
defaults), failing closed if any cylinder axis fails to emerge coronally toward the opposing occlusal
plane (``dot(axis_unit, occlusal_up_unit) <= 1e-6 + 1e-14``, resolved in exact rational arithmetic
at the boundary so float64 pose-transform rounding cannot admit a horizontal axis):
1. Trimmed chimney retention height (``min_trimmed_retention_height_mm``).
2. Mechanical acrylic retention grooves (``min_retention_grooves``).
3. Continuous 3D rim-worst-case opposing occlusal plane clearance, accounting for tilted top/base
   cylinder rim overhang ``outer_radius_mm * ||axis x occlusal_up||``.
4. Conservative surrounding conversion-denture acrylic/PMMA buccolingual wall thickness lower bound
   accounting for cylinder radius, the base's buccolingual offset from the prosthesis midline
   (``base_buccolingual_offset_mm``, default 0.0) and coronal buccolingual projection
   ``trimmed_height_mm * |dot(axis, labial_dir_perp)|`` against orthogonalized ``labial_dir_perp``.
5. Conservative 3D capsule-envelope pairwise cylinder-to-cylinder clearance (exact segment-to-segment
   distance over ``[0, trimmed_height_mm]`` minus the sum of outer radii) across every cylinder pair.
6. Labial esthetic screw-channel emergence alignment evaluated against the orthogonalized horizontal
   labial direction ``labial_dir_perp`` (``dot(axis, labial_dir_perp) <= max_labial_flare_component_cos``
   and ``angle(axis, labial_dir_perp) >= labial_emergence_margin_deg``).

All string identifiers, dataclass integrity checks, and closed failure-reason allowlists reuse
canonical :mod:`ivn.phi_f06_guard` bound at module load (zero duplicated regexes).
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, fields as _dc_fields
from decimal import Context as _DecimalContext, Decimal as _Decimal, localcontext as _decimal_localcontext
from fractions import Fraction as _Fraction
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS as _DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError as _PhiF06GuardError,
    validate_clean_identifier as _guard_validate_clean_identifier,
    validate_closed_failure_reasons as _guard_validate_closed_failure_reasons,
    validate_strict_dataclass_dict as _guard_validate_strict_dataclass_dict,
)

__all__ = [
    "ProvisionalPickupQCError",
    "PROVISIONAL_PICKUP_ALLOWED_STATUSES",
    "PROVISIONAL_PICKUP_FAILURE_REASONS",
    "PROVISIONAL_PICKUP_FAILURE_REASON_SET",
    "PickupCylinderSpec",
    "ConversionProsthesisEnvelopeSpec",
    "ProvisionalPickupThresholds",
    "ProvisionalPickupQC",
    "evaluate_provisional_pickup_qc",
]


class ProvisionalPickupQCError(ValueError):
    """Fail-closed error for invalid geometry, tampered QC results, or PHI/F06 violations."""


PROVISIONAL_PICKUP_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL"})
PROVISIONAL_PICKUP_FAILURE_REASONS: Tuple[str, ...] = (
    "CYLINDER_RETENTION_HEIGHT_TOO_SHORT",
    "INSUFFICIENT_RETENTION_GROOVES",
    "OPPOSING_OCCLUSAL_INTERFERENCE",
    "PROVISIONAL_ACRYLIC_WALL_TOO_THIN",
    "INTER_CYLINDER_COLLISION_OR_CROWDING",
    "LABIAL_ESTHETIC_EMERGENCE_VIOLATION",
)
PROVISIONAL_PICKUP_FAILURE_REASON_SET: FrozenSet[str] = frozenset(PROVISIONAL_PICKUP_FAILURE_REASONS)

# Module-load-bound guard and exact-arithmetic references (immune to post-import monkeypatching).
_VALIDATE_CLEAN_ID = _guard_validate_clean_identifier
_VALIDATE_STRICT_DC = _guard_validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = _guard_validate_closed_failure_reasons
_PHI_GUARD_ERROR = _PhiF06GuardError
_DICOM_GEOMETRY_KEYS: FrozenSet[str] = frozenset(_DICOM_GEOMETRY_ALLOWLIST_KEYS)
_FRACTION_CLS = _Fraction
_DECIMAL_CLS = _Decimal
_DECIMAL_CTX_CLS = _DecimalContext
_DECIMAL_LOCALCONTEXT = _decimal_localcontext
_D_ZERO = _DECIMAL_CLS(0)
_D_MIN_DENOM = _DECIMAL_CLS("1e-120")

# Exact rational cutoff: 1e-6 plus conservative 1e-14 float64 SO(3) rounding guard (1.00000001e-6).
_CUTOFF_NUM_SQ = 100_000_001 ** 2
_CUTOFF_DEN_SQ = (10 ** 14) ** 2
_CORONAL_FAST_FAIL_COS = 1e-6 - 1e-11
_CORONAL_EXACT_TRIGGER_COS = 1e-6 + 1e-11
_LABIAL_EXACT_TRIGGER_SIN = 0.1

_MAX_COORD_MM = 1.0e9
_MAX_LENGTH_MM = 1.0e6
_MAX_CYLINDERS = 64
_MAX_GROOVES = 10_000
_CONCRETE_NP_INTS: Tuple[type, ...] = tuple(
    dict.fromkeys(
        (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.longlong,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
            np.ulonglong,
        )
    )
)
_CONCRETE_NP_FLOATS: Tuple[type, ...] = (
    np.float16,
    np.float32,
    np.float64,
)


def _btol(threshold: float) -> float:
    """Scale-aware ULP boundary tolerance for SE(3) 1000 mm consistency."""
    return 1e-9 * max(1.0, abs(threshold))


def _canonical_id_key(text: str) -> str:
    """Normalize identifier across NFC/NFD/NFKC and casefold for duplicate detection."""
    return unicodedata.normalize("NFKC", text).casefold()


def _clean_id(value: object, field_name: str) -> str:
    try:
        cleaned = _VALIDATE_CLEAN_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except _PHI_GUARD_ERROR as exc:
        raise ProvisionalPickupQCError(str(exc)) from None
    if cleaned in _DICOM_GEOMETRY_KEYS:
        raise ProvisionalPickupQCError(f"{field_name}: PHI_MARKER_DETECTED")
    return cleaned


def _coerce_finite_float(
    value: object,
    field_name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_LENGTH_MM,
) -> float:
    """Coerce exact Python/NumPy real scalar (no bool, no subclasses, no 10**400) to exact float."""
    vt = type(value)
    if vt is bool or vt is np.bool_:
        raise ProvisionalPickupQCError(f"{field_name}: BOOL_NOT_ALLOWED")
    if vt is float or vt is int or vt in _CONCRETE_NP_FLOATS or vt in _CONCRETE_NP_INTS:
        try:
            fval = float(value)
        except (OverflowError, TypeError, ValueError):
            raise ProvisionalPickupQCError(f"{field_name}: SCALAR_OVERFLOW_OR_INVALID") from None
    else:
        raise ProvisionalPickupQCError(f"{field_name}: INVALID_SCALAR_TYPE")

    if not math.isfinite(fval):
        raise ProvisionalPickupQCError(f"{field_name}: NON_FINITE_SCALAR")
    if max_abs is not None and abs(fval) > max_abs:
        raise ProvisionalPickupQCError(f"{field_name}: SCALAR_OUT_OF_RANGE")
    if not allow_negative and fval < 0.0:
        raise ProvisionalPickupQCError(f"{field_name}: NEGATIVE_NOT_ALLOWED")
    if not allow_zero and fval == 0.0:
        raise ProvisionalPickupQCError(f"{field_name}: ZERO_NOT_ALLOWED")
    # Canonicalize -0.0 to 0.0 for deterministic serialization and comparison.
    return 0.0 if fval == 0.0 else fval


def _coerce_nonneg_int(value: object, field_name: str, *, max_val: int = _MAX_GROOVES) -> int:
    """Coerce exact Python/NumPy integer (no bool, no float, no subclasses) to exact int."""
    vt = type(value)
    if vt is bool or vt is np.bool_:
        raise ProvisionalPickupQCError(f"{field_name}: BOOL_NOT_ALLOWED")
    if vt is int or vt in _CONCRETE_NP_INTS:
        try:
            ival = int(value)
        except (OverflowError, TypeError, ValueError):
            raise ProvisionalPickupQCError(f"{field_name}: INT_INVALID") from None
    else:
        raise ProvisionalPickupQCError(f"{field_name}: INVALID_INT_TYPE")
    if ival < 0 or ival > max_val:
        raise ProvisionalPickupQCError(f"{field_name}: INT_OUT_OF_RANGE")
    return ival


def _coerce_vec3(
    value: object,
    field_name: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Validate and convert exact tuple/list/1D-ndarray of 3 finite scalars to Tuple[float, float, float]."""
    vt = type(value)
    if vt is tuple or vt is list:
        if len(value) != 3:
            raise ProvisionalPickupQCError(f"{field_name}: MUST_HAVE_LENGTH_3")
        raw_items = value
    elif vt is np.ndarray:
        if value.ndim != 1 or value.shape != (3,):
            raise ProvisionalPickupQCError(f"{field_name}: MUST_HAVE_SHAPE_3")
        if value.dtype == np.bool_ or value.dtype == object:
            raise ProvisionalPickupQCError(f"{field_name}: INVALID_ARRAY_DTYPE")
        if value.dtype.type not in _CONCRETE_NP_FLOATS and value.dtype.type not in _CONCRETE_NP_INTS:
            raise ProvisionalPickupQCError(f"{field_name}: INVALID_ARRAY_DTYPE")
        raw_items = (value[0], value[1], value[2])
    else:
        raise ProvisionalPickupQCError(f"{field_name}: INVALID_VEC3_CONTAINER")

    return (
        _coerce_finite_float(raw_items[0], f"{field_name}[0]", max_abs=max_abs),
        _coerce_finite_float(raw_items[1], f"{field_name}[1]", max_abs=max_abs),
        _coerce_finite_float(raw_items[2], f"{field_name}[2]", max_abs=max_abs),
    )


def _check_strict_float_tuple3(
    value: object,
    field_name: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Strict post-construction validator requiring exact tuple of 3 exact finite floats."""
    if type(value) is not tuple or len(value) != 3:
        raise ProvisionalPickupQCError(f"{field_name}: MUST_BE_EXACT_FLOAT_TUPLE3")
    out: List[float] = []
    for idx, comp in enumerate(value):
        if type(comp) is not float or not math.isfinite(comp):
            raise ProvisionalPickupQCError(f"{field_name}[{idx}]: MUST_BE_EXACT_FINITE_FLOAT")
        if max_abs is not None and abs(comp) > max_abs:
            raise ProvisionalPickupQCError(f"{field_name}[{idx}]: SCALAR_OUT_OF_RANGE")
        out.append(comp)
    return (out[0], out[1], out[2])


def _unit_vec3(vec: Tuple[float, float, float], field_name: str) -> Tuple[float, float, float]:
    """Overflow/underflow-safe unit normalization covering IEEE-754 ``[5e-324, 1.79e308]``."""
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise ProvisionalPickupQCError(f"{field_name}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz)):
        raise ProvisionalPickupQCError(f"{field_name}: DIRECTION_SCALING_FAILED")
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm <= 0.0:
        raise ProvisionalPickupQCError(f"{field_name}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = sx / norm, sy / norm, sz / norm
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise ProvisionalPickupQCError(f"{field_name}: UNIT_VECTOR_NONFINITE")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.fsum((a[0] * b[0], a[1] * b[1], a[2] * b[2]))


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add_scaled3(
    a: Tuple[float, float, float],
    scale: float,
    b: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    return (a[0] + scale * b[0], a[1] + scale * b[1], a[2] + scale * b[2])


def _point_to_segment_dist3_origin(
    pt: Tuple[float, float, float],
    seg_start: Tuple[float, float, float],
    seg_unit: Tuple[float, float, float],
    seg_len: float,
) -> float:
    """Exact 3D Euclidean distance from ``pt`` to segment ``[seg_start, seg_start + seg_len*seg_unit]``."""
    rel = _sub3(pt, seg_start)
    if seg_len <= 0.0:
        return math.hypot(rel[0], rel[1], rel[2])
    u_sq = _dot3(seg_unit, seg_unit)
    if u_sq <= 0.0:
        return math.hypot(rel[0], rel[1], rel[2])
    proj = _dot3(rel, seg_unit) / u_sq
    if proj < 0.0:
        proj = 0.0
    elif proj > seg_len:
        proj = seg_len
    diff = (
        rel[0] - proj * seg_unit[0],
        rel[1] - proj * seg_unit[1],
        rel[2] - proj * seg_unit[2],
    )
    return math.hypot(diff[0], diff[1], diff[2])


def _is_strictly_coronal_exact(
    axis_raw: Tuple[float, float, float],
    occ_raw: Tuple[float, float, float],
) -> bool:
    """Exact rational coronal emergence check: ``cos(axis_raw, occ_raw) > 1e-6 + 1e-14``."""
    af = (_FRACTION_CLS(axis_raw[0]), _FRACTION_CLS(axis_raw[1]), _FRACTION_CLS(axis_raw[2]))
    nf = (_FRACTION_CLS(occ_raw[0]), _FRACTION_CLS(occ_raw[1]), _FRACTION_CLS(occ_raw[2]))
    an = af[0] * nf[0] + af[1] * nf[1] + af[2] * nf[2]
    if an <= 0:
        return False
    aa = af[0] * af[0] + af[1] * af[1] + af[2] * af[2]
    nn = nf[0] * nf[0] + nf[1] * nf[1] + nf[2] * nf[2]
    if aa <= 0 or nn <= 0:
        return False
    return (an * an) * _CUTOFF_DEN_SQ > _CUTOFF_NUM_SQ * aa * nn


def _orthogonalize_labial_unit(
    lab_raw: Tuple[float, float, float],
    occ_raw: Tuple[float, float, float],
    u_lab: Tuple[float, float, float],
    u_occ: Tuple[float, float, float],
    field_name: str,
) -> Tuple[float, float, float]:
    """Compute unit horizontal labial direction strictly orthogonal to ``occlusal_up_normal_lps``.

    Uses exact rational orthogonal projection + 80-digit Decimal normalization whenever ``lab_raw``
    is near-collinear with ``occ_raw`` (eliminating catastrophic cancellation and parallel-component
    amplification), and a second Gram-Schmidt re-orthogonalization pass in the well-conditioned regime.
    """
    lab_dot_occ = _dot3(u_lab, u_occ)
    lab_proj = (
        u_lab[0] - lab_dot_occ * u_occ[0],
        u_lab[1] - lab_dot_occ * u_occ[1],
        u_lab[2] - lab_dot_occ * u_occ[2],
    )
    lab_proj_norm = math.hypot(lab_proj[0], lab_proj[1], lab_proj[2])
    if not math.isfinite(lab_proj_norm) or lab_proj_norm < _LABIAL_EXACT_TRIGGER_SIN:
        lf = (_FRACTION_CLS(lab_raw[0]), _FRACTION_CLS(lab_raw[1]), _FRACTION_CLS(lab_raw[2]))
        nf = (_FRACTION_CLS(occ_raw[0]), _FRACTION_CLS(occ_raw[1]), _FRACTION_CLS(occ_raw[2]))
        ll = lf[0] * lf[0] + lf[1] * lf[1] + lf[2] * lf[2]
        nn = nf[0] * nf[0] + nf[1] * nf[1] + nf[2] * nf[2]
        ln = lf[0] * nf[0] + lf[1] * nf[1] + lf[2] * nf[2]
        p0 = nn * lf[0] - ln * nf[0]
        p1 = nn * lf[1] - ln * nf[1]
        p2 = nn * lf[2] - ln * nf[2]
        pp = p0 * p0 + p1 * p1 + p2 * p2
        if ll <= 0 or nn <= 0 or pp * _CUTOFF_DEN_SQ <= _CUTOFF_NUM_SQ * nn * nn * ll:
            raise ProvisionalPickupQCError(f"{field_name}: PARALLEL_TO_OCCLUSAL_NORMAL")
        p_max = max(abs(p0), abs(p1), abs(p2))
        s0, s1, s2 = p0 / p_max, p1 / p_max, p2 / p_max
        with _DECIMAL_LOCALCONTEXT(_DECIMAL_CTX_CLS(prec=80, Emax=999999, Emin=-999999)):
            d0 = _DECIMAL_CLS(s0.numerator) / _DECIMAL_CLS(s0.denominator)
            d1 = _DECIMAL_CLS(s1.numerator) / _DECIMAL_CLS(s1.denominator)
            d2 = _DECIMAL_CLS(s2.numerator) / _DECIMAL_CLS(s2.denominator)
            dn = (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
            ux, uy, uz = float(d0 / dn), float(d1 / dn), float(d2 / dn)
        if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
            raise ProvisionalPickupQCError(f"{field_name}: PARALLEL_TO_OCCLUSAL_NORMAL")
        return (0.0 if ux == 0.0 else ux, 0.0 if uy == 0.0 else uy, 0.0 if uz == 0.0 else uz)

    u1 = (
        lab_proj[0] / lab_proj_norm,
        lab_proj[1] / lab_proj_norm,
        lab_proj[2] / lab_proj_norm,
    )
    corr = _dot3(u1, u_occ)
    p2_v = (
        u1[0] - corr * u_occ[0],
        u1[1] - corr * u_occ[1],
        u1[2] - corr * u_occ[2],
    )
    n2 = math.hypot(p2_v[0], p2_v[1], p2_v[2])
    if not math.isfinite(n2) or n2 <= 0.0:
        raise ProvisionalPickupQCError(f"{field_name}: PARALLEL_TO_OCCLUSAL_NORMAL")
    ux, uy, uz = p2_v[0] / n2, p2_v[1] / n2, p2_v[2] / n2
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise ProvisionalPickupQCError(f"{field_name}: PARALLEL_TO_OCCLUSAL_NORMAL")
    return (0.0 if ux == 0.0 else ux, 0.0 if uy == 0.0 else uy, 0.0 if uz == 0.0 else uz)


def _segment_to_segment_distance_3d_exact(
    base_i: Tuple[float, float, float],
    axis_i_raw: Tuple[float, float, float],
    len_i: float,
    base_j: Tuple[float, float, float],
    axis_j_raw: Tuple[float, float, float],
    len_j: float,
) -> float:
    """High-precision 100-digit Decimal 3D segment-to-segment distance for ill-conditioned pairs."""
    with _DECIMAL_LOCALCONTEXT(_DECIMAL_CTX_CLS(prec=100, Emax=999999, Emin=-999999)):
        def _dvec3(v: Tuple[float, float, float]) -> Tuple[_Decimal, _Decimal, _Decimal]:
            return (_DECIMAL_CLS.from_float(v[0]), _DECIMAL_CLS.from_float(v[1]), _DECIMAL_CLS.from_float(v[2]))

        def _dunit3(v: Tuple[float, float, float]) -> Tuple[_Decimal, _Decimal, _Decimal]:
            dv = _dvec3(v)
            sc = max(abs(dv[0]), abs(dv[1]), abs(dv[2]))
            sx, sy, sz = dv[0] / sc, dv[1] / sc, dv[2] / sc
            n = (sx * sx + sy * sy + sz * sz).sqrt()
            return (sx / n, sy / n, sz / n)

        def _dpt_seg(
            pt: Tuple[_Decimal, _Decimal, _Decimal],
            s0: Tuple[_Decimal, _Decimal, _Decimal],
            su: Tuple[_Decimal, _Decimal, _Decimal],
            slen: _Decimal,
        ) -> _Decimal:
            rx = pt[0] - s0[0]
            ry = pt[1] - s0[1]
            rz = pt[2] - s0[2]
            if slen <= _D_ZERO:
                return (rx * rx + ry * ry + rz * rz).sqrt()
            usq = su[0] * su[0] + su[1] * su[1] + su[2] * su[2]
            if usq <= _D_ZERO:
                return (rx * rx + ry * ry + rz * rz).sqrt()
            proj = (rx * su[0] + ry * su[1] + rz * su[2]) / usq
            if proj < _D_ZERO:
                proj = _D_ZERO
            elif proj > slen:
                proj = slen
            dx = rx - proj * su[0]
            dy = ry - proj * su[1]
            dz = rz - proj * su[2]
            return (dx * dx + dy * dy + dz * dz).sqrt()

        b1 = _dvec3(base_i)
        b2 = _dvec3(base_j)
        u = _dunit3(axis_i_raw)
        v = _dunit3(axis_j_raw)
        l1 = _DECIMAL_CLS.from_float(len_i)
        l2 = _DECIMAL_CLS.from_float(len_j)

        r = (b1[0] - b2[0], b1[1] - b2[1], b1[2] - b2[2])
        zero = (_D_ZERO, _D_ZERO, _D_ZERO)
        p1 = (r[0] + l1 * u[0], r[1] + l1 * u[1], r[2] + l1 * u[2])
        d2 = (l2 * v[0], l2 * v[1], l2 * v[2])

        best = min(
            _dpt_seg(r, zero, v, l2),
            _dpt_seg(p1, zero, v, l2),
            _dpt_seg(zero, r, u, l1),
            _dpt_seg(d2, r, u, l1),
        )

        cx = (
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        )
        denom = cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]
        if denom > _D_MIN_DENOM:
            vr = (
                v[1] * r[2] - v[2] * r[1],
                v[2] * r[0] - v[0] * r[2],
                v[0] * r[1] - v[1] * r[0],
            )
            ur = (
                u[1] * r[2] - u[2] * r[1],
                u[2] * r[0] - u[0] * r[2],
                u[0] * r[1] - u[1] * r[0],
            )
            sig = (cx[0] * vr[0] + cx[1] * vr[1] + cx[2] * vr[2]) / denom
            tau = (cx[0] * ur[0] + cx[1] * ur[1] + cx[2] * ur[2]) / denom
            if _D_ZERO < sig < l1 and _D_ZERO < tau < l2:
                w0 = r[0] + sig * u[0] - tau * v[0]
                w1 = r[1] + sig * u[1] - tau * v[1]
                w2 = r[2] + sig * u[2] - tau * v[2]
                interior = (w0 * w0 + w1 * w1 + w2 * w2).sqrt()
                if interior < best:
                    best = interior

        return float(best)


def _segment_to_segment_distance_3d(
    base_i: Tuple[float, float, float],
    axis_i: Tuple[float, float, float],
    len_i: float,
    base_j: Tuple[float, float, float],
    axis_j: Tuple[float, float, float],
    len_j: float,
    *,
    axis_i_raw: Optional[Tuple[float, float, float]] = None,
    axis_j_raw: Optional[Tuple[float, float, float]] = None,
) -> float:
    """Exact symmetric SE(3)-invariant 3D distance between finite segments ``[base_i, base_i + len_i*axis_i]``
    and ``[base_j, base_j + len_j*axis_j]``.

    Uses pairwise relative origin ``r = base_i - base_j`` (exact cancellation of global translations
    ``||t|| = 1000 mm``), unit-axis Lagrange triple products ``dot(cx, cross(u2, r)) / ||cx||^2`` and
    ``dot(cx, cross(u1, r)) / ||cx||^2`` with one exact-``fsum`` residual refinement step, a 100-digit
    Decimal fallback for ill-conditioned near-parallel or large-scale pairs, and exact boundary
    evaluation on all 4 edges of ``[0, len_i] x [0, len_j]``.
    """
    # Express both segments in local coordinates anchored at base_j:
    # seg_i = [r, r + len_i*axis_i], seg_j = [0, len_j*axis_j].
    r = _sub3(base_i, base_j)
    cx = _cross3(axis_i, axis_j)
    denom = _dot3(cx, cx)

    raw_i = axis_i if axis_i_raw is None else axis_i_raw
    raw_j = axis_j if axis_j_raw is None else axis_j_raw
    max_scale = max(len_i, len_j, abs(r[0]), abs(r[1]), abs(r[2]))
    exact_parallel_small = raw_i == raw_j and max_scale <= 1e3
    if not exact_parallel_small and (
        denom < 1e-6 or max_scale > 1e3 or denom < 1e-8 * max_scale * max_scale
    ):
        return _segment_to_segment_distance_3d_exact(
            base_i, raw_i, len_i, base_j, raw_j, len_j
        )

    zero = (0.0, 0.0, 0.0)
    p1 = (r[0] + len_i * axis_i[0], r[1] + len_i * axis_i[1], r[2] + len_i * axis_i[2])
    d2 = (len_j * axis_j[0], len_j * axis_j[1], len_j * axis_j[2])

    # Boundary minimum over the 4 edges of [0, len_i] x [0, len_j] (symmetric under i <-> j swap).
    best = min(
        _point_to_segment_dist3_origin(r, zero, axis_j, len_j),
        _point_to_segment_dist3_origin(p1, zero, axis_j, len_j),
        _point_to_segment_dist3_origin(zero, r, axis_i, len_i),
        _point_to_segment_dist3_origin(d2, r, axis_i, len_i),
    )

    # Interior stationary point check (valid when non-parallel) via Lagrange triple products.
    if denom > 1e-24:
        sig = _dot3(cx, _cross3(axis_j, r)) / denom
        tau = _dot3(cx, _cross3(axis_i, r)) / denom
        if 0.0 < sig < len_i and 0.0 < tau < len_j:
            w = (
                math.fsum((r[0], sig * axis_i[0], -tau * axis_j[0])),
                math.fsum((r[1], sig * axis_i[1], -tau * axis_j[1])),
                math.fsum((r[2], sig * axis_i[2], -tau * axis_j[2])),
            )
            dsig = _dot3(cx, _cross3(axis_j, w)) / denom
            dtau = _dot3(cx, _cross3(axis_i, w)) / denom
            sig_ref = sig + dsig
            tau_ref = tau + dtau
            if 0.0 <= sig_ref <= len_i and 0.0 <= tau_ref <= len_j:
                w = (
                    math.fsum((r[0], sig_ref * axis_i[0], -tau_ref * axis_j[0])),
                    math.fsum((r[1], sig_ref * axis_i[1], -tau_ref * axis_j[1])),
                    math.fsum((r[2], sig_ref * axis_i[2], -tau_ref * axis_j[2])),
                )
            interior_dist = math.hypot(w[0], w[1], w[2])
            if interior_dist < best:
                best = interior_dist
    return best


@dataclass(frozen=True)
class PickupCylinderSpec:
    """Explicit geometric specification for a single temporary titanium pick-up cylinder."""

    site_id: str
    base_center_lps: Tuple[float, float, float]
    axis_apical_to_coronal_lps: Tuple[float, float, float]
    outer_radius_mm: float
    trimmed_height_mm: float
    retention_groove_count: int
    labial_dir_lps: Tuple[float, float, float]
    # Distance of the cylinder base centre from the prosthesis buccolingual midline
    # (measured along the orthogonalized labial direction). Default 0.0 keeps the
    # historical "base sits on the midline" model for every existing caller.
    base_buccolingual_offset_mm: float = 0.0

    def __post_init__(self) -> None:
        clean_site = _clean_id(self.site_id, "site_id")
        base_v = _coerce_vec3(self.base_center_lps, "base_center_lps", max_abs=_MAX_COORD_MM)
        axis_v = _coerce_vec3(self.axis_apical_to_coronal_lps, "axis_apical_to_coronal_lps", max_abs=None)
        _unit_vec3(axis_v, "axis_apical_to_coronal_lps")
        rad = _coerce_finite_float(
            self.outer_radius_mm, "outer_radius_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_LENGTH_MM
        )
        ht = _coerce_finite_float(
            self.trimmed_height_mm, "trimmed_height_mm", allow_negative=False, allow_zero=False, max_abs=_MAX_LENGTH_MM
        )
        grooves = _coerce_nonneg_int(self.retention_groove_count, "retention_groove_count", max_val=_MAX_GROOVES)
        lab_v = _coerce_vec3(self.labial_dir_lps, "labial_dir_lps", max_abs=None)
        _unit_vec3(lab_v, "labial_dir_lps")
        offset = _coerce_finite_float(
            self.base_buccolingual_offset_mm,
            "base_buccolingual_offset_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_LENGTH_MM,
        )

        object.__setattr__(self, "site_id", clean_site)
        object.__setattr__(self, "base_center_lps", base_v)
        object.__setattr__(self, "axis_apical_to_coronal_lps", axis_v)
        object.__setattr__(self, "outer_radius_mm", rad)
        object.__setattr__(self, "trimmed_height_mm", ht)
        object.__setattr__(self, "retention_groove_count", grooves)
        object.__setattr__(self, "labial_dir_lps", lab_v)
        object.__setattr__(self, "base_buccolingual_offset_mm", offset)
        PickupCylinderSpec.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _PICKUP_CYLINDER_FIELDS,
                label="pickup_cylinder_spec",
                expected_type=PickupCylinderSpec,
            )
        except _PHI_GUARD_ERROR as exc:
            raise ProvisionalPickupQCError(str(exc)) from None

        _clean_id(d["site_id"], "site_id")
        _check_strict_float_tuple3(d["base_center_lps"], "base_center_lps", max_abs=_MAX_COORD_MM)
        axis_v = _check_strict_float_tuple3(d["axis_apical_to_coronal_lps"], "axis_apical_to_coronal_lps", max_abs=None)
        _unit_vec3(axis_v, "axis_apical_to_coronal_lps")

        rad = d["outer_radius_mm"]
        if type(rad) is not float or not math.isfinite(rad) or rad <= 0.0 or rad > _MAX_LENGTH_MM:
            raise ProvisionalPickupQCError("outer_radius_mm: INVALID_POSITIVE_FLOAT")
        ht = d["trimmed_height_mm"]
        if type(ht) is not float or not math.isfinite(ht) or ht <= 0.0 or ht > _MAX_LENGTH_MM:
            raise ProvisionalPickupQCError("trimmed_height_mm: INVALID_POSITIVE_FLOAT")
        grooves = d["retention_groove_count"]
        if type(grooves) is not int or grooves < 0 or grooves > _MAX_GROOVES:
            raise ProvisionalPickupQCError("retention_groove_count: INVALID_NONNEG_INT")

        lab_v = _check_strict_float_tuple3(d["labial_dir_lps"], "labial_dir_lps", max_abs=None)
        _unit_vec3(lab_v, "labial_dir_lps")
        off = d["base_buccolingual_offset_mm"]
        if type(off) is not float or not math.isfinite(off) or off < 0.0 or off > _MAX_LENGTH_MM:
            raise ProvisionalPickupQCError("base_buccolingual_offset_mm: INVALID_NONNEG_FLOAT")


@dataclass(frozen=True)
class ConversionProsthesisEnvelopeSpec:
    """Explicit conversion denture restorative envelope and opposing occlusal plane specification."""

    opposing_plane_point_lps: Tuple[float, float, float]
    occlusal_up_normal_lps: Tuple[float, float, float]
    provisional_buccolingual_half_width_mm: float
    labial_emergence_margin_deg: float

    def __post_init__(self) -> None:
        pt = _coerce_vec3(self.opposing_plane_point_lps, "opposing_plane_point_lps", max_abs=_MAX_COORD_MM)
        occ = _coerce_vec3(self.occlusal_up_normal_lps, "occlusal_up_normal_lps", max_abs=None)
        _unit_vec3(occ, "occlusal_up_normal_lps")
        half_w = _coerce_finite_float(
            self.provisional_buccolingual_half_width_mm,
            "provisional_buccolingual_half_width_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_LENGTH_MM,
        )
        margin_deg = _coerce_finite_float(
            self.labial_emergence_margin_deg,
            "labial_emergence_margin_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if margin_deg >= 90.0:
            raise ProvisionalPickupQCError("labial_emergence_margin_deg: MUST_BE_LESS_THAN_90")

        object.__setattr__(self, "opposing_plane_point_lps", pt)
        object.__setattr__(self, "occlusal_up_normal_lps", occ)
        object.__setattr__(self, "provisional_buccolingual_half_width_mm", half_w)
        object.__setattr__(self, "labial_emergence_margin_deg", margin_deg)
        ConversionProsthesisEnvelopeSpec.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _ENVELOPE_FIELDS,
                label="conversion_prosthesis_envelope_spec",
                expected_type=ConversionProsthesisEnvelopeSpec,
            )
        except _PHI_GUARD_ERROR as exc:
            raise ProvisionalPickupQCError(str(exc)) from None

        _check_strict_float_tuple3(d["opposing_plane_point_lps"], "opposing_plane_point_lps", max_abs=_MAX_COORD_MM)
        occ = _check_strict_float_tuple3(d["occlusal_up_normal_lps"], "occlusal_up_normal_lps", max_abs=None)
        _unit_vec3(occ, "occlusal_up_normal_lps")
        half_w = d["provisional_buccolingual_half_width_mm"]
        if type(half_w) is not float or not math.isfinite(half_w) or half_w <= 0.0 or half_w > _MAX_LENGTH_MM:
            raise ProvisionalPickupQCError("provisional_buccolingual_half_width_mm: INVALID_POSITIVE_FLOAT")
        margin_deg = d["labial_emergence_margin_deg"]
        if type(margin_deg) is not float or not math.isfinite(margin_deg) or margin_deg < 0.0 or margin_deg >= 90.0:
            raise ProvisionalPickupQCError("labial_emergence_margin_deg: MUST_BE_IN_0_TO_90")


@dataclass(frozen=True)
class ProvisionalPickupThresholds:
    """Caller-supplied restorative conversion QC thresholds (zero hardcoded clinical defaults)."""

    min_trimmed_retention_height_mm: float
    min_retention_grooves: int
    min_opposing_occlusal_clearance_mm: float
    min_surrounding_acrylic_wall_mm: float
    min_inter_cylinder_clearance_mm: float
    max_labial_flare_component_cos: float

    def __post_init__(self) -> None:
        min_h = _coerce_finite_float(
            self.min_trimmed_retention_height_mm,
            "min_trimmed_retention_height_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_LENGTH_MM,
        )
        min_g = _coerce_nonneg_int(self.min_retention_grooves, "min_retention_grooves", max_val=_MAX_GROOVES)
        min_opp = _coerce_finite_float(
            self.min_opposing_occlusal_clearance_mm,
            "min_opposing_occlusal_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_LENGTH_MM,
        )
        min_wall = _coerce_finite_float(
            self.min_surrounding_acrylic_wall_mm,
            "min_surrounding_acrylic_wall_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_LENGTH_MM,
        )
        min_inter = _coerce_finite_float(
            self.min_inter_cylinder_clearance_mm,
            "min_inter_cylinder_clearance_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_LENGTH_MM,
        )
        max_cos = _coerce_finite_float(
            self.max_labial_flare_component_cos,
            "max_labial_flare_component_cos",
            allow_negative=True,
            allow_zero=True,
            max_abs=1.0,
        )

        object.__setattr__(self, "min_trimmed_retention_height_mm", min_h)
        object.__setattr__(self, "min_retention_grooves", min_g)
        object.__setattr__(self, "min_opposing_occlusal_clearance_mm", min_opp)
        object.__setattr__(self, "min_surrounding_acrylic_wall_mm", min_wall)
        object.__setattr__(self, "min_inter_cylinder_clearance_mm", min_inter)
        object.__setattr__(self, "max_labial_flare_component_cos", max_cos)
        ProvisionalPickupThresholds.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _THRESHOLDS_FIELDS,
                label="provisional_pickup_thresholds",
                expected_type=ProvisionalPickupThresholds,
            )
        except _PHI_GUARD_ERROR as exc:
            raise ProvisionalPickupQCError(str(exc)) from None

        min_h = d["min_trimmed_retention_height_mm"]
        if type(min_h) is not float or not math.isfinite(min_h) or min_h <= 0.0 or min_h > _MAX_LENGTH_MM:
            raise ProvisionalPickupQCError("min_trimmed_retention_height_mm: INVALID_POSITIVE_FLOAT")
        min_g = d["min_retention_grooves"]
        if type(min_g) is not int or min_g < 0 or min_g > _MAX_GROOVES:
            raise ProvisionalPickupQCError("min_retention_grooves: INVALID_NONNEG_INT")
        for fname in (
            "min_opposing_occlusal_clearance_mm",
            "min_surrounding_acrylic_wall_mm",
            "min_inter_cylinder_clearance_mm",
        ):
            val = d[fname]
            if type(val) is not float or not math.isfinite(val) or val < 0.0 or val > _MAX_LENGTH_MM:
                raise ProvisionalPickupQCError(f"{fname}: INVALID_NONNEG_FLOAT")
        max_cos = d["max_labial_flare_component_cos"]
        if type(max_cos) is not float or not math.isfinite(max_cos) or abs(max_cos) > 1.0:
            raise ProvisionalPickupQCError("max_labial_flare_component_cos: MUST_BE_IN_MINUS1_TO_1")


def _compute_pickup_metrics(
    cylinders: Tuple[PickupCylinderSpec, ...],
    envelope: ConversionProsthesisEnvelopeSpec,
    thresholds: ProvisionalPickupThresholds,
) -> Tuple[
    float,
    int,
    float,
    float,
    Optional[float],
    float,
    float,
    str,
    bool,
    Tuple[str, ...],
]:
    """Pure deterministic, SE(3)-invariant, permutation-invariant analytical kernel."""
    if not cylinders:
        raise ProvisionalPickupQCError("cylinders: MUST_BE_NONEMPTY")
    if len(cylinders) > _MAX_CYLINDERS:
        raise ProvisionalPickupQCError("cylinders: EXCEEDS_MAX_CYLINDERS")

    seen_ids: Set[str] = set()
    for cyl in cylinders:
        if type(cyl) is not PickupCylinderSpec:
            raise ProvisionalPickupQCError("cylinders: INVALID_ELEMENT_TYPE")
        _VALIDATE_CYLINDER_FN(cyl)
        ck = _canonical_id_key(cyl.site_id)
        if ck in seen_ids:
            raise ProvisionalPickupQCError("cylinders: DUPLICATE_SITE_ID")
        seen_ids.add(ck)

    if type(envelope) is not ConversionProsthesisEnvelopeSpec:
        raise ProvisionalPickupQCError("envelope: INVALID_TYPE")
    _VALIDATE_ENVELOPE_FN(envelope)

    if type(thresholds) is not ProvisionalPickupThresholds:
        raise ProvisionalPickupQCError("thresholds: INVALID_TYPE")
    _VALIDATE_THRESHOLDS_FN(thresholds)

    # Sort deterministically by canonical site_id so evaluation is 100% permutation-invariant.
    ordered = sorted(cylinders, key=lambda c: _canonical_id_key(c.site_id))

    u_occ = _unit_vec3(envelope.occlusal_up_normal_lps, "occlusal_up_normal_lps")
    plane_pt = envelope.opposing_plane_point_lps
    half_width = envelope.provisional_buccolingual_half_width_mm

    unit_axes: List[Tuple[float, float, float]] = []
    min_trimmed_h = math.inf
    min_grooves: Optional[int] = None
    min_opp_clr = math.inf
    min_acrylic_wall = math.inf
    max_labial_cos = -math.inf
    min_labial_angle_deg = math.inf

    for cyl in ordered:
        u_axis = _unit_vec3(cyl.axis_apical_to_coronal_lps, "axis_apical_to_coronal_lps")
        axis_dot_occ = _dot3(u_axis, u_occ)
        if not math.isfinite(axis_dot_occ) or axis_dot_occ <= _CORONAL_FAST_FAIL_COS:
            raise ProvisionalPickupQCError("axis_apical_to_coronal_lps: MUST_POINT_CORONALLY")
        if axis_dot_occ <= _CORONAL_EXACT_TRIGGER_COS:
            if not _is_strictly_coronal_exact(cyl.axis_apical_to_coronal_lps, envelope.occlusal_up_normal_lps):
                raise ProvisionalPickupQCError("axis_apical_to_coronal_lps: MUST_POINT_CORONALLY")

        u_labial = _unit_vec3(cyl.labial_dir_lps, "labial_dir_lps")
        unit_axes.append(u_axis)

        # Horizontal buccolingual direction strictly orthogonal to occlusal_up_normal_lps.
        u_labial_perp = _orthogonalize_labial_unit(
            cyl.labial_dir_lps,
            envelope.occlusal_up_normal_lps,
            u_labial,
            u_occ,
            "labial_dir_lps",
        )

        # 1. Trimmed chimney height & 2. Retention grooves.
        if cyl.trimmed_height_mm < min_trimmed_h:
            min_trimmed_h = cyl.trimmed_height_mm
        if min_grooves is None or cyl.retention_groove_count < min_grooves:
            min_grooves = cyl.retention_groove_count

        # 3. Exact 3D rim-worst-case opposing occlusal plane clearance.
        # Pairwise difference cancels global translation ||t|| = 1000 mm before adding h*u_axis.
        delta_base = _sub3(cyl.base_center_lps, plane_pt)
        delta_top = _add_scaled3(delta_base, cyl.trimmed_height_mm, u_axis)
        cross_axis_occ = _cross3(u_axis, u_occ)
        sin_tilt = math.hypot(cross_axis_occ[0], cross_axis_occ[1], cross_axis_occ[2])
        top_center_clr = -_dot3(delta_top, u_occ)
        base_center_clr = -_dot3(delta_base, u_occ)
        opp_clr = min(top_center_clr, base_center_clr) - cyl.outer_radius_mm * sin_tilt
        if opp_clr < min_opp_clr:
            min_opp_clr = opp_clr

        # 4. Conservative surrounding conversion-denture acrylic/PMMA wall thickness lower bound.
        acrylic_wall = (
            half_width
            - cyl.base_buccolingual_offset_mm
            - cyl.outer_radius_mm
            - cyl.trimmed_height_mm * abs(_dot3(u_axis, u_labial_perp))
        )
        if acrylic_wall < min_acrylic_wall:
            min_acrylic_wall = acrylic_wall

        # 6. Labial esthetic emergence alignment & Kahan atan2 emergence angle against orthogonalized u_labial_perp.
        lab_cos = _dot3(u_axis, u_labial_perp)
        if lab_cos > 1.0:
            lab_cos = 1.0
        elif lab_cos < -1.0:
            lab_cos = -1.0
        if lab_cos > max_labial_cos:
            max_labial_cos = lab_cos
        cross_axis_lab = _cross3(u_axis, u_labial_perp)
        lab_angle_deg = math.degrees(
            math.atan2(
                math.hypot(cross_axis_lab[0], cross_axis_lab[1], cross_axis_lab[2]),
                lab_cos,
            )
        )
        if lab_angle_deg < min_labial_angle_deg:
            min_labial_angle_deg = lab_angle_deg

    # 5. Conservative 3D capsule-envelope pairwise cylinder-to-cylinder clearance.
    min_inter_clr: Optional[float] = None
    n_cyl = len(ordered)
    if n_cyl >= 2:
        best_inter = math.inf
        for i in range(n_cyl):
            ci = ordered[i]
            ui = unit_axes[i]
            for j in range(i + 1, n_cyl):
                cj = ordered[j]
                uj = unit_axes[j]
                seg_dist = _segment_to_segment_distance_3d(
                    ci.base_center_lps,
                    ui,
                    ci.trimmed_height_mm,
                    cj.base_center_lps,
                    uj,
                    cj.trimmed_height_mm,
                    axis_i_raw=ci.axis_apical_to_coronal_lps,
                    axis_j_raw=cj.axis_apical_to_coronal_lps,
                )
                clr_ij = seg_dist - ci.outer_radius_mm - cj.outer_radius_mm
                if clr_ij < best_inter:
                    best_inter = clr_ij
        min_inter_clr = 0.0 if best_inter == 0.0 else float(best_inter)

    assert min_grooves is not None
    min_trimmed_h = 0.0 if min_trimmed_h == 0.0 else float(min_trimmed_h)
    min_opp_clr = 0.0 if min_opp_clr == 0.0 else float(min_opp_clr)
    min_acrylic_wall = 0.0 if min_acrylic_wall == 0.0 else float(min_acrylic_wall)
    max_labial_cos = 0.0 if max_labial_cos == 0.0 else float(max_labial_cos)
    min_labial_angle_deg = 0.0 if min_labial_angle_deg == 0.0 else float(min_labial_angle_deg)

    reasons: List[str] = []
    if min_trimmed_h < thresholds.min_trimmed_retention_height_mm - _btol(thresholds.min_trimmed_retention_height_mm):
        reasons.append("CYLINDER_RETENTION_HEIGHT_TOO_SHORT")
    if min_grooves < thresholds.min_retention_grooves:
        reasons.append("INSUFFICIENT_RETENTION_GROOVES")
    if min_opp_clr < thresholds.min_opposing_occlusal_clearance_mm - _btol(thresholds.min_opposing_occlusal_clearance_mm):
        reasons.append("OPPOSING_OCCLUSAL_INTERFERENCE")
    if min_acrylic_wall < thresholds.min_surrounding_acrylic_wall_mm - _btol(thresholds.min_surrounding_acrylic_wall_mm):
        reasons.append("PROVISIONAL_ACRYLIC_WALL_TOO_THIN")
    if (
        min_inter_clr is not None
        and min_inter_clr < thresholds.min_inter_cylinder_clearance_mm - _btol(thresholds.min_inter_cylinder_clearance_mm)
    ):
        reasons.append("INTER_CYLINDER_COLLISION_OR_CROWDING")
    if (
        max_labial_cos > thresholds.max_labial_flare_component_cos + _btol(thresholds.max_labial_flare_component_cos)
        or min_labial_angle_deg < envelope.labial_emergence_margin_deg - _btol(envelope.labial_emergence_margin_deg)
    ):
        reasons.append("LABIAL_ESTHETIC_EMERGENCE_VIOLATION")

    passed = len(reasons) == 0
    status = "PASS" if passed else "FAIL"
    return (
        min_trimmed_h,
        min_grooves,
        min_opp_clr,
        min_acrylic_wall,
        min_inter_clr,
        max_labial_cos,
        min_labial_angle_deg,
        status,
        passed,
        tuple(reasons),
    )


@dataclass(frozen=True)
class ProvisionalPickupQC:
    """Self-verifying, tamper-proof result for immediate provisional denture-conversion pick-up QC."""

    case_id: str
    cylinders: Tuple[PickupCylinderSpec, ...]
    envelope: ConversionProsthesisEnvelopeSpec
    thresholds: ProvisionalPickupThresholds
    n_cylinders: int
    min_trimmed_height_mm: float
    min_retention_grooves_observed: int
    min_opposing_clearance_mm: float
    min_acrylic_wall_mm: float
    min_inter_cylinder_clearance_mm: Optional[float]
    max_labial_alignment_cos: float
    min_labial_emergence_angle_deg: float
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True
    not_for_clinical_use: bool = True

    def __post_init__(self) -> None:
        ProvisionalPickupQC.validate(self)

    def validate(self) -> None:
        try:
            d = _VALIDATE_STRICT_DC(
                self,
                _PROVISIONAL_PICKUP_QC_FIELDS,
                label="provisional_pickup_qc",
                expected_type=ProvisionalPickupQC,
            )
        except _PHI_GUARD_ERROR as exc:
            raise ProvisionalPickupQCError(str(exc)) from None

        _clean_id(d["case_id"], "case_id")

        cyls = d["cylinders"]
        if type(cyls) is not tuple or len(cyls) == 0 or len(cyls) > _MAX_CYLINDERS:
            raise ProvisionalPickupQCError("cylinders: MUST_BE_NONEMPTY_TUPLE")
        for c in cyls:
            if type(c) is not PickupCylinderSpec:
                raise ProvisionalPickupQCError("cylinders: INVALID_ELEMENT_TYPE")
            _VALIDATE_CYLINDER_FN(c)

        env = d["envelope"]
        if type(env) is not ConversionProsthesisEnvelopeSpec:
            raise ProvisionalPickupQCError("envelope: INVALID_TYPE")
        _VALIDATE_ENVELOPE_FN(env)

        thr = d["thresholds"]
        if type(thr) is not ProvisionalPickupThresholds:
            raise ProvisionalPickupQCError("thresholds: INVALID_TYPE")
        _VALIDATE_THRESHOLDS_FN(thr)

        n_cyl = d["n_cylinders"]
        if type(n_cyl) is not int or n_cyl != len(cyls):
            raise ProvisionalPickupQCError("n_cylinders: MISMATCH")

        try:
            reasons = _VALIDATE_CLOSED_REASONS(
                d["failure_reasons"],
                PROVISIONAL_PICKUP_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except _PHI_GUARD_ERROR as exc:
            raise ProvisionalPickupQCError(str(exc)) from None

        status = d["status"]
        if type(status) is not str or status not in PROVISIONAL_PICKUP_ALLOWED_STATUSES:
            raise ProvisionalPickupQCError("status: INVALID_STATUS")
        passed = d["passed"]
        if type(passed) is not bool:
            raise ProvisionalPickupQCError("passed: MUST_BE_EXACT_BOOL")

        if d["evidence_tier"] != "ESTIMATED" or type(d["evidence_tier"]) is not str:
            raise ProvisionalPickupQCError("evidence_tier: MUST_BE_ESTIMATED")
        if d["review_mode"] != "draft_ai" or type(d["review_mode"]) is not str:
            raise ProvisionalPickupQCError("review_mode: MUST_BE_DRAFT_AI")
        if d["requires_doctor_confirmation"] is not True:
            raise ProvisionalPickupQCError("requires_doctor_confirmation: MUST_BE_TRUE")
        if d["phi_free"] is not True:
            raise ProvisionalPickupQCError("phi_free: MUST_BE_TRUE")
        if d["not_for_clinical_use"] is not True:
            raise ProvisionalPickupQCError("not_for_clinical_use: MUST_BE_TRUE")

        # Independent full analytical recomputation from persisted specs.
        (
            exp_min_h,
            exp_min_g,
            exp_min_opp,
            exp_min_wall,
            exp_min_inter,
            exp_max_lab_cos,
            exp_min_lab_deg,
            exp_status,
            exp_passed,
            exp_reasons,
        ) = _COMPUTE_METRICS_FN(cyls, env, thr)

        def _check_metric_float(actual: object, expected: float, fname: str) -> None:
            if type(actual) is not float or not math.isfinite(actual):
                raise ProvisionalPickupQCError(f"{fname}: MUST_BE_EXACT_FINITE_FLOAT")
            if abs(actual - expected) > _btol(expected):
                raise ProvisionalPickupQCError(f"{fname}: RECOMPUTATION_MISMATCH")

        _check_metric_float(d["min_trimmed_height_mm"], exp_min_h, "min_trimmed_height_mm")
        if type(d["min_retention_grooves_observed"]) is not int or d["min_retention_grooves_observed"] != exp_min_g:
            raise ProvisionalPickupQCError("min_retention_grooves_observed: RECOMPUTATION_MISMATCH")
        _check_metric_float(d["min_opposing_clearance_mm"], exp_min_opp, "min_opposing_clearance_mm")
        _check_metric_float(d["min_acrylic_wall_mm"], exp_min_wall, "min_acrylic_wall_mm")

        actual_inter = d["min_inter_cylinder_clearance_mm"]
        if exp_min_inter is None:
            if actual_inter is not None:
                raise ProvisionalPickupQCError("min_inter_cylinder_clearance_mm: MUST_BE_NONE_FOR_SINGLE_CYLINDER")
        else:
            _check_metric_float(actual_inter, exp_min_inter, "min_inter_cylinder_clearance_mm")

        _check_metric_float(d["max_labial_alignment_cos"], exp_max_lab_cos, "max_labial_alignment_cos")
        _check_metric_float(d["min_labial_emergence_angle_deg"], exp_min_lab_deg, "min_labial_emergence_angle_deg")

        if status != exp_status or passed is not exp_passed or reasons != exp_reasons:
            raise ProvisionalPickupQCError("status_or_failure_reasons: RECOMPUTATION_MISMATCH")


_PICKUP_CYLINDER_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PickupCylinderSpec))
_ENVELOPE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ConversionProsthesisEnvelopeSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ProvisionalPickupThresholds))
_PROVISIONAL_PICKUP_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(ProvisionalPickupQC))

# Module-load-bound validators and kernel (immune to post-import class/module monkeypatching).
_VALIDATE_CYLINDER_FN = PickupCylinderSpec.validate
_VALIDATE_ENVELOPE_FN = ConversionProsthesisEnvelopeSpec.validate
_VALIDATE_THRESHOLDS_FN = ProvisionalPickupThresholds.validate
_COMPUTE_METRICS_FN = _compute_pickup_metrics


def evaluate_provisional_pickup_qc(
    cylinders: Sequence[PickupCylinderSpec],
    *,
    envelope: ConversionProsthesisEnvelopeSpec,
    thresholds: ProvisionalPickupThresholds,
    case_id: str = "PKP-ALLON4",
) -> ProvisionalPickupQC:
    """Evaluate immediate All-on-X provisional denture-conversion pick-up cylinder QC.

    Parameters
    ----------
    cylinders:
        Exact non-empty ``list`` or ``tuple`` of :class:`PickupCylinderSpec`.
    envelope:
        Explicit :class:`ConversionProsthesisEnvelopeSpec` (opposing occlusal plane and
        provisional buccolingual envelope).
    thresholds:
        Explicit :class:`ProvisionalPickupThresholds` (zero hardcoded clinical defaults).
    case_id:
        PHI/F06-clean case identifier (default ``"PKP-ALLON4"``).
    """
    clean_case_id = _clean_id(case_id, "case_id")

    if type(cylinders) not in (list, tuple):
        raise ProvisionalPickupQCError("cylinders: MUST_BE_LIST_OR_TUPLE")
    if len(cylinders) == 0:
        raise ProvisionalPickupQCError("cylinders: MUST_BE_NONEMPTY")
    if len(cylinders) > _MAX_CYLINDERS:
        raise ProvisionalPickupQCError("cylinders: EXCEEDS_MAX_CYLINDERS")

    cyl_tuple: Tuple[PickupCylinderSpec, ...] = tuple(cylinders)
    (
        min_h,
        min_g,
        min_opp,
        min_wall,
        min_inter,
        max_lab_cos,
        min_lab_deg,
        status,
        passed,
        reasons,
    ) = _compute_pickup_metrics(cyl_tuple, envelope, thresholds)

    return ProvisionalPickupQC(
        case_id=clean_case_id,
        cylinders=cyl_tuple,
        envelope=envelope,
        thresholds=thresholds,
        n_cylinders=len(cyl_tuple),
        min_trimmed_height_mm=min_h,
        min_retention_grooves_observed=min_g,
        min_opposing_clearance_mm=min_opp,
        min_acrylic_wall_mm=min_wall,
        min_inter_cylinder_clearance_mm=min_inter,
        max_labial_alignment_cos=max_lab_cos,
        min_labial_emergence_angle_deg=min_lab_deg,
        status=status,
        passed=passed,
        failure_reasons=reasons,
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        phi_free=True,
        not_for_clinical_use=True,
    )
