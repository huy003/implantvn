"""V2-163 (BSP-M7-16): Chairside Slicer logic wrapper for provisional pick-up cylinder QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Pure-Python read-only diagnostics wrapper producing a tamper-proof, monkeypatch-proof, PHI/F06-free,
``allow_nan=False`` JSON summary from one or more :class:`ivn.provisional_pickup_qc.ProvisionalPickupQC`
objects. Independently recomputes all kinematic and clearance metrics directly from validated
``__dict__`` snapshots using module-load-bound :mod:`ivn.phi_f06_guard` helpers, enforces
``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``,
``phi_free=True``, ``not_for_clinical_use=True``, and NEVER mutates ``ReviewGraph``.
"""
from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import fields as _dc_fields
from decimal import Context as _DecimalContext, Decimal as _Decimal, localcontext as _decimal_localcontext
from fractions import Fraction as _Fraction
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS as _DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError as _PhiF06GuardError,
    validate_clean_identifier as _guard_validate_clean_identifier,
    validate_clean_nested_payload as _guard_validate_clean_nested_payload,
    validate_closed_failure_reasons as _guard_validate_closed_failure_reasons,
    validate_strict_dataclass_dict as _guard_validate_strict_dataclass_dict,
)
from ivn.provisional_pickup_qc import (
    ConversionProsthesisEnvelopeSpec as _EnvelopeSpecCls,
    PROVISIONAL_PICKUP_ALLOWED_STATUSES as _ALLOWED_STATUSES,
    PROVISIONAL_PICKUP_FAILURE_REASONS as _CANONICAL_FAILURE_REASONS_TUPLE,
    PROVISIONAL_PICKUP_FAILURE_REASON_SET as _ALLOWED_FAILURE_REASONS,
    PickupCylinderSpec as _PickupCylinderSpecCls,
    ProvisionalPickupQC as _ProvisionalPickupQCCls,
    ProvisionalPickupThresholds as _ThresholdsCls,
)
from ivn.review import ReviewGraph as _ReviewGraphCls

__all__ = [
    "ProvisionalPickupStepError",
    "provisional_pickup_diagnostics",
]


class ProvisionalPickupStepError(ValueError):
    """Fail-closed error for tampered, PHI/F06-contaminated, or invalid pick-up QC diagnostics."""


# Module-load-bound references immune to post-import monkeypatching.
_VALIDATE_CLEAN_ID = _guard_validate_clean_identifier
_VALIDATE_CLEAN_NESTED = _guard_validate_clean_nested_payload
_VALIDATE_STRICT_DC = _guard_validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = _guard_validate_closed_failure_reasons
_PHI_GUARD_ERROR = _PhiF06GuardError
_DICOM_GEOMETRY_KEYS: FrozenSet[str] = frozenset(_DICOM_GEOMETRY_ALLOWLIST_KEYS)
_CANONICAL_FAILURE_REASONS: Tuple[str, ...] = tuple(_CANONICAL_FAILURE_REASONS_TUPLE)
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

_CYLINDER_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_PickupCylinderSpecCls))
_ENVELOPE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_EnvelopeSpecCls))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ThresholdsCls))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ProvisionalPickupQCCls))

_MAX_CASES = 32
_MAX_CYLINDERS = 64
# Worst-case full capacity (32 cases x 64 cylinders = 2048 cylinders) occupies ~44.3k JSON nodes.
_MAX_PAYLOAD_NODES = 60_000
_MAX_COORD_MM = 1.0e9
_MAX_LENGTH_MM = 1.0e6
_MAX_GROOVES = 10_000


def _btol(threshold: float) -> float:
    return 1e-9 * max(1.0, abs(threshold))


def _canonical_key(text: str) -> str:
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
        raise ProvisionalPickupStepError(str(exc)) from None
    if cleaned in _DICOM_GEOMETRY_KEYS:
        raise ProvisionalPickupStepError(f"{field_name}: PHI_MARKER_DETECTED")
    return cleaned


def _exact_float(
    value: object,
    field_name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_LENGTH_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ProvisionalPickupStepError(f"{field_name}: MUST_BE_EXACT_FINITE_FLOAT")
    if max_abs is not None and abs(value) > max_abs:
        raise ProvisionalPickupStepError(f"{field_name}: SCALAR_OUT_OF_RANGE")
    if not allow_negative and value < 0.0:
        raise ProvisionalPickupStepError(f"{field_name}: NEGATIVE_NOT_ALLOWED")
    if not allow_zero and value == 0.0:
        raise ProvisionalPickupStepError(f"{field_name}: ZERO_NOT_ALLOWED")
    return 0.0 if value == 0.0 else value


def _exact_int(value: object, field_name: str, *, min_val: int = 0, max_val: int = _MAX_GROOVES) -> int:
    if type(value) is not int or value < min_val or value > max_val:
        raise ProvisionalPickupStepError(f"{field_name}: INVALID_EXACT_INT")
    return value


def _exact_vec3(
    value: object,
    field_name: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise ProvisionalPickupStepError(f"{field_name}: MUST_BE_EXACT_FLOAT_TUPLE3")
    return (
        _exact_float(value[0], f"{field_name}[0]", max_abs=max_abs),
        _exact_float(value[1], f"{field_name}[1]", max_abs=max_abs),
        _exact_float(value[2], f"{field_name}[2]", max_abs=max_abs),
    )


def _unit_vec3(vec: Tuple[float, float, float], field_name: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise ProvisionalPickupStepError(f"{field_name}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz)):
        raise ProvisionalPickupStepError(f"{field_name}: DIRECTION_SCALING_FAILED")
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm <= 0.0:
        raise ProvisionalPickupStepError(f"{field_name}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = sx / norm, sy / norm, sz / norm
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise ProvisionalPickupStepError(f"{field_name}: UNIT_VECTOR_NONFINITE")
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


def _pt_seg_dist3(
    pt: Tuple[float, float, float],
    seg_start: Tuple[float, float, float],
    seg_unit: Tuple[float, float, float],
    seg_len: float,
) -> float:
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
    return math.hypot(
        rel[0] - proj * seg_unit[0],
        rel[1] - proj * seg_unit[1],
        rel[2] - proj * seg_unit[2],
    )


def _is_strictly_coronal_exact(
    axis_raw: Tuple[float, float, float],
    occ_raw: Tuple[float, float, float],
) -> bool:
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
            raise ProvisionalPickupStepError(f"{field_name}: PARALLEL_TO_OCCLUSAL_NORMAL")
        p_max = max(abs(p0), abs(p1), abs(p2))
        s0, s1, s2 = p0 / p_max, p1 / p_max, p2 / p_max
        with _DECIMAL_LOCALCONTEXT(_DECIMAL_CTX_CLS(prec=80, Emax=999999, Emin=-999999)):
            d0 = _DECIMAL_CLS(s0.numerator) / _DECIMAL_CLS(s0.denominator)
            d1 = _DECIMAL_CLS(s1.numerator) / _DECIMAL_CLS(s1.denominator)
            d2 = _DECIMAL_CLS(s2.numerator) / _DECIMAL_CLS(s2.denominator)
            dn = (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
            ux, uy, uz = float(d0 / dn), float(d1 / dn), float(d2 / dn)
        if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
            raise ProvisionalPickupStepError(f"{field_name}: PARALLEL_TO_OCCLUSAL_NORMAL")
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
        raise ProvisionalPickupStepError(f"{field_name}: PARALLEL_TO_OCCLUSAL_NORMAL")
    ux, uy, uz = p2_v[0] / n2, p2_v[1] / n2, p2_v[2] / n2
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise ProvisionalPickupStepError(f"{field_name}: PARALLEL_TO_OCCLUSAL_NORMAL")
    return (0.0 if ux == 0.0 else ux, 0.0 if uy == 0.0 else uy, 0.0 if uz == 0.0 else uz)


def _seg_seg_dist3_exact(
    base_i: Tuple[float, float, float],
    axis_i_raw: Tuple[float, float, float],
    len_i: float,
    base_j: Tuple[float, float, float],
    axis_j_raw: Tuple[float, float, float],
    len_j: float,
) -> float:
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


def _seg_seg_dist3(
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
        return _seg_seg_dist3_exact(base_i, raw_i, len_i, base_j, raw_j, len_j)

    zero = (0.0, 0.0, 0.0)
    p1 = (r[0] + len_i * axis_i[0], r[1] + len_i * axis_i[1], r[2] + len_i * axis_i[2])
    d2 = (len_j * axis_j[0], len_j * axis_j[1], len_j * axis_j[2])

    best = min(
        _pt_seg_dist3(r, zero, axis_j, len_j),
        _pt_seg_dist3(p1, zero, axis_j, len_j),
        _pt_seg_dist3(zero, r, axis_i, len_i),
        _pt_seg_dist3(d2, r, axis_i, len_i),
    )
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
            interior = math.hypot(w[0], w[1], w[2])
            if interior < best:
                best = interior
    return best


def _extract_dc_dict(obj: object, expected_fields: FrozenSet[str], expected_type: type, label: str) -> Dict[str, Any]:
    try:
        return _VALIDATE_STRICT_DC(
            obj,
            expected_fields,
            label=label,
            expected_type=expected_type,
        )
    except _PHI_GUARD_ERROR as exc:
        raise ProvisionalPickupStepError(str(exc)) from None


def _verify_and_serialize_qc(qc: object, idx: int) -> Tuple[Dict[str, Any], List[str]]:
    """Independently validate and recompute every metric of a ProvisionalPickupQC snapshot."""
    prefix = f"qc_results[{idx}]"
    d = _extract_dc_dict(qc, _QC_FIELDS, _ProvisionalPickupQCCls, prefix)

    case_id = _clean_id(d["case_id"], f"{prefix}.case_id")

    if type(d["evidence_tier"]) is not str or d["evidence_tier"] != "ESTIMATED":
        raise ProvisionalPickupStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(d["review_mode"]) is not str or d["review_mode"] != "draft_ai":
        raise ProvisionalPickupStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if d["requires_doctor_confirmation"] is not True:
        raise ProvisionalPickupStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")
    if d["phi_free"] is not True:
        raise ProvisionalPickupStepError(f"{prefix}.phi_free: MUST_BE_TRUE")
    if d["not_for_clinical_use"] is not True:
        raise ProvisionalPickupStepError(f"{prefix}.not_for_clinical_use: MUST_BE_TRUE")

    # Validate envelope strictly from its __dict__ snapshot.
    env_d = _extract_dc_dict(d["envelope"], _ENVELOPE_FIELDS, _EnvelopeSpecCls, f"{prefix}.envelope")
    plane_pt = _exact_vec3(env_d["opposing_plane_point_lps"], f"{prefix}.envelope.opposing_plane_point_lps")
    occ_raw = _exact_vec3(env_d["occlusal_up_normal_lps"], f"{prefix}.envelope.occlusal_up_normal_lps", max_abs=None)
    u_occ = _unit_vec3(occ_raw, f"{prefix}.envelope.occlusal_up_normal_lps")
    half_width = _exact_float(
        env_d["provisional_buccolingual_half_width_mm"],
        f"{prefix}.envelope.provisional_buccolingual_half_width_mm",
        allow_negative=False,
        allow_zero=False,
    )
    labial_margin_deg = _exact_float(
        env_d["labial_emergence_margin_deg"],
        f"{prefix}.envelope.labial_emergence_margin_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=90.0,
    )
    if labial_margin_deg >= 90.0:
        raise ProvisionalPickupStepError(f"{prefix}.envelope.labial_emergence_margin_deg: MUST_BE_LESS_THAN_90")

    # Validate thresholds strictly from its __dict__ snapshot.
    thr_d = _extract_dc_dict(d["thresholds"], _THRESHOLDS_FIELDS, _ThresholdsCls, f"{prefix}.thresholds")
    min_h_req = _exact_float(
        thr_d["min_trimmed_retention_height_mm"],
        f"{prefix}.thresholds.min_trimmed_retention_height_mm",
        allow_negative=False,
        allow_zero=False,
    )
    min_g_req = _exact_int(thr_d["min_retention_grooves"], f"{prefix}.thresholds.min_retention_grooves")
    min_opp_req = _exact_float(
        thr_d["min_opposing_occlusal_clearance_mm"],
        f"{prefix}.thresholds.min_opposing_occlusal_clearance_mm",
        allow_negative=False,
        allow_zero=True,
    )
    min_wall_req = _exact_float(
        thr_d["min_surrounding_acrylic_wall_mm"],
        f"{prefix}.thresholds.min_surrounding_acrylic_wall_mm",
        allow_negative=False,
        allow_zero=True,
    )
    min_inter_req = _exact_float(
        thr_d["min_inter_cylinder_clearance_mm"],
        f"{prefix}.thresholds.min_inter_cylinder_clearance_mm",
        allow_negative=False,
        allow_zero=True,
    )
    max_lab_cos_req = _exact_float(
        thr_d["max_labial_flare_component_cos"],
        f"{prefix}.thresholds.max_labial_flare_component_cos",
        allow_negative=True,
        allow_zero=True,
        max_abs=1.0,
    )

    # Validate cylinders tuple and every cylinder __dict__ snapshot.
    cyls_raw = d["cylinders"]
    if type(cyls_raw) is not tuple or len(cyls_raw) == 0 or len(cyls_raw) > _MAX_CYLINDERS:
        raise ProvisionalPickupStepError(f"{prefix}.cylinders: MUST_BE_NONEMPTY_TUPLE")

    n_cyl = _exact_int(d["n_cylinders"], f"{prefix}.n_cylinders", min_val=1, max_val=_MAX_CYLINDERS)
    if n_cyl != len(cyls_raw):
        raise ProvisionalPickupStepError(f"{prefix}.n_cylinders: MISMATCH")

    seen_sites: Set[str] = set()
    parsed_cyls: List[Dict[str, Any]] = []
    for c_idx, cyl_obj in enumerate(cyls_raw):
        cd = _extract_dc_dict(cyl_obj, _CYLINDER_FIELDS, _PickupCylinderSpecCls, f"{prefix}.cylinders[{c_idx}]")
        sid = _clean_id(cd["site_id"], f"{prefix}.cylinders[{c_idx}].site_id")
        skey = _canonical_key(sid)
        if skey in seen_sites:
            raise ProvisionalPickupStepError(f"{prefix}.cylinders[{c_idx}]: DUPLICATE_SITE_ID")
        seen_sites.add(skey)

        base = _exact_vec3(cd["base_center_lps"], f"{prefix}.cylinders[{c_idx}].base_center_lps")
        axis_raw = _exact_vec3(
            cd["axis_apical_to_coronal_lps"], f"{prefix}.cylinders[{c_idx}].axis_apical_to_coronal_lps", max_abs=None
        )
        u_axis = _unit_vec3(axis_raw, f"{prefix}.cylinders[{c_idx}].axis_apical_to_coronal_lps")
        axis_dot_occ = _dot3(u_axis, u_occ)
        if not math.isfinite(axis_dot_occ) or axis_dot_occ <= _CORONAL_FAST_FAIL_COS:
            raise ProvisionalPickupStepError(
                f"{prefix}.cylinders[{c_idx}].axis_apical_to_coronal_lps: MUST_POINT_CORONALLY"
            )
        if axis_dot_occ <= _CORONAL_EXACT_TRIGGER_COS:
            if not _is_strictly_coronal_exact(axis_raw, occ_raw):
                raise ProvisionalPickupStepError(
                    f"{prefix}.cylinders[{c_idx}].axis_apical_to_coronal_lps: MUST_POINT_CORONALLY"
                )
        rad = _exact_float(
            cd["outer_radius_mm"],
            f"{prefix}.cylinders[{c_idx}].outer_radius_mm",
            allow_negative=False,
            allow_zero=False,
        )
        ht = _exact_float(
            cd["trimmed_height_mm"],
            f"{prefix}.cylinders[{c_idx}].trimmed_height_mm",
            allow_negative=False,
            allow_zero=False,
        )
        grooves = _exact_int(cd["retention_groove_count"], f"{prefix}.cylinders[{c_idx}].retention_groove_count")
        lab_raw = _exact_vec3(cd["labial_dir_lps"], f"{prefix}.cylinders[{c_idx}].labial_dir_lps", max_abs=None)
        u_lab = _unit_vec3(lab_raw, f"{prefix}.cylinders[{c_idx}].labial_dir_lps")
        base_off = _exact_float(
            cd["base_buccolingual_offset_mm"],
            f"{prefix}.cylinders[{c_idx}].base_buccolingual_offset_mm",
            allow_negative=False,
            allow_zero=True,
        )

        u_lab_perp = _orthogonalize_labial_unit(
            lab_raw,
            occ_raw,
            u_lab,
            u_occ,
            f"{prefix}.cylinders[{c_idx}].labial_dir_lps",
        )

        delta_base = _sub3(base, plane_pt)
        delta_top = (
            delta_base[0] + ht * u_axis[0],
            delta_base[1] + ht * u_axis[1],
            delta_base[2] + ht * u_axis[2],
        )
        cx_ao = _cross3(u_axis, u_occ)
        sin_tilt = math.hypot(cx_ao[0], cx_ao[1], cx_ao[2])
        opp_clr = min(-_dot3(delta_top, u_occ), -_dot3(delta_base, u_occ)) - rad * sin_tilt
        acrylic_wall = half_width - base_off - rad - ht * abs(_dot3(u_axis, u_lab_perp))

        lab_cos = _dot3(u_axis, u_lab_perp)
        if lab_cos > 1.0:
            lab_cos = 1.0
        elif lab_cos < -1.0:
            lab_cos = -1.0
        cx_al = _cross3(u_axis, u_lab_perp)
        lab_angle_deg = math.degrees(math.atan2(math.hypot(cx_al[0], cx_al[1], cx_al[2]), lab_cos))

        parsed_cyls.append(
            {
                "site_id": sid,
                "canonical_key": skey,
                "base": base,
                "axis_raw": axis_raw,
                "u_axis": u_axis,
                "u_lab_perp": u_lab_perp,
                "outer_radius_mm": rad,
                "trimmed_height_mm": ht,
                "retention_groove_count": grooves,
                "opposing_clearance_mm": 0.0 if opp_clr == 0.0 else float(opp_clr),
                "acrylic_wall_mm": 0.0 if acrylic_wall == 0.0 else float(acrylic_wall),
                "labial_alignment_cos": 0.0 if lab_cos == 0.0 else float(lab_cos),
                "labial_emergence_angle_deg": 0.0 if lab_angle_deg == 0.0 else float(lab_angle_deg),
            }
        )

    ordered = sorted(parsed_cyls, key=lambda item: item["canonical_key"])
    exp_min_h = min(item["trimmed_height_mm"] for item in ordered)
    exp_min_g = min(item["retention_groove_count"] for item in ordered)
    exp_min_opp = min(item["opposing_clearance_mm"] for item in ordered)
    exp_min_wall = min(item["acrylic_wall_mm"] for item in ordered)
    exp_max_lab_cos = max(item["labial_alignment_cos"] for item in ordered)
    exp_min_lab_deg = min(item["labial_emergence_angle_deg"] for item in ordered)

    exp_min_inter: Optional[float] = None
    if len(ordered) >= 2:
        best_inter = math.inf
        for i in range(len(ordered)):
            ci = ordered[i]
            for j in range(i + 1, len(ordered)):
                cj = ordered[j]
                dist_ij = _seg_seg_dist3(
                    ci["base"],
                    ci["u_axis"],
                    ci["trimmed_height_mm"],
                    cj["base"],
                    cj["u_axis"],
                    cj["trimmed_height_mm"],
                    axis_i_raw=ci["axis_raw"],
                    axis_j_raw=cj["axis_raw"],
                )
                clr_ij = dist_ij - ci["outer_radius_mm"] - cj["outer_radius_mm"]
                if clr_ij < best_inter:
                    best_inter = clr_ij
        exp_min_inter = 0.0 if best_inter == 0.0 else float(best_inter)

    exp_reasons: List[str] = []
    if exp_min_h < min_h_req - _btol(min_h_req):
        exp_reasons.append("CYLINDER_RETENTION_HEIGHT_TOO_SHORT")
    if exp_min_g < min_g_req:
        exp_reasons.append("INSUFFICIENT_RETENTION_GROOVES")
    if exp_min_opp < min_opp_req - _btol(min_opp_req):
        exp_reasons.append("OPPOSING_OCCLUSAL_INTERFERENCE")
    if exp_min_wall < min_wall_req - _btol(min_wall_req):
        exp_reasons.append("PROVISIONAL_ACRYLIC_WALL_TOO_THIN")
    if exp_min_inter is not None and exp_min_inter < min_inter_req - _btol(min_inter_req):
        exp_reasons.append("INTER_CYLINDER_COLLISION_OR_CROWDING")
    if (
        exp_max_lab_cos > max_lab_cos_req + _btol(max_lab_cos_req)
        or exp_min_lab_deg < labial_margin_deg - _btol(labial_margin_deg)
    ):
        exp_reasons.append("LABIAL_ESTHETIC_EMERGENCE_VIOLATION")

    exp_passed = len(exp_reasons) == 0
    exp_status = "PASS" if exp_passed else "FAIL"

    # Cross-verify persisted QC fields against independent analytical recomputation.
    def _verify_float(field: str, expected: float) -> float:
        actual = _exact_float(d[field], f"{prefix}.{field}", max_abs=None)
        if abs(actual - expected) > _btol(expected):
            raise ProvisionalPickupStepError(f"{prefix}.{field}: RECOMPUTATION_MISMATCH")
        return actual

    min_h_val = _verify_float("min_trimmed_height_mm", exp_min_h)
    min_g_val = _exact_int(d["min_retention_grooves_observed"], f"{prefix}.min_retention_grooves_observed")
    if min_g_val != exp_min_g:
        raise ProvisionalPickupStepError(f"{prefix}.min_retention_grooves_observed: RECOMPUTATION_MISMATCH")
    min_opp_val = _verify_float("min_opposing_clearance_mm", exp_min_opp)
    min_wall_val = _verify_float("min_acrylic_wall_mm", exp_min_wall)

    min_inter_raw = d["min_inter_cylinder_clearance_mm"]
    min_inter_val: Optional[float]
    if exp_min_inter is None:
        if min_inter_raw is not None:
            raise ProvisionalPickupStepError(f"{prefix}.min_inter_cylinder_clearance_mm: MUST_BE_NONE")
        min_inter_val = None
    else:
        min_inter_val = _verify_float("min_inter_cylinder_clearance_mm", exp_min_inter)

    max_lab_cos_val = _verify_float("max_labial_alignment_cos", exp_max_lab_cos)
    min_lab_deg_val = _verify_float("min_labial_emergence_angle_deg", exp_min_lab_deg)

    status = d["status"]
    if type(status) is not str or status not in _ALLOWED_STATUSES:
        raise ProvisionalPickupStepError(f"{prefix}.status: INVALID_STATUS")
    passed = d["passed"]
    if type(passed) is not bool:
        raise ProvisionalPickupStepError(f"{prefix}.passed: MUST_BE_EXACT_BOOL")
    try:
        reasons_tuple = _VALIDATE_CLOSED_REASONS(
            d["failure_reasons"],
            _ALLOWED_FAILURE_REASONS,
            field_name=f"{prefix}.failure_reasons",
        )
    except _PHI_GUARD_ERROR as exc:
        raise ProvisionalPickupStepError(str(exc)) from None

    if status != exp_status or passed is not exp_passed or list(reasons_tuple) != exp_reasons:
        raise ProvisionalPickupStepError(f"{prefix}: STATUS_OR_FAILURE_REASONS_TAMPERED")

    cyl_rows: List[Dict[str, Any]] = [
        {
            "site_id": item["site_id"],
            "base_center_lps": [item["base"][0], item["base"][1], item["base"][2]],
            "axis_unit_lps": [item["u_axis"][0], item["u_axis"][1], item["u_axis"][2]],
            "labial_unit_lps": [item["u_lab_perp"][0], item["u_lab_perp"][1], item["u_lab_perp"][2]],
            "outer_radius_mm": item["outer_radius_mm"],
            "trimmed_height_mm": item["trimmed_height_mm"],
            "retention_groove_count": item["retention_groove_count"],
            "opposing_clearance_mm": item["opposing_clearance_mm"],
            "acrylic_wall_mm": item["acrylic_wall_mm"],
            "labial_alignment_cos": item["labial_alignment_cos"],
            "labial_emergence_angle_deg": item["labial_emergence_angle_deg"],
        }
        for item in ordered
    ]

    case_row: Dict[str, Any] = {
        "case_id": case_id,
        "status": status,
        "passed": passed,
        "n_cylinders": n_cyl,
        "min_trimmed_height_mm": min_h_val,
        "min_retention_grooves_observed": min_g_val,
        "min_opposing_clearance_mm": min_opp_val,
        "min_acrylic_wall_mm": min_wall_val,
        "min_inter_cylinder_clearance_mm": min_inter_val,
        "max_labial_alignment_cos": max_lab_cos_val,
        "min_labial_emergence_angle_deg": min_lab_deg_val,
        "envelope": {
            "opposing_plane_point_lps": [plane_pt[0], plane_pt[1], plane_pt[2]],
            "occlusal_up_unit_lps": [u_occ[0], u_occ[1], u_occ[2]],
            "provisional_buccolingual_half_width_mm": half_width,
            "labial_emergence_margin_deg": labial_margin_deg,
        },
        "thresholds": {
            "min_trimmed_retention_height_mm": min_h_req,
            "min_retention_grooves": min_g_req,
            "min_opposing_occlusal_clearance_mm": min_opp_req,
            "min_surrounding_acrylic_wall_mm": min_wall_req,
            "min_inter_cylinder_clearance_mm": min_inter_req,
            "max_labial_flare_component_cos": max_lab_cos_req,
        },
        "failure_reasons": list(reasons_tuple),
        "cylinders": cyl_rows,
    }
    return case_row, list(reasons_tuple)


def provisional_pickup_diagnostics(
    qc_results: Union[Any, Sequence[Any]],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a read-only, tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON summary.

    Accepts either a single :class:`ivn.provisional_pickup_qc.ProvisionalPickupQC` or a non-empty
    ``list`` / ``tuple`` of them (e.g., upper + lower immediate All-on-X arches). Enforces
    ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``,
    ``phi_free=True``, and NEVER mutates ``review_graph``.
    """
    clean_tag = _clean_id(case_tag, "case_tag")

    if review_graph is not None and type(review_graph) is not _ReviewGraphCls:
        raise ProvisionalPickupStepError("review_graph: MUST_BE_REVIEW_GRAPH_OR_NONE")

    if type(qc_results) is _ProvisionalPickupQCCls:
        items: Tuple[Any, ...] = (qc_results,)
    elif type(qc_results) in (list, tuple):
        if len(qc_results) == 0:
            raise ProvisionalPickupStepError("qc_results: MUST_BE_NONEMPTY")
        if len(qc_results) > _MAX_CASES:
            raise ProvisionalPickupStepError("qc_results: EXCEEDS_MAX_CASES")
        items = tuple(qc_results)
    else:
        raise ProvisionalPickupStepError("qc_results: MUST_BE_QC_OR_SEQUENCE")

    case_rows: List[Dict[str, Any]] = []
    seen_case_keys: Set[str] = set()
    blocking_reason_set: Set[str] = set()
    n_passed = 0
    n_failed = 0
    n_cylinders_total = 0

    overall_min_h: Optional[float] = None
    overall_min_g: Optional[int] = None
    overall_min_opp: Optional[float] = None
    overall_min_wall: Optional[float] = None
    overall_min_inter: Optional[float] = None
    overall_max_lab_cos: Optional[float] = None
    overall_min_lab_deg: Optional[float] = None

    for idx, qc in enumerate(items):
        row, reasons = _verify_and_serialize_qc(qc, idx)
        ckey = _canonical_key(row["case_id"])
        if ckey in seen_case_keys:
            raise ProvisionalPickupStepError(f"qc_results[{idx}]: DUPLICATE_CASE_ID")
        seen_case_keys.add(ckey)
        case_rows.append(row)

        n_cylinders_total += row["n_cylinders"]
        if row["status"] == "PASS":
            n_passed += 1
        else:
            n_failed += 1
        blocking_reason_set.update(reasons)

        if overall_min_h is None or row["min_trimmed_height_mm"] < overall_min_h:
            overall_min_h = row["min_trimmed_height_mm"]
        if overall_min_g is None or row["min_retention_grooves_observed"] < overall_min_g:
            overall_min_g = row["min_retention_grooves_observed"]
        if overall_min_opp is None or row["min_opposing_clearance_mm"] < overall_min_opp:
            overall_min_opp = row["min_opposing_clearance_mm"]
        if overall_min_wall is None or row["min_acrylic_wall_mm"] < overall_min_wall:
            overall_min_wall = row["min_acrylic_wall_mm"]
        inter_v = row["min_inter_cylinder_clearance_mm"]
        if inter_v is not None and (overall_min_inter is None or inter_v < overall_min_inter):
            overall_min_inter = inter_v
        if overall_max_lab_cos is None or row["max_labial_alignment_cos"] > overall_max_lab_cos:
            overall_max_lab_cos = row["max_labial_alignment_cos"]
        if overall_min_lab_deg is None or row["min_labial_emergence_angle_deg"] < overall_min_lab_deg:
            overall_min_lab_deg = row["min_labial_emergence_angle_deg"]

    blocking_reasons: List[str] = [r for r in _CANONICAL_FAILURE_REASONS if r in blocking_reason_set]
    overall_status = "PASS" if n_failed == 0 else "FAIL"
    payload: Dict[str, Any] = {
        "diagnostics_kind": "provisional_pickup_cylinder_qc",
        "case_tag": clean_tag,
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "not_for_clinical_use": True,
        "n_cases": len(case_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_cylinders_total": n_cylinders_total,
        "min_trimmed_height_mm_overall": overall_min_h,
        "min_retention_grooves_overall": overall_min_g,
        "min_opposing_clearance_mm_overall": overall_min_opp,
        "min_acrylic_wall_mm_overall": overall_min_wall,
        "min_inter_cylinder_clearance_mm_overall": overall_min_inter,
        "max_labial_alignment_cos_overall": overall_max_lab_cos,
        "min_labial_emergence_angle_deg_overall": overall_min_lab_deg,
        "blocking_reasons": blocking_reasons,
        "cases": case_rows,
    }

    try:
        _VALIDATE_CLEAN_NESTED(
            payload,
            max_depth=32,
            max_nodes=_MAX_PAYLOAD_NODES,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PHI_GUARD_ERROR as exc:
        raise ProvisionalPickupStepError(str(exc)) from None

    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
