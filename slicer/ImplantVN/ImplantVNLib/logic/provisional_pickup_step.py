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


# =============================================================================
# Wave 26 Slice 4 (#209 ADAPTER-PROVISIONAL-PICKUP-QC):
# Hardened zero-echo preset loader, pure-stdlib chairside adapter & clinical-
# honesty Vietnamese status formatter. Append-only; zero edits to lines 1-879
# and zero rebinding of pre-existing module globals.
# =============================================================================

import os as _a209_os
import stat as _a209_stat
import sys as _a209_sys
from collections.abc import Iterable as _a209_Iterable, Mapping as _a209_Mapping
from pathlib import Path as _a209_Path

from ivn.provisional_pickup_qc import (
    ProvisionalPickupQCError as _a209_QCErrorCls,
    evaluate_provisional_pickup_qc as _a209_EVAL_PICKUP_QC,
)

# Module-load-bound stdlib / step references immune to post-import monkeypatching.
_a209_JSON_LOADS = json.loads
_a209_JSON_DECODE_ERROR = json.JSONDecodeError
_a209_ISFINITE = math.isfinite
_a209_HYPOT = math.hypot
_a209_COPYSIGN = math.copysign
_a209_FSUM = math.fsum
_a209_DIAGNOSTICS_FN = provisional_pickup_diagnostics
_a209_CLEAN_ID_FN = _clean_id
_a209_EXACT_INT_FN = _exact_int
_a209_CANONICAL_KEY_FN = _canonical_key
_a209_DOT3_FN = _dot3
_a209_CROSS3_FN = _cross3
_a209_SUB3_FN = _sub3

DEFAULT_PROVISIONAL_PICKUP_QC_PRESET: _a209_Path = (
    _a209_Path(__file__).resolve().parents[4] / "config" / "presets" / "provisional_pickup_qc_ivn.json"
)
_a209_MAX_PRESET_BYTES: int = 65536
_a209_MAX_DISCLAIMER_CHARS: int = 1024
_a209_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a209_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
    {
        "schema_version",
        "preset_id",
        "preset_source",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "disclaimer_vi",
        "assumptions",
        "parameters",
    }
)
_a209_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "cylinder_outer_radius_mm",
        "assumed_trimmed_height_mm",
        "assumed_retention_groove_count",
        "assumed_base_buccolingual_offset_mm",
        "assumed_opposing_plane_offset_mm",
        "assumed_provisional_buccolingual_half_width_mm",
        "labial_emergence_margin_deg",
    }
)
_a209_MANDIBLE_FDI_SEQ: Tuple[int, ...] = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)
_a209_MAXILLA_FDI_SEQ: Tuple[int, ...] = (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28)
_a209_MANDIBLE_FDI_ORDER: Dict[int, int] = {fdi: idx for idx, fdi in enumerate(_a209_MANDIBLE_FDI_SEQ)}
_a209_MAXILLA_FDI_ORDER: Dict[int, int] = {fdi: idx for idx, fdi in enumerate(_a209_MAXILLA_FDI_SEQ)}
_a209_ALLOWED_INT_TYPE_NAMES: FrozenSet[str] = frozenset(
    {
        "int8",
        "int16",
        "int32",
        "int64",
        "longlong",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "ulonglong",
    }
)
_a209_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
    {
        "float16",
        "float32",
        "float64",
        *_a209_ALLOWED_INT_TYPE_NAMES,
    }
)
_a209_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a209_MIN_DIRECTION_NORM: float = 1e-12
_a209_MIN_TANGENT_NORM: float = 1e-9
_a209_MIN_PLATFORM_DIST_MM: float = 1e-6
_a209_MIN_ADAPTER_SITES: int = 1
_a209_MAX_ADAPTER_SITES: int = 16
_a209_MAX_BASE_LIFT_MM: float = 50.0
_a209_MAX_CYLINDER_RADIUS_MM: float = 50.0
_a209_ALLOWED_ORDERING_MODES: FrozenSet[str] = frozenset({"canonical_fdi_arch", "caller_sequence"})
_a209_MISSING_SENTINEL: object = object()

_a209_REASON_OCCLUSAL_FRAME: str = "OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES"
_a209_REASON_SEAT_GEOMETRY: str = "CYLINDER_SEAT_GEOMETRY_UNMEASURED"
_a209_REASON_LABIAL_ARCH: str = "LABIAL_DIRECTION_ESTIMATED_FROM_ARCH"
_a209_REASON_TRIMMED_HEIGHT: str = "TRIMMED_CYLINDER_HEIGHT_UNMEASURED"
_a209_REASON_RETENTION_GROOVES: str = "RETENTION_GROOVES_UNMEASURED"
_a209_REASON_OPPOSING_PLANE: str = "OPPOSING_OCCLUSAL_PLANE_UNMEASURED"
_a209_REASON_FLANGE_WIDTH: str = "PROVISIONAL_FLANGE_WIDTH_UNMEASURED"
_a209_REASON_MIDLINE_OFFSET: str = "CYLINDER_MIDLINE_OFFSET_UNMEASURED"

_a209_CANONICAL_ADAPTER_REASONS: Tuple[str, ...] = (
    _a209_REASON_OCCLUSAL_FRAME,
    _a209_REASON_SEAT_GEOMETRY,
    _a209_REASON_LABIAL_ARCH,
    _a209_REASON_TRIMMED_HEIGHT,
    _a209_REASON_RETENTION_GROOVES,
    _a209_REASON_OPPOSING_PLANE,
    _a209_REASON_FLANGE_WIDTH,
    _a209_REASON_MIDLINE_OFFSET,
)
_a209_ALLOWED_ADAPTER_REASON_SET: FrozenSet[str] = frozenset(_a209_CANONICAL_ADAPTER_REASONS)

_a209_UNKNOWN_PICKUP_QC_STATUS: str = (
    "QC ống pick-up hàm tạm (All-on-X): UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_PROVISIONAL_PICKUP_QC_PRESET",
    "ProvisionalPickupQCPreset",
    "load_provisional_pickup_qc_preset",
    "evaluate_multi_implant_provisional_pickup_qc",
    "format_provisional_pickup_qc_status",
]


class ProvisionalPickupQCPreset:
    """Immutable validated chairside preset for immediate All-on-X provisional pick-up cylinder QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "cylinder_outer_radius_mm",
        "assumed_trimmed_height_mm",
        "assumed_retention_groove_count",
        "assumed_base_buccolingual_offset_mm",
        "assumed_opposing_plane_offset_mm",
        "assumed_provisional_buccolingual_half_width_mm",
        "labial_emergence_margin_deg",
        "disclaimer_vi",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    )

    def __init__(
        self,
        schema_version: int,
        preset_id: str,
        preset_source: str,
        thresholds: _ThresholdsCls,
        cylinder_outer_radius_mm: float,
        assumed_trimmed_height_mm: float,
        assumed_retention_groove_count: int,
        assumed_base_buccolingual_offset_mm: float,
        assumed_opposing_plane_offset_mm: float,
        assumed_provisional_buccolingual_half_width_mm: float,
        labial_emergence_margin_deg: float,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "cylinder_outer_radius_mm", cylinder_outer_radius_mm)
        object.__setattr__(self, "assumed_trimmed_height_mm", assumed_trimmed_height_mm)
        object.__setattr__(self, "assumed_retention_groove_count", assumed_retention_groove_count)
        object.__setattr__(self, "assumed_base_buccolingual_offset_mm", assumed_base_buccolingual_offset_mm)
        object.__setattr__(self, "assumed_opposing_plane_offset_mm", assumed_opposing_plane_offset_mm)
        object.__setattr__(
            self, "assumed_provisional_buccolingual_half_width_mm", assumed_provisional_buccolingual_half_width_mm
        )
        object.__setattr__(self, "labial_emergence_margin_deg", labial_emergence_margin_deg)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("ProvisionalPickupQCPreset is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("ProvisionalPickupQCPreset is immutable")

    def _a209_as_tuple(self) -> Tuple[Any, ...]:
        return tuple(getattr(self, slot) for slot in self.__slots__)

    def __eq__(self, other: object) -> bool:
        if type(other) is not ProvisionalPickupQCPreset:
            return NotImplemented
        return self._a209_as_tuple() == other._a209_as_tuple()

    def __hash__(self) -> int:
        return hash(self._a209_as_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(f"{slot}={getattr(self, slot)!r}" for slot in self.__slots__)
        return f"ProvisionalPickupQCPreset({parts})"


def _a209_clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _a209_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a209_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a209_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a209_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a209_clean_id_strict(value: object, field_name: str, error_code: str) -> str:
    """Validate identifier via existing ``_clean_id`` plus explicit ``allow_dicom_geometry_keys=False``."""
    try:
        cleaned = _a209_CLEAN_ID_FN(value, field_name)
        cleaned = _VALIDATE_CLEAN_ID(
            cleaned,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except (ProvisionalPickupStepError, _PHI_GUARD_ERROR):
        raise ProvisionalPickupStepError(error_code) from None
    return cleaned


def _a209_reject_non_finite_preset_constant(_token: str) -> Any:
    raise ProvisionalPickupStepError("provisional_pickup_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a209_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a209_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    allow_negative: bool = False,
    min_value: float = 0.0,
    max_value: float,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: NUMERIC_OVERFLOW") from None
    if not _a209_ISFINITE(fv):
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a209_COPYSIGN(1.0, fv) < 0.0:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: NEGATIVE_ZERO_REJECTED")
    if fv > max_value:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_negative:
        if fv < min_value:
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: PARAMETER_OUT_OF_RANGE")
        if not allow_zero and fv == 0.0:
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: ZERO_PARAMETER_REJECTED")
    elif allow_zero:
        if fv < min_value:
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0 or fv < min_value:
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _a209_clean_zero(fv)


def _a209_preset_exact_int(value: object, *, min_val: int = 0, max_val: int = _MAX_GROOVES) -> int:
    try:
        return _a209_EXACT_INT_FN(value, "preset_int", min_val=min_val, max_val=max_val)
    except ProvisionalPickupStepError:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_INTEGER_PARAMETER") from None


def _a209_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a209_MAX_DISCLAIMER_CHARS:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        return _VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a209_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PHI_GUARD_ERROR:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _a209_is_macos_root_alias(path: _a209_Path) -> bool:
    return _a209_sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a209_assert_not_symlink_or_junction(cur: _a209_Path) -> None:
    if _a209_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a209_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a209_os.lstat(cur)
    except ProvisionalPickupStepError:
        raise
    except OSError:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _a209_stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _a209_WINDOWS_SYMLINK_REPARSE_TAGS:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: SYMLINK_PATH_REJECTED")


def _a209_assert_no_symlink_chain(path: _a209_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a209_Path] = None
        for part in path.parts:
            cur = _a209_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a209_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a209_Path.cwd() / path
        except OSError:
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a209_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a209_assert_not_symlink_or_junction(cur_abs)


def _a209_read_regular_preset_text(path: _a209_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with TOCTOU inode guard."""
    _a209_assert_no_symlink_chain(path)
    try:
        lst = _a209_os.lstat(path)
    except OSError:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a209_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a209_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a209_stat.S_ISREG(lst.st_mode)
    ):
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a209_MAX_PRESET_BYTES:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a209_os.lstat(resolved)
    except OSError:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a209_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a209_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a209_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a209_MAX_PRESET_BYTES:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a209_os.O_RDONLY | getattr(_a209_os, "O_NOFOLLOW", 0)
    try:
        fd = _a209_os.open(_a209_os.fspath(path), flags)
    except OSError:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a209_os.fstat(fd)
        if (
            not _a209_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a209_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a209_os.read(fd, _a209_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a209_MAX_PRESET_BYTES:
                raise ProvisionalPickupStepError("provisional_pickup_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except ProvisionalPickupStepError:
        raise
    except OSError:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a209_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_UTF8") from None


def load_provisional_pickup_qc_preset(
    preset_path: Optional[Union[_a209_Path, str, _a209_os.PathLike]] = None,
) -> ProvisionalPickupQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/provisional_pickup_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_PROVISIONAL_PICKUP_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: EMPTY_PRESET_PATH")
        path = _a209_Path(preset_path)
    elif isinstance(preset_path, _a209_os.PathLike):
        try:
            raw_fspath = _a209_os.fspath(preset_path)
        except (TypeError, ValueError):
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise ProvisionalPickupStepError("provisional_pickup_qc_preset: EMPTY_PRESET_PATH")
        path = _a209_Path(raw_fspath)
    else:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_PRESET_PATH")

    text = _a209_read_regular_preset_text(path)
    try:
        raw = _a209_JSON_LOADS(
            text,
            parse_constant=_a209_reject_non_finite_preset_constant,
            object_pairs_hook=_a209_reject_duplicate_preset_keys,
        )
    except ProvisionalPickupStepError:
        raise
    except (_a209_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a209_PRESET_TOP_KEYS:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a209_is_valid_preset_token(preset_id):
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_PRESET_ID")
    preset_id = _a209_clean_id_strict(
        preset_id, "preset_id", "provisional_pickup_qc_preset: INVALID_PRESET_ID"
    )

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a209_ALLOWED_PRESET_SOURCES:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a209_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a209_PRESET_ASSUMPTIONS_KEYS:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    cyl_radius = _a209_preset_exact_float(
        assumptions["cylinder_outer_radius_mm"], allow_zero=False, max_value=_a209_MAX_CYLINDER_RADIUS_MM
    )
    assumed_height = _a209_preset_exact_float(
        assumptions["assumed_trimmed_height_mm"], allow_zero=False, max_value=100.0
    )
    assumed_grooves = _a209_preset_exact_int(
        assumptions["assumed_retention_groove_count"], min_val=0, max_val=_MAX_GROOVES
    )
    assumed_base_off = _a209_preset_exact_float(
        assumptions["assumed_base_buccolingual_offset_mm"], allow_zero=True, max_value=100.0
    )
    if assumed_base_off != 0.0:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: ASSUMED_BASE_OFFSET_MUST_BE_ZERO")
    assumed_opp_off = _a209_preset_exact_float(
        assumptions["assumed_opposing_plane_offset_mm"], allow_zero=False, max_value=100.0
    )
    assumed_half_w = _a209_preset_exact_float(
        assumptions["assumed_provisional_buccolingual_half_width_mm"], allow_zero=False, max_value=100.0
    )
    labial_margin_deg = _a209_preset_exact_float(
        assumptions["labial_emergence_margin_deg"], allow_zero=True, max_value=90.0
    )
    if labial_margin_deg >= 90.0:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: LABIAL_MARGIN_OUT_OF_RANGE")

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THRESHOLDS_FIELDS:
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_PARAMETERS_SECTION")

    thr_min_h = _a209_preset_exact_float(
        params["min_trimmed_retention_height_mm"], allow_zero=False, max_value=_MAX_LENGTH_MM
    )
    thr_min_g = _a209_preset_exact_int(params["min_retention_grooves"], min_val=0, max_val=_MAX_GROOVES)
    thr_min_opp = _a209_preset_exact_float(
        params["min_opposing_occlusal_clearance_mm"], allow_zero=True, max_value=_MAX_LENGTH_MM
    )
    thr_min_wall = _a209_preset_exact_float(
        params["min_surrounding_acrylic_wall_mm"], allow_zero=True, max_value=_MAX_LENGTH_MM
    )
    thr_min_inter = _a209_preset_exact_float(
        params["min_inter_cylinder_clearance_mm"], allow_zero=True, max_value=_MAX_LENGTH_MM
    )
    thr_max_lab_cos = _a209_preset_exact_float(
        params["max_labial_flare_component_cos"],
        allow_zero=True,
        allow_negative=True,
        min_value=-1.0,
        max_value=1.0,
    )

    try:
        thresholds = _ThresholdsCls(
            min_trimmed_retention_height_mm=thr_min_h,
            min_retention_grooves=thr_min_g,
            min_opposing_occlusal_clearance_mm=thr_min_opp,
            min_surrounding_acrylic_wall_mm=thr_min_wall,
            min_inter_cylinder_clearance_mm=thr_min_inter,
            max_labial_flare_component_cos=thr_max_lab_cos,
        )
    except (_a209_QCErrorCls, ValueError, TypeError):
        raise ProvisionalPickupStepError("provisional_pickup_qc_preset: INVALID_THRESHOLDS") from None

    return ProvisionalPickupQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        cylinder_outer_radius_mm=cyl_radius,
        assumed_trimmed_height_mm=assumed_height,
        assumed_retention_groove_count=assumed_grooves,
        assumed_base_buccolingual_offset_mm=assumed_base_off,
        assumed_opposing_plane_offset_mm=assumed_opp_off,
        assumed_provisional_buccolingual_half_width_mm=assumed_half_w,
        labial_emergence_margin_deg=labial_margin_deg,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a209_is_numpy_module(mod_name: str) -> bool:
    return mod_name == "numpy" or mod_name.startswith("numpy.")


def _a209_coerce_float(value: object, code_prefix: str) -> float:
    """Pure-stdlib coercion of Python int/float or duck-typed NumPy numeric scalar (no numpy import)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise ProvisionalPickupStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        _a209_is_numpy_module(vtype.__module__) and vtype.__name__ in _a209_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise ProvisionalPickupStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise ProvisionalPickupStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _a209_ISFINITE(fv):
        raise ProvisionalPickupStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _a209_clean_zero(fv)


def _a209_coerce_grooves_int(value: object) -> int:
    """Validate retention groove count via existing ``_exact_int`` (rejects bool, caps at _MAX_GROOVES)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise ProvisionalPickupStepError("measured_retention_grooves: INVALID_EXACT_INT")
    candidate: object = value
    if vtype is not int and (
        _a209_is_numpy_module(vtype.__module__) and vtype.__name__ in _a209_ALLOWED_INT_TYPE_NAMES
    ):
        try:
            candidate = int(value)  # type: ignore[arg-type]
        except (OverflowError, TypeError, ValueError):
            raise ProvisionalPickupStepError("measured_retention_grooves: INVALID_EXACT_INT") from None
    try:
        return _a209_EXACT_INT_FN(candidate, "measured_retention_grooves", min_val=0, max_val=_MAX_GROOVES)
    except ProvisionalPickupStepError:
        raise ProvisionalPickupStepError("measured_retention_grooves: INVALID_EXACT_INT") from None


def _a209_coerce_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Pure-stdlib duck-typed 3-vector coercion (tuple, list, or 1D (3,) numeric ndarray)."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        if len(value) != 3:
            raise ProvisionalPickupStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value
    elif (
        _a209_is_numpy_module(vtype.__module__)
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise ProvisionalPickupStepError(f"{code_prefix}: INVALID_VEC3")
        try:
            raw_seq = tuple(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise ProvisionalPickupStepError(f"{code_prefix}: INVALID_VEC3") from None
        if len(raw_seq) != 3:
            raise ProvisionalPickupStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise ProvisionalPickupStepError(f"{code_prefix}: INVALID_VEC3")

    out = (
        _a209_coerce_float(raw_seq[0], code_prefix),
        _a209_coerce_float(raw_seq[1], code_prefix),
        _a209_coerce_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise ProvisionalPickupStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a209_scaled_norm3(x: float, y: float, z: float) -> float:
    m = max(abs(x), abs(y), abs(z))
    if not _a209_ISFINITE(m) or m == 0.0:
        return 0.0
    return m * _a209_HYPOT(x / m, y / m, z / m)


def _a209_normalize_dir(vec: Tuple[float, float, float], code_prefix: str) -> Tuple[float, float, float]:
    nrm = _a209_scaled_norm3(vec[0], vec[1], vec[2])
    if not _a209_ISFINITE(nrm) or nrm <= _a209_MIN_DIRECTION_NORM:
        raise ProvisionalPickupStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    m = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    sx, sy, sz = vec[0] / m, vec[1] / m, vec[2] / m
    sn = _a209_HYPOT(sx, sy, sz)
    if not _a209_ISFINITE(sn) or sn <= 0.0:
        raise ProvisionalPickupStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = sx / sn, sy / sn, sz / sn
    if not (_a209_ISFINITE(ux) and _a209_ISFINITE(uy) and _a209_ISFINITE(uz)):
        raise ProvisionalPickupStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (_a209_clean_zero(ux), _a209_clean_zero(uy), _a209_clean_zero(uz))


def _a209_extract_site_entry(entry: Any) -> Tuple[Any, Any]:
    if type(entry) in (tuple, list):
        if len(entry) != 2:
            raise ProvisionalPickupStepError("sites: INVALID_SITE_ENTRY")
        raw_id, pose = entry[0], entry[1]
    elif entry is not None and getattr(entry, "pose", _a209_MISSING_SENTINEL) is not _a209_MISSING_SENTINEL:
        raw_id = getattr(entry, "fdi", _a209_MISSING_SENTINEL)
        if raw_id is _a209_MISSING_SENTINEL or raw_id is None:
            raw_id = getattr(entry, "site_id", _a209_MISSING_SENTINEL)
        pose = getattr(entry, "pose")
    elif entry is not None and getattr(entry, "platform_lps", _a209_MISSING_SENTINEL) is not _a209_MISSING_SENTINEL:
        raw_id = getattr(entry, "fdi", _a209_MISSING_SENTINEL)
        if raw_id is _a209_MISSING_SENTINEL or raw_id is None:
            raw_id = getattr(entry, "site_id", _a209_MISSING_SENTINEL)
        pose = entry
    else:
        raise ProvisionalPickupStepError("sites: INVALID_SITE_ENTRY")

    if raw_id is _a209_MISSING_SENTINEL or pose is None:
        raise ProvisionalPickupStepError("sites: INVALID_SITE_ENTRY")
    return raw_id, pose


def _a209_resolve_per_site_values(
    raw_input: Any,
    parsed_sites: List[Dict[str, Any]],
    field_name: str,
    coerce_fn: Any,
) -> List[Any]:
    """Resolve positional Sequence or site-keyed Mapping BEFORE canonical FDI sorting."""
    n = len(parsed_sites)
    if isinstance(raw_input, _a209_Mapping):
        if len(raw_input) != n:
            raise ProvisionalPickupStepError(f"{field_name}: SITE_COUNT_MISMATCH")
        fdi_to_idx: Dict[int, int] = {}
        key_to_idx: Dict[str, int] = {}
        for idx, rec in enumerate(parsed_sites):
            if rec["fdi"] is not None:
                fdi_to_idx[rec["fdi"]] = idx
            key_to_idx[_a209_CANONICAL_KEY_FN(rec["site_id"])] = idx

        resolved: Dict[int, Any] = {}
        for key, raw_val in raw_input.items():
            if type(key) is int:
                idx_opt = fdi_to_idx.get(key)
            elif type(key) is str:
                clean_k = _a209_clean_id_strict(key, "site_key", f"{field_name}: INVALID_SITE_KEY")
                idx_opt = key_to_idx.get(_a209_CANONICAL_KEY_FN(clean_k))
            else:
                raise ProvisionalPickupStepError(f"{field_name}: INVALID_SITE_KEY")
            if idx_opt is None:
                raise ProvisionalPickupStepError(f"{field_name}: UNKNOWN_SITE_KEY")
            if idx_opt in resolved:
                raise ProvisionalPickupStepError(f"{field_name}: DUPLICATE_SITE_KEY")
            resolved[idx_opt] = coerce_fn(raw_val)
        if len(resolved) != n:
            raise ProvisionalPickupStepError(f"{field_name}: MISSING_SITE_VALUE")
        return [resolved[i] for i in range(n)]

    if type(raw_input) in (tuple, list):
        if len(raw_input) != n:
            raise ProvisionalPickupStepError(f"{field_name}: LENGTH_MISMATCH")
        return [coerce_fn(raw_val) for raw_val in raw_input]

    raise ProvisionalPickupStepError(f"{field_name}: INVALID_TYPE")


def _a209_estimate_arch_labial_dirs(
    ordered_sites: List[Dict[str, Any]],
    u_occ: Tuple[float, float, float],
    arch_label: str,
) -> List[Tuple[float, float, float]]:
    """Compute SO(3)-covariant outward buccal/labial unit normals along Right-to-Left FDI chord."""
    n = len(ordered_sites)
    out: List[Tuple[float, float, float]] = []
    for i in range(n):
        if i == 0:
            raw_t = _a209_SUB3_FN(ordered_sites[1]["platform_lps"], ordered_sites[0]["platform_lps"])
        elif i == n - 1:
            raw_t = _a209_SUB3_FN(ordered_sites[n - 1]["platform_lps"], ordered_sites[n - 2]["platform_lps"])
        else:
            raw_t = _a209_SUB3_FN(ordered_sites[i + 1]["platform_lps"], ordered_sites[i - 1]["platform_lps"])
        tdot = _a209_DOT3_FN(raw_t, u_occ)
        t_proj = (
            raw_t[0] - tdot * u_occ[0],
            raw_t[1] - tdot * u_occ[1],
            raw_t[2] - tdot * u_occ[2],
        )
        t_norm = _a209_scaled_norm3(t_proj[0], t_proj[1], t_proj[2])
        if not _a209_ISFINITE(t_norm) or t_norm <= _a209_MIN_TANGENT_NORM:
            raise ProvisionalPickupStepError("provisional_pickup_qc: DEGENERATE_ARCH_TANGENT")
        raw_lab = _a209_CROSS3_FN(t_proj, u_occ) if arch_label == "mandible" else _a209_CROSS3_FN(u_occ, t_proj)
        out.append(_a209_normalize_dir(raw_lab, "labial_dir_lps"))
    return out


def _a209_map_engine_error(exc: Exception, default_code: str) -> ProvisionalPickupStepError:
    msg = str(exc)
    if "MUST_POINT_CORONALLY" in msg:
        return ProvisionalPickupStepError("provisional_pickup_qc: CYLINDER_AXIS_NOT_CORONAL")
    if "PARALLEL_TO_OCCLUSAL_NORMAL" in msg:
        return ProvisionalPickupStepError("provisional_pickup_qc: LABIAL_PARALLEL_TO_OCCLUSAL_NORMAL")
    if "MUST_BE_REVIEW_GRAPH_OR_NONE" in msg:
        return ProvisionalPickupStepError("review_graph: MUST_BE_REVIEW_GRAPH_OR_NONE")
    return ProvisionalPickupStepError(f"provisional_pickup_qc: {default_code}")


def _a209_expected_adapter_reasons_from_flags(
    *,
    occlusal_frame_measured: bool,
    seat_geometry_measured: bool,
    labial_dirs_measured: bool,
    trimmed_heights_measured: bool,
    retention_grooves_measured: bool,
    opposing_plane_measured: bool,
    flange_width_measured: bool,
    base_offsets_measured: bool,
) -> Tuple[str, ...]:
    reasons: List[str] = []
    if not occlusal_frame_measured:
        reasons.append(_a209_REASON_OCCLUSAL_FRAME)
    if not seat_geometry_measured:
        reasons.append(_a209_REASON_SEAT_GEOMETRY)
    if not labial_dirs_measured:
        reasons.append(_a209_REASON_LABIAL_ARCH)
    if not trimmed_heights_measured:
        reasons.append(_a209_REASON_TRIMMED_HEIGHT)
    if not retention_grooves_measured:
        reasons.append(_a209_REASON_RETENTION_GROOVES)
    if not opposing_plane_measured:
        reasons.append(_a209_REASON_OPPOSING_PLANE)
    if not flange_width_measured:
        reasons.append(_a209_REASON_FLANGE_WIDTH)
    if not base_offsets_measured:
        reasons.append(_a209_REASON_MIDLINE_OFFSET)
    return tuple(reasons)


def evaluate_multi_implant_provisional_pickup_qc(
    sites: Sequence[Any],
    *,
    site_cylinder_base_lift_mm: Optional[Union[_a209_Mapping[Any, float], Sequence[float]]] = None,
    site_cylinder_axes_lps: Optional[Union[_a209_Mapping[Any, Sequence[float]], Sequence[Sequence[float]]]] = None,
    measured_trimmed_heights_mm: Optional[Union[_a209_Mapping[Any, float], Sequence[float]]] = None,
    measured_retention_grooves: Optional[Union[_a209_Mapping[Any, int], Sequence[int]]] = None,
    measured_opposing_plane_offset_mm: Optional[float] = None,
    measured_opposing_plane_point_lps: Optional[Sequence[float]] = None,
    measured_provisional_buccolingual_half_width_mm: Optional[float] = None,
    measured_base_buccolingual_offsets_mm: Optional[Union[_a209_Mapping[Any, float], Sequence[float]]] = None,
    cylinder_outer_radius_mm: Optional[float] = None,
    labial_emergence_margin_deg: Optional[float] = None,
    occlusal_up_normal_lps: Optional[Sequence[float]] = None,
    site_labial_dirs_lps: Optional[Union[_a209_Mapping[Any, Sequence[float]], Sequence[Sequence[float]]]] = None,
    preset_path: Optional[Union[_a209_Path, str, _a209_os.PathLike]] = None,
    case_tag: str = "step7_provisional_pickup_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-stdlib chairside adapter for V2-163 immediate All-on-X provisional pick-up cylinder QC.

    - Preserves ``CBCT_LPS`` mm coordinates, negates ``pose.axis_lps`` (platform -> apex) to coronal
      emergence, applies optional MUA ``site_cylinder_base_lift_mm`` and ``site_cylinder_axes_lps``,
      and resolves positional per-site sequences BEFORE canonical Right-to-Left FDI sorting.
    - Rule 5 clinical honesty: PASS is reached ONLY when ALL explicit seat geometry, occlusal frame,
      labial directions, and chairside measurements are supplied. Any omitted geometry or measurement
      records closed ``adapter_reasons`` and downgrades an upstream engine ``"PASS"`` to ``"UNKNOWN"``
      while preserving upstream ``"FAIL"`` (with unmeasured disclosures kept in ``adapter_reasons``).
    - Never mutates ``review_graph`` and fails closed with static zero-echo errors.
    """
    clean_case_tag = _a209_clean_id_strict(case_tag, "case_tag", "case_tag: INVALID_CASE_TAG")

    if review_graph is not None and type(review_graph) is not _ReviewGraphCls:
        raise ProvisionalPickupStepError("review_graph: MUST_BE_REVIEW_GRAPH_OR_NONE")

    if measured_opposing_plane_offset_mm is not None and measured_opposing_plane_point_lps is not None:
        raise ProvisionalPickupStepError("provisional_pickup_qc: AMBIGUOUS_OPPOSING_PLANE_SPEC")

    preset = load_provisional_pickup_qc_preset(preset_path)

    if cylinder_outer_radius_mm is None:
        eff_radius = preset.cylinder_outer_radius_mm
    else:
        eff_radius = _a209_coerce_float(cylinder_outer_radius_mm, "cylinder_outer_radius_mm")
        if eff_radius <= 0.0 or eff_radius > _a209_MAX_CYLINDER_RADIUS_MM:
            raise ProvisionalPickupStepError("cylinder_outer_radius_mm: OUT_OF_RANGE")

    if labial_emergence_margin_deg is None:
        eff_labial_margin_deg = preset.labial_emergence_margin_deg
    else:
        eff_labial_margin_deg = _a209_coerce_float(labial_emergence_margin_deg, "labial_emergence_margin_deg")
        if eff_labial_margin_deg < 0.0 or eff_labial_margin_deg >= 90.0:
            raise ProvisionalPickupStepError("labial_emergence_margin_deg: OUT_OF_RANGE")

    if measured_provisional_buccolingual_half_width_mm is None:
        flange_width_measured = False
        eff_half_width = preset.assumed_provisional_buccolingual_half_width_mm
    else:
        flange_width_measured = True
        eff_half_width = _a209_coerce_float(
            measured_provisional_buccolingual_half_width_mm,
            "measured_provisional_buccolingual_half_width_mm",
        )
        if eff_half_width <= 0.0 or eff_half_width > _MAX_LENGTH_MM:
            raise ProvisionalPickupStepError("measured_provisional_buccolingual_half_width_mm: OUT_OF_RANGE")

    # Bounded sites extraction (reject non-sequences; enforce 1 <= n <= 16).
    if (
        sites is None
        or isinstance(sites, (bool, str, bytes, bytearray, _a209_Mapping, set, frozenset))
        or not isinstance(sites, _a209_Iterable)
    ):
        raise ProvisionalPickupStepError("sites: EXPECTED_ORDERED_SEQUENCE")

    raw_items: List[Any] = []
    for item in sites:
        if len(raw_items) >= _a209_MAX_ADAPTER_SITES:
            raise ProvisionalPickupStepError("provisional_pickup_qc: TOO_MANY_SITES")
        raw_items.append(item)
    if len(raw_items) < _a209_MIN_ADAPTER_SITES:
        raise ProvisionalPickupStepError("provisional_pickup_qc: AT_LEAST_1_SITE_REQUIRED")

    parsed_sites: List[Dict[str, Any]] = []
    seen_site_keys: Set[str] = set()
    seen_arches: Set[str] = set()
    has_fdi = False
    has_custom = False

    for item in raw_items:
        raw_id, pose = _a209_extract_site_entry(item)
        if type(raw_id) is int:
            has_fdi = True
            if raw_id in _a209_MANDIBLE_FDI_ORDER:
                arch = "mandible"
                order_key = _a209_MANDIBLE_FDI_ORDER[raw_id]
            elif raw_id in _a209_MAXILLA_FDI_ORDER:
                arch = "maxilla"
                order_key = _a209_MAXILLA_FDI_ORDER[raw_id]
            else:
                raise ProvisionalPickupStepError("sites: INVALID_PERMANENT_FDI")
            seen_arches.add(arch)
            site_id = f"FDI-{raw_id}"
            fdi_val: Optional[int] = raw_id
        elif type(raw_id) is str:
            has_custom = True
            site_id = _a209_clean_id_strict(raw_id, "site_id", "sites: INVALID_SITE_ID")
            order_key = len(parsed_sites)
            fdi_val = None
        else:
            raise ProvisionalPickupStepError("sites: INVALID_SITE_ID")

        if has_fdi and has_custom:
            raise ProvisionalPickupStepError("sites: MIXED_FDI_AND_CUSTOM_IDS")
        if len(seen_arches) > 1:
            raise ProvisionalPickupStepError("sites: MIXED_ARCH_FDI_REJECTED")

        dk = _a209_CANONICAL_KEY_FN(site_id)
        if dk in seen_site_keys:
            raise ProvisionalPickupStepError("sites: DUPLICATE_SITE_ID")
        seen_site_keys.add(dk)

        plat = _a209_coerce_vec3(getattr(pose, "platform_lps", None), "pose.platform_lps", max_abs=_MAX_COORD_MM)
        axis_raw = _a209_coerce_vec3(getattr(pose, "axis_lps", None), "pose.axis_lps", max_abs=None)
        axis_unit = _a209_normalize_dir(axis_raw, "pose.axis_lps")
        # EditPose / ImplantPlan axis_lps points platform -> apex; negate to apical -> coronal.
        u_coronal = (
            _a209_clean_zero(-axis_unit[0]),
            _a209_clean_zero(-axis_unit[1]),
            _a209_clean_zero(-axis_unit[2]),
        )
        parsed_sites.append(
            {
                "fdi": fdi_val,
                "site_id": site_id,
                "order_key": order_key,
                "platform_lps": plat,
                "u_coronal": u_coronal,
            }
        )

    # Reject coincident implant platforms (dist <= 1e-6 mm).
    n_sites = len(parsed_sites)
    for i in range(n_sites):
        pi = parsed_sites[i]["platform_lps"]
        for j in range(i + 1, n_sites):
            pj = parsed_sites[j]["platform_lps"]
            diff = _a209_SUB3_FN(pi, pj)
            if _a209_scaled_norm3(diff[0], diff[1], diff[2]) <= _a209_MIN_PLATFORM_DIST_MM:
                raise ProvisionalPickupStepError("provisional_pickup_qc: COINCIDENT_PLATFORMS")

    # Resolve ALL per-site overrides BEFORE FDI sorting so positional sequences match caller order.
    if site_cylinder_base_lift_mm is None:
        base_lifts = [0.0] * n_sites
    else:
        def _coerce_lift(v: Any) -> float:
            fv = _a209_coerce_float(v, "site_cylinder_base_lift_mm")
            if fv < 0.0 or fv > _a209_MAX_BASE_LIFT_MM:
                raise ProvisionalPickupStepError("site_cylinder_base_lift_mm: OUT_OF_RANGE")
            return fv

        base_lifts = _a209_resolve_per_site_values(
            site_cylinder_base_lift_mm, parsed_sites, "site_cylinder_base_lift_mm", _coerce_lift
        )

    if site_cylinder_axes_lps is None:
        cyl_axes = [rec["u_coronal"] for rec in parsed_sites]
    else:
        def _coerce_cyl_axis(v: Any) -> Tuple[float, float, float]:
            vec = _a209_coerce_vec3(v, "site_cylinder_axes_lps", max_abs=None)
            return _a209_normalize_dir(vec, "site_cylinder_axes_lps")

        cyl_axes = _a209_resolve_per_site_values(
            site_cylinder_axes_lps, parsed_sites, "site_cylinder_axes_lps", _coerce_cyl_axis
        )

    seat_geometry_measured = (
        site_cylinder_base_lift_mm is not None and site_cylinder_axes_lps is not None
    )

    if measured_trimmed_heights_mm is None:
        trimmed_heights_measured = False
        trimmed_heights = [preset.assumed_trimmed_height_mm] * n_sites
    else:
        trimmed_heights_measured = True

        def _coerce_height(v: Any) -> float:
            fv = _a209_coerce_float(v, "measured_trimmed_heights_mm")
            if fv <= 0.0 or fv > _MAX_LENGTH_MM:
                raise ProvisionalPickupStepError("measured_trimmed_heights_mm: OUT_OF_RANGE")
            return fv

        trimmed_heights = _a209_resolve_per_site_values(
            measured_trimmed_heights_mm, parsed_sites, "measured_trimmed_heights_mm", _coerce_height
        )

    if measured_retention_grooves is None:
        retention_grooves_measured = False
        grooves_list = [preset.assumed_retention_groove_count] * n_sites
    else:
        retention_grooves_measured = True
        grooves_list = _a209_resolve_per_site_values(
            measured_retention_grooves, parsed_sites, "measured_retention_grooves", _a209_coerce_grooves_int
        )

    if measured_base_buccolingual_offsets_mm is None:
        base_offsets_measured = False
        base_offsets = [preset.assumed_base_buccolingual_offset_mm] * n_sites
    else:
        base_offsets_measured = True

        def _coerce_base_off(v: Any) -> float:
            fv = _a209_coerce_float(v, "measured_base_buccolingual_offsets_mm")
            if fv < 0.0 or fv > _MAX_LENGTH_MM:
                raise ProvisionalPickupStepError("measured_base_buccolingual_offsets_mm: OUT_OF_RANGE")
            return fv

        base_offsets = _a209_resolve_per_site_values(
            measured_base_buccolingual_offsets_mm,
            parsed_sites,
            "measured_base_buccolingual_offsets_mm",
            _coerce_base_off,
        )

    explicit_labial_dirs: Optional[List[Tuple[float, float, float]]] = None
    if site_labial_dirs_lps is not None:
        labial_dirs_measured = True

        def _coerce_labial(v: Any) -> Tuple[float, float, float]:
            vec = _a209_coerce_vec3(v, "site_labial_dirs_lps", max_abs=None)
            return _a209_normalize_dir(vec, "site_labial_dirs_lps")

        explicit_labial_dirs = _a209_resolve_per_site_values(
            site_labial_dirs_lps, parsed_sites, "site_labial_dirs_lps", _coerce_labial
        )
    else:
        labial_dirs_measured = False

    for idx, rec in enumerate(parsed_sites):
        lift = base_lifts[idx]
        plat = rec["platform_lps"]
        u_cor = rec["u_coronal"]
        base_center = (
            _a209_clean_zero(plat[0] + lift * u_cor[0]),
            _a209_clean_zero(plat[1] + lift * u_cor[1]),
            _a209_clean_zero(plat[2] + lift * u_cor[2]),
        )
        if (
            not all(_a209_ISFINITE(c) for c in base_center)
            or max(abs(base_center[0]), abs(base_center[1]), abs(base_center[2])) > _MAX_COORD_MM
        ):
            raise ProvisionalPickupStepError("provisional_pickup_qc: BASE_CENTER_OUT_OF_RANGE")
        rec["base_center_lps"] = base_center
        rec["axis_apical_to_coronal_lps"] = cyl_axes[idx]
        rec["trimmed_height_mm"] = trimmed_heights[idx]
        rec["retention_groove_count"] = grooves_list[idx]
        rec["base_buccolingual_offset_mm"] = base_offsets[idx]
        if explicit_labial_dirs is not None:
            rec["labial_dir_lps"] = explicit_labial_dirs[idx]

    if has_fdi:
        ordered_sites = sorted(parsed_sites, key=lambda r: r["order_key"])
        ordering_mode = "canonical_fdi_arch"
        arch_label = next(iter(seen_arches))
    else:
        ordered_sites = parsed_sites
        ordering_mode = "caller_sequence"
        arch_label = "custom"

    # Occlusal normal: explicit or FDI CBCT_LPS default (custom IDs must supply explicitly).
    if occlusal_up_normal_lps is not None:
        occlusal_frame_measured = True
        occ_raw = _a209_coerce_vec3(occlusal_up_normal_lps, "occlusal_up_normal_lps", max_abs=None)
        u_occ = _a209_normalize_dir(occ_raw, "occlusal_up_normal_lps")
    else:
        if not has_fdi:
            raise ProvisionalPickupStepError("provisional_pickup_qc: MISSING_OCCLUSAL_NORMAL")
        occlusal_frame_measured = False
        u_occ = (0.0, 0.0, 1.0) if arch_label == "mandible" else (0.0, 0.0, -1.0)

    # Labial direction: explicit or Right-to-Left FDI chord tangent (requires FDI & >= 2 sites).
    if not labial_dirs_measured:
        if not has_fdi or n_sites < 2:
            raise ProvisionalPickupStepError("provisional_pickup_qc: MISSING_LABIAL_DIRECTION")
        est_labials = _a209_estimate_arch_labial_dirs(ordered_sites, u_occ, arch_label)
        for rec, u_lab in zip(ordered_sites, est_labials):
            rec["labial_dir_lps"] = u_lab

    # Opposing occlusal plane point (Opus 209-4: scalar offset uses mean_seat INCLUDING base lift!).
    mean_seat = (
        _a209_clean_zero(_a209_FSUM(rec["base_center_lps"][0] for rec in ordered_sites) / float(n_sites)),
        _a209_clean_zero(_a209_FSUM(rec["base_center_lps"][1] for rec in ordered_sites) / float(n_sites)),
        _a209_clean_zero(_a209_FSUM(rec["base_center_lps"][2] for rec in ordered_sites) / float(n_sites)),
    )
    if measured_opposing_plane_point_lps is not None:
        opposing_plane_measured = True
        opp_plane_pt = _a209_coerce_vec3(
            measured_opposing_plane_point_lps,
            "measured_opposing_plane_point_lps",
            max_abs=_MAX_COORD_MM,
        )
    else:
        if measured_opposing_plane_offset_mm is not None:
            opposing_plane_measured = True
            eff_opp_off = _a209_coerce_float(
                measured_opposing_plane_offset_mm, "measured_opposing_plane_offset_mm"
            )
            if eff_opp_off < 0.0 or eff_opp_off > _MAX_LENGTH_MM:
                raise ProvisionalPickupStepError("measured_opposing_plane_offset_mm: OUT_OF_RANGE")
        else:
            opposing_plane_measured = False
            eff_opp_off = preset.assumed_opposing_plane_offset_mm
        opp_plane_pt = (
            _a209_clean_zero(mean_seat[0] + eff_opp_off * u_occ[0]),
            _a209_clean_zero(mean_seat[1] + eff_opp_off * u_occ[1]),
            _a209_clean_zero(mean_seat[2] + eff_opp_off * u_occ[2]),
        )
        if (
            not all(_a209_ISFINITE(c) for c in opp_plane_pt)
            or max(abs(opp_plane_pt[0]), abs(opp_plane_pt[1]), abs(opp_plane_pt[2])) > _MAX_COORD_MM
        ):
            raise ProvisionalPickupStepError("provisional_pickup_qc: OPPOSING_PLANE_OUT_OF_RANGE")

    # Build immutable engine specs, evaluate, and run read-only diagnostics with X-4 / 209-3 wrapping.
    ordered_cylinders: List[_PickupCylinderSpecCls] = []
    try:
        for rec in ordered_sites:
            ordered_cylinders.append(
                _PickupCylinderSpecCls(
                    site_id=rec["site_id"],
                    base_center_lps=rec["base_center_lps"],
                    axis_apical_to_coronal_lps=rec["axis_apical_to_coronal_lps"],
                    outer_radius_mm=eff_radius,
                    trimmed_height_mm=rec["trimmed_height_mm"],
                    retention_groove_count=rec["retention_groove_count"],
                    labial_dir_lps=rec["labial_dir_lps"],
                    base_buccolingual_offset_mm=rec["base_buccolingual_offset_mm"],
                )
            )
        envelope = _EnvelopeSpecCls(
            opposing_plane_point_lps=opp_plane_pt,
            occlusal_up_normal_lps=u_occ,
            provisional_buccolingual_half_width_mm=eff_half_width,
            labial_emergence_margin_deg=eff_labial_margin_deg,
        )
    except (_a209_QCErrorCls, ProvisionalPickupStepError, _PHI_GUARD_ERROR, ValueError, TypeError) as exc:
        raise _a209_map_engine_error(exc, "INVALID_SPEC") from None

    try:
        qc = _a209_EVAL_PICKUP_QC(
            tuple(ordered_cylinders),
            envelope=envelope,
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except (_a209_QCErrorCls, ProvisionalPickupStepError, _PHI_GUARD_ERROR, ValueError, TypeError) as exc:
        raise _a209_map_engine_error(exc, "EVALUATION_FAILED") from None

    try:
        diag = _a209_DIAGNOSTICS_FN(qc, case_tag=clean_case_tag, review_graph=review_graph)
    except (_a209_QCErrorCls, ProvisionalPickupStepError, _PHI_GUARD_ERROR, ValueError, TypeError) as exc:
        raise _a209_map_engine_error(exc, "DIAGNOSTICS_FAILED") from None

    adapter_reasons = _a209_expected_adapter_reasons_from_flags(
        occlusal_frame_measured=occlusal_frame_measured,
        seat_geometry_measured=seat_geometry_measured,
        labial_dirs_measured=labial_dirs_measured,
        trimmed_heights_measured=trimmed_heights_measured,
        retention_grooves_measured=retention_grooves_measured,
        opposing_plane_measured=opposing_plane_measured,
        flange_width_measured=flange_width_measured,
        base_offsets_measured=base_offsets_measured,
    )

    if diag["status"] == "FAIL":
        effective_status = "FAIL"
        effective_passed = False
        effective_failure_reasons = tuple(diag["blocking_reasons"])
    elif len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
        effective_passed = False
        effective_failure_reasons = adapter_reasons
    else:
        effective_status = "PASS"
        effective_passed = True
        effective_failure_reasons = ()

    return {
        "qc": qc,
        "diagnostics": diag,
        "status": effective_status,
        "passed": effective_passed,
        "failure_reasons": effective_failure_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "arch": arch_label,
        "ordering_mode": ordering_mode,
        "ordered_site_ids": tuple(c.site_id for c in ordered_cylinders),
        "occlusal_frame_measured": occlusal_frame_measured,
        "seat_geometry_measured": seat_geometry_measured,
        "labial_dirs_measured": labial_dirs_measured,
        "trimmed_heights_measured": trimmed_heights_measured,
        "retention_grooves_measured": retention_grooves_measured,
        "opposing_plane_measured": opposing_plane_measured,
        "flange_width_measured": flange_width_measured,
        "base_offsets_measured": base_offsets_measured,
        "cylinder_outer_radius_mm": eff_radius,
        "labial_emergence_margin_deg": eff_labial_margin_deg,
        "provisional_buccolingual_half_width_mm": eff_half_width,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_provisional_pickup_qc_status(
    bundle: Optional[_a209_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for All-on-X provisional pick-up cylinder QC.

    - Zero forward/back slashes, zero micro symbols, and zero PHI/F06 tokens (every output line
      independently validated via module-bound ``_VALIDATE_CLEAN_ID(..., allow_dicom_geometry_keys=False)``).
    - Independently re-verifies Rule 5 downgrade consistency against ``diagnostics`` and measurement flags.
    - Discloses unmeasured assumptions on line 3 even when ``status == "FAIL"`` (``FAIL tính trên giá trị giả định``)
      and discloses unmeasured MUA seat geometry (``ống pick-up đặt trên tâm bệ implant, chưa cộng chiều cao trụ MUA``).
    - Fails closed to static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` on any error or tampered bundle.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a209_Mapping):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    ordering_mode = bundle.get("ordering_mode")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    cyl_rad = bundle.get("cylinder_outer_radius_mm")
    half_w = bundle.get("provisional_buccolingual_half_width_mm")

    occlusal_frame_measured = bundle.get("occlusal_frame_measured")
    seat_geometry_measured = bundle.get("seat_geometry_measured")
    labial_dirs_measured = bundle.get("labial_dirs_measured")
    trimmed_heights_measured = bundle.get("trimmed_heights_measured")
    retention_grooves_measured = bundle.get("retention_grooves_measured")
    opposing_plane_measured = bundle.get("opposing_plane_measured")
    flange_width_measured = bundle.get("flange_width_measured")
    base_offsets_measured = bundle.get("base_offsets_measured")

    flags_tuple = (
        occlusal_frame_measured,
        seat_geometry_measured,
        labial_dirs_measured,
        trimmed_heights_measured,
        retention_grooves_measured,
        opposing_plane_measured,
        flange_width_measured,
        base_offsets_measured,
    )
    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _a209_ALLOWED_PRESET_SOURCES
        or type(ordering_mode) is not str
        or ordering_mode not in _a209_ALLOWED_ORDERING_MODES
        or type(bundle_status) is not str
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
        or any(type(flag) is not bool for flag in flags_tuple)
        or type(cyl_rad) is not float
        or not _a209_ISFINITE(cyl_rad)
        or cyl_rad <= 0.0
        or cyl_rad > _a209_MAX_CYLINDER_RADIUS_MM
        or type(half_w) is not float
        or not _a209_ISFINITE(half_w)
        or half_w <= 0.0
        or half_w > _MAX_LENGTH_MM
    ):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    try:
        _a209_validate_preset_disclaimer(disclaimer_vi)
    except ProvisionalPickupStepError:
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    diag_status = diag.get("status")
    diag_overall = diag.get("overall_status")
    diag_passed = diag.get("passed")
    diag_cases = diag.get("cases")
    diag_reasons = diag.get("blocking_reasons")

    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or diag_overall != diag_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or not isinstance(diag_cases, list)
        or len(diag_cases) != 1
        or type(diag_cases[0]) is not dict
        or not isinstance(diag_reasons, (list, tuple))
        or any(type(r) is not str or r not in _ALLOWED_FAILURE_REASONS for r in diag_reasons)
    ):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    if (diag_status == "PASS" and len(diag_reasons) != 0) or (diag_status == "FAIL" and len(diag_reasons) == 0):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    case0 = diag_cases[0]
    case0_reasons = case0.get("failure_reasons")
    if (
        case0.get("status") != diag_status
        or case0.get("passed") is not diag_passed
        or not isinstance(case0_reasons, (list, tuple))
        or tuple(case0_reasons) != tuple(diag_reasons)
    ):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    if any(type(r) is not str or r not in _a209_ALLOWED_ADAPTER_REASON_SET for r in bundle_adapter_reasons):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    expected_adapter_reasons = _a209_expected_adapter_reasons_from_flags(
        occlusal_frame_measured=occlusal_frame_measured,
        seat_geometry_measured=seat_geometry_measured,
        labial_dirs_measured=labial_dirs_measured,
        trimmed_heights_measured=trimmed_heights_measured,
        retention_grooves_measured=retention_grooves_measured,
        opposing_plane_measured=opposing_plane_measured,
        flange_width_measured=flange_width_measured,
        base_offsets_measured=base_offsets_measured,
    )

    if diag_status == "FAIL":
        expected_status = "FAIL"
        expected_passed = False
        expected_reasons = tuple(diag_reasons)
    elif len(expected_adapter_reasons) > 0:
        expected_status = "UNKNOWN"
        expected_passed = False
        expected_reasons = expected_adapter_reasons
    else:
        expected_status = "PASS"
        expected_passed = True
        expected_reasons = ()

    if (
        bundle_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
        or tuple(bundle_reasons) != expected_reasons
    ):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    min_h = diag.get("min_trimmed_height_mm_overall")
    min_g = diag.get("min_retention_grooves_overall")
    min_opp = diag.get("min_opposing_clearance_mm_overall")
    min_wall = diag.get("min_acrylic_wall_mm_overall")
    min_inter = diag.get("min_inter_cylinder_clearance_mm_overall")
    min_lab_deg = diag.get("min_labial_emergence_angle_deg_overall")

    if (
        type(min_h) is not float
        or not _a209_ISFINITE(min_h)
        or min_h <= 0.0
        or type(min_g) is not int
        or min_g < 0
        or min_g > _MAX_GROOVES
        or type(min_opp) is not float
        or not _a209_ISFINITE(min_opp)
        or type(min_wall) is not float
        or not _a209_ISFINITE(min_wall)
        or type(min_lab_deg) is not float
        or not _a209_ISFINITE(min_lab_deg)
    ):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    if min_inter is not None and (type(min_inter) is not float or not _a209_ISFINITE(min_inter)):
        return _a209_UNKNOWN_PICKUP_QC_STATUS

    adapter_reasons_joined = ", ".join(expected_adapter_reasons)
    status_badge = (
        f"UNKNOWN ({adapter_reasons_joined})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"QC ống pick-up hàm tạm (All-on-X): {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    inter_phrase = "không áp dụng (1 trụ)" if min_inter is None else f"{min_inter:.2f} mm"
    reasons_joined = ", ".join(expected_reasons)
    reasons_suffix = f" · Lý do: {reasons_joined}" if expected_reasons else ""
    line2 = (
        f"Cao ống nhỏ nhất: {min_h:.2f} mm ({min_g} rãnh lưu) · "
        f"Khoảng mặt nhai đối diện: {min_opp:.2f} mm · "
        f"Vách nhựa hàm tạm: {min_wall:.2f} mm · "
        f"Khoảng liên ống: {inter_phrase} · "
        f"Góc thoát mặt ngoài nhỏ nhất: {min_lab_deg:.1f} độ{reasons_suffix}"
    )

    disclosures: List[str] = []
    if not occlusal_frame_measured:
        disclosures.append("mặt phẳng nhai giả định theo trục CBCT")
    if not seat_geometry_measured:
        disclosures.append("ống pick-up đặt trên tâm bệ implant, chưa cộng chiều cao trụ MUA")
    if not labial_dirs_measured:
        disclosures.append("trục mặt ngoài ước lượng theo dây cung hàm")
    if not trimmed_heights_measured:
        disclosures.append("chiều cao cắt ống chưa đo tại ghế")
    if not retention_grooves_measured:
        disclosures.append("số rãnh lưu chưa kiểm đếm tại ghế")
    if not opposing_plane_measured:
        disclosures.append("mặt phẳng nhai đối diện chưa đo tại ghế")
    if not flange_width_measured:
        disclosures.append("bề rộng nền hàm tạm chưa đo tại ghế")
    if not base_offsets_measured:
        disclosures.append("độ lệch tâm ngoài-trong chưa đo tại ghế")
    if ordering_mode == "caller_sequence":
        disclosures.append("vị trí theo trình tự đầu vào tùy chỉnh")

    if len(expected_adapter_reasons) > 0:
        disc_joined = "; ".join(disclosures)
        if expected_status == "FAIL":
            line3 = (
                f"FAIL tính trên giá trị giả định ({adapter_reasons_joined}); "
                f"giả định chưa đo tại ghế: {disc_joined} — cần bác sĩ xác nhận."
            )
        else:
            line3 = f"Giả định chưa đo tại ghế: {disc_joined} — cần bác sĩ xác nhận."
    else:
        order_suffix = (
            ", vị trí theo trình tự đầu vào tùy chỉnh"
            if ordering_mode == "caller_sequence"
            else ""
        )
        line3 = (
            f"Thông số đo đầy đủ (bán kính ống {cyl_rad:.2f} mm, "
            f"nửa bề rộng hàm tạm {half_w:.2f} mm{order_suffix}) — cần bác sĩ xác nhận."
        )

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a209_UNKNOWN_PICKUP_QC_STATUS
        try:
            _VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a209_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _PHI_GUARD_ERROR:
            return _a209_UNKNOWN_PICKUP_QC_STATUS

    return "\n".join(lines)
