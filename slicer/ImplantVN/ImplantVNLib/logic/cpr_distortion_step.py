"""V2-157 (BSP-M3-07): Chairside 3D Slicer pure-Python logic wrapper for Panoramic /
Cross-Sectional CPR Arch-Curve Curvature Caustic Fold-Over & Oblique Ridge-Width
Projection Distortion QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``.
- NEVER mutates ``review_graph`` and enforces exact ``type(k) is str`` on both
  ``ReviewGraph.__dict__`` and ``Artifact.__dict__``.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` (0 duplicated
  regexes, 0 ``re`` imports, module-load bound).
- ``slice_thickness_mm`` is validated and emitted transparently as informational
  reconstruction metadata (``slice_thickness_role="informational_metadata"``; not
  gated by any hardcoded clinical threshold).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import fractions as _fractions_mod
from fractions import Fraction
import json
import math
import sys
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import ivn.cpr_distortion_qc as _cpr_mod
import ivn.phi_f06_guard as _phi_guard_mod
import ivn.review as _review_mod
from ivn.cpr_distortion_qc import (
    CPR_DISTORTION_FAILURE_REASONS,
    CPR_DISTORTION_FAILURE_REASON_SET,
    CprArchCurveSpec,
    CprDistortionQC,
    CprDistortionQCError,
    CprDistortionThresholds,
    CprSliceSiteCheckSpec,
    CprSliceSiteResult,
    evaluate_cpr_distortion_qc,
)
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED,
    Artifact,
    ReviewGraph,
    _AuditLogList as _ORIG_AUDIT_LOG_LIST,
)

__all__ = [
    "CprDistortionStepError",
    "cpr_distortion_diagnostics",
]

# Module-load bindings so post-import monkeypatching cannot weaken checks or math.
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
_ORIG_JSON_DUMPS = json.dumps
_ORIG_UNICODE_NORMALIZE = unicodedata.normalize
_ORIG_FRACTION = Fraction
_ORIG_MATH_ISFINITE = math.isfinite
_ORIG_MATH_HYPOT = math.hypot
_ORIG_MATH_ATAN2 = math.atan2
_ORIG_MATH_DEGREES = math.degrees
_ORIG_MATH_COS = math.cos
_ORIG_MATH_PI = float(math.pi)

_ORIG_REVIEW_GRAPH = ReviewGraph
_ORIG_REVIEW_GRAPH_LOG_PROP = ReviewGraph.__dict__.get("log")
_ORIG_REVIEW_GRAPH_KEYS: FrozenSet[str] = frozenset(ReviewGraph().__dict__.keys())
_ORIG_REVIEW_GRAPH_LEGACY_KEYS: FrozenSet[str] = frozenset({"a", "log"})
_ORIG_ARTIFACT = Artifact
_ORIG_REVIEW_ALLOWED_OBJ = _REVIEW_ALLOWED
_ORIG_REVIEW_ALLOWED_STATES: FrozenSet[str] = frozenset(_REVIEW_ALLOWED.keys())
_ORIG_CURVE_SPEC = CprArchCurveSpec
_ORIG_SITE_SPEC = CprSliceSiteCheckSpec
_ORIG_THRESHOLDS = CprDistortionThresholds
_ORIG_SITE_RESULT = CprSliceSiteResult
_ORIG_QC_CLASS = CprDistortionQC
_ORIG_QC_VALIDATE = CprDistortionQC.validate
_ORIG_EVALUATE_QC = evaluate_cpr_distortion_qc
_ORIG_QC_ASSERT_INTEGRITY = getattr(_cpr_mod, "_assert_qc_module_integrity")
_ORIG_QC_BTOL = getattr(_cpr_mod, "_btol")
_ORIG_QC_FMATCH = getattr(_cpr_mod, "_fmatch")
_ORIG_COMPUTE_CPR_METRICS = getattr(_cpr_mod, "_compute_cpr_metrics")
_ORIG_SAFE_UNIT3 = getattr(_cpr_mod, "_safe_unit3")
_ORIG_ORTHONORMAL_BASIS = getattr(_cpr_mod, "_orthonormal_occlusal_basis")
_ORIG_VALIDATE_CURVE_GEOM = getattr(_cpr_mod, "_validate_curve_geometry_inputs")
_ORIG_SEGMENTS_INTERSECT = getattr(_cpr_mod, "_segments_intersect_2d")
_ORIG_SEGMENTS_INTERSECT_EXACT = getattr(_cpr_mod, "_segments_intersect_2d_exact")
_ORIG_POINT_TO_SUBSEG_DIST = getattr(_cpr_mod, "_point_to_subseg_dist_2d")
_ORIG_NONLOCAL_SLAB_FOLDOVER = getattr(_cpr_mod, "_nonlocal_slab_foldover")
_ORIG_GUARD_ID = getattr(_cpr_mod, "_guard_id")
_ORIG_NORM_ID_KEY = getattr(_cpr_mod, "_norm_id_key")

_ALLOWED_REASONS_ORDER: Tuple[str, ...] = tuple(CPR_DISTORTION_FAILURE_REASONS)
_ALLOWED_REASONS_SET: FrozenSet[str] = frozenset(CPR_DISTORTION_FAILURE_REASON_SET)

_CURVE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprArchCurveSpec))
_SITE_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprSliceSiteCheckSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprDistortionThresholds))
_SITE_RESULT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprSliceSiteResult))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(CprDistortionQC))
_ARTIFACT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(Artifact))

_MAX_BATCH_SIZE = 64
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
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-11


class CprDistortionStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside CPR distortion diagnostics."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _btol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _norm_id_key(identifier: str) -> str:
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
        raise CprDistortionStepError(str(exc)) from None
    if cleaned in _ORIG_DICOM_GEOMETRY_ALLOWLIST:
        raise CprDistortionStepError(f"{field_name}: PHI_MARKER_DETECTED")
    return cleaned


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not _ORIG_MATH_ISFINITE(value):
        raise CprDistortionStepError(f"{label}: INVALID_FLOAT")
    return value


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise CprDistortionStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise CprDistortionStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise CprDistortionStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]"),
        _req_float(value[1], f"{label}[1]"),
        _req_float(value[2], f"{label}[2]"),
    )


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not _ORIG_MATH_ISFINITE(scale) or scale == 0.0:
        raise CprDistortionStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = _ORIG_MATH_HYPOT(sx, sy, sz)
    if not _ORIG_MATH_ISFINITE(norm) or norm == 0.0:
        raise CprDistortionStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (_ORIG_MATH_ISFINITE(ux) and _ORIG_MATH_ISFINITE(uy) and _ORIG_MATH_ISFINITE(uz)):
        raise CprDistortionStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _orthonormal_basis(
    u_sup: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    ax, ay, az = abs(u_sup[0]), abs(u_sup[1]), abs(u_sup[2])
    if ax <= ay and ax <= az:
        ref = (1.0, 0.0, 0.0)
    elif ay <= az:
        ref = (0.0, 1.0, 0.0)
    else:
        ref = (0.0, 0.0, 1.0)
    e1 = _ORIG_STEP_SAFE_UNIT3(_cross3(ref, u_sup), "occlusal_basis_e1")
    e2 = _ORIG_STEP_SAFE_UNIT3(_cross3(u_sup, e1), "occlusal_basis_e2")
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
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    l1 = _ORIG_MATH_HYPOT(rx, ry)
    l2 = _ORIG_MATH_HYPOT(sx, sy)
    if (
        not (_ORIG_MATH_ISFINITE(l1) and _ORIG_MATH_ISFINITE(l2))
        or l1 <= _DEGENERATE_SEG_EPS
        or l2 <= _DEGENERATE_SEG_EPS
    ):
        raise CprDistortionStepError("control_points_lps: DEGENERATE_OCCLUSAL_SEGMENT")

    mx1, my1 = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    mx2, my2 = 0.5 * (c[0] + d[0]), 0.5 * (c[1] + d[1])
    sum_half = 0.5 * (l1 + l2)
    if _ORIG_MATH_HYPOT(mx2 - mx1, my2 - my1) > sum_half + _TIE_REL_EPS * max(1.0, sum_half):
        return False

    min_len = min(l1, l2)
    max_len = max(l1, l2)
    if max_len > _HIGH_ASPECT_RATIO_EXACT * min_len:
        return _ORIG_STEP_SEGMENTS_INTERSECT_EXACT(a, b, c, d)

    u1x, u1y = rx / l1, ry / l1
    u2x, u2y = sx / l2, sy / l2
    denom_unit = u1x * u2y - u1y * u2x
    qx, qy = c[0] - a[0], c[1] - a[1]

    if abs(denom_unit) > _INTERSECT_PARAM_EPS:
        if abs(denom_unit) < _NEAR_PARALLEL_EXACT_EPS:
            return _ORIG_STEP_SEGMENTS_INTERSECT_EXACT(a, b, c, d)
        t = ((qx / l1) * u2y - (qy / l1) * u2x) / denom_unit
        u = ((qx / l2) * u1y - (qy / l2) * u1x) / denom_unit
        return (
            -_INTERSECT_PARAM_EPS <= t <= 1.0 + _INTERSECT_PARAM_EPS
            and -_INTERSECT_PARAM_EPS <= u <= 1.0 + _INTERSECT_PARAM_EPS
        )

    if _ORIG_STEP_SEGMENTS_INTERSECT_EXACT(a, b, c, d):
        return True

    perp = abs(qx * u1y - qy * u1x)
    if perp > _INTERSECT_PARAM_EPS * max(1.0, max_len):
        return False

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
    n_segs = len(seg_lens)
    if n_segs < 2:
        return False
    arc_thresh = _ORIG_MATH_PI * half_w
    slab_diam = 2.0 * half_w
    if not (_ORIG_MATH_ISFINITE(arc_thresh) and _ORIG_MATH_ISFINITE(slab_diam)):
        return False
    limit = slab_diam + _ORIG_STEP_BTOL(slab_diam)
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
                if j >= i + 2 and _ORIG_STEP_SEGMENTS_INTERSECT(a, b, c, d):
                    return True
                d_min = min(
                    _ORIG_STEP_POINT_TO_SUBSEG_DIST(a[0], a[1], c[0], c[1], djx, djy, ujx, ujy, lj, 0.0, 1.0),
                    _ORIG_STEP_POINT_TO_SUBSEG_DIST(b[0], b[1], c[0], c[1], djx, djy, ujx, ujy, lj, 0.0, 1.0),
                    _ORIG_STEP_POINT_TO_SUBSEG_DIST(c[0], c[1], a[0], a[1], dix, diy, uix, uiy, li, 0.0, 1.0),
                    _ORIG_STEP_POINT_TO_SUBSEG_DIST(d[0], d[1], a[0], a[1], dix, diy, uix, uiy, li, 0.0, 1.0),
                )
                if d_min <= limit:
                    return True
                continue

            req_d = arc_thresh - (s_j - s_i)
            v_lo_0 = max(0.0, req_d / lj)
            if v_lo_0 <= 1.0:
                if _ORIG_STEP_POINT_TO_SUBSEG_DIST(a[0], a[1], c[0], c[1], djx, djy, ujx, ujy, lj, v_lo_0, 1.0) <= limit:
                    return True
            v_lo_1 = max(0.0, (req_d + li) / lj)
            if v_lo_1 <= 1.0:
                if _ORIG_STEP_POINT_TO_SUBSEG_DIST(b[0], b[1], c[0], c[1], djx, djy, ujx, ujy, lj, v_lo_1, 1.0) <= limit:
                    return True
            u_hi_0 = min(1.0, -req_d / li)
            if u_hi_0 >= 0.0:
                if _ORIG_STEP_POINT_TO_SUBSEG_DIST(c[0], c[1], a[0], a[1], dix, diy, uix, uiy, li, 0.0, u_hi_0) <= limit:
                    return True
            u_hi_1 = min(1.0, (lj - req_d) / li)
            if u_hi_1 >= 0.0:
                if _ORIG_STEP_POINT_TO_SUBSEG_DIST(d[0], d[1], a[0], a[1], dix, diy, uix, uiy, li, 0.0, u_hi_1) <= limit:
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
                    d_diag = _ORIG_STEP_POINT_TO_SUBSEG_DIST(
                        0.0, 0.0, e0x, e0y, edx, edy, edx / ed_len, edy / ed_len, ed_len, 0.0, 1.0
                    )
                if d_diag <= limit:
                    return True
    return False


def _assert_not_monkeypatched() -> None:
    """Fail closed if any own helper, dependency guard, engine function, or stdlib primitive was patched."""
    self_mod = sys.modules.get(__name__)
    if self_mod is None:
        raise CprDistortionStepError("module: INTEGRITY_CHECK_FAILED")
    live_pi = getattr(math, "pi", None)
    live_allowed = getattr(_review_mod, "ALLOWED", None)
    if (
        getattr(self_mod, "_assert_not_monkeypatched", None) is not _ORIG_STEP_ASSERT_NOT_MONKEYPATCHED
        or getattr(self_mod, "_verify_single_qc", None) is not _ORIG_VERIFY_SINGLE_QC
        or getattr(self_mod, "_independent_recompute", None) is not _ORIG_INDEPENDENT_RECOMPUTE
        or getattr(self_mod, "_inspect_review_graph_readonly", None) is not _ORIG_INSPECT_REVIEW_GRAPH
        or getattr(self_mod, "_clean_zero", None) is not _ORIG_STEP_CLEAN_ZERO
        or getattr(self_mod, "_guard_id", None) is not _ORIG_STEP_GUARD_ID
        or getattr(self_mod, "_norm_id_key", None) is not _ORIG_STEP_NORM_ID_KEY
        or getattr(self_mod, "_btol", None) is not _ORIG_STEP_BTOL
        or getattr(self_mod, "_fmatch", None) is not _ORIG_STEP_FMATCH
        or getattr(self_mod, "_req_float", None) is not _ORIG_STEP_REQ_FLOAT
        or getattr(self_mod, "_req_int", None) is not _ORIG_STEP_REQ_INT
        or getattr(self_mod, "_req_bool", None) is not _ORIG_STEP_REQ_BOOL
        or getattr(self_mod, "_req_vec3", None) is not _ORIG_STEP_REQ_VEC3
        or getattr(self_mod, "_dot3", None) is not _ORIG_STEP_DOT3
        or getattr(self_mod, "_cross3", None) is not _ORIG_STEP_CROSS3
        or getattr(self_mod, "_safe_unit3", None) is not _ORIG_STEP_SAFE_UNIT3
        or getattr(self_mod, "_orthonormal_basis", None) is not _ORIG_STEP_ORTHONORMAL_BASIS
        or getattr(self_mod, "_segments_intersect_2d", None) is not _ORIG_STEP_SEGMENTS_INTERSECT
        or getattr(self_mod, "_segments_intersect_2d_exact", None) is not _ORIG_STEP_SEGMENTS_INTERSECT_EXACT
        or getattr(self_mod, "_point_to_subseg_dist_2d", None) is not _ORIG_STEP_POINT_TO_SUBSEG_DIST
        or getattr(self_mod, "_nonlocal_slab_foldover", None) is not _ORIG_STEP_NONLOCAL_SLAB_FOLDOVER
        or getattr(self_mod, "cpr_distortion_diagnostics", None) is not _ORIG_CPR_DISTORTION_DIAGNOSTICS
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
        or getattr(json, "dumps", None) is not _ORIG_JSON_DUMPS
        or getattr(unicodedata, "normalize", None) is not _ORIG_UNICODE_NORMALIZE
        or getattr(_fractions_mod, "Fraction", None) is not _ORIG_FRACTION
        or getattr(math, "isfinite", None) is not _ORIG_MATH_ISFINITE
        or getattr(math, "hypot", None) is not _ORIG_MATH_HYPOT
        or getattr(math, "atan2", None) is not _ORIG_MATH_ATAN2
        or getattr(math, "degrees", None) is not _ORIG_MATH_DEGREES
        or getattr(math, "cos", None) is not _ORIG_MATH_COS
        or type(live_pi) is not float
        or live_pi != _ORIG_MATH_PI
        or getattr(_review_mod, "ReviewGraph", None) is not _ORIG_REVIEW_GRAPH
        or getattr(_review_mod, "Artifact", None) is not _ORIG_ARTIFACT
        or live_allowed is not _ORIG_REVIEW_ALLOWED_OBJ
        or type(live_allowed) is not dict
        or frozenset(live_allowed.keys()) != _ORIG_REVIEW_ALLOWED_STATES
        or getattr(_cpr_mod, "CprArchCurveSpec", None) is not _ORIG_CURVE_SPEC
        or getattr(_cpr_mod, "CprSliceSiteCheckSpec", None) is not _ORIG_SITE_SPEC
        or getattr(_cpr_mod, "CprDistortionThresholds", None) is not _ORIG_THRESHOLDS
        or getattr(_cpr_mod, "CprSliceSiteResult", None) is not _ORIG_SITE_RESULT
        or getattr(_cpr_mod, "CprDistortionQC", None) is not _ORIG_QC_CLASS
        or getattr(_ORIG_QC_CLASS, "validate", None) is not _ORIG_QC_VALIDATE
        or getattr(_cpr_mod, "evaluate_cpr_distortion_qc", None) is not _ORIG_EVALUATE_QC
        or getattr(_cpr_mod, "_assert_qc_module_integrity", None) is not _ORIG_QC_ASSERT_INTEGRITY
        or getattr(_cpr_mod, "_btol", None) is not _ORIG_QC_BTOL
        or getattr(_cpr_mod, "_fmatch", None) is not _ORIG_QC_FMATCH
        or getattr(_cpr_mod, "_compute_cpr_metrics", None) is not _ORIG_COMPUTE_CPR_METRICS
        or getattr(_cpr_mod, "_safe_unit3", None) is not _ORIG_SAFE_UNIT3
        or getattr(_cpr_mod, "_orthonormal_occlusal_basis", None) is not _ORIG_ORTHONORMAL_BASIS
        or getattr(_cpr_mod, "_validate_curve_geometry_inputs", None) is not _ORIG_VALIDATE_CURVE_GEOM
        or getattr(_cpr_mod, "_segments_intersect_2d", None) is not _ORIG_SEGMENTS_INTERSECT
        or getattr(_cpr_mod, "_segments_intersect_2d_exact", None) is not _ORIG_SEGMENTS_INTERSECT_EXACT
        or getattr(_cpr_mod, "_point_to_subseg_dist_2d", None) is not _ORIG_POINT_TO_SUBSEG_DIST
        or getattr(_cpr_mod, "_nonlocal_slab_foldover", None) is not _ORIG_NONLOCAL_SLAB_FOLDOVER
        or getattr(_cpr_mod, "_guard_id", None) is not _ORIG_GUARD_ID
        or getattr(_cpr_mod, "_norm_id_key", None) is not _ORIG_NORM_ID_KEY
    ):
        raise CprDistortionStepError("module: MONKEYPATCH_DETECTED")


def _inspect_review_graph_readonly(review_graph: Optional[Any]) -> int:
    """Validate ReviewGraph & Artifact integrity strictly read-only (rejects EvilStr keys)."""
    if review_graph is None:
        return 0
    if type(review_graph) is not _ORIG_REVIEW_GRAPH:
        raise CprDistortionStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")

    for base in type(review_graph).__mro__:
        if base is object:
            break
        cls_dict = base.__dict__
        desc = cls_dict.get("__dict__")
        if desc is not None and type(desc).__name__ not in ("getset_descriptor", "member_descriptor"):
            raise CprDistortionStepError("review_graph: INVALID_DESCRIPTOR")
        for attr in ("a", "log", "_log_entries"):
            if attr in cls_dict:
                attr_obj = cls_dict[attr]
                if attr == "log" and base is _ORIG_REVIEW_GRAPH and attr_obj is _ORIG_REVIEW_GRAPH_LOG_PROP:
                    continue
                if hasattr(attr_obj, "__get__") or hasattr(attr_obj, "__set__") or hasattr(attr_obj, "__delete__"):
                    raise CprDistortionStepError("review_graph: INVALID_DESCRIPTOR")

    try:
        raw_rg = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise CprDistortionStepError("review_graph: INVALID_DICT") from None

    if type(raw_rg) is not dict:
        raise CprDistortionStepError("review_graph: INVALID_DICT")
    rg_keys = list(raw_rg.keys())
    if not all(type(k) is str for k in rg_keys) or set(rg_keys) not in (_ORIG_REVIEW_GRAPH_KEYS, _ORIG_REVIEW_GRAPH_LEGACY_KEYS):
        raise CprDistortionStepError("review_graph: INVALID_DICT_KEYS")

    raw_a = raw_rg["a"]
    raw_log = raw_rg["_log_entries"] if "_log_entries" in raw_rg else raw_rg["log"]
    if type(raw_a) is not dict or type(raw_log) not in (list, _ORIG_AUDIT_LOG_LIST):
        raise CprDistortionStepError("review_graph: INVALID_INTERNAL_CONTAINERS")

    for idx, (aid, art) in enumerate(raw_a.items()):
        if type(aid) is not str:
            raise CprDistortionStepError(f"review_graph.a[{idx}]: INVALID_KEY_TYPE")
        _ORIG_STEP_GUARD_ID(aid, f"review_graph.a[{idx}]")
        try:
            raw_art = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                art,
                _ARTIFACT_FIELDS,
                label=f"review_graph.artifact[{idx}]",
                expected_type=_ORIG_ARTIFACT,
            )
        except PhiF06GuardError as exc:
            raise CprDistortionStepError(str(exc)) from None
        if type(raw_art["id"]) is not str or raw_art["id"] != aid:
            raise CprDistortionStepError(f"review_graph.artifact[{idx}]: ID_MISMATCH")
        if type(raw_art["kind"]) is not str or type(raw_art["state"]) is not str:
            raise CprDistortionStepError(f"review_graph.artifact[{idx}]: INVALID_STRING_FIELD")
        if raw_art["state"] not in _ORIG_REVIEW_ALLOWED_STATES:
            raise CprDistortionStepError(f"review_graph.artifact[{idx}]: INVALID_ARTIFACT_STATE")
        if type(raw_art["version"]) is not int or raw_art["version"] < 1:
            raise CprDistortionStepError(f"review_graph.artifact[{idx}]: INVALID_VERSION")
        deps = raw_art["depends_on"]
        if type(deps) is not list or not all(type(d) is str for d in deps):
            raise CprDistortionStepError(f"review_graph.artifact[{idx}]: INVALID_DEPENDS_ON")

    for idx, entry in enumerate(raw_log):
        if type(entry) is not dict or not all(type(k) is str for k in entry.keys()):
            raise CprDistortionStepError(f"review_graph.log[{idx}]: INVALID_LOG_ENTRY")

    return len(raw_a)


def _independent_recompute(
    pts: Tuple[Tuple[float, float, float], ...],
    sup: Tuple[float, float, float],
    half_w: float,
    sites: List[Dict[str, Any]],
    th: Dict[str, float],
) -> Dict[str, Any]:
    """Independent analytical CPR curvature & obliquity recomputation (immune to ivn tampering)."""
    n_pts = len(pts)
    u_sup = _ORIG_STEP_SAFE_UNIT3(sup, "superior_axis_lps")
    e1, e2 = _ORIG_STEP_ORTHONORMAL_BASIS(u_sup)

    p0 = pts[0]
    rel0: List[Tuple[float, float, float]] = []
    for idx, p in enumerate(pts):
        dx, dy, dz = p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]
        if not (_ORIG_MATH_ISFINITE(dx) and _ORIG_MATH_ISFINITE(dy) and _ORIG_MATH_ISFINITE(dz)):
            raise CprDistortionStepError("control_points_lps: RELATIVE_COORDINATE_OVERFLOW")
        if idx > 0:
            prev_p = pts[idx - 1]
            d3 = _ORIG_MATH_HYPOT(p[0] - prev_p[0], p[1] - prev_p[1], p[2] - prev_p[2])
            if not _ORIG_MATH_ISFINITE(d3) or d3 <= _DEGENERATE_SEG_EPS:
                raise CprDistortionStepError("control_points_lps: DUPLICATE_CONSECUTIVE_POINT")
        rel0.append((dx, dy, dz))

    inv_n = 1.0 / float(n_pts)
    cx = sum(v[0] * inv_n for v in rel0)
    cy = sum(v[1] * inv_n for v in rel0)
    cz = sum(v[2] * inv_n for v in rel0)
    if not (_ORIG_MATH_ISFINITE(cx) and _ORIG_MATH_ISFINITE(cy) and _ORIG_MATH_ISFINITE(cz)):
        raise CprDistortionStepError("control_points_lps: CENTROID_OVERFLOW")
    centered = [(v[0] - cx, v[1] - cy, v[2] - cz) for v in rel0]

    q2d: List[Tuple[float, float]] = []
    max_oop = 0.0
    for c_vec in centered:
        h_val = abs(_dot3(c_vec, u_sup))
        if not _ORIG_MATH_ISFINITE(h_val):
            raise CprDistortionStepError("out_of_plane_deviation: NON_FINITE")
        if h_val > max_oop:
            max_oop = h_val
        qx = _dot3(c_vec, e1)
        qy = _dot3(c_vec, e2)
        if not (_ORIG_MATH_ISFINITE(qx) and _ORIG_MATH_ISFINITE(qy)):
            raise CprDistortionStepError("control_points_lps: NON_FINITE_PROJECTION")
        q2d.append((qx, qy))

    n_segs = n_pts - 1
    seg_vecs: List[Tuple[float, float]] = []
    seg_lens: List[float] = []
    seg_units: List[Tuple[float, float]] = []
    for i in range(n_segs):
        dx = q2d[i + 1][0] - q2d[i][0]
        dy = q2d[i + 1][1] - q2d[i][1]
        seg_len = _ORIG_MATH_HYPOT(dx, dy)
        if not _ORIG_MATH_ISFINITE(seg_len) or seg_len <= _DEGENERATE_SEG_EPS:
            raise CprDistortionStepError("control_points_lps: DEGENERATE_OCCLUSAL_SEGMENT")
        seg_vecs.append((dx, dy))
        seg_lens.append(seg_len)
        seg_units.append((dx / seg_len, dy / seg_len))

    seg_ratio = _clean_zero(max(seg_lens) / min(seg_lens))
    total_arch_len = _clean_zero(sum(seg_lens))
    if not (_ORIG_MATH_ISFINITE(seg_ratio) and _ORIG_MATH_ISFINITE(total_arch_len)):
        raise CprDistortionStepError("control_points_lps: NON_FINITE_ARCH_LENGTH")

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
                raise CprDistortionStepError("menger_radius: NON_FINITE")
            if min_radius is None or radius_i < min_radius:
                min_radius = radius_i
        elif cross_uv > collinear_eps:
            radius_menger = chord / (2.0 * cross_uv)
            if not _ORIG_MATH_ISFINITE(radius_menger):
                raise CprDistortionStepError("menger_radius: NON_FINITE")
            if dot_uv < _ACUTE_BLEND_DOT_HI:
                radius_fillet = (min_leg * cross_uv) / (2.0 * (1.0 - dot_uv))
                t_b = dot_uv / _ACUTE_BLEND_DOT_HI
                w_b = t_b * t_b * (3.0 - 2.0 * t_b)
                radius_i = radius_fillet + w_b * (radius_menger - radius_fillet)
            else:
                radius_i = radius_menger
            if not _ORIG_MATH_ISFINITE(radius_i):
                raise CprDistortionStepError("menger_radius: NON_FINITE")
            if min_radius is None or radius_i < min_radius:
                min_radius = radius_i

    if not curve_self_intersects:
        for i in range(n_segs - 2):
            a = q2d[i]
            b = q2d[i + 1]
            for j in range(i + 2, n_segs):
                if _ORIG_STEP_SEGMENTS_INTERSECT(a, b, q2d[j], q2d[j + 1]):
                    curve_self_intersects = True
                    break
            if curve_self_intersects:
                break

    nonlocal_slab_foldover = _ORIG_STEP_NONLOCAL_SLAB_FOLDOVER(q2d, seg_vecs, seg_lens, seg_units, half_w)

    caustic_ratio: Optional[float] = None
    if min_radius is not None:
        min_radius = _clean_zero(min_radius)
        caustic_ratio = _clean_zero(min_radius / half_w)
        if not _ORIG_MATH_ISFINITE(caustic_ratio):
            raise CprDistortionStepError("caustic_safety_ratio: NON_FINITE")

    ordered_sites = sorted(sites, key=lambda sc: (_ORIG_STEP_NORM_ID_KEY(sc["site_id"]), sc["site_id"]))
    per_site: List[Dict[str, Any]] = []
    max_obliq_deg: Optional[float] = None
    max_exag_pct: Optional[float] = None
    any_singular_exag = False
    worst_true_width: Optional[float] = None

    for sc in ordered_sites:
        sp = sc["site_point_lps"]
        sp_rel = ((sp[0] - p0[0]) - cx, (sp[1] - p0[1]) - cy, (sp[2] - p0[2]) - cz)
        sqx = _dot3(sp_rel, e1)
        sqy = _dot3(sp_rel, e2)
        if not (_ORIG_MATH_ISFINITE(sqx) and _ORIG_MATH_ISFINITE(sqy)):
            raise CprDistortionStepError("site_point_lps: NON_FINITE_PROJECTION")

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
                raise CprDistortionStepError("site_point_lps: NON_FINITE_DISTANCE")
            proj_info.append((dist_k, k, t_clamped))
            if dist_k < min_dist:
                min_dist = dist_k

        tie_tol = _TIE_REL_EPS * max(1.0, min_dist)
        tied = [info for info in proj_info if info[0] <= min_dist + tie_tol]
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

        r_hat = _ORIG_STEP_SAFE_UNIT3(sc["local_ridge_tangent_lps"], "local_ridge_tangent_lps")
        chosen_seg_idx = candidate_tangents[0][0]
        chosen_theta = -1.0
        for cand_seg_idx, (tx2, ty2) in candidate_tangents:
            t_arch_3d = (
                tx2 * e1[0] + ty2 * e2[0],
                tx2 * e1[1] + ty2 * e2[1],
                tx2 * e1[2] + ty2 * e2[2],
            )
            t_arch_unit = _ORIG_STEP_SAFE_UNIT3(t_arch_3d, "local_arch_tangent")
            cross_n = _ORIG_MATH_HYPOT(*_cross3(t_arch_unit, r_hat))
            abs_d = abs(_dot3(t_arch_unit, r_hat))
            theta_cand = _ORIG_MATH_ATAN2(cross_n, abs_d)
            if chosen_theta < 0.0 or theta_cand > chosen_theta + _THETA_TIE_EPS:
                chosen_theta = theta_cand
                chosen_seg_idx = cand_seg_idx

        obliq_deg = _clean_zero(_ORIG_MATH_DEGREES(chosen_theta))
        cos_theta = _ORIG_MATH_COS(chosen_theta)
        meas_w = sc["measured_buccolingual_width_mm"]
        if cos_theta <= _COS_SINGULAR_EPS:
            site_exag: Optional[float] = None
            true_w = 0.0
            any_singular_exag = True
        else:
            site_exag = _clean_zero(((1.0 / cos_theta) - 1.0) * 100.0)
            true_w = _clean_zero(meas_w * cos_theta)
            if not (_ORIG_MATH_ISFINITE(site_exag) and _ORIG_MATH_ISFINITE(true_w)):
                raise CprDistortionStepError("site_result: NON_FINITE_OBLIQUITY_METRIC")

        per_site.append(
            {
                "site_id": sc["site_id"],
                "closest_segment_index": chosen_seg_idx,
                "distance_to_arch_mm": _clean_zero(min_dist),
                "obliquity_deg": obliq_deg,
                "width_exaggeration_pct": site_exag,
                "measured_buccolingual_width_mm": meas_w,
                "true_corrected_width_mm": true_w,
            }
        )
        if max_obliq_deg is None or obliq_deg > max_obliq_deg:
            max_obliq_deg = obliq_deg
        if site_exag is not None and (max_exag_pct is None or site_exag > max_exag_pct):
            max_exag_pct = site_exag
        if worst_true_width is None or true_w < worst_true_width:
            worst_true_width = true_w

    if any_singular_exag:
        max_exag_pct = None

    reasons: List[str] = []
    if curve_self_intersects:
        reasons.append("ARCH_CURVE_SELF_INTERSECTS")
    caustic_failed = nonlocal_slab_foldover
    if not caustic_failed and min_radius is not None:
        assert caustic_ratio is not None
        if (
            min_radius <= half_w + _ORIG_STEP_BTOL(half_w)
            or caustic_ratio < th["min_caustic_safety_ratio"] - _ORIG_STEP_BTOL(th["min_caustic_safety_ratio"])
        ):
            caustic_failed = True
    if caustic_failed:
        reasons.append("CAUSTIC_SLICE_FOLDOVER_RISK")
    if max_kink_deg > th["max_arch_kink_angle_deg"] + _ORIG_STEP_BTOL(th["max_arch_kink_angle_deg"]):
        reasons.append("ARCH_KINK_ANGLE_EXCEEDED")
    if max_oop > th["max_out_of_plane_deviation_mm"] + _ORIG_STEP_BTOL(th["max_out_of_plane_deviation_mm"]):
        reasons.append("ARCH_OUT_OF_PLANE_WAVINESS_EXCEEDED")
    if max_obliq_deg is not None and (
        max_obliq_deg > th["max_slice_obliquity_deg"] + _ORIG_STEP_BTOL(th["max_slice_obliquity_deg"])
    ):
        reasons.append("SLICE_OBLIQUITY_EXCEEDED")
    if any_singular_exag or (
        max_exag_pct is not None
        and max_exag_pct > th["max_width_exaggeration_pct"] + _ORIG_STEP_BTOL(th["max_width_exaggeration_pct"])
    ):
        reasons.append("RIDGE_WIDTH_EXAGGERATION_EXCEEDED")
    if seg_ratio > th["max_segment_length_ratio"] + _ORIG_STEP_BTOL(th["max_segment_length_ratio"]):
        reasons.append("SEGMENT_SAMPLING_NONUNIFORM")
    if total_arch_len < th["min_total_arch_length_mm"] - _ORIG_STEP_BTOL(th["min_total_arch_length_mm"]):
        reasons.append("ARCH_LENGTH_INSUFFICIENT")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "n_control_points": n_pts,
        "n_sites": len(per_site),
        "curve_self_intersects": curve_self_intersects,
        "min_radius_of_curvature_mm": min_radius,
        "caustic_safety_ratio": caustic_ratio,
        "max_arch_kink_angle_deg": _clean_zero(max_kink_deg),
        "max_out_of_plane_deviation_mm": _clean_zero(max_oop),
        "max_slice_obliquity_deg": max_obliq_deg,
        "max_width_exaggeration_pct": max_exag_pct,
        "any_singular_exag": any_singular_exag,
        "worst_true_corrected_width_mm": worst_true_width,
        "segment_length_ratio": seg_ratio,
        "total_arch_length_mm": total_arch_len,
        "per_site": per_site,
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def _verify_single_qc(qc_item: object, item_idx: int) -> Tuple[Dict[str, Any], bool]:
    """Strictly verify one CprDistortionQC instance independently from its __dict__."""
    lbl = f"qc_results[{item_idx}]"
    try:
        raw_qc = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
            qc_item,
            _QC_FIELDS,
            label=lbl,
            expected_type=_ORIG_QC_CLASS,
        )
    except PhiF06GuardError as exc:
        raise CprDistortionStepError(str(exc)) from None

    case_id = _ORIG_STEP_GUARD_ID(raw_qc["case_id"], f"{lbl}.case_id")

    try:
        raw_curve = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
            raw_qc["curve_spec"],
            _CURVE_SPEC_FIELDS,
            label=f"{lbl}.curve_spec",
            expected_type=_ORIG_CURVE_SPEC,
        )
    except PhiF06GuardError as exc:
        raise CprDistortionStepError(str(exc)) from None

    curve_id = _ORIG_STEP_GUARD_ID(raw_curve["curve_id"], f"{lbl}.curve_id")
    raw_pts = raw_curve["control_points_lps"]
    if type(raw_pts) is not tuple or not (3 <= len(raw_pts) <= _MAX_CONTROL_POINTS):
        raise CprDistortionStepError(f"{lbl}.control_points_lps: INVALID_TUPLE")
    pts = tuple(_req_vec3(p, f"{lbl}.control_points_lps[{i}]") for i, p in enumerate(raw_pts))
    sup = _req_vec3(raw_curve["superior_axis_lps"], f"{lbl}.superior_axis_lps")
    u_sup = _ORIG_STEP_SAFE_UNIT3(sup, f"{lbl}.superior_axis_lps")
    half_w = _req_float(raw_curve["half_slab_width_mm"], f"{lbl}.half_slab_width_mm")
    thick = _req_float(raw_curve["slice_thickness_mm"], f"{lbl}.slice_thickness_mm")
    if half_w <= 0.0 or thick <= 0.0:
        raise CprDistortionStepError(f"{lbl}.curve_spec: NON_POSITIVE_SLAB_OR_THICKNESS")

    try:
        raw_th = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label=f"{lbl}.thresholds",
            expected_type=_ORIG_THRESHOLDS,
        )
    except PhiF06GuardError as exc:
        raise CprDistortionStepError(str(exc)) from None

    th_clean: Dict[str, float] = {
        "min_caustic_safety_ratio": _req_float(raw_th["min_caustic_safety_ratio"], f"{lbl}.min_caustic_safety_ratio"),
        "max_arch_kink_angle_deg": _req_float(raw_th["max_arch_kink_angle_deg"], f"{lbl}.max_arch_kink_angle_deg"),
        "max_out_of_plane_deviation_mm": _req_float(
            raw_th["max_out_of_plane_deviation_mm"],
            f"{lbl}.max_out_of_plane_deviation_mm",
        ),
        "max_slice_obliquity_deg": _req_float(raw_th["max_slice_obliquity_deg"], f"{lbl}.max_slice_obliquity_deg"),
        "max_width_exaggeration_pct": _req_float(
            raw_th["max_width_exaggeration_pct"],
            f"{lbl}.max_width_exaggeration_pct",
        ),
        "max_segment_length_ratio": _req_float(raw_th["max_segment_length_ratio"], f"{lbl}.max_segment_length_ratio"),
        "min_total_arch_length_mm": _req_float(raw_th["min_total_arch_length_mm"], f"{lbl}.min_total_arch_length_mm"),
    }
    if (
        th_clean["min_caustic_safety_ratio"] < 1.0
        or not (0.0 <= th_clean["max_arch_kink_angle_deg"] < 180.0)
        or th_clean["max_out_of_plane_deviation_mm"] < 0.0
        or not (0.0 <= th_clean["max_slice_obliquity_deg"] < 90.0)
        or th_clean["max_width_exaggeration_pct"] < 0.0
        or th_clean["max_segment_length_ratio"] < 1.0
        or th_clean["min_total_arch_length_mm"] <= 0.0
    ):
        raise CprDistortionStepError(f"{lbl}.thresholds: OUT_OF_RANGE")

    raw_sites = raw_qc["site_checks"]
    if type(raw_sites) is not tuple or len(raw_sites) > _MAX_SITE_CHECKS:
        raise CprDistortionStepError(f"{lbl}.site_checks: INVALID_TUPLE")
    sites_clean: List[Dict[str, Any]] = []
    seen_sids: Set[str] = set()
    for s_idx, sc in enumerate(raw_sites):
        try:
            raw_sc = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                sc,
                _SITE_SPEC_FIELDS,
                label=f"{lbl}.site_checks[{s_idx}]",
                expected_type=_ORIG_SITE_SPEC,
            )
        except PhiF06GuardError as exc:
            raise CprDistortionStepError(str(exc)) from None
        sid = _ORIG_STEP_GUARD_ID(raw_sc["site_id"], f"{lbl}.site_checks[{s_idx}].site_id")
        skey = _ORIG_STEP_NORM_ID_KEY(sid)
        if skey in seen_sids:
            raise CprDistortionStepError(f"{lbl}.site_checks: DUPLICATE_SITE_ID")
        seen_sids.add(skey)
        sp = _req_vec3(raw_sc["site_point_lps"], f"{lbl}.site_checks[{s_idx}].site_point_lps")
        st = _req_vec3(raw_sc["local_ridge_tangent_lps"], f"{lbl}.site_checks[{s_idx}].local_ridge_tangent_lps")
        _ORIG_STEP_SAFE_UNIT3(st, f"{lbl}.site_checks[{s_idx}].local_ridge_tangent_lps")
        sw = _req_float(
            raw_sc["measured_buccolingual_width_mm"],
            f"{lbl}.site_checks[{s_idx}].measured_buccolingual_width_mm",
        )
        if sw <= 0.0:
            raise CprDistortionStepError(f"{lbl}.site_checks[{s_idx}]: NON_POSITIVE_WIDTH")
        sites_clean.append(
            {
                "site_id": sid,
                "site_point_lps": sp,
                "local_ridge_tangent_lps": st,
                "measured_buccolingual_width_mm": sw,
            }
        )

    # Governance constants
    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise CprDistortionStepError(f"{lbl}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise CprDistortionStepError(f"{lbl}.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise CprDistortionStepError(f"{lbl}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise CprDistortionStepError(f"{lbl}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise CprDistortionStepError(f"{lbl}.requires_doctor_confirmation: MUST_BE_TRUE")
    if raw_qc["phi_free"] is not True:
        raise CprDistortionStepError(f"{lbl}.phi_free: MUST_BE_TRUE")

    try:
        reasons = _ORIG_VALIDATE_CLOSED_FAILURE_REASONS(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS_SET,
            field_name=f"{lbl}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise CprDistortionStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise CprDistortionStepError(f"{lbl}.status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], f"{lbl}.passed")

    # Defense-in-depth class validate call (pinned at import time).
    try:
        _ORIG_QC_VALIDATE(qc_item)  # type: ignore[arg-type]
    except (CprDistortionQCError, PhiF06GuardError) as exc:
        raise CprDistortionStepError(str(exc)) from None

    # Full independent recomputation immune to ivn.cpr_distortion_qc monkeypatching.
    exp = _ORIG_INDEPENDENT_RECOMPUTE(pts, sup, half_w, sites_clean, th_clean)

    if _req_int(raw_qc["n_control_points"], f"{lbl}.n_control_points") != exp["n_control_points"]:
        raise CprDistortionStepError(f"{lbl}.n_control_points: MISMATCH_RECOMPUTED")
    if _req_int(raw_qc["n_sites"], f"{lbl}.n_sites") != exp["n_sites"]:
        raise CprDistortionStepError(f"{lbl}.n_sites: MISMATCH_RECOMPUTED")
    curve_self_intersects = _req_bool(raw_qc["curve_self_intersects"], f"{lbl}.curve_self_intersects")
    if curve_self_intersects is not exp["curve_self_intersects"]:
        raise CprDistortionStepError(f"{lbl}.curve_self_intersects: MISMATCH_RECOMPUTED")

    metrics_out: Dict[str, Any] = {
        "curve_self_intersects": curve_self_intersects,
    }
    for opt_key in (
        "min_radius_of_curvature_mm",
        "caustic_safety_ratio",
        "max_slice_obliquity_deg",
        "max_width_exaggeration_pct",
        "worst_true_corrected_width_mm",
    ):
        actual_v = raw_qc[opt_key]
        exp_v = exp[opt_key]
        if exp_v is None:
            if actual_v is not None:
                raise CprDistortionStepError(f"{lbl}.{opt_key}: MUST_BE_NONE")
            metrics_out[opt_key] = None
        else:
            af = _req_float(actual_v, f"{lbl}.{opt_key}")
            if not _ORIG_STEP_FMATCH(af, exp_v):
                raise CprDistortionStepError(f"{lbl}.{opt_key}: MISMATCH_RECOMPUTED")
            metrics_out[opt_key] = af

    for req_key in (
        "max_arch_kink_angle_deg",
        "max_out_of_plane_deviation_mm",
        "segment_length_ratio",
        "total_arch_length_mm",
    ):
        af = _req_float(raw_qc[req_key], f"{lbl}.{req_key}")
        if not _ORIG_STEP_FMATCH(af, exp[req_key]):
            raise CprDistortionStepError(f"{lbl}.{req_key}: MISMATCH_RECOMPUTED")
        metrics_out[req_key] = af

    raw_per_site = raw_qc["per_site"]
    if type(raw_per_site) is not tuple or len(raw_per_site) != len(exp["per_site"]):
        raise CprDistortionStepError(f"{lbl}.per_site: LENGTH_MISMATCH")

    per_site_out: List[Dict[str, Any]] = []
    for s_idx, (actual_sr, exp_sr) in enumerate(zip(raw_per_site, exp["per_site"])):
        try:
            raw_sr = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                actual_sr,
                _SITE_RESULT_FIELDS,
                label=f"{lbl}.per_site[{s_idx}]",
                expected_type=_ORIG_SITE_RESULT,
            )
        except PhiF06GuardError as exc:
            raise CprDistortionStepError(str(exc)) from None
        sr_sid = _ORIG_STEP_GUARD_ID(raw_sr["site_id"], f"{lbl}.per_site[{s_idx}].site_id")
        sr_seg = _req_int(raw_sr["closest_segment_index"], f"{lbl}.per_site[{s_idx}].closest_segment_index")
        if sr_sid != exp_sr["site_id"] or sr_seg != exp_sr["closest_segment_index"]:
            raise CprDistortionStepError(f"{lbl}.per_site[{s_idx}]: MISMATCH_RECOMPUTED")
        row: Dict[str, Any] = {
            "site_id": sr_sid,
            "closest_segment_index": sr_seg,
        }
        for fkey in (
            "distance_to_arch_mm",
            "obliquity_deg",
            "measured_buccolingual_width_mm",
            "true_corrected_width_mm",
        ):
            av = _req_float(raw_sr[fkey], f"{lbl}.per_site[{s_idx}].{fkey}")
            if not _ORIG_STEP_FMATCH(av, exp_sr[fkey]):
                raise CprDistortionStepError(f"{lbl}.per_site[{s_idx}].{fkey}: MISMATCH_RECOMPUTED")
            row[fkey] = av
        actual_ex = raw_sr["width_exaggeration_pct"]
        if exp_sr["width_exaggeration_pct"] is None:
            if actual_ex is not None:
                raise CprDistortionStepError(f"{lbl}.per_site[{s_idx}].width_exaggeration_pct: MUST_BE_NONE")
            row["width_exaggeration_pct"] = None
        else:
            av_ex = _req_float(actual_ex, f"{lbl}.per_site[{s_idx}].width_exaggeration_pct")
            if not _ORIG_STEP_FMATCH(av_ex, exp_sr["width_exaggeration_pct"]):
                raise CprDistortionStepError(f"{lbl}.per_site[{s_idx}].width_exaggeration_pct: MISMATCH_RECOMPUTED")
            row["width_exaggeration_pct"] = av_ex
        per_site_out.append(row)

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise CprDistortionStepError(f"{lbl}.verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    curve_entry: Dict[str, Any] = {
        "case_id": case_id,
        "curve_id": curve_id,
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "n_control_points": exp["n_control_points"],
        "n_sites": exp["n_sites"],
        "half_slab_width_mm": half_w,
        "slice_thickness_mm": thick,
        "slice_thickness_role": "informational_metadata",
        "superior_axis_unit_lps": [u_sup[0], u_sup[1], u_sup[2]],
        "thresholds": th_clean,
        "metrics": metrics_out,
        "per_site": per_site_out,
    }
    return curve_entry, bool(exp["any_singular_exag"])


def cpr_distortion_diagnostics(
    qc_results: Union[CprDistortionQC, Sequence[CprDistortionQC]],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON diagnostic.

    - Accepts a single ``CprDistortionQC`` or a non-empty built-in ``list``/``tuple`` of them.
    - Independently re-verifies every dataclass ``__dict__``, exact runtime type, NFC/NFD/NFKC
      duplicate ID rejection, closed failure reason enum, and full CPR geometry math.
    - NEVER mutates ``review_graph`` and validates ``ReviewGraph.__dict__`` & ``Artifact.__dict__``.
    - Always sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
      ``requires_doctor_confirmation=True``, ``phi_free=True`` and enforces ``allow_nan=False`` JSON.
    - Reports ``slice_thickness_mm`` transparently as ``informational_metadata`` (not gated by
      any hardcoded clinical threshold).
    """
    _ORIG_STEP_ASSERT_NOT_MONKEYPATCHED()
    clean_case_tag = _ORIG_STEP_GUARD_ID(case_tag, "case_tag")
    artifact_count = _ORIG_INSPECT_REVIEW_GRAPH(review_graph)

    qtype = type(qc_results)
    if qtype is _ORIG_QC_CLASS:
        items: Tuple[object, ...] = (qc_results,)
    elif qtype is list or qtype is tuple:
        if len(qc_results) < 1 or len(qc_results) > _MAX_BATCH_SIZE:  # type: ignore[arg-type]
            raise CprDistortionStepError("qc_results: INVALID_BATCH_SIZE")
        items = tuple(qc_results)  # type: ignore[arg-type]
    else:
        raise CprDistortionStepError("qc_results: INVALID_INPUT_TYPE")

    verified_curves: List[Dict[str, Any]] = []
    seen_curve_keys: Set[str] = set()
    any_singular_exag_batch = False
    total_sites = 0

    for idx, item in enumerate(items):
        entry, singular_flag = _ORIG_VERIFY_SINGLE_QC(item, idx)
        ckey = _ORIG_STEP_NORM_ID_KEY(entry["curve_id"])
        if ckey in seen_curve_keys:
            raise CprDistortionStepError("qc_results: DUPLICATE_CURVE_ID")
        seen_curve_keys.add(ckey)
        if singular_flag:
            any_singular_exag_batch = True
        total_sites += int(entry["n_sites"])
        verified_curves.append(entry)

    # Canonical deterministic union of failure reasons across all verified curves.
    present_reasons: Set[str] = set()
    for c in verified_curves:
        present_reasons.update(c["failure_reasons"])
    overall_reasons = [code for code in _ALLOWED_REASONS_ORDER if code in present_reasons]
    overall_passed = all(c["passed"] for c in verified_curves) and len(overall_reasons) == 0
    overall_status = "PASS" if overall_passed else "FAIL"

    min_r_vals = [
        c["metrics"]["min_radius_of_curvature_mm"]
        for c in verified_curves
        if c["metrics"]["min_radius_of_curvature_mm"] is not None
    ]
    caustic_vals = [
        c["metrics"]["caustic_safety_ratio"]
        for c in verified_curves
        if c["metrics"]["caustic_safety_ratio"] is not None
    ]
    obliq_vals = [
        c["metrics"]["max_slice_obliquity_deg"]
        for c in verified_curves
        if c["metrics"]["max_slice_obliquity_deg"] is not None
    ]
    exag_vals = [
        c["metrics"]["max_width_exaggeration_pct"]
        for c in verified_curves
        if c["metrics"]["max_width_exaggeration_pct"] is not None
    ]
    corr_w_vals = [
        c["metrics"]["worst_true_corrected_width_mm"]
        for c in verified_curves
        if c["metrics"]["worst_true_corrected_width_mm"] is not None
    ]

    summary: Dict[str, Any] = {
        "any_curve_self_intersects": any(c["metrics"]["curve_self_intersects"] for c in verified_curves),
        "min_radius_of_curvature_mm": min(min_r_vals) if min_r_vals else None,
        "caustic_safety_ratio": min(caustic_vals) if caustic_vals else None,
        "max_arch_kink_angle_deg": max(c["metrics"]["max_arch_kink_angle_deg"] for c in verified_curves),
        "max_out_of_plane_deviation_mm": max(c["metrics"]["max_out_of_plane_deviation_mm"] for c in verified_curves),
        "max_slice_obliquity_deg": max(obliq_vals) if obliq_vals else None,
        "max_width_exaggeration_pct": (None if any_singular_exag_batch or not exag_vals else max(exag_vals)),
        "worst_true_corrected_width_mm": min(corr_w_vals) if corr_w_vals else None,
        "max_segment_length_ratio": max(c["metrics"]["segment_length_ratio"] for c in verified_curves),
        "min_total_arch_length_mm": min(c["metrics"]["total_arch_length_mm"] for c in verified_curves),
    }

    payload: Dict[str, Any] = {
        "diagnostics_kind": "cpr_arch_curvature_and_obliquity_distortion_qc",
        "case_tag": clean_case_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "n_curves": len(verified_curves),
        "status": overall_status,
        "passed": overall_passed,
        "failure_reasons": overall_reasons,
        "summary": summary,
        "curves": verified_curves,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
        "review_graph_artifact_count": artifact_count,
    }

    max_payload_nodes = max(10_000, 256 + len(verified_curves) * 96 + total_sites * 12)
    try:
        _ORIG_VALIDATE_CLEAN_NESTED_PAYLOAD(
            payload,
            max_nodes=max_payload_nodes,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise CprDistortionStepError(str(exc)) from None

    try:
        _ORIG_JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise CprDistortionStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload


# Module-load bindings for this wrapper's own helpers (guards self-monkeypatching).
_ORIG_STEP_ASSERT_NOT_MONKEYPATCHED = _assert_not_monkeypatched
_ORIG_STEP_CLEAN_ZERO = _clean_zero
_ORIG_STEP_BTOL = _btol
_ORIG_STEP_FMATCH = _fmatch
_ORIG_STEP_NORM_ID_KEY = _norm_id_key
_ORIG_STEP_GUARD_ID = _guard_id
_ORIG_STEP_REQ_FLOAT = _req_float
_ORIG_STEP_REQ_INT = _req_int
_ORIG_STEP_REQ_BOOL = _req_bool
_ORIG_STEP_REQ_VEC3 = _req_vec3
_ORIG_STEP_DOT3 = _dot3
_ORIG_STEP_CROSS3 = _cross3
_ORIG_STEP_SAFE_UNIT3 = _safe_unit3
_ORIG_STEP_ORTHONORMAL_BASIS = _orthonormal_basis
_ORIG_STEP_SEGMENTS_INTERSECT = _segments_intersect_2d
_ORIG_STEP_SEGMENTS_INTERSECT_EXACT = _segments_intersect_2d_exact
_ORIG_STEP_POINT_TO_SUBSEG_DIST = _point_to_subseg_dist_2d
_ORIG_STEP_NONLOCAL_SLAB_FOLDOVER = _nonlocal_slab_foldover
_ORIG_INSPECT_REVIEW_GRAPH = _inspect_review_graph_readonly
_ORIG_INDEPENDENT_RECOMPUTE = _independent_recompute
_ORIG_VERIFY_SINGLE_QC = _verify_single_qc
_ORIG_CPR_DISTORTION_DIAGNOSTICS = cpr_distortion_diagnostics


# ===========================================================================
# Wave 27 Slice 6 (#219 ADAPTER-CPR-DISTORTION-QC): Hardened chairside
# adapter, zero-echo preset loader & tamper-evident Vietnamese status
# formatter for V2-157 CPR curvature & obliquity distortion QC.
# ===========================================================================

from collections.abc import Mapping as _a219_Mapping
from dataclasses import FrozenInstanceError as _a219_FrozenInstanceError
import os as _a219_os_mod
from pathlib import Path as _a219_Path
import stat as _a219_stat_mod

_a219_JSON_LOADS = json.loads
_a219_JSON_DECODE_ERROR = json.JSONDecodeError
_a219_MATH_COPYSIGN = math.copysign
_a219_PHI_GUARD_ERR = PhiF06GuardError
_a219_QC_ERR = CprDistortionQCError

DEFAULT_CPR_DISTORTION_QC_PRESET: _a219_Path = (
    _a219_Path(__file__).resolve().parents[4] / "config" / "presets" / "cpr_distortion_qc_ivn.json"
)

_a219_MAX_PRESET_BYTES = 65_536
_a219_MAX_DISCLAIMER_CHARS = 1024
_a219_MAX_ADAPTER_SITES = 128
_a219_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a219_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a219_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a219_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "assumed_half_slab_width_mm",
        "assumed_slice_thickness_mm",
    }
)
_a219_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }
)
_a219_ALLOWED_ARCH_INPUT_KINDS: FrozenSet[str] = frozenset(
    {
        "curve_spec",
        "curve_dict",
        "pano_arch_curve",
        "control_points",
    }
)
_a219_ALLOWED_SLICE_THICKNESS_SOURCES: FrozenSet[str] = frozenset(
    {
        "explicit",
        "explicit_curve_spec",
        "volume_affine_spacing",
        "preset_assumed",
    }
)
_a219_REASON_ARCH_UNVERIFIED = "ARCH_CURVE_TRACING_UNVERIFIED"
_a219_REASON_SUP_FROM_VOLUME = "CPR_SUPERIOR_AXIS_FROM_VOLUME_AXIS"
_a219_REASON_SLAB_ASSUMED = "CPR_SLAB_HALF_WIDTH_ASSUMED"
_a219_REASON_SITES_ABSENT = "CPR_SITE_OBLIQUITY_CHECKS_ABSENT"
_a219_REASON_SITES_UNVERIFIED = "CPR_SITE_MEASUREMENTS_UNVERIFIED"
_a219_ALLOWED_ADAPTER_REASONS: FrozenSet[str] = frozenset(
    {
        _a219_REASON_ARCH_UNVERIFIED,
        _a219_REASON_SUP_FROM_VOLUME,
        _a219_REASON_SLAB_ASSUMED,
        _a219_REASON_SITES_ABSENT,
        _a219_REASON_SITES_UNVERIFIED,
    }
)
_a219_UNKNOWN_QC_STATUS = (
    "QC biến dạng độ cong và độ xiên lát cắt CPR: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận"
)

__all__.extend(
    [
        "DEFAULT_CPR_DISTORTION_QC_PRESET",
        "CprDistortionQCPreset",
        "load_cpr_distortion_qc_preset",
        "evaluate_chairside_cpr_distortion_qc",
        "format_cpr_distortion_qc_status",
    ]
)


class CprDistortionQCPreset:
    """Validated immutable chairside preset for CPR curvature & obliquity distortion QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "assumed_half_slab_width_mm",
        "assumed_slice_thickness_mm",
        "disclaimer_vi",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("CprDistortionQCPreset cannot be subclassed")

    def __init__(
        self,
        schema_version: int,
        preset_id: str,
        preset_source: str,
        thresholds: CprDistortionThresholds,
        assumed_half_slab_width_mm: float,
        assumed_slice_thickness_mm: float,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        if type(self) is not CprDistortionQCPreset:
            raise TypeError("CprDistortionQCPreset cannot be subclassed")
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "assumed_half_slab_width_mm", assumed_half_slab_width_mm)
        object.__setattr__(self, "assumed_slice_thickness_mm", assumed_slice_thickness_mm)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise _a219_FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise _a219_FrozenInstanceError(f"cannot delete field {name!r}")

    def _as_tuple(self) -> Tuple[Any, ...]:
        return tuple(getattr(self, slot) for slot in self.__slots__)

    def __eq__(self, other: object) -> bool:
        if type(other) is not CprDistortionQCPreset:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(f"{slot}={getattr(self, slot)!r}" for slot in self.__slots__)
        return f"{self.__class__.__name__}({parts})"


def _a219_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a219_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a219_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a219_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a219_reject_non_finite_constant(_token: str) -> Any:
    raise CprDistortionStepError("cpr_distortion_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a219_reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise CprDistortionStepError("cpr_distortion_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a219_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    max_value: float,
) -> float:
    """Validate built-in int/float (rejecting bool, subclasses, NaN, Inf, -0.0)."""
    if type(value) not in (int, float):
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise CprDistortionStepError("cpr_distortion_qc_preset: NUMERIC_OVERFLOW") from None
    if not _ORIG_MATH_ISFINITE(fv):
        raise CprDistortionStepError("cpr_distortion_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a219_MATH_COPYSIGN(1.0, fv) < 0.0:
        raise CprDistortionStepError("cpr_distortion_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_value:
        raise CprDistortionStepError("cpr_distortion_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise CprDistortionStepError("cpr_distortion_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise CprDistortionStepError("cpr_distortion_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _ORIG_STEP_CLEAN_ZERO(fv)


def _a219_validate_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a219_MAX_DISCLAIMER_CHARS:
        raise CprDistortionStepError("cpr_distortion_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise CprDistortionStepError("cpr_distortion_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        cleaned = _ORIG_VALIDATE_CLEAN_IDENTIFIER(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a219_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a219_PHI_GUARD_ERR:
        raise CprDistortionStepError("cpr_distortion_qc_preset: DISCLAIMER_POLICY_REJECTED") from None
    if cleaned in _ORIG_DICOM_GEOMETRY_ALLOWLIST:
        raise CprDistortionStepError("cpr_distortion_qc_preset: DISCLAIMER_POLICY_REJECTED")
    return cleaned


def _a219_is_macos_root_alias(path: _a219_Path) -> bool:
    return sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a219_assert_not_symlink_or_junction(cur: _a219_Path) -> None:
    if _a219_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise CprDistortionStepError("cpr_distortion_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a219_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise CprDistortionStepError("cpr_distortion_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a219_os_mod.lstat(cur)
    except CprDistortionStepError:
        raise
    except OSError:
        raise CprDistortionStepError("cpr_distortion_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a219_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a219_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise CprDistortionStepError("cpr_distortion_qc_preset: SYMLINK_PATH_REJECTED")


def _a219_assert_no_symlink_chain(path: _a219_Path) -> None:
    """Reject symlinks and junctions anywhere along lexical or anchored parent chain."""
    if not path.is_absolute():
        cur: Optional[_a219_Path] = None
        for part in path.parts:
            cur = _a219_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a219_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a219_Path.cwd() / path
        except OSError:
            raise CprDistortionStepError("cpr_distortion_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a219_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a219_assert_not_symlink_or_junction(cur_abs)


def _a219_read_regular_preset_text(path: _a219_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a219_assert_no_symlink_chain(path)
    try:
        lst = _a219_os_mod.lstat(path)
    except OSError:
        raise CprDistortionStepError("cpr_distortion_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a219_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a219_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a219_stat_mod.S_ISREG(lst.st_mode)
    ):
        raise CprDistortionStepError("cpr_distortion_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a219_MAX_PRESET_BYTES:
        raise CprDistortionStepError("cpr_distortion_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a219_os_mod.lstat(resolved)
    except OSError:
        raise CprDistortionStepError("cpr_distortion_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a219_stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a219_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a219_stat_mod.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise CprDistortionStepError("cpr_distortion_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a219_MAX_PRESET_BYTES:
        raise CprDistortionStepError("cpr_distortion_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a219_os_mod.O_RDONLY | getattr(_a219_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _a219_os_mod.open(_a219_os_mod.fspath(path), flags)
    except OSError:
        raise CprDistortionStepError("cpr_distortion_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a219_os_mod.fstat(fd)
        if (
            not _a219_stat_mod.S_ISREG(fst.st_mode)
            or fst.st_size > _a219_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a219_os_mod.read(fd, _a219_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a219_MAX_PRESET_BYTES:
                raise CprDistortionStepError("cpr_distortion_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except CprDistortionStepError:
        raise
    except OSError:
        raise CprDistortionStepError("cpr_distortion_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a219_os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_UTF8") from None


def load_cpr_distortion_qc_preset(
    preset_path: Optional[Union[_a219_Path, str, _a219_os_mod.PathLike]] = None,
) -> CprDistortionQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/cpr_distortion_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_CPR_DISTORTION_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise CprDistortionStepError("cpr_distortion_qc_preset: EMPTY_PRESET_PATH")
        path = _a219_Path(preset_path)
    elif isinstance(preset_path, _a219_os_mod.PathLike):
        try:
            raw_fspath = _a219_os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise CprDistortionStepError("cpr_distortion_qc_preset: EMPTY_PRESET_PATH")
        path = _a219_Path(raw_fspath)
    else:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_PRESET_PATH")

    text = _a219_read_regular_preset_text(path)
    try:
        raw = _a219_JSON_LOADS(
            text,
            parse_constant=_a219_reject_non_finite_constant,
            object_pairs_hook=_a219_reject_duplicate_keys,
        )
    except CprDistortionStepError:
        raise
    except (_a219_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise CprDistortionStepError("cpr_distortion_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a219_PRESET_TOP_KEYS:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise CprDistortionStepError("cpr_distortion_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a219_is_valid_preset_token(preset_id):
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _ORIG_VALIDATE_CLEAN_IDENTIFIER(
            preset_id,
            field_name="preset_id",
            ascii_only=True,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a219_PHI_GUARD_ERR:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_PRESET_ID") from None
    if preset_id in _ORIG_DICOM_GEOMETRY_ALLOWLIST:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_PRESET_ID")

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a219_ALLOWED_PRESET_SOURCES:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise CprDistortionStepError("cpr_distortion_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise CprDistortionStepError("cpr_distortion_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise CprDistortionStepError("cpr_distortion_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise CprDistortionStepError("cpr_distortion_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise CprDistortionStepError("cpr_distortion_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a219_validate_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a219_PRESET_ASSUMPTIONS_KEYS:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    assumed_half_slab_width_mm = _a219_preset_exact_float(
        assumptions["assumed_half_slab_width_mm"], allow_zero=False, max_value=100.0
    )
    assumed_slice_thickness_mm = _a219_preset_exact_float(
        assumptions["assumed_slice_thickness_mm"], allow_zero=False, max_value=50.0
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THRESHOLDS_FIELDS:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_PARAMETERS_SECTION")

    min_caustic = _a219_preset_exact_float(
        params["min_caustic_safety_ratio"], allow_zero=False, max_value=100.0
    )
    max_kink = _a219_preset_exact_float(
        params["max_arch_kink_angle_deg"], allow_zero=True, max_value=180.0
    )
    max_oop = _a219_preset_exact_float(
        params["max_out_of_plane_deviation_mm"], allow_zero=True, max_value=1000.0
    )
    max_obliq = _a219_preset_exact_float(
        params["max_slice_obliquity_deg"], allow_zero=True, max_value=90.0
    )
    max_exag = _a219_preset_exact_float(
        params["max_width_exaggeration_pct"], allow_zero=True, max_value=10000.0
    )
    max_seg_ratio = _a219_preset_exact_float(
        params["max_segment_length_ratio"], allow_zero=False, max_value=1000.0
    )
    min_arch_len = _a219_preset_exact_float(
        params["min_total_arch_length_mm"], allow_zero=False, max_value=10000.0
    )

    if min_caustic < 1.0 or max_kink >= 180.0 or max_obliq >= 90.0 or max_seg_ratio < 1.0:
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_THRESHOLDS")

    try:
        thresholds = _ORIG_THRESHOLDS(
            min_caustic_safety_ratio=min_caustic,
            max_arch_kink_angle_deg=max_kink,
            max_out_of_plane_deviation_mm=max_oop,
            max_slice_obliquity_deg=max_obliq,
            max_width_exaggeration_pct=max_exag,
            max_segment_length_ratio=max_seg_ratio,
            min_total_arch_length_mm=min_arch_len,
        )
    except (_a219_QC_ERR, _a219_PHI_GUARD_ERR, ValueError, TypeError):
        raise CprDistortionStepError("cpr_distortion_qc_preset: INVALID_THRESHOLDS") from None

    return CprDistortionQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_half_slab_width_mm=assumed_half_slab_width_mm,
        assumed_slice_thickness_mm=assumed_slice_thickness_mm,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a219_coerce_float(value: object, code_prefix: str) -> float:
    """Coerce built-in int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise CprDistortionStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a219_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise CprDistortionStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise CprDistortionStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _ORIG_MATH_ISFINITE(fv):
        raise CprDistortionStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _ORIG_STEP_CLEAN_ZERO(fv)


def _a219_coerce_positive_float(
    value: object,
    code_prefix: str,
    *,
    max_value: Optional[float] = None,
) -> float:
    fv = _a219_coerce_float(value, code_prefix)
    if fv <= 0.0:
        raise CprDistortionStepError(f"{code_prefix}: MUST_BE_POSITIVE")
    if max_value is not None and fv > max_value:
        raise CprDistortionStepError(f"{code_prefix}: OUT_OF_RANGE")
    return fv


def _a219_coerce_vec3(value: object, code_prefix: str) -> Tuple[float, float, float]:
    """Coerce a duck-typed 3-vector (tuple, list, or 1D non-bool ndarray) into a float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
        and callable(getattr(value, "tolist", None))
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise CprDistortionStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise CprDistortionStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise CprDistortionStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise CprDistortionStepError(f"{code_prefix}: INVALID_VEC3")
    return (
        _a219_coerce_float(raw_seq[0], code_prefix),
        _a219_coerce_float(raw_seq[1], code_prefix),
        _a219_coerce_float(raw_seq[2], code_prefix),
    )


def _a219_coerce_control_points(
    value: object,
    code_prefix: str = "arch_curve.control_points_lps",
) -> Tuple[Tuple[float, float, float], ...]:
    """Coerce 3..1024 3D control points from list/tuple or (M, 3) non-bool ndarray."""
    vtype = type(value)
    raw_rows: Any
    if vtype is tuple or vtype is list:
        raw_rows = value
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 2
        and callable(getattr(value, "tolist", None))
    ):
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        if (
            type(shape) is not tuple
            or len(shape) != 2
            or shape[1] != 3
            or str(dtype) == "bool"
            or getattr(dtype, "kind", None) not in ("i", "u", "f")
        ):
            raise CprDistortionStepError(f"{code_prefix}: INVALID_CONTROL_POINTS")
        if shape[0] < 3 or shape[0] > _MAX_CONTROL_POINTS:
            raise CprDistortionStepError(f"{code_prefix}: INVALID_CONTROL_POINT_COUNT")
        raw_rows = value.tolist()  # type: ignore[union-attr]
        if type(raw_rows) is not list:
            raise CprDistortionStepError(f"{code_prefix}: INVALID_CONTROL_POINTS")
    else:
        raise CprDistortionStepError(f"{code_prefix}: INVALID_CONTROL_POINTS")

    n_pts = len(raw_rows)
    if n_pts < 3 or n_pts > _MAX_CONTROL_POINTS:
        raise CprDistortionStepError(f"{code_prefix}: INVALID_CONTROL_POINT_COUNT")

    pts: List[Tuple[float, float, float]] = []
    for row in raw_rows:
        pts.append(_a219_coerce_vec3(row, code_prefix))
    return tuple(pts)


def _a219_validate_volume_affine_lps(
    raw_affine: object,
) -> Tuple[Tuple[float, float, float], float]:
    """Validate rigid right-handed 4x4 ijk->CBCT_LPS affine; return sign-normalized k-axis & sz."""
    vtype = type(raw_affine)
    rows_raw: Any
    if vtype is tuple or vtype is list:
        rows_raw = raw_affine
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(raw_affine, "ndim", None) == 2
        and getattr(raw_affine, "shape", None) == (4, 4)
        and callable(getattr(raw_affine, "tolist", None))
    ):
        dtype = getattr(raw_affine, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise CprDistortionStepError("volume_affine_lps: INVALID_AFFINE_DTYPE")
        rows_raw = raw_affine.tolist()  # type: ignore[union-attr]
        if type(rows_raw) is not list:
            raise CprDistortionStepError("volume_affine_lps: INVALID_AFFINE_SHAPE")
    else:
        raise CprDistortionStepError("volume_affine_lps: INVALID_AFFINE_TYPE")

    if len(rows_raw) != 4:
        raise CprDistortionStepError("volume_affine_lps: INVALID_AFFINE_SHAPE")

    mat: List[List[float]] = []
    for row in rows_raw:
        if type(row) not in (tuple, list) or len(row) != 4:
            raise CprDistortionStepError("volume_affine_lps: INVALID_AFFINE_SHAPE")
        mat.append([_a219_coerce_float(cell, "volume_affine_lps") for cell in row])

    if (
        abs(mat[3][0]) > 1e-9
        or abs(mat[3][1]) > 1e-9
        or abs(mat[3][2]) > 1e-9
        or abs(mat[3][3] - 1.0) > 1e-9
    ):
        raise CprDistortionStepError("volume_affine_lps: INVALID_BOTTOM_ROW")

    c0 = (mat[0][0], mat[1][0], mat[2][0])
    c1 = (mat[0][1], mat[1][1], mat[2][1])
    c2 = (mat[0][2], mat[1][2], mat[2][2])

    sx = _ORIG_MATH_HYPOT(c0[0], c0[1], c0[2])
    sy = _ORIG_MATH_HYPOT(c1[0], c1[1], c1[2])
    sz = _ORIG_MATH_HYPOT(c2[0], c2[1], c2[2])
    for sp in (sx, sy, sz):
        if not _ORIG_MATH_ISFINITE(sp) or sp <= 0.0 or sp > 50.0:
            raise CprDistortionStepError("volume_affine_lps: INVALID_VOXEL_SPACING")

    r0 = (c0[0] / sx, c0[1] / sx, c0[2] / sx)
    r1 = (c1[0] / sy, c1[1] / sy, c1[2] / sy)
    r2 = (c2[0] / sz, c2[1] / sz, c2[2] / sz)

    if (
        abs(_ORIG_STEP_DOT3(r0, r0) - 1.0) > 1e-5
        or abs(_ORIG_STEP_DOT3(r1, r1) - 1.0) > 1e-5
        or abs(_ORIG_STEP_DOT3(r2, r2) - 1.0) > 1e-5
        or abs(_ORIG_STEP_DOT3(r0, r1)) > 1e-5
        or abs(_ORIG_STEP_DOT3(r0, r2)) > 1e-5
        or abs(_ORIG_STEP_DOT3(r1, r2)) > 1e-5
    ):
        raise CprDistortionStepError("volume_affine_lps: NON_ORTHONORMAL_AFFINE")

    det_r = _ORIG_STEP_DOT3(r0, _ORIG_STEP_CROSS3(r1, r2))
    if not _ORIG_MATH_ISFINITE(det_r) or abs(det_r - 1.0) > 1e-5:
        raise CprDistortionStepError("volume_affine_lps: NON_RIGHT_HANDED_AFFINE")

    # Opus 219-3: Sign-normalize derived k-axis so dot(axis, (0, 0, 1)) > 0 when nonzero.
    if r2[2] < 0.0:
        sup_unit = (
            _ORIG_STEP_CLEAN_ZERO(-r2[0]),
            _ORIG_STEP_CLEAN_ZERO(-r2[1]),
            _ORIG_STEP_CLEAN_ZERO(-r2[2]),
        )
    else:
        sup_unit = (
            _ORIG_STEP_CLEAN_ZERO(r2[0]),
            _ORIG_STEP_CLEAN_ZERO(r2[1]),
            _ORIG_STEP_CLEAN_ZERO(r2[2]),
        )
    return sup_unit, _ORIG_STEP_CLEAN_ZERO(sz)


def _a219_compute_adapter_reasons(
    *,
    arch_curve_verified: bool,
    superior_axis_from_volume: bool,
    slab_half_width_assumed: bool,
    site_checks_present: bool,
    site_measurements_verified: bool,
) -> Tuple[str, ...]:
    reasons: List[str] = []
    if not arch_curve_verified:
        reasons.append(_a219_REASON_ARCH_UNVERIFIED)
    if superior_axis_from_volume:
        reasons.append(_a219_REASON_SUP_FROM_VOLUME)
    if slab_half_width_assumed:
        reasons.append(_a219_REASON_SLAB_ASSUMED)
    if not site_checks_present:
        reasons.append(_a219_REASON_SITES_ABSENT)
    elif not site_measurements_verified:
        reasons.append(_a219_REASON_SITES_UNVERIFIED)
    return tuple(reasons)


def _a219_compute_effective_verdict(
    upstream_status: str,
    upstream_reasons: Tuple[str, ...],
    adapter_reasons: Tuple[str, ...],
) -> Tuple[str, bool, Tuple[str, ...]]:
    combined = tuple(dict.fromkeys(upstream_reasons + adapter_reasons))
    if upstream_status == "FAIL":
        return "FAIL", False, combined
    if upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        return "UNKNOWN", False, combined
    return "PASS", True, ()


def _a219_parse_site_checks(
    site_checks: Optional[Sequence[Any]],
    *,
    site_measurements_verified: bool,
) -> Tuple[Tuple[CprSliceSiteCheckSpec, ...], bool]:
    if site_checks is None:
        if site_measurements_verified:
            raise CprDistortionStepError("site_checks: VERIFIED_SITE_CHECKS_REQUIRED")
        return (), False

    if type(site_checks) not in (list, tuple):
        raise CprDistortionStepError("site_checks: INVALID_SITE_CHECKS_TYPE")
    if len(site_checks) > _a219_MAX_ADAPTER_SITES:
        raise CprDistortionStepError("site_checks: TOO_MANY_SITE_CHECKS")
    if len(site_checks) == 0:
        if site_measurements_verified:
            raise CprDistortionStepError("site_checks: VERIFIED_SITE_CHECKS_REQUIRED")
        return (), False

    parsed: List[CprSliceSiteCheckSpec] = []
    seen_keys: Set[str] = set()
    for idx, entry in enumerate(site_checks):
        etype = type(entry)
        if etype is _ORIG_SITE_SPEC:
            try:
                raw_sc = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                    entry,
                    _SITE_SPEC_FIELDS,
                    label=f"site_checks[{idx}]",
                    expected_type=_ORIG_SITE_SPEC,
                )
            except _a219_PHI_GUARD_ERR:
                raise CprDistortionStepError("site_checks: INVALID_SITE_SPEC") from None
            sid = _ORIG_STEP_GUARD_ID(raw_sc["site_id"], "site_id")
            sp = _a219_coerce_vec3(raw_sc["site_point_lps"], "site_point_lps")
            st = _a219_coerce_vec3(raw_sc["local_ridge_tangent_lps"], "local_ridge_tangent_lps")
            sw = _a219_coerce_positive_float(
                raw_sc["measured_buccolingual_width_mm"],
                "measured_buccolingual_width_mm",
            )
        elif etype is dict:
            if not all(type(k) is str for k in entry) or set(entry.keys()) != _SITE_SPEC_FIELDS:
                raise CprDistortionStepError("site_checks: INVALID_SITE_DICT_KEYS")
            sid = _ORIG_STEP_GUARD_ID(entry["site_id"], "site_id")
            sp = _a219_coerce_vec3(entry["site_point_lps"], "site_point_lps")
            st = _a219_coerce_vec3(entry["local_ridge_tangent_lps"], "local_ridge_tangent_lps")
            sw = _a219_coerce_positive_float(
                entry["measured_buccolingual_width_mm"],
                "measured_buccolingual_width_mm",
            )
        else:
            raise CprDistortionStepError("site_checks: INVALID_SITE_CHECK_ENTRY")

        skey = _ORIG_STEP_NORM_ID_KEY(sid)
        if skey in seen_keys:
            raise CprDistortionStepError("site_checks: DUPLICATE_SITE_ID")
        seen_keys.add(skey)

        try:
            spec = _ORIG_SITE_SPEC(
                site_id=sid,
                site_point_lps=sp,
                local_ridge_tangent_lps=st,
                measured_buccolingual_width_mm=sw,
            )
        except (_a219_QC_ERR, _a219_PHI_GUARD_ERR, ValueError, TypeError, ArithmeticError):
            raise CprDistortionStepError("site_checks: INVALID_SITE_SPEC") from None
        parsed.append(spec)

    return tuple(parsed), True


def evaluate_chairside_cpr_distortion_qc(
    arch_curve: Any,
    *,
    site_checks: Optional[Sequence[Any]] = None,
    superior_axis_lps: Optional[Any] = None,
    volume_affine_lps: Optional[Any] = None,
    half_slab_width_mm: Optional[float] = None,
    slice_thickness_mm: Optional[float] = None,
    arch_curve_verified: bool = False,
    site_measurements_verified: bool = False,
    preset_path: Optional[Union[_a219_Path, str, _a219_os_mod.PathLike]] = None,
    case_tag: str = "pano_step2_cpr",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-157 CPR curvature & obliquity distortion QC.

    - Calls pinned module integrity and read-only ``ReviewGraph`` validators at entry.
    - Accepts ``CprArchCurveSpec``, plain curve ``dict``, ``ivn.pano.ArchCurve``, or
      3..1024 3D ``CBCT_LPS`` control points (pure stdlib with duck-typed NumPy support).
    - Enforces Rule-5 downgrades (``PASS -> UNKNOWN``) whenever arch tracing, superior
      axis provenance, slab half-width, or oblique site measurements are unverified or
      assumed, while preserving upstream ``FAIL`` verdicts verbatim.
    - Never mutates ``review_graph`` and fails closed with static zero-echo errors.
    """
    _ORIG_STEP_ASSERT_NOT_MONKEYPATCHED()

    if type(arch_curve_verified) is not bool:
        raise CprDistortionStepError("arch_curve_verified: INVALID_BOOL")
    if type(site_measurements_verified) is not bool:
        raise CprDistortionStepError("site_measurements_verified: INVALID_BOOL")

    clean_case_tag = _ORIG_STEP_GUARD_ID(case_tag, "case_tag")
    _ORIG_INSPECT_REVIEW_GRAPH(review_graph)

    preset = load_cpr_distortion_qc_preset(preset_path)

    # Validate optional superior_axis_lps / volume_affine_lps upfront.
    explicit_sup_unit: Optional[Tuple[float, float, float]] = None
    if superior_axis_lps is not None:
        raw_sup = _a219_coerce_vec3(superior_axis_lps, "superior_axis_lps")
        explicit_sup_unit = _ORIG_STEP_SAFE_UNIT3(raw_sup, "superior_axis_lps")

    affine_sup_unit: Optional[Tuple[float, float, float]] = None
    affine_sz: Optional[float] = None
    if volume_affine_lps is not None:
        affine_sup_unit, affine_sz = _a219_validate_volume_affine_lps(volume_affine_lps)

    if explicit_sup_unit is not None and affine_sup_unit is not None:
        if 1.0 - abs(_ORIG_STEP_DOT3(explicit_sup_unit, affine_sup_unit)) > 1e-4:
            raise CprDistortionStepError("superior_axis_lps: INCONSISTENT_SUPERIOR_AXIS")

    # Parse arch_curve into a validated CprArchCurveSpec and provenance flags.
    atype = type(arch_curve)
    is_full_curve = False
    arch_input_kind: str
    curve_spec: CprArchCurveSpec
    superior_axis_from_volume = False
    slab_half_width_assumed = False
    slice_thickness_source: str

    if atype is _ORIG_CURVE_SPEC:
        try:
            raw_cs = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
                arch_curve,
                _CURVE_SPEC_FIELDS,
                label="arch_curve",
                expected_type=_ORIG_CURVE_SPEC,
            )
        except _a219_PHI_GUARD_ERR:
            raise CprDistortionStepError("arch_curve: INVALID_CURVE_SPEC") from None
        cid = _ORIG_STEP_GUARD_ID(raw_cs["curve_id"], "arch_curve.curve_id")
        pts = _a219_coerce_control_points(raw_cs["control_points_lps"])
        sup_raw = _a219_coerce_vec3(raw_cs["superior_axis_lps"], "arch_curve.superior_axis_lps")
        sup_u = _ORIG_STEP_SAFE_UNIT3(sup_raw, "arch_curve.superior_axis_lps")
        half_w = _a219_coerce_positive_float(raw_cs["half_slab_width_mm"], "arch_curve.half_slab_width_mm")
        thick = _a219_coerce_positive_float(raw_cs["slice_thickness_mm"], "arch_curve.slice_thickness_mm")
        try:
            curve_spec = _ORIG_CURVE_SPEC(
                curve_id=cid,
                control_points_lps=pts,
                superior_axis_lps=sup_raw,
                half_slab_width_mm=half_w,
                slice_thickness_mm=thick,
            )
        except (_a219_QC_ERR, _a219_PHI_GUARD_ERR, ValueError, TypeError, ArithmeticError):
            raise CprDistortionStepError("arch_curve: INVALID_CURVE_GEOMETRY") from None
        is_full_curve = True
        arch_input_kind = "curve_spec"
        slice_thickness_source = "explicit_curve_spec"
    elif atype is dict:
        if not all(type(k) is str for k in arch_curve) or set(arch_curve.keys()) != _CURVE_SPEC_FIELDS:
            raise CprDistortionStepError("arch_curve: INVALID_CURVE_DICT_KEYS")
        cid = _ORIG_STEP_GUARD_ID(arch_curve["curve_id"], "arch_curve.curve_id")
        pts = _a219_coerce_control_points(arch_curve["control_points_lps"])
        sup_raw = _a219_coerce_vec3(arch_curve["superior_axis_lps"], "arch_curve.superior_axis_lps")
        sup_u = _ORIG_STEP_SAFE_UNIT3(sup_raw, "arch_curve.superior_axis_lps")
        half_w = _a219_coerce_positive_float(
            arch_curve["half_slab_width_mm"], "arch_curve.half_slab_width_mm"
        )
        thick = _a219_coerce_positive_float(
            arch_curve["slice_thickness_mm"], "arch_curve.slice_thickness_mm"
        )
        try:
            curve_spec = _ORIG_CURVE_SPEC(
                curve_id=cid,
                control_points_lps=pts,
                superior_axis_lps=sup_raw,
                half_slab_width_mm=half_w,
                slice_thickness_mm=thick,
            )
        except (_a219_QC_ERR, _a219_PHI_GUARD_ERR, ValueError, TypeError, ArithmeticError):
            raise CprDistortionStepError("arch_curve: INVALID_CURVE_GEOMETRY") from None
        is_full_curve = True
        arch_input_kind = "curve_dict"
        slice_thickness_source = "explicit_curve_spec"
    else:
        if atype.__module__ == "ivn.pano" and atype.__name__ == "ArchCurve":
            if getattr(arch_curve, "frame", None) != "CBCT_LPS":
                raise CprDistortionStepError("arch_curve: INVALID_ARCH_CURVE_FRAME")
            pts = _a219_coerce_control_points(getattr(arch_curve, "control_points_lps", None))
            jaw_val = getattr(arch_curve, "arch_jaw", None)
            if type(jaw_val) is str and jaw_val in ("upper", "lower", "combined"):
                cid = f"ARCH_{jaw_val.upper()}"
            else:
                cid = "ARCH_CURVE_01"
            arch_input_kind = "pano_arch_curve"
        elif atype in (list, tuple) or (
            atype.__module__ == "numpy" and atype.__name__ == "ndarray"
        ):
            pts = _a219_coerce_control_points(arch_curve)
            cid = "ARCH_CURVE_01"
            arch_input_kind = "control_points"
        else:
            raise CprDistortionStepError("arch_curve: INVALID_ARCH_CURVE_TYPE")

        if explicit_sup_unit is not None:
            resolved_sup = explicit_sup_unit
            superior_axis_from_volume = False
        elif affine_sup_unit is not None:
            # Opus 219-3: volume k-axis cannot satisfy arch_curve_verified=True.
            if arch_curve_verified:
                raise CprDistortionStepError(
                    "superior_axis_lps: EXPLICIT_SUPERIOR_AXIS_REQUIRED_WHEN_VERIFIED"
                )
            resolved_sup = affine_sup_unit
            superior_axis_from_volume = True
        else:
            raise CprDistortionStepError("superior_axis_lps: MISSING_SUPERIOR_AXIS_OR_AFFINE")

        if half_slab_width_mm is None:
            if arch_curve_verified:
                raise CprDistortionStepError(
                    "half_slab_width_mm: EXPLICIT_SLAB_WIDTH_REQUIRED_WHEN_VERIFIED"
                )
            resolved_half_slab = preset.assumed_half_slab_width_mm
            slab_half_width_assumed = True
        else:
            resolved_half_slab = _a219_coerce_positive_float(
                half_slab_width_mm, "half_slab_width_mm", max_value=1000.0
            )
            slab_half_width_assumed = False

        if slice_thickness_mm is not None:
            resolved_thick = _a219_coerce_positive_float(
                slice_thickness_mm, "slice_thickness_mm", max_value=100.0
            )
            slice_thickness_source = "explicit"
        elif affine_sz is not None:
            resolved_thick = affine_sz
            slice_thickness_source = "volume_affine_spacing"
        else:
            resolved_thick = preset.assumed_slice_thickness_mm
            slice_thickness_source = "preset_assumed"

        try:
            curve_spec = _ORIG_CURVE_SPEC(
                curve_id=cid,
                control_points_lps=pts,
                superior_axis_lps=resolved_sup,
                half_slab_width_mm=resolved_half_slab,
                slice_thickness_mm=resolved_thick,
            )
        except (_a219_QC_ERR, _a219_PHI_GUARD_ERR, ValueError, TypeError, ArithmeticError):
            raise CprDistortionStepError("arch_curve: INVALID_CURVE_GEOMETRY") from None
        sup_u = resolved_sup

    if is_full_curve:
        if explicit_sup_unit is not None and (1.0 - abs(_ORIG_STEP_DOT3(sup_u, explicit_sup_unit)) > 1e-4):
            raise CprDistortionStepError("superior_axis_lps: INCONSISTENT_SUPERIOR_AXIS")
        if affine_sup_unit is not None and (1.0 - abs(_ORIG_STEP_DOT3(sup_u, affine_sup_unit)) > 1e-4):
            raise CprDistortionStepError("superior_axis_lps: INCONSISTENT_SUPERIOR_AXIS")
        if half_slab_width_mm is not None:
            chk_half = _a219_coerce_positive_float(
                half_slab_width_mm, "half_slab_width_mm", max_value=1000.0
            )
            if abs(chk_half - curve_spec.half_slab_width_mm) > 1e-9 * max(1.0, abs(curve_spec.half_slab_width_mm)):
                raise CprDistortionStepError("half_slab_width_mm: CONFLICTING_SLAB_WIDTH")
        if slice_thickness_mm is not None:
            chk_thick = _a219_coerce_positive_float(
                slice_thickness_mm, "slice_thickness_mm", max_value=100.0
            )
            if abs(chk_thick - curve_spec.slice_thickness_mm) > 1e-9 * max(1.0, abs(curve_spec.slice_thickness_mm)):
                raise CprDistortionStepError("slice_thickness_mm: CONFLICTING_SLICE_THICKNESS")

    resolved_sites, site_checks_present = _a219_parse_site_checks(
        site_checks, site_measurements_verified=site_measurements_verified
    )

    try:
        qc = _ORIG_EVALUATE_QC(
            curve_spec,
            site_checks=resolved_sites,
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except (_a219_QC_ERR, _a219_PHI_GUARD_ERR, ValueError, TypeError, ArithmeticError):
        raise CprDistortionStepError("cpr_distortion_qc: EVALUATION_FAILED") from None

    diag = _ORIG_CPR_DISTORTION_DIAGNOSTICS(qc, case_tag=clean_case_tag, review_graph=review_graph)

    upstream_status = str(diag["status"])
    upstream_reasons = tuple(diag["failure_reasons"])
    adapter_reasons = _a219_compute_adapter_reasons(
        arch_curve_verified=arch_curve_verified,
        superior_axis_from_volume=superior_axis_from_volume,
        slab_half_width_assumed=slab_half_width_assumed,
        site_checks_present=site_checks_present,
        site_measurements_verified=site_measurements_verified,
    )
    effective_status, effective_passed, effective_failure_reasons = _a219_compute_effective_verdict(
        upstream_status, upstream_reasons, adapter_reasons
    )

    return {
        "qc": qc,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "passed": effective_passed,
        "adapter_reasons": adapter_reasons,
        "failure_reasons": effective_failure_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "frame": "CBCT_LPS",
        "units": "mm",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "arch_input_kind": arch_input_kind,
        "arch_curve_verified": arch_curve_verified,
        "superior_axis_from_volume": superior_axis_from_volume,
        "slab_half_width_assumed": slab_half_width_assumed,
        "site_checks_present": site_checks_present,
        "site_measurements_verified": site_measurements_verified,
        "half_slab_width_mm": float(curve_spec.half_slab_width_mm),
        "slice_thickness_mm": float(curve_spec.slice_thickness_mm),
        "slice_thickness_source": slice_thickness_source,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a219_is_valid_nonneg_float(value: object) -> bool:
    return type(value) is float and _ORIG_MATH_ISFINITE(value) and value >= 0.0


def _a219_is_valid_pos_float(value: object) -> bool:
    return type(value) is float and _ORIG_MATH_ISFINITE(value) and value > 0.0


def format_cpr_distortion_qc_status(
    bundle: Optional[_a219_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format tamper-evident 3-line Vietnamese chairside status for CPR distortion QC.

    - Independently re-verifies governance flags, upstream diagnostics invariants,
      attestation-vs-assumption consistency, recomputed ``adapter_reasons``, and Rule-5
      verdict precedence.
    - Enforces F06/PHI hygiene on every output line (zero slashes, zero micro symbols,
      passes ``validate_clean_identifier(..., allow_dicom_geometry_keys=False)``).
    - Fails closed to static 1-line ``UNKNOWN (QC_UNAVAILABLE)`` on any error or tamper.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a219_Mapping):
        return _a219_UNKNOWN_QC_STATUS

    diag = bundle.get("diagnostics")
    upstream_status = bundle.get("upstream_status")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    bundle_failure_reasons = bundle.get("failure_reasons")
    preset_id = bundle.get("preset_id")
    preset_source = bundle.get("preset_source")
    frame = bundle.get("frame")
    units = bundle.get("units")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_confirm = bundle.get("requires_doctor_confirmation")
    arch_input_kind = bundle.get("arch_input_kind")
    arch_curve_verified = bundle.get("arch_curve_verified")
    superior_axis_from_volume = bundle.get("superior_axis_from_volume")
    slab_half_width_assumed = bundle.get("slab_half_width_assumed")
    site_checks_present = bundle.get("site_checks_present")
    site_measurements_verified = bundle.get("site_measurements_verified")
    half_slab_w = bundle.get("half_slab_width_mm")
    slice_thick = bundle.get("slice_thickness_mm")
    slice_thick_src = bundle.get("slice_thickness_source")
    disclaimer_vi = bundle.get("disclaimer_vi")

    if (
        type(diag) is not dict
        or type(upstream_status) is not str
        or upstream_status not in ("PASS", "FAIL")
        or type(bundle_status) is not str
        or bundle_status not in ("PASS", "FAIL", "UNKNOWN")
        or type(bundle_passed) is not bool
        or not isinstance(bundle_adapter_reasons, (list, tuple))
        or not isinstance(bundle_failure_reasons, (list, tuple))
        or not _a219_is_valid_preset_token(preset_id)
        or type(preset_source) is not str
        or preset_source not in _a219_ALLOWED_PRESET_SOURCES
        or type(frame) is not str
        or frame != "CBCT_LPS"
        or type(units) is not str
        or units != "mm"
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or req_confirm is not True
        or type(arch_input_kind) is not str
        or arch_input_kind not in _a219_ALLOWED_ARCH_INPUT_KINDS
        or type(arch_curve_verified) is not bool
        or type(superior_axis_from_volume) is not bool
        or type(slab_half_width_assumed) is not bool
        or type(site_checks_present) is not bool
        or type(site_measurements_verified) is not bool
        or not _a219_is_valid_pos_float(half_slab_w)
        or not _a219_is_valid_pos_float(slice_thick)
        or type(slice_thick_src) is not str
        or slice_thick_src not in _a219_ALLOWED_SLICE_THICKNESS_SOURCES
    ):
        return _a219_UNKNOWN_QC_STATUS

    # Validate disclaimer & preset_id against F06/PHI guard.
    try:
        _a219_validate_disclaimer(disclaimer_vi)
        _ORIG_VALIDATE_CLEAN_IDENTIFIER(
            preset_id,
            field_name="preset_id",
            ascii_only=True,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except (CprDistortionStepError, _a219_PHI_GUARD_ERR):
        return _a219_UNKNOWN_QC_STATUS

    # Re-verify attestation vs assumption consistency (X-4 / 219-3 / X-D).
    if arch_curve_verified and (superior_axis_from_volume or slab_half_width_assumed):
        return _a219_UNKNOWN_QC_STATUS
    if site_measurements_verified and not site_checks_present:
        return _a219_UNKNOWN_QC_STATUS

    # Re-verify upstream diagnostics invariants.
    if (
        diag.get("diagnostics_kind") != "cpr_arch_curvature_and_obliquity_distortion_qc"
        or diag.get("frame") != "CBCT_LPS"
        or diag.get("units") != "mm"
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
        or diag.get("not_for_clinical_use") is not True
        or diag.get("review_graph_mutated") is not False
        or diag.get("n_curves") != 1
    ):
        return _a219_UNKNOWN_QC_STATUS

    diag_status = diag.get("status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("failure_reasons")
    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL")
        or diag_status != upstream_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or not isinstance(diag_reasons, (list, tuple))
        or any(type(r) is not str or r not in _ALLOWED_REASONS_SET for r in diag_reasons)
    ):
        return _a219_UNKNOWN_QC_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (
        diag_status == "FAIL" and len(diag_reasons) == 0
    ):
        return _a219_UNKNOWN_QC_STATUS

    curves = diag.get("curves")
    if type(curves) is not list or len(curves) != 1 or type(curves[0]) is not dict:
        return _a219_UNKNOWN_QC_STATUS
    curve0 = curves[0]
    n_sites = curve0.get("n_sites")
    if (
        curve0.get("status") != diag_status
        or curve0.get("passed") is not diag_passed
        or type(curve0.get("failure_reasons")) is not list
        or tuple(curve0["failure_reasons"]) != tuple(diag_reasons)
        or type(n_sites) is not int
        or n_sites < 0
        or (n_sites > 0) is not site_checks_present
        or curve0.get("slice_thickness_role") != "informational_metadata"
        or not _a219_is_valid_pos_float(curve0.get("half_slab_width_mm"))
        or not _a219_is_valid_pos_float(curve0.get("slice_thickness_mm"))
        or abs(curve0["half_slab_width_mm"] - half_slab_w) > 1e-9 * max(1.0, abs(half_slab_w))
        or abs(curve0["slice_thickness_mm"] - slice_thick) > 1e-9 * max(1.0, abs(slice_thick))
    ):
        return _a219_UNKNOWN_QC_STATUS

    # Independently recompute adapter_reasons & Rule-5 verdict (X-D / X-5).
    expected_adapter_reasons = _a219_compute_adapter_reasons(
        arch_curve_verified=arch_curve_verified,
        superior_axis_from_volume=superior_axis_from_volume,
        slab_half_width_assumed=slab_half_width_assumed,
        site_checks_present=site_checks_present,
        site_measurements_verified=site_measurements_verified,
    )
    expected_status, expected_passed, expected_failure_reasons = _a219_compute_effective_verdict(
        diag_status, tuple(diag_reasons), expected_adapter_reasons
    )

    if (
        any(type(r) is not str or r not in _a219_ALLOWED_ADAPTER_REASONS for r in bundle_adapter_reasons)
        or any(
            type(r) is not str or (r not in _ALLOWED_REASONS_SET and r not in _a219_ALLOWED_ADAPTER_REASONS)
            for r in bundle_failure_reasons
        )
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
        or bundle_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_failure_reasons) != expected_failure_reasons
    ):
        return _a219_UNKNOWN_QC_STATUS

    summary = diag.get("summary")
    if type(summary) is not dict:
        return _a219_UNKNOWN_QC_STATUS

    min_r = summary.get("min_radius_of_curvature_mm")
    caustic_r = summary.get("caustic_safety_ratio")
    max_kink = summary.get("max_arch_kink_angle_deg")
    max_oop = summary.get("max_out_of_plane_deviation_mm")
    max_obliq = summary.get("max_slice_obliquity_deg")
    max_exag = summary.get("max_width_exaggeration_pct")
    arch_len = summary.get("min_total_arch_length_mm")
    any_self_x = summary.get("any_curve_self_intersects")

    if (
        type(any_self_x) is not bool
        or (min_r is None) != (caustic_r is None)
        or (min_r is not None and not _a219_is_valid_nonneg_float(min_r))
        or (caustic_r is not None and not _a219_is_valid_nonneg_float(caustic_r))
        or not _a219_is_valid_nonneg_float(max_kink)
        or not _a219_is_valid_nonneg_float(max_oop)
        or not _a219_is_valid_pos_float(arch_len)
    ):
        return _a219_UNKNOWN_QC_STATUS

    if site_checks_present:
        if not _a219_is_valid_nonneg_float(max_obliq):
            return _a219_UNKNOWN_QC_STATUS
        if max_exag is not None and not _a219_is_valid_nonneg_float(max_exag):
            return _a219_UNKNOWN_QC_STATUS
    else:
        if max_obliq is not None or max_exag is not None:
            return _a219_UNKNOWN_QC_STATUS

    # Line 1: FROZEN per Opus X-A (never put "anh" next to "dang").
    status_badge = (
        f"UNKNOWN ({expected_adapter_reasons[0]})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"QC biến dạng độ cong và độ xiên lát cắt CPR: {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    min_r_phrase = "thẳng (không cong)" if min_r is None else f"{min_r:.2f} mm"
    caustic_phrase = "không áp dụng" if caustic_r is None else f"{caustic_r:.2f}"
    if site_checks_present:
        exag_phrase = "kỳ dị (90 độ)" if max_exag is None else f"{max_exag:.1f}%"
        site_metrics_suffix = (
            f" · Độ xiên lát cắt lớn nhất: {max_obliq:.1f} độ"
            f" · Phóng đại bề rộng: {exag_phrase}"
        )
    else:
        site_metrics_suffix = ""
    reasons_suffix = (
        f" · Lý do: {', '.join(expected_failure_reasons)}" if expected_failure_reasons else ""
    )
    line2 = (
        f"Bán kính cong nhỏ nhất: {min_r_phrase} · "
        f"Tỷ lệ an toàn tụ quang: {caustic_phrase} · "
        f"Góc gập lớn nhất: {max_kink:.1f} độ · "
        f"Lệch ngoài mặt phẳng: {max_oop:.2f} mm · "
        f"Chiều dài cung: {arch_len:.1f} mm"
        f"{site_metrics_suffix}{reasons_suffix}"
    )

    slab_note = "giả định mặc định" if slab_half_width_assumed else "chỉ định"
    axis_note = (
        "trục trên-dưới suy từ trục k của ma trận thể tích (chưa xác nhận trục giải phẫu)"
        if superior_axis_from_volume
        else "trục trên-dưới cung cấp trực tiếp"
    )
    arch_note = (
        "đường cung đã đánh dấu xác nhận"
        if arch_curve_verified
        else "đường cung chưa bác sĩ xác nhận"
    )
    if not site_checks_present:
        site_note = "chưa có điểm kiểm tra độ xiên lát cắt"
    elif site_measurements_verified:
        site_note = "đo đạc điểm kiểm tra đã đánh dấu xác nhận"
    else:
        site_note = "đo đạc điểm kiểm tra chưa xác nhận"
    line3 = (
        f"Giả định: nửa bề rộng dải CPR {half_slab_w:.1f} mm ({slab_note}), "
        f"bề dày lát cắt {slice_thick:.2f} mm (thông tin tái tạo, không khóa ngưỡng), "
        f"{axis_note}, {arch_note}, {site_note} — cần bác sĩ xác nhận."
    )

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a219_UNKNOWN_QC_STATUS
        try:
            _ORIG_VALIDATE_CLEAN_IDENTIFIER(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a219_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a219_PHI_GUARD_ERR:
            return _a219_UNKNOWN_QC_STATUS

    return "\n".join(lines)
