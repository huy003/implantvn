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
