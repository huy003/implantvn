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
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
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
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import Artifact, ReviewGraph

__all__ = [
    "CprDistortionStepError",
    "cpr_distortion_diagnostics",
]

# Module-load bindings so post-import monkeypatching cannot weaken checks.
_ORIG_VALIDATE_CLEAN_IDENTIFIER = validate_clean_identifier
_ORIG_VALIDATE_CLEAN_NESTED_PAYLOAD = validate_clean_nested_payload
_ORIG_VALIDATE_STRICT_DATACLASS_DICT = validate_strict_dataclass_dict
_ORIG_VALIDATE_CLOSED_FAILURE_REASONS = validate_closed_failure_reasons
_ORIG_JSON_DUMPS = json.dumps
_ORIG_UNICODE_NORMALIZE = unicodedata.normalize

_ORIG_REVIEW_GRAPH = ReviewGraph
_ORIG_ARTIFACT = Artifact
_ORIG_CURVE_SPEC = CprArchCurveSpec
_ORIG_SITE_SPEC = CprSliceSiteCheckSpec
_ORIG_THRESHOLDS = CprDistortionThresholds
_ORIG_SITE_RESULT = CprSliceSiteResult
_ORIG_QC_CLASS = CprDistortionQC
_ORIG_QC_VALIDATE = CprDistortionQC.validate
_ORIG_EVALUATE_QC = evaluate_cpr_distortion_qc
_ORIG_COMPUTE_CPR_METRICS = getattr(_cpr_mod, "_compute_cpr_metrics")
_ORIG_SAFE_UNIT3 = getattr(_cpr_mod, "_safe_unit3")
_ORIG_ORTHONORMAL_BASIS = getattr(_cpr_mod, "_orthonormal_occlusal_basis")
_ORIG_VALIDATE_CURVE_GEOM = getattr(_cpr_mod, "_validate_curve_geometry_inputs")
_ORIG_SEGMENTS_INTERSECT = getattr(_cpr_mod, "_segments_intersect_2d")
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
_FOLDBACK_DOT_LIMIT = -1.0 + 1e-12
_INTERSECT_PARAM_EPS = 1e-12
_TIE_REL_EPS = 1e-9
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
        return _ORIG_VALIDATE_CLEAN_IDENTIFIER(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise CprDistortionStepError(str(exc)) from None


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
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
    if not math.isfinite(scale) or scale == 0.0:
        raise CprDistortionStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise CprDistortionStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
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
    e1 = _safe_unit3(_cross3(ref, u_sup), "occlusal_basis_e1")
    e2 = _safe_unit3(_cross3(u_sup, e1), "occlusal_basis_e2")
    return (e1, e2)


def _segments_intersect_2d(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
) -> bool:
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    l1 = math.hypot(rx, ry)
    l2 = math.hypot(sx, sy)
    if not (math.isfinite(l1) and math.isfinite(l2)) or l1 <= _DEGENERATE_SEG_EPS or l2 <= _DEGENERATE_SEG_EPS:
        raise CprDistortionStepError("control_points_lps: DEGENERATE_OCCLUSAL_SEGMENT")

    mx1, my1 = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    mx2, my2 = 0.5 * (c[0] + d[0]), 0.5 * (c[1] + d[1])
    sum_half = 0.5 * (l1 + l2)
    if math.hypot(mx2 - mx1, my2 - my1) > sum_half + _TIE_REL_EPS * max(1.0, sum_half):
        return False

    u1x, u1y = rx / l1, ry / l1
    u2x, u2y = sx / l2, sy / l2
    denom_unit = u1x * u2y - u1y * u2x
    qx, qy = c[0] - a[0], c[1] - a[1]

    if abs(denom_unit) > _INTERSECT_PARAM_EPS:
        t = ((qx / l1) * u2y - (qy / l1) * u2x) / denom_unit
        u = ((qx / l2) * u1y - (qy / l2) * u1x) / denom_unit
        return (
            -_INTERSECT_PARAM_EPS <= t <= 1.0 + _INTERSECT_PARAM_EPS
            and -_INTERSECT_PARAM_EPS <= u <= 1.0 + _INTERSECT_PARAM_EPS
        )

    perp = abs(qx * u1y - qy * u1x)
    max_len = max(l1, l2)
    if perp > _INTERSECT_PARAM_EPS * max(1.0, max_len):
        return False

    t_c = (qx * u1x + qy * u1y) / l1
    t_d = ((d[0] - a[0]) * u1x + (d[1] - a[1]) * u1y) / l1
    lo = min(t_c, t_d)
    hi = max(t_c, t_d)
    return max(lo, 0.0) <= min(hi, 1.0) + _INTERSECT_PARAM_EPS


def _assert_not_monkeypatched() -> None:
    """Fail closed if any dependency guard, engine function, or stdlib serializer was patched."""
    if (
        getattr(_phi_guard_mod, "validate_clean_identifier", None) is not _ORIG_VALIDATE_CLEAN_IDENTIFIER
        or getattr(_phi_guard_mod, "validate_clean_nested_payload", None) is not _ORIG_VALIDATE_CLEAN_NESTED_PAYLOAD
        or getattr(_phi_guard_mod, "validate_strict_dataclass_dict", None) is not _ORIG_VALIDATE_STRICT_DATACLASS_DICT
        or getattr(_phi_guard_mod, "validate_closed_failure_reasons", None) is not _ORIG_VALIDATE_CLOSED_FAILURE_REASONS
        or getattr(json, "dumps", None) is not _ORIG_JSON_DUMPS
        or getattr(unicodedata, "normalize", None) is not _ORIG_UNICODE_NORMALIZE
        or getattr(_review_mod, "ReviewGraph", None) is not _ORIG_REVIEW_GRAPH
        or getattr(_review_mod, "Artifact", None) is not _ORIG_ARTIFACT
        or getattr(_cpr_mod, "CprArchCurveSpec", None) is not _ORIG_CURVE_SPEC
        or getattr(_cpr_mod, "CprSliceSiteCheckSpec", None) is not _ORIG_SITE_SPEC
        or getattr(_cpr_mod, "CprDistortionThresholds", None) is not _ORIG_THRESHOLDS
        or getattr(_cpr_mod, "CprSliceSiteResult", None) is not _ORIG_SITE_RESULT
        or getattr(_cpr_mod, "CprDistortionQC", None) is not _ORIG_QC_CLASS
        or getattr(_ORIG_QC_CLASS, "validate", None) is not _ORIG_QC_VALIDATE
        or getattr(_cpr_mod, "evaluate_cpr_distortion_qc", None) is not _ORIG_EVALUATE_QC
        or getattr(_cpr_mod, "_compute_cpr_metrics", None) is not _ORIG_COMPUTE_CPR_METRICS
        or getattr(_cpr_mod, "_safe_unit3", None) is not _ORIG_SAFE_UNIT3
        or getattr(_cpr_mod, "_orthonormal_occlusal_basis", None) is not _ORIG_ORTHONORMAL_BASIS
        or getattr(_cpr_mod, "_validate_curve_geometry_inputs", None) is not _ORIG_VALIDATE_CURVE_GEOM
        or getattr(_cpr_mod, "_segments_intersect_2d", None) is not _ORIG_SEGMENTS_INTERSECT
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
        for attr in ("a", "log"):
            if attr in cls_dict:
                attr_obj = cls_dict[attr]
                if hasattr(attr_obj, "__get__") or hasattr(attr_obj, "__set__") or hasattr(attr_obj, "__delete__"):
                    raise CprDistortionStepError("review_graph: INVALID_DESCRIPTOR")

    try:
        raw_rg = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise CprDistortionStepError("review_graph: INVALID_DICT") from None

    if type(raw_rg) is not dict:
        raise CprDistortionStepError("review_graph: INVALID_DICT")
    rg_keys = list(raw_rg.keys())
    if not all(type(k) is str for k in rg_keys) or set(rg_keys) != {"a", "log"}:
        raise CprDistortionStepError("review_graph: INVALID_DICT_KEYS")

    raw_a = raw_rg["a"]
    raw_log = raw_rg["log"]
    if type(raw_a) is not dict or type(raw_log) is not list:
        raise CprDistortionStepError("review_graph: INVALID_INTERNAL_CONTAINERS")

    for idx, (aid, art) in enumerate(raw_a.items()):
        if type(aid) is not str:
            raise CprDistortionStepError(f"review_graph.a[{idx}]: INVALID_KEY_TYPE")
        _guard_id(aid, f"review_graph.a[{idx}]")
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
    u_sup = _safe_unit3(sup, "superior_axis_lps")
    e1, e2 = _orthonormal_basis(u_sup)

    p0 = pts[0]
    rel0: List[Tuple[float, float, float]] = []
    for idx, p in enumerate(pts):
        dx, dy, dz = p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
            raise CprDistortionStepError("control_points_lps: RELATIVE_COORDINATE_OVERFLOW")
        if idx > 0:
            prev_p = pts[idx - 1]
            d3 = math.hypot(p[0] - prev_p[0], p[1] - prev_p[1], p[2] - prev_p[2])
            if not math.isfinite(d3) or d3 <= _DEGENERATE_SEG_EPS:
                raise CprDistortionStepError("control_points_lps: DUPLICATE_CONSECUTIVE_POINT")
        rel0.append((dx, dy, dz))

    inv_n = 1.0 / float(n_pts)
    cx = sum(v[0] for v in rel0) * inv_n
    cy = sum(v[1] for v in rel0) * inv_n
    cz = sum(v[2] for v in rel0) * inv_n
    centered = [(v[0] - cx, v[1] - cy, v[2] - cz) for v in rel0]

    q2d: List[Tuple[float, float]] = []
    max_oop = 0.0
    for c_vec in centered:
        h_val = abs(_dot3(c_vec, u_sup))
        if not math.isfinite(h_val):
            raise CprDistortionStepError("out_of_plane_deviation: NON_FINITE")
        if h_val > max_oop:
            max_oop = h_val
        qx = _dot3(c_vec, e1)
        qy = _dot3(c_vec, e2)
        if not (math.isfinite(qx) and math.isfinite(qy)):
            raise CprDistortionStepError("control_points_lps: NON_FINITE_PROJECTION")
        q2d.append((qx, qy))

    n_segs = n_pts - 1
    seg_vecs: List[Tuple[float, float]] = []
    seg_lens: List[float] = []
    seg_units: List[Tuple[float, float]] = []
    for i in range(n_segs):
        dx = q2d[i + 1][0] - q2d[i][0]
        dy = q2d[i + 1][1] - q2d[i][1]
        seg_len = math.hypot(dx, dy)
        if not math.isfinite(seg_len) or seg_len <= _DEGENERATE_SEG_EPS:
            raise CprDistortionStepError("control_points_lps: DEGENERATE_OCCLUSAL_SEGMENT")
        seg_vecs.append((dx, dy))
        seg_lens.append(seg_len)
        seg_units.append((dx / seg_len, dy / seg_len))

    seg_ratio = _clean_zero(max(seg_lens) / min(seg_lens))
    total_arch_len = _clean_zero(sum(seg_lens))

    curve_self_intersects = False
    max_kink_deg = 0.0
    min_radius: Optional[float] = None
    for i in range(1, n_pts - 1):
        ux, uy = seg_units[i - 1]
        vx, vy = seg_units[i]
        cross_uv = abs(ux * vy - uy * vx)
        dot_uv = ux * vx + uy * vy
        kink_deg = math.degrees(math.atan2(cross_uv, dot_uv))
        if kink_deg > max_kink_deg:
            max_kink_deg = kink_deg

        wx = q2d[i + 1][0] - q2d[i - 1][0]
        wy = q2d[i + 1][1] - q2d[i - 1][1]
        chord = math.hypot(wx, wy)
        if dot_uv <= _FOLDBACK_DOT_LIMIT or chord <= _DEGENERATE_SEG_EPS * max(seg_lens[i - 1], seg_lens[i]):
            curve_self_intersects = True
            min_radius = 0.0
        elif cross_uv > _COLLINEAR_CROSS_EPS:
            radius_i = chord / (2.0 * cross_uv)
            if not math.isfinite(radius_i):
                raise CprDistortionStepError("menger_radius: NON_FINITE")
            if min_radius is None or radius_i < min_radius:
                min_radius = radius_i

    if not curve_self_intersects:
        for i in range(n_segs - 2):
            a = q2d[i]
            b = q2d[i + 1]
            for j in range(i + 2, n_segs):
                if _segments_intersect_2d(a, b, q2d[j], q2d[j + 1]):
                    curve_self_intersects = True
                    break
            if curve_self_intersects:
                break

    caustic_ratio: Optional[float] = None
    if min_radius is not None:
        min_radius = _clean_zero(min_radius)
        caustic_ratio = _clean_zero(min_radius / half_w)

    ordered_sites = sorted(sites, key=lambda sc: (_norm_id_key(sc["site_id"]), sc["site_id"]))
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
        if not (math.isfinite(sqx) and math.isfinite(sqy)):
            raise CprDistortionStepError("site_point_lps: NON_FINITE_PROJECTION")

        proj_info: List[Tuple[float, int, float]] = []
        min_dist = math.inf
        for k in range(n_segs):
            ax, ay = q2d[k]
            dx, dy = seg_vecs[k]
            ux_k, uy_k = seg_units[k]
            t_raw = ((sqx - ax) * ux_k + (sqy - ay) * uy_k) / seg_lens[k]
            t_clamped = 0.0 if t_raw <= 0.0 else (1.0 if t_raw >= 1.0 else t_raw)
            px = ax + t_clamped * dx
            py = ay + t_clamped * dy
            dist_k = math.hypot(sqx - px, sqy - py)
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
                bx = u_prev[0] + u_next[0]
                by = u_prev[1] + u_next[1]
                b_norm = math.hypot(bx, by)
                if b_norm > _DEGENERATE_SEG_EPS:
                    candidate_tangents.append((k_idx, (bx / b_norm, by / b_norm)))
                else:
                    candidate_tangents.append((k_idx, u_prev))
                used_indices.add(k_idx)
                used_indices.add(k_idx + 1)
            else:
                candidate_tangents.append((k_idx, seg_units[k_idx]))
                used_indices.add(k_idx)

        r_hat = _safe_unit3(sc["local_ridge_tangent_lps"], "local_ridge_tangent_lps")
        chosen_seg_idx = candidate_tangents[0][0]
        chosen_theta = -1.0
        for cand_seg_idx, (tx2, ty2) in candidate_tangents:
            t_arch_3d = (
                tx2 * e1[0] + ty2 * e2[0],
                tx2 * e1[1] + ty2 * e2[1],
                tx2 * e1[2] + ty2 * e2[2],
            )
            t_arch_unit = _safe_unit3(t_arch_3d, "local_arch_tangent")
            cross_n = math.hypot(*_cross3(t_arch_unit, r_hat))
            abs_d = abs(_dot3(t_arch_unit, r_hat))
            theta_cand = math.atan2(cross_n, abs_d)
            if theta_cand > chosen_theta:
                chosen_theta = theta_cand
                chosen_seg_idx = cand_seg_idx

        obliq_deg = _clean_zero(math.degrees(chosen_theta))
        cos_theta = math.cos(chosen_theta)
        meas_w = sc["measured_buccolingual_width_mm"]
        if cos_theta <= _COS_SINGULAR_EPS:
            site_exag: Optional[float] = None
            true_w = 0.0
            any_singular_exag = True
        else:
            site_exag = _clean_zero(((1.0 / cos_theta) - 1.0) * 100.0)
            true_w = _clean_zero(meas_w * cos_theta)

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
    if min_radius is not None:
        assert caustic_ratio is not None
        if (
            min_radius <= half_w + _btol(half_w)
            or caustic_ratio < th["min_caustic_safety_ratio"] - _btol(th["min_caustic_safety_ratio"])
        ):
            reasons.append("CAUSTIC_SLICE_FOLDOVER_RISK")
    if max_kink_deg > th["max_arch_kink_angle_deg"] + _btol(th["max_arch_kink_angle_deg"]):
        reasons.append("ARCH_KINK_ANGLE_EXCEEDED")
    if max_oop > th["max_out_of_plane_deviation_mm"] + _btol(th["max_out_of_plane_deviation_mm"]):
        reasons.append("ARCH_OUT_OF_PLANE_WAVINESS_EXCEEDED")
    if max_obliq_deg is not None and (
        max_obliq_deg > th["max_slice_obliquity_deg"] + _btol(th["max_slice_obliquity_deg"])
    ):
        reasons.append("SLICE_OBLIQUITY_EXCEEDED")
    if any_singular_exag or (
        max_exag_pct is not None
        and max_exag_pct > th["max_width_exaggeration_pct"] + _btol(th["max_width_exaggeration_pct"])
    ):
        reasons.append("RIDGE_WIDTH_EXAGGERATION_EXCEEDED")
    if seg_ratio > th["max_segment_length_ratio"] + _btol(th["max_segment_length_ratio"]):
        reasons.append("SEGMENT_SAMPLING_NONUNIFORM")
    if total_arch_len < th["min_total_arch_length_mm"] - _btol(th["min_total_arch_length_mm"]):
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

    case_id = _guard_id(raw_qc["case_id"], f"{lbl}.case_id")

    try:
        raw_curve = _ORIG_VALIDATE_STRICT_DATACLASS_DICT(
            raw_qc["curve_spec"],
            _CURVE_SPEC_FIELDS,
            label=f"{lbl}.curve_spec",
            expected_type=_ORIG_CURVE_SPEC,
        )
    except PhiF06GuardError as exc:
        raise CprDistortionStepError(str(exc)) from None

    curve_id = _guard_id(raw_curve["curve_id"], f"{lbl}.curve_id")
    raw_pts = raw_curve["control_points_lps"]
    if type(raw_pts) is not tuple or not (3 <= len(raw_pts) <= _MAX_CONTROL_POINTS):
        raise CprDistortionStepError(f"{lbl}.control_points_lps: INVALID_TUPLE")
    pts = tuple(_req_vec3(p, f"{lbl}.control_points_lps[{i}]") for i, p in enumerate(raw_pts))
    sup = _req_vec3(raw_curve["superior_axis_lps"], f"{lbl}.superior_axis_lps")
    u_sup = _safe_unit3(sup, f"{lbl}.superior_axis_lps")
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
        sid = _guard_id(raw_sc["site_id"], f"{lbl}.site_checks[{s_idx}].site_id")
        skey = _norm_id_key(sid)
        if skey in seen_sids:
            raise CprDistortionStepError(f"{lbl}.site_checks: DUPLICATE_SITE_ID")
        seen_sids.add(skey)
        sp = _req_vec3(raw_sc["site_point_lps"], f"{lbl}.site_checks[{s_idx}].site_point_lps")
        st = _req_vec3(raw_sc["local_ridge_tangent_lps"], f"{lbl}.site_checks[{s_idx}].local_ridge_tangent_lps")
        _safe_unit3(st, f"{lbl}.site_checks[{s_idx}].local_ridge_tangent_lps")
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
    exp = _independent_recompute(pts, sup, half_w, sites_clean, th_clean)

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
            if not _fmatch(af, exp_v):
                raise CprDistortionStepError(f"{lbl}.{opt_key}: MISMATCH_RECOMPUTED")
            metrics_out[opt_key] = af

    for req_key in (
        "max_arch_kink_angle_deg",
        "max_out_of_plane_deviation_mm",
        "segment_length_ratio",
        "total_arch_length_mm",
    ):
        af = _req_float(raw_qc[req_key], f"{lbl}.{req_key}")
        if not _fmatch(af, exp[req_key]):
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
        sr_sid = _guard_id(raw_sr["site_id"], f"{lbl}.per_site[{s_idx}].site_id")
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
            if not _fmatch(av, exp_sr[fkey]):
                raise CprDistortionStepError(f"{lbl}.per_site[{s_idx}].{fkey}: MISMATCH_RECOMPUTED")
            row[fkey] = av
        actual_ex = raw_sr["width_exaggeration_pct"]
        if exp_sr["width_exaggeration_pct"] is None:
            if actual_ex is not None:
                raise CprDistortionStepError(f"{lbl}.per_site[{s_idx}].width_exaggeration_pct: MUST_BE_NONE")
            row["width_exaggeration_pct"] = None
        else:
            av_ex = _req_float(actual_ex, f"{lbl}.per_site[{s_idx}].width_exaggeration_pct")
            if not _fmatch(av_ex, exp_sr["width_exaggeration_pct"]):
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
    """
    _assert_not_monkeypatched()
    clean_case_tag = _guard_id(case_tag, "case_tag")
    artifact_count = _inspect_review_graph_readonly(review_graph)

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

    for idx, item in enumerate(items):
        entry, singular_flag = _verify_single_qc(item, idx)
        ckey = _norm_id_key(entry["curve_id"])
        if ckey in seen_curve_keys:
            raise CprDistortionStepError("qc_results: DUPLICATE_CURVE_ID")
        seen_curve_keys.add(ckey)
        if singular_flag:
            any_singular_exag_batch = True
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

    try:
        _ORIG_VALIDATE_CLEAN_NESTED_PAYLOAD(
            payload,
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
