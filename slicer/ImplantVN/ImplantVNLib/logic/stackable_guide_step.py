"""V2-140 (BSP-M6-06 / BSP-M7-08): Chairside 3D Slicer logic wrapper for Stackable Full-Arch
Bone-Reduction & Implant Guide Multi-Piece Registration Alignment, Stack-Height & Prosthetic
Conversion Clearance QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, and ``phi_free=True``.
- NEVER mutates ``review_graph``.
- Reuses canonical zero-echo guards directly from ``ivn.phi_f06_guard`` (zero duplicated regexes).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import unicodedata

import numpy as np

from ivn.frames import FrameError, assert_rigid
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
import ivn.review as _review_mod
from ivn.review import Artifact as _ORIG_ARTIFACT, ReviewGraph as _ORIG_REVIEW_GRAPH
from ivn.stackable_guide_qc import (
    ALLOWED_COUPLING_KIND_SET,
    BoneReductionPlaneSpec,
    IndexingAnchorSpec,
    STACKABLE_GUIDE_FAILURE_REASON_SET,
    StackableGuideAssemblyQC,
    StackableGuideError,
    StackableGuideThresholds,
)

__all__ = [
    "StackableGuideStepError",
    "stackable_guide_assembly_diagnostics",
]

# Bind canonical guards and schema invariants at import time so post-import monkeypatching
# on ivn.phi_f06_guard, ivn.frames, or ivn.stackable_guide_qc cannot weaken verification.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_DICOM_GEOMETRY_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)
_assert_rigid = assert_rigid

_ORIG_AUDIT_LOG_LIST = getattr(_review_mod, "_AuditLogList", None)
_ORIG_REVIEW_GRAPH_LOG_PROP = _ORIG_REVIEW_GRAPH.__dict__.get("log")
_ORIG_REVIEW_GRAPH_KEYS: FrozenSet[str] = frozenset(_ORIG_REVIEW_GRAPH().__dict__.keys())
_ORIG_REVIEW_GRAPH_LEGACY_KEYS: FrozenSet[str] = frozenset({"a", "log"})
_ALLOWED_RG_LOG_TYPES = (
    (list, _ORIG_AUDIT_LOG_LIST) if isinstance(_ORIG_AUDIT_LOG_LIST, type) else (list,)
)

_ALLOWED_REASONS: FrozenSet[str] = frozenset(STACKABLE_GUIDE_FAILURE_REASON_SET)
_ALLOWED_COUPLINGS: FrozenSet[str] = frozenset(ALLOWED_COUPLING_KIND_SET)

_ANCHOR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(IndexingAnchorSpec))
_PLANE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BoneReductionPlaneSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(StackableGuideThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(StackableGuideAssemblyQC))

_MAX_ANCHORS = 512
_MAX_PLATFORMS = 512
_MAX_AXIS_DIV_THR_DEG = 180.0
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-12
_LINEAR_2D_SV_REL_TOL = 1e-6
_COV_2D_SV_REL_TOL = 1e-12
_NONCOPLANAR_3D_SV_REL_TOL = 2e-2
_NONCOPLANAR_3D_COV_REL_TOL = 4e-4
_NONCOPLANAR_3D_SV_AMBIGUITY_MIN = 1e-2
_NONCOPLANAR_3D_COV_AMBIGUITY_MIN = 1e-4
_RANK_ROUNDOFF_REL_BAND = 1e-6
_REFLECTION_RMS_SEP_REL_TOL = 1e-6
_AMBIGUOUS_MIRROR_RMS_DOMINANCE = 0.5
_MIN_AXIS_MEAN_NORM = 1e-3


class StackableGuideStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside stackable-guide assembly diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _canonical_key(identifier: str) -> str:
    return unicodedata.normalize("NFKC", identifier)


def _guard_id(value: object, field_name: str) -> str:
    try:
        cleaned = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideStepError(str(exc)) from None
    if cleaned in _DICOM_GEOMETRY_KEYS:
        raise StackableGuideStepError(f"{field_name}: PHI_MARKER_DETECTED")
    return cleaned


def _validate_review_graph_readonly(review_graph: object) -> None:
    """Verify exact ReviewGraph instance & internal structure without mutating it.

    Compatible with both legacy ReviewGraph ({'a', 'log'}) and main #134 V2-138 ReviewGraph
    (_AuditLogList + ReviewGraph.log property + _log_entries).
    """
    if type(review_graph) is not _ORIG_REVIEW_GRAPH:
        raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    for base in type(review_graph).__mro__:
        if base is object:
            break
        cls_dict = base.__dict__
        desc = cls_dict.get("__dict__")
        if desc is not None and type(desc).__name__ not in ("getset_descriptor", "member_descriptor"):
            raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR")
        for attr in ("a", "log", "_log_entries"):
            if attr in cls_dict:
                attr_obj = cls_dict[attr]
                if (
                    attr == "log"
                    and base is _ORIG_REVIEW_GRAPH
                    and _ORIG_REVIEW_GRAPH_LOG_PROP is not None
                    and attr_obj is _ORIG_REVIEW_GRAPH_LOG_PROP
                ):
                    continue
                if hasattr(attr_obj, "__get__") or hasattr(attr_obj, "__set__") or hasattr(attr_obj, "__delete__"):
                    raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_DESCRIPTOR")
    try:
        raw_rg = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_DICT") from None
    if type(raw_rg) is not dict:
        raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_DICT")
    rg_keys = list(raw_rg.keys())
    if not all(type(k) is str for k in rg_keys):
        raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_KEYS")
    if set(rg_keys) not in (_ORIG_REVIEW_GRAPH_KEYS, _ORIG_REVIEW_GRAPH_LEGACY_KEYS):
        raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_KEYS")
    raw_a = raw_rg["a"]
    raw_log = raw_rg["_log_entries"] if "_log_entries" in raw_rg else raw_rg["log"]
    if type(raw_a) is not dict or type(raw_log) not in _ALLOWED_RG_LOG_TYPES:
        raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_CONTAINERS")
    for k_art, art_obj in raw_a.items():
        if type(k_art) is not str or type(art_obj) is not _ORIG_ARTIFACT:
            raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_ARTIFACT")


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise StackableGuideStepError(f"{label}: INVALID_FLOAT")
    return _clean_zero(value)


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise StackableGuideStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise StackableGuideStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise StackableGuideStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]"),
        _req_float(value[1], f"{label}[1]"),
        _req_float(value[2], f"{label}[2]"),
    )


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise StackableGuideStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise StackableGuideStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise StackableGuideStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not math.isfinite(val):
        raise StackableGuideStepError("vec3: DOT_OVERFLOW")
    return val


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    cx = a[1] * b[2] - a[2] * b[1]
    cy = a[2] * b[0] - a[0] * b[2]
    cz = a[0] * b[1] - a[1] * b[0]
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz)):
        raise StackableGuideStepError("vec3: CROSS_OVERFLOW")
    return (cx, cy, cz)


def _dist3(a: Tuple[float, float, float], b: Tuple[float, float, float], label: str) -> float:
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise StackableGuideStepError(f"{label}: DIFF_OVERFLOW")
    d = math.hypot(dx, dy, dz)
    if not math.isfinite(d):
        raise StackableGuideStepError(f"{label}: DIST_OVERFLOW")
    return _clean_zero(d)


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _plane_basis(w_hat: Tuple[float, float, float]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    wx, wy, wz = w_hat
    ax, ay, az = abs(wx), abs(wy), abs(wz)
    if ax <= ay and ax <= az:
        helper = (1.0, 0.0, 0.0)
    elif ay <= az:
        helper = (0.0, 1.0, 0.0)
    else:
        helper = (0.0, 0.0, 1.0)
    e1 = _safe_unit3(_cross3(helper, w_hat), "plane_basis_e1")
    e2 = _safe_unit3(_cross3(w_hat, e1), "plane_basis_e2")
    return e1, e2


def _centered_pts(pts: Sequence[Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(pts, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        c0 = np.mean(arr, axis=0, dtype=np.float64)
        rel0 = arr - c0
        if not (np.all(np.isfinite(c0)) and np.all(np.isfinite(rel0))):
            raise StackableGuideStepError("anchors: CENTROID_OVERFLOW")
        c = c0 + np.mean(rel0, axis=0, dtype=np.float64)
        centered = arr - c
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(centered))):
        raise StackableGuideStepError("anchors: CENTROID_OVERFLOW")
    return c, centered


def _hull_area_2d(pts_2d: Sequence[Tuple[float, float]]) -> float:
    if len(pts_2d) < 3:
        return 0.0
    sorted_pts = sorted(pts_2d)
    max_c = max(max(abs(p[0]), abs(p[1])) for p in sorted_pts)
    if not math.isfinite(max_c):
        raise StackableGuideStepError("anchors: TRIPOD_PROJECTION_OVERFLOW")
    if max_c == 0.0:
        return 0.0
    dedup_eps = 1e-13 * max(1.0, max_c)
    uniq: List[Tuple[float, float]] = [sorted_pts[0]]
    for pt in sorted_pts[1:]:
        prev = uniq[-1]
        if math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > dedup_eps:
            uniq.append(pt)
    if len(uniq) < 3:
        return 0.0

    def _c2(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        v = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        if not math.isfinite(v):
            raise StackableGuideStepError("anchors: TRIPOD_AREA_OVERFLOW")
        return v

    lo: List[Tuple[float, float]] = []
    for pt in uniq:
        while len(lo) >= 2 and _c2(lo[-2], lo[-1], pt) <= 0.0:
            lo.pop()
        lo.append(pt)

    hi: List[Tuple[float, float]] = []
    for pt in reversed(uniq):
        while len(hi) >= 2 and _c2(hi[-2], hi[-1], pt) <= 0.0:
            hi.pop()
        hi.append(pt)

    hull = lo[:-1] + hi[:-1]
    if len(hull) < 3:
        return 0.0

    h0 = hull[0]
    terms = [_c2(h0, hull[idx], hull[idx + 1]) for idx in range(1, len(hull) - 1)]
    area = 0.5 * abs(math.fsum(terms))
    if not math.isfinite(area):
        raise StackableGuideStepError("anchors: TRIPOD_AREA_OVERFLOW")
    return _clean_zero(area)


def _residual_rms(resid: np.ndarray, n_pts: int) -> float:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        max_abs = float(np.max(np.abs(resid))) if resid.size else 0.0
    if not math.isfinite(max_abs):
        raise StackableGuideStepError("anchors: KABSCH_RESIDUAL_OVERFLOW")
    if max_abs == 0.0:
        return 0.0
    scaled_sq: List[float] = []
    for i in range(n_pts):
        r0 = float(resid[i, 0]) / max_abs
        r1 = float(resid[i, 1]) / max_abs
        r2 = float(resid[i, 2]) / max_abs
        nrm = math.hypot(r0, r1, r2)
        scaled_sq.append(nrm * nrm)
    mean_scaled_sq = math.fsum(scaled_sq) / float(n_pts)
    if not math.isfinite(mean_scaled_sq) or mean_scaled_sq < 0.0:
        raise StackableGuideStepError("anchors: KABSCH_RESIDUAL_OVERFLOW")
    rms = max_abs * math.sqrt(mean_scaled_sq)
    if not math.isfinite(rms) or rms < 0.0:
        raise StackableGuideStepError("anchors: KABSCH_RESIDUAL_OVERFLOW")
    return _clean_zero(rms)


def _independent_recompute(
    anchors_clean: List[Dict[str, Any]],
    rp_clean: Dict[str, Any],
    platforms_clean: List[Tuple[float, float, float]],
    stack_h: float,
    seating_gap: float,
    th_clean: Dict[str, Any],
    platform_axes: Optional[List[Tuple[float, float, float]]] = None,
    platform_radii: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Independent analytical recomputation immune to monkeypatching of ivn.stackable_guide_qc."""
    plane_pt: Tuple[float, float, float] = rp_clean["plane_point_lps"]
    n_occ = _safe_unit3(rp_clean["occlusal_normal_lps"], "occlusal_normal_lps")
    target_space: float = rp_clean["target_restorative_space_mm"]

    n_anchors = len(anchors_clean)
    n_platforms = len(platforms_clean)

    base_pts: List[Tuple[float, float, float]] = []
    carrier_pts: List[Tuple[float, float, float]] = []
    unit_axes: List[Tuple[float, float, float]] = []
    mismatches: List[float] = []

    for idx, ad in enumerate(anchors_clean):
        bp = ad["base_point_lps"]
        cp = ad["carrier_point_lps"]
        ua = _safe_unit3(ad["axis_lps"], f"anchors[{idx}].axis_lps")
        base_pts.append(bp)
        carrier_pts.append(cp)
        unit_axes.append(ua)
        mismatches.append(_dist3(bp, cp, f"anchors[{idx}].mismatch"))

    if n_anchors == 0:
        shared_axis = n_occ
    else:
        sx = math.fsum(u[0] for u in unit_axes)
        sy = math.fsum(u[1] for u in unit_axes)
        sz = math.fsum(u[2] for u in unit_axes)
        sn = math.hypot(sx, sy, sz)
        axis_cutoff = _MIN_AXIS_MEAN_NORM * float(n_anchors)
        axis_tol = _BOUNDARY_REL_EPS * max(1.0, float(n_anchors))
        if math.isfinite(sn) and sn > axis_cutoff + axis_tol:
            shared_axis = _safe_unit3((sx, sy, sz), "shared_insertion_axis_lps")
        else:
            shared_axis = n_occ

    max_mismatch: Optional[float] = _clean_zero(max(mismatches)) if n_anchors >= 1 else None

    if n_anchors < 2:
        max_axis_div: Optional[float] = None
    else:
        dmax = 0.0
        for i in range(n_anchors):
            ui = unit_axes[i]
            for j in range(i + 1, n_anchors):
                uj = unit_axes[j]
                ang = min(_MAX_AXIS_DIV_THR_DEG, max(0.0, math.degrees(math.atan2(math.hypot(*_cross3(ui, uj)), _dot3(ui, uj)))))
                if ang > dmax:
                    dmax = ang
        max_axis_div = _clean_zero(dmax)

    if n_anchors < 2:
        tripod_span: Optional[float] = None
        tripod_area: Optional[float] = None
        kabsch_rms: Optional[float] = None
        improper_ref = False
    else:
        c_base, x_centered = _centered_pts(base_pts)
        smax = 0.0
        for i in range(n_anchors):
            xi = (float(x_centered[i, 0]), float(x_centered[i, 1]), float(x_centered[i, 2]))
            for j in range(i + 1, n_anchors):
                xj = (float(x_centered[j, 0]), float(x_centered[j, 1]), float(x_centered[j, 2]))
                delta = (xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2])
                if not (math.isfinite(delta[0]) and math.isfinite(delta[1]) and math.isfinite(delta[2])):
                    raise StackableGuideStepError("anchors: TRIPOD_SPAN_OVERFLOW")
                dp = math.hypot(*_cross3(delta, shared_axis))
                if not math.isfinite(dp):
                    raise StackableGuideStepError("anchors: TRIPOD_SPAN_OVERFLOW")
                if dp > smax:
                    smax = dp
        tripod_span = _clean_zero(smax)

        if n_anchors < 3:
            tripod_area = None
            kabsch_rms = None
            improper_ref = False
        else:
            e1, e2 = _plane_basis(shared_axis)
            pts_2d = [
                (
                    _dot3((float(x_centered[i, 0]), float(x_centered[i, 1]), float(x_centered[i, 2])), e1),
                    _dot3((float(x_centered[i, 0]), float(x_centered[i, 1]), float(x_centered[i, 2])), e2),
                )
                for i in range(n_anchors)
            ]
            tripod_area = _hull_area_2d(pts_2d)

            c_carrier, y_centered = _centered_pts(carrier_pts)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                scale_x = float(np.max(np.abs(x_centered))) if x_centered.size else 0.0
                scale_y = float(np.max(np.abs(y_centered))) if y_centered.size else 0.0
            if not (math.isfinite(scale_x) and math.isfinite(scale_y)):
                raise StackableGuideStepError("anchors: KABSCH_COVARIANCE_OVERFLOW")

            if scale_x == 0.0 or scale_y == 0.0:
                r_so3 = np.eye(3, dtype=np.float64)
                r_orth = r_so3
                det_orth = 1.0
                s_vals = np.zeros(3, dtype=np.float64)
                x_norm = x_centered
                y_norm = y_centered
            else:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    x_norm = x_centered / scale_x
                    y_norm = y_centered / scale_y
                    h_3d = x_norm.T @ y_norm
                if not (np.all(np.isfinite(x_norm)) and np.all(np.isfinite(y_norm)) and np.all(np.isfinite(h_3d))):
                    raise StackableGuideStepError("anchors: KABSCH_COVARIANCE_OVERFLOW")
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    try:
                        u_mat, s_vals, vt_mat = np.linalg.svd(h_3d)
                    except np.linalg.LinAlgError:
                        raise StackableGuideStepError("anchors: KABSCH_SVD_NONFINITE") from None
                    r_orth = vt_mat.T @ u_mat.T
                    det_orth = float(np.linalg.det(r_orth))
                if not (np.all(np.isfinite(r_orth)) and np.all(np.isfinite(s_vals)) and math.isfinite(det_orth)):
                    raise StackableGuideStepError("anchors: KABSCH_SVD_NONFINITE")
                d_sign = 1.0 if det_orth >= 0.0 else -1.0
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    r_so3 = vt_mat.T @ np.diag([1.0, 1.0, d_sign]) @ u_mat.T

            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                t_so3 = c_carrier - (r_so3 @ c_base)
            if not (np.all(np.isfinite(r_so3)) and np.all(np.isfinite(t_so3))):
                raise StackableGuideStepError("anchors: KABSCH_TRANSFORM_OVERFLOW")
            t_mat = np.eye(4, dtype=np.float64)
            t_mat[:3, :3] = r_so3
            t_mat[:3, 3] = t_so3
            try:
                _assert_rigid(t_mat, name="stackable_kabsch_so3")
            except FrameError as exc:
                raise StackableGuideStepError("kabsch_so3: NON_RIGID_TRANSFORM") from exc

            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                resid = y_centered - (x_centered @ r_so3.T)
            if not np.all(np.isfinite(resid)):
                raise StackableGuideStepError("anchors: KABSCH_RESIDUAL_OVERFLOW")
            kabsch_rms = _residual_rms(resid, n_anchors)

            improper_ref = False
            if scale_x > 0.0 and scale_y > 0.0:
                rank_guard = 1.0 - _RANK_ROUNDOFF_REL_BAND
                e_basis = np.array([e1, e2], dtype=np.float64).T
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    x_2d = x_norm @ e_basis
                    y_2d = y_norm @ e_basis
                if not (np.all(np.isfinite(x_2d)) and np.all(np.isfinite(y_2d))):
                    raise StackableGuideStepError("anchors: KABSCH_2D_PROJECTION_OVERFLOW")
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    scale_x2 = float(np.max(np.abs(x_2d))) if x_2d.size else 0.0
                    scale_y2 = float(np.max(np.abs(y_2d))) if y_2d.size else 0.0
                if scale_x2 > 0.0 and scale_y2 > 0.0:
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        x_2d_n = x_2d / scale_x2
                        y_2d_n = y_2d / scale_y2
                        h_2d = x_2d_n.T @ y_2d_n
                        try:
                            sx_2d = np.linalg.svd(x_2d_n, compute_uv=False)
                            sy_2d = np.linalg.svd(y_2d_n, compute_uv=False)
                            u2, s2, vt2 = np.linalg.svd(h_2d)
                        except np.linalg.LinAlgError:
                            raise StackableGuideStepError("anchors: KABSCH_SVD_NONFINITE") from None
                    if not (
                        np.all(np.isfinite(sx_2d))
                        and np.all(np.isfinite(sy_2d))
                        and np.all(np.isfinite(s2))
                        and np.all(np.isfinite(u2))
                        and np.all(np.isfinite(vt2))
                    ):
                        raise StackableGuideStepError("anchors: KABSCH_SVD_NONFINITE")
                    sv2_thr = _LINEAR_2D_SV_REL_TOL * rank_guard
                    cov2_thr = _COV_2D_SV_REL_TOL * rank_guard
                    if (
                        float(sx_2d[0]) > 0.0
                        and float(sx_2d[1]) >= sv2_thr * float(sx_2d[0])
                        and float(sy_2d[0]) > 0.0
                        and float(sy_2d[1]) >= sv2_thr * float(sy_2d[0])
                        and float(s2[0]) > 0.0
                        and float(s2[1]) >= cov2_thr * float(s2[0])
                    ):
                        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                            det_2d = float(np.linalg.det(vt2.T @ u2.T))
                        if not math.isfinite(det_2d):
                            raise StackableGuideStepError("anchors: KABSCH_SVD_NONFINITE")
                        if det_2d < 0.0:
                            improper_ref = True

                if not improper_ref and det_orth < 0.0:
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        try:
                            sx3 = np.linalg.svd(x_norm, compute_uv=False)
                            sy3 = np.linalg.svd(y_norm, compute_uv=False)
                        except np.linalg.LinAlgError:
                            raise StackableGuideStepError("anchors: KABSCH_SVD_NONFINITE") from None
                    if not (np.all(np.isfinite(sx3)) and np.all(np.isfinite(sy3))):
                        raise StackableGuideStepError("anchors: KABSCH_SVD_NONFINITE")
                    sx3_0_norm = float(sx3[0])
                    sy3_0_norm = float(sy3[0])
                    s_vals_0 = float(s_vals[0])
                    if sx3_0_norm > 0.0 and sy3_0_norm > 0.0 and s_vals_0 > 0.0:
                        sx3_2 = float(sx3[2])
                        sy3_2 = float(sy3[2])
                        s_vals_2 = float(s_vals[2])
                        sv_clear_thr = _NONCOPLANAR_3D_SV_REL_TOL * rank_guard
                        cov_clear_thr = _NONCOPLANAR_3D_COV_REL_TOL * rank_guard
                        sv_ambig_thr = _NONCOPLANAR_3D_SV_AMBIGUITY_MIN * rank_guard
                        cov_ambig_thr = _NONCOPLANAR_3D_COV_AMBIGUITY_MIN * rank_guard
                        is_clear_3d = (
                            sx3_2 >= sv_clear_thr * sx3_0_norm
                            and sy3_2 >= sv_clear_thr * sy3_0_norm
                            and s_vals_2 >= cov_clear_thr * s_vals_0
                        )
                        is_ambig_3d = (
                            not is_clear_3d
                            and sx3_2 >= sv_ambig_thr * sx3_0_norm
                            and sy3_2 >= sv_ambig_thr * sy3_0_norm
                            and s_vals_2 >= cov_ambig_thr * s_vals_0
                        )
                        if is_clear_3d or is_ambig_3d:
                            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                                resid_orth = y_centered - (x_centered @ r_orth.T)
                            if not np.all(np.isfinite(resid_orth)):
                                raise StackableGuideStepError("anchors: KABSCH_RESIDUAL_OVERFLOW")
                            rms_orth = _residual_rms(resid_orth, n_anchors)
                            sx3_0 = scale_x * sx3_0_norm
                            if not math.isfinite(sx3_0):
                                raise StackableGuideStepError("anchors: KABSCH_RESIDUAL_OVERFLOW")
                            rms_sep = kabsch_rms - rms_orth
                            rms_sep_min = _REFLECTION_RMS_SEP_REL_TOL * rank_guard * max(1.0, sx3_0)
                            if is_clear_3d:
                                if rms_sep >= rms_sep_min:
                                    improper_ref = True
                            elif (
                                rms_sep >= rms_sep_min
                                and kabsch_rms > 0.0
                                and rms_orth
                                <= (_AMBIGUOUS_MIRROR_RMS_DOMINANCE + _RANK_ROUNDOFF_REL_BAND) * kabsch_rms
                            ):
                                improper_ref = True

    # Wave20 SG-1: tilted platform rim clearance (plane_pt - c).n - r * |a x n| when supplied.
    plat_clearances: List[float] = []
    for idx, plat in enumerate(platforms_clean):
        dx = plane_pt[0] - plat[0]
        dy = plane_pt[1] - plat[1]
        dz = plane_pt[2] - plat[2]
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
            raise StackableGuideStepError(f"implant_platforms_lps[{idx}]: CLEARANCE_OVERFLOW")
        clr = _dot3((dx, dy, dz), n_occ)
        if platform_axes is not None and platform_radii is not None:
            a_hat = _safe_unit3(platform_axes[idx], f"implant_platform_axes_lps[{idx}]")
            sin_tilt = min(1.0, math.hypot(*_cross3(a_hat, n_occ)))
            clr = clr - platform_radii[idx] * sin_tilt
            if not math.isfinite(clr):
                raise StackableGuideStepError(f"implant_platforms_lps[{idx}]: RIM_CLEARANCE_OVERFLOW")
        plat_clearances.append(_clean_zero(clr))

    min_clr = _clean_zero(min(plat_clearances))
    min_conv = _clean_zero(target_space + min_clr)
    if not math.isfinite(min_conv):
        raise StackableGuideStepError("min_prosthetic_conversion_space_mm: OVERFLOW")

    reasons: List[str] = []
    if n_anchors < th_clean["min_indexing_anchors"] or n_anchors < 3:
        reasons.append("INSUFFICIENT_INDEXING_ANCHORS")
    if max_mismatch is not None and (
        max_mismatch > th_clean["max_anchor_position_mismatch_mm"] + _btol(th_clean["max_anchor_position_mismatch_mm"])
    ):
        reasons.append("ANCHOR_MISMATCH_EXCEEDED")
    if max_axis_div is not None and (
        max_axis_div > th_clean["max_anchor_axis_divergence_deg"] + _btol(th_clean["max_anchor_axis_divergence_deg"])
    ):
        reasons.append("ANCHOR_AXIS_DIVERGENCE_EXCEEDED")
    if tripod_span is not None and (
        tripod_span < th_clean["min_anchor_tripod_span_mm"] - _btol(th_clean["min_anchor_tripod_span_mm"])
    ):
        reasons.append("ANCHOR_TRIPOD_SPAN_INSUFFICIENT")
    if tripod_area is not None and (
        tripod_area < th_clean["min_anchor_tripod_area_mm2"] - _btol(th_clean["min_anchor_tripod_area_mm2"])
    ):
        reasons.append("ANCHOR_TRIPOD_AREA_INSUFFICIENT")
    if min_clr < th_clean["min_reduction_plane_clearance_mm"] - _btol(th_clean["min_reduction_plane_clearance_mm"]):
        reasons.append("BONE_REDUCTION_CLEARANCE_VIOLATION")
    if stack_h > th_clean["max_total_stack_height_mm"] + _btol(th_clean["max_total_stack_height_mm"]):
        reasons.append("STACK_HEIGHT_EXCEEDED")
    if seating_gap > th_clean["max_seating_gap_mm"] + _btol(th_clean["max_seating_gap_mm"]):
        reasons.append("INTER_TIER_SEATING_GAP_EXCEEDED")
    if improper_ref:
        reasons.append("IMPROPER_REFLECTION_DETECTED")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "n_anchors": n_anchors,
        "n_implant_platforms": n_platforms,
        "shared_insertion_axis_lps": shared_axis,
        "per_anchor_position_mismatch_mm": mismatches,
        "max_anchor_position_mismatch_mm": max_mismatch,
        "kabsch_rms_mm": kabsch_rms,
        "improper_reflection_detected": improper_ref,
        "max_anchor_axis_divergence_deg": max_axis_div,
        "anchor_tripod_span_mm": tripod_span,
        "anchor_tripod_area_mm2": tripod_area,
        "per_platform_reduction_clearance_mm": plat_clearances,
        "min_reduction_plane_clearance_mm": min_clr,
        "min_prosthetic_conversion_space_mm": min_conv,
        "failure_reasons": reasons_tuple,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
    }


def stackable_guide_assembly_diagnostics(
    qc_result: StackableGuideAssemblyQC,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON summary.

    - Re-verifies every dataclass ``__dict__``, exact runtime type, NFKC anchor uniqueness,
      closed failure reason, and full analytical Kabsch/tripod/reduction-plane math independently
      (catching forged structs even if ``StackableGuideAssemblyQC.validate`` is monkeypatched).
    - NEVER mutates ``review_graph`` and NEVER claims clinical approval.
    - Guarantees zero-echo PHI / DICOM / Vietnamese / F06 protection and ``allow_nan=False`` JSON.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None:
        _validate_review_graph_readonly(review_graph)

    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc_result,
            _QC_FIELDS,
            label="qc_result",
            expected_type=StackableGuideAssemblyQC,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideStepError(str(exc)) from None

    assembly_id = _guard_id(raw_qc["assembly_id"], "assembly_id")

    # Validate nested reduction_plane strictly from __dict__
    try:
        raw_rp = _validate_strict_dataclass_dict(
            raw_qc["reduction_plane"],
            _PLANE_FIELDS,
            label="reduction_plane",
            expected_type=BoneReductionPlaneSpec,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideStepError(str(exc)) from None

    plane_pt = _req_vec3(raw_rp["plane_point_lps"], "plane_point_lps")
    occ_vec = _req_vec3(raw_rp["occlusal_normal_lps"], "occlusal_normal_lps")
    occ_unit = _safe_unit3(occ_vec, "occlusal_normal_lps")
    target_space = _req_float(raw_rp["target_restorative_space_mm"], "target_restorative_space_mm")
    if target_space <= 0.0:
        raise StackableGuideStepError("target_restorative_space_mm: MUST_BE_POSITIVE")
    rp_clean: Dict[str, Any] = {
        "plane_point_lps": plane_pt,
        "occlusal_normal_lps": occ_vec,
        "target_restorative_space_mm": target_space,
    }

    # Validate nested thresholds strictly from __dict__
    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=StackableGuideThresholds,
        )
    except PhiF06GuardError as exc:
        raise StackableGuideStepError(str(exc)) from None

    min_anc_thr = _req_int(raw_th["min_indexing_anchors"], "min_indexing_anchors")
    max_mis_thr = _req_float(raw_th["max_anchor_position_mismatch_mm"], "max_anchor_position_mismatch_mm")
    max_div_thr = _req_float(raw_th["max_anchor_axis_divergence_deg"], "max_anchor_axis_divergence_deg")
    min_span_thr = _req_float(raw_th["min_anchor_tripod_span_mm"], "min_anchor_tripod_span_mm")
    min_area_thr = _req_float(raw_th["min_anchor_tripod_area_mm2"], "min_anchor_tripod_area_mm2")
    min_clr_thr = _req_float(raw_th["min_reduction_plane_clearance_mm"], "min_reduction_plane_clearance_mm")
    max_h_thr = _req_float(raw_th["max_total_stack_height_mm"], "max_total_stack_height_mm")
    max_gap_thr = _req_float(raw_th["max_seating_gap_mm"], "max_seating_gap_mm")

    if not (1 <= min_anc_thr <= _MAX_ANCHORS):
        raise StackableGuideStepError("min_indexing_anchors: OUT_OF_RANGE")
    if (
        max_mis_thr < 0.0
        or not (0.0 <= max_div_thr <= _MAX_AXIS_DIV_THR_DEG)
        or min_span_thr <= 0.0
        or min_area_thr <= 0.0
        or min_clr_thr < 0.0
        or max_h_thr <= 0.0
        or max_gap_thr < 0.0
    ):
        raise StackableGuideStepError("thresholds: OUT_OF_RANGE")

    th_clean: Dict[str, Any] = {
        "min_indexing_anchors": min_anc_thr,
        "max_anchor_position_mismatch_mm": max_mis_thr,
        "max_anchor_axis_divergence_deg": max_div_thr,
        "min_anchor_tripod_span_mm": min_span_thr,
        "min_anchor_tripod_area_mm2": min_area_thr,
        "min_reduction_plane_clearance_mm": min_clr_thr,
        "max_total_stack_height_mm": max_h_thr,
        "max_seating_gap_mm": max_gap_thr,
    }

    # Validate anchors tuple & NFKC uniqueness
    raw_anchors = raw_qc["anchors"]
    if type(raw_anchors) is not tuple or len(raw_anchors) > _MAX_ANCHORS:
        raise StackableGuideStepError("anchors: INVALID_TUPLE")
    anchors_clean: List[Dict[str, Any]] = []
    seen_ckeys: Set[str] = set()
    for idx, anc in enumerate(raw_anchors):
        try:
            ad = _validate_strict_dataclass_dict(
                anc,
                _ANCHOR_FIELDS,
                label=f"anchors[{idx}]",
                expected_type=IndexingAnchorSpec,
            )
        except PhiF06GuardError as exc:
            raise StackableGuideStepError(str(exc)) from None
        aid = _guard_id(ad["anchor_id"], f"anchors[{idx}].anchor_id")
        ckey = _canonical_key(aid)
        if ckey in seen_ckeys:
            raise StackableGuideStepError("anchors: DUPLICATE_ANCHOR_ID")
        seen_ckeys.add(ckey)
        bp = _req_vec3(ad["base_point_lps"], f"anchors[{idx}].base_point_lps")
        cp = _req_vec3(ad["carrier_point_lps"], f"anchors[{idx}].carrier_point_lps")
        _dist3(bp, cp, f"anchors[{idx}].mismatch")
        ax = _req_vec3(ad["axis_lps"], f"anchors[{idx}].axis_lps")
        u_ax = _safe_unit3(ax, f"anchors[{idx}].axis_lps")
        rad = _req_float(ad["nominal_radius_mm"], f"anchors[{idx}].nominal_radius_mm")
        if rad <= 0.0:
            raise StackableGuideStepError(f"anchors[{idx}].nominal_radius_mm: MUST_BE_POSITIVE")
        kind = ad["coupling_kind"]
        if type(kind) is not str or kind not in _ALLOWED_COUPLINGS:
            raise StackableGuideStepError(f"anchors[{idx}].coupling_kind: INVALID_COUPLING_KIND")
        anchors_clean.append(
            {
                "anchor_id": aid,
                "base_point_lps": bp,
                "carrier_point_lps": cp,
                "axis_lps": ax,
                "axis_unit_lps": u_ax,
                "nominal_radius_mm": rad,
                "coupling_kind": kind,
            }
        )

    raw_platforms = raw_qc["implant_platforms_lps"]
    if type(raw_platforms) is not tuple or len(raw_platforms) == 0 or len(raw_platforms) > _MAX_PLATFORMS:
        raise StackableGuideStepError("implant_platforms_lps: INVALID_TUPLE_OR_EMPTY")
    platforms_clean: List[Tuple[float, float, float]] = [
        _req_vec3(pt, f"implant_platforms_lps[{idx}]") for idx, pt in enumerate(raw_platforms)
    ]

    # Wave20 SG-1: optional per-platform rim model — both or neither, length-matched, independent check.
    raw_axes = raw_qc["implant_platform_axes_lps"]
    raw_radii = raw_qc["implant_platform_radii_mm"]
    axes_clean: Optional[List[Tuple[float, float, float]]] = None
    radii_clean: Optional[List[float]] = None
    if (raw_axes is None) is not (raw_radii is None):
        raise StackableGuideStepError("implant_platform_rims: AXES_AND_RADII_MUST_BE_SUPPLIED_TOGETHER")
    if raw_axes is not None:
        if (
            type(raw_axes) is not tuple
            or type(raw_radii) is not tuple
            or len(raw_axes) != len(platforms_clean)
            or len(raw_radii) != len(platforms_clean)
        ):
            raise StackableGuideStepError("implant_platform_rims: LENGTH_MISMATCH_WITH_PLATFORMS")
        axes_clean = []
        for idx, ax in enumerate(raw_axes):
            ax_c = _req_vec3(ax, f"implant_platform_axes_lps[{idx}]")
            _safe_unit3(ax_c, f"implant_platform_axes_lps[{idx}]")
            axes_clean.append(ax_c)
        radii_clean = []
        for idx, rv in enumerate(raw_radii):
            rf = _req_float(rv, f"implant_platform_radii_mm[{idx}]")
            if rf < 0.0:
                raise StackableGuideStepError(f"implant_platform_radii_mm[{idx}]: MUST_BE_FINITE_NON_NEGATIVE")
            radii_clean.append(rf)
    rim_checked = _req_bool(raw_qc["platform_rim_clearance_checked"], "platform_rim_clearance_checked")
    if rim_checked is not (axes_clean is not None):
        raise StackableGuideStepError("platform_rim_clearance_checked: MISMATCH_RECOMPUTED")

    stack_h = _req_float(raw_qc["total_stack_height_mm"], "total_stack_height_mm")
    if stack_h <= 0.0:
        raise StackableGuideStepError("total_stack_height_mm: MUST_BE_POSITIVE")
    seating_gap = _req_float(raw_qc["inter_tier_seating_gap_mm"], "inter_tier_seating_gap_mm")
    if seating_gap < 0.0:
        raise StackableGuideStepError("inter_tier_seating_gap_mm: MUST_BE_NON_NEGATIVE")

    # Closed failure reasons and governance invariants
    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise StackableGuideStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise StackableGuideStepError("status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], "passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise StackableGuideStepError("frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise StackableGuideStepError("units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise StackableGuideStepError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise StackableGuideStepError("review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise StackableGuideStepError("requires_doctor_confirmation: MUST_BE_TRUE")

    # Defense-in-depth class validation when unpatched
    try:
        StackableGuideAssemblyQC.validate(qc_result)
    except (StackableGuideError, PhiF06GuardError) as exc:
        raise StackableGuideStepError(str(exc)) from None

    # Full independent analytical verification (immune to validate monkeypatching)
    exp = _independent_recompute(
        anchors_clean, rp_clean, platforms_clean, stack_h, seating_gap, th_clean, axes_clean, radii_clean
    )

    n_anchors = _req_int(raw_qc["n_anchors"], "n_anchors")
    n_platforms = _req_int(raw_qc["n_implant_platforms"], "n_implant_platforms")
    if n_anchors != exp["n_anchors"] or n_platforms != exp["n_implant_platforms"]:
        raise StackableGuideStepError("counts: MISMATCH_RECOMPUTED")

    shared_ax = _req_vec3(raw_qc["shared_insertion_axis_lps"], "shared_insertion_axis_lps")
    if abs(math.hypot(*shared_ax) - 1.0) > 1e-9:
        raise StackableGuideStepError("shared_insertion_axis_lps: NOT_UNIT_VECTOR")
    for c_idx in range(3):
        if not _fmatch(shared_ax[c_idx], exp["shared_insertion_axis_lps"][c_idx]):
            raise StackableGuideStepError("shared_insertion_axis_lps: MISMATCH_RECOMPUTED")

    raw_per_anc = raw_qc["per_anchor_position_mismatch_mm"]
    if type(raw_per_anc) is not tuple or len(raw_per_anc) != n_anchors:
        raise StackableGuideStepError("per_anchor_position_mismatch_mm: LENGTH_MISMATCH")
    per_anc_out: List[float] = []
    for idx, (act_m, exp_m) in enumerate(zip(raw_per_anc, exp["per_anchor_position_mismatch_mm"])):
        af = _req_float(act_m, f"per_anchor_position_mismatch_mm[{idx}]")
        if af < 0.0:
            raise StackableGuideStepError("per_anchor_position_mismatch_mm: NEGATIVE_VALUE")
        if not _fmatch(af, exp_m):
            raise StackableGuideStepError(f"per_anchor_position_mismatch_mm[{idx}]: MISMATCH_RECOMPUTED")
        per_anc_out.append(af)

    opt_metrics_out: Dict[str, Optional[float]] = {}
    for mkey in (
        "max_anchor_position_mismatch_mm",
        "kabsch_rms_mm",
        "max_anchor_axis_divergence_deg",
        "anchor_tripod_span_mm",
        "anchor_tripod_area_mm2",
    ):
        act_v = raw_qc[mkey]
        exp_v = exp[mkey]
        if exp_v is None:
            if act_v is not None:
                raise StackableGuideStepError(f"{mkey}: MUST_BE_NONE_WHEN_UNDEFINED")
            opt_metrics_out[mkey] = None
        else:
            af = _req_float(act_v, mkey)
            if af < 0.0:
                raise StackableGuideStepError(f"{mkey}: MUST_BE_NON_NEGATIVE")
            if mkey == "max_anchor_axis_divergence_deg" and af > _MAX_AXIS_DIV_THR_DEG:
                raise StackableGuideStepError(f"{mkey}: OUT_OF_RANGE")
            if not _fmatch(af, exp_v):
                raise StackableGuideStepError(f"{mkey}: MISMATCH_RECOMPUTED")
            opt_metrics_out[mkey] = af

    if n_anchors >= 1 and opt_metrics_out["max_anchor_position_mismatch_mm"] != max(per_anc_out):
        raise StackableGuideStepError("max_anchor_position_mismatch_mm: AGGREGATE_MISMATCH")

    improper_ref = _req_bool(raw_qc["improper_reflection_detected"], "improper_reflection_detected")
    if improper_ref is not exp["improper_reflection_detected"]:
        raise StackableGuideStepError("improper_reflection_detected: MISMATCH_RECOMPUTED")

    raw_per_plat = raw_qc["per_platform_reduction_clearance_mm"]
    if type(raw_per_plat) is not tuple or len(raw_per_plat) != n_platforms:
        raise StackableGuideStepError("per_platform_reduction_clearance_mm: LENGTH_MISMATCH")
    per_plat_out: List[float] = []
    for idx, (act_c, exp_c) in enumerate(zip(raw_per_plat, exp["per_platform_reduction_clearance_mm"])):
        af = _req_float(act_c, f"per_platform_reduction_clearance_mm[{idx}]")
        if not _fmatch(af, exp_c):
            raise StackableGuideStepError(f"per_platform_reduction_clearance_mm[{idx}]: MISMATCH_RECOMPUTED")
        per_plat_out.append(af)

    min_clr = _req_float(raw_qc["min_reduction_plane_clearance_mm"], "min_reduction_plane_clearance_mm")
    min_conv = _req_float(raw_qc["min_prosthetic_conversion_space_mm"], "min_prosthetic_conversion_space_mm")
    if min_clr != min(per_plat_out):
        raise StackableGuideStepError("min_reduction_plane_clearance_mm: AGGREGATE_MISMATCH")
    if not _fmatch(min_clr, exp["min_reduction_plane_clearance_mm"]):
        raise StackableGuideStepError("min_reduction_plane_clearance_mm: MISMATCH_RECOMPUTED")
    expected_conv = target_space + min_clr
    if not math.isfinite(expected_conv) or min_conv != expected_conv:
        raise StackableGuideStepError("min_prosthetic_conversion_space_mm: AGGREGATE_MISMATCH")
    if not _fmatch(min_conv, exp["min_prosthetic_conversion_space_mm"]):
        raise StackableGuideStepError("min_prosthetic_conversion_space_mm: MISMATCH_RECOMPUTED")

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise StackableGuideStepError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    anchors_out: List[Dict[str, Any]] = []
    for idx, ad in enumerate(anchors_clean):
        anchors_out.append(
            {
                "anchor_id": ad["anchor_id"],
                "coupling_kind": ad["coupling_kind"],
                "nominal_radius_mm": ad["nominal_radius_mm"],
                "base_point_lps": list(ad["base_point_lps"]),
                "carrier_point_lps": list(ad["carrier_point_lps"]),
                "axis_unit_lps": list(ad["axis_unit_lps"]),
                "position_mismatch_mm": per_anc_out[idx],
            }
        )

    payload: Dict[str, Any] = {
        "diagnostics_kind": "stackable_guide_assembly_qc",
        "case_tag": clean_case_tag,
        "assembly_id": assembly_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "n_anchors": n_anchors,
        "n_implant_platforms": n_platforms,
        "shared_insertion_axis_lps": [shared_ax[0], shared_ax[1], shared_ax[2]],
        "improper_reflection_detected": improper_ref,
        "total_stack_height_mm": stack_h,
        "inter_tier_seating_gap_mm": seating_gap,
        "reduction_plane": {
            "plane_point_lps": list(plane_pt),
            "occlusal_normal_unit_lps": list(occ_unit),
            "target_restorative_space_mm": target_space,
        },
        "thresholds": th_clean,
        "metrics": {
            **opt_metrics_out,
            "min_reduction_plane_clearance_mm": min_clr,
            "min_prosthetic_conversion_space_mm": min_conv,
            "total_stack_height_mm": stack_h,
            "inter_tier_seating_gap_mm": seating_gap,
        },
        "anchors": anchors_out,
        "per_anchor_position_mismatch_mm": per_anc_out,
        "per_platform_reduction_clearance_mm": per_plat_out,
        "platform_rim_clearance_checked": rim_checked,
        "implant_platform_axes_lps": None if axes_clean is None else [list(a) for a in axes_clean],
        "implant_platform_radii_mm": radii_clean,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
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
        raise StackableGuideStepError(str(exc)) from None

    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise StackableGuideStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
