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
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph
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
_assert_rigid = assert_rigid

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
_COPLANAR_SV_REL_TOL = 1e-6


class StackableGuideStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside stackable-guide assembly diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _canonical_key(identifier: str) -> str:
    return unicodedata.normalize("NFC", identifier)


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
        raise StackableGuideStepError(str(exc)) from None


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


def _independent_recompute(
    anchors_clean: List[Dict[str, Any]],
    rp_clean: Dict[str, Any],
    platforms_clean: List[Tuple[float, float, float]],
    stack_h: float,
    seating_gap: float,
    th_clean: Dict[str, Any],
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
        if math.isfinite(sn) and sn > 1e-9:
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
                ang = math.degrees(math.atan2(math.hypot(*_cross3(ui, uj)), _dot3(ui, uj)))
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
                h_3d = x_centered.T @ y_centered
            if not np.all(np.isfinite(h_3d)):
                raise StackableGuideStepError("anchors: KABSCH_COVARIANCE_OVERFLOW")
            u_mat, s_vals, vt_mat = np.linalg.svd(h_3d)
            r_orth = vt_mat.T @ u_mat.T
            det_orth = float(np.linalg.det(r_orth))
            if not math.isfinite(det_orth):
                raise StackableGuideStepError("anchors: KABSCH_SVD_NONFINITE")
            d_sign = 1.0 if det_orth >= 0.0 else -1.0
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
            sq_norms = [float(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) for r in resid]
            mean_sq = math.fsum(sq_norms) / float(n_anchors)
            if not math.isfinite(mean_sq) or mean_sq < 0.0:
                raise StackableGuideStepError("anchors: KABSCH_RESIDUAL_OVERFLOW")
            kabsch_rms = _clean_zero(math.sqrt(mean_sq))

            if float(s_vals[0]) > 0.0 and float(s_vals[2]) > _COPLANAR_SV_REL_TOL * float(s_vals[0]):
                improper_ref = det_orth < 0.0
            else:
                e_basis = np.array([e1, e2], dtype=np.float64).T
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    x_2d = x_centered @ e_basis
                    y_2d = y_centered @ e_basis
                    h_2d = x_2d.T @ y_2d
                if not (np.all(np.isfinite(x_2d)) and np.all(np.isfinite(y_2d)) and np.all(np.isfinite(h_2d))):
                    raise StackableGuideStepError("anchors: KABSCH_2D_PROJECTION_OVERFLOW")
                sx_2d = np.linalg.svd(x_2d, compute_uv=False)
                sy_2d = np.linalg.svd(y_2d, compute_uv=False)
                u2, s2, vt2 = np.linalg.svd(h_2d)
                if (
                    float(sx_2d[0]) > 0.0
                    and float(sx_2d[1]) > _COPLANAR_SV_REL_TOL * float(sx_2d[0])
                    and float(sy_2d[0]) > 0.0
                    and float(sy_2d[1]) > _COPLANAR_SV_REL_TOL * float(sy_2d[0])
                    and float(s2[0]) > 0.0
                    and float(s2[1]) > _COPLANAR_SV_REL_TOL * float(s2[0])
                ):
                    improper_ref = float(np.linalg.det(vt2.T @ u2.T)) < 0.0
                else:
                    improper_ref = False

    plat_clearances: List[float] = []
    for idx, plat in enumerate(platforms_clean):
        dx = plane_pt[0] - plat[0]
        dy = plane_pt[1] - plat[1]
        dz = plane_pt[2] - plat[2]
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
            raise StackableGuideStepError(f"implant_platforms_lps[{idx}]: CLEARANCE_OVERFLOW")
        plat_clearances.append(_clean_zero(_dot3((dx, dy, dz), n_occ)))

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

    - Re-verifies every dataclass ``__dict__``, exact runtime type, NFC/NFD anchor uniqueness,
      closed failure reason, and full analytical Kabsch/tripod/reduction-plane math independently
      (catching forged structs even if ``StackableGuideAssemblyQC.validate`` is monkeypatched).
    - NEVER mutates ``review_graph`` and NEVER claims clinical approval.
    - Guarantees zero-echo PHI / DICOM / Vietnamese / F06 protection and ``allow_nan=False`` JSON.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None and not isinstance(review_graph, ReviewGraph):
        raise StackableGuideStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")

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

    # Validate anchors tuple & NFC/NFD uniqueness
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
    exp = _independent_recompute(anchors_clean, rp_clean, platforms_clean, stack_h, seating_gap, th_clean)

    n_anchors = _req_int(raw_qc["n_anchors"], "n_anchors")
    n_platforms = _req_int(raw_qc["n_implant_platforms"], "n_implant_platforms")
    if n_anchors != exp["n_anchors"] or n_platforms != exp["n_implant_platforms"]:
        raise StackableGuideStepError("counts: MISMATCH_RECOMPUTED")

    shared_ax = _req_vec3(raw_qc["shared_insertion_axis_lps"], "shared_insertion_axis_lps")
    for c_idx in range(3):
        if not _fmatch(shared_ax[c_idx], exp["shared_insertion_axis_lps"][c_idx]):
            raise StackableGuideStepError("shared_insertion_axis_lps: MISMATCH_RECOMPUTED")

    raw_per_anc = raw_qc["per_anchor_position_mismatch_mm"]
    if type(raw_per_anc) is not tuple or len(raw_per_anc) != n_anchors:
        raise StackableGuideStepError("per_anchor_position_mismatch_mm: LENGTH_MISMATCH")
    per_anc_out: List[float] = []
    for idx, (act_m, exp_m) in enumerate(zip(raw_per_anc, exp["per_anchor_position_mismatch_mm"])):
        af = _req_float(act_m, f"per_anchor_position_mismatch_mm[{idx}]")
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
            if not _fmatch(af, exp_v):
                raise StackableGuideStepError(f"{mkey}: MISMATCH_RECOMPUTED")
            opt_metrics_out[mkey] = af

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
    if not _fmatch(min_clr, exp["min_reduction_plane_clearance_mm"]):
        raise StackableGuideStepError("min_reduction_plane_clearance_mm: MISMATCH_RECOMPUTED")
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
