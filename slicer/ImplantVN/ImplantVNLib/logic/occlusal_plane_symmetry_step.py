"""V2-150 (BSP-M5-11 / BSP-M7-14): Pure-Python chairside wrapper for prosthetic
occlusal-plane cant, pitch, dental midline, Curve-of-Spee & arch-symmetry QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Pure Python (zero ``slicer`` / Qt imports; Python 3.9+ AST clean).
- Strictly read-only: NEVER mutates ``review_graph``.
- Enforces ``allow_nan=False`` JSON serialization, ``evidence_tier="ESTIMATED"``,
  ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``,
  ``phi_free=True``, and ``not_for_clinical_use=True``.
- Reuses canonical zero-echo PHI / DICOM / Vietnamese / F06 guards from
  ``ivn.phi_f06_guard`` bound at module load (zero duplicated regexes).
- Independently recomputes every geometric invariant and verdict from persisted
  canonical specs so monkeypatching ``OcclusalPlaneSymmetryQC.validate`` or
  ``ivn.phi_f06_guard`` cannot smuggle forged PASS verdicts or PHI.
"""
from __future__ import annotations

import copyreg
from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from ivn.frames import FrameError as _FrameError, assert_rigid as _assert_rigid
from ivn.occlusal_plane_symmetry_qc import (
    ArchLandmarkPointSpec,
    BilateralPairSymmetryMeasurement,
    CranialReferenceFrameSpec,
    DentalMidlineSpec,
    OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS,
    OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASON_SET,
    OcclusalPlaneSymmetryError,
    OcclusalPlaneSymmetryQC,
    OcclusalPlaneSymmetryThresholds,
    VALID_ADULT_FDI_TEETH,
    VALID_ARCH_SIDES,
    _check_identifier_markers,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED,
    Artifact as _ORIG_ARTIFACT,
    ReviewGraph as _ORIG_REVIEW_GRAPH,
    _AuditLogList as _ORIG_AUDIT_LOG_LIST,
    _REQUIRED_CREATE_EVENT_KEYS,
    _REQUIRED_EVENT_KEYS,
    _REQUIRED_LOG_KEYS,
    _RESERVED_NOTE_RE,
)

__all__ = [
    "OcclusalPlaneSymmetryStepError",
    "occlusal_plane_symmetry_diagnostics",
]

# Bound module-load references so post-import monkeypatching cannot weaken checks.
_PhiF06GuardError = PhiF06GuardError
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_unicodedata_normalize = unicodedata.normalize

_ORIG_RG_LOG_PROP = _ORIG_REVIEW_GRAPH.__dict__.get("log")
_RG_FIELD_TYPES = {
    "a": dict,
    "_events": list,
    "_log_entries": _ORIG_AUDIT_LOG_LIST,
    "_artifact_specs": dict,
    "_chain_bindings": dict,
    "_retired_decision_seals": set,
    "_version_bump_ns": dict,
    "_graph_nonce": str,
}
_ARTIFACT_FIELDS = frozenset(f.name for f in _dc_fields(_ORIG_ARTIFACT))
_REVIEW_STATES = frozenset(_REVIEW_ALLOWED)


def _storage_layout(cls):
    # CPython caches __slotnames__ on the first copy/deepcopy/pickle. Prime that
    # cache before pinning so later copies cannot alter class namespaces.
    mro = type.__getattribute__(cls, "__mro__")
    entries = []
    for base in mro:
        if base is not object and base is not list:
            copyreg._slotnames(base)
            # Py3.14 (PEP 649) lazily adds __annotate_func__/__annotations_cache__ on first
            # get_type_hints; prime it before pinning so cross-module import order cannot drift.
            try:
                from typing import get_type_hints as _prime_type_hints
                _prime_type_hints(base)
            except Exception:
                pass
            entries.append((base, dict(vars(base))))
    return cls, mro, tuple(entries)


_REVIEW_LAYOUTS = tuple(
    _storage_layout(cls) for cls in (_ORIG_REVIEW_GRAPH, _ORIG_ARTIFACT, _ORIG_AUDIT_LOG_LIST)
)

_CranialReferenceFrameSpec = CranialReferenceFrameSpec
_ArchLandmarkPointSpec = ArchLandmarkPointSpec
_DentalMidlineSpec = DentalMidlineSpec
_OcclusalPlaneSymmetryThresholds = OcclusalPlaneSymmetryThresholds
_BilateralPairSymmetryMeasurement = BilateralPairSymmetryMeasurement
_OcclusalPlaneSymmetryQC = OcclusalPlaneSymmetryQC
_OcclusalPlaneSymmetryError = OcclusalPlaneSymmetryError

_ALLOWED_REASONS_ORDER: Tuple[str, ...] = tuple(OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASONS)
_ALLOWED_REASONS_SET: FrozenSet[str] = frozenset(OCCLUSAL_PLANE_SYMMETRY_FAILURE_REASON_SET)

_UPPER_RIGHT_FDI: FrozenSet[int] = frozenset(range(11, 19))
_UPPER_LEFT_FDI: FrozenSet[int] = frozenset(range(21, 29))
_LOWER_LEFT_FDI: FrozenSet[int] = frozenset(range(31, 39))
_LOWER_RIGHT_FDI: FrozenSet[int] = frozenset(range(41, 49))
_UPPER_FDI: FrozenSet[int] = _UPPER_RIGHT_FDI | _UPPER_LEFT_FDI
_VALID_FDI: FrozenSet[int] = frozenset(VALID_ADULT_FDI_TEETH)
_VALID_SIDES: FrozenSet[str] = frozenset(VALID_ARCH_SIDES)

_CRANIAL_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_CranialReferenceFrameSpec))
_LANDMARK_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ArchLandmarkPointSpec))
_MIDLINE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_DentalMidlineSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_OcclusalPlaneSymmetryThresholds))
_PAIR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_BilateralPairSymmetryMeasurement))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_OcclusalPlaneSymmetryQC))

_MAX_CASES = 64
_MAX_LANDMARKS = 256
_MAX_ANGLE_THR_DEG = 90.0
_FRAME_ORTHO_TOL = 1e-6
_MIN_MIDLINE_SEG_MM = 1e-6
_MIN_MIDLINE_FRONTAL_MM = 1e-9
_MIN_PLANE_SPAN_MM = 1e-6
_MIN_SPEE_AP_SPAN_MM = 1e-6
# Numerical resolution for rigid-transform roundoff, independent of caller limits.
_GEOMETRY_EPS = 1e-9
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-11


class OcclusalPlaneSymmetryStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside occlusal-plane symmetry diagnostics."""


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _canonical_id_key(identifier: str) -> str:
    return _unicodedata_normalize("NFKC", identifier).strip().casefold()


def _guard_id(value: object, field_name: str) -> str:
    try:
        clean = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
        _check_identifier_markers(clean, field_name)
        return clean
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryStepError(str(exc)) from None


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise OcclusalPlaneSymmetryStepError(f"{label}: INVALID_FLOAT")
    return value


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise OcclusalPlaneSymmetryStepError(f"{label}: INVALID_INT")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise OcclusalPlaneSymmetryStepError(f"{label}: INVALID_BOOL")
    return value


def _req_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise OcclusalPlaneSymmetryStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(value[0], f"{label}[0]"),
        _req_float(value[1], f"{label}[1]"),
        _req_float(value[2], f"{label}[2]"),
    )


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise OcclusalPlaneSymmetryStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx, sy, sz = x / scale, y / scale, z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise OcclusalPlaneSymmetryStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise OcclusalPlaneSymmetryStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise OcclusalPlaneSymmetryStepError(f"{label}: DIFFERENCE_OVERFLOW")
    return (dx, dy, dz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float], label: str) -> float:
    val = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    if not math.isfinite(val):
        raise OcclusalPlaneSymmetryStepError(f"{label}: DOT_OVERFLOW")
    return val


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _safe_norm3(vec: Tuple[float, float, float], label: str) -> float:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale):
        raise OcclusalPlaneSymmetryStepError(f"{label}: NONFINITE_NORM")
    if scale == 0.0:
        return 0.0
    norm = scale * math.hypot(x / scale, y / scale, z / scale)
    if not math.isfinite(norm):
        raise OcclusalPlaneSymmetryStepError(f"{label}: NORM_OVERFLOW")
    return norm


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _independent_spee(side_records: List[Tuple[float, float]]) -> Optional[float]:
    if len(side_records) < 3:
        return None
    # Reject shared sagittal supports and ambiguous endpoints. Ordering
    # almost-equal A coordinates by their last bit is pose-dependent.
    ordered = sorted(side_records)
    for i, (a, s) in enumerate(ordered):
        if any(math.hypot(a - b, s - t) <= _GEOMETRY_EPS for b, t in ordered[:i]):
            return None
    a_post, s_post = ordered[0]
    a_ant, s_ant = ordered[-1]
    if ordered[1][0] - a_post <= _GEOMETRY_EPS or a_ant - ordered[-2][0] <= _GEOMETRY_EPS:
        return None
    da = a_ant - a_post
    ds = s_ant - s_post
    if da <= _MIN_SPEE_AP_SPAN_MM:
        return None
    chord_len = math.hypot(da, ds)
    if not math.isfinite(chord_len) or chord_len <= _MIN_SPEE_AP_SPAN_MM:
        return None
    deps: List[float] = []
    for a_val, s_val in ordered[1:-1]:
        dep = ((a_val - a_post) * ds - (s_val - s_post) * da) / chord_len
        if not math.isfinite(dep):
            raise OcclusalPlaneSymmetryStepError("curve_of_spee: NONFINITE_DEPTH")
        deps.append(dep)
    max_dep = max(deps)
    min_dep = min(deps)
    magnitude = max(abs(min_dep), abs(max_dep))
    # Keep measured depths on flat chords. Only a resolved excursion
    # with an equally large opposite excursion has an ambiguous sign.
    if (magnitude > _GEOMETRY_EPS and min_dep < 0.0 < max_dep
            and abs(max_dep + min_dep) <= _GEOMETRY_EPS * max(1.0, magnitude)):
        return None  # No unique sign for equal opposite extrema.
    return _clean_zero(max_dep if max_dep >= abs(min_dep) else min_dep)


def _independent_recompute(
    cf: Dict[str, Any],
    dm: Dict[str, Any],
    th: Dict[str, Any],
    landmarks_clean: List[Dict[str, Any]],
    arch_kind: Optional[str],
) -> Dict[str, Any]:
    """Full independent analytical verification (immune to core monkeypatching)."""
    origin: Tuple[float, float, float] = cf["facial_midline_origin_lps"]
    l_hat = _safe_unit3(cf["right_to_left_dir_lps"], "right_to_left_dir_lps")
    a_hat = _safe_unit3(cf["posterior_to_anterior_dir_lps"], "posterior_to_anterior_dir_lps")
    s_hat = _safe_unit3(cf["inferior_to_superior_dir_lps"], "inferior_to_superior_dir_lps")

    if (
        abs(_dot3(l_hat, a_hat, "cranial_frame")) > _FRAME_ORTHO_TOL
        or abs(_dot3(l_hat, s_hat, "cranial_frame")) > _FRAME_ORTHO_TOL
        or abs(_dot3(a_hat, s_hat, "cranial_frame")) > _FRAME_ORTHO_TOL
    ):
        raise OcclusalPlaneSymmetryStepError("cranial_frame: AXES_NOT_ORTHOGONAL")

    if _dot3(_cross3(a_hat, l_hat), s_hat, "cranial_frame") < 1.0 - _FRAME_ORTHO_TOL:
        raise OcclusalPlaneSymmetryStepError("cranial_frame: NOT_RIGHT_HANDED_LPS_FRAME")

    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, 0] = l_hat
    t_mat[:3, 1] = (-a_hat[0], -a_hat[1], -a_hat[2])
    t_mat[:3, 2] = s_hat
    t_mat[:3, 3] = origin
    try:
        _assert_rigid(t_mat, tol=1e-8, name="cranial_frame")
    except _FrameError:
        raise OcclusalPlaneSymmetryStepError("cranial_frame: INVALID_RIGID_FRAME") from None

    inc_pt: Tuple[float, float, float] = dm["incisal_contact_lps"]
    gin_pt: Tuple[float, float, float] = dm["gingival_zenith_mid_lps"]
    inc_rel = _sub3(inc_pt, origin, "dental_midline")
    signed_shift = _clean_zero(_dot3(inc_rel, l_hat, "dental_midline_shift"))
    shift_mm = _clean_zero(abs(signed_shift))

    mid_vec = _sub3(gin_pt, inc_pt, "dental_midline")
    if _safe_norm3(mid_vec, "dental_midline") <= _MIN_MIDLINE_SEG_MM:
        raise OcclusalPlaneSymmetryStepError("dental_midline: COINCIDENT_MIDLINE_POINTS")
    v_l = _dot3(mid_vec, l_hat, "dental_midline_cant")
    v_s = _dot3(mid_vec, s_hat, "dental_midline_cant")
    frontal_norm = math.hypot(v_l, v_s)
    if not math.isfinite(frontal_norm) or frontal_norm <= _MIN_MIDLINE_FRONTAL_MM:
        raise OcclusalPlaneSymmetryStepError("dental_midline: ZERO_FRONTAL_PROJECTION")
    if (arch_kind == "maxilla" and v_s <= _GEOMETRY_EPS) or (
        arch_kind == "mandible" and v_s >= -_GEOMETRY_EPS
    ):
        raise OcclusalPlaneSymmetryStepError("dental_midline: INCONSISTENT_ZENITH_DIRECTION")
    mid_cant = _clean_zero(math.degrees(math.atan2(abs(v_l), abs(v_s))))
    s_sign = 1.0 if v_s >= 0.0 else -1.0
    signed_mid_cant = _clean_zero(math.degrees(math.atan2(v_l * s_sign, abs(v_s))))

    canonical: List[Tuple[int, str, str, str, Tuple[float, float, float]]] = []
    for ld in landmarks_clean:
        rel = _sub3(ld["cusp_point_lps"], origin, "landmark")
        pt_las = (
            _dot3(rel, l_hat, "landmark_las"),
            _dot3(rel, a_hat, "landmark_las"),
            _dot3(rel, s_hat, "landmark_las"),
        )
        canonical.append((ld["fdi_tooth"], ld["side"], _canonical_id_key(ld["landmark_id"]), ld["landmark_id"], pt_las))
    canonical.sort(key=lambda item: (item[0], item[1], item[2]))

    n_landmarks = len(canonical)
    plane_valid = False
    normal_lps: Optional[Tuple[float, float, float]] = None
    cant_deg: Optional[float] = None
    signed_cant_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    signed_pitch_deg: Optional[float] = None
    residual_rms: Optional[float] = None

    if n_landmarks >= 3:
        pts_las = np.asarray([item[4] for item in canonical], dtype=np.float64)
        centered = pts_las - np.mean(pts_las, axis=0)
        if not np.all(np.isfinite(centered)):
            raise OcclusalPlaneSymmetryStepError("landmarks: NONFINITE_CENTERED_COORDS")
        _u, svals, vt = np.linalg.svd(centered, full_matrices=False)
        s0, s1, s2 = map(float, svals)
        # The TLS normal must be unique. A resolved superior component fixes
        # its sign and bounds both projected lengths away from zero.
        if (
            all(math.isfinite(v) for v in (s0, s1, s2))
            and s0 > _MIN_PLANE_SPAN_MM
            and s1 > _MIN_PLANE_SPAN_MM * max(1.0, s0)
            and s1 - s2 > _GEOMETRY_EPS * max(1.0, s0)
            and abs(vt[2, 2]) > _GEOMETRY_EPS
        ):
            plane_valid = True
            n_las = vt[2].astype(np.float64)
            if n_las[2] < 0.0:
                n_las = -n_las
            n_l, n_a, n_s = _safe_unit3((float(n_las[0]), float(n_las[1]), float(n_las[2])), "plane_normal")
            normal_lps = _safe_unit3(
                (
                    n_l * l_hat[0] + n_a * a_hat[0] + n_s * s_hat[0],
                    n_l * l_hat[1] + n_a * a_hat[1] + n_s * s_hat[1],
                    n_l * l_hat[2] + n_a * a_hat[2] + n_s * s_hat[2],
                ),
                "plane_normal_lps",
            )
            cant_deg = _clean_zero(math.degrees(math.atan2(abs(n_l), n_s)))
            signed_cant_deg = _clean_zero(math.degrees(math.atan2(n_l, n_s)))
            pitch_deg = _clean_zero(math.degrees(math.atan2(abs(n_a), n_s)))
            signed_pitch_deg = _clean_zero(math.degrees(math.atan2(n_a, n_s)))
            dists = centered @ np.asarray((n_l, n_a, n_s), dtype=np.float64)
            residual_rms = _clean_zero(math.sqrt(float(np.mean(dists * dists))))

    left_recs: List[Tuple[float, float]] = []
    right_recs: List[Tuple[float, float]] = []
    right_by_fdi: Dict[int, Tuple[str, Tuple[float, float, float]]] = {}
    left_by_fdi: Dict[int, Tuple[str, Tuple[float, float, float]]] = {}
    for fdi, side, _ck, lid, pt_las in canonical:
        if side == "left":
            left_recs.append((pt_las[1], pt_las[2]))
            left_by_fdi[fdi] = (lid, pt_las)
        elif side == "right":
            right_recs.append((pt_las[1], pt_las[2]))
            right_by_fdi[fdi] = (lid, pt_las)

    # A cusp shared by opposite quadrants cannot support both chords.
    shared_cusp = any(
        math.dist(left, right) <= _GEOMETRY_EPS
        for _, left in left_by_fdi.values()
        for _, right in right_by_fdi.values()
    )
    left_spee = None if shared_cusp else _independent_spee(left_recs)
    right_spee = None if shared_cusp else _independent_spee(right_recs)

    if arch_kind == "maxilla":
        fdi_pairs = [(10 + d, 20 + d) for d in range(1, 9)]
    elif arch_kind == "mandible":
        fdi_pairs = [(40 + d, 30 + d) for d in range(1, 9)]
    else:
        fdi_pairs = []

    pair_dicts: List[Dict[str, Any]] = []
    for r_fdi, l_fdi in fdi_pairs:
        if r_fdi in right_by_fdi and l_fdi in left_by_fdi:
            r_lid, (r_l, r_a, r_s) = right_by_fdi[r_fdi]
            l_lid, (l_l, l_a, l_s) = left_by_fdi[l_fdi]
            d_ml = _clean_zero(r_l + l_l)
            d_ap = _clean_zero(r_a - l_a)
            d_v = _clean_zero(r_s - l_s)
            asym = _clean_zero(math.hypot(d_ml, d_ap, d_v))
            pair_dicts.append(
                {
                    "right_landmark_id": r_lid,
                    "left_landmark_id": l_lid,
                    "right_fdi_tooth": r_fdi,
                    "left_fdi_tooth": l_fdi,
                    "asymmetry_3d_mm": asym,
                    "mediolateral_delta_mm": d_ml,
                    "anteroposterior_delta_mm": d_ap,
                    "vertical_delta_mm": d_v,
                }
            )

    n_pairs = len(pair_dicts)
    if n_pairs == 0:
        sym_rms: Optional[float] = None
        max_pair_asym: Optional[float] = None
    else:
        sym_rms = _clean_zero(math.sqrt(sum(p["asymmetry_3d_mm"] ** 2 for p in pair_dicts) / float(n_pairs)))
        max_pair_asym = _clean_zero(max(p["asymmetry_3d_mm"] for p in pair_dicts))

    reasons: List[str] = []
    # A missing side already blocks via MISSING_BILATERAL_PAIRS.
    if not plane_valid or (n_pairs > 0 and (left_spee is None or right_spee is None)):
        reasons.append("INSUFFICIENT_ARCH_LANDMARKS")
    if n_pairs == 0:
        reasons.append("MISSING_BILATERAL_PAIRS")
    if cant_deg is not None and cant_deg > th["max_occlusal_cant_deg"] + _btol(th["max_occlusal_cant_deg"]):
        reasons.append("OCCLUSAL_CANT_EXCEEDED")
    if pitch_deg is not None and pitch_deg > th["max_occlusal_pitch_deg"] + _btol(th["max_occlusal_pitch_deg"]):
        reasons.append("OCCLUSAL_PITCH_EXCEEDED")
    if shift_mm > th["max_midline_shift_mm"] + _btol(th["max_midline_shift_mm"]):
        reasons.append("DENTAL_MIDLINE_SHIFT_EXCEEDED")
    if mid_cant > th["max_midline_cant_deg"] + _btol(th["max_midline_cant_deg"]):
        reasons.append("DENTAL_MIDLINE_CANT_EXCEEDED")

    min_spee_thr = th["min_curve_of_spee_depth_mm"]
    max_spee_thr = th["max_curve_of_spee_depth_mm"]
    spee_fail = False
    for depth in (left_spee, right_spee):
        if depth is not None and (depth < min_spee_thr - _btol(min_spee_thr) or depth > max_spee_thr + _btol(max_spee_thr)):
            spee_fail = True
    if spee_fail:
        reasons.append("CURVE_OF_SPEE_OUT_OF_RANGE")

    if sym_rms is not None and sym_rms > th["max_bilateral_symmetry_rms_mm"] + _btol(th["max_bilateral_symmetry_rms_mm"]):
        reasons.append("BILATERAL_ARCH_ASYMMETRY_EXCEEDED")
    if residual_rms is not None and residual_rms > th["max_plane_residual_rms_mm"] + _btol(th["max_plane_residual_rms_mm"]):
        reasons.append("OCCLUSAL_PLANE_NONPLANARITY_EXCEEDED")

    reasons_tuple = tuple(reasons)
    passed = len(reasons_tuple) == 0
    return {
        "arch": arch_kind,
        "n_landmarks": n_landmarks,
        "n_bilateral_pairs": n_pairs,
        "occlusal_plane_normal_lps": normal_lps,
        "occlusal_cant_deg": cant_deg,
        "signed_occlusal_cant_deg": signed_cant_deg,
        "occlusal_pitch_deg": pitch_deg,
        "signed_occlusal_pitch_deg": signed_pitch_deg,
        "plane_residual_rms_mm": residual_rms,
        "dental_midline_shift_mm": shift_mm,
        "signed_dental_midline_shift_mm": signed_shift,
        "dental_midline_cant_deg": mid_cant,
        "signed_dental_midline_cant_deg": signed_mid_cant,
        "left_curve_of_spee_depth_mm": left_spee,
        "right_curve_of_spee_depth_mm": right_spee,
        "bilateral_symmetry_rms_mm": sym_rms,
        "max_bilateral_pair_asymmetry_mm": max_pair_asym,
        "bilateral_pairs": pair_dicts,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "failure_reasons": reasons_tuple,
    }


def _verify_and_serialize_case(qc_result: object, case_idx: int) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    prefix = f"qc_results[{case_idx}]"
    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc_result,
            _QC_FIELDS,
            label=prefix,
            expected_type=_OcclusalPlaneSymmetryQC,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")

    arch = raw_qc["arch"]
    if arch is not None and (type(arch) is not str or arch not in ("maxilla", "mandible")):
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.arch: INVALID_ARCH")

    # Validate cranial frame strictly.
    try:
        raw_cf = _validate_strict_dataclass_dict(
            raw_qc["cranial_frame"],
            _CRANIAL_FIELDS,
            label=f"{prefix}.cranial_frame",
            expected_type=_CranialReferenceFrameSpec,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryStepError(str(exc)) from None
    cf_clean = {
        "facial_midline_origin_lps": _req_vec3(raw_cf["facial_midline_origin_lps"], f"{prefix}.origin"),
        "right_to_left_dir_lps": _req_vec3(raw_cf["right_to_left_dir_lps"], f"{prefix}.right_to_left"),
        "posterior_to_anterior_dir_lps": _req_vec3(raw_cf["posterior_to_anterior_dir_lps"], f"{prefix}.posterior_to_anterior"),
        "inferior_to_superior_dir_lps": _req_vec3(raw_cf["inferior_to_superior_dir_lps"], f"{prefix}.inferior_to_superior"),
    }

    # Validate dental midline strictly.
    try:
        raw_dm = _validate_strict_dataclass_dict(
            raw_qc["dental_midline"],
            _MIDLINE_FIELDS,
            label=f"{prefix}.dental_midline",
            expected_type=_DentalMidlineSpec,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryStepError(str(exc)) from None
    dm_clean = {
        "incisal_contact_lps": _req_vec3(raw_dm["incisal_contact_lps"], f"{prefix}.incisal_contact_lps"),
        "gingival_zenith_mid_lps": _req_vec3(raw_dm["gingival_zenith_mid_lps"], f"{prefix}.gingival_zenith_mid_lps"),
    }

    # Validate thresholds strictly.
    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label=f"{prefix}.thresholds",
            expected_type=_OcclusalPlaneSymmetryThresholds,
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryStepError(str(exc)) from None
    th_clean = {
        "max_occlusal_cant_deg": _req_float(raw_th["max_occlusal_cant_deg"], f"{prefix}.max_occlusal_cant_deg"),
        "max_occlusal_pitch_deg": _req_float(raw_th["max_occlusal_pitch_deg"], f"{prefix}.max_occlusal_pitch_deg"),
        "max_midline_shift_mm": _req_float(raw_th["max_midline_shift_mm"], f"{prefix}.max_midline_shift_mm"),
        "max_midline_cant_deg": _req_float(raw_th["max_midline_cant_deg"], f"{prefix}.max_midline_cant_deg"),
        "min_curve_of_spee_depth_mm": _req_float(raw_th["min_curve_of_spee_depth_mm"], f"{prefix}.min_curve_of_spee_depth_mm"),
        "max_curve_of_spee_depth_mm": _req_float(raw_th["max_curve_of_spee_depth_mm"], f"{prefix}.max_curve_of_spee_depth_mm"),
        "max_bilateral_symmetry_rms_mm": _req_float(raw_th["max_bilateral_symmetry_rms_mm"], f"{prefix}.max_bilateral_symmetry_rms_mm"),
        "max_plane_residual_rms_mm": _req_float(raw_th["max_plane_residual_rms_mm"], f"{prefix}.max_plane_residual_rms_mm"),
    }
    if not (0.0 <= th_clean["max_occlusal_cant_deg"] <= _MAX_ANGLE_THR_DEG):
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.max_occlusal_cant_deg: OUT_OF_RANGE")
    if not (0.0 <= th_clean["max_occlusal_pitch_deg"] <= _MAX_ANGLE_THR_DEG):
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.max_occlusal_pitch_deg: OUT_OF_RANGE")
    if th_clean["max_midline_shift_mm"] < 0.0:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.max_midline_shift_mm: MUST_BE_NON_NEGATIVE")
    if not (0.0 <= th_clean["max_midline_cant_deg"] <= _MAX_ANGLE_THR_DEG):
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.max_midline_cant_deg: OUT_OF_RANGE")
    if th_clean["min_curve_of_spee_depth_mm"] > th_clean["max_curve_of_spee_depth_mm"]:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.curve_of_spee_thresholds: MIN_EXCEEDS_MAX")
    if th_clean["max_bilateral_symmetry_rms_mm"] < 0.0:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.max_bilateral_symmetry_rms_mm: MUST_BE_NON_NEGATIVE")
    if th_clean["max_plane_residual_rms_mm"] < 0.0:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.max_plane_residual_rms_mm: MUST_BE_NON_NEGATIVE")

    # Validate landmarks strictly with NFC/NFD/NFKC dup ID rejection and single-arch consistency.
    raw_landmarks = raw_qc["landmarks"]
    if type(raw_landmarks) is not tuple:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.landmarks: MUST_BE_TUPLE")
    if len(raw_landmarks) > _MAX_LANDMARKS:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.landmarks: MAX_LANDMARKS_EXCEEDED")

    landmarks_clean: List[Dict[str, Any]] = []
    seen_lm_keys: set = set()
    seen_side_fdi: set = set()
    inferred_arch: Optional[str] = None
    for l_idx, lm in enumerate(raw_landmarks):
        try:
            ld = _validate_strict_dataclass_dict(
                lm,
                _LANDMARK_FIELDS,
                label=f"{prefix}.landmarks[{l_idx}]",
                expected_type=_ArchLandmarkPointSpec,
            )
        except _PhiF06GuardError as exc:
            raise OcclusalPlaneSymmetryStepError(str(exc)) from None
        lid = _guard_id(ld["landmark_id"], f"{prefix}.landmarks[{l_idx}].landmark_id")
        ck = _canonical_id_key(lid)
        if ck in seen_lm_keys:
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.landmarks: DUPLICATE_LANDMARK_ID")
        seen_lm_keys.add(ck)

        side = ld["side"]
        if type(side) is not str or side not in _VALID_SIDES:
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.landmarks[{l_idx}].side: INVALID_ARCH_SIDE")
        fdi = _req_int(ld["fdi_tooth"], f"{prefix}.landmarks[{l_idx}].fdi_tooth")
        if fdi not in _VALID_FDI:
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.landmarks[{l_idx}].fdi_tooth: INVALID_ADULT_FDI")
        expected_side = "right" if fdi // 10 in (1, 4) else "left"
        if side != expected_side:
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.landmarks[{l_idx}]: SIDE_FDI_MISMATCH")

        cur_arch = "maxilla" if fdi in _UPPER_FDI else "mandible"
        if inferred_arch is None:
            inferred_arch = cur_arch
        elif inferred_arch != cur_arch:
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.landmarks: MIXED_ARCH_FDI")

        sf = (side, fdi)
        if sf in seen_side_fdi:
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.landmarks: DUPLICATE_SIDE_FDI")
        seen_side_fdi.add(sf)

        pt = _req_vec3(ld["cusp_point_lps"], f"{prefix}.landmarks[{l_idx}].cusp_point_lps")
        landmarks_clean.append({"landmark_id": lid, "side": side, "fdi_tooth": fdi, "cusp_point_lps": pt})

    # Validate governance & verdict fields.
    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS_SET,
            field_name=f"{prefix}.failure_reasons",
        )
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], f"{prefix}.passed")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")
    if raw_qc["phi_free"] is not True:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.phi_free: MUST_BE_TRUE")
    if raw_qc["not_for_clinical_use"] is not True:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.not_for_clinical_use: MUST_BE_TRUE")

    # Defense-in-depth class-level validate call (when unpatched).
    try:
        _OcclusalPlaneSymmetryQC.validate(qc_result)  # type: ignore[arg-type]
    except (_OcclusalPlaneSymmetryError, _PhiF06GuardError) as exc:
        raise OcclusalPlaneSymmetryStepError(str(exc)) from None

    # Full independent analytical recomputation (immune to monkeypatching core validate).
    exp = _independent_recompute(cf_clean, dm_clean, th_clean, landmarks_clean, inferred_arch)

    if arch != exp["arch"]:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.arch: MISMATCH_RECOMPUTED")
    if _req_int(raw_qc["n_landmarks"], f"{prefix}.n_landmarks") != exp["n_landmarks"]:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.n_landmarks: MISMATCH_RECOMPUTED")
    if _req_int(raw_qc["n_bilateral_pairs"], f"{prefix}.n_bilateral_pairs") != exp["n_bilateral_pairs"]:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.n_bilateral_pairs: MISMATCH_RECOMPUTED")

    actual_norm = raw_qc["occlusal_plane_normal_lps"]
    exp_norm = exp["occlusal_plane_normal_lps"]
    norm_out: Optional[List[float]]
    if exp_norm is None:
        if actual_norm is not None:
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.occlusal_plane_normal_lps: MUST_BE_NONE")
        norm_out = None
    else:
        av = _req_vec3(actual_norm, f"{prefix}.occlusal_plane_normal_lps")
        for c_i in range(3):
            if not _fmatch(av[c_i], exp_norm[c_i]):
                raise OcclusalPlaneSymmetryStepError(f"{prefix}.occlusal_plane_normal_lps: MISMATCH_RECOMPUTED")
        norm_out = [av[0], av[1], av[2]]

    opt_keys = (
        "occlusal_cant_deg",
        "signed_occlusal_cant_deg",
        "occlusal_pitch_deg",
        "signed_occlusal_pitch_deg",
        "plane_residual_rms_mm",
        "left_curve_of_spee_depth_mm",
        "right_curve_of_spee_depth_mm",
        "bilateral_symmetry_rms_mm",
        "max_bilateral_pair_asymmetry_mm",
    )
    metrics_out: Dict[str, Optional[float]] = {}
    for mkey in opt_keys:
        av = raw_qc[mkey]
        ev = exp[mkey]
        if ev is None:
            if av is not None:
                raise OcclusalPlaneSymmetryStepError(f"{prefix}.{mkey}: MUST_BE_NONE")
            metrics_out[mkey] = None
        else:
            af = _req_float(av, f"{prefix}.{mkey}")
            if not _fmatch(af, ev):
                raise OcclusalPlaneSymmetryStepError(f"{prefix}.{mkey}: MISMATCH_RECOMPUTED")
            metrics_out[mkey] = af

    req_keys = (
        "dental_midline_shift_mm",
        "signed_dental_midline_shift_mm",
        "dental_midline_cant_deg",
        "signed_dental_midline_cant_deg",
    )
    for mkey in req_keys:
        af = _req_float(raw_qc[mkey], f"{prefix}.{mkey}")
        if not _fmatch(af, exp[mkey]):
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.{mkey}: MISMATCH_RECOMPUTED")
        metrics_out[mkey] = af

    raw_pairs = raw_qc["bilateral_pairs"]
    if type(raw_pairs) is not tuple or len(raw_pairs) != len(exp["bilateral_pairs"]):
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.bilateral_pairs: LENGTH_MISMATCH")

    pairs_out: List[Dict[str, Any]] = []
    for p_idx, (ap, ep) in enumerate(zip(raw_pairs, exp["bilateral_pairs"])):
        try:
            pd = _validate_strict_dataclass_dict(
                ap,
                _PAIR_FIELDS,
                label=f"{prefix}.bilateral_pairs[{p_idx}]",
                expected_type=_BilateralPairSymmetryMeasurement,
            )
        except _PhiF06GuardError as exc:
            raise OcclusalPlaneSymmetryStepError(str(exc)) from None
        r_lid = _guard_id(pd["right_landmark_id"], f"{prefix}.bilateral_pairs[{p_idx}].right_landmark_id")
        l_lid = _guard_id(pd["left_landmark_id"], f"{prefix}.bilateral_pairs[{p_idx}].left_landmark_id")
        r_fdi = _req_int(pd["right_fdi_tooth"], f"{prefix}.bilateral_pairs[{p_idx}].right_fdi_tooth")
        l_fdi = _req_int(pd["left_fdi_tooth"], f"{prefix}.bilateral_pairs[{p_idx}].left_fdi_tooth")
        if (
            r_lid != ep["right_landmark_id"]
            or l_lid != ep["left_landmark_id"]
            or r_fdi != ep["right_fdi_tooth"]
            or l_fdi != ep["left_fdi_tooth"]
        ):
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.bilateral_pairs[{p_idx}]: IDENTITY_MISMATCH")
        asym = _req_float(pd["asymmetry_3d_mm"], f"{prefix}.bilateral_pairs[{p_idx}].asymmetry_3d_mm")
        d_ml = _req_float(pd["mediolateral_delta_mm"], f"{prefix}.bilateral_pairs[{p_idx}].mediolateral_delta_mm")
        d_ap = _req_float(pd["anteroposterior_delta_mm"], f"{prefix}.bilateral_pairs[{p_idx}].anteroposterior_delta_mm")
        d_v = _req_float(pd["vertical_delta_mm"], f"{prefix}.bilateral_pairs[{p_idx}].vertical_delta_mm")
        if (
            not _fmatch(asym, ep["asymmetry_3d_mm"])
            or not _fmatch(d_ml, ep["mediolateral_delta_mm"])
            or not _fmatch(d_ap, ep["anteroposterior_delta_mm"])
            or not _fmatch(d_v, ep["vertical_delta_mm"])
        ):
            raise OcclusalPlaneSymmetryStepError(f"{prefix}.bilateral_pairs[{p_idx}]: METRIC_MISMATCH")
        pairs_out.append(
            {
                "right_landmark_id": r_lid,
                "left_landmark_id": l_lid,
                "right_fdi_tooth": r_fdi,
                "left_fdi_tooth": l_fdi,
                "asymmetry_3d_mm": asym,
                "mediolateral_delta_mm": d_ml,
                "anteroposterior_delta_mm": d_ap,
                "vertical_delta_mm": d_v,
            }
        )

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise OcclusalPlaneSymmetryStepError(f"{prefix}.verdict: MISMATCH_RECOMPUTED")

    row: Dict[str, Any] = {
        "case_id": case_id,
        "arch": arch,
        "status": status,
        "passed": passed,
        "n_landmarks": exp["n_landmarks"],
        "n_bilateral_pairs": exp["n_bilateral_pairs"],
        "occlusal_plane_normal_lps": norm_out,
        "occlusal_cant_deg": metrics_out["occlusal_cant_deg"],
        "signed_occlusal_cant_deg": metrics_out["signed_occlusal_cant_deg"],
        "occlusal_pitch_deg": metrics_out["occlusal_pitch_deg"],
        "signed_occlusal_pitch_deg": metrics_out["signed_occlusal_pitch_deg"],
        "plane_residual_rms_mm": metrics_out["plane_residual_rms_mm"],
        "dental_midline_shift_mm": metrics_out["dental_midline_shift_mm"],
        "signed_dental_midline_shift_mm": metrics_out["signed_dental_midline_shift_mm"],
        "dental_midline_cant_deg": metrics_out["dental_midline_cant_deg"],
        "signed_dental_midline_cant_deg": metrics_out["signed_dental_midline_cant_deg"],
        "left_curve_of_spee_depth_mm": metrics_out["left_curve_of_spee_depth_mm"],
        "right_curve_of_spee_depth_mm": metrics_out["right_curve_of_spee_depth_mm"],
        "bilateral_symmetry_rms_mm": metrics_out["bilateral_symmetry_rms_mm"],
        "max_bilateral_pair_asymmetry_mm": metrics_out["max_bilateral_pair_asymmetry_mm"],
        "thresholds": th_clean,
        "bilateral_pairs": pairs_out,
        "failure_reasons": list(reasons),
    }
    return row, reasons


def _check_review_layouts() -> None:
    for cls, expected, entries in _REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_MRO")
        for base, originals in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (
                any(type(k) is not str for k in namespace)
                or namespace.keys() != originals.keys()
                or any(namespace[k] is not v for k, v in originals.items())
                or (cls is _ORIG_AUDIT_LOG_LIST and any(
                    k in namespace for k in ("_owner", "__iter__", "__len__")
                ))
            ):
                raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_CLASS_LAYOUT")


def _plain_dict(value: object) -> bool:
    # Even key-set equality can invoke an untrusted str subclass's __eq__.
    return type(value) is dict and all(type(k) is str for k in value)


def _check_review_metadata(raw: dict) -> None:
    nonce = raw["_graph_nonce"]
    bumps = raw["_version_bump_ns"]
    if (
        len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce)
        or not _plain_dict(bumps)
        or any(type(ns) is not int or ns < 0 for ns in bumps.values())
        or any(type(seal) is not str for seal in raw["_retired_decision_seals"])
    ):
        raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_METADATA")

    # A decision chain key is a tuple of (artifact ID, version) pairs.
    for chain, record in raw["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _plain_dict(record):
            raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (
                type(pair) is not tuple or len(pair) != 2
                or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1
            ):
                raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_BINDING")
        scope = record.get("approved_scope")
        if (
            record.keys() != {"full_payload_digest", "approved_scope", "locked", "locked_at_ns",
                              "pre_approval", "decision_aids", "seals"}
            or type(record["full_payload_digest"]) is not str
            or type(record["locked"]) is not bool or type(record["pre_approval"]) is not bool
            or type(record["locked_at_ns"]) is not int or record["locked_at_ns"] < 0
            or (scope is not None and (type(scope) is not tuple or any(type(s) is not str for s in scope)))
            or any(type(record[k]) is not set or any(type(s) is not str for s in record[k])
                   for k in ("decision_aids", "seals"))
        ):
            raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_BINDING")


def _review_artifact_states(artifacts: dict, specs: dict) -> dict:
    if not _plain_dict(artifacts) or not _plain_dict(specs) or artifacts.keys() != specs.keys():
        raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_KEYS")
    current = {}
    for aid, artifact in artifacts.items():
        if type(artifact) is not _ORIG_ARTIFACT:
            raise OcclusalPlaneSymmetryStepError("review_graph.a: INVALID_ARTIFACT")
        state = object.__getattribute__(artifact, "__dict__")
        if not _plain_dict(state) or state.keys() != _ARTIFACT_FIELDS:
            raise OcclusalPlaneSymmetryStepError("review_graph.a: INVALID_ARTIFACT")
        spec, deps = specs[aid], state["depends_on"]
        if (
            type(state["id"]) is not str or state["id"] != aid or not aid
            or type(state["kind"]) is not str or not state["kind"]
            or type(state["version"]) is not int or state["version"] < 1
            or type(state["state"]) is not str or state["state"] not in _REVIEW_STATES
            or type(deps) is not list or any(type(d) is not str for d in deps)
            or type(spec) is not tuple or len(spec) != 2 or type(spec[0]) is not str
            or type(spec[1]) is not tuple or any(type(d) is not str for d in spec[1])
            or spec != (state["kind"], tuple(deps))
        ):
            raise OcclusalPlaneSymmetryStepError("review_graph.a: INVALID_ARTIFACT")
        current[aid] = (state["version"], state["state"])
    return current


def _check_review_records(events: list, log: list, specs: dict, current: dict) -> None:
    if list.__len__(log) != list.__len__(events):
        raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_LOG_LENGTH")
    seen = {}
    for event, entry in zip(list.__iter__(events), list.__iter__(log)):
        if not _plain_dict(event) or not _plain_dict(entry):
            raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_RECORD")
        op = event.get("op")
        if type(op) is not str or op not in ("create", "transition", "new_version", "cascade_superseded", "manual"):
            raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_RECORD")
        keys = _REQUIRED_CREATE_EVENT_KEYS if op == "create" else _REQUIRED_EVENT_KEYS
        if event.keys() != keys or entry.keys() != _REQUIRED_LOG_KEYS:
            raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_RECORD")
        for key in _REQUIRED_LOG_KEYS:
            value = event[key]
            if type(value) is not str and not (key == "from" and value is None):
                raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_RECORD")
            # The public log escapes reserved clinician notes.
            if key == "note" and op == "transition" and _RESERVED_NOTE_RE.fullmatch(value):
                value = f"clinician_note: {value}"
            if type(entry[key]) is not type(value) or entry[key] != value:
                raise OcclusalPlaneSymmetryStepError("review_graph: LOG_EVENT_MISMATCH")
        aid, version = event["artifact"], event["version"]
        if aid not in specs or type(version) is not int or version < 1 or event["to"] not in _REVIEW_STATES:
            raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_RECORD")
        if op == "create":
            deps = event["depends_on"]
            if (
                aid in seen or event["from"] is not None or event["to"] != "draft_ai"
                or type(event["kind"]) is not str or (type(deps) is not tuple and type(deps) is not list)
                or any(type(d) is not str or d not in seen for d in deps)
                or (event["kind"], tuple(deps)) != specs[aid]
            ):
                raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_RECORD")
        else:
            prior_version = version - 1 if op == "new_version" else version
            if seen.get(aid) != (prior_version, event["from"]):
                raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_RECORD")
        seen[aid] = (version, event["to"])
    if seen != current:
        raise OcclusalPlaneSymmetryStepError("review_graph: ARTIFACT_EVENT_MISMATCH")


def _validate_review_graph(graph: object) -> None:
    """Read #134 instance storage only, without invoking untrusted getters."""
    if type(graph) is not _ORIG_REVIEW_GRAPH:
        raise OcclusalPlaneSymmetryStepError("review_graph: MUST_BE_REVIEW_GRAPH_OR_NONE")
    if type(_ORIG_RG_LOG_PROP) is not property:
        raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_LOG_PROPERTY")
    _check_review_layouts()
    raw = object.__getattribute__(graph, "__dict__")
    if (
        not _plain_dict(raw) or raw.keys() != _RG_FIELD_TYPES.keys()
        or any(type(raw[k]) is not expected for k, expected in _RG_FIELD_TYPES.items())
    ):
        raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_FIELDS")
    log = raw["_log_entries"]
    log_raw = object.__getattribute__(log, "__dict__")
    if (
        not _plain_dict(log_raw) or set(log_raw.keys()) != {"_owner"}
        or log_raw["_owner"] is not graph
    ):
        raise OcclusalPlaneSymmetryStepError("review_graph: INVALID_LOG_OWNER")
    _check_review_metadata(raw)
    specs = raw["_artifact_specs"]
    current = _review_artifact_states(raw["a"], specs)
    _check_review_records(raw["_events"], log, specs, current)


def occlusal_plane_symmetry_diagnostics(
    qc_results: Sequence[OcclusalPlaneSymmetryQC],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a read-only, tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON summary.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, ``not_for_clinical_use=True``,
    rejects NFC/NFD/NFKC duplicate ``case_id`` entries, and NEVER mutates ``review_graph``.
    """
    clean_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None:
        _validate_review_graph(review_graph)

    if type(qc_results) not in (list, tuple):
        raise OcclusalPlaneSymmetryStepError("qc_results: MUST_BE_LIST_OR_TUPLE")
    if len(qc_results) == 0:
        raise OcclusalPlaneSymmetryStepError("qc_results: EMPTY_SEQUENCE")
    if len(qc_results) > _MAX_CASES:
        raise OcclusalPlaneSymmetryStepError("qc_results: MAX_CASES_EXCEEDED")

    case_rows: List[Dict[str, Any]] = []
    seen_case_keys: set = set()
    blocking_set: set = set()
    n_passed = 0
    n_failed = 0

    max_cant_overall: Optional[float] = None
    max_pitch_overall: Optional[float] = None
    max_shift_overall: Optional[float] = None
    max_mid_cant_overall: Optional[float] = None
    max_sym_overall: Optional[float] = None
    max_res_overall: Optional[float] = None

    for idx, qc in enumerate(qc_results):
        row, reasons = _verify_and_serialize_case(qc, idx)
        ckey = _canonical_id_key(row["case_id"])
        if ckey in seen_case_keys:
            raise OcclusalPlaneSymmetryStepError("qc_results: DUPLICATE_CASE_ID")
        seen_case_keys.add(ckey)
        case_rows.append(row)

        if row["passed"]:
            n_passed += 1
        else:
            n_failed += 1
        for r in reasons:
            blocking_set.add(r)

        c_v = row["occlusal_cant_deg"]
        if c_v is not None and (max_cant_overall is None or c_v > max_cant_overall):
            max_cant_overall = c_v
        p_v = row["occlusal_pitch_deg"]
        if p_v is not None and (max_pitch_overall is None or p_v > max_pitch_overall):
            max_pitch_overall = p_v
        s_v = row["dental_midline_shift_mm"]
        if max_shift_overall is None or s_v > max_shift_overall:
            max_shift_overall = s_v
        mc_v = row["dental_midline_cant_deg"]
        if max_mid_cant_overall is None or mc_v > max_mid_cant_overall:
            max_mid_cant_overall = mc_v
        sy_v = row["bilateral_symmetry_rms_mm"]
        if sy_v is not None and (max_sym_overall is None or sy_v > max_sym_overall):
            max_sym_overall = sy_v
        r_v = row["plane_residual_rms_mm"]
        if r_v is not None and (max_res_overall is None or r_v > max_res_overall):
            max_res_overall = r_v

    overall_passed = n_failed == 0
    overall_status = "PASS" if overall_passed else "FAIL"
    blocking_reasons = [r for r in _ALLOWED_REASONS_ORDER if r in blocking_set]

    payload: Dict[str, Any] = {
        "diagnostics_kind": "occlusal_plane_symmetry_qc",
        "case_tag": clean_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_passed,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
        "n_cases": len(case_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "max_occlusal_cant_deg_overall": max_cant_overall,
        "max_occlusal_pitch_deg_overall": max_pitch_overall,
        "max_dental_midline_shift_mm_overall": max_shift_overall,
        "max_dental_midline_cant_deg_overall": max_mid_cant_overall,
        "max_bilateral_symmetry_rms_mm_overall": max_sym_overall,
        "max_plane_residual_rms_mm_overall": max_res_overall,
        "blocking_reasons": blocking_reasons,
        "cases": case_rows,
    }

    try:
        _validate_clean_nested_payload(payload, max_depth=12, max_nodes=8192)
    except _PhiF06GuardError as exc:
        raise OcclusalPlaneSymmetryStepError(str(exc)) from None

    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise OcclusalPlaneSymmetryStepError(f"json_serialization_failed: {type(exc).__name__}") from None

    return payload


# =============================================================================
# Wave 27 (#217 ADAPTER-OCCLUSAL-PLANE-SYMMETRY-QC):
# Hardened zero-echo preset loader, chairside adapter & Vietnamese formatter.
# =============================================================================

from collections.abc import Mapping as _a217_Mapping
import os as _a217_os
from pathlib import Path as _a217_Path
import stat as _a217_stat
import sys as _a217_sys
from typing import Union as _a217_Union

from ivn.occlusal_plane_symmetry_qc import (
    evaluate_occlusal_plane_symmetry_qc as _a217_eval_occlusal_qc,
)

# Module-load bindings so post-import monkeypatching cannot weaken loader/adapter checks.
_a217_JSON_LOADS = json.loads
_a217_JSON_DECODE_ERROR = json.JSONDecodeError
_a217_ISFINITE = math.isfinite
_a217_COPYSIGN = math.copysign
_a217_EVAL_QC_FN = _a217_eval_occlusal_qc
_a217_DIAGNOSTICS_FN = occlusal_plane_symmetry_diagnostics
_a217_NP_NDARRAY = np.ndarray
_a217_NP_BOOL = np.bool_
_a217_NP_EYE = np.eye
_a217_NP_FLOAT64 = np.float64

_a217_ALLOWED_NP_FLOAT_TYPES: FrozenSet[type] = frozenset(
    {
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    }
)
_a217_ALLOWED_NP_INT_TYPES: FrozenSet[type] = frozenset(
    {
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    }
)

DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET: _a217_Path = (
    _a217_Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "occlusal_plane_symmetry_qc_ivn.json"
)

_a217_MAX_PRESET_BYTES: int = 65536
_a217_MAX_DISCLAIMER_CHARS: int = 1024
_a217_MAX_ADAPTER_LANDMARKS: int = 32
_a217_MAX_COORD_MM: float = 1.0e6
_a217_MAX_THRESHOLD_MM: float = 100.0
_a217_MIN_SPEE_LIMIT_MM: float = -20.0
_a217_MAX_SPEE_LIMIT_MM: float = 20.0
_a217_MIN_ZENITH_OFFSET_MM: float = 0.5
_a217_MAX_ZENITH_OFFSET_MM: float = 30.0
_a217_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a217_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})

_a217_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a217_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "assumed_right_to_left_dir_lps",
        "assumed_posterior_to_anterior_dir_lps",
        "assumed_inferior_to_superior_dir_lps",
        "assumed_midline_zenith_offset_mm",
    }
)
_a217_LANDMARK_DICT_REQUIRED_KEYS: FrozenSet[str] = frozenset({"fdi_tooth", "cusp_point_lps"})
_a217_LANDMARK_DICT_ALLOWED_KEYS: FrozenSet[str] = frozenset(
    {"fdi_tooth", "cusp_point_lps", "landmark_id", "side"}
)

_a217_REASON_CRANIAL_ASSUMED: str = "CRANIAL_FRAME_ASSUMED_FROM_CBCT_AXES"
_a217_REASON_MIDLINE_UNMEASURED: str = "DENTAL_MIDLINE_ZENITH_UNMEASURED"
_a217_ADAPTER_REASON_ORDER: Tuple[str, ...] = (
    _a217_REASON_CRANIAL_ASSUMED,
    _a217_REASON_MIDLINE_UNMEASURED,
)
_a217_ADAPTER_REASON_SET: FrozenSet[str] = frozenset(_a217_ADAPTER_REASON_ORDER)
_a217_COMBINED_ALLOWED_REASONS: FrozenSet[str] = _ALLOWED_REASONS_SET | _a217_ADAPTER_REASON_SET
_a217_REASON_DISPLAY: Dict[str, str] = {
    code: code for code in (_ALLOWED_REASONS_ORDER + _a217_ADAPTER_REASON_ORDER)
}

_a217_FRAME_DEPENDENT_FAIL_REASONS: FrozenSet[str] = frozenset(
    {
        "OCCLUSAL_CANT_EXCEEDED",
        "OCCLUSAL_PITCH_EXCEEDED",
        "DENTAL_MIDLINE_SHIFT_EXCEEDED",
        "DENTAL_MIDLINE_CANT_EXCEEDED",
        "CURVE_OF_SPEE_OUT_OF_RANGE",
        "BILATERAL_ARCH_ASYMMETRY_EXCEEDED",
    }
)
_a217_MIDLINE_DEPENDENT_FAIL_REASONS: FrozenSet[str] = frozenset(
    {
        "DENTAL_MIDLINE_SHIFT_EXCEEDED",
        "DENTAL_MIDLINE_CANT_EXCEEDED",
    }
)
_a217_ALLOWED_ORIGIN_METHODS: FrozenSet[str] = frozenset(
    {
        "caller_supplied",
        "contralateral_pair_midpoints",
        "landmark_aabb_fallback",
    }
)

_a217_UNKNOWN_QC_STATUS: str = (
    "UNKNOWN (QC_UNAVAILABLE) · QC mặt phẳng nhai và đối xứng cung hàm · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)
_a217_FAIL_QC_STATUS: str = (
    "FAIL · QC mặt phẳng nhai và đối xứng cung hàm · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET",
    "OcclusalPlaneSymmetryQCPreset",
    "load_occlusal_plane_symmetry_qc_preset",
    "evaluate_chairside_occlusal_plane_symmetry_qc",
    "format_occlusal_plane_symmetry_qc_status",
]


class OcclusalPlaneSymmetryQCPreset:
    """Standalone-safe immutable ``__slots__`` preset for chairside occlusal-plane symmetry QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "assumed_right_to_left_dir_lps",
        "assumed_posterior_to_anterior_dir_lps",
        "assumed_inferior_to_superior_dir_lps",
        "assumed_midline_zenith_offset_mm",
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
        thresholds: OcclusalPlaneSymmetryThresholds,
        assumed_right_to_left_dir_lps: Tuple[float, float, float],
        assumed_posterior_to_anterior_dir_lps: Tuple[float, float, float],
        assumed_inferior_to_superior_dir_lps: Tuple[float, float, float],
        assumed_midline_zenith_offset_mm: float,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        if type(self) is not OcclusalPlaneSymmetryQCPreset:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: SUBCLASS_FORBIDDEN"
            )
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "assumed_right_to_left_dir_lps", assumed_right_to_left_dir_lps)
        object.__setattr__(
            self, "assumed_posterior_to_anterior_dir_lps", assumed_posterior_to_anterior_dir_lps
        )
        object.__setattr__(
            self, "assumed_inferior_to_superior_dir_lps", assumed_inferior_to_superior_dir_lps
        )
        object.__setattr__(
            self, "assumed_midline_zenith_offset_mm", assumed_midline_zenith_offset_mm
        )
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, _name: str, _value: Any) -> None:
        raise AttributeError("OcclusalPlaneSymmetryQCPreset is immutable")

    def __delattr__(self, _name: str) -> None:
        raise AttributeError("OcclusalPlaneSymmetryQCPreset is immutable")

    def _as_tuple(self) -> Tuple[Any, ...]:
        return (
            self.schema_version,
            self.preset_id,
            self.preset_source,
            self.thresholds,
            self.assumed_right_to_left_dir_lps,
            self.assumed_posterior_to_anterior_dir_lps,
            self.assumed_inferior_to_superior_dir_lps,
            self.assumed_midline_zenith_offset_mm,
            self.disclaimer_vi,
            self.frame,
            self.units,
            self.evidence_tier,
            self.review_mode,
            self.requires_doctor_confirmation,
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not OcclusalPlaneSymmetryQCPreset:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        return (
            "OcclusalPlaneSymmetryQCPreset("
            f"schema_version={self.schema_version!r}, "
            f"preset_id={self.preset_id!r}, "
            f"preset_source={self.preset_source!r}, "
            f"frame={self.frame!r}, "
            f"units={self.units!r}, "
            f"evidence_tier={self.evidence_tier!r}, "
            f"review_mode={self.review_mode!r}, "
            f"requires_doctor_confirmation={self.requires_doctor_confirmation!r})"
        )


def _a217_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a217_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a217_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a217_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a217_reject_non_finite_constant(_token: str) -> Any:
    raise OcclusalPlaneSymmetryStepError(
        "occlusal_plane_symmetry_qc_preset: NON_FINITE_JSON_CONSTANT"
    )


def _a217_reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: DUPLICATE_JSON_KEY"
            )
        out[key] = val
    return out


def _a217_preset_exact_float(
    value: object,
    *,
    min_value: float,
    max_value: float,
) -> float:
    """Validate strict JSON int/float (reject bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_NUMERIC_PARAMETER"
        )
    try:
        fv = float(value)
    except OverflowError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: NUMERIC_OVERFLOW"
        ) from None
    if not _a217_ISFINITE(fv):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: NON_FINITE_PARAMETER"
        )
    if fv == 0.0 and _a217_COPYSIGN(1.0, fv) < 0.0:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: NEGATIVE_ZERO_REJECTED"
        )
    if fv < min_value or fv > max_value:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: PARAMETER_OUT_OF_RANGE"
        )
    return _clean_zero(fv)


def _a217_preset_unit_vec3(value: object) -> Tuple[float, float, float]:
    if type(value) is not list or len(value) != 3:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_DIRECTION_VEC3"
        )
    raw_vec = (
        _a217_preset_exact_float(value[0], min_value=-_a217_MAX_COORD_MM, max_value=_a217_MAX_COORD_MM),
        _a217_preset_exact_float(value[1], min_value=-_a217_MAX_COORD_MM, max_value=_a217_MAX_COORD_MM),
        _a217_preset_exact_float(value[2], min_value=-_a217_MAX_COORD_MM, max_value=_a217_MAX_COORD_MM),
    )
    try:
        norm = _safe_norm3(raw_vec, "preset_dir")
        if abs(norm - 1.0) > _FRAME_ORTHO_TOL:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: DIRECTION_NOT_UNIT"
            )
        return _safe_unit3(raw_vec, "preset_dir")
    except OcclusalPlaneSymmetryStepError:
        raise
    except (ValueError, TypeError, ArithmeticError):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_DIRECTION_VEC3"
        ) from None


def _a217_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_DISCLAIMER"
        )
    if len(value) > _a217_MAX_DISCLAIMER_CHARS:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: DISCLAIMER_TOO_LONG"
        )
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: DISCLAIMER_POLICY_REJECTED"
        )
    try:
        clean = _validate_clean_identifier(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a217_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
        _check_identifier_markers(clean, "disclaimer_vi")
        return clean
    except _PhiF06GuardError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: DISCLAIMER_POLICY_REJECTED"
        ) from None


def _a217_is_macos_root_alias(path: _a217_Path) -> bool:
    return (
        _a217_sys.platform == "darwin"
        and path.is_absolute()
        and str(path) in ("/var", "/tmp", "/etc")
    )


def _a217_assert_not_symlink_or_junction(cur: _a217_Path) -> None:
    if _a217_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: SYMLINK_PATH_REJECTED"
            )
        is_junction = getattr(_a217_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: SYMLINK_PATH_REJECTED"
            )
        lst = _a217_os.lstat(cur)
    except OcclusalPlaneSymmetryStepError:
        raise
    except OSError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    if (
        _a217_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a217_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: SYMLINK_PATH_REJECTED"
        )


def _a217_assert_no_symlink_chain(path: _a217_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a217_Path] = None
        for part in path.parts:
            cur = _a217_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a217_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a217_Path.cwd() / path
        except OSError:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: UNREADABLE_PRESET_FILE"
            ) from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a217_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a217_assert_not_symlink_or_junction(cur_abs)


def _a217_read_regular_preset_text(path: _a217_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with double TOCTOU check."""
    _a217_assert_no_symlink_chain(path)
    try:
        lst = _a217_os.lstat(path)
    except OSError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None

    if (
        _a217_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a217_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a217_stat.S_ISREG(lst.st_mode)
    ):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: NOT_REGULAR_FILE"
        )
    if lst.st_size > _a217_MAX_PRESET_BYTES:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: PRESET_FILE_TOO_LARGE"
        )

    try:
        resolved = path.resolve(strict=True)
        rst = _a217_os.lstat(resolved)
    except OSError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    if (
        _a217_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a217_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a217_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: NOT_REGULAR_FILE"
        )
    if rst.st_size > _a217_MAX_PRESET_BYTES:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: PRESET_FILE_TOO_LARGE"
        )

    flags = _a217_os.O_RDONLY | getattr(_a217_os, "O_NOFOLLOW", 0)
    try:
        fd = _a217_os.open(_a217_os.fspath(path), flags)
    except OSError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: UNABLE_TO_OPEN_PRESET"
        ) from None

    try:
        fst = _a217_os.fstat(fd)
        if (
            not _a217_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a217_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
            or (rst.st_dev, rst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: INVALID_FILE_DESCRIPTOR"
            )
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a217_os.read(fd, _a217_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a217_MAX_PRESET_BYTES:
                raise OcclusalPlaneSymmetryStepError(
                    "occlusal_plane_symmetry_qc_preset: PRESET_FILE_TOO_LARGE"
                )
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except OcclusalPlaneSymmetryStepError:
        raise
    except OSError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: UNREADABLE_PRESET_FILE"
        ) from None
    finally:
        try:
            _a217_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_UTF8"
        ) from None


def load_occlusal_plane_symmetry_qc_preset(
    preset_path: Optional[_a217_Union[_a217_Path, str, _a217_os.PathLike]] = None,
) -> OcclusalPlaneSymmetryQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/occlusal_plane_symmetry_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_OCCLUSAL_PLANE_SYMMETRY_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: EMPTY_PRESET_PATH"
            )
        path = _a217_Path(preset_path)
    elif isinstance(preset_path, _a217_os.PathLike):
        try:
            raw_fspath = _a217_os.fspath(preset_path)
        except (TypeError, ValueError, RuntimeError, AttributeError, LookupError):
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: INVALID_PRESET_PATH"
            ) from None
        if type(raw_fspath) is not str:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: INVALID_PRESET_PATH"
            )
        if not raw_fspath or not raw_fspath.strip():
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc_preset: EMPTY_PRESET_PATH"
            )
        path = _a217_Path(raw_fspath)
    else:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_PRESET_PATH"
        )

    text = _a217_read_regular_preset_text(path)
    try:
        raw = _a217_JSON_LOADS(
            text,
            parse_constant=_a217_reject_non_finite_constant,
            object_pairs_hook=_a217_reject_duplicate_keys,
        )
    except OcclusalPlaneSymmetryStepError:
        raise
    except (_a217_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_JSON_SYNTAX"
        ) from None

    if type(raw) is not dict:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: EXPECTED_JSON_OBJECT"
        )
    if set(raw.keys()) != _a217_PRESET_TOP_KEYS:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_TOP_LEVEL_KEYS"
        )

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: UNSUPPORTED_SCHEMA_VERSION"
        )

    preset_id = raw["preset_id"]
    if not _a217_is_valid_preset_token(preset_id):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_PRESET_ID"
        )
    try:
        preset_id = _validate_clean_identifier(
            preset_id,
            field_name="preset_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
        _check_identifier_markers(preset_id, "preset_id")
    except _PhiF06GuardError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_PRESET_ID"
        ) from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a217_ALLOWED_PRESET_SOURCES:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_PRESET_SOURCE"
        )

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: FRAME_MUST_BE_CBCT_LPS"
        )
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: UNITS_MUST_BE_MM"
        )
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED"
        )
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI"
        )
    if raw["requires_doctor_confirmation"] is not True:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: CONFIRMATION_MUST_BE_TRUE"
        )

    disclaimer_vi = _a217_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a217_PRESET_ASSUMPTIONS_KEYS:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_ASSUMPTIONS_SECTION"
        )

    l_hat = _a217_preset_unit_vec3(assumptions["assumed_right_to_left_dir_lps"])
    a_hat = _a217_preset_unit_vec3(assumptions["assumed_posterior_to_anterior_dir_lps"])
    s_hat = _a217_preset_unit_vec3(assumptions["assumed_inferior_to_superior_dir_lps"])

    if (
        abs(_dot3(l_hat, a_hat, "preset_cranial")) > _FRAME_ORTHO_TOL
        or abs(_dot3(l_hat, s_hat, "preset_cranial")) > _FRAME_ORTHO_TOL
        or abs(_dot3(a_hat, s_hat, "preset_cranial")) > _FRAME_ORTHO_TOL
    ):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: ASSUMED_AXES_NOT_ORTHOGONAL"
        )
    if _dot3(_cross3(a_hat, l_hat), s_hat, "preset_cranial") < 1.0 - _FRAME_ORTHO_TOL:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: ASSUMED_FRAME_NOT_RIGHT_HANDED"
        )
    t_mat = _a217_NP_EYE(4, dtype=_a217_NP_FLOAT64)
    t_mat[:3, 0] = l_hat
    t_mat[:3, 1] = (-a_hat[0], -a_hat[1], -a_hat[2])
    t_mat[:3, 2] = s_hat
    try:
        _assert_rigid(t_mat, tol=1e-8, name="preset_cranial_frame")
    except _FrameError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: ASSUMED_FRAME_NOT_RIGID"
        ) from None

    zenith_offset = _a217_preset_exact_float(
        assumptions["assumed_midline_zenith_offset_mm"],
        min_value=_a217_MIN_ZENITH_OFFSET_MM,
        max_value=_a217_MAX_ZENITH_OFFSET_MM,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THRESHOLDS_FIELDS:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_PARAMETERS_SECTION"
        )

    max_cant = _a217_preset_exact_float(
        params["max_occlusal_cant_deg"], min_value=0.0, max_value=_MAX_ANGLE_THR_DEG
    )
    max_pitch = _a217_preset_exact_float(
        params["max_occlusal_pitch_deg"], min_value=0.0, max_value=_MAX_ANGLE_THR_DEG
    )
    max_shift = _a217_preset_exact_float(
        params["max_midline_shift_mm"], min_value=0.0, max_value=_a217_MAX_THRESHOLD_MM
    )
    max_mcant = _a217_preset_exact_float(
        params["max_midline_cant_deg"], min_value=0.0, max_value=_MAX_ANGLE_THR_DEG
    )
    min_spee = _a217_preset_exact_float(
        params["min_curve_of_spee_depth_mm"],
        min_value=_a217_MIN_SPEE_LIMIT_MM,
        max_value=_a217_MAX_SPEE_LIMIT_MM,
    )
    max_spee = _a217_preset_exact_float(
        params["max_curve_of_spee_depth_mm"],
        min_value=_a217_MIN_SPEE_LIMIT_MM,
        max_value=_a217_MAX_SPEE_LIMIT_MM,
    )
    if min_spee > max_spee:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVERTED_SPEE_BOUNDS"
        )
    max_sym = _a217_preset_exact_float(
        params["max_bilateral_symmetry_rms_mm"], min_value=0.0, max_value=_a217_MAX_THRESHOLD_MM
    )
    max_res = _a217_preset_exact_float(
        params["max_plane_residual_rms_mm"], min_value=0.0, max_value=_a217_MAX_THRESHOLD_MM
    )

    try:
        thresholds = _OcclusalPlaneSymmetryThresholds(
            max_occlusal_cant_deg=max_cant,
            max_occlusal_pitch_deg=max_pitch,
            max_midline_shift_mm=max_shift,
            max_midline_cant_deg=max_mcant,
            min_curve_of_spee_depth_mm=min_spee,
            max_curve_of_spee_depth_mm=max_spee,
            max_bilateral_symmetry_rms_mm=max_sym,
            max_plane_residual_rms_mm=max_res,
        )
    except (_OcclusalPlaneSymmetryError, ValueError, TypeError):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc_preset: INVALID_THRESHOLDS"
        ) from None

    return OcclusalPlaneSymmetryQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_right_to_left_dir_lps=l_hat,
        assumed_posterior_to_anterior_dir_lps=a_hat,
        assumed_inferior_to_superior_dir_lps=s_hat,
        assumed_midline_zenith_offset_mm=zenith_offset,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a217_coerce_float(value: object, code_prefix: str) -> float:
    vtype = type(value)
    if vtype is bool or vtype is _a217_NP_BOOL:
        raise OcclusalPlaneSymmetryStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and vtype not in _a217_ALLOWED_NP_FLOAT_TYPES:
        raise OcclusalPlaneSymmetryStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise OcclusalPlaneSymmetryStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _a217_ISFINITE(fv) or abs(fv) > _a217_MAX_COORD_MM:
        raise OcclusalPlaneSymmetryStepError(f"{code_prefix}: NON_FINITE_OR_OUT_OF_RANGE")
    return _clean_zero(fv)


def _a217_coerce_fdi(value: object) -> int:
    vtype = type(value)
    if vtype is bool or vtype is _a217_NP_BOOL:
        raise OcclusalPlaneSymmetryStepError("occlusal_plane_symmetry_qc: INVALID_ADULT_FDI")
    if vtype is int:
        fdi = value  # type: ignore[assignment]
    elif vtype in _a217_ALLOWED_NP_INT_TYPES:
        fdi = int(value)  # type: ignore[arg-type]
    else:
        raise OcclusalPlaneSymmetryStepError("occlusal_plane_symmetry_qc: INVALID_ADULT_FDI")
    if fdi not in _VALID_FDI:
        raise OcclusalPlaneSymmetryStepError("occlusal_plane_symmetry_qc: INVALID_ADULT_FDI")
    return fdi


def _a217_coerce_vec3(value: object, code_prefix: str) -> Tuple[float, float, float]:
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise OcclusalPlaneSymmetryStepError(f"{code_prefix}: INVALID_VEC3_LENGTH")
        return (
            _a217_coerce_float(value[0], code_prefix),  # type: ignore[index]
            _a217_coerce_float(value[1], code_prefix),  # type: ignore[index]
            _a217_coerce_float(value[2], code_prefix),  # type: ignore[index]
        )
    if vtype is _a217_NP_NDARRAY:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == _a217_NP_BOOL:  # type: ignore[union-attr]
            raise OcclusalPlaneSymmetryStepError(f"{code_prefix}: INVALID_VEC3_ARRAY")
        return (
            _a217_coerce_float(arr[0], code_prefix),  # type: ignore[index]
            _a217_coerce_float(arr[1], code_prefix),  # type: ignore[index]
            _a217_coerce_float(arr[2], code_prefix),  # type: ignore[index]
        )
    raise OcclusalPlaneSymmetryStepError(f"{code_prefix}: INVALID_VEC3_CONTAINER")


def _a217_coerce_landmarks(
    landmarks: object,
) -> Tuple[Tuple[ArchLandmarkPointSpec, ...], str, Dict[int, Tuple[float, float, float]]]:
    """Coerce caller landmarks into validated single-arch ``ArchLandmarkPointSpec`` tuple."""
    if isinstance(landmarks, (str, bytes, bytearray)):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc: INVALID_LANDMARKS_CONTAINER"
        )

    raw_items: List[Tuple[int, Optional[str], Optional[str], Tuple[float, float, float]]] = []
    if isinstance(landmarks, _a217_Mapping):
        try:
            items_list = list(landmarks.items())
        except (TypeError, ValueError, RuntimeError, AttributeError, LookupError):
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: INVALID_LANDMARKS_CONTAINER"
            ) from None
        if len(items_list) == 0:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: EMPTY_ARCH_LANDMARKS"
            )
        if len(items_list) > _a217_MAX_ADAPTER_LANDMARKS:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: MAX_LANDMARKS_EXCEEDED"
            )
        for k_raw, pt_raw in items_list:
            fdi = _a217_coerce_fdi(k_raw)
            pt = _a217_coerce_vec3(pt_raw, "occlusal_plane_symmetry_qc")
            raw_items.append((fdi, None, None, pt))
    elif type(landmarks) in (list, tuple):
        if len(landmarks) == 0:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: EMPTY_ARCH_LANDMARKS"
            )
        if len(landmarks) > _a217_MAX_ADAPTER_LANDMARKS:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: MAX_LANDMARKS_EXCEEDED"
            )
        for item in landmarks:
            itype = type(item)
            if itype is _ArchLandmarkPointSpec:
                try:
                    ld = _validate_strict_dataclass_dict(
                        item,
                        _LANDMARK_FIELDS,
                        label="landmark",
                        expected_type=_ArchLandmarkPointSpec,
                    )
                except _PhiF06GuardError:
                    raise OcclusalPlaneSymmetryStepError(
                        "occlusal_plane_symmetry_qc: INVALID_LANDMARK_SPEC"
                    ) from None
                fdi = _a217_coerce_fdi(ld["fdi_tooth"])
                side = ld["side"]
                if type(side) is not str or side not in _VALID_SIDES:
                    raise OcclusalPlaneSymmetryStepError(
                        "occlusal_plane_symmetry_qc: INVALID_ARCH_SIDE"
                    )
                lid = ld["landmark_id"]
                if type(lid) is not str:
                    raise OcclusalPlaneSymmetryStepError(
                        "occlusal_plane_symmetry_qc: INVALID_LANDMARK_ID"
                    )
                pt = _a217_coerce_vec3(ld["cusp_point_lps"], "occlusal_plane_symmetry_qc")
                raw_items.append((fdi, side, lid, pt))
            elif itype is tuple and len(item) == 2:
                fdi = _a217_coerce_fdi(item[0])
                pt = _a217_coerce_vec3(item[1], "occlusal_plane_symmetry_qc")
                raw_items.append((fdi, None, None, pt))
            elif itype is dict and all(type(k) is str for k in item):
                kset = set(item.keys())
                if not _a217_LANDMARK_DICT_REQUIRED_KEYS.issubset(kset) or not kset.issubset(
                    _a217_LANDMARK_DICT_ALLOWED_KEYS
                ):
                    raise OcclusalPlaneSymmetryStepError(
                        "occlusal_plane_symmetry_qc: INVALID_LANDMARK_DICT_KEYS"
                    )
                fdi = _a217_coerce_fdi(item["fdi_tooth"])
                pt = _a217_coerce_vec3(item["cusp_point_lps"], "occlusal_plane_symmetry_qc")
                side_val: Optional[str] = None
                if "side" in item:
                    raw_side = item["side"]
                    if type(raw_side) is not str or raw_side not in _VALID_SIDES:
                        raise OcclusalPlaneSymmetryStepError(
                            "occlusal_plane_symmetry_qc: INVALID_ARCH_SIDE"
                        )
                    side_val = raw_side
                lid_val: Optional[str] = None
                if "landmark_id" in item:
                    raw_lid = item["landmark_id"]
                    if type(raw_lid) is not str:
                        raise OcclusalPlaneSymmetryStepError(
                            "occlusal_plane_symmetry_qc: INVALID_LANDMARK_ID"
                        )
                    lid_val = raw_lid
                raw_items.append((fdi, side_val, lid_val, pt))
            else:
                raise OcclusalPlaneSymmetryStepError(
                    "occlusal_plane_symmetry_qc: INVALID_LANDMARK_ITEM"
                )
    else:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc: INVALID_LANDMARKS_CONTAINER"
        )

    arch_kind: Optional[str] = None
    seen_fdi: set = set()
    seen_lid_keys: set = set()
    by_fdi: Dict[int, Tuple[float, float, float]] = {}
    specs: List[ArchLandmarkPointSpec] = []

    for fdi, explicit_side, explicit_lid, pt in raw_items:
        cur_arch = "maxilla" if fdi in _UPPER_FDI else "mandible"
        if arch_kind is None:
            arch_kind = cur_arch
        elif arch_kind != cur_arch:
            raise OcclusalPlaneSymmetryStepError("occlusal_plane_symmetry_qc: MIXED_ARCH_FDI")

        expected_side = "right" if fdi // 10 in (1, 4) else "left"
        if explicit_side is not None and explicit_side != expected_side:
            raise OcclusalPlaneSymmetryStepError("occlusal_plane_symmetry_qc: SIDE_FDI_MISMATCH")

        if fdi in seen_fdi:
            raise OcclusalPlaneSymmetryStepError("occlusal_plane_symmetry_qc: DUPLICATE_FDI_TOOTH")
        seen_fdi.add(fdi)

        lid_candidate = f"FDI-{fdi}" if explicit_lid is None else explicit_lid
        try:
            clean_lid = _guard_id(lid_candidate, "landmark_id")
        except OcclusalPlaneSymmetryStepError:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: INVALID_LANDMARK_ID"
            ) from None
        ckey = _canonical_id_key(clean_lid)
        if ckey in seen_lid_keys:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: DUPLICATE_LANDMARK_ID"
            )
        seen_lid_keys.add(ckey)

        try:
            spec = _ArchLandmarkPointSpec(
                landmark_id=clean_lid,
                side=expected_side,
                fdi_tooth=fdi,
                cusp_point_lps=pt,
            )
        except (
            _OcclusalPlaneSymmetryError,
            _PhiF06GuardError,
            ValueError,
            TypeError,
            ArithmeticError,
        ):
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: INVALID_LANDMARK_SPEC"
            ) from None
        specs.append(spec)
        by_fdi[fdi] = pt

    assert arch_kind is not None
    return tuple(specs), arch_kind, by_fdi


def _a217_build_cranial_frame(
    cranial_frame: Optional[object],
    *,
    preset: OcclusalPlaneSymmetryQCPreset,
    arch_kind: str,
    by_fdi: Dict[int, Tuple[float, float, float]],
) -> Tuple[
    CranialReferenceFrameSpec,
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
    bool,
    str,
]:
    """Validate explicit cranial frame or synthesize unbiased contralateral-pair origin frame."""
    if cranial_frame is not None:
        if type(cranial_frame) is _CranialReferenceFrameSpec:
            try:
                raw_cf = _validate_strict_dataclass_dict(
                    cranial_frame,
                    _CRANIAL_FIELDS,
                    label="cranial_frame",
                    expected_type=_CranialReferenceFrameSpec,
                )
            except _PhiF06GuardError:
                raise OcclusalPlaneSymmetryStepError(
                    "occlusal_plane_symmetry_qc: INVALID_CRANIAL_FRAME"
                ) from None
            origin = _a217_coerce_vec3(
                raw_cf["facial_midline_origin_lps"], "occlusal_plane_symmetry_qc"
            )
            l_dir = _a217_coerce_vec3(
                raw_cf["right_to_left_dir_lps"], "occlusal_plane_symmetry_qc"
            )
            a_dir = _a217_coerce_vec3(
                raw_cf["posterior_to_anterior_dir_lps"], "occlusal_plane_symmetry_qc"
            )
            s_dir = _a217_coerce_vec3(
                raw_cf["inferior_to_superior_dir_lps"], "occlusal_plane_symmetry_qc"
            )
            spec = cranial_frame
        elif (
            type(cranial_frame) is dict
            and all(type(k) is str for k in cranial_frame)
            and set(cranial_frame.keys()) == _CRANIAL_FIELDS
        ):
            origin = _a217_coerce_vec3(
                cranial_frame["facial_midline_origin_lps"], "occlusal_plane_symmetry_qc"
            )
            l_dir = _a217_coerce_vec3(
                cranial_frame["right_to_left_dir_lps"], "occlusal_plane_symmetry_qc"
            )
            a_dir = _a217_coerce_vec3(
                cranial_frame["posterior_to_anterior_dir_lps"], "occlusal_plane_symmetry_qc"
            )
            s_dir = _a217_coerce_vec3(
                cranial_frame["inferior_to_superior_dir_lps"], "occlusal_plane_symmetry_qc"
            )
            try:
                spec = _CranialReferenceFrameSpec(
                    facial_midline_origin_lps=origin,
                    right_to_left_dir_lps=l_dir,
                    posterior_to_anterior_dir_lps=a_dir,
                    inferior_to_superior_dir_lps=s_dir,
                )
            except (
                _OcclusalPlaneSymmetryError,
                _PhiF06GuardError,
                _FrameError,
                ValueError,
                TypeError,
                ArithmeticError,
            ):
                raise OcclusalPlaneSymmetryStepError(
                    "occlusal_plane_symmetry_qc: INVALID_CRANIAL_FRAME"
                ) from None
        else:
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: INVALID_CRANIAL_FRAME"
            )

        try:
            l_hat = _safe_unit3(l_dir, "cranial_l")
            a_hat = _safe_unit3(a_dir, "cranial_a")
            s_hat = _safe_unit3(s_dir, "cranial_s")
            t_mat = _a217_NP_EYE(4, dtype=_a217_NP_FLOAT64)
            t_mat[:3, 0] = l_hat
            t_mat[:3, 1] = (-a_hat[0], -a_hat[1], -a_hat[2])
            t_mat[:3, 2] = s_hat
            t_mat[:3, 3] = origin
            _assert_rigid(t_mat, tol=1e-8, name="cranial_frame")
        except (
            OcclusalPlaneSymmetryStepError,
            _FrameError,
            ValueError,
            TypeError,
            ArithmeticError,
        ):
            raise OcclusalPlaneSymmetryStepError(
                "occlusal_plane_symmetry_qc: INVALID_CRANIAL_FRAME"
            ) from None
        return spec, origin, l_hat, a_hat, s_hat, False, "caller_supplied"

    # Opus 217-2: Unbiased SE(3)-equivariant origin from mean of matched contralateral
    # FDI pair midpoints (1x<->2x or 4x<->3x), falling back to AABB only when zero pairs exist.
    if arch_kind == "maxilla":
        fdi_pairs = [(10 + d, 20 + d) for d in range(1, 9)]
    else:
        fdi_pairs = [(40 + d, 30 + d) for d in range(1, 9)]

    pair_midpoints: List[Tuple[float, float, float]] = []
    for r_fdi, l_fdi in fdi_pairs:
        if r_fdi in by_fdi and l_fdi in by_fdi:
            rp = by_fdi[r_fdi]
            lp = by_fdi[l_fdi]
            pair_midpoints.append(
                (
                    0.5 * (rp[0] + lp[0]),
                    0.5 * (rp[1] + lp[1]),
                    0.5 * (rp[2] + lp[2]),
                )
            )

    if pair_midpoints:
        inv_n = 1.0 / float(len(pair_midpoints))
        origin = (
            _clean_zero(sum(m[0] for m in pair_midpoints) * inv_n),
            _clean_zero(sum(m[1] for m in pair_midpoints) * inv_n),
            _clean_zero(sum(m[2] for m in pair_midpoints) * inv_n),
        )
        origin_method = "contralateral_pair_midpoints"
    else:
        pts = [by_fdi[k] for k in sorted(by_fdi)]
        origin = (
            _clean_zero(0.5 * (min(p[0] for p in pts) + max(p[0] for p in pts))),
            _clean_zero(0.5 * (min(p[1] for p in pts) + max(p[1] for p in pts))),
            _clean_zero(0.5 * (min(p[2] for p in pts) + max(p[2] for p in pts))),
        )
        origin_method = "landmark_aabb_fallback"

    l_hat = preset.assumed_right_to_left_dir_lps
    a_hat = preset.assumed_posterior_to_anterior_dir_lps
    s_hat = preset.assumed_inferior_to_superior_dir_lps
    try:
        spec = _CranialReferenceFrameSpec(
            facial_midline_origin_lps=origin,
            right_to_left_dir_lps=l_hat,
            posterior_to_anterior_dir_lps=a_hat,
            inferior_to_superior_dir_lps=s_hat,
        )
    except (
        _OcclusalPlaneSymmetryError,
        _PhiF06GuardError,
        _FrameError,
        ValueError,
        TypeError,
        ArithmeticError,
    ):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc: INVALID_ASSUMED_CRANIAL_FRAME"
        ) from None
    return spec, origin, l_hat, a_hat, s_hat, True, origin_method


def _a217_build_dental_midline(
    dental_midline: Optional[object],
    *,
    preset: OcclusalPlaneSymmetryQCPreset,
    arch_kind: str,
    by_fdi: Dict[int, Tuple[float, float, float]],
    cf_origin: Tuple[float, float, float],
    cf_a_hat: Tuple[float, float, float],
    cf_s_hat: Tuple[float, float, float],
) -> Tuple[DentalMidlineSpec, bool]:
    """Validate explicit dental midline or synthesize arch-consistent zenith offset."""
    if dental_midline is not None:
        if type(dental_midline) is _DentalMidlineSpec:
            try:
                _validate_strict_dataclass_dict(
                    dental_midline,
                    _MIDLINE_FIELDS,
                    label="dental_midline",
                    expected_type=_DentalMidlineSpec,
                )
            except _PhiF06GuardError:
                raise OcclusalPlaneSymmetryStepError(
                    "occlusal_plane_symmetry_qc: INVALID_DENTAL_MIDLINE"
                ) from None
            return dental_midline, False
        if (
            type(dental_midline) is dict
            and all(type(k) is str for k in dental_midline)
            and set(dental_midline.keys()) == _MIDLINE_FIELDS
        ):
            inc = _a217_coerce_vec3(
                dental_midline["incisal_contact_lps"], "occlusal_plane_symmetry_qc"
            )
            gin = _a217_coerce_vec3(
                dental_midline["gingival_zenith_mid_lps"], "occlusal_plane_symmetry_qc"
            )
            try:
                return (
                    _DentalMidlineSpec(incisal_contact_lps=inc, gingival_zenith_mid_lps=gin),
                    False,
                )
            except (
                _OcclusalPlaneSymmetryError,
                _PhiF06GuardError,
                ValueError,
                TypeError,
                ArithmeticError,
            ):
                raise OcclusalPlaneSymmetryStepError(
                    "occlusal_plane_symmetry_qc: INVALID_DENTAL_MIDLINE"
                ) from None
        raise OcclusalPlaneSymmetryStepError("occlusal_plane_symmetry_qc: INVALID_DENTAL_MIDLINE")

    r_central, l_central = (11, 21) if arch_kind == "maxilla" else (41, 31)
    if r_central in by_fdi and l_central in by_fdi:
        rp = by_fdi[r_central]
        lp = by_fdi[l_central]
        inc_pt = (
            _clean_zero(0.5 * (rp[0] + lp[0])),
            _clean_zero(0.5 * (rp[1] + lp[1])),
            _clean_zero(0.5 * (rp[2] + lp[2])),
        )
    elif r_central in by_fdi:
        inc_pt = by_fdi[r_central]
    elif l_central in by_fdi:
        inc_pt = by_fdi[l_central]
    else:
        # Deterministic permutation-invariant anterior-most landmark selection.
        best_fdi: Optional[int] = None
        best_proj: float = -math.inf
        for fdi in sorted(by_fdi):
            pt = by_fdi[fdi]
            proj = _dot3(_sub3(pt, cf_origin, "anterior_pick"), cf_a_hat, "anterior_pick")
            if best_fdi is None or proj > best_proj:
                best_fdi = fdi
                best_proj = proj
        assert best_fdi is not None
        inc_pt = by_fdi[best_fdi]

    # Opus 217-3: Verified against ivn/occlusal_plane_symmetry_qc.py:875-878:
    # v_s = (zenith - incisal) . S_hat must be > 0 for maxilla (+1.0) and < 0 for mandible (-1.0).
    s_sign = 1.0 if arch_kind == "maxilla" else -1.0
    offset = s_sign * preset.assumed_midline_zenith_offset_mm
    gin_pt = (
        _clean_zero(inc_pt[0] + offset * cf_s_hat[0]),
        _clean_zero(inc_pt[1] + offset * cf_s_hat[1]),
        _clean_zero(inc_pt[2] + offset * cf_s_hat[2]),
    )
    try:
        return (
            _DentalMidlineSpec(incisal_contact_lps=inc_pt, gingival_zenith_mid_lps=gin_pt),
            True,
        )
    except (
        _OcclusalPlaneSymmetryError,
        _PhiF06GuardError,
        ValueError,
        TypeError,
        ArithmeticError,
    ):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc: INVALID_ASSUMED_DENTAL_MIDLINE"
        ) from None


def _a217_dedup_reasons(reasons: Sequence[str]) -> Tuple[str, ...]:
    seen: set = set()
    out: List[str] = []
    for item in reasons:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _a217_compute_effective_verdict(
    *,
    upstream_status: str,
    upstream_reasons: Sequence[str],
    cranial_frame_assumed: bool,
    dental_midline_assumed: bool,
) -> Tuple[str, bool, Tuple[str, ...], Tuple[str, ...]]:
    adapter_list: List[str] = []
    if cranial_frame_assumed:
        adapter_list.append(_a217_REASON_CRANIAL_ASSUMED)
    if dental_midline_assumed:
        adapter_list.append(_a217_REASON_MIDLINE_UNMEASURED)
    adapter_reasons = tuple(adapter_list)
    combined_reasons = _a217_dedup_reasons(tuple(upstream_reasons) + adapter_reasons)

    if upstream_status == "FAIL":
        effective_status = "FAIL"
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
    else:
        effective_status = "PASS"

    effective_passed = effective_status == "PASS"
    return effective_status, effective_passed, combined_reasons, adapter_reasons


def evaluate_chairside_occlusal_plane_symmetry_qc(
    landmarks: _a217_Union[_a217_Mapping[int, Sequence[float]], Sequence[Any]],
    *,
    cranial_frame: Optional[_a217_Union[CranialReferenceFrameSpec, Dict[str, Any]]] = None,
    dental_midline: Optional[_a217_Union[DentalMidlineSpec, Dict[str, Any]]] = None,
    preset_path: Optional[_a217_Union[_a217_Path, str, _a217_os.PathLike]] = None,
    case_tag: str = "step6_occlusal_symmetry_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python read-only chairside adapter for V2-150 occlusal-plane & arch-symmetry QC.

    - Loads zero-echo ``ESTIMATED`` preset (``draft_ai``, ``requires_doctor_confirmation=True``).
    - Uses unbiased SE(3)-equivariant contralateral-pair midpoint origin when ``cranial_frame``
      is omitted (falling back to AABB only when zero bilateral pairs exist).
    - Sets ``midline_metrics_assumed = (dental_midline is None or cranial_frame is None)`` so
      synthesized midline values are never presented as measured clinical numbers.
    - Enforces Rule 5: omits of ``cranial_frame`` or ``dental_midline`` downgrade engine
      ``PASS`` to ``UNKNOWN`` while preserving engine ``FAIL`` with assumption disclosure.
    """
    try:
        clean_tag = _guard_id(case_tag, "case_tag")
    except OcclusalPlaneSymmetryStepError:
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc: INVALID_CASE_TAG"
        ) from None

    if review_graph is not None:
        _validate_review_graph(review_graph)

    preset = load_occlusal_plane_symmetry_qc_preset(preset_path)

    try:
        lm_specs, arch_kind, by_fdi = _a217_coerce_landmarks(landmarks)
        (
            cf_spec,
            cf_origin,
            _cf_l_hat,
            cf_a_hat,
            cf_s_hat,
            cranial_frame_assumed,
            origin_method,
        ) = _a217_build_cranial_frame(
            cranial_frame,
            preset=preset,
            arch_kind=arch_kind,
            by_fdi=by_fdi,
        )
        dm_spec, dental_midline_assumed = _a217_build_dental_midline(
            dental_midline,
            preset=preset,
            arch_kind=arch_kind,
            by_fdi=by_fdi,
            cf_origin=cf_origin,
            cf_a_hat=cf_a_hat,
            cf_s_hat=cf_s_hat,
        )
        qc = _a217_EVAL_QC_FN(
            lm_specs,
            cranial_frame=cf_spec,
            dental_midline=dm_spec,
            thresholds=preset.thresholds,
            case_id=clean_tag,
        )
        diag = _a217_DIAGNOSTICS_FN((qc,), case_tag=clean_tag, review_graph=review_graph)
    except OcclusalPlaneSymmetryStepError:
        raise
    except (
        _OcclusalPlaneSymmetryError,
        _PhiF06GuardError,
        _FrameError,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        AttributeError,
        RuntimeError,
    ):
        raise OcclusalPlaneSymmetryStepError(
            "occlusal_plane_symmetry_qc: EVALUATION_FAILED"
        ) from None

    upstream_status: str = diag["status"]
    upstream_reasons: Tuple[str, ...] = tuple(diag["blocking_reasons"])
    case_row: Dict[str, Any] = diag["cases"][0]

    effective_status, effective_passed, failure_reasons, adapter_reasons = (
        _a217_compute_effective_verdict(
            upstream_status=upstream_status,
            upstream_reasons=upstream_reasons,
            cranial_frame_assumed=cranial_frame_assumed,
            dental_midline_assumed=dental_midline_assumed,
        )
    )
    midline_metrics_assumed = dental_midline_assumed or cranial_frame_assumed

    return {
        "qc": qc,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "effective_status": effective_status,
        "passed": effective_passed,
        "failure_reasons": failure_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "arch": case_row["arch"],
        "n_landmarks": case_row["n_landmarks"],
        "n_bilateral_pairs": case_row["n_bilateral_pairs"],
        "cranial_frame_assumed": cranial_frame_assumed,
        "dental_midline_assumed": dental_midline_assumed,
        "midline_metrics_assumed": midline_metrics_assumed,
        "cranial_origin_method": origin_method,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a217_valid_opt_float(
    value: Any, *, min_val: Optional[float], max_val: float
) -> bool:
    if value is None:
        return True
    if type(value) is not float or not _a217_ISFINITE(value):
        return False
    if min_val is not None and value < min_val:
        return False
    if abs(value) > max_val:
        return False
    return True


def _a217_valid_req_float(
    value: Any, *, min_val: float, max_val: float
) -> bool:
    return (
        type(value) is float
        and _a217_ISFINITE(value)
        and min_val <= value <= max_val
    )


def _a217_validate_status_lines(lines: Tuple[str, ...]) -> Optional[str]:
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return None
        try:
            _validate_clean_identifier(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a217_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
            _check_identifier_markers(line, "status_line")
        except _PhiF06GuardError:
            return None
    return "\n".join(lines)


def format_occlusal_plane_symmetry_qc_status(
    bundle: Optional[_a217_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for occlusal-plane & arch-symmetry QC.

    - Zero forward/back slashes, zero micro symbols, and full F06/PHI validation per line.
    - Independently re-verifies Rule-5 downgrade flags, ``midline_metrics_assumed``, and
      diagnostics consistency; returns static ``UNKNOWN (QC_UNAVAILABLE)`` on tamper/error.
    - Never prints fabricated ``0.0`` midline metrics when ``midline_metrics_assumed`` is
      ``True`` (prints ``chưa đo`` instead).
    - Preserves verified ``FAIL`` via static ``_a217_FAIL_QC_STATUS`` fallback if display
      sanitization ever rejects rendered prose.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a217_Mapping):
        return _a217_UNKNOWN_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_confirm = bundle.get("requires_doctor_confirmation")
    disclaimer_vi = bundle.get("disclaimer_vi")
    upstream_status = bundle.get("upstream_status")
    bundle_status = bundle.get("status")
    bundle_eff_status = bundle.get("effective_status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    arch = bundle.get("arch")
    n_landmarks = bundle.get("n_landmarks")
    n_pairs = bundle.get("n_bilateral_pairs")
    cranial_assumed = bundle.get("cranial_frame_assumed")
    midline_assumed = bundle.get("dental_midline_assumed")
    midline_metrics_assumed = bundle.get("midline_metrics_assumed")
    origin_method = bundle.get("cranial_origin_method")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _a217_ALLOWED_PRESET_SOURCES
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or type(req_confirm) is not bool
        or req_confirm is not True
        or type(upstream_status) is not str
        or upstream_status not in ("PASS", "FAIL")
        or type(bundle_status) is not str
        or bundle_status not in ("PASS", "FAIL", "UNKNOWN")
        or type(bundle_eff_status) is not str
        or bundle_eff_status != bundle_status
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
        or type(arch) is not str
        or arch not in ("maxilla", "mandible")
        or type(n_landmarks) is not int
        or not (1 <= n_landmarks <= _a217_MAX_ADAPTER_LANDMARKS)
        or type(n_pairs) is not int
        or not (0 <= n_pairs <= _a217_MAX_ADAPTER_LANDMARKS // 2)
        or type(cranial_assumed) is not bool
        or type(midline_assumed) is not bool
        or type(midline_metrics_assumed) is not bool
        or midline_metrics_assumed != (cranial_assumed or midline_assumed)
        or type(origin_method) is not str
        or origin_method not in _a217_ALLOWED_ORIGIN_METHODS
    ):
        return _a217_UNKNOWN_QC_STATUS

    expected_origin_method = (
        "caller_supplied"
        if not cranial_assumed
        else ("contralateral_pair_midpoints" if n_pairs > 0 else "landmark_aabb_fallback")
    )
    if origin_method != expected_origin_method:
        return _a217_UNKNOWN_QC_STATUS

    try:
        _a217_validate_preset_disclaimer(disclaimer_vi)
    except OcclusalPlaneSymmetryStepError:
        return _a217_UNKNOWN_QC_STATUS

    if any(type(r) is not str or r not in _a217_COMBINED_ALLOWED_REASONS for r in bundle_reasons):
        return _a217_UNKNOWN_QC_STATUS
    if any(type(r) is not str or r not in _a217_ADAPTER_REASON_SET for r in bundle_adapter_reasons):
        return _a217_UNKNOWN_QC_STATUS

    diag_kind = diag.get("diagnostics_kind")
    diag_status = diag.get("status")
    diag_overall = diag.get("overall_status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("blocking_reasons")
    diag_cases = diag.get("cases")
    if (
        diag_kind != "occlusal_plane_symmetry_qc"
        or type(diag_status) is not str
        or diag_status != upstream_status
        or diag_overall != upstream_status
        or type(diag_passed) is not bool
        or diag_passed != (upstream_status == "PASS")
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
        or diag.get("not_for_clinical_use") is not True
        or not isinstance(diag_reasons, (list, tuple))
        or len(set(diag_reasons)) != len(diag_reasons)
        or any(type(r) is not str or r not in _ALLOWED_REASONS_SET for r in diag_reasons)
        or (upstream_status == "PASS" and len(diag_reasons) != 0)
        or (upstream_status == "FAIL" and len(diag_reasons) == 0)
        or type(diag_cases) is not list
        or len(diag_cases) != 1
        or type(diag_cases[0]) is not dict
    ):
        return _a217_UNKNOWN_QC_STATUS

    case_row = diag_cases[0]
    case_reasons = case_row.get("failure_reasons")
    if (
        case_row.get("status") != upstream_status
        or case_row.get("passed") is not (upstream_status == "PASS")
        or case_row.get("arch") != arch
        or case_row.get("n_landmarks") != n_landmarks
        or case_row.get("n_bilateral_pairs") != n_pairs
        or not isinstance(case_reasons, (list, tuple))
        or tuple(case_reasons) != tuple(diag_reasons)
    ):
        return _a217_UNKNOWN_QC_STATUS

    cant_deg = case_row.get("occlusal_cant_deg")
    pitch_deg = case_row.get("occlusal_pitch_deg")
    res_rms = case_row.get("plane_residual_rms_mm")
    shift_mm = case_row.get("dental_midline_shift_mm")
    mid_cant_deg = case_row.get("dental_midline_cant_deg")
    left_spee = case_row.get("left_curve_of_spee_depth_mm")
    right_spee = case_row.get("right_curve_of_spee_depth_mm")
    sym_rms = case_row.get("bilateral_symmetry_rms_mm")

    if (
        not _a217_valid_opt_float(cant_deg, min_val=0.0, max_val=_MAX_ANGLE_THR_DEG)
        or not _a217_valid_opt_float(pitch_deg, min_val=0.0, max_val=_MAX_ANGLE_THR_DEG)
        or not _a217_valid_opt_float(res_rms, min_val=0.0, max_val=_a217_MAX_COORD_MM)
        or not _a217_valid_req_float(shift_mm, min_val=0.0, max_val=_a217_MAX_COORD_MM)
        or not _a217_valid_req_float(mid_cant_deg, min_val=0.0, max_val=_MAX_ANGLE_THR_DEG)
        or not _a217_valid_opt_float(left_spee, min_val=None, max_val=_a217_MAX_COORD_MM)
        or not _a217_valid_opt_float(right_spee, min_val=None, max_val=_a217_MAX_COORD_MM)
        or not _a217_valid_opt_float(sym_rms, min_val=0.0, max_val=_a217_MAX_COORD_MM)
        or (n_pairs == 0 and sym_rms is not None)
        or (n_pairs > 0 and sym_rms is None)
    ):
        return _a217_UNKNOWN_QC_STATUS

    exp_status, exp_passed, exp_reasons, exp_adapter_reasons = _a217_compute_effective_verdict(
        upstream_status=upstream_status,
        upstream_reasons=diag_reasons,
        cranial_frame_assumed=cranial_assumed,
        dental_midline_assumed=midline_assumed,
    )
    if (
        bundle_status != exp_status
        or bundle_passed is not exp_passed
        or tuple(bundle_adapter_reasons) != exp_adapter_reasons
        or tuple(bundle_reasons) != exp_reasons
    ):
        return _a217_UNKNOWN_QC_STATUS

    # Bundle passed full tamper verification. Map reason codes through closed display table.
    display_reasons = tuple(_a217_REASON_DISPLAY[r] for r in exp_reasons)
    display_adapter = tuple(_a217_REASON_DISPLAY[r] for r in exp_adapter_reasons)

    arch_vi = "hàm trên" if arch == "maxilla" else "hàm dưới"
    if exp_status == "PASS":
        status_badge = "PASS"
    elif exp_status == "FAIL":
        status_badge = f"FAIL ({', '.join(display_reasons)})"
    else:
        status_badge = f"UNKNOWN ({', '.join(display_reasons)})"

    line1 = (
        f"{status_badge} · QC mặt phẳng nhai và đối xứng cung hàm ({arch_vi}, {n_landmarks} mốc) · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    frame_tag = " (giả định)" if cranial_assumed else ""
    cant_str = f"{cant_deg:.2f} độ{frame_tag}" if cant_deg is not None else "chưa xác định"
    pitch_str = f"{pitch_deg:.2f} độ{frame_tag}" if pitch_deg is not None else "chưa xác định"
    if midline_metrics_assumed:
        midline_str = "Đường giữa răng: chưa đo"
    else:
        midline_str = f"Đường giữa răng: lệch {shift_mm:.2f} mm, nghiêng {mid_cant_deg:.2f} độ"

    spee_l = f"{left_spee:.2f} mm" if left_spee is not None else "chưa xác định"
    spee_r = f"{right_spee:.2f} mm" if right_spee is not None else "chưa xác định"
    spee_tag = frame_tag if (left_spee is not None or right_spee is not None) else ""
    spee_str = f"trái {spee_l}, phải {spee_r}{spee_tag}"

    if sym_rms is None:
        sym_str = "chưa xác định"
    elif cranial_assumed:
        sym_str = f"{sym_rms:.2f} mm (giả định, {n_pairs} cặp)"
    else:
        sym_str = f"{sym_rms:.2f} mm ({n_pairs} cặp)"
    res_str = f"{res_rms:.2f} mm" if res_rms is not None else "chưa xác định"

    line2 = (
        f"Nghiêng ngang: {cant_str} · Dốc trước-sau: {pitch_str} · "
        f"{midline_str} · Đường cong Spee: {spee_str} · "
        f"Đối xứng cung hàm: {sym_str} · Sai số phẳng: {res_str}"
    )

    assumed_parts: List[str] = []
    if cranial_assumed:
        if origin_method == "contralateral_pair_midpoints":
            origin_vi = "gốc tọa độ từ trung điểm cặp răng đối xứng"
        else:
            origin_vi = "gốc tọa độ tạm theo khung bao mốc do thiếu cặp đối xứng"
        assumed_parts.append(f"hệ quy chiếu sọ mặt giả định theo trục quét CBCT ({origin_vi})")
    if midline_assumed:
        assumed_parts.append("đường giữa răng và đỉnh viền nướu chưa đo thực tế")

    if exp_status == "FAIL" and exp_adapter_reasons:
        dep_failed = [
            _a217_REASON_DISPLAY[r]
            for r in diag_reasons
            if (cranial_assumed and r in _a217_FRAME_DEPENDENT_FAIL_REASONS)
            or (midline_assumed and r in _a217_MIDLINE_DEPENDENT_FAIL_REASONS)
        ]
        if dep_failed:
            dep_vi = f"lỗi phụ thuộc giả định ({', '.join(dep_failed)})"
        else:
            dep_vi = "lỗi hình học cung răng không phụ thuộc riêng hệ quy chiếu nhưng vẫn cần đo thực tế"
        line3 = (
            f"Cảnh báo: FAIL tính trên giá trị giả định ({', '.join(display_adapter)}): "
            f"{'; '.join(assumed_parts)}; {dep_vi} — cần bác sĩ xác nhận."
        )
    elif exp_status == "UNKNOWN":
        line3 = (
            f"Giả định ({', '.join(display_adapter)}): {'; '.join(assumed_parts)}; "
            "giáng cấp UNKNOWN cho tới khi định vị đủ hệ quy chiếu sọ mặt và đường giữa nướu thực tế — "
            "cần bác sĩ xác nhận."
        )
    elif exp_status == "FAIL":
        line3 = (
            "Đầu vào: hệ quy chiếu sọ mặt và đường giữa nướu do người dùng cung cấp tường minh; "
            "phát hiện thông số vượt ngưỡng ước lượng nghiên cứu — cần bác sĩ xác nhận."
        )
    else:
        line3 = (
            "Đầu vào: hệ quy chiếu sọ mặt và đường giữa nướu do người dùng cung cấp tường minh; "
            "đạt mọi ngưỡng ước lượng nghiên cứu — cần bác sĩ xác nhận."
        )

    formatted = _a217_validate_status_lines((line1, line2, line3))
    if formatted is not None:
        return formatted
    # Opus X-2: Verified FAIL must never collapse to UNKNOWN on display sanitization fallback.
    return _a217_FAIL_QC_STATUS if exp_status == "FAIL" else _a217_UNKNOWN_QC_STATUS
