"""V2-117 (BSP-M4-02 / BSP-M4-04): Chairside Slicer logic wrapper for Dual-Scan
radiographic denture marker registration QC diagnostics.

Design guarantees:
- Pure Python (no Qt/MRML runtime dependency; Python 3.9+ AST clean).
- Direct reuse of ``ivn.phi_f06_guard`` (zero duplicated regexes, strict zero-echo errors).
- Tamper-proof and monkeypatch-proof: enforces exact dataclass types, ``__dict__``
  integrity (blocking ``EvilStr`` keys, ``@property``/descriptor shadowing, and extra
  attributes), bound original validators, and independent pure-Python algebraic &
  ``SO(3)`` cross-verification even if ``DualScanMarkerRegistrationQC.validate`` is
  monkeypatched.
- Emits detached, ``allow_nan=False`` JSON-safe summary with ``evidence_tier="ESTIMATED"``,
  ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``, ``phi_free=True``,
  and leaves ``ReviewGraph`` 100% immutable.
"""
from __future__ import annotations

import json
import math
from typing import Dict, FrozenSet, List, Optional, Tuple

from ivn.dual_scan_marker_qc import (
    DUAL_SCAN_FAILURE_REASON_SET,
    DUAL_SCAN_FAILURE_REASONS,
    DualScanMarkerQCError,
    DualScanMarkerRegistrationQC,
    DualScanMarkerThresholds,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph

__all__ = [
    "DualScanMarkerStepError",
    "dual_scan_marker_diagnostics",
]

# Capture immutable module-load bindings to defeat post-import monkeypatching.
_guard_clean_id = validate_clean_identifier
_guard_clean_payload = validate_clean_nested_payload
_guard_strict_dc_dict = validate_strict_dataclass_dict
_guard_closed_reasons = validate_closed_failure_reasons
_json_dumps = json.dumps

_BOUND_QC_CLS = DualScanMarkerRegistrationQC
_BOUND_THR_CLS = DualScanMarkerThresholds
_BOUND_QC_VALIDATE = DualScanMarkerRegistrationQC.validate
_BOUND_THR_VALIDATE = DualScanMarkerThresholds.validate
_BOUND_REASON_ORDER: Tuple[str, ...] = tuple(DUAL_SCAN_FAILURE_REASONS)
_BOUND_REASON_SET: FrozenSet[str] = frozenset(DUAL_SCAN_FAILURE_REASON_SET)

_EXPECTED_THR_FIELDS: FrozenSet[str] = frozenset(
    {
        "min_marker_count",
        "min_pairwise_marker_spacing_mm",
        "max_pairwise_length_mismatch_mm",
        "max_fre_rms_mm",
        "max_predicted_tre_mm",
        "min_marker_convex_span_mm",
        "min_non_coplanar_thickness_mm",
    }
)
_EXPECTED_QC_FIELDS: FrozenSet[str] = frozenset(
    {
        "case_id",
        "n_cbct_markers",
        "n_denture_markers",
        "n_target_points",
        "thresholds",
        "cbct_markers_lps",
        "denture_markers_lps",
        "target_implant_points_lps",
        "min_pairwise_marker_spacing_mm",
        "max_pairwise_length_mismatch_mm",
        "marker_convex_span_mm",
        "non_coplanar_thickness_mm",
        "cbct_centroid_lps",
        "denture_centroid_lps",
        "pca_singular_values_mm",
        "denture_pca_singular_values_mm",
        "principal_axes_lps",
        "principal_radii_mm",
        "reflection_detected",
        "kabsch_unconstrained_det",
        "rotation_denture_to_cbct_lps",
        "translation_denture_to_cbct_mm",
        "transform_denture_to_cbct_lps",
        "marker_residuals_mm",
        "fre_rms_mm",
        "max_marker_residual_mm",
        "estimated_fle_rms_mm",
        "target_lever_arm_factors",
        "predicted_target_tre_mm",
        "max_predicted_tre_mm",
        "passed",
        "status",
        "failure_reasons",
        "min_fle_rms_mm",
        "effective_fle_rms_mm",
        "frame",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "phi_free",
    }
)

_MAX_COORD_MM: float = 1.0e9
_MAX_MARKERS: int = 4096
_COLLINEAR_RADIUS_EPS: float = 1.0e-12
_BOUNDARY_REL_TOL: float = 1.0e-9
_SQRT_3: float = math.sqrt(3.0)


def _step_boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


class DualScanMarkerStepError(DualScanMarkerQCError):
    """Fail-closed zero-echo Slicer chairside Dual-Scan marker diagnostics error."""


def _step_float(
    val: object,
    label: str,
    *,
    non_negative: bool = False,
    strictly_positive: bool = False,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    if type(val) is not float or not math.isfinite(val):
        raise DualScanMarkerStepError(f"{label}: INVALID_FLOAT")
    if max_abs is not None and abs(val) > max_abs:
        raise DualScanMarkerStepError(f"{label}: FLOAT_OUT_OF_RANGE")
    if strictly_positive and val <= 0.0:
        raise DualScanMarkerStepError(f"{label}: NON_POSITIVE_FLOAT")
    if non_negative and val < 0.0:
        raise DualScanMarkerStepError(f"{label}: NEGATIVE_FLOAT")
    return val


def _step_vec3(val: object, label: str) -> Tuple[float, float, float]:
    if type(val) is not tuple or len(val) != 3:
        raise DualScanMarkerStepError(f"{label}: INVALID_VEC3")
    return (
        _step_float(val[0], f"{label}[0]"),
        _step_float(val[1], f"{label}[1]"),
        _step_float(val[2], f"{label}[2]"),
    )


def _step_points_tuple(val: object, label: str, expected_len: int) -> Tuple[Tuple[float, float, float], ...]:
    if type(val) is not tuple or len(val) != expected_len:
        raise DualScanMarkerStepError(f"{label}: INVALID_POINTS_TUPLE")
    return tuple(_step_vec3(pt, f"{label}[{idx}]") for idx, pt in enumerate(val))


def _step_two_pass_centered(
    pts: Tuple[Tuple[float, float, float], ...],
    label: str,
) -> Tuple[
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
    List[Tuple[float, float, float]],
]:
    n = float(len(pts))
    c0x = math.fsum(p[0] for p in pts) / n
    c0y = math.fsum(p[1] for p in pts) / n
    c0z = math.fsum(p[2] for p in pts) / n
    r0 = [(p[0] - c0x, p[1] - c0y, p[2] - c0z) for p in pts]
    dcx = math.fsum(r[0] for r in r0) / n
    dcy = math.fsum(r[1] for r in r0) / n
    dcz = math.fsum(r[2] for r in r0) / n
    cx, cy, cz = c0x + dcx, c0y + dcy, c0z + dcz
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz)):
        raise DualScanMarkerStepError(f"{label}: NON_FINITE_CENTROID")
    xc = [(r[0] - dcx, r[1] - dcy, r[2] - dcz) for r in r0]
    return (cx, cy, cz), (c0x, c0y, c0z), (dcx, dcy, dcz), xc


def _step_det3(m: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]) -> float:
    r0, r1, r2 = m
    return (
        r0[0] * (r1[1] * r2[2] - r1[2] * r2[1])
        - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
        + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0])
    )


def _step_mat3(
    val: object, label: str
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    if type(val) is not tuple or len(val) != 3:
        raise DualScanMarkerStepError(f"{label}: INVALID_MAT3")
    r0 = _step_vec3(val[0], f"{label}[0]")
    r1 = _step_vec3(val[1], f"{label}[1]")
    r2 = _step_vec3(val[2], f"{label}[2]")
    for i, ri in enumerate((r0, r1, r2)):
        for j, rj in enumerate((r0, r1, r2)):
            dot = ri[0] * rj[0] + ri[1] * rj[1] + ri[2] * rj[2]
            target = 1.0 if i == j else 0.0
            if not math.isfinite(dot) or abs(dot - target) > 1.0e-6:
                raise DualScanMarkerStepError(f"{label}: NOT_ORTHONORMAL")
    det = (
        r0[0] * (r1[1] * r2[2] - r1[2] * r2[1])
        - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
        + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0])
    )
    if not math.isfinite(det) or not (0.9999 < det < 1.0001):
        raise DualScanMarkerStepError(f"{label}: NOT_PROPER_SO3")
    return (r0, r1, r2)


def _step_mat4(
    val: object, label: str
) -> Tuple[
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
    Tuple[float, float, float, float],
]:
    if type(val) is not tuple or len(val) != 4:
        raise DualScanMarkerStepError(f"{label}: INVALID_MAT4")
    rows: List[Tuple[float, float, float, float]] = []
    for idx in range(4):
        row = val[idx]
        if type(row) is not tuple or len(row) != 4:
            raise DualScanMarkerStepError(f"{label}[{idx}]: INVALID_VEC4")
        rows.append(
            (
                _step_float(row[0], f"{label}[{idx}][0]"),
                _step_float(row[1], f"{label}[{idx}][1]"),
                _step_float(row[2], f"{label}[{idx}][2]"),
                _step_float(row[3], f"{label}[{idx}][3]"),
            )
        )
    if rows[3] != (0.0, 0.0, 0.0, 1.0):
        raise DualScanMarkerStepError(f"{label}: INVALID_BOTTOM_ROW")
    return (rows[0], rows[1], rows[2], rows[3])


def dual_scan_marker_diagnostics(
    qc_result: object,
    *,
    case_tag: str = "case",
    review_graph: Optional[object] = None,
) -> Dict[str, object]:
    """Produce a tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON summary.

    Enforces:
    - Exact ``DualScanMarkerRegistrationQC`` and ``DualScanMarkerThresholds`` runtime types
      and plain ``__dict__`` attribute maps via ``ivn.phi_f06_guard.validate_strict_dataclass_dict``.
    - PHI / DICOM PS3.15 / Vietnamese / F06 cleanliness on ``case_tag``, ``case_id``, and the
      complete output dictionary via ``ivn.phi_f06_guard`` (zero echo).
    - Full independent pure-Python algebraic, ``SO(3)``, PCA, FRE, Fitzpatrick TRE, and closed
      ``failure_reasons`` verification (immune to monkeypatching ``qc_result.validate``).
    - Strict ``ReviewGraph`` immutability (never invokes ``add``, ``transition``, or ``new_version``).
    """
    if review_graph is not None and not isinstance(review_graph, ReviewGraph):
        raise DualScanMarkerStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")

    try:
        clean_tag = _guard_clean_id(
            case_tag,
            field_name="case_tag",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
        raw = _guard_strict_dc_dict(
            qc_result,
            _EXPECTED_QC_FIELDS,
            label="qc_result",
            expected_type=_BOUND_QC_CLS,
        )
        thr_raw = _guard_strict_dc_dict(
            raw["thresholds"],
            _EXPECTED_THR_FIELDS,
            label="thresholds",
            expected_type=_BOUND_THR_CLS,
        )
        clean_case_id = _guard_clean_id(
            raw["case_id"],
            field_name="case_id",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
        reasons = _guard_closed_reasons(
            raw["failure_reasons"],
            _BOUND_REASON_SET,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise DualScanMarkerStepError(str(exc)) from None

    # Execute bound original validators AND current class validators (defense-in-depth).
    try:
        _BOUND_THR_VALIDATE(raw["thresholds"])  # type: ignore[arg-type]
        _BOUND_QC_VALIDATE(qc_result)  # type: ignore[arg-type]
        DualScanMarkerThresholds.validate(raw["thresholds"])  # type: ignore[arg-type]
        DualScanMarkerRegistrationQC.validate(qc_result)  # type: ignore[arg-type]
    except (DualScanMarkerQCError, PhiF06GuardError, TypeError, ValueError) as exc:
        if isinstance(exc, PhiF06GuardError):
            raise DualScanMarkerStepError(str(exc)) from None
        raise DualScanMarkerStepError("qc_result: VALIDATION_FAILED") from None

    # Independent pure-Python algebraic verification (defeats monkeypatching of .validate()).
    min_cnt_thr = thr_raw["min_marker_count"]
    if type(min_cnt_thr) is not int or min_cnt_thr < 3 or min_cnt_thr > _MAX_MARKERS:
        raise DualScanMarkerStepError("thresholds.min_marker_count: INVALID_INT")
    min_sp_thr = _step_float(
        thr_raw["min_pairwise_marker_spacing_mm"],
        "thresholds.min_pairwise_marker_spacing_mm",
        strictly_positive=True,
    )
    max_mm_thr = _step_float(
        thr_raw["max_pairwise_length_mismatch_mm"],
        "thresholds.max_pairwise_length_mismatch_mm",
        strictly_positive=True,
    )
    max_fre_thr = _step_float(thr_raw["max_fre_rms_mm"], "thresholds.max_fre_rms_mm", strictly_positive=True)
    max_tre_thr = _step_float(
        thr_raw["max_predicted_tre_mm"], "thresholds.max_predicted_tre_mm", strictly_positive=True
    )
    min_span_thr = _step_float(
        thr_raw["min_marker_convex_span_mm"], "thresholds.min_marker_convex_span_mm", strictly_positive=True
    )
    min_thick_thr = _step_float(
        thr_raw["min_non_coplanar_thickness_mm"],
        "thresholds.min_non_coplanar_thickness_mm",
        strictly_positive=True,
    )

    if (
        type(raw["frame"]) is not str
        or raw["frame"] != "CBCT_LPS"
        or type(raw["evidence_tier"]) is not str
        or raw["evidence_tier"] != "ESTIMATED"
        or type(raw["review_mode"]) is not str
        or raw["review_mode"] != "draft_ai"
        or type(raw["requires_doctor_confirmation"]) is not bool
        or raw["requires_doctor_confirmation"] is not True
        or type(raw["phi_free"]) is not bool
        or raw["phi_free"] is not True
        or type(raw["passed"]) is not bool
        or type(raw["status"]) is not str
        or raw["status"] not in ("PASS", "FAIL")
        or type(raw["reflection_detected"]) is not bool
    ):
        raise DualScanMarkerStepError("qc_result: GOVERNANCE_OR_FRAME_TAMPERED")

    canonical_reasons = tuple(r for r in _BOUND_REASON_ORDER if r in reasons)
    if reasons != canonical_reasons:
        raise DualScanMarkerStepError("failure_reasons: NON_CANONICAL_ORDER")

    n_p = raw["n_cbct_markers"]
    n_d = raw["n_denture_markers"]
    n_t = raw["n_target_points"]
    if (
        type(n_p) is not int
        or type(n_d) is not int
        or type(n_t) is not int
        or not (0 <= n_p <= _MAX_MARKERS and 0 <= n_d <= _MAX_MARKERS and 0 <= n_t <= _MAX_MARKERS)
    ):
        raise DualScanMarkerStepError("qc_result: INVALID_COUNTS")

    min_fle_floor = _step_float(raw["min_fle_rms_mm"], "min_fle_rms_mm", non_negative=True)
    cbct_pts = _step_points_tuple(raw["cbct_markers_lps"], "cbct_markers_lps", n_p)
    den_pts = _step_points_tuple(raw["denture_markers_lps"], "denture_markers_lps", n_d)
    tgt_pts = _step_points_tuple(raw["target_implant_points_lps"], "target_implant_points_lps", n_t)

    expected_reasons: List[str] = []

    if n_p != n_d or n_p < 3:
        if min(n_p, n_d) < min_cnt_thr:
            expected_reasons.append("INSUFFICIENT_MARKERS")
        if n_p != n_d:
            expected_reasons.append("MARKER_COUNT_MISMATCH")
        for nf in (
            "min_pairwise_marker_spacing_mm",
            "max_pairwise_length_mismatch_mm",
            "marker_convex_span_mm",
            "non_coplanar_thickness_mm",
            "cbct_centroid_lps",
            "denture_centroid_lps",
            "pca_singular_values_mm",
            "denture_pca_singular_values_mm",
            "principal_axes_lps",
            "principal_radii_mm",
            "kabsch_unconstrained_det",
            "rotation_denture_to_cbct_lps",
            "translation_denture_to_cbct_mm",
            "transform_denture_to_cbct_lps",
            "marker_residuals_mm",
            "fre_rms_mm",
            "max_marker_residual_mm",
            "estimated_fle_rms_mm",
            "effective_fle_rms_mm",
            "max_predicted_tre_mm",
        ):
            if raw[nf] is not None:
                raise DualScanMarkerStepError(f"qc_result.{nf}: EXPECTED_NONE")
        if raw["reflection_detected"] is not False:
            raise DualScanMarkerStepError("qc_result.reflection_detected: EXPECTED_FALSE")
        if n_t == 0:
            if raw["target_lever_arm_factors"] != () or raw["predicted_target_tre_mm"] != ():
                raise DualScanMarkerStepError("qc_result.predicted_target_tre_mm: EXPECTED_EMPTY")
        else:
            if raw["target_lever_arm_factors"] is not None or raw["predicted_target_tre_mm"] is not None:
                raise DualScanMarkerStepError("qc_result.predicted_target_tre_mm: EXPECTED_NONE")

        min_sp_out: Optional[float] = None
        max_mm_out: Optional[float] = None
        span_out: Optional[float] = None
        thick_out: Optional[float] = None
        cbct_c_out: Optional[List[float]] = None
        den_c_out: Optional[List[float]] = None
        pca_p_out: Optional[List[float]] = None
        pca_d_out: Optional[List[float]] = None
        axes_out: Optional[List[List[float]]] = None
        radii_out: Optional[List[float]] = None
        kabsch_det_out: Optional[float] = None
        rot_out: Optional[List[List[float]]] = None
        trans_out: Optional[List[float]] = None
        tf_out: Optional[List[List[float]]] = None
        resids_out: Optional[List[float]] = None
        fre_out: Optional[float] = None
        max_res_out: Optional[float] = None
        fle_out: Optional[float] = None
        eff_fle_out: Optional[float] = None
        levers_out: Optional[List[float]] = [] if n_t == 0 else None
        tres_out: Optional[List[float]] = [] if n_t == 0 else None
        max_tre_out: Optional[float] = None
    else:
        n_m = n_p
        inv_sqrt_n = 1.0 / math.sqrt(float(n_m))

        # Independent pure-Python geometric recomputation from stored marker coordinates.
        exp_pat_c, exp_pat_c0, exp_pat_dc, xc_pat = _step_two_pass_centered(cbct_pts, "cbct_markers_lps")
        exp_den_c, _, _, xc_den = _step_two_pass_centered(den_pts, "denture_markers_lps")

        exp_min_p = math.inf
        exp_min_d = math.inf
        exp_max_p = 0.0
        exp_max_d = 0.0
        exp_max_mm = 0.0
        for i in range(n_m - 1):
            px_i, py_i, pz_i = xc_pat[i]
            dx_i, dy_i, dz_i = xc_den[i]
            for j in range(i + 1, n_m):
                dp = math.hypot(px_i - xc_pat[j][0], py_i - xc_pat[j][1], pz_i - xc_pat[j][2])
                dd = math.hypot(dx_i - xc_den[j][0], dy_i - xc_den[j][1], dz_i - xc_den[j][2])
                if dp < exp_min_p:
                    exp_min_p = dp
                if dd < exp_min_d:
                    exp_min_d = dd
                if dp > exp_max_p:
                    exp_max_p = dp
                if dd > exp_max_d:
                    exp_max_d = dd
                d_diff = abs(dp - dd)
                if d_diff > exp_max_mm:
                    exp_max_mm = d_diff
        exp_min_sp = min(exp_min_p, exp_min_d)
        exp_span = min(exp_max_p, exp_max_d)

        min_sp = _step_float(raw["min_pairwise_marker_spacing_mm"], "min_pairwise_marker_spacing_mm", non_negative=True)
        max_mm = _step_float(
            raw["max_pairwise_length_mismatch_mm"], "max_pairwise_length_mismatch_mm", non_negative=True
        )
        span = _step_float(raw["marker_convex_span_mm"], "marker_convex_span_mm", non_negative=True)
        thick = _step_float(raw["non_coplanar_thickness_mm"], "non_coplanar_thickness_mm", non_negative=True)
        if not math.isclose(min_sp, exp_min_sp, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, exp_span)):
            raise DualScanMarkerStepError("min_pairwise_marker_spacing_mm: RECOMPUTATION_MISMATCH")
        if not math.isclose(max_mm, exp_max_mm, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, exp_span)):
            raise DualScanMarkerStepError("max_pairwise_length_mismatch_mm: RECOMPUTATION_MISMATCH")
        if not math.isclose(span, exp_span, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, exp_span)):
            raise DualScanMarkerStepError("marker_convex_span_mm: RECOMPUTATION_MISMATCH")
        if min_sp > span + 1.0e-9 * max(1.0, span):
            raise DualScanMarkerStepError("min_pairwise_marker_spacing_mm: EXCEEDS_SPAN")

        cbct_c = _step_vec3(raw["cbct_centroid_lps"], "cbct_centroid_lps")
        den_c = _step_vec3(raw["denture_centroid_lps"], "denture_centroid_lps")
        for a, b in zip(cbct_c, exp_pat_c):
            if not math.isclose(a, b, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, abs(b))):
                raise DualScanMarkerStepError("cbct_centroid_lps: RECOMPUTATION_MISMATCH")
        for a, b in zip(den_c, exp_den_c):
            if not math.isclose(a, b, rel_tol=1.0e-9, abs_tol=1.0e-11 * max(1.0, abs(b))):
                raise DualScanMarkerStepError("denture_centroid_lps: RECOMPUTATION_MISMATCH")

        pca_p = _step_vec3(raw["pca_singular_values_mm"], "pca_singular_values_mm")
        pca_d = _step_vec3(raw["denture_pca_singular_values_mm"], "denture_pca_singular_values_mm")
        for sv in (pca_p, pca_d):
            if sv[0] < 0.0 or sv[1] < 0.0 or sv[2] < 0.0:
                raise DualScanMarkerStepError("pca_singular_values_mm: NEGATIVE_SV")
            if sv[1] > sv[0] * (1.0 + 1.0e-9) + 1.0e-12 or sv[2] > sv[1] * (1.0 + 1.0e-9) + 1.0e-12:
                raise DualScanMarkerStepError("pca_singular_values_mm: UNSORTED_SV")

        frob_p = math.hypot(pca_p[0], pca_p[1], pca_p[2])
        frob_d = math.hypot(pca_d[0], pca_d[1], pca_d[2])
        lower_span = 2.0 * min(pca_p[0], pca_d[0]) * inv_sqrt_n
        upper_span = 2.0 * min(frob_p, frob_d)
        if span + 1.0e-9 * max(1.0, lower_span) < lower_span or span > upper_span + 1.0e-9 * max(1.0, upper_span):
            raise DualScanMarkerStepError("marker_convex_span_mm: PCA_SPAN_MISMATCH")
        if abs(frob_p - frob_d) > float(n_m) * max_mm + 1.0e-7 * max(1.0, frob_p, frob_d):
            raise DualScanMarkerStepError("max_pairwise_length_mismatch_mm: PCA_FROBENIUS_MISMATCH")

        exp_thick = 2.0 * min(pca_p[2], pca_d[2]) * inv_sqrt_n
        if not math.isclose(thick, exp_thick, rel_tol=1.0e-9, abs_tol=1.0e-12):
            raise DualScanMarkerStepError("non_coplanar_thickness_mm: PCA_THICKNESS_MISMATCH")

        axes = _step_mat3(raw["principal_axes_lps"], "principal_axes_lps")

        # Pure-Python covariance check: X_c^T X_c == sum_k pca_p[k]^2 * (axes[k] outer axes[k]).
        cov_p = [
            [math.fsum(p[r] * p[c] for p in xc_pat) for c in range(3)]
            for r in range(3)
        ]
        cov_p_scale = max(1.0, frob_p * frob_p)
        for r in range(3):
            for c in range(3):
                recon_rc = (
                    (pca_p[0] * pca_p[0]) * axes[0][r] * axes[0][c]
                    + (pca_p[1] * pca_p[1]) * axes[1][r] * axes[1][c]
                    + (pca_p[2] * pca_p[2]) * axes[2][r] * axes[2][c]
                )
                if abs(cov_p[r][c] - recon_rc) > 1.0e-7 * cov_p_scale:
                    raise DualScanMarkerStepError("principal_axes_lps: COVARIANCE_MISMATCH")

        # Pure-Python characteristic invariants of Y_c^T Y_c verify denture_pca_singular_values_mm.
        frob_d_meas = math.sqrt(math.fsum(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] for p in xc_den))
        if not math.isclose(frob_d, frob_d_meas, rel_tol=1.0e-8, abs_tol=1.0e-10 * max(1.0, frob_d_meas)):
            raise DualScanMarkerStepError("denture_pca_singular_values_mm: FROBENIUS_MISMATCH")
        if frob_d_meas > 0.0:
            _, exp2_d = math.frexp(frob_d_meas)
            inv_sd = math.ldexp(1.0, -exp2_d)
            yd_s = [(p[0] * inv_sd, p[1] * inv_sd, p[2] * inv_sd) for p in xc_den]
            cov_d_s = tuple(
                tuple(math.fsum(p[r] * p[c] for p in yd_s) for c in range(3))
                for r in range(3)
            )
            sd_s = (pca_d[0] * inv_sd, pca_d[1] * inv_sd, pca_d[2] * inv_sd)
            cov_d_frob_sq = math.fsum(cov_d_s[r][c] * cov_d_s[r][c] for r in range(3) for c in range(3))
            exp_cov_d_frob_sq = sd_s[0] ** 4 + sd_s[1] ** 4 + sd_s[2] ** 4
            if not math.isclose(cov_d_frob_sq, exp_cov_d_frob_sq, rel_tol=1.0e-6, abs_tol=1.0e-10):
                raise DualScanMarkerStepError("denture_pca_singular_values_mm: EIGEN_POWER2_MISMATCH")
            det_cov_d_s = _step_det3(cov_d_s)  # type: ignore[arg-type]
            exp_det_cov_d_s = (sd_s[0] * sd_s[1] * sd_s[2]) ** 2
            if not math.isclose(det_cov_d_s, exp_det_cov_d_s, rel_tol=1.0e-5, abs_tol=1.0e-10):
                raise DualScanMarkerStepError("denture_pca_singular_values_mm: EIGEN_DET_MISMATCH")

        radii = _step_vec3(raw["principal_radii_mm"], "principal_radii_mm")
        exp_f1 = math.hypot(pca_p[1], pca_p[2]) * inv_sqrt_n
        exp_f2 = math.hypot(pca_p[0], pca_p[2]) * inv_sqrt_n
        exp_f3 = math.hypot(pca_p[0], pca_p[1]) * inv_sqrt_n
        for r_m, r_e in zip(radii, (exp_f1, exp_f2, exp_f3)):
            if r_m < 0.0 or not math.isclose(r_m, r_e, rel_tol=1.0e-9, abs_tol=1.0e-12):
                raise DualScanMarkerStepError("principal_radii_mm: INERTIA_MISMATCH")

        f1_d = math.hypot(pca_d[1], pca_d[2]) * inv_sqrt_n
        rank_underdetermined = (
            exp_f1 <= _COLLINEAR_RADIUS_EPS * max(1.0, pca_p[0])
            or f1_d <= _COLLINEAR_RADIUS_EPS * max(1.0, pca_d[0])
        )

        min_sp_out = min_sp
        max_mm_out = max_mm
        span_out = span
        thick_out = thick
        cbct_c_out = [cbct_c[0], cbct_c[1], cbct_c[2]]
        den_c_out = [den_c[0], den_c[1], den_c[2]]
        pca_p_out = [pca_p[0], pca_p[1], pca_p[2]]
        pca_d_out = [pca_d[0], pca_d[1], pca_d[2]]
        axes_out = [list(axes[0]), list(axes[1]), list(axes[2])]
        radii_out = [radii[0], radii[1], radii[2]]

        if rank_underdetermined:
            if raw["reflection_detected"] is not False:
                raise DualScanMarkerStepError("reflection_detected: EXPECTED_FALSE")
            for nf in (
                "kabsch_unconstrained_det",
                "rotation_denture_to_cbct_lps",
                "translation_denture_to_cbct_mm",
                "transform_denture_to_cbct_lps",
                "marker_residuals_mm",
                "fre_rms_mm",
                "max_marker_residual_mm",
                "estimated_fle_rms_mm",
                "effective_fle_rms_mm",
                "max_predicted_tre_mm",
            ):
                if raw[nf] is not None:
                    raise DualScanMarkerStepError(f"qc_result.{nf}: EXPECTED_NONE")
            if n_t == 0:
                if raw["target_lever_arm_factors"] != () or raw["predicted_target_tre_mm"] != ():
                    raise DualScanMarkerStepError("predicted_target_tre_mm: EXPECTED_EMPTY")
            else:
                if raw["target_lever_arm_factors"] is not None or raw["predicted_target_tre_mm"] is not None:
                    raise DualScanMarkerStepError("predicted_target_tre_mm: EXPECTED_NONE")

            kabsch_det_out = None
            rot_out = None
            trans_out = None
            tf_out = None
            resids_out = None
            fre_out = None
            max_res_out = None
            fle_out = None
            eff_fle_out = None
            levers_out = [] if n_t == 0 else None
            tres_out = [] if n_t == 0 else None
            max_tre_out = None
        else:
            kabsch_det = _step_float(raw["kabsch_unconstrained_det"], "kabsch_unconstrained_det", max_abs=2.0)
            if not (0.999 < abs(kabsch_det) < 1.001):
                raise DualScanMarkerStepError("kabsch_unconstrained_det: INVALID_DET")
            if raw["reflection_detected"] and kabsch_det >= 0.0:
                raise DualScanMarkerStepError("reflection_detected: CONTRADICTS_DET")

            rot = _step_mat3(raw["rotation_denture_to_cbct_lps"], "rotation_denture_to_cbct_lps")
            trans = _step_vec3(raw["translation_denture_to_cbct_mm"], "translation_denture_to_cbct_mm")
            tf = _step_mat4(raw["transform_denture_to_cbct_lps"], "transform_denture_to_cbct_lps")
            for r_i in range(3):
                if tf[r_i][:3] != rot[r_i] or tf[r_i][3] != trans[r_i]:
                    raise DualScanMarkerStepError("transform_denture_to_cbct_lps: BLOCK_MISMATCH")

            # Pure-Python cross-covariance Kabsch symmetry & reflection sign verification.
            frob_p_meas = math.sqrt(math.fsum(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] for p in xc_pat))
            _, exp2_p = math.frexp(max(frob_p_meas, 1.0e-30))
            _, exp2_dn = math.frexp(max(frob_d_meas, 1.0e-30))
            inv_sp = math.ldexp(1.0, -exp2_p)
            inv_sdn = math.ldexp(1.0, -exp2_dn)
            h_mat = tuple(
                tuple(
                    math.fsum((xc_pat[k][r] * inv_sp) * (xc_den[k][c] * inv_sdn) for k in range(n_m))
                    for c in range(3)
                )
                for r in range(3)
            )
            h_frob = math.sqrt(math.fsum(h_mat[r][c] * h_mat[r][c] for r in range(3) for c in range(3)))
            det_h = _step_det3(h_mat)  # type: ignore[arg-type]
            if det_h < -1.0e-10 * max(1.0, h_frob ** 3):
                if not raw["reflection_detected"] or kabsch_det >= 0.0:
                    raise DualScanMarkerStepError("reflection_detected: CONTRADICTS_CROSS_COV_DET")
            elif det_h > 1.0e-10 * max(1.0, h_frob ** 3):
                if raw["reflection_detected"] or kabsch_det <= 0.0:
                    raise DualScanMarkerStepError("reflection_detected: CONTRADICTS_POSITIVE_CROSS_COV_DET")

            s_sym = [
                [
                    rot[0][r] * h_mat[0][c] + rot[1][r] * h_mat[1][c] + rot[2][r] * h_mat[2][c]
                    for c in range(3)
                ]
                for r in range(3)
            ]
            sym_tol = 1.0e-6 * max(1.0, h_frob)
            if (
                abs(s_sym[0][1] - s_sym[1][0]) > sym_tol
                or abs(s_sym[0][2] - s_sym[2][0]) > sym_tol
                or abs(s_sym[1][2] - s_sym[2][1]) > sym_tol
                or (s_sym[0][0] + s_sym[1][1] + s_sym[2][2]) < -sym_tol
            ):
                raise DualScanMarkerStepError("rotation_denture_to_cbct_lps: NON_OPTIMAL_KABSCH")

            mcx = rot[0][0] * den_c[0] + rot[0][1] * den_c[1] + rot[0][2] * den_c[2] + trans[0]
            mcy = rot[1][0] * den_c[0] + rot[1][1] * den_c[1] + rot[1][2] * den_c[2] + trans[1]
            mcz = rot[2][0] * den_c[0] + rot[2][1] * den_c[1] + rot[2][2] * den_c[2] + trans[2]
            c_err = math.hypot(mcx - cbct_c[0], mcy - cbct_c[1], mcz - cbct_c[2])
            if not math.isfinite(c_err) or c_err > 1.0e-7 * max(1.0, math.hypot(*cbct_c), math.hypot(*den_c)):
                raise DualScanMarkerStepError("translation_denture_to_cbct_mm: CENTROID_MISMATCH")

            raw_resids = raw["marker_residuals_mm"]
            if type(raw_resids) is not tuple or len(raw_resids) != n_m:
                raise DualScanMarkerStepError("marker_residuals_mm: INVALID_TUPLE")
            resids = tuple(
                _step_float(rv, f"marker_residuals_mm[{idx}]", non_negative=True)
                for idx, rv in enumerate(raw_resids)
            )
            res_abs_tol = 1.0e-10 * max(1.0, span)
            for idx in range(n_m):
                yd = xc_den[idx]
                xp = xc_pat[idx]
                ex = rot[0][0] * yd[0] + rot[0][1] * yd[1] + rot[0][2] * yd[2] - xp[0]
                ey = rot[1][0] * yd[0] + rot[1][1] * yd[1] + rot[1][2] * yd[2] - xp[1]
                ez = rot[2][0] * yd[0] + rot[2][1] * yd[1] + rot[2][2] * yd[2] - xp[2]
                exp_ri = math.hypot(ex, ey, ez)
                if not math.isclose(resids[idx], exp_ri, rel_tol=1.0e-8, abs_tol=res_abs_tol):
                    raise DualScanMarkerStepError("marker_residuals_mm: RECOMPUTATION_MISMATCH")

            fre = _step_float(raw["fre_rms_mm"], "fre_rms_mm", non_negative=True)
            max_res = _step_float(raw["max_marker_residual_mm"], "max_marker_residual_mm", non_negative=True)
            est_fle = _step_float(raw["estimated_fle_rms_mm"], "estimated_fle_rms_mm", non_negative=True)
            eff_fle = _step_float(raw["effective_fle_rms_mm"], "effective_fle_rms_mm", non_negative=True)

            exp_fre = math.sqrt(math.fsum(r * r for r in resids) / float(n_m))
            exp_max_res = max(resids)
            exp_fle = exp_fre * math.sqrt(float(n_m) / float(n_m - 2))
            exp_eff_fle = max(exp_fle, min_fle_floor)
            fre_tol = _step_boundary_tol(max_fre_thr)
            if (
                not math.isclose(fre, exp_fre, rel_tol=1.0e-9, abs_tol=1.0e-12)
                or (fre > max_fre_thr + fre_tol) != (exp_fre > max_fre_thr + fre_tol)
                or not math.isclose(max_res, exp_max_res, rel_tol=1.0e-12, abs_tol=1.0e-15)
                or not math.isclose(est_fle, exp_fle, rel_tol=1.0e-9, abs_tol=1.0e-12)
                or not math.isclose(eff_fle, exp_eff_fle, rel_tol=1.0e-9, abs_tol=1.0e-12)
            ):
                raise DualScanMarkerStepError("fre_rms_mm: RESIDUAL_IDENTITY_MISMATCH")
            if max_mm > 2.0 * max_res + 1.0e-7 * max(1.0, span, max_res):
                raise DualScanMarkerStepError("marker_residuals_mm: PAIRWISE_MISMATCH_CONTRADICTION")

            if n_t == 0:
                if (
                    raw["target_lever_arm_factors"] != ()
                    or raw["predicted_target_tre_mm"] != ()
                    or raw["max_predicted_tre_mm"] is not None
                ):
                    raise DualScanMarkerStepError("predicted_target_tre_mm: EXPECTED_EMPTY")
                levers_list: List[float] = []
                tres_list: List[float] = []
                max_tre_val: Optional[float] = None
            else:
                raw_levers = raw["target_lever_arm_factors"]
                raw_tres = raw["predicted_target_tre_mm"]
                if (
                    type(raw_levers) is not tuple
                    or len(raw_levers) != n_t
                    or type(raw_tres) is not tuple
                    or len(raw_tres) != n_t
                ):
                    raise DualScanMarkerStepError("predicted_target_tre_mm: INVALID_TUPLE")
                inv_sqrt_nm2 = 1.0 / math.sqrt(float(n_m - 2))
                min_gamma = inv_sqrt_nm2 * (1.0 - 1.0e-9)
                levers_list = []
                tres_list = []
                for idx in range(n_t):
                    gm = _step_float(
                        raw_levers[idx],
                        f"target_lever_arm_factors[{idx}]",
                        non_negative=True,
                        max_abs=None,
                    )
                    if gm < min_gamma:
                        raise DualScanMarkerStepError("target_lever_arm_factors: BELOW_LOWER_BOUND")
                    t_pt = tgt_pts[idx]
                    qx = (t_pt[0] - exp_pat_c0[0]) - exp_pat_dc[0]
                    qy = (t_pt[1] - exp_pat_c0[1]) - exp_pat_dc[1]
                    qz = (t_pt[2] - exp_pat_c0[2]) - exp_pat_dc[2]
                    c0 = axes[0][0] * qx + axes[0][1] * qy + axes[0][2] * qz
                    c1 = axes[1][0] * qx + axes[1][1] * qy + axes[1][2] * qz
                    c2 = axes[2][0] * qx + axes[2][1] * qy + axes[2][2] * qz
                    rho_chk = math.hypot(
                        math.hypot(c1, c2) / radii[0],
                        math.hypot(c0, c2) / radii[1],
                        math.hypot(c0, c1) / radii[2],
                    )
                    exp_gm = math.hypot(1.0, rho_chk / _SQRT_3) * inv_sqrt_nm2
                    if not math.isclose(gm, exp_gm, rel_tol=1.0e-8, abs_tol=1.0e-10):
                        raise DualScanMarkerStepError("target_lever_arm_factors: RECOMPUTATION_MISMATCH")
                    tm = _step_float(raw_tres[idx], f"predicted_target_tre_mm[{idx}]", non_negative=True)
                    exp_tm = (
                        fre * exp_gm
                        if eff_fle <= est_fle
                        else eff_fle * math.hypot(1.0, rho_chk / _SQRT_3) * inv_sqrt_n
                    )
                    if not math.isclose(tm, exp_tm, rel_tol=1.0e-8, abs_tol=1.0e-10):
                        raise DualScanMarkerStepError("predicted_target_tre_mm: LEVER_IDENTITY_MISMATCH")
                    levers_list.append(gm)
                    tres_list.append(tm)
                max_tre_val = _step_float(raw["max_predicted_tre_mm"], "max_predicted_tre_mm", non_negative=True)
                tre_tol = _step_boundary_tol(max_tre_thr)
                if not math.isclose(max_tre_val, max(tres_list), rel_tol=1.0e-12, abs_tol=1.0e-15):
                    raise DualScanMarkerStepError("max_predicted_tre_mm: MAX_MISMATCH")
                if (max_tre_val > max_tre_thr + tre_tol) != any(t > max_tre_thr + tre_tol for t in tres_list):
                    raise DualScanMarkerStepError("max_predicted_tre_mm: THRESHOLD_BOUNDARY_SPOOF")

            kabsch_det_out = kabsch_det
            rot_out = [list(rot[0]), list(rot[1]), list(rot[2])]
            trans_out = [trans[0], trans[1], trans[2]]
            tf_out = [list(tf[0]), list(tf[1]), list(tf[2]), list(tf[3])]
            resids_out = list(resids)
            fre_out = fre
            max_res_out = max_res
            fle_out = est_fle
            eff_fle_out = eff_fle
            levers_out = levers_list
            tres_out = tres_list
            max_tre_out = max_tre_val

        if n_m < min_cnt_thr:
            expected_reasons.append("INSUFFICIENT_MARKERS")
        if min_sp < min_sp_thr - _step_boundary_tol(min_sp_thr):
            expected_reasons.append("COINCIDENT_OR_TOO_CLOSE_MARKERS")
        if rank_underdetermined or thick < min_thick_thr - _step_boundary_tol(min_thick_thr):
            expected_reasons.append("COLLINEAR_OR_COPLANAR_MARKERS")
        if max_mm > max_mm_thr + _step_boundary_tol(max_mm_thr):
            expected_reasons.append("CORRESPONDENCE_LENGTH_MISMATCH")
        if (not rank_underdetermined) and raw["reflection_detected"]:
            expected_reasons.append("REFLECTION_DETECTED")
        if (
            (not rank_underdetermined)
            and (fre_out is not None)
            and (fre_out > max_fre_thr + _step_boundary_tol(max_fre_thr))
        ):
            expected_reasons.append("FRE_EXCEEDED")
        if (
            (not rank_underdetermined)
            and (n_t >= 1)
            and (max_tre_out is not None)
            and (max_tre_out > max_tre_thr + _step_boundary_tol(max_tre_thr))
        ):
            expected_reasons.append("PREDICTED_TRE_EXCEEDED")
        if span < min_span_thr - _step_boundary_tol(min_span_thr):
            expected_reasons.append("MARKER_SPAN_INSUFFICIENT")

    exp_reasons_tuple = tuple(expected_reasons)
    exp_passed = len(exp_reasons_tuple) == 0
    exp_status = "PASS" if exp_passed else "FAIL"
    if reasons != exp_reasons_tuple or raw["passed"] is not exp_passed or raw["status"] != exp_status:
        raise DualScanMarkerStepError("qc_result: STATUS_OR_REASONS_TAMPERED")

    summary: Dict[str, object] = {
        "summary_kind": "dual_scan_marker_registration_qc",
        "case_tag": clean_tag,
        "case_id": clean_case_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": exp_status,
        "passed": exp_passed,
        "failure_reasons": list(exp_reasons_tuple),
        "n_cbct_markers": n_p,
        "n_denture_markers": n_d,
        "n_target_points": n_t,
        "cbct_markers_lps": [list(pt) for pt in cbct_pts],
        "denture_markers_lps": [list(pt) for pt in den_pts],
        "target_implant_points_lps": [list(pt) for pt in tgt_pts],
        "min_pairwise_marker_spacing_mm": min_sp_out,
        "max_pairwise_length_mismatch_mm": max_mm_out,
        "marker_convex_span_mm": span_out,
        "non_coplanar_thickness_mm": thick_out,
        "cbct_centroid_lps": cbct_c_out,
        "denture_centroid_lps": den_c_out,
        "pca_singular_values_mm": pca_p_out,
        "denture_pca_singular_values_mm": pca_d_out,
        "principal_axes_lps": axes_out,
        "principal_radii_mm": radii_out,
        "reflection_detected": bool(raw["reflection_detected"]),
        "kabsch_unconstrained_det": kabsch_det_out,
        "rotation_denture_to_cbct_lps": rot_out,
        "translation_denture_to_cbct_mm": trans_out,
        "transform_denture_to_cbct_lps": tf_out,
        "marker_residuals_mm": resids_out,
        "fre_rms_mm": fre_out,
        "max_marker_residual_mm": max_res_out,
        "estimated_fle_rms_mm": fle_out,
        "min_fle_rms_mm": min_fle_floor,
        "effective_fle_rms_mm": eff_fle_out,
        "target_lever_arm_factors": levers_out,
        "predicted_target_tre_mm": tres_out,
        "max_predicted_tre_mm": max_tre_out,
        "thresholds": {
            "min_marker_count": min_cnt_thr,
            "min_pairwise_marker_spacing_mm": min_sp_thr,
            "max_pairwise_length_mismatch_mm": max_mm_thr,
            "max_fre_rms_mm": max_fre_thr,
            "max_predicted_tre_mm": max_tre_thr,
            "min_marker_convex_span_mm": min_span_thr,
            "min_non_coplanar_thickness_mm": min_thick_thr,
        },
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "review_status": "draft_ai",
        "approval": "not_approved",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "review_graph_mutated": False,
    }

    try:
        _guard_clean_payload(summary, allow_dicom_geometry_keys=True, allow_iso_utc=False)
    except PhiF06GuardError as exc:
        raise DualScanMarkerStepError(str(exc)) from None

    try:
        _json_dumps(summary, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise DualScanMarkerStepError("summary: NON_SERIALIZABLE_JSON") from None

    return summary
