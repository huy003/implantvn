"""V2-133 (BSP-M5-07 / BSP-M8-02): Chairside Slicer logic wrapper for circumferential crestal depth QC.

Produces a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON
diagnostics summary combining one or more :class:`ivn.crestal_depth_qc.CrestalPlatformDepthQC`
results. Reuses canonical :mod:`ivn.phi_f06_guard` directly (zero duplicated regexes), rejects
duplicate ``site_id``, enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates ``ReviewGraph``.
"""
from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import fields as _dc_fields
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "CrestalDepthStepError",
    "crestal_platform_depth_diagnostics",
]


class CrestalDepthStepError(ValueError):
    """Fail-closed error for tampered, PHI/F06-contaminated, duplicate, or invalid crestal-depth diagnostics."""


_MAX_SITES = 64
_MAX_COORD_MM = 1.0e100
_MAX_RADIUS_MM = 1.0e6
_UNIT_TOL = 1e-6
_MIN_NONDEGEN_PERIMETER_COVERAGE_FRAC = 1e-4
_COVERAGE_FLOOR_ROUNDOFF_EPS = 1e-11
_EFFECTIVE_MIN_PERIMETER_COVERAGE_FRAC = (
    _MIN_NONDEGEN_PERIMETER_COVERAGE_FRAC + _COVERAGE_FLOOR_ROUNDOFF_EPS
)


def _mirror_effective_coverage_floor(coverage_uncertainty_fraction: float) -> float:
    return _MIN_NONDEGEN_PERIMETER_COVERAGE_FRAC + max(
        _COVERAGE_FLOOR_ROUNDOFF_EPS,
        coverage_uncertainty_fraction,
    )

_ALLOWED_REASONS: FrozenSet[str] = frozenset(
    {
        "CRESTAL_EXPOSURE_EXCEEDED",
        "INSUFFICIENT_SUBCRESTAL_DEPTH",
        "EXCESSIVE_SUBCRESTAL_DEPTH",
        "SLOPED_RIDGE_ASYMMETRY_EXCEEDED",
        "BONE_PROFILING_REQUIRED",
        "SUPRACRESTAL_TISSUE_INSUFFICIENT",
        "MESH_TOPOLOGY_INVALID",
        "NO_CRESTAL_SURFACE_COVERAGE",
    }
)
_ALLOWED_IMPLANT_TYPES: FrozenSet[str] = frozenset({"bone_level", "tissue_level"})
_ORIG_UNICODE_NORMALIZE = unicodedata.normalize


def _mirror_ulp_tol(threshold: float) -> float:
    return 1e-9 * max(1.0, abs(threshold))


def _clean_id(value: Any, field_name: str) -> str:
    try:
        return validate_clean_identifier(value, field_name=field_name)
    except PhiF06GuardError as exc:
        raise CrestalDepthStepError(str(exc)) from None


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> float:
    if type(value) is not float:
        raise CrestalDepthStepError(f"{name}: expected exact float")
    if not math.isfinite(value):
        raise CrestalDepthStepError(f"{name}: non-finite float")
    if max_abs is not None and abs(value) > max_abs:
        raise CrestalDepthStepError(f"{name}: out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise CrestalDepthStepError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise CrestalDepthStepError(f"{name}: expected exact int")
    if value < min_value:
        raise CrestalDepthStepError(f"{name}: integer below minimum {min_value}")
    return value


def _mirror_unit_vec3(raw: Any, name: str) -> List[float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise CrestalDepthStepError(f"{name}: must be a 3-tuple of exact floats")
    ax = _exact_float(raw[0], f"{name}[0]", max_abs=None)
    ay = _exact_float(raw[1], f"{name}[1]", max_abs=None)
    az = _exact_float(raw[2], f"{name}[2]", max_abs=None)
    scale = max(abs(ax), abs(ay), abs(az))
    if not math.isfinite(scale) or scale < 0.5 or scale > 2.0:
        raise CrestalDepthStepError(f"{name}: axis is not unit length")
    sx = ax / scale
    sy = ay / scale
    sz = az / scale
    nrm = scale * math.sqrt(sx * sx + sy * sy + sz * sz)
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise CrestalDepthStepError(f"{name}: axis is not unit length")
    return [ax, ay, az]


def _mirror_evaluate_reasons(
    *,
    min_depth: float,
    max_depth: float,
    exposure: float,
    slope_delta: float,
    overhang: float,
    perimeter_coverage_fraction: float,
    perimeter_coverage_uncertainty_fraction: float = 0.0,
    mucosa_evaluated: bool,
    soft_tissue_height: Optional[float],
    min_sub_thr: float,
    max_sub_thr: float,
    max_exp_thr: float,
    max_slope_thr: float,
    min_st_thr: float,
    max_bp_thr: float,
) -> Tuple[str, bool, List[str]]:
    reasons: List[str] = []
    if exposure > max_exp_thr + _mirror_ulp_tol(max_exp_thr):
        reasons.append("CRESTAL_EXPOSURE_EXCEEDED")
    if min_depth < min_sub_thr - _mirror_ulp_tol(min_sub_thr):
        reasons.append("INSUFFICIENT_SUBCRESTAL_DEPTH")
    if max_depth > max_sub_thr + _mirror_ulp_tol(max_sub_thr):
        reasons.append("EXCESSIVE_SUBCRESTAL_DEPTH")
    if slope_delta > max_slope_thr + _mirror_ulp_tol(max_slope_thr):
        reasons.append("SLOPED_RIDGE_ASYMMETRY_EXCEEDED")
    if overhang > max_bp_thr + _mirror_ulp_tol(max_bp_thr):
        reasons.append("BONE_PROFILING_REQUIRED")
    if mucosa_evaluated:
        if soft_tissue_height is None:
            reasons.append("NO_CRESTAL_SURFACE_COVERAGE")
        elif soft_tissue_height < min_st_thr - _mirror_ulp_tol(min_st_thr):
            reasons.append("SUPRACRESTAL_TISSUE_INSUFFICIENT")
    if (
        perimeter_coverage_fraction <= _mirror_effective_coverage_floor(perimeter_coverage_uncertainty_fraction)
        and "NO_CRESTAL_SURFACE_COVERAGE" not in reasons
    ):
        reasons.append("NO_CRESTAL_SURFACE_COVERAGE")

    if not reasons:
        return "PASS", True, []
    if reasons == ["NO_CRESTAL_SURFACE_COVERAGE"]:
        return "UNKNOWN", False, reasons
    return "FAIL", False, reasons


def _verify_and_serialize_site_qc(qc: Any, idx: int) -> Tuple[Dict[str, Any], List[str]]:
    """Verify exact class, ``__dict__``, class-level ``.validate()``, and independent mirror algebra."""
    from ivn.crestal_depth_qc import (
        CrestalDepthQCError,
        CrestalDepthThresholds,
        CrestalPlatformDepthQC,
    )

    prefix = f"qc_results[{idx}]"
    expected_qc_fields = frozenset(f.name for f in _dc_fields(CrestalPlatformDepthQC))
    expected_thr_fields = frozenset(f.name for f in _dc_fields(CrestalDepthThresholds))

    try:
        raw_qc = validate_strict_dataclass_dict(
            qc,
            expected_qc_fields,
            label=prefix,
            expected_type=CrestalPlatformDepthQC,
        )
    except PhiF06GuardError as exc:
        raise CrestalDepthStepError(str(exc)) from None

    # Class-level validation (cannot be bypassed by instance attribute shadowing).
    try:
        CrestalPlatformDepthQC.validate(qc)
    except (CrestalDepthQCError, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise CrestalDepthStepError(f"{prefix}: failed class-level validation (0 echo)") from None

    # Independent monkeypatch-proof re-verification reading directly from validated raw_qc dict.
    ev_tier = raw_qc["evidence_tier"]
    rev_mode = raw_qc["review_mode"]
    req_doc = raw_qc["requires_doctor_confirmation"]
    if type(ev_tier) is not str or ev_tier != "ESTIMATED":
        raise CrestalDepthStepError(f"{prefix}.evidence_tier must be 'ESTIMATED'")
    if type(rev_mode) is not str or rev_mode != "draft_ai":
        raise CrestalDepthStepError(f"{prefix}.review_mode must be 'draft_ai'")
    if type(req_doc) is not bool or req_doc is not True:
        raise CrestalDepthStepError(f"{prefix}.requires_doctor_confirmation must be True")

    clean_case_id = _clean_id(raw_qc["case_id"], f"{prefix}.case_id")
    clean_site_id = _clean_id(raw_qc["site_id"], f"{prefix}.site_id")

    imp_type = raw_qc["implant_type"]
    if type(imp_type) is not str or imp_type not in _ALLOWED_IMPLANT_TYPES:
        raise CrestalDepthStepError(f"{prefix}.implant_type invalid")
    collar_h = _exact_float(
        raw_qc["collar_polished_height_mm"],
        f"{prefix}.collar_polished_height_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )

    plat_raw = raw_qc["platform_center_lps"]
    if type(plat_raw) is not tuple or len(plat_raw) != 3:
        raise CrestalDepthStepError(f"{prefix}.platform_center_lps invalid")
    plat = [_exact_float(plat_raw[i], f"{prefix}.platform_center_lps[{i}]") for i in range(3)]
    axis = _mirror_unit_vec3(raw_qc["axis_coronal_to_apical_lps"], f"{prefix}.axis_coronal_to_apical_lps")
    rad = _exact_float(
        raw_qc["platform_radius_mm"],
        f"{prefix}.platform_radius_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_RADIUS_MM,
    )

    # Independently verify nested CrestalDepthThresholds (even if .validate was monkeypatched).
    thr_obj = raw_qc["thresholds"]
    try:
        raw_thr = validate_strict_dataclass_dict(
            thr_obj,
            expected_thr_fields,
            label=f"{prefix}.thresholds",
            expected_type=CrestalDepthThresholds,
        )
    except PhiF06GuardError as exc:
        raise CrestalDepthStepError(str(exc)) from None
    try:
        CrestalDepthThresholds.validate(thr_obj)
    except (CrestalDepthQCError, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise CrestalDepthStepError(f"{prefix}.thresholds: failed class-level validation (0 echo)") from None

    min_sub_thr = _exact_float(
        raw_thr["min_subcrestal_depth_mm"],
        f"{prefix}.thresholds.min_subcrestal_depth_mm",
        allow_negative=True,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    max_sub_thr = _exact_float(
        raw_thr["max_subcrestal_depth_mm"],
        f"{prefix}.thresholds.max_subcrestal_depth_mm",
        allow_negative=True,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    if max_sub_thr < min_sub_thr:
        raise CrestalDepthStepError(f"{prefix}.thresholds: max_subcrestal_depth_mm < min_subcrestal_depth_mm")
    max_exp_thr = _exact_float(
        raw_thr["max_crestal_exposure_mm"],
        f"{prefix}.thresholds.max_crestal_exposure_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    max_slope_thr = _exact_float(
        raw_thr["max_circumferential_slope_delta_mm"],
        f"{prefix}.thresholds.max_circumferential_slope_delta_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    min_st_thr = _exact_float(
        raw_thr["min_supracrestal_soft_tissue_mm"],
        f"{prefix}.thresholds.min_supracrestal_soft_tissue_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    max_bp_thr = _exact_float(
        raw_thr["max_bone_profiler_overhang_mm"],
        f"{prefix}.thresholds.max_bone_profiler_overhang_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )

    n_crest = _exact_int(raw_qc["n_crest_triangles_hit"], f"{prefix}.n_crest_triangles_hit", min_value=0)
    cov = _exact_float(
        raw_qc["perimeter_coverage_fraction"],
        f"{prefix}.perimeter_coverage_fraction",
        allow_negative=False,
        allow_zero=True,
        max_abs=1.0,
    )
    if cov > 1.0:
        raise CrestalDepthStepError(f"{prefix}.perimeter_coverage_fraction > 1.0")
    cov_unc = _exact_float(
        raw_qc["perimeter_coverage_uncertainty_fraction"],
        f"{prefix}.perimeter_coverage_uncertainty_fraction",
        allow_negative=False,
        allow_zero=True,
        max_abs=1.0,
    )
    if cov_unc > 1.0:
        raise CrestalDepthStepError(f"{prefix}.perimeter_coverage_uncertainty_fraction > 1.0")

    mucosa_eval = raw_qc["mucosa_evaluated"]
    if type(mucosa_eval) is not bool:
        raise CrestalDepthStepError(f"{prefix}.mucosa_evaluated must be exact bool")
    n_mucosa = _exact_int(raw_qc["n_mucosa_triangles_hit"], f"{prefix}.n_mucosa_triangles_hit", min_value=0)

    qc_passed = raw_qc["passed"]
    qc_status = raw_qc["status"]
    if type(qc_passed) is not bool:
        raise CrestalDepthStepError(f"{prefix}.passed must be exact bool")
    if type(qc_status) is not str or qc_status not in ("PASS", "FAIL", "UNKNOWN"):
        raise CrestalDepthStepError(f"{prefix}.status invalid")

    try:
        reasons_t = validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name=f"{prefix}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise CrestalDepthStepError(str(exc)) from None
    reasons = list(reasons_t)

    min_d: Optional[float]
    mean_d: Optional[float]
    max_d: Optional[float]
    exp_m: Optional[float]
    slope_m: Optional[float]
    over_m: Optional[float]
    st_h: Optional[float]

    if n_crest == 0:
        if (
            cov != 0.0
            or cov_unc != 0.0
            or raw_qc["min_subcrestal_depth_mm"] is not None
            or raw_qc["mean_subcrestal_depth_mm"] is not None
            or raw_qc["max_subcrestal_depth_mm"] is not None
            or raw_qc["max_crestal_exposure_mm"] is not None
            or raw_qc["circumferential_slope_delta_mm"] is not None
            or raw_qc["bone_profiler_overhang_mm"] is not None
            or n_mucosa != 0
            or raw_qc["supracrestal_soft_tissue_height_mm"] is not None
        ):
            raise CrestalDepthStepError(f"{prefix}: non-None metrics with 0 crest hits")
        if qc_passed is not False:
            raise CrestalDepthStepError(f"{prefix}: passed must be False with 0 crest hits")
        if qc_status == "UNKNOWN":
            if reasons != ["NO_CRESTAL_SURFACE_COVERAGE"]:
                raise CrestalDepthStepError(f"{prefix}: UNKNOWN reasons mismatch")
        elif qc_status == "FAIL":
            if reasons != ["MESH_TOPOLOGY_INVALID"]:
                raise CrestalDepthStepError(f"{prefix}: FAIL-0-hit reasons mismatch")
        else:
            raise CrestalDepthStepError(f"{prefix}: PASS forbidden with 0 crest hits")
        min_d = mean_d = max_d = exp_m = slope_m = over_m = st_h = None
    else:
        min_d = _exact_float(raw_qc["min_subcrestal_depth_mm"], f"{prefix}.min_subcrestal_depth_mm")
        max_d = _exact_float(raw_qc["max_subcrestal_depth_mm"], f"{prefix}.max_subcrestal_depth_mm")
        if cov <= _mirror_effective_coverage_floor(cov_unc):
            if raw_qc["mean_subcrestal_depth_mm"] is not None:
                raise CrestalDepthStepError(
                    f"{prefix}: mean_subcrestal_depth_mm must be None when arc coverage is at or below effective uncertainty floor"
                )
            mean_d = None
            if min_d > max_d:
                raise CrestalDepthStepError(f"{prefix}: subcrestal depth order violation")
        else:
            mean_d = _exact_float(raw_qc["mean_subcrestal_depth_mm"], f"{prefix}.mean_subcrestal_depth_mm")
            if min_d > mean_d or mean_d > max_d:
                raise CrestalDepthStepError(f"{prefix}: subcrestal depth order violation")
        exp_m = _exact_float(
            raw_qc["max_crestal_exposure_mm"], f"{prefix}.max_crestal_exposure_mm", allow_negative=False
        )
        slope_m = _exact_float(
            raw_qc["circumferential_slope_delta_mm"],
            f"{prefix}.circumferential_slope_delta_mm",
            allow_negative=False,
        )
        over_m = _exact_float(
            raw_qc["bone_profiler_overhang_mm"], f"{prefix}.bone_profiler_overhang_mm", allow_negative=False
        )
        if abs(exp_m - max(0.0, -min_d)) > 1e-12 * max(1.0, abs(min_d)):
            raise CrestalDepthStepError(f"{prefix}: max_crestal_exposure_mm algebra mismatch")
        if abs(slope_m - (max_d - min_d)) > 1e-12 * max(1.0, abs(min_d), abs(max_d)):
            raise CrestalDepthStepError(f"{prefix}: circumferential_slope_delta_mm algebra mismatch")
        if abs(over_m - max(0.0, max_d)) > 1e-12 * max(1.0, abs(max_d)):
            raise CrestalDepthStepError(f"{prefix}: bone_profiler_overhang_mm algebra mismatch")

        if not mucosa_eval:
            if n_mucosa != 0 or raw_qc["supracrestal_soft_tissue_height_mm"] is not None:
                raise CrestalDepthStepError(f"{prefix}: mucosa metrics present when mucosa_evaluated is False")
            st_h = None
        else:
            if n_mucosa == 0:
                if raw_qc["supracrestal_soft_tissue_height_mm"] is not None:
                    raise CrestalDepthStepError(f"{prefix}: non-None soft tissue height with 0 mucosa hits")
                st_h = None
            else:
                st_h = _exact_float(
                    raw_qc["supracrestal_soft_tissue_height_mm"],
                    f"{prefix}.supracrestal_soft_tissue_height_mm",
                )

        exp_status, exp_passed, exp_reasons = _mirror_evaluate_reasons(
            min_depth=min_d,
            max_depth=max_d,
            exposure=exp_m,
            slope_delta=slope_m,
            overhang=over_m,
            perimeter_coverage_fraction=cov,
            perimeter_coverage_uncertainty_fraction=cov_unc,
            mucosa_evaluated=mucosa_eval,
            soft_tissue_height=st_h,
            min_sub_thr=min_sub_thr,
            max_sub_thr=max_sub_thr,
            max_exp_thr=max_exp_thr,
            max_slope_thr=max_slope_thr,
            min_st_thr=min_st_thr,
            max_bp_thr=max_bp_thr,
        )
        if reasons != exp_reasons or qc_passed is not exp_passed or qc_status != exp_status:
            raise CrestalDepthStepError(f"{prefix}: independent algebraic cross-check failed")

    row: Dict[str, Any] = {
        "case_id": clean_case_id,
        "site_id": clean_site_id,
        "implant_type": imp_type,
        "collar_polished_height_mm": collar_h,
        "status": qc_status,
        "passed": qc_passed,
        "platform_center_lps": plat,
        "axis_coronal_to_apical_lps": axis,
        "platform_radius_mm": rad,
        "n_crest_triangles_hit": n_crest,
        "perimeter_coverage_fraction": cov,
        "perimeter_coverage_uncertainty_fraction": cov_unc,
        "min_subcrestal_depth_mm": min_d,
        "mean_subcrestal_depth_mm": mean_d,
        "max_subcrestal_depth_mm": max_d,
        "max_crestal_exposure_mm": exp_m,
        "circumferential_slope_delta_mm": slope_m,
        "bone_profiler_overhang_mm": over_m,
        "mucosa_evaluated": mucosa_eval,
        "n_mucosa_triangles_hit": n_mucosa,
        "supracrestal_soft_tissue_height_mm": st_h,
        "thresholds": {
            "min_subcrestal_depth_mm": min_sub_thr,
            "max_subcrestal_depth_mm": max_sub_thr,
            "max_crestal_exposure_mm": max_exp_thr,
            "max_circumferential_slope_delta_mm": max_slope_thr,
            "min_supracrestal_soft_tissue_mm": min_st_thr,
            "max_bone_profiler_overhang_mm": max_bp_thr,
        },
        "failure_reasons": reasons,
    }
    return row, reasons


def crestal_platform_depth_diagnostics(
    qc_results: Sequence[Any],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a read-only, tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON summary.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, rejects duplicate ``site_id``,
    and NEVER mutates ``review_graph``.
    """
    clean_tag = _clean_id(case_tag, "case_tag")

    if review_graph is not None:
        from ivn.review import ReviewGraph

        if not isinstance(review_graph, ReviewGraph):
            raise CrestalDepthStepError("review_graph must be a ReviewGraph instance or None")

    if type(qc_results) not in (list, tuple):
        raise CrestalDepthStepError("qc_results must be an exact list or tuple of CrestalPlatformDepthQC")
    if len(qc_results) > _MAX_SITES:
        raise CrestalDepthStepError(f"qc_results exceeds maximum site count ({_MAX_SITES})")

    site_rows: List[Dict[str, Any]] = []
    seen_site_ids: Set[str] = set()
    canonical_case_id: Optional[str] = None
    blocking_reasons: List[str] = []
    n_passed = 0
    n_failed = 0
    n_unknown = 0

    overall_min_depth: Optional[float] = None
    overall_max_depth: Optional[float] = None
    overall_max_exposure: Optional[float] = None
    overall_max_slope: Optional[float] = None
    overall_max_overhang: Optional[float] = None
    overall_min_soft_tissue: Optional[float] = None

    for idx, qc in enumerate(qc_results):
        row, reasons = _verify_and_serialize_site_qc(qc, idx)
        row_case_id = row["case_id"]
        if canonical_case_id is None:
            canonical_case_id = row_case_id
        elif row_case_id != canonical_case_id or _ORIG_UNICODE_NORMALIZE("NFKC", row_case_id) != _ORIG_UNICODE_NORMALIZE(
            "NFKC", canonical_case_id
        ):
            raise CrestalDepthStepError(f"mixed case_id across qc_results at index {idx} (0 echo)")
        sid_key = _ORIG_UNICODE_NORMALIZE("NFKC", row["site_id"])
        if sid_key in seen_site_ids:
            raise CrestalDepthStepError(f"duplicate site_id at qc_results[{idx}] (0 echo)")
        seen_site_ids.add(sid_key)
        site_rows.append(row)

        if row["status"] == "PASS":
            n_passed += 1
        elif row["status"] == "FAIL":
            n_failed += 1
        else:
            n_unknown += 1

        for r in reasons:
            if r not in blocking_reasons:
                blocking_reasons.append(r)

        md = row["min_subcrestal_depth_mm"]
        if md is not None and (overall_min_depth is None or md < overall_min_depth):
            overall_min_depth = md
        xd = row["max_subcrestal_depth_mm"]
        if xd is not None and (overall_max_depth is None or xd > overall_max_depth):
            overall_max_depth = xd
        ex = row["max_crestal_exposure_mm"]
        if ex is not None and (overall_max_exposure is None or ex > overall_max_exposure):
            overall_max_exposure = ex
        sl = row["circumferential_slope_delta_mm"]
        if sl is not None and (overall_max_slope is None or sl > overall_max_slope):
            overall_max_slope = sl
        ov = row["bone_profiler_overhang_mm"]
        if ov is not None and (overall_max_overhang is None or ov > overall_max_overhang):
            overall_max_overhang = ov
        st = row["supracrestal_soft_tissue_height_mm"]
        if st is not None and (overall_min_soft_tissue is None or st < overall_min_soft_tissue):
            overall_min_soft_tissue = st

    if not site_rows:
        overall_status = "UNKNOWN"
        blocking_reasons.append("NO_CRESTAL_SURFACE_COVERAGE")
    elif n_failed > 0:
        overall_status = "FAIL"
    elif n_unknown > 0:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "diagnostics_kind": "crestal_platform_depth_qc",
        "case_tag": clean_tag,
        "case_id": canonical_case_id,
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "n_sites": len(site_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_unknown": n_unknown,
        "min_subcrestal_depth_mm_overall": overall_min_depth,
        "max_subcrestal_depth_mm_overall": overall_max_depth,
        "max_crestal_exposure_mm_overall": overall_max_exposure,
        "max_circumferential_slope_delta_mm_overall": overall_max_slope,
        "max_bone_profiler_overhang_mm_overall": overall_max_overhang,
        "min_supracrestal_soft_tissue_height_mm_overall": overall_min_soft_tissue,
        "blocking_reasons": blocking_reasons,
        "sites": site_rows,
    }

    try:
        validate_clean_nested_payload(payload)
    except PhiF06GuardError as exc:
        raise CrestalDepthStepError(str(exc)) from None

    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
