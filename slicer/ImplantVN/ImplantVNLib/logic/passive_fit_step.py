"""V2-110 (BSP-M5 / BSP-M7): Chairside Slicer logic wrapper for Multi-Unit Passive-Fit & MUA QC.

Produces a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False``
JSON diagnostics summary (``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
``requires_doctor_confirmation=True``, ``phi_free=True``) from :class:`ivn.passive_fit_qc.MultiUnitPassiveFitQC`
without ever mutating :class:`ivn.review.ReviewGraph`.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from ivn import passive_fit_qc as _pqc
from ivn.bone_quality import BoneQualityError, reject_quantitative_density as _reject_quant_density
from ivn.review import ReviewGraph as _ReviewGraph

# Bind immutable module-load-time references to defeat class/module monkeypatching.
_ORIG_QC_CLS = _pqc.MultiUnitPassiveFitQC
_ORIG_SITE_CLS = _pqc.MultiUnitSiteSpec
_ORIG_THR_CLS = _pqc.PassiveFitThresholds
_ORIG_VALIDATE_QC = _pqc._ORIG_VALIDATE_QC
_ORIG_VALIDATE_SITE = _pqc._ORIG_VALIDATE_SITE
_ORIG_VALIDATE_THR = _pqc._ORIG_VALIDATE_THR
_ORIG_EVALUATE_QC = _pqc._ORIG_EVALUATE_QC
_ORIG_CLEAN_LABEL = _pqc._strict_clean_label
_ORIG_ANGLE_RAD = _pqc._angle_rad
_ORIG_QC_FIELDS = _pqc._PASSIVE_FIT_QC_FIELDS
_ORIG_SITE_FIELDS = _pqc._SITE_SPEC_FIELDS
_ORIG_THR_FIELDS = _pqc._THRESHOLDS_FIELDS
_ORIG_REVIEW_GRAPH_CLS = _ReviewGraph
_ORIG_REJECT_DENSITY = _reject_quant_density
_ORIG_JSON_DUMPS = json.dumps
_STRICT_JSON_ENCODER = json.JSONEncoder(allow_nan=False, ensure_ascii=False)


class PassiveFitStepError(ValueError):
    """Fail-closed validation or tamper/monkeypatch rejection error in chairside passive-fit step."""


def _assert_not_monkeypatched() -> None:
    """Fail closed if any validator, evaluator, or JSON serializer was monkeypatched."""
    if (
        getattr(_pqc, "MultiUnitPassiveFitQC", None) is not _ORIG_QC_CLS
        or getattr(_pqc, "MultiUnitSiteSpec", None) is not _ORIG_SITE_CLS
        or getattr(_pqc, "PassiveFitThresholds", None) is not _ORIG_THR_CLS
        or getattr(_pqc, "evaluate_multi_unit_passive_fit_qc", None) is not _ORIG_EVALUATE_QC
        or getattr(_ORIG_QC_CLS, "validate", None) is not _ORIG_VALIDATE_QC
        or getattr(_ORIG_SITE_CLS, "validate", None) is not _ORIG_VALIDATE_SITE
        or getattr(_ORIG_THR_CLS, "validate", None) is not _ORIG_VALIDATE_THR
        or getattr(json, "dumps", None) is not _ORIG_JSON_DUMPS
    ):
        raise PassiveFitStepError(
            "Phát hiện monkeypatch trên thành phần kiểm định passive-fit hoặc JSON — từ chối fail-closed"
        )


def _verify_exact_dict_keys(obj: Any, cls: type, expected_fields: frozenset) -> None:
    if type(obj) is not cls:
        raise PassiveFitStepError(f"Yêu cầu đúng kiểu {cls.__name__} (từ chối lớp con / giả mạo)")
    inst_dict = object.__getattribute__(obj, "__dict__")
    if (
        type(inst_dict) is not dict
        or "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != expected_fields
    ):
        raise PassiveFitStepError(f"{cls.__name__}: __dict__ bị giả mạo hoặc chứa khóa không hợp lệ")


def _snapshot_review_graph(review_graph: _ReviewGraph) -> Tuple[Dict[str, Tuple[str, int]], int]:
    rg_dict = object.__getattribute__(review_graph, "__dict__")
    if type(rg_dict) is not dict or "a" not in rg_dict or "log" not in rg_dict:
        raise PassiveFitStepError("review_graph không có cấu trúc ReviewGraph hợp lệ")
    art_map = review_graph.a
    log_list = review_graph.log
    if type(art_map) is not dict or type(log_list) is not list:
        raise PassiveFitStepError("review_graph.a / review_graph.log không hợp lệ")
    snap_a: Dict[str, Tuple[str, int]] = {}
    for k, art in art_map.items():
        if type(k) is not str:
            raise PassiveFitStepError("review_graph chứa mã artifact không phải str thuần")
        snap_a[k] = (art.state, art.version)
    return snap_a, len(log_list)


def _opt_float_close(a: Optional[float], b: Optional[float], tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if type(a) is not float or type(b) is not float:
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)


def _opt_unit3_close(
    a: Optional[Tuple[float, float, float]],
    b: Optional[Tuple[float, float, float]],
    tol_rad: float = 1e-8,
) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if type(a) is not tuple or type(b) is not tuple or len(a) != 3 or len(b) != 3:
        return False
    if not all(type(c) is float and math.isfinite(c) for c in a):
        return False
    if not all(type(c) is float and math.isfinite(c) for c in b):
        return False
    import numpy as _np

    return _ORIG_ANGLE_RAD(_np.asarray(a, dtype=_np.float64), _np.asarray(b, dtype=_np.float64)) <= tol_rad


def _assert_all_plain_json_types(obj: Any) -> None:
    if obj is None or type(obj) in (bool, int):
        return
    if type(obj) is float:
        if not math.isfinite(obj):
            raise PassiveFitStepError("Tóm tắt chứa số thực không hữu hạn")
        return
    if type(obj) is str:
        return
    if type(obj) is list:
        for item in obj:
            _assert_all_plain_json_types(item)
        return
    if type(obj) is dict:
        for k, v in obj.items():
            if type(k) is not str:
                raise PassiveFitStepError("Tóm tắt chứa khóa dict không phải str thuần")
            _assert_all_plain_json_types(v)
        return
    raise PassiveFitStepError("Tóm tắt chứa kiểu dữ liệu không thuần JSON")


def multi_unit_passive_fit_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Produce a tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON summary.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, independent full geometric
    recomputation, and zero mutation of ``review_graph``.
    """
    _assert_not_monkeypatched()

    rg_snap: Optional[Tuple[Dict[str, Tuple[str, int]], int]] = None
    if review_graph is not None:
        if type(review_graph) is not _ORIG_REVIEW_GRAPH_CLS:
            raise PassiveFitStepError("review_graph phải có đúng kiểu ReviewGraph hoặc None")
        rg_snap = _snapshot_review_graph(review_graph)

    try:
        clean_arg_tag = _ORIG_CLEAN_LABEL(case_tag, "case_tag")
    except Exception:
        raise PassiveFitStepError(
            "case_tag không hợp lệ hoặc vi phạm cổng an toàn PHI/DICOM/F06; không lặp lại giá trị"
        ) from None

    _verify_exact_dict_keys(qc_result, _ORIG_QC_CLS, _ORIG_QC_FIELDS)
    _verify_exact_dict_keys(qc_result.thresholds, _ORIG_THR_CLS, _ORIG_THR_FIELDS)
    if type(qc_result.sites) is not tuple:
        raise PassiveFitStepError("qc_result.sites phải là tuple")
    for site in qc_result.sites:
        _verify_exact_dict_keys(site, _ORIG_SITE_CLS, _ORIG_SITE_FIELDS)

    try:
        _ORIG_CLEAN_LABEL(qc_result.case_tag, "qc_result.case_tag")
        _ORIG_VALIDATE_QC(qc_result)
    except Exception:
        raise PassiveFitStepError(
            "qc_result không qua được kiểm định cấu trúc / đại số / PHI-F06; không lặp lại giá trị"
        ) from None

    # Rebuild fresh unaliased specs & thresholds and recompute independently via _ORIG_EVALUATE_QC.
    try:
        fresh_thr = _ORIG_THR_CLS(
            max_pairwise_divergence_deg=qc_result.thresholds.max_pairwise_divergence_deg,
            max_draw_path_deviation_deg=qc_result.thresholds.max_draw_path_deviation_deg,
            min_passive_fit_margin_deg=qc_result.thresholds.min_passive_fit_margin_deg,
            max_abutment_correction_deg=qc_result.thresholds.max_abutment_correction_deg,
            min_platform_spacing_mm=qc_result.thresholds.min_platform_spacing_mm,
        )
        fresh_sites = tuple(
            _ORIG_SITE_CLS(
                site_id=s.site_id,
                platform_lps=s.platform_lps,
                implant_axis_lps=s.implant_axis_lps,
                abutment_angle_deg=s.abutment_angle_deg,
                abutment_rotation_dir_lps=s.abutment_rotation_dir_lps,
                screw_channel_radius_mm=s.screw_channel_radius_mm,
                allowed_mua_angles_deg=s.allowed_mua_angles_deg,
            )
            for s in qc_result.sites
        )
        expected = _ORIG_EVALUATE_QC(
            fresh_sites,
            thresholds=fresh_thr,
            optimize_mua_angles=qc_result.optimize_mua_angles,
            case_tag=qc_result.case_tag,
        )
    except Exception:
        raise PassiveFitStepError(
            "Tái tính độc lập passive-fit thất bại hoặc phát hiện dữ liệu đầu vào bị giả mạo"
        ) from None

    if (
        qc_result.n_sites != expected.n_sites
        or qc_result.site_ids != expected.site_ids
        or qc_result.status != expected.status
        or qc_result.passed is not expected.passed
        or qc_result.failure_reasons != expected.failure_reasons
        or qc_result.support_indices != expected.support_indices
        or not _opt_unit3_close(qc_result.optimal_draw_path_lps, expected.optimal_draw_path_lps)
        or not _opt_unit3_close(qc_result.uncorrected_draw_path_lps, expected.uncorrected_draw_path_lps)
        or len(qc_result.selected_mua_angles_deg) != len(expected.selected_mua_angles_deg)
        or not all(
            _opt_float_close(a, b)
            for a, b in zip(qc_result.selected_mua_angles_deg, expected.selected_mua_angles_deg)
        )
        or len(qc_result.corrected_axes_lps) != len(expected.corrected_axes_lps)
        or not all(
            _opt_unit3_close(ax_a, ax_b)
            for ax_a, ax_b in zip(qc_result.corrected_axes_lps, expected.corrected_axes_lps)
        )
        or len(qc_result.per_site_draw_deviation_deg) != len(expected.per_site_draw_deviation_deg)
        or not all(
            _opt_float_close(da, db)
            for da, db in zip(qc_result.per_site_draw_deviation_deg, expected.per_site_draw_deviation_deg)
        )
        or not _opt_float_close(qc_result.max_uncorrected_divergence_deg, expected.max_uncorrected_divergence_deg)
        or not _opt_float_close(qc_result.max_corrected_divergence_deg, expected.max_corrected_divergence_deg)
        or not _opt_float_close(qc_result.max_draw_path_deviation_deg, expected.max_draw_path_deviation_deg)
        or not _opt_float_close(qc_result.passive_fit_margin_deg, expected.passive_fit_margin_deg)
        or not _opt_float_close(qc_result.min_platform_spacing_mm, expected.min_platform_spacing_mm)
    ):
        raise PassiveFitStepError("qc_result mâu thuẫn với kết quả tái tính độc lập (từ chối giả mạo)")

    resolved_tag = (
        expected.case_tag if (clean_arg_tag == "case" and expected.case_tag != "case") else clean_arg_tag
    )

    summary: Dict[str, Any] = {
        "diagnostics_kind": "multi_unit_passive_fit_qc",
        "case_tag": resolved_tag,
        "frame": "CBCT_LPS",
        "evidence_tier": "ESTIMATED",
        "label": "ESTIMATED",
        "review_mode": "draft_ai",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "review_graph_mutated": False,
        "status": expected.status,
        "overall_status": expected.status,
        "passed": bool(expected.passed),
        "n_sites": int(expected.n_sites),
        "site_ids": [str(sid) for sid in expected.site_ids],
        "optimize_mua_angles": bool(expected.optimize_mua_angles),
        "optimal_draw_path_lps": (
            None
            if expected.optimal_draw_path_lps is None
            else [float(c) for c in expected.optimal_draw_path_lps]
        ),
        "uncorrected_draw_path_lps": (
            None
            if expected.uncorrected_draw_path_lps is None
            else [float(c) for c in expected.uncorrected_draw_path_lps]
        ),
        "selected_mua_angles_deg": [float(a) for a in expected.selected_mua_angles_deg],
        "corrected_axes_lps": [[float(c) for c in ax] for ax in expected.corrected_axes_lps],
        "per_site_draw_deviation_deg": [float(d) for d in expected.per_site_draw_deviation_deg],
        "max_uncorrected_divergence_deg": (
            None
            if expected.max_uncorrected_divergence_deg is None
            else float(expected.max_uncorrected_divergence_deg)
        ),
        "max_corrected_divergence_deg": (
            None
            if expected.max_corrected_divergence_deg is None
            else float(expected.max_corrected_divergence_deg)
        ),
        "max_draw_path_deviation_deg": (
            None
            if expected.max_draw_path_deviation_deg is None
            else float(expected.max_draw_path_deviation_deg)
        ),
        "passive_fit_margin_deg": (
            None
            if expected.passive_fit_margin_deg is None
            else float(expected.passive_fit_margin_deg)
        ),
        "min_platform_spacing_mm": (
            None
            if expected.min_platform_spacing_mm is None
            else float(expected.min_platform_spacing_mm)
        ),
        "support_indices": [int(idx) for idx in expected.support_indices],
        "thresholds": {
            "max_pairwise_divergence_deg": float(expected.thresholds.max_pairwise_divergence_deg),
            "max_draw_path_deviation_deg": float(expected.thresholds.max_draw_path_deviation_deg),
            "min_passive_fit_margin_deg": float(expected.thresholds.min_passive_fit_margin_deg),
            "max_abutment_correction_deg": float(expected.thresholds.max_abutment_correction_deg),
            "min_platform_spacing_mm": float(expected.thresholds.min_platform_spacing_mm),
        },
        "failure_reasons": [str(r) for r in expected.failure_reasons],
    }

    _assert_all_plain_json_types(summary)
    try:
        _ORIG_REJECT_DENSITY(summary, _path="multi_unit_passive_fit_diagnostics")
        _STRICT_JSON_ENCODER.encode(summary)
        _ORIG_JSON_DUMPS(summary, allow_nan=False, ensure_ascii=False)
    except (BoneQualityError, TypeError, ValueError):
        raise PassiveFitStepError("Tóm tắt passive-fit không đạt cổng JSON hữu hạn hoặc F06") from None

    if review_graph is not None and rg_snap is not None:
        if _snapshot_review_graph(review_graph) != rg_snap:
            raise PassiveFitStepError("review_graph bị biến đổi ngoài ý muốn")

    return summary


__all__ = [
    "PassiveFitStepError",
    "multi_unit_passive_fit_diagnostics",
]
