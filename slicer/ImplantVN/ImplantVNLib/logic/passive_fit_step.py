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
from ivn import review as _review_mod
from ivn.bone_quality import BoneQualityError, reject_quantitative_density as _reject_quant_density
from ivn.review import Artifact as _Artifact, ReviewGraph as _ReviewGraph

# Bind immutable module-load-time references to defeat class/module monkeypatching.
_ORIG_QC_CLS = _pqc.MultiUnitPassiveFitQC
_ORIG_SITE_CLS = _pqc.MultiUnitSiteSpec
_ORIG_THR_CLS = _pqc.PassiveFitThresholds
_ORIG_VALIDATE_QC = _pqc._ORIG_VALIDATE_QC
_ORIG_VALIDATE_SITE = _pqc._ORIG_VALIDATE_SITE
_ORIG_VALIDATE_THR = _pqc._ORIG_VALIDATE_THR
_ORIG_EVALUATE_QC = _pqc._ORIG_EVALUATE_QC
_ORIG_COMPUTE_CORE = _pqc._ORIG_COMPUTE_CORE
_ORIG_SOLVE_MINIMAX = _pqc._ORIG_SOLVE_MINIMAX
_ORIG_SOLVE_MINIMAX_EXACT = _pqc._ORIG_SOLVE_MINIMAX_EXACT
_ORIG_VERIFY_KKT = _pqc._ORIG_VERIFY_KKT
_ORIG_OPTIMIZE_MUA = _pqc._ORIG_OPTIMIZE_MUA
_ORIG_EVALUATE_DRAW_CANDIDATE = _pqc._ORIG_EVALUATE_DRAW_CANDIDATE
_ORIG_TILT_AXIS_TOWARD_TARGET = _pqc._ORIG_TILT_AXIS_TOWARD_TARGET
_ORIG_TILT_AXIS_ALONG_DIR = _pqc._ORIG_TILT_AXIS_ALONG_DIR
_ORIG_VERIFY_EXACT_INST_DICT = _pqc._ORIG_VERIFY_EXACT_INST_DICT
_ORIG_CLEAN_LABEL = _pqc._ORIG_STRICT_CLEAN_LABEL
_ORIG_DETECT_PHI_OR_F06 = _pqc._ORIG_DETECT_PHI_OR_F06
_ORIG_IS_ALLOWED_ID_CHAR = _pqc._ORIG_IS_ALLOWED_ID_CHAR
_ORIG_PQC_REJECT_DENSITY = _pqc._ORIG_REJECT_QUANT_DENSITY
_ORIG_MAX_PAIRWISE_DEG = _pqc._ORIG_MAX_PAIRWISE_DEG
_ORIG_ANGLE_RAD = _pqc._ORIG_ANGLE_RAD_FN
_ORIG_QC_FIELDS = _pqc._PASSIVE_FIT_QC_FIELDS
_ORIG_SITE_FIELDS = _pqc._SITE_SPEC_FIELDS
_ORIG_THR_FIELDS = _pqc._THRESHOLDS_FIELDS
_ORIG_REVIEW_GRAPH_CLS = _ReviewGraph
_ORIG_ARTIFACT_CLS = _Artifact
_ORIG_AUDIT_LOG_LIST = getattr(_review_mod, "_AuditLogList", None)
_ORIG_RG_LOG_PROP = _ORIG_REVIEW_GRAPH_CLS.__dict__.get("log")
_ORIG_RG_FIELDS = frozenset(_ORIG_REVIEW_GRAPH_CLS().__dict__.keys())
_ORIG_RG_EXPECTED_LOG_TYPE = (
    _ORIG_AUDIT_LOG_LIST
    if ("_log_entries" in _ORIG_RG_FIELDS and isinstance(_ORIG_AUDIT_LOG_LIST, type))
    else list
)
_ORIG_ART_FIELDS = frozenset({"id", "kind", "version", "state", "depends_on"})
_ORIG_REJECT_DENSITY = _reject_quant_density
_ORIG_JSON_DUMPS = json.dumps
_STRICT_JSON_ENCODER = json.JSONEncoder(allow_nan=False, ensure_ascii=False)


class PassiveFitStepError(ValueError):
    """Fail-closed validation or tamper/monkeypatch rejection error in chairside passive-fit step."""


def _assert_no_class_descriptors(
    cls: type,
    expected_fields: frozenset,
    *,
    allowed_descriptors: Optional[Dict[Tuple[type, str], Any]] = None,
) -> None:
    """Fail closed if any descriptor/property shadows data fields or __getattribute__ on *cls* MRO."""
    if cls.__getattribute__ is not object.__getattribute__:
        raise PassiveFitStepError(f"{cls.__name__}: __getattribute__ bị ghi đè — từ chối fail-closed")
    for base in cls.__mro__:
        if base is object:
            continue
        base_dict = base.__dict__
        for fname in expected_fields:
            if fname in base_dict:
                attr = base_dict[fname]
                if (
                    allowed_descriptors is not None
                    and (base, fname) in allowed_descriptors
                    and allowed_descriptors[(base, fname)] is not None
                    and attr is allowed_descriptors[(base, fname)]
                ):
                    continue
                if hasattr(attr, "__get__") or hasattr(attr, "__set__") or hasattr(attr, "__delete__"):
                    raise PassiveFitStepError(
                        f"{cls.__name__}: phát hiện descriptor/property giả mạo trên trường dữ liệu"
                    )


def _assert_not_monkeypatched() -> None:
    """Fail closed if any validator, evaluator, internal core helper, class descriptor, or JSON serializer was monkeypatched."""
    if (
        getattr(_pqc, "MultiUnitPassiveFitQC", None) is not _ORIG_QC_CLS
        or getattr(_pqc, "MultiUnitSiteSpec", None) is not _ORIG_SITE_CLS
        or getattr(_pqc, "PassiveFitThresholds", None) is not _ORIG_THR_CLS
        or getattr(_pqc, "evaluate_multi_unit_passive_fit_qc", None) is not _ORIG_EVALUATE_QC
        or getattr(_pqc, "_compute_passive_fit_core", None) is not _ORIG_COMPUTE_CORE
        or getattr(_pqc, "_solve_spherical_minimax_cone", None) is not _ORIG_SOLVE_MINIMAX
        or getattr(_pqc, "_solve_spherical_minimax_cone_exact", None) is not _ORIG_SOLVE_MINIMAX_EXACT
        or getattr(_pqc, "_verify_minimax_cone_kkt", None) is not _ORIG_VERIFY_KKT
        or getattr(_pqc, "_optimize_mua_and_draw_path", None) is not _ORIG_OPTIMIZE_MUA
        or getattr(_pqc, "_evaluate_draw_candidate", None) is not _ORIG_EVALUATE_DRAW_CANDIDATE
        or getattr(_pqc, "_tilt_axis_toward_target", None) is not _ORIG_TILT_AXIS_TOWARD_TARGET
        or getattr(_pqc, "_tilt_axis_along_dir", None) is not _ORIG_TILT_AXIS_ALONG_DIR
        or getattr(_pqc, "_verify_exact_inst_dict", None) is not _ORIG_VERIFY_EXACT_INST_DICT
        or getattr(_pqc, "_strict_clean_label", None) is not _ORIG_CLEAN_LABEL
        or getattr(_pqc, "_detect_phi_or_f06", None) is not _ORIG_DETECT_PHI_OR_F06
        or getattr(_pqc, "_is_allowed_id_char", None) is not _ORIG_IS_ALLOWED_ID_CHAR
        or getattr(_pqc, "reject_quantitative_density", None) is not _ORIG_PQC_REJECT_DENSITY
        or getattr(_pqc, "_max_pairwise_deg", None) is not _ORIG_MAX_PAIRWISE_DEG
        or getattr(_pqc, "_angle_rad", None) is not _ORIG_ANGLE_RAD
        or getattr(_pqc, "_ORIG_COMPUTE_CORE", None) is not _ORIG_COMPUTE_CORE
        or getattr(_pqc, "_ORIG_SOLVE_MINIMAX", None) is not _ORIG_SOLVE_MINIMAX
        or getattr(_pqc, "_ORIG_SOLVE_MINIMAX_EXACT", None) is not _ORIG_SOLVE_MINIMAX_EXACT
        or getattr(_pqc, "_ORIG_VERIFY_KKT", None) is not _ORIG_VERIFY_KKT
        or getattr(_pqc, "_ORIG_OPTIMIZE_MUA", None) is not _ORIG_OPTIMIZE_MUA
        or getattr(_pqc, "_ORIG_EVALUATE_DRAW_CANDIDATE", None) is not _ORIG_EVALUATE_DRAW_CANDIDATE
        or getattr(_pqc, "_ORIG_TILT_AXIS_TOWARD_TARGET", None) is not _ORIG_TILT_AXIS_TOWARD_TARGET
        or getattr(_pqc, "_ORIG_TILT_AXIS_ALONG_DIR", None) is not _ORIG_TILT_AXIS_ALONG_DIR
        or getattr(_pqc, "_ORIG_VERIFY_EXACT_INST_DICT", None) is not _ORIG_VERIFY_EXACT_INST_DICT
        or getattr(_pqc, "_ORIG_STRICT_CLEAN_LABEL", None) is not _ORIG_CLEAN_LABEL
        or getattr(_pqc, "_ORIG_DETECT_PHI_OR_F06", None) is not _ORIG_DETECT_PHI_OR_F06
        or getattr(_pqc, "_ORIG_IS_ALLOWED_ID_CHAR", None) is not _ORIG_IS_ALLOWED_ID_CHAR
        or getattr(_pqc, "_ORIG_REJECT_QUANT_DENSITY", None) is not _ORIG_PQC_REJECT_DENSITY
        or getattr(_pqc, "_ORIG_VALIDATE_QC", None) is not _ORIG_VALIDATE_QC
        or getattr(_pqc, "_ORIG_VALIDATE_SITE", None) is not _ORIG_VALIDATE_SITE
        or getattr(_pqc, "_ORIG_VALIDATE_THR", None) is not _ORIG_VALIDATE_THR
        or getattr(_pqc, "_ORIG_EVALUATE_QC", None) is not _ORIG_EVALUATE_QC
        or getattr(_ORIG_QC_CLS, "validate", None) is not _ORIG_VALIDATE_QC
        or getattr(_ORIG_SITE_CLS, "validate", None) is not _ORIG_VALIDATE_SITE
        or getattr(_ORIG_THR_CLS, "validate", None) is not _ORIG_VALIDATE_THR
        or getattr(json, "dumps", None) is not _ORIG_JSON_DUMPS
    ):
        raise PassiveFitStepError(
            "Phát hiện monkeypatch trên thành phần kiểm định passive-fit hoặc JSON — từ chối fail-closed"
        )
    _assert_no_class_descriptors(_ORIG_QC_CLS, _ORIG_QC_FIELDS)
    _assert_no_class_descriptors(_ORIG_SITE_CLS, _ORIG_SITE_FIELDS)
    _assert_no_class_descriptors(_ORIG_THR_CLS, _ORIG_THR_FIELDS)


def _verify_exact_dict_keys(obj: Any, cls: type, expected_fields: frozenset) -> Dict[str, Any]:
    if type(obj) is not cls:
        raise PassiveFitStepError(f"Yêu cầu đúng kiểu {cls.__name__} (từ chối lớp con / giả mạo)")
    _assert_no_class_descriptors(cls, expected_fields)
    inst_dict = object.__getattribute__(obj, "__dict__")
    if (
        type(inst_dict) is not dict
        or "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != expected_fields
    ):
        raise PassiveFitStepError(f"{cls.__name__}: __dict__ bị giả mạo hoặc chứa khóa không hợp lệ")
    return inst_dict


def _snapshot_review_graph(review_graph: _ReviewGraph) -> Tuple[Dict[str, Tuple[str, int]], int, int]:
    if _ORIG_RG_LOG_PROP is not None:
        if _ORIG_REVIEW_GRAPH_CLS.__dict__.get("log") is not _ORIG_RG_LOG_PROP:
            raise PassiveFitStepError("ReviewGraph.log bị xóa hoặc thay thế — từ chối fail-closed")
    _assert_no_class_descriptors(
        _ORIG_REVIEW_GRAPH_CLS,
        _ORIG_RG_FIELDS | frozenset({"log", "_log_entries"}),
        allowed_descriptors=(
            {(_ORIG_REVIEW_GRAPH_CLS, "log"): _ORIG_RG_LOG_PROP}
            if _ORIG_RG_LOG_PROP is not None
            else None
        ),
    )
    _assert_no_class_descriptors(_ORIG_ARTIFACT_CLS, _ORIG_ART_FIELDS)
    rg_dict = object.__getattribute__(review_graph, "__dict__")
    if (
        type(rg_dict) is not dict
        or not all(type(k) is str for k in rg_dict.keys())
        or set(rg_dict.keys()) != _ORIG_RG_FIELDS
    ):
        raise PassiveFitStepError("review_graph không có cấu trúc ReviewGraph hợp lệ hoặc chứa khóa EvilStr")
    art_map = rg_dict["a"]
    log_key = "_log_entries" if "_log_entries" in _ORIG_RG_FIELDS else "log"
    log_list = rg_dict[log_key]
    if type(art_map) is not dict or type(log_list) is not _ORIG_RG_EXPECTED_LOG_TYPE:
        raise PassiveFitStepError("review_graph.a / review_graph.log không hợp lệ")
    n_events = 0
    if "_events" in rg_dict:
        events_list = rg_dict["_events"]
        if type(events_list) is not list:
            raise PassiveFitStepError("review_graph._events không hợp lệ")
        n_events = len(events_list)
    snap_a: Dict[str, Tuple[str, int]] = {}
    for k, art in art_map.items():
        if type(k) is not str:
            raise PassiveFitStepError("review_graph chứa mã artifact không phải str thuần")
        if type(art) is not _ORIG_ARTIFACT_CLS:
            raise PassiveFitStepError("review_graph chứa phần tử không phải Artifact thuần")
        art_dict = object.__getattribute__(art, "__dict__")
        if (
            type(art_dict) is not dict
            or not all(type(ak) is str for ak in art_dict.keys())
            or set(art_dict.keys()) != _ORIG_ART_FIELDS
            or type(art_dict["state"]) is not str
            or type(art_dict["version"]) is not int
        ):
            raise PassiveFitStepError("review_graph chứa Artifact có __dict__ bị giả mạo")
        snap_a[k] = (art_dict["state"], art_dict["version"])
    return snap_a, len(log_list), n_events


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

    rg_snap: Optional[Tuple[Dict[str, Tuple[str, int]], int, int]] = None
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

    qc_dict = _verify_exact_dict_keys(qc_result, _ORIG_QC_CLS, _ORIG_QC_FIELDS)
    thr_dict = _verify_exact_dict_keys(qc_dict["thresholds"], _ORIG_THR_CLS, _ORIG_THR_FIELDS)
    sites_raw = qc_dict["sites"]
    if type(sites_raw) is not tuple:
        raise PassiveFitStepError("qc_result.sites phải là tuple")
    site_dicts = [_verify_exact_dict_keys(site, _ORIG_SITE_CLS, _ORIG_SITE_FIELDS) for site in sites_raw]

    try:
        _ORIG_CLEAN_LABEL(qc_dict["case_tag"], "qc_result.case_tag")
        _ORIG_VALIDATE_QC(qc_result)
    except Exception:
        raise PassiveFitStepError(
            "qc_result không qua được kiểm định cấu trúc / đại số / PHI-F06; không lặp lại giá trị"
        ) from None

    # Rebuild fresh unaliased specs & thresholds from verified __dict__ slots and recompute independently.
    try:
        fresh_thr = _ORIG_THR_CLS(
            max_pairwise_divergence_deg=thr_dict["max_pairwise_divergence_deg"],
            max_draw_path_deviation_deg=thr_dict["max_draw_path_deviation_deg"],
            min_passive_fit_margin_deg=thr_dict["min_passive_fit_margin_deg"],
            max_abutment_correction_deg=thr_dict["max_abutment_correction_deg"],
            min_platform_spacing_mm=thr_dict["min_platform_spacing_mm"],
        )
        fresh_sites = tuple(
            _ORIG_SITE_CLS(
                site_id=sd["site_id"],
                platform_lps=sd["platform_lps"],
                implant_axis_lps=sd["implant_axis_lps"],
                abutment_angle_deg=sd["abutment_angle_deg"],
                abutment_rotation_dir_lps=sd["abutment_rotation_dir_lps"],
                screw_channel_radius_mm=sd["screw_channel_radius_mm"],
                allowed_mua_angles_deg=sd["allowed_mua_angles_deg"],
            )
            for sd in site_dicts
        )
        expected = _ORIG_EVALUATE_QC(
            fresh_sites,
            thresholds=fresh_thr,
            optimize_mua_angles=qc_dict["optimize_mua_angles"],
            case_tag=qc_dict["case_tag"],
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
