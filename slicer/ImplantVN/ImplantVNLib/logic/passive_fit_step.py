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


# =============================================================================
# Wave 26 Slice 1 (#206 ADAPTER-PASSIVE-FIT-QC): Chairside Preset & Multi-Implant Adapter
# =============================================================================

from collections.abc import Iterable as _a206_Iterable
from collections.abc import Mapping as _a206_Mapping
from collections.abc import Sequence as _a206_Sequence
import os as _a206_os
from pathlib import Path as _a206_Path
import stat as _a206_stat
import sys as _a206_sys
from typing import FrozenSet as _a206_FrozenSet
from typing import Union as _a206_Union
import unicodedata as _a206_unicodedata

from ivn.phi_f06_guard import (
    PhiF06GuardError as _a206_PhiF06GuardError,
    validate_clean_identifier as _a206_VALIDATE_CLEAN_ID,
)

# Bind immutable module-load references for the #206 adapter block (X-2, X-3, 206-2).
_a206_JSON_LOADS = json.loads
_a206_JSON_DECODE_ERROR = json.JSONDecodeError
_a206_PassiveFitQCError = _pqc.PassiveFitQCError
_a206_DIAGNOSTICS_FN = multi_unit_passive_fit_diagnostics
_a206_DASH_MAP = _pqc._DASH_MAP
_a206_NORMALIZE = _a206_unicodedata.normalize
_a206_ISFINITE = math.isfinite
_a206_ISCLOSE = math.isclose
_a206_COPYSIGN = math.copysign
_a206_HYPOT = math.hypot
_a206_ALLOWED_UPSTREAM_REASONS: _a206_FrozenSet[str] = _pqc._PASSIVE_FIT_FAILURE_REASON_SET
_a206_COORD_MAX_MM: float = float(_pqc.COORD_MAX_MM)
_a206_CHANNEL_RADIUS_MIN_MM: float = float(_pqc.CHANNEL_RADIUS_MIN_MM)
_a206_CHANNEL_RADIUS_MAX_MM: float = float(_pqc.CHANNEL_RADIUS_MAX_MM)
_a206_COINCIDENT_TOL_MM: float = float(_pqc.COINCIDENT_PLATFORM_TOL_MM)
_a206_MAX_ALLOWED_MUA_ANGLES: int = int(_pqc.MAX_ALLOWED_MUA_ANGLES)
_a206_INSUFFICIENT_SITES_REASON: str = str(_pqc.FAIL_REASON_INSUFFICIENT_SITES)

DEFAULT_PASSIVE_FIT_QC_PRESET: _a206_Path = (
    _a206_Path(__file__).resolve().parents[4] / "config" / "presets" / "passive_fit_qc_ivn.json"
)
_a206_MAX_PRESET_BYTES: int = 65536
_a206_MAX_DISCLAIMER_CHARS: int = 1024
_a206_ALLOWED_PRESET_SOURCES: _a206_FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a206_PRESET_TOP_KEYS: _a206_FrozenSet[str] = frozenset(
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
_a206_PRESET_ASSUMPTIONS_KEYS: _a206_FrozenSet[str] = frozenset(
    {
        "allowed_mua_angles_deg",
        "screw_channel_radius_mm",
        "default_optimize_mua_angles",
    }
)
_a206_MANDIBLE_FDI_SEQ: Tuple[int, ...] = (
    48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38
)
_a206_MAXILLA_FDI_SEQ: Tuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28
)
_a206_MANDIBLE_FDI_ORDER: Dict[int, int] = {
    fdi: idx for idx, fdi in enumerate(_a206_MANDIBLE_FDI_SEQ)
}
_a206_MAXILLA_FDI_ORDER: Dict[int, int] = {
    fdi: idx for idx, fdi in enumerate(_a206_MAXILLA_FDI_SEQ)
}
_a206_ALLOWED_SCALAR_TYPE_NAMES: _a206_FrozenSet[str] = frozenset(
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
_a206_WINDOWS_SYMLINK_REPARSE_TAGS: _a206_FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a206_MIN_DIRECTION_NORM: float = 1e-12
_a206_MIN_ROTATION_PERP_NORM: float = 1e-7
_a206_MIN_ADAPTER_IMPLANTS: int = 1
_a206_MAX_ADAPTER_IMPLANTS: int = 16
_a206_ANGLED_MUA_UNCONFIRMED_REASON: str = "ANGLED_MUA_HEX_INDEX_UNCONFIRMED"
_a206_ALLOWED_ORDERING_MODES: _a206_FrozenSet[str] = frozenset(
    {"canonical_fdi_arch", "caller_sequence"}
)
_a206_DRAW_PATH_CONVENTION: str = "apical_to_coronal_lps"
_a206_MISSING_SENTINEL: object = object()

_a206_UNKNOWN_PASSIVE_FIT_QC_STATUS: str = (
    "QC trục lắp thụ động và bù góc MUA (hình học): UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__.extend(
    [
        "DEFAULT_PASSIVE_FIT_QC_PRESET",
        "PassiveFitQCPreset",
        "load_passive_fit_qc_preset",
        "evaluate_multi_implant_passive_fit_qc",
        "format_passive_fit_qc_status",
    ]
)


class PassiveFitQCPreset:
    """Validated immutable chairside preset for Multi-Unit Passive-Fit & MUA Divergence QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "allowed_mua_angles_deg",
        "screw_channel_radius_mm",
        "default_optimize_mua_angles",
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
        thresholds: _pqc.PassiveFitThresholds,
        allowed_mua_angles_deg: Tuple[float, ...],
        screw_channel_radius_mm: float,
        default_optimize_mua_angles: bool,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "allowed_mua_angles_deg", allowed_mua_angles_deg)
        object.__setattr__(self, "screw_channel_radius_mm", screw_channel_radius_mm)
        object.__setattr__(self, "default_optimize_mua_angles", default_optimize_mua_angles)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, _name: str, _value: Any) -> None:
        raise AttributeError("PassiveFitQCPreset is immutable")

    def __delattr__(self, _name: str) -> None:
        raise AttributeError("PassiveFitQCPreset is immutable")

    def _a206_as_tuple(self) -> Tuple[Any, ...]:
        return (
            self.schema_version,
            self.preset_id,
            self.preset_source,
            self.thresholds,
            self.allowed_mua_angles_deg,
            self.screw_channel_radius_mm,
            self.default_optimize_mua_angles,
            self.disclaimer_vi,
            self.frame,
            self.units,
            self.evidence_tier,
            self.review_mode,
            self.requires_doctor_confirmation,
        )

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self._a206_as_tuple() == other._a206_as_tuple()

    def __hash__(self) -> int:
        return hash(self._a206_as_tuple())

    def __repr__(self) -> str:
        fields = ", ".join(
            f"{name}={getattr(self, name)!r}" for name in self.__slots__
        )
        return f"PassiveFitQCPreset({fields})"


def _a206_clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _a206_canonical_dup_key(text: str) -> str:
    return _a206_NORMALIZE("NFKC", _a206_NORMALIZE("NFC", text)).translate(_a206_DASH_MAP).casefold()


def _a206_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a206_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a206_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a206_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a206_reject_non_finite_preset_constant(_token: str) -> Any:
    raise PassiveFitStepError("passive_fit_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a206_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise PassiveFitStepError("passive_fit_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a206_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    min_value: float = 0.0,
    max_value: float,
    strict_upper: bool = False,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise PassiveFitStepError("passive_fit_qc_preset: NUMERIC_OVERFLOW") from None
    if not _a206_ISFINITE(fv):
        raise PassiveFitStepError("passive_fit_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a206_COPYSIGN(1.0, fv) < 0.0:
        raise PassiveFitStepError("passive_fit_qc_preset: NEGATIVE_ZERO_REJECTED")
    if strict_upper:
        if fv >= max_value:
            raise PassiveFitStepError("passive_fit_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if fv > max_value:
            raise PassiveFitStepError("passive_fit_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < min_value:
            raise PassiveFitStepError("passive_fit_qc_preset: PARAMETER_BELOW_MIN")
    else:
        if fv <= 0.0 or fv < min_value:
            raise PassiveFitStepError("passive_fit_qc_preset: NON_POSITIVE_OR_BELOW_MIN")
    return _a206_clean_zero(fv)


def _a206_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a206_MAX_DISCLAIMER_CHARS:
        raise PassiveFitStepError("passive_fit_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise PassiveFitStepError("passive_fit_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        return _a206_VALIDATE_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a206_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a206_PhiF06GuardError:
        raise PassiveFitStepError("passive_fit_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _a206_is_macos_root_alias(path: _a206_Path) -> bool:
    return (
        _a206_sys.platform == "darwin"
        and path.is_absolute()
        and str(path) in ("/var", "/tmp", "/etc")
    )


def _a206_assert_not_symlink_or_junction(cur: _a206_Path) -> None:
    if _a206_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise PassiveFitStepError("passive_fit_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a206_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise PassiveFitStepError("passive_fit_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a206_os.lstat(cur)
    except PassiveFitStepError:
        raise
    except OSError:
        raise PassiveFitStepError("passive_fit_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a206_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a206_WINDOWS_SYMLINK_REPARSE_TAGS
    ):
        raise PassiveFitStepError("passive_fit_qc_preset: SYMLINK_PATH_REJECTED")


def _a206_assert_no_symlink_chain(path: _a206_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a206_Path] = None
        for part in path.parts:
            cur = _a206_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a206_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a206_Path.cwd() / path
        except OSError:
            raise PassiveFitStepError("passive_fit_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a206_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a206_assert_not_symlink_or_junction(cur_abs)


def _a206_read_regular_preset_text(path: _a206_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with TOCTOU inode checks."""
    _a206_assert_no_symlink_chain(path)
    try:
        lst = _a206_os.lstat(path)
    except OSError:
        raise PassiveFitStepError("passive_fit_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a206_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a206_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a206_stat.S_ISREG(lst.st_mode)
    ):
        raise PassiveFitStepError("passive_fit_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a206_MAX_PRESET_BYTES:
        raise PassiveFitStepError("passive_fit_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a206_os.lstat(resolved)
    except OSError:
        raise PassiveFitStepError("passive_fit_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a206_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a206_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a206_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise PassiveFitStepError("passive_fit_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a206_MAX_PRESET_BYTES:
        raise PassiveFitStepError("passive_fit_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a206_os.O_RDONLY | getattr(_a206_os, "O_NOFOLLOW", 0)
    try:
        fd = _a206_os.open(_a206_os.fspath(path), flags)
    except OSError:
        raise PassiveFitStepError("passive_fit_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a206_os.fstat(fd)
        if (
            not _a206_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a206_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise PassiveFitStepError("passive_fit_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a206_os.read(fd, _a206_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a206_MAX_PRESET_BYTES:
                raise PassiveFitStepError("passive_fit_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except PassiveFitStepError:
        raise
    except OSError:
        raise PassiveFitStepError("passive_fit_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a206_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_UTF8") from None


def load_passive_fit_qc_preset(
    preset_path: Optional[_a206_Union[_a206_Path, str, _a206_os.PathLike]] = None,
) -> PassiveFitQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/passive_fit_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_PASSIVE_FIT_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise PassiveFitStepError("passive_fit_qc_preset: EMPTY_PRESET_PATH")
        path = _a206_Path(preset_path)
    elif isinstance(preset_path, _a206_os.PathLike):
        try:
            raw_fspath = _a206_os.fspath(preset_path)
        except (TypeError, ValueError):
            raise PassiveFitStepError("passive_fit_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise PassiveFitStepError("passive_fit_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise PassiveFitStepError("passive_fit_qc_preset: EMPTY_PRESET_PATH")
        path = _a206_Path(raw_fspath)
    else:
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_PRESET_PATH")

    text = _a206_read_regular_preset_text(path)
    try:
        raw = _a206_JSON_LOADS(
            text,
            parse_constant=_a206_reject_non_finite_preset_constant,
            object_pairs_hook=_a206_reject_duplicate_preset_keys,
        )
    except PassiveFitStepError:
        raise
    except (_a206_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise PassiveFitStepError("passive_fit_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a206_PRESET_TOP_KEYS:
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise PassiveFitStepError("passive_fit_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a206_is_valid_preset_token(preset_id):
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _a206_VALIDATE_CLEAN_ID(
            preset_id,
            field_name="preset_id",
            ascii_only=True,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a206_PhiF06GuardError:
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a206_ALLOWED_PRESET_SOURCES:
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise PassiveFitStepError("passive_fit_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise PassiveFitStepError("passive_fit_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise PassiveFitStepError("passive_fit_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise PassiveFitStepError("passive_fit_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise PassiveFitStepError("passive_fit_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a206_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a206_PRESET_ASSUMPTIONS_KEYS:
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    raw_allowed_angles = assumptions["allowed_mua_angles_deg"]
    if (
        type(raw_allowed_angles) is not list
        or not (1 <= len(raw_allowed_angles) <= _a206_MAX_ALLOWED_MUA_ANGLES)
    ):
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_ALLOWED_MUA_ANGLES")
    parsed_allowed: List[float] = []
    prev_ang = -1.0
    for raw_ang in raw_allowed_angles:
        ang_val = _a206_preset_exact_float(
            raw_ang,
            allow_zero=True,
            min_value=0.0,
            max_value=90.0,
            strict_upper=True,
        )
        if ang_val <= prev_ang:
            raise PassiveFitStepError("passive_fit_qc_preset: MUA_ANGLES_NOT_STRICTLY_INCREASING")
        prev_ang = ang_val
        parsed_allowed.append(ang_val)
    allowed_mua_angles = tuple(parsed_allowed)

    screw_channel_radius = _a206_preset_exact_float(
        assumptions["screw_channel_radius_mm"],
        allow_zero=False,
        min_value=_a206_CHANNEL_RADIUS_MIN_MM,
        max_value=_a206_CHANNEL_RADIUS_MAX_MM,
    )

    default_optimize = assumptions["default_optimize_mua_angles"]
    if type(default_optimize) is not bool:
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_DEFAULT_OPTIMIZE_FLAG")

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _ORIG_THR_FIELDS:
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_PARAMETERS_SECTION")

    max_pair = _a206_preset_exact_float(
        params["max_pairwise_divergence_deg"],
        allow_zero=True,
        min_value=0.0,
        max_value=180.0,
        strict_upper=True,
    )
    max_draw = _a206_preset_exact_float(
        params["max_draw_path_deviation_deg"],
        allow_zero=True,
        min_value=0.0,
        max_value=90.0,
        strict_upper=True,
    )
    min_margin = _a206_preset_exact_float(
        params["min_passive_fit_margin_deg"],
        allow_zero=True,
        min_value=0.0,
        max_value=max_draw,
    )
    max_mua = _a206_preset_exact_float(
        params["max_abutment_correction_deg"],
        allow_zero=True,
        min_value=0.0,
        max_value=90.0,
        strict_upper=True,
    )
    min_space = _a206_preset_exact_float(
        params["min_platform_spacing_mm"],
        allow_zero=True,
        min_value=0.0,
        max_value=_a206_COORD_MAX_MM,
    )

    if not any(a <= max_mua for a in allowed_mua_angles):
        raise PassiveFitStepError("passive_fit_qc_preset: NO_ALLOWED_MUA_WITHIN_MAX_CORRECTION")

    try:
        thresholds = _ORIG_THR_CLS(
            max_pairwise_divergence_deg=max_pair,
            max_draw_path_deviation_deg=max_draw,
            min_passive_fit_margin_deg=min_margin,
            max_abutment_correction_deg=max_mua,
            min_platform_spacing_mm=min_space,
        )
    except (_a206_PassiveFitQCError, ValueError, TypeError):
        raise PassiveFitStepError("passive_fit_qc_preset: INVALID_THRESHOLDS") from None

    return PassiveFitQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        allowed_mua_angles_deg=allowed_mua_angles,
        screw_channel_radius_mm=screw_channel_radius,
        default_optimize_mua_angles=default_optimize,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


_a206_LOAD_PRESET = load_passive_fit_qc_preset


def _a206_scaled_norm3(x: float, y: float, z: float) -> float:
    m = max(abs(x), abs(y), abs(z))
    if not _a206_ISFINITE(m) or m == 0.0:
        return 0.0 if m == 0.0 else float("nan")
    return m * _a206_HYPOT(x / m, y / m, z / m)


def _a206_coerce_adapter_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise PassiveFitStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        (vtype.__module__ == "numpy" or vtype.__module__.startswith("numpy."))
        and vtype.__name__ in _a206_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise PassiveFitStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise PassiveFitStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _a206_ISFINITE(fv):
        raise PassiveFitStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _a206_clean_zero(fv)


def _a206_coerce_adapter_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _a206_COORD_MAX_MM,
) -> Tuple[float, float, float]:
    """Coerce a duck-typed 3-vector (tuple, list, or 1D numeric ndarray) into plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif (
        (vtype.__module__ == "numpy" or vtype.__module__.startswith("numpy."))
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
        and callable(getattr(value, "tolist", None))
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise PassiveFitStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise PassiveFitStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise PassiveFitStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise PassiveFitStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a206_coerce_adapter_float(raw_seq[0], code_prefix),
        _a206_coerce_adapter_float(raw_seq[1], code_prefix),
        _a206_coerce_adapter_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise PassiveFitStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a206_normalize_adapter_dir(
    vec: Tuple[float, float, float],
    code_prefix: str,
) -> Tuple[float, float, float]:
    nrm = _a206_scaled_norm3(vec[0], vec[1], vec[2])
    if not _a206_ISFINITE(nrm) or nrm <= _a206_MIN_DIRECTION_NORM:
        raise PassiveFitStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    m = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    sx, sy, sz = vec[0] / m, vec[1] / m, vec[2] / m
    sn = _a206_HYPOT(sx, sy, sz)
    if not _a206_ISFINITE(sn) or sn <= 0.0:
        raise PassiveFitStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (
        _a206_clean_zero(sx / sn),
        _a206_clean_zero(sy / sn),
        _a206_clean_zero(sz / sn),
    )


def _a206_extract_site_entry(entry: Any) -> Tuple[Any, Any]:
    if type(entry) in (tuple, list):
        if len(entry) != 2:
            raise PassiveFitStepError("passive_fit_qc: INVALID_SITE_ENTRY")
        raw_id, pose = entry[0], entry[1]
    elif entry is not None and getattr(entry, "pose", _a206_MISSING_SENTINEL) is not _a206_MISSING_SENTINEL:
        raw_id = getattr(entry, "fdi", _a206_MISSING_SENTINEL)
        if raw_id is _a206_MISSING_SENTINEL or raw_id is None:
            raw_id = getattr(entry, "site_id", _a206_MISSING_SENTINEL)
        pose = getattr(entry, "pose")
    elif entry is not None and getattr(entry, "platform_lps", _a206_MISSING_SENTINEL) is not _a206_MISSING_SENTINEL:
        raw_id = getattr(entry, "fdi", _a206_MISSING_SENTINEL)
        if raw_id is _a206_MISSING_SENTINEL or raw_id is None:
            raw_id = getattr(entry, "site_id", _a206_MISSING_SENTINEL)
        pose = entry
    else:
        raise PassiveFitStepError("passive_fit_qc: INVALID_SITE_ENTRY")

    if raw_id is _a206_MISSING_SENTINEL or pose is None:
        raise PassiveFitStepError("passive_fit_qc: INVALID_SITE_ENTRY")
    return raw_id, pose


def _a206_resolve_site_map_indices(
    raw_mapping: _a206_Mapping[Any, Any],
    parsed_sites: List[Dict[str, Any]],
    *,
    field_label: str,
) -> Dict[int, Any]:
    n = len(parsed_sites)
    if len(raw_mapping) != n:
        raise PassiveFitStepError(f"passive_fit_qc: {field_label}_SITE_COUNT_MISMATCH")
    fdi_to_idx: Dict[int, int] = {}
    id_to_idx: Dict[str, int] = {}
    for idx, rec in enumerate(parsed_sites):
        if rec["fdi"] is not None:
            fdi_to_idx[rec["fdi"]] = idx
        id_to_idx[rec["site_id"]] = idx

    resolved: Dict[int, Any] = {}
    for key, val in raw_mapping.items():
        if type(key) is int:
            idx_opt = fdi_to_idx.get(key)
        elif type(key) is str:
            try:
                clean_key = _a206_VALIDATE_CLEAN_ID(
                    key,
                    field_name=f"{field_label}_key",
                    allow_dicom_geometry_keys=False,
                )
            except _a206_PhiF06GuardError:
                raise PassiveFitStepError(f"passive_fit_qc: {field_label}_INVALID_SITE_KEY") from None
            idx_opt = id_to_idx.get(clean_key)
        else:
            raise PassiveFitStepError(f"passive_fit_qc: {field_label}_INVALID_SITE_KEY")
        if idx_opt is None:
            raise PassiveFitStepError(f"passive_fit_qc: {field_label}_UNKNOWN_SITE_KEY")
        if idx_opt in resolved:
            raise PassiveFitStepError(f"passive_fit_qc: {field_label}_DUPLICATE_SITE_KEY")
        resolved[idx_opt] = val
    if len(resolved) != n:
        raise PassiveFitStepError(f"passive_fit_qc: {field_label}_MISSING_SITE_ENTRY")
    return resolved


def _a206_resolve_site_mua_angles(
    raw_angles: Any,
    parsed_sites: List[Dict[str, Any]],
) -> List[float]:
    n = len(parsed_sites)
    raw_list: List[Any]
    if isinstance(raw_angles, _a206_Mapping):
        by_idx = _a206_resolve_site_map_indices(raw_angles, parsed_sites, field_label="MUA_ANGLES")
        raw_list = [by_idx[i] for i in range(n)]
    elif type(raw_angles) in (tuple, list):
        if len(raw_angles) != n:
            raise PassiveFitStepError("passive_fit_qc: MUA_ANGLES_LENGTH_MISMATCH")
        raw_list = list(raw_angles)
    else:
        raise PassiveFitStepError("passive_fit_qc: INVALID_MUA_ANGLES_TYPE")

    out: List[float] = []
    for item in raw_list:
        ang = _a206_coerce_adapter_float(item, "passive_fit_qc")
        if not (0.0 <= ang < 90.0):
            raise PassiveFitStepError("passive_fit_qc: INVALID_MUA_ANGLE_DEG")
        out.append(ang)
    return out


def _a206_resolve_site_rotation_dirs(
    raw_dirs: Any,
    parsed_sites: List[Dict[str, Any]],
) -> List[Optional[Tuple[float, float, float]]]:
    n = len(parsed_sites)
    raw_list: List[Any]
    if isinstance(raw_dirs, _a206_Mapping):
        by_idx = _a206_resolve_site_map_indices(raw_dirs, parsed_sites, field_label="ROTATION_DIRS")
        raw_list = [by_idx[i] for i in range(n)]
    elif type(raw_dirs) in (tuple, list):
        if len(raw_dirs) != n:
            raise PassiveFitStepError("passive_fit_qc: ROTATION_DIRS_LENGTH_MISMATCH")
        raw_list = list(raw_dirs)
    else:
        raise PassiveFitStepError("passive_fit_qc: INVALID_ROTATION_DIRS_TYPE")

    out: List[Optional[Tuple[float, float, float]]] = []
    for item in raw_list:
        if item is None:
            out.append(None)
        else:
            vec = _a206_coerce_adapter_vec3(item, "passive_fit_qc", max_abs=None)
            out.append(_a206_normalize_adapter_dir(vec, "passive_fit_qc"))
    return out


def evaluate_multi_implant_passive_fit_qc(
    sites: _a206_Sequence[Any],
    *,
    optimize_mua_angles: Optional[bool] = None,
    site_mua_angles_deg: Optional[_a206_Union[_a206_Mapping[Any, float], _a206_Sequence[float]]] = None,
    site_mua_rotation_dirs_lps: Optional[
        _a206_Union[
            _a206_Mapping[Any, Optional[_a206_Sequence[float]]],
            _a206_Sequence[Optional[_a206_Sequence[float]]],
        ]
    ] = None,
    screw_channel_radius_mm: Optional[float] = None,
    preset_path: Optional[_a206_Union[_a206_Path, str, _a206_os.PathLike]] = None,
    case_tag: str = "step7_passive_fit_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Chairside adapter for V2-110 Multi-Unit Passive-Fit & MUA Divergence QC.

    - Calls ``_assert_not_monkeypatched()`` before any work.
    - Negates duck-typed ``EditPose.axis_lps`` (platform -> apex) to apical -> coronal
      and reports ``optimal_draw_path_coronal_lps`` in the coronal convention.
    - Enforces Rule 5 honesty:
      * Providing ``site_mua_angles_deg`` (or ``site_mua_rotation_dirs_lps``) while
        effective ``optimize_mua_angles`` is ``True`` fails closed
        (``AMBIGUOUS_MUA_ANGLE_MODE``).
      * Fixed mode (``optimize_mua_angles=False``) with any ``angle > 0`` and missing
        or collinear rotation direction fails closed
        (``MISSING_ROTATION_DIR_FOR_FIXED_ANGLED_MUA``).
      * Optimized mode (``optimize_mua_angles=True``) that auto-selects any angled MUA
        (``selected_mua_angles_deg > 0``) downgrades upstream ``PASS`` to ``UNKNOWN``
        with ``adapter_reasons=("ANGLED_MUA_HEX_INDEX_UNCONFIRMED",)``.
      * Upstream ``FAIL`` and ``< 2``-site ``UNKNOWN`` pass through unchanged in
        ``failure_reasons`` while preserving ``adapter_reasons``.
    - Never mutates ``review_graph`` and fails closed with static zero-echo errors.
    """
    try:
        _assert_not_monkeypatched()
    except PassiveFitStepError:
        raise PassiveFitStepError("passive_fit_qc: MONKEYPATCH_DETECTED") from None

    if review_graph is not None and type(review_graph) is not _ORIG_REVIEW_GRAPH_CLS:
        raise PassiveFitStepError("passive_fit_qc: INVALID_REVIEW_GRAPH")

    try:
        clean_case_tag = _a206_VALIDATE_CLEAN_ID(
            case_tag,
            field_name="case_tag",
            allow_dicom_geometry_keys=False,
        )
    except _a206_PhiF06GuardError:
        raise PassiveFitStepError("passive_fit_qc: INVALID_CASE_TAG") from None

    preset = _a206_LOAD_PRESET(preset_path)

    if optimize_mua_angles is None:
        eff_optimize = preset.default_optimize_mua_angles
    elif type(optimize_mua_angles) is bool:
        eff_optimize = optimize_mua_angles
    else:
        raise PassiveFitStepError("passive_fit_qc: INVALID_OPTIMIZE_FLAG")

    if eff_optimize and (site_mua_angles_deg is not None or site_mua_rotation_dirs_lps is not None):
        raise PassiveFitStepError("passive_fit_qc: AMBIGUOUS_MUA_ANGLE_MODE")

    if screw_channel_radius_mm is None:
        eff_channel_radius = preset.screw_channel_radius_mm
    else:
        eff_channel_radius = _a206_coerce_adapter_float(screw_channel_radius_mm, "passive_fit_qc")
        if not (_a206_CHANNEL_RADIUS_MIN_MM <= eff_channel_radius <= _a206_CHANNEL_RADIUS_MAX_MM):
            raise PassiveFitStepError("passive_fit_qc: INVALID_SCREW_CHANNEL_RADIUS")

    if (
        sites is None
        or isinstance(sites, (bool, str, bytes, bytearray, _a206_Mapping, set, frozenset))
        or not isinstance(sites, _a206_Iterable)
    ):
        raise PassiveFitStepError("passive_fit_qc: EXPECTED_ORDERED_SEQUENCE")

    raw_items: List[Any] = []
    for item in sites:
        if len(raw_items) >= _a206_MAX_ADAPTER_IMPLANTS:
            raise PassiveFitStepError("passive_fit_qc: TOO_MANY_IMPLANTS")
        raw_items.append(item)
    if len(raw_items) < _a206_MIN_ADAPTER_IMPLANTS:
        raise PassiveFitStepError("passive_fit_qc: AT_LEAST_1_IMPLANT_REQUIRED")

    parsed_sites: List[Dict[str, Any]] = []
    seen_site_keys: set = set()
    seen_arches: set = set()
    has_fdi = False
    has_custom = False

    for item in raw_items:
        raw_id, pose = _a206_extract_site_entry(item)
        if type(raw_id) is int:
            has_fdi = True
            if raw_id in _a206_MANDIBLE_FDI_ORDER:
                arch = "mandible"
                order_key = _a206_MANDIBLE_FDI_ORDER[raw_id]
            elif raw_id in _a206_MAXILLA_FDI_ORDER:
                arch = "maxilla"
                order_key = _a206_MAXILLA_FDI_ORDER[raw_id]
            else:
                raise PassiveFitStepError("passive_fit_qc: INVALID_PERMANENT_FDI")
            seen_arches.add(arch)
            site_id = f"FDI-{raw_id}"
            fdi_val: Optional[int] = raw_id
        elif type(raw_id) is str:
            has_custom = True
            try:
                site_id = _a206_VALIDATE_CLEAN_ID(
                    raw_id,
                    field_name="site_id",
                    allow_dicom_geometry_keys=False,
                )
            except _a206_PhiF06GuardError:
                raise PassiveFitStepError("passive_fit_qc: INVALID_SITE_ID") from None
            order_key = len(parsed_sites)
            fdi_val = None
        else:
            raise PassiveFitStepError("passive_fit_qc: INVALID_SITE_ID")

        if has_fdi and has_custom:
            raise PassiveFitStepError("passive_fit_qc: MIXED_FDI_AND_CUSTOM_IDS")
        if len(seen_arches) > 1:
            raise PassiveFitStepError("passive_fit_qc: MIXED_ARCH_FDI_REJECTED")

        dk = _a206_canonical_dup_key(site_id)
        if dk in seen_site_keys:
            raise PassiveFitStepError("passive_fit_qc: DUPLICATE_SITE_ID")
        seen_site_keys.add(dk)

        plat = _a206_coerce_adapter_vec3(
            getattr(pose, "platform_lps", None),
            "passive_fit_qc",
            max_abs=_a206_COORD_MAX_MM,
        )
        axis_raw = _a206_coerce_adapter_vec3(
            getattr(pose, "axis_lps", None),
            "passive_fit_qc",
            max_abs=None,
        )
        axis_unit = _a206_normalize_adapter_dir(axis_raw, "passive_fit_qc")
        # EditPose / ImplantPlan axis_lps points platform -> apex; negate to apical -> coronal.
        u_coronal = (
            _a206_clean_zero(-axis_unit[0]),
            _a206_clean_zero(-axis_unit[1]),
            _a206_clean_zero(-axis_unit[2]),
        )

        parsed_sites.append(
            {
                "fdi": fdi_val,
                "site_id": site_id,
                "order_key": order_key,
                "platform_lps": plat,
                "axis_coronal_lps": u_coronal,
            }
        )

    # Reject coincident platforms (dist <= 1e-6 mm) fail-closed.
    n_sites = len(parsed_sites)
    for i in range(n_sites):
        pi = parsed_sites[i]["platform_lps"]
        for j in range(i + 1, n_sites):
            pj = parsed_sites[j]["platform_lps"]
            dx = pj[0] - pi[0]
            dy = pj[1] - pi[1]
            dz = pj[2] - pi[2]
            dist = _a206_HYPOT(dx, dy, dz)
            if not _a206_ISFINITE(dist) or dist <= _a206_COINCIDENT_TOL_MM:
                raise PassiveFitStepError("passive_fit_qc: COINCIDENT_PLATFORMS")

    # Resolve positional per-site overrides BEFORE canonical FDI sorting.
    if site_mua_angles_deg is None:
        resolved_angles = [0.0] * n_sites
    else:
        resolved_angles = _a206_resolve_site_mua_angles(site_mua_angles_deg, parsed_sites)

    if site_mua_rotation_dirs_lps is None:
        resolved_rot_dirs: List[Optional[Tuple[float, float, float]]] = [None] * n_sites
    else:
        resolved_rot_dirs = _a206_resolve_site_rotation_dirs(site_mua_rotation_dirs_lps, parsed_sites)

    for rec, ang, rdir in zip(parsed_sites, resolved_angles, resolved_rot_dirs):
        if not eff_optimize and ang > 0.0:
            if rdir is None:
                raise PassiveFitStepError(
                    "passive_fit_qc: MISSING_ROTATION_DIR_FOR_FIXED_ANGLED_MUA"
                )
            u_cor = rec["axis_coronal_lps"]
            dot_ur = rdir[0] * u_cor[0] + rdir[1] * u_cor[1] + rdir[2] * u_cor[2]
            px = rdir[0] - dot_ur * u_cor[0]
            py = rdir[1] - dot_ur * u_cor[1]
            pz = rdir[2] - dot_ur * u_cor[2]
            perp_norm = _a206_scaled_norm3(px, py, pz)
            if not _a206_ISFINITE(perp_norm) or perp_norm <= _a206_MIN_ROTATION_PERP_NORM:
                raise PassiveFitStepError(
                    "passive_fit_qc: MISSING_ROTATION_DIR_FOR_FIXED_ANGLED_MUA"
                )
        rec["abutment_angle_deg"] = ang
        rec["abutment_rotation_dir_lps"] = rdir

    if has_fdi:
        ordered_sites = sorted(parsed_sites, key=lambda r: r["order_key"])
        ordering_mode = "canonical_fdi_arch"
        arch_label = next(iter(seen_arches))
    else:
        ordered_sites = parsed_sites
        ordering_mode = "caller_sequence"
        arch_label = "custom"

    ordered_specs: List[Any] = []
    for rec in ordered_sites:
        try:
            spec = _ORIG_SITE_CLS(
                site_id=rec["site_id"],
                platform_lps=rec["platform_lps"],
                implant_axis_lps=rec["axis_coronal_lps"],
                abutment_angle_deg=float(rec["abutment_angle_deg"]),
                abutment_rotation_dir_lps=rec["abutment_rotation_dir_lps"],
                screw_channel_radius_mm=float(eff_channel_radius),
                allowed_mua_angles_deg=preset.allowed_mua_angles_deg,
            )
        except (
            _a206_PassiveFitQCError,
            PassiveFitStepError,
            _a206_PhiF06GuardError,
            ValueError,
            TypeError,
        ):
            raise PassiveFitStepError("passive_fit_qc: INVALID_SITE_SPEC") from None
        ordered_specs.append(spec)

    try:
        qc = _ORIG_EVALUATE_QC(
            tuple(ordered_specs),
            thresholds=preset.thresholds,
            optimize_mua_angles=eff_optimize,
            case_tag=clean_case_tag,
        )
    except (
        _a206_PassiveFitQCError,
        PassiveFitStepError,
        _a206_PhiF06GuardError,
        ValueError,
        TypeError,
    ):
        raise PassiveFitStepError("passive_fit_qc: EVALUATION_FAILED") from None

    try:
        diag = _a206_DIAGNOSTICS_FN(qc, case_tag=clean_case_tag, review_graph=review_graph)
    except (
        _a206_PassiveFitQCError,
        PassiveFitStepError,
        _a206_PhiF06GuardError,
        ValueError,
        TypeError,
    ):
        raise PassiveFitStepError("passive_fit_qc: DIAGNOSTICS_FAILED") from None

    # Opus 206-3 & X-5 Rule 5 Decision Table.
    any_angled_auto = bool(eff_optimize and any(a > 0.0 for a in qc.selected_mua_angles_deg))
    adapter_reasons: Tuple[str, ...] = (
        (_a206_ANGLED_MUA_UNCONFIRMED_REASON,) if any_angled_auto else ()
    )

    diag_status = diag["status"]
    if diag_status == "UNKNOWN":
        effective_status = "UNKNOWN"
        effective_passed = False
        effective_failure_reasons = tuple(diag["failure_reasons"])
        adapter_reasons = ()
    elif diag_status == "FAIL":
        effective_status = "FAIL"
        effective_passed = False
        effective_failure_reasons = tuple(diag["failure_reasons"])
    elif any_angled_auto:
        effective_status = "UNKNOWN"
        effective_passed = False
        effective_failure_reasons = (_a206_ANGLED_MUA_UNCONFIRMED_REASON,)
    else:
        effective_status = "PASS"
        effective_passed = True
        effective_failure_reasons = ()

    return {
        "qc": qc,
        "diagnostics": diag,
        "status": effective_status,
        "passed": effective_passed,
        "failure_reasons": effective_failure_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "arch": arch_label,
        "ordering_mode": ordering_mode,
        "ordered_site_ids": tuple(s.site_id for s in ordered_specs),
        "optimize_mua_angles": eff_optimize,
        "draw_path_convention": _a206_DRAW_PATH_CONVENTION,
        "optimal_draw_path_coronal_lps": qc.optimal_draw_path_lps,
        "selected_mua_angles_deg": qc.selected_mua_angles_deg,
        "allowed_mua_angles_deg": preset.allowed_mua_angles_deg,
        "screw_channel_radius_mm": eff_channel_radius,
        "sheffield_gap_measured": False,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a206_is_valid_unit_vec3(raw: Any) -> bool:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return False
    if not all(type(c) is float and _a206_ISFINITE(c) for c in raw):
        return False
    nrm = _a206_scaled_norm3(raw[0], raw[1], raw[2])
    return _a206_ISFINITE(nrm) and abs(nrm - 1.0) <= 1e-4


def format_passive_fit_qc_status(
    bundle: Optional[_a206_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for Multi-Unit Passive-Fit & MUA QC.

    - Zero forward/back slashes, zero micro symbols, and full ``ivn.phi_f06_guard`` validation
      on every line.
    - Independently re-verifies Rule 5 downgrade consistency (auto angled MUA -> UNKNOWN)
      and blocks tampered PASS bundles.
    - Discloses assumed MUA catalog, unconfirmed hex azimuth on FAIL or UNKNOWN, coronal draw
      path convention, and unmeasured post-fabrication Sheffield 1-screw gap.
    - Fails closed to static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` on any error or tampering.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a206_Mapping):
        return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    ordering_mode = bundle.get("ordering_mode")
    eff_optimize = bundle.get("optimize_mua_angles")
    draw_conv = bundle.get("draw_path_convention")
    sheffield_measured = bundle.get("sheffield_gap_measured")
    allowed_angles = bundle.get("allowed_mua_angles_deg")
    bundle_sel_angles = bundle.get("selected_mua_angles_deg")
    bundle_draw = bundle.get("optimal_draw_path_coronal_lps")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _a206_ALLOWED_PRESET_SOURCES
        or type(ordering_mode) is not str
        or ordering_mode not in _a206_ALLOWED_ORDERING_MODES
        or type(eff_optimize) is not bool
        or type(draw_conv) is not str
        or draw_conv != _a206_DRAW_PATH_CONVENTION
        or sheffield_measured is not False
        or not isinstance(allowed_angles, (list, tuple))
        or not (1 <= len(allowed_angles) <= _a206_MAX_ALLOWED_MUA_ANGLES)
        or not isinstance(bundle_sel_angles, (list, tuple))
        or type(bundle_status) is not str
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
    ):
        return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    prev_allow = -1.0
    for ang in allowed_angles:
        if type(ang) is not float or not _a206_ISFINITE(ang) or not (0.0 <= ang < 90.0) or ang <= prev_allow:
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
        prev_allow = ang

    try:
        _a206_validate_preset_disclaimer(disclaimer_vi)
    except PassiveFitStepError:
        return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    diag_status = diag.get("status")
    diag_overall = diag.get("overall_status")
    diag_passed = diag.get("passed")
    n_sites = diag.get("n_sites")
    diag_opt = diag.get("optimize_mua_angles")
    diag_reasons = diag.get("failure_reasons")
    diag_sel_angles = diag.get("selected_mua_angles_deg")

    if (
        type(diag_status) is not str
        or diag_status not in ("PASS", "FAIL", "UNKNOWN")
        or diag_overall != diag_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or type(n_sites) is not int
        or not (_a206_MIN_ADAPTER_IMPLANTS <= n_sites <= _a206_MAX_ADAPTER_IMPLANTS)
        or type(diag_opt) is not bool
        or diag_opt is not eff_optimize
        or not isinstance(diag_reasons, (list, tuple))
        or not isinstance(diag_sel_angles, (list, tuple))
    ):
        return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    if any(type(r) is not str or r not in _a206_ALLOWED_UPSTREAM_REASONS for r in diag_reasons):
        return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    if diag_status == "PASS":
        if len(diag_reasons) != 0 or n_sites < 2:
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
    elif diag_status == "FAIL":
        if len(diag_reasons) == 0 or _a206_INSUFFICIENT_SITES_REASON in diag_reasons or n_sites < 2:
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
    else:
        if tuple(diag_reasons) != (_a206_INSUFFICIENT_SITES_REASON,) or n_sites >= 2:
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    expected_angle_len = 0 if n_sites < 2 else n_sites
    if len(diag_sel_angles) != expected_angle_len or len(bundle_sel_angles) != expected_angle_len:
        return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
    for da, ba in zip(diag_sel_angles, bundle_sel_angles):
        if (
            type(da) is not float
            or type(ba) is not float
            or not _a206_ISFINITE(da)
            or not _a206_ISFINITE(ba)
            or not (0.0 <= da < 90.0)
            or not _a206_ISCLOSE(da, ba, rel_tol=0.0, abs_tol=1e-9)
        ):
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    # Independently re-verify Rule 5 downgrade consistency (blocks tampered PASS bundles).
    any_angled_auto = bool(eff_optimize and any(a > 0.0 for a in diag_sel_angles))
    if diag_status == "UNKNOWN":
        expected_status = "UNKNOWN"
        expected_passed = False
        expected_reasons = tuple(diag_reasons)
        expected_adapter_reasons: Tuple[str, ...] = ()
    elif diag_status == "FAIL":
        expected_status = "FAIL"
        expected_passed = False
        expected_reasons = tuple(diag_reasons)
        expected_adapter_reasons = (_a206_ANGLED_MUA_UNCONFIRMED_REASON,) if any_angled_auto else ()
    elif any_angled_auto:
        expected_status = "UNKNOWN"
        expected_passed = False
        expected_reasons = (_a206_ANGLED_MUA_UNCONFIRMED_REASON,)
        expected_adapter_reasons = (_a206_ANGLED_MUA_UNCONFIRMED_REASON,)
    else:
        expected_status = "PASS"
        expected_passed = True
        expected_reasons = ()
        expected_adapter_reasons = ()

    if (
        bundle_status != expected_status
        or bundle_passed is not expected_passed
        or tuple(bundle_reasons) != expected_reasons
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
    ):
        return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    max_uncorr = diag.get("max_uncorrected_divergence_deg")
    max_corr = diag.get("max_corrected_divergence_deg")
    max_draw = diag.get("max_draw_path_deviation_deg")
    margin = diag.get("passive_fit_margin_deg")
    min_space = diag.get("min_platform_spacing_mm")
    diag_draw = diag.get("optimal_draw_path_lps")

    if n_sites < 2:
        if any(
            v is not None
            for v in (max_uncorr, max_corr, max_draw, margin, min_space, diag_draw, bundle_draw)
        ):
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
    else:
        for val, non_neg in (
            (max_uncorr, True),
            (max_corr, True),
            (max_draw, True),
            (margin, False),
            (min_space, True),
        ):
            if type(val) is not float or not _a206_ISFINITE(val) or (non_neg and val < 0.0):
                return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
        if max_uncorr > 180.0 or max_corr > 180.0 or max_draw >= 90.0:
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
        if not _a206_is_valid_unit_vec3(diag_draw) or not _a206_is_valid_unit_vec3(bundle_draw):
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
        if not all(
            _a206_ISCLOSE(dc, bc, rel_tol=0.0, abs_tol=1e-7)
            for dc, bc in zip(diag_draw, bundle_draw)
        ):
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    status_badge = (
        f"UNKNOWN ({', '.join(expected_reasons)})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"QC trục lắp thụ động và bù góc MUA (hình học): {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    if n_sites < 2:
        line2 = (
            f"Số trụ: {n_sites} · Chưa đủ tối thiểu 2 trụ để đánh giá trục lắp chung · "
            f"Lý do: {', '.join(expected_reasons)}"
        )
    else:
        max_mua = max(diag_sel_angles)
        mode_txt = "tối ưu MUA tự do" if eff_optimize else "góc MUA cố định"
        reasons_suffix = f" · Lý do: {', '.join(expected_reasons)}" if expected_reasons else ""
        line2 = (
            f"Số trụ: {n_sites} ({mode_txt}) · "
            f"Phân kỳ gốc: {max_uncorr:.1f} độ · "
            f"Sau bù: {max_corr:.1f} độ · "
            f"Lệch trục lắp: {max_draw:.1f} độ · "
            f"Biên dự phòng: {margin:.1f} độ · "
            f"Góc MUA lớn nhất: {max_mua:.1f} độ · "
            f"Khoảng cách bệ nhỏ nhất: {min_space:.2f} mm{reasons_suffix}"
        )

    fail_note = (
        f"FAIL tính trên giá trị giả định ({', '.join(expected_adapter_reasons)}); "
        if (expected_status == "FAIL" and expected_adapter_reasons)
        else ""
    )
    angles_txt = ", ".join(f"{a:.0f}" if a == int(a) else f"{a:.1f}" for a in allowed_angles)
    if n_sites < 2:
        hex_note = "chưa chọn góc MUA do chưa đủ 2 trụ"
    elif any_angled_auto:
        hex_note = "chưa xác nhận rãnh khóa chống xoay hex cho MUA góc"
    elif not eff_optimize:
        hex_note = "góc MUA cố định theo đầu vào"
    else:
        hex_note = "tất cả trụ thẳng 0 độ"
    order_note = (
        ", thứ tự trụ theo trình tự đầu vào tùy chỉnh"
        if ordering_mode == "caller_sequence"
        else ""
    )
    line3 = (
        f"Giả định: {fail_note}trục lắp tính theo hướng từ chóp lên thân răng (coronal), "
        f"danh mục MUA ({angles_txt} độ), {hex_note}, "
        f"chưa đo khe hở Sheffield 1 vít sau chế tác{order_note} — cần bác sĩ xác nhận."
    )

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS
        try:
            _a206_VALIDATE_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a206_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a206_PhiF06GuardError:
            return _a206_UNKNOWN_PASSIVE_FIT_QC_STATUS

    return "\n".join(lines)
