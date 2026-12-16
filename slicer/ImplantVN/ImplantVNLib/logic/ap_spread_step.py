"""Chairside Slicer logic wrapper for Full-Arch All-on-X A-P Spread & Cantilever QC (V2-108).

Strictly read-only, tamper-proof, monkeypatch-proof, PHI/DICOM/F06-free JSON summary generator.
Never mutates ``ReviewGraph`` and always emits ``evidence_tier="ESTIMATED"``,
``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``, ``phi_free=True`` with
``allow_nan=False`` JSON serialization.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional

from ivn.ap_spread_qc import (
    ApSpreadQCError,
    ApSpreadThresholds,
    FAILURE_REASONS_ENUM,
    FullArchApSpreadQC,
    _QC_FIELDS,
    _THRESHOLD_FIELDS,
    _check_clean_label,
    _derive_verdict,
)
from ivn.review import ReviewGraph


class ApSpreadStepError(ValueError):
    """Fail-closed error for tampered, PHI/F06-contaminated, or invalid A-P spread diagnostics."""


_MAX_ABS_NUM: float = 1.0e100
_RATIO_TOL_REL: float = 1e-9


def _step_exact_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = True,
    max_val: Optional[float] = None,
) -> float:
    if type(value) is not float:
        raise ApSpreadStepError(f"{name}: expected exact float")
    if not math.isfinite(value) or abs(value) > _MAX_ABS_NUM or value < 0.0:
        raise ApSpreadStepError(f"{name}: invalid non-finite or negative float")
    if (not allow_zero) and value == 0.0:
        raise ApSpreadStepError(f"{name}: must be strictly positive")
    if max_val is not None and value > max_val:
        raise ApSpreadStepError(f"{name}: exceeds upper bound")
    return 0.0 if value == 0.0 else value


def _step_exact_int(value: Any, name: str, *, min_val: int = 0, max_val: int = 64) -> int:
    if type(value) is not int or value < min_val or value > max_val:
        raise ApSpreadStepError(f"{name}: invalid exact int")
    return value


def _verify_thresholds_independently(thr: Any) -> Dict[str, float]:
    """Independently cross-verify ApSpreadThresholds even if class validate() is monkeypatched."""
    if type(thr) is not ApSpreadThresholds:
        raise ApSpreadStepError("qc_result.thresholds must be exact ApSpreadThresholds")
    t_dict = object.__getattribute__(thr, "__dict__")
    if (
        type(t_dict) is not dict
        or "validate" in t_dict
        or not all(type(k) is str for k in t_dict.keys())
        or set(t_dict.keys()) != _THRESHOLD_FIELDS
    ):
        raise ApSpreadStepError("qc_result.thresholds contains unexpected or shadowed attributes")
    try:
        ApSpreadThresholds.validate(thr)
    except ApSpreadQCError:
        raise ApSpreadStepError("qc_result.thresholds failed validation") from None

    def _thr_num(val: Any, name: str, *, allow_zero: bool, max_val: Optional[float] = None) -> float:
        if type(val) is not float:
            raise ApSpreadStepError(f"thresholds.{name}: expected exact float")
        if not math.isfinite(val) or abs(val) > _MAX_ABS_NUM or val < 0.0:
            raise ApSpreadStepError(f"thresholds.{name}: non-finite or negative")
        if (not allow_zero) and val == 0.0:
            raise ApSpreadStepError(f"thresholds.{name}: must be strictly positive")
        if max_val is not None and val > max_val:
            raise ApSpreadStepError(f"thresholds.{name}: exceeds upper bound")
        return 0.0 if val == 0.0 else val

    return {
        "min_ap_spread_mm": _thr_num(thr.min_ap_spread_mm, "min_ap_spread_mm", allow_zero=False),
        "max_cantilever_to_ap_ratio": _thr_num(
            thr.max_cantilever_to_ap_ratio, "max_cantilever_to_ap_ratio", allow_zero=True
        ),
        "max_cantilever_length_mm": _thr_num(thr.max_cantilever_length_mm, "max_cantilever_length_mm", allow_zero=True),
        "min_support_polygon_area_mm2": _thr_num(
            thr.min_support_polygon_area_mm2, "min_support_polygon_area_mm2", allow_zero=False
        ),
        "max_distal_tilt_deg": _thr_num(
            thr.max_distal_tilt_deg, "max_distal_tilt_deg", allow_zero=True, max_val=90.0
        ),
        "min_inter_implant_span_mm": _thr_num(
            thr.min_inter_implant_span_mm, "min_inter_implant_span_mm", allow_zero=False
        ),
    }


def full_arch_ap_spread_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Any = None,
) -> Dict[str, Any]:
    """Return a tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON diagnostics dict.

    Read-only: never mutates ``review_graph``. Rejects forged/subclassed/tampered
    ``FullArchApSpreadQC`` objects, ``EvilStr`` attributes, and PHI/DICOM/F06 tags with 0 echo.
    """
    if review_graph is not None and type(review_graph) is not ReviewGraph:
        raise ApSpreadStepError("review_graph must be None or an exact ReviewGraph instance")

    try:
        clean_tag = _check_clean_label(case_tag, "case_tag")
    except ApSpreadQCError:
        raise ApSpreadStepError("case_tag failed strict PHI/DICOM/F06 validation (0 echo)") from None

    if type(qc_result) is not FullArchApSpreadQC:
        raise ApSpreadStepError("qc_result must be exact FullArchApSpreadQC (subclasses forbidden)")

    inst_dict = object.__getattribute__(qc_result, "__dict__")
    if (
        type(inst_dict) is not dict
        or "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != _QC_FIELDS
    ):
        raise ApSpreadStepError("qc_result contains unexpected, non-str, or shadowed attributes")

    try:
        FullArchApSpreadQC.validate(qc_result)
    except ApSpreadQCError:
        raise ApSpreadStepError("qc_result failed integrity validation (0 echo)") from None

    # Independent monkeypatch-proof mirror verification of every field, algebra, and verdict.
    if type(qc_result.jaw) is not str or qc_result.jaw not in ("lower", "upper"):
        raise ApSpreadStepError("qc_result.jaw invalid")
    try:
        qc_case_tag = _check_clean_label(qc_result.case_tag, "qc_result.case_tag")
    except ApSpreadQCError:
        raise ApSpreadStepError("qc_result.case_tag failed PHI/DICOM/F06 validation (0 echo)") from None

    if (
        type(qc_result.evidence_tier) is not str
        or qc_result.evidence_tier != "ESTIMATED"
        or type(qc_result.review_mode) is not str
        or qc_result.review_mode != "draft_ai"
        or type(qc_result.requires_doctor_confirmation) is not bool
        or qc_result.requires_doctor_confirmation is not True
        or type(qc_result.phi_free) is not bool
        or qc_result.phi_free is not True
    ):
        raise ApSpreadStepError("qc_result governance flags tampered")

    thr_dict = _verify_thresholds_independently(qc_result.thresholds)

    n_imp = _step_exact_int(qc_result.n_implants, "n_implants", min_val=1, max_val=64)
    n_end = _step_exact_int(qc_result.n_cantilever_endpoints, "n_cantilever_endpoints", min_val=0, max_val=64)
    n_hull = _step_exact_int(qc_result.n_hull_vertices, "n_hull_vertices", min_val=0, max_val=n_imp)

    if type(qc_result.site_ids) is not tuple or len(qc_result.site_ids) != n_imp:
        raise ApSpreadStepError("qc_result.site_ids length mismatch")
    seen_ids = set()
    clean_site_ids = []
    for sid in qc_result.site_ids:
        try:
            cs = _check_clean_label(sid, "site_id")
        except ApSpreadQCError:
            raise ApSpreadStepError("qc_result.site_ids contains forbidden PHI/DICOM/F06 token (0 echo)") from None
        if cs in seen_ids:
            raise ApSpreadStepError("qc_result.site_ids contains duplicate ID")
        seen_ids.add(cs)
        clean_site_ids.append(cs)

    if type(qc_result.distal_tilted_site_ids) is not tuple:
        raise ApSpreadStepError("qc_result.distal_tilted_site_ids must be tuple")
    seen_dt = set()
    clean_dt_ids = []
    for dsid in qc_result.distal_tilted_site_ids:
        try:
            cd = _check_clean_label(dsid, "distal_tilted_site_id")
        except ApSpreadQCError:
            raise ApSpreadStepError("qc_result.distal_tilted_site_ids contains forbidden token (0 echo)") from None
        if cd not in seen_ids or cd in seen_dt:
            raise ApSpreadStepError("qc_result.distal_tilted_site_ids inconsistent with site_ids")
        seen_dt.add(cd)
        clean_dt_ids.append(cd)

    ap = _step_exact_float(qc_result.ap_spread_mm, "ap_spread_mm", allow_zero=True)
    cant = _step_exact_float(qc_result.max_cantilever_mm, "max_cantilever_mm", allow_zero=True)
    area = _step_exact_float(qc_result.support_polygon_area_mm2, "support_polygon_area_mm2", allow_zero=True)
    tilt = _step_exact_float(qc_result.max_distal_tilt_deg, "max_distal_tilt_deg", allow_zero=True, max_val=90.0)

    if n_end == 0 and cant != 0.0:
        raise ApSpreadStepError("max_cantilever_mm must be 0.0 when n_cantilever_endpoints == 0")

    if n_imp < 2:
        if qc_result.min_inter_implant_mm is not None:
            raise ApSpreadStepError("min_inter_implant_mm must be None when n_implants < 2")
        min_span: Optional[float] = None
    else:
        min_span = _step_exact_float(qc_result.min_inter_implant_mm, "min_inter_implant_mm", allow_zero=True)

    if n_imp < 3:
        if n_hull != 0 or ap != 0.0 or area != 0.0 or qc_result.cantilever_to_ap_ratio is not None:
            raise ApSpreadStepError("Metrics inconsistent with n_implants < 3")
        ratio: Optional[float] = None
    elif n_hull == 0:
        if ap != 0.0 or area != 0.0 or qc_result.cantilever_to_ap_ratio is not None:
            raise ApSpreadStepError("Collinear metrics mismatch")
        ratio = None
    elif n_hull < 3:
        raise ApSpreadStepError("Invalid n_hull_vertices")
    else:
        if ap <= 0.0 or area <= 0.0:
            raise ApSpreadStepError("Positive hull requires positive ap_spread_mm and area")
        ratio = _step_exact_float(qc_result.cantilever_to_ap_ratio, "cantilever_to_ap_ratio", allow_zero=True)
        exp_ratio = cant / ap
        if not math.isfinite(exp_ratio) or abs(ratio - exp_ratio) > _RATIO_TOL_REL * max(1.0, abs(exp_ratio)):
            raise ApSpreadStepError("cantilever_to_ap_ratio disagrees with max_cantilever_mm / ap_spread_mm")

    exp_reasons, exp_status = _derive_verdict(
        n_implants=n_imp,
        n_hull_vertices=n_hull,
        ap_spread_mm=ap,
        max_cantilever_mm=cant,
        cantilever_to_ap_ratio=ratio,
        support_polygon_area_mm2=area,
        max_distal_tilt_deg=tilt,
        min_inter_implant_mm=min_span,
        thresholds=qc_result.thresholds,
    )
    if (
        type(qc_result.failure_reasons) is not tuple
        or not all(type(r) is str and r in FAILURE_REASONS_ENUM for r in qc_result.failure_reasons)
        or qc_result.failure_reasons != exp_reasons
        or type(qc_result.status) is not str
        or qc_result.status != exp_status
    ):
        raise ApSpreadStepError("qc_result status or failure_reasons disagrees with independent cross-check")

    payload: Dict[str, Any] = {
        "summary_kind": "full_arch_ap_spread_qc",
        "case_tag": clean_tag,
        "qc_case_tag": qc_case_tag,
        "jaw": qc_result.jaw,
        "status": exp_status,
        "passed": exp_status == "PASS",
        "failure_reasons": list(exp_reasons),
        "site_ids": clean_site_ids,
        "distal_tilted_site_ids": clean_dt_ids,
        "metrics": {
            "n_implants": n_imp,
            "n_cantilever_endpoints": n_end,
            "n_hull_vertices": n_hull,
            "ap_spread_mm": ap,
            "max_cantilever_mm": cant,
            "cantilever_to_ap_ratio": ratio,
            "support_polygon_area_mm2": area,
            "max_distal_tilt_deg": tilt,
            "min_inter_implant_mm": min_span,
        },
        "thresholds": thr_dict,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
    }
    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError, OverflowError):
        raise ApSpreadStepError("Diagnostics payload is not allow_nan=False JSON serializable") from None
    return payload


__all__ = [
    "ApSpreadStepError",
    "full_arch_ap_spread_diagnostics",
]
