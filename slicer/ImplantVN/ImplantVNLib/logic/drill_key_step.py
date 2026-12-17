"""V2-116: Chairside Slicer logic wrapper for guided drill-key & mouth-opening clearance QC.

Produces a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False``
JSON-serializable summary dictionary (``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
``requires_doctor_confirmation=True``, ``phi_free=True``) that never mutates ``ReviewGraph``.
"""
from __future__ import annotations

from dataclasses import fields
from fractions import Fraction
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple
import unicodedata

from ivn.drill_key_qc import (
    ALLOWED_ADJACENT_MESH_SCOPES,
    ALLOWED_FAILURE_REASONS,
    GuidedHandpieceStackSpec,
    GuidedMouthOpeningAndKeyQC,
    MouthOpeningClearanceThresholds,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph, _AuditLogList as _ORIG_AUDIT_LOG_LIST_CLS

__all__ = [
    "PhiF06GuardError",
    "DrillKeyStepError",
    "guided_mouth_opening_and_key_diagnostics",
]


class DrillKeyStepError(ValueError):
    """Fail-closed zero-echo verification error for chairside drill-key & mouth-opening diagnostics."""


# Immutable import-time bindings so monkeypatching class/module attributes after import cannot bypass checks.
_ORIG_STACK_CLS = GuidedHandpieceStackSpec
_ORIG_THR_CLS = MouthOpeningClearanceThresholds
_ORIG_QC_CLS = GuidedMouthOpeningAndKeyQC
_ORIG_REVIEW_GRAPH_CLS = ReviewGraph
_ORIG_REVIEW_GRAPH_LOG_PROP = ReviewGraph.__dict__.get("log")

_ORIG_STACK_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(GuidedHandpieceStackSpec))
_ORIG_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(MouthOpeningClearanceThresholds))
_ORIG_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in fields(GuidedMouthOpeningAndKeyQC))
_ORIG_ALLOWED_REASONS: FrozenSet[str] = frozenset(ALLOWED_FAILURE_REASONS)
_ORIG_ALLOWED_SCOPES: FrozenSet[str] = frozenset(ALLOWED_ADJACENT_MESH_SCOPES)

_ORIG_VALIDATE_CLEAN_ID = validate_clean_identifier
_ORIG_VALIDATE_NESTED = validate_clean_nested_payload
_ORIG_VALIDATE_DC_DICT = validate_strict_dataclass_dict
_ORIG_VALIDATE_REASONS = validate_closed_failure_reasons
_ORIG_UNICODE_NORMALIZE = unicodedata.normalize
_ORIG_JSON_ENCODER = json.encoder.JSONEncoder(allow_nan=False, ensure_ascii=False)

_MAX_GEOM_MAG_MM = 1_000_000.0
_UNIT_NORM_TOL = 1e-9
_BOUNDARY_TOL_REL = 1e-9
_MAX_QC_ITEMS = 256
_MAX_SUMMARY_NODES = 25_000


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_TOL_REL * max(1.0, abs(float(thr)))


def _dec_frac(val: float) -> Fraction:
    return Fraction(str(float(val)))


def _exact_plain_float(
    val: object,
    field_name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    max_abs: float = _MAX_GEOM_MAG_MM,
) -> float:
    if type(val) is not float:
        raise DrillKeyStepError(f"{field_name}: INVALID_FLOAT_TYPE")
    if not math.isfinite(val) or abs(val) > max_abs:
        raise DrillKeyStepError(f"{field_name}: NON_FINITE_OR_OVERFLOW_FLOAT")
    if not allow_negative:
        if allow_zero:
            if val < 0.0:
                raise DrillKeyStepError(f"{field_name}: NEGATIVE_VALUE_FORBIDDEN")
        elif val <= 0.0:
            raise DrillKeyStepError(f"{field_name}: NON_POSITIVE_VALUE_FORBIDDEN")
    return 0.0 if val == 0.0 else val


def _exact_plain_vec3(
    vec: object,
    field_name: str,
    *,
    require_unit: bool = False,
) -> Tuple[float, float, float]:
    if type(vec) is not tuple or len(vec) != 3:  # type: ignore[arg-type]
        raise DrillKeyStepError(f"{field_name}: INVALID_VEC3_TUPLE")
    x = _exact_plain_float(vec[0], f"{field_name}[0]", allow_zero=True, allow_negative=True)  # type: ignore[index]
    y = _exact_plain_float(vec[1], f"{field_name}[1]", allow_zero=True, allow_negative=True)  # type: ignore[index]
    z = _exact_plain_float(vec[2], f"{field_name}[2]", allow_zero=True, allow_negative=True)  # type: ignore[index]
    if require_unit:
        norm = math.sqrt(x * x + y * y + z * z)
        if not math.isfinite(norm) or abs(norm - 1.0) > _UNIT_NORM_TOL:
            raise DrillKeyStepError(f"{field_name}: NON_UNIT_AXIS_VECTOR")
    return (x, y, z)


def _independently_verify_and_serialize_qc(item: object, idx: int) -> Dict[str, Any]:
    """Full independent re-verification of a ``GuidedMouthOpeningAndKeyQC`` instance (monkeypatch-proof)."""
    lbl = f"qc_results[{idx}]"
    qc_dict = _ORIG_VALIDATE_DC_DICT(
        item,
        _ORIG_QC_FIELDS,
        label=lbl,
        expected_type=_ORIG_QC_CLS,
    )
    spec_obj = qc_dict["stack_spec"]
    thr_obj = qc_dict["thresholds"]

    spec_dict = _ORIG_VALIDATE_DC_DICT(
        spec_obj,
        _ORIG_STACK_FIELDS,
        label=f"{lbl}.stack_spec",
        expected_type=_ORIG_STACK_CLS,
    )
    thr_dict = _ORIG_VALIDATE_DC_DICT(
        thr_obj,
        _ORIG_THR_FIELDS,
        label=f"{lbl}.thresholds",
        expected_type=_ORIG_THR_CLS,
    )

    site_id = _ORIG_VALIDATE_CLEAN_ID(
        qc_dict["site_id"],
        field_name=f"{lbl}.site_id",
        ascii_only=False,
        max_len=128,
        allow_iso_utc=False,
    )
    spec_site_id = _ORIG_VALIDATE_CLEAN_ID(
        spec_dict["site_id"],
        field_name=f"{lbl}.stack_spec.site_id",
        ascii_only=False,
        max_len=128,
        allow_iso_utc=False,
    )
    if site_id != spec_site_id:
        raise DrillKeyStepError(f"{lbl}: SITE_ID_MISMATCH")

    plat = _exact_plain_vec3(spec_dict["platform_lps"], f"{lbl}.platform_lps")
    axis = _exact_plain_vec3(spec_dict["axis_lps"], f"{lbl}.axis_lps", require_unit=True)
    s_off = _exact_plain_float(spec_dict["sleeve_offset_mm"], f"{lbl}.sleeve_offset_mm")
    s_h = _exact_plain_float(spec_dict["sleeve_height_mm"], f"{lbl}.sleeve_height_mm")
    if _dec_frac(s_h) > _dec_frac(s_off):
        raise DrillKeyStepError(f"{lbl}: SLEEVE_HEIGHT_EXCEEDS_OFFSET")
    k_h = _exact_plain_float(
        spec_dict["drill_key_height_mm"], f"{lbl}.drill_key_height_mm", allow_zero=True
    )
    k_r = _exact_plain_float(spec_dict["drill_key_outer_radius_mm"], f"{lbl}.drill_key_outer_radius_mm")
    d_len = _exact_plain_float(spec_dict["drill_total_length_mm"], f"{lbl}.drill_total_length_mm")
    hp_h = _exact_plain_float(spec_dict["handpiece_head_height_mm"], f"{lbl}.handpiece_head_height_mm")
    hp_r = _exact_plain_float(spec_dict["handpiece_head_radius_mm"], f"{lbl}.handpiece_head_radius_mm")
    stop_h = _exact_plain_float(
        spec_dict["drill_stop_thickness_mm"], f"{lbl}.drill_stop_thickness_mm", allow_zero=True
    )

    avail_mm = _exact_plain_float(
        thr_dict["available_inter_arch_opening_mm"], f"{lbl}.available_inter_arch_opening_mm"
    )
    min_margin_mm = _exact_plain_float(
        thr_dict["min_opening_margin_mm"], f"{lbl}.min_opening_margin_mm", allow_zero=True
    )
    min_adj_mm = _exact_plain_float(
        thr_dict["min_adjacent_tooth_clearance_mm"],
        f"{lbl}.min_adjacent_tooth_clearance_mm",
        allow_zero=True,
    )
    max_tilt_deg = _exact_plain_float(
        thr_dict["max_insertion_tilt_for_key_deg"],
        f"{lbl}.max_insertion_tilt_for_key_deg",
        allow_zero=True,
        max_abs=90.0,
    )

    reasons = _ORIG_VALIDATE_REASONS(
        qc_dict["failure_reasons"],
        _ORIG_ALLOWED_REASONS,
        field_name=f"{lbl}.failure_reasons",
    )

    for bfield in (
        "adjacent_mesh_evaluated",
        "mesh_topology_valid",
        "drill_key_solid_overlap",
        "handpiece_solid_overlap",
        "passed",
        "requires_doctor_confirmation",
        "phi_free",
    ):
        if type(qc_dict[bfield]) is not bool:
            raise DrillKeyStepError(f"{lbl}.{bfield}: INVALID_BOOL_TYPE")

    mesh_scope = qc_dict["adjacent_mesh_scope"]
    if type(mesh_scope) is not str or mesh_scope not in _ORIG_ALLOWED_SCOPES:
        raise DrillKeyStepError(f"{lbl}: ADJACENT_MESH_SCOPE_TAMPERED")

    if qc_dict["requires_doctor_confirmation"] is not True:
        raise DrillKeyStepError(f"{lbl}: REQUIRES_DOCTOR_CONFIRMATION_TAMPERED")
    if qc_dict["phi_free"] is not True:
        raise DrillKeyStepError(f"{lbl}: PHI_FREE_TAMPERED")
    if type(qc_dict["frame"]) is not str or qc_dict["frame"] != "CBCT_LPS":
        raise DrillKeyStepError(f"{lbl}: FRAME_TAMPERED")
    if type(qc_dict["evidence_tier"]) is not str or qc_dict["evidence_tier"] != "ESTIMATED":
        raise DrillKeyStepError(f"{lbl}: EVIDENCE_TIER_TAMPERED")
    if type(qc_dict["review_mode"]) is not str or qc_dict["review_mode"] != "draft_ai":
        raise DrillKeyStepError(f"{lbl}: REVIEW_MODE_TAMPERED")
    if type(qc_dict["status"]) is not str or qc_dict["status"] not in ("PASS", "FAIL"):
        raise DrillKeyStepError(f"{lbl}: STATUS_TAMPERED")

    # Independent exact rational stack recomputation.
    f_off = _dec_frac(s_off)
    f_kh = _dec_frac(k_h)
    f_dl = _dec_frac(d_len)
    f_hph = _dec_frac(hp_h)
    f_stop = _dec_frac(stop_h)
    f_avail = _dec_frac(avail_mm)

    f_eng = f_off + f_kh + f_dl + f_hph
    f_seat = f_off + f_kh + f_stop + f_hph
    f_req = f_eng if f_eng >= f_seat else f_seat
    f_stack_min = f_off + f_kh + f_stop
    f_margin = f_avail - f_req

    exp_eng = 0.0 if float(f_eng) == 0.0 else float(f_eng)
    exp_seat = 0.0 if float(f_seat) == 0.0 else float(f_seat)
    exp_req = 0.0 if float(f_req) == 0.0 else float(f_req)
    exp_stack_min = 0.0 if float(f_stack_min) == 0.0 else float(f_stack_min)
    exp_margin = 0.0 if float(f_margin) == 0.0 else float(f_margin)

    eng = _exact_plain_float(qc_dict["engagement_height_mm"], f"{lbl}.engagement_height_mm")
    seat = _exact_plain_float(qc_dict["seated_height_mm"], f"{lbl}.seated_height_mm")
    req = _exact_plain_float(qc_dict["required_entry_height_mm"], f"{lbl}.required_entry_height_mm")
    stack_min = _exact_plain_float(
        qc_dict["stack_minimum_drill_length_mm"], f"{lbl}.stack_minimum_drill_length_mm"
    )
    margin = _exact_plain_float(
        qc_dict["opening_margin_mm"],
        f"{lbl}.opening_margin_mm",
        allow_zero=True,
        allow_negative=True,
        max_abs=4.0 * _MAX_GEOM_MAG_MM,
    )

    if (
        eng != exp_eng
        or seat != exp_seat
        or req != exp_req
        or stack_min != exp_stack_min
        or margin != exp_margin
    ):
        raise DrillKeyStepError(f"{lbl}: STACK_HEIGHT_OR_MARGIN_TAMPERED")

    adj_eval = bool(qc_dict["adjacent_mesh_evaluated"])
    topo_ok = bool(qc_dict["mesh_topology_valid"])
    key_ov = bool(qc_dict["drill_key_solid_overlap"])
    hp_ov = bool(qc_dict["handpiece_solid_overlap"])
    raw_key_clr = qc_dict["drill_key_min_clearance_mm"]
    raw_hp_clr = qc_dict["handpiece_min_clearance_mm"]

    key_clr: Optional[float] = None
    hp_clr: Optional[float] = None
    if not adj_eval:
        if (
            not topo_ok
            or raw_key_clr is not None
            or raw_hp_clr is not None
            or key_ov
            or hp_ov
            or mesh_scope != "not_evaluated"
        ):
            raise DrillKeyStepError(f"{lbl}: UNEVALUATED_MESH_FIELDS_TAMPERED")
    elif not topo_ok:
        if (
            raw_key_clr is not None
            or raw_hp_clr is not None
            or key_ov
            or hp_ov
            or mesh_scope != "invalid_topology"
        ):
            raise DrillKeyStepError(f"{lbl}: INVALID_TOPOLOGY_CLEARANCES_TAMPERED")
    else:
        if mesh_scope not in ("closed_solid", "open_surface_only", "mixed_closed_and_open"):
            raise DrillKeyStepError(f"{lbl}: EVALUATED_MESH_SCOPE_TAMPERED")
        if raw_key_clr is None or raw_hp_clr is None:
            raise DrillKeyStepError(f"{lbl}: MISSING_ADJACENT_CLEARANCES")
        key_clr = _exact_plain_float(
            raw_key_clr,
            f"{lbl}.drill_key_min_clearance_mm",
            allow_zero=True,
            allow_negative=True,
            max_abs=4.0 * _MAX_GEOM_MAG_MM,
        )
        hp_clr = _exact_plain_float(
            raw_hp_clr,
            f"{lbl}.handpiece_min_clearance_mm",
            allow_zero=True,
            allow_negative=True,
            max_abs=4.0 * _MAX_GEOM_MAG_MM,
        )
        hp_span = float(abs(f_dl - f_stop) + f_hph)
        key_lb = -min(k_r, 0.5 * k_h) - 1e-9 if k_h > 0.0 else -1e-9
        hp_lb = -min(hp_r, 0.5 * hp_span) - 1e-9 if hp_span > 0.0 else -1e-9
        if key_clr < key_lb or hp_clr < hp_lb:
            raise DrillKeyStepError(f"{lbl}: CLEARANCE_BELOW_PHYSICAL_CYLINDER_BOUND")
        if (key_clr < -1e-9 and not key_ov) or (key_clr > 1e-9 and key_ov):
            raise DrillKeyStepError(f"{lbl}: DRILL_KEY_SOLID_OVERLAP_WITNESS_TAMPERED")
        if (hp_clr < -1e-9 and not hp_ov) or (hp_clr > 1e-9 and hp_ov):
            raise DrillKeyStepError(f"{lbl}: HANDPIECE_SOLID_OVERLAP_WITNESS_TAMPERED")
        if mesh_scope == "open_surface_only":
            if (key_clr >= 0.0 and key_ov) or (hp_clr >= 0.0 and hp_ov):
                raise DrillKeyStepError(f"{lbl}: OPEN_SURFACE_SOLID_OVERLAP_TAMPERED")

    raw_tilt = qc_dict["key_insertion_tilt_deg"]
    tilt_deg: Optional[float] = None
    if raw_tilt is not None:
        tilt_deg = _exact_plain_float(
            raw_tilt,
            f"{lbl}.key_insertion_tilt_deg",
            allow_zero=True,
            allow_negative=False,
            max_abs=180.0,
        )

    f_min_margin = _dec_frac(min_margin_mm)
    adj_tol = _boundary_tol(min_adj_mm)
    tilt_tol = _boundary_tol(max_tilt_deg)

    exp_reasons: List[str] = []
    if f_margin < 0:
        exp_reasons.append("MOUTH_OPENING_INSUFFICIENT")
    if f_margin < f_min_margin:
        exp_reasons.append("OPENING_MARGIN_BELOW_MIN")
    if adj_eval and topo_ok and key_clr is not None and (key_ov or key_clr < min_adj_mm - adj_tol):
        exp_reasons.append("DRILL_KEY_ADJACENT_COLLISION")
    if adj_eval and topo_ok and hp_clr is not None and (hp_ov or hp_clr < min_adj_mm - adj_tol):
        exp_reasons.append("HANDPIECE_ADJACENT_COLLISION")
    if f_dl < f_stack_min:
        exp_reasons.append("DRILL_LENGTH_BELOW_STACK_MINIMUM")
    if tilt_deg is not None and tilt_deg > max_tilt_deg + tilt_tol:
        exp_reasons.append("KEY_INSERTION_TILT_EXCEEDED")
    if adj_eval and not topo_ok:
        exp_reasons.append("MESH_TOPOLOGY_INVALID")

    exp_tuple = tuple(exp_reasons)
    exp_passed = len(exp_tuple) == 0
    exp_status = "PASS" if exp_passed else "FAIL"

    if reasons != exp_tuple or qc_dict["passed"] is not exp_passed or qc_dict["status"] != exp_status:
        raise DrillKeyStepError(f"{lbl}: VERDICT_OR_FAILURE_REASONS_TAMPERED")

    return {
        "site_id": site_id,
        "frame": "CBCT_LPS",
        "platform_lps": [plat[0], plat[1], plat[2]],
        "axis_lps": [axis[0], axis[1], axis[2]],
        "engagement_height_mm": eng,
        "seated_height_mm": seat,
        "required_entry_height_mm": req,
        "stack_minimum_drill_length_mm": stack_min,
        "opening_margin_mm": margin,
        "drill_key_min_clearance_mm": key_clr,
        "handpiece_min_clearance_mm": hp_clr,
        "drill_key_solid_overlap": key_ov,
        "handpiece_solid_overlap": hp_ov,
        "adjacent_mesh_scope": mesh_scope,
        "key_insertion_tilt_deg": tilt_deg,
        "adjacent_mesh_evaluated": adj_eval,
        "mesh_topology_valid": topo_ok,
        "passed": exp_passed,
        "status": exp_status,
        "failure_reasons": list(exp_tuple),
        "thresholds": {
            "available_inter_arch_opening_mm": avail_mm,
            "min_opening_margin_mm": min_margin_mm,
            "min_adjacent_tooth_clearance_mm": min_adj_mm,
            "max_insertion_tilt_for_key_deg": max_tilt_deg,
        },
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
    }


def _verify_review_graph_read_only(review_graph: object) -> int:
    """Validate ``review_graph`` type and container integrity without mutating a single byte."""
    if type(review_graph) is not _ORIG_REVIEW_GRAPH_CLS:
        raise DrillKeyStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    for base in type(review_graph).__mro__:
        if base is object:
            break
        cls_dict = base.__dict__
        dict_desc = cls_dict.get("__dict__")
        if dict_desc is not None and type(dict_desc).__name__ not in ("getset_descriptor", "member_descriptor"):
            raise DrillKeyStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
        for attr_name in ("a", "log", "_log_entries"):
            if attr_name in cls_dict:
                desc = cls_dict[attr_name]
                if attr_name == "log" and desc is _ORIG_REVIEW_GRAPH_LOG_PROP:
                    continue
                if hasattr(desc, "__get__") or hasattr(desc, "__set__") or hasattr(desc, "__delete__"):
                    raise DrillKeyStepError("review_graph: DESCRIPTOR_SHADOWING_DETECTED")
    try:
        raw_rg_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise DrillKeyStepError("review_graph: INVALID_INTERNAL_CONTAINERS") from None
    if type(raw_rg_dict) is not dict or "a" not in raw_rg_dict:
        raise DrillKeyStepError("review_graph: INVALID_INTERNAL_CONTAINERS")
    raw_a = raw_rg_dict["a"]
    if "_log_entries" in raw_rg_dict:
        raw_log = raw_rg_dict["_log_entries"]
    elif "log" in raw_rg_dict:
        raw_log = raw_rg_dict["log"]
    else:
        raise DrillKeyStepError("review_graph: INVALID_INTERNAL_CONTAINERS")
    if (
        type(raw_a) is not dict
        or type(raw_log) not in (list, _ORIG_AUDIT_LOG_LIST_CLS)
    ):
        raise DrillKeyStepError("review_graph: INVALID_INTERNAL_CONTAINERS")
    return len(raw_a)


def guided_mouth_opening_and_key_diagnostics(
    qc_results: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Produce a tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON summary.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, and never mutates ``review_graph``.
    """
    clean_tag = _ORIG_VALIDATE_CLEAN_ID(
        case_tag,
        field_name="case_tag",
        ascii_only=False,
        max_len=128,
        allow_iso_utc=False,
    )

    graph_artifact_count: Optional[int] = None
    if review_graph is not None:
        graph_artifact_count = _verify_review_graph_read_only(review_graph)

    if type(qc_results) is _ORIG_QC_CLS:
        seq: Tuple[object, ...] = (qc_results,)
    elif type(qc_results) is list or type(qc_results) is tuple:
        if len(qc_results) > _MAX_QC_ITEMS:
            raise DrillKeyStepError("qc_results: MAX_ITEMS_EXCEEDED")
        seq = tuple(qc_results)
    else:
        raise DrillKeyStepError("qc_results: INVALID_SEQUENCE_CONTAINER")

    serialized_items: List[Dict[str, Any]] = []
    seen_site_ids_nfkc: Set[str] = set()
    for idx, item in enumerate(seq):
        ser = _independently_verify_and_serialize_qc(item, idx)
        norm_sid = _ORIG_UNICODE_NORMALIZE("NFKC", ser["site_id"])
        if norm_sid in seen_site_ids_nfkc:
            raise DrillKeyStepError("qc_results: DUPLICATE_SITE_ID")
        seen_site_ids_nfkc.add(norm_sid)
        serialized_items.append(ser)

    n_sites = len(serialized_items)
    n_passed = sum(1 for it in serialized_items if it["passed"] is True)
    n_failed = n_sites - n_passed

    combined_reasons: List[str] = []
    seen_reasons: Set[str] = set()
    blocking_reasons: List[str] = []
    failed_site_ids: List[str] = []

    for it in serialized_items:
        if not it["passed"]:
            failed_site_ids.append(it["site_id"])
        for code in it["failure_reasons"]:
            if code not in seen_reasons:
                seen_reasons.add(code)
                combined_reasons.append(code)
            blocking_reasons.append(code)

    if n_sites == 0:
        overall_status = "UNKNOWN"
        overall_passed = False
        combined_reasons.append("NO_QC_RESULTS_PROVIDED")
        blocking_reasons.append("NO_QC_RESULTS_PROVIDED")
    elif n_failed > 0:
        overall_status = "FAIL"
        overall_passed = False
    else:
        overall_status = "PASS"
        overall_passed = True

    margins = [it["opening_margin_mm"] for it in serialized_items]
    req_heights = [it["required_entry_height_mm"] for it in serialized_items]
    key_clrs = [
        it["drill_key_min_clearance_mm"]
        for it in serialized_items
        if it["drill_key_min_clearance_mm"] is not None
    ]
    hp_clrs = [
        it["handpiece_min_clearance_mm"]
        for it in serialized_items
        if it["handpiece_min_clearance_mm"] is not None
    ]
    tilts = [
        it["key_insertion_tilt_deg"]
        for it in serialized_items
        if it["key_insertion_tilt_deg"] is not None
    ]

    summary: Dict[str, Any] = {
        "diagnostics_kind": "guided_mouth_opening_and_drill_key_qc",
        "case_tag": clean_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_passed,
        "site_count": n_sites,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "failed_site_ids": failed_site_ids,
        "min_opening_margin_mm": min(margins) if margins else None,
        "max_required_entry_height_mm": max(req_heights) if req_heights else None,
        "min_drill_key_clearance_mm": min(key_clrs) if key_clrs else None,
        "min_handpiece_clearance_mm": min(hp_clrs) if hp_clrs else None,
        "any_drill_key_solid_overlap": any(it["drill_key_solid_overlap"] for it in serialized_items),
        "any_handpiece_solid_overlap": any(it["handpiece_solid_overlap"] for it in serialized_items),
        "open_surface_only_site_ids": [
            it["site_id"] for it in serialized_items if it["adjacent_mesh_scope"] == "open_surface_only"
        ],
        "max_key_insertion_tilt_deg": max(tilts) if tilts else None,
        "failure_reasons": combined_reasons,
        "blocking_reasons": blocking_reasons,
        "items": serialized_items,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "clinical_notice": "RESEARCH ONLY - NOT FOR CLINICAL USE",
        "review_graph_provided": review_graph is not None,
        "review_graph_artifact_count": graph_artifact_count,
        "review_graph_mutated": False,
    }

    _ORIG_VALIDATE_NESTED(summary, max_nodes=_MAX_SUMMARY_NODES)
    _ORIG_JSON_ENCODER.encode(summary)
    return summary
