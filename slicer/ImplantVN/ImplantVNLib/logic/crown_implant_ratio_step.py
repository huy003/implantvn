"""V2-142 (BSP-M5-10 / BSP-M7-12): Pure-Python chairside diagnostics wrapper for
anatomical/clinical Crown-to-Implant (C/I) ratio, off-axis occlusal eccentricity
lever-arm, load angulation, and crestal-fulcrum bending lever-index QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Pure Python: zero ``slicer``, ``vtk``, ``qt``, or ``re`` imports.
- Reuses canonical PHI / DICOM / Vietnamese / F06 guards directly from
  ``ivn.phi_f06_guard`` (bound at module load; zero duplicated regexes).
- Independently extracts and recomputes every biomechanical metric and verdict
  from raw dataclass ``__dict__`` storage so forged structs and post-import
  monkeypatching of ``CrownImplantRatioQC.validate`` or ``ivn.phi_f06_guard``
  cannot bypass verification.
- Strictly read-only on ``ReviewGraph`` (never mutates ``review_graph``) and
  never claims L7 clinical approval (``evidence_tier="ESTIMATED"``,
  ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``).
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dc_fields
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union
import unicodedata

from ivn.crown_implant_ratio_qc import (
    CROWN_IMPLANT_RATIO_FAILURE_REASONS,
    CROWN_IMPLANT_RATIO_FAILURE_REASON_SET,
    CrownImplantBiomechSpec,
    CrownImplantRatioError,
    CrownImplantRatioQC,
    CrownImplantRatioThresholds,
    evaluate_crown_implant_ratio_qc,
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
    "CrownImplantRatioStepError",
    "DEFAULT_CROWN_IMPLANT_RATIO_QC_PRESET",
    "CrownImplantRatioQCPreset",
    "load_crown_implant_ratio_qc_preset",
    "evaluate_draft_crown_implant_ratio_qc",
    "format_crown_implant_ratio_qc_status",
    "crown_implant_ratio_diagnostics",
]

# Bind canonical guards and exact types at import time so post-import
# monkeypatching on upstream modules cannot weaken validation.
_PhiF06GuardError = PhiF06GuardError
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict

_CrownImplantBiomechSpec = CrownImplantBiomechSpec
_CrownImplantRatioError = CrownImplantRatioError
_CrownImplantRatioThresholds = CrownImplantRatioThresholds
_CrownImplantRatioQC = CrownImplantRatioQC
_evaluate_crown_implant_ratio_qc = evaluate_crown_implant_ratio_qc
_ReviewGraph = ReviewGraph
_JSON_LOADS = json.loads
_JSON_DUMPS = json.dumps

_FAILURE_REASON_ORDER: Tuple[str, ...] = tuple(CROWN_IMPLANT_RATIO_FAILURE_REASONS)
_FAILURE_REASON_SET: FrozenSet[str] = frozenset(CROWN_IMPLANT_RATIO_FAILURE_REASON_SET)

_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_CrownImplantBiomechSpec))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_CrownImplantRatioThresholds))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_CrownImplantRatioQC))

# Internal numerical / DoS bounds (NOT clinical defaults).
_MAX_SITES = 256
_MAX_COORD_MM = 1e6
_MAX_IMPLANT_LENGTH_MM = 1e3
_MAX_IMPLANT_RADIUS_MM = 1e2
_MAX_CROWN_VERTICES = 250_000
_MAX_THR_RATIO = 1e3
_MAX_THR_MM = 1e3
_MAX_THR_ANGLE_DEG = 90.0
_MAX_THR_LEVER_INDEX = 1e4
_BOUNDARY_REL_EPS = 1e-9
_REVERIFY_REL_TOL = 1e-11


class CrownImplantRatioStepError(ValueError):
    """Fail-closed zero-echo error for chairside Crown-to-Implant ratio diagnostics."""


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _btol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _fmatch(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


def _guard_id(value: object, label: str) -> str:
    try:
        return _validate_clean_identifier(
            value,
            field_name=label,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except _PhiF06GuardError as exc:
        raise CrownImplantRatioStepError(str(exc)) from None


def _req_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise CrownImplantRatioStepError(f"{label}: INVALID_FLOAT_FIELD")
    return _clean_zero(value)


def _req_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise CrownImplantRatioStepError(f"{label}: INVALID_INT_FIELD")
    return value


def _req_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise CrownImplantRatioStepError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _req_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise CrownImplantRatioStepError(f"{label}: INVALID_VEC3_TUPLE")
    out = (
        _req_float(value[0], f"{label}[0]"),
        _req_float(value[1], f"{label}[1]"),
        _req_float(value[2], f"{label}[2]"),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise CrownImplantRatioStepError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _req_crown_vertices(
    value: object,
    label: str,
) -> Optional[Tuple[Tuple[float, float, float], ...]]:
    if value is None:
        return None
    if type(value) is not tuple:
        raise CrownImplantRatioStepError(f"{label}: INVALID_TUPLE")
    n = len(value)
    if n == 0 or n > _MAX_CROWN_VERTICES:
        raise CrownImplantRatioStepError(f"{label}: INVALID_VERTEX_COUNT")
    return tuple(_req_vec3(row, f"{label}[{idx}]", max_abs=_MAX_COORD_MM) for idx, row in enumerate(value))


def _safe_unit3(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    x, y, z = vec
    scale = max(abs(x), abs(y), abs(z))
    if not math.isfinite(scale) or scale == 0.0:
        raise CrownImplantRatioStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    sx = x / scale
    sy = y / scale
    sz = z / scale
    norm = math.hypot(sx, sy, sz)
    if not math.isfinite(norm) or norm == 0.0:
        raise CrownImplantRatioStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    ux = _clean_zero(sx / norm)
    uy = _clean_zero(sy / norm)
    uz = _clean_zero(sz / norm)
    if not (math.isfinite(ux) and math.isfinite(uy) and math.isfinite(uz)):
        raise CrownImplantRatioStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return (ux, uy, uz)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.fsum((a[0] * b[0], a[1] * b[1], a[2] * b[2]))


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _recompute_site_expected(
    spec_clean: Dict[str, Any],
    th: Dict[str, float],
) -> Dict[str, Any]:
    plat: Tuple[float, float, float] = spec_clean["platform_center_lps"]
    u_axis: Tuple[float, float, float] = spec_clean["axis_unit_lps"]
    imp_len: float = spec_clean["implant_length_mm"]
    imp_rad: float = spec_clean["implant_radius_mm"]
    contact: Tuple[float, float, float] = spec_clean["occlusal_contact_point_lps"]
    f_unit: Tuple[float, float, float] = spec_clean["force_unit_lps"]
    bone_loss: float = spec_clean["crestal_bone_loss_mm"]
    crown_verts: Optional[Tuple[Tuple[float, float, float], ...]] = spec_clean["crown_vertices_lps"]

    d_c = (contact[0] - plat[0], contact[1] - plat[1], contact[2] - plat[2])
    h_contact = _dot3(d_c, u_axis)
    if not math.isfinite(h_contact) or h_contact <= 0.0:
        raise CrownImplantRatioStepError("site_spec.occlusal_contact_point_lps: NOT_CORONAL_TO_PLATFORM")

    h_anat = h_contact
    v_count = 0
    if crown_verts is not None:
        v_count = len(crown_verts)
        for v in crown_verts:
            dv = (v[0] - plat[0], v[1] - plat[1], v[2] - plat[2])
            hv = _dot3(dv, u_axis)
            if hv > h_anat:
                h_anat = hv
    h_anat = _clean_zero(h_anat)

    l_clin = _clean_zero(imp_len - bone_loss)
    if not math.isfinite(l_clin) or l_clin <= 0.0:
        raise CrownImplantRatioStepError("site_spec: NON_POSITIVE_INTRAOSSEOUS_LENGTH")

    h_clin = _clean_zero(h_anat + bone_loss)
    anat_ci = _clean_zero(h_anat / imp_len)
    clin_ci = _clean_zero(h_clin / l_clin)

    d_perp = (
        d_c[0] - h_contact * u_axis[0],
        d_c[1] - h_contact * u_axis[1],
        d_c[2] - h_contact * u_axis[2],
    )
    r_ecc = _clean_zero(math.hypot(d_perp[0], d_perp[1], d_perp[2]))
    ecc_to_diam = _clean_zero(r_ecc / (2.0 * imp_rad))

    f_up = (-f_unit[0], -f_unit[1], -f_unit[2])
    c_fu = _cross3(f_up, u_axis)
    sin_mag = math.hypot(c_fu[0], c_fu[1], c_fu[2])
    cos_val = _dot3(f_up, u_axis)
    alpha_rad = math.atan2(sin_mag, cos_val)
    alpha_deg = _clean_zero(math.degrees(alpha_rad))

    m_norm = _clean_zero((r_ecc * abs(math.cos(alpha_rad)) + h_clin * math.sin(alpha_rad)) / imp_rad)

    for metric_val in (h_anat, h_clin, l_clin, anat_ci, clin_ci, r_ecc, ecc_to_diam, alpha_deg, m_norm):
        if not math.isfinite(metric_val):
            raise CrownImplantRatioStepError("metrics: NON_FINITE_COMPUTED_METRIC")

    reasons: List[str] = []
    if anat_ci > th["max_anatomical_ci_ratio"] + _btol(th["max_anatomical_ci_ratio"]):
        reasons.append("ANATOMICAL_CI_RATIO_EXCEEDED")
    if clin_ci > th["max_clinical_ci_ratio"] + _btol(th["max_clinical_ci_ratio"]):
        reasons.append("CLINICAL_CI_RATIO_EXCEEDED")
    if r_ecc > th["max_occlusal_eccentricity_mm"] + _btol(th["max_occlusal_eccentricity_mm"]):
        reasons.append("OCCLUSAL_ECCENTRICITY_EXCEEDED")
    if ecc_to_diam > th["max_occlusal_eccentricity_to_diameter_ratio"] + _btol(
        th["max_occlusal_eccentricity_to_diameter_ratio"]
    ):
        reasons.append("ECCENTRICITY_TO_DIAMETER_EXCEEDED")
    if alpha_deg > th["max_off_axis_load_angle_deg"] + _btol(th["max_off_axis_load_angle_deg"]):
        reasons.append("OFF_AXIS_LOAD_ANGLE_EXCEEDED")
    if m_norm > th["max_normalized_bending_lever_index"] + _btol(th["max_normalized_bending_lever_index"]):
        reasons.append("BENDING_LEVER_INDEX_EXCEEDED")
    if l_clin < th["min_engaged_intraosseous_length_mm"] - _btol(th["min_engaged_intraosseous_length_mm"]):
        reasons.append("INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE")

    passed = len(reasons) == 0
    return {
        "anatomical_crown_height_mm": h_anat,
        "clinical_crown_height_mm": h_clin,
        "engaged_intraosseous_length_mm": l_clin,
        "anatomical_ci_ratio": anat_ci,
        "clinical_ci_ratio": clin_ci,
        "occlusal_eccentricity_mm": r_ecc,
        "eccentricity_to_diameter_ratio": ecc_to_diam,
        "off_axis_load_angle_deg": alpha_deg,
        "normalized_bending_lever_index": m_norm,
        "crown_vertex_count": v_count,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "failure_reasons": tuple(reasons),
    }


def _verify_single_qc_item(qc_item: object, idx: int) -> Dict[str, Any]:
    prefix = f"qc_results[{idx}]"
    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc_item,
            _QC_FIELDS,
            label=prefix,
            expected_type=_CrownImplantRatioQC,
        )
    except _PhiF06GuardError as exc:
        raise CrownImplantRatioStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], f"{prefix}.case_id")
    site_id = _guard_id(raw_qc["site_id"], f"{prefix}.site_id")

    if type(raw_qc["frame"]) is not str or raw_qc["frame"] != "CBCT_LPS":
        raise CrownImplantRatioStepError(f"{prefix}.frame: MUST_BE_CBCT_LPS")
    if type(raw_qc["units"]) is not str or raw_qc["units"] != "mm":
        raise CrownImplantRatioStepError(f"{prefix}.units: MUST_BE_MM")
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise CrownImplantRatioStepError(f"{prefix}.evidence_tier: MUST_BE_ESTIMATED")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise CrownImplantRatioStepError(f"{prefix}.review_mode: MUST_BE_DRAFT_AI")
    if raw_qc["requires_doctor_confirmation"] is not True:
        raise CrownImplantRatioStepError(f"{prefix}.requires_doctor_confirmation: MUST_BE_TRUE")

    # Validate nested site_spec strictly from __dict__
    try:
        raw_spec = _validate_strict_dataclass_dict(
            raw_qc["site_spec"],
            _SPEC_FIELDS,
            label=f"{prefix}.site_spec",
            expected_type=_CrownImplantBiomechSpec,
        )
    except _PhiF06GuardError as exc:
        raise CrownImplantRatioStepError(str(exc)) from None

    spec_sid = _guard_id(raw_spec["site_id"], f"{prefix}.site_spec.site_id")
    if spec_sid != site_id:
        raise CrownImplantRatioStepError(f"{prefix}.site_id: MISMATCH_SITE_SPEC")

    plat = _req_vec3(raw_spec["platform_center_lps"], f"{prefix}.site_spec.platform_center_lps", max_abs=_MAX_COORD_MM)
    axis_raw = _req_vec3(
        raw_spec["axis_apical_to_coronal_lps"], f"{prefix}.site_spec.axis_apical_to_coronal_lps", max_abs=None
    )
    u_axis = _safe_unit3(axis_raw, f"{prefix}.site_spec.axis_apical_to_coronal_lps")

    imp_len = _req_float(raw_spec["implant_length_mm"], f"{prefix}.site_spec.implant_length_mm")
    if not (0.0 < imp_len <= _MAX_IMPLANT_LENGTH_MM):
        raise CrownImplantRatioStepError(f"{prefix}.site_spec.implant_length_mm: OUT_OF_RANGE")

    imp_rad = _req_float(raw_spec["implant_radius_mm"], f"{prefix}.site_spec.implant_radius_mm")
    if not (0.0 < imp_rad <= _MAX_IMPLANT_RADIUS_MM):
        raise CrownImplantRatioStepError(f"{prefix}.site_spec.implant_radius_mm: OUT_OF_RANGE")

    contact = _req_vec3(
        raw_spec["occlusal_contact_point_lps"], f"{prefix}.site_spec.occlusal_contact_point_lps", max_abs=_MAX_COORD_MM
    )
    force_raw = _req_vec3(raw_spec["occlusal_force_dir_lps"], f"{prefix}.site_spec.occlusal_force_dir_lps", max_abs=None)
    f_unit = _safe_unit3(force_raw, f"{prefix}.site_spec.occlusal_force_dir_lps")

    bone_loss = _req_float(raw_spec["crestal_bone_loss_mm"], f"{prefix}.site_spec.crestal_bone_loss_mm")
    if not (0.0 <= bone_loss < imp_len):
        raise CrownImplantRatioStepError(f"{prefix}.site_spec.crestal_bone_loss_mm: OUT_OF_RANGE")

    crown_verts = _req_crown_vertices(raw_spec["crown_vertices_lps"], f"{prefix}.site_spec.crown_vertices_lps")

    spec_clean: Dict[str, Any] = {
        "site_id": spec_sid,
        "platform_center_lps": plat,
        "axis_unit_lps": u_axis,
        "implant_length_mm": imp_len,
        "implant_radius_mm": imp_rad,
        "occlusal_contact_point_lps": contact,
        "force_unit_lps": f_unit,
        "crestal_bone_loss_mm": bone_loss,
        "crown_vertices_lps": crown_verts,
    }

    # Validate nested thresholds strictly from __dict__
    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label=f"{prefix}.thresholds",
            expected_type=_CrownImplantRatioThresholds,
        )
    except _PhiF06GuardError as exc:
        raise CrownImplantRatioStepError(str(exc)) from None

    max_anat = _req_float(raw_th["max_anatomical_ci_ratio"], f"{prefix}.thresholds.max_anatomical_ci_ratio")
    max_clin = _req_float(raw_th["max_clinical_ci_ratio"], f"{prefix}.thresholds.max_clinical_ci_ratio")
    max_ecc = _req_float(raw_th["max_occlusal_eccentricity_mm"], f"{prefix}.thresholds.max_occlusal_eccentricity_mm")
    max_ed = _req_float(
        raw_th["max_occlusal_eccentricity_to_diameter_ratio"],
        f"{prefix}.thresholds.max_occlusal_eccentricity_to_diameter_ratio",
    )
    max_ang = _req_float(raw_th["max_off_axis_load_angle_deg"], f"{prefix}.thresholds.max_off_axis_load_angle_deg")
    max_lever = _req_float(
        raw_th["max_normalized_bending_lever_index"], f"{prefix}.thresholds.max_normalized_bending_lever_index"
    )
    min_anch = _req_float(
        raw_th["min_engaged_intraosseous_length_mm"], f"{prefix}.thresholds.min_engaged_intraosseous_length_mm"
    )

    if not (0.0 < max_anat <= _MAX_THR_RATIO) or not (0.0 < max_clin <= _MAX_THR_RATIO):
        raise CrownImplantRatioStepError(f"{prefix}.thresholds: CI_RATIO_OUT_OF_RANGE")
    if not (0.0 <= max_ecc <= _MAX_THR_MM) or not (0.0 <= max_ed <= _MAX_THR_RATIO):
        raise CrownImplantRatioStepError(f"{prefix}.thresholds: ECCENTRICITY_OUT_OF_RANGE")
    if not (0.0 <= max_ang <= _MAX_THR_ANGLE_DEG) or not (0.0 <= max_lever <= _MAX_THR_LEVER_INDEX):
        raise CrownImplantRatioStepError(f"{prefix}.thresholds: ANGLE_OR_LEVER_OUT_OF_RANGE")
    if not (0.0 < min_anch <= _MAX_IMPLANT_LENGTH_MM):
        raise CrownImplantRatioStepError(f"{prefix}.thresholds.min_engaged_intraosseous_length_mm: OUT_OF_RANGE")

    th_clean: Dict[str, float] = {
        "max_anatomical_ci_ratio": max_anat,
        "max_clinical_ci_ratio": max_clin,
        "max_occlusal_eccentricity_mm": max_ecc,
        "max_occlusal_eccentricity_to_diameter_ratio": max_ed,
        "max_off_axis_load_angle_deg": max_ang,
        "max_normalized_bending_lever_index": max_lever,
        "min_engaged_intraosseous_length_mm": min_anch,
    }

    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _FAILURE_REASON_SET,
            field_name=f"{prefix}.failure_reasons",
        )
    except _PhiF06GuardError as exc:
        raise CrownImplantRatioStepError(str(exc)) from None

    status = raw_qc["status"]
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise CrownImplantRatioStepError(f"{prefix}.status: INVALID_STATUS")
    passed = _req_bool(raw_qc["passed"], f"{prefix}.passed")
    v_count = _req_int(raw_qc["crown_vertex_count"], f"{prefix}.crown_vertex_count")

    exp = _recompute_site_expected(spec_clean, th_clean)
    if v_count != exp["crown_vertex_count"]:
        raise CrownImplantRatioStepError(f"{prefix}.crown_vertex_count: MISMATCH_RECOMPUTED")

    metrics_out: Dict[str, float] = {}
    for fkey in (
        "anatomical_crown_height_mm",
        "clinical_crown_height_mm",
        "engaged_intraosseous_length_mm",
        "anatomical_ci_ratio",
        "clinical_ci_ratio",
        "occlusal_eccentricity_mm",
        "eccentricity_to_diameter_ratio",
        "off_axis_load_angle_deg",
        "normalized_bending_lever_index",
    ):
        av = _req_float(raw_qc[fkey], f"{prefix}.{fkey}")
        if not _fmatch(av, exp[fkey]):
            raise CrownImplantRatioStepError(f"{prefix}.{fkey}: MISMATCH_RECOMPUTED")
        metrics_out[fkey] = av

    if reasons != exp["failure_reasons"] or passed is not exp["passed"] or status != exp["status"]:
        raise CrownImplantRatioStepError(f"{prefix}.verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    return {
        "case_id": case_id,
        "site_id": site_id,
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "implant_length_mm": imp_len,
        "implant_radius_mm": imp_rad,
        "crestal_bone_loss_mm": bone_loss,
        "crown_vertex_count": v_count,
        "metrics": metrics_out,
        "thresholds": th_clean,
    }


def crown_implant_ratio_diagnostics(
    qc_results: Union[CrownImplantRatioQC, Sequence[CrownImplantRatioQC]],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free JSON summary.

    Accepts either a single :class:`CrownImplantRatioQC` or a non-empty exact
    ``tuple``/``list`` of :class:`CrownImplantRatioQC` results with distinct
    NFC/NFKC-normalized ``site_id`` values.

    - Independently re-verifies every dataclass ``__dict__``, exact runtime type,
      closed failure enum, and full C/I + off-axis lever-arm math (catching forged
      structs even if ``CrownImplantRatioQC.validate`` or ``ivn.phi_f06_guard``
      are monkeypatched after import).
    - NEVER mutates ``review_graph`` and NEVER claims L7 clinical approval.
    - Guarantees zero-echo PHI / DICOM / Vietnamese / F06 protection and
      ``allow_nan=False`` JSON serialization.
    """
    clean_case_tag = _guard_id(case_tag, "case_tag")

    if review_graph is not None and type(review_graph) is not _ReviewGraph:
        raise CrownImplantRatioStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")

    qtype = type(qc_results)
    if qtype is _CrownImplantRatioQC:
        items: Tuple[object, ...] = (qc_results,)
    elif qtype in (tuple, list):
        n_items = len(qc_results)  # type: ignore[arg-type]
        if n_items == 0 or n_items > _MAX_SITES:
            raise CrownImplantRatioStepError("qc_results: INVALID_SITE_COUNT")
        items = tuple(qc_results)  # type: ignore[arg-type]
    else:
        raise CrownImplantRatioStepError("qc_results: INVALID_CONTAINER_OR_TYPE")

    seen_nfc: set = set()
    seen_nfkc: set = set()
    site_rows: List[Dict[str, Any]] = []
    reason_union: set = set()

    for idx, item in enumerate(items):
        row = _verify_single_qc_item(item, idx)
        sid = row["site_id"]
        nfc_key = unicodedata.normalize("NFC", sid)
        nfkc_key = unicodedata.normalize("NFKC", sid)
        if nfc_key in seen_nfc or nfkc_key in seen_nfkc:
            raise CrownImplantRatioStepError("qc_results: DUPLICATE_SITE_ID")
        seen_nfc.add(nfc_key)
        seen_nfkc.add(nfkc_key)
        reason_union.update(row["failure_reasons"])
        site_rows.append(row)

    # Canonical NFKC site_id ordering guarantees strict permutation invariance.
    site_rows.sort(key=lambda r: (unicodedata.normalize("NFKC", r["site_id"]), r["site_id"]))

    n_sites = len(site_rows)
    passed_count = sum(1 for r in site_rows if r["passed"])
    failed_count = n_sites - passed_count
    overall_passed = failed_count == 0
    overall_status = "PASS" if overall_passed else "FAIL"
    overall_reasons = [code for code in _FAILURE_REASON_ORDER if code in reason_union]

    summary_metrics: Dict[str, float] = {
        "max_anatomical_crown_height_mm": _clean_zero(
            max(r["metrics"]["anatomical_crown_height_mm"] for r in site_rows)
        ),
        "max_clinical_crown_height_mm": _clean_zero(
            max(r["metrics"]["clinical_crown_height_mm"] for r in site_rows)
        ),
        "min_engaged_intraosseous_length_mm": _clean_zero(
            min(r["metrics"]["engaged_intraosseous_length_mm"] for r in site_rows)
        ),
        "max_anatomical_ci_ratio": _clean_zero(max(r["metrics"]["anatomical_ci_ratio"] for r in site_rows)),
        "max_clinical_ci_ratio": _clean_zero(max(r["metrics"]["clinical_ci_ratio"] for r in site_rows)),
        "max_occlusal_eccentricity_mm": _clean_zero(
            max(r["metrics"]["occlusal_eccentricity_mm"] for r in site_rows)
        ),
        "max_eccentricity_to_diameter_ratio": _clean_zero(
            max(r["metrics"]["eccentricity_to_diameter_ratio"] for r in site_rows)
        ),
        "max_off_axis_load_angle_deg": _clean_zero(
            max(r["metrics"]["off_axis_load_angle_deg"] for r in site_rows)
        ),
        "max_normalized_bending_lever_index": _clean_zero(
            max(r["metrics"]["normalized_bending_lever_index"] for r in site_rows)
        ),
    }

    payload: Dict[str, Any] = {
        "diagnostics_kind": "crown_implant_ratio_and_off_axis_biomechanics_qc",
        "case_tag": clean_case_tag,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": overall_status,
        "passed": overall_passed,
        "failure_reasons": overall_reasons,
        "n_sites": n_sites,
        "passed_site_count": passed_count,
        "failed_site_count": failed_count,
        "summary_metrics": summary_metrics,
        "per_site": site_rows,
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
    except _PhiF06GuardError as exc:
        raise CrownImplantRatioStepError(str(exc)) from None

    try:
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise CrownImplantRatioStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload


# ---------------------------------------------------------------------------
# Wave 24 (#197): Hardened zero-echo preset loader, Step 6 adapter & formatter
# ---------------------------------------------------------------------------

DEFAULT_CROWN_IMPLANT_RATIO_QC_PRESET: Path = (
    Path(__file__).resolve().parents[4] / "config" / "presets" / "crown_implant_ratio_qc_ivn.json"
)
_MAX_PRESET_BYTES: int = 65536
_MAX_DISCLAIMER_CHARS: int = 1024
_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula", "ivn_estimated"})
_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "crestal_bone_loss_mm",
        "occlusal_load_direction",
    }
)
_ALLOWED_OCCLUSAL_LOAD_DIRECTIONS: FrozenSet[str] = frozenset({"implant_axis"})
_VALID_PERMANENT_FDI: FrozenSet[int] = frozenset(
    list(range(11, 19))
    + list(range(21, 29))
    + list(range(31, 39))
    + list(range(41, 49))
)
_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_MIN_DIRECTION_NORM: float = 1e-12

_UNKNOWN_CI_QC_STATUS: str = (
    "QC tỷ lệ mão-implant (C-I): UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)


@dataclass(frozen=True)
class CrownImplantRatioQCPreset:
    """Validated chairside preset for Step 6 Crown-to-Implant (C-I) ratio & lever-arm QC."""

    schema_version: int
    preset_id: str
    preset_source: str
    thresholds: CrownImplantRatioThresholds
    assumed_crestal_bone_loss_mm: float
    assumed_occlusal_load_direction: str
    disclaimer_vi: str
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True


def _is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _reject_non_finite_preset_constant(_token: str) -> Any:
    raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: NON_FINITE_JSON_CONSTANT")


def _reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    max_value: float,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: NUMERIC_OVERFLOW") from None
    if not math.isfinite(fv):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and math.copysign(1.0, fv) < 0.0:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_value:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _clean_zero(fv)


def _validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _MAX_DISCLAIMER_CHARS:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: DISCLAIMER_TOO_LONG")
    try:
        return _validate_clean_identifier(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PhiF06GuardError:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _is_macos_root_alias(path: Path) -> bool:
    return sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _assert_not_symlink_or_junction(cur: Path) -> None:
    if _is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: SYMLINK_PATH_REJECTED")
        lst = os.lstat(cur)
    except CrownImplantRatioStepError:
        raise
    except OSError:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: UNREADABLE_PRESET_FILE") from None
    if stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: SYMLINK_PATH_REJECTED")


def _assert_no_symlink_chain(path: Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[Path] = None
        for part in path.parts:
            cur = Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _assert_not_symlink_or_junction(cur)
        try:
            anchored = Path.cwd() / path
        except OSError:
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        # Start at anchor + parts[1]; never lstat the anchor itself (drive root / UNC root).
        cur_abs = Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _assert_not_symlink_or_junction(cur_abs)


def _read_regular_preset_text(path: Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _assert_no_symlink_chain(path)
    try:
        lst = os.lstat(path)
    except OSError:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not stat.S_ISREG(lst.st_mode)
    ):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _MAX_PRESET_BYTES:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = os.lstat(resolved)
    except OSError:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not stat.S_ISREG(rst.st_mode)
    ):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _MAX_PRESET_BYTES:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_size > _MAX_PRESET_BYTES:
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_PRESET_BYTES:
                raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except CrownImplantRatioStepError:
        raise
    except OSError:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_UTF8") from None


def load_crown_implant_ratio_qc_preset(
    preset_path: Optional[Union[Path, str, os.PathLike]] = None,
) -> CrownImplantRatioQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/crown_implant_ratio_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_CROWN_IMPLANT_RATIO_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: EMPTY_PRESET_PATH")
        path = Path(preset_path)
    elif isinstance(preset_path, os.PathLike):
        try:
            raw_fspath = os.fspath(preset_path)
        except (TypeError, ValueError):
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str or not raw_fspath or not raw_fspath.strip():
            raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: EMPTY_PRESET_PATH")
        path = Path(raw_fspath)
    else:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_PRESET_PATH")

    text = _read_regular_preset_text(path)
    try:
        raw = _JSON_LOADS(
            text,
            parse_constant=_reject_non_finite_preset_constant,
            object_pairs_hook=_reject_duplicate_preset_keys,
        )
    except CrownImplantRatioStepError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError, TypeError):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _PRESET_TOP_KEYS:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _is_valid_preset_token(preset_id):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_PRESET_ID")
    preset_id = _guard_id(preset_id, "preset_id")

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _ALLOWED_PRESET_SOURCES:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _PRESET_ASSUMPTIONS_KEYS:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_ASSUMPTIONS_SECTION")
    assumed_bone_loss = _preset_exact_float(
        assumptions["crestal_bone_loss_mm"],
        allow_zero=True,
        max_value=_MAX_IMPLANT_LENGTH_MM,
    )
    load_dir = assumptions["occlusal_load_direction"]
    if type(load_dir) is not str or load_dir not in _ALLOWED_OCCLUSAL_LOAD_DIRECTIONS:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_OCCLUSAL_LOAD_DIRECTION")

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THRESHOLDS_FIELDS:
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_PARAMETERS_SECTION")

    max_anat = _preset_exact_float(
        params["max_anatomical_ci_ratio"], allow_zero=False, max_value=_MAX_THR_RATIO
    )
    max_clin = _preset_exact_float(
        params["max_clinical_ci_ratio"], allow_zero=False, max_value=_MAX_THR_RATIO
    )
    max_ecc = _preset_exact_float(
        params["max_occlusal_eccentricity_mm"], allow_zero=True, max_value=_MAX_THR_MM
    )
    max_ed = _preset_exact_float(
        params["max_occlusal_eccentricity_to_diameter_ratio"], allow_zero=True, max_value=_MAX_THR_RATIO
    )
    max_ang = _preset_exact_float(
        params["max_off_axis_load_angle_deg"], allow_zero=True, max_value=_MAX_THR_ANGLE_DEG
    )
    max_lever = _preset_exact_float(
        params["max_normalized_bending_lever_index"], allow_zero=True, max_value=_MAX_THR_LEVER_INDEX
    )
    min_anch = _preset_exact_float(
        params["min_engaged_intraosseous_length_mm"], allow_zero=False, max_value=_MAX_IMPLANT_LENGTH_MM
    )

    if not (0.0 <= assumed_bone_loss < min_anch):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: BONE_LOSS_EXCEEDS_MIN_ANCHORAGE")

    try:
        thresholds = _CrownImplantRatioThresholds(
            max_anatomical_ci_ratio=max_anat,
            max_clinical_ci_ratio=max_clin,
            max_occlusal_eccentricity_mm=max_ecc,
            max_occlusal_eccentricity_to_diameter_ratio=max_ed,
            max_off_axis_load_angle_deg=max_ang,
            max_normalized_bending_lever_index=max_lever,
            min_engaged_intraosseous_length_mm=min_anch,
        )
    except (_CrownImplantRatioError, ValueError, TypeError):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc_preset: INVALID_THRESHOLDS") from None

    return CrownImplantRatioQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_crestal_bone_loss_mm=assumed_bone_loss,
        assumed_occlusal_load_direction=load_dir,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _coerce_adapter_float(value: object, label: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise CrownImplantRatioStepError(f"{label}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise CrownImplantRatioStepError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise CrownImplantRatioStepError(f"{label}: INVALID_NUMERIC_VALUE") from None
    if not math.isfinite(fv):
        raise CrownImplantRatioStepError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _coerce_adapter_vec3(
    value: object,
    label: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce a duck-typed 3-vector (tuple, list, or 1D non-bool ndarray) into plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif callable(getattr(value, "tolist", None)) and getattr(value, "ndim", None) == 1:
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        if shape != (3,) or str(dtype) == "bool":
            raise CrownImplantRatioStepError(f"{label}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise CrownImplantRatioStepError(f"{label}: INVALID_VEC3")
    else:
        raise CrownImplantRatioStepError(f"{label}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise CrownImplantRatioStepError(f"{label}: INVALID_VEC3")
    out = (
        _coerce_adapter_float(raw_seq[0], f"{label}[0]"),
        _coerce_adapter_float(raw_seq[1], f"{label}[1]"),
        _coerce_adapter_float(raw_seq[2], f"{label}[2]"),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise CrownImplantRatioStepError(f"{label}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _normalize_adapter_dir(vec: Tuple[float, float, float], label: str) -> Tuple[float, float, float]:
    raw_norm = math.hypot(vec[0], vec[1], vec[2])
    if not math.isfinite(raw_norm) or raw_norm <= _MIN_DIRECTION_NORM:
        raise CrownImplantRatioStepError(f"{label}: ZERO_OR_NONFINITE_DIRECTION")
    return _safe_unit3(vec, label)


def evaluate_draft_crown_implant_ratio_qc(
    pose: Any,
    crown_result: Any,
    *,
    site_fdi: int,
    fdi_confirmed: bool = True,
    preset_path: Optional[Union[Path, str, os.PathLike]] = None,
    occlusal_force_dir_lps: Optional[Sequence[float]] = None,
    case_tag: str = "step6_ci_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate C-I ratio & off-axis biomechanics QC for a Step 6 draft crown.

    - Duck-types ``pose`` (reading ``platform_lps``, ``axis_lps``, ``diameter_mm``,
      ``length_mm``), normalizing ``axis_lps`` (platform -> apex) and flipping sign
      to ``axis_apical_to_coronal_lps = -axis_unit``.
    - Uses compressive axial biting load ``+axis_unit`` when ``occlusal_force_dir_lps``
      is ``None`` (yielding ``off_axis_load_angle_deg == 0.0``).
    - Reads ``crestal_bone_loss_mm`` exclusively from the validated preset
      ``assumptions`` block.
    - Never mutates ``review_graph`` and fails closed with zero-echo errors.
    """
    if type(site_fdi) is not int or site_fdi not in _VALID_PERMANENT_FDI:
        raise CrownImplantRatioStepError("site_fdi: INVALID_PERMANENT_FDI")
    if type(fdi_confirmed) is not bool:
        raise CrownImplantRatioStepError("fdi_confirmed: INVALID_BOOL_FIELD")
    if pose is None:
        raise CrownImplantRatioStepError("pose: MISSING_POSE")
    if crown_result is None:
        raise CrownImplantRatioStepError("crown_result: MISSING_CROWN_RESULT")

    preset = load_crown_implant_ratio_qc_preset(preset_path)

    plat = _coerce_adapter_vec3(getattr(pose, "platform_lps", None), "pose.platform_lps", max_abs=_MAX_COORD_MM)
    axis_raw = _coerce_adapter_vec3(getattr(pose, "axis_lps", None), "pose.axis_lps", max_abs=None)
    axis_unit = _normalize_adapter_dir(axis_raw, "pose.axis_lps")

    diameter_mm = _coerce_adapter_float(getattr(pose, "diameter_mm", None), "pose.diameter_mm")
    if not (0.0 < diameter_mm <= 2.0 * _MAX_IMPLANT_RADIUS_MM):
        raise CrownImplantRatioStepError("pose.diameter_mm: OUT_OF_RANGE")
    implant_radius_mm = _clean_zero(0.5 * diameter_mm)

    implant_length_mm = _coerce_adapter_float(getattr(pose, "length_mm", None), "pose.length_mm")
    if not (0.0 < implant_length_mm <= _MAX_IMPLANT_LENGTH_MM):
        raise CrownImplantRatioStepError("pose.length_mm: OUT_OF_RANGE")

    bone_loss = preset.assumed_crestal_bone_loss_mm
    if not (0.0 <= bone_loss < implant_length_mm):
        raise CrownImplantRatioStepError("assumptions.crestal_bone_loss_mm: EXCEEDS_IMPLANT_LENGTH")

    if getattr(crown_result, "frame", None) != "CBCT_LPS":
        raise CrownImplantRatioStepError("crown_result.frame: MUST_BE_CBCT_LPS")
    occ = getattr(crown_result, "occlusal_contact", None)
    if occ is None or getattr(occ, "frame", None) != "CBCT_LPS":
        raise CrownImplantRatioStepError("crown_result.occlusal_contact: INVALID_OR_NON_LPS")
    contact_pt = _coerce_adapter_vec3(
        getattr(occ, "closest_crown_point_lps", None),
        "crown_result.occlusal_contact.closest_crown_point_lps",
        max_abs=_MAX_COORD_MM,
    )
    crown_vertices = getattr(crown_result, "crown_vertices", None)
    if crown_vertices is None:
        raise CrownImplantRatioStepError("crown_result.crown_vertices: MISSING_VERTICES")

    # EditPose.axis_lps points platform -> apex; spec requires apical -> coronal.
    u_axis_coronal = (
        _clean_zero(-axis_unit[0]),
        _clean_zero(-axis_unit[1]),
        _clean_zero(-axis_unit[2]),
    )
    if occlusal_force_dir_lps is None:
        force_dir = axis_unit
        assumed_axial_load = True
    else:
        force_raw = _coerce_adapter_vec3(occlusal_force_dir_lps, "occlusal_force_dir_lps", max_abs=None)
        force_dir = _normalize_adapter_dir(force_raw, "occlusal_force_dir_lps")
        assumed_axial_load = False

    site_id = f"FDI-{site_fdi}"
    case_id = f"STEP6-FDI-{site_fdi}"
    try:
        spec = _CrownImplantBiomechSpec(
            site_id=site_id,
            platform_center_lps=plat,
            axis_apical_to_coronal_lps=u_axis_coronal,
            implant_length_mm=implant_length_mm,
            implant_radius_mm=implant_radius_mm,
            occlusal_contact_point_lps=contact_pt,
            occlusal_force_dir_lps=force_dir,
            crestal_bone_loss_mm=bone_loss,
            crown_vertices_lps=crown_vertices,
        )
        qc = _evaluate_crown_implant_ratio_qc(spec, thresholds=preset.thresholds, case_id=case_id)
    except (_CrownImplantRatioError, ValueError, TypeError):
        raise CrownImplantRatioStepError("crown_implant_ratio_qc: EVALUATION_FAILED") from None

    diag = crown_implant_ratio_diagnostics(qc, case_tag=case_tag, review_graph=review_graph)
    return {
        "qc": qc,
        "diagnostics": diag,
        "site_fdi": site_fdi,
        "fdi_confirmed": fdi_confirmed,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "assumed_crestal_bone_loss_mm": bone_loss,
        "assumed_occlusal_load_direction": preset.assumed_occlusal_load_direction,
        "assumed_bone_loss": True,
        "assumed_axial_load": assumed_axial_load,
        "illustrative_occlusal_contact": True,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_crown_implant_ratio_qc_status(
    bundle: Optional[Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for Step 6 C-I ratio QC.

    Uses hyphenated ``C-I`` and ``mão-implant`` (zero forward slashes) and explicitly
    discloses unmeasured bone loss, axial load assumption, illustrative opposing mesh,
    omitted abutment/soft-tissue height, and unconfirmed FDI when applicable.
    Fails closed to a static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` line on any error.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, Mapping):
        return _UNKNOWN_CI_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    bone_loss = bundle.get("assumed_crestal_bone_loss_mm")
    assumed_axial_load = bundle.get("assumed_axial_load")
    fdi_confirmed = bundle.get("fdi_confirmed")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _ALLOWED_PRESET_SOURCES
        or type(bone_loss) is not float
        or not math.isfinite(bone_loss)
        or bone_loss < 0.0
        or type(assumed_axial_load) is not bool
        or type(fdi_confirmed) is not bool
    ):
        return _UNKNOWN_CI_QC_STATUS

    try:
        _validate_preset_disclaimer(disclaimer_vi)
    except CrownImplantRatioStepError:
        return _UNKNOWN_CI_QC_STATUS

    status = diag.get("status")
    if type(status) is not str or status not in ("PASS", "FAIL"):
        return _UNKNOWN_CI_QC_STATUS

    reasons = diag.get("failure_reasons")
    if not isinstance(reasons, (list, tuple)) or any(
        type(r) is not str or r not in _FAILURE_REASON_SET for r in reasons
    ):
        return _UNKNOWN_CI_QC_STATUS

    summary = diag.get("summary_metrics")
    if type(summary) is not dict:
        return _UNKNOWN_CI_QC_STATUS

    anat_ci = summary.get("max_anatomical_ci_ratio")
    clin_ci = summary.get("max_clinical_ci_ratio")
    r_ecc = summary.get("max_occlusal_eccentricity_mm")
    m_norm = summary.get("max_normalized_bending_lever_index")
    l_clin = summary.get("min_engaged_intraosseous_length_mm")
    alpha_deg = summary.get("max_off_axis_load_angle_deg")
    for val in (anat_ci, clin_ci, r_ecc, m_norm, l_clin, alpha_deg):
        if type(val) is not float or not math.isfinite(val):
            return _UNKNOWN_CI_QC_STATUS

    fdi_suffix = "" if fdi_confirmed else " · FDI chưa xác nhận"
    line1 = (
        f"QC tỷ lệ mão-implant (C-I): {status} · ESTIMATED · draft_ai · "
        f"nguồn {preset_source} · cần bác sĩ xác nhận{fdi_suffix}"
    )
    reasons_suffix = f" · Lý do: {', '.join(reasons)}" if reasons else ""
    line2 = (
        f"C-I giải phẫu: {anat_ci:.2f} · C-I lâm sàng: {clin_ci:.2f} · "
        f"Lệch tâm nhai: {r_ecc:.2f} mm · Chỉ số đòn bẩy: {m_norm:.2f} · "
        f"Neo xương: {l_clin:.2f} mm{reasons_suffix}"
    )
    load_phrase = (
        f"lực nhai dọc trục ({alpha_deg:.1f} độ)"
        if assumed_axial_load
        else f"lực nhai lệch trục ({alpha_deg:.1f} độ)"
    )
    line3 = (
        f"Giả định chưa đo: tiêu xương mào {bone_loss:.1f} mm (ngang platform), "
        f"{load_phrase} trên mặt đối khớp minh họa, chưa tính chiều cao trụ phục hình (abutment) "
        "và mô mềm — cần bác sĩ xác nhận."
    )
    return "\n".join((line1, line2, line3))
