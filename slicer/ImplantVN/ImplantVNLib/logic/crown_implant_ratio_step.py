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

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union
import unicodedata

from ivn.crown_implant_ratio_qc import (
    CROWN_IMPLANT_RATIO_FAILURE_REASONS,
    CROWN_IMPLANT_RATIO_FAILURE_REASON_SET,
    CrownImplantBiomechSpec,
    CrownImplantRatioQC,
    CrownImplantRatioThresholds,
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
_CrownImplantRatioThresholds = CrownImplantRatioThresholds
_CrownImplantRatioQC = CrownImplantRatioQC
_ReviewGraph = ReviewGraph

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
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise CrownImplantRatioStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
