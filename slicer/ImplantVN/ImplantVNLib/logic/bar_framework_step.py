"""V2-159: Chairside Slicer logic wrapper for All-on-X Implant-Supported Milled Bar /
Hybrid Framework Flexural Stiffness, Sheffield Passive-Fit Gap & Coping Wall QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Security & governance invariants:
- Strictly read-only: NEVER mutates ``ReviewGraph`` (no transitions, versions, or log entries)
  and rejects spoofed ``EvilStr`` keys inside ``ReviewGraph.__dict__`` / ``artifacts``.
- Monkeypatch-proof: captures private class/guard/stdlib bindings at import time and
  independently recomputes EVERY Euler-Bernoulli beam metric, coping wall, Sheffield gap,
  NFC/NFD/NFKC identifier uniqueness, and canonical failure code directly from persisted
  specs without trusting ``.validate()``, ``json.dumps``, or ``ivn.phi_f06_guard`` monkeypatches.
- Accepts either a single :class:`ivn.bar_framework_qc.BarFrameworkQC` or a non-empty
  sequence of :class:`ivn.bar_framework_qc.BarFrameworkQC` objects (e.g., dual-arch bars).
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
import unicodedata as _unicodedata_mod
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from ivn.bar_framework_qc import (
    BAR_FRAMEWORK_ALLOWED_FAILURE_REASONS as _ALLOWED_REASONS,
    BAR_FRAMEWORK_ALLOWED_SHAPES as _ALLOWED_SHAPES,
    BAR_FRAMEWORK_ALLOWED_STATUSES as _ALLOWED_STATUSES,
    BAR_FRAMEWORK_FAILURE_REASON_ORDER as _REASON_ORDER,
    BarCopingCheck as _COPING_CHK_CLS,
    BarCopingNodeSpec as _COPING_SPEC_CLS,
    BarFrameworkQC as _QC_CLS,
    BarFrameworkQCError as _QC_ERROR_CLS,
    BarFrameworkThresholds as _THR_CLS,
    BarMaterialSpec as _MAT_CLS,
    BarSegmentMechanics as _SEG_MECH_CLS,
    BarSpanSegmentSpec as _SEG_SPEC_CLS,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import Artifact as _ARTIFACT_CLS, ReviewGraph as _REVIEW_GRAPH_CLS

__all__ = [
    "BarFrameworkStepError",
    "bar_framework_diagnostics",
]

# Private module-load bindings for full monkeypatch resilience.
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_PI = _math_mod.pi
_NORMALIZE = _unicodedata_mod.normalize

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons

_MAT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_MAT_CLS))
_COPING_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_COPING_SPEC_CLS))
_SEG_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_SEG_SPEC_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_COPING_CHK_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_COPING_CHK_CLS))
_SEG_MECH_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_SEG_MECH_CLS))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))

_MAX_FRAMEWORKS: int = 32
_MAX_COPINGS: int = 256
_MAX_SEGMENTS: int = 256
_MAX_COORD_MM: float = 1e9
_MAX_METRIC_MAG: float = 1e12
_MIN_SPAN_LEN_MM: float = 1e-6
_UNIT_NORM_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9
_METRIC_MATCH_REL_TOL: float = 1e-9


class BarFrameworkStepError(ValueError):
    """Fail-closed error raised by the chairside milled bar framework QC wrapper."""


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _canonical_dup_key(text: str) -> str:
    return _NORMALIZE("NFKC", _NORMALIZE("NFC", text)).casefold()


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_METRIC_MAG,
) -> float:
    if type(value) is not float:
        raise BarFrameworkStepError(f"{name}: expected exact plain float")
    if not _ISFINITE(value) or abs(value) > max_abs:
        raise BarFrameworkStepError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise BarFrameworkStepError(f"{name}: float out of valid domain")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_value: int = 0, max_value: int = _MAX_SEGMENTS) -> int:
    if type(value) is not int:
        raise BarFrameworkStepError(f"{name}: expected exact plain int")
    if value < min_value or value > max_value:
        raise BarFrameworkStepError(f"{name}: integer out of valid range")
    return value


def _exact_vec3(value: Any, name: str, *, max_abs: float = _MAX_COORD_MM) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise BarFrameworkStepError(f"{name}: expected 3-tuple of exact plain floats")
    return (
        _exact_float(value[0], f"{name}[0]", allow_negative=True, allow_zero=True, max_abs=max_abs),
        _exact_float(value[1], f"{name}[1]", allow_negative=True, allow_zero=True, max_abs=max_abs),
        _exact_float(value[2], f"{name}[2]", allow_negative=True, allow_zero=True, max_abs=max_abs),
    )


def _scaled_norm3(x: float, y: float, z: float) -> float:
    m = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(m) or m == 0.0:
        return 0.0
    sn = _HYPOT(x / m, y / m, z / m)
    prod = m * sn
    return prod if _ISFINITE(prod) else _math_mod.inf


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Strictly read-only verification of optional ``ReviewGraph`` without mutating state."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise BarFrameworkStepError("review_graph: expected exact ReviewGraph instance or None")
    try:
        rg_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise BarFrameworkStepError("review_graph: malformed ReviewGraph state") from None
    if type(rg_dict) is not dict or not all(type(k) is str for k in rg_dict.keys()):
        raise BarFrameworkStepError("review_graph: invalid ReviewGraph __dict__")
    if "a" not in rg_dict or "log" not in rg_dict:
        raise BarFrameworkStepError("review_graph: missing required attributes")
    artifacts = rg_dict["a"]
    log_entries = rg_dict["log"]
    if type(artifacts) is not dict or type(log_entries) is not list:
        raise BarFrameworkStepError("review_graph: malformed ReviewGraph containers")
    for k_art, art_obj in artifacts.items():
        if type(k_art) is not str or type(art_obj) is not _ARTIFACT_CLS:
            raise BarFrameworkStepError("review_graph: invalid Artifact entry")
        try:
            art_dict = object.__getattribute__(art_obj, "__dict__")
        except AttributeError:
            raise BarFrameworkStepError("review_graph: malformed Artifact state") from None
        if type(art_dict) is not dict or not all(type(ak) is str for ak in art_dict.keys()):
            raise BarFrameworkStepError("review_graph: invalid Artifact __dict__")
    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": int(len(log_entries)),
    }


def _verify_single_framework(qc_obj: Any, label: str) -> Dict[str, Any]:
    """Independently verify one BarFrameworkQC directly from persisted specs & raw __dict__."""
    try:
        raw_qc = _VALIDATE_STRICT_DC(qc_obj, _QC_FIELDS, label=label, expected_type=_QC_CLS)
    except PhiF06GuardError as exc:
        raise BarFrameworkStepError(str(exc)) from None

    # Defense-in-depth class-level validate(), followed by complete independent recomputation below.
    try:
        _QC_CLS.validate(qc_obj)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise BarFrameworkStepError(f"{label}: failed class-level validation") from None

    try:
        clean_case_id = _VALIDATE_CLEAN_ID(raw_qc["case_id"], field_name=f"{label}.case_id")
        reasons = _VALIDATE_CLOSED_REASONS(raw_qc["failure_reasons"], _ALLOWED_REASONS, field_name=f"{label}.failure_reasons")
    except PhiF06GuardError as exc:
        raise BarFrameworkStepError(str(exc)) from None

    # Validate material independently.
    mat_obj = raw_qc["material"]
    try:
        raw_mat = _VALIDATE_STRICT_DC(mat_obj, _MAT_FIELDS, label=f"{label}.material", expected_type=_MAT_CLS)
        mat_code = _VALIDATE_CLEAN_ID(raw_mat["material_code"], field_name=f"{label}.material.material_code")
    except PhiF06GuardError as exc:
        raise BarFrameworkStepError(str(exc)) from None
    e_gpa = _exact_float(raw_mat["elastic_modulus_gpa"], f"{label}.material.elastic_modulus_gpa", allow_zero=False, max_abs=1e6)
    y_mpa = _exact_float(raw_mat["yield_strength_mpa"], f"{label}.material.yield_strength_mpa", allow_zero=False, max_abs=1e6)
    shape = raw_mat["cross_section_shape"]
    if type(shape) is not str or shape not in _ALLOWED_SHAPES:
        raise BarFrameworkStepError(f"{label}.material.cross_section_shape: invalid shape")

    # Validate thresholds independently.
    thr_obj = raw_qc["thresholds"]
    try:
        raw_thr = _VALIDATE_STRICT_DC(thr_obj, _THR_FIELDS, label=f"{label}.thresholds", expected_type=_THR_CLS)
    except PhiF06GuardError as exc:
        raise BarFrameworkStepError(str(exc)) from None
    thr_a = _exact_float(raw_thr["min_cross_section_area_mm2"], f"{label}.thresholds.min_cross_section_area_mm2", allow_zero=False)
    thr_z = _exact_float(raw_thr["min_section_modulus_mm3"], f"{label}.thresholds.min_section_modulus_mm3", allow_zero=False)
    thr_si = _exact_float(raw_thr["max_inter_implant_span_mm"], f"{label}.thresholds.max_inter_implant_span_mm", allow_zero=False)
    thr_sc = _exact_float(raw_thr["max_cantilever_span_mm"], f"{label}.thresholds.max_cantilever_span_mm", allow_zero=True)
    thr_sr = _exact_float(
        raw_thr["max_cantilever_bending_stress_ratio"],
        f"{label}.thresholds.max_cantilever_bending_stress_ratio",
        allow_zero=False,
        max_abs=1e6,
    )
    thr_sg = _exact_float(raw_thr["max_sheffield_passive_gap_um"], f"{label}.thresholds.max_sheffield_passive_gap_um", allow_zero=True)
    thr_cw = _exact_float(raw_thr["min_coping_collar_wall_mm"], f"{label}.thresholds.min_coping_collar_wall_mm", allow_zero=True)
    thr_td = _exact_float(raw_thr["max_tip_deflection_um"], f"{label}.thresholds.max_tip_deflection_um", allow_zero=False)

    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise BarFrameworkStepError(f"{label}.evidence_tier: must be 'ESTIMATED'")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise BarFrameworkStepError(f"{label}.review_mode: must be 'draft_ai'")
    if type(raw_qc["requires_doctor_confirmation"]) is not bool or raw_qc["requires_doctor_confirmation"] is not True:
        raise BarFrameworkStepError(f"{label}.requires_doctor_confirmation: must be True")
    if type(raw_qc["phi_free"]) is not bool or raw_qc["phi_free"] is not True:
        raise BarFrameworkStepError(f"{label}.phi_free: must be True")

    n_cop = _exact_int(raw_qc["n_copings"], f"{label}.n_copings", min_value=1, max_value=_MAX_COPINGS)
    n_seg = _exact_int(raw_qc["n_segments"], f"{label}.n_segments", min_value=1, max_value=_MAX_SEGMENTS)
    n_int = _exact_int(raw_qc["n_inter_implant_segments"], f"{label}.n_inter_implant_segments", min_value=0, max_value=n_seg)
    n_can = _exact_int(raw_qc["n_cantilever_segments"], f"{label}.n_cantilever_segments", min_value=0, max_value=n_seg)
    if n_int + n_can != n_seg:
        raise BarFrameworkStepError(f"{label}: segment counts inconsistent")

    cop_items = raw_qc["coping_results"]
    seg_items = raw_qc["segment_results"]
    if type(cop_items) is not tuple or len(cop_items) != n_cop:
        raise BarFrameworkStepError(f"{label}.coping_results: expected tuple of length n_copings")
    if type(seg_items) is not tuple or len(seg_items) != n_seg:
        raise BarFrameworkStepError(f"{label}.segment_results: expected tuple of length n_segments")

    # Independent per-coping recomputation.
    seen_sites: set[str] = set()
    site_ids: List[str] = []
    walls: List[float] = []
    gaps: List[float] = []
    copings_payload: List[Dict[str, Any]] = []
    for idx, c_obj in enumerate(cop_items):
        clbl = f"{label}.coping_results[{idx}]"
        try:
            raw_c = _VALIDATE_STRICT_DC(c_obj, _COPING_CHK_FIELDS, label=clbl, expected_type=_COPING_CHK_CLS)
            raw_cspec = _VALIDATE_STRICT_DC(raw_c["spec"], _COPING_SPEC_FIELDS, label=f"{clbl}.spec", expected_type=_COPING_SPEC_CLS)
            sid = _VALIDATE_CLEAN_ID(raw_c["site_id"], field_name=f"{clbl}.site_id")
            spec_sid = _VALIDATE_CLEAN_ID(raw_cspec["site_id"], field_name=f"{clbl}.spec.site_id")
        except PhiF06GuardError as exc:
            raise BarFrameworkStepError(str(exc)) from None
        if sid != spec_sid:
            raise BarFrameworkStepError(f"{clbl}.site_id: inconsistent with spec")
        dk = _canonical_dup_key(sid)
        if dk in seen_sites:
            raise BarFrameworkStepError(f"{label}: duplicate site_id detected (NFC/NFD/NFKC)")
        seen_sites.add(dk)
        site_ids.append(sid)

        _exact_vec3(raw_cspec["platform_lps"], f"{clbl}.spec.platform_lps")
        ax = _exact_vec3(raw_cspec["axis_lps"], f"{clbl}.spec.axis_lps", max_abs=2.0)
        if abs(_scaled_norm3(*ax) - 1.0) > _UNIT_NORM_TOL:
            raise BarFrameworkStepError(f"{clbl}.spec.axis_lps: not unit length")
        r_out = _exact_float(raw_cspec["coping_outer_radius_mm"], f"{clbl}.spec.coping_outer_radius_mm", allow_zero=False, max_abs=50.0)
        r_sc = _exact_float(raw_cspec["screw_channel_radius_mm"], f"{clbl}.spec.screw_channel_radius_mm", allow_zero=True, max_abs=50.0)
        if r_sc >= r_out:
            raise BarFrameworkStepError(f"{clbl}.spec: screw_channel_radius_mm >= coping_outer_radius_mm")
        exp_gap = _exact_float(raw_cspec["sheffield_passive_gap_um"], f"{clbl}.spec.sheffield_passive_gap_um", allow_zero=True, max_abs=1e6)
        exp_wall = r_out - r_sc
        got_wall = _exact_float(raw_c["collar_wall_thickness_mm"], f"{clbl}.collar_wall_thickness_mm", allow_zero=False)
        got_gap = _exact_float(raw_c["sheffield_passive_gap_um"], f"{clbl}.sheffield_passive_gap_um", allow_zero=True)
        if abs(got_wall - exp_wall) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_wall)):
            raise BarFrameworkStepError(f"{clbl}.collar_wall_thickness_mm: tampered or inconsistent")
        if abs(got_gap - exp_gap) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_gap)):
            raise BarFrameworkStepError(f"{clbl}.sheffield_passive_gap_um: tampered or inconsistent")
        walls.append(exp_wall)
        gaps.append(exp_gap)
        copings_payload.append(
            {
                "site_id": sid,
                "collar_wall_thickness_mm": exp_wall,
                "sheffield_passive_gap_um": exp_gap,
            }
        )

    if site_ids != sorted(site_ids):
        raise BarFrameworkStepError(f"{label}.coping_results: must be canonically sorted by site_id")

    # Independent per-segment Euler-Bernoulli recomputation.
    seen_segs: set[str] = set()
    seg_ids: List[str] = []
    areas: List[float] = []
    z_vals: List[float] = []
    inter_spans: List[float] = []
    cant_spans: List[float] = []
    slends: List[float] = []
    didxs: List[float] = []
    stresses: List[float] = []
    ratios: List[float] = []
    defls: List[float] = []
    segs_payload: List[Dict[str, Any]] = []
    e_mpa = e_gpa * 1000.0

    for idx, s_obj in enumerate(seg_items):
        slbl = f"{label}.segment_results[{idx}]"
        try:
            raw_s = _VALIDATE_STRICT_DC(s_obj, _SEG_MECH_FIELDS, label=slbl, expected_type=_SEG_MECH_CLS)
            raw_sspec = _VALIDATE_STRICT_DC(raw_s["spec"], _SEG_SPEC_FIELDS, label=f"{slbl}.spec", expected_type=_SEG_SPEC_CLS)
            seg_id = _VALIDATE_CLEAN_ID(raw_s["segment_id"], field_name=f"{slbl}.segment_id")
            spec_seg_id = _VALIDATE_CLEAN_ID(raw_sspec["segment_id"], field_name=f"{slbl}.spec.segment_id")
        except PhiF06GuardError as exc:
            raise BarFrameworkStepError(str(exc)) from None
        if seg_id != spec_seg_id:
            raise BarFrameworkStepError(f"{slbl}.segment_id: inconsistent with spec")
        dk = _canonical_dup_key(seg_id)
        if dk in seen_segs:
            raise BarFrameworkStepError(f"{label}: duplicate segment_id detected (NFC/NFD/NFKC)")
        seen_segs.add(dk)
        seg_ids.append(seg_id)

        p0 = _exact_vec3(raw_sspec["start_lps"], f"{slbl}.spec.start_lps")
        p1 = _exact_vec3(raw_sspec["end_lps"], f"{slbl}.spec.end_lps")
        span_len = _scaled_norm3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        if not _ISFINITE(span_len) or span_len < _MIN_SPAN_LEN_MM:
            raise BarFrameworkStepError(f"{slbl}.spec: degenerate span length")
        is_cant = raw_sspec["is_cantilever"]
        if type(is_cant) is not bool or type(raw_s["is_cantilever"]) is not bool or raw_s["is_cantilever"] != is_cant:
            raise BarFrameworkStepError(f"{slbl}.is_cantilever: invalid or inconsistent")
        b = _exact_float(raw_sspec["width_mm"], f"{slbl}.spec.width_mm", allow_zero=False, max_abs=100.0)
        h = _exact_float(raw_sspec["height_mm"], f"{slbl}.spec.height_mm", allow_zero=False, max_abs=100.0)
        load_n = _exact_float(raw_sspec["design_load_n"], f"{slbl}.spec.design_load_n", allow_zero=False, max_abs=1e6)

        if shape == "rectangular":
            area = b * h
            i_xx = (b * (h ** 3)) / 12.0
            z_xx = (b * (h ** 2)) / 6.0
        else:
            area = (_PI * b * h) / 4.0
            i_xx = (_PI * b * (h ** 3)) / 64.0
            z_xx = (_PI * b * (h ** 2)) / 32.0
        slend = span_len / h
        didx = (span_len ** 3) / (e_gpa * i_xx)
        if is_cant:
            moment = load_n * span_len
            delta_mm = (load_n * (span_len ** 3)) / (3.0 * e_mpa * i_xx)
            cant_spans.append(span_len)
        else:
            moment = (load_n * span_len) / 8.0
            delta_mm = (load_n * (span_len ** 3)) / (192.0 * e_mpa * i_xx)
            inter_spans.append(span_len)
        stress = moment / z_xx
        s_ratio = stress / y_mpa
        defl_um = delta_mm * 1000.0

        for fname, exp_v in (
            ("span_length_mm", span_len),
            ("slenderness_ratio", slend),
            ("cross_section_area_mm2", area),
            ("second_moment_mm4", i_xx),
            ("section_modulus_mm3", z_xx),
            ("deflection_index_mm_per_gpa", didx),
            ("max_bending_moment_n_mm", moment),
            ("max_bending_stress_mpa", stress),
            ("bending_stress_ratio", s_ratio),
            ("max_deflection_um", defl_um),
        ):
            got_v = _exact_float(raw_s[fname], f"{slbl}.{fname}", allow_zero=True)
            if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
                raise BarFrameworkStepError(f"{slbl}.{fname}: tampered or inconsistent with spec")

        areas.append(area)
        z_vals.append(z_xx)
        slends.append(slend)
        didxs.append(didx)
        stresses.append(stress)
        ratios.append(s_ratio)
        defls.append(defl_um)
        segs_payload.append(
            {
                "segment_id": seg_id,
                "is_cantilever": is_cant,
                "span_length_mm": span_len,
                "slenderness_ratio": slend,
                "cross_section_area_mm2": area,
                "second_moment_mm4": i_xx,
                "section_modulus_mm3": z_xx,
                "deflection_index_mm_per_gpa": didx,
                "max_bending_moment_n_mm": moment,
                "max_bending_stress_mpa": stress,
                "bending_stress_ratio": s_ratio,
                "max_deflection_um": defl_um,
            }
        )

    if seg_ids != sorted(seg_ids):
        raise BarFrameworkStepError(f"{label}.segment_results: must be canonically sorted by segment_id")
    if len(inter_spans) != n_int or len(cant_spans) != n_can:
        raise BarFrameworkStepError(f"{label}: segment counts inconsistent with segment_results")

    exp_min_area = min(areas)
    exp_min_z = min(z_vals)
    exp_max_int: Optional[float] = max(inter_spans) if inter_spans else None
    exp_max_can: Optional[float] = max(cant_spans) if cant_spans else None
    exp_max_slend = max(slends)
    exp_max_didx = max(didxs)
    exp_max_stress = max(stresses)
    exp_max_ratio = max(ratios)
    exp_max_defl = max(defls)
    exp_max_gap = max(gaps)
    exp_min_wall = min(walls)

    for fname, exp_v in (
        ("min_area_mm2", exp_min_area),
        ("min_section_modulus_mm3", exp_min_z),
        ("max_slenderness_ratio", exp_max_slend),
        ("max_deflection_index_mm_per_gpa", exp_max_didx),
        ("max_bending_stress_mpa", exp_max_stress),
        ("max_bending_stress_ratio", exp_max_ratio),
        ("max_tip_deflection_um", exp_max_defl),
        ("max_sheffield_gap_um", exp_max_gap),
        ("min_coping_wall_mm", exp_min_wall),
    ):
        got_v = _exact_float(raw_qc[fname], f"{label}.{fname}", allow_zero=True)
        if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
            raise BarFrameworkStepError(f"{label}.{fname}: tampered or inconsistent")

    for fname, exp_opt in (
        ("max_inter_implant_span_mm", exp_max_int),
        ("max_cantilever_span_mm", exp_max_can),
    ):
        got_opt = raw_qc[fname]
        if exp_opt is None:
            if got_opt is not None:
                raise BarFrameworkStepError(f"{label}.{fname}: must be None")
        else:
            got_f = _exact_float(got_opt, f"{label}.{fname}", allow_zero=False)
            if abs(got_f - exp_opt) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_opt)):
                raise BarFrameworkStepError(f"{label}.{fname}: tampered or inconsistent")

    exp_reasons_list: List[str] = []
    if exp_min_area < thr_a - _boundary_tol(thr_a):
        exp_reasons_list.append("CROSS_SECTION_AREA_TOO_SMALL")
    if exp_min_z < thr_z - _boundary_tol(thr_z):
        exp_reasons_list.append("SECTION_MODULUS_TOO_SMALL")
    if exp_max_int is not None and exp_max_int > thr_si + _boundary_tol(thr_si):
        exp_reasons_list.append("INTER_IMPLANT_SPAN_EXCEEDED")
    if exp_max_can is not None and exp_max_can > thr_sc + _boundary_tol(thr_sc):
        exp_reasons_list.append("CANTILEVER_SPAN_EXCEEDED")
    if exp_max_ratio > thr_sr + _boundary_tol(thr_sr):
        exp_reasons_list.append("BENDING_STRESS_SAFETY_VIOLATION")
    if exp_max_gap > thr_sg + _boundary_tol(thr_sg):
        exp_reasons_list.append("SHEFFIELD_PASSIVE_GAP_EXCEEDED")
    if exp_min_wall < thr_cw - _boundary_tol(thr_cw):
        exp_reasons_list.append("COPING_COLLAR_WALL_TOO_THIN")
    if exp_max_defl > thr_td + _boundary_tol(thr_td):
        exp_reasons_list.append("BEAM_DEFLECTION_EXCEEDED")

    exp_reasons = tuple(exp_reasons_list)
    exp_passed = len(exp_reasons) == 0
    exp_status = "PASS" if exp_passed else "FAIL"

    passed_v = raw_qc["passed"]
    status_v = raw_qc["status"]
    if type(passed_v) is not bool or type(status_v) is not str or status_v not in _ALLOWED_STATUSES:
        raise BarFrameworkStepError(f"{label}: invalid passed or status")
    if reasons != exp_reasons or status_v != exp_status or passed_v != exp_passed:
        raise BarFrameworkStepError(f"{label}: status, passed, or failure_reasons inconsistent with mechanics")

    return {
        "case_id": clean_case_id,
        "status": exp_status,
        "passed": exp_passed,
        "failure_reasons": list(exp_reasons),
        "material": {
            "material_code": mat_code,
            "elastic_modulus_gpa": e_gpa,
            "yield_strength_mpa": y_mpa,
            "cross_section_shape": shape,
        },
        "metrics": {
            "min_area_mm2": exp_min_area,
            "min_section_modulus_mm3": exp_min_z,
            "max_inter_implant_span_mm": exp_max_int,
            "max_cantilever_span_mm": exp_max_can,
            "max_slenderness_ratio": exp_max_slend,
            "max_deflection_index_mm_per_gpa": exp_max_didx,
            "max_bending_stress_mpa": exp_max_stress,
            "max_bending_stress_ratio": exp_max_ratio,
            "max_tip_deflection_um": exp_max_defl,
            "max_sheffield_gap_um": exp_max_gap,
            "min_coping_wall_mm": exp_min_wall,
        },
        "thresholds": {
            "min_cross_section_area_mm2": thr_a,
            "min_section_modulus_mm3": thr_z,
            "max_inter_implant_span_mm": thr_si,
            "max_cantilever_span_mm": thr_sc,
            "max_cantilever_bending_stress_ratio": thr_sr,
            "max_sheffield_passive_gap_um": thr_sg,
            "min_coping_collar_wall_mm": thr_cw,
            "max_tip_deflection_um": thr_td,
        },
        "copings": copings_payload,
        "segments": segs_payload,
    }


def bar_framework_diagnostics(
    qc_results: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free,
    ``allow_nan=False`` JSON summary for one or more :class:`ivn.bar_framework_qc.BarFrameworkQC`
    results.

    Always enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates
    ``review_graph``.
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(case_tag, field_name="case_tag")
    except PhiF06GuardError as exc:
        raise BarFrameworkStepError(str(exc)) from None

    rg_info = _inspect_review_graph_readonly(review_graph)

    qc_list: List[Any]
    if type(qc_results) is _QC_CLS:
        qc_list = [qc_results]
    else:
        if qc_results is None or isinstance(
            qc_results, (bool, str, bytes, bytearray, Mapping, set, frozenset)
        ) or not isinstance(qc_results, Iterable):
            raise BarFrameworkStepError("qc_results: expected BarFrameworkQC or non-empty sequence of BarFrameworkQC")
        qc_list = []
        for item in qc_results:
            if len(qc_list) >= _MAX_FRAMEWORKS:
                raise BarFrameworkStepError("qc_results: exceeds maximum framework count")
            qc_list.append(item)
        if not qc_list:
            raise BarFrameworkStepError("qc_results: sequence must be non-empty")

    verified_entries: List[Dict[str, Any]] = []
    seen_case_keys: set[str] = set()
    for idx, q_obj in enumerate(qc_list):
        entry = _verify_single_framework(q_obj, f"qc_results[{idx}]")
        dk = _canonical_dup_key(entry["case_id"])
        if dk in seen_case_keys:
            raise BarFrameworkStepError("qc_results: duplicate case_id detected (NFC/NFD/NFKC)")
        seen_case_keys.add(dk)
        verified_entries.append(entry)

    verified_entries.sort(key=lambda e: e["case_id"])

    all_reasons_set = {r for e in verified_entries for r in e["failure_reasons"]}
    combined_reasons = [r for r in _REASON_ORDER if r in all_reasons_set]
    overall_passed = all(e["passed"] for e in verified_entries)
    overall_status = "PASS" if overall_passed else "FAIL"

    int_vals = [e["metrics"]["max_inter_implant_span_mm"] for e in verified_entries if e["metrics"]["max_inter_implant_span_mm"] is not None]
    can_vals = [e["metrics"]["max_cantilever_span_mm"] for e in verified_entries if e["metrics"]["max_cantilever_span_mm"] is not None]

    payload: Dict[str, Any] = {
        "schema_version": "v2_159.bar_framework_qc.v1",
        "case_tag": clean_case_tag,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "status": overall_status,
        "passed": overall_passed,
        "failure_reasons": combined_reasons,
        "n_frameworks": len(verified_entries),
        "metrics": {
            "min_area_mm2": min(e["metrics"]["min_area_mm2"] for e in verified_entries),
            "min_section_modulus_mm3": min(e["metrics"]["min_section_modulus_mm3"] for e in verified_entries),
            "max_inter_implant_span_mm": max(int_vals) if int_vals else None,
            "max_cantilever_span_mm": max(can_vals) if can_vals else None,
            "max_bending_stress_mpa": max(e["metrics"]["max_bending_stress_mpa"] for e in verified_entries),
            "max_bending_stress_ratio": max(e["metrics"]["max_bending_stress_ratio"] for e in verified_entries),
            "max_tip_deflection_um": max(e["metrics"]["max_tip_deflection_um"] for e in verified_entries),
            "max_sheffield_gap_um": max(e["metrics"]["max_sheffield_gap_um"] for e in verified_entries),
            "min_coping_wall_mm": min(e["metrics"]["min_coping_wall_mm"] for e in verified_entries),
        },
        "frameworks": verified_entries,
        "review_graph": rg_info,
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(payload)
        _JSON_DUMPS(payload, allow_nan=False)
    except (PhiF06GuardError, ValueError, TypeError) as exc:
        raise BarFrameworkStepError(f"payload: serialization or PHI/F06 check failed ({type(exc).__name__})") from None

    return payload
