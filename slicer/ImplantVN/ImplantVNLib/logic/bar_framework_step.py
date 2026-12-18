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
import copyreg
from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
from sys import float_info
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
    _validate_bar_identifier as _VALIDATE_CLEAN_ID,
    _support_geometry as _SUPPORT_GEOMETRY,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    Artifact as _ORIG_ARTIFACT,
    ReviewGraph as _ORIG_REVIEW_GRAPH,
    _AuditLogList as _ORIG_AUDIT_LOG_LIST,
)

_ORIG_RG_LOG_PROP = _ORIG_REVIEW_GRAPH.__dict__.get("log")
_GRAPH_FIELDS = {
    "a": dict,
    "_events": list,
    "_log_entries": _ORIG_AUDIT_LOG_LIST,
    "_artifact_specs": dict,
    "_chain_bindings": dict,
    "_retired_decision_seals": set,
    "_version_bump_ns": dict,
    "_graph_nonce": str,
}
_ARTIFACT_FIELDS = frozenset(f.name for f in _dc_fields(_ORIG_ARTIFACT))


def _storage_layout(cls):
    # deepcopy otherwise adds __slotnames__ lazily, changing a valid namespace
    # after capture on both CPython 3.9 and 3.14. Prime its cache only at import.
    copyreg._slotnames(cls)
    # Py3.14 (PEP 649) lazily adds __annotate_func__/__annotations_cache__ to the class on first
    # get_type_hints (another step module does this at import). Prime it BEFORE pinning so import
    # order across modules/tests cannot change the pinned namespace.
    try:
        from typing import get_type_hints as _prime_type_hints
        _prime_type_hints(cls)
    except Exception:
        pass
    # Capture raw namespaces, including the absence of inherited methods.
    # PythonSlicer 3.9 has a native list.__getattribute__. Skip built-in bases.
    mro = type.__getattribute__(cls, "__mro__")
    entries = tuple(
        (base, dict(type.__getattribute__(base, "__dict__")))
        for base in mro if base is not object and base is not list
    )
    return cls, mro, entries


_REVIEW_LAYOUTS = tuple(
    _storage_layout(cls) for cls in (_ORIG_REVIEW_GRAPH, _ORIG_AUDIT_LOG_LIST, _ORIG_ARTIFACT)
)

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


def _check_review_layouts() -> None:
    for cls, expected, entries in _REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise BarFrameworkStepError("review_graph: INVALID_CLASS_LAYOUT")
        for base, originals in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (
                not all(type(k) is str for k in namespace)
                or namespace.keys() != originals.keys()
                or any(namespace[k] is not value for k, value in originals.items())
                or (cls is _ORIG_REVIEW_GRAPH and any(k in namespace for k in _GRAPH_FIELDS))
                or (cls is _ORIG_AUDIT_LOG_LIST and "_owner" in namespace)
            ):
                raise BarFrameworkStepError("review_graph: INVALID_CLASS_NAMESPACE")


def _plain_dict(value: Any) -> bool:
    # Checking key equality first could invoke a str subclass's __eq__.
    return type(value) is dict and all(type(k) is str for k in value)


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Strictly read-only verification of optional ``ReviewGraph`` without mutating state."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _ORIG_REVIEW_GRAPH or type(_ORIG_RG_LOG_PROP) is not property:
        raise BarFrameworkStepError("review_graph: INVALID_GRAPH_OR_LOG_DESCRIPTOR")
    _check_review_layouts()
    raw = object.__getattribute__(review_graph, "__dict__")
    if (
        not _plain_dict(raw) or raw.keys() != _GRAPH_FIELDS.keys()
        or any(type(raw[k]) is not cls for k, cls in _GRAPH_FIELDS.items())
    ):
        raise BarFrameworkStepError("review_graph: INVALID_FIELDS")

    artifacts = raw["a"]
    specs = raw["_artifact_specs"]
    if (
        not _plain_dict(artifacts) or not _plain_dict(specs)
        or not _plain_dict(raw["_version_bump_ns"])
        or not all(type(k) is str for k in raw["_retired_decision_seals"])
        or artifacts.keys() != specs.keys()
    ):
        raise BarFrameworkStepError("review_graph: INVALID_KEYS")
    for artifact in artifacts.values():
        if type(artifact) is not _ORIG_ARTIFACT:
            raise BarFrameworkStepError("review_graph: INVALID_ARTIFACT")
        state = object.__getattribute__(artifact, "__dict__")
        if not _plain_dict(state) or state.keys() != _ARTIFACT_FIELDS:
            raise BarFrameworkStepError("review_graph: INVALID_ARTIFACT")

    # A decision chain key is a tuple of (artifact ID, version) pairs.
    for chain, record in raw["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _plain_dict(record):
            raise BarFrameworkStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (
                type(pair) is not tuple or len(pair) != 2
                or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1
            ):
                raise BarFrameworkStepError("review_graph: INVALID_BINDING")

    log_entries = raw["_log_entries"]
    log_dict = object.__getattribute__(log_entries, "__dict__")
    if (
        not _plain_dict(log_dict) or set(log_dict.keys()) != {"_owner"}
        or log_dict["_owner"] is not review_graph
    ):
        raise BarFrameworkStepError("review_graph: INVALID_LOG_OWNER")
    events = raw["_events"]
    if list.__len__(log_entries) != list.__len__(events):
        raise BarFrameworkStepError("review_graph: INVALID_LOG_LENGTH")
    for records in (events, log_entries):
        if not all(_plain_dict(entry) for entry in list.__iter__(records)):
            raise BarFrameworkStepError("review_graph: INVALID_RECORD")
    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": list.__len__(log_entries),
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
    thr_ap_ratio = _exact_float(raw_thr["max_cantilever_to_ap_ratio"], f"{label}.thresholds.max_cantilever_to_ap_ratio")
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
    platforms: List[Tuple[float, float, float]] = []
    axes: List[Tuple[float, float, float]] = []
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

        platform = _exact_vec3(raw_cspec["platform_lps"], f"{clbl}.spec.platform_lps")
        if platform in platforms:
            raise BarFrameworkStepError(f"{clbl}: coincident coping platforms")
        platforms.append(platform)
        ax = _exact_vec3(raw_cspec["axis_lps"], f"{clbl}.spec.axis_lps", max_abs=2.0)
        axes.append(ax)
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

    # Rebuild the fixed-support graph directly from the validated raw coordinates.
    links = {p: set() for p in platforms}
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
        if p0 not in links or is_cant == (p1 in links):
            raise BarFrameworkStepError(f"{slbl}: unsupported or mislabeled span")
        if not is_cant:
            links[p0].add(p1)
            links[p1].add(p0)
        b = _exact_float(raw_sspec["width_mm"], f"{slbl}.spec.width_mm", allow_zero=False, max_abs=100.0)
        h = _exact_float(raw_sspec["height_mm"], f"{slbl}.spec.height_mm", allow_zero=False, max_abs=100.0)
        load_n = _exact_float(raw_sspec["design_load_n"], f"{slbl}.spec.design_load_n", allow_zero=False, max_abs=1e6)

        if load_n < float_info.min:
            raise BarFrameworkStepError(f"{slbl}: beam load underflow")
        if shape == "rectangular":
            area = b * h
            i_xx = (b * (h ** 3)) / 12.0
            z_xx = (b * (h ** 2)) / 6.0
        else:
            area = (_PI * b * h) / 4.0
            i_xx = (_PI * b * (h ** 3)) / 64.0
            z_xx = (_PI * b * (h ** 2)) / 32.0
        rigidity = e_gpa * i_xx
        divisor = (3.0 if is_cant else 192.0) * e_mpa * i_xx
        if not all(_ISFINITE(v) and v > 0.0 for v in (h, i_xx, z_xx, rigidity, divisor, y_mpa)):
            raise BarFrameworkStepError(f"{slbl}: invalid or underflowed beam denominator")
        slend = span_len / h
        didx = (span_len ** 3) / rigidity
        delta_mm = (load_n * (span_len ** 3)) / divisor
        if is_cant:
            moment = load_n * span_len
            cant_spans.append(span_len)
        else:
            moment = (load_n * span_len) / 8.0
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
            if not _ISFINITE(exp_v) or exp_v <= 0.0:
                raise BarFrameworkStepError(f"{slbl}.{fname}: invalid or underflowed mechanics metric")
            got_v = _exact_float(raw_s[fname], f"{slbl}.{fname}", allow_zero=False)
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

    reached = {platforms[0]}
    frontier = [platforms[0]]
    while frontier:
        for neighbor in links[frontier.pop()] - reached:
            reached.add(neighbor)
            frontier.append(neighbor)
    if len(reached) != n_cop:
        raise BarFrameworkStepError(f"{label}: disconnected coping supports")
    terminals = [i for i, point in enumerate(platforms) if len(links[point]) == 1]
    try:
        support_area, spread = _SUPPORT_GEOMETRY(platforms, axes, terminals)
    except _QC_ERROR_CLS:
        raise BarFrameworkStepError(f"{label}: invalid support geometry") from None

    exp_min_area = min(areas)
    exp_min_z = min(z_vals)
    exp_max_int: Optional[float] = max(inter_spans) if inter_spans else None
    exp_max_can: Optional[float] = max(cant_spans) if cant_spans else None
    exp_ap_ratio = exp_max_can / spread if exp_max_can is not None else None
    exp_max_slend = max(slends)
    exp_max_didx = max(didxs)
    exp_max_stress = max(stresses)
    exp_max_ratio = max(ratios)
    exp_max_defl = max(defls)
    exp_max_gap = max(gaps)
    exp_min_wall = min(walls)

    for fname, exp_v in (
        ("support_polygon_area_mm2", support_area),
        ("ap_spread_mm", spread),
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
        got_v = _exact_float(raw_qc[fname], f"{label}.{fname}", allow_zero=fname == "max_sheffield_gap_um")
        if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
            raise BarFrameworkStepError(f"{label}.{fname}: tampered or inconsistent")

    for fname, exp_opt in (
        ("max_inter_implant_span_mm", exp_max_int),
        ("max_cantilever_span_mm", exp_max_can),
        ("cantilever_to_ap_ratio", exp_ap_ratio),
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
    if exp_ap_ratio is not None and exp_ap_ratio > thr_ap_ratio + _boundary_tol(thr_ap_ratio):
        exp_reasons_list.append("CANTILEVER_RATIO_EXCEEDED")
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
            "support_polygon_area_mm2": support_area,
            "ap_spread_mm": spread,
            "cantilever_to_ap_ratio": exp_ap_ratio,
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
            "max_cantilever_to_ap_ratio": thr_ap_ratio,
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

    ap_ratios = [
        e["metrics"]["cantilever_to_ap_ratio"] for e in verified_entries
        if e["metrics"]["cantilever_to_ap_ratio"] is not None
    ]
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
            "cantilever_to_ap_ratio": max(ap_ratios) if ap_ratios else None,
            "ap_spread_mm": min(e["metrics"]["ap_spread_mm"] for e in verified_entries),
            "support_polygon_area_mm2": min(e["metrics"]["support_polygon_area_mm2"] for e in verified_entries),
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


# ---------------------------------------------------------------------------
# Wave 25 (#203): Hardened zero-echo preset loader, chairside adapter & formatter
# ---------------------------------------------------------------------------

from dataclasses import dataclass as _dataclass
import os as _os_mod
from pathlib import Path as _Path
import stat as _stat_mod
import sys as _sys_mod
from typing import Sequence as _Sequence, Union as _Union

from ivn.bar_framework_qc import evaluate_bar_framework_qc as _EVAL_BAR_QC
from ivn.phi_f06_guard import validate_clean_identifier as _VALIDATE_CLEAN_TEXT_ID

_JSON_LOADS = _json_mod.loads
_JSON_DECODE_ERROR = _json_mod.JSONDecodeError
_PHI_F06_GUARD_ERROR = PhiF06GuardError

DEFAULT_BAR_FRAMEWORK_QC_PRESET: _Path = (
    _Path(__file__).resolve().parents[4] / "config" / "presets" / "bar_framework_qc_ivn.json"
)
_MAX_PRESET_BYTES: int = 65536
_MAX_DISCLAIMER_CHARS: int = 1024
_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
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
        "material_code",
        "elastic_modulus_gpa",
        "yield_strength_mpa",
        "cross_section_shape",
        "bar_width_mm",
        "bar_height_mm",
        "design_load_n",
        "coping_outer_to_platform_radius_ratio",
        "screw_channel_radius_mm",
        "assumed_sheffield_passive_gap_um",
    }
)
_MANDIBLE_FDI_SEQ: Tuple[int, ...] = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)
_MAXILLA_FDI_SEQ: Tuple[int, ...] = (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28)
_MANDIBLE_FDI_ORDER: Dict[int, int] = {fdi: idx for idx, fdi in enumerate(_MANDIBLE_FDI_SEQ)}
_MAXILLA_FDI_ORDER: Dict[int, int] = {fdi: idx for idx, fdi in enumerate(_MAXILLA_FDI_SEQ)}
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
_MIN_ADAPTER_IMPLANTS: int = 3
_MAX_ADAPTER_IMPLANTS: int = 16
_SHEFFIELD_UNMEASURED_REASON: str = "SHEFFIELD_GAP_UNMEASURED"
_ALLOWED_ORDERING_MODES: FrozenSet[str] = frozenset({"canonical_fdi_arch", "caller_sequence"})
_MISSING_SENTINEL: object = object()

_UNKNOWN_BAR_QC_STATUS: str = (
    "QC khung thanh All-on-X (độ cứng và thụ động): UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_BAR_FRAMEWORK_QC_PRESET",
    "BarFrameworkQCPreset",
    "load_bar_framework_qc_preset",
    "evaluate_multi_implant_bar_framework_qc",
    "format_bar_framework_qc_status",
]


@_dataclass(frozen=True)
class BarFrameworkQCPreset:
    """Validated chairside preset for All-on-X milled bar framework stiffness & passivity QC."""

    schema_version: int
    preset_id: str
    preset_source: str
    material: _MAT_CLS
    thresholds: _THR_CLS
    material_code: str
    elastic_modulus_gpa: float
    yield_strength_mpa: float
    cross_section_shape: str
    bar_width_mm: float
    bar_height_mm: float
    design_load_n: float
    coping_outer_to_platform_radius_ratio: float
    screw_channel_radius_mm: float
    assumed_sheffield_passive_gap_um: float
    disclaimer_vi: str
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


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
    raise BarFrameworkStepError("bar_framework_qc_preset: NON_FINITE_JSON_CONSTANT")


def _reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise BarFrameworkStepError("bar_framework_qc_preset: DUPLICATE_JSON_KEY")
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
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise BarFrameworkStepError("bar_framework_qc_preset: NUMERIC_OVERFLOW") from None
    if not _ISFINITE(fv):
        raise BarFrameworkStepError("bar_framework_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _math_mod.copysign(1.0, fv) < 0.0:
        raise BarFrameworkStepError("bar_framework_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_value:
        raise BarFrameworkStepError("bar_framework_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise BarFrameworkStepError("bar_framework_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise BarFrameworkStepError("bar_framework_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _clean_zero(fv)


def _validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _MAX_DISCLAIMER_CHARS:
        raise BarFrameworkStepError("bar_framework_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise BarFrameworkStepError("bar_framework_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        return _VALIDATE_CLEAN_TEXT_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PHI_F06_GUARD_ERROR:
        raise BarFrameworkStepError("bar_framework_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _is_macos_root_alias(path: _Path) -> bool:
    return _sys_mod.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _assert_not_symlink_or_junction(cur: _Path) -> None:
    if _is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise BarFrameworkStepError("bar_framework_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise BarFrameworkStepError("bar_framework_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _os_mod.lstat(cur)
    except BarFrameworkStepError:
        raise
    except OSError:
        raise BarFrameworkStepError("bar_framework_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _stat_mod.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS:
        raise BarFrameworkStepError("bar_framework_qc_preset: SYMLINK_PATH_REJECTED")


def _assert_no_symlink_chain(path: _Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_Path] = None
        for part in path.parts:
            cur = _Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _assert_not_symlink_or_junction(cur)
        try:
            anchored = _Path.cwd() / path
        except OSError:
            raise BarFrameworkStepError("bar_framework_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        # Start at anchor + parts[1]; never lstat the anchor itself (drive root / UNC root).
        cur_abs = _Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _assert_not_symlink_or_junction(cur_abs)


def _read_regular_preset_text(path: _Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _assert_no_symlink_chain(path)
    try:
        lst = _os_mod.lstat(path)
    except OSError:
        raise BarFrameworkStepError("bar_framework_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not _stat_mod.S_ISREG(lst.st_mode)
    ):
        raise BarFrameworkStepError("bar_framework_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _MAX_PRESET_BYTES:
        raise BarFrameworkStepError("bar_framework_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _os_mod.lstat(resolved)
    except OSError:
        raise BarFrameworkStepError("bar_framework_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not _stat_mod.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise BarFrameworkStepError("bar_framework_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _MAX_PRESET_BYTES:
        raise BarFrameworkStepError("bar_framework_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _os_mod.O_RDONLY | getattr(_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _os_mod.open(_os_mod.fspath(path), flags)
    except OSError:
        raise BarFrameworkStepError("bar_framework_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _os_mod.fstat(fd)
        if (
            not _stat_mod.S_ISREG(fst.st_mode)
            or fst.st_size > _MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _os_mod.read(fd, _MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_PRESET_BYTES:
                raise BarFrameworkStepError("bar_framework_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except BarFrameworkStepError:
        raise
    except OSError:
        raise BarFrameworkStepError("bar_framework_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_UTF8") from None


def load_bar_framework_qc_preset(
    preset_path: Optional[_Union[_Path, str, _os_mod.PathLike]] = None,
) -> BarFrameworkQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/bar_framework_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_BAR_FRAMEWORK_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise BarFrameworkStepError("bar_framework_qc_preset: EMPTY_PRESET_PATH")
        path = _Path(preset_path)
    elif isinstance(preset_path, _os_mod.PathLike):
        try:
            raw_fspath = _os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise BarFrameworkStepError("bar_framework_qc_preset: EMPTY_PRESET_PATH")
        path = _Path(raw_fspath)
    else:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_PRESET_PATH")

    text = _read_regular_preset_text(path)
    try:
        raw = _JSON_LOADS(
            text,
            parse_constant=_reject_non_finite_preset_constant,
            object_pairs_hook=_reject_duplicate_preset_keys,
        )
    except BarFrameworkStepError:
        raise
    except (_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise BarFrameworkStepError("bar_framework_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _PRESET_TOP_KEYS:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise BarFrameworkStepError("bar_framework_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _is_valid_preset_token(preset_id):
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _VALIDATE_CLEAN_ID(preset_id, field_name="preset_id")
    except _PHI_F06_GUARD_ERROR:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _ALLOWED_PRESET_SOURCES:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise BarFrameworkStepError("bar_framework_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise BarFrameworkStepError("bar_framework_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise BarFrameworkStepError("bar_framework_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise BarFrameworkStepError("bar_framework_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise BarFrameworkStepError("bar_framework_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _PRESET_ASSUMPTIONS_KEYS:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    material_code = assumptions["material_code"]
    if not _is_valid_preset_token(material_code):
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_MATERIAL_CODE")
    try:
        material_code = _VALIDATE_CLEAN_ID(material_code, field_name="material_code")
    except _PHI_F06_GUARD_ERROR:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_MATERIAL_CODE") from None

    elastic_modulus_gpa = _preset_exact_float(
        assumptions["elastic_modulus_gpa"], allow_zero=False, max_value=1e6
    )
    yield_strength_mpa = _preset_exact_float(
        assumptions["yield_strength_mpa"], allow_zero=False, max_value=1e6
    )
    cross_section_shape = assumptions["cross_section_shape"]
    if type(cross_section_shape) is not str or cross_section_shape not in _ALLOWED_SHAPES:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_CROSS_SECTION_SHAPE")

    bar_width_mm = _preset_exact_float(assumptions["bar_width_mm"], allow_zero=False, max_value=100.0)
    bar_height_mm = _preset_exact_float(assumptions["bar_height_mm"], allow_zero=False, max_value=100.0)
    design_load_n = _preset_exact_float(assumptions["design_load_n"], allow_zero=False, max_value=1e6)
    if design_load_n < float_info.min:
        raise BarFrameworkStepError("bar_framework_qc_preset: PARAMETER_OUT_OF_RANGE")

    coping_ratio = _preset_exact_float(
        assumptions["coping_outer_to_platform_radius_ratio"], allow_zero=False, max_value=5.0
    )
    screw_channel_radius_mm = _preset_exact_float(
        assumptions["screw_channel_radius_mm"], allow_zero=True, max_value=50.0
    )
    assumed_sheffield_gap_um = _preset_exact_float(
        assumptions["assumed_sheffield_passive_gap_um"], allow_zero=True, max_value=1e6
    )
    if assumed_sheffield_gap_um != 0.0:
        raise BarFrameworkStepError("bar_framework_qc_preset: ASSUMED_SHEFFIELD_GAP_MUST_BE_ZERO")

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_PARAMETERS_SECTION")

    thr_area = _preset_exact_float(
        params["min_cross_section_area_mm2"], allow_zero=False, max_value=_MAX_METRIC_MAG
    )
    thr_z = _preset_exact_float(
        params["min_section_modulus_mm3"], allow_zero=False, max_value=_MAX_METRIC_MAG
    )
    thr_inter = _preset_exact_float(
        params["max_inter_implant_span_mm"], allow_zero=False, max_value=_MAX_METRIC_MAG
    )
    thr_cant = _preset_exact_float(
        params["max_cantilever_span_mm"], allow_zero=True, max_value=_MAX_METRIC_MAG
    )
    thr_ap = _preset_exact_float(
        params["max_cantilever_to_ap_ratio"], allow_zero=True, max_value=_MAX_METRIC_MAG
    )
    thr_stress = _preset_exact_float(
        params["max_cantilever_bending_stress_ratio"], allow_zero=False, max_value=1e6
    )
    thr_gap = _preset_exact_float(
        params["max_sheffield_passive_gap_um"], allow_zero=True, max_value=_MAX_METRIC_MAG
    )
    thr_wall = _preset_exact_float(
        params["min_coping_collar_wall_mm"], allow_zero=True, max_value=_MAX_METRIC_MAG
    )
    thr_defl = _preset_exact_float(
        params["max_tip_deflection_um"], allow_zero=False, max_value=_MAX_METRIC_MAG
    )

    try:
        material = _MAT_CLS(
            material_code=material_code,
            elastic_modulus_gpa=elastic_modulus_gpa,
            yield_strength_mpa=yield_strength_mpa,
            cross_section_shape=cross_section_shape,
        )
        thresholds = _THR_CLS(
            min_cross_section_area_mm2=thr_area,
            min_section_modulus_mm3=thr_z,
            max_inter_implant_span_mm=thr_inter,
            max_cantilever_span_mm=thr_cant,
            max_cantilever_bending_stress_ratio=thr_stress,
            max_sheffield_passive_gap_um=thr_gap,
            min_coping_collar_wall_mm=thr_wall,
            max_tip_deflection_um=thr_defl,
            max_cantilever_to_ap_ratio=thr_ap,
        )
    except (_QC_ERROR_CLS, ValueError, TypeError):
        raise BarFrameworkStepError("bar_framework_qc_preset: INVALID_THRESHOLDS") from None

    return BarFrameworkQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        material=material,
        thresholds=thresholds,
        material_code=material_code,
        elastic_modulus_gpa=elastic_modulus_gpa,
        yield_strength_mpa=yield_strength_mpa,
        cross_section_shape=cross_section_shape,
        bar_width_mm=bar_width_mm,
        bar_height_mm=bar_height_mm,
        design_load_n=design_load_n,
        coping_outer_to_platform_radius_ratio=coping_ratio,
        screw_channel_radius_mm=screw_channel_radius_mm,
        assumed_sheffield_passive_gap_um=assumed_sheffield_gap_um,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _coerce_adapter_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise BarFrameworkStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise BarFrameworkStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise BarFrameworkStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _ISFINITE(fv):
        raise BarFrameworkStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _clean_zero(fv)


def _coerce_adapter_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce a duck-typed 3-vector (tuple, list, or 1D non-bool ndarray) into plain float 3-tuple."""
    vtype = type(value)
    raw_seq: Any
    if vtype is tuple or vtype is list:
        raw_seq = value
    elif (
        vtype.__module__ == "numpy"
        and vtype.__name__ == "ndarray"
        and getattr(value, "ndim", None) == 1
        and getattr(value, "shape", None) == (3,)
        and callable(getattr(value, "tolist", None))
    ):
        dtype = getattr(value, "dtype", None)
        if str(dtype) == "bool" or getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise BarFrameworkStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise BarFrameworkStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise BarFrameworkStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise BarFrameworkStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _coerce_adapter_float(raw_seq[0], code_prefix),
        _coerce_adapter_float(raw_seq[1], code_prefix),
        _coerce_adapter_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise BarFrameworkStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _normalize_adapter_dir(vec: Tuple[float, float, float], code_prefix: str) -> Tuple[float, float, float]:
    nrm = _scaled_norm3(vec[0], vec[1], vec[2])
    if not _ISFINITE(nrm) or nrm <= _MIN_DIRECTION_NORM:
        raise BarFrameworkStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    m = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    sx, sy, sz = vec[0] / m, vec[1] / m, vec[2] / m
    sn = _HYPOT(sx, sy, sz)
    if not _ISFINITE(sn) or sn <= 0.0:
        raise BarFrameworkStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (
        _clean_zero(sx / sn),
        _clean_zero(sy / sn),
        _clean_zero(sz / sn),
    )


def _extract_site_entry(entry: Any) -> Tuple[Any, Any]:
    if type(entry) in (tuple, list):
        if len(entry) != 2:
            raise BarFrameworkStepError("sites: INVALID_SITE_ENTRY")
        raw_id, pose = entry[0], entry[1]
    elif entry is not None and getattr(entry, "pose", _MISSING_SENTINEL) is not _MISSING_SENTINEL:
        raw_id = getattr(entry, "fdi", _MISSING_SENTINEL)
        if raw_id is _MISSING_SENTINEL or raw_id is None:
            raw_id = getattr(entry, "site_id", _MISSING_SENTINEL)
        pose = getattr(entry, "pose")
    elif entry is not None and getattr(entry, "platform_lps", _MISSING_SENTINEL) is not _MISSING_SENTINEL:
        raw_id = getattr(entry, "fdi", _MISSING_SENTINEL)
        if raw_id is _MISSING_SENTINEL or raw_id is None:
            raw_id = getattr(entry, "site_id", _MISSING_SENTINEL)
        pose = entry
    else:
        raise BarFrameworkStepError("sites: INVALID_SITE_ENTRY")

    if raw_id is _MISSING_SENTINEL or pose is None:
        raise BarFrameworkStepError("sites: INVALID_SITE_ENTRY")
    return raw_id, pose


def _resolve_measured_sheffield_gaps(
    measured_sheffield_gaps_um: Any,
    parsed_sites: List[Dict[str, Any]],
) -> List[float]:
    n = len(parsed_sites)
    if isinstance(measured_sheffield_gaps_um, Mapping):
        if len(measured_sheffield_gaps_um) != n:
            raise BarFrameworkStepError("measured_sheffield_gaps_um: SITE_COUNT_MISMATCH")
        fdi_to_idx: Dict[int, int] = {}
        id_to_idx: Dict[str, int] = {}
        for idx, rec in enumerate(parsed_sites):
            if rec["fdi"] is not None:
                fdi_to_idx[rec["fdi"]] = idx
            id_to_idx[rec["site_id"]] = idx

        resolved: Dict[int, float] = {}
        for key, raw_gap in measured_sheffield_gaps_um.items():
            if type(key) is int:
                idx_opt = fdi_to_idx.get(key)
            elif type(key) is str:
                try:
                    clean_key = _VALIDATE_CLEAN_ID(key, field_name="sheffield_key")
                except _PHI_F06_GUARD_ERROR:
                    raise BarFrameworkStepError("measured_sheffield_gaps_um: INVALID_SITE_KEY") from None
                idx_opt = id_to_idx.get(clean_key)
            else:
                raise BarFrameworkStepError("measured_sheffield_gaps_um: INVALID_SITE_KEY")
            if idx_opt is None:
                raise BarFrameworkStepError("measured_sheffield_gaps_um: UNKNOWN_SITE_KEY")
            if idx_opt in resolved:
                raise BarFrameworkStepError("measured_sheffield_gaps_um: DUPLICATE_SITE_KEY")
            gap = _coerce_adapter_float(raw_gap, "measured_sheffield_gaps_um")
            if gap < 0.0 or gap > 1e6:
                raise BarFrameworkStepError("measured_sheffield_gaps_um: OUT_OF_RANGE")
            resolved[idx_opt] = gap
        if len(resolved) != n:
            raise BarFrameworkStepError("measured_sheffield_gaps_um: MISSING_SITE_GAP")
        return [resolved[i] for i in range(n)]

    if type(measured_sheffield_gaps_um) in (tuple, list):
        if len(measured_sheffield_gaps_um) != n:
            raise BarFrameworkStepError("measured_sheffield_gaps_um: LENGTH_MISMATCH")
        out: List[float] = []
        for raw_gap in measured_sheffield_gaps_um:
            gap = _coerce_adapter_float(raw_gap, "measured_sheffield_gaps_um")
            if gap < 0.0 or gap > 1e6:
                raise BarFrameworkStepError("measured_sheffield_gaps_um: OUT_OF_RANGE")
            out.append(gap)
        return out

    raise BarFrameworkStepError("measured_sheffield_gaps_um: INVALID_TYPE")


def _cantilever_endpoint(
    terminal_lps: Tuple[float, float, float],
    adjacent_lps: Tuple[float, float, float],
    mean_axis_unit: Tuple[float, float, float],
    extension_mm: float,
    platform_set: set,
) -> Tuple[float, float, float]:
    vx = terminal_lps[0] - adjacent_lps[0]
    vy = terminal_lps[1] - adjacent_lps[1]
    vz = terminal_lps[2] - adjacent_lps[2]
    dot = vx * mean_axis_unit[0] + vy * mean_axis_unit[1] + vz * mean_axis_unit[2]
    px = vx - dot * mean_axis_unit[0]
    py = vy - dot * mean_axis_unit[1]
    pz = vz - dot * mean_axis_unit[2]
    nrm = _scaled_norm3(px, py, pz)
    if not _ISFINITE(nrm) or nrm <= 1e-9:
        raise BarFrameworkStepError("bar_framework_qc: DEGENERATE_CANTILEVER_DIRECTION")
    ux, uy, uz = _normalize_adapter_dir((px, py, pz), "cantilever_direction")
    end_lps = (
        _clean_zero(terminal_lps[0] + extension_mm * ux),
        _clean_zero(terminal_lps[1] + extension_mm * uy),
        _clean_zero(terminal_lps[2] + extension_mm * uz),
    )
    if (
        not all(_ISFINITE(c) for c in end_lps)
        or max(abs(end_lps[0]), abs(end_lps[1]), abs(end_lps[2])) > _MAX_COORD_MM
    ):
        raise BarFrameworkStepError("bar_framework_qc: CANTILEVER_ENDPOINT_OUT_OF_RANGE")
    if end_lps in platform_set:
        raise BarFrameworkStepError("bar_framework_qc: CANTILEVER_ENDPOINT_COINCIDES_WITH_PLATFORM")
    return end_lps


def evaluate_multi_implant_bar_framework_qc(
    sites: _Sequence[Any],
    *,
    cantilever_extensions_mm: Tuple[float, float] = (0.0, 0.0),
    measured_sheffield_gaps_um: Optional[_Union[Mapping[Any, float], _Sequence[float]]] = None,
    bar_width_mm: Optional[float] = None,
    bar_height_mm: Optional[float] = None,
    design_load_n: Optional[float] = None,
    preset_path: Optional[_Union[_Path, str, _os_mod.PathLike]] = None,
    case_tag: str = "step7_bar_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-159 All-on-X milled bar framework QC.

    - Enforces 3 <= len(sites) <= 16, single-arch FDI ordering (rejecting mixed upper+lower
      and duplicate FDIs), exact ``platform_lps`` tuple reuse across fixed segments, and
      coping outer radius strictly greater than screw channel radius.
    - Rule 5 (No Forged Sheffield PASS): whenever ``measured_sheffield_gaps_um is None``,
      an upstream engine ``"PASS"`` is downgraded to ``"UNKNOWN"`` with adapter reason
      ``"SHEFFIELD_GAP_UNMEASURED"`` (while an upstream ``"FAIL"`` remains ``"FAIL"``).
    - Never mutates ``review_graph`` and fails closed with static zero-echo errors.
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(case_tag, field_name="case_tag")
    except _PHI_F06_GUARD_ERROR:
        raise BarFrameworkStepError("case_tag: INVALID_CASE_TAG") from None

    preset = load_bar_framework_qc_preset(preset_path)

    # Validate cantilever extensions (2-tuple/2-list of finite non-negative mm).
    if type(cantilever_extensions_mm) not in (tuple, list) or len(cantilever_extensions_mm) != 2:
        raise BarFrameworkStepError("cantilever_extensions_mm: INVALID_PAIR")
    ext_start = _coerce_adapter_float(cantilever_extensions_mm[0], "cantilever_extensions_mm")
    ext_end = _coerce_adapter_float(cantilever_extensions_mm[1], "cantilever_extensions_mm")
    for ext in (ext_start, ext_end):
        if ext < 0.0 or ext > 100.0 or (0.0 < ext < _MIN_SPAN_LEN_MM):
            raise BarFrameworkStepError("cantilever_extensions_mm: OUT_OF_RANGE")

    # Validate optional geometric / load overrides.
    if bar_width_mm is None:
        eff_width = preset.bar_width_mm
    else:
        eff_width = _coerce_adapter_float(bar_width_mm, "bar_width_mm")
        if eff_width <= 0.0 or eff_width > 100.0:
            raise BarFrameworkStepError("bar_width_mm: OUT_OF_RANGE")

    if bar_height_mm is None:
        eff_height = preset.bar_height_mm
    else:
        eff_height = _coerce_adapter_float(bar_height_mm, "bar_height_mm")
        if eff_height <= 0.0 or eff_height > 100.0:
            raise BarFrameworkStepError("bar_height_mm: OUT_OF_RANGE")

    if design_load_n is None:
        eff_load = preset.design_load_n
    else:
        eff_load = _coerce_adapter_float(design_load_n, "design_load_n")
        if eff_load <= 0.0 or eff_load < float_info.min or eff_load > 1e6:
            raise BarFrameworkStepError("design_load_n: OUT_OF_RANGE")

    # Bounded sites extraction (reject non-sequences & enforce 3 <= n <= 16).
    if sites is None or isinstance(
        sites, (bool, str, bytes, bytearray, Mapping, set, frozenset)
    ) or not isinstance(sites, Iterable):
        raise BarFrameworkStepError("sites: EXPECTED_ORDERED_SEQUENCE")

    raw_items: List[Any] = []
    for item in sites:
        if len(raw_items) >= _MAX_ADAPTER_IMPLANTS:
            raise BarFrameworkStepError("bar_framework_qc: TOO_MANY_IMPLANTS")
        raw_items.append(item)
    if len(raw_items) < _MIN_ADAPTER_IMPLANTS:
        raise BarFrameworkStepError("bar_framework_qc: AT_LEAST_3_IMPLANTS_REQUIRED")

    parsed_sites: List[Dict[str, Any]] = []
    seen_site_keys: set = set()
    seen_arches: set = set()
    has_fdi = False
    has_custom = False

    for item in raw_items:
        raw_id, pose = _extract_site_entry(item)
        if type(raw_id) is int:
            has_fdi = True
            if raw_id in _MANDIBLE_FDI_ORDER:
                arch = "mandible"
                order_key = _MANDIBLE_FDI_ORDER[raw_id]
            elif raw_id in _MAXILLA_FDI_ORDER:
                arch = "maxilla"
                order_key = _MAXILLA_FDI_ORDER[raw_id]
            else:
                raise BarFrameworkStepError("sites: INVALID_PERMANENT_FDI")
            seen_arches.add(arch)
            site_id = f"FDI-{raw_id}"
            fdi_val: Optional[int] = raw_id
        elif type(raw_id) is str:
            has_custom = True
            try:
                site_id = _VALIDATE_CLEAN_ID(raw_id, field_name="site_id")
            except _PHI_F06_GUARD_ERROR:
                raise BarFrameworkStepError("sites: INVALID_SITE_ID") from None
            order_key = len(parsed_sites)
            fdi_val = None
        else:
            raise BarFrameworkStepError("sites: INVALID_SITE_ID")

        if has_fdi and has_custom:
            raise BarFrameworkStepError("sites: MIXED_FDI_AND_CUSTOM_IDS")
        if len(seen_arches) > 1:
            raise BarFrameworkStepError("sites: MIXED_ARCH_FDI_REJECTED")

        dk = _canonical_dup_key(site_id)
        if dk in seen_site_keys:
            raise BarFrameworkStepError("sites: DUPLICATE_SITE_ID")
        seen_site_keys.add(dk)

        plat = _coerce_adapter_vec3(getattr(pose, "platform_lps", None), "pose.platform_lps", max_abs=_MAX_COORD_MM)
        axis_raw = _coerce_adapter_vec3(getattr(pose, "axis_lps", None), "pose.axis_lps", max_abs=None)
        axis_unit = _normalize_adapter_dir(axis_raw, "pose.axis_lps")
        # EditPose / ImplantPlan axis_lps points platform -> apex; flip to occlusal/coronal.
        u_coronal = (
            _clean_zero(-axis_unit[0]),
            _clean_zero(-axis_unit[1]),
            _clean_zero(-axis_unit[2]),
        )
        diameter_mm = _coerce_adapter_float(getattr(pose, "diameter_mm", None), "pose.diameter_mm")
        if not (0.0 < diameter_mm <= 100.0):
            raise BarFrameworkStepError("pose.diameter_mm: OUT_OF_RANGE")

        r_out = _clean_zero(preset.coping_outer_to_platform_radius_ratio * 0.5 * diameter_mm)
        r_sc = preset.screw_channel_radius_mm
        if not _ISFINITE(r_out) or r_out <= r_sc or r_out > 50.0:
            raise BarFrameworkStepError("bar_framework_qc: COPING_RADIUS_NOT_GREATER_THAN_SCREW_CHANNEL")

        parsed_sites.append(
            {
                "fdi": fdi_val,
                "site_id": site_id,
                "order_key": order_key,
                "platform_lps": plat,
                "axis_coronal_lps": u_coronal,
                "r_out": r_out,
                "r_sc": r_sc,
            }
        )

    # Resolve Sheffield gaps before arch sorting so positional sequences align with caller input.
    if measured_sheffield_gaps_um is None:
        sheffield_gap_measured = False
        site_gaps = [preset.assumed_sheffield_passive_gap_um] * len(parsed_sites)
    else:
        sheffield_gap_measured = True
        site_gaps = _resolve_measured_sheffield_gaps(measured_sheffield_gaps_um, parsed_sites)

    for rec, gap in zip(parsed_sites, site_gaps):
        rec["sheffield_gap_um"] = gap

    if has_fdi:
        ordered_sites = sorted(parsed_sites, key=lambda r: r["order_key"])
        ordering_mode = "canonical_fdi_arch"
        arch_label = next(iter(seen_arches))
    else:
        ordered_sites = parsed_sites
        ordering_mode = "caller_sequence"
        arch_label = "custom"

    # Build BarCopingNodeSpec objects and preserve exact platform_lps tuple instances.
    ordered_copings: List[_COPING_SPEC_CLS] = []
    seen_platforms: set = set()
    for rec in ordered_sites:
        plat = rec["platform_lps"]
        if plat in seen_platforms:
            raise BarFrameworkStepError("bar_framework_qc: COINCIDENT_PLATFORMS")
        seen_platforms.add(plat)
        try:
            coping = _COPING_SPEC_CLS(
                site_id=rec["site_id"],
                platform_lps=plat,
                axis_lps=rec["axis_coronal_lps"],
                coping_outer_radius_mm=rec["r_out"],
                screw_channel_radius_mm=rec["r_sc"],
                sheffield_passive_gap_um=rec["sheffield_gap_um"],
            )
        except (_QC_ERROR_CLS, ValueError, TypeError):
            raise BarFrameworkStepError("bar_framework_qc: INVALID_COPING_SPEC") from None
        ordered_copings.append(coping)

    platform_set = {c.platform_lps for c in ordered_copings}

    # Build N - 1 fixed segments using exact BarCopingNodeSpec.platform_lps tuple objects.
    segments: List[_SEG_SPEC_CLS] = []
    for idx in range(len(ordered_copings) - 1):
        p0 = ordered_copings[idx].platform_lps
        p1 = ordered_copings[idx + 1].platform_lps
        try:
            seg = _SEG_SPEC_CLS(
                segment_id=f"SEG-{idx + 1:02d}",
                start_lps=p0,
                end_lps=p1,
                is_cantilever=False,
                width_mm=eff_width,
                height_mm=eff_height,
                design_load_n=eff_load,
            )
        except (_QC_ERROR_CLS, ValueError, TypeError):
            raise BarFrameworkStepError("bar_framework_qc: INVALID_SEGMENT_SPEC") from None
        segments.append(seg)

    # Optional distal cantilevers projected orthogonal to mean coping axis.
    if ext_start > 0.0 or ext_end > 0.0:
        n_cop = float(len(ordered_copings))
        mx = sum(c.axis_lps[0] for c in ordered_copings) / n_cop
        my = sum(c.axis_lps[1] for c in ordered_copings) / n_cop
        mz = sum(c.axis_lps[2] for c in ordered_copings) / n_cop
        mnorm = _scaled_norm3(mx, my, mz)
        if not _ISFINITE(mnorm) or mnorm <= _UNIT_NORM_TOL:
            raise BarFrameworkStepError("bar_framework_qc: UNDEFINED_MEAN_COPING_AXIS")
        mean_axis_unit = _normalize_adapter_dir((mx, my, mz), "mean_coping_axis")

        if ext_start > 0.0:
            p_start = ordered_copings[0].platform_lps
            p_next = ordered_copings[1].platform_lps
            end_start = _cantilever_endpoint(p_start, p_next, mean_axis_unit, ext_start, platform_set)
            try:
                segments.append(
                    _SEG_SPEC_CLS(
                        segment_id="CANT-START",
                        start_lps=p_start,
                        end_lps=end_start,
                        is_cantilever=True,
                        width_mm=eff_width,
                        height_mm=eff_height,
                        design_load_n=eff_load,
                    )
                )
            except (_QC_ERROR_CLS, ValueError, TypeError):
                raise BarFrameworkStepError("bar_framework_qc: INVALID_CANTILEVER_SPEC") from None

        if ext_end > 0.0:
            p_last = ordered_copings[-1].platform_lps
            p_prev = ordered_copings[-2].platform_lps
            end_last = _cantilever_endpoint(p_last, p_prev, mean_axis_unit, ext_end, platform_set)
            try:
                segments.append(
                    _SEG_SPEC_CLS(
                        segment_id="CANT-END",
                        start_lps=p_last,
                        end_lps=end_last,
                        is_cantilever=True,
                        width_mm=eff_width,
                        height_mm=eff_height,
                        design_load_n=eff_load,
                    )
                )
            except (_QC_ERROR_CLS, ValueError, TypeError):
                raise BarFrameworkStepError("bar_framework_qc: INVALID_CANTILEVER_SPEC") from None

    try:
        qc = _EVAL_BAR_QC(
            preset.material,
            tuple(ordered_copings),
            tuple(segments),
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except _QC_ERROR_CLS as exc:
        msg_l = str(exc).lower()
        if "degenerate" in msg_l or "support" in msg_l or "coincident" in msg_l:
            raise BarFrameworkStepError("bar_framework_qc: DEGENERATE_SUPPORT_GEOMETRY") from None
        raise BarFrameworkStepError("bar_framework_qc: EVALUATION_FAILED") from None
    except (ValueError, TypeError):
        raise BarFrameworkStepError("bar_framework_qc: EVALUATION_FAILED") from None

    diag = bar_framework_diagnostics(qc, case_tag=clean_case_tag, review_graph=review_graph)

    # Opus 203-1 / Rule 5: Unmeasured Sheffield gap must NEVER yield an effective PASS.
    adapter_reasons: Tuple[str, ...] = () if sheffield_gap_measured else (_SHEFFIELD_UNMEASURED_REASON,)
    if diag["status"] == "FAIL":
        effective_status = "FAIL"
        effective_passed = False
        effective_failure_reasons = tuple(diag["failure_reasons"])
    elif sheffield_gap_measured:
        effective_status = "PASS"
        effective_passed = True
        effective_failure_reasons = ()
    else:
        effective_status = "UNKNOWN"
        effective_passed = False
        effective_failure_reasons = (_SHEFFIELD_UNMEASURED_REASON,)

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
        "ordered_site_ids": tuple(c.site_id for c in ordered_copings),
        "sheffield_gap_measured": sheffield_gap_measured,
        "assumed_coping_on_platform": True,
        "coping_outer_to_platform_radius_ratio": preset.coping_outer_to_platform_radius_ratio,
        "screw_channel_radius_mm": preset.screw_channel_radius_mm,
        "material_code": preset.material_code,
        "cross_section_shape": preset.cross_section_shape,
        "bar_width_mm": eff_width,
        "bar_height_mm": eff_height,
        "design_load_n": eff_load,
        "cantilever_extensions_mm": (ext_start, ext_end),
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_bar_framework_qc_status(
    bundle: Optional[Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for All-on-X bar framework QC.

    - Zero forward/back slashes and zero micro symbols (uses ``um``).
    - Enforces Rule 5 (unmeasured Sheffield gap downgrades engine PASS to
      ``UNKNOWN (SHEFFIELD_GAP_UNMEASURED)``, while FAIL stays ``FAIL``).
    - Explicitly discloses assumed beam parameters, assumed coping/MUA geometry
      (copings modelled on implant platforms, not MUAs), unmeasured Sheffield gap,
      and custom caller-order sequence when applicable.
    - Fails closed to static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` on any error
      or tampered bundle.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, Mapping):
        return _UNKNOWN_BAR_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    sheffield_measured = bundle.get("sheffield_gap_measured")
    ordering_mode = bundle.get("ordering_mode")
    material_code = bundle.get("material_code")
    cross_section_shape = bundle.get("cross_section_shape")
    bar_w = bundle.get("bar_width_mm")
    bar_h = bundle.get("bar_height_mm")
    load_n = bundle.get("design_load_n")
    coping_ratio = bundle.get("coping_outer_to_platform_radius_ratio")
    r_sc = bundle.get("screw_channel_radius_mm")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _ALLOWED_PRESET_SOURCES
        or type(sheffield_measured) is not bool
        or type(ordering_mode) is not str
        or ordering_mode not in _ALLOWED_ORDERING_MODES
        or not _is_valid_preset_token(material_code)
        or type(cross_section_shape) is not str
        or cross_section_shape not in _ALLOWED_SHAPES
        or type(bundle_status) is not str
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
    ):
        return _UNKNOWN_BAR_QC_STATUS

    for val, allow_zero, max_v in (
        (bar_w, False, 100.0),
        (bar_h, False, 100.0),
        (load_n, False, 1e6),
        (coping_ratio, False, 5.0),
        (r_sc, True, 50.0),
    ):
        if (
            type(val) is not float
            or not _ISFINITE(val)
            or (val < 0.0 if allow_zero else val <= 0.0)
            or val > max_v
        ):
            return _UNKNOWN_BAR_QC_STATUS

    try:
        _validate_preset_disclaimer(disclaimer_vi)
        _VALIDATE_CLEAN_ID(material_code, field_name="material_code")
    except (BarFrameworkStepError, _PHI_F06_GUARD_ERROR):
        return _UNKNOWN_BAR_QC_STATUS

    diag_status = diag.get("status")
    if type(diag_status) is not str or diag_status not in ("PASS", "FAIL"):
        return _UNKNOWN_BAR_QC_STATUS

    diag_reasons = diag.get("failure_reasons")
    if not isinstance(diag_reasons, (list, tuple)) or any(
        type(r) is not str or r not in _ALLOWED_REASONS for r in diag_reasons
    ):
        return _UNKNOWN_BAR_QC_STATUS
    if (diag_status == "PASS" and len(diag_reasons) != 0) or (diag_status == "FAIL" and len(diag_reasons) == 0):
        return _UNKNOWN_BAR_QC_STATUS

    # Independently re-verify Rule 5 downgrade consistency (blocks tampered PASS bundles).
    expected_adapter_reasons: Tuple[str, ...] = () if sheffield_measured else (_SHEFFIELD_UNMEASURED_REASON,)
    if diag_status == "FAIL":
        expected_status = "FAIL"
        expected_passed = False
        expected_reasons = tuple(diag_reasons)
    elif sheffield_measured:
        expected_status = "PASS"
        expected_passed = True
        expected_reasons = ()
    else:
        expected_status = "UNKNOWN"
        expected_passed = False
        expected_reasons = (_SHEFFIELD_UNMEASURED_REASON,)

    if (
        bundle_status != expected_status
        or bundle_passed != expected_passed
        or tuple(bundle_adapter_reasons) != expected_adapter_reasons
        or tuple(bundle_reasons) != expected_reasons
    ):
        return _UNKNOWN_BAR_QC_STATUS

    metrics = diag.get("metrics")
    if type(metrics) is not dict:
        return _UNKNOWN_BAR_QC_STATUS

    ap_spread = metrics.get("ap_spread_mm")
    max_inter = metrics.get("max_inter_implant_span_mm")
    max_cant = metrics.get("max_cantilever_span_mm")
    cant_ap = metrics.get("cantilever_to_ap_ratio")
    max_defl = metrics.get("max_tip_deflection_um")
    min_wall = metrics.get("min_coping_wall_mm")
    max_gap = metrics.get("max_sheffield_gap_um")

    for val, allow_zero in (
        (ap_spread, False),
        (max_inter, False),
        (max_defl, False),
        (min_wall, False),
        (max_gap, True),
    ):
        if type(val) is not float or not _ISFINITE(val) or (val < 0.0 if allow_zero else val <= 0.0):
            return _UNKNOWN_BAR_QC_STATUS

    if not sheffield_measured and max_gap != 0.0:
        return _UNKNOWN_BAR_QC_STATUS

    if (max_cant is None) != (cant_ap is None):
        return _UNKNOWN_BAR_QC_STATUS
    if max_cant is not None:
        if (
            type(max_cant) is not float
            or not _ISFINITE(max_cant)
            or max_cant <= 0.0
            or type(cant_ap) is not float
            or not _ISFINITE(cant_ap)
            or cant_ap <= 0.0
        ):
            return _UNKNOWN_BAR_QC_STATUS

    status_badge = (
        f"UNKNOWN ({_SHEFFIELD_UNMEASURED_REASON})"
        if expected_status == "UNKNOWN"
        else expected_status
    )
    line1 = (
        f"QC khung thanh All-on-X (độ cứng và thụ động): {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    cant_phrase = (
        "không nhịp vươn"
        if max_cant is None
        else f"{max_cant:.2f} mm (tỷ lệ A-P {cant_ap:.2f})"
    )
    reasons_suffix = f" · Lý do: {', '.join(expected_reasons)}" if expected_reasons else ""
    line2 = (
        f"Độ trải trước-sau (A-P): {ap_spread:.2f} mm · "
        f"Nhịp liên trụ lớn nhất: {max_inter:.2f} mm · "
        f"Nhịp vươn: {cant_phrase} · "
        f"Độ võng lớn nhất: {max_defl:.1f} um · "
        f"Vách cổ trụ nhỏ nhất: {min_wall:.2f} mm{reasons_suffix}"
    )

    shape_vi = "chữ nhật" if cross_section_shape == "rectangular" else "elip"
    sheffield_phrase = (
        f"khe hở Sheffield đo được lớn nhất {max_gap:.1f} um"
        if sheffield_measured
        else "khe hở Sheffield 0.0 um là giả định CHƯA ĐO thực tế (bắt buộc thử nghiệm 1 vít Sheffield sau tiện CNC)"
    )
    order_phrase = (
        ", thứ tự kết nối thanh theo trình tự đầu vào tùy chỉnh"
        if ordering_mode == "caller_sequence"
        else ""
    )
    line3 = (
        f"Giả định: thanh {material_code} ({shape_vi} {bar_w:.1f}x{bar_h:.1f} mm, tải {load_n:.0f} N), "
        f"hình học mũ chụp (coping) và trụ đa đơn vị (MUA) là giả định "
        f"(mũ chụp mô phỏng trực tiếp trên bệ implant tỷ lệ {coping_ratio:.2f}, không trên MUA, kênh vít {r_sc:.2f} mm), "
        f"{sheffield_phrase}{order_phrase} — cần bác sĩ xác nhận."
    )

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _UNKNOWN_BAR_QC_STATUS
        try:
            _VALIDATE_CLEAN_TEXT_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _PHI_F06_GUARD_ERROR:
            return _UNKNOWN_BAR_QC_STATUS

    return "\n".join(lines)
