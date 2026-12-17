"""V2-115: Chairside Slicer logic wrapper for edentulous bone-/mucosa-supported
surgical guide seating relief, soft-tissue buffer & lateral flange undercut QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Security & governance invariants:
- Strictly read-only: NEVER mutates ``ReviewGraph`` (no transitions, versions, or log entries).
- Monkeypatch-proof: captures private class/guard/stdlib bindings at import time and
  independently cross-verifies every scalar, unit vector, threshold, algebraic/geometric
  invariant, governance marker, and canonical failure code directly from validated
  ``__dict__`` snapshots (cannot be bypassed by monkeypatching ``.validate()`` or ``json.dumps``).
- Reuses canonical ``ivn.phi_f06_guard`` directly (zero duplicated PHI / DICOM / F06 regexes)
  with strict zero-echo failure semantics and ``allow_nan=False`` JSON serialization.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from ivn.mucosa_guide_qc import (
    MUCOSA_GUIDE_ALLOWED_FAILURE_REASONS as _ALLOWED_REASONS,
    MUCOSA_GUIDE_ALLOWED_STATUSES as _ALLOWED_STATUSES,
    MUCOSA_GUIDE_ALLOWED_SUPPORT_TYPES as _ALLOWED_SUPPORT_TYPES,
    MucosaGuideQCError as _QC_ERROR_CLS,
    MucosaGuideSeatingQC as _QC_CLS,
    MucosaGuideSeatingThresholds as _THR_CLS,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ReviewGraph as _REVIEW_GRAPH_CLS, _AuditLogList as _AUDIT_LOG_LIST_CLS

__all__ = [
    "MucosaGuideStepError",
    "mucosa_guide_seating_diagnostics",
]

# Private immutable bindings captured at import time for monkeypatch resilience.
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_ISCLOSE = _math_mod.isclose
_PI = _math_mod.pi

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons

_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_QC_VALIDATE_ORIG = _QC_CLS.validate
_THR_VALIDATE_ORIG = _THR_CLS.validate

_MAX_ABS_METRIC: float = 1e9
_UNIT_AXIS_TOL: float = 1e-6
_MAX_FACES_BOUND: int = 4_000_000


class MucosaGuideStepError(ValueError):
    """Fail-closed error raised by the chairside mucosa-guide QC diagnostics wrapper."""


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_ABS_METRIC,
) -> float:
    if type(value) is not float:
        raise MucosaGuideStepError(f"{name}: expected exact plain float")
    if not _ISFINITE(value) or abs(value) > max_abs:
        raise MucosaGuideStepError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise MucosaGuideStepError(f"{name}: float out of valid domain")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_value: int = 0, max_value: int = _MAX_FACES_BOUND) -> int:
    if type(value) is not int:
        raise MucosaGuideStepError(f"{name}: expected exact plain int")
    if value < min_value or value > max_value:
        raise MucosaGuideStepError(f"{name}: integer out of valid range")
    return value


_BOUNDARY_REL_TOL: float = 1e-9


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _recompute_expected(
    *,
    mesh_topology_valid: bool,
    has_opposing_overlap: bool,
    max_comp: Optional[float],
    max_rel: Optional[float],
    bear_area: Optional[float],
    bear_span: Optional[float],
    max_und: Optional[float],
    thr_max_rel: float,
    thr_max_comp: float,
    thr_min_area: float,
    thr_max_und: float,
    thr_min_span: float,
) -> Tuple[Tuple[str, ...], str, bool]:
    if not mesh_topology_valid:
        return ("MESH_TOPOLOGY_INVALID",), "FAIL", False
    if not has_opposing_overlap:
        return ("NO_OPPOSING_INTAGLIO_OVERLAP",), "UNKNOWN", False
    assert (
        max_comp is not None
        and max_rel is not None
        and bear_area is not None
        and bear_span is not None
        and max_und is not None
    )
    reasons: List[str] = []
    if max_comp > thr_max_comp + _boundary_tol(thr_max_comp):
        reasons.append("MUCOSAL_COMPRESSION_EXCEEDED")
    if max_rel > thr_max_rel + _boundary_tol(thr_max_rel):
        reasons.append("RELIEF_GAP_EXCESSIVE")
    if bear_area < thr_min_area - _boundary_tol(thr_min_area):
        reasons.append("BEARING_CONTACT_AREA_INSUFFICIENT")
    if bear_span < thr_min_span - _boundary_tol(thr_min_span):
        reasons.append("BEARING_SPAN_INSUFFICIENT")
    if max_und > thr_max_und + _boundary_tol(thr_max_und):
        reasons.append("FLANGE_UNDERCUT_EXCEEDED")
    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Read-only verification of optional ``ReviewGraph`` without mutating any attribute."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise MucosaGuideStepError("review_graph: expected exact ReviewGraph instance or None")
    try:
        artifacts = object.__getattribute__(review_graph, "a")
        log_entries = object.__getattribute__(review_graph, "log")
    except AttributeError:
        raise MucosaGuideStepError("review_graph: malformed ReviewGraph state") from None
    if type(artifacts) is not dict or type(log_entries) not in (list, _AUDIT_LOG_LIST_CLS):
        raise MucosaGuideStepError("review_graph: malformed ReviewGraph containers")
    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": int(len(log_entries)),
    }


def mucosa_guide_seating_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free,
    ``allow_nan=False`` JSON summary for :class:`ivn.mucosa_guide_qc.MucosaGuideSeatingQC`.

    Always sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates
    ``review_graph``.
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(case_tag, field_name="case_tag")
    except PhiF06GuardError as exc:
        raise MucosaGuideStepError(str(exc)) from None

    rg_info = _inspect_review_graph_readonly(review_graph)

    # 1. Strict dataclass dict & type check (blocks subclasses, @property shadowing, EvilStr keys, extra attrs).
    try:
        raw_qc = _VALIDATE_STRICT_DC(
            qc_result,
            _QC_FIELDS,
            label="qc_result",
            expected_type=_QC_CLS,
        )
    except PhiF06GuardError as exc:
        raise MucosaGuideStepError(str(exc)) from None

    # 2. Invoke class-level validate() (defense-in-depth), then independently re-verify EVERYTHING below
    # so monkeypatching MucosaGuideSeatingQC.validate / MucosaGuideSeatingThresholds.validate cannot bypass checks.
    try:
        _QC_VALIDATE_ORIG(qc_result)
        _QC_CLS.validate(qc_result)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise MucosaGuideStepError("qc_result: failed class-level validation") from None

    # 3. Validate guide_id and failure_reasons via canonical zero-echo guard.
    try:
        clean_guide_id = _VALIDATE_CLEAN_ID(raw_qc["guide_id"], field_name="guide_id")
        reasons = _VALIDATE_CLOSED_REASONS(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise MucosaGuideStepError(str(exc)) from None

    # 4. Validate thresholds dataclass independently from raw __dict__.
    thr_obj = raw_qc["thresholds"]
    try:
        raw_thr = _VALIDATE_STRICT_DC(
            thr_obj,
            _THR_FIELDS,
            label="thresholds",
            expected_type=_THR_CLS,
        )
    except PhiF06GuardError as exc:
        raise MucosaGuideStepError(str(exc)) from None

    try:
        _THR_VALIDATE_ORIG(thr_obj)
        _THR_CLS.validate(thr_obj)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise MucosaGuideStepError("thresholds: failed class-level validation") from None

    thr_min_rel = _exact_float(
        raw_thr["min_relief_clearance_mm"], "thresholds.min_relief_clearance_mm", allow_negative=False, allow_zero=True
    )
    thr_max_rel = _exact_float(
        raw_thr["max_relief_clearance_mm"], "thresholds.max_relief_clearance_mm", allow_negative=False, allow_zero=True
    )
    if thr_max_rel < thr_min_rel:
        raise MucosaGuideStepError("thresholds: max_relief_clearance_mm < min_relief_clearance_mm")
    thr_max_comp = _exact_float(
        raw_thr["max_mucosal_compression_mm"],
        "thresholds.max_mucosal_compression_mm",
        allow_negative=False,
        allow_zero=True,
    )
    thr_min_area = _exact_float(
        raw_thr["min_bearing_contact_area_mm2"],
        "thresholds.min_bearing_contact_area_mm2",
        allow_negative=False,
        allow_zero=False,
    )
    thr_max_und = _exact_float(
        raw_thr["max_flange_undercut_depth_mm"],
        "thresholds.max_flange_undercut_depth_mm",
        allow_negative=False,
        allow_zero=True,
    )
    thr_min_span = _exact_float(
        raw_thr["min_bearing_support_span_mm"],
        "thresholds.min_bearing_support_span_mm",
        allow_negative=False,
        allow_zero=False,
    )

    # 5. Independent verification of support_type, governance flags, unit axis, counts, and metrics.
    support_type = raw_qc["support_type"]
    if type(support_type) is not str or support_type not in _ALLOWED_SUPPORT_TYPES:
        raise MucosaGuideStepError("qc_result.support_type: invalid support type")

    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise MucosaGuideStepError("qc_result.evidence_tier: must be 'ESTIMATED'")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise MucosaGuideStepError("qc_result.review_mode: must be 'draft_ai'")
    if type(raw_qc["requires_doctor_confirmation"]) is not bool or raw_qc["requires_doctor_confirmation"] is not True:
        raise MucosaGuideStepError("qc_result.requires_doctor_confirmation: must be True")
    if type(raw_qc["phi_free"]) is not bool or raw_qc["phi_free"] is not True:
        raise MucosaGuideStepError("qc_result.phi_free: must be True")

    ax_raw = raw_qc["insertion_axis_lps"]
    if type(ax_raw) is not tuple or len(ax_raw) != 3:
        raise MucosaGuideStepError("qc_result.insertion_axis_lps: expected 3-tuple of exact floats")
    ax = [
        _exact_float(
            ax_raw[i], f"qc_result.insertion_axis_lps[{i}]", allow_negative=True, allow_zero=True, max_abs=2.0
        )
        for i in range(3)
    ]
    ax_norm = _HYPOT(ax[0], ax[1], ax[2])
    if not _ISFINITE(ax_norm) or abs(ax_norm - 1.0) > _UNIT_AXIS_TOL:
        raise MucosaGuideStepError("qc_result.insertion_axis_lps: not unit length")

    topo_ok = raw_qc["mesh_topology_valid"]
    has_ov = raw_qc["has_opposing_overlap"]
    passed_val = raw_qc["passed"]
    if type(topo_ok) is not bool or type(has_ov) is not bool or type(passed_val) is not bool:
        raise MucosaGuideStepError("qc_result: status booleans must be exact bool")

    n_gf = _exact_int(raw_qc["n_guide_faces"], "qc_result.n_guide_faces", min_value=1)
    n_sf = _exact_int(raw_qc["n_support_faces"], "qc_result.n_support_faces", min_value=1)
    n_gi = _exact_int(raw_qc["n_guide_intaglio_faces"], "qc_result.n_guide_intaglio_faces", min_value=0, max_value=n_gf)
    n_so = _exact_int(
        raw_qc["n_support_opposing_faces"], "qc_result.n_support_opposing_faces", min_value=0, max_value=n_sf
    )
    n_ov = _exact_int(raw_qc["n_overlapping_pairs"], "qc_result.n_overlapping_pairs", min_value=0, max_value=1 << 50)

    metric_names = (
        "total_overlap_area_mm2",
        "max_mucosal_compression_mm",
        "min_relief_clearance_mm",
        "max_relief_clearance_mm",
        "bearing_contact_area_mm2",
        "bearing_support_span_mm",
        "max_flange_undercut_depth_mm",
    )

    tot_area: Optional[float]
    max_comp: Optional[float]
    min_rel: Optional[float]
    max_rel: Optional[float]
    bear_area: Optional[float]
    bear_span: Optional[float]
    max_und: Optional[float]

    if not topo_ok:
        if has_ov is not False or n_gi != 0 or n_so != 0 or n_ov != 0:
            raise MucosaGuideStepError("qc_result: invalid counts when mesh_topology_valid is False")
        for mname in metric_names:
            if raw_qc[mname] is not None:
                raise MucosaGuideStepError(f"qc_result.{mname}: must be None when mesh_topology_valid is False")
        tot_area = max_comp = min_rel = max_rel = bear_area = bear_span = max_und = None
    elif not has_ov:
        if n_ov != 0:
            raise MucosaGuideStepError("qc_result: n_overlapping_pairs must be 0 when has_opposing_overlap is False")
        for mname in metric_names:
            if raw_qc[mname] is not None:
                raise MucosaGuideStepError(f"qc_result.{mname}: must be None when has_opposing_overlap is False")
        tot_area = max_comp = min_rel = max_rel = bear_area = bear_span = max_und = None
    else:
        if n_gi < 1 or n_so < 1 or n_ov < 1:
            raise MucosaGuideStepError("qc_result: opposing counts must be >= 1 when has_opposing_overlap is True")
        tot_area = _exact_float(
            raw_qc["total_overlap_area_mm2"], "qc_result.total_overlap_area_mm2", allow_negative=False, allow_zero=False
        )
        max_comp = _exact_float(
            raw_qc["max_mucosal_compression_mm"],
            "qc_result.max_mucosal_compression_mm",
            allow_negative=False,
            allow_zero=True,
        )
        min_rel = _exact_float(
            raw_qc["min_relief_clearance_mm"],
            "qc_result.min_relief_clearance_mm",
            allow_negative=True,
            allow_zero=True,
        )
        max_rel = _exact_float(
            raw_qc["max_relief_clearance_mm"],
            "qc_result.max_relief_clearance_mm",
            allow_negative=True,
            allow_zero=True,
        )
        bear_area = _exact_float(
            raw_qc["bearing_contact_area_mm2"],
            "qc_result.bearing_contact_area_mm2",
            allow_negative=False,
            allow_zero=True,
        )
        bear_span = _exact_float(
            raw_qc["bearing_support_span_mm"],
            "qc_result.bearing_support_span_mm",
            allow_negative=False,
            allow_zero=True,
        )
        max_und = _exact_float(
            raw_qc["max_flange_undercut_depth_mm"],
            "qc_result.max_flange_undercut_depth_mm",
            allow_negative=False,
            allow_zero=True,
        )

        if min_rel > max_rel + 1e-12:
            raise MucosaGuideStepError("qc_result: min_relief_clearance_mm > max_relief_clearance_mm")
        exp_comp = max(0.0, -min_rel)
        if not _ISCLOSE(max_comp, exp_comp, rel_tol=1e-9, abs_tol=1e-9):
            raise MucosaGuideStepError("qc_result: max_mucosal_compression_mm contradicts min_relief_clearance_mm")
        if bear_area > tot_area * (1.0 + 1e-6) + 1e-9:
            raise MucosaGuideStepError("qc_result: bearing_contact_area_mm2 exceeds total_overlap_area_mm2")
        if bear_area == 0.0 and bear_span > 0.0:
            raise MucosaGuideStepError("qc_result: bearing_support_span_mm > 0 with zero bearing area")
        if bear_area > 0.0:
            max_iso = 0.25 * _PI * bear_span * bear_span * (1.0 + 1e-6) + 1e-9
            if bear_area > max_iso:
                raise MucosaGuideStepError("qc_result: bearing area violates 2D isodiametric inequality")
        if max_rel < thr_min_rel - 1e-9 or min_rel > thr_max_rel + 1e-9:
            if bear_area > 0.0 or bear_span > 0.0:
                raise MucosaGuideStepError("qc_result: non-zero bearing area/span outside relief band")
        if min_rel >= thr_min_rel + 1e-9 and max_rel <= thr_max_rel - 1e-9:
            if not _ISCLOSE(bear_area, tot_area, rel_tol=1e-6, abs_tol=1e-9):
                raise MucosaGuideStepError("qc_result: bearing area disagrees with total overlap inside band")

    exp_reasons, exp_status, exp_passed = _recompute_expected(
        mesh_topology_valid=topo_ok,
        has_opposing_overlap=has_ov,
        max_comp=max_comp,
        max_rel=max_rel,
        bear_area=bear_area,
        bear_span=bear_span,
        max_und=max_und,
        thr_max_rel=thr_max_rel,
        thr_max_comp=thr_max_comp,
        thr_min_area=thr_min_area,
        thr_max_und=thr_max_und,
        thr_min_span=thr_min_span,
    )
    status_val = raw_qc["status"]
    if type(status_val) is not str or status_val not in _ALLOWED_STATUSES or status_val != exp_status:
        raise MucosaGuideStepError("qc_result.status: failed independent cross-verification")
    if passed_val is not exp_passed:
        raise MucosaGuideStepError("qc_result.passed: failed independent cross-verification")
    if reasons != exp_reasons:
        raise MucosaGuideStepError("qc_result.failure_reasons: failed independent cross-verification")

    payload: Dict[str, Any] = {
        "diagnostics_kind": "mucosa_guide_seating_and_flange_undercut_qc",
        "case_tag": clean_case_tag,
        "guide_id": clean_guide_id,
        "support_type": support_type,
        "frame": "CBCT_LPS",
        "status": exp_status,
        "overall_status": exp_status,
        "passed": exp_passed,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "research_only": True,
        "phi_free": True,
        "review_graph_mutated": False,
        "review_graph_attached": rg_info["attached"],
        "insertion_axis_lps": ax,
        "mesh_topology_valid": topo_ok,
        "has_opposing_overlap": has_ov,
        "counts": {
            "n_guide_faces": n_gf,
            "n_support_faces": n_sf,
            "n_guide_intaglio_faces": n_gi,
            "n_support_opposing_faces": n_so,
            "n_overlapping_pairs": n_ov,
        },
        "metrics": {
            "total_overlap_area_mm2": tot_area,
            "max_mucosal_compression_mm": max_comp,
            "min_relief_clearance_mm": min_rel,
            "max_relief_clearance_mm": max_rel,
            "bearing_contact_area_mm2": bear_area,
            "bearing_support_span_mm": bear_span,
            "max_flange_undercut_depth_mm": max_und,
        },
        "thresholds": {
            "min_relief_clearance_mm": thr_min_rel,
            "max_relief_clearance_mm": thr_max_rel,
            "max_mucosal_compression_mm": thr_max_comp,
            "min_bearing_contact_area_mm2": thr_min_area,
            "max_flange_undercut_depth_mm": thr_max_und,
            "min_bearing_support_span_mm": thr_min_span,
        },
        "failure_reasons": list(reasons),
        "blocking_reasons": list(reasons),
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(payload)
    except PhiF06GuardError as exc:
        raise MucosaGuideStepError(str(exc)) from None

    try:
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise MucosaGuideStepError("payload: failed strict allow_nan=False JSON serialization") from None

    return payload
