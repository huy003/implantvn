"""V2-143: Chairside Slicer logic wrapper for Surgical Bone-Reduction & Alveoloplasty
Plateau Width, Residual Height to Vital Structures & Occlusal Leveling QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Security & governance invariants:
- Strictly read-only: NEVER mutates ``ReviewGraph`` (no transitions, versions, or log entries)
  and rejects spoofed ``EvilStr`` keys inside ``ReviewGraph.__dict__`` / ``artifacts``.
- Monkeypatch-proof: captures private class/guard/stdlib bindings at import time and
  independently cross-verifies every scalar, unit normal, tilt angle, site metric,
  aggregate min/max, threshold, governance marker, and canonical failure code directly from
  validated ``__dict__`` snapshots (cannot be bypassed by monkeypatching ``.validate()``,
  ``json.dumps``, or ``ivn.phi_f06_guard``).
- Reuses canonical ``ivn.phi_f06_guard`` directly (zero duplicated PHI / DICOM / F06 regexes)
  with strict zero-echo failure semantics and ``allow_nan=False`` JSON serialization.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
import unicodedata as _unicodedata_mod
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from ivn.bone_reduction_qc import (
    BONE_REDUCTION_ALLOWED_FAILURE_REASONS as _ALLOWED_REASONS,
    BONE_REDUCTION_ALLOWED_STATUSES as _ALLOWED_STATUSES,
    BoneReductionQC as _QC_CLS,
    BoneReductionQCError as _QC_ERROR_CLS,
    BoneReductionThresholds as _THR_CLS,
    SiteReductionMetrics as _SITE_CLS,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    Artifact as _ARTIFACT_CLS,
    ReviewGraph as _REVIEW_GRAPH_CLS,
    _AuditLogList as _AUDIT_LOG_LIST_CLS,
)

__all__ = [
    "BoneReductionStepError",
    "bone_reduction_diagnostics",
]

# Private immutable bindings captured at import time for monkeypatch resilience.
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_ATAN2 = _math_mod.atan2
_DEGREES = _math_mod.degrees
_NORMALIZE = _unicodedata_mod.normalize

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons

_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_SITE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_SITE_CLS))
_ARTIFACT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ARTIFACT_CLS))
_REVIEW_GRAPH_FIELDS: FrozenSet[str] = frozenset(_REVIEW_GRAPH_CLS().__dict__.keys())
_REVIEW_GRAPH_LEGACY_FIELDS: FrozenSet[str] = frozenset({"a", "log"})

_MAX_ABS_METRIC: float = 1e9
_UNIT_NORM_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9
_MAX_FACES_BOUND: int = 4_000_000
_MAX_SITES_BOUND: int = 256
_MAX_VITALS_BOUND: int = 128


class BoneReductionStepError(ValueError):
    """Fail-closed error raised by the chairside bone-reduction QC diagnostics wrapper."""


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_ABS_METRIC,
) -> float:
    if type(value) is not float:
        raise BoneReductionStepError(f"{name}: expected exact plain float")
    if not _ISFINITE(value) or abs(value) > max_abs:
        raise BoneReductionStepError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise BoneReductionStepError(f"{name}: float out of valid domain")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_value: int = 0, max_value: int = _MAX_FACES_BOUND) -> int:
    if type(value) is not int:
        raise BoneReductionStepError(f"{name}: expected exact plain int")
    if value < min_value or value > max_value:
        raise BoneReductionStepError(f"{name}: integer out of valid range")
    return value


def _check_unit_vec3(value: Any, name: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise BoneReductionStepError(f"{name}: expected 3-tuple of exact plain floats")
    x = _exact_float(value[0], f"{name}[0]", allow_negative=True, allow_zero=True, max_abs=2.0)
    y = _exact_float(value[1], f"{name}[1]", allow_negative=True, allow_zero=True, max_abs=2.0)
    z = _exact_float(value[2], f"{name}[2]", allow_negative=True, allow_zero=True, max_abs=2.0)
    m = max(abs(x), abs(y), abs(z))
    if m == 0.0:
        raise BoneReductionStepError(f"{name}: zero-length vector")
    nrm = m * _HYPOT(x / m, y / m, z / m)
    if not _ISFINITE(nrm) or abs(nrm - 1.0) > _UNIT_NORM_TOL:
        raise BoneReductionStepError(f"{name}: vector is not unit length")
    return (x, y, z)


def _angle_deg_unit(u: Tuple[float, float, float], v: Tuple[float, float, float]) -> float:
    cx = u[1] * v[2] - u[2] * v[1]
    cy = u[2] * v[0] - u[0] * v[2]
    cz = u[0] * v[1] - u[1] * v[0]
    ang = _DEGREES(_ATAN2(_HYPOT(cx, cy, cz), u[0] * v[0] + u[1] * v[1] + u[2] * v[2]))
    if not _ISFINITE(ang):
        raise BoneReductionStepError("non-finite plane occlusal tilt angle")
    return 0.0 if ang == 0.0 else ang


def _recompute_expected(
    *,
    mesh_topology_valid: bool,
    has_plane_intersection: bool,
    n_vital_structures: int,
    plateau_area: Optional[float],
    min_width: Optional[float],
    min_margin: Optional[float],
    min_res_h: Optional[float],
    max_red_d: Optional[float],
    min_v_clr: Optional[float],
    tilt_deg: float,
    thr_min_w: float,
    thr_min_m: float,
    thr_min_a: float,
    thr_min_h: float,
    thr_min_v: float,
    thr_max_t: float,
    thr_max_d: float,
) -> Tuple[Tuple[str, ...], str, bool]:
    if not mesh_topology_valid:
        return ("MESH_TOPOLOGY_INVALID",), "FAIL", False
    if not has_plane_intersection:
        return ("NO_REDUCTION_PLANE_INTERSECTION",), "UNKNOWN", False
    assert (
        plateau_area is not None
        and min_width is not None
        and min_margin is not None
        and min_res_h is not None
        and max_red_d is not None
    )
    reasons: List[str] = []
    if min_width < thr_min_w - _boundary_tol(thr_min_w):
        reasons.append("PLATEAU_WIDTH_INSUFFICIENT")
    if min_margin < thr_min_m - _boundary_tol(thr_min_m):
        reasons.append("BUCCOLINGUAL_WALL_MARGIN_INSUFFICIENT")
    if plateau_area < thr_min_a - _boundary_tol(thr_min_a):
        reasons.append("PLATEAU_AREA_INSUFFICIENT")
    if min_res_h < thr_min_h - _boundary_tol(thr_min_h):
        reasons.append("RESIDUAL_BONE_HEIGHT_INSUFFICIENT")
    if n_vital_structures > 0:
        assert min_v_clr is not None
        if min_v_clr < thr_min_v - _boundary_tol(thr_min_v):
            reasons.append("VITAL_STRUCTURE_CLEARANCE_VIOLATION")
    if tilt_deg > thr_max_t + _boundary_tol(thr_max_t):
        reasons.append("PLANE_OCCLUSAL_TILT_EXCEEDED")
    if max_red_d > thr_max_d + _boundary_tol(thr_max_d):
        reasons.append("REDUCTION_DEPTH_EXCEEDED")
    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Strictly read-only verification of optional ``ReviewGraph`` without mutating state."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise BoneReductionStepError("review_graph: expected exact ReviewGraph instance or None")
    try:
        rg_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise BoneReductionStepError("review_graph: malformed ReviewGraph state") from None
    if type(rg_dict) is not dict or not all(type(k) is str for k in rg_dict.keys()):
        raise BoneReductionStepError("review_graph: invalid ReviewGraph __dict__")
    if set(rg_dict.keys()) not in (_REVIEW_GRAPH_FIELDS, _REVIEW_GRAPH_LEGACY_FIELDS):
        raise BoneReductionStepError("review_graph: unexpected or missing ReviewGraph attributes")
    artifacts = rg_dict["a"]
    log_entries = rg_dict["_log_entries"] if "_log_entries" in rg_dict else rg_dict["log"]
    if type(artifacts) is not dict or type(log_entries) not in (list, _AUDIT_LOG_LIST_CLS):
        raise BoneReductionStepError("review_graph: malformed ReviewGraph containers")
    for k_art, art_obj in artifacts.items():
        if type(k_art) is not str or type(art_obj) is not _ARTIFACT_CLS:
            raise BoneReductionStepError("review_graph: invalid Artifact entry")
        try:
            art_dict = object.__getattribute__(art_obj, "__dict__")
        except AttributeError:
            raise BoneReductionStepError("review_graph: malformed Artifact state") from None
        if (
            type(art_dict) is not dict
            or not all(type(ak) is str for ak in art_dict.keys())
            or set(art_dict.keys()) != _ARTIFACT_FIELDS
        ):
            raise BoneReductionStepError("review_graph: invalid Artifact __dict__")
    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": int(len(log_entries)),
    }


def bone_reduction_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free,
    ``allow_nan=False`` JSON summary for :class:`ivn.bone_reduction_qc.BoneReductionQC`.

    Always enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates
    ``review_graph``.
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(case_tag, field_name="case_tag")
    except PhiF06GuardError as exc:
        raise BoneReductionStepError(str(exc)) from None

    rg_info = _inspect_review_graph_readonly(review_graph)

    # 1. Strict dataclass dict & type validation (blocks subclasses, @property shadowing, EvilStr keys, extra attrs).
    try:
        raw_qc = _VALIDATE_STRICT_DC(qc_result, _QC_FIELDS, label="qc_result", expected_type=_QC_CLS)
    except PhiF06GuardError as exc:
        raise BoneReductionStepError(str(exc)) from None

    # 2. Defense-in-depth class-level validate(), followed by full independent re-verification below.
    try:
        _QC_CLS.validate(qc_result)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise BoneReductionStepError("qc_result: failed class-level validation") from None

    # 3. Validate case_id, plane_id, and failure_reasons via canonical zero-echo guard.
    try:
        clean_case_id = _VALIDATE_CLEAN_ID(raw_qc["case_id"], field_name="case_id")
        clean_plane_id = _VALIDATE_CLEAN_ID(raw_qc["plane_id"], field_name="plane_id")
        reasons = _VALIDATE_CLOSED_REASONS(raw_qc["failure_reasons"], _ALLOWED_REASONS, field_name="failure_reasons")
    except PhiF06GuardError as exc:
        raise BoneReductionStepError(str(exc)) from None

    # 4. Validate thresholds dataclass independently from raw __dict__.
    thr_obj = raw_qc["thresholds"]
    try:
        raw_thr = _VALIDATE_STRICT_DC(thr_obj, _THR_FIELDS, label="thresholds", expected_type=_THR_CLS)
    except PhiF06GuardError as exc:
        raise BoneReductionStepError(str(exc)) from None
    try:
        _THR_CLS.validate(thr_obj)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise BoneReductionStepError("thresholds: failed class-level validation") from None

    thr_min_w = _exact_float(raw_thr["min_plateau_width_mm"], "thresholds.min_plateau_width_mm", allow_zero=False)
    thr_min_m = _exact_float(
        raw_thr["min_buccolingual_wall_margin_mm"], "thresholds.min_buccolingual_wall_margin_mm", allow_zero=True
    )
    thr_min_a = _exact_float(raw_thr["min_plateau_area_mm2"], "thresholds.min_plateau_area_mm2", allow_zero=False)
    thr_min_h = _exact_float(
        raw_thr["min_residual_bone_height_mm"], "thresholds.min_residual_bone_height_mm", allow_zero=False
    )
    thr_min_v = _exact_float(
        raw_thr["min_vital_structure_clearance_mm"], "thresholds.min_vital_structure_clearance_mm", allow_zero=True
    )
    thr_max_t = _exact_float(
        raw_thr["max_plane_occlusal_tilt_deg"], "thresholds.max_plane_occlusal_tilt_deg", allow_zero=True, max_abs=90.0
    )
    thr_max_d = _exact_float(
        raw_thr["max_bone_reduction_depth_mm"], "thresholds.max_bone_reduction_depth_mm", allow_zero=True
    )

    # 5. Governance markers, unit normals, tilt cross-check, counts, and status flags.
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise BoneReductionStepError("qc_result.evidence_tier: must be 'ESTIMATED'")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise BoneReductionStepError("qc_result.review_mode: must be 'draft_ai'")
    if type(raw_qc["requires_doctor_confirmation"]) is not bool or raw_qc["requires_doctor_confirmation"] is not True:
        raise BoneReductionStepError("qc_result.requires_doctor_confirmation: must be True")
    if type(raw_qc["phi_free"]) is not bool or raw_qc["phi_free"] is not True:
        raise BoneReductionStepError("qc_result.phi_free: must be True")

    n_cut = _check_unit_vec3(raw_qc["coronal_normal_lps"], "qc_result.coronal_normal_lps")
    n_occ = _check_unit_vec3(raw_qc["occlusal_normal_lps"], "qc_result.occlusal_normal_lps")
    tilt_deg = _exact_float(
        raw_qc["plane_occlusal_tilt_deg"], "qc_result.plane_occlusal_tilt_deg", allow_zero=True, max_abs=180.0
    )
    exp_tilt = _angle_deg_unit(n_cut, n_occ)
    if abs(tilt_deg - exp_tilt) > 1e-10:
        raise BoneReductionStepError("qc_result.plane_occlusal_tilt_deg: inconsistent with unit normals")

    topo_ok = raw_qc["mesh_topology_valid"]
    has_ix = raw_qc["has_plane_intersection"]
    passed_v = raw_qc["passed"]
    if type(topo_ok) is not bool or type(has_ix) is not bool or type(passed_v) is not bool:
        raise BoneReductionStepError("qc_result: status booleans must be exact bool")
    if not topo_ok and has_ix:
        raise BoneReductionStepError("qc_result: has_plane_intersection cannot be True when mesh_topology_valid is False")

    status = raw_qc["status"]
    if type(status) is not str or status not in _ALLOWED_STATUSES:
        raise BoneReductionStepError("qc_result.status: invalid QC status")

    n_faces = _exact_int(raw_qc["n_bone_faces"], "qc_result.n_bone_faces", min_value=4, max_value=_MAX_FACES_BOUND)
    n_sites = _exact_int(raw_qc["n_sites"], "qc_result.n_sites", min_value=1, max_value=_MAX_SITES_BOUND)
    n_vitals = _exact_int(raw_qc["n_vital_structures"], "qc_result.n_vital_structures", min_value=0, max_value=_MAX_VITALS_BOUND)
    n_loops = _exact_int(
        raw_qc["n_cross_section_loops"], "qc_result.n_cross_section_loops", min_value=0, max_value=_MAX_FACES_BOUND
    )

    site_items = raw_qc["site_metrics"]
    if type(site_items) is not tuple:
        raise BoneReductionStepError("qc_result.site_metrics: expected tuple")

    p_area: Optional[float] = raw_qc["plateau_area_mm2"]
    min_w: Optional[float] = raw_qc["min_plateau_width_mm"]
    min_m: Optional[float] = raw_qc["min_buccolingual_wall_margin_mm"]
    min_h: Optional[float] = raw_qc["min_residual_bone_height_mm"]
    max_d: Optional[float] = raw_qc["max_bone_reduction_depth_mm"]
    min_v: Optional[float] = raw_qc["min_vital_structure_clearance_mm"]

    sites_payload: List[Dict[str, Any]] = []
    cls_min_w: Optional[float] = None
    cls_min_m: Optional[float] = None
    cls_min_h: Optional[float] = None
    cls_max_d: Optional[float] = None
    cls_min_v: Optional[float] = None
    if not topo_ok or not has_ix:
        if n_loops != 0 or len(site_items) != 0:
            raise BoneReductionStepError("qc_result: loops and site_metrics must be empty without valid intersection")
        if any(x is not None for x in (p_area, min_w, min_m, min_h, max_d, min_v)):
            raise BoneReductionStepError("qc_result: metrics must be None without valid intersection")
    else:
        if n_loops < 1 or n_loops > n_faces // 3 or len(site_items) != n_sites:
            raise BoneReductionStepError("qc_result: invalid loop or site_metrics count")
        p_area = _exact_float(p_area, "qc_result.plateau_area_mm2", allow_zero=False)
        min_w = _exact_float(min_w, "qc_result.min_plateau_width_mm", allow_zero=True)
        min_m = _exact_float(min_m, "qc_result.min_buccolingual_wall_margin_mm", allow_negative=True, allow_zero=True)
        min_h = _exact_float(min_h, "qc_result.min_residual_bone_height_mm", allow_zero=True)
        max_d = _exact_float(max_d, "qc_result.max_bone_reduction_depth_mm", allow_zero=True)
        if n_vitals == 0:
            if min_v is not None:
                raise BoneReductionStepError("qc_result.min_vital_structure_clearance_mm: must be None when n_vital_structures == 0")
        else:
            min_v = _exact_float(min_v, "qc_result.min_vital_structure_clearance_mm", allow_negative=True, allow_zero=True)

        seen_site_keys: set[str] = set()
        site_ids_order: List[str] = []
        widths: List[float] = []
        margins: List[float] = []
        margins_capped: List[float] = []
        res_hs: List[float] = []
        red_ds: List[float] = []
        v_clrs: List[float] = []

        for idx_s, s_obj in enumerate(site_items):
            try:
                raw_s = _VALIDATE_STRICT_DC(s_obj, _SITE_FIELDS, label=f"site_metrics[{idx_s}]", expected_type=_SITE_CLS)
                clean_sid = _VALIDATE_CLEAN_ID(raw_s["site_id"], field_name=f"site_metrics[{idx_s}].site_id")
            except PhiF06GuardError as exc:
                raise BoneReductionStepError(str(exc)) from None
            sk = _NORMALIZE("NFKC", clean_sid).casefold()
            if sk in seen_site_keys:
                raise BoneReductionStepError("site_metrics: duplicate site_id")
            seen_site_keys.add(sk)
            site_ids_order.append(clean_sid)

            s_diam = _exact_float(
                raw_s["planned_implant_diameter_mm"], f"site_metrics[{idx_s}].planned_implant_diameter_mm", allow_zero=False, max_abs=50.0
            )
            s_len = _exact_float(
                raw_s["planned_implant_length_mm"], f"site_metrics[{idx_s}].planned_implant_length_mm", allow_zero=False, max_abs=100.0
            )
            s_w = _exact_float(raw_s["plateau_width_mm"], f"site_metrics[{idx_s}].plateau_width_mm", allow_zero=True)
            s_m = _exact_float(
                raw_s["buccolingual_wall_margin_mm"],
                f"site_metrics[{idx_s}].buccolingual_wall_margin_mm",
                allow_negative=True,
                allow_zero=True,
            )
            s_h = _exact_float(raw_s["residual_bone_height_mm"], f"site_metrics[{idx_s}].residual_bone_height_mm", allow_zero=True)
            s_d = _exact_float(raw_s["bone_reduction_depth_mm"], f"site_metrics[{idx_s}].bone_reduction_depth_mm", allow_zero=True)
            s_v_raw = raw_s["vital_structure_clearance_mm"]
            s_v: Optional[float]
            if n_vitals == 0:
                if s_v_raw is not None:
                    raise BoneReductionStepError("site_metrics: vital_structure_clearance_mm must be None when n_vital_structures == 0")
                s_v = None
            else:
                s_v = _exact_float(
                    s_v_raw,
                    f"site_metrics[{idx_s}].vital_structure_clearance_mm",
                    allow_negative=True,
                    allow_zero=True,
                )
                v_clrs.append(s_v)

            if s_m > 0.5 * (s_w - s_diam):
                raise BoneReductionStepError("site_metrics: buccolingual_wall_margin_mm exceeds geometric half-width bound")
            if s_w == 0.0 and s_h > 0.0:
                raise BoneReductionStepError("site_metrics: residual_bone_height_mm must be 0.0 when plateau_width_mm == 0.0")

            widths.append(s_w)
            margins.append(s_m)
            margins_capped.append(min(s_m, 0.5 * (s_w - s_diam)))
            res_hs.append(s_h)
            red_ds.append(s_d)
            sites_payload.append(
                {
                    "site_id": clean_sid,
                    "planned_implant_diameter_mm": s_diam,
                    "planned_implant_length_mm": s_len,
                    "plateau_width_mm": s_w,
                    "buccolingual_wall_margin_mm": s_m,
                    "residual_bone_height_mm": s_h,
                    "bone_reduction_depth_mm": s_d,
                    "vital_structure_clearance_mm": s_v,
                }
            )

        if site_ids_order != sorted(site_ids_order):
            raise BoneReductionStepError("site_metrics: must be canonically sorted by site_id")

        exp_min_w = min(widths)
        exp_min_m = min(margins)
        exp_min_m_capped = min(margins_capped)
        exp_min_h = min(res_hs)
        exp_max_d = max(red_ds)
        if abs(min_w - exp_min_w) > 1e-12:
            raise BoneReductionStepError("qc_result.min_plateau_width_mm: inconsistent with site_metrics")
        if abs(min_m - exp_min_m) > 1e-12:
            raise BoneReductionStepError("qc_result.min_buccolingual_wall_margin_mm: inconsistent with site_metrics")
        if abs(min_h - exp_min_h) > 1e-12:
            raise BoneReductionStepError("qc_result.min_residual_bone_height_mm: inconsistent with site_metrics")
        # Wave19 P1 BR-1: aggregate depth also covers every cut-component bone vertex -> it may exceed
        # the per-site ray maximum but never fall below it; classify on the larger value (fail closed).
        if max_d < exp_max_d - 1e-12:
            raise BoneReductionStepError("qc_result.max_bone_reduction_depth_mm: inconsistent with site_metrics")
        cls_min_w = exp_min_w
        cls_min_m = exp_min_m_capped
        cls_min_h = exp_min_h
        cls_max_d = max(max_d, exp_max_d)
        if n_vitals > 0:
            assert min_v is not None
            exp_min_v = min(v_clrs)
            if abs(min_v - exp_min_v) > 1e-12:
                raise BoneReductionStepError("qc_result.min_vital_structure_clearance_mm: inconsistent with site_metrics")
            cls_min_v = exp_min_v

    exp_reasons, exp_status, exp_passed = _recompute_expected(
        mesh_topology_valid=topo_ok,
        has_plane_intersection=has_ix,
        n_vital_structures=n_vitals,
        plateau_area=p_area,
        min_width=cls_min_w,
        min_margin=cls_min_m,
        min_res_h=cls_min_h,
        max_red_d=cls_max_d,
        min_v_clr=cls_min_v,
        tilt_deg=exp_tilt,
        thr_min_w=thr_min_w,
        thr_min_m=thr_min_m,
        thr_min_a=thr_min_a,
        thr_min_h=thr_min_h,
        thr_min_v=thr_min_v,
        thr_max_t=thr_max_t,
        thr_max_d=thr_max_d,
    )
    if reasons != exp_reasons or status != exp_status or passed_v != exp_passed:
        raise BoneReductionStepError("qc_result: status, passed, or failure_reasons inconsistent with metrics")

    payload: Dict[str, Any] = {
        "schema_version": "v2_143.bone_reduction_qc.v1",
        "case_tag": clean_case_tag,
        "case_id": clean_case_id,
        "plane_id": clean_plane_id,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "status": status,
        "passed": passed_v,
        "failure_reasons": list(reasons),
        "mesh_topology_valid": topo_ok,
        "has_plane_intersection": has_ix,
        "n_bone_faces": n_faces,
        "n_sites": n_sites,
        "n_vital_structures": n_vitals,
        "n_cross_section_loops": n_loops,
        "plane_occlusal_tilt_deg": tilt_deg,
        "coronal_normal_lps": [n_cut[0], n_cut[1], n_cut[2]],
        "occlusal_normal_lps": [n_occ[0], n_occ[1], n_occ[2]],
        "metrics": {
            "plateau_area_mm2": p_area,
            "min_plateau_width_mm": min_w,
            "min_buccolingual_wall_margin_mm": min_m,
            "min_residual_bone_height_mm": min_h,
            "max_bone_reduction_depth_mm": max_d,
            "min_vital_structure_clearance_mm": min_v,
        },
        "thresholds": {
            "min_plateau_width_mm": thr_min_w,
            "min_buccolingual_wall_margin_mm": thr_min_m,
            "min_plateau_area_mm2": thr_min_a,
            "min_residual_bone_height_mm": thr_min_h,
            "min_vital_structure_clearance_mm": thr_min_v,
            "max_plane_occlusal_tilt_deg": thr_max_t,
            "max_bone_reduction_depth_mm": thr_max_d,
        },
        "sites": sites_payload,
        "review_graph": rg_info,
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(payload)
        _JSON_DUMPS(payload, allow_nan=False)
    except (PhiF06GuardError, ValueError, TypeError) as exc:
        raise BoneReductionStepError(f"payload: serialization or PHI/F06 check failed ({type(exc).__name__})") from None

    return payload
