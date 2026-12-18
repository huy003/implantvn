"""V2-151: Chairside Slicer logic wrapper for Planned-vs-Actual 3D Guided Implant
Placement Accuracy Deviation, Vertical Depth Error & Anti-Rotation Clocking-Roll QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Security & governance invariants:
- Strictly read-only: NEVER mutates ``ReviewGraph`` (no transitions, versions, or log entries)
  and rejects spoofed ``EvilStr`` keys inside ``ReviewGraph.__dict__`` / ``artifacts``.
- Monkeypatch-proof: captures private class/guard/stdlib bindings at import time and
  independently recomputes EVERY per-site kinematic metric directly from persisted
  ``ImplantPlacementPairSpec`` coordinates, every cohort ``mean``/``rms``/``max``,
  NFC/NFD/NFKC site-ID uniqueness, and canonical failure codes without trusting ``.validate()``.
- Reuses the placement identifier check and canonical ``ivn.phi_f06_guard`` payload checks
  with strict zero-echo failure semantics and ``allow_nan=False`` JSON serialization.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json as _json_mod
import math as _math_mod
import unicodedata as _unicodedata_mod
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.placement_deviation_qc import (
    PLACEMENT_DEVIATION_ALLOWED_FAILURE_REASONS as _ALLOWED_REASONS,
    PLACEMENT_DEVIATION_ALLOWED_STATUSES as _ALLOWED_STATUSES,
    PLACEMENT_DEVIATION_ALLOWED_SYMMETRY_FOLDS as _ALLOWED_FOLDS,
    ImplantPlacementPairSpec as _PAIR_CLS,
    PlacementDeviationQC as _QC_CLS,
    PlacementDeviationQCError as _QC_ERROR_CLS,
    PlacementDeviationThresholds as _THR_CLS,
    SitePlacementDeviation as _SITE_CLS,
    _validate_placement_identifier as _VALIDATE_CLEAN_ID,
)
from ivn.review import (
    Artifact as _ARTIFACT_CLS,
    ReviewGraph as _REVIEW_GRAPH_CLS,
    _AuditLogList as _AUDIT_LOG_LIST_CLS,
)

__all__ = [
    "PlacementDeviationStepError",
    "placement_deviation_diagnostics",
]

# Private module-load bindings for full monkeypatch resilience.
_JSON_DUMPS = _json_mod.dumps
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_ATAN2 = _math_mod.atan2
_DEGREES = _math_mod.degrees
_SQRT = _math_mod.sqrt
_FMOD = _math_mod.fmod
_FSUM = _math_mod.fsum
_NORMALIZE = _unicodedata_mod.normalize

_VALIDATE_CLEAN_PAYLOAD = validate_clean_nested_payload
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons

_PAIR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_PAIR_CLS))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_THR_CLS))
_SITE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_SITE_CLS))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_QC_CLS))

_GRAPH_FIELDS = frozenset({
    "a", "_events", "_log_entries", "_artifact_specs", "_chain_bindings",
    "_retired_decision_seals", "_version_bump_ns", "_graph_nonce",
})
_RG_DICT_DESC = _REVIEW_GRAPH_CLS.__dict__.get("__dict__")
_LOG_PROPERTY = _REVIEW_GRAPH_CLS.__dict__.get("log")
_LOG_DICT_DESC = _AUDIT_LOG_LIST_CLS.__dict__.get("__dict__")
_LOG_ITER = _AUDIT_LOG_LIST_CLS.__dict__.get("__iter__")
_LOG_LEN = _AUDIT_LOG_LIST_CLS.__dict__.get("__len__")
_LOG_GETATTR = _AUDIT_LOG_LIST_CLS.__dict__.get("__getattribute__")
_LOG_HOOKS = (
    ("__iter__", _LOG_ITER), ("__len__", _LOG_LEN), ("__getattribute__", _LOG_GETATTR),
)

_MAX_SITES: int = 256
_MAX_COORD_MM: float = 1e9
_MAX_METRIC_MM: float = 1e9
_MIN_IMPLANT_LEN_MM: float = 1e-6
_UNIT_NORM_TOL: float = 1e-6
_ORTHO_TOL: float = 1e-6
_CROSS_EPS = 1e-12  # Unit axes, numerical resolution of the rotation plane.
_BOUNDARY_REL_TOL: float = 1e-9
_METRIC_MATCH_REL_TOL: float = 1e-9


class PlacementDeviationStepError(ValueError):
    """Fail-closed error raised by the chairside placement deviation QC wrapper."""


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
    max_abs: float = _MAX_METRIC_MM,
) -> float:
    if type(value) is not float:
        raise PlacementDeviationStepError(f"{name}: expected exact plain float")
    if not _ISFINITE(value) or abs(value) > max_abs:
        raise PlacementDeviationStepError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise PlacementDeviationStepError(f"{name}: float out of valid domain")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_value: int = 0, max_value: int = _MAX_SITES) -> int:
    if type(value) is not int:
        raise PlacementDeviationStepError(f"{name}: expected exact plain int")
    if value < min_value or value > max_value:
        raise PlacementDeviationStepError(f"{name}: integer out of valid range")
    return value


def _exact_vec3(value: Any, name: str, *, max_abs: float = _MAX_COORD_MM) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise PlacementDeviationStepError(f"{name}: expected 3-tuple of exact plain floats")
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


def _normalize_scaled(x: float, y: float, z: float, name: str) -> Tuple[float, float, float]:
    m = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(m) or m == 0.0:
        raise PlacementDeviationStepError(f"{name}: zero-length vector")
    sx, sy, sz = x / m, y / m, z / m
    sn = _HYPOT(sx, sy, sz)
    if not _ISFINITE(sn) or sn <= 0.0:
        raise PlacementDeviationStepError(f"{name}: non-finite norm")
    return (sx / sn, sy / sn, sz / sn)


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _safe_mean(values: Sequence[float]) -> float:
    out = _FSUM(values) / float(len(values))
    if not _ISFINITE(out):
        raise PlacementDeviationStepError("non-finite cohort mean")
    return 0.0 if out == 0.0 else out


def _safe_rms(values: Sequence[float]) -> float:
    m = max(abs(v) for v in values)
    if m == 0.0:
        return 0.0
    if not _ISFINITE(m):
        raise PlacementDeviationStepError("non-finite cohort RMS")
    out = m * _SQRT(_FSUM((v / m) ** 2 for v in values) / float(len(values)))
    if not _ISFINITE(out):
        raise PlacementDeviationStepError("overflow computing cohort RMS")
    return 0.0 if out == 0.0 else out


def _recompute_site_from_raw_spec(raw_spec: Dict[str, Any], label: str) -> Tuple[
    str, int,
    float, float, float, float, float, float, float, float, float, float, float, Optional[float]
]:
    try:
        sid = _VALIDATE_CLEAN_ID(raw_spec["site_id"], field_name=f"{label}.site_id")
    except PhiF06GuardError as exc:
        raise PlacementDeviationStepError(str(exc)) from None

    p_cor = _exact_vec3(raw_spec["planned_coronal_lps"], f"{label}.planned_coronal_lps")
    p_ap = _exact_vec3(raw_spec["planned_apical_lps"], f"{label}.planned_apical_lps")
    a_cor = _exact_vec3(raw_spec["actual_coronal_lps"], f"{label}.actual_coronal_lps")
    a_ap = _exact_vec3(raw_spec["actual_apical_lps"], f"{label}.actual_apical_lps")

    vp = _sub3(p_ap, p_cor)
    va = _sub3(a_ap, a_cor)
    len_p = _scaled_norm3(*vp)
    len_a = _scaled_norm3(*va)
    if not (_ISFINITE(len_p) and _ISFINITE(len_a)) or len_p < _MIN_IMPLANT_LEN_MM or len_a < _MIN_IMPLANT_LEN_MM:
        raise PlacementDeviationStepError(f"{label}: degenerate implant length")
    u_plan = _normalize_scaled(*vp, f"{label}.planned_axis")
    u_act = _normalize_scaled(*va, f"{label}.actual_axis")

    fold = raw_spec["symmetry_fold"]
    if type(fold) is not int or fold not in _ALLOWED_FOLDS:
        raise PlacementDeviationStepError(f"{label}.symmetry_fold: invalid symmetry fold")

    p_idx_raw = raw_spec["planned_index_dir_lps"]
    a_idx_raw = raw_spec["actual_index_dir_lps"]
    if (p_idx_raw is None) != (a_idx_raw is None):
        raise PlacementDeviationStepError(f"{label}: mismatched index directions")

    clocking_deg: Optional[float] = None
    dot_u = _dot3(u_plan, u_act)
    cross_u = _cross3(u_plan, u_act)
    sin_u = _scaled_norm3(*cross_u)
    if p_idx_raw is not None and a_idx_raw is not None:
        idx_p = _exact_vec3(p_idx_raw, f"{label}.planned_index_dir_lps", max_abs=2.0)
        idx_a = _exact_vec3(a_idx_raw, f"{label}.actual_index_dir_lps", max_abs=2.0)
        if abs(_scaled_norm3(*idx_p) - 1.0) > _UNIT_NORM_TOL or abs(_scaled_norm3(*idx_a) - 1.0) > _UNIT_NORM_TOL:
            raise PlacementDeviationStepError(f"{label}: index direction not unit length")
        if abs(_dot3(idx_p, u_plan)) > _ORTHO_TOL or abs(_dot3(idx_a, u_act)) > _ORTHO_TOL:
            raise PlacementDeviationStepError(f"{label}: index direction not orthogonal to axis")
        # Rodrigues about the unit cross product avoids division by 1 + cos
        # near 180 degrees. Only parallel axes have a unique zero-tilt limit.
        idx_trans = None
        if sin_u > _CROSS_EPS:
            axis = tuple(v / sin_u for v in cross_u)
            tangent = _cross3(axis, idx_p)
            axial = (1.0 - dot_u) * _dot3(axis, idx_p)
            rotated = tuple(dot_u * idx_p[i] + sin_u * tangent[i] + axial * axis[i] for i in range(3))
            idx_trans = _normalize_scaled(*rotated, f"{label}.transported_index_dir")
        elif dot_u > 0.0:
            idx_trans = idx_p
        if idx_trans is not None:
            raw_roll = _DEGREES(_ATAN2(_scaled_norm3(*_cross3(idx_trans, idx_a)), _dot3(idx_trans, idx_a)))
            period = 360.0 / float(fold)
            rem = _FMOD(abs(raw_roll), period)
            folded = min(rem, period - rem)
            clocking_deg = 0.0 if folded <= 1e-13 else folded

    d_cor = _sub3(a_cor, p_cor)
    cor_3d = _scaled_norm3(*d_cor)
    dot_cor_u = _dot3(d_cor, u_plan)
    signed_depth = -dot_cor_u
    shallow_mm = max(0.0, signed_depth)
    overdrill_mm = max(0.0, -signed_depth)
    cor_lat = _scaled_norm3(
        d_cor[0] - dot_cor_u * u_plan[0],
        d_cor[1] - dot_cor_u * u_plan[1],
        d_cor[2] - dot_cor_u * u_plan[2],
    )

    d_ap = _sub3(a_ap, p_ap)
    ap_3d = _scaled_norm3(*d_ap)
    dot_ap_u = _dot3(d_ap, u_plan)
    ap_lat = _scaled_norm3(
        d_ap[0] - dot_ap_u * u_plan[0],
        d_ap[1] - dot_ap_u * u_plan[1],
        d_ap[2] - dot_ap_u * u_plan[2],
    )

    ang_deg = _DEGREES(_ATAN2(sin_u, dot_u))
    len_disc = abs(len_a - len_p)
    return (
        sid, fold,
        len_p, len_a, len_disc,
        cor_3d, cor_lat, signed_depth, shallow_mm, overdrill_mm,
        ap_3d, ap_lat, ang_deg, clocking_deg,
    )


def _inspect_review_graph_readonly(review_graph: Any) -> Dict[str, Any]:
    """Strictly read-only verification of optional ``ReviewGraph`` without mutating state."""
    if review_graph is None:
        return {"attached": False, "mutated": False}
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise PlacementDeviationStepError("review_graph: expected exact ReviewGraph instance or None")
    # Check descriptors before even reading __dict__ through object.__getattribute__.
    schema = _REVIEW_GRAPH_CLS.__dict__
    if (
        schema.get("__dict__") is not _RG_DICT_DESC
        or schema.get("log") is not _LOG_PROPERTY
        or type(_LOG_PROPERTY) is not property
        or any(
            "__getattribute__" in cls.__dict__ or any(k in cls.__dict__ for k in _GRAPH_FIELDS)
            for cls in _REVIEW_GRAPH_CLS.__mro__[:-1]
        )
    ):
        raise PlacementDeviationStepError("review_graph: invalid ReviewGraph descriptor")
    try:
        rg_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise PlacementDeviationStepError("review_graph: malformed ReviewGraph state") from None
    if type(rg_dict) is not dict or not all(type(k) is str for k in rg_dict.keys()):
        raise PlacementDeviationStepError("review_graph: invalid ReviewGraph __dict__")
    if rg_dict.keys() != _GRAPH_FIELDS:
        raise PlacementDeviationStepError("review_graph: unexpected ReviewGraph schema")
    artifacts = rg_dict["a"]
    log_entries = rg_dict["_log_entries"]
    if type(artifacts) is not dict or type(log_entries) is not _AUDIT_LOG_LIST_CLS:
        raise PlacementDeviationStepError("review_graph: malformed ReviewGraph containers")
    # PythonSlicer 3.9 defines __getattribute__ on list itself.
    for cls in _AUDIT_LOG_LIST_CLS.__mro__:
        if cls is object or cls is list:
            continue
        namespace = cls.__dict__
        if (
            "_owner" in namespace
            or namespace.get("__dict__") is not _LOG_DICT_DESC
            or any(
                namespace.get(name) is not pinned or (pinned is None and name in namespace)
                for name, pinned in _LOG_HOOKS
            )
        ):
            raise PlacementDeviationStepError("review_graph: invalid audit log descriptor")
    log_state = object.__getattribute__(log_entries, "__dict__")
    if (
        type(log_state) is not dict
        or not all(type(k) is str for k in log_state.keys())
        or set(log_state.keys()) != {"_owner"}
    ):
        raise PlacementDeviationStepError("review_graph: invalid audit log state")
    if log_state["_owner"] is not review_graph:
        raise PlacementDeviationStepError("review_graph: invalid audit log owner")
    events = rg_dict["_events"]
    if type(events) is not list:
        raise PlacementDeviationStepError("review_graph: invalid event storage")
    for records in (events, list.__iter__(log_entries)):
        for record in records:
            if type(record) is not dict or any(type(key) is not str for key in record):
                raise PlacementDeviationStepError("review_graph: malformed audit record")
    for k_art, art_obj in artifacts.items():
        if type(k_art) is not str or type(art_obj) is not _ARTIFACT_CLS:
            raise PlacementDeviationStepError("review_graph: invalid Artifact entry")
        try:
            art_dict = object.__getattribute__(art_obj, "__dict__")
        except AttributeError:
            raise PlacementDeviationStepError("review_graph: malformed Artifact state") from None
        if type(art_dict) is not dict or not all(type(ak) is str for ak in art_dict.keys()):
            raise PlacementDeviationStepError("review_graph: invalid Artifact __dict__")
    return {
        "attached": True,
        "mutated": False,
        "n_artifacts": int(len(artifacts)),
        "n_log_entries": list.__len__(log_entries),
    }


def placement_deviation_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free,
    ``allow_nan=False`` JSON summary for :class:`ivn.placement_deviation_qc.PlacementDeviationQC`.

    Always sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates
    ``review_graph``.
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(case_tag, field_name="case_tag")
    except PhiF06GuardError as exc:
        raise PlacementDeviationStepError(str(exc)) from None

    rg_info = _inspect_review_graph_readonly(review_graph)

    try:
        raw_qc = _VALIDATE_STRICT_DC(qc_result, _QC_FIELDS, label="qc_result", expected_type=_QC_CLS)
    except PhiF06GuardError as exc:
        raise PlacementDeviationStepError(str(exc)) from None

    # Defense-in-depth class-level validate(), followed by complete independent recomputation below.
    try:
        _QC_CLS.validate(qc_result)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise PlacementDeviationStepError("qc_result: failed class-level validation") from None

    try:
        clean_case_id = _VALIDATE_CLEAN_ID(raw_qc["case_id"], field_name="case_id")
        reasons = _VALIDATE_CLOSED_REASONS(raw_qc["failure_reasons"], _ALLOWED_REASONS, field_name="failure_reasons")
    except PhiF06GuardError as exc:
        raise PlacementDeviationStepError(str(exc)) from None

    # Independent thresholds verification.
    thr_obj = raw_qc["thresholds"]
    try:
        raw_thr = _VALIDATE_STRICT_DC(thr_obj, _THR_FIELDS, label="thresholds", expected_type=_THR_CLS)
    except PhiF06GuardError as exc:
        raise PlacementDeviationStepError(str(exc)) from None
    try:
        _THR_CLS.validate(thr_obj)
    except (_QC_ERROR_CLS, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise PlacementDeviationStepError("thresholds: failed class-level validation") from None

    thr_c3 = _exact_float(raw_thr["max_coronal_3d_mm"], "thresholds.max_coronal_3d_mm")
    thr_cl = _exact_float(raw_thr["max_coronal_lateral_mm"], "thresholds.max_coronal_lateral_mm")
    thr_a3 = _exact_float(raw_thr["max_apical_3d_mm"], "thresholds.max_apical_3d_mm")
    thr_al = _exact_float(raw_thr["max_apical_lateral_mm"], "thresholds.max_apical_lateral_mm")
    thr_sh = _exact_float(raw_thr["max_shallow_depth_mm"], "thresholds.max_shallow_depth_mm")
    thr_od = _exact_float(raw_thr["max_overdrill_depth_mm"], "thresholds.max_overdrill_depth_mm")
    thr_ang = _exact_float(raw_thr["max_angular_deviation_deg"], "thresholds.max_angular_deviation_deg", max_abs=180.0)
    thr_clk = _exact_float(raw_thr["max_clocking_roll_deg"], "thresholds.max_clocking_roll_deg", max_abs=180.0)
    thr_ld = _exact_float(raw_thr["max_length_discrepancy_mm"], "thresholds.max_length_discrepancy_mm")

    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise PlacementDeviationStepError("qc_result.evidence_tier: must be 'ESTIMATED'")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise PlacementDeviationStepError("qc_result.review_mode: must be 'draft_ai'")
    if type(raw_qc["requires_doctor_confirmation"]) is not bool or raw_qc["requires_doctor_confirmation"] is not True:
        raise PlacementDeviationStepError("qc_result.requires_doctor_confirmation: must be True")
    if type(raw_qc["phi_free"]) is not bool or raw_qc["phi_free"] is not True:
        raise PlacementDeviationStepError("qc_result.phi_free: must be True")

    n_sites = _exact_int(raw_qc["n_sites"], "qc_result.n_sites", min_value=1, max_value=_MAX_SITES)
    n_clk = _exact_int(raw_qc["n_clocking_evaluated_sites"], "qc_result.n_clocking_evaluated_sites", min_value=0, max_value=n_sites)

    site_items = raw_qc["site_results"]
    if type(site_items) is not tuple or len(site_items) != n_sites:
        raise PlacementDeviationStepError("qc_result.site_results: expected tuple of length n_sites")

    seen_keys: set[str] = set()
    site_ids_order: List[str] = []
    c3_l: List[float] = []
    cl_l: List[float] = []
    a3_l: List[float] = []
    al_l: List[float] = []
    sd_l: List[float] = []
    sh_l: List[float] = []
    od_l: List[float] = []
    ang_l: List[float] = []
    clk_l: List[float] = []
    ld_l: List[float] = []
    sites_payload: List[Dict[str, Any]] = []
    missing_index = ambiguous_transport = False

    for idx, s_obj in enumerate(site_items):
        lbl = f"site_results[{idx}]"
        try:
            raw_s = _VALIDATE_STRICT_DC(s_obj, _SITE_FIELDS, label=lbl, expected_type=_SITE_CLS)
            spec_obj = raw_s["spec"]
            raw_spec = _VALIDATE_STRICT_DC(spec_obj, _PAIR_FIELDS, label=f"{lbl}.spec", expected_type=_PAIR_CLS)
            got_sid = _VALIDATE_CLEAN_ID(raw_s["site_id"], field_name=f"{lbl}.site_id")
        except PhiF06GuardError as exc:
            raise PlacementDeviationStepError(str(exc)) from None

        (
            exp_sid, fold,
            exp_lp, exp_la, exp_ld,
            exp_c3, exp_cl, exp_sd, exp_sh, exp_od,
            exp_a3, exp_al, exp_ang, exp_clk,
        ) = _recompute_site_from_raw_spec(raw_spec, f"{lbl}.spec")

        if got_sid != exp_sid:
            raise PlacementDeviationStepError(f"{lbl}.site_id: inconsistent with persisted spec")
        dk = _canonical_dup_key(exp_sid)
        if dk in seen_keys:
            raise PlacementDeviationStepError("site_results: duplicate site_id detected (NFC/NFD/NFKC)")
        seen_keys.add(dk)
        site_ids_order.append(exp_sid)

        for fname, exp_v, allow_neg, max_abs in (
            ("planned_length_mm", exp_lp, False, _MAX_METRIC_MM),
            ("actual_length_mm", exp_la, False, _MAX_METRIC_MM),
            ("length_discrepancy_mm", exp_ld, False, _MAX_METRIC_MM),
            ("coronal_3d_mm", exp_c3, False, _MAX_METRIC_MM),
            ("coronal_lateral_mm", exp_cl, False, _MAX_METRIC_MM),
            ("signed_depth_error_mm", exp_sd, True, _MAX_METRIC_MM),
            ("shallow_depth_mm", exp_sh, False, _MAX_METRIC_MM),
            ("overdrill_depth_mm", exp_od, False, _MAX_METRIC_MM),
            ("apical_3d_mm", exp_a3, False, _MAX_METRIC_MM),
            ("apical_lateral_mm", exp_al, False, _MAX_METRIC_MM),
            ("angular_deviation_deg", exp_ang, False, 180.0),
        ):
            got_v = _exact_float(raw_s[fname], f"{lbl}.{fname}", allow_negative=allow_neg, allow_zero=True, max_abs=max_abs)
            if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
                raise PlacementDeviationStepError(f"{lbl}.{fname}: tampered or inconsistent with spec")

        clk_raw = raw_s["clocking_roll_deg"]
        if exp_clk is None:
            if raw_spec["planned_index_dir_lps"] is None:
                missing_index = True
            else:
                ambiguous_transport = True
            if clk_raw is not None:
                raise PlacementDeviationStepError(f"{lbl}.clocking_roll_deg: must be None")
        else:
            got_clk = _exact_float(clk_raw, f"{lbl}.clocking_roll_deg", allow_zero=True, max_abs=180.0)
            if abs(got_clk - exp_clk) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_clk)):
                raise PlacementDeviationStepError(f"{lbl}.clocking_roll_deg: tampered or inconsistent with spec")
            clk_l.append(exp_clk)

        c3_l.append(exp_c3)
        cl_l.append(exp_cl)
        a3_l.append(exp_a3)
        al_l.append(exp_al)
        sd_l.append(exp_sd)
        sh_l.append(exp_sh)
        od_l.append(exp_od)
        ang_l.append(exp_ang)
        ld_l.append(exp_ld)
        sites_payload.append(
            {
                "site_id": exp_sid,
                "symmetry_fold": fold,
                "planned_length_mm": exp_lp,
                "actual_length_mm": exp_la,
                "length_discrepancy_mm": exp_ld,
                "coronal_3d_mm": exp_c3,
                "coronal_lateral_mm": exp_cl,
                "signed_depth_error_mm": exp_sd,
                "shallow_depth_mm": exp_sh,
                "overdrill_depth_mm": exp_od,
                "apical_3d_mm": exp_a3,
                "apical_lateral_mm": exp_al,
                "angular_deviation_deg": exp_ang,
                "clocking_roll_deg": exp_clk,
            }
        )

    if site_ids_order != sorted(site_ids_order):
        raise PlacementDeviationStepError("qc_result.site_results: must be canonically sorted by site_id")
    if len(clk_l) != n_clk:
        raise PlacementDeviationStepError("qc_result.n_clocking_evaluated_sites: inconsistent with site_results")

    exp_aggs = {
        "mean_coronal_3d_mm": (_safe_mean(c3_l), False, _MAX_METRIC_MM),
        "rms_coronal_3d_mm": (_safe_rms(c3_l), False, _MAX_METRIC_MM),
        "max_coronal_3d_mm": (max(c3_l), False, _MAX_METRIC_MM),
        "mean_coronal_lateral_mm": (_safe_mean(cl_l), False, _MAX_METRIC_MM),
        "rms_coronal_lateral_mm": (_safe_rms(cl_l), False, _MAX_METRIC_MM),
        "max_coronal_lateral_mm": (max(cl_l), False, _MAX_METRIC_MM),
        "mean_apical_3d_mm": (_safe_mean(a3_l), False, _MAX_METRIC_MM),
        "rms_apical_3d_mm": (_safe_rms(a3_l), False, _MAX_METRIC_MM),
        "max_apical_3d_mm": (max(a3_l), False, _MAX_METRIC_MM),
        "mean_apical_lateral_mm": (_safe_mean(al_l), False, _MAX_METRIC_MM),
        "rms_apical_lateral_mm": (_safe_rms(al_l), False, _MAX_METRIC_MM),
        "max_apical_lateral_mm": (max(al_l), False, _MAX_METRIC_MM),
        "mean_signed_depth_error_mm": (_safe_mean(sd_l), True, _MAX_METRIC_MM),
        "rms_depth_error_mm": (_safe_rms(sd_l), False, _MAX_METRIC_MM),
        "max_shallow_depth_mm": (max(sh_l), False, _MAX_METRIC_MM),
        "max_overdrill_depth_mm": (max(od_l), False, _MAX_METRIC_MM),
        "mean_angular_deviation_deg": (_safe_mean(ang_l), False, 180.0),
        "rms_angular_deviation_deg": (_safe_rms(ang_l), False, 180.0),
        "max_angular_deviation_deg": (max(ang_l), False, 180.0),
        "max_length_discrepancy_mm": (max(ld_l), False, _MAX_METRIC_MM),
    }
    for fname, (exp_v, allow_neg, max_abs) in exp_aggs.items():
        got_v = _exact_float(raw_qc[fname], f"qc_result.{fname}", allow_negative=allow_neg, allow_zero=True, max_abs=max_abs)
        if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
            raise PlacementDeviationStepError(f"qc_result.{fname}: tampered or inconsistent with site_results")

    mean_clk: Optional[float]
    rms_clk: Optional[float]
    max_clk: Optional[float]
    if n_clk == 0:
        if (
            raw_qc["mean_clocking_roll_deg"] is not None
            or raw_qc["rms_clocking_roll_deg"] is not None
            or raw_qc["max_clocking_roll_deg"] is not None
        ):
            raise PlacementDeviationStepError("qc_result: clocking aggregates must be None when n_clocking_evaluated_sites == 0")
        mean_clk = rms_clk = max_clk = None
    else:
        mean_clk = _safe_mean(clk_l)
        rms_clk = _safe_rms(clk_l)
        max_clk = max(clk_l)
        for fname, exp_v in (
            ("mean_clocking_roll_deg", mean_clk),
            ("rms_clocking_roll_deg", rms_clk),
            ("max_clocking_roll_deg", max_clk),
        ):
            got_v = _exact_float(raw_qc[fname], f"qc_result.{fname}", allow_zero=True, max_abs=180.0)
            if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
                raise PlacementDeviationStepError(f"qc_result.{fname}: tampered or inconsistent with site_results")

    exp_reasons_list: List[str] = []
    if max(c3_l) > thr_c3 + _boundary_tol(thr_c3):
        exp_reasons_list.append("CORONAL_3D_DEVIATION_EXCEEDED")
    if max(cl_l) > thr_cl + _boundary_tol(thr_cl):
        exp_reasons_list.append("CORONAL_LATERAL_DEVIATION_EXCEEDED")
    if max(a3_l) > thr_a3 + _boundary_tol(thr_a3):
        exp_reasons_list.append("APICAL_3D_DEVIATION_EXCEEDED")
    if max(al_l) > thr_al + _boundary_tol(thr_al):
        exp_reasons_list.append("APICAL_LATERAL_DEVIATION_EXCEEDED")
    if max(sh_l) > thr_sh + _boundary_tol(thr_sh):
        exp_reasons_list.append("VERTICAL_SHALLOW_SEATING_EXCEEDED")
    if max(od_l) > thr_od + _boundary_tol(thr_od):
        exp_reasons_list.append("VERTICAL_OVERDRILL_DEPTH_EXCEEDED")
    if max(ang_l) > thr_ang + _boundary_tol(thr_ang):
        exp_reasons_list.append("ANGULAR_AXIS_DEVIATION_EXCEEDED")
    if max_clk is not None and max_clk > thr_clk + _boundary_tol(thr_clk):
        exp_reasons_list.append("INDEX_CLOCKING_ROLL_EXCEEDED")
    if max(ld_l) > thr_ld + _boundary_tol(thr_ld):
        exp_reasons_list.append("IMPLANT_LENGTH_DISCREPANCY_EXCEEDED")

    if exp_reasons_list:
        exp_status = "FAIL"
    else:
        if missing_index:
            exp_reasons_list.append("CLOCKING_INDEX_MISSING")
        if ambiguous_transport:
            exp_reasons_list.append("CLOCKING_TRANSPORT_AMBIGUOUS")
        exp_status = "UNKNOWN" if exp_reasons_list else "PASS"
    exp_reasons = tuple(exp_reasons_list)
    exp_passed = exp_status == "PASS"

    passed_v = raw_qc["passed"]
    status_v = raw_qc["status"]
    if type(passed_v) is not bool or type(status_v) is not str or status_v not in _ALLOWED_STATUSES:
        raise PlacementDeviationStepError("qc_result: invalid status or passed type")
    if reasons != exp_reasons or status_v != exp_status or passed_v != exp_passed:
        raise PlacementDeviationStepError("qc_result: status, passed, or failure_reasons inconsistent with metrics")

    payload: Dict[str, Any] = {
        "schema_version": "v2_151.placement_deviation_qc.v1",
        "case_tag": clean_case_tag,
        "case_id": clean_case_id,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "status": exp_status,
        "passed": exp_passed,
        "failure_reasons": list(exp_reasons),
        "n_sites": n_sites,
        "n_clocking_evaluated_sites": n_clk,
        "cohort_metrics": {
            "mean_coronal_3d_mm": exp_aggs["mean_coronal_3d_mm"][0],
            "rms_coronal_3d_mm": exp_aggs["rms_coronal_3d_mm"][0],
            "max_coronal_3d_mm": exp_aggs["max_coronal_3d_mm"][0],
            "mean_coronal_lateral_mm": exp_aggs["mean_coronal_lateral_mm"][0],
            "rms_coronal_lateral_mm": exp_aggs["rms_coronal_lateral_mm"][0],
            "max_coronal_lateral_mm": exp_aggs["max_coronal_lateral_mm"][0],
            "mean_apical_3d_mm": exp_aggs["mean_apical_3d_mm"][0],
            "rms_apical_3d_mm": exp_aggs["rms_apical_3d_mm"][0],
            "max_apical_3d_mm": exp_aggs["max_apical_3d_mm"][0],
            "mean_apical_lateral_mm": exp_aggs["mean_apical_lateral_mm"][0],
            "rms_apical_lateral_mm": exp_aggs["rms_apical_lateral_mm"][0],
            "max_apical_lateral_mm": exp_aggs["max_apical_lateral_mm"][0],
            "mean_signed_depth_error_mm": exp_aggs["mean_signed_depth_error_mm"][0],
            "rms_depth_error_mm": exp_aggs["rms_depth_error_mm"][0],
            "max_shallow_depth_mm": exp_aggs["max_shallow_depth_mm"][0],
            "max_overdrill_depth_mm": exp_aggs["max_overdrill_depth_mm"][0],
            "mean_angular_deviation_deg": exp_aggs["mean_angular_deviation_deg"][0],
            "rms_angular_deviation_deg": exp_aggs["rms_angular_deviation_deg"][0],
            "max_angular_deviation_deg": exp_aggs["max_angular_deviation_deg"][0],
            "mean_clocking_roll_deg": mean_clk,
            "rms_clocking_roll_deg": rms_clk,
            "max_clocking_roll_deg": max_clk,
            "max_length_discrepancy_mm": exp_aggs["max_length_discrepancy_mm"][0],
        },
        "thresholds": {
            "max_coronal_3d_mm": thr_c3,
            "max_coronal_lateral_mm": thr_cl,
            "max_apical_3d_mm": thr_a3,
            "max_apical_lateral_mm": thr_al,
            "max_shallow_depth_mm": thr_sh,
            "max_overdrill_depth_mm": thr_od,
            "max_angular_deviation_deg": thr_ang,
            "max_clocking_roll_deg": thr_clk,
            "max_length_discrepancy_mm": thr_ld,
        },
        "sites": sites_payload,
        "review_graph": rg_info,
    }

    try:
        _VALIDATE_CLEAN_PAYLOAD(payload)
        _JSON_DUMPS(payload, allow_nan=False)
    except (PhiF06GuardError, ValueError, TypeError) as exc:
        raise PlacementDeviationStepError(f"payload: serialization or PHI/F06 check failed ({type(exc).__name__})") from None

    return payload


# ---------------------------------------------------------------------------
# Wave 26 (#212): Hardened zero-echo preset loader, chairside adapter & formatter
# ---------------------------------------------------------------------------

from collections.abc import (
    Iterable as _a212_Iterable,
    Mapping as _a212_Mapping,
)
import os as _a212_os_mod
from pathlib import (
    Path as _a212_Path,
)
import stat as _a212_stat_mod
import sys as _a212_sys_mod
from typing import (
    Union as _a212_Union,
)

from ivn.phi_f06_guard import (
    validate_clean_identifier as _a212_VALIDATE_CLEAN_TEXT_ID,
)
from ivn.placement_deviation_qc import (
    evaluate_placement_deviation_qc as _a212_EVAL_DEVIATION_QC,
)

_a212_JSON_LOADS = _json_mod.loads
_a212_JSON_DECODE_ERROR = _json_mod.JSONDecodeError
_a212_COPYSIGN = _math_mod.copysign
_a212_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a212_INSPECT_RG = _inspect_review_graph_readonly
_a212_DIAGNOSTICS_FN = placement_deviation_diagnostics

DEFAULT_PLACEMENT_DEVIATION_QC_PRESET: _a212_Path = (
    _a212_Path(__file__).resolve().parents[4]
    / "config"
    / "presets"
    / "placement_deviation_qc_ivn.json"
)
_a212_MAX_PRESET_BYTES: int = 65536
_a212_MAX_DISCLAIMER_CHARS: int = 1024
_a212_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a212_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
        "adapter_thresholds",
        "parameters",
    }
)
_a212_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset({"default_symmetry_fold"})
_a212_PRESET_ADAPTER_THRESHOLDS_KEYS: FrozenSet[str] = frozenset({"max_postop_reg_rmse_mm"})
_a212_VALID_PERMANENT_FDI: FrozenSet[int] = frozenset(
    {
        11, 12, 13, 14, 15, 16, 17, 18,
        21, 22, 23, 24, 25, 26, 27, 28,
        31, 32, 33, 34, 35, 36, 37, 38,
        41, 42, 43, 44, 45, 46, 47, 48,
    }
)
_a212_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_a212_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a212_MIN_DIRECTION_NORM: float = 1e-12
_a212_MAX_IMPLANT_LEN_MM: float = 100.0
_a212_MAX_REG_RMSE_MM: float = 100.0
_a212_MAX_DIR_MAG: float = 1e305
_a212_IDENTICAL_POSE_EPS: float = 1e-12
_a212_MISSING_SENTINEL: object = object()

_a212_REASON_REG_EXCEEDED: str = "POSTOP_REGISTRATION_RMSE_EXCEEDED"
_a212_REASON_REG_UNMEASURED: str = "POSTOP_REGISTRATION_RMSE_UNMEASURED"
_a212_REASON_WITHIN_REG_UNC: str = "WITHIN_REGISTRATION_UNCERTAINTY"
_a212_REASON_FOLD_UNVERIFIED: str = "CLOCKING_SYMMETRY_FOLD_UNVERIFIED"
_a212_REASON_IDENTICAL_TO_PLAN: str = "POSTOP_POSE_IDENTICAL_TO_PLAN"

_a212_ADAPTER_FAIL_REASONS: FrozenSet[str] = frozenset({_a212_REASON_REG_EXCEEDED})
_a212_ADAPTER_UNKNOWN_REASONS: FrozenSet[str] = frozenset(
    {
        _a212_REASON_REG_UNMEASURED,
        _a212_REASON_WITHIN_REG_UNC,
        _a212_REASON_FOLD_UNVERIFIED,
        _a212_REASON_IDENTICAL_TO_PLAN,
    }
)
_a212_ADAPTER_ALL_REASONS: FrozenSet[str] = _a212_ADAPTER_FAIL_REASONS | _a212_ADAPTER_UNKNOWN_REASONS
_a212_COMBINED_ALLOWED_REASONS: FrozenSet[str] = _ALLOWED_REASONS | _a212_ADAPTER_ALL_REASONS

_a212_UNKNOWN_DEVIATION_QC_STATUS: str = (
    "QC độ lệch đặt implant sau mổ: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_PLACEMENT_DEVIATION_QC_PRESET",
    "PlacementDeviationQCPreset",
    "load_placement_deviation_qc_preset",
    "evaluate_chairside_placement_deviation_qc",
    "format_placement_deviation_qc_status",
]


class PlacementDeviationQCPreset:
    """Validated immutable chairside preset for planned-vs-actual 3D implant placement deviation QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "default_symmetry_fold",
        "max_postop_reg_rmse_mm",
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
        thresholds: _THR_CLS,
        default_symmetry_fold: int,
        max_postop_reg_rmse_mm: float,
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
        object.__setattr__(self, "default_symmetry_fold", default_symmetry_fold)
        object.__setattr__(self, "max_postop_reg_rmse_mm", max_postop_reg_rmse_mm)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("PlacementDeviationQCPreset is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("PlacementDeviationQCPreset is immutable")

    def _a212_tuple(self) -> Tuple[Any, ...]:
        return (
            self.schema_version,
            self.preset_id,
            self.preset_source,
            self.thresholds,
            self.default_symmetry_fold,
            self.max_postop_reg_rmse_mm,
            self.disclaimer_vi,
            self.frame,
            self.units,
            self.evidence_tier,
            self.review_mode,
            self.requires_doctor_confirmation,
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not PlacementDeviationQCPreset:
            return NotImplemented
        return self._a212_tuple() == other._a212_tuple()

    def __hash__(self) -> int:
        return hash(self._a212_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(f"{slot}={getattr(self, slot)!r}" for slot in self.__slots__)
        return f"PlacementDeviationQCPreset({parts})"


def _a212_clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _a212_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a212_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a212_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a212_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a212_reject_non_finite_preset_constant(_token: str) -> Any:
    raise PlacementDeviationStepError("placement_deviation_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a212_reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise PlacementDeviationStepError("placement_deviation_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a212_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    max_value: float,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: NUMERIC_OVERFLOW") from None
    if not _ISFINITE(fv):
        raise PlacementDeviationStepError("placement_deviation_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a212_COPYSIGN(1.0, fv) < 0.0:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_value:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise PlacementDeviationStepError("placement_deviation_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise PlacementDeviationStepError("placement_deviation_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _a212_clean_zero(fv)


def _a212_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a212_MAX_DISCLAIMER_CHARS:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_DISCLAIMER")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_DISCLAIMER")
    try:
        return _a212_VALIDATE_CLEAN_TEXT_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a212_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a212_PHI_F06_GUARD_ERROR:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_DISCLAIMER") from None


def _a212_is_macos_root_alias(path: _a212_Path) -> bool:
    return _a212_sys_mod.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a212_assert_not_symlink_or_junction(cur: _a212_Path) -> None:
    if _a212_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise PlacementDeviationStepError("placement_deviation_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a212_os_mod.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise PlacementDeviationStepError("placement_deviation_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a212_os_mod.lstat(cur)
    except PlacementDeviationStepError:
        raise
    except OSError:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _a212_stat_mod.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _a212_WINDOWS_SYMLINK_REPARSE_TAGS:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: SYMLINK_PATH_REJECTED")


def _a212_assert_no_symlink_chain(path: _a212_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a212_Path] = None
        for part in path.parts:
            cur = _a212_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a212_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a212_Path.cwd() / path
        except OSError:
            raise PlacementDeviationStepError("placement_deviation_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a212_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a212_assert_not_symlink_or_junction(cur_abs)


def _a212_read_regular_preset_text(path: _a212_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a212_assert_no_symlink_chain(path)
    try:
        lst = _a212_os_mod.lstat(path)
    except OSError:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a212_stat_mod.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a212_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a212_stat_mod.S_ISREG(lst.st_mode)
    ):
        raise PlacementDeviationStepError("placement_deviation_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a212_MAX_PRESET_BYTES:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a212_os_mod.lstat(resolved)
    except OSError:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a212_stat_mod.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a212_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a212_stat_mod.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise PlacementDeviationStepError("placement_deviation_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a212_MAX_PRESET_BYTES:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a212_os_mod.O_RDONLY | getattr(_a212_os_mod, "O_NOFOLLOW", 0)
    try:
        fd = _a212_os_mod.open(_a212_os_mod.fspath(path), flags)
    except OSError:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a212_os_mod.fstat(fd)
        if (
            not _a212_stat_mod.S_ISREG(fst.st_mode)
            or fst.st_size > _a212_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a212_os_mod.read(fd, _a212_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a212_MAX_PRESET_BYTES:
                raise PlacementDeviationStepError("placement_deviation_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except PlacementDeviationStepError:
        raise
    except OSError:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a212_os_mod.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_UTF8") from None


def load_placement_deviation_qc_preset(
    preset_path: Optional[_a212_Union[_a212_Path, str, _a212_os_mod.PathLike]] = None,
) -> PlacementDeviationQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/placement_deviation_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_PLACEMENT_DEVIATION_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise PlacementDeviationStepError("placement_deviation_qc_preset: EMPTY_PRESET_PATH")
        path = _a212_Path(preset_path)
    elif isinstance(preset_path, _a212_os_mod.PathLike):
        try:
            raw_fspath = _a212_os_mod.fspath(preset_path)
        except (TypeError, ValueError):
            raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise PlacementDeviationStepError("placement_deviation_qc_preset: EMPTY_PRESET_PATH")
        path = _a212_Path(raw_fspath)
    else:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_PRESET_PATH")

    text = _a212_read_regular_preset_text(path)
    try:
        raw = _a212_JSON_LOADS(
            text,
            parse_constant=_a212_reject_non_finite_preset_constant,
            object_pairs_hook=_a212_reject_duplicate_preset_keys,
        )
    except PlacementDeviationStepError:
        raise
    except (_a212_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a212_PRESET_TOP_KEYS:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a212_is_valid_preset_token(preset_id):
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _VALIDATE_CLEAN_ID(preset_id, field_name="preset_id")
    except _a212_PHI_F06_GUARD_ERROR:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a212_ALLOWED_PRESET_SOURCES:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise PlacementDeviationStepError("placement_deviation_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise PlacementDeviationStepError("placement_deviation_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise PlacementDeviationStepError("placement_deviation_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise PlacementDeviationStepError("placement_deviation_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a212_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a212_PRESET_ASSUMPTIONS_KEYS:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    default_fold = assumptions["default_symmetry_fold"]
    # Opus 212-1: preset default_symmetry_fold MUST be pinned to 1 (no implicit hex aliasing).
    if type(default_fold) is not int or default_fold != 1:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: DEFAULT_SYMMETRY_FOLD_MUST_BE_ONE")

    adapter_thr = raw["adapter_thresholds"]
    if type(adapter_thr) is not dict or set(adapter_thr.keys()) != _a212_PRESET_ADAPTER_THRESHOLDS_KEYS:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_ADAPTER_THRESHOLDS_SECTION")
    max_postop_reg_rmse_mm = _a212_preset_exact_float(
        adapter_thr["max_postop_reg_rmse_mm"],
        allow_zero=True,
        max_value=_a212_MAX_REG_RMSE_MM,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _THR_FIELDS:
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_PARAMETERS_SECTION")

    thr_c3 = _a212_preset_exact_float(params["max_coronal_3d_mm"], allow_zero=True, max_value=_MAX_METRIC_MM)
    thr_cl = _a212_preset_exact_float(params["max_coronal_lateral_mm"], allow_zero=True, max_value=_MAX_METRIC_MM)
    thr_a3 = _a212_preset_exact_float(params["max_apical_3d_mm"], allow_zero=True, max_value=_MAX_METRIC_MM)
    thr_al = _a212_preset_exact_float(params["max_apical_lateral_mm"], allow_zero=True, max_value=_MAX_METRIC_MM)
    thr_sh = _a212_preset_exact_float(params["max_shallow_depth_mm"], allow_zero=True, max_value=_MAX_METRIC_MM)
    thr_od = _a212_preset_exact_float(params["max_overdrill_depth_mm"], allow_zero=True, max_value=_MAX_METRIC_MM)
    thr_ang = _a212_preset_exact_float(params["max_angular_deviation_deg"], allow_zero=True, max_value=180.0)
    thr_clk = _a212_preset_exact_float(params["max_clocking_roll_deg"], allow_zero=True, max_value=180.0)
    thr_ld = _a212_preset_exact_float(params["max_length_discrepancy_mm"], allow_zero=True, max_value=_MAX_METRIC_MM)

    try:
        thresholds = _THR_CLS(
            max_coronal_3d_mm=thr_c3,
            max_coronal_lateral_mm=thr_cl,
            max_apical_3d_mm=thr_a3,
            max_apical_lateral_mm=thr_al,
            max_shallow_depth_mm=thr_sh,
            max_overdrill_depth_mm=thr_od,
            max_angular_deviation_deg=thr_ang,
            max_clocking_roll_deg=thr_clk,
            max_length_discrepancy_mm=thr_ld,
        )
    except (_QC_ERROR_CLS, ValueError, TypeError):
        raise PlacementDeviationStepError("placement_deviation_qc_preset: INVALID_THRESHOLDS") from None

    return PlacementDeviationQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        default_symmetry_fold=default_fold,
        max_postop_reg_rmse_mm=max_postop_reg_rmse_mm,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a212_coerce_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise PlacementDeviationStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a212_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise PlacementDeviationStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise PlacementDeviationStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _ISFINITE(fv):
        raise PlacementDeviationStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _a212_clean_zero(fv)


def _a212_coerce_vec3(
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
            raise PlacementDeviationStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise PlacementDeviationStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise PlacementDeviationStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise PlacementDeviationStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a212_coerce_float(raw_seq[0], code_prefix),
        _a212_coerce_float(raw_seq[1], code_prefix),
        _a212_coerce_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise PlacementDeviationStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a212_normalize_dir(vec: Tuple[float, float, float], code_prefix: str) -> Tuple[float, float, float]:
    nrm = _scaled_norm3(vec[0], vec[1], vec[2])
    if not _ISFINITE(nrm) or nrm <= _a212_MIN_DIRECTION_NORM:
        raise PlacementDeviationStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    m = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    sx, sy, sz = vec[0] / m, vec[1] / m, vec[2] / m
    sn = _HYPOT(sx, sy, sz)
    if not _ISFINITE(sn) or sn <= 0.0:
        raise PlacementDeviationStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (
        _a212_clean_zero(sx / sn),
        _a212_clean_zero(sy / sn),
        _a212_clean_zero(sz / sn),
    )


def _a212_safe_field(obj: Any, name: str) -> Any:
    if type(obj) is dict:
        if not all(type(k) is str for k in obj.keys()):
            raise PlacementDeviationStepError("sites: INVALID_SITE_ENTRY")
        return obj.get(name, _a212_MISSING_SENTINEL)
    try:
        return getattr(obj, name, _a212_MISSING_SENTINEL)
    except Exception:
        raise PlacementDeviationStepError("sites: INVALID_SITE_ENTRY") from None


def _a212_extract_site_pose(entry: Any, role_label: str) -> Tuple[Any, Tuple[float, float, float], Tuple[float, float, float], Optional[Tuple[float, float, float]], Optional[int]]:
    """Extract (raw_id, coronal_lps, apical_lps, index_dir_lps, symmetry_fold) from duck-typed pose."""
    outer: Any = None
    if type(entry) in (tuple, list):
        if len(entry) != 2:
            raise PlacementDeviationStepError(f"{role_label}: INVALID_SITE_ENTRY")
        raw_id, pose = entry[0], entry[1]
    elif entry is not None:
        outer = entry
        pose_attr = _a212_safe_field(entry, "pose")
        if pose_attr is not _a212_MISSING_SENTINEL and pose_attr is not None:
            pose = pose_attr
        else:
            pose = entry
        raw_id = _a212_safe_field(entry, "fdi")
        if raw_id is _a212_MISSING_SENTINEL or raw_id is None:
            raw_id = _a212_safe_field(entry, "site_id")
    else:
        raise PlacementDeviationStepError(f"{role_label}: INVALID_SITE_ENTRY")

    if raw_id is _a212_MISSING_SENTINEL or raw_id is None or pose is None:
        raise PlacementDeviationStepError(f"{role_label}: INVALID_SITE_ENTRY")

    if type(pose) is dict and not all(type(k) is str for k in pose.keys()):
        raise PlacementDeviationStepError(f"{role_label}: INVALID_SITE_ENTRY")

    plat_val = _a212_safe_field(pose, "platform_lps")
    cor_val = _a212_safe_field(pose, "coronal_lps")
    ap_val = _a212_safe_field(pose, "apical_lps")

    has_platform = plat_val is not _a212_MISSING_SENTINEL and plat_val is not None
    has_endpoints = (
        (cor_val is not _a212_MISSING_SENTINEL and cor_val is not None)
        or (ap_val is not _a212_MISSING_SENTINEL and ap_val is not None)
    )
    if has_platform and has_endpoints:
        raise PlacementDeviationStepError(f"{role_label}: AMBIGUOUS_POSE_GEOMETRY")

    if has_platform:
        coronal_lps = _a212_coerce_vec3(plat_val, f"{role_label}.platform_lps", max_abs=_MAX_COORD_MM)
        axis_raw_val = _a212_safe_field(pose, "axis_lps")
        length_raw_val = _a212_safe_field(pose, "length_mm")
        if axis_raw_val is _a212_MISSING_SENTINEL or length_raw_val is _a212_MISSING_SENTINEL:
            raise PlacementDeviationStepError(f"{role_label}: INVALID_POSE_GEOMETRY")
        axis_raw = _a212_coerce_vec3(axis_raw_val, f"{role_label}.axis_lps", max_abs=None)
        axis_unit = _a212_normalize_dir(axis_raw, f"{role_label}.axis_lps")
        length_mm = _a212_coerce_float(length_raw_val, f"{role_label}.length_mm")
        if length_mm < _MIN_IMPLANT_LEN_MM or length_mm > _a212_MAX_IMPLANT_LEN_MM:
            raise PlacementDeviationStepError(f"{role_label}.length_mm: OUT_OF_RANGE")
        # axis_lps points platform -> apex.
        apical_lps = (
            _a212_clean_zero(coronal_lps[0] + length_mm * axis_unit[0]),
            _a212_clean_zero(coronal_lps[1] + length_mm * axis_unit[1]),
            _a212_clean_zero(coronal_lps[2] + length_mm * axis_unit[2]),
        )
        if not all(_ISFINITE(c) and abs(c) <= _MAX_COORD_MM for c in apical_lps):
            raise PlacementDeviationStepError(f"{role_label}: COORD_MAGNITUDE_EXCEEDED")
    elif has_endpoints:
        if (
            cor_val is _a212_MISSING_SENTINEL
            or cor_val is None
            or ap_val is _a212_MISSING_SENTINEL
            or ap_val is None
        ):
            raise PlacementDeviationStepError(f"{role_label}: INVALID_POSE_GEOMETRY")
        coronal_lps = _a212_coerce_vec3(cor_val, f"{role_label}.coronal_lps", max_abs=_MAX_COORD_MM)
        apical_lps = _a212_coerce_vec3(ap_val, f"{role_label}.apical_lps", max_abs=_MAX_COORD_MM)
        seg_len = _scaled_norm3(
            apical_lps[0] - coronal_lps[0],
            apical_lps[1] - coronal_lps[1],
            apical_lps[2] - coronal_lps[2],
        )
        if not _ISFINITE(seg_len) or seg_len < _MIN_IMPLANT_LEN_MM:
            raise PlacementDeviationStepError(f"{role_label}: DEGENERATE_IMPLANT_LENGTH")
    else:
        raise PlacementDeviationStepError(f"{role_label}: INVALID_POSE_GEOMETRY")

    # Optional index_dir_lps and symmetry_fold on pose or wrapper entry.
    idx_from_pose = _a212_safe_field(pose, "index_dir_lps")
    idx_from_outer = (
        _a212_safe_field(outer, "index_dir_lps")
        if outer is not None and outer is not pose
        else _a212_MISSING_SENTINEL
    )
    has_idx_pose = idx_from_pose is not _a212_MISSING_SENTINEL and idx_from_pose is not None
    has_idx_outer = idx_from_outer is not _a212_MISSING_SENTINEL and idx_from_outer is not None
    if has_idx_pose and has_idx_outer:
        raise PlacementDeviationStepError(f"{role_label}: AMBIGUOUS_INDEX_DIRECTION")
    raw_idx = idx_from_pose if has_idx_pose else (idx_from_outer if has_idx_outer else None)
    index_dir_lps: Optional[Tuple[float, float, float]] = None
    if raw_idx is not None:
        index_dir_lps = _a212_coerce_vec3(raw_idx, f"{role_label}.index_dir_lps", max_abs=_a212_MAX_DIR_MAG)

    fold_from_pose = _a212_safe_field(pose, "symmetry_fold")
    fold_from_outer = (
        _a212_safe_field(outer, "symmetry_fold")
        if outer is not None and outer is not pose
        else _a212_MISSING_SENTINEL
    )
    has_fold_pose = fold_from_pose is not _a212_MISSING_SENTINEL and fold_from_pose is not None
    has_fold_outer = fold_from_outer is not _a212_MISSING_SENTINEL and fold_from_outer is not None
    if has_fold_pose and has_fold_outer:
        raise PlacementDeviationStepError(f"{role_label}: AMBIGUOUS_SYMMETRY_FOLD")
    raw_fold = fold_from_pose if has_fold_pose else (fold_from_outer if has_fold_outer else None)
    site_fold: Optional[int] = None
    if raw_fold is not None:
        if type(raw_fold) is not int or raw_fold not in _ALLOWED_FOLDS:
            raise PlacementDeviationStepError(f"{role_label}.symmetry_fold: INVALID_SYMMETRY_FOLD")
        site_fold = raw_fold

    return raw_id, coronal_lps, apical_lps, index_dir_lps, site_fold


def _a212_parse_site_collection(
    sites: Any,
    role_label: str,
    empty_code: str,
) -> Tuple[Dict[str, Dict[str, Any]], bool, bool]:
    if sites is None:
        raise PlacementDeviationStepError(f"{role_label}: {empty_code}")
    if isinstance(sites, (bool, str, bytes, bytearray, _a212_Mapping, set, frozenset)) or not isinstance(
        sites, _a212_Iterable
    ):
        raise PlacementDeviationStepError(f"{role_label}: EXPECTED_ORDERED_SEQUENCE")

    raw_items: List[Any] = []
    try:
        for item in sites:
            if len(raw_items) >= _MAX_SITES:
                raise PlacementDeviationStepError(f"{role_label}: TOO_MANY_SITES")
            raw_items.append(item)
    except PlacementDeviationStepError:
        raise
    except Exception:
        raise PlacementDeviationStepError(f"{role_label}: INVALID_SITE_SEQUENCE") from None

    if len(raw_items) < 1:
        raise PlacementDeviationStepError(f"{role_label}: {empty_code}")

    parsed: Dict[str, Dict[str, Any]] = {}
    seen_dup_keys: set = set()
    has_fdi = False
    has_custom = False

    for item in raw_items:
        raw_id, cor_lps, ap_lps, idx_dir, site_fold = _a212_extract_site_pose(item, role_label)
        if type(raw_id) is int:
            has_fdi = True
            if raw_id not in _a212_VALID_PERMANENT_FDI:
                raise PlacementDeviationStepError(f"{role_label}: INVALID_PERMANENT_FDI")
            site_id = f"FDI-{raw_id}"
        elif type(raw_id) is str:
            has_custom = True
            try:
                site_id = _VALIDATE_CLEAN_ID(raw_id, field_name="site_id")
            except _a212_PHI_F06_GUARD_ERROR:
                raise PlacementDeviationStepError(f"{role_label}: INVALID_SITE_ID") from None
        else:
            raise PlacementDeviationStepError(f"{role_label}: INVALID_SITE_ID")

        if has_fdi and has_custom:
            raise PlacementDeviationStepError(f"{role_label}: MIXED_FDI_AND_CUSTOM_IDS")

        dk = _canonical_dup_key(site_id)
        if dk in seen_dup_keys:
            raise PlacementDeviationStepError(f"{role_label}: DUPLICATE_SITE_ID")
        seen_dup_keys.add(dk)

        parsed[site_id] = {
            "site_id": site_id,
            "coronal_lps": cor_lps,
            "apical_lps": ap_lps,
            "index_dir_lps": idx_dir,
            "symmetry_fold": site_fold,
        }

    return parsed, has_fdi, has_custom


def _a212_validate_reg_rmse_mm(reg_rmse_mm: Any) -> Optional[float]:
    if reg_rmse_mm is None:
        return None
    # Opus 212-2: exact built-in int or float only (reject bool, subclasses, numpy scalars, strings).
    if type(reg_rmse_mm) not in (int, float):
        raise PlacementDeviationStepError("reg_rmse_mm: INVALID_NUMERIC_TYPE")
    try:
        fv = float(reg_rmse_mm)
    except OverflowError:
        raise PlacementDeviationStepError("reg_rmse_mm: OUT_OF_RANGE") from None
    if not _ISFINITE(fv):
        raise PlacementDeviationStepError("reg_rmse_mm: NON_FINITE_NUMBER")
    if fv < 0.0 or fv > _a212_MAX_REG_RMSE_MM:
        raise PlacementDeviationStepError("reg_rmse_mm: OUT_OF_RANGE")
    return _a212_clean_zero(fv)


def _a212_site_fails_reg_guard_band(
    site: Dict[str, Any],
    thr: Dict[str, float],
    reg_rmse_mm: float,
) -> bool:
    """Opus 212-2: verify coronal 3D, apical 3D, and signed depth stay within threshold with +reg_rmse_mm margin."""
    c3_lim = thr["max_coronal_3d_mm"]
    a3_lim = thr["max_apical_3d_mm"]
    sh_lim = thr["max_shallow_depth_mm"]
    od_lim = thr["max_overdrill_depth_mm"]

    if site["coronal_3d_mm"] + reg_rmse_mm > c3_lim + _boundary_tol(c3_lim):
        return True
    if site["apical_3d_mm"] + reg_rmse_mm > a3_lim + _boundary_tol(a3_lim):
        return True
    signed_depth = site["signed_depth_error_mm"]
    if signed_depth + reg_rmse_mm > sh_lim + _boundary_tol(sh_lim):
        return True
    if reg_rmse_mm - signed_depth > od_lim + _boundary_tol(od_lim):
        return True
    return False


def _a212_site_identical_to_plan(site: Dict[str, Any]) -> bool:
    """Opus 212-3: detect copied-plan pose (all deviations <= 1e-12)."""
    clk = site["clocking_roll_deg"]
    return (
        site["coronal_3d_mm"] <= _a212_IDENTICAL_POSE_EPS
        and site["apical_3d_mm"] <= _a212_IDENTICAL_POSE_EPS
        and abs(site["signed_depth_error_mm"]) <= _a212_IDENTICAL_POSE_EPS
        and site["angular_deviation_deg"] <= _a212_IDENTICAL_POSE_EPS
        and site["length_discrepancy_mm"] <= _a212_IDENTICAL_POSE_EPS
        and (clk is None or clk <= _a212_IDENTICAL_POSE_EPS)
    )


def _a212_compute_effective_verdict(
    *,
    upstream_status: str,
    upstream_reasons: Sequence[str],
    reg_rmse_mm: Optional[float],
    max_postop_reg_rmse_mm: float,
    sites_payload: Sequence[Dict[str, Any]],
    thr_payload: Dict[str, float],
    clocking_fold_unverified: bool,
) -> Tuple[str, bool, Tuple[str, ...], Tuple[str, ...], bool, bool, bool]:
    """Shared Opus X-5 downgrade rule + 212-1/212-2/212-3 checks (used by adapter & formatter)."""
    reg_exceeded = (
        reg_rmse_mm is not None
        and reg_rmse_mm > max_postop_reg_rmse_mm + _boundary_tol(max_postop_reg_rmse_mm)
    )
    within_reg_uncertainty = (
        reg_rmse_mm is not None
        and not reg_exceeded
        and upstream_status != "FAIL"
        and any(_a212_site_fails_reg_guard_band(s, thr_payload, reg_rmse_mm) for s in sites_payload)
    )
    identical_to_plan = bool(sites_payload) and all(_a212_site_identical_to_plan(s) for s in sites_payload)

    adapter_fail: List[str] = []
    if reg_exceeded:
        adapter_fail.append(_a212_REASON_REG_EXCEEDED)

    adapter_unknown: List[str] = []
    if reg_rmse_mm is None:
        adapter_unknown.append(_a212_REASON_REG_UNMEASURED)
    if within_reg_uncertainty:
        adapter_unknown.append(_a212_REASON_WITHIN_REG_UNC)
    if clocking_fold_unverified:
        adapter_unknown.append(_a212_REASON_FOLD_UNVERIFIED)
    if identical_to_plan:
        adapter_unknown.append(_a212_REASON_IDENTICAL_TO_PLAN)

    adapter_reasons = tuple(adapter_fail) + tuple(adapter_unknown)

    if upstream_status == "FAIL" or adapter_fail:
        eff_status = "FAIL"
    elif upstream_status == "UNKNOWN" or adapter_unknown:
        eff_status = "UNKNOWN"
    else:
        eff_status = "PASS"
    eff_passed = eff_status == "PASS"

    combined_list: List[str] = []
    seen_r: set = set()
    for r in tuple(upstream_reasons) + adapter_reasons:
        if r not in seen_r:
            seen_r.add(r)
            combined_list.append(r)

    return (
        eff_status,
        eff_passed,
        tuple(combined_list),
        adapter_reasons,
        reg_exceeded,
        within_reg_uncertainty,
        identical_to_plan,
    )


def evaluate_chairside_placement_deviation_qc(
    planned_sites: Sequence[Any],
    placed_sites: Sequence[Any],
    *,
    reg_rmse_mm: Optional[float] = None,
    default_symmetry_fold: Optional[int] = None,
    preset_path: Optional[_a212_Union[_a212_Path, str, _a212_os_mod.PathLike]] = None,
    case_tag: str = "postop_dev_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-151 planned-vs-actual implant placement deviation QC.

    - Rule 5a: Both ``planned_sites`` and ``placed_sites`` are mandatory non-empty sequences
      (1..256 sites) with exact 1:1 normalized site-ID match (zero fabricated post-op poses).
    - Rule 5b & Opus 212-2: ``reg_rmse_mm=None`` downgrades PASS -> UNKNOWN
      (``POSTOP_REGISTRATION_RMSE_UNMEASURED``); exceeding ``max_postop_reg_rmse_mm`` forces
      FAIL (``POSTOP_REGISTRATION_RMSE_EXCEEDED``); any site whose coronal 3D, apical 3D, or
      depth metric + ``reg_rmse_mm`` exceeds its threshold downgrades PASS -> UNKNOWN
      (``WITHIN_REGISTRATION_UNCERTAINTY``).
    - Opus 212-1: preset ``default_symmetry_fold`` is pinned to 1; supplying index directions
      without an explicit per-site ``symmetry_fold`` or explicit caller ``default_symmetry_fold``
      adds ``CLOCKING_SYMMETRY_FOLD_UNVERIFIED`` (downgrades PASS -> UNKNOWN).
    - Opus 212-3: if every placed pose equals its planned pose identically (<= 1e-12), adds
      ``POSTOP_POSE_IDENTICAL_TO_PLAN`` (downgrades PASS -> UNKNOWN).
    - Opus 212-4: duck-typed pose inputs only (zero Slicer or Qt runtime dependency).
    - Never mutates ``review_graph`` and fails closed with static zero-echo errors.
    """
    try:
        clean_case_tag = _VALIDATE_CLEAN_ID(case_tag, field_name="case_tag")
    except _a212_PHI_F06_GUARD_ERROR:
        raise PlacementDeviationStepError("case_tag: INVALID_CASE_TAG") from None

    _a212_INSPECT_RG(review_graph)

    preset = load_placement_deviation_qc_preset(preset_path)

    reg_rmse_val = _a212_validate_reg_rmse_mm(reg_rmse_mm)
    reg_uncertainty_measured = reg_rmse_val is not None

    caller_fold_override = default_symmetry_fold is not None
    if caller_fold_override:
        if type(default_symmetry_fold) is not int or default_symmetry_fold not in _ALLOWED_FOLDS:
            raise PlacementDeviationStepError("default_symmetry_fold: INVALID_SYMMETRY_FOLD")
        eff_default_fold = default_symmetry_fold
    else:
        eff_default_fold = preset.default_symmetry_fold

    planned_map, plan_has_fdi, plan_has_custom = _a212_parse_site_collection(
        planned_sites, "planned_sites", "PLANNED_POSES_REQUIRED"
    )
    placed_map, post_has_fdi, post_has_custom = _a212_parse_site_collection(
        placed_sites, "placed_sites", "POSTOP_POSES_REQUIRED"
    )

    if (plan_has_fdi or post_has_fdi) and (plan_has_custom or post_has_custom):
        raise PlacementDeviationStepError("placed_sites: MIXED_FDI_AND_CUSTOM_IDS")

    if set(planned_map.keys()) != set(placed_map.keys()):
        raise PlacementDeviationStepError("placed_sites: SITE_SET_MISMATCH")

    pairs: List[_PAIR_CLS] = []
    clocking_fold_unverified = False

    for site_id in sorted(planned_map.keys()):
        p_rec = planned_map[site_id]
        a_rec = placed_map[site_id]

        p_idx = p_rec["index_dir_lps"]
        a_idx = a_rec["index_dir_lps"]
        if (p_idx is None) != (a_idx is None):
            raise PlacementDeviationStepError("sites: MISMATCHED_INDEX_DIRECTIONS")

        p_fold = p_rec["symmetry_fold"]
        a_fold = a_rec["symmetry_fold"]
        if p_fold is not None and a_fold is not None and p_fold != a_fold:
            raise PlacementDeviationStepError("sites: SYMMETRY_FOLD_MISMATCH")

        explicit_site_fold = p_fold if p_fold is not None else a_fold
        if explicit_site_fold is not None:
            site_fold = explicit_site_fold
            fold_verified = True
        else:
            site_fold = eff_default_fold
            fold_verified = caller_fold_override

        if p_idx is not None and a_idx is not None and not fold_verified:
            clocking_fold_unverified = True

        try:
            pair = _PAIR_CLS(
                site_id=site_id,
                planned_coronal_lps=p_rec["coronal_lps"],
                planned_apical_lps=p_rec["apical_lps"],
                actual_coronal_lps=a_rec["coronal_lps"],
                actual_apical_lps=a_rec["apical_lps"],
                planned_index_dir_lps=p_idx,
                actual_index_dir_lps=a_idx,
                symmetry_fold=site_fold,
            )
        except (_QC_ERROR_CLS, ValueError, TypeError):
            raise PlacementDeviationStepError("placement_deviation_qc: INVALID_PAIR_SPEC") from None
        pairs.append(pair)

    try:
        qc = _a212_EVAL_DEVIATION_QC(
            tuple(pairs),
            thresholds=preset.thresholds,
            case_id=clean_case_tag,
        )
    except (_QC_ERROR_CLS, ValueError, TypeError):
        raise PlacementDeviationStepError("placement_deviation_qc: EVALUATION_FAILED") from None

    diag = _a212_DIAGNOSTICS_FN(qc, case_tag=clean_case_tag, review_graph=review_graph)

    upstream_status = diag["status"]
    (
        effective_status,
        effective_passed,
        effective_failure_reasons,
        adapter_reasons,
        _reg_exceeded,
        within_reg_uncertainty,
        identical_to_plan,
    ) = _a212_compute_effective_verdict(
        upstream_status=upstream_status,
        upstream_reasons=diag["failure_reasons"],
        reg_rmse_mm=reg_rmse_val,
        max_postop_reg_rmse_mm=preset.max_postop_reg_rmse_mm,
        sites_payload=diag["sites"],
        thr_payload=diag["thresholds"],
        clocking_fold_unverified=clocking_fold_unverified,
    )

    return {
        "qc": qc,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": effective_status,
        "passed": effective_passed,
        "failure_reasons": effective_failure_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "site_ids": tuple(s["site_id"] for s in diag["sites"]),
        "reg_rmse_mm": reg_rmse_val,
        "reg_uncertainty_measured": reg_uncertainty_measured,
        "max_postop_reg_rmse_mm": preset.max_postop_reg_rmse_mm,
        "default_symmetry_fold": eff_default_fold,
        "clocking_symmetry_fold_unverified": clocking_fold_unverified,
        "identical_to_plan_detected": identical_to_plan,
        "within_registration_uncertainty": within_reg_uncertainty,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a212_is_valid_nonneg_float(val: Any, *, max_val: float = _MAX_METRIC_MM) -> bool:
    return (
        type(val) is float
        and _ISFINITE(val)
        and 0.0 <= val <= max_val
        and not (val == 0.0 and _a212_COPYSIGN(1.0, val) < 0.0)
    )


def _a212_is_valid_signed_float(val: Any, *, max_abs: float = _MAX_METRIC_MM) -> bool:
    return type(val) is float and _ISFINITE(val) and abs(val) <= max_abs


def format_placement_deviation_qc_status(
    bundle: Optional[_a212_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for planned-vs-actual placement deviation QC.

    - Zero forward/back slashes, zero micro symbols, and full F06/PHI validation per line.
    - Independently re-verifies Opus X-5 downgrade consistency, Opus 212-2 registration guard
      band, and Opus 212-3 copy-plan guard against ``diagnostics``; fails closed to static
      zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` on any error or tampered bundle.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a212_Mapping):
        return _a212_UNKNOWN_DEVIATION_QC_STATUS

    diag = bundle.get("diagnostics")
    preset_source = bundle.get("preset_source")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    req_confirm = bundle.get("requires_doctor_confirmation")
    disclaimer_vi = bundle.get("disclaimer_vi")
    upstream_status = bundle.get("upstream_status")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    reg_rmse_mm = bundle.get("reg_rmse_mm")
    reg_measured = bundle.get("reg_uncertainty_measured")
    max_reg_rmse = bundle.get("max_postop_reg_rmse_mm")
    fold_unverified = bundle.get("clocking_symmetry_fold_unverified")
    identical_flag = bundle.get("identical_to_plan_detected")
    within_unc_flag = bundle.get("within_registration_uncertainty")

    if (
        type(diag) is not dict
        or type(preset_source) is not str
        or preset_source not in _a212_ALLOWED_PRESET_SOURCES
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or type(req_confirm) is not bool
        or req_confirm is not True
        or type(upstream_status) is not str
        or upstream_status not in _ALLOWED_STATUSES
        or type(bundle_status) is not str
        or bundle_status not in _ALLOWED_STATUSES
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
        or type(reg_measured) is not bool
        or type(fold_unverified) is not bool
        or type(identical_flag) is not bool
        or type(within_unc_flag) is not bool
        or not _a212_is_valid_nonneg_float(max_reg_rmse, max_val=_a212_MAX_REG_RMSE_MM)
    ):
        return _a212_UNKNOWN_DEVIATION_QC_STATUS

    if reg_measured:
        if not _a212_is_valid_nonneg_float(reg_rmse_mm, max_val=_a212_MAX_REG_RMSE_MM):
            return _a212_UNKNOWN_DEVIATION_QC_STATUS
    else:
        if reg_rmse_mm is not None:
            return _a212_UNKNOWN_DEVIATION_QC_STATUS

    try:
        _a212_validate_preset_disclaimer(disclaimer_vi)
    except PlacementDeviationStepError:
        return _a212_UNKNOWN_DEVIATION_QC_STATUS

    if any(type(r) is not str or r not in _a212_COMBINED_ALLOWED_REASONS for r in bundle_reasons):
        return _a212_UNKNOWN_DEVIATION_QC_STATUS
    if any(type(r) is not str or r not in _a212_ADAPTER_ALL_REASONS for r in bundle_adapter_reasons):
        return _a212_UNKNOWN_DEVIATION_QC_STATUS

    diag_status = diag.get("status")
    diag_passed = diag.get("passed")
    diag_reasons = diag.get("failure_reasons")
    diag_tier = diag.get("evidence_tier")
    diag_mode = diag.get("review_mode")
    diag_confirm = diag.get("requires_doctor_confirmation")
    n_sites = diag.get("n_sites")
    sites_payload = diag.get("sites")
    thr_payload = diag.get("thresholds")
    cohort = diag.get("cohort_metrics")

    if (
        type(diag_status) is not str
        or diag_status not in _ALLOWED_STATUSES
        or diag_status != upstream_status
        or type(diag_passed) is not bool
        or diag_passed != (diag_status == "PASS")
        or not isinstance(diag_reasons, (list, tuple))
        or any(type(r) is not str or r not in _ALLOWED_REASONS for r in diag_reasons)
        or (diag_status == "PASS" and len(diag_reasons) != 0)
        or (diag_status in ("FAIL", "UNKNOWN") and len(diag_reasons) == 0)
        or type(diag_tier) is not str
        or diag_tier != "ESTIMATED"
        or type(diag_mode) is not str
        or diag_mode != "draft_ai"
        or type(diag_confirm) is not bool
        or diag_confirm is not True
        or type(n_sites) is not int
        or not (1 <= n_sites <= _MAX_SITES)
        or type(sites_payload) is not list
        or len(sites_payload) != n_sites
        or type(thr_payload) is not dict
        or set(thr_payload.keys()) != _THR_FIELDS
        or type(cohort) is not dict
    ):
        return _a212_UNKNOWN_DEVIATION_QC_STATUS

    for tf_name, tf_max in (
        ("max_coronal_3d_mm", _MAX_METRIC_MM),
        ("max_coronal_lateral_mm", _MAX_METRIC_MM),
        ("max_apical_3d_mm", _MAX_METRIC_MM),
        ("max_apical_lateral_mm", _MAX_METRIC_MM),
        ("max_shallow_depth_mm", _MAX_METRIC_MM),
        ("max_overdrill_depth_mm", _MAX_METRIC_MM),
        ("max_angular_deviation_deg", 180.0),
        ("max_clocking_roll_deg", 180.0),
        ("max_length_discrepancy_mm", _MAX_METRIC_MM),
    ):
        if not _a212_is_valid_nonneg_float(thr_payload.get(tf_name), max_val=tf_max):
            return _a212_UNKNOWN_DEVIATION_QC_STATUS

    s_c3_l: List[float] = []
    s_a3_l: List[float] = []
    s_sh_l: List[float] = []
    s_od_l: List[float] = []
    s_ang_l: List[float] = []
    s_clk_l: List[float] = []
    for s_rec in sites_payload:
        if type(s_rec) is not dict:
            return _a212_UNKNOWN_DEVIATION_QC_STATUS
        s_c3 = s_rec.get("coronal_3d_mm")
        s_a3 = s_rec.get("apical_3d_mm")
        s_sd = s_rec.get("signed_depth_error_mm")
        s_sh = s_rec.get("shallow_depth_mm")
        s_od = s_rec.get("overdrill_depth_mm")
        s_ang = s_rec.get("angular_deviation_deg")
        s_ld = s_rec.get("length_discrepancy_mm")
        if (
            not _a212_is_valid_nonneg_float(s_c3)
            or not _a212_is_valid_nonneg_float(s_a3)
            or not _a212_is_valid_signed_float(s_sd)
            or not _a212_is_valid_nonneg_float(s_sh)
            or not _a212_is_valid_nonneg_float(s_od)
            or not _a212_is_valid_nonneg_float(s_ang, max_val=180.0)
            or not _a212_is_valid_nonneg_float(s_ld)
        ):
            return _a212_UNKNOWN_DEVIATION_QC_STATUS
        exp_s_sh = max(0.0, s_sd)
        exp_s_od = max(0.0, -s_sd)
        if (
            abs(s_sh - exp_s_sh) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_s_sh))
            or abs(s_od - exp_s_od) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_s_od))
        ):
            return _a212_UNKNOWN_DEVIATION_QC_STATUS
        s_clk = s_rec.get("clocking_roll_deg")
        if s_clk is not None:
            if not _a212_is_valid_nonneg_float(s_clk, max_val=180.0):
                return _a212_UNKNOWN_DEVIATION_QC_STATUS
            s_clk_l.append(s_clk)
        s_c3_l.append(s_c3)
        s_a3_l.append(s_a3)
        s_sh_l.append(s_sh)
        s_od_l.append(s_od)
        s_ang_l.append(s_ang)

    max_c3 = cohort.get("max_coronal_3d_mm")
    max_a3 = cohort.get("max_apical_3d_mm")
    max_ang = cohort.get("max_angular_deviation_deg")
    max_sh = cohort.get("max_shallow_depth_mm")
    max_od = cohort.get("max_overdrill_depth_mm")
    max_clk = cohort.get("max_clocking_roll_deg")
    if (
        not _a212_is_valid_nonneg_float(max_c3)
        or not _a212_is_valid_nonneg_float(max_a3)
        or not _a212_is_valid_nonneg_float(max_ang, max_val=180.0)
        or not _a212_is_valid_nonneg_float(max_sh)
        or not _a212_is_valid_nonneg_float(max_od)
        or (max_clk is not None and not _a212_is_valid_nonneg_float(max_clk, max_val=180.0))
    ):
        return _a212_UNKNOWN_DEVIATION_QC_STATUS

    for got_m, exp_m in (
        (max_c3, max(s_c3_l)),
        (max_a3, max(s_a3_l)),
        (max_ang, max(s_ang_l)),
        (max_sh, max(s_sh_l)),
        (max_od, max(s_od_l)),
    ):
        if abs(got_m - exp_m) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_m)):
            return _a212_UNKNOWN_DEVIATION_QC_STATUS
    if s_clk_l:
        exp_max_clk = max(s_clk_l)
        if max_clk is None or abs(max_clk - exp_max_clk) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_max_clk)):
            return _a212_UNKNOWN_DEVIATION_QC_STATUS
    elif max_clk is not None:
        return _a212_UNKNOWN_DEVIATION_QC_STATUS

    (
        exp_status,
        exp_passed,
        exp_reasons,
        exp_adapter_reasons,
        exp_reg_exceeded,
        exp_within_unc,
        exp_identical,
    ) = _a212_compute_effective_verdict(
        upstream_status=diag_status,
        upstream_reasons=diag_reasons,
        reg_rmse_mm=reg_rmse_mm,
        max_postop_reg_rmse_mm=max_reg_rmse,
        sites_payload=sites_payload,
        thr_payload=thr_payload,
        clocking_fold_unverified=fold_unverified,
    )

    if (
        bundle_status != exp_status
        or bundle_passed != exp_passed
        or tuple(bundle_adapter_reasons) != exp_adapter_reasons
        or tuple(bundle_reasons) != exp_reasons
        or within_unc_flag != exp_within_unc
        or identical_flag != exp_identical
    ):
        return _a212_UNKNOWN_DEVIATION_QC_STATUS

    status_badge = (
        f"UNKNOWN ({', '.join(exp_reasons)})"
        if exp_status == "UNKNOWN"
        else exp_status
    )
    line1 = (
        f"QC độ lệch đặt implant sau mổ ({n_sites} vị trí): {status_badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    clk_phrase = f"{max_clk:.1f} độ" if max_clk is not None else "chưa đo"
    reasons_suffix = f" · Lý do: {', '.join(exp_reasons)}" if exp_reasons else ""
    line2 = (
        f"Lệch cổ trụ 3D lớn nhất: {max_c3:.2f} mm · "
        f"Lệch chóp trụ 3D lớn nhất: {max_a3:.2f} mm · "
        f"Lệch góc lớn nhất: {max_ang:.2f} độ · "
        f"Lệch sâu nông hoặc sâu quá: +{max_sh:.2f} mm và -{max_od:.2f} mm · "
        f"Xoay khóa chống xoay: {clk_phrase}{reasons_suffix}"
    )

    if reg_measured:
        if exp_reg_exceeded:
            reg_phrase = (
                f"sai số đăng ký CBCT trước và sau mổ reg_rmse_mm = {reg_rmse_mm:.2f} mm "
                f"VƯỢT ngưỡng {max_reg_rmse:.2f} mm"
            )
        elif exp_within_unc:
            reg_phrase = (
                f"sai số đăng ký CBCT trước và sau mổ reg_rmse_mm = {reg_rmse_mm:.2f} mm "
                f"nằm trong vùng bất định ngưỡng an toàn (giáng cấp UNKNOWN)"
            )
        else:
            reg_phrase = (
                f"sai số đăng ký CBCT trước và sau mổ reg_rmse_mm = {reg_rmse_mm:.2f} mm "
                f"(ngưỡng tối đa {max_reg_rmse:.2f} mm)"
            )
    else:
        reg_phrase = (
            "CHƯA ĐO sai số đăng ký chồng ảnh CBCT trước và sau mổ reg_rmse_mm "
            "(giáng cấp UNKNOWN khi chưa có lỗi vượt ngưỡng)"
        )
    line3 = f"Đăng ký hậu phẫu: {reg_phrase} — kết quả ước lượng nghiên cứu, cần bác sĩ xác nhận."

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a212_UNKNOWN_DEVIATION_QC_STATUS
        try:
            _a212_VALIDATE_CLEAN_TEXT_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a212_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a212_PHI_F06_GUARD_ERROR:
            return _a212_UNKNOWN_DEVIATION_QC_STATUS

    return "\n".join(lines)
