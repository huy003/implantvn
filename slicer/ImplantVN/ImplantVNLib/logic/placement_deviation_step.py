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
