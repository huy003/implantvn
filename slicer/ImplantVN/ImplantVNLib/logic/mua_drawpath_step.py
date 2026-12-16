"""V2-141: Pure-Python chairside wrapper for Multi-Unit Abutment draw-path & screw-clearance QC.

Produces tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON diagnostics
(``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``,
``phi_free=True``) reusing canonical ``ivn.phi_f06_guard`` with zero duplicated regexes and
100% ``ReviewGraph`` immutability.
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional
import unicodedata

from ivn.mua_drawpath_qc import (
    MUA_DRAWPATH_FAILURE_REASON_SET,
    MuaDrawPathError,
    MuaDrawPathQC,
    MuaDrawPathThresholds,
    MuaSiteSpec,
    _compute_mua_geometry_and_verdict,
    _evaluate_failure_reasons,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "MuaDrawPathStepError",
    "mua_drawpath_diagnostics",
]

_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaDrawPathQC))
_SITE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaSiteSpec))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MuaDrawPathThresholds))
_MAX_SITES = 64
_MAX_COORD_MM = 1.0e5
_MAX_GEOM_MM = 1.0e4
_UNIT_TOL = 1.0e-6
_METRIC_TOL = 1.0e-12


class MuaDrawPathStepError(ValueError):
    """Fail-closed validation error in chairside MUA draw-path diagnostics wrapper."""


def _clean_tag(value: Any, field_name: str) -> str:
    try:
        return validate_clean_identifier(value, field_name=field_name, max_len=128)
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if type(value) is not float or not math.isfinite(value) or abs(value) > max_abs:
        raise MuaDrawPathStepError(f"{name}: expected finite exact float within valid bound")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise MuaDrawPathStepError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _verify_point3(raw: Any, name: str) -> List[float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise MuaDrawPathStepError(f"{name}: expected 3-tuple of exact floats")
    return [_exact_float(raw[i], f"{name}[{i}]", max_abs=_MAX_COORD_MM) for i in range(3)]


def _verify_unit3(raw: Any, name: str) -> List[float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise MuaDrawPathStepError(f"{name}: expected 3-tuple of exact unit floats")
    vals = [_exact_float(raw[i], f"{name}[{i}]", max_abs=2.0) for i in range(3)]
    nrm = math.hypot(vals[0], vals[1], vals[2])
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise MuaDrawPathStepError(f"{name}: not unit length")
    return vals


def mua_drawpath_diagnostics(
    qc_result: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON MUA QC summary.

    Independently verifies dataclass identity, ``__dict__`` integrity, governance invariants, and
    recomputes every geometric metric & failure reason directly from persisted ``sites`` and
    ``thresholds`` so monkeypatching ``MuaDrawPathQC.validate`` can never forge a ``PASS``.
    NEVER mutates ``review_graph``.
    """
    clean_tag = _clean_tag(case_tag, "case_tag")

    if review_graph is not None:
        from ivn.review import ReviewGraph

        if not isinstance(review_graph, ReviewGraph):
            raise MuaDrawPathStepError("review_graph must be a ReviewGraph instance or None")

    # 1. Strict dataclass dict & non-polymorphic type checks (zero echo)
    try:
        qc_dict = validate_strict_dataclass_dict(
            qc_result, _QC_FIELDS, label="qc_result", expected_type=MuaDrawPathQC
        )
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None

    # 2. Class-level validate (defense-in-depth, NOT relied upon alone!)
    try:
        MuaDrawPathQC.validate(qc_result)
    except (MuaDrawPathError, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise MuaDrawPathStepError("qc_result failed class-level validation (0 echo)") from None

    # 3. Independent monkeypatch-proof verification of governance, specs, and full recomputed geometry
    if type(qc_dict["evidence_tier"]) is not str or qc_dict["evidence_tier"] != "ESTIMATED":
        raise MuaDrawPathStepError("qc_result.evidence_tier must be 'ESTIMATED'")
    if type(qc_dict["review_mode"]) is not str or qc_dict["review_mode"] != "draft_ai":
        raise MuaDrawPathStepError("qc_result.review_mode must be 'draft_ai'")
    if type(qc_dict["requires_doctor_confirmation"]) is not bool or qc_dict["requires_doctor_confirmation"] is not True:
        raise MuaDrawPathStepError("qc_result.requires_doctor_confirmation must be True")

    clean_case_id = _clean_tag(qc_dict["case_id"], "qc_result.case_id")

    thresholds = qc_dict["thresholds"]
    try:
        thr_dict = validate_strict_dataclass_dict(
            thresholds, _THR_FIELDS, label="qc_result.thresholds", expected_type=MuaDrawPathThresholds
        )
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None
    try:
        MuaDrawPathThresholds.validate(thresholds)
    except (MuaDrawPathError, PhiF06GuardError, ValueError, TypeError):
        raise MuaDrawPathStepError("qc_result.thresholds invalid") from None

    # Independent threshold domain check (immune even if MuaDrawPathThresholds.validate is monkeypatched)
    if _exact_float(
        thr_dict["max_site_divergence_from_draw_path_deg"],
        "thresholds.max_site_divergence_from_draw_path_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=90.0,
    ) >= 90.0:
        raise MuaDrawPathStepError("thresholds.max_site_divergence_from_draw_path_deg must be < 90")
    if _exact_float(
        thr_dict["max_pairwise_mua_divergence_deg"],
        "thresholds.max_pairwise_mua_divergence_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=180.0,
    ) >= 180.0:
        raise MuaDrawPathStepError("thresholds.max_pairwise_mua_divergence_deg must be < 180")
    for k_thr in (
        "min_inter_mua_edge_clearance_mm",
        "min_screw_driver_clearance_mm",
        "max_platform_plane_step_mm",
        "min_arch_span_mm",
    ):
        _exact_float(thr_dict[k_thr], f"thresholds.{k_thr}", allow_negative=False, allow_zero=True, max_abs=_MAX_GEOM_MM)

    pref_draw = qc_dict["preferred_draw_path_lps"]
    if pref_draw is not None:
        _verify_unit3(pref_draw, "qc_result.preferred_draw_path_lps")

    sites = qc_dict["sites"]
    if type(sites) is not tuple or len(sites) > _MAX_SITES:
        raise MuaDrawPathStepError("qc_result.sites must be a tuple of 0..64 MuaSiteSpec")

    seen_nfc: set[str] = set()
    validated_site_dicts: List[Dict[str, Any]] = []
    for idx, site in enumerate(sites):
        try:
            s_dict = validate_strict_dataclass_dict(
                site, _SITE_FIELDS, label=f"qc_result.sites[{idx}]", expected_type=MuaSiteSpec
            )
        except PhiF06GuardError as exc:
            raise MuaDrawPathStepError(str(exc)) from None
        try:
            MuaSiteSpec.validate(site)
        except (MuaDrawPathError, PhiF06GuardError, ValueError, TypeError):
            raise MuaDrawPathStepError(f"qc_result.sites[{idx}] invalid") from None
        # Independent site domain check (immune even if MuaSiteSpec.validate is monkeypatched)
        sid = _clean_tag(s_dict["site_id"], f"qc_result.sites[{idx}].site_id")
        nfc_sid = unicodedata.normalize("NFC", sid)
        if nfc_sid in seen_nfc:
            raise MuaDrawPathStepError("qc_result.sites contains duplicate site_id (0 echo)")
        seen_nfc.add(nfc_sid)
        _verify_point3(s_dict["implant_platform_lps"], f"sites[{idx}].implant_platform_lps")
        ax_s = _verify_unit3(s_dict["implant_axis_lps"], f"sites[{idx}].implant_axis_lps")
        ang_s = _exact_float(
            s_dict["mua_nominal_angle_deg"],
            f"sites[{idx}].mua_nominal_angle_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if ang_s >= 90.0:
            raise MuaDrawPathStepError(f"sites[{idx}].mua_nominal_angle_deg must be < 90")
        az_s = s_dict["mua_azimuth_dir_lps"]
        if az_s is None:
            if ang_s > 0.0:
                raise MuaDrawPathStepError(f"sites[{idx}].mua_azimuth_dir_lps required for angled MUA")
        else:
            az_v = _verify_unit3(az_s, f"sites[{idx}].mua_azimuth_dir_lps")
            if ang_s > 0.0:
                dot_ax = ax_s[0] * az_v[0] + ax_s[1] * az_v[1] + ax_s[2] * az_v[2]
                px = az_v[0] - dot_ax * ax_s[0]
                py = az_v[1] - dot_ax * ax_s[1]
                pz = az_v[2] - dot_ax * ax_s[2]
                if math.hypot(px, py, pz) <= 1.0e-6:
                    raise MuaDrawPathStepError(f"sites[{idx}].mua_azimuth_dir_lps collinear with implant_axis_lps")
        _exact_float(
            s_dict["mua_collar_height_mm"],
            f"sites[{idx}].mua_collar_height_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_GEOM_MM,
        )
        for k_pos in ("mua_platform_radius_mm", "prosthetic_screw_head_radius_mm", "driver_access_length_mm"):
            _exact_float(s_dict[k_pos], f"sites[{idx}].{k_pos}", allow_negative=False, allow_zero=False, max_abs=_MAX_GEOM_MM)
        validated_site_dicts.append(s_dict)

    try:
        reasons_t = validate_closed_failure_reasons(
            qc_dict["failure_reasons"], MUA_DRAWPATH_FAILURE_REASON_SET, field_name="qc_result.failure_reasons"
        )
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None

    if type(qc_dict["passed"]) is not bool:
        raise MuaDrawPathStepError("qc_result.passed must be exact bool")
    if type(qc_dict["status"]) is not str or qc_dict["status"] not in ("PASS", "FAIL"):
        raise MuaDrawPathStepError("qc_result.status must be 'PASS' or 'FAIL'")

    try:
        exp = _compute_mua_geometry_and_verdict(sites, thresholds, pref_draw)
    except (MuaDrawPathError, ValueError, TypeError):
        raise MuaDrawPathStepError("qc_result geometry recomputation failed") from None

    if (
        qc_dict["status"] != exp["status"]
        or qc_dict["passed"] is not exp["passed"]
        or reasons_t != exp["failure_reasons"]
    ):
        raise MuaDrawPathStepError("qc_result verdict contradicts recomputed geometry")

    got_axes = qc_dict["mua_axes_lps"]
    if type(got_axes) is not tuple or len(got_axes) != len(exp["mua_axes_lps"]):
        raise MuaDrawPathStepError("qc_result.mua_axes_lps length or type mismatch")
    for idx, (ga, ea) in enumerate(zip(got_axes, exp["mua_axes_lps"])):
        gv = _verify_unit3(ga, f"qc_result.mua_axes_lps[{idx}]")
        if math.hypot(gv[0] - ea[0], gv[1] - ea[1], gv[2] - ea[2]) > _METRIC_TOL:
            raise MuaDrawPathStepError(f"qc_result.mua_axes_lps[{idx}] contradicts site specification")

    got_plats = qc_dict["mua_platforms_lps"]
    if type(got_plats) is not tuple or len(got_plats) != len(exp["mua_platforms_lps"]):
        raise MuaDrawPathStepError("qc_result.mua_platforms_lps length or type mismatch")
    for idx, (gp, ep) in enumerate(zip(got_plats, exp["mua_platforms_lps"])):
        pv = _verify_point3(gp, f"qc_result.mua_platforms_lps[{idx}]")
        scale_p = max(1.0, math.hypot(ep[0], ep[1], ep[2]))
        if math.hypot(pv[0] - ep[0], pv[1] - ep[1], pv[2] - ep[2]) > _METRIC_TOL * scale_p:
            raise MuaDrawPathStepError(f"qc_result.mua_platforms_lps[{idx}] contradicts site specification")

    if len(sites) < 2:
        for k in (
            "optimal_draw_path_lps",
            "max_site_divergence_deg",
            "max_pairwise_divergence_deg",
            "min_inter_mua_edge_clearance_mm",
            "min_driver_cylinder_clearance_mm",
            "platform_plane_step_mm",
            "arch_span_mm",
        ):
            if qc_dict[k] is not None:
                raise MuaDrawPathStepError(f"qc_result.{k} must be None with < 2 sites")
        if qc_dict["per_site_divergence_deg"] != ():
            raise MuaDrawPathStepError("qc_result.per_site_divergence_deg must be empty with < 2 sites")
        opt_draw_out: Optional[List[float]] = None
    else:
        got_d = _verify_unit3(qc_dict["optimal_draw_path_lps"], "qc_result.optimal_draw_path_lps")
        exp_d = exp["optimal_draw_path_lps"]
        if math.hypot(got_d[0] - exp_d[0], got_d[1] - exp_d[1], got_d[2] - exp_d[2]) > 1.0e-7:
            raise MuaDrawPathStepError("qc_result.optimal_draw_path_lps contradicts recomputed draw path")
        opt_draw_out = got_d

        per_div = qc_dict["per_site_divergence_deg"]
        if type(per_div) is not tuple or len(per_div) != len(sites):
            raise MuaDrawPathStepError("qc_result.per_site_divergence_deg mismatch")
        got_divs: List[float] = []
        for idx, (gd, ed) in enumerate(zip(per_div, exp["per_site_divergence_deg"])):
            dv = _exact_float(gd, f"per_site_divergence_deg[{idx}]", allow_negative=False, allow_zero=True, max_abs=180.0)
            if abs(dv - ed) > _METRIC_TOL * max(1.0, abs(ed)):
                raise MuaDrawPathStepError(f"qc_result.per_site_divergence_deg[{idx}] mismatch")
            got_divs.append(dv)

        got_m: Dict[str, float] = {}
        for field_name in (
            "max_site_divergence_deg",
            "max_pairwise_divergence_deg",
            "min_inter_mua_edge_clearance_mm",
            "min_driver_cylinder_clearance_mm",
            "platform_plane_step_mm",
            "arch_span_mm",
        ):
            ev = float(exp[field_name])
            gv = _exact_float(qc_dict[field_name], f"qc_result.{field_name}")
            if abs(gv - ev) > _METRIC_TOL * max(1.0, abs(ev)):
                raise MuaDrawPathStepError(f"qc_result.{field_name} contradicts recomputed geometry")
            got_m[field_name] = gv

        if got_m["max_site_divergence_deg"] != max(got_divs):
            raise MuaDrawPathStepError("qc_result.max_site_divergence_deg must equal exact max(per_site_divergence_deg)")
        if (
            _evaluate_failure_reasons(
                max_site_div=got_m["max_site_divergence_deg"],
                max_pair_div=got_m["max_pairwise_divergence_deg"],
                min_edge_clear=got_m["min_inter_mua_edge_clearance_mm"],
                min_drv_clear=got_m["min_driver_cylinder_clearance_mm"],
                plat_step=got_m["platform_plane_step_mm"],
                max_arch_span=got_m["arch_span_mm"],
                thresholds=thresholds,
            )
            != exp["failure_reasons"]
        ):
            raise MuaDrawPathStepError("qc_result stored scalar metrics contradict failure_reasons")

    site_rows: List[Dict[str, Any]] = []
    for idx, s_dict in enumerate(validated_site_dicts):
        s_div: Optional[float] = None if len(sites) < 2 else float(qc_dict["per_site_divergence_deg"][idx])
        site_rows.append(
            {
                "site_id": s_dict["site_id"],
                "implant_platform_lps": [float(x) for x in s_dict["implant_platform_lps"]],
                "implant_axis_lps": [float(x) for x in s_dict["implant_axis_lps"]],
                "mua_nominal_angle_deg": float(s_dict["mua_nominal_angle_deg"]),
                "mua_collar_height_mm": float(s_dict["mua_collar_height_mm"]),
                "mua_platform_radius_mm": float(s_dict["mua_platform_radius_mm"]),
                "prosthetic_screw_head_radius_mm": float(s_dict["prosthetic_screw_head_radius_mm"]),
                "driver_access_length_mm": float(s_dict["driver_access_length_mm"]),
                "mua_axis_lps": [float(x) for x in exp["mua_axes_lps"][idx]],
                "mua_platform_lps": [float(x) for x in exp["mua_platforms_lps"][idx]],
                "divergence_from_draw_path_deg": s_div,
            }
        )

    payload: Dict[str, Any] = {
        "diagnostics_kind": "mua_drawpath_qc",
        "case_tag": clean_tag,
        "case_id": clean_case_id,
        "status": qc_dict["status"],
        "passed": qc_dict["passed"],
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "n_sites": len(sites),
        "optimal_draw_path_lps": opt_draw_out,
        "max_site_divergence_deg": None if len(sites) < 2 else float(qc_dict["max_site_divergence_deg"]),
        "max_pairwise_divergence_deg": None if len(sites) < 2 else float(qc_dict["max_pairwise_divergence_deg"]),
        "min_inter_mua_edge_clearance_mm": None if len(sites) < 2 else float(qc_dict["min_inter_mua_edge_clearance_mm"]),
        "min_driver_cylinder_clearance_mm": None if len(sites) < 2 else float(qc_dict["min_driver_cylinder_clearance_mm"]),
        "platform_plane_step_mm": None if len(sites) < 2 else float(qc_dict["platform_plane_step_mm"]),
        "arch_span_mm": None if len(sites) < 2 else float(qc_dict["arch_span_mm"]),
        "thresholds": {
            "max_site_divergence_from_draw_path_deg": float(thr_dict["max_site_divergence_from_draw_path_deg"]),
            "max_pairwise_mua_divergence_deg": float(thr_dict["max_pairwise_mua_divergence_deg"]),
            "min_inter_mua_edge_clearance_mm": float(thr_dict["min_inter_mua_edge_clearance_mm"]),
            "min_screw_driver_clearance_mm": float(thr_dict["min_screw_driver_clearance_mm"]),
            "max_platform_plane_step_mm": float(thr_dict["max_platform_plane_step_mm"]),
            "min_arch_span_mm": float(thr_dict["min_arch_span_mm"]),
        },
        "failure_reasons": list(reasons_t),
        "sites": site_rows,
    }

    try:
        validate_clean_nested_payload(payload)
    except PhiF06GuardError as exc:
        raise MuaDrawPathStepError(str(exc)) from None

    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
