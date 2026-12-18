"""V2-158 (BSP-M6-13): Chairside Slicer logic wrapper for surgical guide sterilization & warpage QC.

Produces a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON
diagnostics summary combining one or more :class:`ivn.guide_sterilization_qc.GuideSterilizationQC`
records. Reuses canonical :mod:`ivn.phi_f06_guard` directly via module-load bindings (zero duplicated
regexes), performs independent full analytical recomputation from persisted specs, rejects canonical
NFC/NFD and compatibility NFKC duplicate ``site_id``, enforces ``evidence_tier="ESTIMATED"``,
``review_mode="draft_ai"``, ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER
mutates ``ReviewGraph``.
"""
from __future__ import annotations

import copyreg
from dataclasses import fields as _dc_fields
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import unicodedata

from ivn.guide_sterilization_qc import _ANCHOR_EPS_MM, _identifier_violation, _projection_roundoff_mm
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED,
    Artifact as _Artifact,
    ReviewGraph as _ORIG_REVIEW_GRAPH,
    _AuditLogList,
)

__all__ = [
    "GuideSterilizationStepError",
    "guide_sterilization_diagnostics",
]

# Bound module-load guard references so post-import monkeypatching cannot weaken validation.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_json_dumps = json.dumps
_ORIG_RG_LOG_PROP = _ORIG_REVIEW_GRAPH.__dict__.get("log")
_GRAPH_FIELDS = {
    "a": dict,
    "_events": list,
    "_log_entries": _AuditLogList,
    "_artifact_specs": dict,
    "_chain_bindings": dict,
    "_retired_decision_seals": set,
    "_version_bump_ns": dict,
    "_graph_nonce": str,
}
_ARTIFACT_FIELDS = frozenset(f.name for f in _dc_fields(_Artifact))
_REVIEW_STATES = frozenset(_REVIEW_ALLOWED)


def _storage_layout(cls):
    # CPython caches __slotnames__ on the first deepcopy. Prime that cache
    # before pinning so a later snapshot cannot change the set of class keys.
    copyreg._slotnames(cls)
    # Py3.14 (PEP 649) lazily adds __annotate_func__/__annotations_cache__ to the class on first
    # get_type_hints (another step module does this at import). Prime it BEFORE pinning so import
    # order across modules/tests cannot change the pinned namespace.
    try:
        from typing import get_type_hints as _prime_type_hints
        _prime_type_hints(cls)
    except Exception:
        pass
    # Pin the entire namespace, including non-descriptors. PythonSlicer 3.9
    # has a native list.__getattribute__, so only pin user-defined classes.
    mro = type.__getattribute__(cls, "__mro__")
    entries = tuple(
        (base, dict(vars(base))) for base in mro if base is not object and base is not list
    )
    return cls, mro, entries


_REVIEW_LAYOUTS = tuple(_storage_layout(cls) for cls in (_ORIG_REVIEW_GRAPH, _AuditLogList, _Artifact))

_MAX_SITES = 64
_MAX_SLEEVE_POINTS = 512
_MAX_COORD_MM = 1.0e100
_MAX_DIM_MM = 1.0e6
_MAX_TEMP_C = 1.0e6
_MIN_TEMP_C = -273.15
_MAX_EXPOSURE_MIN = 1.0e6
_MAX_CYCLES = 1_000_000
_MAX_WARPAGE_PCT = 100.0
_UNIT_TOL = 1e-6
_REVERIFY_REL_TOL = 1e-11

_ALLOWED_METHODS: FrozenSet[str] = frozenset(
    {"steam_134c", "steam_121c", "cold_chemical", "h2o2_plasma", "eto_gas"}
)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(
    {
        "STERILIZATION_METHOD_INCOMPATIBLE",
        "STERILIZATION_TEMP_EXCEEDED",
        "STERILIZATION_EXPOSURE_EXCEEDED",
        "STERILIZATION_CYCLES_EXCEEDED",
        "GUIDE_WALL_TOO_THIN_FOR_STERILIZATION",
        "ARCH_SPAN_WARPAGE_EXCEEDED",
        "SLEEVE_BORE_WARPAGE_EXCEEDED",
        "INTAGLIO_CLEARANCE_BUDGET_VIOLATION",
    }
)


class GuideSterilizationStepError(ValueError):
    """Fail-closed error for tampered, PHI/F06-contaminated, duplicate, or invalid sterilization diagnostics."""


def _mirror_ulp_tol(threshold: float) -> float:
    return 1e-9 * max(1.0, abs(threshold))


def _clean_id(value: Any, field_name: str) -> str:
    try:
        clean = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideSterilizationStepError(str(exc)) from None
    violation = _identifier_violation(clean)
    if violation:
        raise GuideSterilizationStepError(f"{field_name}: {violation}")
    return clean


def _check_review_layouts() -> None:
    for cls, expected, entries in _REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise GuideSterilizationStepError("review_graph: INVALID_CLASS_LAYOUT")
        for base, originals in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (not all(type(k) is str for k in namespace)
                    or (cls is _AuditLogList and "_owner" in namespace)
                    or namespace.keys() != originals.keys()
                    or any(namespace[k] is not v for k, v in originals.items())):
                raise GuideSterilizationStepError("review_graph: INVALID_CLASS_MEMBER")


def _plain_dict(value: Any) -> bool:
    # Reject str subclasses before keys-view comparisons can call their __eq__.
    return type(value) is dict and all(type(k) is str for k in value)


def _check_review_artifacts(artifacts: dict, specs: dict) -> None:
    if not _plain_dict(artifacts) or not _plain_dict(specs) or artifacts.keys() != specs.keys():
        raise GuideSterilizationStepError("review_graph: INVALID_KEYS")
    for aid, artifact in artifacts.items():
        if type(artifact) is not _Artifact:
            raise GuideSterilizationStepError("review_graph: INVALID_ARTIFACT")
        state = object.__getattribute__(artifact, "__dict__")
        if not _plain_dict(state) or state.keys() != _ARTIFACT_FIELDS:
            raise GuideSterilizationStepError("review_graph: INVALID_ARTIFACT")
        spec, deps = specs[aid], state["depends_on"]
        if (type(state["id"]) is not str or state["id"] != aid or not aid
                or type(state["kind"]) is not str or not state["kind"]
                or type(state["version"]) is not int or state["version"] < 1
                or type(state["state"]) is not str or state["state"] not in _REVIEW_STATES
                or type(deps) is not list or any(type(d) is not str for d in deps)
                or type(spec) is not tuple or len(spec) != 2 or type(spec[0]) is not str
                or type(spec[1]) is not tuple or any(type(d) is not str for d in spec[1])
                or spec != (state["kind"], tuple(deps))):
            raise GuideSterilizationStepError("review_graph: INVALID_ARTIFACT")


def _validate_review_graph(graph: object) -> None:
    """Inspect #134 storage without invoking graph or log descriptors."""
    if type(graph) is not _ORIG_REVIEW_GRAPH or type(_ORIG_RG_LOG_PROP) is not property:
        raise GuideSterilizationStepError("review_graph: INVALID_GRAPH_OR_LOG_DESCRIPTOR")
    _check_review_layouts()
    raw = object.__getattribute__(graph, "__dict__")
    if (not _plain_dict(raw) or raw.keys() != _GRAPH_FIELDS.keys()
            or any(type(raw[k]) is not cls for k, cls in _GRAPH_FIELDS.items())):
        raise GuideSterilizationStepError("review_graph: INVALID_FIELDS")

    _check_review_artifacts(raw["a"], raw["_artifact_specs"])
    nonce = raw["_graph_nonce"]
    bumps = raw["_version_bump_ns"]
    if (len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce)
            or not _plain_dict(bumps) or any(type(ns) is not int or ns < 0 for ns in bumps.values())
            or any(type(seal) is not str for seal in raw["_retired_decision_seals"])):
        raise GuideSterilizationStepError("review_graph: INVALID_METADATA")

    # Decision chain keys are tuples of (artifact ID, version) pairs.
    for chain, record in raw["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _plain_dict(record):
            raise GuideSterilizationStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (type(pair) is not tuple or len(pair) != 2
                    or type(pair[0]) is not str or type(pair[1]) is not int or pair[1] < 1):
                raise GuideSterilizationStepError("review_graph: INVALID_BINDING")

    log = raw["_log_entries"]
    storage = object.__getattribute__(log, "__dict__")
    if not _plain_dict(storage) or storage.keys() != {"_owner"} or storage["_owner"] is not graph:
        raise GuideSterilizationStepError("review_graph: INVALID_LOG_OWNER")
    events = raw["_events"]
    if list.__len__(log) != list.__len__(events):
        raise GuideSterilizationStepError("review_graph: INVALID_LOG_LENGTH")
    for records in (events, log):
        if not all(_plain_dict(entry) for entry in list.__iter__(records)):
            raise GuideSterilizationStepError("review_graph: INVALID_RECORD")


def _exact_float(
    value: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    min_inclusive: bool = True,
    max_val: Optional[float] = _MAX_DIM_MM,
) -> float:
    if type(value) is not float:
        raise GuideSterilizationStepError(f"{name}: expected exact float")
    if not math.isfinite(value):
        raise GuideSterilizationStepError(f"{name}: non-finite float")
    if min_val is not None:
        if min_inclusive and value < min_val:
            raise GuideSterilizationStepError(f"{name}: below valid domain")
        if not min_inclusive and value <= min_val:
            raise GuideSterilizationStepError(f"{name}: must exceed valid domain minimum")
    if max_val is not None and value > max_val:
        raise GuideSterilizationStepError(f"{name}: exceeds safe maximum")
    if max_val is not None and min_val is None and abs(value) > max_val:
        raise GuideSterilizationStepError(f"{name}: out-of-range float")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_val: int = 0, max_val: int = _MAX_CYCLES) -> int:
    if type(value) is not int:
        raise GuideSterilizationStepError(f"{name}: expected exact int")
    if value < min_val or value > max_val:
        raise GuideSterilizationStepError(f"{name}: integer out of valid domain")
    return value


def _mirror_unit_vec3(raw: Any, name: str) -> List[float]:
    if type(raw) is not tuple or len(raw) != 3:
        raise GuideSterilizationStepError(f"{name}: must be a 3-tuple of exact floats")
    ax = _exact_float(raw[0], f"{name}[0]", max_val=None)
    ay = _exact_float(raw[1], f"{name}[1]", max_val=None)
    az = _exact_float(raw[2], f"{name}[2]", max_val=None)
    scale = max(abs(ax), abs(ay), abs(az))
    if not math.isfinite(scale) or scale < 0.5 or scale > 2.0:
        raise GuideSterilizationStepError(f"{name}: axis is not unit length")
    _, exp = math.frexp(scale)
    sx = math.ldexp(ax, -exp)
    sy = math.ldexp(ay, -exp)
    sz = math.ldexp(az, -exp)
    nrm = math.ldexp(math.sqrt(sx * sx + sy * sy + sz * sz), exp)
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise GuideSterilizationStepError(f"{name}: axis is not unit length")
    return [ax, ay, az]


def _verify_and_serialize_site_qc(qc: Any, idx: int) -> Tuple[Dict[str, Any], List[str]]:
    """Verify exact classes, ``__dict__``, class-level ``.validate()``, and full independent physics mirror."""
    from ivn.guide_sterilization_qc import (
        GuideResinThermalProfileSpec,
        GuideSterilizationGeometrySpec,
        GuideSterilizationQC,
        GuideSterilizationQCError,
        GuideSterilizationThresholds,
        SterilizationCycleSpec,
    )

    prefix = f"qc_results[{idx}]"
    qc_fields = frozenset(f.name for f in _dc_fields(GuideSterilizationQC))
    resin_fields = frozenset(f.name for f in _dc_fields(GuideResinThermalProfileSpec))
    cycle_fields = frozenset(f.name for f in _dc_fields(SterilizationCycleSpec))
    geom_fields = frozenset(f.name for f in _dc_fields(GuideSterilizationGeometrySpec))
    thr_fields = frozenset(f.name for f in _dc_fields(GuideSterilizationThresholds))

    try:
        raw_qc = _validate_strict_dataclass_dict(qc, qc_fields, label=prefix, expected_type=GuideSterilizationQC)
    except PhiF06GuardError as exc:
        raise GuideSterilizationStepError(str(exc)) from None

    try:
        GuideSterilizationQC.validate(qc)
    except (GuideSterilizationQCError, PhiF06GuardError, ValueError, TypeError, OverflowError):
        raise GuideSterilizationStepError(f"{prefix}: failed class-level validation (0 echo)") from None

    # Governance tags (monkeypatch-proof direct read from raw_qc).
    if type(raw_qc["evidence_tier"]) is not str or raw_qc["evidence_tier"] != "ESTIMATED":
        raise GuideSterilizationStepError(f"{prefix}.evidence_tier must be 'ESTIMATED'")
    if type(raw_qc["review_mode"]) is not str or raw_qc["review_mode"] != "draft_ai":
        raise GuideSterilizationStepError(f"{prefix}.review_mode must be 'draft_ai'")
    if type(raw_qc["requires_doctor_confirmation"]) is not bool or raw_qc["requires_doctor_confirmation"] is not True:
        raise GuideSterilizationStepError(f"{prefix}.requires_doctor_confirmation must be True")

    clean_case_id = _clean_id(raw_qc["case_id"], f"{prefix}.case_id")
    clean_site_id = _clean_id(raw_qc["site_id"], f"{prefix}.site_id")

    # Independently extract and verify all 4 nested spec dataclasses from raw __dict__s.
    try:
        raw_resin = _validate_strict_dataclass_dict(
            raw_qc["resin_profile"],
            resin_fields,
            label=f"{prefix}.resin_profile",
            expected_type=GuideResinThermalProfileSpec,
        )
        raw_cycle = _validate_strict_dataclass_dict(
            raw_qc["cycle"],
            cycle_fields,
            label=f"{prefix}.cycle",
            expected_type=SterilizationCycleSpec,
        )
        raw_geom = _validate_strict_dataclass_dict(
            raw_qc["geometry"],
            geom_fields,
            label=f"{prefix}.geometry",
            expected_type=GuideSterilizationGeometrySpec,
        )
        raw_thr = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            thr_fields,
            label=f"{prefix}.thresholds",
            expected_type=GuideSterilizationThresholds,
        )
    except PhiF06GuardError as exc:
        raise GuideSterilizationStepError(str(exc)) from None

    # Resin profile verification
    resin_code = _clean_id(raw_resin["resin_code"], f"{prefix}.resin_profile.resin_code")
    allowed_methods = raw_resin["allowed_methods"]
    if type(allowed_methods) is not tuple or len(allowed_methods) == 0 or len(allowed_methods) > len(_ALLOWED_METHODS):
        raise GuideSterilizationStepError(f"{prefix}.resin_profile.allowed_methods invalid")
    seen_m: Set[str] = set()
    for m_i, meth in enumerate(allowed_methods):
        if type(meth) is not str or meth not in _ALLOWED_METHODS or meth in seen_m:
            raise GuideSterilizationStepError(f"{prefix}.resin_profile.allowed_methods[{m_i}] invalid")
        seen_m.add(meth)
    max_cert_t = _exact_float(
        raw_resin["max_certified_temp_c"],
        f"{prefix}.resin_profile.max_certified_temp_c",
        min_val=_MIN_TEMP_C,
        min_inclusive=False,
        max_val=_MAX_TEMP_C,
    )
    max_cert_exp = _exact_float(
        raw_resin["max_certified_exposure_min"],
        f"{prefix}.resin_profile.max_certified_exposure_min",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_EXPOSURE_MIN,
    )
    max_cert_cyc = _exact_int(
        raw_resin["max_certified_cycles"], f"{prefix}.resin_profile.max_certified_cycles", min_val=1, max_val=_MAX_CYCLES
    )
    pct_xy = _exact_float(
        raw_resin["linear_thermal_warpage_pct_xy"],
        f"{prefix}.resin_profile.linear_thermal_warpage_pct_xy",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_WARPAGE_PCT,
    )
    pct_z = _exact_float(
        raw_resin["linear_thermal_warpage_pct_z"],
        f"{prefix}.resin_profile.linear_thermal_warpage_pct_z",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_WARPAGE_PCT,
    )
    min_auto_wall = _exact_float(
        raw_resin["min_autoclave_wall_mm"],
        f"{prefix}.resin_profile.min_autoclave_wall_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )

    # Cycle verification
    cycle_id = _clean_id(raw_cycle["cycle_id"], f"{prefix}.cycle.cycle_id")
    cycle_method = raw_cycle["method"]
    if type(cycle_method) is not str or cycle_method not in _ALLOWED_METHODS:
        raise GuideSterilizationStepError(f"{prefix}.cycle.method invalid")
    peak_t = _exact_float(
        raw_cycle["peak_temp_c"],
        f"{prefix}.cycle.peak_temp_c",
        min_val=_MIN_TEMP_C,
        min_inclusive=False,
        max_val=_MAX_TEMP_C,
    )
    if (cycle_method == "steam_121c" and peak_t != 121.0) or (cycle_method == "steam_134c" and peak_t != 134.0):
        raise GuideSterilizationStepError(f"{prefix}.cycle.peak_temp_c contradicts steam method")
    exp_min = _exact_float(
        raw_cycle["exposure_min"],
        f"{prefix}.cycle.exposure_min",
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_EXPOSURE_MIN,
    )
    planned_cyc = _exact_int(raw_cycle["planned_cycles"], f"{prefix}.cycle.planned_cycles", min_val=1, max_val=_MAX_CYCLES)

    # Geometry verification
    geom_sid = _clean_id(raw_geom["site_id"], f"{prefix}.geometry.site_id")
    if geom_sid != clean_site_id:
        raise GuideSterilizationStepError(f"{prefix}.site_id contradicts geometry.site_id")
    raw_pts = raw_geom["sleeve_points_lps"]
    if type(raw_pts) is not tuple or len(raw_pts) < 1 or len(raw_pts) > _MAX_SLEEVE_POINTS:
        raise GuideSterilizationStepError(f"{prefix}.geometry.sleeve_points_lps invalid")
    pts_list: List[Tuple[float, float, float]] = []
    for p_i, pt in enumerate(raw_pts):
        if type(pt) is not tuple or len(pt) != 3:
            raise GuideSterilizationStepError(f"{prefix}.geometry.sleeve_points_lps[{p_i}] invalid")
        pts_list.append(
            (
                _exact_float(pt[0], f"{prefix}.geometry.sleeve_points_lps[{p_i}][0]", max_val=_MAX_COORD_MM),
                _exact_float(pt[1], f"{prefix}.geometry.sleeve_points_lps[{p_i}][1]", max_val=_MAX_COORD_MM),
                _exact_float(pt[2], f"{prefix}.geometry.sleeve_points_lps[{p_i}][2]", max_val=_MAX_COORD_MM),
            )
        )
    build_axis = _mirror_unit_vec3(raw_geom["build_up_axis_lps"], f"{prefix}.geometry.build_up_axis_lps")
    bore_diam = _exact_float(
        raw_geom["nominal_sleeve_bore_diameter_mm"],
        f"{prefix}.geometry.nominal_sleeve_bore_diameter_mm",
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_DIM_MM,
    )
    nom_offset = _exact_float(
        raw_geom["nominal_intaglio_offset_mm"],
        f"{prefix}.geometry.nominal_intaglio_offset_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    guide_wall = _exact_float(
        raw_geom["min_guide_wall_thickness_mm"],
        f"{prefix}.geometry.min_guide_wall_thickness_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )

    # Thresholds verification
    max_arch_thr = _exact_float(
        raw_thr["max_arch_span_drift_mm"],
        f"{prefix}.thresholds.max_arch_span_drift_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    max_bore_thr = _exact_float(
        raw_thr["max_sleeve_bore_drift_mm"],
        f"{prefix}.thresholds.max_sleeve_bore_drift_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    min_clr_thr = _exact_float(
        raw_thr["min_residual_intaglio_clearance_mm"],
        f"{prefix}.thresholds.min_residual_intaglio_clearance_mm",
        min_val=-_MAX_DIM_MM,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    max_clr_thr = _exact_float(
        raw_thr["max_residual_intaglio_clearance_mm"],
        f"{prefix}.thresholds.max_residual_intaglio_clearance_mm",
        min_val=-_MAX_DIM_MM,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    if max_clr_thr < min_clr_thr:
        raise GuideSterilizationStepError(f"{prefix}.thresholds: max clearance < min clearance")
    min_wall_margin = _exact_float(
        raw_thr["min_wall_safety_margin_mm"],
        f"{prefix}.thresholds.min_wall_safety_margin_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )

    # Independent mirror recomputation of ALL physical metrics and failure reasons.
    strain_xy = (pct_xy / 100.0) * float(planned_cyc)
    strain_z = (pct_z / 100.0) * float(planned_cyc)
    bx, by, bz = build_axis
    n_pts = len(pts_list)
    exp_max_span = 0.0
    exp_max_drift = 0.0
    if n_pts >= 2:
        norms = [math.hypot(*p) for p in pts_list]
        for i in range(n_pts - 1):
            xi, yi, zi = pts_list[i]
            for j in range(i + 1, n_pts):
                # Subtract endpoints directly to avoid another rounding at a global centroid.
                xj, yj, zj = pts_list[j]
                dx, dy, dz = xj - xi, yj - yi, zj - zi
                if math.dist(pts_list[i], pts_list[j]) <= _ANCHOR_EPS_MM:
                    raise GuideSterilizationStepError(f"{prefix}.geometry: coincident anchors")
                proj_z = dx * bx + dy * by + dz * bz
                d_z = abs(proj_z)
                d_xy = math.hypot(dx - proj_z * bx, dy - proj_z * by, dz - proj_z * bz)
                s_ij = math.hypot(dx, dy, dz)
                noise = _projection_roundoff_mm(max(norms[i], norms[j]), s_ij, build_axis)
                # Only the smaller component can be a projection residual.
                if d_xy < d_z and d_xy <= noise:
                    d_xy = 0.0
                elif d_z < d_xy and d_z <= noise:
                    d_z = 0.0
                dr_ij = math.hypot(d_xy * strain_xy, d_z * strain_z)
                if not (math.isfinite(s_ij) and math.isfinite(dr_ij)):
                    raise GuideSterilizationStepError(f"{prefix}: thermal drift overflow")
                if s_ij > exp_max_span:
                    exp_max_span = s_ij
                if dr_ij > exp_max_drift:
                    exp_max_drift = dr_ij

    exp_bore_drift = bore_diam * max(strain_xy, strain_z)
    exp_clr_min = nom_offset - exp_max_drift
    exp_clr_max = nom_offset + exp_max_drift
    exp_req_wall = min_auto_wall + min_wall_margin

    exp_reasons: List[str] = []
    if cycle_method not in seen_m:
        exp_reasons.append("STERILIZATION_METHOD_INCOMPATIBLE")
    if peak_t > max_cert_t + _mirror_ulp_tol(max_cert_t):
        exp_reasons.append("STERILIZATION_TEMP_EXCEEDED")
    exposure_slack = _mirror_ulp_tol(max_cert_exp) if max_cert_exp > 0.0 else 0.0
    if exp_min > max_cert_exp + exposure_slack:
        exp_reasons.append("STERILIZATION_EXPOSURE_EXCEEDED")
    if planned_cyc > max_cert_cyc:
        exp_reasons.append("STERILIZATION_CYCLES_EXCEEDED")
    if guide_wall < exp_req_wall - _mirror_ulp_tol(exp_req_wall):
        exp_reasons.append("GUIDE_WALL_TOO_THIN_FOR_STERILIZATION")
    arch_slack = _mirror_ulp_tol(max_arch_thr) if max_arch_thr > 0.0 else 0.0
    if exp_max_drift > max_arch_thr + arch_slack:
        exp_reasons.append("ARCH_SPAN_WARPAGE_EXCEEDED")
    if exp_bore_drift > max_bore_thr + _mirror_ulp_tol(max_bore_thr):
        exp_reasons.append("SLEEVE_BORE_WARPAGE_EXCEEDED")
    if (
        exp_clr_min < min_clr_thr - _mirror_ulp_tol(min_clr_thr)
        or exp_clr_max > max_clr_thr + _mirror_ulp_tol(max_clr_thr)
    ):
        exp_reasons.append("INTAGLIO_CLEARANCE_BUDGET_VIOLATION")

    exp_passed = len(exp_reasons) == 0
    exp_status = "PASS" if exp_passed else "FAIL"

    # Cross-verify recorded QC fields against independent mirror recomputation.
    n_sleeves = _exact_int(raw_qc["n_sleeves"], f"{prefix}.n_sleeves", min_val=1, max_val=_MAX_SLEEVE_POINTS)
    if n_sleeves != n_pts:
        raise GuideSterilizationStepError(f"{prefix}.n_sleeves mismatch")

    rec_span = _exact_float(raw_qc["max_arch_span_mm"], f"{prefix}.max_arch_span_mm", min_val=0.0, max_val=None)
    rec_drift = _exact_float(
        raw_qc["max_arch_span_drift_mm"], f"{prefix}.max_arch_span_drift_mm", min_val=0.0, max_val=None
    )
    rec_bore = _exact_float(
        raw_qc["sleeve_bore_drift_mm"], f"{prefix}.sleeve_bore_drift_mm", min_val=0.0, max_val=None
    )
    rec_clr_min = _exact_float(
        raw_qc["residual_intaglio_clearance_min_mm"],
        f"{prefix}.residual_intaglio_clearance_min_mm",
        min_val=None,
        max_val=None,
    )
    rec_clr_max = _exact_float(
        raw_qc["residual_intaglio_clearance_max_mm"],
        f"{prefix}.residual_intaglio_clearance_max_mm",
        min_val=None,
        max_val=None,
    )
    rec_wall = _exact_float(
        raw_qc["required_min_wall_mm"], f"{prefix}.required_min_wall_mm", min_val=0.0, max_val=None
    )
    for fname, actual_v, exp_v in (
        ("max_arch_span_mm", rec_span, exp_max_span),
        ("max_arch_span_drift_mm", rec_drift, exp_max_drift),
        ("sleeve_bore_drift_mm", rec_bore, exp_bore_drift),
        ("residual_intaglio_clearance_min_mm", rec_clr_min, exp_clr_min),
        ("residual_intaglio_clearance_max_mm", rec_clr_max, exp_clr_max),
        ("required_min_wall_mm", rec_wall, exp_req_wall),
    ):
        if abs(actual_v - exp_v) > _REVERIFY_REL_TOL * max(1.0, abs(exp_v)):
            raise GuideSterilizationStepError(f"{prefix}.{fname}: independent physics mirror mismatch")

    qc_passed = raw_qc["passed"]
    qc_status = raw_qc["status"]
    if type(qc_passed) is not bool:
        raise GuideSterilizationStepError(f"{prefix}.passed must be exact bool")
    if type(qc_status) is not str or qc_status not in ("PASS", "FAIL"):
        raise GuideSterilizationStepError(f"{prefix}.status invalid")
    try:
        reasons_t = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name=f"{prefix}.failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise GuideSterilizationStepError(str(exc)) from None
    reasons = list(reasons_t)
    if reasons != exp_reasons or qc_passed is not exp_passed or qc_status != exp_status:
        raise GuideSterilizationStepError(f"{prefix}: independent algebraic cross-check failed")

    row: Dict[str, Any] = {
        "case_id": clean_case_id,
        "site_id": clean_site_id,
        "resin_code": resin_code,
        "cycle_id": cycle_id,
        "method": cycle_method,
        "peak_temp_c": peak_t,
        "exposure_min": exp_min,
        "planned_cycles": planned_cyc,
        "status": qc_status,
        "passed": qc_passed,
        "n_sleeves": n_sleeves,
        "max_arch_span_mm": rec_span,
        "max_arch_span_drift_mm": rec_drift,
        "sleeve_bore_drift_mm": rec_bore,
        "residual_intaglio_clearance_min_mm": rec_clr_min,
        "residual_intaglio_clearance_max_mm": rec_clr_max,
        "required_min_wall_mm": rec_wall,
        "min_guide_wall_thickness_mm": guide_wall,
        "build_up_axis_lps": build_axis,
        "thresholds": {
            "max_arch_span_drift_mm": max_arch_thr,
            "max_sleeve_bore_drift_mm": max_bore_thr,
            "min_residual_intaglio_clearance_mm": min_clr_thr,
            "max_residual_intaglio_clearance_mm": max_clr_thr,
            "min_wall_safety_margin_mm": min_wall_margin,
        },
        "failure_reasons": reasons,
    }
    return row, reasons


def guide_sterilization_diagnostics(
    qc_results: Sequence[Any],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a read-only, tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON summary.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, rejects canonical/NFKC duplicate
    ``site_id``, and NEVER mutates ``review_graph``.
    """
    clean_tag = _clean_id(case_tag, "case_tag")

    if review_graph is not None:
        _validate_review_graph(review_graph)

    if type(qc_results) not in (list, tuple):
        raise GuideSterilizationStepError("qc_results must be an exact list or tuple of GuideSterilizationQC")
    if len(qc_results) > _MAX_SITES:
        raise GuideSterilizationStepError(f"qc_results exceeds maximum site count ({_MAX_SITES})")

    site_rows: List[Dict[str, Any]] = []
    seen_site_ids: Set[str] = set()
    blocking_reasons: List[str] = []
    n_passed = 0
    n_failed = 0

    max_arch_drift_overall: Optional[float] = None
    max_bore_drift_overall: Optional[float] = None
    min_res_clr_overall: Optional[float] = None
    max_res_clr_overall: Optional[float] = None

    for idx, qc in enumerate(qc_results):
        row, reasons = _verify_and_serialize_site_qc(qc, idx)
        if site_rows and row["case_id"] != site_rows[0]["case_id"]:
            raise GuideSterilizationStepError("qc_results must share one case_id")
        sid_key = unicodedata.normalize("NFKC", row["site_id"])
        if sid_key in seen_site_ids:
            raise GuideSterilizationStepError(f"duplicate site_id at qc_results[{idx}] (0 echo)")
        seen_site_ids.add(sid_key)
        site_rows.append(row)

        if row["status"] == "PASS":
            n_passed += 1
        else:
            n_failed += 1

        for r in reasons:
            if r not in blocking_reasons:
                blocking_reasons.append(r)

        ad = float(row["max_arch_span_drift_mm"])
        if max_arch_drift_overall is None or ad > max_arch_drift_overall:
            max_arch_drift_overall = ad
        bd = float(row["sleeve_bore_drift_mm"])
        if max_bore_drift_overall is None or bd > max_bore_drift_overall:
            max_bore_drift_overall = bd
        cmin = float(row["residual_intaglio_clearance_min_mm"])
        if min_res_clr_overall is None or cmin < min_res_clr_overall:
            min_res_clr_overall = cmin
        cmax = float(row["residual_intaglio_clearance_max_mm"])
        if max_res_clr_overall is None or cmax > max_res_clr_overall:
            max_res_clr_overall = cmax

    if not site_rows:
        overall_status = "UNKNOWN"
    elif n_failed > 0:
        overall_status = "FAIL"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "diagnostics_kind": "guide_sterilization_qc",
        "case_tag": clean_tag,
        "overall_status": overall_status,
        "status": overall_status,
        "passed": overall_status == "PASS",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "approval": "not_approved",
        "phi_free": True,
        "n_sites": len(site_rows),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "max_arch_span_drift_mm_overall": max_arch_drift_overall,
        "max_sleeve_bore_drift_mm_overall": max_bore_drift_overall,
        "min_residual_intaglio_clearance_mm_overall": min_res_clr_overall,
        "max_residual_intaglio_clearance_mm_overall": max_res_clr_overall,
        "blocking_reasons": blocking_reasons,
        "sites": site_rows,
    }

    try:
        _validate_clean_nested_payload(payload)
    except PhiF06GuardError as exc:
        raise GuideSterilizationStepError(str(exc)) from None

    _json_dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload


# ===========================================================================
# Wave 26 Slice 5 (#210 ADAPTER-GUIDE-STERILIZATION-QC)
# Pure-Python chairside adapter, hardened zero-echo preset loader & formatter
# ===========================================================================

from collections.abc import (
    Mapping as _a210_Mapping,
)
from dataclasses import (
    fields as _a210_dc_fields,
)
import os as _a210_os
from pathlib import (
    Path as _a210_Path,
)
import stat as _a210_stat
import sys as _a210_sys
from typing import (
    Union as _a210_Union,
)

from ivn.guide_sterilization_qc import (
    GuideResinThermalProfileSpec as _a210_RESIN_CLS,
    GuideSterilizationGeometrySpec as _a210_GEOM_CLS,
    GuideSterilizationQC as _a210_QC_CLS,
    GuideSterilizationQCError as _a210_QC_ERROR_CLS,
    GuideSterilizationThresholds as _a210_THR_CLS,
    SterilizationCycleSpec as _a210_CYCLE_CLS,
    evaluate_guide_sterilization_qc as _a210_EVAL_QC,
)

# Module-load private bindings so post-import monkeypatching cannot weaken checks.
_a210_JSON_LOADS = json.loads
_a210_JSON_DECODE_ERROR = json.JSONDecodeError
_a210_JSON_DUMPS = json.dumps
_a210_ISFINITE = math.isfinite
_a210_HYPOT = math.hypot
_a210_COPYSIGN = math.copysign
_a210_DIST = math.dist
_a210_FREXP = math.frexp
_a210_LDEXP = math.ldexp
_a210_SQRT = math.sqrt
_a210_UNICODEDATA_NORM = unicodedata.normalize
_a210_PHI_F06_GUARD_ERROR = PhiF06GuardError
_a210_VALIDATE_CLEAN_TEXT_ID = validate_clean_identifier
_a210_IDENTIFIER_VIOLATION = _identifier_violation
_a210_VALIDATE_REVIEW_GRAPH = _validate_review_graph
_a210_DIAGNOSTICS_FN = guide_sterilization_diagnostics

DEFAULT_GUIDE_STERILIZATION_QC_PRESET: _a210_Path = (
    _a210_Path(__file__).resolve().parents[4] / "config" / "presets" / "guide_sterilization_qc_ivn.json"
)
_a210_MAX_PRESET_BYTES: int = 65536
_a210_MAX_DISCLAIMER_CHARS: int = 1024
_a210_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a210_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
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
_a210_PRESET_ASSUMPTIONS_KEYS: FrozenSet[str] = frozenset(
    {
        "resin_code",
        "allowed_methods",
        "max_certified_temp_c",
        "max_certified_exposure_min",
        "max_certified_cycles",
        "linear_thermal_warpage_pct_xy",
        "linear_thermal_warpage_pct_z",
        "min_autoclave_wall_mm",
        "default_cycle_id",
        "default_method",
        "default_peak_temp_c",
        "default_exposure_min",
        "default_planned_cycles",
    }
)
_a210_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _a210_dc_fields(_a210_THR_CLS))
_a210_SLEEVE_PLACEMENT_KEYS: FrozenSet[str] = frozenset(
    {
        "sleeve",
        "axis_lps",
        "platform_lps",
        "bottom_center_lps",
        "top_center_lps",
        "reference_point_lps",
    }
)
_a210_SLEEVE_SPEC_KEYS: FrozenSet[str] = frozenset(
    {
        "inner_diameter_mm",
        "outer_diameter_mm",
        "height_mm",
        "offset_mm",
        "lip",
    }
)
_a210_LIP_SPEC_KEYS: FrozenSet[str] = frozenset({"diameter_mm", "height_mm"})
_a210_SEAT_SPEC_KEYS: FrozenSet[str] = frozenset(
    {
        "seat_diameter_mm",
        "channel_diameter_mm",
        "opening_side",
        "shoulder_from_bottom_mm",
    }
)
_a210_SEAT_OPENING_SIDES: FrozenSet[str] = frozenset({"coronal", "apical"})
_a210_ALLOWED_SCALAR_TYPE_NAMES: FrozenSet[str] = frozenset(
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
_a210_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a210_MIN_MEAN_AXIS_NORM: float = 1e-6
_a210_SEAT_MATCH_TOL_MM: float = 1e-9
_a210_MISSING: object = object()

_a210_REASON_RESIN_UNVERIFIED: str = "RESIN_IFU_LOT_UNVERIFIED"
_a210_REASON_PRINTER_UNVERIFIED: str = "PRINTER_CALIBRATION_UNVERIFIED"
_a210_REASON_SINGLE_ANCHOR: str = "CROSS_ARCH_SPAN_SINGLE_ANCHOR"
_a210_REASON_BUILD_AXIS_ASSUMED: str = "BUILD_AXIS_ASSUMED"
_a210_REASON_DRILL_STOP_UNMODELED: str = "DRILL_STOP_HOUSING_NOT_MODELED"

_a210_ADAPTER_REASONS: FrozenSet[str] = frozenset(
    {
        _a210_REASON_RESIN_UNVERIFIED,
        _a210_REASON_PRINTER_UNVERIFIED,
        _a210_REASON_SINGLE_ANCHOR,
        _a210_REASON_BUILD_AXIS_ASSUMED,
        _a210_REASON_DRILL_STOP_UNMODELED,
    }
)
_a210_ALLOWED_BUILD_AXIS_SOURCES: FrozenSet[str] = frozenset(
    {
        "caller",
        "neg_insertion_direction",
        "mean_neg_sleeve_axis",
        "unmodeled_drill_stop",
    }
)
_a210_METHOD_LABELS_VI: Dict[str, str] = {
    "steam_121c": "hấp hơi nước 121 độ C",
    "steam_134c": "hấp hơi nước 134 độ C",
    "cold_chemical": "ngâm khử khuẩn lạnh",
    "h2o2_plasma": "plasma H2O2",
    "eto_gas": "khí EtO",
}
_a210_UNKNOWN_STATUS: str = (
    "QC tiệt trùng và biến dạng nhiệt máng hướng dẫn: UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)

__all__ = [
    *__all__,
    "DEFAULT_GUIDE_STERILIZATION_QC_PRESET",
    "GuideSterilizationQCPreset",
    "load_guide_sterilization_qc_preset",
    "evaluate_guide_result_sterilization_qc",
    "format_guide_sterilization_qc_status",
]


class GuideSterilizationQCPreset:
    """Immutable validated chairside preset for surgical guide sterilization & thermal-warpage QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "resin_profile",
        "cycle",
        "thresholds",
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
        resin_profile: _a210_RESIN_CLS,
        cycle: _a210_CYCLE_CLS,
        thresholds: _a210_THR_CLS,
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
        object.__setattr__(self, "resin_profile", resin_profile)
        object.__setattr__(self, "cycle", cycle)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"GuideSterilizationQCPreset is immutable; cannot set attribute {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"GuideSterilizationQCPreset is immutable; cannot delete attribute {name!r}")

    def _as_tuple(self) -> Tuple[Any, ...]:
        return (
            self.schema_version,
            self.preset_id,
            self.preset_source,
            self.resin_profile,
            self.cycle,
            self.thresholds,
            self.disclaimer_vi,
            self.frame,
            self.units,
            self.evidence_tier,
            self.review_mode,
            self.requires_doctor_confirmation,
        )

    def __eq__(self, other: object) -> bool:
        if type(other) is not GuideSterilizationQCPreset:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        return (
            "GuideSterilizationQCPreset("
            f"schema_version={self.schema_version!r}, "
            f"preset_id={self.preset_id!r}, "
            f"preset_source={self.preset_source!r}, "
            f"resin_profile={self.resin_profile!r}, "
            f"cycle={self.cycle!r}, "
            f"thresholds={self.thresholds!r}, "
            f"disclaimer_vi={self.disclaimer_vi!r}, "
            f"frame={self.frame!r}, "
            f"units={self.units!r}, "
            f"evidence_tier={self.evidence_tier!r}, "
            f"review_mode={self.review_mode!r}, "
            f"requires_doctor_confirmation={self.requires_doctor_confirmation!r})"
        )


def _a210_clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _a210_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a210_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64:
        return False
    if not _a210_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a210_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a210_clean_token(value: object, field_name: str, error_code: str) -> str:
    if not _a210_is_valid_preset_token(value):
        raise GuideSterilizationStepError(error_code)
    try:
        cleaned = _a210_VALIDATE_CLEAN_TEXT_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except _a210_PHI_F06_GUARD_ERROR:
        raise GuideSterilizationStepError(error_code) from None
    if _a210_IDENTIFIER_VIOLATION(cleaned) is not None:
        raise GuideSterilizationStepError(error_code)
    return cleaned


def _a210_clean_spec_id(value: object, field_name: str, error_code: str) -> str:
    if type(value) is not str or "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise GuideSterilizationStepError(error_code)
    try:
        cleaned = _a210_VALIDATE_CLEAN_TEXT_ID(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a210_PHI_F06_GUARD_ERROR:
        raise GuideSterilizationStepError(error_code) from None
    if _a210_IDENTIFIER_VIOLATION(cleaned) is not None:
        raise GuideSterilizationStepError(error_code)
    return cleaned


def _a210_clean_case_tag(value: object) -> str:
    try:
        cleaned = _a210_VALIDATE_CLEAN_TEXT_ID(
            value,
            field_name="case_tag",
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except _a210_PHI_F06_GUARD_ERROR:
        raise GuideSterilizationStepError("case_tag: INVALID_CASE_TAG") from None
    if _a210_IDENTIFIER_VIOLATION(cleaned) is not None:
        raise GuideSterilizationStepError("case_tag: INVALID_CASE_TAG")
    return cleaned


def _a210_reject_non_finite_constant(_token: str) -> Any:
    raise GuideSterilizationStepError("guide_sterilization_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a210_reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a210_preset_exact_float(
    value: object,
    *,
    min_val: float,
    min_inclusive: bool,
    max_val: float,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: NUMERIC_OVERFLOW") from None
    if not _a210_ISFINITE(fv):
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a210_COPYSIGN(1.0, fv) < 0.0:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: NEGATIVE_ZERO_REJECTED")
    if fv > max_val:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: PARAMETER_OUT_OF_RANGE")
    if min_inclusive:
        if fv < min_val:
            if min_val == 0.0:
                raise GuideSterilizationStepError("guide_sterilization_qc_preset: NEGATIVE_PARAMETER_REJECTED")
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: PARAMETER_OUT_OF_RANGE")
    else:
        if fv <= min_val:
            if min_val == 0.0:
                raise GuideSterilizationStepError("guide_sterilization_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: PARAMETER_OUT_OF_RANGE")
    return _a210_clean_zero(fv)


def _a210_preset_exact_int(value: object, *, min_val: int, max_val: int) -> int:
    if type(value) is not int:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_INTEGER_PARAMETER")
    if value < min_val or value > max_val:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: PARAMETER_OUT_OF_RANGE")
    return value


def _a210_validate_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a210_MAX_DISCLAIMER_CHARS:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_DISCLAIMER")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_DISCLAIMER")
    try:
        cleaned = _a210_VALIDATE_CLEAN_TEXT_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a210_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a210_PHI_F06_GUARD_ERROR:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_DISCLAIMER") from None
    if _a210_IDENTIFIER_VIOLATION(cleaned) is not None:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_DISCLAIMER")
    return cleaned


def _a210_is_macos_root_alias(path: _a210_Path) -> bool:
    return _a210_sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a210_assert_not_symlink_or_junction(cur: _a210_Path) -> None:
    if _a210_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a210_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a210_os.lstat(cur)
    except GuideSterilizationStepError:
        raise
    except OSError:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _a210_stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _a210_WINDOWS_SYMLINK_REPARSE_TAGS:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: SYMLINK_PATH_REJECTED")


def _a210_assert_no_symlink_chain(path: _a210_Path) -> None:
    """Reject symlinks/junctions anywhere along the lexical parent chain or leaf."""
    if not path.is_absolute():
        cur: Optional[_a210_Path] = None
        for part in path.parts:
            cur = _a210_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a210_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a210_Path.cwd() / path
        except OSError:
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        # Start at anchor + parts[1]; never lstat the anchor itself (drive root or UNC root).
        cur_abs = _a210_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a210_assert_not_symlink_or_junction(cur_abs)


def _a210_read_regular_preset_text(path: _a210_Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _a210_assert_no_symlink_chain(path)
    try:
        lst = _a210_os.lstat(path)
    except OSError:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a210_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a210_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a210_stat.S_ISREG(lst.st_mode)
    ):
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a210_MAX_PRESET_BYTES:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a210_os.lstat(resolved)
    except OSError:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a210_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a210_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a210_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a210_MAX_PRESET_BYTES:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a210_os.O_RDONLY | getattr(_a210_os, "O_NOFOLLOW", 0)
    try:
        fd = _a210_os.open(_a210_os.fspath(path), flags)
    except OSError:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a210_os.fstat(fd)
        if (
            not _a210_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a210_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a210_os.read(fd, _a210_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a210_MAX_PRESET_BYTES:
                raise GuideSterilizationStepError("guide_sterilization_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except GuideSterilizationStepError:
        raise
    except OSError:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a210_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_UTF8") from None


def load_guide_sterilization_qc_preset(
    preset_path: Optional[_a210_Union[_a210_Path, str, _a210_os.PathLike]] = None,
) -> GuideSterilizationQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/guide_sterilization_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_GUIDE_STERILIZATION_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: EMPTY_PRESET_PATH")
        path = _a210_Path(preset_path)
    elif isinstance(preset_path, _a210_os.PathLike):
        try:
            raw_fspath = _a210_os.fspath(preset_path)
        except (TypeError, ValueError):
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: EMPTY_PRESET_PATH")
        path = _a210_Path(raw_fspath)
    else:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_PRESET_PATH")

    text = _a210_read_regular_preset_text(path)
    try:
        raw = _a210_JSON_LOADS(
            text,
            parse_constant=_a210_reject_non_finite_constant,
            object_pairs_hook=_a210_reject_duplicate_keys,
        )
    except GuideSterilizationStepError:
        raise
    except (_a210_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a210_PRESET_TOP_KEYS:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = _a210_clean_token(
        raw["preset_id"],
        "preset_id",
        "guide_sterilization_qc_preset: INVALID_PRESET_ID",
    )

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a210_ALLOWED_PRESET_SOURCES:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a210_validate_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a210_PRESET_ASSUMPTIONS_KEYS:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    resin_code = _a210_clean_token(
        assumptions["resin_code"],
        "resin_code",
        "guide_sterilization_qc_preset: INVALID_RESIN_CODE",
    )
    raw_allowed = assumptions["allowed_methods"]
    if type(raw_allowed) is not list or len(raw_allowed) == 0 or len(raw_allowed) > len(_ALLOWED_METHODS):
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_ALLOWED_METHODS")
    seen_methods: Set[str] = set()
    allowed_methods_list: List[str] = []
    for item in raw_allowed:
        if type(item) is not str or item not in _ALLOWED_METHODS or item in seen_methods:
            raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_ALLOWED_METHODS")
        seen_methods.add(item)
        allowed_methods_list.append(item)

    max_cert_t = _a210_preset_exact_float(
        assumptions["max_certified_temp_c"],
        min_val=_MIN_TEMP_C,
        min_inclusive=False,
        max_val=_MAX_TEMP_C,
    )
    max_cert_exp = _a210_preset_exact_float(
        assumptions["max_certified_exposure_min"],
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_EXPOSURE_MIN,
    )
    max_cert_cyc = _a210_preset_exact_int(
        assumptions["max_certified_cycles"],
        min_val=1,
        max_val=_MAX_CYCLES,
    )
    warp_xy = _a210_preset_exact_float(
        assumptions["linear_thermal_warpage_pct_xy"],
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_WARPAGE_PCT,
    )
    warp_z = _a210_preset_exact_float(
        assumptions["linear_thermal_warpage_pct_z"],
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_WARPAGE_PCT,
    )
    min_auto_wall = _a210_preset_exact_float(
        assumptions["min_autoclave_wall_mm"],
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )

    cycle_id = _a210_clean_token(
        assumptions["default_cycle_id"],
        "default_cycle_id",
        "guide_sterilization_qc_preset: INVALID_CYCLE_ID",
    )
    def_method = assumptions["default_method"]
    if type(def_method) is not str or def_method not in _ALLOWED_METHODS:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_DEFAULT_METHOD")
    def_peak_t = _a210_preset_exact_float(
        assumptions["default_peak_temp_c"],
        min_val=_MIN_TEMP_C,
        min_inclusive=False,
        max_val=_MAX_TEMP_C,
    )
    def_exp = _a210_preset_exact_float(
        assumptions["default_exposure_min"],
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_EXPOSURE_MIN,
    )
    def_cyc = _a210_preset_exact_int(
        assumptions["default_planned_cycles"],
        min_val=1,
        max_val=_MAX_CYCLES,
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _a210_THR_FIELDS:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_PARAMETERS_SECTION")

    thr_arch = _a210_preset_exact_float(
        params["max_arch_span_drift_mm"],
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    thr_bore = _a210_preset_exact_float(
        params["max_sleeve_bore_drift_mm"],
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    thr_clr_min = _a210_preset_exact_float(
        params["min_residual_intaglio_clearance_mm"],
        min_val=-_MAX_DIM_MM,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    thr_clr_max = _a210_preset_exact_float(
        params["max_residual_intaglio_clearance_mm"],
        min_val=-_MAX_DIM_MM,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    if thr_clr_max < thr_clr_min:
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_CLEARANCE_RANGE")
    thr_margin = _a210_preset_exact_float(
        params["min_wall_safety_margin_mm"],
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )

    try:
        resin_profile = _a210_RESIN_CLS(
            resin_code=resin_code,
            allowed_methods=tuple(allowed_methods_list),
            max_certified_temp_c=max_cert_t,
            max_certified_exposure_min=max_cert_exp,
            max_certified_cycles=max_cert_cyc,
            linear_thermal_warpage_pct_xy=warp_xy,
            linear_thermal_warpage_pct_z=warp_z,
            min_autoclave_wall_mm=min_auto_wall,
        )
        cycle = _a210_CYCLE_CLS(
            cycle_id=cycle_id,
            method=def_method,
            peak_temp_c=def_peak_t,
            exposure_min=def_exp,
            planned_cycles=def_cyc,
        )
        thresholds = _a210_THR_CLS(
            max_arch_span_drift_mm=thr_arch,
            max_sleeve_bore_drift_mm=thr_bore,
            min_residual_intaglio_clearance_mm=thr_clr_min,
            max_residual_intaglio_clearance_mm=thr_clr_max,
            min_wall_safety_margin_mm=thr_margin,
        )
    except (_a210_QC_ERROR_CLS, ValueError, TypeError):
        raise GuideSterilizationStepError("guide_sterilization_qc_preset: INVALID_PRESET_SPECS") from None

    return GuideSterilizationQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        resin_profile=resin_profile,
        cycle=cycle,
        thresholds=thresholds,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a210_coerce_float(value: object, code_prefix: str) -> float:
    """Accept exact Python int/float or concrete NumPy numeric scalar (reject bool/subclasses/NaN/Inf)."""
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise GuideSterilizationStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a210_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise GuideSterilizationStepError(f"{code_prefix}: INVALID_NUMERIC_TYPE")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GuideSterilizationStepError(f"{code_prefix}: INVALID_NUMERIC_VALUE") from None
    if not _a210_ISFINITE(fv):
        raise GuideSterilizationStepError(f"{code_prefix}: NON_FINITE_NUMBER")
    return _a210_clean_zero(fv)


def _a210_coerce_bounded_float(
    value: object,
    code_prefix: str,
    *,
    min_val: float,
    min_inclusive: bool,
    max_val: float,
) -> float:
    fv = _a210_coerce_float(value, code_prefix)
    if min_inclusive:
        if fv < min_val:
            raise GuideSterilizationStepError(f"{code_prefix}: OUT_OF_RANGE")
    else:
        if fv <= min_val:
            raise GuideSterilizationStepError(f"{code_prefix}: OUT_OF_RANGE")
    if fv > max_val:
        raise GuideSterilizationStepError(f"{code_prefix}: OUT_OF_RANGE")
    return fv


def _a210_coerce_vec3(
    value: object,
    code_prefix: str,
    *,
    max_abs: Optional[float] = _MAX_COORD_MM,
) -> Tuple[float, float, float]:
    """Coerce a 3-vector (tuple, list, or 1D non-bool ndarray) into a plain float 3-tuple."""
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
            raise GuideSterilizationStepError(f"{code_prefix}: INVALID_VEC3")
        raw_seq = value.tolist()  # type: ignore[union-attr]
        if type(raw_seq) is not list:
            raise GuideSterilizationStepError(f"{code_prefix}: INVALID_VEC3")
    else:
        raise GuideSterilizationStepError(f"{code_prefix}: INVALID_VEC3")

    if len(raw_seq) != 3:
        raise GuideSterilizationStepError(f"{code_prefix}: INVALID_VEC3")
    out = (
        _a210_coerce_float(raw_seq[0], code_prefix),
        _a210_coerce_float(raw_seq[1], code_prefix),
        _a210_coerce_float(raw_seq[2], code_prefix),
    )
    if max_abs is not None and max(abs(out[0]), abs(out[1]), abs(out[2])) > max_abs:
        raise GuideSterilizationStepError(f"{code_prefix}: COORD_MAGNITUDE_EXCEEDED")
    return out


def _a210_scaled_normalize_vec3(
    vec: Tuple[float, float, float],
    code_prefix: str,
) -> Tuple[float, float, float]:
    ax, ay, az = vec
    scale = max(abs(ax), abs(ay), abs(az))
    if not _a210_ISFINITE(scale) or scale == 0.0:
        raise GuideSterilizationStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    _, exp = _a210_FREXP(scale)
    sx = _a210_LDEXP(ax, -exp)
    sy = _a210_LDEXP(ay, -exp)
    sz = _a210_LDEXP(az, -exp)
    nrm = _a210_SQRT(sx * sx + sy * sy + sz * sz)
    if not _a210_ISFINITE(nrm) or nrm <= 0.0:
        raise GuideSterilizationStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    ux, uy, uz = sx / nrm, sy / nrm, sz / nrm
    if not (_a210_ISFINITE(ux) and _a210_ISFINITE(uy) and _a210_ISFINITE(uz)):
        raise GuideSterilizationStepError(f"{code_prefix}: ZERO_OR_NONFINITE_DIRECTION")
    return (_a210_clean_zero(ux), _a210_clean_zero(uy), _a210_clean_zero(uz))


def _a210_parse_seat_dict(raw: Any, code_prefix: str) -> Tuple[float, float, str, float]:
    if not _plain_dict(raw) or set(raw.keys()) != _a210_SEAT_SPEC_KEYS:
        raise GuideSterilizationStepError(f"{code_prefix}: INVALID_SEAT_SPEC")
    seat_d = _a210_coerce_bounded_float(
        raw["seat_diameter_mm"],
        code_prefix,
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_DIM_MM,
    )
    chan_d = _a210_coerce_bounded_float(
        raw["channel_diameter_mm"],
        code_prefix,
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_DIM_MM,
    )
    opening = raw["opening_side"]
    if type(opening) is not str or opening not in _a210_SEAT_OPENING_SIDES:
        raise GuideSterilizationStepError(f"{code_prefix}: INVALID_SEAT_OPENING_SIDE")
    shoulder = _a210_coerce_bounded_float(
        raw["shoulder_from_bottom_mm"],
        code_prefix,
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_DIM_MM,
    )
    return (seat_d, chan_d, opening, shoulder)


def _a210_check_guide_seat_matches(
    guide_seat: Any,
    gp_seat_tuple: Optional[Tuple[float, float, str, float]],
) -> None:
    if gp_seat_tuple is None:
        if guide_seat is not None:
            raise GuideSterilizationStepError("guide.seats: SEAT_MISMATCH")
        return
    if guide_seat is None or type(guide_seat) is dict:
        raise GuideSterilizationStepError("guide.seats: SEAT_MISMATCH")
    gs_seat_d = getattr(guide_seat, "seat_diameter_mm", _a210_MISSING)
    gs_chan_d = getattr(guide_seat, "channel_diameter_mm", _a210_MISSING)
    gs_open = getattr(guide_seat, "opening_side", _a210_MISSING)
    gs_sh = getattr(guide_seat, "shoulder_from_bottom_mm", _a210_MISSING)
    if _a210_MISSING in (gs_seat_d, gs_chan_d, gs_open, gs_sh):
        raise GuideSterilizationStepError("guide.seats: SEAT_MISMATCH")
    seat_d = _a210_coerce_bounded_float(
        gs_seat_d, "guide.seats", min_val=0.0, min_inclusive=False, max_val=_MAX_DIM_MM
    )
    chan_d = _a210_coerce_bounded_float(
        gs_chan_d, "guide.seats", min_val=0.0, min_inclusive=False, max_val=_MAX_DIM_MM
    )
    if type(gs_open) is not str or gs_open not in _a210_SEAT_OPENING_SIDES:
        raise GuideSterilizationStepError("guide.seats: SEAT_MISMATCH")
    sh = _a210_coerce_bounded_float(
        gs_sh, "guide.seats", min_val=0.0, min_inclusive=False, max_val=_MAX_DIM_MM
    )
    if (
        abs(seat_d - gp_seat_tuple[0]) > _a210_SEAT_MATCH_TOL_MM
        or abs(chan_d - gp_seat_tuple[1]) > _a210_SEAT_MATCH_TOL_MM
        or gs_open != gp_seat_tuple[2]
        or abs(sh - gp_seat_tuple[3]) > _a210_SEAT_MATCH_TOL_MM
    ):
        raise GuideSterilizationStepError("guide.seats: SEAT_MISMATCH")


def _a210_combine_verdict(
    upstream_status: str,
    upstream_reasons: Tuple[str, ...],
    adapter_reasons: Tuple[str, ...],
) -> Tuple[str, bool, Tuple[str, ...]]:
    """Shared X-5 downgrade rule: FAIL > UNKNOWN > PASS with order-preserving dedup."""
    combined: List[str] = []
    for reason in upstream_reasons:
        if reason not in combined:
            combined.append(reason)
    for reason in adapter_reasons:
        if reason not in combined:
            combined.append(reason)
    if upstream_status == "FAIL":
        eff_status = "FAIL"
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        eff_status = "UNKNOWN"
    else:
        eff_status = "PASS"
    return (eff_status, eff_status == "PASS", tuple(combined))


def evaluate_guide_result_sterilization_qc(
    result: Any,
    *,
    verified_resin_profile: Optional[Any] = None,
    verified_cycle: Optional[Any] = None,
    resin_ifu_lot_verified: bool = False,
    printer_calibration_verified: bool = False,
    build_up_axis_lps: Optional[Any] = None,
    preset_path: Optional[_a210_Union[_a210_Path, str, _a210_os.PathLike]] = None,
    case_tag: str = "guide_step7_steril",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pure-Python chairside adapter for V2-158 surgical guide sterilization & thermal-warpage QC.

    - Strictly read-only on ``result`` / ``result.metadata`` and ``review_graph``.
    - Evaluates ONE ``GuideSterilizationQC`` per sleeve (``SLV-01..SLV-NN``) with full
      anchor points ``sleeve_points_lps`` and each sleeve's own carved bore diameter
      (``max(seat_diameter_mm, channel_diameter_mm)`` for stepped seats — worst-case thermal
      drift while noting that in the sleeveless research path the drilling-fit bore is the
      channel — or ``inner_diameter_mm + bore_gap_mm`` for plain bores).
    - Non-raising ``UNKNOWN`` (``DRILL_STOP_HOUSING_NOT_MODELED``) when drill-stop housing
      geometry is present and unmodeled in ``metadata["sleeves"]``.
    - Enforces exact ``bool`` verification flags, anti-forgery explicit specs requirement,
      single-anchor span downgrade (``CROSS_ARCH_SPAN_SINGLE_ANCHOR``), assumed build-axis
      downgrade (``BUILD_AXIS_ASSUMED``), and zero metadata echo.
    """
    clean_case_tag = _a210_clean_case_tag(case_tag)

    if review_graph is not None:
        _a210_VALIDATE_REVIEW_GRAPH(review_graph)

    preset = load_guide_sterilization_qc_preset(preset_path)

    # X-4: Verification flags must be exact Python bool.
    if type(resin_ifu_lot_verified) is not bool:
        raise GuideSterilizationStepError("resin_ifu_lot_verified: INVALID_FLAG_TYPE")
    if type(printer_calibration_verified) is not bool:
        raise GuideSterilizationStepError("printer_calibration_verified: INVALID_FLAG_TYPE")

    # 210-4: Anti-forgery — if either attestation flag is True, BOTH verified specs are mandatory.
    if verified_resin_profile is not None:
        if type(verified_resin_profile) is not _a210_RESIN_CLS:
            raise GuideSterilizationStepError("verified_resin_profile: INVALID_RESIN_PROFILE_TYPE")
        try:
            _a210_RESIN_CLS.validate(verified_resin_profile)
        except (_a210_QC_ERROR_CLS, _a210_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideSterilizationStepError("verified_resin_profile: INVALID_RESIN_PROFILE") from None

    if verified_cycle is not None:
        if type(verified_cycle) is not _a210_CYCLE_CLS:
            raise GuideSterilizationStepError("verified_cycle: INVALID_CYCLE_TYPE")
        try:
            _a210_CYCLE_CLS.validate(verified_cycle)
        except (_a210_QC_ERROR_CLS, _a210_PHI_F06_GUARD_ERROR, ValueError, TypeError):
            raise GuideSterilizationStepError("verified_cycle: INVALID_CYCLE") from None

    if (resin_ifu_lot_verified or printer_calibration_verified) and (
        verified_resin_profile is None or verified_cycle is None
    ):
        raise GuideSterilizationStepError("sterilization_verification: EXPLICIT_VERIFIED_SPECS_REQUIRED")

    eff_resin = verified_resin_profile if verified_resin_profile is not None else preset.resin_profile
    eff_cycle = verified_cycle if verified_cycle is not None else preset.cycle

    caller_build_axis: Optional[Tuple[float, float, float]] = None
    if build_up_axis_lps is not None:
        raw_ba = _a210_coerce_vec3(build_up_axis_lps, "build_up_axis_lps", max_abs=None)
        caller_build_axis = _a210_scaled_normalize_vec3(raw_ba, "build_up_axis_lps")

    # Validate GuidePipelineResult structure (strictly read-only).
    if result is None:
        raise GuideSterilizationStepError("result: INVALID_GUIDE_RESULT")
    guide = getattr(result, "guide", None)
    metadata = getattr(result, "metadata", None)
    if guide is None or not _plain_dict(metadata):
        raise GuideSterilizationStepError("result: INVALID_GUIDE_RESULT")

    guide_seats = getattr(guide, "seats", None)
    if type(guide_seats) not in (tuple, list):
        raise GuideSterilizationStepError("result.guide: INVALID_SEATS")

    gp = metadata.get("guide_parameters")
    if not _plain_dict(gp):
        raise GuideSterilizationStepError("metadata.guide_parameters: INVALID_GUIDE_PARAMETERS")
    for req_key in ("thickness_mm", "offset_mm", "bore_gap_mm", "n_sleeves", "seats"):
        if req_key not in gp:
            raise GuideSterilizationStepError("metadata.guide_parameters: MISSING_REQUIRED_KEY")

    gp_thickness_mm = _a210_coerce_bounded_float(
        gp["thickness_mm"],
        "guide_parameters.thickness_mm",
        min_val=0.0,
        min_inclusive=False,
        max_val=_MAX_DIM_MM,
    )
    gp_offset_mm = _a210_coerce_bounded_float(
        gp["offset_mm"],
        "guide_parameters.offset_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    gp_bore_gap_mm = _a210_coerce_bounded_float(
        gp["bore_gap_mm"],
        "guide_parameters.bore_gap_mm",
        min_val=0.0,
        min_inclusive=True,
        max_val=_MAX_DIM_MM,
    )
    n_sleeves = gp["n_sleeves"]
    if type(n_sleeves) is not int or n_sleeves < 1 or n_sleeves > _MAX_SITES:
        raise GuideSterilizationStepError("guide_parameters.n_sleeves: OUT_OF_RANGE")

    gp_seats = gp["seats"]
    if type(gp_seats) is not list or len(gp_seats) != n_sleeves or len(guide_seats) != n_sleeves:
        raise GuideSterilizationStepError("guide_parameters.seats: LENGTH_MISMATCH")

    # X-2: Require exact nested metadata["sleeves"][i]["sleeve"][...] structure.
    md_sleeves = metadata.get("sleeves")
    if type(md_sleeves) is not list or len(md_sleeves) != n_sleeves:
        raise GuideSterilizationStepError("metadata.sleeves: INVALID_SLEEVES_LIST")

    for idx in range(n_sleeves):
        s_entry = md_sleeves[idx]
        if not _plain_dict(s_entry) or set(s_entry.keys()) != _a210_SLEEVE_PLACEMENT_KEYS:
            raise GuideSterilizationStepError("metadata.sleeves: INVALID_SLEEVE_PLACEMENT_ENTRY")
        s_spec = s_entry["sleeve"]
        if not _plain_dict(s_spec) or set(s_spec.keys()) != _a210_SLEEVE_SPEC_KEYS:
            raise GuideSterilizationStepError("metadata.sleeves: INVALID_NESTED_SLEEVE_SPEC")

    sleeve_sources = metadata.get("sleeve_sources")
    if sleeve_sources is not None:
        if type(sleeve_sources) is not list or len(sleeve_sources) != n_sleeves:
            raise GuideSterilizationStepError("metadata.sleeve_sources: INVALID_SLEEVE_SOURCES")
        for ss_entry in sleeve_sources:
            if not _plain_dict(ss_entry):
                raise GuideSterilizationStepError("metadata.sleeve_sources: INVALID_SLEEVE_SOURCE_ENTRY")

    # X-3: Drill-stop housing geometry is not modeled in metadata["sleeves"] -> non-raising UNKNOWN.
    guide_prov = getattr(guide, "provenance", None)
    has_drill_stop = ("drill_stop" in metadata) or (
        type(guide_prov) is dict and "drill_stop" in guide_prov
    )
    if not has_drill_stop and sleeve_sources is not None:
        for idx in range(n_sleeves):
            if gp_seats[idx] is not None and sleeve_sources[idx].get("seat") is None:
                has_drill_stop = True
                break

    if has_drill_stop:
        diag_ds = _a210_DIAGNOSTICS_FN((), case_tag=clean_case_tag, review_graph=review_graph)
        ds_reasons: Tuple[str, ...] = (_a210_REASON_DRILL_STOP_UNMODELED,)
        return {
            "qc_results": (),
            "diagnostics": diag_ds,
            "upstream_status": str(diag_ds["status"]),
            "status": "UNKNOWN",
            "passed": False,
            "failure_reasons": ds_reasons,
            "adapter_reasons": ds_reasons,
            "preset_id": preset.preset_id,
            "preset_source": preset.preset_source,
            "evidence_tier": "ESTIMATED",
            "review_mode": "draft_ai",
            "requires_doctor_confirmation": True,
            "caller_attested_resin_ifu_lot": resin_ifu_lot_verified,
            "caller_attested_printer_calibration": printer_calibration_verified,
            "build_axis_assumed": caller_build_axis is None,
            "build_axis_source": "unmodeled_drill_stop",
            "drill_stop_unmodeled": True,
            "n_sleeves": n_sleeves,
            "site_ids": (),
            "resin_code": eff_resin.resin_code,
            "cycle_id": eff_cycle.cycle_id,
            "method": eff_cycle.method,
            "peak_temp_c": eff_cycle.peak_temp_c,
            "exposure_min": eff_cycle.exposure_min,
            "planned_cycles": eff_cycle.planned_cycles,
            "min_guide_wall_thickness_mm": None,
            "disclaimer_vi": preset.disclaimer_vi,
        }

    # Normal (non-drill-stop) path: extract & cross-verify sleeves, seats, walls, and build axis.
    centers: List[Tuple[float, float, float]] = []
    axis_units: List[Tuple[float, float, float]] = []
    bore_diameters: List[float] = []
    collar_walls: List[float] = []

    for idx in range(n_sleeves):
        gp_seat_raw = gp_seats[idx]
        gp_seat_parsed: Optional[Tuple[float, float, str, float]] = (
            None if gp_seat_raw is None else _a210_parse_seat_dict(gp_seat_raw, "guide_parameters.seats")
        )
        _a210_check_guide_seat_matches(guide_seats[idx], gp_seat_parsed)

        if sleeve_sources is not None:
            ss_seat_raw = sleeve_sources[idx].get("seat")
            if ss_seat_raw is not None:
                if gp_seat_parsed is None:
                    raise GuideSterilizationStepError("metadata.sleeve_sources: SEAT_MISMATCH")
                ss_parsed = _a210_parse_seat_dict(ss_seat_raw, "metadata.sleeve_sources.seat")
                if (
                    abs(ss_parsed[0] - gp_seat_parsed[0]) > _a210_SEAT_MATCH_TOL_MM
                    or abs(ss_parsed[1] - gp_seat_parsed[1]) > _a210_SEAT_MATCH_TOL_MM
                    or ss_parsed[2] != gp_seat_parsed[2]
                    or abs(ss_parsed[3] - gp_seat_parsed[3]) > _a210_SEAT_MATCH_TOL_MM
                ):
                    raise GuideSterilizationStepError("metadata.sleeve_sources: SEAT_MISMATCH")

        s_entry = md_sleeves[idx]
        s_spec = s_entry["sleeve"]

        inner_d = _a210_coerce_bounded_float(
            s_spec["inner_diameter_mm"],
            "sleeves.sleeve.inner_diameter_mm",
            min_val=0.0,
            min_inclusive=False,
            max_val=_MAX_DIM_MM,
        )
        outer_d = _a210_coerce_bounded_float(
            s_spec["outer_diameter_mm"],
            "sleeves.sleeve.outer_diameter_mm",
            min_val=0.0,
            min_inclusive=False,
            max_val=_MAX_DIM_MM,
        )
        _a210_coerce_bounded_float(
            s_spec["height_mm"],
            "sleeves.sleeve.height_mm",
            min_val=0.0,
            min_inclusive=False,
            max_val=_MAX_DIM_MM,
        )
        _a210_coerce_bounded_float(
            s_spec["offset_mm"],
            "sleeves.sleeve.offset_mm",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
        if outer_d <= inner_d:
            raise GuideSterilizationStepError("sleeves.sleeve: OUTER_NOT_GREATER_THAN_INNER")

        lip_raw = s_spec["lip"]
        if lip_raw is not None:
            if not _plain_dict(lip_raw) or set(lip_raw.keys()) != _a210_LIP_SPEC_KEYS:
                raise GuideSterilizationStepError("sleeves.sleeve.lip: INVALID_LIP_SPEC")
            lip_d = _a210_coerce_bounded_float(
                lip_raw["diameter_mm"],
                "sleeves.sleeve.lip.diameter_mm",
                min_val=0.0,
                min_inclusive=False,
                max_val=_MAX_DIM_MM,
            )
            _a210_coerce_bounded_float(
                lip_raw["height_mm"],
                "sleeves.sleeve.lip.height_mm",
                min_val=0.0,
                min_inclusive=False,
                max_val=_MAX_DIM_MM,
            )
            if lip_d <= outer_d:
                raise GuideSterilizationStepError("sleeves.sleeve.lip: LIP_DIAMETER_NOT_GREATER_THAN_OUTER")

        axis_raw = _a210_coerce_vec3(s_entry["axis_lps"], "sleeves.axis_lps", max_abs=None)
        axis_unit = _a210_scaled_normalize_vec3(axis_raw, "sleeves.axis_lps")
        _a210_coerce_vec3(s_entry["platform_lps"], "sleeves.platform_lps", max_abs=_MAX_COORD_MM)
        bottom = _a210_coerce_vec3(s_entry["bottom_center_lps"], "sleeves.bottom_center_lps", max_abs=_MAX_COORD_MM)
        top = _a210_coerce_vec3(s_entry["top_center_lps"], "sleeves.top_center_lps", max_abs=_MAX_COORD_MM)
        _a210_coerce_vec3(s_entry["reference_point_lps"], "sleeves.reference_point_lps", max_abs=_MAX_COORD_MM)

        cx = _a210_clean_zero(0.5 * (bottom[0] + top[0]))
        cy = _a210_clean_zero(0.5 * (bottom[1] + top[1]))
        cz = _a210_clean_zero(0.5 * (bottom[2] + top[2]))
        if not (_a210_ISFINITE(cx) and _a210_ISFINITE(cy) and _a210_ISFINITE(cz)):
            raise GuideSterilizationStepError("sleeves: NON_FINITE_ANCHOR_CENTER")
        center_i = (cx, cy, cz)
        for prev in centers:
            if _a210_DIST(center_i, prev) <= _ANCHOR_EPS_MM:
                raise GuideSterilizationStepError("sleeves: COINCIDENT_SLEEVE_ANCHORS")

        # 210-1: Carved bore diameter — for stepped seats use max(seat_diameter_mm, channel_diameter_mm)
        # (worst-case thermal bore drift; in sleeveless research mode, drilling-fit bore is channel_diameter_mm).
        if gp_seat_parsed is not None:
            bore_d_i = max(gp_seat_parsed[0], gp_seat_parsed[1])
        else:
            bore_d_i = _a210_clean_zero(inner_d + gp_bore_gap_mm)
            if not _a210_ISFINITE(bore_d_i) or bore_d_i <= 0.0 or bore_d_i > _MAX_DIM_MM:
                raise GuideSterilizationStepError("sleeves: INVALID_BORE_DIAMETER")

        collar_wall_i = _a210_clean_zero(0.5 * (outer_d - bore_d_i))
        if not _a210_ISFINITE(collar_wall_i) or collar_wall_i <= 0.0:
            raise GuideSterilizationStepError("sleeves: NON_POSITIVE_COLLAR_WALL")

        centers.append(center_i)
        axis_units.append(axis_unit)
        bore_diameters.append(bore_d_i)
        collar_walls.append(collar_wall_i)

    # 210-5: Guide wall thickness = min(body_wall_mm, collar_wall_mm) honestly (never tweak thresholds).
    raw_min_thick = metadata.get("min_thickness_mm")
    if raw_min_thick is not None:
        body_wall_mm = _a210_coerce_bounded_float(
            raw_min_thick,
            "metadata.min_thickness_mm",
            min_val=0.0,
            min_inclusive=True,
            max_val=_MAX_DIM_MM,
        )
    else:
        body_wall_mm = gp_thickness_mm
    effective_min_wall_mm = _a210_clean_zero(min(body_wall_mm, min(collar_walls)))

    # 210-3: SE(3)-covariant build_up_axis_lps resolution.
    if caller_build_axis is not None:
        eff_build_axis = caller_build_axis
        build_axis_assumed = False
        build_axis_source = "caller"
    else:
        build_axis_assumed = True
        ins = metadata.get("insertion")
        resolved_ins_axis: Optional[Tuple[float, float, float]] = None
        if ins is not None:
            if not _plain_dict(ins):
                raise GuideSterilizationStepError("metadata.insertion: INVALID_INSERTION_METADATA")
            raw_dir = ins.get("direction")
            if raw_dir is not None:
                ins_vec = _a210_coerce_vec3(raw_dir, "insertion.direction", max_abs=None)
                ins_unit = _a210_scaled_normalize_vec3(ins_vec, "insertion.direction")
                resolved_ins_axis = (
                    _a210_clean_zero(-ins_unit[0]),
                    _a210_clean_zero(-ins_unit[1]),
                    _a210_clean_zero(-ins_unit[2]),
                )
        if resolved_ins_axis is not None:
            eff_build_axis = resolved_ins_axis
            build_axis_source = "neg_insertion_direction"
        else:
            inv_n = 1.0 / float(n_sleeves)
            mx = sum(-u[0] for u in axis_units) * inv_n
            my = sum(-u[1] for u in axis_units) * inv_n
            mz = sum(-u[2] for u in axis_units) * inv_n
            mnorm = _a210_HYPOT(mx, my, mz)
            if not _a210_ISFINITE(mnorm) or mnorm < _a210_MIN_MEAN_AXIS_NORM:
                raise GuideSterilizationStepError("build_up_axis_lps: DEGENERATE_MEAN_SLEEVE_AXIS")
            eff_build_axis = _a210_scaled_normalize_vec3((mx, my, mz), "build_up_axis_lps")
            build_axis_source = "mean_neg_sleeve_axis"

    # 210-1: Evaluate ONE GuideSterilizationQC per sleeve (SLV-01..SLV-NN) with all sleeve anchors.
    all_centers = tuple(centers)
    qc_list: List[_a210_QC_CLS] = []
    try:
        for idx in range(n_sleeves):
            site_id = f"SLV-{idx + 1:02d}"
            site_wall_mm = _a210_clean_zero(min(body_wall_mm, collar_walls[idx]))
            geom_i = _a210_GEOM_CLS(
                site_id=site_id,
                sleeve_points_lps=all_centers,
                build_up_axis_lps=eff_build_axis,
                nominal_sleeve_bore_diameter_mm=bore_diameters[idx],
                nominal_intaglio_offset_mm=gp_offset_mm,
                min_guide_wall_thickness_mm=site_wall_mm,
            )
            qc_i = _a210_EVAL_QC(
                eff_resin,
                eff_cycle,
                geom_i,
                thresholds=preset.thresholds,
                case_id=clean_case_tag,
            )
            qc_list.append(qc_i)
    except (_a210_QC_ERROR_CLS, ValueError, TypeError):
        raise GuideSterilizationStepError("guide_sterilization_qc: EVALUATION_FAILED") from None

    qc_tuple = tuple(qc_list)
    diag = _a210_DIAGNOSTICS_FN(qc_tuple, case_tag=clean_case_tag, review_graph=review_graph)

    # X-5, 210-2, 210-3: Build adapter reasons and compute effective verdict without touching diag.
    adapter_reasons_list: List[str] = []
    if not resin_ifu_lot_verified:
        adapter_reasons_list.append(_a210_REASON_RESIN_UNVERIFIED)
    if not printer_calibration_verified:
        adapter_reasons_list.append(_a210_REASON_PRINTER_UNVERIFIED)
    if n_sleeves == 1:
        adapter_reasons_list.append(_a210_REASON_SINGLE_ANCHOR)
    if build_axis_assumed:
        adapter_reasons_list.append(_a210_REASON_BUILD_AXIS_ASSUMED)
    adapter_reasons = tuple(adapter_reasons_list)

    upstream_status = str(diag["status"])
    upstream_reasons = tuple(str(r) for r in diag["blocking_reasons"])
    eff_status, eff_passed, eff_reasons = _a210_combine_verdict(
        upstream_status,
        upstream_reasons,
        adapter_reasons,
    )

    return {
        "qc_results": qc_tuple,
        "diagnostics": diag,
        "upstream_status": upstream_status,
        "status": eff_status,
        "passed": eff_passed,
        "failure_reasons": eff_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "caller_attested_resin_ifu_lot": resin_ifu_lot_verified,
        "caller_attested_printer_calibration": printer_calibration_verified,
        "build_axis_assumed": build_axis_assumed,
        "build_axis_source": build_axis_source,
        "drill_stop_unmodeled": False,
        "n_sleeves": n_sleeves,
        "site_ids": tuple(q.site_id for q in qc_tuple),
        "resin_code": eff_resin.resin_code,
        "cycle_id": eff_cycle.cycle_id,
        "method": eff_cycle.method,
        "peak_temp_c": eff_cycle.peak_temp_c,
        "exposure_min": eff_cycle.exposure_min,
        "planned_cycles": eff_cycle.planned_cycles,
        "min_guide_wall_thickness_mm": effective_min_wall_mm,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def format_guide_sterilization_qc_status(
    bundle: Optional[_a210_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format plain-text Vietnamese chairside status for surgical guide sterilization QC.

    Independently re-verifies X-4/X-5 verdict consistency, governance tags, and F06/PHI
    cleanliness; fails closed to static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` on any
    error, policy violation, or tampered bundle.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a210_Mapping):
        return _a210_UNKNOWN_STATUS

    diag = bundle.get("diagnostics")
    upstream_status = bundle.get("upstream_status")
    bundle_status = bundle.get("status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    preset_source = bundle.get("preset_source")
    evidence_tier = bundle.get("evidence_tier")
    review_mode = bundle.get("review_mode")
    requires_confirm = bundle.get("requires_doctor_confirmation")
    attested_resin = bundle.get("caller_attested_resin_ifu_lot")
    attested_printer = bundle.get("caller_attested_printer_calibration")
    build_axis_assumed = bundle.get("build_axis_assumed")
    build_axis_source = bundle.get("build_axis_source")
    drill_stop_unmodeled = bundle.get("drill_stop_unmodeled")
    n_sleeves = bundle.get("n_sleeves")
    resin_code = bundle.get("resin_code")
    cycle_id = bundle.get("cycle_id")
    method = bundle.get("method")
    peak_temp_c = bundle.get("peak_temp_c")
    exposure_min = bundle.get("exposure_min")
    planned_cycles = bundle.get("planned_cycles")
    min_wall = bundle.get("min_guide_wall_thickness_mm")
    disclaimer_vi = bundle.get("disclaimer_vi")

    if (
        type(diag) is not dict
        or type(upstream_status) is not str
        or upstream_status not in ("PASS", "FAIL", "UNKNOWN")
        or type(bundle_status) is not str
        or bundle_status not in ("PASS", "FAIL", "UNKNOWN")
        or type(bundle_passed) is not bool
        or type(bundle_reasons) not in (list, tuple)
        or type(bundle_adapter_reasons) not in (list, tuple)
        or type(preset_source) is not str
        or preset_source not in _a210_ALLOWED_PRESET_SOURCES
        or type(evidence_tier) is not str
        or evidence_tier != "ESTIMATED"
        or type(review_mode) is not str
        or review_mode != "draft_ai"
        or requires_confirm is not True
        or type(attested_resin) is not bool
        or type(attested_printer) is not bool
        or type(build_axis_assumed) is not bool
        or type(build_axis_source) is not str
        or build_axis_source not in _a210_ALLOWED_BUILD_AXIS_SOURCES
        or type(drill_stop_unmodeled) is not bool
        or type(n_sleeves) is not int
        or n_sleeves < 1
        or n_sleeves > _MAX_SITES
        or type(method) is not str
        or method not in _a210_METHOD_LABELS_VI
        or type(peak_temp_c) is not float
        or not _a210_ISFINITE(peak_temp_c)
        or peak_temp_c <= _MIN_TEMP_C
        or peak_temp_c > _MAX_TEMP_C
        or type(exposure_min) is not float
        or not _a210_ISFINITE(exposure_min)
        or exposure_min <= 0.0
        or exposure_min > _MAX_EXPOSURE_MIN
        or type(planned_cycles) is not int
        or planned_cycles < 1
        or planned_cycles > _MAX_CYCLES
    ):
        return _a210_UNKNOWN_STATUS

    if (method == "steam_121c" and peak_temp_c != 121.0) or (method == "steam_134c" and peak_temp_c != 134.0):
        return _a210_UNKNOWN_STATUS

    try:
        _a210_validate_disclaimer(disclaimer_vi)
        clean_resin = _a210_clean_spec_id(resin_code, "resin_code", "INVALID_RESIN_CODE")
        clean_cycle = _a210_clean_spec_id(cycle_id, "cycle_id", "INVALID_CYCLE_ID")
    except GuideSterilizationStepError:
        return _a210_UNKNOWN_STATUS

    # Validate untouched upstream diagnostics dict.
    if (
        diag.get("diagnostics_kind") != "guide_sterilization_qc"
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
        or diag.get("phi_free") is not True
    ):
        return _a210_UNKNOWN_STATUS

    diag_status = diag.get("status")
    diag_overall = diag.get("overall_status")
    diag_passed = diag.get("passed")
    diag_n_sites = diag.get("n_sites")
    diag_reasons = diag.get("blocking_reasons")
    diag_sites = diag.get("sites")

    if (
        type(diag_status) is not str
        or diag_status != upstream_status
        or diag_overall != diag_status
        or type(diag_passed) is not bool
        or diag_passed is not (diag_status == "PASS")
        or type(diag_n_sites) is not int
        or type(diag_sites) is not list
        or len(diag_sites) != diag_n_sites
        or type(diag_reasons) not in (list, tuple)
        or any(type(r) is not str or r not in _ALLOWED_REASONS for r in diag_reasons)
    ):
        return _a210_UNKNOWN_STATUS

    if any(type(r) is not str or r not in _a210_ADAPTER_REASONS for r in bundle_adapter_reasons):
        return _a210_UNKNOWN_STATUS
    if any(
        type(r) is not str or (r not in _ALLOWED_REASONS and r not in _a210_ADAPTER_REASONS)
        for r in bundle_reasons
    ):
        return _a210_UNKNOWN_STATUS

    # Independently re-verify X-5 downgrade consistency.
    arch_drift: Optional[float] = None
    bore_drift: Optional[float] = None
    clr_min: Optional[float] = None
    clr_max: Optional[float] = None

    if drill_stop_unmodeled:
        if (
            diag_status != "UNKNOWN"
            or diag_n_sites != 0
            or len(diag_reasons) != 0
            or build_axis_source != "unmodeled_drill_stop"
            or min_wall is not None
        ):
            return _a210_UNKNOWN_STATUS
        exp_adapter_reasons: Tuple[str, ...] = (_a210_REASON_DRILL_STOP_UNMODELED,)
    else:
        if (
            diag_status not in ("PASS", "FAIL")
            or diag_n_sites != n_sleeves
            or build_axis_source == "unmodeled_drill_stop"
            or (build_axis_source == "caller") != (not build_axis_assumed)
            or (diag_status == "PASS" and len(diag_reasons) != 0)
            or (diag_status == "FAIL" and len(diag_reasons) == 0)
            or type(min_wall) is not float
            or not _a210_ISFINITE(min_wall)
            or min_wall < 0.0
            or min_wall > _MAX_DIM_MM
        ):
            return _a210_UNKNOWN_STATUS

        arch_drift = diag.get("max_arch_span_drift_mm_overall")
        bore_drift = diag.get("max_sleeve_bore_drift_mm_overall")
        clr_min = diag.get("min_residual_intaglio_clearance_mm_overall")
        clr_max = diag.get("max_residual_intaglio_clearance_mm_overall")
        if (
            type(arch_drift) is not float
            or not _a210_ISFINITE(arch_drift)
            or arch_drift < 0.0
            or type(bore_drift) is not float
            or not _a210_ISFINITE(bore_drift)
            or bore_drift < 0.0
            or type(clr_min) is not float
            or not _a210_ISFINITE(clr_min)
            or type(clr_max) is not float
            or not _a210_ISFINITE(clr_max)
            or clr_max < clr_min
        ):
            return _a210_UNKNOWN_STATUS

        exp_adapter_list: List[str] = []
        if not attested_resin:
            exp_adapter_list.append(_a210_REASON_RESIN_UNVERIFIED)
        if not attested_printer:
            exp_adapter_list.append(_a210_REASON_PRINTER_UNVERIFIED)
        if n_sleeves == 1:
            exp_adapter_list.append(_a210_REASON_SINGLE_ANCHOR)
        if build_axis_assumed:
            exp_adapter_list.append(_a210_REASON_BUILD_AXIS_ASSUMED)
        exp_adapter_reasons = tuple(exp_adapter_list)

    exp_status, exp_passed, exp_reasons = _a210_combine_verdict(
        diag_status,
        tuple(diag_reasons),
        exp_adapter_reasons,
    )
    if (
        bundle_status != exp_status
        or bundle_passed is not exp_passed
        or tuple(bundle_adapter_reasons) != exp_adapter_reasons
        or tuple(bundle_reasons) != exp_reasons
    ):
        return _a210_UNKNOWN_STATUS

    badge = f"UNKNOWN ({', '.join(exp_adapter_reasons)})" if exp_status == "UNKNOWN" else exp_status
    line1 = (
        f"QC tiệt trùng và biến dạng nhiệt máng hướng dẫn: {badge} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    reasons_suffix = f" · Lý do: {', '.join(exp_reasons)}" if exp_reasons else ""
    if drill_stop_unmodeled:
        line2 = (
            f"Máng sử dụng cữ chặn khoan ({n_sleeves} ống dẫn): "
            f"hình học hốc cữ chặn chưa được mô hình hóa trong metadata ống dẫn{reasons_suffix}"
        )
    else:
        assert arch_drift is not None and bore_drift is not None
        assert clr_min is not None and clr_max is not None and min_wall is not None
        line2 = (
            f"Số ống dẫn: {n_sleeves} · "
            f"Lệch nhịp cung lớn nhất: {arch_drift:.3f} mm · "
            f"Lệch lỗ ống dẫn lớn nhất: {bore_drift:.3f} mm · "
            f"Khe mặt trong còn lại: {clr_min:.3f} đến {clr_max:.3f} mm · "
            f"Thành máng nhỏ nhất: {min_wall:.2f} mm{reasons_suffix}"
        )

    method_vi = _a210_METHOD_LABELS_VI[method]
    resin_note = (
        "đã được người gọi xác nhận lô nhựa IFU"
        if attested_resin
        else "CHƯA xác minh lô nhựa IFU"
    )
    printer_note = (
        "đã được người gọi xác nhận hiệu chuẩn máy in"
        if attested_printer
        else "CHƯA xác minh hiệu chuẩn máy in"
    )
    if drill_stop_unmodeled:
        line3 = (
            f"Nhựa {clean_resin} · chế độ {clean_cycle} "
            f"({method_vi}, {peak_temp_c:.1f} độ C, {exposure_min:.1f} phút, {planned_cycles} lượt): "
            f"{resin_note}, {printer_note}; "
            f"không đánh giá độ dày từ vị trí ống dẫn cũ — cần bác sĩ xác nhận."
        )
    else:
        axis_note = (
            "trục in được cung cấp tường minh"
            if not build_axis_assumed
            else "trục in là giả định từ hướng lắp hoặc trục ống dẫn"
        )
        line3 = (
            f"Nhựa {clean_resin} · chế độ {clean_cycle} "
            f"({method_vi}, {peak_temp_c:.1f} độ C, {exposure_min:.1f} phút, {planned_cycles} lượt): "
            f"{resin_note}, {printer_note}, {axis_note} — cần bác sĩ xác nhận."
        )

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a210_UNKNOWN_STATUS
        try:
            cleaned_line = _a210_VALIDATE_CLEAN_TEXT_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a210_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a210_PHI_F06_GUARD_ERROR:
            return _a210_UNKNOWN_STATUS
        if _a210_IDENTIFIER_VIOLATION(cleaned_line) is not None:
            return _a210_UNKNOWN_STATUS

    return "\n".join(lines)

