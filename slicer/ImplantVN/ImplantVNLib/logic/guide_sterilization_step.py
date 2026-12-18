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
