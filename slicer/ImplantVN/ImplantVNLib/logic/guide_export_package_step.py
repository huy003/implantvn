"""V2-156 (BSP-M6-12): Chairside 3D Slicer logic wrapper for Surgical Guide
STL Print-Export Package Integrity, PHI-Free Embossed Tag Legibility & Sleeve-BOM Manifest QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, PHI-free, ``allow_nan=False`` canonical JSON diagnostics.
- Explicitly sets ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``printer_calibration_verified=False``,
  ``phi_free=True``, and ``not_for_clinical_use=True``.
- NEVER mutates ``review_graph``.
- Trust boundary: binds canonical zero-echo guards from ``ivn.phi_f06_guard``,
  stdlib/math primitives, and an independent pure-Python canonical JSON serializer
  (bypassing mutable ``json.dumps`` / ``json.JSONEncoder`` / ``json._default_encoder``)
  at module load, and independently recomputes verdict, distinct-bore non-overlap, and
  ``manifest_sha256``. This provides tamper-evident protection against accidental in-process
  mutation, dataclass/dict/str spoofing, and post-import monkeypatching of stdlib/guard/core
  modules; it is NOT an OS/hardware boundary against an attacker with arbitrary Python
  process-memory, bytecode, or C-API write privileges.
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
import hashlib
import math
import operator
import re
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from ivn.guide_export_package_qc import (
    EmbossedGuideLabelSpec,
    GUIDE_EXPORT_FAILURE_REASON_SET,
    GuideExportPackageQC,
    GuideExportPackageThresholds,
    GuideSleeveBomEntry,
    SleeveBoreMatchResult,
)
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)
from ivn.review import ALLOWED, Artifact, ReviewGraph, _AuditLogList

__all__ = [
    "GuideExportPackageStepError",
    "guide_export_package_diagnostics",
]

# Bind canonical guards, stdlib primitives, and schema invariants at module load so post-import
# monkeypatching on json, hashlib, math, unicodedata, ivn.phi_f06_guard, or core QC cannot weaken checks.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_closed_failure_reasons = validate_closed_failure_reasons
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_DICOM_GEOMETRY_ALLOWLIST_KEYS: FrozenSet[str] = frozenset(DICOM_GEOMETRY_ALLOWLIST_KEYS)
_ALLOWED_REASONS: FrozenSet[str] = frozenset(GUIDE_EXPORT_FAILURE_REASON_SET)

_sha256 = hashlib.sha256
_unicodedata_normalize = unicodedata.normalize
_itemgetter0 = operator.itemgetter(0)
_str_translate = str.translate
_str_encode = str.encode
_str_join_comma = ",".join
_float_repr = float.__repr__
_int_str = int.__str__
_sorted = sorted
_dict_items = dict.items
_JSON_ESCAPE_MAP: Dict[int, str] = {
    0x22: '\\"',
    0x5C: "\\\\",
    0x08: "\\b",
    0x0C: "\\f",
    0x0A: "\\n",
    0x0D: "\\r",
    0x09: "\\t",
}
for _cp_j in range(0x20):
    if _cp_j not in _JSON_ESCAPE_MAP:
        _JSON_ESCAPE_MAP[_cp_j] = f"\\u{_cp_j:04x}"
_JSON_STR_TRANS: Dict[int, str] = str.maketrans(_JSON_ESCAPE_MAP)
_math_isfinite = math.isfinite
_math_hypot = math.hypot
_math_copysign = math.copysign
_DEDUP_DASH_MAP: Dict[int, str] = str.maketrans(
    {cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)}
)
_PAYLOAD_MAX_NODES = 20_000

_LABEL_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(EmbossedGuideLabelSpec))
_BOM_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideSleeveBomEntry))
_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideExportPackageThresholds))
_SLEEVE_MEAS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(SleeveBoreMatchResult))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(GuideExportPackageQC))

_ORIG_REVIEW_GRAPH = ReviewGraph
_ORIG_ARTIFACT = Artifact
_ORIG_AUDIT_LOG_LIST = _AuditLogList
_ORIG_RG_LOG_PROP = ReviewGraph.__dict__["log"]
_ORIG_RG_FIELDS = frozenset({
    "a", "_events", "_log_entries", "_artifact_specs", "_chain_bindings",
    "_retired_decision_seals", "_version_bump_ns", "_graph_nonce",
})
_ART_FIELDS = frozenset(f.name for f in _dc_fields(Artifact))
_ART_STATES = frozenset(ALLOWED)
_MISSING = object()
# Pin raw class entries (including absent fields and dataclass defaults). Comparing
# identities avoids invoking a replacement descriptor even to inspect its type.
_REVIEW_LAYOUTS = tuple(
    (cls, cls.__mro__, {
        name: cls.__dict__.get(name, _MISSING)
        for name in names | {"__dict__", "__getattribute__"}
    })
    for cls, names in (
        (ReviewGraph, _ORIG_RG_FIELDS), (Artifact, _ART_FIELDS), (_AuditLogList, {"_owner"}),
    )
)

_MAX_VERTICES = 2_000_000
_MAX_FACES = 4_000_000
_MAX_BOM_SLEEVES = 512
_MAX_THRESHOLD_MAG = 1e12
_BOUNDARY_REL_EPS = 1e-9
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class GuideExportPackageStepError(ValueError):
    """Fail-closed zero-echo error raised by chairside export-package diagnostics."""


def _plain_string_dict(value: object) -> bool:
    return type(value) is dict and all(type(k) is str for k in value)


def _review_storage(obj: object, fields: FrozenSet[str]) -> Dict[str, Any]:
    data = object.__getattribute__(obj, "__dict__")
    # Do not hash or compare untrusted keys until every key is a built-in str.
    if not _plain_string_dict(data) or set(data) != fields:
        raise GuideExportPackageStepError("review_graph: INVALID_INSTANCE_STORAGE")
    return data


def _validate_review_graph(review_graph: Optional[ReviewGraph]) -> None:
    """Check the V2-138 attachment without calling graph methods or changing its state."""
    if review_graph is None:
        return
    if type(review_graph) is not _ORIG_REVIEW_GRAPH:
        raise GuideExportPackageStepError("review_graph: INVALID_REVIEW_GRAPH_TYPE")
    if _ORIG_REVIEW_GRAPH.__dict__.get("log") is not _ORIG_RG_LOG_PROP:
        raise GuideExportPackageStepError("review_graph: INVALID_LOG_PROPERTY")
    for cls, mro, entries in _REVIEW_LAYOUTS:
        # Only built-in bases (object/list) are present in the original MROs. Compare the MRO
        # element-wise by identity: a legitimately restored ``__bases__`` rebuilds ``__mro__`` as a
        # fresh (but identical) tuple, so tuple identity alone would be an order-dependent false alarm.
        current_mro = cls.__mro__
        if len(current_mro) != len(mro) or any(a is not b for a, b in zip(current_mro, mro)) or any(
            cls.__dict__.get(name, _MISSING) is not original for name, original in entries.items()
        ):
            raise GuideExportPackageStepError("review_graph: INVALID_CLASS_LAYOUT")

    data = _review_storage(review_graph, _ORIG_RG_FIELDS)
    log = data["_log_entries"]
    if type(log) is not _ORIG_AUDIT_LOG_LIST:
        raise GuideExportPackageStepError("review_graph: INVALID_LOG_TYPE")
    _review_storage(log, frozenset({"_owner"}))
    if object.__getattribute__(log, "_owner") is not review_graph:
        raise GuideExportPackageStepError("review_graph: INVALID_LOG_OWNER")

    events = data["_events"]
    artifacts, specs = data["a"], data["_artifact_specs"]
    bindings, seals = data["_chain_bindings"], data["_retired_decision_seals"]
    bumps, nonce = data["_version_bump_ns"], data["_graph_nonce"]
    if (
        type(events) is not list or len(events) != len(log)
        or not all(_plain_string_dict(event) for event in events)
        or not all(_plain_string_dict(entry) for entry in log)
        or not _plain_string_dict(artifacts) or not _plain_string_dict(specs)
        or artifacts.keys() != specs.keys()
        or type(bindings) is not dict
        or not all(
            type(chain) is tuple and all(
                type(pair) is tuple and len(pair) == 2 and type(pair[0]) is str and type(pair[1]) is int
                for pair in chain
            ) and _plain_string_dict(binding)
            for chain, binding in bindings.items()
        )
        or type(seals) is not set or not all(type(seal) is str for seal in seals)
        or not _plain_string_dict(bumps) or not all(type(ns) is int for ns in bumps.values())
        or type(nonce) is not str or not re.fullmatch(r"[0-9a-f]{32}", nonce)
    ):
        raise GuideExportPackageStepError("review_graph: INVALID_GRAPH_STORAGE")

    for key, artifact in artifacts.items():
        if type(artifact) is not _ORIG_ARTIFACT:
            raise GuideExportPackageStepError("review_graph: INVALID_ARTIFACT_TYPE")
        art = _review_storage(artifact, _ART_FIELDS)
        deps, spec = art["depends_on"], specs[key]
        if (
            type(art["id"]) is not str or art["id"] != key or type(art["kind"]) is not str
            or type(art["state"]) is not str or art["state"] not in _ART_STATES
            or type(art["version"]) is not int or art["version"] < 1
            or type(deps) is not list or not all(type(dep) is str for dep in deps)
            or type(spec) is not tuple or len(spec) != 2 or type(spec[0]) is not str
            or type(spec[1]) is not tuple or not all(type(dep) is str for dep in spec[1])
            or spec != (art["kind"], tuple(deps))
        ):
            raise GuideExportPackageStepError("review_graph: INVALID_ARTIFACT_STORAGE")


def _btol(thr: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(thr))


def _guard_id(value: object, field_name: str) -> str:
    try:
        clean = _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageStepError(str(exc)) from None
    if clean in _DICOM_GEOMETRY_ALLOWLIST_KEYS:
        raise GuideExportPackageStepError(f"{field_name}: PHI_MARKER_DETECTED")
    return clean


def _normalize_dedup_key(text: str) -> str:
    norm = _unicodedata_normalize("NFKC", _unicodedata_normalize("NFC", text))
    return norm.translate(_DEDUP_DASH_MAP).casefold()


def _req_float(val: object, label: str) -> float:
    if type(val) is not float or not _math_isfinite(val):
        raise GuideExportPackageStepError(f"{label}: INVALID_FLOAT")
    if val == 0.0 and _math_copysign(1.0, val) < 0.0:
        raise GuideExportPackageStepError(f"{label}: NEGATIVE_ZERO_REJECTED")
    return val


def _req_int(val: object, label: str) -> int:
    if type(val) is not int:
        raise GuideExportPackageStepError(f"{label}: INVALID_INT")
    return val


def _req_bool(val: object, label: str) -> bool:
    if type(val) is not bool:
        raise GuideExportPackageStepError(f"{label}: INVALID_BOOL")
    return val


def _req_vec3(val: object, label: str) -> Tuple[float, float, float]:
    if type(val) is not tuple or len(val) != 3:
        raise GuideExportPackageStepError(f"{label}: INVALID_VEC3")
    return (
        _req_float(val[0], f"{label}[0]"),
        _req_float(val[1], f"{label}[1]"),
        _req_float(val[2], f"{label}[2]"),
    )


def _req_hex64(val: object, label: str) -> str:
    if type(val) is not str or _HEX64_RE.fullmatch(val) is None:
        raise GuideExportPackageStepError(f"{label}: INVALID_SHA256_HEX")
    return val


def _check_axis_nonzero(en: Tuple[float, float, float], ex: Tuple[float, float, float], label: str) -> Tuple[Tuple[float, float, float], float]:
    dx = ex[0] - en[0]
    dy = ex[1] - en[1]
    dz = ex[2] - en[2]
    if not (_math_isfinite(dx) and _math_isfinite(dy) and _math_isfinite(dz)):
        raise GuideExportPackageStepError(f"{label}: NON_FINITE_AXIS_DELTA")
    scale = max(abs(dx), abs(dy), abs(dz))
    if not _math_isfinite(scale) or scale == 0.0:
        raise GuideExportPackageStepError(f"{label}: ZERO_LENGTH_AXIS")
    sx, sy, sz = dx / scale, dy / scale, dz / scale
    n_sc = _math_hypot(sx, sy, sz)
    if not _math_isfinite(n_sc) or n_sc == 0.0 or not _math_isfinite(scale * n_sc):
        raise GuideExportPackageStepError(f"{label}: INVALID_AXIS_NORM")
    ux, uy, uz = sx / n_sc, sy / n_sc, sz / n_sc
    if not (_math_isfinite(ux) and _math_isfinite(uy) and _math_isfinite(uz)):
        raise GuideExportPackageStepError(f"{label}: INVALID_AXIS_NORM")
    return (ux, uy, uz), scale * n_sc


def _seg_penetrates_cylinder(
    en_a: Tuple[float, float, float],
    ex_a: Tuple[float, float, float],
    r_a: float,
    en_b: Tuple[float, float, float],
    ex_b: Tuple[float, float, float],
) -> bool:
    if r_a <= 0.0 or not _math_isfinite(r_a):
        return False
    (ux, uy, uz), seg_len_a = _check_axis_nonzero(en_a, ex_a, "bore_overlap.axis")
    d0x = en_b[0] - en_a[0]
    d0y = en_b[1] - en_a[1]
    d0z = en_b[2] - en_a[2]
    dbx = ex_b[0] - en_b[0]
    dby = ex_b[1] - en_b[1]
    dbz = ex_b[2] - en_b[2]
    if not (
        _math_isfinite(d0x)
        and _math_isfinite(d0y)
        and _math_isfinite(d0z)
        and _math_isfinite(dbx)
        and _math_isfinite(dby)
        and _math_isfinite(dbz)
    ):
        return False
    z0 = d0x * ux + d0y * uy + d0z * uz
    dz = dbx * ux + dby * uy + dbz * uz
    if not (_math_isfinite(z0) and _math_isfinite(dz)):
        return False
    eps_z = 1e-6 * max(1.0, seg_len_a)
    if abs(dz) <= 1e-15:
        if z0 < -eps_z or z0 > seg_len_a + eps_z:
            return False
        s_lo, s_hi = 0.0, 1.0
    else:
        sa = (-eps_z - z0) / dz
        sb = (seg_len_a + eps_z - z0) / dz
        s_lo = max(0.0, min(sa, sb))
        s_hi = min(1.0, max(sa, sb))
        if s_lo > s_hi:
            return False
    q0x = d0x - z0 * ux
    q0y = d0y - z0 * uy
    q0z = d0z - z0 * uz
    qdx = dbx - dz * ux
    qdy = dby - dz * uy
    qdz = dbz - dz * uz
    qd_scale = max(abs(qdx), abs(qdy), abs(qdz))
    if not _math_isfinite(qd_scale) or qd_scale <= 1e-12 * max(1.0, seg_len_a, r_a):
        s_star = s_lo
    else:
        sx, sy, sz = qdx / qd_scale, qdy / qd_scale, qdz / qd_scale
        qd2_s = sx * sx + sy * sy + sz * sz
        num_s = -(q0x * sx + q0y * sy + q0z * sz) / qd_scale
        if not (_math_isfinite(qd2_s) and qd2_s > 0.0 and _math_isfinite(num_s)):
            s_star = s_lo
        else:
            s_star = max(s_lo, min(s_hi, num_s / qd2_s))
    rx = q0x + s_star * qdx
    ry = q0y + s_star * qdy
    rz = q0z + s_star * qdz
    if not (_math_isfinite(rx) and _math_isfinite(ry) and _math_isfinite(rz)):
        return False
    return _math_hypot(rx, ry, rz) < r_a - 1e-9 * max(1.0, r_a)


def _line_traverses_cylinder(
    en_a: Tuple[float, float, float],
    ex_a: Tuple[float, float, float],
    r_a: float,
    en_b: Tuple[float, float, float],
    ex_b: Tuple[float, float, float],
) -> bool:
    if r_a <= 0.0 or not _math_isfinite(r_a):
        return False
    (ux, uy, uz), seg_len_a = _check_axis_nonzero(en_a, ex_a, "bore_overlap.axis")
    (vx, vy, vz), _ = _check_axis_nonzero(en_b, ex_b, "bore_overlap.axis")
    dot_ab = ux * vx + uy * vy + uz * vz
    if not _math_isfinite(dot_ab) or abs(dot_ab) <= 1e-6:
        return False
    d0x = en_b[0] - en_a[0]
    d0y = en_b[1] - en_a[1]
    d0z = en_b[2] - en_a[2]
    if not (_math_isfinite(d0x) and _math_isfinite(d0y) and _math_isfinite(d0z)):
        return False
    z0 = d0x * ux + d0y * uy + d0z * uz
    if not _math_isfinite(z0):
        return False
    t0 = -z0 / dot_ab
    t1 = (seg_len_a - z0) / dot_ab
    if not (_math_isfinite(t0) and _math_isfinite(t1)):
        return False
    p0x = d0x + t0 * vx
    p0y = d0y + t0 * vy
    p0z = d0z + t0 * vz
    p1x = d0x + t1 * vx - seg_len_a * ux
    p1y = d0y + t1 * vy - seg_len_a * uy
    p1z = d0z + t1 * vz - seg_len_a * uz
    if not (
        _math_isfinite(p0x)
        and _math_isfinite(p0y)
        and _math_isfinite(p0z)
        and _math_isfinite(p1x)
        and _math_isfinite(p1y)
        and _math_isfinite(p1z)
    ):
        return False
    a0 = p0x * ux + p0y * uy + p0z * uz
    a1 = p1x * ux + p1y * uy + p1z * uz
    if not (_math_isfinite(a0) and _math_isfinite(a1)):
        return False
    q0x, q0y, q0z = p0x - a0 * ux, p0y - a0 * uy, p0z - a0 * uz
    q1x, q1y, q1z = p1x - a1 * ux, p1y - a1 * uy, p1z - a1 * uz
    if not (
        _math_isfinite(q0x)
        and _math_isfinite(q0y)
        and _math_isfinite(q0z)
        and _math_isfinite(q1x)
        and _math_isfinite(q1y)
        and _math_isfinite(q1z)
    ):
        return False
    r0 = _math_hypot(q0x, q0y, q0z)
    r1 = _math_hypot(q1x, q1y, q1z)
    r_lim = r_a - 1e-9 * max(1.0, r_a)
    return _math_isfinite(r0) and _math_isfinite(r1) and (r0 < r_lim) and (r1 < r_lim)


def _bore_axes_cylinders_overlap(
    en_a: Tuple[float, float, float],
    ex_a: Tuple[float, float, float],
    r_a: float,
    en_b: Tuple[float, float, float],
    ex_b: Tuple[float, float, float],
    r_b: float,
) -> bool:
    return (
        _seg_penetrates_cylinder(en_a, ex_a, r_a, en_b, ex_b)
        or _seg_penetrates_cylinder(en_b, ex_b, r_b, en_a, ex_a)
        or _line_traverses_cylinder(en_a, ex_a, r_a, en_b, ex_b)
        or _line_traverses_cylinder(en_b, ex_b, r_b, en_a, ex_a)
    )


def _independent_verdict(
    *,
    is_wt: bool,
    n_si: int,
    f32_ok: bool,
    vol: float,
    ext: float,
    n_bom: int,
    per_dicts: List[Dict[str, Any]],
    label_dict: Dict[str, Any],
    th_dict: Dict[str, Any],
) -> Tuple[Tuple[str, ...], bool, str]:
    reasons: List[str] = []
    if (not is_wt) or n_si > 0:
        reasons.append("MESH_TOPOLOGY_INVALID")
    if not f32_ok:
        reasons.append("STL_FLOAT32_QUANTIZATION_DEGRADATION")

    min_v = th_dict["min_mesh_volume_mm3"]
    max_v = th_dict["max_mesh_volume_mm3"]
    if vol < min_v - _btol(min_v) or vol > max_v + _btol(max_v):
        reasons.append("MESH_VOLUME_OUT_OF_RANGE")

    max_ext_thr = th_dict["max_bbox_extent_mm"]
    if ext > max_ext_thr + _btol(max_ext_thr):
        reasons.append("BOUNDING_BOX_EXCEEDED")

    if n_bom < th_dict["min_bom_sleeve_count"]:
        reasons.append("INSUFFICIENT_BOM_SLEEVES")

    if any(not row["bore_open_and_unobstructed"] for row in per_dicts):
        reasons.append("SLEEVE_BORE_MISSING_OR_OBSTRUCTED")

    max_br_thr = th_dict["max_bore_radius_error_mm"]
    if any(
        row["bore_open_and_unobstructed"]
        and row["bore_radius_error_mm"] is not None
        and row["bore_radius_error_mm"] > max_br_thr + _btol(max_br_thr)
        for row in per_dicts
    ):
        reasons.append("SLEEVE_BORE_RADIUS_MISMATCH")

    min_ch = th_dict["min_emboss_char_height_mm"]
    if label_dict["character_height_mm"] < min_ch - _btol(min_ch):
        reasons.append("EMBOSS_CHARACTER_TOO_SMALL")

    min_rd = th_dict["min_emboss_relief_depth_mm"]
    max_rd = th_dict["max_emboss_relief_depth_mm"]
    rd = label_dict["relief_depth_mm"]
    if rd < min_rd - _btol(min_rd) or rd > max_rd + _btol(max_rd):
        reasons.append("EMBOSS_RELIEF_DEPTH_OUT_OF_RANGE")

    min_sw = th_dict["min_emboss_stroke_width_mm"]
    if label_dict["stroke_width_mm"] < min_sw - _btol(min_sw):
        reasons.append("EMBOSS_STROKE_TOO_THIN")

    rt = tuple(reasons)
    passed = len(rt) == 0
    return rt, passed, ("PASS" if passed else "FAIL")


def _canonical_json_encode(obj: Any, _depth: int = 0) -> str:
    """Independent pure-Python canonical JSON serializer bound at module load.

    Matches ``json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ensure_ascii=False)`` bit-for-bit without invoking ``json.dumps``, ``json.JSONEncoder``,
    or ``json._default_encoder``.
    """
    if _depth > 32:
        raise ValueError("JSON_MAX_DEPTH_EXCEEDED")
    if obj is None:
        return "null"
    t = type(obj)
    if t is bool:
        return "true" if obj else "false"
    if t is int:
        return _int_str(obj)
    if t is float:
        if not _math_isfinite(obj):
            raise ValueError("JSON_NON_FINITE_FLOAT")
        return _float_repr(obj)
    if t is str:
        return '"' + _str_translate(obj, _JSON_STR_TRANS) + '"'
    if t is list or t is tuple:
        return "[" + _str_join_comma(_canonical_json_encode(it, _depth + 1) for it in obj) + "]"
    if t is dict:
        items = list(_dict_items(obj))
        for k, _ in items:
            if type(k) is not str:
                raise ValueError("JSON_NON_STR_KEY")
        items = _sorted(items, key=_itemgetter0)
        return (
            "{"
            + _str_join_comma(
                '"' + _str_translate(k, _JSON_STR_TRANS) + '":' + _canonical_json_encode(v, _depth + 1)
                for k, v in items
            )
            + "}"
        )
    raise ValueError("JSON_UNSUPPORTED_TYPE")


def _independent_manifest_sha256_impl(core: Dict[str, Any]) -> str:
    encoded = _str_encode(_canonical_json_encode(core), "utf-8")
    return _sha256(encoded).hexdigest()


_independent_manifest_sha256_fn = _independent_manifest_sha256_impl


def _independent_manifest_sha256(core: Dict[str, Any]) -> str:
    return _independent_manifest_sha256_fn(core)


def guide_export_package_diagnostics(
    qc_result: GuideExportPackageQC,
    *,
    case_tag: str = "case",
    review_graph: Optional[ReviewGraph] = None,
) -> Dict[str, Any]:
    """Produce a read-only, tamper-evident, PHI-free JSON diagnostics payload for 3D Slicer.

    - Strictly validates exact dataclass ``__dict__`` snapshots (blocks subclasses, ``EvilDict``,
      ``EvilStr`` keys, descriptor shadowing, and post-import monkeypatching of ``json``,
      ``json.JSONEncoder``, ``hashlib``, ``math``, ``unicodedata``, ``ivn.phi_f06_guard``,
      and core QC helpers).
    - Independently recomputes status, distinct-bore non-overlap, failure reasons, and
      ``manifest_sha256`` from raw fields via an isolated pure-Python canonical JSON encoder.
    - NEVER mutates ``review_graph`` and NEVER claims printer calibration or clinical approval.
    """
    _validate_review_graph(review_graph)
    clean_case_tag = _guard_id(case_tag, "case_tag")

    try:
        raw_qc = _validate_strict_dataclass_dict(
            qc_result,
            _QC_FIELDS,
            label="qc_result",
            expected_type=GuideExportPackageQC,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageStepError(str(exc)) from None

    case_id = _guard_id(raw_qc["case_id"], "case_id")

    # 1. Validate EmbossedGuideLabelSpec strictly from plain __dict__
    try:
        raw_lbl = _validate_strict_dataclass_dict(
            raw_qc["embossed_label"],
            _LABEL_FIELDS,
            label="embossed_label",
            expected_type=EmbossedGuideLabelSpec,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageStepError(str(exc)) from None

    lbl_text = _guard_id(raw_lbl["label_text"], "embossed_label.label_text")
    lbl_ch = _req_float(raw_lbl["character_height_mm"], "embossed_label.character_height_mm")
    lbl_rd = _req_float(raw_lbl["relief_depth_mm"], "embossed_label.relief_depth_mm")
    lbl_sw = _req_float(raw_lbl["stroke_width_mm"], "embossed_label.stroke_width_mm")
    if lbl_ch <= 0.0 or lbl_rd <= 0.0 or lbl_sw <= 0.0 or max(lbl_ch, lbl_rd, lbl_sw) > _MAX_THRESHOLD_MAG:
        raise GuideExportPackageStepError("embossed_label: OUT_OF_RANGE")
    lbl_clean: Dict[str, Any] = {
        "label_text": lbl_text,
        "character_height_mm": lbl_ch,
        "relief_depth_mm": lbl_rd,
        "stroke_width_mm": lbl_sw,
    }

    # 2. Validate GuideExportPackageThresholds strictly from plain __dict__
    try:
        raw_th = _validate_strict_dataclass_dict(
            raw_qc["thresholds"],
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=GuideExportPackageThresholds,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageStepError(str(exc)) from None

    min_v = _req_float(raw_th["min_mesh_volume_mm3"], "thresholds.min_mesh_volume_mm3")
    max_v = _req_float(raw_th["max_mesh_volume_mm3"], "thresholds.max_mesh_volume_mm3")
    max_ext_thr = _req_float(raw_th["max_bbox_extent_mm"], "thresholds.max_bbox_extent_mm")
    min_ch_thr = _req_float(raw_th["min_emboss_char_height_mm"], "thresholds.min_emboss_char_height_mm")
    min_rd_thr = _req_float(raw_th["min_emboss_relief_depth_mm"], "thresholds.min_emboss_relief_depth_mm")
    max_rd_thr = _req_float(raw_th["max_emboss_relief_depth_mm"], "thresholds.max_emboss_relief_depth_mm")
    min_sw_thr = _req_float(raw_th["min_emboss_stroke_width_mm"], "thresholds.min_emboss_stroke_width_mm")
    max_br_thr = _req_float(raw_th["max_bore_radius_error_mm"], "thresholds.max_bore_radius_error_mm")
    min_bom_cnt = _req_int(raw_th["min_bom_sleeve_count"], "thresholds.min_bom_sleeve_count")
    if (
        min_v <= 0.0
        or max_v < min_v
        or max_ext_thr <= 0.0
        or min_ch_thr <= 0.0
        or min_rd_thr <= 0.0
        or max_rd_thr < min_rd_thr
        or min_sw_thr <= 0.0
        or max_br_thr < 0.0
        or not (0 <= min_bom_cnt <= _MAX_BOM_SLEEVES)
        or max(min_v, max_v, max_ext_thr, min_ch_thr, min_rd_thr, max_rd_thr, min_sw_thr, max_br_thr) > _MAX_THRESHOLD_MAG
    ):
        raise GuideExportPackageStepError("thresholds: OUT_OF_RANGE")
    th_clean: Dict[str, Any] = {
        "min_mesh_volume_mm3": min_v,
        "max_mesh_volume_mm3": max_v,
        "max_bbox_extent_mm": max_ext_thr,
        "min_emboss_char_height_mm": min_ch_thr,
        "min_emboss_relief_depth_mm": min_rd_thr,
        "max_emboss_relief_depth_mm": max_rd_thr,
        "min_emboss_stroke_width_mm": min_sw_thr,
        "max_bore_radius_error_mm": max_br_thr,
        "min_bom_sleeve_count": min_bom_cnt,
    }

    # 3. Validate sleeve_bom tuple + NFC/NFD/NFKC deduplication
    raw_bom = raw_qc["sleeve_bom"]
    if type(raw_bom) is not tuple or len(raw_bom) > _MAX_BOM_SLEEVES:
        raise GuideExportPackageStepError("sleeve_bom: INVALID_TUPLE")
    bom_clean: List[Dict[str, Any]] = []
    seen_sids: set = set()
    for idx, entry in enumerate(raw_bom):
        try:
            bd = _validate_strict_dataclass_dict(
                entry,
                _BOM_FIELDS,
                label=f"sleeve_bom[{idx}]",
                expected_type=GuideSleeveBomEntry,
            )
        except PhiF06GuardError as exc:
            raise GuideExportPackageStepError(str(exc)) from None
        sid = _guard_id(bd["site_id"], f"sleeve_bom[{idx}].site_id")
        dk = _normalize_dedup_key(sid)
        if dk in seen_sids:
            raise GuideExportPackageStepError("sleeve_bom: DUPLICATE_SITE_ID")
        seen_sids.add(dk)
        cref = _guard_id(bd["catalog_ref"], f"sleeve_bom[{idx}].catalog_ref")
        en = _req_vec3(bd["entry_lps"], f"sleeve_bom[{idx}].entry_lps")
        ex = _req_vec3(bd["exit_lps"], f"sleeve_bom[{idx}].exit_lps")
        _check_axis_nonzero(en, ex, f"sleeve_bom[{idx}].axis")
        rad = _req_float(bd["expected_bore_radius_mm"], f"sleeve_bom[{idx}].expected_bore_radius_mm")
        ht = _req_float(bd["sleeve_height_mm"], f"sleeve_bom[{idx}].sleeve_height_mm")
        if rad <= 0.0 or ht <= 0.0 or max(rad, ht) > _MAX_THRESHOLD_MAG:
            raise GuideExportPackageStepError(f"sleeve_bom[{idx}]: OUT_OF_RANGE")
        bom_clean.append(
            {
                "site_id": sid,
                "catalog_ref": cref,
                "entry_lps": [en[0], en[1], en[2]],
                "exit_lps": [ex[0], ex[1], ex[2]],
                "expected_bore_radius_mm": rad,
                "sleeve_height_mm": ht,
            }
        )

    # 4. Validate per_sleeve measurements and cross-check BOM alignment
    raw_per = raw_qc["per_sleeve"]
    if type(raw_per) is not tuple or len(raw_per) != len(bom_clean):
        raise GuideExportPackageStepError("per_sleeve: LENGTH_MISMATCH")
    per_clean: List[Dict[str, Any]] = []
    for idx, (bm, pm) in enumerate(zip(bom_clean, raw_per)):
        try:
            pd = _validate_strict_dataclass_dict(
                pm,
                _SLEEVE_MEAS_FIELDS,
                label=f"per_sleeve[{idx}]",
                expected_type=SleeveBoreMatchResult,
            )
        except PhiF06GuardError as exc:
            raise GuideExportPackageStepError(str(exc)) from None
        sid = _guard_id(pd["site_id"], f"per_sleeve[{idx}].site_id")
        cref = _guard_id(pd["catalog_ref"], f"per_sleeve[{idx}].catalog_ref")
        exp_r = _req_float(pd["expected_bore_radius_mm"], f"per_sleeve[{idx}].expected_bore_radius_mm")
        if sid != bm["site_id"] or cref != bm["catalog_ref"] or exp_r != bm["expected_bore_radius_mm"]:
            raise GuideExportPackageStepError(f"per_sleeve[{idx}]: BOM_MISMATCH")
        is_open = _req_bool(pd["bore_open_and_unobstructed"], f"per_sleeve[{idx}].bore_open_and_unobstructed")
        in_tol = _req_bool(pd["bore_radius_within_tolerance"], f"per_sleeve[{idx}].bore_radius_within_tolerance")
        n_samp = _req_int(pd["n_bore_wall_samples"], f"per_sleeve[{idx}].n_bore_wall_samples")
        if n_samp < 0 or n_samp > _MAX_FACES:
            raise GuideExportPackageStepError(f"per_sleeve[{idx}].n_bore_wall_samples: OUT_OF_RANGE")

        r_min = pd["measured_bore_min_radius_mm"]
        r_max = pd["measured_bore_max_radius_mm"]
        r_med = pd["measured_bore_median_radius_mm"]
        r_err = pd["bore_radius_error_mm"]

        if not is_open:
            if r_min is not None or r_max is not None or r_med is not None or r_err is not None or in_tol or n_samp != 0:
                raise GuideExportPackageStepError(f"per_sleeve[{idx}]: OBSTRUCTED_INCONSISTENT")
            per_clean.append(
                {
                    "site_id": sid,
                    "catalog_ref": cref,
                    "expected_bore_radius_mm": exp_r,
                    "measured_bore_min_radius_mm": None,
                    "measured_bore_max_radius_mm": None,
                    "measured_bore_median_radius_mm": None,
                    "bore_radius_error_mm": None,
                    "bore_open_and_unobstructed": False,
                    "bore_radius_within_tolerance": False,
                    "n_bore_wall_samples": 0,
                }
            )
        else:
            r_min_f = _req_float(r_min, f"per_sleeve[{idx}].measured_bore_min_radius_mm")
            r_max_f = _req_float(r_max, f"per_sleeve[{idx}].measured_bore_max_radius_mm")
            r_med_f = _req_float(r_med, f"per_sleeve[{idx}].measured_bore_median_radius_mm")
            r_err_f = _req_float(r_err, f"per_sleeve[{idx}].bore_radius_error_mm")
            if r_min_f <= 0.0 or r_max_f < r_min_f - 1e-12 or not (r_min_f - 1e-12 <= r_med_f <= r_max_f + 1e-12):
                raise GuideExportPackageStepError(f"per_sleeve[{idx}]: INCONSISTENT_RADIUS_BOUNDS")
            exp_err = max(abs(r_min_f - exp_r), abs(r_max_f - exp_r))
            if abs(r_err_f - exp_err) > 1e-9 * max(1.0, exp_r, r_max_f) or n_samp < 3:
                raise GuideExportPackageStepError(f"per_sleeve[{idx}]: BORE_RADIUS_ERROR_MISMATCH")
            exp_in_tol = r_err_f <= max_br_thr + _btol(max_br_thr)
            if in_tol is not exp_in_tol:
                raise GuideExportPackageStepError(f"per_sleeve[{idx}]: TOLERANCE_FLAG_MISMATCH")
            per_clean.append(
                {
                    "site_id": sid,
                    "catalog_ref": cref,
                    "expected_bore_radius_mm": exp_r,
                    "measured_bore_min_radius_mm": r_min_f,
                    "measured_bore_max_radius_mm": r_max_f,
                    "measured_bore_median_radius_mm": r_med_f,
                    "bore_radius_error_mm": r_err_f,
                    "bore_open_and_unobstructed": True,
                    "bore_radius_within_tolerance": in_tol,
                    "n_bore_wall_samples": n_samp,
                }
            )

    # Distinct physical bore sanity check: two open matched bores cannot have one axis piercing the other's cylinder.
    open_site_idxs = [idx for idx, row in enumerate(per_clean) if row["bore_open_and_unobstructed"]]
    for p_i in range(len(open_site_idxs)):
        ia = open_site_idxs[p_i]
        en_a = (
            float(bom_clean[ia]["entry_lps"][0]),
            float(bom_clean[ia]["entry_lps"][1]),
            float(bom_clean[ia]["entry_lps"][2]),
        )
        ex_a = (
            float(bom_clean[ia]["exit_lps"][0]),
            float(bom_clean[ia]["exit_lps"][1]),
            float(bom_clean[ia]["exit_lps"][2]),
        )
        r_a = float(per_clean[ia]["measured_bore_min_radius_mm"])
        for p_j in range(p_i + 1, len(open_site_idxs)):
            ib = open_site_idxs[p_j]
            en_b = (
                float(bom_clean[ib]["entry_lps"][0]),
                float(bom_clean[ib]["entry_lps"][1]),
                float(bom_clean[ib]["entry_lps"][2]),
            )
            ex_b = (
                float(bom_clean[ib]["exit_lps"][0]),
                float(bom_clean[ib]["exit_lps"][1]),
                float(bom_clean[ib]["exit_lps"][2]),
            )
            r_b = float(per_clean[ib]["measured_bore_min_radius_mm"])
            if _bore_axes_cylinders_overlap(en_a, ex_a, r_a, en_b, ex_b, r_b):
                raise GuideExportPackageStepError("per_sleeve: DUPLICATE_PHYSICAL_BORE_OVERLAP")

    # 5. Validate counts, topology, float32 flags, metrics, verdict, safety labels, and SHA-256 digests
    n_v_raw = _req_int(raw_qc["n_vertices_raw"], "n_vertices_raw")
    n_v_weld = _req_int(raw_qc["n_vertices_welded"], "n_vertices_welded")
    n_f = _req_int(raw_qc["n_faces"], "n_faces")
    if n_v_raw < 4 or n_v_raw > _MAX_VERTICES or n_v_weld < 1 or n_v_weld > n_v_raw or n_f < 4 or n_f > _MAX_FACES:
        raise GuideExportPackageStepError("mesh_counts: OUT_OF_RANGE")

    is_wt = _req_bool(raw_qc["is_watertight_manifold"], "is_watertight_manifold")
    n_si = _req_int(raw_qc["n_self_intersections"], "n_self_intersections")
    if n_si < 0 or n_si > _MAX_FACES * _MAX_FACES:
        raise GuideExportPackageStepError("n_self_intersections: OUT_OF_RANGE")

    f32_col = _req_int(raw_qc["stl_float32_collapsed_faces"], "stl_float32_collapsed_faces")
    f32_flp = _req_int(raw_qc["stl_float32_normal_flips"], "stl_float32_normal_flips")
    f32_vfl = _req_bool(raw_qc["stl_float32_volume_sign_flipped"], "stl_float32_volume_sign_flipped")
    f32_ok = _req_bool(raw_qc["stl_float32_safe"], "stl_float32_safe")
    if f32_col < 0 or f32_col > n_f or f32_flp < 0 or f32_flp > n_f:
        raise GuideExportPackageStepError("stl_float32_counts: OUT_OF_RANGE")
    if f32_ok and ((f32_col > 0) or (f32_flp > 0) or f32_vfl):
        raise GuideExportPackageStepError("stl_float32_safe: MISMATCH_COUNTS")

    vol = _req_float(raw_qc["mesh_volume_mm3"], "mesh_volume_mm3")
    ext = _req_float(raw_qc["max_extent_mm"], "max_extent_mm")
    if ext < 0.0 or (is_wt and vol <= 0.0):
        raise GuideExportPackageStepError("mesh_metrics: INVALID_VOLUME_OR_EXTENT")

    n_bom = _req_int(raw_qc["n_bom_sleeves"], "n_bom_sleeves")
    n_open = _req_int(raw_qc["n_open_matched_sleeves"], "n_open_matched_sleeves")
    if n_bom != len(bom_clean):
        raise GuideExportPackageStepError("n_bom_sleeves: MISMATCH")
    exp_open = sum(1 for row in per_clean if row["bore_open_and_unobstructed"] and row["bore_radius_within_tolerance"])
    if n_open != exp_open:
        raise GuideExportPackageStepError("n_open_matched_sleeves: MISMATCH")

    open_errs = [row["bore_radius_error_mm"] for row in per_clean if row["bore_open_and_unobstructed"]]
    exp_max_err = (0.0 if float(max(open_errs)) == 0.0 else float(max(open_errs))) if open_errs else None
    act_max_err = raw_qc["max_bore_radius_error_mm"]
    act_max_err_val: Optional[float]
    if exp_max_err is None:
        if act_max_err is not None:
            raise GuideExportPackageStepError("max_bore_radius_error_mm: MUST_BE_NONE")
        act_max_err_val = None
    else:
        act_max_err_f = _req_float(act_max_err, "max_bore_radius_error_mm")
        if act_max_err_f != exp_max_err:
            raise GuideExportPackageStepError("max_bore_radius_error_mm: MISMATCH")
        act_max_err_val = act_max_err_f

    mesh_sha = _req_hex64(raw_qc["mesh_sha256"], "mesh_sha256")
    manifest_sha = _req_hex64(raw_qc["manifest_sha256"], "manifest_sha256")

    status = raw_qc["status"]
    passed = _req_bool(raw_qc["passed"], "passed")
    if type(status) is not str or status not in ("PASS", "FAIL"):
        raise GuideExportPackageStepError("status: INVALID_STATUS")
    try:
        reasons = _validate_closed_failure_reasons(
            raw_qc["failure_reasons"],
            _ALLOWED_REASONS,
            field_name="failure_reasons",
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageStepError(str(exc)) from None

    exp_reasons, exp_passed, exp_status = _independent_verdict(
        is_wt=is_wt,
        n_si=n_si,
        f32_ok=f32_ok,
        vol=vol,
        ext=ext,
        n_bom=n_bom,
        per_dicts=per_clean,
        label_dict=lbl_clean,
        th_dict=th_clean,
    )
    if reasons != exp_reasons or passed is not exp_passed or status != exp_status:
        raise GuideExportPackageStepError("verdict: STATUS_OR_REASONS_MISMATCH_RECOMPUTED")

    if (
        type(raw_qc["evidence_tier"]) is not str
        or raw_qc["evidence_tier"] != "ESTIMATED"
        or type(raw_qc["review_mode"]) is not str
        or raw_qc["review_mode"] != "draft_ai"
        or raw_qc["requires_doctor_confirmation"] is not True
        or raw_qc["printer_calibration_verified"] is not False
        or raw_qc["phi_free"] is not True
        or raw_qc["not_for_clinical_use"] is not True
    ):
        raise GuideExportPackageStepError("safety_labels: TAMPERED")

    # Independently recompute manifest_sha256 (immune to post-import monkeypatching on core module!)
    manifest_core: Dict[str, Any] = {
        "schema": "implantvn.guide_export_package_qc.v1",
        "frame": "CBCT_LPS",
        "units": "mm",
        "case_id": case_id,
        "embossed_label": lbl_clean,
        "sleeve_bom": bom_clean,
        "thresholds": th_clean,
        "per_sleeve": per_clean,
        "n_vertices_raw": n_v_raw,
        "n_vertices_welded": n_v_weld,
        "n_faces": n_f,
        "is_watertight_manifold": is_wt,
        "n_self_intersections": n_si,
        "stl_float32_collapsed_faces": f32_col,
        "stl_float32_normal_flips": f32_flp,
        "stl_float32_volume_sign_flipped": f32_vfl,
        "stl_float32_safe": f32_ok,
        "mesh_volume_mm3": vol,
        "max_extent_mm": ext,
        "n_bom_sleeves": n_bom,
        "n_open_matched_sleeves": n_open,
        "max_bore_radius_error_mm": act_max_err_val,
        "mesh_sha256": mesh_sha,
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "printer_calibration_verified": False,
        "phi_free": True,
        "not_for_clinical_use": True,
    }
    if manifest_sha != _independent_manifest_sha256_fn(manifest_core):
        raise GuideExportPackageStepError("manifest_sha256: DIGEST_MISMATCH_RECOMPUTED")

    payload: Dict[str, Any] = {
        "diagnostics_kind": "guide_export_package_and_bom_qc",
        "case_tag": clean_case_tag,
        "case_id": case_id,
        "frame": "CBCT_LPS",
        "units": "mm",
        "status": status,
        "passed": passed,
        "failure_reasons": list(reasons),
        "mesh_sha256": mesh_sha,
        "manifest_sha256": manifest_sha,
        "topology": {
            "n_vertices_raw": n_v_raw,
            "n_vertices_welded": n_v_weld,
            "n_faces": n_f,
            "is_watertight_manifold": is_wt,
            "n_self_intersections": n_si,
        },
        "stl_float32": {
            "collapsed_faces": f32_col,
            "normal_flips": f32_flp,
            "volume_sign_flipped": f32_vfl,
            "safe": f32_ok,
        },
        "metrics": {
            "mesh_volume_mm3": vol,
            "max_extent_mm": ext,
            "n_bom_sleeves": n_bom,
            "n_open_matched_sleeves": n_open,
            "max_bore_radius_error_mm": act_max_err_val,
        },
        "embossed_label": lbl_clean,
        "thresholds": th_clean,
        "sleeve_bom": bom_clean,
        "per_sleeve": per_clean,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "printer_calibration_verified": False,
        "phi_free": True,
        "not_for_clinical_use": True,
        "review_graph_attached": review_graph is not None,
        "review_graph_mutated": False,
    }

    # Run canonical nested payload guard over all non-digest fields (digests already strict 64-hex verified)
    check_payload = dict(payload)
    check_payload["mesh_sha256"] = "sha256_verified"
    check_payload["manifest_sha256"] = "sha256_verified"
    try:
        _validate_clean_nested_payload(
            check_payload,
            max_nodes=_PAYLOAD_MAX_NODES,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise GuideExportPackageStepError(str(exc)) from None

    try:
        _canonical_json_encode(payload)
    except (TypeError, ValueError):
        raise GuideExportPackageStepError("payload: JSON_SERIALIZATION_FAILED") from None

    return payload
