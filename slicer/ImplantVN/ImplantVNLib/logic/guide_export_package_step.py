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
_math_sqrt = math.sqrt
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


# ---------------------------------------------------------------------------
# Wave 25 (#204): Hardened zero-echo preset loader, Step 7 adapter & formatter
# ---------------------------------------------------------------------------

from collections.abc import Mapping as _Mapping, Sequence as _Sequence
from dataclasses import dataclass as _dataclass
import json as _json
import os as _os
from pathlib import Path as _Path
import stat as _stat
import sys as _sys
from typing import Union as _Union

import numpy as _np

from ivn.guide_body import bore_diameter_mm as _bore_diameter_mm
from ivn.guide_export_package_qc import (
    GuideExportPackageError as _GuideExportPackageError,
    _check_bore_slice_2d as _check_bore_slice_2d_core,
    _evaluate_guide_export_package_qc_impl as _evaluate_guide_export_package_qc_impl,
    _orthonormal_basis as _orthonormal_basis_core,
    evaluate_guide_export_package_qc as _evaluate_guide_export_package_qc,
)

# Bind core evaluator, JSON parser, and exact classes at module load so post-import
# monkeypatching on json or core QC modules cannot weaken validation.
_EVAL_EXPORT_PKG_QC = _evaluate_guide_export_package_qc
_EVAL_EXPORT_PKG_QC_IMPL = _evaluate_guide_export_package_qc_impl
_CHECK_BORE_SLICE_2D = _check_bore_slice_2d_core
_ORTHONORMAL_BASIS = _orthonormal_basis_core
_JSON_LOADS = _json.loads
_BORE_DIAMETER_MM = _bore_diameter_mm
_LABEL_SPEC_CLS = EmbossedGuideLabelSpec
_BOM_ENTRY_CLS = GuideSleeveBomEntry
_THRESHOLDS_CLS = GuideExportPackageThresholds
_CORE_ERROR_CLS = _GuideExportPackageError
_PHI_F06_GUARD_ERROR = PhiF06GuardError
_NP_NDARRAY = _np.ndarray
_NP_FLOAT64 = _np.float64
_NP_BOOL = _np.bool_
_NP_INTEGER = _np.integer
_NP_FLOATING = _np.floating

DEFAULT_GUIDE_EXPORT_PACKAGE_QC_PRESET: _Path = (
    _Path(__file__).resolve().parents[4] / "config" / "presets" / "guide_export_package_qc_ivn.json"
)
_MAX_PRESET_BYTES: int = 65536
_MAX_DISCLAIMER_CHARS: int = 1024
_MAX_COORD_MM: float = 1e6
_AXIS_UNIT_TOL: float = 1e-3
_SEAT_MATCH_TOL_MM: float = 1e-6
_UNSPECIFIED_SLEEVE_REF: str = "UNSPECIFIED-SLEEVE"

_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula", "ivn_estimated"})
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
        "printer_calibration_verified",
        "disclaimer_vi",
        "slab",
        "default_embossed_label",
        "profiles",
    }
)
_PRESET_SLAB_KEYS: FrozenSet[str] = frozenset(
    {
        "axial_end_trim_voxels",
        "min_axial_end_trim_mm",
        "min_eval_slab_height_mm",
    }
)
_PRESET_DEFAULT_LABEL_KEYS: FrozenSet[str] = frozenset(
    {
        "label_prefix",
        "character_height_mm",
        "relief_depth_mm",
        "stroke_width_mm",
    }
)
_PRESET_PROFILES_KEYS: FrozenSet[str] = frozenset({"export", "preview"})
_EXPECTED_SEAT_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "seat_diameter_mm",
        "channel_diameter_mm",
        "opening_side",
        "shoulder_from_bottom_mm",
    }
)
_ALLOWED_OPENING_SIDES: FrozenSet[str] = frozenset({"coronal", "apical"})
_WINDOWS_SYMLINK_REPARSE_TAGS: FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_ADAPTER_REASON_STEPPED_SEAT: str = "STEPPED_SEAT_ENGINE_UNSUPPORTED"
_ALLOWED_ADAPTER_REASONS: FrozenSet[str] = frozenset({_ADAPTER_REASON_STEPPED_SEAT})
_ALLOWED_EFFECTIVE_REASONS: FrozenSet[str] = _ALLOWED_REASONS | _ALLOWED_ADAPTER_REASONS
_ALLOWED_EFFECTIVE_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

_UNKNOWN_EXPORT_PKG_STATUS: str = (
    "QC gói xuất STL máng và danh mục ống dẫn (BOM): UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)


@_dataclass(frozen=True)
class GuideExportPackageQCPreset:
    """Validated chairside preset for Step 7 surgical-guide STL export package & BOM QC."""

    schema_version: int
    preset_id: str
    preset_source: str
    disclaimer_vi: str
    axial_end_trim_voxels: float
    min_axial_end_trim_mm: float
    min_eval_slab_height_mm: float
    default_label_prefix: str
    default_label_character_height_mm: float
    default_label_relief_depth_mm: float
    default_label_stroke_width_mm: float
    export_profile: GuideExportPackageThresholds
    preview_profile: GuideExportPackageThresholds
    frame: str = "CBCT_LPS"
    units: str = "mm"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    printer_calibration_verified: bool = False

    def profile(self, name: str) -> GuideExportPackageThresholds:
        if type(name) is str and name == "export":
            return self.export_profile
        if type(name) is str and name == "preview":
            return self.preview_profile
        raise GuideExportPackageStepError("guide_export_package_qc_preset: UNKNOWN_PROFILE")


def _clean_adapter_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _is_valid_preset_token(value: object, *, max_len: int = 64) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > max_len:
        return False
    if not _is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _reject_non_finite_preset_constant(_token: str) -> Any:
    raise GuideExportPackageStepError("guide_export_package_qc_preset: NON_FINITE_JSON_CONSTANT")


def _reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GuideExportPackageStepError("guide_export_package_qc_preset: DUPLICATE_JSON_KEY")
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
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: NUMERIC_OVERFLOW") from None
    if not _math_isfinite(fv):
        raise GuideExportPackageStepError("guide_export_package_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _math_copysign(1.0, fv) < 0.0:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_value:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise GuideExportPackageStepError("guide_export_package_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise GuideExportPackageStepError("guide_export_package_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _clean_adapter_zero(fv)


def _preset_exact_int(value: object, *, min_value: int, max_value: int) -> int:
    if type(value) is not int:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_INT_PARAMETER")
    if value < min_value or value > max_value:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: PARAMETER_OUT_OF_RANGE")
    return value


def _validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _MAX_DISCLAIMER_CHARS:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: DISCLAIMER_TOO_LONG")
    try:
        return _validate_clean_identifier(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PHI_F06_GUARD_ERROR:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _is_macos_root_alias(path: _Path) -> bool:
    return _sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _assert_not_symlink_or_junction(cur: _Path) -> None:
    if _is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise GuideExportPackageStepError("guide_export_package_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise GuideExportPackageStepError("guide_export_package_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _os.lstat(cur)
    except GuideExportPackageStepError:
        raise
    except OSError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: SYMLINK_PATH_REJECTED")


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
            raise GuideExportPackageStepError("guide_export_package_qc_preset: UNREADABLE_PRESET_FILE") from None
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
        lst = _os.lstat(path)
    except OSError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not _stat.S_ISREG(lst.st_mode)
    ):
        raise GuideExportPackageStepError("guide_export_package_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _MAX_PRESET_BYTES:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _os.lstat(resolved)
    except OSError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _WINDOWS_SYMLINK_REPARSE_TAGS
        or not _stat.S_ISREG(rst.st_mode)
    ):
        raise GuideExportPackageStepError("guide_export_package_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _MAX_PRESET_BYTES:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _os.O_RDONLY | getattr(_os, "O_NOFOLLOW", 0)
    try:
        fd = _os.open(_os.fspath(path), flags)
    except OSError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _os.fstat(fd)
        if (
            not _stat.S_ISREG(fst.st_mode)
            or fst.st_size > _MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
            or (rst.st_dev, rst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _os.read(fd, _MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_PRESET_BYTES:
                raise GuideExportPackageStepError("guide_export_package_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except GuideExportPackageStepError:
        raise
    except OSError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_UTF8") from None


def _parse_export_pkg_profile(raw_profile: object) -> GuideExportPackageThresholds:
    if type(raw_profile) is not dict or set(raw_profile.keys()) != _THRESHOLDS_FIELDS:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_PROFILE_KEYS")

    min_v = _preset_exact_float(raw_profile["min_mesh_volume_mm3"], allow_zero=False, max_value=_MAX_THRESHOLD_MAG)
    max_v = _preset_exact_float(raw_profile["max_mesh_volume_mm3"], allow_zero=False, max_value=_MAX_THRESHOLD_MAG)
    max_ext = _preset_exact_float(raw_profile["max_bbox_extent_mm"], allow_zero=False, max_value=_MAX_THRESHOLD_MAG)
    min_ch = _preset_exact_float(
        raw_profile["min_emboss_char_height_mm"], allow_zero=False, max_value=_MAX_THRESHOLD_MAG
    )
    min_rd = _preset_exact_float(
        raw_profile["min_emboss_relief_depth_mm"], allow_zero=False, max_value=_MAX_THRESHOLD_MAG
    )
    max_rd = _preset_exact_float(
        raw_profile["max_emboss_relief_depth_mm"], allow_zero=False, max_value=_MAX_THRESHOLD_MAG
    )
    min_sw = _preset_exact_float(
        raw_profile["min_emboss_stroke_width_mm"], allow_zero=False, max_value=_MAX_THRESHOLD_MAG
    )
    max_br = _preset_exact_float(
        raw_profile["max_bore_radius_error_mm"], allow_zero=True, max_value=_MAX_THRESHOLD_MAG
    )
    min_cnt = _preset_exact_int(raw_profile["min_bom_sleeve_count"], min_value=1, max_value=_MAX_BOM_SLEEVES)

    if max_v < min_v or max_rd < min_rd:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVERTED_PROFILE_BOUNDS")

    try:
        return _THRESHOLDS_CLS(
            min_mesh_volume_mm3=min_v,
            max_mesh_volume_mm3=max_v,
            max_bbox_extent_mm=max_ext,
            min_emboss_char_height_mm=min_ch,
            min_emboss_relief_depth_mm=min_rd,
            max_emboss_relief_depth_mm=max_rd,
            min_emboss_stroke_width_mm=min_sw,
            max_bore_radius_error_mm=max_br,
            min_bom_sleeve_count=min_cnt,
        )
    except (_CORE_ERROR_CLS, ValueError, TypeError):
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_THRESHOLDS") from None


def load_guide_export_package_qc_preset(
    preset_path: Optional[_Union[_Path, str, _os.PathLike]] = None,
) -> GuideExportPackageQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/guide_export_package_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_GUIDE_EXPORT_PACKAGE_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise GuideExportPackageStepError("guide_export_package_qc_preset: EMPTY_PRESET_PATH")
        path = _Path(preset_path)
    elif isinstance(preset_path, _os.PathLike):
        try:
            raw_fspath = _os.fspath(preset_path)
        except (TypeError, ValueError):
            raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise GuideExportPackageStepError("guide_export_package_qc_preset: EMPTY_PRESET_PATH")
        path = _Path(raw_fspath)
    else:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_PRESET_PATH")

    text = _read_regular_preset_text(path)
    try:
        raw = _JSON_LOADS(
            text,
            parse_constant=_reject_non_finite_preset_constant,
            object_pairs_hook=_reject_duplicate_preset_keys,
        )
    except GuideExportPackageStepError:
        raise
    except (_json.JSONDecodeError, RecursionError, ValueError, TypeError):
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _PRESET_TOP_KEYS:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _is_valid_preset_token(preset_id):
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _guard_id(preset_id, "preset_id")
    except GuideExportPackageStepError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _ALLOWED_PRESET_SOURCES:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise GuideExportPackageStepError("guide_export_package_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise GuideExportPackageStepError("guide_export_package_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GuideExportPackageStepError("guide_export_package_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GuideExportPackageStepError("guide_export_package_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: CONFIRMATION_MUST_BE_TRUE")
    if raw["printer_calibration_verified"] is not False:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: PRINTER_CALIBRATION_MUST_BE_FALSE")

    disclaimer_vi = _validate_preset_disclaimer(raw["disclaimer_vi"])

    slab = raw["slab"]
    if type(slab) is not dict or set(slab.keys()) != _PRESET_SLAB_KEYS:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_SLAB_SECTION")
    axial_end_trim_voxels = _preset_exact_float(slab["axial_end_trim_voxels"], allow_zero=False, max_value=10.0)
    min_axial_end_trim_mm = _preset_exact_float(slab["min_axial_end_trim_mm"], allow_zero=True, max_value=10.0)
    min_eval_slab_height_mm = _preset_exact_float(slab["min_eval_slab_height_mm"], allow_zero=False, max_value=100.0)

    def_lbl = raw["default_embossed_label"]
    if type(def_lbl) is not dict or set(def_lbl.keys()) != _PRESET_DEFAULT_LABEL_KEYS:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_DEFAULT_LABEL_SECTION")
    lbl_prefix = def_lbl["label_prefix"]
    if not _is_valid_preset_token(lbl_prefix, max_len=32):
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_DEFAULT_LABEL_PREFIX")
    try:
        lbl_prefix = _guard_id(lbl_prefix, "default_embossed_label.label_prefix")
    except GuideExportPackageStepError:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_DEFAULT_LABEL_PREFIX") from None
    lbl_ch = _preset_exact_float(def_lbl["character_height_mm"], allow_zero=False, max_value=100.0)
    lbl_rd = _preset_exact_float(def_lbl["relief_depth_mm"], allow_zero=False, max_value=10.0)
    lbl_sw = _preset_exact_float(def_lbl["stroke_width_mm"], allow_zero=False, max_value=10.0)

    profiles = raw["profiles"]
    if type(profiles) is not dict or set(profiles.keys()) != _PRESET_PROFILES_KEYS:
        raise GuideExportPackageStepError("guide_export_package_qc_preset: INVALID_PROFILES_SECTION")
    export_profile = _parse_export_pkg_profile(profiles["export"])
    preview_profile = _parse_export_pkg_profile(profiles["preview"])

    return GuideExportPackageQCPreset(
        schema_version=1,
        preset_id=preset_id,
        preset_source=preset_source,
        disclaimer_vi=disclaimer_vi,
        axial_end_trim_voxels=axial_end_trim_voxels,
        min_axial_end_trim_mm=min_axial_end_trim_mm,
        min_eval_slab_height_mm=min_eval_slab_height_mm,
        default_label_prefix=lbl_prefix,
        default_label_character_height_mm=lbl_ch,
        default_label_relief_depth_mm=lbl_rd,
        default_label_stroke_width_mm=lbl_sw,
        export_profile=export_profile,
        preview_profile=preview_profile,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        printer_calibration_verified=False,
    )


def _coerce_adapter_scalar(value: object, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, _NP_BOOL)) or not isinstance(value, (int, float, _NP_INTEGER, _NP_FLOATING)):
        raise GuideExportPackageStepError("guide_export_package_qc: INVALID_NUMERIC_METADATA")
    fv = float(value)
    if not _math_isfinite(fv) or abs(fv) > _MAX_COORD_MM:
        raise GuideExportPackageStepError("guide_export_package_qc: NON_FINITE_METADATA")
    if allow_zero:
        if fv < 0.0:
            raise GuideExportPackageStepError("guide_export_package_qc: NEGATIVE_METADATA")
    else:
        if fv <= 0.0:
            raise GuideExportPackageStepError("guide_export_package_qc: NON_POSITIVE_METADATA")
    return _clean_adapter_zero(fv)


def _coerce_adapter_vec3(value: object) -> _np.ndarray:
    if isinstance(value, (str, bytes, bytearray)) or value is None:
        raise GuideExportPackageStepError("guide_export_package_qc: INVALID_VEC3_METADATA")
    if isinstance(value, _NP_NDARRAY):
        if value.dtype == _np.bool_ or value.shape != (3,):
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_VEC3_METADATA")
        arr = _np.asarray(value, dtype=_NP_FLOAT64)
    elif isinstance(value, (list, tuple)):
        if len(value) != 3 or any(
            isinstance(c, (bool, _NP_BOOL)) or not isinstance(c, (int, float, _NP_INTEGER, _NP_FLOATING))
            for c in value
        ):
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_VEC3_METADATA")
        arr = _np.asarray([float(c) for c in value], dtype=_NP_FLOAT64)
    else:
        raise GuideExportPackageStepError("guide_export_package_qc: INVALID_VEC3_METADATA")
    if arr.shape != (3,) or not bool(_np.all(_np.isfinite(arr))) or float(_np.max(_np.abs(arr))) > _MAX_COORD_MM:
        raise GuideExportPackageStepError("guide_export_package_qc: NON_FINITE_VEC3_METADATA")
    return arr


def _cross_check_export_seat(seat_obj: Any, seat_md: Any) -> Optional[Tuple[float, float, str, float]]:
    """Verify ``result.guide.seats[i]`` matches ``metadata['guide_parameters']['seats'][i]``."""
    if seat_obj is None:
        if seat_md is not None:
            raise GuideExportPackageStepError("guide_export_package_qc: SEAT_METADATA_MISMATCH")
        return None
    if type(seat_md) is not dict or set(seat_md.keys()) != _EXPECTED_SEAT_DICT_KEYS:
        raise GuideExportPackageStepError("guide_export_package_qc: INVALID_SEAT_METADATA")

    try:
        obj_seat_d = _coerce_adapter_scalar(getattr(seat_obj, "seat_diameter_mm"), allow_zero=False)
        obj_chan_d = _coerce_adapter_scalar(getattr(seat_obj, "channel_diameter_mm"), allow_zero=False)
        obj_shoulder = _coerce_adapter_scalar(getattr(seat_obj, "shoulder_from_bottom_mm"), allow_zero=True)
        obj_opening = getattr(seat_obj, "opening_side")
    except AttributeError:
        raise GuideExportPackageStepError("guide_export_package_qc: INVALID_SEAT_OBJECT") from None

    md_seat_d = _coerce_adapter_scalar(seat_md["seat_diameter_mm"], allow_zero=False)
    md_chan_d = _coerce_adapter_scalar(seat_md["channel_diameter_mm"], allow_zero=False)
    md_shoulder = _coerce_adapter_scalar(seat_md["shoulder_from_bottom_mm"], allow_zero=True)
    md_opening = seat_md["opening_side"]

    if (
        type(obj_opening) is not str
        or obj_opening not in _ALLOWED_OPENING_SIDES
        or type(md_opening) is not str
        or obj_opening != md_opening
    ):
        raise GuideExportPackageStepError("guide_export_package_qc: SEAT_OPENING_MISMATCH")
    if (
        abs(obj_seat_d - md_seat_d) > _SEAT_MATCH_TOL_MM
        or abs(obj_chan_d - md_chan_d) > _SEAT_MATCH_TOL_MM
        or abs(obj_shoulder - md_shoulder) > _SEAT_MATCH_TOL_MM
    ):
        raise GuideExportPackageStepError("guide_export_package_qc: SEAT_PARAMETER_MISMATCH")
    if obj_seat_d <= obj_chan_d:
        raise GuideExportPackageStepError("guide_export_package_qc: INVALID_SEAT_DIAMETERS")
    return obj_seat_d, obj_chan_d, obj_opening, obj_shoulder


def _resolve_sleeve_catalog_ref(
    idx: int,
    *,
    caller_refs: Optional[List[str]],
    sleeve_sources: Any,
    n_sleeves: int,
) -> Tuple[str, str]:
    """Resolve PHI-free BOM ``catalog_ref`` in priority order (Opus 204-1):

    1. Explicit caller ``catalog_refs[i]`` (already validated; fail-closed on bad caller input).
    2. ``metadata["sleeve_sources"][i]["sleeve_ref"]`` validated through ``_guard_id``.
    3. Fallback ``"UNSPECIFIED-SLEEVE"`` when missing or rejected by ``_guard_id``.
    """
    if caller_refs is not None:
        return caller_refs[idx], "caller"

    if (
        isinstance(sleeve_sources, (list, tuple))
        and len(sleeve_sources) == n_sleeves
        and type(sleeve_sources[idx]) is dict
    ):
        raw_ref = sleeve_sources[idx].get("sleeve_ref")
        if type(raw_ref) is str and raw_ref.strip():
            try:
                clean_ref = _guard_id(raw_ref, f"sleeve_sources[{idx}].sleeve_ref")
                return clean_ref, "sleeve_sources"
            except GuideExportPackageStepError:
                return _UNSPECIFIED_SLEEVE_REF, "unspecified_fallback"
    return _UNSPECIFIED_SLEEVE_REF, "unspecified_fallback"


def _min_dist2_origin_to_segs_2d(
    ax: _np.ndarray,
    ay: _np.ndarray,
    bx: _np.ndarray,
    by: _np.ndarray,
) -> _np.ndarray:
    """Exact vectorized squared Euclidean distance from (0, 0) to 2D segments [a, b]."""
    ex = bx - ax
    ey = by - ay
    e2 = ex * ex + ey * ey
    s2 = _np.maximum(1.0, _np.maximum(ax * ax + ay * ay, bx * bx + by * by))
    deg = e2 <= 1e-24 * s2
    safe_e2 = _np.where(deg, 1.0, e2)
    with _np.errstate(divide="ignore", invalid="ignore"):
        t = _np.where(deg, 0.0, _np.clip(-(ax * ex + ay * ey) / safe_e2, 0.0, 1.0))
    px = ax + t * ex
    py = ay + t * ey
    return px * px + py * py


def _min_dist_origin_to_clipped_tris_2d(
    vx: _np.ndarray,
    vy: _np.ndarray,
    vz: _np.ndarray,
    f_sub: _np.ndarray,
    z_lo: float,
    z_hi: float,
) -> float:
    """Exact lower bound (min Euclidean distance to z-axis) over ``T ∩ {z_lo <= z <= z_hi}``."""
    if f_sub.shape[0] == 0:
        return float("inf")

    i0, i1, i2 = f_sub[:, 0], f_sub[:, 1], f_sub[:, 2]
    x0, x1, x2 = vx[i0], vx[i1], vx[i2]
    y0, y1, y2 = vy[i0], vy[i1], vy[i2]
    z0, z1, z2 = vz[i0], vz[i1], vz[i2]

    # 1. Exact vertical-axis piercing test: (0, 0, z*) in T with z* in [z_lo, z_hi].
    det = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    scale2 = _np.maximum(
        1.0,
        _np.maximum(
            _np.maximum(x0 * x0 + y0 * y0, x1 * x1 + y1 * y1),
            x2 * x2 + y2 * y2,
        ),
    )
    nz_det = _np.abs(det) > 1e-18 * scale2
    safe_det = _np.where(nz_det, det, 1.0)
    with _np.errstate(divide="ignore", invalid="ignore"):
        bu = (x1 * y2 - y1 * x2) / safe_det
        bv = (x2 * y0 - y2 * x0) / safe_det
        bw = (x0 * y1 - y0 * x1) / safe_det
    in_tri_xy = nz_det & (bu >= -1e-12) & (bv >= -1e-12) & (bw >= -1e-12)
    if bool(_np.any(in_tri_xy)):
        z_star = bu * z0 + bv * z1 + bw * z2
        z_eps = 1e-12 * max(1.0, abs(z_lo), abs(z_hi))
        if bool(_np.any(in_tri_xy & (z_star >= z_lo - z_eps) & (z_star <= z_hi + z_eps))):
            return 0.0

    best_d2 = float("inf")

    # 2. All 3 triangle edges clipped to [z_lo, z_hi].
    for ea, eb in ((0, 1), (1, 2), (2, 0)):
        ia, ib = f_sub[:, ea], f_sub[:, eb]
        xa, ya, za = vx[ia], vy[ia], vz[ia]
        xb, yb, zb = vx[ib], vy[ib], vz[ib]
        keep_e = (_np.maximum(za, zb) >= z_lo) & (_np.minimum(za, zb) <= z_hi)
        if not bool(_np.any(keep_e)):
            continue
        xa_k, ya_k, za_k = xa[keep_e], ya[keep_e], za[keep_e]
        xb_k, yb_k, zb_k = xb[keep_e], yb[keep_e], zb[keep_e]
        dz_e = zb_k - za_k
        flat_e = _np.abs(dz_e) <= 1e-18 * _np.maximum(1.0, _np.maximum(_np.abs(za_k), _np.abs(zb_k)))
        safe_dz = _np.where(flat_e, 1.0, dz_e)
        with _np.errstate(divide="ignore", invalid="ignore"):
            t_lo = (z_lo - za_k) / safe_dz
            t_hi = (z_hi - za_k) / safe_dz
        ta = _np.where(flat_e, 0.0, _np.maximum(0.0, _np.minimum(t_lo, t_hi)))
        tb = _np.where(flat_e, 1.0, _np.minimum(1.0, _np.maximum(t_lo, t_hi)))
        valid_e = ta <= tb
        if not bool(_np.any(valid_e)):
            continue
        xa_v, ya_v = xa_k[valid_e], ya_k[valid_e]
        dx_v, dy_v = xb_k[valid_e] - xa_v, yb_k[valid_e] - ya_v
        ta_v, tb_v = ta[valid_e], tb[valid_e]
        d2_e = float(
            _np.min(
                _min_dist2_origin_to_segs_2d(
                    xa_v + ta_v * dx_v,
                    ya_v + ta_v * dy_v,
                    xa_v + tb_v * dx_v,
                    ya_v + tb_v * dy_v,
                )
            )
        )
        if d2_e < best_d2:
            best_d2 = d2_e

    # 3. Horizontal cap segments T ∩ {z = z_lo} and T ∩ {z = z_hi}.
    for z_c in (z_lo, z_hi):
        ab0 = z0 > z_c
        ab1 = z1 > z_c
        ab2 = z2 > z_c
        n_ab = ab0.astype(_np.int8) + ab1.astype(_np.int8) + ab2.astype(_np.int8)
        strad = (n_ab == 1) | (n_ab == 2)
        if not bool(_np.any(strad)):
            continue
        fs = f_sub[strad]
        s_ab0, s_ab1 = ab0[strad], ab1[strad]
        s_nab1 = n_ab[strad] == 1
        m0 = _np.where(s_nab1, s_ab0, ~s_ab0)
        m1 = _np.where(s_nab1, s_ab1, ~s_ab1)
        lone_k = _np.where(m0, 0, _np.where(m1, 1, 2))
        rows = _np.arange(fs.shape[0])
        il = fs[rows, lone_k]
        j1 = fs[rows, (lone_k + 1) % 3]
        j2 = fs[rows, (lone_k + 2) % 3]
        zl = vz[il]
        d1 = vz[j1] - zl
        d2 = vz[j2] - zl
        with _np.errstate(divide="ignore", invalid="ignore"):
            t1 = _np.where(_np.abs(d1) > 0.0, _np.clip((z_c - zl) / d1, 0.0, 1.0), 0.0)
            t2 = _np.where(_np.abs(d2) > 0.0, _np.clip((z_c - zl) / d2, 0.0, 1.0), 0.0)
        d2_c = float(
            _np.min(
                _min_dist2_origin_to_segs_2d(
                    vx[il] + t1 * (vx[j1] - vx[il]),
                    vy[il] + t1 * (vy[j1] - vy[il]),
                    vx[il] + t2 * (vx[j2] - vx[il]),
                    vy[il] + t2 * (vy[j2] - vy[il]),
                )
            )
        )
        if d2_c < best_d2:
            best_d2 = d2_c

    return _math_sqrt(best_d2) if best_d2 != float("inf") else float("inf")


def _stepped_channel_confirmed_obstructed(
    vertices: Any,
    faces: Any,
    *,
    bottom_arr: _np.ndarray,
    u_cor: _np.ndarray,
    height_mm: float,
    shoulder_mm: float,
    opening_side: str,
    z0: float,
    z1: float,
    expected_bore_r: float,
    max_bore_err_thr: float,
) -> bool:
    """Confirm via exact 2D channel + seat slices and a conservative seat-slab clearance bound
    that the full V2-156 evaluator's clearance cylinder ``min(r_min_val, r_env)`` MUST strike
    the stepped drill channel (and that the seat slice itself is within tolerance).

    Returns ``False`` on any malformed input, open/inverted slice, missing counterbore,
    undersized/oversized seat, or ambiguous geometry so the caller falls back to full
    ``_evaluate_sleeve_bore``.
    """
    r_env = expected_bore_r - max_bore_err_thr
    if (not _math_isfinite(r_env)) or r_env <= 0.0:
        return False
    if (not (_math_isfinite(z0) and _math_isfinite(z1))) or (z1 - z0) <= 1e-4:
        return False
    if opening_side == "coronal":
        z_ch_lo, z_ch_hi = 0.0, shoulder_mm
    elif opening_side == "apical":
        z_ch_lo, z_ch_hi = shoulder_mm, height_mm
    else:
        return False
    if (not (_math_isfinite(z_ch_lo) and _math_isfinite(z_ch_hi))) or (z_ch_hi - z_ch_lo) <= 1e-4:
        return False
    if type(vertices) is not _np.ndarray or type(faces) is not _np.ndarray:
        return False
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or vertices.shape[0] < 4
        or vertices.shape[0] > _MAX_VERTICES
        or vertices.dtype == _np.dtype(bool)
        or (vertices.dtype.kind == "u" and vertices.dtype.itemsize == 8)
        or _np.iscomplexobj(vertices)
        or vertices.dtype.kind not in "fiu"
    ):
        return False
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or faces.shape[0] < 4
        or faces.shape[0] > _MAX_FACES
        or faces.dtype == _np.dtype(bool)
        or (faces.dtype.kind == "u" and faces.dtype.itemsize == 8)
        or faces.dtype.kind not in "iu"
    ):
        return False
    f_arr = faces if faces.dtype == _np.int64 else faces.astype(_np.int64, copy=False)
    if int(f_arr.min()) < 0 or int(f_arr.max()) >= int(vertices.shape[0]):
        return False
    v_arr = vertices if vertices.dtype == _np.float64 else vertices.astype(_np.float64, copy=False)
    if not bool(_np.all(_np.isfinite(v_arr))) or float(_np.max(_np.abs(v_arr))) > 1e9:
        return False

    # SE(3)-invariant upper bounds on welding drift and full evaluator clearance tolerance.
    v_span_ub = float(_np.max(_np.abs(v_arr - bottom_arr[None, :])))
    weld_tol_ub = 1e-9 * max(1.0, 4.0 * v_span_ub)
    seg_len = z1 - z0
    ext_margin = max(seg_len, 2.0 * expected_bore_r)
    z_pad = max(1e-6, 1e-6 * max(1.0, seg_len), 10.0 * weld_tol_ub)
    clear_tol_ub = 1e-5 * max(1.0, expected_bore_r + max_bore_err_thr)
    margin = max(1e-4, 1e-4 * max(1.0, r_env), 2.0 * clear_tol_ub + 10.0 * weld_tol_ub)

    # Drill-channel slice must sit strictly inside step-5(b)'s unconditional exterior slab.
    z_ch = 0.5 * (z_ch_lo + z_ch_hi)
    if z_ch <= z0 - ext_margin + z_pad or z_ch >= z1 + ext_margin - z_pad:
        return False

    vz_all = (v_arr - bottom_arr[None, :]) @ u_cor
    fz_all = vz_all[f_arr]
    fz_min_all = fz_all.min(axis=1)
    fz_max_all = fz_all.max(axis=1)
    e1, e2 = _ORTHONORMAL_BASIS(u_cor)
    r_capture = max(4.0 * expected_bore_r, expected_bore_r + max_bore_err_thr + 6.0)

    def _run_slice(z_s: float, min_fn_len: float) -> Optional[Tuple[set, Optional[int], float, float]]:
        ab = fz_all > z_s
        n_ab_s = ab.sum(axis=1)
        strad = _np.flatnonzero((n_ab_s == 1) | (n_ab_s == 2))
        if strad.size < 3:
            return None
        f_st = f_arr[strad]
        uniq_v, inv_f = _np.unique(f_st.ravel(), return_inverse=True)
        f_loc = inv_f.reshape(-1, 3)
        rel_sub = v_arr[uniq_v] - bottom_arr[None, :]
        vx_sub = _np.ascontiguousarray(rel_sub @ e1, dtype=_np.float64)
        vy_sub = _np.ascontiguousarray(rel_sub @ e2, dtype=_np.float64)
        vz_sub = _np.ascontiguousarray(vz_all[uniq_v] - z_s, dtype=_np.float64)

        fx = vx_sub[f_loc]
        fy = vy_sub[f_loc]
        in_xy = (
            (fx.max(axis=1) >= -r_capture)
            & (fx.min(axis=1) <= r_capture)
            & (fy.max(axis=1) >= -r_capture)
            & (fy.min(axis=1) <= r_capture)
        )
        cand_loc = _np.flatnonzero(in_xy)
        if cand_loc.size < 3:
            return None

        p0 = rel_sub[f_loc[:, 0]]
        fn = _np.cross(rel_sub[f_loc[:, 1]] - p0, rel_sub[f_loc[:, 2]] - p0)
        fn_len = _np.linalg.norm(fn, axis=1)
        valid_fn = fn_len > min_fn_len
        cand_loc = cand_loc[valid_fn[cand_loc]]
        if cand_loc.size < 3:
            return None
        safe_len = _np.where(valid_fn, fn_len, 1.0)
        fn_unit = fn / safe_len[:, None]
        fn_nx = _np.ascontiguousarray(fn_unit @ e1, dtype=_np.float64)
        fn_ny = _np.ascontiguousarray(fn_unit @ e2, dtype=_np.float64)

        return _CHECK_BORE_SLICE_2D(
            0.0,
            cand_fids=cand_loc,
            f_weld=f_loc,
            vx=vx_sub,
            vy=vy_sub,
            vz=vz_sub,
            fn_nx=fn_nx,
            fn_ny=fn_ny,
            comp_labels=None,
            r_capture=r_capture,
        )

    # 1. Exact drill-channel slice: must be closed, inward, and strictly inside r_env - margin.
    # Require fn_len > 1e-10 so every channel-wall face remains above V2-156's 1e-12 filter after welding.
    sl_ch = _run_slice(z_ch, 1e-10)
    if sl_ch is None:
        return False
    r_slice_max = sl_ch[3]
    if (not _math_isfinite(r_slice_max)) or (r_slice_max >= r_env - margin):
        return False

    # 2. Exact seat-slab slice: must be closed, inward, and within tolerance of expected_bore_r.
    z_seat = 0.5 * (z0 + z1)
    sl_seat = _run_slice(z_seat, 1e-12)
    if sl_seat is None:
        return False
    r_seat_min, r_seat_max = sl_seat[2], sl_seat[3]
    if (
        (not _math_isfinite(r_seat_min))
        or (not _math_isfinite(r_seat_max))
        or r_seat_min <= 1e-6
        or max(abs(r_seat_min - expected_bore_r), abs(r_seat_max - expected_bore_r)) > max_bore_err_thr
    ):
        return False

    # 3. Exact lower bound on r_min_val across ALL triangles clipped to padded seat slab [z0 - z_pad, z1 + z_pad].
    # Skip ONLY when this lower bound strictly exceeds r_slice_max + margin so
    # min(r_min_val, r_env) - clear_tol > r_slice_max + weld_tol_ub is mathematically guaranteed.
    z_lo_p = z0 - z_pad
    z_hi_p = z1 + z_pad
    in_slab = _np.flatnonzero((fz_max_all >= z_lo_p) & (fz_min_all <= z_hi_p))
    if in_slab.size == 0:
        return False

    r_ub = r_slice_max + margin
    r_box = r_ub + 1e-6 * max(1.0, r_ub)
    f_sl = f_arr[in_slab]
    uniq_s, inv_s = _np.unique(f_sl.ravel(), return_inverse=True)
    f_sl_loc = inv_s.reshape(-1, 3)
    rel_s = v_arr[uniq_s] - bottom_arr[None, :]
    vx_s = rel_s @ e1
    vy_s = rel_s @ e2
    vz_s = vz_all[uniq_s]
    fx_s = vx_s[f_sl_loc]
    fy_s = vy_s[f_sl_loc]
    in_xy_s = (
        (fx_s.max(axis=1) >= -r_box)
        & (fx_s.min(axis=1) <= r_box)
        & (fy_s.max(axis=1) >= -r_box)
        & (fy_s.min(axis=1) <= r_box)
    )
    f_cand = f_sl_loc[in_xy_s]
    r_slab_lb = _min_dist_origin_to_clipped_tris_2d(vx_s, vy_s, vz_s, f_cand, z_lo_p, z_hi_p)
    return r_slab_lb > r_ub


def evaluate_guide_result_export_package_qc(
    result: Any,
    *,
    embossed_label: Optional[EmbossedGuideLabelSpec] = None,
    catalog_refs: Optional[_Sequence[str]] = None,
    preset_path: Optional[_Union[_Path, str, _os.PathLike]] = None,
    case_tag: str = "step7_export_pkg",
    review_graph: Optional[ReviewGraph] = None,
) -> Dict[str, Any]:
    """Read-only chairside Step 7 adapter evaluating V2-156 export-package & BOM QC on ``GuidePipelineResult``.

    - Strictly read-only on ``result.metadata``, ``result.metadata_path``, ``result.stl_path``,
      and ``review_graph`` (zero mutation, zero disk writes).
    - Selects ``"preview"`` profile ONLY when ``metadata.get("preview_only") is True``;
      ``False`` or missing key selects the stricter ``"export"`` profile.
    - Matches carved bore radii in ``ivn.guide_body`` exactly:
      stepped seat -> ``0.5 * seat_diameter_mm``; plain bore -> ``0.5 * bore_diameter_mm(inner, gap)``.
    """
    _validate_review_graph(review_graph)
    clean_case_tag = _guard_id(case_tag, "case_tag")
    preset = load_guide_export_package_qc_preset(preset_path)

    guide = getattr(result, "guide", None)
    body = getattr(guide, "body", None)
    seats_guide = getattr(guide, "seats", None)
    md = getattr(result, "metadata", None)
    if guide is None or body is None or type(md) is not dict:
        raise GuideExportPackageStepError("guide_export_package_qc: MALFORMED_GUIDE_RESULT")

    vertices = getattr(body, "vertices", None)
    faces = getattr(body, "faces", None)
    if vertices is None or faces is None:
        raise GuideExportPackageStepError("guide_export_package_qc: MISSING_GUIDE_MESH")

    gp = md.get("guide_parameters")
    if type(gp) is not dict:
        raise GuideExportPackageStepError("guide_export_package_qc: MISSING_GUIDE_PARAMETERS")
    spacing_mm = _coerce_adapter_scalar(gp.get("spacing_mm"), allow_zero=False)
    bore_gap_mm = _coerce_adapter_scalar(gp.get("bore_gap_mm"), allow_zero=True)
    n_sleeves_gp = gp.get("n_sleeves")
    if type(n_sleeves_gp) is not int or n_sleeves_gp < 1 or n_sleeves_gp > _MAX_BOM_SLEEVES:
        raise GuideExportPackageStepError("guide_export_package_qc: INVALID_N_SLEEVES")

    if "preview_only" in md and type(md["preview_only"]) is not bool:
        raise GuideExportPackageStepError("guide_export_package_qc: INVALID_PREVIEW_ONLY_FLAG")
    is_preview = md.get("preview_only") is True
    profile_name = "preview" if is_preview else "export"
    thresholds = preset.profile(profile_name)

    sleeves_md = md.get("sleeves")
    seats_gp = gp.get("seats")
    if (
        not isinstance(sleeves_md, (list, tuple))
        or not isinstance(seats_guide, (list, tuple))
        or not isinstance(seats_gp, (list, tuple))
        or len(sleeves_md) != n_sleeves_gp
        or len(seats_guide) != n_sleeves_gp
        or len(seats_gp) != n_sleeves_gp
    ):
        raise GuideExportPackageStepError("guide_export_package_qc: SLEEVE_SEAT_COUNT_MISMATCH")

    caller_refs: Optional[List[str]] = None
    if catalog_refs is not None:
        if isinstance(catalog_refs, (str, bytes, bytearray)) or not isinstance(catalog_refs, (list, tuple)):
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_CATALOG_REFS")
        if len(catalog_refs) != n_sleeves_gp:
            raise GuideExportPackageStepError("guide_export_package_qc: CATALOG_REFS_LENGTH_MISMATCH")
        caller_refs = [_guard_id(ref, f"catalog_refs[{i}]") for i, ref in enumerate(catalog_refs)]

    if embossed_label is not None:
        if type(embossed_label) is not _LABEL_SPEC_CLS:
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_EMBOSSED_LABEL_TYPE")
        resolved_label = embossed_label
        label_source = "caller"
    else:
        nom_text = _guard_id(f"{preset.default_label_prefix}-{clean_case_tag}"[:64], "embossed_label.label_text")
        try:
            resolved_label = _LABEL_SPEC_CLS(
                label_text=nom_text,
                character_height_mm=preset.default_label_character_height_mm,
                relief_depth_mm=preset.default_label_relief_depth_mm,
                stroke_width_mm=preset.default_label_stroke_width_mm,
            )
        except (_CORE_ERROR_CLS, ValueError, TypeError):
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_DEFAULT_EMBOSSED_LABEL") from None
        label_source = "preset_nominal"

    sleeve_sources = md.get("sleeve_sources")
    trim_mm = max(preset.min_axial_end_trim_mm, preset.axial_end_trim_voxels * spacing_mm)
    bom_entries: List[GuideSleeveBomEntry] = []
    catalog_ref_sources: List[str] = []
    stepped_seat_unsupported_flags: List[bool] = []
    skip_bore_indices_list: List[int] = []

    for idx in range(n_sleeves_gp):
        s_md = sleeves_md[idx]
        if type(s_md) is not dict:
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_SLEEVE_METADATA")
        slv_dict = s_md.get("sleeve")
        if type(slv_dict) is not dict:
            raise GuideExportPackageStepError("guide_export_package_qc: MISSING_SLEEVE_GEOMETRY")

        inner_d = _coerce_adapter_scalar(slv_dict.get("inner_diameter_mm"), allow_zero=False)
        outer_d = _coerce_adapter_scalar(slv_dict.get("outer_diameter_mm"), allow_zero=False)
        height_mm = _coerce_adapter_scalar(slv_dict.get("height_mm"), allow_zero=False)
        if outer_d <= inner_d:
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_SLEEVE_DIAMETERS")

        axis_arr = _coerce_adapter_vec3(s_md.get("axis_lps"))
        axis_norm = float(_np.linalg.norm(axis_arr))
        if not _math_isfinite(axis_norm) or abs(axis_norm - 1.0) > _AXIS_UNIT_TOL:
            raise GuideExportPackageStepError("guide_export_package_qc: NON_UNIT_SLEEVE_AXIS")
        axis_u = axis_arr / axis_norm
        u_cor = -axis_u  # apical -> coronal (opposite to platform -> apex axis_lps)

        bottom_arr = _coerce_adapter_vec3(s_md.get("bottom_center_lps"))

        seat_info = _cross_check_export_seat(seats_guide[idx], seats_gp[idx])
        is_stepped_unsupported = False
        if seat_info is not None:
            seat_d, chan_d, opening, shoulder = seat_info
            if shoulder > height_mm:
                raise GuideExportPackageStepError("guide_export_package_qc: SHOULDER_OUTSIDE_SLEEVE_HEIGHT")
            if opening == "coronal":
                z0 = shoulder + trim_mm
                z1 = height_mm - trim_mm
            else:
                z0 = trim_mm
                z1 = shoulder - trim_mm
            expected_bore_r = 0.5 * seat_d
            # Frozen V2-156 runs an extended through-cylinder clearance check at
            # radius min(r_min, exp_r - max_bore_radius_error_mm) beyond the slab.
            # When the narrower stepped drill channel intrudes inside that envelope,
            # V2-156 cannot model the stepped bore.
            if 0.5 * chan_d < expected_bore_r - thresholds.max_bore_radius_error_mm:
                is_stepped_unsupported = True
                if _stepped_channel_confirmed_obstructed(
                    vertices,
                    faces,
                    bottom_arr=bottom_arr,
                    u_cor=u_cor,
                    height_mm=height_mm,
                    shoulder_mm=shoulder,
                    opening_side=opening,
                    z0=z0,
                    z1=z1,
                    expected_bore_r=expected_bore_r,
                    max_bore_err_thr=thresholds.max_bore_radius_error_mm,
                ):
                    skip_bore_indices_list.append(idx)
        else:
            z0 = trim_mm
            z1 = height_mm - trim_mm
            try:
                expected_bore_r = 0.5 * float(_BORE_DIAMETER_MM(inner_d, bore_gap_mm))
            except Exception:
                raise GuideExportPackageStepError("guide_export_package_qc: INVALID_PLAIN_BORE_DIAMETER") from None
        stepped_seat_unsupported_flags.append(is_stepped_unsupported)

        slab_h = z1 - z0
        if (
            not _math_isfinite(z0)
            or not _math_isfinite(z1)
            or not _math_isfinite(slab_h)
            or not _math_isfinite(expected_bore_r)
            or z0 < 0.0
            or z1 > height_mm
            or slab_h < preset.min_eval_slab_height_mm
            or expected_bore_r <= 0.0
            or expected_bore_r >= 0.5 * outer_d
        ):
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_SLEEVE_EVAL_SLAB")

        entry_arr = bottom_arr + z1 * u_cor
        exit_arr = bottom_arr + z0 * u_cor
        entry_lps = (
            _clean_adapter_zero(float(entry_arr[0])),
            _clean_adapter_zero(float(entry_arr[1])),
            _clean_adapter_zero(float(entry_arr[2])),
        )
        exit_lps = (
            _clean_adapter_zero(float(exit_arr[0])),
            _clean_adapter_zero(float(exit_arr[1])),
            _clean_adapter_zero(float(exit_arr[2])),
        )
        cref, cref_source = _resolve_sleeve_catalog_ref(
            idx,
            caller_refs=caller_refs,
            sleeve_sources=sleeve_sources,
            n_sleeves=n_sleeves_gp,
        )
        catalog_ref_sources.append(cref_source)

        try:
            bom_entries.append(
                _BOM_ENTRY_CLS(
                    site_id=f"SLV-{idx + 1}",
                    catalog_ref=cref,
                    entry_lps=entry_lps,
                    exit_lps=exit_lps,
                    expected_bore_radius_mm=_clean_adapter_zero(float(expected_bore_r)),
                    sleeve_height_mm=_clean_adapter_zero(float(slab_h)),
                )
            )
        except (_CORE_ERROR_CLS, ValueError, TypeError):
            raise GuideExportPackageStepError("guide_export_package_qc: INVALID_BOM_ENTRY") from None

    skip_bore_indices = frozenset(skip_bore_indices_list)
    try:
        if skip_bore_indices:
            # Stepped-seat sleeves whose narrower drill channel is incompatible with V2-156's
            # single-cylinder model already mandate fail-closed UNKNOWN (+ STEPPED_SEAT_ENGINE_UNSUPPORTED)
            # and record an obstructed raw SleeveBoreMatchResult; skip only those single-cylinder
            # bore sweeps while still running full topology, self-intersection, float32, volume,
            # extent, embossed-label, and all non-stepped sleeve checks.
            qc = _EVAL_EXPORT_PKG_QC_IMPL(
                vertices,
                faces,
                embossed_label=resolved_label,
                sleeve_bom=tuple(bom_entries),
                thresholds=thresholds,
                case_id=clean_case_tag,
                _skip_bore_indices=skip_bore_indices,
            )
        else:
            qc = _EVAL_EXPORT_PKG_QC(
                vertices,
                faces,
                embossed_label=resolved_label,
                sleeve_bom=tuple(bom_entries),
                thresholds=thresholds,
                case_id=clean_case_tag,
            )
    except (_CORE_ERROR_CLS, ValueError, TypeError):
        raise GuideExportPackageStepError("guide_export_package_qc: EVALUATION_FAILED") from None

    diag = guide_export_package_diagnostics(qc, case_tag=clean_case_tag, review_graph=review_graph)
    has_unspecified_sleeve_ref = any(src == "unspecified_fallback" for src in catalog_ref_sources)
    stepped_flags_tuple = tuple(stepped_seat_unsupported_flags)
    has_stepped_seat_engine_unsupported = any(stepped_flags_tuple)
    other_bore_obstructed = any(
        (not row["bore_open_and_unobstructed"]) and (not is_stepped)
        for row, is_stepped in zip(diag["per_sleeve"], stepped_flags_tuple)
    )
    overall_status, adapter_reasons, effective_failure_reasons = _compute_effective_export_pkg_verdict(
        diag["status"],
        tuple(diag["failure_reasons"]),
        has_stepped_seat_engine_unsupported=has_stepped_seat_engine_unsupported,
        other_bore_obstructed=other_bore_obstructed,
    )
    return {
        "qc": qc,
        "diagnostics": diag,
        "overall_status": overall_status,
        "adapter_reasons": adapter_reasons,
        "effective_failure_reasons": effective_failure_reasons,
        "has_stepped_seat_engine_unsupported": has_stepped_seat_engine_unsupported,
        "stepped_seat_engine_unsupported_sleeves": stepped_flags_tuple,
        "profile": profile_name,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "manifest_sha256": diag["manifest_sha256"],
        "mesh_sha256": diag["mesh_sha256"],
        "printer_calibration_verified": False,
        "embossed_label_source": label_source,
        "embossed_label_carved_in_mesh": False,
        "has_unspecified_sleeve_ref": has_unspecified_sleeve_ref,
        "catalog_ref_sources": tuple(catalog_ref_sources),
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _compute_effective_export_pkg_verdict(
    raw_status: str,
    raw_reasons: Tuple[str, ...],
    *,
    has_stepped_seat_engine_unsupported: bool,
    other_bore_obstructed: bool,
) -> Tuple[str, Tuple[str, ...], Tuple[str, ...]]:
    """Compute effective chairside ``(overall_status, adapter_reasons, effective_failure_reasons)``.

    Preserves raw ``qc`` untouched while preventing misleading ``FAIL`` /
    ``SLEEVE_BORE_MISSING_OR_OBSTRUCTED`` verdicts on stepped-seat guides whose narrower
    drill channel is incompatible with frozen V2-156's single-cylinder clearance model.
    Real non-bore defects (topology, float32, volume, bbox, embossed label, bore radius
    mismatch) or genuinely obstructed non-stepped bores ALWAYS keep ``overall_status == "FAIL"``.
    """
    if not has_stepped_seat_engine_unsupported:
        return raw_status, (), raw_reasons

    adapter_reasons: Tuple[str, ...] = (_ADAPTER_REASON_STEPPED_SEAT,)
    if raw_status == "FAIL":
        if other_bore_obstructed:
            return "FAIL", adapter_reasons, raw_reasons + adapter_reasons
        non_bore_reasons = tuple(r for r in raw_reasons if r != "SLEEVE_BORE_MISSING_OR_OBSTRUCTED")
        if not non_bore_reasons:
            return "UNKNOWN", adapter_reasons, adapter_reasons
        return "FAIL", adapter_reasons, non_bore_reasons + adapter_reasons
    return "UNKNOWN", adapter_reasons, adapter_reasons


def format_guide_export_package_qc_status(
    bundle: Optional[_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format a 3-line Vietnamese chairside status for Step 7 export-package & BOM QC.

    - Zero forward slashes and zero hex digests in prose (``manifest_sha256`` stays only in bundle dict).
    - Discloses unverified printer calibration, un-carved nominal embossed tag, any
      ``UNSPECIFIED-SLEEVE`` fallback, and stepped-seat V2-156 single-cylinder limitation.
    - Re-verifies consistency between raw diagnostics and effective adapter verdict; fails
      closed to a static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` line on any error or tampering.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _Mapping):
        return _UNKNOWN_EXPORT_PKG_STATUS

    diag = bundle.get("diagnostics")
    profile = bundle.get("profile")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    printer_cal = bundle.get("printer_calibration_verified")
    label_carved = bundle.get("embossed_label_carved_in_mesh")
    has_unspec = bundle.get("has_unspecified_sleeve_ref")
    has_stepped = bundle.get("has_stepped_seat_engine_unsupported")
    stepped_flags = bundle.get("stepped_seat_engine_unsupported_sleeves")
    overall_status = bundle.get("overall_status")
    adapter_reasons = bundle.get("adapter_reasons")
    effective_reasons = bundle.get("effective_failure_reasons")

    if (
        type(diag) is not dict
        or type(profile) is not str
        or profile not in _PRESET_PROFILES_KEYS
        or type(preset_source) is not str
        or preset_source not in _ALLOWED_PRESET_SOURCES
        or printer_cal is not False
        or type(label_carved) is not bool
        or type(has_unspec) is not bool
        or type(has_stepped) is not bool
        or type(stepped_flags) is not tuple
        or any(type(f) is not bool for f in stepped_flags)
        or type(overall_status) is not str
        or overall_status not in _ALLOWED_EFFECTIVE_STATUSES
        or type(adapter_reasons) is not tuple
        or any(type(r) is not str or r not in _ALLOWED_ADAPTER_REASONS for r in adapter_reasons)
        or type(effective_reasons) is not tuple
        or any(type(r) is not str or r not in _ALLOWED_EFFECTIVE_REASONS for r in effective_reasons)
    ):
        return _UNKNOWN_EXPORT_PKG_STATUS

    try:
        _validate_preset_disclaimer(disclaimer_vi)
    except GuideExportPackageStepError:
        return _UNKNOWN_EXPORT_PKG_STATUS

    raw_status = diag.get("status")
    if type(raw_status) is not str or raw_status not in ("PASS", "FAIL"):
        return _UNKNOWN_EXPORT_PKG_STATUS

    raw_reasons = diag.get("failure_reasons")
    if not isinstance(raw_reasons, (list, tuple)) or any(
        type(r) is not str or r not in _ALLOWED_REASONS for r in raw_reasons
    ):
        return _UNKNOWN_EXPORT_PKG_STATUS

    f32_sec = diag.get("stl_float32")
    metrics = diag.get("metrics")
    per_sleeve = diag.get("per_sleeve")
    if type(f32_sec) is not dict or type(metrics) is not dict or type(per_sleeve) is not list:
        return _UNKNOWN_EXPORT_PKG_STATUS

    f32_safe = f32_sec.get("safe")
    n_bom = metrics.get("n_bom_sleeves")
    n_open = metrics.get("n_open_matched_sleeves")
    max_err = metrics.get("max_bore_radius_error_mm")
    if (
        type(f32_safe) is not bool
        or type(n_bom) is not int
        or type(n_open) is not int
        or n_bom < 0
        or n_open < 0
        or n_open > n_bom
        or len(stepped_flags) != n_bom
        or len(per_sleeve) != n_bom
        or any(stepped_flags) is not has_stepped
    ):
        return _UNKNOWN_EXPORT_PKG_STATUS
    if max_err is not None and (type(max_err) is not float or not _math_isfinite(max_err) or max_err < 0.0):
        return _UNKNOWN_EXPORT_PKG_STATUS

    other_bore_obstructed = False
    for row, is_stepped in zip(per_sleeve, stepped_flags):
        if type(row) is not dict:
            return _UNKNOWN_EXPORT_PKG_STATUS
        row_open = row.get("bore_open_and_unobstructed")
        if type(row_open) is not bool:
            return _UNKNOWN_EXPORT_PKG_STATUS
        if (not row_open) and (not is_stepped):
            other_bore_obstructed = True

    exp_overall, exp_adapter_reasons, exp_eff_reasons = _compute_effective_export_pkg_verdict(
        raw_status,
        tuple(raw_reasons),
        has_stepped_seat_engine_unsupported=has_stepped,
        other_bore_obstructed=other_bore_obstructed,
    )
    if (
        overall_status != exp_overall
        or adapter_reasons != exp_adapter_reasons
        or effective_reasons != exp_eff_reasons
    ):
        return _UNKNOWN_EXPORT_PKG_STATUS

    badge = "XEM TRƯỚC NHÁP" if profile == "preview" else "BẢN XUẤT"
    line1 = (
        f"QC gói xuất STL máng và danh mục ống dẫn (BOM) [{badge}]: {overall_status} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )
    f32_txt = "ĐẠT" if f32_safe else "KHÔNG ĐẠT"
    reasons_suffix = f" · Lý do: {', '.join(effective_reasons)}" if effective_reasons else ""
    if has_stepped and not other_bore_obstructed:
        line2 = (
            f"Lượng tử hóa STL float32: {f32_txt} · "
            f"Lỗ ống dẫn BOM: chưa đánh giá được trên lỗ bậc thang ({n_bom} ống){reasons_suffix}"
        )
    else:
        err_txt = "—" if max_err is None else f"{max_err:.3f} mm"
        line2 = (
            f"Lượng tử hóa STL float32: {f32_txt} · Lỗ ống dẫn BOM: khớp {n_open} trên {n_bom} ống · "
            f"Sai số bán kính lỗ tối đa: {err_txt}{reasons_suffix}"
        )

    notes: List[str] = [
        "CHƯA hiệu chuẩn máy in và độ co nhựa in 3D (printer_calibration_verified=False)"
    ]
    if not label_carved:
        notes.append("nhãn khắc nổi là thông số danh định chưa khắc hình học lên lưới")
    if has_unspec:
        notes.append("mã danh mục ống dẫn chưa được khai báo (UNSPECIFIED-SLEEVE)")
    if has_stepped:
        notes.append(
            "máng hốc bậc thang: engine V2-156 chỉ mô hình lỗ trụ đơn nên không đánh giá lỗ bậc thang "
            "(dùng QC khít ống dẫn V2-107)"
        )
    line3 = f"Cảnh báo chưa kiểm chứng: {'; '.join(notes)} — cần bác sĩ xác nhận."

    for line in (line1, line2, line3):
        try:
            _validate_clean_identifier(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _PHI_F06_GUARD_ERROR:
            return _UNKNOWN_EXPORT_PKG_STATUS
    return "\n".join((line1, line2, line3))


__all__.extend(
    [
        "DEFAULT_GUIDE_EXPORT_PACKAGE_QC_PRESET",
        "GuideExportPackageQCPreset",
        "load_guide_export_package_qc_preset",
        "evaluate_guide_result_export_package_qc",
        "format_guide_export_package_qc_status",
    ]
)
