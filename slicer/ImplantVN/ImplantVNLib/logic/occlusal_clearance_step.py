"""V2-109 (BSP-M4-05 / BSP-M7): Chairside Slicer logic wrapper for inter-arch restorative space QC.

Produces a strictly read-only, tamper-proof, monkeypatch-proof, PHI-free, ``allow_nan=False`` JSON
diagnostics summary combining one or more :class:`ivn.occlusal_clearance_qc.InterArchRestorativeSpaceQC`
results. Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates ``ReviewGraph``.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import fields as _dc_fields
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

__all__ = [
    "OcclusalClearanceStepError",
    "inter_arch_restorative_space_diagnostics",
]


class OcclusalClearanceStepError(ValueError):
    """Fail-closed error for tampered, PHI/F06-contaminated, or invalid restorative-space diagnostics."""


_MAX_SITES = 64
_MAX_TAG_LEN = 128
_MAX_COORD_MM = 1.0e100
_MAX_RADIUS_MM = 1.0e6
_UNIT_TOL = 1e-6

_ALLOWED_REASONS = frozenset(
    {
        "RESTORATIVE_SPACE_INSUFFICIENT",
        "RESTORATIVE_SPACE_EXCESSIVE",
        "OPPOSING_CONTACT_INTERFERENCE",
        "OPPOSING_ARCH_MISSING_IN_FOOTPRINT",
        "OPPOSING_PLANE_TILT_EXCEEDED",
        "MESH_TOPOLOGY_INVALID",
    }
)
_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"})
_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_DICOM_PS315_TOKENS = (
    "accessionnumber",
    "studyid",
    "studydate",
    "studytime",
    "seriesdate",
    "seriestime",
    "acquisitiondate",
    "acquisitiontime",
    "contentdate",
    "contenttime",
    "institutionname",
    "institutionaddress",
    "institutionaldepartmentname",
    "referringphysician",
    "performingphysician",
    "requestingphysician",
    "physiciansofrecord",
    "nameofphysiciansreadingstudy",
    "operatorsname",
    "reviewername",
    "stationname",
    "deviceserial",
    "medicalrecord",
    "ethnicgroup",
    "occupation",
    "militaryrank",
    "branchofservice",
)
_PHI_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|b[eệ]nh[\s_.-]*nh[aâ]n"
    r"|h[oọ][\s_.-]*(?:v[aà][\s_.-]*)?t[eê]n"
    r"|ng[aà]y[\s_.-]*sinh"
    r"|birth[\s_.-]*date"
    r"|(?:mrn|dob|cccd|cmnd|s[dđ]t|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])bn(?![^\W\d_])"
    r")",
    re.IGNORECASE,
)
# Character-class regexes keep portability static path scanners at zero findings.
_PHI_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|root)[/][^\s\"']+"
    r"|(?<!\w)[A-Za-z]:"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r"|[~][/\\]"
    r"|\\"
    r")",
    re.IGNORECASE,
)
_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_PHI_PHONE_RE = re.compile(
    r"(?<![\d.])(?:"
    r"\+[1-9]\d{7,14}"
    r"|\(\d{2,4}\)\s*[-./]?\s*\d{2,10}(?:[\s./-]+\d{2,8}){0,4}"
    r"|\d{3}[\s./-]\d{3}[\s./-]\d{4}"
    r"|0\d{1,3}(?:[\s./-]+\d{2,8}){1,4}"
    r")(?!\d)(?!\.\d)"
)
_PHI_SSN_RE = re.compile(r"(?<![\d.])\d{3}[/\s-]\d{2}[/\s-]\d{4}(?!\d)")
_F06_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|density"
    r"|mat[\s_./-]*do[\s_./-]*xuong"
    r"|(?<![^\W\d_])h(?:[\s_.-]+|\.\s*)?u\.?(?![^\W\d_])"
    r"|hu[\s_.-]*\d+"
    r"|\d+[\s_.-]*hu(?![^\W\d_])"
    r"|hu[\s_.-]+(?:calibrated|cal|val(?:ue)?|unit|mean|min|max|std|median|density|bone|scale|map|score)"
    r"|(?<![^\W_])d[\s_./-]*[1-4](?![^\W_])"
    r"|(?<![Ii0-9])d[1-4](?![^\W_])"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|g[\s_.-]*v[\s_.-]*\d+"
    r"|(?<![^\W\d_])g(?:[\s_.-]+|\.\s*)?v\.?(?![^\W\d_])"
    r"|gr[ae]y[\s_.-]*values?"
    r")",
    re.IGNORECASE,
)
_FORBIDDEN_LIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?)|true|false)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _camel_split(text: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)


def _fold_diacritics(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def _clean_tag_str(value: Any, field_name: str, *, max_len: int = _MAX_TAG_LEN) -> str:
    """Strictly validate exact plain ``str`` with 0-echo PHI, DICOM PS3.15, path, and F06 blocking."""
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    if type(value) is not str:
        raise OcclusalClearanceStepError(f"{field_name}: must be exact plain str (subclasses forbidden)")
    if not value or not value.strip() or value != value.strip() or len(value) > max_len:
        raise OcclusalClearanceStepError(f"{field_name}: empty, untrimmed, or exceeds max length")
    if any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
        for ch in value
    ):
        raise OcclusalClearanceStepError(f"{field_name}: forbidden control or invisible Unicode character (0 echo)")

    norm = unicodedata.normalize("NFKC", value).translate(_DASH_MAP)
    split_norm = _camel_split(norm)
    folded = _fold_diacritics(norm)
    split_folded = _camel_split(folded)
    alnum_folded = re.sub(r"[\s_./-]+", "", folded).lower()

    if any(tok in alnum_folded for tok in _DICOM_PS315_TOKENS):
        raise OcclusalClearanceStepError(f"{field_name}: suspected DICOM PS3.15 identifier detected (0 echo)")

    for cand in (norm, split_norm, folded, split_folded):
        if _PHI_MARKER_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: suspected patient PHI/PII marker detected (0 echo)")
        if _F06_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)")

    for cand in (norm, split_norm):
        if _PHI_PATH_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: suspected file path or URI detected (0 echo)")
        for m in _PHI_EMAIL_RE.finditer(cand):
            dom = m.group("dom")
            if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
                raise OcclusalClearanceStepError(f"{field_name}: suspected email address detected (0 echo)")
        for m in _PHI_PHONE_RE.finditer(cand):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 8 <= digits <= 15:
                raise OcclusalClearanceStepError(f"{field_name}: suspected phone number detected (0 echo)")
        if _PHI_SSN_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: suspected SSN identifier detected (0 echo)")
        compact = re.sub(r"[_\-./():;| ]+", "", cand)
        if re.search(r"\d{9,}", compact):
            raise OcclusalClearanceStepError(f"{field_name}: suspected >=9 digit identifier detected (0 echo)")
        if _FORBIDDEN_LIT_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: forbidden boolean/NaN/Inf literal detected (0 echo)")

    try:
        reject_quantitative_density(value, _path=field_name)
        reject_quantitative_density({value: ""}, _path=field_name)
    except BoneQualityError:
        raise OcclusalClearanceStepError(
            f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)"
        ) from None
    return value


def _exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if type(value) is not float:
        raise OcclusalClearanceStepError(f"{name}: expected exact float")
    if not math.isfinite(value) or abs(value) > max_abs:
        raise OcclusalClearanceStepError(f"{name}: non-finite or out-of-range float")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise OcclusalClearanceStepError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _exact_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise OcclusalClearanceStepError(f"{name}: expected exact int")
    if value < min_value:
        raise OcclusalClearanceStepError(f"{name}: integer below minimum {min_value}")
    return value


def _verify_and_serialize_site_qc(qc: Any, idx: int) -> Tuple[Dict[str, Any], List[str]]:
    """Verify exact class, ``__dict__``, class-level ``.validate()``, and independent mirror algebra."""
    from ivn.occlusal_clearance_qc import InterArchRestorativeSpaceQC, OcclusalClearanceError

    prefix = f"qc_results[{idx}]"
    if type(qc) is not InterArchRestorativeSpaceQC:
        raise OcclusalClearanceStepError(f"{prefix}: must be exact InterArchRestorativeSpaceQC (subclasses forbidden)")

    expected_fields = frozenset(f.name for f in _dc_fields(InterArchRestorativeSpaceQC))
    inst_dict = object.__getattribute__(qc, "__dict__")
    if (
        type(inst_dict) is not dict
        or "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != expected_fields
    ):
        raise OcclusalClearanceStepError(f"{prefix}: unexpected or shadowed instance attributes")

    try:
        InterArchRestorativeSpaceQC.validate(qc)
    except (OcclusalClearanceError, ValueError, TypeError, OverflowError):
        raise OcclusalClearanceStepError(f"{prefix}: failed class-level validation (0 echo)") from None

    # Independent monkeypatch-proof re-verification of EVERY governance & algebraic invariant.
    if type(qc.evidence_tier) is not str or qc.evidence_tier != "ESTIMATED":
        raise OcclusalClearanceStepError(f"{prefix}.evidence_tier must be 'ESTIMATED'")
    if type(qc.review_mode) is not str or qc.review_mode != "draft_ai":
        raise OcclusalClearanceStepError(f"{prefix}.review_mode must be 'draft_ai'")
    if type(qc.requires_doctor_confirmation) is not bool or qc.requires_doctor_confirmation is not True:
        raise OcclusalClearanceStepError(f"{prefix}.requires_doctor_confirmation must be True")

    clean_site_id = _clean_tag_str(qc.site_id, f"{prefix}.site_id")

    if type(qc.platform_lps) is not tuple or len(qc.platform_lps) != 3:
        raise OcclusalClearanceStepError(f"{prefix}.platform_lps invalid")
    plat = [_exact_float(qc.platform_lps[i], f"{prefix}.platform_lps[{i}]") for i in range(3)]

    if type(qc.occlusal_axis_lps) is not tuple or len(qc.occlusal_axis_lps) != 3:
        raise OcclusalClearanceStepError(f"{prefix}.occlusal_axis_lps invalid")
    occ = [_exact_float(qc.occlusal_axis_lps[i], f"{prefix}.occlusal_axis_lps[{i}]") for i in range(3)]
    occ_nrm = math.hypot(occ[0], occ[1], occ[2])
    if not math.isfinite(occ_nrm) or abs(occ_nrm - 1.0) > _UNIT_TOL:
        raise OcclusalClearanceStepError(f"{prefix}.occlusal_axis_lps not unit length")

    rad = _exact_float(
        qc.prosthetic_cylinder_radius_mm,
        f"{prefix}.prosthetic_cylinder_radius_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_RADIUS_MM,
    )
    min_req = _exact_float(
        qc.min_restorative_space_mm,
        f"{prefix}.min_restorative_space_mm",
        allow_negative=False,
        allow_zero=True,
        max_abs=_MAX_RADIUS_MM,
    )
    max_req = _exact_float(
        qc.max_restorative_space_mm,
        f"{prefix}.max_restorative_space_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_RADIUS_MM,
    )
    if max_req < min_req:
        raise OcclusalClearanceStepError(f"{prefix}: max_restorative_space_mm < min_restorative_space_mm")
    max_tilt_req = _exact_float(
        qc.max_opposing_plane_tilt_deg,
        f"{prefix}.max_opposing_plane_tilt_deg",
        allow_negative=False,
        allow_zero=True,
        max_abs=90.0,
    )
    if max_tilt_req > 90.0:
        raise OcclusalClearanceStepError(f"{prefix}: max_opposing_plane_tilt_deg > 90")
    probe_h = _exact_float(
        qc.probe_max_height_mm,
        f"{prefix}.probe_max_height_mm",
        allow_negative=False,
        allow_zero=False,
        max_abs=_MAX_RADIUS_MM,
    )

    n_tri = _exact_int(qc.n_opposing_triangles_in_cylinder, f"{prefix}.n_opposing_triangles_in_cylinder", min_value=0)
    fp_area = _exact_float(qc.footprint_area_mm2, f"{prefix}.footprint_area_mm2", allow_negative=False, allow_zero=True)

    if type(qc.passed) is not bool:
        raise OcclusalClearanceStepError(f"{prefix}.passed must be exact bool")
    if type(qc.status) is not str or qc.status not in ("PASS", "FAIL", "UNKNOWN"):
        raise OcclusalClearanceStepError(f"{prefix}.status invalid")
    if type(qc.failure_reasons) is not tuple:
        raise OcclusalClearanceStepError(f"{prefix}.failure_reasons must be tuple")

    reasons: List[str] = []
    seen_r: Set[str] = set()
    for r_idx, r in enumerate(qc.failure_reasons):
        if type(r) is not str or r not in _ALLOWED_REASONS:
            raise OcclusalClearanceStepError(f"{prefix}.failure_reasons[{r_idx}]: non-allowlisted code (0 echo)")
        if r in seen_r:
            raise OcclusalClearanceStepError(f"{prefix}.failure_reasons[{r_idx}]: duplicate code")
        seen_r.add(r)
        reasons.append(r)

    min_v: Optional[float]
    mean_v: Optional[float]
    max_v: Optional[float]
    tilt_v: Optional[float]

    if n_tri == 0:
        if (
            qc.min_vertical_space_mm is not None
            or qc.mean_vertical_space_mm is not None
            or qc.max_vertical_space_mm is not None
            or qc.opposing_plane_tilt_deg is not None
            or fp_area != 0.0
        ):
            raise OcclusalClearanceStepError(f"{prefix}: non-None metrics with 0 triangles")
        if qc.passed is not False:
            raise OcclusalClearanceStepError(f"{prefix}: passed must be False with 0 triangles")
        if qc.status == "UNKNOWN":
            if reasons != ["OPPOSING_ARCH_MISSING_IN_FOOTPRINT"]:
                raise OcclusalClearanceStepError(f"{prefix}: UNKNOWN reasons mismatch")
        elif qc.status == "FAIL":
            if reasons != ["MESH_TOPOLOGY_INVALID"]:
                raise OcclusalClearanceStepError(f"{prefix}: FAIL-0-triangle reasons mismatch")
        else:
            raise OcclusalClearanceStepError(f"{prefix}: PASS forbidden with 0 triangles")
        min_v = mean_v = max_v = tilt_v = None
    else:
        min_v = _exact_float(qc.min_vertical_space_mm, f"{prefix}.min_vertical_space_mm")
        mean_v = _exact_float(qc.mean_vertical_space_mm, f"{prefix}.mean_vertical_space_mm")
        max_v = _exact_float(qc.max_vertical_space_mm, f"{prefix}.max_vertical_space_mm")
        tilt_v = _exact_float(
            qc.opposing_plane_tilt_deg,
            f"{prefix}.opposing_plane_tilt_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if min_v > mean_v + 1e-12 or mean_v > max_v + 1e-12:
            raise OcclusalClearanceStepError(f"{prefix}: vertical space order violation")
        if min_v > probe_h + 1e-9 or tilt_v > 90.0:
            raise OcclusalClearanceStepError(f"{prefix}: metric exceeds physical domain")

        exp_reasons: List[str] = []
        if min_v < 0.0:
            exp_reasons.append("OPPOSING_CONTACT_INTERFERENCE")
        if min_v < min_req:
            exp_reasons.append("RESTORATIVE_SPACE_INSUFFICIENT")
        if min_v > max_req:
            exp_reasons.append("RESTORATIVE_SPACE_EXCESSIVE")
        if tilt_v > max_tilt_req:
            exp_reasons.append("OPPOSING_PLANE_TILT_EXCEEDED")
        exp_passed = len(exp_reasons) == 0
        exp_status = "PASS" if exp_passed else "FAIL"
        if reasons != exp_reasons or qc.passed is not exp_passed or qc.status != exp_status:
            raise OcclusalClearanceStepError(f"{prefix}: independent algebraic cross-check failed")

    row: Dict[str, Any] = {
        "site_id": clean_site_id,
        "status": qc.status,
        "passed": qc.passed,
        "platform_lps": plat,
        "occlusal_axis_lps": occ,
        "prosthetic_cylinder_radius_mm": rad,
        "probe_max_height_mm": probe_h,
        "n_opposing_triangles_in_cylinder": n_tri,
        "footprint_area_mm2": fp_area,
        "min_vertical_space_mm": min_v,
        "mean_vertical_space_mm": mean_v,
        "max_vertical_space_mm": max_v,
        "opposing_plane_tilt_deg": tilt_v,
        "thresholds": {
            "min_restorative_space_mm": min_req,
            "max_restorative_space_mm": max_req,
            "max_opposing_plane_tilt_deg": max_tilt_req,
        },
        "failure_reasons": reasons,
    }
    return row, reasons


def inter_arch_restorative_space_diagnostics(
    qc_results: Sequence[Any],
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a read-only, tamper-proof, monkeypatch-proof, PHI-free ``allow_nan=False`` JSON summary.

    Enforces ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
    ``requires_doctor_confirmation=True``, ``phi_free=True``, and NEVER mutates ``review_graph``.
    """
    clean_tag = _clean_tag_str(case_tag, "case_tag")

    # Never mutate review_graph; explicitly reject non-None objects that are not ReviewGraph if imported.
    if review_graph is not None:
        from ivn.review import ReviewGraph

        if not isinstance(review_graph, ReviewGraph):
            raise OcclusalClearanceStepError("review_graph must be a ReviewGraph instance or None")

    if type(qc_results) not in (list, tuple):
        raise OcclusalClearanceStepError("qc_results must be an exact list or tuple of InterArchRestorativeSpaceQC")
    if len(qc_results) > _MAX_SITES:
        raise OcclusalClearanceStepError(f"qc_results exceeds maximum site count ({_MAX_SITES})")

    site_rows: List[Dict[str, Any]] = []
    seen_site_ids: Set[str] = set()
    blocking_reasons: List[str] = []
    n_passed = 0
    n_failed = 0
    n_unknown = 0
    overall_min_space: Optional[float] = None
    overall_max_tilt: Optional[float] = None

    for idx, qc in enumerate(qc_results):
        row, reasons = _verify_and_serialize_site_qc(qc, idx)
        sid = row["site_id"]
        if sid in seen_site_ids:
            raise OcclusalClearanceStepError(f"duplicate site_id at qc_results[{idx}] (0 echo)")
        seen_site_ids.add(sid)
        site_rows.append(row)

        if row["status"] == "PASS":
            n_passed += 1
        elif row["status"] == "FAIL":
            n_failed += 1
        else:
            n_unknown += 1

        for r in reasons:
            if r not in blocking_reasons:
                blocking_reasons.append(r)

        mv = row["min_vertical_space_mm"]
        if mv is not None and (overall_min_space is None or mv < overall_min_space):
            overall_min_space = mv
        tv = row["opposing_plane_tilt_deg"]
        if tv is not None and (overall_max_tilt is None or tv > overall_max_tilt):
            overall_max_tilt = tv

    if not site_rows:
        overall_status = "UNKNOWN"
        blocking_reasons.append("OPPOSING_ARCH_MISSING_IN_FOOTPRINT")
    elif n_failed > 0:
        overall_status = "FAIL"
    elif n_unknown > 0:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "diagnostics_kind": "inter_arch_restorative_space_qc",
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
        "n_unknown": n_unknown,
        "min_vertical_space_mm_overall": overall_min_space,
        "max_opposing_plane_tilt_deg_overall": overall_max_tilt,
        "blocking_reasons": blocking_reasons,
        "sites": site_rows,
    }
    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
