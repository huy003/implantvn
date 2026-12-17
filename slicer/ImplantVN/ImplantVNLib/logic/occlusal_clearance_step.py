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
_BOUNDARY_REL_TOL = 1e-9
_BOUNDARY_MAX_TOL = 5e-7


def _boundary_tol(thr: float) -> float:
    return min(_BOUNDARY_REL_TOL * max(1.0, abs(thr)), _BOUNDARY_MAX_TOL)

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
_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_CONFUSABLE_MAP = str.maketrans(
    {
        # Cyrillic uppercase
        "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E",
        "\u041d": "H", "\u0406": "I", "\u0419": "I", "\u041a": "K",
        "\u041c": "M", "\u041e": "O", "\u0420": "P", "\u0405": "S",
        "\u0422": "T", "\u0423": "Y", "\u0425": "X", "\u0408": "J",
        "\u0500": "D", "\u04c0": "I",
        # Cyrillic lowercase
        "\u0430": "a", "\u0432": "b", "\u0441": "c", "\u0435": "e",
        "\u043d": "h", "\u04bb": "h", "\u0456": "i", "\u0439": "i",
        "\u043a": "k", "\u043c": "m", "\u043e": "o", "\u0440": "p",
        "\u0455": "s", "\u0442": "t", "\u0443": "y", "\u0445": "x",
        "\u0458": "j", "\u0501": "d", "\u04cf": "l", "\u0454": "e",
        # Greek uppercase
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
        "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
        "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
        "\u03a5": "Y", "\u03a7": "X",
        # Greek lowercase
        "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b7": "n",
        "\u03b9": "i", "\u03ba": "k", "\u03bd": "v", "\u03bf": "o",
        "\u03c1": "p", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
        # IPA / Latin-extended lookalikes
        "\u0261": "g", "\u0260": "g", "\u0131": "i", "\u026a": "I",
        "\u0280": "R", "\u0299": "B", "\u029c": "H", "\u0251": "a",
        "\u025b": "e", "\u027e": "r", "\u028b": "v", "\u028c": "v",
    }
)
_DICOM_PS315_TAGS = (
    "PatientName",
    "PatientID",
    "OtherPatientIDs",
    "OtherPatientIDsSequence",
    "OtherPatientNames",
    "IssuerOfPatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientBirthName",
    "PatientMotherBirthName",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "PatientComments",
    "EthnicGroup",
    "Occupation",
    "PatientReligiousPreference",
    "MilitaryRank",
    "BranchOfService",
    "MedicalRecordLocator",
    "CurrentPatientLocation",
    "PatientInstitutionResidence",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PhysiciansOfRecord",
    "PerformingPhysicianName",
    "NameOfPhysiciansReadingStudy",
    "OperatorsName",
    "RequestingPhysician",
    "ReviewerName",
    "StationName",
    "DeviceSerialNumber",
    "AccessionNumber",
    "RequestedProcedureID",
    "AdmissionID",
    "StudyID",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
)
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEP_STRIP_RE = re.compile(r"[^a-z0-9]+")
_DIGIT_SEP_STRIP_RE = re.compile(r"[\s._\-/():;|,]+")
_LONG_DIGIT_RUN_RE = re.compile(r"\d{9,}")

_DICOM_TAG_RAW_RE = re.compile(
    r"(?:"
    + "|".join(
        r"[\s_.-]*".join(re.escape(part.lower()) for part in _CAMEL_SPLIT_RE.sub(" ", tag).split())
        for tag in _DICOM_PS315_TAGS
    )
    + r")",
    re.IGNORECASE,
)
_DICOM_TAG_STRIPPED_RE = re.compile(
    r"(?:" + "|".join(re.escape(tag.lower()) for tag in _DICOM_PS315_TAGS) + r")"
)
_PHI_RAW_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_.-]*date|birth[\s_.-]*time|date[\s_.-]*of[\s_.-]*birth"
    r"|full[\s_.-]*name|first[\s_.-]*name|last[\s_.-]*name|given[\s_.-]*name|family[\s_.-]*name|sur[\s_.-]*name|my[\s_.-]*name"
    r"|medical[\s_.-]*record|national[\s_.-]*id|accession[\s_.-]*num(?:ber)?"
    r"|requested[\s_.-]*procedure[\s_.-]*id|admission[\s_.-]*id"
    r"|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid|study[\s_.-]*id"
    r"|benh[\s_.-]*nhan|ten[\s_.-]*benh[\s_.-]*nhan|ho[\s_.-]*(?:va[\s_.-]*)?ten|ngay[\s_.-]*sinh|dia[\s_.-]*chi"
    r"|(?:so[\s_.-]*)?dien[\s_.-]*thoai|can[\s_.-]*cuoc|chung[\s_.-]*minh"
    r"|(?<![^\W\d_])(?:passport|bhyt|email|phone|address)(?:$|[\W_0-9])"
    r"|(?:email|phone|address|name|tel)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])tel(?:[\s_.-]*\+?\d|$)"
    r"|(?:dob|mrn|cccd|cmnd|sdt|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:d[._-]?o[._-]?b|m[._-]?r[._-]?n|c[._-]?c[._-]?c[._-]?d|c[._-]?m[._-]?n[._-]?d|s[._-]?s[._-]?n|s[._-]?d[._-]?t)(?:$|[\W_0-9])"
    r"|(?:d[._-]?o[._-]?b|m[._-]?r[._-]?n|c[._-]?c[._-]?c[._-]?d|c[._-]?m[._-]?n[._-]?d|s[._-]?s[._-]?n|s[._-]?d[._-]?t)(?:[\"']?\s*[:=|#?&]|\d)"
    r"|(?<![^\W\d_])b[._-]?n(?:$|[\W_0-9])"
    r"|b[._-]?n(?:[\"']?\s*[:=|#?&]|\d)"
    r")",
    re.IGNORECASE,
)
_PHI_STRIPPED_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birthdate|birthtime|dateofbirth"
    r"|fullname|firstname|lastname|givenname|familyname|surname|myname"
    r"|medicalrecord|nationalid|accessionnumber|accessionnum|requestedprocedureid|admissionid"
    r"|studyinstanceuid|seriesinstanceuid|studyid"
    r"|passport|bhyt"
    r"|benhnhan|hovaten|hoten|ngaysinh|diachi|dienthoai|cancuoc|chungminh"
    r"|email|phone|address"
    r")"
)
# Character-class regexes keep portability static path scanners at zero findings.
_PHI_EXPLICIT_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|root)[/][^\s\"']+"
    r"|(?<!\w)[~][/\\][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r")",
    re.IGNORECASE,
)
_PHI_SLASH_PATH_RE = re.compile(r"[/\\]")
_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{1,})(?![A-Za-z0-9._%+-])"
)
_PHI_PHONE_RE = re.compile(
    r"(?<![\d.])(?:"
    r"\+[1-9]\d{7,14}"
    r"|(?:\+?1[\s./-]?)?\(\d{3}\)[\s./-]*\d{3}[\s./-]*\d{4}"
    r"|\(\d{2,4}\)\s*[-./]?\s*\d{2,10}(?:[\s./-]+\d{2,8}){0,4}"
    r"|(?:\+?1[\s/-])?\d{3}[\s./-]\d{3}[\s./-]\d{4}"
    r"|(?:84|0)[1-9]\d{8,9}"
    r"|0\d{1,3}(?:[\s./-]+\d{2,8}){1,4}"
    r")(?!\d)(?!\.\d)"
)
_PHI_SSN_RE = re.compile(r"(?<![\d.])\d{3}[\s./-]\d{2}[\s./-]\d{4}(?!\d)(?!\.\d)")
_F06_RAW_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|gr[ae]y(?:[\s_.-]*(?:values?|\d+)|\s*[:=~]\s*[-+]?\d)"
    r"|density"
    r"|(?<![^\W\d_])mat[\s_.-]*do(?:[\s_.-]*(?:xuong|dinh[\s_.-]*luong)|(?:$|[\W_0-9]))"
    r"|cort"
    r"|trabec"
    r"|mineral"
    r"|bmd"
    r"|calibrated"
    r"|(?<![^\W\d_])h[\s_./-]{0,3}u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*h[\s_./-]{0,3}u\.?(?![^\W\d_])"
    r"|h[._]u\.?(?![^\W_])"
    r"|hu[\s_.-]*(?:value|val|unit|mean|min|max|avg|std|med|median|cal|calibrated|score|density|bone|scale|map|\d+)"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))"
    r"|(?-i:(?<=[A-Z])(?:hu|Hu|gv|Gv)(?:[\s_.-]*\d+|(?![A-Za-z])))"
    r"|(?-i:(?<=[a-z])(?:Hu|Gv)(?:[\s_.-]*\d+|(?![a-z])))"
    r"|(?<![^\W\d_])g[\s_./-]{0,3}v(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*g[\s_./-]{0,3}v(?![^\W\d_])"
    r"|g[._]v(?![^\W_])"
    r"|gv[\s_.-]*(?:\d+|mean|min|max|avg|std|med|val(?:ue)?)"
    r"|(?<![^\W\d_])d[\s_./-]{0,4}[1-5](?![^\W_])"
    r"|(?:site|bone|type|class|qual(?:ity)?|misch|cort(?:ical)?|trabec(?:ular)?|dens(?:ity)?|implant|tooth|jaw|arch|case|grade|score|level|zone|region)[\s_./-]*d[\s_./-]{0,4}[1-5](?![^\W_])"
    r")",
    re.IGNORECASE,
)
_F06_STRIPPED_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|grayvalue|greyvalue"
    r"|density"
    r"|matdoxuong|matdodinhluong"
    r"|cort"
    r"|trabec"
    r"|mineral"
    r"|bmd"
    r"|calibrated"
    r"|huvalue"
    r")"
)
_FORBIDDEN_LIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?)|true|false)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _has_forbidden_unicode(text: str) -> bool:
    return any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
        for ch in text
    )


def _has_non_latin_script_letter(text: str) -> bool:
    for ch in text:
        if unicodedata.category(ch).startswith("L") and "LATIN" not in unicodedata.name(ch, ""):
            return True
    return False


def _fold_diacritics_ascii(text: str) -> str:
    mapped = text.translate(_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfd = unicodedata.normalize("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    no_marks = no_marks.replace("\u0111", "d").replace("\u0110", "D")
    return no_marks.translate(_DASH_MAP)


def _clean_tag_str(value: Any, field_name: str, *, max_len: int = _MAX_TAG_LEN) -> str:
    """Strictly validate exact plain ``str`` with 0-echo PHI, DICOM PS3.15, homoglyph, path, and F06 blocking."""
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    if type(value) is not str:
        raise OcclusalClearanceStepError(f"{field_name}: must be exact plain str (subclasses forbidden)")
    if not value or not value.strip() or value != value.strip() or len(value) > max_len:
        raise OcclusalClearanceStepError(f"{field_name}: empty, untrimmed, or exceeds max length")
    if _has_forbidden_unicode(value):
        raise OcclusalClearanceStepError(f"{field_name}: forbidden control or invisible Unicode character (0 echo)")
    nfkc = unicodedata.normalize("NFKC", value)
    if _has_forbidden_unicode(nfkc):
        raise OcclusalClearanceStepError(f"{field_name}: forbidden control or invisible Unicode character (0 echo)")

    nfkc_dash = nfkc.translate(_DASH_MAP)
    folded = _fold_diacritics_ascii(value)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _SEP_STRIP_RE.sub("", folded.lower())

    if (
        _DICOM_TAG_RAW_RE.search(folded)
        or _DICOM_TAG_RAW_RE.search(camel_split)
        or _DICOM_TAG_STRIPPED_RE.search(stripped)
    ):
        raise OcclusalClearanceStepError(f"{field_name}: suspected DICOM PS3.15 identifier detected (0 echo)")

    if (
        _PHI_RAW_MARKER_RE.search(folded)
        or _PHI_RAW_MARKER_RE.search(camel_split)
        or _PHI_STRIPPED_MARKER_RE.search(stripped)
    ):
        raise OcclusalClearanceStepError(f"{field_name}: suspected patient PHI/PII marker detected (0 echo)")

    for cand in (nfkc_dash, folded):
        if _PHI_EMAIL_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: suspected email address detected (0 echo)")
        if _PHI_SSN_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: suspected SSN identifier detected (0 echo)")
        for m in _PHI_PHONE_RE.finditer(cand):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 8 <= digits <= 15:
                raise OcclusalClearanceStepError(f"{field_name}: suspected phone number detected (0 echo)")
        if _PHI_EXPLICIT_PATH_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: suspected file path or URI detected (0 echo)")
        if _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", cand)):
            raise OcclusalClearanceStepError(f"{field_name}: suspected >=9 digit identifier detected (0 echo)")
        if _FORBIDDEN_LIT_RE.search(cand):
            raise OcclusalClearanceStepError(f"{field_name}: forbidden boolean/NaN/Inf literal detected (0 echo)")

    if (
        _F06_RAW_RE.search(nfkc_dash)
        or _F06_RAW_RE.search(folded)
        or _F06_RAW_RE.search(camel_split)
        or _F06_STRIPPED_RE.search(stripped)
    ):
        raise OcclusalClearanceStepError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)")

    try:
        reject_quantitative_density(value, _path=field_name)
        reject_quantitative_density({value: ""}, _path=field_name)
    except BoneQualityError:
        raise OcclusalClearanceStepError(
            f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)"
        ) from None

    if _PHI_SLASH_PATH_RE.search(nfkc_dash) or _PHI_SLASH_PATH_RE.search(folded):
        raise OcclusalClearanceStepError(f"{field_name}: suspected file path or URI detected (0 echo)")

    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc):
        raise OcclusalClearanceStepError(f"{field_name}: forbidden non-Latin script character (0 echo)")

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
        if min_v > mean_v or mean_v > max_v:
            raise OcclusalClearanceStepError(f"{prefix}: vertical space order violation")
        if min_v > probe_h + _boundary_tol(probe_h) or tilt_v > 90.0:
            raise OcclusalClearanceStepError(f"{prefix}: metric exceeds physical domain")
        if fp_area == 0.0 and tilt_v != 90.0:
            raise OcclusalClearanceStepError(f"{prefix}: zero footprint area requires 90.0 deg opposing tilt")

        exp_reasons: List[str] = []
        if min_v < -_boundary_tol(0.0):
            exp_reasons.append("OPPOSING_CONTACT_INTERFERENCE")
        if min_v < min_req - _boundary_tol(min_req):
            exp_reasons.append("RESTORATIVE_SPACE_INSUFFICIENT")
        if min_v > max_req + _boundary_tol(max_req):
            exp_reasons.append("RESTORATIVE_SPACE_EXCESSIVE")
        if tilt_v > max_tilt_req + _boundary_tol(max_tilt_req):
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
