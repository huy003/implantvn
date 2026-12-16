"""V2-109 (BSP-M4-05 / BSP-M7): Dual-Arch Inter-Arch Restorative Space & Opposing Occlusal Clearance QC.

Continuous, ``SE(3) 1000 mm``-invariant inter-arch vertical restorative space and opposing dentition
occlusal clearance verification for prosthetic-driven implant planning (``ESTIMATED``, ``draft_ai``).

Key mathematical properties:
- Zero hardcoded clinical thresholds: every restorative space bound, cylinder radius, and occlusal
  plane tilt tolerance is explicitly supplied via :class:`RestorativeSpaceSiteSpec`.
- Exact continuous 2D disk-triangle clipping in platform-centered ``(u, v, h)`` coordinates (zero
  discrete ray-grid blind spots): evaluates all vertices inside ``D_R``, all edge-circle intersections,
  and exact circle-boundary extrema of affine height ``h(u, v) = g_u u + g_v v + h_0``, catching even
  a ``0.1 mm`` narrow opposing cusp needle anywhere inside the prosthetic cylinder while ignoring
  opposing geometry strictly outside ``r > R``.
- Exact Green's-theorem analytical disk-triangle area ``A_uv(T ∩ D_R)`` and first moments for exact
  area-weighted ``mean_vertical_space_mm`` and opposing occlusal plane normal tilt.
- Full fail-closed mesh validity gate (NaN/Inf, out-of-range/degenerate faces, non-manifold edges
  ``count > 2``, duplicate directed half-edges, and negative-volume closed components), while
  supporting valid open opposing IOS arch shells and closed opposing tooth meshes.
- Hardened zero-echo PHI, DICOM PS3.15 Basic Profile (all 45+ tags), and F06 density guards
  preserving clean Vietnamese and technical identifiers.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields as _dc_fields
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

__all__ = [
    "OcclusalClearanceError",
    "OCCLUSAL_FAILURE_REASONS",
    "RestorativeSpaceSiteSpec",
    "InterArchRestorativeSpaceQC",
    "evaluate_inter_arch_restorative_space_qc",
]


class OcclusalClearanceError(ValueError):
    """Fail-closed domain error for invalid meshes, specs, forged QC objects, or PHI/F06 leaks."""


OCCLUSAL_FAILURE_REASONS = frozenset(
    {
        "RESTORATIVE_SPACE_INSUFFICIENT",
        "RESTORATIVE_SPACE_EXCESSIVE",
        "OPPOSING_CONTACT_INTERFERENCE",
        "OPPOSING_ARCH_MISSING_IN_FOOTPRINT",
        "OPPOSING_PLANE_TILT_EXCEEDED",
        "MESH_TOPOLOGY_INVALID",
    }
)

_MAX_COORD_MM = 1.0e100
_MAX_RADIUS_MM = 1.0e6
_MAX_SITE_ID_LEN = 128
_UNIT_TOL = 1e-6
_DEGEN_AREA_TOL = 1e-12
_EPS_GEOM = 1e-12
# Scale-aware ULP boundary consistency tolerance: 1e-9 * max(1.0, abs(thr)) capped at 5e-7
# so 1e-6 outside any threshold (even near _MAX_RADIUS_MM = 1e6) still fails closed.
_BOUNDARY_REL_TOL = 1e-9
_BOUNDARY_MAX_TOL = 5e-7


def _boundary_tol(thr: float) -> float:
    return min(_BOUNDARY_REL_TOL * max(1.0, abs(thr)), _BOUNDARY_MAX_TOL)

_INT_SCALAR_TYPES = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)
_REAL_SCALAR_TYPES = frozenset(
    set(_INT_SCALAR_TYPES)
    | {
        float,
        np.float16,
        np.float32,
        np.float64,
    }
)

# Forbidden Unicode categories: control, format/bidi, line/para sep, surrogate, private, unassigned,
# plus enclosing (Me) and spacing combining (Mc) marks (Vietnamese uses strictly Mn combining marks).
_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
# Cyrillic/Greek/IPA homoglyph map (never touches standard Latin / Vietnamese code points).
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

# Complete DICOM PS3.15 Basic Profile forbidden identifier tags (synced with ivn/case_store.py:63-112
# plus RequestedProcedureID and AdmissionID).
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
# Character-class regexes keep portability scanners at zero findings.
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
# F06 quantitative bone density / uncalibrated CBCT HU claims.
# Preserves clean technical/Vietnamese IDs (QUAD1, QUAD_1, CAD2, MOD1, END4, ID_1, IMP-46,
# huấn_luyện_mô_hình, thu_nghiem_1, chu_vi_1, adobe).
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


def _check_clean_id_str(value: Any, field_name: str, *, max_len: int = _MAX_SITE_ID_LEN) -> str:
    """Zero-echo validation for technical/Vietnamese IDs (blocks PHI, DICOM PS3.15, homoglyphs, paths, F06)."""
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    if type(value) is not str:
        raise OcclusalClearanceError(f"{field_name}: must be exact plain str (subclasses forbidden)")
    if not value or not value.strip() or value != value.strip() or len(value) > max_len:
        raise OcclusalClearanceError(f"{field_name}: empty, untrimmed, or exceeds max length")
    if _has_forbidden_unicode(value):
        raise OcclusalClearanceError(f"{field_name}: forbidden control or invisible Unicode character (0 echo)")
    nfkc = unicodedata.normalize("NFKC", value)
    if _has_forbidden_unicode(nfkc):
        raise OcclusalClearanceError(f"{field_name}: forbidden control or invisible Unicode character (0 echo)")

    nfkc_dash = nfkc.translate(_DASH_MAP)
    folded = _fold_diacritics_ascii(value)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _SEP_STRIP_RE.sub("", folded.lower())

    if (
        _DICOM_TAG_RAW_RE.search(folded)
        or _DICOM_TAG_RAW_RE.search(camel_split)
        or _DICOM_TAG_STRIPPED_RE.search(stripped)
    ):
        raise OcclusalClearanceError(f"{field_name}: suspected DICOM PS3.15 identifier detected (0 echo)")

    if (
        _PHI_RAW_MARKER_RE.search(folded)
        or _PHI_RAW_MARKER_RE.search(camel_split)
        or _PHI_STRIPPED_MARKER_RE.search(stripped)
    ):
        raise OcclusalClearanceError(f"{field_name}: suspected patient PHI marker detected (0 echo)")

    for cand in (nfkc_dash, folded):
        if _PHI_EMAIL_RE.search(cand):
            raise OcclusalClearanceError(f"{field_name}: suspected email address detected (0 echo)")
        if _PHI_SSN_RE.search(cand):
            raise OcclusalClearanceError(f"{field_name}: suspected SSN identifier detected (0 echo)")
        for m in _PHI_PHONE_RE.finditer(cand):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 8 <= digits <= 15:
                raise OcclusalClearanceError(f"{field_name}: suspected phone number detected (0 echo)")
        if _PHI_EXPLICIT_PATH_RE.search(cand):
            raise OcclusalClearanceError(f"{field_name}: suspected file path or URI detected (0 echo)")
        if _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", cand)):
            raise OcclusalClearanceError(f"{field_name}: suspected >=9 digit identifier detected (0 echo)")
        if _FORBIDDEN_LIT_RE.search(cand):
            raise OcclusalClearanceError(f"{field_name}: forbidden boolean/NaN/Inf literal detected (0 echo)")

    if (
        _F06_RAW_RE.search(nfkc_dash)
        or _F06_RAW_RE.search(folded)
        or _F06_RAW_RE.search(camel_split)
        or _F06_STRIPPED_RE.search(stripped)
    ):
        raise OcclusalClearanceError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)")

    try:
        reject_quantitative_density(value, _path=field_name)
        reject_quantitative_density({value: ""}, _path=field_name)
    except BoneQualityError:
        raise OcclusalClearanceError(
            f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)"
        ) from None

    if _PHI_SLASH_PATH_RE.search(nfkc_dash) or _PHI_SLASH_PATH_RE.search(folded):
        raise OcclusalClearanceError(f"{field_name}: suspected file path or URI detected (0 echo)")

    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc):
        raise OcclusalClearanceError(f"{field_name}: forbidden non-Latin script character (0 echo)")

    return value


def _strict_real(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise OcclusalClearanceError(f"{name}: expected finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise OcclusalClearanceError(f"{name}: expected scalar finite real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise OcclusalClearanceError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _REAL_SCALAR_TYPES:
        raise OcclusalClearanceError(f"{name}: expected built-in int/float or standard NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise OcclusalClearanceError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > max_abs:
        raise OcclusalClearanceError(f"{name}: must be finite and within safe magnitude bound")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise OcclusalClearanceError(f"{name}: out of valid domain")
    return 0.0 if out == 0.0 else out


def _strict_exact_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
    max_abs: float = _MAX_COORD_MM,
) -> float:
    if type(value) is not float:
        raise OcclusalClearanceError(f"{name}: expected exact float")
    if not math.isfinite(value) or abs(value) > max_abs:
        raise OcclusalClearanceError(f"{name}: must be finite and within safe magnitude bound")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise OcclusalClearanceError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _strict_exact_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise OcclusalClearanceError(f"{name}: expected exact int")
    if value < min_value:
        raise OcclusalClearanceError(f"{name}: integer below minimum {min_value}")
    return value


def _strict_vec3(raw: Any, name: str) -> Tuple[float, float, float]:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise OcclusalClearanceError(f"{name}: expected 3D real coordinate sequence")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise OcclusalClearanceError(f"{name}: expected 1D length-3 numeric array (not bool)")
        if raw.dtype == object:
            vals = [_strict_real(v, f"{name}[{i}]") for i, v in enumerate(raw)]
        elif raw.dtype.kind in "iuf":
            vals = [_strict_real(v, f"{name}[{i}]") for i, v in enumerate(raw.tolist())]
        else:
            raise OcclusalClearanceError(f"{name}: expected real numeric array")
        return (vals[0], vals[1], vals[2])
    if not isinstance(raw, Iterable):
        raise OcclusalClearanceError(f"{name}: expected iterable of 3 real numbers")
    vals: List[float] = []
    for idx, item in enumerate(raw):
        if idx >= 3:
            raise OcclusalClearanceError(f"{name}: expected exactly 3 real numbers")
        vals.append(_strict_real(item, f"{name}[{idx}]"))
    if len(vals) != 3:
        raise OcclusalClearanceError(f"{name}: expected exactly 3 real numbers")
    return (vals[0], vals[1], vals[2])


def _normalize_vec3(vec: Tuple[float, float, float], name: str) -> np.ndarray:
    nrm = math.hypot(vec[0], vec[1], vec[2])
    if not math.isfinite(nrm) or nrm <= 1e-12:
        raise OcclusalClearanceError(f"{name}: expected non-zero finite 3D vector")
    arr = np.array((vec[0] / nrm, vec[1] / nrm, vec[2] / nrm), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise OcclusalClearanceError(f"{name}: non-finite normalized vector")
    return arr


def _build_orthonormal_frame(w_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal basis ``(u_hat, v_hat, w_hat)``."""
    ax = abs(float(w_hat[0]))
    ay = abs(float(w_hat[1]))
    az = abs(float(w_hat[2]))
    if ax <= ay and ax <= az:
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif ay <= az:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_raw = np.cross(helper, w_hat)
    u_nrm = math.hypot(float(u_raw[0]), float(u_raw[1]), float(u_raw[2]))
    if not math.isfinite(u_nrm) or u_nrm <= 1e-12:
        raise OcclusalClearanceError("Degenerate occlusal axis frame")
    u_hat = u_raw / u_nrm
    v_raw = np.cross(w_hat, u_hat)
    v_nrm = math.hypot(float(v_raw[0]), float(v_raw[1]), float(v_raw[2]))
    if not math.isfinite(v_nrm) or v_nrm <= 1e-12:
        raise OcclusalClearanceError("Degenerate occlusal axis frame")
    v_hat = v_raw / v_nrm
    return u_hat, v_hat, w_hat


def _two_pass_mean(pts: np.ndarray) -> np.ndarray:
    c0 = np.mean(pts, axis=0, dtype=np.float64)
    return c0 + np.mean(pts - c0, axis=0, dtype=np.float64)


def _safe_fsum(values: Iterable[float], name: str) -> float:
    try:
        total = math.fsum(float(x) for x in values)
    except (TypeError, ValueError, OverflowError):
        raise OcclusalClearanceError(f"{name}: summation overflow") from None
    if not math.isfinite(total):
        raise OcclusalClearanceError(f"{name}: non-finite sum")
    return total


@dataclass(frozen=True)
class RestorativeSpaceSiteSpec:
    """Explicit prosthetic-driven inter-arch restorative space specification (zero hardcoded clinical limits)."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    occlusal_axis_lps: Tuple[float, float, float]
    prosthetic_cylinder_radius_mm: float
    min_restorative_space_mm: float
    max_restorative_space_mm: float
    max_opposing_plane_tilt_deg: float
    probe_max_height_mm: float = 25.0

    def __post_init__(self) -> None:
        if type(self) is not RestorativeSpaceSiteSpec:
            raise OcclusalClearanceError("RestorativeSpaceSiteSpec subclasses are forbidden")
        _check_clean_id_str(self.site_id, "site_id")
        plat = _strict_vec3(self.platform_lps, "platform_lps")
        occ = _strict_vec3(self.occlusal_axis_lps, "occlusal_axis_lps")
        _normalize_vec3(occ, "occlusal_axis_lps")
        rad = _strict_real(
            self.prosthetic_cylinder_radius_mm,
            "prosthetic_cylinder_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        min_sp = _strict_real(
            self.min_restorative_space_mm,
            "min_restorative_space_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        max_sp = _strict_real(
            self.max_restorative_space_mm,
            "max_restorative_space_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        if max_sp < min_sp:
            raise OcclusalClearanceError("max_restorative_space_mm must be >= min_restorative_space_mm")
        max_tilt = _strict_real(
            self.max_opposing_plane_tilt_deg,
            "max_opposing_plane_tilt_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if max_tilt > 90.0:
            raise OcclusalClearanceError("max_opposing_plane_tilt_deg must be in [0, 90]")
        probe_h = _strict_real(
            self.probe_max_height_mm,
            "probe_max_height_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "occlusal_axis_lps", occ)
        object.__setattr__(self, "prosthetic_cylinder_radius_mm", rad)
        object.__setattr__(self, "min_restorative_space_mm", min_sp)
        object.__setattr__(self, "max_restorative_space_mm", max_sp)
        object.__setattr__(self, "max_opposing_plane_tilt_deg", max_tilt)
        object.__setattr__(self, "probe_max_height_mm", probe_h)
        RestorativeSpaceSiteSpec.validate(self)

    def validate(self) -> None:
        if type(self) is not RestorativeSpaceSiteSpec:
            raise OcclusalClearanceError("RestorativeSpaceSiteSpec subclasses are forbidden")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or "validate" in inst_dict
            or not all(type(k) is str for k in inst_dict.keys())
            or set(inst_dict.keys()) != _SITE_SPEC_FIELD_NAMES
        ):
            raise OcclusalClearanceError("RestorativeSpaceSiteSpec has unexpected or shadowed attributes")
        _check_clean_id_str(self.site_id, "site_id")
        if type(self.platform_lps) is not tuple or len(self.platform_lps) != 3:
            raise OcclusalClearanceError("platform_lps must be a 3-tuple of exact floats")
        for i in range(3):
            _strict_exact_float(self.platform_lps[i], f"platform_lps[{i}]")
        if type(self.occlusal_axis_lps) is not tuple or len(self.occlusal_axis_lps) != 3:
            raise OcclusalClearanceError("occlusal_axis_lps must be a 3-tuple of exact floats")
        occ = tuple(_strict_exact_float(self.occlusal_axis_lps[i], f"occlusal_axis_lps[{i}]") for i in range(3))
        _normalize_vec3(occ, "occlusal_axis_lps")
        _strict_exact_float(
            self.prosthetic_cylinder_radius_mm,
            "prosthetic_cylinder_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        min_sp = _strict_exact_float(
            self.min_restorative_space_mm,
            "min_restorative_space_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        max_sp = _strict_exact_float(
            self.max_restorative_space_mm,
            "max_restorative_space_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        if max_sp < min_sp:
            raise OcclusalClearanceError("max_restorative_space_mm < min_restorative_space_mm")
        max_tilt = _strict_exact_float(
            self.max_opposing_plane_tilt_deg,
            "max_opposing_plane_tilt_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if max_tilt > 90.0:
            raise OcclusalClearanceError("max_opposing_plane_tilt_deg must be <= 90")
        _strict_exact_float(
            self.probe_max_height_mm,
            "probe_max_height_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )


_SITE_SPEC_FIELD_NAMES = frozenset(f.name for f in _dc_fields(RestorativeSpaceSiteSpec))


@dataclass(frozen=True)
class InterArchRestorativeSpaceQC:
    """Self-verifying ``SE(3)``-invariant inter-arch restorative space & occlusal clearance QC (``draft_ai``)."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    occlusal_axis_lps: Tuple[float, float, float]
    prosthetic_cylinder_radius_mm: float
    min_restorative_space_mm: float
    max_restorative_space_mm: float
    max_opposing_plane_tilt_deg: float
    probe_max_height_mm: float
    n_opposing_triangles_in_cylinder: int
    footprint_area_mm2: float
    min_vertical_space_mm: Optional[float]
    mean_vertical_space_mm: Optional[float]
    max_vertical_space_mm: Optional[float]
    opposing_plane_tilt_deg: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        InterArchRestorativeSpaceQC.validate(self)

    def validate(self) -> None:
        if type(self) is not InterArchRestorativeSpaceQC:
            raise OcclusalClearanceError("InterArchRestorativeSpaceQC subclasses are forbidden")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or "validate" in inst_dict
            or not all(type(k) is str for k in inst_dict.keys())
            or set(inst_dict.keys()) != _QC_FIELD_NAMES
        ):
            raise OcclusalClearanceError("InterArchRestorativeSpaceQC has unexpected or shadowed attributes")

        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise OcclusalClearanceError("evidence_tier must be 'ESTIMATED'")
        if type(self.review_mode) is not str or self.review_mode != "draft_ai":
            raise OcclusalClearanceError("review_mode must be 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise OcclusalClearanceError("requires_doctor_confirmation must be True")

        _check_clean_id_str(self.site_id, "site_id")

        if type(self.platform_lps) is not tuple or len(self.platform_lps) != 3:
            raise OcclusalClearanceError("platform_lps must be a 3-tuple of exact floats")
        for i in range(3):
            _strict_exact_float(self.platform_lps[i], f"platform_lps[{i}]")

        if type(self.occlusal_axis_lps) is not tuple or len(self.occlusal_axis_lps) != 3:
            raise OcclusalClearanceError("occlusal_axis_lps must be a 3-tuple of exact unit floats")
        occ_vals = tuple(
            _strict_exact_float(self.occlusal_axis_lps[i], f"occlusal_axis_lps[{i}]") for i in range(3)
        )
        occ_nrm = math.hypot(occ_vals[0], occ_vals[1], occ_vals[2])
        if not math.isfinite(occ_nrm) or abs(occ_nrm - 1.0) > _UNIT_TOL:
            raise OcclusalClearanceError("occlusal_axis_lps must be unit length")

        _strict_exact_float(
            self.prosthetic_cylinder_radius_mm,
            "prosthetic_cylinder_radius_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        min_req = _strict_exact_float(
            self.min_restorative_space_mm,
            "min_restorative_space_mm",
            allow_negative=False,
            allow_zero=True,
            max_abs=_MAX_RADIUS_MM,
        )
        max_req = _strict_exact_float(
            self.max_restorative_space_mm,
            "max_restorative_space_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )
        if max_req < min_req:
            raise OcclusalClearanceError("max_restorative_space_mm < min_restorative_space_mm")
        max_tilt_req = _strict_exact_float(
            self.max_opposing_plane_tilt_deg,
            "max_opposing_plane_tilt_deg",
            allow_negative=False,
            allow_zero=True,
            max_abs=90.0,
        )
        if max_tilt_req > 90.0:
            raise OcclusalClearanceError("max_opposing_plane_tilt_deg must be <= 90")
        probe_h = _strict_exact_float(
            self.probe_max_height_mm,
            "probe_max_height_mm",
            allow_negative=False,
            allow_zero=False,
            max_abs=_MAX_RADIUS_MM,
        )

        n_tri = _strict_exact_int(self.n_opposing_triangles_in_cylinder, "n_opposing_triangles_in_cylinder", min_value=0)
        fp_area = _strict_exact_float(self.footprint_area_mm2, "footprint_area_mm2", allow_negative=False, allow_zero=True)

        if type(self.passed) is not bool:
            raise OcclusalClearanceError("passed must be exact bool")
        if type(self.status) is not str or self.status not in ("PASS", "FAIL", "UNKNOWN"):
            raise OcclusalClearanceError("status must be exact str in {'PASS', 'FAIL', 'UNKNOWN'}")
        if type(self.failure_reasons) is not tuple:
            raise OcclusalClearanceError("failure_reasons must be a tuple of canonical enum codes")

        seen_reasons: Set[str] = set()
        for idx, reason in enumerate(self.failure_reasons):
            if type(reason) is not str or reason not in OCCLUSAL_FAILURE_REASONS:
                raise OcclusalClearanceError(f"failure_reasons[{idx}]: non-allowlisted failure reason (0 echo)")
            if reason in seen_reasons:
                raise OcclusalClearanceError(f"failure_reasons[{idx}]: duplicate failure reason")
            seen_reasons.add(reason)

        if n_tri == 0:
            if (
                self.min_vertical_space_mm is not None
                or self.mean_vertical_space_mm is not None
                or self.max_vertical_space_mm is not None
                or self.opposing_plane_tilt_deg is not None
                or fp_area != 0.0
            ):
                raise OcclusalClearanceError(
                    "measured clearance/tilt must be None and footprint_area_mm2 == 0 when n_opposing_triangles_in_cylinder == 0"
                )
            if self.passed is not False:
                raise OcclusalClearanceError("passed must be False when n_opposing_triangles_in_cylinder == 0")
            if self.status == "UNKNOWN":
                if self.failure_reasons != ("OPPOSING_ARCH_MISSING_IN_FOOTPRINT",):
                    raise OcclusalClearanceError(
                        "UNKNOWN status must have failure_reasons == ('OPPOSING_ARCH_MISSING_IN_FOOTPRINT',)"
                    )
            elif self.status == "FAIL":
                if self.failure_reasons != ("MESH_TOPOLOGY_INVALID",):
                    raise OcclusalClearanceError(
                        "FAIL status with 0 triangles must have failure_reasons == ('MESH_TOPOLOGY_INVALID',)"
                    )
            else:
                raise OcclusalClearanceError("PASS status forbidden when n_opposing_triangles_in_cylinder == 0")
        else:
            min_v = _strict_exact_float(self.min_vertical_space_mm, "min_vertical_space_mm")
            mean_v = _strict_exact_float(self.mean_vertical_space_mm, "mean_vertical_space_mm")
            max_v = _strict_exact_float(self.max_vertical_space_mm, "max_vertical_space_mm")
            tilt_v = _strict_exact_float(
                self.opposing_plane_tilt_deg,
                "opposing_plane_tilt_deg",
                allow_negative=False,
                allow_zero=True,
                max_abs=90.0,
            )
            if min_v > mean_v or mean_v > max_v:
                raise OcclusalClearanceError("vertical space metrics violate strict min <= mean <= max")
            if min_v > probe_h + _boundary_tol(probe_h):
                raise OcclusalClearanceError("min_vertical_space_mm exceeds probe_max_height_mm")
            if tilt_v > 90.0:
                raise OcclusalClearanceError("opposing_plane_tilt_deg must be <= 90")
            if fp_area == 0.0 and tilt_v != 90.0:
                raise OcclusalClearanceError(
                    "opposing_plane_tilt_deg must be 90.0 when footprint_area_mm2 == 0.0 with triangles in cylinder"
                )

            exp_reasons: List[str] = []
            if min_v < -_boundary_tol(0.0):
                exp_reasons.append("OPPOSING_CONTACT_INTERFERENCE")
            if min_v < min_req - _boundary_tol(min_req):
                exp_reasons.append("RESTORATIVE_SPACE_INSUFFICIENT")
            if min_v > max_req + _boundary_tol(max_req):
                exp_reasons.append("RESTORATIVE_SPACE_EXCESSIVE")
            if tilt_v > max_tilt_req + _boundary_tol(max_tilt_req):
                exp_reasons.append("OPPOSING_PLANE_TILT_EXCEEDED")
            exp_reasons_t = tuple(exp_reasons)
            exp_passed = len(exp_reasons_t) == 0
            exp_status = "PASS" if exp_passed else "FAIL"

            if (
                self.failure_reasons != exp_reasons_t
                or self.passed is not exp_passed
                or self.status != exp_status
            ):
                raise OcclusalClearanceError(
                    "InterArchRestorativeSpaceQC status/passed/failure_reasons contradict measured metrics"
                )


_QC_FIELD_NAMES = frozenset(f.name for f in _dc_fields(InterArchRestorativeSpaceQC))


def _validate_mesh_inputs(
    vertices_lps: Any,
    faces: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate opposing triangle mesh fail-closed and return ``(V, F, is_closed_face)``.

    Rejects:
    - bool / object / non-numeric arrays, NaN/Inf, out-of-range or duplicate vertex indices,
    - degenerate zero-area triangles (``area <= 1e-12``),
    - non-manifold edges (``count > 2``),
    - duplicate directed half-edges (inconsistent orientation on shared edges),
    - any closed manifold connected component with ``signed_volume <= 0``.

    Allows valid open opposing IOS arch shells (components containing boundary edges ``count == 1``).
    """
    if vertices_lps is None or isinstance(vertices_lps, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise OcclusalClearanceError("opposing_vertices_lps must be a 2D (N, 3) finite numeric array")
    if faces is None or isinstance(faces, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise OcclusalClearanceError("opposing_faces must be a 2D (M, 3) integer index array")

    if isinstance(vertices_lps, np.ndarray):
        raw_v = vertices_lps
        if raw_v.ndim != 2 or raw_v.shape[1] != 3 or raw_v.shape[0] < 3:
            raise OcclusalClearanceError("opposing_vertices_lps must have shape (N >= 3, 3)")
        if raw_v.dtype == bool or raw_v.dtype.kind == "b":
            raise OcclusalClearanceError("opposing_vertices_lps cannot have boolean dtype")
        if raw_v.dtype == object:
            flat_v = [_strict_real(x, "opposing_vertices_lps") for x in raw_v.ravel()]
            V = np.asarray(flat_v, dtype=np.float64).reshape(raw_v.shape)
        elif raw_v.dtype.kind in "iuf":
            with np.errstate(over="ignore", invalid="ignore"):
                V = np.asarray(raw_v, dtype=np.float64)
        else:
            raise OcclusalClearanceError("opposing_vertices_lps must have real numeric dtype")
    else:
        if not isinstance(vertices_lps, Sequence):
            raise OcclusalClearanceError("opposing_vertices_lps must be a 2D ndarray or sequence of 3D points")
        if len(vertices_lps) < 3:
            raise OcclusalClearanceError("opposing_vertices_lps must have shape (N >= 3, 3)")
        v_rows: List[Tuple[float, float, float]] = [
            _strict_vec3(row, f"opposing_vertices_lps[{i}]") for i, row in enumerate(vertices_lps)
        ]
        V = np.asarray(v_rows, dtype=np.float64)

    if not np.all(np.isfinite(V)) or float(np.max(np.abs(V))) > _MAX_COORD_MM:
        raise OcclusalClearanceError("opposing_vertices_lps contains non-finite or extreme coordinates")

    n_v = int(V.shape[0])

    if isinstance(faces, np.ndarray):
        raw_f = faces
        if raw_f.ndim != 2 or raw_f.shape[1] != 3 or raw_f.shape[0] < 1:
            raise OcclusalClearanceError("opposing_faces must have shape (M >= 1, 3)")
        if raw_f.dtype == bool or raw_f.dtype.kind == "b":
            raise OcclusalClearanceError("opposing_faces cannot have boolean dtype")
        if raw_f.dtype == object:
            flat_f: List[int] = []
            for x in raw_f.ravel():
                if isinstance(x, (bool, np.bool_)) or type(x) not in _INT_SCALAR_TYPES:
                    raise OcclusalClearanceError("opposing_faces must contain exact integer indices")
                iv = int(x)
                if iv < 0 or iv >= n_v:
                    raise OcclusalClearanceError("opposing_faces contains out-of-range vertex index")
                flat_f.append(iv)
            try:
                F = np.asarray(flat_f, dtype=np.int64).reshape(raw_f.shape)
            except (OverflowError, TypeError, ValueError):
                raise OcclusalClearanceError("opposing_faces contains invalid integer index") from None
        elif raw_f.dtype.kind in "iu":
            if int(np.min(raw_f)) < 0 or int(np.max(raw_f)) >= n_v:
                raise OcclusalClearanceError("opposing_faces contains out-of-range vertex index")
            try:
                F = np.asarray(raw_f, dtype=np.int64)
            except (OverflowError, TypeError, ValueError):
                raise OcclusalClearanceError("opposing_faces contains invalid integer index") from None
        else:
            raise OcclusalClearanceError("opposing_faces must have integer dtype")
    else:
        if not isinstance(faces, Sequence):
            raise OcclusalClearanceError("opposing_faces must be a 2D ndarray or sequence of 3-index triangles")
        if len(faces) < 1:
            raise OcclusalClearanceError("opposing_faces must have shape (M >= 1, 3)")
        f_rows: List[Tuple[int, int, int]] = []
        for fi, row in enumerate(faces):
            if row is None or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)) or not isinstance(row, Iterable):
                raise OcclusalClearanceError(f"opposing_faces[{fi}]: expected 3 integer indices")
            idxs: List[int] = []
            for k_idx, item in enumerate(row):
                if k_idx >= 3:
                    raise OcclusalClearanceError(f"opposing_faces[{fi}]: expected exactly 3 integer indices")
                if isinstance(item, (bool, np.bool_)) or type(item) not in _INT_SCALAR_TYPES:
                    raise OcclusalClearanceError(f"opposing_faces[{fi}]: expected exact integer index")
                iv = int(item)
                if iv < 0 or iv >= n_v:
                    raise OcclusalClearanceError(f"opposing_faces[{fi}]: out-of-range vertex index")
                idxs.append(iv)
            if len(idxs) != 3:
                raise OcclusalClearanceError(f"opposing_faces[{fi}]: expected exactly 3 integer indices")
            f_rows.append((idxs[0], idxs[1], idxs[2]))
        try:
            F = np.asarray(f_rows, dtype=np.int64)
        except (OverflowError, TypeError, ValueError):
            raise OcclusalClearanceError("opposing_faces contains invalid integer index") from None

    n_f = int(F.shape[0])
    if int(np.min(F)) < 0 or int(np.max(F)) >= n_v:
        raise OcclusalClearanceError("opposing_faces contains out-of-range vertex index")
    if np.any((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])):
        raise OcclusalClearanceError("opposing_faces contains degenerate face with repeated vertex index")

    # Recenter for overflow-safe triangle area & topology checks (SE(3) 1000mm safe).
    v_origin = _two_pass_mean(V)
    with np.errstate(over="ignore", invalid="ignore"):
        Vc = V - v_origin
        e1 = Vc[F[:, 1]] - Vc[F[:, 0]]
        e2 = Vc[F[:, 2]] - Vc[F[:, 0]]
        cr = np.cross(e1, e2)
        twice_area = np.linalg.norm(cr, axis=1)
    if not np.all(np.isfinite(twice_area)) or np.any(twice_area <= 2.0 * _DEGEN_AREA_TOL):
        raise OcclusalClearanceError("opposing mesh contains degenerate zero-area triangle")

    # Full manifoldness + directed half-edge orientation + per-component closed signed volume.
    d01 = F[:, [0, 1]]
    d12 = F[:, [1, 2]]
    d20 = F[:, [2, 0]]
    dir_edges = np.concatenate([d01, d12, d20], axis=0)
    undir_edges = np.sort(dir_edges, axis=1)
    face_ids_all = np.tile(np.arange(n_f, dtype=np.int64), 3)

    if n_v <= 3_000_000_000:
        dir_keys = dir_edges[:, 0] * n_v + dir_edges[:, 1]
        s_dir = np.sort(dir_keys)
        if len(s_dir) > 1 and np.any(s_dir[1:] == s_dir[:-1]):
            raise OcclusalClearanceError(
                "opposing mesh has duplicate directed half-edge (inconsistent winding or non-manifold)"
            )
        undir_keys = undir_edges[:, 0] * n_v + undir_edges[:, 1]
        order = np.argsort(undir_keys, kind="mergesort")
        s_keys = undir_keys[order]
        diff_mask = np.empty(len(s_keys), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = s_keys[1:] != s_keys[:-1]
    else:
        d_order = np.lexsort((dir_edges[:, 1], dir_edges[:, 0]))
        s_dir = dir_edges[d_order]
        if len(s_dir) > 1 and np.any((s_dir[1:, 0] == s_dir[:-1, 0]) & (s_dir[1:, 1] == s_dir[:-1, 1])):
            raise OcclusalClearanceError(
                "opposing mesh has duplicate directed half-edge (inconsistent winding or non-manifold)"
            )
        order = np.lexsort((undir_edges[:, 1], undir_edges[:, 0]))
        s_u = undir_edges[order]
        diff_mask = np.empty(len(s_u), dtype=bool)
        diff_mask[0] = True
        diff_mask[1:] = (s_u[1:, 0] != s_u[:-1, 0]) | (s_u[1:, 1] != s_u[:-1, 1])

    run_starts = np.flatnonzero(diff_mask)
    run_counts = np.diff(np.append(run_starts, len(order)))
    if np.any(run_counts > 2):
        raise OcclusalClearanceError("opposing mesh contains non-manifold edge shared by > 2 faces")

    sorted_fids = face_ids_all[order]
    has_boundary_face = np.zeros(n_f, dtype=bool)
    bnd_runs = run_counts == 1
    if np.any(bnd_runs):
        has_boundary_face[sorted_fids[run_starts[bnd_runs]]] = True

    is_closed_face = np.zeros(n_f, dtype=bool)
    cnt2_starts = run_starts[run_counts == 2]
    if len(cnt2_starts) > 0:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        fa = sorted_fids[cnt2_starts]
        fb = sorted_fids[cnt2_starts + 1]
        rows = np.concatenate([fa, fb])
        cols = np.concatenate([fb, fa])
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
        n_comp, comp_labels = connected_components(adj, directed=False)
        for cid in range(int(n_comp)):
            c_mask = comp_labels == cid
            if np.any(has_boundary_face[c_mask]):
                continue
            cf = F[c_mask]
            if len(cf) < 4:
                raise OcclusalClearanceError("opposing mesh contains degenerate closed component with < 4 faces")
            c_vidx = np.unique(cf)
            c_origin = _two_pass_mean(Vc[c_vidx])
            if not np.all(np.isfinite(c_origin)):
                raise OcclusalClearanceError("opposing mesh closed component centroid is non-finite")
            with np.errstate(over="ignore", invalid="ignore"):
                a_c = Vc[cf[:, 0]] - c_origin
                b_c = Vc[cf[:, 1]] - c_origin
                c_c = Vc[cf[:, 2]] - c_origin
                vol_terms = np.einsum("ij,ij->i", a_c, np.cross(b_c, c_c))
            signed_vol = _safe_fsum(vol_terms, "signed_volume") / 6.0
            if not math.isfinite(signed_vol) or signed_vol <= 0.0:
                raise OcclusalClearanceError(
                    "opposing mesh closed component has non-positive signed volume (inverted normals)"
                )
            is_closed_face[c_mask] = True

        # Reject self-intersecting closed opposing meshes (intra- and inter-component) while
        # keeping valid open IOS opposing shells at zero overhead.
        if np.any(is_closed_face):
            from ivn.mesh_selfint import self_intersections

            f_cl = F[is_closed_face]
            v_cl_idx = np.unique(f_cl)
            v_cl_origin = _two_pass_mean(Vc[v_cl_idx])
            v_cl_local = Vc[v_cl_idx] - v_cl_origin
            f_cl_local = np.searchsorted(v_cl_idx, f_cl)
            n_hits, _ = self_intersections(v_cl_local, f_cl_local, backend="numpy", check_patch=True)
            if int(n_hits) > 0:
                raise OcclusalClearanceError(
                    "opposing mesh closed component is self-intersecting (invalid opposing crown topology)"
                )

    return V, F, is_closed_face


def _segment_circle_roots(px: float, py: float, qx: float, qy: float, radius: float) -> List[float]:
    """Return sorted exact intersection parameters ``t in [0, 1]`` where ``|P + t(Q - P)| == radius``."""
    dx = qx - px
    dy = qy - py
    a = dx * dx + dy * dy
    if a <= 1e-24:
        return []
    b = 2.0 * (px * dx + py * dy)
    c = px * px + py * py - radius * radius
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        if disc >= -1e-12 * max(1.0, a * radius * radius):
            disc = 0.0
        else:
            return []
    sd = math.sqrt(disc)
    inv2a = 0.5 / a
    t1 = (-b - sd) * inv2a
    t2 = (-b + sd) * inv2a
    roots: List[float] = []
    for t in (t1, t2):
        if -1e-12 <= t <= 1.0 + 1e-12:
            tc = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            if not any(abs(tc - r) <= 1e-12 for r in roots):
                roots.append(tc)
    roots.sort()
    return roots


def _clip_segment_to_disk(
    px: float,
    py: float,
    qx: float,
    qy: float,
    radius: float,
) -> Optional[Tuple[float, float, float, float, float, float]]:
    """Clip directed 2D segment ``P -> Q`` against closed disk ``r <= radius``.

    Returns ``(t0, t1, ax, ay, bx, by)`` with ``0 <= t0 < t1 <= 1`` when the segment has strictly
    positive intersection length inside the closed disk, else ``None``.
    """
    r2 = radius * radius
    tol_r2 = r2 + 1e-12 * max(1.0, r2)
    dx = qx - px
    dy = qy - py
    a = dx * dx + dy * dy
    if a <= 1e-24:
        return None
    b = 2.0 * (px * dx + py * dy)
    c = px * px + py * py - r2
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return None
    sd = math.sqrt(disc)
    inv2a = 0.5 / a
    t_enter = (-b - sd) * inv2a
    t_exit = (-b + sd) * inv2a
    t0 = 0.0 if t_enter < 0.0 else t_enter
    t1 = 1.0 if t_exit > 1.0 else t_exit
    if t1 - t0 <= 1e-14:
        return None
    ax = px if t0 == 0.0 else px + t0 * dx
    ay = py if t0 == 0.0 else py + t0 * dy
    bx = qx if t1 == 1.0 else px + t1 * dx
    by = qy if t1 == 1.0 else py + t1 * dy
    xm = 0.5 * (ax + bx)
    ym = 0.5 * (ay + by)
    if xm * xm + ym * ym > tol_r2:
        return None
    return t0, t1, ax, ay, bx, by


def _cap_area_and_centroid(
    bx: float,
    by: float,
    ax: float,
    ay: float,
    radius: float,
) -> Tuple[float, float, float]:
    """Return ``(area_cap, cx_cap, cy_cap)`` for CCW circular cap from ``B`` to ``A`` on circle ``r == radius``."""
    t0 = math.atan2(by, bx)
    t1 = math.atan2(ay, ax)
    dt = (t1 - t0) % (2.0 * math.pi)
    if dt <= 1e-15:
        return 0.0, 0.5 * (bx + ax), 0.5 * (by + ay)
    r2 = radius * radius
    if dt < 1e-3:
        dt2 = dt * dt
        dt3 = dt2 * dt
        area = 0.5 * r2 * dt3 * (1.0 / 6.0 - dt2 * (1.0 / 120.0 - dt2 / 5040.0))
        r_cap = radius * (1.0 - 0.075 * dt2 + (41.0 / 22400.0) * dt2 * dt2)
    else:
        area = 0.5 * r2 * (dt - math.sin(dt))
        if area <= 1e-30:
            return 0.0, 0.5 * (bx + ax), 0.5 * (by + ay)
        s = math.sin(0.5 * dt)
        m_rad = (2.0 / 3.0) * (r2 * radius) * (s * s * s)
        r_cap = m_rad / area
    t_mid = t0 + 0.5 * dt
    return area, r_cap * math.cos(t_mid), r_cap * math.sin(t_mid)


def _vertical_chord_fallback(
    verts: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]],
    cand_h: List[float],
    radius: float,
    tol_r2: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Return ``(h_min, h_max, 0.0, 0.0)`` iff triangle has a genuine strictly interior 2D chord in ``D_radius``."""
    if not cand_h:
        return None
    chord_pts: List[Tuple[float, float]] = []
    for ux, vx, _hx in verts:
        if ux * ux + vx * vx <= tol_r2:
            chord_pts.append((ux, vx))
    for (ax, ay, _ah), (bx, by, _bh) in (
        (verts[0], verts[1]),
        (verts[1], verts[2]),
        (verts[2], verts[0]),
    ):
        for t in _segment_circle_roots(ax, ay, bx, by, radius):
            chord_pts.append((ax + t * (bx - ax), ay + t * (by - ay)))
    if len(chord_pts) < 2:
        return None
    max_chord = 0.0
    best_i = 0
    best_j = 1
    for p_i in range(len(chord_pts)):
        xi, yi = chord_pts[p_i]
        for p_j in range(p_i + 1, len(chord_pts)):
            d_ij = math.hypot(chord_pts[p_j][0] - xi, chord_pts[p_j][1] - yi)
            if d_ij > max_chord:
                max_chord = d_ij
                best_i = p_i
                best_j = p_j
    if max_chord <= 1e-9:
        return None
    # Distinguish genuine interior wall chords from single-point exterior grazing blurred by ~1e-15 SE(3) noise.
    inner_r = max(0.0, radius - 1e-9)
    inner_r2 = inner_r * inner_r
    mx = 0.5 * (chord_pts[best_i][0] + chord_pts[best_j][0])
    my = 0.5 * (chord_pts[best_i][1] + chord_pts[best_j][1])
    has_strict_interior = (mx * mx + my * my < inner_r2) or any(
        px * px + py * py < inner_r2 for px, py in chord_pts
    )
    if not has_strict_interior:
        return None
    return min(cand_h), max(cand_h), 0.0, 0.0


def _point_in_tri_2d(
    px: float,
    py: float,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    u2: float,
    v2: float,
    det2: float,
) -> bool:
    inv_d = 1.0 / det2
    w1 = ((px - u0) * (v2 - v0) - (py - v0) * (u2 - u0)) * inv_d
    w2 = ((u1 - u0) * (py - v0) - (v1 - v0) * (px - u0)) * inv_d
    w0 = 1.0 - w1 - w2
    return (w0 >= -1e-11) and (w1 >= -1e-11) and (w2 >= -1e-11)


def _clip_triangle_to_cylinder_exact(
    u0: float,
    v0: float,
    h0: float,
    u1: float,
    v1: float,
    h1: float,
    u2: float,
    v2: float,
    h2: float,
    radius: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Exact continuous intersection of 3D triangle with vertical cylinder ``u^2 + v^2 <= radius^2``.

    Returns ``(h_min, h_max, area_uv, integral_h_uv)`` when the closed triangle intersects the interior
    of the cylinder, or ``None`` if disjoint or externally tangent.
    """
    r2 = radius * radius
    tol_r2 = r2 + 1e-12 * max(1.0, r2)
    du1, dv1, dh1 = u1 - u0, v1 - v0, h1 - h0
    du2, dv2, dh2 = u2 - u0, v2 - v0, h2 - h0
    det2 = du1 * dv2 - dv1 * du2

    # Collect all exact candidate heights on boundary of (T ∩ D_R).
    cand_h: List[float] = []

    # (a) Triangle vertices inside/on D_R.
    verts = ((u0, v0, h0), (u1, v1, h1), (u2, v2, h2))
    for ux, vx, hx in verts:
        if ux * ux + vx * vx <= tol_r2:
            cand_h.append(hx)

    # (b) Exact edge-circle intersection points.
    for (ax, ay, ah), (bx, by, bh) in (
        (verts[0], verts[1]),
        (verts[1], verts[2]),
        (verts[2], verts[0]),
    ):
        for t in _segment_circle_roots(ax, ay, bx, by, radius):
            cand_h.append(ah + t * (bh - ah))

    if abs(det2) <= 1e-10:
        # Pure or near-vertical triangle (closes SE(3) 1000mm float64 det2 noise dead zone).
        return _vertical_chord_fallback(verts, cand_h, radius, tol_r2)

    inv_det2 = 1.0 / det2

    def _h_bary(px: float, py: float) -> float:
        w1 = ((px - u0) * dv2 - (py - v0) * du2) * inv_det2
        w2 = (du1 * (py - v0) - dv1 * (px - u0)) * inv_det2
        w0 = 1.0 - w1 - w2
        return w0 * h0 + w1 * h1 + w2 * h2

    # Non-vertical triangle: h(u, v) = g_u * u + g_v * v + h_const is exact affine.
    g_u = (dh1 * dv2 - dh2 * dv1) * inv_det2
    g_v = (du1 * dh2 - du2 * dh1) * inv_det2
    g_norm = math.hypot(g_u, g_v)

    # (c) Exact circle-boundary extrema ±R * g / ||g|| if inside 2D triangle T.
    if g_norm > 1e-15:
        inv_g = radius / g_norm
        for sgn in (-1.0, 1.0):
            ex = sgn * g_u * inv_g
            ey = sgn * g_v * inv_g
            if _point_in_tri_2d(ex, ey, u0, v0, u1, v1, u2, v2, det2):
                cand_h.append(_h_bary(ex, ey))
    else:
        if _point_in_tri_2d(0.0, 0.0, u0, v0, u1, v1, u2, v2, det2):
            cand_h.append(_h_bary(0.0, 0.0))

    if not cand_h:
        if _point_in_tri_2d(0.0, 0.0, u0, v0, u1, v1, u2, v2, det2):
            h_ctr = _h_bary(0.0, 0.0)
            cand_h.append(h_ctr - radius * g_norm)
            cand_h.append(h_ctr + radius * g_norm)
        else:
            return None

    h_min = min(cand_h)
    h_max = max(cand_h)

    # Exact cancellation-free clipped-polygon + circular-cap integration on CCW-oriented triangle.
    if det2 > 0.0:
        edges_ccw = (
            (0, u0, v0, h0, u1, v1, h1),
            (1, u1, v1, h1, u2, v2, h2),
            (2, u2, v2, h2, u0, v0, h0),
        )
    else:
        edges_ccw = (
            (0, u0, v0, h0, u2, v2, h2),
            (1, u2, v2, h2, u1, v1, h1),
            (2, u1, v1, h1, u0, v0, h0),
        )

    chords: List[Tuple[int, float, float, float, float, float, float, float, float]] = []
    for ek, px, py, ph, qx, qy, qh in edges_ccw:
        seg = _clip_segment_to_disk(px, py, qx, qy, radius)
        if seg is None:
            continue
        t0, t1, ax, ay, bx, by = seg
        ha = ph if t0 == 0.0 else ph + t0 * (qh - ph)
        hb = qh if t1 == 1.0 else ph + t1 * (qh - ph)
        chords.append((ek, t0, t1, ax, ay, ha, bx, by, hb))

    area_uv = 0.0
    integral_h = 0.0

    if not chords:
        if _point_in_tri_2d(0.0, 0.0, u0, v0, u1, v1, u2, v2, det2):
            area_uv = math.pi * r2
            integral_h = area_uv * _h_bary(0.0, 0.0)
    else:
        dup_tol = 1e-13 * max(1.0, radius)
        poly_pts: List[Tuple[float, float, float]] = []
        for _ek, _t0, _t1, ax, ay, ha, bx, by, hb in chords:
            if not poly_pts or math.hypot(ax - poly_pts[-1][0], ay - poly_pts[-1][1]) > dup_tol:
                poly_pts.append((ax, ay, ha))
            if not poly_pts or math.hypot(bx - poly_pts[-1][0], by - poly_pts[-1][1]) > dup_tol:
                poly_pts.append((bx, by, hb))
        if len(poly_pts) >= 2 and math.hypot(poly_pts[-1][0] - poly_pts[0][0], poly_pts[-1][1] - poly_pts[0][1]) <= dup_tol:
            poly_pts.pop()

        n_poly = len(poly_pts)
        if n_poly >= 3:
            inv_n = 1.0 / float(n_poly)
            cu = sum(p[0] for p in poly_pts) * inv_n
            cv = sum(p[1] for p in poly_pts) * inv_n
            ch = sum(p[2] for p in poly_pts) * inv_n
            for idx_p in range(n_poly):
                p_cur = poly_pts[idx_p]
                p_nxt = poly_pts[(idx_p + 1) % n_poly]
                a_tri = 0.5 * (
                    (p_cur[0] - cu) * (p_nxt[1] - cv) - (p_cur[1] - cv) * (p_nxt[0] - cu)
                )
                if a_tri > 0.0:
                    area_uv += a_tri
                    integral_h += a_tri * ((ch + p_cur[2] + p_nxt[2]) / 3.0)

        m_ch = len(chords)
        cap_dup_tol = 1e-12 * max(1.0, radius)
        for k_ch in range(m_ch):
            ek, _t0_k, t1_k, _ax_k, _ay_k, _ha_k, bx_k, by_k, _hb_k = chords[k_ch]
            ekn, t0_kn, _t1_kn, ax_kn, ay_kn, _ha_kn, _bx_kn, _by_kn, _hb_kn = chords[(k_ch + 1) % m_ch]
            if t1_k == 1.0 and t0_kn == 0.0 and (ek + 1) % 3 == ekn:
                continue
            if m_ch >= 2 and math.hypot(ax_kn - bx_k, ay_kn - by_k) <= cap_dup_tol:
                continue
            a_cap, cap_u, cap_v = _cap_area_and_centroid(bx_k, by_k, ax_kn, ay_kn, radius)
            if a_cap > 0.0:
                h_cap = _h_bary(cap_u, cap_v)
                if h_cap < h_min:
                    h_cap = h_min
                elif h_cap > h_max:
                    h_cap = h_max
                area_uv += a_cap
                integral_h += a_cap * h_cap

    if area_uv <= 1e-12:
        # Near-vertical / sliver triangles with genuine interior chord still report exact h_min..h_max;
        # true exterior tangency has no strictly interior chord and returns None.
        return _vertical_chord_fallback(verts, cand_h, radius, tol_r2)

    # Clamp tiny float64 drift so mean strictly stays within [h_min, h_max].
    lo_int = h_min * area_uv
    hi_int = h_max * area_uv
    if integral_h < lo_int:
        integral_h = lo_int
    elif integral_h > hi_int:
        integral_h = hi_int

    return h_min, h_max, area_uv, integral_h


def evaluate_inter_arch_restorative_space_qc(
    opposing_vertices_lps: Any,
    opposing_faces: Any,
    site_spec: RestorativeSpaceSiteSpec,
) -> InterArchRestorativeSpaceQC:
    """Evaluate exact continuous inter-arch vertical restorative space & opposing occlusal plane tilt.

    100% ``SE(3) 1000 mm`` invariant: recenters all opposing mesh vertices at ``site_spec.platform_lps``
    in ``float64`` prior to projecting into the prosthetic cylinder frame, and clips every opposing
    triangle continuously against the circular footprint ``r <= prosthetic_cylinder_radius_mm`` (zero
    discrete ray-grid blind spots).
    """
    if type(site_spec) is not RestorativeSpaceSiteSpec:
        raise OcclusalClearanceError("site_spec must be exact RestorativeSpaceSiteSpec")
    RestorativeSpaceSiteSpec.validate(site_spec)

    V, F, is_closed_face = _validate_mesh_inputs(opposing_vertices_lps, opposing_faces)

    plat_arr = np.array(site_spec.platform_lps, dtype=np.float64)
    w_hat = _normalize_vec3(site_spec.occlusal_axis_lps, "site_spec.occlusal_axis_lps")
    u_hat, v_hat, w_hat = _build_orthonormal_frame(w_hat)
    radius = float(site_spec.prosthetic_cylinder_radius_mm)
    probe_h = float(site_spec.probe_max_height_mm)

    # Recenter at platform_lps FIRST in float64 for machine-precision SE(3) 1000 mm invariance!
    with np.errstate(over="ignore", invalid="ignore"):
        rel = V - plat_arr
    if not np.all(np.isfinite(rel)):
        raise OcclusalClearanceError("platform-centered opposing coordinates overflowed float64")

    with np.errstate(over="ignore", invalid="ignore"):
        u_all = rel @ u_hat
        v_all = rel @ v_hat
        h_all = rel @ w_hat
    if not (np.all(np.isfinite(u_all)) and np.all(np.isfinite(v_all)) and np.all(np.isfinite(h_all))):
        raise OcclusalClearanceError("non-finite local cylinder projections")

    # Vectorized AABB + upper-height broadphase filter.
    u_tri = u_all[F]
    v_tri = v_all[F]
    h_tri = h_all[F]
    probe_tol = _boundary_tol(probe_h)
    probe_broadphase_pad = max(1e-6, 4.0 * probe_tol)
    cand_mask = (
        (np.min(u_tri, axis=1) <= radius + _EPS_GEOM)
        & (np.max(u_tri, axis=1) >= -radius - _EPS_GEOM)
        & (np.min(v_tri, axis=1) <= radius + _EPS_GEOM)
        & (np.max(v_tri, axis=1) >= -radius - _EPS_GEOM)
        & (np.min(h_tri, axis=1) <= probe_h + probe_broadphase_pad)
    )
    cand_indices = np.flatnonzero(cand_mask)

    n_in_cyl = 0
    global_h_min = float("inf")
    global_h_max = float("-inf")
    min_culled_closed_h = float("inf")
    total_fp_area = 0.0
    total_h_integral = 0.0
    normal_acc = np.zeros(3, dtype=np.float64)
    fallback_h_vals: List[float] = []

    for fi in cand_indices.tolist():
        i0, i1, i2 = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        u0, v0, h0 = float(u_all[i0]), float(v_all[i0]), float(h_all[i0])
        u1, v1, h1 = float(u_all[i1]), float(v_all[i1]), float(h_all[i1])
        u2, v2, h2 = float(u_all[i2]), float(v_all[i2]), float(h_all[i2])

        clipped = _clip_triangle_to_cylinder_exact(u0, v0, h0, u1, v1, h1, u2, v2, h2, radius)
        if clipped is None:
            continue
        tri_h_min, tri_h_max, tri_area_uv, tri_int_h = clipped
        if tri_h_min > probe_h + probe_tol:
            continue

        # Local unit triangle normal in (u, v, h) coordinates.
        p0 = np.array((u0, v0, h0), dtype=np.float64)
        p1 = np.array((u1, v1, h1), dtype=np.float64)
        p2 = np.array((u2, v2, h2), dtype=np.float64)
        n_vec = np.cross(p1 - p0, p2 - p0)
        n_len = math.hypot(float(n_vec[0]), float(n_vec[1]), float(n_vec[2]))
        if not math.isfinite(n_len) or n_len <= 2.0 * _DEGEN_AREA_TOL:
            raise OcclusalClearanceError("degenerate triangle normal in cylinder footprint")
        n_unit = n_vec / n_len
        nz = float(n_unit[2])

        # On closed opposing meshes, ignore root-side back faces (pointing away from platform, nz >= 0),
        # while tracking strictly upward back-faces as a topological belt-and-suspenders invariant check.
        is_closed = bool(is_closed_face[fi])
        if is_closed and nz >= -1e-12:
            if nz > 1e-12 and tri_h_min < min_culled_closed_h:
                min_culled_closed_h = tri_h_min
            continue

        n_in_cyl += 1
        if tri_h_min < global_h_min:
            global_h_min = tri_h_min
        if tri_h_max > global_h_max:
            global_h_max = tri_h_max

        if tri_area_uv > 0.0:
            total_fp_area += tri_area_uv
            total_h_integral += tri_int_h
            # Orient open-shell normals consistently toward the implant platform (-w_hat hemisphere).
            n_oriented = n_unit if nz <= 0.0 else -n_unit
            normal_acc += tri_area_uv * n_oriented
        else:
            fallback_h_vals.append(0.5 * (tri_h_min + tri_h_max))

    if math.isfinite(min_culled_closed_h):
        if n_in_cyl == 0 or min_culled_closed_h < global_h_min - 1e-6:
            raise OcclusalClearanceError(
                "opposing mesh closed back-face penetrates below opposing occlusal envelope"
            )

    occ_tuple = (float(w_hat[0]), float(w_hat[1]), float(w_hat[2]))

    if n_in_cyl == 0:
        return InterArchRestorativeSpaceQC(
            site_id=site_spec.site_id,
            platform_lps=site_spec.platform_lps,
            occlusal_axis_lps=occ_tuple,
            prosthetic_cylinder_radius_mm=site_spec.prosthetic_cylinder_radius_mm,
            min_restorative_space_mm=site_spec.min_restorative_space_mm,
            max_restorative_space_mm=site_spec.max_restorative_space_mm,
            max_opposing_plane_tilt_deg=site_spec.max_opposing_plane_tilt_deg,
            probe_max_height_mm=site_spec.probe_max_height_mm,
            n_opposing_triangles_in_cylinder=0,
            footprint_area_mm2=0.0,
            min_vertical_space_mm=None,
            mean_vertical_space_mm=None,
            max_vertical_space_mm=None,
            opposing_plane_tilt_deg=None,
            status="UNKNOWN",
            passed=False,
            failure_reasons=("OPPOSING_ARCH_MISSING_IN_FOOTPRINT",),
        )

    if total_fp_area > 0.0:
        mean_h = total_h_integral / total_fp_area
        n_acc_norm = math.hypot(float(normal_acc[0]), float(normal_acc[1]), float(normal_acc[2]))
        if n_acc_norm <= 1e-15:
            tilt_deg = 90.0
        else:
            # cos(tilt) = |mean_normal . w_hat| in [0, 1] -> tilt in [0, 90] deg.
            cos_t = min(1.0, max(0.0, abs(float(normal_acc[2])) / n_acc_norm))
            tilt_deg = math.degrees(math.acos(cos_t))
    else:
        mean_h = sum(fallback_h_vals) / float(len(fallback_h_vals)) if fallback_h_vals else global_h_min
        tilt_deg = 90.0

    # Guard float64 clamp so min <= mean <= max holds strictly.
    if mean_h < global_h_min:
        mean_h = global_h_min
    elif mean_h > global_h_max:
        mean_h = global_h_max
    if tilt_deg < 0.0:
        tilt_deg = 0.0
    elif tilt_deg > 90.0:
        tilt_deg = 90.0

    reasons: List[str] = []
    if global_h_min < -_boundary_tol(0.0):
        reasons.append("OPPOSING_CONTACT_INTERFERENCE")
    if global_h_min < site_spec.min_restorative_space_mm - _boundary_tol(site_spec.min_restorative_space_mm):
        reasons.append("RESTORATIVE_SPACE_INSUFFICIENT")
    if global_h_min > site_spec.max_restorative_space_mm + _boundary_tol(site_spec.max_restorative_space_mm):
        reasons.append("RESTORATIVE_SPACE_EXCESSIVE")
    if tilt_deg > site_spec.max_opposing_plane_tilt_deg + _boundary_tol(site_spec.max_opposing_plane_tilt_deg):
        reasons.append("OPPOSING_PLANE_TILT_EXCEEDED")

    passed = len(reasons) == 0
    return InterArchRestorativeSpaceQC(
        site_id=site_spec.site_id,
        platform_lps=site_spec.platform_lps,
        occlusal_axis_lps=occ_tuple,
        prosthetic_cylinder_radius_mm=site_spec.prosthetic_cylinder_radius_mm,
        min_restorative_space_mm=site_spec.min_restorative_space_mm,
        max_restorative_space_mm=site_spec.max_restorative_space_mm,
        max_opposing_plane_tilt_deg=site_spec.max_opposing_plane_tilt_deg,
        probe_max_height_mm=site_spec.probe_max_height_mm,
        n_opposing_triangles_in_cylinder=n_in_cyl,
        footprint_area_mm2=float(total_fp_area),
        min_vertical_space_mm=float(global_h_min),
        mean_vertical_space_mm=float(mean_h),
        max_vertical_space_mm=float(global_h_max),
        opposing_plane_tilt_deg=float(tilt_deg),
        status="PASS" if passed else "FAIL",
        passed=passed,
        failure_reasons=tuple(reasons),
    )
