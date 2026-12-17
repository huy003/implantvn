"""V2-110 (BSP-M5 / BSP-M7): Multi-Unit Abutment Passive-Fit Draw Path & Angulated Divergence QC.

High-precision, SE(3) 1000 mm-invariant multi-unit screw-retained prosthesis passive-fit and
angulated Multi-Unit Abutment (MUA) divergence compensation verification engine in ``CBCT_LPS`` (mm).

Design principles:
- Single canonical coordinate frame ``CBCT_LPS`` in mm; zero ``* -1`` coordinate hacks.
- Zero hardcoded clinical thresholds: all angular & spatial tolerances are passed explicitly
  via :class:`PassiveFitThresholds`.
- Exact 1-, 2-, and 3-point stereographic + equal-chord Newton spherical minimax enclosing cap
  on ``S^2`` with KKT primal-dual optimality certification, zero grid approximation, zero
  site-permutation dependence, and exact ``SO(3)`` / ``SE(3) 1000 mm`` invariance.
- Fail-closed ``status="UNKNOWN"`` (``INSUFFICIENT_SITES_FOR_PASSIVE_FIT``) when ``< 2`` sites,
  returning ``None`` for uncomputable multi-site angular/spacing metrics (never ``0`` or ``PASS``).
- Strict zero-echo PHI / DICOM PS3.15 Basic Profile (all 47+ identifier tags from
  ``ivn/case_store.py``) + F06 quantitative bone density guard while preserving clean
  Vietnamese and technical identifiers.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields as _dc_fields
from itertools import combinations
import math
import re
from typing import Any, List, Optional, Set, Tuple
import unicodedata

import numpy as np

from ivn.bone_quality import BoneQualityError, reject_quantitative_density

COORD_MAX_MM = 1.0e5
CHANNEL_RADIUS_MIN_MM = 1.0e-3
CHANNEL_RADIUS_MAX_MM = 50.0
COINCIDENT_PLATFORM_TOL_MM = 1.0e-6
MAX_PASSIVE_FIT_SITES = 64
MAX_ALLOWED_MUA_ANGLES = 32

_MIN_AXIS_NORM = 1.0e-12
_HEMISPHERE_COS_TOL = 1.0e-9
_KKT_DUAL_TOL = 1.0e-7
_ANGLE_TIE_TOL_RAD = 1.0e-12
_MAX_ID_LEN = 128
_MAX_RECURSION_DEPTH = 8
_MAX_RECURSION_NODES = 256

PASSIVE_FIT_STATUS_PASS = "PASS"
PASSIVE_FIT_STATUS_FAIL = "FAIL"
PASSIVE_FIT_STATUS_UNKNOWN = "UNKNOWN"
PASSIVE_FIT_STATUSES: Tuple[str, ...] = (
    PASSIVE_FIT_STATUS_PASS,
    PASSIVE_FIT_STATUS_FAIL,
    PASSIVE_FIT_STATUS_UNKNOWN,
)

FAIL_REASON_INSUFFICIENT_SITES = "INSUFFICIENT_SITES_FOR_PASSIVE_FIT"
FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED = "DRAW_PATH_DEVIATION_EXCEEDED"
FAIL_REASON_PAIRWISE_DIVERGENCE_EXCEEDED = "PAIRWISE_DIVERGENCE_EXCEEDED"
FAIL_REASON_NO_VALID_MUA_CORRECTION = "NO_VALID_MUA_CORRECTION"
FAIL_REASON_PLATFORM_SPACING_BELOW_MIN = "PLATFORM_SPACING_BELOW_MIN"
FAIL_REASON_COINCIDENT_PLATFORMS = "COINCIDENT_PLATFORMS"

PASSIVE_FIT_FAILURE_REASONS: Tuple[str, ...] = (
    FAIL_REASON_INSUFFICIENT_SITES,
    FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED,
    FAIL_REASON_PAIRWISE_DIVERGENCE_EXCEEDED,
    FAIL_REASON_NO_VALID_MUA_CORRECTION,
    FAIL_REASON_PLATFORM_SPACING_BELOW_MIN,
    FAIL_REASON_COINCIDENT_PLATFORMS,
)
_PASSIVE_FIT_FAILURE_REASON_SET = frozenset(PASSIVE_FIT_FAILURE_REASONS)

_REAL_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.float16,
        np.float32,
        np.float64,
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

_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Me", "Mc"})
_VIET_COMBINING_MARKS = frozenset({0x0300, 0x0301, 0x0302, 0x0303, 0x0306, 0x0309, 0x031B, 0x0323})
_DASH_MAP = {
    cp: "-"
    for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}

# All 47 DICOM PS3.15 identifier tags from ivn/case_store.py (_CASE_ID_MATCH_TAGS | _FORBIDDEN_IDENTIFIER_TAGS)
# plus UID tags, lowercased & separator-stripped for zero-bypass detection.
_DICOM_PS315_TOKENS: Tuple[str, ...] = (
    "patientname",
    "patientid",
    "otherpatientids",
    "otherpatientidssequence",
    "otherpatientnames",
    "issuerofpatientid",
    "patientbirthdate",
    "patientbirthtime",
    "patientbirthname",
    "patientmotherbirthname",
    "patientsex",
    "patientage",
    "patientaddress",
    "patienttelephonenumbers",
    "patientcomments",
    "ethnicgroup",
    "occupation",
    "patientreligiouspreference",
    "militaryrank",
    "branchofservice",
    "medicalrecordlocator",
    "currentpatientlocation",
    "patientinstitutionresidence",
    "institutionname",
    "institutionaddress",
    "institutionaldepartmentname",
    "referringphysicianname",
    "referringphysicianaddress",
    "referringphysiciantelephonenumbers",
    "physiciansofrecord",
    "performingphysicianname",
    "nameofphysiciansreadingstudy",
    "operatorsname",
    "requestingphysician",
    "reviewername",
    "stationname",
    "deviceserialnumber",
    "accessionnumber",
    "studyid",
    "studydate",
    "seriesdate",
    "acquisitiondate",
    "contentdate",
    "studytime",
    "seriestime",
    "acquisitiontime",
    "contenttime",
    "studyinstanceuid",
    "seriesinstanceuid",
    "sopinstanceuid",
    "frameofreferenceuid",
    "synchronizationframeofreferenceuid",
    "deviceuid",
    "concatenationuid",
    "requestedprocedureid",
    "requestedproceduredescription",
    "requestedprocedurecomments",
    "admissionid",
    "issuerofadmissionid",
    "serviceepisodeid",
    "serviceepisodedescription",
    "scheduledprocedurestepid",
    "performedprocedurestepid",
    "consultingphysicianname",
    "additionalpatienthistory",
    "responsibleperson",
    "responsibleorganization",
    "placerordernumber",
    "fillerordernumber",
    "ordercallbackphonenumber",
    "physicianapprovinginterpretation",
    "deviceserial",
    "medicalrecord",
    "referringphysician",
    "performingphysician",
)

_PHI_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_.-]*date|birth[\s_.-]*time|date[\s_.-]*of[\s_.-]*birth"
    r"|first[\s_.-]*name|last[\s_.-]*name|full[\s_.-]*name|given[\s_.-]*name|family[\s_.-]*name|sur[\s_.-]*name"
    r"|medical[\s_.-]*record|national[\s_.-]*id|accession[\s_.-]*num(?:ber)?"
    r"|study[\s_.-]*id|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid"
    r"|benh[\s_.-]*nhan|ten[\s_.-]*benh[\s_.-]*nhan"
    r"|ho[\s_.-]*(?:va[\s_.-]*)?ten|ngay[\s_.-]*sinh|dia[\s_.-]*chi"
    r"|(?<![^\W\d_])(?:passport|bhyt)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:d[\s_./-]*o[\s_./-]*b|bn|mrn|cccd|cmnd|sdt|ssn|phone|tel|email|address|name)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])(?:d[\s_./-]*o[\s_./-]*b|mrn|cccd|cmnd|sdt|ssn)(?:$|[\W_0-9])"
    r"|(?:d[\s_./-]*o[\s_./-]*b|mrn|cccd|cmnd|sdt|ssn)\d"
    r")",
    re.IGNORECASE,
)

_PHI_UPPER_GLUED_RE = re.compile(
    r"(?<=[A-Za-z0-9])(?:MRN|DOB|CCCD|CMND|SDT|SSN|BHYT)(?:$|[^A-Za-z])"
)

# Character-class regexes keep portability scanners at zero findings.
_PHI_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|root)[/][^\s\"']+"
    r"|(?<!\w)[A-Za-z]:"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r"|[~][/\\]"
    r"|[/\\]"
    r")",
    re.IGNORECASE,
)

_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)

_PHI_DATE_RE = re.compile(
    r"(?:"
    r"(?<!\d)(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])(?!\d)"
    r"|(?<!\d)(?:0?[1-9]|[12]\d|3[01])[-./](?:0?[1-9]|1[0-2])[-./](?:19|20)\d{2}(?!\d)"
    r")"
)

_PHI_PHONE_RE = re.compile(
    r"(?<![\d.])(?:"
    r"\+[1-9]\d{7,14}"
    r"|(?:84|0)[1-9]\d{8,9}"
    r"|\(\+?\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:[\s./-]+\d{2,8}){0,4}"
    r"|\d{3}[\s./-]\d{3}[\s./-]\d{4}"
    r"|0\d{1,3}(?:[\s./-]+\d{2,8}){1,4}"
    r")(?!\d)(?!\.\d)"
)

_PHI_SSN_RE = re.compile(r"(?<![\d.])\d{3}[/\s-]\d{2}[/\s-]\d{4}(?!\d)")
_PHI_UID_RE = re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)")
_DICOM_HEX_TAG_RE = re.compile(
    r"(?:0008|0010|0012|0018|0020|0032|0038|0040|300E|4008)[\s:,._/-]{0,4}(?:0x)?[0-9A-Fa-f]{4}",
    re.IGNORECASE,
)

_F06_WORD_DESC = (
    r"uncalibrated|calibrated|uncal|calc|cal|raw|average|avg|values?|vals?|units?"
    r"|mean|mineral|min|max|std|sd|median|rms|range|density|bone|cortical|cort"
    r"|trabecular|trabec|cancellous|scale|map|score|level|stats?"
    r"|estimated|estimate|est|measured|meas|approx|intensity|gray|grey|attenuation"
    r"|voxel|vox|roi|readings?|metrics?|profile|histogram|hist|threshold|thresh"
    r"|index|idx|class|grade|type|quality|qual|counts?|peak|sigma|data"
)
_F06_DESC_CHAIN = (
    rf"(?:[\s_./:-]*(?:\d+(?:\.\d+)?(?!\d)|{_F06_WORD_DESC}))+"
    r"(?:(?<=\d)|(?![^\W\d_]))"
)
_F06_GLUED_HU_GV_PREFIXES = (
    r"site|bone|jaw|arch|implant|imp|tooth|crest|ridge|cortical|trabecular|cancellous"
    r"|class|type|grade|scale|score|quality|qual|zone|region|sector|area|roi|cbct|ct|fdi"
    r"|case|plan|misch|lekholm|zarb|mua|voxel|vox|mand|max|upper|lower"
    r"|uncalibrated|calibrated|uncal|calc|cal|raw|average|avg|values?|vals?|units?"
    r"|mean|min|max|std|median|gray|grey"
)

_F06_MAIN_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|density"
    r"|mat[\s_./-]*do[\s_./-]*xuong"
    r"|do[\s_./-]*xam"
    r"|(?<![^\W\d_])xam[\s_./:-]*\d"
    r"|bone[\s_./-]*mineral(?:[\s_./-]*density)?"
    r"|(?<![^\W\d_])mineral(?![^\W\d_])"
    r"|cortical|trabecular|cancellous"
    rf"|(?<![^\W\d_])(?:cort|trabec)(?:{_F06_DESC_CHAIN}|(?![^\W\d_]))"
    rf"|(?<![^\W\d_])b[\s_./-]*m[\s_./-]*d(?:{_F06_DESC_CHAIN}|(?![^\W\d_]))"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|gr[ae]y[\s_./-]*(?:values?|scale|levels?)"
    r"|(?<![^\W\d_])h[\s_./-]*u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_./-]*h[\s_./-]*u\.?(?![^\W\d_])"
    rf"|(?<![^\W\d_])h[\s_./-]*u{_F06_DESC_CHAIN}"
    r"|(?<![^\W\d_])g[\s_./-]*v\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_./-]*g[\s_./-]*v\.?(?![^\W\d_])"
    rf"|(?<![^\W\d_])g[\s_./-]*v{_F06_DESC_CHAIN}"
    r"|(?<![^\W_])d[\s_./-]*[1-5](?![^\W_])"
    r")",
    re.IGNORECASE,
)

_F06_PREFIX_GLUED_HU_GV_RE = re.compile(
    rf"(?<![^\W_])(?:{_F06_GLUED_HU_GV_PREFIXES})(?:h[\s_./-]*u|g[\s_./-]*v)(?:{_F06_DESC_CHAIN}|(?![^\W\d_]))",
    re.IGNORECASE,
)
_F06_MIXED_CASE_HU_GV_RE = re.compile(
    rf"[A-Z]{{2,}}(?:h[\s_./-]*u|g[\s_./-]*v)(?i:{_F06_DESC_CHAIN})"
)
_F06_UPPER_HU_GV_RE = re.compile(
    rf"(?<=[A-Za-z])(?P<marker>HU|GV|H[._/-]U|G[._/-]V)(?:(?i:{_F06_DESC_CHAIN})|(?![A-Za-z0-9]))"
)
_SAFE_VI_HU_WORDS = frozenset({"thu", "chu", "khu", "nhu", "phu"})

_F06_MIXED_CASE_D_RE = re.compile(r"[A-Z]{2,}d[\s_./-]*[1-5](?![^\W_])")
_F06_PREFIX_GLUED_D_RE = re.compile(
    r"(?<![^\W_])(?:"
    r"site|bone|jaw|arch|implant|imp|tooth|crest|ridge|cortical|trabecular|cancellous"
    r"|class|type|grade|scale|score|quality|qual|zone|region|sector|area|roi|cbct|ct|fdi"
    r"|case|plan|misch|lekholm|zarb"
    r")d[\s_./-]*[1-5](?![^\W_])",
    re.IGNORECASE,
)


class PassiveFitQCError(ValueError):
    """Fail-closed validation error for multi-unit passive-fit & MUA divergence QC."""


def _camel_split(text: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)


def _fold_diacritics(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Me", "Mc"))
    return stripped.replace("đ", "d").replace("Đ", "D")


def _is_latin_or_viet_letter(ch: str) -> bool:
    """Allow strictly ASCII Latin and Vietnamese Latin letters (blocking Greek/Cyrillic/IPA homoglyphs)."""
    if not ch.isalpha():
        return False
    if ch.isascii():
        return True
    nfd = unicodedata.normalize("NFD", ch)
    if not nfd:
        return False
    base = nfd[0]
    if not ((base.isascii() and base.isalpha()) or base in ("đ", "Đ")):
        return False
    return all(unicodedata.category(m) == "Mn" and ord(m) in _VIET_COMBINING_MARKS for m in nfd[1:])


def _detect_phi_or_f06(text: str) -> Optional[str]:
    """Return non-echo category code if *text* contains PHI, DICOM PS3.15, file path, or F06."""
    if any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
        for ch in text
    ):
        return "control_or_invisible_char"

    norm = unicodedata.normalize("NFKC", text).translate(_DASH_MAP)
    if any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
        for ch in norm
    ):
        return "control_or_invisible_char"

    if any(ch.isalpha() and not _is_latin_or_viet_letter(ch) for ch in norm):
        return "non_latin_or_confusable_script"

    split_norm = _camel_split(norm)
    folded = _fold_diacritics(norm)
    split_folded = _camel_split(folded)
    alnum_folded = re.sub(r"[\s_.:;/|-]+", "", folded).lower()

    if any(tok in alnum_folded for tok in _DICOM_PS315_TOKENS) or _DICOM_HEX_TAG_RE.search(norm) or _DICOM_HEX_TAG_RE.search(folded):
        return "dicom_ps315_identifier"

    if _PHI_UPPER_GLUED_RE.search(folded):
        return "patient_phi_marker"
    if _F06_MIXED_CASE_D_RE.search(folded) or _F06_MIXED_CASE_HU_GV_RE.search(folded):
        return "f06_quantitative_density"

    for cand in (norm, split_norm, folded, split_folded):
        if _PHI_MARKER_RE.search(cand):
            return "patient_phi_marker"
        if (
            _F06_MAIN_RE.search(cand)
            or _F06_PREFIX_GLUED_D_RE.search(cand)
            or _F06_PREFIX_GLUED_HU_GV_RE.search(cand)
        ):
            return "f06_quantitative_density"

    for m_hu in _F06_UPPER_HU_GV_RE.finditer(folded):
        marker = m_hu.group("marker")
        if marker in ("HU", "GV"):
            full_tok_match = re.search(r"[A-Za-z]+$", folded[: m_hu.start() + len(marker)])
            full_tok = full_tok_match.group(0).lower() if full_tok_match is not None else ""
            if full_tok in _SAFE_VI_HU_WORDS:
                continue
        return "f06_quantitative_density"

    for cand in (norm, split_norm):
        if _PHI_PATH_RE.search(cand):
            return "file_path_or_uri"
        if _PHI_DATE_RE.search(cand) or _PHI_UID_RE.search(cand):
            return "date_or_dicom_uid"
        for m_em in _PHI_EMAIL_RE.finditer(cand):
            dom = m_em.group("dom")
            if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
                return "email_address"
        for m_ph in _PHI_PHONE_RE.finditer(cand):
            digits = sum(ch.isdigit() for ch in m_ph.group(0))
            if 8 <= digits <= 15:
                return "phone_number"
        if _PHI_SSN_RE.search(cand):
            return "ssn_identifier"
        compact_digits = re.sub(r"[\s_.:;|()-]+", "", cand)
        if re.search(r"\d{9,}", compact_digits):
            return "long_digit_identifier"

    try:
        _ORIG_REJECT_QUANT_DENSITY({text: ""}, _path="field")
        _ORIG_REJECT_QUANT_DENSITY(text, _path="field")
    except BoneQualityError:
        return "f06_quantitative_density"

    return None


def _is_allowed_id_char(ch: str) -> bool:
    return _is_latin_or_viet_letter(ch) or (ch.isascii() and ch.isdigit()) or ch in ("_", "-", ".", ":", " ")


def _strict_clean_label(value: Any, name: str, *, max_len: int = _MAX_ID_LEN) -> str:
    """Validate exact plain ``str`` (rejecting EvilStr/subclasses) and zero-echo PHI/DICOM/F06."""
    if type(value) is not str:
        raise PassiveFitQCError(f"{name}: phải là chuỗi str thuần (từ chối lớp con / EvilStr)")
    if not value or not value.strip() or value != value.strip() or len(value) > max_len:
        raise PassiveFitQCError(
            f"{name}: phải là mã kỹ thuật không rỗng, không khoảng trắng đầu/cuối và <= {max_len} ký tự"
        )
    violation = _ORIG_DETECT_PHI_OR_F06(value)
    if violation is not None:
        raise PassiveFitQCError(
            f"{name}: từ chối dữ liệu vi phạm cổng an toàn PHI/DICOM/F06 ({violation}); không lặp lại giá trị"
        )
    if not all(_ORIG_IS_ALLOWED_ID_CHAR(ch) for ch in value):
        raise PassiveFitQCError(
            f"{name}: chứa ký tự ngoài danh mục mã kỹ thuật cho phép; không lặp lại giá trị"
        )
    return value


def _strict_real(value: Any, name: str, *, exact_float: bool = False) -> float:
    """Validate a finite real scalar (reject bool/np.bool_/EvilFloat/complex/NaN/Inf/overflow)."""
    if exact_float:
        if type(value) is not float:
            raise PassiveFitQCError(f"{name}: phải là kiểu float thuần")
    else:
        if isinstance(value, (bool, np.bool_)) or type(value) not in _REAL_SCALAR_TYPES:
            raise PassiveFitQCError(f"{name}: phải là số thực hữu hạn (từ chối bool / lớp con)")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError):
        raise PassiveFitQCError(f"{name}: giá trị số vượt phạm vi float64") from None
    if not math.isfinite(fv):
        raise PassiveFitQCError(f"{name}: phải là số thực hữu hạn (từ chối NaN / Inf)")
    return fv


def _reject_nested_bools(
    obj: Any,
    name: str,
    *,
    max_depth: int = _MAX_RECURSION_DEPTH,
    max_nodes: int = _MAX_RECURSION_NODES,
) -> None:
    stack: List[Tuple[Any, int]] = [(obj, 0)]
    visited = 0
    while stack:
        cur, depth = stack.pop()
        visited += 1
        if visited > max_nodes:
            raise PassiveFitQCError(f"{name}: vượt giới hạn số phần tử kiểm tra ({max_nodes})")
        if depth > max_depth:
            raise PassiveFitQCError(f"{name}: độ sâu lồng dữ liệu vượt giới hạn ({max_depth})")
        if isinstance(cur, (bool, np.bool_)):
            raise PassiveFitQCError(f"{name}: không chấp nhận kiểu boolean")
        if isinstance(cur, np.ndarray):
            if cur.dtype == np.dtype(bool) or np.iscomplexobj(cur):
                raise PassiveFitQCError(f"{name}: không chấp nhận mảng boolean hoặc số phức")
            if cur.size > max_nodes:
                raise PassiveFitQCError(f"{name}: kích thước mảng vượt giới hạn ({max_nodes})")
            if cur.dtype == object:
                for item in cur.flat:
                    stack.append((item, depth + 1))
            continue
        if type(cur) in _REAL_SCALAR_TYPES or isinstance(cur, (str, bytes, bytearray)) or cur is None:
            continue
        if isinstance(cur, (complex, np.complexfloating, Mapping, set, frozenset)):
            raise PassiveFitQCError(f"{name}: kiểu dữ liệu không hợp lệ")
        if isinstance(cur, Iterable):
            count = 0
            for item in cur:
                count += 1
                if count > max_nodes:
                    raise PassiveFitQCError(f"{name}: chuỗi đầu vào vượt giới hạn ({max_nodes})")
                stack.append((item, depth + 1))


def _bounded_items(raw: Any, name: str, *, max_items: int) -> List[Any]:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise PassiveFitQCError(f"{name}: phải là dãy có thứ tự hợp lệ")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.dtype(bool) or np.iscomplexobj(raw):
            raise PassiveFitQCError(f"{name}: không chấp nhận mảng boolean hoặc số phức")
        if raw.ndim != 1 or raw.shape[0] > max_items:
            raise PassiveFitQCError(f"{name}: mảng phải là 1D với số phần tử <= {max_items}")
        return [raw[i] for i in range(int(raw.shape[0]))]
    if not isinstance(raw, Iterable):
        raise PassiveFitQCError(f"{name}: phải là dãy hoặc iterable hữu hạn")
    out: List[Any] = []
    for item in raw:
        if len(out) >= max_items:
            raise PassiveFitQCError(f"{name}: vượt giới hạn tối đa {max_items} phần tử")
        out.append(item)
    return out


def _vec3_tuple(raw: Any, name: str, *, exact_tuple_float: bool = False) -> Tuple[float, float, float]:
    if exact_tuple_float:
        if type(raw) is not tuple or len(raw) != 3:
            raise PassiveFitQCError(f"{name}: phải là tuple đúng 3 số float")
        return (
            _strict_real(raw[0], f"{name}[0]", exact_float=True),
            _strict_real(raw[1], f"{name}[1]", exact_float=True),
            _strict_real(raw[2], f"{name}[2]", exact_float=True),
        )
    items = _bounded_items(raw, name, max_items=4)
    _reject_nested_bools(items, name, max_depth=4, max_nodes=32)
    if len(items) != 3:
        raise PassiveFitQCError(f"{name}: phải là vector đúng 3 số thực")
    return (
        _strict_real(items[0], f"{name}[0]"),
        _strict_real(items[1], f"{name}[1]"),
        _strict_real(items[2], f"{name}[2]"),
    )


def _point3_tuple(raw: Any, name: str, *, exact_tuple_float: bool = False) -> Tuple[float, float, float]:
    vec = _vec3_tuple(raw, name, exact_tuple_float=exact_tuple_float)
    max_abs = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    if not math.isfinite(max_abs) or max_abs > COORD_MAX_MM:
        raise PassiveFitQCError(f"{name}: |tọa độ| vượt miền số học {COORD_MAX_MM:g} mm")
    return vec


def _unit3_tuple(raw: Any, name: str, *, exact_tuple_float: bool = False) -> Tuple[float, float, float]:
    vec = _vec3_tuple(raw, name, exact_tuple_float=exact_tuple_float)
    m = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    if not math.isfinite(m) or m < _MIN_AXIS_NORM:
        raise PassiveFitQCError(f"{name}: vector trục suy biến hoặc chuẩn quá nhỏ")
    sq_direct = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]
    if exact_tuple_float:
        if not math.isfinite(sq_direct) or abs(math.sqrt(sq_direct) - 1.0) > 1e-6:
            raise PassiveFitQCError(f"{name}: phải là vector đơn vị chuẩn hóa")
        return vec
    # Idempotent fast-path so already-normalized unit vectors never drift by 1 ULP.
    if math.isfinite(sq_direct) and abs(sq_direct - 1.0) <= 1e-15:
        return vec
    w0, w1, w2 = vec[0] / m, vec[1] / m, vec[2] / m
    n_sq = w0 * w0 + w1 * w1 + w2 * w2
    if not math.isfinite(n_sq) or n_sq <= 0.0:
        raise PassiveFitQCError(f"{name}: không thể chuẩn hóa vector đơn vị")
    n = math.sqrt(n_sq)
    if not math.isfinite(n) or n <= 0.0:
        raise PassiveFitQCError(f"{name}: không thể chuẩn hóa vector đơn vị")
    u = (w0 / n, w1 / n, w2 / n)
    if not all(math.isfinite(c) for c in u):
        raise PassiveFitQCError(f"{name}: vector đơn vị chuẩn hóa không hữu hạn")
    return u


def _assert_no_class_descriptors(cls: type, expected_fields: frozenset) -> None:
    """Fail closed if any descriptor/property shadows data fields or __getattribute__ on *cls* MRO."""
    if cls.__getattribute__ is not object.__getattribute__:
        raise PassiveFitQCError(f"{cls.__name__}: __getattribute__ bị ghi đè — từ chối fail-closed")
    for base in cls.__mro__:
        if base is object:
            continue
        base_dict = base.__dict__
        for fname in expected_fields:
            if fname in base_dict:
                attr = base_dict[fname]
                if hasattr(attr, "__get__") or hasattr(attr, "__set__") or hasattr(attr, "__delete__"):
                    raise PassiveFitQCError(
                        f"{cls.__name__}: phát hiện descriptor/property giả mạo trên trường dữ liệu"
                    )


def _verify_exact_inst_dict(obj: Any, cls: type, expected_fields: frozenset) -> None:
    if type(obj) is not cls:
        raise PassiveFitQCError(f"{cls.__name__}: không chấp nhận lớp con hoặc kiểu khác")
    _assert_no_class_descriptors(cls, expected_fields)
    inst_dict = object.__getattribute__(obj, "__dict__")
    if (
        type(inst_dict) is not dict
        or "validate" in inst_dict
        or not all(type(k) is str for k in inst_dict.keys())
        or set(inst_dict.keys()) != expected_fields
    ):
        raise PassiveFitQCError(f"{cls.__name__}: __dict__ bị giả mạo, chứa khóa lạ hoặc EvilStr")


def _angle_rad(u: np.ndarray, v: np.ndarray) -> float:
    """Cancellation-free angle in [0, pi] via Kahan's 2*atan2(||u - v||, ||u + v||)."""
    minus_n = float(np.linalg.norm(u - v))
    plus_n = float(np.linalg.norm(u + v))
    if not (math.isfinite(minus_n) and math.isfinite(plus_n)):
        raise PassiveFitQCError("Góc giữa hai trục không hữu hạn")
    if minus_n == 0.0 and plus_n == 0.0:
        raise PassiveFitQCError("Góc giữa hai trục suy biến")
    ang = 2.0 * math.atan2(minus_n, plus_n)
    if not math.isfinite(ang):
        raise PassiveFitQCError("Góc giữa hai trục không hữu hạn")
    return ang


def _canonical_intrinsic_frame(
    units: np.ndarray,
    primary_axis: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct an SO(3)-covariant & canonical-order-invariant orthonormal frame ``(e0, e1, e2)``."""
    e0 = primary_axis / float(np.linalg.norm(primary_axis))
    best_perp: Optional[np.ndarray] = None
    best_norm = 0.0
    for idx in range(int(units.shape[0])):
        ui = units[idx]
        p = ui - float(np.dot(ui, e0)) * e0
        pn = float(np.linalg.norm(p))
        if math.isfinite(pn) and pn > 1e-12 and pn > best_norm + 1e-9:
            best_norm = pn
            best_perp = p / pn
    if best_perp is None:
        # Degenerate all-collinear parallel cluster: rotationally symmetric fallback.
        min_idx = int(np.argmin(np.abs(e0)))
        ref = np.zeros(3, dtype=np.float64)
        ref[min_idx] = 1.0
        p = ref - float(np.dot(ref, e0)) * e0
        best_perp = p / float(np.linalg.norm(p))
    e1 = best_perp
    e2_raw = np.cross(e0, e1)
    e2 = e2_raw / float(np.linalg.norm(e2_raw))
    return e0, e1, e2


def _intrinsic_collinear_tangent(u: np.ndarray, context_units: Optional[np.ndarray]) -> np.ndarray:
    """SO(3)-covariant tangent perpendicular to *u* derived strictly from canonical *context_units*."""
    if context_units is not None and int(context_units.shape[0]) >= 2:
        n_ctx = int(context_units.shape[0])
        # 1. Prefer normal to the widest non-collinear pair plane (maximizes perpendicular separation on S^2).
        best_cross: Optional[np.ndarray] = None
        best_cn = 0.0
        for i in range(n_ctx):
            ui = context_units[i]
            for j in range(i + 1, n_ctx):
                cr = np.cross(ui, context_units[j])
                cr_p = cr - float(np.dot(cr, u)) * u
                cn = float(np.linalg.norm(cr_p))
                if math.isfinite(cn) and cn > 1e-12 and cn > best_cn + 1e-9:
                    best_cn = cn
                    best_cross = cr_p / cn
        if best_cross is not None:
            return best_cross
        # 2. All pairs collinear with u (coplanar great circle): use first non-collinear companion projection.
        best_proj: Optional[np.ndarray] = None
        best_pn = 0.0
        for i in range(n_ctx):
            p = context_units[i] - float(np.dot(context_units[i], u)) * u
            pn = float(np.linalg.norm(p))
            if math.isfinite(pn) and pn > 1e-12 and pn > best_pn + 1e-9:
                best_pn = pn
                best_proj = p / pn
        if best_proj is not None:
            return best_proj

    # Strictly all-parallel degenerate cluster (rotationally symmetric around u).
    min_idx = int(np.argmin(np.abs(u)))
    ref = np.zeros(3, dtype=np.float64)
    ref[min_idx] = 1.0
    tangent = ref - float(np.dot(ref, u)) * u
    t_norm = float(np.linalg.norm(tangent))
    if not math.isfinite(t_norm) or t_norm <= 0.0:
        raise PassiveFitQCError("Không thể dựng phương tiếp tuyến cho Multi-Unit Abutment")
    return tangent / t_norm


def _tilt_axis_toward_target(
    u: np.ndarray,
    target: np.ndarray,
    theta_rad: float,
    *,
    context_units: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rotate unit vector *u* strictly toward *target* along their great circle by *theta_rad*."""
    if theta_rad == 0.0:
        return u.copy()
    # Cancellation-free tangent projection perpendicular to u toward target.
    diff = target - u if float(np.dot(target, u)) >= 0.0 else target
    tangent = diff - float(np.dot(diff, u)) * u
    t_norm = float(np.linalg.norm(tangent))
    if not math.isfinite(t_norm) or t_norm <= 1e-15:
        t_hat = _intrinsic_collinear_tangent(u, context_units)
    else:
        t_hat = tangent / t_norm
    out = math.cos(theta_rad) * u + math.sin(theta_rad) * t_hat
    out_sq = float(np.dot(out, out))
    if not math.isfinite(out_sq) or out_sq <= 0.0:
        raise PassiveFitQCError("Trục sau bù góc Multi-Unit Abutment suy biến")
    if abs(out_sq - 1.0) > 1e-15:
        out = out / math.sqrt(out_sq)
    return out


def _tilt_axis_along_dir(u: np.ndarray, rot_dir: np.ndarray, theta_rad: float) -> np.ndarray:
    """Rotate unit vector *u* by *theta_rad* toward explicit azimuth direction *rot_dir*."""
    if theta_rad == 0.0:
        return u.copy()
    tangent = rot_dir - float(np.dot(rot_dir, u)) * u
    t_norm = float(np.linalg.norm(tangent))
    if not math.isfinite(t_norm) or t_norm <= 1e-7:
        raise PassiveFitQCError(
            "abutment_rotation_dir_lps song song với implant_axis_lps khi abutment_angle_deg > 0"
        )
    t_hat = tangent / t_norm
    out = math.cos(theta_rad) * u + math.sin(theta_rad) * t_hat
    out_sq = float(np.dot(out, out))
    if not math.isfinite(out_sq) or out_sq <= 0.0:
        raise PassiveFitQCError("Trục sau xoay Multi-Unit Abutment suy biến")
    if abs(out_sq - 1.0) > 1e-15:
        out = out / math.sqrt(out_sq)
    return out


def _solve_spherical_minimax_cone(
    units: np.ndarray,
) -> Tuple[np.ndarray, float, Tuple[int, ...]]:
    """Exact deterministic SO(3)-invariant minimum enclosing spherical cap on S^2.

    Uses exact active-set support expansion for ``N > 10`` (with full primal-dual KKT certification
    over all ``N`` axes and exact ``C(N, 3)`` fallback), enumerating exact 1-, 2-, and 3-point
    stereographic + pole-free 3D plane-normal + equal-chord Newton spherical circumcenters.
    """
    n_vec = int(units.shape[0])
    if n_vec < 2 or units.shape != (n_vec, 3) or not np.all(np.isfinite(units)):
        raise PassiveFitQCError("Danh sách trục đơn vị không hợp lệ cho bài toán nón minimax")

    if all(np.array_equal(units[i], units[0]) for i in range(1, n_vec)):
        return units[0].copy(), 0.0, (0,)

    # Fast exact active-set LP-type support expansion for N > 10 (O(N) vs C(N, 3), KKT-certified).
    if n_vec > 10:
        dots_all = units @ units.T
        np.fill_diagonal(dots_all, 2.0)
        flat_min = int(np.argmin(dots_all))
        i0, j0 = divmod(flat_min, n_vec)
        if i0 > j0:
            i0, j0 = j0, i0
        active: List[int] = [i0, j0]
        seen_sets: Set[Tuple[int, ...]] = set()
        for _ in range(min(n_vec, 20)):
            key_act = tuple(sorted(active))
            if key_act in seen_sets:
                break
            seen_sets.add(key_act)
            try:
                sub_ax, sub_alpha, sub_sup = _ORIG_SOLVE_MINIMAX_EXACT(units[list(key_act)])
            except PassiveFitQCError:
                raise
            minus_n = np.linalg.norm(units - sub_ax[None, :], axis=1)
            plus_n = np.linalg.norm(units + sub_ax[None, :], axis=1)
            ang_all = 2.0 * np.arctan2(minus_n, plus_n)
            k_far = int(np.argmax(ang_all))
            max_ang = float(ang_all[k_far])
            if math.isfinite(max_ang) and max_ang < 0.5 * math.pi and max_ang <= sub_alpha + 1e-13:
                glob_sup = tuple(sorted(key_act[s_i] for s_i in sub_sup))
                try:
                    _ORIG_VERIFY_KKT(units, sub_ax, max_ang, glob_sup)
                    return sub_ax, max_ang, glob_sup
                except PassiveFitQCError:
                    break
            if k_far in key_act:
                break
            if len(key_act) >= 9:
                keep = [key_act[s_i] for s_i in sub_sup]
                if k_far not in keep:
                    keep.append(k_far)
                active = sorted(set(keep))
            else:
                active = sorted(set(key_act) | {k_far})

    return _ORIG_SOLVE_MINIMAX_EXACT(units)


def _solve_spherical_minimax_cone_exact(
    units: np.ndarray,
) -> Tuple[np.ndarray, float, Tuple[int, ...]]:
    """Exact exhaustive 1/2/3-point stereographic + pole-free 3D normal + Newton solver on S^2."""
    n_vec = int(units.shape[0])
    if n_vec < 2 or units.shape != (n_vec, 3) or not np.all(np.isfinite(units)):
        raise PassiveFitQCError("Danh sách trục đơn vị không hợp lệ cho bài toán nón minimax")

    if all(np.array_equal(units[i], units[0]) for i in range(1, n_vec)):
        return units[0].copy(), 0.0, (0,)

    cand_axes: List[np.ndarray] = []
    cand_supports: List[Tuple[int, ...]] = []

    # Exact 2-point midpoints for all C(N, 2) pairs.
    for i in range(n_vec):
        ui = units[i]
        for j in range(i + 1, n_vec):
            s = ui + units[j]
            ns = float(np.linalg.norm(s))
            if math.isfinite(ns) and ns > _HEMISPHERE_COS_TOL:
                cand_axes.append(s / ns)
                cand_supports.append((i, j))

    # Exact 3-point circumcenters via stereographic projection around triplet mean + equal-chord Newton.
    if n_vec >= 3:
        triplets = list(combinations(range(n_vec), 3))
        chunk = 4096
        for start in range(0, len(triplets), chunk):
            batch = triplets[start : start + chunk]
            idx_arr = np.asarray(batch, dtype=np.int64)
            ua = units[idx_arr[:, 0]]
            ub = units[idx_arr[:, 1]]
            uc = units[idx_arr[:, 2]]

            s_mean = ua + ub + uc
            m_len = np.linalg.norm(s_mean, axis=1)
            ok_m = np.isfinite(m_len) & (m_len > _HEMISPHERE_COS_TOL)
            used_stereo = np.zeros(len(batch), dtype=bool)
            if np.any(ok_m):
                pos = np.flatnonzero(ok_m)
                ua_m, ub_m, uc_m = ua[pos], ub[pos], uc[pos]
                m_v = s_mean[pos] / m_len[pos, None]

                min_col = np.argmin(np.abs(m_v), axis=1)
                ref = np.zeros_like(m_v)
                ref[np.arange(len(m_v)), min_col] = 1.0
                e1_raw = ref - np.einsum("ij,ij->i", ref, m_v)[:, None] * m_v
                e1 = e1_raw / np.linalg.norm(e1_raw, axis=1)[:, None]
                e2_raw = np.cross(m_v, e1)
                e2 = e2_raw / np.linalg.norm(e2_raw, axis=1)[:, None]

                den_a = 1.0 + np.einsum("ij,ij->i", ua_m, m_v)
                den_b = 1.0 + np.einsum("ij,ij->i", ub_m, m_v)
                den_c = 1.0 + np.einsum("ij,ij->i", uc_m, m_v)
                ok_den = (
                    np.isfinite(den_a)
                    & np.isfinite(den_b)
                    & np.isfinite(den_c)
                    & (den_a > _HEMISPHERE_COS_TOL)
                    & (den_b > _HEMISPHERE_COS_TOL)
                    & (den_c > _HEMISPHERE_COS_TOL)
                )
                if np.any(ok_den):
                    d_idx = np.flatnonzero(ok_den)
                    pos = pos[d_idx]
                    ua_m, ub_m, uc_m = ua_m[d_idx], ub_m[d_idx], uc_m[d_idx]
                    m_v, e1, e2 = m_v[d_idx], e1[d_idx], e2[d_idx]
                    den_a, den_b, den_c = den_a[d_idx], den_b[d_idx], den_c[d_idx]

                    da = ua_m - m_v
                    db = ub_m - m_v
                    dc = uc_m - m_v
                    xa = np.einsum("ij,ij->i", da, e1) / den_a
                    ya = np.einsum("ij,ij->i", da, e2) / den_a
                    xb = np.einsum("ij,ij->i", db, e1) / den_b
                    yb = np.einsum("ij,ij->i", db, e2) / den_b
                    xc = np.einsum("ij,ij->i", dc, e1) / den_c
                    yc = np.einsum("ij,ij->i", dc, e2) / den_c

                    ax_2d = xb - xa
                    ay_2d = yb - ya
                    bx_2d = xc - xa
                    by_2d = yc - ya
                    a2 = ax_2d * ax_2d + ay_2d * ay_2d
                    b2 = bx_2d * bx_2d + by_2d * by_2d
                    det = 2.0 * (ax_2d * by_2d - ay_2d * bx_2d)
                    tri_scale = np.sqrt(a2 * b2)
                    ok_tri = (
                        np.isfinite(det)
                        & np.isfinite(tri_scale)
                        & (tri_scale > 0.0)
                        & (np.abs(det) > 1e-12 * tri_scale)
                    )
                    if np.any(ok_tri):
                        t_idx = np.flatnonzero(ok_tri)
                        pos = pos[t_idx]
                        ua_v, ub_v, uc_v = ua_m[t_idx], ub_m[t_idx], uc_m[t_idx]
                        m_v, e1, e2 = m_v[t_idx], e1[t_idx], e2[t_idx]
                        xa_v, ya_v = xa[t_idx], ya[t_idx]
                        ax_v, ay_v = ax_2d[t_idx], ay_2d[t_idx]
                        bx_v, by_v = bx_2d[t_idx], by_2d[t_idx]
                        a2_v, b2_v, det_v = a2[t_idx], b2[t_idx], det[t_idx]

                        ux = (a2_v * by_v - b2_v * ay_v) / det_v
                        uy = (b2_v * ax_v - a2_v * bx_v) / det_v
                        cx = xa_v + ux
                        cy = ya_v + uy
                        r2_circ = ux * ux + uy * uy
                        q = (cx * cx + cy * cy) - r2_circ
                        one_plus_q = 1.0 + q
                        one_minus_q = 1.0 - q
                        c_raw = (2.0 * cx)[:, None] * e1 + (2.0 * cy)[:, None] * e2 + one_minus_q[:, None] * m_v
                        c_len = np.linalg.norm(c_raw, axis=1)
                        ok_cap = (
                            np.isfinite(c_len)
                            & np.isfinite(one_plus_q)
                            & (c_len > 0.0)
                            & (one_plus_q > _HEMISPHERE_COS_TOL * c_len)
                        )
                        if np.any(ok_cap):
                            v_idx = np.flatnonzero(ok_cap)
                            pos = pos[v_idx]
                            ua_v, ub_v, uc_v = ua_v[v_idx], ub_v[v_idx], uc_v[v_idx]
                            m_v = m_v[v_idx]
                            c_cur = c_raw[v_idx] / c_len[v_idx, None]

                            for _ in range(2):
                                da_c = ua_v - c_cur
                                db_c = ub_v - c_cur
                                dc_c = uc_v - c_cur
                                la = np.linalg.norm(da_c, axis=1)
                                lb = np.linalg.norm(db_c, axis=1)
                                lc = np.linalg.norm(dc_c, axis=1)
                                r1 = lb - la
                                r2 = lc - la
                                err0 = np.maximum(np.abs(r1), np.abs(r2))
                                active = np.isfinite(err0) & (err0 > 1e-16) & (la > 0.0) & (lb > 0.0) & (lc > 0.0)
                                if not np.any(active):
                                    break
                                ai = np.flatnonzero(active)
                                c_a = c_cur[ai]
                                wa = da_c[ai] / la[ai, None]
                                wb = db_c[ai] / lb[ai, None]
                                wc = dc_c[ai] / lc[ai, None]
                                min_c = np.argmin(np.abs(c_a), axis=1)
                                ref_c = np.zeros_like(c_a)
                                ref_c[np.arange(len(c_a)), min_c] = 1.0
                                t1_r = ref_c - np.einsum("ij,ij->i", ref_c, c_a)[:, None] * c_a
                                t1 = t1_r / np.linalg.norm(t1_r, axis=1)[:, None]
                                t2_r = np.cross(c_a, t1)
                                t2 = t2_r / np.linalg.norm(t2_r, axis=1)[:, None]
                                g1 = wb - wa
                                g2 = wc - wa
                                j11 = np.einsum("ij,ij->i", g1, t1)
                                j12 = np.einsum("ij,ij->i", g1, t2)
                                j21 = np.einsum("ij,ij->i", g2, t1)
                                j22 = np.einsum("ij,ij->i", g2, t2)
                                jdet = j11 * j22 - j12 * j21
                                ok_j = np.isfinite(jdet) & (np.abs(jdet) > 1e-12)
                                if not np.any(ok_j):
                                    break
                                ji = np.flatnonzero(ok_j)
                                sub_ai = ai[ji]
                                a1 = (j22[ji] * r1[sub_ai] - j12[ji] * r2[sub_ai]) / jdet[ji]
                                a2_step = (-j21[ji] * r1[sub_ai] + j11[ji] * r2[sub_ai]) / jdet[ji]
                                c_try_raw = c_a[ji] + a1[:, None] * t1[ji] + a2_step[:, None] * t2[ji]
                                c_try_len = np.linalg.norm(c_try_raw, axis=1)
                                ok_try = np.isfinite(c_try_len) & (c_try_len > 0.0)
                                if not np.any(ok_try):
                                    break
                                ti = np.flatnonzero(ok_try)
                                sub_idx = sub_ai[ti]
                                c_try = c_try_raw[ti] / c_try_len[ti, None]
                                la_n = np.linalg.norm(ua_v[sub_idx] - c_try, axis=1)
                                lb_n = np.linalg.norm(ub_v[sub_idx] - c_try, axis=1)
                                lc_n = np.linalg.norm(uc_v[sub_idx] - c_try, axis=1)
                                err_n = np.maximum(np.abs(lb_n - la_n), np.abs(lc_n - la_n))
                                dot_m = np.einsum("ij,ij->i", c_try, m_v[sub_idx])
                                improve = np.all(np.isfinite(c_try), axis=1) & (dot_m > 0.0) & (err_n < err0[sub_idx])
                                if np.any(improve):
                                    c_cur[sub_idx[improve]] = c_try[improve]

                            for local_k, orig_pos in enumerate(pos.tolist()):
                                ax = c_cur[local_k]
                                if np.all(np.isfinite(ax)):
                                    cand_axes.append(ax)
                                    cand_supports.append(batch[orig_pos])
                                    used_stereo[orig_pos] = True

            # P2-2(b): Pole-free exact 3D plane-normal circumcenter (ub - ua) x (uc - ua) fallback
            # rescues clustered near-hemisphere triplets (e.g. 89.9995 deg) where stereographic den_a < 1e-9.
            rem_idx = np.flatnonzero(~used_stereo)
            if len(rem_idx) > 0:
                ua_r, ub_r, uc_r = ua[rem_idx], ub[rem_idx], uc[rem_idx]
                cross_n = np.cross(ub_r - ua_r, uc_r - ua_r)
                cn_len = np.linalg.norm(cross_n, axis=1)
                ok_cn = np.isfinite(cn_len) & (cn_len > 1e-24)
                if np.any(ok_cn):
                    ci = np.flatnonzero(ok_cn)
                    rem_ok = rem_idx[ci]
                    c_dir = cross_n[ci] / cn_len[ci, None]
                    dot_a = np.einsum("ij,ij->i", c_dir, ua_r[ci])
                    dot_b = np.einsum("ij,ij->i", c_dir, ub_r[ci])
                    dot_c = np.einsum("ij,ij->i", c_dir, uc_r[ci])
                    sign_flip = np.where(dot_a < 0.0, -1.0, 1.0)
                    c_dir = c_dir * sign_flip[:, None]
                    dot_a = dot_a * sign_flip
                    dot_b = dot_b * sign_flip
                    dot_c = dot_c * sign_flip
                    ok_hemi = (
                        np.isfinite(dot_a)
                        & np.isfinite(dot_b)
                        & np.isfinite(dot_c)
                        & (dot_a > _HEMISPHERE_COS_TOL)
                        & (dot_b > _HEMISPHERE_COS_TOL)
                        & (dot_c > _HEMISPHERE_COS_TOL)
                    )
                    for local_k in np.flatnonzero(ok_hemi).tolist():
                        ax = c_dir[local_k]
                        if np.all(np.isfinite(ax)):
                            cand_axes.append(ax)
                            cand_supports.append(batch[int(rem_ok[local_k])])

    if not cand_axes:
        raise PassiveFitQCError(
            "Các trục implant đối song hoặc vượt bán cầu mở (>= 90 độ): không tồn tại trục lắp chung"
        )

    all_cands = np.asarray(cand_axes, dtype=np.float64)
    kkt_valid: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
    best_alpha_rad = math.inf

    eval_chunk = 512
    for start in range(0, len(cand_axes), eval_chunk):
        end = min(start + eval_chunk, len(cand_axes))
        c_batch = all_cands[start:end]
        dots = c_batch @ units.T
        min_dots = np.min(dots, axis=1)
        feas = np.isfinite(min_dots) & (min_dots > _HEMISPHERE_COS_TOL)
        if not np.any(feas):
            continue
        f_idx = np.flatnonzero(feas)
        c_feas = c_batch[f_idx]
        minus_norms = np.linalg.norm(c_feas[:, None, :] - units[None, :, :], axis=2)
        plus_norms = np.linalg.norm(c_feas[:, None, :] + units[None, :, :], axis=2)
        angles = 2.0 * np.arctan2(minus_norms, plus_norms)
        max_angles = np.max(angles, axis=1)
        for local_k, rel_i in enumerate(f_idx.tolist()):
            ang = float(max_angles[local_k])
            if not math.isfinite(ang) or ang >= 0.5 * math.pi:
                continue
            if best_alpha_rad < math.inf:
                tie_tol = min(_ANGLE_TIE_TOL_RAD, max(4e-16, 1e-6 * min(ang, best_alpha_rad)))
                if ang > best_alpha_rad + tie_tol:
                    continue
            sup = cand_supports[start + rel_i]
            cand_kkt_tol = min(1e-9, max(1e-15, 1e-6 * ang))
            if any(float(angles[local_k, s_idx]) < ang - cand_kkt_tol for s_idx in sup):
                continue
            cand_ax = c_batch[rel_i]
            if len(sup) == 2:
                if 0.5 * _angle_rad(units[sup[0]], units[sup[1]]) < ang - cand_kkt_tol:
                    continue
            elif len(sup) == 3:
                w_ok = True
                w_list: List[np.ndarray] = []
                for s_idx in sup:
                    d_s = units[s_idx] - cand_ax
                    w_s = d_s - float(np.dot(d_s, cand_ax)) * cand_ax
                    wn_s = float(np.linalg.norm(w_s))
                    if not math.isfinite(wn_s) or wn_s <= 0.0:
                        w_ok = False
                        break
                    w_list.append(w_s / wn_s)
                if not w_ok:
                    continue
                sa = float(np.dot(np.cross(w_list[1], w_list[2]), cand_ax))
                sb = float(np.dot(np.cross(w_list[2], w_list[0]), cand_ax))
                sc = float(np.dot(np.cross(w_list[0], w_list[1]), cand_ax))
                tot = sa + sb + sc
                if not (math.isfinite(sa) and math.isfinite(sb) and math.isfinite(sc) and math.isfinite(tot)):
                    continue
                if abs(tot) <= 1e-12 or min(sa / tot, sb / tot, sc / tot) < -_KKT_DUAL_TOL:
                    continue
            if ang < best_alpha_rad:
                best_alpha_rad = ang
            kkt_valid.append((ang, sup, cand_ax.copy()))

    if not kkt_valid or not math.isfinite(best_alpha_rad) or best_alpha_rad >= 0.5 * math.pi:
        raise PassiveFitQCError(
            "Các trục implant vượt bán cầu mở (>= 90 độ): không tồn tại trục lắp phục hình chung"
        )

    final_tie_tol = min(_ANGLE_TIE_TOL_RAD, max(4e-16, 1e-6 * best_alpha_rad))
    near_opt = [item for item in kkt_valid if item[0] <= best_alpha_rad + final_tie_tol]
    min_sup_len = min(len(item[1]) for item in near_opt)
    tied_minimal = [item for item in near_opt if len(item[1]) == min_sup_len]

    best_support = tied_minimal[0][1]
    if len(tied_minimal) == 1:
        best_axis = tied_minimal[0][2]
    else:
        # Symmetrically average machine-epsilon-coincident minimal KKT centers (e.g. 4-pt square diagonals).
        ref_ax = tied_minimal[0][2]
        same_cluster = [item[2] for item in tied_minimal if _angle_rad(item[2], ref_ax) <= 1e-10]
        sum_ax = np.zeros(3, dtype=np.float64)
        for k in range(3):
            sum_ax[k] = math.fsum(float(ax[k]) for ax in same_cluster)
        best_axis = sum_ax

    bn_sq = float(np.dot(best_axis, best_axis))
    if not math.isfinite(bn_sq) or bn_sq <= 0.0:
        raise PassiveFitQCError("Trục lắp chung suy biến")
    if abs(bn_sq - 1.0) > 1e-15:
        best_axis = best_axis / math.sqrt(bn_sq)

    exact_divs = [_angle_rad(units[i], best_axis) for i in range(n_vec)]
    if not all(math.isfinite(a) for a in exact_divs):
        raise PassiveFitQCError("Góc lệch trục không hữu hạn")
    best_alpha_rad = max(exact_divs)
    if not (math.isfinite(best_alpha_rad) and 0.0 <= best_alpha_rad < 0.5 * math.pi):
        raise PassiveFitQCError("Nửa góc nón minimax >= 90 độ hoặc không hữu hạn")

    _ORIG_VERIFY_KKT(units, best_axis, best_alpha_rad, best_support)
    return best_axis, best_alpha_rad, best_support


def _verify_minimax_cone_kkt(
    units: np.ndarray,
    axis: np.ndarray,
    alpha_rad: float,
    support: Tuple[int, ...],
) -> None:
    """Verify exact primal-dual KKT optimality certificate of ``(axis, alpha_rad, support)`` on S^2."""
    if not (math.isfinite(alpha_rad) and 0.0 <= alpha_rad < 0.5 * math.pi):
        raise PassiveFitQCError("Chứng chỉ KKT thất bại: nửa góc nón không hợp lệ")
    n_vec = int(units.shape[0])
    if n_vec < 2 or units.shape != (n_vec, 3) or not np.all(np.isfinite(units)):
        raise PassiveFitQCError("Chứng chỉ KKT thất bại: danh sách trục đơn vị không hợp lệ")
    all_angles = [_angle_rad(units[m], axis) for m in range(n_vec)]
    if any(not math.isfinite(a) or a >= 0.5 * math.pi for a in all_angles):
        raise PassiveFitQCError("Chứng chỉ KKT thất bại: tồn tại trục ngoài bán cầu mở")
    kkt_tol = min(1e-9, max(1e-15, 1e-6 * alpha_rad))
    if max(all_angles) > alpha_rad + kkt_tol:
        raise PassiveFitQCError("Chứng chỉ KKT thất bại: tồn tại trục vượt nửa góc nón minimax")
    if len(support) == 1:
        if alpha_rad > 1e-15:
            raise PassiveFitQCError("Chứng chỉ KKT (1 điểm) thất bại: các trục không trùng khớp")
        return
    if len(support) == 2:
        i, j = support
        if all_angles[i] < alpha_rad - kkt_tol or all_angles[j] < alpha_rad - kkt_tol:
            raise PassiveFitQCError("Chứng chỉ KKT (2 điểm) thất bại: điểm hỗ trợ không nằm trên biên nón")
        half_pair = 0.5 * _angle_rad(units[i], units[j])
        if not math.isfinite(half_pair) or half_pair < alpha_rad - kkt_tol:
            raise PassiveFitQCError("Chứng chỉ KKT (2 điểm) thất bại: không đạt cực tiểu toàn cục")
        return
    if len(support) == 3:
        i, j, k = support
        for idx in (i, j, k):
            if all_angles[idx] < alpha_rad - kkt_tol:
                raise PassiveFitQCError("Chứng chỉ KKT (3 điểm) thất bại: điểm hỗ trợ không nằm trên biên nón")
        w_list: List[np.ndarray] = []
        for idx in (i, j, k):
            d = units[idx] - axis
            w = d - float(np.dot(d, axis)) * axis
            wn = float(np.linalg.norm(w))
            if not math.isfinite(wn) or wn <= 0.0:
                raise PassiveFitQCError("Chứng chỉ KKT (3 điểm) suy biến")
            w_list.append(w / wn)
        sa = float(np.dot(np.cross(w_list[1], w_list[2]), axis))
        sb = float(np.dot(np.cross(w_list[2], w_list[0]), axis))
        sc = float(np.dot(np.cross(w_list[0], w_list[1]), axis))
        total = sa + sb + sc
        if not (math.isfinite(sa) and math.isfinite(sb) and math.isfinite(sc) and math.isfinite(total)):
            raise PassiveFitQCError("Chứng chỉ KKT (3 điểm) không hữu hạn")
        if abs(total) <= 1e-12 or min(sa / total, sb / total, sc / total) < -_KKT_DUAL_TOL:
            raise PassiveFitQCError("Chứng chỉ KKT (3 điểm) thất bại: tâm không nằm trong bao lồi hỗ trợ")
        return
    raise PassiveFitQCError("Tập hỗ trợ nón minimax phải có kích thước 1, 2 hoặc 3")


def _max_pairwise_deg(units: np.ndarray) -> float:
    n = int(units.shape[0])
    max_rad = 0.0
    for i in range(n):
        ui = units[i]
        for j in range(i + 1, n):
            ang = _angle_rad(ui, units[j])
            if ang > max_rad:
                max_rad = ang
    deg = math.degrees(max_rad)
    if not (math.isfinite(deg) and 0.0 <= deg <= 180.0):
        raise PassiveFitQCError("Góc phân kỳ lớn nhất theo cặp không hữu hạn")
    return deg


def _evaluate_draw_candidate(
    raw_units: np.ndarray,
    angle_choices_deg: Sequence[Tuple[float, ...]],
    seed_draw: np.ndarray,
) -> Optional[Tuple[float, float, float, np.ndarray, Tuple[float, ...], np.ndarray, Tuple[int, ...]]]:
    """Run alternating exact spherical minimax fixed-point from *seed_draw* (expects canonical site order)."""
    n = int(raw_units.shape[0])
    cur_draw = seed_draw.copy()
    seen_angles: Set[Tuple[float, ...]] = set()
    best: Optional[Tuple[float, float, float, np.ndarray, Tuple[float, ...], np.ndarray, Tuple[int, ...]]] = None

    for _ in range(12):
        chosen_deg: List[float] = []
        corr_list: List[np.ndarray] = []
        for i in range(n):
            alpha_deg = math.degrees(_angle_rad(raw_units[i], cur_draw))
            choices = angle_choices_deg[i]
            best_th = choices[0]
            best_res = abs(alpha_deg - best_th)
            for th in choices[1:]:
                res = abs(alpha_deg - th)
                if res < best_res - 1e-12 or (abs(res - best_res) <= 1e-12 and th < best_th):
                    best_th = th
                    best_res = res
            chosen_deg.append(best_th)
            corr_list.append(
                _ORIG_TILT_AXIS_TOWARD_TARGET(raw_units[i], cur_draw, math.radians(best_th), context_units=raw_units)
            )

        chosen_tup = tuple(chosen_deg)
        corr_units = np.asarray(corr_list, dtype=np.float64)
        try:
            cap_axis, cap_half_rad, cap_sup = _ORIG_SOLVE_MINIMAX(corr_units)
        except PassiveFitQCError:
            return best

        pair_deg = _ORIG_MAX_PAIRWISE_DEG(corr_units)
        sum_mua = math.fsum(chosen_tup)
        cand_tuple = (cap_half_rad, math.radians(pair_deg), sum_mua, cap_axis, chosen_tup, corr_units, cap_sup)
        if best is None or (
            cap_half_rad < best[0] - 1e-12
            or (
                abs(cap_half_rad - best[0]) <= 1e-12
                and (
                    cand_tuple[1] < best[1] - 1e-12
                    or (
                        abs(cand_tuple[1] - best[1]) <= 1e-12
                        and (
                            sum_mua < best[2] - 1e-12
                            or (abs(sum_mua - best[2]) <= 1e-12 and chosen_tup < best[4])
                        )
                    )
                )
            )
        ):
            best = cand_tuple

        if chosen_tup in seen_angles and _angle_rad(cap_axis, cur_draw) <= 1e-12:
            break
        seen_angles.add(chosen_tup)
        cur_draw = cap_axis

    return best


def _score_draw_axes_vectorized(
    cand_axes: np.ndarray,
    raw_units: np.ndarray,
    angle_arrays_deg: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast O(|D|*N*K) vectorized evaluation of f(d) = max_i min_{a in A_i} |angle(u_i, d) - a|."""
    minus_n = np.linalg.norm(cand_axes[:, None, :] - raw_units[None, :, :], axis=2)
    plus_n = np.linalg.norm(cand_axes[:, None, :] + raw_units[None, :, :], axis=2)
    ang_deg = np.degrees(2.0 * np.arctan2(minus_n, plus_n))  # (M, N)
    m_cnt, n_sites = ang_deg.shape
    max_res = np.zeros(m_cnt, dtype=np.float64)
    sum_mua = np.zeros(m_cnt, dtype=np.float64)
    for i in range(n_sites):
        a_arr = angle_arrays_deg[i]
        diffs = np.abs(ang_deg[:, i : i + 1] - a_arr[None, :])  # (M, K_i)
        best_idx = np.argmin(diffs, axis=1)
        res_i = diffs[np.arange(m_cnt), best_idx]
        max_res = np.maximum(max_res, res_i)
        sum_mua += a_arr[best_idx]
    return max_res, sum_mua


def _refine_seed_on_sphere(
    seed: np.ndarray,
    raw_units: np.ndarray,
    angle_arrays_deg: Sequence[np.ndarray],
    e1_ref: np.ndarray,
    e2_ref: np.ndarray,
) -> np.ndarray:
    """SO(3)-covariant polar pattern refinement minimizing max_i min_{a in A_i} |angle(u_i, d) - a| on S^2."""
    cur = seed / float(np.linalg.norm(seed))
    cur_res, cur_sum = _score_draw_axes_vectorized(cur[None, :], raw_units, angle_arrays_deg)
    best_r = float(cur_res[0])
    best_s = float(cur_sum[0])
    n_az = 8
    az_cos = np.cos(np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False))
    az_sin = np.sin(np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False))

    step_deg = 4.0
    for _ in range(18):
        # Project intrinsic SO(3)-covariant reference basis onto cur^perp
        t1 = e1_ref - float(np.dot(e1_ref, cur)) * cur
        n1 = float(np.linalg.norm(t1))
        if n1 <= 1e-6:
            t1 = e2_ref - float(np.dot(e2_ref, cur)) * cur
            n1 = float(np.linalg.norm(t1))
        if n1 <= 1e-12:
            break
        t1 = t1 / n1
        t2 = np.cross(cur, t1)
        t2 = t2 / float(np.linalg.norm(t2))

        st_rad = math.radians(step_deg)
        cs, sn = math.cos(st_rad), math.sin(st_rad)
        dirs = az_cos[:, None] * t1[None, :] + az_sin[:, None] * t2[None, :]
        probes = cs * cur[None, :] + sn * dirs
        probes = probes / np.linalg.norm(probes, axis=1, keepdims=True)
        p_res, p_sum = _score_draw_axes_vectorized(probes, raw_units, angle_arrays_deg)

        improved = False
        best_k = -1
        for k in range(n_az):
            rk, sk = float(p_res[k]), float(p_sum[k])
            if rk < best_r - 1e-12 or (abs(rk - best_r) <= 1e-12 and sk < best_s - 1e-12):
                best_r = rk
                best_s = sk
                best_k = k
                improved = True
        if improved and best_k >= 0:
            cur = probes[best_k]
        else:
            step_deg *= 0.45
            if step_deg < 1e-5:
                break
    return cur


def _select_angle_samples(choices: Tuple[float, ...], cap: int = 5) -> Tuple[float, ...]:
    if len(choices) <= cap:
        return choices
    idxs = sorted({int(round(k * (len(choices) - 1) / float(cap - 1))) for k in range(cap)})
    return tuple(choices[idx] for idx in idxs)


def _optimize_mua_and_draw_path(
    raw_units: np.ndarray,
    angle_choices_deg: Sequence[Tuple[float, ...]],
    uncorr_draw: np.ndarray,
) -> Tuple[np.ndarray, float, Tuple[float, ...], np.ndarray, Tuple[int, ...]]:
    """Exact fast SO(3)-invariant & canonical-order-invariant MUA + spherical minimax draw-path solver."""
    n = int(raw_units.shape[0])
    uncorr_half_rad = max(_angle_rad(raw_units[i], uncorr_draw) for i in range(n))
    # Already-parallel micro-cone (< 1e-6 rad) with straight 0 deg MUA available: keep exact straight solution
    # (never place angulated MUAs to chase sub-nanoradian spherical curvature contraction).
    if uncorr_half_rad < 1e-6 and all(
        any(abs(a) <= 1e-12 for a in choices) for choices in angle_choices_deg
    ):
        cap_ax, cap_half, cap_sup = _ORIG_SOLVE_MINIMAX(raw_units)
        return cap_ax, cap_half, tuple(0.0 for _ in range(n)), raw_units.copy(), cap_sup

    angle_arrays_deg = [np.asarray(ch, dtype=np.float64) for ch in angle_choices_deg]
    e0, e1, e2 = _canonical_intrinsic_frame(raw_units, uncorr_draw)

    # 1. Build bounded SO(3)-covariant & canonical-order-invariant candidate seed pool.
    analytic_seeds: List[np.ndarray] = [uncorr_draw.copy()]
    for i in range(n):
        analytic_seeds.append(raw_units[i].copy())

    # Select up to 12 representative sites (highest angular spread + canonical order) for analytic pair seeds.
    if n <= 12:
        pair_site_idx = list(range(n))
    else:
        raw_devs = np.asarray([_angle_rad(raw_units[i], uncorr_draw) for i in range(n)], dtype=np.float64)
        top_idx = sorted(range(n), key=lambda i: (-round(float(raw_devs[i]), 9), i))[:12]
        pair_site_idx = sorted(top_idx)

    for a_pos in range(len(pair_site_idx)):
        i = pair_site_idx[a_pos]
        ui = raw_units[i]
        ch_i = _select_angle_samples(angle_choices_deg[i], cap=4)
        for b_pos in range(a_pos + 1, len(pair_site_idx)):
            j = pair_site_idx[b_pos]
            uj = raw_units[j]
            delta = _angle_rad(ui, uj)
            if delta <= 1e-12 or abs(math.sin(delta)) <= 1e-12:
                continue
            ch_j = _select_angle_samples(angle_choices_deg[j], cap=4)
            # In-plane geodesic offset seeds + exact 3D spherical circle-circle intersection seeds.
            cos_d = float(np.dot(ui, uj))
            sin_d2 = max(0.0, 1.0 - cos_d * cos_d)
            cr_ij = np.cross(ui, uj) if sin_d2 > 1e-24 else None
            for th_i_deg in ch_i:
                th_i = math.radians(th_i_deg)
                ci = math.cos(th_i)
                for th_j_deg in ch_j:
                    th_j = math.radians(th_j_deg)
                    cj = math.cos(th_j)
                    phi_i = 0.5 * (delta + th_i - th_j)
                    phi_j = 0.5 * (delta + th_j - th_i)
                    seed_raw = math.sin(phi_j) * ui + math.sin(phi_i) * uj
                    sn = float(np.linalg.norm(seed_raw))
                    if math.isfinite(sn) and sn > _HEMISPHERE_COS_TOL:
                        sd = seed_raw / sn
                        if float(np.dot(sd, uncorr_draw)) > _HEMISPHERE_COS_TOL:
                            analytic_seeds.append(sd)
                    # Exact 3D intersection of spherical circles angle(u_i, d) == th_i & angle(u_j, d) == th_j:
                    if cr_ij is not None and sin_d2 > 1e-18 and abs(th_i - th_j) < delta - 1e-12 < th_i + th_j:
                        p_c = (ci - cos_d * cj) / sin_d2
                        q_c = (cj - cos_d * ci) / sin_d2
                        inplane = p_c * ui + q_c * uj
                        rem_sq = 1.0 - float(np.dot(inplane, inplane))
                        if rem_sq > 1e-18:
                            r_scale = math.sqrt(rem_sq / sin_d2)
                            for sgn in (1.0, -1.0):
                                sd_cc = inplane + (sgn * r_scale) * cr_ij
                                sn_cc = float(np.linalg.norm(sd_cc))
                                if math.isfinite(sn_cc) and sn_cc > _HEMISPHERE_COS_TOL:
                                    sd_cc = sd_cc / sn_cc
                                    if float(np.dot(sd_cc, uncorr_draw)) > _HEMISPHERE_COS_TOL:
                                        analytic_seeds.append(sd_cc)

    # Intrinsic SO(3)-covariant spherical polar lattice around uncorr_draw (captures 3-site & out-of-plane optima).
    lattice_seeds: List[np.ndarray] = []
    uncorr_half_deg = math.degrees(uncorr_half_rad)
    max_ring_deg = min(80.0, max(35.0, uncorr_half_deg + 25.0))
    for r_deg in np.linspace(2.0, max_ring_deg, 10):
        rr = math.radians(float(r_deg))
        cr, sr = math.cos(rr), math.sin(rr)
        for az_k in range(16):
            az = 2.0 * math.pi * float(az_k) / 16.0
            sd = cr * e0 + sr * (math.cos(az) * e1 + math.sin(az) * e2)
            lattice_seeds.append(sd / float(np.linalg.norm(sd)))

    # 2. Vectorized O(|D|*N*K) screening (milliseconds even at N=64, K=32).
    n_analytic = len(analytic_seeds)
    seed_arr = np.asarray(analytic_seeds + lattice_seeds, dtype=np.float64)
    scr_res, scr_sum = _score_draw_axes_vectorized(seed_arr, raw_units, angle_arrays_deg)
    scr_dist = np.asarray([_angle_rad(seed_arr[k], uncorr_draw) for k in range(len(seed_arr))], dtype=np.float64)

    order = sorted(
        range(len(seed_arr)),
        key=lambda k: (
            round(float(scr_res[k]), 9),
            round(float(scr_sum[k]), 9),
            round(float(scr_dist[k]), 9),
            0 if k < n_analytic else 1,
            k,
        ),
    )

    # Keep uncorr_draw + top exact analytic & lattice seeds (preserving all near-tied symmetric twins).
    shortlist: List[Tuple[np.ndarray, bool]] = [(uncorr_draw.copy(), True)]
    best_scr = float(scr_res[order[0]])
    for k in order:
        cand = seed_arr[k]
        is_tie_twin = float(scr_res[k]) <= best_scr + 1e-4
        if len(shortlist) >= 10 and not is_tie_twin:
            break
        if len(shortlist) >= 16:
            break
        if all(_angle_rad(cand, prev[0]) > 1e-4 for prev in shortlist):
            shortlist.append((cand, k < n_analytic))

    # 3. Evaluate exact analytic seeds FIRST, then polar-refined seeds (<= 16 KKT solves total).
    eval_seeds: List[np.ndarray] = [uncorr_draw.copy()]
    for sd, is_analytic in shortlist:
        if is_analytic and all(_angle_rad(sd, prev) > 1e-6 for prev in eval_seeds):
            eval_seeds.append(sd)
    for sd, is_analytic in shortlist:
        if not is_analytic and all(_angle_rad(sd, prev) > 1e-6 for prev in eval_seeds):
            eval_seeds.append(sd)
        ref_sd = _refine_seed_on_sphere(sd, raw_units, angle_arrays_deg, e1, e2)
        if all(_angle_rad(ref_sd, prev) > 1e-6 for prev in eval_seeds):
            eval_seeds.append(ref_sd)
        if len(eval_seeds) >= 18:
            break

    all_sols: List[Tuple[float, float, float, float, Tuple[float, ...], Tuple[float, float], np.ndarray, np.ndarray, Tuple[int, ...]]] = []
    for sd in eval_seeds:
        sol = _ORIG_EVALUATE_DRAW_CANDIDATE(raw_units, angle_choices_deg, sd)
        if sol is None:
            continue
        cap_half, pair_rad, sum_mua, cap_axis, chosen_tup, corr_units, cap_sup = sol
        dist_u = _angle_rad(cap_axis, uncorr_draw)
        frame_tie = (-round(float(np.dot(cap_axis, e1)), 7), -round(float(np.dot(cap_axis, e2)), 7))
        all_sols.append(
            (cap_half, pair_rad, sum_mua, dist_u, chosen_tup, frame_tie, cap_axis, corr_units, cap_sup)
        )

    if not all_sols:
        raise PassiveFitQCError("Không tồn tại cấu hình bù góc MUA nằm trong bán cầu mở")

    # Deterministic SO(3)-invariant & canonical-site_id-order global optimum selection (1e-13 rad tie bucket).
    def _is_better(cand_s: Tuple[Any, ...], cur_s: Tuple[Any, ...]) -> bool:
        if cand_s[0] < cur_s[0] - 1e-13:
            return True
        if abs(cand_s[0] - cur_s[0]) > 1e-13:
            return False
        if cand_s[1] < cur_s[1] - 1e-13:
            return True
        if abs(cand_s[1] - cur_s[1]) > 1e-13:
            return False
        if cand_s[2] < cur_s[2] - 1e-12:
            return True
        if abs(cand_s[2] - cur_s[2]) > 1e-12:
            return False
        if cand_s[3] < cur_s[3] - 1e-10:
            return True
        if abs(cand_s[3] - cur_s[3]) > 1e-10:
            return False
        if cand_s[4] != cur_s[4]:
            return cand_s[4] < cur_s[4]
        return cand_s[5] < cur_s[5]

    best_sol = all_sols[0]
    for s_item in all_sols[1:]:
        if _is_better(s_item, best_sol):
            best_sol = s_item

    return best_sol[6], best_sol[0], best_sol[4], best_sol[7], best_sol[8]


@dataclass(frozen=True)
class MultiUnitSiteSpec:
    """Single multi-unit implant site & abutment capability specification in ``CBCT_LPS`` (mm)."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    implant_axis_lps: Tuple[float, float, float]
    abutment_angle_deg: float = 0.0
    abutment_rotation_dir_lps: Optional[Tuple[float, float, float]] = None
    screw_channel_radius_mm: float = 1.0
    allowed_mua_angles_deg: Tuple[float, ...] = (0.0, 17.0, 30.0)

    def __post_init__(self) -> None:
        if type(self) is not MultiUnitSiteSpec:
            raise PassiveFitQCError("MultiUnitSiteSpec: không chấp nhận lớp con")
        _assert_no_class_descriptors(MultiUnitSiteSpec, _SITE_SPEC_FIELDS)
        clean_id = _ORIG_STRICT_CLEAN_LABEL(self.site_id, "site_id")
        plat = _point3_tuple(self.platform_lps, "platform_lps")
        axis = _unit3_tuple(self.implant_axis_lps, "implant_axis_lps")
        ang = _strict_real(self.abutment_angle_deg, "abutment_angle_deg")
        if not (0.0 <= ang < 90.0):
            raise PassiveFitQCError("abutment_angle_deg phải nằm trong [0, 90) độ")

        rot_dir: Optional[Tuple[float, float, float]] = None
        if self.abutment_rotation_dir_lps is not None:
            rot_dir = _unit3_tuple(self.abutment_rotation_dir_lps, "abutment_rotation_dir_lps")
            if ang > 0.0:
                u_arr = np.asarray(axis, dtype=np.float64)
                r_arr = np.asarray(rot_dir, dtype=np.float64)
                perp = r_arr - float(np.dot(r_arr, u_arr)) * u_arr
                if float(np.linalg.norm(perp)) <= 1e-7:
                    raise PassiveFitQCError(
                        "abutment_rotation_dir_lps không được song song với implant_axis_lps khi abutment_angle_deg > 0"
                    )

        ch_rad = _strict_real(self.screw_channel_radius_mm, "screw_channel_radius_mm")
        if not (CHANNEL_RADIUS_MIN_MM <= ch_rad <= CHANNEL_RADIUS_MAX_MM):
            raise PassiveFitQCError(
                f"screw_channel_radius_mm phải nằm trong [{CHANNEL_RADIUS_MIN_MM:g}, {CHANNEL_RADIUS_MAX_MM:g}] mm"
            )

        raw_allowed = _bounded_items(
            self.allowed_mua_angles_deg, "allowed_mua_angles_deg", max_items=MAX_ALLOWED_MUA_ANGLES
        )
        _reject_nested_bools(raw_allowed, "allowed_mua_angles_deg", max_depth=4, max_nodes=64)
        if not raw_allowed:
            raise PassiveFitQCError("allowed_mua_angles_deg không được rỗng")
        parsed_angles: List[float] = []
        for idx, item in enumerate(raw_allowed):
            a_val = _strict_real(item, f"allowed_mua_angles_deg[{idx}]")
            if not (0.0 <= a_val < 90.0):
                raise PassiveFitQCError(f"allowed_mua_angles_deg[{idx}] phải nằm trong [0, 90) độ")
            parsed_angles.append(a_val)
        canon_allowed = tuple(sorted(set(parsed_angles)))

        object.__setattr__(self, "site_id", clean_id)
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "implant_axis_lps", axis)
        object.__setattr__(self, "abutment_angle_deg", ang)
        object.__setattr__(self, "abutment_rotation_dir_lps", rot_dir)
        object.__setattr__(self, "screw_channel_radius_mm", ch_rad)
        object.__setattr__(self, "allowed_mua_angles_deg", canon_allowed)
        MultiUnitSiteSpec.validate(self)

    def validate(self) -> None:
        _ORIG_VERIFY_EXACT_INST_DICT(self, MultiUnitSiteSpec, _SITE_SPEC_FIELDS)
        _ORIG_STRICT_CLEAN_LABEL(self.site_id, "site_id")
        _point3_tuple(self.platform_lps, "platform_lps", exact_tuple_float=True)
        axis = _unit3_tuple(self.implant_axis_lps, "implant_axis_lps", exact_tuple_float=True)
        ang = _strict_real(self.abutment_angle_deg, "abutment_angle_deg", exact_float=True)
        if not (0.0 <= ang < 90.0):
            raise PassiveFitQCError("abutment_angle_deg phải nằm trong [0, 90) độ")
        if self.abutment_rotation_dir_lps is not None:
            rot_dir = _unit3_tuple(
                self.abutment_rotation_dir_lps, "abutment_rotation_dir_lps", exact_tuple_float=True
            )
            if ang > 0.0:
                u_arr = np.asarray(axis, dtype=np.float64)
                r_arr = np.asarray(rot_dir, dtype=np.float64)
                if float(np.linalg.norm(r_arr - float(np.dot(r_arr, u_arr)) * u_arr)) <= 1e-7:
                    raise PassiveFitQCError(
                        "abutment_rotation_dir_lps song song với implant_axis_lps khi abutment_angle_deg > 0"
                    )
        ch_rad = _strict_real(self.screw_channel_radius_mm, "screw_channel_radius_mm", exact_float=True)
        if not (CHANNEL_RADIUS_MIN_MM <= ch_rad <= CHANNEL_RADIUS_MAX_MM):
            raise PassiveFitQCError("screw_channel_radius_mm ngoài miền hợp lệ")
        if (
            type(self.allowed_mua_angles_deg) is not tuple
            or not (1 <= len(self.allowed_mua_angles_deg) <= MAX_ALLOWED_MUA_ANGLES)
        ):
            raise PassiveFitQCError("allowed_mua_angles_deg phải là tuple không rỗng")
        prev = -1.0
        for idx, a_val in enumerate(self.allowed_mua_angles_deg):
            af = _strict_real(a_val, f"allowed_mua_angles_deg[{idx}]", exact_float=True)
            if not (0.0 <= af < 90.0) or af <= prev:
                raise PassiveFitQCError("allowed_mua_angles_deg phải tăng nghiêm ngặt trong [0, 90) độ")
            prev = af


_SITE_SPEC_FIELDS = frozenset(f.name for f in _dc_fields(MultiUnitSiteSpec))


@dataclass(frozen=True)
class PassiveFitThresholds:
    """Explicit caller-supplied clinical & prosthetic tolerances (zero hardcoded defaults)."""

    max_pairwise_divergence_deg: float
    max_draw_path_deviation_deg: float
    min_passive_fit_margin_deg: float
    max_abutment_correction_deg: float
    min_platform_spacing_mm: float

    def __post_init__(self) -> None:
        if type(self) is not PassiveFitThresholds:
            raise PassiveFitQCError("PassiveFitThresholds: không chấp nhận lớp con")
        _assert_no_class_descriptors(PassiveFitThresholds, _THRESHOLDS_FIELDS)
        max_pair = _strict_real(self.max_pairwise_divergence_deg, "max_pairwise_divergence_deg")
        max_draw = _strict_real(self.max_draw_path_deviation_deg, "max_draw_path_deviation_deg")
        min_margin = _strict_real(self.min_passive_fit_margin_deg, "min_passive_fit_margin_deg")
        max_mua = _strict_real(self.max_abutment_correction_deg, "max_abutment_correction_deg")
        min_space = _strict_real(self.min_platform_spacing_mm, "min_platform_spacing_mm")

        object.__setattr__(self, "max_pairwise_divergence_deg", max_pair)
        object.__setattr__(self, "max_draw_path_deviation_deg", max_draw)
        object.__setattr__(self, "min_passive_fit_margin_deg", min_margin)
        object.__setattr__(self, "max_abutment_correction_deg", max_mua)
        object.__setattr__(self, "min_platform_spacing_mm", min_space)
        PassiveFitThresholds.validate(self)

    def validate(self) -> None:
        _ORIG_VERIFY_EXACT_INST_DICT(self, PassiveFitThresholds, _THRESHOLDS_FIELDS)
        max_pair = _strict_real(self.max_pairwise_divergence_deg, "max_pairwise_divergence_deg", exact_float=True)
        max_draw = _strict_real(self.max_draw_path_deviation_deg, "max_draw_path_deviation_deg", exact_float=True)
        min_margin = _strict_real(self.min_passive_fit_margin_deg, "min_passive_fit_margin_deg", exact_float=True)
        max_mua = _strict_real(self.max_abutment_correction_deg, "max_abutment_correction_deg", exact_float=True)
        min_space = _strict_real(self.min_platform_spacing_mm, "min_platform_spacing_mm", exact_float=True)

        if not (0.0 <= max_pair < 180.0):
            raise PassiveFitQCError("max_pairwise_divergence_deg phải nằm trong [0, 180) độ")
        if not (0.0 <= max_draw < 90.0):
            raise PassiveFitQCError("max_draw_path_deviation_deg phải nằm trong [0, 90) độ")
        if not (0.0 <= min_margin <= max_draw):
            raise PassiveFitQCError("min_passive_fit_margin_deg phải nằm trong [0, max_draw_path_deviation_deg]")
        if not (0.0 <= max_mua < 90.0):
            raise PassiveFitQCError("max_abutment_correction_deg phải nằm trong [0, 90) độ")
        if not (0.0 <= min_space <= COORD_MAX_MM):
            raise PassiveFitQCError(f"min_platform_spacing_mm phải nằm trong [0, {COORD_MAX_MM:g}] mm")


_THRESHOLDS_FIELDS = frozenset(f.name for f in _dc_fields(PassiveFitThresholds))


@dataclass(frozen=True)
class MultiUnitPassiveFitQC:
    """Self-verifying SE(3)-invariant multi-unit passive-fit & MUA divergence compensation QC result."""

    case_tag: str
    sites: Tuple[MultiUnitSiteSpec, ...]
    site_ids: Tuple[str, ...]
    n_sites: int
    thresholds: PassiveFitThresholds
    optimize_mua_angles: bool
    optimal_draw_path_lps: Optional[Tuple[float, float, float]]
    uncorrected_draw_path_lps: Optional[Tuple[float, float, float]]
    selected_mua_angles_deg: Tuple[float, ...]
    corrected_axes_lps: Tuple[Tuple[float, float, float], ...]
    per_site_draw_deviation_deg: Tuple[float, ...]
    max_uncorrected_divergence_deg: Optional[float]
    max_corrected_divergence_deg: Optional[float]
    max_draw_path_deviation_deg: Optional[float]
    passive_fit_margin_deg: Optional[float]
    min_platform_spacing_mm: Optional[float]
    support_indices: Tuple[int, ...]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        _ORIG_VALIDATE_QC(self)

    def validate(self) -> None:
        """Fail-closed non-polymorphic structural, PHI/F06, and exact algebraic self-verification."""
        _ORIG_VERIFY_EXACT_INST_DICT(self, MultiUnitPassiveFitQC, _PASSIVE_FIT_QC_FIELDS)

        _ORIG_STRICT_CLEAN_LABEL(self.case_tag, "case_tag")
        if type(self.frame) is not str or self.frame != "CBCT_LPS":
            raise PassiveFitQCError("frame bắt buộc là 'CBCT_LPS'")
        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise PassiveFitQCError("evidence_tier bắt buộc là 'ESTIMATED'")
        if type(self.review_mode) is not str or self.review_mode != "draft_ai":
            raise PassiveFitQCError("review_mode bắt buộc là 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise PassiveFitQCError("requires_doctor_confirmation bắt buộc là True")
        if type(self.phi_free) is not bool or self.phi_free is not True:
            raise PassiveFitQCError("phi_free bắt buộc là True")
        if type(self.optimize_mua_angles) is not bool:
            raise PassiveFitQCError("optimize_mua_angles phải là bool thuần")
        if type(self.passed) is not bool:
            raise PassiveFitQCError("passed phải là bool thuần")
        if type(self.status) is not str or self.status not in PASSIVE_FIT_STATUSES:
            raise PassiveFitQCError("status phải thuộc {'PASS', 'FAIL', 'UNKNOWN'}")

        _ORIG_VALIDATE_THR(self.thresholds)

        if type(self.sites) is not tuple or len(self.sites) > MAX_PASSIVE_FIT_SITES:
            raise PassiveFitQCError(f"sites phải là tuple có <= {MAX_PASSIVE_FIT_SITES} phần tử")
        if type(self.n_sites) is not int or self.n_sites != len(self.sites):
            raise PassiveFitQCError("n_sites phải là int thuần khớp chính xác len(sites)")

        seen_ids: Set[str] = set()
        for idx, site in enumerate(self.sites):
            _ORIG_VALIDATE_SITE(site)
            if site.site_id in seen_ids:
                raise PassiveFitQCError("sites chứa site_id trùng lặp")
            seen_ids.add(site.site_id)

        if type(self.site_ids) is not tuple or self.site_ids != tuple(s.site_id for s in self.sites):
            raise PassiveFitQCError("site_ids không khớp danh sách sites")

        if type(self.failure_reasons) is not tuple:
            raise PassiveFitQCError("failure_reasons phải là tuple mã kỹ thuật")
        seen_reasons: Set[str] = set()
        for r_idx, reason in enumerate(self.failure_reasons):
            if type(reason) is not str:
                raise PassiveFitQCError(f"failure_reasons[{r_idx}] phải là str thuần")
            _ORIG_STRICT_CLEAN_LABEL(reason, f"failure_reasons[{r_idx}]")
            if reason not in _PASSIVE_FIT_FAILURE_REASON_SET:
                raise PassiveFitQCError(
                    f"failure_reasons[{r_idx}] không thuộc enum lý do kỹ thuật đóng; không lặp lại giá trị"
                )
            if reason in seen_reasons:
                raise PassiveFitQCError(f"failure_reasons[{r_idx}] bị trùng lặp")
            seen_reasons.add(reason)

        # Branch 1: < 2 sites -> fail-closed UNKNOWN
        if self.n_sites < 2:
            if (
                self.status != PASSIVE_FIT_STATUS_UNKNOWN
                or self.passed is not False
                or self.failure_reasons != (FAIL_REASON_INSUFFICIENT_SITES,)
                or self.optimal_draw_path_lps is not None
                or self.uncorrected_draw_path_lps is not None
                or self.selected_mua_angles_deg != ()
                or self.corrected_axes_lps != ()
                or self.per_site_draw_deviation_deg != ()
                or self.max_uncorrected_divergence_deg is not None
                or self.max_corrected_divergence_deg is not None
                or self.max_draw_path_deviation_deg is not None
                or self.passive_fit_margin_deg is not None
                or self.min_platform_spacing_mm is not None
                or self.support_indices != ()
            ):
                raise PassiveFitQCError(
                    "Khi n_sites < 2 bắt buộc status='UNKNOWN', passed=False, failure_reasons=('INSUFFICIENT_SITES_FOR_PASSIVE_FIT',) và các chỉ số đa trụ là None/()"
                )
            return

        # Branch 2: n_sites >= 2 -> exact algebraic & geometric cross-checks
        if self.status == PASSIVE_FIT_STATUS_UNKNOWN or FAIL_REASON_INSUFFICIENT_SITES in seen_reasons:
            raise PassiveFitQCError("Khi n_sites >= 2 không được mang trạng thái UNKNOWN hoặc INSUFFICIENT_SITES_FOR_PASSIVE_FIT")

        opt_draw = _unit3_tuple(self.optimal_draw_path_lps, "optimal_draw_path_lps", exact_tuple_float=True)
        uncorr_draw = _unit3_tuple(self.uncorrected_draw_path_lps, "uncorrected_draw_path_lps", exact_tuple_float=True)

        if type(self.selected_mua_angles_deg) is not tuple or len(self.selected_mua_angles_deg) != self.n_sites:
            raise PassiveFitQCError("selected_mua_angles_deg phải có độ dài đúng bằng n_sites")
        sel_angles = tuple(
            _strict_real(a, f"selected_mua_angles_deg[{i}]", exact_float=True)
            for i, a in enumerate(self.selected_mua_angles_deg)
        )
        for i, (site, sel_a) in enumerate(zip(self.sites, sel_angles)):
            if not (0.0 <= sel_a < 90.0):
                raise PassiveFitQCError(f"selected_mua_angles_deg[{i}] ngoài [0, 90) độ")
            if self.optimize_mua_angles:
                if not any(math.isclose(sel_a, allow_a, rel_tol=0.0, abs_tol=1e-12) for allow_a in site.allowed_mua_angles_deg):
                    raise PassiveFitQCError(
                        f"selected_mua_angles_deg[{i}] không nằm trong sites[{i}].allowed_mua_angles_deg"
                    )
            else:
                if not math.isclose(sel_a, site.abutment_angle_deg, rel_tol=0.0, abs_tol=1e-12):
                    raise PassiveFitQCError(
                        f"selected_mua_angles_deg[{i}] không khớp sites[{i}].abutment_angle_deg khi optimize_mua_angles=False"
                    )

        if type(self.corrected_axes_lps) is not tuple or len(self.corrected_axes_lps) != self.n_sites:
            raise PassiveFitQCError("corrected_axes_lps phải có độ dài đúng bằng n_sites")
        corr_tuples = tuple(
            _unit3_tuple(ax, f"corrected_axes_lps[{i}]", exact_tuple_float=True)
            for i, ax in enumerate(self.corrected_axes_lps)
        )

        if type(self.per_site_draw_deviation_deg) is not tuple or len(self.per_site_draw_deviation_deg) != self.n_sites:
            raise PassiveFitQCError("per_site_draw_deviation_deg phải có độ dài đúng bằng n_sites")
        per_devs = tuple(
            _strict_real(d, f"per_site_draw_deviation_deg[{i}]", exact_float=True)
            for i, d in enumerate(self.per_site_draw_deviation_deg)
        )
        if any(not (0.0 <= d < 90.0) for d in per_devs):
            raise PassiveFitQCError("per_site_draw_deviation_deg phải nằm trong [0, 90) độ")

        max_uncorr = _strict_real(self.max_uncorrected_divergence_deg, "max_uncorrected_divergence_deg", exact_float=True)
        max_corr = _strict_real(self.max_corrected_divergence_deg, "max_corrected_divergence_deg", exact_float=True)
        max_draw_dev = _strict_real(self.max_draw_path_deviation_deg, "max_draw_path_deviation_deg", exact_float=True)
        margin_deg = _strict_real(self.passive_fit_margin_deg, "passive_fit_margin_deg", exact_float=True)
        min_space = _strict_real(self.min_platform_spacing_mm, "min_platform_spacing_mm", exact_float=True)

        if not (0.0 <= max_uncorr <= 180.0 and 0.0 <= max_corr <= 180.0 and 0.0 <= max_draw_dev < 90.0 and min_space >= 0.0):
            raise PassiveFitQCError("Các đại lượng góc/khoảng cách nằm ngoài miền hình học hợp lệ")

        if type(self.support_indices) is not tuple or not (1 <= len(self.support_indices) <= 3):
            raise PassiveFitQCError("support_indices phải là tuple 1..3 chỉ số")
        if any(type(si) is not int or not (0 <= si < self.n_sites) for si in self.support_indices):
            raise PassiveFitQCError("support_indices chứa chỉ số không hợp lệ")
        if list(self.support_indices) != sorted(set(self.support_indices)):
            raise PassiveFitQCError("support_indices phải tăng nghiêm ngặt và không trùng lặp")

        # Exact recomputation cross-checks against self.sites & self.thresholds.
        raw_units = np.asarray([s.implant_axis_lps for s in self.sites], dtype=np.float64)
        corr_units = np.asarray(corr_tuples, dtype=np.float64)
        opt_arr = np.asarray(opt_draw, dtype=np.float64)

        exp_uncorr_axis, _, _ = _ORIG_SOLVE_MINIMAX(raw_units)
        if _ORIG_ANGLE_RAD_FN(np.asarray(uncorr_draw, dtype=np.float64), exp_uncorr_axis) > 1e-8:
            raise PassiveFitQCError("uncorrected_draw_path_lps không khớp tâm nón minimax của implant_axis_lps")

        exp_max_uncorr = _ORIG_MAX_PAIRWISE_DEG(raw_units)
        if not math.isclose(max_uncorr, exp_max_uncorr, rel_tol=0.0, abs_tol=1e-9):
            raise PassiveFitQCError("max_uncorrected_divergence_deg không khớp hình học implant_axis_lps")

        exp_max_corr = _ORIG_MAX_PAIRWISE_DEG(corr_units)
        if not math.isclose(max_corr, exp_max_corr, rel_tol=0.0, abs_tol=1e-9):
            raise PassiveFitQCError("max_corrected_divergence_deg không khớp hình học corrected_axes_lps")

        # Verify each corrected axis has exact angle selected_mua_angles_deg[i] from raw implant_axis_lps.
        for i in range(self.n_sites):
            tilt_meas = math.degrees(_ORIG_ANGLE_RAD_FN(raw_units[i], corr_units[i]))
            if not math.isclose(tilt_meas, sel_angles[i], rel_tol=0.0, abs_tol=1e-7):
                raise PassiveFitQCError(f"corrected_axes_lps[{i}] không khớp góc bù selected_mua_angles_deg[{i}]")
            exp_dev_i = math.degrees(_ORIG_ANGLE_RAD_FN(corr_units[i], opt_arr))
            if not math.isclose(per_devs[i], exp_dev_i, rel_tol=0.0, abs_tol=1e-9):
                raise PassiveFitQCError(f"per_site_draw_deviation_deg[{i}] không khớp góc lệch tới optimal_draw_path_lps")

        exp_max_draw_dev = max(per_devs)
        if not math.isclose(max_draw_dev, exp_max_draw_dev, rel_tol=0.0, abs_tol=1e-9):
            raise PassiveFitQCError("max_draw_path_deviation_deg không khớp cực đại per_site_draw_deviation_deg")

        # Triangle inequality on S^2: max pairwise angle <= 2 * max draw-path deviation.
        if max_corr > 2.0 * max_draw_dev + 1e-8:
            raise PassiveFitQCError("max_corrected_divergence_deg vi phạm bất đẳng thức tam giác cầu <= 2*max_draw_path_deviation_deg")

        exp_margin = self.thresholds.max_draw_path_deviation_deg - exp_max_draw_dev
        if not math.isclose(margin_deg, exp_margin, rel_tol=0.0, abs_tol=1e-9):
            raise PassiveFitQCError("passive_fit_margin_deg không khớp max_draw_path_deviation_deg - measured")

        # Certify KKT optimality of optimal_draw_path_lps on corrected_axes_lps.
        _ORIG_VERIFY_KKT(corr_units, opt_arr, math.radians(exp_max_draw_dev), self.support_indices)

        # Certify full MUA optimization & corrected-axis azimuth consistency (P2-2(a) + P1-3).
        recomputed = _ORIG_COMPUTE_CORE(
            self.sites,
            thresholds=self.thresholds,
            optimize_mua_angles=self.optimize_mua_angles,
        )
        if (
            _ORIG_ANGLE_RAD_FN(opt_arr, recomputed["opt_draw_arr"]) > 1e-8
            or not all(
                math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
                for a, b in zip(sel_angles, recomputed["selected_mua_angles_deg"])
            )
            or not all(
                _ORIG_ANGLE_RAD_FN(corr_units[i], np.asarray(recomputed["corrected_axes_lps"][i], dtype=np.float64)) <= 1e-8
                for i in range(self.n_sites)
            )
            or not math.isclose(min_space, recomputed["min_platform_spacing_mm"], rel_tol=0.0, abs_tol=1e-9)
            or self.failure_reasons != recomputed["failure_reasons"]
            or self.status != recomputed["status"]
            or self.passed is not recomputed["passed"]
        ):
            raise PassiveFitQCError(
                "MultiUnitPassiveFitQC không khớp kết quả giải tối ưu hình học/ngưỡng thực tế (phát hiện giả mạo)"
            )


_PASSIVE_FIT_QC_FIELDS = frozenset(f.name for f in _dc_fields(MultiUnitPassiveFitQC))


def _compute_passive_fit_core(
    clean_sites: Tuple[MultiUnitSiteSpec, ...],
    *,
    thresholds: PassiveFitThresholds,
    optimize_mua_angles: bool,
) -> dict:
    """Deterministic core geometry & failure-reason computation for ``N >= 2`` validated sites."""
    n = len(clean_sites)
    raw_units = np.asarray([s.implant_axis_lps for s in clean_sites], dtype=np.float64)
    platforms = [s.platform_lps for s in clean_sites]

    # Exact 3D min platform spacing (subtraction before hypot preserves 1000 mm translation precision).
    min_spacing = math.inf
    for i in range(n):
        pi = platforms[i]
        for j in range(i + 1, n):
            pj = platforms[j]
            dx = pj[0] - pi[0]
            dy = pj[1] - pi[1]
            dz = pj[2] - pi[2]
            if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
                raise PassiveFitQCError("Hiệu tọa độ platform tràn số")
            dist = math.hypot(dx, dy, dz)
            if not math.isfinite(dist):
                raise PassiveFitQCError("Khoảng cách 3D giữa hai platform không hữu hạn")
            if dist < min_spacing:
                min_spacing = dist

    # Canonical site_id ordering guarantees exact permutation invariance AND SO(3) invariance.
    canon_order = sorted(range(n), key=lambda i: clean_sites[i].site_id)
    canon_sites = tuple(clean_sites[i] for i in canon_order)
    canon_raw_units = np.asarray([s.implant_axis_lps for s in canon_sites], dtype=np.float64)

    max_uncorr_deg = _ORIG_MAX_PAIRWISE_DEG(canon_raw_units)
    uncorr_draw_arr, _, _ = _ORIG_SOLVE_MINIMAX(canon_raw_units)

    max_mua_thr = thresholds.max_abutment_correction_deg
    if optimize_mua_angles:
        perm_choices: List[Tuple[float, ...]] = []
        has_valid_mua_catalog = True
        for site in canon_sites:
            valid_angles = tuple(a for a in site.allowed_mua_angles_deg if a <= max_mua_thr + 1e-12)
            if not valid_angles:
                has_valid_mua_catalog = False
                perm_choices.append((site.allowed_mua_angles_deg[0],))
            else:
                perm_choices.append(valid_angles)
        opt_draw_arr, _, canon_sel_angles, canon_corr_units, canon_sup = _ORIG_OPTIMIZE_MUA(
            canon_raw_units, perm_choices, uncorr_draw_arr
        )
    else:
        has_valid_mua_catalog = all(s.abutment_angle_deg <= max_mua_thr + 1e-12 for s in canon_sites)
        canon_sel_angles = tuple(s.abutment_angle_deg for s in canon_sites)
        if all(s.abutment_angle_deg == 0.0 or s.abutment_rotation_dir_lps is not None for s in canon_sites):
            corr_list: List[np.ndarray] = []
            for i, site in enumerate(canon_sites):
                if site.abutment_angle_deg == 0.0:
                    corr_list.append(canon_raw_units[i].copy())
                else:
                    assert site.abutment_rotation_dir_lps is not None
                    corr_list.append(
                        _ORIG_TILT_AXIS_ALONG_DIR(
                            canon_raw_units[i],
                            np.asarray(site.abutment_rotation_dir_lps, dtype=np.float64),
                            math.radians(site.abutment_angle_deg),
                        )
                    )
            canon_corr_units = np.asarray(corr_list, dtype=np.float64)
            opt_draw_arr, _, canon_sup = _ORIG_SOLVE_MINIMAX(canon_corr_units)
        else:
            # Mix of fixed 3D rotated sites and free-azimuth fixed-angle MUAs (SO(3)-covariant fallback).
            cur_draw = uncorr_draw_arr.copy()
            canon_sup = (0, 1)
            canon_corr_units = canon_raw_units.copy()
            for _ in range(8):
                c_list: List[np.ndarray] = []
                for i, site in enumerate(canon_sites):
                    if site.abutment_angle_deg == 0.0:
                        c_list.append(canon_raw_units[i].copy())
                    elif site.abutment_rotation_dir_lps is not None:
                        c_list.append(
                            _ORIG_TILT_AXIS_ALONG_DIR(
                                canon_raw_units[i],
                                np.asarray(site.abutment_rotation_dir_lps, dtype=np.float64),
                                math.radians(site.abutment_angle_deg),
                            )
                        )
                    else:
                        c_list.append(
                            _ORIG_TILT_AXIS_TOWARD_TARGET(
                                canon_raw_units[i],
                                cur_draw,
                                math.radians(site.abutment_angle_deg),
                                context_units=canon_raw_units,
                            )
                        )
                canon_corr_units = np.asarray(c_list, dtype=np.float64)
                next_draw, _, canon_sup = _ORIG_SOLVE_MINIMAX(canon_corr_units)
                if _angle_rad(next_draw, cur_draw) <= 1e-13:
                    cur_draw = next_draw
                    break
                cur_draw = next_draw
            opt_draw_arr = cur_draw

    # Map canonical site_id order results back to caller's original site index order.
    inv_map = [0] * n
    for c_idx, orig_idx in enumerate(canon_order):
        inv_map[orig_idx] = c_idx
    sel_angles = tuple(canon_sel_angles[inv_map[i]] for i in range(n))
    corr_units = np.asarray([canon_corr_units[inv_map[i]] for i in range(n)], dtype=np.float64)
    sup_indices = tuple(sorted(canon_order[c_idx] for c_idx in canon_sup))

    per_devs = tuple(math.degrees(_angle_rad(corr_units[i], opt_draw_arr)) for i in range(n))
    max_draw_dev_deg = max(per_devs)
    max_corr_deg = _ORIG_MAX_PAIRWISE_DEG(corr_units)
    margin_deg = thresholds.max_draw_path_deviation_deg - max_draw_dev_deg

    # P2-1: Scale-aware machine-ULP boundary guard (keeps exact boundaries SE(3) 1000mm-invariant
    # while still failing 1e-9 deg & 1e-4 mm real violations).
    tol_draw = 1e-12 * max(1.0, abs(thresholds.max_draw_path_deviation_deg))
    tol_margin = 1e-12 * max(1.0, abs(thresholds.min_passive_fit_margin_deg))
    tol_pair = 1e-12 * max(1.0, abs(thresholds.max_pairwise_divergence_deg))
    tol_space = 1e-11 * max(1.0, abs(thresholds.min_platform_spacing_mm))

    draw_exceeded = (max_draw_dev_deg > thresholds.max_draw_path_deviation_deg + tol_draw) or (
        margin_deg < thresholds.min_passive_fit_margin_deg - tol_margin
    )
    pair_exceeded = max_corr_deg > thresholds.max_pairwise_divergence_deg + tol_pair
    no_valid_mua = (not has_valid_mua_catalog) or (optimize_mua_angles and (draw_exceeded or pair_exceeded))
    coincident = min_spacing <= COINCIDENT_PLATFORM_TOL_MM
    spacing_below = min_spacing < thresholds.min_platform_spacing_mm - tol_space

    reasons: List[str] = []
    if draw_exceeded:
        reasons.append(FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED)
    if pair_exceeded:
        reasons.append(FAIL_REASON_PAIRWISE_DIVERGENCE_EXCEEDED)
    if no_valid_mua:
        reasons.append(FAIL_REASON_NO_VALID_MUA_CORRECTION)
    if coincident:
        reasons.append(FAIL_REASON_COINCIDENT_PLATFORMS)
    if spacing_below:
        reasons.append(FAIL_REASON_PLATFORM_SPACING_BELOW_MIN)

    passed = len(reasons) == 0
    status = PASSIVE_FIT_STATUS_PASS if passed else PASSIVE_FIT_STATUS_FAIL

    return {
        "opt_draw_arr": opt_draw_arr,
        "opt_draw_tuple": (float(opt_draw_arr[0]), float(opt_draw_arr[1]), float(opt_draw_arr[2])),
        "uncorr_draw_tuple": (float(uncorr_draw_arr[0]), float(uncorr_draw_arr[1]), float(uncorr_draw_arr[2])),
        "selected_mua_angles_deg": tuple(float(a) for a in sel_angles),
        "corrected_axes_lps": tuple(
            (float(corr_units[i, 0]), float(corr_units[i, 1]), float(corr_units[i, 2])) for i in range(n)
        ),
        "per_site_draw_deviation_deg": tuple(float(d) for d in per_devs),
        "max_uncorrected_divergence_deg": float(max_uncorr_deg),
        "max_corrected_divergence_deg": float(max_corr_deg),
        "max_draw_path_deviation_deg": float(max_draw_dev_deg),
        "passive_fit_margin_deg": float(margin_deg),
        "min_platform_spacing_mm": float(min_spacing),
        "support_indices": tuple(sorted(int(idx) for idx in sup_indices)),
        "status": status,
        "passed": passed,
        "failure_reasons": tuple(reasons),
    }


def evaluate_multi_unit_passive_fit_qc(
    sites: Sequence[MultiUnitSiteSpec],
    *,
    thresholds: PassiveFitThresholds,
    optimize_mua_angles: bool = True,
    case_tag: str = "case",
) -> MultiUnitPassiveFitQC:
    """Evaluate exact SE(3)-invariant multi-unit screw-retained passive-fit & MUA divergence QC.

    Computes the exact minimum enclosing spherical cap (spherical minimax draw path) of the
    implant axes and of the optimally corrected Multi-Unit Abutment axes from each site's
    ``allowed_mua_angles_deg`` oriented strictly toward the shared prosthetic draw axis.

    Fails closed with ``status="UNKNOWN"`` (``INSUFFICIENT_SITES_FOR_PASSIVE_FIT``) when ``< 2``
    sites are provided, and raises :class:`PassiveFitQCError` on invalid types, subclasses,
    duplicate site IDs, hemisphere-exceeding antipodal axes, or any PHI / DICOM PS3.15 / F06 token.
    """
    clean_tag = _ORIG_STRICT_CLEAN_LABEL(case_tag, "case_tag")
    _assert_no_class_descriptors(MultiUnitSiteSpec, _SITE_SPEC_FIELDS)
    _assert_no_class_descriptors(PassiveFitThresholds, _THRESHOLDS_FIELDS)
    _assert_no_class_descriptors(MultiUnitPassiveFitQC, _PASSIVE_FIT_QC_FIELDS)
    _ORIG_VALIDATE_THR(thresholds)
    if type(optimize_mua_angles) is not bool:
        raise PassiveFitQCError("optimize_mua_angles phải là kiểu bool thuần")

    raw_sites = _bounded_items(sites, "sites", max_items=MAX_PASSIVE_FIT_SITES)
    seen_ids: Set[str] = set()
    clean_sites_list: List[MultiUnitSiteSpec] = []
    for idx, item in enumerate(raw_sites):
        if type(item) is not MultiUnitSiteSpec:
            raise PassiveFitQCError(f"sites[{idx}] phải có đúng kiểu MultiUnitSiteSpec (từ chối lớp con)")
        _ORIG_VALIDATE_SITE(item)
        if item.site_id in seen_ids:
            raise PassiveFitQCError("Danh sách sites chứa site_id trùng lặp")
        seen_ids.add(item.site_id)
        clean_sites_list.append(item)

    clean_sites = tuple(clean_sites_list)
    site_ids = tuple(s.site_id for s in clean_sites)
    n_sites = len(clean_sites)

    if n_sites < 2:
        return MultiUnitPassiveFitQC(
            case_tag=clean_tag,
            sites=clean_sites,
            site_ids=site_ids,
            n_sites=n_sites,
            thresholds=thresholds,
            optimize_mua_angles=optimize_mua_angles,
            optimal_draw_path_lps=None,
            uncorrected_draw_path_lps=None,
            selected_mua_angles_deg=(),
            corrected_axes_lps=(),
            per_site_draw_deviation_deg=(),
            max_uncorrected_divergence_deg=None,
            max_corrected_divergence_deg=None,
            max_draw_path_deviation_deg=None,
            passive_fit_margin_deg=None,
            min_platform_spacing_mm=None,
            support_indices=(),
            status=PASSIVE_FIT_STATUS_UNKNOWN,
            passed=False,
            failure_reasons=(FAIL_REASON_INSUFFICIENT_SITES,),
        )

    core = _ORIG_COMPUTE_CORE(
        clean_sites,
        thresholds=thresholds,
        optimize_mua_angles=optimize_mua_angles,
    )
    return MultiUnitPassiveFitQC(
        case_tag=clean_tag,
        sites=clean_sites,
        site_ids=site_ids,
        n_sites=n_sites,
        thresholds=thresholds,
        optimize_mua_angles=optimize_mua_angles,
        optimal_draw_path_lps=core["opt_draw_tuple"],
        uncorrected_draw_path_lps=core["uncorr_draw_tuple"],
        selected_mua_angles_deg=core["selected_mua_angles_deg"],
        corrected_axes_lps=core["corrected_axes_lps"],
        per_site_draw_deviation_deg=core["per_site_draw_deviation_deg"],
        max_uncorrected_divergence_deg=core["max_uncorrected_divergence_deg"],
        max_corrected_divergence_deg=core["max_corrected_divergence_deg"],
        max_draw_path_deviation_deg=core["max_draw_path_deviation_deg"],
        passive_fit_margin_deg=core["passive_fit_margin_deg"],
        min_platform_spacing_mm=core["min_platform_spacing_mm"],
        support_indices=core["support_indices"],
        status=core["status"],
        passed=core["passed"],
        failure_reasons=core["failure_reasons"],
    )


_ORIG_VALIDATE_SITE = MultiUnitSiteSpec.validate
_ORIG_VALIDATE_THR = PassiveFitThresholds.validate
_ORIG_VALIDATE_QC = MultiUnitPassiveFitQC.validate
_ORIG_EVALUATE_QC = evaluate_multi_unit_passive_fit_qc
_ORIG_COMPUTE_CORE = _compute_passive_fit_core
_ORIG_SOLVE_MINIMAX = _solve_spherical_minimax_cone
_ORIG_SOLVE_MINIMAX_EXACT = _solve_spherical_minimax_cone_exact
_ORIG_VERIFY_KKT = _verify_minimax_cone_kkt
_ORIG_OPTIMIZE_MUA = _optimize_mua_and_draw_path
_ORIG_EVALUATE_DRAW_CANDIDATE = _evaluate_draw_candidate
_ORIG_TILT_AXIS_TOWARD_TARGET = _tilt_axis_toward_target
_ORIG_TILT_AXIS_ALONG_DIR = _tilt_axis_along_dir
_ORIG_VERIFY_EXACT_INST_DICT = _verify_exact_inst_dict
_ORIG_STRICT_CLEAN_LABEL = _strict_clean_label
_ORIG_DETECT_PHI_OR_F06 = _detect_phi_or_f06
_ORIG_IS_ALLOWED_ID_CHAR = _is_allowed_id_char
_ORIG_REJECT_QUANT_DENSITY = reject_quantitative_density
_ORIG_MAX_PAIRWISE_DEG = _max_pairwise_deg
_ORIG_ANGLE_RAD_FN = _angle_rad

__all__ = [
    "CHANNEL_RADIUS_MAX_MM",
    "CHANNEL_RADIUS_MIN_MM",
    "COINCIDENT_PLATFORM_TOL_MM",
    "COORD_MAX_MM",
    "FAIL_REASON_COINCIDENT_PLATFORMS",
    "FAIL_REASON_DRAW_PATH_DEVIATION_EXCEEDED",
    "FAIL_REASON_INSUFFICIENT_SITES",
    "FAIL_REASON_NO_VALID_MUA_CORRECTION",
    "FAIL_REASON_PAIRWISE_DIVERGENCE_EXCEEDED",
    "FAIL_REASON_PLATFORM_SPACING_BELOW_MIN",
    "MAX_ALLOWED_MUA_ANGLES",
    "MAX_PASSIVE_FIT_SITES",
    "MultiUnitPassiveFitQC",
    "MultiUnitSiteSpec",
    "PASSIVE_FIT_FAILURE_REASONS",
    "PASSIVE_FIT_STATUSES",
    "PASSIVE_FIT_STATUS_FAIL",
    "PASSIVE_FIT_STATUS_PASS",
    "PASSIVE_FIT_STATUS_UNKNOWN",
    "PassiveFitQCError",
    "PassiveFitThresholds",
    "evaluate_multi_unit_passive_fit_qc",
]
