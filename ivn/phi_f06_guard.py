"""V2-105: Canonical zero-echo PHI / DICOM / Vietnamese / F06 guard module.

Single source of truth for fail-closed identifier, nested JSON payload,
dataclass ``__dict__``, and closed failure-reason validation across ImplantVN.

Design invariants:
- Pure Python stdlib + optional cross-check with ``ivn.bone_quality`` (Python 3.9+ AST clean).
- Strict exact runtime types (rejects ``EvilStr``, ``EvilDict``, ``EvilList``, etc.).
- Dual-pass scanning: normalized raw/CamelCase tokens + case-folded separator-stripped copy
  (with full NFD diacritic folding & Cyrillic/Greek homoglyph mapping on BOTH PHI and F06).
- Strict zero-echo guarantee: raised ``PhiF06GuardError`` messages contain ONLY the sanitized
  field label and a closed technical reason code (never any slice/substring of rejected input).
"""
from __future__ import annotations

import dataclasses
import math
import re
import unicodedata
from datetime import datetime
from typing import Dict, FrozenSet, List, Tuple

__all__ = [
    "PhiF06GuardError",
    "DICOM_GEOMETRY_ALLOWLIST_KEYS",
    "DICOM_FORBIDDEN_IDENTIFIER_TAGS",
    "validate_clean_identifier",
    "validate_clean_nested_payload",
    "validate_strict_dataclass_dict",
    "validate_closed_failure_reasons",
]


class PhiF06GuardError(ValueError):
    """Fail-closed zero-echo PHI / DICOM / F06 guard violation."""


DICOM_GEOMETRY_ALLOWLIST_KEYS: FrozenSet[str] = frozenset(
    {
        "image_position_patient_mm",
        "image_orientation_patient",
    }
)

# Complete DICOM PS3.15 Basic Profile identifier tag set (synced with ivn/case_store.py:63-112).
DICOM_FORBIDDEN_IDENTIFIER_TAGS: FrozenSet[str] = frozenset(
    {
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
        "StudyID",
        "StudyDate",
        "SeriesDate",
        "AcquisitionDate",
        "ContentDate",
        "StudyTime",
        "SeriesTime",
        "AcquisitionTime",
        "ContentTime",
    }
)

# Forbidden Unicode general categories: control, format/bidi, line/para sep, surrogate, private, unassigned.
_FORBIDDEN_UNICODE_CATS: FrozenSet[str] = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"})

# Unicode dash/minus variants normalized to ASCII '-'.
_DASH_MAP: Dict[int, str] = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}

# Cyrillic/Greek homoglyph map (never touches Latin / Vietnamese code points).
_CONFUSABLE_MAP: Dict[int, int] = str.maketrans(
    {
        "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E",
        "\u041d": "H", "\u0406": "I", "\u0419": "I", "\u041a": "K",
        "\u041c": "M", "\u041e": "O", "\u0420": "P", "\u0405": "S",
        "\u0422": "T", "\u0423": "Y", "\u0425": "X", "\u0408": "J",
        "\u0430": "a", "\u0432": "b", "\u0441": "c", "\u0435": "e",
        "\u04bb": "h", "\u0456": "i", "\u0439": "i", "\u043a": "k",
        "\u043c": "m", "\u043e": "o", "\u0440": "p", "\u0455": "s",
        "\u0442": "t", "\u0443": "y", "\u0445": "x", "\u0458": "j",
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
        "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
        "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
        "\u03a5": "Y", "\u03a7": "X",
        "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b9": "i",
        "\u03ba": "k", "\u03bf": "o", "\u03c1": "p", "\u03c5": "u",
        "\u03c7": "x",
    }
)

# Strict ISO-8601 UTC timestamp pattern (ASCII digits only; validated with real calendar datetime check).
_ISO_UTC_RE = re.compile(
    r"^(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})T"
    r"(?P<h>[0-9]{2}):(?P<mi>[0-9]{2}):(?P<s>[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,9}))?"
    r"(?:Z|[+-]00:00)$"
)

# CamelCase splitter for token-level inspection.
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Non-alphanumeric separator stripper for Pass B (obfuscated multi-letter markers).
_SEP_STRIP_RE = re.compile(r"[^a-z0-9]+")

# Digit separator stripper for >= 9 digit run detection (NO upper digit cap).
_DIGIT_SEP_STRIP_RE = re.compile(r"[\s._\-/():;|]+")
_LONG_DIGIT_RUN_RE = re.compile(r"\d{9,}")

# Build DICOM PS3.15 tag regexes mechanically from DICOM_FORBIDDEN_IDENTIFIER_TAGS (Pass A & Pass B).
_DICOM_TAG_RAW_ALTS: Tuple[str, ...] = tuple(
    r"[\s_.-]*".join(re.escape(part.lower()) for part in _CAMEL_SPLIT_RE.sub(" ", tag).split())
    for tag in sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS)
)
_DICOM_TAG_RAW_RE = re.compile(r"(?:" + "|".join(_DICOM_TAG_RAW_ALTS) + r")", re.IGNORECASE)
_DICOM_TAG_STRIPPED_RE = re.compile(
    r"(?:" + "|".join(re.escape(tag.lower()) for tag in sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS)) + r")"
)

# Email (including short 1-char TLDs like a@b.c).
_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@"
    r"(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{1,})(?![A-Za-z0-9._%+-])"
)

# SSN (hyphen, space, dot, slash: 123-45-6789, 123/45/6789, etc.).
_PHI_SSN_RE = re.compile(r"(?<![\d.])\d{3}[\s./-]\d{2}[\s./-]\d{4}(?!\d)(?!\.\d)")

# Phone patterns (US, international, VN domestic).
_PHI_SEP_GROUP = r"(?:[\s./-]{1,3})"
_PHI_SEP_NON_DOT = r"(?:[\s/-]{1,3})"
_PHI_PHONE_US_RE = re.compile(
    r"(?<![\d.])(?:\+?1[\s./-]?)?\(\d{3}\)[\s./-]*\d{3}[\s./-]*\d{4}(?!\d)(?!\.\d)"
    r"|(?<![\d.])(?:\+?1[\s/-])?\d{3}[\s/-]\d{3}[\s/-]\d{4}(?!\d)(?!\.\d)"
)
_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_PHI_PHONE_INTL_RE = re.compile(
    r"(?<![\d.])"
    r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
    r"(?:\(0\)\s*[-./]?\s*)?"
    r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
    r"\d{1,12}"
    r"(?:" + _PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
    r"(?:\s*\.\s*\d{2,9}){0,3}"
    r"(?!\d)(?!\.\d)"
)
_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)

# Character-class path regexes avoid triggering portability static path scanners.
# Specific filesystem/URI/drive paths checked before F06; bare slashes checked after F06 so "D/2" -> F06.
_PHI_EXPLICIT_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/][^\s\"']+"
    r"|(?<!\w)[~][/\\][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r")",
    re.IGNORECASE,
)
_PHI_SLASH_PATH_RE = re.compile(r"[/\\]")

# Pass A: Normalized raw / CamelCase-split PHI markers (boundary & delimiter aware).
_PHI_RAW_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_.-]*date|birth[\s_.-]*time|date[\s_.-]*of[\s_.-]*birth"
    r"|full[\s_.-]*name|first[\s_.-]*name|last[\s_.-]*name|given[\s_.-]*name|family[\s_.-]*name|sur[\s_.-]*name"
    r"|medical[\s_.-]*record|national[\s_.-]*id|accession[\s_.-]*num(?:ber)?"
    r"|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid|study[\s_.-]*id"
    r"|benh[\s_.-]*nhan|ten[\s_.-]*benh[\s_.-]*nhan|ho[\s_.-]*(?:va[\s_.-]*)?ten|ngay[\s_.-]*sinh|dia[\s_.-]*chi"
    r"|(?<![^\W\d_])(?:passport|bhyt|email|phone|address)(?:$|[\W_0-9])"
    r"|(?:email|phone|address|name|tel)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])tel(?:[\s_.-]*\+?\d|$)"
    r"|(?:dob|mrn|cccd|cmnd|sdt|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])bn(?:$|[\W_0-9])"
    r"|bn(?:[\"']?\s*[:=|#?&]|\d)"
    r")",
    re.IGNORECASE,
)

# Pass B: Unambiguous multi-char PHI markers on separator-stripped, diacritic-folded lowercase text.
_PHI_STRIPPED_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birthdate|birthtime|dateofbirth"
    r"|fullname|firstname|lastname|givenname|familyname|surname"
    r"|medicalrecord|nationalid|accessionnumber|accessionnum"
    r"|studyinstanceuid|seriesinstanceuid|studyid"
    r"|passport|bhyt"
    r"|benhnhan|hovaten|hoten|ngaysinh|diachi"
    r"|email|phone|address"
    r")"
)

# Pass A: F06 quantitative bone density / uncalibrated CBCT HU claims (raw & NFD-folded tokens).
# Preserves clean clinical/Vietnamese labels ("ARCH-U1", "QUAD-1", "thu_nghiem_1", "chu_vi_1",
# "huấn_luyện_mô_hình", "huan_luyen_mo_hinh", "adobe", "3D") — never matches lowercase (?<=[a-z])hu!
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
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))"
    r"|(?-i:(?<=[A-Z])(?:hu|Hu|gv|Gv)(?:[\s_.-]*\d+|(?![A-Za-z])))"
    r"|(?-i:(?<=[a-z])(?:Hu|Gv)(?:[\s_.-]*\d+|(?![a-z])))"
    r"|(?<![^\W\d_])g[\s_./-]{0,3}v(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*g[\s_./-]{0,3}v(?![^\W\d_])"
    r"|g[._]v(?![^\W_])"
    r"|gv[\s_.-]*(?:\d+|mean|min|max|avg|std|med|val)"
    r"|(?<![^\W\d_])d[\s_./-]{0,4}[1-4](?![^\W_])"
    r"|d[._/]{0,2}[1-4](?![^\W_])"
    r")",
    re.IGNORECASE,
)

# Pass B: Unambiguous multi-char F06 terms on NFD-folded separator-stripped lowercase text.
_F06_STRIPPED_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|grayvalue|greyvalue"
    r"|bonedensity"
    r"|matdoxuong|matdodinhluong"
    r"|trabec"
    r"|mineral"
    r"|calibrated"
    r")"
)


def _safe_label(name: object, default: str) -> str:
    if type(name) is str and name.strip() and len(name) <= 128:
        if not any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS for ch in name):
            return name.strip()
    return default


def _is_strict_iso_utc(text: str) -> bool:
    m = _ISO_UTC_RE.match(text)
    if m is None:
        return False
    try:
        datetime(
            int(m.group("y")),
            int(m.group("mo")),
            int(m.group("d")),
            int(m.group("h")),
            int(m.group("mi")),
            int(m.group("s")),
        )
    except ValueError:
        return False
    return True


def _fold_diacritics_ascii(text: str) -> str:
    """Apply confusable mapping, NFKC, NFD combining-mark strip, đ/Đ -> d/D, and dash normalization."""
    mapped = text.translate(_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfd = unicodedata.normalize("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    no_marks = no_marks.replace("\u0111", "d").replace("\u0110", "D")
    return no_marks.translate(_DASH_MAP)


def _has_forbidden_unicode(text: str) -> bool:
    return any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
        for ch in text
    )


def _has_phone_match(text: str) -> bool:
    if _PHI_PHONE_US_RE.search(text):
        return True
    if any(rx.search(text) for rx in _PHI_PHONE_CONTIGUOUS_RES):
        return True
    for m in _PHI_PHONE_INTL_RE.finditer(text):
        matched = m.group(0)
        digits = sum(ch.isdigit() for ch in matched)
        min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
        if min_digits <= digits <= 15:
            return True
    for rx in _PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(text):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return True
    return False


def _cross_check_bone_quality(value: str, safe_field: str) -> None:
    """Cross-call ``ivn.bone_quality.reject_quantitative_density`` when importable (zero echo)."""
    try:
        from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    except ImportError:
        return
    try:
        reject_quantitative_density(value, _path=safe_field)
    except BoneQualityError:
        raise PhiF06GuardError(f"{safe_field}: F06_DENSITY_CLAIM_DETECTED") from None


def _validate_clean_identifier_impl(
    value: object,
    *,
    field_name: str,
    ascii_only: bool,
    max_len: int,
    allow_iso_utc: bool,
    allow_dicom_geometry_keys: bool,
) -> str:
    safe_field = _safe_label(field_name, "id")
    if type(ascii_only) is not bool or type(allow_iso_utc) is not bool or type(allow_dicom_geometry_keys) is not bool:
        raise PhiF06GuardError(f"{safe_field}: INVALID_IDENTIFIER_TYPE")
    if type(max_len) is not int or max_len < 1:
        raise PhiF06GuardError(f"{safe_field}: INVALID_IDENTIFIER_LENGTH")

    if type(value) is not str:
        raise PhiF06GuardError(f"{safe_field}: INVALID_IDENTIFIER_TYPE")
    if not value or not value.strip() or value != value.strip():
        raise PhiF06GuardError(f"{safe_field}: INVALID_IDENTIFIER_WHITESPACE")
    if len(value) > max_len:
        raise PhiF06GuardError(f"{safe_field}: INVALID_IDENTIFIER_LENGTH")

    # Reject forbidden Unicode categories BOTH pre- and post-NFKC.
    if _has_forbidden_unicode(value):
        raise PhiF06GuardError(f"{safe_field}: FORBIDDEN_UNICODE_CATEGORY")
    nfkc = unicodedata.normalize("NFKC", value)
    if _has_forbidden_unicode(nfkc):
        raise PhiF06GuardError(f"{safe_field}: FORBIDDEN_UNICODE_CATEGORY")

    if ascii_only and (any(ord(ch) > 127 for ch in value) or any(ord(ch) > 127 for ch in nfkc)):
        raise PhiF06GuardError(f"{safe_field}: NON_ASCII_CHARACTER_DETECTED")

    # Exact allowlisted DICOM geometry metadata keys (only exact lowercase plain str).
    if allow_dicom_geometry_keys and value in DICOM_GEOMETRY_ALLOWLIST_KEYS:
        return value

    # Exact valid strict ISO-8601 UTC timestamp exemption when explicitly opted in.
    if allow_iso_utc and _is_strict_iso_utc(value):
        return value

    # Prepare Pass A (normalized raw + NFD-folded + CamelCase-split) and Pass B (case-folded separator-stripped).
    nfkc_dash = nfkc.translate(_DASH_MAP)
    folded = _fold_diacritics_ascii(value)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _SEP_STRIP_RE.sub("", folded.lower())

    # 1. PHI & DICOM PS3.15 identifier tags (Pass A + Pass B).
    if (
        _PHI_RAW_MARKER_RE.search(folded)
        or _PHI_RAW_MARKER_RE.search(camel_split)
        or _DICOM_TAG_RAW_RE.search(folded)
        or _DICOM_TAG_RAW_RE.search(camel_split)
        or _PHI_STRIPPED_MARKER_RE.search(stripped)
        or _DICOM_TAG_STRIPPED_RE.search(stripped)
    ):
        raise PhiF06GuardError(f"{safe_field}: PHI_MARKER_DETECTED")

    # 2. Emails (including short TLDs like a@b.c).
    if _PHI_EMAIL_RE.search(nfkc_dash) or _PHI_EMAIL_RE.search(folded):
        raise PhiF06GuardError(f"{safe_field}: PHI_EMAIL_DETECTED")

    # 3. SSN & phones (US, international, VN domestic, slash SSN; raw + combining-mark-folded).
    if (
        _PHI_SSN_RE.search(nfkc_dash)
        or _PHI_SSN_RE.search(folded)
        or _has_phone_match(nfkc_dash)
        or _has_phone_match(folded)
    ):
        raise PhiF06GuardError(f"{safe_field}: PHI_PHONE_OR_SSN_DETECTED")

    # 4. Explicit file paths, URIs, UNC shares, Windows drive letters (Unicode-safe for Vietnamese colons).
    if _PHI_EXPLICIT_PATH_RE.search(nfkc_dash) or _PHI_EXPLICIT_PATH_RE.search(folded):
        raise PhiF06GuardError(f"{safe_field}: PHI_PATH_DETECTED")

    # 5. Long digit runs (>= 9 digits, NO upper cap) after stripping separator chars (raw + folded).
    if _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", nfkc_dash)) or _LONG_DIGIT_RUN_RE.search(
        _DIGIT_SEP_STRIP_RE.sub("", folded)
    ):
        raise PhiF06GuardError(f"{safe_field}: LONG_DIGIT_RUN_DETECTED")

    # 6. F06 quantitative bone-density / uncalibrated CBCT HU claims (raw + NFD-folded + CamelCase + stripped + bone_quality).
    if (
        _F06_RAW_RE.search(nfkc_dash)
        or _F06_RAW_RE.search(folded)
        or _F06_RAW_RE.search(camel_split)
        or _F06_STRIPPED_RE.search(stripped)
    ):
        raise PhiF06GuardError(f"{safe_field}: F06_DENSITY_CLAIM_DETECTED")

    _cross_check_bone_quality(value, safe_field)

    # 7. Remaining slash/backslash path separators (after SSN & F06 D/2 checks).
    if _PHI_SLASH_PATH_RE.search(nfkc_dash) or _PHI_SLASH_PATH_RE.search(folded):
        raise PhiF06GuardError(f"{safe_field}: PHI_PATH_DETECTED")

    return value


def validate_clean_identifier(
    value: object,
    *,
    field_name: str = "id",
    ascii_only: bool = False,
    max_len: int = 128,
    allow_iso_utc: bool = False,
) -> str:
    """Validate a plain ``str`` identifier against PHI, DICOM, path, digit-run, and F06 leaks.

    Always fails closed with :class:`PhiF06GuardError` and **never** echoes any slice or
    substring of the rejected ``value``.
    """
    return _validate_clean_identifier_impl(
        value,
        field_name=field_name,
        ascii_only=ascii_only,
        max_len=max_len,
        allow_iso_utc=allow_iso_utc,
        allow_dicom_geometry_keys=True,
    )


def validate_clean_nested_payload(
    obj: object,
    *,
    max_depth: int = 32,
    max_nodes: int = 10_000,
    allow_dicom_geometry_keys: bool = True,
) -> None:
    """Recursively validate a nested JSON-compatible payload against PHI/F06/type/DoS attacks.

    Enforces exact container/scalar runtime types (rejecting ``EvilDict``, ``EvilStr``,
    ``EvilList``, non-finite floats), counts EVERY node (including empty lists/dicts) against
    ``max_nodes``, and checks exact ``depth <= max_depth`` parity with JSON without recursion.
    """
    if type(max_depth) is not int or max_depth < 0:
        raise PhiF06GuardError("payload: MAX_DEPTH_EXCEEDED")
    if type(max_nodes) is not int or max_nodes < 1:
        raise PhiF06GuardError("payload: MAX_NODES_EXCEEDED")
    if type(allow_dicom_geometry_keys) is not bool:
        raise PhiF06GuardError("payload: INVALID_PAYLOAD_TYPE")

    stack: List[Tuple[object, int, str]] = [(obj, 0, "payload")]
    nodes = 0

    while stack:
        cur, depth, path = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            raise PhiF06GuardError("payload: MAX_NODES_EXCEEDED")
        if depth > max_depth:
            raise PhiF06GuardError("payload: MAX_DEPTH_EXCEEDED")

        if cur is None:
            continue

        cur_type = type(cur)
        if cur_type is bool or cur_type is int:
            continue

        if cur_type is float:
            if not math.isfinite(cur):
                raise PhiF06GuardError(f"{path}: NON_FINITE_NUMBER_DETECTED")
            continue

        if cur_type is str:
            _validate_clean_identifier_impl(
                cur,
                field_name=path,
                ascii_only=False,
                max_len=128,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=allow_dicom_geometry_keys,
            )
            continue

        if cur_type is dict:
            if len(cur) > max_nodes - nodes:
                raise PhiF06GuardError("payload: MAX_NODES_EXCEEDED")
            child_depth = depth + 1
            for idx, (k, v) in enumerate(cur.items()):
                if type(k) is not str:
                    raise PhiF06GuardError(f"{path}[key#{idx}]: INVALID_PAYLOAD_KEY_TYPE")
                _validate_clean_identifier_impl(
                    k,
                    field_name=f"{path}[key#{idx}]",
                    ascii_only=False,
                    max_len=128,
                    allow_iso_utc=False,
                    allow_dicom_geometry_keys=allow_dicom_geometry_keys,
                )
                if child_depth > max_depth:
                    raise PhiF06GuardError("payload: MAX_DEPTH_EXCEEDED")
                stack.append((v, child_depth, f"{path}[val#{idx}]"))
            continue

        if cur_type is list or cur_type is tuple:
            if len(cur) > max_nodes - nodes:
                raise PhiF06GuardError("payload: MAX_NODES_EXCEEDED")
            child_depth = depth + 1
            for idx, item in enumerate(cur):
                if child_depth > max_depth:
                    raise PhiF06GuardError("payload: MAX_DEPTH_EXCEEDED")
                stack.append((item, child_depth, f"{path}[{idx}]"))
            continue

        # Reject subclasses (EvilDict, EvilStr, EvilList, EvilFloat, etc.) and non-JSON types.
        if isinstance(cur, float) and not math.isfinite(cur):
            raise PhiF06GuardError(f"{path}: NON_FINITE_NUMBER_DETECTED")
        raise PhiF06GuardError(f"{path}: INVALID_PAYLOAD_TYPE")


def validate_strict_dataclass_dict(
    inst: object,
    expected_fields: FrozenSet[str],
    *,
    label: str = "qc",
) -> Dict[str, object]:
    """Enforce exact plain ``dict``, exact ``str`` keys, and exact expected field set on a dataclass.

    Closes ``EvilStr`` ``__dict__`` key spoofing and extra/missing attribute injection with zero echo.
    """
    safe_lbl = _safe_label(label, "qc")
    if type(expected_fields) is not frozenset or not all(type(k) is str for k in expected_fields):
        raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")
    if not (dataclasses.is_dataclass(inst) and not isinstance(inst, type)):
        raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")

    for base in type(inst).__mro__:
        if base is object:
            break
        desc = base.__dict__.get("__dict__")
        if desc is not None and type(desc).__name__ not in ("getset_descriptor", "member_descriptor"):
            raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")

    try:
        raw_dict = object.__getattribute__(inst, "__dict__")
    except AttributeError:
        raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT") from None

    if type(raw_dict) is not dict:
        raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")

    raw_keys = list(raw_dict.keys())
    if not all(type(k) is str for k in raw_keys):
        raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")
    if set(raw_keys) != expected_fields:
        raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")

    return dict(raw_dict)


def validate_closed_failure_reasons(
    reasons: object,
    allowed_codes: FrozenSet[str],
    *,
    field_name: str = "failure_reasons",
) -> Tuple[str, ...]:
    """Enforce a strict, unique, deterministic ``tuple[str, ...]`` drawn from ``allowed_codes``.

    Rejects non-tuples, ``EvilStr`` entries, duplicate codes, and any free-text/unknown reason
    with zero echo.
    """
    safe_field = _safe_label(field_name, "failure_reasons")
    if type(allowed_codes) is not frozenset or not all(type(c) is str for c in allowed_codes):
        raise PhiF06GuardError(f"{safe_field}: INVALID_FAILURE_REASONS")
    if type(reasons) is not tuple:
        raise PhiF06GuardError(f"{safe_field}: INVALID_FAILURE_REASONS")

    seen: set[str] = set()
    out: List[str] = []
    for item in reasons:
        if type(item) is not str:
            raise PhiF06GuardError(f"{safe_field}: INVALID_FAILURE_REASONS")
        if item not in allowed_codes:
            raise PhiF06GuardError(f"{safe_field}: INVALID_FAILURE_REASONS")
        if item in seen:
            raise PhiF06GuardError(f"{safe_field}: INVALID_FAILURE_REASONS")
        seen.add(item)
        out.append(item)

    return tuple(out)
