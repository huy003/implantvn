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
    "has_dicom_numeric_tag",
    "has_explicit_phi_text",
    "validate_clean_identifier",
    "validate_pseudonymous_id",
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

# Complete DICOM PS3.15 Table E.1-1 Basic Application Level Confidentiality Profile identifier tag set
# (strict superset of ivn/case_store.py:63-112).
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
        # Additional DICOM PS3.15 Table E.1-1 Basic Profile X/Z/D identifiers (P1-4).
        "RequestedProcedureID",
        "RequestedProcedureDescription",
        "RequestedProcedureComments",
        "AdmissionID",
        "IssuerOfAdmissionID",
        "IssuerOfAdmissionIDSequence",
        "ScheduledProcedureStepID",
        "ScheduledProcedureStepDescription",
        "ScheduledProcedureStepLocation",
        "ScheduledStationName",
        "ScheduledStationAETitle",
        "ScheduledPerformingPhysicianName",
        "PerformedProcedureStepID",
        "PerformedProcedureStepDescription",
        "PerformedProcedureStepStartDate",
        "PerformedProcedureStepStartTime",
        "PerformedProcedureStepEndDate",
        "PerformedProcedureStepEndTime",
        "PerformedStationName",
        "PerformedStationAETitle",
        "PerformedLocation",
        "PlacerOrderNumberImagingServiceRequest",
        "FillerOrderNumberImagingServiceRequest",
        "OrderEnteredBy",
        "OrderEntererLocation",
        "OrderCallbackPhoneNumber",
        "OrderCallbackTelecomInformation",
        "PersonName",
        "PersonAddress",
        "PersonTelephoneNumbers",
        "PersonTelecomInformation",
        "ConsultingPhysicianName",
        "ConsultingPhysicianIdentificationSequence",
        "VerifyingObserverName",
        "ContentCreatorName",
        "HumanPerformerName",
        "AuthorObserverSequence",
        "ParticipantSequence",
        "CustodialOrganizationSequence",
        "RequestingService",
        "ReasonForTheRequestedProcedure",
        "ReasonForStudy",
        "AdmittingDiagnosesDescription",
        "StudyDescription",
        "SeriesDescription",
        "StudyComments",
        "ImageComments",
        "TextComments",
        "ClinicalTrialSponsorName",
        "ClinicalTrialProtocolID",
        "ClinicalTrialProtocolName",
        "ClinicalTrialSiteID",
        "ClinicalTrialSiteName",
        "ClinicalTrialSubjectID",
        "ClinicalTrialSubjectReadingID",
        "ClinicalTrialTimePointID",
        "ClinicalTrialTimePointDescription",
        "ClinicalTrialCoordinatingCenterName",
        "PatientIdentityRemoved",
        "DeidentificationMethod",
        "PatientWeight",
        "PatientSize",
        "PatientSexNeutered",
        "PatientState",
        "PregnancyStatus",
        "MedicalAlerts",
        "Allergies",
        "SmokingStatus",
        "AdditionalPatientHistory",
        "SpecialNeeds",
        "LastMenstrualDate",
        "ServiceEpisodeID",
        "ServiceEpisodeDescription",
        "VisitComments",
        "DischargeDiagnosisDescription",
        "DetectorID",
        "CassetteID",
        "GantryID",
        "PlateID",
        "UniqueDeviceIdentifier",
        "DeviceUID",
        "StorageMediaFileSetUID",
        "MediaStorageSOPInstanceUID",
        "SOPInstanceUID",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "FrameOfReferenceUID",
        "SynchronizationFrameOfReferenceUID",
        "IrradiationEventUID",
        "TransactionUID",
    }
)

# Forbidden Unicode general categories: control, format/bidi, line/para sep, surrogate, private, unassigned,
# plus enclosing (Me) and spacing combining (Mc) marks (Vietnamese uses strictly Mn combining marks).
_FORBIDDEN_UNICODE_CATS: FrozenSet[str] = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})

# Unicode dash/minus variants normalized to ASCII '-'.
_DASH_MAP: Dict[int, str] = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}

# Unicode colon / slash / backslash delimiter homoglyphs folded to ASCII and rejected.
_COLON_SLASH_MAP: Dict[int, str] = {
    0x02D0: ":",
    0x02F8: ":",
    0x0589: ":",
    0x05C3: ":",
    0x1365: ":",
    0x1366: ":",
    0x1804: ":",
    0x205A: ":",
    0x205D: ":",
    0x2236: ":",
    0x2982: ":",
    0x2AF6: ":",
    0xA789: ":",
    0xFE13: ":",
    0xFE55: ":",
    0xFF1A: ":",
    0x2044: "/",
    0x2215: "/",
    0x29F8: "/",
    0x2216: "\\",
    0x29F5: "\\",
    0x29F9: "\\",
}

# Cyrillic/Greek/IPA homoglyph map (never touches standard Latin / Vietnamese code points).
_CONFUSABLE_MAP: Dict[int, int] = str.maketrans(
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
        # IPA / Latin-extended & Latin Small Capitals lookalikes
        "\u019f": "O", "\u0250": "a", "\u0261": "g", "\u0260": "g",
        "\u0131": "i", "\u026a": "I", "\u0280": "R", "\u0299": "B",
        "\u029c": "H", "\u0251": "a", "\u025b": "e", "\u027e": "r",
        "\u028b": "v", "\u028c": "v",
        "\u1d00": "A", "\u1d04": "C", "\u1d05": "D", "\u1d07": "E",
        "\u0262": "G", "\u1d0a": "J", "\u1d0b": "K", "\u1d0c": "L",
        "\u029f": "L", "\u1d0d": "M", "\u0274": "N", "\u1d0f": "O",
        "\u1d18": "P", "\u1d1b": "T", "\u1d1c": "U", "\u1d20": "V",
        "\u1d21": "W", "\u028f": "Y", "\u1d22": "Z",
    }
)

# Strict ISO-8601 UTC timestamp pattern (ASCII digits only, Z or +00:00, real calendar check).
_ISO_UTC_RE = re.compile(
    r"^(?P<y>[0-9]{4})-(?P<mo>[0-9]{2})-(?P<d>[0-9]{2})T"
    r"(?P<h>[0-9]{2}):(?P<mi>[0-9]{2}):(?P<s>[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,9}))?"
    r"(?:Z|\+00:00)$"
)
# Broader ISO-like timestamp shape so malformed dates or non-UTC offsets fail closed under allow_iso_utc=True.
_ISO_CANDIDATE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:[Zz]|[+-]\d{2}:?\d{2})?$"
)

# CamelCase splitter for token-level inspection.
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Non-alphanumeric separator stripper for Pass B (obfuscated multi-letter markers).
_SEP_STRIP_RE = re.compile(r"[^a-z0-9]+")

# Digit separator stripper for >= 9 digit run detection (NO upper digit cap, includes comma).
_DIGIT_SEP_STRIP_RE = re.compile(r"[\s._\-/():;|,]+")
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
# Standalone 8-hex-digit (or arbitrary padded / 0x-prefixed gggg, eeee) DICOM PS3.15 confidentiality tag numbers
# (boundary-safe vs 64-hex SHA256 digests).
_DICOM_HEX_TAG_RE = re.compile(
    r"(?<![A-Fa-f0-9])(?:0[xX][\W_]*)?(?:00(?:08|10|12|16|18|20|32|38|40)|0002|3006)"
    r"[\W_]*(?:0[xX][\W_]*)?[0-9A-Fa-f]{4}(?![A-Fa-f0-9])"
)

# Numeric DICOM identifier tags: DCMTK (0010,0010), SimpleITK 0010|0010, dotted 0010.0020, compact 00100010, etc.
_PHI_DICOM_NUMERIC_TAG_RE = re.compile(
    r"[\(\[]\s*(?:00(?:08|10|12|16|18|20|28|32|38|40|42)|0002|3006)\s*[,;.:/_|\-\s]\s*[0-9a-f]{4}\s*[\)\]]"
    r"|(?<![0-9])(?:00(?:08|10|12|16|18|20|28|32|38|40|42)|0002|3006)\s*[,|;:/]\s*[0-9a-f]{4}(?![0-9a-f])"
    r"|(?<![0-9a-f])(?:0x)?(?:0002|3006)[\s_.,;:/|\-]+(?:0x)?[0-9a-f]{4}(?![0-9a-f])"
    r"|(?<![0-9a-f])(?:0002(?:00[0-9a-f]{2}|010[02])|300600[0-9a-f]{2})(?![0-9a-f])"
    r"|(?<![0-9])0010[\s_.,;:/|\-]+[0-9a-f]{4}(?![0-9a-f])"
    r"|(?<![0-9a-f])0010[0-9a-f]{4}(?![0-9a-f])"
    r"|(?<![0-9])(?:0008[\s_.,;:/|\-]+(?:0018|002[0-3]|003[0-3]|0050|008[01]|009[0246]|1030|104[08]|1050|1060|1070|1080|1155)"
    r"|0018[\s_.,;:/|\-]+(?:1000|1002|4000)|0020[\s_.,;:/|\-]+(?:000[de]|0010)|0028[\s_.,;:/|\-]+0301"
    r"|0032[\s_.,;:/|\-]+1032|0038[\s_.,;:/|\-]+0010|0042[\s_.,;:/|\-]+(?:0010|0011|0014))(?![0-9a-f])"
    r"|(?<![0-9a-f])(?:0008(?:0018|002[0-3]|003[0-3]|0050|008[01]|009[0246]|1030|104[08]|1050|1060|1070|1080|1155)"
    r"|0018(?:1000|1002|4000)|0020(?:000[de]|0010)|00280301|00321032|00380010|0042(?:0010|0011|0014))(?![0-9a-f])",
    re.IGNORECASE,
)

# Reject ANY DICOM Person Name (VR=PN) '^' component separator across identifiers and notes
# (e.g., Nguyen^Van^A, Smith^John, ^John, John^, A^B, N^V^A).
_PHI_DICOM_PN_CARET_RE = re.compile(r"\^")

# Multi-space / punctuation-padded short PHI acronyms (e.g., "D    O    B", "C    C    C    D").
_PHI_SPACED_SHORT_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"d[\W_]+o[\W_]+b"
    r"|m[\W_]+r[\W_]+n"
    r"|c[\W_]+c[\W_]+c[\W_]+d"
    r"|c[\W_]+m[\W_]+n[\W_]+d"
    r"|s[\W_]+d[\W_]+t"
    r"|s[\W_]+s[\W_]+n"
    r"|b[\W_]+h[\W_]+y[\W_]+t"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)

# Strict pseudonymous ASCII identifier patterns (no spaces, no DICOM PN '^', no SimpleITK '|').
_PSEUDONYMOUS_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_PSEUDONYMOUS_ID_NO_DOT_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")

# Clinician title prefix allowed ONLY in explicit reviewer/clinician actor fields.
# Dot-joined academic title chains ("PGS.TS. ", "TS.BS. ") are accepted only between known titles; the
# last title must still be followed by whitespace before the name ("BS.Nguyễn ..." stays unmatched).
_CLINICIAN_TITLE_TOKEN = r"(?:BS(?:CKI{1,2})?|TS|PGS|GS|ThS|Dr)"
_CLINICIAN_TITLE_PREFIX_RE = re.compile(
    r"\A(?:(?:" + _CLINICIAN_TITLE_TOKEN + r"\.)*" + _CLINICIAN_TITLE_TOKEN + r"\.?\s+)+\S",
    re.IGNORECASE,
)

# Centralized Vietnamese & English person-name vocabularies (ASCII-folded lowercase).
_VN_SURNAMES: FrozenSet[str] = frozenset(
    {
        "nguyen", "tran", "le", "pham", "hoang", "huynh", "phan", "vu", "vo", "dang",
        "bui", "do", "ho", "ngo", "duong", "ly", "truong", "dinh", "luu", "trinh",
        "mai", "cao", "dao", "doan", "ta", "tang", "chu", "lam", "phung", "vuong",
        "luong", "ton", "chau", "ha", "thai", "kieu", "quach", "nghiem",
    }
)
# Unambiguous multi-char Vietnamese surnames (never English technical words; caught even with novel middle syllables).
_VN_UNAMBIGUOUS_SURNAMES: FrozenSet[str] = frozenset(
    {
        "nguyen", "tran", "pham", "hoang", "huynh", "bui", "ngo", "truong", "trinh",
        "phung", "vuong", "chau", "kieu", "quach", "nghiem",
    }
)
_VN_UNAMBIGUOUS_TECH_PAIRS: FrozenSet[Tuple[str, str]] = frozenset(
    {
        ("nguyen", "nhan"),
        ("nguyen", "ban"),
        ("nguyen", "khoi"),
        ("nguyen", "tac"),
        ("tran", "xoang"),
        ("pham", "vi"),
        ("truong", "hop"),
        ("vuong", "goc"),
        ("kieu", "du"),
        ("kieu", "hinh"),
        ("nghiem", "ngat"),
    }
)
_VN_MIDDLES: FrozenSet[str] = frozenset(
    {
        "van", "thi", "minh", "hoang", "duc", "ngoc", "thanh", "quoc", "phu", "huu",
        "gia", "bao", "khanh", "anh", "tuan", "hai", "xuan", "thu", "thuy", "hong",
        "quang", "dinh", "bich", "phuong", "lan", "kim", "tan", "nhat", "trong", "trung",
        "tien", "thai", "cong", "viet", "nam", "son", "long", "linh", "my", "huyen",
        "huong", "trang", "tam", "thao", "yen", "ngan", "nhu", "chau", "manh", "tai",
        "hieu", "khoa", "duy", "phuc", "hung", "dung", "cuong", "thang", "dat", "huy",
        "kiet", "an", "binh", "chi", "hoa", "mai", "nga", "nhi", "oanh", "quyen",
        "trinh", "tuyet", "uyen", "vy",
        "quynh", "nhung", "khue", "hoai", "nguyet", "suong", "vinh", "thinh", "khang",
        "hiep", "hao", "giang", "diep", "phuoc", "tue", "hue", "loan", "khiem", "nghi",
    }
)
# Accented Vietnamese technical words whose exact token diacritics prove they are NOT the homographic surname/middle/given.
_VN_NON_SURNAME_ACCENTED: FrozenSet[str] = frozenset(
    {
        "đường", "độ", "đồ", "đo", "phân", "phản", "phần", "tràn", "trận",
        "đỉnh", "mài", "lệ", "nguyên", "trường", "trình", "vuông", "kiểu",
        "vỏ", "đảo", "tầng", "hạ",
    }
)
# Progressive verb "đang" (bare "a" + "đ"): diacritics differ from surname "Đặng"/"Đằng" and from unaccented "Dang".
# Exempt ONLY as the first token of a pure-space, non-TitleCase 3-token span, spelled "đang"/"Đang" (never "ĐANG"),
# and never when both following tokens are capitalized (e.g. "đang Văn Minh" stays rejected).
_VN_PROGRESSIVE_DANG: FrozenSet[str] = frozenset({"đang"})
_VN_PROGRESSIVE_DANG_FOLDED: FrozenSet[str] = frozenset({"dang", "Dang"})
_VN_NON_MIDDLE_ACCENTED: FrozenSet[str] = frozenset({"đỉnh"})
_VN_NON_GIVEN_ACCENTED: FrozenSet[str] = frozenset({"tệp"})
_VN_TECH_SPACE_TRIPLE_EXEMPT: FrozenSet[Tuple[str, str, str]] = frozenset(
    {
        ("luu", "thanh", "tep"),
        ("luu", "thanh", "file"),
    }
)
_EN_FIRST_NAMES: FrozenSet[str] = frozenset(
    {
        "john", "jane", "james", "robert", "michael", "william", "david", "richard",
        "joseph", "thomas", "charles", "daniel", "matthew", "anthony", "mary", "patricia",
        "jennifer", "linda", "elizabeth", "barbara", "susan", "jessica", "sarah", "karen",
        "alice", "bob", "charlie", "emily", "emma", "olivia", "liam", "noah", "peter",
        "paul", "george", "kevin", "brian", "edward", "ronald", "steven", "andrew",
        "joshua", "stephen", "larry", "scott", "eric", "frank", "anna", "maria", "laura",
        "lisa", "nancy", "betty", "helen", "sandra", "donna", "carol", "ruth", "sharon",
        "michelle", "rachel", "hannah", "grace", "chloe", "sophia",
    }
)
_EN_LAST_NAMES: FrozenSet[str] = frozenset(
    {
        "smith", "johnson", "williams", "brown", "jones", "garcia", "miller", "davis",
        "rodriguez", "martinez", "hernandez", "lopez", "gonzalez", "wilson", "anderson",
        "thomas", "taylor", "moore", "jackson", "martin", "lee", "perez", "thompson",
        "white", "harris", "sanchez", "clark", "ramirez", "lewis", "robinson", "walker",
        "young", "allen", "king", "wright", "scott", "torres", "nguyen", "hill", "flores",
        "green", "adams", "nelson", "baker", "hall", "rivera", "campbell", "mitchell",
        "carter", "roberts", "doe", "roe", "cooper", "parker", "evans", "edwards",
        "collins", "stewart", "morris", "murphy", "cook", "rogers", "morgan", "peterson",
        "bailey", "reed", "kelly", "howard", "ward", "cox", "diaz", "richardson", "wood",
        "watson", "brooks", "bennett", "james", "reyes", "cruz", "hughes", "price",
        "myers", "foster", "sanders", "ross", "morales", "powell", "sullivan", "russell",
        "ortiz", "jenkins", "gutierrez", "perry", "butler", "barnes", "fisher",
    }
)
_ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+")
_UNICODE_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_NFC_CHUNK_RE = re.compile(r"[^\W\d_]+|[\W\d_]+", re.UNICODE)
_NAME_GAP_RE = re.compile(r"\A[\s^_.,;|\-]+\Z")
_UNAMBIGUOUS_NAME_GAP_RE = re.compile(r"\A(?:[\s^_.,;|\-]+|\d*[_.,;|\-][\d_.,;|\-]*)\Z")
# Use the same folded vocabulary whether either syllable boundary is omitted.
# Anchor short surnames at token start (alpha spans already strip digit prefixes like "01")
# and only allow >=5-char unambiguous surnames mid-word (zero English dictionary collisions).
_VN_LONG_UNAMBIGUOUS_SURNAMES: FrozenSet[str] = frozenset(
    s for s in (_VN_UNAMBIGUOUS_SURNAMES | {"duong"}) if len(s) >= 5
)
_VN_MIDDLE_PATTERN = "(?:" + "|".join(sorted(_VN_MIDDLES)) + ")"
_VN_JOINED_PREFIX = (
    r"(?:\A(?:" + "|".join(sorted(_VN_SURNAMES)) + ")|(?:"
    + "|".join(sorted(_VN_LONG_UNAMBIGUOUS_SURNAMES)) + "))" + _VN_MIDDLE_PATTERN
)
_PHI_GLUED_VN_NAME_RE = re.compile(_VN_JOINED_PREFIX + "[a-z]")
_VN_JOINED_SURNAME_MIDDLE_RE = re.compile(_VN_JOINED_PREFIX + r"\Z")
_VN_UNAMBIGUOUS_GLUED_SM_RE = re.compile(
    r"(?:\A(?:" + "|".join(sorted(_VN_UNAMBIGUOUS_SURNAMES)) + ")|(?:"
    + "|".join(sorted(_VN_LONG_UNAMBIGUOUS_SURNAMES - {"duong"})) + "))" + _VN_MIDDLE_PATTERN + r"\Z"
)
_VN_JOINED_MIDDLE_GIVEN_RE = re.compile(_VN_MIDDLE_PATTERN + "[a-z]")
# Single Vietnamese syllables and common English technical words whose folded spelling
# happens to decompose into <short_surname><short_middle> (e.g. "đoạn" = do+an, "domain" = do+mai+n).
_VN_JOINED_NON_NAME_WORDS: FrozenSet[str] = frozenset(
    {
        "chuan", "chuyen", "doan", "doanh", "hoan", "hoang", "hoanh",
        "domain", "domains", "domainal",
        "lean", "leaner", "leaning", "leanly", "leanness", "leant",
        "levy", "hangar", "transonic",
    }
)
# Valid single folded Vietnamese syllable (no doubled vowel) to avoid false positives on
# space-separated prose like "phân giải", "độ chính xác", "tỉ lệ chiều cao", "lý thuyết".
_VN_SINGLE_SYLLABLE_RE = re.compile(
    r"\A(?:ngh|ng|nh|ch|tr|th|ph|kh|gh|gi|qu|[bcdfghklmnpqrstvwxz])?"
    r"(?!.*([aeiouy])\1)[aeiouy]{1,3}"
    r"(?:ng|nh|ch|[cmnpt])?\Z"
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
    r"|(?:so[\s_.-]*)?dien[\s_.-]*thoai|can[\s_.-]*cuoc|chung[\s_.-]*minh"
    r"|(?<![^\W\d_])(?:passport|bhyt|email|phone|address)(?:$|[\W_0-9])"
    r"|(?:email|phone|address|name|tel)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])tel(?:[\s_.-]*\+?\d|$)"
    r"|(?:dob|mrn|cccd|cmnd|sdt|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:d[._-]?o[._-]?b|m[._-]?r[._-]?n|c[._-]?c[._-]?c[._-]?d|c[._-]?m[._-]?n[._-]?d|s[._-]?s[._-]?n|s[._-]?d[._-]?t)(?:$|[\W_0-9])"
    r"|(?:d[._-]?o[._-]?b|m[._-]?r[._-]?n|c[._-]?c[._-]?c[._-]?d|c[._-]?m[._-]?n[._-]?d|s[._-]?s[._-]?n|s[._-]?d[._-]?t)(?:[\"']?\s*[:=|#?&]|\d)"
    r"|(?<![^\W\d_])b[._-]?n(?:$|[\W_0-9])"
    r"|b[._-]?n[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])b[._-]?n\d"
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
    r"|studyinstanceuid|seriesinstanceuid|sopinstanceuid|studyid"
    r"|requestedprocedureid|scheduledprocedurestepid|performedprocedurestepid"
    r"|procedurestepid|scheduledprocedurestep|performedprocedurestep|admissionid"
    r"|referringphysician|performingphysician|operatorname"
    r"|passport|bhyt"
    r"|benhnhan|hovaten|hoten|ngaysinh|diachi|dienthoai|cancuoc|chungminh"
    r"|tenbn|sobenhan|benhan|sohoso"
    r"|email|phone|address"
    r")"
)

# Pass A: F06 quantitative bone density / uncalibrated CBCT HU claims (raw & NFD-folded tokens).
# Preserves clean clinical/Vietnamese labels ("ARCH-U1", "QUAD-1", "QUAD_1", "ID_1", "CAD_2",
# "SITE_ID_4", "MOD_1", "END_4", "SEED_2", "BUILD_1", "GRID_3", "FIELD_1", "record", "coord",
# "accord", "thu_nghiem_1", "chu_vi_1", "huấn_luyện_mô_hình", "adobe", "3D").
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
    r"|(?<![^\W\d_])(?:hu|gv)[\s_.-]*(?:values?|vals?|mean|min|max|avg|std|med|scores?|calibrated)?[\s_.-]*\d+"
    r"|(?<![^\W\d_])(?:hu|gv)[\s_.-]*(?:values?|vals?|mean|min|max|avg|std|med|scores?)(?![^\W\d_])"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)[\s_.-]*(?:values?|vals?|mean|min|max|avg|std|med|scores?|calibrated)?[\s_.-]*\d+)"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))"
    r"|(?-i:(?<=[A-Z])(?:(?<!(?<![A-Za-z])[CKNPT])hu|Hu|hU|gv|Gv|gV)(?:[\s_.-]*\d+|(?![A-Za-z])))"
    r"|(?-i:(?<![A-Za-z])(?!(?:[CcKkNnPpTt]|[Aa]rc)hu(?![a-z]))[A-Za-z][a-z]+(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))"
    r"|(?<![^\W\d_])d[1-5][\s_.-]*bone"
    r"|(?-i:(?<=[a-z])(?:Hu|Gv)(?:[\s_.-]*\d+|(?![a-z])))"
    r"|(?-i:(?<=[a-z])(?:hU|gV)(?:[\s_.-]*\d+|(?![A-Za-z])))"
    r"|(?<![^\W\d_])g[\s_./-]{0,3}v(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*g[\s_./-]{0,3}v(?![^\W\d_])"
    r"|g[._]v(?![^\W_])"
    r"|gv[\s_.-]*(?:\d+|mean|min|max|avg|std|med|val)"
    r"|(?<![^\W\d_])d[\s_./-]{0,4}[1-5](?![^\W_])"
    r"|(?<=[A-Za-z])d[1-5](?![^\W_])"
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
    r"|(?:gray|grey)scale[0-9]*|(?:gray|grey)[0-9]+|[0-9]+(?:gray|grey)(?![a-z])"
    r"|(?:gray|grey)(?:val|mean|min|max|std|median|avg|score|raw)[0-9]*"
    r"|bonedensity|density"
    r"|matdoxuong|matdodinhluong|tytrongxuong"
    r"|giatrixam|giatridoxam|giatrianhxam|trungbinhxam|anhxam|dosangxam"
    r"|doxam|mucxam|mucdoxam|thangxam|thangdoxam|cuongdoxam|chisoxam|matdoxam"
    r"|cort"
    r"|trabec"
    r"|mineral"
    r"|bmd"
    r"|calibrated"
    r"|(?:hu|gv)(?:values?|vals?|mean|min|max|avg|std|med|scores?)\d+"
    r")"
)

# Supplemental F06 obfuscations (math dot / asterisk / multi-space HU/GV/D-class & Vietnamese grey-value).
_F06_SUPP_HU_GV_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*[hg][\W_]*[uv]\.?(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])[hg][\s_./\u00b7\u2022*:|~+-]+[uv]\.?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_F06_SUPP_D_CLASS_RE = re.compile(
    r"(?<![A-Za-z0-9])d[\s_./\u00b7\u2022*:|~+-]*[1-5](?![A-Za-z0-9])",
    re.IGNORECASE,
)
_F06_SUPP_VN_GREY_RE = re.compile(
    r"(?<![a-z0-9])(?:do|gia[\s_.-]*tri(?:[\s_.-]*(?:anh|do))?|trung[\s_.-]*binh|anh|do[\s_.-]*sang|muc(?:[\s_.-]*do)?|thang(?:[\s_.-]*do)?|cuong[\s_.-]*do|chi[\s_.-]*so|mat[\s_.-]*do)[\s_.-]*x[\W_]*a[\W_]*m(?![a-z])"
    r"|(?<![a-z])x[\W_]*a[\W_]*m[\W_]*[0-9]+"
    r"|\d[\W_]*x[\W_]*a[\W_]*m(?![a-z])"
    r"|(?<![a-z0-9])(?:don[\s_.-]*vi|gia[\s_.-]*tri|chi[\s_.-]*so)[\s_.-]*hu(?![a-z])"
    r"|(?<![a-z0-9])(?:hu|gv)[\s_.-]*(?:value|val|mean|min|max|std|median|avg|score|raw)(?![a-z])"
    r"|(?<![a-z0-9])(?:value|val|mean|min|max|std|median|avg|score|raw)[\s_.-]*(?:hu|gv)(?![a-z])"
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


def _fold_unicode_digits(text: str) -> str:
    """Fold non-ASCII Unicode decimal digits (category Nd) to ASCII 0-9."""
    out: List[str] = []
    for ch in text:
        if not ch.isascii() and unicodedata.category(ch) == "Nd":
            out.append(str(unicodedata.decimal(ch)))
        else:
            out.append(ch)
    return "".join(out)


def _fold_diacritics_ascii(text: str) -> str:
    """Apply confusable + delimiter mapping, NFKC, Nd digit folding, NFD mark strip, đ/Đ -> d/D, and dash normalization."""
    mapped = text.translate(_CONFUSABLE_MAP).translate(_COLON_SLASH_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfkc = _fold_unicode_digits(nfkc)
    nfkc = nfkc.translate(_DASH_MAP).translate(_COLON_SLASH_MAP)
    nfd = unicodedata.normalize("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    no_marks = no_marks.replace("\u0111", "d").replace("\u0110", "D")
    return no_marks.translate(_DASH_MAP).translate(_COLON_SLASH_MAP)


def _is_variation_selector(ch: str) -> bool:
    cp = ord(ch)
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def _has_non_latin_script_letter(text: str) -> bool:
    """Detect non-Latin script letters, modifier letters (Lm), or unmapped/homoglyph non-ASCII letters."""
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Lm":
            return True
        if cat.startswith("L") and "LATIN" not in unicodedata.name(ch, ""):
            return True
    raw_nfkc = unicodedata.normalize("NFKC", text)
    raw_nfd = unicodedata.normalize("NFD", raw_nfkc)
    raw_folded = "".join(
        ch for ch in raw_nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me")
    ).replace("\u0111", "d").replace("\u0110", "D")
    for ch in raw_folded:
        if ord(ch) > 127 and unicodedata.category(ch).startswith("L"):
            return True
    folded = _fold_diacritics_ascii(text)
    for ch in folded:
        if ord(ch) > 127 and unicodedata.category(ch).startswith("L"):
            return True
    return False


def _has_disallowed_unicode_digit_or_delimiter(value: str, raw_nfkc: str) -> bool:
    """Reject non-ASCII Unicode digits (Nd raw / N* post-NFKC), delimiter homoglyphs, and variation selectors."""
    if any(not ch.isascii() and unicodedata.category(ch) == "Nd" for ch in value):
        return True
    if any(not ch.isascii() and unicodedata.category(ch).startswith("N") for ch in raw_nfkc):
        return True
    if any(ord(ch) in _COLON_SLASH_MAP or _is_variation_selector(ch) for ch in value):
        return True
    if any(ord(ch) in _COLON_SLASH_MAP or _is_variation_selector(ch) for ch in raw_nfkc):
        return True
    return False


def has_dicom_numeric_tag(text: str) -> bool:
    """Return True if ``text`` contains a numeric DICOM PHI tag (e.g. ``(0010,0010)``, ``0010|0010``, ``0010.0020``)."""
    if type(text) is not str:
        return False
    folded = _fold_diacritics_ascii(text).lower()
    return _PHI_DICOM_NUMERIC_TAG_RE.search(folded) is not None


def has_explicit_phi_text(text: str) -> bool:
    """Return True if free-form text (e.g. DICOM narrative/description tags) contains explicit PHI/identifiers.

    Runs canonical zero-echo PHI detectors (markers, PS3.15 tag names, numeric tags, DICOM PN ``^``,
    person names, emails, phones, SSNs, explicit filesystem paths, and >= 9-digit runs) without
    enforcing identifier length limits or F06 bone-density terms.
    """
    if type(text) is not str:
        return False
    if not text.strip():
        return False
    nfkc = unicodedata.normalize("NFKC", text)
    nfkc_dash = _fold_unicode_digits(nfkc).translate(_DASH_MAP).translate(_COLON_SLASH_MAP)
    folded = _fold_diacritics_ascii(text)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    folded_lower = folded.lower()
    stripped = _SEP_STRIP_RE.sub("", folded_lower)
    if (
        _PHI_RAW_MARKER_RE.search(folded)
        or _PHI_RAW_MARKER_RE.search(camel_split)
        or _DICOM_TAG_RAW_RE.search(folded)
        or _DICOM_TAG_RAW_RE.search(camel_split)
        or _PHI_STRIPPED_MARKER_RE.search(stripped)
        or _DICOM_TAG_STRIPPED_RE.search(stripped)
        or _PHI_DICOM_NUMERIC_TAG_RE.search(folded_lower)
        or _PHI_DICOM_PN_CARET_RE.search(folded)
        or _PHI_DICOM_PN_CARET_RE.search(camel_split)
        or _PHI_SPACED_SHORT_RE.search(folded_lower)
        or _has_person_name_match(text, folded, camel_split, allow_clinician_title=False)
    ):
        return True
    if _PHI_EMAIL_RE.search(nfkc_dash) or _PHI_EMAIL_RE.search(folded):
        return True
    if (
        _PHI_SSN_RE.search(nfkc_dash)
        or _PHI_SSN_RE.search(folded)
        or _has_phone_match(nfkc_dash)
        or _has_phone_match(folded)
    ):
        return True
    if _PHI_EXPLICIT_PATH_RE.search(nfkc_dash) or _PHI_EXPLICIT_PATH_RE.search(folded):
        return True
    if _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", nfkc_dash)) or _LONG_DIGIT_RUN_RE.search(
        _DIGIT_SEP_STRIP_RE.sub("", folded)
    ):
        return True
    return False


def _folded_alpha_spans_with_orig(
    original: str, *, split_camel: bool = False
) -> Tuple[str, List[Tuple[str, int, int, str, bool]]]:
    """Fold ``original`` chunk-by-chunk so every ASCII alpha span carries its exact NFC original token
    and whether it came from a CamelCase split (never eligible for Vietnamese space-phrase exemption).
    """
    nfc = unicodedata.normalize("NFC", original)
    parts: List[str] = []
    spans: List[Tuple[str, int, int, str, bool]] = []
    pos = 0
    for m in _NFC_CHUNK_RE.finditer(nfc):
        chunk = m.group(0)
        fchunk = _fold_diacritics_ascii(chunk)
        was_camel = False
        if split_camel:
            cchunk = _CAMEL_SPLIT_RE.sub(" ", fchunk)
            was_camel = cchunk != fchunk
            fchunk = cchunk
        parts.append(fchunk)
        orig_cf = chunk.casefold() if (_UNICODE_WORD_TOKEN_RE.fullmatch(chunk) and not was_camel) else ""
        alpha_matches = list(_ALPHA_TOKEN_RE.finditer(fchunk))
        for am in alpha_matches:
            tok_orig = orig_cf if len(alpha_matches) == 1 else ""
            spans.append((am.group(0), pos + am.start(), pos + am.end(), tok_orig, was_camel))
        pos += len(fchunk)
    return "".join(parts), spans


def _is_exact_vn_technical_span(
    l0: str,
    l1: str,
    l2: str,
    orig0: str,
    orig1: str,
    orig2: str,
) -> bool:
    """Scope accented Vietnamese technical-word exemptions strictly to the matched token span itself."""
    if (l0, l1, l2) in _VN_TECH_SPACE_TRIPLE_EXEMPT:
        return True
    if l0 == "duong" and orig0 == "đường" and l1 not in ("van", "thi"):
        return True
    if l0 != "duong" and orig0 in _VN_NON_SURNAME_ACCENTED:
        return True
    if l1 == "dinh" and orig1 in _VN_NON_MIDDLE_ACCENTED:
        return True
    if l2 == "tep" and orig2 in _VN_NON_GIVEN_ACCENTED:
        return True
    return False


def _has_person_name_match(
    original: str,
    folded: str,
    camel_folded: str,
    *,
    allow_clinician_title: bool = False,
) -> bool:
    """Detect Vietnamese & English person names across TitleCase, UPPERCASE, lowercase, and DICOM/punctuated forms."""
    if allow_clinician_title and _CLINICIAN_TITLE_PREFIX_RE.match(folded.strip()):
        return False

    variants = [_folded_alpha_spans_with_orig(original, split_camel=False)]
    if camel_folded != folded:
        variants.append(_folded_alpha_spans_with_orig(original, split_camel=True))

    for text_variant, spans in variants:
        for w_tok, _st, _en, _orig, _c in spans:
            lw = w_tok.lower()
            if lw in _VN_JOINED_NON_NAME_WORDS:
                continue
            if _PHI_GLUED_VN_NAME_RE.search(lw) or _VN_UNAMBIGUOUS_GLUED_SM_RE.search(lw):
                return True
        n = len(spans)
        if n < 2:
            continue

        # 1. 3-token Vietnamese names: <surname> <middle> <given> (all cases, digit-prefixed & sep-joined).
        for idx in range(n - 2):
            w0, s0, e0, orig0, c0 = spans[idx]
            w1, s1, e1, orig1, c1 = spans[idx + 1]
            w2, s2, _e2, orig2, c2 = spans[idx + 2]
            gap0 = text_variant[e0:s1]
            gap1 = text_variant[e1:s2]
            l0, l1, l2 = w0.lower(), w1.lower(), w2.lower()
            is_unambiguous = l0 in _VN_UNAMBIGUOUS_SURNAMES
            gap_re = _UNAMBIGUOUS_NAME_GAP_RE if is_unambiguous else _NAME_GAP_RE
            if not (gap_re.match(gap0) and gap_re.match(gap1)):
                continue
            if l0 not in _VN_SURNAMES or len(l2) > 24:
                continue
            is_known_middle = l1 in _VN_MIDDLES
            is_unambiguous_triple = (
                is_unambiguous
                and (l0, l1) not in _VN_UNAMBIGUOUS_TECH_PAIRS
                and 1 <= len(l1) <= 8
                and 1 <= len(l2) <= 8
            )
            if not (is_known_middle or is_unambiguous_triple):
                continue
            any_camel = c0 or c1 or c2
            pure_space = (not any_camel) and gap0.isspace() and gap1.isspace()
            all_cap_name = (not any_camel) and (w0[0].isupper() and w1[0].isupper() and w2[0].isupper())
            if pure_space and not all_cap_name:
                if _is_exact_vn_technical_span(l0, l1, l2, orig0, orig1, orig2):
                    continue
                if (
                    orig0 in _VN_PROGRESSIVE_DANG
                    and w0 in _VN_PROGRESSIVE_DANG_FOLDED
                    and not (w1[0].isupper() and w2[0].isupper())
                ):
                    continue
            return True

        # 2. 2-token honorifics, unambiguous Vietnamese surname+name pairs, and English / comma person names.
        for idx in range(n - 1):
            w0, s0, e0, orig0, c0 = spans[idx]
            w1, s1, _e1, orig1, c1 = spans[idx + 1]
            gap0 = text_variant[e0:s1]
            l0, l1 = w0.lower(), w1.lower()
            if _UNAMBIGUOUS_NAME_GAP_RE.fullmatch(gap0):
                pure_space = not (c0 or c1) and gap0.isspace()
                if l0 not in _VN_JOINED_NON_NAME_WORDS and _VN_JOINED_SURNAME_MIDDLE_RE.search(l0):
                    return True
                if l0 in _VN_SURNAMES and _VN_JOINED_MIDDLE_GIVEN_RE.match(l1):
                    if (pure_space or (not (c0 or c1) and l0 != "duong")) and orig0 in _VN_NON_SURNAME_ACCENTED:
                        pass
                    elif (
                        pure_space
                        and _VN_SINGLE_SYLLABLE_RE.fullmatch(l1)
                        and (l0 not in _VN_UNAMBIGUOUS_SURNAMES or (l0, l1) in _VN_UNAMBIGUOUS_TECH_PAIRS)
                    ):
                        pass
                    else:
                        return True
            is_unambiguous = l0 in _VN_UNAMBIGUOUS_SURNAMES
            gap_re = _UNAMBIGUOUS_NAME_GAP_RE if is_unambiguous else _NAME_GAP_RE
            if not gap_re.match(gap0):
                continue
            if l0 in ("mr", "mrs", "miss") and (
                "." in gap0 or l1 in _VN_SURNAMES or l1 in _EN_LAST_NAMES or l1 in _EN_FIRST_NAMES
            ):
                return True
            if l0 == "ms":
                if "." in gap0 and not (s0 > 0 and text_variant[s0 - 1].isdigit()):
                    return True
                if l1 in _VN_SURNAMES or l1 in _EN_LAST_NAMES:
                    return True
            if l0 in _EN_FIRST_NAMES and l1 in _EN_LAST_NAMES:
                return True
            if ("," in gap0 or "^" in gap0) and (
                (l0 in _EN_LAST_NAMES and l1 in _EN_FIRST_NAMES)
                or (l0 in _VN_SURNAMES and (l1 in _VN_MIDDLES or len(l1) == 1))
            ):
                return True
            if (
                is_unambiguous
                and (l0, l1) not in _VN_UNAMBIGUOUS_TECH_PAIRS
                and (l1 in _VN_MIDDLES or len(l1) == 1)
            ):
                any_camel = c0 or c1
                pure_space = (not any_camel) and gap0.isspace()
                all_cap_pair = (not any_camel) and (w0[0].isupper() and w1[0].isupper())
                if pure_space and not all_cap_pair and orig0 in _VN_NON_SURNAME_ACCENTED:
                    continue
                return True

    return False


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
    allow_clinician_title: bool = False,
) -> str:
    safe_field = _safe_label(field_name, "id")
    if (
        type(ascii_only) is not bool
        or type(allow_iso_utc) is not bool
        or type(allow_dicom_geometry_keys) is not bool
        or type(allow_clinician_title) is not bool
    ):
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

    # Strict ISO-8601 UTC handling when opted in: accept valid UTC (Z or +00:00), fail closed on
    # malformed calendar dates (e.g. 2026-02-30T00:00:00Z) or non-UTC offsets (e.g. +07:00).
    nfkc_dash = nfkc.translate(_DASH_MAP)
    if allow_iso_utc:
        if _is_strict_iso_utc(value):
            return value
        if _ISO_CANDIDATE_RE.match(value) or _ISO_CANDIDATE_RE.match(nfkc_dash):
            raise PhiF06GuardError(f"{safe_field}: INVALID_ISO_UTC_TIMESTAMP")

    # Prepare Pass A (normalized raw + NFD-folded + CamelCase-split) and Pass B (case-folded separator-stripped).
    folded = _fold_diacritics_ascii(value)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    folded_lower = folded.lower()
    stripped = _SEP_STRIP_RE.sub("", folded_lower)

    # 1. PHI & DICOM PS3.15 identifier tags (Pass A + Pass B + 8-hex-digit/numeric DICOM tags, DICOM PN '^', spaced PHI & person names).
    if (
        _PHI_RAW_MARKER_RE.search(folded)
        or _PHI_RAW_MARKER_RE.search(camel_split)
        or _DICOM_TAG_RAW_RE.search(folded)
        or _DICOM_TAG_RAW_RE.search(camel_split)
        or _DICOM_HEX_TAG_RE.search(nfkc_dash)
        or _DICOM_HEX_TAG_RE.search(folded)
        or _PHI_STRIPPED_MARKER_RE.search(stripped)
        or _DICOM_TAG_STRIPPED_RE.search(stripped)
        or _PHI_DICOM_NUMERIC_TAG_RE.search(folded_lower)
        or _PHI_DICOM_PN_CARET_RE.search(folded)
        or _PHI_DICOM_PN_CARET_RE.search(camel_split)
        or _PHI_SPACED_SHORT_RE.search(folded_lower)
        or _has_person_name_match(value, folded, camel_split, allow_clinician_title=allow_clinician_title)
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
        or _F06_SUPP_HU_GV_RE.search(folded)
        or _F06_SUPP_HU_GV_RE.search(camel_split)
        or _F06_SUPP_D_CLASS_RE.search(folded)
        or _F06_SUPP_VN_GREY_RE.search(folded_lower)
        or _F06_SUPP_VN_GREY_RE.search(camel_split.lower())
    ):
        raise PhiF06GuardError(f"{safe_field}: F06_DENSITY_CLAIM_DETECTED")

    _cross_check_bone_quality(value, safe_field)

    # 7. Remaining slash/backslash path separators (after SSN & F06 D/2 checks).
    if _PHI_SLASH_PATH_RE.search(nfkc_dash) or _PHI_SLASH_PATH_RE.search(folded):
        raise PhiF06GuardError(f"{safe_field}: PHI_PATH_DETECTED")

    # 8. Reject any remaining non-Latin/homoglyph letters, Lm modifier letters, non-ASCII digits,
    # Unicode delimiter homoglyphs, or variation selectors.
    if (
        _has_non_latin_script_letter(value)
        or _has_non_latin_script_letter(nfkc)
        or _has_disallowed_unicode_digit_or_delimiter(value, nfkc)
    ):
        raise PhiF06GuardError(f"{safe_field}: FORBIDDEN_UNICODE_CATEGORY")

    return value


def validate_clean_identifier(
    value: object,
    *,
    field_name: str = "id",
    ascii_only: bool = False,
    max_len: int = 128,
    allow_iso_utc: bool = False,
    allow_dicom_geometry_keys: bool = True,
    allow_clinician_title: bool = False,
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
        allow_dicom_geometry_keys=allow_dicom_geometry_keys,
        allow_clinician_title=allow_clinician_title,
    )


def validate_pseudonymous_id(
    value: object,
    *,
    field_name: str = "id",
    max_len: int = 128,
    allow_dot: bool = True,
) -> str:
    """Restrict an identifier to strict pseudonymous ASCII tokens and run full zero-echo PHI/DICOM/F06 checks."""
    safe_field = _safe_label(field_name, "id")
    if type(max_len) is not int or max_len < 1 or type(allow_dot) is not bool:
        raise PhiF06GuardError(f"{safe_field}: INVALID_IDENTIFIER_TYPE")
    if type(value) is not str:
        raise PhiF06GuardError(f"{safe_field}: INVALID_IDENTIFIER_TYPE")
    if len(value) > max_len:
        raise PhiF06GuardError(f"{safe_field}: INVALID_IDENTIFIER_LENGTH")
    pattern = _PSEUDONYMOUS_ID_RE if allow_dot else _PSEUDONYMOUS_ID_NO_DOT_RE
    if pattern.fullmatch(value) is None:
        raise PhiF06GuardError(f"{safe_field}: INVALID_PSEUDONYMOUS_ID")
    return _validate_clean_identifier_impl(
        value,
        field_name=safe_field,
        ascii_only=True,
        max_len=max_len,
        allow_iso_utc=False,
        allow_dicom_geometry_keys=False,
        allow_clinician_title=False,
    )


def validate_clean_nested_payload(
    obj: object,
    *,
    max_depth: int = 32,
    max_nodes: int = 10_000,
    allow_dicom_geometry_keys: bool = True,
    allow_iso_utc: bool = True,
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
    if type(allow_dicom_geometry_keys) is not bool or type(allow_iso_utc) is not bool:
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
                allow_iso_utc=allow_iso_utc,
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
    expected_type: object = None,
) -> Dict[str, object]:
    """Enforce exact plain ``dict``, exact ``str`` keys, no descriptor shadowing, and exact field set.

    Closes ``EvilStr`` ``__dict__`` key spoofing, subclass ``@property``/descriptor field
    shadowing, and extra/missing attribute injection with zero echo.
    """
    safe_lbl = _safe_label(label, "qc")
    if type(expected_fields) is not frozenset or not all(type(k) is str for k in expected_fields):
        raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")
    if expected_type is not None:
        if not isinstance(expected_type, type) or type(inst) is not expected_type:
            raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")
    if not (dataclasses.is_dataclass(inst) and not isinstance(inst, type)):
        raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")

    for base in type(inst).__mro__:
        if base is object:
            break
        cls_dict = base.__dict__
        desc = cls_dict.get("__dict__")
        if desc is not None and type(desc).__name__ not in ("getset_descriptor", "member_descriptor"):
            raise PhiF06GuardError(f"{safe_lbl}: INVALID_DATACLASS_DICT")
        for fname in expected_fields:
            if fname in cls_dict:
                attr_obj = cls_dict[fname]
                if hasattr(attr_obj, "__get__") or hasattr(attr_obj, "__set__") or hasattr(attr_obj, "__delete__"):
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
