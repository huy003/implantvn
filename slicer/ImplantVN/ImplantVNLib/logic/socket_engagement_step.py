"""V2-111 (BSP-M5-03 / BSP-M5-04): Read-Only Chairside Diagnostics for Immediate Extraction Socket QC.

Chạy độc lập ngoài MRML; KHÔNG bao giờ thay đổi ``ReviewGraph`` / ``WorkflowGate``.
Mọi báo cáo đều được tái xác thực độc lập chống giả mạo lớp con, ``EvilStr``, ghi đè/monkeypatch
``validate``, đồng thời lọc 0-echo toàn bộ 47 thẻ DICOM PS3.15 & F06, tuần tự hóa JSON ``allow_nan=False``.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS as _UI_GUARD_DICOM_GEOM_KEYS,
    PhiF06GuardError as _UI_PhiF06GuardError,
    has_dicom_numeric_tag as _ui_guard_has_dicom_numeric_tag,
    validate_clean_identifier as _ui_guard_validate_clean_identifier,
    validate_closed_failure_reasons as _ui_guard_validate_closed_failure_reasons,
    validate_strict_dataclass_dict as _ui_guard_validate_strict_dataclass_dict,
)
from ivn.socket_engagement_qc import (
    ImmediateSocketEngagementQC,
    SOCKET_ENGAGEMENT_FAILURE_REASONS,
    SocketEngagementError,
    SocketEngagementThresholds,
)

# Module-load-bound canonical guard references (immune to post-import monkeypatching).
_UI_GUARD_CLEAN_ID = _ui_guard_validate_clean_identifier
_UI_GUARD_DICOM_NUM_TAG = _ui_guard_has_dicom_numeric_tag
_UI_GUARD_STRICT_DC_DICT = _ui_guard_validate_strict_dataclass_dict
_UI_GUARD_CLOSED_REASONS = _ui_guard_validate_closed_failure_reasons
_UI_GUARD_ERR = _UI_PhiF06GuardError
_UI_GUARD_GEOM_KEYS = frozenset(_UI_GUARD_DICOM_GEOM_KEYS)

__all__ = [
    "SocketEngagementStepError",
    "immediate_socket_engagement_diagnostics",
]


class SocketEngagementStepError(RuntimeError):
    """Lỗi fail-closed khi tổng hợp chẩn đoán QC đặt implant tức thì (0 PHI echo)."""


_UI_MAX_FINITE_MAGNITUDE = 1e30
_UI_MAX_LABEL_LEN = 64
_UI_MAX_SITES = 64
_UI_MAX_ANGLES = 1024
_UI_MAX_DEPTHS = 1024
_UI_BOUNDARY_EPS = 1e-9
_UI_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_UI_DASH_MAP = {
    **{cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)},
    **{cp: "." for cp in (0x00B7, 0x0387, 0x2022, 0x2027, 0x2219, 0x22C5, 0x2981, 0x2E31, 0x30FB, 0xFE52, 0xFF65)},
}
_UI_FAILURE_REASON_SET = frozenset(SOCKET_ENGAGEMENT_FAILURE_REASONS)
_UI_VALID_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN"})
_UI_ALLOWED_REAL_TYPES: Tuple[type, ...] = (int, float) + tuple(
    dict.fromkeys(
        t
        for t in (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.intc,
            np.int_,
            np.longlong,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uintc,
            np.float16,
            np.float32,
            np.float64,
        )
        if np.dtype(t) != np.dtype(np.uint64)
    )
)

_UI_THRESHOLD_FIELDS = frozenset(
    {
        "min_apical_engagement_mm",
        "min_circumferential_contact_deg",
        "max_ungrafted_jumping_gap_mm",
        "min_buccal_plate_mm",
        "min_palatal_engagement_fraction",
    }
)
_UI_QC_FIELDS = frozenset(
    {
        "site_id",
        "implant_diameter_mm",
        "implant_length_mm",
        "probe_max_mm",
        "n_angles",
        "n_depths",
        "apical_engagement_mm",
        "buccal_jumping_gap_mm",
        "min_buccal_plate_mm",
        "palatal_engagement_fraction",
        "graft_recommended_for_jumping_gap",
        "apex_fenestration_detected",
        "bone_geometry_certified",
        "thresholds",
        "status",
        "passed",
        "failure_reasons",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    }
)

_UI_DICOM_PS315_TAGS: Tuple[str, ...] = (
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
    "requestedprocedureid",
    "admissionid",
    "studyid",
    "studydate",
    "seriesdate",
    "acquisitiondate",
    "contentdate",
    "studytime",
    "seriestime",
    "acquisitiontime",
    "contenttime",
)

_UI_CONFUSABLE_MAP = str.maketrans(
    {
        "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E", "\u041d": "H",
        "\u0406": "I", "\u0419": "I", "\u041a": "K", "\u041c": "M", "\u041e": "O",
        "\u0420": "P", "\u0405": "S", "\u0422": "T", "\u0423": "Y", "\u0425": "X",
        "\u0408": "J", "\u0500": "D", "\u04c0": "I",
        "\u0430": "a", "\u0432": "b", "\u0441": "c", "\u0435": "e", "\u043d": "h",
        "\u04bb": "h", "\u0456": "i", "\u0439": "i", "\u043a": "k", "\u043c": "m",
        "\u043e": "o", "\u0440": "p", "\u0455": "s", "\u0442": "t", "\u0443": "y",
        "\u0445": "x", "\u0458": "j", "\u0501": "d", "\u04cf": "l", "\u0454": "e",
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H",
        "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
        "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
        "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b7": "n", "\u03b9": "i",
        "\u03ba": "k", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t",
        "\u03c5": "u", "\u03c7": "x",
        "\u0261": "g", "\u0260": "g", "\u0131": "i", "\u026a": "I",
        "\u0280": "R", "\u0299": "B", "\u029c": "H", "\u0251": "a",
        "\u025b": "e", "\u027e": "r", "\u028b": "v", "\u028c": "v",
        "\u0110": "D", "\u0111": "d",
    }
)

_UI_DICOM_TAG_RE = re.compile("|".join(_UI_DICOM_PS315_TAGS), re.IGNORECASE)
_UI_DICOM_NUMERIC_TAG_RE = re.compile(
    r"(?:^|[\W_]|(?<=[A-Za-z]))\(?\s*(?:0008|0010|0012|0018|0020|0032|0038|0040)\s*[\s_,.:/|\-+]{0,3}\s*[0-9a-f]{4}\s*\)?(?![0-9a-f])",
    re.IGNORECASE,
)
_UI_CLEAN_D_DIGIT_TOKEN_RE = re.compile(
    r"(?:^|(?<=[\s_.\-]))(QUAD|CAD|MOD|END|GUIDED|BUILD|GRID|FIELD|SEED|MAND|ID)([1-5])(?=$|[\s_.\-])"
)
_UI_PATH_OR_META_RE = re.compile(
    r"[/\\]|file:[/]{2,}|[~][/\\]|(?<!\w)[A-Za-z]:|\.\.|[@{}\[\]<>\"'`;|]"
)
_UI_DIGIT_STRIP_RE = re.compile(r"[\s_.\-()/+,:'\";|]+")
_UI_NINE_DIGITS_RE = re.compile(r"\d{9,}")
_UI_CAMEL_SPLIT_RE = re.compile(
    r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])"
)
_UI_SEP_STRIP_RE = re.compile(r"[^a-z0-9]+")
_UI_FORBIDDEN_LITERALS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "true", "false", "null", "none"}
)
_UI_PHI_SUBSTR_RE = re.compile(
    r"patient(?:name|id|birth|address|phone|sex|age|comments)?"
    r"|dateofbirth|birthdate|birthtime|fullname|firstname|lastname|givenname|familyname|surname|myname"
    r"|medicalrecord|nationalid|accessionnumber|accessionnum|requestedprocedureid|admissionid"
    r"|benhnhan|ngaysinh|hovaten|hoten|dienthoai|diachi|cancuoc|chungminh"
    r"|passport|bhyt|cccd|cmnd|mrn|ssn",
    re.IGNORECASE,
)
_UI_PHI_WORD_RE = re.compile(
    r"(?:^|[\W_])(?:"
    r"patient|dob|mrn|ssn|cccd|cmnd|sdt|bn"
    r"|d[._-]?o[._-]?b|m[._-]?r[._-]?n|c[._-]?c[._-]?c[._-]?d|c[._-]?m[._-]?n[._-]?d|s[._-]?s[._-]?n|s[._-]?d[._-]?t|b[._-]?n"
    r"|first[\s_.\-]*name|last[\s_.\-]*name|full[\s_.\-]*name|my[\s_.\-]*name"
    r"|birth[\s_.\-]*date|date[\s_.\-]*of[\s_.\-]*birth"
    r"|benh[\s_.\-]*nhan|ngay[\s_.\-]*sinh|ho[\s_.\-]*va[\s_.\-]*ten|ho[\s_.\-]+ten"
    r"|(?:so[\s_.\-]*)?dien[\s_.\-]*thoai|dia[\s_.\-]*chi|can[\s_.\-]*cuoc|chung[\s_.\-]*minh"
    r"|email|e[\s_.\-]*mail|phone|telephone|mobile|address"
    r")(?:$|[\W_0-9])",
    re.IGNORECASE,
)
_UI_PHI_DELIM_RE = re.compile(
    r"(?:patient(?:name|id)?|dob|d[._-]?o[._-]?b|mrn|m[._-]?r[._-]?n|ssn|s[._-]?s[._-]?n"
    r"|cccd|c[._-]?c[._-]?c[._-]?d|cmnd|c[._-]?m[._-]?n[._-]?d|sdt|s[._-]?d[._-]?t|bn|b[._-]?n"
    r"|birth|name|email|phone|tel|address|benhnhan|ngaysinh|hoten)[\"']?\s*[:=|#?&]",
    re.IGNORECASE,
)
_UI_PHI_UPPER_CODE_RE = re.compile(r"(?:DOB|MRN|CCCD|CMND|SDT|SSN)(?=\d|[:=_\-.\s]|$)")
_UI_F06_UNIT_RE = re.compile(
    r"(?i:(?:^|[\W_])(?:"
    r"h[\W_]*u\.?"
    r"|g[\W_]*v\.?"
    r"|bmd"
    r"|gr[ae]y(?:[\W_]*values?)?"
    r"|cort(?:ical)?"
    r"|trabec(?:ular)?"
    r"|mineral"
    r"|calibrated"
    r"|hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|mat[\W_]*do(?:[\W_]*xuong)?"
    r"|xuong[\W_]*loai[\W_]*(?:[1-5]|i{1,3}|iv|v)"
    r"|loai[\W_]*xuong[\W_]*(?:[1-5]|i{1,3}|iv|v)"
    r"|do[\W_]*xam"
    r"|muc[\W_]*xam"
    r"|thang[\W_]*xam"
    r"|chi[\W_]*so[\W_]*xam"
    r"|gia[\W_]*tri[\W_]*xam"
    r"|xam[\W_]*\d+"
    r"|\d+[\W_]*xam"
    r")(?:$|[\W_]))"
    r"|(?i:(?:^|[\W_0-9]|(?-i:[A-Z]{2,}))(?:hu|gv)[\W_]*(?:\d+|val(?:ue)?|unit|mean|min|max|avg|std|med(?:ian)?|cal(?:ibrated)?|score|density|bone|raw|data|map|grid|stat(?:s)?|est|calc))"
    r"|(?i:[0-9]+[\W_]*(?:h[\W_]*u\.?|g[\W_]*v\.?)(?:$|[\W_]))"
    r"|(?:^|[\W_0-9]|[A-Z]{2,})(?:HU|GV)(?=[a-z])"
    r"|(?:^|[\W_])[A-Z]{2,}(?:HU|GV)(?:$|[\W_\d])"
    r"|(?<=[a-z])(?:HU|GV)"
    r"|(?-i:(?<=[A-Z]{2})(?:hu|Hu|gv|Gv)(?:[\W_]*\d+|(?![A-Za-z])))"
    r"|(?-i:(?<=[a-z])(?:Hu|Gv)(?:[\W_]*\d+|(?![a-z])))"
    r"|(?i:(?:^|[\W_])d[\W_]*[1-5](?:$|[\W_]))"
    r"|(?<=[a-z])D[\W_]*[1-5](?:$|[\W_])"
    r"|(?<=[A-Z])d[\W_]*[1-5](?:$|[\W_])"
    r"|(?i:(?:^|[\W_])(?:site|bone|cbct|crown|crn|tooth|imp|slv|arch|misch|lekholm|zarb|dens|density|type|class|qual|grade|score|level|zone|region|xuong|loai)[\W_]*d[\W_]*[1-5](?:$|[\W_]))"
)
_UI_F06_STRIPPED_RE = re.compile(
    r"(?:hounsfield|misch|lekholm|zarb|matdoxuong|matdodinhluong"
    r"|doxam|mucxam|thangxam|chisoxam|giatrixam|loaixuong|xuongloai"
    r"|grayvalue|greyvalue|bonedensity|density"
    r"|huvalue|gvvalue|huraw|gvraw|hudata|gvdata|humap|gvmap|hugrid|gvgrid|hustat|gvstat|huest|gvest|hucalc|gvcalc"
    r"|cort|trabec|mineral|bmd|calibrated)"
)


def _ui_has_forbidden_unicode(text: str) -> bool:
    return any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _UI_FORBIDDEN_UNICODE_CATS
        for ch in text
    )


def _ui_has_disallowed_char(text: str) -> bool:
    """Allowlist nghiêm ngặt: chỉ ASCII in được (0x20..0x7E), đ/Đ, dấu tổ hợp Mn Latin (0x0300..0x036F) sau chữ cái Latin, và chữ Latin NFC phân rã NFD về ASCII [A-Za-z] + Mn (0x0300..0x036F)."""
    prev_latin_or_mn = False
    for ch in text:
        cp = ord(ch)
        if 0x20 <= cp <= 0x7E:
            prev_latin_or_mn = ("A" <= ch <= "Z") or ("a" <= ch <= "z")
            continue
        if cp in (0x0110, 0x0111):
            prev_latin_or_mn = True
            continue
        cat = unicodedata.category(ch)
        if cat == "Mn":
            if (not prev_latin_or_mn) or not (0x0300 <= cp <= 0x036F):
                return True
            prev_latin_or_mn = True
            continue
        if cat not in ("Lu", "Ll", "Lt"):
            return True
        if "LATIN" not in unicodedata.name(ch, ""):
            return True
        if unicodedata.normalize("NFKC", ch) != unicodedata.normalize("NFC", ch):
            return True
        nfd = unicodedata.normalize("NFD", ch)
        if len(nfd) < 2:
            return True
        base = nfd[0]
        if not ("A" <= base <= "Z" or "a" <= base <= "z"):
            return True
        if not all(unicodedata.category(m) == "Mn" and 0x0300 <= ord(m) <= 0x036F for m in nfd[1:]):
            return True
        prev_latin_or_mn = True
    return False


def _ui_has_non_latin_script_letter(text: str) -> bool:
    return _ui_has_disallowed_char(text)


def _ui_canonical_site_key(site_id: str) -> str:
    """Khóa chuẩn hóa chống trùng lặp site_id theo NFKC/NFC/NFD, dấu gạch ngang và hoa/thường."""
    return unicodedata.normalize("NFKC", site_id).translate(_UI_DASH_MAP).casefold()


def _ui_fold_small_capitals(text: str) -> str:
    out = []
    for ch in text:
        uname = unicodedata.name(ch, "")
        if uname.startswith("LATIN LETTER SMALL CAPITAL "):
            suffix = uname[len("LATIN LETTER SMALL CAPITAL "):]
            if len(suffix) == 1 and "A" <= suffix <= "Z":
                out.append(suffix)
                continue
        out.append(ch)
    return "".join(out)


def _ui_fold_for_scan(text: str) -> str:
    mapped = _ui_fold_small_capitals(text.translate(_UI_CONFUSABLE_MAP))
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfd = unicodedata.normalize("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    no_marks = no_marks.replace("\u0111", "d").replace("\u0110", "D")
    return no_marks.translate(_UI_DASH_MAP)


def _ui_validate_label(value: Any, name: str) -> str:
    """Bộ lọc zero-echo độc lập tại tầng Slicer logic (ủy thác song song ivn.phi_f06_guard, miễn nhiễm monkeypatch module ivn)."""
    if type(value) is not str:
        raise SocketEngagementStepError(f"{name}: phải là chuỗi str thuần")
    if not value or value != value.strip() or len(value) > _UI_MAX_LABEL_LEN:
        raise SocketEngagementStepError(f"{name}: chuỗi rỗng, có khoảng trắng biên hoặc vượt {_UI_MAX_LABEL_LEN} ký tự")
    if _ui_has_forbidden_unicode(value):
        raise SocketEngagementStepError(f"{name}: chứa ký tự điều khiển hoặc ký tự ẩn bị cấm")
    nfkc = unicodedata.normalize("NFKC", value)
    if _ui_has_forbidden_unicode(nfkc):
        raise SocketEngagementStepError(f"{name}: chứa ký tự điều khiển hoặc ký tự ẩn bị cấm")
    if _ui_has_disallowed_char(value) or _ui_has_disallowed_char(nfkc):
        raise SocketEngagementStepError(f"{name}: chứa ký tự ngoài bảng ASCII/Latin tiếng Việt cho phép (0 echo)")

    if value in _UI_GUARD_GEOM_KEYS:
        raise SocketEngagementStepError(f"{name}: từ chối nhãn vi phạm quy tắc PHI / DICOM PS3.15 (0 echo)")

    try:
        _UI_GUARD_CLEAN_ID(value, field_name=name, max_len=_UI_MAX_LABEL_LEN)
    except _UI_GUARD_ERR as exc:
        if str(exc).endswith(": F06_DENSITY_CLAIM_DETECTED") and _UI_CLEAN_D_DIGIT_TOKEN_RE.search(value) is not None:
            masked = _UI_CLEAN_D_DIGIT_TOKEN_RE.sub(r"\1_\2", value)
            try:
                _UI_GUARD_CLEAN_ID(masked, field_name=name, max_len=max(_UI_MAX_LABEL_LEN, len(masked)))
            except _UI_GUARD_ERR:
                raise SocketEngagementStepError(f"{name}: từ chối nhãn vi phạm quy tắc PHI / DICOM / F06 (0 echo)") from None
        else:
            raise SocketEngagementStepError(f"{name}: từ chối nhãn vi phạm quy tắc PHI / DICOM / F06 (0 echo)") from None

    nfkc_dash = nfkc.translate(_UI_DASH_MAP)
    folded = _ui_fold_for_scan(value)
    if not folded.strip() or folded.lower() in _UI_FORBIDDEN_LITERALS:
        raise SocketEngagementStepError(f"{name}: không được là literal đặc biệt bị cấm")
    if (
        _UI_NINE_DIGITS_RE.search(_UI_DIGIT_STRIP_RE.sub("", nfkc_dash)) is not None
        or _UI_NINE_DIGITS_RE.search(_UI_DIGIT_STRIP_RE.sub("", folded)) is not None
    ):
        raise SocketEngagementStepError(f"{name}: từ chối chuỗi chứa >= 9 chữ số nghi ngờ PII/PHI")
    camel = _UI_CAMEL_SPLIT_RE.sub(" ", folded)
    stripped_sep = _UI_SEP_STRIP_RE.sub("", folded.lower())
    if (
        _UI_GUARD_DICOM_NUM_TAG(value)
        or _UI_GUARD_DICOM_NUM_TAG(folded)
        or _UI_DICOM_NUMERIC_TAG_RE.search(nfkc_dash) is not None
        or _UI_DICOM_NUMERIC_TAG_RE.search(folded) is not None
        or _UI_DICOM_NUMERIC_TAG_RE.search(camel) is not None
        or _UI_DICOM_TAG_RE.search(folded) is not None
        or _UI_DICOM_TAG_RE.search(stripped_sep) is not None
        or _UI_PHI_SUBSTR_RE.search(folded) is not None
        or _UI_PHI_SUBSTR_RE.search(stripped_sep) is not None
        or _UI_PHI_WORD_RE.search(folded) is not None
        or _UI_PHI_WORD_RE.search(camel) is not None
        or _UI_PHI_DELIM_RE.search(folded) is not None
        or _UI_PHI_UPPER_CODE_RE.search(folded) is not None
    ):
        raise SocketEngagementStepError(f"{name}: từ chối nhãn vi phạm quy tắc PHI / DICOM PS3.15 (0 echo)")
    if (
        _UI_F06_UNIT_RE.search(nfkc_dash) is not None
        or _UI_F06_UNIT_RE.search(folded) is not None
        or _UI_F06_UNIT_RE.search(camel) is not None
        or _UI_F06_STRIPPED_RE.search(stripped_sep) is not None
    ):
        raise SocketEngagementStepError(f"{name}: từ chối nhãn vi phạm quy tắc F06 (0 echo)")
    if _UI_PATH_OR_META_RE.search(value) is not None or _UI_PATH_OR_META_RE.search(folded) is not None:
        raise SocketEngagementStepError(f"{name}: từ chối ký tự đường dẫn hoặc siêu ký tự bị cấm (0 echo)")
    try:
        reject_quantitative_density(value, _path=name)
        reject_quantitative_density(folded, _path=name)
        reject_quantitative_density({value: ""}, _path=name)
    except BoneQualityError:
        raise SocketEngagementStepError(f"{name}: từ chối nhãn vi phạm quy tắc F06 (0 echo)") from None
    return value


def _ui_check_dict(obj: Any, expected_cls: type, expected_fields: frozenset, name: str) -> Dict[str, Any]:
    if type(obj) is not expected_cls:
        raise SocketEngagementStepError(f"{name}: phải là đúng kiểu {expected_cls.__name__}")
    for base in expected_cls.__mro__:
        base_dict = base.__dict__
        for field_name in expected_fields:
            if field_name in base_dict:
                attr = base_dict[field_name]
                if hasattr(attr, "__get__") or hasattr(attr, "__set__") or hasattr(attr, "__delete__"):
                    raise SocketEngagementStepError(f"{name}: phát hiện descriptor giả mạo trên thuộc tính {field_name}")
    inst_dict = object.__getattribute__(obj, "__dict__")
    if type(inst_dict) is not dict:
        raise SocketEngagementStepError(f"{name}: __dict__ phải là dict thuần")
    if "validate" in inst_dict:
        raise SocketEngagementStepError(f"{name}: phát hiện ghi đè thuộc tính validate")
    if not all(type(k) is str for k in inst_dict.keys()):
        raise SocketEngagementStepError(f"{name}: khóa __dict__ phải là str thuần")
    if set(inst_dict.keys()) != expected_fields:
        raise SocketEngagementStepError(f"{name}: tập thuộc tính bị giả mạo")
    try:
        _UI_GUARD_STRICT_DC_DICT(obj, expected_fields, label=name, expected_type=expected_cls)
    except _UI_GUARD_ERR:
        raise SocketEngagementStepError(f"{name}: thất bại kiểm định nghiêm ngặt dataclass __dict__") from None
    return inst_dict


def _ui_req_float(d: Dict[str, Any], key: str) -> float:
    val = d[key]
    if type(val) is not float or not math.isfinite(val) or abs(val) > _UI_MAX_FINITE_MAGNITUDE:
        raise SocketEngagementStepError(f"{key}: phải là float thuần hữu hạn")
    return val


def _ui_req_bool(d: Dict[str, Any], key: str) -> bool:
    val = d[key]
    if type(val) is not bool:
        raise SocketEngagementStepError(f"{key}: phải là bool thuần")
    return val


def _ui_verify_thresholds(thr: Any) -> Dict[str, float]:
    td = _ui_check_dict(thr, SocketEngagementThresholds, _UI_THRESHOLD_FIELDS, "thresholds")
    try:
        SocketEngagementThresholds.validate(thr)
    except SocketEngagementError:
        raise SocketEngagementStepError("thresholds không vượt qua kiểm định nội tại") from None

    def _thr_num(key: str) -> float:
        val = td[key]
        if type(val) not in _UI_ALLOWED_REAL_TYPES:
            raise SocketEngagementStepError(f"thresholds.{key}: phải là số thực hợp lệ (từ chối bool/uint64/lớp con)")
        try:
            out = float(val)
        except (OverflowError, ValueError, TypeError) as exc:
            raise SocketEngagementStepError(f"thresholds.{key}: tràn số khi chuyển đổi float") from exc
        if not math.isfinite(out) or abs(out) > _UI_MAX_FINITE_MAGNITUDE:
            raise SocketEngagementStepError(f"thresholds.{key}: giá trị không hữu hạn")
        return out

    min_ap = _thr_num("min_apical_engagement_mm")
    min_deg = _thr_num("min_circumferential_contact_deg")
    max_gap = _thr_num("max_ungrafted_jumping_gap_mm")
    min_pl = _thr_num("min_buccal_plate_mm")
    min_pal = _thr_num("min_palatal_engagement_fraction")
    if min_ap < 0.0 or not (0.0 < min_deg <= 360.0) or max_gap < 0.0 or min_pl < 0.0 or not (0.0 <= min_pal <= 1.0):
        raise SocketEngagementStepError("Ngưỡng đánh giá trong thresholds nằm ngoài miền hợp lệ")
    return {
        "min_apical_engagement_mm": min_ap,
        "min_circumferential_contact_deg": min_deg,
        "max_ungrafted_jumping_gap_mm": max_gap,
        "min_buccal_plate_mm": min_pl,
        "min_palatal_engagement_fraction": min_pal,
    }


def _ui_verify_site_qc(item: Any) -> Tuple[Dict[str, Any], str, List[str], bool, bool]:
    d = _ui_check_dict(item, ImmediateSocketEngagementQC, _UI_QC_FIELDS, "qc_item")
    try:
        ImmediateSocketEngagementQC.validate(item)
    except SocketEngagementError:
        raise SocketEngagementStepError("Báo cáo QC đặt implant tức thì không vượt qua kiểm định nội tại") from None

    site_id = _ui_validate_label(d["site_id"], "site_id")
    thr = _ui_verify_thresholds(d["thresholds"])

    diam = _ui_req_float(d, "implant_diameter_mm")
    length = _ui_req_float(d, "implant_length_mm")
    probe_max = _ui_req_float(d, "probe_max_mm")
    apical = _ui_req_float(d, "apical_engagement_mm")
    gap = _ui_req_float(d, "buccal_jumping_gap_mm")
    plate = _ui_req_float(d, "min_buccal_plate_mm")
    palatal = _ui_req_float(d, "palatal_engagement_fraction")

    n_ang = d["n_angles"]
    n_dep = d["n_depths"]
    if type(n_ang) is not int or not (8 <= n_ang <= _UI_MAX_ANGLES):
        raise SocketEngagementStepError("n_angles trong báo cáo QC không hợp lệ")
    if type(n_dep) is not int or not (8 <= n_dep <= _UI_MAX_DEPTHS):
        raise SocketEngagementStepError("n_depths trong báo cáo QC không hợp lệ")
    if diam <= 0.0 or length <= 0.0 or probe_max <= 0.0:
        raise SocketEngagementStepError("Kích thước implant hoặc probe_max_mm không hợp lệ")
    if not (0.0 <= apical <= length + 1e-9) or not (0.0 <= gap <= probe_max + 1e-9) or not (0.0 <= plate <= probe_max + 1e-9):
        raise SocketEngagementStepError("Số đo tiếp xúc hoặc bản xương vượt quá phạm vi vật lý")
    if gap + plate > probe_max + 1e-9 or not (0.0 <= palatal <= 1.0 + 1e-9):
        raise SocketEngagementStepError("Số đo đại số buccal/palatal không nhất quán")

    graft_rec = _ui_req_bool(d, "graft_recommended_for_jumping_gap")
    apex_fen = _ui_req_bool(d, "apex_fenestration_detected")
    certified = _ui_req_bool(d, "bone_geometry_certified")
    passed = _ui_req_bool(d, "passed")
    req_doc = _ui_req_bool(d, "requires_doctor_confirmation")

    expected_graft = gap > thr["max_ungrafted_jumping_gap_mm"] + _UI_BOUNDARY_EPS
    if graft_rec is not expected_graft:
        raise SocketEngagementStepError("graft_recommended_for_jumping_gap mâu thuẫn với ngưỡng khoảng hở nhảy")

    st = d["status"]
    reasons = d["failure_reasons"]
    if type(st) is not str or st not in _UI_VALID_STATUSES or type(reasons) is not tuple:
        raise SocketEngagementStepError("status/failure_reasons không đúng kiểu thuần")
    try:
        _UI_GUARD_CLOSED_REASONS(reasons, _UI_FAILURE_REASON_SET, field_name="failure_reasons")
    except _UI_GUARD_ERR:
        raise SocketEngagementStepError("failure_reasons chứa mã ngoài danh mục kỹ thuật cho phép hoặc trùng lặp") from None
    for r in reasons:
        if type(r) is not str or r not in _UI_FAILURE_REASON_SET:
            raise SocketEngagementStepError("failure_reasons chứa mã ngoài danh mục kỹ thuật cho phép")

    # Tái tính độc lập status/passed/failure_reasons (miễn nhiễm monkeypatch ImmediateSocketEngagementQC.validate)
    if not certified:
        exp_status, exp_passed, exp_reasons = "UNKNOWN", False, ["BONE_GEOMETRY_UNCERTIFIED"]
    else:
        exp_reasons = []
        if apical < thr["min_apical_engagement_mm"] - _UI_BOUNDARY_EPS:
            exp_reasons.append("APICAL_ENGAGEMENT_INSUFFICIENT")
        if plate < thr["min_buccal_plate_mm"] - _UI_BOUNDARY_EPS:
            exp_reasons.append("BUCCAL_PLATE_THIN_OR_DEHISCENCE")
        if palatal < thr["min_palatal_engagement_fraction"] - _UI_BOUNDARY_EPS:
            exp_reasons.append("PALATAL_ENGAGEMENT_INSUFFICIENT")
        if apex_fen:
            exp_reasons.append("APEX_FENESTRATION_DETECTED")
        if gap > thr["max_ungrafted_jumping_gap_mm"] + _UI_BOUNDARY_EPS:
            exp_reasons.append("JUMPING_GAP_REQUIRES_GRAFT")
        if exp_reasons:
            exp_status, exp_passed = "FAIL", False
        else:
            exp_status, exp_passed = "PASS", True

    if st != exp_status or passed is not exp_passed or reasons != tuple(exp_reasons):
        raise SocketEngagementStepError("Trạng thái PASS/FAIL/UNKNOWN mâu thuẫn với số đo và chứng nhận hình học xương")
    if (
        type(d["evidence_tier"]) is not str
        or d["evidence_tier"] != "ESTIMATED"
        or type(d["review_mode"]) is not str
        or d["review_mode"] != "draft_ai"
        or req_doc is not True
    ):
        raise SocketEngagementStepError("Nhãn an toàn lâm sàng (ESTIMATED/draft_ai/requires_doctor_confirmation) bị giả mạo")

    site_dict: Dict[str, Any] = {
        "site_id": site_id,
        "implant_diameter_mm": diam,
        "implant_length_mm": length,
        "probe_max_mm": probe_max,
        "n_angles": n_ang,
        "n_depths": n_dep,
        "apical_engagement_mm": apical,
        "buccal_jumping_gap_mm": gap,
        "min_buccal_plate_mm": plate,
        "palatal_engagement_fraction": palatal,
        "graft_recommended_for_jumping_gap": graft_rec,
        "apex_fenestration_detected": apex_fen,
        "bone_geometry_certified": certified,
        "thresholds": thr,
        "status": exp_status,
        "passed": exp_passed,
        "failure_reasons": list(exp_reasons),
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
    }
    return site_dict, exp_status, exp_reasons, graft_rec, apex_fen


def immediate_socket_engagement_diagnostics(
    qc_results: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Tổng hợp chẩn đoán QC đặt implant tức thì chỉ-đọc, chống giả mạo, 0 PHI, ``allow_nan=False`` JSON.

    Không bao giờ sửa đổi ``review_graph`` (chỉ giữ tham số chỉ-đọc để đối chiếu trạng thái quy trình).
    """
    _ = review_graph  # Tuyệt đối không đột biến ReviewGraph / WorkflowGate
    clean_tag = _ui_validate_label(case_tag, "case_tag")

    if qc_results is None:
        items: List[Any] = []
    elif type(qc_results) is ImmediateSocketEngagementQC:
        items = [qc_results]
    elif type(qc_results) in (list, tuple):
        if len(qc_results) > _UI_MAX_SITES:
            raise SocketEngagementStepError(f"qc_results vượt quá giới hạn {_UI_MAX_SITES} vị trí")
        items = list(qc_results)
    else:
        raise SocketEngagementStepError("qc_results phải là ImmediateSocketEngagementQC hoặc list/tuple các báo cáo QC")

    site_dicts: List[Dict[str, Any]] = []
    seen_site_ids: set = set()
    all_reasons: List[str] = []
    n_passed = 0
    n_failed = 0
    n_unknown = 0
    any_graft = False
    any_fen = False

    for item in items:
        sd, st, reasons, graft_rec, apex_fen = _ui_verify_site_qc(item)
        canonical_id = _ui_canonical_site_key(sd["site_id"])
        if canonical_id in seen_site_ids:
            raise SocketEngagementStepError("Phát hiện trùng lặp site_id trong danh sách báo cáo QC")
        seen_site_ids.add(canonical_id)
        site_dicts.append(sd)
        if st == "PASS":
            n_passed += 1
        elif st == "FAIL":
            n_failed += 1
        else:
            n_unknown += 1
        if graft_rec:
            any_graft = True
        if apex_fen:
            any_fen = True
        for r in reasons:
            if r not in all_reasons:
                all_reasons.append(r)

    if not site_dicts:
        overall_status = "UNKNOWN"
    elif n_failed > 0:
        overall_status = "FAIL"
    elif n_unknown > 0:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    payload: Dict[str, Any] = {
        "frame": "CBCT_LPS",
        "units": "mm",
        "case_tag": clean_tag,
        "overall_status": overall_status,
        "passed": bool(overall_status == "PASS"),
        "n_sites": len(site_dicts),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_unknown": n_unknown,
        "any_graft_recommended": any_graft,
        "any_apex_fenestration": any_fen,
        "failure_reasons": all_reasons,
        "sites": site_dicts,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "not_for_clinical_use": True,
    }
    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise SocketEngagementStepError("Kết quả chẩn đoán không thể tuần tự hóa JSON sạch (allow_nan=False)") from exc
    return payload
