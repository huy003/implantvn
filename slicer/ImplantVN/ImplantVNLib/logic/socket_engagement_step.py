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


# =============================================================================
# V2-215 (ADAPTER-SOCKET-ENGAGEMENT-QC): Chairside Preset, ROI Crop & Adapter
# =============================================================================

from collections.abc import (
    Iterable as _a215_Iterable,
    Mapping as _a215_Mapping,
)
import os as _a215_os
from pathlib import Path as _a215_Path
import stat as _a215_stat
import sys as _a215_sys
from typing import (
    FrozenSet as _a215_FrozenSet,
    Set as _a215_Set,
    Union as _a215_Union,
)

from ivn import frames as _a215_frames
from ivn import review as _a215_review
from ivn.socket_engagement_qc import (
    SocketImplantSpec as _a215_SocketImplantSpec,
    evaluate_immediate_socket_engagement_qc as _a215_eval_socket_qc,
)

# Module-load-bound canonical references (immune to post-import monkeypatching).
_a215_JSON_LOADS = json.loads
_a215_JSON_DECODE_ERROR = json.JSONDecodeError
_a215_ISFINITE = math.isfinite
_a215_COPYSIGN = math.copysign
_a215_FLOOR = math.floor
_a215_CEIL = math.ceil
_a215_HYPOT = math.hypot
_a215_ASSERT_RIGID = _a215_frames.assert_rigid
_a215_FRAME_ERROR = _a215_frames.FrameError
_a215_CLEAN_ID = _UI_GUARD_CLEAN_ID
_a215_GUARD_ERR = _UI_GUARD_ERR
_a215_SPEC_CLS = _a215_SocketImplantSpec
_a215_THR_CLS = SocketEngagementThresholds
_a215_QC_CLS = ImmediateSocketEngagementQC
_a215_QC_ERR = SocketEngagementError
_a215_EVAL_QC = _a215_eval_socket_qc
_a215_DIAG = immediate_socket_engagement_diagnostics

# Strict V2-138 read-only ReviewGraph validator bindings (cloned from asc_emergence_step:42-193,
# self-contained without relative imports and without importing dataclasses).
_a215_REVIEW_GRAPH = _a215_review.ReviewGraph
_a215_AUDIT_LOG = _a215_review._AuditLogList
_a215_ARTIFACT = _a215_review.Artifact
_a215_LOG_PROPERTY = _a215_REVIEW_GRAPH.__dict__.get("log")
_a215_GRAPH_FIELDS: Dict[str, type] = {
    "a": dict,
    "_events": list,
    "_log_entries": _a215_AUDIT_LOG,
    "_artifact_specs": dict,
    "_chain_bindings": dict,
    "_retired_decision_seals": set,
    "_version_bump_ns": dict,
    "_graph_nonce": str,
}
_a215_ARTIFACT_FIELDS: _a215_FrozenSet[str] = frozenset(_a215_ARTIFACT.__dataclass_fields__.keys())
_a215_ARTIFACT_STATES: _a215_FrozenSet[str] = frozenset(_a215_review.ALLOWED)
_a215_LOG_KEYS = _a215_review._REQUIRED_LOG_KEYS
_a215_EVENT_KEYS = _a215_review._REQUIRED_EVENT_KEYS
_a215_CREATE_KEYS = _a215_review._REQUIRED_CREATE_EVENT_KEYS
_a215_RESERVED_NOTE = _a215_review._RESERVED_NOTE_RE


def _a215_storage_layout(cls: type, fields: Any) -> Tuple[type, Tuple[type, ...], Tuple[Any, ...]]:
    names = set(fields) | {"__dict__", "__getattribute__", "__getattr__"}
    mro = type.__getattribute__(cls, "__mro__")
    entries = []
    for base in mro:
        if base is object or base is list:
            continue
        namespace = type.__getattribute__(base, "__dict__")
        present = {name: namespace[name] for name in names if name in namespace}
        entries.append((base, present, names.difference(present)))
    return cls, mro, tuple(entries)


_a215_REVIEW_LAYOUTS = (
    _a215_storage_layout(_a215_REVIEW_GRAPH, set(_a215_GRAPH_FIELDS) | {"log", "add", "__deepcopy__"}),
    _a215_storage_layout(_a215_ARTIFACT, _a215_ARTIFACT_FIELDS),
    _a215_storage_layout(
        _a215_AUDIT_LOG,
        {
            "_owner",
            "__iter__",
            "__len__",
            "__delitem__",
            "__setitem__",
            "pop",
            "clear",
            "remove",
            "sort",
            "reverse",
            "append",
            "extend",
            "insert",
        },
    ),
)


def _a215_check_review_layouts() -> None:
    for cls, expected, entries in _a215_REVIEW_LAYOUTS:
        mro = type.__getattribute__(cls, "__mro__")
        if len(mro) != len(expected) or any(a is not b for a, b in zip(mro, expected)):
            raise SocketEngagementStepError("review_graph: INVALID_CLASS_LAYOUT")
        for base, originals, absent in entries:
            namespace = type.__getattribute__(base, "__dict__")
            if (
                not all(type(k) is str for k in namespace)
                or any(k in namespace for k in absent)
                or any(k not in namespace or namespace[k] is not v for k, v in originals.items())
            ):
                raise SocketEngagementStepError("review_graph: INVALID_DESCRIPTOR")


def _a215_plain_dict(value: Any) -> bool:
    return type(value) is dict and all(type(k) is str for k in value)


def _a215_validate_review_history(events: list, log: list, specs: dict) -> None:
    if list.__len__(events) != list.__len__(log):
        raise SocketEngagementStepError("review_graph: INVALID_LOG_LENGTH")
    created: _a215_Set[str] = set()
    for event, entry in zip(list.__iter__(events), list.__iter__(log)):
        if (
            not _a215_plain_dict(event)
            or not _a215_plain_dict(entry)
            or entry.keys() != _a215_LOG_KEYS
            or type(event.get("op")) is not str
        ):
            raise SocketEngagementStepError("review_graph: INVALID_RECORD")
        create = event["op"] == "create"
        if (
            event.keys() != (_a215_CREATE_KEYS if create else _a215_EVENT_KEYS)
            or type(event["version"]) is not int
            or event["version"] < 1
        ):
            raise SocketEngagementStepError("review_graph: INVALID_EVENT")
        for key in _a215_LOG_KEYS:
            value = event[key]
            if key == "from" and value is None and entry[key] is None:
                continue
            if type(value) is not str or type(entry[key]) is not str:
                raise SocketEngagementStepError("review_graph: INVALID_RECORD")
            if key == "note" and event["op"] == "transition" and _a215_RESERVED_NOTE.fullmatch(value):
                value = f"clinician_note: {value}"
            if entry[key] != value:
                raise SocketEngagementStepError("review_graph: LOG_EVENT_MISMATCH")
        aid = event["artifact"]
        if create:
            deps = event["depends_on"]
            if (
                aid in created
                or type(event["kind"]) is not str
                or (type(deps) is not tuple and type(deps) is not list)
                or not all(type(dep) is str for dep in deps)
                or specs.get(aid) != (event["kind"], tuple(deps))
            ):
                raise SocketEngagementStepError("review_graph: INVALID_CREATION")
            created.add(aid)
    if created != specs.keys():
        raise SocketEngagementStepError("review_graph: MISSING_CREATION")


def _a215_validate_review_graph(graph: Any) -> None:
    """Validate V2-138 ReviewGraph storage read-only without touching descriptors or mutating."""
    module = object.__getattribute__(_a215_review, "__dict__")
    if (
        type(graph) is not _a215_REVIEW_GRAPH
        or type(_a215_LOG_PROPERTY) is not property
        or module.get("ReviewGraph") is not _a215_REVIEW_GRAPH
        or module.get("_AuditLogList") is not _a215_AUDIT_LOG
        or module.get("Artifact") is not _a215_ARTIFACT
    ):
        raise SocketEngagementStepError("review_graph: INVALID_GRAPH_OR_LOG_DESCRIPTOR")
    _a215_check_review_layouts()
    state = object.__getattribute__(graph, "__dict__")
    if (
        not _a215_plain_dict(state)
        or state.keys() != _a215_GRAPH_FIELDS.keys()
        or any(type(state[k]) is not cls for k, cls in _a215_GRAPH_FIELDS.items())
    ):
        raise SocketEngagementStepError("review_graph: INVALID_FIELDS")

    artifacts, specs = state["a"], state["_artifact_specs"]
    bumps, nonce = state["_version_bump_ns"], state["_graph_nonce"]
    if (
        not _a215_plain_dict(artifacts)
        or not _a215_plain_dict(specs)
        or artifacts.keys() != specs.keys()
        or not _a215_plain_dict(bumps)
        or not all(type(ns) is int for ns in bumps.values())
        or not all(type(k) is str for k in state["_retired_decision_seals"])
        or len(nonce) != 32
        or any(c not in "0123456789abcdef" for c in nonce)
    ):
        raise SocketEngagementStepError("review_graph: INVALID_STORAGE")
    for aid, artifact in artifacts.items():
        if type(artifact) is not _a215_ARTIFACT:
            raise SocketEngagementStepError("review_graph: INVALID_ARTIFACT")
        art = object.__getattribute__(artifact, "__dict__")
        if not _a215_plain_dict(art) or art.keys() != _a215_ARTIFACT_FIELDS:
            raise SocketEngagementStepError("review_graph: INVALID_ARTIFACT")
        deps, spec = art["depends_on"], specs[aid]
        if (
            type(art["id"]) is not str
            or art["id"] != aid
            or type(art["kind"]) is not str
            or type(art["state"]) is not str
            or art["state"] not in _a215_ARTIFACT_STATES
            or type(art["version"]) is not int
            or art["version"] < 1
            or type(deps) is not list
            or not all(type(dep) is str for dep in deps)
            or type(spec) is not tuple
            or len(spec) != 2
            or type(spec[0]) is not str
            or type(spec[1]) is not tuple
            or not all(type(dep) is str for dep in spec[1])
            or spec != (art["kind"], tuple(deps))
        ):
            raise SocketEngagementStepError("review_graph: INVALID_ARTIFACT_SPEC")

    for chain, record in state["_chain_bindings"].items():
        if type(chain) is not tuple or not chain or not _a215_plain_dict(record):
            raise SocketEngagementStepError("review_graph: INVALID_BINDING")
        for pair in chain:
            if (
                type(pair) is not tuple
                or len(pair) != 2
                or type(pair[0]) is not str
                or type(pair[1]) is not int
                or pair[1] < 1
            ):
                raise SocketEngagementStepError("review_graph: INVALID_BINDING")

    log = state["_log_entries"]
    log_state = object.__getattribute__(log, "__dict__")
    if (
        not _a215_plain_dict(log_state)
        or set(log_state.keys()) != {"_owner"}
        or log_state["_owner"] is not graph
    ):
        raise SocketEngagementStepError("review_graph: INVALID_LOG_OWNER")
    _a215_validate_review_history(state["_events"], log, specs)


DEFAULT_SOCKET_ENGAGEMENT_QC_PRESET: _a215_Path = (
    _a215_Path(__file__).resolve().parents[4] / "config" / "presets" / "socket_engagement_qc_ivn.json"
)
_a215_MAX_PRESET_BYTES: int = 65536
_a215_MAX_DISCLAIMER_CHARS: int = 1024
_a215_MAX_ROI_VOXELS: int = 64_000_000
_a215_ALLOWED_PRESET_SOURCES: _a215_FrozenSet[str] = frozenset({"ivn_estimated_no_bsr_formula"})
_a215_PRESET_TOP_KEYS: _a215_FrozenSet[str] = frozenset(
    {
        "schema_version",
        "preset_id",
        "preset_source",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "disclaimer_vi",
        "assumptions",
        "parameters",
    }
)
_a215_PRESET_ASSUMPTIONS_KEYS: _a215_FrozenSet[str] = frozenset(
    {
        "assumed_collar_height_mm",
        "default_probe_max_mm",
        "default_n_angles",
        "default_n_depths",
    }
)
_a215_WINDOWS_SYMLINK_REPARSE_TAGS: _a215_FrozenSet[int] = frozenset({0xA000000C, 0xA0000003})
_a215_PERMANENT_FDI: _a215_FrozenSet[int] = frozenset(
    {
        11, 12, 13, 14, 15, 16, 17, 18,
        21, 22, 23, 24, 25, 26, 27, 28,
        31, 32, 33, 34, 35, 36, 37, 38,
        41, 42, 43, 44, 45, 46, 47, 48,
    }
)
_a215_ADAPTER_REASON_ORDER: Tuple[str, ...] = (
    "SOCKET_VOID_MASK_UNSEGMENTED",
    "BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES",
    "IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED",
)
_a215_ADAPTER_REASON_SET: _a215_FrozenSet[str] = frozenset(_a215_ADAPTER_REASON_ORDER)
_a215_REASON_DISPLAY: Dict[str, str] = {
    "BONE_GEOMETRY_UNCERTIFIED": "BONE_GEOMETRY_UNCERTIFIED",
    "APICAL_ENGAGEMENT_INSUFFICIENT": "APICAL_ENGAGEMENT_INSUFFICIENT",
    "BUCCAL_PLATE_THIN_OR_DEHISCENCE": "BUCCAL_PLATE_THIN_OR_DEHISCENCE",
    "PALATAL_ENGAGEMENT_INSUFFICIENT": "PALATAL_ENGAGEMENT_INSUFFICIENT",
    "APEX_FENESTRATION_DETECTED": "APEX_FENESTRATION_DETECTED",
    "JUMPING_GAP_REQUIRES_GRAFT": "JUMPING_GAP_REQUIRES_GRAFT",
    "SOCKET_VOID_MASK_UNSEGMENTED": "SOCKET_VOID_MASK_UNSEGMENTED",
    "BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES": "BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES",
    "IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED": "IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED",
}
_a215_UNKNOWN_QC_STATUS: str = (
    "UNKNOWN (QC_UNAVAILABLE) · QC độ bám xương đặt implant tức thì · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)
_a215_FAIL_QC_STATUS: str = (
    "FAIL (QC_FAIL_DISPLAY_FALLBACK) · QC độ bám xương đặt implant tức thì · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)
_a215_ALLOWED_SCALAR_TYPE_NAMES: _a215_FrozenSet[str] = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
    }
)
_a215_WRAP_ERRORS = (
    _a215_QC_ERR,
    _a215_GUARD_ERR,
    _a215_FRAME_ERROR,
    ValueError,
    TypeError,
    ArithmeticError,
    LookupError,
    AttributeError,
    RuntimeError,
)

__all__ = [
    *__all__,
    "DEFAULT_SOCKET_ENGAGEMENT_QC_PRESET",
    "SocketEngagementQCPreset",
    "load_socket_engagement_qc_preset",
    "crop_socket_mask_roi_zyx",
    "evaluate_chairside_socket_engagement_qc",
    "format_socket_engagement_qc_status",
]


class SocketEngagementQCPreset:
    """Validated immutable chairside preset for immediate extraction socket engagement QC."""

    __slots__ = (
        "schema_version",
        "preset_id",
        "preset_source",
        "thresholds",
        "assumed_collar_height_mm",
        "default_probe_max_mm",
        "default_n_angles",
        "default_n_depths",
        "disclaimer_vi",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    )

    def __init__(
        self,
        schema_version: int,
        preset_id: str,
        preset_source: str,
        thresholds: SocketEngagementThresholds,
        assumed_collar_height_mm: float,
        default_probe_max_mm: float,
        default_n_angles: int,
        default_n_depths: int,
        disclaimer_vi: str,
        frame: str = "CBCT_LPS",
        units: str = "mm",
        evidence_tier: str = "ESTIMATED",
        review_mode: str = "draft_ai",
        requires_doctor_confirmation: bool = True,
    ) -> None:
        if type(self) is not SocketEngagementQCPreset:
            raise SocketEngagementStepError("socket_engagement_qc_preset: SUBCLASS_REJECTED")
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "preset_id", preset_id)
        object.__setattr__(self, "preset_source", preset_source)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "assumed_collar_height_mm", assumed_collar_height_mm)
        object.__setattr__(self, "default_probe_max_mm", default_probe_max_mm)
        object.__setattr__(self, "default_n_angles", default_n_angles)
        object.__setattr__(self, "default_n_depths", default_n_depths)
        object.__setattr__(self, "disclaimer_vi", disclaimer_vi)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "evidence_tier", evidence_tier)
        object.__setattr__(self, "review_mode", review_mode)
        object.__setattr__(self, "requires_doctor_confirmation", requires_doctor_confirmation)

    def _as_tuple(self) -> Tuple[Any, ...]:
        return tuple(object.__getattribute__(self, name) for name in SocketEngagementQCPreset.__slots__)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("frozen preset instance")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("frozen preset instance")

    def __eq__(self, other: object) -> bool:
        if type(other) is not SocketEngagementQCPreset:
            return NotImplemented
        return self._as_tuple() == other._as_tuple()

    def __hash__(self) -> int:
        return hash(self._as_tuple())

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{name}={object.__getattribute__(self, name)!r}"
            for name in SocketEngagementQCPreset.__slots__
        )
        return f"SocketEngagementQCPreset({parts})"


def _a215_clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _a215_is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def _a215_is_valid_preset_token(value: object) -> bool:
    if type(value) is not str:
        return False
    n = len(value)
    if n < 1 or n > 64 or not _a215_is_ascii_alnum(value[0]):
        return False
    for ch in value[1:]:
        if not (_a215_is_ascii_alnum(ch) or ch in ("_", ".", "-")):
            return False
    return True


def _a215_reject_non_finite_constant(_token: str) -> Any:
    raise SocketEngagementStepError("socket_engagement_qc_preset: NON_FINITE_JSON_CONSTANT")


def _a215_reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise SocketEngagementStepError("socket_engagement_qc_preset: DUPLICATE_JSON_KEY")
        out[key] = val
    return out


def _a215_preset_exact_float(
    value: object,
    *,
    allow_zero: bool,
    max_value: float,
) -> float:
    if type(value) not in (int, float):
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_NUMERIC_PARAMETER")
    try:
        fv = float(value)
    except OverflowError:
        raise SocketEngagementStepError("socket_engagement_qc_preset: NUMERIC_OVERFLOW") from None
    if not _a215_ISFINITE(fv):
        raise SocketEngagementStepError("socket_engagement_qc_preset: NON_FINITE_PARAMETER")
    if fv == 0.0 and _a215_COPYSIGN(1.0, fv) < 0.0:
        raise SocketEngagementStepError("socket_engagement_qc_preset: NEGATIVE_ZERO_REJECTED")
    if abs(fv) > max_value:
        raise SocketEngagementStepError("socket_engagement_qc_preset: PARAMETER_OUT_OF_RANGE")
    if allow_zero:
        if fv < 0.0:
            raise SocketEngagementStepError("socket_engagement_qc_preset: NEGATIVE_PARAMETER_REJECTED")
    else:
        if fv <= 0.0:
            raise SocketEngagementStepError("socket_engagement_qc_preset: NON_POSITIVE_PARAMETER_REJECTED")
    return _a215_clean_zero(fv)


def _a215_preset_exact_int(value: object, *, min_value: int, max_value: int) -> int:
    if type(value) is not int:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_INTEGER_PARAMETER")
    if value < min_value or value > max_value:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INTEGER_OUT_OF_RANGE")
    return value


def _a215_validate_preset_disclaimer(value: object) -> str:
    if type(value) is not str or not value or not value.strip() or value != value.strip():
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_DISCLAIMER")
    if len(value) > _a215_MAX_DISCLAIMER_CHARS:
        raise SocketEngagementStepError("socket_engagement_qc_preset: DISCLAIMER_TOO_LONG")
    if "/" in value or "\\" in value or "\u00b5" in value or "\u03bc" in value:
        raise SocketEngagementStepError("socket_engagement_qc_preset: DISCLAIMER_POLICY_REJECTED")
    try:
        return _a215_CLEAN_ID(
            value,
            field_name="disclaimer_vi",
            ascii_only=False,
            max_len=_a215_MAX_DISCLAIMER_CHARS,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _a215_GUARD_ERR:
        raise SocketEngagementStepError("socket_engagement_qc_preset: DISCLAIMER_POLICY_REJECTED") from None


def _a215_is_macos_root_alias(path: _a215_Path) -> bool:
    return _a215_sys.platform == "darwin" and path.is_absolute() and str(path) in ("/var", "/tmp", "/etc")


def _a215_assert_not_symlink_or_junction(cur: _a215_Path) -> None:
    if _a215_is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise SocketEngagementStepError("socket_engagement_qc_preset: SYMLINK_PATH_REJECTED")
        is_junction = getattr(_a215_os.path, "isjunction", None)
        if callable(is_junction) and is_junction(cur):
            raise SocketEngagementStepError("socket_engagement_qc_preset: SYMLINK_PATH_REJECTED")
        lst = _a215_os.lstat(cur)
    except SocketEngagementStepError:
        raise
    except OSError:
        raise SocketEngagementStepError("socket_engagement_qc_preset: UNREADABLE_PRESET_FILE") from None
    if _a215_stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in _a215_WINDOWS_SYMLINK_REPARSE_TAGS:
        raise SocketEngagementStepError("socket_engagement_qc_preset: SYMLINK_PATH_REJECTED")


def _a215_assert_no_symlink_chain(path: _a215_Path) -> None:
    if not path.is_absolute():
        cur: Optional[_a215_Path] = None
        for part in path.parts:
            cur = _a215_Path(part) if cur is None else (cur / part)
            if part in ("", ".", ".."):
                continue
            _a215_assert_not_symlink_or_junction(cur)
        try:
            anchored = _a215_Path.cwd() / path
        except OSError:
            raise SocketEngagementStepError("socket_engagement_qc_preset: UNREADABLE_PRESET_FILE") from None
    else:
        anchored = path

    parts = anchored.parts
    if anchored.anchor and len(parts) >= 2:
        cur_abs = _a215_Path(anchored.anchor)
        for part in parts[1:]:
            cur_abs = cur_abs / part
            if part in ("", ".", ".."):
                continue
            _a215_assert_not_symlink_or_junction(cur_abs)


def _a215_read_regular_preset_text(path: _a215_Path) -> str:
    _a215_assert_no_symlink_chain(path)
    try:
        lst = _a215_os.lstat(path)
    except OSError:
        raise SocketEngagementStepError("socket_engagement_qc_preset: UNREADABLE_PRESET_FILE") from None

    if (
        _a215_stat.S_ISLNK(lst.st_mode)
        or getattr(lst, "st_reparse_tag", 0) in _a215_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a215_stat.S_ISREG(lst.st_mode)
    ):
        raise SocketEngagementStepError("socket_engagement_qc_preset: NOT_REGULAR_FILE")
    if lst.st_size > _a215_MAX_PRESET_BYTES:
        raise SocketEngagementStepError("socket_engagement_qc_preset: PRESET_FILE_TOO_LARGE")

    try:
        resolved = path.resolve(strict=True)
        rst = _a215_os.lstat(resolved)
    except OSError:
        raise SocketEngagementStepError("socket_engagement_qc_preset: UNREADABLE_PRESET_FILE") from None
    if (
        _a215_stat.S_ISLNK(rst.st_mode)
        or getattr(rst, "st_reparse_tag", 0) in _a215_WINDOWS_SYMLINK_REPARSE_TAGS
        or not _a215_stat.S_ISREG(rst.st_mode)
        or (rst.st_dev, rst.st_ino) != (lst.st_dev, lst.st_ino)
    ):
        raise SocketEngagementStepError("socket_engagement_qc_preset: NOT_REGULAR_FILE")
    if rst.st_size > _a215_MAX_PRESET_BYTES:
        raise SocketEngagementStepError("socket_engagement_qc_preset: PRESET_FILE_TOO_LARGE")

    flags = _a215_os.O_RDONLY | getattr(_a215_os, "O_NOFOLLOW", 0)
    try:
        fd = _a215_os.open(_a215_os.fspath(path), flags)
    except OSError:
        raise SocketEngagementStepError("socket_engagement_qc_preset: UNABLE_TO_OPEN_PRESET") from None

    try:
        fst = _a215_os.fstat(fd)
        if (
            not _a215_stat.S_ISREG(fst.st_mode)
            or fst.st_size > _a215_MAX_PRESET_BYTES
            or (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino)
        ):
            raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_FILE_DESCRIPTOR")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = _a215_os.read(fd, _a215_MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _a215_MAX_PRESET_BYTES:
                raise SocketEngagementStepError("socket_engagement_qc_preset: PRESET_FILE_TOO_LARGE")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except SocketEngagementStepError:
        raise
    except OSError:
        raise SocketEngagementStepError("socket_engagement_qc_preset: UNREADABLE_PRESET_FILE") from None
    finally:
        try:
            _a215_os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_UTF8") from None


def load_socket_engagement_qc_preset(
    preset_path: Optional[_a215_Union[_a215_Path, str, _a215_os.PathLike]] = None,
) -> SocketEngagementQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/socket_engagement_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_SOCKET_ENGAGEMENT_QC_PRESET
    elif type(preset_path) is str:
        if not preset_path or not preset_path.strip():
            raise SocketEngagementStepError("socket_engagement_qc_preset: EMPTY_PRESET_PATH")
        path = _a215_Path(preset_path)
    elif isinstance(preset_path, _a215_os.PathLike):
        try:
            raw_fspath = _a215_os.fspath(preset_path)
        except (TypeError, ValueError):
            raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_PRESET_PATH") from None
        if type(raw_fspath) is not str:
            raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_PRESET_PATH")
        if not raw_fspath or not raw_fspath.strip():
            raise SocketEngagementStepError("socket_engagement_qc_preset: EMPTY_PRESET_PATH")
        path = _a215_Path(raw_fspath)
    else:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_PRESET_PATH")

    text = _a215_read_regular_preset_text(path)
    try:
        raw = _a215_JSON_LOADS(
            text,
            parse_constant=_a215_reject_non_finite_constant,
            object_pairs_hook=_a215_reject_duplicate_keys,
        )
    except SocketEngagementStepError:
        raise
    except (_a215_JSON_DECODE_ERROR, RecursionError, ValueError, TypeError):
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_JSON_SYNTAX") from None

    if type(raw) is not dict:
        raise SocketEngagementStepError("socket_engagement_qc_preset: EXPECTED_JSON_OBJECT")
    if set(raw.keys()) != _a215_PRESET_TOP_KEYS:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_TOP_LEVEL_KEYS")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise SocketEngagementStepError("socket_engagement_qc_preset: UNSUPPORTED_SCHEMA_VERSION")

    preset_id = raw["preset_id"]
    if not _a215_is_valid_preset_token(preset_id):
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_PRESET_ID")
    try:
        preset_id = _a215_CLEAN_ID(preset_id, field_name="preset_id")
    except _a215_GUARD_ERR:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_PRESET_ID") from None

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _a215_ALLOWED_PRESET_SOURCES:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_PRESET_SOURCE")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise SocketEngagementStepError("socket_engagement_qc_preset: FRAME_MUST_BE_CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise SocketEngagementStepError("socket_engagement_qc_preset: UNITS_MUST_BE_MM")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise SocketEngagementStepError("socket_engagement_qc_preset: EVIDENCE_TIER_MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise SocketEngagementStepError("socket_engagement_qc_preset: REVIEW_MODE_MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise SocketEngagementStepError("socket_engagement_qc_preset: CONFIRMATION_MUST_BE_TRUE")

    disclaimer_vi = _a215_validate_preset_disclaimer(raw["disclaimer_vi"])

    assumptions = raw["assumptions"]
    if type(assumptions) is not dict or set(assumptions.keys()) != _a215_PRESET_ASSUMPTIONS_KEYS:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_ASSUMPTIONS_SECTION")

    assumed_collar_height_mm = _a215_preset_exact_float(
        assumptions["assumed_collar_height_mm"], allow_zero=True, max_value=100.0
    )
    if assumed_collar_height_mm != 0.0:
        raise SocketEngagementStepError("socket_engagement_qc_preset: ASSUMED_COLLAR_HEIGHT_MUST_BE_ZERO")
    default_probe_max_mm = _a215_preset_exact_float(
        assumptions["default_probe_max_mm"], allow_zero=False, max_value=100.0
    )
    default_n_angles = _a215_preset_exact_int(
        assumptions["default_n_angles"], min_value=8, max_value=_UI_MAX_ANGLES
    )
    default_n_depths = _a215_preset_exact_int(
        assumptions["default_n_depths"], min_value=8, max_value=_UI_MAX_DEPTHS
    )

    params = raw["parameters"]
    if type(params) is not dict or set(params.keys()) != _UI_THRESHOLD_FIELDS:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_PARAMETERS_SECTION")

    thr_apical = _a215_preset_exact_float(
        params["min_apical_engagement_mm"], allow_zero=True, max_value=100.0
    )
    thr_deg = _a215_preset_exact_float(
        params["min_circumferential_contact_deg"], allow_zero=False, max_value=360.0
    )
    thr_gap = _a215_preset_exact_float(
        params["max_ungrafted_jumping_gap_mm"], allow_zero=True, max_value=100.0
    )
    thr_plate = _a215_preset_exact_float(
        params["min_buccal_plate_mm"], allow_zero=True, max_value=100.0
    )
    thr_palatal = _a215_preset_exact_float(
        params["min_palatal_engagement_fraction"], allow_zero=True, max_value=1.0
    )

    try:
        thresholds = _a215_THR_CLS(
            min_apical_engagement_mm=thr_apical,
            min_circumferential_contact_deg=thr_deg,
            max_ungrafted_jumping_gap_mm=thr_gap,
            min_buccal_plate_mm=thr_plate,
            min_palatal_engagement_fraction=thr_palatal,
        )
    except _a215_WRAP_ERRORS:
        raise SocketEngagementStepError("socket_engagement_qc_preset: INVALID_THRESHOLDS") from None

    return SocketEngagementQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        thresholds=thresholds,
        assumed_collar_height_mm=assumed_collar_height_mm,
        default_probe_max_mm=default_probe_max_mm,
        default_n_angles=default_n_angles,
        default_n_depths=default_n_depths,
        disclaimer_vi=disclaimer_vi,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )


def _a215_coerce_float(value: object, code: str) -> float:
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    if vtype not in (int, float) and not (
        vtype.__module__.startswith("numpy") and vtype.__name__ in _a215_ALLOWED_SCALAR_TYPE_NAMES
    ):
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    try:
        fv = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}") from None
    if not _a215_ISFINITE(fv) or abs(fv) > _UI_MAX_FINITE_MAGNITUDE:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    return _a215_clean_zero(fv)


def _a215_coerce_exact_int(value: object, *, min_val: int, max_val: int, code: str) -> int:
    vtype = type(value)
    if vtype is bool or vtype.__name__ == "bool_":
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    if vtype is int:
        iv = value
    elif vtype.__module__.startswith("numpy") and vtype.__name__ in (
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32"
    ):
        iv = int(value)  # type: ignore[arg-type]
    else:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    if iv < min_val or iv > max_val:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    return iv


def _a215_coerce_vec3(value: object, code: str) -> Tuple[float, float, float]:
    if type(value) is np.ndarray:
        if (
            value.ndim != 1
            or value.shape != (3,)
            or value.dtype == np.dtype(bool)
            or value.dtype == np.dtype(np.uint64)
            or np.iscomplexobj(value)
            or value.dtype.kind not in "fiu"
        ):
            raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
        raw_items = value.tolist()
    elif type(value) in (tuple, list):
        if len(value) != 3:
            raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
        raw_items = value
    else:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    return (
        _a215_coerce_float(raw_items[0], code),
        _a215_coerce_float(raw_items[1], code),
        _a215_coerce_float(raw_items[2], code),
    )


def _a215_normalize_vec3(vec: Tuple[float, float, float], code: str) -> Tuple[float, float, float]:
    nrm = _a215_HYPOT(vec[0], vec[1], vec[2])
    if not _a215_ISFINITE(nrm) or nrm <= 1e-12:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    out = (
        _a215_clean_zero(vec[0] / nrm),
        _a215_clean_zero(vec[1] / nrm),
        _a215_clean_zero(vec[2] / nrm),
    )
    if not all(_a215_ISFINITE(c) for c in out):
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    return out


def _a215_coerce_matrix(value: object, shape: Tuple[int, int], code: str) -> np.ndarray:
    rows, cols = shape
    if type(value) is np.ndarray:
        if (
            value.shape != shape
            or value.dtype == np.dtype(bool)
            or value.dtype == np.dtype(np.uint64)
            or np.iscomplexobj(value)
            or value.dtype.kind not in "fiu"
        ):
            raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
        arr = np.asarray(value, dtype=np.float64).copy()
    elif type(value) in (tuple, list) and len(value) == rows:
        parsed_rows: List[List[float]] = []
        for r in value:
            if type(r) not in (tuple, list) or len(r) != cols:
                raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
            parsed_rows.append([_a215_coerce_float(c, code) for c in r])
        arr = np.asarray(parsed_rows, dtype=np.float64)
    else:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    if arr.shape != shape or not bool(np.all(np.isfinite(arr))) or float(np.max(np.abs(arr))) > _UI_MAX_FINITE_MAGNITUDE:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    return arr


def _a215_validate_grid_components(
    grid_origin_lps: Any,
    grid_spacing_mm: Any,
    grid_direction_3x3: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin_t = _a215_coerce_vec3(grid_origin_lps, "INVALID_GRID_ORIGIN")
    spacing_t = _a215_coerce_vec3(grid_spacing_mm, "INVALID_GRID_SPACING")
    if min(spacing_t) <= 1e-6 or max(spacing_t) > 50.0:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_GRID_SPACING")
    direction = _a215_coerce_matrix(grid_direction_3x3, (3, 3), "INVALID_GRID_DIRECTION")
    origin = np.asarray(origin_t, dtype=np.float64)
    spacing = np.asarray(spacing_t, dtype=np.float64)
    rigid_4x4 = np.eye(4, dtype=np.float64)
    rigid_4x4[:3, :3] = direction
    rigid_4x4[:3, 3] = origin
    try:
        _a215_ASSERT_RIGID(rigid_4x4, tol=1e-4, name="grid_direction_3x3")
    except _a215_FRAME_ERROR:
        det = float(np.linalg.det(direction))
        if _a215_ISFINITE(det) and det < 0.0:
            raise SocketEngagementStepError("socket_engagement_qc: LEFT_HANDED_GRID_DIRECTION_REJECTED") from None
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_GRID_DIRECTION") from None
    return origin, spacing, direction


def _a215_resolve_grid_geometry(
    *,
    volume_affine_lps: Optional[Any],
    grid_origin_lps: Optional[Sequence[float]],
    grid_spacing_mm: Optional[Sequence[float]],
    grid_direction_3x3: Optional[Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    has_affine = volume_affine_lps is not None
    explicit_count = sum(x is not None for x in (grid_origin_lps, grid_spacing_mm, grid_direction_3x3))
    if has_affine and explicit_count > 0:
        raise SocketEngagementStepError("socket_engagement_qc: AMBIGUOUS_GRID_GEOMETRY")
    if not has_affine and explicit_count != 3:
        raise SocketEngagementStepError("socket_engagement_qc: MISSING_GRID_GEOMETRY")

    if not has_affine:
        return _a215_validate_grid_components(grid_origin_lps, grid_spacing_mm, grid_direction_3x3)

    aff = _a215_coerce_matrix(volume_affine_lps, (4, 4), "INVALID_VOLUME_AFFINE")
    if not bool(np.array_equal(aff[3], [0.0, 0.0, 0.0, 1.0])):
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_VOLUME_AFFINE")
    lin = aff[:3, :3]
    spacing = np.linalg.norm(lin, axis=0)
    if (
        not bool(np.all(np.isfinite(spacing)))
        or float(np.min(spacing)) <= 1e-6
        or float(np.max(spacing)) > 50.0
    ):
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_VOLUME_AFFINE_SPACING")
    direction = lin / spacing
    origin = aff[:3, 3].copy()
    if not bool(np.all(np.isfinite(direction))) or not bool(np.all(np.isfinite(origin))):
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_VOLUME_AFFINE")

    rigid_4x4 = np.eye(4, dtype=np.float64)
    rigid_4x4[:3, :3] = direction
    rigid_4x4[:3, 3] = origin
    try:
        _a215_ASSERT_RIGID(rigid_4x4, tol=1e-4, name="volume_affine_lps")
    except _a215_FRAME_ERROR:
        det = float(np.linalg.det(direction))
        if _a215_ISFINITE(det) and det < 0.0:
            raise SocketEngagementStepError("socket_engagement_qc: LEFT_HANDED_AFFINE_REJECTED") from None
        raise SocketEngagementStepError("socket_engagement_qc: NON_RIGID_VOLUME_AFFINE") from None
    return origin, spacing, direction


def _a215_validate_mask_header(mask: Any, code: str) -> np.ndarray:
    if type(mask) is not np.ndarray:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    if mask.ndim != 3 or any(dim < 2 for dim in mask.shape):
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    if mask.dtype != np.dtype(bool):
        if mask.dtype == np.dtype(np.uint64) or np.iscomplexobj(mask) or mask.dtype.kind not in "iu":
            raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    return mask


def _a215_slice_to_bool_mask(raw_slice: np.ndarray, code: str) -> np.ndarray:
    if raw_slice.dtype == np.dtype(bool):
        return np.ascontiguousarray(raw_slice, dtype=bool)
    if int(raw_slice.min()) < 0 or int(raw_slice.max()) > 1:
        raise SocketEngagementStepError(f"socket_engagement_qc: {code}")
    return np.ascontiguousarray(raw_slice != 0, dtype=bool)


def crop_socket_mask_roi_zyx(
    bone_mask_zyx: Any,
    socket_void_mask_zyx: Optional[Any],
    *,
    grid_origin_lps: Sequence[float],
    grid_spacing_mm: Sequence[float],
    grid_direction_3x3: Any,
    platform_lps: Sequence[float],
    axis_platform_to_apex_lps: Sequence[float],
    implant_length_mm: float,
    max_implant_radius_mm: float,
    probe_max_mm: float,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Crop a minimal SE(3)-consistent voxel ROI around the implant segment (platform -> apex).

    Supports full clinical CBCT masks exceeding upstream 64M-voxel limits (e.g., 136M voxels)
    without allocating a full-volume void mask. Never expands an empty ROI slab back to the full
    volume; raises static ``NO_BONE_IN_IMPLANT_ROI`` if no bone voxel lies inside the implant ROI.
    """
    bone_arr = _a215_validate_mask_header(bone_mask_zyx, "INVALID_BONE_MASK")
    void_arr: Optional[np.ndarray] = None
    if socket_void_mask_zyx is not None:
        void_arr = _a215_validate_mask_header(socket_void_mask_zyx, "INVALID_SOCKET_VOID_MASK")
        if void_arr.shape != bone_arr.shape:
            raise SocketEngagementStepError("socket_engagement_qc: MASK_SHAPE_MISMATCH")

    origin, spacing, direction = _a215_validate_grid_components(
        grid_origin_lps, grid_spacing_mm, grid_direction_3x3
    )
    plat_t = _a215_coerce_vec3(platform_lps, "INVALID_PLATFORM_LPS")
    u_axis_t = _a215_normalize_vec3(
        _a215_coerce_vec3(axis_platform_to_apex_lps, "INVALID_AXIS_LPS"),
        "INVALID_AXIS_LPS",
    )
    length_mm = _a215_coerce_float(implant_length_mm, "INVALID_IMPLANT_LENGTH")
    if length_mm <= 0.0 or length_mm > 100.0:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_IMPLANT_LENGTH")
    max_rad_mm = _a215_coerce_float(max_implant_radius_mm, "INVALID_IMPLANT_RADIUS")
    if max_rad_mm <= 0.0 or max_rad_mm > 25.0:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_IMPLANT_RADIUS")
    probe_mm = _a215_coerce_float(probe_max_mm, "INVALID_PROBE_MAX")
    if probe_mm <= 0.0 or probe_mm > 100.0:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_PROBE_MAX")

    p0 = np.asarray(plat_t, dtype=np.float64)
    u_ax = np.asarray(u_axis_t, dtype=np.float64)
    p1 = p0 + length_mm * u_ax
    if not bool(np.all(np.isfinite(p1))):
        raise SocketEngagementStepError("socket_engagement_qc: NON_FINITE_IMPLANT_SEGMENT")

    inv_sp = 1.0 / spacing
    dir_t = direction.T
    i0 = (dir_t @ (p0 - origin)) * inv_sp
    i1 = (dir_t @ (p1 - origin)) * inv_sp
    if not bool(np.all(np.isfinite(i0))) or not bool(np.all(np.isfinite(i1))):
        raise SocketEngagementStepError("socket_engagement_qc: NON_FINITE_ROI_BOUNDS")

    r_reach_mm = max_rad_mm + probe_mm + 4.0 * float(np.max(spacing))
    margin_idx = r_reach_mm * inv_sp
    lo_f = np.minimum(i0, i1) - margin_idx
    hi_f = np.maximum(i0, i1) + margin_idx

    nz, ny, nx = (int(bone_arr.shape[0]), int(bone_arr.shape[1]), int(bone_arr.shape[2]))
    x0 = int(_a215_FLOOR(float(lo_f[0]))) - 1
    y0 = int(_a215_FLOOR(float(lo_f[1]))) - 1
    z0 = int(_a215_FLOOR(float(lo_f[2]))) - 1
    x1 = int(_a215_CEIL(float(hi_f[0]))) + 2
    y1 = int(_a215_CEIL(float(hi_f[1]))) + 2
    z1 = int(_a215_CEIL(float(hi_f[2]))) + 2

    x0_c = max(0, x0)
    y0_c = max(0, y0)
    z0_c = max(0, z0)
    x1_c = min(nx, x1)
    y1_c = min(ny, y1)
    z1_c = min(nz, z1)

    if x0_c >= x1_c or y0_c >= y1_c or z0_c >= z1_c:
        raise SocketEngagementStepError("socket_engagement_qc: NO_BONE_IN_IMPLANT_ROI")

    if x1_c - x0_c == 1:
        if x1_c < nx:
            x1_c += 1
        else:
            x0_c -= 1
    if y1_c - y0_c == 1:
        if y1_c < ny:
            y1_c += 1
        else:
            y0_c -= 1
    if z1_c - z0_c == 1:
        if z1_c < nz:
            z1_c += 1
        else:
            z0_c -= 1

    roi_voxels = (z1_c - z0_c) * (y1_c - y0_c) * (x1_c - x0_c)
    if roi_voxels > _a215_MAX_ROI_VOXELS:
        raise SocketEngagementStepError("socket_engagement_qc: ROI_EXCEEDS_MAX_VOXELS")

    sub_bone = _a215_slice_to_bool_mask(bone_arr[z0_c:z1_c, y0_c:y1_c, x0_c:x1_c], "INVALID_BONE_MASK")
    if not bool(np.any(sub_bone)):
        raise SocketEngagementStepError("socket_engagement_qc: NO_BONE_IN_IMPLANT_ROI")

    if void_arr is None:
        sub_void = np.zeros(sub_bone.shape, dtype=bool)
    else:
        sub_void = _a215_slice_to_bool_mask(void_arr[z0_c:z1_c, y0_c:y1_c, x0_c:x1_c], "INVALID_SOCKET_VOID_MASK")

    offset_mm = np.array(
        [
            float(x0_c) * float(spacing[0]),
            float(y0_c) * float(spacing[1]),
            float(z0_c) * float(spacing[2]),
        ],
        dtype=np.float64,
    )
    sub_origin_arr = origin + direction @ offset_mm
    if not bool(np.all(np.isfinite(sub_origin_arr))):
        raise SocketEngagementStepError("socket_engagement_qc: NON_FINITE_ROI_ORIGIN")
    sub_origin: Tuple[float, float, float] = (
        _a215_clean_zero(float(sub_origin_arr[0])),
        _a215_clean_zero(float(sub_origin_arr[1])),
        _a215_clean_zero(float(sub_origin_arr[2])),
    )
    return sub_bone, sub_void, sub_origin


def _a215_default_buccal_dir_lps(fdi: int) -> Tuple[float, float, float]:
    """Approximate buccal/labial unit vector in CBCT_LPS from adult FDI quadrant."""
    tooth_num = fdi % 10
    if tooth_num in (1, 2, 3):
        return (0.0, -1.0, 0.0)
    quadrant = fdi // 10
    if quadrant in (1, 4):
        return (-1.0, 0.0, 0.0)
    return (1.0, 0.0, 0.0)


def _a215_dedup_reasons(
    upstream_reasons: Tuple[str, ...],
    adapter_reasons: Tuple[str, ...],
) -> Tuple[str, ...]:
    out: List[str] = []
    for r in upstream_reasons:
        if r not in out:
            out.append(r)
    for r in adapter_reasons:
        if r not in out:
            out.append(r)
    return tuple(out)


def evaluate_chairside_socket_engagement_qc(
    pose: Any,
    bone_mask_zyx: Any,
    *,
    socket_void_mask_zyx: Optional[Any] = None,
    volume_affine_lps: Optional[Any] = None,
    grid_origin_lps: Optional[Sequence[float]] = None,
    grid_spacing_mm: Optional[Sequence[float]] = None,
    grid_direction_3x3: Optional[Any] = None,
    site_fdi: Optional[int] = None,
    site_id: Optional[str] = None,
    buccal_dir_lps: Optional[Sequence[float]] = None,
    collar_diameter_mm: Optional[float] = None,
    collar_height_mm: Optional[float] = None,
    bone_geometry_certified: bool = False,
    probe_max_mm: Optional[float] = None,
    n_angles: Optional[int] = None,
    n_depths: Optional[int] = None,
    preset_path: Optional[_a215_Union[_a215_Path, str, _a215_os.PathLike]] = None,
    case_tag: str = "step4_socket_qc",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Chairside adapter for V2-111 immediate extraction socket engagement QC (CBCT_LPS, mm).

    - Enforces strict V2-138 read-only ``ReviewGraph`` validation before evaluation.
    - Preserves ``EditPose.axis_lps`` direction (``platform -> apex``, NEVER negated).
    - Crops clinical CBCT masks via :func:`crop_socket_mask_roi_zyx` so 136M-voxel volumes
      execute within upstream 64M-voxel limits without full-volume void allocation.
    - Enforces Rule 5 fail-closed downgrade: uncertified bone, unsegmented extraction socket
      void, assumed buccal direction, or unconfirmed collar geometry NEVER reach ``PASS``
      (while upstream ``FAIL`` is always preserved with explicit assumption disclosure).
    """
    if review_graph is not None:
        _a215_validate_review_graph(review_graph)

    preset = load_socket_engagement_qc_preset(preset_path)

    try:
        clean_tag = _ui_validate_label(case_tag, "case_tag")
    except _a215_WRAP_ERRORS:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_CASE_TAG") from None

    if type(bone_geometry_certified) is not bool:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_FLAG_TYPE")

    if pose is None:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_POSE")
    try:
        raw_platform = pose.platform_lps
        raw_axis = pose.axis_lps
        raw_diameter = pose.diameter_mm
        raw_length = pose.length_mm
    except _a215_WRAP_ERRORS:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_POSE") from None

    platform_t = _a215_coerce_vec3(raw_platform, "INVALID_PLATFORM_LPS")
    # SocketImplantSpec.axis_lps points platform -> apex (same convention as EditPose.axis_lps).
    u_axis_t = _a215_normalize_vec3(_a215_coerce_vec3(raw_axis, "INVALID_AXIS_LPS"), "INVALID_AXIS_LPS")
    diameter_mm = _a215_coerce_float(raw_diameter, "INVALID_IMPLANT_DIAMETER")
    if diameter_mm <= 0.0 or diameter_mm > 50.0:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_IMPLANT_DIAMETER")
    length_mm = _a215_coerce_float(raw_length, "INVALID_IMPLANT_LENGTH")
    if length_mm <= 0.0 or length_mm > 100.0:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_IMPLANT_LENGTH")

    if site_fdi is not None and site_id is not None:
        raise SocketEngagementStepError("socket_engagement_qc: AMBIGUOUS_SITE_ID")
    if site_fdi is not None:
        if type(site_fdi) is not int or site_fdi not in _a215_PERMANENT_FDI:
            raise SocketEngagementStepError("socket_engagement_qc: INVALID_SITE_FDI")
        resolved_fdi: Optional[int] = site_fdi
        resolved_site_id = f"FDI-{site_fdi}"
    elif site_id is not None:
        try:
            resolved_site_id = _ui_validate_label(site_id, "site_id")
        except _a215_WRAP_ERRORS:
            raise SocketEngagementStepError("socket_engagement_qc: INVALID_SITE_ID") from None
        resolved_fdi = None
    else:
        resolved_fdi = None
        resolved_site_id = "SITE-UNCONFIRMED"

    if buccal_dir_lps is not None:
        buccal_direction_assumed = False
        u_buccal_t = _a215_normalize_vec3(
            _a215_coerce_vec3(buccal_dir_lps, "INVALID_BUCCAL_DIRECTION"),
            "INVALID_BUCCAL_DIRECTION",
        )
    else:
        if resolved_fdi is None:
            raise SocketEngagementStepError("socket_engagement_qc: MISSING_BUCCAL_DIRECTION")
        buccal_direction_assumed = True
        u_buccal_t = _a215_default_buccal_dir_lps(resolved_fdi)

    dot_ba = (
        u_buccal_t[0] * u_axis_t[0]
        + u_buccal_t[1] * u_axis_t[1]
        + u_buccal_t[2] * u_axis_t[2]
    )
    orth_x = u_buccal_t[0] - dot_ba * u_axis_t[0]
    orth_y = u_buccal_t[1] - dot_ba * u_axis_t[1]
    orth_z = u_buccal_t[2] - dot_ba * u_axis_t[2]
    orth_nrm = _a215_HYPOT(orth_x, orth_y, orth_z)
    if not _a215_ISFINITE(orth_nrm) or orth_nrm <= 1e-6:
        raise SocketEngagementStepError("socket_engagement_qc: COLLINEAR_BUCCAL_DIRECTION")

    if collar_height_mm is None:
        if collar_diameter_mm is not None:
            raise SocketEngagementStepError("socket_engagement_qc: INCOMPLETE_COLLAR_SPEC")
        collar_geometry_assumed = True
        eff_collar_height_mm = preset.assumed_collar_height_mm
        eff_collar_diameter_mm: Optional[float] = None
    else:
        eff_collar_height_mm = _a215_coerce_float(collar_height_mm, "INVALID_COLLAR_SPEC")
        if eff_collar_height_mm < 0.0 or eff_collar_height_mm > length_mm:
            raise SocketEngagementStepError("socket_engagement_qc: INVALID_COLLAR_SPEC")
        if eff_collar_height_mm == 0.0:
            if collar_diameter_mm is not None:
                cd_val = _a215_coerce_float(collar_diameter_mm, "INVALID_COLLAR_SPEC")
                if cd_val <= 0.0 or cd_val > 50.0:
                    raise SocketEngagementStepError("socket_engagement_qc: INVALID_COLLAR_SPEC")
                if abs(cd_val - diameter_mm) > 1e-9:
                    raise SocketEngagementStepError("socket_engagement_qc: INCOMPLETE_COLLAR_SPEC")
                eff_collar_diameter_mm = cd_val
            else:
                eff_collar_diameter_mm = None
            collar_geometry_assumed = False
        else:
            if collar_diameter_mm is None:
                raise SocketEngagementStepError("socket_engagement_qc: INCOMPLETE_COLLAR_SPEC")
            cd_val = _a215_coerce_float(collar_diameter_mm, "INVALID_COLLAR_SPEC")
            if cd_val <= 0.0 or cd_val > 50.0:
                raise SocketEngagementStepError("socket_engagement_qc: INVALID_COLLAR_SPEC")
            eff_collar_diameter_mm = cd_val
            collar_geometry_assumed = False

    if probe_max_mm is None:
        eff_probe_max_mm = preset.default_probe_max_mm
    else:
        eff_probe_max_mm = _a215_coerce_float(probe_max_mm, "INVALID_PROBE_MAX")
        if eff_probe_max_mm <= 0.0 or eff_probe_max_mm > 100.0:
            raise SocketEngagementStepError("socket_engagement_qc: INVALID_PROBE_MAX")

    if n_angles is None:
        eff_n_angles = preset.default_n_angles
    else:
        eff_n_angles = _a215_coerce_exact_int(
            n_angles, min_val=8, max_val=_UI_MAX_ANGLES, code="INVALID_N_ANGLES"
        )

    if n_depths is None:
        eff_n_depths = preset.default_n_depths
    else:
        eff_n_depths = _a215_coerce_exact_int(
            n_depths, min_val=8, max_val=_UI_MAX_DEPTHS, code="INVALID_N_DEPTHS"
        )

    origin, spacing, direction = _a215_resolve_grid_geometry(
        volume_affine_lps=volume_affine_lps,
        grid_origin_lps=grid_origin_lps,
        grid_spacing_mm=grid_spacing_mm,
        grid_direction_3x3=grid_direction_3x3,
    )

    socket_void_segmented = socket_void_mask_zyx is not None
    max_implant_radius_mm = max(
        0.5 * diameter_mm,
        0.5 * (eff_collar_diameter_mm if eff_collar_diameter_mm is not None else diameter_mm),
    )

    try:
        sub_bone, sub_void, sub_origin = crop_socket_mask_roi_zyx(
            bone_mask_zyx,
            socket_void_mask_zyx,
            grid_origin_lps=tuple(float(x) for x in origin.tolist()),
            grid_spacing_mm=tuple(float(x) for x in spacing.tolist()),
            grid_direction_3x3=direction,
            platform_lps=platform_t,
            axis_platform_to_apex_lps=u_axis_t,
            implant_length_mm=length_mm,
            max_implant_radius_mm=max_implant_radius_mm,
            probe_max_mm=eff_probe_max_mm,
        )
    except SocketEngagementStepError:
        raise
    except _a215_WRAP_ERRORS:
        raise SocketEngagementStepError("socket_engagement_qc: ROI_CROP_FAILED") from None

    try:
        spec = _a215_SPEC_CLS(
            site_id=resolved_site_id,
            platform_lps=platform_t,
            axis_lps=u_axis_t,
            buccal_dir_lps=u_buccal_t,
            implant_diameter_mm=diameter_mm,
            implant_length_mm=length_mm,
            collar_diameter_mm=eff_collar_diameter_mm,
            collar_height_mm=eff_collar_height_mm,
        )
    except _a215_WRAP_ERRORS:
        raise SocketEngagementStepError("socket_engagement_qc: INVALID_IMPLANT_SPEC") from None

    try:
        qc = _a215_EVAL_QC(
            sub_bone,
            sub_void,
            sub_origin,
            tuple(float(x) for x in spacing.tolist()),
            direction,
            spec,
            thresholds=preset.thresholds,
            bone_geometry_certified=bone_geometry_certified,
            n_angles=eff_n_angles,
            n_depths=eff_n_depths,
            probe_max_mm=eff_probe_max_mm,
        )
    except _a215_WRAP_ERRORS:
        raise SocketEngagementStepError("socket_engagement_qc: EVALUATION_FAILED") from None

    try:
        diag = _a215_DIAG(qc, case_tag=clean_tag, review_graph=review_graph)
    except _a215_WRAP_ERRORS:
        raise SocketEngagementStepError("socket_engagement_qc: DIAGNOSTICS_FAILED") from None

    upstream_status = diag["overall_status"]
    upstream_reasons = tuple(diag["failure_reasons"])

    adapter_reasons_list: List[str] = []
    if not socket_void_segmented:
        adapter_reasons_list.append("SOCKET_VOID_MASK_UNSEGMENTED")
    if buccal_direction_assumed:
        adapter_reasons_list.append("BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES")
    if collar_geometry_assumed:
        adapter_reasons_list.append("IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED")
    adapter_reasons: Tuple[str, ...] = tuple(adapter_reasons_list)

    if upstream_status == "FAIL":
        effective_status = "FAIL"
    elif upstream_status == "UNKNOWN" or len(adapter_reasons) > 0:
        effective_status = "UNKNOWN"
    else:
        effective_status = "PASS"
    effective_passed = effective_status == "PASS"
    failure_reasons = _a215_dedup_reasons(upstream_reasons, adapter_reasons)

    buccal_plate_assumed = buccal_direction_assumed
    buccal_jumping_gap_assumed = (not socket_void_segmented) or buccal_direction_assumed
    palatal_engagement_assumed = buccal_direction_assumed

    return {
        "qc": qc,
        "diagnostics": diag,
        "status": effective_status,
        "effective_status": effective_status,
        "upstream_status": upstream_status,
        "passed": effective_passed,
        "failure_reasons": failure_reasons,
        "upstream_reasons": upstream_reasons,
        "adapter_reasons": adapter_reasons,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "site_id": resolved_site_id,
        "site_fdi": resolved_fdi,
        "caller_attested_bone_geometry_certified": bone_geometry_certified,
        "socket_void_segmented": socket_void_segmented,
        "buccal_direction_assumed": buccal_direction_assumed,
        "collar_geometry_assumed": collar_geometry_assumed,
        "buccal_plate_assumed": buccal_plate_assumed,
        "buccal_jumping_gap_assumed": buccal_jumping_gap_assumed,
        "palatal_engagement_assumed": palatal_engagement_assumed,
        "thresholds_evaluated": bone_geometry_certified,
        "roi_shape_zyx": tuple(int(dim) for dim in sub_bone.shape),
        "roi_origin_lps": sub_origin,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _a215_recompute_upstream_verdict(
    site: Dict[str, Any],
    certified: bool,
) -> Optional[Tuple[str, Tuple[str, ...], float, float, float, float, bool]]:
    thr = site.get("thresholds")
    if type(thr) is not dict or set(thr.keys()) != _UI_THRESHOLD_FIELDS:
        return None
    for key in _UI_THRESHOLD_FIELDS:
        v = thr.get(key)
        if type(v) is not float or not _a215_ISFINITE(v):
            return None
    min_ap = thr["min_apical_engagement_mm"]
    min_deg = thr["min_circumferential_contact_deg"]
    max_gap = thr["max_ungrafted_jumping_gap_mm"]
    min_pl = thr["min_buccal_plate_mm"]
    min_pal = thr["min_palatal_engagement_fraction"]
    if min_ap < 0.0 or not (0.0 < min_deg <= 360.0) or max_gap < 0.0 or min_pl < 0.0 or not (0.0 <= min_pal <= 1.0):
        return None

    length = site.get("implant_length_mm")
    probe_max = site.get("probe_max_mm")
    apical = site.get("apical_engagement_mm")
    gap = site.get("buccal_jumping_gap_mm")
    plate = site.get("min_buccal_plate_mm")
    palatal = site.get("palatal_engagement_fraction")
    apex_fen = site.get("apex_fenestration_detected")
    graft_rec = site.get("graft_recommended_for_jumping_gap")
    site_cert = site.get("bone_geometry_certified")

    for val in (length, probe_max, apical, gap, plate, palatal):
        if type(val) is not float or not _a215_ISFINITE(val):
            return None
    if (
        type(apex_fen) is not bool
        or type(graft_rec) is not bool
        or type(site_cert) is not bool
        or site_cert is not certified
    ):
        return None
    if length <= 0.0 or probe_max <= 0.0:
        return None
    if (
        not (0.0 <= apical <= length + 1e-9)
        or not (0.0 <= gap <= probe_max + 1e-9)
        or not (0.0 <= plate <= probe_max + 1e-9)
        or gap + plate > probe_max + 1e-9
        or not (0.0 <= palatal <= 1.0 + 1e-9)
    ):
        return None
    expected_graft = gap > max_gap + _UI_BOUNDARY_EPS
    if graft_rec is not expected_graft:
        return None

    if not certified:
        return "UNKNOWN", ("BONE_GEOMETRY_UNCERTIFIED",), apical, gap, plate, palatal, apex_fen

    reasons: List[str] = []
    if apical < min_ap - _UI_BOUNDARY_EPS:
        reasons.append("APICAL_ENGAGEMENT_INSUFFICIENT")
    if plate < min_pl - _UI_BOUNDARY_EPS:
        reasons.append("BUCCAL_PLATE_THIN_OR_DEHISCENCE")
    if palatal < min_pal - _UI_BOUNDARY_EPS:
        reasons.append("PALATAL_ENGAGEMENT_INSUFFICIENT")
    if apex_fen:
        reasons.append("APEX_FENESTRATION_DETECTED")
    if gap > max_gap + _UI_BOUNDARY_EPS:
        reasons.append("JUMPING_GAP_REQUIRES_GRAFT")
    if reasons:
        return "FAIL", tuple(reasons), apical, gap, plate, palatal, apex_fen
    return "PASS", (), apical, gap, plate, palatal, apex_fen


def format_socket_engagement_qc_status(
    bundle: Optional[_a215_Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format verified plain-text Vietnamese chairside status for immediate socket engagement QC.

    - Tamper-verifies ``diagnostics``, ``qc``, metrics, thresholds, attestation flags,
      ``*_assumed`` flags, and Rule-5 downgrade consistency.
    - Renders assumed buccal/jumping-gap/palatal metrics as ``chưa đo`` / ``giả định`` instead
      of presenting assumed-direction numbers as measured clinical values.
    - Explicitly states when uncertified bone metrics were not compared against thresholds.
    - Preserves verified ``FAIL`` via static ``_a215_FAIL_QC_STATUS`` if display F06 checks fail.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, _a215_Mapping):
        return _a215_UNKNOWN_QC_STATUS

    diag = bundle.get("diagnostics")
    qc_obj = bundle.get("qc")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    bundle_status = bundle.get("status")
    bundle_eff_status = bundle.get("effective_status")
    bundle_up_status = bundle.get("upstream_status")
    bundle_passed = bundle.get("passed")
    bundle_reasons = bundle.get("failure_reasons")
    bundle_up_reasons = bundle.get("upstream_reasons")
    bundle_adapter_reasons = bundle.get("adapter_reasons")
    certified = bundle.get("caller_attested_bone_geometry_certified")
    void_seg = bundle.get("socket_void_segmented")
    buccal_assumed = bundle.get("buccal_direction_assumed")
    collar_assumed = bundle.get("collar_geometry_assumed")
    plate_assumed = bundle.get("buccal_plate_assumed")
    gap_assumed = bundle.get("buccal_jumping_gap_assumed")
    palatal_assumed = bundle.get("palatal_engagement_assumed")
    thr_eval = bundle.get("thresholds_evaluated")

    if (
        type(diag) is not dict
        or type(qc_obj) is not _a215_QC_CLS
        or type(preset_source) is not str
        or preset_source not in _a215_ALLOWED_PRESET_SOURCES
        or type(bundle_status) is not str
        or type(bundle_eff_status) is not str
        or type(bundle_up_status) is not str
        or type(bundle_passed) is not bool
        or not isinstance(bundle_reasons, (list, tuple))
        or not isinstance(bundle_up_reasons, (list, tuple))
        or not isinstance(bundle_adapter_reasons, (list, tuple))
        or type(certified) is not bool
        or type(void_seg) is not bool
        or type(buccal_assumed) is not bool
        or type(collar_assumed) is not bool
        or type(plate_assumed) is not bool
        or type(gap_assumed) is not bool
        or type(palatal_assumed) is not bool
        or type(thr_eval) is not bool
    ):
        return _a215_UNKNOWN_QC_STATUS

    if (
        bundle.get("evidence_tier") != "ESTIMATED"
        or bundle.get("review_mode") != "draft_ai"
        or bundle.get("requires_doctor_confirmation") is not True
        or diag.get("evidence_tier") != "ESTIMATED"
        or diag.get("review_mode") != "draft_ai"
        or diag.get("requires_doctor_confirmation") is not True
    ):
        return _a215_UNKNOWN_QC_STATUS

    if (
        plate_assumed is not buccal_assumed
        or gap_assumed is not ((not void_seg) or buccal_assumed)
        or palatal_assumed is not buccal_assumed
        or thr_eval is not certified
    ):
        return _a215_UNKNOWN_QC_STATUS

    try:
        _a215_validate_preset_disclaimer(disclaimer_vi)
    except SocketEngagementStepError:
        return _a215_UNKNOWN_QC_STATUS

    sites = diag.get("sites")
    if type(sites) is not list or len(sites) != 1 or type(sites[0]) is not dict:
        return _a215_UNKNOWN_QC_STATUS
    site = sites[0]

    recomputed = _a215_recompute_upstream_verdict(site, certified)
    if recomputed is None:
        return _a215_UNKNOWN_QC_STATUS
    exp_up_status, exp_up_reasons, apical, gap, plate, palatal, apex_fen = recomputed

    diag_status = diag.get("overall_status")
    diag_reasons = diag.get("failure_reasons")
    if (
        type(diag_status) is not str
        or diag_status != exp_up_status
        or not isinstance(diag_reasons, (list, tuple))
        or tuple(diag_reasons) != exp_up_reasons
        or any(type(r) is not str or r not in _UI_FAILURE_REASON_SET for r in diag_reasons)
    ):
        return _a215_UNKNOWN_QC_STATUS

    # Cross-verify qc object matches diagnostics (defeats swapped/tampered qc in bundle).
    try:
        qc_dict = _ui_check_dict(qc_obj, _a215_QC_CLS, _UI_QC_FIELDS, "qc")
    except SocketEngagementStepError:
        return _a215_UNKNOWN_QC_STATUS
    if (
        qc_dict["status"] != exp_up_status
        or qc_dict["failure_reasons"] != exp_up_reasons
        or qc_dict["bone_geometry_certified"] is not certified
        or qc_dict["apical_engagement_mm"] != apical
        or qc_dict["buccal_jumping_gap_mm"] != gap
        or qc_dict["min_buccal_plate_mm"] != plate
        or qc_dict["palatal_engagement_fraction"] != palatal
        or qc_dict["apex_fenestration_detected"] is not apex_fen
    ):
        return _a215_UNKNOWN_QC_STATUS

    exp_adapter_list: List[str] = []
    if not void_seg:
        exp_adapter_list.append("SOCKET_VOID_MASK_UNSEGMENTED")
    if buccal_assumed:
        exp_adapter_list.append("BUCCAL_DIRECTION_ASSUMED_FROM_CBCT_AXES")
    if collar_assumed:
        exp_adapter_list.append("IMPLANT_COLLAR_GEOMETRY_UNCONFIRMED")
    exp_adapter_reasons = tuple(exp_adapter_list)

    if exp_up_status == "FAIL":
        exp_status = "FAIL"
    elif exp_up_status == "UNKNOWN" or len(exp_adapter_reasons) > 0:
        exp_status = "UNKNOWN"
    else:
        exp_status = "PASS"
    exp_passed = exp_status == "PASS"
    exp_failure_reasons = _a215_dedup_reasons(exp_up_reasons, exp_adapter_reasons)

    if (
        bundle_status != exp_status
        or bundle_eff_status != exp_status
        or bundle_up_status != exp_up_status
        or bundle_passed is not exp_passed
        or tuple(bundle_up_reasons) != exp_up_reasons
        or tuple(bundle_adapter_reasons) != exp_adapter_reasons
        or tuple(bundle_reasons) != exp_failure_reasons
    ):
        return _a215_UNKNOWN_QC_STATUS

    for r in exp_failure_reasons:
        if r not in _a215_REASON_DISPLAY:
            return _a215_FAIL_QC_STATUS if exp_status == "FAIL" else _a215_UNKNOWN_QC_STATUS

    display_reasons = tuple(_a215_REASON_DISPLAY[r] for r in exp_failure_reasons)
    display_adapter_reasons = tuple(_a215_REASON_DISPLAY[r] for r in exp_adapter_reasons)

    if exp_status == "UNKNOWN" and display_reasons:
        status_badge = f"UNKNOWN ({display_reasons[0]})"
    else:
        status_badge = exp_status

    line1 = (
        f"{status_badge} · QC độ bám xương đặt implant tức thì · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận"
    )

    plate_phrase = (
        "Bản xương ngoài: chưa đo (hướng mặt ngoài giả định)"
        if plate_assumed
        else f"Bản xương ngoài tối thiểu: {plate:.2f} mm"
    )
    gap_phrase = (
        "Khoảng hở nhảy mặt ngoài: chưa đo (giả định)"
        if gap_assumed
        else f"Khoảng hở nhảy mặt ngoài: {gap:.2f} mm"
    )
    palatal_phrase = (
        "Bám khẩu cái: chưa đo (hướng mặt ngoài giả định)"
        if palatal_assumed
        else f"Bám khẩu cái: tỷ lệ {palatal:.2f}"
    )
    fen_phrase = "Xuyên chóp: CÓ" if apex_fen else "Xuyên chóp: không"
    reasons_suffix = f" · Lý do: {', '.join(display_reasons)}" if display_reasons else ""
    line2 = (
        f"Độ bám chóp: {apical:.2f} mm · {plate_phrase} · {gap_phrase} · "
        f"{palatal_phrase} · {fen_phrase}{reasons_suffix}"
    )

    notes: List[str] = []
    if not certified:
        notes.append(
            "Mặt nạ xương chưa được chứng nhận nên các số đo chưa được so sánh với ngưỡng (không ngầm định PASS hoặc FAIL)"
        )
    if exp_status == "FAIL" and display_adapter_reasons:
        notes.append(
            f"FAIL tính trên giá trị giả định ({', '.join(display_adapter_reasons)}): "
            f"{', '.join(_a215_REASON_DISPLAY[r] for r in exp_up_reasons)}"
        )
    assumptions_vi: List[str] = []
    if not void_seg:
        assumptions_vi.append("chưa phân vùng riêng hốc nhổ răng")
    if buccal_assumed:
        assumptions_vi.append("hướng mặt ngoài giả định theo trục CBCT")
    if collar_assumed:
        assumptions_vi.append("cổ trụ giả định thẳng 0.0 mm")
    if assumptions_vi:
        notes.append("Giả định: " + ", ".join(assumptions_vi))
    else:
        notes.append("Đầu vào hình học do người dùng cung cấp đầy đủ")
    line3 = "; ".join(notes) + " — cần bác sĩ xác nhận."

    lines = (line1, line2, line3)
    for line in lines:
        if "/" in line or "\\" in line or "\u00b5" in line or "\u03bc" in line:
            return _a215_FAIL_QC_STATUS if exp_status == "FAIL" else _a215_UNKNOWN_QC_STATUS
        try:
            _a215_CLEAN_ID(
                line,
                field_name="status_line",
                ascii_only=False,
                max_len=_a215_MAX_DISCLAIMER_CHARS,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except _a215_GUARD_ERR:
            return _a215_FAIL_QC_STATUS if exp_status == "FAIL" else _a215_UNKNOWN_QC_STATUS

    return "\n".join(lines)
