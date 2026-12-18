"""V2-111 (BSP-M5-03 / BSP-M5-04): Immediate Extraction Socket Engagement, Jumping Gap & Labial Plate QC.

RESEARCH ONLY — KHÔNG DÙNG ĐIỀU TRỊ.
Đánh giá hình học đặt implant tức thì sau nhổ răng (immediate placement) trên mặt nạ xương và
hốc nhổ răng trong hệ tọa độ ``CBCT_LPS`` (mm), hoàn toàn bất biến ``SE(3) 1000 mm`` và tuân thủ
tuyệt đối F06 (chỉ dựa trên mặt nạ hình học đã chứng nhận, tuyệt đối KHÔNG dùng HU/mật độ xương
định lượng trên CBCT chưa hiệu chuẩn, 0 ngưỡng lâm sàng mặc định).

Thuật toán hình học liên tục (không có điểm mù giữa voxel):
- Xương bản địa ``native_bone = bone_mask & (~socket_void_mask)``.
- Truy vết tia biên ô voxel chính xác (Amanatides–Woo 3D DDA trên ô ``[i-0.5, i+0.5)``):
  * Dọc trục implant tại ``n_angles`` phương vị: tổng hợp chính xác độ dài tiếp xúc xương bản địa
    vùng chóp (``apical_engagement_mm``, 0 lỗi lượng tử hóa theo trục) và tỉ lệ diện tích tiếp xúc
    mặt khẩu cái/lưỡi (``palatal_engagement_fraction`` trong cung ``±45°`` quanh ``-buccal_dir``).
  * Tia hướng tâm mặt ngoài/môi tại các lát trục dày đặc: đo chính xác khoảng hở nhảy mặt ngoài
    (``buccal_jumping_gap_mm``, cung ``±30°`` quanh ``+buccal_dir``) xuyên hốc nhổ tới vách xương ngoài
    và bề dày tối thiểu bản xương ngoài (``min_buccal_plate_mm``, trọn nửa mặt ngoài ``±90°`` — Wave20 SE-1).
  * Kiểm tra xuyên vỏ chóp (``apex_fenestration_detected``) trên đĩa chóp implant.
- Fail-closed F06/chứng nhận: khi ``bone_geometry_certified=False``, luôn trả ``status="UNKNOWN"``,
  ``failure_reasons=("BONE_GEOMETRY_UNCERTIFIED",)`` — không bao giờ tạo ``PASS`` trên mặt nạ chưa duyệt.
"""
from __future__ import annotations

from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

import numpy as np

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.phi_f06_guard import (
    DICOM_GEOMETRY_ALLOWLIST_KEYS as _GUARD_DICOM_GEOM_KEYS,
    PhiF06GuardError as _PhiF06GuardError,
    has_dicom_numeric_tag as _guard_has_dicom_numeric_tag,
    validate_clean_identifier as _guard_validate_clean_identifier,
    validate_closed_failure_reasons as _guard_validate_closed_failure_reasons,
    validate_strict_dataclass_dict as _guard_validate_strict_dataclass_dict,
)

# Module-load-bound canonical guard references (immune to post-import monkeypatching).
_GUARD_CLEAN_ID = _guard_validate_clean_identifier
_GUARD_DICOM_NUM_TAG = _guard_has_dicom_numeric_tag
_GUARD_STRICT_DC_DICT = _guard_validate_strict_dataclass_dict
_GUARD_CLOSED_REASONS = _guard_validate_closed_failure_reasons
_GUARD_ERR = _PhiF06GuardError
_GUARD_GEOM_KEYS = frozenset(_GUARD_DICOM_GEOM_KEYS)

__all__ = [
    "SocketEngagementError",
    "SOCKET_ENGAGEMENT_FAILURE_REASONS",
    "SocketImplantSpec",
    "SocketEngagementThresholds",
    "ImmediateSocketEngagementQC",
    "evaluate_immediate_socket_engagement_qc",
]


class SocketEngagementError(ValueError):
    """Lỗi fail-closed cho đầu vào, tham số hoặc tính nhất quán của QC implant tức thì."""


SOCKET_ENGAGEMENT_FAILURE_REASONS: Tuple[str, ...] = (
    "BONE_GEOMETRY_UNCERTIFIED",
    "APICAL_ENGAGEMENT_INSUFFICIENT",
    "BUCCAL_PLATE_THIN_OR_DEHISCENCE",
    "PALATAL_ENGAGEMENT_INSUFFICIENT",
    "APEX_FENESTRATION_DETECTED",
    "JUMPING_GAP_REQUIRES_GRAFT",
)
_FAILURE_REASON_SET = frozenset(SOCKET_ENGAGEMENT_FAILURE_REASONS)
_VALID_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN"})

_MAX_FINITE_MAGNITUDE = 1e30
_MAX_CONTAINER_NODES = 1024
_MAX_CONTAINER_DEPTH = 8
_MAX_MASK_VOXELS = 64_000_000
_MAX_SITE_ID_LEN = 64
_MAX_ANGLES = 1024
_MAX_DEPTHS = 1024
_BOUNDARY_EPS = 1e-9

# Forbidden Unicode general categories: control, format/bidi, line/para sep (Zl/Zp), surrogate, private,
# unassigned, plus enclosing (Me) and spacing combining (Mc) marks (Vietnamese uses strictly Mn).
_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_DASH_MAP = {
    **{cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)},
    **{cp: "." for cp in (0x00B7, 0x0387, 0x2022, 0x2027, 0x2219, 0x22C5, 0x2981, 0x2E31, 0x30FB, 0xFE52, 0xFF65)},
}

_ALLOWED_NUMPY_REAL_TYPES: Tuple[type, ...] = tuple(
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
_ALLOWED_REAL_TYPES: Tuple[type, ...] = (int, float) + _ALLOWED_NUMPY_REAL_TYPES

# Toàn bộ 47 thẻ định danh DICOM PS3.15 Basic Profile (đồng bộ từ ivn/case_store.py) + workflow IDs
_DICOM_PS315_TAGS: Tuple[str, ...] = (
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

# Canonical Cyrillic/Greek/IPA homoglyph map (never touches standard Latin / Vietnamese code points).
_CONFUSABLE_MAP = str.maketrans(
    {
        # Cyrillic uppercase
        "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E", "\u041d": "H",
        "\u0406": "I", "\u0419": "I", "\u041a": "K", "\u041c": "M", "\u041e": "O",
        "\u0420": "P", "\u0405": "S", "\u0422": "T", "\u0423": "Y", "\u0425": "X",
        "\u0408": "J", "\u0500": "D", "\u04c0": "I",
        # Cyrillic lowercase
        "\u0430": "a", "\u0432": "b", "\u0441": "c", "\u0435": "e", "\u043d": "h",
        "\u04bb": "h", "\u0456": "i", "\u0439": "i", "\u043a": "k", "\u043c": "m",
        "\u043e": "o", "\u0440": "p", "\u0455": "s", "\u0442": "t", "\u0443": "y",
        "\u0445": "x", "\u0458": "j", "\u0501": "d", "\u04cf": "l", "\u0454": "e",
        # Greek uppercase
        "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H",
        "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
        "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
        # Greek lowercase
        "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b7": "n", "\u03b9": "i",
        "\u03ba": "k", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t",
        "\u03c5": "u", "\u03c7": "x",
        # IPA / Latin-extended lookalikes + Vietnamese đ/Đ
        "\u0261": "g", "\u0260": "g", "\u0131": "i", "\u026a": "I",
        "\u0280": "R", "\u0299": "B", "\u029c": "H", "\u0251": "a",
        "\u025b": "e", "\u027e": "r", "\u028b": "v", "\u028c": "v",
        "\u0110": "D", "\u0111": "d",
    }
)

_DICOM_TAG_RE = re.compile("|".join(_DICOM_PS315_TAGS), re.IGNORECASE)
_DICOM_NUMERIC_TAG_RE = re.compile(
    r"(?:^|[\W_]|(?<=[A-Za-z]))\(?\s*(?:0008|0010|0012|0018|0020|0032|0038|0040)\s*[\s_,.:/|\-+]{0,3}\s*[0-9a-f]{4}\s*\)?(?![0-9a-f])",
    re.IGNORECASE,
)
_CLEAN_D_DIGIT_TOKEN_RE = re.compile(
    r"(?:^|(?<=[\s_.\-]))(QUAD|CAD|MOD|END|GUIDED|BUILD|GRID|FIELD|SEED|MAND|ID)([1-5])(?=$|[\s_.\-])"
)
_PATH_OR_META_RE = re.compile(
    r"[/\\]|file:[/]{2,}|[~][/\\]|(?<!\w)[A-Za-z]:|\.\.|[@{}\[\]<>\"'`;|]"
)
_DIGIT_STRIP_RE = re.compile(r"[\s_.\-()/+,:'\";|]+")
_NINE_DIGITS_RE = re.compile(r"\d{9,}")
_CAMEL_SPLIT_RE = re.compile(
    r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])"
)
_SEP_STRIP_RE = re.compile(r"[^a-z0-9]+")
_FORBIDDEN_LITERALS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "true", "false", "null", "none"}
)
_PHI_SUBSTR_RE = re.compile(
    r"patient(?:name|id|birth|address|phone|sex|age|comments)?"
    r"|dateofbirth|birthdate|birthtime|fullname|firstname|lastname|givenname|familyname|surname|myname"
    r"|medicalrecord|nationalid|accessionnumber|accessionnum|requestedprocedureid|admissionid"
    r"|benhnhan|ngaysinh|hovaten|hoten|dienthoai|diachi|cancuoc|chungminh"
    r"|passport|bhyt|cccd|cmnd|mrn|ssn",
    re.IGNORECASE,
)
_PHI_WORD_RE = re.compile(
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
_PHI_DELIM_RE = re.compile(
    r"(?:patient(?:name|id)?|dob|d[._-]?o[._-]?b|mrn|m[._-]?r[._-]?n|ssn|s[._-]?s[._-]?n"
    r"|cccd|c[._-]?c[._-]?c[._-]?d|cmnd|c[._-]?m[._-]?n[._-]?d|sdt|s[._-]?d[._-]?t|bn|b[._-]?n"
    r"|birth|name|email|phone|tel|address|benhnhan|ngaysinh|hoten)[\"']?\s*[:=|#?&]",
    re.IGNORECASE,
)
_PHI_UPPER_CODE_RE = re.compile(r"(?:DOB|MRN|CCCD|CMND|SDT|SSN)(?=\d|[:=_\-.\s]|$)")
_F06_UNIT_RE = re.compile(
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
_F06_STRIPPED_RE = re.compile(
    r"(?:hounsfield|misch|lekholm|zarb|matdoxuong|matdodinhluong"
    r"|doxam|mucxam|thangxam|chisoxam|giatrixam|loaixuong|xuongloai"
    r"|grayvalue|greyvalue|bonedensity|density"
    r"|huvalue|gvvalue|huraw|gvraw|hudata|gvdata|humap|gvmap|hugrid|gvgrid|hustat|gvstat|huest|gvest|hucalc|gvcalc"
    r"|cort|trabec|mineral|bmd|calibrated)"
)

_SPEC_FIELDS = frozenset(
    {
        "site_id",
        "platform_lps",
        "axis_lps",
        "buccal_dir_lps",
        "implant_diameter_mm",
        "implant_length_mm",
        "collar_diameter_mm",
        "collar_height_mm",
    }
)
_THRESHOLD_FIELDS = frozenset(
    {
        "min_apical_engagement_mm",
        "min_circumferential_contact_deg",
        "max_ungrafted_jumping_gap_mm",
        "min_buccal_plate_mm",
        "min_palatal_engagement_fraction",
    }
)
_QC_FIELDS = frozenset(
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


def _has_forbidden_unicode(text: str) -> bool:
    return any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
        for ch in text
    )


def _has_disallowed_char(text: str) -> bool:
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


def _has_non_latin_script_letter(text: str) -> bool:
    return _has_disallowed_char(text)


def _fold_small_capitals(text: str) -> str:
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


def _strip_diacritics_for_scan(text: str) -> str:
    """Ánh xạ homoglyph + small-cap + khử dấu tiếng Việt chỉ dùng nội bộ để quét PHI/F06 (không làm biến dạng nhãn gốc)."""
    mapped = _fold_small_capitals(text.translate(_CONFUSABLE_MAP))
    nfkc = unicodedata.normalize("NFKC", mapped)
    nfd = unicodedata.normalize("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    no_marks = no_marks.replace("\u0111", "d").replace("\u0110", "D")
    return no_marks.translate(_DASH_MAP)


def validate_clean_label(value: Any, name: str = "site_id", *, allow_empty: bool = False) -> str:
    """Bộ lọc zero-echo PHI / DICOM PS3.15 (49+ thẻ + 8-hex) / allowlist ASCII+Latin Việt / F06, ủy thác song song ivn.phi_f06_guard."""
    if type(value) is not str:
        raise SocketEngagementError(f"{name}: phải là chuỗi str thuần")
    if allow_empty and value == "":
        return ""
    if not value or value != value.strip() or len(value) > _MAX_SITE_ID_LEN:
        raise SocketEngagementError(f"{name}: chuỗi rỗng, dư khoảng trắng biên hoặc vượt {_MAX_SITE_ID_LEN} ký tự")
    if _has_forbidden_unicode(value):
        raise SocketEngagementError(f"{name}: chứa ký tự điều khiển hoặc ký tự ẩn không hợp lệ")
    nfkc = unicodedata.normalize("NFKC", value)
    if _has_forbidden_unicode(nfkc):
        raise SocketEngagementError(f"{name}: chứa ký tự điều khiển hoặc ký tự ẩn không hợp lệ")
    if _has_disallowed_char(value) or _has_disallowed_char(nfkc):
        raise SocketEngagementError(f"{name}: chứa ký tự ngoài bảng ASCII/Latin tiếng Việt cho phép (0 echo)")

    if value in _GUARD_GEOM_KEYS:
        raise SocketEngagementError(f"{name}: từ chối nhãn vi phạm quy tắc PHI / DICOM PS3.15 (0 echo)")

    # Ủy thác trực tiếp song song với ivn.phi_f06_guard chuẩn hóa (bảo toàn nhóm mã kỹ thuật hợp lệ như QUAD1/CAD2/MOD1/END4/GUIDED2)
    try:
        _GUARD_CLEAN_ID(value, field_name=name, max_len=_MAX_SITE_ID_LEN)
    except _GUARD_ERR as exc:
        if str(exc).endswith(": F06_DENSITY_CLAIM_DETECTED") and _CLEAN_D_DIGIT_TOKEN_RE.search(value) is not None:
            masked = _CLEAN_D_DIGIT_TOKEN_RE.sub(r"\1_\2", value)
            try:
                _GUARD_CLEAN_ID(masked, field_name=name, max_len=max(_MAX_SITE_ID_LEN, len(masked)))
            except _GUARD_ERR:
                raise SocketEngagementError(f"{name}: từ chối nhãn vi phạm quy tắc PHI / DICOM / F06 (0 echo)") from None
        else:
            raise SocketEngagementError(f"{name}: từ chối nhãn vi phạm quy tắc PHI / DICOM / F06 (0 echo)") from None

    nfkc_dash = nfkc.translate(_DASH_MAP)
    folded = _strip_diacritics_for_scan(value)
    if not folded.strip() or folded.lower() in _FORBIDDEN_LITERALS:
        raise SocketEngagementError(f"{name}: không được là literal đặc biệt bị cấm")

    if (
        _NINE_DIGITS_RE.search(_DIGIT_STRIP_RE.sub("", nfkc_dash)) is not None
        or _NINE_DIGITS_RE.search(_DIGIT_STRIP_RE.sub("", folded)) is not None
    ):
        raise SocketEngagementError(f"{name}: từ chối chuỗi chứa >= 9 chữ số nghi ngờ PII/PHI")

    # Kiểm tra PHI/DICOM/F06 trên bản gốc, bản khử dấu, tách CamelCase và bản bỏ dấu phân tách
    camel = _CAMEL_SPLIT_RE.sub(" ", folded)
    stripped_sep = _SEP_STRIP_RE.sub("", folded.lower())

    if (
        _GUARD_DICOM_NUM_TAG(value)
        or _GUARD_DICOM_NUM_TAG(folded)
        or _DICOM_NUMERIC_TAG_RE.search(nfkc_dash) is not None
        or _DICOM_NUMERIC_TAG_RE.search(folded) is not None
        or _DICOM_NUMERIC_TAG_RE.search(camel) is not None
        or _DICOM_TAG_RE.search(folded) is not None
        or _DICOM_TAG_RE.search(stripped_sep) is not None
        or _PHI_SUBSTR_RE.search(folded) is not None
        or _PHI_SUBSTR_RE.search(stripped_sep) is not None
        or _PHI_WORD_RE.search(folded) is not None
        or _PHI_WORD_RE.search(camel) is not None
        or _PHI_DELIM_RE.search(folded) is not None
        or _PHI_UPPER_CODE_RE.search(folded) is not None
    ):
        raise SocketEngagementError(f"{name}: từ chối nhãn vi phạm quy tắc PHI / DICOM PS3.15 (0 echo)")

    if (
        _F06_UNIT_RE.search(nfkc_dash) is not None
        or _F06_UNIT_RE.search(folded) is not None
        or _F06_UNIT_RE.search(camel) is not None
        or _F06_STRIPPED_RE.search(stripped_sep) is not None
    ):
        raise SocketEngagementError(f"{name}: từ chối nhãn vi phạm quy tắc F06 (0 echo)")

    if _PATH_OR_META_RE.search(value) is not None or _PATH_OR_META_RE.search(folded) is not None:
        raise SocketEngagementError(f"{name}: từ chối ký tự đường dẫn hoặc siêu ký tự bị cấm (0 echo)")

    try:
        reject_quantitative_density(value, _path=name)
        reject_quantitative_density(folded, _path=name)
        reject_quantitative_density({value: ""}, _path=name)
    except BoneQualityError:
        raise SocketEngagementError(f"{name}: từ chối nhãn vi phạm quy tắc F06 (0 echo)") from None

    return value


def _coerce_real_scalar(
    val: Any,
    name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = True,
    max_val: Optional[float] = None,
) -> float:
    if type(val) not in _ALLOWED_REAL_TYPES:
        raise SocketEngagementError(f"{name}: yêu cầu số thực hợp lệ (từ chối bool/uint64/lớp con)")
    try:
        out = float(val)
    except (OverflowError, ValueError, TypeError) as exc:
        raise SocketEngagementError(f"{name}: tràn số hoặc không chuyển được sang float hữu hạn") from exc
    if not math.isfinite(out) or abs(out) > _MAX_FINITE_MAGNITUDE:
        raise SocketEngagementError(f"{name}: giá trị phải hữu hạn trong phạm vi an toàn")
    if not allow_negative and out < 0.0:
        raise SocketEngagementError(f"{name}: giá trị phải >= 0")
    if not allow_zero and out <= 0.0:
        raise SocketEngagementError(f"{name}: giá trị phải > 0")
    if max_val is not None and out > max_val:
        raise SocketEngagementError(f"{name}: giá trị vượt quá giới hạn tối đa")
    return out


def _coerce_strict_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if type(val) is not int:
        if type(val) in _ALLOWED_NUMPY_REAL_TYPES and np.dtype(type(val)).kind in "iu":
            iv = int(val)
        else:
            raise SocketEngagementError(f"{name}: yêu cầu số nguyên thuần hợp lệ")
    else:
        iv = val
    if iv < min_val or iv > max_val:
        raise SocketEngagementError(f"{name}: giá trị phải thuộc [{min_val}, {max_val}]")
    return iv


def _materialize_real_nested(obj: Any, name: str, *, depth: int, counter: List[int]) -> Any:
    counter[0] += 1
    if counter[0] > _MAX_CONTAINER_NODES:
        raise SocketEngagementError(f"{name}: số nút vùng chứa vượt giới hạn xử lý an toàn")
    if depth > _MAX_CONTAINER_DEPTH:
        raise SocketEngagementError(f"{name}: độ sâu lồng nhau vượt giới hạn")
    if obj is None or isinstance(obj, (str, bytes, bytearray, _Mapping, set, frozenset)):
        raise SocketEngagementError(f"{name}: kiểu vùng chứa không hợp lệ")
    if type(obj) in _ALLOWED_REAL_TYPES:
        return _coerce_real_scalar(obj, name)
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise SocketEngagementError(f"{name}: không chấp nhận lớp con của ndarray")
        if obj.dtype == np.dtype(bool) or obj.dtype == np.dtype(np.uint64) or np.iscomplexobj(obj) or obj.dtype.kind not in "fiu":
            raise SocketEngagementError(f"{name}: dtype mảng không hợp lệ")
        counter[0] += int(obj.size)
        if counter[0] > _MAX_CONTAINER_NODES:
            raise SocketEngagementError(f"{name}: số phần tử vượt giới hạn xử lý an toàn")
        arr = obj.astype(np.float64, copy=True)
        if not np.all(np.isfinite(arr)) or (arr.size > 0 and float(np.max(np.abs(arr))) > _MAX_FINITE_MAGNITUDE):
            raise SocketEngagementError(f"{name}: chứa NaN/Inf hoặc biên độ vượt ngưỡng an toàn")
        return arr.tolist()
    if isinstance(obj, _Iterable):
        out_list: List[Any] = []
        for item in obj:
            out_list.append(_materialize_real_nested(item, name, depth=depth + 1, counter=counter))
        return out_list
    raise SocketEngagementError(f"{name}: phần tử không phải số thực hợp lệ")


def _coerce_vec3(vec: Any, name: str) -> np.ndarray:
    if type(vec) is np.ndarray:
        if vec.dtype == np.dtype(bool) or vec.dtype == np.dtype(np.uint64) or np.iscomplexobj(vec) or vec.dtype.kind not in "fiu":
            raise SocketEngagementError(f"{name}: dtype vector 3D không hợp lệ")
        arr = vec.astype(np.float64, copy=True)
    else:
        raw = _materialize_real_nested(vec, name, depth=0, counter=[0])
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise SocketEngagementError(f"{name}: không chuyển được sang vector 3D") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _MAX_FINITE_MAGNITUDE:
        raise SocketEngagementError(f"{name}: cần vector 3D hữu hạn shape (3,)")
    return arr


def _coerce_dir3x3(mat: Any, name: str = "grid_direction_3x3") -> np.ndarray:
    if type(mat) is np.ndarray:
        if mat.dtype == np.dtype(bool) or mat.dtype == np.dtype(np.uint64) or np.iscomplexobj(mat) or mat.dtype.kind not in "fiu":
            raise SocketEngagementError(f"{name}: dtype ma trận hướng không hợp lệ")
        arr = mat.astype(np.float64, copy=True)
    else:
        raw = _materialize_real_nested(mat, name, depth=0, counter=[0])
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise SocketEngagementError(f"{name}: không chuyển được sang ma trận 3x3") from exc
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _MAX_FINITE_MAGNITUDE:
        raise SocketEngagementError(f"{name}: cần ma trận 3x3 hữu hạn")
    err_orth = float(np.max(np.abs(arr.T @ arr - np.eye(3, dtype=np.float64))))
    if not math.isfinite(err_orth) or err_orth > 1e-4:
        raise SocketEngagementError(f"{name}: ma trận hướng lưới không trực chuẩn (R^T R != I)")
    det = float(np.linalg.det(arr))
    if not math.isfinite(det) or det <= 0.999:
        raise SocketEngagementError(f"{name}: ma trận hướng lưới phải thuận tay phải (det > 0.999)")
    return arr


def _coerce_mask_zyx(mask: Any, name: str) -> np.ndarray:
    if type(mask) is not np.ndarray:
        raise SocketEngagementError(f"{name}: mặt nạ 3D phải là numpy.ndarray thuần (không chấp nhận lớp con/list)")
    if mask.ndim != 3:
        raise SocketEngagementError(f"{name}: mặt nạ phải có 3 chiều (nz, ny, nx)")
    if any(dim < 2 for dim in mask.shape):
        raise SocketEngagementError(f"{name}: mỗi chiều mặt nạ phải >= 2 voxel")
    if int(mask.size) > _MAX_MASK_VOXELS:
        raise SocketEngagementError(f"{name}: số voxel vượt giới hạn xử lý an toàn")
    if mask.dtype == np.dtype(bool):
        return np.ascontiguousarray(mask, dtype=bool)
    if mask.dtype == np.dtype(np.uint64) or np.iscomplexobj(mask) or mask.dtype.kind not in "iu":
        raise SocketEngagementError(f"{name}: mặt nạ chỉ chấp nhận bool hoặc mảng nguyên nhị phân (0/1), từ chối float/uint64/object")
    if int(mask.min()) < 0 or int(mask.max()) > 1:
        raise SocketEngagementError(f"{name}: mảng mặt nạ nguyên chỉ được chứa giá trị nhị phân 0/1")
    return np.ascontiguousarray(mask != 0, dtype=bool)


def _unit_vec3(v: np.ndarray, name: str) -> np.ndarray:
    nrm = math.hypot(float(v[0]), float(v[1]), float(v[2]))
    if not math.isfinite(nrm) or nrm <= 1e-12:
        raise SocketEngagementError(f"{name}: vector hướng không được có độ dài ~0")
    u = np.array([float(v[0]) / nrm, float(v[1]) / nrm, float(v[2]) / nrm], dtype=np.float64)
    if not np.all(np.isfinite(u)):
        raise SocketEngagementError(f"{name}: chuẩn hóa vector không hữu hạn")
    return u


def _snap_ulp(val: float) -> float:
    """Khử nhiễu làm tròn ULP (~1e-13 mm) phát sinh khi tịnh tiến SE(3) 1000 mm gần mốc thập phân chính xác."""
    rounded = round(val, 9)
    return float(rounded) if abs(val - rounded) <= 1e-11 else float(val)


def _safe_fsum(vals: List[float], name: str) -> float:
    if not vals:
        return 0.0
    for v in vals:
        if not math.isfinite(v):
            raise SocketEngagementError(f"{name}: chứa giá trị không hữu hạn khi cộng tổng")
    try:
        tot = float(math.fsum(vals))
    except (OverflowError, ValueError) as exc:
        raise SocketEngagementError(f"{name}: tràn số khi cộng tổng") from exc
    if not math.isfinite(tot):
        raise SocketEngagementError(f"{name}: tổng không hữu hạn")
    return tot


def _check_dict_exact(obj: Any, expected_cls: type, expected_fields: frozenset, name: str) -> Dict[str, Any]:
    if type(obj) is not expected_cls:
        raise SocketEngagementError(f"{name}: yêu cầu đúng kiểu {expected_cls.__name__} (từ chối lớp con)")
    for base in expected_cls.__mro__:
        base_dict = base.__dict__
        for field_name in expected_fields:
            if field_name in base_dict:
                attr = base_dict[field_name]
                if hasattr(attr, "__get__") or hasattr(attr, "__set__") or hasattr(attr, "__delete__"):
                    raise SocketEngagementError(f"{name}: phát hiện descriptor giả mạo trên thuộc tính {field_name}")
    inst_dict = object.__getattribute__(obj, "__dict__")
    if type(inst_dict) is not dict:
        raise SocketEngagementError(f"{name}: __dict__ phải là dict thuần")
    if "validate" in inst_dict:
        raise SocketEngagementError(f"{name}: phát hiện ghi đè thuộc tính validate")
    if not all(type(k) is str for k in inst_dict.keys()):
        raise SocketEngagementError(f"{name}: khóa __dict__ phải là str thuần (từ chối EvilStr)")
    if set(inst_dict.keys()) != expected_fields:
        raise SocketEngagementError(f"{name}: tập thuộc tính không khớp lược đồ chuẩn")
    try:
        _GUARD_STRICT_DC_DICT(obj, expected_fields, label=name, expected_type=expected_cls)
    except _GUARD_ERR:
        raise SocketEngagementError(f"{name}: thất bại kiểm định nghiêm ngặt dataclass __dict__") from None
    return inst_dict


def _validate_spec_fields(spec: Any) -> Dict[str, Any]:
    d = _check_dict_exact(spec, SocketImplantSpec, _SPEC_FIELDS, "SocketImplantSpec")
    validate_clean_label(d["site_id"], "site_id")
    if type(d["platform_lps"]) is not tuple or type(d["axis_lps"]) is not tuple or type(d["buccal_dir_lps"]) is not tuple:
        raise SocketEngagementError("platform_lps, axis_lps, buccal_dir_lps phải là tuple 3 phần tử")
    _ = _coerce_vec3(d["platform_lps"], "platform_lps")
    ax = _unit_vec3(_coerce_vec3(d["axis_lps"], "axis_lps"), "axis_lps")
    buc_raw = _unit_vec3(_coerce_vec3(d["buccal_dir_lps"], "buccal_dir_lps"), "buccal_dir_lps")
    buc_orth = buc_raw - float(np.dot(buc_raw, ax)) * ax
    buc_nrm = math.hypot(float(buc_orth[0]), float(buc_orth[1]), float(buc_orth[2]))
    if not math.isfinite(buc_nrm) or buc_nrm <= 1e-6:
        raise SocketEngagementError("buccal_dir_lps không được đồng tuyến với axis_lps")
    diam = _coerce_real_scalar(d["implant_diameter_mm"], "implant_diameter_mm", allow_zero=False, allow_negative=False)
    length = _coerce_real_scalar(d["implant_length_mm"], "implant_length_mm", allow_zero=False, allow_negative=False)
    if diam > 50.0 or length > 100.0:
        raise SocketEngagementError("implant_diameter_mm hoặc implant_length_mm vượt giới hạn giải phẫu hợp lệ")
    if d["collar_diameter_mm"] is not None:
        cdiam = _coerce_real_scalar(d["collar_diameter_mm"], "collar_diameter_mm", allow_zero=False, allow_negative=False)
        if cdiam > 50.0:
            raise SocketEngagementError("collar_diameter_mm vượt giới hạn giải phẫu hợp lệ")
    ch = _coerce_real_scalar(d["collar_height_mm"], "collar_height_mm", allow_zero=True, allow_negative=False)
    if ch > length:
        raise SocketEngagementError("collar_height_mm không được lớn hơn implant_length_mm")
    return d


def _validate_thresholds_fields(thr: Any) -> Dict[str, Any]:
    d = _check_dict_exact(thr, SocketEngagementThresholds, _THRESHOLD_FIELDS, "SocketEngagementThresholds")
    _coerce_real_scalar(d["min_apical_engagement_mm"], "min_apical_engagement_mm", allow_zero=True, allow_negative=False)
    min_deg = _coerce_real_scalar(
        d["min_circumferential_contact_deg"], "min_circumferential_contact_deg", allow_zero=False, allow_negative=False
    )
    if min_deg > 360.0:
        raise SocketEngagementError("min_circumferential_contact_deg phải thuộc (0, 360]")
    _coerce_real_scalar(d["max_ungrafted_jumping_gap_mm"], "max_ungrafted_jumping_gap_mm", allow_zero=True, allow_negative=False)
    _coerce_real_scalar(d["min_buccal_plate_mm"], "min_buccal_plate_mm", allow_zero=True, allow_negative=False)
    min_pal = _coerce_real_scalar(
        d["min_palatal_engagement_fraction"], "min_palatal_engagement_fraction", allow_zero=True, allow_negative=False
    )
    if min_pal > 1.0:
        raise SocketEngagementError("min_palatal_engagement_fraction phải thuộc [0, 1]")
    return d


@dataclass(frozen=True)
class SocketImplantSpec:
    """Thông số hình học trụ implant đặt tức thì trong hệ tọa độ CBCT_LPS (mm)."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    buccal_dir_lps: Tuple[float, float, float]
    implant_diameter_mm: float
    implant_length_mm: float
    collar_diameter_mm: Optional[float] = None
    collar_height_mm: float = 0.0

    def __post_init__(self) -> None:
        SocketImplantSpec.validate(self)

    def validate(self) -> None:
        _validate_spec_fields(self)


@dataclass(frozen=True)
class SocketEngagementThresholds:
    """Ngưỡng QC do bác sĩ/caller cấu hình rõ ràng (0 ngưỡng lâm sàng mặc định)."""

    min_apical_engagement_mm: float
    min_circumferential_contact_deg: float
    max_ungrafted_jumping_gap_mm: float
    min_buccal_plate_mm: float
    min_palatal_engagement_fraction: float

    def __post_init__(self) -> None:
        SocketEngagementThresholds.validate(self)

    def validate(self) -> None:
        _validate_thresholds_fields(self)


def _expected_status_and_reasons(
    *,
    bone_geometry_certified: bool,
    apical_engagement_mm: float,
    buccal_jumping_gap_mm: float,
    min_buccal_plate_mm: float,
    palatal_engagement_fraction: float,
    apex_fenestration_detected: bool,
    thresholds: SocketEngagementThresholds,
) -> Tuple[str, bool, Tuple[str, ...]]:
    if not bone_geometry_certified:
        return "UNKNOWN", False, ("BONE_GEOMETRY_UNCERTIFIED",)
    td = _validate_thresholds_fields(thresholds)
    reasons: List[str] = []
    if apical_engagement_mm < float(td["min_apical_engagement_mm"]) - _BOUNDARY_EPS:
        reasons.append("APICAL_ENGAGEMENT_INSUFFICIENT")
    if min_buccal_plate_mm < float(td["min_buccal_plate_mm"]) - _BOUNDARY_EPS:
        reasons.append("BUCCAL_PLATE_THIN_OR_DEHISCENCE")
    if palatal_engagement_fraction < float(td["min_palatal_engagement_fraction"]) - _BOUNDARY_EPS:
        reasons.append("PALATAL_ENGAGEMENT_INSUFFICIENT")
    if apex_fenestration_detected:
        reasons.append("APEX_FENESTRATION_DETECTED")
    if buccal_jumping_gap_mm > float(td["max_ungrafted_jumping_gap_mm"]) + _BOUNDARY_EPS:
        reasons.append("JUMPING_GAP_REQUIRES_GRAFT")
    if reasons:
        return "FAIL", False, tuple(reasons)
    return "PASS", True, ()


@dataclass(frozen=True)
class ImmediateSocketEngagementQC:
    """Báo cáo QC tự kiểm chứng cho đặt implant tức thì trong hốc nhổ răng (BSP-M5-03/04)."""

    site_id: str
    implant_diameter_mm: float
    implant_length_mm: float
    probe_max_mm: float
    n_angles: int
    n_depths: int
    apical_engagement_mm: float
    buccal_jumping_gap_mm: float
    min_buccal_plate_mm: float
    palatal_engagement_fraction: float
    graft_recommended_for_jumping_gap: bool
    apex_fenestration_detected: bool
    bone_geometry_certified: bool
    thresholds: SocketEngagementThresholds
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        ImmediateSocketEngagementQC.validate(self)

    def validate(self) -> None:
        d = _check_dict_exact(self, ImmediateSocketEngagementQC, _QC_FIELDS, "ImmediateSocketEngagementQC")
        validate_clean_label(d["site_id"], "site_id")

        def _req_float(key: str) -> float:
            val = d[key]
            if type(val) is not float or not math.isfinite(val) or abs(val) > _MAX_FINITE_MAGNITUDE:
                raise SocketEngagementError(f"{key}: phải là float thuần hữu hạn")
            return val

        def _req_bool(key: str) -> bool:
            val = d[key]
            if type(val) is not bool:
                raise SocketEngagementError(f"{key}: phải là bool thuần")
            return val

        diam = _req_float("implant_diameter_mm")
        length = _req_float("implant_length_mm")
        probe_max = _req_float("probe_max_mm")
        apical = _req_float("apical_engagement_mm")
        gap = _req_float("buccal_jumping_gap_mm")
        plate = _req_float("min_buccal_plate_mm")
        palatal = _req_float("palatal_engagement_fraction")

        if diam <= 0.0 or length <= 0.0 or probe_max <= 0.0:
            raise SocketEngagementError("Kích thước implant và probe_max_mm phải > 0")
        if type(d["n_angles"]) is not int or not (8 <= d["n_angles"] <= _MAX_ANGLES):
            raise SocketEngagementError("n_angles không hợp lệ")
        if type(d["n_depths"]) is not int or not (8 <= d["n_depths"] <= _MAX_DEPTHS):
            raise SocketEngagementError("n_depths không hợp lệ")

        if not (0.0 <= apical <= length + 1e-9):
            raise SocketEngagementError("apical_engagement_mm phải thuộc [0, implant_length_mm]")
        if not (0.0 <= gap <= probe_max + 1e-9):
            raise SocketEngagementError("buccal_jumping_gap_mm phải thuộc [0, probe_max_mm]")
        if not (0.0 <= plate <= probe_max + 1e-9):
            raise SocketEngagementError("min_buccal_plate_mm phải thuộc [0, probe_max_mm]")
        if gap + plate > probe_max + 1e-9:
            raise SocketEngagementError("buccal_jumping_gap_mm + min_buccal_plate_mm vượt quá probe_max_mm")
        if not (0.0 <= palatal <= 1.0 + 1e-9):
            raise SocketEngagementError("palatal_engagement_fraction phải thuộc [0, 1]")

        graft_rec = _req_bool("graft_recommended_for_jumping_gap")
        apex_fen = _req_bool("apex_fenestration_detected")
        certified = _req_bool("bone_geometry_certified")
        passed = _req_bool("passed")
        req_doc = _req_bool("requires_doctor_confirmation")

        thr = d["thresholds"]
        if type(thr) is not SocketEngagementThresholds:
            raise SocketEngagementError("thresholds phải là SocketEngagementThresholds thuần")
        SocketEngagementThresholds.validate(thr)
        td = _validate_thresholds_fields(thr)

        expected_graft = gap > float(td["max_ungrafted_jumping_gap_mm"]) + _BOUNDARY_EPS
        if graft_rec is not expected_graft:
            raise SocketEngagementError("graft_recommended_for_jumping_gap không khớp ngưỡng max_ungrafted_jumping_gap_mm")

        st = d["status"]
        if type(st) is not str or st not in _VALID_STATUSES:
            raise SocketEngagementError("status phải thuộc {'PASS', 'FAIL', 'UNKNOWN'}")
        reasons = d["failure_reasons"]
        try:
            _GUARD_CLOSED_REASONS(reasons, _FAILURE_REASON_SET, field_name="failure_reasons")
        except _GUARD_ERR:
            raise SocketEngagementError("failure_reasons chứa mã ngoài danh mục kỹ thuật cho phép hoặc trùng lặp") from None
        if type(reasons) is not tuple:
            raise SocketEngagementError("failure_reasons phải là tuple")
        for r in reasons:
            if type(r) is not str or r not in _FAILURE_REASON_SET:
                raise SocketEngagementError("failure_reasons chứa mã ngoài danh mục kỹ thuật cho phép")

        exp_status, exp_passed, exp_reasons = _expected_status_and_reasons(
            bone_geometry_certified=certified,
            apical_engagement_mm=apical,
            buccal_jumping_gap_mm=gap,
            min_buccal_plate_mm=plate,
            palatal_engagement_fraction=palatal,
            apex_fenestration_detected=apex_fen,
            thresholds=thr,
        )
        if st != exp_status or passed is not exp_passed or reasons != exp_reasons:
            raise SocketEngagementError("status/passed/failure_reasons mâu thuẫn với số đo và chứng nhận xương")

        if type(d["evidence_tier"]) is not str or d["evidence_tier"] != "ESTIMATED":
            raise SocketEngagementError("evidence_tier phải là 'ESTIMATED'")
        if type(d["review_mode"]) is not str or d["review_mode"] != "draft_ai":
            raise SocketEngagementError("review_mode phải là 'draft_ai'")
        if req_doc is not True:
            raise SocketEngagementError("requires_doctor_confirmation phải là True")


def _dda_ray_segments_idx(
    native_zyx: np.ndarray,
    void_zyx: np.ndarray,
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    t_max_mm: float,
) -> List[Tuple[float, float, bool, bool, bool]]:
    """Amanatides–Woo 3D DDA chính xác trên hệ chỉ số liên tục (0 cấp phát NumPy, bất biến SE(3))."""
    if t_max_mm <= 0.0:
        return []
    nz, ny, nx = native_zyx.shape

    eps_t = min(1e-8, 1e-6 * t_max_mm)
    ix = int(math.floor(ox + (dx * eps_t if abs(dx) > 1e-15 else 1e-9) + 0.5))
    iy = int(math.floor(oy + (dy * eps_t if abs(dy) > 1e-15 else 1e-9) + 0.5))
    iz = int(math.floor(oz + (dz * eps_t if abs(dz) > 1e-15 else 1e-9) + 0.5))

    if abs(dx) > 1e-15:
        step_x = 1 if dx > 0.0 else -1
        bound_x = (ix + 0.5) if step_x > 0 else (ix - 0.5)
        t_max_x = max(0.0, (bound_x - ox) / dx)
        t_delta_x = 1.0 / abs(dx)
    else:
        step_x = 0
        t_max_x = math.inf
        t_delta_x = math.inf

    if abs(dy) > 1e-15:
        step_y = 1 if dy > 0.0 else -1
        bound_y = (iy + 0.5) if step_y > 0 else (iy - 0.5)
        t_max_y = max(0.0, (bound_y - oy) / dy)
        t_delta_y = 1.0 / abs(dy)
    else:
        step_y = 0
        t_max_y = math.inf
        t_delta_y = math.inf

    if abs(dz) > 1e-15:
        step_z = 1 if dz > 0.0 else -1
        bound_z = (iz + 0.5) if step_z > 0 else (iz - 0.5)
        t_max_z = max(0.0, (bound_z - oz) / dz)
        t_delta_z = 1.0 / abs(dz)
    else:
        step_z = 0
        t_max_z = math.inf
        t_delta_z = math.inf

    out: List[Tuple[float, float, bool, bool, bool]] = []
    t_cur = 0.0
    max_steps = 4 * (nx + ny + nz) + 64
    for _ in range(max_steps):
        if t_cur >= t_max_mm - 1e-12:
            break
        t_next = t_max_x if t_max_x < t_max_y else t_max_y
        if t_max_z < t_next:
            t_next = t_max_z
        if t_max_mm < t_next:
            t_next = t_max_mm
        if t_next < t_cur:
            t_next = t_cur
        if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
            is_n = bool(native_zyx[iz, iy, ix])
            is_v = bool(void_zyx[iz, iy, ix])
            is_b = is_n or is_v
        else:
            is_b = False
            is_v = False
            is_n = False

        if t_next > t_cur + 1e-13:
            if out and out[-1][3] == is_v and out[-1][4] == is_n:
                prev = out[-1]
                out[-1] = (prev[0], t_next, is_b, is_v, is_n)
            else:
                out.append((t_cur, t_next, is_b, is_v, is_n))
        t_cur = t_next
        if t_cur >= t_max_mm - 1e-12:
            break

        tol_tie = 1e-12 * (1.0 if t_next < 1.0 else t_next)
        if t_max_x <= t_next + tol_tie:
            ix += step_x
            t_max_x += t_delta_x
        if t_max_y <= t_next + tol_tie:
            iy += step_y
            t_max_y += t_delta_y
        if t_max_z <= t_next + tol_tie:
            iz += step_z
            t_max_z += t_delta_z

    return out


def _sample_point_in_native_idx(
    native_zyx: np.ndarray,
    px: float,
    py: float,
    pz: float,
) -> bool:
    nz, ny, nx = native_zyx.shape
    ix = int(math.floor(px + 0.5 + 1e-9))
    iy = int(math.floor(py + 0.5 + 1e-9))
    iz = int(math.floor(pz + 0.5 + 1e-9))
    if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
        return bool(native_zyx[iz, iy, ix])
    return False


def _measure_buccal_ray_gap_and_plate(
    segs: List[Tuple[float, float, bool, bool, bool]],
    probe_max_mm: float,
    sliver_tol_mm: float,
) -> Tuple[float, float, bool]:
    """Đo chính xác khoảng hở nhảy, bề dày bản xương ngoài và cờ gặp hốc nhổ dọc tia hướng tâm.

    Bền vững trước dịch chuyển dưới 1 voxel: lát xương bản địa mỏng <= 0.5*min_spacing hoặc khe khí
    dẫn đầu trước hốc nhổ/bản xương ngoài không làm triệt tiêu jumping gap.
    """
    if not segs:
        return 0.0, 0.0, False
    n_segs = len(segs)
    _, _, _, v0, n0 = segs[0]

    if n0:
        native_end = segs[0][1]
        idx = 1
        while idx < n_segs and segs[idx][4]:
            native_end = segs[idx][1]
            idx += 1
        if idx >= n_segs:
            return 0.0, min(probe_max_mm, max(0.0, native_end)), False

        is_sliver = native_end <= sliver_tol_mm + 1e-9
        saw_void = False
        last_void_end = native_end
        scan = idx
        while scan < n_segs and (not segs[scan][4]):
            if segs[scan][3]:
                saw_void = True
                last_void_end = segs[scan][1]
            scan += 1

        if saw_void:
            if scan < n_segs and segs[scan][4]:
                outer_start = segs[scan][0]
                outer_end = segs[scan][1]
                scan += 1
                while scan < n_segs and segs[scan][4]:
                    outer_end = segs[scan][1]
                    scan += 1
                if is_sliver:
                    jumping_gap = min(probe_max_mm, max(0.0, outer_start))
                    plate = min(probe_max_mm - jumping_gap, max(0.0, outer_end - outer_start))
                    return jumping_gap, plate, True
                return 0.0, min(probe_max_mm, max(0.0, outer_end - outer_start)), False
            if is_sliver:
                jumping_gap = min(probe_max_mm, max(0.0, last_void_end))
                return jumping_gap, 0.0, True
            return 0.0, 0.0, False

        return 0.0, min(probe_max_mm, max(0.0, native_end)), False

    if v0:
        last_void_end = segs[0][1]
        idx = 1
        while idx < n_segs and (not segs[idx][4]):
            if segs[idx][3]:
                last_void_end = segs[idx][1]
            idx += 1
        if idx < n_segs and segs[idx][4]:
            plate_start = segs[idx][0]
            plate_end = segs[idx][1]
            idx += 1
            while idx < n_segs and segs[idx][4]:
                plate_end = segs[idx][1]
                idx += 1
            jumping_gap = min(probe_max_mm, max(0.0, plate_start))
            plate = min(probe_max_mm - jumping_gap, max(0.0, plate_end - plate_start))
            return jumping_gap, plate, True
        jumping_gap = min(probe_max_mm, max(0.0, last_void_end))
        return jumping_gap, 0.0, True

    # Khởi đầu ngoài xương và ngoài hốc nhổ (lát khí dẫn đầu hoặc hở bản xương hoàn toàn)
    saw_void = False
    last_void_end = 0.0
    idx = 0
    while idx < n_segs and (not segs[idx][4]):
        if segs[idx][3]:
            saw_void = True
            last_void_end = segs[idx][1]
        idx += 1
    if idx < n_segs and segs[idx][4]:
        plate_start = segs[idx][0]
        plate_end = segs[idx][1]
        idx += 1
        while idx < n_segs and segs[idx][4]:
            plate_end = segs[idx][1]
            idx += 1
        jumping_gap = min(probe_max_mm, max(0.0, plate_start))
        plate = min(probe_max_mm - jumping_gap, max(0.0, plate_end - plate_start))
        return jumping_gap, plate, True
    if saw_void:
        jumping_gap = min(probe_max_mm, max(0.0, last_void_end))
        return jumping_gap, 0.0, True
    return 0.0, 0.0, False


def evaluate_immediate_socket_engagement_qc(
    bone_mask_zyx: Any,
    socket_void_mask_zyx: Any,
    grid_origin_lps: Any,
    grid_spacing_mm: Any,
    grid_direction_3x3: Any,
    spec: SocketImplantSpec,
    *,
    thresholds: SocketEngagementThresholds,
    bone_geometry_certified: bool = False,
    n_angles: int = 36,
    n_depths: int = 32,
    probe_max_mm: float = 6.0,
) -> ImmediateSocketEngagementQC:
    """Đánh giá QC đặt implant tức thì sau nhổ răng bất biến SE(3) 1000 mm (BSP-M5-03 / BSP-M5-04).

    Fail-closed:
    - ``bone_geometry_certified=False`` luôn trả ``status="UNKNOWN"``, ``failure_reasons=("BONE_GEOMETRY_UNCERTIFIED",)``.
    - Không có ngưỡng lâm sàng mặc định (``thresholds`` là tham số bắt buộc).
    - Sử dụng truy vết tia biên voxel liên tục (Amanatides–Woo 3D DDA) với mật độ Nyquist theo cả phương vị
      mặt ngoài (gap ±30°, bản xương ±90°) lẫn chiều trục để không bỏ sót hở bản xương 1 voxel.
    """
    if type(spec) is not SocketImplantSpec:
        raise SocketEngagementError("spec phải là thực thể SocketImplantSpec thuần")
    SocketImplantSpec.validate(spec)
    sd = _validate_spec_fields(spec)
    if type(thresholds) is not SocketEngagementThresholds:
        raise SocketEngagementError("thresholds phải là thực thể SocketEngagementThresholds thuần")
    SocketEngagementThresholds.validate(thresholds)
    td = _validate_thresholds_fields(thresholds)
    if type(bone_geometry_certified) is not bool:
        raise SocketEngagementError("bone_geometry_certified phải là bool thuần")

    n_ang = _coerce_strict_int(n_angles, "n_angles", min_val=8, max_val=_MAX_ANGLES)
    n_dep = _coerce_strict_int(n_depths, "n_depths", min_val=8, max_val=_MAX_DEPTHS)
    probe_max = _coerce_real_scalar(probe_max_mm, "probe_max_mm", allow_zero=False, allow_negative=False, max_val=100.0)

    bone = _coerce_mask_zyx(bone_mask_zyx, "bone_mask_zyx")
    void = _coerce_mask_zyx(socket_void_mask_zyx, "socket_void_mask_zyx")
    if bone.shape != void.shape:
        raise SocketEngagementError("bone_mask_zyx và socket_void_mask_zyx phải có cùng kích thước 3D")
    if not bool(np.any(bone)):
        raise SocketEngagementError("bone_mask_zyx rỗng (không có voxel xương)")

    # Chuẩn hóa đại số mặt nạ xương bản địa nhất quán cho MỌI phép đo (chồng lấp vs rời nhau đồng nhất 100%)
    native_bone = np.ascontiguousarray(bone & (~void), dtype=bool)

    origin = _coerce_vec3(grid_origin_lps, "grid_origin_lps")
    spacing = _coerce_vec3(grid_spacing_mm, "grid_spacing_mm")
    if float(np.min(spacing)) <= 1e-6 or float(np.max(spacing)) > 50.0:
        raise SocketEngagementError("grid_spacing_mm phải dương hữu hạn trong phạm vi hợp lệ")
    direction = _coerce_dir3x3(grid_direction_3x3, "grid_direction_3x3")
    dir_t = np.ascontiguousarray(direction.T, dtype=np.float64)

    platform = _coerce_vec3(sd["platform_lps"], "spec.platform_lps")
    u_ax = _unit_vec3(_coerce_vec3(sd["axis_lps"], "spec.axis_lps"), "spec.axis_lps")
    buc_raw = _unit_vec3(_coerce_vec3(sd["buccal_dir_lps"], "spec.buccal_dir_lps"), "spec.buccal_dir_lps")
    e_b = _unit_vec3(buc_raw - float(np.dot(buc_raw, u_ax)) * u_ax, "spec.buccal_dir_lps")
    e_m = _unit_vec3(np.cross(u_ax, e_b), "mesiodistal_axis")

    diam = float(sd["implant_diameter_mm"])
    length = float(sd["implant_length_mm"])
    r_body = 0.5 * diam
    collar_h = float(sd["collar_height_mm"])
    r_collar = 0.5 * float(sd["collar_diameter_mm"]) if sd["collar_diameter_mm"] is not None else r_body
    min_sp = float(np.min(spacing))
    surf_nudge = 1e-5 * min_sp
    sliver_tol = 0.5 * min_sp

    # Quy đổi tâm và hệ trục sang không gian chỉ số lưới MỘT LẦN (tối đa hóa bất biến SE(3) 1000 mm & tốc độ)
    inv_sp = 1.0 / spacing
    p_idx = (dir_t @ (platform - origin)) * inv_sp
    a_idx = (dir_t @ u_ax) * inv_sp
    eb_idx = (dir_t @ e_b) * inv_sp
    em_idx = (dir_t @ e_m) * inv_sp
    px0, py0, pz0 = float(p_idx[0]), float(p_idx[1]), float(p_idx[2])
    ax_i, ay_i, az_i = float(a_idx[0]), float(a_idx[1]), float(a_idx[2])
    ebx, eby, ebz = float(eb_idx[0]), float(eb_idx[1]), float(eb_idx[2])
    emx, emy, emz = float(em_idx[0]), float(em_idx[1]), float(em_idx[2])

    def _dir_idx(th: float) -> Tuple[float, float, float]:
        ct = math.cos(th)
        st = math.sin(th)
        return (ct * ebx + st * emx, ct * eby + st * emy, ct * ebz + st * emz)

    def _trace_axial_at_offset(dx_r: float, dy_r: float, dz_r: float, r_offset: float) -> List[Tuple[float, float, bool, bool, bool]]:
        if has_stepped_collar:
            rc = r_collar + r_offset
            rb = r_body + r_offset
            s_col = _dda_ray_segments_idx(
                native_bone, void,
                px0 + rc * dx_r, py0 + rc * dy_r, pz0 + rc * dz_r,
                ax_i, ay_i, az_i, collar_h,
            )
            s_bod_raw = _dda_ray_segments_idx(
                native_bone, void,
                px0 + collar_h * ax_i + rb * dx_r,
                py0 + collar_h * ay_i + rb * dy_r,
                pz0 + collar_h * az_i + rb * dz_r,
                ax_i, ay_i, az_i, length - collar_h,
            )
            return s_col + [(t0 + collar_h, t1 + collar_h, b, v, n) for (t0, t1, b, v, n) in s_bod_raw]
        r_use = (r_collar if (collar_h >= length - 1e-9 and sd["collar_diameter_mm"] is not None) else r_body) + r_offset
        return _dda_ray_segments_idx(
            native_bone, void,
            px0 + r_use * dx_r, py0 + r_use * dy_r, pz0 + r_use * dz_r,
            ax_i, ay_i, az_i, length,
        )

    # 1. Dựng lưới phương vị chuẩn (n_angles) & lưới phương vị Nyquist mặt ngoài (±30° không điểm mù)
    angles_rad = [(2.0 * math.pi * float(a)) / float(n_ang) for a in range(n_ang)]
    radial_dirs_idx = [_dir_idx(th) for th in angles_rad]

    # Khoảng bước voxel hiệu dụng theo phương ngang (mặt phẳng (e_b, e_m)) và theo trục implant (u_ax)
    lat_rate = max(
        math.hypot(ebx, eby, ebz),
        math.hypot(emx, emy, emz),
        math.hypot(0.7071067811865475 * (ebx + emx), 0.7071067811865475 * (eby + emy), 0.7071067811865475 * (ebz + emz)),
        math.hypot(0.7071067811865475 * (ebx - emx), 0.7071067811865475 * (eby - emy), 0.7071067811865475 * (ebz - emz)),
        1e-6,
    )
    lat_sp_mm = max(min_sp, 1.0 / lat_rate)
    ax_rate = max(math.hypot(ax_i, ay_i, az_i), 1e-6)
    ax_sp_mm = max(min_sp, 1.0 / ax_rate)

    # Phương vị mặt ngoài ±30°: đảm bảo bước cung <= 0.5*lat_sp tại bán kính ngoài cùng r_max + probe_max
    r_max_outer = max(r_body, r_collar) + probe_max

    def _nyquist_arc_thetas(arc_rad: float, n_cap: int) -> List[float]:
        n_nyq = min(n_cap, max(3, int(math.ceil((arc_rad * r_max_outer) / max(0.5 * lat_sp_mm, 1e-3))) + 1))
        if n_nyq % 2 == 0:
            n_nyq += 1
        raw = [-0.5 * arc_rad + arc_rad * (float(k) / float(n_nyq - 1)) for k in range(n_nyq)]
        cos_half = math.cos(0.5 * arc_rad) - 1e-12
        for th in angles_rad:
            if math.cos(th) >= cos_half:
                raw.append(th if th <= math.pi else th - 2.0 * math.pi)
        raw.sort()
        out: List[float] = [raw[0]]
        for th in raw[1:]:
            if th - out[-1] > 1e-9:
                out.append(th)
        return out

    # Cung khoảng hở nhảy/đánh dấu hốc nhổ giữ nguyên ±30° quanh +buccal_dir (định nghĩa jumping gap mặt ngoài).
    buccal_arc_rad = math.radians(60.0)
    buccal_thetas: List[float] = _nyquist_arc_thetas(buccal_arc_rad, 1025)
    buccal_dirs_idx = [_dir_idx(th) for th in buccal_thetas]
    # Wave20 SE-1: bề dày bản xương ngoài lấy mẫu trọn nửa mặt ngoài ±90° (cung ±30° cũ bỏ mù 30°–90°, hở
    # bản xương toàn bề dày tại 45° vẫn PASS). Tập tia plate là hợp (±30° cũ) ∪ (±90° Nyquist, <= 3073 tia)
    # nên min_buccal_plate chỉ có thể giảm (an toàn); gap/void chỉ lấy từ tia ±30° cũ (cờ in_gap_arc=True).
    plate_arc_rad = math.pi
    plate_rays: List[Tuple[Tuple[float, float, float], bool]] = [(d_idx, True) for d_idx in buccal_dirs_idx]
    g_ptr = 0
    for th in _nyquist_arc_thetas(plate_arc_rad, 3073):
        while g_ptr < len(buccal_thetas) and buccal_thetas[g_ptr] < th - 1e-9:
            g_ptr += 1
        if g_ptr < len(buccal_thetas) and abs(buccal_thetas[g_ptr] - th) <= 1e-9:
            continue
        plate_rays.append((_dir_idx(th), False))

    # 2. Truy vết liên tục theo trục (z in [0, L]) tại n_angles phương vị + tia phụ vùng cận mặt ngoài (+0.5*min_sp)
    axial_segs_per_angle: List[List[Tuple[float, float, bool, bool, bool]]] = []
    buccal_companion_segs: List[List[Tuple[float, float, bool, bool, bool]]] = []
    breakpoints: List[float] = [0.0, length]
    if 0.0 < collar_h < length:
        breakpoints.append(collar_h)

    has_stepped_collar = (collar_h > 1e-9) and (abs(r_collar - r_body) > 1e-12) and (collar_h < length - 1e-9)
    for dx_r, dy_r, dz_r in radial_dirs_idx:
        combined = _trace_axial_at_offset(dx_r, dy_r, dz_r, surf_nudge)
        axial_segs_per_angle.append(combined)
        for t0, t1, _, _, _ in combined:
            breakpoints.append(t0)
            breakpoints.append(t1)

    for dx_r, dy_r, dz_r in buccal_dirs_idx:
        comp_segs = _trace_axial_at_offset(dx_r, dy_r, dz_r, sliver_tol)
        buccal_companion_segs.append(comp_segs)
        for t0, t1, _, is_v, _ in comp_segs:
            if is_v:
                breakpoints.append(t0)
                breakpoints.append(t1)

    # Khử trùng mốc trục trong dung sai 1e-11 mm để dựng lưới phân mảnh liên tục chính xác
    breakpoints.sort()
    uniq_bp: List[float] = [breakpoints[0]]
    for bp in breakpoints[1:]:
        if bp - uniq_bp[-1] > 1e-11:
            uniq_bp.append(bp)
    if uniq_bp[-1] < length - 1e-11:
        uniq_bp.append(length)
    else:
        uniq_bp[-1] = length

    n_intervals = len(uniq_bp) - 1
    interval_native_counts = [0] * n_intervals
    interval_has_void = [False] * n_intervals
    for segs in axial_segs_per_angle:
        s_idx = 0
        n_segs = len(segs)
        for m_i in range(n_intervals):
            z_mid = 0.5 * (uniq_bp[m_i] + uniq_bp[m_i + 1])
            while s_idx < n_segs and segs[s_idx][1] < z_mid - 1e-12:
                s_idx += 1
            if s_idx < n_segs and segs[s_idx][0] <= z_mid + 1e-12 <= segs[s_idx][1] + 2e-12:
                _, _, _, is_v, is_n = segs[s_idx]
                if is_n:
                    interval_native_counts[m_i] += 1
                if is_v:
                    interval_has_void[m_i] = True

    # Tia phụ cận mặt ngoài (+0.5*min_sp): chỉ đánh dấu khoảng hốc nhổ khi lát xương bản địa trước hốc mỏng <= 0.5*min_sp
    for segs in buccal_companion_segs:
        s_idx = 0
        n_segs = len(segs)
        for m_i in range(n_intervals):
            if interval_has_void[m_i]:
                continue
            z_mid = 0.5 * (uniq_bp[m_i] + uniq_bp[m_i + 1])
            while s_idx < n_segs and segs[s_idx][1] < z_mid - 1e-12:
                s_idx += 1
            if s_idx < n_segs and segs[s_idx][0] <= z_mid + 1e-12 <= segs[s_idx][1] + 2e-12:
                if segs[s_idx][3]:
                    interval_has_void[m_i] = True

    def _radius_at_z(z_val: float) -> float:
        if collar_h > 0.0 and z_val < collar_h:
            return r_collar
        return r_body

    # 3. Tia hướng tâm mặt ngoài/môi (gap ±30°, plate ±90° — Wave20 SE-1; Nyquist cả phương vị lẫn chiều trục)
    n_grid_depths = max(n_dep, min(4096, int(math.ceil(2.0 * length / max(ax_sp_mm, 1e-3)))))
    depth_stations: List[float] = [((float(k) + 0.5) / float(n_grid_depths)) * length for k in range(n_grid_depths)]
    for m_i in range(n_intervals):
        if uniq_bp[m_i + 1] - uniq_bp[m_i] > 1e-5:
            depth_stations.append(0.5 * (uniq_bp[m_i] + uniq_bp[m_i + 1]))
    depth_stations.sort()
    dedup_depths: List[float] = [depth_stations[0]]
    for z_s in depth_stations[1:]:
        if z_s - dedup_depths[-1] > 1e-6:
            dedup_depths.append(z_s)

    max_jumping_gap = 0.0
    min_buccal_plate = probe_max
    interval_ptr = 0
    for z_s in dedup_depths:
        while interval_ptr + 1 < n_intervals and uniq_bp[interval_ptr + 1] <= z_s:
            interval_ptr += 1
        r_s = _radius_at_z(z_s)
        cx = px0 + z_s * ax_i
        cy = py0 + z_s * ay_i
        cz = pz0 + z_s * az_i
        depth_hit_void = False
        for (dx_r, dy_r, dz_r), in_gap_arc in plate_rays:
            segs = _dda_ray_segments_idx(
                native_bone, void,
                cx + r_s * dx_r, cy + r_s * dy_r, cz + r_s * dz_r,
                dx_r, dy_r, dz_r, probe_max,
            )
            gap_mm, plate_mm, ray_void = _measure_buccal_ray_gap_and_plate(segs, probe_max, sliver_tol)
            if plate_mm < min_buccal_plate:
                min_buccal_plate = plate_mm
            if not in_gap_arc:
                continue
            if gap_mm > max_jumping_gap:
                max_jumping_gap = gap_mm
            if ray_void:
                depth_hit_void = True
        if depth_hit_void and (uniq_bp[interval_ptr] + 1e-9 < z_s < uniq_bp[interval_ptr + 1] - 1e-9):
            interval_has_void[interval_ptr] = True

    # Phần chóp nằm phía chóp của đáy hốc nhổ chạm/cận bề mặt implant (0 socket void)
    last_void_idx = -1
    for m_i in range(n_intervals):
        if interval_has_void[m_i]:
            last_void_idx = m_i
    start_apical_idx = last_void_idx + 1

    min_deg = float(td["min_circumferential_contact_deg"])
    apical_terms: List[float] = []
    for m_i in range(start_apical_idx, n_intervals):
        contact_deg = 360.0 * (float(interval_native_counts[m_i]) / float(n_ang))
        if (not interval_has_void[m_i]) and (contact_deg + 1e-9 >= min_deg):
            apical_terms.append(uniq_bp[m_i + 1] - uniq_bp[m_i])
    apical_engagement_mm = min(length, max(0.0, _snap_ulp(_safe_fsum(apical_terms, "apical_engagement_mm"))))

    # 4. Tỉ lệ diện tích tiếp xúc xương bản địa mặt khẩu cái/lưỡi (cung ±45° quanh -buccal_dir_lps)
    cos45 = math.cos(math.radians(45.0)) - 1e-12
    palatal_indices = [a for a, th in enumerate(angles_rad) if (-math.cos(th)) >= cos45]
    if not palatal_indices:
        raise SocketEngagementError("Không tìm thấy tia lấy mẫu trong cung khẩu cái ±45°")

    palatal_num_terms: List[float] = []
    palatal_den_terms: List[float] = []
    for a in palatal_indices:
        for t0, t1, _, _, is_n in axial_segs_per_angle[a]:
            seg_dz = max(0.0, t1 - t0)
            if seg_dz <= 0.0:
                continue
            r_mid = _radius_at_z(0.5 * (t0 + t1))
            area_w = r_mid * seg_dz
            palatal_den_terms.append(area_w)
            if is_n:
                palatal_num_terms.append(area_w)
    pal_den = _safe_fsum(palatal_den_terms, "palatal_area_den")
    pal_num = _safe_fsum(palatal_num_terms, "palatal_area_num")
    palatal_engagement_fraction = min(1.0, max(0.0, _snap_ulp(pal_num / pal_den))) if pal_den > 0.0 else 0.0

    # Đảm bảo tính nhất quán đại số sau khử nhiễu ULP SE(3) 1000 mm
    max_jumping_gap = min(probe_max, max(0.0, _snap_ulp(max_jumping_gap)))
    min_buccal_plate = _snap_ulp(min_buccal_plate)
    min_buccal_plate = min(probe_max - max_jumping_gap, max(0.0, min_buccal_plate)) if (max_jumping_gap + min_buccal_plate > probe_max) else max(0.0, min_buccal_plate)

    # 5. Kiểm tra xuyên vỏ chóp trên xương bản địa chuẩn hóa (native_bone = bone & ~void)
    z_apex_eval = max(0.0, length - 1e-5 * min_sp)
    r_apex = _radius_at_z(z_apex_eval)
    acx = px0 + z_apex_eval * ax_i
    acy = py0 + z_apex_eval * ay_i
    acz = pz0 + z_apex_eval * az_i
    apex_fenestration = not _sample_point_in_native_idx(native_bone, acx, acy, acz)
    if not apex_fenestration:
        r_probe_apex = max(0.0, r_apex - 1e-5 * min_sp)
        for dx_r, dy_r, dz_r in radial_dirs_idx:
            if not _sample_point_in_native_idx(
                native_bone,
                acx + r_probe_apex * dx_r,
                acy + r_probe_apex * dy_r,
                acz + r_probe_apex * dz_r,
            ):
                apex_fenestration = True
                break

    graft_recommended = max_jumping_gap > float(td["max_ungrafted_jumping_gap_mm"]) + _BOUNDARY_EPS
    status, passed, reasons = _expected_status_and_reasons(
        bone_geometry_certified=bone_geometry_certified,
        apical_engagement_mm=apical_engagement_mm,
        buccal_jumping_gap_mm=max_jumping_gap,
        min_buccal_plate_mm=min_buccal_plate,
        palatal_engagement_fraction=palatal_engagement_fraction,
        apex_fenestration_detected=apex_fenestration,
        thresholds=thresholds,
    )

    return ImmediateSocketEngagementQC(
        site_id=sd["site_id"],
        implant_diameter_mm=float(diam),
        implant_length_mm=float(length),
        probe_max_mm=float(probe_max),
        n_angles=int(n_ang),
        n_depths=int(n_dep),
        apical_engagement_mm=float(apical_engagement_mm),
        buccal_jumping_gap_mm=float(max_jumping_gap),
        min_buccal_plate_mm=float(min_buccal_plate),
        palatal_engagement_fraction=float(palatal_engagement_fraction),
        graft_recommended_for_jumping_gap=bool(graft_recommended),
        apex_fenestration_detected=bool(apex_fenestration),
        bone_geometry_certified=bool(bone_geometry_certified),
        thresholds=thresholds,
        status=status,
        passed=bool(passed),
        failure_reasons=reasons,
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
    )
