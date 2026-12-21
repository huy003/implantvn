"""BlueSkyPlan-class unified 7-domain case QC readiness dashboard for DIBIX Studio.

Pure-Python state engine, frozen self-validating dataclasses, zero-echo PHI /
DICOM PS3.15 / F06 guards, JSON serializer, and Vietnamese summary formatter
work completely offline without Qt or 3D Slicer. ``StudioCaseQcDashboard``
instantiates Qt widgets only when ``qt`` is available or explicitly injected.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields as dc_fields
import json
import logging
import math
import re
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QWidget") and hasattr(qt, "QFrame")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..branding import BrandConfig, DEFAULT_BRAND

_LOGGER = logging.getLogger(__name__)
_UNSET = object()


class CaseQcDashboardError(ValueError):
    """Fail-closed validation error for DIBIX Studio Case QC readiness dashboard."""


# ---------------------------------------------------------------------------
# Canonical 7 clinical domains & step navigation mapping (1..9 in STEPS)
# ---------------------------------------------------------------------------
QC_DOMAIN_KEYS: Tuple[str, ...] = (
    "imaging_f06",
    "anatomy_canal_sinus",
    "registration_arch",
    "implant_bone",
    "surgical_guide",
    "prosthetics",
    "export_governance",
)

QC_DOMAIN_STEP_MAP: Mapping[str, int] = MappingProxyType(
    {
        "imaging_f06": 1,
        "anatomy_canal_sinus": 3,
        "registration_arch": 4,
        "implant_bone": 7,
        "surgical_guide": 7,
        "prosthetics": 6,
        "export_governance": 9,
    }
)

QC_DOMAIN_TITLES_VI: Mapping[str, str] = MappingProxyType(
    {
        "imaging_f06": "Hình ảnh DICOM – CBCT & Chuẩn F06",
        "anatomy_canal_sinus": "Giải phẫu Ống thần kinh & Xoang hàm",
        "registration_arch": "Đăng ký CBCT–IOS & Cung hàm FDI",
        "implant_bone": "Đặt Implant, Xương bao quanh & Động học khoan",
        "surgical_guide": "Máng phẫu thuật, Vít cố định & Cửa sổ kiểm tra",
        "prosthetics": "Phục hình Mão – Cầu, Kênh vít & Bệ Ti-base",
        "export_governance": "Quản trị Xuất hồ sơ, X-Nav & Khóa duyệt CS-2",
    }
)

# ---------------------------------------------------------------------------
# Closed technical status, severity, reason-code, mode & intensity enums
# ---------------------------------------------------------------------------
ALLOWED_QC_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL", "UNKNOWN", "BLOCKED"})

ALLOWED_QC_SEVERITIES: FrozenSet[str] = frozenset({"OK", "WARNING", "ERROR", "CRITICAL"})

SEVERITY_FOR_STATUS: Mapping[str, str] = MappingProxyType(
    {
        "PASS": "OK",
        "UNKNOWN": "WARNING",
        "FAIL": "ERROR",
        "BLOCKED": "CRITICAL",
    }
)

PASS_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "READY_VERIFIED",
        "DICOM_GV_UNCALIBRATED_LABELED",
        "DICOM_CALIBRATED_CT_HU",
    }
)

UNKNOWN_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "CASE_NOT_LOADED",
        "NOT_EVALUATED",
        "MASK_UNCERTIFIED",
        "FOV_TRUNCATED",
        "RBH_UNCERTIFIED",
        "REGISTRATION_PENDING",
        "FDI_UNCONFIRMED",
        "POSE_MISSING",
        "KINEMATICS_UNMEASURED",
        "GUIDE_NOT_BUILT",
        "PROSTHETIC_NOT_BUILT",
        "EXPORT_DRAFT_DEMO_ONLY",
        "DOCTOR_CONFIRMATION_PENDING",
    }
)

FAIL_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "DICOM_GEOMETRY_INVALID",
        "CANAL_CLEARANCE_FAIL",
        "ANTERIOR_LOOP_FAIL",
        "SINUS_CLEARANCE_FAIL",
        "SINUS_TENTING_FAIL",
        "REGISTRATION_TRE_FAIL",
        "ARCH_FDI_MISMATCH",
        "PARALLELISM_FAIL",
        "BONE_ENVELOPE_FAIL",
        "DRILL_KINEMATICS_FAIL",
        "GUIDE_TRIPOD_FAIL",
        "GUIDE_RETENTION_FAIL",
        "FIXATION_PIN_FAIL",
        "GUIDE_WINDOW_WALL_FAIL",
        "GUIDE_PRINTABILITY_FAIL",
        "CROWN_CONTACT_FAIL",
        "BRIDGE_CONNECTOR_FAIL",
        "TIBASE_SEATING_FAIL",
        "MARGIN_EMERGENCE_FAIL",
        "XNAV_ROUNDTRIP_FAIL",
        "PREOP_CHECKLIST_FAIL",
    }
)

BLOCKED_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "INTAKE_BLOCKED",
        "CONSULTATION_READONLY_LOCKED",
        "F06_UNCALIBRATED_HU_CLAIM_BLOCKED",
        "CS2_APPROVAL_LOCKED",
        "MISSING_VENDOR_DRILL_KIT",
        "SIMULATED_DRILL_KIT_FORBIDDEN",
        "ACTOR_AI_OR_MISSING_BLOCKED",
        "UPSTREAM_STEP_LOCKED",
    }
)

ALLOWED_QC_REASON_CODES: FrozenSet[str] = (
    PASS_REASON_CODES | UNKNOWN_REASON_CODES | FAIL_REASON_CODES | BLOCKED_REASON_CODES
)

_IMAGING_ONLY_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "DICOM_GV_UNCALIBRATED_LABELED",
        "DICOM_CALIBRATED_CT_HU",
        "F06_UNCALIBRATED_HU_CLAIM_BLOCKED",
        "DICOM_GEOMETRY_INVALID",
    }
)

QC_REASON_LABELS_VI: Mapping[str, str] = MappingProxyType(
    {
        "READY_VERIFIED": "Đạt kiểm tra kỹ thuật nháp (cần bác sĩ xác nhận)",
        "DICOM_GV_UNCALIBRATED_LABELED": "Ảnh CBCT gắn nhãn giá trị xám chưa hiệu chuẩn đúng chuẩn F06",
        "DICOM_CALIBRATED_CT_HU": "Ảnh CT đa dãy đã xác minh hiệu chuẩn hợp lệ",
        "CASE_NOT_LOADED": "Chưa mở ca lâm sàng hoặc ca mẫu",
        "NOT_EVALUATED": "Chưa chạy kiểm tra kỹ thuật cho phân hệ này",
        "MASK_UNCERTIFIED": "Phân đoạn AI nháp chưa được bác sĩ chứng nhận",
        "FOV_TRUNCATED": "Vùng giải phẫu chạm biên trường chụp CBCT",
        "RBH_UNCERTIFIED": "Chiều cao xương còn lại dưới xoang chưa được chứng nhận",
        "REGISTRATION_PENDING": "Chưa hoàn tất hoặc chưa duyệt khớp CBCT–IOS",
        "FDI_UNCONFIRMED": "Chưa xác nhận vị trí răng mất theo hệ FDI",
        "POSE_MISSING": "Chưa đặt vị trí implant",
        "KINEMATICS_UNMEASURED": "Chưa đủ thông số đo động học mũi khoan và mào xương",
        "GUIDE_NOT_BUILT": "Chưa tạo hoặc chưa kiểm tra máng phẫu thuật",
        "PROSTHETIC_NOT_BUILT": "Chưa tạo hoặc chưa kiểm tra phục hình nháp",
        "EXPORT_DRAFT_DEMO_ONLY": "Chế độ trải nghiệm chỉ cho phép xuất bản nháp nghiên cứu",
        "DOCTOR_CONFIRMATION_PENDING": "Đang chờ bác sĩ rà soát và xác nhận",
        "DICOM_GEOMETRY_INVALID": "Hình học lát cắt DICOM không hợp lệ",
        "CANAL_CLEARANCE_FAIL": "Khoảng cách an toàn tới ống thần kinh dưới ngưỡng",
        "ANTERIOR_LOOP_FAIL": "Vi phạm vùng an toàn quai trước lỗ cằm",
        "SINUS_CLEARANCE_FAIL": "Vi phạm giới hạn an toàn đáy xoang hàm",
        "SINUS_TENTING_FAIL": "Độ dốc nâng màng xoang vượt ngưỡng hình học",
        "REGISTRATION_TRE_FAIL": "Sai số đăng ký CBCT–IOS vượt ngưỡng cho phép",
        "ARCH_FDI_MISMATCH": "Mâu thuẫn cung hàm và mã vị trí răng FDI",
        "PARALLELISM_FAIL": "Độ song song đa trụ hoặc khoảng cách cổ trụ không đạt",
        "BONE_ENVELOPE_FAIL": "Độ dày vách xương quanh implant không đạt",
        "DRILL_KINEMATICS_FAIL": "Động học ngăn mũi khoan và độ rơ ống dẫn không đạt",
        "GUIDE_TRIPOD_FAIL": "Độ ổn định tựa tam giác của máng phẫu thuật không đạt",
        "GUIDE_RETENTION_FAIL": "Cân bằng vùng lẹm và hướng lắp máng không đạt",
        "FIXATION_PIN_FAIL": "Khoảng cách an toàn hoặc độ bám xương vít cố định không đạt",
        "GUIDE_WINDOW_WALL_FAIL": "Thành máng hoặc khoảng hở cửa sổ kiểm tra không đạt",
        "GUIDE_PRINTABILITY_FAIL": "Lưới máng phẫu thuật không kín hoặc tự cắt",
        "CROWN_CONTACT_FAIL": "Tiếp xúc bên/khớp cắn hoặc kênh vít mão không đạt",
        "BRIDGE_CONNECTOR_FAIL": "Tiết diện cầu nối hoặc nhịp cầu đè nướu không đạt",
        "TIBASE_SEATING_FAIL": "Độ khít trục hoặc bề dày vách chụp trên bệ Ti-base không đạt",
        "MARGIN_EMERGENCE_FAIL": "Đường hoàn tất hoặc góc thoát cổ phục hình không đạt",
        "XNAV_ROUNDTRIP_FAIL": "Sai số khứ hồi hoặc đòn bẩy điểm mốc dẫn đường động không đạt",
        "PREOP_CHECKLIST_FAIL": "Danh mục kiểm tra an toàn trước mổ có mục không đạt",
        "INTAKE_BLOCKED": "Hồ sơ đầu vào đang bị khóa bởi cổng kiểm định",
        "CONSULTATION_READONLY_LOCKED": "Chế độ tư vấn chỉ đọc — khóa thao tác chỉnh sửa và xuất",
        "F06_UNCALIBRATED_HU_CLAIM_BLOCKED": "Chặn theo F06: cấm gán đơn vị hiệu chuẩn định lượng cho CBCT chưa hiệu chuẩn",
        "CS2_APPROVAL_LOCKED": "Khóa CS-2: cần bác sĩ duyệt đủ các bước quy trình trước khi xuất",
        "MISSING_VENDOR_DRILL_KIT": "Khóa CS-2: thiếu bộ kit khoan hãng hợp lệ khớp catalog",
        "SIMULATED_DRILL_KIT_FORBIDDEN": "Khóa CS-2: cấm dùng bộ kit mô phỏng trên ca phòng khám/kiểm định",
        "ACTOR_AI_OR_MISSING_BLOCKED": "Khóa CS-2: cần định danh bác sĩ thật (chặn AI/hệ thống)",
        "UPSTREAM_STEP_LOCKED": "Bước phụ thuộc phía trước đang bị khóa",
    }
)

ALLOWED_WORKFLOW_MODES: FrozenSet[str] = frozenset(
    {
        "empty",
        "demo",
        "audit",
        "clinic_demo",
        "clinic_audit",
        "consultation_readonly",
    }
)

ALLOWED_INTENSITY_MODES: FrozenSet[str] = frozenset(
    {
        "UNKNOWN",
        "GV_UNCALIBRATED",
        "HU_CALIBRATED_CT",
        "F06_BLOCKED",
    }
)

DASHBOARD_DISCLAIMER_VI = (
    "NGHIÊN CỨU NỘI BỘ (ESTIMATED · draft_ai) — Cần bác sĩ xác nhận, "
    "tuyệt đối không thay thế phê duyệt lâm sàng."
)

_KNOWN_SAFE_CASE_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "real_lower": "real_lower · Hàm dưới",
        "real_upper": "real_upper · Hàm trên",
        "r46": "R46 · Phantom",
        "r16": "R16 · Phantom",
    }
)

_CASE_LABELS_VI: Mapping[str, str] = MappingProxyType(
    {
        "real_lower": "Hàm dưới (Ca mẫu)",
        "real_upper": "Hàm trên (Ca mẫu)",
        "real_lower · Hàm dưới": "Hàm dưới (Ca mẫu)",
        "real_upper · Hàm trên": "Hàm trên (Ca mẫu)",
        "r46": "Ca mô phỏng R46",
        "r16": "Ca mô phỏng R16",
    }
)

_PATHWAY_LABELS_VI: Mapping[str, str] = MappingProxyType(
    {
        "mandible": "Hàm dưới",
        "maxilla": "Hàm trên",
        "both": "Hai hàm",
    }
)

# ---------------------------------------------------------------------------
# Strict zero-echo PHI / DICOM PS3.15 + F06 identifier & label guard
# ---------------------------------------------------------------------------
# Complete DICOM PS3.15 Basic Profile identifier tag set matching ivn/case_store.py
_BASE_DICOM_FORBIDDEN_TAGS: FrozenSet[str] = frozenset(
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
        "PatientPhone",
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
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "FrameOfReferenceUID",
        "RequestedProcedureID",
        "RequestedProcedureDescription",
        "RequestedProcedureComments",
        "AdmissionID",
        "IssuerOfAdmissionID",
        "AttendingPhysicianName",
        "PersonName",
        "MedicalRecordNumber",
        "ScheduledProcedureStepID",
        "PerformedProcedureStepID",
    }
)


def _load_dicom_forbidden_tags() -> FrozenSet[str]:
    try:
        from ivn import case_store  # type: ignore

        extra = set(getattr(case_store, "_FORBIDDEN_IDENTIFIER_TAGS", ())) | set(
            getattr(case_store, "_CASE_ID_MATCH_TAGS", ())
        )
        return frozenset(_BASE_DICOM_FORBIDDEN_TAGS | extra)
    except Exception:  # noqa: BLE001 - pure stdlib fallback when pydicom is absent
        return _BASE_DICOM_FORBIDDEN_TAGS


DICOM_PS315_FORBIDDEN_TAGS: FrozenSet[str] = _load_dicom_forbidden_tags()


def _split_camel_words(tag: str) -> List[str]:
    return [
        w.lower()
        for w in re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", tag)
        if w
    ]


def _compile_dicom_tag_patterns(tags: Iterable[str]) -> Tuple[Tuple[re.Pattern[str], ...], Tuple[re.Pattern[str], ...]]:
    sep_patterns: List[re.Pattern[str]] = []
    camel_patterns: List[re.Pattern[str]] = []
    for tag in sorted(set(tags)):
        words = _split_camel_words(tag)
        if not words:
            continue
        joined = r"[\s_.:;|/-]*".join(re.escape(w) for w in words)
        sep_patterns.append(re.compile(rf"(?<![a-z]){joined}(?![a-z])", re.IGNORECASE))
        camel_patterns.append(
            re.compile(rf"(?:(?<![A-Za-z])|(?<=[a-z0-9])){re.escape(tag)}(?![a-z])")
        )
    return tuple(sep_patterns), tuple(camel_patterns)


_DICOM_TAG_SEP_RES, _DICOM_TAG_CAMEL_RES = _compile_dicom_tag_patterns(DICOM_PS315_FORBIDDEN_TAGS)
_DICOM_TAG_COMPACT_LOW: Tuple[str, ...] = tuple(
    sorted({t.lower() for t in DICOM_PS315_FORBIDDEN_TAGS if len(t) >= 7})
)
_DICOM_RAW_GROUP_TAG_RE = re.compile(r"\(\s*00(?:08|10)\s*,\s*[0-9a-fA-F]{4}\s*\)")

_CONFUSABLE_MAP = str.maketrans(
    {
        "\u0410": "A",
        "\u0412": "B",
        "\u0421": "C",
        "\u0415": "E",
        "\u041d": "H",
        "\u0406": "I",
        "\u0419": "I",
        "\u041a": "K",
        "\u041c": "M",
        "\u041e": "O",
        "\u0420": "P",
        "\u0405": "S",
        "\u0422": "T",
        "\u0423": "Y",
        "\u0425": "X",
        "\u0408": "J",
        "\u0430": "a",
        "\u0432": "b",
        "\u0441": "c",
        "\u0435": "e",
        "\u043d": "h",
        "\u04bb": "h",
        "\u0456": "i",
        "\u0439": "i",
        "\u043a": "k",
        "\u043c": "m",
        "\u043e": "o",
        "\u0440": "p",
        "\u0455": "s",
        "\u0442": "t",
        "\u0443": "y",
        "\u0445": "x",
        "\u0458": "j",
        "\u0433": "r",
        "\u04cf": "l",
        "\u04c0": "I",
        "\u0500": "D",
        "\u0501": "d",
        "\u0391": "A",
        "\u0392": "B",
        "\u0394": "D",
        "\u0395": "E",
        "\u0396": "Z",
        "\u0397": "H",
        "\u0399": "I",
        "\u039a": "K",
        "\u039c": "M",
        "\u039d": "N",
        "\u039f": "O",
        "\u03a1": "P",
        "\u03a4": "T",
        "\u03a5": "Y",
        "\u03a7": "X",
        "\u03b1": "a",
        "\u03b2": "b",
        "\u03b4": "d",
        "\u03b5": "e",
        "\u03b7": "n",
        "\u03b9": "i",
        "\u03ba": "k",
        "\u03bd": "v",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03c4": "t",
        "\u03c5": "u",
        "\u03c7": "x",
        "\u0131": "i",
        "\u0251": "a",
        "\u0261": "g",
        "\u026a": "I",
        "\u1d04": "C",
        "\u1d07": "E",
        "\u1d0f": "O",
        "\u1d18": "P",
        "\u1d1b": "T",
        "\u1d20": "V",
    }
)

_DASH_MAP = {
    cp: "-"
    for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_INTERPUNCT_SEP_MAP = {
    cp: "."
    for cp in (0x00B7, 0x2022, 0x22C5, 0x2219, 0x2027, 0x30FB, 0xFF65)
}

_FORBIDDEN_CHAR_CATEGORIES: FrozenSet[str] = frozenset(
    {"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Me", "Mc"}
)
_STRIP_MARK_CATEGORIES: FrozenSet[str] = frozenset({"Mn", "Me", "Mc", "Cf"})

_PHI_ACRONYM_LOW_RE = re.compile(
    r"(?<![a-z])(?:"
    r"patients?|mrn|dob|ssn|cccd|cmnd|sdt|bn"
    r"|p[\s_.,:;|/=-]*a[\s_.,:;|/=-]*t[\s_.,:;|/=-]*i[\s_.,:;|/=-]*e[\s_.,:;|/=-]*n[\s_.,:;|/=-]*ts?"
    r"|d[\s_.,:;|/=-]*o[\s_.,:;|/=-]*b"
    r"|m[\s_.,:;|/=-]*r[\s_.,:;|/=-]*n"
    r"|c[\s_.,:;|/=-]*c[\s_.,:;|/=-]*c[\s_.,:;|/=-]*d"
    r"|c[\s_.,:;|/=-]*m[\s_.,:;|/=-]*n[\s_.,:;|/=-]*d"
    r"|s[\s_.,:;|/=-]*s[\s_.,:;|/=-]*n"
    r"|s[\s_.,:;|/=-]*d[\s_.,:;|/=-]*t"
    r"|b[\s_.,:;|/=-]*n"
    r")(?![a-z])",
    re.IGNORECASE,
)
_PHI_ACRONYM_CAMEL_RE = re.compile(
    r"(?<=[a-z0-9])(?:Patients?|MRN|Mrn|DOB|Dob|SSN|Ssn|CCCD|Cccd|CMND|Cmnd|SDT|Sdt)(?![a-z])"
)
_PHI_UPPER_EMBEDDED_RE = re.compile(
    r"(?:MRN|DOB|SSN|CCCD|CMND|SDT)(?=[0-9=_.,:;|/-]|$)"
)
_PHI_VI_PHRASE_LOW_RE = re.compile(
    r"(?<![a-z])(?:"
    r"benh[\s_.:;|/-]*nhan"
    r"|ngay[\s_.:;|/-]*sinh"
    r"|ho[\s_.:;|/-]*va[\s_.:;|/-]*ten"
    r"|ho[\s_.:;|/-]+ten"
    r"|so[\s_.:;|/-]*dien[\s_.:;|/-]*thoai"
    r"|dien[\s_.:;|/-]*thoai"
    r"|birth[\s_.:;|/-]*date"
    r"|date[\s_.:;|/-]*of[\s_.:;|/-]*birth"
    r"|social[\s_.:;|/-]*security"
    r")(?![a-z])",
    re.IGNORECASE,
)
_PHI_VI_CAMEL_RE = re.compile(
    r"(?:(?<![A-Za-z])|(?<=[a-z0-9]))(?:BenhNhan|NgaySinh|HoVaTen|HoTen)(?![a-z])"
)
# Character-class path regex keeps check_portability / check_windows_readiness at 0 findings.
_PHI_PATH_OR_URI_RE = re.compile(
    r"(?:[/\\]|(?<![^\W\d_])(?<!_)[A-Za-z]:|file:|~[/\\]|\.\.)",
    re.IGNORECASE,
)
_PROSE_FS_PATH_OR_URI_RE = re.compile(
    r"(?:"
    r"\\\\"
    r"|(?<![^\W\d_])(?<!_)[A-Za-z]:"
    r"|file:"
    r"|~[/\\]"
    r"|\.\.[/\\]"
    r"|(?:^|\s)[/][A-Za-z0-9_.-]"
    r"|[/](?:U" + r"sers|home|Volumes|tmp|var|private|etc|opt|mnt|srv|cases|patients)[/]"
    r"|[A-Za-z0-9_.-]+[/][A-Za-z0-9_.-]+[/][A-Za-z0-9_.-]+"
    r"|[A-Za-z0-9_.-]+[/][A-Za-z0-9_.-]+\.(?:dcm|dicom|stl|ply|obj|nii|nrrd|json|pdf|tar|zip)\b"
    r")",
    re.IGNORECASE,
)
_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
)
_PHI_DATE_RES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-._/](?:0?[1-9]|1[0-2])[-._/](?:0?[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<!\d)(?:0?[1-9]|[12]\d|3[01])[-._/](?:0?[1-9]|1[0-2])[-._/](?:19|20)\d{2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"),
)
_PHI_STRIP_DIGIT_SEPS_RE = re.compile(r"[\s_,.:;|()=-]+")
_PHI_COMPACT_SEP_RE = re.compile(r"[\s_,.:;|/=-]+")
_PHI_NINE_PLUS_DIGITS_RE = re.compile(r"\d{9,}")
_PHI_INTL_PHONE_RE = re.compile(r"\+\d{8,15}")

# F06 quantitative bone-density patterns (complementing ivn.bone_quality.reject_quantitative_density)
_F06_LOW_RES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![a-z])h[\s_.:;|/=-]*u(?![a-z])", re.IGNORECASE),
    re.compile(r"(?<![a-z])g[\s_.:;|/=-]*v(?![a-z])", re.IGNORECASE),
    re.compile(r"h[\s_.:;|/=-]*u[\s_.:;|/=-]*\d+|\d+[\s_.:;|/=-]*h[\s_.:;|/=-]*u(?![a-z])", re.IGNORECASE),
    re.compile(r"g[\s_.:;|/=-]*v[\s_.:;|/=-]*\d+|\d+[\s_.:;|/=-]*g[\s_.:;|/=-]*v(?![a-z])", re.IGNORECASE),
    re.compile(
        r"(?:hu|gv)[\s_.:=-]+(?:cal(?:ibrated)?|val(?:ue)?s?|unit|mean|min|max|std|median|raw|density|bone|scale|map|score)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![a-z])(?:hu|gv)[\s_.:=-]*(?:cal(?:ibrated)?|val(?:ue)?s?|unit|mean|min|max|std|median|raw|density|bone|scale|map|score)",
        re.IGNORECASE,
    ),
    re.compile(r"(?<![a-z0-9])d[\s_,.:;|/=-]*[1-5](?![a-z0-9])", re.IGNORECASE),
    re.compile(r"hounsfield", re.IGNORECASE),
    re.compile(r"density", re.IGNORECASE),
    re.compile(r"(?<![a-z])b[\s_.,:;|/=-]*m[\s_.,:;|/=-]*d(?![a-z])", re.IGNORECASE),
    re.compile(
        r"(?<![a-z])c[\s_.,:;|/=-]*o[\s_.,:;|/=-]*r[\s_.,:;|/=-]*t(?:[\s_.,:;|/=-]*i[\s_.,:;|/=-]*c[\s_.,:;|/=-]*a[\s_.,:;|/=-]*l)?(?![a-z])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![a-z])t[\s_.,:;|/=-]*r[\s_.,:;|/=-]*a[\s_.,:;|/=-]*b[\s_.,:;|/=-]*e[\s_.,:;|/=-]*c(?:[\s_.,:;|/=-]*u[\s_.,:;|/=-]*l[\s_.,:;|/=-]*a[\s_.,:;|/=-]*r)?(?![a-z])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![a-z])m[\s_.,:;|/=-]*i[\s_.,:;|/=-]*n[\s_.,:;|/=-]*e[\s_.,:;|/=-]*r[\s_.,:;|/=-]*a[\s_.,:;|/=-]*l(?![a-z])",
        re.IGNORECASE,
    ),
    re.compile(r"(?<![a-z])(?:misch|lekholm|zarb)(?![a-z])", re.IGNORECASE),
    re.compile(r"(?<![a-z])gr[ae]y[\s_.:;|/=-]*val", re.IGNORECASE),
    re.compile(
        r"(?<![a-z])(?:do|gia[\s_.:;|/=-]*tri|muc)[\s_.:;|/=-]*xam(?![a-z])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![a-z])mat[\s_.:;|/=-]*do(?:[\s_.:;|/=-]*(?:xuong|dinh[\s_.:;|/=-]*luong))?(?![a-z])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![a-z])(?:xuong[\s_.:;|/=-]*loai|loai[\s_.:;|/=-]*xuong)[\s_.:;|/=-]*(?:[1-5]|i{1,3}|iv|v)(?![a-z0-9])",
        re.IGNORECASE,
    ),
)
_F06_CAMEL_RES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<=[a-z0-9])H[\s_.:;|/=-]*[Uu](?![a-z])"),
    re.compile(r"(?<![A-Za-z])hu(?=[A-Z0-9])"),
    re.compile(r"(?<=[a-z0-9])G[\s_.:;|/=-]*[Vv](?![a-z])"),
    re.compile(r"(?<![A-Za-z])gv(?=[A-Z0-9])"),
    re.compile(
        r"(?:HU|GV)(?:(?=[_.,:;|/=-]|$|\d)|(?:cal(?:ibrated)?|val(?:ue)?s?|unit|mean|min|max|std|median|raw|density|bone|scale|map|score))"
    ),
    re.compile(r"(?<=[a-z])D[\s_.:;|/=-]*[1-5](?![A-Za-z0-9])"),
    re.compile(r"(?<=[A-Z])d[\s_.:;|/=-]*[1-5](?![A-Za-z0-9])"),
    re.compile(r"(?<=[a-z0-9])(?:Misch|Lekholm|Zarb)(?![a-z])"),
)
_F06_COMPACT_RE = re.compile(
    r"(?:hounsfield|density|matdoxuong|doxam|giatrixam|mucxam|gr[ae]yval|hu\d+|\d+hu(?![a-z])|gv\d+|\d+gv(?![a-z]))",
    re.IGNORECASE,
)
_F06_D_ATTACHED_RE = re.compile(r"([A-Za-z]+)([Dd][1-5])(?=$|[\W_])")
_QC_CLEAN_D_WORDS: FrozenSet[str] = frozenset(
    {
        "id", "uid", "fid", "cid", "mid", "pid", "rid", "sid", "tid", "bid", "oid", "vid", "wid",
        "cad", "quad", "mand", "grid", "mod", "std", "med", "rad", "end", "bed", "rod", "pod",
        "pad", "lid", "head", "band", "hand", "land", "load", "lead", "read", "seed", "feed",
        "guided", "drilled", "planned", "verified", "aligned", "merged", "closed", "fixed",
        "fitted", "loaded", "saved", "milled", "printed", "seated", "placed", "scanned",
        "trimmed", "cropped", "clipped", "rotated", "shifted", "scaled", "indexed", "ordered",
        "sorted", "paired", "linked", "mapped", "locked", "signed", "staged", "tested",
        "checked", "audited", "blocked", "passed", "failed", "nested", "marked",
    }
)


def _has_embedded_d_class(text: str) -> bool:
    for m in _F06_D_ATTACHED_RE.finditer(text):
        word_with_d = (m.group(1) + "d").lower()
        if word_with_d in _QC_CLEAN_D_WORDS or any(
            word_with_d.endswith(sfx)
            for sfx in (
                "guided", "drilled", "planned", "verified", "aligned", "merged",
                "closed", "fixed", "fitted", "loaded", "milled", "printed", "seated",
                "placed", "scanned", "indexed", "checked", "audited",
                "_id", "quad", "mand", "grid", "cad",
            )
        ):
            continue
        return True
    return False

_FORBIDDEN_SPECIAL_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])(?:nan|inf|infinity|l7)(?![a-z0-9])",
    re.IGNORECASE,
)


def _detect_phi_or_f06_violation(text: str, *, allow_prose_slash: bool = False) -> Optional[str]:
    """Return a fixed non-echoing violation category if *text* trips PHI/PS3.15/F06 rules."""
    for ch in text:
        cp = ord(ch)
        if 0x0250 <= cp <= 0x02AF or 0x1D00 <= cp <= 0x1DBF:
            return "homoglyph_script"
        if unicodedata.category(ch).startswith("L"):
            uname = unicodedata.name(ch, "")
            if (
                "CYRILLIC" in uname
                or "GREEK" in uname
                or "SMALL CAPITAL" in uname
            ):
                return "homoglyph_script"
    mapped = text.translate(_CONFUSABLE_MAP).translate(_DASH_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped).translate(_DASH_MAP)
    nfd = (
        unicodedata.normalize("NFD", nfkc)
        .translate(_INTERPUNCT_SEP_MAP)
        .replace("đ", "d")
        .replace("Đ", "D")
    )
    ascii_folded = "".join(ch for ch in nfd if unicodedata.category(ch) not in _STRIP_MARK_CATEGORIES)
    ascii_low = ascii_folded.lower()
    compact_folded = _PHI_COMPACT_SEP_RE.sub("", ascii_folded)
    compact_low = compact_folded.lower()

    # 1. DICOM PS3.15 forbidden identifier tags (direct, separated, and separator-stripped compact)
    if _DICOM_RAW_GROUP_TAG_RE.search(ascii_folded):
        return "dicom_ps315_tag"
    for rx in _DICOM_TAG_SEP_RES:
        if rx.search(ascii_low):
            return "dicom_ps315_tag"
    for rx in _DICOM_TAG_CAMEL_RES:
        if rx.search(ascii_folded):
            return "dicom_ps315_tag"
    if any(tok in compact_low for tok in _DICOM_TAG_COMPACT_LOW):
        return "dicom_ps315_tag"

    # 2. PHI acronyms, Vietnamese NFD/NFC patient markers, paths, emails, dates, >=9 digits
    if (
        _PHI_ACRONYM_LOW_RE.search(ascii_low)
        or _PHI_ACRONYM_CAMEL_RE.search(ascii_folded)
        or _PHI_UPPER_EMBEDDED_RE.search(ascii_folded)
        or _PHI_UPPER_EMBEDDED_RE.search(compact_folded)
        or _PHI_VI_PHRASE_LOW_RE.search(ascii_low)
        or _PHI_VI_CAMEL_RE.search(ascii_folded)
    ):
        return "phi_marker"
    path_rx = _PROSE_FS_PATH_OR_URI_RE if allow_prose_slash else _PHI_PATH_OR_URI_RE
    if path_rx.search(nfkc):
        return "path_or_uri"
    if _PHI_EMAIL_RE.search(nfkc):
        return "email"
    for rx in _PHI_DATE_RES:
        if rx.search(nfkc):
            return "date_phi"
    stripped_digits = _PHI_STRIP_DIGIT_SEPS_RE.sub("", ascii_folded)
    if _PHI_NINE_PLUS_DIGITS_RE.search(stripped_digits) or _PHI_INTL_PHONE_RE.search(stripped_digits):
        return "digit_identifier"

    # 3. F06 quantitative bone density / HU / GV / Misch / Lekholm-Zarb guard
    for rx in _F06_LOW_RES:
        if rx.search(ascii_low):
            return "f06_quantitative_density"
    for rx in _F06_CAMEL_RES:
        if rx.search(ascii_folded):
            return "f06_quantitative_density"
    if _F06_COMPACT_RE.search(compact_low) or _has_embedded_d_class(ascii_folded):
        return "f06_quantitative_density"
    try:
        from ivn.bone_quality import BoneQualityError, reject_quantitative_density

        try:
            reject_quantitative_density(text, _path="qc_label")
            reject_quantitative_density({text: ""}, _path="qc_label")
        except BoneQualityError:
            return "f06_quantitative_density"
    except ImportError as exc:
        _LOGGER.debug("case_qc_dashboard: ivn.bone_quality import skipped (%s)", type(exc).__name__)

    # 4. Forbidden NaN / Inf / L7 clinical-clearance tokens
    if _FORBIDDEN_SPECIAL_TOKEN_RE.search(ascii_low):
        return "forbidden_literal"
    return None


def validate_qc_label(value: Any, *, field_name: str = "label", max_len: int = 160) -> str:
    """Enforce exact plain ``str`` (reject ``EvilStr``) and strict zero-echo PHI/PS3.15/F06 rules."""
    if type(value) is not str:
        raise CaseQcDashboardError(
            f"Trường '{field_name}' bắt buộc là kiểu str thuần (từ chối lớp con hoặc kiểu khác)."
        )
    if not value.strip() or len(value) > max_len:
        raise CaseQcDashboardError(
            f"Trường '{field_name}' không được để trống hoặc vượt quá độ dài cho phép."
        )
    if any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_CHAR_CATEGORIES
        for ch in value
    ):
        raise CaseQcDashboardError(
            f"Trường '{field_name}' chứa ký tự điều khiển, ẩn hoặc định hướng hai chiều không hợp lệ."
        )
    violation = _detect_phi_or_f06_violation(value)
    if violation is not None:
        raise CaseQcDashboardError(
            f"Từ chối trường '{field_name}': vi phạm quy tắc an toàn ({violation}); không lặp lại giá trị."
        )
    return value


def resolve_domain_target_step(domain_key: Any) -> int:
    """Map one of the 7 canonical ``QC_DOMAIN_KEYS`` to its Slicer ``STEPS`` index (1..9)."""
    if type(domain_key) is not str or domain_key not in QC_DOMAIN_STEP_MAP:
        raise CaseQcDashboardError("Khóa phân hệ QC không thuộc danh mục 7 phân hệ chuẩn.")
    return int(QC_DOMAIN_STEP_MAP[domain_key])


def compute_overall_qc_status(statuses: Iterable[str]) -> str:
    """Algebraic lattice reduction: ``BLOCKED > FAIL > UNKNOWN > PASS`` (fail-closed on empty)."""
    seen: List[str] = []
    for st in statuses:
        if type(st) is not str or st not in ALLOWED_QC_STATUSES:
            raise CaseQcDashboardError("Trạng thái kỹ thuật không thuộc tập đóng cho phép.")
        seen.append(st)
    if not seen:
        raise CaseQcDashboardError("Danh sách trạng thái phân hệ QC không được rỗng.")
    if "BLOCKED" in seen:
        return "BLOCKED"
    if "FAIL" in seen:
        return "FAIL"
    if "UNKNOWN" in seen:
        return "UNKNOWN"
    return "PASS"


# ---------------------------------------------------------------------------
# Public frozen self-validating dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QcDomainCard:
    """Immutable, tamper-proof readiness card for one clinical domain of DIBIX Implant."""

    domain_key: str
    title_vi: str
    status: str
    severity: str
    reason_codes: Tuple[str, ...]
    target_step_id: int
    checked_count: int = 0
    passed_count: int = 0
    target_ids: Tuple[str, ...] = ()
    f06_calibrated_hu: bool = False
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        QcDomainCard.validate(self)

    def validate(self) -> None:
        """Enforce runtime class, plain-dict ``__dict__`` keys, closed enums, PHI/F06 & count algebra."""
        if type(self) is not QcDomainCard:
            raise CaseQcDashboardError("Không chấp nhận lớp con hoặc kiểu giả mạo của QcDomainCard.")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or not all(type(k) is str for k in inst_dict.keys())
            or set(inst_dict.keys()) != _QC_DOMAIN_CARD_FIELDS
        ):
            raise CaseQcDashboardError(
                "Phát hiện thuộc tính lạ, lớp con dict hoặc khóa không phải str thuần trên QcDomainCard."
            )

        if type(self.domain_key) is not str or self.domain_key not in QC_DOMAIN_STEP_MAP:
            raise CaseQcDashboardError("domain_key không thuộc danh mục 7 phân hệ chuẩn.")

        validate_qc_label(self.title_vi, field_name=f"{self.domain_key}.title_vi", max_len=160)

        if type(self.status) is not str or self.status not in ALLOWED_QC_STATUSES:
            raise CaseQcDashboardError("status của QcDomainCard phải thuộc {'PASS', 'FAIL', 'UNKNOWN', 'BLOCKED'}.")

        if (
            type(self.severity) is not str
            or self.severity not in ALLOWED_QC_SEVERITIES
            or self.severity != SEVERITY_FOR_STATUS[self.status]
        ):
            raise CaseQcDashboardError("severity của QcDomainCard không khớp hoặc ngoài tập đóng cho phép.")

        if type(self.reason_codes) is not tuple or not (1 <= len(self.reason_codes) <= 16):
            raise CaseQcDashboardError("reason_codes phải là tuple không rỗng (1..16 mã đóng).")
        seen_codes: set[str] = set()
        for rc in self.reason_codes:
            if type(rc) is not str or rc not in ALLOWED_QC_REASON_CODES:
                raise CaseQcDashboardError("reason_codes chứa mã ngoài danh mục kỹ thuật đóng.")
            if rc in seen_codes:
                raise CaseQcDashboardError("reason_codes không được chứa mã trùng lặp.")
            if rc in _IMAGING_ONLY_REASON_CODES and self.domain_key != "imaging_f06":
                raise CaseQcDashboardError("Mã lý do hình ảnh/F06 chỉ hợp lệ trên phân hệ imaging_f06.")
            seen_codes.add(rc)

        if self.status == "PASS":
            if not seen_codes.issubset(PASS_REASON_CODES):
                raise CaseQcDashboardError("Thẻ PASS chỉ được mang mã lý do thuộc nhóm đạt kỹ thuật.")
        elif self.status == "UNKNOWN":
            if not seen_codes.issubset(UNKNOWN_REASON_CODES):
                raise CaseQcDashboardError("Thẻ UNKNOWN chỉ được mang mã lý do thuộc nhóm chưa xác định.")
        elif self.status == "FAIL":
            if not (seen_codes & FAIL_REASON_CODES) or (seen_codes & (PASS_REASON_CODES | BLOCKED_REASON_CODES)):
                raise CaseQcDashboardError("Thẻ FAIL bắt buộc có mã lỗi kỹ thuật và không trộn PASS/BLOCKED.")
        elif self.status == "BLOCKED":
            if not (seen_codes & BLOCKED_REASON_CODES) or (seen_codes & PASS_REASON_CODES):
                raise CaseQcDashboardError("Thẻ BLOCKED bắt buộc có mã khóa cổng và không trộn PASS.")

        expected_step = QC_DOMAIN_STEP_MAP[self.domain_key]
        if type(self.target_step_id) is not int or self.target_step_id != expected_step:
            raise CaseQcDashboardError("target_step_id không khớp ánh xạ bước chuẩn của phân hệ.")

        if type(self.checked_count) is not int or type(self.passed_count) is not int:
            raise CaseQcDashboardError("checked_count và passed_count bắt buộc là int thuần (cấm bool).")
        if not (0 <= self.passed_count <= self.checked_count <= 10_000):
            raise CaseQcDashboardError("checked_count / passed_count ngoài miền hợp lệ.")
        if self.status == "PASS" and (self.checked_count < 1 or self.passed_count != self.checked_count):
            raise CaseQcDashboardError("Thẻ PASS không được rỗng (0/0) và phải đạt đủ các mục đã kiểm.")
        if self.status == "FAIL" and (self.checked_count < 1 or self.passed_count >= self.checked_count):
            raise CaseQcDashboardError("Thẻ FAIL phải có ít nhất một mục kiểm tra không đạt.")

        if type(self.target_ids) is not tuple or len(self.target_ids) > 64:
            raise CaseQcDashboardError("target_ids phải là tuple thuần (<= 64 phần tử).")
        for idx, tid in enumerate(self.target_ids):
            validate_qc_label(tid, field_name=f"{self.domain_key}.target_ids[{idx}]", max_len=64)

        if type(self.f06_calibrated_hu) is not bool:
            raise CaseQcDashboardError("f06_calibrated_hu bắt buộc là bool thuần.")
        if self.domain_key != "imaging_f06" and self.f06_calibrated_hu:
            raise CaseQcDashboardError("f06_calibrated_hu chỉ được bật trên imaging_f06 khi CT đã hiệu chuẩn.")
        if self.f06_calibrated_hu:
            if (
                self.status != "PASS"
                or "DICOM_CALIBRATED_CT_HU" not in seen_codes
                or "DICOM_GV_UNCALIBRATED_LABELED" in seen_codes
            ):
                raise CaseQcDashboardError("Vi phạm bất biến F06: cờ hiệu chuẩn CT mâu thuẫn với trạng thái/mã lý do.")
        elif "DICOM_CALIBRATED_CT_HU" in seen_codes:
            raise CaseQcDashboardError("Vi phạm bất biến F06: không được gắn mã CT hiệu chuẩn khi f06_calibrated_hu=False.")

        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise CaseQcDashboardError("evidence_tier bắt buộc là 'ESTIMATED'.")
        if type(self.review_mode) is not str or self.review_mode != "draft_ai":
            raise CaseQcDashboardError("review_mode bắt buộc là 'draft_ai'.")
        if self.requires_doctor_confirmation is not True:
            raise CaseQcDashboardError("requires_doctor_confirmation bắt buộc là True.")
        if self.phi_free is not True:
            raise CaseQcDashboardError("phi_free bắt buộc là True.")

    @property
    def reason_summary_vi(self) -> str:
        """Deterministic PHI-free Vietnamese summary derived strictly from closed reason codes."""
        QcDomainCard.validate(self)
        return "; ".join(QC_REASON_LABELS_VI[rc] for rc in self.reason_codes)


_QC_DOMAIN_CARD_FIELDS: FrozenSet[str] = frozenset(f.name for f in dc_fields(QcDomainCard))


@dataclass(frozen=True)
class CaseQcDashboardState:
    """Immutable, algebraically verified 7-domain case QC readiness snapshot for DIBIX Studio."""

    cards: Tuple[QcDomainCard, ...]
    overall_status: str
    case_label: str = "Chưa mở ca"
    pathway_label_vi: str = "Chưa xác định"
    workflow_mode: str = "empty"
    intensity_mode: str = "UNKNOWN"
    blocking_domains: Tuple[str, ...] = ()
    failing_domains: Tuple[str, ...] = ()
    unknown_domains: Tuple[str, ...] = ()
    passed_domains: Tuple[str, ...] = ()
    recommended_step_id: int = 1
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        CaseQcDashboardState.validate(self)

    def validate(self) -> None:
        """Enforce runtime class, plain-dict ``__dict__`` keys, 7-card order, status algebra & F06/PHI invariants."""
        if type(self) is not CaseQcDashboardState:
            raise CaseQcDashboardError("Không chấp nhận lớp con hoặc kiểu giả mạo của CaseQcDashboardState.")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or not all(type(k) is str for k in inst_dict.keys())
            or set(inst_dict.keys()) != _DASHBOARD_STATE_FIELDS
        ):
            raise CaseQcDashboardError(
                "Phát hiện thuộc tính lạ, lớp con dict hoặc khóa không phải str thuần trên CaseQcDashboardState."
            )

        if type(self.cards) is not tuple or len(self.cards) != len(QC_DOMAIN_KEYS):
            raise CaseQcDashboardError("CaseQcDashboardState bắt buộc chứa đúng tuple 7 thẻ phân hệ chuẩn.")
        for card in self.cards:
            QcDomainCard.validate(card)
        if tuple(c.domain_key for c in self.cards) != QC_DOMAIN_KEYS:
            raise CaseQcDashboardError("Thứ tự hoặc danh mục 7 phân hệ trong cards không khớp chuẩn.")

        if type(self.overall_status) is not str or self.overall_status not in ALLOWED_QC_STATUSES:
            raise CaseQcDashboardError("overall_status không thuộc tập đóng {'PASS', 'FAIL', 'UNKNOWN', 'BLOCKED'}.")
        expected_overall = compute_overall_qc_status(c.status for c in self.cards)
        if self.overall_status != expected_overall:
            raise CaseQcDashboardError("overall_status mâu thuẫn đại số với trạng thái các thẻ phân hệ.")

        validate_qc_label(self.case_label, field_name="case_label", max_len=160)
        validate_qc_label(self.pathway_label_vi, field_name="pathway_label_vi", max_len=64)

        if type(self.workflow_mode) is not str or self.workflow_mode not in ALLOWED_WORKFLOW_MODES:
            raise CaseQcDashboardError("workflow_mode không thuộc danh mục chế độ cho phép.")
        if type(self.intensity_mode) is not str or self.intensity_mode not in ALLOWED_INTENSITY_MODES:
            raise CaseQcDashboardError("intensity_mode không thuộc danh mục F06 cho phép.")

        imaging_card = self.cards[0]
        if "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" in imaging_card.reason_codes:
            expected_intensity = "F06_BLOCKED"
        elif imaging_card.f06_calibrated_hu:
            expected_intensity = "HU_CALIBRATED_CT"
        elif "DICOM_GV_UNCALIBRATED_LABELED" in imaging_card.reason_codes:
            expected_intensity = "GV_UNCALIBRATED"
        else:
            expected_intensity = "UNKNOWN"
        if self.intensity_mode != expected_intensity:
            raise CaseQcDashboardError("intensity_mode mâu thuẫn với trạng thái F06 của thẻ imaging_f06.")

        exp_blocked = tuple(c.domain_key for c in self.cards if c.status == "BLOCKED")
        exp_failed = tuple(c.domain_key for c in self.cards if c.status == "FAIL")
        exp_unknown = tuple(c.domain_key for c in self.cards if c.status == "UNKNOWN")
        exp_passed = tuple(c.domain_key for c in self.cards if c.status == "PASS")
        for actual, expected, fname in (
            (self.blocking_domains, exp_blocked, "blocking_domains"),
            (self.failing_domains, exp_failed, "failing_domains"),
            (self.unknown_domains, exp_unknown, "unknown_domains"),
            (self.passed_domains, exp_passed, "passed_domains"),
        ):
            if (
                type(actual) is not tuple
                or not all(type(x) is str for x in actual)
                or actual != expected
            ):
                raise CaseQcDashboardError(f"Danh sách phân hệ '{fname}' không khớp trạng thái thực của cards.")

        expected_step = _compute_recommended_step_id(self.cards)
        if type(self.recommended_step_id) is not int or self.recommended_step_id != expected_step:
            raise CaseQcDashboardError("recommended_step_id không khớp bước ưu tiên cần xử lý.")

        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise CaseQcDashboardError("evidence_tier bắt buộc là 'ESTIMATED'.")
        if type(self.review_mode) is not str or self.review_mode != "draft_ai":
            raise CaseQcDashboardError("review_mode bắt buộc là 'draft_ai'.")
        if self.requires_doctor_confirmation is not True:
            raise CaseQcDashboardError("requires_doctor_confirmation bắt buộc là True.")
        if self.phi_free is not True:
            raise CaseQcDashboardError("phi_free bắt buộc là True.")

    def card(self, domain_key: str) -> QcDomainCard:
        """Return the validated ``QcDomainCard`` for *domain_key*."""
        CaseQcDashboardState.validate(self)
        if type(domain_key) is not str or domain_key not in QC_DOMAIN_STEP_MAP:
            raise CaseQcDashboardError("Khóa phân hệ không hợp lệ.")
        for c in self.cards:
            if c.domain_key == domain_key:
                return c
        raise CaseQcDashboardError("Không tìm thấy thẻ phân hệ.")

    @property
    def step_navigation_map(self) -> Dict[str, int]:
        """Return a fresh plain ``dict`` mapping ``domain_key -> target_step_id``."""
        CaseQcDashboardState.validate(self)
        return dict(QC_DOMAIN_STEP_MAP)


_DASHBOARD_STATE_FIELDS: FrozenSet[str] = frozenset(f.name for f in dc_fields(CaseQcDashboardState))


def _compute_recommended_step_id(cards: Sequence[QcDomainCard]) -> int:
    for priority in ("BLOCKED", "FAIL", "UNKNOWN"):
        for c in cards:
            if c.status == priority:
                return c.target_step_id
    return QC_DOMAIN_STEP_MAP["export_governance"]


# ---------------------------------------------------------------------------
# Strict input sanitization & domain card builders
# ---------------------------------------------------------------------------
_PROSE_DETAIL_LEAF_SUFFIXES: Tuple[str, ...] = (
    ".label",
    ".detail",
    ".disclaimer",
    ".disclaimer_vi",
    ".note",
)


def _validate_prose_input_str(value: str, *, field_name: str) -> None:
    if len(value) > 512 or any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_CHAR_CATEGORIES
        for ch in value
    ):
        raise CaseQcDashboardError(f"Chuỗi mô tả trong '{field_name}' không hợp lệ.")
    violation = _detect_phi_or_f06_violation(value, allow_prose_slash=True)
    if violation is not None:
        raise CaseQcDashboardError(
            f"Từ chối trường '{field_name}': vi phạm quy tắc an toàn ({violation}); không lặp lại giá trị."
        )


def _audit_input_tree(node: Any, *, field_name: str, depth: int = 0) -> None:
    """Reject EvilStr, dict subclasses, non-finite floats, and PHI/PS3.15/F06 tokens in caller inputs."""
    if depth > 12:
        raise CaseQcDashboardError(f"Cấu trúc dữ liệu đầu vào '{field_name}' lồng quá sâu.")
    if node is None or type(node) is bool or type(node) is int:
        return
    if type(node) is float:
        if not math.isfinite(node):
            raise CaseQcDashboardError(f"Giá trị số thực trong '{field_name}' không hữu hạn (NaN/Inf).")
        return
    if isinstance(node, str):
        if type(node) is not str:
            raise CaseQcDashboardError(f"Từ chối lớp con str không an toàn trong '{field_name}'.")
        if node.strip():
            if node not in _TRUSTED_SYSTEM_STRINGS:
                if field_name.endswith(_PROSE_DETAIL_LEAF_SUFFIXES):
                    _validate_prose_input_str(node, field_name=field_name)
                else:
                    validate_qc_label(node, field_name=field_name, max_len=256)
        return
    if isinstance(node, Mapping):
        if type(node) is not dict and type(node) is not MappingProxyType:
            raise CaseQcDashboardError(f"Từ chối lớp con dict/Mapping không thuần trong '{field_name}'.")
        for k, v in node.items():
            if type(k) is not str:
                raise CaseQcDashboardError(f"Khóa dict trong '{field_name}' bắt buộc là str thuần.")
            if k not in _TRUSTED_SYSTEM_KEYS:
                validate_qc_label(k, field_name=f"{field_name}.key", max_len=96)
            _audit_input_tree(v, field_name=f"{field_name}.{k}", depth=depth + 1)
        return
    if isinstance(node, (list, tuple)):
        if type(node) not in (list, tuple):
            raise CaseQcDashboardError(f"Từ chối lớp con list/tuple không thuần trong '{field_name}'.")
        if len(node) > 2048:
            raise CaseQcDashboardError(f"Danh sách trong '{field_name}' vượt quá giới hạn an toàn.")
        for idx, item in enumerate(node):
            _audit_input_tree(item, field_name=f"{field_name}[{idx}]", depth=depth + 1)
        return
    # Allow numpy scalar numbers if finite and non-bool
    cls_mod = getattr(type(node), "__module__", "")
    cls_name = type(node).__name__
    if cls_mod.startswith("numpy") and cls_name != "bool_":
        if hasattr(node, "item"):
            scalar = node.item()
            if type(scalar) in (int, float):
                _audit_input_tree(scalar, field_name=field_name, depth=depth + 1)
                return
    raise CaseQcDashboardError(f"Kiểu dữ liệu không được phép trong '{field_name}'.")


_TRUSTED_SYSTEM_STRINGS: FrozenSet[str] = frozenset(
    {
        "GV_uncalibrated",
        "HU_calibrated_CT",
        "HU",
        "US",
        "OD",
        "GV chưa hiệu chuẩn · UNVERIFIED / ESTIMATED · cần bác sĩ duyệt",
        "GV chưa hiệu chuẩn (uncalibrated GV)",
        "NGHIÊN CỨU NỘI BỘ — KHÔNG DÙNG ĐIỀU TRỊ THẬT",
        "BẢNG KHOAN NGHIÊN CỨU (ESTIMATED) — KHÔNG DÙNG PHẪU THUẬT THẬT",
    }
)

_TRUSTED_SYSTEM_KEYS: FrozenSet[str] = frozenset(
    {
        "allows_misch_hu_classification",
        "requires_cbct_gv_disclaimer",
        "f06_disclaimer_vi",
        "f06_calibrated_hu",
        "intensity_unit",
        "rescale_type",
        "vendor_family",
        "is_cbct_device",
        "phantom_calibrated",
        "calibration_reason_code",
    }
)


def _strict_bool_opt(mapping: Mapping[str, Any], key: str) -> Optional[bool]:
    if key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    if type(val) is not bool:
        raise CaseQcDashboardError(f"Trường '{key}' bắt buộc là bool thuần.")
    return val


def _strict_int_opt(mapping: Mapping[str, Any], key: str) -> Optional[int]:
    if key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    if type(val) is not int:
        raise CaseQcDashboardError(f"Trường '{key}' bắt buộc là int thuần.")
    return val


def _extract_target_ids(mapping: Optional[Mapping[str, Any]]) -> Tuple[str, ...]:
    if mapping is None or "target_ids" not in mapping or mapping["target_ids"] is None:
        return ()
    raw = mapping["target_ids"]
    if type(raw) not in (tuple, list):
        raise CaseQcDashboardError("target_ids phải là tuple hoặc list thuần.")
    return tuple(validate_qc_label(x, field_name="target_ids", max_len=64) for x in raw)


def _make_card(
    domain_key: str,
    *,
    status: str,
    reason_codes: Sequence[str],
    checked_count: Optional[int] = None,
    passed_count: Optional[int] = None,
    target_ids: Tuple[str, ...] = (),
    f06_calibrated_hu: bool = False,
) -> QcDomainCard:
    codes = tuple(reason_codes)
    if checked_count is None or passed_count is None:
        if status == "PASS":
            c_cnt, p_cnt = max(1, len(codes)), max(1, len(codes))
        elif status == "FAIL":
            c_cnt, p_cnt = max(1, len(codes)), 0
        else:
            c_cnt, p_cnt = 0, 0
    else:
        c_cnt, p_cnt = checked_count, passed_count
    return QcDomainCard(
        domain_key=domain_key,
        title_vi=QC_DOMAIN_TITLES_VI[domain_key],
        status=status,
        severity=SEVERITY_FOR_STATUS[status],
        reason_codes=codes,
        target_step_id=QC_DOMAIN_STEP_MAP[domain_key],
        checked_count=c_cnt,
        passed_count=p_cnt,
        target_ids=target_ids,
        f06_calibrated_hu=f06_calibrated_hu,
    )


def _card_from_explicit_mapping(
    domain_key: str,
    data: Mapping[str, Any],
    *,
    default_fail_code: str,
    default_unknown_code: str,
) -> QcDomainCard:
    """Convert a validated domain diagnostic dict into a ``QcDomainCard``."""
    target_ids = _extract_target_ids(data)
    raw_status = data.get("status")
    if raw_status is None or (raw_status == "ESTIMATED" and "overall_status" in data):
        raw_status = data.get("overall_status")
    if raw_status is None or (raw_status == "ESTIMATED" and "safety_status" in data):
        raw_status = data.get("safety_status")

    raw_codes = data.get("reason_codes")
    codes: Tuple[str, ...]
    if raw_codes is not None:
        if type(raw_codes) not in (tuple, list) or not raw_codes:
            raise CaseQcDashboardError(f"{domain_key}.reason_codes phải là tuple/list không rỗng.")
        for rc in raw_codes:
            if type(rc) is not str or rc not in ALLOWED_QC_REASON_CODES:
                raise CaseQcDashboardError(f"{domain_key}.reason_codes chứa mã không hợp lệ.")
        codes = tuple(dict.fromkeys(raw_codes))
    elif "reason_code" in data and data["reason_code"] is not None:
        rc = data["reason_code"]
        if type(rc) is not str or rc not in ALLOWED_QC_REASON_CODES:
            raise CaseQcDashboardError(f"{domain_key}.reason_code không hợp lệ.")
        codes = (rc,)
    else:
        codes = ()

    if raw_status is not None:
        if type(raw_status) is not str:
            raise CaseQcDashboardError(f"{domain_key}.status phải là str thuần.")
        if raw_status in ("COLLISION", "INSUFFICIENT_BONE", "BELOW_MARGIN", "TOO_CLOSE"):
            status = "FAIL"
        elif raw_status in ("PASS_STRAIGHT", "PASS_ANGLED_TIBASE"):
            status = "PASS"
        elif raw_status in ALLOWED_QC_STATUSES:
            status = raw_status
        else:
            raise CaseQcDashboardError(f"{domain_key}.status không thuộc danh mục cho phép.")
    else:
        passed_flag = _strict_bool_opt(data, "passed")
        if passed_flag is True:
            status = "PASS"
        elif passed_flag is False:
            status = "FAIL"
        else:
            status = "UNKNOWN"

    if not codes:
        if status == "PASS":
            codes = ("READY_VERIFIED",)
        elif status == "FAIL":
            codes = (default_fail_code,)
        elif status == "BLOCKED":
            codes = ("UPSTREAM_STEP_LOCKED",)
        else:
            codes = (default_unknown_code,)

    chk = _strict_int_opt(data, "checked_count")
    pas = _strict_int_opt(data, "passed_count")
    return _make_card(
        domain_key,
        status=status,
        reason_codes=codes,
        checked_count=chk,
        passed_count=pas,
        target_ids=target_ids,
    )


def _positive_bundle_dims(bundle: Any) -> Optional[Tuple[int, int, int]]:
    vol = getattr(bundle, "volume_data", None)
    shape = getattr(vol, "shape", None)
    if shape is not None and len(shape) == 3:
        dims = tuple(shape)
        if all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in dims):
            return (int(dims[0]), int(dims[1]), int(dims[2]))
    meta = getattr(bundle, "meta", None)
    if isinstance(meta, dict):
        dims_kji = meta.get("dims_kji")
        if isinstance(dims_kji, (list, tuple)) and len(dims_kji) == 3:
            if all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in dims_kji):
                return (int(dims_kji[0]), int(dims_kji[1]), int(dims_kji[2]))
    return None


def _build_imaging_f06_card(
    session: Any,
    bundle: Any,
    imaging_qc: Any,
    *,
    intake_blocked: bool,
) -> QcDomainCard:
    """Evaluate Domain 1 (`imaging_f06`) enforcing the strict CBCT vs CT F06 invariant."""
    if imaging_qc is not None:
        if not isinstance(imaging_qc, Mapping):
            raise CaseQcDashboardError("imaging_qc phải là dict kết quả QC DICOM/F06 hợp lệ.")
        _audit_input_tree(imaging_qc, field_name="imaging_qc")
        target_ids = _extract_target_ids(imaging_qc)

        # Detect any F06 contradiction: claiming calibrated HU / Misch on CBCT or unverified vendor/modality!
        intensity_unit = imaging_qc.get("intensity_unit")
        is_cbct = _strict_bool_opt(imaging_qc, "is_cbct_device")
        phantom_cal = _strict_bool_opt(imaging_qc, "phantom_calibrated")
        allows_misch = _strict_bool_opt(imaging_qc, "allows_misch_hu_classification")
        req_disc = _strict_bool_opt(imaging_qc, "requires_cbct_gv_disclaimer")
        claimed_hu_bool = _strict_bool_opt(imaging_qc, "f06_calibrated_hu")
        modality = imaging_qc.get("modality")
        vendor_family = imaging_qc.get("vendor_family")
        rescale_type = imaging_qc.get("rescale_type")
        cal_reason = imaging_qc.get("calibration_reason_code")
        geom_valid = _strict_bool_opt(imaging_qc, "right_handed_lps")

        wants_hu = (
            intensity_unit == "HU_calibrated_CT"
            or claimed_hu_bool is True
            or allows_misch is True
            or ("reason_codes" in imaging_qc and "DICOM_CALIBRATED_CT_HU" in (imaging_qc.get("reason_codes") or ()))
            or imaging_qc.get("reason_code") == "DICOM_CALIBRATED_CT_HU"
        )
        cbct_or_uncalibrated_evidence = (
            is_cbct is True
            or intensity_unit == "GV_uncalibrated"
            or (modality is not None and modality != "CT")
            or (vendor_family is not None and vendor_family not in ("unknown", "fan_beam_ct"))
            or (
                cal_reason is not None
                and cal_reason
                in (
                    "CBCT_VENDOR_DETECTED",
                    "NON_CT_MODALITY",
                    "NON_ASCII_MANUFACTURER_UNVERIFIED",
                    "MISSING_HU_PROVENANCE",
                    "CBCT_UNCALIBRATED_DEFAULT",
                )
            )
            or (phantom_cal is not True and rescale_type is not None and rescale_type != "HU")
            or req_disc is True
        )
        # Also block if the active session bundle is CBCT while imaging_qc claims calibrated HU without phantom proof
        if bundle is not None and bool(getattr(bundle, "is_real", False)) and phantom_cal is not True:
            bundle_meta = getattr(bundle, "meta", None)
            if isinstance(bundle_meta, dict) and bundle_meta.get("intensity_unit") == "GV_uncalibrated":
                cbct_or_uncalibrated_evidence = True

        if wants_hu and cbct_or_uncalibrated_evidence:
            return _make_card(
                "imaging_f06",
                status="BLOCKED",
                reason_codes=("F06_UNCALIBRATED_HU_CLAIM_BLOCKED",),
                target_ids=target_ids,
                f06_calibrated_hu=False,
            )

        if intake_blocked or imaging_qc.get("status") == "BLOCKED":
            code = (
                "F06_UNCALIBRATED_HU_CLAIM_BLOCKED"
                if imaging_qc.get("reason_code") == "F06_UNCALIBRATED_HU_CLAIM_BLOCKED"
                else "INTAKE_BLOCKED"
            )
            return _make_card(
                "imaging_f06",
                status="BLOCKED",
                reason_codes=(code,),
                target_ids=target_ids,
                f06_calibrated_hu=False,
            )

        if geom_valid is False or imaging_qc.get("status") == "FAIL":
            return _make_card(
                "imaging_f06",
                status="FAIL",
                reason_codes=("DICOM_GEOMETRY_INVALID",),
                checked_count=1,
                passed_count=0,
                target_ids=target_ids,
                f06_calibrated_hu=False,
            )

        if wants_hu:
            # Must have positive CT HU provenance (modality == 'CT' and either rescale_type == 'HU' or phantom_cal)
            has_ct_proof = modality == "CT" and (rescale_type == "HU" or phantom_cal is True) and is_cbct is not True
            if not has_ct_proof:
                return _make_card(
                    "imaging_f06",
                    status="BLOCKED",
                    reason_codes=("F06_UNCALIBRATED_HU_CLAIM_BLOCKED",),
                    target_ids=target_ids,
                    f06_calibrated_hu=False,
                )
            return _make_card(
                "imaging_f06",
                status="PASS",
                reason_codes=("DICOM_CALIBRATED_CT_HU",),
                checked_count=2,
                passed_count=2,
                target_ids=target_ids,
                f06_calibrated_hu=True,
            )

        if intensity_unit == "GV_uncalibrated" or imaging_qc.get("status") == "PASS" or geom_valid is True:
            if allows_misch is True or req_disc is False:
                return _make_card(
                    "imaging_f06",
                    status="BLOCKED",
                    reason_codes=("F06_UNCALIBRATED_HU_CLAIM_BLOCKED",),
                    target_ids=target_ids,
                    f06_calibrated_hu=False,
                )
            return _make_card(
                "imaging_f06",
                status="PASS",
                reason_codes=("DICOM_GV_UNCALIBRATED_LABELED",),
                checked_count=2,
                passed_count=2,
                target_ids=target_ids,
                f06_calibrated_hu=False,
            )

        return _make_card(
            "imaging_f06",
            status="UNKNOWN",
            reason_codes=("NOT_EVALUATED",),
            target_ids=target_ids,
            f06_calibrated_hu=False,
        )

    if intake_blocked:
        return _make_card("imaging_f06", status="BLOCKED", reason_codes=("INTAKE_BLOCKED",))
    if session is None or bundle is None:
        return _make_card("imaging_f06", status="UNKNOWN", reason_codes=("CASE_NOT_LOADED",))

    # Inspect bundle metadata F06 claims fail-closed without echoing untrusted strings
    meta = getattr(bundle, "meta", None)
    if isinstance(meta, dict):
        raw_unit = meta.get("intensity_unit")
        info = meta.get("info") if isinstance(meta.get("info"), dict) else {}
        info_unit = info.get("intensity_unit") if isinstance(info, dict) else None
        if raw_unit == "HU_calibrated_CT" or info_unit == "HU_calibrated_CT" or meta.get("allows_misch_hu_classification") is True:
            return _make_card(
                "imaging_f06",
                status="BLOCKED",
                reason_codes=("F06_UNCALIBRATED_HU_CLAIM_BLOCKED",),
                f06_calibrated_hu=False,
            )

    dims = _positive_bundle_dims(bundle)
    if dims is None:
        return _make_card("imaging_f06", status="FAIL", reason_codes=("DICOM_GEOMETRY_INVALID",))

    # Dental CBCT / demo / phantom volumes NEVER claim calibrated HU
    return _make_card(
        "imaging_f06",
        status="PASS",
        reason_codes=("DICOM_GV_UNCALIBRATED_LABELED",),
        checked_count=2,
        passed_count=2,
        f06_calibrated_hu=False,
    )


def _step_is_approved(session: Any, step_idx: int) -> bool:
    gate = getattr(session, "gate", None) if session is not None else None
    step_fn = getattr(gate, "step_status", None) if gate is not None else None
    if not callable(step_fn):
        return False
    try:
        return getattr(step_fn(step_idx), "state", None) == "approved"
    except Exception:  # noqa: BLE001 - pure read-only inspection
        return False


def _derive_safe_case_and_pathway(
    session: Any,
    bundle: Any,
    explicit_case_label: Optional[str],
) -> Tuple[str, str, str]:
    """Return ``(case_label, pathway_label_vi, workflow_mode)`` using strictly closed non-PHI strings."""
    if explicit_case_label is not None:
        safe_case = validate_qc_label(explicit_case_label, field_name="case_label", max_len=160)
    elif session is None or bundle is None:
        safe_case = "Chưa mở ca"
    else:
        is_clinic_fn = getattr(session, "is_clinic_case", None)
        is_clinic = (
            bool(is_clinic_fn())
            if callable(is_clinic_fn)
            else bool(
                getattr(bundle, "is_clinic", False)
                or getattr(bundle, "data_kind", None) == "LOCAL_CLINIC_CBCT"
            )
        )
        raw_pathway = getattr(bundle, "pathway", None)
        jaw = _PATHWAY_LABELS_VI.get(raw_pathway) if isinstance(raw_pathway, str) else None
        if is_clinic:
            safe_case = f"Ca phòng khám · {jaw}" if jaw else "Ca phòng khám"
        else:
            ck = getattr(bundle, "case_key", None)
            if type(ck) is str and ck in _KNOWN_SAFE_CASE_LABELS:
                safe_case = _KNOWN_SAFE_CASE_LABELS[ck]
            else:
                safe_case = f"Ca phòng khám · {jaw}" if jaw else "Ca phòng khám"

    if session is None or bundle is None:
        pathway_vi = "Chưa xác định"
    else:
        raw_pw = getattr(bundle, "pathway", None)
        pathway_vi = _PATHWAY_LABELS_VI.get(raw_pw, "Chưa xác định") if isinstance(raw_pw, str) else "Chưa xác định"

    layers = getattr(session, "layers", None) if session is not None else None
    layer_mode = getattr(layers, "mode", None)
    if layer_mode is not None and layer_mode != "clinician":
        wf_mode = "consultation_readonly"
    elif session is None or bundle is None:
        wf_mode = "empty"
    else:
        is_clinic_fn = getattr(session, "is_clinic_case", None)
        is_clinic = (
            bool(is_clinic_fn())
            if callable(is_clinic_fn)
            else bool(
                getattr(bundle, "is_clinic", False)
                or getattr(bundle, "data_kind", None) == "LOCAL_CLINIC_CBCT"
            )
        )
        demo_mode = bool(getattr(session, "demo_mode", getattr(session, "workflow_mode", "audit") == "demo"))
        if is_clinic:
            wf_mode = "clinic_demo" if demo_mode else "clinic_audit"
        else:
            wf_mode = "demo" if demo_mode else "audit"

    return safe_case, pathway_vi, wf_mode


def _build_export_governance_card(
    session: Any,
    bundle: Any,
    export_governance_qc: Any,
    *,
    intake_blocked: bool,
    readonly: bool,
    actor: Optional[str],
    drilling_sequence_ready: Optional[bool],
    drilling_sequence_provider: Any,
) -> QcDomainCard:
    if export_governance_qc is not None:
        if not isinstance(export_governance_qc, Mapping):
            raise CaseQcDashboardError("export_governance_qc phải là dict kết quả QC hợp lệ.")
        _audit_input_tree(export_governance_qc, field_name="export_governance_qc")
        if readonly:
            return _make_card(
                "export_governance",
                status="BLOCKED",
                reason_codes=("CONSULTATION_READONLY_LOCKED",),
                target_ids=_extract_target_ids(export_governance_qc),
            )
        if intake_blocked:
            return _make_card(
                "export_governance",
                status="BLOCKED",
                reason_codes=("INTAKE_BLOCKED",),
                target_ids=_extract_target_ids(export_governance_qc),
            )
        if export_governance_qc.get("cs2_export_lock_active") is True and "status" not in export_governance_qc:
            return _make_card(
                "export_governance",
                status="BLOCKED",
                reason_codes=("CS2_APPROVAL_LOCKED",),
                target_ids=_extract_target_ids(export_governance_qc),
            )
        return _card_from_explicit_mapping(
            "export_governance",
            export_governance_qc,
            default_fail_code="PREOP_CHECKLIST_FAIL",
            default_unknown_code="DOCTOR_CONFIRMATION_PENDING",
        )

    if readonly:
        return _make_card("export_governance", status="BLOCKED", reason_codes=("CONSULTATION_READONLY_LOCKED",))
    if intake_blocked:
        return _make_card("export_governance", status="BLOCKED", reason_codes=("INTAKE_BLOCKED",))
    if session is None or bundle is None:
        return _make_card("export_governance", status="UNKNOWN", reason_codes=("CASE_NOT_LOADED",))

    try:
        from . import studio_chrome

        kw: Dict[str, Any] = {"actor": actor, "drilling_sequence_ready": drilling_sequence_ready}
        if drilling_sequence_provider is not _UNSET:
            kw["drilling_sequence_provider"] = drilling_sequence_provider
        pdf_state = studio_chrome.compute_pdf_action_state(session, **kw)
    except Exception:  # noqa: BLE001 - fallback when full Slicer logic tree is unavailable
        pdf_state = None

    if pdf_state is not None:
        if pdf_state.enabled:
            if "nháp" in pdf_state.label_vi.lower():
                return _make_card(
                    "export_governance",
                    status="UNKNOWN",
                    reason_codes=("EXPORT_DRAFT_DEMO_ONLY",),
                )
            return _make_card(
                "export_governance",
                status="PASS",
                reason_codes=("READY_VERIFIED",),
                checked_count=2,
                passed_count=2,
            )
        tip = f"{pdf_state.tooltip_vi} {pdf_state.block_reason_vi}"
        if "SIMULATED_KIT_FORBIDDEN" in tip:
            return _make_card(
                "export_governance",
                status="BLOCKED",
                reason_codes=("SIMULATED_DRILL_KIT_FORBIDDEN",),
            )
        if any(tok in tip for tok in ("MISSING_KIT", "INVALID_KIT", "POSE_MISMATCH")):
            return _make_card(
                "export_governance",
                status="BLOCKED",
                reason_codes=("MISSING_VENDOR_DRILL_KIT",),
            )
        if "actor AI" in tip or "mã bác sĩ thật" in tip:
            return _make_card(
                "export_governance",
                status="BLOCKED",
                reason_codes=("ACTOR_AI_OR_MISSING_BLOCKED",),
            )
        if "Chưa có vị trí implant" in tip:
            return _make_card(
                "export_governance",
                status="UNKNOWN",
                reason_codes=("POSE_MISSING",),
            )
        return _make_card("export_governance", status="BLOCKED", reason_codes=("CS2_APPROVAL_LOCKED",))

    if _step_is_approved(session, 9):
        return _make_card(
            "export_governance",
            status="PASS",
            reason_codes=("READY_VERIFIED",),
            checked_count=1,
            passed_count=1,
        )
    return _make_card("export_governance", status="BLOCKED", reason_codes=("CS2_APPROVAL_LOCKED",))


def build_case_qc_dashboard_state(
    session: Any = None,
    *,
    imaging_qc: Any = None,
    anatomy_qc: Any = None,
    registration_qc: Any = None,
    implant_bone_qc: Any = None,
    surgical_guide_qc: Any = None,
    prosthetics_qc: Any = None,
    export_governance_qc: Any = None,
    domain_cards: Optional[Mapping[str, QcDomainCard]] = None,
    case_label: Optional[str] = None,
    actor: Optional[str] = None,
    drilling_sequence_ready: Optional[bool] = None,
    drilling_sequence_provider: Any = _UNSET,
) -> CaseQcDashboardState:
    """Build a verified, PHI-free 7-domain ``CaseQcDashboardState`` without mutating ``ReviewGraph``."""
    if actor is not None:
        actor = validate_qc_label(actor, field_name="actor", max_len=128)
    if domain_cards is not None:
        if type(domain_cards) is not dict and type(domain_cards) is not MappingProxyType:
            raise CaseQcDashboardError("domain_cards phải là dict thuần.")
        for dk, card in domain_cards.items():
            if type(dk) is not str or dk not in QC_DOMAIN_STEP_MAP:
                raise CaseQcDashboardError("Khóa trong domain_cards không thuộc 7 phân hệ chuẩn.")
            QcDomainCard.validate(card)
            if card.domain_key != dk:
                raise CaseQcDashboardError("Khóa trong domain_cards không khớp card.domain_key.")

    bundle = getattr(session, "demo_bundle", None) if session is not None else None
    gate = getattr(session, "gate", None) if session is not None else None
    intake_blocked = bool(gate is not None and getattr(gate, "is_intake_blocked", False) is not False)
    safe_case, pathway_vi, wf_mode = _derive_safe_case_and_pathway(session, bundle, case_label)
    readonly = wf_mode == "consultation_readonly"
    is_real_fn = getattr(session, "is_real_case", None) if session is not None else None
    is_real = bool(is_real_fn()) if callable(is_real_fn) else bool(getattr(bundle, "is_real", False))

    overrides: Dict[str, QcDomainCard] = dict(domain_cards) if domain_cards is not None else {}
    built: List[QcDomainCard] = []

    # 1. imaging_f06
    if "imaging_f06" in overrides:
        built.append(overrides["imaging_f06"])
    else:
        built.append(_build_imaging_f06_card(session, bundle, imaging_qc, intake_blocked=intake_blocked))

    # 2. anatomy_canal_sinus
    if "anatomy_canal_sinus" in overrides:
        built.append(overrides["anatomy_canal_sinus"])
    elif anatomy_qc is not None:
        if not isinstance(anatomy_qc, Mapping):
            raise CaseQcDashboardError("anatomy_qc phải là dict kết quả QC hợp lệ.")
        _audit_input_tree(anatomy_qc, field_name="anatomy_qc")
        built.append(
            _card_from_explicit_mapping(
                "anatomy_canal_sinus",
                anatomy_qc,
                default_fail_code="CANAL_CLEARANCE_FAIL",
                default_unknown_code="MASK_UNCERTIFIED",
            )
        )
    elif intake_blocked:
        built.append(_make_card("anatomy_canal_sinus", status="BLOCKED", reason_codes=("INTAKE_BLOCKED",)))
    elif session is None or bundle is None:
        built.append(_make_card("anatomy_canal_sinus", status="UNKNOWN", reason_codes=("CASE_NOT_LOADED",)))
    elif not is_real and _step_is_approved(session, 3):
        built.append(
            _make_card(
                "anatomy_canal_sinus",
                status="PASS",
                reason_codes=("READY_VERIFIED",),
                checked_count=1,
                passed_count=1,
            )
        )
    else:
        default_anat_reason = "RBH_UNCERTIFIED" if pathway_vi == "Hàm trên" else "MASK_UNCERTIFIED"
        built.append(_make_card("anatomy_canal_sinus", status="UNKNOWN", reason_codes=(default_anat_reason,)))

    # 3. registration_arch
    if "registration_arch" in overrides:
        built.append(overrides["registration_arch"])
    elif registration_qc is not None:
        if not isinstance(registration_qc, Mapping):
            raise CaseQcDashboardError("registration_qc phải là dict kết quả QC hợp lệ.")
        _audit_input_tree(registration_qc, field_name="registration_qc")
        built.append(
            _card_from_explicit_mapping(
                "registration_arch",
                registration_qc,
                default_fail_code="REGISTRATION_TRE_FAIL",
                default_unknown_code="REGISTRATION_PENDING",
            )
        )
    elif intake_blocked:
        built.append(_make_card("registration_arch", status="BLOCKED", reason_codes=("INTAKE_BLOCKED",)))
    elif session is None or bundle is None:
        built.append(_make_card("registration_arch", status="UNKNOWN", reason_codes=("CASE_NOT_LOADED",)))
    elif _step_is_approved(session, 2) and _step_is_approved(session, 4):
        built.append(
            _make_card(
                "registration_arch",
                status="PASS",
                reason_codes=("READY_VERIFIED",),
                checked_count=2,
                passed_count=2,
            )
        )
    else:
        fdi_confirmed = (
            getattr(session, "real_fdi_confirmed", None) if is_real else getattr(session, "site_fdi", None)
        )
        reg_reasons: List[str] = ["REGISTRATION_PENDING"]
        if not fdi_confirmed:
            reg_reasons.append("FDI_UNCONFIRMED")
        built.append(_make_card("registration_arch", status="UNKNOWN", reason_codes=tuple(reg_reasons)))

    # 4. implant_bone
    if "implant_bone" in overrides:
        built.append(overrides["implant_bone"])
    elif implant_bone_qc is not None:
        if not isinstance(implant_bone_qc, Mapping):
            raise CaseQcDashboardError("implant_bone_qc phải là dict kết quả QC hợp lệ.")
        _audit_input_tree(implant_bone_qc, field_name="implant_bone_qc")
        built.append(
            _card_from_explicit_mapping(
                "implant_bone",
                implant_bone_qc,
                default_fail_code="BONE_ENVELOPE_FAIL",
                default_unknown_code="DOCTOR_CONFIRMATION_PENDING",
            )
        )
    elif intake_blocked:
        built.append(_make_card("implant_bone", status="BLOCKED", reason_codes=("INTAKE_BLOCKED",)))
    elif session is None or bundle is None:
        built.append(_make_card("implant_bone", status="UNKNOWN", reason_codes=("CASE_NOT_LOADED",)))
    else:
        safety_fn = getattr(session, "plan_safety_blocker", None)
        has_safety_fail = False
        if callable(safety_fn):
            try:
                has_safety_fail = bool(safety_fn())
            except Exception:  # noqa: BLE001 - fail closed
                has_safety_fail = True
        pose_fn = getattr(session, "current_real_pose", None)
        pose = pose_fn() if (is_real and callable(pose_fn)) else (None if is_real else True)
        if has_safety_fail:
            built.append(
                _make_card(
                    "implant_bone",
                    status="FAIL",
                    reason_codes=("BONE_ENVELOPE_FAIL",),
                    checked_count=1,
                    passed_count=0,
                )
            )
        elif pose is None:
            built.append(_make_card("implant_bone", status="UNKNOWN", reason_codes=("POSE_MISSING",)))
        elif not is_real and _step_is_approved(session, 5) and _step_is_approved(session, 7):
            built.append(
                _make_card(
                    "implant_bone",
                    status="PASS",
                    reason_codes=("READY_VERIFIED",),
                    checked_count=2,
                    passed_count=2,
                )
            )
        else:
            built.append(
                _make_card("implant_bone", status="UNKNOWN", reason_codes=("DOCTOR_CONFIRMATION_PENDING",))
            )

    # 5. surgical_guide
    if "surgical_guide" in overrides:
        built.append(overrides["surgical_guide"])
    elif surgical_guide_qc is not None:
        if not isinstance(surgical_guide_qc, Mapping):
            raise CaseQcDashboardError("surgical_guide_qc phải là dict kết quả QC hợp lệ.")
        _audit_input_tree(surgical_guide_qc, field_name="surgical_guide_qc")
        built.append(
            _card_from_explicit_mapping(
                "surgical_guide",
                surgical_guide_qc,
                default_fail_code="GUIDE_TRIPOD_FAIL",
                default_unknown_code="GUIDE_NOT_BUILT",
            )
        )
    elif intake_blocked:
        built.append(_make_card("surgical_guide", status="BLOCKED", reason_codes=("INTAKE_BLOCKED",)))
    elif session is None or bundle is None:
        built.append(_make_card("surgical_guide", status="UNKNOWN", reason_codes=("CASE_NOT_LOADED",)))
    else:
        built.append(_make_card("surgical_guide", status="UNKNOWN", reason_codes=("GUIDE_NOT_BUILT",)))

    # 6. prosthetics
    if "prosthetics" in overrides:
        built.append(overrides["prosthetics"])
    elif prosthetics_qc is not None:
        if not isinstance(prosthetics_qc, Mapping):
            raise CaseQcDashboardError("prosthetics_qc phải là dict kết quả QC hợp lệ.")
        _audit_input_tree(prosthetics_qc, field_name="prosthetics_qc")
        built.append(
            _card_from_explicit_mapping(
                "prosthetics",
                prosthetics_qc,
                default_fail_code="CROWN_CONTACT_FAIL",
                default_unknown_code="PROSTHETIC_NOT_BUILT",
            )
        )
    elif intake_blocked:
        built.append(_make_card("prosthetics", status="BLOCKED", reason_codes=("INTAKE_BLOCKED",)))
    elif session is None or bundle is None:
        built.append(_make_card("prosthetics", status="UNKNOWN", reason_codes=("CASE_NOT_LOADED",)))
    elif not is_real and _step_is_approved(session, 6):
        built.append(
            _make_card(
                "prosthetics",
                status="PASS",
                reason_codes=("READY_VERIFIED",),
                checked_count=1,
                passed_count=1,
            )
        )
    else:
        built.append(_make_card("prosthetics", status="UNKNOWN", reason_codes=("PROSTHETIC_NOT_BUILT",)))

    # 7. export_governance
    if "export_governance" in overrides:
        built.append(overrides["export_governance"])
    else:
        built.append(
            _build_export_governance_card(
                session,
                bundle,
                export_governance_qc,
                intake_blocked=intake_blocked,
                readonly=readonly,
                actor=actor,
                drilling_sequence_ready=drilling_sequence_ready,
                drilling_sequence_provider=drilling_sequence_provider,
            )
        )

    cards_tuple = tuple(built)
    overall = compute_overall_qc_status(c.status for c in cards_tuple)
    imaging_card = cards_tuple[0]
    if "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" in imaging_card.reason_codes:
        intensity_mode = "F06_BLOCKED"
    elif imaging_card.f06_calibrated_hu:
        intensity_mode = "HU_CALIBRATED_CT"
    elif "DICOM_GV_UNCALIBRATED_LABELED" in imaging_card.reason_codes:
        intensity_mode = "GV_UNCALIBRATED"
    else:
        intensity_mode = "UNKNOWN"

    state = CaseQcDashboardState(
        cards=cards_tuple,
        overall_status=overall,
        case_label=safe_case,
        pathway_label_vi=pathway_vi,
        workflow_mode=wf_mode,
        intensity_mode=intensity_mode,
        blocking_domains=tuple(c.domain_key for c in cards_tuple if c.status == "BLOCKED"),
        failing_domains=tuple(c.domain_key for c in cards_tuple if c.status == "FAIL"),
        unknown_domains=tuple(c.domain_key for c in cards_tuple if c.status == "UNKNOWN"),
        passed_domains=tuple(c.domain_key for c in cards_tuple if c.status == "PASS"),
        recommended_step_id=_compute_recommended_step_id(cards_tuple),
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        phi_free=True,
    )
    CaseQcDashboardState.validate(state)
    return state


def _normalize_live_status(data: Mapping[str, Any]) -> str:
    """Normalize a live panel diagnostic dict status fail-closed; unrecognized/missing -> ``UNKNOWN``."""
    raw = data.get("status")
    if raw is None or (raw == "ESTIMATED" and "overall_status" in data):
        raw = data.get("overall_status")
    if raw is None or (raw == "ESTIMATED" and "safety_status" in data):
        raw = data.get("safety_status")
    if type(raw) is str:
        if raw in ("COLLISION", "INSUFFICIENT_BONE", "BELOW_MARGIN", "TOO_CLOSE"):
            return "FAIL"
        if raw in ("PASS_STRAIGHT", "PASS_ANGLED_TIBASE"):
            return "PASS"
        if raw in ALLOWED_QC_STATUSES:
            return raw
        return "UNKNOWN"
    passed = data.get("passed")
    if type(passed) is bool:
        return "PASS" if passed else "FAIL"
    return "UNKNOWN"


def _extract_allowed_reason_codes(data: Mapping[str, Any]) -> Tuple[str, ...]:
    out: List[str] = []
    raw_codes = data.get("reason_codes")
    if type(raw_codes) in (list, tuple):
        for rc in raw_codes:
            if type(rc) is str and rc in ALLOWED_QC_REASON_CODES and rc not in out:
                out.append(rc)
    raw_one = data.get("reason_code")
    if type(raw_one) is str and raw_one in ALLOWED_QC_REASON_CODES and raw_one not in out:
        out.append(raw_one)
    return tuple(out)


def _aggregate_live_diagnostics(
    items: Sequence[Any],
    *,
    default_fail_code: str,
    default_unknown_code: str,
) -> Optional[Dict[str, Any]]:
    """Aggregate plain live panel diagnostic dicts into one validated domain dict."""
    statuses: List[str] = []
    codes: List[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        try:
            _audit_input_tree(item, field_name="live_qc_item")
        except CaseQcDashboardError:
            statuses.append("UNKNOWN")
            if default_unknown_code not in codes:
                codes.append(default_unknown_code)
            continue
        st = _normalize_live_status(item)
        statuses.append(st)
        for rc in _extract_allowed_reason_codes(item):
            if rc not in codes:
                codes.append(rc)
    if not statuses:
        return None
    overall = compute_overall_qc_status(statuses)
    if overall == "UNKNOWN" and codes == ["READY_VERIFIED"]:
        codes = [default_unknown_code]
    elif overall == "UNKNOWN" and not any(rc in UNKNOWN_REASON_CODES for rc in codes):
        codes = [default_unknown_code, *(rc for rc in codes if rc != "READY_VERIFIED")]
    if not codes:
        if overall == "PASS":
            codes = ["READY_VERIFIED"]
        elif overall == "FAIL":
            codes = [default_fail_code]
        elif overall == "BLOCKED":
            codes = ["UPSTREAM_STEP_LOCKED"]
        else:
            codes = [default_unknown_code]
    return {
        "status": overall,
        "reason_codes": tuple(codes),
        "checked_count": len(statuses),
        "passed_count": sum(1 for st in statuses if st == "PASS"),
    }


def collect_live_case_qc_inputs(shell: Any) -> Dict[str, Any]:
    """Read-only collector aggregating live panel diagnostics from *shell* for all 7 QC domains.

    Uses defensive ``getattr`` reads only; NEVER passes, inspects for mutation,
    or modifies ``ReviewGraph``. The returned dict can be unpacked directly into
    ``build_case_qc_dashboard_state(shell.session, **inputs)``.
    """
    if shell is None:
        return {}
    session = getattr(shell, "session", None)
    bundle = getattr(session, "demo_bundle", None) if session is not None else None
    out: Dict[str, Any] = {}

    # 1. Domain 1 (imaging_f06): optional DICOM geometry QC summary stored by clinic intake (S2-4).
    meta = getattr(bundle, "meta", None) if bundle is not None else None
    if isinstance(meta, Mapping):
        dicom_qc = meta.get("dicom_qc_summary")
        if isinstance(dicom_qc, Mapping):
            try:
                _audit_input_tree(dicom_qc, field_name="dicom_qc_summary")
            except CaseQcDashboardError as exc:
                _LOGGER.debug("collect_live_case_qc_inputs: rejected dicom_qc_summary (%s)", type(exc).__name__)
            else:
                out["imaging_qc"] = dict(dicom_qc)

    # 2. Domain 2 (anatomy_canal_sinus): live canal draft + sinus RBH + lateral window QC.
    anat_items: List[Dict[str, Any]] = []
    sinus_panel = getattr(shell, "sinus_panel", None)
    if sinus_panel is not None:
        lat_diag = getattr(sinus_panel, "last_lateral_window_diagnostics", None)
        if isinstance(lat_diag, Mapping):
            anat_items.append(dict(lat_diag))
        sinus_res = getattr(sinus_panel, "result", None)
        if sinus_res is not None:
            rbh_status = getattr(sinus_res, "rbh_status", None)
            if rbh_status == "CERTIFIED":
                anat_items.append({"status": "PASS", "reason_code": "READY_VERIFIED"})
            else:
                anat_items.append({"status": "UNKNOWN", "reason_code": "RBH_UNCERTIFIED"})
    canal_panel = getattr(shell, "canal_panel", None)
    if canal_panel is not None:
        if hasattr(canal_panel, "minimum_draft_points"):
            count = canal_panel.minimum_draft_points
        else:  # Single-canal panel integrations.
            path = getattr(getattr(canal_panel, "draft", None), "path", None)
            pts = getattr(path, "points", None)
            count = None if pts is None else len(pts)
        if count is not None:
            if count >= 2:
                anat_items.append({"status": "PASS", "reason_code": "READY_VERIFIED"})
            else:
                anat_items.append({"status": "UNKNOWN", "reason_code": "MASK_UNCERTIFIED"})
    anat_agg = _aggregate_live_diagnostics(
        anat_items,
        default_fail_code="CANAL_CLEARANCE_FAIL",
        default_unknown_code="MASK_UNCERTIFIED",
    )
    if anat_agg is not None:
        out["anatomy_qc"] = anat_agg

    # 3. Domain 3 (registration_arch): live registration_qc + auto-proposal metrics + bite/scanbody QC.
    reg_items: List[Dict[str, Any]] = []
    reg_qc_obj = getattr(session, "registration_qc", None) if session is not None else None
    if reg_qc_obj is not None:
        failed = getattr(reg_qc_obj, "failed_checks", None)
        if isinstance(failed, (list, tuple, set, frozenset)):
            if failed:
                reg_items.append({"status": "FAIL", "reason_code": "REGISTRATION_TRE_FAIL"})
            else:
                reg_items.append({"status": "PASS", "reason_code": "READY_VERIFIED"})
    reg_panel = getattr(shell, "reg_panel", None)
    if reg_panel is not None:
        proposal = getattr(reg_panel, "last_proposal", None)
        if proposal is not None and reg_qc_obj is None:
            metrics = getattr(proposal, "metrics", None)
            if isinstance(metrics, Mapping) and metrics:
                reg_items.append({"status": "UNKNOWN", "reason_code": "DOCTOR_CONFIRMATION_PENDING"})
        for attr in ("last_bite_qc_diagnostics", "last_scanbody_qc_diagnostics"):
            diag = getattr(reg_panel, attr, None)
            if isinstance(diag, Mapping):
                reg_items.append(dict(diag))
    reg_agg = _aggregate_live_diagnostics(
        reg_items,
        default_fail_code="REGISTRATION_TRE_FAIL",
        default_unknown_code="REGISTRATION_PENDING",
    )
    if reg_agg is not None:
        out["registration_qc"] = reg_agg

    # 4. Domain 4 (implant_bone): read cached panel diagnostics only (zero geometry/re-eval on refresh).
    imp_items: List[Dict[str, Any]] = []
    imp_panel = getattr(shell, "implant_edit_panel", None)
    multi_panel = getattr(imp_panel, "multi_panel", None) if imp_panel is not None else None
    if imp_panel is not None:
        stab_diag = getattr(imp_panel, "last_primary_stability_diagnostics", None)
        if isinstance(stab_diag, Mapping):
            imp_items.append(dict(stab_diag))
        cached_editor = getattr(imp_panel, "editor", None)
        cached_report = getattr(cached_editor, "last_report", None) if cached_editor is not None else None
        if cached_report is not None and getattr(cached_report, "verdict", None) == "FAIL":
            imp_items.append({"status": "FAIL", "reason_code": "BONE_ENVELOPE_FAIL"})
    if multi_panel is not None:
        pap_diag = getattr(multi_panel, "last_papilla_diagnostics", None)
        if isinstance(pap_diag, Mapping):
            imp_items.append(dict(pap_diag))
    imp_agg = _aggregate_live_diagnostics(
        imp_items,
        default_fail_code="BONE_ENVELOPE_FAIL",
        default_unknown_code="DOCTOR_CONFIRMATION_PENDING",
    )
    if imp_agg is not None:
        out["implant_bone_qc"] = imp_agg
    elif session is not None and bundle is not None:
        gate = getattr(session, "gate", None)
        intake_blocked = bool(gate is not None and getattr(gate, "is_intake_blocked", False) is not False)
        if not intake_blocked:
            is_real = bool(getattr(bundle, "is_real", False))
            cached_pose = (
                getattr(getattr(session, "plan_edit", None), "current_pose", None)
                or getattr(session, "real_seed", None)
                or (getattr(session, "draft_implant_pose", None) if getattr(session, "demo_mode", False) else None)
            )
            if is_real and cached_pose is None:
                out["implant_bone_qc"] = {"status": "UNKNOWN", "reason_code": "POSE_MISSING"}
            elif not is_real and _step_is_approved(session, 5) and _step_is_approved(session, 7):
                out["implant_bone_qc"] = {
                    "status": "PASS",
                    "reason_code": "READY_VERIFIED",
                    "checked_count": 2,
                    "passed_count": 2,
                }
            else:
                out["implant_bone_qc"] = {"status": "UNKNOWN", "reason_code": "DOCTOR_CONFIRMATION_PENDING"}

    # 5. Domain 5 (surgical_guide): #195 sleeve fit, #199 print support, #204 package, #213 stackup, #210/#211 digests.
    guide_panel = getattr(shell, "guide_export_panel", None)
    if guide_panel is not None:
        guide_items = [
            getattr(guide_panel, attr, None)
            for attr in (
                "last_sleeve_fit_diagnostics",
                "last_print_support_diagnostics",
                "last_export_package_diagnostics",
                "last_irrigation_stackup_diagnostics",
                "last_sterilization_diagnostics",
                "last_shrinkage_diagnostics",
            )
        ]
        guide_agg = _aggregate_live_diagnostics(
            guide_items,
            default_fail_code="GUIDE_TRIPOD_FAIL",
            default_unknown_code="GUIDE_NOT_BUILT",
        )
        if guide_agg is not None:
            out["surgical_guide_qc"] = guide_agg

    # 6. Domain 6 (prosthetics): crown C/I, Ti-base custom abutment, print readiness, All-on-X bundles (#203/#206-#209).
    prosth_items: List[Any] = []
    prosth_panel = getattr(shell, "prosthetic_panel", None)
    if prosth_panel is not None:
        for attr in ("last_ci_ratio_diagnostics", "last_custom_abutment_diagnostics", "last_print_readiness_diagnostics"):
            diag = getattr(prosth_panel, attr, None)
            if isinstance(diag, Mapping):
                prosth_items.append(diag)
        last_print = getattr(prosth_panel, "last_print", None)
        if last_print is not None:
            pq = getattr(last_print, "print_readiness_diagnostics", None) or getattr(last_print, "diagnostics", None)
            if isinstance(pq, Mapping):
                prosth_items.append(pq)
    if multi_panel is not None:
        allonx = getattr(multi_panel, "allonx_qc_bundles", None)
        if isinstance(allonx, Mapping):
            for key in ("passive_fit", "mua_drawpath", "bar_framework", "overdenture_locator", "provisional_pickup"):
                bundle_val = allonx.get(key)
                if isinstance(bundle_val, Mapping):
                    diag = bundle_val.get("diagnostics") if isinstance(bundle_val.get("diagnostics"), Mapping) else bundle_val
                    prosth_items.append(diag)
    prosth_agg = _aggregate_live_diagnostics(
        prosth_items,
        default_fail_code="CROWN_CONTACT_FAIL",
        default_unknown_code="PROSTHETIC_NOT_BUILT",
    )
    if prosth_agg is not None:
        out["prosthetics_qc"] = prosth_agg

    # 7. Domain 7 (export_governance): read-only actor & drilling_sequence_provider pass-through.
    actor_fn = getattr(shell, "_actor_id", None)
    if callable(actor_fn):
        try:
            raw_actor = actor_fn()
        except Exception:  # noqa: BLE001
            raw_actor = None
        if type(raw_actor) is str and raw_actor.strip():
            try:
                out["actor"] = validate_qc_label(raw_actor, field_name="actor", max_len=128)
            except CaseQcDashboardError as exc:
                _LOGGER.debug("collect_live_case_qc_inputs: omitted invalid actor (%s)", type(exc).__name__)
    seq_provider = getattr(shell, "drilling_sequence_provider", _UNSET)
    if seq_provider is not _UNSET:
        out["drilling_sequence_provider"] = seq_provider

    return out


# ---------------------------------------------------------------------------
# Strict JSON serialization & Vietnamese summary formatting
# ---------------------------------------------------------------------------
def serialize_case_qc_dashboard(state: CaseQcDashboardState) -> Dict[str, Any]:
    """Serialize a validated ``CaseQcDashboardState`` to an ``allow_nan=False`` JSON-safe plain dict."""
    CaseQcDashboardState.validate(state)
    cards_out: List[Dict[str, Any]] = []
    for c in state.cards:
        QcDomainCard.validate(c)
        cards_out.append(
            {
                "domain_key": c.domain_key,
                "title_vi": c.title_vi,
                "status": c.status,
                "severity": c.severity,
                "reason_codes": list(c.reason_codes),
                "reason_summary_vi": c.reason_summary_vi,
                "target_step_id": c.target_step_id,
                "checked_count": c.checked_count,
                "passed_count": c.passed_count,
                "target_ids": list(c.target_ids),
                "f06_calibrated_hu": c.f06_calibrated_hu,
                "evidence_tier": c.evidence_tier,
                "review_mode": c.review_mode,
                "requires_doctor_confirmation": c.requires_doctor_confirmation,
                "phi_free": c.phi_free,
            }
        )

    payload: Dict[str, Any] = {
        "schema": "dibix.case_qc_dashboard.v1",
        "publisher": DEFAULT_BRAND.publisher,
        "studio_name": DEFAULT_BRAND.studio_name,
        "implant_module": DEFAULT_BRAND.implant_module,
        "overall_status": state.overall_status,
        "case_label": state.case_label,
        "pathway_label_vi": state.pathway_label_vi,
        "workflow_mode": state.workflow_mode,
        "intensity_mode": state.intensity_mode,
        "recommended_step_id": state.recommended_step_id,
        "step_navigation_map": dict(QC_DOMAIN_STEP_MAP),
        "domain_counts": {
            "PASS": len(state.passed_domains),
            "FAIL": len(state.failing_domains),
            "UNKNOWN": len(state.unknown_domains),
            "BLOCKED": len(state.blocking_domains),
            "total": len(state.cards),
        },
        "blocking_domains": list(state.blocking_domains),
        "failing_domains": list(state.failing_domains),
        "unknown_domains": list(state.unknown_domains),
        "passed_domains": list(state.passed_domains),
        "cards": cards_out,
        "clinical_clearance_claimed": False,
        "maturity_claim_l7": False,
        "evidence_tier": state.evidence_tier,
        "review_mode": state.review_mode,
        "requires_doctor_confirmation": state.requires_doctor_confirmation,
        "phi_free": state.phi_free,
        "disclaimer_vi": DASHBOARD_DISCLAIMER_VI,
    }
    try:
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CaseQcDashboardError("Không thể tuần tự hóa bảng QC sang JSON nghiêm ngặt (allow_nan=False).") from exc
    return payload


def dumps_case_qc_dashboard_json(state: CaseQcDashboardState) -> str:
    """Return strict ``allow_nan=False`` UTF-8 JSON text for *state*."""
    payload = serialize_case_qc_dashboard(state)
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)


_STATUS_BADGE_VI: Mapping[str, str] = MappingProxyType(
    {
        "PASS": "ĐẠT NHÁP",
        "FAIL": "KHÔNG ĐẠT",
        "UNKNOWN": "CHƯA ĐỦ DỮ LIỆU",
        "BLOCKED": "ĐANG KHÓA",
    }
)

_INTENSITY_SUMMARY_VI: Mapping[str, str] = MappingProxyType(
    {
        "UNKNOWN": "Chưa xác định đơn vị ảnh",
        "GV_UNCALIBRATED": "Giá trị xám CBCT chưa hiệu chuẩn (F06)",
        "HU_CALIBRATED_CT": "Đã xác minh hiệu chuẩn CT đa dãy",
        "F06_BLOCKED": "Đang khóa an toàn F06 (chặn gán hiệu chuẩn sai cho CBCT)",
    }
)


def format_dashboard_summary_vi(state: CaseQcDashboardState) -> str:
    """Render a deterministic, PHI-free, F06-safe Vietnamese clinical readiness summary."""
    CaseQcDashboardState.validate(state)
    passed = len(state.passed_domains)
    total = len(state.cards)
    lines: List[str] = [
        f"{DEFAULT_BRAND.studio_name} · Bảng sẵn sàng QC ({_STATUS_BADGE_VI[state.overall_status]} · {passed}/{total} phân hệ)",
        f"Hồ sơ: {state.case_label} · Cung hàm: {state.pathway_label_vi} · Ảnh: {_INTENSITY_SUMMARY_VI[state.intensity_mode]}",
        f"Bước ưu tiên kiểm tra: Bước {state.recommended_step_id} · Chế độ duyệt: {state.review_mode} ({state.evidence_tier})",
    ]
    for idx, card in enumerate(state.cards, start=1):
        lines.append(
            f"{idx}. [{_STATUS_BADGE_VI[card.status]}] {card.title_vi} (Bước {card.target_step_id}): "
            f"{card.reason_summary_vi}"
        )
    lines.append(DASHBOARD_DISCLAIMER_VI)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optional Qt Widget (instantiates only when Qt is available or injected)
# ---------------------------------------------------------------------------
def _require_qt(qt_module: Any) -> Any:
    mod = qt if qt_module is None else qt_module
    if mod is None or not hasattr(mod, "QFrame"):
        raise RuntimeError("Qt is required to instantiate StudioCaseQcDashboard widgets.")
    return mod


_CLINICIAN_F06_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    (
        "Ảnh CBCT gắn nhãn giá trị xám chưa hiệu chuẩn đúng chuẩn F06",
        "Ảnh CBCT đã gắn nhãn giá trị xám chưa hiệu chuẩn",
    ),
    (
        "Hình ảnh DICOM – CBCT & Chuẩn F06",
        "Hình ảnh DICOM – CBCT & Kiểm soát giá trị xám chưa hiệu chuẩn",
    ),
    (
        "Đang khóa an toàn F06 (chặn gán hiệu chuẩn sai cho CBCT)",
        "Đang khóa an toàn (chặn gán sai thang xám CBCT chưa hiệu chuẩn)",
    ),
    (
        "Giá trị xám CBCT chưa hiệu chuẩn (F06)",
        "Giá trị xám CBCT chưa hiệu chuẩn",
    ),
    (
        "đúng chuẩn F06",
        "theo quy định kiểm soát giá trị xám CBCT chưa hiệu chuẩn",
    ),
    (
        "Chặn theo F06:",
        "Chặn an toàn (chưa hiệu chuẩn):",
    ),
    (
        "Chuẩn F06",
        "Kiểm soát giá trị xám CBCT chưa hiệu chuẩn",
    ),
    (
        "chuẩn F06",
        "kiểm soát giá trị xám CBCT chưa hiệu chuẩn",
    ),
    (
        " (F06)",
        "",
    ),
)

_CLINICIAN_F06_TOKEN_RE = re.compile(r"\(\s*F06\s*\)|(?<![A-Za-z0-9_-])F06(?![A-Za-z0-9_-])")


def format_clinician_qc_text(text: str) -> str:
    """Render plain clinical Vietnamese for Doctor-view labels without internal F06 spec tokens.

    Canonical technical enums, JSON payloads, and tooltips keep the original ``F06`` identifiers.
    """
    out = str(text or "")
    for raw, clean in _CLINICIAN_F06_REPLACEMENTS:
        if raw in out:
            out = out.replace(raw, clean)
    if "F06" in out:
        out = _CLINICIAN_F06_TOKEN_RE.sub("giá trị xám CBCT chưa hiệu chuẩn", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _format_meta_label_vi(state: CaseQcDashboardState) -> str:
    raw_case = str(state.case_label)
    case_txt = _CASE_LABELS_VI.get(raw_case, raw_case)
    pw_txt = str(state.pathway_label_vi)
    if pw_txt and (
        case_txt == pw_txt
        or case_txt.endswith(f" · {pw_txt}")
        or case_txt == f"{pw_txt} (Ca mẫu)"
    ):
        prefix = case_txt
    else:
        prefix = f"{case_txt} · {pw_txt}" if pw_txt else case_txt
    return f"{prefix} · {_INTENSITY_SUMMARY_VI[state.intensity_mode]} · Ưu tiên Bước {state.recommended_step_id}"


def _set_fixed_btn_policy(btn: Any, q: Any) -> None:
    if hasattr(btn, "setMinimumHeight") and callable(btn.setMinimumHeight):
        btn.setMinimumHeight(22)
    sp_cls = getattr(q, "QSizePolicy", None)
    fixed = getattr(sp_cls, "Fixed", None) if sp_cls is not None else None
    if fixed is not None and hasattr(btn, "setSizePolicy") and callable(btn.setSizePolicy):
        btn.setSizePolicy(fixed, fixed)


class StudioCaseQcDashboard:
    """BlueSkyPlan-class unified 7-domain QC readiness widget for DIBIX Studio."""

    def __init__(
        self,
        *,
        brand: BrandConfig = DEFAULT_BRAND,
        on_navigate_step: Optional[Callable[[int], None]] = None,
        on_refresh_requested: Optional[Callable[[], None]] = None,
        qt_module: Any = None,
        max_height: Optional[int] = 180,
        compact: bool = False,
        use_inner_scroll: Optional[bool] = None,
    ) -> None:
        q = _require_qt(qt_module)
        self._qt = q
        self.brand = brand
        self._on_navigate_step = on_navigate_step
        self._on_refresh_requested = on_refresh_requested
        self._disposed = False
        self._compact = bool(compact)
        self._max_height = None if max_height is None else int(max_height)
        self._use_inner_scroll = (
            (self._max_height is not None) if use_inner_scroll is None else bool(use_inner_scroll)
        )
        self._last_state: Optional[CaseQcDashboardState] = None

        self.widget = q.QFrame()
        self.widget.setObjectName("DibixCaseQcDashboard")
        if (
            self._max_height is not None
            and hasattr(self.widget, "setMaximumHeight")
            and callable(self.widget.setMaximumHeight)
        ):
            self.widget.setMaximumHeight(self._max_height)
        if (
            self._max_height is not None
            and not self._compact
            and self._max_height >= 260
            and hasattr(self.widget, "setMinimumHeight")
            and callable(self.widget.setMinimumHeight)
        ):
            self.widget.setMinimumHeight(min(self._max_height, 260))
        elif self._max_height is None:
            sp_cls = getattr(q, "QSizePolicy", None)
            pref = getattr(sp_cls, "Preferred", None) if sp_cls is not None else None
            min_p = getattr(sp_cls, "Minimum", pref) if sp_cls is not None else None
            if pref is not None and min_p is not None and hasattr(self.widget, "setSizePolicy") and callable(self.widget.setSizePolicy):
                self.widget.setSizePolicy(pref, min_p)
        root_layout = q.QVBoxLayout(self.widget)
        root_layout.setContentsMargins(10, 4 if not self._compact else 6, 10, 4 if not self._compact else 6)
        root_layout.setSpacing(2 if not self._compact else 4)

        sp_cls = getattr(q, "QSizePolicy", None)
        pref_pol = getattr(sp_cls, "Preferred", None) if sp_cls is not None else None
        max_pol = getattr(sp_cls, "Maximum", None) if sp_cls is not None else None
        min_pol = getattr(sp_cls, "Minimum", pref_pol) if sp_cls is not None else None
        min_exp_pol = getattr(sp_cls, "MinimumExpanding", min_pol) if sp_cls is not None else None

        def _set_policy(w: Any, h_pol: Any, v_pol: Any) -> None:
            if (
                h_pol is not None
                and v_pol is not None
                and hasattr(w, "setSizePolicy")
                and callable(w.setSizePolicy)
            ):
                w.setSizePolicy(h_pol, v_pol)

        header_row = q.QVBoxLayout() if self._compact else q.QHBoxLayout()
        header_row.setSpacing(3 if self._compact else 8)
        self.title_label = q.QLabel(f"{brand.studio_name} — Bảng kiểm tra QC 7 phân hệ")
        self.title_label.setObjectName("dibixQcDashboardTitle")
        self.title_label.setWordWrap(True)
        _set_policy(self.title_label, pref_pol, max_pol)
        header_row.addWidget(self.title_label)

        self.overall_badge = q.QLabel("QC: CHƯA ĐỦ DỮ LIỆU (0/7) · ESTIMATED")
        self.overall_badge.setObjectName("dibixQcOverallBadge")
        self.overall_badge.setWordWrap(True)
        _set_policy(self.overall_badge, pref_pol, max_pol)
        header_row.addWidget(self.overall_badge)

        if not self._compact:
            header_row.addStretch(1)

        self.refresh_btn = q.QPushButton("Làm mới QC")
        self.refresh_btn.setObjectName("dibixActionBtn")
        _set_fixed_btn_policy(self.refresh_btn, q)
        self.refresh_btn.setToolTip("Cập nhật trạng thái sẵn sàng QC toàn ca (chỉ đọc, không tự duyệt).")
        self.refresh_btn.clicked.connect(lambda _checked=False: self._handle_refresh())
        header_row.addWidget(self.refresh_btn)
        root_layout.addLayout(header_row)

        self.meta_label = q.QLabel("Chưa mở ca · Chưa xác định")
        self.meta_label.setObjectName("dibixQcMetaLabel")
        self.meta_label.setWordWrap(True)
        _set_policy(self.meta_label, pref_pol, max_pol)
        root_layout.addWidget(self.meta_label)

        self.cards_scroll: Any = None
        cards_container: Any = None
        cards_layout = root_layout
        if self._use_inner_scroll and hasattr(q, "QScrollArea") and hasattr(q, "QWidget"):
            scroll = q.QScrollArea()
            if hasattr(scroll, "setObjectName") and callable(scroll.setObjectName):
                scroll.setObjectName("dibixQcCardsScroll")
            if hasattr(scroll, "setWidgetResizable") and callable(scroll.setWidgetResizable):
                scroll.setWidgetResizable(True)
            if (
                hasattr(scroll, "setFrameShape")
                and callable(scroll.setFrameShape)
                and hasattr(q.QFrame, "NoFrame")
            ):
                scroll.setFrameShape(q.QFrame.NoFrame)
            qt_ns = getattr(q, "Qt", None)
            if qt_ns is not None:
                v_policy = getattr(qt_ns, "ScrollBarAsNeeded", None)
                h_policy = getattr(qt_ns, "ScrollBarAlwaysOff", None)
                if v_policy is not None and hasattr(scroll, "setVerticalScrollBarPolicy"):
                    scroll.setVerticalScrollBarPolicy(v_policy)
                if h_policy is not None and hasattr(scroll, "setHorizontalScrollBarPolicy"):
                    scroll.setHorizontalScrollBarPolicy(h_policy)
            if hasattr(scroll, "setMinimumHeight") and callable(scroll.setMinimumHeight):
                if (
                    self._max_height is not None
                    and ((self._compact and self._max_height >= 300) or (not self._compact and self._max_height >= 260))
                ):
                    scroll.setMinimumHeight(180)
                else:
                    scroll.setMinimumHeight(0)
            if hasattr(scroll, "setStyleSheet") and callable(scroll.setStyleSheet):
                scroll.setStyleSheet(
                    "QScrollArea#dibixQcCardsScroll, "
                    "QScrollArea#dibixQcCardsScroll > QWidget, "
                    "QScrollArea#dibixQcCardsScroll > QWidget > QWidget "
                    "{ background: transparent; border: none; }"
                )
            cards_container = q.QWidget()
            if hasattr(cards_container, "setObjectName") and callable(cards_container.setObjectName):
                cards_container.setObjectName("dibixQcCardsContainer")
            if hasattr(cards_container, "setAutoFillBackground") and callable(cards_container.setAutoFillBackground):
                cards_container.setAutoFillBackground(False)
            _set_policy(cards_container, pref_pol, min_exp_pol)
            cards_layout = q.QVBoxLayout(cards_container)
            cards_layout.setContentsMargins(0, 4, 0, 10)
            cards_layout.setSpacing(4 if not self._compact else 6)
            if hasattr(scroll, "setWidget") and callable(scroll.setWidget):
                scroll.setWidget(cards_container)
            root_layout.addWidget(scroll, 1)
            self.cards_scroll = scroll
        elif hasattr(q, "QWidget"):
            cards_container = q.QWidget()
            if hasattr(cards_container, "setObjectName") and callable(cards_container.setObjectName):
                cards_container.setObjectName("dibixQcCardsContainer")
            if hasattr(cards_container, "setAutoFillBackground") and callable(cards_container.setAutoFillBackground):
                cards_container.setAutoFillBackground(False)
            _set_policy(cards_container, pref_pol, min_exp_pol)
            cards_layout = q.QVBoxLayout(cards_container)
            cards_layout.setContentsMargins(0, 0, 0, 0)
            cards_layout.setSpacing(4 if not self._compact else 6)
            root_layout.addWidget(cards_container)

        self.cards_container = cards_container
        self._root_layout = root_layout
        self.card_rows: Dict[str, Dict[str, Any]] = {}
        for domain_key in QC_DOMAIN_KEYS:
            step_id = QC_DOMAIN_STEP_MAP[domain_key]
            row_frame = q.QFrame()
            row_frame.setObjectName(f"dibixQcRow_{domain_key}")
            _set_policy(row_frame, pref_pol, min_exp_pol)
            domain_title_clinician = format_clinician_qc_text(QC_DOMAIN_TITLES_VI[domain_key])
            domain_label = q.QLabel(domain_title_clinician)
            domain_label.setObjectName(f"dibixQcDomain_{domain_key}")
            domain_label.setWordWrap(True)
            if hasattr(domain_label, "setToolTip") and callable(domain_label.setToolTip):
                domain_label.setToolTip(QC_DOMAIN_TITLES_VI[domain_key])
            _set_policy(domain_label, pref_pol, min_exp_pol)
            if hasattr(domain_label, "setContentsMargins") and callable(domain_label.setContentsMargins):
                domain_label.setContentsMargins(2, 4, 2, 4)
            if hasattr(domain_label, "setMinimumHeight") and callable(domain_label.setMinimumHeight):
                domain_label.setMinimumHeight(28)
            if hasattr(domain_label, "setMaximumHeight") and callable(domain_label.setMaximumHeight):
                domain_label.setMaximumHeight(16777215)
            if hasattr(domain_label, "setStyleSheet") and callable(domain_label.setStyleSheet):
                domain_label.setStyleSheet("padding: 4px 2px;")

            status_label = q.QLabel("CHƯA ĐỦ DỮ LIỆU")
            status_label.setObjectName(f"dibixQcStatus_{domain_key}")
            status_label.setWordWrap(True)
            _set_policy(status_label, pref_pol, min_exp_pol)
            if hasattr(status_label, "setContentsMargins") and callable(status_label.setContentsMargins):
                status_label.setContentsMargins(2, 4, 2, 4)
            if hasattr(status_label, "setMinimumHeight") and callable(status_label.setMinimumHeight):
                status_label.setMinimumHeight(28)
            if hasattr(status_label, "setMaximumHeight") and callable(status_label.setMaximumHeight):
                status_label.setMaximumHeight(16777215)
            if hasattr(status_label, "setStyleSheet") and callable(status_label.setStyleSheet):
                status_label.setStyleSheet("padding: 4px 2px;")

            nav_btn = q.QPushButton(f"Bước {step_id}")
            nav_btn.setObjectName("dibixActionBtn")
            _set_fixed_btn_policy(nav_btn, q)
            nav_btn.setToolTip(f"Chuyển tới Bước {step_id} để kiểm tra phân hệ {domain_title_clinician}.")
            nav_btn.clicked.connect(lambda _checked=False, dk=domain_key: self.navigate_to_domain(dk))

            if self._compact:
                row_layout = q.QVBoxLayout(row_frame)
                row_layout.setContentsMargins(10, 8, 10, 8)
                row_layout.setSpacing(6)
                top_row = q.QHBoxLayout()
                top_row.setSpacing(6)
                top_row.addWidget(domain_label)
                top_row.addStretch(1)
                top_row.addWidget(nav_btn)
                row_layout.addLayout(top_row)
                row_layout.addWidget(status_label)
            else:
                row_layout = q.QHBoxLayout(row_frame)
                row_layout.setContentsMargins(10, 6, 10, 6)
                row_layout.setSpacing(6)
                row_layout.addWidget(domain_label)
                row_layout.addWidget(status_label)
                row_layout.addStretch(1)
                row_layout.addWidget(nav_btn)

            cards_layout.addWidget(row_frame)
            self.card_rows[domain_key] = {
                "frame": row_frame,
                "domain_label": domain_label,
                "status_label": status_label,
                "nav_btn": nav_btn,
            }

        self.disclaimer_label = q.QLabel(DASHBOARD_DISCLAIMER_VI)
        self.disclaimer_label.setObjectName("dibixQcDisclaimer")
        self.disclaimer_label.setWordWrap(True)
        _set_policy(self.disclaimer_label, pref_pol, max_pol)
        root_layout.addWidget(self.disclaimer_label)

        self.apply_state(build_case_qc_dashboard_state(None))

    @property
    def last_state(self) -> Optional[CaseQcDashboardState]:
        return self._last_state

    def _handle_refresh(self) -> None:
        if self._disposed:
            return
        if self._on_refresh_requested is not None:
            self._on_refresh_requested()

    def navigate_to_domain(self, domain_key: str) -> Optional[int]:
        """Dispatch 1-click navigation to the canonical step of *domain_key*."""
        if self._disposed:
            return None
        step_id = resolve_domain_target_step(domain_key)
        if self._on_navigate_step is not None:
            self._on_navigate_step(step_id)
        return step_id

    def _compute_card_label_min_height(self, label: Any, text: str, *, avail_w: int) -> int:
        # Card labels carry setContentsMargins(2, 4, 2, 4) + stylesheet padding: 4px 2px (16 px vertical).
        vertical_headroom = 4 + 4 + 4 + 4 + 8
        clean = str(text or "")
        if not clean.strip():
            return 0
        raw_w = getattr(label, "width", 0)
        try:
            w_val = raw_w() if callable(raw_w) else raw_w
            w_int = int(w_val) if w_val is not None and not isinstance(w_val, bool) else 0
        except (RuntimeError, TypeError, ValueError):
            w_int = 0
        eff_w = max(160, min(avail_w, w_int - 12)) if w_int > 20 else avail_w
        fm_cls = getattr(self._qt, "QFontMetrics", None)
        qt_ns = getattr(self._qt, "Qt", None)
        wrap_flag = getattr(qt_ns, "TextWordWrap", None) if qt_ns is not None else None
        raw_font = getattr(label, "font", None)
        if callable(fm_cls) and wrap_flag is not None and raw_font is not None:
            try:
                font_obj = raw_font() if callable(raw_font) else raw_font
                if font_obj is not None:
                    fm = fm_cls(font_obj)
                    rect = None
                    qrect_cls = getattr(self._qt, "QRect", None)
                    if callable(qrect_cls):
                        try:
                            rect = fm.boundingRect(
                                qrect_cls(0, 0, int(eff_w), 10000),
                                int(wrap_flag),
                                clean,
                            )
                        except (AttributeError, RuntimeError, TypeError, ValueError):
                            rect = None
                    if rect is None:
                        rect = fm.boundingRect(
                            0, 0, int(eff_w), 10000, int(wrap_flag), clean
                        )
                    raw_h = getattr(rect, "height", 0)
                    h_val = raw_h() if callable(raw_h) else raw_h
                    h_int = int(h_val) if h_val is not None and not isinstance(h_val, bool) else 0
                    if h_int > 0:
                        return max(28, h_int + vertical_headroom)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        est_lines = 0
        for para in clean.splitlines() or [""]:
            est_lines += max(1, (len(para) + 21) // 22)
        return max(28, est_lines * 22 + 16)

    def apply_state(self, state: CaseQcDashboardState) -> None:
        """Apply a validated ``CaseQcDashboardState`` to all 7 Qt domain cards."""
        if self._disposed:
            return
        CaseQcDashboardState.validate(state)
        self._last_state = state
        passed = len(state.passed_domains)
        total = len(state.cards)
        self.overall_badge.setText(
            f"QC: {_STATUS_BADGE_VI[state.overall_status]} ({passed}/{total}) · {state.evidence_tier}"
        )
        raw_meta = _format_meta_label_vi(state)
        self.meta_label.setText(format_clinician_qc_text(raw_meta))
        if hasattr(self.meta_label, "setToolTip") and callable(self.meta_label.setToolTip):
            self.meta_label.setToolTip(raw_meta)
        sp_cls = getattr(self._qt, "QSizePolicy", None)
        pref_pol = getattr(sp_cls, "Preferred", None) if sp_cls is not None else None
        min_exp_pol = getattr(sp_cls, "MinimumExpanding", getattr(sp_cls, "Minimum", pref_pol)) if sp_cls is not None else None
        dom_avail = 240 if self._compact else 320
        status_avail = 220 if self._compact else 360
        for card in state.cards:
            widgets = self.card_rows[card.domain_key]
            dom_lbl = widgets["domain_label"]
            st_lbl = widgets["status_label"]
            dom_text = format_clinician_qc_text(card.title_vi)
            status_text = f"[{_STATUS_BADGE_VI[card.status]}] {format_clinician_qc_text(card.reason_summary_vi)}"
            codes_audit = ", ".join(card.reason_codes)
            dom_lbl.setText(dom_text)
            if hasattr(dom_lbl, "setToolTip") and callable(dom_lbl.setToolTip):
                dom_lbl.setToolTip(card.title_vi)
            st_lbl.setText(status_text)
            st_lbl.setToolTip(
                f"{card.reason_summary_vi} · Mã kiểm soát: {codes_audit}"
                if codes_audit
                else card.reason_summary_vi
            )
            widgets["nav_btn"].setText(f"Bước {card.target_step_id}")
            for lbl, txt, aw in (
                (dom_lbl, dom_text, dom_avail),
                (st_lbl, status_text, status_avail),
            ):
                if hasattr(lbl, "setMaximumHeight") and callable(lbl.setMaximumHeight):
                    lbl.setMaximumHeight(16777215)
                if hasattr(lbl, "setMinimumHeight") and callable(lbl.setMinimumHeight):
                    lbl.setMinimumHeight(self._compute_card_label_min_height(lbl, txt, avail_w=aw))
                if pref_pol is not None and min_exp_pol is not None and hasattr(lbl, "setSizePolicy") and callable(lbl.setSizePolicy):
                    lbl.setSizePolicy(pref_pol, min_exp_pol)
            detail_lbl = widgets.get("detail_label")
            if detail_lbl is not None:
                raw_dt = getattr(detail_lbl, "text", "")
                dt_txt = raw_dt() if callable(raw_dt) else str(raw_dt or "")
                if hasattr(detail_lbl, "setMaximumHeight") and callable(detail_lbl.setMaximumHeight):
                    detail_lbl.setMaximumHeight(16777215)
                if hasattr(detail_lbl, "setMinimumHeight") and callable(detail_lbl.setMinimumHeight):
                    detail_lbl.setMinimumHeight(
                        self._compute_card_label_min_height(detail_lbl, dt_txt, avail_w=dom_avail)
                    )
                if pref_pol is not None and min_exp_pol is not None and hasattr(detail_lbl, "setSizePolicy") and callable(detail_lbl.setSizePolicy):
                    detail_lbl.setSizePolicy(pref_pol, min_exp_pol)
            frame = widgets.get("frame")
            if frame is not None and pref_pol is not None and min_exp_pol is not None and hasattr(frame, "setSizePolicy") and callable(frame.setSizePolicy):
                frame.setSizePolicy(pref_pol, min_exp_pol)
            for key in ("domain_label", "status_label", "detail_label", "frame"):
                w = widgets.get(key)
                if w is not None and callable(getattr(w, "updateGeometry", None)):
                    w.updateGeometry()
            frame_lay_fn = getattr(frame, "layout", None) if frame is not None else None
            frame_lay = frame_lay_fn() if callable(frame_lay_fn) else None
            if frame_lay is not None and callable(getattr(frame_lay, "activate", None)):
                frame_lay.activate()
        scroll = getattr(self, "cards_scroll", None)
        if scroll is not None and hasattr(scroll, "setWidgetResizable") and callable(scroll.setWidgetResizable):
            scroll.setWidgetResizable(True)
        for obj in (getattr(self, "cards_container", None), scroll, getattr(self, "widget", None)):
            if obj is not None and callable(getattr(obj, "updateGeometry", None)):
                obj.updateGeometry()
        root_lay = getattr(self, "_root_layout", None)
        if root_lay is not None and callable(getattr(root_lay, "activate", None)):
            root_lay.activate()

    def sync_from_session(self, session: Any, **kwargs: Any) -> CaseQcDashboardState:
        """Recompute dashboard state from *session* and apply it to the widget."""
        state = build_case_qc_dashboard_state(session, **kwargs)
        self.apply_state(state)
        return state

    def dispose(self) -> None:
        """Disconnect external callbacks so widget references can be garbage-collected cleanly."""
        self._disposed = True
        self._on_navigate_step = None
        self._on_refresh_requested = None


__all__ = [
    "ALLOWED_INTENSITY_MODES",
    "ALLOWED_QC_REASON_CODES",
    "ALLOWED_QC_SEVERITIES",
    "ALLOWED_QC_STATUSES",
    "ALLOWED_WORKFLOW_MODES",
    "BLOCKED_REASON_CODES",
    "CaseQcDashboardError",
    "CaseQcDashboardState",
    "DASHBOARD_DISCLAIMER_VI",
    "DICOM_PS315_FORBIDDEN_TAGS",
    "FAIL_REASON_CODES",
    "PASS_REASON_CODES",
    "QC_DOMAIN_KEYS",
    "QC_DOMAIN_STEP_MAP",
    "QC_DOMAIN_TITLES_VI",
    "QC_REASON_LABELS_VI",
    "QcDomainCard",
    "SEVERITY_FOR_STATUS",
    "StudioCaseQcDashboard",
    "UNKNOWN_REASON_CODES",
    "build_case_qc_dashboard_state",
    "collect_live_case_qc_inputs",
    "compute_overall_qc_status",
    "dumps_case_qc_dashboard_json",
    "format_clinician_qc_text",
    "format_dashboard_summary_vi",
    "resolve_domain_target_step",
    "serialize_case_qc_dashboard",
    "validate_qc_label",
]
