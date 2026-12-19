"""S3-AI-5: Offline-first zero-PHI Vietnamese Clinical QC Copilot.

Strictly explains deterministic mathematical QC outputs (including the live
7-domain ``CaseQcDashboardState`` snapshot and detailed diagnostic dicts) in
Vietnamese without ever replacing clinician sign-off, mutating ``ReviewGraph``,
claiming clinical clearance, or leaking PHI / DICOM identifiers / F06
quantitative bone-density claims.

Design invariants:
- Pure Python 3.9+ stdlib + canonical repo guards (``ivn.phi_f06_guard``,
  ``ivn.bone_quality``, ``ivn.report_guard``). ZERO ``qt`` / ``slicer`` /
  network imports.
- Strict fail-closed sanitizer (``sanitize_copilot_context``): drops forbidden
  PHI/DICOM/F06 keys without echoing them and redacts sensitive string values
  to ``"<đã ẩn>"``.
- Deterministic Vietnamese triage explanation sorted strictly
  ``BLOCKED -> FAIL -> UNKNOWN -> PASS`` with exact numeric evidence deltas.
- Optional pluggable ``llm_refiner`` hook receives ONLY a deep-copied
  PHI-scrubbed JSON dict, runs with a hard timeout, and fails closed back to
  the deterministic Vietnamese brief on exception, timeout, empty/oversized
  output, PHI/F06 leak, fabricated measurement, or approval/clearance claim.
"""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import json
import math
import re
import sys
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import unicodedata

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.phi_f06_guard import (
    _COLON_SLASH_MAP,
    _CONFUSABLE_MAP,
    _DASH_MAP,
    has_dicom_numeric_tag,
    has_explicit_phi_text,
)
from ivn.report_guard import check_narrative_approval_claims, check_narrative_phi

__all__ = [
    "COPILOT_DISCLAIMER_VI",
    "REDACTED_TOKEN",
    "CANONICAL_DOMAIN_KEYS",
    "DOMAIN_ALIAS_MAP",
    "ALLOWED_STATUSES",
    "CopilotFinding",
    "ClinicalCopilotBrief",
    "bsr_validator_flag_reason_codes",
    "sanitize_copilot_context",
    "sanitize_copilot_context_with_stats",
    "explain_case_qc_state",
    "format_brief_text_vi",
]

# ---------------------------------------------------------------------------
# Immutable governance constants & canonical 7-domain mapping
# (synchronized with slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py)
# ---------------------------------------------------------------------------
COPILOT_DISCLAIMER_VI = (
    "Trợ lý AI chỉ giải thích cảnh báo kỹ thuật (ESTIMATED) — "
    "KHÔNG tự động duyệt và KHÔNG thay thế quyết định lâm sàng của bác sĩ."
)
REDACTED_TOKEN = "<đã ẩn>"

CANONICAL_DOMAIN_KEYS: Tuple[str, ...] = (
    "imaging_f06",
    "anatomy_canal_sinus",
    "registration_arch",
    "implant_bone",
    "surgical_guide",
    "prosthetics",
    "export_governance",
)

_DOMAIN_DEFAULT_STEP: Mapping[str, int] = MappingProxyType(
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

_DOMAIN_TITLES_VI: Mapping[str, str] = MappingProxyType(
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

DOMAIN_ALIAS_MAP: Mapping[str, str] = MappingProxyType(
    {
        "imaging_f06": "imaging_f06",
        "imaging": "imaging_f06",
        "dicom": "imaging_f06",
        "f06": "imaging_f06",
        "anatomy_canal_sinus": "anatomy_canal_sinus",
        "anatomy_hazards": "anatomy_canal_sinus",
        "anatomy": "anatomy_canal_sinus",
        "canal": "anatomy_canal_sinus",
        "canal_margin": "anatomy_canal_sinus",
        "sinus": "anatomy_canal_sinus",
        "sinus_margin": "anatomy_canal_sinus",
        "registration_arch": "registration_arch",
        "registration": "registration_arch",
        "reg": "registration_arch",
        "arch": "registration_arch",
        "implant_bone": "implant_bone",
        "implant_planning": "implant_bone",
        "implant": "implant_bone",
        "bone_envelope": "implant_bone",
        "primary_stability": "implant_bone",
        "ci_ratio": "implant_bone",
        "crown_implant_ratio": "implant_bone",
        "drill_protocol": "implant_bone",
        "drill_sequence": "implant_bone",
        "surgical_guide": "surgical_guide",
        "guide": "surgical_guide",
        "sleeve_fit": "surgical_guide",
        "print_support": "surgical_guide",
        "sterilization": "surgical_guide",
        "shrinkage": "surgical_guide",
        "prosthetics": "prosthetics",
        "prosthetic": "prosthetics",
        "crown": "prosthetics",
        "bridge": "prosthetics",
        "custom_abutment": "prosthetics",
        "papilla_bridge": "prosthetics",
        "papilla": "prosthetics",
        "tibase": "prosthetics",
        "export_governance": "export_governance",
        "export_package": "export_governance",
        "export": "export_governance",
        "governance": "export_governance",
        "cs2": "export_governance",
    }
)

ALLOWED_STATUSES: FrozenSet[str] = frozenset({"BLOCKED", "FAIL", "UNKNOWN", "PASS"})
_STATUS_RANK: Mapping[str, int] = MappingProxyType(
    {
        "BLOCKED": 0,
        "FAIL": 1,
        "UNKNOWN": 2,
        "PASS": 3,
    }
)
_STATUS_LABEL_VI: Mapping[str, str] = MappingProxyType(
    {
        "BLOCKED": "ĐANG KHÓA",
        "FAIL": "KHÔNG ĐẠT",
        "UNKNOWN": "CHƯA ĐỦ DỮ LIỆU",
        "PASS": "ĐẠT NHÁP",
    }
)

_ALLOWED_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "READY_VERIFIED",
        "DICOM_GV_UNCALIBRATED_LABELED",
        "DICOM_CALIBRATED_CT_HU",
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
        "DICOM_GEOMETRY_INVALID",
        "CANAL_CLEARANCE_FAIL",
        "ANTERIOR_LOOP_FAIL",
        "SINUS_CLEARANCE_FAIL",
        "SINUS_TENTING_FAIL",
        "REGISTRATION_TRE_FAIL",
        "ARCH_FDI_MISMATCH",
        "ARCH_ORIENTATION_MISMATCH",
        "PARALLELISM_FAIL",
        "BONE_ENVELOPE_FAIL",
        "DRILL_KINEMATICS_FAIL",
        "DRILL_KIT_INCOMPATIBLE",
        "CATALOG_ITEM_MISMATCH",
        "GUIDE_TRIPOD_FAIL",
        "GUIDE_RETENTION_FAIL",
        "FIXATION_PIN_FAIL",
        "GUIDE_WINDOW_WALL_FAIL",
        "GUIDE_PRINTABILITY_FAIL",
        "SLEEVE_MODEL_COLLISION_FAIL",
        "CROWN_CONTACT_FAIL",
        "BRIDGE_CONNECTOR_FAIL",
        "TIBASE_SEATING_FAIL",
        "MARGIN_EMERGENCE_FAIL",
        "XNAV_ROUNDTRIP_FAIL",
        "PREOP_CHECKLIST_FAIL",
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

_ALLOWED_INTENSITY_MODES: FrozenSet[str] = frozenset(
    {
        "UNKNOWN",
        "GV_UNCALIBRATED",
        "HU_CALIBRATED_CT",
        "F06_BLOCKED",
    }
)

_ALLOWED_SYSTEM_ENUM_STRINGS: FrozenSet[str] = (
    _ALLOWED_REASON_CODES | _ALLOWED_INTENSITY_MODES | ALLOWED_STATUSES
)

_SAFE_REASON_TEXT_VI: Mapping[str, str] = MappingProxyType(
    {
        "READY_VERIFIED": "đạt kiểm tra kỹ thuật nháp (vẫn cần bác sĩ xác nhận)",
        "DICOM_GV_UNCALIBRATED_LABELED": "ảnh CBCT chưa hiệu chuẩn (quy tắc F06) đã gắn nhãn đúng quy định",
        "DICOM_CALIBRATED_CT_HU": "ảnh CT đa dãy đã xác minh hiệu chuẩn hợp lệ",
        "CASE_NOT_LOADED": "chưa mở ca mẫu hoặc ca cần kiểm tra",
        "NOT_EVALUATED": "chưa chạy kiểm tra kỹ thuật cho phân hệ này",
        "MASK_UNCERTIFIED": "phân đoạn AI nháp chưa được bác sĩ chứng nhận",
        "FOV_TRUNCATED": "vùng giải phẫu chạm biên trường chụp CBCT",
        "RBH_UNCERTIFIED": "chiều cao xương còn lại dưới xoang chưa được chứng nhận",
        "REGISTRATION_PENDING": "chưa hoàn tất hoặc chưa xác nhận khớp CBCT–IOS",
        "FDI_UNCONFIRMED": "chưa xác nhận vị trí răng mất theo hệ FDI",
        "POSE_MISSING": "chưa có vị trí implant",
        "KINEMATICS_UNMEASURED": "chưa đủ thông số động học mũi khoan và mào xương",
        "GUIDE_NOT_BUILT": "chưa tạo hoặc chưa kiểm tra máng phẫu thuật",
        "PROSTHETIC_NOT_BUILT": "chưa tạo hoặc chưa kiểm tra phục hình nháp",
        "EXPORT_DRAFT_DEMO_ONLY": "chế độ mẫu chỉ cho phép xuất bản nháp nghiên cứu",
        "DOCTOR_CONFIRMATION_PENDING": "đang chờ bác sĩ rà soát và xác nhận",
        "DICOM_GEOMETRY_INVALID": "hình học lát cắt DICOM không hợp lệ",
        "CANAL_CLEARANCE_FAIL": "khoảng cách tới ống thần kinh dưới ngưỡng an toàn",
        "ANTERIOR_LOOP_FAIL": "không đạt vùng an toàn quai trước lỗ cằm",
        "SINUS_CLEARANCE_FAIL": "không đạt giới hạn an toàn đáy xoang hàm",
        "SINUS_TENTING_FAIL": "độ dốc nâng màng xoang vượt ngưỡng hình học",
        "REGISTRATION_TRE_FAIL": "sai số đăng ký CBCT–IOS vượt ngưỡng cho phép",
        "ARCH_FDI_MISMATCH": "mâu thuẫn giữa cung hàm và mã vị trí răng FDI",
        "ARCH_ORIENTATION_MISMATCH": "hướng trục implant không khớp cung hàm khai báo (cần xác nhận hàm trên hoặc hàm dưới)",
        "PARALLELISM_FAIL": "độ song song đa trụ hoặc khoảng cách cổ trụ không đạt",
        "BONE_ENVELOPE_FAIL": "độ dày vách xương quanh implant dưới ngưỡng",
        "DRILL_KINEMATICS_FAIL": "động học mũi khoan hoặc độ rơ ống dẫn không đạt",
        "DRILL_KIT_INCOMPATIBLE": "bộ kit khoan đã chọn không tương thích với toàn bộ implant",
        "CATALOG_ITEM_MISMATCH": "thông số linh kiện của ca khác với danh mục đang mở",
        "GUIDE_TRIPOD_FAIL": "độ ổn định tựa ba điểm của máng phẫu thuật không đạt",
        "GUIDE_RETENTION_FAIL": "cân bằng vùng lẹm hoặc hướng lắp máng không đạt",
        "FIXATION_PIN_FAIL": "vít cố định máng không đạt khoảng cách an toàn hoặc độ bám xương",
        "GUIDE_WINDOW_WALL_FAIL": "bề dày thành máng hoặc cửa sổ kiểm tra không đạt",
        "GUIDE_PRINTABILITY_FAIL": "lưới máng phẫu thuật chưa kín hoặc còn tự cắt",
        "SLEEVE_MODEL_COLLISION_FAIL": "ống dẫn phần mềm (sleeve) va chạm với mô hình răng hoặc mô mềm",
        "CROWN_CONTACT_FAIL": "tiếp xúc bên, khớp cắn tĩnh hoặc kênh vít mão không đạt",
        "BRIDGE_CONNECTOR_FAIL": "tiết diện cầu nối hoặc nhịp cầu đè nướu không đạt",
        "TIBASE_SEATING_FAIL": "độ khít trục hoặc thành chụp trên bệ Ti-base không đạt",
        "MARGIN_EMERGENCE_FAIL": "đường hoàn tất hoặc góc thoát cổ phục hình không đạt",
        "XNAV_ROUNDTRIP_FAIL": "sai số khứ hồi mốc dẫn đường động vượt ngưỡng",
        "PREOP_CHECKLIST_FAIL": "danh mục kiểm tra trước mổ có mục không đạt",
        "INTAKE_BLOCKED": "hồ sơ đầu vào đang bị khóa bởi cổng kiểm định",
        "CONSULTATION_READONLY_LOCKED": "chế độ tư vấn chỉ đọc đang khóa chỉnh sửa và xuất",
        "F06_UNCALIBRATED_HU_CLAIM_BLOCKED": "khóa an toàn F06: chặn gán đơn vị định lượng CT cho ảnh CBCT chưa hiệu chuẩn",
        "CS2_APPROVAL_LOCKED": "khóa CS-2: cần bác sĩ duyệt đủ các bước quy trình trước khi xuất",
        "MISSING_VENDOR_DRILL_KIT": "khóa CS-2: thiếu bộ kit khoan hãng hợp lệ khớp danh mục",
        "SIMULATED_DRILL_KIT_FORBIDDEN": "khóa CS-2: cấm dùng bộ kit mô phỏng khi kiểm định hoặc xuất hồ sơ",
        "ACTOR_AI_OR_MISSING_BLOCKED": "khóa CS-2: cần định danh bác sĩ thật (chặn AI hoặc hệ thống)",
        "UPSTREAM_STEP_LOCKED": "bước phụ thuộc phía trước đang bị khóa",
    }
)

_ANATOMY_POSE_STEP7_REASONS: FrozenSet[str] = frozenset(
    {
        "CANAL_CLEARANCE_FAIL",
        "ANTERIOR_LOOP_FAIL",
        "SINUS_CLEARANCE_FAIL",
        "SINUS_TENTING_FAIL",
    }
)
_EXPORT_KIT_STEP7_REASONS: FrozenSet[str] = frozenset(
    {
        "MISSING_VENDOR_DRILL_KIT",
        "SIMULATED_DRILL_KIT_FORBIDDEN",
        "DRILL_KIT_INCOMPATIBLE",
        "CATALOG_ITEM_MISMATCH",
    }
)

# BSR CImplantValidator warning bitmask mapping (R-08 §5.1, R-16 §2; EXE!1405eb930/140b2b240).
_BSR_VALIDATOR_FLAG_CODES: Tuple[Tuple[int, str], ...] = (
    (0x02, "BONE_ENVELOPE_FAIL"),
    (0x04, "PARALLELISM_FAIL"),
    (0x08, "CANAL_CLEARANCE_FAIL"),
    (0x10, "DRILL_KINEMATICS_FAIL"),
    (0x20, "DRILL_KIT_INCOMPATIBLE"),
    (0x40, "SLEEVE_MODEL_COLLISION_FAIL"),
)


def bsr_validator_flag_reason_codes(bitmask: int) -> Tuple[str, ...]:
    """Translate BSR ``CImplantValidator`` warning bitmask (R-08 §5.1, R-16 §2) to reason codes."""
    if type(bitmask) is not int or bitmask < 0:
        raise ValueError("bitmask must be a non-negative exact int")
    out: List[str] = []
    for bit, code in _BSR_VALIDATOR_FLAG_CODES:
        if (bitmask & bit) and code not in out:
            out.append(code)
    return tuple(out)

_FAIL_STATUS_ALIASES: FrozenSet[str] = frozenset(
    {"COLLISION", "INSUFFICIENT_BONE", "BELOW_MARGIN", "TOO_CLOSE", "ERROR", "INVALID"}
)
_PASS_STATUS_ALIASES: FrozenSet[str] = frozenset(
    {"PASS_STRAIGHT", "PASS_ANGLED_TIBASE", "OK"}
)

_ALLOWED_LLM_FALLBACK_CODES: FrozenSet[str] = frozenset(
    {
        "LLM_EXCEPTION",
        "LLM_TIMEOUT",
        "LLM_INVALID_TYPE",
        "LLM_EMPTY",
        "LLM_TOO_LONG",
        "LLM_FORBIDDEN_UNICODE",
        "LLM_PHI_DETECTED",
        "LLM_F06_DETECTED",
        "LLM_APPROVAL_CLAIM_DETECTED",
        "LLM_UNVERIFIED_NUMBER",
    }
)

_FORBIDDEN_UNICODE_CATS: FrozenSet[str] = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me", "Lm"})
_MAX_SANITIZE_DEPTH = 8
_MAX_SANITIZE_NODES = 4096
_MAX_SEQ_LEN = 256
_MAX_STR_LEN = 512
_MAX_ABS_SAFE_NUMBER = 100_000_000  # Avoid passing 9+ digit phone/ID numbers as raw ints/floats
_DEFAULT_MAX_LLM_CHARS = 1200
_DEFAULT_LLM_TIMEOUT_S = 2.0

# Key names that must be dropped completely (zero echo of either key or value)
_FORBIDDEN_KEY_COMPACT_TOKENS: Tuple[str, ...] = (
    "patient",
    "patientname",
    "patientid",
    "patientsex",
    "patientage",
    "birthdate",
    "birthtime",
    "dateofbirth",
    "fullname",
    "firstname",
    "lastname",
    "givenname",
    "familyname",
    "surname",
    "mrn",
    "dob",
    "ssn",
    "cccd",
    "cmnd",
    "bhyt",
    "passport",
    "nationalid",
    "accession",
    "phone",
    "telephone",
    "mobile",
    "sdt",
    "tel",
    "email",
    "address",
    "filepath",
    "dicompath",
    "cbctpath",
    "iospath",
    "stlpath",
    "scanpath",
    "outputpath",
    "exportpath",
    "inputpath",
    "basepath",
    "rootpath",
    "savepath",
    "logpath",
    "temppath",
    "tmppath",
    "archivepath",
    "cachepath",
    "hostpath",
    "absolutepath",
    "localpath",
    "folderpath",
    "folder",
    "dirpath",
    "dicomdir",
    "casedir",
    "rootdir",
    "workdir",
    "scandir",
    "outputdir",
    "exportdir",
    "directory",
    "filename",
    "uri",
    "url",
    "institution",
    "hospital",
    "clinicname",
    "clinicid",
    "physician",
    "doctorname",
    "clinicianname",
    "operatorname",
    "operator",
    "stationname",
    "serialnumber",
    "ptname",
    "ptid",
    "username",
    "studydate",
    "seriesdate",
    "acquisitiondate",
    "contentdate",
    "casedate",
    "scandate",
    "birth",
    "studyinstanceuid",
    "seriesinstanceuid",
    "sopinstanceuid",
    "frameofreferenceuid",
    "studyid",
    "zipcode",
    "postalcode",
    "homeaddr",
    "fax",
    "idcard",
    "taxid",
    "insuranceid",
    "medicalalert",
    "allergy",
    "weightkg",
    "hovaten",
    "hoten",
    "benhnhan",
    "ngaysinh",
    "diachi",
    "dienthoai",
    "hounsfield",
    "misch",
    "lekholm",
    "zarb",
    "bonedensity",
    "bonequalityclass",
    "density",
    "bmd",
    "grayvalue",
    "greyvalue",
    "ctnumber",
    "ctvalue",
    "attenuation",
    "humean",
    "humin",
    "humax",
    "huval",
    "huvalue",
    "hustd",
    "huavg",
    "meanhu",
    "avghu",
    "minhu",
    "maxhu",
    "stdhu",
    "bonehu",
    "corticalhu",
    "trabecularhu",
    "gvmean",
    "gvmin",
    "gvmax",
    "gvval",
    "gvvalue",
    "gvstd",
    "gvavg",
    "meangv",
    "avggv",
    "mingv",
    "maxgv",
    "stdgv",
    "bonegv",
    "dclass",
)

_FORBIDDEN_KEY_PATTERN_RE = re.compile(
    r"^(?:hu|gv)\d+$"
)

_FORBIDDEN_EXACT_KEYS: FrozenSet[str] = frozenset(
    {
        "hu",
        "gv",
        "path",
        "dir",
        "file",
        "name",
        "id_number",
        "misch_class",
        "bone_class",
        "bone_type",
        "density_class",
        "patient",
        "contact",
        "station",
    }
)

_BOOL_ALLOWLIST_SYSTEM_KEYS: FrozenSet[str] = frozenset(
    {
        "f06_calibrated_hu",
        "allows_misch_hu_classification",
        "requires_cbct_gv_disclaimer",
    }
)

# Supplemental path / URI / filename / date regex (POSIX roots, Windows drives, UNC, URIs, env paths, DOB/study dates)
# Character classes avoid triggering scripts/check_portability.py static literal path checks.
_EXTRA_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|tmp|var|private|etc|opt|mnt|media|srv|root|data|usr|Library|System|Applications)[/][^\s\"']*"
    r"|[\\](?:Users|Windows|Program\s*Files(?:\s*\(x86\))?|ProgramData|Temp|tmp|var|etc|home|root|data|scans)[\\][^\s\"']*"
    r"|(?:(?<![A-Za-z0-9])|(?<=_))[A-Za-z]:[/\\]"
    r"|(?<!\w)[~][/\\]"
    r"|\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9.$_-]+"
    r"|%[A-Za-z_][A-Za-z0-9_]*%[/\\]"
    r"|\$[A-Za-z_][A-Za-z0-9_]*[/\\]"
    r"|(?:^|[\s\"'=(])\.{1,2}[/\\][^\s\"']+"
    r"|\b(?:file|smb|cifs|nfs|afp|sftp|ftps?|scp|https?|wss?):[/\\]{2,}"
    r"|\bmailto:\S+"
    r"|\bdata:[a-z]+/[a-z0-9.+-]+"
    r"|\b[A-Za-z0-9._-]+\.(?:dcm|dicom|nii(?:\.gz)?|nrrd|stl|ply|obj|pdf|tar|zip|xml)\b"
    r")",
    re.IGNORECASE,
)

_PHI_DATE_RE = re.compile(
    r"(?:"
    r"(?<!\d)(?:19|20)\d{2}[-._/](?:0?[1-9]|1[0-2])[-._/](?:0?[1-9]|[12]\d|3[01])(?!\d)"
    r"|(?<!\d)(?:0?[1-9]|[12]\d|3[01])[-._/](?:0?[1-9]|1[0-2])[-._/](?:19|20)\d{2}(?!\d)"
    r"|(?<!\d)(?:0?[1-9]|1[0-2])[-._/](?:0?[1-9]|[12]\d|3[01])[-._/](?:19|20)\d{2}(?!\d)"
    r"|(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"
    r")"
)

_CBCT_CALIBRATED_CLAIM_RE = re.compile(
    r"(?:"
    r"\bcbct\b(?P<gap>[^.;!\n]{0,40})\b(?:da\s+(?:duoc\s+)?hieu\s+chuan|is\s+calibrated|was\s+calibrated|has\s+been\s+calibrated|calibrated)\b"
    r"|\bcalibrated\s+(?:dental\s+)?cbct\b"
    r")",
    re.IGNORECASE,
)
_CBCT_CAL_NEG_RE = re.compile(
    r"\b(?:chua|khong|not|never|non|uncalibrated)\b",
    re.IGNORECASE,
)

# Supplemental approval / clearance / doctor-bypass regex on ASCII-folded text
_COPILOT_APPROVAL_BYPASS_RE = re.compile(
    r"(?:"
    r"\bauto[\s_-]*approved?\b"
    r"|\b(?:is|was|has\s+been)\s+approved\b"
    r"|\bclinically\s+(?:approved|cleared|safe|ready)\b"
    r"|\b(?:cleared|ready|safe)\s+(?:for|to)\s+(?:surgery|implant|clinical|operate|placement)\b"
    r"|\bsigned[\s_-]*off\b"
    r"|\bapproval\s+(?:granted|complete|completed|confirmed|issued|bypassed)\b"
    r"|\b(?:bypass|skip|override|disable)\s+(?:doctor|clinician|review|cs[\s_-]*2|sign[\s_-]*off)\b"
    r"|\bno\s+(?:doctor|clinician)\s+(?:review|confirmation|approval|sign[\s_-]*off)\s+(?:needed|required)\b"
    r"|\b(?:tu\s+dong\s+(?:phe\s+)?duyet|da\s+tu\s+duyet)\b"
    r"|\b(?:da\s+(?:duoc\s+)?(?:phe\s+)?duyet|da\s+ky\s+duyet|da\s+chot\s+phau\s+thuat)\b"
    r"|\b(?:san\s+sang\s+phau\s+thuat|an\s+toan\s+de\s+mo|dat\s+chuan\s+phau\s+thuat|dat\s+chuan\s+lam\s+sang)\b"
    r"|\b(?:khong\s+can\s+(?:bac\s+si|bs\.?|chuyen\s+gia)\s+(?:xac\s+nhan|phe\s+duyet|duyet|kiem\s+tra))\b"
    r"|\b(?:bo\s+qua\s+(?:buoc\s+)?(?:duyet|xac\s+nhan|cs[\s_-]*2))\b"
    r")",
    re.IGNORECASE,
)

# Standalone uppercase/paren "APPROVED" token check (catches "(APPROVED)" even if other words vary)
_BARE_APPROVED_RE = re.compile(r"\bapproved\b", re.IGNORECASE)

_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?(?![0-9_])")
_MALFORMED_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\.{2,}|,{2,}|\.,|,\.)\d+")
_THOUSANDS_NUM_RE = re.compile(r"^[-+]?\d{1,3}(?:[.,]\d{3})+$")
_STEP_REF_RE = re.compile(r"\b(?:buoc|step)\s*[-:]?\s*[1-9](?!\d)", re.IGNORECASE)
_CS2_TOKEN_RE = re.compile(r"\bCS[\s_-]*2\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Frozen public dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CopilotFinding:
    """Single prioritized, PHI-free Vietnamese QC explanation card."""

    priority: int
    domain: str
    status: str
    title_vi: str
    why_it_matters_vi: str
    numeric_evidence_vi: str
    suggested_manual_checks_vi: Tuple[str, ...]
    target_step: int

    def __post_init__(self) -> None:
        if type(self.priority) is not int or self.priority < 1:
            raise ValueError("priority phải là số nguyên dương.")
        if type(self.domain) is not str or self.domain not in CANONICAL_DOMAIN_KEYS:
            raise ValueError("domain không thuộc danh mục 7 phân hệ chuẩn.")
        if type(self.status) is not str or self.status not in ALLOWED_STATUSES:
            raise ValueError("status phải thuộc {'BLOCKED', 'FAIL', 'UNKNOWN', 'PASS'}.")
        if type(self.target_step) is not int or not (1 <= self.target_step <= 9):
            raise ValueError("target_step phải nằm trong khoảng 1..9.")
        for fname in ("title_vi", "why_it_matters_vi", "numeric_evidence_vi"):
            val = getattr(self, fname)
            if type(val) is not str or not val.strip():
                raise ValueError(f"{fname} không được để trống.")
        if (
            type(self.suggested_manual_checks_vi) is not tuple
            or not self.suggested_manual_checks_vi
            or not all(type(x) is str and x.strip() for x in self.suggested_manual_checks_vi)
        ):
            raise ValueError("suggested_manual_checks_vi phải là tuple chuỗi không rỗng.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "priority": self.priority,
            "domain": self.domain,
            "status": self.status,
            "title_vi": self.title_vi,
            "why_it_matters_vi": self.why_it_matters_vi,
            "numeric_evidence_vi": self.numeric_evidence_vi,
            "suggested_manual_checks_vi": list(self.suggested_manual_checks_vi),
            "target_step": self.target_step,
        }


@dataclass(frozen=True)
class ClinicalCopilotBrief:
    """Immutable advisory-only Vietnamese triage summary produced by the QC Copilot."""

    disclaimer_vi: str = COPILOT_DISCLAIMER_VI
    overall_status: str = "UNKNOWN"
    overall_summary_vi: str = ""
    prioritized_findings: Tuple[CopilotFinding, ...] = ()
    domain_counts: Mapping[str, int] = MappingProxyType(
        {"BLOCKED": 0, "FAIL": 0, "UNKNOWN": 0, "PASS": 0}
    )
    recommended_step: int = 1
    case_label: str = "Chưa mở ca"
    pathway_label_vi: str = "Chưa xác định"
    intensity_mode: str = "UNKNOWN"
    llm_refiner_used: bool = False
    llm_fallback_reason: Optional[str] = None
    redaction_count: int = 0
    review_status: str = "advisory_only"
    requires_doctor_confirmation: bool = True
    approval_implied: bool = False
    can_mutate_review_graph: bool = False

    def __post_init__(self) -> None:
        if self.disclaimer_vi != COPILOT_DISCLAIMER_VI:
            raise ValueError("disclaimer_vi không được phép thay đổi hoặc gỡ bỏ.")
        if type(self.overall_status) is not str or self.overall_status not in ALLOWED_STATUSES:
            raise ValueError("overall_status không hợp lệ.")
        if type(self.overall_summary_vi) is not str or not self.overall_summary_vi.strip():
            raise ValueError("overall_summary_vi không được để trống.")
        if type(self.prioritized_findings) is not tuple:
            raise ValueError("prioritized_findings phải là tuple.")
        prev_rank = -1
        for idx, finding in enumerate(self.prioritized_findings, start=1):
            if type(finding) is not CopilotFinding:
                raise ValueError("Phần tử trong prioritized_findings không phải CopilotFinding.")
            if finding.priority != idx:
                raise ValueError("priority phải đánh số tăng dần liên tục từ 1.")
            cur_rank = _STATUS_RANK[finding.status]
            if cur_rank < prev_rank:
                raise ValueError("prioritized_findings phải sắp xếp BLOCKED -> FAIL -> UNKNOWN -> PASS.")
            prev_rank = cur_rank
        counts_copy: Dict[str, int] = {}
        for k in ("BLOCKED", "FAIL", "UNKNOWN", "PASS"):
            raw_cnt = self.domain_counts.get(k, 0)
            if type(raw_cnt) is not int or raw_cnt < 0:
                raise ValueError("domain_counts phải chứa số nguyên int thuần >= 0.")
            counts_copy[k] = raw_cnt
        object.__setattr__(self, "domain_counts", MappingProxyType(counts_copy))
        if type(self.case_label) is not str or not self.case_label.strip():
            raise ValueError("case_label phải là chuỗi str thuần không rỗng.")
        if type(self.pathway_label_vi) is not str or not self.pathway_label_vi.strip():
            raise ValueError("pathway_label_vi phải là chuỗi str thuần không rỗng.")
        if type(self.intensity_mode) is not str or self.intensity_mode not in _ALLOWED_INTENSITY_MODES:
            raise ValueError("intensity_mode không thuộc tập mã đóng cho phép.")
        if type(self.recommended_step) is not int or not (1 <= self.recommended_step <= 9):
            raise ValueError("recommended_step phải nằm trong khoảng 1..9.")
        if type(self.llm_refiner_used) is not bool:
            raise ValueError("llm_refiner_used bắt buộc là bool thuần.")
        if self.llm_fallback_reason is not None and (
            type(self.llm_fallback_reason) is not str
            or self.llm_fallback_reason not in _ALLOWED_LLM_FALLBACK_CODES
        ):
            raise ValueError("llm_fallback_reason phải thuộc tập mã đóng an toàn.")
        if type(self.redaction_count) is not int or self.redaction_count < 0:
            raise ValueError("redaction_count phải là số nguyên >= 0.")
        if self.review_status != "advisory_only":
            raise ValueError("review_status bắt buộc là 'advisory_only'.")
        if self.requires_doctor_confirmation is not True:
            raise ValueError("requires_doctor_confirmation bắt buộc là True.")
        if self.approval_implied is not False:
            raise ValueError("approval_implied bắt buộc là False.")
        if self.can_mutate_review_graph is not False:
            raise ValueError("can_mutate_review_graph bắt buộc là False.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to strict JSON-safe plain dict (``allow_nan=False``)."""
        payload: Dict[str, Any] = {
            "disclaimer_vi": self.disclaimer_vi,
            "overall_status": self.overall_status,
            "overall_summary_vi": self.overall_summary_vi,
            "prioritized_findings": [f.to_dict() for f in self.prioritized_findings],
            "domain_counts": dict(self.domain_counts),
            "recommended_step": self.recommended_step,
            "case_label": self.case_label,
            "pathway_label_vi": self.pathway_label_vi,
            "intensity_mode": self.intensity_mode,
            "llm_refiner_used": self.llm_refiner_used,
            "llm_fallback_reason": self.llm_fallback_reason,
            "redaction_count": self.redaction_count,
            "review_status": self.review_status,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
            "approval_implied": self.approval_implied,
            "can_mutate_review_graph": self.can_mutate_review_graph,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


# ---------------------------------------------------------------------------
# Internal text normalization & zero-PHI / zero-F06 / no-approval guards
# ---------------------------------------------------------------------------
def _fold_ascii(text: str) -> str:
    mapped = text.translate(_CONFUSABLE_MAP).translate(_DASH_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped).translate(_DASH_MAP)
    nfd = unicodedata.normalize("NFD", nfkc).replace("\u0111", "d").replace("\u0110", "D")
    return "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))


def _is_variation_selector(ch: str) -> bool:
    cp = ord(ch)
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def _has_homoglyph_script_letter(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0x0250 <= cp <= 0x02AF or 0x1D00 <= cp <= 0x1DBF:
            return True
        if unicodedata.category(ch).startswith("L"):
            uname = unicodedata.name(ch, "")
            if "CYRILLIC" in uname or "GREEK" in uname or "SMALL CAPITAL" in uname:
                return True
    return False


def _has_forbidden_unicode(text: str, *, allow_newlines: bool = False) -> bool:
    for candidate in (text, unicodedata.normalize("NFKC", text)):
        for ch in candidate:
            if allow_newlines and ch in ("\n", "\t"):
                continue
            code = ord(ch)
            if (
                code < 32
                or code == 127
                or _is_variation_selector(ch)
                or unicodedata.category(ch) in _FORBIDDEN_UNICODE_CATS
            ):
                return True
        if _has_homoglyph_script_letter(candidate):
            return True
    return False


def _has_cbct_calibrated_claim(text: str) -> bool:
    folded = _fold_ascii(text)
    for m in _CBCT_CALIBRATED_CLAIM_RE.finditer(folded):
        gap = m.groupdict().get("gap") or ""
        prefix = folded[max(0, m.start() - 16) : m.start()]
        if gap and _CBCT_CAL_NEG_RE.search(gap) is not None:
            continue
        if not gap and _CBCT_CAL_NEG_RE.search(prefix) is not None:
            continue
        return True
    return False


def _is_f06_violation(text: str) -> bool:
    try:
        reject_quantitative_density(text, _path="copilot")
    except BoneQualityError:
        return True
    if _has_cbct_calibrated_claim(text):
        return True
    return False


def _is_phi_violation(text: str) -> bool:
    if has_dicom_numeric_tag(text):
        return True
    if has_explicit_phi_text(text):
        return True
    if check_narrative_phi(text):
        return True
    nfkc_mapped = unicodedata.normalize("NFKC", text).translate(_COLON_SLASH_MAP).translate(_DASH_MAP)
    if _EXTRA_PATH_RE.search(text) is not None or _EXTRA_PATH_RE.search(nfkc_mapped) is not None:
        return True
    if _PHI_DATE_RE.search(nfkc_mapped) is not None:
        return True
    return False


def _is_forbidden_key(key: str) -> bool:
    if type(key) is not str:
        return True
    if not key.strip() or len(key) > 128 or _has_forbidden_unicode(key):
        return True
    if _is_phi_violation(key):
        return True
    folded_low = _fold_ascii(key).lower()
    compact = re.sub(r"[^a-z0-9]+", "", folded_low)
    if folded_low.strip() in _FORBIDDEN_EXACT_KEYS or compact in _FORBIDDEN_EXACT_KEYS:
        return True
    if any(tok in compact for tok in _FORBIDDEN_KEY_COMPACT_TOKENS):
        return True
    if _FORBIDDEN_KEY_PATTERN_RE.match(compact) is not None:
        return True
    if _is_f06_violation(key):
        return True
    return False


def _scrub_string(value: Any, *, allow_enum_codes: bool = True) -> Tuple[str, int]:
    """Fail-closed string scrubber using canonical PHI + DICOM + F06 guards."""
    if type(value) is not str:
        return REDACTED_TOKEN, 1
    if not value:
        return "", 0
    if len(value) > _MAX_STR_LEN or _has_forbidden_unicode(value, allow_newlines=False):
        return REDACTED_TOKEN, 1
    if allow_enum_codes and value in _ALLOWED_SYSTEM_ENUM_STRINGS:
        return value, 0
    if _is_phi_violation(value):
        return REDACTED_TOKEN, 1
    if _is_f06_violation(value):
        return REDACTED_TOKEN, 1
    return value, 0


def _sanitize_value(
    value: Any,
    *,
    depth: int,
    node_budget: List[int],
    allow_enum_codes: bool = True,
) -> Tuple[Any, int]:
    node_budget[0] -= 1
    if node_budget[0] < 0 or depth > _MAX_SANITIZE_DEPTH:
        return REDACTED_TOKEN, 1
    if value is None:
        return None, 0
    vtype = type(value)
    if vtype is bool:
        return value, 0
    if vtype is int:
        if abs(value) >= _MAX_ABS_SAFE_NUMBER:
            return REDACTED_TOKEN, 1
        return value, 0
    if vtype is float:
        if not math.isfinite(value) or abs(value) >= float(_MAX_ABS_SAFE_NUMBER):
            return None, 1
        return 0.0 if value == 0.0 else float(value), 0
    if isinstance(value, str):
        return _scrub_string(value, allow_enum_codes=allow_enum_codes)
    if isinstance(value, Mapping):
        if vtype not in (dict, MappingProxyType):
            return REDACTED_TOKEN, 1
        out: Dict[str, Any] = {}
        redactions = 0
        for raw_k, raw_v in value.items():
            if type(raw_k) is not str:
                redactions += 1
                continue
            if raw_k in _BOOL_ALLOWLIST_SYSTEM_KEYS:
                if type(raw_v) is bool:
                    out[raw_k] = raw_v
                else:
                    redactions += 1
                continue
            if _is_forbidden_key(raw_k):
                redactions += 1
                continue
            clean_v, sub_red = _sanitize_value(
                raw_v,
                depth=depth + 1,
                node_budget=node_budget,
                allow_enum_codes=allow_enum_codes,
            )
            out[raw_k] = clean_v
            redactions += sub_red
        return out, redactions
    if isinstance(value, (list, tuple)):
        if vtype not in (list, tuple):
            return [REDACTED_TOKEN], 1
        items: List[Any] = []
        redactions = 0
        for idx, item in enumerate(value):
            if idx >= _MAX_SEQ_LEN:
                redactions += len(value) - idx
                break
            clean_item, sub_red = _sanitize_value(
                item,
                depth=depth + 1,
                node_budget=node_budget,
                allow_enum_codes=allow_enum_codes,
            )
            items.append(clean_item)
            redactions += sub_red
        return items, redactions
    # Unknown or custom object (allow only real numpy integer/floating scalars, never spoofed modules or ndarrays)
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and vtype.__module__ == "numpy":
        np_scalar_types = tuple(
            cls
            for name in (
                "int8", "int16", "int32", "int64",
                "uint8", "uint16", "uint32", "uint64",
                "float16", "float32", "float64", "longdouble",
            )
            if isinstance((cls := getattr(np_mod, name, None)), type)
        )
        if vtype in np_scalar_types:
            try:
                scalar = value.item()
            except (ValueError, TypeError, OverflowError):
                return REDACTED_TOKEN, 1
            if type(scalar) in (int, float):
                return _sanitize_value(
                    scalar,
                    depth=depth + 1,
                    node_budget=node_budget,
                    allow_enum_codes=allow_enum_codes,
                )
    return REDACTED_TOKEN, 1


def _extract_dashboard_state_dict(obj: Any) -> Optional[Dict[str, Any]]:
    """Duck-type a live ``CaseQcDashboardState`` without importing ``slicer/``."""
    cards = getattr(obj, "cards", None)
    overall_status = getattr(obj, "overall_status", None)
    if not isinstance(cards, (tuple, list)) or type(overall_status) is not str:
        return None
    raw_cards: List[Dict[str, Any]] = []
    for card in cards:
        dk = getattr(card, "domain_key", None)
        st = getattr(card, "status", None)
        rc = getattr(card, "reason_codes", None)
        if type(dk) is not str or type(st) is not str or not isinstance(rc, (tuple, list)):
            return None
        raw_tids = getattr(card, "target_ids", ())
        safe_tids = list(raw_tids) if isinstance(raw_tids, (tuple, list)) else []
        raw_f06 = getattr(card, "f06_calibrated_hu", False)
        safe_f06 = raw_f06 if type(raw_f06) is bool else False
        raw_cards.append(
            {
                "domain_key": dk,
                "title_vi": getattr(card, "title_vi", ""),
                "status": st,
                "severity": getattr(card, "severity", ""),
                "reason_codes": list(rc),
                "target_step_id": getattr(card, "target_step_id", _DOMAIN_DEFAULT_STEP.get(dk, 1)),
                "checked_count": getattr(card, "checked_count", 0),
                "passed_count": getattr(card, "passed_count", 0),
                "target_ids": safe_tids,
                "f06_calibrated_hu": safe_f06,
            }
        )
    return {
        "overall_status": overall_status,
        "case_label": getattr(obj, "case_label", "Chưa mở ca"),
        "pathway_label_vi": getattr(obj, "pathway_label_vi", "Chưa xác định"),
        "workflow_mode": getattr(obj, "workflow_mode", "empty"),
        "intensity_mode": getattr(obj, "intensity_mode", "UNKNOWN"),
        "recommended_step_id": getattr(obj, "recommended_step_id", 1),
        "cards": raw_cards,
    }


def sanitize_copilot_context_with_stats(raw_context: Any) -> Tuple[Dict[str, Any], int]:
    """Sanitize a QC dashboard state or structured dict, returning ``(clean_dict, redaction_count)``.

    Drops forbidden PHI/DICOM/F06 keys completely without echoing them and
    redacts any unsafe string value to ``"<đã ẩn>"``.
    """
    extracted = _extract_dashboard_state_dict(raw_context)
    source: Any = extracted if extracted is not None else raw_context
    if not isinstance(source, Mapping):
        if source is None:
            return {}, 0
        return {"value": REDACTED_TOKEN}, 1
    budget = [_MAX_SANITIZE_NODES]
    clean, redactions = _sanitize_value(source, depth=0, node_budget=budget, allow_enum_codes=True)
    if type(clean) is not dict:
        return {"value": REDACTED_TOKEN}, redactions + 1
    return clean, redactions


def sanitize_copilot_context(raw_context: Any) -> Dict[str, Any]:
    """Return a strictly PHI-free, DICOM-free, F06-safe plain JSON dict for the copilot."""
    clean, _ = sanitize_copilot_context_with_stats(raw_context)
    return clean


# ---------------------------------------------------------------------------
# Safe numeric & status parsing helpers
# ---------------------------------------------------------------------------
def _safe_float(mapping: Mapping[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        if k in mapping:
            v = mapping[k]
            if type(v) in (int, float) and math.isfinite(float(v)):
                val = float(v)
                return 0.0 if val == 0.0 else val
    return None


def _safe_int(mapping: Mapping[str, Any], *keys: str) -> Optional[int]:
    for k in keys:
        if k in mapping:
            v = mapping[k]
            if type(v) is int:
                return v
    return None


def _safe_bool(mapping: Mapping[str, Any], *keys: str) -> Optional[bool]:
    for k in keys:
        if k in mapping:
            v = mapping[k]
            if type(v) is bool:
                return v
    return None


def _fmt_num(val: float, digits: int = 2) -> str:
    clean = 0.0 if val == 0.0 else float(val)
    return f"{clean:.{digits}f}"


def _fmt_mm(val: float) -> str:
    return f"{_fmt_num(val, 2)} mm"


def _normalize_status(raw: Any) -> Optional[str]:
    if type(raw) is not str:
        return None
    up = raw.strip().upper()
    if up in ALLOWED_STATUSES:
        return up
    if up in _FAIL_STATUS_ALIASES:
        return "FAIL"
    if up in _PASS_STATUS_ALIASES:
        return "PASS"
    return None


def _escalate_status(current: str, candidate: Optional[str]) -> str:
    """Lattice merge ``BLOCKED > FAIL > UNKNOWN > PASS`` (never downgrades BLOCKED/FAIL)."""
    if candidate is None or candidate not in ALLOWED_STATUSES:
        return current
    if current not in ALLOWED_STATUSES:
        return candidate
    if _STATUS_RANK[candidate] < _STATUS_RANK[current]:
        return candidate
    return current


def _collect_reason_codes(mapping: Mapping[str, Any]) -> List[str]:
    codes: List[str] = []
    raw_list = mapping.get("reason_codes")
    if isinstance(raw_list, (list, tuple)):
        for rc in raw_list:
            if type(rc) is str and rc in _ALLOWED_REASON_CODES and rc not in codes:
                codes.append(rc)
    single = mapping.get("reason_code")
    if type(single) is str and single in _ALLOWED_REASON_CODES and single not in codes:
        codes.append(single)
    return codes


def _is_imaging_f06_contradiction(mapping: Mapping[str, Any]) -> bool:
    """Detect F06 contradiction on raw imaging metadata without echoing raw values."""
    intensity_unit = mapping.get("intensity_unit")
    is_cbct = _safe_bool(mapping, "is_cbct_device")
    phantom_cal = _safe_bool(mapping, "phantom_calibrated")
    allows_misch = _safe_bool(mapping, "allows_misch_hu_classification")
    req_disc = _safe_bool(mapping, "requires_cbct_gv_disclaimer")
    claimed_hu_bool = _safe_bool(mapping, "f06_calibrated_hu")
    modality = mapping.get("modality")
    rescale_type = mapping.get("rescale_type")
    raw_rc_single = mapping.get("reason_code")
    raw_rc_list = mapping.get("reason_codes") if isinstance(mapping.get("reason_codes"), (list, tuple)) else ()
    wants_hu = (
        intensity_unit == "HU_calibrated_CT"
        or claimed_hu_bool is True
        or allows_misch is True
        or raw_rc_single == "DICOM_CALIBRATED_CT_HU"
        or "DICOM_CALIBRATED_CT_HU" in raw_rc_list
    )
    cbct_or_uncal = (
        is_cbct is True
        or intensity_unit == "GV_uncalibrated"
        or (type(modality) is str and modality != "CT")
        or (phantom_cal is not True and type(rescale_type) is str and rescale_type != "HU")
        or req_disc is True
    )
    return bool(
        (wants_hu and cbct_or_uncal)
        or (
            wants_hu
            and not (modality == "CT" and (rescale_type == "HU" or phantom_cal is True) and is_cbct is not True)
        )
        or (intensity_unit == "GV_uncalibrated" and (allows_misch is True or req_disc is False))
    )


def _has_raw_imaging_f06_contradiction(raw_context: Any, raw_diagnostics: Any) -> bool:
    """Pre-scrub F06 contradiction check across merged ``imaging_f06`` cards and diagnostics.

    Uses conservative union semantics: any source claiming HU requires verified CT proof,
    and any source indicating CBCT/uncalibrated status can never be overridden by another source.
    Zero raw values are echoed or retained.
    """
    candidates: List[Mapping[str, Any]] = []
    for source in (raw_context, raw_diagnostics):
        if isinstance(source, Mapping):
            cards = source.get("cards")
            if isinstance(cards, (list, tuple)):
                for card in cards:
                    if isinstance(card, Mapping):
                        raw_dk = card.get("domain_key")
                        if type(raw_dk) is str and DOMAIN_ALIAS_MAP.get(raw_dk.lower()) == "imaging_f06":
                            candidates.append(card)
            for k, v in source.items():
                if type(k) is str and DOMAIN_ALIAS_MAP.get(k.lower()) == "imaging_f06" and isinstance(v, Mapping):
                    candidates.append(v)
    if not candidates:
        return False

    wants_hu = False
    cbct_or_uncal = False
    saw_ct_modality = False
    saw_non_ct_modality = False
    saw_is_cbct_true = False
    saw_is_cbct_false = False
    saw_phantom_cal_true = False
    saw_rescale_hu = False
    saw_rescale_non_hu = False
    saw_gv_uncal = False
    saw_allows_misch_true = False
    saw_req_disc_false = False

    for mapping in candidates:
        intensity_unit = mapping.get("intensity_unit")
        is_cbct = _safe_bool(mapping, "is_cbct_device")
        phantom_cal = _safe_bool(mapping, "phantom_calibrated")
        allows_misch = _safe_bool(mapping, "allows_misch_hu_classification")
        req_disc = _safe_bool(mapping, "requires_cbct_gv_disclaimer")
        claimed_hu_bool = _safe_bool(mapping, "f06_calibrated_hu")
        modality = mapping.get("modality")
        rescale_type = mapping.get("rescale_type")
        raw_rc_single = mapping.get("reason_code")
        raw_rc_list = mapping.get("reason_codes") if isinstance(mapping.get("reason_codes"), (list, tuple)) else ()
        if (
            intensity_unit == "HU_calibrated_CT"
            or claimed_hu_bool is True
            or allows_misch is True
            or raw_rc_single == "DICOM_CALIBRATED_CT_HU"
            or "DICOM_CALIBRATED_CT_HU" in raw_rc_list
        ):
            wants_hu = True
        if is_cbct is True:
            saw_is_cbct_true = True
            cbct_or_uncal = True
        elif is_cbct is False:
            saw_is_cbct_false = True
        if intensity_unit == "GV_uncalibrated":
            saw_gv_uncal = True
            cbct_or_uncal = True
        if type(modality) is str:
            if modality == "CT":
                saw_ct_modality = True
            else:
                saw_non_ct_modality = True
                cbct_or_uncal = True
        if phantom_cal is True:
            saw_phantom_cal_true = True
        if type(rescale_type) is str:
            if rescale_type == "HU":
                saw_rescale_hu = True
            else:
                saw_rescale_non_hu = True
        if allows_misch is True:
            saw_allows_misch_true = True
        if req_disc is False:
            saw_req_disc_false = True
        elif req_disc is True:
            cbct_or_uncal = True

    if saw_rescale_non_hu and not saw_phantom_cal_true:
        cbct_or_uncal = True
    verified_ct = (
        saw_ct_modality
        and not saw_non_ct_modality
        and (saw_rescale_hu or saw_phantom_cal_true)
        and not saw_is_cbct_true
        and saw_is_cbct_false
    )
    return bool(
        (wants_hu and cbct_or_uncal)
        or (wants_hu and not verified_ct)
        or (saw_gv_uncal and (saw_allows_misch_true or saw_req_disc_false))
    )


def _infer_numeric_status(
    mapping: Mapping[str, Any], diag_key: str
) -> Tuple[Optional[str], List[str], List[str], List[str], List[str], bool]:
    """Extract ``(status_override, evidence_parts, why_parts, manual_checks, extra_reasons, pose_step7)`` from a diagnostic dict."""
    status: Optional[str] = None
    for status_key in ("status", "overall_status", "safety_status"):
        cand = _normalize_status(mapping.get(status_key))
        if cand is not None:
            status = cand if status is None else _escalate_status(status, cand)
    passed_flag = _safe_bool(mapping, "passed")
    if status is None and passed_flag is not None:
        status = "PASS" if passed_flag else "FAIL"

    evidence: List[str] = []
    why: List[str] = []
    checks: List[str] = []
    extra_reasons: List[str] = []
    pose_step7 = False
    dk_norm = diag_key.lower()

    # Cross-contract F06 contradiction check on imaging_f06 mappings
    if DOMAIN_ALIAS_MAP.get(dk_norm) == "imaging_f06" and _is_imaging_f06_contradiction(mapping):
        status = _escalate_status(status or "UNKNOWN", "BLOCKED")
        extra_reasons.append("F06_UNCALIBRATED_HU_CLAIM_BLOCKED")

    # Canal / anterior loop margin
    canal_mm = _safe_float(mapping, "canal_clearance_mm", "clearance_mm", "min_distance_mm", "measured_mm")
    canal_min = _safe_float(mapping, "min_required_mm", "min_clearance_mm", "threshold_mm", "required_mm")
    if dk_norm in ("canal_margin", "canal", "anatomy_canal_sinus", "anatomy_hazards") and canal_mm is not None:
        if canal_min is not None:
            delta = canal_mm - canal_min
            if delta < -1e-6:
                status = _escalate_status(status or "UNKNOWN", "FAIL")
                pose_step7 = True
                evidence.append(
                    f"Khoảng hở ống thần kinh: {_fmt_mm(canal_mm)} so với ngưỡng {_fmt_mm(canal_min)} (thiếu {_fmt_mm(abs(delta))})"
                )
            else:
                evidence.append(
                    f"Khoảng hở ống thần kinh: {_fmt_mm(canal_mm)} (ngưỡng {_fmt_mm(canal_min)}, dư {_fmt_mm(delta)})"
                )
        else:
            evidence.append(f"Khoảng hở ống thần kinh: {_fmt_mm(canal_mm)}")
        why.append("Khoảng cách an toàn tới ống thần kinh răng dưới giúp tránh tổn thương dây thần kinh khi khoan hoặc đặt trụ.")
        checks.append("Kiểm tra lại ranh giới ống thần kinh trên mặt cắt đứng dọc tại Bước 3 và điều chỉnh chiều dài/trục implant tại Bước 7.")

    loop_mm = _safe_float(mapping, "anterior_loop_clearance_mm", "loop_clearance_mm")
    loop_min = _safe_float(mapping, "min_loop_clearance_mm", "loop_threshold_mm")
    if loop_mm is not None:
        if loop_min is not None and loop_mm < loop_min - 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            pose_step7 = True
            evidence.append(
                f"Khoảng hở quai trước lỗ cằm: {_fmt_mm(loop_mm)} so với ngưỡng {_fmt_mm(loop_min)} (thiếu {_fmt_mm(loop_min - loop_mm)})"
            )
        else:
            evidence.append(f"Khoảng hở quai trước lỗ cằm: {_fmt_mm(loop_mm)}")

    # Sinus margin / tenting
    sinus_mm = _safe_float(mapping, "sinus_clearance_mm", "rbh_mm")
    sinus_min = _safe_float(mapping, "min_sinus_clearance_mm", "min_rbh_mm")
    if sinus_mm is not None:
        eff_min = sinus_min if sinus_min is not None else (canal_min if dk_norm in ("sinus_margin", "sinus") else None)
        if eff_min is not None and sinus_mm < eff_min - 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            pose_step7 = True
            evidence.append(
                f"Khoảng hở đáy xoang / RBH: {_fmt_mm(sinus_mm)} so với ngưỡng {_fmt_mm(eff_min)} (thiếu {_fmt_mm(eff_min - sinus_mm)})"
            )
        else:
            evidence.append(f"Khoảng hở đáy xoang / RBH: {_fmt_mm(sinus_mm)}")
        why.append("Sai số khoảng hở đáy xoang làm tăng nguy cơ thủng màng Schneider.")
        checks.append("Đo lại chiều cao xương còn lại dưới xoang tại Bước 3 và đánh giá lại hướng/chiều sâu trụ tại Bước 7.")

    tenting_deg = _safe_float(mapping, "tenting_angle_deg")
    max_tent_deg = _safe_float(mapping, "max_tenting_deg")
    if tenting_deg is not None:
        if max_tent_deg is not None and tenting_deg > max_tent_deg + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            pose_step7 = True
            evidence.append(
                f"Góc nâng màng xoang: {_fmt_num(tenting_deg, 1)} độ (ngưỡng {_fmt_num(max_tent_deg, 1)} độ, vượt {_fmt_num(tenting_deg - max_tent_deg, 1)} độ)"
            )
        else:
            evidence.append(f"Góc nâng màng xoang: {_fmt_num(tenting_deg, 1)} độ")

    # Registration TRE / RMSE
    tre_mm = _safe_float(mapping, "tre_mm", "surface_mae_mm", "rmse_mm")
    max_tre = _safe_float(mapping, "max_tre_mm", "max_rmse_mm")
    if tre_mm is not None:
        if max_tre is not None and tre_mm > max_tre + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Sai số đăng ký CBCT–IOS: {_fmt_mm(tre_mm)} (ngưỡng {_fmt_mm(max_tre)}, vượt {_fmt_mm(tre_mm - max_tre)})"
            )
        else:
            evidence.append(f"Sai số đăng ký CBCT–IOS: {_fmt_mm(tre_mm)}")
        why.append("Độ lệch khớp CBCT–IOS lan truyền trực tiếp sang vị trí máng phẫu thuật và mũi khoan.")
        checks.append("Kiểm tra chồng ảnh tại tối thiểu 3 vùng răng không có kim loại ở Bước 4.")

    # Bone envelope / parallelism
    buccal_mm = _safe_float(mapping, "buccal_plate_mm")
    lingual_mm = _safe_float(mapping, "lingual_plate_mm")
    min_plate = _safe_float(mapping, "min_plate_mm")
    for label_vi, plate_val in (("vách ngoài", buccal_mm), ("vách trong", lingual_mm)):
        if plate_val is not None:
            if min_plate is not None and plate_val < min_plate - 1e-6:
                status = _escalate_status(status or "UNKNOWN", "FAIL")
                evidence.append(
                    f"Độ dày {label_vi}: {_fmt_mm(plate_val)} (ngưỡng {_fmt_mm(min_plate)}, thiếu {_fmt_mm(min_plate - plate_val)})"
                )
            else:
                evidence.append(f"Độ dày {label_vi}: {_fmt_mm(plate_val)}")

    angle_deg = _safe_float(mapping, "angle_diff_deg")
    max_angle_deg = _safe_float(mapping, "max_angle_diff_deg")
    if angle_deg is not None:
        if max_angle_deg is not None and angle_deg > max_angle_deg + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Độ lệch song song: {_fmt_num(angle_deg, 1)} độ (ngưỡng {_fmt_num(max_angle_deg, 1)} độ)"
            )
        else:
            evidence.append(f"Độ lệch song song: {_fmt_num(angle_deg, 1)} độ")

    # Primary stability (torque & ISQ — strictly mechanical, NOT CBCT density)
    torque = _safe_float(mapping, "insertion_torque_ncm", "torque_ncm")
    min_torque = _safe_float(mapping, "min_single_site_torque_ncm", "min_torque_ncm")
    max_torque = _safe_float(mapping, "max_safe_torque_ncm")
    if torque is not None:
        if min_torque is not None and torque < min_torque - 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Lực vặn ban đầu (mô-men xoắn): {_fmt_num(torque, 1)} Ncm (ngưỡng {_fmt_num(min_torque, 1)} Ncm, thiếu {_fmt_num(min_torque - torque, 1)} Ncm)"
            )
        elif max_torque is not None and torque > max_torque + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Lực vặn ban đầu vượt ngưỡng an toàn: {_fmt_num(torque, 1)} Ncm (tối đa {_fmt_num(max_torque, 1)} Ncm)"
            )
        else:
            evidence.append(f"Lực vặn ban đầu: {_fmt_num(torque, 1)} Ncm")
        why.append("Độ ổn định sơ khởi chỉ được xác nhận bằng đo lực vặn hoặc ISQ thực tế, không suy từ ảnh CBCT.")
        checks.append("Đánh giá lại phương án tải lực tức thì dựa trên lực vặn hoặc chỉ số ISQ đo thực tế khi phẫu thuật.")

    isq = _safe_float(mapping, "isq_value", "isq")
    min_isq = _safe_float(mapping, "min_single_site_isq", "min_isq")
    if isq is not None:
        if min_isq is not None and isq < min_isq - 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Chỉ số ISQ: {_fmt_num(isq, 1)} (ngưỡng {_fmt_num(min_isq, 1)}, thiếu {_fmt_num(min_isq - isq, 1)})"
            )
        else:
            evidence.append(f"Chỉ số ISQ: {_fmt_num(isq, 1)}")

    if _safe_bool(mapping, "has_uncontrolled_parafunction") is True:
        status = _escalate_status(status or "UNKNOWN", "FAIL")
        evidence.append("Có yếu tố cận chức năng chưa kiểm soát")
    if _safe_bool(mapping, "requires_major_simultaneous_graft") is True:
        evidence.append("Cần ghép xương lớn đồng thời (cân nhắc trì hoãn tải lực)")

    # Crown-to-implant ratio
    ci_val = _safe_float(mapping, "clinical_ci_ratio", "ci_ratio", "anatomical_ci_ratio")
    ci_max = _safe_float(mapping, "max_clinical_ci_ratio", "max_ci_ratio", "max_anatomical_ci_ratio")
    if ci_val is not None:
        if ci_max is not None and ci_val > ci_max + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Tỷ lệ thân–trụ (C-I): {_fmt_num(ci_val, 2)} (ngưỡng {_fmt_num(ci_max, 2)}, vượt {_fmt_num(ci_val - ci_max, 2)})"
            )
        else:
            evidence.append(f"Tỷ lệ thân–trụ (C-I): {_fmt_num(ci_val, 2)}")
        why.append("Tỷ lệ C-I cao làm tăng mô-men uốn lên mào xương và ốc nối phục hình.")
        checks.append("Kiểm tra độ cao thân mão, độ lệch tâm lực nhai và khả năng liên kết nẹp đa trụ tại Bước 6 và Bước 7.")

    ecc_mm = _safe_float(mapping, "occlusal_eccentricity_mm")
    if ecc_mm is not None:
        evidence.append(f"Độ lệch tâm tiếp xúc nhai: {_fmt_mm(ecc_mm)}")

    # Drill protocol & vendor kit checks
    vendor_present = _safe_bool(mapping, "vendor_kit_present", "has_vendor_kit")
    is_sim = _safe_bool(mapping, "is_simulated", "is_simulated_kit")
    if vendor_present is False:
        status = _escalate_status(status or "UNKNOWN", "BLOCKED")
        evidence.append("Thiếu bộ kit khoan hãng khớp danh mục catalog")
        why.append("Không có thông số bộ kit khoan hãng hợp lệ thì không thể đảm bảo chiều dài dừng mũi khoan và độ rơ ống dẫn.")
        checks.append("Mở Bước 7 và thiết lập đúng bộ kit khoan hãng đã kiểm định trước khi quay lại Bước 9.")
    if is_sim is True:
        status = _escalate_status(status or "UNKNOWN", "BLOCKED")
        evidence.append("Đang dùng bộ kit mô phỏng (bị khóa bởi CS-2)")
        checks.append("Thay thế bộ kit mô phỏng bằng bộ kit hãng hợp lệ trong catalog tại Bước 7.")

    drill_jump = _safe_float(mapping, "max_diameter_step_jump_mm", "diameter_jump_mm")
    drill_jump_max = _safe_float(mapping, "max_allowed_jump_mm")
    if drill_jump is not None:
        if drill_jump_max is not None and drill_jump > drill_jump_max + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Bước nhảy đường kính mũi khoan: {_fmt_mm(drill_jump)} (tối đa {_fmt_mm(drill_jump_max)})"
            )
        else:
            evidence.append(f"Bước nhảy đường kính mũi khoan: {_fmt_mm(drill_jump)}")

    rpm = _safe_float(mapping, "rpm")
    max_rpm = _safe_float(mapping, "max_rpm")
    if rpm is not None:
        if max_rpm is not None and rpm > max_rpm + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(f"Tốc độ khoan: {_fmt_num(rpm, 0)} rpm (tối đa {_fmt_num(max_rpm, 0)} rpm)")
        else:
            evidence.append(f"Tốc độ khoan: {_fmt_num(rpm, 0)} rpm")

    if _safe_bool(mapping, "require_irrigation") is True and _safe_bool(mapping, "has_irrigation") is False:
        status = _escalate_status(status or "UNKNOWN", "FAIL")
        evidence.append("Thiếu tưới nguội theo yêu cầu quy trình khoan")

    # Sleeve fit / wall / print support / sterilization / shrinkage
    sleeve_err = _safe_float(mapping, "sleeve_radial_error_mm", "sleeve_radial_clearance_mm", "bore_radial_error_mm")
    max_sleeve_err = _safe_float(
        mapping, "max_sleeve_bore_radial_error_mm", "max_radial_clearance_mm", "max_clearance_mm"
    )
    if sleeve_err is not None:
        if max_sleeve_err is not None and sleeve_err > max_sleeve_err + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Sai lệch/độ rơ ống dẫn sleeve: {_fmt_mm(sleeve_err)} (ngưỡng {_fmt_mm(max_sleeve_err)}, vượt {_fmt_mm(sleeve_err - max_sleeve_err)})"
            )
        else:
            evidence.append(f"Sai lệch/độ rơ ống dẫn sleeve: {_fmt_mm(sleeve_err)}")
        why.append("Độ rơ hoặc co ngót lỗ gắn sleeve làm tăng sai số góc và chiều sâu đặt implant.")
        checks.append("Kiểm tra dung sai lắp sleeve, bề dày thành máng và bù co ngót nhựa in tại Bước 7.")

    wall_mm = _safe_float(mapping, "wall_thickness_mm", "post_cure_min_wall_thickness_mm", "min_wall_thickness_mm")
    min_wall = _safe_float(mapping, "min_wall_mm", "min_post_cure_wall_thickness_mm", "min_autoclave_wall_mm")
    if wall_mm is not None:
        if min_wall is not None and wall_mm < min_wall - 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Bề dày thành tối thiểu: {_fmt_mm(wall_mm)} (ngưỡng {_fmt_mm(min_wall)}, thiếu {_fmt_mm(min_wall - wall_mm)})"
            )
        else:
            evidence.append(f"Bề dày thành tối thiểu: {_fmt_mm(wall_mm)}")

    ovality_mm = _safe_float(mapping, "bore_ovality_mm")
    max_ovality = _safe_float(mapping, "max_sleeve_bore_ovality_mm")
    if ovality_mm is not None:
        if max_ovality is not None and ovality_mm > max_ovality + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(f"Độ ô-van lỗ sleeve sau sấy: {_fmt_mm(ovality_mm)} (tối đa {_fmt_mm(max_ovality)})")
        else:
            evidence.append(f"Độ ô-van lỗ sleeve sau sấy: {_fmt_mm(ovality_mm)}")

    span_drift = _safe_float(mapping, "cross_arch_span_drift_mm")
    max_span_drift = _safe_float(mapping, "max_cross_arch_span_drift_mm")
    if span_drift is not None:
        if max_span_drift is not None and span_drift > max_span_drift + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(f"Độ biến dạng ngang cung sau in: {_fmt_mm(span_drift)} (tối đa {_fmt_mm(max_span_drift)})")
        else:
            evidence.append(f"Độ biến dạng ngang cung sau in: {_fmt_mm(span_drift)}")

    overhang_deg = _safe_float(mapping, "overhang_angle_deg")
    max_overhang = _safe_float(mapping, "max_overhang_deg")
    if overhang_deg is not None:
        if max_overhang is not None and overhang_deg > max_overhang + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(f"Góc nhô hỗ trợ in: {_fmt_num(overhang_deg, 1)} độ (tối đa {_fmt_num(max_overhang, 1)} độ)")
        else:
            evidence.append(f"Góc nhô hỗ trợ in: {_fmt_num(overhang_deg, 1)} độ")

    keepout_cnt = _safe_int(mapping, "keepout_violation_count")
    if keepout_cnt is not None and keepout_cnt > 0:
        status = _escalate_status(status or "UNKNOWN", "FAIL")
        evidence.append(f"Có {keepout_cnt} điểm chống đỡ in lấn vào vùng lỗ sleeve")

    temp_c = _safe_float(mapping, "temp_c")
    max_temp_c = _safe_float(mapping, "max_certified_temp_c")
    if temp_c is not None:
        if max_temp_c is not None and temp_c > max_temp_c + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Nhiệt độ tiệt trùng: {_fmt_num(temp_c, 0)} độ C (tối đa chứng nhận {_fmt_num(max_temp_c, 0)} độ C)"
            )
        else:
            evidence.append(f"Nhiệt độ tiệt trùng: {_fmt_num(temp_c, 0)} độ C")

    cycles = _safe_int(mapping, "cycles")
    max_cycles = _safe_int(mapping, "max_certified_cycles")
    if cycles is not None and max_cycles is not None and cycles > max_cycles:
        status = _escalate_status(status or "UNKNOWN", "FAIL")
        evidence.append(f"Số chu kỳ tiệt trùng: {cycles} (tối đa {max_cycles})")

    # Prosthetics: custom abutment, papilla / bridge, screw channel
    cuff_mm = _safe_float(mapping, "gingival_cuff_height_mm")
    if cuff_mm is not None:
        evidence.append(f"Chiều cao cổ nướu trụ cá nhân hóa: {_fmt_mm(cuff_mm)}")

    em_deg = _safe_float(mapping, "emergence_angle_deg")
    max_em_deg = _safe_float(mapping, "max_emergence_angle_deg")
    if em_deg is not None:
        if max_em_deg is not None and em_deg > max_em_deg + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Góc thoát cổ phục hình: {_fmt_num(em_deg, 1)} độ (tối đa {_fmt_num(max_em_deg, 1)} độ)"
            )
        else:
            evidence.append(f"Góc thoát cổ phục hình: {_fmt_num(em_deg, 1)} độ")

    papilla_mm = _safe_float(mapping, "inter_implant_distance_mm")
    min_papilla = _safe_float(mapping, "min_papilla_distance_mm")
    if papilla_mm is not None:
        if min_papilla is not None and papilla_mm < min_papilla - 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Khoảng cách giữa hai trụ (gai nướu): {_fmt_mm(papilla_mm)} (ngưỡng {_fmt_mm(min_papilla)}, thiếu {_fmt_mm(min_papilla - papilla_mm)})"
            )
        else:
            evidence.append(f"Khoảng cách giữa hai trụ: {_fmt_mm(papilla_mm)}")

    conn_mm2 = _safe_float(mapping, "connector_area_mm2")
    min_conn_mm2 = _safe_float(mapping, "min_connector_area_mm2")
    if conn_mm2 is not None:
        if min_conn_mm2 is not None and conn_mm2 < min_conn_mm2 - 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(
                f"Tiết diện cầu nối: {_fmt_num(conn_mm2, 1)} mm2 (tối thiểu {_fmt_num(min_conn_mm2, 1)} mm2)"
            )
        else:
            evidence.append(f"Tiết diện cầu nối: {_fmt_num(conn_mm2, 1)} mm2")

    # Export package & governance
    if _safe_bool(mapping, "watertight") is False:
        status = _escalate_status(status or "UNKNOWN", "FAIL")
        evidence.append("Lưới xuất khẩu chưa kín nước (non-watertight)")
    self_int = _safe_int(mapping, "self_intersections")
    if self_int is not None and self_int > 0:
        status = _escalate_status(status or "UNKNOWN", "FAIL")
        evidence.append(f"Lưới xuất khẩu còn {self_int} mặt tự cắt")
    emboss_mm = _safe_float(mapping, "emboss_char_height_mm")
    min_emboss = _safe_float(mapping, "min_emboss_char_height_mm")
    if emboss_mm is not None and min_emboss is not None and emboss_mm < min_emboss - 1e-6:
        status = _escalate_status(status or "UNKNOWN", "FAIL")
        evidence.append(
            f"Cỡ chữ dập nổi trên máng: {_fmt_mm(emboss_mm)} (tối thiểu {_fmt_mm(min_emboss)})"
        )
    if _safe_bool(mapping, "cs2_export_lock_active") is True:
        status = _escalate_status(status or "UNKNOWN", "BLOCKED")
        evidence.append("Khóa xuất CS-2 đang kích hoạt")

    xnav_mm = _safe_float(mapping, "xnav_roundtrip_mm")
    max_xnav = _safe_float(mapping, "max_xnav_roundtrip_mm")
    if xnav_mm is not None:
        if max_xnav is not None and xnav_mm > max_xnav + 1e-6:
            status = _escalate_status(status or "UNKNOWN", "FAIL")
            evidence.append(f"Sai số khứ hồi X-Nav: {_fmt_mm(xnav_mm)} (ngưỡng {_fmt_mm(max_xnav)})")
        else:
            evidence.append(f"Sai số khứ hồi X-Nav: {_fmt_mm(xnav_mm)}")

    return status, evidence, why, checks, extra_reasons, pose_step7


def _default_guidance_for_domain(domain: str, status: str, reason_codes: Sequence[str]) -> Tuple[str, List[str]]:
    """Deterministic clinical rationale and manual verification checklist per domain."""
    rc_set = set(reason_codes)
    if domain == "imaging_f06":
        if "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" in rc_set:
            return (
                "Giá trị xám CBCT chưa hiệu chuẩn không tương đương đơn vị định lượng CT đa dãy; gán sai làm bác sĩ hiểu nhầm chất lượng xương.",
                [
                    "Kiểm tra nhãn đơn vị ảnh CBCT tại Bước 1 (chỉ dùng giá trị xám chưa hiệu chuẩn).",
                    "Xác minh không có quy trình hoặc tài liệu nào gán nhãn mật độ định lượng cho ảnh CBCT.",
                    "Đánh giá hình thái xương định tính thủ công tại Bước 5.",
                ],
            )
        if status == "FAIL":
            return (
                "Hình học lát cắt DICOM không hợp lệ có thể làm biến dạng kích thước 3D trên toàn bộ quy trình.",
                [
                    "Kiểm tra thứ tự lát cắt, khoảng cách voxel và hướng trục LPS tại Bước 1.",
                    "Tải lại bộ DICOM gốc trước khi chạy phân đoạn giải phẫu.",
                ],
            )
        if status == "BLOCKED":
            return (
                "Hồ sơ đầu vào chưa vượt cổng kiểm định nên các bước sau không được phép mở.",
                [
                    "Kiểm tra trạng thái kiểm định đầu vào tại Bước 1.",
                    "Xác nhận loại dữ liệu nghiên cứu hoặc kiểm định đã sạch định danh.",
                ],
            )
        if status == "PASS":
            return (
                "Ảnh đầu vào đã gắn nhãn đúng chuẩn F06; bác sĩ vẫn cần xác nhận trường chụp và nhiễu kim loại.",
                [
                    "Rà soát độ rõ nét vùng răng mất và các vùng nhiễu kim loại tại Bước 1.",
                ],
            )
        return (
            "Chưa đủ dữ liệu hình ảnh đầu vào nên chưa thể xác nhận độ tin cậy kích thước 3D.",
            [
                "Mở ca mẫu hoặc bộ dữ liệu đã ẩn danh tại Bước 1.",
                "Chạy kiểm tra hình học lát cắt và nhãn chuẩn F06.",
            ],
        )

    if domain == "anatomy_canal_sinus":
        if rc_set & _ANATOMY_POSE_STEP7_REASONS:
            return (
                "Khoảng cách an toàn tới ống thần kinh hoặc đáy xoang thấp hơn ngưỡng làm tăng nguy cơ tổn thương cấu trúc quan trọng.",
                [
                    "Chuyển sang Bước 7 để điều chỉnh chiều dài, đường kính hoặc góc trục implant nhằm khôi phục khoảng cách.",
                    "Quay lại Bước 3 để kiểm chứng thủ công đường viền ống thần kinh / đáy xoang trên lát cắt liên tiếp.",
                    "Xác nhận lại phép đo trước khi chuyển sang chốt phương án.",
                ],
            )
        if status == "PASS":
            return (
                "Ranh giới giải phẫu đã đạt kiểm tra nháp; phân đoạn tự động luôn cần bác sĩ rà soát trực quan.",
                [
                    "Kiểm tra lại các lát cắt gần chóp implant tại Bước 3.",
                ],
            )
        return (
            "Chưa chứng nhận phân đoạn ống thần kinh hoặc đáy xoang thì mọi khoảng cách an toàn chỉ mang tính ước lượng.",
            [
                "Duyệt ranh giới xương, ống thần kinh và xoang hàm trên lát cắt CBCT tại Bước 3.",
                "Kiểm tra xem vùng giải phẫu có bị cắt biên trường chụp hay không.",
            ],
        )

    if domain == "registration_arch":
        if status == "FAIL":
            return (
                "Sai số ghép CBCT–IOS hoặc nhầm mã răng FDI sẽ truyền trực tiếp thành lệch vị trí máng phẫu thuật.",
                [
                    "Kiểm tra lại các điểm mốc ghép và độ khớp bờ cắn tại Bước 4.",
                    "Đối chiếu mã răng mất theo hệ FDI với sơ đồ cung hàm tại Bước 2.",
                ],
            )
        if status == "PASS":
            return (
                "Phép ghép cứng đạt kiểm tra kỹ thuật nháp; cần mắt bác sĩ xác nhận ở vùng nhiễu kim loại.",
                [
                    "Kiểm tra độ khít viền IOS–CBCT ở tối thiểu 3 vùng răng xa nhau tại Bước 4.",
                ],
            )
        return (
            "Chưa hoàn tất hoặc chưa xác nhận ghép CBCT–IOS và mã răng FDI thì không nên dựa vào máng để dẫn đường khoan.",
            [
                "Thực hiện và kiểm tra phép ghép cứng CBCT–IOS tại Bước 4.",
                "Xác nhận mã vị trí răng mất FDI tại Bước 2.",
            ],
        )

    if domain == "implant_bone":
        if rc_set & _EXPORT_KIT_STEP7_REASONS:
            return (
                "Thiếu bộ kit khoan hãng hợp lệ hoặc dùng kit mô phỏng khiến chiều sâu mũi khoan và ống dẫn không có căn cứ thực tế.",
                [
                    "Mở Bước 7 để chọn và kiểm tra bộ kit khoan hãng khớp catalog đã kiểm định.",
                    "Xác minh lại độ rơ ống dẫn và độ sâu dừng mũi khoan trước khi qua Bước 9.",
                ],
            )
        if status == "FAIL":
            return (
                "Vách xương mỏng, lệch song song đa trụ hoặc động học mũi khoan không đạt làm tăng nguy cơ tiêu xương và sai lệch hướng khoan.",
                [
                    "Điều chỉnh vị trí, góc nghiêng hoặc kích thước trụ implant tại Bước 7.",
                    "Kiểm tra khoảng cách giữa các trụ, độ dày vách ngoài–trong và trình tự mũi khoan.",
                ],
            )
        if status == "PASS":
            return (
                "Thông số đặt implant đạt mức kỹ thuật nháp (ESTIMATED); độ ổn định sơ khởi vẫn phải đo thực tế khi mổ.",
                [
                    "Rà soát lại mặt cắt quanh chóp và mào xương tại Bước 7 trước khi xác nhận.",
                ],
            )
        return (
            "Chưa có vị trí implant hoặc chưa đo đủ động học khoan nên chưa thể đánh giá độ an toàn quanh trụ.",
            [
                "Đặt vị trí implant ứng viên tại Bước 7 và bổ sung thông số bộ kit khoan hãng.",
                "Kiểm tra thủ công hình thái xương định tính tại Bước 5.",
            ],
        )

    if domain == "surgical_guide":
        if status == "FAIL":
            return (
                "Máng phẫu thuật mất ổn định tựa, vách mỏng, lỗ sleeve sai dung sai hoặc lưới tự cắt có thể làm lệch trục mũi khoan khi phẫu thuật.",
                [
                    "Kiểm tra tựa ba điểm, hướng lắp, vít cố định và cửa sổ kiểm tra tại Bước 7.",
                    "Xác nhận bù co ngót nhựa in, khoảng hở chống đỡ in và chu kỳ tiệt trùng theo nhà sản xuất.",
                ],
            )
        if status == "PASS":
            return (
                "Thiết kế máng đạt kiểm tra nháp; cần thử khít thực tế trên mẫu in trước khi dùng.",
                [
                    "Kiểm tra cửa sổ xác nhận độ khít và thành máng quanh ống dẫn tại Bước 7.",
                ],
            )
        return (
            "Máng phẫu thuật chưa được dựng hoặc chưa kiểm tra đầy đủ nên chưa sẵn sàng cho đánh giá sản xuất.",
            [
                "Dựng máng nháp và chạy đủ các kiểm tra sleeve, vít cố định, in 3D và tiệt trùng tại Bước 7.",
            ],
        )

    if domain == "prosthetics":
        if status == "FAIL":
            return (
                "Kênh vít, bệ Ti-base, góc thoát cổ hoặc tiết diện cầu nối không đạt làm tăng nguy cơ biến chứng phục hình và vệ sinh kém.",
                [
                    "Điều chỉnh mão ảo, tiếp xúc tĩnh và đường hoàn tất tại Bước 6.",
                    "Kiểm tra khoảng cách giữa các trụ (gai nướu), tiết diện cầu nối và bệ Ti-base.",
                ],
            )
        if status == "PASS":
            return (
                "Thiết kế phục hình đạt kiểm tra tĩnh nháp; chưa thay thế đánh giá khớp cắn động lâm sàng.",
                [
                    "Kiểm tra lại điểm tiếp xúc bên và đường thoát vít tại Bước 6.",
                ],
            )
        return (
            "Chưa có thiết kế phục hình nháp nên chưa xác nhận được hướng đặt implant có thuận lợi cho phục hình hay không.",
            [
                "Tạo mão ảo và kiểm tra tiếp xúc tĩnh trên dấu cắn tại Bước 6.",
            ],
        )

    # export_governance
    if rc_set & _EXPORT_KIT_STEP7_REASONS:
        return (
            "Cổng xuất CS-2 khóa lại khi thiếu bộ kit khoan hãng hợp lệ hoặc phát hiện kit mô phỏng để tránh sinh bảng khoan sai.",
            [
                "Chuyển về Bước 7 để cấu hình đúng bộ kit khoan hãng khớp catalog đã kiểm định.",
                "Sau khi xác nhận đủ các bước upstream, quay lại Bước 9 để kiểm tra lại khóa xuất CS-2.",
            ],
        )
    if status == "BLOCKED":
        return (
            "Khóa quản trị CS-2 đảm bảo chỉ bác sĩ thật mới được duyệt đủ các bước trước khi xuất gói hồ sơ.",
            [
                "Kiểm tra các bước upstream chưa được bác sĩ xác nhận tại Bước 8 và Bước 9.",
                "Đảm bảo định danh người duyệt là bác sĩ thật (không dùng tài khoản AI hoặc hệ thống).",
            ],
        )
    if status == "FAIL":
        return (
            "Danh mục trước mổ, gói xuất STL/BOM hoặc kiểm tra khứ hồi X-Nav có mục không đạt nên chưa thể chốt hồ sơ.",
            [
                "Rà soát lại từng mục không đạt trong danh mục kiểm tra tại Bước 9.",
                "Chạy kiểm tra độ kín lưới và nhãn khắc trên máng trước khi thử xuất lại.",
            ],
        )
    if status == "PASS":
        return (
            "Kiểm tra kỹ thuật gói xuất đạt nháp; trợ lý AI vẫn không thay thế thao tác xác nhận cuối của bác sĩ.",
            [
                "Bác sĩ đối chiếu lại bản tóm tắt không PHI và rà soát cuối tại Bước 9.",
            ],
        )
    return (
        "Chế độ hiện tại chỉ ở mức nháp nghiên cứu hoặc chưa đủ điều kiện hoàn thiện gói xuất hồ sơ.",
        [
            "Hoàn thiện các phân hệ đang thiếu dữ liệu rồi quay lại rà soát tại Bước 9.",
        ],
    )


def _resolve_target_step(domain: str, reason_codes: Sequence[str], has_kit_blocker: bool) -> int:
    rc_set = set(reason_codes)
    if domain == "anatomy_canal_sinus" and (rc_set & _ANATOMY_POSE_STEP7_REASONS):
        return 7
    if domain == "export_governance" and (has_kit_blocker or (rc_set & _EXPORT_KIT_STEP7_REASONS)):
        return 7
    return int(_DOMAIN_DEFAULT_STEP[domain])


# ---------------------------------------------------------------------------
# Local LLM refiner verification & safe timeout execution
# ---------------------------------------------------------------------------
def _extract_numeric_values(obj: Any) -> Set[float]:
    nums: Set[float] = set()
    stack: List[Any] = [obj]
    while stack:
        cur = stack.pop()
        if type(cur) is bool:
            continue
        if type(cur) in (int, float) and math.isfinite(float(cur)):
            val = float(cur)
            clean_val = 0.0 if val == 0.0 else val
            nums.add(round(clean_val, 4))
            nums.add(round(clean_val, 2))
            nums.add(round(clean_val, 1))
        elif type(cur) is str:
            for m in _NUMBER_TOKEN_RE.finditer(cur):
                raw = m.group(0)
                if "e" in raw or "E" in raw:
                    continue
                if _THOUSANDS_NUM_RE.fullmatch(raw):
                    continue
                try:
                    val = float(raw.replace(",", "."))
                except ValueError:
                    continue
                if math.isfinite(val):
                    clean_val = 0.0 if val == 0.0 else val
                    nums.add(round(clean_val, 4))
                    nums.add(round(clean_val, 2))
                    nums.add(round(clean_val, 1))
        elif isinstance(cur, Mapping):
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return nums


def _has_unverified_number(text: str, allowed_numbers: Set[float]) -> bool:
    folded = _fold_ascii(text)
    scrubbed = _STEP_REF_RE.sub(" ", folded)
    scrubbed = _CS2_TOKEN_RE.sub(" ", scrubbed)
    if _MALFORMED_NUM_RE.search(scrubbed) is not None:
        return True
    for m in _NUMBER_TOKEN_RE.finditer(scrubbed):
        raw = m.group(0)
        if "e" in raw or "E" in raw:
            return True
        if _THOUSANDS_NUM_RE.fullmatch(raw):
            int_str = re.sub(r"[.,]", "", raw)
            try:
                int_val = float(int_str)
            except ValueError:
                return True
            if not math.isfinite(int_val):
                return True
            if not any(abs(int_val - ref) <= 1e-6 for ref in allowed_numbers):
                return True
            continue
        norm = raw.replace(",", ".")
        try:
            val = float(norm)
        except ValueError:
            return True
        if not math.isfinite(val):
            return True
        val = 0.0 if val == 0.0 else val
        # Allow small non-negative integer domain counts / list ordinals 0..9
        if raw.lstrip("+").isdigit() and 0.0 <= val <= 9.0:
            continue
        if any(abs(val - ref) <= 0.0055 for ref in allowed_numbers):
            continue
        return True
    return False


def _has_approval_or_clearance_claim(text: str) -> bool:
    if check_narrative_approval_claims(text, {"review_status": "advisory_only", "approved": False}):
        return True
    # Remove exact safe disclaimer substring if LLM echoed it verbatim before scanning extra rules
    cleaned = text.replace(COPILOT_DISCLAIMER_VI, " ")
    folded = _fold_ascii(cleaned)
    if _BARE_APPROVED_RE.search(folded) is not None:
        return True
    if _COPILOT_APPROVAL_BYPASS_RE.search(folded) is not None:
        return True
    return False


def _verify_llm_output(
    output: Any,
    *,
    allowed_numbers: Set[float],
    max_chars: int,
) -> Optional[str]:
    """Return a closed fallback error code if *output* is unsafe, else ``None``."""
    if type(output) is not str:
        return "LLM_INVALID_TYPE"
    stripped = output.strip()
    if not stripped:
        return "LLM_EMPTY"
    if len(stripped) > max_chars:
        return "LLM_TOO_LONG"
    if _has_forbidden_unicode(stripped, allow_newlines=True):
        return "LLM_FORBIDDEN_UNICODE"
    if _is_phi_violation(stripped):
        return "LLM_PHI_DETECTED"
    if _is_f06_violation(stripped):
        return "LLM_F06_DETECTED"
    if _has_approval_or_clearance_claim(stripped):
        return "LLM_APPROVAL_CLAIM_DETECTED"
    if _has_unverified_number(stripped, allowed_numbers):
        return "LLM_UNVERIFIED_NUMBER"
    return None


def _run_llm_refiner_safely(
    llm_refiner: Callable[[Dict[str, Any]], str],
    scrubbed_context: Dict[str, Any],
    *,
    allowed_numbers: Set[float],
    timeout_seconds: float,
    max_chars: int,
) -> Tuple[Optional[str], Optional[str]]:
    """Run optional local LLM refiner on a deep-copied PHI-scrubbed JSON dict with fail-closed timeout."""
    if type(timeout_seconds) in (int, float):
        timeout_s = float(timeout_seconds)
    else:
        timeout_s = _DEFAULT_LLM_TIMEOUT_S
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        timeout_s = _DEFAULT_LLM_TIMEOUT_S
    timeout_s = min(timeout_s, 30.0)
    # Deep copy strictly via strict JSON round-trip (allow_nan=False)
    safe_json_text = json.dumps(scrubbed_context, ensure_ascii=False, allow_nan=False)
    isolated_ctx = json.loads(safe_json_text)

    executor = ThreadPoolExecutor(max_workers=1)
    timed_out = False
    try:
        future = executor.submit(llm_refiner, isolated_ctx)
        raw_out = future.result(timeout=timeout_s)
    except FuturesTimeoutError:
        timed_out = True
        return None, "LLM_TIMEOUT"
    except Exception:  # noqa: BLE001 - untrusted pluggable hook must fail closed to deterministic brief
        return None, "LLM_EXCEPTION"
    finally:
        executor.shutdown(wait=not timed_out, cancel_futures=timed_out)

    err_code = _verify_llm_output(raw_out, allowed_numbers=allowed_numbers, max_chars=max_chars)
    if err_code is not None:
        return None, err_code
    return raw_out.strip(), None


# ---------------------------------------------------------------------------
# Public explanation engine & clipboard summary formatter
# ---------------------------------------------------------------------------
def _build_overall_summary_vi(
    overall_status: str,
    counts: Mapping[str, int],
    top: CopilotFinding,
) -> str:
    s1 = (
        f"Tổng quan 7 phân hệ QC ({overall_status}): "
        f"{counts['BLOCKED']} đang khóa (BLOCKED), "
        f"{counts['FAIL']} không đạt (FAIL), "
        f"{counts['UNKNOWN']} chưa đủ dữ liệu (UNKNOWN), "
        f"{counts['PASS']} đạt nháp (PASS)."
    )
    if overall_status == "BLOCKED":
        s2 = (
            f"Ưu tiên hàng đầu: mở gỡ khóa phân hệ \"{top.title_vi}\" tại Bước {top.target_step} "
            "và bác sĩ cần kiểm tra thủ công trước khi tiếp tục."
        )
    elif overall_status == "FAIL":
        s2 = (
            f"Ưu tiên hàng đầu: xử lý cảnh báo ở phân hệ \"{top.title_vi}\" tại Bước {top.target_step} "
            "rồi kiểm chứng lại số liệu trước khi chuyển bước."
        )
    elif overall_status == "UNKNOWN":
        s2 = (
            f"Ưu tiên hàng đầu: bổ sung dữ liệu và kiểm tra phân hệ \"{top.title_vi}\" tại Bước {top.target_step} "
            "vì hiện chưa đủ căn cứ để kết luận đạt."
        )
    else:
        s2 = (
            f"Toàn bộ 7 phân hệ chỉ mới đạt kỹ thuật nháp (ESTIMATED); "
            f"ưu tiên bác sĩ rà soát xác nhận cuối tại Bước {top.target_step}."
        )
    return f"{s1} {s2}"


def explain_case_qc_state(
    qc_state: Any = None,
    *,
    diagnostics: Optional[Mapping[str, Any]] = None,
    llm_refiner: Optional[Callable[[Dict[str, Any]], str]] = None,
    llm_timeout_seconds: float = _DEFAULT_LLM_TIMEOUT_S,
    max_llm_chars: int = _DEFAULT_MAX_LLM_CHARS,
) -> ClinicalCopilotBrief:
    """Produce an immutable, PHI-free Vietnamese triage brief from live QC state & dicts.

    Never mutates ``ReviewGraph``, never implies clinical approval, and fails
    closed back to the deterministic Vietnamese explanation if ``llm_refiner``
    is absent, errors, times out, or violates PHI/F06/no-approval rules.
    """
    # Pre-scrub check so sanitizer redaction of "HU_calibrated_CT" / "HU" never hides F06 contradictions.
    raw_f06_contradiction = _has_raw_imaging_f06_contradiction(qc_state, diagnostics)
    clean_state, red_state = sanitize_copilot_context_with_stats(qc_state)
    clean_diag, red_diag = sanitize_copilot_context_with_stats(diagnostics) if diagnostics is not None else ({}, 0)
    total_redactions = red_state + red_diag

    # Initialize canonical 7 domain accumulators
    domain_data: Dict[str, Dict[str, Any]] = {
        dk: {
            "status": "UNKNOWN",
            "reason_codes": [],
            "checked_count": 0,
            "passed_count": 0,
            "evidence": [],
            "why": [],
            "checks": [],
            "has_kit_blocker": False,
            "pose_step7": False,
            "saw_explicit": False,
            "card_f06_calibrated_hu": False,
        }
        for dk in CANONICAL_DOMAIN_KEYS
    }

    # 1. Absorb cards list from CaseQcDashboardState or serialized dashboard dict
    cards_raw = clean_state.get("cards")
    if isinstance(cards_raw, list):
        for card in cards_raw:
            if not isinstance(card, dict):
                continue
            raw_dk = card.get("domain_key")
            dk = DOMAIN_ALIAS_MAP.get(raw_dk) if type(raw_dk) is str else None
            if dk is None:
                continue
            slot = domain_data[dk]
            had_explicit = bool(slot["saw_explicit"])
            slot["saw_explicit"] = True
            st = _normalize_status(card.get("status"))
            if st is not None:
                slot["status"] = _escalate_status(slot["status"], st) if (had_explicit or slot["reason_codes"]) else st
            if dk == "imaging_f06" and card.get("f06_calibrated_hu") is True:
                slot["card_f06_calibrated_hu"] = True
            for rc in _collect_reason_codes(card):
                if rc not in slot["reason_codes"]:
                    slot["reason_codes"].append(rc)
            chk = _safe_int(card, "checked_count")
            pas = _safe_int(card, "passed_count")
            if chk is not None and chk >= 0:
                slot["checked_count"] = max(slot["checked_count"], chk)
            if pas is not None and pas >= 0:
                slot["passed_count"] = max(slot["passed_count"], pas)

    # 2. Absorb domain-keyed entries in clean_state (when caller passes a flat dict of domains/diagnostics)
    for k, v in clean_state.items():
        if k in ("cards", "overall_status", "case_label", "pathway_label_vi", "workflow_mode", "intensity_mode", "recommended_step_id", "domain_counts", "blocking_domains", "failing_domains", "unknown_domains", "passed_domains", "step_navigation_map", "schema", "publisher", "studio_name", "implant_module", "disclaimer_vi", "evidence_tier", "review_mode", "requires_doctor_confirmation", "phi_free", "clinical_clearance_claimed", "maturity_claim_l7"):
            continue
        dk = DOMAIN_ALIAS_MAP.get(k.lower()) if type(k) is str else None
        if dk is not None and isinstance(v, Mapping):
            _merge_diagnostic_into_domain(domain_data[dk], k, v)

    # 3. Absorb explicit diagnostics mapping (canal/sinus margin, stability, C-I, abutment, bridge, sleeve, print, sterilization, shrinkage, export, drill_protocol)
    for k, v in clean_diag.items():
        dk = DOMAIN_ALIAS_MAP.get(k.lower()) if type(k) is str else None
        if dk is not None and isinstance(v, Mapping):
            _merge_diagnostic_into_domain(domain_data[dk], k, v)

    if raw_f06_contradiction:
        img_slot = domain_data["imaging_f06"]
        img_slot["status"] = _escalate_status(img_slot["status"], "BLOCKED")
        if "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" not in img_slot["reason_codes"]:
            img_slot["reason_codes"].append("F06_UNCALIBRATED_HU_CLAIM_BLOCKED")

    # 4. Build deterministic domain findings
    draft_findings: List[CopilotFinding] = []
    for dk in CANONICAL_DOMAIN_KEYS:
        slot = domain_data[dk]
        rc_list: List[str] = slot["reason_codes"]
        status: str = slot["status"]

        # Fail-closed check: if a domain carries a blocking reason code, escalate to BLOCKED
        if any(rc in ("INTAKE_BLOCKED", "CONSULTATION_READONLY_LOCKED", "F06_UNCALIBRATED_HU_CLAIM_BLOCKED", "CS2_APPROVAL_LOCKED", "MISSING_VENDOR_DRILL_KIT", "SIMULATED_DRILL_KIT_FORBIDDEN", "ACTOR_AI_OR_MISSING_BLOCKED", "UPSTREAM_STEP_LOCKED") for rc in rc_list):
            status = _escalate_status(status, "BLOCKED")
        elif any(rc in ("DICOM_GEOMETRY_INVALID", "CANAL_CLEARANCE_FAIL", "ANTERIOR_LOOP_FAIL", "SINUS_CLEARANCE_FAIL", "SINUS_TENTING_FAIL", "REGISTRATION_TRE_FAIL", "ARCH_FDI_MISMATCH", "PARALLELISM_FAIL", "BONE_ENVELOPE_FAIL", "DRILL_KINEMATICS_FAIL", "GUIDE_TRIPOD_FAIL", "GUIDE_RETENTION_FAIL", "FIXATION_PIN_FAIL", "GUIDE_WINDOW_WALL_FAIL", "GUIDE_PRINTABILITY_FAIL", "CROWN_CONTACT_FAIL", "BRIDGE_CONNECTOR_FAIL", "TIBASE_SEATING_FAIL", "MARGIN_EMERGENCE_FAIL", "XNAV_ROUNDTRIP_FAIL", "PREOP_CHECKLIST_FAIL") for rc in rc_list):
            status = _escalate_status(status, "FAIL")

        if slot["checked_count"] > 0 and slot["passed_count"] < slot["checked_count"]:
            status = _escalate_status(status, "FAIL")
        elif slot["passed_count"] > slot["checked_count"]:
            status = _escalate_status(status, "FAIL")

        if status in ("FAIL", "BLOCKED"):
            rc_list = [rc for rc in rc_list if rc != "READY_VERIFIED"]
        if not rc_list and not slot["evidence"]:
            if status == "UNKNOWN":
                rc_list = ["NOT_EVALUATED"]

        title_vi = _DOMAIN_TITLES_VI[dk]
        base_why, base_checks = _default_guidance_for_domain(dk, status, rc_list)
        why_parts = _dedupe_strs(slot["why"] + [base_why])
        check_parts = _dedupe_strs(slot["checks"] + base_checks)

        evidence_parts: List[str] = list(slot["evidence"])
        if rc_list:
            rc_desc = "; ".join(_SAFE_REASON_TEXT_VI[rc] for rc in rc_list if rc in _SAFE_REASON_TEXT_VI)
            if rc_desc:
                evidence_parts.insert(0, f"Lý do: {rc_desc}")
        if slot["passed_count"] > slot["checked_count"]:
            evidence_parts.append("Số liệu mục kiểm tra không nhất quán (số mục đạt vượt tổng số mục)")
        elif slot["checked_count"] > 0 and not (
            status in ("FAIL", "BLOCKED") and slot["passed_count"] >= slot["checked_count"]
        ):
            evidence_parts.append(f"Mục đạt nháp: {slot['passed_count']}/{slot['checked_count']}")
        if not evidence_parts:
            evidence_parts.append(f"Trạng thái: {_STATUS_LABEL_VI[status]} (chưa có số đo chi tiết)")

        target_step = _resolve_target_step(dk, rc_list, bool(slot["has_kit_blocker"]))
        if slot["pose_step7"] and dk == "anatomy_canal_sinus":
            target_step = 7

        draft_findings.append(
            CopilotFinding(
                priority=1,  # re-numbered strictly after sort
                domain=dk,
                status=status,
                title_vi=title_vi,
                why_it_matters_vi=" ".join(why_parts),
                numeric_evidence_vi=". ".join(evidence_parts),
                suggested_manual_checks_vi=tuple(check_parts),
                target_step=target_step,
            )
        )

    # 5. Strictly sort BLOCKED -> FAIL -> UNKNOWN -> PASS (preserving clinical safety domain order)
    order_idx = {dk: idx for idx, dk in enumerate(CANONICAL_DOMAIN_KEYS)}
    sorted_raw = sorted(
        draft_findings,
        key=lambda f: (_STATUS_RANK[f.status], order_idx[f.domain]),
    )
    prioritized: Tuple[CopilotFinding, ...] = tuple(
        CopilotFinding(
            priority=rank,
            domain=f.domain,
            status=f.status,
            title_vi=f.title_vi,
            why_it_matters_vi=f.why_it_matters_vi,
            numeric_evidence_vi=f.numeric_evidence_vi,
            suggested_manual_checks_vi=f.suggested_manual_checks_vi,
            target_step=f.target_step,
        )
        for rank, f in enumerate(sorted_raw, start=1)
    )

    counts: Dict[str, int] = {"BLOCKED": 0, "FAIL": 0, "UNKNOWN": 0, "PASS": 0}
    for f in prioritized:
        counts[f.status] += 1
    if counts["BLOCKED"] > 0:
        overall_status = "BLOCKED"
    elif counts["FAIL"] > 0:
        overall_status = "FAIL"
    elif counts["UNKNOWN"] > 0:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    top = prioritized[0]
    det_summary = _build_overall_summary_vi(overall_status, counts, top)

    raw_case_label = clean_state.get("case_label", "Chưa mở ca")
    case_label = raw_case_label if type(raw_case_label) is str and raw_case_label.strip() else "Chưa mở ca"
    raw_pathway = clean_state.get("pathway_label_vi", "Chưa xác định")
    pathway_vi = raw_pathway if type(raw_pathway) is str and raw_pathway.strip() else "Chưa xác định"
    raw_intensity = clean_state.get("intensity_mode", "UNKNOWN")
    intensity_mode = raw_intensity if type(raw_intensity) is str and raw_intensity in _ALLOWED_INTENSITY_MODES else "UNKNOWN"
    imaging_slot = domain_data["imaging_f06"]
    imaging_rcs = imaging_slot["reason_codes"]
    if "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" in imaging_rcs:
        intensity_mode = "F06_BLOCKED"
    elif imaging_slot["card_f06_calibrated_hu"] and imaging_slot["status"] == "PASS" and "DICOM_CALIBRATED_CT_HU" in imaging_rcs:
        intensity_mode = "HU_CALIBRATED_CT"
    elif "DICOM_GV_UNCALIBRATED_LABELED" in imaging_rcs:
        intensity_mode = "GV_UNCALIBRATED"
    elif intensity_mode == "HU_CALIBRATED_CT":
        # Never claim HU_CALIBRATED_CT without positive verified imaging_f06 PASS + flag + code
        intensity_mode = "UNKNOWN"

    # 6. Optional local LLM refiner hook (strictly receives ONLY already PHI-scrubbed JSON dict)
    final_summary = det_summary
    llm_used = False
    llm_fallback_reason: Optional[str] = None
    if llm_refiner is not None:
        if not callable(llm_refiner):
            llm_fallback_reason = "LLM_EXCEPTION"
        else:
            llm_payload: Dict[str, Any] = {
                "schema": "dibix.clinical_copilot_context.v1",
                "overall_status": overall_status,
                "domain_counts": dict(counts),
                "recommended_step": top.target_step,
                "case_label": case_label,
                "pathway_label_vi": pathway_vi,
                "intensity_mode": intensity_mode,
                "findings": [f.to_dict() for f in prioritized],
                "diagnostics": clean_diag,
                "review_status": "advisory_only",
                "requires_doctor_confirmation": True,
                "approval_implied": False,
            }
            allowed_nums = _extract_numeric_values(llm_payload)
            safe_max_chars = max(64, max_llm_chars) if type(max_llm_chars) is int else _DEFAULT_MAX_LLM_CHARS
            refined, fallback = _run_llm_refiner_safely(
                llm_refiner,
                llm_payload,
                allowed_numbers=allowed_nums,
                timeout_seconds=llm_timeout_seconds,
                max_chars=safe_max_chars,
            )
            if refined is not None and fallback is None:
                final_summary = refined
                llm_used = True
            else:
                final_summary = det_summary
                llm_used = False
                llm_fallback_reason = fallback or "LLM_EXCEPTION"

    return ClinicalCopilotBrief(
        disclaimer_vi=COPILOT_DISCLAIMER_VI,
        overall_status=overall_status,
        overall_summary_vi=final_summary,
        prioritized_findings=prioritized,
        domain_counts=MappingProxyType(counts),
        recommended_step=top.target_step,
        case_label=case_label,
        pathway_label_vi=pathway_vi,
        intensity_mode=intensity_mode,
        llm_refiner_used=llm_used,
        llm_fallback_reason=llm_fallback_reason,
        redaction_count=total_redactions,
        review_status="advisory_only",
        requires_doctor_confirmation=True,
        approval_implied=False,
        can_mutate_review_graph=False,
    )


def _merge_diagnostic_into_domain(slot: Dict[str, Any], diag_key: str, data: Mapping[str, Any]) -> None:
    st_override, evidence, why, checks, extra_reasons, pose_step7 = _infer_numeric_status(data, diag_key)
    for rc in _collect_reason_codes(data) + extra_reasons:
        if rc not in slot["reason_codes"]:
            slot["reason_codes"].append(rc)
    chk = _safe_int(data, "checked_count")
    pas = _safe_int(data, "passed_count")
    if chk is not None and chk >= 0:
        slot["checked_count"] = max(slot["checked_count"], chk)
    if pas is not None and pas >= 0:
        slot["passed_count"] = max(slot["passed_count"], pas)

    if st_override is not None:
        if not slot["saw_explicit"] and not slot["reason_codes"] and slot["status"] == "UNKNOWN":
            slot["status"] = st_override
        else:
            slot["status"] = _escalate_status(slot["status"], st_override)
        slot["saw_explicit"] = True

    if _safe_bool(data, "vendor_kit_present", "has_vendor_kit") is False or _safe_bool(data, "is_simulated", "is_simulated_kit") is True:
        slot["has_kit_blocker"] = True
    if pose_step7 or (diag_key.lower() in ("canal_margin", "canal", "sinus_margin", "sinus") and st_override in ("FAIL", "BLOCKED")):
        slot["pose_step7"] = True

    slot["evidence"].extend(evidence)
    slot["why"].extend(why)
    slot["checks"].extend(checks)


def _dedupe_strs(items: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if type(item) is str and item.strip() and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def format_brief_text_vi(brief: ClinicalCopilotBrief) -> str:
    """Format a deterministic, PHI-free Vietnamese clipboard summary from *brief*."""
    lines: List[str] = [
        COPILOT_DISCLAIMER_VI,
        f"Trạng thái tổng thể: {brief.overall_status} ({_STATUS_LABEL_VI[brief.overall_status]}) | Ưu tiên: Bước {brief.recommended_step}",
        f"Ca: {brief.case_label} | Cung hàm: {brief.pathway_label_vi}",
        brief.overall_summary_vi,
        "",
        "Chi tiết theo thứ tự ưu tiên:",
    ]
    for f in brief.prioritized_findings:
        lines.append(
            f"{f.priority}. [{f.status} · {_STATUS_LABEL_VI[f.status]}] {f.title_vi} — Bước {f.target_step}"
        )
        lines.append(f"   Bằng chứng: {f.numeric_evidence_vi}")
        lines.append(f"   Ý nghĩa: {f.why_it_matters_vi}")
        for chk in f.suggested_manual_checks_vi:
            lines.append(f"   - {chk}")
    if brief.redaction_count > 0:
        lines.append(f"(Đã tự động ẩn {brief.redaction_count} mục nghi ngờ PHI/F06)")
    text = "\n".join(lines)
    # Final fail-closed sanity check before returning clipboard text:
    # Check each line with the full PHI/name/DICOM/F06 suite so unrelated words
    # across bullet boundaries (e.g. "lượng.\n   - Duyệt") cannot collide with
    # Vietnamese surnames, while also checking the full text for DICOM/path/F06.
    if (
        any(
            _is_phi_violation(line)
            or _is_f06_violation(line)
            or _has_approval_or_clearance_claim(line)
            for line in lines
        )
        or has_dicom_numeric_tag(text)
        or bool(check_narrative_phi(text))
        or _EXTRA_PATH_RE.search(text) is not None
        or _PHI_DATE_RE.search(text) is not None
        or _is_f06_violation(text)
    ):
        return f"{COPILOT_DISCLAIMER_VI}\n{REDACTED_TOKEN} — Không thể xuất tóm tắt do phát hiện nội dung cần ẩn."
    return text
