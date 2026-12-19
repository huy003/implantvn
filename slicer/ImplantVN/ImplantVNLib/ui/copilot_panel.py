"""S3-UX-4: Chairside Vietnamese AI Clinical Copilot UI Panel (upgrading S3-AI-5).

Standalone, strictly READ-ONLY Qt + pure-Python presenter widget wrapping
``ivn.clinical_copilot`` to display prioritized Vietnamese explanations and
doctor-actionable checklists across BOTH:
- The 7-domain live ``CaseQcDashboardState`` triage brief, AND
- All 37 deterministic ``ivn/*qc*.py`` quality-control engines (honestly
  defaulting unrun engines to ``UNKNOWN`` — never ``PASS`` or ``0``).

Governance & safety invariants:
- Persistent disclaimer banner (exact ``COPILOT_DISCLAIMER_VI``) plus explicit
  ``AI đề xuất – lõi toán học kiểm định – bác sĩ quyết định`` stamp with
  ``ESTIMATED`` / ``DRAFT_AI`` labeling.
- Strictly read-only: ZERO ``ReviewGraph`` mutation, ZERO ``session_state``
  mutation, ZERO auto-approval, ZERO export execution, ZERO network imports.
- Zero-PHI, zero-DICOM, zero-F06, zero-approval-claim output sanitization.
- PythonQt property safety (handles both callable getters and PythonQt
  properties across real 3D Slicer 5.8 and ``fake_qt`` unit test doubles).
- 374px-safe wrapped vertical layout: ZERO ``QFormLayout``, full word-wrap,
  horizontal scrollbar disabled where supported, and ``&`` mnemonic escaping on
  all mnemonic-bearing Qt widgets.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math
import re
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
import unicodedata

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QWidget") and hasattr(qt, "QFrame")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ivn.clinical_copilot import (
    ALLOWED_STATUSES,
    CANONICAL_DOMAIN_KEYS,
    COPILOT_DISCLAIMER_VI,
    REDACTED_TOKEN,
    ClinicalCopilotBrief,
    CopilotFinding,
    _DOMAIN_TITLES_VI,
    _SAFE_REASON_TEXT_VI,
    _fold_ascii,
    _has_approval_or_clearance_claim,
    _has_forbidden_unicode as _cc_has_forbidden_unicode,
    _is_f06_violation,
    _is_phi_violation,
    bsr_validator_flag_reason_codes,
    explain_case_qc_state,
    format_brief_text_vi,
    sanitize_copilot_context_with_stats,
)
from ..branding import BrandConfig, DEFAULT_BRAND

_LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Immutable governance stamps, labels, styles & filter enums
# ---------------------------------------------------------------------------
GOVERNANCE_STAMP_VI = (
    "AI đề xuất – lõi toán học kiểm định – bác sĩ quyết định · "
    "ESTIMATED · DRAFT_AI · Chỉ đọc (không tự duyệt)"
)

_STATUS_BADGE_VI: Dict[str, str] = {
    "BLOCKED": "BLOCKED · ĐANG KHÓA",
    "FAIL": "FAIL · KHÔNG ĐẠT",
    "UNKNOWN": "UNKNOWN · CHƯA ĐỦ DỮ LIỆU",
    "PASS": "PASS · ĐẠT NHÁP",
}
ENGINE_STATUS_LABELS_VI: Mapping[str, str] = MappingProxyType(_STATUS_BADGE_VI)

_STATUS_COMPACT_VI: Mapping[str, str] = MappingProxyType(
    {
        "BLOCKED": "ĐANG KHÓA",
        "FAIL": "KHÔNG ĐẠT",
        "UNKNOWN": "THIẾU DỮ LIỆU",
        "PASS": "ĐẠT NHÁP",
    }
)

_STATUS_RANK: Mapping[str, int] = MappingProxyType(
    {
        "BLOCKED": 0,
        "FAIL": 1,
        "UNKNOWN": 2,
        "PASS": 3,
    }
)

_SEVERITY_FILTERS: Tuple[Tuple[str, str], ...] = (
    ("ALL", "Tất cả mức độ (37 QC)"),
    ("ACTIONABLE", "Cần bác sĩ xem (Khóa, Lỗi, Thiếu)"),
    ("BLOCKED", "BLOCKED · Đang khóa"),
    ("FAIL", "FAIL · Không đạt"),
    ("UNKNOWN", "UNKNOWN · Chưa đủ dữ liệu"),
    ("PASS", "PASS · Đạt nháp"),
)
SEVERITY_FILTER_OPTIONS: Tuple[Tuple[str, str], ...] = _SEVERITY_FILTERS
_ALLOWED_SEVERITY_FILTERS: FrozenSet[str] = frozenset(k for k, _ in _SEVERITY_FILTERS)
_ALLOWED_DOMAIN_FILTERS: FrozenSet[str] = frozenset(("ALL",) + CANONICAL_DOMAIN_KEYS)

_FAIL_STATUS_ALIASES: FrozenSet[str] = frozenset(
    {"ERROR", "INVALID", "COLLISION", "TOO_CLOSE", "BELOW_MARGIN", "INSUFFICIENT_BONE", "FAILED"}
)
_BLOCK_STATUS_ALIASES: FrozenSet[str] = frozenset({"LOCKED", "REJECTED", "FORBIDDEN"})
_PASS_STATUS_ALIASES: FrozenSet[str] = frozenset({"OK", "PASS_STRAIGHT", "PASS_ANGLED_TIBASE"})
_PASS_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "READY_VERIFIED",
        "DICOM_GV_UNCALIBRATED_LABELED",
        "DICOM_CALIBRATED_CT_HU",
    }
)
_BLOCK_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "F06_UNCALIBRATED_HU_CLAIM_BLOCKED",
        "INTAKE_BLOCKED",
        "CS2_APPROVAL_LOCKED",
        "MISSING_VENDOR_DRILL_KIT",
        "SIMULATED_DRILL_KIT_FORBIDDEN",
        "ACTOR_AI_OR_MISSING_BLOCKED",
        "CONSULTATION_READONLY_LOCKED",
        "UPSTREAM_STEP_LOCKED",
    }
)
_UNKNOWN_REASON_CODES: FrozenSet[str] = frozenset(
    {
        # Canonical 7-domain UNKNOWN reason codes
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
        # Real ivn/*qc*.py fail-closed UNKNOWN reason codes
        "INSUFFICIENT_IMPLANTS_FOR_AP_SPREAD",
        "NO_REDUCTION_PLANE_INTERSECTION",
        "NO_CRESTAL_SURFACE_COVERAGE",
        "INDEXING_CLEARANCE_UNVERIFIED",
        "NO_GINGIVAL_SURFACE_OVERLAP",
        "PSAA_UNASSESSED",
        "OBSTACLES_UNASSESSED",
        "NO_OPPOSING_INTAGLIO_OVERLAP",
        "OPPOSING_ARCH_MISSING_IN_FOOTPRINT",
        "NO_CRESTAL_BONE_OVERLAP",
        "BUCCAL_COLLAR_WALL_UNAVAILABLE",
        "PAPILLA_EVIDENCE_UNAVAILABLE",
        "INSUFFICIENT_SITES_FOR_PASSIVE_FIT",
        "CLOCKING_TRANSPORT_AMBIGUOUS",
        "CLOCKING_INDEX_MISSING",
        "INCOMPLETE_PRIMARY_STABILITY_DATA",
        "SLEEVE_UNVERIFIABLE",
        "BONE_GEOMETRY_UNCERTIFIED",
        "VOLUME_UNVERIFIABLE_OPEN_OR_NONMANIFOLD",
        "EMPTY_SEQUENCE",
        "EMPTY_SLEEVE_SET",
    }
)
_FAIL_REASON_SUFFIXES: Tuple[str, ...] = (
    "_FAIL",
    "_FAILED",
    "_EXCEEDED",
    "_VIOLATION",
    "_INVALID",
    "_INSUFFICIENT",
    "_COLLISION",
    "_INTERFERENCE",
    "_TOO_THIN",
    "_TOO_SHORT",
    "_TOO_SMALL",
    "_TOO_SHARP",
    "_MISMATCH",
    "_OVERPENETRATION",
    "_DEHISCENCE",
    "_FENESTRATION",
    "_UNSUPPORTED",
    "_MISSING",
    "_OBSTRUCTED",
    "_CROWDING",
    "_SUBMERGED",
    "_CONTRAINDICATION",
    "_INCOMPATIBLE",
    "_DEGRADATION",
)
_CONTRADICTORY_OK_SUMMARIES: FrozenSet[str] = frozenset(
    {"OK", "PASS", "PASS_STRAIGHT", "PASS_ANGLED_TIBASE", "READY"}
)
_REASON_CODE_TOKEN_RE = re.compile(r"\A[A-Z][A-Z0-9_]{2,80}\Z")
_SAFE_NUMERIC_KEYS: Tuple[Tuple[str, str, str], ...] = (
    ("min_distance_mm", "Khoảng cách nhỏ nhất", "mm"),
    ("clearance_mm", "Khoảng hở", "mm"),
    ("canal_clearance_mm", "Khoảng hở ống thần kinh", "mm"),
    ("sinus_clearance_mm", "Khoảng hở đáy xoang", "mm"),
    ("wall_thickness_mm", "Bề dày thành", "mm"),
    ("min_wall_thickness_mm", "Bề dày thành tối thiểu", "mm"),
    ("tre_mm", "Sai số TRE", "mm"),
    ("rmse_mm", "Sai số RMSE", "mm"),
    ("sleeve_radial_error_mm", "Sai lệch ống dẫn", "mm"),
    ("bore_ovality_mm", "Độ ô-van lỗ sleeve", "mm"),
    ("cross_arch_span_drift_mm", "Biến dạng ngang cung", "mm"),
    ("ap_spread_mm", "Độ trải A-P", "mm"),
    ("cantilever_ratio", "Tỷ lệ vươn cantilever", ""),
    ("angle_diff_deg", "Độ lệch góc", "độ"),
    ("max_angle_deg", "Góc lớn nhất", "độ"),
    ("emergence_angle_deg", "Góc thoát cổ phục hình", "độ"),
    ("clinical_ci_ratio", "Tỷ lệ thân–trụ C/I", ""),
    ("insertion_torque_ncm", "Lực vặn ban đầu", "Ncm"),
    ("isq_value", "Chỉ số ISQ", ""),
    ("connector_area_mm2", "Tiết diện cầu nối", "mm2"),
    ("temp_c", "Nhiệt độ tiệt trùng", "độ C"),
    ("cycles", "Số chu kỳ", ""),
)

_MAX_EVIDENCE_LEN = 360
_MAX_SEARCH_LEN = 80
_MAX_REASON_LIST = 12
_EXTRA_DISPLAY_BLOCK_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|tmp|var|private|etc|opt|mnt|media|srv|root|data|usr|Library|System|Applications)[/][^\s\"']*"
    r"|[\\](?:Users|Windows|Program\s*Files(?:\s*\(x86\))?|ProgramData|Temp|tmp|var|etc|home|root|data|scans)[\\][^\s\"']*"
    r"|[A-Za-z]:[/\\]"
    r"|\\\\[A-Za-z0-9._-]+\\"
    r"|\b(?:file|https?|ftp|smb):[/\\]{2,}"
    r")",
    re.IGNORECASE,
)
_EXTRA_F06_DISPLAY_RE = re.compile(
    r"\b(?:"
    r"bone\s+density"
    r"|mat\s+do\s+xuong"
    r"|xuong\s+loai\s+(?:[1-5]|i{1,3}|iv|v)"
    r"|loai\s+xuong\s+(?:[1-5]|i{1,3}|iv|v)"
    r")\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Compact high-contrast QSS (374px-safe, dark studio palette)
# ---------------------------------------------------------------------------
_STATUS_STYLE: Dict[str, str] = {
    "BLOCKED": (
        "background-color:#7f1d1d; color:#ffffff; border:1px solid #ef4444; "
        "border-radius:4px; padding:2px 6px; font-weight:600; font-size:11px;"
    ),
    "FAIL": (
        "background-color:#7c2d12; color:#ffffff; border:1px solid #f97316; "
        "border-radius:4px; padding:2px 6px; font-weight:600; font-size:11px;"
    ),
    "UNKNOWN": (
        "background-color:#713f12; color:#fef9c3; border:1px solid #eab308; "
        "border-radius:4px; padding:2px 6px; font-weight:600; font-size:11px;"
    ),
    "PASS": (
        "background-color:#064e3b; color:#d1fae5; border:1px solid #10b981; "
        "border-radius:4px; padding:2px 6px; font-weight:600; font-size:11px;"
    ),
}
_BANNER_QSS = (
    "background-color:#92400e; color:#ffffff; border:1px solid #f59e0b; "
    "border-radius:6px; padding:6px 8px; font-weight:600; font-size:11px;"
)
_GOVERNANCE_QSS = (
    "background-color:#0f2942; color:#bae6fd; border:1px solid #0284c7; "
    "border-radius:5px; padding:4px 8px; font-weight:600; font-size:11px;"
)
_SUMMARY_FRAME_QSS = (
    "background-color:#1e293b; color:#f1f5f9; border:1px solid #334155; "
    "border-radius:6px;"
)
_FILTER_FRAME_QSS = (
    "background-color:#162033; color:#e2e8f0; border:1px solid #334155; "
    "border-radius:6px;"
)
_FINDING_FRAME_QSS = (
    "background-color:#162033; color:#f1f5f9; border:1px solid #334155; "
    "border-radius:6px;"
)
_ENGINE_FRAME_QSS = (
    "background-color:#111a2b; color:#e2e8f0; border:1px solid #2b3a55; "
    "border-radius:5px;"
)
_ACTION_BTN_QSS = (
    "background-color:#0284c7; color:#ffffff; border:1px solid #38bdf8; "
    "border-radius:4px; padding:4px 8px; font-weight:600; font-size:11px;"
)
_SECONDARY_BTN_QSS = (
    "background-color:#263449; color:#f1f5f9; border:1px solid #475569; "
    "border-radius:4px; padding:4px 8px; font-size:11px;"
)
_SECTION_HDR_QSS = (
    "color:#cbd5e1; font-weight:700; font-size:12px; padding:4px 2px;"
)
_META_QSS = "color:#94a3b8; font-size:11px;"


# ---------------------------------------------------------------------------
# Frozen public dataclasses: 37-QC-engine catalog & presenter view models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QcEngineGuide:
    """Static clean-room Vietnamese explanation metadata for one ``ivn/*qc*.py`` engine."""

    engine_key: str
    domain: str
    target_step: int
    title_vi: str
    summary_vi: str
    bsr_context_vi: str
    checklist_vi: Tuple[str, ...]
    reason_hints_vi: Mapping[str, str] = MappingProxyType({})

    def __post_init__(self) -> None:
        if type(self.engine_key) is not str or not self.engine_key.endswith("_qc"):
            raise ValueError("engine_key phải khớp định dạng mô-đun *_qc.")
        if type(self.domain) is not str or self.domain not in CANONICAL_DOMAIN_KEYS:
            raise ValueError("domain không thuộc danh mục 7 phân hệ chuẩn.")
        if type(self.target_step) is not int or not (1 <= self.target_step <= 9):
            raise ValueError("target_step phải nằm trong khoảng 1..9.")
        for fname in ("title_vi", "summary_vi", "bsr_context_vi"):
            val = getattr(self, fname)
            if type(val) is not str or not val.strip():
                raise ValueError(f"{fname} không được để trống.")
        if (
            type(self.checklist_vi) is not tuple
            or not self.checklist_vi
            or not all(type(x) is str and x.strip() for x in self.checklist_vi)
        ):
            raise ValueError("checklist_vi phải là tuple chuỗi không rỗng.")
        object.__setattr__(self, "reason_hints_vi", MappingProxyType(dict(self.reason_hints_vi)))


@dataclass(frozen=True)
class QcEngineWarningItem:
    """Immutable read-only evaluated advisory item for one of the 37 QC engines."""

    priority: int
    engine_key: str
    domain: str
    status: str
    target_step: int
    title_vi: str
    summary_vi: str
    bsr_context_vi: str
    reason_codes: Tuple[str, ...]
    evidence_vi: str
    checklist_vi: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    approval_implied: bool = False
    can_mutate_review_graph: bool = False

    def __post_init__(self) -> None:
        if type(self.priority) is not int or self.priority < 1:
            raise ValueError("priority phải là số nguyên dương.")
        if type(self.domain) is not str or self.domain not in CANONICAL_DOMAIN_KEYS:
            raise ValueError("domain không hợp lệ.")
        if type(self.status) is not str or self.status not in ALLOWED_STATUSES:
            raise ValueError("status phải thuộc {'BLOCKED', 'FAIL', 'UNKNOWN', 'PASS'}.")
        if type(self.target_step) is not int or not (1 <= self.target_step <= 9):
            raise ValueError("target_step phải nằm trong khoảng 1..9.")
        if self.evidence_tier != "ESTIMATED":
            raise ValueError("evidence_tier bắt buộc là 'ESTIMATED'.")
        if self.review_mode != "draft_ai":
            raise ValueError("review_mode bắt buộc là 'draft_ai'.")
        if self.requires_doctor_confirmation is not True:
            raise ValueError("requires_doctor_confirmation bắt buộc là True.")
        if self.approval_implied is not False:
            raise ValueError("approval_implied bắt buộc là False.")
        if self.can_mutate_review_graph is not False:
            raise ValueError("can_mutate_review_graph bắt buộc là False.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "priority": self.priority,
            "engine_key": self.engine_key,
            "domain": self.domain,
            "status": self.status,
            "target_step": self.target_step,
            "title_vi": self.title_vi,
            "summary_vi": self.summary_vi,
            "bsr_context_vi": self.bsr_context_vi,
            "reason_codes": list(self.reason_codes),
            "evidence_vi": self.evidence_vi,
            "checklist_vi": list(self.checklist_vi),
            "evidence_tier": self.evidence_tier,
            "review_mode": self.review_mode,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
            "approval_implied": self.approval_implied,
            "can_mutate_review_graph": self.can_mutate_review_graph,
        }


@dataclass(frozen=True)
class CopilotPresenterState:
    """Complete pure-Python read-only state backing ``StudioClinicalCopilotPanel``."""

    brief: ClinicalCopilotBrief
    engine_items: Tuple[QcEngineWarningItem, ...]
    filtered_engine_items: Tuple[QcEngineWarningItem, ...]
    engine_counts: Mapping[str, int]
    active_severity_filter: str = "ALL"
    active_domain_filter: str = "ALL"
    active_search_query: str = ""
    redaction_count: int = 0
    governance_stamp_vi: str = GOVERNANCE_STAMP_VI
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    review_status: str = "advisory_only"
    requires_doctor_confirmation: bool = True
    approval_implied: bool = False
    can_mutate_review_graph: bool = False

    def __post_init__(self) -> None:
        if type(self.brief) is not ClinicalCopilotBrief:
            raise TypeError("brief bắt buộc là ClinicalCopilotBrief.")
        if self.active_severity_filter not in _ALLOWED_SEVERITY_FILTERS:
            raise ValueError("active_severity_filter không hợp lệ.")
        if self.active_domain_filter not in _ALLOWED_DOMAIN_FILTERS:
            raise ValueError("active_domain_filter không hợp lệ.")
        if self.evidence_tier != "ESTIMATED" or self.review_mode != "draft_ai":
            raise ValueError("Nhãn ESTIMATED / draft_ai không được phép gỡ bỏ.")
        if self.review_status != "advisory_only":
            raise ValueError("review_status bắt buộc là 'advisory_only'.")
        if self.requires_doctor_confirmation is not True:
            raise ValueError("requires_doctor_confirmation bắt buộc là True.")
        if self.approval_implied is not False or self.can_mutate_review_graph is not False:
            raise ValueError("Copilot bắt buộc không ngụ ý phê duyệt và không sửa ReviewGraph.")
        counts_copy: Dict[str, int] = {}
        for k in ("BLOCKED", "FAIL", "UNKNOWN", "PASS", "total"):
            raw_cnt = self.engine_counts.get(k, 0)
            if type(raw_cnt) is not int or raw_cnt < 0:
                raise ValueError("engine_counts phải chứa số nguyên int thuần >= 0.")
            counts_copy[k] = raw_cnt
        object.__setattr__(self, "engine_counts", MappingProxyType(counts_copy))


# ---------------------------------------------------------------------------
# Complete 37-engine QC catalog (1-to-1 with ivn/*qc*.py on Cluster F)
# Clean-room only; zero raw pseudocode, zero PHI, zero F06, zero approval claims.
# ---------------------------------------------------------------------------
QC_ENGINE_CATALOG: Tuple[QcEngineGuide, ...] = (
    # --- imaging_f06 (3) ---
    QcEngineGuide(
        engine_key="mesh_qc",
        domain="imaging_f06",
        target_step=1,
        title_vi="Chất lượng lưới IOS và dấu cắn",
        summary_vi="Kiểm tra lưới scan đầu vào có cạnh biên hở, cạnh phi đa tạp, mặt tự cắt hoặc tỷ lệ tam giác quá nhọn trước khi dựng máng.",
        bsr_context_vi="BSR (CMesh) và kiểm định lưới IVN/OSS",
        checklist_vi=(
            "Rà lại biên hở và vùng gấp mép trên mẫu scan hàm tại Bước 1.",
            "Chạy đóng biên hoặc làm sạch lưới trước khi tạo thân máng phẫu thuật.",
        ),
        reason_hints_vi={
            "BOUNDARY_EDGES_EXCEEDED": "lưới còn quá nhiều cạnh biên hở",
            "NON_MANIFOLD_EDGES_EXCEEDED": "lưới có cạnh phi đa tạp gây lỗi phép cắt",
            "SELF_INTERSECTIONS_EXCEEDED": "lưới còn mặt tam giác tự cắt nhau",
            "MAX_ASPECT_RATIO_EXCEEDED": "có tam giác mảnh bất thường làm kém ổn định",
        },
    ),
    QcEngineGuide(
        engine_key="metal_artifact_qc",
        domain="imaging_f06",
        target_step=1,
        title_vi="Vùng nhiễu kim loại CBCT",
        summary_vi="Phát hiện vùng tán xạ hoặc vệt sọc từ phục hình kim loại giao cắt với vị trí implant, mốc ghép hoặc cấu trúc giải phẫu nhạy cảm.",
        bsr_context_vi="Kiểm định hình ảnh CBCT nội bộ IVN",
        checklist_vi=(
            "Đối chiếu lát cắt ngang qua các chụp mão kim loại tại Bước 1 và Bước 3.",
            "Tránh đặt điểm mốc ghép CBCT–IOS ngay trên vùng có vệt sọc tán xạ.",
        ),
        reason_hints_vi={
            "PLANNED_IMPLANT_IN_SCATTER_SLAB": "vị trí implant nằm trong dải tán xạ kim loại",
            "PLANNED_IMPLANT_IN_STREAK_BRIDGE": "implant cắt ngang cầu vệt sọc kim loại",
            "FIDUCIAL_CONTAMINATED_BY_ARTIFACT": "điểm mốc đăng ký nằm trong vùng nhiễu",
            "VITAL_STRUCTURE_IN_SCATTER_ZONE": "cấu trúc giải phẫu nhạy cảm bị nhiễu che mờ",
            "CORRIDOR_SCATTER_OVERLAP_EXCEEDED": "phần lớn hành lang khoan nằm trong vùng nhiễu",
        },
    ),
    QcEngineGuide(
        engine_key="cpr_distortion_qc",
        domain="imaging_f06",
        target_step=2,
        title_vi="Biến dạng đường toàn cảnh CPR",
        summary_vi="Kiểm tra đường cong cung hàm tái tạo toàn cảnh có tự cắt, gập góc quá mạnh, lượn sóng ngoài mặt phẳng hoặc làm giãn sai bề rộng sống hàm.",
        bsr_context_vi="BSR (CDentalCurve/CCurvedSlice) và IVN",
        checklist_vi=(
            "Kéo mượt các điểm điều khiển đường cung hàm tại Bước 2.",
            "Không dùng ảnh toàn cảnh CPR để đo chiều rộng ngoài–trong của sống hàm.",
        ),
        reason_hints_vi={
            "ARCH_CURVE_SELF_INTERSECTS": "đường cung hàm tự cắt nhau",
            "CAUSTIC_SLICE_FOLDOVER_RISK": "lát cắt vuông góc có nguy cơ chồng lấp gập mặt",
            "ARCH_KINK_ANGLE_EXCEEDED": "đường cung hàm có góc gập quá nhọn",
            "SLICE_OBLIQUITY_EXCEEDED": "góc nghiêng lát cắt làm sai lệch kích thước chiếu",
            "RIDGE_WIDTH_EXAGGERATION_EXCEEDED": "bề rộng sống hàm trên lát cắt bị phóng đại quá mức",
        },
    ),
    # --- registration_arch (1) ---
    QcEngineGuide(
        engine_key="dual_scan_marker_qc",
        domain="registration_arch",
        target_step=4,
        title_vi="Mốc cản quang ghép hai lần quét",
        summary_vi="Đánh giá số mốc, cự ly giữa các mốc, tính đồng phẳng, phản xạ gương và sai số dự báo TRE của bộ mốc cản quang trong phép ghép hai lần quét.",
        bsr_context_vi="BSR (Dual-Scan/Scan Appliance) và IVN",
        checklist_vi=(
            "Đảm bảo đủ mốc phân bố rộng, không thẳng hàng và không đồng phẳng tại Bước 4.",
            "Kiểm tra độ khớp thực tế trên ít nhất 3 vùng răng hoặc nền hàm riêng biệt.",
        ),
        reason_hints_vi={
            "INSUFFICIENT_MARKERS": "không đủ số lượng mốc cản quang tối thiểu",
            "MARKER_COUNT_MISMATCH": "số mốc giữa hai bản quét không khớp nhau",
            "COLLINEAR_OR_COPLANAR_MARKERS": "các mốc xếp gần thẳng hàng hoặc cùng mặt phẳng",
            "REFLECTION_DETECTED": "phát hiện phép phản xạ sai hướng không gian",
            "FRE_EXCEEDED": "sai số khớp tại mốc (FRE) vượt ngưỡng",
            "PREDICTED_TRE_EXCEEDED": "sai số dự báo tại vùng mục tiêu (TRE) vượt ngưỡng",
        },
    ),
    # --- anatomy_canal_sinus (2) ---
    QcEngineGuide(
        engine_key="lateral_sinus_window_qc",
        domain="anatomy_canal_sinus",
        target_step=3,
        title_vi="Cửa sổ nâng xoang bên và mạch PSAA",
        summary_vi="Kiểm tra kích thước, độ bo góc, bờ dưới cửa sổ xương thành ngoài xoang hàm, vách xoang, chân răng kề và khoảng cách tới mạch PSAA.",
        bsr_context_vi="Mở rộng IVN (BSR chưa có module tự động riêng)",
        checklist_vi=(
            "Xác minh đường đi mạch PSAA và vách ngăn trong xoang trên lát cắt liên tiếp tại Bước 3.",
            "Đo lại khoảng cách từ bờ cửa sổ dự kiến tới đỉnh chân răng lân cận.",
        ),
        reason_hints_vi={
            "PSAA_VESSEL_CLEARANCE_VIOLATION": "biên cửa sổ quá sát nhánh động mạch PSAA",
            "LARGE_PSAA_HEMORRHAGE_RISK": "nguy cơ chảy máu cao khi gặp mạch PSAA kích thước lớn",
            "ANTRAL_SEPTUM_INTERFERENCE": "cửa sổ giao cắt vách ngăn trong xoang hàm",
            "ADJACENT_ROOT_CLEARANCE_VIOLATION": "bờ cửa sổ quá gần chân răng kề cận",
            "WINDOW_CORNER_RADIUS_TOO_SHARP": "góc cửa sổ xương quá nhọn dễ làm rách màng",
        },
    ),
    QcEngineGuide(
        engine_key="gbr_tenting_qc",
        domain="anatomy_canal_sinus",
        target_step=3,
        title_vi="Vít chống lều ghép xương GBR",
        summary_vi="Đánh giá độ bám xương, xuyên bản xương chóp, chiều cao nâng màng và va chạm giữa các vít chống lều với chân răng hoặc cấu trúc nguy hiểm.",
        bsr_context_vi="Mở rộng IVN (BSR chưa có simulator ghép xương riêng)",
        checklist_vi=(
            "Kiểm tra độ bám của từng vít chống lều trong xương nền tại Bước 3 và Bước 7.",
            "Xác nhận không có vít nào chọc sát chóp chân răng hoặc ống thần kinh.",
        ),
        reason_hints_vi={
            "INSUFFICIENT_TENTING_SCREWS": "chưa đủ số vít nâng màng cho vùng khuyết xương",
            "INSUFFICIENT_SCREW_PURCHASE": "chiều dài bám xương của vít chống lều chưa đạt",
            "APICAL_CORTEX_OVERPENETRATION": "đầu vít vượt qua vỏ xương đối diện quá giới hạn",
            "OBSTACLE_CLEARANCE_VIOLATION": "vít chống lều quá sát cấu trúc giải phẫu nhạy cảm",
            "MEMBRANE_SPAN_UNSUPPORTED": "khoảng màng ghép không có điểm chống lều vượt ngưỡng",
        },
    ),
    # --- implant_bone (8) ---
    QcEngineGuide(
        engine_key="ap_spread_qc",
        domain="implant_bone",
        target_step=7,
        title_vi="Độ trải trước–sau A-P và nhịp vươn",
        summary_vi="Đánh giá độ trải A-P, diện tích đa giác nâng đỡ cũng như chiều dài nhịp vươn cantilever và độ nghiêng trụ xa trên phục hình toàn hàm All-on-X.",
        bsr_context_vi="Cơ sinh học toàn hàm IVN (bổ sung cho BSR)",
        checklist_vi=(
            "Rà lại vị trí hai trụ xa nhất và chiều dài nhịp vươn dự kiến tại Bước 7.",
            "Cân nhắc thêm trụ hoặc thu ngắn nhịp vươn nếu tỷ lệ cantilever cao.",
        ),
        reason_hints_vi={
            "AP_SPREAD_BELOW_MIN": "độ trải trước–sau (A-P spread) nhỏ hơn mức tối thiểu",
            "CANTILEVER_RATIO_EXCEEDED": "tỷ lệ nhịp vươn trên độ trải A-P vượt ngưỡng",
            "CANTILEVER_LENGTH_EXCEEDED": "chiều dài nhịp vươn xa vượt giới hạn",
            "SUPPORT_POLYGON_AREA_BELOW_MIN": "diện tích đa giác nâng đỡ quá nhỏ",
            "DISTAL_TILT_EXCEEDED": "độ nghiêng trụ xa vượt giới hạn thiết kế",
        },
    ),
    QcEngineGuide(
        engine_key="bone_reduction_qc",
        domain="implant_bone",
        target_step=7,
        title_vi="Mặt phẳng hạ xương ổ răng",
        summary_vi="Kiểm tra bề rộng mặt phẳng sau hạ xương, biên xương ngoài–trong, chiều cao xương còn lại và khoảng cách tới cấu trúc giải phẫu quan trọng.",
        bsr_context_vi="Kiểm định hạ xương IVN (bổ sung cho BSR)",
        checklist_vi=(
            "Đối chiếu lượng xương cần hạ với khoảng phục hình và đường cười tại Bước 7.",
            "Kiểm tra khoảng hở từ mặt cắt hạ xương tới ống thần kinh hoặc đáy xoang.",
        ),
        reason_hints_vi={
            "PLATEAU_WIDTH_INSUFFICIENT": "bề rộng mặt xương phẳng sau hạ không đủ chỗ đặt trụ",
            "BUCCOLINGUAL_WALL_MARGIN_INSUFFICIENT": "mép xương ngoài–trong quanh trụ quá mỏng",
            "RESIDUAL_BONE_HEIGHT_INSUFFICIENT": "chiều cao xương còn lại sau hạ dưới ngưỡng",
            "VITAL_STRUCTURE_CLEARANCE_VIOLATION": "mặt cắt quá gần cấu trúc giải phẫu nguy hiểm",
        },
    ),
    QcEngineGuide(
        engine_key="crestal_depth_qc",
        domain="implant_bone",
        target_step=7,
        title_vi="Độ sâu bệ implant quanh mào xương",
        summary_vi="Đo mức ngập hoặc lộ bệ cổ implant quanh 360 độ mào xương dốc để cảnh báo nguy cơ lộ ren hoặc thiếu mô mềm trên mào.",
        bsr_context_vi="Kiểm định cổ trụ IVN (bổ sung cho BSR)",
        checklist_vi=(
            "Kiểm tra lát cắt đứng qua mặt ngoài, trong, gần và xa của bệ implant tại Bước 7.",
            "Điều chỉnh độ sâu trụ theo điểm xương thấp nhất trên sống hàm dốc.",
        ),
        reason_hints_vi={
            "CRESTAL_EXPOSURE_EXCEEDED": "một phần bệ cổ implant bị lộ trên mào xương",
            "SLOPED_RIDGE_ASYMMETRY_EXCEEDED": "chênh lệch độ sâu xương giữa hai mặt quá lớn",
            "SUPRACRESTAL_TISSUE_INSUFFICIENT": "chiều cao mô mềm phía trên bệ chưa đủ",
        },
    ),
    QcEngineGuide(
        engine_key="crown_implant_ratio_qc",
        domain="implant_bone",
        target_step=7,
        title_vi="Tỷ lệ thân–trụ C/I và lực lệch tâm",
        summary_vi="Đánh giá tỷ lệ chiều cao mão trên chiều dài trụ trong xương cùng độ lệch tâm lực nhai và góc tải ngoài trục.",
        bsr_context_vi="Cơ sinh học đơn lẻ/cầu IVN",
        checklist_vi=(
            "Kiểm tra chiều dài trụ khả dụng và kích thước đứng phục hình tại Bước 6 và Bước 7.",
            "Đánh giá thu hẹp bản nhai hoặc nẹp liên kết đa trụ khi đòn bẩy cao.",
        ),
        reason_hints_vi={
            "ANATOMICAL_CI_RATIO_EXCEEDED": "tỷ lệ thân–trụ giải phẫu vượt ngưỡng",
            "CLINICAL_CI_RATIO_EXCEEDED": "tỷ lệ thân–trụ lâm sàng vượt ngưỡng",
            "OCCLUSAL_ECCENTRICITY_EXCEEDED": "điểm tiếp xúc nhai lệch tâm quá xa trục trụ",
            "OFF_AXIS_LOAD_ANGLE_EXCEEDED": "góc chịu lực lệch trục vượt ngưỡng khuyến nghị",
            "INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE": "phần trụ nằm trong xương chưa đủ dài",
        },
    ),
    QcEngineGuide(
        engine_key="primary_stability_loading_qc",
        domain="implant_bone",
        target_step=7,
        title_vi="Ổn định sơ khởi và điều kiện tải lực",
        summary_vi="Kiểm tra các chỉ số cơ học đo trực tiếp (lực vặn Ncm, ISQ) và điều kiện nẹp ngang cung trước khi cân nhắc tải lực tức thì; không suy từ ảnh CBCT.",
        bsr_context_vi="Cơ học thực đo IVN (theo quy tắc F06)",
        checklist_vi=(
            "Chỉ nhập lực vặn và chỉ số ISQ đo thực tế khi phẫu thuật.",
            "Cân nhắc trì hoãn tải lực nếu độ ổn định thấp hoặc có cận chức năng.",
        ),
        reason_hints_vi={
            "INSUFFICIENT_PRIMARY_TORQUE": "lực vặn ban đầu chưa đạt ngưỡng tải tức thì",
            "EXCESSIVE_INSERTION_TORQUE_COMPRESSION": "lực vặn quá cao gây nguy cơ nén quá mức cổ xương",
            "INSUFFICIENT_ISQ_STABILITY": "chỉ số ổn định ISQ thấp hơn ngưỡng",
            "CROSS_ARCH_SPLINT_SPAN_INSUFFICIENT": "độ trải nẹp liên kết ngang cung chưa đủ",
        },
    ),
    QcEngineGuide(
        engine_key="socket_engagement_qc",
        domain="implant_bone",
        target_step=7,
        title_vi="Bám xương ổ răng nhổ tức thì",
        summary_vi="Kiểm tra phần bám xương phía chóp, độ dày vách ngoài, nguy cơ thủng mặt ngoài chóp và khe nhảy cần cân nhắc ghép xương khi cấy tức thì.",
        bsr_context_vi="Kiểm định cấy tức thì IVN",
        checklist_vi=(
            "Đo chiều dài xương bám thực tế phía trên chóp ổ nhổ tại Bước 7.",
            "Đánh giá nguy cơ hở ren và nhu cầu ghép khe nhảy mặt ngoài.",
        ),
        reason_hints_vi={
            "APICAL_ENGAGEMENT_INSUFFICIENT": "chiều dài bám xương vùng chóp chưa đủ",
            "BUCCAL_PLATE_THIN_OR_DEHISCENCE": "vách xương mặt ngoài quá mỏng hoặc khuyết",
            "APEX_FENESTRATION_DETECTED": "chóp trụ có nguy cơ xuyên ra ngoài bản xương",
            "JUMPING_GAP_REQUIRES_GRAFT": "khe nhảy mặt ngoài rộng cần cân nhắc ghép xương",
            "BONE_GEOMETRY_UNCERTIFIED": "hình học ổ nhổ chưa được bác sĩ xác nhận",
        },
    ),
    QcEngineGuide(
        engine_key="zygomatic_anchorage_qc",
        domain="implant_bone",
        target_step=7,
        title_vi="Neo giữ xương gò má và chân bướm",
        summary_vi="Đánh giá chiều dài neo xương gò má, khoảng cách sàn ổ mắt, hành lang mạch thần kinh, va chạm giữa các trụ gò má và độ vươn khẩu cái.",
        bsr_context_vi="Kiểm định neo giữ ngoài hàm IVN",
        checklist_vi=(
            "Kiểm tra chóp trụ gò má so với sàn ổ mắt và bờ sau trên mặt cắt 3D tại Bước 7.",
            "Xác nhận không có giao cắt giữa hai trụ cùng bên.",
        ),
        reason_hints_vi={
            "APICAL_ANCHORAGE_INSUFFICIENT": "đoạn xương neo vùng chóp gò má chưa đủ",
            "ORBITAL_FLOOR_CLEARANCE_VIOLATION": "hướng trụ quá sát sàn ổ mắt",
            "NEUROVASCULAR_CORRIDOR_VIOLATION": "trụ cắt gần hành lang mạch thần kinh",
            "INTER_ZYGOMATIC_COLLISION": "hai trụ gò má có nguy cơ va chạm nhau",
            "PALATAL_CANTILEVER_EXCEEDED": "độ vươn cổ trụ về phía khẩu cái quá lớn",
        },
    ),
    QcEngineGuide(
        engine_key="placement_deviation_qc",
        domain="implant_bone",
        target_step=8,
        title_vi="Sai lệch 3D đặt thực tế so với kế hoạch",
        summary_vi="So sánh sai số vị trí cổ, chóp, độ sâu thẳng đứng, góc trục và xoay chỉ mục lục giác giữa vị trí thực tế sau mổ và kế hoạch ban đầu.",
        bsr_context_vi="Kiểm chứng hậu phẫu và đánh giá chất lượng IVN",
        checklist_vi=(
            "Đối chiếu sai lệch vùng chóp với khoảng an toàn ống thần kinh và xoang tại Bước 8.",
            "Lưu lại nguyên nhân sai lệch nếu do độ rơ máng hoặc thao tác lâm sàng.",
        ),
        reason_hints_vi={
            "CORONAL_3D_DEVIATION_EXCEEDED": "sai lệch 3D vùng cổ trụ vượt ngưỡng",
            "APICAL_3D_DEVIATION_EXCEEDED": "sai lệch 3D vùng chóp trụ vượt ngưỡng",
            "VERTICAL_OVERDRILL_DEPTH_EXCEEDED": "khoan hoặc đặt trụ sâu hơn kế hoạch quá giới hạn",
            "VERTICAL_SHALLOW_SEATING_EXCEEDED": "trụ đặt nông hơn kế hoạch quá giới hạn",
            "ANGULAR_AXIS_DEVIATION_EXCEEDED": "góc lệch trục implant vượt ngưỡng cho phép",
        },
    ),
    # --- surgical_guide (12) ---
    QcEngineGuide(
        engine_key="drill_key_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Khóa khoan và khoảng há miệng",
        summary_vi="Kiểm tra tay cầm khóa khoan (drill-key) và đầu tay khoan có va chạm răng kề hoặc vượt quá khả năng há miệng ở vùng răng sau hay không.",
        bsr_context_vi="BSR (Guide/Longest Drill) và kiểm tra OSS/IVN",
        checklist_vi=(
            "Xác nhận độ há miệng tối đa đo trực tiếp trên người được khám trước khi chốt máng.",
            "Kiểm tra khe hở tay cầm khóa khoan so với răng bên cạnh tại Bước 7.",
        ),
        reason_hints_vi={
            "MOUTH_OPENING_INSUFFICIENT": "khoảng há miệng không đủ cho chiều dài mũi khoan",
            "OPENING_MARGIN_BELOW_MIN": "dư địa há miệng an toàn thấp hơn ngưỡng",
            "DRILL_KEY_ADJACENT_COLLISION": "khóa khoan va chạm răng kề hoặc ống lân cận",
            "HANDPIECE_ADJACENT_COLLISION": "đầu tay khoan bị cản bởi răng kế cận",
            "DRILL_LENGTH_BELOW_STACK_MINIMUM": "mũi khoan không đủ dài so với tổng chiều cao ống",
        },
    ),
    QcEngineGuide(
        engine_key="drill_sequence_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Trình tự mũi khoan và tưới nguội",
        summary_vi="Kiểm tra thứ tự tăng đường kính mũi khoan có đơn điệu, bước nhảy hợp lý, không vượt chiều sâu cho phép, không rơ ống sleeve và có tưới nguội.",
        bsr_context_vi="BSR (CDBDrillSequenceInfo, cờ 0x10/0x20) và IVN",
        checklist_vi=(
            "Kiểm tra từng bước mũi khoan khớp đúng bộ kit khoan hãng tại Bước 7.",
            "Xác nhận tổng chiều sâu khoan có bù độ cao ống dẫn và gờ chặn.",
        ),
        reason_hints_vi={
            "NON_MONOTONIC_DIAMETER": "đường kính mũi khoan không tăng dần theo trình tự",
            "DIAMETER_STEP_JUMP_EXCEEDED": "bước nhảy đường kính giữa hai mũi khoan quá lớn",
            "TARGET_DEPTH_EXCEEDS_IMPLANT_BUDGET": "độ sâu mũi khoan vượt giới hạn an toàn",
            "SLEEVE_INTERFERENCE": "mũi khoan kẹt hoặc cạ vào thành ống dẫn",
            "SLEEVE_EXCESSIVE_PLAY": "độ rơ giữa mũi khoan và ống dẫn quá lớn",
            "IRRIGATION_MISSING_OR_BLOCKED": "quy trình thiếu hoặc bị che khuất đường tưới nguội",
        },
    ),
    QcEngineGuide(
        engine_key="fixation_pin_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Vít cố định máng (Anchor Pin)",
        summary_vi="Kiểm tra số lượng, độ bám xương, xuyên bản trong, góc trượt điểm vào và va chạm với implant hoặc cấu trúc giải phẫu (bổ sung lỗ hổng BSR không kiểm pin).",
        bsr_context_vi="Mở rộng IVN (tài liệu hướng dẫn BSR ghi nhận không kiểm pin)",
        checklist_vi=(
            "Xác nhận mỗi vít cố định bám đủ xương vỏ và không sát chóp chân răng tại Bước 7.",
            "Tránh đặt góc vào quá trượt trên mặt nghiêng của sống hàm.",
        ),
        reason_hints_vi={
            "INSUFFICIENT_FIXATION_PINS": "số vít cố định máng chưa đủ ổn định",
            "INSUFFICIENT_BONE_ENGAGEMENT": "chiều dài bám xương của vít cố định quá ngắn",
            "LINGUAL_CORTEX_OVERPENETRATION": "đầu vít vượt qua vỏ xương mặt trong",
            "ENTRY_SKIVE_ANGLE_EXCEEDED": "góc vào quá nghiêng dễ làm trượt mũi khoan pin",
            "IMPLANT_CLEARANCE_VIOLATION": "vít cố định quá gần thân trụ implant",
        },
    ),
    QcEngineGuide(
        engine_key="frenum_palatal_extension_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Giải phóng thắng môi và giới hạn khẩu cái",
        summary_vi="Kiểm tra biên máng toàn hàm có tì đè thắng môi/má, vùng thoát lỗ cằm, vượt quá đường rung khẩu cái sau hoặc viền máng quá mỏng.",
        bsr_context_vi="Kiểm định biên mô mềm máng IVN",
        checklist_vi=(
            "Kiểm tra khoét giải phóng thắng môi và thắng má trên mô hình tại Bước 7.",
            "Xác nhận bờ sau máng hàm trên không chồm quá đường rung.",
        ),
        reason_hints_vi={
            "FRENUM_IMPINGEMENT_VIOLATION": "viền máng tì đè lên thắng môi hoặc thắng má",
            "MENTAL_EMERGENCE_IMPINGEMENT_VIOLATION": "viền máng ép gần vùng thoát thần kinh cằm",
            "POSTERIOR_VIBRATING_LINE_OVEREXTENSION": "máng phủ quá đường rung khẩu cái sau",
            "FLANGE_EDGE_TOO_THIN": "bờ viền cánh máng quá mỏng dễ nứt khi phẫu thuật",
        },
    ),
    QcEngineGuide(
        engine_key="guide_bridge_strength_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Độ bền cầu nối và cánh vươn máng",
        summary_vi="Đánh giá bề dày thành nhựa giữa hai ống dẫn sleeve liền kề, chiều dài cánh vươn tự do và độ võng gây lệch chóp khi chịu lực khoan.",
        bsr_context_vi="OSS (guideValidate.ts) và cơ học nhựa IVN",
        checklist_vi=(
            "Tăng bề dày nhựa hoặc bổ sung vít/thanh nối giữa hai ống khoan gần nhau tại Bước 7.",
            "Kiểm tra vùng mất răng tự do phía sau có đủ điểm tựa.",
        ),
        reason_hints_vi={
            "INTER_SLEEVE_BRIDGE_TOO_THIN": "thành nhựa nối giữa hai lỗ sleeve quá mỏng",
            "CANTILEVER_WING_SPAN_EXCEEDED": "cánh máng vươn tự do quá dài",
            "CANTILEVER_WING_DEFLECTION_EXCEEDED": "độ võng cánh máng vượt ngưỡng cho phép",
            "INDUCED_APICAL_DEVIATION_EXCEEDED": "độ võng gây lệch hướng chóp vượt ngưỡng",
        },
    ),
    QcEngineGuide(
        engine_key="guide_print_support_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Hướng in 3D và vùng cấm chống đỡ",
        summary_vi="Kiểm tra máng có vượt buồng in, tạo túi hút chân không, đảo không có chống đỡ hoặc có thanh chống đâm vào lòng máng hay lỗ gắn sleeve.",
        bsr_context_vi="Kiểm định chuẩn bị in 3D SLA/DLP IVN",
        checklist_vi=(
            "Xoay hướng in để thanh chống đỡ không chạm mặt trong lòng máng tại Bước 7.",
            "Kiểm tra toàn bộ lỗ gắn sleeve sạch bóng trước khi đưa đi in.",
        ),
        reason_hints_vi={
            "BUILD_ENVELOPE_EXCEEDED": "máng vượt kích thước buồng in đã cấu hình",
            "SUCTION_CUP_CAVITY_DETECTED": "phát hiện vùng lõm có nguy cơ hút chân không khi in",
            "SUPPORT_INTRUDES_INTAGLIO": "thanh chống đỡ in lấn vào mặt trong tiếp xúc mô",
            "SUPPORT_INTRUDES_SLEEVE_BORE": "thanh chống đỡ chạm vào lỗ gắn ống dẫn sleeve",
            "UNSUPPORTED_PRINT_ISLAND": "có vùng treo chưa được chống đỡ khi in",
        },
    ),
    QcEngineGuide(
        engine_key="guide_shrinkage_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Co ngót nhựa in và độ ô-van lỗ sleeve",
        summary_vi="Đánh giá biến dạng dị hướng sau in và sấy đèn đối với đường kính lỗ sleeve, độ méo ô-van, lệch trục ống và độ co ngang cung hàm.",
        bsr_context_vi="Rà soát dung sai vật liệu in 3D IVN",
        checklist_vi=(
            "Áp dụng hệ số bù co ngót đúng lô nhựa và máy in tại Bước 7.",
            "Thử lắp khít ống kim loại sleeve thực tế trên mẫu in trước phẫu thuật.",
        ),
        reason_hints_vi={
            "SLEEVE_BORE_SHRINKAGE_OUT_OF_TOLERANCE": "đường kính lỗ sleeve sau sấy lệch khỏi dung sai",
            "SLEEVE_BORE_OVALITY_EXCEEDED": "độ méo ô-van lỗ sleeve vượt giới hạn",
            "CROSS_ARCH_SPAN_DRIFT_EXCEEDED": "độ co biến dạng ngang cung hàm vượt ngưỡng",
            "POST_CURE_WALL_TOO_THIN": "bề dày thành sau sấy dưới ngưỡng an toàn",
            "SLEEVE_AXIS_ANGULAR_DRIFT_EXCEEDED": "trục lỗ sleeve bị nghiêng lệch sau co ngót",
        },
    ),
    QcEngineGuide(
        engine_key="guide_sterilization_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Tiệt trùng nhiệt và biến dạng máng",
        summary_vi="Kiểm tra phương pháp tiệt trùng, nhiệt độ, thời gian, số chu kỳ và khả năng cong vênh lỗ sleeve hoặc thân máng so với thông số vật liệu.",
        bsr_context_vi="Kiểm định tiệt trùng và dung sai IVN",
        checklist_vi=(
            "Đối chiếu nhiệt độ và số chu kỳ với hướng dẫn chính thức của nhà sản xuất nhựa.",
            "Không hấp nhiệt vượt quá mức chứng nhận nếu nhựa chỉ tương thích khử khuẩn lạnh.",
        ),
        reason_hints_vi={
            "STERILIZATION_METHOD_INCOMPATIBLE": "phương pháp tiệt trùng không tương thích vật liệu",
            "STERILIZATION_TEMP_EXCEEDED": "nhiệt độ tiệt trùng vượt ngưỡng chịu nhiệt",
            "STERILIZATION_CYCLES_EXCEEDED": "số chu kỳ tiệt trùng vượt mức cho phép",
            "ARCH_SPAN_WARPAGE_EXCEEDED": "độ cong vênh toàn cung sau tiệt trùng vượt ngưỡng",
            "SLEEVE_BORE_WARPAGE_EXCEEDED": "lỗ sleeve bị biến dạng vượt dung sai sau nhiệt",
        },
    ),
    QcEngineGuide(
        engine_key="irrigation_drill_stackup_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Rãnh tưới nguội và cộng dồn sai số độ sâu",
        summary_vi="Kiểm tra lỗ thoát tưới nguội quanh cổ ống sleeve không làm yếu thành máng và tính cộng dồn sai số độ sâu khoan trong trường hợp xấu nhất.",
        bsr_context_vi="BSR (công thức độ sâu L) và kiểm tra OSS/IVN",
        checklist_vi=(
            "Đảm bảo rãnh tưới nguội mở đúng phía mào xương và đủ tiết diện tại Bước 7.",
            "Kiểm tra khoảng hở xấu nhất tới ống thần kinh và xoang khi cộng dồn sai số.",
        ),
        reason_hints_vi={
            "IRRIGATION_VENT_MISSING": "thiếu rãnh tưới nguội cho mũi khoan dẫn hướng",
            "IRRIGATION_VENT_TOO_SMALL": "rãnh tưới nguội quá nhỏ dễ gây quá nhiệt xương",
            "SLEEVE_WALL_WEAKENED_BY_VENT": "rãnh tưới nguội làm mỏng thành quanh ống dẫn",
            "DRILL_STOP_PLAN_MISMATCH": "cữ chặn mũi khoan không khớp kế hoạch đặt trụ",
            "WORST_CASE_VITAL_CLEARANCE_VIOLATION": "cộng dồn sai số làm mất khoảng an toàn",
        },
    ),
    QcEngineGuide(
        engine_key="mucosa_guide_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Độ tựa máng niêm mạc toàn hàm",
        summary_vi="Đánh giá mức nén mô mềm, khe hở giảm tải, diện tích chịu lực, độ trải nâng đỡ và vùng lẹm bờ viền của máng tựa niêm mạc hoặc xương.",
        bsr_context_vi="BSR (CUndercutsRemovedModel) và IVN",
        checklist_vi=(
            "Kiểm tra độ ổn định lắc bập bênh và vùng lẹm trước khi chốt máng tại Bước 7.",
            "Xác nhận khe hở giảm tải phù hợp với nền niêm mạc thực tế.",
        ),
        reason_hints_vi={
            "MUCOSAL_COMPRESSION_EXCEEDED": "mức lấn ép mô mềm vượt ngưỡng cho phép",
            "RELIEF_GAP_EXCESSIVE": "khoảng trống lòng máng quá rộng làm giảm độ định vị",
            "BEARING_CONTACT_AREA_INSUFFICIENT": "diện tích bề mặt tựa nâng đỡ chưa đủ",
            "FLANGE_UNDERCUT_EXCEEDED": "vùng lẹm bờ viền vượt mức cho phép lắp máng",
        },
    ),
    QcEngineGuide(
        engine_key="sleeve_fit_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Độ khít ống dẫn sleeve và thành bao",
        summary_vi="Kiểm tra liên tục độ giao thoa, khe hở quá rộng, độ ôm kín vòng, bề dày thành bao quanh và độ đồng trục của ống dẫn kim loại trong thân máng.",
        bsr_context_vi="BSR (CImplantValidator 0x40) và kiểm định liên tục IVN",
        checklist_vi=(
            "Kiểm tra va chạm ống sleeve với răng lân cận và mô mềm tại Bước 7.",
            "Xác nhận thành nhựa bao quanh ống đạt đủ bề dày cả phía ngoài lẫn trong.",
        ),
        reason_hints_vi={
            "BORE_INTERFERENCE": "lỗ máng bị thu hẹp hoặc vật thể cấn vào ống sleeve",
            "BORE_OVERSIZED_CLEARANCE": "khe hở quanh ống sleeve quá lớn gây lỏng trục",
            "BORE_INCOMPLETE_ENCLOSURE": "thành nhựa không ôm kín chu vi ống sleeve",
            "SURROUNDING_WALL_THIN": "bề dày thành nhựa quanh ống sleeve mỏng hơn ngưỡng",
            "AXIS_TILT_EXCEEDED": "trục lỗ trên máng bị lệch góc so với trục kế hoạch",
        },
    ),
    QcEngineGuide(
        engine_key="stackable_guide_qc",
        domain="surgical_guide",
        target_step=7,
        title_vi="Máng xếp chồng nhiều tầng",
        summary_vi="Kiểm tra số lượng chốt định vị liên tầng, sai số khớp chốt, độ trải tam giác, khoảng hở hạ xương và tổng chiều cao chồng tầng.",
        bsr_context_vi="Kiểm định máng xếp chồng IVN",
        checklist_vi=(
            "Kiểm tra từng tầng máng lắp khớp nhẹ và khóa cứng tại tối thiểu 3 chốt tại Bước 7.",
            "Đo tổng chiều cao chồng tầng so với khả năng há miệng thực tế.",
        ),
        reason_hints_vi={
            "INSUFFICIENT_INDEXING_ANCHORS": "chưa đủ chốt định vị giữa hai tầng máng",
            "ANCHOR_MISMATCH_EXCEEDED": "sai lệch vị trí chốt ghép giữa các tầng vượt ngưỡng",
            "ANCHOR_TRIPOD_SPAN_INSUFFICIENT": "chốt định vị nằm quá gần nhau, dễ xoay lệch",
            "STACK_HEIGHT_EXCEEDED": "tổng chiều cao bộ máng chồng tầng quá lớn",
            "INTER_TIER_SEATING_GAP_EXCEEDED": "khe hở giữa hai tầng máng vượt dung sai",
        },
    ),
    # --- prosthetics (10) ---
    QcEngineGuide(
        engine_key="asc_emergence_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Kênh vít nghiêng ASC và vùng thẩm mỹ",
        summary_vi="Kiểm tra góc nghiêng kênh vít, nguy cơ lỗ vít thoát mặt ngoài vùng thẩm mỹ, bề dày thành phục hình và chiều dài lưu giữ ống vít.",
        bsr_context_vi="BSR (ScrewTrajectory) và kiểm định ASC IVN",
        checklist_vi=(
            "Kiểm tra hướng thoát lỗ vít nằm gọn mặt trong răng cửa hoặc mặt nhai răng sau tại Bước 6.",
            "Xác nhận bề dày vật liệu quanh kênh vít đủ chịu lực.",
        ),
        reason_hints_vi={
            "ASC_ANGLE_EXCEEDED": "góc nghiêng kênh vít vượt khả năng đầu vặn ASC",
            "FACIAL_ESTHETIC_EXIT_VIOLATION": "lỗ vít thoát ra mặt ngoài vùng thẩm mỹ",
            "RESTORATIVE_WALL_TOO_THIN": "thành vật liệu phục hình quanh lỗ vít quá mỏng",
            "CHANNEL_BLIND_OR_NO_EXIT": "kênh vít chưa thông suốt qua mặt phục hình",
        },
    ),
    QcEngineGuide(
        engine_key="bar_framework_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Độ cứng khung thanh All-on-X",
        summary_vi="Kiểm tra tiết diện thanh, mô-men chống uốn, khoảng cách giữa các trụ, chiều dài cánh vươn và khe khít thụ động Sheffield của khung kim loại.",
        bsr_context_vi="Cơ học khung phục hình IVN",
        checklist_vi=(
            "Kiểm tra bề dày đứng và ngang của thanh tại vùng chịu lực chính ở Bước 6.",
            "Yêu cầu kiểm thử thụ động thực tế trên mẫu in trước khi giao hoàn thiện.",
        ),
        reason_hints_vi={
            "CROSS_SECTION_AREA_TOO_SMALL": "diện tích mặt cắt ngang thanh khung quá nhỏ",
            "INTER_IMPLANT_SPAN_EXCEEDED": "nhịp nối giữa hai trụ vượt giới hạn uốn",
            "BENDING_STRESS_SAFETY_VIOLATION": "ứng suất uốn vượt hệ số an toàn",
            "SHEFFIELD_PASSIVE_GAP_EXCEEDED": "khe hở kiểm thử thụ động vượt dung sai",
        },
    ),
    QcEngineGuide(
        engine_key="custom_abutment_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Trụ tùy chỉnh và đường hoàn tất",
        summary_vi="Kiểm tra độ sâu đường hoàn tất dưới nướu, nguy cơ lộ viền, chiều cao ống lưu giữ, góc thoát cổ nướu và áp lực nén mô mềm.",
        bsr_context_vi="BSR (xCustomAbutment/MarginLine) và IVN",
        checklist_vi=(
            "Kiểm tra viền hoàn tất không đặt quá sâu dưới nướu gây khó làm sạch xi măng tại Bước 6.",
            "Rà lại góc thoát cổ nướu và khoảng hở với gai nướu kế cận.",
        ),
        reason_hints_vi={
            "CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL": "đường hoàn tất nằm quá sâu dưới bờ nướu",
            "MARGIN_EXPOSED_SUPRAGINGIVAL": "viền đường hoàn tất lộ trên nướu ngoài dự kiến",
            "CHIMNEY_RETENTION_TOO_SHORT": "chiều cao phần cùi lưu giữ chưa đủ",
            "EMERGENCE_FLARE_ANGLE_EXCEEDED": "góc thoát cổ phục hình quá lớn",
            "SOFT_TISSUE_OVERCOMPRESSION": "cổ trụ ép mô mềm quá mức",
        },
    ),
    QcEngineGuide(
        engine_key="mua_drawpath_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Hướng lắp chung và lối vào trụ MUA",
        summary_vi="Đánh giá góc phân kỳ sau hiệu chỉnh MUA, va chạm bệ trụ, cản trở đầu vặn vít và độ chênh chiều cao giữa các bệ toàn hàm.",
        bsr_context_vi="Rà soát phục hình toàn hàm MUA IVN",
        checklist_vi=(
            "Kiểm tra hướng lắp chung rút thoát dễ dàng và đủ chỗ đưa đầu vặn tại Bước 6.",
            "Cân nhắc chỉ dùng góc MUA nghiêng khi thật sự cần thiết cho độ song song.",
        ),
        reason_hints_vi={
            "DRAW_PATH_DIVERGENCE_EXCEEDED": "độ phân kỳ trụ vượt giới hạn lắp chung",
            "PAIRWISE_MUA_DIVERGENCE_EXCEEDED": "góc lệch giữa hai trụ MUA vượt ngưỡng",
            "MUA_PLATFORM_COLLISION_OR_CROWDING": "hai bệ MUA quá sát hoặc giao nhau",
            "DRIVER_ACCESS_CONFLICT": "lối đưa đầu vặn bị cản bởi răng hoặc máng đối diện",
        },
    ),
    QcEngineGuide(
        engine_key="occlusal_clearance_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Khoảng phục hình và khớp cắn tĩnh",
        summary_vi="Kiểm tra khoảng trống liên hàm từ bệ implant tới hàm đối diện và phát hiện điểm chạm sớm tĩnh trên dấu cắn (không thay thế khớp cắn động).",
        bsr_context_vi="BSR (CutCrownIntersection) và IVN",
        checklist_vi=(
            "Kiểm tra khoảng hở liên hàm đủ chỗ cho mão, Ti-base và lớp sứ tại Bước 6.",
            "Đánh giá khớp cắn động và hướng dẫn trượt trực tiếp trên ghế.",
        ),
        reason_hints_vi={
            "RESTORATIVE_SPACE_INSUFFICIENT": "khoảng phục hình liên hàm quá thấp",
            "OPPOSING_CONTACT_INTERFERENCE": "phục hình dự kiến xuyên cắt hàm đối diện",
            "OPPOSING_PLANE_TILT_EXCEEDED": "mặt phẳng khớp cắn đối diện nghiêng quá mức",
        },
    ),
    QcEngineGuide(
        engine_key="occlusal_plane_symmetry_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Đối xứng và độ nghiêng mặt phẳng nhai",
        summary_vi="Đo độ nghiêng ngang (cant), độ dốc trước–sau (pitch), lệch đường giữa hàm và độ bất đối xứng hai bên trên phục hình dự kiến.",
        bsr_context_vi="Kiểm định thẩm mỹ khớp cắn IVN",
        checklist_vi=(
            "Đối chiếu đường giữa răng cửa và mặt phẳng nhai với mốc giải phẫu mặt tại Bước 6.",
            "Xác minh đủ cặp mốc đối xứng trái–phải trước khi chốt thiết kế.",
        ),
        reason_hints_vi={
            "OCCLUSAL_CANT_EXCEEDED": "mặt phẳng nhai bị nghiêng ngang quá giới hạn",
            "OCCLUSAL_PITCH_EXCEEDED": "độ dốc trước–sau mặt phẳng nhai vượt ngưỡng",
            "DENTAL_MIDLINE_SHIFT_EXCEEDED": "đường giữa răng lệch nhiều so với mốc đối chiếu",
            "BILATERAL_ARCH_ASYMMETRY_EXCEEDED": "hai bên cung răng mất cân xứng đáng kể",
        },
    ),
    QcEngineGuide(
        engine_key="overdenture_locator_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Phục hình phủ Locator",
        summary_vi="Kiểm tra phân kỳ từng trụ và từng cặp trụ, khoảng cách liên trụ, độ cân xứng đường bản lề và chiều cao khoang chứa nắp kim loại.",
        bsr_context_vi="Kiểm định hàm phủ trên implant IVN",
        checklist_vi=(
            "Giữ độ song song các trụ Locator tốt để tránh mòn chụp giữ sớm tại Bước 6.",
            "Kiểm tra đủ không gian đứng cho cả nắp giữ và nền hàm nhựa.",
        ),
        reason_hints_vi={
            "INDIVIDUAL_DIVERGENCE_EXCEEDED": "độ nghiêng một trụ vượt khả năng chụp giữ",
            "PAIRWISE_DIVERGENCE_EXCEEDED": "góc phân kỳ giữa hai trụ vượt giới hạn",
            "INSUFFICIENT_HOUSING_VERTICAL_SPACE": "không gian đứng không đủ chứa nắp chụp giữ",
            "HINGE_LINE_ASYMMETRY_EXCEEDED": "đường bản lề hàm phủ bị lệch hai bên",
        },
    ),
    QcEngineGuide(
        engine_key="papilla_platform_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Khoảng cách bệ trụ và nuôi gai nướu",
        summary_vi="Kiểm tra khoảng cách giữa hai implant hoặc implant tới răng tự nhiên, độ sâu bệ cổ và phần dịch chuyển bảo tồn gai nướu.",
        bsr_context_vi="BSR (CImplantValidator 3 mm) và kiểm định IVN",
        checklist_vi=(
            "Kiểm tra hướng ngoài–trong đã xác minh trên mốc giải phẫu tại Bước 6 và Bước 7.",
            "Đo lại khoảng cách cổ trụ tới răng tự nhiên kế cận trên lát cắt đứng.",
        ),
        reason_hints_vi={
            "INTER_IMPLANT_CRESTAL_SPACING_VIOLATION": "hai cổ trụ đặt quá gần nhau dễ tiêu gai nướu",
            "IMPLANT_TO_TOOTH_SPACING_VIOLATION": "cổ trụ quá sát chân răng tự nhiên kề cận",
            "PLATFORM_SINK_TOO_SHALLOW": "bệ implant đặt quá nông trên mào xương",
            "PLATFORM_SINK_TOO_DEEP": "bệ implant đặt quá sâu dưới mào xương",
        },
    ),
    QcEngineGuide(
        engine_key="passive_fit_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Độ khít thụ động đa trụ",
        summary_vi="Kiểm tra khả năng tìm hướng rút thụ động, góc phân kỳ từng cặp trụ và khoảng cách tối thiểu giữa các bệ trong phục hình gắn nối cứng.",
        bsr_context_vi="BSR (góc kiểm 15 độ) và rà soát thụ động IVN",
        checklist_vi=(
            "Xác nhận chế độ tối ưu góc MUA có thật sự cần thiết cho ca gần song song tại Bước 6.",
            "Kiểm chứng thủ công chỉ số xoay lục giác nếu chọn trụ nghiêng.",
        ),
        reason_hints_vi={
            "DRAW_PATH_DEVIATION_EXCEEDED": "góc lệch so với hướng rút chung vượt ngưỡng",
            "PAIRWISE_DIVERGENCE_EXCEEDED": "góc phân kỳ giữa hai trụ vượt giới hạn",
            "NO_VALID_MUA_CORRECTION": "không tìm được cấu hình góc MUA hợp lệ",
            "PLATFORM_SPACING_BELOW_MIN": "khoảng cách giữa hai bệ trụ quá nhỏ",
        },
    ),
    QcEngineGuide(
        engine_key="provisional_pickup_qc",
        domain="prosthetics",
        target_step=6,
        title_vi="Trụ chuyển đổi phục hình tạm All-on-X",
        summary_vi="Kiểm tra chiều cao lưu giữ, rãnh bám nhựa, bề dày nhựa bao quanh, va chạm hàm đối diện và góc thoát mặt ngoài của trụ pick-up.",
        bsr_context_vi="Rà soát phục hình tạm tức thì IVN",
        checklist_vi=(
            "Đảm bảo nhựa quanh trụ chuyển đổi đủ dày để tránh nứt khi gắn tạm tại Bước 6.",
            "Kiểm tra các trụ không chạm nhau và không cản khớp cắn đối diện.",
        ),
        reason_hints_vi={
            "CYLINDER_RETENTION_HEIGHT_TOO_SHORT": "chiều cao lưu giữ trụ chuyển đổi quá ngắn",
            "PROVISIONAL_ACRYLIC_WALL_TOO_THIN": "bề dày nhựa bao quanh trụ quá mỏng",
            "OPPOSING_OCCLUSAL_INTERFERENCE": "trụ chuyển đổi chạm sớm với hàm đối diện",
            "INTER_CYLINDER_COLLISION_OR_CROWDING": "hai trụ chuyển đổi quá sát hoặc chạm nhau",
        },
    ),
    # --- export_governance (1) ---
    QcEngineGuide(
        engine_key="guide_export_package_qc",
        domain="export_governance",
        target_step=9,
        title_vi="Gói xuất STL, BOM sleeve và chữ dập nổi",
        summary_vi="Kiểm tra độ kín nước, mất chính xác khi lượng tử hóa float32, kích thước hộp bao, số lượng sleeve trong BOM và cỡ chữ dập nổi trước khi xuất in.",
        bsr_context_vi="BSR (ExportData/Emboss) và cổng CS-2 IVN",
        checklist_vi=(
            "Rà lại danh mục ống sleeve và độ kín nước của lưới xuất tại Bước 9.",
            "Chỉ bác sĩ thật mới được xác nhận cuối qua khóa quản trị CS-2.",
        ),
        reason_hints_vi={
            "STL_FLOAT32_QUANTIZATION_DEGRADATION": "mất độ chính xác bề mặt khi xuất số thực dấu phẩy động đơn",
            "INSUFFICIENT_BOM_SLEEVES": "số lượng ống sleeve trong danh mục BOM chưa khớp",
            "SLEEVE_BORE_MISSING_OR_OBSTRUCTED": "lỗ gắn sleeve trên mô hình xuất bị thiếu hoặc bít",
            "EMBOSS_CHARACTER_TOO_SMALL": "cỡ chữ dập nổi trên máng nhỏ hơn mức đọc rõ",
            "BOUNDING_BOX_EXCEEDED": "kích thước gói xuất vượt giới hạn máy in",
        },
    ),
)

QC_ENGINE_GUIDE_BY_KEY: Mapping[str, QcEngineGuide] = MappingProxyType(
    {g.engine_key: g for g in QC_ENGINE_CATALOG}
)


# ---------------------------------------------------------------------------
# Pure helpers: mnemonic escape, PythonQt property safety, zero-PHI/F06 scrub
# ---------------------------------------------------------------------------
def escape_qt_mnemonic(text: Any) -> str:
    """Escape unescaped ``'&'`` so Qt buttons/checkboxes/groupboxes never swallow mnemonics.

    Idempotent on already-escaped ``'&&'`` pairs.
    """
    if type(text) is not str:
        return ""
    if "&" not in text:
        return text

    def _repl(match: re.Match[str]) -> str:
        run = match.group(0)
        return run + "&" if (len(run) % 2 == 1) else run

    return re.sub(r"&+", _repl, text)


def _require_qt(qt_module: Any) -> Any:
    mod = qt if qt_module is None else qt_module
    if mod is None or not hasattr(mod, "QFrame"):
        raise RuntimeError("Qt is required to instantiate StudioClinicalCopilotPanel widgets.")
    return mod


def _has_forbidden_unicode(text: str, *, allow_newlines: bool = False) -> bool:
    return _cc_has_forbidden_unicode(text, allow_newlines=allow_newlines)


def _is_unsafe_display_text(text: str, *, allow_newlines: bool = False) -> bool:
    """Return True if *text* violates Unicode, path/PHI, F06, or approval-claim rules."""
    if _has_forbidden_unicode(text, allow_newlines=allow_newlines):
        return True
    nfkc_text = unicodedata.normalize("NFKC", text)
    if _EXTRA_DISPLAY_BLOCK_RE.search(text) is not None or _EXTRA_DISPLAY_BLOCK_RE.search(nfkc_text) is not None:
        return True
    # Preserve hyphens for date detection while catching underscore-joined PHI tokens (e.g. NGUYEN_VAN_A).
    underscore_norm = text.replace("_", " ")
    if _is_phi_violation(text) or _is_phi_violation(underscore_norm):
        return True
    # Space both '_' and '-' so tokens like READY_FOR_SURGERY, APPROVED_OK, CBCT_CALIBRATED, BONE_DENSITY_HIGH are caught.
    sep_norm = underscore_norm.replace("-", " ")
    folded_norm = _fold_ascii(sep_norm).lower()
    if (
        _is_f06_violation(text)
        or _is_f06_violation(sep_norm)
        or _EXTRA_F06_DISPLAY_RE.search(folded_norm) is not None
    ):
        return True
    if _has_approval_or_clearance_claim(text) or _has_approval_or_clearance_claim(sep_norm):
        return True
    return False


def _scrub_display_text(
    raw: Any,
    *,
    max_len: int = _MAX_EVIDENCE_LEN,
    allow_newlines: bool = False,
) -> str:
    """Fail-closed display sanitizer: zero PHI, zero paths, zero F06, zero approval claims."""
    if type(raw) is not str:
        return REDACTED_TOKEN
    text = raw.strip()
    if not text:
        return ""
    if _is_unsafe_display_text(text, allow_newlines=allow_newlines):
        return REDACTED_TOKEN
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


def _read_qt_text(widget: Any) -> str:
    """PythonQt-safe text reader supporting both ``text()`` method and ``text`` property."""
    if widget is None:
        return ""
    try:
        raw = getattr(widget, "text", None)
        if callable(raw):
            raw = raw()
    except (TypeError, RuntimeError, AttributeError):
        return ""
    return raw if type(raw) is str else (str(raw) if raw is not None else "")


def _read_combo_data(combo: Any, default: str = "ALL") -> str:
    """PythonQt-safe QComboBox data reader (handles property, method, and itemData fallback)."""
    if combo is None:
        return default
    try:
        raw = getattr(combo, "currentData", None)
        if callable(raw):
            raw = raw()
    except (TypeError, RuntimeError, AttributeError):
        raw = None
    if raw is None or raw == "":
        try:
            idx_attr = getattr(combo, "currentIndex", None)
            idx = idx_attr() if callable(idx_attr) else idx_attr
            item_fn = getattr(combo, "itemData", None)
            if type(idx) is int and idx >= 0 and callable(item_fn):
                raw = item_fn(idx)
        except (TypeError, IndexError, RuntimeError, AttributeError):
            raw = None
    if raw is None or raw == "":
        return default
    return str(raw)


def _set_combo_by_data(combo: Any, target_data: str) -> None:
    if combo is None or not hasattr(combo, "itemData") or not hasattr(combo, "setCurrentIndex"):
        return
    count_attr = getattr(combo, "count", 0)
    try:
        total = int(count_attr() if callable(count_attr) else count_attr)
    except (TypeError, ValueError, RuntimeError):
        return
    for idx in range(total):
        try:
            if str(combo.itemData(idx)) == str(target_data):
                combo.setCurrentIndex(idx)
                return
        except (TypeError, IndexError, RuntimeError):
            return


def _safe_set_min_width(widget: Any, min_px: int = 0) -> None:
    fn = getattr(widget, "setMinimumWidth", None)
    if callable(fn):
        try:
            fn(int(min_px))
        except (RuntimeError, TypeError, AttributeError):
            _LOGGER.debug("Ignoring setMinimumWidth on stub widget")


def _safe_set_word_wrap(widget: Any, enabled: bool = True) -> None:
    fn = getattr(widget, "setWordWrap", None)
    if callable(fn):
        try:
            fn(bool(enabled))
        except (RuntimeError, TypeError, AttributeError):
            _LOGGER.debug("Ignoring setWordWrap on stub widget")


def _safe_disable_hscroll(scroll_area: Any, qt_module: Any) -> None:
    fn = getattr(scroll_area, "setHorizontalScrollBarPolicy", None)
    if not callable(fn):
        return
    qt_ns = getattr(qt_module, "Qt", None)
    policy = getattr(qt_ns, "ScrollBarAlwaysOff", None) if qt_ns is not None else None
    if policy is None:
        return
    try:
        fn(policy)
    except (RuntimeError, TypeError, AttributeError):
        _LOGGER.debug("Ignoring setHorizontalScrollBarPolicy on stub scroll area")


def _safe_configure_combo_374px(combo: Any, qt_module: Any) -> None:
    _safe_set_min_width(combo, 0)
    combo_cls = getattr(qt_module, "QComboBox", None)
    policy = getattr(combo_cls, "AdjustToMinimumContentsLengthWithIcon", None) if combo_cls is not None else None
    adj_fn = getattr(combo, "setSizeAdjustPolicy", None)
    if policy is not None and callable(adj_fn):
        try:
            adj_fn(policy)
        except (RuntimeError, TypeError, AttributeError):
            _LOGGER.debug("Ignoring setSizeAdjustPolicy on stub combo")
    min_len_fn = getattr(combo, "setMinimumContentsLength", None)
    if callable(min_len_fn):
        try:
            min_len_fn(8)
        except (RuntimeError, TypeError, AttributeError):
            _LOGGER.debug("Ignoring setMinimumContentsLength on stub combo")


def _safe_set_btn_text(btn: Any, raw_text: str) -> None:
    fn = getattr(btn, "setText", None)
    if callable(fn):
        try:
            fn(escape_qt_mnemonic(raw_text))
        except (RuntimeError, TypeError, AttributeError):
            _LOGGER.debug("Ignoring setText on stub/destroyed button")


def _safe_set_enabled(widget: Any, enabled: bool) -> None:
    fn = getattr(widget, "setEnabled", None)
    if callable(fn):
        try:
            fn(bool(enabled))
        except (RuntimeError, TypeError, AttributeError):
            _LOGGER.debug("Ignoring setEnabled on stub widget")


def _safe_set_tooltip(widget: Any, raw_text: str) -> None:
    fn = getattr(widget, "setToolTip", None)
    if callable(fn):
        safe = _scrub_display_text(raw_text, max_len=260, allow_newlines=False)
        try:
            fn(safe)
        except (RuntimeError, TypeError, AttributeError):
            _LOGGER.debug("Ignoring setToolTip on stub widget")


def _disconnect_connections(conns: List[Tuple[Any, Any]]) -> None:
    for sig, slot in reversed(conns):
        disc = getattr(sig, "disconnect", None)
        if callable(disc):
            try:
                disc(slot)
            except (RuntimeError, TypeError, AttributeError, ValueError):
                _LOGGER.debug("Ignoring signal disconnect error during teardown")
    conns.clear()


def _clear_layout_widgets(layout: Any, widgets: List[Any]) -> None:
    if hasattr(layout, "takeAt"):
        while True:
            item = layout.takeAt(0)
            if item is None:
                break
            w = item.widget() if hasattr(item, "widget") else None
            if w is not None:
                if hasattr(w, "setParent"):
                    w.setParent(None)
                if hasattr(w, "deleteLater"):
                    w.deleteLater()
    elif hasattr(layout, "items") and isinstance(layout.items, list):
        layout.items.clear()
    widgets.clear()


def _normalize_engine_status(raw: Any) -> Optional[str]:
    if type(raw) is not str:
        return None
    up = raw.strip().upper()
    if up in ALLOWED_STATUSES:
        return up
    if up in _BLOCK_STATUS_ALIASES:
        return "BLOCKED"
    if up in _FAIL_STATUS_ALIASES:
        return "FAIL"
    if up in _PASS_STATUS_ALIASES:
        return "PASS"
    return None


def _escalate_status(current: str, candidate: Optional[str]) -> str:
    if candidate is None or candidate not in ALLOWED_STATUSES:
        return current
    if current not in ALLOWED_STATUSES:
        return candidate
    return candidate if _STATUS_RANK[candidate] < _STATUS_RANK[current] else current


_ALLOWLISTED_ENGINE_ATTRS: Tuple[str, ...] = (
    "status",
    "overall_status",
    "safety_status",
    "passed",
    "failure_reasons",
    "reason_codes",
    "reason_code",
    "validator_bitmask",
    "is_cbct_device",
    "intensity_unit",
    "f06_calibrated_hu",
    "allows_misch_hu_classification",
    "requires_cbct_gv_disclaimer",
    "phantom_calibrated",
    "rescale_type",
    "modality",
    "summary_vi",
) + tuple(k for k, _, _ in _SAFE_NUMERIC_KEYS)


def _extract_raw_engine_mapping(raw_obj: Any) -> Tuple[Dict[str, Any], int]:
    """Extract a plain dict view from an engine result mapping or dataclass/object."""
    if raw_obj is None:
        return {}, 0
    if isinstance(raw_obj, Mapping):
        if type(raw_obj) not in (dict, MappingProxyType):
            return {}, 1
        try:
            return dict(raw_obj), 0
        except (TypeError, ValueError, RuntimeError):
            return {}, 1
    if isinstance(raw_obj, (str, bytes, bytearray, int, float, bool, list, tuple, set, frozenset)):
        return {}, 1
    extracted: Dict[str, Any] = {}
    redactions = 0
    for attr in _ALLOWLISTED_ENGINE_ATTRS:
        try:
            if hasattr(raw_obj, attr):
                val = getattr(raw_obj, attr)
                if not callable(val):
                    extracted[attr] = val
        except (AttributeError, TypeError, ValueError, RuntimeError):
            redactions += 1
    if not extracted and redactions == 0:
        return {}, 1
    return extracted, redactions


def _detect_raw_f06_flag(raw_map: Mapping[str, Any]) -> bool:
    """Pre-scrub F06 contradiction check so redacting 'HU' never hides a F06 violation."""
    raw_rc = raw_map.get("reason_code")
    raw_rc_list: List[Any] = []
    for lk in ("reason_codes", "failure_reasons"):
        seq = raw_map.get(lk)
        if isinstance(seq, (list, tuple)):
            raw_rc_list.extend(seq)
    if raw_rc == "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" or "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" in raw_rc_list:
        return True

    intensity_unit = raw_map.get("intensity_unit")
    is_cbct = raw_map.get("is_cbct_device")
    phantom_cal = raw_map.get("phantom_calibrated")
    allows_misch = raw_map.get("allows_misch_hu_classification")
    req_disc = raw_map.get("requires_cbct_gv_disclaimer")
    rescale_type = raw_map.get("rescale_type")
    modality = raw_map.get("modality")

    wants_hu = (
        intensity_unit == "HU_calibrated_CT"
        or raw_map.get("f06_calibrated_hu") is True
        or allows_misch is True
        or raw_rc == "DICOM_CALIBRATED_CT_HU"
        or "DICOM_CALIBRATED_CT_HU" in raw_rc_list
    )
    if is_cbct is True and rescale_type == "HU":
        return True
    if intensity_unit == "GV_uncalibrated" and (allows_misch is True or req_disc is False):
        return True
    if not wants_hu:
        return False
    cbct_or_uncal = (
        is_cbct is True
        or intensity_unit == "GV_uncalibrated"
        or (type(modality) is str and modality != "CT")
        or (phantom_cal is not True and type(rescale_type) is str and rescale_type != "HU")
        or req_disc is True
    )
    verified_ct = (
        modality == "CT"
        and is_cbct is False
        and (rescale_type == "HU" or phantom_cal is True)
    )
    return bool(cbct_or_uncal or not verified_ct)


def _safe_fmt_metric(label_vi: str, val: Any, unit: str) -> Optional[str]:
    if type(val) is bool or type(val) not in (int, float):
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    clean = 0.0 if fval == 0.0 else fval
    if type(val) is int or not unit or unit == "độ C":
        formatted = f"{clean:.0f}" if type(val) is int else f"{clean:.2f}"
    else:
        formatted = f"{clean:.2f}"
    return f"{label_vi}: {formatted}{(' ' + unit) if unit else ''}"


def _matches_engine_filter(
    item: QcEngineWarningItem,
    severity_filter: str,
    domain_filter: str,
    search_query_low: str,
) -> bool:
    if severity_filter == "ACTIONABLE" and item.status == "PASS":
        return False
    if severity_filter in ALLOWED_STATUSES and item.status != severity_filter:
        return False
    if domain_filter != "ALL" and item.domain != domain_filter:
        return False
    if search_query_low:
        haystack = " ".join(
            (
                item.engine_key,
                item.title_vi,
                item.summary_vi,
                item.domain,
                f"buoc {item.target_step}",
                f"bước {item.target_step}",
                " ".join(item.reason_codes),
                item.evidence_vi,
            )
        ).lower()
        if search_query_low not in haystack:
            return False
    return True


def _sanitize_search_query(raw_query: Any) -> Tuple[str, int]:
    if raw_query is None or raw_query == "":
        return "", 0
    if type(raw_query) is not str:
        return "", 1
    trimmed = raw_query.strip()
    if not trimmed:
        return "", 0
    if len(trimmed) > _MAX_SEARCH_LEN or _scrub_display_text(trimmed, max_len=_MAX_SEARCH_LEN) == REDACTED_TOKEN:
        return "", 1
    return trimmed, 0


# ---------------------------------------------------------------------------
# Pure-Python 37-QC presenter engine (runs headless without Qt or Slicer)
# ---------------------------------------------------------------------------
def evaluate_37_qc_engine_items(
    engine_results: Optional[Mapping[str, Any]] = None,
) -> Tuple[Tuple[QcEngineWarningItem, ...], Dict[str, int], int]:
    """Evaluate all 37 ``ivn/*qc*.py`` engines with strict zero-PHI/F06 fail-closed rules.

    Unprovided engines honestly default to ``UNKNOWN`` (never ``PASS``).
    Unknown keys are dropped silently and counted in ``redaction_count``.
    """
    redactions = 0
    known_inputs: Dict[str, Any] = {}
    if engine_results is not None:
        if not isinstance(engine_results, Mapping) or type(engine_results) not in (dict, MappingProxyType):
            redactions += 1
        else:
            for raw_k, raw_v in engine_results.items():
                if type(raw_k) is str and raw_k in QC_ENGINE_GUIDE_BY_KEY:
                    known_inputs[raw_k] = raw_v
                else:
                    redactions += 1

    raw_items: List[QcEngineWarningItem] = []
    for guide in QC_ENGINE_CATALOG:
        raw_obj = known_inputs.get(guide.engine_key)
        if raw_obj is None:
            raw_items.append(
                QcEngineWarningItem(
                    priority=1,
                    engine_key=guide.engine_key,
                    domain=guide.domain,
                    status="UNKNOWN",
                    target_step=guide.target_step,
                    title_vi=guide.title_vi,
                    summary_vi=guide.summary_vi,
                    bsr_context_vi=guide.bsr_context_vi,
                    reason_codes=("NOT_EVALUATED",),
                    evidence_vi="Chưa chạy kiểm định — giữ UNKNOWN (fail-closed, cần bác sĩ kiểm tra).",
                    checklist_vi=guide.checklist_vi,
                )
            )
            continue

        raw_map, extract_red = _extract_raw_engine_mapping(raw_obj)
        redactions += extract_red
        f06_contradiction = _detect_raw_f06_flag(raw_map)
        bitmask_codes: Tuple[str, ...] = ()
        raw_bm = raw_map.get("validator_bitmask")
        if raw_bm is not None:
            if type(raw_bm) is int and raw_bm >= 0:
                bitmask_codes = bsr_validator_flag_reason_codes(raw_bm)
            else:
                redactions += 1

        clean_map, map_red = sanitize_copilot_context_with_stats(raw_map)
        redactions += map_red

        status = "UNKNOWN"
        explicit_status: Optional[str] = None
        saw_status = False
        for s_key in ("status", "overall_status", "safety_status"):
            cand = _normalize_engine_status(clean_map.get(s_key))
            if cand is not None:
                status = cand if not saw_status else _escalate_status(status, cand)
                explicit_status = status
                saw_status = True
        passed_flag = clean_map.get("passed")

        reason_codes: List[str] = []
        reason_hints: List[str] = []
        has_non_unknown_failure_entry = False
        has_unknown_reason_entry = False
        for list_key in ("failure_reasons", "reason_codes"):
            raw_list = clean_map.get(list_key)
            if isinstance(raw_list, (list, tuple)):
                for item in raw_list[:_MAX_REASON_LIST]:
                    if item == REDACTED_TOKEN:
                        continue
                    if type(item) is str and item == "F06_UNCALIBRATED_HU_CLAIM_BLOCKED":
                        if item not in reason_codes:
                            reason_codes.append(item)
                        f06_contradiction = True
                        continue
                    if type(item) is str and _REASON_CODE_TOKEN_RE.match(item):
                        if item in _UNKNOWN_REASON_CODES:
                            has_unknown_reason_entry = True
                        if _scrub_display_text(item, max_len=80, allow_newlines=False) != REDACTED_TOKEN:
                            if item not in reason_codes:
                                reason_codes.append(item)
                            if list_key == "failure_reasons" and item not in _UNKNOWN_REASON_CODES and item not in _PASS_REASON_CODES:
                                has_non_unknown_failure_entry = True
                        else:
                            redactions += 1
                    else:
                        redactions += 1
        single_rc = clean_map.get("reason_code")
        if single_rc is not None and single_rc != REDACTED_TOKEN:
            if type(single_rc) is str and single_rc == "F06_UNCALIBRATED_HU_CLAIM_BLOCKED":
                if single_rc not in reason_codes:
                    reason_codes.append(single_rc)
                f06_contradiction = True
            elif type(single_rc) is str and _REASON_CODE_TOKEN_RE.match(single_rc):
                if single_rc in _UNKNOWN_REASON_CODES:
                    has_unknown_reason_entry = True
                if _scrub_display_text(single_rc, max_len=80, allow_newlines=False) != REDACTED_TOKEN:
                    if single_rc not in reason_codes:
                        reason_codes.append(single_rc)
                else:
                    redactions += 1
            else:
                redactions += 1

        for bm_code in bitmask_codes:
            if bm_code not in reason_codes:
                reason_codes.append(bm_code)
            status = _escalate_status(status, "FAIL")

        if f06_contradiction:
            status = _escalate_status(status, "BLOCKED")
            if "F06_UNCALIBRATED_HU_CLAIM_BLOCKED" not in reason_codes:
                reason_codes.insert(0, "F06_UNCALIBRATED_HU_CLAIM_BLOCKED")

        has_block_code = any(rc in _BLOCK_REASON_CODES for rc in reason_codes)
        has_fail_code = has_non_unknown_failure_entry or any(
            (rc not in _UNKNOWN_REASON_CODES and rc not in _PASS_REASON_CODES and rc not in _BLOCK_REASON_CODES)
            and (
                rc in guide.reason_hints_vi
                or rc in _SAFE_REASON_TEXT_VI
                or rc.endswith(_FAIL_REASON_SUFFIXES)
            )
            for rc in reason_codes
        )

        if has_block_code:
            status = _escalate_status(status, "BLOCKED")
        elif has_fail_code:
            status = _escalate_status(status, "FAIL")
        elif has_unknown_reason_entry and status == "PASS":
            status = _escalate_status(status, "UNKNOWN")

        if type(passed_flag) is bool:
            if not passed_flag:
                # Preserve honest UNKNOWN from real QC engines (e.g. uncertified/unassessed geometry)
                # when no failure/block reason is present; escalate PASS or missing status to FAIL.
                if explicit_status == "UNKNOWN" and not has_fail_code and not has_block_code and not bitmask_codes and not f06_contradiction:
                    status = _escalate_status(status, "UNKNOWN")
                else:
                    status = _escalate_status(status, "FAIL")
                saw_status = True
            elif not saw_status and not has_block_code and not has_fail_code and not has_unknown_reason_entry:
                status = "PASS"
                saw_status = True

        if status in ("FAIL", "BLOCKED"):
            reason_codes = [rc for rc in reason_codes if rc != "READY_VERIFIED"]

        for rc in reason_codes:
            hint = guide.reason_hints_vi.get(rc) or _SAFE_REASON_TEXT_VI.get(rc)
            if hint is not None:
                safe_hint = _scrub_display_text(hint, max_len=160, allow_newlines=False)
                if safe_hint and safe_hint != REDACTED_TOKEN and safe_hint not in reason_hints:
                    reason_hints.append(safe_hint)

        ev_parts: List[str] = []
        if reason_hints:
            ev_parts.append("Lý do: " + "; ".join(reason_hints))
        elif reason_codes:
            ev_parts.append("Mã ghi nhận: " + ", ".join(reason_codes))
        for m_key, m_label, m_unit in _SAFE_NUMERIC_KEYS:
            if m_key in clean_map:
                formatted = _safe_fmt_metric(m_label, clean_map[m_key], m_unit)
                if formatted is not None:
                    ev_parts.append(formatted)
        custom_sum = clean_map.get("summary_vi")
        if type(custom_sum) is str and custom_sum.strip() and custom_sum != REDACTED_TOKEN:
            scrubbed_sum = _scrub_display_text(custom_sum, max_len=180, allow_newlines=False)
            if scrubbed_sum == REDACTED_TOKEN:
                redactions += 1
            elif status != "PASS" and scrubbed_sum.upper() in _CONTRADICTORY_OK_SUMMARIES:
                redactions += 1
            elif scrubbed_sum:
                ev_parts.append(scrubbed_sum)
        if not ev_parts:
            ev_parts.append(f"Trạng thái: {_STATUS_COMPACT_VI[status]} (chưa có số đo chi tiết).")
        evidence_vi = _scrub_display_text(". ".join(ev_parts), max_len=_MAX_EVIDENCE_LEN, allow_newlines=False)
        if not evidence_vi or evidence_vi == REDACTED_TOKEN:
            evidence_vi = f"{REDACTED_TOKEN} — Đã ẩn nội dung không hợp lệ; giữ trạng thái {_STATUS_COMPACT_VI[status]}."
            redactions += 1

        raw_items.append(
            QcEngineWarningItem(
                priority=1,
                engine_key=guide.engine_key,
                domain=guide.domain,
                status=status,
                target_step=guide.target_step,
                title_vi=guide.title_vi,
                summary_vi=guide.summary_vi,
                bsr_context_vi=guide.bsr_context_vi,
                reason_codes=tuple(reason_codes),
                evidence_vi=evidence_vi,
                checklist_vi=guide.checklist_vi,
            )
        )

    domain_order = {dk: idx for idx, dk in enumerate(CANONICAL_DOMAIN_KEYS)}
    sorted_items = sorted(
        raw_items,
        key=lambda item: (_STATUS_RANK[item.status], domain_order[item.domain], item.engine_key),
    )
    prioritized: Tuple[QcEngineWarningItem, ...] = tuple(
        QcEngineWarningItem(
            priority=rank,
            engine_key=item.engine_key,
            domain=item.domain,
            status=item.status,
            target_step=item.target_step,
            title_vi=item.title_vi,
            summary_vi=item.summary_vi,
            bsr_context_vi=item.bsr_context_vi,
            reason_codes=item.reason_codes,
            evidence_vi=item.evidence_vi,
            checklist_vi=item.checklist_vi,
        )
        for rank, item in enumerate(sorted_items, start=1)
    )
    counts: Dict[str, int] = {"BLOCKED": 0, "FAIL": 0, "UNKNOWN": 0, "PASS": 0, "total": len(prioritized)}
    for item in prioritized:
        counts[item.status] += 1
    return prioritized, counts, redactions


def build_copilot_presenter_state(
    qc_state: Any = None,
    *,
    diagnostics: Optional[Mapping[str, Any]] = None,
    engine_results: Optional[Mapping[str, Any]] = None,
    llm_refiner: Optional[Callable[[Dict[str, Any]], str]] = None,
    severity_filter: str = "ALL",
    domain_filter: str = "ALL",
    search_query: str = "",
) -> CopilotPresenterState:
    """Build a pure-Python immutable view model for the 7-domain brief + all 37 QC engines."""
    eff_sev = severity_filter if severity_filter in _ALLOWED_SEVERITY_FILTERS else "ALL"
    eff_dom = domain_filter if domain_filter in _ALLOWED_DOMAIN_FILTERS else "ALL"
    clean_query, q_red = _sanitize_search_query(search_query)

    brief = explain_case_qc_state(
        qc_state,
        diagnostics=diagnostics,
        llm_refiner=llm_refiner,
    )
    engine_items, engine_counts, eng_red = evaluate_37_qc_engine_items(engine_results)
    q_low = clean_query.lower()
    filtered = tuple(
        item for item in engine_items if _matches_engine_filter(item, eff_sev, eff_dom, q_low)
    )
    return CopilotPresenterState(
        brief=brief,
        engine_items=engine_items,
        filtered_engine_items=filtered,
        engine_counts=MappingProxyType(engine_counts),
        active_severity_filter=eff_sev,
        active_domain_filter=eff_dom,
        active_search_query=clean_query,
        redaction_count=brief.redaction_count + eng_red + q_red,
    )


def format_engine_checklist_text_vi(state: CopilotPresenterState) -> str:
    """Format a PHI-free, F06-safe Vietnamese checklist covering the 7 domains + filtered 37 QC engines."""
    blocked_stub = f"{COPILOT_DISCLAIMER_VI}\n{REDACTED_TOKEN} — Không thể xuất checklist do phát hiện nội dung cần ẩn."
    base_text = format_brief_text_vi(state.brief)
    if base_text.startswith(f"{COPILOT_DISCLAIMER_VI}\n{REDACTED_TOKEN}"):
        return blocked_stub
    lines: List[str] = base_text.splitlines() + [
        "",
        GOVERNANCE_STAMP_VI,
        (
            f"Danh mục 37 engine QC (đang lọc: {len(state.filtered_engine_items)}/{state.engine_counts['total']} · "
            f"BLOCKED={state.engine_counts['BLOCKED']}, FAIL={state.engine_counts['FAIL']}, "
            f"UNKNOWN={state.engine_counts['UNKNOWN']}, PASS={state.engine_counts['PASS']}):"
        ),
    ]
    for item in state.filtered_engine_items:
        lines.append(
            f"{item.priority}. [{item.status} · {_STATUS_COMPACT_VI[item.status]}] "
            f"{item.title_vi} ({item.engine_key}) — Bước {item.target_step}"
        )
        lines.append(f"   Bằng chứng: {item.evidence_vi}")
        for chk in item.checklist_vi:
            lines.append(f"   - {chk}")
    if state.redaction_count > 0:
        lines.append(f"(Tổng số mục nghi ngờ PHI/F06 đã tự động ẩn: {state.redaction_count})")
    for line in lines:
        if _is_unsafe_display_text(line, allow_newlines=False):
            return blocked_stub
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Read-only Qt Panel Widget (374px-safe, PythonQt-safe, fake_qt-compatible)
# ---------------------------------------------------------------------------
class StudioClinicalCopilotPanel:
    """Strictly read-only Vietnamese Clinical QC Copilot panel for DIBIX Studio."""

    read_only: bool = True
    can_mutate_review_graph: bool = False
    approval_implied: bool = False
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"

    def __init__(
        self,
        *,
        brand: BrandConfig = DEFAULT_BRAND,
        on_jump_step: Optional[Callable[[int], None]] = None,
        on_refresh_requested: Optional[Callable[[], Any]] = None,
        on_copy_text: Optional[Callable[[str], None]] = None,
        qt_module: Any = None,
    ) -> None:
        q = _require_qt(qt_module)
        self._qt = q
        self.brand = brand
        self._on_jump_step = on_jump_step
        self._on_refresh_requested = on_refresh_requested
        self._on_copy_text = on_copy_text
        self._disposed = False
        self._syncing_filters = False
        self._show_engine_catalog = True
        self._last_brief: Optional[ClinicalCopilotBrief] = None
        self._last_engine_cache: Optional[Tuple[Tuple[QcEngineWarningItem, ...], Dict[str, int], int]] = None
        self._last_state: Optional[CopilotPresenterState] = None
        self._last_copied_text: str = ""
        self._signal_connections: List[Tuple[Any, Any]] = []
        self._dynamic_signal_connections: List[Tuple[Any, Any]] = []
        self._finding_widgets: List[Any] = []
        self.finding_rows: List[Dict[str, Any]] = []
        self.engine_rows: List[Dict[str, Any]] = []

        self.widget = q.QFrame()
        self.widget.setObjectName("DibixClinicalCopilotPanel")
        _safe_set_min_width(self.widget, 0)
        root_layout = q.QVBoxLayout(self.widget)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(6)

        # 1. Persistent Vietnamese advisory disclaimer banner (exact COPILOT_DISCLAIMER_VI)
        self.disclaimer_banner = q.QLabel(COPILOT_DISCLAIMER_VI)
        self.disclaimer_banner.setObjectName("dibixCopilotDisclaimerBanner")
        _safe_set_word_wrap(self.disclaimer_banner, True)
        _safe_set_min_width(self.disclaimer_banner, 0)
        self.disclaimer_banner.setStyleSheet(_BANNER_QSS)
        root_layout.addWidget(self.disclaimer_banner)

        # 2. Explicit AI governance stamp (ESTIMATED / DRAFT_AI)
        self.governance_stamp_label = q.QLabel(GOVERNANCE_STAMP_VI)
        self.governance_stamp_label.setObjectName("dibixCopilotGovernanceStamp")
        _safe_set_word_wrap(self.governance_stamp_label, True)
        _safe_set_min_width(self.governance_stamp_label, 0)
        self.governance_stamp_label.setStyleSheet(_GOVERNANCE_QSS)
        root_layout.addWidget(self.governance_stamp_label)

        # 3. Title + 374px-safe wrapped action rows (ZERO QFormLayout, escaped '&')
        safe_ai_name = _scrub_display_text(getattr(brand, "ai_module", "AI"), max_len=48)
        if not safe_ai_name or safe_ai_name == REDACTED_TOKEN:
            safe_ai_name = "AI"
        self.title_label = q.QLabel(f"{safe_ai_name} — Trợ lý bác sĩ giải thích 37 cảnh báo QC")
        self.title_label.setObjectName("dibixCopilotTitle")
        _safe_set_word_wrap(self.title_label, True)
        _safe_set_min_width(self.title_label, 0)
        root_layout.addWidget(self.title_label)

        action_row_1 = q.QHBoxLayout()
        action_row_1.setSpacing(6)
        self.refresh_btn = q.QPushButton(escape_qt_mnemonic("Cập nhật phân tích"))
        self.refresh_btn.setObjectName("dibixCopilotRefreshBtn")
        _safe_set_tooltip(self.refresh_btn, "Chạy lại phân tích giải thích QC (chỉ đọc, không tự duyệt).")
        self.refresh_btn.setStyleSheet(_ACTION_BTN_QSS)
        self._connect_signal(self.refresh_btn.clicked, lambda _checked=False: self.refresh())
        action_row_1.addWidget(self.refresh_btn)

        self.copy_btn = q.QPushButton(escape_qt_mnemonic("Sao chép (không PHI)"))
        self.copy_btn.setObjectName("dibixCopilotCopyBtn")
        _safe_set_tooltip(self.copy_btn, "Sao chép bản tóm tắt tiếng Việt đã ẩn PHI/F06 vào bộ nhớ tạm.")
        self.copy_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(self.copy_btn.clicked, lambda _checked=False: self.copy_summary_to_clipboard())
        action_row_1.addWidget(self.copy_btn)
        root_layout.addLayout(action_row_1)

        action_row_2 = q.QHBoxLayout()
        action_row_2.setSpacing(6)
        self.copy_checklist_btn = q.QPushButton(escape_qt_mnemonic("Sao chép 37 mục QC"))
        self.copy_checklist_btn.setObjectName("dibixCopilotCopyChecklistBtn")
        _safe_set_tooltip(self.copy_checklist_btn, "Sao chép checklist các engine QC đang hiển thị (không PHI/F06).")
        self.copy_checklist_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(self.copy_checklist_btn.clicked, lambda _checked=False: self.copy_checklist_to_clipboard())
        action_row_2.addWidget(self.copy_checklist_btn)

        self.toggle_catalog_btn = q.QPushButton(escape_qt_mnemonic("Ẩn 37 mục QC"))
        self.toggle_catalog_btn.setObjectName("dibixCopilotToggleCatalogBtn")
        _safe_set_tooltip(self.toggle_catalog_btn, "Ẩn hoặc hiện danh sách giải thích chi tiết 37 engine QC.")
        self.toggle_catalog_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(self.toggle_catalog_btn.clicked, lambda _checked=False: self.toggle_engine_catalog())
        action_row_2.addWidget(self.toggle_catalog_btn)
        root_layout.addLayout(action_row_2)

        # 4. Triage summary card (vertical stack for 374px dock)
        self.summary_frame = q.QFrame()
        self.summary_frame.setObjectName("dibixCopilotSummaryCard")
        _safe_set_min_width(self.summary_frame, 0)
        self.summary_frame.setStyleSheet(_SUMMARY_FRAME_QSS)
        summary_layout = q.QVBoxLayout(self.summary_frame)
        summary_layout.setContentsMargins(8, 8, 8, 8)
        summary_layout.setSpacing(4)

        summary_top = q.QHBoxLayout()
        summary_top.setSpacing(6)
        self.overall_badge = q.QLabel(_STATUS_BADGE_VI["UNKNOWN"])
        self.overall_badge.setObjectName("dibixCopilotOverallBadge")
        _safe_set_word_wrap(self.overall_badge, True)
        _safe_set_min_width(self.overall_badge, 0)
        self.overall_badge.setStyleSheet(_STATUS_STYLE["UNKNOWN"])
        summary_top.addWidget(self.overall_badge)
        summary_top.addStretch(1)

        self.recommended_step_btn = q.QPushButton(escape_qt_mnemonic("Bước 1"))
        self.recommended_step_btn.setObjectName("dibixCopilotRecommendedStepBtn")
        _safe_set_tooltip(self.recommended_step_btn, "Mở bước ưu tiên hàng đầu để bác sĩ kiểm tra trực tiếp.")
        self.recommended_step_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(self.recommended_step_btn.clicked, lambda _checked=False: self._jump_recommended_step())
        summary_top.addWidget(self.recommended_step_btn)
        summary_layout.addLayout(summary_top)

        self.meta_label = q.QLabel("Chưa mở ca · Chưa xác định")
        self.meta_label.setObjectName("dibixCopilotMetaLabel")
        _safe_set_word_wrap(self.meta_label, True)
        _safe_set_min_width(self.meta_label, 0)
        summary_layout.addWidget(self.meta_label)

        self.engine_counts_label = q.QLabel("37 engine QC: ĐANG KHÓA 0 · KHÔNG ĐẠT 0 · THIẾU 37 · ĐẠT NHÁP 0")
        self.engine_counts_label.setObjectName("dibixCopilotEngineCounts")
        _safe_set_word_wrap(self.engine_counts_label, True)
        _safe_set_min_width(self.engine_counts_label, 0)
        self.engine_counts_label.setStyleSheet(_META_QSS)
        summary_layout.addWidget(self.engine_counts_label)

        self.summary_label = q.QLabel("")
        self.summary_label.setObjectName("dibixCopilotSummaryText")
        _safe_set_word_wrap(self.summary_label, True)
        _safe_set_min_width(self.summary_label, 0)
        summary_layout.addWidget(self.summary_label)

        self.status_chip_label = q.QLabel("Chế độ: Chỉ tư vấn (advisory_only) · Cần bác sĩ xác nhận")
        self.status_chip_label.setObjectName("dibixCopilotGovernanceChip")
        _safe_set_word_wrap(self.status_chip_label, True)
        _safe_set_min_width(self.status_chip_label, 0)
        summary_layout.addWidget(self.status_chip_label)

        self.copy_status_label = q.QLabel("")
        self.copy_status_label.setObjectName("dibixCopilotCopyStatus")
        _safe_set_word_wrap(self.copy_status_label, True)
        _safe_set_min_width(self.copy_status_label, 0)
        summary_layout.addWidget(self.copy_status_label)
        root_layout.addWidget(self.summary_frame)

        # 5. Compact stacked filter bar (ZERO QFormLayout, graceful fake_qt fallback)
        self.filter_frame = q.QFrame()
        self.filter_frame.setObjectName("dibixCopilotFilterCard")
        _safe_set_min_width(self.filter_frame, 0)
        self.filter_frame.setStyleSheet(_FILTER_FRAME_QSS)
        filter_layout = q.QVBoxLayout(self.filter_frame)
        filter_layout.setContentsMargins(8, 6, 8, 6)
        filter_layout.setSpacing(4)

        self.severity_combo: Any = None
        if hasattr(q, "QComboBox"):
            self.severity_combo = q.QComboBox()
            self.severity_combo.setObjectName("dibixCopilotSeverityCombo")
            _safe_configure_combo_374px(self.severity_combo, q)
            if hasattr(self.severity_combo, "addItem"):
                for key, label in _SEVERITY_FILTERS:
                    self.severity_combo.addItem(label, key)
            if hasattr(self.severity_combo, "currentIndexChanged"):
                self._connect_signal(
                    self.severity_combo.currentIndexChanged,
                    lambda *_a: self._on_filter_changed(),
                )
            filter_layout.addWidget(self.severity_combo)

        self.domain_combo: Any = None
        if hasattr(q, "QComboBox"):
            self.domain_combo = q.QComboBox()
            self.domain_combo.setObjectName("dibixCopilotDomainCombo")
            _safe_configure_combo_374px(self.domain_combo, q)
            if hasattr(self.domain_combo, "addItem"):
                self.domain_combo.addItem("Tất cả 7 phân hệ", "ALL")
                for dk in CANONICAL_DOMAIN_KEYS:
                    self.domain_combo.addItem(_DOMAIN_TITLES_VI[dk], dk)
            if hasattr(self.domain_combo, "currentIndexChanged"):
                self._connect_signal(
                    self.domain_combo.currentIndexChanged,
                    lambda *_a: self._on_filter_changed(),
                )
            filter_layout.addWidget(self.domain_combo)

        search_row = q.QHBoxLayout()
        search_row.setSpacing(6)
        self.search_edit: Any = None
        if hasattr(q, "QLineEdit"):
            self.search_edit = q.QLineEdit()
            self.search_edit.setObjectName("dibixCopilotSearchEdit")
            _safe_set_min_width(self.search_edit, 0)
            ph_fn = getattr(self.search_edit, "setPlaceholderText", None)
            if callable(ph_fn):
                ph_fn("Tìm engine, mã lỗi hoặc bước...")
            if hasattr(self.search_edit, "textChanged"):
                self._connect_signal(
                    self.search_edit.textChanged,
                    lambda *_a: self._on_filter_changed(),
                )
            search_row.addWidget(self.search_edit)

        self.reset_filter_btn = q.QPushButton(escape_qt_mnemonic("Đặt lại lọc"))
        self.reset_filter_btn.setObjectName("dibixCopilotResetFilterBtn")
        _safe_set_tooltip(self.reset_filter_btn, "Hiển thị lại toàn bộ 37 engine QC.")
        self.reset_filter_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(self.reset_filter_btn.clicked, lambda _checked=False: self.reset_filters())
        search_row.addWidget(self.reset_filter_btn)
        filter_layout.addLayout(search_row)

        self.filter_status_label = q.QLabel("Hiển thị 37/37 engine QC · 7 phân hệ")
        self.filter_status_label.setObjectName("dibixCopilotFilterStatus")
        _safe_set_word_wrap(self.filter_status_label, True)
        _safe_set_min_width(self.filter_status_label, 0)
        self.filter_status_label.setStyleSheet(_META_QSS)
        filter_layout.addWidget(self.filter_status_label)
        root_layout.addWidget(self.filter_frame)

        # 6. Scrollable prioritized container (vertical-only, 374px-safe)
        self.findings_container = q.QWidget()
        self.findings_container.setObjectName("dibixCopilotFindingsContainer")
        _safe_set_min_width(self.findings_container, 0)
        self.findings_layout = q.QVBoxLayout(self.findings_container)
        self.findings_layout.setContentsMargins(2, 2, 2, 2)
        self.findings_layout.setSpacing(6)

        if hasattr(q, "QScrollArea"):
            self.scroll_area = q.QScrollArea()
            self.scroll_area.setObjectName("dibixCopilotScrollArea")
            _safe_set_min_width(self.scroll_area, 0)
            _safe_disable_hscroll(self.scroll_area, q)
            if hasattr(self.scroll_area, "setWidgetResizable"):
                self.scroll_area.setWidgetResizable(True)
            if hasattr(self.scroll_area, "setWidget"):
                self.scroll_area.setWidget(self.findings_container)
            root_layout.addWidget(self.scroll_area)
        else:
            self.scroll_area = None
            root_layout.addWidget(self.findings_container)

        self.apply_brief(explain_case_qc_state(None))

    # ------------------------------------------------------------------
    # Properties & helpers
    # ------------------------------------------------------------------
    @property
    def last_brief(self) -> Optional[ClinicalCopilotBrief]:
        return self._last_brief

    @property
    def last_state(self) -> Optional[CopilotPresenterState]:
        return self._last_state

    @property
    def last_copied_text(self) -> str:
        return self._last_copied_text

    @property
    def is_disposed(self) -> bool:
        return self._disposed

    def _connect_signal(
        self,
        signal_obj: Any,
        slot: Callable[..., Any],
        *,
        dynamic: bool = False,
    ) -> None:
        if signal_obj is None or not hasattr(signal_obj, "connect"):
            return
        signal_obj.connect(slot)
        target = self._dynamic_signal_connections if dynamic else self._signal_connections
        target.append((signal_obj, slot))

    def _jump_recommended_step(self) -> Optional[int]:
        if self._disposed or self._last_brief is None:
            return None
        return self.jump_to_step(self._last_brief.recommended_step)

    # ------------------------------------------------------------------
    # Public read-only actions
    # ------------------------------------------------------------------
    def jump_to_step(self, step_id: int) -> Optional[int]:
        """Dispatch a read-only 1-click navigation request to workflow step ``1..9``."""
        if type(step_id) is not int or not (1 <= step_id <= 9):
            raise ValueError("step_id phải là số nguyên từ 1 đến 9.")
        if self._disposed:
            return None
        if self._on_jump_step is not None:
            self._on_jump_step(step_id)
        return step_id

    def refresh(self) -> Optional[ClinicalCopilotBrief]:
        """Invoke ``on_refresh_requested`` and update display without mutating case state."""
        if self._disposed:
            return None
        if self._on_refresh_requested is None:
            return self._last_brief
        result = self._on_refresh_requested()
        if isinstance(result, CopilotPresenterState):
            self.apply_presenter_state(result)
            return result.brief
        if isinstance(result, ClinicalCopilotBrief):
            self.apply_brief(result)
            return result
        if result is not None:
            return self.sync_from_dashboard(result)
        return self._last_brief

    def set_filter(
        self,
        *,
        severity: Optional[str] = None,
        domain: Optional[str] = None,
        search_query: Optional[str] = None,
    ) -> Optional[CopilotPresenterState]:
        """Programmatically update severity/domain/search filters and re-render cleanly."""
        if self._disposed:
            return None
        cur_sev = self._last_state.active_severity_filter if self._last_state is not None else "ALL"
        cur_dom = self._last_state.active_domain_filter if self._last_state is not None else "ALL"
        cur_q = self._last_state.active_search_query if self._last_state is not None else ""
        eff_sev = cur_sev if severity is None else (severity if severity in _ALLOWED_SEVERITY_FILTERS else "ALL")
        eff_dom = cur_dom if domain is None else (domain if domain in _ALLOWED_DOMAIN_FILTERS else "ALL")
        eff_q = cur_q if search_query is None else search_query

        self._syncing_filters = True
        try:
            _set_combo_by_data(self.severity_combo, eff_sev)
            _set_combo_by_data(self.domain_combo, eff_dom)
            if self.search_edit is not None and hasattr(self.search_edit, "setText") and search_query is not None:
                clean_q, _ = _sanitize_search_query(eff_q)
                self.search_edit.setText(clean_q)
        finally:
            self._syncing_filters = False

        return self._rebuild_filtered_state(severity=eff_sev, domain=eff_dom, search_query=eff_q)

    def reset_filters(self) -> Optional[CopilotPresenterState]:
        """Clear severity, domain, and search filters back to showing all 37 QC engines."""
        return self.set_filter(severity="ALL", domain="ALL", search_query="")

    def toggle_engine_catalog(self, visible: Optional[bool] = None) -> bool:
        """Show or hide the detailed 37 QC engine explanation section."""
        if self._disposed:
            return False
        self._show_engine_catalog = (not self._show_engine_catalog) if visible is None else bool(visible)
        _safe_set_btn_text(
            self.toggle_catalog_btn,
            "Ẩn 37 mục QC" if self._show_engine_catalog else "Hiện 37 mục QC",
        )
        if self._last_state is not None:
            self._render_cards(self._last_state)
        return self._show_engine_catalog

    def _clear_search_edit_if_redacted(self, raw_query: str) -> None:
        if not raw_query or self.search_edit is None or not hasattr(self.search_edit, "setText"):
            return
        self._syncing_filters = True
        try:
            self.search_edit.setText("")
        except (RuntimeError, TypeError, AttributeError):
            _LOGGER.debug("Ignoring search_edit clear error on stub/destroyed widget")
        finally:
            self._syncing_filters = False

    def _on_filter_changed(self) -> None:
        if self._disposed or self._syncing_filters:
            return
        sev = _read_combo_data(self.severity_combo, "ALL") if self.severity_combo is not None else "ALL"
        dom = _read_combo_data(self.domain_combo, "ALL") if self.domain_combo is not None else "ALL"
        raw_q = _read_qt_text(self.search_edit) if self.search_edit is not None else ""
        _, q_red = _sanitize_search_query(raw_q)
        if q_red > 0:
            self._clear_search_edit_if_redacted(raw_q)
        self._rebuild_filtered_state(severity=sev, domain=dom, search_query=raw_q)

    def _rebuild_filtered_state(
        self,
        *,
        severity: str,
        domain: str,
        search_query: str,
    ) -> Optional[CopilotPresenterState]:
        if self._last_brief is None:
            return None
        eff_sev = severity if severity in _ALLOWED_SEVERITY_FILTERS else "ALL"
        eff_dom = domain if domain in _ALLOWED_DOMAIN_FILTERS else "ALL"
        clean_q, q_red = _sanitize_search_query(search_query)
        if self._last_engine_cache is not None:
            engine_items, counts, eng_red = self._last_engine_cache
        else:
            engine_items, counts, eng_red = evaluate_37_qc_engine_items(None)
        q_low = clean_q.lower()
        filtered = tuple(
            item for item in engine_items if _matches_engine_filter(item, eff_sev, eff_dom, q_low)
        )
        state = CopilotPresenterState(
            brief=self._last_brief,
            engine_items=engine_items,
            filtered_engine_items=filtered,
            engine_counts=counts,
            active_severity_filter=eff_sev,
            active_domain_filter=eff_dom,
            active_search_query=clean_q,
            redaction_count=self._last_brief.redaction_count + eng_red + q_red,
        )
        self.apply_presenter_state(state, preserve_engine_cache=True)
        return state

    def sync_from_dashboard(
        self,
        qc_state: Any,
        *,
        diagnostics: Optional[Mapping[str, Any]] = None,
        engine_results: Optional[Mapping[str, Any]] = None,
        llm_refiner: Optional[Callable[[Dict[str, Any]], str]] = None,
    ) -> Optional[ClinicalCopilotBrief]:
        """Analyze a live ``CaseQcDashboardState`` + optional 37-QC results and render cleanly."""
        if self._disposed:
            return None
        cur_sev = _read_combo_data(self.severity_combo, "ALL") if self.severity_combo is not None else (
            self._last_state.active_severity_filter if self._last_state is not None else "ALL"
        )
        cur_dom = _read_combo_data(self.domain_combo, "ALL") if self.domain_combo is not None else (
            self._last_state.active_domain_filter if self._last_state is not None else "ALL"
        )
        cur_q = _read_qt_text(self.search_edit) if self.search_edit is not None else (
            self._last_state.active_search_query if self._last_state is not None else ""
        )
        # Cache ONLY already-sanitized immutable items (zero raw PHI retained in memory).
        state = build_copilot_presenter_state(
            qc_state,
            diagnostics=diagnostics,
            engine_results=engine_results,
            llm_refiner=llm_refiner,
            severity_filter=cur_sev,
            domain_filter=cur_dom,
            search_query=cur_q,
        )
        _, q_red = _sanitize_search_query(cur_q)
        if q_red > 0:
            self._clear_search_edit_if_redacted(cur_q)
        eng_red = max(0, state.redaction_count - state.brief.redaction_count - q_red)
        self._last_engine_cache = (state.engine_items, dict(state.engine_counts), eng_red)
        self.apply_presenter_state(state, preserve_engine_cache=True)
        return state.brief

    def apply_brief(self, brief: ClinicalCopilotBrief) -> None:
        """Render a validated ``ClinicalCopilotBrief`` and reset 37-QC cache to honest UNKNOWN."""
        if self._disposed:
            return
        if type(brief) is not ClinicalCopilotBrief:
            raise TypeError("brief bắt buộc là thực thể ClinicalCopilotBrief.")
        # Reset engine cache when receiving a fresh standalone brief so stale warnings never leak.
        self._last_engine_cache = None
        engine_items, counts, _ = evaluate_37_qc_engine_items(None)
        cur_sev = self._last_state.active_severity_filter if self._last_state is not None else "ALL"
        cur_dom = self._last_state.active_domain_filter if self._last_state is not None else "ALL"
        cur_q = self._last_state.active_search_query if self._last_state is not None else ""
        q_low = cur_q.lower()
        filtered = tuple(
            item for item in engine_items if _matches_engine_filter(item, cur_sev, cur_dom, q_low)
        )
        state = CopilotPresenterState(
            brief=brief,
            engine_items=engine_items,
            filtered_engine_items=filtered,
            engine_counts=counts,
            active_severity_filter=cur_sev,
            active_domain_filter=cur_dom,
            active_search_query=cur_q,
            redaction_count=brief.redaction_count,
        )
        self.apply_presenter_state(state, preserve_engine_cache=True)

    def apply_presenter_state(
        self,
        state: CopilotPresenterState,
        *,
        preserve_engine_cache: bool = False,
    ) -> None:
        """Render a complete validated ``CopilotPresenterState`` across all widgets."""
        if self._disposed:
            return
        if type(state) is not CopilotPresenterState:
            raise TypeError("state bắt buộc là thực thể CopilotPresenterState.")
        if not preserve_engine_cache:
            _, q_red = _sanitize_search_query(state.active_search_query)
            eng_red = max(0, state.redaction_count - state.brief.redaction_count - q_red)
            self._last_engine_cache = (state.engine_items, dict(state.engine_counts), eng_red)
        brief = state.brief
        self._last_brief = brief
        self._last_state = state

        # Always preserve mandatory Vietnamese disclaimer & governance stamp verbatim
        self.disclaimer_banner.setText(COPILOT_DISCLAIMER_VI)
        self.governance_stamp_label.setText(GOVERNANCE_STAMP_VI)
        self.overall_badge.setText(_STATUS_BADGE_VI[brief.overall_status])
        self.overall_badge.setStyleSheet(_STATUS_STYLE[brief.overall_status])
        _safe_set_btn_text(self.recommended_step_btn, f"Bước {brief.recommended_step}")

        safe_case = _scrub_display_text(brief.case_label, max_len=100) or "Chưa mở ca"
        safe_pathway = _scrub_display_text(brief.pathway_label_vi, max_len=60) or "Chưa xác định"
        self.meta_label.setText(
            f"{safe_case} · {safe_pathway} · Ưu tiên Bước {brief.recommended_step}"
        )
        ec = state.engine_counts
        self.engine_counts_label.setText(
            f"37 engine QC: ĐANG KHÓA {ec['BLOCKED']} · KHÔNG ĐẠT {ec['FAIL']} · "
            f"THIẾU {ec['UNKNOWN']} · ĐẠT NHÁP {ec['PASS']}"
        )
        safe_summary = _scrub_display_text(brief.overall_summary_vi, max_len=800, allow_newlines=True)
        self.summary_label.setText(safe_summary if safe_summary else REDACTED_TOKEN)

        chip_parts = [
            f"Trạng thái duyệt: {brief.review_status}",
            "ESTIMATED · DRAFT_AI",
            "Cần bác sĩ xác nhận",
        ]
        if brief.llm_refiner_used:
            chip_parts.append("Diễn đạt hỗ trợ cục bộ (đã kiểm duyệt PHI/F06)")
        elif brief.llm_fallback_reason:
            chip_parts.append(f"Dự phòng tất định ({brief.llm_fallback_reason})")
        else:
            chip_parts.append("Phân tích tất định ngoại tuyến")
        if state.redaction_count > 0:
            chip_parts.append(f"Đã ẩn {state.redaction_count} mục nghi PHI/F06")
        self.status_chip_label.setText(" · ".join(chip_parts))

        filter_txt = f"Hiển thị {len(state.filtered_engine_items)}/{ec['total']} engine QC · 7 phân hệ"
        if state.active_search_query:
            filter_txt += " · đang lọc theo từ khóa"
        self.filter_status_label.setText(filter_txt)

        self._render_cards(state)

    def _render_cards(self, state: CopilotPresenterState) -> None:
        q = self._qt
        _disconnect_connections(self._dynamic_signal_connections)
        _clear_layout_widgets(self.findings_layout, self._finding_widgets)
        self.finding_rows = []
        self.engine_rows = []

        # Section A: 7-domain prioritized triage findings (backward-compatible)
        sec_a = q.QLabel("I. Tổng hợp ưu tiên 7 phân hệ QC")
        sec_a.setObjectName("dibixCopilotSection7Domains")
        _safe_set_word_wrap(sec_a, True)
        _safe_set_min_width(sec_a, 0)
        sec_a.setStyleSheet(_SECTION_HDR_QSS)
        self._finding_widgets.append(sec_a)
        self.findings_layout.addWidget(sec_a)

        for finding in state.brief.prioritized_findings:
            row_info = self._build_finding_card(finding)
            self.finding_rows.append(row_info)
            self._finding_widgets.append(row_info["frame"])
            self.findings_layout.addWidget(row_info["frame"])

        # Section B: Detailed 37 QC engine explanations & doctor-actionable checklists
        if self._show_engine_catalog:
            ec = state.engine_counts
            sec_b = q.QLabel(
                f"II. Giải thích chi tiết 37 engine QC ({len(state.filtered_engine_items)}/{ec['total']})"
            )
            sec_b.setObjectName("dibixCopilotSection37Engines")
            _safe_set_word_wrap(sec_b, True)
            _safe_set_min_width(sec_b, 0)
            sec_b.setStyleSheet(_SECTION_HDR_QSS)
            self._finding_widgets.append(sec_b)
            self.findings_layout.addWidget(sec_b)

            if not state.filtered_engine_items:
                empty_lbl = q.QLabel("Không có engine QC nào khớp bộ lọc hiện tại.")
                empty_lbl.setObjectName("dibixCopilotEnginesEmpty")
                _safe_set_word_wrap(empty_lbl, True)
                _safe_set_min_width(empty_lbl, 0)
                empty_lbl.setStyleSheet(_META_QSS)
                self._finding_widgets.append(empty_lbl)
                self.findings_layout.addWidget(empty_lbl)
            else:
                for item in state.filtered_engine_items:
                    eng_info = self._build_engine_card(item)
                    self.engine_rows.append(eng_info)
                    self._finding_widgets.append(eng_info["frame"])
                    self.findings_layout.addWidget(eng_info["frame"])

        self.findings_layout.addStretch(1)

    def _build_finding_card(self, finding: CopilotFinding) -> Dict[str, Any]:
        q = self._qt
        card_frame = q.QFrame()
        card_frame.setObjectName(f"dibixCopilotFinding_{finding.domain}")
        _safe_set_min_width(card_frame, 0)
        card_frame.setStyleSheet(_FINDING_FRAME_QSS)
        card_layout = q.QVBoxLayout(card_frame)
        card_layout.setContentsMargins(8, 6, 8, 6)
        card_layout.setSpacing(4)

        # Compact top row: badge + stretch + jump button (title wrapped below for 374px)
        top_row = q.QHBoxLayout()
        top_row.setSpacing(6)
        badge = q.QLabel(f"#{finding.priority} · {_STATUS_BADGE_VI[finding.status]}")
        badge.setObjectName(f"dibixCopilotBadge_{finding.domain}")
        _safe_set_word_wrap(badge, True)
        _safe_set_min_width(badge, 0)
        badge.setStyleSheet(_STATUS_STYLE[finding.status])
        top_row.addWidget(badge)
        top_row.addStretch(1)

        safe_title = _scrub_display_text(finding.title_vi, max_len=140, allow_newlines=False) or REDACTED_TOKEN
        jump_btn = q.QPushButton(escape_qt_mnemonic(f"Đi tới Bước {finding.target_step}"))
        jump_btn.setObjectName(f"dibixCopilotJump_{finding.domain}")
        _safe_set_tooltip(
            jump_btn,
            f"Mở Bước {finding.target_step} để bác sĩ kiểm tra trực tiếp phân hệ {safe_title}.",
        )
        jump_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(
            jump_btn.clicked,
            lambda _checked=False, step=finding.target_step: self.jump_to_step(step),
            dynamic=True,
        )
        top_row.addWidget(jump_btn)
        card_layout.addLayout(top_row)

        title = q.QLabel(safe_title)
        title.setObjectName(f"dibixCopilotTitle_{finding.domain}")
        _safe_set_word_wrap(title, True)
        _safe_set_min_width(title, 0)
        card_layout.addWidget(title)

        safe_evidence = _scrub_display_text(finding.numeric_evidence_vi, max_len=520, allow_newlines=False) or REDACTED_TOKEN
        evidence_label = q.QLabel(f"Bằng chứng số liệu: {safe_evidence}")
        evidence_label.setObjectName(f"dibixCopilotEvidence_{finding.domain}")
        _safe_set_word_wrap(evidence_label, True)
        _safe_set_min_width(evidence_label, 0)
        card_layout.addWidget(evidence_label)

        safe_why = _scrub_display_text(finding.why_it_matters_vi, max_len=520, allow_newlines=False) or REDACTED_TOKEN
        why_label = q.QLabel(f"Ý nghĩa lâm sàng/kỹ thuật: {safe_why}")
        why_label.setObjectName(f"dibixCopilotWhy_{finding.domain}")
        _safe_set_word_wrap(why_label, True)
        _safe_set_min_width(why_label, 0)
        card_layout.addWidget(why_label)

        safe_checks = [
            _scrub_display_text(chk, max_len=300, allow_newlines=False) or REDACTED_TOKEN
            for chk in finding.suggested_manual_checks_vi
        ]
        checks_text = "\n".join(f"• {chk}" for chk in safe_checks)
        checks_label = q.QLabel(f"Kiểm tra thủ công đề xuất:\n{checks_text}")
        checks_label.setObjectName(f"dibixCopilotChecks_{finding.domain}")
        _safe_set_word_wrap(checks_label, True)
        _safe_set_min_width(checks_label, 0)
        card_layout.addWidget(checks_label)

        return {
            "domain": finding.domain,
            "status": finding.status,
            "target_step": finding.target_step,
            "frame": card_frame,
            "badge": badge,
            "title_label": title,
            "evidence_label": evidence_label,
            "why_label": why_label,
            "checks_label": checks_label,
            "jump_btn": jump_btn,
        }

    def _build_engine_card(self, item: QcEngineWarningItem) -> Dict[str, Any]:
        q = self._qt
        card_frame = q.QFrame()
        card_frame.setObjectName(f"dibixCopilotEngine_{item.engine_key}")
        _safe_set_min_width(card_frame, 0)
        card_frame.setStyleSheet(_ENGINE_FRAME_QSS)
        card_layout = q.QVBoxLayout(card_frame)
        card_layout.setContentsMargins(8, 6, 8, 6)
        card_layout.setSpacing(3)

        top_row = q.QHBoxLayout()
        top_row.setSpacing(6)
        badge = q.QLabel(f"#{item.priority} · {_STATUS_COMPACT_VI[item.status]}")
        badge.setObjectName(f"dibixCopilotEngineBadge_{item.engine_key}")
        _safe_set_word_wrap(badge, True)
        _safe_set_min_width(badge, 0)
        badge.setStyleSheet(_STATUS_STYLE[item.status])
        top_row.addWidget(badge)
        top_row.addStretch(1)

        safe_eng_key = _scrub_display_text(item.engine_key, max_len=80, allow_newlines=False) or REDACTED_TOKEN
        safe_eng_title = _scrub_display_text(item.title_vi, max_len=140, allow_newlines=False) or REDACTED_TOKEN
        jump_btn = q.QPushButton(escape_qt_mnemonic(f"Đi tới Bước {item.target_step}"))
        jump_btn.setObjectName(f"dibixCopilotEngineJump_{item.engine_key}")
        _safe_set_tooltip(
            jump_btn,
            f"Mở Bước {item.target_step} để kiểm tra {safe_eng_title} ({safe_eng_key}).",
        )
        jump_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(
            jump_btn.clicked,
            lambda _checked=False, step=item.target_step: self.jump_to_step(step),
            dynamic=True,
        )
        top_row.addWidget(jump_btn)
        card_layout.addLayout(top_row)

        title = q.QLabel(f"{safe_eng_title} ({safe_eng_key})")
        title.setObjectName(f"dibixCopilotEngineTitle_{item.engine_key}")
        _safe_set_word_wrap(title, True)
        _safe_set_min_width(title, 0)
        card_layout.addWidget(title)

        safe_source = _scrub_display_text(item.bsr_context_vi, max_len=160, allow_newlines=False) or REDACTED_TOKEN
        source_lbl = q.QLabel(f"Nguồn: {safe_source} · {item.evidence_tier} / DRAFT_AI")
        source_lbl.setObjectName(f"dibixCopilotEngineSource_{item.engine_key}")
        _safe_set_word_wrap(source_lbl, True)
        _safe_set_min_width(source_lbl, 0)
        source_lbl.setStyleSheet(_META_QSS)
        card_layout.addWidget(source_lbl)

        safe_eng_sum = _scrub_display_text(item.summary_vi, max_len=400, allow_newlines=False) or REDACTED_TOKEN
        summary_lbl = q.QLabel(safe_eng_sum)
        summary_lbl.setObjectName(f"dibixCopilotEngineSummary_{item.engine_key}")
        _safe_set_word_wrap(summary_lbl, True)
        _safe_set_min_width(summary_lbl, 0)
        card_layout.addWidget(summary_lbl)

        safe_eng_ev = _scrub_display_text(item.evidence_vi, max_len=_MAX_EVIDENCE_LEN, allow_newlines=False) or REDACTED_TOKEN
        evidence_lbl = q.QLabel(f"Kết quả: {safe_eng_ev}")
        evidence_lbl.setObjectName(f"dibixCopilotEngineEvidence_{item.engine_key}")
        _safe_set_word_wrap(evidence_lbl, True)
        _safe_set_min_width(evidence_lbl, 0)
        card_layout.addWidget(evidence_lbl)

        safe_eng_checks = [
            _scrub_display_text(chk, max_len=260, allow_newlines=False) or REDACTED_TOKEN
            for chk in item.checklist_vi
        ]
        checks_text = "\n".join(f"• {chk}" for chk in safe_eng_checks)
        checks_lbl = q.QLabel(f"Checklist bác sĩ:\n{checks_text}")
        checks_lbl.setObjectName(f"dibixCopilotEngineChecks_{item.engine_key}")
        _safe_set_word_wrap(checks_lbl, True)
        _safe_set_min_width(checks_lbl, 0)
        card_layout.addWidget(checks_lbl)

        return {
            "engine_key": item.engine_key,
            "domain": item.domain,
            "status": item.status,
            "target_step": item.target_step,
            "frame": card_frame,
            "badge": badge,
            "title_label": title,
            "source_label": source_lbl,
            "summary_label": summary_lbl,
            "evidence_label": evidence_lbl,
            "checks_label": checks_lbl,
            "jump_btn": jump_btn,
        }

    def _deliver_clipboard_text(self, text: str) -> bool:
        copied_ok = False
        if self._on_copy_text is not None:
            try:
                self._on_copy_text(text)
                copied_ok = True
            except (RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.warning("Copilot copy callback failed: %s", type(exc).__name__)
        else:
            q_app_cls = getattr(self._qt, "QApplication", None)
            clipboard_fn = getattr(q_app_cls, "clipboard", None) if q_app_cls is not None else None
            if callable(clipboard_fn):
                try:
                    cb = clipboard_fn()
                    if cb is not None and hasattr(cb, "setText"):
                        cb.setText(text)
                        copied_ok = True
                except (AttributeError, RuntimeError, TypeError) as exc:
                    _LOGGER.warning("Copilot Qt clipboard write failed: %s", type(exc).__name__)
        return copied_ok

    def copy_summary_to_clipboard(self) -> str:
        """Build the PHI-free Vietnamese summary and push it to the clipboard (or callback)."""
        if self._disposed:
            return ""
        brief = self._last_brief if self._last_brief is not None else explain_case_qc_state(None)
        text = format_brief_text_vi(brief)
        self._last_copied_text = text
        copied_ok = self._deliver_clipboard_text(text)

        if text.startswith(f"{COPILOT_DISCLAIMER_VI}\n{REDACTED_TOKEN}"):
            self.copy_status_label.setText(
                "Không thể xuất tóm tắt do phát hiện nội dung cần ẩn (đã chặn an toàn)."
            )
        elif copied_ok:
            self.copy_status_label.setText("Đã sao chép tóm tắt (không PHI).")
        else:
            self.copy_status_label.setText("Đã tạo tóm tắt (không PHI) sẵn sàng sử dụng.")
        return text

    def copy_checklist_to_clipboard(self) -> str:
        """Build the PHI-free 37-QC Vietnamese checklist and push it to clipboard (or callback)."""
        if self._disposed:
            return ""
        state = (
            self._last_state
            if self._last_state is not None
            else build_copilot_presenter_state(None)
        )
        text = format_engine_checklist_text_vi(state)
        self._last_copied_text = text
        copied_ok = self._deliver_clipboard_text(text)

        if text.startswith(f"{COPILOT_DISCLAIMER_VI}\n{REDACTED_TOKEN}"):
            self.copy_status_label.setText(
                "Không thể xuất checklist do phát hiện nội dung cần ẩn (đã chặn an toàn)."
            )
        elif copied_ok:
            self.copy_status_label.setText("Đã sao chép checklist 37 QC (không PHI).")
        else:
            self.copy_status_label.setText("Đã tạo checklist 37 QC (không PHI) sẵn sàng sử dụng.")
        return text

    def dispose(self) -> None:
        """Disconnect signals and callbacks cleanly without mutating any session or graph."""
        if self._disposed:
            return
        self._disposed = True
        _disconnect_connections(self._dynamic_signal_connections)
        _disconnect_connections(self._signal_connections)
        self._on_jump_step = None
        self._on_refresh_requested = None
        self._on_copy_text = None
        self._last_brief = None
        self._last_engine_cache = None
        self._last_state = None
        self._last_copied_text = ""
        for w in (
            self.refresh_btn,
            self.copy_btn,
            self.copy_checklist_btn,
            self.toggle_catalog_btn,
            self.recommended_step_btn,
            self.reset_filter_btn,
            self.severity_combo,
            self.domain_combo,
            self.search_edit,
        ):
            _safe_set_enabled(w, False)
        for row in self.finding_rows + self.engine_rows:
            _safe_set_enabled(row.get("jump_btn"), False)


__all__ = [
    "CopilotPresenterState",
    "ENGINE_STATUS_LABELS_VI",
    "GOVERNANCE_STAMP_VI",
    "QC_ENGINE_CATALOG",
    "QC_ENGINE_GUIDE_BY_KEY",
    "QcEngineGuide",
    "QcEngineWarningItem",
    "SEVERITY_FILTER_OPTIONS",
    "StudioClinicalCopilotPanel",
    "build_copilot_presenter_state",
    "escape_qt_mnemonic",
    "evaluate_37_qc_engine_items",
    "format_engine_checklist_text_vi",
]
