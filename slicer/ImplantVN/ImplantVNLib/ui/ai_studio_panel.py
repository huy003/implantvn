"""S3-UX-2: DIBIX AI Implant Planning Studio Panel (Blue Sky Plan-style assistant UI).

Provides a cohesive, duck-typed Qt panel connecting five real Cluster F AI engines
inside DIBIX Studio under strict ``AI đề xuất – lõi toán học kiểm định – bác sĩ quyết định``
governance:

1. Auto-Registration Diagnostics Card (``ivn.reg_global_init``)
2. Edentulous Site, Virtual Extraction & Misch D1–D4 Bone Card (``ivn.ai_bone_site_analyzer``)
3. Virtual Wax-Up & Screw-Exit Card (``ivn.ai_virtual_waxup``)
4. AI Implant Top-3 / All-on-X MUA Proposal Selector (``ivn.ai_implant_proposer`` & ``ivn.ai_allonx_optimizer``)
5. Panoramic 1 mm Cross-Section Slider & IAN Offset Readout (``ivn.arch_cross_section``)

Clinical safety & governance guarantees:
- Every proposal is badged ``Đề xuất AI (Bản nháp — Cần bác sĩ xác nhận)`` with
  ``draft_ai=True``, ``clinician_approval_required=True``, and ``approval_implied=False``.
- Generating, inspecting, or switching between Top-3 proposals NEVER mutates
  ``ReviewGraph``, ``session_state``, or active clinical locks.
- Applying a proposal ONLY invokes the explicit caller-provided ``on_apply_proposal``
  callback after: (a) a feasible ``draft_ai`` proposal is selected, (b) the clinician
  explicitly checks the confirmation guard, and (c) neither ``preview_only`` nor
  ``patient_consultation`` read-only mode is active.
- When ``hu_calibrated=False``, bone classification strictly renders
  ``Chưa hiệu chuẩn HU CBCT`` with zero Misch D1–D4 or quantitative HU claims (F06).
- Zero PHI and zero local file paths are rendered, logged, copied, or exported.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import math
import re
from threading import Event
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from ivn.ai_allonx_optimizer import (
    AllOnXOptimizerError,
    AllOnXPlanProposal,
    AllOnXRequest,
    AllOnXResult,
    propose_allonx_plans,
)
from ivn.ai_bone_site_analyzer import (
    NON_CALIBRATED_MISCH_CLASS,
    BoneSiteProfile,
    EdentulousSite,
    VirtualExtractionResult,
    analyze_site_bone_profile,
    apply_virtual_extraction,
    detect_edentulous_sites,
)
from ivn.ai_implant_proposer import (
    AIImplantCandidate,
    AIImplantProposalReport,
    AIProposerError,
    propose_implant_placements,
)
from ivn.ai_virtual_waxup import (
    VirtualWaxupError,
    VirtualWaxupProposal,
    propose_virtual_waxup,
)
from ivn.arch_cross_section import (
    F06_INTENSITY_NOTE,
    ArchCrossSectionError,
    CrossSectionPlane,
    CrossSectionSet,
    ImplantCrossSectionProjection,
    PolylineCrossSectionProjection,
    fit_dental_arch_curve,
    generate_cross_section_planes,
    project_implant_to_cross_section,
    project_polylines_to_cross_sections,
)
from ivn.clinical_copilot import (
    REDACTED_TOKEN,
    _is_f06_violation,
    _is_phi_violation,
    sanitize_copilot_context,
)
from ivn.decision.model import ImplantPlan
from ivn.phi_f06_guard import _COLON_SLASH_MAP, _CONFUSABLE_MAP, _DASH_MAP
from ivn.reg_global_init import (
    STATUS_AMBIGUOUS_FAIL_CLOSED,
    STATUS_ESTIMATED,
    STATUS_FAILED,
    GlobalRegProposal,
    global_init_rigid_icp,
)
from ..branding import DEFAULT_BRAND, BrandConfig

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QWidget") and hasattr(qt, "QFrame")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

_LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical Vietnamese governance & clinical display constants
# ---------------------------------------------------------------------------
DRAFT_AI_BADGE_VI = "Đề xuất AI (Bản nháp — Cần bác sĩ xác nhận)"
AI_STUDIO_DISCLAIMER_VI = (
    f"{DRAFT_AI_BADGE_VI} · AI đề xuất – lõi toán học kiểm định – bác sĩ quyết định · "
    "Nguyên mẫu nghiên cứu (ESTIMATED), không thay thế phê duyệt lâm sàng."
)
CONSULTATION_LOCK_VI = (
    "CHẾ ĐỘ CHỈ ĐỌC (Tư vấn bệnh nhân / Xem trước): Đã khóa nút áp dụng đề xuất AI."
)
UNCALIBRATED_CBCT_LABEL_VI = "Chưa hiệu chuẩn HU CBCT"
INSUFFICIENT_BONE_SAMPLES_VI = "Không đủ mẫu xương xốp (chưa phân loại)"
DEFAULT_PROPOSAL_CONFIRM_TEXT_VI = (
    "Tôi là bác sĩ phụ trách — xác nhận đã kiểm tra đề xuất AI (Bản nháp) này"
)

_STATUS_BADGE_STYLE: Mapping[str, str] = MappingProxyType(
    {
        "OK": (
            "background-color:#064e3b; color:#d1fae5; border:1px solid #10b981; "
            "border-radius:4px; padding:2px 6px; font-weight:600;"
        ),
        "WARN": (
            "background-color:#713f12; color:#fef9c3; border:1px solid #eab308; "
            "border-radius:4px; padding:2px 6px; font-weight:600;"
        ),
        "ERROR": (
            "background-color:#7f1d1d; color:#ffffff; border:1px solid #ef4444; "
            "border-radius:4px; padding:2px 6px; font-weight:600;"
        ),
        "NEUTRAL": (
            "background-color:#263449; color:#cbd5e1; border:1px solid #475569; "
            "border-radius:4px; padding:2px 6px; font-weight:600;"
        ),
    }
)

_BANNER_QSS = (
    "background-color:#92400e; color:#ffffff; border:1px solid #f59e0b; "
    "border-radius:6px; padding:6px 10px; font-weight:600;"
)
_LOCK_BANNER_QSS = (
    "background-color:#7f1d1d; color:#fee2e2; border:1px solid #ef4444; "
    "border-radius:6px; padding:5px 10px; font-weight:600;"
)
_CARD_FRAME_QSS = (
    "background-color:#1e293b; color:#f1f5f9; border:1px solid #334155; "
    "border-radius:6px;"
)
_PROPOSAL_CARD_QSS = (
    "background-color:#162033; color:#f1f5f9; border:1px solid #334155; "
    "border-radius:6px;"
)
_PROPOSAL_CARD_SELECTED_QSS = (
    "background-color:#0f2942; color:#f1f5f9; border:2px solid #38bdf8; "
    "border-radius:6px;"
)
_PRIMARY_BTN_QSS = (
    "background-color:#0284c7; color:#ffffff; border:1px solid #38bdf8; "
    "border-radius:4px; padding:4px 10px; font-weight:600;"
)
_SECONDARY_BTN_QSS = (
    "background-color:#263449; color:#f1f5f9; border:1px solid #475569; "
    "border-radius:4px; padding:4px 10px;"
)
_APPLY_BTN_QSS = (
    "background-color:#047857; color:#ffffff; border:1px solid #10b981; "
    "border-radius:4px; padding:5px 12px; font-weight:600;"
)

_RESTORATION_MODE_VI: Mapping[str, str] = MappingProxyType(
    {
        "straight_screw_retained": "Bắt vít thẳng (Straight ≤5°)",
        "angulated_screw_channel_asc": "Kênh vít nghiêng ASC (≤25°)",
        "cement_or_custom_abutment_required": "Trụ tùy chỉnh / Gắn xi-măng (>25°)",
    }
)

_WAXUP_SOURCE_VI: Mapping[str, str] = MappingProxyType(
    {
        "contralateral_mirror": "Đối xứng bên đối diện (contralateral_mirror)",
        "parametric_anatomical": "Tham số giải phẫu (parametric_anatomical)",
    }
)

_ALLONX_STRATEGY_VI: Mapping[str, str] = MappingProxyType(
    {
        "balanced_biomechanics": "Cân bằng cơ sinh học",
        "conservative_clearance": "Ưu tiên khoảng cách an toàn",
        "max_ap_spread": "Tối đa hóa độ trải AP",
    }
)

_SITE_KIND_VI: Mapping[str, str] = MappingProxyType(
    {
        "single_bounded": "mất 1 răng giới hạn",
        "multi_bounded": "mất nhiều răng giới hạn",
        "distal_free_end": "mất răng phía sau tự do",
        "full_arch": "mất răng toàn hàm",
    }
)

_REG_REASON_VI: Mapping[str, str] = MappingProxyType(
    {
        "ambiguous_competing_basin": "Có nghiệm cạnh tranh quá gần cực tiểu tốt nhất (<15% RMS)",
        "rms_above_threshold": "Sai số RMSE vượt ngưỡng cho phép",
        "overlap_below_threshold": "Độ phủ điểm tương ứng (inlier fraction) dưới ngưỡng",
        "inlier_fraction_below_threshold": "Độ phủ điểm tương ứng dưới ngưỡng",
        "insufficient_points": "Không đủ điểm mây để đăng ký toàn cục",
        "degenerate_geometry": "Hình học mây điểm suy biến (phẳng hoặc thẳng hàng)",
        "non_finite_input": "Dữ liệu tọa độ không hữu hạn (NaN/Inf)",
        "chirality_violation": "Phát hiện vi phạm bảo toàn hướng không gian SO(3)",
    }
)

_EXTRA_PATH_OR_ID_RE = re.compile(
    r"(?:[/\\](?:U" + r"sers|home|Volumes|tmp|var|private|etc|opt|mnt|srv)[/\\]"
    r"|[A-Za-z]:[/\\]"
    r"|\\\\"
    r"|~[A-Za-z0-9._-]*[/\\]"
    r"|file:"
    r"|\.(?:dcm|dicom|stl|ply|obj|nii|nrrd|ivnsess|vtk|vtp|mha|mhd|7z)\b)",
    re.IGNORECASE,
)
_UNCALIBRATED_F06_TERM_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"misch|hounsfield|lekholm|zarb|bmd|hu|h\.u\.?|gv"
    r"|d[1-5]"
    r"|ct\s*number|gray\s*value|grey\s*value"
    r")(?![a-z0-9])"
)
_FORBIDDEN_TEXT_UNICODE_CATS = frozenset({"Cf", "Cs", "Co", "Cn", "Zl", "Zp"})

_MAX_PROPOSAL_CARDS = 3
_SAFE_FEASIBLE_STATUSES = frozenset({"SAFE_ESTIMATED", "FEASIBLE"})
_VALID_WAXUP_MODES = frozenset({"parametric", "contralateral_mirror"})
_VALID_PROPOSAL_MODES = frozenset({"single_site", "all_on_4", "all_on_6"})
_VALID_SINGLE_REPORT_STATUSES = frozenset({"ESTIMATED", "NO_SAFE_CANDIDATE", "UNKNOWN"})
_VALID_ALLONX_PROTOCOLS = frozenset({"all_on_4", "all_on_6"})
_VALID_ARCH_NAMES = frozenset({"upper", "lower"})
_ENGINE_ERRORS = (
    ValueError,
    TypeError,
    RuntimeError,
    KeyError,
    IndexError,
    OverflowError,
    np.linalg.LinAlgError,
    AIProposerError,
    AllOnXOptimizerError,
    VirtualWaxupError,
    ArchCrossSectionError,
)


# ---------------------------------------------------------------------------
# Immutable public view models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AIStudioDraftProposal:
    """Immutable draft AI proposal wrapper surfaced by ``AIStudioPanel``.

    Always enforces ``draft_ai=True``, ``clinician_approval_required=True``, and
    ``approval_implied=False`` so non-draft or auto-approved records fail closed.
    """

    proposal_kind: str
    rank: int
    status: str
    title_vi: str
    summary_vi: str
    metrics: Mapping[str, Any]
    payload: Any
    draft_ai: bool = True
    clinician_approval_required: bool = True
    approval_implied: bool = False

    def __post_init__(self) -> None:
        if type(self.proposal_kind) is not str or self.proposal_kind not in ("single_implant", "allonx_mua"):
            raise ValueError("proposal_kind phải là 'single_implant' hoặc 'allonx_mua'.")
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("rank phải là số nguyên >= 1.")
        if type(self.status) is not str or self.status not in _SAFE_FEASIBLE_STATUSES:
            raise ValueError("Chỉ chấp nhận đề xuất khả thi hợp lệ (SAFE_ESTIMATED hoặc FEASIBLE).")
        if self.proposal_kind == "single_implant" and self.status != "SAFE_ESTIMATED":
            raise ValueError("Đề xuất single_implant phải có status='SAFE_ESTIMATED'.")
        if self.proposal_kind == "allonx_mua" and self.status != "FEASIBLE":
            raise ValueError("Đề xuất allonx_mua phải có status='FEASIBLE'.")
        if self.draft_ai is not True or self.clinician_approval_required is not True:
            raise ValueError("Đề xuất AI bắt buộc giữ draft_ai=True và clinician_approval_required=True.")
        if self.approval_implied is not False:
            raise ValueError("Đề xuất AI không bao giờ được ngụ ý đã phê duyệt (approval_implied=False).")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a PHI-free JSON-serializable summary of this draft proposal."""
        raw = {
            "proposal_kind": self.proposal_kind,
            "rank": self.rank,
            "status": self.status,
            "draft_ai": True,
            "clinician_approval_required": True,
            "approval_implied": False,
            **dict(self.metrics),
        }
        return sanitize_copilot_context(raw)


@dataclass(frozen=True)
class CrossSectionStationEvent:
    """Immutable panoramic 1 mm cross-section station snapshot for Slicer slice sync."""

    plane_index: int
    s_mm: float
    total_planes: int
    plane: CrossSectionPlane
    tangent_lps: Tuple[float, float, float]
    buccal_lps: Tuple[float, float, float]
    occlusal_lps: Tuple[float, float, float]
    hit_count: int
    min_ian_distance_mm: Optional[float]
    ian_clearance_to_implant_mm: Optional[float]
    ian_center_distance_to_implant_mm: Optional[float]
    implant_projection: Optional[ImplantCrossSectionProjection]
    f06_intensity_note: str = F06_INTENSITY_NOTE
    draft_ai: bool = True
    clinician_approval_required: bool = True


# ---------------------------------------------------------------------------
# Internal pure helpers (zero-echo sanitization & Qt duck-typing)
# ---------------------------------------------------------------------------
def _require_qt(qt_module: Any) -> Any:
    mod = qt if qt_module is None else qt_module
    if mod is None or not hasattr(mod, "QFrame") or not hasattr(mod, "QWidget"):
        raise RuntimeError("Qt is required to instantiate AIStudioPanel widgets.")
    return mod


def _is_exact_int(val: Any) -> bool:
    return not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer))


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError, OverflowError):
        return False


def _fold_for_f06_check(text: str) -> str:
    mapped = text.translate(_CONFUSABLE_MAP).translate(_DASH_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped).translate(_DASH_MAP)
    nfd = unicodedata.normalize("NFD", nfkc).replace("\u0111", "d").replace("\u0110", "D")
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    return stripped.replace("_", " ").lower()


def _has_uncalibrated_f06_claim(text: str) -> bool:
    if _is_f06_violation(text):
        return True
    folded = _fold_for_f06_check(text)
    return _UNCALIBRATED_F06_TERM_RE.search(folded) is not None


def _sanitize_text(raw: Any, *, max_len: int = 360) -> str:
    """Sanitize dynamic text for labels/tooltips/summaries with zero PHI or path echo."""
    if raw is None:
        return ""
    if type(raw) is not str:
        return REDACTED_TOKEN
    # Reject invisible format/bidi/surrogate/control bytes (allow only standard whitespace).
    for ch in raw:
        code = ord(ch)
        if (code < 32 and ch not in ("\t", "\n", "\r")) or code == 127:
            return REDACTED_TOKEN
        if unicodedata.category(ch) in _FORBIDDEN_TEXT_UNICODE_CATS:
            return REDACTED_TOKEN
    normalized = "".join(ch if ch not in ("\t", "\n", "\r") else " " for ch in raw).strip()
    if not normalized:
        return ""
    # Validate the FULL string BEFORE truncation so secrets at the tail can never leak sliced.
    folded_path = unicodedata.normalize("NFKC", raw).translate(_COLON_SLASH_MAP).translate(_DASH_MAP)
    if (
        _EXTRA_PATH_OR_ID_RE.search(raw)
        or _EXTRA_PATH_OR_ID_RE.search(folded_path)
        or _is_phi_violation(raw)
        or _is_phi_violation(normalized)
    ):
        return REDACTED_TOKEN
    if len(normalized) > max_len:
        normalized = normalized[: max_len - 1] + "…"
    return normalized


def _sanitize_error_reason(exc: BaseException, fallback_vi: str) -> str:
    """Never echo raw local paths or PHI from exception strings."""
    cleaned = _sanitize_text(str(exc), max_len=200)
    if not cleaned or cleaned == REDACTED_TOKEN:
        return f"{fallback_vi} ({type(exc).__name__})."
    return f"{fallback_vi}: {cleaned}"


def _fmt_mm(val: Optional[float], digits: int = 2) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(fval):
        return "N/A"
    return f"{fval:.{digits}f} mm"


def _fmt_num(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(fval):
        return "N/A"
    return f"{fval:.{digits}f}{suffix}"


def _fmt_vec3(vec: Sequence[float]) -> str:
    if len(vec) != 3:
        return "(N/A)"
    return f"({vec[0]:+.2f}, {vec[1]:+.2f}, {vec[2]:+.2f})"


def _point_to_segment_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    seg_len = math.hypot(dx, dy)
    if not math.isfinite(seg_len) or seg_len <= 1e-12:
        return math.hypot(px - ax, py - ay)
    ux = dx / seg_len
    uy = dy / seg_len
    t = max(0.0, min(1.0, ((px - ax) * ux + (py - ay) * uy) / seg_len))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _safe_widget_call(widget: Any, method_name: str, *args: Any) -> None:
    if widget is None:
        return
    fn = getattr(widget, method_name, None)
    if callable(fn):
        try:
            fn(*args)
        except (RuntimeError, AttributeError, TypeError):
            _LOGGER.debug("Ignoring widget teardown error on %s", method_name)


def _disconnect_connections(conns: List[Tuple[Any, Any]]) -> None:
    for sig, slot in reversed(conns):
        disc = getattr(sig, "disconnect", None)
        if callable(disc):
            try:
                disc(slot)
            except (RuntimeError, TypeError, AttributeError):
                _LOGGER.debug("Ignoring signal disconnect error during teardown")
    conns.clear()


def _set_enabled(widget: Any, enabled: bool) -> None:
    if widget is not None and hasattr(widget, "setEnabled"):
        widget.setEnabled(bool(enabled))


def _set_tooltip(widget: Any, text: str) -> None:
    if widget is not None and hasattr(widget, "setToolTip"):
        widget.setToolTip(_sanitize_text(text, max_len=260))


def _set_badge(widget: Any, text: str, tone: str) -> None:
    if widget is None:
        return
    widget.setText(text)
    if hasattr(widget, "setStyleSheet"):
        widget.setStyleSheet(_STATUS_BADGE_STYLE.get(tone, _STATUS_BADGE_STYLE["NEUTRAL"]))


def _read_checked(widget: Any) -> bool:
    if widget is None:
        return False
    is_chk = getattr(widget, "isChecked", None)
    if callable(is_chk):
        return bool(is_chk())
    raw = getattr(widget, "checked", False)
    if callable(raw):
        raw = raw()
    return bool(raw)


def _set_checked(widget: Any, checked: bool) -> None:
    if widget is not None and hasattr(widget, "setChecked"):
        widget.setChecked(bool(checked))


def _combo_current_data(combo: Any, default: str = "") -> str:
    if combo is None:
        return default
    raw = getattr(combo, "currentData", None)
    if callable(raw):
        try:
            raw = raw()
        except TypeError:
            idx_fn = getattr(combo, "currentIndex", None)
            item_fn = getattr(combo, "itemData", None)
            idx = idx_fn() if callable(idx_fn) else -1
            raw = item_fn(idx) if (callable(item_fn) and idx >= 0) else None
    if raw is None or raw == "":
        return default
    return str(raw)


def _combo_set_data(combo: Any, data_value: str) -> None:
    if combo is None or not hasattr(combo, "count") or not hasattr(combo, "itemData"):
        return
    count_val = combo.count() if callable(combo.count) else combo.count
    for idx in range(int(count_val)):
        if str(combo.itemData(idx)) == str(data_value):
            if hasattr(combo, "setCurrentIndex"):
                combo.setCurrentIndex(idx)
            break


def _slider_value(slider: Any) -> int:
    if slider is None:
        return 0
    raw = getattr(slider, "value", 0)
    if callable(raw):
        return int(raw())
    return int(raw)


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


def _format_reg_reason_vi(reason: str) -> str:
    if reason in _REG_REASON_VI:
        return _REG_REASON_VI[reason]
    return _sanitize_text(reason, max_len=120) or REDACTED_TOKEN


def _is_valid_single_candidate(cand: Any) -> bool:
    return (
        type(cand) is AIImplantCandidate
        and cand.status == "SAFE_ESTIMATED"
        and cand.review_status == "draft_ai"
        and cand.requires_doctor_confirmation is True
        and cand.approval_implied is False
        and _is_exact_int(cand.rank)
        and int(cand.rank) >= 1
    )


def _is_valid_allonx_plan(plan: Any) -> bool:
    return (
        type(plan) is AllOnXPlanProposal
        and plan.protocol in _VALID_ALLONX_PROTOCOLS
        and plan.draft_ai is True
        and plan.clinician_approval_required is True
        and plan.evidence_tier == "ESTIMATED"
        and plan.phi_free is True
        and plan.ap_spread_qc_status == "PASS"
        and plan.mua_drawpath_qc_status == "PASS"
        and plan.multi_implant_qc_passed is True
        and _is_exact_int(plan.rank)
        and int(plan.rank) >= 1
    )


def _build_single_draft_proposal(cand: AIImplantCandidate) -> AIStudioDraftProposal:
    if not _is_valid_single_candidate(cand):
        raise ValueError("AIImplantCandidate không đạt kiểm định quản trị draft_ai/SAFE_ESTIMATED.")
    plan = cand.plan
    metrics = {
        "diameter_mm": round(float(plan.diameter_mm), 2),
        "length_mm": round(float(plan.length_mm), 2),
        "composite_score": round(float(cand.composite_score), 3),
        "canal_clearance_mm": None if cand.canal_clearance_mm is None else round(float(cand.canal_clearance_mm), 2),
        "sinus_clearance_mm": None if cand.sinus_clearance_mm is None else round(float(cand.sinus_clearance_mm), 2),
        "adjacent_root_clearance_mm": (
            None if cand.adjacent_root_clearance_mm is None else round(float(cand.adjacent_root_clearance_mm), 2)
        ),
        "buccal_wall_mm": None if cand.buccal_wall_mm is None else round(float(cand.buccal_wall_mm), 2),
        "lingual_wall_mm": None if cand.lingual_wall_mm is None else round(float(cand.lingual_wall_mm), 2),
        "min_bone_wall_mm": None if cand.min_bone_wall_mm is None else round(float(cand.min_bone_wall_mm), 2),
        "prosthetic_angle_deg": round(float(cand.prosthetic_angle_deg), 1),
        "platform_offset_mm": round(float(cand.platform_offset_mm), 2),
    }
    return AIStudioDraftProposal(
        proposal_kind="single_implant",
        rank=int(cand.rank),
        status=str(cand.status),
        title_vi=f"Đề xuất #{cand.rank} · D{plan.diameter_mm:.1f} × L{plan.length_mm:.1f} mm",
        summary_vi=_sanitize_text(cand.rationale_vi, max_len=280),
        metrics=metrics,
        payload=cand,
        draft_ai=True,
        clinician_approval_required=True,
        approval_implied=False,
    )


def _build_allonx_draft_proposal(plan: AllOnXPlanProposal) -> AIStudioDraftProposal:
    if not _is_valid_allonx_plan(plan):
        raise ValueError("AllOnXPlanProposal không đạt kiểm định quản trị draft_ai/PASS.")
    strat_vi = _ALLONX_STRATEGY_VI.get(plan.strategy)
    strat_label = strat_vi if strat_vi is not None else _sanitize_text(plan.strategy, max_len=60)
    mua_angles = tuple(round(float(imp.mua_angle_deg), 1) for imp in plan.implants)
    proto_label = "All-on-4" if plan.protocol == "all_on_4" else "All-on-6"
    metrics = {
        "protocol": plan.protocol,
        "strategy": plan.strategy,
        "implant_count": len(plan.implants),
        "score": round(float(plan.score), 3),
        "ap_spread_mm": round(float(plan.ap_spread_mm), 2),
        "max_cantilever_mm": round(float(plan.max_cantilever_mm), 2),
        "cantilever_ap_ratio": round(float(plan.cantilever_ap_ratio), 2),
        "min_hazard_clearance_mm": (
            None if plan.min_hazard_clearance_mm is None else round(float(plan.min_hazard_clearance_mm), 2)
        ),
        "min_inter_implant_mm": round(float(plan.min_inter_implant_mm), 2),
        "max_mua_divergence_deg": round(float(plan.max_mua_divergence_deg), 1),
        "support_polygon_area_mm2": round(float(plan.support_polygon_area_mm2), 1),
        "mua_angles_deg": list(mua_angles),
    }
    return AIStudioDraftProposal(
        proposal_kind="allonx_mua",
        rank=int(plan.rank),
        status="FEASIBLE",
        title_vi=f"Đề xuất #{plan.rank} · {proto_label} · {strat_label}",
        summary_vi=_sanitize_text(plan.summary_vi, max_len=280),
        metrics=metrics,
        payload=plan,
        draft_ai=True,
        clinician_approval_required=True,
        approval_implied=False,
    )


# ---------------------------------------------------------------------------
# Main DIBIX AI Implant Planning Studio Panel
# ---------------------------------------------------------------------------
class AIStudioPanel:
    """Blue Sky Plan-style chairside AI assistant panel for DIBIX Studio.

    Strictly follows ``AI đề xuất – lõi toán học kiểm định – bác sĩ quyết định``:
    never mutates ``ReviewGraph``, ``session_state``, or clinical approval locks.
    """

    draft_ai: bool = True
    clinician_approval_required: bool = True
    approval_implied: bool = False
    can_mutate_review_graph: bool = False
    can_mutate_session_state: bool = False

    def __init__(
        self,
        *,
        brand: BrandConfig = DEFAULT_BRAND,
        preview_only: bool = False,
        patient_consultation: bool = False,
        on_apply_proposal: Optional[Callable[[AIStudioDraftProposal], Any]] = None,
        on_station_changed: Optional[Callable[[CrossSectionStationEvent], Any]] = None,
        on_copy_text: Optional[Callable[[str], Any]] = None,
        on_run_registration: Optional[Callable[[], Any]] = None,
        on_detect_sites: Optional[Callable[[], Any]] = None,
        on_run_virtual_extraction: Optional[Callable[[Tuple[int, ...]], Any]] = None,
        on_run_bone_profile: Optional[Callable[[Optional[EdentulousSite]], Any]] = None,
        on_run_waxup: Optional[Callable[[str, Optional[EdentulousSite]], Any]] = None,
        on_run_proposals: Optional[Callable[[str, Optional[EdentulousSite]], Any]] = None,
        qt_module: Any = None,
    ) -> None:
        for hook_name, hook_val in (
            ("on_apply_proposal", on_apply_proposal),
            ("on_station_changed", on_station_changed),
            ("on_copy_text", on_copy_text),
            ("on_run_registration", on_run_registration),
            ("on_detect_sites", on_detect_sites),
            ("on_run_virtual_extraction", on_run_virtual_extraction),
            ("on_run_bone_profile", on_run_bone_profile),
            ("on_run_waxup", on_run_waxup),
            ("on_run_proposals", on_run_proposals),
        ):
            if hook_val is not None and not callable(hook_val):
                raise TypeError(f"{hook_name} phải là callable hoặc None.")

        q = _require_qt(qt_module)
        self._qt = q
        self.brand = brand
        self._disposed = False
        self._preview_only = bool(preview_only)
        self._patient_consultation = bool(patient_consultation)
        self._syncing_slider = False
        self._syncing_confirm = False
        self._syncing_extraction = False
        self._signal_connections: List[Tuple[Any, Any]] = []
        self._extraction_signal_connections: List[Tuple[Any, Any]] = []

        # External callbacks (cleared cleanly on dispose)
        self._on_apply_proposal = on_apply_proposal
        self._on_station_changed = on_station_changed
        self._on_copy_text = on_copy_text
        self._on_run_registration = on_run_registration
        self._on_detect_sites = on_detect_sites
        self._on_run_virtual_extraction = on_run_virtual_extraction
        self._on_run_bone_profile = on_run_bone_profile
        self._on_run_waxup = on_run_waxup
        self._on_run_proposals = on_run_proposals

        # Background task hygiene (never mutates Qt widgets from worker threads)
        self._bg_cancel = Event()
        self._bg_executor: Optional[ThreadPoolExecutor] = None
        self._bg_future: Optional[Future[Any]] = None
        self._bg_on_result: Optional[Callable[[Any], None]] = None

        # Read-only cached outputs from Cluster F engines
        self.last_registration_proposal: Optional[GlobalRegProposal] = None
        self.detected_sites: Tuple[EdentulousSite, ...] = ()
        self._hopeless_fdi_to_label: Dict[int, int] = {}
        self._selected_extraction_fdi: set[int] = set()
        self._extraction_widgets: List[Any] = []
        self.extraction_checkboxes: Dict[int, Any] = {}
        self.last_virtual_extraction: Optional[VirtualExtractionResult] = None
        self.last_bone_profile: Optional[BoneSiteProfile] = None
        self.last_waxup_proposal: Optional[VirtualWaxupProposal] = None
        self.last_single_report: Optional[AIImplantProposalReport] = None
        self.last_allonx_result: Optional[AllOnXResult] = None
        self.draft_proposals: Tuple[AIStudioDraftProposal, ...] = ()
        self.selected_proposal: Optional[AIStudioDraftProposal] = None
        self.cross_sections: Optional[CrossSectionSet] = None
        self._canal_projections: Tuple[Tuple[PolylineCrossSectionProjection, ...], ...] = ()
        self._station_implant: Optional[ImplantPlan] = None
        self._station_canal_radius_mm: Optional[float] = None
        self._station_safety_margin_mm: Optional[float] = None
        self.last_station_event: Optional[CrossSectionStationEvent] = None
        self._last_copied_text: str = ""
        self.apply_count: int = 0

        self._build_ui()
        self._sync_mode_banners()
        self._sync_apply_guard()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def is_disposed(self) -> bool:
        return self._disposed

    @property
    def preview_only(self) -> bool:
        return self._preview_only

    @property
    def patient_consultation(self) -> bool:
        return self._patient_consultation

    @property
    def is_read_only_locked(self) -> bool:
        return self._preview_only or self._patient_consultation

    @property
    def selected_extraction_fdi(self) -> Tuple[int, ...]:
        return tuple(sorted(self._selected_extraction_fdi))

    @property
    def last_copied_text(self) -> str:
        return self._last_copied_text

    # ------------------------------------------------------------------
    # UI construction (duck-typed Qt / fake-Qt safe)
    # ------------------------------------------------------------------
    def _make_card(self, object_name: str, title_vi: str, parent_layout: Any) -> Tuple[Any, Any, Any]:
        q = self._qt
        frame = q.QFrame()
        frame.setObjectName(object_name)
        frame.setStyleSheet(_CARD_FRAME_QSS)
        lay = q.QVBoxLayout(frame)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(5)

        hdr = q.QHBoxLayout()
        hdr.setSpacing(8)
        title_lbl = q.QLabel(title_vi)
        title_lbl.setObjectName(f"{object_name}Title")
        title_lbl.setWordWrap(True)
        hdr.addWidget(title_lbl)
        hdr.addStretch(1)

        badge = q.QLabel("UNKNOWN · CHƯA CHẠY")
        badge.setObjectName(f"{object_name}Badge")
        _set_badge(badge, "UNKNOWN · CHƯA CHẠY", "NEUTRAL")
        hdr.addWidget(badge)
        lay.addLayout(hdr)

        parent_layout.addWidget(frame)
        return frame, lay, badge

    def _make_checkbox(self, text: str, object_name: str) -> Any:
        q = self._qt
        if hasattr(q, "QCheckBox"):
            cb = q.QCheckBox(text)
        else:
            cb = q.QPushButton(text)
        cb.setObjectName(object_name)
        return cb

    def _make_combo(self, object_name: str) -> Any:
        q = self._qt
        if hasattr(q, "QComboBox"):
            cmb = q.QComboBox()
        else:
            cmb = q.QWidget()
        cmb.setObjectName(object_name)
        return cmb

    def _make_slider(self, object_name: str) -> Any:
        q = self._qt
        if hasattr(q, "QSlider"):
            qt_ns = getattr(q, "Qt", None)
            orient = getattr(qt_ns, "Horizontal", None) if qt_ns is not None else None
            if orient is not None:
                try:
                    slider = q.QSlider(orient)
                except TypeError:
                    slider = q.QSlider()
            else:
                slider = q.QSlider()
        else:
            slider = q.QWidget()
        slider.setObjectName(object_name)
        return slider

    def _connect_signal(
        self,
        signal_obj: Any,
        slot: Callable[..., Any],
        *,
        extraction: bool = False,
    ) -> None:
        if signal_obj is None or not hasattr(signal_obj, "connect"):
            return
        signal_obj.connect(slot)
        target = self._extraction_signal_connections if extraction else self._signal_connections
        target.append((signal_obj, slot))

    def _build_ui(self) -> None:
        q = self._qt
        self.widget = q.QFrame()
        self.widget.setObjectName("DibixAIStudioPanel")
        root = q.QVBoxLayout(self.widget)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Persistent Vietnamese governance banner
        self.disclaimer_banner = q.QLabel(AI_STUDIO_DISCLAIMER_VI)
        self.disclaimer_banner.setObjectName("dibixAIStudioDisclaimer")
        self.disclaimer_banner.setWordWrap(True)
        self.disclaimer_banner.setStyleSheet(_BANNER_QSS)
        root.addWidget(self.disclaimer_banner)

        # Header row
        header = q.QHBoxLayout()
        header.setSpacing(8)
        ai_mod_label = _sanitize_text(self.brand.ai_module, max_len=60) or "AI"
        self.title_label = q.QLabel(f"{ai_mod_label} Studio — Trợ lý lập kế hoạch implant")
        self.title_label.setObjectName("dibixAIStudioTitle")
        self.title_label.setWordWrap(True)
        header.addWidget(self.title_label)
        header.addStretch(1)

        self.copy_summary_btn = q.QPushButton("Sao chép tóm tắt (không PHI)")
        self.copy_summary_btn.setObjectName("dibixAIStudioCopyBtn")
        _set_tooltip(self.copy_summary_btn, "Sao chép tóm tắt kỹ thuật đã ẩn PHI và đường dẫn cục bộ.")
        self.copy_summary_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(self.copy_summary_btn.clicked, lambda _c=False: self.copy_summary_to_clipboard())
        header.addWidget(self.copy_summary_btn)
        root.addLayout(header)

        self.consultation_lock_banner = q.QLabel("")
        self.consultation_lock_banner.setObjectName("dibixAIStudioLockBanner")
        self.consultation_lock_banner.setWordWrap(True)
        self.consultation_lock_banner.setStyleSheet(_LOCK_BANNER_QSS)
        root.addWidget(self.consultation_lock_banner)

        self.copy_status_label = q.QLabel("")
        self.copy_status_label.setObjectName("dibixAIStudioCopyStatus")
        self.copy_status_label.setWordWrap(True)
        root.addWidget(self.copy_status_label)

        # Scrollable 5-card container
        self.sections_container = q.QWidget()
        self.sections_container.setObjectName("dibixAIStudioSections")
        sections_lay = q.QVBoxLayout(self.sections_container)
        sections_lay.setContentsMargins(2, 2, 2, 2)
        sections_lay.setSpacing(8)

        if hasattr(q, "QScrollArea"):
            self.scroll_area = q.QScrollArea()
            self.scroll_area.setObjectName("dibixAIStudioScrollArea")
            if hasattr(self.scroll_area, "setWidgetResizable"):
                self.scroll_area.setWidgetResizable(True)
            if hasattr(self.scroll_area, "setWidget"):
                self.scroll_area.setWidget(self.sections_container)
            root.addWidget(self.scroll_area)
        else:
            self.scroll_area = None
            root.addWidget(self.sections_container)

        self._build_section_1_registration(sections_lay)
        self._build_section_2_bone_and_extraction(sections_lay)
        self._build_section_3_waxup(sections_lay)
        self._build_section_4_proposals(sections_lay)
        self._build_section_5_cross_section(sections_lay)
        sections_lay.addStretch(1)

    def _build_section_1_registration(self, parent_lay: Any) -> None:
        q = self._qt
        self.reg_frame, lay, self.reg_status_badge = self._make_card(
            "dibixAIRegCard",
            "1. Chẩn đoán đăng ký tự động CBCT–IOS (SO(3) + Trimmed-ICP)",
            parent_lay,
        )
        ctrl = q.QHBoxLayout()
        ctrl.setSpacing(6)
        self.reg_run_btn = q.QPushButton("Chạy đăng ký toàn cục (Bản nháp)")
        self.reg_run_btn.setObjectName("dibixAIRegRunBtn")
        _set_tooltip(self.reg_run_btn, "Chạy ivn.reg_global_init (khóa bảo toàn chirality det(R)=+1).")
        self.reg_run_btn.setStyleSheet(_PRIMARY_BTN_QSS)
        self._connect_signal(self.reg_run_btn.clicked, lambda _c=False: self._handle_reg_run_click())
        ctrl.addWidget(self.reg_run_btn)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        self.reg_metrics_label = q.QLabel("RMSE: N/A · Độ phủ (overlap): N/A · Tỷ lệ mơ hồ: N/A")
        self.reg_metrics_label.setObjectName("dibixAIRegMetrics")
        self.reg_metrics_label.setWordWrap(True)
        lay.addWidget(self.reg_metrics_label)

        self.reg_warning_label = q.QLabel("")
        self.reg_warning_label.setObjectName("dibixAIRegWarning")
        self.reg_warning_label.setWordWrap(True)
        lay.addWidget(self.reg_warning_label)

        self.reg_reasons_label = q.QLabel("Chưa có kết quả đăng ký tự động.")
        self.reg_reasons_label.setObjectName("dibixAIRegReasons")
        self.reg_reasons_label.setWordWrap(True)
        lay.addWidget(self.reg_reasons_label)

    def _build_section_2_bone_and_extraction(self, parent_lay: Any) -> None:
        q = self._qt
        self.bone_frame, lay, self.bone_status_badge = self._make_card(
            "dibixAIBoneCard",
            "2. Vùng mất răng, Nhổ ảo & Phân tích xương (1/3/5 mm · F06)",
            parent_lay,
        )
        site_row = q.QHBoxLayout()
        site_row.setSpacing(6)
        self.site_detect_btn = q.QPushButton("Phát hiện vùng mất răng")
        self.site_detect_btn.setObjectName("dibixAISiteDetectBtn")
        _set_tooltip(self.site_detect_btn, "Quét các vị trí mất răng FDI từ dữ liệu cung hàm.")
        self.site_detect_btn.setStyleSheet(_PRIMARY_BTN_QSS)
        self._connect_signal(self.site_detect_btn.clicked, lambda _c=False: self._handle_detect_sites_click())
        site_row.addWidget(self.site_detect_btn)

        self.site_combo = self._make_combo("dibixAISiteCombo")
        if hasattr(self.site_combo, "currentIndexChanged"):
            self._connect_signal(self.site_combo.currentIndexChanged, lambda _i=0: self._on_site_combo_changed())
        site_row.addWidget(self.site_combo)
        site_row.addStretch(1)
        lay.addLayout(site_row)

        self.site_summary_label = q.QLabel("Chưa phát hiện vùng mất răng.")
        self.site_summary_label.setObjectName("dibixAISiteSummary")
        self.site_summary_label.setWordWrap(True)
        lay.addWidget(self.site_summary_label)

        # Hopeless FDI toggle list for non-destructive virtual extraction preview
        ext_hdr = q.QLabel("Răng tiên lượng xấu (bật để xem trước nhổ ảo — không phá hủy dữ liệu gốc):")
        ext_hdr.setObjectName("dibixAIExtractionHeader")
        ext_hdr.setWordWrap(True)
        lay.addWidget(ext_hdr)

        self.extraction_container = q.QWidget()
        self.extraction_container.setObjectName("dibixAIExtractionContainer")
        self.extraction_layout = q.QHBoxLayout(self.extraction_container)
        self.extraction_layout.setContentsMargins(0, 0, 0, 0)
        self.extraction_layout.setSpacing(6)
        lay.addWidget(self.extraction_container)

        ext_btn_row = q.QHBoxLayout()
        ext_btn_row.setSpacing(6)
        self.extract_btn = q.QPushButton("Xem trước nhổ ảo (AI)")
        self.extract_btn.setObjectName("dibixAIExtractBtn")
        _set_tooltip(self.extract_btn, "Tạo bản sao mặt nạ đã loại răng tiên lượng xấu; giữ nguyên dữ liệu gốc.")
        self.extract_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self._connect_signal(self.extract_btn.clicked, lambda _c=False: self._handle_extract_click())
        ext_btn_row.addWidget(self.extract_btn)

        self.bone_profile_btn = q.QPushButton("Phân tích sống hàm && mật độ")
        self.bone_profile_btn.setObjectName("dibixAIBoneProfileBtn")
        _set_tooltip(self.bone_profile_btn, "Đo bề rộng ngoài–trong (1/3/5 mm) và chiều cao tới cấu trúc nguy hiểm.")
        self.bone_profile_btn.setStyleSheet(_PRIMARY_BTN_QSS)
        self._connect_signal(self.bone_profile_btn.clicked, lambda _c=False: self._handle_bone_profile_click())
        ext_btn_row.addWidget(self.bone_profile_btn)
        ext_btn_row.addStretch(1)
        lay.addLayout(ext_btn_row)

        self.extraction_status_label = q.QLabel("Nhổ ảo: chưa chọn răng tiên lượng xấu.")
        self.extraction_status_label.setObjectName("dibixAIExtractionStatus")
        self.extraction_status_label.setWordWrap(True)
        lay.addWidget(self.extraction_status_label)

        self.ridge_widths_label = q.QLabel("Bề rộng ngoài–trong: 1 mm: N/A · 3 mm: N/A · 5 mm: N/A")
        self.ridge_widths_label.setObjectName("dibixAIRidgeWidths")
        self.ridge_widths_label.setWordWrap(True)
        lay.addWidget(self.ridge_widths_label)

        self.bone_height_label = q.QLabel("Chiều cao xương khả dụng tới cấu trúc nguy hiểm: N/A")
        self.bone_height_label.setObjectName("dibixAIBoneHeight")
        self.bone_height_label.setWordWrap(True)
        lay.addWidget(self.bone_height_label)

        self.misch_label = q.QLabel(f"Phân loại xương: {UNCALIBRATED_CBCT_LABEL_VI} (chưa phân tích).")
        self.misch_label.setObjectName("dibixAIMischLabel")
        self.misch_label.setWordWrap(True)
        lay.addWidget(self.misch_label)

        self.bone_warnings_label = q.QLabel("")
        self.bone_warnings_label.setObjectName("dibixAIBoneWarnings")
        self.bone_warnings_label.setWordWrap(True)
        lay.addWidget(self.bone_warnings_label)

    def _build_section_3_waxup(self, parent_lay: Any) -> None:
        q = self._qt
        self.waxup_frame, lay, self.waxup_status_badge = self._make_card(
            "dibixAIWaxupCard",
            "3. Mão sáp ảo & Hướng thoát kênh vít (Virtual Wax-Up)",
            parent_lay,
        )
        ctrl = q.QHBoxLayout()
        ctrl.setSpacing(6)
        self.waxup_mode_combo = self._make_combo("dibixAIWaxupModeCombo")
        if hasattr(self.waxup_mode_combo, "addItem"):
            self.waxup_mode_combo.addItem("Tham số giải phẫu (parametric)", "parametric")
            self.waxup_mode_combo.addItem("Đối xứng bên đối diện (mirror)", "contralateral_mirror")
        ctrl.addWidget(self.waxup_mode_combo)

        self.waxup_run_btn = q.QPushButton("Dựng mão sáp ảo (AI)")
        self.waxup_run_btn.setObjectName("dibixAIWaxupRunBtn")
        _set_tooltip(self.waxup_run_btn, "Gọi ivn.ai_virtual_waxup tạo mão sáp ảo và phân tích trục kênh vít.")
        self.waxup_run_btn.setStyleSheet(_PRIMARY_BTN_QSS)
        self._connect_signal(self.waxup_run_btn.clicked, lambda _c=False: self._handle_waxup_run_click())
        ctrl.addWidget(self.waxup_run_btn)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        self.waxup_source_label = q.QLabel("Nguồn mẫu mão: chưa tạo")
        self.waxup_source_label.setObjectName("dibixAIWaxupSource")
        self.waxup_source_label.setWordWrap(True)
        lay.addWidget(self.waxup_source_label)

        self.waxup_dims_label = q.QLabel("Kích thước (MD / BL / Cao): N/A")
        self.waxup_dims_label.setObjectName("dibixAIWaxupDims")
        self.waxup_dims_label.setWordWrap(True)
        lay.addWidget(self.waxup_dims_label)

        self.waxup_mode_label = q.QLabel("Chế độ phục hình & góc lệch trục: N/A")
        self.waxup_mode_label.setObjectName("dibixAIWaxupMode")
        self.waxup_mode_label.setWordWrap(True)
        lay.addWidget(self.waxup_mode_label)

        self.waxup_clearance_label = q.QLabel("Khoảng hở khớp cắn: N/A")
        self.waxup_clearance_label.setObjectName("dibixAIWaxupClearance")
        self.waxup_clearance_label.setWordWrap(True)
        lay.addWidget(self.waxup_clearance_label)

        self.waxup_warnings_label = q.QLabel("")
        self.waxup_warnings_label.setObjectName("dibixAIWaxupWarnings")
        self.waxup_warnings_label.setWordWrap(True)
        lay.addWidget(self.waxup_warnings_label)

    def _build_section_4_proposals(self, parent_lay: Any) -> None:
        q = self._qt
        self.proposal_frame, lay, self.proposal_status_badge = self._make_card(
            "dibixAIProposalCard",
            f"4. {DRAFT_AI_BADGE_VI} — Chọn Top-3 / All-on-X MUA",
            parent_lay,
        )
        self.draft_badge_label = q.QLabel(DRAFT_AI_BADGE_VI)
        self.draft_badge_label.setObjectName("dibixAIDraftBadge")
        self.draft_badge_label.setWordWrap(True)
        self.draft_badge_label.setStyleSheet(_BANNER_QSS)
        lay.addWidget(self.draft_badge_label)

        ctrl = q.QHBoxLayout()
        ctrl.setSpacing(6)
        self.proposal_mode_combo = self._make_combo("dibixAIProposalModeCombo")
        if hasattr(self.proposal_mode_combo, "addItem"):
            self.proposal_mode_combo.addItem("Đơn lẻ (Top-3 vị trí)", "single_site")
            self.proposal_mode_combo.addItem("All-on-4 (MUA)", "all_on_4")
            self.proposal_mode_combo.addItem("All-on-6 (MUA)", "all_on_6")
        if hasattr(self.proposal_mode_combo, "currentIndexChanged"):
            self._connect_signal(self.proposal_mode_combo.currentIndexChanged, lambda _i=0: self._on_proposal_mode_changed())
        ctrl.addWidget(self.proposal_mode_combo)

        self.propose_run_btn = q.QPushButton("Tạo đề xuất AI (Bản nháp)")
        self.propose_run_btn.setObjectName("dibixAIProposeRunBtn")
        _set_tooltip(self.propose_run_btn, "Tạo tối đa 3 đề xuất nháp để bác sĩ so sánh (không tự áp dụng).")
        self.propose_run_btn.setStyleSheet(_PRIMARY_BTN_QSS)
        self._connect_signal(self.propose_run_btn.clicked, lambda _c=False: self._handle_proposals_run_click())
        ctrl.addWidget(self.propose_run_btn)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        self.proposal_explanation_label = q.QLabel("Chưa chạy đề xuất AI.")
        self.proposal_explanation_label.setObjectName("dibixAIProposalExplanation")
        self.proposal_explanation_label.setWordWrap(True)
        lay.addWidget(self.proposal_explanation_label)

        # Side-by-side Top-3 rank cards
        cards_row = q.QHBoxLayout()
        cards_row.setSpacing(6)
        self.proposal_cards: List[Dict[str, Any]] = []
        for rank in range(1, _MAX_PROPOSAL_CARDS + 1):
            card = q.QFrame()
            card.setObjectName(f"dibixAIProposalRank_{rank}")
            card.setStyleSheet(_PROPOSAL_CARD_QSS)
            card_lay = q.QVBoxLayout(card)
            card_lay.setContentsMargins(8, 6, 8, 6)
            card_lay.setSpacing(4)

            c_badge = q.QLabel(f"#{rank} · Trống")
            c_badge.setObjectName(f"dibixAIProposalBadge_{rank}")
            _set_badge(c_badge, f"#{rank} · Trống", "NEUTRAL")
            card_lay.addWidget(c_badge)

            c_title = q.QLabel(f"Phương án #{rank}")
            c_title.setObjectName(f"dibixAIProposalTitle_{rank}")
            c_title.setWordWrap(True)
            card_lay.addWidget(c_title)

            c_metrics = q.QLabel("Chưa có dữ liệu.")
            c_metrics.setObjectName(f"dibixAIProposalMetrics_{rank}")
            c_metrics.setWordWrap(True)
            card_lay.addWidget(c_metrics)

            c_detail = q.QLabel("")
            c_detail.setObjectName(f"dibixAIProposalDetail_{rank}")
            c_detail.setWordWrap(True)
            card_lay.addWidget(c_detail)

            select_btn = q.QPushButton(f"Chọn #{rank}")
            select_btn.setObjectName(f"dibixAIProposalSelectBtn_{rank}")
            select_btn.setStyleSheet(_SECONDARY_BTN_QSS)
            _set_enabled(select_btn, False)
            self._connect_signal(select_btn.clicked, lambda _c=False, r=rank: self.select_proposal(r))
            card_lay.addWidget(select_btn)

            cards_row.addWidget(card)
            self.proposal_cards.append(
                {
                    "rank": rank,
                    "frame": card,
                    "badge": c_badge,
                    "title_label": c_title,
                    "metrics_label": c_metrics,
                    "detail_label": c_detail,
                    "select_btn": select_btn,
                }
            )
        lay.addLayout(cards_row)

        self.selected_proposal_label = q.QLabel("Đang chọn: Chưa chọn đề xuất nháp.")
        self.selected_proposal_label.setObjectName("dibixAISelectedProposal")
        self.selected_proposal_label.setWordWrap(True)
        lay.addWidget(self.selected_proposal_label)

        # Explicit clinician confirmation guard before calling on_apply_proposal
        self.confirm_checkbox = self._make_checkbox(
            DEFAULT_PROPOSAL_CONFIRM_TEXT_VI,
            "dibixAIConfirmCheckbox",
        )
        _set_checked(self.confirm_checkbox, False)
        _set_enabled(self.confirm_checkbox, False)
        if hasattr(self.confirm_checkbox, "toggled"):
            self._connect_signal(self.confirm_checkbox.toggled, lambda _checked=False: self._on_confirm_toggled())
        elif hasattr(self.confirm_checkbox, "clicked"):
            self._connect_signal(self.confirm_checkbox.clicked, lambda _checked=False: self._on_confirm_toggled())
        lay.addWidget(self.confirm_checkbox)

        apply_row = q.QHBoxLayout()
        apply_row.setSpacing(8)
        self.apply_btn = q.QPushButton("Áp dụng đề xuất đã chọn")
        self.apply_btn.setObjectName("dibixAIApplyBtn")
        _set_tooltip(
            self.apply_btn,
            "Chỉ gọi callback của bác sĩ sau khi chọn phương án khả thi, xác nhận và không ở chế độ chỉ đọc.",
        )
        self.apply_btn.setStyleSheet(_APPLY_BTN_QSS)
        _set_enabled(self.apply_btn, False)
        self._connect_signal(self.apply_btn.clicked, lambda _c=False: self.apply_proposal())
        apply_row.addWidget(self.apply_btn)

        self.apply_status_label = q.QLabel("Chưa áp dụng đề xuất nào.")
        self.apply_status_label.setObjectName("dibixAIApplyStatus")
        self.apply_status_label.setWordWrap(True)
        apply_row.addWidget(self.apply_status_label)
        apply_row.addStretch(1)
        lay.addLayout(apply_row)

    def _build_section_5_cross_section(self, parent_lay: Any) -> None:
        q = self._qt
        self.xsec_frame, lay, self.xsec_status_badge = self._make_card(
            "dibixAIXsecCard",
            "5. Thanh trượt lát cắt vuông góc cung hàm (1 mm) & Ống thần kinh IAN",
            parent_lay,
        )
        slider_row = q.QHBoxLayout()
        slider_row.setSpacing(8)
        self.station_slider = self._make_slider("dibixAIStationSlider")
        if hasattr(self.station_slider, "setRange"):
            self.station_slider.setRange(0, 0)
        if hasattr(self.station_slider, "setSingleStep"):
            self.station_slider.setSingleStep(1)
        if hasattr(self.station_slider, "setPageStep"):
            self.station_slider.setPageStep(5)
        if hasattr(self.station_slider, "setValue"):
            self.station_slider.setValue(0)
        if hasattr(self.station_slider, "valueChanged"):
            self._connect_signal(self.station_slider.valueChanged, self._on_slider_value_changed)
        _set_enabled(self.station_slider, False)
        slider_row.addWidget(self.station_slider)

        self.station_value_label = q.QLabel("Trạm s = N/A mm")
        self.station_value_label.setObjectName("dibixAIStationValue")
        slider_row.addWidget(self.station_value_label)
        lay.addLayout(slider_row)

        self.orientation_label = q.QLabel("Tiếp tuyến (T): N/A · Hướng má (B): N/A · Đứng (V): N/A")
        self.orientation_label.setObjectName("dibixAIOrientation")
        self.orientation_label.setWordWrap(True)
        lay.addWidget(self.orientation_label)

        self.ian_readout_label = q.QLabel(
            f"Khoảng cách ống thần kinh IAN: Chưa nạp đường cong cung hàm · {F06_INTENSITY_NOTE}"
        )
        self.ian_readout_label.setObjectName("dibixAIIanReadout")
        self.ian_readout_label.setWordWrap(True)
        lay.addWidget(self.ian_readout_label)

        self.cpr_warning_label = q.QLabel("")
        self.cpr_warning_label.setObjectName("dibixAICprWarning")
        self.cpr_warning_label.setWordWrap(True)
        lay.addWidget(self.cpr_warning_label)

    # ------------------------------------------------------------------
    # Mode & governance guards
    # ------------------------------------------------------------------
    def _sync_mode_banners(self) -> None:
        self.disclaimer_banner.setText(AI_STUDIO_DISCLAIMER_VI)
        self.draft_badge_label.setText(DRAFT_AI_BADGE_VI)
        if self.is_read_only_locked:
            mode_parts: List[str] = []
            if self._preview_only:
                mode_parts.append("preview_only")
            if self._patient_consultation:
                mode_parts.append("patient_consultation")
            self.consultation_lock_banner.setText(f"{CONSULTATION_LOCK_VI} ({', '.join(mode_parts)})")
            if hasattr(self.consultation_lock_banner, "setVisible"):
                self.consultation_lock_banner.setVisible(True)
        else:
            self.consultation_lock_banner.setText("")
            if hasattr(self.consultation_lock_banner, "setVisible"):
                self.consultation_lock_banner.setVisible(False)

    def _reset_confirmation(self) -> None:
        self._syncing_confirm = True
        try:
            _set_checked(self.confirm_checkbox, False)
        finally:
            self._syncing_confirm = False

    def _proposal_is_valid_draft(self, proposal: Optional[AIStudioDraftProposal]) -> bool:
        if (
            type(proposal) is not AIStudioDraftProposal
            or proposal.draft_ai is not True
            or proposal.clinician_approval_required is not True
            or proposal.approval_implied is not False
            or type(proposal.rank) is not int
            or proposal.rank < 1
            or type(proposal.status) is not str
            or proposal.status not in _SAFE_FEASIBLE_STATUSES
        ):
            return False
        if proposal.proposal_kind == "single_implant" and proposal.status != "SAFE_ESTIMATED":
            return False
        if proposal.proposal_kind == "allonx_mua" and proposal.status != "FEASIBLE":
            return False
        payload = proposal.payload
        if isinstance(payload, AIImplantCandidate) and not _is_valid_single_candidate(payload):
            return False
        if isinstance(payload, AllOnXPlanProposal) and not _is_valid_allonx_plan(payload):
            return False
        return True

    def _can_apply_proposal(self) -> bool:
        return (
            not self._disposed
            and not self.is_read_only_locked
            and callable(self._on_apply_proposal)
            and self._proposal_is_valid_draft(self.selected_proposal)
            and any(p is self.selected_proposal for p in self.draft_proposals)
            and _read_checked(self.confirm_checkbox)
        )

    def _sync_apply_guard(self) -> None:
        has_valid_sel = (
            self._proposal_is_valid_draft(self.selected_proposal)
            and any(p is self.selected_proposal for p in self.draft_proposals)
        )
        can_confirm = (
            not self._disposed
            and not self.is_read_only_locked
            and has_valid_sel
            and callable(self._on_apply_proposal)
        )
        if not can_confirm and _read_checked(self.confirm_checkbox):
            self._reset_confirmation()
        _set_enabled(self.confirm_checkbox, can_confirm)
        _set_enabled(self.apply_btn, self._can_apply_proposal())

    def set_mode(
        self,
        *,
        preview_only: Optional[bool] = None,
        patient_consultation: Optional[bool] = None,
    ) -> None:
        """Update read-only mode locks; immediately clears confirmation when locking."""
        if self._disposed:
            return
        if preview_only is not None:
            self._preview_only = bool(preview_only)
        if patient_consultation is not None:
            self._patient_consultation = bool(patient_consultation)
        if self.is_read_only_locked:
            self._reset_confirmation()
        self._sync_mode_banners()
        self._sync_apply_guard()

    def set_confirmation_checked(self, checked: bool) -> bool:
        """Explicit clinician confirmation toggle helper (refuses True when locked/invalid)."""
        if self._disposed:
            return False
        allow_true = (
            not self.is_read_only_locked
            and self._proposal_is_valid_draft(self.selected_proposal)
            and any(p is self.selected_proposal for p in self.draft_proposals)
            and callable(self._on_apply_proposal)
        )
        target = bool(checked) and allow_true
        self._syncing_confirm = True
        try:
            _set_checked(self.confirm_checkbox, target)
        finally:
            self._syncing_confirm = False
        self._sync_apply_guard()
        return target

    def _on_confirm_toggled(self) -> None:
        if self._syncing_confirm or self._disposed:
            return
        self._sync_apply_guard()

    def _on_proposal_mode_changed(self) -> None:
        if self._disposed:
            return
        self._reset_confirmation()
        self._sync_apply_guard()

    # ------------------------------------------------------------------
    # Fail-closed view reset helpers (never retain stale clinical numbers)
    # ------------------------------------------------------------------
    def _reset_registration_view(self, reason_text: str) -> None:
        self.last_registration_proposal = None
        self._reset_confirmation()
        _set_badge(self.reg_status_badge, "FAILED · LỖI ĐẦU VÀO", "ERROR")
        self.reg_metrics_label.setText("RMSE: N/A · Độ phủ (overlap): N/A · Tỷ lệ mơ hồ: N/A")
        self.reg_warning_label.setText("Không áp dụng ma trận biến đổi tự động (fail-closed).")
        self.reg_reasons_label.setText(_sanitize_text(reason_text, max_len=320))
        self._sync_apply_guard()

    def _reset_sites_view(self, summary_text: str) -> None:
        self.detected_sites = ()
        if hasattr(self.site_combo, "clear"):
            self.site_combo.clear()
        _set_badge(self.bone_status_badge, "FAILED · LỖI ĐẦU VÀO", "ERROR")
        self.site_summary_label.setText(_sanitize_text(summary_text, max_len=320))

    def _reset_bone_profile_view(self, warning_text: str) -> None:
        self.last_bone_profile = None
        _set_badge(self.bone_status_badge, "FAILED · LỖI ĐẦU VÀO", "ERROR")
        self.ridge_widths_label.setText("Bề rộng ngoài–trong: 1 mm: N/A · 3 mm: N/A · 5 mm: N/A")
        self.bone_height_label.setText("Chiều cao xương khả dụng tới cấu trúc nguy hiểm: N/A")
        self.misch_label.setText(f"Phân loại xương: {UNCALIBRATED_CBCT_LABEL_VI} (chưa phân tích).")
        self.bone_warnings_label.setText(_sanitize_text(warning_text, max_len=320))

    def _reset_waxup_view(self, badge_text: str, warning_text: str) -> None:
        self.last_waxup_proposal = None
        _set_badge(self.waxup_status_badge, badge_text, "ERROR")
        self.waxup_source_label.setText("Nguồn mẫu mão: chưa tạo")
        self.waxup_dims_label.setText("Kích thước (MD / BL / Cao): N/A")
        self.waxup_mode_label.setText("Chế độ phục hình & góc lệch trục: N/A")
        self.waxup_clearance_label.setText("Khoảng hở khớp cắn: N/A")
        self.waxup_warnings_label.setText(_sanitize_text(warning_text, max_len=320))

    def _reset_cross_section_view(self, readout_text: str) -> None:
        self.cross_sections = None
        self._canal_projections = ()
        self._station_implant = None
        self._station_canal_radius_mm = None
        self._station_safety_margin_mm = None
        self.last_station_event = None
        self._syncing_slider = True
        try:
            if hasattr(self.station_slider, "setRange"):
                self.station_slider.setRange(0, 0)
            if hasattr(self.station_slider, "setValue"):
                self.station_slider.setValue(0)
        finally:
            self._syncing_slider = False
        _set_badge(self.xsec_status_badge, "FAILED · LỖI CUNG HÀM", "ERROR")
        _set_enabled(self.station_slider, False)
        self.station_value_label.setText("Trạm s = N/A mm")
        self.orientation_label.setText("Tiếp tuyến (T): N/A · Hướng má (B): N/A · Đứng (V): N/A")
        self.cpr_warning_label.setText("")
        self.ian_readout_label.setText(_sanitize_text(readout_text, max_len=320))

    # ------------------------------------------------------------------
    # Button dispatch helpers (delegate to optional caller hooks)
    # ------------------------------------------------------------------
    def _handle_reg_run_click(self) -> Optional[GlobalRegProposal]:
        if self._disposed or self._on_run_registration is None:
            return None
        try:
            res = self._on_run_registration()
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("Registration hook failed: %s", type(exc).__name__)
            self._reset_registration_view(_sanitize_error_reason(exc, "Không thể chạy đăng ký tự động"))
            return None
        if isinstance(res, GlobalRegProposal):
            self.render_registration_proposal(res)
            return res
        self._reset_registration_view("Hook đăng ký không trả về GlobalRegProposal hợp lệ (fail-closed).")
        return None

    def _handle_detect_sites_click(self) -> Tuple[EdentulousSite, ...]:
        if self._disposed or self._on_detect_sites is None:
            return ()
        try:
            res = self._on_detect_sites()
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("Site detect hook failed: %s", type(exc).__name__)
            self._reset_sites_view(_sanitize_error_reason(exc, "Không thể phát hiện vùng mất răng"))
            return ()
        if isinstance(res, (tuple, list)) and all(isinstance(s, EdentulousSite) for s in res):
            self.render_edentulous_sites(tuple(res))
            return self.detected_sites
        self._reset_sites_view("Hook phát hiện vùng mất răng trả về dữ liệu không hợp lệ (fail-closed).")
        return ()

    def _handle_extract_click(self) -> Optional[VirtualExtractionResult]:
        if self._disposed or self._on_run_virtual_extraction is None:
            return None
        fdis = self.selected_extraction_fdi
        if not fdis:
            self.last_virtual_extraction = None
            self.extraction_status_label.setText("Chưa chọn răng tiên lượng xấu để xem trước nhổ ảo.")
            return None
        try:
            res = self._on_run_virtual_extraction(fdis)
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("Virtual extraction hook failed: %s", type(exc).__name__)
            self.last_virtual_extraction = None
            self.extraction_status_label.setText(_sanitize_error_reason(exc, "Không thể nhổ ảo"))
            return None
        if isinstance(res, VirtualExtractionResult):
            self.render_virtual_extraction(res)
            return res
        self.last_virtual_extraction = None
        self.extraction_status_label.setText("Hook nhổ ảo không trả về VirtualExtractionResult hợp lệ.")
        return None

    def _handle_bone_profile_click(self) -> Optional[BoneSiteProfile]:
        if self._disposed or self._on_run_bone_profile is None:
            return None
        try:
            res = self._on_run_bone_profile(self.get_selected_site())
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("Bone profile hook failed: %s", type(exc).__name__)
            self._reset_bone_profile_view(_sanitize_error_reason(exc, "Không thể phân tích xương"))
            return None
        if isinstance(res, BoneSiteProfile):
            self.render_bone_profile(res)
            return res
        self._reset_bone_profile_view("Hook phân tích xương không trả về BoneSiteProfile hợp lệ.")
        return None

    def _handle_waxup_run_click(self) -> Optional[VirtualWaxupProposal]:
        if self._disposed or self._on_run_waxup is None:
            return None
        mode = _combo_current_data(self.waxup_mode_combo, "parametric")
        try:
            res = self._on_run_waxup(mode, self.get_selected_site())
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("Waxup hook failed: %s", type(exc).__name__)
            self._reset_waxup_view(
                "FAILED · LỖI ĐẦU VÀO",
                _sanitize_error_reason(exc, "Không thể dựng mão sáp ảo"),
            )
            return None
        if isinstance(res, VirtualWaxupProposal):
            self.render_waxup_proposal(res)
            return res
        self._reset_waxup_view(
            "FAILED · LỖI ĐẦU VÀO",
            "Hook mão sáp ảo không trả về VirtualWaxupProposal hợp lệ.",
        )
        return None

    def _handle_proposals_run_click(self) -> Any:
        if self._disposed or self._on_run_proposals is None:
            return None
        mode = _combo_current_data(self.proposal_mode_combo, "single_site")
        try:
            res = self._on_run_proposals(mode, self.get_selected_site())
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("Proposal hook failed: %s", type(exc).__name__)
            self.last_single_report = None
            self.last_allonx_result = None
            self._clear_proposals(
                badge_text="FAILED · LỖI ĐẦU VÀO",
                tone="ERROR",
                explanation=_sanitize_error_reason(exc, "Không thể tạo đề xuất AI"),
            )
            return None
        if isinstance(res, AIImplantProposalReport):
            self.render_single_site_report(res)
            return res
        if isinstance(res, AllOnXResult):
            self.render_allonx_result(res)
            return res
        self.last_single_report = None
        self.last_allonx_result = None
        self._clear_proposals(
            badge_text="FAILED · KHÔNG CÓ ĐỀ XUẤT",
            tone="ERROR",
            explanation="Hook đề xuất AI không trả về báo cáo hợp lệ (fail-closed).",
        )
        return None

    # ------------------------------------------------------------------
    # Section 1: Auto-Registration (ivn.reg_global_init)
    # ------------------------------------------------------------------
    def run_auto_registration(
        self,
        source_points_lps: Any,
        target_points_lps: Any,
        *,
        occlusal_up_hint_lps: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> Optional[GlobalRegProposal]:
        """Run ``ivn.reg_global_init.global_init_rigid_icp`` and render diagnostics."""
        if self._disposed:
            return None
        try:
            proposal = global_init_rigid_icp(
                source_points_lps,
                target_points_lps,
                occlusal_up_hint_lps=occlusal_up_hint_lps,
                **kwargs,
            )
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("global_init_rigid_icp error: %s", type(exc).__name__)
            self._reset_registration_view(_sanitize_error_reason(exc, "Dữ liệu đăng ký không hợp lệ"))
            return None
        self.render_registration_proposal(proposal)
        return proposal

    def render_registration_proposal(self, proposal: GlobalRegProposal) -> None:
        """Render a validated ``GlobalRegProposal`` (never mutates active transforms)."""
        if self._disposed:
            return
        if not isinstance(proposal, GlobalRegProposal):
            raise TypeError("proposal phải là GlobalRegProposal.")
        self.last_registration_proposal = proposal

        status = proposal.consensus_status
        overlap_txt = (
            _fmt_num(float(proposal.inlier_fraction) * 100.0, 1, "%")
            if _is_finite_real(proposal.inlier_fraction)
            else "N/A"
        )
        ambig_txt = _fmt_num(proposal.ambiguity_ratio, 2)
        if proposal.ambiguity_ratio is None and status == STATUS_ESTIMATED:
            ambig_txt = "1 cực tiểu duy nhất"
        det_txt = (
            f"{float(proposal.det_rotation):+.6f}"
            if _is_finite_real(proposal.det_rotation)
            else "N/A"
        )

        self.reg_metrics_label.setText(
            f"RMSE (inlier): {_fmt_mm(proposal.inlier_rms_mm)} · "
            f"P95: {_fmt_mm(proposal.inlier_p95_mm)} · "
            f"Độ phủ (overlap): {overlap_txt} · "
            f"Tỷ lệ mơ hồ: {ambig_txt} · "
            f"Khởi tạo/cực tiểu: {proposal.n_starts_evaluated}/{proposal.n_distinct_basins} · "
            f"det(R): {det_txt}"
        )

        reasons_vi = " · ".join(_format_reg_reason_vi(r) for r in proposal.reasons) if proposal.reasons else "Không có cảnh báo."
        self.reg_reasons_label.setText(f"Chi tiết: {reasons_vi}")

        if status == STATUS_ESTIMATED:
            _set_badge(self.reg_status_badge, "ESTIMATED · CẦN BÁC SĨ XÁC NHẬN", "WARN")
            self.reg_warning_label.setText(
                "Kết quả đăng ký tự động là bản nháp (draft_auto) — bác sĩ cần kiểm tra chồng hình CBCT–IOS trước khi xác nhận."
            )
        elif status == STATUS_AMBIGUOUS_FAIL_CLOSED:
            self._reset_confirmation()
            self._sync_apply_guard()
            _set_badge(self.reg_status_badge, "AMBIGUOUS_FAIL_CLOSED · KHÓA AN TOÀN", "ERROR")
            self.reg_warning_label.setText(
                "CẢNH BÁO KHÓA AN TOÀN: Đăng ký tự động phát hiện nghiệm cạnh tranh mơ hồ "
                "(AMBIGUOUS_FAIL_CLOSED). Hệ thống từ chối trả về ma trận biến đổi — bác sĩ bắt buộc "
                "chấm 3 điểm mốc thủ công để xác minh!"
            )
        elif status == STATUS_FAILED:
            self._reset_confirmation()
            self._sync_apply_guard()
            _set_badge(self.reg_status_badge, "FAILED · KHÔNG ĐẠT", "ERROR")
            self.reg_warning_label.setText(
                "Đăng ký tự động không đạt tiêu chuẩn an toàn (FAILED) — ma trận biến đổi đã bị khóa."
            )
        else:
            self._reset_confirmation()
            self._sync_apply_guard()
            _set_badge(self.reg_status_badge, "UNKNOWN · KHÔNG XÁC ĐỊNH", "WARN")
            self.reg_warning_label.setText("Trạng thái đăng ký không thuộc tập hợp chuẩn — fail-closed.")

    # ------------------------------------------------------------------
    # Section 2: Edentulous sites, Virtual extraction & Bone profile
    # ------------------------------------------------------------------
    def run_site_detection(
        self,
        present_teeth: Mapping[int, Mapping[str, Any]],
        arch: str,
        *,
        arch_curve_lps_mm: Optional[np.ndarray] = None,
        min_gap_mm: float = 4.5,
    ) -> Tuple[EdentulousSite, ...]:
        """Call ``ivn.ai_bone_site_analyzer.detect_edentulous_sites`` and list missing FDI sites."""
        if self._disposed:
            return ()
        try:
            sites = detect_edentulous_sites(
                present_teeth,
                arch,
                arch_curve_lps_mm=arch_curve_lps_mm,
                min_gap_mm=min_gap_mm,
            )
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("detect_edentulous_sites error: %s", type(exc).__name__)
            self._reset_sites_view(_sanitize_error_reason(exc, "Không thể phát hiện vùng mất răng"))
            return ()
        self.render_edentulous_sites(sites)
        return sites

    def render_edentulous_sites(self, sites: Sequence[EdentulousSite]) -> None:
        if self._disposed:
            return
        site_tuple = tuple(sites)
        if not all(isinstance(s, EdentulousSite) for s in site_tuple):
            raise TypeError("sites phải chứa toàn bộ EdentulousSite hợp lệ.")
        self.detected_sites = site_tuple
        if hasattr(self.site_combo, "clear"):
            self.site_combo.clear()
        for site in self.detected_sites:
            fdi_txt = ", ".join(f"R{int(f)}" for f in site.missing_fdi if _is_exact_int(f))
            kind_vi = _SITE_KIND_VI.get(site.site_kind)
            kind_label = kind_vi if kind_vi is not None else _sanitize_text(site.site_kind, max_len=60)
            sid_label = _sanitize_text(site.site_id, max_len=60)
            label = f"{sid_label} · {fdi_txt} ({kind_label})"
            if hasattr(self.site_combo, "addItem"):
                self.site_combo.addItem(label, site.site_id)
        if not self.detected_sites:
            self.site_summary_label.setText("Không phát hiện vùng mất răng vượt ngưỡng.")
            _set_badge(self.bone_status_badge, "ESTIMATED · ĐỦ RĂNG", "OK")
        else:
            self._on_site_combo_changed()
            _set_badge(self.bone_status_badge, f"ESTIMATED · {len(self.detected_sites)} VÙNG", "WARN")

    def get_selected_site(self) -> Optional[EdentulousSite]:
        if not self.detected_sites:
            return None
        sid = _combo_current_data(self.site_combo, "")
        for site in self.detected_sites:
            if site.site_id == sid:
                return site
        return self.detected_sites[0]

    def _on_site_combo_changed(self) -> None:
        if self._disposed:
            return
        site = self.get_selected_site()
        if site is None:
            self.site_summary_label.setText("Chưa phát hiện vùng mất răng.")
            return
        fdi_txt = ", ".join(f"R{int(f)}" for f in site.missing_fdi if _is_exact_int(f))
        kind_vi = _SITE_KIND_VI.get(site.site_kind)
        kind_label = kind_vi if kind_vi is not None else _sanitize_text(site.site_kind, max_len=60)
        sid_label = _sanitize_text(site.site_id, max_len=60)
        conf_txt = (
            _fmt_num(float(site.confidence_0_1) * 100.0, 0, "%")
            if _is_finite_real(site.confidence_0_1)
            else "N/A"
        )
        self.site_summary_label.setText(
            f"Vùng chọn: {sid_label} · {fdi_txt} ({kind_label}) · "
            f"Khoảng MD: {_fmt_mm(site.mesial_distal_span_mm)} · "
            f"Độ tin cậy: {conf_txt} (draft_ai)"
        )

    def set_hopeless_teeth(self, fdi_to_label: Mapping[int, int]) -> None:
        """Populate per-FDI checkboxes for non-destructive virtual extraction preview."""
        if self._disposed:
            return
        self._hopeless_fdi_to_label = {}
        self._selected_extraction_fdi.clear()
        self.extraction_checkboxes.clear()
        _disconnect_connections(self._extraction_signal_connections)
        _clear_layout_widgets(self.extraction_layout, self._extraction_widgets)

        valid_pairs: List[Tuple[int, int]] = []
        for raw_fdi, raw_lbl in fdi_to_label.items():
            if not _is_exact_int(raw_fdi) or not _is_exact_int(raw_lbl):
                continue
            fdi = int(raw_fdi)
            lid = int(raw_lbl)
            if fdi <= 0 or lid <= 0:
                continue
            valid_pairs.append((fdi, lid))
        valid_pairs.sort(key=lambda pair: pair[0])

        for fdi, lid in valid_pairs:
            self._hopeless_fdi_to_label[fdi] = lid
            cb = self._make_checkbox(f"Nhổ ảo R{fdi}", f"dibixAIExtractFdi_{fdi}")
            _set_checked(cb, False)
            if hasattr(cb, "toggled"):
                self._connect_signal(
                    cb.toggled,
                    lambda checked=False, f=fdi: self._on_extraction_checkbox_toggled(f, bool(checked)),
                    extraction=True,
                )
            elif hasattr(cb, "clicked"):
                self._connect_signal(
                    cb.clicked,
                    lambda checked=False, f=fdi: self.toggle_hopeless_tooth(f, f not in self._selected_extraction_fdi),
                    extraction=True,
                )
            self.extraction_checkboxes[fdi] = cb
            self._extraction_widgets.append(cb)
            self.extraction_layout.addWidget(cb)
        self.extraction_layout.addStretch(1)
        self.extraction_status_label.setText(
            "Nhổ ảo: sẵn sàng — chọn răng tiên lượng xấu để xem trước (không phá hủy)."
            if self._hopeless_fdi_to_label
            else "Nhổ ảo: chưa có danh sách răng tiên lượng xấu."
        )

    def _on_extraction_checkbox_toggled(self, fdi: int, checked: bool) -> None:
        if self._syncing_extraction or self._disposed:
            return
        if checked:
            self._selected_extraction_fdi.add(int(fdi))
        else:
            self._selected_extraction_fdi.discard(int(fdi))
        self._update_extraction_selection_text()

    def toggle_hopeless_tooth(self, fdi: int, checked: bool) -> Tuple[int, ...]:
        """Programmatically toggle a hopeless FDI tooth for virtual extraction preview."""
        if self._disposed:
            return ()
        if not _is_exact_int(fdi):
            raise ValueError("Mã răng FDI phải là số nguyên (không nhận bool).")
        fdi_i = int(fdi)
        if fdi_i not in self._hopeless_fdi_to_label:
            raise ValueError(f"R{fdi_i} không nằm trong danh sách răng tiên lượng xấu đã nạp.")
        self._syncing_extraction = True
        try:
            if checked:
                self._selected_extraction_fdi.add(fdi_i)
            else:
                self._selected_extraction_fdi.discard(fdi_i)
            cb = self.extraction_checkboxes.get(fdi_i)
            if cb is not None:
                _set_checked(cb, bool(checked))
        finally:
            self._syncing_extraction = False
        self._update_extraction_selection_text()
        return self.selected_extraction_fdi

    def _update_extraction_selection_text(self) -> None:
        fdis = self.selected_extraction_fdi
        if not fdis:
            self.extraction_status_label.setText("Nhổ ảo: chưa chọn răng tiên lượng xấu.")
        else:
            names = ", ".join(f"R{f}" for f in fdis)
            self.extraction_status_label.setText(
                f"Nhổ ảo đang chọn (xem trước không phá hủy): {names}."
            )

    def run_virtual_extraction(
        self,
        label_volume: np.ndarray,
        extract_label_ids: Optional[Sequence[int]] = None,
        *,
        ios_vertices_mm: Optional[np.ndarray] = None,
        ios_faces: Optional[np.ndarray] = None,
        ios_vertex_labels: Optional[np.ndarray] = None,
        voxel_spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        affine_lps: Optional[np.ndarray] = None,
        arch: Optional[str] = None,
    ) -> Optional[VirtualExtractionResult]:
        """Call ``ivn.ai_bone_site_analyzer.apply_virtual_extraction`` non-destructively."""
        if self._disposed:
            return None
        if extract_label_ids is None:
            resolved_ids = [
                self._hopeless_fdi_to_label[f]
                for f in self.selected_extraction_fdi
                if f in self._hopeless_fdi_to_label
            ]
        else:
            if any(not _is_exact_int(x) for x in extract_label_ids):
                self.last_virtual_extraction = None
                self.extraction_status_label.setText("Danh sách nhãn nhổ ảo phải là số nguyên dương (không nhận bool).")
                return None
            resolved_ids = [int(x) for x in extract_label_ids]
        if not resolved_ids:
            self.last_virtual_extraction = None
            self.extraction_status_label.setText("Chưa chọn răng tiên lượng xấu để xem trước nhổ ảo.")
            return None
        try:
            result = apply_virtual_extraction(
                label_volume,
                resolved_ids,
                ios_vertices_mm=ios_vertices_mm,
                ios_faces=ios_faces,
                ios_vertex_labels=ios_vertex_labels,
                voxel_spacing_mm=voxel_spacing_mm,
                affine_lps=affine_lps,
                arch=arch,
            )
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("apply_virtual_extraction error: %s", type(exc).__name__)
            self.last_virtual_extraction = None
            self.extraction_status_label.setText(_sanitize_error_reason(exc, "Không thể chạy nhổ ảo"))
            return None
        self.render_virtual_extraction(result)
        return result

    def render_virtual_extraction(self, result: VirtualExtractionResult) -> None:
        if self._disposed:
            return
        if not isinstance(result, VirtualExtractionResult):
            raise TypeError("result phải là VirtualExtractionResult.")
        self.last_virtual_extraction = result
        ids_txt = ", ".join(str(i) for i in result.extracted_label_ids)
        sock_parts = [
            f"nhãn {sp.label_id} (sâu {_fmt_mm(sp.socket_depth_mm, 1)}, rộng cổ {_fmt_mm(sp.crestal_width_mm, 1)})"
            for sp in result.socket_profiles
        ]
        ios_note = ""
        if result.removed_ios_face_count or result.removed_ios_vertex_count:
            ios_note = f" · Đã ẩn xem trước {result.removed_ios_face_count} mặt IOS"
        self.extraction_status_label.setText(
            f"Xem trước nhổ ảo không phá hủy (Bản nháp AI — giữ nguyên dữ liệu gốc): "
            f"nhãn [{ids_txt}] · {'; '.join(sock_parts)}{ios_note}"
        )

    def run_bone_profile(
        self,
        hu_volume: np.ndarray,
        affine_lps: np.ndarray,
        site_center_lps_mm: Sequence[float],
        arch_tangent_lps: Sequence[float],
        buccal_normal_lps: Sequence[float],
        occlusal_normal_lps: Sequence[float],
        *,
        bone_mask: Optional[np.ndarray] = None,
        hazard_points_lps: Optional[np.ndarray] = None,
        hu_calibrated: bool = False,
        **kwargs: Any,
    ) -> Optional[BoneSiteProfile]:
        """Call ``ivn.ai_bone_site_analyzer.analyze_site_bone_profile`` with strict F06 gating."""
        if self._disposed:
            return None
        try:
            profile = analyze_site_bone_profile(
                hu_volume,
                affine_lps,
                site_center_lps_mm,
                arch_tangent_lps,
                buccal_normal_lps,
                occlusal_normal_lps,
                bone_mask=bone_mask,
                hazard_points_lps=hazard_points_lps,
                hu_calibrated=bool(hu_calibrated),
                **kwargs,
            )
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("analyze_site_bone_profile error: %s", type(exc).__name__)
            self._reset_bone_profile_view(_sanitize_error_reason(exc, "Không thể phân tích xương"))
            return None
        self.render_bone_profile(profile)
        return profile

    def render_bone_profile(self, profile: BoneSiteProfile) -> None:
        """Render bone morphology and strictly enforce zero F06 claim when uncalibrated."""
        if self._disposed:
            return
        if not isinstance(profile, BoneSiteProfile):
            raise TypeError("profile phải là BoneSiteProfile.")
        self.last_bone_profile = profile

        w1 = _fmt_mm(profile.ridge_widths_mm.get("1mm"))
        w3 = _fmt_mm(profile.ridge_widths_mm.get("3mm"))
        w5 = _fmt_mm(profile.ridge_widths_mm.get("5mm"))
        self.ridge_widths_label.setText(
            f"Bề rộng ngoài–trong (dưới mào xương): 1 mm: {w1} · 3 mm: {w3} · 5 mm: {w5}"
        )

        haz_flag = "bị giới hạn bởi cấu trúc nguy hiểm" if profile.hazard_limited else "chưa chạm cấu trúc nguy hiểm"
        self.bone_height_label.setText(
            f"Chiều cao xương khả dụng: {_fmt_mm(profile.available_bone_height_mm)} "
            f"(tổng {_fmt_mm(profile.total_bone_height_mm)}, {haz_flag}, "
            f"cách nguy hiểm {_fmt_mm(profile.min_hazard_distance_mm)}, "
            f"lề an toàn {_fmt_mm(profile.hazard_safety_margin_mm)})"
        )

        # Strict F06 guard: require exact bool True; NEVER emit Misch D1-D4 or HU claims otherwise!
        is_calibrated = profile.hu_calibrated is True
        if (not is_calibrated) or profile.misch_class == NON_CALIBRATED_MISCH_CLASS:
            self.misch_label.setText(
                f"Phân loại xương: {UNCALIBRATED_CBCT_LABEL_VI} — không quy đổi thang mật độ (F06)."
            )
            _set_badge(self.bone_status_badge, "ESTIMATED · CHƯA HIỆU CHUẨN", "WARN")
        elif profile.misch_class == "UNVERIFIED" and profile.trabecular_sample_count > 0:
            self.misch_label.setText("Số đo hình thái ESTIMATED · Không phân loại mật độ xương (F06).")
            _set_badge(self.bone_status_badge, "ESTIMATED · CHƯA PHÂN LOẠI", "WARN")
        elif profile.misch_class in ("D1", "D2", "D3", "D4"):
            self.misch_label.setText(
                f"Phân loại xương (CT đã hiệu chuẩn — ESTIMATED): Misch {profile.misch_class} "
                "(cần bác sĩ xác nhận trước khi lập kế hoạch tải lực)."
            )
            _set_badge(self.bone_status_badge, f"ESTIMATED · MISCH {profile.misch_class}", "WARN")
        else:
            self.misch_label.setText(f"Phân loại xương: {INSUFFICIENT_BONE_SAMPLES_VI}.")
            _set_badge(self.bone_status_badge, "UNKNOWN · THIẾU MẪU XƯƠNG", "WARN")

        warns: List[str] = []
        if profile.fov_truncated:
            warns.append("Cảnh báo: tia khảo sát xương chạm biên FOV.")
        for w in profile.warnings_vi:
            cleaned = _sanitize_text(w, max_len=200)
            if not cleaned or cleaned == REDACTED_TOKEN:
                continue
            if not is_calibrated and _has_uncalibrated_f06_claim(w):
                continue
            if not is_calibrated and _has_uncalibrated_f06_claim(cleaned):
                continue
            warns.append(cleaned)
        self.bone_warnings_label.setText(" · ".join(warns))

    # ------------------------------------------------------------------
    # Section 3: Virtual Wax-Up & Screw-Exit (ivn.ai_virtual_waxup)
    # ------------------------------------------------------------------
    def run_virtual_waxup(
        self,
        fdi: int,
        site_center_lps_mm: Sequence[float],
        arch_tangent_lps: Sequence[float],
        buccal_normal_lps: Sequence[float],
        occlusal_normal_lps: Sequence[float],
        *,
        mode: Optional[str] = None,
        contralateral_mesh: Optional[Tuple[Any, Any]] = None,
        plane_origin_lps_mm: Any = None,
        plane_normal_lps: Any = None,
        bone_axis_lps: Any = None,
        mesiodistal_span_mm: Optional[float] = None,
        buccolingual_width_mm: Optional[float] = None,
        available_height_mm: Optional[float] = None,
        antagonist_points_lps_mm: Any = None,
        mesial_points_lps_mm: Any = None,
        distal_points_lps_mm: Any = None,
        **kwargs: Any,
    ) -> Optional[VirtualWaxupProposal]:
        """Call ``ivn.ai_virtual_waxup.propose_virtual_waxup`` in parametric or mirror mode."""
        if self._disposed:
            return None
        chosen_mode = _combo_current_data(self.waxup_mode_combo, "parametric") if mode is None else str(mode)
        if chosen_mode not in _VALID_WAXUP_MODES:
            raise ValueError("mode phải là 'parametric' hoặc 'contralateral_mirror'.")
        if mode is not None:
            _combo_set_data(self.waxup_mode_combo, chosen_mode)

        if chosen_mode == "contralateral_mirror" and (
            contralateral_mesh is None or plane_origin_lps_mm is None or plane_normal_lps is None
        ):
            self._reset_waxup_view(
                "FAILED · THIẾU DỮ LIỆU ĐỐI XỨNG",
                "Chế độ đối xứng bên đối diện yêu cầu đủ lưới răng đối diện và mặt phẳng đối xứng.",
            )
            return None

        use_mesh = contralateral_mesh if chosen_mode == "contralateral_mirror" else None
        use_origin = plane_origin_lps_mm if chosen_mode == "contralateral_mirror" else None
        use_normal = plane_normal_lps if chosen_mode == "contralateral_mirror" else None

        try:
            proposal = propose_virtual_waxup(
                fdi,
                site_center_lps_mm,
                arch_tangent_lps,
                buccal_normal_lps,
                occlusal_normal_lps,
                contralateral_mesh=use_mesh,
                plane_origin_lps_mm=use_origin,
                plane_normal_lps=use_normal,
                bone_axis_lps=bone_axis_lps,
                mesiodistal_span_mm=mesiodistal_span_mm,
                buccolingual_width_mm=buccolingual_width_mm,
                available_height_mm=available_height_mm,
                antagonist_points_lps_mm=antagonist_points_lps_mm,
                mesial_points_lps_mm=mesial_points_lps_mm,
                distal_points_lps_mm=distal_points_lps_mm,
                **kwargs,
            )
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("propose_virtual_waxup error: %s", type(exc).__name__)
            self._reset_waxup_view(
                "FAILED · LỖI ĐẦU VÀO",
                _sanitize_error_reason(exc, "Không thể dựng mão sáp ảo"),
            )
            return None
        self.render_waxup_proposal(proposal)
        return proposal

    def render_waxup_proposal(self, proposal: VirtualWaxupProposal) -> None:
        if self._disposed:
            return
        if not isinstance(proposal, VirtualWaxupProposal):
            raise TypeError("proposal phải là VirtualWaxupProposal.")
        self.last_waxup_proposal = proposal
        src_vi = _WAXUP_SOURCE_VI.get(proposal.source)
        src_label = src_vi if src_vi is not None else _sanitize_text(proposal.source, max_len=60)
        mode_vi = _RESTORATION_MODE_VI.get(proposal.restoration_mode)
        mode_label = mode_vi if mode_vi is not None else _sanitize_text(proposal.restoration_mode, max_len=60)

        preset_src = getattr(proposal, "crown_size_preset_source", None)
        preset_note = f" · kiểm kích thước: {preset_src}" if preset_src == "bsr_observed" else ""
        self.waxup_source_label.setText(f"R{proposal.fdi} · Nguồn: {src_label} (draft_ai{preset_note})")
        self.waxup_dims_label.setText(
            f"MD: {_fmt_mm(proposal.md_width_mm)} · BL: {_fmt_mm(proposal.bl_width_mm)} · "
            f"Cao mão: {_fmt_mm(proposal.crown_height_mm)} · "
            f"Thể tích kín: {_fmt_num(proposal.signed_volume_mm3, 1, ' mm³')}"
        )
        self.waxup_mode_label.setText(
            f"Phục hình: {mode_label} · Góc lệch trục xương–phục hình: {_fmt_num(proposal.angulation_vs_bone_deg, 1, '°')}"
        )
        occ_txt = (
            _fmt_mm(proposal.occlusal_clearance_mm)
            if proposal.occlusal_clearance_mm is not None
            else "Chưa có dữ liệu răng đối diện"
        )
        self.waxup_clearance_label.setText(f"Khoảng hở khớp cắn: {occ_txt}")
        warns = [_sanitize_text(w, max_len=200) for w in proposal.warnings_vi if w]
        self.waxup_warnings_label.setText(" · ".join(w for w in warns if w))

        tone = "WARN" if proposal.restoration_mode != "straight_screw_retained" else "OK"
        badge_txt = (
            "ESTIMATED · CẦN TRỤ TÙY CHỈNH"
            if proposal.restoration_mode == "cement_or_custom_abutment_required"
            else (
                "ESTIMATED · ASC ≤25°"
                if proposal.restoration_mode == "angulated_screw_channel_asc"
                else "ESTIMATED · STRAIGHT ≤5°"
            )
        )
        _set_badge(self.waxup_status_badge, badge_txt, tone)

    # ------------------------------------------------------------------
    # Section 4: AI Implant Top-3 / All-on-X MUA Proposal Selector
    # ------------------------------------------------------------------
    def _clear_proposals(self, *, badge_text: str, tone: str, explanation: str) -> None:
        self.draft_proposals = ()
        self.selected_proposal = None
        self._reset_confirmation()
        _set_badge(self.proposal_status_badge, badge_text, tone)
        self.proposal_explanation_label.setText(_sanitize_text(explanation, max_len=360))
        self.selected_proposal_label.setText("Đang chọn: Chưa chọn đề xuất nháp.")
        for card in self.proposal_cards:
            rank = card["rank"]
            card["frame"].setStyleSheet(_PROPOSAL_CARD_QSS)
            _set_badge(card["badge"], f"#{rank} · Trống", "NEUTRAL")
            card["title_label"].setText(f"Phương án #{rank}")
            card["metrics_label"].setText("Không có phương án khả thi.")
            card["detail_label"].setText("")
            _set_enabled(card["select_btn"], False)
        self._sync_apply_guard()

    def _populate_proposal_cards(
        self,
        proposals: Sequence[AIStudioDraftProposal],
        *,
        badge_text: str,
        tone: str,
        explanation: str,
    ) -> None:
        # Enforce strict draft governance and unique ranks on every rendered proposal
        safe_items: List[AIStudioDraftProposal] = []
        seen_ranks: set[int] = set()
        for p in proposals[:_MAX_PROPOSAL_CARDS]:
            if self._proposal_is_valid_draft(p) and p.rank not in seen_ranks:
                seen_ranks.add(p.rank)
                safe_items.append(p)
        safe_list = tuple(safe_items)
        if not safe_list:
            self._clear_proposals(
                badge_text="UNKNOWN · KHÓA AN TOÀN",
                tone="ERROR",
                explanation="Không có đề xuất nháp hợp lệ đạt kiểm định quản trị (fail-closed).",
            )
            return

        self.draft_proposals = safe_list
        self.selected_proposal = None
        self._reset_confirmation()
        _set_badge(self.proposal_status_badge, badge_text, tone)
        self.proposal_explanation_label.setText(_sanitize_text(explanation, max_len=360))

        for idx, card in enumerate(self.proposal_cards):
            rank = card["rank"]
            prop = self.draft_proposals[idx] if idx < len(self.draft_proposals) else None
            card["frame"].setStyleSheet(_PROPOSAL_CARD_QSS)
            if prop is None:
                _set_badge(card["badge"], f"#{rank} · Trống", "NEUTRAL")
                card["title_label"].setText(f"Phương án #{rank}")
                card["metrics_label"].setText("Không có thêm ứng viên đạt ngưỡng.")
                card["detail_label"].setText("")
                _set_enabled(card["select_btn"], False)
                continue

            if prop.proposal_kind == "single_implant":
                m = prop.metrics
                _set_badge(card["badge"], f"#{prop.rank} · SAFE_ESTIMATED", "OK")
                card["title_label"].setText(_sanitize_text(prop.title_vi, max_len=140))
                card["metrics_label"].setText(
                    f"Điểm: {_fmt_num(m.get('composite_score'), 3)} · "
                    f"Góc PH: {_fmt_num(m.get('prosthetic_angle_deg'), 1, '°')} · "
                    f"Lệch cổ: {_fmt_mm(m.get('platform_offset_mm'))}\n"
                    f"Ống TK: {_fmt_mm(m.get('canal_clearance_mm'))} · "
                    f"Xoang: {_fmt_mm(m.get('sinus_clearance_mm'))} · "
                    f"Chân R: {_fmt_mm(m.get('adjacent_root_clearance_mm'))}\n"
                    f"Vách xương (B/L/Min): {_fmt_mm(m.get('buccal_wall_mm'))} / "
                    f"{_fmt_mm(m.get('lingual_wall_mm'))} / {_fmt_mm(m.get('min_bone_wall_mm'))}"
                )
            else:
                m = prop.metrics
                mua_list = m.get("mua_angles_deg") or ()
                mua_txt = "/".join(_fmt_num(a, 0, "°") for a in mua_list) if mua_list else "N/A"
                _set_badge(card["badge"], f"#{prop.rank} · FEASIBLE", "OK")
                card["title_label"].setText(_sanitize_text(prop.title_vi, max_len=140))
                card["metrics_label"].setText(
                    f"Điểm: {_fmt_num(m.get('score'), 3)} · MUA: {mua_txt}\n"
                    f"AP-spread: {_fmt_mm(m.get('ap_spread_mm'))} · "
                    f"Cantilever max: {_fmt_mm(m.get('max_cantilever_mm'))} "
                    f"(tỷ lệ {_fmt_num(m.get('cantilever_ap_ratio'), 2)})\n"
                    f"Cách nguy hiểm min: {_fmt_mm(m.get('min_hazard_clearance_mm'))} · "
                    f"Liên trụ min: {_fmt_mm(m.get('min_inter_implant_mm'))} · "
                    f"Lệch MUA max: {_fmt_num(m.get('max_mua_divergence_deg'), 1, '°')}"
                )
            card["detail_label"].setText(f"[Bản nháp AI] {_sanitize_text(prop.summary_vi, max_len=280)}")
            _set_enabled(card["select_btn"], True)

        # Pre-select rank #1 for read-only inspection (NEVER checks confirmation box!)
        self.select_proposal(self.draft_proposals[0].rank)

    def run_single_site_proposals(self, **kwargs: Any) -> Optional[AIImplantProposalReport]:
        """Call ``ivn.ai_implant_proposer.propose_implant_placements`` and show Top-3 draft cards."""
        if self._disposed:
            return None
        _combo_set_data(self.proposal_mode_combo, "single_site")
        try:
            report = propose_implant_placements(**kwargs)
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("propose_implant_placements error: %s", type(exc).__name__)
            self.last_single_report = None
            self.last_allonx_result = None
            self._clear_proposals(
                badge_text="FAILED · LỖI ĐẦU VÀO",
                tone="ERROR",
                explanation=_sanitize_error_reason(exc, "Không thể chạy đề xuất implant đơn lẻ"),
            )
            return None
        self.render_single_site_report(report)
        return report

    def render_single_site_report(self, report: AIImplantProposalReport) -> None:
        if self._disposed:
            return
        if not isinstance(report, AIImplantProposalReport):
            raise TypeError("report phải là AIImplantProposalReport.")
        self.last_single_report = report
        self.last_allonx_result = None

        safe_status = report.status if report.status in _VALID_SINGLE_REPORT_STATUSES else "UNKNOWN"
        governance_ok = (
            report.review_status == "draft_ai"
            and report.requires_doctor_confirmation is True
            and report.approval_implied is False
            and report.f06_compliant is True
        )
        if not governance_ok:
            self._clear_proposals(
                badge_text="BLOCKED · QUẢN TRỊ KHÔNG HỢP LỆ",
                tone="ERROR",
                explanation="Báo cáo không đáp ứng điều kiện quản trị draft_ai/F06 — đã khóa an toàn.",
            )
            return

        if safe_status != "ESTIMATED" or not report.candidates:
            blocked_txt = "; ".join(_sanitize_text(r, max_len=120) for r in report.blocked_summary[:5])
            expl = f"KHÔNG CÓ ỨNG VIÊN AN TOÀN ({safe_status}): {_sanitize_text(report.summary_vi, max_len=220)}"
            if blocked_txt:
                expl += f" · Lý do chặn: {blocked_txt}"
            self._clear_proposals(
                badge_text=f"{safe_status} · KHÓA AN TOÀN",
                tone="ERROR",
                explanation=expl,
            )
            return

        valid_cands = [c for c in report.candidates[:_MAX_PROPOSAL_CARDS] if _is_valid_single_candidate(c)]
        if not valid_cands:
            self._clear_proposals(
                badge_text="UNKNOWN · KHÓA AN TOÀN",
                tone="ERROR",
                explanation="Không có ứng viên SAFE_ESTIMATED hợp lệ đạt kiểm định quản trị (fail-closed).",
            )
            return
        wrapped = [_build_single_draft_proposal(c) for c in valid_cands]
        jaw_label = report.jaw if report.jaw in _VALID_ARCH_NAMES else _sanitize_text(report.jaw, max_len=20)
        self._populate_proposal_cards(
            wrapped,
            badge_text=f"ESTIMATED · {len(wrapped)} BẢN NHÁP",
            tone="WARN",
            explanation=(
                f"R{report.site_fdi} ({jaw_label}): {_sanitize_text(report.summary_vi, max_len=240)} "
                f"(đã xét {report.evaluated_candidate_count}, an toàn {report.safe_candidate_count}, "
                f"bị chặn {report.blocked_candidate_count})."
            ),
        )

    def run_allonx_proposals(self, request: AllOnXRequest) -> Optional[AllOnXResult]:
        """Call ``ivn.ai_allonx_optimizer.propose_allonx_plans`` and show Top-3 MUA cards."""
        if self._disposed:
            return None
        if isinstance(request, AllOnXRequest):
            _combo_set_data(self.proposal_mode_combo, request.protocol)
        try:
            result = propose_allonx_plans(request)
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("propose_allonx_plans error: %s", type(exc).__name__)
            self.last_allonx_result = None
            self.last_single_report = None
            self._clear_proposals(
                badge_text="FAILED · LỖI ĐẦU VÀO",
                tone="ERROR",
                explanation=_sanitize_error_reason(exc, "Không thể chạy tối ưu All-on-X MUA"),
            )
            return None
        self.render_allonx_result(result)
        return result

    def render_allonx_result(self, result: AllOnXResult) -> None:
        if self._disposed:
            return
        if not isinstance(result, AllOnXResult):
            raise TypeError("result phải là AllOnXResult.")
        self.last_allonx_result = result
        self.last_single_report = None

        governance_ok = (
            result.protocol in _VALID_ALLONX_PROTOCOLS
            and result.draft_ai is True
            and result.clinician_approval_required is True
            and result.evidence_tier == "ESTIMATED"
            and result.phi_free is True
        )
        if not governance_ok:
            self._clear_proposals(
                badge_text="BLOCKED · QUẢN TRỊ KHÔNG HỢP LỆ",
                tone="ERROR",
                explanation="Kết quả All-on-X không đáp ứng điều kiện quản trị draft_ai/ESTIMATED — đã khóa an toàn.",
            )
            return

        proto_lbl = "All-on-4" if result.protocol == "all_on_4" else "All-on-6"
        if result.status != "FEASIBLE" or not result.proposals:
            expl = (
                f"KHÔNG KHẢ THI (INFEASIBLE) · {proto_lbl}: "
                f"{_sanitize_text(result.reason_vi, max_len=240)} "
                f"(đã xét {result.evaluated_candidates}, khả thi {result.feasible_candidates}). "
                "Hệ thống khóa nút áp dụng — cần bác sĩ điều chỉnh kế hoạch hoặc ghép xương."
            )
            self._clear_proposals(
                badge_text="INFEASIBLE · KHÓA AN TOÀN",
                tone="ERROR",
                explanation=expl,
            )
            return

        valid_plans = [p for p in result.proposals[:_MAX_PROPOSAL_CARDS] if _is_valid_allonx_plan(p)]
        if not valid_plans:
            self._clear_proposals(
                badge_text="INFEASIBLE · KHÓA AN TOÀN",
                tone="ERROR",
                explanation=f"Không có phương án {proto_lbl} đạt đủ kiểm định QC/quản trị (fail-closed).",
            )
            return
        wrapped = [_build_allonx_draft_proposal(p) for p in valid_plans]
        arch_label = result.arch if result.arch in _VALID_ARCH_NAMES else _sanitize_text(result.arch, max_len=20)
        self._populate_proposal_cards(
            wrapped,
            badge_text=f"FEASIBLE · {len(wrapped)} BẢN NHÁP MUA",
            tone="WARN",
            explanation=(
                f"{proto_lbl} ({arch_label}): {_sanitize_text(result.reason_vi, max_len=220)} "
                f"(đã xét {result.evaluated_candidates}, khả thi {result.feasible_candidates})."
            ),
        )

    def select_proposal(self, rank: int) -> Optional[AIStudioDraftProposal]:
        """Select a Top-3 draft proposal for inspection without mutating external state."""
        if self._disposed:
            return None
        if not _is_exact_int(rank):
            return None
        rank_i = int(rank)
        match = next((p for p in self.draft_proposals if p.rank == rank_i), None)
        if match is None:
            return None
        self.selected_proposal = match
        # Always clear confirmation checkbox when switching proposal rank!
        self._reset_confirmation()

        for card in self.proposal_cards:
            is_sel = card["rank"] == match.rank
            card["frame"].setStyleSheet(
                _PROPOSAL_CARD_SELECTED_QSS if is_sel else _PROPOSAL_CARD_QSS
            )
        safe_title = _sanitize_text(match.title_vi, max_len=140)
        self.selected_proposal_label.setText(
            f"Đang chọn: {safe_title} · [{DRAFT_AI_BADGE_VI}] (chưa áp dụng — cần xác nhận bác sĩ)"
        )
        self._sync_apply_guard()
        return match

    def apply_proposal(self) -> bool:
        """Invoke ONLY ``on_apply_proposal(selected_proposal)`` if all 5 safety guards hold."""
        if not self._can_apply_proposal():
            if not self._disposed:
                if self.is_read_only_locked:
                    self.apply_status_label.setText("Đã chặn: đang ở chế độ chỉ đọc (tư vấn/xem trước).")
                elif not (
                    self._proposal_is_valid_draft(self.selected_proposal)
                    and any(p is self.selected_proposal for p in self.draft_proposals)
                ):
                    self.apply_status_label.setText("Đã chặn: chưa chọn đề xuất bản nháp khả thi.")
                elif not _read_checked(self.confirm_checkbox):
                    self.apply_status_label.setText("Đã chặn: bác sĩ cần tích ô xác nhận trước khi áp dụng.")
                else:
                    self.apply_status_label.setText("Đã chặn: chưa gắn callback áp dụng từ bác sĩ.")
            return False

        proposal = self.selected_proposal
        callback = self._on_apply_proposal
        assert proposal is not None and callable(callback)
        # Consume explicit confirmation before calling callback (prevents double-apply).
        self._reset_confirmation()
        self._sync_apply_guard()
        try:
            callback(proposal)
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("on_apply_proposal callback failed: %s", type(exc).__name__)
            if not self._disposed:
                self.apply_status_label.setText(_sanitize_error_reason(exc, "Callback áp dụng thất bại"))
            return False

        self.apply_count += 1
        if not self._disposed:
            safe_title = _sanitize_text(proposal.title_vi, max_len=140)
            self.apply_status_label.setText(
                f"Đã chuyển {safe_title} (draft_ai) tới callback xác nhận của bác sĩ."
            )
        return True

    # ------------------------------------------------------------------
    # Section 5: Panoramic 1 mm Cross-Section Slider & IAN Offset Readout
    # ------------------------------------------------------------------
    def load_cross_section_arch(
        self,
        *,
        control_points_lps: Any = None,
        teeth_points_lps: Any = None,
        occlusal_up_lps: Any = None,
        step_mm: float = 1.0,
        width_mm: float = 20.0,
        height_mm: float = 25.0,
        canal_polylines_lps: Optional[Sequence[Any]] = None,
        canal_radius_mm: Optional[float] = None,
        safety_margin_mm: Optional[float] = None,
        polyline_ids: Optional[Sequence[str]] = None,
        implant: Optional[ImplantPlan] = None,
    ) -> Optional[CrossSectionSet]:
        """Build a 1 mm panoramic cross-section set using ``ivn.arch_cross_section``."""
        if self._disposed:
            return None
        try:
            arch = fit_dental_arch_curve(
                control_points_lps=control_points_lps,
                teeth_points_lps=teeth_points_lps,
                occlusal_up_lps=occlusal_up_lps,
            )
            xsec = generate_cross_section_planes(
                arch,
                step_mm=step_mm,
                width_mm=width_mm,
                height_mm=height_mm,
            )
            canal_projs: Tuple[Tuple[PolylineCrossSectionProjection, ...], ...] = ()
            if canal_polylines_lps:
                canal_projs = project_polylines_to_cross_sections(
                    canal_polylines_lps,
                    xsec,
                    canal_radius_mm=canal_radius_mm,
                    safety_margin_mm=safety_margin_mm,
                    polyline_ids=polyline_ids,
                )
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("arch_cross_section error: %s", type(exc).__name__)
            self._reset_cross_section_view(_sanitize_error_reason(exc, "Không thể tạo lát cắt cung hàm"))
            return None

        self.attach_cross_sections(
            xsec,
            canal_projections=canal_projs,
            implant=implant,
            canal_radius_mm=canal_radius_mm,
            safety_margin_mm=safety_margin_mm,
        )
        return xsec

    def attach_cross_sections(
        self,
        cross_sections: CrossSectionSet,
        *,
        canal_projections: Tuple[Tuple[PolylineCrossSectionProjection, ...], ...] = (),
        implant: Optional[ImplantPlan] = None,
        canal_radius_mm: Optional[float] = None,
        safety_margin_mm: Optional[float] = None,
    ) -> None:
        if self._disposed:
            return
        if not isinstance(cross_sections, CrossSectionSet) or not cross_sections.planes:
            raise ValueError("cross_sections phải là CrossSectionSet hợp lệ có ít nhất 1 mặt phẳng.")
        projs_tuple = tuple(canal_projections or ())
        if projs_tuple and len(projs_tuple) != len(cross_sections.planes):
            raise ValueError("Số phần tử canal_projections phải khớp số mặt phẳng trong cross_sections.")
        self.cross_sections = cross_sections
        self._canal_projections = projs_tuple
        self._station_implant = implant
        self._station_canal_radius_mm = canal_radius_mm
        self._station_safety_margin_mm = safety_margin_mm

        max_idx = len(cross_sections.planes) - 1
        self._syncing_slider = True
        try:
            if hasattr(self.station_slider, "setRange"):
                self.station_slider.setRange(0, max_idx)
            if hasattr(self.station_slider, "setSingleStep"):
                self.station_slider.setSingleStep(1)
            if hasattr(self.station_slider, "setValue"):
                self.station_slider.setValue(0)
        finally:
            self._syncing_slider = False
        _set_enabled(self.station_slider, max_idx >= 0)

        warns = list(cross_sections.cpr_distortion_warnings)
        if cross_sections.caustic_foldover_risk:
            warns.insert(0, "Cảnh báo gập/caustic mặt cắt CPR tại vùng cong gắt!")
        self.cpr_warning_label.setText(" · ".join(_sanitize_text(w, max_len=180) for w in warns if w))
        _set_badge(self.xsec_status_badge, f"ESTIMATED · {len(cross_sections.planes)} LÁT ({cross_sections.step_mm:.1f} mm)", "WARN")
        self._activate_plane_index(0)

    def _on_slider_value_changed(self, value: int) -> None:
        if self._syncing_slider or self._disposed or self.cross_sections is None:
            return
        if not _is_exact_int(value):
            return
        self._activate_plane_index(int(value))

    def set_station_s_mm(self, s_mm: float) -> Optional[CrossSectionStationEvent]:
        """Scrub to the cross-section plane closest to arc-length ``s_mm`` (1 mm grid)."""
        if self._disposed or self.cross_sections is None or not self.cross_sections.planes:
            return None
        if not _is_finite_real(s_mm):
            raise ValueError("s_mm phải là số thực hữu hạn (không nhận bool).")
        target = float(s_mm)
        planes = self.cross_sections.planes
        best_idx = min(range(len(planes)), key=lambda i: abs(planes[i].s_mm - target))
        self._syncing_slider = True
        try:
            if hasattr(self.station_slider, "setValue"):
                self.station_slider.setValue(best_idx)
        finally:
            self._syncing_slider = False
        return self._activate_plane_index(best_idx)

    def _activate_plane_index(self, plane_index: int) -> Optional[CrossSectionStationEvent]:
        if self._disposed or self.cross_sections is None or not self.cross_sections.planes:
            return None
        if not _is_exact_int(plane_index):
            return None
        planes = self.cross_sections.planes
        idx = max(0, min(len(planes) - 1, int(plane_index)))
        plane = planes[idx]

        # ``project_polylines_to_cross_sections`` returns per-plane tuples: [plane_idx][poly_idx].
        plane_projs: List[PolylineCrossSectionProjection] = (
            list(self._canal_projections[idx])
            if idx < len(self._canal_projections)
            else []
        )

        hits = [h for p in plane_projs for h in p.hits]
        min_ian_dist: Optional[float] = None
        closest_hit: Optional[Any] = None
        for h in hits:
            if (
                h.is_coplanar_segment
                and h.coplanar_start_uv_mm is not None
                and h.coplanar_end_uv_mm is not None
            ):
                d_hit = _point_to_segment_2d(
                    0.0,
                    0.0,
                    float(h.coplanar_start_uv_mm[0]),
                    float(h.coplanar_start_uv_mm[1]),
                    float(h.coplanar_end_uv_mm[0]),
                    float(h.coplanar_end_uv_mm[1]),
                )
            else:
                d_hit = math.hypot(float(h.u_buccal_mm), float(h.v_vertical_mm))
            if min_ian_dist is None or d_hit < min_ian_dist:
                min_ian_dist = d_hit
                closest_hit = h

        imp_proj: Optional[ImplantCrossSectionProjection] = None
        ian_clr_imp: Optional[float] = None
        ian_ctr_imp: Optional[float] = None
        if self._station_implant is not None:
            try:
                imp_proj = project_implant_to_cross_section(
                    self._station_implant,
                    plane,
                    canal_projections=plane_projs if plane_projs else None,
                    canal_radius_mm=self._station_canal_radius_mm,
                    safety_margin_mm=self._station_safety_margin_mm,
                )
                ian_clr_imp = imp_proj.min_canal_surface_clearance_2d_mm
                ian_ctr_imp = imp_proj.min_canal_center_distance_2d_mm
            except _ENGINE_ERRORS as exc:
                _LOGGER.warning("project_implant_to_cross_section error: %s", type(exc).__name__)

        event = CrossSectionStationEvent(
            plane_index=idx,
            s_mm=float(plane.s_mm),
            total_planes=len(planes),
            plane=plane,
            tangent_lps=tuple(float(v) for v in plane.tangent_lps),
            buccal_lps=tuple(float(v) for v in plane.u_axis_lps),
            occlusal_lps=tuple(float(v) for v in plane.v_axis_lps),
            hit_count=len(hits),
            min_ian_distance_mm=min_ian_dist,
            ian_clearance_to_implant_mm=ian_clr_imp,
            ian_center_distance_to_implant_mm=ian_ctr_imp,
            implant_projection=imp_proj,
            f06_intensity_note=F06_INTENSITY_NOTE,
        )
        self.last_station_event = event

        self.station_value_label.setText(f"Trạm s = {plane.s_mm:.1f} mm (Lát {idx + 1}/{len(planes)})")
        self.orientation_label.setText(
            f"Tiếp tuyến (T): {_fmt_vec3(event.tangent_lps)} · "
            f"Hướng má (B): {_fmt_vec3(event.buccal_lps)} · "
            f"Đứng (V): {_fmt_vec3(event.occlusal_lps)}"
        )

        if not self._canal_projections:
            self.ian_readout_label.setText(
                f"Ống thần kinh IAN: Chưa nạp đường cong ống thần kinh (UNKNOWN) · {F06_INTENSITY_NOTE}"
            )
        elif not hits:
            self.ian_readout_label.setText(
                f"Ống thần kinh IAN: Không giao cắt tại trạm s = {plane.s_mm:.1f} mm · {F06_INTENSITY_NOTE}"
            )
        else:
            ref_hit = closest_hit if closest_hit is not None else hits[0]
            u_txt = _fmt_num(ref_hit.u_buccal_mm, 2, " mm")
            v_txt = _fmt_num(ref_hit.v_vertical_mm, 2, " mm")
            ang_txt = _fmt_num(ref_hit.piercing_angle_deg, 1, "°")
            parts = [
                f"IAN giao cắt ({len(hits)} điểm): gần nhất cách tâm sống hàm {_fmt_mm(min_ian_dist)}",
                f"(u={u_txt}, v={v_txt}, góc xuyên {ang_txt})",
            ]
            if ian_clr_imp is not None:
                parts.append(f"cách bề mặt implant {_fmt_mm(ian_clr_imp)}")
            elif ian_ctr_imp is not None:
                parts.append(f"cách tâm implant {_fmt_mm(ian_ctr_imp)}")
            if self._station_canal_radius_mm is None:
                parts.append("chưa nhập bán kính ống (chỉ tâm)")
            parts.append(F06_INTENSITY_NOTE)
            self.ian_readout_label.setText(" · ".join(parts))

        if self._on_station_changed is not None:
            try:
                self._on_station_changed(event)
            except _ENGINE_ERRORS as exc:
                _LOGGER.warning("on_station_changed callback failed: %s", type(exc).__name__)
        return event

    # ------------------------------------------------------------------
    # Background execution hygiene (safe non-GUI worker + poll)
    # ------------------------------------------------------------------
    def submit_background_task(
        self,
        fn: Callable[[], Any],
        on_result: Optional[Callable[[Any], None]] = None,
    ) -> Optional[Future[Any]]:
        """Run a pure compute callable off the UI thread; apply results via ``poll_background``."""
        if self._disposed:
            return None
        if not callable(fn):
            raise TypeError("fn phải là callable.")
        if on_result is not None and not callable(on_result):
            raise TypeError("on_result phải là callable hoặc None.")
        # Cancel any prior task with its own isolated Event so replacing never clears it.
        self._bg_cancel.set()
        if self._bg_future is not None and not self._bg_future.done():
            self._bg_future.cancel()
        if self._bg_executor is None:
            self._bg_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dibix_ai_studio")
        cancel_ev = Event()
        self._bg_cancel = cancel_ev
        self._bg_on_result = on_result

        def _runner() -> Any:
            if cancel_ev.is_set():
                return None
            return fn()

        self._bg_future = self._bg_executor.submit(_runner)
        return self._bg_future

    def poll_background(self) -> bool:
        """Consume completed background task result on the UI thread safely."""
        if self._disposed or self._bg_future is None or not self._bg_future.done():
            return False
        fut = self._bg_future
        cb = self._bg_on_result
        cancel_ev = self._bg_cancel
        self._bg_future = None
        self._bg_on_result = None
        if fut.cancelled() or cancel_ev.is_set():
            return False
        try:
            res = fut.result()
        except _ENGINE_ERRORS as exc:
            _LOGGER.warning("Background AI task failed: %s", type(exc).__name__)
            return False
        if cb is not None and not self._disposed:
            cb(res)
        return True

    # ------------------------------------------------------------------
    # Zero-PHI export summary & clipboard helper
    # ------------------------------------------------------------------
    def export_summary_dict(self) -> Dict[str, Any]:
        """Return a strictly PHI-free, path-free, F06-safe JSON summary snapshot."""
        if self._disposed:
            return {}
        raw: Dict[str, Any] = {
            "studio": self.brand.studio_name,
            "module": self.brand.ai_module,
            "draft_ai": True,
            "clinician_approval_required": True,
            "approval_implied": False,
            "read_only_locked": self.is_read_only_locked,
            "registration_status": (
                self.last_registration_proposal.consensus_status
                if self.last_registration_proposal is not None
                else "UNKNOWN"
            ),
            "inlier_rms_mm": (
                self.last_registration_proposal.inlier_rms_mm
                if self.last_registration_proposal is not None
                else None
            ),
            "inlier_fraction": (
                self.last_registration_proposal.inlier_fraction
                if self.last_registration_proposal is not None
                else None
            ),
            "ambiguity_ratio": (
                self.last_registration_proposal.ambiguity_ratio
                if self.last_registration_proposal is not None
                else None
            ),
            "bone_calibration_status": (
                "UNKNOWN"
                if self.last_bone_profile is None
                else ("CALIBRATED_CT" if self.last_bone_profile.hu_calibrated is True else "UNCALIBRATED_CBCT")
            ),
            "available_bone_height_mm": (
                self.last_bone_profile.available_bone_height_mm
                if self.last_bone_profile is not None
                else None
            ),
            "ridge_width_1mm": (
                self.last_bone_profile.ridge_widths_mm.get("1mm")
                if self.last_bone_profile is not None
                else None
            ),
            "ridge_width_3mm": (
                self.last_bone_profile.ridge_widths_mm.get("3mm")
                if self.last_bone_profile is not None
                else None
            ),
            "ridge_width_5mm": (
                self.last_bone_profile.ridge_widths_mm.get("5mm")
                if self.last_bone_profile is not None
                else None
            ),
            "waxup_source": (
                self.last_waxup_proposal.source if self.last_waxup_proposal is not None else None
            ),
            "restoration_mode": (
                self.last_waxup_proposal.restoration_mode if self.last_waxup_proposal is not None else None
            ),
            "occlusal_clearance_mm": (
                self.last_waxup_proposal.occlusal_clearance_mm if self.last_waxup_proposal is not None else None
            ),
            "selected_proposal": (
                self.selected_proposal.to_summary_dict() if self.selected_proposal is not None else None
            ),
            "station_s_mm": (
                self.last_station_event.s_mm if self.last_station_event is not None else None
            ),
            "min_ian_distance_mm": (
                self.last_station_event.min_ian_distance_mm if self.last_station_event is not None else None
            ),
        }
        return sanitize_copilot_context(raw)

    def format_summary_text_vi(self) -> str:
        if self._disposed:
            return ""
        summary = self.export_summary_dict()
        payload = json.dumps(summary, ensure_ascii=False, allow_nan=False)
        return (
            f"{AI_STUDIO_DISCLAIMER_VI}\n"
            f"Tóm tắt kỹ thuật (không PHI, không đường dẫn cục bộ): {payload}"
        )

    def copy_summary_to_clipboard(self) -> str:
        if self._disposed:
            return ""
        text = self.format_summary_text_vi()
        self._last_copied_text = text
        copied_ok = False
        if self._on_copy_text is not None:
            try:
                self._on_copy_text(text)
                copied_ok = True
            except (RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.warning("AIStudioPanel copy callback failed: %s", type(exc).__name__)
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
                    _LOGGER.warning("AIStudioPanel clipboard write failed: %s", type(exc).__name__)
        if copied_ok:
            self.copy_status_label.setText("Đã sao chép tóm tắt (không PHI).")
        else:
            self.copy_status_label.setText("Đã tạo tóm tắt (không PHI) sẵn sàng sử dụng.")
        return text

    # ------------------------------------------------------------------
    # Safe teardown & case-switch reset
    # ------------------------------------------------------------------
    def reset_case_state(self) -> None:
        """Clear all cached case diagnostics, proposals, and cross-sections without disposing the widget."""
        if self._disposed:
            return
        self._bg_cancel.set()
        if self._bg_future is not None:
            self._bg_future.cancel()
            self._bg_future = None
        self._bg_on_result = None

        self.last_registration_proposal = None
        _set_badge(self.reg_status_badge, "UNKNOWN · CHƯA CHẠY", "NEUTRAL")
        self.reg_metrics_label.setText("RMSE: N/A · Độ phủ (overlap): N/A · Tỷ lệ mơ hồ: N/A")
        self.reg_warning_label.setText("")
        self.reg_reasons_label.setText("Chưa có kết quả đăng ký tự động.")

        self.detected_sites = ()
        if hasattr(self.site_combo, "clear"):
            self.site_combo.clear()
        self.site_summary_label.setText("Chưa phát hiện vùng mất răng.")
        self._hopeless_fdi_to_label.clear()
        self._selected_extraction_fdi.clear()
        self.extraction_checkboxes.clear()
        _disconnect_connections(self._extraction_signal_connections)
        _clear_layout_widgets(self.extraction_layout, self._extraction_widgets)
        self.last_virtual_extraction = None
        self.extraction_status_label.setText("Nhổ ảo: chưa chọn răng tiên lượng xấu.")
        self.last_bone_profile = None
        _set_badge(self.bone_status_badge, "UNKNOWN · CHƯA CHẠY", "NEUTRAL")
        self.ridge_widths_label.setText("Bề rộng ngoài–trong: 1 mm: N/A · 3 mm: N/A · 5 mm: N/A")
        self.bone_height_label.setText("Chiều cao xương khả dụng tới cấu trúc nguy hiểm: N/A")
        self.misch_label.setText(f"Phân loại xương: {UNCALIBRATED_CBCT_LABEL_VI} (chưa phân tích).")
        self.bone_warnings_label.setText("")

        self.last_waxup_proposal = None
        _set_badge(self.waxup_status_badge, "UNKNOWN · CHƯA CHẠY", "NEUTRAL")
        self.waxup_source_label.setText("Nguồn mẫu mão: chưa tạo")
        self.waxup_dims_label.setText("Kích thước (MD / BL / Cao): N/A")
        self.waxup_mode_label.setText("Chế độ phục hình & góc lệch trục: N/A")
        self.waxup_clearance_label.setText("Khoảng hở khớp cắn: N/A")
        self.waxup_warnings_label.setText("")

        self.last_single_report = None
        self.last_allonx_result = None
        self._clear_proposals(
            badge_text="UNKNOWN · CHƯA CHẠY",
            tone="NEUTRAL",
            explanation="Chưa chạy đề xuất AI.",
        )
        self.apply_status_label.setText("Chưa áp dụng đề xuất nào.")

        self.cross_sections = None
        self._canal_projections = ()
        self._station_implant = None
        self._station_canal_radius_mm = None
        self._station_safety_margin_mm = None
        self.last_station_event = None
        self._syncing_slider = True
        try:
            if hasattr(self.station_slider, "setRange"):
                self.station_slider.setRange(0, 0)
            if hasattr(self.station_slider, "setValue"):
                self.station_slider.setValue(0)
        finally:
            self._syncing_slider = False
        _set_badge(self.xsec_status_badge, "UNKNOWN · CHƯA CHẠY", "NEUTRAL")
        _set_enabled(self.station_slider, False)
        self.station_value_label.setText("Trạm s = N/A mm")
        self.orientation_label.setText("Tiếp tuyến (T): N/A · Hướng má (B): N/A · Đứng (V): N/A")
        self.cpr_warning_label.setText("")
        self.ian_readout_label.setText(
            f"Khoảng cách ống thần kinh IAN: Chưa nạp đường cong cung hàm · {F06_INTENSITY_NOTE}"
        )

        self._last_copied_text = ""
        self.copy_status_label.setText("")

    def dispose(self) -> None:
        """Tear down signals, callbacks, cached proposals, and background executor safely."""
        if self._disposed:
            return
        self._disposed = True
        self._bg_cancel.set()
        if self._bg_future is not None:
            self._bg_future.cancel()
            self._bg_future = None
        self._bg_on_result = None
        if self._bg_executor is not None:
            self._bg_executor.shutdown(wait=False, cancel_futures=True)
            self._bg_executor = None

        _disconnect_connections(self._extraction_signal_connections)
        _disconnect_connections(self._signal_connections)

        self._on_apply_proposal = None
        self._on_station_changed = None
        self._on_copy_text = None
        self._on_run_registration = None
        self._on_detect_sites = None
        self._on_run_virtual_extraction = None
        self._on_run_bone_profile = None
        self._on_run_waxup = None
        self._on_run_proposals = None

        self._syncing_confirm = True
        try:
            _safe_widget_call(self.confirm_checkbox, "setChecked", False)
        finally:
            self._syncing_confirm = False

        self.draft_proposals = ()
        self.selected_proposal = None
        self.last_registration_proposal = None
        self.detected_sites = ()
        self._hopeless_fdi_to_label.clear()
        self._selected_extraction_fdi.clear()
        for ext_cb in self._extraction_widgets:
            _safe_widget_call(ext_cb, "setEnabled", False)
        self.extraction_checkboxes.clear()
        self._extraction_widgets.clear()
        self.last_virtual_extraction = None
        self.last_bone_profile = None
        self.last_waxup_proposal = None
        self.last_single_report = None
        self.last_allonx_result = None
        self.cross_sections = None
        self._canal_projections = ()
        self._station_implant = None
        self._station_canal_radius_mm = None
        self._station_safety_margin_mm = None
        self.last_station_event = None
        self._last_copied_text = ""

        for w in (
            self.confirm_checkbox,
            self.apply_btn,
            self.station_slider,
            self.copy_summary_btn,
            self.reg_run_btn,
            self.site_detect_btn,
            self.site_combo,
            self.extract_btn,
            self.bone_profile_btn,
            self.waxup_mode_combo,
            self.waxup_run_btn,
            self.proposal_mode_combo,
            self.propose_run_btn,
        ):
            _safe_widget_call(w, "setEnabled", False)
        for card in self.proposal_cards:
            _safe_widget_call(card.get("select_btn"), "setEnabled", False)


__all__ = [
    "AI_STUDIO_DISCLAIMER_VI",
    "AIStudioDraftProposal",
    "AIStudioPanel",
    "CONSULTATION_LOCK_VI",
    "CrossSectionStationEvent",
    "DEFAULT_PROPOSAL_CONFIRM_TEXT_VI",
    "DRAFT_AI_BADGE_VI",
    "INSUFFICIENT_BONE_SAMPLES_VI",
    "UNCALIBRATED_CBCT_LABEL_VI",
]
