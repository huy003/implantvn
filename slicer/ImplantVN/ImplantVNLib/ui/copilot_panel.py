"""S3-AI-5: Read-only Vietnamese Clinical QC Copilot panel for DIBIX Studio.

Displays the advisory-only output of ``ivn.clinical_copilot`` alongside the
7-domain QC readiness dashboard:
- Persistent Vietnamese advisory disclaimer banner (cannot be hidden or cleared).
- Triage summary card (BLOCKED / FAIL / UNKNOWN / PASS counts & top priority).
- Scrollable prioritized findings list with 1-click ``"Đi tới Bước X"``
  navigation callbacks.
- ``"Cập nhật phân tích"`` refresh button and ``"Sao chép tóm tắt (không PHI)"``
  clipboard helper.

Strictly read-only: NEVER mutates ``ReviewGraph``, NEVER approves workflow
steps, NEVER triggers exports, and safely imports outside 3D Slicer / Qt.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QWidget") and hasattr(qt, "QFrame")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ivn.clinical_copilot import (
    COPILOT_DISCLAIMER_VI,
    REDACTED_TOKEN,
    ClinicalCopilotBrief,
    CopilotFinding,
    explain_case_qc_state,
    format_brief_text_vi,
)
from ..branding import BrandConfig, DEFAULT_BRAND

_LOGGER = logging.getLogger(__name__)

_STATUS_BADGE_VI: Dict[str, str] = {
    "BLOCKED": "BLOCKED · ĐANG KHÓA",
    "FAIL": "FAIL · KHÔNG ĐẠT",
    "UNKNOWN": "UNKNOWN · CHƯA ĐỦ DỮ LIỆU",
    "PASS": "PASS · ĐẠT NHÁP",
}

_STATUS_STYLE: Dict[str, str] = {
    "BLOCKED": "background-color:#7f1d1d; color:#ffffff; border:1px solid #ef4444; border-radius:4px; padding:2px 6px; font-weight:600;",
    "FAIL": "background-color:#7c2d12; color:#ffffff; border:1px solid #f97316; border-radius:4px; padding:2px 6px; font-weight:600;",
    "UNKNOWN": "background-color:#713f12; color:#fef9c3; border:1px solid #eab308; border-radius:4px; padding:2px 6px; font-weight:600;",
    "PASS": "background-color:#064e3b; color:#d1fae5; border:1px solid #10b981; border-radius:4px; padding:2px 6px; font-weight:600;",
}

_BANNER_QSS = (
    "background-color:#92400e; color:#ffffff; border:1px solid #f59e0b; "
    "border-radius:6px; padding:6px 10px; font-weight:600;"
)
_SUMMARY_FRAME_QSS = (
    "background-color:#1e293b; color:#f1f5f9; border:1px solid #334155; "
    "border-radius:6px;"
)
_FINDING_FRAME_QSS = (
    "background-color:#162033; color:#f1f5f9; border:1px solid #334155; "
    "border-radius:6px;"
)
_ACTION_BTN_QSS = (
    "background-color:#0284c7; color:#ffffff; border:1px solid #38bdf8; "
    "border-radius:4px; padding:4px 10px; font-weight:600;"
)
_SECONDARY_BTN_QSS = (
    "background-color:#263449; color:#f1f5f9; border:1px solid #334155; "
    "border-radius:4px; padding:4px 10px;"
)


def _require_qt(qt_module: Any) -> Any:
    mod = qt if qt_module is None else qt_module
    if mod is None or not hasattr(mod, "QFrame"):
        raise RuntimeError("Qt is required to instantiate StudioClinicalCopilotPanel widgets.")
    return mod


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


class StudioClinicalCopilotPanel:
    """Strictly read-only Vietnamese Clinical QC Copilot panel for DIBIX Studio."""

    read_only: bool = True
    can_mutate_review_graph: bool = False
    approval_implied: bool = False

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
        self._last_brief: Optional[ClinicalCopilotBrief] = None
        self._last_copied_text: str = ""
        self._finding_widgets: List[Any] = []
        self.finding_rows: List[Dict[str, Any]] = []

        self.widget = q.QFrame()
        self.widget.setObjectName("DibixClinicalCopilotPanel")
        root_layout = q.QVBoxLayout(self.widget)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        # 1. Persistent Vietnamese advisory disclaimer banner
        self.disclaimer_banner = q.QLabel(COPILOT_DISCLAIMER_VI)
        self.disclaimer_banner.setObjectName("dibixCopilotDisclaimerBanner")
        self.disclaimer_banner.setWordWrap(True)
        self.disclaimer_banner.setStyleSheet(_BANNER_QSS)
        root_layout.addWidget(self.disclaimer_banner)

        # 2. Header row with title & read-only controls
        header_row = q.QHBoxLayout()
        header_row.setSpacing(8)
        self.title_label = q.QLabel(f"{brand.ai_module} — Trợ lý bác sĩ giải thích cảnh báo QC")
        self.title_label.setObjectName("dibixCopilotTitle")
        header_row.addWidget(self.title_label)
        header_row.addStretch(1)

        self.refresh_btn = q.QPushButton("Cập nhật phân tích")
        self.refresh_btn.setObjectName("dibixCopilotRefreshBtn")
        self.refresh_btn.setToolTip("Chạy lại phân tích giải thích QC (chỉ đọc, không tự duyệt).")
        self.refresh_btn.setStyleSheet(_ACTION_BTN_QSS)
        self.refresh_btn.clicked.connect(lambda _checked=False: self.refresh())
        header_row.addWidget(self.refresh_btn)

        self.copy_btn = q.QPushButton("Sao chép tóm tắt (không PHI)")
        self.copy_btn.setObjectName("dibixCopilotCopyBtn")
        self.copy_btn.setToolTip("Sao chép bản tóm tắt tiếng Việt đã ẩn PHI/F06 vào bộ nhớ tạm.")
        self.copy_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        self.copy_btn.clicked.connect(lambda _checked=False: self.copy_summary_to_clipboard())
        header_row.addWidget(self.copy_btn)
        root_layout.addLayout(header_row)

        # 3. Triage summary card
        self.summary_frame = q.QFrame()
        self.summary_frame.setObjectName("dibixCopilotSummaryCard")
        self.summary_frame.setStyleSheet(_SUMMARY_FRAME_QSS)
        summary_layout = q.QVBoxLayout(self.summary_frame)
        summary_layout.setContentsMargins(10, 8, 10, 8)
        summary_layout.setSpacing(4)

        summary_top = q.QHBoxLayout()
        summary_top.setSpacing(8)
        self.overall_badge = q.QLabel(_STATUS_BADGE_VI["UNKNOWN"])
        self.overall_badge.setObjectName("dibixCopilotOverallBadge")
        self.overall_badge.setStyleSheet(_STATUS_STYLE["UNKNOWN"])
        summary_top.addWidget(self.overall_badge)

        self.meta_label = q.QLabel("Chưa mở ca · Chưa xác định")
        self.meta_label.setObjectName("dibixCopilotMetaLabel")
        self.meta_label.setWordWrap(True)
        summary_top.addWidget(self.meta_label)
        summary_top.addStretch(1)
        summary_layout.addLayout(summary_top)

        self.summary_label = q.QLabel("")
        self.summary_label.setObjectName("dibixCopilotSummaryText")
        self.summary_label.setWordWrap(True)
        summary_layout.addWidget(self.summary_label)

        self.status_chip_label = q.QLabel("Chế độ: Chỉ tư vấn (advisory_only) · Cần bác sĩ xác nhận")
        self.status_chip_label.setObjectName("dibixCopilotGovernanceChip")
        self.status_chip_label.setWordWrap(True)
        summary_layout.addWidget(self.status_chip_label)

        self.copy_status_label = q.QLabel("")
        self.copy_status_label.setObjectName("dibixCopilotCopyStatus")
        self.copy_status_label.setWordWrap(True)
        summary_layout.addWidget(self.copy_status_label)
        root_layout.addWidget(self.summary_frame)

        # 4. Scrollable prioritized findings container
        self.findings_container = q.QWidget()
        self.findings_container.setObjectName("dibixCopilotFindingsContainer")
        self.findings_layout = q.QVBoxLayout(self.findings_container)
        self.findings_layout.setContentsMargins(2, 2, 2, 2)
        self.findings_layout.setSpacing(6)

        if hasattr(q, "QScrollArea"):
            self.scroll_area = q.QScrollArea()
            self.scroll_area.setObjectName("dibixCopilotScrollArea")
            if hasattr(self.scroll_area, "setWidgetResizable"):
                self.scroll_area.setWidgetResizable(True)
            if hasattr(self.scroll_area, "setWidget"):
                self.scroll_area.setWidget(self.findings_container)
            root_layout.addWidget(self.scroll_area)
        else:
            self.scroll_area = None
            root_layout.addWidget(self.findings_container)

        self.apply_brief(explain_case_qc_state(None))

    @property
    def last_brief(self) -> Optional[ClinicalCopilotBrief]:
        return self._last_brief

    @property
    def last_copied_text(self) -> str:
        return self._last_copied_text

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
        """Invoke ``on_refresh_requested`` and update the displayed brief without mutating case state."""
        if self._disposed:
            return None
        if self._on_refresh_requested is None:
            return self._last_brief
        result = self._on_refresh_requested()
        if isinstance(result, ClinicalCopilotBrief):
            self.apply_brief(result)
            return result
        if result is not None:
            return self.sync_from_dashboard(result)
        return self._last_brief

    def sync_from_dashboard(
        self,
        qc_state: Any,
        *,
        diagnostics: Optional[Mapping[str, Any]] = None,
        llm_refiner: Optional[Callable[[Dict[str, Any]], str]] = None,
    ) -> Optional[ClinicalCopilotBrief]:
        """Analyze a live ``CaseQcDashboardState`` or dict and render the advisory brief."""
        if self._disposed:
            return None
        brief = explain_case_qc_state(
            qc_state,
            diagnostics=diagnostics,
            llm_refiner=llm_refiner,
        )
        self.apply_brief(brief)
        return brief

    def apply_brief(self, brief: ClinicalCopilotBrief) -> None:
        """Render a validated ``ClinicalCopilotBrief`` across the read-only Qt widgets."""
        if self._disposed:
            return
        if type(brief) is not ClinicalCopilotBrief:
            raise TypeError("brief bắt buộc là thực thể ClinicalCopilotBrief.")
        self._last_brief = brief

        # Always keep the mandatory Vietnamese advisory disclaimer intact
        self.disclaimer_banner.setText(COPILOT_DISCLAIMER_VI)
        self.overall_badge.setText(_STATUS_BADGE_VI[brief.overall_status])
        self.overall_badge.setStyleSheet(_STATUS_STYLE[brief.overall_status])
        self.meta_label.setText(
            f"{brief.case_label} · {brief.pathway_label_vi} · Ưu tiên Bước {brief.recommended_step}"
        )
        self.summary_label.setText(brief.overall_summary_vi)

        chip_parts = [
            f"Trạng thái duyệt: {brief.review_status}",
            "Cần bác sĩ xác nhận",
        ]
        if brief.llm_refiner_used:
            chip_parts.append("Diễn đạt hỗ trợ cục bộ (đã kiểm duyệt PHI/F06)")
        elif brief.llm_fallback_reason:
            chip_parts.append(f"Dự phòng tất định ({brief.llm_fallback_reason})")
        else:
            chip_parts.append("Phân tích tất định ngoại tuyến")
        if brief.redaction_count > 0:
            chip_parts.append(f"Đã ẩn {brief.redaction_count} mục nghi PHI/F06")
        self.status_chip_label.setText(" · ".join(chip_parts))

        _clear_layout_widgets(self.findings_layout, self._finding_widgets)
        self.finding_rows = []
        for finding in brief.prioritized_findings:
            row_info = self._build_finding_card(finding)
            self.finding_rows.append(row_info)
            self._finding_widgets.append(row_info["frame"])
            self.findings_layout.addWidget(row_info["frame"])
        self.findings_layout.addStretch(1)

    def _build_finding_card(self, finding: CopilotFinding) -> Dict[str, Any]:
        q = self._qt
        card_frame = q.QFrame()
        card_frame.setObjectName(f"dibixCopilotFinding_{finding.domain}")
        card_frame.setStyleSheet(_FINDING_FRAME_QSS)
        card_layout = q.QVBoxLayout(card_frame)
        card_layout.setContentsMargins(8, 6, 8, 6)
        card_layout.setSpacing(4)

        top_row = q.QHBoxLayout()
        top_row.setSpacing(6)
        badge = q.QLabel(f"#{finding.priority} · {_STATUS_BADGE_VI[finding.status]}")
        badge.setObjectName(f"dibixCopilotBadge_{finding.domain}")
        badge.setStyleSheet(_STATUS_STYLE[finding.status])
        top_row.addWidget(badge)

        title = q.QLabel(finding.title_vi)
        title.setObjectName(f"dibixCopilotTitle_{finding.domain}")
        title.setWordWrap(True)
        top_row.addWidget(title)
        top_row.addStretch(1)

        jump_btn = q.QPushButton(f"Đi tới Bước {finding.target_step}")
        jump_btn.setObjectName(f"dibixCopilotJump_{finding.domain}")
        jump_btn.setToolTip(
            f"Mở Bước {finding.target_step} để bác sĩ kiểm tra trực tiếp phân hệ {finding.title_vi}."
        )
        jump_btn.setStyleSheet(_SECONDARY_BTN_QSS)
        jump_btn.clicked.connect(
            lambda _checked=False, step=finding.target_step: self.jump_to_step(step)
        )
        top_row.addWidget(jump_btn)
        card_layout.addLayout(top_row)

        evidence_label = q.QLabel(f"Bằng chứng số liệu: {finding.numeric_evidence_vi}")
        evidence_label.setObjectName(f"dibixCopilotEvidence_{finding.domain}")
        evidence_label.setWordWrap(True)
        card_layout.addWidget(evidence_label)

        why_label = q.QLabel(f"Ý nghĩa lâm sàng/kỹ thuật: {finding.why_it_matters_vi}")
        why_label.setObjectName(f"dibixCopilotWhy_{finding.domain}")
        why_label.setWordWrap(True)
        card_layout.addWidget(why_label)

        checks_text = "\n".join(f"• {chk}" for chk in finding.suggested_manual_checks_vi)
        checks_label = q.QLabel(f"Kiểm tra thủ công đề xuất:\n{checks_text}")
        checks_label.setObjectName(f"dibixCopilotChecks_{finding.domain}")
        checks_label.setWordWrap(True)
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

    def copy_summary_to_clipboard(self) -> str:
        """Build the PHI-free Vietnamese summary and push it to the clipboard (or callback)."""
        if self._disposed:
            return ""
        brief = self._last_brief if self._last_brief is not None else explain_case_qc_state(None)
        text = format_brief_text_vi(brief)
        self._last_copied_text = text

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

        if text.startswith(f"{COPILOT_DISCLAIMER_VI}\n{REDACTED_TOKEN}"):
            self.copy_status_label.setText("Không thể xuất tóm tắt do phát hiện nội dung cần ẩn (đã chặn an toàn).")
        elif copied_ok:
            self.copy_status_label.setText("Đã sao chép tóm tắt (không PHI).")
        else:
            self.copy_status_label.setText("Đã tạo tóm tắt (không PHI) sẵn sàng sử dụng.")
        return text

    def dispose(self) -> None:
        """Disconnect external callbacks cleanly without mutating any session or graph."""
        self._disposed = True
        self._on_jump_step = None
        self._on_refresh_requested = None
        self._on_copy_text = None
        self._last_brief = None
        self._last_copied_text = ""


__all__ = [
    "StudioClinicalCopilotPanel",
]
