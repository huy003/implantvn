"""Reserved Step 8 slot interface & placeholder for SPEC I017 (WP16b_decision_panel_SPEC.md).

WP-03 (A9-04) defines the shell boundary and ``DecisionSlotContext`` contract;
the full Pareto comparison, 3D plan adjustment delta display, REASON_CODES
form, and KnowledgeBase review recording are specified by I017
(``docs/specs/WP16b_decision_panel_SPEC.md``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

try:
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

I017_SPEC_REF = "docs/specs/WP16b_decision_panel_SPEC.md (SPEC I017)"


@dataclass
class DecisionSlotContext:
    """Data & MRML callback boundary passed from Step 8 shell into ``decision_panel.py``."""

    case_id: str
    site_fdi: int
    clinician_id: str
    decision_result_dict: Dict[str, Any]
    candidates: List[Any]
    decision_config: Any
    plan_tolerance: Any
    knowledge_base: Any
    proposal_record_id: str
    price_catalog: Optional[Dict[str, Any]] = None
    preview_plan_in_3d: Optional[Callable[[Any], None]] = None
    bind_3d_interaction_callback: Optional[Callable[[Callable[[Any], None]], None]] = None
    on_review_committed: Optional[Callable[[str, Optional[Any]], None]] = None


class DecisionPanelPlaceholder:
    """Reserved Step 8 Decision Panel slot (WP-16b / SPEC I017).

    Works both inside 3D Slicer (creating a ``qt.QWidget`` container) and in
    pure-Python unit tests outside Slicer (``self.widget is None``).
    Contains zero decision/geometry/cost calculation logic.
    """

    spec_reference: str = I017_SPEC_REF

    def __init__(self, parent: Any = None) -> None:
        self.context: Optional[DecisionSlotContext] = None
        self.read_only: bool = False
        self.widget: Any = None
        self._info_label: Any = None
        self._status_label: Any = None
        if _HAS_QT:
            self._build_qt_widget(parent)

    def _build_qt_widget(self, parent: Any) -> None:
        widget = qt.QWidget(parent)
        layout = qt.QVBoxLayout(widget)
        title = qt.QLabel("Bước 8 — Bảng quyết định phương án (Slot dành riêng cho SPEC I017)")
        title.setWordWrap(True)
        info = qt.QLabel(
            f"Vùng nhúng WP-16b ({self.spec_reference}).\n"
            "Hiển thị tập Pareto (không nhãn 'tốt nhất'), phương án bị loại kèm lý do, "
            "bảng giá ivn.cost, hiệu chỉnh delta 3D (ivn.knowledge.plan_deltas) "
            "và nút Duyệt / Bác bỏ tất cả."
        )
        info.setWordWrap(True)
        status = qt.QLabel("Chưa nạp DecisionSlotContext.")
        status.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(info)
        layout.addWidget(status)
        layout.addStretch(1)
        self.widget = widget
        self._info_label = info
        self._status_label = status

    def bind_context(self, context: DecisionSlotContext) -> None:
        """Bind read-only context & MRML callbacks from the Step 8 container."""
        self.context = context
        if self._status_label is not None:
            self._status_label.setText(self.summary_text())

    def set_read_only(self, read_only: bool) -> None:
        """Disable clinician editing/approval controls in Patient Consultation mode."""
        self.read_only = bool(read_only)
        if self.widget is not None:
            self.widget.setEnabled(not self.read_only)

    def summary_text(self) -> str:
        if self.context is None:
            return f"Slot Bước 8 chờ dữ liệu DecisionResult ({self.spec_reference})."
        n_cands = len(self.context.candidates)
        fronts = self.context.decision_result_dict.get("fronts") or []
        n_pareto = len(fronts[0]) if fronts else 0
        n_rejected = len(self.context.decision_result_dict.get("rejected") or {})
        return (
            f"Ca {self.context.case_id} | FDI {self.context.site_fdi} | "
            f"Ứng viên: {n_cands}, Pareto: {n_pareto}, Bị loại: {n_rejected} | "
            f"Spec: {self.spec_reference}"
        )
