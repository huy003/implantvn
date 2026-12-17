"""Step 8 Decision Panel (WP-16b / SPEC I017) for ImplantVN 3D Slicer extension.

Cleanly separated into:
- Pure-Python layer (zero Qt/Slicer imports): ``PlanningTimer``,
  ``DecisionPanelPresenter``, ``DecisionSlotContext``, ``format_cell_value``,
  and ``verify_clinician_identity`` — 100% testable outside Slicer via pytest.
- Thin Qt presentation layer (guarded ``qt`` / ``ctk`` import, zero
  ``qt.Signal``): ``DecisionPanelWidget`` and backwards-compatible
  ``DecisionPanelPlaceholder``.

Strictly zero local Pareto, constraint, geometry, delta, or cost calculation:
all domain rules delegate to ``ivn.decision``, ``ivn.knowledge``, ``ivn.cost``,
and ``ivn.review``.
"""
from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import ivn.decision.model as _decision_model
from ivn.cost import CostError, load_price_catalog
from ivn.decision.model import (
    Candidate,
    DecisionConfig,
    DecisionError,
    ImplantPlan,
)
from ivn.knowledge.corrections import (
    REASON_CODES,
    PlanTolerance,
    changed_fields,
    plan_deltas,
    same_plan,
)
from ivn.knowledge.store import KnowledgeBase, KnowledgeError
from ivn.review import ReviewError, ReviewGraph

try:
    import ctk  # type: ignore
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QWidget") and hasattr(ctk, "ctkCollapsibleButton")
except ImportError:
    ctk = None  # type: ignore
    qt = None  # type: ignore
    _HAS_QT = False

_LOGGER = logging.getLogger(__name__)


def _sanitize_ui_text(text: str) -> str:
    from .ui.chairside_panel import _sanitize_ui_status_text

    return _sanitize_ui_status_text(text)

I017_SPEC_REF = "docs/specs/WP16b_decision_panel_SPEC.md (SPEC I017)"

CLINICAL_WARNING_BANNER_VI = (
    "Nguyên mẫu hỗ trợ quyết định nội bộ — không dùng cho quyết định điều trị thật khi chưa kiểm chứng."
)
NO_WEIGHTS_DISCLAIMER_VI = (
    "Thứ tự trình bày tạm thời không dùng trọng số; không có phương án tốt nhất tuyệt đối."
)
UNAVAILABLE_TEXT = "không tính được"

_CASE_ID_RE = re.compile(r"^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z")
_VALID_SITE_FDI = frozenset({q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)})
_REQUIRED_RESULT_KEYS = (
    "engine_version",
    "config_version",
    "ordering_rule",
    "objectives",
    "rejected",
    "fronts",
    "dominated_by",
    "presented",
)

TIMER_IDLE = "IDLE"
TIMER_RUNNING = "RUNNING"
TIMER_PAUSED = "PAUSED"
TIMER_STOPPED = "STOPPED"

GRAFT_TYPE_LABELS_VI: Dict[str, str] = {
    "none": "Không ghép (none)",
    "gbr": "Ghép xương (gbr)",
    "sinus_lift_crestal": "Nâng xoang kín (sinus_lift_crestal)",
    "sinus_lift_lateral": "Nâng xoang hở (sinus_lift_lateral)",
}

REASON_CODE_LABELS_VI: Dict[str, str] = {
    "bone_volume": "Thiếu/thừa thể tích xương",
    "anatomy_clearance": "Khoảng an toàn ống thần kinh / xoang / chân răng",
    "prosthetic_axis": "Trục / vị trí phục hình",
    "soft_tissue": "Mô mềm / lợi sừng hóa / thẩm mỹ",
    "implant_stock": "Tồn kho / sẵn có hãng trụ tại phòng khám",
    "patient_preference": "Nguyện vọng bệnh nhân (sau tư vấn)",
    "cost": "Chi phí điều trị",
    "surgeon_experience": "Kinh nghiệm / đánh giá lâm sàng của bác sĩ",
    "measurement_error": "Sai số đo / phân đoạn ở bước trước",
    "other": "Lý do chuyên môn khác (ghi rõ)",
}

FIELD_LABELS_VI: Dict[str, str] = {
    "platform_shift_mm": "Độ dời tâm platform (mm)",
    "apex_shift_mm": "Độ dời tâm apex (mm)",
    "axis_angle_deg": "Góc xoay trục implant (deg)",
    "diameter_mm": "Đường kính implant (mm)",
    "length_mm": "Chiều dài implant (mm)",
    "implant_kind_changed": "Loại implant",
    "graft_type_changed": "Loại ghép xương / nâng xoang",
    "graft_volume_mm3": "Thể tích ghép (mm³)",
    "graft_volume_changed": "Thể tích ghép (None ↔ số)",
    "catalog_ref_changed": "Mã catalog implant",
    "_override": "Lý do vượt rào phương án bị loại (_override)",
    "_overall": "Lý do bác bỏ tất cả (_overall)",
}

METRIC_DISPLAY_INFO: Dict[str, Tuple[str, str]] = {
    "clearance_canal_mm": ("Khoảng cách ống thần kinh", "mm"),
    "clearance_canal_effective_mm": ("Khoảng cách ống thần kinh (sau sai số)", "mm"),
    "clearance_ian_mm": ("Khoảng cách ống thần kinh", "mm"),
    "clearance_sinus_mm": ("Khoảng cách đáy xoang", "mm"),
    "clearance_sinus_effective_mm": ("Khoảng cách đáy xoang (sau sai số)", "mm"),
    "clearance_root_mm": ("Khoảng cách chân răng kề", "mm"),
    "clearance_root_effective_mm": ("Khoảng cách chân răng kề (sau sai số)", "mm"),
    "residual_bone_height_mm": ("Chiều cao xương dưới xoang", "mm"),
    "buccal_wall_mm": ("Thành xương ngoài", "mm"),
    "lingual_wall_mm": ("Thành xương trong", "mm"),
    "min_bone_wall_mm": ("Thành xương tối thiểu", "mm"),
    "min_bone_wall_effective_mm": ("Thành xương tối thiểu (sau sai số)", "mm"),
    "min_ridge_width_mm": ("Bề rộng sống hàm tối thiểu", "mm"),
    "max_width_deficit_mm": ("Thiếu hụt bề rộng tối đa", "mm"),
    "platform_offset_mm": ("Độ dời platform", "mm"),
    "sinus_lift_mm": ("Mức nâng xoang", "mm"),
    "prosthetic_space_mm": ("Khoảng phục hình", "mm"),
    "discretization_uncertainty_mm": ("Sai số rời rạc hóa", "mm"),
    "prosthetic_angle_deg": ("Góc lệch trục phục hình", "deg"),
    "prosthetic_axis_dev_deg": ("Góc lệch trục phục hình", "deg"),
    "planned_graft_volume_mm3": ("Thể tích ghép dự kiến", "mm³"),
    "estimated_cost_vnd": ("Chi phí ước tính", "VND"),
    "cost_mvnd": ("Chi phí (triệu VND)", "triệu VND"),
    "bone_containment_ratio": ("Tỷ lệ ngập trong xương", "tỷ lệ [0–1]"),
    "intervention_level": ("Mức can thiệp phẫu thuật", "bậc"),
    "invasiveness": ("Mức can thiệp phẫu thuật", "bậc"),
    "collision_canal": ("Va chạm ống thần kinh", "bool"),
    "collision_sinus": ("Va chạm đáy xoang", "bool"),
    "collision_root": ("Va chạm chân răng kề", "bool"),
    "in_catalog": ("Có trong catalog", "bool"),
    "cost_has_uncertain_components": ("Có hạng mục ước lượng chi phí", "bool"),
}


class DecisionPanelError(DecisionError):
    """Fail-closed error raised by DecisionPanelPresenter / PlanningTimer."""


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ == "bool_"
    )


def _is_int_like(value: Any) -> bool:
    if _is_bool_like(value):
        return False
    if isinstance(value, int):
        return True
    return type(value).__module__ == "numpy" and "int" in type(value).__name__


def _format_vnd(amount: int) -> str:
    sign = "-" if amount < 0 else ""
    digits = f"{abs(amount):,}".replace(",", ".")
    return f"{sign}{digits} VND"


def _infer_unit(metric: str) -> str:
    low = metric.lower()
    if low.endswith("_mm"):
        return "mm"
    if low.endswith("_deg"):
        return "deg"
    if low.endswith("_mm3"):
        return "mm³"
    if low.endswith("_cm3"):
        return "cm³"
    if low.endswith("_vnd"):
        return "VND"
    return ""


def metric_display_info(metric: str, label: str = "") -> Tuple[str, str]:
    """Return ``(label_vi, unit)`` for *metric* from the SPEC table or suffix."""
    if metric in METRIC_DISPLAY_INFO:
        spec_label, unit = METRIC_DISPLAY_INFO[metric]
        return (label.strip() if label.strip() else spec_label), unit
    return (label.strip() if label.strip() else metric), _infer_unit(metric)


def format_graft_type(graft_type: Optional[str]) -> str:
    """Format graft_type code with Vietnamese clinical label."""
    if not isinstance(graft_type, str) or not graft_type.strip():
        return UNAVAILABLE_TEXT
    return GRAFT_TYPE_LABELS_VI.get(graft_type, graft_type)


def format_cell_value(
    value: Any,
    unit: str = "",
    *,
    decimal_places: Optional[int] = None,
    bool_context: str = "yes_no",
) -> str:
    """Fail-closed cell formatter: ``None`` / ``NaN`` / ``±Inf`` / empty -> ``'không tính được'``."""
    if value is None:
        return UNAVAILABLE_TEXT
    if isinstance(value, str):
        return value if value.strip() else UNAVAILABLE_TEXT
    if _is_bool_like(value):
        flag = bool(value)
        if bool_context == "pass_fail":
            return "Đạt" if flag else "Không đạt"
        return "Có" if flag else "Không"
    if _is_int_like(value):
        iv = int(value)
        if unit == "VND":
            return _format_vnd(iv)
        if unit in ("", "bậc"):
            return f"{iv} {unit}".strip()
        fv = float(iv)
    elif isinstance(value, float) or (
        type(value).__module__ == "numpy" and "float" in type(value).__name__
    ):
        fv = float(value)
        if not math.isfinite(fv):
            return UNAVAILABLE_TEXT
        if unit == "VND":
            return _format_vnd(int(round(fv)))
    else:
        return str(value)

    if decimal_places is not None:
        num_str = f"{fv:.{decimal_places}f}"
    elif unit in ("mm³", "mm3"):
        num_str = f"{fv:.1f}"
    elif unit in ("mm", "deg", "cm³", "cm3"):
        num_str = f"{fv:.2f}"
    else:
        num_str = f"{fv:.2f}"

    if not unit or unit == "bool":
        return num_str
    return f"{num_str} {unit}"


def _redact_reviewer_auth_error(exc: Exception) -> str:
    """Return a zero-echo Vietnamese diagnostic for rejected clinician/reviewer values."""
    msg = str(exc)
    if "phải là tên người duyệt hợp lệ" in msg:
        return "Mã người duyệt không hợp lệ (không rỗng, không khoảng trắng thừa, không phải AI/agent)."
    if "AI/agent không được duyệt" in msg:
        return "Mã người duyệt bị từ chối: AI/agent không được duyệt (giá trị gốc đã được ẩn để bảo vệ PHI)."
    if "không có trong danh sách người duyệt" in msg:
        return (
            "Mã người duyệt không có trong danh sách người duyệt (config/reviewers.json; "
            "giá trị gốc đã được ẩn để bảo vệ PHI) — người duyệt mặc định tại máy: BAC-SI-TAI-MAY"
        )
    if "danh sách người duyệt" in msg or "mục người duyệt" in msg:
        return "Không xác thực được config/reviewers.json (thiếu tệp hoặc định dạng danh sách người duyệt không hợp lệ)."
    return "Chưa xác thực được danh tính bác sĩ duyệt (giá trị gốc đã được ẩn để bảo vệ PHI)."


def verify_clinician_identity(
    clinician_id: Any,
    reviewers_config_path: Optional[Union[Path, str]] = None,
) -> Tuple[bool, str]:
    """Validate clinician identity strictly via ``ivn.decision.model._validate_reviewer`` (zero PHI echo)."""
    if type(clinician_id) is not str:
        return False, "Mã người duyệt không hợp lệ (giá trị gốc đã được ẩn để bảo vệ PHI)."
    try:
        _decision_model._validate_reviewer(
            clinician_id,
            err_cls=DecisionPanelError,
            context="clinician_id",
            reviewers_path=reviewers_config_path,
        )
    except DecisionPanelError as exc:
        return False, _redact_reviewer_auth_error(exc)
    return True, ""


def _validate_positive_minutes(value: Any, label: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            num = float(stripped)
        except ValueError as exc:
            raise DecisionPanelError(f"{label} phải là số thực > 0 hoặc để trống, nhận {value!r}") from exc
    elif _is_bool_like(value) or not isinstance(value, (int, float)):
        raise DecisionPanelError(f"{label} phải là số thực > 0 hoặc None, nhận {value!r}")
    else:
        num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise DecisionPanelError(f"{label} phải hữu hạn và > 0, nhận {value!r}")
    return num


@dataclass(frozen=True)
class DecisionSlotContext:
    """Data & MRML callback boundary passed from Step 8 shell into ``decision_panel.py``."""

    case_id: str
    site_fdi: int
    clinician_id: str
    decision_result_dict: Dict[str, Any]
    candidates: Sequence[Any]
    decision_config: Any
    plan_tolerance: Any
    knowledge_base: Any
    proposal_record_id: str
    price_catalog: Optional[Dict[str, Any]] = None
    preview_plan_in_3d: Optional[Callable[[Any], None]] = None
    bind_3d_interaction_callback: Optional[Callable[[Callable[..., None]], None]] = None
    on_review_committed: Optional[Callable[[str, Optional[Any]], None]] = None
    reviewers_config_path: Optional[Path] = None
    upstream_approved: bool = True
    budget_vnd: Optional[int] = None
    baseline_minutes: Optional[float] = None
    catalog_items: Optional[Sequence[Any]] = None
    review_graph: Optional[Any] = None
    before_approve: Optional[Callable[[], Optional[str]]] = None


@dataclass(frozen=True)
class ObjectiveColumn:
    """Dynamic objective column descriptor built from ``DecisionConfig.objectives``."""

    metric: str
    sense: str
    label_vi: str
    unit: str
    sense_label_vi: str
    header_text: str


@dataclass(frozen=True)
class ConstraintColumn:
    """Reference constraint column descriptor built from ``DecisionConfig.constraints``."""

    metric: str
    label_vi: str
    unit: str
    constraint_ids: Tuple[str, ...]
    sources: Tuple[str, ...]
    thresholds_text: str


@dataclass(frozen=True)
class CandidateRow:
    """Presentation row for Section A (Pareto), B (Dominated), or C (Rejected)."""

    section: str
    candidate_id: str
    front_index: Optional[int]
    front_label: str
    candidate: Candidate
    geometry_cells: Dict[str, str]
    objective_cells: Dict[str, str]
    constraint_cells: Dict[str, str]
    dominated_by: Tuple[str, ...] = ()
    dominated_by_text: str = ""
    rejection_reasons: Tuple[str, ...] = ()
    rejection_sources: Tuple[str, ...] = ()
    can_flag_violation: bool = True
    requires_override: bool = False
    cost_uncertain_warning: Optional[str] = None
    is_flagged_violation: bool = False


@dataclass(frozen=True)
class DeltaDisplayRow:
    """Formatted row for live ``plan_deltas`` comparison."""

    key: str
    label_vi: str
    before_text: str
    after_text: str
    delta_text: str
    changed: bool


class PlanningTimer:
    """Pure-Python monotonic planning timer with audited state transitions."""

    def __init__(
        self,
        *,
        clock: Optional[Callable[[], float]] = None,
        utc_now: Optional[Callable[[], str]] = None,
    ) -> None:
        self._clock: Callable[[], float] = time.monotonic if clock is None else clock
        self._utc_now: Callable[[], str] = (
            (lambda: datetime.now(timezone.utc).isoformat()) if utc_now is None else utc_now
        )
        self._state: str = TIMER_IDLE
        self._accumulated_seconds: float = 0.0
        self._started_at: Optional[float] = None
        self._audit_log: List[Dict[str, Any]] = []

    @property
    def state(self) -> str:
        return self._state

    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        return list(self._audit_log)

    @property
    def elapsed_seconds(self) -> float:
        if self._state == TIMER_RUNNING and self._started_at is not None:
            delta = float(self._clock()) - self._started_at
            return self._accumulated_seconds + max(0.0, delta)
        return self._accumulated_seconds

    @property
    def planning_minutes(self) -> Optional[float]:
        secs = self.elapsed_seconds
        if not math.isfinite(secs) or secs <= 0.0:
            return None
        mins = float(secs / 60.0)
        if not math.isfinite(mins) or mins <= 0.0:
            return None
        return mins

    @property
    def formatted_mm_ss(self) -> str:
        total = int(round(max(0.0, self.elapsed_seconds)))
        mins, secs = divmod(total, 60)
        return f"{mins:02d}:{secs:02d}"

    def _record_audit(self, action: str, actor: str, extra: Optional[Dict[str, Any]] = None) -> None:
        entry: Dict[str, Any] = {
            "action": action,
            "actor": actor,
            "utc_time": self._utc_now(),
            "elapsed_seconds": self.elapsed_seconds,
        }
        if extra:
            entry.update(extra)
        self._audit_log.append(entry)

    def start(self, actor: str = "") -> None:
        """Start from IDLE (or resume if PAUSED; restarts from 0 if STOPPED)."""
        if self._state == TIMER_RUNNING:
            return
        if self._state == TIMER_PAUSED:
            self.resume(actor=actor)
            return
        if self._state == TIMER_STOPPED:
            self._accumulated_seconds = 0.0
        self._started_at = float(self._clock())
        self._state = TIMER_RUNNING
        self._record_audit("start", actor)

    def pause(self, actor: str = "") -> None:
        """Pause a RUNNING timer and freeze accumulated elapsed seconds."""
        if self._state != TIMER_RUNNING:
            return
        if self._started_at is not None:
            delta = float(self._clock()) - self._started_at
            self._accumulated_seconds += max(0.0, delta)
        self._started_at = None
        self._state = TIMER_PAUSED
        self._record_audit("pause", actor)

    def resume(self, actor: str = "") -> None:
        """Resume a PAUSED timer."""
        if self._state != TIMER_PAUSED:
            return
        self._started_at = float(self._clock())
        self._state = TIMER_RUNNING
        self._record_audit("resume", actor)

    def stop(self, actor: str = "") -> float:
        """Stop the timer and return final elapsed seconds."""
        if self._state == TIMER_RUNNING and self._started_at is not None:
            delta = float(self._clock()) - self._started_at
            self._accumulated_seconds += max(0.0, delta)
        self._started_at = None
        if self._state != TIMER_STOPPED:
            self._state = TIMER_STOPPED
            self._record_audit("stop", actor)
        return self._accumulated_seconds

    def reset(self, actor: str = "") -> None:
        """Reset elapsed seconds to 0 (IDLE) and append mandatory reset audit entry."""
        prev = self.elapsed_seconds
        self._accumulated_seconds = 0.0
        self._started_at = None
        self._state = TIMER_IDLE
        self._record_audit("reset", actor, extra={"previous_seconds": prev})


class DecisionPanelPresenter:
    """Pure-Python presenter managing Step 8 state, validation, deltas, and KB commits."""

    def __init__(
        self,
        context: DecisionSlotContext,
        *,
        review_graph: Optional[ReviewGraph] = None,
        clock: Optional[Callable[[], float]] = None,
        auto_start_timer: bool = False,
    ) -> None:
        self.context = context
        self.review_graph: Optional[ReviewGraph] = (
            review_graph if review_graph is not None else context.review_graph
        )
        self.timer = PlanningTimer(clock=clock)

        self.clinical_warning_banner: str = CLINICAL_WARNING_BANNER_VI
        self.ordering_disclaimer: str = NO_WEIGHTS_DISCLAIMER_VI
        self.ordering_rule: str = ""
        self.engine_version: str = ""
        self.config_version: str = ""

        self.status: str = "READY"
        self.is_blocked: bool = False
        self.is_read_only: bool = False
        self.no_feasible: bool = False
        self.consultation_mode: bool = False
        self.clinician_authorized: bool = False
        self.clinician_auth_message: str = ""

        self.block_reasons: List[str] = []
        self.warnings: List[str] = []
        self.banners: List[Dict[str, str]] = []

        self.pareto_section_expanded: bool = True
        self.dominated_section_collapsed: bool = True
        self.show_constraint_columns: bool = False

        self.candidates_by_id: Dict[str, Candidate] = {}
        self.presented_ids: Tuple[str, ...] = ()
        self.rejected_ids: frozenset[str] = frozenset()
        self.objective_columns: List[ObjectiveColumn] = []
        self.constraint_columns: List[ConstraintColumn] = []
        self.pareto_rows: List[CandidateRow] = []
        self.dominated_rows: List[CandidateRow] = []
        self.rejected_rows: List[CandidateRow] = []

        self.base_candidate_id: Optional[str] = None
        self.base_plan: Optional[ImplantPlan] = None
        self.edited_plan: Optional[ImplantPlan] = None
        self.override_of_rejected: bool = False

        self.deltas: Optional[Dict[str, Any]] = None
        self.changed: List[str] = []
        self.within_tolerance: Optional[bool] = None
        self.reasons: Dict[str, Dict[str, str]] = {}
        self._flagged_ids: List[str] = []
        self.baseline_minutes: Optional[float] = None
        self.baseline_error: Optional[str] = None
        self.cost_catalog_invalid: bool = False

        self.committed_review: Optional[Dict[str, Any]] = None
        self.committed_verdict: Optional[str] = None
        self.committed_plan: Optional[ImplantPlan] = None
        self.step9_unlocked: bool = False

        self._run_startup_gate()
        if not self.is_blocked and not self.is_read_only:
            self._build_columns_and_rows()
            self._init_baseline_from_context()
            if self.context.bind_3d_interaction_callback is not None:
                self.context.bind_3d_interaction_callback(self.on_pose_changed_lps)
            if auto_start_timer:
                self.timer.start(actor=self.context.clinician_id)
        elif self.committed_review is not None:
            # Build read-only table & committed summary when proposal already reviewed (E8)
            if self._try_build_columns_on_readonly():
                self._populate_committed_review_state()

    def _add_banner(self, level: str, code: str, message: str) -> None:
        self.banners.append({"level": level, "code": code, "message": message})
        if level == "warning":
            self.warnings.append(message)

    def _fail_block(self, code: str, reason: str) -> None:
        self.is_blocked = True
        self.is_read_only = True
        self.status = "BLOCKED"
        self.block_reasons.append(reason)
        self._add_banner("error", code, reason)

    def _run_startup_gate(self) -> None:
        ctx = self.context

        # 1. Upstream gate (E4)
        if ctx.upstream_approved is not True:
            self._fail_block(
                "E4",
                "Bước 7 (implant_candidates / augmentation_plan) chưa duyệt hoặc đã lỗi thời (superseded).",
            )
            return

        if self.review_graph is not None:
            if "approved_plan" not in self.review_graph.a:
                self._fail_block("E4", "ReviewGraph thiếu artifact 'approved_plan'.")
                return
            unapproved = [
                dep
                for dep in sorted(self.review_graph.upstream("approved_plan"))
                if self.review_graph.a[dep].state != "approved"
            ]
            if unapproved:
                self._fail_block(
                    "E4",
                    f"Artifact upstream chưa ở trạng thái 'approved': {', '.join(unapproved)}",
                )
                return

        # 2. Pseudonymous case_id & valid FDI site (P0-04: exact type + zero-echo redaction — never echo raw PHI)
        if type(ctx.case_id) is not str or not _CASE_ID_RE.match(ctx.case_id):
            self._fail_block(
                "E4",
                "case_id phải khớp ^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*$ "
                "(không PII; giá trị gốc đã được ẩn để bảo vệ PHI).",
            )
            return
        if type(ctx.site_fdi) is not int or ctx.site_fdi not in _VALID_SITE_FDI:
            self._fail_block("E4", "site_fdi không hợp lệ (giá trị gốc đã được ẩn).")
            return

        # 3. Config & PlanTolerance validation (E5)
        if not isinstance(ctx.decision_config, DecisionConfig):
            self._fail_block("E5", "Thiếu DecisionConfig hợp lệ (không có ngưỡng lâm sàng mặc định).")
            return
        if not isinstance(ctx.plan_tolerance, PlanTolerance):
            self._fail_block("E5", "Thiếu PlanTolerance hợp lệ có người duyệt.")
            return

        # 4. Candidates & DecisionResult integrity (E4)
        if not self._validate_candidates_and_result():
            return

        # 5. KnowledgeBase integrity & proposal_record_id (E3 / E4 / E8)
        kb = ctx.knowledge_base
        if not isinstance(kb, KnowledgeBase) and not (hasattr(kb, "verify") and hasattr(kb, "records")):
            self._fail_block("E3", "KnowledgeBase không hợp lệ.")
            return
        try:
            kb.verify()
            records = kb.records()
        except KnowledgeError as exc:
            self._fail_block("E3", f"Lỗi toàn vẹn kho tri thức EKB (fail-closed): {_sanitize_ui_text(str(exc))}")
            return
        except Exception as exc:  # noqa: BLE001
            self._fail_block("E3", f"Không kiểm tra được kho tri thức EKB: {_sanitize_ui_text(str(exc))}")
            return

        matched = None
        if type(ctx.proposal_record_id) is str and bool(ctx.proposal_record_id.strip()):
            for rec in records:
                rec_id = rec.get("record_id") if isinstance(rec, dict) else None
                if type(rec_id) is str and rec_id == ctx.proposal_record_id:
                    matched = rec
                    break
        if matched is None or matched.get("proposal") is None:
            self._fail_block(
                "E4",
                "Không tìm thấy proposal_record_id hợp lệ trong kho tri thức "
                "(giá trị gốc đã được ẩn để bảo vệ PHI).",
            )
            return

        if matched.get("review") is not None:
            self.committed_review = matched["review"]
            self.is_read_only = True
            self.status = "READ_ONLY_REVIEWED"
            self._add_banner(
                "info",
                "E8",
                "Proposal này đã có quyết định chốt trước đó — mở ở Chế độ Chỉ đọc (tạo proposal mới ở Bước 7 nếu muốn sửa).",
            )

        # 6. Reviewer identity verification (E2: locks Approve & Reject All, allows viewing table)
        ok_auth, auth_msg = verify_clinician_identity(ctx.clinician_id, ctx.reviewers_config_path)
        self.clinician_authorized = ok_auth
        self.clinician_auth_message = auth_msg
        if not ok_auth:
            self._add_banner(
                "error",
                "E2",
                "Chưa xác thực được bác sĩ duyệt từ config/reviewers.json — AI/agent và tài khoản ngoài danh sách bị chặn phê duyệt. "
                f"({auth_msg})",
            )

        # 7. Optional price catalog check (E7)
        if ctx.price_catalog is not None:
            self._validate_price_catalog(ctx.price_catalog)

        # 8. No feasible candidates check (E1)
        fronts = ctx.decision_result_dict["fronts"]
        if len(fronts) == 0:
            self.no_feasible = True
            if self.status == "READY":
                self.status = "NO_FEASIBLE"
            self._add_banner(
                "error",
                "E1",
                "Không có phương án khả thi nào đạt tất cả ràng buộc cứng. Có thể xem Khu vực C, chọn vượt rào (_override), Bác bỏ tất cả (_overall), hoặc quay lại Bước 7.",
            )

    def _validate_candidates_and_result(self) -> bool:
        ctx = self.context
        cands = ctx.candidates
        if not isinstance(cands, Sequence) or isinstance(cands, (str, bytes)):
            self._fail_block("E4", "Danh sách candidates không hợp lệ.")
            return False

        cand_map: Dict[str, Candidate] = {}
        for c in cands:
            if not isinstance(c, Candidate):
                self._fail_block("E4", "Phần tử candidate không hợp lệ (giá trị gốc đã được ẩn để bảo vệ PHI).")
                return False
            if c.id in cand_map:
                self._fail_block("E4", "Trùng mã phương án candidate.id (giá trị gốc đã được ẩn để bảo vệ PHI).")
                return False
            cand_map[c.id] = c

        res = ctx.decision_result_dict
        if not isinstance(res, dict):
            self._fail_block("E4", "decision_result_dict phải là dict từ DecisionResult.to_dict().")
            return False
        missing_keys = [k for k in _REQUIRED_RESULT_KEYS if k not in res]
        if missing_keys:
            self._fail_block("E4", f"decision_result_dict thiếu khóa bắt buộc: {missing_keys}")
            return False

        if res["config_version"] != ctx.decision_config.version:
            self._fail_block(
                "E4",
                "Lệch config_version giữa DecisionResult và DecisionConfig (giá trị gốc đã được ẩn).",
            )
            return False

        res_objs = res["objectives"]
        expected_objs = [{"metric": o.metric, "sense": o.sense} for o in ctx.decision_config.objectives]
        if not isinstance(res_objs, list) or len(res_objs) != len(expected_objs):
            self._fail_block("E4", "Danh sách objectives trong DecisionResult không khớp DecisionConfig.")
            return False
        for got, exp in zip(res_objs, expected_objs):
            if not isinstance(got, dict) or got.get("metric") != exp["metric"] or got.get("sense") != exp["sense"]:
                self._fail_block("E4", "Thứ tự hoặc cặp (metric, sense) trong DecisionResult không khớp DecisionConfig.")
                return False

        fronts = res["fronts"]
        dominated_by = res["dominated_by"]
        rejected = res["rejected"]
        presented = res["presented"]
        if (
            not isinstance(fronts, list)
            or not isinstance(dominated_by, dict)
            or not isinstance(rejected, dict)
            or not isinstance(presented, list)
        ):
            self._fail_block("E4", "Kiểu dữ liệu fronts / dominated_by / rejected / presented không hợp lệ.")
            return False

        fronts_flat: List[str] = []
        for front in fronts:
            if not isinstance(front, list):
                self._fail_block("E4", "Mỗi front trong fronts phải là list.")
                return False
            for cid in front:
                if not isinstance(cid, str) or cid not in cand_map:
                    self._fail_block("E4", "ID trong fronts không tồn tại trong candidates (giá trị gốc đã được ẩn để bảo vệ PHI).")
                    return False
                fronts_flat.append(cid)

        if len(set(fronts_flat)) != len(fronts_flat):
            self._fail_block("E4", "ID bị lặp trong fronts.")
            return False
        if presented != fronts_flat:
            self._fail_block("E4", "presented không khớp thứ tự phẳng của fronts.")
            return False

        for cid, dom_list in dominated_by.items():
            if cid not in cand_map or not isinstance(dom_list, list):
                self._fail_block("E4", "dominated_by chứa khóa hoặc giá trị không hợp lệ (giá trị gốc đã được ẩn để bảo vệ PHI).")
                return False
            for d_id in dom_list:
                if not isinstance(d_id, str) or d_id not in cand_map:
                    self._fail_block("E4", "dominated_by tham chiếu ID không tồn tại trong candidates (giá trị gốc đã được ẩn để bảo vệ PHI).")
                    return False

        for cid, reasons in rejected.items():
            if cid not in cand_map or not isinstance(reasons, list):
                self._fail_block("E4", "rejected chứa khóa hoặc lý do không hợp lệ (giá trị gốc đã được ẩn để bảo vệ PHI).")
                return False

        if set(fronts_flat) & set(rejected.keys()):
            self._fail_block("E4", "Tập fronts và rejected không được giao nhau.")
            return False

        self.candidates_by_id = cand_map
        self.presented_ids = tuple(presented)
        self.rejected_ids = frozenset(rejected.keys())
        self.ordering_rule = str(res["ordering_rule"])
        self.engine_version = str(res["engine_version"])
        self.config_version = str(res["config_version"])
        return True

    def _validate_price_catalog(self, catalog: Dict[str, Any]) -> None:
        try:
            checked_on = catalog.get("checked_on") or catalog.get("valid_to")
            if isinstance(checked_on, str):
                # Validate structure; if today is supplied, enforce date window too
                today = catalog.get("today")
                if isinstance(today, str):
                    load_price_catalog(catalog, today)
                else:
                    load_price_catalog(catalog, checked_on)
            else:
                raise CostError("Bảng giá thiếu ngày hiệu lực")
        except CostError as exc:
            self.cost_catalog_invalid = True
            self._add_banner(
                "warning",
                "E7",
                f"Bảng giá hết hạn/không hợp lệ — ẩn ước tính chi phí ({_sanitize_ui_text(str(exc))}).",
            )

    def _init_baseline_from_context(self) -> None:
        if self.context.baseline_minutes is not None:
            try:
                self.baseline_minutes = _validate_positive_minutes(
                    self.context.baseline_minutes,
                    "baseline_minutes",
                )
            except DecisionPanelError as exc:
                self.baseline_error = str(exc)

    def _try_build_columns_on_readonly(self) -> bool:
        if self.candidates_by_id and isinstance(self.context.decision_config, DecisionConfig):
            self._build_columns_and_rows()
            return True
        return False

    def _build_columns_and_rows(self) -> None:
        cfg: DecisionConfig = self.context.decision_config
        res = self.context.decision_result_dict

        self.objective_columns = []
        obj_metrics = set()
        for obj in cfg.objectives:
            obj_metrics.add(obj.metric)
            label_vi, unit = metric_display_info(obj.metric, obj.label)
            sense_arrow = "↓ Nhỏ hơn tốt hơn" if obj.sense == "min" else "↑ Lớn hơn tốt hơn"
            unit_part = f" [{unit}]" if unit and unit != "bool" else ""
            header = f"{label_vi}{unit_part}\n({sense_arrow} · {obj.metric})"
            self.objective_columns.append(
                ObjectiveColumn(
                    metric=obj.metric,
                    sense=obj.sense,
                    label_vi=label_vi,
                    unit=unit,
                    sense_label_vi=sense_arrow,
                    header_text=header,
                )
            )

        cons_by_metric: Dict[str, List[Any]] = {}
        for cons in cfg.constraints:
            if cons.metric not in obj_metrics:
                cons_by_metric.setdefault(cons.metric, []).append(cons)

        self.constraint_columns = []
        for metric, items in cons_by_metric.items():
            label_vi, unit = metric_display_info(metric)
            self.constraint_columns.append(
                ConstraintColumn(
                    metric=metric,
                    label_vi=label_vi,
                    unit=unit,
                    constraint_ids=tuple(c.id for c in items),
                    sources=tuple(dict.fromkeys(c.source for c in items)),
                    thresholds_text="; ".join(f"{c.id}: {c.op} {c.value}" for c in items),
                )
            )

        fronts: List[List[str]] = res["fronts"]
        dominated_by: Dict[str, List[str]] = res["dominated_by"]
        rejected: Dict[str, List[str]] = res["rejected"]

        self.pareto_rows = []
        self.dominated_rows = []
        for front_num, front_ids in enumerate(fronts, start=1):
            is_pareto = front_num == 1
            for cid in front_ids:
                dom_list = tuple(dominated_by.get(cid, ()))
                dom_text = f"Bị trội bởi: {', '.join(dom_list)}" if dom_list and not is_pareto else ""
                row = self._make_candidate_row(
                    section="A" if is_pareto else "B",
                    cid=cid,
                    front_index=front_num,
                    front_label="Pareto (Front 1)" if is_pareto else f"Front {front_num}",
                    dominated_by=dom_list,
                    dominated_by_text=dom_text,
                    can_flag_violation=True,
                    requires_override=False,
                )
                if is_pareto:
                    self.pareto_rows.append(row)
                else:
                    self.dominated_rows.append(row)

        source_by_cid = {c.id: c.source for c in cfg.constraints}
        self.rejected_rows = []
        for cid, reasons in rejected.items():
            matched_sources: List[str] = []
            for r in reasons:
                prefix = r.split(":", 1)[0].strip() if isinstance(r, str) else ""
                if prefix in source_by_cid:
                    matched_sources.append(source_by_cid[prefix])
            row = self._make_candidate_row(
                section="C",
                cid=cid,
                front_index=None,
                front_label="Bị loại",
                rejection_reasons=tuple(str(r) for r in reasons),
                rejection_sources=tuple(dict.fromkeys(matched_sources)),
                can_flag_violation=False,
                requires_override=True,
            )
            self.rejected_rows.append(row)

    def _make_candidate_row(
        self,
        *,
        section: str,
        cid: str,
        front_index: Optional[int],
        front_label: str,
        dominated_by: Tuple[str, ...] = (),
        dominated_by_text: str = "",
        rejection_reasons: Tuple[str, ...] = (),
        rejection_sources: Tuple[str, ...] = (),
        can_flag_violation: bool = True,
        requires_override: bool = False,
    ) -> CandidateRow:
        cand = self.candidates_by_id[cid]
        plan = cand.plan
        geom_cells = {
            "diameter_mm": format_cell_value(plan.diameter_mm, "mm"),
            "length_mm": format_cell_value(plan.length_mm, "mm"),
            "implant_kind": format_cell_value(plan.implant_kind),
            "catalog_ref": format_cell_value(plan.catalog_ref),
            "graft_type": format_graft_type(plan.graft_type),
            "graft_volume_mm3": format_cell_value(plan.graft_volume_mm3, "mm³"),
        }

        obj_cells: Dict[str, str] = {}
        for col in self.objective_columns:
            raw_val = None if (self.cost_catalog_invalid and col.metric == "estimated_cost_vnd") else cand.metrics.get(col.metric)
            obj_cells[col.metric] = format_cell_value(raw_val, col.unit)

        cons_cells: Dict[str, str] = {}
        for col in self.constraint_columns:
            raw_val = cand.metrics.get(col.metric)
            cons_cells[col.metric] = format_cell_value(raw_val, col.unit)

        uncertain_warn: Optional[str] = None
        if not self.cost_catalog_invalid and cand.metrics.get("cost_has_uncertain_components") is True:
            uncertain_warn = "⚠ Ước lượng (làm tròn 0,5 cm³)"

        return CandidateRow(
            section=section,
            candidate_id=cid,
            front_index=front_index,
            front_label=front_label,
            candidate=cand,
            geometry_cells=geom_cells,
            objective_cells=obj_cells,
            constraint_cells=cons_cells,
            dominated_by=dominated_by,
            dominated_by_text=dominated_by_text,
            rejection_reasons=rejection_reasons,
            rejection_sources=rejection_sources,
            can_flag_violation=can_flag_violation,
            requires_override=requires_override,
            cost_uncertain_warning=uncertain_warn,
            is_flagged_violation=(cid in self._flagged_ids),
        )

    def _populate_committed_review_state(self) -> None:
        rev = self.committed_review
        if not isinstance(rev, dict):
            return
        self.committed_verdict = rev.get("verdict")
        self.base_candidate_id = rev.get("base_candidate_id")
        self.override_of_rejected = bool(rev.get("override_of_rejected", False))
        raw_plan = rev.get("approved_plan")
        if isinstance(raw_plan, dict):
            try:
                self.committed_plan = ImplantPlan.from_dict(raw_plan)
                self.edited_plan = self.committed_plan
            except DecisionError:
                self.committed_plan = None
        if self.base_candidate_id and self.base_candidate_id in self.candidates_by_id:
            self.base_plan = self.candidates_by_id[self.base_candidate_id].plan
        self.deltas = rev.get("deltas")
        self.changed = list(rev.get("changed") or [])
        self.reasons = {
            str(k): dict(v)
            for k, v in (rev.get("reasons") or {}).items()
            if isinstance(v, dict)
        }
        self._flagged_ids = list(dict.fromkeys(rev.get("flagged_violation_ids") or []))
        self.baseline_minutes = rev.get("baseline_minutes")
        self.step9_unlocked = bool(
            self.committed_verdict in ("accepted", "edited") and self.committed_plan is not None
        )

    def _assert_interactive(self) -> None:
        if self.is_blocked:
            raise DecisionPanelError(f"Panel đang ở trạng thái BLOCKED: {'; '.join(self.block_reasons)}")
        if self.is_read_only:
            raise DecisionPanelError("Panel đang ở chế độ chỉ đọc (đã chốt review).")
        if self.consultation_mode:
            raise DecisionPanelError("Chế độ Tư vấn Bệnh nhân không cho phép chỉnh sửa hoặc duyệt.")

    def set_consultation_mode(self, enabled: bool) -> None:
        """Toggle Patient Consultation mode (hides rejected/override/edit controls)."""
        self.consultation_mode = bool(enabled)

    def set_dominated_collapsed(self, collapsed: bool) -> None:
        self.dominated_section_collapsed = bool(collapsed)

    def set_show_constraint_columns(self, show: bool) -> None:
        self.show_constraint_columns = bool(show)

    def set_baseline_minutes(self, value: Optional[Union[float, int, str]]) -> Optional[float]:
        self._assert_interactive()
        try:
            parsed = _validate_positive_minutes(value, "baseline_minutes")
        except DecisionPanelError as exc:
            self.baseline_error = str(exc)
            raise
        self.baseline_minutes = parsed
        self.baseline_error = None
        return parsed

    def start_timer(self) -> None:
        self._assert_interactive()
        self.timer.start(actor=self.context.clinician_id)

    def pause_timer(self) -> None:
        self._assert_interactive()
        self.timer.pause(actor=self.context.clinician_id)

    def resume_timer(self) -> None:
        self._assert_interactive()
        self.timer.resume(actor=self.context.clinician_id)

    def stop_timer(self) -> float:
        self._assert_interactive()
        return self.timer.stop(actor=self.context.clinician_id)

    def reset_timer(self) -> None:
        self._assert_interactive()
        self.timer.reset(actor=self.context.clinician_id)

    @property
    def flagged_violation_ids(self) -> Tuple[str, ...]:
        return tuple(self._flagged_ids)

    @property
    def is_edited(self) -> bool:
        return bool(self.changed)

    @property
    def required_reason_keys(self) -> List[str]:
        keys = list(self.changed)
        if self.override_of_rejected and "_override" not in keys:
            keys.append("_override")
        return keys

    def select_base_candidate(self, cid: str) -> ImplantPlan:
        """Select a base candidate from Section A, B, or (with override flag) Section C."""
        self._assert_interactive()
        if cid not in self.candidates_by_id:
            raise DecisionPanelError(f"Không tìm thấy phương án {cid!r}")
        cand = self.candidates_by_id[cid]
        self.base_candidate_id = cid
        self.base_plan = cand.plan
        self.override_of_rejected = cid in self.rejected_ids
        self.reasons = {}
        self.update_edited_plan(cand.plan)
        return cand.plan

    def update_edited_plan(self, edited_plan: ImplantPlan) -> Dict[str, Any]:
        """Update ``edited_plan`` and compute live deltas exclusively via ``ivn.knowledge.corrections``."""
        self._assert_interactive()
        if self.base_plan is None:
            raise DecisionPanelError("Chưa chọn phương án gốc để hiệu chỉnh.")
        if not isinstance(edited_plan, ImplantPlan):
            raise DecisionPanelError("edited_plan phải là ImplantPlan hợp lệ.")

        deltas = plan_deltas(self.base_plan, edited_plan)
        changed = changed_fields(deltas)
        within_tol = same_plan(self.base_plan, edited_plan, self.context.plan_tolerance)

        self.edited_plan = edited_plan
        self.deltas = deltas
        self.changed = changed
        self.within_tolerance = within_tol

        # Preserve clinician's already-entered reasons for keys still changed/required
        active_keys = set(self.required_reason_keys)
        self.reasons = {k: v for k, v in self.reasons.items() if k in active_keys}

        if self.context.preview_plan_in_3d is not None:
            self.context.preview_plan_in_3d(self.edited_plan)
        return dict(deltas)

    def on_pose_changed_lps(
        self,
        new_platform_lps: Sequence[float],
        new_axis_lps: Sequence[float],
    ) -> ImplantPlan:
        """Handle 3D/MPR pose interaction in CBCT_LPS (mm), preserving full float precision."""
        self._assert_interactive()
        if self.edited_plan is None:
            raise DecisionPanelError("Chưa chọn phương án gốc để chỉnh pose 3D.")
        cur = self.edited_plan
        try:
            updated = ImplantPlan(
                implant_kind=cur.implant_kind,
                diameter_mm=cur.diameter_mm,
                length_mm=cur.length_mm,
                platform_lps=tuple(new_platform_lps),  # type: ignore[arg-type]
                axis_lps=tuple(new_axis_lps),  # type: ignore[arg-type]
                graft_type=cur.graft_type,
                graft_volume_mm3=cur.graft_volume_mm3,
                catalog_ref=cur.catalog_ref,
            )
        except DecisionError as exc:
            # Fail closed: retain previous valid edited_plan
            raise DecisionPanelError(f"Pose 3D không hợp lệ (giữ nguyên kế hoạch cũ): {exc}") from exc
        self.update_edited_plan(updated)
        return updated

    def apply_catalog_item(self, catalog_item: Any) -> ImplantPlan:
        """Apply ``catalog_ref``, ``implant_kind``, ``diameter_mm``, and ``length_mm`` from a CatalogItem."""
        self._assert_interactive()
        if self.edited_plan is None:
            raise DecisionPanelError("Chưa chọn phương án gốc để đổi mã catalog.")
        cur = self.edited_plan
        updated = ImplantPlan(
            implant_kind=getattr(catalog_item, "kind"),
            diameter_mm=getattr(catalog_item, "diameter_mm"),
            length_mm=getattr(catalog_item, "length_mm"),
            platform_lps=cur.platform_lps,
            axis_lps=cur.axis_lps,
            graft_type=cur.graft_type,
            graft_volume_mm3=cur.graft_volume_mm3,
            catalog_ref=getattr(catalog_item, "ref"),
        )
        self.update_edited_plan(updated)
        return updated

    def edit_plan_fields(
        self,
        *,
        implant_kind: Optional[str] = None,
        diameter_mm: Optional[float] = None,
        length_mm: Optional[float] = None,
        graft_type: Optional[str] = None,
        graft_volume_mm3: Any = ...,
        catalog_ref: Any = ...,
    ) -> ImplantPlan:
        """Update inspector fields on ``edited_plan`` while enforcing ``ImplantPlan`` invariants."""
        self._assert_interactive()
        if self.edited_plan is None:
            raise DecisionPanelError("Chưa chọn phương án gốc để chỉnh thông số.")
        cur = self.edited_plan
        new_graft_type = cur.graft_type if graft_type is None else graft_type
        if graft_volume_mm3 is ...:
            new_graft_vol = None if new_graft_type == "none" else cur.graft_volume_mm3
        else:
            new_graft_vol = None if new_graft_type == "none" else graft_volume_mm3
        new_catalog_ref = cur.catalog_ref if catalog_ref is ... else catalog_ref
        if isinstance(new_catalog_ref, str) and not new_catalog_ref.strip():
            new_catalog_ref = None

        updated = ImplantPlan(
            implant_kind=cur.implant_kind if implant_kind is None else implant_kind,
            diameter_mm=cur.diameter_mm if diameter_mm is None else diameter_mm,
            length_mm=cur.length_mm if length_mm is None else length_mm,
            platform_lps=cur.platform_lps,
            axis_lps=cur.axis_lps,
            graft_type=new_graft_type,
            graft_volume_mm3=new_graft_vol,
            catalog_ref=new_catalog_ref,
        )
        self.update_edited_plan(updated)
        return updated

    def reset_edits(self) -> ImplantPlan:
        """Restore ``edited_plan`` back to immutable ``base_plan`` and clear field deltas."""
        self._assert_interactive()
        if self.base_plan is None:
            raise DecisionPanelError("Chưa chọn phương án gốc.")
        self.update_edited_plan(self.base_plan)
        return self.base_plan

    def delta_display_rows(self) -> List[DeltaDisplayRow]:
        """Return formatted rows representing ``plan_deltas(base_plan, edited_plan)``."""
        if self.base_plan is None or self.edited_plan is None or self.deltas is None:
            return []
        b = self.base_plan
        e = self.edited_plan
        d = self.deltas
        changed_set = set(self.changed)

        rows = [
            DeltaDisplayRow(
                key="platform_shift_mm",
                label_vi=FIELD_LABELS_VI["platform_shift_mm"],
                before_text=f"({b.platform_lps[0]:.2f}, {b.platform_lps[1]:.2f}, {b.platform_lps[2]:.2f})",
                after_text=f"({e.platform_lps[0]:.2f}, {e.platform_lps[1]:.2f}, {e.platform_lps[2]:.2f})",
                delta_text=f"{d['platform_shift_mm']:.2f} mm",
                changed=("platform_shift_mm" in changed_set),
            ),
            DeltaDisplayRow(
                key="apex_shift_mm",
                label_vi=FIELD_LABELS_VI["apex_shift_mm"],
                before_text=f"({b.apex_lps[0]:.2f}, {b.apex_lps[1]:.2f}, {b.apex_lps[2]:.2f})",
                after_text=f"({e.apex_lps[0]:.2f}, {e.apex_lps[1]:.2f}, {e.apex_lps[2]:.2f})",
                delta_text=f"{d['apex_shift_mm']:.2f} mm",
                changed=("apex_shift_mm" in changed_set),
            ),
            DeltaDisplayRow(
                key="axis_angle_deg",
                label_vi=FIELD_LABELS_VI["axis_angle_deg"],
                before_text=f"({b.axis_lps[0]:.3f}, {b.axis_lps[1]:.3f}, {b.axis_lps[2]:.3f})",
                after_text=f"({e.axis_lps[0]:.3f}, {e.axis_lps[1]:.3f}, {e.axis_lps[2]:.3f})",
                delta_text=f"{d['axis_angle_deg']:.2f} deg",
                changed=("axis_angle_deg" in changed_set),
            ),
            DeltaDisplayRow(
                key="diameter_mm",
                label_vi=FIELD_LABELS_VI["diameter_mm"],
                before_text=format_cell_value(b.diameter_mm, "mm"),
                after_text=format_cell_value(e.diameter_mm, "mm"),
                delta_text=f"{d['diameter_mm']:+.2f} mm",
                changed=("diameter_mm" in changed_set),
            ),
            DeltaDisplayRow(
                key="length_mm",
                label_vi=FIELD_LABELS_VI["length_mm"],
                before_text=format_cell_value(b.length_mm, "mm"),
                after_text=format_cell_value(e.length_mm, "mm"),
                delta_text=f"{d['length_mm']:+.2f} mm",
                changed=("length_mm" in changed_set),
            ),
            DeltaDisplayRow(
                key="implant_kind_changed",
                label_vi=FIELD_LABELS_VI["implant_kind_changed"],
                before_text=format_cell_value(b.implant_kind),
                after_text=format_cell_value(e.implant_kind),
                delta_text="Đã đổi" if d.get("implant_kind_changed") else "Không đổi",
                changed=("implant_kind_changed" in changed_set),
            ),
            DeltaDisplayRow(
                key="catalog_ref_changed",
                label_vi=FIELD_LABELS_VI["catalog_ref_changed"],
                before_text=format_cell_value(b.catalog_ref),
                after_text=format_cell_value(e.catalog_ref),
                delta_text="Đã đổi" if d.get("catalog_ref_changed") else "Không đổi",
                changed=("catalog_ref_changed" in changed_set),
            ),
            DeltaDisplayRow(
                key="graft_type_changed",
                label_vi=FIELD_LABELS_VI["graft_type_changed"],
                before_text=format_graft_type(b.graft_type),
                after_text=format_graft_type(e.graft_type),
                delta_text="Đã đổi" if d.get("graft_type_changed") else "Không đổi",
                changed=("graft_type_changed" in changed_set),
            ),
        ]

        gv_delta = d.get("graft_volume_mm3")
        gv_none_transition = (b.graft_volume_mm3 is None) != (e.graft_volume_mm3 is None)
        if gv_none_transition:
            gv_delta_text = "Chuyển trạng thái None ↔ số"
        elif gv_delta is None:
            gv_delta_text = UNAVAILABLE_TEXT
        else:
            gv_delta_text = f"{float(gv_delta):+.1f} mm³"

        rows.append(
            DeltaDisplayRow(
                key="graft_volume_changed" if "graft_volume_changed" in changed_set else "graft_volume_mm3",
                label_vi=FIELD_LABELS_VI["graft_volume_mm3"],
                before_text=format_cell_value(b.graft_volume_mm3, "mm³"),
                after_text=format_cell_value(e.graft_volume_mm3, "mm³"),
                delta_text=gv_delta_text,
                changed=(
                    "graft_volume_mm3" in changed_set or "graft_volume_changed" in changed_set
                ),
            )
        )
        return rows

    def set_reason(self, field: str, code: Any, text: Any) -> None:
        """Set structured reason ``{code, text}`` for a changed field, ``_override``, or ``_overall``."""
        self._assert_interactive()
        if not isinstance(field, str) or not field.strip():
            raise DecisionPanelError("Tên mục lý do phải là chuỗi không rỗng.")
        if not isinstance(code, str) or code not in REASON_CODES:
            raise DecisionPanelError(
                f"Mã lý do {code!r} cho {field!r} không hợp lệ; phải thuộc {REASON_CODES}"
            )
        if not isinstance(text, str) or not text.strip():
            raise DecisionPanelError(
                f"Giải thích cho {field!r} phải là chuỗi không rỗng (không chấp nhận None/khoảng trắng)."
            )
        self.reasons[field] = {"code": code, "text": text.strip()}

    def clear_reason(self, field: str) -> None:
        self.reasons.pop(field, None)

    def _is_reason_valid(self, field: str) -> bool:
        entry = self.reasons.get(field)
        if not isinstance(entry, dict):
            return False
        code = entry.get("code")
        text = entry.get("text")
        return isinstance(code, str) and code in REASON_CODES and isinstance(text, str) and bool(text.strip())

    def missing_reason_fields(self) -> List[str]:
        return [k for k in self.required_reason_keys if not self._is_reason_valid(k)]

    def toggle_violation_flag(self, cid: str, flagged: Optional[bool] = None) -> Tuple[str, ...]:
        """Flag/unflag a presented candidate (Section A or B only), deduplicated in presentation order."""
        self._assert_interactive()
        if cid not in self.presented_ids:
            raise DecisionPanelError(
                f"Không thể gắn cờ vi phạm cho {cid!r}: chỉ các phương án trong Front A/B (presented) được gắn cờ."
            )
        current = set(self._flagged_ids)
        target = (cid not in current) if flagged is None else bool(flagged)
        if target:
            current.add(cid)
        else:
            current.discard(cid)
        # Deduplicated and preserving deterministic presented order
        self._flagged_ids = [pid for pid in self.presented_ids if pid in current]
        self._refresh_row_flags()
        return tuple(self._flagged_ids)

    def _refresh_row_flags(self) -> None:
        flagged_set = set(self._flagged_ids)
        self.pareto_rows = [
            CandidateRow(**{**vars(r), "is_flagged_violation": (r.candidate_id in flagged_set)})
            for r in self.pareto_rows
        ]
        self.dominated_rows = [
            CandidateRow(**{**vars(r), "is_flagged_violation": (r.candidate_id in flagged_set)})
            for r in self.dominated_rows
        ]

    def can_approve(self) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        if self.is_blocked:
            reasons.extend(self.block_reasons or ["Panel đang BLOCKED"])
        if self.is_read_only and not self.is_blocked:
            reasons.append("Panel đang ở chế độ chỉ đọc")
        if self.consultation_mode:
            reasons.append("Chế độ Tư vấn Bệnh nhân khóa phê duyệt")
        if not self.clinician_authorized:
            reasons.append(self.clinician_auth_message or "Danh tính bác sĩ chưa được xác thực")
        if self.base_candidate_id is None or self.edited_plan is None:
            reasons.append("Chưa chọn phương án gốc")
        if self.baseline_error is not None:
            reasons.append(self.baseline_error)
        missing = self.missing_reason_fields()
        if missing:
            reasons.append(f"Thiếu mã/giải thích lý do cho: {', '.join(missing)}")
        return (len(reasons) == 0), reasons

    def can_reject_all(self) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        if self.is_blocked:
            reasons.extend(self.block_reasons or ["Panel đang BLOCKED"])
        if self.is_read_only and not self.is_blocked:
            reasons.append("Panel đang ở chế độ chỉ đọc")
        if self.consultation_mode:
            reasons.append("Chế độ Tư vấn Bệnh nhân khóa thao tác")
        if not self.clinician_authorized:
            reasons.append(self.clinician_auth_message or "Danh tính bác sĩ chưa được xác thực")
        if self.baseline_error is not None:
            reasons.append(self.baseline_error)
        if not self._is_reason_valid("_overall"):
            reasons.append("Cần nhập lý do tổng '_overall'")
        return (len(reasons) == 0), reasons

    def _validate_reviewer_for_commit(self, reviewer: Optional[str]) -> str:
        actor = self.context.clinician_id if reviewer is None else reviewer
        if type(actor) is not str:
            raise DecisionPanelError("Mã người duyệt không hợp lệ (giá trị gốc đã được ẩn để bảo vệ PHI).")
        try:
            actor = _decision_model._validate_reviewer(
                actor,
                err_cls=DecisionPanelError,
                context="reviewer",
                reviewers_path=self.context.reviewers_config_path,
            )
        except DecisionPanelError as exc:
            raise DecisionPanelError(_redact_reviewer_auth_error(exc)) from exc
        if self.review_graph is not None:
            if "approved_plan" not in self.review_graph.a:
                raise DecisionPanelError("ReviewGraph thiếu artifact 'approved_plan'.")
            bad_upstream = [
                dep
                for dep in sorted(self.review_graph.upstream("approved_plan"))
                if self.review_graph.a[dep].state != "approved"
            ]
            if bad_upstream:
                raise DecisionPanelError(f"Upstream của approved_plan chưa duyệt: {bad_upstream}")
            art_state = self.review_graph.a["approved_plan"].state
            if art_state not in ("draft_ai", "edited_by_clinician", "under_review"):
                raise DecisionPanelError(
                    f"approved_plan đang ở trạng thái {art_state!r}, không thể phê duyệt/từ chối."
                )
        return actor

    def _commit_review_graph_approve(self, actor: str, verdict: str) -> None:
        if self.review_graph is None:
            return
        art = self.review_graph.a["approved_plan"]
        if verdict == "edited" and art.state in ("draft_ai", "under_review"):
            self.review_graph.transition("approved_plan", "edited_by_clinician", by=actor, note="WP16b edited")
            art = self.review_graph.a["approved_plan"]
        if art.state in ("draft_ai", "edited_by_clinician"):
            self.review_graph.transition("approved_plan", "under_review", by=actor, note="WP16b review")
        self.review_graph.transition("approved_plan", "approved", by=actor, note=f"WP16b {verdict}")

    def _commit_review_graph_reject(self, actor: str) -> None:
        if self.review_graph is None:
            return
        art = self.review_graph.a["approved_plan"]
        if art.state == "edited_by_clinician":
            self.review_graph.transition("approved_plan", "under_review", by=actor, note="WP16b reject_all")
        self.review_graph.transition("approved_plan", "rejected", by=actor, note="WP16b rejected_all")

    def approve(
        self,
        reviewer: Optional[str] = None,
        baseline_minutes: Optional[Union[float, int, str]] = None,
    ) -> Dict[str, Any]:
        """Validate reviewer, reasons, and timer, then record review to KnowledgeBase."""
        self._assert_interactive()
        if self.context.before_approve is not None:
            try:
                block_reason = self.context.before_approve()
            except Exception as exc:  # noqa: BLE001 - fail closed before KB/graph write
                block_reason = str(exc) or type(exc).__name__
            if block_reason:
                raise DecisionPanelError(str(block_reason))
        actor = self._validate_reviewer_for_commit(reviewer)

        if self.base_candidate_id is None or self.base_plan is None or self.edited_plan is None:
            raise DecisionPanelError("Chưa chọn phương án gốc để duyệt.")

        deltas = plan_deltas(self.base_plan, self.edited_plan)
        changed = changed_fields(deltas)
        self.deltas = deltas
        self.changed = changed

        req_keys = list(changed)
        if self.override_of_rejected and "_override" not in req_keys:
            req_keys.append("_override")
        missing = [k for k in req_keys if not self._is_reason_valid(k)]
        if missing:
            raise DecisionPanelError(f"Thiếu mã/giải thích lý do bắt buộc cho: {missing}")

        if baseline_minutes is not None:
            eff_baseline = _validate_positive_minutes(baseline_minutes, "baseline_minutes")
        elif self.baseline_error is not None:
            raise DecisionPanelError(self.baseline_error)
        else:
            eff_baseline = self.baseline_minutes

        # Stop timer before committing
        if self.timer.state in (TIMER_RUNNING, TIMER_PAUSED):
            self.timer.stop(actor=actor)
        planning_minutes = self.timer.planning_minutes

        verdict = "accepted" if not changed else "edited"
        payload_reasons = {k: dict(self.reasons[k]) for k in req_keys}

        try:
            kb_out = self.context.knowledge_base.record_review(
                self.context.proposal_record_id,
                reviewer=actor,
                verdict=verdict,
                base_candidate_id=self.base_candidate_id,
                approved_plan=self.edited_plan,
                reasons=payload_reasons,
                flagged_violation_ids=list(self._flagged_ids),
                planning_minutes=planning_minutes,
                baseline_minutes=eff_baseline,
                reviewers_path=self.context.reviewers_config_path,
            )
        except KnowledgeError as exc:
            self._add_banner("error", "E3", f"Ghi kho tri thức thất bại (fail-closed): {_sanitize_ui_text(str(exc))}")
            raise

        self._commit_review_graph_approve(actor, verdict)
        if self.context.on_review_committed is not None:
            self.context.on_review_committed(verdict, self.edited_plan)

        self.is_read_only = True
        self.status = "READ_ONLY_REVIEWED"
        self.committed_verdict = verdict
        self.committed_plan = self.edited_plan
        self.step9_unlocked = True

        return {
            "verdict": verdict,
            "reviewer": actor,
            "base_candidate_id": self.base_candidate_id,
            "approved_plan": self.edited_plan,
            "deltas": kb_out["deltas"],
            "changed": kb_out["changed"],
            "override_of_rejected": kb_out["override_of_rejected"],
            "flagged_violation_ids": tuple(self._flagged_ids),
            "planning_minutes": planning_minutes,
            "baseline_minutes": eff_baseline,
            "step9_unlocked": True,
        }

    def reject_all(
        self,
        reviewer: Optional[str] = None,
        overall_code: str = "",
        overall_text: str = "",
        custom_plan: Optional[ImplantPlan] = None,
        baseline_minutes: Optional[Union[float, int, str]] = None,
    ) -> Dict[str, Any]:
        """Reject all AI candidates with mandatory ``_overall`` reason and optional custom plan."""
        self._assert_interactive()
        actor = self._validate_reviewer_for_commit(reviewer)

        if not isinstance(overall_code, str) or overall_code not in REASON_CODES:
            raise DecisionPanelError(
                f"Mã lý do '_overall' không hợp lệ: {overall_code!r}; phải thuộc {REASON_CODES}"
            )
        if not isinstance(overall_text, str) or not overall_text.strip():
            raise DecisionPanelError("Giải thích '_overall' không được rỗng hoặc None.")
        if custom_plan is not None and not isinstance(custom_plan, ImplantPlan):
            raise DecisionPanelError("custom_plan phải là ImplantPlan hợp lệ hoặc None.")

        if baseline_minutes is not None:
            eff_baseline = _validate_positive_minutes(baseline_minutes, "baseline_minutes")
        elif self.baseline_error is not None:
            raise DecisionPanelError(self.baseline_error)
        else:
            eff_baseline = self.baseline_minutes

        if self.timer.state in (TIMER_RUNNING, TIMER_PAUSED):
            self.timer.stop(actor=actor)
        planning_minutes = self.timer.planning_minutes

        overall_reason = {"code": overall_code, "text": overall_text.strip()}
        self.reasons["_overall"] = overall_reason

        try:
            self.context.knowledge_base.record_review(
                self.context.proposal_record_id,
                reviewer=actor,
                verdict="rejected_all",
                base_candidate_id=None,
                approved_plan=custom_plan,
                reasons={"_overall": overall_reason},
                flagged_violation_ids=list(self._flagged_ids),
                planning_minutes=planning_minutes,
                baseline_minutes=eff_baseline,
                reviewers_path=self.context.reviewers_config_path,
            )
        except KnowledgeError as exc:
            self._add_banner("error", "E3", f"Ghi kho tri thức thất bại (fail-closed): {_sanitize_ui_text(str(exc))}")
            raise

        self._commit_review_graph_reject(actor)
        if self.context.on_review_committed is not None:
            self.context.on_review_committed("rejected_all", custom_plan)

        self.is_read_only = True
        self.status = "READ_ONLY_REVIEWED"
        self.committed_verdict = "rejected_all"
        self.committed_plan = custom_plan
        # Step 9 remains locked on rejected_all (even with custom_plan, per WP16b SPEC §5.2)
        self.step9_unlocked = False

        return {
            "verdict": "rejected_all",
            "reviewer": actor,
            "base_candidate_id": None,
            "approved_plan": custom_plan,
            "reasons": {"_overall": overall_reason},
            "flagged_violation_ids": tuple(self._flagged_ids),
            "planning_minutes": planning_minutes,
            "baseline_minutes": eff_baseline,
            "step9_unlocked": False,
        }


class DecisionPanelWidget:
    """Thin Qt 5.15 / PythonQt widget delegating 100% of logic to ``DecisionPanelPresenter``.

    Imports ``qt`` / ``ctk`` only when available inside 3D Slicer; instantiates
    cleanly outside Slicer with ``self.widget is None``. Uses zero ``qt.Signal``.
    """

    def __init__(
        self,
        presenter: Optional[DecisionPanelPresenter] = None,
        parent: Any = None,
    ) -> None:
        self.presenter = presenter
        self.parent = parent
        self.widget: Any = None
        self.read_only: bool = False
        self._callbacks: Dict[str, List[Callable[..., None]]] = {}

        self._banners_label: Any = None
        self._disclaimer_label: Any = None
        self._timer_label: Any = None
        self._qtimer: Any = None
        self._baseline_input: Any = None
        self._pareto_table: Any = None
        self._dominated_box: Any = None
        self._dominated_table: Any = None
        self._rejected_frame: Any = None
        self._rejected_table: Any = None
        self._stale_label: Any = None
        self._override_banner: Any = None
        self._delta_table: Any = None
        self._reasons_layout: Any = None
        self._approve_btn: Any = None
        self._reject_all_btn: Any = None
        self._overall_code_combo: Any = None
        self._overall_text_edit: Any = None
        self._patient_summary_label: Any = None

        if _HAS_QT:
            self._build_ui()
            self.refresh()

    def dispose(self) -> None:
        """Gỡ widget khỏi giao diện (dừng timer, rời layout cha, deleteLater). Idempotent."""
        if self._qtimer is not None:
            try:
                self._qtimer.stop()
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                _LOGGER.debug("DecisionPanelWidget.dispose: stop qtimer skipped (%s)", type(exc).__name__)
            self._qtimer = None
        w = self.widget
        self.widget = None
        if w is not None:
            try:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                _LOGGER.debug("DecisionPanelWidget.dispose: widget teardown skipped (%s)", type(exc).__name__)

    def register_callback(self, event: str, fn: Callable[..., None]) -> None:
        self._callbacks.setdefault(event, []).append(fn)

    def _emit_callback(self, event: str, *args: Any) -> None:
        for fn in self._callbacks.get(event, ()):
            fn(*args)

    def set_presenter(self, presenter: DecisionPanelPresenter) -> None:
        self.presenter = presenter
        self.refresh()

    def set_read_only(self, read_only: bool) -> None:
        self.read_only = bool(read_only)
        if self.presenter is not None:
            self.presenter.set_consultation_mode(self.read_only)
        self.refresh()

    def _apply_font_fallback(self, widget: Any) -> None:
        if not _HAS_QT or widget is None:
            return
        font = widget.font
        font.setFamily("Segoe UI, .AppleSystemUIFont, Arial, Helvetica Neue, DejaVu Sans")
        widget.setFont(font)

    def _build_ui(self) -> None:
        root = qt.QWidget(self.parent)
        self._apply_font_fallback(root)
        layout = qt.QVBoxLayout(root)

        warn = qt.QLabel(CLINICAL_WARNING_BANNER_VI)
        warn.setStyleSheet("background-color: #7c2d12; color: #ffffff; font-weight: bold; padding: 6px;")
        warn.setWordWrap(True)
        layout.addWidget(warn)

        self._disclaimer_label = qt.QLabel(NO_WEIGHTS_DISCLAIMER_VI)
        self._disclaimer_label.setStyleSheet("background-color: #1e3a8a; color: #ffffff; padding: 6px;")
        self._disclaimer_label.setWordWrap(True)
        layout.addWidget(self._disclaimer_label)

        self._banners_label = qt.QLabel("")
        self._banners_label.setWordWrap(True)
        layout.addWidget(self._banners_label)

        self._patient_summary_label = qt.QLabel("")
        self._patient_summary_label.setWordWrap(True)
        self._patient_summary_label.setVisible(False)
        layout.addWidget(self._patient_summary_label)

        # Timer bar
        timer_row = qt.QHBoxLayout()
        self._timer_label = qt.QLabel("00:00 (IDLE)")
        timer_row.addWidget(self._timer_label)
        for label, action in (
            ("Bắt đầu / Tiếp tục", self._on_timer_start),
            ("Tạm dừng", self._on_timer_pause),
            ("Kết thúc", self._on_timer_stop),
            ("Đặt lại", self._on_timer_reset),
        ):
            btn = qt.QPushButton(label)
            btn.clicked.connect(action)
            timer_row.addWidget(btn)
        timer_row.addWidget(qt.QLabel("Ước tính thông thường (phút):"))
        self._baseline_input = qt.QLineEdit()
        self._baseline_input.setPlaceholderText("VD: 30")
        self._baseline_input.textChanged.connect(self._on_baseline_changed)
        timer_row.addWidget(self._baseline_input)
        layout.addLayout(timer_row)

        # Section A: Pareto Front 1 (expanded by default)
        pareto_title = qt.QLabel("Khu vực A — Tập Pareto (Front 1)")
        pareto_title.setStyleSheet("font-weight: bold;")
        layout.addWidget(pareto_title)
        self._pareto_table = qt.QTableWidget()
        layout.addWidget(self._pareto_table)

        # Section B: Dominated Front 2+ (collapsed by default)
        self._dominated_box = ctk.ctkCollapsibleButton()
        self._dominated_box.text = "Khu vực B — Phương án bị trội (Front 2+: 0 phương án) — Nhấn để mở rộng"
        self._dominated_box.collapsed = True
        dom_layout = qt.QVBoxLayout(self._dominated_box)
        self._dominated_table = qt.QTableWidget()
        dom_layout.addWidget(self._dominated_table)
        layout.addWidget(self._dominated_box)

        # Section C: Rejected (separated)
        self._rejected_frame = qt.QFrame()
        self._rejected_frame.setStyleSheet("border: 1px solid #b91c1c; padding: 4px;")
        rej_layout = qt.QVBoxLayout(self._rejected_frame)
        rej_title = qt.QLabel("Khu vực C — Phương án bị loại (Ràng buộc cứng)")
        rej_title.setStyleSheet("color: #b91c1c; font-weight: bold;")
        rej_layout.addWidget(rej_title)
        self._rejected_table = qt.QTableWidget()
        rej_layout.addWidget(self._rejected_table)
        layout.addWidget(self._rejected_frame)

        self._override_banner = qt.QLabel(
            "CẢNH BÁO LÂM SÀNG: Phương án này đã bị loại vì vi phạm ràng buộc cứng hoặc thiếu chỉ số. "
            "Để phê duyệt, bắt buộc nhập mã lý do và giải thích '_override'."
        )
        self._override_banner.setStyleSheet("background-color: #991b1b; color: #ffffff; padding: 6px;")
        self._override_banner.setWordWrap(True)
        self._override_banner.setVisible(False)
        layout.addWidget(self._override_banner)

        self._stale_label = qt.QLabel("")
        self._stale_label.setStyleSheet("background-color: #b45309; color: #ffffff; padding: 4px;")
        self._stale_label.setWordWrap(True)
        self._stale_label.setVisible(False)
        layout.addWidget(self._stale_label)

        self._delta_table = qt.QTableWidget()
        layout.addWidget(self._delta_table)

        reasons_group = qt.QWidget()
        self._reasons_layout = qt.QVBoxLayout(reasons_group)
        layout.addWidget(reasons_group)

        # Approve & Reject All actions
        action_row = qt.QHBoxLayout()
        reset_btn = qt.QPushButton("Khôi phục phương án gốc (Reset Edits)")
        reset_btn.clicked.connect(self._on_reset_edits)
        action_row.addWidget(reset_btn)

        self._approve_btn = qt.QPushButton("Duyệt (Approve)")
        self._approve_btn.clicked.connect(self._on_approve)
        action_row.addWidget(self._approve_btn)

        self._reject_all_btn = qt.QPushButton("Bác bỏ tất cả (Reject All)")
        self._reject_all_btn.clicked.connect(self._on_reject_all)
        action_row.addWidget(self._reject_all_btn)
        layout.addLayout(action_row)

        overall_row = qt.QHBoxLayout()
        overall_row.addWidget(qt.QLabel("Lý do bác bỏ tất cả (_overall):"))
        self._overall_code_combo = qt.QComboBox()
        self._overall_code_combo.addItem("-- Chọn mã lý do --", "")
        for code in REASON_CODES:
            self._overall_code_combo.addItem(f"{code} — {REASON_CODE_LABELS_VI.get(code, code)}", code)
        overall_row.addWidget(self._overall_code_combo)
        self._overall_text_edit = qt.QLineEdit()
        self._overall_text_edit.setPlaceholderText("Giải thích bắt buộc khi Bác bỏ tất cả...")
        overall_row.addWidget(self._overall_text_edit)
        layout.addLayout(overall_row)

        self._qtimer = qt.QTimer(root)
        self._qtimer.setInterval(1000)
        self._qtimer.timeout.connect(self._on_timer_tick)
        self._qtimer.start()

        self.widget = root

    def _on_timer_tick(self) -> None:
        if not _HAS_QT or self.presenter is None or self._timer_label is None:
            return
        self._timer_label.setText(f"{self.presenter.timer.formatted_mm_ss} ({self.presenter.timer.state})")

    def _on_timer_start(self) -> None:
        if self.presenter is not None:
            try:
                self.presenter.start_timer()
            except DecisionPanelError as exc:
                self._show_error(str(exc))
            self._on_timer_tick()

    def _on_timer_pause(self) -> None:
        if self.presenter is not None:
            try:
                self.presenter.pause_timer()
            except DecisionPanelError as exc:
                self._show_error(str(exc))
            self._on_timer_tick()

    def _on_timer_stop(self) -> None:
        if self.presenter is not None:
            try:
                self.presenter.stop_timer()
            except DecisionPanelError as exc:
                self._show_error(str(exc))
            self._on_timer_tick()

    def _on_timer_reset(self) -> None:
        if self.presenter is not None:
            try:
                self.presenter.reset_timer()
            except DecisionPanelError as exc:
                self._show_error(str(exc))
            self._on_timer_tick()

    def _on_baseline_changed(self, text: str) -> None:
        if self.presenter is None:
            return
        try:
            self.presenter.set_baseline_minutes(text)
            if self._baseline_input is not None:
                self._baseline_input.setStyleSheet("")
        except DecisionPanelError:
            if self._baseline_input is not None:
                self._baseline_input.setStyleSheet("border: 1px solid #dc2626;")
        self._refresh_action_buttons()

    def _on_reset_edits(self) -> None:
        if self.presenter is None:
            return
        try:
            self.presenter.reset_edits()
            self.refresh()
        except DecisionPanelError as exc:
            self._show_error(str(exc))

    def _on_approve(self) -> None:
        if self.presenter is None:
            return
        try:
            result = self.presenter.approve()
            self._emit_callback("approved", result)
            self.refresh()
        except (DecisionPanelError, KnowledgeError, ReviewError) as exc:
            self._show_error(str(exc))

    def _on_reject_all(self) -> None:
        if self.presenter is None:
            return
        code = self._overall_code_combo.currentData if self._overall_code_combo is not None else ""
        text = self._overall_text_edit.text if self._overall_text_edit is not None else ""
        try:
            result = self.presenter.reject_all(overall_code=code, overall_text=text)
            self._emit_callback("rejected_all", result)
            self.refresh()
        except (DecisionPanelError, KnowledgeError, ReviewError) as exc:
            self._show_error(str(exc))

    def _show_error(self, message: str) -> None:
        if self._banners_label is not None:
            self._banners_label.setText(f"LỖI: {message}")

    def _refresh_action_buttons(self) -> None:
        if not _HAS_QT or self.presenter is None:
            return
        ok_app, _ = self.presenter.can_approve()
        ok_rej, _ = self.presenter.can_reject_all()
        if self._approve_btn is not None:
            self._approve_btn.setEnabled(ok_app)
        if self._reject_all_btn is not None:
            self._reject_all_btn.setEnabled(ok_rej)

    def refresh(self) -> None:
        """Synchronize Qt controls from ``DecisionPanelPresenter`` state."""
        if not _HAS_QT or self.presenter is None:
            return
        p = self.presenter
        self._on_timer_tick()

        if self._disclaimer_label is not None:
            self._disclaimer_label.setText(
                f"{p.ordering_disclaimer}\n"
                f"(ordering_rule={p.ordering_rule} · Engine {p.engine_version} · "
                f"Config {p.config_version})"
            )

        if self._banners_label is not None:
            banner_lines = [f"[{b['code']}] {b['message']}" for b in p.banners]
            self._banners_label.setText("\n".join(banner_lines))

        consult = p.consultation_mode
        if self._dominated_box is not None:
            self._dominated_box.setVisible(not consult)
            self._dominated_box.text = (
                f"Khu vực B — Phương án bị trội (Front 2+: {len(p.dominated_rows)} phương án) — Nhấn để mở rộng"
            )
        if self._rejected_frame is not None:
            self._rejected_frame.setVisible(not consult)
        if self._override_banner is not None:
            self._override_banner.setVisible((not consult) and p.override_of_rejected)
        if self._stale_label is not None:
            show_stale = (not consult) and p.is_edited and p.base_candidate_id is not None
            self._stale_label.setVisible(show_stale)
            if show_stale:
                self._stale_label.setText(
                    f"Bạn đang hiệu chỉnh so với phương án gốc {p.base_candidate_id}. "
                    "Các chỉ số trong bảng là của phương án gốc và KHÔNG tự cập nhật trong UI."
                )

        if self._patient_summary_label is not None:
            self._patient_summary_label.setVisible(consult)
            if consult:
                if p.committed_plan is not None and p.committed_verdict in ("accepted", "edited"):
                    self._patient_summary_label.setText(
                        f"Phương án đã duyệt ({p.committed_verdict}): "
                        f"{p.committed_plan.implant_kind} Ø{p.committed_plan.diameter_mm}×{p.committed_plan.length_mm} mm"
                    )
                else:
                    self._patient_summary_label.setText("Chưa có phương án được duyệt để trình bày.")

        self._populate_candidate_table(self._pareto_table, p.pareto_rows, section="A", consult=consult)
        self._populate_candidate_table(self._dominated_table, p.dominated_rows, section="B", consult=consult)
        self._populate_candidate_table(self._rejected_table, p.rejected_rows, section="C", consult=consult)
        self._populate_delta_table(consult=consult)
        self._rebuild_reason_controls(consult=consult)
        self._refresh_action_buttons()

    def _populate_candidate_table(
        self,
        table: Any,
        rows: Sequence[CandidateRow],
        *,
        section: str,
        consult: bool,
    ) -> None:
        if table is None or self.presenter is None:
            return
        p = self.presenter
        headers = ["Chọn", "ID", "Front"]
        if section == "B":
            headers.append("Bị trội bởi")
        elif section == "C":
            headers.extend(["Lý do bị loại", "Nguồn ngưỡng", "Thao tác"])
        if section in ("A", "B") and not consult:
            headers.append("Cờ vi phạm")
        headers.extend(
            [
                "Đường kính",
                "Chiều dài",
                "Loại implant",
                "Mã catalog",
                "Loại ghép",
                "Thể tích ghép",
            ]
        )
        for col in p.objective_columns:
            headers.append(col.header_text)
        if p.show_constraint_columns:
            for ccol in p.constraint_columns:
                headers.append(f"{ccol.label_vi} [{ccol.unit}]" if ccol.unit else ccol.label_vi)

        table.clear()
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setRowCount(len(rows))

        for r_idx, row in enumerate(rows):
            c_idx = 0
            if section in ("A", "B"):
                btn = qt.QPushButton("Đang chọn" if p.base_candidate_id == row.candidate_id else "Chọn")
                btn.setEnabled((not p.is_blocked) and (not p.is_read_only) and (not consult))
                btn.clicked.connect(lambda _checked=False, cid=row.candidate_id: self._on_select_candidate(cid))
                table.setCellWidget(r_idx, c_idx, btn)
            else:
                preview_btn = qt.QPushButton("Xem 3D")
                preview_btn.setEnabled(not consult)
                preview_btn.clicked.connect(
                    lambda _checked=False, plan=row.candidate.plan: self._on_preview_rejected(plan)
                )
                table.setCellWidget(r_idx, c_idx, preview_btn)
            c_idx += 1

            table.setItem(r_idx, c_idx, qt.QTableWidgetItem(row.candidate_id))
            c_idx += 1
            table.setItem(r_idx, c_idx, qt.QTableWidgetItem(row.front_label))
            c_idx += 1

            if section == "B":
                table.setItem(r_idx, c_idx, qt.QTableWidgetItem(row.dominated_by_text))
                c_idx += 1
            elif section == "C":
                table.setItem(r_idx, c_idx, qt.QTableWidgetItem("; ".join(row.rejection_reasons)))
                c_idx += 1
                table.setItem(r_idx, c_idx, qt.QTableWidgetItem("; ".join(row.rejection_sources)))
                c_idx += 1
                ovr_btn = qt.QPushButton("Chọn vượt rào (Override)")
                ovr_btn.setEnabled((not p.is_blocked) and (not p.is_read_only) and (not consult))
                ovr_btn.clicked.connect(lambda _checked=False, cid=row.candidate_id: self._on_select_candidate(cid))
                table.setCellWidget(r_idx, c_idx, ovr_btn)
                c_idx += 1

            if section in ("A", "B") and not consult:
                cb = qt.QCheckBox()
                cb.setChecked(row.is_flagged_violation)
                cb.setEnabled((not p.is_blocked) and (not p.is_read_only))
                cb.toggled.connect(
                    lambda checked, cid=row.candidate_id: self._on_toggle_flag(cid, checked)
                )
                table.setCellWidget(r_idx, c_idx, cb)
                c_idx += 1

            for g_key in ("diameter_mm", "length_mm", "implant_kind", "catalog_ref", "graft_type", "graft_volume_mm3"):
                table.setItem(r_idx, c_idx, qt.QTableWidgetItem(row.geometry_cells[g_key]))
                c_idx += 1
            for col in p.objective_columns:
                val_text = row.objective_cells[col.metric]
                if col.metric == "estimated_cost_vnd" and row.cost_uncertain_warning:
                    val_text = f"{val_text} ({row.cost_uncertain_warning})"
                table.setItem(r_idx, c_idx, qt.QTableWidgetItem(val_text))
                c_idx += 1
            if p.show_constraint_columns:
                for ccol in p.constraint_columns:
                    table.setItem(r_idx, c_idx, qt.QTableWidgetItem(row.constraint_cells[ccol.metric]))
                    c_idx += 1

    def _populate_delta_table(self, *, consult: bool) -> None:
        if self._delta_table is None or self.presenter is None:
            return
        self._delta_table.setVisible(not consult)
        if consult:
            return
        rows = self.presenter.delta_display_rows()
        self._delta_table.clear()
        self._delta_table.setColumnCount(4)
        self._delta_table.setHorizontalHeaderLabels(["Thông số", "Trước (Gốc)", "Sau (Hiệu chỉnh)", "Độ lệch"])
        self._delta_table.setRowCount(len(rows))
        for idx, drow in enumerate(rows):
            self._delta_table.setItem(idx, 0, qt.QTableWidgetItem(drow.label_vi))
            self._delta_table.setItem(idx, 1, qt.QTableWidgetItem(drow.before_text))
            self._delta_table.setItem(idx, 2, qt.QTableWidgetItem(drow.after_text))
            self._delta_table.setItem(idx, 3, qt.QTableWidgetItem(drow.delta_text))

    def _rebuild_reason_controls(self, *, consult: bool) -> None:
        if self._reasons_layout is None or self.presenter is None:
            return
        while self._reasons_layout.count() > 0:
            item = self._reasons_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if consult:
            return
        p = self.presenter
        for field_key in p.required_reason_keys:
            row_widget = qt.QWidget()
            row_layout = qt.QHBoxLayout(row_widget)
            lbl = qt.QLabel(FIELD_LABELS_VI.get(field_key, field_key))
            combo = qt.QComboBox()
            combo.addItem("-- Chọn mã lý do --", "")
            for code in REASON_CODES:
                combo.addItem(f"{code} — {REASON_CODE_LABELS_VI.get(code, code)}", code)
            existing = p.reasons.get(field_key, {})
            if existing.get("code") in REASON_CODES:
                combo.setCurrentIndex(REASON_CODES.index(existing["code"]) + 1)
            text_edit = qt.QLineEdit(existing.get("text", ""))
            text_edit.setPlaceholderText("Nhập giải thích chuyên môn (bắt buộc)...")

            def _apply_reason(_val: Any = None, fk: str = field_key, cb: Any = combo, te: Any = text_edit) -> None:
                c = cb.currentData
                t = te.text
                if c in REASON_CODES and isinstance(t, str) and t.strip():
                    try:
                        p.set_reason(fk, c, t)
                    except DecisionPanelError:
                        pass
                else:
                    p.clear_reason(fk)
                self._refresh_action_buttons()

            combo.currentIndexChanged.connect(_apply_reason)
            text_edit.textChanged.connect(_apply_reason)
            row_layout.addWidget(lbl)
            row_layout.addWidget(combo)
            row_layout.addWidget(text_edit)
            self._reasons_layout.addWidget(row_widget)

    def _on_select_candidate(self, cid: str) -> None:
        if self.presenter is None:
            return
        try:
            self.presenter.select_base_candidate(cid)
            self.refresh()
        except DecisionPanelError as exc:
            self._show_error(str(exc))

    def _on_preview_rejected(self, plan: ImplantPlan) -> None:
        if self.presenter is not None and self.presenter.context.preview_plan_in_3d is not None:
            self.presenter.context.preview_plan_in_3d(plan)

    def _on_toggle_flag(self, cid: str, checked: bool) -> None:
        if self.presenter is None:
            return
        try:
            self.presenter.toggle_violation_flag(cid, flagged=checked)
            self._refresh_action_buttons()
        except DecisionPanelError as exc:
            self._show_error(str(exc))


class DecisionPanelPlaceholder:
    """Backwards-compatible Step 8 Decision Panel slot (WP-03 / SPEC I017).

    Preserves the ``DecisionSlotContext`` / ``DecisionPanelPlaceholder`` API
    imported by ``ui/main_shell.py`` and ``tests/test_slicer_shell.py``, while
    hosting ``DecisionPanelPresenter`` and ``DecisionPanelWidget`` when a full
    clinical context is bound.
    """

    spec_reference: str = I017_SPEC_REF

    def __init__(self, parent: Any = None) -> None:
        self.context: Optional[DecisionSlotContext] = None
        self.read_only: bool = False
        self.presenter: Optional[DecisionPanelPresenter] = None
        self.panel_widget: Optional[DecisionPanelWidget] = None
        self.widget: Any = None
        self._info_label: Any = None
        self._status_label: Any = None
        if _HAS_QT:
            self._build_qt_widget(parent)

    def _build_qt_widget(self, parent: Any) -> None:
        widget = qt.QWidget(parent)
        layout = qt.QVBoxLayout(widget)
        title = qt.QLabel("Bước 8 — Bảng quyết định phương án (WP-16b / SPEC I017)")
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

    def clear(self) -> None:
        """Bỏ hẳn nội dung đã nạp (bảng quyết định, presenter, context) về trạng thái chờ."""
        if self.panel_widget is not None:
            self.panel_widget.dispose()
        self.panel_widget = None
        self.presenter = None
        self.context = None
        if self._status_label is not None:
            self._status_label.setText("Chưa nạp DecisionSlotContext.")

    def bind_context(self, context: DecisionSlotContext) -> None:
        """Bind context & MRML callbacks; initializes Presenter when full domain objects are provided.

        Luôn dọn nội dung cũ trước (gọi lại không nhân đôi bảng; ca mới không còn bảng của ca cũ).
        """
        self.clear()
        self.context = context
        if (
            isinstance(context.decision_config, DecisionConfig)
            and isinstance(context.plan_tolerance, PlanTolerance)
            and context.knowledge_base is not None
        ):
            self.presenter = DecisionPanelPresenter(context)
            self.presenter.set_consultation_mode(self.read_only)
            if _HAS_QT and self.widget is not None:
                self.panel_widget = DecisionPanelWidget(self.presenter, parent=self.widget)
                if self.panel_widget.widget is not None:
                    self.widget.layout().addWidget(self.panel_widget.widget)
        if self._status_label is not None:
            self._status_label.setText(self.summary_text())

    def set_read_only(self, read_only: bool) -> None:
        """Disable clinician editing/approval controls in Patient Consultation mode."""
        self.read_only = bool(read_only)
        if self.presenter is not None:
            self.presenter.set_consultation_mode(self.read_only)
        if self.panel_widget is not None:
            self.panel_widget.set_read_only(self.read_only)
        if self.widget is not None:
            self.widget.setEnabled(not self.read_only)

    def summary_text(self) -> str:
        if self.context is None:
            return f"Slot Bước 8 chờ dữ liệu DecisionResult ({self.spec_reference})."
        raw_cid = self.context.case_id
        safe_case_id = (
            raw_cid
            if (type(raw_cid) is str and _CASE_ID_RE.match(raw_cid) is not None)
            else "<case_id đã ẩn>"
        )
        raw_fdi = self.context.site_fdi
        safe_fdi = (
            str(raw_fdi)
            if (type(raw_fdi) is int and raw_fdi in _VALID_SITE_FDI)
            else "<FDI đã ẩn>"
        )
        cands = self.context.candidates
        n_cands = len(cands) if isinstance(cands, Sequence) and not isinstance(cands, (str, bytes)) else 0
        res_dict = self.context.decision_result_dict if isinstance(self.context.decision_result_dict, dict) else {}
        raw_fronts = res_dict.get("fronts")
        fronts = raw_fronts if isinstance(raw_fronts, Sequence) and not isinstance(raw_fronts, (str, bytes)) else ()
        first_front = (
            fronts[0]
            if len(fronts) > 0 and isinstance(fronts[0], Sequence) and not isinstance(fronts[0], (str, bytes))
            else ()
        )
        n_pareto = len(first_front)
        raw_rejected = res_dict.get("rejected")
        n_rejected = len(raw_rejected) if isinstance(raw_rejected, dict) else 0
        blocked_tag = " | BLOCKED" if (self.presenter is not None and self.presenter.status == "BLOCKED") else ""
        return (
            f"Ca {safe_case_id} | FDI {safe_fdi}{blocked_tag} | "
            f"Ứng viên: {n_cands}, Pareto: {n_pareto}, Bị loại: {n_rejected} | "
            f"Spec: {self.spec_reference}"
        )


__all__ = [
    "CLINICAL_WARNING_BANNER_VI",
    "ConstraintColumn",
    "CandidateRow",
    "DecisionPanelError",
    "DecisionPanelPlaceholder",
    "DecisionPanelPresenter",
    "DecisionPanelWidget",
    "DecisionSlotContext",
    "DeltaDisplayRow",
    "FIELD_LABELS_VI",
    "GRAFT_TYPE_LABELS_VI",
    "I017_SPEC_REF",
    "METRIC_DISPLAY_INFO",
    "NO_WEIGHTS_DISCLAIMER_VI",
    "ObjectiveColumn",
    "PlanningTimer",
    "REASON_CODE_LABELS_VI",
    "TIMER_IDLE",
    "TIMER_PAUSED",
    "TIMER_RUNNING",
    "TIMER_STOPPED",
    "UNAVAILABLE_TEXT",
    "format_cell_value",
    "format_graft_type",
    "metric_display_info",
    "verify_clinician_identity",
]
