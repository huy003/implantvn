"""Presentation state for the four pages. Authority stays in ShellSession."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .implant_edit import FAIL, PASS
from .workflow_gate import STEPS

TITLES = ("Chuẩn bị ca", "Đặt implant", "Tạo máng", "Xuất STL và phiếu ca")
PAGE_STEPS = ((1, 2, 3, 4), (5, 6, 7, 8), (7,), (9,))


def page_for_step(step: int) -> int:
    """The persisted S7 always opens on the implant, never on an old preview."""
    if isinstance(step, bool) or not isinstance(step, int):
        raise ValueError("Bước không hợp lệ")
    return next(i for i, steps in enumerate(PAGE_STEPS, 1) if step in steps)


def next_action_vi(session: Any, page: int, *, preview_ready: bool = False, busy: bool = False) -> str:
    """One short cue for the compact view. Never infer approval from a preview."""
    if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= len(TITLES):
        raise ValueError("Trang không hợp lệ")
    if session.layers.mode != "clinician":
        return "Chỉ xem trong chế độ tư vấn."
    if session.gate.is_intake_blocked is not False:
        return "Kiểm tra lại dữ liệu đầu vào."
    if session.demo_bundle is None:
        return "Chọn và mở ca."
    if busy:
        return "Chờ xử lý hoặc hủy tác vụ."
    if session.needs_clinic_segmentation():
        return "Kiểm tra phân đoạn CBCT."
    if not session.demo_mode:
        if page == 3:
            return "Kiểm tra quyền xuất máng."
        if session.gate.step_status(session.current_step).state != "approved":
            return f"Rà soát mục {session.current_step} trước khi tiếp tục."
    if page == 1:
        return "Kiểm tra khớp IOS–CBCT." if session.is_real_case() else "Kiểm tra dữ liệu ca phantom."
    if page == 2:
        return "Chỉnh trụ và xem cảnh báo an toàn."
    if not session.is_real_case():
        return "Kiểm tra quyền xuất PDF."
    if session.current_real_pose() is None:
        return "Đặt trụ trước khi tạo máng."
    if not session.demo_mode:
        return "Kiểm tra gói xuất nghiên cứu."
    if not preview_ready:
        return "Xem trước máng nháp."
    return "Kiểm tra máng trước khi xuất." if page == 3 else "Xuất gói nháp STL và PDF."


@dataclass(frozen=True)
class PageState:
    page: int
    step: int
    next_step: Optional[int]
    blocked: str = ""
    repair: Optional[int] = None
    note: str = ""

    @property
    def available(self) -> bool:
        return not self.blocked


def page_state(session: Any, page: int, tool: Optional[int] = None) -> PageState:
    """Resolve a request without changing the selection, mode or graph."""
    if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= len(PAGE_STEPS):
        raise ValueError("Trang không hợp lệ")
    steps = PAGE_STEPS[page - 1]
    if tool is not None and (
        isinstance(tool, bool) or not isinstance(tool, int)
        or (tool not in steps and (page, tool) != (2, 2))
    ):
        raise ValueError("Công cụ không thuộc trang")
    todo = next((s.index for s in STEPS if session.gate.step_status(s.index).state != "approved"
                 and session.step_available_strict(s.index)), None)
    if tool is not None:
        target = tool
    elif session.demo_mode:
        target = (1, 7, 7, 9)[page - 1]
    else:
        target = next((i for i in steps if session.gate.step_status(i).state != "approved"
                       and session.step_available_strict(i)), steps[0])
    if session.layers.mode != "clinician":
        return PageState(page, target, todo, "Chế độ tư vấn chỉ cho phép xem.")
    if session.demo_bundle is None and target != 1:
        return PageState(page, target, todo, "Mở ca trước khi tiếp tục.", 1)
    if session.gate.is_intake_blocked:
        return PageState(page, target, todo, session.locked_message(1), 1)
    if not session.step_available(target):
        deps = session.blocking_steps(target)
        repair = next((i for i in deps if session.step_available_strict(i)), None)
        missing = session.real_missing(target)
        if repair is None and missing:
            repair = next((idx for prefix, idx in (("Mốc L1:", 3), ("Mốc L2:", 3),
                           ("Mốc L3:", 3), ("Mốc L8:", 5)) if missing[0].startswith(prefix)), None)
        return PageState(page, target, todo, missing[0] if missing else session.locked_message(target), repair)
    return PageState(page, target, todo, note=session.missing_note(target) or "")


def safety_feedback(editor: Any, session: Any) -> tuple[str, str]:
    """Never carry a verdict from another pose or present draft masks as certified."""
    if editor is None:
        return "wait", "Chưa có vị trí implant."
    if editor.pending or not editor.report_is_current:
        return "wait", "Đang đo lại. Số đo trước đã hết hiệu lực."
    report = editor.last_report
    if report is not None and report.verdict == FAIL:
        reasons = [r.line_vi() for r in report.rows if r.status == FAIL]
        return "fail", "Không đạt. " + (reasons[0] if reasons else "Kiểm tra lại vị trí và cỡ trụ.")
    if (editor.preview_only or report is None or report.verdict != PASS or session.demo_mode
            or session.is_real_case() or not session.step_available_strict(7)):
        return "wait", "Ước lượng, chưa duyệt. An toàn chưa xác định (UNKNOWN)."
    return "pass", "Đạt các kiểm tra đã cấu hình trên phantom."


def case_line(session: Any) -> str:
    bundle = session.demo_bundle
    if bundle is None:
        return "Chưa mở ca"
    jaw = {"mandible": "Hàm dưới", "maxilla": "Hàm trên", "both": "Hai hàm"}.get(bundle.pathway, "Chưa rõ hàm")
    fdi = session.real_fdi_confirmed if session.is_real_case() else session.site_fdi
    return f"{bundle.case_id} · {jaw} · FDI {fdi or 'chưa xác nhận'}"
