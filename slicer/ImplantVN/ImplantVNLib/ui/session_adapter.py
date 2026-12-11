"""A11-09: nối SessionPanel (Lưu/Mở/Hoàn tác/Làm lại) vào shell Slicer thật. Không cần Qt để import/kiểm thử.

``ShellSessionAdapter`` là bộ nối cảnh: áp snapshot ``CADState`` lên editor implant (A10-01) và danh sách cửa sổ máng
(A11-05) với callback chỉnh sửa bị chặn (``suppressed``), nên khôi phục KHÔNG tạo chỉnh sửa hay duyệt nào.
Version mới của ReviewGraph do ``CADCommandStack`` ghi (các lần duyệt của version cũ không được phục hồi).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from ..logic.implant_edit import EditPose
from ..logic.session_state import CADState, SessionState, SessionStateError
from .session_panel import SessionPanel, capture_shell_session, restore_shell_session


def default_bundle_dir(bundle: Any) -> Path:
    """Thư mục bundle chuẩn trên đĩa của ca đang nạp (demo hoặc ca thật ẩn danh)."""
    key = str(bundle.case_key)
    if getattr(bundle, "is_real", False):
        from ..logic.real_sample import real_bundle_dir

        return real_bundle_dir(key)
    from ..logic.demo_case import bundle_dir_for

    return bundle_dir_for(key)


class ShellSessionAdapter:
    """Gom các callback của SessionPanel cho một ``ShellSession`` + hai panel CAD.

    editor_provider(): PlacementEditor của ca (hoặc None: ca thật/chưa nạp). window_step_provider(): GuideWindowStep.
    """

    def __init__(
        self,
        session: Any,
        *,
        editor_provider: Callable[[], Any],
        window_step_provider: Callable[[], Any],
        actor_provider: Callable[[], str],
        status: Callable[[str], None],
        refresh: Callable[[], None],
        scene_loader: Optional[Callable[[Any], Any]] = None,
        scene_sync: Optional[Callable[[Any], None]] = None,
        bundle_dir_provider: Callable[[Any], Path] = default_bundle_dir,
        on_applied: Optional[Callable[[], None]] = None,
        on_installed: Optional[Callable[[], None]] = None,
    ) -> None:
        self.session = session
        self._editor = editor_provider
        self._windows = window_step_provider
        self._status = status
        self._scene_loader = scene_loader
        self._scene_sync = scene_sync
        self._bundle_dir = bundle_dir_provider
        self._on_applied = on_applied
        self._on_installed = on_installed
        self.suppressed = False
        self.panel = SessionPanel(
            capture=self.capture,
            install=self.install,
            apply_cad=self.apply_cad,
            actor_provider=actor_provider,
            status=status,
            before_action=self._flush_editor,
            refresh=refresh,
            can_edit=self.can_edit,
        )

    # --- điều kiện / dữ liệu ------------------------------------------------
    def can_edit(self) -> bool:
        s = self.session
        return s.demo_bundle is not None and getattr(s.layers, "mode", "clinician") == "clinician"

    def _flush_editor(self) -> None:
        editor = self._editor()
        if editor is not None:
            editor.flush()

    def baseline_cad(self) -> CADState:
        pose = None
        bundle = self.session.demo_bundle
        try:
            pose = EditPose.from_pose(bundle.selected_implant)
        except Exception:  # noqa: BLE001 — ca chưa có implant đề xuất: không theo dõi pose
            pose = None
        return CADState(implant_pose=pose)

    def bind_case(self) -> None:
        """Gọi sau MỌI lần nạp ca thường: lịch sử lệnh mới + danh sách cửa sổ máng trống."""
        s = self.session
        self._set_windows(())
        state = SessionState(
            case_id=s.case_id, data_kind=s.demo_bundle.data_kind, bundle_ref="bundle",
            gate=s.gate, cad=self.baseline_cad(), current_step=s.current_step, site_fdi=s.site_fdi,
        )
        self.panel.bind_case(state)

    # --- SessionPanel callbacks ---------------------------------------------
    def capture(self, path: Path, cad: CADState) -> SessionState:
        return capture_shell_session(self.session, path, self._bundle_dir(self.session.demo_bundle), cad)

    def install(self, state: SessionState, bundle: Any) -> None:
        scene = None
        if self._scene_loader is not None:
            scene = self._scene_loader(bundle)
        restore_shell_session(self.session, state, bundle, scene)
        if self._scene_sync is not None and scene is not None:
            self._scene_sync(scene)
        if self._on_installed is not None:
            self._on_installed()
        self.apply_cad(state.cad)

    def _set_windows(self, windows: Any) -> None:
        step = self._windows()
        if step is not None:
            step.restore_windows(windows)

    def apply_cad(self, cad: CADState) -> None:
        """Áp snapshot lên cảnh/editor với observer bị chặn: không tạo chỉnh sửa hay duyệt."""
        was, self.suppressed = self.suppressed, True
        try:
            editor = self._editor()
            if editor is not None and cad.implant_pose is not None and not editor.current_pose.same_as(cad.implant_pose):
                editor.restore_pose(cad.implant_pose)
            self._set_windows(cad.guide_windows)
        finally:
            self.suppressed = was
        if self._on_applied is not None:
            self._on_applied()

    # --- điểm chốt chỉnh sửa (editor/panel gọi) -------------------------------
    def _record(self, **changes: Any) -> None:
        if self.suppressed:
            return
        panel = self.panel
        try:
            panel.record_edit(replace(panel.current_cad, **changes), applied="guide_windows" not in changes)
        except Exception as exc:  # noqa: BLE001 — từ chối (thiếu mã bác sĩ, chế độ chỉ đọc): trả cảnh về snapshot đang ghi
            self._status(f"BLOCKED: {exc}")
            try:
                self.apply_cad(panel.current_cad)
            except SessionStateError:
                pass

    def on_implant_commit(self, pose: EditPose) -> None:
        """PlacementEditor đã ghi version + hiện pose: chỉ đưa vào lịch sử Hoàn tác/Làm lại."""
        self._record(implant_pose=pose)

    def on_windows_changed(self) -> None:
        if not self.suppressed:
            self._flush_editor()  # chốt chỉnh tay implant đang chờ debounce trước khi chụp snapshot mới
        step = self._windows()
        self._record(guide_windows=tuple(step.windows))
