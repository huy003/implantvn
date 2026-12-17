"""Áp trạng thái implant, ống thần kinh, đăng ký và cửa sổ máng lên cảnh Slicer.

Khi phát lại lệnh, chỉ CADCommandStack ghi phiên bản mới vào ReviewGraph.
Khi mở phiên, giữ nguyên lịch sử duyệt và tạo ngăn xếp lệnh trống.
"""
from __future__ import annotations

from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from ..logic.implant_edit import Debouncer, EditPose
from ..logic.real_sample import CLINIC_DATA_KIND
from ..logic.session_state import CADState, SessionState, SessionStateError, _manifest_sha256
from ..logic.workflow_gate import WorkflowGate
from .session_panel import SessionPanel, capture_shell_session, restore_shell_session


def default_bundle_dir(bundle: Any) -> Path:
    """Thư mục bundle chuẩn trên đĩa của ca đang nạp (demo hoặc ca thật ẩn danh)."""
    key = str(bundle.case_key)
    if getattr(bundle, "is_real", False):
        from ..logic.real_sample import real_bundle_dir

        if getattr(bundle, "out_dir", None) and bundle.out_dir != Path("."):
            return bundle.out_dir
        return real_bundle_dir(key)
    from ..logic.demo_case import bundle_dir_for

    return bundle_dir_for(key)


class _SessionDebounce:
    """Each scheduled edit owns a single-use Debouncer and its pending flag.

    A timeout already queued by Qt can only call the retired instance's
    _fire. It cannot see the pending flag of an edit made after Undo.
    """

    def __init__(self, previous: Debouncer) -> None:
        self.active = previous
        self.delay_ms = previous.delay_ms
        self._factory = type(previous._timer)
        self._callback = previous._callback

    @property
    def _timer(self) -> Any:
        """Expose the current timer to callers inspecting the original Debouncer."""
        return self.active._timer

    @property
    def pending(self) -> bool:
        return self.active.pending

    def schedule(self) -> None:
        self.cancel()
        if hasattr(self.active._timer, "deleteLater"):
            self.active._timer.deleteLater()
        self.active = Debouncer(self._callback, self.delay_ms, self._factory)
        self.active.schedule()

    def cancel(self) -> None:
        self.active.cancel()

    def flush(self) -> None:
        self.active.flush()


def _guard_timer(editor: Any) -> None:
    debounce = getattr(editor, "_debounce", None)
    if isinstance(debounce, Debouncer) and debounce._timer is not None:
        editor._debounce = _SessionDebounce(debounce)


class _ShellPanel(SessionPanel):
    """Offer a separate local-reference action while the shell hides bundle export."""

    _clinic_save = None

    def attach(self, layout: Any) -> None:
        import qt

        super().attach(layout)
        self._clinic_save = qt.QPushButton("Lưu phiên tại máy")
        self._clinic_save.setToolTip("Chỉ lưu tham chiếu ca phòng khám. Mở lại cần đúng kho ca tại máy.")
        self._clinic_save.clicked.connect(lambda _checked=False: self._file_dialog(True))
        self.widget.layout().insertWidget(0, self._clinic_save)
        self.refresh()

    def refresh(self) -> None:
        super().refresh()
        if self._clinic_save is not None:
            self._clinic_save.setVisible(self._bound is not None and self._bound.data_kind == CLINIC_DATA_KIND)


def _rows(points: Any) -> tuple:
    return tuple(tuple(float(x) for x in p) for p in points)


def _replace_points(node: Any, points: tuple) -> None:
    import vtk
    from ivn.frames import lps_to_ras_points

    node.RemoveAllControlPoints()
    if points:
        for xyz in lps_to_ras_points(points):
            node.AddControlPoint(vtk.vtkVector3d(*xyz))


class ShellSessionAdapter:
    """Gom các callback của SessionPanel cho một ShellSession và các panel CAD."""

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
        # Step 7 may attach after bind_case and be edited before any widget signal.
        session.on_plan_edit_attached = _guard_timer
        _guard_timer(session.plan_edit)
        self._editor = editor_provider
        self._windows = window_step_provider
        self._status = status
        self._scene_loader = scene_loader
        self._scene_sync = scene_sync
        self._bundle_dir = bundle_dir_provider
        self._on_applied = on_applied
        self._on_installed = on_installed
        # main_shell supplies its bound refresh method after building all step panels.
        self._shell = getattr(refresh, "__self__", None)
        self._canal = getattr(self._shell, "canal_panel", None)
        self._reg = getattr(session, "registration_panel", None)
        self._sync_timer = None
        self._observed_node = None
        self._versions = {}
        self._recording_inputs = False
        self.suppressed = False
        self.panel = _ShellPanel(
            capture=self.capture,
            install=self.install,
            apply_cad=self.apply_cad,
            actor_provider=actor_provider,
            status=status,
            before_action=self._flush_editor,
            has_pending=self.has_pending_edits,
            refresh=refresh,
            can_edit=self.can_edit,
            live_gate=lambda: self.session.gate,
        )
        if self._reg is not None and self._canal is not None:
            self._connect_inputs()

    def _connect_inputs(self) -> None:
        import qt

        reg = self._reg
        self._sync_timer = qt.QTimer(reg.widget)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.timeout.connect(self._sync_after_edit)
        self._canal._timer.timeout.connect(self._queue_sync)
        reg._timer.timeout.connect(self._queue_sync)
        reg._mesh.currentIndexChanged.connect(self._queue_sync)
        reg._mode.currentIndexChanged.connect(self._queue_sync)
        for axis in reg._axes:
            axis.valueChanged.connect(self._queue_sync)
        for button in reg.widget.findChildren(qt.QPushButton):
            button.clicked.connect(self._queue_sync)
        self._shell.real_seed_panel.button.clicked.connect(self._queue_sync)
        # Preview-only editors never attach to session.plan_edit.
        panel = self._shell.implant_edit_panel
        for field in panel._edit_widgets:
            signal = field.currentIndexChanged if field is panel.catalog_combo else field.valueChanged
            signal.connect(lambda *_: _guard_timer(panel.editor))

    def _sync_after_edit(self) -> None:
        from ivn.reg import RegistrationError

        try:
            self._sync_inputs()
        except (RegistrationError, ValueError, RuntimeError) as exc:
            # An MRML fiducial may still be in preview. The next point event
            # retries, while explicit Save/Undo/Redo propagate the error.
            self._status(f"BLOCKED: {exc}")

    def _queue_sync(self, *_args: Any) -> None:
        if not self.suppressed and not self._reg._updating and self.panel._stack is not None:
            self._sync_timer.start(0)

    def _watch_landmarks(self) -> None:
        reg = self._reg
        if reg is None or not reg._markup_nodes or reg._markup_nodes[0] is self._observed_node:
            return
        self._observed_node = reg._markup_nodes[0]
        for node in reg._markup_nodes:
            for event in (node.PointModifiedEvent, node.PointAddedEvent, node.PointRemovedEvent):
                node.AddObserver(event, self._queue_sync)

    def _registration(self) -> dict:
        reg = self._reg
        if not reg._mesh_index:
            return dict(registration_mesh_index=None, registration_matrix_lps=None,
                        registration_landmarks_lps=((), (), (), ()))
        pose = reg._preview_pose
        return dict(registration_mesh_index=reg._mesh_index - 1,
                    registration_matrix_lps=None if pose is None else _rows(pose),
                    registration_landmarks_lps=tuple(_rows(reg._points(i)) for i in range(4)))

    def _canal_inputs(self) -> dict:
        from ivn.frames import ras_to_lps_points

        scene = self._canal._scene
        if scene is None:
            return dict(canal_points_lps=(), canal_radius_mm=None)
        points = scene.read_points_ras()
        if not len(points):
            return dict(canal_points_lps=(), canal_radius_mm=None)
        return dict(canal_points_lps=_rows(ras_to_lps_points(points)),
                    canal_radius_mm=float(self._canal._radius.value))

    def _remember_versions(self) -> None:
        self._versions = {k: (a.version, a.state) for k, a in self.session.gate.graph.a.items()}

    def _live_edit(self, artifact: str, changes: dict, *, automatic: bool = False) -> None:
        cad = self.panel.current_cad
        target = replace(cad, **changes)
        if target == cad:
            return
        art = self.session.gate.graph.a[artifact]
        versioned = (art.state == "edited_by_clinician"
                     and self._versions.get(artifact) != (art.version, art.state))
        self._recording_inputs = True
        try:
            self.panel.record_edit(target, applied=versioned or automatic)
        finally:
            self._recording_inputs = False
        self._remember_versions()

    def _sync_inputs(self) -> None:
        """Collect pending panel edits before the next snapshot, even in the same Qt turn."""
        if self._sync_timer is not None:
            self._sync_timer.stop()
        s = self.session
        if (self.suppressed or self.panel._bound is None or self.panel._bound.gate is not s.gate
                or not self.can_edit()
                or getattr(s.gate, "is_intake_blocked", None) is not False):
            return
        if s.is_real_case() and s.real_seed is not None:
            editor = self._editor()
            _guard_timer(editor)
            if editor is None or not editor.pending:
                self._live_edit("implant_candidates", {"implant_pose": s.current_real_pose()})
        if self._canal is not None and self._canal._bundle is s.demo_bundle and self._canal._scene is not None:
            self._canal._update_draft()
            self._live_edit("anatomy_canal", self._canal_inputs())
        reg = self._reg
        if reg is not None and reg._bundle is s.demo_bundle and s.is_real_case():
            self._watch_landmarks()
            values = self._registration()
            auto = reg._auto_pose is not None and reg._preview_pose is reg._auto_pose
            self._live_edit("registration", values, automatic=auto and not any(values["registration_landmarks_lps"]))

    # --- điều kiện / dữ liệu ------------------------------------------------
    def can_edit(self) -> bool:
        s = self.session
        return s.demo_bundle is not None and getattr(s.layers, "mode", "clinician") == "clinician"

    def has_pending_edits(self) -> bool:
        """True when an editor or panel has a queued/unflushed CAD edit not yet in the stack."""
        editor = getattr(self.session, "plan_edit", None)
        if editor is not None and getattr(editor, "pending", False):
            return True
        if self._shell is not None:
            panel_editor = getattr(getattr(self._shell, "implant_edit_panel", None), "editor", None)
            if panel_editor is not None and getattr(panel_editor, "pending", False):
                return True
        if self._sync_timer is not None and self._sync_timer.isActive():
            return True
        if self._canal is not None and getattr(getattr(self._canal, "_timer", None), "pending", False):
            return True
        reg = self._reg
        if reg is not None:
            reg_timer = getattr(reg, "_timer", None)
            if reg_timer is not None and (getattr(reg_timer, "pending", False) or (
                hasattr(reg_timer, "isActive") and reg_timer.isActive()
            )):
                return True
        s = self.session
        if (s.is_real_case() and s.real_seed is not None and self.panel._stack is not None
                and s.current_real_pose() != self.panel.current_cad.implant_pose):
            return True
        return False

    def _flush_editor(self) -> None:
        editor = self._editor()
        if editor is not None:
            _guard_timer(editor)
            editor.flush()
        self._sync_inputs()

    def baseline_cad(self) -> CADState:
        bundle = self.session.demo_bundle
        initial = self.session.real_seed if self.session.is_real_case() else getattr(bundle, "selected_implant", None)
        pose = EditPose.from_pose(initial) if initial is not None else None
        reg = self._reg
        inputs = self._registration() if reg is not None and reg._bundle is bundle else {}
        return CADState(implant_pose=pose, **inputs)

    def bind_case(self) -> None:
        """Gọi sau MỌI lần nạp ca thường: lịch sử lệnh mới + danh sách cửa sổ máng trống."""
        s = self.session
        if self._sync_timer is not None:
            self._sync_timer.stop()
        self._observed_node = None
        self._remember_versions()
        _guard_timer(s.plan_edit)
        self._watch_landmarks()
        self._set_windows(())
        clinic = s.is_clinic_case()
        state = SessionState(
            case_id=s.case_id, data_kind=s.demo_bundle.data_kind,
            bundle_ref=s.demo_bundle.case_key if clinic else "bundle",
            gate=s.gate, cad=self.baseline_cad(), current_step=s.current_step, site_fdi=s.site_fdi,
            bundle_manifest_sha256=_manifest_sha256(s.demo_bundle.out_dir) if clinic else None,
        )
        self.panel.bind_case(state)

    # --- SessionPanel callbacks ---------------------------------------------
    def capture(self, path: Path, cad: CADState) -> SessionState:
        s = self.session
        bundle = s.demo_bundle
        if s.is_clinic_case():
            from ..logic.clinic_case_import import validate_clinic_identity

            validate_clinic_identity(bundle)
            return SessionState(s.case_id, CLINIC_DATA_KIND, bundle.case_key, s.gate, cad,
                                s.current_step, s.site_fdi, s.real_fdi_confirmed_by)
        return capture_shell_session(s, path, self._bundle_dir(bundle), cad)

    def install(self, state: SessionState, bundle: Any) -> None:
        if self._sync_timer is not None:
            self._sync_timer.stop()
            self._shell._before_case_change(opening_clinic=state.data_kind == CLINIC_DATA_KIND)
            # The saved IOS transform wins over automatic demo registration.
            self._reg._auto_done_for = bundle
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

    def _restore_registration(self, cad: CADState) -> None:
        import numpy as np

        reg = self._reg
        if reg is None or not self.session.is_real_case():
            return
        reg._timer.stop()
        reg.refresh()
        if all(getattr(cad, key) == value for key, value in self._registration().items()):
            return
        self.session.registration_qc = None
        index = 0 if cad.registration_mesh_index is None else cad.registration_mesh_index + 1
        if reg._mesh_index != index:
            # Selection normally invalidates the review graph. Build nodes on
            # the live scene with a detached gate during snapshot playback.
            session = reg.session
            reg.session = copy(session)
            reg.session.gate = WorkflowGate(pathway=session.gate.pathway)
            try:
                reg._select_mesh_impl(index, actor="system")
            finally:
                reg.session = session
            if reg._mesh_index != index or (index and len(reg._markup_nodes) != 4):
                raise SessionStateError("Không thể khôi phục lưới IOS của phiên.")
            reg._mesh.blockSignals(True)
            reg._mesh.setCurrentIndex(index)
            reg._mesh.blockSignals(False)
        reg._drop_pose()
        reg.last_proposal = None
        reg._updating = True
        try:
            for node, points in zip(reg._markup_nodes, cad.registration_landmarks_lps):
                _replace_points(node, points)
        finally:
            reg._updating = False
        if cad.registration_matrix_lps is not None:
            reg._base_pose = reg._preview_pose = np.asarray(cad.registration_matrix_lps)
        reg._show_counts()
        reg._status.setText("Cần kiểm tra lại đăng ký IOS." if index else "Chọn lưới IOS để bắt đầu.")
        self._watch_landmarks()
        reg.refresh()

    def _restore_canal(self, cad: CADState) -> None:
        from ..logic.canal_step import SlicerCanalScene

        panel = self._canal
        if panel is None or "anatomy_canal" not in self.session.gate.graph.a:
            return
        panel.refresh()
        panel._timer.stop()
        if all(getattr(cad, key) == value for key, value in self._canal_inputs().items()):
            return
        panel._end_placement()
        panel.dispose()
        panel._points.clear()
        radius = cad.canal_radius_mm
        panel._radius.blockSignals(True)
        panel._radius.setValue(radius if radius is not None else panel._default_radius_mm)
        panel._radius.blockSignals(False)
        if radius is not None:
            panel._scene = SlicerCanalScene(
                panel._volume, panel._bundle.volume_affine_lps, radius, panel._queue_update,
            )
            node = panel._scene.markups
            _replace_points(node, cad.canal_points_lps)
            panel._timer.stop()
            # Rebuild the tube directly. Panel._update_draft also writes a review event.
            panel._scene.update(radius)
            for i in range(node.GetNumberOfControlPoints()):
                panel._points.addItem(node.GetNthControlPointLabel(i))
        panel.refresh()

    def _restore_pose(self, pose: Optional[EditPose]) -> None:
        from ..logic.demo_case import ImplantPose

        s = self.session
        if s.is_real_case():
            if pose is None:
                if s.real_seed is not None:
                    s.drop_plan_edit()
                    s.real_seed = None
                return
            if s.real_seed is None or not s.step_available(7):
                # Construction only. Calling set_real_implant_seed would create a new edit.
                s.real_seed = ImplantPose(pose.diameter_mm, pose.length_mm, pose.platform_lps,
                                          pose.axis_lps, pose.catalog_ref, pose.graft_type)
        editor = self._editor()
        _guard_timer(editor)
        if editor is not None and pose is not None and (editor.pending or editor.current_pose != pose):
            editor.restore_pose(pose)

    def _sync_step7_canal(self) -> None:
        """P1-1: Step 7 safety re-reads the clinician canal restored from the snapshot."""
        from ..logic.implant_edit import sync_clinician_canal

        sync_clinician_canal(self.session)

    def apply_cad(self, cad: CADState) -> None:
        """Áp snapshot lên cảnh/editor với observer bị chặn: không tạo chỉnh sửa hay duyệt."""
        if self._recording_inputs:
            return
        was, self.suppressed = self.suppressed, True
        try:
            self._restore_registration(cad)
            self._restore_canal(cad)
            self._sync_step7_canal()
            self._restore_pose(cad.implant_pose)
            self._set_windows(cad.guide_windows)
            self._remember_versions()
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
            if not panel.is_bound_to_live():
                return  # P1-3: never paint another case's snapshot onto this scene
            try:
                self.apply_cad(panel.current_cad)
            except SessionStateError:
                pass

    def on_implant_commit(self, pose: EditPose) -> None:
        """PlacementEditor đã ghi version + hiện pose: chỉ đưa vào lịch sử Hoàn tác/Làm lại."""
        _guard_timer(self.session.plan_edit)
        self._record(implant_pose=pose)
        self._remember_versions()

    def on_windows_changed(self) -> None:
        if not self.suppressed:
            self._flush_editor()  # chốt chỉnh tay implant đang chờ debounce trước khi chụp snapshot mới
        step = self._windows()
        self._record(guide_windows=tuple(step.windows))
