"""Save/Open/Undo/Redo controls for the Slicer shell.

The shell binds a baseline after loading a case and routes each completed CAD
operation through record_edit. The same scene adapter applies those snapshots
for normal edits and undo/redo. Its restore path suppresses editor observers so
that rendering a snapshot cannot create an edit or approval.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from ..logic.workflow_gate import WorkflowGateError
from ..logic.real_sample import CLINIC_DATA_KIND
from ..logic.session_state import (
    CADCommandStack,
    CADState,
    SESSION_SUFFIX,
    SESSION_WORKFLOW_MODES,
    SessionState,
    SessionStateError,
    bundle_reference,
    derive_real_decision_pose,
    load_session,
    load_session_bundle,
    sample_bundle_reference,
    save_session,
)


def _session_workflow_mode(session: Any) -> str:
    layers = getattr(session, "layers", None)
    if getattr(layers, "mode", "clinician") == "patient_consultation":
        return "patient_consultation"
    is_clinic = getattr(session, "is_clinic_case", None)
    if callable(is_clinic) and is_clinic():
        return "audit"
    mode = getattr(session, "workflow_mode", "audit")
    return "demo" if mode == "demo" else "audit"


def capture_shell_session(session: Any, path: Path, bundle_dir: Path, cad: CADState) -> SessionState:
    """Capture the live shell gate, navigation and FDI alongside the CAD snapshot."""
    bundle = session.demo_bundle
    if bundle is None:
        raise SessionStateError("Chưa nạp ca để lưu phiên.")
    try:
        ref = bundle_reference(path, bundle_dir)
    except SessionStateError:
        sample_ref = None
        if getattr(bundle, "data_kind", None) != CLINIC_DATA_KIND:
            sample_ref = sample_bundle_reference(getattr(bundle, "case_key", None), bundle_dir)
        if sample_ref is None:
            raise
        ref = sample_ref
    wf = _session_workflow_mode(session)
    if (
        wf == "demo"
        and getattr(session, "is_real_case", lambda: False)()
        and getattr(session, "real_seed", None) is None
        and getattr(session, "draft_implant_pose", None) is not None
        and cad.draft_implant_pose is None
    ):
        cad = replace(cad, draft_implant_pose=session.draft_implant_pose)
    live_multi = tuple(getattr(session, "multi_implant_drafts", ()))
    if live_multi and not cad.multi_implant_drafts:
        cad = replace(cad, multi_implant_drafts=live_multi)
    return SessionState(
        case_id=session.case_id,
        data_kind=bundle.data_kind,
        bundle_ref=ref,
        gate=session.gate,
        cad=cad,
        current_step=session.current_step,
        site_fdi=session.site_fdi,
        real_fdi_confirmed_by=session.real_fdi_confirmed_by,
        workflow_mode=wf,
    )


def restore_shell_session(session: Any, state: SessionState, bundle: Any, scene: Any = None) -> None:
    """Bind verified metadata to ShellSession before applying CAD to the new scene.

    The caller stages the new scene and resets panel-local state for the new
    bundle. Registration QC and derived outputs are rebuilt by their editors.
    """
    wf = state.workflow_mode if state.workflow_mode in SESSION_WORKFLOW_MODES else "audit"
    want_patient = wf == "patient_consultation"
    target_wf = "demo" if (wf == "demo" and state.data_kind != CLINIC_DATA_KIND) else "audit"
    session.switch_mode("clinician")
    if hasattr(session, "set_workflow_mode"):
        session.set_workflow_mode(target_wf)
    if getattr(bundle, "is_real", False):
        session.load_real_bundle(bundle, scene)
    else:
        session.load_demo_bundle(bundle, scene)
    session.case_dir = None  # Drop the workstation-local case directory from the previous case.
    session.last_reslice = None
    session.gate = state.gate
    if hasattr(session, "_sync_gate_preview_mode"):
        session._sync_gate_preview_mode(bundle)
    session.gate.set_read_only_mode(False)
    session.site_fdi = state.site_fdi
    if state.real_fdi_confirmed_by is not None:
        session.real_fdi_confirmed = state.site_fdi
        session.real_fdi_confirmed_by = state.real_fdi_confirmed_by
    # Never restore _decision_inputs; force live safety evaluation before export.
    session._decision_inputs = None
    session._demo_panel_actor = None
    is_clinic = state.data_kind == CLINIC_DATA_KIND
    if getattr(session, "demo_mode", False) and not is_clinic and state.cad.draft_implant_pose is not None:
        session.draft_implant_pose = state.cad.draft_implant_pose
    else:
        session.draft_implant_pose = None
    session.multi_implant_drafts = tuple(state.cad.multi_implant_drafts)
    session.real_decision_pose = derive_real_decision_pose(state, bundle=bundle)
    if session.step_available(state.current_step):
        session.select_step(state.current_step)
    if want_patient and session.gate.can_enter_patient_mode():
        session.switch_mode("patient_consultation")


class SessionPanel:
    """Connect the controls to a shell's case lifecycle and MRML adapters.

    capture(path, cad) reads the current shell metadata. install(state, bundle)
    installs the already verified bundle, gate and CAD state as a unit. In
    particular, the host should apply the saved state without invoking editing
    callbacks and should run ordinary case/scene gating before showing any
    restored data. apply_cad(cad) applies a discrete snapshot to the current
    case with editor observers suppressed.
    """

    def __init__(
        self, *,
        capture: Callable[[Path, CADState], SessionState],
        install: Callable[[SessionState, Any], None],
        apply_cad: Callable[[CADState], None],
        actor_provider: Callable[[], str],
        status: Callable[[str], None],
        before_action: Optional[Callable[[], None]] = None,
        has_pending: Optional[Callable[[], bool]] = None,
        refresh: Optional[Callable[[], None]] = None,
        can_edit: Optional[Callable[[], bool]] = None,
        live_gate: Optional[Callable[[], Any]] = None,
        default_dir_provider: Optional[Callable[[], Optional[Path]]] = None,
    ) -> None:
        self._capture = capture
        self._install = install
        self._apply_cad = apply_cad
        self._actor = actor_provider
        self._status = status
        self._before_action = before_action
        self._has_pending = has_pending
        self._refresh_shell = refresh
        self._can_edit = can_edit
        # Returns the gate of the case currently shown. Commands may only touch the bound case.
        self._live_gate = live_gate
        self._default_dir_provider = default_dir_provider
        self._stack: Optional[CADCommandStack] = None
        self._bound: Optional[SessionState] = None
        self.widget: Any = None
        self._buttons: dict[str, Any] = {}
        self.setup_button: Any = None
        self.setup_dialog: Any = None

    def bind_case(self, state: SessionState) -> None:
        """Start a fresh command history after an ordinary bundle load."""
        self._stack = CADCommandStack(state.cad, state.gate, self._apply_cad)
        self._bound = state
        self.refresh()

    def unbind(self) -> None:
        self._stack = self._bound = None
        self.refresh()

    def _active(self) -> CADCommandStack:
        if self._stack is None:
            raise SessionStateError("Chưa nạp ca.")
        return self._stack

    def _assert_editable(self) -> None:
        if self._can_edit is not None and not self._can_edit():
            raise SessionStateError("Phiên CAD đang ở chế độ chỉ đọc.")

    def is_bound_to_live(self) -> bool:
        """True only while the command history belongs to the gate of the case on screen."""
        if self._stack is None or self._bound is None:
            return False
        return self._live_gate is None or self._bound.gate is self._live_gate()

    def _assert_bound(self) -> None:
        # P1-3: never replay case A's history on case B (failed open, swapped gate).
        self._active()
        if not self.is_bound_to_live():
            raise SessionStateError("Ca đang mở đã thay đổi. Cần gắn lại bộ điều khiển phiên.")

    @property
    def current_cad(self) -> CADState:
        """Return a detached baseline for the next editor command."""
        return self._active().current

    def record_edit(self, target: CADState, *, applied: bool = False) -> CADState:
        """Apply and track a completed CAD command from an editor.

        ``applied=True`` when the editor has already versioned the gate and shown the change."""
        self._assert_editable()
        self._assert_bound()
        result = self._active().record(target, actor=self._actor(), applied=applied)
        self._notify_shell()
        return result

    def save(self, path: Path) -> Path:
        self._assert_bound()
        if self._before_action is not None:
            self._before_action()
        self._assert_bound()
        state = self._capture(path, self._active().current)
        bound = self._bound
        if bound is None or (state.case_id, state.data_kind, state.gate) != (
            bound.case_id, bound.data_kind, bound.gate
        ):
            raise SessionStateError("Ca đang mở đã thay đổi. Cần gắn lại bộ điều khiển phiên.")
        if bound.bundle_manifest_sha256 is not None:
            state = replace(state, bundle_manifest_sha256=bound.bundle_manifest_sha256)
        return save_session(path, state)

    def open(self, path: Path) -> SessionState:
        state = load_session(path)
        bundle = load_session_bundle(path, state)
        stack = CADCommandStack(state.cad, state.gate, self._apply_cad)
        try:
            self._install(state, bundle)
        except BaseException:
            # P1-3: install may already have swapped the live bundle/gate. The old
            # history must not stay bound to the new scene.
            self._stack = self._bound = None
            try:
                self._notify_shell()
            except Exception:  # noqa: BLE001 - keep the original install error
                pass
            raise
        self._stack, self._bound = stack, state
        self._notify_shell()
        return state

    def undo(self) -> Optional[CADState]:
        self._assert_editable()
        # P2 (AUDIT-V250R): no stack / unbound / empty with no pending edit -> skip before_action.
        self._assert_bound()
        pending = self._has_pending is not None and bool(self._has_pending())
        if not self._active().can_undo and not pending:
            return None
        if self._before_action is not None:
            self._before_action()
        self._assert_bound()
        if not self._active().can_undo:
            return None
        result = self._active().undo(actor=self._actor())
        self._notify_shell()
        return result

    def redo(self) -> Optional[CADState]:
        self._assert_editable()
        self._assert_bound()
        if not self._active().can_redo:
            return None  # a flush could only clear the redo list: nothing to redo, no side effect
        if self._before_action is not None:
            self._before_action()
        self._assert_bound()
        result = self._active().redo(actor=self._actor())
        self._notify_shell()
        return result

    def refresh(self) -> None:
        if self.widget is not None:
            stack = self._stack
            editable = (self._can_edit is None or self._can_edit()) and self.is_bound_to_live()
            self._buttons["save"].setEnabled(stack is not None)
            self._buttons["undo"].setEnabled(editable and stack is not None and stack.can_undo)
            self._buttons["redo"].setEnabled(editable and stack is not None and stack.can_redo)

    def _notify_shell(self) -> None:
        self.refresh()
        if self._refresh_shell is not None:
            self._refresh_shell()

    def _run(self, action: Callable[[], Any], message: str) -> None:
        try:
            action()
        except SessionStateError as exc:
            self._status(str(exc))
        except WorkflowGateError as exc:
            from .chairside_panel import _sanitize_ui_status_text

            self._status(_sanitize_ui_status_text(str(exc)))
        except Exception:
            self._status("Không thể hoàn tất thao tác phiên ca. Kiểm tra quyền ghi và tính hợp lệ của tệp phiên.")
        else:
            self._status(message)

    def _default_dialog_dir(self) -> str:
        provider = getattr(self, "_default_dir_provider", None)
        if not callable(provider):
            return ""
        try:
            folder = provider()
        except Exception:
            return ""
        if folder is None:
            return ""
        p = Path(folder)
        return str(p) if p.is_dir() else ""

    def save_file_dialog(self) -> None:
        self._file_dialog(True)

    def open_file_dialog(self) -> None:
        self._file_dialog(False)

    def _file_dialog(self, saving: bool) -> None:
        import qt

        dialog = qt.QFileDialog.getSaveFileName if saving else qt.QFileDialog.getOpenFileName
        start_dir = self._default_dialog_dir()
        chosen = dialog(
            self.widget, "Lưu phiên ca" if saving else "Mở phiên ca", start_dir,
            f"Phiên DIBIX Studio (*{SESSION_SUFFIX})",
        )
        if not chosen:
            return
        path = Path(chosen)
        if saving:
            if not path.name.endswith(SESSION_SUFFIX):
                path = path.with_name(path.name + SESSION_SUFFIX)
            self._run(lambda: self.save(path), "Đã lưu phiên ca.")
        else:
            self._run(lambda: self.open(path), "Đã mở phiên ca.")

    def _open_setup(self) -> None:
        from .real_setup_dialog import RealSetupDialog

        if self.setup_dialog is not None:
            self.setup_dialog.widget.deleteLater()
        self.setup_dialog = RealSetupDialog(self.widget)
        self.setup_dialog.widget.show()

    def attach(self, layout: Any) -> None:
        import qt

        self.widget = qt.QWidget()
        row = qt.QHBoxLayout(self.widget)
        for key, label, action in (
            ("save", "Lưu phiên", lambda: self._file_dialog(True)),
            ("open", "Mở phiên", lambda: self._file_dialog(False)),
            ("undo", "Hoàn tác", lambda: self._run(self.undo, "Đã hoàn tác thao tác CAD.")),
            ("redo", "Làm lại", lambda: self._run(self.redo, "Đã làm lại thao tác CAD.")),
        ):
            button = qt.QPushButton(label)
            button.clicked.connect(lambda _checked=False, run=action: run())
            row.addWidget(button)
            self._buttons[key] = button
        self.setup_button = qt.QPushButton("Kit và ngưỡng…")
        self.setup_button.setToolTip("Thiết lập catalog hãng và ngưỡng mở khóa ca thật")
        self.setup_button.clicked.connect(self._open_setup)
        row.addWidget(self.setup_button)
        layout.addWidget(self.widget)
        self.refresh()


def attach_session_panel(layout: Any, panel: SessionPanel) -> SessionPanel:
    """Mount a configured SessionPanel on a Slicer layout."""
    panel.attach(layout)
    return panel


register_session_controls = attach_session_panel
