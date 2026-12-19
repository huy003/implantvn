"""Áp trạng thái implant, ống thần kinh, đăng ký và cửa sổ máng lên cảnh Slicer.

Khi phát lại lệnh, chỉ CADCommandStack ghi phiên bản mới vào ReviewGraph.
Khi mở phiên, giữ nguyên lịch sử duyệt và tạo ngăn xếp lệnh trống.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from ..logic.implant_edit import Debouncer, EditPose
from ..logic.real_sample import CLINIC_DATA_KIND
from ..logic.session_state import (
    CADCommandStack,
    CADState,
    SessionState,
    SessionStateError,
    _clinic_metadata,
    _encode,
    _manifest_sha256,
    bundle_reference,
    load_session,
    load_session_bundle,
    sample_bundle_reference,
)
from ..logic.workflow_gate import WorkflowGate
from .session_panel import (
    SessionPanel,
    _default_autosave_root,
    _resolve_autosave_case_key,
    capture_shell_session,
    restore_shell_session,
)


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
        target_layout = self._button_row if self._button_row is not None else self.widget.layout()
        target_layout.insertWidget(0, self._clinic_save)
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
        autosave_dir: Optional[Path] = None,
        autosave_manager: Optional[Any] = None,
        autosave_interval_ms: int = 30000,
        confirm_recovery: Optional[Callable[[str, str], bool]] = None,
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
        self._autosave_dir = Path(autosave_dir) if autosave_dir is not None else None
        # main_shell supplies its bound refresh method after building all step panels.
        self._shell = getattr(refresh, "__self__", None)
        self._canal = getattr(self._shell, "canal_panel", None)
        self._sinus = getattr(self._shell, "sinus_panel", None)
        self._guide = getattr(self._shell, "guide_export_panel", None)
        self._reg = getattr(session, "registration_panel", None)
        self._sync_timer = None
        self._observed_node = None
        self._versions = {}
        self._recording_inputs = False
        self.suppressed = False
        self._open_executor: Optional[ThreadPoolExecutor] = None
        self._open_gen: int = 0
        self._open_job: Any = None
        self._open_timer: Any = None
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
            default_dir_provider=self._default_dialog_dir,
            autosave_manager=autosave_manager,
            autosave_dir_provider=self._resolve_autosave_root,
            autosave_payload_provider=self._build_autosave_payload,
            case_key_provider=self._autosave_case_key_for,
            recovery_bundle_loader=self._load_recovery_bundle,
            confirm_recovery=confirm_recovery,
            autosave_interval_ms=autosave_interval_ms,
            after_recovery_install=self._after_recovery_install,
            is_dirty_provider=self._has_live_unsaved_edits,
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

    def _default_dialog_dir(self) -> Optional[Path]:
        bundle = self.session.demo_bundle
        if bundle is None:
            return None
        try:
            bdir = self._bundle_dir(bundle)
        except Exception:
            return None
        if bdir is None:
            return None
        return Path(bdir).resolve().parent

    def _sinus_inputs(self) -> tuple:
        panel = self._sinus
        if panel is None or "anatomy_sinus" not in self.session.gate.graph.a:
            return ()
        from ..logic import sinus_step

        points = getattr(panel, "_points", None)
        if not isinstance(points, dict):
            return ()
        out = []
        for kind in ("seed", "site"):
            node = points.get(kind)
            if node is None:
                continue
            pt = sinus_step.point_node_to_lps(node)
            if pt is not None:
                out.append((kind, tuple(float(c) for c in pt)))
        return tuple(out)

    def _guide_ui_options(self) -> Optional[dict]:
        g = self._guide
        if g is None or not hasattr(g, "decimate_check") or not hasattr(g, "fields"):
            return None
        decimate = bool(g.decimate_check.isChecked())
        hugging = bool(g.hugging_check.isChecked())
        insertion_mode = int(g.insertion_mode.currentIndex)
        opening_side = int(g.opening_side.currentIndex)
        direction = tuple(float(spin.value) for spin in g.direction_spins)
        margins = tuple(float(spin.value) for spin in g.margins)
        fields_map = {}
        for key in sorted(g.fields):
            widget = g.fields[key][0]
            raw_text = widget.text() if callable(getattr(widget, "text", None)) else getattr(widget, "text", "")
            fields_map[key] = str(raw_text).strip()
        is_default = (
            not decimate
            and not hugging
            and insertion_mode == 0
            and opening_side == 0
            and direction == (0.0, 0.0, 0.0)
            and margins == (0.0, 0.0)
            and all(
                (v == "0.001" if k == "eps" else v == "")
                for k, v in fields_map.items()
            )
        )
        if is_default:
            return None
        return {
            "decimate": decimate,
            "hugging": hugging,
            "insertion_mode": insertion_mode,
            "direction_lps": None if (insertion_mode != 2 and direction == (0.0, 0.0, 0.0)) else direction,
            "opening_side": opening_side,
            "margins_mm": margins,
            "fields": fields_map,
        }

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
        # Sync v2 extended CAD fields through CADCommandStack outside pure demo preview.
        if not s.demo_mode or s.real_seed is not None:
            if s.is_real_case():
                live_multi = tuple(getattr(s, "multi_implant_drafts", ()))
                if live_multi != self.panel.current_cad.multi_implant_drafts:
                    self._live_edit("implant_candidates", {"multi_implant_drafts": live_multi})
            if self._sinus is not None and "anatomy_sinus" in s.gate.graph.a:
                sinus_pts = self._sinus_inputs()
                if sinus_pts != self.panel.current_cad.sinus_points_lps:
                    self._live_edit("anatomy_sinus", {"sinus_points_lps": sinus_pts})
            if self._guide is not None:
                guide_opts = self._guide_ui_options()
                if guide_opts != self.panel.current_cad.guide_ui_options:
                    self._live_edit("approved_plan", {"guide_ui_options": guide_opts})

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

    # --- Autosave & recovery helpers (DoD #7) --------------------------------
    def _resolve_autosave_root(self) -> Optional[Path]:
        if self._autosave_dir is not None:
            return self._autosave_dir
        return _default_autosave_root()

    def _autosave_case_key_for(self, state: SessionState) -> Optional[str]:
        return _resolve_autosave_case_key(state, bundle=self.session.demo_bundle)

    def _has_live_unsaved_edits(self) -> bool:
        return bool(self.panel._dirty_since_save or self.has_pending_edits())

    def _enrich_cad_for_snapshot(self, cad: CADState) -> CADState:
        s = self.session
        if getattr(s, "demo_mode", False) and getattr(s, "real_seed", None) is None:
            if self._sinus is not None and "anatomy_sinus" in s.gate.graph.a:
                sinus_pts = self._sinus_inputs()
                if sinus_pts and not cad.sinus_points_lps:
                    cad = replace(cad, sinus_points_lps=sinus_pts)
            if self._guide is not None and cad.guide_ui_options is None:
                guide_opts = self._guide_ui_options()
                if guide_opts is not None:
                    cad = replace(cad, guide_ui_options=guide_opts)
            if (
                getattr(s, "is_real_case", lambda: False)()
                and not getattr(s, "is_clinic_case", lambda: False)()
                and getattr(s, "draft_implant_pose", None) is not None
                and cad.draft_implant_pose is None
            ):
                cad = replace(cad, draft_implant_pose=s.draft_implant_pose)
        live_multi = tuple(getattr(s, "multi_implant_drafts", ()))
        if live_multi and not cad.multi_implant_drafts:
            cad = replace(cad, multi_implant_drafts=live_multi)
        return cad

    def _build_autosave_payload(self, cad: CADState) -> dict:
        s = self.session
        bundle = s.demo_bundle
        if bundle is None:
            raise SessionStateError("Chưa nạp ca để tự lưu.")
        cad = self._enrich_cad_for_snapshot(cad)
        bound = self.panel._bound
        if s.is_clinic_case():
            from ..logic.clinic_case_import import validate_clinic_identity

            validate_clinic_identity(bundle)
            wf = "patient_consultation" if getattr(s.layers, "mode", "clinician") == "patient_consultation" else "audit"
            digest = bound.bundle_manifest_sha256 if bound is not None else None
            if digest is None:
                digest = _manifest_sha256(bundle.out_dir)
            state = SessionState(
                s.case_id,
                CLINIC_DATA_KIND,
                bundle.case_key,
                s.gate,
                cad,
                s.current_step,
                s.site_fdi,
                s.real_fdi_confirmed_by,
                bundle_manifest_sha256=digest,
                workflow_mode=wf,
            )
            payload = _encode(state)
            _clinic_metadata(payload)
            return payload

        bdir: Optional[Path] = None
        try:
            bdir = self._bundle_dir(bundle)
        except (SessionStateError, OSError, ValueError, TypeError, AttributeError):
            bdir = None

        ref = "bundle"
        if bdir is not None:
            sample_ref = sample_bundle_reference(getattr(bundle, "case_key", None), bdir)
            if sample_ref is not None:
                ref = sample_ref
            elif self.panel._last_saved_path is not None:
                try:
                    ref = bundle_reference(self.panel._last_saved_path, bdir)
                except SessionStateError:
                    ref = "bundle"

        digest = bound.bundle_manifest_sha256 if bound is not None else None
        if digest is None and bdir is not None:
            try:
                digest = _manifest_sha256(bdir)
            except (SessionStateError, OSError, ValueError):
                digest = None
        if digest is None:
            raise SessionStateError("Thiếu SHA-256 manifest của bundle để tự lưu.")

        layers = getattr(s, "layers", None)
        if getattr(layers, "mode", "clinician") == "patient_consultation":
            wf = "patient_consultation"
        elif getattr(s, "workflow_mode", "audit") == "demo":
            wf = "demo"
        else:
            wf = "audit"

        state = SessionState(
            s.case_id,
            bundle.data_kind,
            ref,
            s.gate,
            cad,
            s.current_step,
            s.site_fdi,
            s.real_fdi_confirmed_by,
            bundle_manifest_sha256=digest,
            workflow_mode=wf,
        )
        return _encode(state)

    def _load_recovery_bundle(self, state: SessionState, snapshot: Any) -> Any:
        if state.data_kind == CLINIC_DATA_KIND or (
            type(state.bundle_ref) is str and state.bundle_ref.startswith("sample:")
        ):
            return load_session_bundle(snapshot.path, state)
        if self.panel._last_saved_path is not None:
            return load_session_bundle(self.panel._last_saved_path, state)
        bundle = self.session.demo_bundle
        if bundle is None:
            raise SessionStateError("Không tìm thấy bundle đang mở để khôi phục bản tự lưu.")
        if (bundle.case_id, bundle.data_kind, bundle.pathway) != (
            state.case_id, state.data_kind, state.gate.pathway
        ):
            raise SessionStateError("Bundle đang mở không khớp bản tự lưu sau sự cố.")
        bdir = self._bundle_dir(bundle)
        if bdir is None or _manifest_sha256(bdir) != state.bundle_manifest_sha256:
            raise SessionStateError("Manifest bundle đã thay đổi hoặc không khớp bản tự lưu.")
        mesh_index = state.cad.registration_mesh_index
        mesh_count = 1 if state.data_kind == "SYNTHETIC_PHANTOM" else len(bundle.meshes)
        if mesh_index is not None and mesh_index >= mesh_count:
            raise SessionStateError("Mốc đăng ký tham chiếu lưới IOS không tồn tại trong bundle.")
        return bundle

    def _after_recovery_install(self) -> None:
        # Crash recovery MUST force live safety re-evaluation even on synthetic phantoms.
        self.session._decision_inputs = None
        self.session.real_decision_pose = None
        self.session._demo_panel_actor = None

    # --- SessionPanel callbacks ---------------------------------------------
    def capture(self, path: Path, cad: CADState) -> SessionState:
        s = self.session
        bundle = s.demo_bundle
        cad = self._enrich_cad_for_snapshot(cad)
        if s.is_clinic_case():
            from ..logic.clinic_case_import import validate_clinic_identity

            validate_clinic_identity(bundle)
            wf = "patient_consultation" if getattr(s.layers, "mode", "clinician") == "patient_consultation" else "audit"
            return SessionState(s.case_id, CLINIC_DATA_KIND, bundle.case_key, s.gate, cad,
                                s.current_step, s.site_fdi, s.real_fdi_confirmed_by, workflow_mode=wf)
        return capture_shell_session(s, path, self._bundle_dir(bundle), cad)

    @property
    def is_open_busy(self) -> bool:
        """True while a background session open (load + bundle verify) is in flight."""
        return getattr(self, "_open_job", None) is not None

    def _cancel_open_job(self) -> None:
        self._open_gen = int(getattr(self, "_open_gen", 0)) + 1
        timer = getattr(self, "_open_timer", None)
        if timer is not None and callable(getattr(timer, "stop", None)):
            timer.stop()
        job = getattr(self, "_open_job", None)
        self._open_job = None
        if job is not None:
            try:
                job[0].cancel()
            except Exception:  # noqa: BLE001
                pass
            shell = getattr(self, "_shell", None)
            busy_fn = getattr(shell, "_set_busy_indicator", None) if shell is not None else None
            if callable(busy_fn):
                busy_fn(False)

    @staticmethod
    def _load_session_and_bundle(path: Path) -> tuple:
        target = Path(path)
        state = load_session(target)
        bundle = load_session_bundle(target, state)
        return state, bundle

    def open_session_async(self, path: Path) -> Optional[SessionState]:
        """Open a .ivnsess.json without stalling Qt main thread on bundle I/O + SHA-256 verification."""
        import sys

        shell = self._shell
        if shell is not None and (
            getattr(shell, "_closing", False)
            or getattr(shell, "_loading", False)
            or getattr(shell, "_load_job", None) is not None
            or getattr(shell, "_pdf_job", None) is not None
        ):
            return None
        qt_mod = sys.modules.get("qt")
        if qt_mod is None or not callable(getattr(qt_mod, "QTimer", None)):
            return self.panel.open(Path(path))
        if self.is_open_busy:
            return None
        busy_fn = getattr(shell, "_set_busy_indicator", None) if shell is not None else None
        target = Path(path)
        self._open_gen = int(getattr(self, "_open_gen", 0)) + 1
        gen = self._open_gen
        if callable(busy_fn):
            busy_fn(True, "Đang nạp ca từ phiên…")
        if gen != int(getattr(self, "_open_gen", 0)) or (
            shell is not None
            and (
                getattr(shell, "_closing", False)
                or getattr(shell, "_loading", False)
                or getattr(shell, "_load_job", None) is not None
                or getattr(shell, "_pdf_job", None) is not None
            )
        ):
            if callable(busy_fn):
                busy_fn(False)
            return None
        try:
            if self._open_executor is None:
                self._open_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ivn-sessopen")
            future = self._open_executor.submit(self._load_session_and_bundle, target)
        except Exception as exc:  # noqa: BLE001
            self._open_job = None
            if callable(busy_fn):
                busy_fn(False)
            self._status(f"BLOCKED: {exc}")
            return None
        self._open_job = (future, gen, target)
        timer = getattr(self, "_open_timer", None)
        if timer is None:
            parent = getattr(shell, "root_widget", None) if shell is not None else None
            timer = qt_mod.QTimer(parent) if parent is not None else qt_mod.QTimer()
            timer.setInterval(60)
            timer.timeout.connect(self._poll_open_session)
            self._open_timer = timer
        timer.start()
        return None

    def _poll_open_session(self) -> None:
        job = getattr(self, "_open_job", None)
        if job is None:
            timer = getattr(self, "_open_timer", None)
            if timer is not None and callable(getattr(timer, "stop", None)):
                timer.stop()
            return
        future, gen, target = job
        shell = self._shell
        if gen != int(getattr(self, "_open_gen", 0)) or (shell is not None and getattr(shell, "_closing", False)):
            self._open_job = None
            timer = getattr(self, "_open_timer", None)
            if timer is not None and callable(getattr(timer, "stop", None)):
                timer.stop()
            busy_fn = getattr(shell, "_set_busy_indicator", None) if shell is not None else None
            if callable(busy_fn):
                busy_fn(False)
            return
        if not future.done():
            return
        self._open_job = None
        timer = getattr(self, "_open_timer", None)
        if timer is not None and callable(getattr(timer, "stop", None)):
            timer.stop()
        busy_fn = getattr(shell, "_set_busy_indicator", None) if shell is not None else None
        panel = self.panel
        try:
            state, bundle = future.result()
            stack = CADCommandStack(state.cad, state.gate, panel._apply_cad)
            try:
                panel._install(state, bundle)
            except BaseException:
                panel._stack = panel._bound = None
                panel._pending_recovery = None
                panel._stop_autosave_timer()
                try:
                    panel._notify_shell()
                except Exception:  # noqa: BLE001
                    pass
                raise
            panel._stack, panel._bound = stack, state
            panel._last_saved_path = Path(target)
            panel._dirty_since_save = False
            panel._pending_recovery = None
            panel._last_checkpoint_utc = None
            panel._last_checkpoint_sha256 = None
            panel._last_autosave_error = None
            panel._autosave_case_key = panel._resolve_case_key(state)
            panel._autosave_manager = panel._resolve_manager_for_case(panel._autosave_case_key)
            panel._baseline_payload = panel._build_baseline_payload(state)
            panel.check_for_recovery(notify=True)
            panel._start_autosave_timer()
            panel._notify_shell()
        except Exception as exc:  # noqa: BLE001
            self._status(f"BLOCKED: {exc}")
        finally:
            if callable(busy_fn):
                busy_fn(False)

    def install(self, state: SessionState, bundle: Any) -> None:
        shell = self._shell
        busy_fn = getattr(shell, "_set_busy_indicator", None) if shell is not None else None
        if callable(busy_fn):
            busy_fn(True, "Đang nạp ca từ phiên…")
        try:
            if self._sync_timer is not None:
                self._sync_timer.stop()
                self._shell._before_case_change(opening_clinic=state.data_kind == CLINIC_DATA_KIND)
                # The saved IOS transform wins over automatic demo registration.
                self._reg._auto_done_for = bundle
            scene = None
            if self._scene_loader is not None:
                scene = self._scene_loader(bundle)
            restore_shell_session(self.session, state, bundle, scene)
            want_patient = self.session.layers.mode == "patient_consultation"
            if want_patient:
                self.session.switch_mode("clinician")
            try:
                if self._scene_sync is not None and scene is not None:
                    self._scene_sync(scene)
                if self._on_installed is not None:
                    self._on_installed()
                self.apply_cad(state.cad)
            finally:
                if want_patient and self.session.gate.can_enter_patient_mode():
                    self.session.switch_mode("patient_consultation")
        finally:
            if callable(busy_fn):
                busy_fn(False)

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

    def _restore_sinus(self, cad: CADState) -> None:
        panel = self._sinus
        if panel is None or "anatomy_sinus" not in self.session.gate.graph.a:
            return
        if cad.sinus_points_lps == self._sinus_inputs():
            return
        from ..logic import sinus_step
        from .sinus_panel import create_sinus_point_node, ensure_sinus_point_label_and_font

        panel.refresh()
        desired = dict(cad.sinus_points_lps)
        for kind in ("seed", "site"):
            pt = desired.get(kind)
            node = panel._points.get(kind)
            if pt is None:
                if node is not None:
                    sinus_step.remove_draft_node(node)
                    panel._points.pop(kind, None)
                continue
            if node is None or node.GetScene() is None:
                node = create_sinus_point_node(kind)
                panel._points[kind] = node
            else:
                ensure_sinus_point_label_and_font(node, kind)
            _replace_points(node, (pt,))
        panel.refresh()

    def _restore_draft_pose(self, cad: CADState) -> None:
        s = self.session
        if not (s.demo_mode and not s.is_clinic_case() and s.real_seed is None):
            return
        s.draft_implant_pose = cad.draft_implant_pose
        panel = getattr(self._shell, "implant_edit_panel", None)
        editor = getattr(panel, "editor", None)
        if editor is not None and getattr(editor, "preview_only", False) and cad.draft_implant_pose is not None:
            if editor.current_pose != cad.draft_implant_pose:
                editor.restore_pose(cad.draft_implant_pose)

    def _restore_multi_implant_drafts(self, cad: CADState) -> None:
        rows = tuple(cad.multi_implant_drafts)
        self.session.multi_implant_drafts = rows
        panel = getattr(self._shell, "implant_edit_panel", None)
        restore_fn = getattr(panel, "restore_multi_implant_drafts", None)
        if callable(restore_fn):
            restore_fn(rows)

    def _restore_guide_ui_options(self, cad: CADState) -> None:
        g = self._guide
        if g is None or not hasattr(g, "decimate_check") or not hasattr(g, "fields"):
            return
        opts = cad.guide_ui_options
        if opts is None:
            decimate, hugging = False, False
            insertion_mode, opening_side = 0, 0
            direction = (0.0, 0.0, 0.0)
            margins = (0.0, 0.0)
            fields_map = {k: ("0.001" if k == "eps" else "") for k in g.fields}
        else:
            decimate = bool(opts["decimate"])
            hugging = bool(opts["hugging"])
            insertion_mode = int(opts["insertion_mode"])
            opening_side = int(opts["opening_side"])
            direction = tuple(opts["direction_lps"]) if opts["direction_lps"] is not None else (0.0, 0.0, 0.0)
            margins = tuple(opts["margins_mm"])
            fields_map = dict(opts["fields"])

        def _set_blocked(widget: Any, fn: Callable[[], None]) -> None:
            widget.blockSignals(True)
            try:
                fn()
            finally:
                widget.blockSignals(False)

        _set_blocked(g.decimate_check, lambda: g.decimate_check.setChecked(decimate))
        _set_blocked(g.hugging_check, lambda: g.hugging_check.setChecked(hugging))
        _set_blocked(g.insertion_mode, lambda: g.insertion_mode.setCurrentIndex(insertion_mode))
        _set_blocked(g.opening_side, lambda: g.opening_side.setCurrentIndex(opening_side))
        for spin, val in zip(g.direction_spins, direction):
            _set_blocked(spin, lambda s=spin, v=val: s.setValue(v))
        for spin, val in zip(g.margins, margins):
            _set_blocked(spin, lambda s=spin, v=val: s.setValue(v))
        for key, (widget, _lbl) in g.fields.items():
            target_text = fields_map.get(key, "0.001" if key == "eps" else "")
            _set_blocked(widget, lambda w=widget, t=target_text: w.setText(t))
        if hasattr(g, "refresh"):
            g.refresh()

    def apply_cad(self, cad: CADState) -> None:
        """Áp snapshot lên cảnh/editor với observer bị chặn: không tạo chỉnh sửa hay duyệt."""
        if self._recording_inputs:
            return
        was, self.suppressed = self.suppressed, True
        try:
            self._restore_registration(cad)
            self._restore_canal(cad)
            self._restore_sinus(cad)
            self._sync_step7_canal()
            self._restore_pose(cad.implant_pose)
            self._restore_draft_pose(cad)
            self._restore_multi_implant_drafts(cad)
            self._set_windows(cad.guide_windows)
            self._restore_guide_ui_options(cad)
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
