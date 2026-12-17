"""Slicer Step 3 controls for drawing and editing a mandibular canal."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable, MutableMapping, Optional

from ..logic.canal_step import (
    ARTIFACT_ID,
    GEOMETRY_ERRORS,
    STEP_INDEX,
    CanalDraft,
    SlicerCanalScene,
    load_canal_radius_mm,
)
from ..logic.workflow_gate import is_ai_actor

_DRAFT_LABEL = "Ước lượng (ESTIMATED) · Cần bác sĩ xác nhận trước khi duyệt."


class _CanalTimer:
    """A queued timeout belongs to just one edit, including session history listeners."""

    def __init__(self, single_shot: Callable[..., None]) -> None:
        self._single_shot = single_shot
        self._callbacks: list = []
        self.generation = 0
        self.pending = False
        self._firing = False

    @property
    def timeout(self) -> "_CanalTimer":
        # ShellSessionAdapter connects once and calls stop() during snapshot playback.
        return self

    def connect(self, callback: Callable[[], None]) -> None:
        self._callbacks.append(callback)

    def start(self, delay: int) -> None:
        self.generation += 1
        generation = self.generation
        self.pending = True
        self._single_shot(delay, lambda: self._fire(generation))

    def stop(self) -> None:
        self.generation += 1
        self.pending = False

    def flush(self) -> None:
        self._fire(self.generation)

    def _fire(self, generation: int) -> None:
        if not self.pending or self._firing or generation != self.generation:
            return
        self._firing = True
        failed = False
        try:
            for callback in self._callbacks:
                if generation != self.generation or not self.pending:
                    break
                callback()
        except BaseException:
            failed = True
            raise
        finally:
            self._firing = False
            if not failed and generation == self.generation:
                self.pending = False


class CanalPanel:
    def __init__(
        self, session: Any, actor_provider: Callable[[], str], on_change: Optional[Callable[[], None]] = None,
    ) -> None:
        self.session = session
        self._actor_provider = actor_provider
        self._on_change = on_change
        self._bundle: Any = None
        self._volume: Any = None
        self._scene: Optional[SlicerCanalScene] = None
        self._startup_error = ""
        self._sync_error: Optional[str] = None
        self._measurement_error: Optional[str] = None
        self.clearance_mm: Optional[float] = None
        self.widget: Any = None
        # P1-1: Step 7 reads the clinician canal through the session's input registry.
        inputs = getattr(session, "real_inputs", None)
        if isinstance(inputs, dict):
            from ..logic.implant_edit import CLINICIAN_CANAL_INPUT

            inputs[CLINICIAN_CANAL_INPUT] = self.clinician_canal
        try:
            import qt  # type: ignore
            import slicer  # type: ignore
        except ImportError:
            return
        if getattr(slicer, "mrmlScene", None) is None:
            return
        self._default_radius_mm = load_canal_radius_mm()
        self._build(qt, slicer)
        self.refresh()

    @property
    def draft(self) -> Optional[CanalDraft]:
        if self._sync_error is not None:
            return None
        return self._scene.draft if self._scene is not None else None

    def _build(self, qt: Any, slicer: Any) -> None:
        self.widget = qt.QGroupBox("Vẽ / Sửa ống thần kinh hàm dưới")
        layout = qt.QVBoxLayout(self.widget)
        self._status = qt.QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        self._place = slicer.qSlicerMarkupsPlaceWidget()
        self._place.setMRMLScene(slicer.mrmlScene)
        self._place.setButtonsVisible(False)
        self._place.activeMarkupsPlaceModeChanged.connect(self._set_place_checked)
        self._place.setParent(self.widget)
        self._place.hide()

        self._draw = qt.QPushButton("Đặt điểm trên lát cắt")
        self._draw.setCheckable(True)
        self._draw.toggled.connect(self._toggle_placement)
        layout.addWidget(self._draw)
        self._points = qt.QListWidget()
        self._points.setMaximumHeight(120)
        self._points.currentRowChanged.connect(self._sync_selection)
        layout.addWidget(self._points)
        self._insert = qt.QPushButton("Chèn giữa điểm chọn và điểm sau")
        self._insert.clicked.connect(self._insert_point)
        layout.addWidget(self._insert)
        self._delete = qt.QPushButton("Xóa điểm đã chọn")
        self._delete.clicked.connect(self._delete_point)
        layout.addWidget(self._delete)

        form = qt.QFormLayout()
        self._coordinates = []
        for axis, label in enumerate(("L", "P", "S")):
            spin = qt.QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(-1e6, 1e6)
            spin.setSingleStep(0.1)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda value, i=axis: self._edit_coordinate(i, value))
            form.addRow(f"{label} (mm)", spin)
            self._coordinates.append(spin)
        self._radius = qt.QDoubleSpinBox()
        self._radius.setDecimals(3)
        # Reserve one display unit above the old 1000 mm widget limit. Qt
        # clamps +Inf (and on some builds NaN) to maximum before valueChanged.
        self._radius.setRange(0, 1000.001)
        self._radius.setSuffix(" mm")
        self._radius.setSingleStep(0.1)
        self._radius.setKeyboardTracking(False)
        self._radius.setValue(self._default_radius_mm)
        self._radius.valueChanged.connect(self._radius_changed)
        form.addRow("Bán kính ống", self._radius)
        layout.addLayout(form)

        self._timer = _CanalTimer(qt.QTimer.singleShot)
        self._timer.timeout.connect(self._update_draft)
        self.widget.destroyed.connect(self.dispose)

    def _eligible(self) -> bool:
        return (getattr(self.session.demo_bundle, "pathway", None) in ("mandible", "both")
                and ARTIFACT_ID in self.session.gate.graph.a)

    def _editor_available(self) -> bool:
        return (
            self._eligible() and self._bundle is self.session.demo_bundle
            and self._volume is not None and self._volume.GetScene() is not None
            and self.session.current_step == STEP_INDEX and self.session.step_available(STEP_INDEX)
            and self.session.layers.mode == "clinician"
            and getattr(self.session.gate, "is_intake_blocked", None) is False
        )

    def _can_edit(self) -> bool:
        return self._editor_available() and not is_ai_actor(self._actor_provider())

    def refresh(self) -> None:
        """Synchronize the panel on shell refresh, including loading another case."""
        if self.widget is None:
            return
        bundle = self.session.demo_bundle
        eligible = self._eligible()
        volume = getattr(self.session.demo_scene, "volume_node", None) if eligible else None
        if bundle is not self._bundle or volume != self._volume:
            self._end_placement()
            self.dispose()
            self._bundle, self._volume = bundle, volume
            self._startup_error = ""
            self._points.clear()
            self._radius.blockSignals(True)
            self._radius.setValue(self._default_radius_mm)
            self._radius.blockSignals(False)
        self.widget.setVisible(eligible)
        editable = self._can_edit()
        if not editable:
            self._end_placement()
        self._draw.setEnabled(editable)
        self._radius.setEnabled(editable and self._scene is not None)
        self._sync_selection()
        if self._scene is not None:
            visible = self.session.layers.mode != "patient_consultation" and self.session.step_available(STEP_INDEX)
            self._scene.set_visible(visible, editable=editable)
        self._update_status()

    def _set_place_checked(self, checked: bool) -> None:
        self._draw.blockSignals(True)
        self._draw.setChecked(checked)
        self._draw.setText("Dừng đặt điểm" if checked else "Đặt điểm trên lát cắt")
        self._draw.blockSignals(False)

    def _end_placement(self) -> None:
        if self._place.currentNodeActive:
            self._place.setCurrentNodeActive(False)
        self._place.setCurrentNode(None)
        self._set_place_checked(False)

    def _toggle_placement(self, enabled: bool) -> None:
        if not enabled or not self._can_edit():
            self._end_placement()
            self._update_status()
            return
        if self._scene is None:
            try:
                self._scene = SlicerCanalScene(
                    self._volume, self._bundle.volume_affine_lps, self._radius.value, self._queue_update,
                )
            except GEOMETRY_ERRORS as exc:
                self._startup_error = str(exc)
                self._end_placement()
                self._update_status()
                self._sync_step7()
                return
            self._startup_error = ""
            self._sync_step7()
        self._scene.set_visible(True, editable=True)
        self._place.setCurrentNode(self._scene.markups)
        self._place.setPlaceModePersistency(True)
        self._place.setPlaceModeEnabled(True)
        self.refresh()

    def _selected_index(self) -> Optional[int]:
        if self._scene is None or not self._can_edit():
            return None
        row = self._points.currentRow
        indices = self._scene.point_indices()
        return indices[row] if 0 <= row < len(indices) else None

    def _sync_selection(self, *_args: Any) -> None:
        index = self._selected_index()
        selected = index is not None
        self._delete.setEnabled(selected)
        self._insert.setEnabled(selected and self._points.currentRow + 1 < self._points.count)
        point = None
        if selected:
            try:
                point = self._scene.point_lps(index)
            except GEOMETRY_ERRORS:
                # An undefined point may still be deleted.
                self._insert.setEnabled(False)
        for axis, spin in enumerate(self._coordinates):
            spin.setEnabled(point is not None)
            spin.blockSignals(True)
            spin.setValue(float(point[axis]) if point is not None else 0.0)
            spin.blockSignals(False)

    def _edit_coordinate(self, axis: int, value: float) -> None:
        index = self._selected_index()
        if index is not None:
            try:
                self._scene.edit_coordinate(index, axis, value)
            except GEOMETRY_ERRORS as exc:
                self._status.setText(str(exc))

    def _insert_point(self, *_args: Any) -> None:
        self._end_placement()
        index = self._selected_index()
        if index is not None and self._points.currentRow + 1 < self._points.count:
            try:
                self._scene.insert_midpoint(index)
                self._points.setCurrentRow(self._points.currentRow + 1)
            except GEOMETRY_ERRORS as exc:
                self._status.setText(str(exc))

    def _delete_point(self, *_args: Any) -> None:
        self._end_placement()
        index = self._selected_index()
        if index is not None:
            self._timer.stop()
            self._scene.markups.RemoveNthControlPoint(index)

    def _radius_changed(self, value: float) -> None:
        if not math.isfinite(value) or value == self._radius.maximum:
            # The zero position is an invalid input and blocks both draft and approval.
            self._radius.blockSignals(True)
            self._radius.setValue(0.0)
            self._radius.blockSignals(False)
        self._queue_update()

    def _queue_update(self, *_args: Any) -> None:
        if self._scene is not None and self._bundle is self.session.demo_bundle and self._eligible():
            self._timer.start(0)

    def _record_partial_history(self) -> None:
        """Keep incomplete points undoable without versioning an anatomy artifact."""
        # The shell binds its refresh callback before constructing the session adapter.
        shell = getattr(self._on_change, "__self__", None)
        adapter = getattr(shell, "session_adapter", None)
        if (adapter is None or adapter._canal is not self or adapter.suppressed
                or getattr(adapter.panel._bound, "gate", None) is not self.session.gate
                or not adapter.can_edit()
                or getattr(self.session.gate, "is_intake_blocked", None) is not False
                or is_ai_actor(self._actor_provider())):
            return
        if not math.isfinite(self._radius.value) or self._radius.value <= 0:
            return
        try:
            inputs = adapter._canal_inputs()
        except GEOMETRY_ERRORS:
            return  # Out-of-FOV or undefined points cannot enter CAD history.
        # Otherwise the adapter's next sync would treat the already displayed
        # points as a new command and invalidate downstream review via the stack.
        current = adapter.panel.current_cad
        if (not inputs.get("canal_points_lps")
                and not current.canal_points_lps and current.canal_radius_mm is None):
            return  # AUDIT-V239 P2-1: empty 0-point scene must not push a no-op undo entry.
        target = replace(current, **inputs)
        if target != current:
            adapter.panel.record_edit(target, applied=True)

    def _invalidate_step7_on_fault(self, error: str) -> None:
        editor = getattr(self.session, "plan_edit", None)
        if editor is not None and not getattr(editor, "preview_only", True) and hasattr(editor, "set_clinician_canal"):
            editor.set_clinician_canal(None, error)

    def _update_draft(self) -> None:
        if self._scene is None:
            return
        timer = getattr(self, "_timer", None)
        if (self._bundle is not self.session.demo_bundle or not self._eligible()
                or self._volume != getattr(self.session.demo_scene, "volume_node", None)):
            if timer is not None and timer.pending and not getattr(timer, "_firing", False):
                timer.stop()
            self._sync_error = None
            self.refresh()
            return
        had_fault = self._sync_error is not None
        prev_inputs = getattr(self._scene, "_inputs", None)
        try:
            changed = self._scene.update(self._radius.value)
            if self._scene.draft is None:
                if changed:
                    self._version_invalid_change()
                self._record_partial_history()
            elif changed:
                gate = self.session.gate
                actor = self._actor_provider()
                if is_ai_actor(actor):
                    gate.mark_ai_regenerated(ARTIFACT_ID)
                else:
                    gate.record_placement_edit(ARTIFACT_ID, actor, note="Chỉnh bản nháp ống thần kinh.")
        except Exception as exc:  # noqa: BLE001 - keep pending/fault so transient MRML errors fail closed
            self._scene._inputs = prev_inputs
            self._sync_error = f"không đồng bộ được ống thần kinh ({type(exc).__name__}: {exc})"
            self._invalidate_step7_on_fault(self._sync_error)
            raise
        self._sync_error = None
        if timer is not None and timer.pending and not getattr(timer, "_firing", False):
            timer.stop()  # synchronous flush before Save / Undo / Redo after successful update
        if not changed:
            if had_fault:
                self._sync_step7()
                self.refresh()
            if self._scene.error:
                self._sync_selection()
            return

        # update() also reports rejected edits. Keep the editor in sync for correction.
        self._sync_step7()

        current_row = self._points.currentRow
        self._points.blockSignals(True)
        self._points.clear()
        markups = self._scene.markups
        for number, index in enumerate(self._scene.point_indices(), 1):
            self._points.addItem(f"{number} · {markups.GetNthControlPointLabel(index)}")
        self._points.setCurrentRow(min(max(0, current_row), self._points.count - 1))
        self._points.blockSignals(False)
        self.refresh()
        if self._on_change is not None:
            self._on_change()

    def _canal_was_approved(self) -> bool:
        """True once anatomy_canal left the never-approved draft states (ReviewGraph state + log)."""
        graph = self.session.gate.graph
        art = graph.a.get(ARTIFACT_ID)
        if art is None:
            return False
        if art.state not in ("draft_ai", "edited_by_clinician"):
            return True  # approved / under_review / rejected / superseded
        return any(event.get("artifact") == ARTIFACT_ID and event.get("to") == "approved"
                   for event in graph.log)

    def _version_invalid_change(self) -> None:
        """P1-2: an invalid edit of a once-approved canal is still a content change.

        V2-39 keeps never-approved 0/1-point drafts unversioned. After approval every
        geometry change versions anatomy_canal and supersedes all downstream review,
        including approved_plan, so export closes until the chain is reviewed again.
        """
        if not self._canal_was_approved():
            return
        gate = self.session.gate
        actor = self._actor_provider()
        if is_ai_actor(actor):
            gate.mark_ai_regenerated(ARTIFACT_ID)
        else:
            # Directly on ReviewGraph: invalidation must not be blocked by the intake lock.
            gate.graph.new_version(ARTIFACT_ID, by=str(actor).strip(), state="edited_by_clinician")

    def flush_pending(self) -> None:
        """Flush a queued 0 ms canal edit (or retry after a prior sync fault) synchronously."""
        timer = getattr(self, "_timer", None)
        if timer is not None and timer.pending:
            timer.flush()
        elif self._sync_error is not None and self._scene is not None:
            self._update_draft()

    def clinician_canal(self) -> Any:
        """Canal for Step 7: CanalPath, an error string for invalid/faulted manual canal, or None."""
        if self._bundle is not self.session.demo_bundle or not self._eligible():
            return None
        if self._startup_error:
            return f"không khởi tạo được trình vẽ ống thần kinh: {self._startup_error}"
        if self._scene is None:
            return None
        self.flush_pending()
        if self._sync_error is not None:
            return self._sync_error
        if self._scene is None or self._bundle is not self.session.demo_bundle or not self._eligible():
            return None
        if self._scene.draft is not None:
            return self._scene.draft.path
        if not len(self._scene.point_indices()):
            return None  # nothing drawn: Step 7 keeps the AI mask
        return self._scene.error or "Cần ít nhất hai điểm điều khiển theo thứ tự dọc ống."

    def _sync_step7(self) -> None:
        from ..logic.implant_edit import sync_clinician_canal

        sync_clinician_canal(self.session)

    def _update_status(self) -> None:
        self.clearance_mm = None
        self._measurement_error = None
        error = self._startup_error or self._sync_error or (self._scene.error if self._scene is not None else None)
        if error:
            self._status.setText(f"Chưa đo được · {error}")
        elif self.draft is None:
            text = "Đặt điểm theo thứ tự dọc ống. Kéo điểm trong các khung nhìn để chỉnh vị trí."
            if is_ai_actor(self._actor_provider()):
                text = "Nhập mã bác sĩ để vẽ / sửa ống thần kinh."
            self._status.setText(text)
        else:
            editor = self.session.plan_edit
            if self.session.is_real_case():
                implant = self.session.current_real_pose()
            else:
                implant = editor.current_pose if editor is not None else getattr(self._bundle, "selected_implant", None)
            try:
                self.clearance_mm = self.draft.implant_gap_mm(implant)
                gap = "Chưa có implant để đo khoảng cách."
                if self.clearance_mm is not None:
                    gap = (f"Cận dưới khoảng cách đến implant {self.clearance_mm:.3f} mm "
                           "(chưa trừ sai số của ca).")
            except GEOMETRY_ERRORS as exc:
                gap = f"Chưa đo được khoảng cách đến implant · {exc}"
                self._measurement_error = gap
            self._status.setText(f"{_DRAFT_LABEL}\n{gap}")

    def approval_blocker(self) -> Optional[str]:
        """Reason to block Step 3 approval when a manual draft has invalid geometry."""
        self.refresh()
        if self._scene is not None:
            try:
                if self._timer.pending:
                    self._timer.flush()
                else:
                    self._update_draft()
            except Exception as exc:  # noqa: BLE001 - fail closed on MRML read fault
                return self._sync_error or f"Không đọc được ống thần kinh ({type(exc).__name__}): không duyệt"
            if self._sync_error is not None:
                return self._sync_error
            if self._scene is not None and self.draft is None:
                return self._scene.error or "Cần ít nhất hai điểm điều khiển theo thứ tự dọc ống."
        return self._startup_error or self._measurement_error

    def dispose(self, *_args: Any) -> None:
        if self.widget is not None:
            self._timer.stop()
        self._sync_error = None
        self._startup_error = ""
        self.clearance_mm = None
        self._measurement_error = None
        if self._scene is not None:
            self._scene.dispose()
            self._scene = None


def attach_canal_panel(
    layout: Any,
    session: Any,
    actor_provider: Callable[[], str],
    on_change: Optional[Callable[[], None]] = None,
) -> CanalPanel:
    """Mount on Step 3; expose refresh and approval_blocker to the shell."""
    panel = CanalPanel(session, actor_provider, on_change)
    if panel.widget is not None:
        layout.addWidget(panel.widget)
    return panel


def register_canal_step(registry: MutableMapping[int, Any]) -> None:
    """Register the canal presenter and widget with ImplantVN's step registry."""
    registry[STEP_INDEX] = {
        "f_code": "F04",
        "artifact_id": ARTIFACT_ID,
        "presenter_cls": SlicerCanalScene,
        "widget_cls": CanalPanel,
    }
