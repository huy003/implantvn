"""Slicer Step 3 controls for drawing and editing a mandibular canal."""
from __future__ import annotations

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
        self.widget: Any = None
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
        self._points.currentRowChanged.connect(self._update_delete_button)
        layout.addWidget(self._points)
        self._delete = qt.QPushButton("Xóa điểm đã chọn")
        self._delete.clicked.connect(self._delete_point)
        layout.addWidget(self._delete)

        form = qt.QFormLayout()
        self._radius = qt.QDoubleSpinBox()
        self._radius.setDecimals(3)
        self._radius.setRange(0, 1000)  # Widget input range in mm.
        self._radius.setSuffix(" mm")
        self._radius.setSingleStep(0.1)
        self._radius.setKeyboardTracking(False)
        self._radius.setValue(self._default_radius_mm)
        self._radius.valueChanged.connect(self._queue_update)
        form.addRow("Bán kính ống", self._radius)
        layout.addLayout(form)

        self._timer = qt.QTimer(self.widget)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._update_draft)
        self.widget.destroyed.connect(self.dispose)

    def _editor_available(self) -> bool:
        return (
            self._volume is not None and self._volume.GetScene() is not None
            and self.session.current_step == STEP_INDEX and self.session.step_available(STEP_INDEX)
            and self.session.layers.mode != "patient_consultation"
        )

    def _can_edit(self) -> bool:
        return self._editor_available() and not is_ai_actor(self._actor_provider())

    def refresh(self) -> None:
        """Synchronize the panel on shell refresh, including loading another case."""
        if self.widget is None:
            return
        bundle = self.session.demo_bundle
        eligible = getattr(bundle, "pathway", None) in ("mandible", "both")
        volume = getattr(self.session.demo_scene, "volume_node", None) if eligible else None
        if bundle is not self._bundle or volume != self._volume:
            self._timer.stop()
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
        self._draw.setEnabled(self._editor_available())
        self._radius.setEnabled(editable and self._scene is not None)
        self._update_delete_button()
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
                return
            self._startup_error = ""
        self._scene.set_visible(True, editable=True)
        self._place.setCurrentNode(self._scene.markups)
        self._place.setPlaceModePersistency(True)
        self._place.setPlaceModeEnabled(True)
        self.refresh()

    def _update_delete_button(self, *_args: Any) -> None:
        self._delete.setEnabled(self._can_edit() and self._points.currentRow >= 0)

    def _delete_point(self, *_args: Any) -> None:
        index = self._points.currentRow
        if self._scene is not None and self._can_edit() and index >= 0:
            self._scene.markups.RemoveNthControlPoint(index)

    def _queue_update(self, *_args: Any) -> None:
        self._timer.start(0)

    def _update_draft(self) -> None:
        if self._scene is None:
            return
        self._timer.stop()
        if self._bundle is not self.session.demo_bundle:
            self.refresh()
            return
        if not self._scene.update(self._radius.value):
            return

        gate = self.session.gate
        if gate.graph.a[ARTIFACT_ID].state != "edited_by_clinician":
            actor = self._actor_provider()
            if is_ai_actor(actor):
                gate.mark_ai_regenerated(ARTIFACT_ID)
            else:
                gate.record_placement_edit(ARTIFACT_ID, actor, note="Chỉnh bản nháp ống thần kinh.")

        current_row = self._points.currentRow
        self._points.clear()
        markups = self._scene.markups
        for index in range(markups.GetNumberOfControlPoints()):
            self._points.addItem(markups.GetNthControlPointLabel(index))
        self._points.setCurrentRow(min(current_row, self._points.count - 1))
        self.refresh()
        if self._on_change is not None:
            self._on_change()

    def _update_status(self) -> None:
        error = self._startup_error or (self._scene.error if self._scene is not None else None)
        if error:
            self._status.setText(f"Chưa đo được · {error}")
        elif self.draft is None:
            text = "Đặt điểm theo thứ tự dọc ống. Kéo điểm trong các khung nhìn để chỉnh vị trí."
            if is_ai_actor(self._actor_provider()):
                text = "Nhập mã bác sĩ để vẽ / sửa ống thần kinh."
            self._status.setText(text)
        else:
            editor = self.session.plan_edit
            implant = editor.current_pose if editor is not None else getattr(self._bundle, "selected_implant", None)
            try:
                result = self.draft.clearance_for_implant(implant)
                gap = "Chưa có implant để đo khoảng cách."
                if result is not None:
                    gap = f"Cận dưới khoảng cách đến implant {result.clearance_mm:.3f} mm."
            except GEOMETRY_ERRORS as exc:
                gap = f"Chưa đo được khoảng cách đến implant · {exc}"
            self._status.setText(f"{_DRAFT_LABEL}\n{gap}")

    def approval_blocker(self) -> Optional[str]:
        """Reason to block Step 3 approval when a manual draft has invalid geometry."""
        self.refresh()
        if self._scene is not None:
            self._update_draft()
        return self._startup_error or (self._scene.error if self._scene is not None else None)

    def dispose(self, *_args: Any) -> None:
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
