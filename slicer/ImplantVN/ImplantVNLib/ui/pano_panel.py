"""Transient, editable Step 2 preview. MRML and Qt stay on the UI thread."""
from __future__ import annotations

import numpy as np

from ivn.geom.dicom_io import Volume
from ..logic.mrml_bridge import _parent_world_matrix_ras
from ..logic.pano_step import PanoStepError, PanoStepPresenter, PanoStepWidget, cpr_section, load_pano_bsr_preset
from ..logic.reslice_measure_step import volume_affine_lps


def _pixmap(data, display, width, height):
    """Use the active CBCT window and a self-contained grayscale image in memory."""
    import qt

    window, level = display.GetWindow(), display.GetLevel()
    if not np.isfinite([window, level]).all() or window <= 0:
        raise ValueError("Cửa sổ CBCT không hợp lệ.")
    pixels = np.clip(((data - level) / window + 0.5) * 255, 0, 255).astype(np.uint8)
    rows, cols = pixels.shape
    header = f"P5\n{cols} {rows}\n255\n".encode("ascii")
    image = qt.QImage.fromData(qt.QByteArray(header + pixels.tobytes()))
    if image.isNull():
        raise ValueError("Không hiển thị được ảnh nháp.")
    return qt.QPixmap.fromImage(image).scaled(width, height, qt.Qt.KeepAspectRatio, qt.Qt.SmoothTransformation)


class PanoPanel:
    """One draft bound to one case and its actual CBCT display node."""

    @staticmethod
    def available(session):
        volume = getattr(session.demo_scene, "volume_node", None)
        return (session.current_step == 2 and session.layers.mode == "clinician"
                and session.demo_bundle is not None and session.step_available(2)
                and getattr(session.gate, "is_intake_blocked", None) is False and volume is not None
                and volume.GetScene() is not None and volume.GetDisplayNode() is not None)

    def __init__(self, session):
        import qt
        import slicer

        self.session = session
        self.bundle = session.demo_bundle
        self.volume_node = session.demo_scene.volume_node
        self.display_node = self.volume_node.GetDisplayNode()
        self.presenter = PanoStepPresenter()
        self._disposed = self._live = False
        self._owned_curve = self._owned_display = None
        self._curve_observers = []
        self._preset_error = None
        self.cpr_image = None
        self.widget = qt.QWidget()
        layout = qt.QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)

        def note(text):
            label = qt.QLabel(text)
            label.setTextFormat(qt.Qt.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)
            return label

        self.warning = note("ESTIMATED · draft_ai · requires_doctor_confirmation=True\n"
                            "Bác sĩ cần kiểm tra lại cung. Ảnh dựng từ CBCT, không phải phim OPG.")
        note("Chọn cung có sẵn hoặc đặt ít nhất 3 điểm trên lát ngang, từ răng sau qua "
             "vùng răng cửa đến bên đối diện. Nhấp phải để kết thúc, kéo điểm để chỉnh.")
        self.curves = slicer.qMRMLNodeComboBox()
        self.curves.nodeTypes = ["vtkMRMLMarkupsCurveNode"]
        self.curves.selectNodeUponCreation = self.curves.addEnabled = self.curves.removeEnabled = False
        self.curves.noneEnabled = True
        self.curves.setMRMLScene(slicer.mrmlScene)
        self.curves.setCurrentNode(None)
        layout.addWidget(self.curves)
        row = qt.QHBoxLayout()
        self.place_button = qt.QPushButton("Đặt điểm cung")
        self.undo_button = qt.QPushButton("Bỏ điểm cuối")
        row.addWidget(self.place_button)
        row.addWidget(self.undo_button)
        layout.addLayout(row)
        self.slab = qt.QDoubleSpinBox()
        self.slab.setRange(1, 40)
        self.slab.setToolTip("Preset BSR quan sát · ESTIMATED · cần bác sĩ xác nhận")
        self.slab.setPrefix("Bề dày MIP ")
        self.slab.setSuffix(" mm")
        layout.addWidget(self.slab)
        self.reset_slab_button = qt.QPushButton("Đặt lại preset BSR")
        self.reset_slab_button.clicked.connect(self._reset_slab)
        layout.addWidget(self.reset_slab_button)
        self.build_button = qt.QPushButton("Dựng Pano && CPR (nháp)")
        layout.addWidget(self.build_button)
        self.status = note("")
        self.pano_preview = note("")
        self.slider = qt.QSlider(qt.Qt.Horizontal)
        layout.addWidget(self.slider)
        self.section_label = note("")
        self.cpr_preview = note("")
        for label in (self.pano_preview, self.cpr_preview):
            label.setAlignment(qt.Qt.AlignCenter)
            label.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        self.step_widget = PanoStepWidget(self.presenter, display_node=self.display_node, preview_only=True)
        layout.addWidget(self.step_widget.widget)
        self.timer = qt.QTimer(self.widget)
        self.timer.setSingleShot(True)
        self.timer.setInterval(220)
        self.timer.timeout.connect(self._render)
        self.curves.connect("currentNodeChanged(vtkMRMLNode*)", self._select)
        self.place_button.clicked.connect(self._place)
        self.undo_button.clicked.connect(self._undo)
        self.build_button.clicked.connect(self._build)
        self.slider.valueChanged.connect(self._section)
        self.slab.valueChanged.connect(self._changed)
        self._observers = [
            (self.display_node, self.display_node.AddObserver("ModifiedEvent", self._section)),
            (self.volume_node, self.volume_node.AddObserver(self.volume_node.TransformModifiedEvent, self._changed)),
            (self.volume_node, self.volume_node.AddObserver(self.volume_node.ImageDataModifiedEvent, self._changed)),
        ]
        self._reset_slab()

    def active(self):
        return (not self._disposed and self.session.demo_bundle is self.bundle and self.available(self.session)
                and self.session.demo_scene.volume_node is self.volume_node
                and self.volume_node.GetDisplayNode() is self.display_node)

    def refresh(self):
        if not self.active():
            return
        node = self.curves.currentNode()
        count = node.GetNumberOfDefinedControlPoints() if node is not None else 0
        self.build_button.setEnabled(count >= 3 and self._preset_error is None)
        self.place_button.setEnabled(node is None or node is self._owned_curve)
        self.undo_button.setEnabled(count > 0 and node is self._owned_curve)

    def _reset_slab(self, *_args):
        if not self.active():
            return
        try:
            slab = float(load_pano_bsr_preset()["slab_thickness_mm"])
        except PanoStepError as exc:
            self._preset_error = str(exc)
            self.slab.setEnabled(False)
        else:
            self._preset_error = None
            self.slab.setEnabled(True)
            self.reset_slab_button.setText(f"Đặt lại preset BSR {slab:g} mm")
            self.slab.blockSignals(True)
            try:
                self.slab.setValue(slab)
            finally:
                self.slab.blockSignals(False)
        self._changed()

    @staticmethod
    def _detach(observers):
        for node, tag in observers:
            node.RemoveObserver(tag)
        observers.clear()

    def _select(self, node):
        if self._disposed:
            return
        self._detach(self._curve_observers)
        self._live = False
        own = self._owned_curve
        if own is not None and own.GetScene() is not None:
            self._stop_placement()
            own.SetDisplayVisibility(node is own)
        if node is not None:
            for event in (node.PointModifiedEvent, node.PointAddedEvent, node.PointRemovedEvent,
                          node.PointPositionDefinedEvent, node.PointPositionUndefinedEvent,
                          node.TransformModifiedEvent):
                self._curve_observers.append((node, node.AddObserver(event, self._changed)))
        self._changed()

    def _place(self):
        import slicer

        if not self.active():
            return
        node = self._owned_curve
        if node is None or node.GetScene() is None:
            self._remove_curve()
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", "Cung Pano · NHÁP")
            self._owned_curve = node
            node.SetSaveWithScene(False)
            node.CreateDefaultDisplayNodes()
            self._owned_display = node.GetDisplayNode()
            self._owned_display.SetSaveWithScene(False)
            node.SetAttribute("ImplantVN.ReviewStatus", "draft_ai")
            node.SetAttribute("ImplantVN.RequiresDoctorConfirmation", "True")
            node.SetAttribute("ImplantVN.Status", "ESTIMATED")
        self.curves.setCurrentNode(node)
        logic = slicer.modules.markups.logic()
        logic.SetActiveList(node)
        if not logic.StartPlaceMode(True):
            self.status.setText("Không mở được chế độ đặt điểm.")

    def _stop_placement(self):
        import slicer

        node = self._owned_curve
        logic = slicer.app.applicationLogic()
        if (node is not None and node.GetScene() is not None
                and logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID()):
            logic.GetInteractionNode().SwitchToViewTransformMode()

    def _undo(self):
        if not self.active():
            return
        self._stop_placement()
        node = self.curves.currentNode()
        if node is not None and node is self._owned_curve and node.GetNumberOfControlPoints():
            node.RemoveNthControlPoint(node.GetNumberOfControlPoints() - 1)

    def _clear(self):
        self.timer.stop()
        self.presenter.reset()
        self.cpr_image = None
        self.slider.setEnabled(False)
        self.pano_preview.clear()
        self.section_label.clear()
        self.cpr_preview.clear()

    def _changed(self, *_args):
        if self._disposed:
            return
        self._clear()
        self.refresh()
        if self._preset_error is not None:
            self.status.setText(self._preset_error)
            return
        if self._live and self.build_button.enabled:
            self.status.setText("Đang cập nhật cung…")
            self.timer.start()
        else:
            self.status.setText("Sẵn sàng dựng ảnh." if self.build_button.enabled else "Cần ít nhất 3 điểm.")

    def _volume(self):
        import slicer

        node = self.volume_node
        return Volume(slicer.util.arrayFromVolume(node), volume_affine_lps(node), node.GetSpacing(), node.GetID())

    def _build(self):
        if not self.active() or self._preset_error is not None:
            return
        self._stop_placement()
        self._live = True
        self._render()

    def _render(self):
        if not self.active() or self._preset_error is not None:
            return
        self._clear()
        node = self.curves.currentNode()
        if node is None or node.GetScene() is None:
            return
        try:
            if node.GetParentTransformNode() is not None:
                _parent_world_matrix_ras(node)  # reject non-rigid transforms before reading world points
            state = self.presenter.preview_from_markups(node, self._volume(), self.slab.value)
            last = len(state.arch_curve.sample_s_mm) - 1
            self.slider.blockSignals(True)
            if self.slider.maximum != last:
                self.slider.setRange(0, last)
                self.slider.setValue(last // 2)
            self.slider.blockSignals(False)
            self.slider.setEnabled(True)
            self.status.setText("Pano · phải → trái bệnh nhân")
            self._section()
        except Exception as exc:
            self._clear()
            if "FOV" in str(exc):
                self.status.setText("Cung hoặc lớp dựng vượt vùng quét CBCT (FOV). "
                                    "Kiểm tra lại điểm cung hoặc giảm bề dày MIP.")
            else:
                self.status.setText(f"Kiểm tra lại điểm cung. {exc}")

    def _section(self, *_args):
        import qt

        pano = self.presenter.state.panoramic
        if pano is None or not self.active():
            return
        try:
            idx = self.slider.value
            self.cpr_image = cpr_section(self._volume(), pano, idx)
            distance = pano.arch.sample_s_mm[idx]
            image = _pixmap(pano.image, self.display_node, 256, 150)
            x = round(distance / pano.arch.arc_length_mm * (image.width() - 1))
            painter = qt.QPainter(image)
            painter.setPen(qt.QColor("#22d3ee"))
            painter.drawLine(x, 0, x, image.height() - 1)
            painter.end()
            self.pano_preview.setPixmap(image)
            self.section_label.setText(f"CPR · {distance:.1f} mm dọc cung · trong → ngoài")
            self.cpr_preview.setPixmap(_pixmap(self.cpr_image, self.display_node, 232, 175))
        except Exception as exc:
            self._clear()
            self.status.setText(f"Không dựng được lát cắt CPR. {exc}")

    def _remove_curve(self):
        for node in (self._owned_curve, self._owned_display):
            if node is not None and node.GetScene() is not None:
                node.GetScene().RemoveNode(node)
        self._owned_curve = self._owned_display = None

    def dispose(self):
        if self._disposed:
            return
        self._disposed = True
        self._detach(self._curve_observers)
        self._detach(self._observers)
        self._clear()
        self._stop_placement()
        self.curves.setMRMLScene(None)
        self.step_widget.dispose()
        self._remove_curve()
        self.volume_node = self.display_node = self.bundle = None
        self.widget.hide()
        self.widget.deleteLater()
