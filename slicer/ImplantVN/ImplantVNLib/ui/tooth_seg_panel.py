"""Step 3 single-tooth drafts. All MRML access stays on the Qt thread."""
from __future__ import annotations

import numpy as np

from ivn import frames
from ivn.fdi_assign import FDI_ORDER
from ivn.seg_runner import DENTAL_SEGMENTATOR_LABELS
from ..logic.guide_export_step import points_from_markups_node
from ..logic.implant_edit import SlicerImplantScene
from ..logic.mrml_bridge import line_markup_from_points_lps
from ..logic.real_sample_scene import _fast_model_node
from ..logic.real_segmentation import LABEL_TO_MASK_KEY
from ..logic.tooth_seg_step import ToothSegStep

_JAWS = {"mandible": "lower", "maxilla": "upper"}


def _labels(bundle, jaw):
    """Restore the original integer labels, including bone for the cervical estimate."""
    if bundle.masks.get(f"{jaw}_teeth") is None:
        raise ValueError("Thiếu phân đoạn răng của hàm đang mở.")
    labels = np.zeros(bundle.volume_data.shape, dtype=np.uint8)
    for code, label in DENTAL_SEGMENTATOR_LABELS.items():
        mask = bundle.masks.get(LABEL_TO_MASK_KEY[label])
        if mask is None:
            continue
        if mask.dtype != np.bool_ or mask.shape != labels.shape:
            raise ValueError("Mặt nạ phân đoạn không khớp lưới CBCT.")
        if labels[mask].any():
            raise ValueError("Các nhãn phân đoạn bị chồng lấn.")
        labels[mask] = code
    return labels


def _report(metrics):
    def xyz(values):
        return ", ".join(f"{value:.3f}" for value in values)

    neck = "chưa xác định"
    if metrics["neck_lps"] is not None:
        method = "tiếp xúc xương" if metrics["neck_method"] == "bone_contact_transition" else "eo hình học"
        neck = f'{xyz(metrics["neck_lps"])} mm ({method})'
    return (
        f'R{metrics["target_fdi"]} · {metrics["status"]} · {metrics["review_status"]}\n'
        f'Thể tích răng {metrics["volume_mm3"]:.3f} mm³\n'
        f'Khoang kín {metrics["enclosed_void_mm3"]:.3f} mm³\n'
        f'Trục chóp → thân (LPS) {xyz(metrics["axis_lps"])}\n'
        f'Cổ răng (LPS) {neck}\n{metrics["warning_vi"]}'
    )


class ToothSegPanel:
    """One expanded drawer, bound to one bundle and one ToothSegStep."""

    @staticmethod
    def available(session):
        bundle = session.demo_bundle
        return (session.current_step == 3 and session.layers.mode == "clinician"
                and session.is_real_case() and session.step_available(3)
                and getattr(session.gate, "is_intake_blocked", None) is False and bundle.pathway in _JAWS
                and bundle.masks.get(f"{_JAWS[bundle.pathway]}_teeth") is not None)

    def __init__(self, session):
        import qt
        import slicer

        self.session = session
        self.bundle = session.demo_bundle
        self.jaw = _JAWS[self.bundle.pathway]
        self.step = ToothSegStep()
        self.future = None
        self._owned_seeds = None
        self._observers = []
        self._previews = []
        self._disposed = False
        self.widget = qt.QWidget()
        layout = qt.QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)

        def note(text):
            label = qt.QLabel(text)
            label.setTextFormat(qt.Qt.PlainText)
            label.setWordWrap(True)
            layout.addWidget(label)
            return label

        self.fdi = qt.QComboBox()
        self.fdi.addItem("Chọn FDI răng cần tách…")
        for number in FDI_ORDER:
            if (number < 30) == (self.jaw == "upper"):
                self.fdi.addItem(f"R{number}", number)
        self.fdi.currentIndexChanged.connect(self.cancel)
        layout.addWidget(self.fdi)
        note("Chọn danh sách mốc hoặc đặt trên lát cắt / 3D. Mốc đầu nằm trong răng đích. "
             "Nếu răng dính nhau, thêm một mốc trong mỗi răng kề.")
        self.seeds = slicer.qMRMLNodeComboBox()
        self.seeds.nodeTypes = ["vtkMRMLMarkupsFiducialNode"]
        self.seeds.selectNodeUponCreation = self.seeds.addEnabled = self.seeds.removeEnabled = False
        self.seeds.noneEnabled = True
        self.seeds.setMRMLScene(slicer.mrmlScene)
        self.seeds.setCurrentNode(None)
        self.seeds.connect("currentNodeChanged(vtkMRMLNode*)", self._select_seeds)
        layout.addWidget(self.seeds)
        self.seed_info = note("")
        self.place_button = qt.QPushButton("Đặt mốc đích")
        self.place_button.clicked.connect(self._place)
        self.undo_button = qt.QPushButton("Bỏ mốc cuối")
        self.undo_button.clicked.connect(self._undo)
        layout.addWidget(self.place_button)
        layout.addWidget(self.undo_button)
        self.run_button = qt.QPushButton("Tách răng 3D (nháp)")
        self.run_button.clicked.connect(self._submit)
        layout.addWidget(self.run_button)
        self.cancel_button = qt.QPushButton("Hủy / xóa bản nháp")
        self.cancel_button.clicked.connect(self.cancel)
        layout.addWidget(self.cancel_button)
        self.status = note("")
        self.timer = qt.QTimer(self.widget)
        self.timer.setInterval(75)
        self.timer.timeout.connect(self._finish)
        self._sync()

    @property
    def preview_node(self):
        return self._previews[0] if self._previews else None

    def active(self):
        return (not self._disposed and self.session.demo_bundle is self.bundle
                and self.session.case_id == self.bundle.case_id and self.available(self.session))

    def _sync(self):
        node = self.seeds.currentNode()
        if node is not None and node.GetScene() is None:
            node = None  # node left the scene: never touch its control points
        count = node.GetNumberOfDefinedControlPoints() if node is not None else 0
        editable = node is None or node is self._owned_seeds
        info = f"1 mốc đích · {count - 1} mốc răng kề" if count else "Chưa có mốc đích"
        if not editable:
            info += " · Chọn None để đặt mốc riêng."
        self.seed_info.setText(info)
        self.place_button.setEnabled(editable)
        self.place_button.setText("Thêm mốc răng kề (tùy chọn)" if count else "Đặt mốc đích")
        self.undo_button.setEnabled(editable and count > 0)
        self.run_button.setEnabled(self.future is None and self.fdi.currentIndex > 0 and count > 0)

    def _detach(self):
        for node, tag in self._observers:
            node.RemoveObserver(tag)
        self._observers.clear()

    def _select_seeds(self, node):
        if self._disposed:
            return
        self._detach()
        self.cancel()
        if self._owned_seeds is not None and self._owned_seeds.GetScene() is not None:
            self._owned_seeds.SetDisplayVisibility(node is self._owned_seeds)
        if node is not None:
            for event in (node.PointModifiedEvent, node.PointAddedEvent, node.PointRemovedEvent,
                          node.PointPositionDefinedEvent, node.PointPositionUndefinedEvent,
                          node.TransformModifiedEvent):
                self._observers.append((node, node.AddObserver(event, self._invalidate)))

    def _place(self):
        import slicer

        if not self.active():
            return
        self.cancel()
        node = self._owned_seeds
        if node is None or node.GetScene() is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Mốc tách răng · NHÁP")
            self._owned_seeds = node
            node.SetSaveWithScene(False)
            node.CreateDefaultDisplayNodes()
            node.GetDisplayNode().SetSaveWithScene(False)
        elif self.seeds.currentNode() is None:
            # Starting over after deselecting the list must not reuse a hidden target.
            node.RemoveAllControlPoints()
        self.seeds.setCurrentNode(node)
        logic = slicer.modules.markups.logic()
        logic.SetActiveList(node)
        if not logic.StartPlaceMode(False):
            self.status.setText("Không mở được chế độ đặt mốc.")

    def _stop_placement(self):
        import slicer

        node = self._owned_seeds
        logic = slicer.app.applicationLogic()
        if (node is not None and node.GetScene() is not None
                and logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID()):
            logic.GetInteractionNode().SwitchToViewTransformMode()

    def _undo(self):
        node = self.seeds.currentNode()
        if node is not None and node is self._owned_seeds and node.GetNumberOfControlPoints():
            self.cancel()
            node.RemoveNthControlPoint(node.GetNumberOfControlPoints() - 1)

    def _submit(self):
        self.cancel()
        if not self.active():
            return
        try:
            node = self.seeds.currentNode()
            if node is None or node.GetScene() is None or self.fdi.currentIndex <= 0:
                raise ValueError("Chọn FDI và đặt mốc đích.")
            points = points_from_markups_node(node, minimum=1)
            if len(points) != node.GetNumberOfControlPoints():
                raise ValueError("Còn mốc chưa đặt xong.")
            self.future = self.step.submit(
                case_id=self.bundle.case_id, target_fdi=self.fdi.currentData, jaw=self.jaw,
                affine_lps_mm=self.bundle.volume_affine_lps, seed_lps=points,
                labels=_labels(self.bundle, self.jaw))
            self.status.setText("Đang tách răng 3D…")
            self.timer.start()
            self._sync()
        except Exception as exc:
            self._error(exc)

    def _finish(self):
        future = self.future
        if future is None:
            return
        if not self.active():
            self.cancel()
            return
        if not future.done():
            return
        self.timer.stop()
        self.future = None
        try:
            tooth = future.result()
            if tooth is not self.step.result or tooth.target_fdi != self.fdi.currentData:
                self.cancel()
                return
            self._show(tooth)
            self.status.setText(_report(self.step.measurements()))
            self._sync()
        except Exception as exc:
            self._error(exc)

    def _draft_node(self, node):
        self._previews.append(node)
        node.SetSaveWithScene(False)
        node.SetSelectable(False)
        node.SetAttribute("ImplantVN.Status", "ESTIMATED")
        node.SetAttribute("ImplantVN.ReviewStatus", "draft_ai")
        node.SetAttribute("ImplantVN.RequiresDoctorConfirmation", "True")
        if node.IsA("vtkMRMLMarkupsNode"):
            node.SetLocked(True)
            node.SetHideFromEditors(True)
        node.GetDisplayNode().SetSaveWithScene(False)
        node.GetDisplayNode().SetVisibility(True)

    def _show(self, tooth):
        import slicer

        title = f"R{tooth.target_fdi} · ESTIMATED"
        # Preserve the checked LPS vertices exactly. Default vtkPoints rounds to
        # float32, which changes the self-intersection result on the upper arch.
        self._draft_node(_fast_model_node(
            tooth.vertices_lps, tooth.faces, name=title, color=(0.08, 0.82, 0.84), opacity=0.8))
        self.preview_node.GetDisplayNode().SetVisibility2D(True)
        self._draft_node(line_markup_from_points_lps(
            tooth.apex_lps, tooth.crown_tip_lps, name=f"Trục {title}"))
        if tooth.neck_lps is not None:
            neck = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", f"Cổ {title}")
            neck.CreateDefaultDisplayNodes()
            self._draft_node(neck)
            neck.AddControlPoint(*frames.lps_to_ras_points(tooth.neck_lps)[0])

    def _error(self, exc):
        self.cancel()
        self.status.setText(f"Không tách được răng. Kiểm tra mốc trong răng cùng hàm. {exc}")

    def _invalidate(self, *_args):
        # PointModifiedEvent also fires while placing a point. Keep placement active.
        self.timer.stop()
        self.future = None
        self.step.cancel()
        while self._previews:
            node = self._previews.pop()
            if node.GetScene() is not None:
                SlicerImplantScene._remove_owned_node(node)
        self.status.clear()
        self._sync()

    def cancel(self, *_args):
        if not self._disposed:
            self._stop_placement()
            self._invalidate()

    def dispose(self):
        if self._disposed:
            return
        self._detach()
        self.cancel()
        self._disposed = True
        self.step.close()
        self.seeds.setMRMLScene(None)
        if self._owned_seeds is not None and self._owned_seeds.GetScene() is not None:
            SlicerImplantScene._remove_owned_node(self._owned_seeds)
        self._owned_seeds = self.bundle = None
        self.widget.hide()
        self.widget.deleteLater()
