"""Bước 4 trong Slicer: đặt cặp mốc, xem tư thế IOS và kiểm tra QC."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
import logging
import sys
from typing import Any, Callable, Optional

import numpy as np

from ivn import frames, reg, reg_auto, reg_init_triplet, reg_metrics
from ivn.geom.grid import GeometryError
from ivn.review import ReviewError
from ..logic import mrml_bridge as mrml
from ..logic import reg_step as step
from ..logic.workflow_gate import assert_human_clinician

_LOGGER = logging.getLogger(__name__)
_MODES = ("Bộ ba BSR + ICP", "Landmark + ICP", "Thân răng + ICP")
_LISTS = ("Khớp trên IOS", "Khớp trên CBCT", "Kiểm định trên IOS", "Kiểm định trên CBCT")
_AUTO_BUSY_STATUS = "Đang ghép tự động IOS–CBCT ở nền… (bấm 'Hủy ghép tự động' để dừng)"
_QC_ERRORS = (ValueError, RuntimeError, OSError, TypeError, KeyError, reg.RegistrationError,
              frames.FrameError, reg_init_triplet.TripletInitError, reg_metrics.SurfaceMetricsError,
              np.linalg.LinAlgError, ReviewError, GeometryError)


def _distance(value: Any) -> str:
    return "chưa đo được" if value is None else f"{value:.3f} mm"


class _PoseTimer:
    """One token per edit, including when Undo/Open stop us from session_adapter."""

    def __init__(self, widget: Any) -> None:
        self._widget = widget
        self._callbacks = []
        self._pending = None

    @property
    def timeout(self):
        # Preserve timeout.connect for the session's CAD snapshot listener.
        return self

    def connect(self, callback: Callable[[], None]) -> None:
        self._callbacks.append(callback)

    def isActive(self) -> bool:
        return self._pending is not None

    def stop(self) -> None:
        retired, self._pending = self._pending, None
        if retired is not None:
            retired.stop()
            retired.deleteLater()

    def start(self) -> None:
        import qt

        self.stop()
        timer = self._pending = qt.QTimer(self._widget)
        timer.setSingleShot(True)
        timer.timeout.connect(partial(self._fire, timer))
        timer.start(120)

    def _fire(self, timer: Any) -> None:
        if timer is None or timer is not self._pending:
            return
        self.stop()
        for callback in self._callbacks:
            callback()


class RegistrationPanel:
    _history_provider = None

    def __init__(self, session: Any, actor_id: Callable[[], str], shell_refresh: Callable[[], None]) -> None:
        import qt

        self.session = session
        self._actor_id = actor_id
        self._shell_refresh = shell_refresh
        self._bundle = None
        self._markup_nodes = []
        self._transform_node = None
        self._transform_observer = None
        self.last_p2v = None
        self._model = None
        self._model_name = None
        self._mesh_index = 0
        self._base_pose = None
        self._preview_pose = None
        self._target = None
        self._crown_mask = None
        self._need_surface = True
        self._updating = False
        self._scene_observer = None
        self._disposed = False
        self._bite_preset = None
        self._ext_reference_node = None
        self._ext_bite_node = None
        self._ext_selected_ref = None
        self._ext_selected_bite = None
        self._ext_node_observers = []
        self._bite_preview_nodes = []
        self._auto_executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ivn-autoreg"
        )
        self._auto_gen: int = 0
        self._auto_job: Optional[tuple[Future, tuple[Any, ...]]] = None

        self.widget = qt.QGroupBox("Khớp hàm IOS ↔ CBCT")
        layout = qt.QVBoxLayout(self.widget)
        form = qt.QFormLayout()
        self._mesh = qt.QComboBox()
        self._mesh.currentIndexChanged.connect(self._select_mesh)
        form.addRow("Lưới IOS", self._mesh)
        self._mode = qt.QComboBox()
        for label in _MODES:
            self._mode.addItem(label)
        self._mode.currentIndexChanged.connect(self._change_mode)
        form.addRow("Cách khớp", self._mode)
        self._tooth_count = qt.QSpinBox()
        self._tooth_count.setRange(0, 32)
        self._tooth_count.setSpecialValueText("Chưa nhập")
        self._tooth_count.valueChanged.connect(self._landmarks_changed)
        form.addRow("Số răng tham chiếu", self._tooth_count)
        layout.addLayout(form)

        grid = qt.QGridLayout()
        self._place_buttons = []
        for index, label in enumerate(_LISTS):
            button = qt.QPushButton(f"Đặt mốc {label.lower()}")
            button.clicked.connect(partial(self._place, index))
            self._place_buttons.append(button)
            grid.addWidget(button, index // 2, index % 2)
        for index, label in ((0, "Xóa cặp khớp cuối"), (2, "Xóa cặp kiểm định cuối")):
            button = qt.QPushButton(label)
            button.clicked.connect(partial(self._remove_pair, index))
            grid.addWidget(button, 2, index // 2)
        layout.addLayout(grid)
        help_text = qt.QLabel("Đặt cùng thứ tự trên IOS và CBCT. Dùng mốc khớp (FIT) để đăng ký. "
                              "Chọn mốc khác để kiểm định (HELD-OUT) và đo TRE.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self._count = qt.QLabel("")
        layout.addWidget(self._count)

        auto = qt.QPushButton("Ghép tự động IOS–CBCT (đề xuất)")
        auto.setToolTip("Không cần đặt mốc: lấy bề mặt răng từ phân đoạn AI, khớp thô rồi ICP. Kết quả chỉ là đề xuất "
                        "ESTIMATED (nháp AI), không tự duyệt; bấm 'Đặt lại' để hoàn tác.")
        auto.clicked.connect(self._auto_propose)
        layout.addWidget(auto)
        self._auto_btn = auto
        auto_cancel = qt.QPushButton("Hủy ghép tự động")
        auto_cancel.clicked.connect(lambda _c=False: self.cancel_auto(user_initiated=True))
        auto_cancel.setVisible(False)
        layout.addWidget(auto_cancel)
        self._auto_cancel_btn = auto_cancel
        self._auto_pose = None
        self._auto_done_for = None
        self._auto_cancelled_by_user = False
        self.last_proposal = None
        self._run_btn = qt.QPushButton("Chạy khớp IOS ↔ CBCT")
        self._run_btn.clicked.connect(self._run)
        layout.addWidget(self._run_btn)

        self._manual = qt.QGroupBox("Tinh chỉnh theo trục LPS")
        manual_layout = qt.QGridLayout(self._manual)
        self._axis_values = np.zeros(6)
        self._axes = []
        for i, label in enumerate(("dx (mm)", "dy (mm)", "dz (mm)", "rx (°)", "ry (°)", "rz (°)")):
            field = qt.QDoubleSpinBox()
            field.setDecimals(2)
            field.setSingleStep(0.1 if i < 3 else 1.0)
            bounds = 1000.0 if i < 3 else 180.0
            field.setRange(-bounds, bounds)
            field.setKeyboardTracking(False)
            field.valueChanged.connect(partial(self._manual_changed, i))
            self._axes.append(field)
            manual_layout.addWidget(qt.QLabel(label), 2 * (i // 3), i % 3)
            manual_layout.addWidget(field, 2 * (i // 3) + 1, i % 3)
        reset = qt.QPushButton("Đặt lại tinh chỉnh")
        reset.clicked.connect(self._reset_manual)
        manual_layout.addWidget(reset, 4, 0, 1, 3)
        self._dragger = qt.QCheckBox("Hiện tay kéo 3D/2D đăng ký")
        self._dragger.setToolTip("Xoay quanh tâm mốc CBCT. Khi chưa có mốc, dùng tâm thể tích CBCT.")
        self._dragger.toggled.connect(self._toggle_dragger)
        manual_layout.addWidget(self._dragger, 5, 0, 1, 3)
        self._p2v_btn = qt.QPushButton("Tinh chỉnh 6-DOF điểm-thể-tích (P2V)")
        self._p2v_btn.setToolTip("Tinh chỉnh tư thế đang xem bằng cường độ CBCT. Bác sĩ cần kiểm tra lại kết quả.")
        self._p2v_btn.clicked.connect(self._refine_p2v)
        manual_layout.addWidget(self._p2v_btn, 6, 0, 1, 3)
        layout.addWidget(self._manual)
        self._manual.setEnabled(False)

        self._status = qt.QLabel("Chưa chạy ghép tự động. Chọn lưới IOS để bắt đầu.")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)
        self._build_bite(layout)
        self._timer = _PoseTimer(self.widget)
        self._timer.timeout.connect(self._recheck_pose)
        self._auto_timer = qt.QTimer(self.widget)
        if hasattr(self._auto_timer, "setInterval"):
            self._auto_timer.setInterval(80)
        if hasattr(self._auto_timer, "timeout"):
            self._auto_timer.timeout.connect(self._poll_auto_propose)
        try:
            self._preset = step.load_registration_preset()
            self._bite_preset = step.load_bite_preset()
            self._mode.setCurrentIndex(step.MODES.index(self._preset.default_mode))
        except _QC_ERRORS as exc:
            self._preset = None
            self._bite_preset = None
            self._show_error(exc)
        self.widget.destroyed.connect(self.dispose)

    def _make_mrml_model_selector(self) -> Any:
        if "slicer" not in sys.modules:
            return None
        slicer_mod = sys.modules["slicer"]
        scene = getattr(slicer_mod, "mrmlScene", None)
        combo_cls = getattr(slicer_mod, "qMRMLNodeComboBox", None)
        if scene is None or combo_cls is None:
            return None
        combo = combo_cls()
        combo.nodeTypes = ["vtkMRMLModelNode"]
        combo.noneEnabled = True
        combo.addEnabled = False
        combo.removeEnabled = False
        if hasattr(combo, "editEnabled"):
            combo.editEnabled = False
        if hasattr(combo, "renameEnabled"):
            combo.renameEnabled = False
        combo.selectNodeUponCreation = False
        combo.setMRMLScene(scene)
        combo.connect("currentNodeChanged(vtkMRMLNode*)", self._on_external_node_changed)
        return combo

    def _build_bite(self, layout: Any) -> None:
        import ctk
        import qt

        self._bite_group = ctk.ctkCollapsibleButton()
        self._bite_group.text = "Khớp cắn / Scanbody nháp · ESTIMATED"
        self._bite_group.collapsed = True
        layout.addWidget(self._bite_group)
        form = qt.QFormLayout(self._bite_group)
        form.setRowWrapPolicy(qt.QFormLayout.WrapAllRows)
        self._bite_mode = qt.QComboBox()
        self._bite_mode.addItems(["Khớp cắn (Bite)", "Scanbody (Dual-Scan)"])
        self._reference_mesh = qt.QComboBox()
        self._bite_mesh = qt.QComboBox()
        form.addRow("Cách kiểm tra", self._bite_mode)
        form.addRow("Hàm đối kháng / Scanbody", self._reference_mesh)
        form.addRow("Lưới cắn", self._bite_mesh)
        self._ext_reference_node = self._make_mrml_model_selector()
        if self._ext_reference_node is not None:
            form.addRow("Node MRML đối kháng / Scanbody (ngoài ca)", self._ext_reference_node)
        self._ext_bite_node = self._make_mrml_model_selector()
        if self._ext_bite_node is not None:
            form.addRow("Node MRML lưới cắn (ngoài ca)", self._ext_bite_node)
        self._bite_btn = qt.QPushButton("Kiểm tra khớp cắn / Scanbody")
        self._bite_btn.clicked.connect(self._check_bite)
        form.addRow(self._bite_btn)
        self._bite_status = qt.QLabel()
        self._bite_status.setWordWrap(True)
        form.addRow(self._bite_status)
        self.last_bite_qc = None
        for combo in (self._bite_mode, self._reference_mesh, self._bite_mesh):
            combo.currentIndexChanged.connect(self._reset_bite_qc)

    def external_reference_node(self) -> Any:
        combo = getattr(self, "_ext_reference_node", None)
        if combo is not None and hasattr(combo, "currentNode"):
            return combo.currentNode()
        return getattr(self, "_ext_selected_ref", None)

    def external_bite_node(self) -> Any:
        combo = getattr(self, "_ext_bite_node", None)
        if combo is not None and hasattr(combo, "currentNode"):
            return combo.currentNode()
        return getattr(self, "_ext_selected_bite", None)

    def set_external_reference_node(self, node: Any) -> None:
        self._ext_selected_ref = node
        combo = getattr(self, "_ext_reference_node", None)
        if combo is not None and hasattr(combo, "setCurrentNode"):
            combo.setCurrentNode(node)
        else:
            self._on_external_node_changed()

    def set_external_bite_node(self, node: Any) -> None:
        self._ext_selected_bite = node
        combo = getattr(self, "_ext_bite_node", None)
        if combo is not None and hasattr(combo, "setCurrentNode"):
            combo.setCurrentNode(node)
        else:
            self._on_external_node_changed()

    def _clear_external_observers(self) -> None:
        for node, tag in getattr(self, "_ext_node_observers", ()):
            if node is not None and hasattr(node, "RemoveObserver"):
                try:
                    node.RemoveObserver(tag)
                except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                    _LOGGER.debug("RegPanel._clear_external_observers: RemoveObserver skipped (%s)", type(exc).__name__)
        self._ext_node_observers = []

    def _sync_external_observers(self) -> None:
        self._clear_external_observers()
        seen_ids = set()
        for node in (self.external_reference_node(), self.external_bite_node()):
            if node is None or id(node) in seen_ids or not hasattr(node, "AddObserver"):
                continue
            seen_ids.add(id(node))
            for attr in ("ModifiedEvent", "PolyDataModifiedEvent", "TransformModifiedEvent"):
                ev = getattr(node, attr, None)
                if ev is not None:
                    tag = node.AddObserver(ev, self._on_observed_external_node_modified)
                    self._ext_node_observers.append((node, tag))

    def _on_observed_external_node_modified(self, *_args: Any) -> None:
        if not getattr(self, "_updating", False):
            self._reset_bite_qc()

    def _on_external_node_changed(self, *_args: Any) -> None:
        combo_ref = getattr(self, "_ext_reference_node", None)
        if combo_ref is not None and hasattr(combo_ref, "currentNode"):
            self._ext_selected_ref = combo_ref.currentNode()
        combo_bt = getattr(self, "_ext_bite_node", None)
        if combo_bt is not None and hasattr(combo_bt, "currentNode"):
            self._ext_selected_bite = combo_bt.currentNode()
        self._sync_external_observers()
        self._reset_bite_qc()

    def _reset_external_selectors(self) -> None:
        self._clear_external_observers()
        self._ext_selected_ref = None
        self._ext_selected_bite = None
        for combo in (getattr(self, "_ext_reference_node", None), getattr(self, "_ext_bite_node", None)):
            if combo is not None and hasattr(combo, "setCurrentNode"):
                prev = combo.blockSignals(True) if hasattr(combo, "blockSignals") else False
                try:
                    combo.setCurrentNode(None)
                finally:
                    if hasattr(combo, "blockSignals"):
                        combo.blockSignals(prev)

    def _clear_bite_preview(self) -> None:
        nodes = list(getattr(self, "_bite_preview_nodes", ()))
        self._bite_preview_nodes = []
        if not nodes:
            return
        combos = [c for c in (getattr(self, "_ext_reference_node", None), getattr(self, "_ext_bite_node", None))
                  if c is not None and hasattr(c, "blockSignals")]
        prev_states = [c.blockSignals(True) for c in combos]
        try:
            for node in nodes:
                if node is None or not hasattr(node, "GetScene") or node.GetScene() is None:
                    continue
                scene = node.GetScene()
                disp = node.GetDisplayNode() if hasattr(node, "GetDisplayNode") else None
                scene.RemoveNode(node)
                if disp is not None and disp.GetScene() is not None:
                    disp.GetScene().RemoveNode(disp)
        finally:
            for c, st in zip(combos, prev_states):
                c.blockSignals(st)

    def _show_bite_preview(
        self,
        qc: step.BiteScanQC,
        *,
        ref_mesh: Optional[step.Mesh],
        bite_mesh: Optional[step.Mesh],
        scanbody: bool,
    ) -> None:
        self._clear_bite_preview()
        if "slicer" not in sys.modules:
            return
        slicer_mod = sys.modules["slicer"]
        scene = getattr(slicer_mod, "mrmlScene", None)
        if scene is None:
            return

        combos = [c for c in (getattr(self, "_ext_reference_node", None), getattr(self, "_ext_bite_node", None))
                  if c is not None and hasattr(c, "blockSignals")]
        prev_states = [c.blockSignals(True) for c in combos]
        try:
            def _spawn(mesh_lps: step.Mesh, pose_lps: np.ndarray, label: str, rgb: tuple[float, float, float]) -> None:
                mdl = mrml.model_node_from_mesh_lps(
                    mesh_lps[0], mesh_lps[1], name=label, color_rgb=rgb, opacity=0.65
                )
                self._bite_preview_nodes.append(mdl)
                mdl.SetSaveWithScene(False)
                mdl.SetAttribute("ImplantVN.BitePreview", "1")
                mdl.SetAttribute("ImplantVN.Status", reg_auto.STATUS_ESTIMATED)
                mdl.SetAttribute("ImplantVN.Draft", reg_auto.REVIEW_STATUS)
                mdl.SetAttribute("ImplantVN.RequiresDoctorConfirmation", "True")
                tf = scene.AddNewNodeByClass("vtkMRMLLinearTransformNode", f"{label} · Transform")
                self._bite_preview_nodes.append(tf)
                tf.SetSaveWithScene(False)
                tf.SetAttribute("ImplantVN.BitePreview", "1")
                tf.SetAttribute("ImplantVN.Status", reg_auto.STATUS_ESTIMATED)
                tf.SetAttribute("ImplantVN.Draft", reg_auto.REVIEW_STATUS)
                tf.SetAttribute("ImplantVN.RequiresDoctorConfirmation", "True")
                mrml.set_linear_transform_from_lps(tf, pose_lps)
                mdl.SetAndObserveTransformNodeID(tf.GetID())

            try:
                if scanbody and ref_mesh is not None and qc.scanbody_transform_lps is not None:
                    _spawn(ref_mesh, qc.scanbody_transform_lps, "Scanbody khớp nháp (ESTIMATED / draft)", (0.25, 0.82, 0.62))
                elif not scanbody:
                    if ref_mesh is not None and qc.antagonist_transform_lps is not None:
                        _spawn(
                            ref_mesh,
                            qc.antagonist_transform_lps,
                            "Hàm đối khớp cắn nháp (ESTIMATED / draft)",
                            (0.92, 0.72, 0.28),
                        )
                    if bite_mesh is not None and qc.bite_transform_lps is not None:
                        _spawn(bite_mesh, qc.bite_transform_lps, "Lưới bite nháp (ESTIMATED / draft)", (0.42, 0.76, 0.96))
            except Exception:
                self._clear_bite_preview()
                raise
        finally:
            for c, st in zip(combos, prev_states):
                c.blockSignals(st)

    def _reset_bite_qc(self, *_args: Any) -> None:
        self._clear_bite_preview()
        self.last_bite_qc = None
        is_bite = self._bite_mode.currentIndex == 0
        self._bite_mesh.setEnabled(is_bite)
        ext_bt = getattr(self, "_ext_bite_node", None)
        if ext_bt is not None and hasattr(ext_bt, "setEnabled"):
            ext_bt.setEnabled(is_bite)
        self._bite_status.setText("Chỉ kiểm tra nháp. Cần bác sĩ xác nhận.")

    def _check_bite(self, *_args: Any) -> None:
        self._reset_bite_qc()
        used_external = False
        try:
            self._actor()
            if self._bundle is not self.session.demo_bundle:
                raise reg.RegistrationError("Ca đã thay đổi")
            is_scanbody = self._bite_mode.currentIndex == 1
            ext_ref = self.external_reference_node()
            ext_bite = None if is_scanbody else self.external_bite_node()
            if ext_ref is None and ext_bite is None:
                qc = step.bite_scan_qc(
                    self._bundle, self._mesh_index - 1, self._reference_mesh.currentIndex - 1,
                    self._bite_mesh.currentIndex - 1, scanbody=is_scanbody,
                    pose=self._preview_pose, preset=self._preset,
                )
            else:
                used_external = True
                if self._bite_preset is None:
                    self._bite_preset = step.load_bite_preset()
                if self._mesh_index <= 0 or self._mesh_index > len(self._bundle.meshes):
                    raise reg.RegistrationError("thiếu lưới IOS hàm chính")
                if ext_ref is not None and ext_ref is self._model:
                    raise reg.RegistrationError("thiếu bite/SHOT · node đối chứng trùng lưới IOS đang khớp")
                if not is_scanbody and ext_bite is not None and ext_bite is self._model:
                    raise reg.RegistrationError("thiếu bite/SHOT · node lưới cắn trùng lưới IOS đang khớp")
                if not is_scanbody and ext_ref is not None and ext_ref is ext_bite:
                    raise reg.RegistrationError("thiếu bite/SHOT · chọn các node MRML riêng biệt")

                if ext_ref is not None:
                    ref_mesh = step.extract_mrml_mesh_lps(ext_ref, role="Node MRML đối kháng / Scanbody")
                    ref_id = ext_ref.GetID() if hasattr(ext_ref, "GetID") else str(id(ext_ref))
                    ref_nm = ext_ref.GetName() if hasattr(ext_ref, "GetName") else "ref"
                    ref_name = f"mrml:{ref_id}:{ref_nm}"
                elif 0 < self._reference_mesh.currentIndex <= len(self._bundle.meshes):
                    if self._reference_mesh.currentIndex == self._mesh_index:
                        raise reg.RegistrationError("thiếu bite/SHOT · chọn các lưới riêng biệt")
                    m_ref = self._bundle.meshes[self._reference_mesh.currentIndex - 1]
                    ref_mesh = (m_ref.vertices_lps, m_ref.faces)
                    ref_name = m_ref.name
                else:
                    raise reg.RegistrationError("thiếu bite/SHOT · chưa chọn node MRML đối kháng / Scanbody")

                bt_mesh = None
                bt_name = "unused_bite"
                if not is_scanbody:
                    if ext_bite is not None:
                        bt_mesh = step.extract_mrml_mesh_lps(ext_bite, role="Node MRML lưới cắn")
                        bt_id = ext_bite.GetID() if hasattr(ext_bite, "GetID") else str(id(ext_bite))
                        bt_nm = ext_bite.GetName() if hasattr(ext_bite, "GetName") else "bite"
                        bt_name = f"mrml:{bt_id}:{bt_nm}"
                    elif 0 < self._bite_mesh.currentIndex <= len(self._bundle.meshes):
                        if self._bite_mesh.currentIndex == self._mesh_index or (
                            ext_ref is None and self._bite_mesh.currentIndex == self._reference_mesh.currentIndex
                        ):
                            raise reg.RegistrationError("thiếu bite/SHOT · chọn các lưới riêng biệt")
                        m_bt = self._bundle.meshes[self._bite_mesh.currentIndex - 1]
                        bt_mesh = (m_bt.vertices_lps, m_bt.faces)
                        bt_name = m_bt.name
                    else:
                        raise reg.RegistrationError("thiếu bite/SHOT · chưa chọn node MRML lưới cắn")

                qc = step.external_bite_scan_qc(
                    self._bundle,
                    self._mesh_index - 1,
                    reference_mesh=ref_mesh,
                    bite_mesh=bt_mesh,
                    scanbody=is_scanbody,
                    pose=self._preview_pose,
                    preset=self._preset,
                    bite_preset=self._bite_preset,
                    reference_name=ref_name,
                    bite_name=bt_name,
                )
                if qc.status == reg_auto.STATUS_ESTIMATED:
                    self._show_bite_preview(qc, ref_mesh=ref_mesh, bite_mesh=bt_mesh, scanbody=is_scanbody)
        except _QC_ERRORS as exc:
            qc = step.BiteScanQC(str(exc))
        self.last_bite_qc = qc
        if qc.status == "BLOCKED":
            message = qc.reason or "thiếu số đo RMS"
            label_status = "BLOCKED"
        elif qc.scanbody_rms_mm is not None:
            message = f"RMS Scanbody {_distance(qc.scanbody_rms_mm)}"
            label_status = "ESTIMATED / draft" if used_external else qc.status
        else:
            message = f"RMS hàm trên {_distance(qc.upper_rms_mm)} · hàm dưới {_distance(qc.lower_rms_mm)}"
            label_status = "ESTIMATED / draft" if used_external else qc.status
        self._bite_status.setText(f"{label_status} · {message} · Cần bác sĩ xác nhận")

    def _enabled(self) -> bool:
        return (self.session.is_real_case() and self.session.current_step == 4
                and self.session.step_available(4) and self.session.layers.mode == "clinician")

    def _actor(self) -> str:
        if not self._enabled():
            raise reg.RegistrationError("Cần mở Bước 4 trong chế độ Bác sĩ")
        return assert_human_clinician(self._actor_id(), action="đăng ký IOS")

    def _can_refine(self) -> bool:
        return (self._enabled() and self._base_pose is not None and self._preview_pose is not None
                and self._transform_node is not None and self._bundle is self.session.demo_bundle
                and self.session.gate.graph.a["registration"].state in ("draft_ai", "edited_by_clinician"))

    def _require_draft(self) -> None:
        self._actor()
        if not self._can_refine():
            raise reg.RegistrationError("Cần tư thế đăng ký nháp ở Bước 4")

    def refresh(self) -> None:
        bundle = self.session.demo_bundle
        if bundle is not self._bundle:
            self.clear_scene()
            if self._auto_done_for is not bundle:
                self._auto_done_for = None
            self._bundle = bundle
            if self.session.is_real_case():  # A11-14: ngưỡng đã duyệt ghi đè preset
                try:
                    self._preset = step.load_registration_preset(approved=self.session.approved_values())
                    self._bite_preset = step.load_bite_preset()
                except _QC_ERRORS as exc:
                    self._preset = None
                    self._bite_preset = None
                    self._show_error(exc)
            names = [mesh.name for mesh in bundle.meshes] if self.session.is_real_case() else []
            for combo, prompt in ((self._mesh, "Chọn lưới IOS của hàm đang khớp"),
                                  (self._reference_mesh, "Chọn lưới đối chứng"),
                                  (self._bite_mesh, "Chọn lưới cắn")):
                previous = combo.blockSignals(True)
                combo.clear()
                combo.addItems([prompt, *names])
                combo.blockSignals(previous)
            self._bite_group.collapsed = True
            self._bite_mode.setCurrentIndex(0)
            self._tooth_count.blockSignals(True)
            self._tooth_count.setValue(0)
            self._tooth_count.blockSignals(False)
            if self._preset is not None:
                self._auto_cancelled_by_user = False
                self._status.setText("Chưa chạy ghép tự động. Chọn lưới IOS để bắt đầu.")
            self._sync_ios_mesh_visibility()
        enabled = self._enabled()
        self.widget.setVisible(self.session.is_real_case())
        self.widget.setEnabled(enabled and self._preset is not None)
        self._manual.setEnabled(self._base_pose is not None)
        can_refine = self._can_refine()
        self._p2v_btn.setEnabled(can_refine)
        self._dragger.setEnabled(can_refine)
        if not can_refine:
            self._hide_dragger()
        if not enabled:
            self._timer.stop()
        approved = self.session.gate.graph.a["registration"].state == "approved"
        for node in self._markup_nodes:
            node.SetLocked(not enabled)
            node.GetDisplayNode().SetVisibility(enabled)
        if (self.session.demo_mode and self.session.is_real_case() and bundle.masks and self._preset is not None
                and not approved
                and self.session.layers.mode == "clinician" and self._auto_done_for is not bundle):
            self._auto_done_for = bundle  # Chế độ Trải nghiệm: tự đề xuất một lần/ca để hiện IOS đã ghép trên CBCT
            self._auto_propose(from_demo=True)
        keep = enabled or approved or (self.session.demo_mode and self._auto_pose is not None)
        if not self._updating:
            self._display_pose(self._preview_pose if keep else None)

    @property
    def auto_busy(self) -> bool:
        """True khi đề xuất ghép tự động IOS–CBCT đang chạy ở luồng nền."""
        return getattr(self, "_auto_job", None) is not None

    def _ensure_auto_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_auto_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ivn-autoreg")
            self._auto_executor = executor
        return executor

    def _sync_auto_controls(self) -> None:
        busy = self.auto_busy
        auto_btn = getattr(self, "_auto_btn", None)
        if auto_btn is not None and hasattr(auto_btn, "setEnabled"):
            auto_btn.setEnabled(not busy)
        cancel_btn = getattr(self, "_auto_cancel_btn", None)
        if cancel_btn is not None:
            if hasattr(cancel_btn, "setVisible"):
                cancel_btn.setVisible(busy)
            if hasattr(cancel_btn, "setEnabled"):
                cancel_btn.setEnabled(busy)

    def _invalidate_auto_job(self) -> bool:
        was_busy = getattr(self, "_auto_job", None) is not None
        self._auto_gen = getattr(self, "_auto_gen", 0) + 1
        job = getattr(self, "_auto_job", None)
        self._auto_job = None
        timer = getattr(self, "_auto_timer", None)
        if timer is not None and hasattr(timer, "stop"):
            timer.stop()
        if job is not None:
            try:
                job[0].cancel()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("RegPanel._invalidate_auto_job: cancel skipped (%s)", type(exc).__name__)
        self._sync_auto_controls()
        return was_busy

    def cancel_auto(self, *_args: Any, user_initiated: bool = True) -> None:
        """Hủy đề xuất ghép tự động đang chạy bằng cách tăng bộ đếm thế hệ; không chạm ReviewGraph."""
        was_busy = self._invalidate_auto_job()
        if was_busy and not getattr(self, "_disposed", False):
            status = getattr(self, "_status", None)
            if status is not None and hasattr(status, "setText"):
                if user_initiated:
                    self._auto_cancelled_by_user = True
                    status.setText("Đã hủy ghép tự động. Bấm 'Ghép tự động' hoặc đặt mốc để thử lại.")
                else:
                    self._auto_cancelled_by_user = False
                    status.setText("Chưa chạy ghép tự động. Chọn lưới IOS hoặc bấm 'Ghép tự động'.")
            shell_refresh = getattr(self, "_shell_refresh", None)
            if callable(shell_refresh):
                shell_refresh()

    def wait_auto(self, timeout_s: float = 180.0) -> Optional[reg_auto.AutoRegProposal]:
        """Chờ đề xuất ghép tự động đang chạy hoàn tất (dùng cho script/harness; bơm Qt processEvents)."""
        import time

        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while self.auto_busy:
            slicer_mod = sys.modules.get("slicer")
            app = getattr(slicer_mod, "app", None) if slicer_mod is not None else None
            if app is not None and hasattr(app, "processEvents"):
                app.processEvents()
            self._poll_auto_propose()
            if not self.auto_busy or time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        return self.last_proposal

    def _sync_ios_mesh_visibility(self, *, active_model: Any = None, active_index: Optional[int] = None) -> None:
        """Ẩn các lưới IOS phụ chưa được chọn/chưa đăng ký để tránh hàm đối diện trôi lơ lửng trong 3D."""
        session = getattr(self, "session", None)
        refs = getattr(session, "demo_scene", None) if session is not None else None
        nodes = getattr(refs, "mesh_nodes", None) or ()
        if not nodes:
            return
        target = active_model
        if target is None:
            if active_index is not None and 0 <= active_index < len(nodes):
                target = nodes[active_index]
            elif getattr(self, "_model", None) is not None:
                target = self._model
            elif getattr(self, "_bundle", None) is not None and len(nodes) > 1:
                try:
                    idx = step.auto_mesh_index(self._bundle)
                except Exception:  # noqa: BLE001
                    idx = -1
                if 0 <= idx < len(nodes):
                    target = nodes[idx]
        if target is None:
            return
        for node in nodes:
            if node is None:
                continue
            if hasattr(node, "GetScene") and node.GetScene() is None:
                continue
            disp = node.GetDisplayNode() if hasattr(node, "GetDisplayNode") else None
            if disp is None or not hasattr(disp, "SetVisibility"):
                continue
            if node is target:
                disp.SetVisibility(True)
            else:
                has_tf = hasattr(node, "GetParentTransformNode") and node.GetParentTransformNode() is not None
                if not has_tf:
                    disp.SetVisibility(False)

    def _set_model_mpr_contour(self, visible: bool, *, thickness: int = 2) -> None:
        """Bật/tắt đường viền giao cắt 2D MPR (Red/Yellow/Green) cho lưới IOS đích."""
        model = getattr(self, "_model", None)
        if model is None:
            return
        if hasattr(model, "GetScene") and model.GetScene() is None:
            return
        disp = model.GetDisplayNode() if hasattr(model, "GetDisplayNode") else None
        if disp is None:
            return
        if hasattr(disp, "SetVisibility2D"):
            disp.SetVisibility2D(bool(visible))
        elif hasattr(disp, "SetSliceIntersectionVisibility"):
            disp.SetSliceIntersectionVisibility(bool(visible))
        if visible and hasattr(disp, "SetSliceIntersectionThickness"):
            disp.SetSliceIntersectionThickness(int(thickness))

    def clear_scene(self, *_args: Any) -> None:
        self._invalidate_auto_job()
        self._timer.stop()
        self._clear_bite_preview()
        self._reset_external_selectors()
        self._reference_mesh.setCurrentIndex(0)
        self._bite_mesh.setCurrentIndex(0)
        self._hide_dragger()
        self._display_pose(None)
        if self._scene_observer is not None:
            import slicer

            slicer.mrmlScene.RemoveObserver(self._scene_observer)
            self._scene_observer = None
        nodes_to_remove: List[Any] = []
        for node in [*self._markup_nodes, self._transform_node]:
            if node is not None:
                disp = node.GetDisplayNode() if hasattr(node, "GetDisplayNode") else None
                if disp is not None:
                    nodes_to_remove.append(disp)
                nodes_to_remove.append(node)
        for node in nodes_to_remove:
            if node is not None and node.GetScene() is not None:
                node.GetScene().RemoveNode(node)
        self._markup_nodes = []
        self._transform_node = self._model = self._model_name = None
        self._mesh_index = 0
        self.session.registration_qc = None
        self.last_proposal = None
        self._drop_pose()
        self._count.setText("")

    def dispose(self, *_args: Any) -> None:
        if getattr(self, "_disposed", False):
            return
        self._disposed = True
        self.clear_scene()
        executor = getattr(self, "_auto_executor", None)
        self._auto_executor = None
        if executor is not None:
            try:
                executor.shutdown(wait=False)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("RegPanel.dispose: executor.shutdown skipped (%s)", type(exc).__name__)
        for combo in (getattr(self, "_ext_reference_node", None), getattr(self, "_ext_bite_node", None)):
            if combo is not None and hasattr(combo, "setMRMLScene"):
                try:
                    combo.setMRMLScene(None)
                except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                    _LOGGER.debug("RegPanel.dispose: setMRMLScene(None) skipped (%s)", type(exc).__name__)

    def _drop_pose(self) -> None:
        self._invalidate_auto_job()
        self._timer.stop()
        self._reset_bite_qc()
        self._hide_dragger()
        self.last_p2v = None
        self._base_pose = self._preview_pose = self._target = self._crown_mask = None
        self._auto_pose = None
        self._need_surface = True
        self._zero_axes()
        self._manual.setEnabled(False)

    def _invalidate(self, actor: str, *, user_edit: bool) -> None:
        self._reset_bite_qc()
        self.session.registration_qc = None
        gate = self.session.gate
        art = gate.graph.a["registration"]
        if art.state in ("approved", "under_review", "rejected", "superseded"):
            if user_edit:
                gate.mark_clinician_edited("registration", actor, note="Hiệu chỉnh đăng ký IOS")
            else:
                gate.mark_ai_regenerated("registration")

    def _select_mesh(self, index: int) -> None:
        if not self._enabled():
            return
        self._select_mesh_impl(index)

    def _select_mesh_impl(self, index: int, actor: Any = None) -> None:
        try:
            actor = actor or self._actor()
            self._invalidate(actor, user_edit=True)
            self.clear_scene()
            if index == 0:
                return
            import slicer

            refs = self.session.demo_scene
            if refs is None or index > len(refs.mesh_nodes):
                raise reg.RegistrationError("Thiếu lưới IOS trong cảnh Slicer")
            if refs.volume_node is None or refs.volume_node.GetParentTransformNode() is not None:
                raise reg.RegistrationError("Cần volume CBCT ở hệ chuẩn của ca")
            self._model = refs.mesh_nodes[index - 1]
            if self._model.GetParentTransformNode() is not None:
                self._model = None
                raise reg.RegistrationError("Lưới IOS đã có transform trong cảnh Slicer")
            self._model_name = self._model.GetName()
            self._mesh_index = index
            self._sync_ios_mesh_visibility(active_model=self._model)
            self._transform_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "Đăng ký IOS nháp")
            self._scene_observer = slicer.mrmlScene.AddObserver(slicer.mrmlScene.StartCloseEvent, self._scene_closing)
            for idx, label in enumerate(_LISTS):
                node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", label)
                node.SetControlPointLabelFormat(f"{label} %d")
                if idx % 2 == 0:
                    node.SetAndObserveTransformNodeID(self._transform_node.GetID())
                node.CreateDefaultDisplayNodes()
                self._markup_nodes.append(node)
                for event in (node.PointModifiedEvent, node.PointAddedEvent, node.PointRemovedEvent):
                    node.AddObserver(event, partial(self._landmarks_changed, fit=idx < 2))
            self._show_counts()
            self._status.setText("Đặt mốc khớp trên IOS và CBCT.")
        except _QC_ERRORS as exc:
            self._show_error(exc)
            self._mesh.blockSignals(True)
            self._mesh.setCurrentIndex(self._mesh_index)
            self._mesh.blockSignals(False)

    def _scene_closing(self, *_args: Any) -> None:
        self.clear_scene()
        self._mesh.blockSignals(True)
        self._mesh.setCurrentIndex(0)
        self._mesh.blockSignals(False)

    def _change_mode(self, *_args: Any) -> None:
        if not self._enabled():
            return
        try:
            self._invalidate(self._actor(), user_edit=True)
            self._status.setText("Chạy lại với chế độ đã chọn.")
        except _QC_ERRORS as exc:
            self._invalidate("", user_edit=False)
            self._show_error(exc)
        self._timer.stop()
        self._drop_pose()
        self._display_pose(None)

    def _place(self, index: int, *_args: Any) -> None:
        try:
            self._actor()
            if not self._markup_nodes:
                raise reg.RegistrationError("Chọn lưới IOS trước khi đặt mốc")
            import slicer

            node = self._markup_nodes[index]
            logic = slicer.modules.markups.logic()
            logic.SetActiveList(node)
            if not logic.StartPlaceMode(False):
                raise reg.RegistrationError("Slicer chưa mở được chế độ đặt mốc")
        except _QC_ERRORS as exc:
            self._show_error(exc)

    def _remove_pair(self, index: int, *_args: Any) -> None:
        try:
            self._actor()
            if self._markup_nodes:
                nodes = self._markup_nodes[index:index + 2]
                last = max(node.GetNumberOfControlPoints() for node in nodes) - 1
                for node in nodes:
                    if node.GetNumberOfControlPoints() > last >= 0:
                        node.RemoveNthControlPoint(last)
        except _QC_ERRORS as exc:
            self._show_error(exc)

    def _points(self, index: int) -> np.ndarray:
        node = self._markup_nodes[index]
        points = []
        for i in range(node.GetNumberOfControlPoints()):
            if node.GetNthControlPointPositionStatus(i) != node.PositionDefined:
                raise reg.RegistrationError("Có mốc chưa được đặt xong")
            position = [0.0, 0.0, 0.0]
            node.GetNthControlPointPosition(i, position)
            points.append(position)
        return mrml.points_ras_to_lps(points) if points else np.empty((0, 3))

    def _show_counts(self) -> None:
        if self._markup_nodes:
            a, b, c, d = (node.GetNumberOfControlPoints() for node in self._markup_nodes)
            self._count.setText(f"Mốc IOS / CBCT ({a} / {b} khớp, {c} / {d} kiểm định)")

    def _landmarks_changed(self, *_args: Any, fit: bool = False) -> None:
        if self._updating or not self._enabled():
            return
        self._show_counts()
        if self._base_pose is not None:
            if fit:
                self._need_surface = True
            if self._queue_recheck() and not fit:
                self._record_demo_preview()

    def _record_demo_preview(self, *, dragging: bool = False) -> None:
        """Keep automatic previews without FIT undoable without publishing a registration.

        The shell's generic CAD listener versions any unrecorded input change.
        HELD-OUT picks and adjustments to an automatic estimate are still QC
        until the first FIT input. Never apply this to reviewed work or a clinic.
        """
        s = self.session
        if (self._history_provider is None or self._auto_pose is None or self._preview_pose is None
                or not s.demo_mode or s.is_clinic_case() or not self._enabled()
                or self._bundle is not s.demo_bundle
                or getattr(s.gate, "is_intake_blocked", None) is not False):
            return
        adapter = self._history_provider()
        if (adapter is None or adapter.suppressed or adapter.panel._bound is None
                or adapter.panel._bound.gate is not s.gate):
            return
        # Coalesce a drag until QC, except when a previous landmark event
        # already queued a CAD snapshot that will read the new pose first.
        if dragging and not adapter._sync_timer.isActive():
            return
        graph = s.gate.graph
        if any(graph.a[key].state != "draft_ai" for key in {"registration", *graph.downstream("registration")}):
            return
        try:
            values = adapter._registration()
        except reg.RegistrationError:
            return  # A Markups point is still being placed.
        if not any(values["registration_landmarks_lps"][:2]):
            adapter._live_edit("registration", values, automatic=True)

    def _pivot(self) -> np.ndarray:
        return step.rotation_center(step.volume_from_bundle(self._bundle), self._points(1))

    def _hide_dragger(self) -> None:
        node = self._transform_node
        if node is not None:
            if self._transform_observer is not None:
                node.RemoveObserver(self._transform_observer)
                self._transform_observer = None
            display = node.GetDisplayNode()
            if display is not None:
                display.SetEditorVisibility(False)
                display.SetEditorVisibility3D(False)
                display.SetEditorSliceIntersectionVisibility(False)
        previous = self._dragger.blockSignals(True)
        self._dragger.setChecked(False)
        self._dragger.blockSignals(previous)

    def _set_dragger_center(self, pose: np.ndarray) -> None:
        # The CBCT pivot is fixed in world space. Slicer stores it in local IOS RAS.
        center = frames.apply(frames.inverse_rigid(pose), self._pivot())
        self._transform_node.SetCenterOfTransformation(*mrml.points_lps_to_ras(center)[0])

    def _toggle_dragger(self, checked: bool) -> None:
        if not checked:
            self._hide_dragger()
            return
        try:
            self._require_draft()
            node = self._transform_node
            node.CreateDefaultDisplayNodes()
            display = node.GetDisplayNode()
            if display is None or not display.IsA("vtkMRMLTransformDisplayNode"):
                raise reg.RegistrationError("Không tạo được tay kéo đăng ký")
            self._set_dragger_center(self._preview_pose)
            display.SetEditorScalingEnabled(False)
            display.SetEditorScalingSliceEnabled(False)
            display.SetEditorTranslationEnabled(True)
            display.SetEditorTranslationSliceEnabled(True)
            display.SetEditorRotationEnabled(True)
            display.SetEditorRotationSliceEnabled(True)
            display.SetEditorVisibility3D(True)
            display.SetEditorSliceIntersectionVisibility(True)
            display.SetEditorVisibility(True)
            if self._transform_observer is None:
                self._transform_observer = node.AddObserver(node.TransformModifiedEvent, self._transform_changed)
        except _QC_ERRORS as exc:
            self._hide_dragger()
            self._show_error(exc)

    def _transform_changed(self, node: Any, _event: Any) -> None:
        if self._updating or node is not self._transform_node or self._transform_observer is None:
            return
        import slicer
        import vtk

        try:
            self._require_draft()
            matrix = vtk.vtkMatrix4x4()
            if node.GetParentTransformNode() is not None or not node.GetMatrixTransformToParent(matrix):
                raise reg.RegistrationError("Cần transform tuyến tính trực tiếp trong hệ CBCT")
            pose = mrml.transform_ras_to_lps(slicer.util.arrayFromVTKMatrix(matrix))
            self._sync_axes(pose)
            self._preview_pose = pose
            self.last_p2v = self.session.registration_qc = None
            self._reset_bite_qc()
            self._status.setText("ESTIMATED · Đang kiểm tra lại tư thế đã kéo…")
            self._timer.start()
            # Recording a snapshot refreshes the shell. Do not write back to
            # the transform while its TransformModifiedEvent is being handled.
            self._updating = True
            try:
                self._record_demo_preview(dragging=True)
            finally:
                self._updating = False
        except _QC_ERRORS as exc:
            self._timer.stop()
            self.last_p2v = self.session.registration_qc = None
            if node.GetParentTransformNode() is not None:
                import qt

                self._hide_dragger()
                # Slicer 5.8 is still updating the C++ reference list in this event.
                # Re-entering SetAndObserveTransformNodeID here crashes the process.
                qt.QTimer.singleShot(0, partial(self._detach_parent, node))
            else:
                self._display_pose(self._preview_pose)
            self._show_error(exc)

    def _detach_parent(self, node: Any) -> None:
        import slicer

        scene = slicer.mrmlScene
        if (node is not self._transform_node or scene is None or scene.IsClosing()
                or not scene.IsNodePresent(node) or node.GetParentTransformNode() is None):
            return
        node.SetAndObserveTransformNodeID(None)
        if self._model is not None and self._model.GetParentTransformNode() is node:
            self._display_pose(self._preview_pose)

    def _display_pose(self, pose: Any) -> None:
        if self._model is None or self._model.GetScene() is None:
            return
        self._updating = True
        try:
            if pose is None:
                self._model.SetAndObserveTransformNodeID(None)
                self._model.SetName(self._model_name)
                mrml.set_linear_transform_from_lps(self._transform_node, np.eye(4))
                self._set_model_mpr_contour(False)
            else:
                mrml.set_linear_transform_from_lps(self._transform_node, pose)
                if self._dragger.checked:
                    self._set_dragger_center(pose)
                self._model.SetAndObserveTransformNodeID(self._transform_node.GetID())
                approved = self.session.gate.graph.a["registration"].state == "approved"
                auto = self._auto_pose is not None and pose is self._auto_pose
                self._model.SetName("IOS đã duyệt" if approved else
                                    "IOS ghép tự động (ESTIMATED, nháp AI)" if auto else "IOS đăng ký nháp")
                self._set_model_mpr_contour(True, thickness=2)
        finally:
            self._updating = False

    def _inputs(self) -> tuple:
        if self._model is None or not self._markup_nodes:
            raise reg.RegistrationError("Chọn lưới IOS trước")
        mesh = self._bundle.meshes[self._mesh_index - 1]
        ios = (mesh.vertices_lps, mesh.faces)
        fit_ios, fit_cbct = self._points(0), self._points(1)
        if self._auto_pose is None or len(fit_ios) or len(fit_cbct):
            fit_ios, fit_cbct = step.fit_landmark_pairs(fit_ios, fit_cbct, self._preset.registration)
        return ios, fit_ios, fit_cbct, *self._heldout(fit_ios, fit_cbct)

    def _heldout(self, fit_ios: np.ndarray, fit_cbct: np.ndarray) -> tuple:
        source, target = self._points(2), self._points(3)
        return step.heldout_pairs(fit_ios, fit_cbct, source if len(source) else None, target if len(target) else None)

    def _evaluate(self, fixed_pose: Any = None) -> step.RegistrationQC:
        ios, fit_ios, fit_cbct, eval_ios, eval_cbct = self._inputs()
        volume = step.volume_from_bundle(self._bundle)
        mode = step.MODES[self._mode.currentIndex]
        if self._need_surface:
            if len(fit_cbct):
                self._target = step.cbct_surface_from_volume(volume, ios, fit_ios, fit_cbct)
            else:
                points, _, _ = step.teeth_target_from_bundle(self._bundle, self._preset)
                self._target = step.AutoSurface(points)
            if mode == "crown" and len(fit_cbct):
                jaw = "lower" if self._bundle.pathway == "mandible" else "upper"
                mask = self._bundle.masks.get(f"{jaw}_teeth")
                if mask is None:
                    raise reg.RegistrationError("Chế độ thân răng cần mặt nạ răng của đúng hàm")
                init = reg._fit_initial_kabsch_with_loo(
                    fit_ios, fit_cbct, min_keep=self._preset.registration.min_landmark_pairs,
                    min_spread_ratio=self._preset.registration.min_landmark_spread_ratio,
                )
                self._crown_mask = step.crown_mask_from_cbct(
                    mask, volume, ios[0], init, self._preset.crown_mask_match_radius_mm,
                )
            self._need_surface = False
        qc = step.evaluate_registration(
            ios, self._target, fit_ios, fit_cbct, preset=self._preset, mode=mode,
            eval_ios=eval_ios, eval_cbct=eval_cbct, crown_vertex_mask=self._crown_mask,
            reference_tooth_count=int(self._tooth_count.value) or None, fixed_pose=fixed_pose, user_edited=True,
        )
        return replace(qc, estimated=True) if fixed_pose is not None else qc

    def _show_error(self, exc: Exception) -> None:
        self._status.setText(f"CHƯA ĐẠT · {exc}")

    def _show_result(self, qc: step.RegistrationQC) -> None:
        result = qc.registration
        self._sync_axes(result.transform_ios_to_cbct)
        self.session.registration_qc = qc
        self._preview_pose = result.transform_ios_to_cbct
        self._display_pose(self._preview_pose)
        if qc.stability is None:
            state = "Thiếu mốc khớp để kiểm định đầy đủ"
        elif qc.failed_checks:
            state = "CHƯA ĐẠT · " + ", ".join(qc.failed_checks)
        else:
            state = "Chờ bác sĩ xác nhận và duyệt bước"
        lines = []
        if qc.estimated:
            lines.append("ESTIMATED · CHƯA DUYỆT · Cần bác sĩ xác nhận")
        lines.append(state)
        lines.append(f"TRE kiểm định {_distance(qc.rms_mm)} (RMS HELD-OUT) · RMS mốc khớp {_distance(qc.fit_rms_mm)}")
        if self.last_p2v is not None:
            lines.append(f"RMS P2V {_distance(self.last_p2v.rms_mm)} · {self.last_p2v.inlier_fraction:.0%} điểm khớp")
        lines.append(f"RMS lân cận {_distance(qc.surface.rms_mm)} ({qc.surface.matched_fraction:.0%} điểm khớp)")
        if qc.stability is not None:
            lines.append(f"RMS khớp bề mặt {_distance(result.surface_rms_mm)} · "
                         f"Khởi động lại ICP hội tụ {qc.stability.n_converged}/{qc.stability.n_starts} · "
                         f"độ lệch dịch lớn nhất {_distance(qc.stability.max_translation_dev_mm)}")
        lines.append(f"Chế độ thực tế {qc.mode} · Preset {qc.preset_source}")
        self._status.setText("\n".join(lines))
        self._record_demo_preview()
        self._shell_refresh()

    def _refine_p2v(self, *_args: Any) -> None:
        try:
            self._require_draft()
            self._timer.stop()
            self._reset_bite_qc()
            self.last_p2v = self.session.registration_qc = None
            ios, _, _, eval_ios, eval_cbct = self._inputs()
            result = step.refine_p2v(
                ios[0], step.volume_from_bundle(self._bundle), self._preview_pose, self._base_pose,
                self._preset, landmark_iso=None if self._need_surface else getattr(self._target, "iso_value", None),
                eval_ios=eval_ios, eval_cbct=eval_cbct,
            )
            qc = self._evaluate(fixed_pose=result.transform_ios_to_cbct)
            self.last_p2v = result
            self._show_result(qc)
        except _QC_ERRORS as exc:
            self.last_p2v = None
            self._show_error(reg.RegistrationError(f"P2V · Giữ tư thế trước đó. {exc}"))

    def _run(self, *_args: Any) -> None:
        try:
            actor = self._actor()
            self._timer.stop()
            self._invalidate(actor, user_edit=False)
            self._drop_pose()
            self._display_pose(None)
            qc = self._evaluate()
            self._base_pose = qc.registration.transform_ios_to_cbct
            self.session.gate.mark_clinician_edited("registration", actor, note="Đặt mốc đăng ký IOS")
            self._show_result(qc)
            self._manual.setEnabled(True)
        except _QC_ERRORS as exc:
            self._show_error(exc)

    def _auto_context_valid(self, context: tuple[Any, ...]) -> bool:
        if getattr(self, "_disposed", False):
            return False
        bundle, model, mesh_index, workflow_mode, generation = context
        if generation != getattr(self, "_auto_gen", 0):
            return False
        if (bundle is not self.session.demo_bundle
                or bundle is not self._bundle
                or model is not self._model
                or mesh_index != self._mesh_index
                or workflow_mode != self.session.workflow_mode
                or self.session.layers.mode != "clinician"):
            return False
        if model is not None and hasattr(model, "GetScene") and model.GetScene() is None:
            return False
        if self.session.gate.graph.a["registration"].state == "approved":
            return False
        return True

    def _apply_auto_proposal(self, prop: reg_auto.AutoRegProposal) -> None:
        self.last_proposal = prop
        m, secs = prop.metrics, prop.seconds
        lines = []
        if prop.status == reg_auto.STATUS_ESTIMATED:
            self._auto_pose = prop.transform_ios_to_cbct
            self._base_pose = self._preview_pose = self._auto_pose
            self._sync_ios_mesh_visibility(active_model=self._model)
            self._display_pose(self._auto_pose)
            self._manual.setEnabled(True)
            lines.append("ĐỀ XUẤT ESTIMATED (nháp AI, CHƯA DUYỆT) · bác sĩ đặt mốc kiểm định rồi bấm Chạy khớp để QC")
        else:
            lines.append("UNKNOWN (không áp dụng) · " + "; ".join(prop.reasons))
        lines.append(f"RMS bề mặt {_distance(m.get('surface_rms_mm'))} · fitness {m.get('fitness', 0):.2f} · "
                     f"overlap {m.get('overlap_fraction', 0):.2f} · phủ răng CBCT {m.get('target_coverage', 0):.2f}")
        stab = m.get("stability") or {}
        if stab:
            lines.append(f"Ổn định: lệch dịch {_distance(stab.get('max_translation_dev_mm'))}, lệch xoay "
                         f"{stab.get('max_rotation_dev_deg', 0):.3f}° ({stab.get('n_converged')}/{stab.get('n_starts')} hội tụ)")
        lines.append(f"Nhánh {prop.method} · {secs.get('total', 0):.1f} s")
        self._status.setText("\n".join(lines))
        self._shell_refresh()
        self._refit_views()

    def _clear_stale_auto_status(self) -> None:
        if getattr(self, "_disposed", False):
            return
        status = getattr(self, "_status", None)
        if status is not None and hasattr(status, "setText"):
            raw_text = getattr(status, "text", "")
            cur = str((raw_text() if callable(raw_text) else raw_text) or "")
            if cur == _AUTO_BUSY_STATUS or cur.startswith("Đang ghép tự động"):
                status.setText("Đề xuất ghép tự động trước đã bị hủy do thay đổi ngữ cảnh.")

    def _poll_auto_propose(self) -> None:
        job = getattr(self, "_auto_job", None)
        if job is None:
            timer = getattr(self, "_auto_timer", None)
            if timer is not None and hasattr(timer, "stop"):
                timer.stop()
            return
        future, context = job
        if not self._auto_context_valid(context):
            self._invalidate_auto_job()
            self._clear_stale_auto_status()
            return
        if not future.done():
            return
        self._auto_job = None
        timer = getattr(self, "_auto_timer", None)
        if timer is not None and hasattr(timer, "stop"):
            timer.stop()
        self._sync_auto_controls()
        if not self._auto_context_valid(context):
            self._clear_stale_auto_status()
            return
        try:
            prop = future.result()
        except _QC_ERRORS as exc:
            self._show_error(exc)
            return
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("RegPanel._poll_auto_propose: worker error (%s)", type(exc).__name__)
            self._show_error(reg.RegistrationError("Không thể hoàn tất ghép tự động. Thử đặt mốc thủ công."))
            return
        self._apply_auto_proposal(prop)

    def _auto_propose(self, *_args: Any, from_demo: bool = False) -> None:
        """A11-16 / S2-4: đề xuất tư thế IOS bất đồng bộ trên luồng nền; áp dụng qua transform node, không duyệt."""
        if getattr(self, "_disposed", False):
            return
        try:
            if not self.session.is_real_case():
                raise reg.RegistrationError("Chỉ dùng cho ca thật có phân đoạn AI")
            if self._enabled():
                actor = self._actor()
            elif self.session.demo_mode and self.session.layers.mode == "clinician":
                actor = assert_human_clinician(self._actor_id(), action="đăng ký IOS")  # Trải nghiệm: hiện ở mọi bước
            else:
                raise reg.RegistrationError("Cần mở Bước 4 trong chế độ Bác sĩ")
            if self._preset is None:
                raise reg.RegistrationError("Chưa nạp được preset đăng ký")
            if self._mesh_index == 0:
                idx = step.auto_mesh_index(self._bundle)
                if idx < 0:
                    raise reg.RegistrationError("Không xác định được lưới IOS của hàm này; chọn lưới ở ô 'Lưới IOS'")
                self._mesh.blockSignals(True)
                self._mesh.setCurrentIndex(idx + 1)
                self._mesh.blockSignals(False)
                self._select_mesh_impl(idx + 1, actor)  # tạo transform node + danh sách mốc
                if self._model is None:
                    raw_status = getattr(self._status, "text", "")
                    status_msg = str((raw_status() if callable(raw_status) else raw_status) or "")
                    raise reg.RegistrationError("Không chọn được lưới IOS: " + status_msg)

            self._timer.stop()
            self._invalidate(actor, user_edit=False)
            self._drop_pose()
            self.last_proposal = None
            self._display_pose(None)

            # Đọc mốc kiểm định và chụp ngữ cảnh thuần Python ngay trên luồng UI (0 MRML ở luồng nền).
            eval_ios, eval_cbct = self._heldout(self._points(0), self._points(1))
            eval_ios_snap = None if eval_ios is None else np.array(eval_ios, dtype=np.float64, copy=True)
            eval_cbct_snap = None if eval_cbct is None else np.array(eval_cbct, dtype=np.float64, copy=True)
            self._auto_gen = getattr(self, "_auto_gen", 0) + 1
            generation = self._auto_gen
            bundle = self._bundle
            model = self._model
            mesh_index = self._mesh_index
            workflow_mode = self.session.workflow_mode
            preset = self._preset
            context = (bundle, model, mesh_index, workflow_mode, generation)
            self._auto_cancelled_by_user = False

            self._status.setText(_AUTO_BUSY_STATUS)
            executor = self._ensure_auto_executor()
            future = executor.submit(
                step.propose_auto_registration,
                bundle,
                mesh_index - 1,
                preset,
                eval_ios=eval_ios_snap,
                eval_cbct=eval_cbct_snap,
            )
            self._auto_job = (future, context)
            self._sync_auto_controls()
            timer = getattr(self, "_auto_timer", None)
            if timer is not None and hasattr(timer, "start"):
                timer.start()
        except _QC_ERRORS as exc:
            self._show_error(exc)

    def _refit_views(self) -> None:
        try:
            from ..logic.view_fit import fit_views

            refs = self.session.demo_scene
            if refs is not None and self._model is not None:
                fit_views(refs.volume_node, [self._model])
        except ImportError:
            pass

    def _queue_recheck(self) -> bool:
        try:
            self._invalidate(self._actor(), user_edit=True)
            self.last_p2v = None
            self._status.setText("Đang kiểm tra lại tư thế đã chỉnh…")
            self._timer.start()
            return True
        except _QC_ERRORS as exc:
            self._invalidate("", user_edit=False)
            self._preview_pose = None
            self._display_pose(None)
            self._show_error(exc)
            return False

    def _manual_changed(self, index: int, *_args: Any) -> None:
        if not self._updating and self._base_pose is not None:
            if self._queue_recheck():
                try:
                    self._axis_values[index] = self._axes[index].value
                    self._preview_pose = self._manual_pose(self._points(1))
                    self._display_pose(self._preview_pose)
                    self._record_demo_preview()
                except _QC_ERRORS as exc:
                    self._timer.stop()
                    self._show_error(exc)

    def _manual_pose(self, fit_cbct: np.ndarray) -> np.ndarray:
        pivot = step.rotation_center(step.volume_from_bundle(self._bundle), fit_cbct)
        return step.manual_transform(self._base_pose, self._axis_values[:3], self._axis_values[3:], pivot)

    def _sync_axes(self, pose: np.ndarray) -> None:
        self._set_axes(step.manual_parameters(self._base_pose, pose, self._pivot()))

    def _set_axes(self, values: np.ndarray) -> None:
        # Keep exact values for QC and subsequent single-axis edits, despite spinbox rounding.
        if any(not axis.minimum <= value <= axis.maximum for axis, value in zip(self._axes, values)):
            raise reg.RegistrationError("Tư thế vượt phạm vi tinh chỉnh")
        self._axis_values = values
        for axis, value in zip(self._axes, values):
            previous = axis.blockSignals(True)
            axis.setValue(float(value))
            axis.blockSignals(previous)

    def _zero_axes(self) -> None:
        self._set_axes(np.zeros(6))

    def _reset_manual(self, *_args: Any) -> None:
        self._zero_axes()
        self._manual_changed(0)

    def _recheck_pose(self) -> None:
        if not self._enabled() or self._bundle is not self.session.demo_bundle:
            return
        try:
            self._actor()
            if self._preview_pose is None:
                raise reg.RegistrationError("Chưa có tư thế đăng ký")
            self._show_result(self._evaluate(fixed_pose=self._preview_pose))
        except _QC_ERRORS as exc:
            self.session.registration_qc = None
            self._show_error(exc)


def attach_reg_panel(shell: Any, layout: Any) -> RegistrationPanel:
    """Gắn trong nhánh Bước 4 của ImplantVNShellView._build_step_page."""
    step.register_reg_step(shell.session)
    panel = RegistrationPanel(shell.session, shell._actor_id, shell.refresh)
    panel._history_provider = lambda: shell.session_adapter  # created after the step panels
    shell.session.registration_panel = panel
    layout.addWidget(panel.widget)
    return panel
