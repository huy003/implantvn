"""Slicer Step 7 controls for drawing and exporting a research guide."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np

from ivn.decision.model import DecisionError, ImplantPlan
from ivn.guide import GuideError, SleeveSpec
from ivn.guide_body import SleeveSeatSpec, WindowSpec
from ivn.ios_crop import provenance_text
from ivn.guide_pipeline import (GuidePipelineError, GuidePipelineSettings, POSE_LABEL, PREVIEW_SPACING_MM,
                                SleeveInput, default_arch_site_params, export_guide_preview, run_guide_from_pose)
from ivn.guide_window import PRESET_PATH, load_guide_preset, window_matrix

from ..logic.guide_export_step import (
    STATUS_TEXT,
    mesh_from_model_node,
    points_from_markups_node,
    registered_ios_key,
    register_guide_export_step,
)

EXPORT_BUTTON_TEXT = "Xuất máng (RESEARCH ONLY)"
PREVIEW_LABEL = f"XEM TRƯỚC NHÁP ({PREVIEW_SPACING_MM:g}mm) — KHÔNG DÙNG IN STL"
AUTO_NOTE = ("Không chọn đường viền/model: dùng vị trí implant bác sĩ đặt/kéo ở Bước 7 (ESTIMATED) + ghép IOS-CBCT tự động; "
             "footprint, sleeve, crop IOS lấy từ preset ivn_default (ESTIMATED, cần bác sĩ xác nhận). Không ngụ ý duyệt.")


class GuideExportPanel:
    def __init__(self, session: Any, ios_provider: Any = None, pose_provider: Any = None) -> None:
        import qt
        import slicer

        self.session = session
        self.ios_provider = ios_provider          # A11-20: () -> model IOS đã ghép (reg_panel._model)
        self.pose_provider = pose_provider        # A11-20: () -> EditPose hiện tại của editor Bước 7 (kể cả bản xem thử ESTIMATED)
        self.output_dir_provider = None           # A11-20: () -> thư mục (probe/test không mở hộp thoại)
        self._context = None
        self._preview_dir: Any = None
        self.last_preview: Any = None
        self.preview_node: Any = None
        self._preview_future: Any = None
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._preview_inputs: Any = None
        self.step = register_guide_export_step(session)
        self.widget = qt.QGroupBox("Máng hướng dẫn")
        layout = qt.QVBoxLayout(self.widget)
        banner = qt.QLabel(STATUS_TEXT)
        banner.setWordWrap(True)
        layout.addWidget(banner)
        note = qt.QLabel(AUTO_NOTE)
        note.setWordWrap(True)
        layout.addWidget(note)
        form = qt.QFormLayout()
        layout.addLayout(form)

        def picker(label: str, node_type: str) -> Any:
            combo = slicer.qMRMLNodeComboBox()
            combo.nodeTypes = [node_type]
            combo.noneEnabled = True
            combo.selectNodeUponCreation = False
            combo.addEnabled = False
            combo.removeEnabled = False
            combo.setMRMLScene(slicer.mrmlScene)
            form.addRow(label, combo)
            return combo

        self.ios = picker("Model IOS đã đăng ký", "vtkMRMLModelNode")
        self.rim = picker("Đường viền máng", "vtkMRMLMarkupsClosedCurveNode")
        place = slicer.qSlicerMarkupsPlaceWidget()
        place.setMRMLScene(slicer.mrmlScene)
        place.setButtonsVisible(False)
        place.setParent(self.widget)
        place.hide()
        self._place = place
        self.rim.connect("currentNodeChanged(vtkMRMLNode*)", place.setCurrentNode)
        draw = qt.QPushButton("Chấm đường viền trên IOS")
        draw.clicked.connect(self._draw_rim)
        form.addRow("", draw)
        self.implant_axis = picker("Trục implant thủ công (platform đến chóp)", "vtkMRMLMarkupsLineNode")
        self.direction = picker("Hướng lắp (đường từ miệng vào mô, tùy chọn)", "vtkMRMLMarkupsLineNode")
        self.window = picker("Cửa sổ (đường qua tâm, kích thước preset BSR)", "vtkMRMLMarkupsLineNode")

        self.fields = {}
        for key, label in (
            ("implant_diameter", "Đường kính implant khi dùng trục thủ công (mm)"),
            ("seat", "Đường kính hốc sleeve (mm)"),
            ("channel", "Đường kính kênh khoan (mm)"),
            ("outer", "Đường kính ngoài thân giữ sleeve (mm)"),
            ("height", "Chiều cao sleeve (mm)"),
            ("offset", "Offset từ platform đến đáy sleeve (mm)"),
            ("shoulder", "Khoảng cách từ đáy sleeve đến vai hốc (mm)"),
            ("undercut", "Tỷ lệ undercut tối đa (0–1)"),
            ("eps", "Epsilon tia (mm, quan sát BSR)"),
            ("spacing", "Bước lưới CAD (mm)"),
        ):
            field = qt.QLineEdit()
            form.addRow(label, field)
            self.fields[key] = (field, label)
        # Splint CUndercutsRemovedModel, R-H §1.4: avoid ray self-hits.
        self.fields["eps"][0].setText("0.001")
        self.opening_side = qt.QComboBox()
        self.opening_side.addItems(["Chọn phía mở hốc", "Về phía miệng (coronal)", "Về phía chóp (apical)"])
        form.addRow("Phía mở hốc", self.opening_side)

        self.export_button = qt.QPushButton(EXPORT_BUTTON_TEXT)
        self.export_button.clicked.connect(self._on_export)
        self.preview_button = qt.QPushButton("Xem trước nhanh (nháp)")
        self.preview_button.clicked.connect(self._on_preview)
        buttons = qt.QHBoxLayout()
        for button in (self.export_button, self.preview_button):
            button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            buttons.addWidget(button, 1)
        layout.addLayout(buttons)
        self._preview_timer = qt.QTimer(self.widget)
        self._preview_timer.setInterval(75)
        self._preview_timer.timeout.connect(self._finish_preview)
        self.status = qt.QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.status)
        for field, _ in self.fields.values():
            field.connect("textChanged(QString)", self._input_changed)
        self.opening_side.connect("currentIndexChanged(int)", self._input_changed)
        for picker_widget in (self.ios, self.rim, self.implant_axis, self.direction, self.window):
            picker_widget.connect("currentNodeChanged(vtkMRMLNode*)", self._input_changed)
        self.refresh()

    def _input_changed(self, *_args: Any) -> None:
        self.refresh()

    @property
    def last_result(self) -> Any:
        return self.step.last_result

    @last_result.setter
    def last_result(self, result: Any) -> None:
        self.step.last_result = result

    def _draw_rim(self) -> None:
        import slicer

        node = self.rim.currentNode()
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", "IVN_GuideFootprint")
            self.rim.setCurrentNode(node)
        self._place.setCurrentNode(node)
        self._place.setPlaceModePersistency(True)
        self._place.setPlaceModeEnabled(True)

    def _value(self, key: str) -> float:
        field, label = self.fields[key]
        try:
            return float(field.text.strip().replace(",", "."))
        except ValueError as exc:
            raise GuidePipelineError(f"Nhập {label}") from exc

    def _implant_plan(self) -> ImplantPlan:
        from ..logic.implant_edit import EditPose

        if self.implant_axis.currentNode() is not None:
            platform, apex = points_from_markups_node(self.implant_axis.currentNode(), minimum=2)
            axis = apex - platform
            return ImplantPlan(
                "custom", self._value("implant_diameter"), float(np.linalg.norm(axis)),
                tuple(platform), tuple(axis), "unspecified",
            )
        if self.session.plan_edit is not None:
            return self.session.plan_edit.current_pose.to_plan()
        edit_pose = self.pose_provider() if self.pose_provider is not None else None
        if edit_pose is not None:
            return edit_pose.to_plan()
        pose = getattr(self.session.demo_bundle, "selected_implant", None)
        if pose is None:
            raise GuidePipelineError("Chọn trục implant thủ công hoặc dùng vị trí implant ở Bước 7")
        return EditPose.from_pose(pose).to_plan()

    def _auto_mode(self) -> bool:
        """Không chọn model/đường viền/trục thủ công và phiên có pose implant bác sĩ (editor Bước 7 hoặc mốc L8) -> đường tự động (A11-20)."""
        if self.ios.currentNode() is not None or self.rim.currentNode() is not None or self.implant_axis.currentNode() is not None:
            return False
        if not self.session.is_real_case():
            return False
        if self.session.plan_edit is not None or getattr(self.session, "real_seed", None) is not None:
            return True
        return self.pose_provider is not None and self.pose_provider() is not None

    def _opt(self, key: str, default: float) -> float:
        field, _label = self.fields[key]
        text = field.text.strip()
        return default if not text else self._value(key)

    def _registered_mesh(self) -> tuple:
        model = self.ios_provider() if self.ios_provider is not None else None
        if model is None or model.GetParentTransformNode() is None:
            raise GuidePipelineError("Chưa có model IOS đã ghép CBCT (chạy ghép IOS ở Bước 4): máng cần IOS trong hệ CBCT")
        return mesh_from_model_node(model)

    @staticmethod
    def _run_from_pose(bundle: Any, plan: ImplantPlan, mesh: tuple, output_dir: Path, undercut: float,
                       eps: float, spacing: float, *, preset_path: Any = None, publish: bool = False) -> Any:
        # Worker nhận mảng LPS và dữ liệu ca thuần Python, không đọc/ghi node MRML.
        from ..logic import reg_step

        jaw = {"mandible": "lower", "maxilla": "upper"}.get(getattr(bundle, "pathway", None))
        if jaw is None:
            raise GuidePipelineError("UNKNOWN — Bác sĩ cần xác nhận hàm trên hoặc hàm dưới trước khi dựng máng")
        try:
            teeth, _normals, _info = reg_step.teeth_target_from_bundle(bundle, reg_step.load_registration_preset())
        except Exception as exc:  # noqa: BLE001 - fail closed: không có răng CBCT thì không dựng khung nhai
            raise GuidePipelineError(f"Không lấy được bề mặt răng CBCT — {exc}") from exc
        return run_guide_from_pose(
            *mesh, platform_lps=plan.platform_lps, axis_lps=plan.axis_lps, diameter_mm=plan.diameter_mm,
            length_mm=plan.length_mm, teeth_points_lps=teeth, jaw=jaw, output_dir=output_dir,
            max_undercut_fraction=undercut, insertion_eps_mm=eps, spacing_mm=spacing,
            site_params=default_arch_site_params(), guide_preset_path=preset_path, prepare_only=not publish,
        )

    def _run_preview(self, bundle: Any, plan: ImplantPlan, mesh: tuple, output_dir: Path,
                     undercut: float, eps: float) -> Any:
        started = perf_counter()
        if output_dir.exists() or output_dir.is_symlink():
            raise GuidePipelineError("Thư mục xem thử đã tồn tại")

        # Khe BSR 0,2 mm nhỏ hơn cận sai số của lưới 0,38 mm (~0,33 mm).
        # Dùng một voxel khe hở để dựng hình xem thử qua cùng cổng kiểm tra thân máng.
        preset = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
        preset["values"]["guide.offset_mm"].update(
            value=PREVIEW_SPACING_MM, source="ImplantVN preview only: one voxel, not a BSR offset",
        )
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ivn-preview-", dir=output_dir.parent) as folder:
            path = Path(folder) / "guide_preview_draft.json"
            path.write_text(json.dumps(preset, ensure_ascii=False), encoding="utf-8")
            result = self._run_from_pose(
                bundle, plan, mesh, Path(folder) / "build", undercut, eps, PREVIEW_SPACING_MM, preset_path=path)
            # Discard files from an eager adapter if it wrote directly to the requested
            # destination. Only the prepared geometry is used for the atomic publication.
            if (getattr(result, "stl_path", None) == output_dir / "guide.stl"
                    and result.metadata_path == output_dir / "metadata.json" and not output_dir.is_symlink()):
                for artifact in (result.stl_path, result.metadata_path):
                    artifact.rename(Path(folder) / artifact.name)
                output_dir.rmdir()
            return export_guide_preview(output_dir, result, label=PREVIEW_LABEL,
                                        offset_source=preset["values"]["guide.offset_mm"]["source"], started=started)

    def _export_from_pose(self, bundle: Any) -> None:
        """Máng từ pose implant bác sĩ kéo + ghép IOS-CBCT tự động (A11-20, K28)."""
        import qt

        inputs = self._export_key()
        if self.output_dir_provider is not None:
            folder = self.output_dir_provider()
        else:
            folder = qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu bản xuất")
        if not folder or inputs != self._export_key():
            return
        output_dir = Path(folder) / f"guide-research-{uuid4().hex[:12]}"
        self.status.setText("Đang dựng máng từ vị trí implant (ESTIMATED)…")
        plan, mesh = self._implant_plan(), self._registered_mesh()
        result = self._run_from_pose(bundle, plan, mesh, output_dir, self._opt("undercut", 0.5),
                                     self._opt("eps", 0.05), self._opt("spacing", 0.23), publish=True)
        self.last_result = result
        md = result.metadata
        crop = (md.get("ios_close") or {}).get("crop")
        tm = md["timings_s"]
        lines = [STATUS_TEXT, POSE_LABEL,
                 "Đã xuất trong %.1f giây (chuẩn bị %.1f, kiểm hướng lắp %.1f, dựng thân %.1f)" % (
                     tm["total"], tm.get("research_prepare", 0.0), tm.get("insertion", 0.0), tm.get("build", 0.0)),
                 "Độ dày tối thiểu đo %.2f mm (yêu cầu %.1f mm)" % (md.get("min_thickness_mm", float("nan")),
                                                                    md["guide_parameters"]["thickness_mm"])]
        if crop:
            lines.append(provenance_text(crop))
        lines.extend(self._clearance_lines(md))
        lines.append(str(result.stl_path))
        self.status.setText("\n".join(lines))

    @staticmethod
    def _clearance_lines(metadata: dict) -> list:
        return [f"Ống dẫn {i} — cận dưới khoảng hở với mô hình {check['lower_bound_mm']:.4g} mm (ESTIMATED)"
                for i, check in enumerate(metadata.get("sleeve_model", ()), 1)
                if check["status"] == "CLEAR" and check["lower_bound_mm"] is not None]

    def _export_key(self) -> tuple:
        model = self.ios_provider() if self.ios_provider is not None else None
        manual = []
        for name in ("ios", "rim", "implant_axis", "direction", "window"):
            picker = getattr(self, name, None)
            node = picker.currentNode() if picker is not None else None
            if node is not None:
                mesh = node.GetPolyData() if name == "ios" else None
                manual.append((name, node.GetID(), node.GetMTime(), registered_ios_key(node),
                               mesh.GetMTime() if mesh is not None else None))
        return (id(self.session.demo_bundle), self.session.demo_mode, self.session.current_real_pose(),
                registered_ios_key(model), getattr(self.session.demo_bundle, "pathway", None),
                tuple(manual), tuple(field.text for field, _ in getattr(self, "fields", {}).values()),
                getattr(getattr(self, "opening_side", None), "currentIndex", None))

    def _preview_key(self) -> Any:
        if not self.session.demo_mode or not self.session.is_real_case():
            return None
        key = self._export_key()
        return key if key[2] is not None and key[3] is not None else None

    def refresh(self) -> None:
        demo = self.session.demo_mode and self.session.is_real_case() and self.session.layers.mode == "clinician"
        context = self._export_key()
        if getattr(self, "_context", None) != context:
            self._context = context
            self.step.reset()
            self.status.setText("")
        if self._preview_inputs is not None and (not demo or self._preview_inputs != context):
            self._clear_preview()
            self.status.setText("")
        self.preview_button.setVisible(demo)
        self.preview_button.setEnabled(demo and self._preview_future is None)

    def dispose(self) -> None:
        self._reset()
        self._executor.shutdown(wait=False)

    def _reset(self) -> None:
        self._clear_preview()
        self.step.reset()
        self.status.setText("")

    def _clear_preview(self) -> None:
        self._preview_timer.stop()
        self._preview_inputs = None
        future, self._preview_future = self._preview_future, None
        folder, self._preview_dir = getattr(self, "_preview_dir", None), None
        if future is not None:
            future.cancel()
            if folder is not None:
                # Running CAD cannot be interrupted. Only the worker's private files
                # survive until completion, and the callback never touches Qt/MRML.
                future.add_done_callback(lambda _done: folder.cleanup())
        elif folder is not None:
            folder.cleanup()
        if self.preview_node is not None and self.preview_node.GetScene() is not None:
            self.preview_node.GetScene().RemoveNode(self.preview_node)
        self.preview_node = self.last_preview = None

    def _on_preview(self) -> None:
        if self.session.layers.mode != "clinician" or self._preview_future is not None:
            return
        try:
            key = self._preview_key()
            if key is None:
                raise GuidePipelineError("Ghép IOS–CBCT ở Bước 4 và đặt implant ở Bước 7 trước khi xem máng")
            plan, mesh = self.session.current_real_pose().to_plan(), self._registered_mesh()
            # Tách mảng khỏi vòng đời model MRML trước khi đưa vào worker.
            mesh = tuple(a.copy() for a in mesh)
            self._clear_preview()
            self._preview_dir = TemporaryDirectory(prefix="guide-preview-draft-")
            output_dir = Path(self._preview_dir.name) / "preview"
            args = (self.session.demo_bundle, plan, mesh, output_dir, self._opt("undercut", 0.5),
                    self._opt("eps", 0.05))
            self._preview_inputs = key
            self._preview_future = self._executor.submit(self._run_preview, *args)
            self.status.setText(f"{PREVIEW_LABEL}\nĐang dựng máng…")
            self._preview_timer.start()
            self.refresh()
        except (DecisionError, GuideError, ValueError, OSError, RuntimeError) as exc:
            self._clear_preview()
            self.status.setText(f"{PREVIEW_LABEL}\nKhông dựng được máng: {exc}")

    def _finish_preview(self) -> None:
        if self._preview_future is None or not self._preview_future.done():
            return
        from ..logic.prosthetic_step import publish_mesh

        future, self._preview_future = self._preview_future, None
        self._preview_timer.stop()
        try:
            if self._preview_inputs != self._preview_key() or self.session.layers.mode != "clinician":
                self._clear_preview()
                self.status.setText("")
                return
            result = future.result()
            body = result.guide.body
            node = publish_mesh(body.vertices, body.faces, name=PREVIEW_LABEL, color_rgb=(1.0, 0.65, 0.15), opacity=0.7)
            self.preview_node = node
            node.SetAttribute("ImplantVN.Provenance", PREVIEW_LABEL)
            node.SetSaveWithScene(False)
            self.last_preview = result
            self.status.setText(f"{PREVIEW_LABEL}\nĐã hiển thị máng xem thử trong cảnh 3D.")
        except Exception as exc:  # noqa: BLE001 - báo lỗi worker trên UI, không chuyển sang kết quả xuất
            self._clear_preview()
            self.status.setText(f"{PREVIEW_LABEL}\nKhông dựng được máng: {exc}")
        finally:
            self.refresh()

    def _on_export(self) -> None:
        import qt

        self._place.setPlaceModeEnabled(False)
        self._reset()
        self.refresh()
        self.export_button.setEnabled(False)
        try:
            bundle = self.session.demo_bundle
            if bundle is None:
                raise GuidePipelineError("Cần nạp ca để xác định hàm trên hay hàm dưới")
            if self._auto_mode():
                self._export_from_pose(bundle)
                return
            opening = {1: "coronal", 2: "apical"}.get(self.opening_side.currentIndex)
            if opening is None:
                raise GuidePipelineError("Cần chọn phía mở hốc sleeve")
            plan = self._implant_plan()
            channel = self._value("channel")
            sleeve = SleeveSpec(channel, self._value("outer"), self._value("height"), self._value("offset"))
            seat = SleeveSeatSpec(self._value("seat"), channel, opening, self._value("shoulder"))
            # Unit-axis tolerance and grid error bound are CAD numeric settings.
            settings = GuidePipelineSettings(
                jaw=bundle.pathway, max_undercut_fraction=self._value("undercut"),
                insertion_eps_mm=self._value("eps"), spacing_mm=self._value("spacing"),
                axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
            )
            direction = plan.axis_lps
            if self.direction.currentNode() is not None:
                a, b = points_from_markups_node(self.direction.currentNode(), minimum=2)
                direction = b - a
            windows = ()
            if self.window.currentNode() is not None:
                a, b = points_from_markups_node(self.window.currentNode(), minimum=2)
                matrix = window_matrix((a + b) / 2.0, b - a, direction)
                windows = (WindowSpec(matrix, load_guide_preset().window_default_size()),)
            vertices, faces = mesh_from_model_node(self.ios.currentNode())
            rim = points_from_markups_node(self.rim.currentNode())
            inputs = self._export_key()
            folder = qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu bản xuất")
            if not folder or inputs != self._export_key():
                return
            output_dir = Path(folder) / f"guide-research-{uuid4().hex[:12]}"
            result = self.step.export(
                vertices, faces, footprint_points_lps=rim, sleeves=(SleeveInput(plan, sleeve, seat),),
                settings=settings, insertion_direction=direction, windows=windows, output_dir=output_dir,
            )
            seconds = result.metadata["timings_s"]["total"]
            lines = [STATUS_TEXT, f"Đã xuất trong {seconds:.2f} giây"]
            lines.extend(self._clearance_lines(result.metadata))
            crop = (result.metadata.get("ios_close") or {}).get("crop")
            if crop:
                lines.append(provenance_text(crop))      # A11-13: nguồn gốc crop IOS (ESTIMATED, cần bác sĩ xác nhận)
            lines.append(str(result.stl_path))
            self.status.setText("\n".join(lines))
        except (DecisionError, GuideError, ValueError, OSError) as exc:        # GuidePipelineError là GuideError
            self.status.setText(f"Xuất STL thất bại — {exc}")
        finally:
            self.export_button.setEnabled(True)


def attach_guide_export_panel(layout: Any, session: Any, ios_provider: Any = None, pose_provider: Any = None) -> GuideExportPanel:
    """Attach at Step 7 using `attach_guide_export_panel(layout, session)`."""
    panel = GuideExportPanel(session, ios_provider, pose_provider)
    layout.addWidget(panel.widget)
    return panel
