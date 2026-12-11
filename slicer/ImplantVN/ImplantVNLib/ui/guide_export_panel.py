"""Slicer Step 7 controls for drawing and exporting a research guide."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from ivn.decision.model import DecisionError, ImplantPlan
from ivn.guide import GuideError, SleeveSpec
from ivn.guide_body import SleeveSeatSpec, WindowSpec
from ivn.ios_crop import provenance_text
from ivn.guide_pipeline import GuidePipelineError, GuidePipelineSettings, SleeveInput
from ivn.guide_window import load_guide_preset, window_matrix

from ..logic.guide_export_step import (
    STATUS_TEXT,
    mesh_from_model_node,
    points_from_markups_node,
    register_guide_export_step,
)

EXPORT_BUTTON_TEXT = "Dựng & Xuất STL Máng (RESEARCH ONLY)"


class GuideExportPanel:
    def __init__(self, session: Any) -> None:
        import qt
        import slicer

        self.session = session
        self.step = register_guide_export_step(session)
        self.widget = qt.QGroupBox("Máng hướng dẫn")
        layout = qt.QVBoxLayout(self.widget)
        banner = qt.QLabel(STATUS_TEXT)
        banner.setWordWrap(True)
        layout.addWidget(banner)
        form = qt.QFormLayout()
        layout.addLayout(form)

        def picker(label: str, node_type: str) -> Any:
            combo = slicer.qMRMLNodeComboBox()
            combo.nodeTypes = [node_type]
            combo.noneEnabled = True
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
        layout.addWidget(self.export_button)
        self.status = qt.QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.status)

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
        pose = getattr(self.session.demo_bundle, "selected_implant", None)
        if pose is None:
            raise GuidePipelineError("Chọn trục implant thủ công hoặc dùng vị trí implant ở Bước 7")
        return EditPose.from_pose(pose).to_plan()

    def _on_export(self) -> None:
        import qt

        self._place.setPlaceModeEnabled(False)
        self.step.last_result = None
        self.status.setText("")
        self.export_button.setEnabled(False)
        try:
            bundle = self.session.demo_bundle
            if bundle is None:
                raise GuidePipelineError("Cần nạp ca để xác định hàm trên hay hàm dưới")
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
            folder = qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu bản xuất")
            if not folder:
                return
            output_dir = Path(folder) / f"guide-research-{uuid4().hex[:12]}"
            result = self.step.export(
                vertices, faces, footprint_points_lps=rim, sleeves=(SleeveInput(plan, sleeve, seat),),
                settings=settings, insertion_direction=direction, windows=windows, output_dir=output_dir,
            )
            seconds = result.metadata["timings_s"]["total"]
            lines = [STATUS_TEXT, f"Đã xuất trong {seconds:.2f} giây"]
            crop = (result.metadata.get("ios_close") or {}).get("crop")
            if crop:
                lines.append(provenance_text(crop))      # A11-13: nguồn gốc crop IOS (ESTIMATED, cần bác sĩ xác nhận)
            lines.append(str(result.stl_path))
            self.status.setText("\n".join(lines))
        except (DecisionError, GuideError, ValueError, OSError) as exc:
            self.status.setText(f"Xuất STL thất bại — {exc}")
        finally:
            self.export_button.setEnabled(True)


def attach_guide_export_panel(layout: Any, session: Any) -> GuideExportPanel:
    """Attach at Step 7 using `attach_guide_export_panel(layout, session)`."""
    panel = GuideExportPanel(session)
    layout.addWidget(panel.widget)
    return panel
