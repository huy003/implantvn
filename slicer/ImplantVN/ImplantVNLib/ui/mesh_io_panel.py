"""V2-46 (BSP-M8-01): Panel Qt nhập/xuất & bảng QC lưới đa định dạng STL / PLY / OBJ.

Hoạt động độc lập hoặc gắn gọn trong 3D Slicer 5.8+:
- Chọn tệp nhập/xuất ``.stl`` / ``.ply`` / ``.obj``.
- Hiển thị bảng QC đầy đủ (Euler, boundary edges, components, self-intersection, area, volume,
  mặt suy biến, cạnh non-manifold).
- Chặn fail-closed với lưới suy biến, tọa độ không hữu hạn, định dạng lạ hoặc đường dẫn sai.
- Giữ nhãn ``ESTIMATED / RESEARCH ONLY`` và KHÔNG thay đổi ``ReviewGraph``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

try:
    import qt  # type: ignore
except ImportError:
    qt = None  # type: ignore

try:
    import slicer  # type: ignore
except ImportError:
    slicer = None  # type: ignore


def _qt_available() -> bool:
    return (
        qt is not None
        and hasattr(qt, "QGroupBox")
        and hasattr(qt, "QApplication")
        and qt.QApplication.instance() is not None
    )


def _slicer_scene_available() -> bool:
    return slicer is not None and getattr(slicer, "mrmlScene", None) is not None

from ..logic.mesh_io_step import (
    LABEL_VI,
    RESEARCH_LABEL,
    SUPPORTED_FORMATS,
    MeshExportResult,
    MeshIOStep,
    MeshIOStepError,
    MeshQCResult,
    mesh_from_mrml_model_node,
    mesh_to_mrml_model_node,
)

IMPORT_FILTER = "Mesh Files (*.stl *.ply *.obj);;STL (*.stl);;PLY (*.ply);;OBJ (*.obj)"
EXPORT_FILTER = "STL (*.stl);;PLY (*.ply);;OBJ (*.obj)"
_BANNER_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_ERROR_STYLE = "background-color: #fee2e2; color: #991b1b; font-weight: bold; padding: 4px;"
_OK_STYLE = "background-color: #dcfce7; color: #166534; padding: 4px;"


class MeshIOPanel:
    """Panel Qt gọn cho nhập/xuất & kiểm chứng QC lưới STL / PLY / OBJ."""

    def __init__(
        self,
        session: Any = None,
        shell_refresh: Optional[Callable[[], None]] = None,
        parent: Any = None,
    ) -> None:
        self.session = session
        self._shell_refresh = shell_refresh
        self._parent = parent
        self.step = MeshIOStep()
        self.import_path_provider: Optional[Callable[[], Optional[str]]] = None
        self.export_path_provider: Optional[Callable[[], Optional[str]]] = None

        self.last_import: Optional[MeshQCResult] = None
        self.last_export: Optional[MeshExportResult] = None
        self.last_qc: Optional[MeshQCResult] = None
        self.last_error: Optional[str] = None
        self._imported_nodes: List[Any] = []
        self._qc_rows: List[Tuple[str, str]] = []
        self._strict_default: bool = True
        self._selfint_default: bool = True

        self.widget: Any = None
        self.banner_label: Any = None
        self.import_path_edit: Any = None
        self.import_browse_button: Any = None
        self.import_button: Any = None
        self.model_selector: Any = None
        self.bundle_mesh_combo: Any = None
        self.format_combo: Any = None
        self.export_path_edit: Any = None
        self.export_browse_button: Any = None
        self.export_button: Any = None
        self.inspect_button: Any = None
        self.strict_checkbox: Any = None
        self.selfint_checkbox: Any = None
        self.qc_table: Any = None
        self.status_label: Any = None

        if _qt_available():
            self._build()
            self.refresh()

    def _build(self) -> None:
        box = qt.QGroupBox("Nhập / Xuất & QC lưới đa định dạng (STL / PLY / OBJ)", self._parent)
        lay = qt.QVBoxLayout(box)

        self.banner_label = qt.QLabel(LABEL_VI)
        self.banner_label.setTextFormat(qt.Qt.PlainText)
        self.banner_label.setWordWrap(True)
        self.banner_label.setStyleSheet(_BANNER_STYLE)
        lay.addWidget(self.banner_label)

        opts = qt.QHBoxLayout()
        self.strict_checkbox = qt.QCheckBox("QC chặt (chặn mặt suy biến / non-manifold)")
        self.strict_checkbox.setChecked(True)
        self.selfint_checkbox = qt.QCheckBox("Kiểm tự giao")
        self.selfint_checkbox.setChecked(True)
        opts.addWidget(self.strict_checkbox)
        opts.addWidget(self.selfint_checkbox)
        lay.addLayout(opts)

        # Nhập tệp lưới
        imp_row = qt.QHBoxLayout()
        self.import_path_edit = qt.QLineEdit()
        self.import_path_edit.setPlaceholderText("Đường dẫn tệp nhập (.stl / .ply / .obj)")
        self.import_browse_button = qt.QPushButton("Chọn tệp…")
        self.import_browse_button.clicked.connect(lambda _c=False: self.on_browse_import())
        self.import_button = qt.QPushButton("Nhập lưới")
        self.import_button.clicked.connect(lambda _c=False: self.on_import_clicked())
        imp_row.addWidget(self.import_path_edit)
        imp_row.addWidget(self.import_browse_button)
        imp_row.addWidget(self.import_button)
        lay.addLayout(imp_row)

        # Chọn nguồn xuất (MRML node hoặc lưới bundle hiện tại)
        form = qt.QFormLayout()
        if _slicer_scene_available() and hasattr(slicer, "qMRMLNodeComboBox"):
            combo = slicer.qMRMLNodeComboBox()
            combo.nodeTypes = ["vtkMRMLModelNode"]
            combo.noneEnabled = True
            combo.selectNodeUponCreation = False
            combo.addEnabled = False
            combo.removeEnabled = False
            combo.setMRMLScene(slicer.mrmlScene)
            self.model_selector = combo
            form.addRow("Node MRML cần xuất/QC", combo)

        self.bundle_mesh_combo = qt.QComboBox()
        form.addRow("Hoặc lưới ca hiện tại", self.bundle_mesh_combo)

        self.format_combo = qt.QComboBox()
        for ext in SUPPORTED_FORMATS:
            self.format_combo.addItem(ext.upper().lstrip("."), ext)
        form.addRow("Định dạng xuất", self.format_combo)
        lay.addLayout(form)

        exp_row = qt.QHBoxLayout()
        self.export_path_edit = qt.QLineEdit()
        self.export_path_edit.setPlaceholderText("Đường dẫn tệp xuất (.stl / .ply / .obj)")
        self.export_browse_button = qt.QPushButton("Lưu tới…")
        self.export_browse_button.clicked.connect(lambda _c=False: self.on_browse_export())
        self.export_button = qt.QPushButton("Xuất & Kiểm Roundtrip")
        self.export_button.clicked.connect(lambda _c=False: self.on_export_clicked())
        exp_row.addWidget(self.export_path_edit)
        exp_row.addWidget(self.export_browse_button)
        exp_row.addWidget(self.export_button)
        lay.addLayout(exp_row)

        self.inspect_button = qt.QPushButton("Kiểm QC lưới đang chọn")
        self.inspect_button.clicked.connect(lambda _c=False: self.on_inspect_clicked())
        lay.addWidget(self.inspect_button)

        self.qc_table = qt.QTableWidget(0, 2)
        self.qc_table.setHorizontalHeaderLabels(["Chỉ số QC", "Giá trị"])
        self.qc_table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.qc_table.horizontalHeader().setStretchLastSection(True)
        self.qc_table.setMinimumHeight(210)
        lay.addWidget(self.qc_table)

        self.status_label = qt.QLabel(f"Sẵn sàng · {RESEARCH_LABEL}")
        self.status_label.setTextFormat(qt.Qt.PlainText)
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)

        self.widget = box

    # ------------------------------------------------------------------ helpers
    @property
    def strict_mode(self) -> bool:
        if self.strict_checkbox is not None:
            return bool(self.strict_checkbox.isChecked())
        return self._strict_default

    @strict_mode.setter
    def strict_mode(self, value: bool) -> None:
        self._strict_default = bool(value)
        if self.strict_checkbox is not None:
            self.strict_checkbox.setChecked(bool(value))

    @property
    def check_self_intersections(self) -> bool:
        if self.selfint_checkbox is not None:
            return bool(self.selfint_checkbox.isChecked())
        return self._selfint_default

    @check_self_intersections.setter
    def check_self_intersections(self, value: bool) -> None:
        self._selfint_default = bool(value)
        if self.selfint_checkbox is not None:
            self.selfint_checkbox.setChecked(bool(value))

    def qc_rows(self) -> List[Tuple[str, str]]:
        return list(self._qc_rows)

    def _set_status(self, message: str, *, is_error: bool = False) -> None:
        self.last_error = message if is_error else None
        if self.status_label is not None:
            self.status_label.setText(message)
            self.status_label.setStyleSheet(_ERROR_STYLE if is_error else _OK_STYLE)

    def _populate_qc_table(self, rows: List[Tuple[str, str]]) -> None:
        self._qc_rows = list(rows)
        if self.qc_table is None:
            return
        self.qc_table.setRowCount(len(rows))
        for row_idx, (key, val) in enumerate(rows):
            self.qc_table.setItem(row_idx, 0, qt.QTableWidgetItem(str(key)))
            self.qc_table.setItem(row_idx, 1, qt.QTableWidgetItem(str(val)))

    def _selected_bundle_mesh(self) -> Optional[Any]:
        bundle = getattr(self.session, "demo_bundle", None) if self.session is not None else None
        meshes = getattr(bundle, "meshes", None) or []
        if not meshes:
            return None
        if self.bundle_mesh_combo is not None:
            idx = int(self.bundle_mesh_combo.currentIndex)
            if 0 <= idx < len(meshes):
                return meshes[idx]
        return meshes[0]

    def _resolve_active_source(self) -> Tuple[Any, Any, str]:
        """Trả ``(vertices_lps, faces, source_name)`` từ MRML node, lưới ca hoặc lần nhập gần nhất."""
        if self.model_selector is not None:
            node = self.model_selector.currentNode()
            if node is not None:
                verts, faces = mesh_from_mrml_model_node(node)
                name = node.GetName() if hasattr(node, "GetName") and node.GetName() else "MRML_Model"
                return verts, faces, str(name)
        bundle_mesh = self._selected_bundle_mesh()
        if bundle_mesh is not None:
            return bundle_mesh.vertices_lps, bundle_mesh.faces, str(bundle_mesh.name)
        if self.last_import is not None:
            return self.last_import.vertices_lps, self.last_import.faces, self.last_import.source_name
        raise MeshIOStepError("Chưa chọn node MRML hoặc lưới hợp lệ để kiểm tra/xuất.")

    def _selected_format(self) -> str:
        if self.format_combo is not None:
            data = self.format_combo.currentData
            if isinstance(data, str) and data.lower() in SUPPORTED_FORMATS:
                return data.lower()
        return ".stl"

    # ------------------------------------------------------------------ slots
    def on_browse_import(self) -> Optional[str]:
        chosen: Optional[str] = None
        if self.import_path_provider is not None:
            chosen = self.import_path_provider()
        elif _qt_available():
            chosen = qt.QFileDialog.getOpenFileName(self.widget, "Chọn tệp lưới (STL / PLY / OBJ)", "", IMPORT_FILTER)
        if chosen and self.import_path_edit is not None:
            self.import_path_edit.setText(str(chosen))
        return chosen

    def on_browse_export(self) -> Optional[str]:
        chosen: Optional[str] = None
        if self.export_path_provider is not None:
            chosen = self.export_path_provider()
        elif _qt_available():
            chosen = qt.QFileDialog.getSaveFileName(self.widget, "Xuất tệp lưới (STL / PLY / OBJ)", "", EXPORT_FILTER)
        if chosen and self.export_path_edit is not None:
            self.export_path_edit.setText(str(chosen))
        return chosen

    def on_import_clicked(self, path: Optional[Any] = None) -> Optional[MeshQCResult]:
        """Nhập tệp STL/PLY/OBJ + QC fail-closed + nạp MRML float64 (không chạm ReviewGraph)."""
        raw_path = path
        if raw_path is None and self.import_path_edit is not None:
            raw_path = self.import_path_edit.text
        try:
            result = self.step.import_mesh(
                raw_path,
                strict=self.strict_mode,
                check_self_intersections=self.check_self_intersections,
            )
            node = None
            if _slicer_scene_available():
                node_title = f"{Path(result.source_name).stem}_IO_ESTIMATED"
                node = mesh_to_mrml_model_node(
                    result.vertices_lps,
                    result.faces,
                    name=node_title,
                    save_with_scene=False,
                )
                self._imported_nodes.append(node)
                if self.model_selector is not None:
                    self.model_selector.setCurrentNode(node)
        except MeshIOStepError as exc:
            self._set_status(f"CHẶN NHẬP (FAIL-CLOSED): {exc}", is_error=True)
            return None

        self.last_import = result
        self.last_qc = result
        rows = result.qc_table_rows()
        if result.warnings:
            rows.append(("Cảnh báo", " | ".join(result.warnings)))
        self._populate_qc_table(rows)
        q = result.qc
        self._set_status(
            f"Đã nhập {result.source_name} ({(result.format_ext or '').upper()}) · "
            f"V={q['n_vertices']}, F={q['n_faces']}, Euler={q['euler_characteristic']}, "
            f"bnd={q['n_boundary_edges']}, comp={q['n_components']}, "
            f"area={q['surface_area_mm2']:.2f} mm² · {RESEARCH_LABEL}",
            is_error=False,
        )
        if self._shell_refresh is not None:
            self._shell_refresh()
        return result

    def on_inspect_clicked(self) -> Optional[MeshQCResult]:
        """Chạy bảng QC trên node MRML hoặc lưới bước hiện tại."""
        try:
            verts, faces, name = self._resolve_active_source()
            result = self.step.inspect_mesh(
                verts,
                faces,
                source_name=name,
                strict=self.strict_mode,
                check_self_intersections=self.check_self_intersections,
            )
        except MeshIOStepError as exc:
            self._set_status(f"CHẶN QC (FAIL-CLOSED): {exc}", is_error=True)
            return None

        self.last_qc = result
        rows = result.qc_table_rows()
        if result.warnings:
            rows.append(("Cảnh báo", " | ".join(result.warnings)))
        self._populate_qc_table(rows)
        q = result.qc
        self._set_status(
            f"QC {result.source_name}: V={q['n_vertices']}, F={q['n_faces']}, "
            f"Euler={q['euler_characteristic']}, deg={q['degenerate_faces']}, "
            f"si={q['self_intersections']} · {RESEARCH_LABEL}",
            is_error=False,
        )
        return result

    def on_export_clicked(
        self,
        output_path: Optional[Any] = None,
        *,
        vertices_lps: Any = None,
        faces: Any = None,
        source_name: Optional[str] = None,
    ) -> Optional[MeshExportResult]:
        """Xuất node MRML/lưới hiện tại ra STL/PLY/OBJ + đọc lại xác nhận tương đương."""
        raw_out = output_path
        if raw_out is None and self.export_path_edit is not None:
            raw_out = self.export_path_edit.text

        try:
            if vertices_lps is not None and faces is not None:
                v_src, f_src, src_name = vertices_lps, faces, source_name or "mesh"
            else:
                v_src, f_src, src_name = self._resolve_active_source()
            export_res = self.step.export_mesh(
                v_src,
                f_src,
                raw_out,
                source_name=src_name,
                strict=self.strict_mode,
                verify_roundtrip=True,
                check_self_intersections=self.check_self_intersections,
            )
        except MeshIOStepError as exc:
            self._set_status(f"CHẶN XUẤT (FAIL-CLOSED): {exc}", is_error=True)
            return None

        self.last_export = export_res
        self.last_qc = export_res.reloaded
        eq = export_res.equivalence
        rows = export_res.reloaded.qc_table_rows()
        rows.append(
            (
                "Roundtrip xác minh",
                f"ĐẠT ({export_res.format_ext.upper()}) · max_diff={eq.max_vertex_diff_mm:.2e} mm · "
                f"Δarea={eq.area_abs_diff_mm2:.2e} mm²",
            )
        )
        if export_res.reloaded.warnings:
            rows.append(("Cảnh báo", " | ".join(export_res.reloaded.warnings)))
        self._populate_qc_table(rows)
        q = export_res.reloaded.qc
        self._set_status(
            f"Đã xuất & xác minh {export_res.output_path.name} ({export_res.format_ext.upper()}) · "
            f"V={q['n_vertices']}, F={q['n_faces']}, Euler={q['euler_characteristic']}, "
            f"area={q['surface_area_mm2']:.2f} mm² · {RESEARCH_LABEL}",
            is_error=False,
        )
        if self._shell_refresh is not None:
            self._shell_refresh()
        return export_res

    def refresh(self) -> None:
        """Đồng bộ danh sách lưới từ ca hiện tại (chỉ đọc, không chạm ReviewGraph)."""
        if self.bundle_mesh_combo is None:
            return
        prev_text = self.bundle_mesh_combo.currentText if self.bundle_mesh_combo.count else ""
        self.bundle_mesh_combo.clear()
        bundle = getattr(self.session, "demo_bundle", None) if self.session is not None else None
        meshes = getattr(bundle, "meshes", None) or []
        for mesh in meshes:
            self.bundle_mesh_combo.addItem(str(mesh.name))
        if prev_text:
            idx = self.bundle_mesh_combo.findText(prev_text)
            if idx >= 0:
                self.bundle_mesh_combo.setCurrentIndex(idx)

    def clear_imported_nodes(self) -> None:
        """Chỉ gỡ các node MRML tạm do chính panel này tạo."""
        if _slicer_scene_available():
            for node in list(self._imported_nodes):
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)
        self._imported_nodes.clear()

    def dispose(self) -> None:
        self.clear_imported_nodes()
        if self.model_selector is not None:
            if hasattr(self.model_selector, "setCurrentNode"):
                self.model_selector.setCurrentNode(None)
            if hasattr(self.model_selector, "setMRMLScene"):
                self.model_selector.setMRMLScene(None)
        if self.widget is not None:
            if hasattr(self.widget, "hide"):
                self.widget.hide()
            if hasattr(self.widget, "close"):
                self.widget.close()
            if hasattr(self.widget, "deleteLater"):
                self.widget.deleteLater()


__all__ = ["EXPORT_FILTER", "IMPORT_FILTER", "MeshIOPanel"]
