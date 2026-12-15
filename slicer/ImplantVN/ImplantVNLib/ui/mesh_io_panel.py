"""V2-46 (BSP-M8-01): Panel Qt nhập/xuất & bảng QC lưới đa định dạng STL / PLY / OBJ.

Hoạt động gắn gọn trong ngăn tùy chọn gập sẵn của shell 3D Slicer 5.8+ hoặc độc lập:
- Chọn tệp nhập/xuất ``.stl`` / ``.ply`` / ``.obj``.
- Hiển thị bảng QC đầy đủ (Euler, boundary edges, components, non-manifold edges & vertices/pinch,
  orientation, units, self-intersection, area, volume, kết luận CAD tách biệt).
- Chặn fail-closed với lưới suy biến, non-manifold, vỏ kín đảo hướng, cặp tự giao mới ở STL,
  STL chặt khi tắt SI, tọa độ không hữu hạn, định dạng lạ, symlink hoặc đường dẫn sai.
- Gắn chặt nguồn với ca hiện tại: nhập lỗi, đóng ca, đổi ca chưa refresh hoặc panel đã dispose
  đều xóa sạch trạng thái/bảng/node tạm/đường dẫn xuất và khóa nút xuất, KHÔNG tự rơi sang
  lưới khác trong bundle.
- Dùng tên sinh nội bộ, ẩn đường dẫn và tên tệp tùy ý khỏi thông báo sao chép được.
- Giữ nhãn ``ESTIMATED / RESEARCH ONLY`` và KHÔNG thay đổi ``ReviewGraph``.
"""
from __future__ import annotations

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


from ..logic.mesh_io_step import (  # noqa: E402
    LABEL_VI,
    RESEARCH_LABEL,
    SUPPORTED_FORMATS,
    MeshExportResult,
    MeshIOStep,
    MeshIOStepError,
    MeshQCResult,
    mesh_from_mrml_model_node,
    mesh_to_mrml_model_node,
    sanitize_error_text,
)

IMPORT_FILTER = "Mesh Files (*.stl *.ply *.obj);;STL (*.stl);;PLY (*.ply);;OBJ (*.obj)"
EXPORT_FILTER = "STL (*.stl);;PLY (*.ply);;OBJ (*.obj)"
_BANNER_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_ERROR_STYLE = "background-color: #fee2e2; color: #991b1b; font-weight: bold; padding: 4px;"
_OK_STYLE = "background-color: #dcfce7; color: #166534; padding: 4px;"


def _session_case_token(session: Any) -> Optional[Tuple[Any, ...]]:
    """Định danh duy nhất của phiên ca hiện tại (đổi ngay khi đóng ca hoặc mở ca mới)."""
    if session is None:
        return None
    gate = getattr(session, "gate", None)
    bundle = getattr(session, "demo_bundle", None)
    return (
        id(gate),
        id(bundle) if bundle is not None else None,
        getattr(bundle, "case_key", None) if bundle is not None else None,
        getattr(bundle, "case_id", None) if bundle is not None else getattr(session, "case_id", ""),
    )


class MeshIOPanel:
    """Panel Qt gọn cho nhập/xuất & kiểm chứng QC lưới STL / PLY / OBJ."""

    @staticmethod
    def available(session: Any) -> bool:
        """Chỉ mở trong shell khi có ca đang mở ở chế độ bác sĩ và hồ sơ không bị khóa."""
        if session is None:
            return False
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        return (
            getattr(session, "demo_bundle", None) is not None
            and getattr(layers, "mode", "clinician") == "clinician"
            and not bool(getattr(gate, "is_intake_blocked", False))
        )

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

        self._bound_case: Optional[Tuple[Any, ...]] = _session_case_token(session)
        self._source_case_token: Optional[Tuple[Any, ...]] = None
        self._source_invalidated: bool = False
        self._prefer_last_import: bool = False
        self._disposed: bool = False
        init_meshes = getattr(getattr(session, "demo_bundle", None), "meshes", None) or []
        self._selected_bundle_index: Optional[int] = 0 if init_meshes else None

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

    def active(self) -> bool:
        """True nếu panel vẫn gắn đúng với ca ban đầu và chưa bị đóng/hủy."""
        if self._disposed:
            return False
        if self.session is None:
            return True
        return self.available(self.session) and _session_case_token(self.session) == self._bound_case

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

        form = qt.QFormLayout()
        if _slicer_scene_available() and hasattr(slicer, "qMRMLNodeComboBox"):
            combo = slicer.qMRMLNodeComboBox()
            combo.nodeTypes = ["vtkMRMLModelNode"]
            combo.noneEnabled = True
            combo.selectNodeUponCreation = False
            combo.addEnabled = False
            combo.removeEnabled = False
            combo.setMRMLScene(slicer.mrmlScene)
            combo.connect("currentNodeChanged(vtkMRMLNode*)", self._on_mrml_selection_changed)
            self.model_selector = combo
            form.addRow("Node MRML cần xuất/QC", combo)

        self.bundle_mesh_combo = qt.QComboBox()
        self.bundle_mesh_combo.currentIndexChanged.connect(self._on_bundle_selection_changed)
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

    def _on_mrml_selection_changed(self, node: Any = None) -> None:
        if self._disposed:
            return
        if node is not None:
            self._source_invalidated = False
            self._prefer_last_import = False
        self._sync_controls()

    def _on_bundle_selection_changed(self, index: int = -1) -> None:
        if self._disposed:
            return
        meshes = self._bundle_meshes()
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(meshes):
            self._selected_bundle_index = int(index)
            self._source_invalidated = False
            self._prefer_last_import = False
        else:
            self._selected_bundle_index = None
        self._sync_controls()

    def _bundle_meshes(self) -> List[Any]:
        bundle = getattr(self.session, "demo_bundle", None) if self.session is not None else None
        return list(getattr(bundle, "meshes", None) or [])

    def select_bundle_mesh(self, index: int) -> bool:
        """Chọn tường minh lưới bundle của ca hiện tại; từ chối chỉ số ngoài biên (không rơi về 0)."""
        if self._disposed:
            return False
        if not self._sync_case_binding(allow_rebind=False):
            return False
        meshes = self._bundle_meshes()
        valid = isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(meshes)
        if not valid:
            self._selected_bundle_index = None
            self._source_invalidated = True
            self._prefer_last_import = False
            if self.bundle_mesh_combo is not None:
                if hasattr(self.bundle_mesh_combo, "blockSignals"):
                    self.bundle_mesh_combo.blockSignals(True)
                if hasattr(self.bundle_mesh_combo, "setCurrentIndex"):
                    self.bundle_mesh_combo.setCurrentIndex(-1)
                elif hasattr(self.bundle_mesh_combo, "currentIndex"):
                    try:
                        self.bundle_mesh_combo.currentIndex = -1
                    except AttributeError:
                        pass
                if hasattr(self.bundle_mesh_combo, "blockSignals"):
                    self.bundle_mesh_combo.blockSignals(False)
            self._set_status("CHẶN CHỌN NGUỒN (FAIL-CLOSED): Chỉ số lưới bundle không hợp lệ.", is_error=True)
            self._sync_controls()
            return False

        self._selected_bundle_index = int(index)
        if self.bundle_mesh_combo is not None:
            if hasattr(self.bundle_mesh_combo, "blockSignals"):
                self.bundle_mesh_combo.blockSignals(True)
            if hasattr(self.bundle_mesh_combo, "setCurrentIndex"):
                self.bundle_mesh_combo.setCurrentIndex(int(index))
            elif hasattr(self.bundle_mesh_combo, "currentIndex"):
                self.bundle_mesh_combo.currentIndex = int(index)
            if hasattr(self.bundle_mesh_combo, "blockSignals"):
                self.bundle_mesh_combo.blockSignals(False)
        self._source_invalidated = False
        self._prefer_last_import = False
        self._sync_controls()
        return True

    def _set_status(self, message: str, *, is_error: bool = False) -> None:
        safe = sanitize_error_text(message) if is_error else str(message)
        self.last_error = safe if is_error else None
        if self.status_label is not None:
            self.status_label.setText(safe)
            self.status_label.setStyleSheet(_ERROR_STYLE if is_error else _OK_STYLE)

    def _populate_qc_table(self, rows: List[Tuple[str, str]]) -> None:
        self._qc_rows = list(rows)
        if self.qc_table is None:
            return
        self.qc_table.setRowCount(len(rows))
        for row_idx, (key, val) in enumerate(rows):
            self.qc_table.setItem(row_idx, 0, qt.QTableWidgetItem(str(key)))
            self.qc_table.setItem(row_idx, 1, qt.QTableWidgetItem(str(val)))

    def _clear_after_failed_import(self) -> None:
        """Cô lập hoàn toàn nguồn sau lần nhập lỗi: xóa cache/node tạm/đường dẫn xuất & khóa xuất."""
        self.clear_imported_nodes()
        self.last_import = None
        self.last_export = None
        self.last_qc = None
        self._source_case_token = None
        self._source_invalidated = True
        self._prefer_last_import = False
        self._selected_bundle_index = None
        self.step.clear()
        self._populate_qc_table([])
        if self.model_selector is not None and hasattr(self.model_selector, "setCurrentNode"):
            self.model_selector.blockSignals(True)
            self.model_selector.setCurrentNode(None)
            self.model_selector.blockSignals(False)
        if self.bundle_mesh_combo is not None:
            if hasattr(self.bundle_mesh_combo, "blockSignals"):
                self.bundle_mesh_combo.blockSignals(True)
            if hasattr(self.bundle_mesh_combo, "setCurrentIndex"):
                self.bundle_mesh_combo.setCurrentIndex(-1)
            elif hasattr(self.bundle_mesh_combo, "currentIndex"):
                try:
                    self.bundle_mesh_combo.currentIndex = -1
                except AttributeError:
                    pass
            if hasattr(self.bundle_mesh_combo, "blockSignals"):
                self.bundle_mesh_combo.blockSignals(False)
        if self.import_path_edit is not None:
            self.import_path_edit.clear()
        if self.export_path_edit is not None:
            self.export_path_edit.clear()

    def _clear_stale_qc_on_error(self, *, clear_export_path: bool = False) -> None:
        """Xóa QC/CAD cũ khi backend kiểm tra hoặc xuất thất bại (không giữ kết luận ĐẠT cũ)."""
        self.last_qc = None
        self.last_export = None
        self.step.last_export = None
        self.step.last_qc = None
        self._populate_qc_table([])
        if clear_export_path and self.export_path_edit is not None:
            self.export_path_edit.clear()

    def reset_for_case_change(self) -> None:
        """Xóa toàn bộ lựa chọn, cache, bảng QC, đường dẫn và node nhập tạm khi đóng/đổi ca."""
        self.clear_imported_nodes()
        self.last_import = None
        self.last_export = None
        self.last_qc = None
        self.last_error = None
        self._source_case_token = None
        self._source_invalidated = False
        self._prefer_last_import = False
        self._selected_bundle_index = None
        self.step.clear()
        self._populate_qc_table([])
        if self.model_selector is not None and hasattr(self.model_selector, "setCurrentNode"):
            self.model_selector.blockSignals(True)
            self.model_selector.setCurrentNode(None)
            self.model_selector.blockSignals(False)
        if self.bundle_mesh_combo is not None:
            self.bundle_mesh_combo.blockSignals(True)
            self.bundle_mesh_combo.clear()
            self.bundle_mesh_combo.blockSignals(False)
        if self.import_path_edit is not None:
            self.import_path_edit.clear()
        if self.export_path_edit is not None:
            self.export_path_edit.clear()
        if self.status_label is not None:
            self.status_label.setText(f"Đã đặt lại theo ca hiện tại · {RESEARCH_LABEL}")
            self.status_label.setStyleSheet("")
        self._sync_controls()

    def _sync_case_binding(self, *, allow_rebind: bool = False) -> bool:
        """Kiểm tra gắn kết phiên ca. Trả False nếu ca đã đóng hoặc đổi ca mà chưa refresh."""
        if self.session is None:
            return True
        current_token = _session_case_token(self.session)
        has_case = getattr(self.session, "demo_bundle", None) is not None
        if not has_case:
            if current_token != self._bound_case or self.last_import is not None or self.last_qc is not None or self._qc_rows:
                if allow_rebind:
                    self._bound_case = current_token
                self.reset_for_case_change()
            self._source_invalidated = True
            self._sync_controls()
            return False
        if current_token != self._bound_case:
            self.reset_for_case_change()
            if not allow_rebind:
                # Đổi bundle trực tiếp trước khi refresh: KHÔNG tự gắn lại sang ca mới!
                self._source_invalidated = True
                self._sync_controls()
                return False
            self._bound_case = current_token
            return True
        return True

    def _has_valid_source(self) -> bool:
        if self._disposed or self._source_invalidated:
            return False
        if self.session is not None and getattr(self.session, "demo_bundle", None) is None:
            return False
        if self.model_selector is not None and self.model_selector.currentNode() is not None:
            return True
        if self._selected_bundle_mesh() is not None:
            return True
        if self.last_import is not None and (
            self.session is None or self._source_case_token == _session_case_token(self.session)
        ):
            return True
        return False

    def _sync_controls(self) -> None:
        has_src = self._has_valid_source()
        if self.export_button is not None:
            self.export_button.setEnabled(has_src)
        if self.inspect_button is not None:
            self.inspect_button.setEnabled(has_src)
        if self.import_button is not None:
            can_import = (not self._disposed) and (
                self.session is None or getattr(self.session, "demo_bundle", None) is not None
            )
            self.import_button.setEnabled(can_import)

    def _selected_bundle_mesh(self) -> Optional[Any]:
        meshes = self._bundle_meshes()
        if not meshes:
            return None
        if self.bundle_mesh_combo is not None:
            idx = int(self.bundle_mesh_combo.currentIndex)
            if 0 <= idx < len(meshes):
                return meshes[idx]
            return None
        idx_opt = self._selected_bundle_index
        if idx_opt is not None and 0 <= idx_opt < len(meshes):
            return meshes[idx_opt]
        return None

    def _resolve_active_source(self) -> Tuple[Any, Any, str]:
        """Trả ``(vertices_lps, faces, internal_source_name)`` gắn đúng ca hiện tại; fail-closed nếu vô hiệu."""
        if self._disposed:
            raise MeshIOStepError("Panel đã bị hủy (disposed) — từ chối thao tác.")
        if not self._sync_case_binding(allow_rebind=False):
            raise MeshIOStepError("Ca đã đóng hoặc đổi ca chưa làm mới — nguồn lưới trước đó đã bị xóa.")
        if self._source_invalidated:
            raise MeshIOStepError("Nguồn lưới đã bị vô hiệu sau lần nhập lỗi — cần chọn lại nguồn trước khi xuất.")
        if self.model_selector is not None:
            node = self.model_selector.currentNode()
            if node is not None:
                verts, faces = mesh_from_mrml_model_node(node)
                return verts, faces, "MRML_Model"
        elif self._prefer_last_import and self.last_import is not None:
            if self.session is None or self._source_case_token == _session_case_token(self.session):
                return self.last_import.vertices_lps, self.last_import.faces, self.last_import.source_name
        bundle_mesh = self._selected_bundle_mesh()
        if bundle_mesh is not None:
            return bundle_mesh.vertices_lps, bundle_mesh.faces, "Bundle_Mesh"
        if self.last_import is not None:
            if self.session is None or self._source_case_token == _session_case_token(self.session):
                return self.last_import.vertices_lps, self.last_import.faces, self.last_import.source_name
        raise MeshIOStepError("Chưa chọn node MRML hoặc lưới hợp lệ của ca hiện tại để kiểm tra/xuất.")

    # ------------------------------------------------------------------ slots
    def on_browse_import(self) -> Optional[str]:
        if self._disposed:
            return None
        chosen: Optional[str] = None
        if self.import_path_provider is not None:
            chosen = self.import_path_provider()
        elif _qt_available():
            chosen = qt.QFileDialog.getOpenFileName(self.widget, "Chọn tệp lưới (STL / PLY / OBJ)", "", IMPORT_FILTER)
        if chosen and self.import_path_edit is not None:
            self.import_path_edit.setText(str(chosen))
        return chosen

    def on_browse_export(self) -> Optional[str]:
        if self._disposed:
            return None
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
        if self._disposed:
            self._set_status("CHẶN NHẬP (FAIL-CLOSED): Panel đã bị hủy (disposed).", is_error=True)
            return None
        if not self._sync_case_binding(allow_rebind=False):
            self._clear_after_failed_import()
            self._set_status("CHẶN NHẬP (FAIL-CLOSED): Ca đã đóng hoặc đổi ca chưa làm mới.", is_error=True)
            self._sync_controls()
            return None

        raw_path = path
        if raw_path is None and self.import_path_edit is not None:
            raw_path = self.import_path_edit.text
        try:
            result = self.step.import_mesh(
                raw_path,
                strict=self.strict_mode,
                check_self_intersections=self.check_self_intersections,
            )
            if _slicer_scene_available():
                node_title = f"ImplantVN_{result.source_name}_ESTIMATED"
                node = mesh_to_mrml_model_node(
                    result.vertices_lps,
                    result.faces,
                    name=node_title,
                    save_with_scene=False,
                )
                self._imported_nodes.append(node)
                if self.model_selector is not None:
                    self.model_selector.blockSignals(True)
                    self.model_selector.setCurrentNode(node)
                    self.model_selector.blockSignals(False)
        except Exception as exc:
            self._clear_after_failed_import()
            self._set_status(f"CHẶN NHẬP (FAIL-CLOSED): {exc}", is_error=True)
            self._sync_controls()
            return None

        self.last_import = result
        self.last_qc = result
        self._source_case_token = _session_case_token(self.session)
        self._source_invalidated = False
        self._prefer_last_import = self.model_selector is None
        rows = result.qc_table_rows()
        if result.warnings:
            rows.append(("Cảnh báo", " | ".join(result.warnings)))
        self._populate_qc_table(rows)
        q = result.qc
        self._set_status(
            f"Đã nhập {result.source_name} ({(result.format_ext or '').upper()}) · "
            f"V={q['n_vertices']}, F={q['n_faces']}, Euler={q['euler_characteristic']}, "
            f"bnd={q['n_boundary_edges']}, comp={q['n_components']}, nmV={q['non_manifold_vertices']}, "
            f"area={q['surface_area_mm2']:.2f} mm² · CAD={'ĐẠT' if q['strict_cad_ok'] else 'CHƯA ĐẠT'} · "
            f"{RESEARCH_LABEL}",
            is_error=False,
        )
        self._sync_controls()
        if self._shell_refresh is not None:
            self._shell_refresh()
        return result

    def on_inspect_clicked(self) -> Optional[MeshQCResult]:
        """Chạy bảng QC trên node MRML hoặc lưới bước hiện tại."""
        if self._disposed:
            self._set_status("CHẶN QC (FAIL-CLOSED): Panel đã bị hủy (disposed).", is_error=True)
            return None
        try:
            verts, faces, name = self._resolve_active_source()
            result = self.step.inspect_mesh(
                verts,
                faces,
                source_name=name,
                strict=self.strict_mode,
                check_self_intersections=self.check_self_intersections,
            )
        except Exception as exc:
            self._clear_stale_qc_on_error()
            self._set_status(f"CHẶN QC (FAIL-CLOSED): {exc}", is_error=True)
            self._sync_controls()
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
            f"nmV={q['non_manifold_vertices']}, si={q['self_intersections']} · "
            f"CAD={'ĐẠT' if q['strict_cad_ok'] else 'CHƯA ĐẠT'} · {RESEARCH_LABEL}",
            is_error=False,
        )
        self._sync_controls()
        return result

    def on_export_clicked(
        self,
        output_path: Optional[Any] = None,
        *,
        vertices_lps: Any = None,
        faces: Any = None,
        source_name: Optional[str] = None,
    ) -> Optional[MeshExportResult]:
        """Xuất nguyên tử node MRML/lưới ca hiện tại ra STL/PLY/OBJ + đọc lại xác nhận tương đương."""
        if self._disposed:
            self._set_status("CHẶN XUẤT (FAIL-CLOSED): Panel đã bị hủy (disposed).", is_error=True)
            return None

        raw_out = output_path
        if raw_out is None and self.export_path_edit is not None:
            raw_out = self.export_path_edit.text

        try:
            if vertices_lps is not None and faces is not None:
                if self.session is not None and not self._sync_case_binding(allow_rebind=False):
                    raise MeshIOStepError("Ca đã đóng hoặc đổi ca chưa làm mới — không thể xuất lưới.")
                v_src, f_src, src_name = vertices_lps, faces, source_name or "Mesh_Internal"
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
        except Exception as exc:
            self._clear_stale_qc_on_error(clear_export_path=True)
            self._set_status(f"CHẶN XUẤT (FAIL-CLOSED): {exc}", is_error=True)
            self._sync_controls()
            return None

        self.last_export = export_res
        self.last_qc = export_res.reloaded
        eq = export_res.equivalence
        rows = export_res.reloaded.qc_table_rows()
        rows.append(
            (
                "Bảo toàn mã hóa",
                f"{'ĐẠT' if eq.encoding_preserved else 'KHÔNG ĐẠT'} ({export_res.format_ext.upper()}) · "
                f"encoding_diff={eq.encoding_diff_mm:.2e} mm · quant_diff={eq.max_vertex_diff_mm:.2e} mm",
            )
        )
        if not eq.self_intersections_checked:
            rt_geom_text = (
                f"CHƯA KIỂM TỰ GIAO (si=None) · Δarea={eq.area_abs_diff_mm2:.2e} mm²"
            )
        else:
            n_gained = len(eq.self_intersections_gained or ())
            n_lost = len(eq.self_intersections_lost or ())
            rt_geom_text = (
                f"{'ĐẠT' if eq.geometry_qc_preserved else 'KHÔNG ĐẠT'} · "
                f"Δarea={eq.area_abs_diff_mm2:.2e} mm² · gained={n_gained} · lost={n_lost}"
            )
        rows.append(("Roundtrip QC hình học", rt_geom_text))
        all_warnings = list(export_res.reloaded.warnings) + list(eq.notes)
        if all_warnings:
            rows.append(("Cảnh báo", " | ".join(all_warnings)))
        self._populate_qc_table(rows)
        q = export_res.reloaded.qc
        self._set_status(
            f"Đã xuất & xác minh {export_res.reloaded.source_name} ({export_res.format_ext.upper()}) · "
            f"V={q['n_vertices']}, F={q['n_faces']}, Euler={q['euler_characteristic']}, "
            f"area={q['surface_area_mm2']:.2f} mm² · CAD={'ĐẠT' if q['strict_cad_ok'] else 'CHƯA ĐẠT'} · "
            f"{RESEARCH_LABEL}",
            is_error=False,
        )
        self._sync_controls()
        if self._shell_refresh is not None:
            self._shell_refresh()
        return export_res

    def refresh(self) -> None:
        """Đồng bộ danh sách lưới từ ca hiện tại; tự xóa sạch nguồn cũ khi đóng hoặc đổi ca."""
        if self._disposed:
            return
        has_case = self._sync_case_binding(allow_rebind=True)
        if not has_case:
            return
        meshes = self._bundle_meshes()
        if self.bundle_mesh_combo is None:
            if not meshes:
                self._selected_bundle_index = None
            elif self._selected_bundle_index is None or not (0 <= self._selected_bundle_index < len(meshes)):
                self._selected_bundle_index = 0
            self._sync_controls()
            return
        prev_text = self.bundle_mesh_combo.currentText if self.bundle_mesh_combo.count else ""
        self.bundle_mesh_combo.blockSignals(True)
        self.bundle_mesh_combo.clear()
        for mesh in meshes:
            self.bundle_mesh_combo.addItem(str(mesh.name))
        if prev_text:
            idx = self.bundle_mesh_combo.findText(prev_text)
            if idx >= 0:
                self.bundle_mesh_combo.setCurrentIndex(idx)
        cur_idx = int(self.bundle_mesh_combo.currentIndex)
        self._selected_bundle_index = cur_idx if 0 <= cur_idx < len(meshes) else None
        self.bundle_mesh_combo.blockSignals(False)
        self._sync_controls()

    def clear_imported_nodes(self) -> None:
        """Chỉ gỡ các node MRML tạm do chính panel này tạo."""
        if _slicer_scene_available():
            for node in list(self._imported_nodes):
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)
        self._imported_nodes.clear()

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self.reset_for_case_change()
        self._source_invalidated = True
        self._sync_controls()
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
            # Chỉ gọi deleteLater() khi widget thuộc quyền sở hữu của widget cha (tránh double-free PythonQt).
            if hasattr(self.widget, "parent") and self.widget.parent() is not None and hasattr(self.widget, "deleteLater"):
                self.widget.deleteLater()


__all__ = ["EXPORT_FILTER", "IMPORT_FILTER", "MeshIOPanel"]
