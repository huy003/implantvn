"""V2-46 (BSP-M8-01): Panel Qt nhập/xuất & bảng QC lưới đa định dạng STL / PLY / OBJ.

Hoạt động gắn gọn trong ngăn tùy chọn gập sẵn của shell 3D Slicer 5.8+ hoặc độc lập:
- Chọn tệp nhập/xuất ``.stl`` / ``.ply`` / ``.obj``.
- Hiển thị bảng QC đầy đủ (Euler, boundary edges, components, non-manifold edges & vertices/pinch,
  orientation, units, self-intersection, area, volume, kết luận CAD tách biệt).
- Chặn fail-closed với lưới suy biến, non-manifold, tự giao mới ở STL, tọa độ không hữu hạn,
  định dạng lạ, symlink hoặc đường dẫn sai.
- Gắn chặt nguồn với ca hiện tại: đổi/đóng ca hoặc nhập lỗi sẽ xóa sạch cache/bảng/lựa chọn/đường dẫn
  và khóa xuất để chống rò dữ liệu giữa các ca.
- Dùng tên sinh nội bộ, ẩn đường dẫn cục bộ khỏi thông báo sao chép được.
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
        self._disposed: bool = False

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
            combo.connect("currentNodeChanged(vtkMRMLNode*)", lambda _n=None: self._sync_controls())
            self.model_selector = combo
            form.addRow("Node MRML cần xuất/QC", combo)

        self.bundle_mesh_combo = qt.QComboBox()
        self.bundle_mesh_combo.currentIndexChanged.connect(lambda _i=0: self._sync_controls())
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

    def _clear_active_import_state(self) -> None:
        """Xóa nguồn nhập & bảng QC cũ khi nhập thất bại để tránh rò dữ liệu cũ."""
        self.last_import = None
        self.last_qc = None
        self._source_case_token = None
        self.step.clear()
        self._populate_qc_table([])
        if self.model_selector is not None:
            cur = self.model_selector.currentNode()
            if cur is not None and cur in self._imported_nodes:
                self.model_selector.setCurrentNode(None)

    def reset_for_case_change(self) -> None:
        """Xóa toàn bộ lựa chọn, cache, bảng QC, đường dẫn và node nhập tạm khi đóng/đổi ca."""
        self.clear_imported_nodes()
        self.last_import = None
        self.last_export = None
        self.last_qc = None
        self.last_error = None
        self._source_case_token = None
        self.step.clear()
        self._populate_qc_table([])
        if self.model_selector is not None and hasattr(self.model_selector, "setCurrentNode"):
            self.model_selector.setCurrentNode(None)
        if self.bundle_mesh_combo is not None:
            self.bundle_mesh_combo.clear()
        if self.import_path_edit is not None:
            self.import_path_edit.clear()
        if self.export_path_edit is not None:
            self.export_path_edit.clear()
        if self.status_label is not None:
            self.status_label.setText(f"Đã đặt lại theo ca hiện tại · {RESEARCH_LABEL}")
            self.status_label.setStyleSheet("")
        self._sync_controls()

    def _sync_case_binding(self) -> bool:
        """Đồng bộ với ca hiện tại; trả False nếu phiên đã đóng (không có ca đang mở)."""
        if self.session is None:
            return True
        current_token = _session_case_token(self.session)
        has_case = getattr(self.session, "demo_bundle", None) is not None
        if current_token != self._bound_case or not has_case:
            self._bound_case = current_token
            self.reset_for_case_change()
            return has_case
        return True

    def _has_valid_source(self) -> bool:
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
        """Trả ``(vertices_lps, faces, source_name)`` gắn đúng ca hiện tại; fail-closed nếu ca đóng/đổi."""
        if not self._sync_case_binding():
            raise MeshIOStepError("Ca đã đóng hoặc chưa nạp ca — nguồn lưới trước đó đã bị xóa.")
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
            if self.session is None or self._source_case_token == _session_case_token(self.session):
                return self.last_import.vertices_lps, self.last_import.faces, self.last_import.source_name
        raise MeshIOStepError("Chưa chọn node MRML hoặc lưới hợp lệ của ca hiện tại để kiểm tra/xuất.")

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
        self._sync_case_binding()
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
                    self.model_selector.setCurrentNode(node)
        except MeshIOStepError as exc:
            self._clear_active_import_state()
            self._set_status(f"CHẶN NHẬP (FAIL-CLOSED): {exc}", is_error=True)
            self._sync_controls()
            return None

        self.last_import = result
        self.last_qc = result
        self._source_case_token = _session_case_token(self.session)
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
            self._populate_qc_table([])
            self.last_qc = None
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
        raw_out = output_path
        if raw_out is None and self.export_path_edit is not None:
            raw_out = self.export_path_edit.text

        try:
            if vertices_lps is not None and faces is not None:
                if self.session is not None and not self._sync_case_binding():
                    raise MeshIOStepError("Ca đã đóng hoặc chưa nạp ca — không thể xuất lưới.")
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
        except MeshIOStepError as exc:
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
        rows.append(
            (
                "Roundtrip QC hình học",
                f"{'ĐẠT' if eq.geometry_qc_preserved else 'KHÔNG ĐẠT'} · "
                f"Δarea={eq.area_abs_diff_mm2:.2e} mm² · Δsi={eq.self_intersections_delta}",
            )
        )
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
        has_case = self._sync_case_binding()
        if not has_case:
            return
        if self.bundle_mesh_combo is None:
            self._sync_controls()
            return
        prev_text = self.bundle_mesh_combo.currentText if self.bundle_mesh_combo.count else ""
        self.bundle_mesh_combo.blockSignals(True)
        self.bundle_mesh_combo.clear()
        bundle = getattr(self.session, "demo_bundle", None) if self.session is not None else None
        meshes = getattr(bundle, "meshes", None) or []
        for mesh in meshes:
            self.bundle_mesh_combo.addItem(str(mesh.name))
        if prev_text:
            idx = self.bundle_mesh_combo.findText(prev_text)
            if idx >= 0:
                self.bundle_mesh_combo.setCurrentIndex(idx)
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
        self._disposed = True
        self.reset_for_case_change()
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
