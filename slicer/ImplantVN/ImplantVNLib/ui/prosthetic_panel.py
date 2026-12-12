"""A11-06: panel Qt "Phục hình: margin → đáy mão → mão trên Ti-base" cho Bước 6 (thuần trình bày; tính toán ở
``logic.prosthetic_step``). Ba nút: "Vẽ đường viền (margin)" (K21), "Tạo đáy mão" (K23), "Tạo mão trên Ti-base" (WP-B).

Mọi kết quả là NHÁP (ESTIMATED / RESEARCH ONLY / bsr_observed / cần bác sĩ duyệt); panel không duyệt bước và không đổi ReviewGraph.
Khe xi măng và đường kính kênh vít bắt buộc nhập (không có mặc định lâm sàng). Min thickness hiển thị 0.5 là giá trị QUAN SÁT của BSR.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional

try:
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.guide_export_step import registered_ios_key
from ..logic.prosthetic_step import (
    PROSTHETIC_LABELS_VI,
    ProstheticStepError,
    ProstheticStepPresenter,
    axis_from_points,
    draft_tibase_inputs,
    extract_mesh_from_model_node,
    extract_points_from_markups,
    publish_mesh,
)

_ERR_STYLE = "background-color: #b91c1c; color: #ffffff; font-weight: bold; padding: 4px;"
_WARN_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_OK_STYLE = "background-color: #1e3a8a; color: #ffffff; padding: 4px;"
_COLOR_MARGIN = (1.0, 0.2, 0.2)
_COLOR_BOTTOM = (0.2, 0.7, 1.0)
_COLOR_CROWN = (0.95, 0.9, 0.4)


class ProstheticPanel:
    """Widget phục hình; ``presenter`` giữ trạng thái, panel chỉ đọc node MRML, gọi presenter và hiển thị nhãn."""

    def __init__(self, session: Any, actor_provider: Callable[[], str], shell_refresh: Callable[[], None],
                 ios_provider: Optional[Callable[[], Any]] = None) -> None:
        self.session = session
        self._actor_provider = actor_provider
        self._shell_refresh = shell_refresh
        self._ios_provider = ios_provider
        self._inputs = self._input_key()
        self._ios_observers: list = []
        self._tibase_node: Any = None
        self.presenter = ProstheticStepPresenter()
        self.widget: Any = None
        self.combos: dict = {}
        self.cement_spin: Any = None
        self.min_thk_spin: Any = None
        self.channel_check: Any = None
        self.channel_d_spin: Any = None
        self.reach_combo: Any = None
        self.backend_combo: Any = None
        self.status_label: Any = None
        self.report_text: Any = None
        self._nodes: List[Any] = []
        if _HAS_QT:
            self._build()

    # --- dựng UI ---
    def _node_combo(self, label: str, node_class: str, grid: Any, row: int) -> None:
        import slicer  # type: ignore

        grid.addWidget(qt.QLabel(label), row, 0)
        combo = slicer.qMRMLNodeComboBox()
        combo.nodeTypes = [node_class]
        combo.selectNodeUponCreation = False
        combo.addEnabled = False
        combo.removeEnabled = False
        combo.noneEnabled = True
        combo.setMRMLScene(slicer.mrmlScene)
        grid.addWidget(combo, row, 1, 1, 2)
        self.combos[label] = combo

    def _spin(self, lo: float, hi: float, step: float, value: float, decimals: int = 3) -> Any:
        sp = qt.QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setSuffix(" mm")
        sp.setValue(value)
        sp.setKeyboardTracking(False)
        return sp

    def _build(self) -> None:
        box = qt.QGroupBox("Phục hình (NHÁP nghiên cứu): margin → đáy mão → mão trên Ti-base + kênh vít")
        lay = qt.QVBoxLayout(box)
        banner = qt.QLabel(PROSTHETIC_LABELS_VI)
        banner.setWordWrap(True)
        banner.setStyleSheet(_WARN_STYLE)
        lay.addWidget(banner)
        self._auto_note = qt.QLabel(
            "Trải nghiệm: khi để trống model hoặc trục, dùng IOS đã ghép ở Bước 4 và vị trí Bước 7. "
            "Mão ảo và Ti-base dạng trụ minh họa (ngoài catalog). Nhập khe xi măng và đường kính kênh vít khi bật."
        )
        self._auto_note.setWordWrap(True)
        lay.addWidget(self._auto_note)

        grid = qt.QGridLayout()
        self._node_combo("Mesh trụ mài (model)", "vtkMRMLModelNode", grid, 0)
        self._node_combo("Điểm margin (markups, theo thứ tự quanh vòng)", "vtkMRMLMarkupsFiducialNode", grid, 1)
        self._node_combo("Trục (đường 2 điểm: gốc → hướng +)", "vtkMRMLMarkupsLineNode", grid, 2)
        self._node_combo("Mão ngoài (model kín)", "vtkMRMLModelNode", grid, 3)
        self._node_combo("Ti-base (model kín)", "vtkMRMLModelNode", grid, 4)
        self.cement_spin = self._spin(0.0, 5.0, 0.01, 0.0, 3)
        grid.addWidget(qt.QLabel("Khe xi măng (bắt buộc, > 0)"), 5, 0)
        grid.addWidget(self.cement_spin, 5, 1)
        self.min_thk_spin = self._spin(0.05, 2.5, 0.005, 0.5, 3)
        grid.addWidget(qt.QLabel("Min thickness (BSR quan sát 0.5; miền 0.05–2.5)"), 6, 0)
        grid.addWidget(self.min_thk_spin, 6, 1)
        self.channel_check = qt.QCheckBox("Tạo kênh vít (mặc định bật theo BSR)")
        self.channel_check.setChecked(True)
        grid.addWidget(self.channel_check, 7, 0)
        self.channel_d_spin = self._spin(0.0, 10.0, 0.1, 0.0, 2)
        grid.addWidget(qt.QLabel("Đường kính kênh vít D (bắt buộc khi bật)"), 8, 0)
        grid.addWidget(self.channel_d_spin, 8, 1)
        self.reach_combo = qt.QComboBox()
        self.reach_combo.addItem("Ống khói tới đỉnh mão + 1.0 (brief/§7)", "crown_top")
        self.reach_combo.addItem("Ống khói tới đỉnh Ti-base + 1.0 (dossier §4.1)", "tibase_top")
        grid.addWidget(qt.QLabel("Ống khói"), 9, 0)
        grid.addWidget(self.reach_combo, 9, 1, 1, 2)
        self.backend_combo = qt.QComboBox()
        for key, text in (("sdf", "SDF + FlyingEdges (mặc định)"), ("vtk_loop", "VTK Loop Boolean (A/B)"),
                          ("vtk_boolean", "VTK Boolean (A/B)")):
            self.backend_combo.addItem(text, key)
        grid.addWidget(qt.QLabel("Backend CSG"), 10, 0)
        grid.addWidget(self.backend_combo, 10, 1, 1, 2)
        lay.addLayout(grid)

        row = qt.QHBoxLayout()
        self.margin_btn = qt.QPushButton("Vẽ đường viền (margin)")
        self.bottom_btn = qt.QPushButton("Tạo đáy mão")
        self.tibase_btn = qt.QPushButton("Tạo mão trên Ti-base")
        self.margin_btn.clicked.connect(lambda _c=False: self._run(self._on_margin))
        self.bottom_btn.clicked.connect(lambda _c=False: self._run(self._on_bottom))
        self.tibase_btn.clicked.connect(lambda _c=False: self._run(self._on_tibase))
        for b in (self.margin_btn, self.bottom_btn, self.tibase_btn):
            row.addWidget(b)
        lay.addLayout(row)

        self.status_label = qt.QLabel("")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        self.report_text = qt.QPlainTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(140)
        lay.addWidget(self.report_text)
        self.widget = box
        self.refresh()

    # --- hành động ---
    def _selected(self, label: str) -> Any:
        return self.combos[label].currentNode()

    def _run(self, action: Callable[[], None]) -> None:
        try:
            action()
        except ProstheticStepError as exc:
            self._show(f"Lỗi (fail closed): {exc}", _ERR_STYLE)
        except Exception as exc:  # noqa: BLE001 - UI không được sập; lỗi bất ngờ vẫn chặn kết quả
            self._show(f"Lỗi không mong đợi (kết quả bị từ chối): {type(exc).__name__}: {exc}", _ERR_STYLE)

    def _load_common(self) -> None:
        axis_node = self._selected("Trục (đường 2 điểm: gốc → hướng +)")
        pts = extract_points_from_markups(axis_node, min_points=2)
        axis, origin = axis_from_points(pts[0], pts[1])
        self.presenter.set_axis(axis, origin)

    def _on_margin(self) -> None:
        v, f = extract_mesh_from_model_node(self._selected("Mesh trụ mài (model)"))
        self.presenter.set_prep_mesh(v, f)
        self.presenter.set_control_points(extract_points_from_markups(
            self._selected("Điểm margin (markups, theo thứ tự quanh vòng)"), min_points=1))
        self._load_common()
        res = self.presenter.trace_margin(cement_spacer_mm=self.cement_spin.value)
        pts = res.points
        self._nodes.append(publish_mesh(*_polyline_tube(pts), name="ImplantVN_Margin_DRAFT", color_rgb=_COLOR_MARGIN))
        self._show("Đã vẽ đường viền (nháp).", _OK_STYLE)

    def _on_bottom(self) -> None:
        res = self.presenter.build_crown_bottom(cement_spacer_mm=self.cement_spin.value)
        self._nodes.append(publish_mesh(res.vertices, res.faces, name="ImplantVN_CrownBottom_DRAFT", color_rgb=_COLOR_BOTTOM, opacity=0.8))
        self._show("Đã tạo đáy mão (nháp).", _OK_STYLE)

    def _on_tibase(self) -> None:
        self.refresh()
        crown = self._selected("Mão ngoài (model kín)")
        tibase = self._selected("Ti-base (model kín)")
        manual_axis = self._selected("Trục (đường 2 điểm: gốc → hướng +)")
        auto = self.session.demo_mode and self.session.is_real_case() and any(
            node is None for node in (crown, tibase, manual_axis)
        )
        if auto:
            from ..logic.guide_export_step import mesh_from_model_node

            pose = self.session.current_real_pose()
            if pose is None:
                raise ProstheticStepError("Mở Bước 7 để đặt vị trí implant trước khi tạo mão")
            if manual_axis is not None:
                self._load_common()
                state = self.presenter.state
                pose = pose.replaced(platform_lps=state.axis_origin_lps, axis_lps=-state.axis_lps)
            else:
                # Implant hướng về chóp, trục abutment hướng về phía mặt nhai.
                self.presenter.set_axis(tuple(-v for v in pose.axis_lps), pose.platform_lps)
            if crown is None or tibase is None:
                model = self._ios_provider() if self._ios_provider is not None else None
                if model is None or model.GetParentTransformNode() is None:
                    raise ProstheticStepError("Cần ghép IOS–CBCT ở Bước 4 trước khi tạo mão từ vị trí implant")
                vertices, _ = mesh_from_model_node(model)
                # FDI mặc định chỉ chọn dạng mão ảo minh họa, không ghi nhận vị trí mất răng.
                site = self.session.real_fdi_confirmed or (46 if self.session.demo_bundle.pathway == "mandible" else 16)
                draft_crown, draft_base = draft_tibase_inputs(vertices, pose, site_fdi=site)
            cv, cf = draft_crown if crown is None else extract_mesh_from_model_node(crown)
            tv, tf = draft_base if tibase is None else extract_mesh_from_model_node(tibase)
        else:
            cv, cf = extract_mesh_from_model_node(crown)
            tv, tf = extract_mesh_from_model_node(tibase)
            self._load_common()
        res = self.presenter.build_crown_tibase(
            cv, cf, tv, tf, cement_spacer_mm=self.cement_spin.value, screw_channel_enabled=self.channel_check.isChecked(),
            screw_channel_diameter_mm=self.channel_d_spin.value, min_thickness_mm=self.min_thk_spin.value,
            chimney_reach=self.reach_combo.currentData, backend=self.backend_combo.currentData)
        node = publish_mesh(res.vertices_lps, res.faces, name="ImplantVN_CrownOnTiBase_DRAFT", color_rgb=_COLOR_CROWN)
        node.SetAttribute("ImplantVN.Provenance", PROSTHETIC_LABELS_VI)
        if auto:
            node.SetSaveWithScene(False)
            self._watch_ios()
        if self._tibase_node is not None and self._tibase_node.GetScene() is not None:
            self._tibase_node.GetScene().RemoveNode(self._tibase_node)
        self._tibase_node = node
        self._show("Đã tạo mão trên Ti-base (nháp)." + (" CÓ CẢNH BÁO — xem bên dưới." if res.warnings else ""),
                   _WARN_STYLE if res.warnings else _OK_STYLE)

    def _show(self, text: str, style: str) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet(style)
        self.report_text.setPlainText("\n".join(self.presenter.status_lines_vi()))

    def _input_key(self) -> tuple:
        # Trong kiểm định, cả margin, đáy mão và Ti-base đều dùng model và
        # markups chọn tay. Chỉ nháp demo phụ thuộc pose, FDI và IOS tự ghép.
        key = (id(self.session.demo_bundle), self.session.demo_mode)
        if not self.session.demo_mode:
            return key
        model = self._ios_provider() if self._ios_provider else None
        return key + (self.session.current_real_pose(), self.session.real_fdi_confirmed, registered_ios_key(model))

    def _watch_ios(self) -> None:
        self._unwatch_ios()
        model = self._ios_provider() if self._ios_provider else None
        if model is not None:
            for event in (model.TransformModifiedEvent, model.MeshModifiedEvent):
                tag = model.AddObserver(event, self._on_ios_change)
                self._ios_observers.append((model, tag))

    def _on_ios_change(self, *_args: Any) -> None:
        self.refresh()

    def _unwatch_ios(self) -> None:
        for model, tag in self._ios_observers:
            model.RemoveObserver(tag)
        self._ios_observers.clear()

    def dispose(self) -> None:
        self._unwatch_ios()
        for node in self._nodes + [self._tibase_node]:
            if node is not None and node.GetScene() is not None:
                node.GetScene().RemoveNode(node)
        self._nodes.clear()
        self._tibase_node = None
        self.presenter = ProstheticStepPresenter()
        if self.status_label is not None:
            self.status_label.setText("")

    def refresh(self) -> None:
        inputs = self._input_key()
        if self._inputs != inputs:
            self._inputs = inputs
            self.dispose()
        if self.widget is not None:
            self._auto_note.setVisible(self.session.demo_mode and self.session.is_real_case())
        if self.report_text is not None:
            self.report_text.setPlainText("\n".join(self.presenter.status_lines_vi()))


def _polyline_tube(points: Any, radius: float = 0.08, sides: int = 6):
    """Ống mảnh quanh đường margin chỉ để HIỂN THỊ (không phải số đo)."""
    import numpy as np

    p = np.asarray(points, dtype=float)
    n = p.shape[0]
    verts, faces = [], []
    for i in range(n):
        t = p[(i + 1) % n] - p[i - 1]
        t /= max(np.linalg.norm(t), 1e-12)
        h = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(t, h)
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        for k in range(sides):
            a = 2.0 * np.pi * k / sides
            verts.append(p[i] + radius * (np.cos(a) * u + np.sin(a) * v))
    for i in range(n):
        j = (i + 1) % n
        for k in range(sides):
            k2 = (k + 1) % sides
            a, b, c, d = i * sides + k, i * sides + k2, j * sides + k, j * sides + k2
            faces += [[a, c, b], [b, c, d]]
    return np.asarray(verts), np.asarray(faces, dtype=np.int64)
