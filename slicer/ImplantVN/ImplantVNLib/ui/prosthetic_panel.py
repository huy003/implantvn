"""A11-06: panel Qt "Phục hình: margin → đáy mão → mão trên Ti-base" cho Bước 6 (thuần trình bày; tính toán ở
``logic.prosthetic_step``). Ba nút: "Vẽ đường viền (margin)" (K21), "Tạo đáy mão" (K23), "Tạo mão trên Ti-base" (WP-B).

Mọi kết quả là NHÁP (ESTIMATED / RESEARCH ONLY / bsr_observed / cần bác sĩ duyệt); panel không duyệt bước và không đổi ReviewGraph.
Khe xi măng và đường kính kênh vít bắt buộc nhập (không có mặc định lâm sàng). Min thickness hiển thị 0.5 là giá trị QUAN SÁT của BSR.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, List, Optional

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QGroupBox")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ivn.review import ReviewGraph as _REVIEW_GRAPH_CLS

from ..logic.crown_implant_ratio_step import (
    evaluate_draft_crown_implant_ratio_qc,
    format_crown_implant_ratio_qc_status,
)
from ..logic.custom_abutment_step import (
    evaluate_draft_custom_abutment_qc,
    format_custom_abutment_qc_status,
)
from ..logic.guide_export_step import registered_ios_key
from ..logic.prosthetic_step import (
    PROSTHETIC_LABELS_VI,
    MarginPreviewResult,
    ProstheticStepError,
    ProstheticStepPresenter,
    axis_from_points,
    draft_tibase_inputs,
    draft_print_model,
    solve_draft_crown,
    extract_mesh_from_model_node,
    extract_points_from_markups,
    publish_closed_curve,
    publish_mesh,
)

_ERR_STYLE = "background-color: #b91c1c; color: #ffffff; font-weight: bold; padding: 4px;"
_WARN_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_OK_STYLE = "background-color: #1e3a8a; color: #ffffff; padding: 4px;"
_COLOR_MARGIN = (1.0, 0.2, 0.2)
_COLOR_BOTTOM = (0.2, 0.7, 1.0)
_COLOR_CROWN = (0.95, 0.9, 0.4)
_MARGIN_DEBOUNCE_MS = 120
_VALID_PERMANENT_FDI = frozenset(
    list(range(11, 19))
    + list(range(21, 29))
    + list(range(31, 39))
    + list(range(41, 49))
)
_MARGIN_NODE_EVENTS = (
    "PointStartInteractionEvent",
    "PointModifiedEvent",
    "PointEndInteractionEvent",
    "PointAddedEvent",
    "PointRemovedEvent",
    "PointPositionDefinedEvent",
    "PointPositionUndefinedEvent",
    "TransformModifiedEvent",
)


@dataclass(frozen=True, eq=False, repr=False)
class _Identity:
    """Hold the bundle for the key's lifetime: ``id()`` may be reused after GC (V2-25, P2-6)."""

    value: Any

    def __eq__(self, other):
        return isinstance(other, _Identity) and self.value is other.value

    __hash__ = None  # type: ignore[assignment]


class ProstheticPanel:
    """Widget phục hình; ``presenter`` giữ trạng thái, panel chỉ đọc node MRML, gọi presenter và hiển thị nhãn."""

    last_ci_ratio_qc: Any = None
    last_ci_ratio_diagnostics: Any = None
    ci_ratio_qc_error: Optional[str] = None
    _ci_ratio_qc_preset_path: Any = None
    ci_ratio_label: Any = None
    last_custom_abutment_qc: Any = None
    last_custom_abutment_diagnostics: Any = None
    custom_abutment_qc_error: Optional[str] = None
    _custom_abutment_qc_preset_path: Any = None
    custom_abutment_qc_label: Any = None

    def __init__(self, session: Any, actor_provider: Callable[[], str], shell_refresh: Callable[[], None],
                 ios_provider: Optional[Callable[[], Any]] = None, *,
                 margin_debounce_ms: int = _MARGIN_DEBOUNCE_MS,
                 margin_timer_factory: Optional[Callable[[], Any]] = None,
                 ci_ratio_qc_preset_path: Any = None,
                 custom_abutment_qc_preset_path: Any = None) -> None:
        if isinstance(margin_debounce_ms, bool) or not isinstance(margin_debounce_ms, int) or margin_debounce_ms < 0:
            raise ProstheticStepError("margin_debounce_ms phải là số nguyên >= 0")
        self.session = session
        self._actor_provider = actor_provider
        self._shell_refresh = shell_refresh
        self._ios_provider = ios_provider
        self._inputs = self._input_key()
        self._ios_observers: list = []
        self._margin_observers: list = []
        self._margin_control_node: Any = None
        self._margin_owned_control_node: Any = None
        self._margin_preview_node: Any = None
        self._margin_last_pts_key: Any = None
        self._updating_margin_preview: bool = False
        self._margin_debounce_ms: int = int(margin_debounce_ms)
        self._margin_timer_factory: Optional[Callable[[], Any]] = margin_timer_factory
        self._margin_timer: Any = None
        self._margin_timer_gen: int = 0
        self._margin_pending_sync: bool = False
        self._margin_dragging: bool = False
        self._tibase_node: Any = None
        self._tibase_auto: bool = False
        self._draft_nodes = {}
        self._print_future = None
        self._print_timer = None
        self._worker = None
        self.last_print = self.last_collision = None
        self.last_ci_ratio_qc: Any = None
        self.last_ci_ratio_diagnostics: Any = None
        self.ci_ratio_qc_error: Optional[str] = None
        self._ci_ratio_qc_preset_path: Any = ci_ratio_qc_preset_path
        self.ci_ratio_label: Any = None
        self.last_custom_abutment_qc: Any = None
        self.last_custom_abutment_diagnostics: Any = None
        self.custom_abutment_qc_error: Optional[str] = None
        self._custom_abutment_qc_preset_path: Any = custom_abutment_qc_preset_path
        self.custom_abutment_qc_label: Any = None
        self.last_margin_preview: Optional[MarginPreviewResult] = None
        self.presenter = ProstheticStepPresenter()
        self.widget: Any = None
        self.combos: dict = {}
        self.cement_spin: Any = None
        self.min_thk_spin: Any = None
        self.channel_check: Any = None
        self.channel_d_spin: Any = None
        self.emergence_check: Any = None
        self.reach_combo: Any = None
        self.backend_combo: Any = None
        self.margin_preview_btn: Any = None
        self.margin_preview_label: Any = None
        self.print_label: Any = None
        self.status_label: Any = None
        self.report_text: Any = None
        self._nodes: List[Any] = []
        if _HAS_QT:
            self._build()
            if self._margin_timer_factory is None and hasattr(qt, "QTimer"):
                self._margin_timer_factory = lambda: qt.QTimer(self.widget) if self.widget is not None else qt.QTimer()

    # --- dựng UI ---
    def _node_combo(self, label: str, node_class: Any, grid: Any, row: int) -> None:
        import slicer  # type: ignore

        grid.addWidget(qt.QLabel(label), row, 0)
        combo = slicer.qMRMLNodeComboBox()
        combo.nodeTypes = [node_class] if isinstance(node_class, str) else list(node_class)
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
        self._node_combo(
            "Điểm margin (markups, theo thứ tự quanh vòng)",
            ["vtkMRMLMarkupsClosedCurveNode", "vtkMRMLMarkupsFiducialNode"],
            grid,
            1,
        )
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
        self.emergence_check = qt.QCheckBox("Vát thoát cổ 45° Ti-base (BSR CAD!0x1802582e0)")
        self.emergence_check.setChecked(False)
        grid.addWidget(self.emergence_check, 9, 0, 1, 2)
        self.reach_combo = qt.QComboBox()
        self.reach_combo.addItem("Ống khói tới đỉnh mão + 1.0 (brief/§7)", "crown_top")
        self.reach_combo.addItem("Ống khói tới đỉnh Ti-base + 1.0 (dossier §4.1)", "tibase_top")
        grid.addWidget(qt.QLabel("Ống khói"), 10, 0)
        grid.addWidget(self.reach_combo, 10, 1, 1, 2)
        self.backend_combo = qt.QComboBox()
        for key, text in (("sdf", "SDF + FlyingEdges (mặc định)"), ("vtk_loop", "VTK Loop Boolean (A/B)"),
                          ("vtk_boolean", "VTK Boolean (A/B)")):
            self.backend_combo.addItem(text, key)
        grid.addWidget(qt.QLabel("Backend CSG"), 11, 0)
        grid.addWidget(self.backend_combo, 11, 1, 1, 2)
        lay.addLayout(grid)

        row = qt.QHBoxLayout()
        self.margin_preview_btn = qt.QPushButton("Xem trước vòng margin (K21 bám IOS)")
        self.margin_btn = qt.QPushButton("Vẽ đường viền (margin)")
        self.bottom_btn = qt.QPushButton("Tạo đáy mão")
        self.tibase_btn = qt.QPushButton("Tạo mão trên Ti-base")
        self.margin_preview_btn.clicked.connect(lambda _c=False: self._run(self._on_margin_preview))
        self.margin_btn.clicked.connect(lambda _c=False: self._run(self._on_margin))
        self.bottom_btn.clicked.connect(lambda _c=False: self._run(self._on_bottom))
        self.tibase_btn.clicked.connect(lambda _c=False: self._run(self._on_tibase))
        for b in (self.margin_preview_btn, self.margin_btn, self.bottom_btn, self.tibase_btn):
            row.addWidget(b)
        lay.addLayout(row)

        self.margin_preview_label = qt.QLabel("")
        self.margin_preview_label.setWordWrap(True)
        lay.addWidget(self.margin_preview_label)

        self.status_label = qt.QLabel("")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        self.custom_abutment_qc_label = qt.QLabel("")
        if hasattr(self.custom_abutment_qc_label, "setWordWrap"):
            self.custom_abutment_qc_label.setWordWrap(True)
        lay.addWidget(self.custom_abutment_qc_label)
        self.report_text = qt.QPlainTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(140)
        lay.addWidget(self.report_text)
        self._build_drafts(lay)
        self.widget = box
        self.refresh()

    def _build_drafts(self, layout):
        import ctk
        from ..logic.demo_case import DEMO_CROWN_BUCCOLINGUAL_MM, DEMO_CROWN_MESIODISTAL_MM

        self.draft_box = ctk.ctkCollapsibleButton()
        self.draft_box.text = "Hình thái mão, giải va chạm & Mẫu in 3D · NHÁP"
        self.draft_box.collapsed = True
        layout.addWidget(self.draft_box)
        form = qt.QFormLayout(self.draft_box)
        note = qt.QLabel("ESTIMATED · Mão, hai răng bên và đối khớp đều là mẫu minh họa. "
                         "Khe âm mô phỏng xuyên lấn. Cần bác sĩ xác nhận.")
        note.setWordWrap(True)
        form.addRow(note)
        self.shape_combo = qt.QComboBox()
        for label, key in (("Hình vuông", "square"), ("Hình bầu dục", "oval"), ("Tam giác", "triangle")):
            self.shape_combo.addItem(label, key)
        form.addRow("Hình thái minh họa", self.shape_combo)
        self.md_spin = self._spin(1, 20, 0.1, DEMO_CROWN_MESIODISTAL_MM)
        self.bl_spin = self._spin(2.7, 25, 0.1, DEMO_CROWN_BUCCOLINGUAL_MM)
        self.height_spin = self._spin(3, 25, 0.1, 8)
        self.proximal_spin = self._spin(-1, 5, 0.005, 0.25)
        self.gap_spin = self._spin(-1, 5, 0.005, -0.02)
        form.addRow("Gần – xa (M-D)", self.md_spin)
        form.addRow("Ngoài – trong (B-L)", self.bl_spin)
        form.addRow("Chiều cao", self.height_spin)
        form.addRow("Khe hai bên minh họa", self.proximal_spin)
        form.addRow("Khe đối khớp minh họa", self.gap_spin)
        self.collision_btn = qt.QPushButton("Kiểm & giải va chạm mão đơn")
        self.collision_btn.clicked.connect(lambda _c=False: self._run(self._on_collision))
        form.addRow(self.collision_btn)
        self.collision_label = qt.QLabel("")
        self.collision_label.setWordWrap(True)
        form.addRow(self.collision_label)
        self.ci_ratio_label = qt.QLabel("")
        if hasattr(self.ci_ratio_label, "setWordWrap"):
            self.ci_ratio_label.setWordWrap(True)
        form.addRow(self.ci_ratio_label)
        self.shape_combo.connect("currentIndexChanged(int)", self._drop_crown)
        for spin in (self.md_spin, self.bl_spin, self.height_spin, self.gap_spin, self.proximal_spin, self.min_thk_spin):
            spin.connect("valueChanged(double)", self._drop_crown)
        self.wall_spin = self._spin(0., 10., 0.1, 0.)
        self.wall_spin.connect("valueChanged(double)", self._drop_print)
        form.addRow("Thành mẫu in (bắt buộc)", self.wall_spin)
        self.print_btn = qt.QPushButton("Làm rỗng mẫu in & QC")
        self.print_btn.clicked.connect(lambda _c=False: self._run(self._on_print))
        form.addRow(self.print_btn)
        self.print_label = qt.QLabel("")
        self.print_label.setWordWrap(True)
        form.addRow(self.print_label)
        self._print_timer = qt.QTimer(self.draft_box)
        self._print_timer.setInterval(150)
        self._print_timer.timeout.connect(self._finish_print)

    def _registered_mesh(self):
        from ..logic.guide_export_step import mesh_from_model_node

        self.refresh()
        model = self._ios_provider() if self._ios_provider else None
        if (getattr(self.session, "current_step", None) != 6
                or registered_ios_key(model) is None or model.GetScene() is None):
            raise ProstheticStepError("Cần ghép IOS–CBCT ở Bước 4 trước khi tạo nháp")
        self._watch_ios()
        return mesh_from_model_node(model)

    def _publish_draft(self, key, v, f, color):
        from ivn.frames import lps_to_ras_points
        from vtkmodules.util.numpy_support import numpy_to_vtk

        # Keep the exact double-precision coordinates that passed QC.
        points = numpy_to_vtk(lps_to_ras_points(v), deep=True)
        node = publish_mesh(v, f, name=f"ImplantVN_{key}_DRAFT", color_rgb=color)
        self._draft_nodes[key] = node
        try:
            node.SetSaveWithScene(False)
            node.GetPolyData().GetPoints().SetData(points)
            node.GetPolyData().Modified()
            node.SetAttribute("ImplantVN.Provenance", "ESTIMATED · NHÁP · cần bác sĩ xác nhận")
            display = node.GetDisplayNode()
            if display is not None:
                display.SetSaveWithScene(False)
        except Exception:
            self._remove_draft(key)
            raise

    def _on_collision(self):
        self._drop_crown()
        v, _ = self._registered_mesh()
        pose = self.session.current_real_pose()
        if pose is None:
            raise ProstheticStepError("Đặt vị trí implant ở Bước 7 trước khi tạo mão")
        raw_fdi_confirmed = getattr(self.session, "real_fdi_confirmed", None)
        fdi_confirmed = raw_fdi_confirmed is not None
        site = raw_fdi_confirmed or (46 if self.session.demo_bundle.pathway == "mandible" else 16)
        result = solve_draft_crown(
            pose, v, site_fdi=site, shape=self.shape_combo.currentData,
            md_mm=self.md_spin.value, bl_mm=self.bl_spin.value, height_mm=self.height_spin.value,
            opposing_gap_mm=self.gap_spin.value, proximal_gap_mm=self.proximal_spin.value,
            min_wall_mm=self.min_thk_spin.value)
        self._publish_draft("CrownContact", result.crown_vertices, result.crown_faces, _COLOR_CROWN)
        self.last_collision = result
        qc = result.qc_reports["collision"]
        collision_label = getattr(self, "collision_label", None)
        if collision_label is not None:
            collision_label.setText(
                f"ESTIMATED · {self.shape_combo.currentText} · {len(qc['modes'])} bước · "
                f"dịch {qc['translation_mm']:.3f} mm · co M-D {100 * qc['shrink_fraction']:.2f}%. "
                "Khe minh họa gần / xa / đối khớp "
                f"{result.mesial_contact.min_signed_distance_mm:.3f} / "
                f"{result.distal_contact.min_signed_distance_mm:.3f} / "
                f"{result.occlusal_contact.min_signed_distance_mm:.3f} mm.")
        rg = getattr(getattr(self.session, "gate", None), "graph", None)
        live_rg = rg if type(rg) is _REVIEW_GRAPH_CLS else None
        try:
            ci_bundle = evaluate_draft_crown_implant_ratio_qc(
                pose,
                result,
                site_fdi=site,
                fdi_confirmed=fdi_confirmed,
                preset_path=self._ci_ratio_qc_preset_path,
                review_graph=live_rg,
            )
            ci_txt = format_crown_implant_ratio_qc_status(ci_bundle)
            ci_status = ci_bundle["diagnostics"]["status"]
            ci_src = ci_bundle["preset_source"]
            self.last_ci_ratio_qc = ci_bundle["qc"]
            self.last_ci_ratio_diagnostics = ci_bundle["diagnostics"]
            self.ci_ratio_qc_error = None
        except Exception:  # noqa: BLE001 - fail-closed QC must never discard CrownContact or echo raw exception
            self.last_ci_ratio_qc = None
            self.last_ci_ratio_diagnostics = None
            self.ci_ratio_qc_error = "QC_UNAVAILABLE"
            ci_txt = format_crown_implant_ratio_qc_status(None, error_code="QC_UNAVAILABLE")
            ci_status = "UNKNOWN"
            ci_src = "unknown"
        node = self._draft_nodes.get("CrownContact")
        if node is not None and callable(getattr(node, "SetAttribute", None)):
            try:
                node.SetAttribute("ImplantVN.CrownImplantRatioStatus", str(ci_status))
                node.SetAttribute("ImplantVN.CrownImplantPresetSource", str(ci_src))
            except Exception:  # noqa: BLE001 - MRML metadata failure must not abort Step 6 draft or lose QC state
                pass
        if self.ci_ratio_label is not None:
            self.ci_ratio_label.setText(ci_txt)
        if ci_status == "PASS":
            self._show(
                f"Mão minh họa · QC C-I PASS · nguồn {ci_src} · ESTIMATED · không đánh giá khớp cắn thật, cần bác sĩ xác nhận.",
                _WARN_STYLE,
            )
        else:
            self._show(
                f"Mão minh họa · QC C-I {ci_status} · ESTIMATED · không đánh giá khớp cắn thật, cần bác sĩ xác nhận.",
                _ERR_STYLE,
            )

    def _on_print(self):
        self._drop_print()
        if self.wall_spin.value <= 0:
            raise ProstheticStepError("Nhập bề dày thành mẫu in lớn hơn 0")
        v, f = self._registered_mesh()
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1)
        # Worker receives independent NumPy arrays only. Publication is on Qt.
        self._print_future = self._worker.submit(draft_print_model, v.copy(), f.copy(), self.wall_spin.value)
        self.print_btn.enabled = False
        self.print_label.setText("Đang làm rỗng IOS và kiểm toàn bộ lưới…")
        self._print_timer.start()

    def _finish_print(self):
        future = self._print_future
        if future is None or not future.done():
            return
        self._drop_print()
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            return
        try:
            model = future.result()
            self._publish_draft("PrintModel", model.vertices_lps, model.faces, (0.35, 0.76, 0.94))
            qc = getattr(model, "readiness_qc", None)
            qc_status = qc.overall_status if qc is not None else "UNKNOWN"
            failed_checks = tuple(qc.failed_checks) if qc is not None else ()
            preset_source = getattr(model, "readiness_preset_source", None) or "unknown"
            node = self._draft_nodes.get("PrintModel")
            if node is not None and getattr(node, "SetAttribute", None) is not None:
                node.SetAttribute("ImplantVN.PrintReadinessStatus", str(qc_status))
                node.SetAttribute("ImplantVN.PresetSource", str(preset_source))
        except Exception as exc:
            self._drop_print()
            self._show(f"Từ chối mẫu in · {exc}", _ERR_STYLE)
            return
        self.last_print = model
        t = model.topology
        qc_detail = f" (lỗi: {', '.join(failed_checks)})" if failed_checks else ""
        qc_summary = (
            f" QC in rỗng: {qc_status}{qc_detail} · "
            f"nguồn {preset_source} · cần bác sĩ xác nhận={bool(model.requires_doctor_confirmation)}."
        )
        if self.print_label is not None:
            self.print_label.setText(
                f"ESTIMATED · Euler {t.euler_characteristic} · {t.n_components} mảnh · "
                f"{model.self_intersections} tự giao · {t.surface_area:.1f} mm² · {t.signed_volume:.1f} mm³. "
                f"Thành yêu cầu {model.wall_mm:.2f} mm, nhỏ nhất lấy mẫu {model.min_wall_mm:.3f} mm. "
                f"Lỗ thoát Ø{2*model.drain_radius_mm:.2f} mm. Đã bỏ {model.removed_scan_faces} mặt IOS, "
                "chiếu mặt nhai và lấp vùng lẹm. Chỉ xem nháp." + qc_summary
            )
        if qc_status != "PASS":
            self._show(
                f"QC mẫu in {qc_status}{qc_detail} · nguồn {preset_source} · ESTIMATED · chỉ xem nháp, cần bác sĩ xác nhận.",
                _ERR_STYLE,
            )
        else:
            warning = "Thành lấy mẫu mỏng hơn yêu cầu. " if model.min_wall_mm < model.wall_mm else ""
            self._show(
                warning + f"Mẫu in · QC {qc_status} · nguồn {preset_source} · ESTIMATED · cần bác sĩ xác nhận.",
                _WARN_STYLE,
            )

    def _remove_draft(self, key):
        node = self._draft_nodes.pop(key, None)
        if node is not None and node.GetScene() is not None:
            scene, display = node.GetScene(), node.GetDisplayNode()
            scene.RemoveNode(node)
            if display is not None and display.GetScene() is not None:
                scene.RemoveNode(display)

    def _drop_crown(self, *_args):
        self._remove_draft("CrownContact")
        self.last_collision = None
        self.last_ci_ratio_qc = None
        self.last_ci_ratio_diagnostics = None
        self.ci_ratio_qc_error = None
        if self._print_timer is not None:
            self.collision_label.clear()
        if self.ci_ratio_label is not None:
            self.ci_ratio_label.clear()

    def _drop_print(self, *_args):
        if self._print_timer is not None:
            self._print_timer.stop()
            self.print_btn.enabled = True
            self.print_label.clear()
        if self._print_future is not None:
            self._print_future.cancel()
            self._print_future = None
        self._remove_draft("PrintModel")
        self.last_print = None

    def _drop_custom_abutment_qc(self, *_args) -> None:
        self.last_custom_abutment_qc = None
        self.last_custom_abutment_diagnostics = None
        self.custom_abutment_qc_error = None
        if self.custom_abutment_qc_label is not None:
            self.custom_abutment_qc_label.clear()

    def _registered_ios_gingival_mesh(self) -> Optional[tuple]:
        from ..logic.guide_export_step import mesh_from_model_node

        model = self._ios_provider() if self._ios_provider is not None else None
        if model is None or registered_ios_key(model) is None or model.GetScene() is None:
            return None
        return mesh_from_model_node(model)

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

    def _margin_surface_mesh(self):
        if getattr(self.session, "current_step", None) != 6:
            raise ProstheticStepError("Chỉ xem trước vòng margin ở Bước 6")
        prep_combo = self.combos.get("Mesh trụ mài (model)")
        prep_node = prep_combo.currentNode() if prep_combo is not None else None
        if prep_node is not None:
            return extract_mesh_from_model_node(prep_node)
        return self._registered_mesh()

    def _stop_margin_timer(self) -> None:
        self._margin_timer_gen += 1
        self._margin_pending_sync = False
        timer, self._margin_timer = self._margin_timer, None
        if timer is not None:
            try:
                timer.stop()
            finally:
                delete_later = getattr(timer, "deleteLater", None)
                if callable(delete_later):
                    delete_later()

    def _schedule_margin_sync(self) -> None:
        self._stop_margin_timer()
        self._margin_pending_sync = True
        factory = self._margin_timer_factory
        if factory is None:
            self._on_margin_timer_timeout(self._margin_timer_gen)
            return
        generation = self._margin_timer_gen
        timer = self._margin_timer = factory()
        timer.setSingleShot(True)
        timer.timeout.connect(partial(self._on_margin_timer_timeout, generation))
        timer.start(self._margin_debounce_ms)

    def _on_margin_timer_timeout(self, generation: int) -> None:
        if generation != self._margin_timer_gen or not self._margin_pending_sync:
            return
        self._stop_margin_timer()
        if self._margin_dragging or self._margin_control_node is None:
            return
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            self._drop_margin_preview()
            return
        self._run_margin_sync()

    def _watch_margin(self, node: Any) -> None:
        self._unwatch_margin()
        self._margin_control_node = node
        if node is None:
            return
        seen: list = []
        for attr in _MARGIN_NODE_EVENTS:
            event = getattr(node, attr, None)
            if event is not None and event not in seen:
                seen.append(event)
                cb = partial(self._on_margin_node_event, attr)
                self._margin_observers.append((node, node.AddObserver(event, cb)))

    def _unwatch_margin(self) -> None:
        self._margin_dragging = False
        self._stop_margin_timer()
        for node, tag in self._margin_observers:
            node.RemoveObserver(tag)
        self._margin_observers.clear()
        self._margin_last_pts_key = None

    def _remove_margin_preview_node(self) -> None:
        node = self._margin_preview_node
        self._margin_preview_node = None
        if node is not None and node.GetScene() is not None:
            scene = node.GetScene()
            display = node.GetDisplayNode() if getattr(node, "GetDisplayNode", None) is not None else None
            scene.RemoveNode(node)
            if display is not None and display.GetScene() is not None:
                scene.RemoveNode(display)

    def _drop_margin_preview(self, *, remove_owned_control: bool = False) -> None:
        self._unwatch_margin()
        self._remove_margin_preview_node()
        if remove_owned_control:
            ctrl = self._margin_owned_control_node
            self._margin_owned_control_node = None
            if ctrl is not None and ctrl.GetScene() is not None:
                scene = ctrl.GetScene()
                display = ctrl.GetDisplayNode() if getattr(ctrl, "GetDisplayNode", None) is not None else None
                scene.RemoveNode(ctrl)
                if display is not None and display.GetScene() is not None:
                    scene.RemoveNode(display)
        self._margin_control_node = None
        self.last_margin_preview = None
        self.presenter.state.margin_preview = None
        if self.margin_preview_label is not None:
            self.margin_preview_label.clear()

    def _sync_margin_preview(self, *, force: bool = False) -> Optional[MarginPreviewResult]:
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            self._drop_margin_preview()
            return None
        ctrl = self._margin_control_node
        if ctrl is None:
            return None
        if int(ctrl.GetNumberOfControlPoints()) < 3:
            self._remove_margin_preview_node()
            self.last_margin_preview = None
            self.presenter.state.margin_preview = None
            self._margin_last_pts_key = None
            if self.margin_preview_label is not None:
                self.margin_preview_label.setText("Đặt ít nhất 3 mốc trên mặt IOS/trụ mài để xem trước vòng margin K21.")
            return None
        pts_lps = extract_points_from_markups(ctrl, min_points=3)
        pts_key = pts_lps.tobytes()
        if not force and pts_key == self._margin_last_pts_key and self._margin_preview_node is not None:
            return self.last_margin_preview
        v, f = self._margin_surface_mesh()
        res = self.presenter.preview_margin_curve(pts_lps, vertices=v, faces=f)
        preview = publish_closed_curve(
            res.curve_points_lps,
            name="ImplantVN_MarginPreview_DRAFT",
            color_rgb=_COLOR_MARGIN,
            node=self._margin_preview_node,
            save_with_scene=False,
        )
        if getattr(preview, "SetLocked", None) is not None:
            preview.SetLocked(True)
        self._margin_preview_node = preview
        self._margin_last_pts_key = pts_key
        self.last_margin_preview = res
        summary = (
            f"ESTIMATED · vòng margin K21 ({len(res.vertex_ids)} đỉnh, chu vi {res.total_length_mm:.2f} mm"
            + (f", CẢNH BÁO mặt gấp gắt {res.max_dihedral_deg:.1f}°" if res.steep_surface_warning else "")
            + ") · kéo mốc để cập nhật trực tiếp."
        )
        if self.margin_preview_label is not None:
            self.margin_preview_label.setText(summary)
        self._show(summary, _WARN_STYLE if res.steep_surface_warning else _OK_STYLE)
        return res

    def _run_margin_sync(self, *, force: bool = False) -> Optional[MarginPreviewResult]:
        if self._updating_margin_preview:
            return self.last_margin_preview
        self._updating_margin_preview = True
        try:
            return self._sync_margin_preview(force=force)
        except ProstheticStepError as exc:
            self._remove_margin_preview_node()
            self.last_margin_preview = None
            self._margin_last_pts_key = None
            self._show(f"Lỗi xem trước margin (fail closed): {exc}", _ERR_STYLE)
            return None
        except Exception as exc:  # noqa: BLE001
            self._remove_margin_preview_node()
            self.last_margin_preview = None
            self._margin_last_pts_key = None
            self._show(f"Lỗi không mong đợi khi xem trước margin: {type(exc).__name__}: {exc}", _ERR_STYLE)
            return None
        finally:
            self._updating_margin_preview = False

    def flush_margin_preview(self, *, force: bool = False) -> Optional[MarginPreviewResult]:
        """Cập nhật vòng margin đồng bộ ngay lập tức (dùng cho headless/unit-test hoặc chốt sau kéo)."""
        self._margin_dragging = False
        self._stop_margin_timer()
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            self._drop_margin_preview()
            return None
        return self._run_margin_sync(force=force)

    def _on_margin_node_event(self, event_name: str, *_args: Any) -> None:
        if self._updating_margin_preview:
            return
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            self._drop_margin_preview()
            return
        if event_name == "PointStartInteractionEvent":
            self._margin_dragging = True
            self._stop_margin_timer()
            if self.margin_preview_label is not None:
                self.margin_preview_label.setText("Đang kéo mốc margin… thả chuột để tính lại vòng K21.")
            return
        if event_name == "PointEndInteractionEvent":
            self._margin_dragging = False
            self._stop_margin_timer()
            self._run_margin_sync()
            return
        if self._margin_dragging:
            self._margin_pending_sync = True
            return
        if self._margin_timer_factory is not None:
            self._schedule_margin_sync()
            return
        self._run_margin_sync()

    def _on_margin_control_changed(self, *_args: Any) -> None:
        self._on_margin_node_event("PointModifiedEvent", *_args)

    def _on_margin_preview(self) -> None:
        self.refresh()
        if getattr(self.session, "current_step", None) != 6:
            raise ProstheticStepError("Chỉ xem trước vòng margin ở Bước 6")
        combo = self.combos.get("Điểm margin (markups, theo thứ tự quanh vòng)")
        ctrl = combo.currentNode() if combo is not None else self._margin_control_node
        if ctrl is None:
            try:
                import slicer  # type: ignore
            except Exception as exc:  # noqa: BLE001
                raise ProstheticStepError(f"Cần chọn node markups margin hoặc runtime Slicer: {exc}") from exc
            ctrl = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", "ImplantVN_MarginControl_DRAFT")
            if getattr(ctrl, "SetSaveWithScene", None) is not None:
                ctrl.SetSaveWithScene(False)
            if getattr(ctrl, "SetAttribute", None) is not None:
                ctrl.SetAttribute("ImplantVN.Provenance", PROSTHETIC_LABELS_VI)
            self._margin_owned_control_node = ctrl
            if combo is not None and getattr(combo, "setCurrentNode", None) is not None:
                combo.setCurrentNode(ctrl)
        self._margin_surface_mesh()
        self._watch_margin(ctrl)
        self._updating_margin_preview = True
        try:
            self._sync_margin_preview(force=True)
        finally:
            self._updating_margin_preview = False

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
        self._drop_custom_abutment_qc()
        self.refresh()
        crown = self._selected("Mão ngoài (model kín)")
        tibase = self._selected("Ti-base (model kín)")
        manual_axis = self._selected("Trục (đường 2 điểm: gốc → hướng +)")
        auto = self.session.demo_mode and self.session.is_real_case() and any(
            node is None for node in (crown, tibase, manual_axis)
        )
        pose = None
        cached_gingival_mesh = None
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
                vertices, faces = mesh_from_model_node(model)
                if registered_ios_key(model) is not None and model.GetScene() is not None:
                    cached_gingival_mesh = (vertices, faces)
                # FDI mặc định chỉ chọn dạng mão ảo minh họa, không ghi nhận vị trí mất răng.
                site = self.session.real_fdi_confirmed or (46 if self.session.demo_bundle.pathway == "mandible" else 16)
                draft_crown, draft_base = draft_tibase_inputs(vertices, pose, site_fdi=site)
            cv, cf = draft_crown if crown is None else extract_mesh_from_model_node(crown)
            tv, tf = draft_base if tibase is None else extract_mesh_from_model_node(tibase)
        else:
            cv, cf = extract_mesh_from_model_node(crown)
            tv, tf = extract_mesh_from_model_node(tibase)
            self._load_common()
        use_emergence = bool(self.emergence_check.isChecked()) if self.emergence_check is not None else False
        tibase_diam = None
        if use_emergence:
            pose_ep = self.session.current_real_pose() if getattr(self.session, "current_real_pose", None) else None
            if pose_ep is not None and getattr(pose_ep, "diameter_mm", None):
                tibase_diam = float(pose_ep.diameter_mm)
            else:
                import numpy as np

                # Ước lượng đường kính từ mesh Ti-base quanh trục cục bộ khi người dùng bật vát 45° thủ công
                ax_l = self.presenter.state.axis_lps
                org_l = self.presenter.state.axis_origin_lps
                rel_tb = tv - org_l
                rad_tb = np.linalg.norm(rel_tb - np.outer(rel_tb @ ax_l, ax_l), axis=1)
                tibase_diam = float(2.0 * np.max(rad_tb))
        res = self.presenter.build_crown_tibase(
            cv, cf, tv, tf, cement_spacer_mm=self.cement_spin.value, screw_channel_enabled=self.channel_check.isChecked(),
            screw_channel_diameter_mm=self.channel_d_spin.value, min_thickness_mm=self.min_thk_spin.value,
            chimney_reach=self.reach_combo.currentData, backend=self.backend_combo.currentData,
            tibase_diameter_mm=tibase_diam)
        node = publish_mesh(res.vertices_lps, res.faces, name="ImplantVN_CrownOnTiBase_DRAFT", color_rgb=_COLOR_CROWN)
        node.SetAttribute("ImplantVN.Provenance", PROSTHETIC_LABELS_VI)
        if auto:
            node.SetSaveWithScene(False)
            self._watch_ios()
        elif not self._draft_nodes and self._print_future is None:
            self._unwatch_ios()
        if self._tibase_node is not None and self._tibase_node.GetScene() is not None:
            self._tibase_node.GetScene().RemoveNode(self._tibase_node)
        self._tibase_node = node
        self._tibase_auto = bool(auto)

        # #198: Custom Ti-base / hybrid abutment QC (registered IOS only, nominal cuff, fail closed).
        rg = getattr(getattr(self.session, "gate", None), "graph", None)
        live_rg = rg if type(rg) is _REVIEW_GRAPH_CLS else None
        raw_fdi = getattr(self.session, "real_fdi_confirmed", None)
        if type(raw_fdi) is int and raw_fdi in _VALID_PERMANENT_FDI:
            qc_site_fdi: Optional[int] = raw_fdi
            qc_fdi_confirmed = True
        else:
            qc_site_fdi = None
            qc_fdi_confirmed = False

        manual_axis_origin = (manual_axis is not None) or (pose is None)
        if not manual_axis_origin and pose is not None and getattr(pose, "diameter_mm", None):
            qc_platform_diameter: Optional[float] = float(pose.diameter_mm)
        else:
            qc_platform_diameter = None

        axis_coronal = getattr(self.presenter.state, "axis_lps", None)
        axis_origin = getattr(self.presenter.state, "axis_origin_lps", None)
        gingival_mesh = cached_gingival_mesh
        gingival_extract_failed = False
        if gingival_mesh is None:
            try:
                gingival_mesh = self._registered_ios_gingival_mesh()
            except Exception:  # noqa: BLE001 - fail-closed QC must never discard _tibase_node
                gingival_mesh = None
                gingival_extract_failed = True

        if gingival_mesh is None and not gingival_extract_failed:
            self.last_custom_abutment_qc = None
            self.last_custom_abutment_diagnostics = None
            self.custom_abutment_qc_error = "QC_UNAVAILABLE"
            abt_txt = format_custom_abutment_qc_status(None, error_code="MISSING_REGISTERED_IOS")
            abt_status = "UNKNOWN"
            abt_src = "unknown"
        elif gingival_mesh is None or axis_coronal is None or axis_origin is None:
            self.last_custom_abutment_qc = None
            self.last_custom_abutment_diagnostics = None
            self.custom_abutment_qc_error = "QC_UNAVAILABLE"
            abt_txt = format_custom_abutment_qc_status(None, error_code="QC_UNAVAILABLE")
            abt_status = "UNKNOWN"
            abt_src = "unknown"
        else:
            try:
                screw_enabled = bool(self.channel_check.isChecked()) if self.channel_check is not None else False
                screw_diam = (
                    float(self.channel_d_spin.value)
                    if (screw_enabled and self.channel_d_spin is not None)
                    else None
                )
                abt_bundle = evaluate_draft_custom_abutment_qc(
                    platform_center_lps=axis_origin,
                    axis_apical_to_coronal_lps=axis_coronal,
                    tibase_vertices_lps=tv,
                    gingival_vertices_lps=gingival_mesh[0],
                    gingival_faces=gingival_mesh[1],
                    platform_diameter_mm=qc_platform_diameter,
                    screw_channel_enabled=screw_enabled,
                    screw_channel_diameter_mm=screw_diam,
                    site_fdi=qc_site_fdi,
                    fdi_confirmed=qc_fdi_confirmed,
                    manual_axis_origin=manual_axis_origin,
                    preset_path=self._custom_abutment_qc_preset_path,
                    review_graph=live_rg,
                )
                abt_txt = format_custom_abutment_qc_status(abt_bundle)
                abt_status = abt_bundle["diagnostics"]["status"]
                abt_src = abt_bundle["preset_source"]
                self.last_custom_abutment_qc = abt_bundle["qc"]
                self.last_custom_abutment_diagnostics = abt_bundle["diagnostics"]
                self.custom_abutment_qc_error = None
            except Exception:  # noqa: BLE001 - fail-closed QC must never discard _tibase_node or echo raw exception
                self.last_custom_abutment_qc = None
                self.last_custom_abutment_diagnostics = None
                self.custom_abutment_qc_error = "QC_UNAVAILABLE"
                abt_txt = format_custom_abutment_qc_status(None, error_code="QC_UNAVAILABLE")
                abt_status = "UNKNOWN"
                abt_src = "unknown"

        if callable(getattr(node, "SetAttribute", None)):
            try:
                node.SetAttribute("ImplantVN.CustomAbutmentQCStatus", str(abt_status))
                node.SetAttribute("ImplantVN.CustomAbutmentPresetSource", str(abt_src))
            except Exception:  # noqa: BLE001 - MRML metadata failure must not abort Step 6 draft or lose QC state
                pass
        if self.custom_abutment_qc_label is not None:
            self.custom_abutment_qc_label.setText(abt_txt)
        qc_note = f" QC trụ Ti-base: {abt_status}."
        if res.warnings:
            self._show("Đã tạo mão trên Ti-base (nháp). CÓ CẢNH BÁO — xem bên dưới." + qc_note, _WARN_STYLE)
        elif abt_status == "FAIL":
            self._show("Đã tạo mão trên Ti-base (nháp)." + qc_note, _ERR_STYLE)
        else:
            self._show("Đã tạo mão trên Ti-base (nháp)." + qc_note, _WARN_STYLE)

    def _show(self, text: str, style: str) -> None:
        if self.status_label is not None:
            self.status_label.setText(text)
            self.status_label.setStyleSheet(style)
        if self.report_text is not None:
            self.report_text.setPlainText("\n".join(self.presenter.status_lines_vi()))

    def _input_key(self) -> tuple:
        # Các bản nháp mới phụ thuộc IOS cả trong chế độ kiểm định.
        key = (_Identity(self.session.demo_bundle), self.session.demo_mode)
        model = self._ios_provider() if self._ios_provider else None
        return key + (self.session.current_real_pose(), self.session.real_fdi_confirmed, registered_ios_key(model))

    def _watch_ios(self) -> None:
        model = self._ios_provider() if self._ios_provider else None
        if model is not None and self._ios_observers and all(m is model for m, _ in self._ios_observers):
            return
        self._unwatch_ios()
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
        self._drop_crown()
        self._drop_print()
        self._drop_custom_abutment_qc()
        self._drop_margin_preview(remove_owned_control=True)
        if self._worker is not None:
            self._worker.shutdown(wait=False, cancel_futures=True)
            self._worker = None
        self._unwatch_ios()
        for node in self._nodes + [self._tibase_node]:
            if node is not None and node.GetScene() is not None:
                node.GetScene().RemoveNode(node)
        self._nodes.clear()
        self._tibase_node = None
        self._tibase_auto = False
        self.presenter = ProstheticStepPresenter()
        if self.status_label is not None:
            self.status_label.setText("")

    def refresh(self) -> None:
        previous, self._inputs = self._inputs, self._input_key()
        changed = previous != self._inputs
        keep_auto_tibase_watch = (
            bool(getattr(self.session, "demo_mode", False))
            and self._tibase_node is not None
            and bool(getattr(self, "_tibase_auto", False))
        )
        leaving_step = getattr(self.session, "current_step", 6) != 6
        # Trong kiểm định, dữ liệu chọn tay chỉ gắn với ca và chế độ.
        if changed and (self.session.demo_mode or previous[:2] != self._inputs[:2]):
            self.dispose()
        elif changed or (
            leaving_step
            and (
                self._draft_nodes
                or self._print_future is not None
                or self.last_ci_ratio_qc is not None
                or self.last_ci_ratio_diagnostics is not None
                or self.ci_ratio_qc_error is not None
                or self.last_custom_abutment_qc is not None
                or self.last_custom_abutment_diagnostics is not None
                or self.custom_abutment_qc_error is not None
                or self._margin_observers
                or self._margin_preview_node is not None
                or self._margin_timer is not None
                or self._margin_pending_sync
                or self._margin_dragging
                or (self._ios_observers and not keep_auto_tibase_watch)
            )
        ):
            self._drop_crown()
            self._drop_print()
            self._drop_custom_abutment_qc()
            self._drop_margin_preview()
            if not keep_auto_tibase_watch:
                self._unwatch_ios()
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
