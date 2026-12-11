"""Vietnamese 9-step workflow UI shell for 3D Slicer >= 5.8 (pure presentation).

Strictly zero geometry, decision, or cost calculations in this module:
all state transitions, gate checks, coordinate conversions, and layer rules
are delegated to ``logic.shell_logic.ShellSession`` and ``ivn.*``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import ctk  # type: ignore
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    ctk = None  # type: ignore
    qt = None  # type: ignore
    _HAS_QT = False

from ..decision_panel import DecisionPanelPlaceholder
from ..logic.demo_case import DEMO_DISCLAIMER_VI
from ..logic.real_sample import REAL_CASE_KEYS, REAL_COMBO_LABELS, real_samples_available
from ..logic.layers import AUGMENTATION_DISCLAIMER_VI, LAYER_SPECS
from ..logic.shell_logic import ShellSession
from ..logic.workflow_gate import CLINICAL_DISCLAIMER_VI, STEPS
from .implant_edit import ImplantEditPanel
from .guide_window_panel import GuideWindowPanel
from .ios_close_panel import IOSClosePanel


ACTOR_REQUIRED_MESSAGE_VI = "Chưa xác định được người duyệt tại máy — không gọi cổng duyệt."
# Huy 11/12: bỏ ô nhập mã bác sĩ. Người duyệt = người đang ngồi máy (mã cố định trong config/reviewers.json);
# cổng duyệt tay từng bước giữ nguyên (người dùng vẫn phải tự bấm Duyệt), AI/agent vẫn bị chặn trong gate.
LOCAL_CLINICIAN_ID = "BAC-SI-TAI-MAY"


class ImplantVNShellView:
    """Builds and refreshes the Vietnamese 9-step UI + mode toggle + 10-layer panel."""

    DEMO_STEPS = (1, 3, 4, 5, 6, 7, 9)

    def __init__(
        self,
        session: ShellSession,
        parent: Any = None,
        demo_loader: Optional[Callable[[str], Any]] = None,
        scene_loader: Optional[Callable[[Any], Any]] = None,
        scene_sync: Optional[Callable[[Any], None]] = None,
    ) -> None:
        self.session = session
        self._scene_loader = scene_loader  # A11-09: dựng cảnh MRML cho bundle khi mở phiên
        self._scene_sync = scene_sync
        self.session_adapter: Any = None
        self.session_panel: Any = None
        self.session_bundle_dir_provider: Optional[Callable[[Any], Path]] = None
        self.parent = parent
        self.demo_loader = demo_loader
        self._demo_case_combo: Any = None
        self._demo_warning_label: Any = None
        self._demo_texts: Dict[int, Any] = {}
        self._syncing_step_buttons = False
        self.root_widget: Any = None
        self.decision_panel = DecisionPanelPlaceholder()
        self._step_buttons: Dict[int, Any] = {}
        self._step_stack: Any = None
        self._mode_combo: Any = None
        self._clinician_input: Any = None
        self._banner_label: Any = None
        self._status_label: Any = None
        self._next_step_label: Any = None
        self._real_fdi_box: Any = None
        self._real_fdi_label: Any = None
        self._real_fdi_combo: Any = None
        self._real_fdi_btn: Any = None
        self._audit_text: Any = None
        self._layer_checkboxes: Dict[str, Any] = {}
        self._layer_sliders: Dict[str, Any] = {}
        self._edit_controls: List[Any] = []
        self._aug_phase_combo: Any = None
        self._margin_status_label: Any = None
        self.implant_edit_panel: Optional[ImplantEditPanel] = None
        self.guide_window_panel: Any = None
        self.canal_panel: Any = None  # A10-03
        self.reg_panel: Any = None  # A10-05
        self.sinus_panel: Any = None  # A10-08
        self.xnav_export_button: Any = None  # A11-12
        self.guide_export_panel: Any = None  # A10-06
        self.reslice_measure_panel: Any = None  # A10-02
        self.ios_close_panel: Optional[IOSClosePanel] = None

        if _HAS_QT:
            self._build_ui()
            self.refresh()

    def _build_ui(self) -> None:
        root = qt.QWidget(self.parent)
        main_layout = qt.QVBoxLayout(root)

        # 1. Fixed clinical disclaimer & mode bar
        self._banner_label = qt.QLabel(CLINICAL_DISCLAIMER_VI)
        self._banner_label.setStyleSheet(
            "background-color: #7c2d12; color: #ffffff; font-weight: bold; padding: 6px;"
        )
        self._banner_label.setWordWrap(True)
        main_layout.addWidget(self._banner_label)

        # Cảnh báo phantom: luôn hiển thị, kể cả khi chưa nạp ca.
        self._demo_warning_label = qt.QLabel(DEMO_DISCLAIMER_VI)
        self._demo_warning_label.setStyleSheet(
            "background-color: #b91c1c; color: #ffffff; font-weight: bold; padding: 4px;"
        )
        main_layout.addWidget(self._demo_warning_label)

        demo_bar = qt.QHBoxLayout()
        self._demo_case_combo = qt.QComboBox()
        self._demo_case_combo.addItem("R46 (hàm dưới, ống thần kinh)", "r46")
        self._demo_case_combo.addItem("R16 (hàm trên, xoang)", "r16")
        if real_samples_available():
            for rkey in REAL_CASE_KEYS:
                self._demo_case_combo.addItem(REAL_COMBO_LABELS[rkey], rkey)
        demo_btn = qt.QPushButton("Nạp ca demo (phantom R46/R16)")
        demo_btn.clicked.connect(lambda _c=False: self._on_load_demo())
        demo_bar.addWidget(self._demo_case_combo)
        demo_bar.addWidget(demo_btn)
        main_layout.addLayout(demo_bar)
        self._build_session_panel(main_layout)  # A11-09: Lưu/Mở phiên + Hoàn tác/Làm lại CAD (mọi bước)

        top_bar = qt.QHBoxLayout()
        top_bar.addWidget(qt.QLabel("Chế độ:"))
        self._mode_combo = qt.QComboBox()
        self._mode_combo.addItem("Chế độ Bác sĩ", "clinician")
        self._mode_combo.addItem("Chế độ Tư vấn Bệnh nhân", "patient_consultation")
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top_bar.addWidget(self._mode_combo)
        main_layout.addLayout(top_bar)

        self._status_label = qt.QLabel("")
        self._status_label.setWordWrap(True)
        main_layout.addWidget(self._status_label)

        # 2. 9-step workflow collapsible section
        steps_box = ctk.ctkCollapsibleButton()
        steps_box.text = "Quy trình lâm sàng 9 bước (F01–F14)"
        steps_layout = qt.QHBoxLayout(steps_box)

        nav_col = qt.QVBoxLayout()
        for step in STEPS:
            btn = qt.QPushButton(f"{step.index}. {step.title_vi}")
            btn.setCheckable(True)
            # toggled (không phải clicked): AXPress/bàn phím/trình đọc màn hình chỉ gọi toggle().
            btn.toggled.connect(lambda checked, idx=step.index: self._on_step_toggled(idx, checked))
            nav_col.addWidget(btn)
            self._step_buttons[step.index] = btn
        self._next_step_label = qt.QLabel("")
        self._next_step_label.setWordWrap(True)
        nav_col.addWidget(self._next_step_label)
        nav_col.addStretch(1)
        steps_layout.addLayout(nav_col, 1)

        self._step_stack = qt.QStackedWidget()
        for step in STEPS:
            page = self._build_step_page(step)
            self._step_stack.addWidget(page)
        steps_layout.addWidget(self._step_stack, 2)
        main_layout.addWidget(steps_box)

        # 3. 10 anatomical & planning layers collapsible section
        layers_box = ctk.ctkCollapsibleButton()
        layers_box.text = "10 lớp hiển thị 3D/MPR & Trước/Sau ghép xương"
        layers_box.collapsed = True
        layers_layout = qt.QVBoxLayout(layers_box)

        self._margin_status_label = qt.QLabel("")
        self._margin_status_label.setWordWrap(True)
        layers_layout.addWidget(self._margin_status_label)

        aug_bar = qt.QHBoxLayout()
        aug_bar.addWidget(qt.QLabel("Mô phỏng ghép xương:"))
        self._aug_phase_combo = qt.QComboBox()
        self._aug_phase_combo.addItem("Sau ghép (After)", "after")
        self._aug_phase_combo.addItem("Trước ghép (Before)", "before")
        self._aug_phase_combo.currentIndexChanged.connect(self._on_aug_phase_changed)
        aug_bar.addWidget(self._aug_phase_combo)
        layers_layout.addLayout(aug_bar)

        aug_note = qt.QLabel(AUGMENTATION_DISCLAIMER_VI)
        aug_note.setWordWrap(True)
        layers_layout.addWidget(aug_note)

        for spec in LAYER_SPECS:
            row = qt.QHBoxLayout()
            cb = qt.QCheckBox(spec.title_vi)
            cb.setChecked(spec.default_visible)
            cb.toggled.connect(
                lambda checked, lid=spec.layer_id: self._on_layer_toggled(lid, checked)
            )
            slider = qt.QSlider(qt.Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(round(spec.default_opacity * 100)))
            slider.valueChanged.connect(
                lambda val, lid=spec.layer_id: self._on_layer_opacity(lid, val)
            )
            row.addWidget(cb, 2)
            row.addWidget(slider, 1)
            layers_layout.addLayout(row)
            self._layer_checkboxes[spec.layer_id] = cb
            self._layer_sliders[spec.layer_id] = slider
        main_layout.addWidget(layers_box)

        # 4. Audit trail collapsible section
        audit_box = ctk.ctkCollapsibleButton()
        audit_box.text = "Lịch sử phiên bản & Audit (ivn.review)"
        audit_box.collapsed = True
        audit_layout = qt.QVBoxLayout(audit_box)
        self._audit_text = qt.QPlainTextEdit()
        self._audit_text.setReadOnly(True)
        audit_layout.addWidget(self._audit_text)
        main_layout.addWidget(audit_box)

        main_layout.addStretch(1)
        self.root_widget = root

    def _build_step_page(self, step: Any) -> Any:
        page = qt.QWidget()
        layout = qt.QVBoxLayout(page)
        title = qt.QLabel(f"Bước {step.index}: {step.title_vi} ({', '.join(step.f_codes)})")
        title.setWordWrap(True)
        note = qt.QLabel(step.gate_note_vi)
        note.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(note)

        if step.index in self.DEMO_STEPS:
            text = qt.QPlainTextEdit()
            text.setReadOnly(True)
            text.setMinimumHeight(180)
            text.setPlainText(DEMO_DISCLAIMER_VI)
            layout.addWidget(text)
            self._demo_texts[step.index] = text
        if step.index == 2:
            self._build_real_fdi_box(layout)
        if step.index == 9:
            export_btn = qt.QPushButton("Xuất báo cáo PDF (qua cổng duyệt)")
            export_btn.clicked.connect(lambda _c=False: self._on_export_pdf())
            layout.addWidget(export_btn)
            self._edit_controls.append(export_btn)
            xnav_btn = qt.QPushButton("Xuất XNav (NGHIÊN CỨU)")  # A11-12 G02/G05: RESEARCH ONLY, qua cổng duyệt như PDF
            xnav_btn.clicked.connect(lambda _c=False: self._on_export_xnav())
            layout.addWidget(xnav_btn)
            self._edit_controls.append(xnav_btn)
            self.xnav_export_button = xnav_btn
        if step.index == 7:  # A10-01: chỉnh tay implant (panel riêng ở ui/implant_edit.py)
            self.implant_edit_panel = ImplantEditPanel(
                self.session, self._actor_id, self.refresh, on_commit=self._on_implant_commit
            )
            layout.addWidget(self.implant_edit_panel.widget)
            self.guide_window_panel = GuideWindowPanel(on_change=self._on_windows_changed)  # A11-05: cửa sổ máng + hốc bậc thang (nháp)
            layout.addWidget(self.guide_window_panel.widget)
            from .guide_export_panel import attach_guide_export_panel  # A10-06: luồng máng đầu-cuối -> STL (nháp)

            self.guide_export_panel = attach_guide_export_panel(layout, self.session)
        if step.index == 3:  # A10-03: sửa ống thần kinh hàm dưới (panel riêng ở ui/canal_panel.py)
            from .canal_panel import attach_canal_panel

            self.canal_panel = attach_canal_panel(layout, self.session, self._actor_id, self.refresh)
        if step.index == 3:  # A10-08: hạt giống xoang + ROI + RBH xem trước (ESTIMATED, đường hàm trên)
            from .sinus_panel import register_sinus_step

            self.sinus_panel = register_sinus_step(self.session, layout)
        if step.index == 5:  # A10-02/A10-04: MPR trục implant + đo xương thủ công
            from .reslice_measure_panel import attach_reslice_measure_panel

            from .real_seed_panel import RealSeedPanel  # A11-14: mốc L8 ca thật

            self.real_seed_panel = RealSeedPanel(self.session, self._actor_id, self.refresh)
            layout.addWidget(self.real_seed_panel.widget)
            self.reslice_measure_panel = attach_reslice_measure_panel(
                self, layout, pose_provider=lambda: self.session.real_seed if self.session.is_real_case() else None)
        if step.index == 4:  # A10-05/A11-02: đăng ký IOS-CBCT (QC chặn duyệt qua session.approval_blocker)
            from .reg_panel import attach_reg_panel

            self.reg_panel = attach_reg_panel(self, layout)
        if step.index == 4:  # A11-07: đóng lưới IOS hở (ESTIMATED)
            self.ios_close_panel = IOSClosePanel(self.session, self.refresh)
            layout.addWidget(self.ios_close_panel.widget)
        if step.index == 8 and self.decision_panel.widget is not None:
            layout.addWidget(self.decision_panel.widget)

        if step.index == 6:  # A11-06: phục hình (margin / đáy mão / mão trên Ti-base), panel riêng ở ui/prosthetic_panel.py
            from .prosthetic_panel import ProstheticPanel

            self.prosthetic_panel = ProstheticPanel(self.session, self._actor_id, self.refresh)
            layout.addWidget(self.prosthetic_panel.widget)

        btn_row = qt.QHBoxLayout()
        review_btn = qt.QPushButton("Bắt đầu rà soát")
        edit_btn = qt.QPushButton("Đánh dấu đã sửa")
        approve_btn = qt.QPushButton("Duyệt bước này")
        reject_btn = qt.QPushButton("Từ chối")

        review_btn.clicked.connect(lambda _c=False, idx=step.index: self._on_begin_review(idx))
        edit_btn.clicked.connect(lambda _c=False, idx=step.index: self._on_mark_edited(idx))
        approve_btn.clicked.connect(lambda _c=False, idx=step.index: self._on_approve_step(idx))
        reject_btn.clicked.connect(lambda _c=False, idx=step.index: self._on_reject_step(idx))

        for btn in (review_btn, edit_btn, approve_btn, reject_btn):
            btn_row.addWidget(btn)
            self._edit_controls.append(btn)

        layout.addLayout(btn_row)
        layout.addStretch(1)
        return page

    # --- A11-09: phiên ca + Hoàn tác/Làm lại (logic ở ui/session_adapter.py) ---------
    def _build_session_panel(self, layout: Any) -> None:
        from .session_adapter import ShellSessionAdapter, default_bundle_dir
        from .session_panel import attach_session_panel

        self.session_adapter = ShellSessionAdapter(
            self.session,
            editor_provider=lambda: self.implant_edit_panel.ensure_editor() if self.implant_edit_panel else None,
            window_step_provider=lambda: self.guide_window_panel._ensure_step() if self.guide_window_panel else None,
            actor_provider=self._actor_id,
            status=self._set_status,
            refresh=self.refresh,
            scene_loader=self._scene_loader,
            scene_sync=self._scene_sync,
            bundle_dir_provider=lambda b: (self.session_bundle_dir_provider or default_bundle_dir)(b),
            on_applied=self._refresh_cad_panels,
            on_installed=self._after_session_install,
        )
        self.session_panel = attach_session_panel(layout, self.session_adapter.panel)

    def _bind_session_case(self) -> None:
        if self.session_adapter is not None:
            self.session_adapter.bind_case()

    def _on_implant_commit(self, pose: Any) -> None:
        if self.session_adapter is not None:
            self.session_adapter.on_implant_commit(pose)

    def _on_windows_changed(self) -> None:
        if self.session_adapter is not None:
            self.session_adapter.on_windows_changed()

    def _refresh_cad_panels(self) -> None:
        if self.guide_window_panel is not None:
            self.guide_window_panel.refresh()
        if self.implant_edit_panel is not None:
            self.implant_edit_panel.refresh()

    def _after_session_install(self) -> None:
        self.decision_panel.clear()  # ca mở lại: bỏ bảng quyết định cũ
        if self._mode_combo is not None:
            self._mode_combo.blockSignals(True)
            self._mode_combo.setCurrentIndex(0)  # restore_shell_session đặt chế độ Bác sĩ
            self._mode_combo.blockSignals(False)

    def _build_real_fdi_box(self, layout: Any) -> None:
        """Ca thật: gợi ý AI + ô chọn FDI + nút xác nhận (ẩn khi không phải ca thật)."""
        box = qt.QWidget()
        v = qt.QVBoxLayout(box)
        self._real_fdi_label = qt.QLabel("")
        self._real_fdi_label.setWordWrap(True)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Vị trí mất răng FDI (ca thật):"))
        self._real_fdi_combo = qt.QComboBox()
        self._real_fdi_combo.addItem("-- Chọn mã FDI --", None)
        for q in (1, 2, 3, 4):
            for n in range(1, 9):
                self._real_fdi_combo.addItem(f"FDI {q}{n}", q * 10 + n)
        self._real_fdi_btn = qt.QPushButton("Xác nhận vị trí mất răng (ca thật)")
        self._real_fdi_btn.clicked.connect(lambda _c=False: self._on_confirm_real_fdi())
        row.addWidget(self._real_fdi_combo)
        row.addWidget(self._real_fdi_btn)
        v.addWidget(self._real_fdi_label)
        v.addLayout(row)
        box.setVisible(False)
        self._real_fdi_box = box
        layout.addWidget(box)

    def _on_confirm_real_fdi(self) -> None:
        actor = self._require_actor()
        if actor is None:
            return
        try:
            fdi = self.session.confirm_real_fdi(self._real_fdi_combo.currentData, actor)
            self._set_status(f"Bác sĩ {actor} đã xác nhận vị trí mất răng FDI {fdi} (gợi ý AI không tự có hiệu lực).")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _register_real_inputs(self) -> None:
        """A11-14: cho ShellSession biết mốc Bước 3 đã đặt (ống thần kinh, hạt giống xoang, mào xương) để tính khóa."""
        def canal() -> int:
            d = self.canal_panel.draft if self.canal_panel is not None else None
            return 0 if d is None else len(d.path.points)

        def sinus(kind: str) -> int:
            node = (getattr(self.sinus_panel, "_points", {}) or {}).get(kind) if self.sinus_panel is not None else None
            return 0 if node is None or node.GetScene() is None else int(node.GetNumberOfControlPoints() > 0)

        self.session.real_inputs.update(
            canal_points=canal, sinus_seed=lambda: sinus("seed"), crest_point=lambda: sinus("site"))

    def _actor_id(self) -> str:
        # Ô nhập mã đã bỏ; ``_clinician_input`` chỉ còn để test/script ghi đè người duyệt.
        if self._clinician_input is None:
            return LOCAL_CLINICIAN_ID
        return str(self._clinician_input.text).strip()

    def _require_actor(self) -> Optional[str]:
        """Trả mã bác sĩ nếu đã nhập; nếu trống thì báo hướng dẫn và trả None (không gọi gate)."""
        actor = self._actor_id()
        if not actor:
            self._set_status(ACTOR_REQUIRED_MESSAGE_VI)
            return None
        return actor

    def _step_open_or_explain(self, step_idx: int) -> bool:
        """True nếu bước đã mở khóa; nếu khóa thì nêu rõ bước còn chặn (trước khi gọi gate)."""
        if self.session.step_available(step_idx):
            return True
        self._set_status(self.session.locked_message(step_idx))
        self.refresh()
        return False

    def _set_status(self, message: str) -> None:
        if self._status_label is not None:
            self._status_label.setText(message)

    def select_demo_case(self, key: str) -> None:
        """Đặt ô chọn ca theo mã ca (``r46``/``r16``) mà không kích hoạt nạp."""
        combo = self._demo_case_combo
        if combo is None:
            return
        idx = combo.findData(key)
        if idx >= 0 and combo.currentIndex != idx:
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def load_selected_demo(self) -> None:
        """Hành vi của nút "Nạp ca demo" (dùng chung cho UI và script chụp ảnh)."""
        self._on_load_demo()

    def _loaded_disclaimer(self) -> str:
        bundle = self.session.demo_bundle
        return bundle.disclaimer_vi if bundle is not None else DEMO_DISCLAIMER_VI

    def _on_load_demo(self) -> None:
        if self.demo_loader is None or self._demo_case_combo is None:
            self._set_status("BLOCKED: chưa cấu hình trình nạp ca demo.")
            return
        key = self._demo_case_combo.currentData
        self._set_status(f"Đang nạp ca {str(key).upper()} (~10-20 giây)...")
        try:
            self.demo_loader(key)
            self.decision_panel.clear()  # ca mới: bỏ bảng quyết định của ca cũ
            self._bind_session_case()  # A11-09: lịch sử Hoàn tác mới cho ca vừa nạp
            self._set_status(
                f"Đã nạp ca {str(key).upper()} — {self._loaded_disclaimer()}. "
                "Mọi bước vẫn chờ bác sĩ rà soát và duyệt."
                + (" Các bước thiếu dữ liệu đang khóa (bấm bước để xem lý do)." if self.session.is_real_case() else "")
            )
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: không nạp được ca demo: {exc}")
        self.refresh()

    def _on_export_pdf(self) -> None:
        try:
            dest = Path.home() / "ImplantVN_demo_reports"
            out = self.session.export_demo_report(dest, self._actor_id())
            self._set_status(f"Đã xuất PDF: {out}")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")

    def _on_export_xnav(self) -> None:
        try:
            dest = Path.home() / "ImplantVN_demo_reports"
            out = self.session.export_xnav_research(dest, self._actor_id())
            folder = next(iter(out.values())).parent
            self._set_status(f"Đã xuất XNav NGHIÊN CỨU (RESEARCH ONLY, không dùng dẫn đường): {folder}")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")

    def _on_step_toggled(self, step_idx: int, checked: bool) -> None:
        """Chọn bước theo ``toggled``; không gọi đôi, không đệ quy, bấm lại nút đang chọn vẫn giữ chọn."""
        if self._syncing_step_buttons:
            return
        if not checked:
            # Bấm lại nút đang chọn làm nó tắt -> bật lại (không đổi bước).
            if step_idx == self.session.current_step:
                self._set_step_button_checked(step_idx, True)
            return
        if step_idx == self.session.current_step:
            return
        self._on_select_step(step_idx)

    def _set_step_button_checked(self, step_idx: int, checked: bool) -> None:
        btn = self._step_buttons.get(step_idx)
        if btn is None:
            return
        self._syncing_step_buttons = True
        try:
            btn.setChecked(checked)
        finally:
            self._syncing_step_buttons = False

    def _on_select_step(self, step_idx: int) -> None:
        if not self._step_open_or_explain(step_idx):
            return
        try:
            self.session.select_step(step_idx)
            if step_idx == 8:
                try:
                    self.session.bind_demo_decision_panel(self.decision_panel, self._actor_id())
                except Exception as bind_exc:  # noqa: BLE001
                    self._set_status(f"BLOCKED: không nối bảng quyết định: {bind_exc}")
                    self.refresh()
                    return
            if step_idx == 8 and not self._actor_id():
                self._set_status(ACTOR_REQUIRED_MESSAGE_VI)
            else:
                self._set_status(f"Đang mở Bước {step_idx}.")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_begin_review(self, step_idx: int) -> None:
        actor = self._require_actor()
        if actor is None or not self._step_open_or_explain(step_idx):
            return
        try:
            for aid in self.session.gate.step_artifacts(step_idx):
                self.session.gate.begin_review(aid, actor=actor)
            self._set_status(f"Bước {step_idx}: đang rà soát bởi {actor}.")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_mark_edited(self, step_idx: int) -> None:
        actor = self._require_actor()
        if actor is None or not self._step_open_or_explain(step_idx):
            return
        try:
            hit_all: List[str] = []
            for aid in self.session.gate.step_artifacts(step_idx):
                hit_all.extend(self.session.gate.mark_clinician_edited(aid, actor=actor))
            msg = f"Đã ghi nhận chỉnh sửa thủ công tại Bước {step_idx}."
            if hit_all:
                msg += f" Các mục downstream chuyển superseded: {', '.join(hit_all)}"
            self._set_status(msg)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_approve_step(self, step_idx: int) -> None:
        actor = self._require_actor()
        if actor is None or not self._step_open_or_explain(step_idx):
            return
        blocked = self.session.approval_blocker(step_idx)
        if not blocked and step_idx == 3 and self.canal_panel is not None:
            blocked = self.canal_panel.approval_blocker()
        if blocked:
            self._set_status("BLOCKED: " + blocked)
            return
        try:
            pre = self.session.step_precondition_message(step_idx)
            if pre is not None:
                self._set_status(pre)
                return
            self.session.gate.approve_step(step_idx, actor=actor)
            self._set_status(f"Bước {step_idx} đã được bác sĩ '{actor}' duyệt.")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_reject_step(self, step_idx: int) -> None:
        actor = self._require_actor()
        if actor is None or not self._step_open_or_explain(step_idx):
            return
        try:
            for aid in self.session.gate.step_artifacts(step_idx):
                self.session.gate.reject_step(aid, actor=actor)
            self._set_status(f"Bước {step_idx} bị từ chối bởi '{actor}'.")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_mode_changed(self, _index: int) -> None:
        if self._mode_combo is None:
            return
        mode = self._mode_combo.currentData
        try:
            self.session.switch_mode(mode)
            if mode == "patient_consultation":
                self._set_status("Chế độ Tư vấn Bệnh nhân (chỉ đọc, chỉ hiển thị dữ liệu đã duyệt).")
            else:
                self._set_status("Chế độ Bác sĩ (đầy đủ kiểm soát & chỉnh sửa).")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
            # Revert combo back to clinician fail-closed
            self._mode_combo.blockSignals(True)
            self._mode_combo.setCurrentIndex(0)
            self._mode_combo.blockSignals(False)
        self.refresh()

    def _on_aug_phase_changed(self, _index: int) -> None:
        if self._aug_phase_combo is None:
            return
        phase = self._aug_phase_combo.currentData
        disclaimer = self.session.layers.set_augmentation_phase(phase)
        self._set_status(disclaimer)
        self.refresh()

    def _on_layer_toggled(self, layer_id: str, checked: bool) -> None:
        try:
            self.session.layers.set_layer_visibility(layer_id, checked)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")
        self.refresh()

    def _on_layer_opacity(self, layer_id: str, value: int) -> None:
        try:
            self.session.layers.set_layer_opacity(layer_id, float(value) / 100.0)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"BLOCKED: {exc}")

    def dispose_panels(self) -> None:
        """Gỡ node MRML/observer của các panel bước (gọi từ cleanup của module)."""
        for name in ("sinus_panel", "reslice_measure_panel", "canal_panel"):
            panel = getattr(self, name, None)
            if panel is not None and hasattr(panel, "dispose"):
                try:
                    panel.dispose()
                except Exception:  # noqa: BLE001 - dọn dẹp không được làm hỏng việc đóng module
                    pass

    def refresh(self) -> None:
        """Synchronize UI buttons, read-only guards, layers, and audit log with state."""
        if not _HAS_QT:
            return

        is_patient = self.session.layers.mode == "patient_consultation"
        for ctrl in self._edit_controls:
            ctrl.setEnabled(not is_patient)
        self.decision_panel.set_read_only(is_patient)

        for status in self.session.gate.all_step_statuses():
            btn = self._step_buttons.get(status.index)
            if btn is None:
                continue
            lock_prefix = "🔓" if self.session.step_available(status.index) else "🔒"
            btn.setText(
                f"{lock_prefix} {status.index}. {status.title_vi} "
                f"[{status.state_label_vi}] {status.provenance_badge}"
            )
            btn.setEnabled(not is_patient)  # bước khóa vẫn bấm được để hiện lý do; select_step vẫn từ chối
            self._set_step_button_checked(status.index, status.index == self.session.current_step)

        if self._next_step_label is not None:
            self._next_step_label.setText(self.session.next_step_hint())
        if self._real_fdi_box is not None:
            bundle = self.session.demo_bundle
            real = bool(getattr(bundle, "fdi_suggestion", None)) and self.session.is_real_case()
            self._real_fdi_box.setVisible(real)
            if real:
                conf = self.session.real_fdi_confirmed
                self._real_fdi_label.setText(
                    "GỢI Ý AI: " + str(bundle.fdi_suggestion.get("evidence_vi", ""))
                    + (f" | Đã xác nhận: FDI {conf} bởi {self.session.real_fdi_confirmed_by}" if conf else " | Chưa xác nhận")
                )

        for idx, widget in self._demo_texts.items():
            lines = self.session.demo_step_lines(idx)
            widget.setPlainText("\n".join(lines) if lines else DEMO_DISCLAIMER_VI)
        if self._demo_warning_label is not None:
            bundle = self.session.demo_bundle
            self._demo_warning_label.setText(bundle.disclaimer_vi if bundle is not None else DEMO_DISCLAIMER_VI)
        self.session.sync_demo_scene()
        if self.session.demo_bundle is not None:
            self.select_demo_case(self.session.demo_bundle.case_key)

        if self._step_stack is not None:
            self._step_stack.setCurrentIndex(max(0, self.session.current_step - 1))

        if self.implant_edit_panel is not None:
            self.implant_edit_panel.refresh()
        self._register_real_inputs()
        if getattr(self, "real_seed_panel", None) is not None:
            self.real_seed_panel.refresh()
        if self.canal_panel is not None:
            self.canal_panel.refresh()
        if self.sinus_panel is not None:
            self.sinus_panel.refresh()
        if self.reslice_measure_panel is not None:  # sau panel sửa implant (theo A10-02)
            self.reslice_measure_panel.refresh()

        if self._margin_status_label is not None:
            margin = self.session.layers.safety_margin_mm
            if margin is None:
                self._margin_status_label.setText(
                    "Vùng an toàn (safety_margin): THAM_SO_MO — ẩn cho tới khi nạp config được duyệt."
                )
            else:
                self._margin_status_label.setText(
                    f"Vùng an toàn (safety_margin): {margin:.2f} mm ({self.session.layers.safety_margin_status})"
                )

        effective = self.session.effective_layers()
        for lid, state in effective.items():
            cb = self._layer_checkboxes.get(lid)
            slider = self._layer_sliders.get(lid)
            if cb is not None:
                cb.blockSignals(True)
                cb.setChecked(state.visible)
                cb.setEnabled(not is_patient or state.approved)
                cb.blockSignals(False)
            if slider is not None:
                slider.setEnabled(not is_patient)

        if self._audit_text is not None:
            lines = [
                f"{ev.get('t', '')} | {ev.get('artifact', '')} | "
                f"{ev.get('from')} -> {ev.get('to')} | by={ev.get('by')} | {ev.get('note', '')}"
                for ev in self.session.gate.graph.log
            ]
            self._audit_text.setPlainText("\n".join(lines))
