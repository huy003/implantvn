"""A10-01: panel Qt "Chỉnh tay implant" cho Bước 7 (thuần trình bày; số đo/quyết định ở logic.implant_edit).

Spin box vị trí platform / đỉnh (tip) / nghiêng trục, đường kính, chiều dài, hàng catalog; nút Hoàn tác và
"Khôi phục đề xuất AI"; kết quả PASS/FAIL/UNKNOWN tiếng Việt kèm số đo. Tay kéo 3D/MPR do
``logic.implant_edit.SlicerImplantScene`` (vtkMRMLTransformNode) cung cấp.
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional

try:
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.implant_edit import (
    FAIL,
    PASS,
    PlacementEditError,
    PlacementEditor,
    SlicerImplantScene,
    build_editor_for_session,
)

_VERDICT_STYLE = {
    PASS: "background-color: #166534; color: #ffffff; font-weight: bold; padding: 4px;",
    FAIL: "background-color: #b91c1c; color: #ffffff; font-weight: bold; padding: 4px;",
}
_UNKNOWN_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_COORD_RANGE = 5000.0


class ImplantEditPanel:
    """Widget chỉnh tay implant; tạo ``PlacementEditor`` lười khi ca phantom đã nạp."""

    def __init__(self, session: Any, actor_provider: Callable[[], str], shell_refresh: Callable[[], None],
                 on_commit: Optional[Callable[[Any], None]] = None) -> None:
        self.session = session
        self._on_commit = on_commit
        self._actor_provider = actor_provider
        self._shell_refresh = shell_refresh
        self._bundle_ref: Any = None
        self._syncing = False
        self.widget: Any = None
        self.editor: Optional[PlacementEditor] = None
        self.platform_spins: List[Any] = []
        self.tip_spins: List[Any] = []
        self.theta_spin: Any = None
        self.phi_spin: Any = None
        self.diameter_spin: Any = None
        self.length_spin: Any = None
        self.catalog_combo: Any = None
        self.undo_btn: Any = None
        self.restore_btn: Any = None
        self.handles_check: Any = None
        self.verdict_label: Any = None
        self.info_label: Any = None
        self.report_text: Any = None
        self.history_text: Any = None
        self._edit_widgets: List[Any] = []
        if _HAS_QT:
            self._build()

    # --- dựng UI ---------------------------------------------------------
    def _spin(self, lo: float, hi: float, step: float, decimals: int = 3, suffix: str = " mm") -> Any:
        sp = qt.QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setSuffix(suffix)
        sp.setKeyboardTracking(False)
        self._edit_widgets.append(sp)
        return sp

    def _build(self) -> None:
        box = qt.QGroupBox("Chỉnh tay implant (bác sĩ chỉnh tay) — kéo/xoay 3D && MPR hoặc nhập số")
        lay = qt.QVBoxLayout(box)
        self.info_label = qt.QLabel("")
        self.info_label.setWordWrap(True)
        lay.addWidget(self.info_label)

        self.handles_check = qt.QCheckBox("Hiện tay kéo/xoay (3D và lát cắt MPR)")
        self.handles_check.setChecked(True)
        self.handles_check.toggled.connect(self._on_handles_toggled)
        lay.addWidget(self.handles_check)

        grid = qt.QGridLayout()
        grid.addWidget(qt.QLabel("Platform LPS X/Y/Z"), 0, 0)
        grid.addWidget(qt.QLabel("Đỉnh (tip) LPS X/Y/Z"), 1, 0)
        for i in range(3):
            sp = self._spin(-_COORD_RANGE, _COORD_RANGE, 0.1)
            sp.valueChanged.connect(lambda _v, self=self: self._on_platform())
            self.platform_spins.append(sp)
            grid.addWidget(sp, 0, i + 1)
            tp = self._spin(-_COORD_RANGE, _COORD_RANGE, 0.1)
            tp.valueChanged.connect(lambda _v, self=self: self._on_tip())
            self.tip_spins.append(tp)
            grid.addWidget(tp, 1, i + 1)
        self.theta_spin = self._spin(0.0, 180.0, 0.5, 2, " °")
        self.phi_spin = self._spin(-180.0, 180.0, 1.0, 1, " °")
        self.theta_spin.valueChanged.connect(lambda _v: self._on_tilt())
        self.phi_spin.valueChanged.connect(lambda _v: self._on_tilt())
        grid.addWidget(qt.QLabel("Nghiêng trục / hướng nghiêng (so với đề xuất AI)"), 2, 0)
        grid.addWidget(self.theta_spin, 2, 1)
        grid.addWidget(self.phi_spin, 2, 2)
        self.diameter_spin = self._spin(0.1, 100.0, 0.1)
        self.length_spin = self._spin(0.1, 100.0, 0.5)
        self.diameter_spin.valueChanged.connect(lambda _v: self._on_size())
        self.length_spin.valueChanged.connect(lambda _v: self._on_size())
        grid.addWidget(qt.QLabel("Đường kính / Chiều dài"), 3, 0)
        grid.addWidget(self.diameter_spin, 3, 1)
        grid.addWidget(self.length_spin, 3, 2)
        self.catalog_combo = qt.QComboBox()
        self.catalog_combo.currentIndexChanged.connect(self._on_catalog)
        self._edit_widgets.append(self.catalog_combo)
        grid.addWidget(qt.QLabel("Chọn hàng catalog"), 4, 0)
        grid.addWidget(self.catalog_combo, 4, 1, 1, 3)
        lay.addLayout(grid)

        row = qt.QHBoxLayout()
        self.undo_btn = qt.QPushButton("Hoàn tác chỉnh sửa")
        self.restore_btn = qt.QPushButton("Khôi phục đề xuất AI")
        self.undo_btn.clicked.connect(lambda _c=False: self._on_undo())
        self.restore_btn.clicked.connect(lambda _c=False: self._on_restore())
        row.addWidget(self.undo_btn)
        row.addWidget(self.restore_btn)
        lay.addLayout(row)

        self.verdict_label = qt.QLabel("")
        self.verdict_label.setWordWrap(True)
        lay.addWidget(self.verdict_label)
        self.report_text = qt.QPlainTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(150)
        lay.addWidget(self.report_text)
        lay.addWidget(qt.QLabel("Lịch sử chỉnh tay (phiên bản):"))
        self.history_text = qt.QPlainTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setMaximumHeight(80)
        lay.addWidget(self.history_text)
        self.widget = box

    # --- editor ---------------------------------------------------------
    def _ensure_editor(self) -> Optional[PlacementEditor]:
        bundle = self.session.demo_bundle
        if bundle is not None and self.session.is_real_case():  # A11-14: ca thật chỉ chỉnh khi Bước 7 đủ dữ liệu
            if not self.session.step_available(7) or self.session.real_seed is None:
                if self.editor is not None:
                    self.session.drop_plan_edit()
                    self.editor = None
                self._error = ""
                return None
        elif bundle is None:
            return None
        if self.editor is not None and bundle is self._bundle_ref and self.session.plan_edit is self.editor:
            return self.editor
        self.session.drop_plan_edit()
        self._bundle_ref = bundle
        try:
            self.editor = build_editor_for_session(
                self.session,
                scene_factory=(lambda model, axis, pose: SlicerImplantScene(model, axis, pose)) if self._has_slicer() else None,
                timer_factory=(lambda: qt.QTimer()) if _HAS_QT else None,
                actor_provider=self._actor_provider,
                on_change=self._on_editor_change,
                on_commit=self._on_commit,
            )
        except Exception as exc:  # noqa: BLE001 — fail closed: không có chỉnh tay, báo lý do
            self.editor = None
            self._error = str(exc)
            return None
        self.session.plan_edit = self.editor
        self._fill_catalog()
        return self.editor

    def ensure_editor(self) -> Optional[PlacementEditor]:
        """Dựng (lười) editor cho ca đang nạp; dùng khi mở phiên/undo cần áp pose lên editor."""
        return self._ensure_editor()

    @staticmethod
    def _has_slicer() -> bool:
        try:
            import slicer  # type: ignore  # noqa: F401

            return True
        except ImportError:
            return False

    _error = ""

    def _fill_catalog(self) -> None:
        self._syncing = True
        try:
            self.catalog_combo.clear()
            self.catalog_combo.addItem("(tùy chọn: ngoài catalog)", "")
            for item in self.editor.ctx.catalog:
                self.catalog_combo.addItem(f"{item.ref}  (D{item.diameter_mm:g} x L{item.length_mm:g} mm)", item.ref)
        finally:
            self._syncing = False

    def _guard(self, fn: Callable[[], None]) -> None:
        if self._syncing or self.editor is None:
            return
        try:
            fn()
        except PlacementEditError as exc:
            self._set_info("BLOCKED: " + str(exc))
        self.refresh()

    def _on_platform(self) -> None:
        self._guard(lambda: self.editor.set_platform([s.value for s in self.platform_spins]))

    def _on_tip(self) -> None:
        self._guard(lambda: self.editor.set_tip([s.value for s in self.tip_spins]))

    def _on_tilt(self) -> None:
        self._guard(lambda: self.editor.set_tilt(self.theta_spin.value, self.phi_spin.value))

    def _on_size(self) -> None:
        self._guard(lambda: self.editor.set_size(self.diameter_spin.value, self.length_spin.value))

    def _on_catalog(self, _index: int) -> None:
        ref = self.catalog_combo.currentData
        if ref:
            self._guard(lambda: self.editor.pick_catalog(str(ref)))

    def _on_undo(self) -> None:
        self._guard(lambda: self.editor.undo())

    def _on_restore(self) -> None:
        self._guard(lambda: self.editor.restore_ai())

    def _on_handles_toggled(self, checked: bool) -> None:
        if self.editor is not None and self.editor.scene is not None:
            self.editor.scene.set_handles_visible(bool(checked))

    def _on_editor_change(self) -> None:
        self.refresh()
        self._shell_refresh()

    def _set_info(self, text: str) -> None:
        if self.info_label is not None:
            self.info_label.setText(text)

    # --- đồng bộ UI -----------------------------------------------------
    def refresh(self) -> None:
        if not _HAS_QT or self.widget is None:
            return
        editor = self._ensure_editor()
        if editor is None:
            msg = self._error or (
                self.session.locked_message(7) if self.session.is_real_case()
                else "Chưa nạp ca phantom hoặc ca thật chưa đủ dữ liệu: chưa chỉnh tay được."
            )
            self._set_info(msg)
            for w in self._edit_widgets + [self.undo_btn, self.restore_btn, self.handles_check]:
                w.setEnabled(False)
            self.verdict_label.setText("")
            self.report_text.setPlainText("")
            return
        blocker = editor.edit_blocker()
        can_edit = blocker is None
        for w in self._edit_widgets:
            w.setEnabled(can_edit)
        self.undo_btn.setEnabled(can_edit and editor.can_undo())
        self.restore_btn.setEnabled(can_edit and editor.is_edited)
        self.handles_check.setEnabled(editor.scene is not None)
        if editor.scene is not None:
            editor.scene.set_handles_visible(bool(self.handles_check.checked) and can_edit)
        info = blocker or "Bước 7 mở: kéo/xoay mô hình implant hoặc nhập số. Mỗi chỉnh sửa tạo phiên bản mới cần rà soát → duyệt lại."
        if editor.last_error:
            info = "BLOCKED: " + editor.last_error
        self._set_info(info)

        pose = editor.current_pose
        tip = pose.apex_lps
        theta, phi = editor.tilt_deg()
        self._syncing = True
        try:
            for sp, v in zip(self.platform_spins, pose.platform_lps):
                sp.setValue(v)
            for sp, v in zip(self.tip_spins, tip):
                sp.setValue(v)
            self.theta_spin.setValue(theta)
            self.phi_spin.setValue(phi)
            self.diameter_spin.setValue(pose.diameter_mm)
            self.length_spin.setValue(pose.length_mm)
            idx = self.catalog_combo.findData(pose.catalog_ref or "")
            self.catalog_combo.setCurrentIndex(max(0, idx))
        finally:
            self._syncing = False

        rep = editor.last_report
        if editor.pending or not editor.report_is_current:
            self.verdict_label.setText("Đang kiểm tra an toàn sau chỉnh sửa... (kết quả cũ không còn hiệu lực)")
            self.verdict_label.setStyleSheet(_UNKNOWN_STYLE)
        elif rep is not None:
            self.verdict_label.setText(("[ĐÃ CHỈNH TAY] " if editor.is_edited else "[ĐỀ XUẤT AI] ") + "KẾT LUẬN: " + rep.verdict_vi)
            self.verdict_label.setStyleSheet(_VERDICT_STYLE.get(rep.verdict, _UNKNOWN_STYLE))
            self.report_text.setPlainText("\n".join(rep.lines_vi()))
        self.history_text.setPlainText("\n".join(editor.history_lines_vi()))
