"""A10-01: panel Qt "Chỉnh tay implant" cho Bước 7 (thuần trình bày; số đo/quyết định ở logic.implant_edit).

Spin box vị trí platform / đỉnh (tip) / nghiêng trục, đường kính, chiều dài, hàng catalog; nút Hoàn tác và
"Khôi phục đề xuất AI"; kết quả PASS/FAIL/UNKNOWN tiếng Việt kèm số đo. Tay kéo 3D/MPR do
``logic.implant_edit.SlicerImplantScene`` (vtkMRMLTransformNode) cung cấp.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any, Callable, List, Optional

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QGroupBox")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.implant_edit import (
    ESTIMATED_POSE_VI,
    FAIL,
    PASS,
    PlacementEditError,
    PlacementEditor,
    SlicerImplantScene,
    autoplan_preview_key,
    build_editor_for_session,
    prepare_autoplan,
)

_VERDICT_STYLE = {
    PASS: "background-color: #166534; color: #ffffff; font-weight: bold; padding: 4px;",
    FAIL: "background-color: #b91c1c; color: #ffffff; font-weight: bold; padding: 4px;",
}
_UNKNOWN_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_COORD_RANGE = 5000.0


class ImplantEditPanel:
    """Widget chỉnh tay implant; tạo editor khi ca đang nạp đủ điều kiện hiển thị."""

    def __init__(self, session: Any, actor_provider: Callable[[], str], shell_refresh: Callable[[], None],
                 on_commit: Optional[Callable[[Any], None]] = None) -> None:
        self.session = session
        self._on_commit = on_commit
        self._actor_provider = actor_provider
        self._shell_refresh = shell_refresh
        self._bundle_ref: Any = None
        self._error = ""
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
        self.autoplan_btn: Any = None
        self.autoplan_label: Any = None
        self._autoplan_key = None
        self._autoplan_future = None
        self._autoplan_cancel = Event()
        self.handles_check: Any = None
        self.verdict_label: Any = None
        self.info_label: Any = None
        self.report_text: Any = None
        self.history_text: Any = None
        self._edit_widgets: List[Any] = []
        self.multi_box = None
        self.multi_panel = None
        if _HAS_QT:
            self._build()

    # --- dựng UI ---------------------------------------------------------
    def _spin(self, lo: float, hi: float, step: float, decimals: int = 3, suffix: str = " mm") -> Any:
        sp = qt.QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setSuffix(suffix)
        sp.setMaximumWidth(115)
        sp.setKeyboardTracking(False)
        self._edit_widgets.append(sp)
        return sp

    def _build(self) -> None:
        box = qt.QGroupBox("Chỉnh tay implant")
        lay = qt.QVBoxLayout(box)
        self.info_label = qt.QLabel("")
        self.info_label.setWordWrap(True)
        lay.addWidget(self.info_label)

        self.handles_check = qt.QCheckBox("Hiện tay kéo/xoay 3D và MPR")
        self.handles_check.setChecked(True)
        self.handles_check.toggled.connect(self._on_handles_toggled)
        lay.addWidget(self.handles_check)

        grid = qt.QGridLayout()
        grid.addWidget(qt.QLabel("Nền implant LPS (X / Y / Z)"), 0, 0, 1, 3)
        grid.addWidget(qt.QLabel("Chóp implant LPS (X / Y / Z)"), 2, 0, 1, 3)
        for i in range(3):
            grid.setColumnStretch(i, 1)
            sp = self._spin(-_COORD_RANGE, _COORD_RANGE, 0.1)
            sp.valueChanged.connect(lambda _v, self=self: self._on_platform())
            self.platform_spins.append(sp)
            grid.addWidget(sp, 1, i)
            tp = self._spin(-_COORD_RANGE, _COORD_RANGE, 0.1)
            tp.valueChanged.connect(lambda _v, self=self: self._on_tip())
            self.tip_spins.append(tp)
            grid.addWidget(tp, 3, i)
        self.theta_spin = self._spin(0.0, 180.0, 0.5, 2, " °")
        self.phi_spin = self._spin(-180.0, 180.0, 1.0, 1, " °")
        self.theta_spin.valueChanged.connect(lambda _v: self._on_tilt())
        self.phi_spin.valueChanged.connect(lambda _v: self._on_tilt())
        grid.addWidget(qt.QLabel("Góc nghiêng / hướng (so với vị trí ban đầu)"), 4, 0, 1, 3)
        grid.addWidget(self.theta_spin, 5, 0)
        grid.addWidget(self.phi_spin, 5, 1)
        lay.addLayout(grid)
        # This group moves as a unit between S7 and the compact view.
        self.size_box = qt.QGroupBox("Cỡ trụ")
        sizes = qt.QVBoxLayout(self.size_box)
        self.size_home = lay
        size_row = qt.QHBoxLayout()
        self.diameter_spin = self._spin(0.1, 100.0, 0.1)
        self.length_spin = self._spin(0.1, 100.0, 0.5)
        self.diameter_spin.valueChanged.connect(lambda _v: self._on_size())
        self.length_spin.valueChanged.connect(lambda _v: self._on_size())
        for spin in (self.diameter_spin, self.length_spin):
            size_row.addWidget(spin)
        sizes.addWidget(qt.QLabel("Đường kính / chiều dài"))
        sizes.addLayout(size_row)
        self.catalog_combo = qt.QComboBox()
        self.catalog_combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.catalog_combo.setMinimumContentsLength(22)
        self.catalog_combo.currentIndexChanged.connect(self._on_catalog)
        self._edit_widgets.append(self.catalog_combo)
        self.catalog_title = qt.QLabel("Chọn hàng catalog")
        sizes.addWidget(self.catalog_title)
        sizes.addWidget(self.catalog_combo)
        lay.addWidget(self.size_box)

        row = qt.QHBoxLayout()
        self.undo_btn = qt.QPushButton("Hoàn tác chỉnh sửa")
        self.restore_btn = qt.QPushButton("Khôi phục đề xuất AI")
        self.undo_btn.clicked.connect(lambda _c=False: self._on_undo())
        self.restore_btn.clicked.connect(lambda _c=False: self._on_restore())
        row.addWidget(self.undo_btn)
        row.addWidget(self.restore_btn)
        lay.addLayout(row)

        self.autoplan_btn = qt.QPushButton("Xem gợi ý VNS (ESTIMATED)")
        self.autoplan_btn.clicked.connect(lambda _c=False: self._on_autoplan())
        self.autoplan_label = qt.QLabel("")
        self.autoplan_label.setWordWrap(True)
        self.autoplan_label.setTextFormat(qt.Qt.PlainText)
        for control in (self.autoplan_btn, self.autoplan_label):
            control.hide()
            sizes.addWidget(control)
        self._autoplan_timer = qt.QTimer(box)
        self._autoplan_timer.setInterval(75)
        self._autoplan_timer.timeout.connect(self._finish_autoplan)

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
        if self._has_slicer():
            import ctk

            multi_box = self.multi_box = ctk.ctkCollapsibleButton()
            multi_box.text = "Đa-Implant & Cầu"
            multi_box.collapsed = True
            self.multi_layout = qt.QVBoxLayout(multi_box)
            multi_box.toggled.connect(self._refresh_multi)
            lay.addWidget(multi_box)
        self.widget = box

    def _drop_multi(self):
        panel = getattr(self, "multi_panel", None)
        box = getattr(self, "multi_box", None)
        # Collapsing the drawer can synchronously trigger _refresh_multi.
        self.multi_panel = None
        if (box is not None and hasattr(box, "collapsed") and not box.collapsed
                and not getattr(self, "_dropping_multi", False)):
            self._dropping_multi = True
            try:
                box.collapsed = True
            finally:
                self._dropping_multi = False
        if panel is not None:
            layout = getattr(self, "multi_layout", None)
            if layout is not None:
                layout.removeWidget(panel.widget)
            panel.dispose()

    _close_multi = _drop_multi

    def _refresh_multi(self, *_):
        box = getattr(self, "multi_box", None)
        if box is None:
            return
        allowed = (self.editor is not None and self.session.current_step == 7
                   and self._handles_allowed(self.editor)
                   and getattr(self.session.gate, "is_intake_blocked", None) is False)
        box.setEnabled(allowed)
        panel = getattr(self, "multi_panel", None)
        if not allowed or (panel is not None and not panel.same_context()):
            self._close_multi()
            return
        if box.collapsed:
            if panel is not None:
                panel.show_drafts(False)
            return
        if panel is None:
            from .multi_implant_panel import MultiImplantPanel

            panel = self.multi_panel = MultiImplantPanel(self)
            self.multi_layout.addWidget(panel.widget)
        elif panel.primary_pose != self.editor.current_pose:
            panel.primary_pose = self.editor.current_pose
            panel.invalidate()
        panel.show_drafts(True)

    # --- editor ---------------------------------------------------------
    def _ensure_editor(self) -> Optional[PlacementEditor]:
        bundle = self.session.demo_bundle
        real = self.session.is_real_case()
        preview = real and self.session.real_seed is None
        if bundle is None or (real and not self.session.step_available(7)) or (
            preview and (not self.session.demo_mode or self.session.current_step != 7
                         or self.session.layers.mode != "clinician")
        ):
            self._drop_editor()
            self._error = ""
            return None
        if self.editor is not None and bundle is self._bundle_ref:
            if (preview and self.editor.preview_only) or self.session.plan_edit is self.editor:
                return self.editor
        self._drop_editor()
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
        self._error = ""
        if self.editor.preview_only:
            # Keep demo edits out of plan_edit (review, ledger and session history).
            saved = self.session.draft_implant_pose
            if saved is not None:
                self.editor.restore_pose(saved)
            self.session.draft_implant_pose = self.editor.current_pose
        else:
            self.session.plan_edit = self.editor
        if self.catalog_combo is not None:
            self._fill_catalog()
        return self.editor

    def _drop_editor(self) -> None:
        self._close_multi()
        self._clear_autoplan()
        editor, self.editor = self.editor, None
        if editor is None:
            return
        if self.session.plan_edit is editor:
            self.session.drop_plan_edit()
        elif editor.preview_only:
            editor.dispose()

    def ensure_editor(self) -> Optional[PlacementEditor]:
        """Dựng (lười) editor cho ca đang nạp; dùng khi mở phiên/undo cần áp pose lên editor."""
        if self.session.is_real_case() and self.session.real_seed is None:
            return None
        return self._ensure_editor()

    @staticmethod
    def _has_slicer() -> bool:
        try:
            import slicer  # type: ignore  # noqa: F401

            return hasattr(slicer, "mrmlScene")
        except ImportError:
            return False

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
        if self._syncing or self.editor is None or self.session.layers.mode != "clinician":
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

    def _clear_autoplan(self) -> None:
        # Chairside calls this hook before loading another case, while the old
        # editor and bundle can still be current during a nested event loop.
        panel = getattr(self, "multi_panel", None)
        if panel is not None:
            panel.invalidate()
        cancel = getattr(self, "_autoplan_cancel", None)
        if cancel is not None:
            cancel.set()
        self._autoplan_key = None
        label = getattr(self, "autoplan_label", None)
        if label is not None:
            label.setText("")

    def dispose(self) -> None:
        self._drop_editor()
        self._autoplan_timer.stop()
        if self._autoplan_future is not None:
            self._autoplan_future.cancel()
            self._autoplan_future = None

    def _on_autoplan(self) -> None:
        key = autoplan_preview_key(self.session, self.editor)
        if key is None or self._autoplan_future is not None:
            return
        self._autoplan_cancel = Event()
        job = prepare_autoplan(self.session, self.editor, cancelled=self._autoplan_cancel)
        self._autoplan_key = key
        self.autoplan_btn.setEnabled(False)
        self.autoplan_label.setText("Đang tìm gợi ý từ hình học xương. An toàn UNKNOWN.")
        worker = ThreadPoolExecutor(max_workers=1)
        try:
            self._autoplan_future = worker.submit(job)
        finally:
            worker.shutdown(wait=False)
        self._autoplan_timer.start()

    def _finish_autoplan(self) -> None:
        future = self._autoplan_future
        if future is None or not future.done():
            return
        self._autoplan_timer.stop()
        self._autoplan_future = None
        key = autoplan_preview_key(self.session, self.editor)
        self.autoplan_btn.setEnabled(key is not None)
        if key is None or key != self._autoplan_key:
            self._clear_autoplan()
            return
        try:
            result = future.result()
            if result["status"] == "ESTIMATED" and result["suggestion"]:
                proposal = self.editor.current_pose.replaced(**result["suggestion"])
                text = "Chỉ xem, chưa áp dụng. Cần bác sĩ kiểm tra.\n" + proposal.summary_vi()
            elif result["status"] == "NO_IMPROVEMENT":
                text = "Không tìm thấy vị trí cải thiện độ dư hình học."
            else:
                text = "Chưa đủ số đo ở vị trí hiện tại để gợi ý."
        except Exception as exc:  # fail closed, report worker errors on the UI thread
            text = f"Không tính được gợi ý VNS. {exc}"
        self.autoplan_label.setText("VNS · ESTIMATED · An toàn UNKNOWN\n" + text)

    def _on_handles_toggled(self, checked: bool) -> None:
        panel = getattr(self, "multi_panel", None)
        if panel is not None and getattr(self, "multi_box", None) is not None and panel.active():
            panel._handles(panel.listing.currentRow)
            return
        editor = getattr(self, "editor", None)
        if editor is not None and editor.scene is not None:
            editor.scene.set_handles_visible(bool(checked) and self._handles_allowed(editor))

    def _on_editor_change(self) -> None:
        editor = getattr(self, "editor", None)
        if editor is None or self._bundle_ref is not self.session.demo_bundle:
            return
        if editor.preview_only:
            self._clear_autoplan()
            if not self.session.demo_mode or self.session.real_seed is not None:
                return
            self.session.draft_implant_pose = editor.current_pose
        elif (panel := getattr(self, "multi_panel", None)) is not None:
            panel.invalidate()
        self._shell_refresh()
        self.refresh()

    def _handles_allowed(self, editor: PlacementEditor) -> bool:
        return (self.session.layers.mode == "clinician" and editor.edit_blocker() is None
                and (not self.session.is_real_case() or self.session.current_step == 7))

    def _set_info(self, text: str) -> None:
        if self.info_label is not None:
            self.info_label.setText(text)

    # --- đồng bộ UI -----------------------------------------------------
    def refresh(self) -> None:
        if not _HAS_QT or getattr(self, "widget", None) is None:
            return
        editor = self._ensure_editor()
        self._refresh_multi()
        key = autoplan_preview_key(self.session, editor)
        if key != self._autoplan_key and self._autoplan_key is not None:
            self._clear_autoplan()
        self.autoplan_btn.setVisible(key is not None)
        self.autoplan_label.setVisible(key is not None)
        self.autoplan_btn.setEnabled(key is not None and self._autoplan_future is None)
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
        can_edit = blocker is None and self.session.layers.mode == "clinician"
        for w in self._edit_widgets:
            w.setEnabled(can_edit)
        self.undo_btn.setEnabled(can_edit and editor.can_undo())
        real = self.session.is_real_case()
        self.restore_btn.setText("Về vị trí ban đầu" if real else "Khôi phục đề xuất AI")
        self.restore_btn.setEnabled(can_edit and editor.is_edited)
        handles_allowed = self._handles_allowed(editor)
        self.handles_check.setEnabled(editor.scene is not None and handles_allowed)
        if editor.scene is not None:
            if real:
                editor.scene.set_model_visible(self.session.layers.mode == "clinician")
            self._on_handles_toggled(self.handles_check.checked)
        info = blocker or "Bước 7 mở: kéo/xoay mô hình implant hoặc nhập số. Mỗi chỉnh sửa tạo phiên bản mới cần rà soát → duyệt lại."
        if editor.last_error:
            info = "BLOCKED: " + editor.last_error
        if editor.preview_only:
            info = (f"{ESTIMATED_POSE_VI} · Kéo/xoay hoặc nhập số để xem thử. "
                    "Xác nhận vị trí và kích thước ở Bước 5 (L8) để lập kế hoạch."
                    + (f" {editor.last_error}" if editor.last_error else ""))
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
        if editor.preview_only:
            self.verdict_label.setText(f"{ESTIMATED_POSE_VI} · An toàn: UNKNOWN")
            self.verdict_label.setStyleSheet(_UNKNOWN_STYLE)
            self.report_text.setPlainText("")
        elif editor.pending or not editor.report_is_current:
            self.verdict_label.setText("Đang kiểm tra an toàn sau chỉnh sửa... (kết quả cũ không còn hiệu lực)")
            self.verdict_label.setStyleSheet(_UNKNOWN_STYLE)
            self.report_text.setPlainText("")
        elif rep is not None:
            source = "[MỐC L8] " if real else "[ĐỀ XUẤT AI] "
            self.verdict_label.setText(("[ĐÃ CHỈNH TAY] " if editor.is_edited else source) + "KẾT LUẬN: " + rep.verdict_vi)
            estimated = rep.verdict == PASS and (real or self.session.demo_mode)
            self.verdict_label.setStyleSheet(_UNKNOWN_STYLE if estimated else _VERDICT_STYLE.get(rep.verdict, _UNKNOWN_STYLE))
            self.report_text.setPlainText("\n".join(rep.lines_vi()))
        self.history_text.setPlainText("\n".join(editor.history_lines_vi()))
