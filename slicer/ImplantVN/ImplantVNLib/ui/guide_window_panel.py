"""A11-05: panel Qt "Cửa sổ kiểm tra máng" (thuần trình bày; mọi phép tính ở logic.guide_window_step / ivn.guide_window).

Nút "Thêm cửa sổ", spin box X/Y/Z, "Áp kích thước", "Xóa cửa sổ", "Tự sinh cửa sổ (mỗi 3 răng)", "Dựng máng nháp";
nhãn ESTIMATED / bsr_observed / cần bác sĩ duyệt luôn hiển thị. Không có nút duyệt: máng chỉ là nháp.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, List, Optional
from uuid import uuid4

from ivn.guide import GuideError
from ivn.guide_pipeline import GuidePipelineSettings, default_arch_site_params
from ..logic.guide_export_step import points_from_markups_node

try:
    import qt  # type: ignore

    _HAS_QT = True
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.guide_window_step import (GuideBuildContext, GuideWindowStep, GuideWindowStepError,
                                       simulated_window_stop, synthetic_demo_context)

_LABEL_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"


class GuideWindowPanel:
    """Widget cửa sổ máng; ``context_provider`` trả ``GuideBuildContext`` (mặc định: phantom tổng hợp)."""

    def __init__(self, context_provider: Optional[Callable[[], GuideBuildContext]] = None,
                 step: Optional[GuideWindowStep] = None,
                 on_change: Optional[Callable[[], None]] = None,
                 guide_provider: Optional[Callable[[], Any]] = None) -> None:
        self.on_change = on_change
        self.context_provider = context_provider or synthetic_demo_context
        # The existing shell constructs this panel before its guide panel and
        # supplies only its bound CAD change callback. Resolve the peer lazily.
        host = getattr(on_change, "__self__", None)
        self._host = host
        self._signals, self._observers = [], []
        self.drill_stop_check = self.stop_kit = None
        self.guide_provider = guide_provider or (lambda: getattr(host, "guide_export_panel", None))
        self.output_dir_provider = None
        self._draft = self._preview_key = self._job = None
        self.last_directory = None
        self.step = step
        self.widget: Any = None
        self.size_spins: List[Any] = []
        self.window_combo: Any = None
        self.info_text: Any = None
        self.status_label: Any = None
        self.add_btn: Any = None
        self.apply_btn: Any = None
        self.remove_btn: Any = None
        self.auto_btn: Any = None
        self.build_btn: Any = None
        self.export_btn = self.reference_line = None
        if _HAS_QT:
            self._build()

    def _ensure_step(self) -> GuideWindowStep:
        if self.step is None:
            self.step = GuideWindowStep()
        return self.step

    def _build(self) -> None:
        import slicer
        box = qt.QGroupBox("Cửa sổ kiểm tra máng · NHÁP")
        lay = qt.QVBoxLayout(box)
        self.status_label = qt.QLabel("ESTIMATED | bsr_observed | cần bác sĩ duyệt | RESEARCH ONLY")
        self.status_label.setStyleSheet(_LABEL_STYLE)
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        form = qt.QFormLayout()
        lay.addLayout(form)
        self.implant_combo, self.tooth_combo = qt.QComboBox(), qt.QComboBox()
        for combo in (self.implant_combo, self.tooth_combo):
            combo.addItem("Chọn FDI", 0)
            for q in range(1, 5):
                for n in range(1, 9):
                    combo.addItem(str(10*q + n), 10*q + n)
        form.addRow("Implant", self.implant_combo)
        form.addRow("Răng đối chứng", self.tooth_combo)
        self.reference_line = slicer.qMRMLNodeComboBox()
        self.reference_line.nodeTypes = ["vtkMRMLMarkupsLineNode"]
        self.reference_line.noneEnabled = True
        self.reference_line.addEnabled = self.reference_line.removeEnabled = False
        self.reference_line.selectNodeUponCreation = False
        self.reference_line.setMRMLScene(slicer.mrmlScene)
        form.addRow("Trục rộng qua tâm", self.reference_line)
        self.mark_btn = qt.QPushButton("Chấm hai mốc trên răng đối chứng")
        self.mark_btn.clicked.connect(self._mark)
        lay.addWidget(self.mark_btn)
        self.every_spin = qt.QSpinBox()
        self.every_spin.setRange(1, 16)
        self.every_spin.setValue(int(self._ensure_step().preset.value("guide.window.auto_every_x_tooth")))
        form.addRow("Tự sinh mỗi (răng)", self.every_spin)

        def mm_spin(minimum, value):
            sp = qt.QDoubleSpinBox()
            sp.setDecimals(2)
            sp.setRange(minimum, 1000.0)
            sp.setSingleStep(0.1)
            sp.setSuffix(" mm")
            sp.setValue(value)
            return sp

        for name, value in zip(("Rộng X", "Cao Y", "Sâu Z"), self.step.default_size()):
            sp = mm_spin(0.1, value)
            self.size_spins.append(sp)
            form.addRow(name, sp)
        self.clearance_spin = mm_spin(0., 0.)
        self.wall_spin = mm_spin(0.01, self.step.preset.value("guide.sw_tube_wall_mm"))
        margin = default_arch_site_params().arch_margin_mm
        self.arch_margin_spin = mm_spin(margin, margin)
        self.arch_margin_spin.setToolTip("Kéo dài vùng đỡ theo cung từ mỗi bên khe implant. Dựng lại vùng cắt IOS.")
        form.addRow("Vùng đỡ mỗi bên", self.arch_margin_spin)
        form.addRow("Cách mép sleeve ≥", self.clearance_spin)
        form.addRow("Thành tối thiểu", self.wall_spin)
        self.drill_stop_check = qt.QCheckBox("Tạo hốc cữ khoan trên ống liền")
        self.stop_kit = qt.QComboBox()
        self.stop_kit.addItems(["Chưa chọn kit", "Mô phỏng V2-42 · Ø4 × 10 mm · 3 mũi dài 30 mm"])
        self.stop_kit.setToolTip("Chỉ dành cho ca mẫu. Ống liền có offset theo IOS. Cữ tháo rời, STL chỉ chứa hốc.")
        form.addRow(self.drill_stop_check)
        form.addRow("Kit cữ cửa sổ", self.stop_kit)
        self.drill_stop_check.connect("toggled(bool)", self._preview_input_changed)
        self.stop_kit.connect("currentIndexChanged(int)", self._preview_input_changed)
        self.wall_spin.setToolTip("Giá trị thử theo thành ống BSR. Luôn kiểm thêm cận độ dày thân máng.")
        self.window_combo = qt.QComboBox()
        self.window_combo.currentIndexChanged.connect(lambda _i: self._on_select())
        lay.addWidget(self.window_combo)
        btns = qt.QGridLayout()
        self.add_btn = qt.QPushButton("Thêm cửa sổ")
        self.apply_btn = qt.QPushButton("Áp kích thước")
        self.remove_btn = qt.QPushButton("Xóa cửa sổ")
        self.auto_btn = qt.QPushButton("Tự sinh theo FDI")
        self.build_btn = qt.QPushButton("Xem trước 3D")
        self.export_btn = qt.QPushButton("Xuất và đo STL")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(lambda _c=False: self.on_export())
        self._timer = qt.QTimer(box)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        for spin in (self.clearance_spin, self.wall_spin, self.arch_margin_spin, *self.size_spins):
            spin.connect("valueChanged(double)", self._preview_input_changed)
        self.tooth_combo.connect("currentIndexChanged(int)", self._preview_input_changed)
        self.every_spin.connect("valueChanged(int)", self._preview_input_changed)
        self.implant_combo.connect("currentIndexChanged(int)", self._preview_input_changed)
        self.reference_line.connect("currentNodeChanged(vtkMRMLNode*)", self._preview_input_changed)
        self.add_btn.clicked.connect(lambda _c=False: self.on_add())
        self.apply_btn.clicked.connect(lambda _c=False: self.on_apply_size())
        self.remove_btn.clicked.connect(lambda _c=False: self.on_remove())
        self.auto_btn.clicked.connect(lambda _c=False: self.on_auto())
        self.build_btn.clicked.connect(lambda _c=False: self.on_build())
        for i, b in enumerate((self.add_btn, self.apply_btn, self.remove_btn, self.auto_btn,
                               self.build_btn, self.export_btn)):
            btns.addWidget(b, i // 2, i % 2)
        lay.addLayout(btns)
        self.info_text = qt.QPlainTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMinimumHeight(110)
        lay.addWidget(self.info_text)
        self.widget = box
        box.connect("destroyed(QObject*)", self._unwatch)
        self.refresh()

    # --- hành động (gọi được cả khi không có Qt: trả thông điệp) ---------
    def _selected_id(self) -> Optional[int]:
        st = self._ensure_step()
        if self.window_combo is None or self.window_combo.currentIndex < 0:
            return st.windows[-1].window_id if st.windows else None
        idx = int(self.window_combo.currentIndex)
        return st.windows[idx].window_id if 0 <= idx < len(st.windows) else None

    def _changed(self) -> None:
        # Successful window edits already invalidate the step and remove its node.
        self._discard_preview()
        if self.on_change is not None:
            self.on_change()

    def _report(self, msg: str) -> str:
        if self.info_text is not None:
            self.refresh(extra=msg)
        return msg

    def _live(self):
        guide = self.guide_provider()
        if guide is None:
            return None
        session = guide.session
        if session.demo_bundle is None or session.layers.mode != "clinician" or session.gate.is_intake_blocked:
            raise GuideWindowStepError("Nạp ca và mở chế độ bác sĩ trước khi chỉnh máng")
        if not session.is_real_case():
            return None
        if session.current_real_pose() is None:
            raise GuideWindowStepError("Đặt implant ở Bước 7 trước khi tạo cửa sổ")
        return guide

    def _mark(self):
        import slicer
        try:
            guide = self._live()
            if guide is None:
                raise GuideWindowStepError("Chọn IOS đã ghép")
            line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "IVN_WindowAxis")
            line.SetSaveWithScene(False)
            self.reference_line.setCurrentNode(line)
            guide._place.setCurrentNode(line)
            guide._place.setPlaceModePersistency(False)
            guide._place.setPlaceModeEnabled(True)
        except GuideWindowStepError as exc:
            self._report(str(exc))

    def _implant(self, guide):
        fdi = int(self.implant_combo.currentData)
        confirmed = guide.session.real_fdi_confirmed
        jaw = guide.session.demo_bundle.pathway
        if (not fdi or (confirmed is not None and fdi != confirmed)
                or (fdi < 30) != (jaw == "maxilla")):
            raise GuideWindowStepError("Chọn FDI implant đúng hàm và khớp vị trí đã xác nhận")
        return fdi

    def _reference(self, guide):
        node = self.reference_line.currentNode()
        if node is None or node.GetNumberOfControlPoints() != 2:
            raise GuideWindowStepError("Chấm hai mốc qua tâm cửa sổ trên răng đối chứng")
        return self.step.reference(self._implant(guide), int(self.tooth_combo.currentData),
                                   points_from_markups_node(node, minimum=2),
                                   guide.session.current_real_pose().axis_lps)

    def on_add(self) -> str:
        st = self._ensure_step()
        try:
            guide = self._live()
            ctx = self._reference(guide) if guide else self.context_provider()
            if ctx.teeth:
                tooth = ctx.teeth[0]
                center = tuple(0.5 * (a + b) for a, b in zip(tooth.mesial_lps, tooth.distal_lps))
            else:
                center = ctx.footprint.origin_lps
            d = st.add_window(center, x_axis_lps=tooth.distal_lps - tooth.mesial_lps if guide else ctx.window_x_axis_lps,
                              up_axis_lps=ctx.insertion_axis_lps, fdi=tooth.fdi if guide else None,
                              size_mm=[float(sp.value) for sp in self.size_spins] or None)
        except (GuideError, GuideWindowStepError) as exc:
            return self._report(f"LỖI: {exc}")
        self._changed()
        return self._report(f"Đã thêm cửa sổ #{d.window_id}. Xem trước để kiểm tra.")

    def on_apply_size(self) -> str:
        st = self._ensure_step()
        wid = self._selected_id()
        if wid is None:
            return self._report("Chưa có cửa sổ")
        try:
            st.set_size(wid, [float(sp.value) for sp in self.size_spins])
        except GuideWindowStepError as exc:
            return self._report(f"LỖI: {exc}")
        self._changed()
        return self._report(f"Đã đổi kích thước cửa sổ #{wid}")

    def on_remove(self) -> str:
        st = self._ensure_step()
        wid = self._selected_id()
        if wid is None:
            return self._report("Chưa có cửa sổ")
        st.remove_window(wid)
        self._changed()
        return self._report(f"Đã xóa cửa sổ #{wid}")

    def on_auto(self) -> str:
        st = self._ensure_step()
        try:
            guide = self._live()
            ctx = self._reference(guide) if guide else self.context_provider()
            implant = self._implant(guide) if guide else (int(self.implant_combo.currentData) if self.widget else 47)
            out = st.auto_generate(ctx, implant_fdi=(implant,), every_x_tooth=int(self.every_spin.value) if self.widget else None)
        except (GuideError, GuideWindowStepError) as exc:
            return self._report(f"LỖI: {exc}")
        self._changed()
        return self._report(f"Tự sinh {len(out)} cửa sổ theo FDI (ESTIMATED, cần bác sĩ kiểm tra)")

    def on_build(self) -> str:
        st = self._ensure_step()
        if self._job is not None:
            return "Đang dựng máng"
        self._clear()
        try:
            guide = self._live()
            if guide:
                if not st.windows:
                    raise GuideWindowStepError("Cần ít nhất một cửa sổ")
                if not guide._auto_mode() or guide._using_suggestion():
                    raise GuideWindowStepError("Cần IOS đã ghép và viền tự động theo pose ở Bước 7")
                if guide._insertion_error:
                    raise GuideWindowStepError(guide._insertion_error)
                plan = guide.session.current_real_pose().to_plan()
                teeth, jaw = guide._teeth_and_jaw(guide.session.demo_bundle, plan)
                settings = GuidePipelineSettings(jaw, guide._opt("undercut", 0.5), guide._opt("eps", 0.05),
                                                 guide._opt("spacing", 0.23), 1e-6, 1., thin_opening=True)
                mesh = tuple(a.copy() for a in guide._registered_mesh())
                stop = None
                if self.drill_stop_check is not None and self.drill_stop_check.checked:
                    if self.stop_kit is None or self.stop_kit.currentIndex != 1 or not guide._drill_available():
                        raise GuideWindowStepError("Cần chọn kit cữ hợp lệ cho ca mẫu")
                    stop = simulated_window_stop(plan, mesh[0], teeth, settings.spacing_mm)
                self._preview_key = self._key(guide)
                self._watch_inputs(guide)
                self._job = guide._executor.submit(st.prepare_inspection, mesh, plan, teeth, settings, guide._options(),
                                                   deepcopy(st.windows), self._implant(guide),
                                                   float(self.clearance_spin.value), float(self.wall_spin.value),
                                                   float(self.arch_margin_spin.value), stop)
                self._timer.start()
                self.build_btn.setEnabled(False)
                return self._report("Đang dựng máng có cửa sổ…")
            context = self.context_provider()
            if self.drill_stop_check is not None and self.drill_stop_check.checked and context.drill_stop is None:
                raise GuideWindowStepError("Thiếu kit cữ trong dữ liệu dựng máng")
            res = st.build(context, minimum_clearance_mm=float(self.clearance_spin.value)
                           if self.widget else 0.)
            st.show_in_scene(res)
        except Exception as exc:
            return self._fail(exc)
        return self._report("Đã dựng máng NHÁP (chưa duyệt)")

    def _key(self, guide):
        return (guide._export_key(), self.step.revision, self._implant(guide),
                float(self.clearance_spin.value), float(self.wall_spin.value), float(self.arch_margin_spin.value),
                self.drill_stop_check.checked if self.drill_stop_check is not None else False,
                self.stop_kit.currentIndex if self.stop_kit is not None else None)

    def _watch_inputs(self, guide):
        """Watch only while a draft or job exists. The editor can drag and undo
        within one event loop turn, so a timer alone cannot catch both events.
        """
        self._unwatch()

        def connect(widget, signature):
            widget.connect(signature, self._preview_input_changed)
            self._signals.append((widget, signature))

        for field, _ in guide.fields.values():
            connect(field, "textChanged(QString)")
        for spin in (*guide.direction_spins, *guide.margins):
            connect(spin, "valueChanged(double)")
        for combo in (guide.insertion_mode, guide.opening_side,
                      getattr(self._host, "_mode_combo", None), getattr(self._host, "_workflow_combo", None)):
            if combo is not None:
                connect(combo, "currentIndexChanged(int)")
        for toggle in (guide.decimate_check, guide.hugging_check):
            connect(toggle, "toggled(bool)")
        for picker in (guide.direction, guide.ios, guide.rim, guide.implant_axis, guide.window, guide.gingival_marks):
            connect(picker, "currentNodeChanged(vtkMRMLNode*)")

        def observe(node, event, callback):
            if node is not None and hasattr(node, event):
                self._observers.append((node, node.AddObserver(getattr(node, event), callback)))

        editor = getattr(getattr(self._host, "implant_edit_panel", None), "editor", None)
        scene = getattr(editor, "scene", None)
        observe(getattr(scene, "transform_node", None), "TransformModifiedEvent", self._preview_input_changed)
        observe(getattr(scene, "model_node", None), "MeshModifiedEvent", self._check_preview)
        for node in (self.reference_line.currentNode(), guide.direction.currentNode(), guide.gingival_marks.currentNode()):
            for event in ("PointModifiedEvent", "PointAddedEvent", "PointRemovedEvent", "PointPositionUndefinedEvent",
                          "PointPositionDefinedEvent", "TransformModifiedEvent"):
                observe(node, event, self._preview_input_changed)
        model = guide.ios_provider() if guide.ios_provider else None
        for event in ("MeshModifiedEvent", "TransformModifiedEvent"):
            observe(model, event, self._check_preview)

    def _unwatch(self, *_args):
        for node, tag in self._observers:
            try:
                node.RemoveObserver(tag)
            except (RuntimeError, ValueError, TypeError):
                pass
        self._observers.clear()
        for widget, signature in self._signals:
            try:
                widget.disconnect(signature, self._preview_input_changed)
            except (RuntimeError, ValueError, TypeError):
                pass
        self._signals.clear()

    def _check_preview(self, *_args):
        if self._preview_key is None:
            return
        try:
            guide = self._live()
            if guide is not None and self._preview_key == self._key(guide):
                return
        except (GuideError, RuntimeError, ValueError, TypeError):
            pass
        self._preview_input_changed()

    def _preview_input_changed(self, *_args: Any) -> None:
        if (self._preview_key is not None or self._draft is not None
                or (self.step is not None and self.step.preview_node is not None)):
            self._clear()
            # Do not rebuild the window selector or overwrite pending size edits.
            self._show_summary("Thông số đã đổi. Cần xem trước lại.")

    def _discard_preview(self):
        self._draft = self._preview_key = self.last_directory = None
        self._unwatch()
        if self.widget is not None:
            self.export_btn.setEnabled(False)
            if self._job is None:
                self._timer.stop()

    def _clear(self):
        self._discard_preview()
        self._ensure_step().invalidate()

    def _fail(self, exc):
        self._clear()
        self.step.last_error = str(exc)
        return self._report(f"Không thể tạo máng có cửa sổ: {exc}")

    def on_export(self) -> str:
        if self._job is not None:
            return "Đang xử lý"
        try:
            guide = self._live()
            if self._draft is None or not guide or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Cần xem trước với các thông số hiện tại")
            folder = (self.output_dir_provider() if self.output_dir_provider else
                      qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu STL nghiên cứu"))
            if not folder:
                return "Đã hủy"
            if self._draft is None or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Dữ liệu đã thay đổi")
            self._temp = TemporaryDirectory(prefix=".ivn-windows-", dir=folder)
            self._target = Path(folder) / f"guide-windows-{uuid4().hex}"
            self._job = guide._executor.submit(self._draft.write, Path(self._temp.name) / "inspection")
            self.export_btn.setEnabled(False)
            self.build_btn.setEnabled(False)
            return self._report("Đang đo lỗ, độ dày và kiểm tra STL…")
        except Exception as exc:
            return self._fail(exc)

    def _poll(self):
        if self._job is not None and not self._job.done():
            return
        job, self._job = self._job, None
        try:
            guide = self._live()
            if guide is None or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Đã đổi ca, pose hoặc thông số. Cần xem trước lại.")
            if job is None:
                return
            result = job.result()
            if self._draft is None:
                self._draft = result
                self.step.last_result = result.prepared.guide
                self.step.show_in_scene()
                self._report("Đã xem trước máng nháp. Xuất và đo STL để kiểm tra lỗ xuyên.")
            else:
                if self._target.exists() or self._target.is_symlink():
                    raise GuideWindowStepError("Thư mục xuất đã tồn tại")
                (Path(self._temp.name) / "inspection").rename(self._target)
                self.last_directory = self._target
                self.step.last_export = result
                self._report(f"Đã xuất bản nghiên cứu {self._target.name}")
            self.export_btn.setEnabled(True)
        except Exception as exc:
            self._fail(exc)
        finally:
            if job is not None:
                self.build_btn.setEnabled(True)
                if getattr(self, "_temp", None) is not None:
                    self._temp.cleanup()
                    self._temp = None

    def _on_select(self) -> None:
        st = self._ensure_step()
        wid = self._selected_id()
        if wid is None or not self.size_spins:
            return
        for w in st.windows:
            if w.window_id == wid:
                for sp, v in zip(self.size_spins, w.size_mm):
                    sp.blockSignals(True)
                    sp.setValue(v)
                    sp.blockSignals(False)

    def refresh(self, extra: str = "") -> None:
        self._check_preview()
        if self.widget is None:
            return
        st = self._ensure_step()
        self.window_combo.blockSignals(True)
        self.window_combo.clear()
        for w in st.windows:
            self.window_combo.addItem(f"Cửa sổ #{w.window_id} ({w.source}, FDI {w.fdi or '—'})")
        if st.windows:
            self.window_combo.setCurrentIndex(len(st.windows) - 1)
        self.window_combo.blockSignals(False)
        if not st.windows:
            for sp, v in zip(self.size_spins, st.default_size()):
                sp.setValue(v)
        self._on_select()
        self._show_summary(extra)

    def _show_summary(self, extra: str) -> None:
        if self.info_text is None:
            return
        lines = self.step.summary_lines()
        if extra:
            lines.append(extra)
        self.info_text.setPlainText("\n".join(lines))
