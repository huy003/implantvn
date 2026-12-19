"""A11-05: panel Qt "Cửa sổ kiểm tra máng" (thuần trình bày; mọi phép tính ở logic.guide_window_step / ivn.guide_window).

Nút "Thêm cửa sổ", spin box X/Y/Z, "Áp kích thước", "Xóa cửa sổ", "Tự sinh cửa sổ (mỗi 3 răng)", "Dựng máng nháp";
nhãn ESTIMATED / bsr_observed / cần bác sĩ duyệt luôn hiển thị. Không có nút duyệt: máng chỉ là nháp.
"""
from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, List, Optional, Tuple
from uuid import uuid4

from ivn.guide import GuideError
from ivn.guide_pipeline import GuidePipelineSettings, default_arch_site_params
from ..logic import chairside_export
from ..logic.guide_export_step import points_from_markups_node
from ..logic.implant_edit import EditPose, PlacementEditError
from ..logic.workflow_gate import WorkflowGateError, is_ai_actor

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QGroupBox")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.guide_window_step import (GuideBuildContext, GuideWindowStep, GuideWindowStepError,
                                       simulated_window_stop, synthetic_demo_context)
from .chairside_panel import _sanitize_ui_status_text

_LOGGER = logging.getLogger(__name__)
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
        self._build_plan = self._target = self._temp = None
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
        box.connect("destroyed(QObject*)", self.dispose)
        self.refresh()

    # --- hành động (gọi được cả khi không có Qt: trả thông điệp) ---------
    def _selected_id(self) -> Optional[int]:
        st = self._ensure_step()
        if self.window_combo is None or self.window_combo.currentIndex < 0:
            return st.windows[-1].window_id if st.windows else None
        idx = int(self.window_combo.currentIndex)
        return st.windows[idx].window_id if 0 <= idx < len(st.windows) else None

    def active_window_drafts(self) -> Tuple[Any, ...]:
        """Return detached copies of active draft inspection windows for GuideExportPanel."""
        st = getattr(self, "step", None)
        if st is None:
            return ()
        wins = getattr(st, "windows", None)
        return tuple(deepcopy(wins)) if wins else ()

    def _sync_guide_peer(self) -> None:
        provider = getattr(self, "guide_provider", None)
        if not callable(provider):
            return
        try:
            guide = provider()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("GuideWindowPanel._sync_guide_peer: guide_provider failed (%s)", type(exc).__name__)
            return
        if guide is not None and getattr(guide, "window_panel", None) is not self:
            try:
                guide.window_panel = self
            except (AttributeError, RuntimeError, TypeError) as exc:
                _LOGGER.debug("GuideWindowPanel._sync_guide_peer: attach window_panel skipped (%s)", type(exc).__name__)

    def _changed(self) -> None:
        # Successful window edits already invalidate the step and remove its node.
        self._discard_preview()
        self._sync_guide_peer()
        if self.on_change is not None:
            self.on_change()
        else:
            provider = getattr(self, "guide_provider", None)
            guide = provider() if callable(provider) else None
            refresh_fn = getattr(guide, "refresh", None)
            if callable(refresh_fn):
                refresh_fn()

    def _report(self, msg: str) -> str:
        if self.info_text is not None:
            self.refresh(extra=msg)
        return msg

    def _live(self):
        guide = self.guide_provider()
        if guide is None:
            return None
        session = getattr(guide, "session", None)
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        if (
            session is None
            or getattr(session, "demo_bundle", None) is None
            or getattr(layers, "mode", None) != "clinician"
            or getattr(gate, "is_intake_blocked", None) is not False
        ):
            raise GuideWindowStepError("Nạp ca và mở chế độ bác sĩ trước khi chỉnh máng")
        if is_ai_actor(self._actor(guide)):
            raise WorkflowGateError("AI/agent hoặc người dùng chưa định danh không được chỉnh cửa sổ hoặc dựng máng")
        is_real = getattr(session, "is_real_case", None)
        if not (callable(is_real) and is_real() is True):
            self._require_window_gate(guide, None)
            return None
        step_avail = getattr(session, "step_available", None)
        if callable(step_avail) and step_avail(7) is not True:
            raise WorkflowGateError("Bước 7 chưa mở khóa — cần duyệt các bước trước.")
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
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            self._report(_sanitize_ui_status_text(str(exc)))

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
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            return self._report(_sanitize_ui_status_text(f"LỖI: {exc}"))
        self._changed()
        return self._report(f"Đã thêm cửa sổ #{d.window_id}. Xem trước để kiểm tra.")

    def on_apply_size(self) -> str:
        st = self._ensure_step()
        try:
            self._live()
            wid = self._selected_id()
            if wid is None:
                return self._report("Chưa có cửa sổ")
            st.set_size(wid, [float(sp.value) for sp in self.size_spins])
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            return self._report(_sanitize_ui_status_text(f"LỖI: {exc}"))
        self._changed()
        return self._report(f"Đã đổi kích thước cửa sổ #{wid}")

    def on_remove(self) -> str:
        st = self._ensure_step()
        try:
            self._live()
            wid = self._selected_id()
            if wid is None:
                return self._report("Chưa có cửa sổ")
            st.remove_window(wid)
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            return self._report(_sanitize_ui_status_text(f"LỖI: {exc}"))
        self._changed()
        return self._report(f"Đã xóa cửa sổ #{wid}")

    def on_auto(self) -> str:
        st = self._ensure_step()
        try:
            guide = self._live()
            ctx = self._reference(guide) if guide else self.context_provider()
            implant = self._implant(guide) if guide else (int(self.implant_combo.currentData) if self.widget else 47)
            out = st.auto_generate(ctx, implant_fdi=(implant,), every_x_tooth=int(self.every_spin.value) if self.widget else None)
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            return self._report(_sanitize_ui_status_text(f"LỖI: {exc}"))
        self._changed()
        return self._report(f"Tự sinh {len(out)} cửa sổ theo FDI (ESTIMATED, cần bác sĩ kiểm tra)")

    @staticmethod
    def _actor(guide: Any) -> str:
        fn = getattr(guide, "_export_actor", None)
        if callable(fn):
            return str(fn())
        provider = getattr(guide, "actor_provider", None)
        return str(provider()) if callable(provider) else ""

    @staticmethod
    def _current_plan(guide: Any) -> Any:
        pose = guide.session.current_real_pose()
        if pose is None or not callable(getattr(pose, "to_plan", None)):
            raise WorkflowGateError("Thiếu vị trí implant hợp lệ ở Bước 7 trước khi dựng hoặc xuất STL")
        return pose.to_plan()

    @staticmethod
    def _require_same_plan(plan_a: Any, plan_b: Any) -> None:
        if plan_a is None or plan_b is None:
            raise WorkflowGateError("Thiếu kế hoạch implant khi kiểm tra xuất STL")
        try:
            pose_a = EditPose.from_pose(plan_a)
            pose_b = EditPose.from_pose(plan_b)
        except (AttributeError, TypeError, ValueError, PlacementEditError) as exc:
            raise WorkflowGateError("Kế hoạch implant không hợp lệ khi kiểm tra xuất STL") from exc
        if not pose_a.same_as(pose_b):
            raise WorkflowGateError("Vị trí hoặc kích thước implant đã thay đổi so với bản xem trước")
        ka = getattr(plan_a, "implant_kind", None)
        kb = getattr(plan_b, "implant_kind", None)
        if ka is not None and kb is not None and ka != kb:
            raise WorkflowGateError("Loại implant đã thay đổi so với bản xem trước")

    def _require_window_gate(self, guide: Any, plan: Any) -> None:
        session = getattr(guide, "session", None)
        if session is None:
            raise WorkflowGateError("Thiếu phiên làm việc để kiểm tra cổng duyệt xuất STL")
        if chairside_export.approval_required(session):
            req_multi = getattr(guide, "_require_multi_sleeve_allowed", None)
            if callable(req_multi):
                req_multi(primary_plan=plan)
            else:
                drafts = getattr(session, "multi_implant_drafts", ()) or ()
                if isinstance(drafts, (tuple, list)) and len(drafts) > 1:
                    raise WorkflowGateError("BLOCKED: trụ phụ chưa được duyệt Bước 8")
        actor = self._actor(guide)
        chairside_export.require_export(session, actor, plan=plan)
        if chairside_export.approval_required(session):
            chairside_export.require_plan_matches_approved(session, plan)

    def _window_edit_block_reason(self) -> Optional[str]:
        guide = self.guide_provider()
        if guide is None:
            return None
        session = getattr(guide, "session", None)
        if session is None:
            return "Thiếu phiên làm việc hợp lệ trước khi chỉnh hoặc dựng máng."
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        if (
            getattr(session, "demo_bundle", None) is None
            or getattr(layers, "mode", None) != "clinician"
            or getattr(gate, "is_intake_blocked", None) is not False
        ):
            return "Cần chế độ bác sĩ và hồ sơ không bị khóa QC trước khi chỉnh hoặc dựng máng."
        if is_ai_actor(self._actor(guide)):
            return "AI/agent hoặc người dùng chưa định danh không được chỉnh cửa sổ hoặc dựng máng."
        is_real = getattr(session, "is_real_case", None)
        if not (callable(is_real) and is_real() is True):
            return "Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ."
        step_avail = getattr(session, "step_available", None)
        if callable(step_avail) and step_avail(7) is not True:
            return "Bước 7 chưa mở khóa — cần duyệt các bước trước."
        pose_fn = getattr(session, "current_real_pose", None)
        if (pose_fn() if callable(pose_fn) else None) is None:
            return "Đặt implant ở Bước 7 trước khi tạo hoặc chỉnh cửa sổ."
        return None

    def _approval_block_reason(self) -> Optional[str]:
        guide = self.guide_provider()
        if guide is None:
            return None
        session = getattr(guide, "session", None)
        if session is None:
            return "Thiếu phiên làm việc hợp lệ trước khi chỉnh hoặc dựng máng."
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        if (
            getattr(session, "demo_bundle", None) is None
            or getattr(layers, "mode", None) != "clinician"
            or getattr(gate, "is_intake_blocked", None) is not False
        ):
            return "Cần chế độ bác sĩ và hồ sơ không bị khóa QC trước khi dựng/xuất máng."
        if is_ai_actor(self._actor(guide)):
            return "AI/agent hoặc người dùng chưa định danh không được dựng hoặc xuất máng."
        is_real = getattr(session, "is_real_case", None)
        if not (callable(is_real) and is_real() is True):
            if chairside_export.approval_required(session):
                can_export = getattr(gate, "can_export_report", None)
                if not (callable(can_export) and can_export() is True):
                    return "Chưa duyệt đủ Bước 8/9: cần đo an toàn và duyệt đủ Bước 8/9 trước khi dựng hoặc xuất STL."
            return "Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ trước khi dựng hoặc xuất máng có cửa sổ."
        pose_fn = getattr(session, "current_real_pose", None)
        pose = pose_fn() if callable(pose_fn) else None
        if pose is None:
            return "Chưa có vị trí implant ở Bước 7 trước khi dựng hoặc xuất STL."
        if not chairside_export.approval_required(session):
            return None
        clinic_approved = getattr(guide, "_clinic_preview_approved", None)
        if callable(clinic_approved) and clinic_approved() is not True:
            return "Ca phòng khám chưa duyệt Bước 8/9: cần đo an toàn và duyệt đủ Bước 8/9 trước khi dựng hoặc xuất STL."
        can_export = getattr(gate, "can_export_report", None)
        if not (callable(can_export) and can_export() is True):
            return "Chưa duyệt đủ Bước 8/9: cần đo an toàn và duyệt đủ Bước 8/9 trước khi dựng hoặc xuất STL."
        try:
            plan = pose.to_plan() if callable(getattr(pose, "to_plan", None)) else pose
            chairside_export.require_plan_matches_approved(session, plan)
        except WorkflowGateError as exc:
            return _sanitize_ui_status_text(str(exc))
        return None

    def _sync(self) -> Optional[str]:
        edit_reason = self._window_edit_block_reason()
        reason = self._approval_block_reason()
        busy = self._job is not None
        can_edit = not busy and edit_reason is None
        for btn_name in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn"):
            btn = getattr(self, btn_name, None)
            if btn is not None and hasattr(btn, "setEnabled"):
                btn.setEnabled(can_edit)
        if self.build_btn is not None:
            self.build_btn.setEnabled(can_edit and reason is None)
        if self.export_btn is not None:
            self.export_btn.setEnabled(can_edit and reason is None and self._draft is not None)
        return reason or edit_reason

    def on_build(self) -> str:
        st = self._ensure_step()
        if self._job is not None:
            return "Đang dựng máng"
        self._clear()
        try:
            guide = self._live()
            if guide:
                plan = self._current_plan(guide)
                self._require_window_gate(guide, plan)
                if not st.windows:
                    raise GuideWindowStepError("Cần ít nhất một cửa sổ")
                if not guide._auto_mode() or guide._using_suggestion():
                    raise GuideWindowStepError("Cần IOS đã ghép và viền tự động theo pose ở Bước 7")
                if guide._insertion_error:
                    raise GuideWindowStepError(guide._insertion_error)
                teeth, jaw = guide._teeth_and_jaw(guide.session.demo_bundle, plan)
                settings = GuidePipelineSettings(jaw, guide._opt("undercut", 0.5), guide._opt("eps", 0.05),
                                                 guide._opt("spacing", 0.23), 1e-6, 1., thin_opening=True)
                mesh = tuple(a.copy() for a in guide._registered_mesh())
                stop = None
                if self.drill_stop_check is not None and self.drill_stop_check.checked:
                    if (
                        self.stop_kit is None
                        or self.stop_kit.currentIndex != 1
                        or chairside_export.approval_required(guide.session)
                        or not guide._drill_available()
                    ):
                        raise GuideWindowStepError("Cần chọn kit cữ hợp lệ cho ca mẫu")
                    stop = simulated_window_stop(plan, mesh[0], teeth, settings.spacing_mm)
                self._preview_key = self._key(guide)
                self._build_plan = plan
                self._watch_inputs(guide)
                self._job = guide._executor.submit(st.prepare_inspection, mesh, plan, teeth, settings, guide._options(),
                                                   deepcopy(st.windows), self._implant(guide),
                                                   float(self.clearance_spin.value), float(self.wall_spin.value),
                                                   float(self.arch_margin_spin.value), stop)
                if getattr(self, "_timer", None) is not None:
                    self._timer.start()
                if self.build_btn is not None:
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
            if guide is not None and self._preview_key == self._key(guide) and self._approval_block_reason() is None:
                return
        except (GuideError, WorkflowGateError, RuntimeError, ValueError, TypeError):
            pass
        self._preview_input_changed()

    def _preview_input_changed(self, *_args: Any) -> None:
        if (self._preview_key is not None or self._draft is not None
                or (self.step is not None and self.step.preview_node is not None)):
            self._clear()
            # Do not rebuild the window selector or overwrite pending size edits.
            self._show_summary("Thông số đã đổi. Cần xem trước lại.")

    def _discard_preview(self):
        self._draft = self._preview_key = self._build_plan = self._target = self.last_directory = None
        if self._job is None and getattr(self, "_temp", None) is not None:
            self._temp.cleanup()
            self._temp = None
        self._unwatch()
        if self.export_btn is not None:
            try:
                self.export_btn.setEnabled(False)
            except (RuntimeError, ValueError, TypeError):
                pass
        if self.widget is not None and self._job is None and getattr(self, "_timer", None) is not None:
            try:
                self._timer.stop()
            except (RuntimeError, ValueError, TypeError):
                pass

    def dispose(self, *_args: Any) -> None:
        """Idempotently stop timer/worker, clean `.ivn-windows-*` staging, and detach all observers."""
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                _LOGGER.debug("GuideWindowPanel.dispose: stop timer skipped (%s)", type(exc).__name__)
        job, self._job = getattr(self, "_job", None), None
        extra_future = getattr(self, "_future", None)
        if hasattr(self, "_future"):
            self._future = None
        temp, self._temp = getattr(self, "_temp", None), None
        for fut in (job, extra_future):
            if fut is None:
                continue
            try:
                cancelled = bool(fut.cancel())
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("GuideWindowPanel.dispose: cancel future failed (%s)", type(exc).__name__)
                cancelled = False
            if temp is not None:
                is_done = False
                done_fn = getattr(fut, "done", None)
                if callable(done_fn):
                    try:
                        is_done = bool(done_fn())
                    except Exception as exc:  # noqa: BLE001
                        _LOGGER.debug("GuideWindowPanel.dispose: future.done() failed (%s)", type(exc).__name__)
                        is_done = False
                if cancelled or is_done:
                    try:
                        temp.cleanup()
                    except OSError as exc:
                        _LOGGER.debug("GuideWindowPanel.dispose: temp cleanup skipped (%s)", type(exc).__name__)
                    temp = None
                elif callable(getattr(fut, "add_done_callback", None)):
                    folder = temp
                    temp = None
                    try:
                        fut.add_done_callback(lambda _done, d=folder: d.cleanup())
                    except Exception as exc:  # noqa: BLE001
                        _LOGGER.debug("GuideWindowPanel.dispose: add_done_callback failed (%s)", type(exc).__name__)
                        try:
                            folder.cleanup()
                        except OSError as cleanup_exc:
                            _LOGGER.debug(
                                "GuideWindowPanel.dispose: fallback folder cleanup skipped (%s)",
                                type(cleanup_exc).__name__,
                            )
        if temp is not None:
            try:
                temp.cleanup()
            except OSError as exc:
                _LOGGER.debug("GuideWindowPanel.dispose: residual temp cleanup skipped (%s)", type(exc).__name__)
        self._discard_preview()
        if self.step is not None:
            try:
                self.step.invalidate()
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                _LOGGER.debug("GuideWindowPanel.dispose: step.invalidate skipped (%s)", type(exc).__name__)
        self._build_plan = None
        self._target = None
        self._temp = None
        provider = getattr(self, "guide_provider", None)
        if callable(provider):
            try:
                guide = provider()
                if guide is not None and getattr(guide, "window_panel", None) is self:
                    guide.window_panel = None
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("GuideWindowPanel.dispose: detach window_panel skipped (%s)", type(exc).__name__)

    def _clear(self):
        self._discard_preview()
        self._ensure_step().invalidate()

    def _fail(self, exc):
        self._clear()
        safe_exc = _sanitize_ui_status_text(str(exc))
        self._ensure_step().last_error = safe_exc
        self._sync()
        return self._report(f"Không thể tạo máng có cửa sổ: {safe_exc}")

    def on_export(self) -> str:
        if self._job is not None:
            return "Đang xử lý"
        try:
            guide = self._live()
            if guide and chairside_export.is_clinic_case(guide.session):
                self._require_window_gate(guide, self._current_plan(guide))
            if self._draft is None or not guide or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Cần xem trước với các thông số hiện tại")
            plan = self._current_plan(guide)
            self._require_window_gate(guide, plan)
            if self._build_plan is None:
                if chairside_export.approval_required(guide.session):
                    raise WorkflowGateError("Thiếu kế hoạch đã kiểm duyệt khi dựng xem trước. Cần xem trước lại.")
            else:
                self._require_window_gate(guide, self._build_plan)
                self._require_same_plan(plan, self._build_plan)
            folder = (self.output_dir_provider() if self.output_dir_provider else
                      qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu STL nghiên cứu"))
            if not folder:
                return "Đã hủy"
            guide = self._live()
            if self._draft is None or not guide or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Dữ liệu đã thay đổi")
            live_plan = self._current_plan(guide)
            self._require_window_gate(guide, live_plan)
            self._require_same_plan(live_plan, plan)
            if self._build_plan is None:
                if chairside_export.approval_required(guide.session):
                    raise WorkflowGateError("Thiếu kế hoạch đã kiểm duyệt khi dựng xem trước. Cần xem trước lại.")
                self._build_plan = live_plan
            else:
                self._require_window_gate(guide, self._build_plan)
                self._require_same_plan(live_plan, self._build_plan)
            self._temp = TemporaryDirectory(prefix=".ivn-windows-", dir=folder)
            self._target = Path(folder) / f"guide-windows-{uuid4().hex}"
            self._job = guide._executor.submit(self._draft.write, Path(self._temp.name) / "inspection")
            if getattr(self, "_timer", None) is not None:
                self._timer.start()
            if self.export_btn is not None:
                self.export_btn.setEnabled(False)
            if self.build_btn is not None:
                self.build_btn.setEnabled(False)
            return self._report("Đang đo lỗ, độ dày và kiểm tra STL…")
        except Exception as exc:
            return self._fail(exc)

    def _poll(self):
        if self._job is not None and not self._job.done():
            return
        job, self._job = self._job, None
        if job is None and self._preview_key is None and self._draft is None:
            return
        try:
            guide = self._live()
            if guide is None or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Đã đổi ca, pose hoặc thông số. Cần xem trước lại.")
            if job is None:
                return
            live_plan = self._current_plan(guide)
            self._require_window_gate(guide, live_plan)
            if self._build_plan is None:
                if chairside_export.approval_required(guide.session):
                    raise WorkflowGateError("Thiếu kế hoạch đã kiểm duyệt khi dựng máng. Cần xem trước lại.")
            else:
                self._require_window_gate(guide, self._build_plan)
                self._require_same_plan(live_plan, self._build_plan)
            result = job.result()
            st = self._ensure_step()
            if self._draft is None:
                self._draft = result
                st.last_result = result.prepared.guide
                st.show_in_scene()
                self._report("Đã xem trước máng nháp. Xuất và đo STL để kiểm tra lỗ xuyên.")
            else:
                guide = self._live()
                if guide is None or self._preview_key != self._key(guide):
                    raise GuideWindowStepError("Đã đổi ca, pose hoặc thông số. Cần xem trước lại.")
                live_plan = self._current_plan(guide)
                self._require_window_gate(guide, live_plan)
                if self._build_plan is None:
                    if chairside_export.approval_required(guide.session):
                        raise WorkflowGateError("Thiếu kế hoạch đã kiểm duyệt khi xuất STL.")
                else:
                    self._require_window_gate(guide, self._build_plan)
                    self._require_same_plan(live_plan, self._build_plan)
                if self._target is None or self._temp is None:
                    raise GuideWindowStepError("Thiếu thư mục tạm hoặc đích xuất STL")
                if self._target.exists() or self._target.is_symlink():
                    raise GuideWindowStepError("Thư mục xuất đã tồn tại")
                target = self._target
                (Path(self._temp.name) / "inspection").rename(target)
                self._target = None
                self.last_directory = target
                st.last_export = result
                self._report(f"Đã xuất bản nghiên cứu {target.name}")
            self._sync()
        except Exception as exc:
            self._fail(exc)
        finally:
            if job is not None:
                if getattr(self, "_temp", None) is not None:
                    self._temp.cleanup()
                    self._temp = None
                self._target = None
                self._sync()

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
        self._sync_guide_peer()
        self._check_preview()
        reason = self._sync()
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
        self._show_summary(extra, gate_reason=reason)

    def _show_summary(self, extra: str, *, gate_reason: Optional[str] = None) -> None:
        if self.info_text is None:
            return
        lines = self._ensure_step().summary_lines()
        if gate_reason is None:
            gate_reason = self._approval_block_reason()
        if gate_reason and gate_reason not in extra:
            lines.append(gate_reason)
        if extra:
            lines.append(extra)
        self.info_text.setPlainText("\n".join(lines))
