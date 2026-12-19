"""Regression tests for S3-UX-5-CARBON-VISION-RUN3B-POLISH (7 Run #3b live Slicer 5.8.1 defects)."""
from __future__ import annotations

import ast
from concurrent.futures import Future
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS
from typing import Any, List
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = ROOT / "slicer" / "ImplantVN"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (str(ROOT), str(EXTENSION_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_CLEANUP_EXACT_MODULES = frozenset({"ImplantVNLib", "qt", "ctk", "slicer"})
_CLEANUP_PREFIX_MODULES = ("ImplantVNLib.", "qt.", "ctk.", "slicer.", "slicer_")


def _is_ui_or_slicer_module(name: str) -> bool:
    return name in _CLEANUP_EXACT_MODULES or name.startswith(_CLEANUP_PREFIX_MODULES)


@pytest.fixture(scope="module", autouse=True)
def _restore_ui_and_slicer_sys_modules():
    """Keep ImplantVNLib/qt/ctk/slicer module imports from leaking past this test module."""
    before = {k: v for k, v in sys.modules.items() if _is_ui_or_slicer_module(k)}
    try:
        yield
    finally:
        for name in list(sys.modules):
            if _is_ui_or_slicer_module(name) and name not in before:
                sys.modules.pop(name, None)
        for name, mod in before.items():
            sys.modules[name] = mod


class _FakeSignal:
    def __init__(self) -> None:
        self._cbs: List[Any] = []

    def connect(self, cb: Any) -> None:
        self._cbs.append(cb)

    def disconnect(self, cb: Any) -> None:
        self._cbs = [x for x in self._cbs if x is not cb]

    def emit(self, *args: Any) -> None:
        for cb in list(self._cbs):
            cb(*args)


class _FakeWidget:
    NoFrame = 0

    def __init__(self, text: str = "") -> None:
        self.text = str(text)
        self.object_name = ""
        self.tooltip = ""
        self.placeholder = ""
        self.stylesheet = ""
        self.visible = True
        self.enabled = True
        self.min_height: Any = None
        self.max_height: Any = None
        self.size_policy: Any = None
        self.word_wrap = False
        self.range: Any = None
        self.text_visible: Any = None
        self.resizable: Any = None
        self.frame_shape: Any = None
        self.inner_widget: Any = None
        self.auto_fill: Any = None
        self.repaint_count = 0
        self.clicked = _FakeSignal()
        self.toggled = _FakeSignal()
        self.timeout = _FakeSignal()
        self.currentIndex = 0
        self.checked = False
        self.collapsed = False

    def setText(self, val: str) -> None:
        self.text = str(val)

    def setObjectName(self, name: str) -> None:
        self.object_name = str(name)

    def setToolTip(self, tip: str) -> None:
        self.tooltip = str(tip)

    def setPlaceholderText(self, val: str) -> None:
        self.placeholder = str(val)

    def setStyleSheet(self, qss: str) -> None:
        self.stylesheet = str(qss)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setMinimumHeight(self, h: int) -> None:
        self.min_height = int(h)

    def setMaximumHeight(self, h: int) -> None:
        self.max_height = int(h)

    def setSizePolicy(self, h: Any, v: Any) -> None:
        self.size_policy = (h, v)

    def setWordWrap(self, flag: bool) -> None:
        self.word_wrap = bool(flag)

    def setRange(self, lo: int, hi: int) -> None:
        self.range = (lo, hi)

    def setTextVisible(self, flag: bool) -> None:
        self.text_visible = bool(flag)

    def setWidgetResizable(self, flag: bool) -> None:
        self.resizable = bool(flag)

    def setFrameShape(self, shape: int) -> None:
        self.frame_shape = shape

    def setWidget(self, w: Any) -> None:
        self.inner_widget = w

    def setAutoFillBackground(self, flag: bool) -> None:
        self.auto_fill = bool(flag)

    def repaint(self) -> None:
        self.repaint_count += 1

    def connect(self, *_a: Any, **_kw: Any) -> None:
        pass

    def currentNode(self) -> None:
        return None

    def horizontalHeader(self) -> Any:
        return self

    def __getattr__(self, _name: str) -> Any:
        return lambda *_a, **_kw: None


class _FakeLayout:
    WrapAllRows = 1

    def __init__(self, _parent: Any = None) -> None:
        self.items: List[Any] = []
        self.spacing: Any = None
        self.margins: Any = None
        self.activated = 0

    def setContentsMargins(self, *args: Any) -> None:
        self.margins = args

    def setSpacing(self, s: int) -> None:
        self.spacing = s

    def setRowWrapPolicy(self, _p: Any) -> None:
        pass

    def addWidget(self, w: Any, *_a: Any) -> None:
        self.items.append(w)

    def addRow(self, *args: Any) -> None:
        self.items.extend(args)

    def addLayout(self, lay: Any) -> None:
        self.items.append(lay)

    def addStretch(self, _s: int = 1) -> None:
        pass

    def activate(self) -> None:
        self.activated += 1


# ---------------------------------------------------------------------------
# Ticket 1: Catch GuidePipelineError & WorkflowGateError cleanly in Step 7 UI
# ---------------------------------------------------------------------------
def test_ticket1_step7_catches_guide_pipeline_and_workflow_gate_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from ivn.guide_pipeline import GuidePipelineError
    from ImplantVNLib.logic.workflow_gate import WorkflowGateError
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.ui import implant_edit as ie_mod

    panel = object.__new__(gep.GuideExportPanel)
    panel._disposed = False
    panel._insertion_job = None
    panel._preview_future = None
    panel._package_job = None
    panel._suggestion_job = None
    panel._clinician_allowed = lambda: True
    panel._place = NS(setPlaceModeEnabled=Mock())
    panel.refresh = Mock()
    panel.sleeve_check_status = _FakeWidget()
    panel.insertion_status = _FakeWidget()
    panel.last_sleeve_check = object()
    panel.last_insertion = object()
    panel._clear_undercut_heatmap = Mock()
    panel._reset = Mock()

    # GuidePipelineError (no IOS vertices around sleeve)
    panel._registered_mesh = Mock(side_effect=GuidePipelineError("Không có đỉnh IOS quanh khe"))
    assert panel._on_check_sleeve_offset() is None
    assert panel.last_sleeve_check is None
    assert "BLOCKED · Cần ghép IOS–CBCT ở Bước 4" in panel.sleeve_check_status.text

    # WorkflowGateError on diagnostic check -> degrades cleanly, ZERO traceback
    panel._registered_mesh = Mock(side_effect=WorkflowGateError("Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ."))
    assert panel._on_check_sleeve_offset() is None
    assert panel.sleeve_check_status.text.startswith("BLOCKED · ")

    # _block_insertion formats unregistered-IOS errors with Step 4 guidance
    panel._block_insertion("Không có đỉnh IOS quanh khe")
    assert "BLOCKED · Cần ghép IOS–CBCT ở Bước 4" in panel.insertion_status.text

    # ImplantEditPanel._on_editor_change catches GuidePipelineError & WorkflowGateError cleanly
    edit = object.__new__(ie_mod.ImplantEditPanel)
    bundle = object()
    edit._bundle_ref = bundle
    edit._primary_stability_pose_key = None
    edit._clear_primary_stability_qc = Mock()
    edit._clear_autoplan = Mock()
    edit._stability_pose_key = lambda _ed: ("k",)
    edit.info_label = _FakeWidget()
    edit.session = NS(demo_bundle=bundle, demo_mode=True, draft_implant_pose=None)
    edit.editor = NS(preview_only=True, current_pose=object())
    edit._shell_refresh = Mock(side_effect=GuidePipelineError("Không có đỉnh IOS quanh khe"))
    edit.refresh = Mock()
    edit._on_editor_change()
    assert "BLOCKED · Cần ghép IOS–CBCT ở Bước 4" in edit.info_label.text

    edit._shell_refresh = Mock(side_effect=WorkflowGateError("Cần ca mẫu, vị trí implant hiện hành"))
    edit._on_editor_change()
    assert edit.info_label.text.startswith("BLOCKED: ")


# ---------------------------------------------------------------------------
# Ticket 2: Visible progress indicator & processEvents flush before sync work
# ---------------------------------------------------------------------------
def test_ticket2_busy_indicator_flushed_before_open_case_and_export_pdf(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from ImplantVNLib.ui import main_shell as ms
    from scripts.doctor_qa_e2e import _PROGRESS_HINTS

    events: List[Any] = []
    cursor_stack: List[Any] = []
    process_flags: List[Any] = []

    class _FakeApp:
        @staticmethod
        def setOverrideCursor(cur: Any) -> None:
            cursor_stack.append(cur)
            events.append(("cursor_on", cur))

        @staticmethod
        def restoreOverrideCursor() -> None:
            cursor_stack.pop()
            events.append(("cursor_off",))

        @staticmethod
        def processEvents(*args: Any) -> None:
            process_flags.append(args)
            events.append(("processEvents", shell._status_label.text, shell._busy_progress.visible))

    fake_qt = NS(
        QApplication=_FakeApp,
        Qt=NS(WaitCursor="WAIT"),
        QEventLoop=NS(ExcludeUserInputEvents=1),
    )
    monkeypatch.setattr(ms, "qt", fake_qt)

    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._status_label = _FakeWidget()
    shell._busy_progress = _FakeWidget()
    shell._busy_progress.setVisible(False)
    shell._busy_cursor_active = False
    shell._demo_case_combo = NS(currentData="real_lower")
    shell.chairside = NS(
        message=_FakeWidget(),
        inline_status=_FakeWidget(),
        show_message=lambda t: shell.chairside.message.setText(t),
        prepare_masks=Mock(),
        reset_scroll=Mock(),
    )
    shell.decision_panel = NS(clear=Mock())
    shell._before_case_change = Mock()
    shell._bind_session_case = Mock()
    shell._loaded_disclaimer = lambda: "ESTIMATED"
    shell.refresh = Mock()
    shell._actor_id = lambda: "BAC-SI"
    shell.pdf_output_dir = tmp_path
    shell.session = NS(
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
        demo_mode=True,
        demo_scene=None,
        is_real_case=lambda: True,
        is_clinic_case=lambda: False,
        export_draft_report=lambda d: (
            events.append(("export_draft", shell._status_label.text, shell._busy_progress.visible))
            or (d / "draft.pdf")
        ),
    )
    shell.demo_loader = lambda key: events.append(
        ("load", key, shell._status_label.text, shell._busy_progress.visible)
    )

    shell._on_load_demo()
    load_ev = [e for e in events if e[0] == "load"][0]
    assert any(h in load_ev[2] for h in _PROGRESS_HINTS)
    assert load_ev[3] is True
    assert shell._busy_progress.visible is False
    assert cursor_stack == []
    assert shell._status_label.text.startswith("Đã nạp ca REAL_LOWER")
    assert shell.chairside.reset_scroll.call_count == 1
    assert any(e[0] == "processEvents" and "Đang nạp ca" in e[1] and e[2] is True for e in events)

    events.clear()
    out = shell._on_export_pdf()
    assert out == tmp_path / "draft.pdf"
    exp_ev = [e for e in events if e[0] == "export_draft"][0]
    assert any(h in exp_ev[1] for h in _PROGRESS_HINTS)
    assert exp_ev[1].startswith("Đang xử lý")
    assert exp_ev[2] is True
    assert shell._busy_progress.visible is False
    assert cursor_stack == []
    assert shell._status_label.text.startswith("Đã xuất PDF Nháp")


# ---------------------------------------------------------------------------
# Ticket 3: Blank scrolled-past sidebar reset on case switch & go_step()
# ---------------------------------------------------------------------------
def test_ticket3_chairside_reset_scroll_activates_layout_and_runs_on_case_switch_and_go_step() -> None:
    from ImplantVNLib.ui.chairside_panel import ChairsidePanel
    from ImplantVNLib.ui import main_shell as ms

    class _FakeBar:
        def __init__(self) -> None:
            self.value = 420
            self.slider_pos = 420

        def setValue(self, v: int) -> None:
            self.value = int(v)

        def setSliderPosition(self, v: int) -> None:
            self.slider_pos = int(v)

    bar = _FakeBar()
    layout = _FakeLayout()
    content = NS(layout=lambda: layout)
    scroll = NS(widget=lambda: content, verticalScrollBar=lambda: bar)

    cp = object.__new__(ChairsidePanel)
    cp.scroll = scroll
    cp.reset_scroll()
    assert layout.activated == 1
    assert bar.value == 0
    assert bar.slider_pos == 0

    # Context switch on demo_bundle change triggers reset_scroll() after _sync updates widgets.
    gate = NS(is_intake_blocked=False, step_status=lambda _i: NS(artifacts=(), title_vi="T", state_label_vi="AI", provenance_badge="", state="draft_ai"))
    b1 = NS(pathway="mandible", case_id="C1", is_real=True, data_kind="real_sample")
    b2 = NS(pathway="maxilla", case_id="C2", is_real=True, data_kind="real_sample")
    cp.shell = NS(_closing=False, _loading=False, _step_stack=_FakeWidget(), _flow_layout=NS(indexOf=lambda _w: 0, insertWidget=Mock()), _case_picker=_FakeWidget(), _advanced=NS(layout=lambda: NS(indexOf=lambda _w: 0, insertWidget=Mock()), setVisible=Mock()), implant_edit_panel=NS(editor=None, size_box=_FakeWidget(), size_home=NS(indexOf=lambda _w: 0, insertWidget=Mock()), catalog_title=_FakeWidget(), catalog_combo=NS(count=0, setVisible=Mock())), guide_export_panel=NS(_preview_future=None, _package_job=None, _drill_available=lambda: False))
    cp.session = NS(gate=gate, demo_bundle=b1, workflow_mode="demo", layers=NS(mode="clinician"), current_step=3, demo_mode=True, real_fdi_confirmed=None, is_real_case=lambda: True, is_clinic_case=lambda: False, step_available=lambda _i: True, step_available_strict=lambda _i: False, needs_clinic_segmentation=lambda: False)
    cp.page = 1
    cp.tool = None
    cp._context = (id(gate), id(b1), "demo", "clinician")
    cp._last_view_mode = (True, False, 1, None, 3)
    cp.advanced = NS(checked=True)
    cp.cancel = Mock()
    cp.technical_step = Mock()
    cp.case = _FakeWidget()
    cp.body = _FakeWidget()
    cp.nav = _FakeWidget()
    cp.inline = _FakeWidget()
    cp.change = _FakeWidget()
    cp.back = _FakeWidget()
    cp.undo = _FakeWidget()
    cp.redo = _FakeWidget()
    cp.save = _FakeWidget()
    cp.open_session = _FakeWidget()
    cp.next_action = _FakeWidget()
    cp.show_message = Mock()
    cp.pages = {i: _FakeWidget() for i in range(1, 5)}
    cp.title = _FakeWidget()
    cp.close_tool = _FakeWidget()
    cp.intake = _FakeWidget()
    cp.implant = _FakeWidget()
    cp._session_target = lambda _a: None
    cp._syncing = False
    cp.reset_scroll = Mock()

    cp.session.demo_bundle = b2
    cp.refresh()
    cp.reset_scroll.assert_called_once()

    # main_shell.go_step() calls chairside.reset_scroll() when navigation succeeds.
    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._tabs = NS(setCurrentIndex=Mock())
    shell.chairside = NS(advanced=NS(checked=True), reset_scroll=Mock())
    shell.session = NS(current_step=7, step_available=lambda _i: True, layers=NS(mode="clinician"))

    def _select(idx: int) -> None:
        shell.session.current_step = idx

    shell._on_select_step = _select
    assert shell.go_step(3) is True
    shell.chairside.reset_scroll.assert_called_once()


# ---------------------------------------------------------------------------
# Ticket 4: Step 7 input min-height >= 26px + QSizePolicy.Minimum + vertical CTA stack
# ---------------------------------------------------------------------------
def test_ticket4_guide_panel_input_heights_and_vertical_cta_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    from ImplantVNLib.ui import guide_export_panel as gep

    created_vlayouts: List[_FakeLayout] = []
    created_hlayouts: List[_FakeLayout] = []

    class _VL(_FakeLayout):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            created_vlayouts.append(self)

    class _HL(_FakeLayout):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            created_hlayouts.append(self)

    class _FakeQt:
        QFormLayout = _FakeLayout
        QVBoxLayout = _VL
        QHBoxLayout = _HL
        QSizePolicy = NS(Ignored=0, Fixed=1, Expanding=2, Minimum=3)
        Qt = NS(PlainText=0, RichText=1)

        def __getattr__(self, _name: str) -> Any:
            return _FakeWidget

    monkeypatch.setitem(sys.modules, "qt", _FakeQt())
    monkeypatch.setitem(sys.modules, "ctk", NS(ctkCollapsibleButton=_FakeWidget))
    monkeypatch.setitem(sys.modules, "slicer", NS(qMRMLNodeComboBox=_FakeWidget, qSlicerMarkupsPlaceWidget=_FakeWidget, mrmlScene=object()))
    monkeypatch.setattr(gep.GuideExportPanel, "refresh", lambda self: None)

    panel = gep.GuideExportPanel(NS(demo_bundle=None, is_real_case=lambda: False))
    try:
        for key, (field, _lbl) in panel.fields.items():
            assert field.min_height >= 26, key
            assert field.size_policy[1] == _FakeQt.QSizePolicy.Minimum, key
        assert panel.opening_side.min_height >= 26
        assert panel.opening_side.size_policy[1] == _FakeQt.QSizePolicy.Minimum
        assert panel.insertion_mode.min_height >= 26
        assert panel.insertion_mode.size_policy[1] == _FakeQt.QSizePolicy.Minimum
        assert panel.drill_kit.min_height >= 26
        for spin in (*panel.direction_spins, *panel.margins):
            assert spin.min_height >= 26
            assert spin.size_policy[1] == _FakeQt.QSizePolicy.Minimum

        # preview_button & export_button stacked in a QVBoxLayout (never side-by-side in QHBoxLayout)
        assert any(
            panel.preview_button in lay.items and panel.export_button in lay.items
            for lay in created_vlayouts
        )
        assert not any(
            panel.preview_button in lay.items and panel.export_button in lay.items
            for lay in created_hlayouts
        )
        assert panel.export_button.text == gep.EXPORT_BUTTON_TEXT
        assert panel.export_button.min_height >= 28
        assert panel.export_button.size_policy[0] == _FakeQt.QSizePolicy.Expanding
        assert panel.preview_button.min_height >= 28
        assert panel.preview_button.size_policy[0] == _FakeQt.QSizePolicy.Expanding
    finally:
        panel._executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Ticket 5: Top QC drawer max_height=280 & compact vertical Audit QC dashboard
# ---------------------------------------------------------------------------
def test_ticket5_qc_dashboard_drawer_height_and_compact_audit_mode() -> None:
    from ImplantVNLib.ui import case_qc_dashboard as qcd

    fake_qt = NS(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QScrollArea=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )

    # Default remains 180px for full backward compatibility.
    d_default = qcd.StudioCaseQcDashboard(qt_module=fake_qt)
    assert d_default.widget.max_height == 180
    assert d_default._compact is False

    # Topbar drawer gets 280px so 5-7 domains show without crushing 4-Up.
    d_drawer = qcd.StudioCaseQcDashboard(qt_module=fake_qt, max_height=280)
    assert d_drawer.widget.max_height == 280
    assert d_drawer.title_label.word_wrap is True
    assert d_drawer.overall_badge.word_wrap is True

    # Narrow 374px Audit tab uses compact vertical layout & non-crushed scroll area.
    d_compact = qcd.StudioCaseQcDashboard(qt_module=fake_qt, max_height=460, compact=True)
    assert d_compact.widget.max_height == 460
    assert d_compact._compact is True
    assert d_compact.cards_scroll.min_height >= 180
    assert set(d_compact.card_rows.keys()) == set(qcd.QC_DOMAIN_KEYS)


# ---------------------------------------------------------------------------
# Ticket 6: Clean Vietnamese copy for config filenames, T17..T25, audit logs
# ---------------------------------------------------------------------------
def test_ticket6_clinical_vietnamese_sanitization_and_audit_log_formatting() -> None:
    from ImplantVNLib.ui import main_shell as ms
    from scripts.doctor_qa_e2e import PhiF06UiAuditor

    raw = (
        "Bước 7 (Ứng viên implant) còn thiếu: "
        "File giá trị đã duyệt: Chưa có file giá trị đã duyệt: real_case_unlock.local.json; "
        "T17 prosthetic.cement_spacer_mm (mm) chưa được duyệt; "
        "T18 prosthetic.screw_channel_diameter_mm (mm) chưa được duyệt; "
        "T19 crown_tibase.min_thickness_mm (mm) chưa được duyệt; "
        "T20 safety.min_implant_nerve_distance_mm (mm) chưa được duyệt; "
        "T23 safety.min_adjacent_tooth_distance_mm (mm) chưa được duyệt; "
        "T25 layers.safety_margin_mm (mm) chưa được duyệt; "
        "config/real_price_list.local.json"
    )
    cleaned = ms._format_clinician_missing_note(7, raw)
    for forbidden in (
        "real_case_unlock.local.json",
        "real_price_list.local.json",
        "File giá trị đã duyệt: Chưa có file giá trị đã duyệt:",
        "prosthetic.cement_spacer_mm",
        "prosthetic.screw_channel_diameter_mm",
        "crown_tibase.min_thickness_mm",
        "safety.min_implant_nerve_distance_mm",
        "safety.min_adjacent_tooth_distance_mm",
        "layers.safety_margin_mm",
        "T17",
        "T25",
    ):
        assert forbidden not in cleaned, forbidden
    assert "\n• " in cleaned
    assert "khoảng hở xi măng mão sứ" in cleaned
    assert "biên an toàn hiển thị" in cleaned

    line = ms._format_audit_log_entry_vi(
        {"t": "2026-12-19", "artifact": "segmentation", "from": None, "to": "draft_ai", "by": "system", "note": "create"}
    )
    assert "Phân đoạn giải phẫu" in line
    assert "Khởi tạo → Bản nháp AI" in line
    assert "Hệ thống" in line
    assert "->" not in line and "by=" not in line and "draft_ai" not in line

    auditor = PhiF06UiAuditor()
    assert auditor.scan_string(cleaned, widget_name="ticket6.missing") == cleaned
    assert auditor.scan_string(line, widget_name="ticket6.audit") == line
    assert auditor.summary()["passed"] is True

    # Source check: Audit tab header no longer exposes "(ivn.review)"
    src = (EXTENSION_DIR / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    assert "(ivn.review)" not in src


# ---------------------------------------------------------------------------
# Ticket 7: Escaped mnemonic '&&', shortened Audit step badges, hidden 2D MPR white ring
# ---------------------------------------------------------------------------
def test_ticket7_mnemonic_short_audit_badges_and_mpr_ring_tuning() -> None:
    from ImplantVNLib.ui import implant_edit as ie_mod
    from ImplantVNLib.ui import main_shell as ms

    src = (EXTENSION_DIR / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    assert '_mn("Rà soát & duyệt bước (Kiểm định chặt)")' in src

    st = NS(
        index=7,
        title_vi="Ứng viên Implant, Thiếu xương & Mô phỏng ghép",
        state_label_vi="Bị khóa",
        provenance_badge="draft_ai",
    )
    btn_txt, btn_tip = ms._format_audit_step_button_text(st, available=False)
    assert "&&" in btn_txt or "&" not in btn_txt
    assert btn_txt.startswith("🔒 7.")
    assert btn_txt.endswith("[Khóa]")
    assert len(btn_txt) <= 42
    assert "Ứng viên Implant, Thiếu xương & Mô phỏng ghép" in btn_tip
    assert "draft_ai" in btn_tip

    calls: List[Any] = []
    tdisp = NS(
        SetEditorSliceIntersectionVisibility=lambda v: calls.append(("slice_vis", v)),
        SetLineWidth=lambda w: calls.append(("line_w", w)),
        SetEditorScalingSliceEnabled=lambda v: calls.append(("scale_slice", v)),
    )
    scene = NS(transform_node=NS(GetDisplayNode=lambda: tdisp))
    ie_mod.tune_mpr_interaction_ring(scene, show_slice_ring=False)
    assert ("slice_vis", False) in calls
    assert ("scale_slice", False) in calls

    calls.clear()
    ie_mod.tune_mpr_interaction_ring(scene, show_slice_ring=True)
    assert ("slice_vis", True) in calls
    assert ("line_w", 1) in calls


# ---------------------------------------------------------------------------
# AST & Py3.9 syntax sanity across all 6 owned UI files
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rel_path",
    [
        "slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py",
        "slicer/ImplantVN/ImplantVNLib/ui/main_shell.py",
        "slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py",
        "slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py",
        "slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py",
        "slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py",
    ],
)
def test_edited_ui_files_parse_py39_and_no_bare_pythonqt_calls(rel_path: str) -> None:
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path, feature_version=(3, 9))
    assert isinstance(tree, ast.Module)
    # Guard against calling PythonQt properties like .text()/.currentIndex()/.isVisible() issues on new lines
    assert re.search(r"self\.opening_side\.currentIndex\(\)", src) is None
    assert re.search(r"self\.insertion_mode\.currentIndex\(\)", src) is None
    assert re.search(r"self\.handles_check\.checked\(\)", src) is None


# ---------------------------------------------------------------------------
# Adversarial pre-audit regressions (PythonQt, re-entrancy, closing, sanitization)
# ---------------------------------------------------------------------------
def test_adversarial_busy_indicator_qcursor_destroyed_widgets_and_closing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ImplantVNLib.ui import main_shell as ms

    cursor_args: List[Any] = []
    proc_calls: List[Any] = []
    export_calls: List[str] = []

    class _FakeCursor:
        def __init__(self, shape: Any) -> None:
            self.shape = shape

    class _FakeApp:
        @staticmethod
        def setOverrideCursor(cur: Any) -> None:
            cursor_args.append(cur)

        @staticmethod
        def restoreOverrideCursor() -> None:
            cursor_args.append("RESTORE")

        @staticmethod
        def processEvents(*args: Any) -> None:
            proc_calls.append(args)
            if args:
                raise ValueError("enum coercion failed in PythonQt")

    fake_qt = NS(
        QApplication=_FakeApp,
        QCursor=_FakeCursor,
        Qt=NS(WaitCursor=3),
        QEventLoop=NS(ExcludeUserInputEvents=1),
    )
    monkeypatch.setattr(ms, "qt", fake_qt)

    class _DestroyedWidget(_FakeWidget):
        def repaint(self) -> None:
            raise ValueError("Trying to call repaint on a destroyed QLabel")

        def setVisible(self, _flag: bool) -> None:
            raise ValueError("Trying to call setVisible on a destroyed QProgressBar")

    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._busy_cursor_active = False
    shell._status_label = _FakeWidget()
    shell._busy_progress = _DestroyedWidget()
    shell.chairside = NS(
        message=_DestroyedWidget(),
        inline_status=_DestroyedWidget(),
        show_message=lambda _t: None,
    )
    shell.pdf_output_dir = tmp_path
    shell.session = NS(
        layers=NS(mode="clinician"),
        gate=NS(is_intake_blocked=False),
        demo_mode=True,
        is_real_case=lambda: True,
        is_clinic_case=lambda: False,
        export_draft_report=lambda d: (export_calls.append("draft") or (d / "draft.pdf")),
    )

    out = shell._on_export_pdf()
    assert out == tmp_path / "draft.pdf"
    assert isinstance(cursor_args[0], _FakeCursor) and cursor_args[0].shape == 3
    assert cursor_args[-1] == "RESTORE"
    assert shell._loading is False
    assert shell._busy_cursor_active is False
    assert len(proc_calls) == 2 and proc_calls[0] == (1,) and proc_calls[1] == ()

    # Destroyed primary _status_label aborts export cleanly & resets _loading/cursor
    export_calls.clear()
    shell._status_label = _DestroyedWidget()
    assert shell._on_export_pdf() is None
    assert export_calls == []
    assert shell._loading is False
    assert shell._busy_cursor_active is False
    shell._status_label = _FakeWidget()

    # Re-entrancy guard when _loading is True
    export_calls.clear()
    shell._loading = True
    assert shell._on_export_pdf() is None
    assert export_calls == []

    # Abort export cleanly if window closes during processEvents
    shell._loading = False

    def _close_on_process(*_args: Any) -> None:
        shell._closing = True

    monkeypatch.setattr(_FakeApp, "processEvents", staticmethod(_close_on_process))
    assert shell._on_export_pdf() is None
    assert export_calls == []
    assert shell._loading is False
    assert shell._busy_cursor_active is False


def test_adversarial_sanitization_guard_overwrite_and_mpr_noncallable() -> None:
    from ivn.guide_pipeline import GuidePipelineError
    from ImplantVNLib.logic.workflow_gate import WorkflowGateError
    from ImplantVNLib.ui import guide_export_panel as gep
    from ImplantVNLib.ui import implant_edit as ie_mod
    from ImplantVNLib.ui import main_shell as ms
    from scripts.doctor_qa_e2e import PhiF06UiAuditor

    # Windows backslash config paths sanitized cleanly without leaving stray 'config\\'
    win_msg = ms._sanitize_catalog_path_note(
        "Thiếu config\\real_case_unlock.local.json và config\\catalogs\\catalog_registry.local.json"
    )
    assert "config\\" not in win_msg
    assert "real_case_unlock.local.json" not in win_msg
    assert "catalog_registry.local.json" not in win_msg

    # Audit log sanitizes host paths / config keys / HU leaks in actor and freeform note
    ev_line = ms._format_audit_log_entry_vi(
        {
            "t": "2026-12-19",
            "artifact": "guide",
            "from": "draft_ai",
            "to": "rejected",
            "by": "C:\\Users\\Clinic\\doctor",
            "note": "Thiếu config\\real_price_list.local.json và T17 prosthetic.cement_spacer_mm (mm)",
        }
    )
    assert "real_price_list.local.json" not in ev_line
    assert "prosthetic.cement_spacer_mm" not in ev_line
    assert "C:\\Users\\Clinic" not in ev_line
    auditor = PhiF06UiAuditor()
    assert auditor.scan_string(ev_line, widget_name="audit.sanitized") == ev_line
    assert auditor.summary()["passed"] is True

    # Double-BLOCKED IOS message is normalized once
    pre_blocked = "BLOCKED: Không có đỉnh IOS quanh khe"
    res = gep._format_step7_blocked_status(pre_blocked)
    assert res.startswith("BLOCKED · Cần ghép IOS–CBCT ở Bước 4 (Không có đỉnh IOS quanh khe)")
    assert "BLOCKED:" not in res
    assert gep._format_step7_blocked_status(res) == res

    # ImplantEditPanel._guard preserves GuidePipelineError/WorkflowGateError message across refresh()
    edit = object.__new__(ie_mod.ImplantEditPanel)
    edit._syncing = False
    edit.editor = object()
    edit.session = NS(layers=NS(mode="clinician"))
    edit.info_label = _FakeWidget()
    edit.refresh = lambda: edit._set_info("Bước 7 mở bình thường")
    edit._guard(lambda: (_ for _ in ()).throw(GuidePipelineError("Không có đỉnh IOS quanh khe")))
    assert "BLOCKED · Cần ghép IOS–CBCT ở Bước 4" in edit.info_label.text
    edit._guard(lambda: (_ for _ in ()).throw(WorkflowGateError("Cần ca mẫu")))
    assert edit.info_label.text == "BLOCKED: Cần ca mẫu"

    # Non-callable GetDisplayNode safely ignored
    ie_mod.tune_mpr_interaction_ring(NS(transform_node=NS(GetDisplayNode="not_callable")), show_slice_ring=False)
