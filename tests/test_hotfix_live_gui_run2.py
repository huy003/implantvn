"""Regression tests for HOTFIX-LIVE-GUI-RUN2-FIX (3 Run #2 Slicer 5.8.1 live-GUI defects)."""
from __future__ import annotations

import ast
from concurrent.futures import Future
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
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


class _FakeLabel:
    def __init__(self, text: str = "") -> None:
        self.text = text

    def setText(self, value: str) -> None:
        self.text = str(value)

    def setToolTip(self, _value: str) -> None:
        pass


class _FakeCombo:
    def __init__(self) -> None:
        self.items: list[str] = []
        self.currentIndex = 0
        self.enabled = True

    def blockSignals(self, _flag: bool) -> bool:
        return False

    def clear(self) -> None:
        self.items.clear()

    def addItems(self, items) -> None:
        self.items.extend(items)

    def setCurrentIndex(self, idx: int) -> None:
        self.currentIndex = int(idx)

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)


def test_main_shell_select_step_missing_note_clean_under_phi_f06_auditor() -> None:
    """Issue #3: all steps 1..9 pass strict PhiF06UiAuditor with zero rule weakening."""
    from ImplantVNLib.ui import main_shell as ms
    from scripts.doctor_qa_e2e import PhiF06UiAuditor

    auditor = PhiF06UiAuditor()
    shell = object.__new__(ms.ImplantVNShellView)
    shell._loading = False
    shell._closing = False
    shell._status_label = _FakeLabel()
    shell.chairside = None
    shell.decision_panel = NS(clear=Mock())
    shell.session = NS(
        demo_mode=True,
        demo_scene=None,
        layers=NS(mode="clinician"),
        select_step=Mock(),
        bind_demo_decision_panel=Mock(),
        missing_note=lambda idx: f"Bước {idx} thiếu dữ liệu demo",
    )
    shell._actor_id = lambda: "BAC-SI-TAI-MAY"
    shell._step_open_or_explain = lambda _idx: True
    shell._auto_adjust_bone_opacity_for_step = Mock()
    shell.refresh = Mock()

    for step_idx in range(1, 10):
        shell._on_select_step(step_idx)
        msg = shell._status_label.text
        assert msg.startswith(f"Đang mở Bước {step_idx}.")
        assert len(msg) < 90
        scanned = auditor.scan_string(msg, widget_name=f"shell._status_label.step{step_idx}")
        assert scanned == msg
        assert "REDACTED" not in scanned

    summary = auditor.summary()
    assert summary["passed"] is True
    assert summary["phi_violations_count"] == 0
    assert summary["f06_violations_count"] == 0

    # Confirm strict PHI rules were NOT weakened at all.
    strict = PhiF06UiAuditor()
    assert "phi_text" in strict._detect_categories("Đỗ Minh Tuấn")
    assert "phi_text" in strict._detect_categories("do - thiếu")
    assert "phi_text" in strict._detect_categories("Bệnh nhân Nguyễn Văn An")
    assert "phi_text" in strict._detect_categories("Đang mở Bước 7. (xem tự do — thiếu dữ liệu; xem chi tiết bên dưới)")


def test_reg_panel_refresh_preserves_premarked_auto_done_for_on_reopen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #1: refresh() must keep _auto_done_for when session_adapter.install() pre-marked bundle."""
    from ImplantVNLib.logic import reg_step
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui import reg_panel as rp

    b_lower = NS(
        case_id="C-LOW",
        case_key="real_lower",
        site_fdi=46,
        pathway="mandible",
        is_real=True,
        data_kind="real_sample",
        masks={"lower_teeth": np.ones((2, 2, 2), dtype=bool)},
        meshes=[NS(name="Mandibular_Jaw_Scan")],
    )
    b_upper = NS(
        case_id="C-UP",
        case_key="real_upper",
        site_fdi=16,
        pathway="maxilla",
        is_real=True,
        data_kind="real_sample",
        masks={"upper_teeth": np.ones((2, 2, 2), dtype=bool)},
        meshes=[NS(name="Maxilla_Jaw_Scan")],
    )
    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(b_lower)
    session.approved_values = lambda: NS(values={}, has=lambda _k: False)  # type: ignore[method-assign]

    panel = rp.RegistrationPanel.__new__(rp.RegistrationPanel)
    panel._disposed = False
    panel._auto_gen = 0
    panel._auto_job = None
    panel.session = session
    panel._bundle = None
    panel._model = None
    panel._mesh_index = 0
    panel._auto_pose = None
    panel._base_pose = None
    panel._preview_pose = None
    panel._auto_done_for = b_lower  # exact contract set by session_adapter.install()
    panel.last_proposal = None
    panel._markup_nodes = []
    panel._transform_node = None
    panel._transform_observer = None
    panel._scene_observer = None
    panel._bite_preview_nodes = []
    panel._ext_reference_node = None
    panel._ext_bite_node = None
    panel._ext_node_observers = []
    panel._bite_mode = _FakeCombo()
    panel._bite_mesh = _FakeCombo()
    panel._reference_mesh = _FakeCombo()
    panel._mesh = _FakeCombo()
    panel._bite_status = _FakeLabel()
    panel._status = _FakeLabel()
    panel._count = _FakeLabel()
    panel._bite_group = NS(collapsed=True)
    panel._tooth_count = NS(blockSignals=lambda _f: False, setValue=Mock())
    panel._timer = NS(stop=Mock())
    panel._manual = NS(setEnabled=Mock())
    panel._p2v_btn = NS(setEnabled=Mock())
    panel._dragger = NS(checked=False, blockSignals=lambda _f: False, setChecked=Mock(), setEnabled=Mock())
    panel._zero_axes = Mock()
    panel._sync_ios_mesh_visibility = Mock()
    panel._display_pose = Mock()
    panel._updating = False
    panel._preset = None
    panel._bite_preset = None
    panel.widget = NS(setVisible=Mock(), setEnabled=Mock())
    auto_calls: list[str] = []
    panel._auto_propose = Mock(side_effect=lambda **_kw: auto_calls.append(session.demo_bundle.case_key))

    preset_stub = object()
    monkeypatch.setattr(reg_step, "load_registration_preset", lambda **_kw: preset_stub)
    monkeypatch.setattr(reg_step, "load_bite_preset", lambda **_kw: object())

    # Reopened real_lower already pre-marked by session_adapter.install() -> MUST NOT spawn zombie worker.
    panel.refresh()
    assert panel._bundle is b_lower
    assert panel._auto_done_for is b_lower
    assert auto_calls == []

    # Switching to real_upper (not pre-marked) -> resets _auto_done_for and triggers auto-reg once.
    session.load_real_bundle(b_upper)
    panel.refresh()
    assert panel._bundle is b_upper
    assert panel._auto_done_for is b_upper
    assert auto_calls == ["real_upper"]


def test_guide_insertion_sets_and_clears_busy_status_and_detector_sees_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #2: _insertion_job announces visible busy status matching _PROGRESS_HINTS."""
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel, _INSERTION_BUSY_STATUS
    from scripts.doctor_qa_e2e import _InSlicerDoctorQARunner

    panel = object.__new__(GuideExportPanel)
    panel._disposed = False
    panel._insertion_job = None
    panel._insertion_error = None
    panel._preview_future = None
    panel._package_job = None
    panel._suggestion_job = None
    panel._revision = 1
    panel._context = ("ctx",)
    panel._place = NS(setPlaceModeEnabled=Mock())
    panel._insertion_timer = NS(start=Mock(), stop=Mock())
    panel.status = _FakeLabel()
    panel.insertion_status = _FakeLabel()
    panel.sleeve_check_status = _FakeLabel()
    panel._clinician_allowed = lambda: True
    panel._auto_mode = lambda: True
    panel.session = NS(current_real_pose=lambda: object())
    panel._registered_mesh = lambda: (np.zeros((3, 3)), np.array([[0, 1, 2]]))
    panel._manual_offset_override = lambda: None
    panel._snapshot = lambda: NS()
    panel._implant_plan = lambda: NS()
    panel._opt = lambda _k, d: d
    panel._export_key = lambda: ("ctx",)
    panel.refresh = Mock()
    panel._input_changed = Mock()
    panel._reset_insertion = Mock()
    panel._clear_undercut_heatmap = Mock()

    fut: Future = Future()
    panel._executor = NS(submit=lambda *_a, **_kw: fut)

    panel._check_insertion()
    assert panel.status.text == _INSERTION_BUSY_STATUS
    assert "Đang đo vùng lẹm" in panel.insertion_status.text

    # DoctorQA _has_progress_indicator detects insertion_status AND reg_panel._status even alone.
    runner = object.__new__(_InSlicerDoctorQARunner)
    runner.cw = NS(
        shell=NS(
            chairside=NS(cancel_btn=NS(visible=False)),
            _status_label=_FakeLabel(""),
            reg_panel=NS(_status=_FakeLabel("")),
            guide_export_panel=NS(status=_FakeLabel(""), insertion_status=_FakeLabel(panel.insertion_status.text)),
            prosthetic_panel=None,
            implant_edit_panel=None,
        )
    )
    assert runner._has_progress_indicator() is True

    runner.cw.shell.guide_export_panel.insertion_status.setText("")
    assert runner._has_progress_indicator() is False
    runner.cw.shell.reg_panel._status.setText("Đang ghép tự động IOS–CBCT ở nền…")
    assert runner._has_progress_indicator() is True

    # _finish_insertion clears busy text on status when job finishes (stale context path).
    fut.set_result(NS())
    panel._revision = 2  # trigger stale-context early return
    panel._finish_insertion()
    assert panel.status.text == ""
    assert panel._insertion_job is None

    # _cancel_insertion clears _INSERTION_BUSY_STATUS, but preserves unrelated user-facing messages.
    panel._insertion_job = (Future(), 2, ("ctx",))
    panel.status.setText(_INSERTION_BUSY_STATUS)
    panel._cancel_insertion()
    assert panel.status.text == ""

    panel._insertion_job = (Future(), 2, ("ctx",))
    panel.status.setText("XEM TRƯỚC NHÁP (0.38mm) — Đã hiển thị máng")
    panel._cancel_insertion()
    assert panel.status.text == "XEM TRƯỚC NHÁP (0.38mm) — Đã hiển thị máng"


def test_doctor_qa_e2e_multi_cleanup_and_pre_drag_registration_guards() -> None:
    """Issues #1 & #2: harness clears multi_implant_drafts before guide_preview and guards _drag_pose."""
    source = (SCRIPTS_DIR / "doctor_qa_e2e.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Confirm multi_implant finally detaches observers before removing temp nodes and clears drafts before guide_preview.
    assert 'getattr(mp, "_clear_rows", None)' in source
    assert "shell.session.multi_implant_drafts = ()" in source
    assert source.index("clear_rows()") < source.index("scene.RemoveNode(node)")
    assert source.index("multi_implant_drafts = ()") < source.index("guide_preview")

    # Confirm pre-_drag_pose guard fails closed before reading IOS vertices and falls back to insertion_status.
    assert "auto-registration still busy before _drag_pose" in source
    assert "registration missing/unapplied before _drag_pose" in source
    assert source.index("registration missing/unapplied before _drag_pose") < source.index("_drag_pose(shell, reg._model)")
    assert "detail = g_status_txt or ins_status_txt" in source

    # Confirm every wait_auto call passes explicit timeout_s.
    wait_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "wait_auto"
    ]
    assert len(wait_calls) >= 4
    for call in wait_calls:
        kw_names = {kw.arg for kw in call.keywords}
        assert "timeout_s" in kw_names


def test_doctor_qa_pre_drag_guard_fails_closed_when_unregistered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Behavioral proof that _run_persona_a_case refuses to call _drag_pose with unregistered model."""
    from scripts import doctor_qa_e2e as dqa

    class _Btn:
        def __init__(self, enabled: bool = True, on_click=None) -> None:
            self.enabled = enabled
            self._on_click = on_click

        def click(self) -> None:
            if self._on_click is not None:
                self._on_click()

    bundle = NS(case_key="real_upper", pathway="maxilla")
    unreg_model = NS(GetParentTransformNode=lambda: None)
    reg = NS(
        auto_busy=False,
        last_proposal=None,
        _auto_btn=_Btn(enabled=True, on_click=lambda: None),
        _model=unreg_model,
        _status=_FakeLabel("UNKNOWN (không áp dụng)"),
        wait_auto=Mock(),
    )
    session = NS(demo_bundle=bundle, demo_mode=True, real_seed=None)
    shell = NS(
        session=session,
        reg_panel=reg,
        chairside=NS(advanced=NS(checked=True)),
        _step_buttons={i: _Btn() for i in range(1, 10)},
        open_case=Mock(),
        implant_edit_panel=NS(editor=NS(pending=False, report_is_current=True)),
    )
    chrome = NS(
        welcome=NS(open_lower_btn=_Btn(enabled=False)),
        topbar=NS(mode_toggle_btn=_Btn(), layout_buttons={}),
    )

    drag_called = []
    fake_chain = types.ModuleType("slicer_e2e_real_chain")
    fake_chain._drag_pose = lambda *_a, **_kw: drag_called.append(True)
    fake_sinus = types.ModuleType("slicer_sinus_graft_check")
    fake_sinus._air_seeds = lambda *_a, **_kw: []
    fake_sinus._mark = lambda *_a, **_kw: None
    fake_multi = types.ModuleType("slicer_multi_implant_check")
    fake_multi._inputs = lambda *_a, **_kw: ((), {}, {}, {})
    fake_l5 = types.ModuleType("slicer_l5_widgets_check")
    fake_l5._add_points = lambda *_a, **_kw: None
    fake_dash = types.ModuleType("ImplantVNLib.ui.case_qc_dashboard")
    fake_dash.build_case_qc_dashboard_state = lambda *_a, **_kw: NS(overall_status="UNKNOWN")
    fake_sinus_step = types.ModuleType("ImplantVNLib.logic.sinus_step")
    fake_mrml = types.ModuleType("ImplantVNLib.logic.mrml_bridge")
    fake_mrml.model_node_from_mesh_lps = Mock()

    for name, mod in (
        ("slicer_e2e_real_chain", fake_chain),
        ("slicer_sinus_graft_check", fake_sinus),
        ("slicer_multi_implant_check", fake_multi),
        ("slicer_l5_widgets_check", fake_l5),
        ("ImplantVNLib.ui.case_qc_dashboard", fake_dash),
        ("ImplantVNLib.logic.sinus_step", fake_sinus_step),
        ("ImplantVNLib.logic.mrml_bridge", fake_mrml),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    runner = object.__new__(dqa._InSlicerDoctorQARunner)
    runner.cw = NS(shell=shell, chrome=chrome)
    runner.slicer = NS(app=NS(processEvents=lambda: None))
    runner.args = NS(step_timeout=180, fast=True)
    runner.auditor = dqa.PhiF06UiAuditor()
    runner.freeze = dqa.FreezeDetector()
    runner.error_counters = {"sanitized_error_samples": []}
    runner._active_persona = "persona_a"
    runner._active_case = "real_upper"
    runner._active_layout = "FourUp"
    runner._capture = Mock()
    runner._scan_error_log_delta = Mock()
    monkeypatch.setattr(dqa, "_pump", lambda *_a, **_kw: None)

    with pytest.raises(AssertionError, match="registration missing/unapplied before _drag_pose"):
        runner._run_persona_a_case("real_upper", is_first=False)
    assert drag_called == []


def test_qc_dashboard_caps_height_scrolls_and_deduplicates_pathway_label() -> None:
    """Bonus #1: StudioCaseQcDashboard caps height at 180px, uses internal scroll, and avoids duplicate arch label."""
    from ImplantVNLib.ui import case_qc_dashboard as qcd
    from scripts.doctor_qa_e2e import PhiF06UiAuditor

    class _Sig:
        def __init__(self) -> None:
            self._cbs = []

        def connect(self, cb) -> None:
            self._cbs.append(cb)

        def emit(self, *args) -> None:
            for cb in list(self._cbs):
                cb(*args)

    class _FakeWidget:
        NoFrame = 0

        def __init__(self, text: str = "") -> None:
            self.text = str(text)
            self.object_name = ""
            self.max_height = None
            self.min_height = None
            self.resizable = None
            self.frame_shape = None
            self.inner_widget = None
            self.stylesheet = ""
            self.auto_fill = None
            self.clicked = _Sig()

        def setObjectName(self, name: str) -> None:
            self.object_name = name

        def setStyleSheet(self, qss: str) -> None:
            self.stylesheet = qss

        def setAutoFillBackground(self, flag: bool) -> None:
            self.auto_fill = bool(flag)

        def setMaximumHeight(self, h: int) -> None:
            self.max_height = h

        def setMinimumHeight(self, h: int) -> None:
            self.min_height = h

        def setWidgetResizable(self, flag: bool) -> None:
            self.resizable = bool(flag)

        def setFrameShape(self, shape: int) -> None:
            self.frame_shape = shape

        def setWidget(self, w) -> None:
            self.inner_widget = w

        def setText(self, text: str) -> None:
            self.text = str(text)

        def setToolTip(self, _tip: str) -> None:
            pass

        def setWordWrap(self, _flag: bool) -> None:
            pass

    class _FakeLayout:
        def __init__(self, _parent=None) -> None:
            self.items = []

        def setContentsMargins(self, *_a) -> None:
            pass

        def setSpacing(self, _s: int) -> None:
            pass

        def addWidget(self, w, *_a) -> None:
            self.items.append(w)

        def addLayout(self, lay) -> None:
            self.items.append(lay)

        def addStretch(self, _s: int = 1) -> None:
            pass

    fake_qt = NS(
        QWidget=_FakeWidget,
        QFrame=_FakeWidget,
        QScrollArea=_FakeWidget,
        QLabel=_FakeWidget,
        QPushButton=_FakeWidget,
        QHBoxLayout=_FakeLayout,
        QVBoxLayout=_FakeLayout,
    )
    dash = qcd.StudioCaseQcDashboard(qt_module=fake_qt)
    assert dash.widget.max_height == 180
    assert dash.cards_scroll is not None
    assert dash.cards_scroll.resizable is True
    assert dash.cards_scroll.frame_shape == 0
    assert dash.cards_scroll.min_height == 0
    assert dash.cards_scroll.inner_widget is not None
    assert "background: transparent" in dash.cards_scroll.stylesheet
    assert dash.cards_scroll.inner_widget.object_name == "dibixQcCardsContainer"
    assert dash.cards_scroll.inner_widget.auto_fill is False

    # Deduplicate when case_label already ends with " · <pathway_label_vi>"
    import dataclasses

    st_base = qcd.build_case_qc_dashboard_state(None, case_label="real_lower")
    st_dup = dataclasses.replace(
        st_base,
        case_label="Ca phòng khám · Hàm dưới",
        pathway_label_vi="Hàm dưới",
    )
    dash.apply_state(st_dup)
    assert "Hàm dưới · Hàm dưới" not in dash.meta_label.text
    assert dash.meta_label.text.startswith("Ca phòng khám · Hàm dưới · ")

    # Deduplicate when case_label equals pathway_label_vi exactly
    st_eq = dataclasses.replace(
        st_base,
        case_label="Hàm trên",
        pathway_label_vi="Hàm trên",
    )
    assert qcd._format_meta_label_vi(st_eq).startswith("Hàm trên · ")

    # Preserve pathway_label_vi when case_label does not end with it
    st_distinct = dataclasses.replace(
        st_base,
        case_label="Ca demo nội bộ",
        pathway_label_vi="Hàm dưới",
    )
    assert qcd._format_meta_label_vi(st_distinct).startswith("Ca demo nội bộ · Hàm dưới · ")

    auditor = PhiF06UiAuditor()
    assert auditor.scan_string(dash.meta_label.text, widget_name="qc.meta_label") == dash.meta_label.text
    assert auditor.summary()["passed"] is True


def test_chairside_and_main_shell_reset_scroll_on_step_and_tab_switch() -> None:
    """Bonus #2: technical_step() and _tabs.currentChanged reset verticalScrollBar to 0."""
    from ImplantVNLib.ui import chairside_panel as cp

    bar = NS(value=420, setValue=lambda v: setattr(bar, "value", v))
    panel = object.__new__(cp.ChairsidePanel)
    panel.scroll = NS(verticalScrollBar=lambda: bar)
    panel._close_quick = Mock()
    panel.show_message = Mock()
    panel.tool = 7
    panel.page = 3

    panel.technical_step(9)
    assert bar.value == 0
    assert panel.tool is None

    # Safe no-op when scroll area is absent or already destroyed in PythonQt.
    panel.scroll = None
    panel.reset_scroll()

    def _destroyed_bar():
        raise ValueError("Trying to call verticalScrollBar on a destroyed QScrollArea")

    panel.scroll = NS(verticalScrollBar=_destroyed_bar)
    panel.reset_scroll()

    # Confirm main_shell connects _tabs.currentChanged to reset chairside scroll and guards _closing.
    ms_src = (EXTENSION_DIR / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    assert "def _on_tab_changed" in ms_src
    assert 'if getattr(self, "_closing", False):' in ms_src
    assert 'callable(getattr(cs, "reset_scroll", None))' in ms_src
    assert "cs.reset_scroll()" in ms_src
    assert "self._tabs.currentChanged.connect(_on_tab_changed)" in ms_src


def test_guide_export_panel_placeholders_populated_without_prefilling_blanks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bonus #3: Step 7 sleeve QLineEdits show preset placeholders while keeping 9 fields empty."""
    from ImplantVNLib.ui import guide_export_panel as gep
    from scripts.doctor_qa_e2e import PhiF06UiAuditor

    created_edits = []

    class _Sig:
        def connect(self, _cb) -> None:
            pass

    class _W:
        def __init__(self, *_a, **_kw) -> None:
            self.text = ""
            self.placeholder = ""
            self.clicked = _Sig()
            self.toggled = _Sig()
            self.currentIndexChanged = _Sig()
            self.valueChanged = _Sig()
            self.textChanged = _Sig()
            self.collapsed = True

        def setText(self, val: str) -> None:
            self.text = str(val)

        def setPlaceholderText(self, val: str) -> None:
            self.placeholder = str(val)

        def horizontalHeader(self):
            return self

        def currentNode(self):
            return None

        def __getattr__(self, _name: str):
            return lambda *_a, **_kw: None

    class _LineEdit(_W):
        def __init__(self, *_a, **_kw) -> None:
            super().__init__()
            created_edits.append(self)

    class _Timer(_W):
        def __init__(self, *_a, **_kw) -> None:
            super().__init__()
            self.timeout = _Sig()

    class _FakeQt:
        QLineEdit = _LineEdit
        QTimer = _Timer
        QFormLayout = type("_FL", (_W,), {"WrapAllRows": 1})
        QAbstractItemView = NS(NoEditTriggers=0, SingleSelection=1)
        QHeaderView = NS(Stretch=1)
        QSizePolicy = NS(Ignored=0, Fixed=1, Expanding=2)
        Qt = NS(PlainText=0, RichText=1)

        def __getattr__(self, _name: str):
            return _W

    fake_qt = _FakeQt()
    fake_ctk = NS(ctkCollapsibleButton=_W)
    fake_slicer = NS(qMRMLNodeComboBox=_W, qSlicerMarkupsPlaceWidget=_W, mrmlScene=object())

    monkeypatch.setitem(sys.modules, "qt", fake_qt)
    monkeypatch.setitem(sys.modules, "ctk", fake_ctk)
    monkeypatch.setitem(sys.modules, "slicer", fake_slicer)
    # Stub refresh so __init__ tests only widget construction & placeholders.
    monkeypatch.setattr(gep.GuideExportPanel, "refresh", lambda self: None)

    panel = gep.GuideExportPanel(NS(demo_bundle=None, is_real_case=lambda: False))
    try:
        expected_keys = {
            "implant_diameter",
            "seat",
            "channel",
            "outer",
            "height",
            "offset",
            "shoulder",
            "undercut",
            "eps",
            "spacing",
        }
        assert set(panel.fields.keys()) == expected_keys
        assert panel.fields["outer"][0].placeholder == "Mặc định nháp: 11.6 mm"
        assert panel.fields["seat"][0].placeholder == "Mặc định nháp: 5.0 mm"
        assert panel.fields["channel"][0].placeholder == "Mặc định nháp: 3.0 mm"
        assert panel.fields["height"][0].placeholder == "Mặc định nháp: 8.0 mm"
        assert panel.fields["offset"][0].placeholder == "Tự động (mô mềm + 0.5 mm)"
        assert panel.fields["eps"][0].placeholder == "Gợi ý BSR: 0.001 mm (trống: 0.05 mm)"
        assert panel.fields["eps"][0].text == "0.001"

        auditor = PhiF06UiAuditor()
        for key in expected_keys:
            w = panel.fields[key][0]
            assert w.placeholder != ""
            if key != "eps":
                assert w.text == ""
            assert auditor.scan_string(w.placeholder, widget_name=f"guide.{key}.placeholder") == w.placeholder
        assert auditor.summary()["passed"] is True
    finally:
        panel._executor.shutdown(wait=False)


def test_multi_implant_centers_in_quiet_markups_keys() -> None:
    """Bonus #4: 'centers' markups labels are silenced while 'buccal' remains untouched."""
    from ImplantVNLib.ui import multi_implant_panel as multi_ui

    assert "centers" in multi_ui._QUIET_MARKUPS_KEYS
    assert "axis" in multi_ui._QUIET_MARKUPS_KEYS
    assert "samples" in multi_ui._QUIET_MARKUPS_KEYS
    assert "buccal" not in multi_ui._QUIET_MARKUPS_KEYS

    disp = NS(
        SetTextScale=Mock(),
        SetPropertiesLabelVisibility=Mock(),
        SetPointLabelsVisibility=Mock(),
    )
    node = NS(GetDisplayNode=lambda: disp)
    multi_ui._quiet_markups_display(node, "centers")
    disp.SetTextScale.assert_called_once_with(0.0)
    disp.SetPropertiesLabelVisibility.assert_called_once_with(False)
    disp.SetPointLabelsVisibility.assert_called_once_with(False)
