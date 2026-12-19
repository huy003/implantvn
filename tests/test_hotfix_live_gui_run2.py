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

    # Confirm multi_implant finally clears rows & session.multi_implant_drafts before collapsing.
    assert 'getattr(mp, "_clear_rows", None)' in source
    assert "shell.session.multi_implant_drafts = ()" in source
    assert source.index("multi_implant_drafts = ()") < source.index("guide_preview")

    # Confirm pre-_drag_pose guard fails closed before reading IOS vertices.
    assert "auto-registration still busy before _drag_pose" in source
    assert "registration missing/unapplied before _drag_pose" in source
    assert source.index("registration missing/unapplied before _drag_pose") < source.index("_drag_pose(shell, reg._model)")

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
