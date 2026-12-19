"""Regression tests for HOTFIX-LIVE-GUI-RUN3-100PCT (Live Slicer 5.8.1 Run #3b final 3 issues)."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS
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


class _FakeLabel:
    def __init__(self, text: str = "") -> None:
        self.text = text

    def setText(self, value: str) -> None:
        self.text = str(value)


class _FakeLineEdit:
    def __init__(self, text: str = "") -> None:
        self.text = text

    def setText(self, value: str) -> None:
        self.text = str(value)


class _FakeBtn:
    def __init__(self, enabled: bool = True, on_click=None) -> None:
        self.enabled = enabled
        self._on_click = on_click

    def click(self) -> None:
        if self.enabled and self._on_click is not None:
            self._on_click()


class _FakeCheck:
    def __init__(self, checked: bool = False) -> None:
        self.checked = checked

    def setChecked(self, val: bool) -> None:
        self.checked = bool(val)


def test_reslice_restore_views_skips_stale_volume_after_case_switch() -> None:
    """Issue #3: _restore_views must NEVER overwrite a newly loaded case's SliceToRAS matrices."""
    from ImplantVNLib.ui import reslice_measure_panel as rmp_mod

    class _FakeMatrix:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.copied: list[str] = []

        def DeepCopy(self, other: _FakeMatrix) -> None:
            self.tag = other.tag
            self.copied.append(other.tag)

    class _FakeSliceNode:
        def __init__(self, tag: str) -> None:
            self.mat = _FakeMatrix(tag)
            self.updated = 0

        def GetSliceToRAS(self) -> _FakeMatrix:
            return self.mat

        def UpdateMatrices(self) -> None:
            self.updated += 1

    class _FakeComposite:
        def __init__(self, bg_id: str | None) -> None:
            self.bg_id = bg_id
            self.set_calls: list[str | None] = []

        def GetBackgroundVolumeID(self) -> str | None:
            return self.bg_id

        def SetBackgroundVolumeID(self, vid: str | None) -> None:
            self.bg_id = vid
            self.set_calls.append(vid)

    # Case switch: saved view belongs to vol_upper, active slice now displays vol_lower.
    node_switched = _FakeSliceNode("lower_fit")
    comp_switched = _FakeComposite("vol_lower")
    panel = object.__new__(rmp_mod.ResliceMeasurePanel)
    panel._views = [(node_switched, _FakeMatrix("upper_old"), comp_switched, "vol_upper_bg", "vol_upper")]
    panel._mpr_key = ("old_key",)
    panel.step = NS(session=NS(last_reslice="stale_reslice"))

    panel._restore_views()
    assert node_switched.mat.tag == "lower_fit"
    assert node_switched.mat.copied == []
    assert node_switched.updated == 0
    assert comp_switched.bg_id == "vol_lower"
    assert comp_switched.set_calls == []
    assert panel._views == []
    assert panel._mpr_key is None
    assert panel.step.session.last_reslice is None

    # Same case: active slice still displays vol_upper -> restore matrix, UpdateMatrices, and background.
    node_same = _FakeSliceNode("oblique_mpr")
    comp_same = _FakeComposite("vol_upper")
    panel._views = [(node_same, _FakeMatrix("upper_orig"), comp_same, "vol_upper_orig_bg", "vol_upper")]
    panel._mpr_key = ("active_key",)
    panel.step = NS(session=NS(last_reslice="active_reslice"))

    panel._restore_views()
    assert node_same.mat.tag == "upper_orig"
    assert node_same.mat.copied == ["upper_orig"]
    assert node_same.updated == 1
    assert comp_same.bg_id == "vol_upper_orig_bg"
    assert comp_same.set_calls == ["vol_upper_orig_bg"]
    assert panel._views == []
    assert panel._mpr_key is None
    assert panel.step.session.last_reslice is None


def test_doctor_qa_real_upper_lateral_window_checks_localized_vi_and_error_attr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #1: real_upper checks lateral_window_qc_error + Vietnamese status (not literal ASCII)."""
    from ImplantVNLib.logic.lateral_sinus_window_step import format_lateral_sinus_window_qc_status
    from scripts import doctor_qa_e2e as dqa

    expected_vi = format_lateral_sinus_window_qc_status(None, error_code="MISSING_CERTIFIED_FLOOR")
    assert "MISSING_CERTIFIED_FLOOR" not in expected_vi
    assert "UNKNOWN" in expected_vi
    assert "chưa có sàn xoang đã chứng nhận" in expected_vi

    # Run a minimal _run_persona_a_case('real_upper') through Step 3 sinus + lateral window QC.
    events: list[str] = []

    def _run_case(btn_enabled: bool, err_code: str | None, status_text: str):
        events.clear()

        class _DraftBox:
            def __init__(self) -> None:
                self._collapsed = True

            @property
            def collapsed(self) -> bool:
                return self._collapsed

            @collapsed.setter
            def collapsed(self, value: bool) -> None:
                self._collapsed = bool(value)
                events.append("expand_draft")
                # Mirrors SinusPanel._toggle_draft -> _invalidate()
                sinus.result = None

        sinus = NS(
            _volume=object(),
            _preset=object(),
            _site_button=_FakeBtn(),
            _seed_button=_FakeBtn(),
            _draft=_DraftBox(),
            _window_width=_FakeLineEdit(),
            _window_height=_FakeLineEdit(),
            _window_corner_radius=_FakeLineEdit(),
            _window_wall_thickness=_FakeLineEdit(),
            _window_box=NS(enabled=btn_enabled),
            _window_status=_FakeLabel(""),
            lateral_window_qc_error=None,
            result=None,
        )

        def _do_sinus_run() -> None:
            events.append("sinus_run")
            sinus.result = NS(rbh_status="UNKNOWN", rbh_lower_bound_after_budget_mm=None)

        def _do_window_qc() -> None:
            events.append("window_qc")
            sinus.lateral_window_qc_error = err_code
            sinus._window_status.setText(status_text)

        sinus._run = _FakeBtn(enabled=True, on_click=_do_sinus_run)
        sinus._window_run_button = _FakeBtn(enabled=btn_enabled, on_click=_do_window_qc)

        bundle = NS(case_key="real_upper", pathway="maxilla")
        model = NS(GetParentTransformNode=lambda: object())
        reg = NS(
            auto_busy=False,
            last_proposal=NS(status="ESTIMATED"),
            _auto_btn=_FakeBtn(enabled=False),
            _model=model,
            _status=_FakeLabel(""),
            wait_auto=Mock(),
        )
        pose = NS(platform_lps=(0.0, 0.0, 0.0), axis_lps=(0.0, 0.0, 1.0), diameter_mm=4.0, length_mm=10.0)
        editor = NS(pending=False, report_is_current=True, preview_only=True, current_pose=NS(catalog_ref=None))
        ie = NS(
            editor=editor,
            torque_edit=_FakeLineEdit(),
            isq_edit=_FakeLineEdit(),
            parafunction_check=_FakeCheck(),
            major_graft_check=_FakeCheck(),
            stability_btn=_FakeBtn(enabled=True, on_click=lambda: ie.primary_stability_label.setText("PASS")),
            primary_stability_label=_FakeLabel(""),
        )
        pro = NS(
            cement_spin=NS(setValue=Mock()),
            channel_d_spin=NS(setValue=Mock()),
            tibase_btn=_FakeBtn(enabled=True),
            wait_tibase=lambda: None,
            custom_abutment_qc_label=_FakeLabel("ESTIMATED"),
            draft_box=NS(collapsed=True),
            collision_btn=_FakeBtn(enabled=True),
            wait_collision=lambda: None,
            ci_ratio_label=_FakeLabel("PASS"),
        )
        guide = NS(
            drill_panel=None,
            insertion_button=_FakeBtn(enabled=False),
            sleeve_check_button=_FakeBtn(enabled=False),
            _preview_future=None,
            _suggestion_job=None,
            preview_button=_FakeBtn(enabled=True),
            sleeve_fit_qc_status=_FakeLabel("PASS"),
            last_preview=NS(),
            preview_node=NS(GetDisplayNode=lambda: NS(GetVisibility=lambda: 1)),
        )
        shell = NS(
            session=NS(
                demo_bundle=bundle,
                demo_mode=True,
                real_seed=pose,
                gate=NS(
                    graph=NS(log=[], a={}),
                    can_export_report=lambda: False,
                    step_status=lambda _i: NS(state="draft_ai"),
                ),
            ),
            reg_panel=reg,
            sinus_panel=sinus,
            reslice_measure_panel=NS(follow=_FakeCheck(True), profile_button=_FakeBtn(enabled=False)),
            implant_edit_panel=ie,
            prosthetic_panel=pro,
            guide_export_panel=guide,
            chairside=NS(advanced=NS(checked=True), scroll=None),
            _step_buttons={i: _FakeBtn() for i in range(1, 10)},
            open_case=Mock(),
            pdf_output_dir=str(ROOT / "nonexistent_tmp_pdf_dir"),
            _actor_id=lambda: "BAC-SI-TAI-MAY",
            _provide_drilling_sequence=lambda: None,
        )
        chrome = NS(
            welcome=NS(open_lower_btn=_FakeBtn(enabled=False)),
            topbar=NS(
                mode_toggle_btn=_FakeBtn(),
                drill_btn=_FakeBtn(),
                pdf_btn=_FakeBtn(),
                layout_buttons={},
            ),
        )

        fake_chain = types.ModuleType("slicer_e2e_real_chain")
        fake_chain._drag_pose = lambda *_a, **_kw: pose
        fake_sinus = types.ModuleType("slicer_sinus_graft_check")
        fake_sinus._air_seeds = lambda *_a, **_kw: [(0.0, 0.0, 5.0)]
        fake_sinus._mark = lambda *_a, **_kw: None
        fake_multi = types.ModuleType("slicer_multi_implant_check")
        fake_multi._inputs = lambda *_a, **_kw: ((), {}, {}, {})
        fake_l5 = types.ModuleType("slicer_l5_widgets_check")
        fake_l5._add_points = lambda *_a, **_kw: None
        fake_dash = types.ModuleType("ImplantVNLib.ui.case_qc_dashboard")
        fake_dash.build_case_qc_dashboard_state = lambda *_a, **_kw: NS(overall_status="FAIL")
        fake_sinus_step = types.ModuleType("ImplantVNLib.logic.sinus_step")
        fake_sinus_step.volume_from_mrml = lambda _v: object()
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
        runner.args = NS(step_timeout=60, fast=True)
        runner.auditor = dqa.PhiF06UiAuditor()
        runner.freeze = dqa.FreezeDetector()
        runner.error_counters = {"sanitized_error_samples": []}
        runner.qc_panels = {}
        runner.dashboard_7domain = {}
        runner._active_persona = "persona_a"
        runner._active_case = "real_upper"
        runner._active_layout = "FourUp"
        runner._capture = Mock()
        runner._scan_error_log_delta = Mock()
        runner._confirm_l8_seed = Mock()
        monkeypatch.setattr(dqa, "_pump", lambda *_a, **_kw: None)
        checks = runner._run_persona_a_case("real_upper", is_first=False)
        return checks, sinus, runner.error_counters["sanitized_error_samples"]

    # Happy fail-closed path: draft expands BEFORE sinus_run so sinus.result stays alive; Vietnamese label passes.
    checks_ok, sinus_ok, samples_ok = _run_case(True, "MISSING_CERTIFIED_FLOOR", expected_vi)
    assert events == ["expand_draft", "sinus_run", "window_qc"]
    assert sinus_ok.result is not None
    assert checks_ok["maxilla_sinus_and_lateral_window_fail_closed"] is True
    assert samples_ok == []

    # Disabled button / empty status must fail closed and record sanitized diagnostic sample.
    checks_bad, _sinus_bad, samples_bad = _run_case(False, None, "")
    assert checks_bad["maxilla_sinus_and_lateral_window_fail_closed"] is False
    assert len(samples_bad) == 1
    assert "lateral_window_fail(" in samples_bad[0]


def test_doctor_qa_persona_c_runs_step4_autoreg_before_drag_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #2: _run_persona_c must ensure Step 4 auto_reg + applied transform before _drag_pose."""
    import numpy as np
    from scripts import doctor_qa_e2e as dqa

    def _build_and_run(auto_succeeds: bool):
        order: list[str] = []
        tf_state = {"applied": False}

        model = NS(GetParentTransformNode=lambda: object() if tf_state["applied"] else None)
        reg = NS(
            auto_busy=False,
            last_proposal=None,
            _model=model,
            _status=_FakeLabel("UNKNOWN"),
        )

        def _click_auto() -> None:
            order.append("auto_btn.click")
            reg.auto_busy = True

        def _wait_auto(*, timeout_s: float) -> None:
            order.append(f"wait_auto:{int(timeout_s)}")
            reg.auto_busy = False
            if auto_succeeds:
                reg.last_proposal = NS(status="ESTIMATED")
                tf_state["applied"] = True

        reg._auto_btn = _FakeBtn(enabled=True, on_click=_click_auto)
        reg.wait_auto = _wait_auto

        base_pose = NS(
            platform_lps=np.array([0.0, 0.0, 0.0]),
            axis_lps=np.array([0.0, 0.0, -1.0]),
            diameter_mm=4.0,
            length_mm=10.0,
            replaced=lambda **kw: NS(
                platform_lps=kw.get("platform_lps", np.array([0.0, 0.0, 0.0])),
                axis_lps=kw.get("axis_lps", np.array([0.0, 0.0, -1.0])),
                diameter_mm=4.0,
                length_mm=10.0,
            ),
        )
        editor = NS(
            pending=False,
            report_is_current=True,
            preview_only=True,
            current_pose=base_pose,
            scene=NS(transform_node=object(), base_pose=base_pose),
            flush=Mock(),
            _history=[base_pose, base_pose],
        )
        ie = NS(
            editor=editor,
            last_primary_stability_qc=None,
            stability_btn=_FakeBtn(enabled=False),
            diameter_spin=NS(value=4.0, setValue=lambda v: setattr(ie.diameter_spin, "value", v)),
            length_spin=NS(value=10.0, setValue=lambda v: setattr(ie.length_spin, "value", v)),
            primary_stability_label=_FakeLabel(""),
            _autoplan_future=None,
        )
        guide = NS(
            _preview_future=None,
            _suggestion_job=None,
            _package_job=None,
            last_preview=None,
            last_sleeve_fit_qc=None,
            preview_node=None,
            preview_button=_FakeBtn(enabled=False),
            sleeve_fit_qc_status=_FakeLabel(""),
        )
        pro = NS(
            refresh=Mock(),
            last_ci_ratio_qc=None,
            last_custom_abutment_qc=None,
            _print_future=None,
            _draft_nodes=[],
            _ios_observers=[],
        )
        session = NS(
            demo_bundle=NS(case_key="real_lower"),
            demo_mode=True,
            real_seed=None,
            current_step=1,
            gate=NS(graph=NS(log=[], a={})),
            current_real_pose=lambda: base_pose,
            draft_implant_pose=base_pose,
        )

        def _make_step_btn(idx: int) -> _FakeBtn:
            return _FakeBtn(enabled=True, on_click=lambda i=idx: order.append(f"step:{i}"))

        shell = NS(
            session=session,
            reg_panel=reg,
            implant_edit_panel=ie,
            guide_export_panel=guide,
            prosthetic_panel=pro,
            decision_panel=NS(context=None),
            chairside=NS(trigger_session_action=lambda _a: False),
            _step_buttons={i: _make_step_btn(i) for i in range(1, 10)},
            DEMO_STEPS=(1, 3, 4, 5, 6, 7, 9),
            set_workflow_mode=lambda _m: order.append("switch_demo_mode"),
            open_case=Mock(),
        )
        chrome = NS(
            topbar=NS(mode_toggle_btn=_FakeBtn(), ortho_app_btn=_FakeBtn()),
            ortho_card=NS(widget=NS(visible=False), return_implant_btn=_FakeBtn()),
            dispatch_shortcut=lambda _seq: False,
        )

        fake_chain = types.ModuleType("slicer_e2e_real_chain")

        def _fake_drag(_shell, mdl):
            assert mdl.GetParentTransformNode() is not None
            order.append("_drag_pose")
            return base_pose

        fake_chain._drag_pose = _fake_drag
        fake_edit = types.ModuleType("ImplantVNLib.logic.implant_edit")
        fake_edit.transform_between = lambda _a, _b: np.eye(4)
        fake_mrml = types.ModuleType("ImplantVNLib.logic.mrml_bridge")
        fake_mrml.set_linear_transform_from_lps = Mock()
        for name, mod in (
            ("slicer_e2e_real_chain", fake_chain),
            ("ImplantVNLib.logic.implant_edit", fake_edit),
            ("ImplantVNLib.logic.mrml_bridge", fake_mrml),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

        runner = object.__new__(dqa._InSlicerDoctorQARunner)
        runner.cw = NS(shell=shell, chrome=chrome)
        runner.slicer = NS(app=NS(processEvents=lambda: None), mrmlScene=NS(Clear=Mock()))
        runner.args = NS(step_timeout=60, fast=True)
        runner.auditor = dqa.PhiF06UiAuditor()
        runner.freeze = dqa.FreezeDetector()
        runner.error_counters = {"sanitized_error_samples": []}
        runner.personas = {}
        runner._active_persona = "persona_c"
        runner._active_case = "real_lower"
        runner._active_layout = "FourUp"
        runner._capture = Mock()
        runner._scan_error_log_delta = Mock()
        runner._confirm_l8_seed = lambda _p: setattr(session, "real_seed", base_pose)
        monkeypatch.setattr(dqa, "_pump", lambda *_a, **_kw: None)
        return runner, order

    # When auto_reg succeeds: Step 4 -> auto_btn.click -> wait_auto -> Step 7 -> _drag_pose.
    runner_ok, order_ok = _build_and_run(auto_succeeds=True)
    runner_ok._run_persona_c("real_lower")
    assert order_ok[:6] == [
        "switch_demo_mode",
        "step:4",
        "auto_btn.click",
        "wait_auto:180",
        "step:7",
        "_drag_pose",
    ]
    assert runner_ok.personas["persona_c_indecisive"]["assertions"]["pose_drag_invalidated_guide_and_qc_badges"] is True

    # When auto_reg leaves mesh unregistered: fail closed BEFORE _drag_pose.
    runner_fail, order_fail = _build_and_run(auto_succeeds=False)
    with pytest.raises(AssertionError, match=r"persona_c real_lower: registration missing/unapplied before _drag_pose"):
        runner_fail._run_persona_c("real_lower")
    assert "_drag_pose" not in order_fail


def test_doctor_qa_capture_framing_distinct_step5_and_scroll_helpers() -> None:
    """Bonus framing fix: shot 04 captures on Step 5 and shots 04-08 & 11 scroll active QC into view."""
    src = (SCRIPTS_DIR / "doctor_qa_e2e.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert isinstance(tree, ast.Module)

    idx_step5 = src.index('self._click_step(5)')
    idx_shot04 = src.index('self._capture("04_persona_a_real_lower_step4_reg_step5_mpr.png")')
    assert idx_step5 < idx_shot04

    for shot in (
        "04_persona_a_real_lower_step4_reg_step5_mpr.png",
        "05_persona_a_real_lower_step7_implant_stability_qc.png",
        "06_persona_a_real_lower_step6_crown_ci_abutment_print_qc.png",
        "07_persona_a_real_lower_step7_multi_papilla_bridge_qc.png",
        "08_persona_a_real_lower_step7_drill_sequence_3d_collar.png",
        "11_persona_a_real_upper_step3_sinus_lateral_window_qc.png",
    ):
        shot_idx = src.index(f'self._capture("{shot}")')
        window = src[max(0, shot_idx - 260):shot_idx]
        assert "self._scroll_widget_into_view(" in window, f"Missing scroll before {shot}"
