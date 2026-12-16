"""Chairside presentation and guide input regressions, without a Qt runtime."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from tests.test_audit_v214 import _bare_s7_panel


@pytest.fixture(autouse=True)
def _slicer_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))


def test_cues_follow_preview_and_access_without_review_changes():
    from ImplantVNLib.logic.chairside_flow import next_action_vi, page_state

    session = _bare_s7_panel().session
    graph = session.gate.graph
    before = deepcopy(vars(graph))
    for page, cue in enumerate(("IOS–CBCT", "cảnh báo", "Xem trước", "Xuất gói nháp"), 1):
        session.select_step(page_state(session, page).step)
        text = next_action_vi(session, page, preview_ready=page == 4)
        assert cue in text and len(text.splitlines()) == 1
    assert "Xem trước" in next_action_vi(session, 4)
    assert "Chờ" in next_action_vi(session, 3, busy=True)
    session.set_workflow_mode("audit")
    assert "Rà soát" in next_action_vi(session, 1)
    assert not page_state(session, 4).available
    session.gate.set_intake_blocked(["QC"])
    assert "đầu vào" in next_action_vi(session, 4, preview_ready=True)
    assert vars(graph) == before
    session.close_case()
    assert "mở ca" in next_action_vi(session, 1)


@pytest.fixture
def chair():
    from ImplantVNLib.ui.chairside_panel import ChairsidePanel

    ui = object.__new__(ChairsidePanel)
    ui.session = _bare_s7_panel().session
    buttons = {key: Mock(enabled=True) for key in ("save", "undo", "redo")}
    ui.shell = NS(_loading=False, _closing=False, session_panel=NS(_buttons=buttons),
                  implant_edit_panel=NS(editor=None, undo_btn=Mock(enabled=True)))
    return ui


@pytest.mark.parametrize("action", ["save", "undo", "redo"])
def test_actions_recheck_adapter_and_gate_at_click_time(chair, action):
    target = chair.shell.session_panel._buttons[action]
    chair._session_action(action)
    target.click.assert_called_once_with()
    target.enabled = False
    chair._session_action(action)
    target.enabled = True
    chair.session.layers = NS(mode="patient_consultation")
    chair._session_action(action)
    chair.session.layers.mode = "clinician"
    chair.session.gate.set_intake_blocked(["QC"])
    chair._session_action(action)
    target.click.assert_called_once_with()


def test_preview_undo_and_local_reference_save_stay_separate(chair):
    edit = chair.shell.implant_edit_panel
    edit.editor = NS(preview_only=True, pending=False)
    chair._session_action("undo")
    edit.undo_btn.click.assert_called_once_with()
    adapter = chair.shell.session_panel
    adapter._buttons["undo"].click.assert_not_called()
    chair.session.is_clinic_case = lambda: True
    local = adapter._clinic_save = Mock(enabled=True)
    local.isHidden.return_value = False
    chair._session_action("save")
    local.isHidden.return_value = True
    chair._session_action("save")
    local.click.assert_called_once_with()
    adapter._buttons["save"].click.assert_not_called()


@pytest.mark.parametrize("page,step", [(3, 6), (3, 7), (4, 6), (4, 7)])
def test_quick_tool_uses_guarded_step_and_back_returns_to_origin(chair, page, step, monkeypatch):
    monkeypatch.setitem(sys.modules, "qt", NS(QTimer=NS(singleShot=lambda _, call: call())))
    chair.page, chair.tool = page, None
    chair.advanced = NS(checked=False)
    chair.quick_toggle = Mock(checked=True, enabled=True)
    chair._quick_box = None
    chair.scroll, chair.refresh, chair.show_message = Mock(), Mock(), Mock()
    chair.shell._on_select_step = lambda i, **kw: chair.session.select_step(i)
    chair.session.select_step(7 if page == 3 else 9)
    focus, box = Mock(), NS(collapsed=True)
    chair.session.gate.set_intake_blocked(["QC"])
    chair._open_quick(step, focus, box)
    assert chair.tool is None and box.collapsed
    chair.session.gate.clear_intake_blocked()
    chair._open_quick(step, focus, box)
    assert chair.tool == chair.session.current_step == step and not box.collapsed
    chair.scroll.ensureWidgetVisible.assert_called_once_with(focus)
    chair._back()
    assert chair.page == page and chair.tool is None and box.collapsed
    assert chair.session.current_step == (7 if page == 3 else 9)
    chair.quick_toggle.setChecked.assert_called_with(False)
    assert not chair.advanced.checked


@pytest.fixture
def guide(monkeypatch):
    from ImplantVNLib.ui import guide_export_panel

    panel = _bare_s7_panel()
    ios = Mock()
    panel.ios_provider = lambda: ios
    monkeypatch.setattr(guide_export_panel, "registered_ios_key", lambda m: ("ios", 1) if m is not None else None)
    panel.insertion_mode = NS(currentIndex=2)
    panel.insertion_box, panel.insertion_status, panel.insertion_button = Mock(), Mock(), Mock()
    panel.direction.setEnabled = Mock()
    panel.direction_spins = [Mock(value=v) for v in (0., 0., 1.)]
    panel.drill_box = Mock()
    panel.session.select_step(7)
    panel.refresh()
    return panel


@pytest.mark.parametrize("missing", [False, True])
def test_missing_layers_disables_guide(guide, missing):
    guide.session.layers = None
    if missing:
        del guide.session.layers
    guide.refresh()
    guide.preview_button.setVisible.assert_called_with(False)
    for button in (guide.preview_button, guide.export_button, guide.insertion_button):
        button.setEnabled.assert_called_with(False)
    assert not guide._drill_available()


@pytest.mark.parametrize("z", [0., -1., np.inf, -np.inf, np.nan, 1000., -1000.])
def test_invalid_manual_direction_disables_measure_and_correction_restores_it(guide, z):
    guide.direction_spins[2].value = z
    guide.refresh()
    for button in (guide.insertion_button, guide.preview_button, guide.export_button):
        button.setEnabled.assert_called_with(False)
    assert "BLOCKED" in guide.insertion_status.setText.call_args.args[0]
    guide.direction_spins[2].value = 1.
    guide.refresh()
    guide.insertion_button.setEnabled.assert_called_with(True)
    assert "vector LPS" in guide.insertion_status.setText.call_args.args[0]
    guide.insertion_mode.currentIndex = 0
    guide.refresh()
    assert "tự động" in guide.insertion_status.setText.call_args.args[0]


def test_reference_prompt_and_manual_inputs(guide):
    guide.insertion_mode.currentIndex = 1
    guide.refresh()
    guide.insertion_button.setEnabled.assert_called_with(False)
    line = Mock(PositionDefined=2)
    line.GetNumberOfControlPoints.return_value = 2
    line.GetNthControlPointPositionStatus.return_value = 2
    line.GetParentTransformNode.return_value = None

    def world(i, out):
        out[:] = [0., 0., float(i)]
        return True

    line.GetNthControlPointPositionWorld.side_effect = world
    guide.direction.setCurrentNode(line)
    assert "đường tham chiếu" in guide.insertion_status.setText.call_args.args[0]
    guide.insertion_button.setEnabled.assert_called_with(True)
    guide.rim.setCurrentNode(line)
    guide.insertion_button.setEnabled.assert_called_with(False)
    guide.export_button.setEnabled.assert_called_with(True)
    guide.rim.setCurrentNode(None)
    guide.insertion_button.setEnabled.assert_called_with(True)


@pytest.mark.parametrize("jaw,z", [("upper", 1.), ("lower", -1.)])
@pytest.mark.parametrize("x", [1., 2.])
def test_prepare_pose_rejects_tangent_or_outward_even_when_axis_sign_passes(monkeypatch, jaw, z, x):
    from ImplantVNLib.logic import guide_export_step as step
    from ivn.guide_pipeline import GuidePipelineError

    plan = NS(axis_lps=(0., 0., z), catalog_ref=None)
    up = (.5, np.sqrt(.5), -.5 * z)
    direction = step.checked_direction((x, 0., z), jaw, plan.axis_lps)
    assert np.dot(up, plan.axis_lps) < 0
    assert np.dot(direction, up) == pytest.approx((x - 1.) / (2. * np.hypot(x, 1.)))
    check = NS(status="CONSISTENT", occlusal_up_lps=up)
    monkeypatch.setattr(step.gp, "check_jaw_orientation", lambda *a, **kw: check)
    with pytest.raises(GuidePipelineError, match="mặt nhai"):
        step.prepare_pose(None, plan, None, jaw, None, direction=direction)
