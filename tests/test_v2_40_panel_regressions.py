"""Synthetic Step 6 manual state and Step 7 intake gate regressions."""
from concurrent.futures import Future
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest

from tests.test_audit_v214 import _bare_s7_panel


@pytest.fixture(autouse=True)
def _slicer_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))


@pytest.fixture
def audit_panel(monkeypatch):
    from ImplantVNLib.ui import prosthetic_panel

    session = NS(demo_bundle=object(), demo_mode=False, current_step=6,
                 current_real_pose=Mock(return_value=None), real_fdi_confirmed=None)
    ios = Mock(key=1)
    monkeypatch.setattr(prosthetic_panel, "registered_ios_key", lambda model: model.key)
    return prosthetic_panel.ProstheticPanel(session, lambda: "", lambda: None, lambda: ios)


@pytest.mark.parametrize("change", ["pose", "fdi", "ios", "leave_step"])
@pytest.mark.parametrize("with_tibase", [False, True])
def test_audit_invalidates_only_dependent_drafts(audit_panel, change, with_tibase):
    panel = audit_panel
    presenter = panel.presenter
    manual = [Mock(), Mock()]
    panel._nodes.extend(manual)
    tibase = panel._tibase_node = Mock() if with_tibase else None
    panel._watch_ios()
    crown, model = Mock(), Mock()
    panel._draft_nodes.update(CrownContact=crown, PrintModel=model)
    panel.last_collision = panel.last_print = object()
    pending = panel._print_future = Future()
    if change == "pose":
        panel.session.current_real_pose.return_value = object()
    elif change == "fdi":
        panel.session.real_fdi_confirmed = 24
    elif change == "ios":
        panel._ios_provider().key += 1
    else:
        panel.session.current_step = 7
    panel.refresh()
    assert panel.presenter is presenter and panel._nodes == manual and panel._tibase_node is tibase
    assert not panel._draft_nodes and panel.last_collision is panel.last_print is None
    assert pending.cancelled() and panel._print_future is None
    assert bool(panel._ios_observers) == with_tibase
    for node in (crown, model):
        assert node.GetScene().RemoveNode.call_args_list == [call(node), call(node.GetDisplayNode())]
    for node in manual + ([tibase] if with_tibase else []):
        node.GetScene().RemoveNode.assert_not_called()


def test_missing_step_preserves_state_but_cannot_start_or_publish_print(audit_panel):
    from ImplantVNLib.logic.prosthetic_step import ProstheticStepError

    panel = audit_panel
    del panel.session.current_step
    crown = panel._draft_nodes["CrownContact"] = Mock()
    future = panel._print_future = Mock(done=Mock(return_value=True))
    panel.refresh()
    assert panel._draft_nodes["CrownContact"] is crown and panel._print_future is future
    with pytest.raises(ProstheticStepError):
        panel._registered_mesh()
    panel._finish_print()
    future.result.assert_not_called()
    assert panel._print_future is panel.last_print is None


def test_late_print_checks_ios_even_before_refresh(audit_panel):
    panel = audit_panel
    future = panel._print_future = Mock(done=Mock(return_value=True))
    panel._ios_provider().key += 1
    panel._finish_print()
    future.result.assert_not_called()
    assert panel._print_future is panel.last_print is None


@pytest.mark.parametrize("mode", ["demo", "audit"])
@pytest.mark.parametrize("reason", ["blocked", "missing", "unknown"])
def test_intake_closes_buttons_and_direct_actions(monkeypatch, mode, reason):
    from ImplantVNLib.logic.workflow_gate import WorkflowGateError
    from ImplantVNLib.ui import guide_export_panel

    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setattr(guide_export_panel, "registered_ios_key", lambda _: ("ios", 1))
    panel = _bare_s7_panel()
    panel.session.set_workflow_mode(mode)
    panel.refresh()
    panel.export_button.setEnabled.assert_called_with(True)
    if mode == "demo":
        panel.preview_button.setEnabled.assert_called_with(True)
        panel._preview_inputs = panel._preview_key()
        assert panel._preview_inputs is not None
        panel.preview_node = Mock()
        panel.last_preview = object()
    if reason == "blocked":
        panel.session.gate.set_intake_blocked(["synthetic QC failure"])
    elif reason == "missing":
        del panel.session.gate
    else:
        panel.session.gate = NS(is_intake_blocked=None)
    panel.refresh()
    panel.preview_button.setEnabled.assert_called_with(False)
    panel.export_button.setEnabled.assert_called_with(False)
    assert panel.preview_node is panel.last_preview is panel._preview_key() is None
    panel._export_from_pose = Mock()
    panel._on_preview()
    panel._on_export()
    with pytest.raises(WorkflowGateError):
        panel.start_package("SYNTHETIC-REVIEWER-1")
    panel._export_from_pose.assert_not_called()
    panel._executor.submit.assert_not_called()
