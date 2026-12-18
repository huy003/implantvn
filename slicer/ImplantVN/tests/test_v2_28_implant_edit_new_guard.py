"""Callbacks must work before the optional Step 7 drawer is constructed."""
from __future__ import annotations

import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.ui import implant_edit, multi_implant_panel
from ImplantVNLib.ui.implant_edit import ImplantEditPanel


def test_callbacks_before_ui_setup(monkeypatch):
    monkeypatch.setattr(implant_edit, "_HAS_QT", True)
    owner = object.__new__(ImplantEditPanel)
    owner._clear_autoplan()
    owner.refresh()
    owner._on_handles_toggled(True)
    owner._on_editor_change()
    owner._refresh_multi()
    owner._drop_multi()
    assert owner.multi_panel is None


def test_refresh_without_drawer_cancels_stale_preview(monkeypatch):
    monkeypatch.setattr(implant_edit, "_HAS_QT", True)
    owner = object.__new__(ImplantEditPanel)
    owner.session = SimpleNamespace(demo_bundle=None, is_real_case=lambda: False)
    owner.widget = object()
    owner._ensure_editor = lambda: None
    owner._autoplan_key = ("stale",)
    owner._autoplan_cancel = Event()
    owner._error = ""
    owner._edit_widgets = []
    owner.info_label = None
    owner.autoplan_btn, owner.autoplan_label = Mock(), Mock()
    owner.undo_btn, owner.restore_btn, owner.handles_check = Mock(), Mock(), Mock()
    owner.verdict_label, owner.report_text = Mock(), Mock()

    owner.refresh()

    assert owner._autoplan_cancel.is_set() and owner._autoplan_key is None
    owner.autoplan_label.setText.assert_called_once_with("")
    owner.autoplan_btn.setVisible.assert_called_once_with(False)
    owner.handles_check.setEnabled.assert_called_once_with(False)


def _owner_with_editor():
    owner = object.__new__(ImplantEditPanel)
    owner._bundle_ref = object()
    gate = SimpleNamespace(is_intake_blocked=False)
    owner.session = SimpleNamespace(demo_bundle=owner._bundle_ref, current_step=7, gate=gate,
                                    workflow_mode="demo", layers=SimpleNamespace(mode="clinician"),
                                    is_real_case=lambda: True)
    owner.editor = SimpleNamespace(gate=gate, scene=Mock(), preview_only=False,
                                   edit_blocker=lambda: None, current_pose=object())
    owner._shell_refresh = Mock()
    owner.refresh = Mock()
    return owner


def test_primary_edit_and_handles_without_drawer():
    owner = _owner_with_editor()
    owner._on_handles_toggled(True)
    owner.editor.scene.set_handles_visible.assert_called_once_with(True)
    owner._on_editor_change()
    owner._shell_refresh.assert_called_once_with()
    owner.refresh.assert_called_once_with()


def test_multi_implant_drawer_handles_pose_change_and_cleanup(monkeypatch):
    owner = _owner_with_editor()
    owner.multi_box = Mock(collapsed=False)
    owner.multi_layout = Mock()
    owner.handles_check = SimpleNamespace(checked=True)
    # Exercise the real context and handle routing without constructing Qt widgets.
    panel = object.__new__(multi_implant_panel.MultiImplantPanel)
    panel.owner, panel.session, panel.editor = owner, owner.session, owner.editor
    panel.bundle, panel.mode = owner.session.demo_bundle, owner.session.workflow_mode
    panel.primary_pose = owner.editor.current_pose
    panel._disposed, panel._visible = False, True
    panel.listing = SimpleNamespace(currentRow=0)
    panel.drag_selected = SimpleNamespace(checked=True)
    panel.editors = {45: SimpleNamespace(scene=Mock())}
    panel.widget, panel.invalidate, panel.dispose = Mock(), Mock(), Mock()
    factory = Mock(return_value=panel)
    monkeypatch.setattr(multi_implant_panel, "MultiImplantPanel", factory)

    owner._refresh_multi()
    factory.assert_called_once_with(owner)
    owner.multi_layout.addWidget.assert_called_once_with(panel.widget)
    owner._on_handles_toggled(True)
    panel.editors[45].scene.set_handles_visible.assert_called_once_with(True)
    owner.editor.scene.set_handles_visible.assert_called_once_with(False)

    owner._on_editor_change()
    panel.invalidate.assert_called_once_with()
    owner.editor.current_pose = object()
    owner._refresh_multi()
    assert panel.primary_pose is owner.editor.current_pose
    assert panel.invalidate.call_count == 2
    owner._clear_autoplan()
    assert panel.invalidate.call_count == 3

    owner.session.current_step = 5
    owner._refresh_multi()
    assert owner.multi_panel is panel
    owner.multi_box.setEnabled.assert_called_with(False)
    assert panel._visible is False
    panel.editors[45].scene.set_model_visible.assert_called_with(False)
    panel.editors[45].scene.set_handles_visible.assert_called_with(False)
    panel.dispose.assert_not_called()

    # Changing bundle/context still disposes multi_panel cleanly and collapses multi_box.
    owner.session.demo_bundle = object()
    owner._refresh_multi()
    assert owner.multi_panel is None and owner.multi_box.collapsed
    owner._drop_multi()
    owner.multi_layout.removeWidget.assert_called_once_with(panel.widget)
    panel.dispose.assert_called_once_with()
