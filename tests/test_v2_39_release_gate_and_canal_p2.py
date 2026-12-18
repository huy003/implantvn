"""V2-39 regression probes for ReviewGraph writes and release check dispatch."""
from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import run_release_gate as release

sys.path.insert(0, str(release.EXTENSION))
from ImplantVNLib.logic import canal_step
from ImplantVNLib.logic.session_state import CADState, SessionState, SessionStateError
from ImplantVNLib.logic.workflow_gate import WorkflowGate
from ImplantVNLib.ui.canal_panel import CanalPanel, _CanalTimer
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter
sys.path.pop(0)


@pytest.mark.parametrize("actor,state", [("doctor", "edited_by_clinician"), ("ai", "draft_ai")])
def test_only_valid_changes_version_the_canal(monkeypatch, actor, state):
    # Exercise the real update, FOV validation, timer and graph without Qt or VTK.
    points = []
    scene = canal_step.SlicerCanalScene.__new__(canal_step.SlicerCanalScene)
    scene.model, scene.markups, scene.volume_node = Mock(), Mock(), Mock()
    scene.affine_lps = np.eye(4)
    scene.volume_node.GetImageData.return_value.GetExtent.return_value = (0, 10, 0, 10, 0, 10)
    scene._check_nodes = Mock()
    scene.point_indices = lambda: range(len(points))
    scene._point_ras = points.__getitem__
    scene.draft = scene.error = None
    scene._inputs = ((), 1.)
    monkeypatch.setattr(canal_step, "tube_polydata_ras", lambda draft: object())

    bundle = SimpleNamespace(pathway="mandible")
    session = SimpleNamespace(
        gate=WorkflowGate(), demo_bundle=bundle, plan_edit=None, layers=SimpleNamespace(mode="clinician"),
        demo_scene=SimpleNamespace(volume_node=scene.volume_node), is_real_case=lambda: False,
    )
    graph = session.gate.graph
    graph.transition("bone_measurements", "under_review", by="doctor")
    canal = graph.a["anatomy_canal"]

    class Shell:
        def refresh(self):
            pass

        def request_refresh(self):
            changed()

    shell = Shell()
    changed, history = Mock(), Mock()
    panel = shell.canal_panel = CanalPanel(session, lambda: actor, shell.request_refresh)
    panel._bundle, panel._scene, panel._volume = bundle, scene, scene.volume_node
    panel._points = Mock(currentRow=0, count=1)
    panel._radius = SimpleNamespace(value=1.)
    panel._status = Mock()
    panel._sync_selection = Mock()
    panel.refresh = panel._update_status
    panel._timer = _CanalTimer(Mock())
    panel._timer.timeout.connect(panel._update_draft)
    panel._timer.timeout.connect(history)
    adapter = shell.session_adapter = ShellSessionAdapter(
        session, editor_provider=lambda: None, window_step_provider=lambda: None,
        actor_provider=lambda: actor, status=pytest.fail, refresh=shell.refresh,
    )
    adapter.panel.bind_case(SessionState("synthetic", "SYNTHETIC_PHANTOM", "bundle", session.gate, CADState()))
    adapter._remember_versions()

    def rejected():
        snapshot = deepcopy((graph.a, graph.log))
        changed.reset_mock()
        history.reset_mock()
        panel._queue_update()
        assert panel.approval_blocker()
        assert panel.draft is None and panel.clearance_mm is None
        scene.model.SetAndObservePolyData.assert_called_with(None)
        if actor == "doctor":
            # The queued history listener also runs when Save/Undo flush edits.
            if panel._radius.value <= 0 or "FOV" in scene.error:
                with pytest.raises((SessionStateError, canal_step.CanalStepError)):
                    adapter._sync_inputs()
            else:
                adapter._sync_inputs()
                assert adapter.panel._stack.can_undo
                assert len(adapter.panel.current_cad.canal_points_lps) == len(points)
        assert (graph.a, graph.log) == snapshot
        changed.assert_called_once_with()
        history.assert_called_once_with()

    if actor == "doctor":
        snapshot = deepcopy((graph.a, graph.log))
        adapter._sync_inputs()  # default radius with no control points
        assert (graph.a, graph.log) == snapshot
    points.append([0., 0., 0.])
    rejected()  # first point
    panel._points.addItem.assert_called_once()
    points.append([0., 0., 2.])
    version = canal.version
    assert panel.approval_blocker() is None
    assert canal.version == version + 1 and canal.state == state
    assert graph.a["bone_measurements"].state == ("superseded" if actor == "ai" else "draft_ai")
    if actor == "doctor":
        adapter._sync_inputs()
        assert len(adapter.panel.current_cad.canal_points_lps) == 2
    assert panel.approval_blocker() is None and canal.version == version + 1
    for radius in (0., -1.):
        panel._radius.value = radius
        rejected()
    panel._radius.value = 1.
    points[1][2] = 10.000001
    rejected()
    assert "FOV" in scene.error
    points[1][2] = 10.
    assert panel.approval_blocker() is None and canal.version == version + 2
    points.pop()
    rejected()  # deleting back to a single point must not invalidate review either


def test_quick_runs_only_static_checks(monkeypatch, capsys):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "private log"))
    monkeypatch.setattr(release.launcher, "run_tree", run)
    assert release.main(["--quick"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"] and "private" not in captured.out and not captured.err
    commands = [call.args[0] for call in run.call_args_list]
    assert [Path(cmd[1]).name for cmd in commands] == [
        "check_portability.py", "check_windows_readiness.py", "check_wp_gate.py"]
    assert commands[-1][2:] == ["--exhaustion-status"]
    assert all(cmd[0] == sys.executable for cmd in commands)


@pytest.fixture
def local_slicer(tmp_path, monkeypatch):
    monkeypatch.setattr(release.launcher, "find_slicer", lambda: tmp_path / "private Slicer")
    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(tmp_path))
    for key in ("real_lower", "real_upper"):
        (tmp_path / key).mkdir()
        (tmp_path / key / "manifest.json").touch()
    return tmp_path


def test_slicer_commands_and_environment(local_slicer, monkeypatch, capsys):
    for name in ("PYTHONUTF8", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "PYTHONOPTIMIZE"):
        monkeypatch.setenv(name, "8")
    scripts = []

    def run(cmd, **kwargs):
        env = kwargs["env"]
        assert env["PYTHONUTF8"] == env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "1"
        assert "PYTHONOPTIMIZE" not in env and "IMPLANTVN_NO_AUTOLOAD" not in env
        assert env["IMPLANTVN_DEMO_BUNDLE_DIR"] == str(local_slicer.resolve())
        assert cmd[0] == str(local_slicer / "private Slicer")
        assert cmd[1:5] == ["--no-splash", "--no-main-window", "--additional-module-paths", str(release.EXTENSION)]
        assert cmd[5] == "--python-script" and cmd[7] == "--exit-after-startup"
        script = Path(cmd[6])
        assert script.is_file()
        scripts.append(script.name)
        log = "\n".join(m.format(case=key) for key in release.launcher.CASES for m in release.SLICER[script.name])
        return subprocess.CompletedProcess(cmd, 0, log)

    monkeypatch.setattr(release.launcher, "run_tree", run)
    assert release.main(["--slicer"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert scripts == list(release.SLICER)
    assert {"slicer_canal_edit_check.py", "slicer_session_roundtrip_check.py",
            "slicer_l5_widgets_check.py", "slicer_chairside_check.py"} <= set(scripts)


@pytest.mark.parametrize("failure,status", [
    (subprocess.CompletedProcess([], 7, "private"), "failed"),
    (subprocess.CompletedProcess([], 0, "private"), "missing_evidence"),
    (OSError("private"), "launch_error"),
    (subprocess.TimeoutExpired("private", 1), "timeout"),
])
def test_slicer_stops_and_redacts(local_slicer, monkeypatch, capsys, failure, status):
    run = Mock(side_effect=[failure])
    monkeypatch.setattr(release.launcher, "run_tree", run)
    assert release.main(["--slicer"]) != 0
    run.assert_called_once()
    captured = capsys.readouterr()
    assert "private" not in captured.out and not captured.err
    report = json.loads(captured.out)
    assert not report["ok"] and report["steps"][0]["status"] == status


def test_slicer_requires_both_bundles(local_slicer, monkeypatch, capsys):
    (local_slicer / "real_upper" / "manifest.json").unlink()
    run = Mock()
    monkeypatch.setattr(release.launcher, "run_tree", run)
    assert release.main(["--slicer"]) != 0
    run.assert_not_called()
    assert json.loads(capsys.readouterr().out)["steps"][0]["status"] == "missing_bundles"
