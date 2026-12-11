"""A11-09: bộ nối cảnh của SessionPanel (không Qt): lưu/mở, hoàn tác/làm lại pose, không tạo chỉnh sửa/duyệt khi khôi phục."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))

from ImplantVNLib.logic import demo_bundle_io  # noqa: E402
from ImplantVNLib.logic.guide_window_step import GuideWindowStep  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose, build_editor_for_session  # noqa: E402
from ImplantVNLib.logic.session_state import SessionStateError  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter  # noqa: E402

_spec = importlib.util.spec_from_file_location("_ivn_test_implant_edit", Path(__file__).with_name("test_implant_edit.py"))
_tie = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tie)  # type: ignore[union-attr]

ACTOR = "SYNTHETIC-REVIEWER-1"


class Rig:
    """Một shell không Qt: ShellSession + PlacementEditor thật + GuideWindowStep thật + ShellSessionAdapter."""

    def __init__(self, bundle: Any, bundle_dir: Path, actor: str = ACTOR) -> None:
        self.actor = actor
        self.status: list = []
        self.session = ShellSession(pathway="mandible")
        self.session.load_demo_bundle(bundle)
        self.step = GuideWindowStep()
        self.editor: Any = None
        self.adapter = ShellSessionAdapter(
            self.session,
            editor_provider=self._editor,
            window_step_provider=lambda: self.step,
            actor_provider=lambda: self.actor,
            status=self.status.append,
            refresh=lambda: None,
            scene_loader=None,
            bundle_dir_provider=lambda _b: bundle_dir,
        )
        self.records: list = []
        real = self.adapter.panel.record_edit
        self.adapter.panel.record_edit = lambda t, **kw: (self.records.append(t), real(t, **kw))[1]

    def _editor(self) -> Any:
        if self.editor is None and self.session.demo_bundle is not None:
            self.editor = build_editor_for_session(
                self.session, actor_provider=lambda: self.actor, on_commit=self.adapter.on_implant_commit,
            )
            self.session.plan_edit = self.editor
        return self.editor

    def approve_to_6(self) -> None:
        for i in range(1, 7):
            self.session.gate.approve_step(i, actor=ACTOR)


def _bundle() -> Any:
    b = _tie._bundle()
    b.case_id, b.case_key, b.site_fdi = "IVN-DEMO-R46-001", "r46", 46
    return b


@pytest.fixture
def paths(tmp_path: Path):
    bundle_dir = tmp_path / "case" / "bundles" / "r46"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "manifest.json").write_text("{}", encoding="utf-8")
    return bundle_dir, tmp_path / "case" / "case.ivnsess.json"


@pytest.fixture
def rig(paths) -> Rig:
    r = Rig(_bundle(), paths[0])
    r.approve_to_6()
    r.session.select_step(7)
    r._editor()
    r.adapter.bind_case()
    return r


def _window(step: GuideWindowStep) -> None:
    step.add_window((1.0, 2.0, 3.0), x_axis_lps=(1, 0, 0), up_axis_lps=(0, 0, 1))


def test_editor_commit_tracked_once_and_undo_redo_restore_analytic_pose(rig: Rig) -> None:
    ed, gate, panel = rig.editor, rig.session.gate, rig.adapter.panel
    ai = ed.ai_pose
    v0 = gate.graph.a["implant_candidates"].version
    ed.set_platform((ai.platform_lps[0] + 1.5, ai.platform_lps[1] - 0.25, ai.platform_lps[2]))
    moved = ed.current_pose
    assert gate.graph.a["implant_candidates"].version == v0 + 1  # editor's version only; no duplicate from the stack
    assert panel.current_cad.implant_pose == moved
    assert panel._stack.can_undo
    assert panel.undo().implant_pose.same_as(ai)
    assert np.allclose(ed.current_pose.apex_lps, ai.apex_lps, atol=1e-9)
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"  # old approval not restored
    assert gate.graph.a["implant_candidates"].version == v0 + 2  # undo = new version
    assert panel.redo().implant_pose == moved
    assert np.allclose(ed.current_pose.apex_lps, moved.apex_lps, atol=1e-9)
    assert np.allclose(ed.current_pose.platform_lps, (ai.platform_lps[0] + 1.5, ai.platform_lps[1] - 0.25, ai.platform_lps[2]))
    assert gate.graph.a["implant_candidates"].version == v0 + 3


def test_window_edit_tracked_and_undone(rig: Rig) -> None:
    _window(rig.step)
    rig.adapter.on_windows_changed()
    assert len(rig.adapter.panel.current_cad.guide_windows) == 1
    rig.adapter.panel.undo()
    assert rig.step.windows == []
    rig.adapter.panel.redo()
    assert len(rig.step.windows) == 1


def test_window_edit_without_actor_is_reverted(rig: Rig) -> None:
    rig.actor = ""
    _window(rig.step)
    rig.adapter.on_windows_changed()
    assert rig.step.windows == [] and rig.status and rig.status[-1].startswith("BLOCKED")
    assert not rig.adapter.panel._stack.can_undo


def test_save_open_round_trip_restores_pose_windows_gate_without_edit_or_approval(paths, monkeypatch) -> None:
    bundle_dir, path = paths
    a = Rig(_bundle(), bundle_dir)
    a.approve_to_6()
    a.session.select_step(7)
    ed = a._editor()
    a.adapter.bind_case()
    ai = ed.ai_pose
    ed.set_platform((ai.platform_lps[0] + 2.0, ai.platform_lps[1], ai.platform_lps[2] + 0.5))
    saved_pose = ed.current_pose
    _window(a.step)
    a.adapter.on_windows_changed()
    a.adapter.panel.save(path)

    loaded = _bundle()
    monkeypatch.setattr(demo_bundle_io, "load_bundle", lambda root: loaded)
    b = Rig(_bundle(), bundle_dir)
    b.adapter.bind_case()
    state = b.adapter.panel.open(path)
    assert b.records == []  # restore never routes through record_edit
    assert b.session.gate is state.gate and b.session.demo_bundle is loaded
    assert b.session.current_step == 7
    assert b.editor is not None and b.session.plan_edit is b.editor
    assert b.editor.current_pose == saved_pose and b.editor.ledger == []  # no new edit ledger entry
    assert [w.window_id for w in b.step.windows] == [w.window_id for w in a.step.windows]
    assert b.step.windows[0].center_lps == (1.0, 2.0, 3.0)
    assert state.gate.graph.log == a.session.gate.graph.log  # no events added by Open
    assert {k: v.state for k, v in b.session.gate.graph.a.items()} == {k: v.state for k, v in a.session.gate.graph.a.items()}
    assert b.session.gate.graph.a["implant_candidates"].state == "edited_by_clinician"
    assert b.session.gate.graph.a["approved_plan"].state != "approved"
    assert b.adapter.panel.undo() is None  # new history after Open


def test_restore_runs_with_observers_suppressed_and_ignores_commit_callbacks(rig: Rig) -> None:
    ed = rig.editor
    ai = ed.ai_pose
    ed.set_platform((ai.platform_lps[0] + 1.0, ai.platform_lps[1], ai.platform_lps[2]))
    seen = []
    orig = ed.restore_pose
    ed.restore_pose = lambda pose: (seen.append(rig.adapter.suppressed), orig(pose))[1]
    n = len(rig.records)
    version = rig.session.gate.graph.a["implant_candidates"].version
    rig.adapter.panel.undo()
    assert seen == [True] and rig.adapter.suppressed is False
    assert len(rig.records) == n  # undo itself is not an editor record
    rig.adapter.suppressed = True
    rig.adapter.on_implant_commit(ai.replaced(diameter_mm=5.0))
    rig.adapter.suppressed = False
    assert len(rig.records) == n
    assert rig.session.gate.graph.a["implant_candidates"].version == version + 1  # only the undo version


def test_read_only_mode_blocks_recording(rig: Rig) -> None:
    rig.session.layers.set_mode("patient_consultation")
    assert not rig.adapter.can_edit()
    _window(rig.step)
    rig.adapter.on_windows_changed()
    assert rig.step.windows == []
    with pytest.raises(SessionStateError):
        rig.adapter.panel.undo()
