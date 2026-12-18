"""Phantom tests for the real-workflow edit scene and the view-only placement."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EXT = Path(__file__).resolve().parents[1]
for _p in (str(_EXT), str(_EXT.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    ARTIFACT_ID,
    LABEL_SEED_RESTORE_VI,
    UNKNOWN,
    PlacementEditError,
    build_editor_for_session,
    estimated_view_pose,
)
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui.implant_edit import ImplantEditPanel  # noqa: E402


@pytest.fixture
def session():
    volume = np.zeros((9, 7, 5), dtype=np.float32)
    # I->P by 2 mm, J->L by -3 mm, K->S by 4 mm; voxel center is (2, 3, 4).
    affine = np.array([[0, -3, 0, 80], [2, 0, 0, -20], [0, 0, 4, 100], [0, 0, 0, 1]], dtype=float)
    bundle = SimpleNamespace(
        is_real=True, case_id="SYNTHETIC-REAL-WORKFLOW", site_fdi=46, pathway="mandible",
        volume_data=volume, volume_affine_lps=affine, masks={"mandible": np.zeros_like(volume, dtype=bool)},
    )
    s = ShellSession(workflow_mode="demo")
    s.load_demo_bundle(bundle, SimpleNamespace(volume_node=object()))
    s.select_step(7)
    return s


class Scene:
    def __init__(self, pose):
        self.base_pose = pose
        self.shown = None
        self.disposed = False

    @classmethod
    def for_real_case(cls, model, axis, pose):
        # Real scene refs have no implant and axis nodes; the scene owns those nodes.
        assert model is None and axis is None
        return cls(pose)

    def attach(self, editor):
        self.editor = editor

    def show_pose(self, pose, *, rebuild):
        self.shown = pose
        if rebuild:
            self.base_pose = pose

    def dispose(self):
        self.disposed = True


def test_estimated_seed_uses_oblique_volume_center(session):
    pose = estimated_view_pose(session.demo_bundle)
    assert pose.platform_lps == (71.0, -16.0, 116.0)
    assert pose.axis_lps == (0.0, 0.0, -1.0)


def test_real_seed_creates_edit_scene_and_restores_l8_as_clinician_edit(session):
    actor = "SYNTHETIC-REVIEWER-1"
    session.set_workflow_mode("audit")
    session.real_missing = lambda _step: []
    for step_idx in range(1, 7):
        session.gate.approve_step(step_idx, actor)
    p = estimated_view_pose(session.demo_bundle)
    session.set_real_implant_seed(p.platform_lps, p.axis_lps, p.diameter_mm, p.length_mm, actor)
    editor = build_editor_for_session(session, actor_provider=lambda: actor, scene_factory=Scene.for_real_case)
    assert editor.scene.shown.same_as(p)
    assert editor.last_report.verdict == UNKNOWN
    move = np.eye(4)
    move[:3, 3] = (1, -2, 3)
    editor.on_scene_transform(move)
    assert editor.current_pose.platform_lps == (72.0, -18.0, 119.0)
    assert session.gate.graph.a[ARTIFACT_ID].state == "edited_by_clinician"
    editor.restore_ai()
    assert editor.current_pose.same_as(p)
    assert editor.ledger[-1].label_vi == LABEL_SEED_RESTORE_VI
    assert session.gate.graph.a[ARTIFACT_ID].state == "edited_by_clinician"
    editor.dispose()
    assert editor.scene.disposed


def test_preview_drag_has_no_l8_commit_or_safety_pass(session, monkeypatch):
    monkeypatch.setattr(ImplantEditPanel, "_has_slicer", staticmethod(lambda: False))
    panel = ImplantEditPanel(session, lambda: "", lambda: None, on_commit=lambda _: pytest.fail("Preview committed"))
    editor = panel._ensure_editor()
    assert editor.preview_only and editor.approval_blocker()
    assert session.real_seed is None and session.plan_edit is None and panel.ensure_editor() is None
    graph = session.gate.graph
    before = {key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log)
    editor.set_platform((72.0, -18.0, 119.0))
    assert editor.current_pose.platform_lps == (72.0, -18.0, 119.0)
    assert editor.last_report.verdict == UNKNOWN and editor.can_undo()
    assert ({key: (a.state, a.version) for key, a in graph.a.items()}, len(graph.log)) == before
    session.select_step(5)
    assert panel._ensure_editor() is None
    session.set_workflow_mode("audit")
    with pytest.raises(PlacementEditError, match="mốc L8"):
        build_editor_for_session(session, actor_provider=lambda: "")
