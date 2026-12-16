"""Step 7 and 6 lifecycle regressions, using only synthetic geometry."""
from __future__ import annotations

import json
import sys
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic.guide_export_step import register_guide_export_step
from ImplantVNLib.logic.implant_edit import EditPose, PlacementEditor
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
from ImplantVNLib.ui.implant_edit import ImplantEditPanel
from ImplantVNLib.ui.main_shell import ImplantVNShellView
from ImplantVNLib.ui.prosthetic_panel import ProstheticPanel
from ivn import guide_pipeline, mesh_io
from ivn.crown_tibase import cylinder_mesh
from ivn.guide_body import GuideBodyResult, _mesh_sha256
from ivn.guide_window import GuideWindowResult
from tests.test_guide_pipeline import guide_inputs


def _bundle(jaw):
    return NS(is_real=True, case_id=f"synthetic-{jaw}", case_key=f"real_{jaw}",
              site_fdi=46 if jaw == "lower" else 16, pathway="mandible" if jaw == "lower" else "maxilla",
              volume_data=np.zeros((21, 21, 21)), volume_affine_lps=np.eye(4), masks={})


@pytest.fixture
def shell(monkeypatch, tmp_path):
    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(_bundle("lower"))
    session.select_step(7)
    session.draft_implant_pose = EditPose((10, 10, 10), (0, 0, -1), 4, 6)
    view = ImplantVNShellView(session)
    model = Mock()
    model.GetID.return_value = "IOS"
    model.GetPolyData.return_value.GetMTime.return_value = 1
    transform = model.GetParentTransformNode.return_value
    transform.GetMatrixTransformToWorld.return_value = True
    matrix = np.eye(4)
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: matrix[i, j])))
    view.matrix = matrix
    guide = view.guide_export_panel = object.__new__(GuideExportPanel)
    guide.session = session
    guide.step = register_guide_export_step(session)
    guide.pose_provider = session.current_real_pose
    guide.ios_provider = lambda: model
    guide.output_dir_provider = lambda: tmp_path
    guide.actor_provider = lambda: "BS. Minh"
    guide._preview_future = guide._preview_inputs = guide.last_preview = guide.preview_node = None
    guide._preview_timer, guide.preview_button, guide.status = Mock(), Mock(), Mock()
    guide.export_button, guide._place = Mock(), Mock()
    guide.ios = guide.rim = guide.implant_axis = NS(currentNode=lambda: None)
    guide._registered_mesh = lambda: ()
    guide._opt = lambda _, default: default
    guide.refresh()
    view.prosthetic_panel = ProstheticPanel(session, lambda: "BS. Minh", lambda: None, guide.ios_provider)
    edit = view.implant_edit_panel = ImplantEditPanel(session, lambda: "BS. Minh", view._on_pose_change)
    edit._bundle_ref = session.demo_bundle
    edit.editor = PlacementEditor(None, session.gate, session.current_real_pose(), actor_provider=lambda: "BS. Minh",
                                  step_available=session.step_available, preview_only=True,
                                  timer_factory=Mock, on_change=edit._on_editor_change)
    monkeypatch.setitem(sys.modules, "qt", NS())
    return view


def test_drag_export_undo_export_and_late_worker(shell, tmp_path):
    guide = shell.guide_export_panel
    editor = shell.implant_edit_panel.editor
    guide._preview_inputs = guide._preview_key()
    old = guide._preview_future = Future()
    assert old.set_running_or_notify_cancel()
    folder = guide._preview_dir = TemporaryDirectory(dir=tmp_path)
    guide._run_from_pose = Mock(return_value=NS(
        metadata={"timings_s": {"total": 1}, "guide_parameters": {"thickness_mm": 3}}, stl_path="research.stl"))
    editor.scene = Mock(base_pose=editor.current_pose)
    move = np.eye(4)
    move[0, 3] = 2
    editor.on_scene_transform(move)
    assert editor.pending and guide._preview_future is None
    assert shell.session.current_real_pose().platform_lps == (12, 10, 10)
    guide._on_export()
    assert guide._run_from_pose.call_args.args[1].platform_lps == (12, 10, 10)
    guide._preview_inputs = guide._preview_key()
    queued = guide._preview_future = Future()
    assert editor.undo()
    assert queued.cancelled() and guide.last_result is None
    guide._on_export()
    assert guide._run_from_pose.call_args.args[1].platform_lps == (10, 10, 10)
    assert shell.session.plan_edit is shell.session.real_seed is None
    old.set_result(object())
    guide._finish_preview()
    assert not Path(folder.name).exists() and guide.preview_node is None
    editor.set_platform((14, 11, 10))
    assert guide._implant_plan().platform_lps == (14, 11, 10)


def test_case_switch_and_cancel_clear_result_and_status(shell):
    panel = shell.guide_export_panel
    panel.step.last_result = object()
    assert panel.last_result is panel.step.last_result
    panel.output_dir_provider = lambda: ""
    panel._on_export()
    assert panel.last_result is panel.step.last_result is None
    panel.status.setText.assert_called_with("")
    panel.last_result = object()
    panel.status.setText("old")
    shell.session.load_demo_bundle(_bundle("upper"))
    assert panel.last_result is panel.step.last_result is None
    panel.refresh()
    panel.status.setText.assert_called_with("")


@pytest.mark.parametrize("change", ["audit", "pose", "ios_transform", "ios_mesh"])
def test_draft_crown_and_presenter_invalidated(shell, change):
    panel = shell.prosthetic_panel
    previous = panel.presenter
    crown = panel._tibase_node = Mock()
    bottom = Mock()
    panel._nodes.append(bottom)
    panel.refresh()
    assert panel._tibase_node is crown
    if change == "audit":
        shell.session.set_workflow_mode("audit")
    elif change == "pose":
        shell.implant_edit_panel.editor.set_platform((10, 12, 10))
    elif change == "ios_transform":
        shell.matrix[1, 3] = 1.0
    else:
        panel._ios_provider().GetPolyData.return_value.GetMTime.return_value += 1
    panel.refresh()
    panel.refresh()
    for node in (crown, bottom):
        node.GetScene().RemoveNode.assert_called_once_with(node)
    assert panel._tibase_node is None and not panel._nodes
    assert panel.presenter is not previous and panel.presenter.state.crown_tibase is None


@pytest.mark.parametrize("failure", ["stl", "json", "rename", None])
def test_atomic_preview_first_write_and_rollback(tmp_path, monkeypatch, failure):
    mesh = cylinder_mesh(2, 4, (0, 0, 0), (0, 0, 1), sides=12)
    panel = object.__new__(GuideExportPanel)
    verts = np.ascontiguousarray(mesh[0], dtype=np.float64)
    faces = np.ascontiguousarray(mesh[1], dtype=np.int64)
    verts.setflags(write=False)
    faces.setflags(write=False)
    msha = _mesh_sha256(verts, faces)
    body = GuideBodyResult(
        vertices=verts,
        faces=faces,
        label=mesh_io.STL_RESEARCH_LABEL,
        params={},
        grid_shape=(1, 1, 1),
        n_vertices_iso=len(verts),
        n_faces_iso=len(faces),
        checks={"mesh_sha256": msha},
    )
    gw = GuideWindowResult(body=body, windows=(), seats=(), provenance={})
    meta = {
        "label": mesh_io.STL_RESEARCH_LABEL,
        "approval_implied": False,
        "review_status": "draft",
        "requires_doctor_confirmation": True,
        "status": "ESTIMATED",
        "mesh_sha256": msha,
        "prepared_digest": "0" * 64,
        "timings_s": {},
    }
    panel._run_from_pose = Mock(
        return_value=guide_pipeline.PreparedGuide(
            gw, meta, recheck=lambda: {}, _verify_submitted=lambda _g, _m: None,
        )
    )
    out = tmp_path / "draft"
    writes = []
    write, write_text, rename = mesh_io.write_stl_binary, Path.write_text, Path.rename

    def stl(path, *args, **kwargs):
        assert not out.exists() and "DO NOT PRINT" in kwargs["note"]
        writes.append(path)
        count = write(path, *args, **kwargs)
        if failure == "stl":
            raise OSError("STL")
        return count

    def metadata(path, data, **kwargs):
        if path.name == "metadata.json":
            assert not out.exists() and json.loads(data)["preview_only"] is True
            if failure == "json":
                raise OSError("JSON")
        return write_text(path, data, **kwargs)

    def publish(path, destination):
        assert destination == out and not out.exists()
        assert b"DRAFT PREVIEW 0.38 mm - DO NOT PRINT" in (path / "guide.stl").read_bytes()[:80]
        assert json.loads((path / "metadata.json").read_text(encoding="utf-8"))["preview_only"] is True
        if failure == "rename":
            raise OSError("rename")
        return rename(path, destination)

    monkeypatch.setattr(mesh_io, "write_stl_binary", stl)
    monkeypatch.setattr(Path, "write_text", metadata)
    monkeypatch.setattr(Path, "rename", publish)
    if failure:
        with pytest.raises(OSError):
            panel._run_preview(None, None, mesh, out, 0.5, 0.05)
        assert not list(tmp_path.iterdir())
    else:
        result = panel._run_preview(None, None, mesh, out, 0.5, 0.05)
        assert result.stl_path.is_file() and result.metadata_path.is_file()
        assert list(tmp_path.iterdir()) == [out]
    assert len(writes) == 1


def test_prepared_geometry_never_exports_intermediate_research_stl(guide_inputs, monkeypatch):
    vertices, faces, _, params = guide_inputs
    started = perf_counter()
    writer = Mock(wraps=mesh_io.write_stl_binary)
    monkeypatch.setattr(mesh_io, "write_stl_binary", writer)
    prepared = guide_pipeline.run_guide_pipeline(vertices, faces, prepare_only=True, **params)
    writer.assert_not_called()
    assert not params["output_dir"].exists()
    result = guide_pipeline.export_guide_preview(params["output_dir"], prepared, label="draft",
                                                offset_source="synthetic", started=started)
    assert writer.call_count == 1
    assert b"DRAFT PREVIEW 0.35 mm - DO NOT PRINT" in result.stl_path.read_bytes()[:80]
    assert result.metadata["preview_only"] and "preview_only" not in prepared.metadata
    assert result.metadata["review_status"] == "draft"
