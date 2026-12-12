"""A11-25 independent synthetic probes. Strict xfails point to open audit findings."""
from __future__ import annotations

import json
import sys
from concurrent.futures import Future
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from ivn import guide_pipeline, ios_close, mesh_io
from ivn.crown_tibase import cylinder_mesh
from ivn.guide_body import min_wall_thickness
from ivn.mesh_selfint import self_intersections

_EXTENSION = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
if _EXTENSION not in sys.path:
    sys.path.insert(0, _EXTENSION)

from ImplantVNLib.logic import prosthetic_step, shell_logic
from ImplantVNLib.logic.guide_export_step import register_guide_export_step
from ImplantVNLib.logic.implant_edit import EditPose, PlacementEditor
from ImplantVNLib.logic.real_sample import RealSampleBundle
from ImplantVNLib.logic.workflow_gate import WorkflowGateError
from ImplantVNLib.ui.guide_export_panel import GuideExportPanel, PREVIEW_LABEL
from ImplantVNLib.ui.implant_edit import ImplantEditPanel
from ImplantVNLib.ui.main_shell import ImplantVNShellView
from ImplantVNLib.ui.prosthetic_panel import ProstheticPanel
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter


def _counts(triangles, kept, caps):
    v = np.asarray(triangles, dtype=float).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    full = self_intersections(v, f, query=np.arange(kept, len(f)), backend="numpy")[0]
    reduced = ios_close._selfint_new_faces(v, f, kept, caps, [(np.array([0., 0., 1.]), 0.)])
    return full, reduced


_CAP = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
_CROSS = [(.25, .1, -.1), (.25, .1, .1), (.25, .6, .1)]


@pytest.mark.parametrize("kept", [0, 1])
def test_cap_crossing_original_or_patch(kept):
    triangles = [_CROSS, _CAP] if kept else [_CAP, _CROSS]
    assert _counts(triangles, kept, 1) == (1, 1)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G1: 1e-6 grouping skips noncoplanar faces")
def test_cap_band_is_not_exact_coplanarity():
    # Both pass the crop's on_plane predicate. Intersection x=.5, 0<y<.5.
    a = [(0, 0, 2e-7), (1, 0, 8e-7), (0, 1, 2e-7)]
    b = [(0, 0, 8e-7), (1, 0, 2e-7), (0, 1, 8e-7)]
    full, reduced = _counts([a, b], 0, 2)
    assert full == 1
    assert reduced == full


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G2: original-original pair counted as new")
def test_original_pair_above_cap_is_excluded():
    a = [(0, 0, .02), (1, 0, .02), (0, 1, .02)]
    b = [(.25, .1, .01), (.25, .1, .03), (.25, .6, .03)]
    full, reduced = _counts([a, b, _CAP], 2, 1)
    assert full == 0
    assert reduced == full


@pytest.mark.parametrize("t", [.375, .75, 1.125, 1.5, 1.875, 2.25, 2.599, 2.601, 2.625, 2.999])
def test_four_segment_midpoints_joins_and_threshold(t):
    # Flat end centres, including exact segment joins and the cap neighbourhood.
    v, f = cylinder_mesh(4., t, (0, 0, 0), (0, 0, 1), sides=16)
    for fast in (False, True):
        measured, _ = min_wall_thickness(v, f, cap_mm=3., spacing_mm=.23, sample_spacing_mm=.23,
                                         fail_below_mm=2.6, fail_fast=fast)
        assert measured == pytest.approx(t, abs=1e-10)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G3: max over oblique retries masks thin wall")
def test_flat_box_below_gate_stays_below_gate():
    v = np.array([(x, y, z) for z in (-1.295, 1.295) for y in (-4, 4) for x in (-4, 4)])
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    f = np.array([face for a, b, c, d in quads for face in ((a, b, c), (a, c, d))])
    args = dict(cap_mm=3., spacing_mm=.23, sample_spacing_mm=.23)
    raw, _ = min_wall_thickness(v, f, **args)
    gated, _ = min_wall_thickness(v, f, **args, fail_below_mm=2.60, fail_fast=True)
    assert raw == pytest.approx(2.59)
    assert gated < 2.60


def _bundle(jaw):
    return RealSampleBundle(
        case_key=f"real_{jaw}", case_id=f"SYNTHETIC-{jaw}", data_kind="SYNTHETIC_TEST",
        pathway="mandible" if jaw == "lower" else "maxilla", disclaimer_vi="PHANTOM",
        volume_data=np.zeros((24, 24, 24), dtype=np.int16), volume_affine_lps=np.eye(4),
        meshes=[], locks={}, meta={}, masks={"adjacent_roots": np.zeros((24, 24, 24), bool)},
    )


_POSE = EditPose((10., 10., 10.), (0., 0., -1.), 4., 6.)


@pytest.fixture
def session():
    s = shell_logic.ShellSession(workflow_mode="demo")
    s.load_real_bundle(_bundle("lower"))
    s.select_step(7)
    s.draft_implant_pose = _POSE
    return s


def _graph(s):
    graph = s.gate.graph
    return {k: (a.state, a.version) for k, a in graph.a.items()}, list(graph.log)


def test_pdf_qt_markup_and_audit_dispatch(session, monkeypatch, tmp_path):
    printer, doc = Mock(), Mock()
    printer.setOutputFileName.side_effect = lambda name: Path(name).write_bytes(b"%PDF-stub")
    monkeypatch.setitem(sys.modules, "qt", NS(QPrinter=Mock(return_value=printer),
                                               QTextDocument=lambda: doc, QFont=Mock()))
    shell = ImplantVNShellView(session)
    shell.pdf_output_dir = tmp_path
    before = _graph(session)
    shell._on_export_pdf()
    html = doc.setHtml.call_args.args[0]
    for marker in ("CHƯA DUYỆT", "GIÁ: CHƯA ĐỊNH (UNKNOWN)", "Kết luận an toàn: UNKNOWN",
                   "UNKNOWN (thiếu phân đoạn)", "UNKNOWN (phân đoạn rỗng)", "ESTIMATED"):
        assert marker in html
    assert "CHƯA DUYỆT" in printer.setDocName.call_args.args[0]
    assert (tmp_path / "report_real_lower_DRAFT.pdf").is_file()
    session.set_workflow_mode("audit")
    with pytest.raises(WorkflowGateError):
        session.export_draft_report(tmp_path)
    shell._on_export_pdf()
    doc.print_.assert_called_once()
    assert _graph(session) == before and not session.gate.can_export_report()


def _pending_preview(session, monkeypatch):
    panel = object.__new__(GuideExportPanel)
    panel.session = session
    panel.step = register_guide_export_step(session)
    panel.last_result = panel.step.last_result = None
    panel.last_preview = panel.preview_node = None
    panel.preview_button, panel.status, panel._preview_timer = Mock(), Mock(), Mock()
    transform = NS(GetMatrixTransformToWorld=lambda matrix: True)
    model = NS(GetID=lambda: "IOS", GetParentTransformNode=lambda: transform)
    panel.ios_provider = lambda: model
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))
    panel._preview_inputs = panel._preview_key()
    panel._preview_future = Future()
    panel._preview_future.set_result(NS(guide=NS(body=NS(vertices=[], faces=[]))))
    monkeypatch.setattr(prosthetic_step, "publish_mesh", Mock())
    return panel


@pytest.mark.parametrize("change", ["upper", "audit", "pose"])
def test_late_worker_dropped(session, monkeypatch, change):
    panel = _pending_preview(session, monkeypatch)
    if change == "upper":
        session.load_real_bundle(_bundle("upper"))
    elif change == "audit":
        session.set_workflow_mode("audit")
    else:
        session.draft_implant_pose = _POSE.replaced(platform_lps=(11., 10., 10.))
    panel._finish_preview()
    prosthetic_step.publish_mesh.assert_not_called()
    assert panel.preview_node is panel.last_preview is panel.last_result is panel.step.last_result is None


@pytest.mark.parametrize("change", ["upper", "audit"])
def test_preview_cleanup_and_no_promotion(session, monkeypatch, change):
    panel = _pending_preview(session, monkeypatch)
    before = _graph(session)
    panel._finish_preview()
    node = panel.preview_node
    node.SetSaveWithScene.assert_called_once_with(False)
    node.SetAttribute.assert_called_once_with("ImplantVN.Provenance", PREVIEW_LABEL)
    assert panel.last_preview is not None and panel.last_result is panel.step.last_result is None
    assert _graph(session) == before
    if change == "upper":
        session.load_real_bundle(_bundle("upper"))
    else:
        session.set_workflow_mode("audit")
    panel.refresh()
    node.GetScene().RemoveNode.assert_called_once_with(node)
    assert panel.preview_node is panel.last_preview is session.current_real_pose() is None
    if change == "audit":
        panel._on_preview()
        assert panel._preview_future is None
        session.set_workflow_mode("demo")
        assert session.current_real_pose() is None


def test_history_reset_both_directions(session):
    adapter = ShellSessionAdapter(session, editor_provider=lambda: None, window_step_provider=lambda: None,
                                  actor_provider=lambda: "SYNTH-OP", status=pytest.fail, refresh=lambda: None)
    adapter.bind_case()
    for jaw in ("upper", "lower"):
        pose = _POSE.replaced(axis_lps=(0., 0., -1. if jaw == "upper" else 1.))
        adapter.on_implant_commit(pose)
        assert adapter.panel.undo().implant_pose is None
        assert adapter.panel.redo().implant_pose == pose
        adapter.panel.undo()
        session.load_real_bundle(_bundle(jaw))
        adapter.bind_case()
        assert adapter.panel.undo() is adapter.panel.redo() is None
        assert adapter.panel.current_cad.implant_pose is session.current_real_pose() is None


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="U1: preview editor changes bypass shell refresh")
def test_drag_without_navigation_invalidates_running_preview(session, monkeypatch):
    shell = ImplantVNShellView(session)
    panel = _pending_preview(session, monkeypatch)
    shell.guide_export_panel = panel
    edit = shell.implant_edit_panel = ImplantEditPanel(session, lambda: "", shell._refresh_impl)
    edit._bundle_ref = session.demo_bundle
    edit.editor = PlacementEditor(None, session.gate, _POSE, actor_provider=lambda: "",
                                  step_available=session.step_available, preview_only=True,
                                  on_change=edit._on_editor_change)
    edit.editor.set_platform((12., 10., 10.))
    edit.editor.flush()
    panel._finish_preview()
    assert (session.current_real_pose(), panel.preview_node) == (edit.editor.current_pose, None)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="U2: old research export survives case change")
def test_export_result_cleared_on_case_change(session, monkeypatch):
    panel = _pending_preview(session, monkeypatch)
    panel.last_result = panel.step.last_result = object()
    session.load_real_bundle(_bundle("upper"))
    panel.refresh()
    assert panel.last_result is panel.step.last_result is None


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="U3: demo Ti-base remains in audit scene")
def test_auto_tibase_removed_when_leaving_demo(session):
    panel = ProstheticPanel(session, lambda: "", lambda: None)
    node = panel._tibase_node = Mock()
    session.set_workflow_mode("audit")
    panel.refresh()
    node.GetScene().RemoveNode.assert_called_once_with(node)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="U4: draft files published before labelling")
def test_stl_relabel_failure_leaves_no_unmarked_preview(tmp_path, monkeypatch):
    panel = object.__new__(GuideExportPanel)
    v, f = cylinder_mesh(2., 4., (0, 0, 0), (0, 0, 1), sides=12)
    guide = NS(body=NS(vertices=v, faces=f))
    out = tmp_path / "draft"

    def run(*args, **kwargs):
        return guide_pipeline._export(out, guide, {"timings_s": {}}, perf_counter())

    write = mesh_io.write_stl_binary

    def fail_write(*args, **kwargs):
        if "DO NOT PRINT" in kwargs.get("note", ""):
            raise OSError("synthetic write error")
        return write(*args, **kwargs)

    monkeypatch.setattr(panel, "_run_from_pose", run)
    monkeypatch.setattr(mesh_io, "write_stl_binary", fail_write)
    with pytest.raises(OSError, match="synthetic write error"):
        panel._run_preview(None, None, (v, f), out, .5, .05)
    if (out / "guide.stl").exists():
        assert b"DO NOT PRINT" in (out / "guide.stl").read_bytes()[:80]
        assert json.loads((out / "metadata.json").read_text(encoding="utf-8"))["preview_only"]
