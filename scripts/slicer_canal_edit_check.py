"""V2-35. Exercise the Step 3 editor with both local bundles, without approvals.

Run with Slicer --no-main-window --additional-module-paths slicer/ImplantVN
--python-script scripts/slicer_canal_edit_check.py --exit-after-startup.
PythonSlicer alone checks the bundle geometry and pathway without the Qt shell.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "slicer" / "ImplantVN"), str(ROOT / "scripts")]

import ivn
from ivn import frames
from ImplantVNLib.logic import real_sample
from ImplantVNLib.logic.canal_step import ARTIFACT_ID, _check_fov, build_canal_draft, tube_polydata_ras
from ImplantVNLib.logic.workflow_gate import WorkflowGate
from slicer_session_roundtrip_check import _add, _pump, _step


def _bundle_check():
    for key in ("real_lower", "real_upper"):
        bundle = real_sample.load_real_bundle(real_sample.real_bundle_dir(key))
        gate = WorkflowGate(bundle.pathway)
        assert (ARTIFACT_ID in gate.graph.a) == (key == "real_lower")
        if key == "real_lower":
            dims = np.array(bundle.volume_data.shape[::-1])
            affine = bundle.volume_affine_lps
            ijk = (dims - 1) / 2 + np.array([[-4, 0, 0], [0, 1, 0], [4, 0, 0]])
            points = ijk @ affine[:3, :3].T + affine[:3, 3]
            _check_fov(points, affine, np.column_stack([np.zeros(3), dims - 1]))
            for radius in (1.5, 2.2):
                draft = build_canal_draft(points, radius, input_frame="CBCT_LPS")
                assert tube_polydata_ras(draft).GetNumberOfPolys() > 0
        print(f"[V2-35] PythonSlicer {key} geometry/pathway PASS", flush=True)
        del bundle


def _assert_gap(panel, points, radius, expected):
    assert panel.approval_blocker() is None, str(panel._status.text)
    draft = panel.draft
    assert draft is not None and draft.requires_doctor_confirmation and draft.status == "ESTIMATED"
    np.testing.assert_allclose(draft.path.points, points, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(draft.path.radii_mm, np.full(len(points), radius))
    np.testing.assert_allclose(panel.clearance_mm, expected, atol=1e-8, rtol=0)
    assert "ESTIMATED" in panel._status.text and f"{expected:.3f}" in panel._status.text
    model = panel._scene.model
    assert model.GetDisplayNode().GetVisibility() and model.GetAttribute("ImplantVN.requires_doctor_confirmation") == "true"
    mesh = model.GetPolyData()
    assert mesh.GetNumberOfPolys() > 0
    vertices = np.array([mesh.GetPoint(i) for i in range(mesh.GetNumberOfPoints())])
    for center in frames.lps_to_ras_points(points):
        # One 32-sided ring of the actual VTK tube at each control point.
        distances = np.linalg.norm(vertices - center, axis=1)
        assert np.count_nonzero(np.abs(distances - radius) < 1e-6) >= 32
    return mesh


def _assert_blocked(panel):
    assert panel.approval_blocker()
    assert panel.draft is None and panel.clearance_mm is None
    assert panel._scene.model.GetPolyData() is None and not panel._scene.model.GetDisplayNode().GetVisibility()


def _stale_delivery(shell, retired):
    """Deliver an old Qt callback while a newer edit can still be pending."""
    panel = shell.canal_panel
    graph = shell.session.gate.graph
    before = deepcopy((graph.a, graph.log))
    draft, pending, cad = panel.draft, panel._timer.pending, shell.session_panel.current_cad
    panel._timer._fire(retired)
    assert panel.draft is draft and panel._timer.pending == pending
    assert shell.session_panel.current_cad == cad and (graph.a, graph.log) == before


def _lower(shell, folder):
    sp, session, panel = shell.session_panel, shell.session, shell.canal_panel
    shell._quick_buttons["real_lower"].click()
    _pump()
    assert session.demo_bundle.case_key == "real_lower" and session.demo_bundle.masks
    _step(shell, 5)
    shell.real_seed_panel.button.click()
    _pump(0.08)
    _step(shell, 7)
    editor = shell.implant_edit_panel.editor
    spin = shell.implant_edit_panel.platform_spins[0]
    spin.setValue(spin.value + 0.75)
    editor.flush()
    pose = session.current_real_pose()
    assert pose == sp.current_cad.implant_pose == editor.current_pose
    _step(shell, 3)
    panel._draw.click()
    scene = panel._scene
    assert scene is not None
    node = scene.markups
    axis = np.asarray(pose.axis_lps)
    normal = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    normal /= np.linalg.norm(normal)
    tangent = np.cross(axis, normal)
    mid = np.asarray(pose.platform_lps) + pose.length_mm * axis / 2 + 6 * normal
    points = np.array([mid - 3 * tangent, mid, mid + 3 * tangent])
    panel._radius.setValue(1.5)
    _add(node, points)
    panel._end_placement()
    _pump(0.1)
    assert panel._points.count == 3
    base_gap = 6 - pose.diameter_mm / 2 - 1.5
    first = _assert_gap(panel, points, 1.5, base_gap)
    assert sp.current_cad.canal_radius_mm == 1.5
    panel._points.setCurrentRow(1)
    points[1] -= normal
    node.SetNthControlPointPositionWorld(1, *frames.lps_to_ras_points(points[1])[0])
    assert panel._timer.pending
    _pump(0.1)
    # Symmetric equal-chord Catmull-Rom bend. The closest point is the moved
    # middle knot, 5 mm from the axis. max |C''| = 4 gives 8 K2 subintervals.
    moved_gap = 5 - pose.diameter_mm / 2 - 1.5 - 4 / (8 * 8**2)
    moved = _assert_gap(panel, points, 1.5, moved_gap)
    assert first is not moved and panel._points.currentRow == 1
    panel._radius.setValue(2.2)
    _pump(0.1)
    final_gap = moved_gap - 0.7
    wider = _assert_gap(panel, points, 2.2, final_gap)
    assert moved is not wider
    print(f"[V2-35] real_lower K10 mm {base_gap:.7f} -> {moved_gap:.7f} -> {panel.clearance_mm:.7f}", flush=True)

    saved = sp.current_cad
    assert saved.requires_doctor_confirmation and saved.user_edited
    assert saved.canal_radius_mm == 2.2
    np.testing.assert_array_equal(saved.canal_points_lps, points)
    _step(shell, 7)
    editor.set_platform(np.asarray(pose.platform_lps) + 0.5 * normal)
    editor.flush()
    _step(shell, 3)
    _assert_gap(panel, points, 2.2, final_gap - 0.5)
    assert sp.undo() == saved
    _assert_gap(panel, points, 2.2, final_gap)
    panel._points.setCurrentRow(1)
    field = panel._coordinates[0]
    assert field.enabled
    field.setValue(field.value + 0.4)
    edited = points.copy()
    edited[1, 0] = field.value
    _pump(0.1)
    np.testing.assert_array_equal(panel.draft.path.points, edited)
    assert panel.clearance_mm != final_gap
    panel._insert.click()
    _pump(0.1)
    assert panel._points.currentRow == 2
    np.testing.assert_allclose(panel.draft.path.points, np.insert(edited, 2, edited[1:].mean(axis=0), axis=0))

    panel._radius.setValue(1.9)
    old = panel._timer.generation
    panel._delete.click()
    assert panel._timer.pending
    _stale_delivery(shell, old)
    _pump(0.1)
    np.testing.assert_array_equal(panel.draft.path.points, edited)
    assert panel.draft.path.radii_mm[0] == 1.9
    panel._radius.setValue(1.8)
    old = panel._timer.generation
    restored = sp.undo()  # synchronously collect and undo pending 1.8
    assert restored.canal_radius_mm == 1.9 and sp._stack.can_redo
    assert node.GetScene() is None and scene.model.GetScene() is None and not scene._observers
    panel._radius.setValue(2.1)
    assert panel._timer.pending
    _stale_delivery(shell, old)
    _pump(0.1)
    assert sp.current_cad.canal_radius_mm == 2.1 and not sp._stack.can_redo

    # Flush invalid edits through the very same approval guard used by Step 3.
    for value in (0.0, -1.0, np.nan, np.inf, -np.inf):
        panel._radius.setValue(2.2)
        panel._radius.setValue(value)
        _assert_blocked(panel)
    panel._radius.setValue(2.2)
    node = panel._scene.markups
    node.SetNthControlPointPositionWorld(1, 1e5, 1e5, 1e5)
    _assert_blocked(panel)
    assert "FOV" in panel._status.text
    _add(node, [points[2] + tangent])
    _assert_blocked(panel)
    assert panel._points.count == 4
    panel._points.setCurrentRow(3)
    panel._delete.click()
    _assert_blocked(panel)
    assert panel._points.count == 3
    node.SetNthControlPointPositionWorld(1, *frames.lps_to_ras_points(points[1])[0])
    _pump(0.1)
    _assert_gap(panel, points, 2.2, final_gap)
    assert session.gate.graph.a[ARTIFACT_ID].state == "edited_by_clinician"
    assert not any(a.state == "approved" for a in session.gate.graph.a.values())
    path = folder / "edit.ivnsess.json"
    sp.save(path)
    graph_before = deepcopy((session.gate.graph.a, session.gate.graph.log))
    panel._points.setCurrentRow(1)
    panel._delete.click()
    _pump(0.1)
    panel._delete.click()
    _assert_blocked(panel)
    panel._radius.setValue(1.6)
    assert panel._timer.pending
    old = panel._timer.generation
    state = sp.open(path)
    _stale_delivery(shell, old)
    _pump(0.1)
    assert (session.gate.graph.a, session.gate.graph.log) == graph_before
    assert sp.current_cad == state.cad and not sp._stack.can_undo
    _assert_gap(panel, points, 2.2, final_gap)
    print("[V2-35] real_lower PASS drag/edit/insert/delete, FOV, Undo/Open, graph", flush=True)


def main(slicer):
    assert Path(ivn.__file__).resolve().parent == ROOT / "ivn"
    print(f"[V2-35] ivn={ivn.__file__}", flush=True)
    if slicer is None:
        _bundle_check()
        return
    os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
    rep = slicer.modules.implantvn.createNewWidgetRepresentation()
    shell = rep.self().shell_view
    shell.chairside.advanced.setChecked(True)
    shell.set_workflow_mode("demo")
    with tempfile.TemporaryDirectory(prefix="ivn-canal-") as temp:
        folder = Path(temp)
        root = shutil.copytree(real_sample.real_bundle_dir("real_lower"), folder / "real_lower")
        shell.session_bundle_dir_provider = lambda _bundle: root
        _lower(shell, folder)
        panel = shell.canal_panel
        previous = panel._scene
        panel._radius.setValue(1.7)
        assert panel._timer.pending
        old = panel._timer.generation
        shell._quick_buttons["real_upper"].click()
        _pump(0.1)
        _step(shell, 3)
        assert shell.session.demo_bundle.case_key == "real_upper" and shell.session.demo_bundle.masks
        assert previous.markups.GetScene() is None and previous.model.GetScene() is None and not previous._observers
        _stale_delivery(shell, old)
        assert panel.widget.isHidden() and not panel._draw.enabled and not panel._radius.enabled
        panel._toggle_placement(True)
        panel._queue_update()
        _pump()
        assert panel._scene is None and panel.draft is None and panel.clearance_mm is None
        assert not panel._timer.pending and not panel._points.count and panel.approval_blocker() is None
        assert ARTIFACT_ID not in shell.session.gate.graph.a
        assert not any(a.state == "approved" for a in shell.session.gate.graph.a.values())
        slicer.mrmlScene.Clear(0)
        _pump()
        assert shell.session.demo_bundle is None and not panel._timer.pending
        assert panel._scene is None and shell.session_panel._stack is None
        print("[V2-35] real_upper PASS hidden/refused, scene closed", flush=True)


if __name__ == "__main__":
    try:
        import slicer
    except ImportError:
        slicer = None
    if not hasattr(slicer, "mrmlScene"):
        main(None)
    else:
        try:
            main(slicer)
        except Exception:
            traceback.print_exc()
            slicer.util.exit(1)
        else:
            slicer.util.exit(0)
