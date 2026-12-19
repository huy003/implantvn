"""Slicer 5.8.1 --no-main-window, both local segmented demo cases, aggregate output only.

The held-out pairs probe recovery relative to the initial ESTIMATED surface pose.
They are not independently annotated clinical targets.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import traceback

import numpy as np


def _read_pose(node):
    import slicer
    import vtk
    from ImplantVNLib.logic.mrml_bridge import transform_ras_to_lps

    matrix = vtk.vtkMatrix4x4()
    assert node.GetMatrixTransformToParent(matrix)
    return transform_ras_to_lps(slicer.util.arrayFromVTKMatrix(matrix))


def _check_dragger_center(panel):
    from ivn import frames

    node = panel._transform_node
    assert panel._dragger.checked and panel._transform_observer is not None
    local = frames.ras_to_lps_points(node.GetCenterOfTransformation())
    world = frames.apply(_read_pose(node), local)[0]
    np.testing.assert_allclose(world, panel._pivot(), atol=1e-9, rtol=0)


def _check_parent_rollback(panel):
    import slicer
    from ImplantVNLib.logic.mrml_bridge import set_linear_transform_from_lps
    from slicer_e2e_real_chain import _wait_until

    node = panel._transform_node
    display = node.GetDisplayNode()
    assert display.GetEditorVisibility() and panel._transform_observer is not None
    pose = panel._preview_pose.copy()
    axes = panel._axis_values.copy()
    parent = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
    try:
        shift = np.eye(4)
        shift[:3, 3] = [4., -3., 2.]
        set_linear_transform_from_lps(parent, shift)
        # Detaching inside this setter's TransformModifiedEvent crashed Slicer 5.8.1.
        node.SetAndObserveTransformNodeID(parent.GetID())
        assert node.GetParentTransformNode() is parent
        assert not panel._dragger.checked and not display.GetEditorVisibility()
        assert panel._transform_observer is None and not panel._timer.isActive()
        _wait_until(lambda: node.GetParentTransformNode() is None, "detach parent", timeout=5)
        assert panel._model.GetParentTransformNode() is node
        assert panel.session.registration_qc is None and panel.last_p2v is None
        assert "CHƯA ĐẠT" in panel._status.text
        np.testing.assert_array_equal(panel._preview_pose, pose)
        np.testing.assert_array_equal(panel._axis_values, axes)
        np.testing.assert_allclose(_read_pose(node), pose, atol=1e-10, rtol=0)
    finally:
        slicer.mrmlScene.RemoveNode(parent)


def _check_qc(panel, pose, source, dest):
    from ivn import frames
    from ImplantVNLib.logic import reg_step

    qc = panel.session.registration_qc
    assert qc is not None, str(panel._status.text)
    assert qc.status == "ESTIMATED" and qc.requires_doctor_confirmation
    assert not qc.registration.gate.passed and "landmark_pairs" in qc.failed_checks
    assert panel.session.approval_blocker(4)
    for actual in (panel._preview_pose, _read_pose(panel._transform_node), qc.registration.transform_ios_to_cbct):
        np.testing.assert_allclose(actual, pose, atol=1e-10, rtol=0)
    axes = reg_step.manual_parameters(panel._base_pose, pose, panel._pivot())
    np.testing.assert_allclose([axis.value for axis in panel._axes], axes, atol=.005, rtol=0)
    tre = np.sqrt(np.mean(np.sum((frames.apply(pose, source) - dest) ** 2, axis=1)))
    np.testing.assert_allclose(qc.registration.heldout_tre_mm, tre, atol=1e-9)
    assert qc.fit_rms_mm is None and qc.surface.rms_mm is not None
    for label in ("ESTIMATED", f"TRE kiểm định {tre:.3f} mm", f"RMS lân cận {qc.surface.rms_mm:.3f} mm"):
        assert label in panel._status.text, str(panel._status.text)
    return tre


def _check_detached(previous):
    if previous:
        node, display, graph, snapshot = previous
        assert not display.GetEditorVisibility()
        assert node.GetScene() is None and display.GetScene() is None
        assert vars(graph) == snapshot


def _run_case(shell, key, previous):
    import slicer
    import vtk
    from ImplantVNLib.logic import reg_step
    from ImplantVNLib.logic.mrml_bridge import set_linear_transform_from_lps
    from ivn import frames
    from slicer_e2e_real_chain import _wait_until
    from slicer_l5_widgets_check import _click, _step

    _check_detached(previous)
    _step(shell, 4)
    panel = shell.reg_panel
    if getattr(panel, "auto_busy", False) and hasattr(panel, "wait_auto"):
        panel.wait_auto()
    graph = shell.session.gate.graph
    snapshot = deepcopy(vars(graph))
    assert panel.last_proposal.status == "ESTIMATED", str(panel._status.text)
    node = panel._transform_node
    assert not panel._dragger.checked and panel._transform_observer is None
    _click(panel._dragger)
    display = node.GetDisplayNode()
    assert display.IsA("vtkMRMLTransformDisplayNode") and display.GetEditorVisibility()
    assert display.GetEditorVisibility3D() and display.GetEditorSliceIntersectionVisibility()
    assert not display.GetEditorScalingEnabled() and not display.GetEditorScalingSliceEnabled()
    _click(panel._dragger)
    assert not display.GetEditorVisibility() and panel._transform_observer is None
    _click(panel._dragger)
    assert node.GetDisplayNode() is display and panel._transform_observer is not None

    base = panel._base_pose.copy()
    mesh = panel._bundle.meshes[panel._mesh_index - 1]
    # A drag with no landmarks must not invent a TRE. Adjust one spinbox and check
    # that the other five parameters keep their full precision.
    pivot = panel._pivot()
    delta = [.3123, -.4234, .2345, .5432, -.3215, .4101]
    moved = reg_step.manual_transform(base, delta[:3], delta[3:], pivot)
    set_linear_transform_from_lps(node, moved)
    panel._axes[0].setValue(.8)
    _check_dragger_center(panel)
    expected = reg_step.manual_transform(base, [.8, *delta[1:3]], delta[3:], pivot)
    _wait_until(lambda: not panel._timer.isActive(), "auto QC", timeout=60)
    np.testing.assert_allclose(_read_pose(node), expected, rtol=0, atol=1e-10)
    assert shell.session.registration_qc.registration.heldout_tre_mm is None
    assert "TRE kiểm định chưa đo được" in panel._status.text
    # Enter local coordinates in both Markups nodes. IOS has the registration parent.
    source = np.unique(mesh.vertices_lps[::max(1, len(mesh.vertices_lps) // 12)], axis=0)
    dest = frames.apply(base, source)
    for marks, points in zip(panel._markup_nodes[2:], (source, dest)):
        for point in frames.lps_to_ras_points(points):
            assert marks.AddControlPoint(vtk.vtkVector3d(*point)) >= 0
        if marks is panel._markup_nodes[2]:
            _click(panel._p2v_btn)
            assert panel.last_p2v is None and "P2V" in panel._status.text
            np.testing.assert_allclose(_read_pose(node), expected)

    set_linear_transform_from_lps(node, moved)
    np.testing.assert_allclose([a.value for a in panel._axes], delta, atol=.005, rtol=0)
    _wait_until(lambda: not panel._timer.isActive(), "drag QC", timeout=60)
    tre = _check_qc(panel, moved, source, dest)
    for i, j, value in ((0, 0, -1.), (0, 0, 0.), (1, 1, 1.02), (0, 2, .02)):
        invalid = np.eye(4)
        invalid[i, j] = value
        matrix = slicer.util.vtkMatrixFromArray(frames.lps_to_ras_matrix(invalid @ moved))
        node.SetMatrixTransformToParent(matrix)
        assert "CHƯA ĐẠT" in panel._status.text and not panel._timer.isActive()
        assert shell.session.registration_qc is None
        np.testing.assert_allclose(_read_pose(node), moved, atol=1e-10, rtol=0)
        np.testing.assert_allclose(panel._preview_pose, moved, atol=1e-10, rtol=0)

    _click(panel._p2v_btn)
    result = panel.last_p2v
    assert result is not None, str(panel._status.text)
    assert result.status == "ESTIMATED" and result.requires_doctor_confirmation
    assert f"RMS P2V {result.rms_mm:.3f} mm" in panel._status.text
    refined = _check_qc(panel, result.transform_ios_to_cbct, source, dest)
    assert refined < tre and abs(refined - result.heldout_tre_mm) < 1e-9
    _check_dragger_center(panel)
    _check_parent_rollback(panel)
    assert graph is shell.session.gate.graph and vars(graph) == snapshot
    _click(panel._dragger)
    panel._reset_manual()
    _check_dragger_center(panel)
    np.testing.assert_allclose(_read_pose(node), base, atol=1e-10, rtol=0)
    _wait_until(lambda: not panel._timer.isActive(), "reset QC", timeout=60)
    np.testing.assert_array_equal(panel._base_pose, base)
    assert graph is shell.session.gate.graph and vars(graph) == snapshot
    assert display.GetEditorVisibility()
    print(f"[V2-27] {key} PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. "
          f"Relative TRE {tre:.6f} -> {refined:.6f} mm, P2V RMS {result.rms_mm:.6f} mm", flush=True)
    return node, display, graph, snapshot


def main():
    import slicer

    repo = Path(slicer.modules.implantvn.path).resolve().parents[2]
    sys.path[:0] = [str(repo / "scripts"), str(repo)]
    import ivn
    from slicer_e2e_real_chain import run_cases

    print(ivn.__file__, flush=True)
    assert Path(ivn.__file__).resolve().parents[1] == repo
    previous = None

    def check(shell, key, _directory, _manager):
        nonlocal previous
        previous = _run_case(shell, key, previous)
        if key == "real_upper":
            slicer.mrmlScene.Clear(0)
            slicer.app.processEvents()
            _check_detached(previous)
            panel = shell.reg_panel
            assert panel._transform_node is None and panel._transform_observer is None
            assert panel._scene_observer is None and not panel._dragger.checked
            assert panel.last_p2v is None and not panel._timer.isActive()
            assert shell.session.demo_bundle is None and shell.session.registration_qc is None
            print("[V2-27] scene close PASS", flush=True)

    run_cases(check, "V2-27")


if __name__ == "__main__":
    import slicer

    try:
        main()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
