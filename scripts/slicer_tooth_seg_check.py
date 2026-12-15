"""V2-30 · Slicer --no-main-window --python-script scripts/slicer_tooth_seg_check.py.

Use the local segmented demo bundles. Simulate clicks at the V2-22 tooth cores,
never export coordinates, screenshots, masks or models. FDI has no ground truth.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from copy import deepcopy
import os
from pathlib import Path
import sys
import traceback

import numpy as np


def _open(shell, fdi, points):
    import slicer
    from slicer_l5_widgets_check import _add_points, _click, _step

    _step(shell, 3)
    box = shell.tooth_seg_box
    assert box.enabled and box.collapsed and shell.tooth_seg_panel is None
    box.collapsed = False
    slicer.app.processEvents()
    ui = shell.tooth_seg_panel
    assert ui.active() and ui.fdi.count == 17 and not ui.run_button.enabled
    shell.chairside.scroll.ensureWidgetVisible(ui.place_button)
    assert ui.place_button.visible and ui.run_button.visible
    ui.fdi.setCurrentIndex(ui.fdi.findData(fdi))
    assert ui.fdi.currentData == fdi and ui.seeds.currentNode() is None
    logic = slicer.app.applicationLogic()
    for index, point in enumerate(points):
        _click(ui.place_button)
        node = ui.seeds.currentNode()
        assert node and not node.GetSaveWithScene()
        assert logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID()
        interaction = logic.GetInteractionNode()
        assert interaction.GetCurrentInteractionMode() == interaction.Place, ascii(ui.status.text)
        _add_points(node, [point])
        interaction.SwitchToViewTransformMode()
        assert node.GetNumberOfDefinedControlPoints() == index + 1 and ui.run_button.enabled
    return ui, node


def _check_result(ui, key, fdi, up):
    from ImplantVNLib.logic.guide_export_step import mesh_from_model_node, points_from_markups_node
    from ivn.mesh_ops import mesh_topology_report
    from ivn.mesh_selfint import self_intersections
    from slicer_e2e_real_chain import _wait_until
    from slicer_l5_widgets_check import _click

    _click(ui.run_button)
    _wait_until(lambda: ui.future is None, "tooth isolation", timeout=120)
    tooth = ui.step.result
    node = ui.preview_node
    assert tooth and node and node.IsA("vtkMRMLModelNode"), ascii(ui.status.text)
    assert tooth.target_fdi == fdi and tooth.axis_lps @ up > 0 and tooth.neck_lps is not None
    assert tooth.status == "ESTIMATED" and tooth.review_status == "draft_ai" and tooth.requires_doctor_confirmation
    assert "ESTIMATED" in ui.status.text and "draft_ai" in ui.status.text
    assert f"{tooth.volume_mm3:.3f}" in ui.status.text and f"{tooth.enclosed_void_mm3:.3f}" in ui.status.text
    assert node.GetAttribute("ImplantVN.RequiresDoctorConfirmation") == "True"
    assert node.GetDisplayNode().GetVisibility2D()
    assert node.GetAttribute("ImplantVN.ReviewStatus") == "draft_ai"
    for item in ui._previews:
        assert not item.GetSaveWithScene() and item.GetDisplayNode().GetVisibility()
        assert item.GetAttribute("ImplantVN.Status") == "ESTIMATED"
    _, axis, neck = ui._previews
    np.testing.assert_allclose(points_from_markups_node(axis, minimum=2), [tooth.apex_lps, tooth.crown_tip_lps])
    np.testing.assert_allclose(points_from_markups_node(neck, minimum=1), [tooth.neck_lps])
    vertices, faces = mesh_from_model_node(node)
    np.testing.assert_array_equal(vertices, tooth.vertices_lps)
    np.testing.assert_array_equal(faces, tooth.faces)
    qc = mesh_topology_report(vertices, faces)
    assert qc.is_closed_manifold and qc.n_components == 1 and qc.euler_characteristic == 2
    assert self_intersections(vertices, faces, check_patch=True)[0] == tooth.self_intersections == 0
    print(f"[V2-30] {key} R{fdi} ESTIMATED {tooth.volume_mm3:.3f} mm3 "
          f"void={tooth.enclosed_void_mm3:.3f} faces={len(faces)} Euler=2 self_intersections=0", flush=True)


def _interrupt(ui, action):
    import slicer
    from ivn.seg_runner import SegmentationCancelled
    from slicer_e2e_real_chain import _wait_until

    assert ui.run_button.enabled
    ui.run_button.click()
    job = ui.future
    assert job is not None, ascii(ui.status.text)
    _wait_until(lambda: job.running() or job.done(), "tooth worker start", timeout=10)
    assert job.running()
    action()
    assert ui.future is None and ui.preview_node is None and ui.step.result is None
    _wait_until(job.done, "tooth worker stop", timeout=120)
    try:
        job.result()
    except (SegmentationCancelled, CancelledError):
        pass
    else:
        raise AssertionError("Worker did not cancel")
    slicer.app.processEvents()
    assert ui.step.measurements() is None and not ui._previews


def _case(shell, key, _folder, _manager):
    import slicer
    from bench_v2_22_tooth_isolate import _near_gap
    from ivn.frames import lps_to_ras_points
    from slicer_l5_widgets_check import _add_points, _click, _step

    shell.chairside.advanced.setChecked(True)
    session, scene = shell.session, slicer.mrmlScene
    bundle = session.demo_bundle
    jaw = key.split("_")[1]
    graph = session.gate.graph
    before = deepcopy(vars(graph))
    fdi, points, up, _ = _near_gap(bundle.masks[f"{jaw}_teeth"], bundle.volume_affine_lps, jaw,
                                   bundle.fdi_suggestion["suggested_fdi"])
    assert fdi == {"real_lower": 46, "real_upper": 24}[key]
    ui, seeds = _open(shell, fdi, points)
    _check_result(ui, key, fdi, up)
    old = list(ui._previews) + [node.GetDisplayNode() for node in ui._previews]
    ras = lps_to_ras_points(points)

    def move():
        seeds.SetNthControlPointPositionWorld(1, *ras[0])

    move()
    assert ui.preview_node is None and not ui.status.text and ui.step.result is None
    assert not any(scene.IsNodePresent(node) for node in old)
    seeds.SetNthControlPointPositionWorld(1, *ras[1])
    _interrupt(ui, move)
    seeds.SetNthControlPointPositionWorld(1, *ras[1])
    _interrupt(ui, lambda: ui.fdi.setCurrentIndex(1))
    ui.fdi.setCurrentIndex(ui.fdi.findData(fdi))
    _interrupt(ui, ui.cancel_button.click)
    external = scene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "V2-30 test")
    external.SetSaveWithScene(False)
    _add_points(external, points)
    _interrupt(ui, lambda: ui.seeds.setCurrentNode(external))
    assert not ui.undo_button.enabled and not ui.place_button.enabled
    ui.seeds.setCurrentNode(None)
    _click(ui.place_button)
    assert not ui.seeds.currentNode().GetNumberOfDefinedControlPoints() and not ui.run_button.enabled
    _click(ui.cancel_button)
    ui.seeds.setCurrentNode(external)
    _interrupt(ui, lambda: _step(shell, 2))
    assert shell.tooth_seg_panel is None and not scene.IsNodePresent(seeds)
    assert scene.IsNodePresent(external) and external.GetNumberOfControlPoints() == 2
    scene.RemoveNode(external)
    assert session.gate.graph is graph and vars(graph) == before

    ui, seeds = _open(shell, fdi, points)
    if key == "real_lower":
        _interrupt(ui, lambda: _click(shell._quick_buttons["real_upper"]))
        assert session.demo_bundle.case_key == "real_upper"
    else:
        _interrupt(ui, lambda: scene.Clear(0))
        assert session.demo_bundle is None and session.current_step == 1
    assert shell.tooth_seg_panel is None and shell.tooth_seg_box.collapsed
    assert not ui._observers and not scene.IsNodePresent(seeds) and vars(graph) == before
    print(f"[V2-30] {key} PASS Qt/MRML cancel, seed, FDI, selector, step, "
          f"{'case' if key == 'real_lower' else 'scene'}, ReviewGraph unchanged", flush=True)


def _visible_case(shell, key, folder, manager):
    import qt
    import slicer

    # Expose the actual scrollable panel under --no-main-window.
    window = qt.QWidget()
    window.resize(350, 780)
    qt.QVBoxLayout(window).addWidget(shell.root_widget)
    window.show()
    slicer.app.processEvents()
    try:
        _case(shell, key, folder, manager)
    finally:
        slicer.util.getModuleWidget("ImplantVN").layout.addWidget(shell.root_widget)
        window.close()


def main():
    import slicer

    root = Path(slicer.modules.implantvn.path).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "scripts")]
    import ivn
    from slicer_e2e_real_chain import run_cases

    assert Path(ivn.__file__).resolve().parents[1] == root and os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"]
    print(sys.version, ivn.__file__, flush=True)
    run_cases(_visible_case, "V2-30")


if __name__ == "__main__":
    import slicer

    try:
        main()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
