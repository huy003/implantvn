"""V2-32 · local Slicer 5.8 Qt/MRML exercise. No images or case data are exported."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys
import traceback

import numpy as np


def _points(bundle, key):
    """Simulated manual controls on the axial slice through the sample tooth mask."""
    mask = bundle.masks[key.split("_")[1] + "_teeth"]
    k, j, i = np.nonzero(mask)
    left, right = np.percentile(i, [5, 95])
    front, back = np.percentile(j, [10, 85])
    t = np.linspace(-1, 1, 7)
    ijk = np.column_stack(((left + right + t * (right - left)) / 2,
                           front + (back - front) * t**2, np.full_like(t, np.median(k))))
    affine = bundle.volume_affine_lps
    return ijk @ affine[:3, :3].T + affine[:3, 3]


def _open(shell, points):
    import slicer
    from slicer_l5_widgets_check import _add_points, _click, _step

    shell.chairside.advanced.setChecked(True)
    if shell.session.current_step != 2:
        _step(shell, 2)
    box = shell.pano_box
    assert box.enabled and box.collapsed and shell.pano_panel is None
    box.collapsed = False
    slicer.app.processEvents()
    panel = shell.pano_panel
    assert panel.active() and not panel.build_button.enabled and panel.curves.currentNode() is None
    shell.chairside.scroll.ensureWidgetVisible(panel.place_button)
    assert panel.place_button.visible and panel.build_button.visible
    _click(panel.place_button)
    node = panel.curves.currentNode()
    assert node.IsA("vtkMRMLMarkupsCurveNode")
    assert not node.GetSaveWithScene() and not node.GetDisplayNode().GetSaveWithScene()
    assert node.GetAttribute("ImplantVN.Status") == "ESTIMATED"
    assert node.GetAttribute("ImplantVN.ReviewStatus") == "draft_ai"
    assert node.GetAttribute("ImplantVN.RequiresDoctorConfirmation") == "True"
    logic = slicer.app.applicationLogic()
    assert logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID()
    interaction = logic.GetInteractionNode()
    assert interaction.GetCurrentInteractionMode() == interaction.Place
    _add_points(node, points)
    _click(panel.build_button)
    assert interaction.GetCurrentInteractionMode() != interaction.Place
    if panel.cpr_image is None:
        # A full 16 mm slab can extend anterior to the scanned FOV. Exercise
        # explicit user narrowing and verify that no clipped preview was kept.
        assert "FOV" in panel.status.text and panel.presenter.state.panoramic is None, ascii(panel.status.text)
        assert not panel.slider.enabled
        panel.slab.setValue(6)
        _click(panel.build_button)
    assert panel.cpr_image is not None and panel.slider.enabled, ascii(panel.status.text)
    assert not panel.pano_preview.pixmap.isNull() and not panel.cpr_preview.pixmap.isNull()
    return panel, node


def _hashes(panel):
    state = panel.presenter.state
    assert state.review_status == "draft_ai" and not state.can_proceed and not state.step_confirmed
    assert state.selected_target_fdi is state.confirmed_target_fdi is state.suggested_target_fdi is None
    assert state.pano_metadata["requires_doctor_confirmation"] is True
    assert state.pano_metadata["label"] == "ESTIMATED"
    for text in ("ESTIMATED", "draft_ai", "requires_doctor_confirmation=True"):
        assert text in panel.warning.text
    return tuple(hashlib.sha256(im).digest() for im in (state.pano_image, panel.cpr_image))


def _interrupt(shell, panel, node, action):
    import slicer

    owned = panel._owned_curve
    display = owned.GetDisplayNode()
    pos = [0.0] * 3
    node.GetNthControlPointPositionWorld(3, pos)
    pos[1] += 1.0
    node.SetNthControlPointPositionWorld(3, *pos)
    assert panel.timer.isActive() and panel.cpr_image is None and panel.presenter.state.pano_image is None
    action()
    slicer.app.processEvents()
    assert shell.pano_panel is None and shell.pano_box.collapsed
    assert panel._disposed and not panel._observers and not panel._curve_observers
    assert panel.step_widget._display_node is None and panel.step_widget.widget is None
    assert not slicer.mrmlScene.IsNodePresent(owned) and not slicer.mrmlScene.IsNodePresent(display)
    assert panel.presenter.state.panoramic is None
    panel.dispose()  # idempotent after deferred Qt deletion


def _case(shell, key):
    import slicer
    from ivn.frames import lps_to_ras_points
    from slicer_e2e_real_chain import _wait_until
    from slicer_l5_widgets_check import _add_points, _click, _step

    scene, session = slicer.mrmlScene, shell.session
    graph = session.gate.graph
    before = deepcopy(vars(graph))
    fdi = session.site_fdi, session.real_fdi_confirmed
    points = _points(session.demo_bundle, key)
    panel, node = _open(shell, points)
    old = _hashes(panel)
    volume = session.demo_scene.volume_node
    voxels = hashlib.sha256(slicer.util.arrayFromVolume(volume)).digest()
    widget = panel.step_widget
    display = volume.GetDisplayNode()
    assert widget._display_node is display and widget._confirm_btn is None
    widget._level.setValue(300)
    widget._window.setValue(1800)
    _click(widget._window_button)
    assert display.GetWindow() == 1800 and display.GetLevel() == 300 and _hashes(panel) == old
    centre = panel.slider.value
    panel.slider.setValue(0)
    assert _hashes(panel)[1] != old[1]
    panel.slider.setValue(centre)
    assert _hashes(panel) == old
    ras = lps_to_ras_points(points)
    for dy in (0.5, 1.0, 2.0):
        x, y, z = ras[3]
        node.SetNthControlPointPositionWorld(3, x, y + dy, z)
        assert panel.timer.isActive() and panel.cpr_image is None
    _wait_until(lambda: not panel.timer.isActive(), "debounce CPR", timeout=5)
    assert panel.cpr_image is not None, ascii(panel.status.text)
    assert all(a != b for a, b in zip(old, _hashes(panel)))
    assert hashlib.sha256(slicer.util.arrayFromVolume(volume)).digest() == voxels
    assert (session.site_fdi, session.real_fdi_confirmed) == fdi
    print(f"[V2-32] {key} PASS slab={panel.slab.value} mm, display, slider, "
          "edited point changed both hashes, CBCT unchanged", flush=True)

    # An explicit external selection is borrowed, never rewritten or removed.
    external = scene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", "V2-32 test")
    external.CreateDefaultDisplayNodes()
    _add_points(external, points)
    panel.curves.setCurrentNode(external)
    assert panel.cpr_image is None and not panel.undo_button.enabled
    _click(panel.build_button)
    assert _hashes(panel) == old
    node.SetNthControlPointPositionWorld(3, *ras[3])
    assert not panel.timer.isActive() and _hashes(panel) == old
    _interrupt(shell, panel, node=external, action=lambda: _step(shell, 1))
    assert scene.IsNodePresent(external) and external.GetSaveWithScene()
    assert not scene.IsNodePresent(node)
    scene.RemoveNode(external)
    panel, node = _open(shell, points)
    _interrupt(shell, panel, node, shell.chairside.advanced.click)
    assert session.gate.graph is graph and vars(graph) == before

    panel, node = _open(shell, points)
    if key == "real_lower":
        _interrupt(shell, panel, node, lambda: _click(shell._quick_buttons["real_upper"]))
        assert session.demo_bundle.case_key == "real_upper"
    else:
        _interrupt(shell, panel, node, lambda: scene.Clear(0))
        assert session.demo_bundle is None and session.current_step == 1
    assert vars(graph) == before
    print(f"[V2-32] {key} PASS external curve, step, advanced, "
          f"{'case switch' if key == 'real_lower' else 'Clear(0)'}, ReviewGraph unchanged", flush=True)


def _visible_case(shell, key, _folder, _manager):
    import qt
    import slicer

    window = qt.QWidget()
    window.resize(350, 780)
    qt.QVBoxLayout(window).addWidget(shell.root_widget)
    window.show()
    slicer.app.processEvents()
    try:
        _case(shell, key)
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
    run_cases(_visible_case, "V2-32")


if __name__ == "__main__":
    import slicer

    try:
        main()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
