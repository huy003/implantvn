"""Slicer 5.8.1, UTF-8, headless Qt check on authorized segmented demo bundles.

Use the same launch arguments and IMPLANTVN_DEMO_BUNDLE_DIR as slicer_e2e_real_chain.py.
No approval actions. The prep fixture tests the widgets separately from the IOS:
a clinician must supply the actual prep, ordered margin points and axis.
"""
import json
import sys
import traceback
from pathlib import Path

import numpy as np


def _log(key, feature, result):
    print(f"[A11-24] {key} {feature}: {result}", flush=True)


def _click(button):
    import slicer

    assert button.enabled, ascii(str(button.text))
    button.click()
    slicer.app.processEvents()


def _step(shell, number):
    _click(shell._step_buttons[number])
    assert shell.session.current_step == number, ascii(str(shell._status_label.text))


def _register(shell, key):
    import slicer
    import vtk
    from ImplantVNLib.logic.mrml_bridge import transform_ras_to_lps

    _step(shell, 4)
    reg = shell.reg_panel
    if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
        reg.wait_auto()
    before = reg.last_proposal  # opening a demo can already have triggered registration
    _click(reg._auto_btn)
    if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
        reg.wait_auto()
    prop = reg.last_proposal
    assert prop is not None and prop is not before, ascii(str(reg._status.text))
    assert prop.status == "ESTIMATED" and prop.review_status == "draft_ai", ascii(str(reg._status.text))
    model = reg._model
    assert model is not None and model.GetScene() is slicer.mrmlScene
    tf = model.GetParentTransformNode()
    matrix = vtk.vtkMatrix4x4()
    assert tf is not None and tf.GetMatrixTransformToWorld(matrix)
    observed = transform_ras_to_lps(slicer.util.arrayFromVTKMatrix(matrix))
    np.testing.assert_allclose(observed, prop.transform_ios_to_cbct, atol=1e-6)
    _log(key, "M4-01", "PASS IOS transform ESTIMATED, no independent TRE")
    return model


def _slices(manager, pose, depth):
    import slicer
    from ivn.frames import assert_rigid, lps_to_ras_points

    platform, axis = lps_to_ras_points([pose.platform_lps, pose.axis_lps])
    matrices = {}
    for name in ("Red", "Yellow", "Green"):
        node = manager.sliceWidget(name).mrmlSliceNode()
        mat = slicer.util.arrayFromVTKMatrix(node.GetSliceToRAS()).copy()
        assert_rigid(mat, name=name)
        center = platform + depth * axis if name == "Red" else platform
        np.testing.assert_allclose(mat[:3, 3], center, atol=1e-5, err_msg=name)
        np.testing.assert_allclose(mat[:3, 2] if name == "Red" else -mat[:3, 1], axis, atol=1e-5)
        matrices[name] = mat
    return matrices


def _add_points(node, points):
    import vtk
    from ivn.frames import lps_to_ras_points

    for point in lps_to_ras_points(points):
        assert node.AddControlPointWorld(vtk.vtkVector3d(*point)) >= 0


def _measure(shell, key, manager, pose):
    import qt
    import slicer
    from ImplantVNLib.logic.implant_edit import transform_between
    from ImplantVNLib.logic.mrml_bridge import set_linear_transform_from_lps
    from ImplantVNLib.logic.reslice_measure_step import RAW_INTENSITY_LABEL
    from ImplantVNLib.ui.reslice_measure_panel import _RULERS
    from ivn.bone_quality import GRAY_VALUE_LABEL

    _step(shell, 5)
    panel = shell.reslice_measure_panel
    assert panel.step.pose().same_as(pose)
    _click(panel.follow)
    assert panel.follow.checked and shell.session.last_reslice is not None, ascii(str(panel.mpr_status.text))
    start = _slices(manager, pose, 0)
    panel.angle.setValue(30.0)
    panel.depth.setValue(4.0)
    tilted = _slices(manager, pose, 4)
    for name in start:
        cosine = start[name][:3, 0] @ tilted[name][:3, 0]
        np.testing.assert_allclose(cosine, np.cos(np.pi / 6), atol=1e-6)
        sine = np.cross(start[name][:3, 0], tilted[name][:3, 0]) @ start["Red"][:3, 2]
        np.testing.assert_allclose(sine, np.sin(np.pi / 6), atol=1e-6)

    origin = np.asarray(pose.platform_lps)
    buttons = {b.text: b for b in panel.widget.findChildren(qt.QPushButton)}
    for kind, offsets, expected in (
        ("distance", [(0, 0, 0), (3, 4, 0)], "5.000 mm"),
        ("angle", [(0, 0, 0), (3, 0, 0), (0, 0, 0), (0, 4, 0)], "90.00 \u00b0"),
    ):
        _click(buttons[_RULERS[kind][2]])
        node = panel._rulers[kind]
        logic = slicer.app.applicationLogic()
        assert logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID()
        # A cursor over a slice can leave a transient preview point. End mouse
        # placement before supplying deterministic world points via MRML.
        logic.GetInteractionNode().SwitchToViewTransformMode()
        assert node.GetNumberOfDefinedControlPoints() == 0
        node.RemoveAllControlPoints()
        _add_points(node, origin + offsets)
        label = f"Kho\u1ea3ng c\u00e1ch th\u1eb3ng gi\u1eefa hai \u0111i\u1ec3m \u0111\u00e3 ch\u1ecdn \u00b7 {expected}" if kind == "distance" else expected
        assert panel._ruler_labels[kind].text == label, ascii(str(panel._ruler_labels[kind].text))
        _log(key, f"M2-04 {kind}", "PASS " + expected.replace("\u00b0", "deg"))

    _click(buttons["L\u1ea5y m\u1eabu GV d\u1ecdc tr\u1ee5c v\u00e0 quanh ch\u00f3p implant"])
    rows = panel.profile.toPlainText().splitlines()
    assert len(rows) == 14 and rows[:2] == [GRAY_VALUE_LABEL, RAW_INTENSITY_LABEL]
    radius = 0.6 * pose.diameter_mm / 2
    assert rows[2] == f"\u0110\u1ed9 s\u00e2u (mm) | Tr\u1ee5c (GV) | TB 4 \u0111i\u1ec3m v\u00f2ng r = {radius:.2f} mm (GV)"
    assert rows[-1].endswith("  (ch\u00f3p)")
    rows[-1] = rows[-1].removesuffix("  (ch\u00f3p)")
    for row, depth in zip(rows[3:], np.linspace(0, pose.length_mm, 11)):
        position, center, ring = row.split(" | ")
        assert position == f"{depth:.2f}" and np.isfinite([float(center), float(ring)]).all()
    _log(key, "M2-04 profile", "PASS 11 depths, axis and ring GV, UNCALIBRATED")

    _step(shell, 7)
    editor = shell.implant_edit_panel.editor
    assert editor.preview_only and editor.current_pose.same_as(pose)
    # A non-zero depth distinguishes implant MPR from a simple JumpSliceByOffsetting.
    moved = pose.replaced(platform_lps=origin + [0.5, 0, 0], axis_lps=np.asarray(pose.axis_lps) + [0.1, 0, 0])
    for target in (moved, pose):
        scene = editor.scene
        set_linear_transform_from_lps(scene.transform_node, transform_between(scene.base_pose, target))
        assert editor.current_pose.same_as(target)
        _slices(manager, target, 4)  # live, before refresh or any other click
        assert not panel.profile.toPlainText()  # no stale readings after the move
    _step(shell, 5)
    _slices(manager, pose, 4)
    _click(panel.follow)
    assert not panel.follow.checked and shell.session.last_reslice is None
    _log(key, "M2-02", "PASS Red/Yellow/Green live, angle=+30 deg, depth=4 mm, follow off")


def _margin(shell, key, model):
    import slicer
    from ImplantVNLib.logic.guide_export_step import mesh_from_model_node
    from ImplantVNLib.logic.prosthetic_step import publish_mesh
    from tests.margin_line_meshes import revolve

    pro = shell.prosthetic_panel
    prep, points, axis, _, _ = pro.combos.values()
    pro.cement_spin.setValue(0.2)  # fixture input only
    # Read a world-space copy. Never harden or modify the registered IOS.
    ios = publish_mesh(*mesh_from_model_node(model), name="IOS probe", color_rgb=(0.7, 0.7, 0.7))
    prep.setCurrentNode(ios)
    _click(pro.margin_btn)
    state = pro.presenter.state
    assert state.prep_vertices_lps is not None and state.margin is None
    assert "markups" in str(pro.status_label.text)
    _click(pro.bottom_btn)
    assert state.crown_bottom is None and "margin" in str(pro.status_label.text)
    _log(key, "M7-02/M7-03 IOS", "PASS missing markups and margin blocked; manual prep, rim and axis required")
    slicer.mrmlScene.RemoveNode(ios)

    # Separate K21/K23 positive control: a regular 72-gon at radius 0.8 mm.
    profile = [(0.8 - 0.15 * abs(z - 2), z) for z in np.linspace(0, 4, 65)]
    v, f = revolve(np.array([(0, 0), *profile, (0, 4)]), 72)
    stump = publish_mesh(v, f, name="SYNTHETIC prep", color_rgb=(0.7, 0.7, 0.7))
    ring = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "SYNTHETIC rim")
    line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "SYNTHETIC axis")
    _add_points(ring, v[1 + 32 * 72:1 + 33 * 72:9])
    _add_points(line, [(0, 0, 2), (0, 0, 3)])
    for combo, node in ((prep, stump), (points, ring), (axis, line)):
        combo.setCurrentNode(node)
    _click(pro.margin_btn)
    assert state.margin is not None and state.margin.closed, ascii(str(pro.status_label.text))
    np.testing.assert_allclose(state.margin.length_mm, 144 * 0.8 * np.sin(np.pi / 72), atol=1e-5)
    assert len(pro._nodes) == 1
    _log(key, "M7-02", f"PASS synthetic prep only, perimeter={state.margin.length_mm:.6f} mm")
    _click(pro.bottom_btn)
    assert state.crown_bottom is not None and len(state.crown_bottom.faces), ascii(str(pro.status_label.text))
    assert len(pro._nodes) == 2 and all(n.GetScene() is slicer.mrmlScene for n in pro._nodes)
    _log(key, "M7-03", "PASS synthetic prep only, draft bottom")
    for combo in (prep, points, axis):
        combo.setCurrentNode(None)
    for node in (stump, ring, line, *pro._nodes):
        slicer.mrmlScene.RemoveNode(node)


def _export(shell, key, case_dir, pose):
    from ivn.guide_window import load_guide_preset
    from ivn.mesh_io import STL_RESEARCH_LABEL

    guide = shell.guide_export_panel
    assert guide._auto_mode() and not guide.fields["spacing"][0].text
    guide.output_dir_provider = lambda: str(case_dir)
    # Negative control at default export spacing. A non-numeric input must not publish anything.
    field = guide.fields["undercut"][0]
    assert not field.text
    field.setText("invalid")
    _click(guide.export_button)
    assert guide.step.last_result is None and not list(case_dir.glob("guide-research-*"))
    assert guide.fields["undercut"][1] in str(guide.status.text)
    field.clear()
    _click(guide.export_button)
    result = guide.step.last_result
    assert result is not None and result is guide.last_result, ascii(str(guide.status.text))
    assert result.stl_path.parent.parent == case_dir and result.metadata_path.parent == result.stl_path.parent
    md = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    params = md["guide_parameters"]
    assert params["spacing_mm"] == 0.23 and params["offset_mm"] == load_guide_preset().value("guide.offset_mm")
    assert md["status"] == "ESTIMATED" and md["review_status"] == "draft"
    assert md["requires_doctor_confirmation"] and md["approval_implied"] is False and not md.get("preview_only")
    assert md["insertion"]["passed"] and params["n_sleeves"] == 1
    np.testing.assert_allclose(md["sleeves"][0]["platform_lps"], pose.platform_lps)
    checks = result.guide.body.checks
    assert checks["closed_manifold"] and checks["n_components"] == 1
    assert md["min_thickness_mm"] >= params["thickness_mm"] - checks["thickness_tolerance_mm"]
    with result.stl_path.open("rb") as stream:
        header = stream.read(80)
    assert header.startswith(STL_RESEARCH_LABEL.encode("ascii")) and b"ESTIMATED" in header and b"PREVIEW" not in header
    assert md["triangles_written"] > 0 and result.stl_path.stat().st_size == 84 + 50 * md["triangles_written"]
    _log(key, "M6-03 export", "PASS 0.23 mm body+sleeve, RESEARCH ONLY, invalid input blocked")


def _run_case(shell, key, case_dir, manager):
    from slicer_e2e_real_chain import _drag_pose, check_preview, check_tibase

    assert shell.session.demo_mode
    model = _register(shell, key)
    _step(shell, 7)
    pose = _drag_pose(shell, model)
    _measure(shell, key, manager, pose)
    _step(shell, 6)
    _margin(shell, key, model)
    pro = shell.prosthetic_panel
    # A chimney extending to the crown top can already contain the screw channel.
    # Exercise the separate subtraction with the Ti-base-top option (A11-06).
    pro.reach_combo.setCurrentIndex(pro.reach_combo.findData("tibase_top"))
    assert pro.reach_combo.currentData == "tibase_top" and pro.channel_check.isChecked()
    check_tibase(pro, pose)
    crown = pro.presenter.state.crown_tibase
    assert crown.removed_by_channel_mm3 > 0 and crown.requires_doctor_confirmation, crown.warnings
    _log(key, "M7-04", f"PASS draft crown, tibase_top, removed={crown.removed_by_channel_mm3:.3f} mm3")
    _step(shell, 7)
    guide = shell.guide_export_panel
    stl = check_preview(guide, key, pose, case_dir, manager)
    with stl.open("rb") as stream:
        assert b"DRAFT PREVIEW 0.38 mm - DO NOT PRINT" in stream.read(80)
    assert guide.last_preview.metadata["preview_only"] is True
    _log(key, "M6-03 preview", "PASS draft 0.38 mm")
    _export(shell, key, case_dir, pose)
    assert not shell.session.gate.can_export_report()
    assert all(shell.session.gate.step_status(n).state != "approved" for n in range(1, 10))


if __name__ == "__main__":
    import slicer

    try:
        repo = Path(slicer.modules.implantvn.path).resolve().parents[2]
        sys.path[:0] = [str(repo / "scripts"), str(repo)]
        from slicer_e2e_real_chain import run_cases

        run_cases(_run_case, "A11-24")
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
