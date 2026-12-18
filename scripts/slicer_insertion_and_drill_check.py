"""V2-33. Local demo bundles only. Run in Slicer (Qt/MRML) or PythonSlicer (geometry)."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import sys
import traceback

import numpy as np

GUI = hasattr(sys.modules.get("slicer"), "mrmlScene")
if GUI:
    import slicer

    ROOT = Path(slicer.modules.implantvn.path).resolve().parents[2]
else:
    ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "slicer" / "ImplantVN")]

import ivn
from ImplantVNLib.logic import guide_export_step as step
from ivn import frames
from ivn.drill_protocol import build_drill_stop_mesh, build_drilling_sequence
from ivn.mesh_ops import mesh_topology_report


def _tilt(direction, deg=5.0, *, lateral=False):
    axis = np.asarray(direction, dtype=float)
    axis = axis / np.linalg.norm(axis)
    ref = np.array([1., 0., 0.]) if abs(axis[0]) < 0.9 else np.array([0., 1., 0.])
    side = np.cross(ref, axis)
    side = side / np.linalg.norm(side)
    perp = np.cross(axis, side) if lateral else side
    perp = perp / np.linalg.norm(perp)
    rad = np.deg2rad(float(deg))
    return np.round(np.cos(rad) * axis + np.sin(rad) * perp, 6)


def _tilt_candidates(direction):
    for deg, lateral, flip in (
        (5.0, False, 1.0),
        (30.0, False, 1.0),
        (15.0, False, 1.0),
        (25.0, False, 1.0),
        (30.0, False, -1.0),
        (15.0, True, 1.0),
        (15.0, True, -1.0),
    ):
        axis = np.asarray(direction, dtype=float)
        axis = axis / np.linalg.norm(axis)
        ref = np.array([1., 0., 0.]) if abs(axis[0]) < 0.9 else np.array([0., 1., 0.])
        side = np.cross(ref, axis)
        side = side / np.linalg.norm(side)
        perp = (np.cross(axis, side) if lateral else side) * flip
        perp = perp / np.linalg.norm(perp)
        rad = np.deg2rad(deg)
        yield deg, np.round(np.cos(rad) * axis + np.sin(rad) * perp, 6)


def _geometry(key):
    from bench_a11_21_guide_speed import prepare
    from ivn.decision.model import ImplantPlan

    data = prepare(key)
    teeth, jaw = data["teeth"], data["jaw"]
    plan = ImplantPlan("standard", 4, 10, data["platform"], data["axis"], "none")

    def measure(vector):
        return step.measure_pose_insertion(
            (data["V"], data["F"]), plan, teeth, jaw, step.GuideOptions(insertion_direction=vector),
            .5, .001)

    auto = measure(None)
    assert auto.status == "ESTIMATED" and auto.requires_doctor_confirmation
    tilted = None
    chosen_deg = None
    for cand_deg, cand_vec in _tilt_candidates(auto.check.direction):
        try:
            probe = measure(tuple(cand_vec))
        except step.GuidePipelineError:
            continue
        if probe.status == "ESTIMATED" and probe.check.fraction != auto.check.fraction:
            tilted = probe
            chosen_deg = cand_deg
            break
    assert tilted is not None and tilted.status == "ESTIMATED" and tilted.requires_doctor_confirmation
    assert auto.check.fraction != tilted.check.fraction
    # Extreme 88 deg lateral tilt stays in the valid jaw half-space and implant cone
    # (cos(88 deg) > 0) so it reaches ROI crop/closure and must fail-closed via IOSCloseError.
    extreme_88 = tuple(_tilt(auto.check.direction, 88.0, lateral=True))
    try:
        measure(extreme_88)
    except step.GuidePipelineError as exc:
        assert isinstance(exc.__cause__, step.ios_close.IOSCloseError), repr(exc.__cause__)
    else:
        raise AssertionError(f"{key}: expected 88 deg tilt to fail closed")
    inputs = step.simulated_drill_inputs(plan, teeth, jaw)
    sequence = build_drilling_sequence(*inputs[:4])
    assert len(sequence.steps) == 3 and sequence.requires_doctor_confirmation
    for index in range(1, 4):
        mesh = build_drill_stop_mesh(sequence, step_index=index, opening_direction_lps=inputs[4])
        assert mesh.euler_characteristic == 2 and not mesh.self_intersections
    print(f"[V2-33] {key} PythonSlicer PASS {auto.check.fraction:.6%} -> {tilted.check.fraction:.6%} "
          f"(tilt={chosen_deg:g}deg, 88deg=FAIL_CLOSED) backend={tilted.check.backend} steps=3 Euler=2", flush=True)


def _run_case(shell, key, _folder, _manager, previous_case):
    import vtk
    from slicer_e2e_real_chain import _drag_pose, _wait_until
    from ImplantVNLib.logic.implant_edit import transform_between
    from ImplantVNLib.logic.mrml_bridge import set_linear_transform_from_lps

    session = shell.session
    if previous_case:
        old_panel, old_collar = previous_case.pop()
        assert old_panel.widget is old_panel.sequence is None and old_collar.GetScene() is None
        print("[V2-33] case switch PASS", flush=True)
    shell._step_buttons[4].click()
    reg = shell.reg_panel
    if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
        reg.wait_auto()
    if reg.last_proposal is None:
        reg._auto_btn.click()
        if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
            reg.wait_auto()
    assert reg.last_proposal.status == "ESTIMATED"
    shell._step_buttons[7].click()
    pose = _drag_pose(shell, reg._model)
    panel = shell.guide_export_panel
    assert panel.insertion_mode.currentIndex == 0 and panel.drill_box.collapsed
    graph = session.gate.graph
    before = deepcopy(vars(graph))

    def measure():
        assert panel.insertion_button.enabled
        panel.insertion_button.click()
        _wait_until(lambda: panel._insertion_job is None, "insertion")
        estimate = panel.last_insertion
        assert estimate and estimate.status == "ESTIMATED", str(panel.insertion_status.text)
        assert estimate.requires_doctor_confirmation and "ESTIMATED" in panel.insertion_status.text
        return estimate.check

    def preview(check, manual=False):
        assert panel.preview_button.enabled, str(panel.insertion_status.text)
        panel.preview_button.click()
        _wait_until(lambda: panel._preview_future is None, "preview")
        result = panel.last_preview
        assert result and result.stl_path.is_file() and panel.preview_node.GetScene(), str(panel.status.text)
        md = result.metadata
        assert md["preview_only"] and md["requires_doctor_confirmation"] and md["status"] == "ESTIMATED"
        np.testing.assert_allclose(md["insertion"]["direction"], check.direction, atol=1e-12, rtol=0)
        np.testing.assert_allclose(md["insertion"]["fraction"], check.fraction, rtol=1e-10)
        crop = md["ios_close"]["crop"]
        if manual:
            assert crop["plane_normal_source"] == "selected_direction"
        np.testing.assert_allclose(crop["up_lps"], -np.asarray(check.direction), atol=1e-12, rtol=0)
        return panel.preview_node

    def blocked():
        assert panel.last_insertion is panel.preview_node is panel.last_preview is None
        assert not panel.export_button.enabled and not panel.preview_button.enabled
        assert "BLOCKED" in panel.insertion_status.text, str(panel.insertion_status.text)

    auto = measure()
    original = preview(auto)
    panel.insertion_mode.setCurrentIndex(2)
    assert original.GetScene() is None
    blocked()
    for spin, value in zip(panel.direction_spins, -np.asarray(auto.direction)):
        spin.setValue(float(value))
    panel.insertion_button.click()
    blocked()
    tilted = None
    expected = None
    for idx_cand, (_cand_deg, cand_vec) in enumerate(_tilt_candidates(auto.direction)):
        for spin, value in zip(panel.direction_spins, cand_vec):
            spin.setValue(float(value))
        if idx_cand == 0:
            # A real QDoubleSpinBox may convert NaN to its numeric upper endpoint.
            dx = panel.direction_spins[0]
            valid = dx.value
            dx.setValue(float("nan"))
            panel.insertion_button.click()
            blocked()
            dx.setValue(valid)
        panel.insertion_button.click()
        _wait_until(lambda: panel._insertion_job is None, "insertion")
        estimate = panel.last_insertion
        if estimate is not None and estimate.status == "ESTIMATED":
            np.testing.assert_allclose(
                estimate.check.direction, cand_vec / np.linalg.norm(cand_vec), atol=1e-12, rtol=0,
            )
            if estimate.check.fraction != auto.fraction:
                tilted = estimate.check
                expected = cand_vec
                break
    assert tilted is not None and expected is not None
    print(f"[V2-33] {key} auto={auto.fraction:.6%} tilted={tilted.fraction:.6%}", flush=True)
    assert auto.fraction != tilted.fraction
    changed = preview(tilted, manual=True)
    panel.insertion_mode.setCurrentIndex(1)
    assert changed.GetScene() is None
    blocked()
    line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "V233Reference")
    line.SetSaveWithScene(False)
    try:
        origin = np.asarray(pose.platform_lps)
        end = origin + 10 * np.asarray(tilted.direction)
        for point in frames.lps_to_ras_points([origin, end]):
            line.AddControlPointWorld(vtk.vtkVector3d(*point))
        panel.direction.setCurrentNode(line)
        reference = measure()
        np.testing.assert_allclose(reference.direction, tilted.direction, atol=1e-10)
        line.SetNthControlPointPositionWorld(1, *frames.lps_to_ras_points([2 * origin - end])[0])
        blocked()
    finally:
        panel.insertion_mode.setCurrentIndex(0)
        slicer.mrmlScene.RemoveNode(line)

    panel.drill_box.collapsed = False
    slicer.app.processEvents()
    drill = panel.drill_panel
    assert drill is not None and drill.table.rowCount == 3, str(drill.status.text) if drill else "no panel"
    assert "ESTIMATED" in drill.status.text and drill.sequence.requires_doctor_confirmation
    np.testing.assert_allclose(drill.sequence.plan.platform_lps, pose.platform_lps)
    np.testing.assert_allclose(drill.sequence.plan.axis_lps, pose.axis_lps)
    previous = None
    for row in range(3):
        drill.table.setCurrentCell(row, 0)
        node = drill.preview_node
        assert node and node.GetScene() and not node.GetSaveWithScene()
        assert previous is None or previous.GetScene() is None
        qc = mesh_topology_report(*step.mesh_from_model_node(node))
        assert qc.is_closed_manifold and qc.n_components == 1 and qc.euler_characteristic == 2
        previous = node
    panel.drill_kit.setCurrentIndex(1)
    assert previous.GetScene() is None and drill.sequence is None and "BLOCKED" in drill.status.text
    panel.drill_kit.setCurrentIndex(0)
    collar = drill.preview_node
    assert collar and collar.GetScene()
    scene = shell.implant_edit_panel.editor.scene
    moved = pose.replaced(platform_lps=np.asarray(pose.platform_lps) + [.5, 0., 0.])
    set_linear_transform_from_lps(scene.transform_node, transform_between(scene.base_pose, moved))
    assert drill.sequence is None and collar.GetScene() is None
    panel.drill_box.collapsed = False
    reopened = panel.drill_panel
    collar = reopened.preview_node
    assert collar and collar.GetScene()
    shell._step_buttons[6].click()
    assert reopened.widget is None and collar.GetScene() is None
    if key == "real_lower":
        shell._step_buttons[7].click()
        panel.drill_box.collapsed = False
        previous_case.append((panel.drill_panel, panel.drill_panel.preview_node))
        assert previous_case[-1][1].GetScene()
    assert session.gate.graph is graph and vars(graph) == before
    print(f"[V2-33] {key} PASS 2 previews, reference, 0/NaN/reverse/kit BLOCKED, steps=3 Euler=2, "
          "pose clear, dispose, ReviewGraph unchanged", flush=True)


def main():
    assert os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] and Path(ivn.__file__).resolve().parents[1] == ROOT
    print(sys.version, ivn.__file__, flush=True)
    if GUI:
        from functools import partial
        from slicer_e2e_real_chain import run_cases

        previous_case = []
        run_cases(partial(_run_case, previous_case=previous_case), "V2-33")
        assert not previous_case
    else:
        for key in ("real_lower", "real_upper"):
            _geometry(key)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if not GUI:
            raise
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        if GUI:
            slicer.util.exit(0)
