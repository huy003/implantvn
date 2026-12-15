"""V2-31. Exercise the real Qt panels and MRML scene on both local sample bundles.

Run under Slicer with --no-main-window --additional-module-paths slicer/ImplantVN
--python-script scripts/slicer_session_roundtrip_check.py --exit-after-startup.
PythonSlicer alone runs the bundle and metadata checks without a GUI.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
import traceback
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "slicer" / "ImplantVN")]

import numpy as np

import ivn
from ivn import frames
from ImplantVNLib.logic import real_sample
from ImplantVNLib.logic.session_state import (
    CADState, SessionState, SessionStateError, load_session, load_session_bundle, save_session,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate


def _pump(seconds=0):
    import slicer

    deadline = time.monotonic() + seconds
    while True:
        slicer.app.processEvents()
        if time.monotonic() >= deadline:
            return
        time.sleep(0.01)


def _add(node, points):
    import vtk

    for point in frames.lps_to_ras_points(points):
        node.AddControlPoint(vtk.vtkVector3d(*point))


def _step(shell, number):
    if not shell._step_buttons[number].checked:
        shell._step_buttons[number].click()
    _pump()
    assert shell.session.current_step == number


def _edit_pose(shell):
    panel, sp = shell.implant_edit_panel, shell.session_panel
    editor = panel.editor
    assert editor is shell.session.plan_edit and not editor.preview_only
    spin = panel.platform_spins[0]
    spin.setValue(spin.value + 1.25)
    retired = editor._debounce.active
    assert editor.pending
    # Flush the first edit and undo it without yielding to the event loop.
    sp.undo()
    assert sp._stack.can_redo
    spin.setValue(spin.value + 0.75)
    retired._fire()  # delivery of the old queued Qt timeout
    assert editor.pending and sp._stack.can_redo
    spin.setValue(spin.value + 0.5)
    target = editor.current_pose
    assert sp.redo() is None  # flushing the new edit branches history
    assert sp.current_cad.implant_pose == target and not sp._stack.can_redo
    assert sp.undo().implant_pose != target and sp.redo().implant_pose == target
    return target


def _edit_canal(shell, pose):
    panel, sp = shell.canal_panel, shell.session_panel
    if shell.session.demo_bundle.pathway == "maxilla":
        try:
            sp.record_edit(replace(sp.current_cad, canal_points_lps=((1., 2., 3.),), canal_radius_mm=1.0))
        except SessionStateError:
            assert "anatomy_canal" not in shell.session.gate.graph.a
            return
        raise AssertionError("Maxilla accepted a mandibular canal")
    _step(shell, 3)
    panel._draw.click()
    assert panel._scene is not None
    points = np.asarray(pose.apex_lps) + np.array([[-3., 1., 1.], [0., 2., 1.], [3., 1., 1.]])
    _add(panel._scene.markups, points)
    panel._end_placement()
    _pump(0.08)
    assert panel.draft is not None
    np.testing.assert_array_equal(sp.current_cad.canal_points_lps, points)


def _edit_registration(shell):
    _step(shell, 4)
    reg, sp = shell.reg_panel, shell.session_panel
    assert reg._preview_pose is not None
    matrix = np.array(reg._preview_pose)
    frames.assert_rigid(matrix)
    vertices = shell.session.demo_bundle.meshes[reg._mesh_index - 1].vertices_lps
    ios = vertices[np.linspace(0, len(vertices) - 1, 6, dtype=int)]
    cbct = ios @ matrix[:3, :3].T + matrix[:3, 3]
    groups = (ios[:3], cbct[:3], ios[3:], cbct[3:])
    for node, points in zip(reg._markup_nodes, groups):
        _add(node, points)
    # Force the synchronous snapshot before the pending QC timer, then
    # reapply the edit. QC must remain unavailable until explicitly rerun.
    assert sp.undo() is not None
    marks = sp.redo()
    for saved, expected in zip(marks.registration_landmarks_lps, groups):
        np.testing.assert_array_equal(saved, expected)
    reg._axes[0].setValue(0.25)
    shifted = np.array(reg._preview_pose)
    frames.assert_rigid(shifted)
    assert not np.array_equal(shifted, matrix)
    assert sp.undo() == marks
    moved = sp.redo()
    np.testing.assert_array_equal(moved.registration_matrix_lps, shifted)
    assert shell.session.registration_qc is None
    return marks, moved


def _edit_window(shell, pose):
    import slicer

    _step(shell, 7)
    panel = shell.guide_window_panel
    fdi = 46 if shell.session.demo_bundle.pathway == "mandible" else 16
    for combo, value in ((panel.implant_combo, fdi), (panel.tooth_combo, fdi - 1)):
        combo.setCurrentIndex(combo.findData(value))
    line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode")
    _add(line, np.asarray(pose.platform_lps) + [[-2., 0., 0.], [2., 0., 0.]])
    panel.reference_line.setCurrentNode(line)
    panel.add_btn.click()
    assert len(panel.step.windows) == 1, str(panel.info_text.toPlainText())
    assert tuple(panel.step.windows) == shell.session_panel.current_cad.guide_windows


def _check_live(shell, cad):
    assert shell.session_panel.current_cad == cad
    if cad.implant_pose is None:
        assert shell.session.real_seed is None and shell.session.plan_edit is None
    else:
        assert shell.session.current_real_pose() == cad.implant_pose
    assert tuple(shell.guide_window_panel.step.windows) == cad.guide_windows
    if cad.canal_points_lps:
        draft = shell.canal_panel.draft
        np.testing.assert_array_equal(draft.path.points, cad.canal_points_lps)
        assert draft.path.radii_mm[0] == cad.canal_radius_mm
    else:
        assert shell.canal_panel.draft is None
    reg = shell.reg_panel
    assert reg._mesh_index == cad.registration_mesh_index + 1
    np.testing.assert_array_equal(reg._preview_pose, cad.registration_matrix_lps)
    for i, group in enumerate(cad.registration_landmarks_lps):
        np.testing.assert_array_equal(reg._points(i), np.array(group).reshape(-1, 3))


def _run_case(shell, key, folder):
    import slicer

    shell._quick_buttons[key].click()
    _pump()
    session, sp = shell.session, shell.session_panel
    assert session.demo_bundle.case_key == key and session.demo_mode
    assert session.demo_bundle.masks and shell.reg_panel._preview_pose is not None
    print(f"[V2-31] {key} loaded", flush=True)
    history = [sp.current_cad]
    _step(shell, 5)
    shell.real_seed_panel.button.click()
    _pump(0.06)
    _step(shell, 7)
    assert sp.current_cad.implant_pose is not None
    history.append(sp.current_cad)
    pose = _edit_pose(shell)
    history.append(sp.current_cad)
    _edit_canal(shell, pose)
    if key == "real_lower":
        history.append(sp.current_cad)
    history.extend(_edit_registration(shell))
    _edit_window(shell, pose)
    history.append(sp.current_cad)
    for direction, expected in (("undo", reversed(history[:-1])), ("redo", history[1:])):
        for target in expected:
            button = sp._buttons[direction]
            assert button.enabled
            button.click()
            _check_live(shell, target)
        assert not sp._buttons[direction].enabled
    graph = session.gate.graph
    before = deepcopy((graph.a, graph.log))
    path = folder / (key + ".ivnsess.json")
    sp.save(path)
    assert (graph.a, graph.log) == before
    slicer.mrmlScene.Clear(0)
    _pump()
    assert session.demo_bundle is None and sp._stack is None
    state = sp.open(path)
    _pump(0.5)
    assert session.demo_bundle.case_key == key and state.cad == history[-1]
    assert session.current_step == state.current_step == 7
    assert not sp._stack.can_undo and not sp._stack.can_redo
    _check_live(shell, state.cad)
    _step(shell, 4)
    _check_live(shell, state.cad)
    reg = shell.reg_panel
    world = slicer.util.arrayFromTransformMatrix(reg._model.GetParentTransformNode())
    frames.assert_rigid(world)
    np.testing.assert_array_equal(frames.ras_to_lps_matrix(world), state.cad.registration_matrix_lps)
    restored = session.gate.graph
    assert (restored.a, restored.log) == before
    assert not any(a.state == "approved" for a in restored.a.values())
    assert session.plan_edit.ledger == [] and not session.plan_edit.pending
    err = float(np.linalg.norm(np.subtract(session.plan_edit.current_pose.apex_lps, pose.apex_lps)))
    assert err == 0.0
    print(f"[V2-31] {key} PASS undo/redo x{len(history)-1}, apex={err:.3f} mm, "
          f"canal={len(state.cad.canal_points_lps)}, landmarks=4 groups, window=1, graph+log exact", flush=True)
    slicer.mrmlScene.Clear(0)
    _pump()


def _check_clinic(folder, shell):
    """Synthetic local import only. No patient data and no use of a sample as clinic data."""
    from ivn import mesh_io
    from ivn.geom import phantom
    from ImplantVNLib.logic.clinic_case_import import import_clinic_case

    os.environ["IVN_CLINIC_CASE_DIR"] = str(folder / "local-source")
    source = folder / "synthetic-secret"
    phantom.write_phantom(source, spacing=(1.5, 2., 2.5), noise_sd=0.0)
    ios = folder / "synthetic-secret.ply"
    mesh_io.write_mesh(ios, np.array([[0., 0., 0.], [32., 0., 0.], [0., 24., 0.], [0., 0., 12.]]),
                       np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]))
    bundle = import_clinic_case(source, ios, "lower", 46)
    path = folder / "local.ivnsess.json"
    if shell is not None:
        # Install via the adapter without starting inference on the phantom.
        shell.session.load_real_bundle(bundle, shell._scene_loader(bundle))
        shell.session_adapter.bind_case()
        shell.refresh()
        assert not shell.session_panel._clinic_save.isHidden()
        shell.session_panel.save(path)
        import slicer
        slicer.mrmlScene.Clear(0)
    else:
        save_session(path, SessionState(bundle.case_id, bundle.data_kind, bundle.case_key, WorkflowGate(), CADState()))
    text = path.read_text(encoding="utf-8")
    assert bundle.case_key in text and all(s not in text for s in ("synthetic-secret", "local-source", str(folder)))
    new_root = folder / "relocated"
    bundle.out_dir.parent.rename(new_root)
    os.environ["IVN_CLINIC_CASE_DIR"] = str(new_root)
    if shell is not None:
        shell.session_panel.open(path)
        assert shell.session.is_clinic_case() and not shell.session.step_available(2)
    else:
        assert load_session_bundle(path, load_session(path)).case_key == bundle.case_key
    print("[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths", flush=True)


def main(slicer):
    assert Path(ivn.__file__).resolve().parent == ROOT / "ivn"
    print(f"[V2-31] ivn={ivn.__file__}", flush=True)
    shell = None
    if slicer is not None:
        print(f"[V2-31] Slicer {slicer.app.applicationVersion}", flush=True)
        os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
        rep = slicer.modules.implantvn.createNewWidgetRepresentation()
        shell = rep.self().shell_view
        shell.chairside.advanced.setChecked(True)
        shell.set_workflow_mode("demo")
    with tempfile.TemporaryDirectory(prefix="ivn-roundtrip-") as temp:
        folder = Path(temp)
        for key in ("real_lower", "real_upper"):
            # Private copy so no session or test output touches the sample store.
            root = shutil.copytree(real_sample.real_bundle_dir(key), folder / key)
            if shell is not None:
                shell.session_bundle_dir_provider = lambda _b: root
                _run_case(shell, key, folder)
            else:
                bundle = real_sample.load_real_bundle(root)
                path = folder / (key + ".ivnsess.json")
                save_session(path, SessionState(bundle.case_id, bundle.data_kind, key,
                                                WorkflowGate(bundle.pathway), CADState()))
                assert load_session_bundle(path, load_session(path)).masks
                print(f"[V2-31] PythonSlicer {key} bundle + segmentation PASS", flush=True)
                del bundle
        _check_clinic(folder, shell)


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
