"""Exercise step 4 on both local bundles, printing aggregate measurements only.

Pairs are picked automatically from the IOS and segmented CBCT surface using
the initial estimated pose for correspondence. They are technical test points,
without independent clinical annotations.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "slicer" / "ImplantVN"), str(ROOT / "scripts")]

import ivn
from ivn import frames, reg
from ImplantVNLib.logic import reg_step as step


def _pairs(bundle, index, preset, initial):
    # Pick widely separated actual IOS vertices paired to distinct tooth surface
    # samples. The CBCT targets are not exact projections of the IOS points.
    vertices = bundle.meshes[index].vertices_lps
    target, _, _ = step.teeth_target_from_bundle(bundle, preset)
    distances, ids = cKDTree(target).query(frames.apply(initial, vertices))
    candidates = np.flatnonzero(distances <= preset.surface_match_radius_mm)
    volume = step.volume_from_bundle(bundle)
    take = candidates[::max(1, len(candidates) // preset.auto["config"]["coarse_ios_points"])]

    def support_at(points):
        return reg.landmark_enamel_support(volume, points, target_teeth=volume.target_teeth,
                                           opposing_teeth=volume.opposing_teeth)

    def spread(points, selected, count):
        while len(selected) < count:
            gap = cKDTree(points[selected]).query(points)[0]
            assert gap.max() > 0
            selected.append(int(np.argmax(gap)))

    support = support_at(target[ids[take]])
    take = take[[s.supported is True for s in support]]
    # The enamel estimate depends on the actual FIT cohort. Reject unsupported
    # picks with the same probe as registration, before choosing either holdout.
    while len(take) >= 6:
        points = target[ids[take]]
        selected = [int(np.argmin(distances[take]))]
        spread(points, selected, 4)
        checked = support_at(points[selected])
        rejected = [i for i, evidence in zip(selected, checked) if not evidence.supported]
        if not rejected:
            break
        take = np.delete(take, rejected)
    else:
        raise AssertionError("Insufficient independent enamel-supported candidates")
    spread(points, selected, 6)
    ios, cbct = vertices[take[selected]], points[selected]
    step.fit_landmark_pairs(ios[:4], cbct[:4], preset.registration)
    return ios[:4], cbct[:4], ios[4:], cbct[4:]


def _verify(qc, groups):
    fit, fixed, held, expected = groups
    pose = qc.registration.transform_ios_to_cbct
    frames.assert_rigid(pose)
    residuals = np.linalg.norm(frames.apply(pose, held) - expected, axis=1)
    rms = np.linalg.norm(residuals) / np.sqrt(len(held))
    np.testing.assert_allclose([qc.heldout_tre_mm, qc.rms_mm], rms, atol=1e-10, rtol=0)
    assert qc.requires_doctor_confirmation and len(qc.registration.enamel_support) == 4
    assert all(s.supported for s in qc.registration.enamel_support)
    assert qc.fit_rms_mm is not None and qc.surface.rms_mm is not None
    assert qc.registration.gate.metrics["landmark_rms_pairs"] == 4
    np.testing.assert_allclose(qc.fit_rms_mm, np.linalg.norm(frames.apply(pose, fit) - fixed) / 2, atol=1e-10)
    print(f"FIT {len(fit)}/{len(fixed)}, HELD-OUT {len(held)}/{len(expected)}, "
          f"TRE (RMS) {rms:.6f} mm, FIT RMS {qc.fit_rms_mm:.6f} mm, "
          f"surface RMS {qc.surface.rms_mm:.6f} mm, gates {qc.failed_checks}", flush=True)


def _offline():
    from ImplantVNLib.logic.real_sample import get_real_bundle

    preset = step.load_registration_preset()
    for key in ("real_lower", "real_upper"):
        bundle = get_real_bundle(key)
        index = step.auto_mesh_index(bundle)
        assert index >= 0
        mesh = bundle.meshes[index]
        ios = mesh.vertices_lps, mesh.faces
        proposal = step.propose_auto_registration(bundle, index, preset)
        assert proposal.status == "ESTIMATED"
        groups = _pairs(bundle, index, preset, proposal.transform_ios_to_cbct)
        print(f"[V2-36] {key} PythonSlicer, fitting", flush=True)
        target = step.cbct_surface_from_volume(step.volume_from_bundle(bundle), ios, *groups[:2])
        qc = step.evaluate_registration(ios, target, *groups[:2], mode="landmark", preset=preset,
                                        eval_ios=groups[2], eval_cbct=groups[3])
        _verify(qc, groups)
        del bundle, target, qc, mesh, ios


def _place(panel, groups):
    import slicer
    import vtk
    from slicer_l5_widgets_check import _click

    logic = slicer.app.applicationLogic()
    for index, points in enumerate(groups):
        node = panel._markup_nodes[index]
        for point in frames.lps_to_ras_points(points):
            _click(panel._place_buttons[index])
            assert logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID(), panel._status.text
            logic.GetInteractionNode().SwitchToViewTransformMode()
            # Simulate the pick in local RAS, after entering placement on the actual widget.
            assert node.AddControlPoint(vtk.vtkVector3d(*point)) >= 0
        np.testing.assert_array_equal(panel._points(index), points)


def _bite(panel):
    from slicer_l5_widgets_check import _click

    graph = panel.session.gate.graph
    saved = deepcopy(vars(graph))
    qc = panel.session.registration_qc
    before = panel._preview_pose.copy()
    assert panel._bite_group.collapsed
    _click(panel._bite_group)
    assert not panel._bite_group.collapsed
    other = next(i + 1 for i in range(len(panel._bundle.meshes)) if i + 1 != panel._mesh_index)
    for mode, reference, scan in ((0, 0, 0), (0, other, 0), (0, other, other), (1, other, 0)):
        panel._bite_mode.setCurrentIndex(mode)
        panel._reference_mesh.setCurrentIndex(reference)
        panel._bite_mesh.setCurrentIndex(scan)
        _click(panel._bite_btn)
        assert panel.last_bite_qc.status == "BLOCKED" and panel.last_bite_qc.requires_doctor_confirmation
        assert "BLOCKED · thiếu bite/SHOT" in panel._bite_status.text, panel._bite_status.text
        assert panel.session.registration_qc is qc
        np.testing.assert_array_equal(before, panel._preview_pose)
        assert graph is panel.session.gate.graph and vars(graph) == saved


def _replay(panel, retired):
    # Call the exact timeout entry point with the old token, even if the Qt object
    # has already been deleted. An obsolete timeout cannot consume a newer one.
    assert retired is not None
    graph = panel.session.gate.graph
    saved = deepcopy(vars(graph))
    pose = panel._preview_pose
    qc = panel.session.registration_qc
    text = panel._status.text
    pending = panel._timer._pending
    assert retired is not pending
    panel._timer._fire(retired)
    assert panel._timer._pending is pending and panel._preview_pose is pose
    assert panel.session.registration_qc is qc and panel._status.text == text
    assert graph is panel.session.gate.graph and vars(graph) == saved


def _stale(shell, key):
    from ImplantVNLib.logic.real_sample import real_bundle_dir
    from slicer_l5_widgets_check import _step

    panel, sp = shell.reg_panel, shell.session_panel

    def edit():
        axis = panel._axes[0]
        axis.setValue(axis.value + .25)
        assert panel._timer.isActive()
        return panel._timer._pending

    original = panel._preview_pose.copy()
    retired = edit()
    assert sp.undo() is not None and not panel._timer.isActive()
    np.testing.assert_array_equal(panel._preview_pose, original)
    _replay(panel, retired)
    with tempfile.TemporaryDirectory(prefix="ivn-v236-") as tmp:
        root = shutil.copytree(real_bundle_dir(key), Path(tmp) / key)
        path = Path(tmp) / f"{key}.ivnsess.json"
        previous = shell.session_bundle_dir_provider
        try:
            shell.session_bundle_dir_provider = lambda _bundle: root
            sp.save(path)
            old = edit()
            _replay(panel, retired)
            sp.open(path)
            assert not panel._timer.isActive() and shell.session.registration_qc is None
            np.testing.assert_array_equal(panel._preview_pose, original)
            _replay(panel, old)
        finally:
            shell.session_bundle_dir_provider = previous
    _step(shell, 4)
    retired = edit()
    _replay(panel, old)
    _step(shell, 5)
    assert not panel._timer.isActive()
    _replay(panel, retired)
    _step(shell, 4)
    _replay(panel, retired)
    return edit()


def _ui():
    import slicer
    from slicer_e2e_real_chain import run_cases
    from slicer_l5_widgets_check import _click, _step
    from slicer_reg_drag_check import _read_pose

    previous = None

    def check(shell, key, _directory, _manager):
        nonlocal previous
        _step(shell, 4)
        panel = shell.reg_panel
        if getattr(panel, "auto_busy", False) and hasattr(panel, "wait_auto"):
            panel.wait_auto()
        if previous is not None:
            _replay(panel, previous)
        assert panel.last_proposal.status == "ESTIMATED", panel._status.text
        groups = _pairs(panel._bundle, panel._mesh_index - 1, panel._preset, panel._preview_pose)
        # A mode change clears the initial proposal before any fitting landmarks are placed.
        panel._mode.setCurrentIndex(step.MODES.index("triplet"))
        panel._mode.setCurrentIndex(step.MODES.index("landmark"))
        assert panel._base_pose is None
        _place(panel, groups)
        print(f"[V2-36] {key} fitting via Qt", flush=True)
        _click(panel._run_btn)
        qc = shell.session.registration_qc
        assert qc is not None and qc.mode == "landmark", panel._status.text
        _verify(qc, groups)
        assert f"TRE kiểm định {qc.rms_mm:.3f} mm (RMS HELD-OUT)" in panel._status.text
        assert shell.session.approval_blocker(4)
        np.testing.assert_allclose(_read_pose(panel._transform_node), qc.registration.transform_ios_to_cbct)
        _bite(panel)
        previous = _stale(shell, key)
        assert all(a.state != "approved" for a in shell.session.gate.graph.a.values())
        print(f"[V2-36] {key} PASS FIT, HELD-OUT, blocked bite/SHOT, stale Undo/Open/step, graph", flush=True)
        if key == "real_upper":
            slicer.mrmlScene.Clear(0)
            slicer.app.processEvents()
            assert not panel._timer.isActive() and panel._preview_pose is None
            _replay(panel, previous)
            print("[V2-36] PASS case switch and scene close", flush=True)

    run_cases(check, "V2-36")


if __name__ == "__main__":
    print(ivn.__file__, flush=True)
    assert Path(ivn.__file__).resolve().parents[1] == ROOT
    if "slicer" in sys.modules and hasattr(sys.modules["slicer"], "mrmlScene"):
        import slicer

        try:
            _ui()
        except Exception:
            traceback.print_exc()
            slicer.util.exit(1)
        else:
            slicer.util.exit(0)
    else:
        _offline()
