"""V2-34. Run in Slicer with the local demo bundles, or in PythonSlicer for the backend probe."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import traceback

import numpy as np


def _air_seeds(vol, pose, preset):
    """Two distinct test clicks near the axis. Thresholded air is not a verified sinus."""
    center = vol.lps_to_index(pose.platform_lps)[0]
    half = np.ceil(np.asarray(preset.roi_size_mm) / 2 / vol.spacing).astype(int)
    size = np.array(vol.data.shape[::-1])
    lo = np.maximum(np.floor(center).astype(int) - half, half + 1)
    hi = np.minimum(np.ceil(center).astype(int) + half, size - half - 1)
    window = tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))
    candidates = np.argwhere(vol.data[window] <= preset.air_threshold)[:, ::-1] + lo
    points = vol.index_to_lps(candidates)
    delta = points - pose.platform_lps
    along = delta @ pose.axis_lps
    normal = np.linalg.norm(delta - along[:, None] * pose.axis_lps, axis=1)
    seeds = []
    for target in (pose.length_mm / 2, pose.length_mm):
        score = np.hypot(along - target, normal)
        if seeds:
            score[np.linalg.norm(points - seeds[0], axis=1) < 2] = np.inf
        assert np.isfinite(score).any()
        seeds.append(points[score.argmin()])
    return seeds


def _mesh(node, segment_id="ivn_graft"):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    from ivn.mesh_selfint import self_intersections

    assert node is not None and not node.GetSaveWithScene()
    assert node.GetAttribute("status") == "ESTIMATED"
    assert node.GetAttribute("review_status") == "draft_ai"
    assert node.GetAttribute("requires_doctor_confirmation") == "true"
    poly = vtk.vtkPolyData()
    assert node.GetClosedSurfaceRepresentation(segment_id, poly)
    vertices = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    faces = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)
    assert len(faces) and (faces[:, 0] == 3).all()
    faces = faces[:, 1:].copy()
    edges = np.vstack([faces[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
    unique, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    euler = len(vertices) - len(unique) + len(faces)
    hits, _ = self_intersections(vertices, faces, check_patch=True)
    assert (count == 2).all() and euler == 2 and hits == 0, (euler, hits)
    return vertices


def _mark(panel, name, button, point):
    from slicer_l5_widgets_check import _add_points, _click

    _click(button)
    _add_points(panel._points[name], [point])
    assert not panel._points[name].GetSaveWithScene()


def _lower(shell, panel, pose):
    import slicer
    from ImplantVNLib.logic.mrml_bridge import points_ras_to_lps
    from slicer_l5_widgets_check import _click, _step

    mark = np.asarray(pose.platform_lps) + (6, 0, 0)
    _mark(panel, "direction", panel._direction_button, mark)
    panel._graft_height.setText("2")
    panel._graft_angle.setText("90")
    panel._graft_thickness.setText("1,5")
    for field, bad in ((panel._graft_angle, "360"), (panel._graft_height, "-1"),
                       (panel._graft_thickness, "nan")):
        old = str(field.text)
        field.setText(bad)
        _click(panel._graft_button)
        assert "BLOCKED" in panel._status.text and panel._graft_preview is None
        field.setText(old)
    volumes = []
    for height in ("2", "3"):
        panel._graft_height.setText(height)
        assert panel._graft_preview is None
        _click(panel._graft_button)
        result = panel.graft_result
        assert result is not None, str(panel._status.text)
        assert result.review_status == "draft_ai" and result.requires_doctor_confirmation
        if result.support.value == "possible_void":
            assert "khoảng rỗng" in panel._status.text
        vertices = points_ras_to_lps(_mesh(panel._graft_preview))
        depths = (vertices - pose.platform_lps) @ pose.axis_lps
        voxel = np.linalg.norm(result.graft_mask.affine[:3, :3])
        assert depths.min() >= -voxel and depths.max() <= float(height) + voxel
        volumes.append(result.planned_volume_mm3)
    assert 0 < volumes[0] < volumes[1]
    print(f"[V2-34] real_lower graft={volumes} mm3 support={result.support.value} "
          "Euler=2 self-int=0 invalid inputs BLOCKED", flush=True)
    previous = panel._graft_preview
    direction = panel._points["direction"]
    direction.RemoveAllControlPoints()
    assert previous.GetScene() is None and panel.graft_result is None
    _mark(panel, "direction", panel._direction_button, mark)
    _click(panel._graft_button)
    previous = panel._graft_preview
    display = previous.GetDisplayNode()
    watched = tuple(panel._observers)
    _step(shell, 4)
    assert previous.GetScene() is None and not panel._observers and panel._close_observer is None
    assert display.GetScene() is None
    assert all(obj.GetCommand(tag) is None for obj, tag in watched)
    _step(shell, 3)
    _click(panel._graft_button)
    assert panel._graft_preview.GetScene() is slicer.mrmlScene
    return panel._graft_preview, panel._graft_preview.GetDisplayNode(), direction, direction.GetDisplayNode()


def _upper(shell, panel, pose):
    import slicer
    from ImplantVNLib.logic import sinus_step
    from slicer_l5_widgets_check import _click

    assert not panel._points and not panel._graft_height.text
    panel._lift_height.setText("2")
    panel._lift_radius.setText("2")
    panel._membrane.setText("0.5")
    panel._approach.setCurrentIndex(1)
    _click(panel._simulate)
    assert "BLOCKED" in panel._status.text and panel._lift_preview is None
    _mark(panel, "site", panel._site_button, pose.platform_lps)
    vol = sinus_step.volume_from_mrml(panel._volume)
    for i, seed in enumerate(_air_seeds(vol, pose, panel._preset)):
        _mark(panel, "seed", panel._seed_button, seed)
        if i == 0:
            for field, bad in ((panel._lift_height, "NaN"), (panel._lift_radius, "inf"),
                               (panel._membrane, "0"), (panel._membrane, "2")):
                previous = str(field.text)
                field.setText(bad)
                _click(panel._simulate)
                assert "BLOCKED" in panel._status.text and panel._lift_preview is None
                field.setText(previous)
        _click(panel._run)
        assert panel.result is not None and panel.result.rbh_status == "UNKNOWN", str(panel._status.text)
        assert not panel._preview.GetSaveWithScene()
        _click(panel._simulate)
        assert panel.result is not None, str(panel._status.text)
        assert panel.result.rbh_status == "UNKNOWN" and panel.result.lift is None
        assert panel.result.rbh_lower_bound_after_budget_mm is None
        assert panel._lift_preview is panel._graft_preview is None
        assert "BLOCKED" in panel._status.text and "UNKNOWN" in panel._status.text
    print("[V2-34] real_upper 2 air seeds + crest, RBH UNKNOWN, lift BLOCKED", flush=True)
    assert panel._preview.GetScene() is slicer.mrmlScene


def _run_cases():
    import slicer
    from slicer_e2e_real_chain import _drag_pose, _wait_until, run_cases
    from slicer_l5_widgets_check import _step

    old = []

    def run(shell, key, _case_dir, _manager):
        panel = shell.sinus_panel
        assert all(n.GetScene() is None for n in old)
        _step(shell, 4)
        _step(shell, 7)
        pose = _drag_pose(shell, shell.reg_panel._model)
        editor = shell.implant_edit_panel.editor
        _wait_until(lambda: not editor.pending and editor.report_is_current, "pose")
        _step(shell, 3)
        graph = shell.session.gate.graph
        snapshot = copy.deepcopy((graph.a, graph.log))
        assert pose.same_as(panel._implant())
        assert panel._draft.collapsed
        panel._draft.collapsed = False
        slicer.app.processEvents()
        if key == "real_lower":
            old.extend(_lower(shell, panel, pose))
        else:
            _upper(shell, panel, pose)
        assert shell.session.gate.graph is graph and snapshot == (graph.a, graph.log)
        if key == "real_upper":
            nodes = [panel._preview, *panel._points.values()]
            slicer.mrmlScene.Clear(0)
            slicer.app.processEvents()
            assert all(n.GetScene() is None for n in nodes)
            assert not panel._observers and not panel._points and panel._close_observer is None
            assert panel.result is panel._preview is panel._volume is None
            print("[V2-34] step, case, ReviewGraph and Clear(0) PASS", flush=True)

    run_cases(run, "V2-34")


def _backend():
    from ImplantVNLib.logic import sinus_step
    from ImplantVNLib.logic.implant_edit import estimated_view_pose
    from ImplantVNLib.logic.real_sample import get_real_bundle
    from ivn.geom.dicom_io import Volume
    from ivn.geom.grid import LabelMap
    from ivn.graft_region import PlatformSupport
    from ivn.sinus_lift import SinusLiftPlanSpec

    for key in ("real_lower", "real_upper"):
        bundle = get_real_bundle(key)
        pose = estimated_view_pose(bundle)
        affine = bundle.volume_affine_lps
        vol = Volume(bundle.volume_data, affine, tuple(np.linalg.norm(affine[:3, :3], axis=0)), key)
        bone_key = "mandible" if bundle.pathway == "mandible" else "maxilla_skull"
        bone = LabelMap(bundle.masks[bone_key], affine)
        graft = sinus_step.plan_ridge_graft(
            vol, bone, pose, np.asarray(pose.platform_lps) + (6, 0, 0),
            height_mm=3, thickness_mm=1.5, angle_deg=90,
        )
        assert graft.planned_volume_mm3 > 0
        if key == "real_lower":
            # Simulated platform on the nearest sampled bone towards the centre.
            # Read the original mask, never assign RBH to this mandibular site.
            points = np.argwhere(bone.data[::2, ::2, ::2])[:, ::-1] * 2
            distance = np.linalg.norm(points - vol.lps_to_index(pose.platform_lps), axis=1)
            platform = vol.index_to_lps(points[distance.argmin()])[0]
            supported = sinus_step.plan_ridge_graft(
                vol, bone, pose.replaced(platform_lps=platform), pose.platform_lps,
                height_mm=2, thickness_mm=1.5, angle_deg=90,
            )
            assert supported.support is PlatformSupport.BONE and supported.planned_volume_mm3 > 0
            print(f"[V2-34] {key} simulated platform BONE graft={supported.planned_volume_mm3} mm3")
        preset = sinus_step.load_sinus_preset()
        draft = sinus_step.LiftDraft(SinusLiftPlanSpec(pose.platform_lps, pose.axis_lps, 2, 2, "crestal"), 0.5)
        for seed in _air_seeds(vol, pose, preset):
            result = sinus_step.run_sinus_step(vol, preset=preset, seed_lps=seed, implant=pose, lift_spec=draft)
            assert result.lift is None and result.lift_error and result.rbh_status == "UNKNOWN"
        print(f"[V2-34] {key} PythonSlicer demo pose graft={graft.planned_volume_mm3} mm3, 2 UNKNOWN/BLOCKED")


if __name__ == "__main__":
    embedded = hasattr(sys.modules.get("slicer"), "mrmlScene")
    if embedded:
        import slicer
    repo = Path(slicer.modules.implantvn.path).resolve().parents[2] if embedded else Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo / "scripts"), str(repo / "slicer" / "ImplantVN"), str(repo)]
    import ivn

    assert Path(ivn.__file__).resolve().parents[1] == repo
    print("[V2-34]", ivn.__file__, flush=True)
    if embedded:
        try:
            _run_cases()
        except Exception:
            traceback.print_exc()
            slicer.util.exit(1)
        else:
            slicer.util.exit(0)
    else:
        _backend()
