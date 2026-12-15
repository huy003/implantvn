"""V2-27 unit probes. Real VTK events and widgets run in slicer_reg_drag_check.py."""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic import mrml_bridge, reg_step as step
from ImplantVNLib.ui.reg_panel import RegistrationPanel
from ivn import frames, reg
from ivn.geom.grid import LabelMap
from ivn.geom.phantom_ios import make_ios_cbct_phantom
from ivn.review import Artifact, ReviewGraph


@pytest.fixture(scope="module")
def preset():
    return step.load_registration_preset()


@pytest.mark.parametrize("angles", [(13, -20, 17), (-89, 41, 172), (75, 90, 35), (9, -90, -31)])
def test_drag_with_off_center_pivot_and_nonidentity_base(angles):
    base = np.array([[0., -1, 0, 11], [1., 0, 0, -4], [0., 0, 1, 7], [0., 0, 0, 1]])
    pivot = np.array([15., 7., 39.])
    shift = [.31234, -.42345, .23456]
    change = np.eye(4)
    # Construct independently from separate elementary LPS rotations.
    x, y, z = [Rotation.from_euler(axis, angle, degrees=True).as_matrix()
               for axis, angle in zip("xyz", angles)]
    change[:3, :3] = z @ y @ x
    change[:3, 3] = pivot + shift - change[:3, :3] @ pivot
    frames.assert_rigid(change)
    pose = mrml_bridge.transform_ras_to_lps(frames.lps_to_ras_matrix(change @ base))
    values = step.manual_parameters(base, pose, pivot)
    np.testing.assert_allclose(values[:3], shift, atol=1e-12)
    if abs(angles[1]) < 90:
        np.testing.assert_allclose(values[3:], angles, atol=1e-12)
    np.testing.assert_allclose(step.manual_transform(base, values[:3], values[3:], pivot), pose, atol=1e-12)


@pytest.mark.parametrize("i,j,value", [(0, 0, -1), (0, 0, 0), (0, 2, .01), (2, 2, 1.01),
                                       (3, 2, 1e-10), (0, 3, np.nan), (0, 3, np.inf)])
def test_nonrigid_is_never_projected_to_rotation(i, j, value):
    pose = np.eye(4)
    pose[i, j] = value
    with pytest.raises(frames.FrameError):
        step.manual_parameters(np.eye(4), pose, [1, 2, 3])


def test_scale_cancellation_still_rejected():
    pose = np.diag([1.000001, 1 / 1.000001, 1., 1.])
    with pytest.raises(frames.FrameError):
        step.manual_parameters(np.eye(4), pose, [1, 2, 3])


def test_auto_pivot_oblique_even_volume_or_landmark_center():
    affine = np.array([[0, -.5, 0, 10], [.3, 0, 0, -3], [0, 0, .7, 5], [0, 0, 0, 1]])
    vol = step.RegistrationVolume(np.zeros((6, 8, 10)), affine, (.3, .5, .7), "")
    np.testing.assert_allclose(step.rotation_center(vol, []), [8.25, -1.65, 6.75])
    np.testing.assert_allclose(step.rotation_center(vol, [[1, 2, 3], [5, 6, 7]]), [3, 4, 5])


@pytest.fixture
def drag_panel(monkeypatch):
    graph = ReviewGraph()
    graph.add(Artifact("registration", "registration"))
    panel = RegistrationPanel.__new__(RegistrationPanel)
    panel.session = SimpleNamespace(gate=SimpleNamespace(graph=graph), registration_qc=object())
    panel._require_draft = lambda: None
    panel._pivot = lambda: np.array([15., 7., 39.])
    panel._preview_pose = np.array([[0., -1, 0, 11], [1., 0, 0, -4], [0., 0, 1, 7], [0., 0, 0, 1]])
    panel._auto_pose = None
    panel._updating = False
    panel._model = Mock()
    panel._transform_node = Mock()
    panel._model.GetParentTransformNode.return_value = panel._transform_node
    panel._transform_observer = None
    panel._dragger = Mock(checked=True)
    panel._timer = Mock()
    panel._status = Mock()
    monkeypatch.setattr(mrml_bridge, "set_linear_transform_from_lps", Mock())
    panel._toggle_dragger(True)
    return panel


@pytest.mark.parametrize("state", ["active", "closing", "removed", "replaced"])
def test_parent_detach_waits_for_event_return_and_checks_scene(drag_panel, monkeypatch, state):
    panel = drag_panel
    node = panel._transform_node
    graph = panel.session.gate.graph
    snapshot = deepcopy(vars(graph))
    pose = panel._preview_pose.copy()
    scene = Mock()
    scene.IsClosing.return_value = False
    scene.IsNodePresent.return_value = True
    timer = Mock()
    monkeypatch.setitem(sys.modules, "slicer", SimpleNamespace(mrmlScene=scene))
    monkeypatch.setitem(sys.modules, "qt", SimpleNamespace(QTimer=timer))
    monkeypatch.setitem(sys.modules, "vtk", SimpleNamespace(vtkMatrix4x4=Mock))
    parent = scene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
    observer = node.AddObserver.call_args.args[1]

    def set_parent(parent_id):
        node.GetParentTransformNode.return_value = parent if parent_id else None
        if panel._transform_observer is not None:
            observer(node, node.TransformModifiedEvent)

    node.SetAndObserveTransformNodeID.side_effect = set_parent
    node.SetAndObserveTransformNodeID(parent.GetID())
    node.SetAndObserveTransformNodeID.assert_called_once_with(parent.GetID())
    panel._dragger.setChecked.assert_called_once_with(False)
    assert panel._transform_observer is None and panel.session.registration_qc is None
    mrml_bridge.set_linear_transform_from_lps.assert_not_called()
    timer.singleShot.assert_called_once()
    delay, callback = timer.singleShot.call_args.args
    assert delay == 0
    scene.IsClosing.return_value = state == "closing"
    scene.IsNodePresent.return_value = state != "removed"
    if state == "replaced":
        panel._transform_node = Mock()
    callback()
    if state == "active":
        assert node.GetParentTransformNode() is None
        mrml_bridge.set_linear_transform_from_lps.assert_called_once_with(node, panel._preview_pose)
    else:
        assert node.GetParentTransformNode() is parent
        mrml_bridge.set_linear_transform_from_lps.assert_not_called()
    np.testing.assert_array_equal(panel._preview_pose, pose)
    assert panel.session.gate.graph is graph and vars(graph) == snapshot


def test_display_pose_recomputes_local_ras_center_only_with_dragger_enabled(drag_panel):
    panel = drag_panel
    set_center = panel._transform_node.SetCenterOfTransformation
    pose = panel._preview_pose.copy()
    pose[:3, 3] += [2., -3., 1.]
    panel._display_pose(pose)
    assert set_center.call_count == 2
    local = frames.ras_to_lps_points(set_center.call_args.args)
    np.testing.assert_allclose(frames.apply(pose, local)[0], panel._pivot(), atol=1e-12, rtol=0)
    panel._dragger.checked = False
    panel._display_pose(panel._preview_pose)
    assert set_center.call_count == 2


@pytest.mark.parametrize("with_holdout", [False, True])
def test_auto_qc_reports_exact_preview_but_cannot_pass(preset, with_holdout):
    points = 10. * np.vstack((np.eye(3), [0, 0, 0]))
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    fixed = np.eye(4)
    fixed[:2, 3] = [.3, -.4]
    heldout = points[:2] + 1. if with_holdout else None
    qc = step.evaluate_registration(
        (points, faces), step.AutoSurface(points), np.empty((0, 3)), np.empty((0, 3)),
        preset=preset, fixed_pose=fixed, eval_ios=heldout, eval_cbct=heldout,
    )
    assert qc.status == "ESTIMATED" and qc.requires_doctor_confirmation
    assert not qc.registration.gate.passed and "landmark_pairs" in qc.failed_checks
    assert qc.fit_rms_mm is None and qc.stability is None
    assert qc.surface.rms_mm == pytest.approx(.5)
    if with_holdout:
        assert qc.registration.heldout_tre_mm == pytest.approx(.5)
    else:
        assert qc.registration.heldout_tre_mm is None and "heldout_tre_mm" in qc.failed_checks
    with pytest.raises(reg.RegistrationError):
        step.evaluate_registration((points, faces), step.AutoSurface(points), points[:1], points[:1],
                                   preset=preset, fixed_pose=fixed)


def test_landmark_panel_qc_uses_unrounded_preview_and_original_gate(preset):
    p = make_ios_cbct_phantom(noise_sd_mm=0, seed=7)
    panel = RegistrationPanel.__new__(RegistrationPanel)
    panel._bundle = SimpleNamespace(volume_data=np.zeros((3, 3, 3)), volume_affine_lps=np.eye(4))
    panel._preset = preset
    panel._need_surface = False
    panel._mode = SimpleNamespace(currentIndex=step.MODES.index("landmark"))
    panel._tooth_count = SimpleNamespace(value=p["tooth_count"])
    panel._crown_mask = None
    panel._target = p["cbct_surface_vertices"], p["cbct_surface_faces"]
    panel._inputs = lambda: ((p["ios_vertices"], p["ios_faces"]), p["fit_landmarks_ios"],
                             p["fit_landmarks_cbct"], p["eval_landmarks_ios"], p["eval_landmarks_cbct"])
    fixed = p["gt_transform_ios_to_cbct"].copy()
    fixed[:2, 3] += [.3006, .4008]  # 0.501 mm just beyond the preset, displayed as 0.30/0.40
    qc = panel._evaluate(fixed_pose=fixed)
    assert qc.status == "ESTIMATED" and qc.requires_doctor_confirmation
    assert "heldout_tre_mm" in qc.failed_checks and not qc.registration.gate.passed
    assert qc.registration.heldout_tre_mm == pytest.approx(.501, abs=1e-10)
    assert qc.fit_rms_mm == pytest.approx(.501, abs=1e-10)
    np.testing.assert_allclose(qc.registration.transform_ios_to_cbct, fixed, atol=1e-12)


def _volume():
    mask = np.zeros((24, 24, 24), dtype=bool)
    mask[4:20, 4:20, 4:20] = True
    return step.RegistrationVolume(np.where(mask, 900., 100.), np.eye(4), (1., 1., 1.), "",
                                   target_teeth=LabelMap(mask, np.eye(4)))


def test_p2v_uses_current_pose_and_excludes_holdouts_and_duplicates(monkeypatch, preset):
    volume = _volume()
    vertices = np.array(np.meshgrid([4., 19.], [5., 18.], [6., 17.])).reshape(3, -1).T
    seed = np.eye(4)
    seed[:3, 3] = [.1234, -.2345, .3456]
    observed = {}

    def solve(points, data, affine, pose, **options):
        observed.update(points=points, pose=pose, **options)
        assert data is volume.data and affine is volume.affine

    monkeypatch.setattr(step.reg_p2v, "register_points_to_volume", solve)
    step.refine_p2v(np.repeat(vertices, 3, axis=0), volume, seed, np.eye(4), preset,
                    eval_ios=vertices[:1], eval_cbct=vertices[:1])
    np.testing.assert_array_equal(observed["pose"], seed)
    assert set(map(tuple, observed["points"])) == set(map(tuple, vertices[1:]))
    assert observed["iso_value"] == 500.0
    assert observed["min_inlier_fraction"] == preset.registration.min_icp_fitness
    assert observed["min_spread_ratio"] == preset.registration.min_landmark_spread_ratio


def test_landmark_seed_without_segmentation_uses_enamel_iso(preset):
    # An ellipsoid centred at (20,20,20) mm. Its IOS is translated by (2,-1,3).
    k, j, i = np.ogrid[-40:41, -40:41, -40:41]
    data = (i / 24.)**2 + (j / 17.)**2 + (k / 11.)**2
    vol = step.RegistrationVolume(data, np.diag([.5, .5, .5, 1]), (.5, .5, .5), "")
    unit = np.random.default_rng(27).normal(size=(900, 3))
    cbct = 20. + unit / np.linalg.norm(unit, axis=1)[:, None] * [12., 8.5, 5.5]
    ios = cbct + [2., -1., 3.]
    base = reg._kabsch_se3(ios[:6], cbct[:6])
    seed = step.manual_transform(base, [.5, -.8, .3], [1, -2, 3], cbct[:6].mean(axis=0))
    result = step.refine_p2v(ios, vol, seed, base, preset, landmark_iso=1.,
                             eval_ios=ios[-50:], eval_cbct=cbct[-50:])
    assert result.status == "ESTIMATED" and result.requires_doctor_confirmation
    assert result.heldout_tre_mm < .1 and result.rms_mm < .1
    np.testing.assert_allclose(frames.apply(result.transform_ios_to_cbct, ios), cbct, atol=.1, rtol=0)


@pytest.mark.parametrize("failure", ["contrast", "affine", "empty", "missing", "support"])
def test_p2v_blocks_missing_evidence(preset, failure):
    volume = _volume()
    if failure == "contrast":
        volume.data.fill(100)
    if failure == "affine":
        volume.affine[0, 3] = .5
    if failure == "empty":
        volume.target_teeth = LabelMap(np.zeros_like(volume.data, dtype=bool), np.eye(4))
    if failure == "missing":
        volume.target_teeth = None
    with pytest.raises(reg.RegistrationError):
        step.refine_p2v(np.full((8, 3), 4.), volume, np.eye(4), np.eye(4), preset)
