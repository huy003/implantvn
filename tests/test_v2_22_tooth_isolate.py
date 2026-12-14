"""V2-22 synthetic unit tests. All FDI choices and phantoms are test inputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from threading import Event

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.geom.grid import GeometryError, LabelMap
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.seg_runner import SegmentationCancelled
from ivn.tooth_isolate import ToothIsolationError, _partition, isolate_tooth

_EXT = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
if _EXT not in sys.path:
    sys.path.insert(0, _EXT)
from ImplantVNLib.logic.tooth_seg_step import ToothSegStep, tooth_measurements


def _tooth():
    # 12 layers of 5x5 plus a central waist of five 3x3 layers.
    labels = np.zeros((21, 11, 11), dtype=np.uint8)
    labels[2:19, 3:8, 3:8] = 4
    labels[8:13, 3:8, 3:8] = 0
    labels[8:13, 4:7, 4:7] = 4
    return labels


def _args():
    return dict(labels=_tooth(), affine_lps_mm=np.eye(4), seed_lps=[5, 5, 10], target_fdi=46, jaw="lower")


@pytest.mark.parametrize("jaw,fdi,sign", [("lower", 46, 1), ("upper", 24, -1)])
def test_anisotropic_volume_landmarks_and_rigid_motion(jaw, fdi, sign):
    labels = _tooth() if sign > 0 else np.where(_tooth(), 3, 0)
    affine = np.diag([.5, .75, 1.25, 1.])
    original = None
    for angles in ((0, 0, 0), (180, 0, 90), (17, 91, 241), (111, 31, 23)):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        pose[:3, 3] = np.array(angles) * 1.25
        frames.assert_rigid(pose)
        grid = pose @ affine
        result = isolate_tooth(labels, grid, frames.apply(grid, (5, 5, 10)), fdi, jaw=jaw)
        assert result.status == "ESTIMATED" and result.requires_doctor_confirmation
        assert result.review_status == "draft_ai" and not result.mask.data.flags.writeable
        np.testing.assert_array_equal(result.mask.data, labels != 0)
        np.testing.assert_array_equal(result.mask.affine, grid)
        assert result.volume_mm3 == pytest.approx((12*25 + 5*9)*.5*.75*1.25)
        assert result.enclosed_void_mm3 == 0
        assert result.neck_method == "axial_profile_waist"
        np.testing.assert_allclose(result.axis_lps, sign * pose[:3, 2], atol=1e-12)
        for mark, height in ((result.neck_lps, 10), (result.apex_lps, 10-sign*8.5),
                             (result.crown_tip_lps, 10+sign*8.5)):
            np.testing.assert_allclose(mark, frames.apply(grid, (5, 5, height))[0], atol=1e-11, rtol=0)
        if original is None:
            original = result
            assert self_intersections(result.vertices_lps, result.faces, check_patch=True)[0] == 0
        qc = mesh_topology_report(result.vertices_lps, result.faces)
        assert qc.is_closed_manifold and qc.n_components == 1 and qc.euler_characteristic == 2
        assert qc.signed_volume == pytest.approx(original.mesh_volume_mm3, abs=1e-10)
        np.testing.assert_array_equal(result.faces, original.faces)
        np.testing.assert_allclose(result.vertices_lps, frames.apply(pose, original.vertices_lps), atol=1e-10, rtol=0)


def test_contact_height_uses_actual_bone_label_and_null_for_unresolved_neck():
    k = np.arange(21)[:, None, None]
    labels = np.where(_tooth(), 4, (k < 12)*2)
    result = isolate_tooth(**dict(_args(), labels=labels))
    assert result.neck_method == "bone_contact_transition"
    np.testing.assert_allclose(result.neck_lps, (5, 5, 11.5))
    labels = _tooth() > 0
    labels[2:19, 3:8, 3:8] = True
    tooth = isolate_tooth(**dict(_args(), labels=labels))
    assert tooth.neck_lps is None and tooth_measurements(tooth)["neck_lps"] is None


def test_instance_mapping_face_connectivity_and_not_largest_island():
    instances = np.zeros((20, 12, 17), dtype=np.int64)
    instances[2:13, 2:5, 2:5] = 70001
    instances[2:17, 5:10, 5:12] = 70001  # only diagonal contact
    instances[2:17, 2:5, 5:10] = 47  # touches target but is a different tooth
    kwargs = dict(instances=instances, instance_fdi={70001: 46, 47: 47}, affine_lps_mm=np.eye(4),
                  seed_lps=[[3, 3, 7], [5, 3, 7]], jaw="lower", target_fdi=46)
    r = isolate_tooth(**kwargs)
    assert r.volume_mm3 == 99. and r.mask.data[2:13, 2:5, 2:5].all()
    assert not r.mask.data[:, :, 5:].any()
    for mapping in (None, {}, {70001: 45, 47: 47}, {70001: 46, 47: 16}):
        with pytest.raises(ToothIsolationError):
            isolate_tooth(**dict(kwargs, instance_fdi=mapping))
    instances[instances == 70001] = 46
    assert isolate_tooth(**dict(kwargs, instance_fdi=None)).volume_mm3 == 99.


@pytest.mark.parametrize("spacing,seeds", [
    ((1, 1, 1), [[4, 5, 10], [10, 5, 10]]),
    ((1, 1, 1), [[10, 5, 10], [4, 5, 10]]),
    ((1, 1, 1), [[5, 7, 10], [5, 3, 10]]),
    ((.5, .5, .75), [[4, 5, 9], [10, 5, 11]]),
    ((.5, .75, 1), [[4, 5, 10], [10, 7, 10], [10, 3, 10]]),
    ((1, 1, 1), [[6, 5, 6], [6, 5, 14]]),
])
def test_competing_clicks_match_exhaustive_physical_distances(spacing, seeds):
    labels = np.zeros((23, 11, 15), dtype=np.uint8)
    labels[2:21, 2:9, 2:13] = 4
    if seeds[0][:2] == seeds[1][:2]:
        labels[:, :, 8:] = 0
        labels[:, 7:, :] = 0
    ijk = np.argwhere(labels)[:, ::-1]
    order = sorted(range(len(seeds)), key=lambda n: (seeds[n][0], -seeds[n][1], seeds[n][2]))
    costs = [np.sum(((ijk - seeds[n]) * spacing)**2, axis=1) for n in order]
    expected = np.zeros_like(labels, dtype=bool)
    expected[tuple(ijk[:, ::-1].T)] = np.argmin(costs, axis=0) == order.index(0)
    affine = np.diag([*spacing, 1.])
    result = isolate_tooth(labels, affine, frames.apply(affine, seeds), 46, jaw="lower")
    np.testing.assert_array_equal(result.mask.data, expected)
    assert result.volume_mm3 == pytest.approx(expected.sum() * np.prod(spacing))


@pytest.mark.parametrize("pitch", [(2, 2, 2), (2, 2, 4), (2, 3, 4), (5, 7, 10)])
def test_oblique_grid_bisectors_match_exact_integer_costs(pitch):
    from scipy import ndimage as ndi

    rng = np.random.default_rng(22)
    shape = (11, 11, 11)
    ijk = np.indices(shape)[::-1].reshape(3, -1).T
    for _ in range(40):
        seeds = ijk[rng.choice(len(ijk), size=3, replace=False)]
        order = sorted(range(3), key=lambda i: (seeds[i, 0], -seeds[i, 1], seeds[i, 2]))
        costs = [np.sum(((ijk - seeds[i]) * pitch)**2, axis=1) for i in order]
        raw = (np.argmin(costs, axis=0) == order.index(0)).reshape(shape)
        components, _ = ndi.label(raw)
        expected = components == components[tuple(seeds[0, ::-1])]
        rotation = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
        spacing = np.linalg.norm(rotation * (np.asarray(pitch) / 10), axis=0)
        actual = _partition(np.ones(shape, dtype=bool), seeds[:, ::-1], spacing, None)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("bad", [
    {"target_fdi": 20}, {"target_fdi": 49}, {"target_fdi": 11}, {"target_fdi": 46.0},
    {"target_fdi": True}, {"jaw": "upper"}, {"jaw": "LEFT"}, {"seed_lps": []},
    {"seed_lps": [0, 0, 0]}, {"seed_lps": [-1, 5, 5]}, {"seed_lps": [5, 5, 21]},
    {"seed_lps": [np.nan, 5, 6]}, {"seed_lps": [5, 5, np.inf]},
    {"seed_lps": [[5, 5, 5], [5.1, 5, 5]]}, {"seed_lps": [[5, 5, 5], [0, 0, 0]]},
    {"labels": np.zeros_like(_tooth())}, {"labels": _tooth().astype(float)},
    {"labels": np.where(_tooth(), 3, 0)}, {"labels": np.where(_tooth(), 5, 0)},
    {"instances": _tooth()}, {"labels": None}, {"labels": np.full((10, 10, 12), -1)},
    {"affine_lps_mm": np.diag([-1, 1, 1, 1])}, {"affine_lps_mm": np.zeros((4, 4))},
    {"affine_lps_mm": np.eye(4) + np.eye(4, k=1)*.1},
    {"occlusal_direction_lps": [0, 0, 0]}, {"occlusal_direction_lps": [1, np.inf, 1]},
])
def test_refuse_invalid_input_before_inference(bad):
    with pytest.raises((ToothIsolationError, GeometryError, frames.FrameError)):
        isolate_tooth(**dict(_args(), **bad), runner_fn=lambda **kw: pytest.fail("Invalid request sent to runner"))


def test_half_voxel_click_cannot_round_into_mask_after_motion():
    rng = np.random.default_rng(22)
    for _ in range(20):
        grid = np.eye(4)
        grid[:3, :3] = Rotation.from_rotvec(rng.normal(size=3)).as_matrix() * [.2, .35, .2]
        grid[:3, 3] = rng.normal(size=3) * 50
        with pytest.raises(ToothIsolationError, match="voxel face"):
            isolate_tooth(_tooth(), grid, frames.apply(grid, (3.5, 5, 10)), 46, jaw="lower")
        with pytest.raises(ToothIsolationError, match="outside tooth"):
            isolate_tooth(_tooth(), grid, frames.apply(grid, (3.5 - 1e-8, 5, 10)), 46, jaw="lower")


def test_fov_through_hole_sealed_cavity_and_ambiguous_axis():
    m = np.zeros_like(_tooth())
    m[2:19, 2:9, 2:9] = 4
    m[9, 5, 5] = 0
    r = isolate_tooth(**dict(_args(), labels=m))
    assert r.enclosed_void_mm3 == 1 and r.volume_mm3 == 17*49-1
    assert not r.mask.data[9, 5, 5] and r.n_components == 1 and r.euler_characteristic == 2
    m[9, 5, 5] = 3
    with pytest.raises(ToothIsolationError, match="encloses"):
        isolate_tooth(**dict(_args(), labels=m))
    m[9, 5, :] = 0
    with pytest.raises(ToothIsolationError, match="Euler"):
        isolate_tooth(**dict(_args(), labels=m))
    m[:2, 5, 5] = 4
    with pytest.raises(ToothIsolationError, match="boundary"):
        isolate_tooth(**dict(_args(), labels=m, seed_lps=(5, 5, 3)))
    m[:] = 0
    m[8:13, 3:8, 3:8] = 4
    with pytest.raises(ToothIsolationError, match="axis"):
        isolate_tooth(**dict(_args(), labels=m))


@pytest.mark.parametrize("error", ["empty", "outside", "shift", "shape", "bare"])
def test_runner_cannot_forge_mask_or_change_grid(error):
    def run(mask, **kw):
        data = mask.data.copy()
        affine = mask.affine.copy()
        if error == "bare":
            return data
        if error == "empty":
            data[:] = False
        if error == "outside":
            data[1, 5, 5] = True
        if error == "shift":
            affine[1, 3] = .5
        if error == "shape":
            data = data[1:]
        return LabelMap(data, affine)

    with pytest.raises((ToothIsolationError, GeometryError)):
        isolate_tooth(**_args(), runner_fn=run)


def test_slicer_runner_refinement_and_draft_export():
    def run(mask, seed_lps, target_fdi, jaw, cancel_requested):
        assert (target_fdi, jaw) == (46, "lower") and not cancel_requested()
        assert not mask.data.flags.writeable
        np.testing.assert_array_equal(seed_lps, [[5, 5, 10]])
        refined = mask.data.copy()
        refined[:3] = False
        return LabelMap(refined, mask.affine)

    with ToothSegStep() as step:
        tooth = step.submit(case_id="SYN", **_args(), runner_fn=run).result(timeout=30)
        assert tooth is step.result
        payload = json.loads(json.dumps(step.measurements(), allow_nan=False))
        assert payload["volume_mm3"] == 320 and payload["status"] == "ESTIMATED"
        assert payload["requires_doctor_confirmation"] and payload["review_status"] == "draft_ai"
        step.set_context("SYN", 47, "lower")
        assert step.result is None and step.measurements() is None


@pytest.mark.parametrize("change", ["case", "fdi", "cancel", "repeat", "invalid"])
def test_stale_background_result_never_published(change):
    entered, release = Event(), Event()

    def slow(mask, cancel_requested, **kw):
        entered.set()
        assert release.wait(10)
        assert cancel_requested()
        return mask

    with ToothSegStep() as step:
        first = step.submit(case_id="A", **_args(), runner_fn=slow)
        try:
            assert entered.wait(10)
            if change == "cancel":
                step.cancel()
            elif change == "repeat":
                args = _args()
                replacement = step.submit(case_id="A", **args)
                args["labels"][:] = 0
            elif change == "invalid":
                with pytest.raises(ToothIsolationError):
                    step.set_context("A", 16, "lower")
            else:
                step.set_context("B" if change == "case" else "A", 47 if change == "fdi" else 46, "lower")
                step.set_context("A", 46, "lower")
        finally:
            release.set()
        with pytest.raises(SegmentationCancelled):
            first.result(timeout=20)
        if change == "repeat":
            assert replacement.result(timeout=30) is step.result
        else:
            assert step.result is None and step.measurements() is None
