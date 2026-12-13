"""Focused CAD regressions on synthetic meshes in CBCT_LPS mm."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import crown
from ivn.crown_eval import _mesh_query, margin_seal_gap_mm
from ivn.frames import assert_rigid
from ivn.margin_line import MarginLineError
from ivn.prosthetic import DEFAULT_PRESET, _load_params
from tests.test_audit_a1134 import _channel_stump, _tilted_cap
from tests.test_crown_eval import box, config
from tests.test_margin_line import bsr_params, dist_to_margin, trace


def _pose(seed):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    matrix[:3, 3] = [27, -35, 19]
    assert_rigid(matrix)
    return matrix[:3, :3], matrix[:3, 3]


@pytest.mark.parametrize("radius", [1., 2.])
@pytest.mark.parametrize("seed", [3, 23])
def test_open_channel_with_off_axis_side_click_and_noise(radius, seed):
    v, f = _channel_stump(radius)
    # Remove the centres of both caps. No sampled surface near the offset axis.
    f = f[(np.linalg.norm(v[:, :2], axis=1)[f] >= radius).all(axis=1)]
    v += np.random.RandomState(seed).normal(0, 0.02, v.shape)
    r, t = _pose(seed)
    origin = np.array([0.3, 0.15, 0.])
    params = bsr_params()
    assert np.linalg.norm((v[np.unique(f)] - origin)[:, :2], axis=1).min() > params.snap_radius_mm
    line = trace(v @ r.T + t, f, [[5., 0., 2.95]] @ r.T + t, params,
                 axis=r[:, 2], axis_origin=origin @ r.T + t, normals_outward=True)
    assert dist_to_margin((line.points - t) @ r).max() < 0.1


def test_subdivided_noisy_shoulder_does_not_switch_to_concave_ridge():
    v, f = _channel_stump(1.)
    v += np.random.RandomState(3).normal(0, 0.02, v.shape)
    params, _ = _load_params(DEFAULT_PRESET, 0.1)
    line = trace(v, f, [[5., 0., 3.]], params)
    assert dist_to_margin(line.points).max() < 0.1


@pytest.mark.parametrize("slope", [0.05, 0.1, 0.15, 0.2])
def test_tilted_rim_in_rotated_pose(slope):
    v, f = _tilted_cap(slope)
    r, t = _pose(11)
    click = np.array([[-4., 0., 7 - 4 * slope]])
    try:
        result = trace(v @ r.T + t, f, click @ r.T + t, bsr_params(), axis=r[:, 2], axis_origin=t)
    except MarginLineError:
        return
    assert dist_to_margin((result.points - t) @ r).max() < 0.5


def test_margin_motion_along_wall_tracks_triangle_interior():
    v, f = box((-5, -5, -5), (5, 5, 5))
    # The sample starts a quarter of the way up a vertical wall. Moving the
    # bottom down 0.8 mm keeps the nearest gap zero but moves the sample 0.6 mm.
    moved = v.copy()
    moved[:4, 2] -= 0.8
    point = [[5, 0, -2.5]]
    r, t = _pose(16)
    after = (moved @ r.T + t, f)
    tracked = margin_seal_gap_mm(point @ r.T + t, after, config=config(), original_vertices_lps=v @ r.T + t)
    assert tracked.max_displacement_mm == pytest.approx(0.6)
    assert tracked.max_gap_mm == pytest.approx(0.6)
    assert tracked.exceeds_max_gap


@pytest.mark.parametrize("offset,expected", [
    ((2, 0.31, 0.55), False), ((2, 2, 0.3), False), ((2, 2, 2), False),
    ((2 - 1e-7, 0, 0), True), ((0, 0, 0), True),
])
def test_boundary_queries_avoid_global_depth_search(monkeypatch, offset, expected):
    def unexpected(*args, **kwargs):
        pytest.fail("boundary query fell back to all-pairs depth search")

    monkeypatch.setattr(crown, "_max_penetration_bnb", unexpected)
    v, f = box((-1, -1, -1), (1, 1, 1))
    r, t = _pose(36)
    a = _mesh_query((v @ r.T + t, f), "first")
    b = _mesh_query(((v + offset) @ r.T + t, f[::-1]), "second")
    assert crown._overlaps(a, b, np.eye(3)) is expected
    assert crown._overlaps(b, a, np.eye(3)) is expected
