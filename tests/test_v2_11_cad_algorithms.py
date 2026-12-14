"""V2-11 numerical probes. Research comparisons only, no acceptance thresholds."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from ivn import frames
from ivn.canal import CanalPath
from ivn.crown import _MeshQueryAccel
from ivn.crown_tibase import cylinder_mesh
from ivn.geom.phantom_crown import _build_subdivided_box_mesh
from ivn.geom.phantom_ios import _build_icosphere
from ivn.guide_body import GuideBodyError, write_guide_body_stl
from ivn.mesh_decimate import MeshDecimateError, _pre_boolean_angles, decimate_quadric
from ivn.mesh_offset import signed_distance_grid, unsigned_distance_to_mesh
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.seg_post import SegPostError, nearest_seed_labels_2d
from scripts.v2_11_curves import batch_parameters, canal_reference, smooth_loop
from scripts.v2_11_fields import (antagonist_cut, block_comparison, dexel_top, insertion_pose,
                                  layer_schedule, top_surface, tube_classes, tube_probe)


def _compare_all_pairs(mask, ids):
    sites = np.argwhere(mask)
    sites = sites[np.lexsort((-sites[:, 0], sites[:, 1]))]
    pixels = np.indices(mask.shape).reshape(2, -1).T
    d = cdist(pixels, sites, "sqeuclidean")
    expected = ids[tuple(sites[d.argmin(axis=1)].T)]
    labels, d2 = nearest_seed_labels_2d(mask, ids)
    np.testing.assert_array_equal(d2.ravel(), d.min(axis=1))
    np.testing.assert_array_equal(labels.ravel(), expected)
    assert labels.dtype == ids.dtype


@pytest.mark.parametrize("shape", [(1, 31), (17, 1), (21, 13), (16, 34)])
def test_label_envelope_matches_all_pairs(shape):
    for seed in range(8):
        rng = np.random.default_rng(seed)
        mask = rng.random(shape) < .25
        mask.flat[0] = True
        ids = rng.integers(1, 2**32, size=shape, dtype=np.uint64)
        _compare_all_pairs(mask, ids)


def test_ties_empty_and_uint16_overflow():
    mask = np.zeros((3, 3), bool)
    ids = np.arange(9).reshape(mask.shape) + 65536
    assert nearest_seed_labels_2d(mask, ids) is None
    mask[::2, ::2] = True
    assert nearest_seed_labels_2d(mask, ids)[0][1, 1] == ids[2, 0]
    for shape in ((65537, 1), (1, 65537)):
        mask = np.zeros(shape, bool)
        mask.flat[0] = True
        labels, d2 = nearest_seed_labels_2d(mask, mask.astype(np.uint32) * 90000)
        assert d2.flat[-1] == 2**32 and labels.flat[-1] == 90000
    for invalid in (ids[:, 0], -ids, ids * np.nan, ids.astype(float)):
        with pytest.raises(SegPostError):
            nearest_seed_labels_2d(ids > 0, invalid)


def test_all_nonempty_three_by_three_seed_patterns():
    ids = 1 + 100000*np.arange(9).reshape(3, 3)
    for bits in range(1, 1 << 9):
        mask = ((1 << np.arange(9)) & bits).reshape(3, 3) > 0
        _compare_all_pairs(mask, ids)


AXES = ((0, 0, 1), (1, 2, 3), (-2, 5, -3))


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("h", [.25, .125])
def test_open_tube_voxel_connectivity_and_no_export(axis, h, tmp_path):
    pose = insertion_pose(axis, (13., 25., -17.))
    samples = frames.apply(pose, [[2.5, 0, 0], [-2.5, 0, 0], [0, 0, 0], [0, 2.5, -3]])
    np.testing.assert_array_equal(tube_classes(samples, pose, 2, 3, 4, .6), [2, 1, 2, 0])
    obs = tube_probe(pose, inner=2, outer=3, length=4, half_open=.6, spacing=h)
    assert obs.components == 1 and obs.rims_connected
    # Two voxel-center quantizations plus one sampling interval per lip.
    np.testing.assert_allclose(obs.wall_mm, 1., atol=(math.sqrt(3) + 1/16)*h)
    with pytest.raises(GuideBodyError):
        write_guide_body_stl(tmp_path / "blocked.stl", obs)
    assert not (tmp_path / "blocked.stl").exists()


def test_tube_closed_boundaries_and_unresolved():
    xyz = [[0, 2, 2], [0, -3, -2], [0, np.nextafter(3., 4.), 0], [0, 2, np.nextafter(2., 3.)]]
    np.testing.assert_array_equal(tube_classes(xyz, np.eye(4), 2, 3, 4, np.pi/2), [1, 1, 0, 0])
    with pytest.raises(ValueError):
        tube_probe(np.eye(4), inner=2, outer=3, length=4, half_open=.01, spacing=.25)
    with pytest.raises(frames.FrameError):
        tube_classes(xyz, np.diag([1., 2., 1., 1.]), 2, 3, 4, .6)


def test_connected_lips_do_not_certify_the_full_tube(tmp_path):
    rng = np.random.default_rng(1197)
    for h in (.25, .125):
        fragmented = []
        for _ in range(48):
            pose = insertion_pose(rng.normal(size=3), rng.uniform(-100, 100, 3))
            obs = tube_probe(pose, inner=2, outer=3, length=4,
                             half_open=rng.uniform(.35, 1.3), spacing=h)
            assert obs.rims_connected
            if obs.components > 1:
                fragmented.append(obs)
        assert fragmented
        with pytest.raises(GuideBodyError):
            write_guide_body_stl(tmp_path / "fragment.stl", fragmented[0])


@pytest.mark.parametrize("n", [0, 1, 9, 10, 20])
@pytest.mark.parametrize("h", [.25, .125])
def test_dexel_columns_vs_sdf_sweep(n, h):
    field = np.full((20, 1, 10), h)
    field[:n, :, 2:4] = -h
    field[:n, :, 6:8] = -h
    result = block_comparison(field, h, area=4)
    if n == 0:
        assert result is None
        return
    schedule, diff, added = result
    assert schedule.columns == n and schedule.count_limit == max(1, n//10)
    assert diff == added == 4*n  # internal gap + shadow behind second interval
    assert schedule.step_mm == np.float32(.49*h)


def test_layer_span_strict_float32_and_area_cap():
    one = np.float32(1)
    for span, expected in ((np.nextafter(one, np.float32(0)), 33), (one, 17),
                           (np.nextafter(one, np.float32(2)), 17)):
        result = layer_schedule([[0, span]] * 20, h=.25, spacing=.125, area=0.)
        assert result.count_limit == 1 and result.levels == expected


@pytest.mark.parametrize("axis", AXES)
def test_tilted_block_out_over_same_grid(axis):
    pose = insertion_pose(axis, (9, -12, 5))
    x, y, z = np.mgrid[-1:1:.25, -1:1:.25, -2:2:.25]
    world = frames.apply(pose, np.column_stack((x.ravel(), y.ravel(), z.ravel())))
    # Sphere in world space. An off-axis center moves occupied columns.
    phi = np.linalg.norm(world - (pose[:3, 3] + [.19, -.07, .04]), axis=1).reshape(x.shape) - .61
    spec, diff, added = block_comparison(phi, .25, area=.5)
    assert spec.columns == np.count_nonzero((phi < 0).any(axis=2))
    assert diff > 0 and added > 0
    assert added == sum(len(row) - np.argmax(row) - row.sum()
                        for row in (phi < 0).reshape(-1, len(z[0, 0])) if row.any())


def _ring(n, radius):
    theta = 2*np.pi*np.arange(n)/n
    return radius * np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n)))


@pytest.mark.parametrize("n", [40, 80, 200])
@pytest.mark.parametrize("r", [1.25, 5., 12.])
def test_hc_gaussian_and_dentcraft_transfer(n, r):
    p = _ring(n, r)
    delta = np.arange(-5, 6)
    k = np.average(np.cos(2*np.pi*delta/n), weights=np.exp(-delta**2/72))
    for method, gain in (("hc", 1-(1-k)**2), ("gaussian", k), ("jacobi", math.cos(np.pi/n)**2)):
        for count in (1, 10):
            got = smooth_loop(p, method=method, rounds=count, radius=5, sigma=6.)
            np.testing.assert_allclose(got, p * gain**count, atol=1e-12)


def test_hc_projection_and_no_in_place_bias():
    v, f = cylinder_mesh(3, 8, [0, 0, 0], [0, 0, 1], sides=40)
    p = (v[:40] + v[40:80])/2
    query = _MeshQueryAccel(v, f)
    kwargs = dict(method="hc", rounds=3, radius=3, sigma=2)
    q = smooth_loop(p, **kwargs)
    np.testing.assert_allclose(smooth_loop(p[::-1], **kwargs), q[::-1], atol=1e-13)
    projected = smooth_loop(p, project=lambda x: query.closest_points_with_tri(x)[1], **kwargs)
    assert unsigned_distance_to_mesh(v, f, q).min() > 0
    assert unsigned_distance_to_mesh(v, f, projected).max() < 1e-12
    with pytest.raises(ValueError):
        smooth_loop(p[:7], **kwargs)


@pytest.mark.parametrize("h", [.25, .125])
@pytest.mark.parametrize("gap,offset", [(.75, .35), (.1, .55), (-.2, .4)])
def test_sdf_offset_subtract_plane_wall_and_penetration(h, gap, offset):
    def slab(z):
        v, f = _build_subdivided_box_mesh((-3, 3), (-3, 3), z, nx=2, ny=2, nz=2)
        return signed_distance_grid(v, f, origin=(-h, -h, -1.07), shape=(3, 3, int(7/h)),
                                    spacing_mm=h, band_mm=2., backend="numpy").phi
    body = slab((0, 2))
    opp = slab((2+gap, 4+gap))
    result = antagonist_cut(body, opp, h, offset)
    assert result.min_wall_mm == pytest.approx(2 + min(0, gap-offset), abs=1e-6)
    assert result.min_gap_mm == pytest.approx(max(gap, offset), abs=1e-6)
    assert not result.penetrated
    with pytest.raises(ValueError):
        antagonist_cut(body, slab((.1, 4)), h, .5)


@pytest.mark.parametrize("res", [3, 5, 9])
@pytest.mark.parametrize("bias", [0., .50, .51])
def test_ellipsoid_slab_and_sphere(res, bias):
    d, radius = .43, 2.
    x = np.arange(-3*res, 3*res+1)/res
    plane = np.ones((len(x), len(x)))
    np.testing.assert_allclose(dexel_top(plane, distance=d, res=res, correction=bias), 1+d)
    rho2 = x[:, None]**2 + x[None, :]**2
    sphere = np.ma.array(np.sqrt(np.maximum(0, radius**2-rho2)), mask=rho2 > radius**2)
    expanded = dexel_top(sphere, distance=d, res=res, correction=bias)
    radial = np.sqrt(rho2 + expanded**2)
    assert abs(radial - (radius+d)).max() < 1/res
    assert expanded[3*res, 3*res] == pytest.approx(radius + d)
    assert expanded.count() > sphere.count()
    # Scalar sampled-ball oracle on a sloped patch.
    i, j = 3*res, 4*res
    r = d + bias/res
    dist2 = (x[:, None]-x[i])**2 + (x[None, :]-x[j])**2
    heights = np.ma.masked_where(dist2 >= r*r, sphere + d*np.sqrt(np.maximum(0, 1-dist2/r**2)))
    assert expanded[i, j] == pytest.approx(heights.max())


def test_kernel_rounding_and_empty_columns():
    surface = np.ma.masked_all((9, 9))
    surface[4, 4] = 0.
    for d, bias, count in ((.49, .51, 1), (.5, .50, 1), (.5, .51, 5), (1.495, .51, 13), (1.495, .50, 9)):
        assert dexel_top(surface, distance=d, res=1, correction=bias).count() == count
    with pytest.raises(ValueError):
        dexel_top(np.ma.masked_all((2, 2)), distance=.3, res=2, correction=.5)
    with pytest.raises(ValueError):
        top_surface(-np.ones((2, 2, 3)), .25)


@pytest.mark.parametrize("threshold", [.1, .2])
def test_pre_boolean_exact_comparisons(threshold):
    from scripts.bench_v2_11_cad import boolean_target, cost_passes

    assert not _pre_boolean_angles(np.nextafter(threshold, 0.), 0, threshold)
    assert _pre_boolean_angles(threshold, .999, threshold)
    assert _pre_boolean_angles(np.nextafter(threshold, 1.), -.999, threshold)
    for sign in (-1, 1):
        assert not _pre_boolean_angles(1, sign*np.nextafter(.999, 1.), threshold)
        assert _pre_boolean_angles(1, sign*np.nextafter(.999, 0.), threshold)
    assert not _pre_boolean_angles(.1, 0., .2)
    for i in (0, 4, 5, 99):
        t = 1e-9 * (i+3)**5
        assert cost_passes(t, t, i) == (True, False)
        assert cost_passes(np.nextafter(t, np.inf), np.nextafter(t, 0.), i) == (False, True)
    flags = np.zeros((6, 3), bool)
    flags[:2, 1] = True
    assert boolean_target(flags, .5) == (4, True)  # P=2, K=E=4 -> copy
    flags[1] = False
    assert boolean_target(flags, .5) == (4, False)
    assert all(boolean_target(flags, r)[1] for r in (0, 1))


@pytest.mark.parametrize("n", [24, 64, 128])
def test_collar_before_boolean_keeps_locks_and_topology(n):
    v, f = cylinder_mesh(3, 5, (0, 0, 0), (0, 0, 1), sides=n)
    before = mesh_topology_report(v, f)
    for cosine in (None, .1, .2):
        for locked in (False, True):
            out = decimate_quadric(v, f, keep_fraction=.5, max_error_mm=.5, preserve_stl=True,
                                   pre_boolean_min_cosine=cosine,
                                   protected_vertices=np.arange(n) if locked else None)
            after = mesh_topology_report(out.vertices, out.faces)
            assert after.is_closed_manifold and after.n_components == before.n_components
            assert not after.n_zero_area_faces and after.euler_characteristic == 2
            assert self_intersections(out.vertices, out.faces)[0] == 0
            assert out.max_collapse_error_mm <= .5
            drift = unsigned_distance_to_mesh(out.vertices, out.faces, v[:n]).max()
            if locked:
                assert set(map(tuple, v[:n])) <= set(map(tuple, out.vertices))
                assert drift < 1e-12
            elif n < 128 or cosine is None:
                assert 0 < drift < .5
            else:
                assert out.n_collapses == 0
    with pytest.raises(MeshDecimateError):
        decimate_quadric(v, f[:-1], keep_fraction=.5, max_error_mm=.5, pre_boolean_min_cosine=.2)


@pytest.mark.parametrize("m", [3, 156, 157, 200])
def test_slot12_vs_batch_vs_ivn_clip(m):
    p = np.zeros((m+1, 3))
    p[:, 0] = np.arange(m+1)
    samples = CanalPath.bsr_reproduction(p, np.ones(len(p))).bsr_sampled_points(64)
    t = np.linspace(0, 1, m*64+1)
    np.testing.assert_allclose(samples, canal_reference(p, t, "clip"), atol=1e-13, rtol=0)
    slot = canal_reference(p, t, "slot12")
    delta = np.linalg.norm(samples-slot, axis=1).max()

    def x(u):
        return 2*u*u-u**3

    assert delta == pytest.approx(max(0, x(m*1e-4)-x(1/64)), abs=1e-13)
    if m == 157:
        assert delta == pytest.approx(4.644e-6, abs=.0005e-6)
    batch = canal_reference(p, batch_parameters(len(t)), "batch")
    assert batch[0, 0] == 0 and slot[0, 0] > 0
    assert batch[1, 0] == pytest.approx(x(1/64))
    assert batch[-1, 0] == pytest.approx(m, abs=1e-12)
    # Dental-CBCT-Viewer repeats each endpoint rather than reflecting it.
    arch = canal_reference(p, t, "arch")
    assert arch[1, 0] > batch[1, 0] and arch[-1, 0] == m


def test_slot13_unit_tangent_open_interval_and_zero_derivative():
    p = np.array([[0., 0., 0.], [1, 1, 2], [3, -1, 2], [5, 0, 1]])
    t = np.array([-.1, 0., .00005, .0001, .24, .9999, .99995, 1., 1.1])
    for mode in ("slot12", "slot13"):
        q = canal_reference(p, t, mode)
        np.testing.assert_array_equal(q[[0, 1, -2, -1]], q[[3, 3, 5, 5]])
        assert not np.array_equal(q[2], q[3]) and not np.array_equal(q[5], q[6])
    deriv = canal_reference(p, t, "slot13")
    np.testing.assert_allclose(np.linalg.norm(deriv, axis=1), 1)
    interior = t[[2, 4, 6]]
    diff = canal_reference(p, interior+1e-7, "slot12") - canal_reference(p, interior-1e-7, "slot12")
    np.testing.assert_allclose(diff/np.linalg.norm(diff, axis=1)[:, None], deriv[[2, 4, 6]], atol=2e-6)
    np.testing.assert_array_equal(canal_reference(p[[0, 1, 0]], [.5], "slot13"), np.zeros((1, 3)))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_is_not_a_measurement(bad):
    from scripts.bench_v2_11_cad import cost_passes

    v, f = _build_icosphere(1)
    field = np.ones((3, 3, 3))
    field[1, 1, 1] = bad
    for probe in (lambda: tube_classes([[0, bad, 0]], np.eye(4), 1, 2, 3, .3),
                  lambda: layer_schedule([[0, bad]], h=.25, spacing=.25, area=1.),
                  lambda: block_comparison(field, .25, area=1),
                  lambda: antagonist_cut(field, field, .25, .3),
                  lambda: dexel_top(field[:, :, 1], distance=.4, res=3, correction=.51),
                  lambda: smooth_loop(_ring(40, 5), method="hc", rounds=1, radius=3, sigma=bad),
                  lambda: cost_passes(.1, bad, 1),
                  lambda: canal_reference(v, [bad], "slot12")):
        with pytest.raises(ValueError):
            probe()
    assert not _pre_boolean_angles(bad, 0, .2)
    with pytest.raises(MeshDecimateError):
        decimate_quadric(v, f, keep_fraction=.5, max_error_mm=.5, pre_boolean_min_cosine=bad)


def test_projection_collapse_blocks_measurement():
    from scripts.v2_11_curves import CollapsedLoop

    with pytest.raises(CollapsedLoop):
        smooth_loop(_ring(80, 5), method="gaussian", radius=5, sigma=6, rounds=10,
                    project=lambda p: np.vstack([p[1], p[1:]]))


@pytest.mark.parametrize("res,sub", [(3, 1), (5, 2)])
def test_mesh_sdf_vs_dexel_same_sampled_sphere(res, sub):
    v, f = _build_icosphere(sub)
    d = .43
    h = 1/res
    grid = signed_distance_grid(2*v, f, origin=(-3.,)*3, shape=(6*res+1,)*3, spacing_mm=h,
                                band_mm=d+2*h, backend="numpy")
    initial = top_surface(grid.phi, h)
    reference = top_surface(grid.phi, h, d)
    ellipsoid = dexel_top(initial, distance=d, res=res, correction=.51)
    # Inscribed facets put the SDF envelope inside the exact sphere.
    x = np.arange(-3*res, 3*res+1)/res
    rho2 = x[:, None]**2 + x[None, :]**2
    deviation = np.sqrt(rho2 + (reference-3.)**2) - (2+d)
    assert -h < deviation.min() <= deviation.max() < 1e-6
    assert np.ma.abs(reference-ellipsoid).max() > 0
    assert np.count_nonzero(reference.mask ^ ellipsoid.mask) > 0
    assert np.ma.abs(np.sqrt(rho2+(ellipsoid-3.)**2) - (2+d)).max() < h
