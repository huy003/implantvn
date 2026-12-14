"""V2-07 unit probes in CBCT_LPS (mm). No clinical input or acceptance thresholds."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn import crown_bottom as cb
from ivn import margin_line as ml
from ivn.frames import apply, assert_rigid
from tests.margin_line_meshes import stump_with_shoulder
from tests.test_crown_bottom import params
from tests.test_margin_line import bsr_params, ring_points, trace

Z = np.array([0., 0., 1.])


def _pose(seed):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    mat[:3, 3] = (9., -13., 1.5)
    assert_rigid(mat)
    return mat


def _grid(slit=False):
    y, x = np.mgrid[:9, :9]
    v = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    f = []
    for j in range(8):
        for i in range(8):
            if slit and i == 3 and 2 <= j < 5:
                continue
            a = 9 * j + i
            f.extend(((a, a+1, a+10), (a, a+10, a+9)))
    return v, np.asarray(f)


def _edges(ids):
    return np.column_stack((ids, np.roll(ids, -1)))


def test_gaussian_uses_incident_segments_and_directed_destination(monkeypatch):
    samples = np.array([[0., 0., 0.], [3., 0., 0.], [3., 3., 0.], [0., 3., 0.]])
    v = np.array([[0.5, 0., 0.], [0.5, 0.05, 0.], [1.5, 0.10, 0.]])
    w = ml._selection_weights(v, samples)
    np.testing.assert_allclose(1 / w**2, [1/121, 0.02003263, 0.18056181], atol=5e-8)
    # A remote long segment passes near p, but its endpoints aren't the nearest sample.
    concave = np.array([[-8, 0, 0], [8, 0, 0], [8, 5, 0], [0, .3, 0], [-8, 5, 0]], float)
    assert ml._selection_weights(v[:1], concave)[0] < 1.001
    graph = ml._build_graph(v, np.array([[0, 1, 2]]))
    real = ml.csgraph.dijkstra

    def check(matrix, **kwargs):
        assert kwargs["directed"]
        assert matrix[0, 1] == pytest.approx(.05 / w[1]**2)
        assert matrix[1, 0] == pytest.approx(.05 / 121)
        return real(matrix, **kwargs)

    monkeypatch.setattr(ml.csgraph, "dijkstra", check)
    assert ml._shortest_path(graph, graph.elen, graph.elen > 0, 0, 1, destination_weight=w) == [0, 1]


@pytest.mark.parametrize("mode", ["greedy", "gaussian"])
def test_concave_loop_one_component_no_jump_to_second_sheet(mode):
    v, f = _grid()
    anchors = [10, 16, 34, 31, 67, 64]
    expected = np.array([10, 11, 12, 13, 14, 15, 16, 25, 34, 33, 32, 31, 40, 49, 58, 67,
                         66, 65, 64, 55, 46, 37, 28, 19])
    vv, ff = np.vstack((v, v + [0, 0, 1e-7])), np.vstack((f, f + len(v)))
    ids, retry = ml.project_selection_loop(vv, ff, anchors, axis=Z, mode=mode)
    assert not retry
    np.testing.assert_array_equal(ids, expected)
    assert cKDTree(v[expected]).query(vv[ids])[0].max() == 0
    assert cKDTree(vv[ids]).query(v[expected])[0].max() == 0
    assert ml._partition_margin(v, f, ids)["face_components_after_cut"] == 2
    assert len(ml.intersection_loop(vv, _edges(ids), axis=Z)) == len(expected)
    for bad in (anchors + [10], anchors[:2] + anchors[1:], [10, 16, 34 + len(v)]):
        with pytest.raises(ml.MarginLineError):
            ml.project_selection_loop(vv, ff, bad, axis=Z, mode=mode)


def test_greedy_restarts_from_source_after_partial_path_hits_slit():
    v, f = _grid(slit=True)
    ids, retry = ml.project_selection_loop(v, f, [28, 33, 69, 64], axis=Z, mode="greedy")
    assert retry == [0]
    leg = ids[:list(ids).index(33)+1]
    assert leg[0] == 28 and len(np.unique(ids)) == len(ids)
    # The shortest bypass touches y=2. Restarting at the dead end x=3 would
    # retain the initial straight prefix and add an unnecessary vertical step.
    assert v[leg, 1].min() == 2
    assert np.linalg.norm(np.diff(v[leg], axis=0), axis=1).sum() == pytest.approx(5 + np.sqrt(2))


@pytest.mark.parametrize("seed", [1, 7, 47])
def test_scalar_and_explicit_line_seeds_on_rotated_grid(seed):
    v, f = _grid()
    sign = v[:, 0] - 3
    ids = np.flatnonzero(sign == 0)
    v = apply(_pose(seed), v)
    kw = dict(cutoff_mm=6., method="dijkstra_ks")
    line = cb.geodesic_from_margin(v, f, np.tile(ids[::-1], 2), **kw)
    patch = cb.geodesic_from_margin(v, f, selection_scalars=sign, **kw)
    np.testing.assert_allclose(line, np.abs(sign), atol=1e-12)
    np.testing.assert_allclose(patch, np.maximum(sign, 0), atol=1e-12)
    np.testing.assert_array_equal(patch, cb.geodesic_from_margin(v, f, np.flatnonzero(sign <= 0), **kw))
    assert np.count_nonzero(line != patch) == 27


@pytest.mark.parametrize("height", [.25, 1e-9])
def test_obtuse_triangle_height_and_cutoff(height):
    v = np.array([[0., 0., 0.], [3., 0., 0.], [1., height, 0.]])
    f = [[0, 1, 2]]
    line = cb.geodesic_from_margin(v, f, [0, 1], cutoff_mm=height, method="dijkstra_ks")
    assert line[2] == pytest.approx(height, rel=1e-12, abs=0)
    selected = cb.geodesic_from_margin(v, f, selection_scalars=[-1, 0, 1],
                                       cutoff_mm=np.nextafter(height, 0.), method="dijkstra_ks")
    assert np.isinf(selected[2])


@pytest.mark.parametrize("seed", [5, 31])
def test_ks_does_not_turn_a_concave_corner_chord_into_a_source(seed):
    v, f = _grid()
    v = apply(_pose(seed), v)
    # At 39 the right angle 30-31-40 is 1 mm away. The diagonal 30-40
    # is a mesh edge but not part of that contour. Its distance is sqrt(1/2).
    ring = np.array([30, 31, 40, 41, 32, 23, 22, 21])
    for ids in (ring, ring[::-1], np.repeat(ring, 2)):
        w = cb.geodesic_from_margin(v, f, ids, cutoff_mm=2., method="dijkstra_ks")
        assert w[39] == pytest.approx(1., abs=1e-12)
        assert np.all(w[ring] == 0)


def test_ks_long_closing_edge_in_both_directions():
    v = np.array([[0., 0., 0.], [4., 0., 0.], [4., 2., 0.],
                  [2., 1.7, 0.], [0., 2., 0.], [2., .2, 0.]])
    f = np.array([[i, (i + 1) % 5, 5] for i in range(5)])
    # The closest vertex is 1.5 mm away, the interior of edge 0-1 only 0.2.
    for ids in ([1, 2, 3, 4, 0], [0, 4, 3, 2, 1]):
        w = cb.geodesic_from_margin(apply(_pose(17), v), f, ids, cutoff_mm=.3, method="dijkstra_ks")
        assert w[5] == pytest.approx(.2, abs=1e-12)


def test_ks_later_fronts_obey_distance_to_entire_planar_loop():
    v, f = _grid()
    v[:, :2] += np.random.default_rng(0).uniform(-.25, .25, (len(v), 2))
    ring = [30, 31, 40, 41, 32, 23, 22, 21]
    # A planar path cannot be shorter than the closest point on any segment.
    # Check independently even where the interpolated arrivals are nonzero.
    exact = np.full(len(v), np.inf)
    for a, b in zip(v[ring], np.roll(v[ring], -1, axis=0)):
        ab = b - a
        t = np.clip((v - a) @ ab / (ab @ ab), 0., 1.)
        exact = np.minimum(exact, np.linalg.norm(v - (a + t[:, None] * ab), axis=1))
    w = cb.geodesic_from_margin(v, f, ring, cutoff_mm=20., method="dijkstra_ks")
    assert np.isfinite(w).all() and np.all(w >= exact - 1e-12)


@pytest.mark.parametrize("bad", [[], [-1], [81], [1.25], [True], [False, 1], [[0]], [np.nan], [2**63]])
def test_seed_ids_do_not_coerce_or_wrap(bad):
    with pytest.raises(cb.CrownBottomError):
        cb.geodesic_from_margin(*_grid(), bad, cutoff_mm=5., method="dijkstra_ks")


def test_degenerate_mesh_and_invalid_scalar_seed_sources():
    v = np.eye(3)
    f = [[0, 1, 2]]
    kw = dict(cutoff_mm=1., method="dijkstra_ks")
    for bad in ([0], [1, 1, 1], [0, np.nan, -1], [-np.inf, 1, 1], [0, False, np.inf]):
        with pytest.raises(cb.CrownBottomError):
            cb.geodesic_from_margin(v, f, selection_scalars=bad, **kw)
    with pytest.raises(cb.CrownBottomError):
        cb.geodesic_from_margin(v, f, [0], selection_scalars=[0, 0, 1], **kw)
    for bad in ([[0, 0, 2]], [[0, 1, -1]], [[0., 1., 2.]], [[0, 1, 3]]):
        with pytest.raises(cb.CrownBottomError):
            cb.geodesic_from_margin(v, bad, [0], **kw)
    v[2] = (v[0] + v[1]) / 2
    with pytest.raises(cb.CrownBottomError):
        cb.geodesic_from_margin(v, f, [0], **kw)
    with pytest.raises(cb.CrownBottomError):
        cb.closest_on_mesh(v, f, v)


@pytest.mark.parametrize("n", [7, 8, 11, 32])
def test_waxup_all_phases_local_height_tie_and_antiparallel(n):
    p = ring_points(2., 3., n)
    opposite, first = ml.waxup_opposites(p, axis=Z)
    assert first == 0
    mat = _pose(n)
    assert ml.waxup_opposites(apply(mat, p), axis=mat[:3, 2])[1] == 0
    np.testing.assert_allclose(opposite[:, :2], -p[:, :2] * (np.cos(np.pi / n) if n % 2 else 1.), atol=1e-14)
    assert len(ml.intersection_loop(opposite, _edges(np.arange(n)), axis=-Z)) == n
    p[1, 2] -= .5
    p[2, 2] += .25
    for axis, index in ((Z, 1), (-Z, 2)):
        opposite, first = ml.waxup_opposites(p, axis=axis)
        moved, other = ml.waxup_opposites(apply(mat, p), axis=mat[:3, :3] @ axis)
        assert first == other == index
        np.testing.assert_allclose(moved, apply(mat, opposite), atol=1e-13)
        np.testing.assert_array_equal(ml.intersection_loop(moved, _edges(np.arange(n)), axis=mat[:3, 2]), np.arange(n))


def test_nearest_tie_last_id_and_negative_even_with_finite_distance(monkeypatch):
    v, f = np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]]), np.array([[1, 0, 2]])
    for corners in (f, f[:, ::-1]):
        assert ml._closest_face_vertex(v, corners, cKDTree(v), ml._vertex_face_lists(corners, 3),
                                       np.array([1., 0., 0.])) == (1, 0.)
    with pytest.raises(ml.MarginLineError):
        ml._closest_face_vertex(v, f, cKDTree(np.empty((0, 3))), (np.zeros(4, int), np.array([])), v[0])
    monkeypatch.setattr(ml, "_closest_face_vertex", lambda *_: (-1, 0.1))
    with pytest.raises(ml.MarginLineError, match="nearest vertex"):
        trace(v, f, [v[0]], bsr_params())


def test_mesh_clean_or_open_result_requires_retrace():
    v, f = stump_with_shoulder(.2, 144)
    margin = trace(v, f, ring_points(5., 3.), bsr_params())
    assert len(margin.provenance["control_vertex_ids_before_snap"]) == 4
    assert margin.quality["face_components_after_cut"] == 2
    for stale in (replace(margin, closed=False), replace(margin, F=margin.F[1:]), replace(margin, F=margin.F[:0]),
                  replace(margin, vertex_ids=np.roll(margin.vertex_ids, 1)),
                  replace(margin, points=margin.points[::-1])):
        with pytest.raises(cb.CrownBottomError, match="open margin|trace again"):
            cb.crown_bottom_from_margin(stale, params())


@pytest.mark.parametrize("n", [9, 10, 10001])
def test_gw_budget_misses_only_valid_seed(n):
    valid = np.arange(n) == n - 1
    draws = np.arange(n // 10)
    audit = ml.compare_gw_seeds(valid, draws)
    assert audit["budget"] == n // 10 and audit["sampled_id"] is None
    np.testing.assert_array_equal(audit["missed_ids"], [n - 1])
    np.testing.assert_array_equal(audit["exhaustive_ids"], [n - 1])
    if n == 10001:
        assert int(9999 / 10000 * n) < n - 1
    if n == 10:
        assert ml.compare_gw_seeds(valid, [19999])["sampled_id"] == 9
    with pytest.raises(ml.MarginLineError):
        ml.compare_gw_seeds(np.zeros(n, bool), draws)
    with pytest.raises(ml.MarginLineError):
        ml.compare_gw_seeds([], [])


def test_whole_triangle_sign_at_bit_word_boundary():
    f = np.array([[0, 31, 32], [0, 32, 33], [0, 31, 33], [0, 1, 2]])
    s = np.zeros(34)
    s[0], s[31], s[32], s[33] = -1., -0., 0., np.nextafter(0., 1.)
    np.testing.assert_array_equal(ml.inside_cell_ids(f, s), [0, 3])
    s[31], s[33] = s[33], 0
    np.testing.assert_array_equal(ml.inside_cell_ids(f, s), [1, 3])
    for scalar in (np.inf, -np.inf, np.nan):
        s[31] = scalar
        with pytest.raises(ml.MarginLineError):
            ml.inside_cell_ids(f, s)
    for bad in ([[0, -1, 2]], [[0, 34, 2]], [[0., 1., 2.]]):
        with pytest.raises(ml.MarginLineError):
            ml.inside_cell_ids(bad, np.zeros(34))


def test_intersection_topology_is_independent_of_inside_cells():
    p = np.array([[0, 0, 0], [3, 0, 0], [3, 3, 0], [0, 3, 0], [0, 1e-10, 0]], float)
    v = np.vstack((p, p[:4] * .5 + [.5, .5, 0]))
    ring = _edges([0, 1, 2, 3])
    np.testing.assert_array_equal(ml.intersection_loop(v, ring[[0, 3, 1, 2]], axis=Z), [0, 1, 2, 3])
    bad = [[], ring[:-1], np.vstack((ring[:3], [3, 4])), np.vstack((ring, _edges([5, 6, 7, 8]))),
           np.vstack((ring, [0, 2])), _edges([0, 1, 3, 2]), np.vstack((ring, [1, 0])), [[-1, 0]]]
    for edges in bad:
        with pytest.raises(ml.MarginLineError):
            ml.intersection_loop(v, edges, axis=Z)


def test_slicer_select_edges_and_clean_on_close_sheets():
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy
    from ivn.sdf_vtk import build_polydata

    v, f = _grid()
    vv, ff = np.vstack((v, v + [0, 0, 1e-7])), np.vstack((f, f + len(v)))
    anchors = [10, 16, 34, 31, 67, 64]
    poly = build_polydata(vv, ff)
    samples = vtk.vtkPoints()
    for p in vv[anchors]:
        samples.InsertNextPoint(p)
    select = vtk.vtkSelectPolyData()
    select.SetInputData(poly)
    select.SetLoop(samples)
    select.GenerateSelectionScalarsOn()
    select.SetSelectionModeToSmallestRegion()
    select.Update()
    curve = select.GetSelectionEdges()
    assert curve.GetNumberOfLines() == 1
    vtk_ids = vtk_to_numpy(curve.GetLines().GetConnectivityArray())
    assert vtk_ids[0] == vtk_ids[-1]
    for mode in ("gaussian", "greedy"):
        ring, _ = ml.project_selection_loop(vv, ff, anchors, axis=Z, mode=mode)
        np.testing.assert_array_equal(ring, vtk_ids[:-1])

    # An explicit adversarial merge demonstrates why an old ID is not evidence
    # that a post-clean mesh still has the same topology.
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(poly)
    clean.ToleranceIsAbsoluteOn()
    for tol, n in ((0., 162), (1e-6, 81)):
        clean.SetAbsoluteTolerance(tol)
        clean.Update()
        assert clean.GetOutput().GetNumberOfPoints() == n
