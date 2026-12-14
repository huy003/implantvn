"""V2-01. Analytic and exhaustive tests in CBCT_LPS, distances in mm."""
from itertools import combinations, permutations

import numpy as np
import pytest

from ivn import frames, ios_close, mesh_offset, mesh_ops, mesh_selfint

BACKENDS = ["numpy", "bvh"] + (["vtk"] if mesh_selfint.vtk_available() else [])


def pose(k):
    m = np.eye(4)
    m[:3, :3] = np.roll(np.eye(3), k, axis=0)
    m[:3, 3] = k * np.array([10, -4, 3])
    frames.assert_rigid(m)
    return m


def test_r19_all_39_permutations_and_poses():
    count = 0
    for xs in ((0, 0, 2), (0, 2, 2), (0, 1, 2), (2, 2, 2)):
        for order in sorted(set(permutations(xs))):
            for k in range(3):
                v = frames.apply(pose(k), np.column_stack((order, np.zeros((3, 2)))))
                p = frames.apply(pose(k), [.5, 1, 0])
                expected = np.sqrt(3.25) if min(xs) == 2 else 1.
                f = [[0, 1, 2]]
                np.testing.assert_allclose(mesh_offset.unsigned_distance_to_mesh(v, f, p), [expected], atol=1e-14)
                assert mesh_offset.min_unsigned_distance_to_mesh(v, f, p) == pytest.approx(expected)
                count += 1
    assert count == 39


def test_r19_rotated_segments_and_resolved_thin_faces():
    rng = np.random.default_rng(201)
    # Random unit directions rotate the x-axis. The closest point beyond
    # the end is always the last vertex, irrespective of permutation.
    u = rng.normal(size=(4096, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    scale = 10.0 ** rng.uniform(-4, 4, size=(len(u), 1))
    a, b, c = np.zeros_like(u), 0.7 * u * scale, 2.3 * u * scale
    for corners in permutations((a, b, c)):
        q = mesh_offset.closest_point_on_triangles(7 * u * scale, *corners)
        np.testing.assert_allclose(q / scale, c / scale, atol=2e-14, rtol=0)

    # Interior projection, separated from all three edges even at aspect 1e10.
    p = np.array([[0.5, 5e-11, 1.]])
    q = mesh_offset.closest_point_on_triangles(p, [[0., 0., 0.]], [[1., 0., 0.]], [[.5, 1e-10, 0.]])
    np.testing.assert_allclose(q, [[.5, 5e-11, 0.]], atol=1e-15, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_float32_collapsed_face_preserves_query_and_pair_ids(backend):
    # Same precision round trip as guide_body._n_self_int. The first face
    # loses its height in float32, while faces 1 and 2 still cross.
    v = np.array([[0., 0., 1.], [1., 0., 1.], [.5, 0., 1. + 1e-9],
                  [0., 0., 0.], [2., 0., 0.], [0., 2., 0.],
                  [.5, .5, -1.], [.5, .5, 1.], [.5, 1., 0.]])
    f = np.arange(9).reshape(-1, 3)
    rounded = v.astype(np.float32).astype(np.float64)
    n, cop, pairs = mesh_selfint.self_intersections(rounded, f, query=[1], return_pairs=True, backend=backend)
    assert (n, cop, pairs.tolist()) == (1, 0, [[1, 2]])
    assert mesh_selfint.self_intersections(rounded, f, query=[0], backend=backend) == (0, 0)
    assert mesh_selfint.self_intersections(v, f[:0], backend=backend) == (0, 0)
    with pytest.raises(mesh_ops.MeshOpsError):
        mesh_ops.fill_small_holes(v, f[:0], max_boundary_edges=3)
    with pytest.raises(ios_close.IOSCloseError):
        ios_close.close_open_scan(v, f[:0], params=ios_close.IOSCloseParams(10., None, 0, 2., 0, "numpy", "test"))


def _distance(point, tri):
    # Independent exhaustive oracle, no Voronoi region classification.
    candidates = list(tri)
    for a, b in combinations(tri, 2):
        e = b - a
        if e @ e:
            t = ((point - a) @ e) / (e @ e)
            if 0 < t < 1:
                candidates.append(a + t * e)
    basis = (tri[1:] - tri[0]).T
    uv, _, rank, _ = np.linalg.lstsq(basis, point - tri[0], rcond=None)
    if rank == 2 and uv.min() >= 0 and uv.sum() <= 1:
        candidates.append(tri[0] + basis @ uv)
    return min(np.linalg.norm(point - x) for x in candidates)


@pytest.mark.parametrize("seed", [7, 18, 37])
def test_mixed_faces_vs_all_vertices_edges_and_planes(seed):
    rng = np.random.default_rng(seed)
    tri = rng.normal(size=(20, 3, 3))
    tri[:6, 1] = tri[:6, 0]
    tri[6:11, 1:] = tri[6:11, :1]
    tri[11] *= 20
    v, f = tri.reshape(-1, 3), np.arange(60).reshape(-1, 3)
    p = np.vstack((rng.normal(size=(25, 3)), tri[0, [0, 2]].mean(axis=0), tri[15].mean(axis=0)))
    truth = [min(_distance(x, t) for t in tri) for x in p]
    for knn in (1, 8):
        got = mesh_offset.unsigned_distance_to_mesh(v, f, p, knn=knn)
        np.testing.assert_allclose(got, truth, rtol=1e-12, atol=1e-13)
        assert mesh_offset.min_unsigned_distance_to_mesh(v, f, p[:25], knn=knn) == pytest.approx(min(truth[:25]))
    with pytest.raises(mesh_offset.MeshOffsetError, match="suy biến"):
        mesh_offset.validate_closed_mesh(v, f)


@pytest.mark.parametrize("k", range(3))
def test_ray_shared_vertex_edge_and_closed_endpoints(k):
    m = pose(k)
    v = frames.apply(m, [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]])
    tree = mesh_selfint.TriangleBVH(v, [[0, 1, 2], [0, 2, 3]])
    d = m[:3, 2]
    for p in (v[0], (v[0] + v[2]) / 2):
        ids, t = tree.intersections(p + d, d, mode="line")
        assert ids.tolist() == [0, 1] and t.tolist() == [-1., -1.]
        assert not tree.intersections(p + d, d)[0].size
        assert not tree.intersections(p - d, .5 * d, mode="segment")[0].size
        for start, expected in ((p - d, 1.), (p, 0.)):
            ids, t = tree.intersections(start, d, mode="segment")
            assert ids.tolist() == [0, 1] and t.tolist() == [expected] * 2
        assert not tree.intersections(p, m[:3, 0], mode="line")[0].size


def _solve(tri, o, d):
    a, b, c = tri
    u, v, t = np.linalg.solve(np.column_stack((b - a, c - a, -d)), o - a)
    if u >= 0 and v >= 0 and u + v <= 1:
        return t
    return None


@pytest.mark.parametrize("seed", [1, 4, 9])
def test_bvh_random_vs_exhaustive_linear_systems(seed):
    rng = np.random.default_rng(seed)
    tri = rng.normal(size=(42, 3, 3))
    v, f = tri.reshape(-1, 3), np.arange(3 * len(tri)).reshape(-1, 3)
    tree = mesh_selfint.TriangleBVH(v, f)
    for o, d in rng.normal(size=(15, 2, 3)):
        all_hits = [(t, i) for i, face in enumerate(tri) if (t := _solve(face, o, d)) is not None]
        for mode, lo, hi in (("line", -np.inf, np.inf), ("ray", 0, np.inf), ("segment", 0, 1)):
            expected = sorted((t, i) for t, i in all_hits if lo <= t <= hi)
            ids, ts = tree.intersections(o, d, mode=mode)
            assert ids.tolist() == [i for t, i in expected]
            np.testing.assert_allclose(ts, [t for t, i in expected], atol=1e-12)

    def pierces(a, b):
        for start, end in combinations(a, 2):
            t = _solve(b, start, end - start)
            if t is not None and 0 < t < 1:
                return True
        return False

    pairs = [(i, j) for i, j in combinations(range(len(tri)), 2)
             if pierces(tri[i], tri[j]) or pierces(tri[j], tri[i])]
    for query in (None, [4, 9, 4], []):
        expected = [(i, j) for i, j in pairs if query is None or i in query or j in query]
        for backend in BACKENDS:
            hits, cop, hp = mesh_selfint.self_intersections(v, f, query=query, backend=backend, return_pairs=True)
            assert (hits, cop) == (len(expected), 0)
            assert hp.tolist() == [list(pair) for pair in expected]


@pytest.mark.parametrize("backend", BACKENDS)
def test_coplanar_overlap_vs_disjoint_aabb_and_touch(backend):
    tri = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    for shift, expected in ((.75, 1), (1. - 1e-10, 1), (1., 0), (1.25, 0)):
        v = np.vstack((tri, tri + [shift, shift, 0]))
        f = [[0, 1, 2], [3, 4, 5]]
        assert mesh_selfint.self_intersections(v, f, backend=backend) == (0, 1)
        assert mesh_selfint.self_intersections(v, f, backend=backend, check_patch=True) == (expected, 1)


def test_invalid_ids_and_vectors_are_rejected():
    v = np.eye(3)
    f = [[0, 1, 2]]
    for bad in (-1, 3, .5, np.nan):
        with pytest.raises(ValueError):
            mesh_selfint.self_intersections(v, [[0, 1, bad]])
        with pytest.raises(ValueError):
            mesh_selfint.self_intersections(v, f, query=[bad])
        for measure in (mesh_offset.unsigned_distance_to_mesh, mesh_offset.min_unsigned_distance_to_mesh):
            with pytest.raises(mesh_offset.MeshOffsetError):
                measure(v, [[0, 1, bad]], v)
    tree = mesh_selfint.TriangleBVH(v, f)
    for d in ([0, 0, 0], [np.inf, 1, 0], [1, 2]):
        with pytest.raises(ValueError):
            tree.intersections(v[0], d)
    for eps in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            mesh_selfint.self_intersections(v, f, eps=eps)


def test_closed_shells_sharing_vertex_fail_both_gates():
    v = np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    tet = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    f = np.vstack((tet, np.where(tet, tet + 3, 0)[:, ::-1]))
    r = mesh_ops.mesh_topology_report(v, f)
    assert r.n_boundary_edges == r.n_nonmanifold_edges == 0
    assert r.n_components == 2 and r.is_watertight and not r.is_closed_manifold
    assert r.to_dict()["n_pinch_vertices"] == r.n_nonmanifold_vertices == 1
    with pytest.raises(mesh_offset.MeshOffsetError, match="đỉnh thắt"):
        mesh_offset.validate_closed_mesh(v, f)
    with pytest.raises(ios_close.IOSCloseError, match="đỉnh thắt"):
        ios_close._validate_closed(v, f)


@pytest.mark.parametrize("k", range(3))
def test_concave_prism_fan_folds_ears_and_dp_close(k):
    xy = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (4, 3), (4, 4), (0, 4)]
    n = len(xy)
    v = frames.apply(pose(k), [(x, y, z) for z in (0, 2) for x, y in xy])
    f = []
    for i in range(n):
        j = (i + 1) % n
        f.extend([(i, j, j + n), (i, j + n, i + n)])
    f = np.asarray(f)
    loops = ios_close.boundary_loops(f, len(v))
    vf, ff = ios_close._fan_fill(v, f, loops)
    assert len(ff) == len(f) + 2 * n
    assert mesh_selfint.self_intersections(vf, ff, check_patch=True)[0] > 0
    params = ios_close.IOSCloseParams(10., None, 0, 2., 0, "numpy", "test")
    ve, fe, _ = ios_close.close_open_scan(v, f, params=params)
    dp = mesh_ops.fill_small_holes(v, f, max_boundary_edges=n)
    for vertices, faces in ((ve, fe), (dp.vertices, dp.faces)):
        assert len(faces) == len(f) + 2 * (n - 2)
        r = mesh_ops.mesh_topology_report(vertices, faces)
        assert r.is_closed_manifold and r.n_inconsistent_edges == 0
        assert r.signed_volume == pytest.approx(20.)
        assert mesh_selfint.self_intersections(vertices, faces, check_patch=True)[0] == 0


def test_float32_crossing_walls_at_simple_rims_are_rejected():
    # Twist two simple pentagonal rims. The caps themselves stay clear,
    # but the side walls cross halfway between the two planes.
    xy = [(0, 0), (2, 0), (3, 2), (1, 3), (-1, 2)]
    v = np.array([(x, y, z) for z, rim in enumerate((xy, xy[2:] + xy[:2]))
                  for x, y in rim], dtype=np.float32)
    f = []
    for i in range(5):
        j = (i + 1) % 5
        f.extend([(i, j, j + 5), (i, j + 5, i + 5)])
    f = np.asarray(f)
    assert mesh_selfint.self_intersections(v, f)[0] > 0
    vf, ff = ios_close._fan_fill(v, f, ios_close.boundary_loops(f, len(v)))
    assert mesh_selfint.self_intersections(vf, ff, query=np.arange(len(f), len(ff)), check_patch=True)[0] == 0
    params = ios_close.IOSCloseParams(10., None, 0, 2., 0, "numpy", "test")
    with pytest.raises(ios_close.IOSCloseError, match="tự cắt"):
        ios_close.close_open_scan(v, f, params=params)


def test_oblique_ray_shared_boundary_across_leaves_and_ulp_limits():
    v = [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]]
    f = [[0, 1, 2], [0, 2, 3]]
    for i in range(32):
        n = len(v)
        v.extend([[i - 16, 0, 5], [i - 15, 0, 5], [i - 16, 1, 5]])
        f.append([n, n + 1, n + 2])
    tree = mesh_selfint.TriangleBVH(v, f)
    d = np.array([15, -12, -22])
    for p in (np.array([0, 0, 0]), np.array([1, 1, 0])):
        ids, t = tree.intersections(p - d, d, mode="segment")
        assert ids.tolist() == [0, 1] and t.tolist() == [1., 1.]
    assert not tree.intersections([1, 1, 1], [0, 0, np.nextafter(-1., 0.)], mode="segment")[0].size
    assert not tree.intersections([1, 1, np.nextafter(0., 1.)], [0, 0, 1], mode="segment")[0].size


def test_giant_face_and_small_faces_no_grid_explosion():
    v = np.array([[0., 0., 0.], [1e4, 0., 0.], [0., 1e4, 0.],
                  [1., 1., -1.], [1., 1., 1.], [1., 2., 0.],
                  [3., 3., 1.], [3., 3., 2.], [3., 4., 1.]])
    f = np.arange(9).reshape(-1, 3)
    for backend in ("numpy", "bvh"):
        n, _, pairs = mesh_selfint.self_intersections(v, f, backend=backend, return_pairs=True)
        assert n == 1 and pairs.tolist() == [[0, 1]]
