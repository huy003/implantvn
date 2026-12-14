"""AUDIT-V201: probe đối kháng độc lập cho team/V2-01 (29acadc). CBCT_LPS, mm.

Test thường = tính chất phải giữ. ``xfail(strict=True)`` = phát hiện còn mở trong
docs/audit/AUDIT_V201.md (F1-F4); sửa xong thì gỡ marker.
Oracle khoảng cách dùng số hữu tỉ, không dùng lại công thức của mã đang kiểm.
"""
from fractions import Fraction

import numpy as np
import pytest

from ivn import ios_close, mesh_offset, mesh_ops, mesh_selfint

PARAMS = ios_close.IOSCloseParams(50.0, None, 0, 2.0, 0, "numpy", "audit")


def _rot(rng):
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _euler(a, b, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return (np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
            @ np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]))


def _fr(rows):
    return [[Fraction(float(x)) for x in r] for r in rows]


def _sub(x, y):
    return [a - b for a, b in zip(x, y)]


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def _exact_distance(point, tri):
    p, t = _fr([point])[0], _fr(tri)
    best = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e, d = _sub(t[j], t[i]), _sub(p, t[i])
        length = _dot(e, e)
        s = max(Fraction(0), min(Fraction(1), _dot(d, e) / length)) if length else Fraction(0)
        w = _sub(d, [s * x for x in e])
        best.append(_dot(w, w))
    e, g, h = _sub(t[1], t[0]), _sub(t[2], t[0]), _sub(p, t[0])
    a, b, c = _dot(e, e), _dot(e, g), _dot(g, g)
    den = a * c - b * b
    if den:
        u = (c * _dot(e, h) - b * _dot(g, h)) / den
        v = (a * _dot(g, h) - b * _dot(e, h)) / den
        if u >= 0 and v >= 0 and u + v <= 1:
            w = _sub(h, [u * x + v * y for x, y in zip(e, g)])
            best.append(_dot(w, w))
    return float(min(best)) ** 0.5


def _exact_hit(tri, o, d, lo, hi):
    """Cramer trên số hữu tỉ: o + t d = a + u e + v g."""
    a, b, c = _fr(tri)
    o, d = _fr([o, d])

    def det(x, y, z):
        return (x[0] * (y[1] * z[2] - y[2] * z[1]) - y[0] * (x[1] * z[2] - x[2] * z[1])
                + z[0] * (x[1] * y[2] - x[2] * y[1]))

    e, g, h = _sub(b, a), _sub(c, a), _sub(o, a)
    md = [-x for x in d]
    den = det(e, g, md)
    if not den:
        return False
    u, v, t = det(h, g, md) / den, det(e, h, md) / den, det(e, g, h) / den
    return u >= 0 and v >= 0 and u + v <= 1 and lo <= t <= hi


# --------------------------------------------------------------------------------- R-17-05
@pytest.mark.parametrize("scale,offset", [(1.0, 0.0), (1e-3, 0.0), (1.0, 1e3), (100.0, 1e6)])
def test_r1705_boundary_rays_match_rational_oracle(scale, offset):
    rng = np.random.default_rng(11)
    for it in range(120):
        tri = rng.normal(size=(3, 3)) * scale + offset
        p = (tri[0], (tri[0] + tri[1]) / 2, tri[0] + (tri[1] - tri[0]) * rng.random(), tri.mean(axis=0))[it % 4]
        d = rng.normal(size=3) * scale
        o = (p, p - d, p + d)[it % 3]
        tree = mesh_selfint.TriangleBVH(tri, [[0, 1, 2]])
        for mode, lo, hi in (("line", -np.inf, np.inf), ("ray", 0, np.inf), ("segment", 0, 1)):
            assert bool(tree.intersections(o, d, mode=mode)[0].size) == _exact_hit(tri, o, d, lo, hi)


def test_r1705_multi_leaf_vertex_and_edge_hits_match_exhaustive():
    rng = np.random.default_rng(5)
    n = 7
    x, y = np.sort(rng.random(n)) * 3, np.sort(rng.random(n)) * 3
    v = np.array([[a, b, rng.random()] for b in y for a in x]) + 1e3
    f = []
    for j in range(n - 1):
        for i in range(n - 1):
            k = j * n + i
            f += [[k, k + 1, k + n + 1], [k, k + n + 1, k + n]]
    f = np.array(f)
    tree = mesh_selfint.TriangleBVH(v, f)
    for it in range(40):
        face = f[rng.integers(len(f))]
        p = v[face[0]] if it % 2 else (v[face[0]] + v[face[1]]) / 2
        d = np.array([0.0, 0.0, 3.0]) if it % 5 == 0 else rng.normal(size=3) * 3
        o = p - d if it % 3 else p
        for mode, lo, hi in (("line", -np.inf, np.inf), ("ray", 0, np.inf), ("segment", 0, 1)):
            expected = {i for i in range(len(f)) if _exact_hit(v[f[i]], o, d, lo, hi)}
            assert set(tree.intersections(o, d, mode=mode)[0].tolist()) == expected


# --------------------------------------------------------------------------------- R-19-01
def test_r1901_mixed_good_point_and_segment_faces_both_windings_obtuse():
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0],          # mặt tốt
                  [5, 0, 0], [5, 0, 0], [7, 0, 0],          # A=B!=C
                  [0, 5, 0], [0, 5, 0], [0, 5, 0],          # cả ba cạnh dài 0
                  [0, 0, 9], [10, 0, 9], [5, 1e-7, 9]], float)  # góc tù gần 180 độ
    f = np.arange(12).reshape(-1, 3)
    pts = np.random.default_rng(2).uniform(-2, 11, size=(40, 3))
    truth = np.array([min(_exact_distance(p, v[t]) for t in f) for p in pts])
    for faces in (f, f[:, ::-1], f[:, [1, 2, 0]]):
        np.testing.assert_allclose(mesh_offset.unsigned_distance_to_mesh(v, faces, pts), truth, rtol=1e-9, atol=1e-9)
        assert mesh_offset.min_unsigned_distance_to_mesh(v, faces, pts) == pytest.approx(truth.min())


@pytest.mark.parametrize("api", ["all", "min"])
def test_f1_rotated_collinear_triangle_matches_segment_distance(api):
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        r = _rot(rng)
        tri = np.array([[0, 0, 0], [0.7, 0, 0], [2.3, 0, 0]]) @ r.T
        p = r @ np.array([7.0, 0, 0])
        if api == "all":
            got = mesh_offset.unsigned_distance_to_mesh(tri, [[0, 1, 2]], p[None])[0]
        else:
            got = mesh_offset.min_unsigned_distance_to_mesh(tri, [[0, 1, 2]], p[None])
        worst = max(worst, abs(float(got) - _exact_distance(p, tri)))
    assert worst < 1e-9  # đo được tới 4,7 mm; mã 896f0a3 đạt 3e-15


# --------------------------------------------------------- F2: một mặt suy biến ở xa
def _open_tet_plus_sliver():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [9, 9, 9], [10, 10, 10], [11, 11, 11]], float)
    return v, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [4, 5, 6]])


def test_f2_fill_small_holes_tolerates_unrelated_zero_area_face():
    v, f = _open_tet_plus_sliver()
    r = mesh_ops.fill_small_holes(v, f, max_boundary_edges=3)
    assert [1, 2, 3] in [sorted(x) for x in r.faces[r.new_face_mask].tolist()]


def test_f2_selfint_tolerates_zero_area_face_like_main():
    v, f = _open_tet_plus_sliver()
    assert mesh_selfint.self_intersections(v, f) == (0, 0)


# ------------------------------------------------------ F3/F4: biên có điểm thẳng hàng
RECT = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, .5), (4, 1), (4, 1.5), (4, 2),
        (3, 2), (2, 2), (1, 2), (0, 2), (0, 1.5), (0, 1), (0, .5)]
POSES = [(.3, .5, .7), (.1, .2, .3), (.2, .7, .1), (.5, .5, .5), (0, 0, .3)]


def _prism(xy, height=2.0):
    n = len(xy)
    v = np.array([(x, y, z) for z in (0, height) for x, y in xy], float)
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, j + n), (i, j + n, i + n)]
    return v, np.array(f)


def _assert_closed_prism(v, f, volume):
    r = mesh_ops.mesh_topology_report(v, f)
    assert r.is_closed_manifold and r.n_inconsistent_edges == 0 and r.n_pinch_vertices == 0
    assert r.signed_volume == pytest.approx(volume)
    assert mesh_selfint.self_intersections(v, f)[0] == 0


@pytest.mark.parametrize("pose", POSES)
def test_f3_close_rectangle_with_collinear_rim_points(pose):
    v, f = _prism(RECT)
    out_v, out_f, _ = ios_close.close_open_scan(v @ _euler(*pose).T, f, params=PARAMS)
    _assert_closed_prism(out_v, out_f, 16.0)


@pytest.mark.parametrize("pose", POSES[1:])
def test_f4_dp_fills_rectangle_with_collinear_rim_points(pose):
    v, f = _prism(RECT)
    r = mesh_ops.fill_small_holes(v @ _euler(*pose).T, f, max_boundary_edges=len(RECT))
    assert len(r.filled) == 2
    _assert_closed_prism(r.vertices, r.faces, 16.0)


# --------------------------------------------------------------------- R33-03: giữ được
def _star(n, r0, r1):
    return [((r1 if i % 2 == 0 else r0) * np.cos(np.pi * i / n),
             (r1 if i % 2 == 0 else r0) * np.sin(np.pi * i / n)) for i in range(2 * n)]


SHAPES = {
    "u_narrow": [(0, 0), (3, 0), (3, 5), (1.55, 5), (1.55, .5), (1.45, .5), (1.45, 5), (0, 5)],
    "l_thin": [(0, 0), (6, 0), (6, .05), (.05, .05), (.05, 6), (0, 6)],
    "star5": _star(5, .6, 3),
    "star12": _star(12, .3, 3),
}


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_r3303_concave_caps_close_with_analytic_volume(name):
    xy = SHAPES[name]
    x, y = np.array(xy, float).T
    volume = abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))  # diện tích * cao 2
    v, f = _prism(xy)
    rng = np.random.default_rng(3)
    for _ in range(8):
        w = v @ _rot(rng).T + rng.normal(size=3) * 20
        out_v, out_f, _rep = ios_close.close_open_scan(w, f, params=PARAMS)
        _assert_closed_prism(out_v, out_f, volume)
        r = mesh_ops.fill_small_holes(w, f, max_boundary_edges=len(xy))
        assert len(r.filled) == 2
        _assert_closed_prism(r.vertices, r.faces, volume)
        assert mesh_selfint.self_intersections(out_v, out_f, check_patch=True)[0] == 0


@pytest.mark.parametrize("flip", [False, True])
def test_r3303_two_shells_sharing_two_separate_vertices_rejected(flip):
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    v = np.vstack((octa, octa[:4] * 3))
    outer = np.array([6, 7, 8, 9, 4, 5])[faces]  # chung đúng hai cực, không có cạnh nối
    f = np.vstack((faces, outer[:, ::-1] if flip else outer))
    r = mesh_ops.mesh_topology_report(v, f)
    assert r.n_boundary_edges == r.n_nonmanifold_edges == 0
    assert r.n_pinch_vertices == 2 and not r.is_closed_manifold
    with pytest.raises(mesh_offset.MeshOffsetError, match="đỉnh thắt"):
        mesh_offset.validate_closed_mesh(v, f)
    with pytest.raises(ios_close.IOSCloseError, match="đỉnh thắt"):
        ios_close._validate_closed(v, f)


def test_f2_close_open_scan_keeps_its_error_type_on_zero_area_face():
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 0, 0]], float)
    f = [[0, 2, 4], [4, 2, 1], [1, 0, 4], [0, 1, 3], [0, 3, 2]]  # một lỗ + một mặt thẳng hàng
    with pytest.raises(ios_close.IOSCloseError):
        ios_close.close_open_scan(v, f, params=PARAMS)
