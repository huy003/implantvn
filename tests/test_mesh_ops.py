"""K9 - test ivn.mesh_ops với đáp án giải tích (icosphere tự sinh, octahedron, hộp)."""
from __future__ import annotations

import numpy as np
def icosphere(r=1.0, sub=0):
    t=(1+5**.5)/2
    V=[(-1,t,0),(1,t,0),(-1,-t,0),(1,-t,0),(0,-1,t),(0,1,t),(0,-1,-t),(0,1,-t),(t,0,-1),(t,0,1),(-t,0,-1),(-t,0,1)]
    V=np.array(V,float); V/=np.linalg.norm(V,axis=1)[:,None]
    F=[(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
    F=np.array(F)
    for _ in range(sub):
        cache={}; Vl=list(V); newF=[]
        def mid(a,b):
            k=(min(a,b),max(a,b))
            if k not in cache:
                m=(Vl[a]+Vl[b]); m/=np.linalg.norm(m); cache[k]=len(Vl); Vl.append(m)
            return cache[k]
        for a,b,c in F:
            ab,bc,ca=mid(a,b),mid(b,c),mid(c,a)
            newF+= [(a,ab,ca),(b,bc,ab),(c,ca,bc),(ab,bc,ca)]
        V=np.array(Vl); F=np.array(newF)
    return V*r, F.astype(np.int64)


import math

import pytest

from ivn.mesh_ops import (
    MeshOpsError,
    fill_small_holes,
    mesh_topology_report,
    remove_small_components,
    taubin_smooth,
)
from ivn.mesh_qc import MeshError


def octahedron():
    V = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    return V, F


def sphere_vol(r):
    return 4.0 / 3.0 * math.pi * r ** 3


# ---------- topology ----------
@pytest.mark.parametrize("sub", [0, 1, 2, 3])
def test_icosphere_counts_euler_genus(sub):
    V, F = icosphere(2.0, sub)
    k = 4 ** sub
    r = mesh_topology_report(V, F)
    assert (r.n_vertices, r.n_faces, r.n_edges) == (10 * k + 2, 20 * k, 30 * k)
    assert r.euler_characteristic == 2 and r.genus == 0
    assert r.is_watertight and r.is_oriented and r.is_closed_manifold
    assert r.n_components == 1 and r.n_boundary_edges == 0 and r.boundary_loops == []
    assert r.signed_volume > 0


def test_icosahedron_exact_volume_and_area():
    r_ = 3.0
    V, F = icosphere(r_, 0)
    a = r_ / math.sin(2 * math.pi / 5)  # cạnh = R / sin(2pi/5)
    vol = 5.0 * (3 + math.sqrt(5)) / 12.0 * a ** 3
    rep = mesh_topology_report(V, F)
    assert rep.signed_volume == pytest.approx(vol, rel=1e-12)
    assert rep.surface_area == pytest.approx(5 * math.sqrt(3) * a ** 2, rel=1e-12)


def test_volume_converges_to_sphere():
    errs = []
    for sub in (1, 2, 3, 4):
        V, F = icosphere(1.5, sub)
        errs.append(1 - mesh_topology_report(V, F).signed_volume / sphere_vol(1.5))
    assert errs[0] > errs[1] > errs[2] > errs[3] > 0
    assert errs[3] < 4e-3
    assert errs[2] / errs[3] == pytest.approx(4.0, rel=0.15)  # sai số O(h^2)


def test_inward_orientation_negative_volume():
    V, F = icosphere(1.0, 2)
    r = mesh_topology_report(V, F[:, ::-1].copy())
    assert r.is_oriented and r.signed_volume < 0


def test_torus_genus_one():
    n, m, R, rr = 20, 12, 3.0, 1.0
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = np.linspace(0, 2 * np.pi, m, endpoint=False)
    V = np.array([[(R + rr * np.cos(b)) * np.cos(a), (R + rr * np.cos(b)) * np.sin(a), rr * np.sin(b)] for a in u for b in w])
    idx = lambda i, j: (i % n) * m + (j % m)
    F = []
    for i in range(n):
        for j in range(m):
            F += [[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)], [idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]]
    r = mesh_topology_report(V, np.array(F))
    assert r.is_closed_manifold and r.euler_characteristic == 0 and r.genus == 1
    assert abs(r.signed_volume) == pytest.approx(2 * math.pi ** 2 * R * rr ** 2, rel=0.08)  # lưới thô: đa diện nội tiếp nhỏ hơn torus


def test_nonmanifold_edge_three_faces():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]], float)
    F = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    r = mesh_topology_report(V, F)
    assert r.n_nonmanifold_edges == 1 and r.n_nonmanifold_vertices == 2
    assert r.n_boundary_edges == 6 and not r.is_watertight and r.signed_volume is None
    assert r.n_components == 1


def test_pinch_vertex_two_tetra():
    T = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    Ft = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    V = np.vstack([T, T[1:] * -1.0])  # tetra 2 chạm tetra 1 ở đỉnh 0
    F2 = np.where(Ft == 0, 0, Ft + 3)  # đỉnh 1..3 -> 4..6
    F = np.vstack([Ft, F2])
    r = mesh_topology_report(V, F)
    assert r.is_watertight and r.n_nonmanifold_edges == 0
    assert r.n_nonmanifold_vertices == 1 and not r.is_closed_manifold
    assert r.n_components == 2 and r.genus is None


def test_open_box_boundary_loop_perimeter():
    # hộp đơn vị bỏ 2 tam giác của mặt trên -> một vòng biên chu vi 4
    V = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    full = mesh_topology_report(V, F)
    assert full.is_closed_manifold and full.signed_volume == pytest.approx(1.0)
    r = mesh_topology_report(V, F[:2])  # chỉ mặt đáy
    assert len(r.boundary_loops) == 1 and r.boundary_loops[0].perimeter == pytest.approx(4.0)
    assert r.boundary_loops[0].n_edges == 4 and r.n_boundary_edges == 4


def test_degenerate_and_duplicate_and_unreferenced():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [0, 0, 0], [9, 9, 9]], float)
    F = np.array([[0, 1, 2], [0, 1, 3], [1, 1, 2]])
    r = mesh_topology_report(V, F)
    assert r.n_zero_area_faces == 1  # (0,1,3) thẳng hàng
    assert r.n_index_degenerate_faces == 1
    assert r.n_duplicate_vertices == 1
    assert r.n_unreferenced_vertices == 2  # 4 (trùng) và 5


def test_inconsistent_orientation_detected():
    V, F = icosphere(1.0, 1)
    F = F.copy()
    F[0] = F[0, ::-1]
    r = mesh_topology_report(V, F)
    assert r.n_inconsistent_edges == 3 and not r.is_oriented and r.signed_volume is None


@pytest.mark.parametrize(
    "V,F",
    [
        (np.array([[0, 0, np.nan], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]])),
        (np.array([[0, 0, np.inf], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]])),
        (np.eye(3), np.array([[0, 1, 3]])),
        (np.eye(3), np.array([[0, 1, -1]])),
        (np.eye(3), np.array([[0, 1, 2, 0]])),
        (np.eye(3), np.array([[0.0, 1.0, 2.0]])),
        (np.eye(3), np.zeros((0, 3), dtype=int)),
        (np.zeros((3, 2)), np.array([[0, 1, 2]])),
    ],
)
def test_bad_input_raises(V, F):
    for fn in (
        lambda: mesh_topology_report(V, F),
        lambda: remove_small_components(V, F, min_faces=1),
        lambda: taubin_smooth(V, F, iterations=1, lam=0.5, mu=-0.53),
        lambda: fill_small_holes(V, F, max_boundary_edges=8),
    ):
        with pytest.raises(MeshError):
            fn()


# ---------- components ----------
def test_remove_small_component_exact():
    V1, F1 = icosphere(10.0, 2)
    V2, F2 = icosphere(0.5, 0)
    V2 = V2 + np.array([50.0, 0, 0])
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    assert mesh_topology_report(V, F).n_components == 2
    res = remove_small_components(V, F, min_faces=100)
    assert res.n_components_before == 2 and res.n_components_after == 1
    assert len(res.removed_components) == 1 and res.removed_components[0]["n_faces"] == 20
    assert res.removed_components[0]["centroid"][0] == pytest.approx(50.0)
    assert np.array_equal(res.vertices, V1) and np.array_equal(res.faces, F1)
    assert np.array_equal(res.kept_face_indices, np.arange(len(F1)))
    assert np.all(res.vertex_old_to_new[len(V1):] == -1)
    assert np.array_equal(res.vertices[res.vertex_old_to_new[res.kept_vertex_indices]], V[res.kept_vertex_indices])
    # theo diện tích: mảnh nhỏ diện tích ~ 0.5^2*... < 10 mm2 < cầu lớn
    res2 = remove_small_components(V, F, min_area_mm2=10.0)
    assert np.array_equal(res2.faces, F1)


def test_remove_components_params_required_and_failclosed():
    V, F = icosphere(1.0, 1)
    with pytest.raises(MeshOpsError):
        remove_small_components(V, F)
    with pytest.raises(MeshOpsError):
        remove_small_components(V, F, min_faces=0)
    with pytest.raises(MeshOpsError):
        remove_small_components(V, F, min_area_mm2=float("nan"))
    with pytest.raises(MeshOpsError):  # sẽ bỏ hết
        remove_small_components(V, F, min_faces=10 ** 6)


# ---------- Taubin ----------
def test_taubin_param_validation():
    V, F = icosphere(1.0, 1)
    bad = [
        dict(iterations=0, lam=0.5, mu=-0.53),
        dict(iterations=1, lam=0.6, mu=-0.5),
        dict(iterations=1, lam=0.5, mu=-0.5),
        dict(iterations=1, lam=-0.5, mu=-0.6),
        dict(iterations=1, lam=0.5, mu=0.1),
        dict(iterations=1, lam=float("nan"), mu=-0.6),
    ]
    for kw in bad:
        with pytest.raises(MeshOpsError):
            taubin_smooth(V, F, **kw)
    with pytest.raises(TypeError):
        taubin_smooth(V, F)  # tham số bắt buộc
    r = taubin_smooth(V, F, iterations=1, lam=0.5, mu=-0.53)
    assert r.kpb == pytest.approx(1 / 0.5 + 1 / -0.53)


@pytest.mark.parametrize("weights", ["uniform", "cotangent"])
def test_taubin_octahedron_analytic(weights):
    # Octahedron: L x = -x (cả umbrella lẫn cotangent) -> hệ số mỗi vòng (1-lam)(1-mu)
    V, F = octahedron()
    lam, mu, n = 0.5, -0.53, 4
    r = taubin_smooth(V, F, iterations=n, lam=lam, mu=mu, weights=weights)
    s = ((1 - lam) * (1 - mu)) ** n
    assert np.allclose(r.vertices, V * s, atol=1e-13)
    assert r.max_displacement == pytest.approx(1 - s, rel=1e-12)


def test_taubin_icosahedron_analytic_umbrella():
    # Icosahedron: trung bình 5 láng giềng = x/sqrt(5) -> L x = (1/sqrt5 - 1) x
    V, F = icosphere(1.0, 0)
    lam, mu = 0.4, -0.45
    ev = 1 / math.sqrt(5) - 1
    s = (1 + lam * ev) * (1 + mu * ev)
    r = taubin_smooth(V, F, iterations=1, lam=lam, mu=mu)
    assert np.allclose(r.vertices, V * s, atol=1e-13)


def test_taubin_translation_planar_and_fixed():
    V, F = icosphere(1.0, 2)
    rng = np.random.default_rng(1)
    N = V * (1 + 0.01 * rng.standard_normal(len(V)))[:, None]
    a = taubin_smooth(N, F, iterations=5, lam=0.5, mu=-0.53).vertices
    b = taubin_smooth(N + np.array([5.0, -3, 2]), F, iterations=5, lam=0.5, mu=-0.53).vertices
    assert np.allclose(b - np.array([5.0, -3, 2]), a, atol=1e-12)
    # lưới phẳng có nhiễu z: z giảm, x-y biên cố định giữ nguyên
    g = np.array([[i, j, 0.0] for j in range(8) for i in range(8)])
    Fg = []
    for j in range(7):
        for i in range(7):
            p = j * 8 + i
            Fg += [[p, p + 1, p + 9], [p, p + 9, p + 8]]
    Fg = np.array(Fg)
    gz = g.copy()
    gz[:, 2] = rng.standard_normal(len(g)) * 0.1
    r = taubin_smooth(gz, Fg, iterations=10, lam=0.5, mu=-0.53, fix_boundary=True)
    bnd = (g[:, 0] % 7 == 0) | (g[:, 1] % 7 == 0)
    assert r.n_fixed_vertices == int(bnd.sum())
    assert np.array_equal(r.vertices[bnd], gz[bnd])
    assert np.std(r.vertices[~bnd, 2]) < np.std(gz[~bnd, 2])


def _laplacian_only(V, F, steps, lam):
    from ivn.mesh_ops import _uniform_weights

    W = _uniform_weights(F, len(V))
    inv = 1.0 / np.asarray(W.sum(axis=1)).ravel()
    X = V.copy()
    for _ in range(steps):
        X = X + lam * (inv[:, None] * (W @ X) - X)
    return X


@pytest.mark.parametrize("weights", ["uniform", "cotangent"])
def test_taubin_denoises_without_shrinking(weights):
    r0 = 10.0
    V, F = icosphere(r0, 4)
    rng = np.random.default_rng(7)
    N = V * (1 + 0.01 * rng.standard_normal(len(V)))[:, None]
    dev = lambda X: float(np.sqrt(np.mean((np.linalg.norm(X, axis=1) - r0) ** 2)))
    vol = lambda X: mesh_topology_report(X, F).signed_volume
    res = taubin_smooth(N, F, iterations=10, lam=0.5, mu=-0.53, weights=weights)
    lap = _laplacian_only(N, F, 20, 0.5)  # cùng số bước lọc (2 x 10)
    assert dev(res.vertices) < 0.5 * dev(N)  # giảm nhiễu bán kính
    shrink_t = abs(vol(res.vertices) - vol(N)) / vol(N)
    shrink_l = (vol(N) - vol(lap)) / vol(N)
    assert shrink_l > 0.05  # Laplacian thuần co rõ rệt
    assert shrink_t < 0.2 * shrink_l  # Taubin co ít hơn >5 lần
    assert res.relative_volume_change == pytest.approx((vol(res.vertices) - vol(N)) / vol(N), rel=1e-9)
    assert res.max_displacement >= res.rms_displacement >= 0 and res.max_displacement > 0
    assert np.isfinite(res.mean_displacement) and res.relative_area_change < 0


def test_taubin_cotangent_degenerate_raises():
    V = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    with pytest.raises(MeshOpsError):
        taubin_smooth(V, F, iterations=1, lam=0.5, mu=-0.53, weights="cotangent")


# ---------- vá lỗ ----------
def test_fill_pentagon_hole_icosahedron_exact():
    r_ = 2.0
    V, F = icosphere(r_, 0)
    # bỏ 5 mặt quanh đỉnh 0
    keep = ~np.any(F == 0, axis=1)
    Fh = F[keep]
    rep = mesh_topology_report(V, Fh)
    a = r_ / math.sin(2 * math.pi / 5)
    assert len(rep.boundary_loops) == 1 and rep.boundary_loops[0].n_edges == 5
    assert rep.boundary_loops[0].perimeter == pytest.approx(5 * a, rel=1e-12)
    res = fill_small_holes(V, Fh, max_boundary_edges=5)
    r2 = mesh_topology_report(res.vertices, res.faces)
    assert len(res.filled) == 1 and not res.skipped
    assert r2.is_closed_manifold and r2.euler_characteristic == 2 and r2.genus == 0
    assert res.new_face_mask.sum() == 3 and not res.new_face_mask[: len(Fh)].any()
    assert r2.signed_volume > 0
    assert r2.signed_volume < mesh_topology_report(V, F).signed_volume  # vá phẳng thay vì cầu


def test_fill_cap_hole_on_sphere():
    r0 = 10.0
    V, F = icosphere(r0, 3)
    cen = V[F].mean(axis=1)
    ang = np.arccos(np.clip(cen[:, 2] / np.linalg.norm(cen, axis=1), -1, 1))
    theta = 0.35
    Fh = F[ang > theta]
    rep = mesh_topology_report(V, Fh)
    assert len(rep.boundary_loops) == 1 and rep.n_components == 1
    lp = rep.boundary_loops[0]
    # biên răng cưa dài hơn đường tròn; so với tổng độ dài cạnh biên tính độc lập
    e = np.vstack([Fh[:, [0, 1]], Fh[:, [1, 2]], Fh[:, [2, 0]]])
    es = np.sort(e, axis=1)
    u, inv, cnt = np.unique(es, axis=0, return_inverse=True, return_counts=True)
    bnd = u[cnt == 1]
    indep = float(np.linalg.norm(V[bnd[:, 0]] - V[bnd[:, 1]], axis=1).sum())
    assert lp.perimeter == pytest.approx(indep, rel=1e-12) and len(bnd) == lp.n_edges
    assert lp.perimeter >= 0.95 * 2 * math.pi * r0 * math.sin(theta)
    full_vol = mesh_topology_report(V, F).signed_volume
    res = fill_small_holes(V, Fh, max_boundary_edges=lp.n_edges)
    r2 = mesh_topology_report(res.vertices, res.faces)
    assert r2.is_closed_manifold and r2.euler_characteristic == 2 and r2.n_boundary_edges == 0
    assert r2.signed_volume == pytest.approx(full_vol, rel=0.01)
    assert res.new_face_mask.sum() == lp.n_edges - 2
    assert np.array_equal(res.faces[: len(Fh)], Fh)


def test_fill_skips_large_loop_and_is_noop_on_closed():
    V, F = icosphere(5.0, 3)
    cen = V[F].mean(axis=1)
    Fh = F[cen[:, 2] < 3.0]
    n = mesh_topology_report(V, Fh).boundary_loops[0].n_edges
    res = fill_small_holes(V, Fh, max_boundary_edges=n - 1)
    assert len(res.filled) == 0 and len(res.skipped) == 1 and "max_boundary_edges" in res.skipped[0]["reason"]
    assert np.array_equal(res.faces, Fh) and not res.new_face_mask.any()
    closed = fill_small_holes(V, F, max_boundary_edges=10)
    assert np.array_equal(closed.faces, F) and closed.filled == [] and closed.skipped == []
    with pytest.raises(MeshOpsError):
        fill_small_holes(V, F, max_boundary_edges=2)
    with pytest.raises(TypeError):
        fill_small_holes(V, F)


def test_fill_multiple_holes():
    V, F = icosphere(1.0, 2)
    drop = np.any(F == 0, axis=1) | np.any(F == 11, axis=1)
    Fh = F[~drop]
    assert len(mesh_topology_report(V, Fh).boundary_loops) == 2
    res = fill_small_holes(V, Fh, max_boundary_edges=8)
    assert len(res.filled) == 2
    assert mesh_topology_report(res.vertices, res.faces).is_closed_manifold
