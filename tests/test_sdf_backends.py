"""A11-08 - backend SDF (numpy / vtk_band / vtk_full): đáp án giải tích, dấu = số quấn, mesh hở bị từ chối, nhãn provenance,
mặt nạ dải là siêu tập an toàn. Nhánh VTK tự bỏ qua khi không có ``vtk`` (``.venv``); chạy đầy đủ bằng Python của Slicer."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn import mesh_offset as mo
from ivn import sdf_vtk
from ivn.mesh_offset import (MeshOffsetError, offset_mesh, resolve_sdf_backend, signed_distance_grid,
                             unsigned_distance_grid)
from tests.test_mesh_offset import box, icosphere, sdf_box

needs_vtk = pytest.mark.skipif(not sdf_vtk.available(), reason="vtk không có (chạy bằng Python của Slicer)")


def _grid(lo, hi, s):
    lo = np.asarray(lo, float)
    shape = tuple(int(x) for x in np.ceil((np.asarray(hi, float) - lo) / s) + 1)
    ax = [lo[i] + s * np.arange(shape[i]) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    return lo, shape, np.stack([X, Y, Z], axis=-1)


def torus(R, r, n_major, n_minor):
    u = np.linspace(0, 2 * np.pi, n_major, endpoint=False)
    v = np.linspace(0, 2 * np.pi, n_minor, endpoint=False)
    U, W = np.meshgrid(u, v, indexing="ij")
    X = (R + r * np.cos(W)) * np.cos(U)
    Y = (R + r * np.cos(W)) * np.sin(U)
    Z = r * np.sin(W)
    V = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    idx = np.arange(n_major * n_minor).reshape(n_major, n_minor)
    a, b = idx, np.roll(idx, -1, axis=0)
    c, d = np.roll(idx, -1, axis=1), np.roll(np.roll(idx, -1, axis=0), -1, axis=1)
    F = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
    if np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) < 0:
        F = F[:, ::-1].copy()
    return V, F


# ------------------------------------------------------------------ không cần VTK
def test_backend_resolution_and_labels(monkeypatch):
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    assert resolve_sdf_backend("numpy") == "numpy"
    with pytest.raises(MeshOffsetError, match="không hợp lệ"):
        resolve_sdf_backend("magic")
    monkeypatch.setattr(sdf_vtk, "available", lambda: False)
    monkeypatch.setattr(mo, "_WARNED_NO_VTK_SDF", False)
    assert resolve_sdf_backend(None) == "numpy" and resolve_sdf_backend("auto") == "numpy"  # nhãn, không im lặng
    for b in ("vtk_band", "vtk_full"):
        with pytest.raises(MeshOffsetError, match="vtk"):
            resolve_sdf_backend(b)
    V, F = icosphere(3.0, 2)
    g = signed_distance_grid(V, F, origin=(-4, -4, -4), shape=(21, 21, 21), spacing_mm=0.4, band_mm=1.0)
    assert g.backend == "numpy"
    r = offset_mesh(V, F, offset_mm=0.5, spacing_mm=0.4, iso_method="marching_tets")
    assert r.sdf_backend == "numpy"


def test_numpy_box_analytic_and_open_mesh_rejected():
    V, F = box((2.0, 3.0, 4.0))
    s, w = 0.25, 1.0
    lo, shape, P = _grid((-4, -5, -6), (4, 5, 6), s)
    g = signed_distance_grid(V, F, origin=lo, shape=shape, spacing_mm=s, band_mm=w, backend="numpy")
    exact = sdf_box(P.reshape(-1, 3), (2.0, 3.0, 4.0)).reshape(shape)
    m = np.abs(exact) < w - 1e-3
    assert m.sum() > 1000
    assert np.abs(g.phi[m] - exact[m]).max() <= 1e-6
    with pytest.raises(MeshOffsetError):
        signed_distance_grid(V, F[:-1], origin=lo, shape=shape, spacing_mm=s, band_mm=w, backend="numpy")


def test_refine_preserves_surface_and_mask_is_superset():
    V, F = box((6.0, 1.0, 1.0))  # tam giác dài 12 mm
    V2, F2 = sdf_vtk.refine_long_triangles(V, F, 1.0)
    assert F2.shape[0] > F.shape[0]

    def area(v, f):
        return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
    assert area(V2, F2) == pytest.approx(area(V, F), rel=1e-12)
    s, w = 0.3, 1.2
    lo, shape, P = _grid((-9, -4, -4), (9, 4, 4), s)
    mask = sdf_vtk.near_mask(V2, F2, lo, s, shape, w)
    d_true = np.abs(sdf_box(P.reshape(-1, 3), (6.0, 1.0, 1.0)).reshape(shape))
    assert not np.any((d_true <= w) & ~mask)       # nút trong dải luôn nằm trong mặt nạ
    assert mask.sum() < mask.size                  # và mặt nạ thật sự loại nút xa


# ------------------------------------------------------------------ cần VTK
@needs_vtk
@pytest.mark.parametrize("backend", ["vtk_band", "vtk_full"])
def test_box_analytic_1e6(backend):
    h = (2.0, 3.0, 4.0)
    V, F = box(h)
    s, w = 0.25, 1.0
    lo, shape, P = _grid((-4, -5, -6), (4, 5, 6), s)
    g = signed_distance_grid(V, F, origin=lo, shape=shape, spacing_mm=s, band_mm=w, backend=backend)
    assert g.backend == backend
    exact = sdf_box(P.reshape(-1, 3), h).reshape(shape)
    m = np.abs(exact) < w - 1e-3
    assert np.abs(g.phi[m] - exact[m]).max() <= 1e-6
    far = np.abs(exact) > w + 1e-3
    assert np.all(np.abs(g.phi[far]) == pytest.approx(w))
    gn = signed_distance_grid(V, F, origin=lo, shape=shape, spacing_mm=s, band_mm=w, backend="numpy")
    assert g.n_band_voxels == gn.n_band_voxels


@needs_vtk
@pytest.mark.parametrize("backend", ["vtk_band", "vtk_full"])
def test_sphere_backends_agree_with_numpy_and_analytic(backend):
    V, F = icosphere(5.0, 4)
    s, w = 0.3, 1.0
    lo, shape, P = _grid((-7, -7, -7), (7, 7, 7), s)
    kw = dict(origin=lo, shape=shape, spacing_mm=s, band_mm=w)
    gn = signed_distance_grid(V, F, backend="numpy", **kw)
    g = signed_distance_grid(V, F, backend=backend, **kw)
    m = (np.abs(gn.phi) < w) | (np.abs(g.phi) < w)
    assert np.abs(g.phi[m] - gn.phi[m]).max() <= 1e-6              # cùng khoảng cách chính xác tới mesh
    assert np.array_equal(g.phi < 0, gn.phi < 0)                   # dấu giống hệt (số quấn) trên MỌI nút
    exact = np.linalg.norm(P, axis=-1) - 5.0
    mm = np.abs(exact) < w - 0.05
    assert np.abs(g.phi[mm] - exact[mm]).max() <= 0.02             # icosphere nội tiếp


@needs_vtk
def test_torus_and_thin_wall_sign_equals_winding():
    # torus: dấu so với giải tích (loại nút sát mặt vì mesh nội tiếp) + giống hệt backend numpy
    V, F = torus(4.0, 1.2, 96, 48)
    s, w = 0.3, 0.9
    lo, shape, P = _grid((-6, -6, -2.5), (6, 6, 2.5), s)
    kw = dict(origin=lo, shape=shape, spacing_mm=s, band_mm=w)
    gv = signed_distance_grid(V, F, backend="vtk_band", **kw)
    gn = signed_distance_grid(V, F, backend="numpy", **kw)
    assert np.array_equal(gv.phi < 0, gn.phi < 0)
    q = np.sqrt((np.hypot(P[..., 0], P[..., 1]) - 4.0) ** 2 + P[..., 2] ** 2) - 1.2
    far = np.abs(q) > 0.05
    assert np.array_equal((gv.phi < 0)[far], (q < 0)[far])
    # tường mỏng 0.6 mm (lưới 0.2): hộp dẹt, dấu so với giải tích hộp
    h = (4.0, 4.0, 0.3)
    Vb, Fb = box(h)
    s2 = 0.2
    lo2, shape2, P2 = _grid((-5, -5, -1.5), (5, 5, 1.5), s2)
    kw2 = dict(origin=lo2, shape=shape2, spacing_mm=s2, band_mm=0.6)
    tv = signed_distance_grid(Vb, Fb, backend="vtk_band", **kw2)
    ex = sdf_box(P2.reshape(-1, 3), h).reshape(shape2)
    ok = np.abs(ex) > 1e-6
    assert np.array_equal((tv.phi < 0)[ok], (ex < 0)[ok])
    assert np.abs(tv.phi[np.abs(ex) < 0.6 - 1e-3] - ex[np.abs(ex) < 0.6 - 1e-3]).max() <= 1e-6


@needs_vtk
@pytest.mark.parametrize("backend", ["vtk_band", "vtk_full"])
def test_open_mesh_rejected_like_numpy(backend):
    V, F = box((2.0, 2.0, 2.0))
    kw = dict(origin=(-3, -3, -3), shape=(25, 25, 25), spacing_mm=0.25, band_mm=1.0)
    with pytest.raises(MeshOffsetError):
        signed_distance_grid(V, F[:-1], backend=backend, **kw)
    with pytest.raises(MeshOffsetError):
        signed_distance_grid(V, F[:, ::-1], backend=backend, **kw)  # pháp tuyến hướng vào: thể tích < 0


@needs_vtk
def test_unsigned_grid_open_mesh_and_auto_label(monkeypatch):
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    V, F = box((2.0, 2.0, 2.0))
    Fo = F[:-2]  # mesh hở: unsigned vẫn tính được
    lo, shape, P = _grid((-4, -4, -4), (4, 4, 4), 0.4)
    d, nb, used = unsigned_distance_grid(V, Fo, origin=lo, shape=shape, spacing_mm=0.4, band_mm=1.0)
    assert used == "vtk_full" == resolve_sdf_backend(None, 1000)          # lưới nhỏ: cả lưới
    assert resolve_sdf_backend(None, 10_000_000) == "vtk_band"                # lưới lớn: khối trong dải
    dn, nbn, usedn = unsigned_distance_grid(V, Fo, origin=lo, shape=shape, spacing_mm=0.4, band_mm=1.0, backend="numpy")
    assert usedn == "numpy" and nb == nbn and np.abs(d - dn).max() <= 1e-6


@needs_vtk
def test_offset_mesh_backends_same_result_and_label(monkeypatch):
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    V, F = icosphere(5.0, 3)
    a = offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.4, sdf_backend="numpy", iso_method="marching_tets")
    b = offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.4, iso_method="marching_tets")  # auto
    assert a.sdf_backend == "numpy" and b.sdf_backend == "vtk_full"
    assert b.signed_volume_mm3 == pytest.approx(a.signed_volume_mm3, rel=1e-6)
    assert a.faces.shape == b.faces.shape
