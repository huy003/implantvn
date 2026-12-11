"""P-02 / D03 - backend iso-surface: nhãn provenance, lỗi khi thiếu VTK, đáp án giải tích. Nhánh VTK tự bỏ qua khi
không có ``vtk`` (``.venv``); chạy đầy đủ bằng Python của Slicer (``scripts/vtk_iso_check.py`` cho benchmark)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn import mesh_offset as mo
from ivn.mesh_offset import MeshOffsetError, iso_surface, iso_surface_closed, offset_mesh, vtk_available
from tests.test_mesh_offset import icosphere

needs_vtk = pytest.mark.skipif(not vtk_available(), reason="vtk không có (chạy bằng Python của Slicer)")


def _sphere_phi(n=40, s=0.5, r=6.0, c=10.0):
    ax = np.arange(n) * s
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    return (np.sqrt((X - c) ** 2 + (Y - c) ** 2 + (Z - c) ** 2) - r).astype(np.float32)


def _vol(V, F):
    return float(np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) / 6.0)


def test_marching_tets_explicit_always_works_and_is_labelled():
    r = iso_surface(_sphere_phi(), 0.5, (0, 0, 0), method="marching_tets")
    assert r.method == "marching_tets" and r.is_closed and r.euler == 2
    assert abs(_vol(r.vertices, r.faces) - 4 / 3 * math.pi * 216) / (4 / 3 * math.pi * 216) < 0.01


def test_bad_method_rejected():
    with pytest.raises(MeshOffsetError):
        iso_surface(_sphere_phi(), 0.5, (0, 0, 0), method="marching_cubes")


def test_default_provenance_matches_vtk_availability():
    r = iso_surface(_sphere_phi(), 0.5, (0, 0, 0))
    assert r.method == ("flying_edges" if vtk_available() else "marching_tets")
    assert iso_surface_closed(_sphere_phi(), 0.5, (0, 0, 0))[2] is True


def test_explicit_flying_edges_without_vtk_raises(monkeypatch):
    monkeypatch.setattr(mo, "_vtk_modules", lambda: None)
    with pytest.raises(MeshOffsetError, match="vtk"):
        iso_surface(_sphere_phi(), 0.5, (0, 0, 0), method="flying_edges")
    r = iso_surface(_sphere_phi(), 0.5, (0, 0, 0))  # mặc định: rơi về marching tets, có nhãn
    assert r.method == "marching_tets"


def test_default_fallback_is_logged(monkeypatch, caplog):
    monkeypatch.setattr(mo, "_vtk_modules", lambda: None)
    monkeypatch.setattr(mo, "_WARNED_NO_VTK", False)
    with caplog.at_level("WARNING", logger="ivn.mesh_offset"):
        iso_surface(_sphere_phi(), 0.5, (0, 0, 0))
    assert any("marching_tets" in m for m in caplog.messages)


def test_offset_mesh_carries_provenance_and_border_rejected():
    V, F = icosphere(5.0, 2)
    r = offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.4, iso_method="marching_tets")
    assert r.iso_method == "marching_tets" and r.is_closed
    phi = _sphere_phi(n=24, s=1.0, r=20.0, c=12.0)  # mặt vượt lưới -> hở -> từ chối
    with pytest.raises(MeshOffsetError):
        iso_surface(phi, 1.0, (0, 0, 0), method="marching_tets")


@needs_vtk
def test_flying_edges_sphere_analytic():
    r = iso_surface(_sphere_phi(), 0.5, (3.0, -2.0, 1.0), method="flying_edges")
    assert r.method == "flying_edges" and r.is_closed and r.euler == 2
    V = r.vertices - np.array([3.0, -2.0, 1.0]) - 10.0
    dev = np.abs(np.linalg.norm(V, axis=1) - 6.0)
    assert dev.max() < 0.5 * math.sqrt(3) / 2 * 0.5 * 0.5  # nội suy tuyến tính trên SDF chính xác: sai số << spacing
    assert _vol(r.vertices, r.faces) > 0  # pháp tuyến ra ngoài
    assert abs(_vol(r.vertices, r.faces) - 4 / 3 * math.pi * 216) / (4 / 3 * math.pi * 216) < 0.01


@needs_vtk
def test_flying_edges_axis_orientation_and_origin():
    """Hộp phi = max(|x-cx|-a, |y-cy|-b, |z-cz|-c) với a,b,c khác nhau: bbox mesh phải trùng đúng trục (không hoán x/z)."""
    n, s = 40, 0.5
    ax = np.arange(n) * s
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    phi = np.maximum.reduce([np.abs(X - 7) - 2.0, np.abs(Y - 9) - 3.0, np.abs(Z - 11) - 4.0]).astype(np.float32)
    org = np.array([100.0, -50.0, 20.0])
    r = iso_surface(phi, s, org, method="flying_edges")
    lo, hi = r.vertices.min(axis=0) - org, r.vertices.max(axis=0) - org
    assert np.allclose(lo, [5, 6, 7], atol=1e-4) and np.allclose(hi, [9, 12, 15], atol=1e-4)
    # phi không phải SDF: cạnh/góc hộp bị vát bởi nội suy tuyến tính -> thể tích thấp hơn 192 chút
    assert r.is_closed and 0.92 * 192 < _vol(r.vertices, r.faces) < 192.0 + 1e-3


@needs_vtk
def test_flying_edges_offset_mesh_matches_tets_within_bound():
    V, F = icosphere(5.0, 2)
    a = offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.4, iso_method="flying_edges")
    b = offset_mesh(V, F, offset_mm=1.0, spacing_mm=0.4, iso_method="marching_tets")
    assert a.iso_method == "flying_edges" and a.is_closed and a.signed_volume_mm3 > 0
    assert a.faces.shape[0] < b.faces.shape[0]  # FlyingEdges ~ 1/3 số mặt của marching tets
    assert abs(a.signed_volume_mm3 - b.signed_volume_mm3) / b.signed_volume_mm3 < 0.01
    assert a.max_vertex_phi_error_mm <= a.vertex_phi_error_bound_mm
