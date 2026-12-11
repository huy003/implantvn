"""A11-07: đóng lưới IOS hở (ivn.ios_close) — đáp án giải tích (bán cầu hở, ống hở), fail closed, preset, VTK (skip nếu không có)."""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from ivn import ios_close as ic
from ivn.mesh_offset import validate_closed_mesh


def hemisphere(R=10.0, n_lat=24, n_lon=48):
    """Bán cầu z>=0 hở ở mặt phẳng z=0, pháp tuyến ra ngoài."""
    V = [[0.0, 0.0, R]]
    for j in range(1, n_lat + 1):
        th = (math.pi / 2) * j / n_lat
        for i in range(n_lon):
            ph = 2 * math.pi * i / n_lon
            V.append([R * math.sin(th) * math.cos(ph), R * math.sin(th) * math.sin(ph), R * math.cos(th)])
    ring = lambda j: 1 + (j - 1) * n_lon
    F = [[0, ring(1) + i, ring(1) + (i + 1) % n_lon] for i in range(n_lon)]
    for j in range(1, n_lat):
        for i in range(n_lon):
            i2 = (i + 1) % n_lon
            p, q, s, t = ring(j) + i, ring(j + 1) + i, ring(j + 1) + i2, ring(j) + i2
            F += [[p, q, s], [p, s, t]]
    return np.asarray(V), np.asarray(F, dtype=np.int64)


def open_tube(r=5.0, h=20.0, n=48, rows=8):
    V = []
    for k in range(rows + 1):
        z = h * k / rows
        for i in range(n):
            ph = 2 * math.pi * i / n
            V.append([r * math.cos(ph), r * math.sin(ph), z])
    F = []
    for k in range(rows):
        for i in range(n):
            i2 = (i + 1) % n
            p, q, s, t = k * n + i, k * n + i2, (k + 1) * n + i2, (k + 1) * n + i
            F += [[p, q, s], [p, s, t]]
    return np.asarray(V), np.asarray(F, dtype=np.int64)


def P(**kw):
    base = dict(max_hole_diameter_mm=30.0, base_extrusion_depth_mm=4.0, max_base_loops=1, max_filled_area_fraction=5.0,
                min_component_faces=0, backend="numpy", preset_source="test_only")
    base.update(kw)
    return ic.IOSCloseParams(**base)


def _euler_closed(f):
    nv = np.unique(f).shape[0]
    return nv - 3 * f.shape[0] // 2 + f.shape[0]


def test_hemisphere_small_hole_closed_chi2_volume():
    R = 10.0
    V, F = hemisphere(R)
    v, f, rep = ic.close_open_scan(V, F, params=P())
    assert rep.status == "ESTIMATED" and rep.requires_doctor_confirmation is True
    assert rep.n_boundary_loops == 1 and rep.n_small_loops_filled == 1 and rep.n_base_loops_extruded == 0
    assert rep.euler_characteristic == 2 == _euler_closed(f)
    vol_exact = 2.0 / 3.0 * math.pi * R ** 3
    assert abs(rep.signed_volume_mm3 - vol_exact) / vol_exact < 0.02
    # cắt phẳng z=0 qua gốc => đóng nắp không đổi thể tích: bằng thể tích có dấu của mặt hở
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    assert rep.signed_volume_mm3 == pytest.approx(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0, rel=1e-9)
    # diện tích vá = đa giác đều n=48 cạnh bán kính R
    assert rep.filled_area_mm2 == pytest.approx(0.5 * 48 * R * R * math.sin(2 * math.pi / 48), rel=1e-9)
    assert rep.max_hole_perimeter_mm == pytest.approx(48 * 2 * R * math.sin(math.pi / 48), rel=1e-9)
    validate_closed_mesh(v, f)  # CAD (offset) chấp nhận


def test_hemisphere_base_extrusion_volume():
    R, depth, n = 10.0, 4.0, 48
    V, F = hemisphere(R, n_lon=n)
    v, f, rep = ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=5.0, base_extrusion_depth_mm=depth))
    assert rep.n_base_loops_extruded == 1 and rep.n_small_loops_filled == 0
    assert rep.euler_characteristic == 2
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    hemi = np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0
    poly = 0.5 * n * R * R * math.sin(2 * math.pi / n)
    assert rep.signed_volume_mm3 == pytest.approx(hemi + poly * depth, rel=1e-9)
    assert rep.method.endswith("base_extrusion_cap")
    validate_closed_mesh(v, f)


def test_open_tube_two_loops_closed():
    r, h, n = 5.0, 20.0, 48
    V, F = open_tube(r, h, n)
    v, f, rep = ic.close_open_scan(V, F, params=P())
    assert rep.n_boundary_loops == 2 and rep.n_small_loops_filled == 2
    assert rep.euler_characteristic == 2
    assert rep.signed_volume_mm3 == pytest.approx(0.5 * n * r * r * math.sin(2 * math.pi / n) * h, rel=1e-9)
    validate_closed_mesh(v, f)


def test_flipped_input_reoriented():
    V, F = hemisphere()
    v, f, rep = ic.close_open_scan(V, F[:, ::-1].copy(), params=P())
    assert rep.flipped_orientation is True and rep.signed_volume_mm3 > 0
    validate_closed_mesh(v, f)


def test_already_closed_passthrough():
    V, F = hemisphere()
    v, f, _ = ic.close_open_scan(V, F, params=P())
    v2, f2, rep = ic.close_open_scan(v, f, params=P())
    assert rep.n_boundary_loops == 0 and rep.filled_area_mm2 == 0.0 and f2.shape == f.shape


def test_fail_closed_cases():
    V, F = hemisphere()
    with pytest.raises(ic.IOSCloseError, match="max_filled_area_fraction"):
        ic.close_open_scan(V, F, params=P(max_filled_area_fraction=1e-4))
    with pytest.raises(ic.IOSCloseError, match="base_extrusion_depth_mm"):
        ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=5.0, base_extrusion_depth_mm=None))
    with pytest.raises(ic.IOSCloseError, match="vòng biên lớn"):
        ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=5.0, max_base_loops=0))
    Vn = V.copy()
    Vn[3, 0] = np.nan
    with pytest.raises(ic.IOSCloseError, match="NaN"):
        ic.close_open_scan(Vn, F, params=P())
    Fd = np.vstack([F, F[:1]])  # cạnh có hướng lặp
    with pytest.raises(ic.IOSCloseError, match="đa tạp|định hướng"):
        ic.close_open_scan(V, Fd, params=P())
    with pytest.raises(ic.IOSCloseError):
        ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=-1.0))
    with pytest.raises(ic.IOSCloseError):
        ic.close_open_scan(V, F, params=P(backend="magic"))
    with pytest.raises(ic.IOSCloseError):
        ic.close_open_scan(V, F, params=dataclasses.replace(P(), requires_doctor_confirmation=False))


def test_component_filter_drops_islands():
    V, F = hemisphere()
    Vt = V[:3] * 0.01 + np.array([100.0, 0.0, 0.0])
    V2 = np.vstack([V, Vt + np.array([[0, 0, 0], [0.001, 0, 0], [0, 0.001, 0]])])
    F2 = np.vstack([F, [[len(V), len(V) + 1, len(V) + 2]]])
    v, f, rep = ic.close_open_scan(V2, F2, params=P(min_component_faces=10))
    assert rep.n_components_dropped == 1 and rep.euler_characteristic == 2


def test_preset_file_labelled():
    path = ic.default_preset_path()
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["requires_doctor_confirmation"] is True and d["preset_source"]
    p = ic.load_preset(path)
    assert p.requires_doctor_confirmation is True
    bad = dict(d)
    bad.pop("max_filled_area_fraction")
    with pytest.raises(ic.IOSCloseError, match="thiếu"):
        ic.params_from_dict(bad)
    bad = dict(d, requires_doctor_confirmation=False)
    with pytest.raises(ic.IOSCloseError):
        ic.params_from_dict(bad)


@pytest.mark.skipif(not ic.vtk_available(), reason="VTK không có (chỉ chạy trong Slicer)")
def test_vtk_backend_matches_numpy():
    V, F = hemisphere()
    v, f, rep = ic.close_open_scan(V, F, params=P(backend="vtk"))
    assert rep.backend_used == "vtk" and rep.euler_characteristic == 2
    validate_closed_mesh(v, f)


def test_vtk_backend_requested_but_missing_fails_closed():
    if ic.vtk_available():
        pytest.skip("VTK có sẵn")
    V, F = hemisphere()
    with pytest.raises(ic.IOSCloseError, match="VTK"):
        ic.close_open_scan(V, F, params=P(backend="vtk"))
