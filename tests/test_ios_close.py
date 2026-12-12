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


# ---------------------------------------------------------------------------
# A11-10: nắp cắt tai, kiểm tự cắt, vòng đáy nhăn
# ---------------------------------------------------------------------------
from ivn.mesh_offset import signed_distance_grid  # noqa: E402
from ivn.mesh_selfint import self_intersections  # noqa: E402


def c_polygon(r_in=4.0, r_out=8.0, n=40, gap_deg=60.0):
    """Đa giác hình chữ C (lõm mạnh): cung ngoài đi, cung trong về; trọng tâm đỉnh nằm NGOÀI đa giác."""
    half = math.radians(gap_deg / 2.0)
    ang = np.linspace(half, 2 * math.pi - half, n)
    outer = np.stack([r_out * np.cos(ang), r_out * np.sin(ang)], axis=1)
    inner = np.stack([r_in * np.cos(ang[::-1]), r_in * np.sin(ang[::-1])], axis=1)
    return np.vstack([outer, inner])


def c_tube(h=12.0, wavy=0.0, rows=6):
    """Ống tiết diện chữ C, hở hai đầu (hai vòng biên). ``wavy`` = biên độ sóng của vành dưới (đơn điệu theo trục z)."""
    poly = c_polygon()
    m = len(poly)
    V = []
    for k in range(rows + 1):
        for i in range(m):
            z = h * k / rows
            if k == 0 and wavy:
                z += wavy * math.sin(2.0 * math.atan2(poly[i, 1], poly[i, 0]))
            V.append([poly[i, 0], poly[i, 1], z])
    F = []
    for k in range(rows):
        for i in range(m):
            i2 = (i + 1) % m
            a, b, c, d = k * m + i, k * m + i2, (k + 1) * m + i2, (k + 1) * m + i
            F += [[a, c, b], [a, d, c]]
    return np.asarray(V), np.asarray(F, dtype=np.int64)


def _poly_area(xy):
    return 0.5 * abs(float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])))


def test_triangulate_polygon_concave_area_and_orientation():
    xy = c_polygon()
    for poly in (xy, xy[::-1], xy * np.array([1.0, -1.0])):
        tri = ic.triangulate_polygon(poly)
        assert tri.shape == (len(poly) - 2, 3)
        a = poly[tri]
        cr = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])
        assert abs(0.5 * np.abs(cr).sum() - _poly_area(poly)) < 1e-9       # phủ đúng đa giác, không chồng
        assert np.all(np.sign(cr) == np.sign(cr[0]))                      # cùng chiều (không đảo)


def test_triangulate_polygon_rejects_self_crossing():
    bow = np.array([[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]])      # nơ: tự cắt
    with pytest.raises(ic.IOSCloseError):
        ic.triangulate_polygon(bow)


def test_selfint_detector_analytic():
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [1.5, 1.5, 1.0]], dtype=float)
    assert self_intersections(v, np.array([[0, 1, 2], [3, 4, 5]]))[0] == 1       # xuyên qua
    v2 = v.copy()
    v2[3:, 2] += 5.0
    assert self_intersections(v2, np.array([[0, 1, 2], [3, 4, 5]]))[0] == 0      # tách rời
    assert self_intersections(v, np.array([[0, 1, 2], [0, 3, 4]]))[0] == 0       # chung đỉnh = kề
    V, F = hemisphere()
    assert self_intersections(V, F)[0] == 0


def test_fan_cap_on_c_polygon_self_intersects_but_ear_cap_closes_clean():
    V, F = c_tube()
    # nắp quạt trọng tâm cũ (chứng minh bài toán): đảo chiều/chồng lên mặt ống -> phát hiện được
    loops = ic.boundary_loops(F, len(V))
    assert len(loops) == 2
    base = [lp for lp in loops if V[lp][:, 2].mean() < 6][0]
    vf, ff = ic._fan_fill(V, F, [base])
    assert self_intersections(vf, ff, query=np.arange(len(F), len(ff)))[0] > 0
    # bản mới: kín, không tự cắt, thể tích = diện tích C x (cao + 2 x độ sâu) vì tường thẳng đứng
    v, f, rep = ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=5.0, base_extrusion_depth_mm=3.0, max_base_loops=2))
    assert rep.is_closed and rep.n_base_loops_extruded == 2 and rep.n_self_intersections_added == 0
    assert _euler_closed(f) == 2
    assert abs(rep.signed_volume_mm3 - _poly_area(c_polygon()) * (12.0 + 6.0)) < 1e-6
    assert self_intersections(v, f)[0] == 0
    validate_closed_mesh(v, f)


def test_wavy_rim_closed_mesh_winding_ok_for_guide_sdf():
    V, F = c_tube(wavy=1.5)
    v, f, rep = ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=5.0, base_extrusion_depth_mm=3.0, max_base_loops=2))
    assert rep.n_self_intersections_added == 0 and self_intersections(v, f)[0] == 0
    lo = v.min(axis=0) - 2.0
    shape = tuple(int(x) for x in np.ceil((v.max(axis=0) + 2.0 - lo) / 0.7) + 1)
    g = signed_distance_grid(v, f, origin=lo, shape=shape, spacing_mm=0.7, band_mm=2.0, backend="numpy")  # raise nếu quấn ngoài {0,1}
    assert g.phi.shape == shape


def test_obstructed_base_column_fails_closed_with_explicit_error():
    V, F = c_tube()
    # hộp kín nhỏ nằm ngay trên đường đùn đáy (ngoài ống, dọc trục z phía dưới vành): tường đáy sẽ xuyên hộp
    bx = np.array([[x, y, z] for z in (-2.5, -1.0) for y in (-1.0, 1.0) for x in (-9.0, -7.0)], dtype=float)
    q = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2],
         [1, 3, 7], [1, 7, 5]]
    Vb = np.vstack([V, bx])
    Fb = np.vstack([F, np.asarray(q) + len(V)])
    with pytest.raises(ic.IOSCloseError, match="tự cắt|cắt nhau|không dựng được đáy|không khả thi"):
        ic.close_open_scan(Vb, Fb, params=P(max_hole_diameter_mm=5.0, base_extrusion_depth_mm=3.0, max_base_loops=2))
    # tắt kiểm tra là quyết định tường minh của người gọi (mặc định BẬT, fail closed)
    assert ic.IOSCloseParams.__dataclass_fields__["check_self_intersections"].default is True


# ---------------------------------------------------------------------------
# A11-10 vòng 2: crop_roi (cắt phẳng + nắp phẳng, có lỗ), chẩn đoán cột bị chắn
# ---------------------------------------------------------------------------
def hollow_cylinder(R=8.0, r=4.0, h=12.0, n=48, rows=6):
    """Ống đặc rỗng KÍN (thành ngoài, thành trong hướng vào trục, vành trên, vành dưới), thể tích = pi (R^2-r^2) h."""
    V, F = [], []

    def ring(rad, z):
        i0 = len(V)
        V.extend([[rad * math.cos(2 * math.pi * i / n), rad * math.sin(2 * math.pi * i / n), z] for i in range(n)])
        return i0

    outer = [ring(R, h * k / rows) for k in range(rows + 1)]
    inner = [ring(r, h * k / rows) for k in range(rows + 1)]
    for k in range(rows):
        for i in range(n):
            i2 = (i + 1) % n
            a, b, c, d = outer[k] + i, outer[k] + i2, outer[k + 1] + i2, outer[k + 1] + i
            F += [[a, b, c], [a, c, d]]
            a, b, c, d = inner[k] + i, inner[k] + i2, inner[k + 1] + i2, inner[k + 1] + i
            F += [[a, c, b], [a, d, c]]
    for i in range(n):
        i2 = (i + 1) % n
        o0, o1, i0_, i1 = outer[-1] + i, outer[-1] + i2, inner[-1] + i, inner[-1] + i2
        F += [[o0, o1, i1], [o0, i1, i0_]]          # vành trên, pháp tuyến +z
        o0, o1, i0_, i1 = outer[0] + i, outer[0] + i2, inner[0] + i, inner[0] + i2
        F += [[o0, i1, o1], [o0, i0_, i1]]          # vành dưới, pháp tuyến -z
    return np.asarray(V, dtype=float), np.asarray(F, dtype=np.int64)


def test_crop_roi_hollow_cylinder_cap_with_hole_exact_volume():
    V, F = hollow_cylinder()
    validate_closed_mesh(V, F)
    roi = ic.CropROI(up_lps=(0.0, 0.0, 1.0), depth_mm=6.0)
    v, f, rep = ic.close_open_scan(V, F, params=P(min_component_faces=0), crop_roi=roi)
    assert rep.crop_applied and rep.n_crop_loops_capped == 2 and rep.n_self_intersections_added == 0
    assert abs(rep.crop_plane_height_mm - 6.0) < 1e-9
    # đa giác n=48 cạnh: diện tích vành = (n/2) sin(2pi/n) (R^2 - r^2); thể tích = diện tích x 6
    area = 0.5 * 48 * math.sin(2 * math.pi / 48) * (8.0 ** 2 - 4.0 ** 2)
    assert abs(rep.signed_volume_mm3 - area * 6.0) < 1e-6
    assert _euler_closed(f) == 0          # hình xuyến (vành khuyên)
    assert self_intersections(v, f)[0] == 0


def test_crop_roi_hemisphere_cap_volume_and_validation():
    V, F = hemisphere(R=10.0)
    roi = ic.CropROI(up_lps=(0.0, 0.0, 1.0), depth_mm=4.0)
    v, f, rep = ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=1.0), crop_roi=roi)
    assert rep.crop_applied and rep.is_closed and _euler_closed(f) == 2
    h = 4.0
    assert abs(rep.signed_volume_mm3 - math.pi * h * h * (3 * 10.0 - h) / 3.0) / rep.signed_volume_mm3 < 0.02
    for bad in (dict(up_lps=(0, 0, 0), depth_mm=1.0), dict(up_lps=(0, 0, 1), depth_mm=-1.0),
                dict(up_lps=(0, 0, 1), depth_mm=1.0, points_lps=[[1e6, 1e6, 0]])):
        with pytest.raises(ic.IOSCloseError):
            ic.close_open_scan(V, F, params=P(), crop_roi=ic.CropROI(**bad))


def test_crop_roi_removes_obstructed_base_and_closes():
    """Cùng ca bị chặn (hộp dưới vành) ở test fail-closed: cắt phẳng giữ nửa trên thì đóng được, 0 tự cắt."""
    V, F = c_tube()
    bx = np.array([[x, y, z] for z in (-2.5, -1.0) for y in (-1.0, 1.0) for x in (-9.0, -7.0)], dtype=float)
    q = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2],
         [1, 3, 7], [1, 7, 5]]
    Vb = np.vstack([V, bx])
    Fb = np.vstack([F, np.asarray(q) + len(V)])
    # up = -z (nhai hướng xuống) không áp dụng; giữ nửa z >= 6 (up = +z), vành trên z=12 còn lại được đùn lên trên
    roi = ic.CropROI(up_lps=(0.0, 0.0, 1.0), depth_mm=6.0)
    v, f, rep = ic.close_open_scan(Vb, Fb, params=P(max_hole_diameter_mm=5.0, base_extrusion_depth_mm=3.0,
                                                    max_base_loops=1, min_component_faces=50), crop_roi=roi)
    assert rep.crop_applied and rep.n_self_intersections_added == 0 and rep.is_closed
    assert abs(rep.signed_volume_mm3 - _poly_area(c_polygon()) * (6.0 + 3.0)) < 1e-6


def test_blocked_column_diagnosis_fails_fast_and_helper_counts():
    V, F = c_tube()
    bx = np.array([[x, y, z] for z in (-2.5, -1.0) for y in (-1.0, 1.0) for x in (-9.0, -7.0)], dtype=float)
    q = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2],
         [1, 3, 7], [1, 7, 5]]
    Vb = np.vstack([V, bx])
    Fb = np.vstack([F, np.asarray(q) + len(V)])
    loops = ic.boundary_loops(Fb, len(Vb))
    low = [lp for lp in loops if Vb[lp][:, 2].mean() < 6][0]
    ax = np.array([0.0, 0.0, -1.0])
    a_ = np.array([1.0, 0.0, 0.0])
    b_ = np.cross(ax, a_)
    ob = ic._column_obstruction(Vb, Fb, low, ax, a_, b_)
    blocked = np.isfinite(ob)
    x = Vb[low][:, 0]
    y = Vb[low][:, 1]
    expect = (x >= -9.0) & (x <= -7.0) & (np.abs(y) <= 1.0)       # đúng các đỉnh vành nằm trong chân hộp
    assert blocked.any() and np.array_equal(blocked, expect)
    with pytest.raises(ic.IOSCloseError, match="không khả thi"):
        ic.close_open_scan(Vb, Fb, params=P(max_hole_diameter_mm=5.0, base_extrusion_depth_mm=3.0, max_base_loops=2))


def test_crop_roi_lateral_box_dome_volume_and_bounds():
    """A11-13: hộp bên quanh điểm ROI: vòm cầu R=10 cắt ở z=6 và |x|,|y|<=5 => thể tích = tích phân giải tích số."""
    V, F = hemisphere(R=10.0, n_lat=48, n_lon=96)
    roi = ic.CropROI(up_lps=(0.0, 0.0, 1.0), depth_mm=4.0, points_lps=[[0.0, 0.0, 10.0]], buffer_mm=3.0,
                     lateral_buffer_mm=5.0)
    v, f, rep = ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=1.0), crop_roi=roi)
    assert rep.crop_applied and rep.is_closed and _euler_closed(f) == 2 and rep.n_self_intersections_added == 0
    assert rep.n_crop_loops_capped == 5
    assert np.abs(v[:, :2]).max() <= 5.0 + 1e-9 and v[:, 2].min() >= 6.0 - 1e-9
    g = np.linspace(-5, 5, 2001)
    xx, yy = np.meshgrid((g[1:] + g[:-1]) / 2, (g[1:] + g[:-1]) / 2)
    exact = float(np.sum(np.sqrt(100.0 - xx ** 2 - yy ** 2) - 6.0) * (g[1] - g[0]) ** 2)
    assert abs(rep.signed_volume_mm3 - exact) / exact < 0.01
    with pytest.raises(ic.IOSCloseError):
        ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=1.0),
                           crop_roi=ic.CropROI((0, 0, 1), 4.0, None, 3.0, 5.0))


def test_derive_crop_roi_provenance_and_auto_trigger(monkeypatch, tmp_path):
    from ivn import guide_pipeline as gp
    from ivn import ios_crop

    pre = ios_crop.load_crop_preset()
    assert pre.preset_source == "ivn_default" and pre.requires_doctor_confirmation
    roi = ios_crop.derive_crop_roi((0, 0, -2.0), [[0, 0, 0], [10, 0, 0], [0, 10, 0]], [[3, 3, 0]], preset=pre)
    assert roi.up_lps == (0.0, 0.0, 1.0) and roi.depth_mm == pre.depth_mm and len(roi.points_lps) == 4
    prov = ios_crop.crop_provenance(roi, pre, "t")
    assert prov["status"] == "ESTIMATED" and prov["requires_doctor_confirmation"] is True
    assert "ESTIMATED" in ios_crop.provenance_text(prov)
    with pytest.raises(ic.IOSCloseError):
        ios_crop.derive_crop_roi((0, 0, 0), [[0, 0, 0]] * 3)

    V, F = hemisphere(R=10.0)
    calls = []
    real = ic.close_open_scan

    def fake(Vv, Ff, *, params, crop_roi=None, strict_cut=False):
        calls.append(crop_roi)
        if crop_roi is None:
            raise ic.IOSCloseError("đáy phẳng không khả thi: x")
        return real(Vv, Ff, params=params, crop_roi=crop_roi, strict_cut=strict_cut)

    monkeypatch.setattr(ic, "close_open_scan", fake)
    params = P(max_hole_diameter_mm=1.0, backend="numpy")
    _, _, rep = gp._prepare_scan(V, F, params, None, lambda v_, f_: ([("x@6.3", roi)], lambda r_: ios_crop.crop_provenance(r_, pre, "x")))
    assert calls[0] is None and calls[1] is roi and rep["crop"]["trigger"] == "x" and "no_crop_failure" in rep
    calls.clear()
    with pytest.raises(ic.IOSCloseError):                 # không có auto_crop: fail closed, không tự cắt
        gp._prepare_scan(V, F, params, None, None)
    assert calls == [None]
    other = lambda *a, **k: (_ for _ in ()).throw(ic.IOSCloseError("lý do khác"))
    monkeypatch.setattr(ic, "close_open_scan", other)     # lỗi khác đáy phẳng không kích hoạt crop
    with pytest.raises(ic.IOSCloseError):
        gp._prepare_scan(V, F, params, None, lambda v_, f_: pytest.fail("không được gọi"))


def test_refine_long_interior_edges_keeps_closed_manifold_and_volume():
    """A11-13: nắp phẳng lớn bị chia nhỏ; thể tích/độ kín không đổi; mọi cạnh trong của nắp <= ngưỡng."""
    V, F = hemisphere(R=10.0)
    v, f, rep = ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=1.0),
                                   crop_roi=ic.CropROI((0, 0, 1.0), 4.0))
    assert rep.is_closed and _euler_closed(f) == 2
    cap = np.all(np.abs(v[f][:, :, 2] - 6.0) < 1e-6, axis=1)
    assert cap.any()
    e = np.concatenate([f[cap][:, [0, 1]], f[cap][:, [1, 2]], f[cap][:, [2, 0]]])
    key = np.sort(e, axis=1)
    u, cnt = np.unique(key[:, 0] * v.shape[0] + key[:, 1], return_counts=True)
    inter = set(u[cnt == 2].tolist())
    for k, (a, b) in zip(key[:, 0] * v.shape[0] + key[:, 1], key):
        if int(k) in inter:
            assert np.linalg.norm(v[a] - v[b]) <= ic.CAP_MAX_EDGE_MM + 1e-9
    h = 4.0
    assert abs(rep.signed_volume_mm3 - math.pi * h * h * (3 * 10.0 - h) / 3.0) / rep.signed_volume_mm3 < 0.02
    # đơn vị: tam giác 20x20 lớn chia nhỏ giữ diện tích
    v0 = np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0], [20, 20, 0.0]])
    f0 = np.array([[0, 1, 2], [1, 3, 2]])
    v1, f1 = ic.refine_long_interior_edges(v0, f0, 0, 1.5)
    ar = 0.5 * np.linalg.norm(np.cross(v1[f1[:, 1]] - v1[f1[:, 0]], v1[f1[:, 2]] - v1[f1[:, 0]]), axis=1)
    assert abs(ar.sum() - 400.0) < 1e-9 and np.all(ar > 0)


def test_min_unsigned_distance_equals_full_min_and_analytic_plane():
    """A11-13: cực tiểu chính xác = min(khoảng cách đầy đủ); bề mặt nắp phẳng khổng lồ + điểm ở cách 3 mm."""
    from ivn.mesh_offset import min_unsigned_distance_to_mesh, unsigned_distance_to_mesh
    V, F = hemisphere(R=10.0)
    v, f, _ = ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=1.0), crop_roi=ic.CropROI((0, 0, 1.0), 4.0))
    rng = np.random.default_rng(3)
    pts = rng.uniform(-14, 14, (3000, 3)) + np.array([0, 0, 6.0])
    full = unsigned_distance_to_mesh(v, f, pts).min()
    assert abs(min_unsigned_distance_to_mesh(v, f, pts) - full) < 1e-12
    # điểm (0,0,6-3) dưới nắp phẳng z=6 (R=10, mặt cầu xa): khoảng cách giải tích = 3
    assert abs(min_unsigned_distance_to_mesh(v, f, np.array([[0.0, 0.0, 3.0]])) - 3.0) < 1e-9


# ---------------------------------------------------------------------------
# A11-18: broadphase VTK C++ của kiểm tự cắt = cùng kết quả NumPy (zero false-negative), backend rơi về NumPy khi thiếu VTK
# ---------------------------------------------------------------------------
from ivn import mesh_selfint as _msi  # noqa: E402


def test_selfint_backend_resolution_and_bad_name():
    assert _msi.resolve_backend("numpy") == "numpy"
    assert _msi.resolve_backend("auto") == ("vtk" if _msi.vtk_available() else "numpy")
    with pytest.raises(ValueError):
        _msi.resolve_backend("gpu")
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [1.5, 1.5, 1.0]], dtype=float)
    assert self_intersections(v, np.array([[0, 1, 2], [3, 4, 5]]), backend="numpy")[0] == 1


@pytest.mark.skipif(not _msi.vtk_available(), reason="VTK C++ chỉ có trong runtime Slicer")
def test_selfint_vtk_matches_numpy_analytic_and_query():
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [1.5, 1.5, 1.0]], dtype=float)
    f = np.array([[0, 1, 2], [3, 4, 5]])
    assert self_intersections(v, f, backend="vtk")[0] == 1
    v2 = v.copy()
    v2[3:, 2] += 5.0
    assert self_intersections(v2, f, backend="vtk")[0] == 0
    assert self_intersections(v, np.array([[0, 1, 2], [0, 3, 4]]), backend="vtk")[0] == 0     # chung đỉnh = kề
    V, F = c_tube()
    loops = ic.boundary_loops(F, len(V))
    base = [lp for lp in loops if V[lp][:, 2].mean() < 6][0]
    vf, ff = ic._fan_fill(V, F, [base])
    q = np.arange(len(F), len(ff))
    a = self_intersections(vf, ff, query=q, backend="numpy", return_pairs=True)
    b = self_intersections(vf, ff, query=q, backend="vtk", return_pairs=True)
    assert a[0] > 0 and a[0] == b[0] and np.array_equal(a[2], b[2])
    a = self_intersections(vf, ff, backend="numpy", return_pairs=True)
    b = self_intersections(vf, ff, backend="vtk", return_pairs=True)
    assert a[0] == b[0] and np.array_equal(a[2], b[2])


# ------------------------------------------------------------------ A11-26 (R-07 §2 S-1..S-3): kiểm tự cắt nắp


def _soup(tris):
    v = np.asarray(tris, dtype=float).reshape(-1, 3)
    return v, np.arange(len(v)).reshape(-1, 3)


_QUAD = [[(0, 0, 0), (10, 0, 0), (10, 10, 0)], [(0, 0, 0), (10, 10, 0), (0, 10, 0)]]      # nắp z = 0
_UP = [(np.array([0.0, 0.0, 1.0]), 0.0)]


@pytest.mark.parametrize("off", [1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
def test_a1126_original_piercing_cap_by_tiny_offset_is_counted(off):
    from ivn import ios_close as ic
    pierce = [(2, 1, -off), (4, 1, 2.0), (3, 3, 2.0)]                     # một đỉnh chọc dưới nắp `off`
    v, f = _soup([pierce] + _QUAD)
    assert ic._selfint_new_faces(v, f, 1, 2, _UP, [(1, 3)]) == 1
    assert ic._selfint_new_faces(v, f, 1, 2, _UP) == 1


def test_a1126_preexisting_original_pair_not_counted_as_new():
    from ivn import ios_close as ic
    a = [(20, 0, 0.005), (21, 0, 0.005), (20, 1, 0.005)]
    b = [(20.2, 0.2, 0.001), (20.2, 0.2, 0.012), (20.2, 0.8, 0.012)]      # cắt a, trong 0,012 mm của mặt cắt, xa nắp
    v, f = _soup([a, b] + _QUAD)
    assert ic.self_intersections(v, f, query=np.arange(2), backend="numpy")[0] == 1
    assert ic._selfint_new_faces(v, f, 2, 2, _UP, [(2, 4)]) == 0


@pytest.mark.parametrize("seed", range(20))
def test_a1126_noisy_cap_equals_full_scan_new_pairs(seed):
    from ivn import ios_close as ic
    rng = np.random.default_rng(seed)
    cap = np.array(_QUAD, float)
    cap[..., 2] = rng.uniform(-1e-3, 1e-3) * rng.integers(0, 2, cap.shape[:2])      # đỉnh nắp nhiễu tới 1e-3 mm
    base = rng.uniform((0, 0, 0), (10, 10, 1.0), (30, 1, 3))
    orig = base + rng.uniform(-1.5, 1.5, (30, 3, 3))
    orig[..., 2] = np.abs(orig[..., 2]) - rng.uniform(0, 0.2)
    v, f = _soup(list(orig) + list(cap))
    _, _, pairs = ic.self_intersections(v, f, query=np.arange(30, 32), return_pairs=True, backend="numpy")
    assert ic._selfint_new_faces(v, f, 30, 2, _UP, [(30, 32)]) == len(pairs)


@pytest.mark.parametrize("z,hit", [(0.0, True), (1e-6, True), (1e-4, True), (1e-3, True), (0.01, False)])
def test_a1126_coplanar_layer_over_cap_fails_closed(z, hit):
    from ivn import ios_close as ic
    layer = [(2, 1, z), (6, 1, z), (4, 4, z)]
    v, f = _soup([layer] + _QUAD)
    assert (ic._coplanar_cap_overlap(v, f, [(1, 3)], _UP) is not None) == hit


def test_a1126_coplanar_check_ignores_side_by_side_and_steep_slivers():
    from ivn import ios_close as ic
    beside = [(20, 1, 1e-4), (26, 1, 1e-4), (24, 4, 1e-4)]                # cùng dải cao nhưng không chồng
    sliver = [(2, 1, 0.0), (6, 1, 0.0), (4, 1.0001, 9e-4)]                # mảnh cắt của thành gần dựng đứng
    v, f = _soup([beside, sliver] + _QUAD)
    assert ic._coplanar_cap_overlap(v, f, [(2, 4)], _UP) is None


def test_a1126_overlap_area_analytic():
    from ivn import ios_close as ic
    a = np.array([(0, 0), (4, 0), (0, 4)], float) + 1e5
    b = np.array([(1, 1), (5, 1), (1, 5)], float) + 1e5
    assert ic._overlap_area_2d(a, b) == pytest.approx(2.0, abs=1e-6)          # tam giác (1,1),(3,1),(1,3)
    assert ic._overlap_area_2d(a, b[::-1]) == pytest.approx(2.0, abs=1e-6)
    assert ic._overlap_area_2d(a, a + 10.0) == 0.0


def _three_ring_mesh():
    """Phản ví dụ A11-25 G1: 255 mặt, ba vòng tam giác gần phẳng (z = 5e-7/8e-7/2e-7 mm)."""
    base = np.array([(0, 0), (1, 0), (0, 1)], float)
    base -= base.mean(axis=0)
    v = []
    for scale, z in ((0.60, 5e-7), (0.45, 8e-7), (0.25, 2e-7)):
        v += [(*(p * scale), z) for p in base]
    f = []
    for ring in (0, 3):
        for i in range(3):
            j = (i + 1) % 3
            o0, o1, i0, i1 = ring + i, ring + j, ring + 3 + i, ring + 3 + j
            f += [(o0, o1, i1), (o0, i1, i0)]
    f.append((6, 7, 8))

    def split(face, z=None):
        p = np.mean([v[i] for i in face], axis=0)
        v.append((p[0], p[1], p[2] if z is None else z))
        n = len(v) - 1
        return [(face[0], face[1], n), (face[1], face[2], n), (face[2], face[0], n)]

    k = f.index((0, 1, 4))
    top = split(f.pop(k), z=1.0)
    for _ in range(4):
        top = [s for t in top for s in split(t)]
    f += top
    return np.array(v, float), np.array(f)


def test_a1126_255_face_epsilon_cap_is_rejected():
    from pathlib import Path
    from ivn import ios_close as ic
    v, f = _three_ring_mesh()
    assert len(f) == 255 and len(v) == 130
    preset = ic.load_preset(ic.default_preset_path())
    with pytest.raises(ic.IOSCloseError, match="tự cắt|đồng phẳng"):
        ic.close_open_scan(v, f, params=preset, crop_roi=ic.CropROI(up_lps=(0, 0, 1), depth_mm=1.0), strict_cut=True)
