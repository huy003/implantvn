"""K21 - test ivn.margin_line với đáp án giải tích (cầu, trụ có vai/rãnh tự sinh). Synthetic, không dữ liệu thật."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from ivn.margin_line import (
    MarginLineError,
    MarginParams,
    mean_curvature_meyer,
    subdivide_long_edges,
    trace_margin_line,
)
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_qc import MeshError
from tests.margin_line_meshes import (
    icosphere,
    jittered_uv_sphere,
    stump_with_groove,
    stump_with_shoulder,
)


def bsr_params(**kw):
    d = dict(snap_radius_mm=0.25, c_chain=2.875, c_pair=1 / 128, c_single=0.001, used_edge_penalty=100.0,
             subdivision_max_edge_mm=None, h_convention="sum", area_mode="meyer_mixed", cost_model="bsr",
             max_control_distance_mm=0.3, max_faces=3_000_000)
    d.update(kw)
    return MarginParams(**d)


def dc_params(**kw):
    d = dict(snap_radius_mm=0.45, c_chain=0.02, c_pair=0.0, c_single=0.0, used_edge_penalty=1.0,
             subdivision_max_edge_mm=None, h_convention="mean", area_mode="meyer_mixed", cost_model="dentcraft",
             max_control_distance_mm=0.3, max_faces=3_000_000)
    d.update(kw)
    return MarginParams(**d)


def ring_points(r, z, n=4, z_off=0.0):
    a = 2 * math.pi * np.arange(n) / n
    return np.array([[r * math.cos(t), r * math.sin(t), z + z_off] for t in a])


def dist_to_margin(points, r=5.0, z=3.0):
    return np.hypot(np.hypot(points[:, 0], points[:, 1]) - r, points[:, 2] - z)


# ------------------------------------------------------------------ độ cong: đáp án giải tích
@pytest.mark.parametrize("sub,tol", [(2, 5e-3), (3, 2e-3)])
def test_sphere_mean_curvature_is_one_over_r(sub, tol):
    R = 2.5
    V, F = icosphere(R, sub)
    h, area = mean_curvature_meyer(V, F, convention="mean")
    assert np.max(np.abs(h - 1.0 / R)) * R < tol
    assert abs(area.sum() - 4 * math.pi * R * R) / (4 * math.pi * R * R) < 0.02  # đa diện nội tiếp: O(h^2)
    hs, _ = mean_curvature_meyer(V, F, convention="sum")
    assert np.allclose(hs, 2 * h)


def test_sphere_inward_normals_flip_sign_only():
    V, F = icosphere(2.0, 2)
    h, _ = mean_curvature_meyer(V, F)
    h2, _ = mean_curvature_meyer(V, F[:, ::-1].copy())
    assert np.allclose(h2, -h)


def test_obtuse_triangle_mixed_area_vs_bsr_voronoi_only():
    # Tam giác tù tại đỉnh 0: p0=(0,0), p1=(1,0), p2=(-0.2,0.3). Thêm tam giác thứ hai để đỉnh có mặt kề.
    V = np.array([[0, 0, 0], [1, 0, 0], [-0.2, 0.3, 0], [0.4, -0.8, 0.0]], float)
    F = np.array([[0, 1, 2], [0, 3, 1]])
    from ivn.margin_line import _corner_geometry, _vertex_areas

    cot, cross, _ = _corner_geometry(V, F)
    assert cot[0, 0] < 0  # góc tù tại đỉnh 0 của mặt 0
    tri_area = cross[0] / 2
    mixed = _vertex_areas(V, F[:1], cot[:1], cross[:1], "meyer_mixed")
    vor = _vertex_areas(V, F[:1], cot[:1], cross[:1], "bsr_voronoi_only")
    assert mixed[0] == pytest.approx(tri_area / 2)        # góc tù: 1/2 diện tích (Meyer 2003)
    assert mixed[1] == pytest.approx(tri_area / 4) and mixed[2] == pytest.approx(tri_area / 4)
    assert mixed[:3].sum() == pytest.approx(tri_area)     # phân hoạch diện tích
    assert vor[:3].sum() == pytest.approx(tri_area)       # Voronoi có dấu vẫn tổng đúng...
    assert vor.min() < 0                                  # ...nhưng có đỉnh diện tích âm (cot âm)


def test_jittered_sphere_mixed_vs_bsr_voronoi_only_tradeoff():
    """Đo thật (K21): trên cầu lệch ngẫu nhiên nhiều tam giác tù, Voronoi có dấu (BSR) chính xác hơn ở
    trung vị nhưng có đỉnh diện tích <= 0 và sai số cực đoan; mixed luôn dương và sai số tối đa nhỏ hơn."""
    R = 3.0
    V, F = jittered_uv_sphere(R, 16, 32, 0.45, seed=3)
    hm, am = mean_curvature_meyer(V, F, area_mode="meyer_mixed")
    assert np.all(am > 0) and np.all(np.isfinite(hm))
    hv, av = mean_curvature_meyer(V, F, area_mode="bsr_voronoi_only")
    n_bad = int(np.sum(~(av > 0)))
    fin = np.isfinite(hv)
    err_m = np.abs(hm - 1 / R) * R
    err_v = np.abs(hv[fin] - 1 / R) * R
    assert n_bad > 0                       # bản BSR: có đỉnh không xác định (diện tích <= 0)
    assert err_v.max() > 3 * err_m.max()   # và sai số cực đoan lớn hơn mixed nhiều lần
    assert np.median(err_v) < np.median(err_m)  # nhưng chính xác hơn ở trung vị (đã đo; mixed đánh đổi độ chính xác lấy độ bền)


# ------------------------------------------------------------------ bám gờ/rãnh
@pytest.mark.parametrize("model", ["bsr", "dentcraft"])
@pytest.mark.parametrize("h,aligned", [(0.4, False), (0.2, False), (0.2, True)])
def test_path_follows_shoulder_ridge_within_mesh_bound(model, h, aligned):
    V, F = stump_with_shoulder(h, int(round(2 * math.pi * 5 / h)), aligned=aligned)
    p = bsr_params() if model == "bsr" else dc_params()
    cp = ring_points(5.0, 3.0, 4, z_off=0.1)  # click lệch 0.1 mm khỏi gờ
    p = dataclasses.replace(p, max_control_distance_mm=0.5)
    r = trace_margin_line(V, F, cp, p)
    d = dist_to_margin(r.points)
    assert d.max() <= h  # cận: một khoảng lưới (đỉnh gờ rời rạc nằm trong <= h/2; chừa dung sai lát cắt)
    # chiều dài đa giác nội tiếp trên vòng bán kính 5 (chu vi thật 2*pi*5)
    assert 0.97 * 2 * math.pi * 5 < r.length_mm < 1.01 * 2 * math.pi * 5
    assert r.closed and len(set(r.vertex_ids.tolist())) == len(r.vertex_ids)


@pytest.mark.parametrize("model", ["bsr", "dentcraft"])
def test_path_follows_groove(model):
    h = 0.2
    V, F = stump_with_groove(h, int(round(2 * math.pi * 5 / h)), half_width=0.5)
    p = bsr_params() if model == "bsr" else dc_params()
    cp = ring_points(4.5, 3.0, 4)  # đáy rãnh r - depth = 4.5
    r = trace_margin_line(V, F, cp, dataclasses.replace(p, max_control_distance_mm=0.5))
    z = r.points[:, 2]
    assert np.all(np.abs(z - 3.0) <= 0.5 + h)  # nằm trong rãnh (nửa rộng 0.5) cộng một khoảng lưới


def test_noise_still_within_two_mesh_spacings():
    h = 0.2
    V, F = stump_with_shoulder(h, 160, noise=0.01, seed=5)
    r = trace_margin_line(V, F, ring_points(5.0, 3.0), dataclasses.replace(bsr_params(), max_control_distance_mm=0.5))
    assert dist_to_margin(r.points).max() <= 2 * h


def test_snap_moves_offset_click_to_ridge_vertex():
    V, F = stump_with_shoulder(0.1, 320, aligned=True)
    cp = ring_points(5.0, 3.0, 4, z_off=0.15)
    r = trace_margin_line(V, F, cp, bsr_params())
    zs = V[r.snapped_vertex_ids, 2]
    assert np.all(np.abs(zs - 3.0) <= 0.1)  # snap về gờ trong bán kính 0.25


def test_two_and_one_control_points():
    h = 0.2
    V, F = stump_with_shoulder(h, 160)
    cp2 = np.array([[5.0, 0, 3.0], [-5.0, 0, 3.0]])
    p = dataclasses.replace(bsr_params(), max_control_distance_mm=0.5)
    r2 = trace_margin_line(V, F, cp2, p)
    assert dist_to_margin(r2.points).max() <= h
    r1 = trace_margin_line(V, F, cp2[:1], p, axis=[0, 0, 1])
    assert dist_to_margin(r1.points).max() <= h
    with pytest.raises(MarginLineError):
        trace_margin_line(V, F, cp2[:1], p)  # thiếu axis


def test_control_vertex_ids_equivalent_to_points():
    V, F = stump_with_shoulder(0.2, 160, aligned=True)
    cp = ring_points(5.0, 3.0)
    r = trace_margin_line(V, F, cp, bsr_params())
    r2 = trace_margin_line(V, F, None, bsr_params(), control_vertex_ids=r.snapped_vertex_ids)
    assert r2.vertex_ids.tolist() == r.vertex_ids.tolist() or set(r2.vertex_ids) == set(r.vertex_ids)


# ------------------------------------------------------------------ tất định
def test_deterministic_and_provenance():
    V, F = stump_with_shoulder(0.25, 128, noise=0.005, seed=1)
    cp = ring_points(5.0, 3.0)
    p = dataclasses.replace(bsr_params(), max_control_distance_mm=0.5)
    a = trace_margin_line(V, F, cp, p)
    b = trace_margin_line(V.copy(), F.copy(), cp.copy(), p)
    assert a.vertex_ids.tolist() == b.vertex_ids.tolist()
    assert a.length_mm == b.length_mm
    assert a.provenance["input_mesh_sha256"] == b.provenance["input_mesh_sha256"]
    assert a.provenance["not_for_clinical_use"] is True and "KHÔNG phải chạy BlueSky" in a.provenance["method"]
    assert a.to_dict()["closed"] is True


# ------------------------------------------------------------------ subdivision
def test_subdivision_preserves_geometry_and_bounds_edges():
    V, F = stump_with_shoulder(0.4, 64)
    V2, F2, added = subdivide_long_edges(V, F, 0.1, max_faces=5_000_000)
    r0, r2 = mesh_topology_report(V, F), mesh_topology_report(V2, F2)
    assert added > 0 and r2.is_closed_manifold and r2.euler_characteristic == r0.euler_characteristic
    assert r2.surface_area == pytest.approx(r0.surface_area, rel=1e-12)
    assert r2.signed_volume == pytest.approx(r0.signed_volume, rel=1e-10)
    e = np.concatenate([np.linalg.norm(V2[F2[:, i]] - V2[F2[:, (i + 1) % 3]], axis=1) for i in range(3)])
    assert e.max() <= 0.1 + 1e-12
    assert np.array_equal(V2[: len(V)], V)
    with pytest.raises(MarginLineError):
        subdivide_long_edges(V, F, 0.1, max_faces=len(F) + 5)


def test_trace_with_subdivision_runs():
    V, F = stump_with_shoulder(0.3, 100)
    p = dataclasses.replace(bsr_params(), subdivision_max_edge_mm=0.15, max_control_distance_mm=0.5)
    r = trace_margin_line(V, F, ring_points(5.0, 3.0), p)
    assert r.provenance["n_subdivision_vertices_added"] > 0 and r.n_original_vertices == len(V)
    assert dist_to_margin(r.points).max() <= 0.3


# ------------------------------------------------------------------ fail closed
def test_missing_or_bad_params_raise():
    with pytest.raises(TypeError):
        MarginParams()  # không mặc định
    V, F = stump_with_shoulder(0.3, 100)
    cp = ring_points(5.0, 3.0)
    for kw in (dict(snap_radius_mm=0.0), dict(snap_radius_mm=float("nan")), dict(used_edge_penalty=0.5),
               dict(h_convention="x"), dict(cost_model="x"), dict(area_mode="x"), dict(max_faces=0)):
        with pytest.raises(MarginLineError):
            trace_margin_line(V, F, cp, bsr_params(**kw))
    assert issubclass(MarginLineError, MeshError)


def test_point_outside_mesh_and_nan():
    V, F = stump_with_shoulder(0.3, 100)
    cp = ring_points(5.0, 3.0)
    cp[2] = [9.0, 0.0, 3.0]
    with pytest.raises(MarginLineError, match="ngoài mesh"):
        trace_margin_line(V, F, cp, bsr_params())
    cp = ring_points(5.0, 3.0)
    cp[1, 0] = np.nan
    with pytest.raises(MarginLineError):
        trace_margin_line(V, F, cp, bsr_params())
    V2 = V.copy()
    V2[10, 0] = np.nan
    with pytest.raises(MeshError):
        trace_margin_line(V2, F, ring_points(5.0, 3.0), bsr_params())


def test_open_mesh_control_on_boundary_fails_but_open_elsewhere_ok():
    V, F = stump_with_shoulder(0.3, 100)
    # mở đáy: bỏ các mặt chứa đỉnh 0 (cực dưới) -> lỗ ở đáy, xa gờ
    keep = ~np.any(F == 0, axis=1)
    F_open = F[keep]
    r = trace_margin_line(V, F_open, ring_points(5.0, 3.0), dataclasses.replace(bsr_params(), max_control_distance_mm=0.5))
    assert r.provenance["normal_orientation"] == "unverified_open"
    # điểm điều khiển ngay trên vòng biên lỗ -> từ chối
    ring0 = np.unique(F[~keep])
    ring0 = ring0[ring0 != 0]
    with pytest.raises(MarginLineError, match="biên"):
        trace_margin_line(V, F_open, None, bsr_params(), control_vertex_ids=ring0[[0, 10, 20]])


def test_nonmanifold_in_used_component_fails():
    V, F = stump_with_shoulder(0.3, 100)
    # thêm mặt thứ 3 chung một cạnh -> cạnh non-manifold
    V = np.vstack([V, [[0.0, 0.0, 20.0]]])
    F = np.vstack([F, [F[500, 0], F[500, 1], len(V) - 1]])
    with pytest.raises(MarginLineError, match="non-manifold"):
        trace_margin_line(V, F, ring_points(5.0, 3.0), dataclasses.replace(bsr_params(), max_control_distance_mm=0.5))


def test_controls_on_different_components_fail_no_path():
    V1, F1 = stump_with_shoulder(0.3, 100)
    V2, F2 = icosphere(1.0, 2)
    V2 = V2 + [30, 0, 0]
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    cp = np.vstack([ring_points(5.0, 3.0)[:2], [[30.0, 0, 1.0]]])
    with pytest.raises(MarginLineError, match="thành phần"):
        trace_margin_line(V, F, cp, dataclasses.replace(bsr_params(), max_control_distance_mm=0.5))


def test_self_touching_loop_rejected():
    from ivn.margin_line import _build_graph, _validate_loop

    V, F = icosphere(1.0, 2)
    g = _build_graph(V, F)
    nb = g.indices[g.indptr[0] : g.indptr[1]]
    bnd = np.zeros(len(V), dtype=bool)
    with pytest.raises(MarginLineError, match="tự cắt"):
        _validate_loop([0, int(nb[0]), 0, int(nb[1])], g, V, bnd, None, False)
    with pytest.raises(MarginLineError):
        _validate_loop([0, int(nb[0])], g, V, bnd, None, False)


def test_dentcraft_requires_three_points():
    V, F = stump_with_shoulder(0.3, 100)
    with pytest.raises(MarginLineError, match=">= 3"):
        trace_margin_line(V, F, ring_points(5.0, 3.0, 2), dc_params())


def test_bsr_voronoi_only_fails_closed_when_area_not_positive():
    V, F = jittered_uv_sphere(3.0, 14, 28, 0.45, seed=3)
    _, av = mean_curvature_meyer(V, F, area_mode="bsr_voronoi_only")
    if np.all(av > 0):
        pytest.skip("lưới này không có đỉnh diện tích <= 0")
    cp = V[[40, 100, 200]]
    with pytest.raises(MarginLineError, match="độ cong không xác định"):
        trace_margin_line(V, F, cp, bsr_params(area_mode="bsr_voronoi_only", max_control_distance_mm=0.01))
