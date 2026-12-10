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


def trace(V, F, cp, p, **kw):
    kw.setdefault("axis", [0, 0, 1])
    kw.setdefault("axis_origin", [0, 0, 0])
    return trace_margin_line(V, F, cp, p, **kw)


_EXTRA = dict(min_perimeter_mm=20.0, max_perimeter_mm=45.0, max_angle_excess=0.05, ridge_dev_flag_mm=0.5, max_axial_range_mm=1.5, ridge_sign="abs")


def bsr_params(**kw):
    d = dict(snap_radius_mm=0.25, c_chain=2.875, c_pair=1 / 128, c_single=0.001, used_edge_penalty=100.0,
             subdivision_max_edge_mm=None, h_convention="sum", area_mode="meyer_mixed", cost_model="bsr",
             max_control_distance_mm=0.3, max_faces=3_000_000, **_EXTRA)
    d.update(kw)
    return MarginParams(**d)


def dc_params(**kw):
    d = dict(snap_radius_mm=0.45, c_chain=0.02, c_pair=0.0, c_single=0.0, used_edge_penalty=1.0,
             subdivision_max_edge_mm=None, h_convention="mean", area_mode="meyer_mixed", cost_model="dentcraft",
             max_control_distance_mm=0.3, max_faces=3_000_000, **_EXTRA)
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
    r = trace(V, F, cp, p)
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
    r = trace(V, F, cp, dataclasses.replace(p, max_control_distance_mm=0.5))
    z = r.points[:, 2]
    assert np.all(np.abs(z - 3.0) <= 0.5 + h)  # nằm trong rãnh (nửa rộng 0.5) cộng một khoảng lưới


def test_noise_still_within_two_mesh_spacings():
    h = 0.2
    V, F = stump_with_shoulder(h, 160, noise=0.01, seed=5)
    r = trace(V, F, ring_points(5.0, 3.0), dataclasses.replace(bsr_params(), max_control_distance_mm=0.5))
    assert dist_to_margin(r.points).max() <= 2 * h


def test_snap_moves_offset_click_to_ridge_vertex():
    V, F = stump_with_shoulder(0.1, 320, aligned=True)
    cp = ring_points(5.0, 3.0, 4, z_off=0.15)
    r = trace(V, F, cp, bsr_params())
    zs = V[r.snapped_vertex_ids, 2]
    assert np.all(np.abs(zs - 3.0) <= 0.1)  # snap về gờ trong bán kính 0.25


def test_two_and_one_control_points():
    h = 0.2
    V, F = stump_with_shoulder(h, 160)
    cp2 = np.array([[5.0, 0, 3.0], [-5.0, 0, 3.0]])
    p = dataclasses.replace(bsr_params(), max_control_distance_mm=0.5)
    r2 = trace(V, F, cp2, p)
    assert dist_to_margin(r2.points).max() <= h
    r1 = trace(V, F, cp2[:1], p)
    assert dist_to_margin(r1.points).max() <= h
    with pytest.raises(TypeError):
        trace_margin_line(V, F, cp2[:1], p)  # thiếu axis/axis_origin (bắt buộc)


def test_control_vertex_ids_equivalent_to_points():
    V, F = stump_with_shoulder(0.2, 160, aligned=True)
    cp = ring_points(5.0, 3.0)
    r = trace(V, F, cp, bsr_params())
    r2 = trace(V, F, None, bsr_params(), control_vertex_ids=r.snapped_vertex_ids)
    assert r2.vertex_ids.tolist() == r.vertex_ids.tolist() or set(r2.vertex_ids) == set(r.vertex_ids)


# ------------------------------------------------------------------ tất định
def test_deterministic_and_provenance():
    V, F = stump_with_shoulder(0.25, 128, noise=0.005, seed=1)
    cp = ring_points(5.0, 3.0)
    p = dataclasses.replace(bsr_params(), max_control_distance_mm=0.5)
    a = trace(V, F, cp, p)
    b = trace(V.copy(), F.copy(), cp.copy(), p)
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
    r = trace(V, F, ring_points(5.0, 3.0), p)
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
            trace(V, F, cp, bsr_params(**kw))
    assert issubclass(MarginLineError, MeshError)


def test_point_outside_mesh_and_nan():
    V, F = stump_with_shoulder(0.3, 100)
    cp = ring_points(5.0, 3.0)
    cp[2] = [9.0, 0.0, 3.0]
    with pytest.raises(MarginLineError, match="ngoài mesh"):
        trace(V, F, cp, bsr_params())
    cp = ring_points(5.0, 3.0)
    cp[1, 0] = np.nan
    with pytest.raises(MarginLineError):
        trace(V, F, cp, bsr_params())
    V2 = V.copy()
    V2[10, 0] = np.nan
    with pytest.raises(MeshError):
        trace(V2, F, ring_points(5.0, 3.0), bsr_params())


def test_open_mesh_control_on_boundary_fails_but_open_elsewhere_ok():
    V, F = stump_with_shoulder(0.3, 100)
    # mở đáy: bỏ các mặt chứa đỉnh 0 (cực dưới) -> lỗ ở đáy, xa gờ
    keep = ~np.any(F == 0, axis=1)
    F_open = F[keep]
    r = trace(V, F_open, ring_points(5.0, 3.0), dataclasses.replace(bsr_params(), max_control_distance_mm=0.5), normals_outward=True)
    assert r.provenance["normal_orientation"].startswith("outward")
    # điểm điều khiển ngay trên vòng biên lỗ -> từ chối
    ring0 = np.unique(F[~keep])
    ring0 = ring0[ring0 != 0]
    with pytest.raises(MarginLineError, match="biên"):
        trace(V, F_open, None, bsr_params(), control_vertex_ids=ring0[[0, 10, 20]], normals_outward=True)


def test_nonmanifold_in_used_component_fails():
    V, F = stump_with_shoulder(0.3, 100)
    # thêm mặt thứ 3 chung một cạnh -> cạnh non-manifold
    V = np.vstack([V, [[0.0, 0.0, 20.0]]])
    F = np.vstack([F, [F[500, 0], F[500, 1], len(V) - 1]])
    with pytest.raises(MarginLineError, match="non-manifold"):
        trace(V, F, ring_points(5.0, 3.0), dataclasses.replace(bsr_params(), max_control_distance_mm=0.5))


def test_controls_on_different_components_fail_no_path():
    V1, F1 = stump_with_shoulder(0.3, 100)
    V2, F2 = icosphere(1.0, 2)
    V2 = V2 + [30, 0, 0]
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    cp = np.vstack([ring_points(5.0, 3.0)[:2], [[30.0, 0, 1.0]]])
    with pytest.raises(MarginLineError, match="thành phần"):
        trace(V, F, cp, dataclasses.replace(bsr_params(), max_control_distance_mm=0.5))


def test_self_touching_loop_rejected():
    from ivn.margin_line import _build_graph, _validate_loop

    V, F = icosphere(1.0, 2)
    g = _build_graph(V, F)
    nb = g.indices[g.indptr[0] : g.indptr[1]]
    bnd = np.zeros(len(V), dtype=bool)
    ax, org = np.array([0, 0, 1.0]), np.zeros(3)
    with pytest.raises(MarginLineError, match="tự cắt"):
        _validate_loop([0, int(nb[0]), 0, int(nb[1])], g, V, bnd, ax, org, bsr_params())
    with pytest.raises(MarginLineError):
        _validate_loop([0, int(nb[0])], g, V, bnd, ax, org, bsr_params())


def test_dentcraft_requires_three_points():
    V, F = stump_with_shoulder(0.3, 100)
    with pytest.raises(MarginLineError, match=">= 3"):
        trace(V, F, ring_points(5.0, 3.0, 2), dc_params())


def test_bsr_voronoi_only_fails_closed_when_area_not_positive():
    V, F = jittered_uv_sphere(3.0, 14, 28, 0.45, seed=3)
    _, av = mean_curvature_meyer(V, F, area_mode="bsr_voronoi_only")
    if np.all(av > 0):
        pytest.skip("lưới này không có đỉnh diện tích <= 0")
    cp = V[[40, 100, 200]]
    with pytest.raises(MarginLineError, match="độ cong không xác định"):
        trace(V, F, cp, bsr_params(area_mode="bsr_voronoi_only", max_control_distance_mm=0.01))


# ------------------------------------------------------------------ audit K21R: M1-M3, L1-L3
CP4 = ring_points(5.0, 3.0)
P05 = dict(max_control_distance_mm=0.5)


@pytest.mark.parametrize("model", ["bsr", "dentcraft"])
def test_flipped_faces_give_same_loop_and_are_reoriented(model):
    V, F = stump_with_shoulder(0.2, 160)
    p = dataclasses.replace(bsr_params() if model == "bsr" else dc_params(), **P05)
    a = trace(V, F, CP4, p)
    b = trace(V, F[:, ::-1].copy(), CP4, p)
    assert a.vertex_ids.tolist() == b.vertex_ids.tolist()
    assert "flipped" in b.provenance["normal_orientation"] and "flipped" not in a.provenance["normal_orientation"]
    assert mesh_topology_report(b.V, b.F).signed_volume > 0
    # mesh hở: KHÔNG tự suy hướng (raise); người gọi khẳng định hướng thì lật theo khẳng định
    keep = ~np.any(F == 0, axis=1)
    with pytest.raises(MarginLineError, match="normals_outward"):
        trace(V, F[keep][:, ::-1].copy(), CP4, p)
    c = trace(V, F[keep][:, ::-1].copy(), CP4, p, normals_outward=False)
    assert c.vertex_ids.tolist() == a.vertex_ids.tolist() and "flipped" in c.provenance["normal_orientation"]


def test_wrong_axis_one_point_raises():
    V, F = stump_with_shoulder(0.2, 160)
    p = dataclasses.replace(bsr_params(), **P05)
    for ax in ([1, 0, 0], [0, 1, 0], [1, 1, 1]):
        with pytest.raises(MarginLineError):
            trace(V, F, CP4[:1], p, axis=ax)
    # tâm trục sai (trục lệch khỏi trụ): vòng không bao quanh trục -> lỗi
    with pytest.raises(MarginLineError):
        trace(V, F, CP4, p, axis_origin=[20.0, 0, 0])


def test_loop_validation_uses_user_axis_not_loop_centroid():
    V, F = stump_with_shoulder(0.2, 160)
    p = dataclasses.replace(bsr_params(), **P05)
    r = trace(V, F, CP4, p)
    assert r.length_mm == pytest.approx(2 * math.pi * 5, rel=0.03)
    with pytest.raises(MarginLineError, match="quấn|dao động"):
        trace(V, F, CP4, p, axis=[1, 0, 0])


def test_clustered_and_scrambled_controls_raise():
    V, F = stump_with_shoulder(0.2, 160)
    cl = np.array([[5 * math.cos(t), 5 * math.sin(t), 3.0] for t in (0.0, 0.05, 0.1)])
    for p in (bsr_params(), dc_params()):
        p = dataclasses.replace(p, **P05)
        with pytest.raises(MarginLineError):
            trace(V, F, cl, p)
        with pytest.raises(MarginLineError):
            trace(V, F, CP4[[0, 2, 1, 3]], p)


def test_perimeter_and_angle_params_enforced():
    V, F = stump_with_shoulder(0.2, 160)
    p = dataclasses.replace(bsr_params(), **P05)
    with pytest.raises(MarginLineError, match="chu vi"):
        trace(V, F, CP4, dataclasses.replace(p, min_perimeter_mm=40.0, max_perimeter_mm=50.0))
    with pytest.raises(MarginLineError):
        dataclasses.replace(p, min_perimeter_mm=30.0, max_perimeter_mm=20.0).validate()
    with pytest.raises(MarginLineError):
        dataclasses.replace(p, max_angle_excess=-0.1).validate()


def test_one_and_two_points_on_clean_stump_now_work_or_fail_closed():
    V, F = stump_with_shoulder(0.2, 160)
    p = dataclasses.replace(bsr_params(), **P05)
    ok = 0
    for cp in (CP4[:2], CP4[:1]):
        try:
            r = trace(V, F, cp, p)
            assert dist_to_margin(r.points).max() <= 0.2
            ok += 1
        except MarginLineError:
            pass
    assert ok >= 1  # ít nhất nhánh 2 điểm (đã chặn đỉnh đoạn đi) dùng được trên trụ sạch


def test_quality_flags():
    V, F = stump_with_shoulder(0.2, 160)
    p = dataclasses.replace(bsr_params(), **P05)
    r = trace(V, F, CP4, p)
    assert r.quality["flag_far_from_high_curvature"] is False
    assert r.quality["flag_loop_touches_hole_ring"] is False and r.quality["min_dist_to_boundary_mm"] is None
    # lỗ ngay trên gờ -> đường vòng quanh lỗ phải bị cờ
    cen = V[F].mean(axis=1)
    ang = np.arctan2(cen[:, 1], cen[:, 0])
    hole = (np.hypot(cen[:, 0], cen[:, 1]) > 4.9) & (np.abs(cen[:, 2] - 3.0) < 0.35) & (ang > 0.5) & (ang < 0.7)
    r2 = trace(V, F[~hole], CP4, p, normals_outward=True)
    assert r2.quality["flag_loop_touches_hole_ring"] is True and r2.quality["min_dist_to_boundary_mm"] is not None
    # đường vòng quanh lỗ lệch khỏi vùng |H| cao ~0.4 mm: ngưỡng cờ nhỏ hơn -> cờ lệch bật
    r3 = trace(V, F[~hole], CP4, dataclasses.replace(p, ridge_dev_flag_mm=0.2), normals_outward=True)
    assert r3.quality["max_dist_to_high_curvature_mm"] > 0.2 and r3.quality["flag_far_from_high_curvature"] is True


# ------------------------------------------------------------------------------------------------
# K21b: tái hiện + sửa các mục audit chéo XA-K21 (mỗi test là một ca THẬT đã tái hiện trên bản cũ)
# ------------------------------------------------------------------------------------------------
import ivn.margin_line as ml  # noqa: E402
from tests.margin_line_meshes import resample, revolve_open  # noqa: E402


def test_xa1_pinch_vertex_shared_with_other_component_fails():
    """Bản cũ: vert_comp bị ghi đè tại đỉnh thắt nên kiểm pinch bị bỏ qua (chu vi 31.41 mm, trả kết quả)."""
    V, F = stump_with_shoulder(0.3, 100)
    vp = int(F[500, 0])
    V1 = np.vstack([V, [[0, 0, 30.0], [1, 0, 30.0]]])
    F1 = np.vstack([F, [[len(V), len(V) + 1, vp]]])
    p = dataclasses.replace(bsr_params(), **P05)
    with pytest.raises(MarginLineError, match="thắt"):
        trace(V1, F1, CP4, p)
    with pytest.raises(MarginLineError, match="thắt"):
        trace(V1, F1, None, p, control_vertex_ids=[vp, int(F[0, 0]), int(F[300, 1])])


def _open_25d():
    pts = np.array([(11, 10.5), (5, 2.5), (5, 3), (4, 3), (4, 7), (0, 7)], float)  # viền nướu dốc ra ngoài + vai
    return revolve_open(resample(pts, 0.15), 240)


def test_xa2_open_mesh_orientation_not_guessed_and_convex_ridge_found():
    """Bản cũ: thông lượng quanh trục báo 'inward' trên mặt hở 2.5D, lật mặt, dentcraft bám góc lõm r=4.0 thay gờ lồi r=5.0."""
    V, F = _open_25d()
    cp = np.array([[4.6 * math.cos(a), 4.6 * math.sin(a), 3.0] for a in np.arange(4) * math.pi / 2])
    p = dataclasses.replace(dc_params(), max_control_distance_mm=1.0, max_perimeter_mm=60.0, max_axial_range_mm=2.0)
    with pytest.raises(MarginLineError, match="normals_outward"):
        trace(V, F, cp, p)
    r = trace(V, F, cp, p, normals_outward=True)
    rr = np.hypot(r.points[:, 0], r.points[:, 1])
    assert rr.min() == pytest.approx(5.0, abs=0.02) and rr.max() == pytest.approx(5.0, abs=0.02)  # gờ lồi
    assert r.provenance["normal_orientation"] == "outward:caller_asserted"
    # khẳng định ngược hướng -> mặt bị lật -> gờ (r=5) thành lõm: kết quả khác, không bám gờ lồi cũ
    r2 = trace(V, F, cp, p, normals_outward=False)
    assert "flipped" in r2.provenance["normal_orientation"] and np.hypot(r2.points[:, 0], r2.points[:, 1]).max() < 4.5


def test_xa2_closed_component_orientation_still_automatic_and_contradiction_raises():
    V, F = stump_with_shoulder(0.2, 160)
    p = dataclasses.replace(dc_params(), **P05)
    a = trace(V, F[:, ::-1].copy(), CP4, p)
    assert "flipped" in a.provenance["normal_orientation"]
    with pytest.raises(MarginLineError, match="mâu thuẫn"):
        trace(V, F, CP4, p, normals_outward=False)


def _strip(n=6):
    V = np.array([[i, j, 0.0] for i in range(n) for j in range(2)])
    F = []
    for i in range(n - 1):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        F += [[a, c, d], [a, d, b]]
    return V, np.array(F)


def test_xa3_snap_signed_picks_convex_not_concave():
    """Bản cũ: |score| nên chọn góc lõm (-5) trước gờ lồi (+2); DentCraft so sánh ridge có dấu."""
    V, F = _strip()
    g = ml._build_graph(V, F)
    score = np.zeros(len(V))
    score[4] = -5.0  # lõm
    score[6] = 2.0  # lồi
    usable = np.ones(len(V), bool)
    assert ml._snap(V, g, 5, 2.5, score, usable, False) == 4
    assert ml._snap(V, g, 5, 2.5, score, usable, True) == 6


def test_xa3_snap_neighbourhood_is_connected_patch_not_euclid_ball():
    """Hai tấm cách nhau 0.2 mm nhưng không nối: bản cũ (cầu Euclid) thấy tấm kia."""
    V1, F1 = _strip()
    V = np.vstack([V1, V1 + [0, 0, 0.2]])
    F = np.vstack([F1, F1 + len(V1)])
    g = ml._build_graph(V, F)
    patch = ml._ball_patch(V, g, 5, 0.45 + 2.0)
    assert max(patch) < len(V1)  # không có đỉnh tấm trên dù nằm trong bán kính
    ball = np.flatnonzero(np.linalg.norm(V - V[5], axis=1) < 2.45)
    assert ball.max() >= len(V1)


def test_xa3_vertex_normals_are_area_weighted():
    # đỉnh 0 có hai mặt: mặt lớn pháp +z, mặt nhỏ pháp +x; trọng số diện tích nghiêng về +z
    V = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0.1, 0.1]], float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    n = ml._vertex_normals(V, F, np.zeros((2, 3)))[0]
    big = np.cross(V[1] - V[0], V[2] - V[0])
    small = np.cross(V[2] - V[0], V[3] - V[0])
    want = (big + small) / np.linalg.norm(big + small)
    assert np.allclose(n, want)


def test_xa3_loop_validation_rejects_2d_self_intersection_and_axial_climb():
    ax = np.array([0.0, 0, 1])
    bow = np.array([[0, 0, 0], [2, 2, 0], [2, 0, 0], [0, 2, 0]], float)  # nơ: cạnh 0-1 cắt cạnh 2-3
    sq = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], float)
    assert ml._polygon_self_intersects(bow, ax) is True
    assert ml._polygon_self_intersects(sq, ax) is False
    V, F = stump_with_shoulder(0.2, 160, noise=0.02, seed=1)
    p = dataclasses.replace(bsr_params(), **P05, max_axial_range_mm=1e-4)
    with pytest.raises(MarginLineError, match="dao động|leo"):
        trace(V, F, CP4, p)


def test_xa4_bsr_deferred_legs_are_assembled_in_leg_order():
    """Bản cũ: nối theo thứ tự pop -> đoạn bị hoãn nằm sau, đường rời rạc (không liên tục)."""
    V, F = stump_with_shoulder(0.2, 160)
    g = ml._build_graph(V, F)
    h, _ = mean_curvature_meyer(V, F, convention="sum")
    ang = [0, 90, 45, 180]  # đoạn 0->90 đi qua điểm điều khiển 45 -> bị hoãn
    wp = [int(np.argmin(np.linalg.norm(V - np.array([5 * math.cos(math.radians(a)), 5 * math.sin(math.radians(a)), 3.0]), axis=1)))
          for a in ang]
    allowed = np.ones(len(V), bool)
    p = bsr_params()
    notes = []
    loop = ml._route_bsr(g, np.abs(h), wp, allowed, p, np.array([0.0, 0, 1]), np.zeros(3), V, notes)
    n = len(loop)
    for i in range(n):
        ml._edge_index(g, loop[i], loop[(i + 1) % n])  # mọi cặp liên tiếp (kể cả khép vòng) phải là cạnh
    assert loop[0] == wp[0] and all(w in loop for w in wp)


def test_xa5_bsr_concave_corner_flagged_and_convex_option_available():
    """BSR dùng |H|: trên vai r_up=4.5 vòng bám góc lõm r=4.5 (không phải gờ lồi r=5); cờ chất lượng báo, ridge_sign='convex' có sẵn."""
    V, F = stump_with_shoulder(0.1, 320, r_low=5.0, r_up=4.5, aligned=True)
    cp = np.array([[4.68 * math.cos(a), 4.68 * math.sin(a), 3.0] for a in np.arange(4) * math.pi / 2])
    p = dataclasses.replace(bsr_params(), **P05)
    r = trace(V, F, cp, p)
    assert r.quality["flag_loop_mostly_concave"] is True and r.quality["loop_mean_signed_h"] < 0
    rc = trace(V, F, cp, dataclasses.replace(p, ridge_sign="convex"))
    assert rc.quality["loop_mean_signed_h"] > r.quality["loop_mean_signed_h"]


def test_xa6_control_point_nearest_face_exact_with_huge_triangle():
    """Bản cũ (k=16 đỉnh gần nhất): tam giác lớn thưa đỉnh bị bỏ sót -> khoảng cách sai."""
    big_V = np.array([[-100, -100, 0], [100, -100, 0], [0, 100, 0]], float)
    rs = np.random.RandomState(0)
    small = rs.uniform(-0.5, 0.5, (60, 3)) * [1, 1, 0.1] + [0, 0, 3.0]
    smallF = np.array([[3 + i, 3 + (i + 1) % 20, 3 + 20 + i] for i in range(20)])
    V = np.vstack([big_V, small])
    F = np.vstack([[[0, 1, 2]], smallF])
    from scipy.spatial import cKDTree

    pt = np.array([0.0, 0.0, 0.5])
    vid, d = ml._closest_face_vertex(V, F, cKDTree(V), ml._vertex_face_lists(F, len(V)), pt)
    assert d == pytest.approx(0.5, abs=1e-9)  # mặt lớn, không phải cụm nhỏ (>= 2.5 mm)


def test_xa6_no_normal_sign_is_not_defined_returns_nan():
    """Pháp tuyến đỉnh triệt tiêu: dấu H không xác định -> NaN (trước đây mặc định +1)."""
    # đỉnh 0 giữa hai mặt đối nhau hoàn toàn (nếp gấp phẳng): tổng diện tích có hướng = 0
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [-1, 1, 0], [-1, 0, 0], [0, -1, 0], [1, -1, 0]], float)
    n = ml._vertex_normals(V, np.array([[0, 1, 2], [0, 2, 1]]), np.zeros((2, 3)))
    assert np.allclose(n[0], 0.0)  # pháp tuyến 0, không bịa +Z
