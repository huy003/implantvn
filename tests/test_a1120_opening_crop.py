"""A11-20 (K28): mở hình thái trên trường vỏ (nêm mỏng bị xóa, tấm dày giữ, thể tích trong dung sai) + crop: vòng cắt phẳng/đơn giản,
quét (pháp tuyến x độ sâu), pose -> khe/sleeve. 100% SYNTHETIC, đáp án giải tích."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from ivn import guide_pipeline as gp
from ivn import ios_close as ic
from ivn import ios_crop
from ivn.guide_body import default_opening_radius, morphological_opening_field
from tests.test_ios_close import P, hemisphere, hollow_cylinder, open_tube

S = 0.25
T = 3.0
R_OPEN = default_opening_radius(T, S)


def _grid(nx=160, ny=60, nz=36):
    x = (np.arange(nx) - 40) * S
    y = (np.arange(ny) - ny / 2) * S
    z = (np.arange(nz) - nz / 2 + 0.37) * S          # lệch pha với lưới: không để mặt vật liệu trùng nút
    return np.meshgrid(x, y, z, indexing="ij")


def _wedge_field():
    """Tấm dày 3 mm (|z| <= 1.5) với x <= 10; sau đó thu nhọn tuyến tính về 0 tại x = 20 (nêm, góc nửa atan(0.15))."""
    X, Y, Z = _grid()
    half = np.where(X <= 10.0, 1.5, 1.5 * (20.0 - X) / 10.0)
    fld = np.maximum(np.maximum(np.abs(Z) - half, X - 20.0), np.maximum(np.abs(Y) - 5.0, -5.0 - X))   # hộp hữu hạn: y trong [-5, 5], x >= -5
    return X, Y, Z, fld.astype(np.float32)


def test_default_radius_is_half_thickness_minus_grid_margin():
    assert abs(R_OPEN - (1.5 - 0.6 * S)) < 1e-12
    assert R_OPEN > 0.5 * (T - 2.0 * (math.sqrt(3) / 2 + 1e-3) * S)          # 2r nằm trên ngưỡng của cổng độ dày (thickness - 2*cận)
    assert R_OPEN < 1.5 - 0.5 * S                                           # tấm dày đúng thickness luôn có nút sâu hơn r


def test_opening_removes_thin_wedge_keeps_thick_slab_and_volume():
    X, Y, Z, fld = _wedge_field()
    new, info = morphological_opening_field(fld, S, R_OPEN)
    before, after = fld < 0, new < 0
    assert not (after & ~before).any()                       # phản mở rộng: kết quả ⊆ gốc
    slab = (X <= 8.0) & (X >= -2.0) & (np.abs(Y) <= 3.0)       # cách mép hộp > r: không dính góc bo tròn của mép
    assert np.array_equal(before & slab, after & slab)        # tấm dày 3 mm nguyên vẹn (không mất lớp nào)
    # bóng cầu bán kính r chạm hai mặt nêm tại x_c; đỉnh của tập đã mở = x_c + r (đáp án giải tích)
    alpha = math.atan(0.15)
    xc = 20.0 - 10.0 * (R_OPEN / math.cos(alpha)) / 1.5
    tip = float(X[after].max())
    assert xc + R_OPEN - 4.0 * S < tip < xc + R_OPEN + 2.0 * S           # rời rạc: xóa nhiều hơn lý tưởng <= ~3 ô, KHÔNG BAO GIỜ giữ nêm mỏng hơn
    # mọi nút còn lại thuộc bóng cầu r nằm trọn trong vật liệu gốc <=> độ dày cục bộ >= ~2r - 1 ô
    thin_tip = before & (X > tip + 2.0 * S) & (np.abs(Y) < 4.0)
    assert thin_tip.any() and not (after & thin_tip).any()
    # thể tích bị xóa (lõi |y| <= 3, xa mép hộp): diều (đỉnh nêm, hai tiếp điểm, tâm bóng) trừ quạt tròn = r*D*cos(a) - r^2 (pi - 2a)/2, D = r / sin(a)
    sin_a = math.sin(alpha)
    D = R_OPEN / sin_a
    area = R_OPEN * D * math.cos(alpha) - 0.5 * R_OPEN ** 2 * (math.pi - 2.0 * alpha)
    core = (np.abs(Y) <= 3.0) & (X >= -2.0)
    removed = float(np.count_nonzero(before & ~after & core)) * S ** 3
    expect = area * 6.0
    assert 0.9 * expect < removed < 1.35 * expect, (removed, expect)   # đếm nút nhị phân: dư ~chu vi x nửa ô (~+25%), không bao giờ ít hơn
    assert abs(float(np.count_nonzero(before) - np.count_nonzero(after)) * S ** 3 - info["volume_removed_mm3"]) < 1e-6
    assert np.count_nonzero(after & slab) == np.count_nonzero(before & slab)          # tấm dày còn nguyên


def test_opening_thin_plate_removed_thick_plate_preserved_idempotent():
    X, Y, Z = _grid()
    for t, expect_removed in ((1.8, True), (2.4, True), (3.0, False), (4.0, False)):
        fld = (np.abs(Z) - 0.5 * t).astype(np.float32)          # tấm vô hạn theo x, y (chạm biên lưới = vẫn có "ngoài" phía z)
        new, info = morphological_opening_field(fld, S, R_OPEN)
        core = (X > -7.0) & (X < 27.0) & (np.abs(Y) < 4.0)
        if expect_removed:
            assert not (new[core] < 0).any(), t
        else:
            assert np.array_equal(new[core] < 0, fld[core] < 0), t
    X, Y, Z, fld = _wedge_field()
    once, _ = morphological_opening_field(fld, S, R_OPEN)
    twice, info2 = morphological_opening_field(once, S, R_OPEN)
    assert np.count_nonzero((once < 0) != (twice < 0)) <= 0.01 * np.count_nonzero(once < 0)   # idempotent (rời rạc: sai số <1%)


def test_opening_field_is_antiextensive_exact_away_from_cut_and_smooth_at_tip():
    X, Y, Z, fld = _wedge_field()
    new, info = morphological_opening_field(fld, S, R_OPEN)
    assert (new >= fld - 1e-6).all()                           # mở là phản mở rộng: trường chỉ tăng (vật liệu chỉ bớt)
    far = (X <= 8.0) & (X >= -2.0) & (np.abs(Y) <= 3.0)
    assert np.array_equal(new[far], fld[far])                  # xa chỗ cắt: trường GIỮ NGUYÊN từng giá trị (khe hở/mặt giải phẫu không dịch)
    # mặt mở của vùng nêm là hợp bóng nội tiếp: tại tâm y=0 mặt trên của tập đã mở nằm trên hoặc dưới mặt nêm gốc <= 1 ô và trơn (đạo hàm liên tục)
    prof = []
    for xv in np.arange(9.0, 12.0, 0.25):
        i = int(round((xv + 10.0) / S))
        col = new[i, 30, :]
        z = Z[i, 30, :]
        inside = z[col < 0]
        prof.append(float(inside.max()) if inside.size else float("nan"))
    prof = np.array(prof)
    assert prof[0] > 1.3 and np.nanmax(np.abs(np.diff(prof[~np.isnan(prof)]))) < 0.5            # không bậc thang lớn (bóng bo tròn đầu nêm)


def test_opening_rejects_bad_radius_and_empty_field():
    X, Y, Z, fld = _wedge_field()
    from ivn.guide_body import GuideBodyError
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(GuideBodyError):
            morphological_opening_field(fld, S, bad)
    empty = np.ones((10, 10, 10), dtype=np.float32)
    out, info = morphological_opening_field(empty, S, 1.0)
    assert out is empty and info["nodes_removed"] == 0


# ------------------------------------------------------------------ crop: vòng hỗn hợp / không đơn giản / quét


def _tilted_up(deg):
    a = math.radians(deg)
    return (math.sin(a), 0.0, math.cos(a))


def test_strict_cut_rejects_plane_crossing_open_rim_and_accepts_clear_plane():
    V, F = hemisphere(R=10.0)
    p = P(max_hole_diameter_mm=1.0)
    # up nghiêng 30 độ: vành hở z=0 có n.x = 5 cos(phi) in [-5, 5]; mặt cắt tại mức 10 - depth
    with pytest.raises(ic.IOSCloseError) as e:
        ic.close_open_scan(V, F, params=p, crop_roi=ic.CropROI(up_lps=_tilted_up(30.0), depth_mm=6.0), strict_cut=True)
    assert ic.CROP_MIXED_MARKER in str(e.value)
    v, f, rep = ic.close_open_scan(V, F, params=p, crop_roi=ic.CropROI(up_lps=_tilted_up(30.0), depth_mm=1.5), strict_cut=True)
    assert rep.crop_applied and rep.is_closed and rep.n_self_intersections_added == 0


def test_nonsimple_planar_loop_is_rejected_before_capping(monkeypatch):
    V, F = open_tube(r=5.0, h=20.0)
    monkeypatch.setattr(ic, "_polygon_crossings", lambda xy: 2)
    with pytest.raises(ic.IOSCloseError) as e:
        ic.close_open_scan(V, F, params=P(max_hole_diameter_mm=1.0), crop_roi=ic.CropROI(up_lps=(0, 0, 1), depth_mm=8.0))
    assert ic.CROP_NONSIMPLE_MARKER in str(e.value)
    # đáp án giải tích của bộ đếm: nơ (bow-tie) có đúng 1 chỗ cắt, hình vuông 0
    monkeypatch.undo()
    assert ic._polygon_crossings(np.array([[0, 0], [1, 1], [1, 0], [0, 1.0]])) == 1
    assert ic._polygon_crossings(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])) == 0


def test_depth_sweep_order_within_preset_range():
    cp = ios_crop.load_crop_preset()
    d = ios_crop.depth_sweep(cp)
    assert d[0] == cp.depth_mm and len(d) == len(set(d)) and min(d) >= cp.depth_min_mm - 1e-9 and max(d) <= cp.depth_max_mm + 1e-9
    assert d[1:3] == [cp.depth_mm - cp.depth_step_mm, cp.depth_mm + cp.depth_step_mm]       # xa dần, xen kẽ nông/sâu
    no_sweep = dataclasses.replace(cp, depth_min_mm=None, depth_max_mm=None, depth_step_mm=None)
    assert ios_crop.depth_sweep(no_sweep) == [cp.depth_mm]


def test_crop_search_falls_back_to_rim_normal_and_fails_closed():
    V, F = hemisphere(R=10.0)
    cp = dataclasses.replace(ios_crop.load_crop_preset(), depth_mm=6.0, depth_min_mm=1.5, depth_max_mm=6.0, depth_step_mm=4.5,
                             lateral_buffer_mm=None)
    up = _tilted_up(30.0)
    ru = ios_crop.rim_up(V, F, up)
    assert ru is not None and abs(float(ru @ np.array([0, 0, 1.0]))) > 0.999 and float(ru @ np.asarray(up)) > 0
    plan = ios_crop.crop_plan(up, cp, V, F)
    assert [x[0] for x in plan] == ["occlusal@6", "rim@6", "occlusal@1.5", "rim@1.5"]
    pts = np.array([[0.0, 0.0, 9.0]])
    cands = ios_crop.crop_candidates(up, pts, cp, V, F)
    p = P(max_hole_diameter_mm=1.0)

    def close(roi):
        v, f, rep = ic.close_open_scan(V, F, params=p, crop_roi=roi, strict_cut=True)
        return v, f, rep.as_dict()

    v, f, rep, roi, att = ios_crop.close_with_crop_search(cands, close)
    assert [a["ok"] for a in att] == [False, True] and ic.CROP_MIXED_MARKER in att[0]["reason"]
    assert abs(float(np.asarray(roi.up_lps) @ np.array([0, 0, 1.0]))) > 0.999                     # ứng viên thắng: pháp tuyến vành hở
    assert rep["n_self_intersections_added"] == 0
    with pytest.raises(ic.IOSCloseError) as e:
        ios_crop.close_with_crop_search(cands[:1], close)
    assert "fail closed" in str(e.value)


# ------------------------------------------------------------------ pose -> khe / sleeve


def _arch(n=6000, r=25.0, seed=0):
    rng = np.random.default_rng(seed)
    th = np.radians(rng.uniform(-120.0, 120.0, n))
    rr = r + rng.uniform(-3.0, 3.0, n)
    z = rng.uniform(-8.0, 8.0, n)
    return np.column_stack([rr * np.sin(th), -rr * np.cos(th), z])


def test_site_from_pose_centers_on_platform_with_simple_polygon():
    P_ = _arch()
    prm = gp.default_arch_site_params()
    up = gp.occlusal_axis(P_, "lower")
    th = math.radians(40.0)
    plat = np.array([25.0 * math.sin(th), -25.0 * math.cos(th), 0.0])
    site = gp.site_from_pose(P_, prm, up, plat)
    assert np.linalg.norm((site.center_lps - plat)[:2]) < 1.5                      # tâm khe = chiếu của platform lên cung (r tương ứng)
    assert abs(site.gap_width_mm - prm.implant_diameter_mm) < 1e-9
    from ivn.guide_body import FootprintSpec
    e1, e2 = gp._basis(site.up_lps)
    rel = site.footprint_points_lps - site.center_lps
    FootprintSpec(np.column_stack([rel @ e1, rel @ e2]), site.center_lps, site.up_lps, -1.0, 1.0)      # đa giác đơn
    assert "bác sĩ" in site.label and "ESTIMATED" in site.label
    with pytest.raises(gp.GuidePipelineError):
        gp.site_from_pose(P_, prm, up, P_.mean(axis=0))                  # tâm cung: từ chối (không đoán)


def test_sleeve_input_for_tilted_pose_uses_axial_tissue_height():
    prm = gp.default_arch_site_params()
    g = np.linspace(-10.0, 10.0, 41)
    X, Y = np.meshgrid(g, g)
    V = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, 6.0)])               # mặt phẳng mô z = 6
    tilt = math.radians(20.0)
    axis = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])                          # platform -> chóp, nghiêng 20 độ so với -z
    si = gp.sleeve_input_for_pose((0.0, 0.0, 0.0), axis, 4.0, 10.0, V, prm)
    # điểm cao nhất dọc trục (-axis) trong ống bán kính 6.2: đo giải tích bằng cách lấy mẫu giống hệt
    rel = V
    along = rel @ (-axis)
    rad = np.linalg.norm(rel - (rel @ axis)[:, None] * axis, axis=1)
    expect = float(along[rad <= prm.occlusal_radius_mm].max())
    assert abs(si.sleeve.offset_mm - (expect + prm.sleeve_occlusal_gap_mm)) < 1e-9
    assert np.allclose(si.plan.axis_lps, axis) and si.plan.diameter_mm == 4.0
    with pytest.raises(gp.GuidePipelineError):
        gp.sleeve_input_for_pose((0.0, 0.0, 50.0), axis, 4.0, 10.0, V, prm)         # platform trên mô: từ chối


def test_axis_point_at_surface_follows_tilted_axis_not_platform_projection():
    prm = gp.default_arch_site_params()
    g = np.linspace(-10.0, 10.0, 41)
    X, Y = np.meshgrid(g, g)
    V = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, 12.0)])               # mô phẳng z = 12
    tilt = math.radians(16.0)
    axis = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    q = gp.axis_point_at_surface((0.0, 0.0, 0.0), axis, V, prm)
    assert abs(q[2] - 12.0) < 0.35 * 12.0                                             # ở mức mô (điểm lưới gần trục nhất)
    assert q[0] < -2.0                                                                 # lệch ngang theo độ nghiêng (~ z*tan16), không phải platform (0)
    assert np.allclose(np.cross(q, axis), 0.0, atol=1e-9)                             # nằm trên trục implant


def test_footprint_apical_plane_stays_below_low_ridge_and_extension_ge_shell():
    prm = gp.default_arch_site_params()
    pts = np.array([[-8.0, -8.0, 0.0], [8.0, -8.0, 0.0], [8.0, 8.0, 0.0], [-8.0, 8.0, 0.0]])
    site = gp.ArchSite(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.0, 20.0, 4.0, pts)
    g = np.linspace(-6.0, 6.0, 25)
    X, Y = np.meshgrid(g, g)
    V = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, 2.3)])                # sống hàm chỉ cao hơn nắp (z = 0) 2,3 mm
    shell = 3.2
    _, ext, lv = gp.footprint_with_levels(site, V, shell, prm, crop_cap_h=0.0)
    assert lv["apical_end_h"] <= lv["occlusal_extreme_h"] - 0.5 * shell + 1e-9       # không đẩy mặt apical lên trên bề mặt nhai (mất cả vỏ)
    assert lv["apical_end_h"] >= -0.2 * shell - 1e-9                                  # nhưng cũng không hạ xuống tấm vỏ phía đáy nắp
    assert ext >= shell                                                               # pipeline yêu cầu nửa chiều cao >= bề dày vỏ (sai số làm tròn không được vượt qua)


def test_drop_thin_islands_removes_speck_keeps_thick_body_and_thick_second_piece():
    from ivn.guide_body import drop_thin_islands
    s = 0.25
    fld = np.full((60, 60, 60), 2.0, dtype=np.float32)
    g = (np.arange(60) * s)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    body = np.sqrt((X - 4.0) ** 2 + (Y - 7.0) ** 2 + (Z - 7.0) ** 2) - 3.0              # quả cầu bán kính 3 (dày)
    speck = np.sqrt((X - 12.0) ** 2 + (Y - 7.0) ** 2 + (Z - 7.0) ** 2) - 0.3             # đốm bán kính 0,3
    big2 = np.sqrt((X - 11.5) ** 2 + (Y - 12.0) ** 2 + (Z - 7.0) ** 2) - 2.0             # cụm dày thứ hai, rời
    fld = np.minimum(np.minimum(body, speck), big2).astype(np.float32)
    out, info = drop_thin_islands(fld, 1.0)
    assert info["islands_removed"] == 1 and info["island_nodes_removed"] > 0
    assert (out[(np.abs(X - 12.0) < 0.5) & (np.abs(Y - 7.0) < 0.5) & (np.abs(Z - 7.0) < 0.5)] >= 0).all()      # đốm biến mất
    assert np.array_equal(out[body < 0] < 0, np.ones(int((body < 0).sum()), dtype=bool))                          # thân nguyên
    assert (out[big2 < 0] < 0).all()                                                                              # cụm dày rời KHÔNG bị bỏ (cổng một mảnh phải từ chối)
    out2, info2 = drop_thin_islands(out, 1.0)
    assert info2["islands_removed"] == 0 and np.array_equal(out2, out)


def test_drop_thin_islands_fills_enclosed_tiny_cavity_but_not_large_cavity():
    from ivn.guide_body import drop_thin_islands
    s = 0.25
    g = np.arange(60) * s
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    body = np.sqrt((X - 7.5) ** 2 + (Y - 7.5) ** 2 + (Z - 7.5) ** 2) - 6.0               # quả cầu đặc bán kính 6
    tiny = 0.3 - np.sqrt((X - 7.5) ** 2 + (Y - 7.5) ** 2 + (Z - 5.0) ** 2)                # bọt khí nhỏ (bán kính 0,3) trong thân
    big = 2.0 - np.sqrt((X - 7.5) ** 2 + (Y - 7.5) ** 2 + (Z - 10.0) ** 2)                # khoang lớn (bán kính 2)
    fld = np.maximum(body, np.maximum(tiny, big)).astype(np.float32)
    out, info = drop_thin_islands(fld, 1.0, 0.001)
    assert info["cavities_filled"] == 1 and info["islands_removed"] == 0
    assert (out[tiny > 0.05] < 0).all() or (out[(tiny > 0.0) & (body < -1.0)] < 0).all()
    assert (out[big > 0.3] >= 0).all()                                                    # khoang lớn còn nguyên (cổng cuối quyết định)


def test_selfint_ignores_disjoint_nearly_coplanar_triangles_but_keeps_true_crossings():
    from ivn.mesh_selfint import _tri_tri
    # hai tam giác gần đồng phẳng (lệch 1e-6 do làm tròn float32) nằm rời nhau 0,24 mm: hộp bao không giao -> không bao giờ là "cắt"
    a = np.array([[[0.0, 0.0, 0.0], [0.17, 0.23, 0.0], [0.0, 0.23, 8e-6]]])
    b = np.array([[[0.0, 0.46, 0.0], [0.17, 0.46, 6e-6], [0.17, 0.69, 0.0]]])
    hit, _ = _tri_tri(a, b, 1e-9)
    assert not bool(hit[0])
    # cắt thật: tam giác thẳng đứng xuyên qua tam giác nằm ngang
    h = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    c = np.array([[[0.5, 0.5, -1.0], [0.5, 0.5, 1.0], [1.0, 0.5, 1.0]]])
    hit2, _ = _tri_tri(h, c, 1e-9)
    assert bool(hit2[0])


# --------------------------------------------------------------------------- A11-21: kiểm tự cắt nắp rút gọn == quét đầy đủ (đáp án giải tích)


def _crop_parts(lateral=5.0):
    """Vòm cầu cắt ở z=6 (nắp trên) + hộp bên: trả (v, f, n_keep, n_cap, planes) như ``close_open_scan`` dựng trước khi kiểm."""
    V, F = hemisphere(R=10.0, n_lat=48, n_lon=96)
    roi = ic.CropROI(up_lps=(0.0, 0.0, 1.0), depth_mm=4.0, points_lps=[[0.0, 0.0, 10.0]], buffer_mm=3.0, lateral_buffer_mm=lateral)
    up, level = ic._roi_cut_level(V, F, roi)
    planes = [(up, level)]
    v, f = ic.clip_below_plane(V, F, up, level)
    f = np.vstack([f, ic._cap_planar_loops(v, f, [lp for lp in ic.boundary_loops(f, v.shape[0])], up)])
    for nrm, lev in ic._lateral_planes(roi, up):
        planes.append((nrm, lev))
        v, f = ic.clip_below_plane(v, f, nrm, lev)
        f = np.vstack([f, ic._cap_planar_loops(v, f, [lp for lp in ic.boundary_loops(f, v.shape[0])
                                                      if float(np.abs(v[lp] @ nrm - lev).max()) < 1e-6], nrm)])
    on = np.zeros(f.shape[0], dtype=bool)
    for nrm, lev in planes:
        on |= np.all(np.abs(v[f] @ nrm - lev) < 1e-6, axis=1)
    f = np.vstack([f[~on], f[on]])
    return v, f, int((~on).sum()), int(on.sum()), planes


def test_cap_selfint_reduced_check_matches_full_scan_clean_and_defective():
    from ivn.mesh_selfint import self_intersections

    v, f, n_keep, n_cap, planes = _crop_parts()
    assert n_cap > 100 and len(planes) == 5
    full = int(self_intersections(v, f, query=np.arange(n_keep, f.shape[0]))[0])
    assert full == 0 and ic._selfint_new_faces(v, f, n_keep, n_cap, planes) == 0
    # lỗi cài sẵn: kéo đỉnh vòm (z > 9,5, giữa hộp) xuống dưới mặt phẳng nắp z=6 -> mặt gốc xuyên nắp; quét rút gọn phải thấy y như quét đầy đủ
    top = np.flatnonzero((v[:, 2] > 9.5) & (np.hypot(v[:, 0], v[:, 1]) < 3.0))
    assert top.size
    bad = v.copy()
    bad[top[0], 2] = 5.0
    full_bad = int(self_intersections(bad, f, query=np.arange(n_keep, f.shape[0]))[0])
    assert full_bad > 0 and ic._selfint_new_faces(bad, f, n_keep, n_cap, planes) == full_bad


# --------------------------------------------------------------------------- A11-21: đo độ dày tia (broadphase theo đoạn) đúng đáp án giải tích


def _slab(t, w=30.0):
    """Hộp w x w x t kín, 12 tam giác (mặt trên/dưới là tam giác LỚN so với mặt bên: đi qua nhánh duyệt vét cạn)."""
    x, y, z = w / 2, w / 2, t / 2
    V = np.array([[sx * x, sy * y, sz * z] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], dtype=np.float64)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    F = []
    for a, b, c, d in quads:
        F += [[a, b, c], [a, c, d]]
    F = np.asarray(F, dtype=np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if float(np.einsum("ij,ij->", n, V[F].mean(axis=1) - V.mean(axis=0))) < 0:      # hướng ra ngoài
        F = F[:, ::-1].copy()
    return V, F


def test_min_wall_thickness_slab_exact_and_fail_fast():
    from ivn.guide_body import min_wall_thickness

    for t in (2.0, 2.9):
        V, F = _slab(t)
        tmin, per = min_wall_thickness(V, F, cap_mm=3.0, spacing_mm=0.25, fail_below_mm=2.6, sample_spacing_mm=0.5)
        assert abs(tmin - t) < 0.05 * t, (t, tmin)      # cổng đo có phép nón 20 độ ở mẫu nghi mỏng: sai lệch nhỏ phía dày, không bao giờ phía mỏng hơn đáp án
    V, F = _slab(0.5)
    fast, per_fast = min_wall_thickness(V, F, cap_mm=3.0, spacing_mm=0.25, fail_below_mm=2.6, sample_spacing_mm=0.5, fail_fast=True)
    full, per_full = min_wall_thickness(V, F, cap_mm=3.0, spacing_mm=0.25, fail_below_mm=2.6, sample_spacing_mm=0.5)
    assert fast < 2.6 and full < 2.6 and full <= fast + 1e-12   # fail_fast chỉ dừng sớm khi đỉnh đã dưới ngưỡng; nếu không thì làm đủ (kết quả như nhau)


@pytest.mark.parametrize("s", [.125, .23, .5])
def test_near_corner_cut_preserves_connectivity_and_avoids_slivers(s):
    from ivn.guide_body import _condition_iso_nodes
    from ivn.mesh_offset import iso_surface
    from ivn.mesh_ops import mesh_topology_report

    # A single negative node just inside the surface. On a regular
    # outgoing edge the analytic crossing is q = |inside| / (outside + |inside|).
    phi = np.full((5, 5, 5), s, dtype=np.float32)
    phi[2, 2, 2] = -1.e-7 * s
    phi[1, 1, 1] = 0.
    inside = phi < 0.
    _condition_iso_nodes(phi, s)
    np.testing.assert_array_equal(phi < 0., inside)
    assert phi[1, 1, 1] > 0.
    q = abs(float(phi[2, 2, 2])) / (float(phi[2, 2, 3]) + abs(float(phi[2, 2, 2])))
    assert q ** 4 > np.finfo(np.float32).eps / 2
    mesh = iso_surface(phi, s, np.zeros(3), method="marching_tets")
    report = mesh_topology_report(mesh.vertices, mesh.faces)
    assert report.is_closed_manifold and report.n_components == 1 and report.n_zero_area_faces == 0
    np.testing.assert_allclose(mesh.vertices.max(axis=0), s * (2. + q), atol=1e-8)
    # The Kuhn diagonal joins the negative node to the conditioned exact
    # tie. Equal magnitudes with opposite signs put this cut at its midpoint.
    np.testing.assert_allclose(mesh.vertices.min(axis=0), s * 1.5, atol=1e-8)
