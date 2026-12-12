"""A11-05 (WP-A, dossier R-02 §7): cửa sổ kiểm tra + hốc sleeve bậc thang trong trường SDF — đáp án giải tích.

100% SYNTHETIC. Phantom K18: răng hộp [-5,5]^2 x [0,10], hướng chèn +z (nắp máng ở z in [-(OFF+THK), -OFF]),
offset 0.4, thickness 2.0, spacing S, cận c = sqrt(3)/2 * S (+ dời iso 1e-3 S).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ivn.guide_body import (GuideBodyError, SleeveSeatSpec, WindowSpec, build_guide_body, seat_spec_bsr)
from ivn.guide_window import (GuideWindowError, ToothLandmarks, arch_ordinal, auto_window_specs, bsr_window_auto_size,
                              bsr_window_local_offset, build_guide_with_windows, load_guide_preset, select_window_teeth,
                              window_matrix)
from tests.test_guide_body import _fp, _sleeve, _tooth, winding

S = 0.3
OFF = 0.4
THK = 2.0
GAP = 0.4
C = math.sqrt(3.0) / 2.0 * S + 1e-3 * S + 1e-6


def _args(**kw):
    a = dict(footprint=_fp(), sleeves=[_sleeve()], thickness_mm=THK, offset_mm=OFF, spacing_mm=S, bore_gap_mm=GAP,
             undercut="none", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0)
    a.update(kw)
    return a


def _build(**kw):
    v, f = _tooth()
    return build_guide_body(v, f, **_args(**kw))


def _rotz(deg, center):
    t = math.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
    m[:3, 3] = center
    return m


LID_WIN = WindowSpec(_rotz(0.0, (0.0, 0.0, -(OFF + THK / 2))), (4.0, 4.0, 10.0))
ROT_WIN = WindowSpec(_rotz(30.0, (0.0, 0.0, -(OFF + THK / 2))), (4.0, 4.0, 10.0))
SLOT_WIN = WindowSpec(_rotz(0.0, (10.0, 0.0, 1.0)), (12.0, 18.0, 1.0))   # cắt trọn thành bên (không để mép mỏng)


@pytest.fixture(scope="module")
def base():
    return _build()


@pytest.fixture(scope="module")
def lid():
    return _build(windows=[LID_WIN])


def _lid_band(v):
    return (v[:, 2] > -(OFF + THK) + C) & (v[:, 2] < -OFF - C)


def _check_window_cut(body, win):
    q = win.local(body.vertices)
    band = _lid_band(body.vertices)
    inner = band & (np.abs(q[:, 0]) < 2.0 - C) & (np.abs(q[:, 1]) < 2.0 - C)
    assert not np.any(inner), "còn đỉnh máng trong lòng cửa sổ (vùng nắp)"
    near = band & (np.max(np.abs(q[:, :2]), axis=1) < 3.0)
    assert near.sum() > 20
    m = np.max(np.abs(q[near, :2]), axis=1)
    assert np.all(np.abs(m - 2.0) <= C), (m.min(), m.max())      # bốn mặt cắt ở |x| = 2 ± c, |y| = 2 ± c
    # mỗi mặt trong bốn mặt đều có đỉnh
    for k in range(2):
        for sgn in (-1, 1):
            assert np.any(np.abs(q[near, k] - sgn * 2.0) <= C)
    assert body.checks["n_components"] == 1 and body.checks["closed_manifold"]
    assert body.checks["windows"][0]["min_signed_distance_mm"] >= -body.checks["tolerance_mm"]


# 1. cửa sổ trục-thẳng tâm trên mặt nắp
def test_1_axis_aligned_window_on_lid(lid):
    _check_window_cut(lid, LID_WIN)
    # lòng cửa sổ rỗng, vỏ cạnh cửa sổ vẫn đặc
    w = winding(np.array([[0.0, 0.0, -1.4], [1.5, -1.5, -1.4], [3.0, 0.0, -1.4]]), lid.vertices, lid.faces)
    assert np.round(w).tolist() == [0, 0, 1]


# 2. cửa sổ xoay 30° quanh z: đo trong khung cục bộ M^-1
def test_2_rotated_window():
    body = _build(windows=[ROT_WIN])
    _check_window_cut(body, ROT_WIN)
    # góc hộp xoay: điểm (1.9, 1.9) cục bộ rỗng, điểm (2.6, 0) cục bộ vẫn đặc
    p = np.array([[1.9, 1.9, 0.0], [2.6, 0.0, 0.0]]) @ ROT_WIN.matrix_lps[:3, :3].T + ROT_WIN.matrix_lps[:3, 3]
    assert np.round(winding(p, body.vertices, body.faces)).tolist() == [0, 1]


# 3. cửa sổ trùm lên ống sleeve: vật liệu ống bị xóa (ưu tiên bước 2), lỗ khoan vẫn thông (trừ cứng bước 1)
def test_3_window_over_sleeve_tube_keeps_bore_open(base):
    body = _build(windows=[SLOT_WIN])
    tube_pts = np.array([[13.5, 0.0, 1.0], [10.5, 3.0, 1.0], [7.8, 0.0, 1.0]])
    assert np.round(winding(tube_pts, base.vertices, base.faces)).tolist() == [1, 1, 1]
    assert np.round(winding(tube_pts, body.vertices, body.faces)).tolist() == [0, 0, 0]
    # ngoài khe cửa sổ, ống còn nguyên
    assert np.round(winding(np.array([[13.5, 0.0, 2.5], [13.5, 0.0, -1.0]]), body.vertices, body.faces)).tolist() == [1, 1]
    sp = _sleeve()
    ax, p0 = np.array(sp.axis_lps), np.array(sp.bottom_center_lps)
    r = 0.5 * (3.0 + GAP)
    d = body.vertices - p0
    rho = np.linalg.norm(d - (d @ ax)[:, None] * ax, axis=1)
    assert rho.min() >= r - C
    axis = p0[None] + np.linspace(-6.0, 1.0, 15)[:, None] * ax[None]
    assert np.abs(winding(axis, body.vertices, body.faces)).max() < 0.5     # số quấn 0 trên trục
    assert body.checks["bore_axis_winding_max"][0] < 0.5
    assert np.all(SLOT_WIN.signed_distance(body.vertices) >= -C)


# 4. fail closed
@pytest.mark.parametrize("size", [(0.0, 4.0, 4.0), (-1.0, 4.0, 4.0), (4.0, 1000.5, 4.0), (float("nan"), 1, 1),
                                  (4.0, 4.0), "abc", (True, 4.0, 4.0)])
def test_4_window_bad_size_fail_closed(size):
    with pytest.raises(GuideBodyError):
        WindowSpec(np.eye(4), size)


def test_4_window_bad_matrix_fail_closed():
    scaled = np.diag([2.0, 1.0, 1.0, 1.0])
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
    far = np.eye(4)
    far[0, 3] = 1000.5
    nan = np.eye(4)
    nan[1, 3] = float("nan")
    for m in (scaled, mirror, far, nan, np.eye(3), "x"):
        with pytest.raises(GuideBodyError):
            WindowSpec(m, (4.0, 4.0, 4.0))
    # đúng biên 1000 là hợp lệ (BSP!0x140b27cc0: <=)
    edge = np.eye(4)
    edge[2, 3] = 1000.0
    WindowSpec(edge, (1000.0, 1.0, 1.0))


def test_4_build_fail_closed_inputs():
    v, f = _tooth()
    with pytest.raises(GuideBodyError, match="lưới quá thô"):
        build_guide_body(v, f, **_args(windows=[WindowSpec(np.eye(4), (0.4, 4.0, 4.0))]))
    with pytest.raises(GuideBodyError, match="windows"):
        build_guide_body(v, f, **_args(windows=LID_WIN))
    with pytest.raises(GuideBodyError, match="seats"):
        build_guide_body(v, f, **_args(seats=[]))
    with pytest.raises(GuideBodyError, match="xóa hết thành ống"):
        build_guide_body(v, f, **_args(seats=[SleeveSeatSpec(8.0, 3.4, "coronal", 3.0)]))
    with pytest.raises(GuideBodyError, match="ngoài sleeve"):
        build_guide_body(v, f, **_args(seats=[SleeveSeatSpec(5.0, 3.4, "coronal", 6.5)]))
    with pytest.raises(GuideBodyError, match="ngoài lưới"):
        build_guide_body(v, f, **_args(windows=[WindowSpec(_rotz(0, (200.0, 0.0, 0.0)), (4, 4, 4))]))
    with pytest.raises(GuideBodyError, match="không cắt vật liệu"):     # trong lưới nhưng nằm trong lòng răng
        build_guide_body(v, f, **_args(windows=[WindowSpec(_rotz(0, (0.0, 0.0, 5.0)), (2, 2, 2))]))
    for bad in ((3.0, 3.4, "coronal", 1.0), (5.0, 3.4, "occlusal", 1.0), (5.0, 3.4, "coronal", -1.0),
                (5.0, 0.0, "coronal", 1.0)):
        with pytest.raises(GuideBodyError):
            SleeveSeatSpec(*bad)
    with pytest.raises(TypeError):
        SleeveSeatSpec(5.0, 3.4, "coronal")     # mọi trường bắt buộc
    with pytest.raises(TypeError):
        WindowSpec(np.eye(4))


def test_4_orchestrator_fail_closed():
    v, f = _tooth()
    kw = {k: x for k, x in _args().items()}
    with pytest.raises(GuideWindowError, match="drill-stop"):
        build_guide_with_windows(v, f, seats=None, windows=[], drill_stop={"H": 5.0}, **kw)
    with pytest.raises(GuideWindowError, match="windows"):
        build_guide_with_windows(v, f, seats=None, windows=None, **kw)
    with pytest.raises(TypeError):
        build_guide_with_windows(v, f, windows=[], **kw)      # seats bắt buộc (tường minh)
    with pytest.raises(GuideWindowError, match="lạ"):
        build_guide_with_windows(v, f, seats=None, windows=[], foo=1, **kw)


# 5. hốc bậc thang: bán kính seat/kênh, vai bậc, phía apex chỉ có kênh
SEAT = SleeveSeatSpec(seat_diameter_mm=5.0, channel_diameter_mm=3.4, opening_side="coronal", shoulder_from_bottom_mm=3.0)


def test_5_stepped_seat_analytic():
    sp = _sleeve(x=12.0, inner=3.0, outer=10.0, z=4.0, height=6.0)
    body = _build(sleeves=[sp], seats=[SEAT])
    ax, p0 = np.array(sp.axis_lps), np.array(sp.bottom_center_lps)
    d = body.vertices - p0
    t_cor = -(d @ ax)                                    # coronal = -trục (z giảm)
    rho = np.linalg.norm(d - (d @ ax)[:, None] * ax, axis=1)
    rs, rc, tsh = 2.5, 1.7, 3.0
    seat_wall = (rho < rs + 0.5 * S) & (t_cor > tsh + C) & (t_cor < 6.0 - C)
    ch_wall = (rho < rc + 0.5 * S) & (t_cor < tsh - C) & (t_cor > C)
    assert seat_wall.sum() > 20 and ch_wall.sum() > 20
    assert np.abs(rho[seat_wall] - rs).max() <= C           # đoạn seat: D_seat/2 ± c
    assert np.abs(rho[ch_wall] - rc).max() <= C             # đoạn kênh: D_ch/2 ± c
    shoulder = (rho > rc + C) & (rho < rs - C) & (np.abs(t_cor - tsh) < 1.0)
    assert shoulder.sum() > 10
    assert np.abs(t_cor[shoulder] - tsh).max() <= C          # vai bậc tại t_shoulder ± c
    assert rho.min() >= rc - C                               # không vật liệu nào trong bán kính kênh (cả phía apex)
    axis = p0[None] + np.linspace(-8.0, 2.0, 21)[:, None] * ax[None]
    assert np.abs(winding(axis, body.vertices, body.faces)).max() < 0.5
    # điểm giữa thành kênh dưới vai: đặc; cùng bán kính trên vai: rỗng (hốc seat)
    probe = p0[None] + np.array([[2.1, 0, 0]]) + np.array([[0, 0, -1.5], [0, 0, -4.5]])
    assert np.round(winding(probe, body.vertices, body.faces)).tolist() == [1, 0]
    sc = body.checks["seats"][0]
    assert sc["seat_radius_min_mm"] >= rs - body.checks["tolerance_mm"]
    assert body.checks["bore_radius_nominal_mm"][0] == pytest.approx(rc)


def test_5_seat_spec_bsr_formula():
    s = seat_spec_bsr(5.0, 2.3, 0.2, 0.5, opening_side="coronal", shoulder_from_bottom_mm=0.0)
    assert s.seat_diameter_mm == pytest.approx(5.0 + 0.2 + 1.0)      # d1 + g + 2 lip
    assert s.channel_diameter_mm == pytest.approx(2.3 + 0.2)         # d2 + g


# 6. thể tích bị trừ = X·Y·(dày nắp) ± sai số lưới
def test_6_removed_volume(base, lid):
    dv = base.checks["signed_volume_mm3"] - lid.checks["signed_volume_mm3"]
    expect = 4.0 * 4.0 * THK
    cut_area = 4 * 4.0 * THK + 2 * 4.0 * 4.0
    assert abs(dv - expect) <= cut_area * C, (dv, expect)


# ---------------------------------------------------------------- cửa sổ tự sinh + preset


def test_auto_size_formula():
    assert bsr_window_auto_size(10.0, 3.0, 0.5) == pytest.approx((9.0, 9.5, 9.0))
    assert bsr_window_auto_size(8.0, 0.5, 0.5) == pytest.approx((7.2, 5.75, 2.0))     # max(2, 3T)
    assert bsr_window_auto_size(8.0, 0.5, 1.0) == pytest.approx((7.2, 6.5, 3.0))      # T = max(endo, guide)
    with pytest.raises(GuideWindowError):
        bsr_window_auto_size(0.0, 3.0, 0.5)


def test_auto_every_x_tooth():
    teeth = [ToothLandmarks(31 + i, (10.0 * i, 0.0, 0.0), (10.0 * i + 8.0, 0.0, 0.0)) for i in range(7)]
    r = auto_window_specs(teeth, guide_thickness_mm=3.0, endo_thickness_mm=0.5, every_x_tooth=3, start_index=0,
                          up_axis_lps=(0.0, 0.0, 1.0))
    assert r.selected_fdi == (31, 34, 37)
    w = r.windows[1]
    assert w.size_mm == pytest.approx((7.2, 9.5, 9.0))
    assert np.allclose(w.matrix_lps[:3, 3], (34.0, 0.0, 0.0))
    assert np.allclose(w.matrix_lps[:3, 0], (1, 0, 0)) and np.allclose(w.matrix_lps[:3, 1], (0, 0, 1))
    assert "ESTIMATED" in r.labels and "[CXM]" in r.provenance["selection_rule"]
    teeth[3] = ToothLandmarks(34, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    r2 = auto_window_specs(teeth, guide_thickness_mm=3.0, endo_thickness_mm=0.5, every_x_tooth=3, start_index=0,
                           up_axis_lps=(0.0, 0.0, 1.0))
    assert r2.selected_fdi == (31, 37) and r2.skipped[0][0] == 34
    with pytest.raises(GuideWindowError):
        auto_window_specs(teeth, guide_thickness_mm=3.0, endo_thickness_mm=0.5, every_x_tooth=3, start_index=9,
                          up_axis_lps=(0.0, 0.0, 1.0))
    with pytest.raises(GuideWindowError):
        window_matrix((0, 0, 0), (0, 0, 1), (0, 0, 2))


def test_preset_labels_and_sources(tmp_path):
    p = load_guide_preset()
    assert p.preset_source == "bsr_observed" and p.requires_doctor_confirmation is True
    assert p.window_default_size() == (10.0, 5.0, 10.0)
    assert p.value("guide.window.auto_every_x_tooth") == 3
    assert "0x1406fbc80" in p.source("guide.window.default_size_mm")
    for k in p.values:
        assert p.source(k)
    raw = json.loads((__import__("ivn.guide_window", fromlist=["PRESET_PATH"]).PRESET_PATH).read_text(encoding="utf-8"))
    raw["preset_source"] = "ivn_default"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(GuideWindowError):
        load_guide_preset(bad)
    raw["preset_source"] = "bsr_observed"
    raw["values"]["guide.offset_mm"].pop("source")
    bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(GuideWindowError):
        load_guide_preset(bad)


# ---------------------------------------------------------------- A11-26: chọn răng BSR (BSP!0x140b532d0 + 0x140b51fb0)


@pytest.mark.parametrize("implants,expect", [((4,), (1, 7)),
                                             # o={2,9}: mid=5 KHÔNG nhận cửa sổ vì cửa sổ 6 kề bên (assembly đo khoảng hở tới cửa sổ gần nhất)
                                             ((2, 9), (6,)),
                                             ((4, 5), (1, 8)),
                                             # o={0,9}: +3 -> 3 (<4), -3 -> 6 (>4); mid=4: hở trái 4-3-1=0 < 0.5 -> không
                                             ((0, 9), (3, 6)),
                                             # o={0,6}: mid=3, không bước X nào lọt; hở mỗi bên 2 >= 0.5 -> mid; sau implant cuối 9
                                             ((0, 6), (3, 9))])
def test_bsr_window_selection_analytic(implants, expect):
    assert select_window_teeth(range(10), implants, 3) == expect


def test_bsr_window_selection_edges():
    assert select_window_teeth(range(10), (), 3) == ()
    assert select_window_teeth([0, 1, 2], (5,), 3) == (0,)      # S = {0,1,2,5}: implant rank 3 -> rank 0
    # răng implant không có mặt vẫn được đếm (S = hợp): 4 răng 0,1,3,4 + implant 2 -> rank đủ 0..4, X=2 -> rank 0 và 4
    assert select_window_teeth([0, 1, 3, 4], (2,), 2) == (0, 4)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(GuideWindowError):
            select_window_teeth(range(4), (1,), bad)


def test_arch_ordinal():
    assert [arch_ordinal(x) for x in (18, 11, 21, 28, 48, 41, 31, 38)] == [0, 7, 8, 15, 0, 7, 8, 15]
    assert [arch_ordinal(x) for x in (15, 14, 24, 25)] == [3, 4, 11, 12]       # nhóm preset = 4 răng tiền hàm
    with pytest.raises(GuideWindowError):
        arch_ordinal(51)


def _arch(fdis):
    return [ToothLandmarks(n, (10.0 * i, 0.0, 0.0), (10.0 * i + 8.0, 0.0, 0.0)) for i, n in enumerate(fdis)]


def test_auto_bsr_anchored_on_implant():
    fdis = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32)                        # thứ tự 0..9
    r = auto_window_specs(_arch(fdis), guide_thickness_mm=3.0, endo_thickness_mm=0.5, every_x_tooth=3,
                          implant_fdi=(44,), up_axis_lps=(0.0, 0.0, 1.0))
    assert r.selected_fdi == (47, 41)                                        # implant ở rank 4 -> rank 1 và 7
    assert "0x140b51fb0" in r.provenance["selection_rule"] and r.provenance["start_index"] is None
    kw = dict(guide_thickness_mm=3.0, endo_thickness_mm=0.5, every_x_tooth=3, up_axis_lps=(0.0, 0.0, 1.0))
    for bad in ({}, {"implant_fdi": (44,), "start_index": 0}, {"implant_fdi": ()}, {"implant_fdi": (14,)}):
        with pytest.raises(GuideWindowError):
            auto_window_specs(_arch(fdis), **kw, **bad)
    with pytest.deprecated_call():
        auto_window_specs(_arch(fdis), **kw, start_index=0)


def test_bsr_window_position_in_tooth_frame():
    p = load_guide_preset()
    size = (7.2, 9.5, 9.0)
    assert np.allclose(bsr_window_local_offset(5, size, p), (0.0, 1.5 - 4.75, 4.5 - 1.0))
    assert np.allclose(bsr_window_local_offset(4, size, p), (0.0, 1.0 - 4.75, 4.5 - 1.0))
    frame = _rotz(90.0, (1.0, 2.0, 3.0))
    teeth = _arch((47, 46, 45, 44))
    teeth[0] = ToothLandmarks(47, (0.0, 0.0, 0.0), (8.0, 0.0, 0.0), frame)
    r = auto_window_specs(teeth, guide_thickness_mm=3.0, endo_thickness_mm=0.5, every_x_tooth=3, implant_fdi=(44,),
                          up_axis_lps=(0.0, 0.0, 1.0))
    assert r.selected_fdi == (47,) and r.provenance["bsr_placed_fdi"] == (47,)
    # xoay 90° quanh z: Y cục bộ (-3.25) -> +X thế giới (3.25); thứ tự 1 không thuộc nhóm nên delta = 1.5
    assert np.allclose(r.windows[0].matrix_lps[:3, 3], (1.0 + 3.25, 2.0, 3.0 + 3.5))
