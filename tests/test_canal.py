"""Test K2 (ivn/canal.py) — đáp án giải tích; phantom SYNTHETIC, không dữ liệu bệnh nhân."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.canal import (
    CanalPath,
    canal_to_labelmap,
    centerline_from_mask,
    implant_canal_clearance_from_implant,
    implant_canal_clearance_mm,
)
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import GeometryError, Implant, clearance_to_structure
from ivn.geom.grid import LabelMap


def _affine(spacing, origin, rot=None):
    a = np.eye(4)
    r = np.eye(3) if rot is None else rot
    a[:3, :3] = r @ np.diag(spacing)
    a[:3, 3] = origin
    return a


def _rot(deg_z, deg_x):
    z, x = math.radians(deg_z), math.radians(deg_x)
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    return rz @ rx


def _arc_pts(n, R=10.0, ang=math.pi / 2):
    th = np.linspace(0, ang, n)
    return np.c_[R * np.cos(th), R * np.sin(th), 0 * th]


# ---------------------------------------------------------------- spline
def test_spline_passes_through_control_points():
    pts = _arc_pts(7) + np.array([0, 0, 1.0]) * np.arange(7)[:, None] * 0.3
    for alpha in (0.0, 0.5, 1.0):
        p = CanalPath(pts, 1.0, alpha=alpha)
        for i in range(6):
            assert np.allclose(p.evaluate(i, 0.0), pts[i], atol=1e-12)
            assert np.allclose(p.evaluate(i, 1.0), pts[i + 1], atol=1e-12)
        s = p.sample(0.5)
        assert np.allclose(s.points[0], pts[0]) and np.allclose(s.points[-1], pts[-1])


def test_straight_line_length_exact_and_arc_uniform():
    p = CanalPath([[0, 0, 0], [3, 4, 0]], 1.0)
    assert p.length_mm() == pytest.approx(5.0, abs=1e-12)
    s = p.sample(0.5)
    assert s.total_length_mm == pytest.approx(5.0, abs=1e-12)
    assert np.allclose(np.diff(s.arc_mm), 0.5)
    assert np.allclose(s.tangents, [0.6, 0.8, 0.0], atol=1e-9)
    # điểm cuối luôn có mặt khi chiều dài không chia hết bước
    s2 = p.sample(0.7)
    assert s2.arc_mm[-1] == pytest.approx(5.0) and np.allclose(s2.points[-1], [3, 4, 0])


def test_arc_length_converges_to_pi_R_over_2():
    errs = []
    for n in (5, 9, 17, 33):
        p = CanalPath(_arc_pts(n), 1.0)
        errs.append(abs(p.length_mm() / (math.pi * 10 / 2) - 1))
    assert errs[0] > errs[1] > errs[2] > errs[3]
    assert errs[2] < 1e-4 and errs[0] < 5e-3


def test_sampling_uniform_in_arc_on_curve():
    p = CanalPath(_arc_pts(9), 1.0)
    s = p.sample(0.3)
    chord = np.linalg.norm(np.diff(s.points, axis=0), axis=1)
    assert np.allclose(chord[:-1], 0.3, rtol=2e-3)
    assert np.allclose(np.linalg.norm(s.tangents, axis=1), 1.0)
    # tiếp tuyến của cung tròn vuông góc bán kính
    # (hai đầu có ghost point phản xạ nên tiếp tuyến lệch ~5° — chỉ kiểm phần trong)
    mid = (s.arc_mm > 0.2 * s.total_length_mm) & (s.arc_mm < 0.8 * s.total_length_mm)
    assert np.max(np.abs(np.sum(s.points[mid, :2] * s.tangents[mid, :2], axis=1))) < 0.05 * 10


def test_transport_frames_orthonormal():
    p = CanalPath(_arc_pts(9) + np.array([0, 0, 1.0]) * np.arange(9)[:, None], 1.0)
    s, n, b = p.transport_frames(0.5)
    assert np.allclose(np.sum(n * s.tangents, axis=1), 0, atol=1e-9)
    assert np.allclose(np.linalg.norm(n, axis=1), 1) and np.allclose(np.linalg.norm(b, axis=1), 1)
    assert np.allclose(np.sum(n * b, axis=1), 0, atol=1e-9)


def test_pathological_inputs_raise():
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0]], 1.0)
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0], [0, 0, 0], [1, 0, 0]], 1.0)
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0], [np.nan, 0, 0]], 1.0)
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0], [1, 0, 0]], 0.0)
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0], [1, 0, 0]], [1.0])
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0], [1, 0, 0]], 1.0, alpha=2.0)
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0], [1, 0, 0]], 1.0, source="ai")
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0], [1, 0, 0]], 1.0).sample(0.0)
    with pytest.raises(GeometryError):  # bán kính đổi nhanh hơn quãng đường
        CanalPath([[0, 0, 0], [1, 0, 0]], [1.0, 3.0]).sample(0.1)


# ---------------------------------------------------------------- rasterize
@pytest.mark.parametrize("rot", [None, _rot(30, 20)])
def test_rasterize_straight_tube_volume(rot):
    r, L = 3.0, 20.0
    sp = (0.4, 0.4, 0.4)
    shape = (80, 80, 80)
    origin = np.array([-16.0, -16.0, -16.0])
    aff = _affine(sp, (rot @ origin) if rot is not None else origin, rot)
    # đường ống trong hệ LPS: dọc trục y của lưới (qua rot nếu có)
    r3 = np.eye(3) if rot is None else rot
    a = r3 @ np.array([0.0, -L / 2, 0.0])
    b = r3 @ np.array([0.0, L / 2, 0.0])
    lm = canal_to_labelmap(CanalPath([a, b], r), LabelMap(np.zeros(shape, bool), aff))
    vol = lm.data.sum() * np.prod(sp)
    expect = math.pi * r * r * L + 4.0 / 3.0 * math.pi * r ** 3  # kèm hai bán cầu
    assert vol == pytest.approx(expect, rel=0.02)
    # trọng tâm mask = trung điểm
    idx = np.argwhere(lm.data)[:, ::-1].astype(float)
    cen = (aff @ np.c_[idx, np.ones(len(idx))].T)[:3].T.mean(axis=0)
    assert np.allclose(cen, (a + b) / 2, atol=0.05)


def test_rasterize_fail_closed_outside_grid():
    ref = LabelMap(np.zeros((10, 10, 10), bool), _affine((1, 1, 1), (0, 0, 0)))
    with pytest.raises(GeometryError):
        canal_to_labelmap(CanalPath([[1, 5, 5], [20, 5, 5]], 1.0), ref)
    lm = canal_to_labelmap(CanalPath([[1, 5, 5], [20, 5, 5]], 1.0), ref, allow_clip=True)
    assert lm.data.any()
    with pytest.raises(GeometryError):
        canal_to_labelmap(CanalPath([[100, 5, 5], [120, 5, 5]], 1.0), ref, allow_clip=True)


# ---------------------------------------------------------------- clearance
STRAIGHT = CanalPath([[0, -20, 0], [0, 20, 0]], 1.25)


def test_clearance_parallel_axis():
    d, ri = 6.0, 2.0
    c = implant_canal_clearance_mm(
        STRAIGHT, platform_lps=[d, -5, 0], axis=[0, 1, 0], length_mm=10, radius_mm=ri,
    )
    assert c.clearance_mm == pytest.approx(d - ri - 1.25, abs=1e-9)
    assert c.centerline_distance_mm == pytest.approx(d)
    assert not c.collides


def test_clearance_perpendicular_skew():
    # implant dọc x ở y=3, z=5 (cách ống 5 theo z): lateral, điểm gần nhất ở thân
    c = implant_canal_clearance_mm(
        STRAIGHT, platform_lps=[-4, 3, 5], axis=[1, 0, 0], length_mm=8, radius_mm=1.0,
    )
    assert c.clearance_mm == pytest.approx(5.0 - 1.0 - 1.25, abs=1e-9)
    assert c.exactness == "exact_lateral"
    assert c.canal_point_lps[1] == pytest.approx(3.0, abs=1e-6)
    assert c.canal_arc_mm == pytest.approx(23.0, abs=1e-6)  # y=3 từ y=-20


def test_clearance_penetration_negative():
    c = implant_canal_clearance_mm(
        STRAIGHT, platform_lps=[1.0, -5, 0], axis=[0, 1, 0], length_mm=10, radius_mm=1.0,
    )
    assert c.clearance_mm == pytest.approx(1.0 - 1.0 - 1.25)
    assert c.collides


def test_clearance_end_cap_is_conservative():
    # implant dọc trục y, đầu apex hướng tới ống đặt ngang: khoảng cách thật của trụ đầu phẳng
    # = (khoảng cách tâm) - r_c khi ở trên trục; capsule trừ thêm r_i => bảo thủ
    ring = CanalPath([[-20, 10, 0], [20, 10, 0]], 1.0)  # dọc x tại y=10
    c = implant_canal_clearance_mm(
        ring, platform_lps=[0, -10, 0], axis=[0, 1, 0], length_mm=10, radius_mm=2.0,
    )
    assert c.exactness == "lower_bound_end_cap"
    # đáp án giải tích: khoảng cách tâm apex->trục = 0 (apex ở y=0) => 10 - 2 - 1 = 7
    assert c.clearance_mm == pytest.approx(7.0, abs=1e-6)
    # khoảng cách thật của mặt phẳng đầu (phẳng) tới ống: 10 - 1 = 9 >= 7
    assert c.clearance_mm <= 9.0


def test_clearance_curved_canal_analytic():
    # ống cung tròn bán kính 15 trong mặt xy, tâm gốc; implant dọc z qua điểm trong mặt phẳng
    th = np.linspace(0, math.pi / 2, 33)
    canal = CanalPath(np.c_[15 * np.cos(th), 15 * np.sin(th), 0 * th], 1.2)
    # implant nằm ngang trục z tại (x,y)=(15cos45, 15sin45) + lệch hướng ra ngoài 5 mm
    u = np.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0])
    base = 20.0 * u
    c = implant_canal_clearance_mm(
        canal, platform_lps=base - [0, 0, 4], axis=[0, 0, 1], length_mm=8, radius_mm=1.5,
    )
    exact = 5.0 - 1.5 - 1.2
    assert c.clearance_mm <= exact + 2e-3          # cận dưới bảo thủ
    assert c.clearance_mm >= exact - 0.03
    assert c.clearance_estimate_mm >= c.clearance_mm


def test_clearance_tapered_implant_matches_dense_bruteforce():
    canal = CanalPath(_arc_pts(9, R=12) + [0, 0, 0], [1.0, 1.1, 1.2, 1.3, 1.3, 1.2, 1.1, 1.0, 1.0])
    kw = dict(platform_lps=[5.0, 8.0, 6.0], axis=[0.2, -0.3, -0.93], length_mm=10.0,
              radius_mm=2.0, apex_radius_mm=1.2)
    c = implant_canal_clearance_mm(canal, **kw)
    # brute force: lưới (λ, s) mịn
    ax = np.array(kw["axis"]) / np.linalg.norm(kw["axis"])
    bp, brad, _, _ = canal.bounded_polyline(0.002, conservative=False)
    class _S:  # điểm giữa các mẫu mịn + bán kính (max hai đầu)
        points = 0.5 * (bp[:-1] + bp[1:])
        radii = brad
    s = _S
    lam = np.linspace(0, 1, 401)
    a = np.array(kw["platform_lps"])[None] + lam[:, None] * ax * 10.0
    ri = 2.0 + lam * (1.2 - 2.0)
    dist = np.linalg.norm(a[:, None, :] - s.points[None], axis=2)
    brute = (dist - ri[:, None] - s.radii[None]).min()
    assert c.clearance_mm <= brute + 1e-9
    assert c.clearance_mm >= brute - 0.03
    assert c.exactness == "lower_bound"


def test_clearance_from_implant_and_validation():
    imp = Implant(entry_lps=(6.0, -5.0, 0.0), apex_lps=(6.0, 5.0, 0.0), diameter_mm=4.0)
    c = implant_canal_clearance_from_implant(STRAIGHT, imp)
    assert c.clearance_mm == pytest.approx(6.0 - 2.0 - 1.25)
    with pytest.raises(GeometryError):
        implant_canal_clearance_mm(STRAIGHT, platform_lps=[0, 0, 0], axis=[0, 0, 0], length_mm=5,
                                   radius_mm=1)
    with pytest.raises(GeometryError):
        implant_canal_clearance_mm(STRAIGHT, platform_lps=[0, 0, 0], axis=[1, 0, 0], length_mm=-5,
                                   radius_mm=1)
    with pytest.raises(GeometryError):
        implant_canal_clearance_mm(STRAIGHT, platform_lps=[np.nan, 0, 0], axis=[1, 0, 0],
                                   length_mm=5, radius_mm=1)


# ---------------------------------------------------------------- centerline từ mask
def _tube_mask(centre_fn, r, sp=0.4, shape=(70, 70, 70), origin=(-14, -14, -14)):
    aff = _affine((sp,) * 3, origin)
    k, j, i = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    xyz = (aff[:3, :3] @ np.stack([i, j, k]).reshape(3, -1)).T + aff[:3, 3]
    d = centre_fn(xyz)
    return LabelMap((d <= r).reshape(shape), aff), sp


def _dist_to_segment(pts, a, b):
    ab = b - a
    t = np.clip((pts - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


def test_centerline_straight_tube():
    a, b = np.array([-10.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])
    lm, sp = _tube_mask(lambda x: _dist_to_segment(x, a, b), 2.0)
    path = centerline_from_mask(lm, [-9.0, 0, 0], [9.0, 0, 0])
    smp = path.sample(0.2)
    dev = _dist_to_segment(smp.points, a, b).max()
    assert dev <= sp
    assert np.all(np.abs(smp.radii - 2.0) <= sp)
    assert path.source == "from_mask" and path.provenance["confirmed"] is False


def test_centerline_oblique_tube():
    a, b = np.array([-9.0, -7.0, -5.0]), np.array([9.0, 7.0, 5.0])
    lm, sp = _tube_mask(lambda x: _dist_to_segment(x, a, b), 2.0)
    path = centerline_from_mask(lm, a * 0.9, b * 0.9)
    smp = path.sample(0.2)
    assert _dist_to_segment(smp.points, a, b).max() <= sp
    assert np.all(np.abs(smp.radii - 2.0) <= sp)


def test_centerline_arc_tube_and_comparison_with_edt_clearance():
    R, r = 10.0, 1.8

    def fn(x):  # khoảng cách tới cung 0..90° của đường tròn bán kính R trong mặt xy tại z=0
        ang = np.clip(np.arctan2(x[:, 1], x[:, 0]), 0, math.pi / 2)
        c = np.c_[R * np.cos(ang), R * np.sin(ang), np.zeros(len(x))]
        return np.linalg.norm(x - c, axis=1)

    lm, sp = _tube_mask(fn, r, origin=(-4, -4, -14))
    st, en = [R * 0.999, 0.0, 0.0], [0.0, R * 0.999, 0.0]
    path = centerline_from_mask(lm, st, en)
    smp = path.sample(0.2)
    rad_dev = np.abs(np.hypot(smp.points[:, 0], smp.points[:, 1]) - R)
    assert rad_dev.max() <= sp and np.abs(smp.points[:, 2]).max() <= sp
    assert np.all(np.abs(smp.radii - r) <= sp)

    # So sánh với cách cũ (EDT trên mask) trên cùng phantom
    vol = Volume(np.zeros(lm.shape, np.float32), np.array(lm.affine), lm.spacing, "synthetic")
    tube_from_path = canal_to_labelmap(path, lm, allow_clip=True)
    imp = Implant(entry_lps=(12.0, 12.0, 6.0), apex_lps=(12.0, 12.0, -2.0), diameter_mm=3.0)
    old = clearance_to_structure(imp, lm, vol, error_budget_mm=0.0, structure_name="canal")
    new = implant_canal_clearance_from_implant(path, imp)
    ana_dist = math.hypot(12, 12) - R  # tâm implant cách cung theo hướng xuyên tâm
    ana = ana_dist - 1.5 - r
    assert new.clearance_mm <= ana                 # from_mask: bảo thủ, không bao giờ cao hơn thật
    assert new.clearance_mm >= ana - 3 * sp        # nhưng không quá thô
    assert abs(old["value_mm"] - ana) <= 1.5 * sp
    assert new.clearance_mm <= old["value_mm"] + 1e-9
    assert tube_from_path.data.sum() > 0
    # va chạm: cách cũ kẹp về 0, cách mới trả giá trị âm (độ sâu xuyên)
    imp2 = Implant(entry_lps=(8.0, 8.0, 6.0), apex_lps=(8.0, 8.0, -2.0), diameter_mm=3.0)
    old2 = clearance_to_structure(imp2, lm, vol, error_budget_mm=0.0, structure_name="canal")
    new2 = implant_canal_clearance_from_implant(path, imp2)
    assert old2["collision"] and old2["value_mm"] == 0.0
    assert new2.clearance_mm <= math.hypot(8, 8) - R - 1.5 - r + 1e-9
    assert new2.collides


def test_centerline_fail_closed():
    a, b = np.array([-10.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])
    lm, _ = _tube_mask(lambda x: _dist_to_segment(x, a, b), 2.0)
    with pytest.raises(GeometryError):
        centerline_from_mask(lm, [-9, 8, 0], [9, 0, 0])      # start ngoài mask
    with pytest.raises(GeometryError):
        centerline_from_mask(lm, [-9, 0, 0], [999, 0, 0])    # end ngoài lưới
    with pytest.raises(GeometryError):
        centerline_from_mask(lm, [1, 0, 0], [1.01, 0, 0])    # cùng voxel
    empty = LabelMap(np.zeros((5, 5, 5), bool), np.eye(4))
    with pytest.raises(GeometryError):
        centerline_from_mask(empty, [0, 0, 0], [1, 1, 1])
    # hai ống rời nhau → không liên thông
    data = lm.data.copy()
    data[:, :, 34:37] = False
    lm2 = LabelMap(data, lm.affine)
    with pytest.raises(GeometryError):
        centerline_from_mask(lm2, [-9, 0, 0], [9, 0, 0])
    with pytest.raises(GeometryError):
        centerline_from_mask(lm, [-9, 0, 0], [9, 0, 0], max_voxels=10)


# ---------------------------------------------------------------- hồi quy K2R (cận dưới bảo thủ)
def _fine_brute_gap(path, platform, axis, length, ri):
    """Khoảng cách tham chiếu độc lập: lưới (λ, điểm cung) rất mịn trên spline (bán kính bảo thủ=ước lượng)."""
    bp, brad, bound, _ = path.bounded_polyline(0.001, conservative=False)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    lam = np.linspace(0, 1, 801)
    a = np.asarray(platform, float)[None] + lam[:, None] * ax * length
    best = np.inf
    for chunk in np.array_split(np.arange(len(bp)), 20):
        d = np.linalg.norm(a[:, None, :] - bp[chunk][None], axis=2)
        best = min(best, (d - ri - brad[np.minimum(chunk, len(brad) - 1)][None]).min())
    return best


def test_k2r_s_curve_independent_of_any_caller_step():
    th = np.linspace(0, 2 * np.pi, 9)
    pts = np.column_stack([3 * th, 3 * np.sin(th), 0 * th])
    path = CanalPath(pts, 1.0)
    kw = dict(platform_lps=(pts[2, 0], pts[2, 1] - 6, 0), axis=(0, 1, 0), length_mm=6.0, radius_mm=1.0)
    ref = _fine_brute_gap(path, kw["platform_lps"], kw["axis"], 6.0, 1.0)
    c = implant_canal_clearance_mm(path, **kw)
    assert c.clearance_mm <= ref + 1e-6
    assert c.clearance_mm >= ref - 0.05
    assert c.polyline_error_bound_mm <= 0.0101
    # tol thô hơn vẫn là cận dưới
    c2 = implant_canal_clearance_mm(path, polyline_tol_mm=0.2, **kw)
    assert c2.clearance_mm <= ref + 1e-6 and c2.polyline_error_bound_mm <= 0.2001


@pytest.mark.parametrize("tol", [0.002, 0.01, 0.05, 0.3])
def test_k2r_arc_R10_convex_side_never_above_truth(tol):
    th = np.linspace(0, np.pi, 5)
    path = CanalPath(np.column_stack([10 * np.cos(th), 10 * np.sin(th), 0 * th]), 1.0)
    kw = dict(platform_lps=(0, 20.0, 5.0), axis=(0, 0, -1), length_mm=10.0, radius_mm=1.0)
    ref = _fine_brute_gap(path, kw["platform_lps"], kw["axis"], 10.0, 1.0)
    c = implant_canal_clearance_mm(path, polyline_tol_mm=tol, **kw)
    assert c.clearance_mm <= ref + 1e-6
    assert ref - c.clearance_mm <= 3 * tol + 0.01
    assert c.polyline_error_bound_mm <= tol * 1.0001


def test_bound_is_proven_cubic_bound():
    # độ lệch cung–polyline đo trực tiếp <= cận công bố
    th = np.linspace(0, 2 * np.pi, 7)
    path = CanalPath(np.column_stack([5 * np.cos(th), 5 * np.sin(th), th]), 1.0)
    for tol in (0.3, 0.05, 0.01):
        poly, _, bound, _ = path.bounded_polyline(tol)
        fine = path.sample(0.01).points
        # khoảng cách mỗi điểm cung tới polyline
        d = np.full(len(fine), np.inf)
        for a, b in zip(poly[:-1], poly[1:]):
            ab = b - a
            t = np.clip(((fine - a) @ ab) / (ab @ ab), 0, 1)
            d = np.minimum(d, np.linalg.norm(fine - (a + t[:, None] * ab), axis=1))
        assert d.max() <= bound + 1e-9 <= tol + 1e-9


@pytest.mark.parametrize("spacing", [(0.3, 0.3, 0.3), (0.3, 0.4, 0.6), (0.5, 0.5, 1.0), (0.25, 0.25, 1.2)])
@pytest.mark.parametrize("r", [1.0, 1.5, 2.5])
def test_k2r_anisotropic_mask_clearance_is_lower_bound(spacing, r):
    sx, sy, sz = spacing
    shape = (int(32 / sz), int(32 / sy), int(40 / sx))
    aff = _affine(spacing, (-20.0, -16.0, -16.0))
    k, j, i = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    xyz = (aff[:3, :3] @ np.stack([i, j, k]).reshape(3, -1)).T + aff[:3, 3]
    a, b = np.array([-14.0, 0.0, 0.0]), np.array([14.0, 0.0, 0.0])
    lm = LabelMap((_dist_to_segment(xyz, a, b) <= r).reshape(shape), aff)
    path = centerline_from_mask(lm, [-12.0, 0, 0], [12.0, 0, 0])
    for off_y, ri in ((r + 1.0 + 1.0, 1.0), (r + 3.0, 1.5)):
        truth = off_y - ri - r  # trụ implant song song trục x
        c = implant_canal_clearance_mm(
            path, platform_lps=[-4, off_y, 0], axis=[1, 0, 0], length_mm=8.0, radius_mm=ri
        )
        assert c.clearance_mm <= truth + 1e-9, (spacing, r, c.clearance_mm, truth)
        assert c.clearance_mm >= truth - 4 * max(spacing)  # bảo thủ nhưng không vô nghĩa
    assert path.axis_error_mm >= max(spacing)
    assert np.all(path.radii_upper_mm >= r - 1e-9)       # cận trên thật sự >= bán kính thật
    assert np.all(path.conservative_radii_mm >= r)


def test_rasterize_is_superset_of_true_tube():
    r, sp = 2.0, 0.4
    aff = _affine((sp,) * 3, (-10.0, -10.0, -10.0))
    shape = (50, 50, 50)
    a, b = np.array([-6.0, -1.0, 0.5]), np.array([6.0, 2.0, -0.5])
    lm = canal_to_labelmap(CanalPath([a, b], r), (aff, shape))
    k, j, i = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    xyz = (aff[:3, :3] @ np.stack([i, j, k]).reshape(3, -1)).T + aff[:3, 3]
    truth = (_dist_to_segment(xyz, a, b) <= r).reshape(shape)
    assert not np.any(truth & ~lm.data)
    # và thừa không đáng kể (< 3 % thể tích)
    assert lm.data.sum() <= truth.sum() * 1.03


def test_numeric_params_reject_bool_and_str():
    P = CanalPath([[0, 0, 0], [10, 0, 0]], 1.0)
    for bad in (True, "1", "1.0", b"1", None):
        with pytest.raises(GeometryError):
            P.sample(bad)
        with pytest.raises(GeometryError):
            CanalPath([[0, 0, 0], [10, 0, 0]], bad)
        with pytest.raises(GeometryError):
            implant_canal_clearance_mm(P, platform_lps=(5, 5, 0), axis=(0, -1, 0), length_mm=bad, radius_mm=1)
        with pytest.raises(GeometryError):
            implant_canal_clearance_mm(P, platform_lps=(5, 5, 0), axis=(0, -1, 0), length_mm=3, radius_mm=bad)
        if bad is not None:  # None = "không có đường kính đáy" (trụ)
            with pytest.raises(GeometryError):
                implant_canal_clearance_mm(P, platform_lps=(5, 5, 0), axis=(0, -1, 0), length_mm=3,
                                           radius_mm=1, apex_radius_mm=bad)
        with pytest.raises(GeometryError):
            implant_canal_clearance_mm(P, platform_lps=(5, 5, 0), axis=(0, -1, 0), length_mm=3,
                                       radius_mm=1, polyline_tol_mm=bad)
    with pytest.raises(GeometryError):
        CanalPath([[0, 0, 0], [10, 0, 0]], 1.0, alpha=True)
    with pytest.raises(GeometryError):
        CanalPath(np.array([[False, False, False], [True, True, True]]), 1.0)
    with pytest.raises(GeometryError):
        implant_canal_clearance_mm(P, platform_lps=("5", 5, 0), axis=(0, -1, 0), length_mm=3, radius_mm=1)
