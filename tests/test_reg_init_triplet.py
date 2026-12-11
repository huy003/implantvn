"""Test K16: khởi tạo bộ ba (tất định, đáp án giải tích) + thống kê khoảng cách. 100% synthetic."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.geom.phantom_ios import make_ios_cbct_phantom
from ivn.reg_init_triplet import TripletInitError, triplet_initial_pose
from ivn.reg_metrics import SurfaceMetricsError, surface_distance_stats

KW = dict(method="ivn_edge_1map", edge_tol_mm=3.0, inlier_tol_mm=0.3, min_edge_mm=15.0, max_edge_mm=70.0, n_keypoints=45,
          min_inlier_fraction=0.5, ambiguity_score_ratio=0.9, distinct_angle_deg=10.0,
          distinct_shift_mm=8.0, mirror_score_ratio=0.9)


def _samples(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = np.linalg.norm(cr, axis=1)
    fi = rng.choice(len(f), size=n, p=ar / ar.sum())
    u = rng.random((n, 2))
    fl = u.sum(1) > 1
    u[fl] = 1 - u[fl]
    return a[fi] + u[:, :1] * (b - a)[fi] + u[:, 1:] * (c - a)[fi], cr[fi] / ar[fi, None]


def _case(angle, seed=7):
    rng = np.random.default_rng(seed)
    ph = make_ios_cbct_phantom(missing_teeth=(2, 7), seed=0, noise_sd_mm=0.0)
    v, f = ph["cbct_surface_vertices"], ph["cbct_surface_faces"]
    dst, dn = _samples(v, f, 6000, rng)
    src, sn = _samples(v, f, 3000, rng)
    axis = np.array([0.3, -0.5, 0.8])
    axis /= np.linalg.norm(axis)
    r = Rotation.from_rotvec(np.radians(angle) * axis).as_matrix()
    t = np.array([4.0, -3.0, 2.0])
    return src @ r.T + t, sn @ r.T, dst, dn, r, t


def _mat_err(res, r, t):
    """Sai số của biến đổi ước lượng so với nghịch đảo (r,t): đo trên 3 điểm tham chiếu."""
    ref = np.array([[10.0, 5.0, -20.0], [-15.0, 10.0, -25.0], [0.0, -12.0, -18.0]])
    moved = ref @ r.T + t
    back = moved @ res.transform[:3, :3].T + res.transform[:3, 3]
    return float(np.sqrt(np.mean(np.sum((back - ref) ** 2, axis=1))))


@pytest.mark.parametrize("angle", [60.0, 150.0])
def test_triplet_recovers_large_rotation_within_icp_basin(angle):
    src, sn, dst, dn, r, t = _case(angle)
    res = triplet_initial_pose(src, sn, dst, dn, **KW)
    assert res.ok and res.n_inliers >= 3
    assert np.linalg.det(res.transform[:3, :3]) == pytest.approx(1.0, abs=1e-9)
    assert _mat_err(res, r, t) < 4.0  # trong bán kính hội tụ ICP (benchmark: ICP sau đó -> 0.00 mm)


def test_triplet_deterministic():
    src, sn, dst, dn, _, _ = _case(90.0)
    a = triplet_initial_pose(src, sn, dst, dn, **KW)
    b = triplet_initial_pose(src, sn, dst, dn, **KW)
    assert np.array_equal(a.transform, b.transform) and a.n_inliers == b.n_inliers


def test_triplet_fail_closed_inputs():
    src, sn, dst, dn, _, _ = _case(30.0)
    bad = dict(KW)
    bad["edge_tol_mm"] = float("nan")
    with pytest.raises(TripletInitError):
        triplet_initial_pose(src, sn, dst, dn, **bad)
    with pytest.raises(TripletInitError):
        triplet_initial_pose(src[:2], sn[:2], dst, dn, **KW)
    with pytest.raises(TypeError):  # dung sai bắt buộc, không mặc định
        triplet_initial_pose(src, sn, dst, dn)
    far = triplet_initial_pose(src, sn, dst, dn, **dict(KW, min_edge_mm=500.0, max_edge_mm=900.0))
    assert not far.ok and np.array_equal(far.transform, np.eye(4))


def test_surface_stats_analytic():
    dst = np.array([[0.0, 0, 0], [10, 0, 0], [20, 0, 0]])
    src = np.array([[0.0, 0.3, 0], [10, 0.4, 0], [20, 0, 0.5], [50, 0, 0]])
    s = surface_distance_stats(src, np.eye(4), dst, match_radius_mm=2.0)
    assert s.n_matched == 3 and s.matched_fraction == pytest.approx(0.75)
    assert s.max_mm == pytest.approx(0.5) and s.min_mm == pytest.approx(0.3)
    assert s.mean_mm == pytest.approx(0.4) and s.rms_mm == pytest.approx(np.sqrt((0.09 + 0.16 + 0.25) / 3))
    none = surface_distance_stats(src + 100.0, np.eye(4), dst, match_radius_mm=1.0)
    assert none.rms_mm is None and none.matched_fraction == 0.0  # không trả 0 khi không tính được
    with pytest.raises(SurfaceMetricsError):
        surface_distance_stats(src, np.eye(4), dst, match_radius_mm=0.0)


def test_default_reg_unchanged_no_import_side_effect():
    import ivn.reg as reg
    src = open(reg.__file__, encoding="utf-8").read()
    assert "reg_init_triplet" not in src and "reg_metrics" not in src  # reg.py không bị đụng: hành vi mặc định bit-identical


def _bsr_decoded_pair_distance(a, b):
    """Mô phỏng quy tắc ĐÃ GIẢI MÃ của `0x140e18670` (R_B_verification #6), KHÔNG chạy BlueSky:
    khoảng cách đoạn-đoạn giữa hai trục (Ericson); nếu 1-|cos|<1e-5 trả luôn khoảng cách trục-trục (không trừ r).
    (Nhánh không song song dựng dải phẳng +-r, không mô phỏng ở đây: chỉ test nhánh song song.)"""
    from ivn.multi_implant import _seg_seg_dist
    p1 = np.array(a.platform_lps); q1 = p1 + a.length_mm * np.array(a.axis_lps)
    p2 = np.array(b.platform_lps); q2 = p2 + b.length_mm * np.array(b.axis_lps)
    cosv = abs(float(np.dot(a.axis_lps, b.axis_lps)))
    assert 1.0 - cosv < 1e-5
    return _seg_seg_dist(p1, q1, p2, q2)


def test_parallel_implants_imvn_surface_distance_vs_decoded_bsr_axis_rule():
    from ivn.multi_implant import ImplantSolid, implant_surface_distance_mm
    z = (0.0, 0.0, 1.0)
    a = ImplantSolid.cylinder("a", (0, 0, 0), z, 10.0, 4.0)
    b = ImplantSolid.cylinder("b", (5, 0, 0), z, 10.0, 4.0)
    sim_bsr = _bsr_decoded_pair_distance(a, b)
    true_surface = implant_surface_distance_mm(a, b).distance_mm
    assert sim_bsr == pytest.approx(5.0, abs=1e-9)          # tính từ công thức, không gõ tay
    assert true_surface == pytest.approx(5.0 - 2.0 - 2.0, abs=1e-6)
    assert sim_bsr - true_surface == pytest.approx(4.0, abs=1e-6)  # BSR-mô phỏng đo LỚN hơn r1+r2: không bảo thủ


def _ellipse(n, rng, closed, a=30.0, b=20.0):
    th = rng.random(n) * (2 * np.pi if closed else np.pi)
    z = rng.random(n) * 10.0
    p = np.stack([a * np.cos(th), b * np.sin(th), z], axis=1)
    nr = np.stack([np.cos(th) / a, np.sin(th) / b, np.zeros(n)], axis=1)
    return p, nr / np.linalg.norm(nr, axis=1, keepdims=True)


def test_symmetric_cylinder_is_not_ok_ambiguous():
    rng = np.random.default_rng(3)
    th = rng.random(2000) * 2 * np.pi
    z = rng.random(2000) * 10.0
    cyl = np.stack([25 * np.cos(th), 25 * np.sin(th), z], axis=1)
    cn = np.stack([np.cos(th), np.sin(th), np.zeros(2000)], axis=1)
    th2 = rng.random(4000) * 2 * np.pi
    z2 = rng.random(4000) * 10.0
    d = np.stack([25 * np.cos(th2), 25 * np.sin(th2), z2], axis=1)
    dn = np.stack([np.cos(th2), np.sin(th2), np.zeros(4000)], axis=1)
    res = triplet_initial_pose(cyl, cn, d, dn, **KW)
    assert not res.ok and (res.ambiguous or res.mirror_competes)
    assert res.candidates == () and np.array_equal(res.transform, np.eye(4))


def test_mirror_image_target_is_not_ok():
    src, sn, dst, dn, _, _ = _case(0.0)
    m = np.diag([-1.0, 1.0, 1.0])
    res = triplet_initial_pose(src, sn, dst @ m.T, dn @ m.T, **KW)
    assert not res.ok and res.mirror_competes


def test_degenerate_and_unrelated_inputs_not_ok():
    rng = np.random.default_rng(5)
    line = np.stack([np.linspace(0, 80, 200), np.zeros(200), np.zeros(200)], axis=1)
    ln = np.tile([0.0, 0.0, 1.0], (200, 1))
    assert not triplet_initial_pose(line, ln, line, ln, **KW).ok
    flat = np.stack([rng.random(300) * 60, rng.random(300) * 40, np.zeros(300)], axis=1)
    fn = np.tile([0.0, 0.0, 1.0], (300, 1))
    assert not triplet_initial_pose(flat, fn, flat, fn, **KW).ok
    a, an = _ellipse(1500, rng, False)
    b = rng.random((3000, 3)) * [60, 60, 60]
    bn = rng.normal(size=(3000, 3))
    assert not triplet_initial_pose(a, an, b, bn, **KW).ok
    src, sn, dst, dn, _, _ = _case(30.0)
    for bad in (dict(edge_tol_mm=1e9), dict(inlier_tol_mm=1e9), dict(n_keypoints=100000),
                dict(min_inlier_fraction=0.0), dict(mirror_score_ratio=float("nan"))):
        with pytest.raises(TripletInitError):
            triplet_initial_pose(src, sn, dst, dn, **dict(KW, **bad))
    with pytest.raises(TypeError):
        triplet_initial_pose(src, sn, dst, dn, edge_tol_mm=3.0, inlier_tol_mm=0.3, min_edge_mm=15.0, max_edge_mm=70.0)


def test_half_arch_wrong_fit_flagged_or_accepted_only_if_correct():
    src, sn, dst, dn, r, t = _case(120.0)
    m = src[:, 0] < 8.0
    res = triplet_initial_pose(src[m], sn[m], dst, dn, **KW)
    if res.ok:  # nếu tuyên bố ok thì phải đúng (trong bán kính ICP)
        assert _mat_err(res, r, t) < 4.0
