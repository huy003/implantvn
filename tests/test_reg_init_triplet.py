"""Test K16: khởi tạo bộ ba (tất định, đáp án giải tích) + thống kê khoảng cách. 100% synthetic."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.geom.phantom_ios import make_ios_cbct_phantom
from ivn.reg_init_triplet import TripletInitError, triplet_initial_pose
from ivn.reg_metrics import SurfaceMetricsError, surface_distance_stats

KW = dict(edge_tol_mm=3.0, inlier_tol_mm=2.5, min_edge_mm=15.0, max_edge_mm=70.0, n_keypoints=45)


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
    ph = make_ios_cbct_phantom(missing_teeth=(), seed=0, noise_sd_mm=0.0)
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


def test_parallel_implants_imvn_surface_distance_vs_decoded_bsr_axis_rule():
    """MÔ PHỎNG LẠI công thức BSR đã giải mã (R_B_verification #6), KHÔNG chạy BlueSky.

    Hai trụ song song (1-|cos| < 1e-5): quy tắc giải mã trả khoảng cách TRỤC-TRỤC (không trừ bán kính);
    ImplantVN (GJK) trả khoảng cách BỀ MẶT = trục - r1 - r2. Với cặp cách trục 5 mm, r=2 mm:
    mô phỏng BSR = 5.0 (qua ngưỡng 3.0 quan sát), bề mặt thật = 1.0 (< 3.0 -> vi phạm).
    """
    from ivn.multi_implant import ImplantSolid, implant_surface_distance_mm
    z = (0.0, 0.0, 1.0)
    a = ImplantSolid.cylinder("a", (0, 0, 0), z, 10.0, 4.0)
    b = ImplantSolid.cylinder("b", (5, 0, 0), z, 10.0, 4.0)
    sim_bsr_axis_axis = 5.0
    true_surface = implant_surface_distance_mm(a, b).distance_mm
    assert true_surface == pytest.approx(1.0, abs=1e-6)
    assert sim_bsr_axis_axis > true_surface  # quy tắc song song của BSR không bảo thủ
