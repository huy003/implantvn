"""K17 - tùy chọn tái hiện spline BSR trong ivn.canal (opt-in) + mặc định bit-identical.

Đáp án giải tích: Catmull-Rom đều hệ số 0.5 với ghost phản xạ chỉ số (công thức cơ sở cardinal
tường minh viết độc lập trong test). Phantom synthetic, seed cố định; không dữ liệu bệnh nhân.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.canal import CanalPath, _catmull_rom_segments
from ivn.geom.grid import GeometryError


def _arc(n=7, r=10.0):
    th = np.linspace(0, math.pi / 2, n)
    return np.c_[r * np.cos(th), r * np.sin(th), 0 * th]


def _irregular(seed=17, n=7):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.uniform(0.3, 6.0, (n, 3)), axis=0)


def _explicit_bsr(points, k, u):
    P = np.asarray(points, float)
    pad = np.vstack([P[1], P, P[-2]])
    w = 0.5 * np.array([-u**3 + 2 * u**2 - u, 3 * u**3 - 5 * u**2 + 2, -3 * u**3 + 4 * u**2 + u, u**3 - u**2])
    return w @ pad[k:k + 4]


@pytest.mark.parametrize("pts", [_arc(), _irregular(), _irregular(3, 5), np.array([[0, 0, 0], [3, 1, 2.0]])])
def test_bsr_reproduction_matches_explicit_cardinal_basis(pts):
    c = CanalPath.bsr_reproduction(pts, 1.0)
    assert c.alpha == 0.0 and c.end_ghost == "reflect_index"
    for seg in range(len(pts) - 1):
        for u in (0.0, 0.1, 0.37, 0.5, 0.93, 1.0):
            got = c.evaluate(seg, u)
            want = _explicit_bsr(pts, seg, u)
            assert np.allclose(got, want, atol=1e-12, rtol=0)


def test_bsr_end_tangent_is_zero_and_ease_in():
    # 3 điểm thẳng cách đều h: tại u=0.5 đoạn đầu x = 0.375 h (BSR) so với 0.5 h (ghost tuyến tính)
    h = 4.0
    pts = np.array([[0, 0, 0], [h, 0, 0], [2 * h, 0, 0]], float)
    bsr = CanalPath.bsr_reproduction(pts, 1.0)
    lin = CanalPath(pts, 1.0, alpha=0.0)
    assert bsr.evaluate(0, 0.5)[0] == pytest.approx(0.375 * h, abs=1e-12)
    assert lin.evaluate(0, 0.5)[0] == pytest.approx(0.5 * h, abs=1e-12)
    # đạo hàm đầu mút = 0.5 (P1 - P(-1)) = 0
    eps = 1e-6
    d0 = (bsr.evaluate(0, eps) - bsr.evaluate(0, 0.0)) / eps
    assert np.linalg.norm(d0) < 1e-4
    d1 = (bsr.evaluate(1, 1.0) - bsr.evaluate(1, 1.0 - eps)) / eps
    assert np.linalg.norm(d1) < 1e-4


def test_bsr_curve_passes_through_control_points():
    pts = _irregular()
    c = CanalPath.bsr_reproduction(pts, 1.0)
    for i in range(len(pts) - 1):
        assert np.allclose(c.evaluate(i, 0.0), pts[i], atol=1e-12)
    assert np.allclose(c.evaluate(len(pts) - 2, 1.0), pts[-1], atol=1e-12)


def _old_padded(pts):
    return np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("pts", [_arc(), _irregular(), np.array([[0, 0, 0], [3, 1, 2.0]])])
def test_default_is_bit_identical_to_legacy_padding(pts, alpha):
    c = CanalPath(pts, 1.0, alpha=alpha)  # end_ghost mặc định
    assert c.end_ghost == "linear"
    legacy = _old_padded(np.asarray(c.points))
    for seg in range(len(pts) - 1):
        for u in (0.0, 0.31, 0.5, 1.0):
            old = _catmull_rom_segments(legacy, alpha, np.array([seg]), np.array([u]))[0]
            assert c.evaluate(seg, u).tobytes() == old.tobytes()
    # đường dày: dựng lại bằng padding cũ qua đúng đường mã _catmull_rom_segments
    dense, _, ctrl_idx, seg_all, u_all = c._dense(0.05)
    ref = _catmull_rom_segments(legacy, alpha, seg_all, u_all)
    ref[ctrl_idx] = np.asarray(c.points)
    assert dense.tobytes() == ref.tobytes()


def test_default_explicit_linear_equals_default():
    pts = _irregular()
    a = CanalPath(pts, 1.0)
    b = CanalPath(pts, 1.0, end_ghost="linear")
    assert a._dense(0.1)[0].tobytes() == b._dense(0.1)[0].tobytes()
    assert a.bounded_polyline()[0].tobytes() == b.bounded_polyline()[0].tobytes()


def test_reflect_index_changes_only_near_ends_for_uniform_arc():
    pts = _arc(9)
    bsr = CanalPath(pts, 1.0, alpha=0.0, end_ghost="reflect_index")
    lin = CanalPath(pts, 1.0, alpha=0.0)
    # đoạn giữa dùng 4 điểm thật nên trùng nhau; chỉ đoạn đầu/cuối khác
    for seg in range(1, len(pts) - 2):
        assert np.allclose(bsr.evaluate(seg, 0.4), lin.evaluate(seg, 0.4), atol=1e-12)
    assert not np.allclose(bsr.evaluate(0, 0.4), lin.evaluate(0, 0.4), atol=1e-6)


def test_end_ghost_validation_fail_closed():
    with pytest.raises(GeometryError):
        CanalPath(_arc(), 1.0, end_ghost="mirror")
    with pytest.raises(GeometryError):
        CanalPath(_arc(), 1.0, end_ghost=None)
    with pytest.raises(GeometryError):
        CanalPath.bsr_reproduction(_arc(), 1.0, alpha=0.5)


def test_bsr_bounded_polyline_and_clearance_work():
    from ivn.canal import implant_canal_clearance_mm

    c = CanalPath.bsr_reproduction(_arc(), 1.25)
    poly, piece_r, bound, arc = c.bounded_polyline()
    assert bound <= 0.01 + 1e-9 and np.all(np.isfinite(poly))
    r = implant_canal_clearance_mm(
        c, platform_lps=(0.0, 12.0, 8.0), axis=(0, 0, -1.0), length_mm=6.0, radius_mm=2.0
    )
    assert math.isfinite(r.clearance_mm)


def test_bsr_sampled_points_64_steps_clamp_matches_explicit_formula():
    pts = _irregular()
    c = CanalPath.bsr_reproduction(pts, 1.0)
    got = c.bsr_sampled_points()
    m = len(pts) - 1
    assert got.shape == (64 * m + 1, 3)
    for i in (0, 1, 63, 64, 100, 64 * m - 1, 64 * m):
        t = min(max(i / (64 * m), 1e-4), 1 - 1e-4)
        k = int(m * t)
        if k > 0 and k >= m:
            k = m - 1
        assert np.allclose(got[i], _explicit_bsr(pts, k, m * t - k), atol=1e-12)
    with pytest.raises(GeometryError):
        CanalPath(pts, 1.0).bsr_sampled_points()
    with pytest.raises(GeometryError):
        c.bsr_sampled_points(0)
