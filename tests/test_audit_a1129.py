"""AUDIT-29: probe độc lập cho team/A11-29 (độ dày t_perp, broadphase VTK/KD, gia cường vỏ ống).

Đáp án đều là giải tích hoặc quét vét cạn. Bỏ qua khi nhánh chưa có mã A11-29; phần VTK chỉ chạy nơi có ``vtkmodules``
(PythonSlicer: gọi thẳng các hàm test, hoặc ``python tests/test_audit_a1129.py``). RESEARCH ONLY.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn import guide_body as gb

pytestmark = pytest.mark.skipif(not hasattr(gb, "_vtk_ray_candidates"), reason="nhánh chưa có A11-29")


def _have_vtk() -> bool:
    try:
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator  # noqa: F401
    except ImportError:
        return False
    return True


def _plate(tau: float, n: int = 34, size: float = 8.0):
    """Hộp kín size x size x tau, hai mặt lớn chia lưới n x n (> 4000 mặt khi n >= 32)."""
    xs = np.linspace(0.0, size, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    top = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, tau)))
    bot = top.copy()
    bot[:, 2] = 0.0
    v = np.vstack((bot, top))
    m = X.size
    idx = np.arange(m).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    up = np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d)))) + m
    down = up[:, ::-1] - m
    rim = np.concatenate((idx[:, 0], idx[n, 1:], idx[::-1, n][1:], idx[0, ::-1][1:-1]))
    side = []
    for p, q in zip(rim, np.roll(rim, -1)):
        side += [(p, q, q + m), (p, q + m, p + m)]
    return v, np.vstack((down, up, np.array(side)))


def _rot(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]) @ np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _interior_min(v, f, tau, rot, chunk):
    """min t_perp trên các mẫu cách mép >= 1 mm (mép tấm không định nghĩa bề dày)."""
    stats = {}
    w = v @ rot.T
    _, per = gb.min_wall_thickness(w, f, cap_mm=3.0, spacing_mm=0.23, fail_below_mm=2.601, chunk=chunk, stats=stats)
    inner = np.all((v[:, :2] > 1.0) & (v[:, :2] < 7.0), axis=1)
    return float(per[: len(v)][inner].min()), stats


@pytest.mark.parametrize("tau", [0.01, 0.1116, 2.59, 2.601, 2.61])
@pytest.mark.parametrize("deg", [0.0, 30.0, 60.0])
def test_plate_t_perp_analytic(tau, deg):
    v, f = _plate(tau)
    t, stats = _interior_min(v, f, tau, _rot(deg), chunk=4000)      # len(f) >= chunk: đi đường VTK nếu có
    assert t == pytest.approx(tau, abs=1e-9)
    assert stats["n_invalid"] == 0


def test_thin_plate_global_min_never_above_truth():
    for tau in (0.01, 0.1116, 2.59):
        v, f = _plate(tau)
        tmin, _ = gb.min_wall_thickness(v @ _rot(30).T, f, cap_mm=3.0, spacing_mm=0.23, fail_below_mm=2.601,
                                        sample_spacing_mm=0.23)
        assert tmin <= tau + 1e-9


def test_inverted_plate_is_invalid_not_thick():
    v, f = _plate(2.59)
    stats = {}
    tmin, _ = gb.min_wall_thickness(v, f[:, ::-1], cap_mm=3.0, spacing_mm=0.23, fail_below_mm=2.601, stats=stats)
    assert stats["n_invalid"] > 0 and tmin < 2.601


def _folded(n: int = 24, amp: float = 1.5, tau: float = 0.4):
    """Tấm gấp sắc kiểu đàn xếp (nếp ~140°), dày ``tau`` theo z."""
    v, f = _plate(tau, n=n)
    v = v.copy()
    v[:, 2] += amp * np.abs((v[:, 0] % 2.0) - 1.0) * 2.0
    return v, f


def _brute_hits(v, f, p, d):
    a, e1, e2 = v[f[:, 0]], v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = p - a
    u = np.einsum("ij,ij->i", tv, pv) * inv
    q = np.cross(tv, e1)
    w = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    return np.flatnonzero(ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9) & (t > 1e-9) & (t <= 9.0))


@pytest.mark.skipif(not _have_vtk(), reason="cần vtkmodules (PythonSlicer)")
@pytest.mark.xfail(reason="AUDIT-29 M3: vtkStaticCellLocator bỏ sót giao điểm nằm ĐÚNG đỉnh/cạnh (cổng min không đổi)", strict=False)
def test_vtk_broadphase_superset_of_bruteforce_on_folds():
    rng = np.random.default_rng(29)
    for v, f in (_folded(), _plate(0.01, n=16), _plate(2.59, n=16)):
        diag = float(np.linalg.norm(np.ptp(v, axis=0)))
        cand = gb._vtk_ray_candidates(v, f, 2e-9 * max(diag, 1.0))
        k = 400
        mid = 0.5 * (v[f[:k, 0]] + v[f[:k, 1]])
        p = np.vstack((v[:k], mid, rng.uniform(v.min(0) - 1, v.max(0) + 1, (k, 3))))
        d = rng.normal(size=(len(p), 3))
        d[::3] = np.eye(3)[rng.integers(0, 3, len(d[::3]))] * rng.choice((-1.0, 1.0), (len(d[::3]), 1))
        tgt = v[rng.integers(0, len(v), len(d[1::3]))] - p[1::3]          # tia đi đúng qua một đỉnh
        d[1::3] = np.where(np.linalg.norm(tgt, axis=1)[:, None] > 1e-6, tgt, d[1::3])
        d /= np.linalg.norm(d, axis=1)[:, None]
        qi, ti = cand(p, d, 9.0)
        got = set(zip(qi.tolist(), ti.tolist()))
        miss = [(i, int(t)) for i in range(len(p)) for t in _brute_hits(v, f, p[i], d[i]) if (i, int(t)) not in got]
        assert not miss, (len(miss), miss[:5])


@pytest.mark.skipif(not _have_vtk(), reason="cần vtkmodules (PythonSlicer)")
def test_vtk_gate_decision_matches_kd_on_folded_surface():
    """Giá trị từng mẫu có thể lệch (tia trúng cạnh); thứ cổng dùng (min, n_invalid) phải không lạc quan hơn KD."""
    real = gb._vtk_ray_candidates
    for tau, deg in ((0.01, 0.0), (0.4, 30.0), (2.59, 60.0)):
        v, f = _folded(tau=tau)
        kw = dict(cap_mm=3.0, spacing_mm=0.23, fail_below_mm=2.601, sample_spacing_mm=0.23, chunk=500)
        s1, s2 = {}, {}
        a = gb.min_wall_thickness(v @ _rot(deg).T, f, stats=s1, **kw)[0]
        gb._vtk_ray_candidates = lambda *_: None
        try:
            b = gb.min_wall_thickness(v @ _rot(deg).T, f, stats=s2, **kw)[0]
        finally:
            gb._vtk_ray_candidates = real
        assert a <= b + 1e-9 and (s1["n_invalid"] > 0) == (s2["n_invalid"] > 0)


def test_housing_allowance_outer_only():
    from ivn.guide import SleevePlacement, SleeveSpec

    sp = SleevePlacement(SleeveSpec(3.0, 11.6, 8.0, 0.0), (0, 0, 1.0), (0, 0, 8.0), (0, 0, 8.0), (0, 0, 0.0), (0, 0, 0.0))
    e = 0.253
    pts = np.array([(5.8 + e, 0, 4.0), (0, 0, 8.0), (0, 0, 0.0), (5.8, 0, 0.0), (5.8, 0, 8.0)])
    assert np.allclose(gb._housing_field(pts, sp, e)[:3], 0.0, atol=1e-12)    # ngoài +e, hai mặt đầu đứng yên
    assert np.allclose(gb._housing_field(pts, sp, e)[3:], 0.0, atol=1e-12)    # vành phẳng danh định giữ tới r=5,8


if __name__ == "__main__":
    for _tau in (0.01, 0.1116, 2.59, 2.601, 2.61):
        for _deg in (0.0, 30.0, 60.0):
            test_plate_t_perp_analytic(_tau, _deg)
    test_thin_plate_global_min_never_above_truth()
    test_inverted_plate_is_invalid_not_thick()
    test_housing_allowance_outer_only()
    if _have_vtk():
        test_vtk_gate_decision_matches_kd_on_folded_surface()
        try:
            test_vtk_broadphase_superset_of_bruteforce_on_folds()
        except AssertionError as exc:
            print("XFAIL M3 (VTK miss):", str(exc)[:120])
    print("AUDIT-29 probes OK, vtk=%s, ivn=%s" % (_have_vtk(), gb.__file__))
