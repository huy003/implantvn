"""K22 - test ivn/insertion.py (đáp án giải tích). 100% SYNTHETIC.

Quy ước: direction = d = hướng đặt máng (miệng -> mô); hướng tháo = -d; undercut = tia theo -d gặp lại mesh.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ivn.insertion import (InsertionError, insertion_direction_check, search_insertion_direction, undercut_map)
from tests.test_mesh_offset import box, icosphere

EPS = 1e-6


def revolve(profile, nseg=64, rings=None):
    """Mặt tròn xoay kín quanh trục z. profile = [(rho, z)] từ đáy lên đỉnh, đầu/cuối có rho=0."""
    V, idx = [], []
    for rho, z in profile:
        if rho == 0:
            V.append((0.0, 0.0, z))
            idx.append([len(V) - 1])
        else:
            base = len(V)
            for k in range(nseg):
                a = 2 * math.pi * k / nseg
                V.append((rho * math.cos(a), rho * math.sin(a), z))
            idx.append([base + k for k in range(nseg)])
    F = []
    for a, b in zip(idx[:-1], idx[1:]):
        for k in range(nseg):
            k2 = (k + 1) % nseg
            if len(a) == 1:
                F.append((a[0], b[k], b[k2]))
            elif len(b) == 1:
                F.append((a[k], b[0], a[k2]))
            else:
                F.append((a[k], b[k], b[k2]))
                F.append((a[k], b[k2], a[k2]))
    V, F = np.array(V, float), np.array(F)
    vol = float(np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])))
    if vol < 0:
        F = F[:, ::-1].copy()
    return V, F


DOWN = (0, 0, -1)


def test_sphere_from_above_lower_half_undercut():
    V, F = icosphere(5.0, 4)       # cạnh ~0.4 mm: đỉnh sát xích đạo (|z| <= 0.5) là biên bóng do chia lưới
    m = undercut_map((V, F), DOWN, EPS)
    low, up = V[:, 2] < -0.5, V[:, 2] > 0.5
    assert m.is_undercut[low].all()
    assert not m.is_undercut[up].any()
    assert low.sum() > 100 and up.sum() > 100


def test_sphere_tilted_matches_hand():
    V, F = icosphere(5.0, 4)
    th = math.radians(35.0)
    d = np.array([math.sin(th), 0.0, -math.cos(th)])
    m = undercut_map((V, F), d, EPS)
    s = V @ d                       # undercut <=> n.d > 0 <=> v.d > 0 (hình cầu)
    assert m.is_undercut[s > 0.5].all()
    assert not m.is_undercut[s < -0.5].any()


def test_cylinder_axial_none_horizontal_half():
    V, F = revolve([(0, 0), (3, 0), (3, 2), (3, 4), (3, 6), (3, 8), (3, 10), (0, 10)])
    m = undercut_map((V, F), DOWN, EPS)
    side = (V[:, 2] > 1e-9) & (np.hypot(V[:, 0], V[:, 1]) > 1e-9)
    # thành bên thẳng (cả vành trên/dưới là bóng sượt): không undercut theo trục
    assert not m.is_undercut[side].any()
    assert not m.is_undercut[V[:, 2] == 10.0].any()         # nắp trên thấy được
    assert m.is_undercut[(V[:, 2] == 0.0) & (np.hypot(V[:, 0], V[:, 1]) < 1e-9)].all()   # tâm đáy kín bị tự che
    # kéo ngang: d = +x (tháo -x). Nửa x > 0 (lưng) bị che, x < 0 không.
    h = undercut_map((V, F), (1, 0, 0), EPS)
    inner = (V[:, 2] > 1e-9) & (V[:, 2] < 10 - 1e-9)
    assert h.is_undercut[inner & (V[:, 0] > 1e-6)].all()
    assert not h.is_undercut[inner & (V[:, 0] < -1e-6)].any()


def _mush():
    # cổ r=1 cao 10 (z 0..10), mũ r=5 dày 2 (z 10..12) ở PHÍA TRÊN; d = -z (đặt từ trên xuống)
    prof = [(0, 0), (1, 0), (1, 2), (1, 4), (1, 8), (1, 10), (5, 10), (5, 12), (0, 12)]
    return revolve(prof, 64)


def test_mushroom_under_cap_is_undercut():
    V, F = _mush()
    m = undercut_map((V, F), DOWN, EPS)
    rho = np.hypot(V[:, 0], V[:, 1])
    neck = (V[:, 2] < 10 - 1e-6)
    assert m.is_undercut[neck].all()                                           # cổ + đáy: dưới mũ
    assert m.is_undercut[(V[:, 2] == 10.0) & (rho > 1.5) & (rho < 4.9)].all()  # mặt dưới mũ (nếu có đỉnh)
    assert not m.is_undercut[V[:, 2] == 12.0].any()                            # mặt trên mũ


def test_mushroom_tilt_hand_calc():
    V, F = _mush()
    al = math.radians(30.0)
    r = np.array([math.sin(al), 0.0, math.cos(al)])       # hướng tháo nghiêng về +x
    m = undercut_map((V, F), -r, EPS)
    # đỉnh cổ ở (x=+1, y=0), cách mặt dưới mũ h = 10 - z. Tia chạm mặt dưới mũ tại x' = 1 + h tan(al) < 5 <=> h < 4/tan
    hc = 4.0 / math.tan(al)    # 6.93
    for z in (0.0, 2.0, 4.0, 8.0):   # h = 10, 8, 6, 2
        i = np.nonzero((np.abs(V[:, 2] - z) < 1e-9) & (np.abs(V[:, 0] - 1.0) < 1e-9) & (np.abs(V[:, 1]) < 1e-9))[0]
        assert len(i) == 1
        expected = (10 - z) < hc
        assert bool(m.is_undercut[i[0]]) == expected, (z, 10 - z, hc)
    # nghiêng ngược về -x: x' = 1 - h tan < 5 luôn và > -5 <=> h < 6/tan = 10.4: cả cổ vẫn bị che
    m2 = undercut_map((V, F), (math.sin(al), 0, -math.cos(al)), EPS)
    i = np.nonzero((np.abs(V[:, 2] - 4.0) < 1e-9) & (np.abs(V[:, 0] - 1.0) < 1e-9) & (np.abs(V[:, 1]) < 1e-9))[0]
    assert m2.is_undercut[i[0]]


def test_depth_sphere_analytic():
    V, F = icosphere(5.0, 4)
    m = undercut_map((V, F), DOWN, EPS, depth_cap_mm=6.0, depth_resolution_mm=1e-3)
    rho = np.hypot(V[:, 0], V[:, 1])
    sel = m.is_undercut & (V[:, 2] < -0.5) & (rho > 0.5)
    assert sel.sum() > 50
    expected = 5.0 - rho[sel]                 # thoát bóng khi rho >= R
    assert np.nanmax(np.abs(m.depth_mm[sel] - expected)) < 0.06
    assert (m.depth_mm[~m.is_undercut] == 0.0).all()


def test_depth_nan_when_unresolved():
    V, F = icosphere(5.0, 2)
    m = undercut_map((V, F), DOWN, EPS, depth_cap_mm=0.01, depth_resolution_mm=0.005)
    rho = np.hypot(V[:, 0], V[:, 1])
    sel = m.is_undercut & (rho < 3.0)
    assert np.isnan(m.depth_mm[sel]).all()    # không trả 0


def test_check_fraction_sphere_and_box():
    V, F = icosphere(5.0, 4)
    r = insertion_direction_check((V, F), DOWN, eps=EPS, max_undercut_fraction=0.6, region_faces=np.arange(len(F)))
    assert r.fraction == pytest.approx(0.5, abs=0.02) and r.ratio_passed
    r2 = insertion_direction_check((V, F), DOWN, eps=EPS, max_undercut_fraction=0.4, region_faces=np.arange(len(F)))
    assert not r2.ratio_passed
    # hộp lồi, bỏ mặt đáy (mặt có pháp tuyến cùng chiều d): chỉ còn mặt nghiêng không có
    bv, bf = box((5, 5, 5))
    cen = bv[bf].mean(1)
    n = np.cross(bv[bf[:, 1]] - bv[bf[:, 0]], bv[bf[:, 2]] - bv[bf[:, 0]])
    keep = n[:, 2] > -1e-9                    # bỏ mặt đáy
    r3 = insertion_direction_check((bv, bf), DOWN, eps=EPS, max_undercut_fraction=0.0, region_faces=keep)
    assert r3.fraction == 0.0 and r3.ratio_passed


def test_check_footprint_region():
    from ivn.guide_body import FootprintSpec
    V, F = icosphere(5.0, 3)
    fp = FootprintSpec([(-9, -9), (9, -9), (9, 9), (-9, 9)], (0, 0, 0), (0, 0, 1), -6.0, 6.0)
    r = insertion_direction_check((V, F), (0, 0, 1), eps=EPS, max_undercut_fraction=1.0, footprint=fp)
    assert r.fraction == pytest.approx(0.5, abs=0.03)


def test_search_direction_finds_better():
    # hình trụ nghiêng 20 độ quanh y: hướng tối ưu = trục trụ
    V, F = revolve([(0, 0), (3, 0), (3, 3), (3, 6), (3, 9), (0, 9)], 48)
    a = math.radians(20.0)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    V2 = V @ R.T
    axis_dir = -R @ np.array([0, 0, 1.0])       # d: đặt từ đỉnh trụ xuống đáy
    mask = np.ones(len(F), bool)
    # bỏ nắp đáy ra khỏi vùng (tự che theo định nghĩa)
    cen = V2[F].mean(1)
    mask &= (V[F].mean(1)[:, 2] > 1e-6)
    r0 = insertion_direction_check((V2, F), (0, 0, -1), eps=EPS, max_undercut_fraction=1.0, region_faces=mask)
    res = search_insertion_direction((V2, F), (0, 0, -1), eps=EPS, max_tilt_deg=30.0, n_rings=6, n_azimuth=24,
                                     region_faces=mask)
    assert res.fraction < r0.fraction
    assert res.fraction == pytest.approx(0.0, abs=1e-9)
    assert abs(res.tilt_deg - 20.0) < 6.0
    assert np.dot(res.direction, axis_dir) > math.cos(math.radians(6.0))


def test_fail_closed():
    V, F = icosphere(5.0, 2)
    with pytest.raises(InsertionError):
        undercut_map((V, F), (0, 0, 0), EPS)
    with pytest.raises(InsertionError):
        undercut_map((V, F), DOWN, 0.0)
    with pytest.raises(InsertionError):
        undercut_map((V, F), DOWN, float("nan"))
    with pytest.raises(InsertionError):
        undercut_map((V, F[:-1]), DOWN, EPS)                      # hở
    with pytest.raises(InsertionError):
        undercut_map((V, F[:, ::-1].copy()), DOWN, EPS)           # pháp tuyến vào trong
    Vn = V.copy()
    Vn[0, 0] = np.nan
    with pytest.raises(InsertionError):
        undercut_map((Vn, F), DOWN, EPS)
    with pytest.raises(InsertionError):
        undercut_map((V, F), DOWN, EPS, depth_cap_mm=1.0)
    with pytest.raises(InsertionError):
        insertion_direction_check((V, F), DOWN, eps=EPS, max_undercut_fraction=0.5)       # thiếu vùng
    with pytest.raises(InsertionError):
        insertion_direction_check((V, F), DOWN, eps=EPS, max_undercut_fraction=1.5, region_faces=np.arange(5))
    with pytest.raises(InsertionError):
        insertion_direction_check((V, F), DOWN, eps=EPS, max_undercut_fraction=0.5, region_faces=np.array([], int))
    with pytest.raises(InsertionError):
        search_insertion_direction((V, F), DOWN, eps=EPS, max_tilt_deg=100.0, n_rings=2, n_azimuth=4,
                                   region_faces=np.arange(5))


def test_consistent_with_guide_body_blockout():
    """Đỉnh undercut (tia) = đỉnh bị block-out lấp, dùng ĐÚNG công thức guide_body: D_sw = min chạy theo cột w của
    SDF (``signed_distance_grid``, cùng hàm guide_body dùng); đỉnh bị lấp <=> D_sw < 0 (nằm trong vật quét S_sw)."""
    from ivn.guide_body import FootprintSpec
    from ivn.mesh_offset import signed_distance_grid
    V0, F0 = _mush()
    V = V0 * np.array([1.0, 1.0, -1.0])                      # mũ ở z in [-12,-10]: phía miệng; cổ z in [-10,0]
    F = F0[:, ::-1].copy()
    fp = FootprintSpec([(-9, -9), (9, -9), (9, 9), (-9, 9)], (0, 0, 0), (0, 0, 1), -13.0, 1.0)
    R = fp.rotation()
    Vr = (V - fp.origin_lps) @ R.T
    s = 0.25
    lo = Vr.min(0) - 2.0
    hi = Vr.max(0) + 2.0
    shape = tuple(int(math.ceil(x)) + 1 for x in (hi - lo) / s)
    sdg = signed_distance_grid(Vr, F, origin=lo, shape=shape, spacing_mm=s, band_mm=4.0)
    Dsw = np.minimum.accumulate(sdg.phi, axis=2)
    g = np.rint((Vr - lo) / s).astype(int)
    dsw = Dsw[g[:, 0], g[:, 1], g[:, 2]]
    m = undercut_map((V, F), fp.insertion_axis_lps, EPS)
    margin = 2.0 * math.sqrt(3.0) / 2.0 * s                  # sai số lấy mẫu nút gần nhất + lưới
    clear = np.abs(dsw) > margin
    assert clear.sum() > 0.5 * len(V)
    assert np.array_equal(m.is_undercut[clear], dsw[clear] < 0)
    assert m.is_undercut.sum() > 0 and (~m.is_undercut).sum() > 0


# ---------------------------------------------------------------- P-02 / E10: kiểm dấu z theo hàm (K22 §3, §8)
from ivn.insertion import insertion_direction_check_ratio_only, insertion_direction_sign_check  # noqa: E402


@pytest.mark.parametrize("jaw,d,expect", [
    ("upper", (0, 0, 1), "PASS"), ("upper", (0, 0, -1), "FAIL"), ("upper", (1, 0, 0), "FAIL"),       # z = 0 luôn FAIL
    ("lower", (0, 0, -1), "PASS"), ("lower", (0, 0, 1), "FAIL"), ("lower", (0, 1, 0), "FAIL"),
    ("maxilla", (0.3, 0.1, 0.9), "PASS"), ("mandible", (0.3, 0.1, -0.9), "PASS"),
    ("upper", (1, 0, 1e-9), "PASS"),            # nghiêm ngặt: bất kỳ z > 0, không có độ lệch tối thiểu so với trục đứng
    ("lower", (1, 0, 1e-9), "FAIL"),
])
def test_sign_check_table(jaw, d, expect):
    assert insertion_direction_sign_check(d, jaw).status == expect


def test_sign_check_default_30deg_both_jaws_valid_90deg_not():
    """Hướng mặc định BSR: trục -z quay quanh x góc a (hàm dưới a=30°, hàm trên 180-a=150°) -> z = -cos(a)."""
    for jaw, a in (("lower", 30.0), ("upper", 150.0)):
        r = math.radians(a)
        d = (0.0, math.sin(r), -math.cos(r))
        assert insertion_direction_sign_check(d, jaw).status == "PASS"
    for jaw in ("upper", "lower"):  # 90°: z = 0 chính xác -> không hợp lệ cho cả hai hàm
        assert insertion_direction_sign_check((0.0, 1.0, 0.0), jaw).status == "FAIL"


def test_sign_check_unknown_jaw_is_not_pass():
    s = insertion_direction_sign_check((0, 0, 1), None)
    assert s.status == "UNKNOWN" and s.jaw is None


def test_sign_check_rejects_bad_input():
    for bad in ((0, 0, 0), (float("nan"), 0, 1), (0, 0), "abc"):
        with pytest.raises(InsertionError):
            insertion_direction_sign_check(bad, "upper")
    with pytest.raises(InsertionError):
        insertion_direction_sign_check((0, 0, 1), "both")
    with pytest.raises(InsertionError):
        insertion_direction_sign_check((0, 0, 1), 3)


def test_check_combines_sign_and_ratio_fail_closed():
    V, F = icosphere(5.0, 2)
    kw = dict(eps=EPS, region_faces=np.arange(len(F)))
    # hàm trên đặt từ dưới lên d=+z: nửa trên bị undercut (0.5); ngưỡng 0.6 -> tỉ lệ đạt, dấu đạt -> PASS
    r = insertion_direction_check((V, F), (0, 0, 1), max_undercut_fraction=0.6, jaw="upper", **kw)
    assert r.sign_status == "PASS" and r.ratio_passed and r.status == "PASS" and r.passed
    # dấu đạt nhưng tỉ lệ vượt -> FAIL (kiểm tỉ lệ là kiểm tra BỔ SUNG, vẫn có hiệu lực)
    r = insertion_direction_check((V, F), (0, 0, 1), max_undercut_fraction=0.4, jaw="upper", **kw)
    assert r.sign_status == "PASS" and not r.ratio_passed and r.status == "FAIL" and not r.passed
    # tỉ lệ đạt nhưng dấu sai (hàm dưới mà d_z > 0) -> FAIL
    r = insertion_direction_check((V, F), (0, 0, 1), max_undercut_fraction=0.6, jaw="lower", **kw)
    assert r.ratio_passed and r.sign_status == "FAIL" and r.status == "FAIL" and not r.passed
    # thiếu hàm -> UNKNOWN, KHÔNG PASS dù tỉ lệ rất tốt (max=1.0)
    r = insertion_direction_check((V, F), (0, 0, 1), max_undercut_fraction=1.0, **kw)
    assert r.ratio_passed and r.sign_status == "UNKNOWN" and r.status == "UNKNOWN" and not r.passed


def test_ratio_only_variant_keeps_legacy_semantics():
    V, F = icosphere(5.0, 2)
    r = insertion_direction_check_ratio_only((V, F), DOWN, eps=EPS, max_undercut_fraction=0.6, region_faces=np.arange(len(F)))
    assert r.passed and r.ratio_passed and r.fraction == pytest.approx(0.5, abs=0.05)
    r2 = insertion_direction_check_ratio_only((V, F), DOWN, eps=EPS, max_undercut_fraction=0.4, region_faces=np.arange(len(F)))
    assert not r2.passed


# ---------------------------------------------------------------------------
# A11-18: backend VTK C++ (vtkStaticCellLocator) = cùng kết quả với NumPy; provenance backend=
# ---------------------------------------------------------------------------
from ivn.insertion import vtk_available  # noqa: E402

needs_vtk = pytest.mark.skipif(not vtk_available(), reason="VTK C++ chỉ có trong runtime Slicer")


def test_backend_provenance_numpy_forced_and_bad_name(monkeypatch):
    V, F = icosphere(5.0, 3)
    assert undercut_map((V, F), DOWN, EPS, backend="numpy").backend == "numpy"
    chk = insertion_direction_check((V, F), DOWN, eps=EPS, max_undercut_fraction=1.0, jaw="lower",
                                    region_faces=np.arange(len(F)), backend="numpy")
    assert chk.backend == "numpy"
    with pytest.raises(InsertionError):
        undercut_map((V, F), DOWN, EPS, backend="gpu")
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    auto = undercut_map((V, F), DOWN, EPS)
    assert auto.backend == ("vtk" if vtk_available() else "numpy")


@needs_vtk
def test_vtk_matches_numpy_sphere_mushroom_and_check_and_depth():
    V, F = icosphere(5.0, 4)
    th = math.radians(35.0)
    for d in (DOWN, (math.sin(th), 0.0, -math.cos(th))):
        a = undercut_map((V, F), d, EPS, backend="numpy")
        b = undercut_map((V, F), d, EPS, backend="vtk")
        assert b.backend == "vtk" and np.array_equal(a.is_undercut, b.is_undercut)
    # độ sâu undercut (dò bậc + chia đôi) cũng trùng
    a = undercut_map((V, F), DOWN, EPS, depth_cap_mm=6.0, depth_resolution_mm=0.01, backend="numpy")
    b = undercut_map((V, F), DOWN, EPS, depth_cap_mm=6.0, depth_resolution_mm=0.01, backend="vtk")
    np.testing.assert_allclose(np.nan_to_num(a.depth_mm, nan=-1.0), np.nan_to_num(b.depth_mm, nan=-1.0), atol=0.02)
    va, fa = revolve([(0, 0.0), (1.0, 0.0), (1.0, 3.0), (4.0, 3.0), (4.0, 4.0), (0, 4.0)], nseg=32)
    ra = undercut_map((va, fa), DOWN, EPS, backend="numpy").is_undercut
    rb = undercut_map((va, fa), DOWN, EPS, backend="vtk").is_undercut
    assert np.array_equal(ra, rb)
    ca = insertion_direction_check((V, F), DOWN, eps=EPS, max_undercut_fraction=1.0, jaw="lower",
                                   region_faces=np.arange(len(F)), backend="numpy")
    cb = insertion_direction_check((V, F), DOWN, eps=EPS, max_undercut_fraction=1.0, jaw="lower",
                                   region_faces=np.arange(len(F)), backend="vtk")
    assert cb.backend == "vtk" and cb.status == ca.status
    assert cb.fraction == pytest.approx(ca.fraction, abs=1e-9)
    assert cb.undercut_area_mm2 == pytest.approx(ca.undercut_area_mm2, rel=1e-9)
    # nửa dưới của cầu: đáp án giải tích = 50 % diện tích (lưới đều: sai số rời rạc nhỏ)
    assert cb.fraction == pytest.approx(0.5, abs=0.02)


@needs_vtk
def test_vtk_search_direction_same_winner_as_numpy():
    V, F = icosphere(5.0, 3)
    kw = dict(eps=EPS, max_tilt_deg=20.0, n_rings=2, n_azimuth=4, region_faces=np.arange(len(F)))
    a = search_insertion_direction((V, F), DOWN, backend="numpy", **kw)
    b = search_insertion_direction((V, F), DOWN, backend="vtk", **kw)
    assert a.direction == pytest.approx(b.direction, abs=1e-12)
    assert a.fraction == pytest.approx(b.fraction, abs=1e-9)
