"""Test K4 multi_implant: đáp án giải tích + so với brute-force lấy mẫu bề mặt. Synthetic."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from ivn.multi_implant import (
    ImplantSolid,
    MultiImplantError,
    check_implant_pairs,
    implant_surface_distance_mm,
    inter_axis_angle_deg,
)

C = ImplantSolid.cylinder
Z = (0, 0, 1)
A = C("a", (0, 0, 0), Z, 10, 4)  # r=2, z in [0,10]


def dist(b):
    return implant_surface_distance_mm(A, b)


def test_parallel_cylinders_center_minus_radii():
    r = dist(C("b", (10, 0, 0), Z, 10, 4))
    assert not r.overlap and r.distance_mm == pytest.approx(10 - 2 - 2, abs=1e-9)
    r = dist(C("b", (3, 4, 2), Z, 10, 6))  # d=5, r=2+3
    assert r.distance_mm == pytest.approx(0.0, abs=1e-9) and r.overlap  # chạm đúng 0


def test_coaxial_gap_along_axis():
    r = dist(C("b", (0, 0, 15), Z, 10, 4))
    assert r.distance_mm == pytest.approx(5.0, abs=1e-9) and not r.overlap
    r = dist(C("b", (0, 0, 15), Z, 10, 20))  # khác đường kính vẫn 5
    assert r.distance_mm == pytest.approx(5.0, abs=1e-9)


def test_perpendicular_skew_cylinders():
    # trục A: z-axis; trục B: song song x tại y=5,z=5 -> khoảng cách đường-đường 5, điểm gần nhất trong thân
    r = dist(C("b", (-10, 5, 5), (1, 0, 0), 20, 2))
    assert r.distance_mm == pytest.approx(5 - 2 - 1, abs=1e-9)


def test_frustum_parallel():
    f1 = ImplantSolid("f1", (0, 0, 0), Z, 10, 6, 2)  # r 3 -> 1
    f2 = ImplantSolid("f2", (20, 0, 0), Z, 10, 6, 2)
    r = implant_surface_distance_mm(f1, f2)
    # hai nón cụt cùng chiều, tâm cách 20: khe nhỏ nhất ở z=0 là 20-3-3
    assert r.distance_mm == pytest.approx(14.0, abs=1e-9)
    f3 = ImplantSolid("f3", (20, 0, 0), Z, 10, 2, 6)  # ngược taper: gần nhau nhất ở z=0: 20-3-1 và z=10: 20-1-3
    # hai đường sinh đối diện song song (hướng (-2,10)): khoảng cách vuông góc = 16*cos(atan(0.2))
    expect = 16.0 / math.sqrt(1.04)
    assert implant_surface_distance_mm(f1, f3).distance_mm == pytest.approx(expect, abs=1e-9)
    assert implant_surface_distance_mm(f3, f1).distance_mm == pytest.approx(expect, abs=1e-9)


def test_overlap_penetration_depth():
    r = dist(C("b", (3, 0, 0), Z, 10, 4))
    assert r.overlap and r.distance_mm == 0.0
    assert r.penetration_depth_mm == pytest.approx(4 - 3, abs=1e-6)
    r = dist(C("b", (0, 0, 8), Z, 10, 4))  # chồng 2 mm theo trục < r1+r2
    assert r.penetration_depth_mm == pytest.approx(2.0, abs=1e-6)
    r = dist(C("b", (4, 0, 0), Z, 10, 4))  # chạm: overlap kèm độ xuyên ~0
    assert r.overlap and r.penetration_depth_mm == pytest.approx(0.0, abs=1e-6)


def test_angle_analytic_and_stability():
    b = lambda ax: C("b", (0, 0, 0), ax, 10, 4)
    assert inter_axis_angle_deg(A, b((1, 0, 0))) == pytest.approx(90.0, abs=1e-12)
    assert inter_axis_angle_deg(A, b((0, 0, -1))) == pytest.approx(180.0, abs=1e-12)
    assert inter_axis_angle_deg(A, b((0, 0, -1)), undirected=True) == pytest.approx(0.0, abs=1e-12)
    assert inter_axis_angle_deg(A, b((1, 0, 1))) == pytest.approx(45.0, abs=1e-12)
    tiny = 1e-9  # rad
    got = inter_axis_angle_deg(A, b((math.sin(tiny), 0, math.cos(tiny))))
    assert got == pytest.approx(math.degrees(tiny), rel=1e-6)  # không làm tròn, không acos mất chính xác


def test_check_pairs_codes_and_required_thresholds():
    s = [A, C("b", (3, 0, 0), Z, 10, 4), C("c", (30, 0, 0), (math.sin(0.3), 0, math.cos(0.3)), 10, 4)]
    res = check_implant_pairs(s, min_surface_distance_mm=2.0, max_axis_angle_deg=10.0)
    assert [(r.id_a, r.id_b) for r in res] == [("a", "b"), ("a", "c"), ("b", "c")]
    ab, ac, bc = res
    assert set(ab.violations) == {"overlap", "too_close"} and not ab.passed
    assert ac.violations == ("angle_exceeded",) and ac.axis_angle_deg == pytest.approx(math.degrees(0.3))
    assert ac.surface_distance_mm > 20 and not ac.passed
    ok = check_implant_pairs(s[:1] + s[2:], min_surface_distance_mm=2.0, max_axis_angle_deg=30.0)
    assert ok[0].passed and ok[0].violations == ()
    assert check_implant_pairs(s[:1], min_surface_distance_mm=1.0, max_axis_angle_deg=1.0) == []


@pytest.mark.parametrize("kw", [
    {}, {"min_surface_distance_mm": 1.0}, {"max_axis_angle_deg": 1.0},
    {"min_surface_distance_mm": -1.0, "max_axis_angle_deg": 1.0},
    {"min_surface_distance_mm": 1.0, "max_axis_angle_deg": float("nan")},
    {"min_surface_distance_mm": float("inf"), "max_axis_angle_deg": 1.0},
    {"min_surface_distance_mm": True, "max_axis_angle_deg": 1.0},
    {"min_surface_distance_mm": None, "max_axis_angle_deg": 1.0},
])
def test_thresholds_required(kw):
    with pytest.raises((MultiImplantError, TypeError)):
        check_implant_pairs([A, C("b", (9, 0, 0), Z, 10, 4)], **kw)


def test_bad_inputs_raise():
    for args in [
        ("", (0, 0, 0), Z, 10, 4), ("x", (0, 0, float("nan")), Z, 10, 4), ("x", (0, 0, 0), (0, 0, 0), 10, 4),
        ("x", (0, 0, 0), Z, 0, 4), ("x", (0, 0, 0), Z, -1, 4), ("x", (0, 0, 0), Z, 10, 0),
        ("x", (0, 0, 0), Z, float("inf"), 4), ("x", (0, 0, 0), Z, True, 4), ("x", (0, 0), Z, 10, 4),
    ]:
        with pytest.raises(MultiImplantError):
            C(*args)
    with pytest.raises(MultiImplantError):
        ImplantSolid("x", (0, 0, 0), Z, 10, 4, -1)
    with pytest.raises(MultiImplantError):
        check_implant_pairs([A, C("a", (9, 0, 0), Z, 10, 4)], min_surface_distance_mm=1, max_axis_angle_deg=1)
    with pytest.raises(MultiImplantError):
        check_implant_pairs([A, "b"], min_surface_distance_mm=1, max_axis_angle_deg=1)


def test_from_plan_and_catalog():
    from ivn.catalog import CatalogItem
    from ivn.decision.model import ImplantPlan

    plan = ImplantPlan("standard", 4.0, 10.0, (1, 2, 3), (0, 0, 2), "none", catalog_ref="R1")
    item = CatalogItem("M", "m", "R1", 4.0, 10.0, "standard", "P")
    s = ImplantSolid.from_plan(plan, "p1", catalog_item=item)
    assert s.platform_diameter_mm == s.apex_diameter_mm == 4.0 and s.axis_lps == (0.0, 0.0, 1.0)
    with pytest.raises(MultiImplantError):
        ImplantSolid.from_plan(plan, "p1", catalog_item=CatalogItem("M", "m", "R2", 4.0, 10.0, "s", "P"))
    with pytest.raises(MultiImplantError):
        ImplantSolid.from_plan(plan, "p1", catalog_item=CatalogItem("M", "m", "R1", 4.5, 10.0, "s", "P"))
    t = ImplantSolid.from_plan(plan, "p2", apex_diameter_mm=3.0)
    assert t.apex_diameter_mm == 3.0


# ----------------------------------------------------------------------------- brute force
def _surface_samples(s: ImplantSolid, nt=40, nphi=120, nr=12):
    u = np.asarray(s.axis_lps)
    h = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, h); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    ring = np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
    pts = []
    c0 = np.asarray(s.platform_lps)
    r0, r1 = s.platform_diameter_mm / 2, s.apex_diameter_mm / 2
    for t in np.linspace(0, 1, nt):
        pts.append(c0 + t * s.length_mm * u + (r0 + t * (r1 - r0)) * ring)
    for t, r in ((0, r0), (1, r1)):
        for f in np.linspace(0, 1, nr):
            pts.append(c0 + t * s.length_mm * u + f * r * ring)
    return np.vstack(pts)


def _inside(s: ImplantSolid, p):
    u = np.asarray(s.axis_lps); q = p - np.asarray(s.platform_lps)
    t = q @ u
    rad = np.linalg.norm(q - np.outer(t, u), axis=1)
    f = t / s.length_mm
    r = s.platform_diameter_mm / 2 + f * (s.apex_diameter_mm - s.platform_diameter_mm) / 2
    return (f >= 0) & (f <= 1) & (rad <= r)


def _random_pair(rng, i):
    def one(name):
        ax = rng.normal(size=3)
        return ImplantSolid(name, tuple(rng.uniform(-8, 8, 3)), tuple(ax), rng.uniform(6, 16),
                            rng.uniform(2.5, 6), rng.uniform(2, 6))
    return one("a%d" % i), one("b%d" % i)


def brute_error_stats(n=240, seed=20260101):
    """Trả (errs_cặp_tách_rõ, n_overlap, n_tách_rõ, near) với near = [(brute, gjk, overlap_gjk)] cặp sát biên
    (brute <= 0.6 mm, không có điểm mẫu bên trong): KHÔNG bị loại, báo cáo riêng."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    errs, n_over, n_sep, near = [], 0, 0, []
    for i in range(n):
        a, b = _random_pair(rng, i)
        r = implant_surface_distance_mm(a, b)
        pa, pb = _surface_samples(a), _surface_samples(b)
        brute = float(cKDTree(pa).query(pb)[0].min())
        inside = bool(_inside(a, pb).any() or _inside(b, pa).any())
        if inside:
            assert r.overlap, "brute thấy điểm bên trong nhưng GJK không overlap (cặp %d)" % i
            n_over += 1
        elif brute > 0.6:
            assert not r.overlap, "cặp %d" % i
            errs.append(brute - r.distance_mm)
            n_sep += 1
        else:
            near.append((brute, r.distance_mm, r.overlap))
    return errs, n_over, n_sep, near


def test_gjk_vs_bruteforce_200_pairs():
    errs, n_over, n_sep, _near = brute_error_stats()
    assert n_sep >= 100 and n_over >= 5
    errs = np.asarray(errs)
    assert errs.min() > -1e-9  # GJK chính xác không thể lớn hơn mẫu rời rạc (cận trên)
    assert errs.max() < 0.05  # sai số rời rạc hóa của brute (đo thực tế max ~8e-3 mm)


def test_performance_8_implants():
    rng = np.random.default_rng(7)
    s = [ImplantSolid("i%d" % k, (10 * k, rng.uniform(-1, 1), 0), (rng.uniform(-.1, .1), 0, 1), 10, 4, 3.5) for k in range(8)]
    t0 = time.perf_counter()
    res = check_implant_pairs(s, min_surface_distance_mm=1.5, max_axis_angle_deg=10)
    dt = time.perf_counter() - t0
    assert len(res) == 28 and dt < 5.0


# ----------------------------------------------------------------------------- hồi quy K4R
def _f1_pair():
    a = ImplantSolid('a', (0, 0, 0), (-0.7872375674460932, 0.6162422549012337, 0.022416415320047147),
                     14.117703498768417, 6.085090543657342, 4.696984358776199)
    b = ImplantSolid('b', (-4.357019299017101, -4.194699674557452, -1.127923351307265),
                     (-0.6585707682785341, 0.34031201392154503, -0.6711723149457846),
                     14.40536495066042, 6.523641464969035, 4.220743397421235)
    return a, b


def test_f1_near_contact_pair_does_not_abort():
    a, b = _f1_pair()
    for x, y in ((a, b), (b, a)):
        r = implant_surface_distance_mm(x, y)
        assert not r.overlap
        assert 0.0 < r.distance_mm <= 0.0248 + 1e-6  # oracle ~0.0248; không bao giờ lớn hơn sự thật
        assert r.distance_mm > 0.0245 or r.exactness == "conservative_lower_bound"
    res = check_implant_pairs([a, b, C("c", (40, 0, 0), Z, 10, 4)], min_surface_distance_mm=0.5, max_axis_angle_deg=90)
    assert "too_close" in res[0].violations  # 0.0248 < 0.5 vẫn bị bắt


def test_f1_sweep_never_raises_and_never_overestimates():
    # quét biên chạm theo khoảng cách: kết quả luôn có và (nếu exact) đơn điệu hợp lý
    a, b = _f1_pair()
    u = np.asarray(b.platform_lps) - np.asarray(a.platform_lps)
    for k in np.linspace(-0.05, 0.05, 41):
        bb = ImplantSolid('b', tuple(np.asarray(b.platform_lps) + k * u / np.linalg.norm(u)), b.axis_lps,
                          b.length_mm, b.platform_diameter_mm, b.apex_diameter_mm)
        r = implant_surface_distance_mm(a, bb)
        assert math.isfinite(r.distance_mm) and r.exactness in ("exact", "conservative_lower_bound")


def test_lower_bound_fallback_is_valid(monkeypatch):
    import ivn.multi_implant as mi
    a, b = _f1_pair()
    true = implant_surface_distance_mm(a, b).distance_mm
    monkeypatch.setattr(mi, "_GJK_MAX_ITER", 3)  # ép không hội tụ
    r = implant_surface_distance_mm(a, b)
    assert r.exactness == "conservative_lower_bound" and "GJK" in r.exactness_note
    assert 0.0 <= r.distance_mm <= true + 1e-9
    rng = np.random.default_rng(5)
    pairs = [_random_pair(rng, i) for i in range(40)]
    monkeypatch.setattr(mi, "_GJK_MAX_ITER", 256)
    exact = [implant_surface_distance_mm(x, y).distance_mm for x, y in pairs]
    monkeypatch.setattr(mi, "_GJK_MAX_ITER", 2)
    n_lb = 0
    for (x, y), d in zip(pairs, exact):
        r = implant_surface_distance_mm(x, y)
        assert r.distance_mm <= d + 1e-9  # cận dưới không bao giờ lớn hơn sự thật
        n_lb += r.exactness == "conservative_lower_bound"
    assert n_lb >= 10


def test_f2_micron_gap_reported_as_contact_with_documented_tolerance():
    from ivn.multi_implant import CONTACT_TOL_MM
    assert CONTACT_TOL_MM == 1e-6
    r = dist(C("b", (4.0 + 0.93e-6, 0, 0), Z, 10, 4))  # khe thật 0.93 um
    assert r.overlap and r.distance_mm == 0.0 and r.penetration_depth_mm == 0.0  # bảo thủ: coi là chạm
    r = dist(C("b", (4.0 + 2e-6, 0, 0), Z, 10, 4))  # khe 2 um > dung sai
    assert not r.overlap and r.distance_mm == pytest.approx(2e-6, abs=1e-9)


def test_f3_coaxial_nested_identical_have_analytic_depth():
    assert dist(C("b", (0, 0, 0), Z, 10, 4)).penetration_depth_mm == pytest.approx(4.0, abs=1e-12)  # trùng
    assert dist(C("b", (0, 0, 0.5), Z, 10, 4)).penetration_depth_mm == pytest.approx(4.0, abs=1e-12)
    r = dist(C("b", (0.1, 0, 4), Z, 2, 1))  # nằm trong
    assert r.penetration_depth_mm == pytest.approx(min(2 + 0.5 - 0.1, 10 - 4, 6), abs=1e-12)
    r = dist(C("b", (0, 0, 9), (0, 0, -1), 10, 4))  # đối song, chồng 1... B chiếm z in [-1,9]
    assert r.overlap and r.penetration_depth_mm is not None
    r = dist(C("b", (4.0 + 5e-10, 0, 0), Z, 10, 4))  # khe < dung sai: depth 0.0, không None
    assert r.overlap and r.penetration_depth_mm == 0.0


def test_f3_epa_none_has_consistent_note():
    f1 = ImplantSolid("f1", (0, 0, 0), Z, 10, 6, 2)
    f2 = ImplantSolid("f2", (0, 0, 0), Z, 10, 6, 2)  # nón cụt trùng hệt: EPA có thể không dựng được hull
    t = time.perf_counter()
    r = implant_surface_distance_mm(f1, f2)
    assert time.perf_counter() - t < 2.0
    assert r.overlap and r.distance_mm == 0.0
    if r.penetration_depth_mm is None:
        assert "KHÔNG phải 0" in r.penetration_note or "ngân sách" in r.penetration_note or "hội tụ" in r.penetration_note
    else:
        assert r.penetration_depth_mm > 0


def test_f4_extreme_inputs_rejected():
    big = 1e200
    for bad in [
        dict(axis_lps=(big, big, big)) if False else None,
    ]:
        pass
    with pytest.raises(MultiImplantError):
        C("x", (0, 0, 0), Z, 1e308, 4)  # length
    with pytest.raises(MultiImplantError):
        C("x", (1e200, 0, 0), Z, 10, 4)  # tọa độ
    with pytest.raises(MultiImplantError):
        C("x", (0, 0, 0), Z, 10, 1e-320)
    with pytest.raises(MultiImplantError):
        C("x", (0, 0, 0), Z, 1e-4, 4)
    with pytest.raises(MultiImplantError):
        C("x", (0, 0, 0), Z, 10, 1e4)
    for badvec in [(True, 0, 0), ("1", 0, 0), (0, "True", 0), (None, 0, 0), "abc"]:
        with pytest.raises(MultiImplantError):
            C("x", badvec, Z, 10, 4)
        with pytest.raises(MultiImplantError):
            C("x", (0, 0, 0), badvec, 10, 4)
    # trục cực lớn được chuẩn hóa an toàn (không thành (0,0,0))
    s = C("x", (0, 0, 0), (1e200, 1e200, 1e200), 10, 4)
    assert s.axis_lps == pytest.approx((1 / math.sqrt(3),) * 3, abs=1e-15)
    s = C("x", (0, 0, 0), (1e-200, 0, 0), 10, 4) if False else None
    with pytest.raises(MultiImplantError):
        C("x", (0, 0, 0), (1e-200, 0, 0), 10, 4)  # dưới ngưỡng số học -> suy biến
    with pytest.raises(MultiImplantError):
        C("x", (0, 0, 0), (float("inf"), 0, 0), 10, 4)


def test_f4_no_inf_passed():
    s = [A, C("b", (3e4, 0, 0), Z, 1e3, 1e3)]
    for r in check_implant_pairs(s, min_surface_distance_mm=1.0, max_axis_angle_deg=5.0):
        assert math.isfinite(r.surface_distance_mm) and math.isfinite(r.axis_angle_deg)


def test_f5_brute_reports_near_contact_separately():
    errs, n_over, n_sep, near = brute_error_stats()
    assert isinstance(near, list)
    for brute, gjk_d, over in near:  # không loại: GJK không được lớn hơn brute (cận trên) khi không overlap
        if not over:
            assert gjk_d <= brute + 1e-9
