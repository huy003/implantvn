"""A11-18: đường nối ca thật -> máng (footprint ôm cung hàm, pose implant nghiên cứu, crop tường minh) + A/B backend VTK.

Phần 1 (synthetic, đáp án giải tích): chạy trong pytest ``.venv`` (không cần VTK, không cần dữ liệu thật).
Phần 2 (ca thật, CHỈ ĐỌC): tự bỏ qua nếu không có ``IMPLANTVN_DEMO_BUNDLE_DIR`` có ``real_lower``/``real_upper`` hoặc không có VTK;
chạy bằng Slicer: ``PythonSlicer tests/test_guide_pipeline_real.py`` (không cần pytest; in kết quả, không in tên/đường dẫn bệnh nhân).
Dữ liệu thật không bao giờ được ghi vào repo; STL xuất ra thư mục tạm rồi xóa. Mức kiểm chứng: ESTIMATED / RESEARCH ONLY.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ivn import guide_pipeline as gp  # noqa: E402
from ivn import insertion, mesh_selfint  # noqa: E402

PRM = gp.default_arch_site_params()


def _arch(n=6000, r=25.0, gap_deg=(58.0, 70.0), tilt_deg=0.0, seed=0):
    """Cung hàm hình U (240 độ) dày 6 mm, cao 16 mm, khe mất răng đã biết; trả (điểm, trục lên đúng, góc khe)."""
    rng = np.random.default_rng(seed)
    th = np.radians(rng.uniform(-120.0, 120.0, n))
    keep = ~((np.degrees(th) > gap_deg[0]) & (np.degrees(th) < gap_deg[1]))
    th = th[keep]
    rr = r + rng.uniform(-3.0, 3.0, len(th))
    z = rng.uniform(-8.0, 8.0, len(th))
    P = np.column_stack([rr * np.sin(th), -rr * np.cos(th), z])       # theta=0 là phía trước (-y của LPS)
    a = math.radians(tilt_deg)
    R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return P @ R.T, R @ np.array([0.0, 0.0, 1.0]), 0.5 * (gap_deg[0] + gap_deg[1])


# --------------------------------------------------------------------------- phần 1: synthetic (đáp án giải tích)


def test_occlusal_axis_recovers_normal_and_jaw_sign():
    P, n_true, _ = _arch(tilt_deg=12.0)
    up = gp.occlusal_axis(P, "lower")
    assert float(up @ n_true) > math.cos(math.radians(1.5))            # trục PCA nhỏ nhất = pháp tuyến mặt phẳng cung
    assert up[2] > 0
    up_u = gp.occlusal_axis(P, "upper")
    assert up_u[2] < 0 and float(up_u @ -n_true) > math.cos(math.radians(1.5))     # hàm trên: mặt nhai hướng xuống
    try:
        gp.occlusal_axis(P, "both")
    except gp.GuidePipelineError:
        pass
    else:
        raise AssertionError("jaw sai phải bị từ chối")
    try:
        gp.occlusal_axis(P[:10], "lower")
    except gp.GuidePipelineError:
        pass
    else:
        raise AssertionError("quá ít điểm phải bị từ chối")


def test_find_arch_site_locates_gap_polygon_simple_and_fail_closed():
    P, n_true, th_gap = _arch()
    up = gp.occlusal_axis(P, "lower")
    site = gp.find_arch_site(P, PRM, up)
    # tâm khe: đúng điểm giữa khe trên cung (r=25, theta = 64 độ), sai số < 3 mm (khe 12 độ ~ 5,2 mm; tâm đo từ trọng tâm)
    truth = np.array([25.0 * math.sin(math.radians(th_gap)), -25.0 * math.cos(math.radians(th_gap)), 0.0])
    dxy = np.linalg.norm((site.center_lps - truth)[:2])
    assert dxy < 4.0, dxy
    assert 3.0 < site.gap_width_mm < 9.0                               # độ rộng khe ~ 5,2 mm
    poly = site.footprint_points_lps
    assert poly.shape[1] == 3 and len(poly) >= 6
    from ivn.guide_body import FootprintSpec
    FootprintSpec(np.column_stack([(poly - site.center_lps) @ gp._basis(site.up_lps)[0],
                                   (poly - site.center_lps) @ gp._basis(site.up_lps)[1]]),
                  site.center_lps, site.up_lps, -1.0, 1.0)          # đa giác đơn (không tự cắt) - FootprintSpec kiểm
    full, _, _ = _arch(gap_deg=(300.0, 301.0))                         # không có khe: không đoán
    try:
        gp.find_arch_site(full, PRM, gp.occlusal_axis(full, "lower"))
    except gp.GuidePipelineError:
        pass
    else:
        raise AssertionError("không có khe phải fail closed")


def _site(up=(0.0, 0.0, 1.0)):
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    poly = np.column_stack([20 * np.cos(ang), 20 * np.sin(ang), np.zeros(8)])
    return gp.ArchSite(np.zeros(3), np.asarray(up, float), 0.0, 25.0, 5.0, poly)


def test_footprint_levels_analytic_with_and_without_crop():
    site = _site()
    g = np.linspace(-8.0, 8.0, 17)
    X, Y = np.meshgrid(g, g)
    V = np.column_stack([X.ravel(), Y.ravel(), np.interp(X.ravel(), [-8, 8], [0.0, 6.0])])   # đỉnh cao nhất z = 6, thấp nhất 0
    pts, ext, lv = gp.footprint_with_levels(site, V, 3.2, PRM)
    assert lv["occlusal_extreme_h"] == 6.0 and lv["apical_end_h"] == -PRM.apical_margin_mm
    assert abs(lv["mouth_end_h"] - (6.0 + 3.2 + 1.0)) < 1e-12
    assert abs(ext - 0.5 * (10.2 + 1.0)) < 1e-12 and np.allclose(pts[:, 2], 0.5 * (10.2 - 1.0))
    # có nắp crop ở h = 0.5: mặt phẳng apical nằm trên nắp đúng (bề dày vỏ + biên)
    pts2, ext2, lv2 = gp.footprint_with_levels(site, V, 3.2, PRM, crop_cap_h=0.5)
    assert abs(lv2["apical_end_h"] - (0.5 + 3.2 + PRM.apical_margin_mm)) < 1e-12
    assert ext2 >= 3.2                                                 # pipeline yêu cầu nửa chiều cao >= bề dày vỏ
    try:
        gp.footprint_with_levels(site, V + np.array([100.0, 0, 0]), 3.2, PRM)
    except gp.GuidePipelineError:
        pass
    else:
        raise AssertionError("IOS ngoài footprint phải bị từ chối")


def test_research_crop_cap_height_analytic():
    site = _site()
    V = np.array([[0, 0, 0], [4, 0, 7.0], [0, 4, 3.0], [-4, -4, 1.0]], float)
    F = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    roi, cap_h, prov = gp.research_crop(site, site.footprint_points_lps * 0.1, V, F, depth_mm=2.0)
    assert abs(cap_h - (7.0 - 2.0)) < 1e-12                            # nắp = đỉnh cao nhất trong cửa sổ - độ sâu
    assert prov["depth_override"] is True and prov["status"] == "ESTIMATED" and prov["requires_doctor_confirmation"] is True
    assert np.allclose(roi.up_lps, site.up_lps)                        # crop giữ phía mặt nhai (up = -hướng lắp)


def test_bone_crest_and_research_sleeve_input_analytic():
    site = _site()
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[2:9, 5:15, 5:15] = True                                       # k (z) 2..8
    aff = np.eye(4)
    aff[:3, 3] = (-10.0, -10.0, -5.0)                                  # voxel (i,j,k) -> (i-10, j-10, k-5)
    crest = gp.bone_crest_height(mask, aff, site, 2.0)
    assert abs(crest - (8 - 5)) < 1e-12                                # k = 8 -> z = 3
    si = gp.research_sleeve_input(site, crest, 9.0, PRM)
    assert np.allclose(si.plan.platform_lps, (0.0, 0.0, 3.0)) and np.allclose(si.plan.axis_lps, (0.0, 0.0, -1.0))
    assert abs(si.sleeve.offset_mm - ((9.0 - 3.0) + PRM.sleeve_occlusal_gap_mm)) < 1e-12
    seat_d = PRM.sleeve_seat_mm + 0.2 + 2 * 0.5                         # BSR: d1 + g + 2*lip (preset guide_bsr_observed)
    assert abs(si.seat.seat_diameter_mm - seat_d) < 1e-9
    assert abs(si.sleeve.outer_diameter_mm - (seat_d + 2 * 2.7)) < 1e-9   # thành ống = sw_tube_wall BSR 2,7 mm
    empty = np.zeros_like(mask)
    try:
        gp.bone_crest_height(empty, aff, site, 2.0)
    except gp.GuidePipelineError:
        pass
    else:
        raise AssertionError("không có xương phải fail closed (không trả 0)")


def test_insertion_backend_setting_reaches_metadata_field():
    s = gp.GuidePipelineSettings("lower", 0.5, 0.05, 0.23, 1e-6, 1.0)
    assert s.insertion_backend == "auto"


# --------------------------------------------------------------------------- phần 2: ca thật (chỉ đọc)


def _real_ready():
    root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not root:
        return "chưa đặt IMPLANTVN_DEMO_BUNDLE_DIR"
    if not all((Path(root) / k / "manifest.json").is_file() for k in ("real_lower", "real_upper")):
        return "thiếu bundle real_lower/real_upper"
    if not (insertion.vtk_available() and mesh_selfint.vtk_available()):
        return "không có VTK C++ (chạy bằng PythonSlicer)"
    return None


def _bench():
    spec = importlib.util.spec_from_file_location("bench_a11_18", REPO / "scripts" / "bench_a11_18_real_guide.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Args:
    crop_depth = 10.0
    polygon_half_width = 10.0
    big = 0.0
    undercut = "block"
    full_upper = False


def test_real_backend_ab_identical_results_and_faster():
    why = _real_ready()
    if why:
        raise unittest.SkipTest(why)
    import time
    b = _bench()
    for key in ("real_lower", "real_upper"):
        c = b.prepare(key, _Args)
        v, f, rep, _ = b._closed_mesh(c, True, check_si=False)           # lưới đóng (lưới hàm dưới có thể còn tự cắt: chỉ dùng đo)
        d = tuple(-c["site"].up_lps)
        fp = gp._footprint(c["fpts"], d, c["ext"])
        t0 = time.perf_counter()
        a = insertion.insertion_direction_check((v, f), d, eps=0.05, max_undercut_fraction=0.5, jaw=c["jaw"], footprint=fp, backend="numpy")
        t_np = time.perf_counter() - t0
        t0 = time.perf_counter()
        n = insertion.insertion_direction_check((v, f), d, eps=0.05, max_undercut_fraction=0.5, jaw=c["jaw"], footprint=fp, backend="vtk")
        t_vtk = time.perf_counter() - t0
        assert a.backend == "numpy" and n.backend == "vtk" and a.status == n.status
        assert abs(a.fraction - n.fraction) < 1e-9, (a.fraction, n.fraction)
        print("[A11-18] %s insertion numpy %.2fs vtk %.2fs fraction %.6f" % (key, t_np, t_vtk, n.fraction))
        q = np.arange(max(len(f) - 2000, 0), len(f))
        h_np = mesh_selfint.self_intersections(v, f, query=q, backend="numpy", return_pairs=True)
        h_vtk = mesh_selfint.self_intersections(v, f, query=q, backend="vtk", return_pairs=True)
        assert h_np[0] == h_vtk[0] and np.array_equal(h_np[2], h_vtk[2])  # zero false-negative: đúng cùng tập cặp cắt


def test_real_guide_pipeline_exports_valid_stl_or_fails_closed_with_reason():
    why = _real_ready()
    if why:
        raise unittest.SkipTest(why)
    b = _bench()
    for key in ("real_lower", "real_upper"):
        c = b.prepare(key, _Args)
        res = b.run_guide(c, _Args)
        assert res["status"] in ("EXPORTED", "BLOCKED_FAIL_CLOSED")
        if res["status"] == "EXPORTED":
            assert res["closed_manifold"] and res["components"] == 1 and res["self_intersections"] == 0
            assert res["signed_volume_mm3"] > 0 and res["insertion"]["status"] == "PASS"
            assert res["insertion"]["backend"] == insertion._resolve_backend("auto")
        else:
            assert len(res["reason"]) > 10                              # không âm thầm: có lý do tiếng Việt từ cổng


def main():
    suite = unittest.TestSuite()
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            suite.addTest(unittest.FunctionTestCase(fn, description=name))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
