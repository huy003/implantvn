"""K17 - benchmark spline ống: CanalPath mặc định (centripetal, ghost tuyến tính) so với công thức BSR
đã giải mã (Catmull-Rom đều, ghost phản xạ chỉ số, 64 mẫu/đoạn, kẹp t).

Đây là benchmark ImplantVN MÔ PHỎNG CÔNG THỨC ĐÃ GIẢI MÃ trên polyline giả lập (seed cố định),
KHÔNG phải chạy BlueSky. Chạy: python scripts/bench_canal_bsr.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.spatial import cKDTree

from ivn.canal import CanalPath, implant_canal_clearance_mm
from ivn.geom.grid import GeometryError

STEPS = 64
T_LO, T_HI = 1e-4, 1.0 - 1e-4


def bsr_reference_curve(points, steps_per_segment=STEPS):
    """Công thức BSR bằng cơ sở cardinal tường minh (độc lập với CanalPath), t kẹp [1e-4, 1-1e-4]."""
    P = np.asarray(points, float)
    n = len(P)
    m = n - 1
    pad = np.vstack([P[1], P, P[n - 2]])
    ts = np.linspace(0.0, 1.0, m * steps_per_segment + 1)
    out = []
    for t in ts:
        t = min(max(t, T_LO), T_HI)
        k = int(m * t)
        if k > 0 and k >= m:
            k = m - 1
        u = m * t - k
        w = 0.5 * np.array([-u**3 + 2 * u**2 - u, 3 * u**3 - 5 * u**2 + 2, -3 * u**3 + 4 * u**2 + u, u**3 - u**2])
        out.append(w @ pad[k:k + 4])
    return np.asarray(out)


def dense(path, per_seg=STEPS):
    n = path.n_points
    pts = []
    for s in range(n - 1):
        for u in np.linspace(0, 1, per_seg + 1)[: (None if s == n - 2 else -1)]:
            pts.append(path.evaluate(s, float(u)))
    return np.asarray(pts)


def hausdorff(a, b):
    ta, tb = cKDTree(a), cKDTree(b)
    return float(max(tb.query(a)[0].max(), ta.query(b)[0].max()))


def poly_len(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def self_contact(p, min_arc=1.5, tol=0.05):
    """Số cặp mẫu cách nhau > min_arc theo cung nhưng gần nhau < tol (tự cắt / chạm)."""
    arc = poly_len(p)
    pairs = cKDTree(p).query_pairs(tol, output_type="ndarray")
    if len(pairs) == 0:
        return 0
    return int(np.sum(np.abs(arc[pairs[:, 0]] - arc[pairs[:, 1]]) > min_arc))


def overshoot(p, ctrl):
    """Khoảng cách tối đa từ đường cong tới đường gấp khúc điểm điều khiển (mm)."""
    seg = []
    for a, b in zip(ctrl[:-1], ctrl[1:]):
        seg.append(np.linspace(a, b, 400))
    return float(cKDTree(np.vstack(seg)).query(p)[0].max())


def fixtures():
    rng = np.random.default_rng(17)
    th = np.linspace(0, math.pi / 2, 7)
    fx = {
        "cung R=10 (7 diem)": np.c_[10 * np.cos(th), 10 * np.sin(th), 0 * th],
        "chu S (9 diem)": np.c_[np.linspace(0, 30, 9), 4 * np.sin(np.linspace(0, 2 * np.pi, 9)),
                                np.linspace(0, 3, 9)],
        "thua (4 diem, 12 mm)": np.array([[0, 0, 0], [12, 4, 1], [24, -2, 0], [36, 3, 2.0]]),
        "khong deu (nhip 0.5..15)": np.array([[0, 0, 0], [0.5, 0.2, 0], [1.0, 0.1, 0.3], [16, 6, 2],
                                              [16.8, 6.4, 2.2], [31, 0, 1.0]]),
        "doan ngan (1 mm, 8 diem)": np.cumsum(np.c_[np.ones(8), 0.3 * np.sin(np.arange(8)), 0.1 * np.cos(np.arange(8))],
                                              axis=0),
    }
    return fx, rng


def variants(pts):
    return {
        "default": CanalPath(pts, 1.0),
        "a0_linear": CanalPath(pts, 1.0, alpha=0.0),
        "bsr": CanalPath.bsr_reproduction(pts, 1.0),
    }


def main():
    fx, rng = fixtures()
    print("## Do lech giua cac duong (Hausdorff doi xung, mm; 64 mau/doan)")
    print("| polyline | default vs BSR | alpha0+ghost tuyen tinh vs BSR | default vs alpha0+ghost tuyen tinh | CanalPath BSR vs cong thuc tuong minh |")
    print("|---|---|---|---|---|")
    for name, pts in fx.items():
        v = variants(pts)
        d = {k: dense(c) for k, c in v.items()}
        ref = bsr_reference_curve(pts)
        print(f"| {name} | {hausdorff(d['default'], d['bsr']):.3f} | {hausdorff(d['a0_linear'], d['bsr']):.3f} "
              f"| {hausdorff(d['default'], d['a0_linear']):.3f} | {hausdorff(d['bsr'], ref):.2e} |")
    print()
    print("## Overshoot (mm, xa nhat khoi duong gap khuc diem dieu khien) va tu cat (so cap mau)")
    print("| polyline | overshoot default | overshoot BSR | tu cat default | tu cat BSR |")
    print("|---|---|---|---|---|")
    for name, pts in fx.items():
        v = variants(pts)
        d = {k: dense(c) for k, c in v.items()}
        print(f"| {name} | {overshoot(d['default'], pts):.3f} | {overshoot(d['bsr'], pts):.3f} "
              f"| {self_contact(d['default'])} | {self_contact(d['bsr'])} |")
    # thống kê ngẫu nhiên: điểm rất không đều
    n_trial = 300
    cnt = {"default": 0, "bsr": 0}
    ov = {"default": [], "bsr": []}
    dev = []
    for _ in range(n_trial):
        n = int(rng.integers(5, 9))
        step = 10.0 ** rng.uniform(-0.3, 1.2, n - 1)  # 0.5 .. 16 mm
        dirs = rng.normal(size=(n - 1, 3))
        dirs[:, 2] *= 0.3
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        pts = np.vstack([np.zeros(3), np.cumsum(dirs * step[:, None], axis=0)])
        v = variants(pts)
        d = {k: dense(c) for k, c in v.items()}
        for k in ("default", "bsr"):
            cnt[k] += int(self_contact(d[k]) > 0)
            ov[k].append(overshoot(d[k], pts))
        dev.append(hausdorff(d["default"], d["bsr"]))
    print()
    print(f"## {n_trial} polyline ngau nhien khong deu (seed 17, 5-8 diem, canh 0.5-16 mm)")
    print("| chi so | default | BSR |")
    print("|---|---|---|")
    print(f"| ti le co tu cat/cham | {cnt['default'] / n_trial:.3f} | {cnt['bsr'] / n_trial:.3f} |")
    print(f"| overshoot trung binh (mm) | {np.mean(ov['default']):.3f} | {np.mean(ov['bsr']):.3f} |")
    print(f"| overshoot p95 (mm) | {np.percentile(ov['default'], 95):.3f} | {np.percentile(ov['bsr'], 95):.3f} |")
    print(f"| overshoot max (mm) | {np.max(ov['default']):.3f} | {np.max(ov['bsr']):.3f} |")
    print(f"| lech default-BSR: trung vi / p95 / max (mm) | {np.median(dev):.3f} / {np.percentile(dev, 95):.3f} / {np.max(dev):.3f} | |")

    # ảnh hưởng lên clearance implant-ống (canal bán kính 1.25 mm, implant đường kính 4.0 dài 10 mm)
    print()
    print("## Anh huong len clearance implant-ong (bk ong 1.25 mm; implant D4.0 x L10; 100 vi tri/polyline, seed 17)")
    print("| polyline | |delta clearance| trung binh (mm) | p95 | max |")
    print("|---|---|---|---|")
    for name, pts in fx.items():
        cd = CanalPath(pts, 1.25)
        cb = CanalPath.bsr_reproduction(pts, 1.25)
        dd = dense(cd)
        diffs = []
        for _ in range(100):
            i = int(rng.integers(5, len(dd) - 5))
            tan = dd[i + 3] - dd[i - 3]
            tan /= np.linalg.norm(tan)
            ref = rng.normal(size=3)
            side = ref - ref @ tan * tan
            side /= np.linalg.norm(side)
            gap = rng.uniform(0.5, 3.0)
            tip = dd[i] + side * (1.25 + gap)
            plat = tip + side * 10.0
            ax = (tip - plat) / 10.0
            try:
                a = implant_canal_clearance_mm(cd, platform_lps=plat, axis=ax, length_mm=10.0, radius_mm=2.0)
                b = implant_canal_clearance_mm(cb, platform_lps=plat, axis=ax, length_mm=10.0, radius_mm=2.0)
            except GeometryError:
                continue
            diffs.append(abs(a.clearance_mm - b.clearance_mm))
        diffs = np.asarray(diffs)
        print(f"| {name} | {diffs.mean():.3f} | {np.percentile(diffs, 95):.3f} | {diffs.max():.3f} |")


if __name__ == "__main__":
    main()
