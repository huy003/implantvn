"""P-02 / D03 / F11 - so sánh backend trích iso-surface: ``flying_edges`` (vtkFlyingEdges3D) và ``marching_tets``.

Chạy bằng Python của Slicer (có vtk + numpy + scipy), từ gốc repo:
    PythonSlicer scripts/vtk_iso_check.py [--big-n 220] [--json out.json]
Trên .venv (không có vtk) script thoát mã 2 và nói rõ lý do. Chỉ dữ liệu giải tích (cầu, hộp), không dữ liệu bệnh nhân.

Đo, mỗi ca và mỗi backend: số mặt, kín/đa tạp, thể tích so đáp án giải tích, Hausdorff tới mặt thật (đỉnh + tâm mặt +
trung điểm cạnh, so với SDF giải tích; có hướng mesh->mặt thật), thời gian trích. Thêm: ca trường nhiễu trơn (tần suất
FlyingEdges cho mặt không kín => rơi về marching tets) và kiểm mặt chạm biên lưới (cả hai phải từ chối).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivn import mesh_offset as mo  # noqa: E402


def _grid(n, s, lo):
    ax = [lo + np.arange(n) * s] * 3
    return np.meshgrid(*ax, indexing="ij")


def sdf_sphere(P, r):
    return np.linalg.norm(P, axis=-1) - r


def sdf_box(P, h):
    q = np.abs(P) - np.asarray(h)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0)


def _metrics(res, sdf, vol_true, wall):
    V, F = res.vertices, res.faces
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    pts = np.concatenate([V, (a + b + c) / 3.0, (a + b) / 2, (b + c) / 2, (c + a) / 2])
    d = np.abs(sdf(pts))
    vol = float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)
    return {
        "method": res.method, "faces": int(F.shape[0]), "verts": int(V.shape[0]), "closed": bool(res.is_closed),
        "euler": int(res.euler), "hausdorff_mm": float(d.max()), "mean_dev_mm": float(d.mean()),
        "vol_rel_err": float(abs(vol - vol_true) / vol_true), "time_s": float(wall),
    }


def run_case(name, sdf, vol_true, n, s, lo):
    X, Y, Z = _grid(n, s, lo)
    P = np.stack([X, Y, Z], axis=-1)
    phi0 = sdf(P).astype(np.float32)
    out = {"case": name, "grid": n, "spacing_mm": s}
    for m in ("marching_tets", "flying_edges"):
        phi = phi0.copy()
        t0 = time.perf_counter()
        res = mo.iso_surface(phi, s, (lo, lo, lo), method=m)
        out[m] = _metrics(res, sdf, vol_true, time.perf_counter() - t0)
    return out


def smooth_noise_cases(n_cases, n=48, s=0.5, seed=7):
    """Trường trơn ngẫu nhiên (tổng Gaussian, hằng số cố định theo seed) -> đếm ca FlyingEdges không kín."""
    rng = np.random.default_rng(seed)
    lo = 0.0
    X, Y, Z = _grid(n, s, lo)
    bad_fe = bad_mt = 0
    for _ in range(n_cases):
        k = int(rng.integers(3, 8))
        cen = rng.uniform(5, 19, size=(k, 3))
        sig = rng.uniform(1.5, 3.5, size=k)
        amp = rng.uniform(0.6, 1.4, size=k)
        f = np.zeros((n, n, n))
        for c, sg, a in zip(cen, sig, amp):
            f += a * np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * sg * sg))
        phi0 = (0.5 - f).astype(np.float32)  # trong = f > 0.5
        phi0[0], phi0[-1], phi0[:, 0], phi0[:, -1], phi0[:, :, 0], phi0[:, :, -1] = (1.0,) * 6
        for m in ("flying_edges", "marching_tets"):
            try:
                mo.iso_surface(phi0.copy(), s, (lo, lo, lo), method=m)
            except mo.MeshOffsetError as exc:
                if "rỗng" in str(exc):
                    continue
                if m == "flying_edges":
                    bad_fe += 1
                else:
                    bad_mt += 1
    return {"n_cases": n_cases, "flying_edges_rejected": bad_fe, "marching_tets_rejected": bad_mt}


def border_case():
    n, s = 24, 1.0
    X, Y, Z = _grid(n, s, 0.0)
    phi = (np.sqrt((X - 12) ** 2 + (Y - 12) ** 2 + (Z - 12) ** 2) - 20.0).astype(np.float32)  # mặt vượt lưới
    r = {}
    for m in ("flying_edges", "marching_tets"):
        try:
            mo.iso_surface(phi.copy(), s, (0, 0, 0), method=m)
            r[m] = "ACCEPTED (xấu)"
        except mo.MeshOffsetError:
            r[m] = "rejected"
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--big-n", type=int, default=220, help="cạnh lưới ca lớn (mặc định 220 -> ~100-300k mặt)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if not mo.vtk_available():
        print("vtk không import được: chạy bằng PythonSlicer. Thoát.")
        return 2
    rows = []
    rows.append(run_case("sphere_r10_s0.25", lambda P: sdf_sphere(P, 10.0), 4 / 3 * np.pi * 1000, 100, 0.25, -12.5))
    rows.append(run_case("box_8x6x5_s0.25", lambda P: sdf_box(P, (8.0, 6.0, 5.0)), 16 * 12 * 10, 120, 0.25, -15.0))
    n = args.big_n
    s = 0.2
    r = 0.4 * n * s  # cầu chiếm 80% lưới
    lo = -n * s / 2
    rows.append(run_case(f"sphere_big_n{n}", lambda P, r=r: sdf_sphere(P, r), 4 / 3 * np.pi * r ** 3, n, s, lo))
    n2 = int(n * 0.8)
    h = (0.35 * n2 * s,) * 3
    rows.append(run_case(f"box_big_n{n2}", lambda P, h=h: sdf_box(P, h), 8 * h[0] * h[1] * h[2], n2, s, -n2 * s / 2))
    noise = smooth_noise_cases(60)
    border = border_case()
    rep = {"vtk": __import__("vtkmodules.all", fromlist=["vtkVersion"]).vtkVersion.GetVTKVersion(),
           "cases": rows, "noise": noise, "border": border}
    for c in rows:
        print(f"\n{c['case']}  grid={c['grid']}^3 s={c['spacing_mm']}")
        for m in ("marching_tets", "flying_edges"):
            x = c[m]
            print(f"  {m:14s} faces={x['faces']:7d} closed={x['closed']} euler={x['euler']} "
                  f"Hausdorff={x['hausdorff_mm']:.5f} mm mean={x['mean_dev_mm']:.5f} vol_err={x['vol_rel_err']:.2e} "
                  f"t={x['time_s']:.3f}s")
    print("\nnhiễu trơn:", noise)
    print("chạm biên lưới:", border)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = all(c["flying_edges"]["closed"] and c["marching_tets"]["closed"] for c in rows) and \
        all(v == "rejected" for v in border.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
