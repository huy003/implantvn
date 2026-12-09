"""K17 - benchmark ivn.mesh_offset: thời gian và sai số theo spacing (cầu r=10, hộp 10x6x4, d=1.5 mm).
Synthetic; chạy: python scripts/bench_mesh_offset.py"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import numpy as np

from ivn.mesh_offset import offset_mesh, unsigned_distance_to_mesh
from test_mesh_offset import box, icosphere, sdf_box


def main():
    d = 1.5
    rng = np.random.default_rng(17)
    print("| hinh | spacing (mm) | luoi (nut) | #mat | thoi gian (s) | Hausdorff dinh->ly tuong (mm) | Hausdorff ly tuong->mesh (mm) | max loi phi dinh (mm) | cap sqrt(3)/2 s |")
    print("|---|---|---|---|---|---|---|---|---|")
    V, F = icosphere(10.0, 4)
    h = (5.0, 3.0, 2.0)
    Vb, Fb = box(h)
    for name, (VV, FF) in (("cau r=10", (V, F)), ("hop 10x6x4", (Vb, Fb))):
        for s in (0.5, 0.25, 0.125):
            t0 = time.perf_counter()
            res = offset_mesh(VV, FF, offset_mm=d, spacing_mm=s, verify=False)
            dt = time.perf_counter() - t0
            if name.startswith("cau"):
                h1 = np.max(np.abs(np.linalg.norm(res.vertices, axis=1) - (10.0 + d)))
                P = rng.normal(size=(4000, 3))
                P = P / np.linalg.norm(P, axis=1)[:, None] * (10.0 + d)
            else:
                h1 = np.max(np.abs(sdf_box(res.vertices, h) - d))
                # mẫu mặt lý tưởng: chiếu điểm ngẫu nhiên lên mức sdf_box = d bằng Newton (gradient sai phân)
                P = rng.uniform(-1, 1, (6000, 3)) * (np.array(h) + 2 * d)
                for _ in range(8):
                    f0 = sdf_box(P, h) - d
                    g = np.stack([(sdf_box(P + e * 1e-6, h) - sdf_box(P - e * 1e-6, h)) / 2e-6 for e in np.eye(3)], 1)
                    P = P - (f0 / np.maximum(np.einsum("ij,ij->i", g, g), 1e-12))[:, None] * g
                P = P[np.abs(sdf_box(P, h) - d) < 1e-7]
            h2 = float(unsigned_distance_to_mesh(res.vertices, res.faces, P).max())
            ver = float(np.max(np.abs(unsigned_distance_to_mesh(VV, FF, res.vertices) - d)))
            print(f"| {name} | {s} | {int(np.prod(res.grid_shape))} | {len(res.faces)} | {dt:.2f} | {h1:.4f} | {h2:.4f} | {ver:.4f} | {0.8660254 * s:.4f} |")


if __name__ == "__main__":
    main()
