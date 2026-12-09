"""Benchmark ivn.mesh_ops trên mesh cỡ IOS (~330k mặt icosphere). Chạy: python scripts/bench_mesh_ops.py"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ivn.mesh_ops import fill_small_holes, mesh_topology_report, remove_small_components, taubin_smooth


def icosphere(r, sub):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    V /= np.linalg.norm(V, axis=1)[:, None]
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(sub):
        n = len(V)
        ed = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        u, inv = np.unique(ed, axis=0, return_inverse=True)
        m = V[u[:, 0]] + V[u[:, 1]]
        m /= np.linalg.norm(m, axis=1)[:, None]
        V = np.vstack([V, m])
        nf = len(F)
        ab, bc, ca = inv[:nf] + n, inv[nf:2 * nf] + n, inv[2 * nf:] + n
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        F = np.concatenate([np.stack([a, ab, ca], 1), np.stack([b, bc, ab], 1), np.stack([c, ca, bc], 1), np.stack([ab, bc, ca], 1)])
    return V * r, F


def timed(label, fn):
    t0 = time.perf_counter()
    out = fn()
    print(f"{label:<34s} {time.perf_counter() - t0:8.3f} s")
    return out


if __name__ == "__main__":
    V, F = icosphere(30.0, 7)  # 20*4^7 = 327,680 mặt
    sub6 = icosphere(30.0, 6)  # 81,920 mặt
    Vs = np.vstack([sub6[0] * 0.01 + 100.0, V])
    Fs = np.vstack([sub6[1], F + len(sub6[0])])
    print(f"mesh chính: {len(V)} đỉnh, {len(F)} mặt; 2 thành phần: {len(Fs)} mặt")
    rep = timed("mesh_topology_report", lambda: mesh_topology_report(V, F))
    print("  closed manifold:", rep.is_closed_manifold, "chi:", rep.euler_characteristic)
    timed("taubin_smooth uniform, 10 vòng", lambda: taubin_smooth(V, F, iterations=10, lam=0.5, mu=-0.53))
    timed("taubin_smooth cotangent, 10 vòng", lambda: taubin_smooth(V, F, iterations=10, lam=0.5, mu=-0.53, weights="cotangent"))
    timed("remove_small_components", lambda: remove_small_components(Vs, Fs, min_faces=1000))
    cen = V[F].mean(axis=1)
    Fh = F[cen[:, 2] < 29.0]
    n = mesh_topology_report(V, Fh).boundary_loops[0].n_edges
    timed(f"fill_small_holes (vòng {n} cạnh)", lambda: fill_small_holes(V, Fh, max_boundary_edges=n))
