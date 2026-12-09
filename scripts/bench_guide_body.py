"""K18 - benchmark thân máng: thời gian/sai số theo spacing; SDF chính xác (guide_body) vs cách "voxel nhị phân + Taubin" (BSR-style).

SYNTHETIC. Hộp (răng) [-5,5]^2 x [0,10], hướng chèn +z, vỏ phủ nắp trên: lớp trong z = -offset, lớp ngoài z = -(offset+thickness).
Đây là mô phỏng công thức đã giải mã, KHÔNG phải chạy BlueSky. Chạy: ``python scripts/bench_guide_body.py [--quick]``.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scipy import ndimage  # noqa: E402

from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.guide import SleeveSpec, place_sleeve  # noqa: E402
from ivn.guide_body import FootprintSpec, build_guide_body, bsr_observed_taubin  # noqa: E402
from ivn.mesh_offset import _extract_isosurface  # noqa: E402
from ivn.mesh_ops import taubin_smooth  # noqa: E402

OFF, THK = 0.4, 2.0


def tooth():
    hx = 5.0
    v = np.array([[x, y, z] for x in (-hx, hx) for y in (-hx, hx) for z in (0.0, 10.0)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = []
    for a, b, c, d in q:
        f += [(a, b, c), (a, c, d)]
    f = np.array(f)
    cen = v.mean(axis=0)
    for i, (a, b, c) in enumerate(f):
        if np.cross(v[b] - v[a], v[c] - v[a]) @ (v[a] - cen) < 0:
            f[i] = (a, c, b)
    return v, f


def cap_layer_errors(verts, off, thk):
    """Sai số vị trí hai lớp nắp (vùng |x|,|y| < 4, z < 0.5) so với z = -off và z = -(off+thk)."""
    m = (np.abs(verts[:, 0]) < 4.0) & (np.abs(verts[:, 1]) < 4.0) & (verts[:, 2] < 0.5)
    z = verts[m, 2]
    mid = -(off + thk / 2)
    inner, outer = z[z > mid], z[z <= mid]
    return float(np.abs(inner + off).max()), float(np.abs(outer + off + thk).max())


def sdf_run(s):
    v, f = tooth()
    fp = FootprintSpec([(-8, -8), (8, -8), (8, 8), (-8, 8)], (0, 0, 0), (0, 0, 1), -6.0, 6.0)
    sp = place_sleeve(ImplantPlan("standard", 4.0, 10.0, (10.5, 0, 4.0), (0, 0, 1.0), "none"), SleeveSpec(3.0, 8.0, 6.0, 0.0))
    t = time.perf_counter()
    r = build_guide_body(v, f, footprint=fp, sleeves=[sp], thickness_mm=THK, offset_mm=OFF, spacing_mm=s,
                         bore_gap_mm=0.4, undercut="none", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0)
    dt = time.perf_counter() - t
    ei, eo = cap_layer_errors(r.vertices, OFF, THK)
    return dict(t=dt, faces=len(r.faces), ei=ei, eo=eo, thick=r.checks["min_thickness_mm"], tol=r.checks["tolerance_mm"],
                voxels=int(np.prod(r.grid_shape)))


def voxel_run(s, smooth):
    """BSR-style: voxel nhị phân của răng -> EDT -> vỏ nhị phân {off <= d <= off+thk} ∩ footprint -> iso trên mặt nạ -> Taubin."""
    lo = np.array([-8.0 - OFF - THK - 2, -8.0 - OFF - THK - 2, -6.0 - 2])
    hi = np.array([8.0 + OFF + THK + 2, 8.0 + OFF + THK + 2, 6.0 + 2])
    shape = tuple(int(math.ceil(x)) + 1 for x in (hi - lo) / s)
    ax = [lo[i] + s * np.arange(shape[i]) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    t = time.perf_counter()
    tooth_mask = (np.abs(X) <= 5.0) & (np.abs(Y) <= 5.0) & (Z >= 0.0) & (Z <= 10.0)
    dout = ndimage.distance_transform_edt(~tooth_mask, sampling=s)
    shell = (dout >= OFF) & (dout <= OFF + THK) & (np.abs(X) <= 8) & (np.abs(Y) <= 8) & (Z >= -6.0) & (Z <= 6.0)
    phi = np.where(shell, -1.0, 1.0).astype(np.float32)
    phi[0], phi[-1] = 1, 1
    phi[:, 0], phi[:, -1] = 1, 1
    phi[:, :, 0], phi[:, :, -1] = 1, 1
    verts, faces = _extract_isosurface(phi, s, lo)
    n0 = len(faces)
    if smooth:
        sp = bsr_observed_taubin(1.0 / s)
        verts = taubin_smooth(verts, faces, iterations=sp.iterations, lam=sp.lam, mu=sp.mu).vertices
    dt = time.perf_counter() - t
    ei, eo = cap_layer_errors(verts, OFF, THK)
    return dict(t=dt, faces=n0, ei=ei, eo=eo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    sp = [0.4, 0.3, 0.2] if a.quick else [0.4, 0.3, 0.25, 0.2]
    print(f"offset={OFF} thickness={THK}; sai số lớp nắp (mm) so với giải tích; cận lưới = sqrt(3)/2*s")
    print("| s (mm) | SDF: nút lưới | SDF: mặt | SDF: t (s) | SDF: err trong | SDF: err ngoài | SDF: dày min đo | voxel: mặt | voxel: t (s) | voxel+Taubin15: err trong | err ngoài | voxel thô: err trong | err ngoài | cận sqrt(3)/2 s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sp:
        r = sdf_run(s)
        vr = voxel_run(s, True)
        v0 = voxel_run(s, False)
        print(f"| {s} | {r['voxels']} | {r['faces']} | {r['t']:.2f} | {r['ei']:.4f} | {r['eo']:.4f} | {r['thick']:.3f} | "
              f"{vr['faces']} | {vr['t']:.2f} | {vr['ei']:.4f} | {vr['eo']:.4f} | {v0['ei']:.4f} | {v0['eo']:.4f} | {math.sqrt(3)/2*s:.4f} |")


if __name__ == "__main__":
    main()
