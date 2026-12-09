"""Benchmark K16: ICP hiện tại từ tư thế lệch vs khởi tạo bộ ba + ICP (synthetic, seed cố định).

Chạy: python scripts/bench_k16_reg.py
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ivn.geom.phantom_ios import make_ios_cbct_phantom
from ivn.reg import _run_dual_winding_icp
from ivn.reg_init_triplet import triplet_initial_pose


def surface_samples(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    area = np.linalg.norm(cr, axis=1)
    fi = rng.choice(len(f), size=n, p=area / area.sum())
    u = rng.random((n, 2))
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    p = a[fi] + u[:, :1] * (b - a)[fi] + u[:, 1:] * (c - a)[fi]
    return p, cr[fi] / np.maximum(area[fi, None], 1e-12)


def make_case(angle_deg, seed, noise=0.05, outlier_frac=0.0):
    rng = np.random.default_rng(seed)
    ph = make_ios_cbct_phantom(missing_teeth=(), seed=0, noise_sd_mm=0.0)
    v, f = ph["cbct_surface_vertices"], ph["cbct_surface_faces"]
    dst, dstn = surface_samples(v, f, 6000, rng)
    src, srcn = surface_samples(v, f, 3000, rng)
    src = src + rng.normal(0, noise, (len(src), 1)) * srcn
    if outlier_frac > 0:
        k = rng.random(len(src)) < outlier_frac
        src[k] += rng.normal(0, 3.0, (int(k.sum()), 3))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    r = Rotation.from_rotvec(np.radians(angle_deg) * axis).as_matrix()
    c = src.mean(0)
    t = rng.normal(0, 4.0, 3)
    # nguồn bị xoay quanh trọng tâm: p' = R(p-c)+c+t ; đáp án = nghịch đảo
    src_m = (src - c) @ r.T + c + t
    srcn_m = srcn @ r.T
    gt = np.eye(4)
    gt[:3, :3] = r.T
    gt[:3, 3] = -(r.T @ (c + t)) + c
    sites = ph["eval_landmarks_cbct"]
    return src_m, srcn_m, dst, dstn, gt, sites


def tre(t_est, gt, sites):
    a = sites @ t_est[:3, :3].T + t_est[:3, 3]
    # sites ở hệ đích; đo trên điểm nguồn tương ứng: dùng nghịch đảo gt để tạo điểm nguồn
    inv = np.linalg.inv(gt)
    s_src = sites @ inv[:3, :3].T + inv[:3, 3]
    a = s_src @ t_est[:3, :3].T + t_est[:3, 3]
    return float(np.sqrt(np.mean(np.sum((a - sites) ** 2, axis=1))))


def run_icp(src, srcn, dst, dstn, t0):
    p = src @ t0[:3, :3].T + t0[:3, 3]
    n = srcn @ t0[:3, :3].T
    t, conv, fit, rms, _, _ = _run_dual_winding_icp(p, n, dst, dstn)
    return t @ t0


def main():
    angles = [10, 30, 60, 90, 135, 180]
    seeds = range(4)
    scen = [("sạch", dict()), ("nhiễu0.15+ngoại lai15%", dict(noise=0.15, outlier_frac=0.15))]
    print("scenario | angle | ICP-only ok | triplet+ICP ok | t_triplet(s) | tre_med_icp | tre_med_trip")
    for name, kw in scen:
        for ang in angles:
            ok_a = ok_b = 0
            tt = 0.0
            ta, tb = [], []
            for s in seeds:
                src, srcn, dst, dstn, gt, sites = make_case(ang, 100 + s, **kw)
                ea = tre(run_icp(src, srcn, dst, dstn, np.eye(4)), gt, sites)
                t0 = time.time()
                res = triplet_initial_pose(src, srcn, dst, dstn, edge_tol_mm=3.0, inlier_tol_mm=2.5,
                                           min_edge_mm=15.0, max_edge_mm=70.0, n_keypoints=45)
                best = None
                for cand in res.candidates[:3]:
                    tr = run_icp(src, srcn, dst, dstn, cand)
                    p = src @ tr[:3, :3].T + tr[:3, 3]
                    d, _ = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(dst).query(p)
                    e = float(np.mean(np.minimum(d, 1.0) ** 2))
                    if best is None or e < best[0]:
                        best = (e, tr)
                tt += time.time() - t0
                eb = tre(best[1], gt, sites) if best else 99.0
                ok_a += ea < 0.5
                ok_b += eb < 0.5
                ta.append(ea)
                tb.append(eb)
            print("%s | %d | %d/%d | %d/%d | %.1f | %.2f | %.2f" % (name, ang, ok_a, len(seeds), ok_b, len(seeds),
                  tt / len(seeds), np.median(ta), np.median(tb)))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
