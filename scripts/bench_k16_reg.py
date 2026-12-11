"""Benchmark K16: ICP hiện tại (từ identity) vs khởi tạo bộ ba + ICP, synthetic, seed cố định.

Mỗi thử nghiệm là MỘT bài toán độc lập (seed lấy mẫu + góc khác nhau); báo cả false-ok
(``ok=True`` nhưng tư thế sau ICP sai > 1 mm). Chạy: PYTHONPATH=. python scripts/bench_k16_reg.py
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn.geom.phantom_ios import make_ios_cbct_phantom
from ivn.reg import _run_dual_winding_icp
from ivn.reg_init_triplet import triplet_initial_pose

PARAMS = dict(edge_tol_mm=3.0, inlier_tol_mm=0.3, min_edge_mm=15.0, max_edge_mm=70.0, n_keypoints=45,
              min_inlier_fraction=0.5, ambiguity_score_ratio=0.9, distinct_angle_deg=10.0,
              distinct_shift_mm=8.0, mirror_score_ratio=0.9)
# P-01: so hai phuong phap khop bo ba. match_tol_mm chi dung cho bsr_d2_perm (tau = tol^2 tren d^2); 30.0 la gia tri
# quan sat trong BSR (tham khao), 14.0 cho dung sai hieu dung tol^2/(2d) ~ 2 mm o d ~ 40 mm (gan edge_tol 3 mm tuyen tinh).
VARIANTS = (
    ("ivn_edge_1map", dict(method="ivn_edge_1map")),
    ("bsr_d2_perm tol=14", dict(method="bsr_d2_perm", match_tol_mm=14.0)),
    ("bsr_d2_perm tol=30", dict(method="bsr_d2_perm", match_tol_mm=30.0)),
)
ANGLES = (30, 60, 90, 120, 150, 180)
N_TRIALS = 12
WRONG_MM = 1.0


def surface_samples(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    area = np.linalg.norm(cr, axis=1)
    fi = rng.choice(len(f), size=n, p=area / area.sum())
    u = rng.random((n, 2))
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    return a[fi] + u[:, :1] * (b - a)[fi] + u[:, 1:] * (c - a)[fi], cr[fi] / np.maximum(area[fi, None], 1e-12)


def ellipse_arc(n, rng, closed=False, a=30.0, b=20.0):
    """Mặt trụ elip (đối xứng) cao 10 mm: tư thế KHÔNG xác định duy nhất khi closed."""
    th = rng.random(n) * (2 * np.pi if closed else np.pi)
    z = rng.random(n) * 10.0
    p = np.stack([a * np.cos(th), b * np.sin(th), z], axis=1)
    nrm = np.stack([np.cos(th) / a, np.sin(th) / b, np.zeros(n)], axis=1)
    return p, nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


def make_case(scenario, seed, angle):
    rng = np.random.default_rng(1000 + seed)
    if scenario == "ellipse_closed":
        dst, dstn = ellipse_arc(6000, rng, closed=True)
        src, srcn = ellipse_arc(3000, rng, closed=True)
    else:
        ph = make_ios_cbct_phantom(missing_teeth=(2, 7), seed=0, noise_sd_mm=0.0)
        v, f = ph["cbct_surface_vertices"], ph["cbct_surface_faces"]
        dst, dstn = surface_samples(v, f, 6000, rng)
        src, srcn = surface_samples(v, f, 3000, rng)
    if scenario == "noisy":
        src = src + rng.normal(0, 0.15, (len(src), 1)) * srcn
        k = rng.random(len(src)) < 0.15
        src[k] += rng.normal(0, 3.0, (int(k.sum()), 3))
    if scenario == "partial":  # nguồn chỉ phủ ~nửa cung (x<8), đích phủ toàn bộ
        m = src[:, 0] < 8.0
        src, srcn = src[m], srcn[m]
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    r = Rotation.from_rotvec(np.radians(angle) * axis).as_matrix()
    c = src.mean(0)
    t = rng.normal(0, 4.0, 3)
    src_m = (src - c) @ r.T + c + t
    gt = np.eye(4)
    gt[:3, :3] = r.T
    gt[:3, 3] = -(r.T @ (c + t)) + c
    return src_m, srcn @ r.T, dst, dstn, gt


def pose_err(t_est, gt, src):
    a = src @ t_est[:3, :3].T + t_est[:3, 3]
    b = src @ gt[:3, :3].T + gt[:3, 3]
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def run_icp(src, srcn, dst, dstn, t0):
    p = src @ t0[:3, :3].T + t0[:3, 3]
    t, *_ = _run_dual_winding_icp(p, srcn @ t0[:3, :3].T, dst, dstn)
    return t @ t0


def main():
    print("scenario | variant | n | ICP-only dung | triplet ok | ok&dung | FALSE-OK | thoi gian triplet TB (s)")
    for scen in ("clean", "noisy", "partial", "ellipse_closed"):
        cases = [make_case(scen, s, ANGLES[s % len(ANGLES)]) for s in range(N_TRIALS)]
        n_icp = sum(1 for src, srcn, dst, dstn, gt in cases
                    if pose_err(run_icp(src, srcn, dst, dstn, np.eye(4)), gt, src) < WRONG_MM)
        for label, extra in VARIANTS:
            n_ok = n_good = n_false = 0
            tt = 0.0
            for src, srcn, dst, dstn, gt in cases:
                t0 = time.time()
                res = triplet_initial_pose(src, srcn, dst, dstn, **PARAMS, **extra)
                tt += time.time() - t0
                if not res.ok:
                    continue
                n_ok += 1
                tree = cKDTree(dst)
                best = None
                for cand in res.candidates[:3]:
                    tr = run_icp(src, srcn, dst, dstn, cand)
                    d, _ = tree.query(src @ tr[:3, :3].T + tr[:3, 3])
                    e = float(np.mean(np.minimum(d, 1.0) ** 2))
                    if best is None or e < best[0]:
                        best = (e, tr)
                if pose_err(best[1], gt, src) < WRONG_MM:
                    n_good += 1
                else:
                    n_false += 1
            print("%s | %s | %d | %d | %d | %d | %d | %.1f" % (scen, label, N_TRIALS, n_icp, n_ok, n_good, n_false, tt / N_TRIALS))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
