"""Benchmark K19: đăng ký mặc định vs chỉ-thân-răng (ivn/reg_crown.py), synthetic, seed cố định.

Lợi giả: dải "lợi" = đỉnh IOS thấp hơn phân vị ``frac`` theo z (hệ CBCT) bị đẩy ra ngoài ``delta`` mm
theo pháp tuyến (pháp tuyến vẫn cùng chiều, tức kịch bản bất lợi). Báo TRE trên landmark giữ lại,
tỉ lệ qua cổng và FALSE-PASS (qua cổng nhưng TRE > ``FALSE_PASS_TRE_MM``).
Chạy: PYTHONPATH=. python scripts/bench_k19_reg.py
"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np

from ivn.frames import apply
from ivn.geom.phantom_ios import _compute_vertex_normals, make_ios_cbct_phantom
from ivn.reg import RegistrationConfig, register_ios_to_cbct
from ivn.reg_crown import register_ios_to_cbct_crowns

# THAM_SO_MO synthetic (không phải ngưỡng lâm sàng)
CFG = RegistrationConfig(
    max_heldout_tre_mm=0.50, max_surface_rms_mm=0.50, min_icp_fitness=0.40, max_landmark_drift_mm=2.5,
    min_landmark_pairs=4, min_landmark_spread_ratio=0.10, max_scale_deviation=0.08, min_reference_teeth=4,
)
N_SEEDS = 6
FALSE_PASS_TRE_MM = 0.30


def make_case(seed, delta, frac):
    p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=1.2, missing_teeth=(6,), seed=seed)
    v, f = p["ios_vertices"], p["ios_faces"]
    n = _compute_vertex_normals(v, f)
    vc = apply(p["gt_transform_ios_to_cbct"], v)
    ging = vc[:, 2] < np.quantile(vc[:, 2], frac)
    v2 = v.copy()
    v2[ging] += delta * n[ging]
    return p, v2, f, ~ging


def kw(p):
    return dict(fit_landmarks_ios=p["fit_landmarks_ios"], fit_landmarks_cbct=p["fit_landmarks_cbct"],
                eval_landmarks_ios=p["eval_landmarks_ios"], eval_landmarks_cbct=p["eval_landmarks_cbct"],
                reference_tooth_count=p["tooth_count"], config=CFG)


def summarize(rows):
    tre = [r[0] for r in rows]
    passed = sum(1 for r in rows if r[1])
    false_pass = sum(1 for r in rows if r[1] and r[0] > FALSE_PASS_TRE_MM)
    return "TRE max %.3f med %.3f | qua cổng %d/%d | qua cổng nhưng TRE>%.2f: %d" % (
        max(tre), float(np.median(tre)), passed, len(rows), FALSE_PASS_TRE_MM, false_pass)


def main():
    print("kịch bản | mặc định | chỉ-thân-răng")
    for delta, frac in ((0.5, 0.4), (0.5, 0.6), (1.0, 0.4), (1.0, 0.6), (2.0, 0.6)):
        base, crown = [], []
        for s in range(N_SEEDS):
            p, v, f, mask = make_case(s, delta, frac)
            surf = (p["cbct_surface_vertices"], p["cbct_surface_faces"])
            r0 = register_ios_to_cbct(v, f, surf, **kw(p))
            r1 = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=mask, min_crown_share=0.2, crown_min_icp_fitness=0.40, crown_max_surface_rms_mm=0.50, **kw(p)).result
            base.append((r0.heldout_tre_mm, r0.gate.passed))
            crown.append((r1.heldout_tre_mm, r1.gate.passed))
        print("delta %.1f frac %.1f | %s | %s" % (delta, frac, summarize(base), summarize(crown)))
        sys.stdout.flush()

    # Mặt nạ SAI: chỉ một nửa cung (x>0 theo hệ IOS) được coi là thân răng -> phủ một phần
    print("-- mặt nạ sai (nửa cung) --")
    base, crown = [], []
    for s in range(N_SEEDS):
        p, v, f, mask = make_case(s, 0.0, 0.4)
        half = v[:, 0] > float(np.median(v[:, 0]))
        surf = (p["cbct_surface_vertices"], p["cbct_surface_faces"])
        r0 = register_ios_to_cbct(v, f, surf, **kw(p))
        r1 = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=half, min_crown_share=0.2, crown_min_icp_fitness=0.40, crown_max_surface_rms_mm=0.50, **kw(p)).result
        base.append((r0.heldout_tre_mm, r0.gate.passed))
        crown.append((r1.heldout_tre_mm, r1.gate.passed))
    print("nửa cung | %s | %s" % (summarize(base), summarize(crown)))

    # Mặt nạ ĐẢO: chỉ đỉnh lợi (đã lệch 1.0 mm) được coi là thân răng
    print("-- mặt nạ đảo (chỉ lợi) --")
    base, crown = [], []
    for s in range(N_SEEDS):
        p, v, f, mask = make_case(s, 1.0, 0.4)
        surf = (p["cbct_surface_vertices"], p["cbct_surface_faces"])
        r0 = register_ios_to_cbct(v, f, surf, **kw(p))
        r1 = register_ios_to_cbct_crowns(v, f, surf, crown_vertex_mask=~mask, min_crown_share=0.2, crown_min_icp_fitness=0.40, crown_max_surface_rms_mm=0.50, **kw(p)).result
        base.append((r0.heldout_tre_mm, r0.gate.passed))
        crown.append((r1.heldout_tre_mm, r1.gate.passed))
    print("chỉ lợi | %s | %s" % (summarize(base), summarize(crown)))

    # Khớp cắn đóng (cung đối diện cách 1.5 mm, mặt) + landmark CBCT bị lệch +z: chỉ đo mặc định
    print("-- khớp cắn đóng, k landmark CBCT lệch +z (mặc định) --")
    for k, d in ((0, 0.0), (1, 2.0), (1, 3.5), (1, 6.0), (2, 2.0), (2, 3.5), (2, 6.0), (3, 2.0), (3, 3.5), (3, 6.0)):
        rows = []
        for s in range(N_SEEDS):
            p = make_ios_cbct_phantom(noise_sd_mm=0.05, landmark_noise_sd_mm=1.2, missing_teeth=(6,), seed=s)
            cv, cf = p["cbct_surface_vertices"], p["cbct_surface_faces"]
            ov = cv.copy()
            ov[:, 2] = 2.0 * float(cv[:, 2].max()) + 1.5 - ov[:, 2]
            surf = (np.vstack((cv, ov)), np.vstack((cf, cf[:, [0, 2, 1]] + len(cv))))
            fc = p["fit_landmarks_cbct"].copy()
            if k:
                for i in np.random.default_rng(s).choice(len(fc), size=k, replace=False):
                    fc[i] += np.array([0.0, 0.0, d])
            q = kw(p)
            q["fit_landmarks_cbct"] = fc
            r = register_ios_to_cbct(p["ios_vertices"], p["ios_faces"], surf, **q)
            rows.append((r.heldout_tre_mm, r.gate.passed))
        trapped = sum(1 for r in rows if r[0] > FALSE_PASS_TRE_MM)
        print("k=%d lệch %.1f mm | %s | ICP bị bẫy (TRE>%.2f) %d/%d" % (k, d, summarize(rows), FALSE_PASS_TRE_MM, trapped, N_SEEDS))


if __name__ == "__main__":
    main()
