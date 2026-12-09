"""K20 benchmark (SYNTHETIC): FDI numbering of tooth instances along a half-arch.

Compare: classifier argmax | existing ivn.pano geometry (template/standalone DP)
| ivn.fdi_assign geometry-only | ivn.fdi_assign + noisy class probabilities.
Metrics over labelled outputs: acc (true teeth correct / true teeth),
false_conf (wrong labels / all labels given, spurious components count as wrong),
abstain (true teeth left None).  Parameters below are benchmark values, not clinical.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ivn import pano  # noqa: E402
from ivn.fdi_assign import (  # noqa: E402
    FDI_ORDER, FdiAssignConfig, ToothInstance, assign_fdi_mincost,
)

W_UP = np.array([8.5, 6.5, 7.5, 7.0, 6.5, 10.0, 9.0, 8.5])
W_LO = np.array([5.3, 5.9, 6.9, 7.0, 7.1, 11.0, 10.5, 10.0])
TEMPLATE = (4.25, 11.75, 18.75, 26.0, 32.75, 41.0, 50.5, 59.25)
CFG = FdiAssignConfig(
    slot_centers_mm=TEMPLATE, pitch_sigma_mm=1.0,
    scale_grid=(0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25),
    missing_cost=3.0, reject_cost=6.0, prob_weight=1.0, prob_floor=1e-3,
    min_margin=1.0, midline_tolerance_mm=0.5, prob_sum_tol=0.01)
CFG_GEOM = FdiAssignConfig(**{**CFG.__dict__, "prob_weight": 0.0})


def make_case(rng, p_missing, p_extra, q_wrong, sigma_j):
    mid = 100.0
    insts, truth, widths = [], [], []
    for quad in (1, 2, 3, 4):
        w = (W_UP if quad in (1, 2) else W_LO) * rng.uniform(0.9, 1.1) * rng.normal(1, 0.05, 8)
        cum = np.cumsum(w)
        centers = cum - w / 2
        for k in range(8):
            pm = 0.35 if k == 7 else p_missing
            if rng.random() < pm:
                continue
            d = centers[k] + rng.normal(0, sigma_j)
            side = -1 if quad in (1, 4) else 1
            insts.append((mid + side * d, "upper" if quad in (1, 2) else "lower", quad * 10 + k + 1, w[k]))
        if rng.random() < p_extra:
            d = rng.uniform(3, cum[-1] + 3)
            side = -1 if quad in (1, 4) else 1
            insts.append((mid + side * d, "upper" if quad in (1, 2) else "lower", None, 3.0))
    order = rng.permutation(len(insts))
    insts = [insts[i] for i in order]
    probs = []
    for (_, _, t, _) in insts:
        p = np.full(32, 0.2 / 31)
        if t is None:
            tt = FDI_ORDER[rng.integers(32)]
        else:
            tt = t
        lab = tt
        if rng.random() < q_wrong:
            # wrong label: mostly neighbour slot, sometimes contralateral/anywhere
            if t is not None and rng.random() < 0.7:
                k = (t % 10) + rng.choice([-1, 1])
                k = min(8, max(1, k))
                lab = (t // 10) * 10 + k
            else:
                lab = FDI_ORDER[rng.integers(32)]
        p[FDI_ORDER.index(lab)] = 0.7
        if t is not None and lab != t:
            p[FDI_ORDER.index(t)] = 0.15
        p /= p.sum()
        probs.append(p)
    return mid, insts, probs


def pano_baseline(mid, insts):
    cfg_ratio = 1.5
    quad = {1: [], 2: [], 3: [], 4: []}
    for idx, (s, jaw, _t, w) in enumerate(insts):
        q = (1 if s < mid else 2) if jaw == "upper" else (4 if s < mid else 3)
        quad[q].append((abs(s - mid), w, idx))
    all_gaps, tmpl = [], {}
    for q in quad:
        quad[q].sort()
        d = [x[0] for x in quad[q]]
        all_gaps += [d[i + 1] - d[i] for i in range(len(d) - 1)]
        t = pano._extract_clean_reference_template(d, cfg_ratio)
        if t is not None:
            tmpl[q] = (len(d), t)
    gp = pano._robust_normal_pitch(all_gaps, cfg_ratio)
    contra = {1: 2, 2: 1, 3: 4, 4: 3}
    opp = {1: (4, 3), 2: (3, 4), 3: (2, 1), 4: (1, 2)}
    res = {}
    for q, lst in quad.items():
        if not lst:
            continue
        d = [x[0] for x in lst]
        w = [x[1] for x in lst]
        cands = []
        if contra[q] in tmpl:
            n, t = tmpl[contra[q]]
            cands.append((0, -n, t[0], t))
        for r, oq in enumerate(opp[q], 1):
            if oq in tmpl:
                n, t = tmpl[oq]
                cands.append((r, -n, t[0], t))
        cands.sort(key=lambda c: c[:3])
        if cands:
            slots = pano._assign_slots_with_template(d, cands[0][3], cfg_ratio)
        else:
            slots = pano._assign_slots_standalone(d, w, cfg_ratio, gp)
        for x, sl in zip(lst, slots):
            res[x[2]] = q * 10 + min(sl, 8)
    return res


def score(labels, insts):
    n_true = sum(1 for i in insts if i[2] is not None)
    right = wrong = 0
    abst = 0
    for i, (_s, _j, t, _w) in enumerate(insts):
        lab = labels.get(i)
        if t is None:
            if lab is not None:
                wrong += 1
            continue
        if lab is None:
            abst += 1
        elif lab == t:
            right += 1
        else:
            wrong += 1
    return right, wrong, abst, n_true


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20)
    a = ap.parse_args()
    scen = {
        "geom-only (clean labels n/a)": dict(p_missing=0.12, p_extra=0.0, q_wrong=0.0, sigma_j=0.8),
        "missing heavy 30%": dict(p_missing=0.30, p_extra=0.0, q_wrong=0.0, sigma_j=0.8),
        "+extras 40%/quad": dict(p_missing=0.12, p_extra=0.4, q_wrong=0.0, sigma_j=0.8),
        "+label noise 25%": dict(p_missing=0.12, p_extra=0.2, q_wrong=0.25, sigma_j=0.8),
        "+label noise 40%, jitter 1.2": dict(p_missing=0.2, p_extra=0.2, q_wrong=0.4, sigma_j=1.2),
    }
    print("%-30s %-18s %7s %9s %8s" % ("scenario", "method", "acc", "false_conf", "abstain"))
    for name, kw in scen.items():
        rng = np.random.default_rng(a.seed)
        tot = {m: [0, 0, 0, 0] for m in ("argmax", "pano_geom", "k20_geom", "k20_geom+probs")}
        for _ in range(a.n):
            mid, insts, probs = make_case(rng, **kw)
            if not insts:
                continue
            outs = {}
            outs["argmax"] = {i: FDI_ORDER[int(np.argmax(p))] for i, p in enumerate(probs)}
            outs["pano_geom"] = pano_baseline(mid, insts)
            g = assign_fdi_mincost([ToothInstance(s, j) for s, j, _t, _w in insts],
                                   midline_s_mm=mid, config=CFG_GEOM)
            outs["k20_geom"] = dict(g.fdi_by_index())
            g2 = assign_fdi_mincost([ToothInstance(s, j, p) for (s, j, _t, _w), p in zip(insts, probs)],
                                    midline_s_mm=mid, config=CFG)
            outs["k20_geom+probs"] = dict(g2.fdi_by_index())
            for m, lab in outs.items():
                r = score(lab, insts)
                for k in range(4):
                    tot[m][k] += r[k]
        for m, (r, w, ab, nt) in tot.items():
            lab = r + w
            print("%-30s %-18s %6.1f%% %8.2f%% %7.1f%%" % (
                name, m, 100 * r / nt, 100 * w / max(lab, 1), 100 * ab / nt))


if __name__ == "__main__":
    main()
