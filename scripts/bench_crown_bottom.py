"""K23 - benchmark khe biến thiên: BSR rational-bias vs DentCraft smoothstep; sai số khe theo spacing; thời gian.

CHÚ Ý: đây là MÔ PHỎNG CÔNG THỨC (dossier R_G2) trên phantom trụ tự sinh, KHÔNG phải chạy BlueSky.
Dùng: python scripts/bench_crown_bottom.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ivn.crown_bottom import (CrownBottomParams, build_crown_bottom, gap_from_weight, geodesic_from_margin,  # noqa: E402
                              transition_weight)
from tests.margin_line_meshes import revolve  # noqa: E402

A, G, L, C = 0.2, 0.4, 0.4, -0.28


def cylinder(R=2.0, H=4.0, zm=2.0, nth=40, dz=0.25):
    zs = np.arange(0.0, H + 1e-9, dz)
    V, F = revolve(np.array([(0.0, 0.0)] + [(R, z) for z in zs] + [(0.0, H)], float), nth)
    ids = np.nonzero((np.abs(V[:, 2] - zm) < 1e-9) & (np.hypot(V[:, 0], V[:, 1]) > 1e-6))[0]
    return V, F, ids[np.argsort(np.arctan2(V[ids, 1], V[ids, 0]))]


def main() -> None:
    print("MÔ PHỎNG CÔNG THỨC (R_G2), không phải chạy BlueSky; phantom trụ R=2, H=4, margin z=2, nth=40")
    V, F, ids = cylinder()
    f = np.linspace(0, 1, 100001)
    from ivn.crown_bottom import rational_bias_s, smoothstep_s
    print("max |S_rational - S_smoothstep| = %.4f A" % np.max(np.abs(rational_bias_s(f, C) - smoothstep_s(f))))
    print("%-22s %-8s %-9s %-9s %-9s %-8s" % ("profile", "spacing", "max_err", "rms_err", "seal_max", "time_s"))
    for prof in ("bsr_rational", "dentcraft_smoothstep"):
        for s in (0.12, 0.08, 0.06, 0.05):
            p = CrownBottomParams(cement_spacer_mm=A, no_cement_gap_mm=G, transition_len_mm=L, profile=prof,
                                  bias_c=C if prof == "bsr_rational" else None, spacing_mm=s,
                                  geodesic_method="dijkstra_ks", gap_tol_mm=0.1, max_grid_to_gap_ratio=2.0,
                                  n_monotone_bins=5, max_penetration_mm=0.05, max_edge_to_transition_ratio=1.2,
                                  max_concave_dihedral_deg=60.0, min_margin_vertices=8, min_margin_perimeter_mm=1.0)
            t = time.perf_counter()
            r = build_crown_bottom(V, F, ids, p)
            dt = time.perf_counter() - t
            v = r.vertices
            m = (v[:, 2] > 0.7) & (v[:, 2] < 3.3)
            expect = gap_from_weight(transition_weight(np.abs(v[m, 2] - 2.0), G, L), A, prof, p.bias_c)
            err = np.hypot(v[m, 0], v[m, 1]) - 2.0 - expect
            ver = r.verification["intaglio"]
            print("%-22s %-8.2f %-9.4f %-9.4f %-9.4f %-8.1f" % (prof, s, np.max(np.abs(err)),
                  math.sqrt(float(np.mean(err ** 2))), ver["max_gap_in_seal_zone_mm"], dt))
    # trắc địa: sai số cầu
    R = 3.0
    lat = np.deg2rad(np.arange(-90, 90.1, 7.5))
    prof_ = np.stack([R * np.cos(lat), R * np.sin(lat)], axis=1)
    prof_[0, 0] = prof_[-1, 0] = 0.0
    Vs, Fs = revolve(prof_, 48)
    ring = np.nonzero(np.abs(Vs[:, 2]) < 1e-9)[0]
    ang = np.arcsin(np.clip(Vs[:, 2] / R, -1, 1))
    expect = R * np.abs(ang)
    for method in ("dijkstra", "dijkstra_ks"):
        t = time.perf_counter()
        w = geodesic_from_margin(Vs, Fs, ring, cutoff_mm=R * 1.0, method=method)
        dt = time.perf_counter() - t
        m = np.isfinite(w) & (expect > 0.2)
        print("geodesic %-12s cầu: sai số tương đối max %.4f, %.3f s" % (method, np.max(np.abs(w[m] - expect[m]) / expect[m]), dt))


if __name__ == "__main__":
    main()
