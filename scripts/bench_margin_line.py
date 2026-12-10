"""Benchmark K21: độ lệch đường margin so với đáp án (trụ có vai) theo độ phân giải lưới và mức nhiễu; thời gian.

Chạy từ gốc repo: python scripts/bench_margin_line.py
LƯU Ý: cost_model="bsr" là công thức BSR được MÔ PHỎNG LẠI (nguồn: dossier R-G đã kiểm), KHÔNG phải chạy BlueSky.
Dữ liệu synthetic. Không có DentCraft gốc để làm oracle (không build được offline), cost_model="dentcraft" là port numpy.
"""
from __future__ import annotations

import dataclasses
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ivn.margin_line import MarginLineError, MarginParams, trace_margin_line  # noqa: E402
from tests.margin_line_meshes import stump_with_shoulder  # noqa: E402

R_LOW, Z_M = 5.0, 3.0
SEEDS = (0, 1, 2, 3, 4)


def params(name: str) -> MarginParams:
    base = dict(c_pair=1 / 128, c_single=0.001, used_edge_penalty=100.0, subdivision_max_edge_mm=None,
                max_control_distance_mm=0.5, max_faces=4_000_000, min_perimeter_mm=20.0,
                max_perimeter_mm=45.0, max_angle_excess=0.05, ridge_dev_flag_mm=0.5, max_axial_range_mm=1.5, ridge_sign="abs")
    if name == "bsr_sum_mixed":
        return MarginParams(snap_radius_mm=0.25, c_chain=2.875, h_convention="sum", area_mode="meyer_mixed",
                            cost_model="bsr", **base)
    if name == "bsr_sum_voronoi_only":  # hành vi BSR quan sát (lỗi diện tích)
        return MarginParams(snap_radius_mm=0.25, c_chain=2.875, h_convention="sum", area_mode="bsr_voronoi_only",
                            cost_model="bsr", **base)
    if name == "bsr_sum_mixed_sub0.1":
        return MarginParams(snap_radius_mm=0.25, c_chain=2.875, h_convention="sum", area_mode="meyer_mixed",
                            cost_model="bsr", **{**base, "subdivision_max_edge_mm": 0.1})
    if name == "dentcraft":
        return MarginParams(snap_radius_mm=0.45, c_chain=0.02, h_convention="mean", area_mode="meyer_mixed",
                            cost_model="dentcraft", **base)
    raise KeyError(name)


def run_case(name, h, noise, seed):
    nth = int(round(2 * math.pi * R_LOW / h))
    V, F = stump_with_shoulder(h, nth, noise=noise, seed=seed)
    rs = np.random.RandomState(100 + seed)
    ang = 2 * math.pi * (np.arange(4) + rs.uniform(-0.1, 0.1, 4)) / 4
    cp = np.array([[R_LOW * math.cos(a), R_LOW * math.sin(a), Z_M + rs.uniform(-0.1, 0.1)] for a in ang])
    t = time.perf_counter()
    try:
        r = trace_margin_line(V, F, cp, params(name), axis=[0, 0, 1], axis_origin=[0, 0, 0])
    except MarginLineError as exc:
        return None, time.perf_counter() - t, str(exc)[:40]
    dt = time.perf_counter() - t
    d = np.hypot(np.hypot(r.points[:, 0], r.points[:, 1]) - R_LOW, r.points[:, 2] - Z_M)
    return (float(d.max()), float(d.mean())), dt, ""


DISCLAIMER = (
    "LƯU Ý: cost_model='bsr' là công thức BSR MÔ PHỎNG LẠI (từ dossier R-G đã kiểm), KHÔNG phải chạy BlueSky; "
    "dữ liệu synthetic; 'dentcraft' là port numpy chưa so số với bản Rust (không build được offline)."
)


def main():
    print(DISCLAIMER)
    names = ["bsr_sum_mixed", "bsr_sum_voronoi_only", "bsr_sum_mixed_sub0.1", "dentcraft"]
    print("Độ lệch (mm) tới vòng gờ thật: max trung bình qua %d seed / số ca lỗi fail-closed / thời gian trung vị (s)" % len(SEEDS))
    print("%-24s %5s %7s | %8s %8s %5s %7s" % ("model", "h", "noise", "max_dev", "mean_dev", "fail", "t_med"))
    for h in (0.4, 0.2, 0.1):
        for noise_rel in (0.0, 0.02, 0.05, 0.1):  # nhiễu theo tỉ lệ cạnh lưới
            noise = noise_rel * h
            for name in names:
                res = [run_case(name, h, noise, s) for s in SEEDS]
                ok = [r for r in res if r[0] is not None]
                fail = len(res) - len(ok)
                if ok:
                    mx = np.mean([r[0][0] for r in ok])
                    mn = np.mean([r[0][1] for r in ok])
                else:
                    mx = mn = float("nan")
                tm = float(np.median([r[1] for r in res]))
                print("%-24s %5.2f %7.4f | %8.4f %8.4f %5d %7.3f" % (name, h, noise, mx, mn, fail, tm))


if __name__ == "__main__":
    main()
