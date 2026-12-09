"""Benchmark K8: lọc đảo + lấp lỗ trên mask 400x400x300 (synthetic)."""
from __future__ import annotations

import time

import numpy as np

from ivn.geom.grid import LabelMap
from ivn.seg_post import fill_holes, filter_islands


def main() -> None:
    shape = (300, 400, 400)
    k, j, i = np.indices(shape, dtype=np.int16)
    m = ((k - 150) ** 2 + (j - 200) ** 2 + (i - 200) ** 2 <= 120 ** 2) & ~(
        (k - 150) ** 2 + (j - 200) ** 2 + (i - 200) ** 2 <= 60 ** 2)
    rng = np.random.default_rng(0)
    for _ in range(200):  # 200 đảo nhỏ ngoài cầu
        c = rng.integers(5, [295, 395, 395])
        if (c[0] - 150) ** 2 + (c[1] - 200) ** 2 + (c[2] - 200) ** 2 > 130 ** 2:
            m[c[0]:c[0] + 3, c[1]:c[1] + 3, c[2]:c[2] + 3] = True
    del k, j, i
    aff = np.diag([0.3, 0.3, 0.5, 1.0])
    lm = LabelMap(m, aff)
    t = time.perf_counter(); o, r = filter_islands(lm, "b", min_volume_mm3=1.0); t1 = time.perf_counter() - t
    t = time.perf_counter(); o2, f = fill_holes(o, "b"); t2 = time.perf_counter() - t
    print(f"shape={shape} voxels={int(m.sum())} comps_before={r.components_before} after={r.components_after}")
    print(f"filter_islands: {t1:.2f}s; fill_holes: {t2:.2f}s; filled_voxels={f.voxels_added}")


if __name__ == "__main__":
    main()
