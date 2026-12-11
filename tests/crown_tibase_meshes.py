"""Mesh synthetic cho test WP-B (A11-06): cầu UV kín, trụ kín. Không có dữ liệu bệnh nhân."""
from __future__ import annotations

import numpy as np

from ivn.crown_tibase import CrownTiBaseParams, cylinder_mesh


def uv_sphere(radius, center, n_lat=36, n_lon=72):
    th = np.linspace(0.0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    rows = [[radius * np.sin(t) * np.cos(p), radius * np.sin(t) * np.sin(p), radius * np.cos(t)] for t in th for p in ph]
    v = np.array([[0.0, 0.0, radius]] + rows + [[0.0, 0.0, -radius]]) + np.asarray(center, dtype=np.float64)
    f = [[0, 1 + j, 1 + (j + 1) % n_lon] for j in range(n_lon)]
    for i in range(n_lat - 2):
        for j in range(n_lon):
            a = 1 + i * n_lon + j
            b = 1 + i * n_lon + (j + 1) % n_lon
            f += [[a, a + n_lon, b], [b, a + n_lon, b + n_lon]]
    last = 1 + (n_lat - 2) * n_lon
    f += [[len(v) - 1, last + (j + 1) % n_lon, last + j] for j in range(n_lon)]
    return v, np.asarray(f, dtype=np.int64)


def z_cylinder(radius, z0, z1, sides=64):
    return cylinder_mesh(radius, z1 - z0, [0.0, 0.0, 0.5 * (z0 + z1)], [0.0, 0.0, 1.0], sides)


def params(**kw):
    base = dict(gap_mm=0.05, min_thickness_mm=0.5, tibase_margin_mm=1.0, chimney_cut_below_top_mm=0.05,
                chimney_extension_mm=1.0, chimney_reach="crown_top", local_tolerance_mm=1.0, screw_channel_enabled=False,
                spacing_mm=0.1, backend="sdf", min_thickness_shell_clip=True)
    base.update(kw)
    return CrownTiBaseParams(**base)
