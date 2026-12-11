"""A11-07 benchmark (ASCII only: Slicer reads scripts as ASCII): close open IOS meshes (VTK vs numpy), then
offset the closed result (flying_edges vs marching_tets). Run with Slicer's Python; inputs via environment:
  IVN_REPO=<repo dir> IVN_BENCH_MESHES="a.ply;b.ply" [IVN_BENCH_SPACING=1.5] [IVN_BENCH_OFFSET=1.0]
Also set LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 when launching Slicer (lead tip).
Prints only counts/seconds labelled scan1, scan2 (no data file names).
"""
from __future__ import annotations

import os
import sys
import time

repo = os.environ.get("IVN_REPO", os.getcwd())
sys.path.insert(0, repo)

import numpy as np  # noqa: E402

from ivn import ios_close as ic  # noqa: E402
from ivn.mesh_io import load_mesh  # noqa: E402
from ivn.mesh_offset import offset_mesh, vtk_available  # noqa: E402


def main() -> int:
    paths = [p for p in os.environ.get("IVN_BENCH_MESHES", "").split(";") if p]
    spacing = float(os.environ.get("IVN_BENCH_SPACING", "1.5"))
    off = float(os.environ.get("IVN_BENCH_OFFSET", "1.0"))
    if not paths:
        print("IVN_BENCH_MESHES empty")
        return 1
    print(f"vtk_available={ic.vtk_available()} offset_vtk={vtk_available()} spacing={spacing} offset={off}")
    base = ic.load_preset(ic.default_preset_path())
    import dataclasses
    for i, path in enumerate(paths, 1):
        tag = f"scan{i}"
        t = time.perf_counter()
        V, F = load_mesh(path)
        print(f"[{tag}] load {time.perf_counter() - t:.2f}s faces_in={len(F)}")
        res = {}
        for backend in ("vtk", "numpy"):
            p = dataclasses.replace(base, backend=backend)
            t = time.perf_counter()
            try:
                v, f, rep = ic.close_open_scan(V, F, params=p)
            except Exception as exc:  # noqa: BLE001
                print(f"[{tag}] close backend={backend} FAIL {type(exc).__name__}: {exc}")
                continue
            dt = time.perf_counter() - t
            res[backend] = (v, f)
            print(f"[{tag}] close backend={rep.backend_used} {dt:.2f}s loops={rep.n_boundary_loops} small={rep.n_small_loops_filled} "
                  f"base={rep.n_base_loops_extruded} faces_out={rep.n_faces_out} area_frac={rep.filled_area_fraction:.2f} chi={rep.euler_characteristic}")
        if not res:
            continue
        v, f = res.get("vtk") or res["numpy"]
        for method in ("flying_edges", "marching_tets"):
            t = time.perf_counter()
            try:
                r = offset_mesh(v, f, offset_mm=off, spacing_mm=spacing, verify=False, iso_method=method)
                print(f"[{tag}] offset {method} {time.perf_counter() - t:.2f}s faces={len(r.faces)} closed={r.is_closed} used={r.iso_method} grid={r.grid_shape}")
            except Exception as exc:  # noqa: BLE001
                print(f"[{tag}] offset {method} FAIL {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
