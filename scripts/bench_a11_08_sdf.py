"""A11-08 benchmark (ASCII only: Slicer reads scripts as ASCII): SDF backends (numpy / vtk_band / vtk_full) on the three
measured hotspots. Run with Slicer's Python; inputs via environment (the PythonSlicer launcher is broken):

  IVN_REPO=<repo dir> IVN_BENCH_MESHES="mandible.ply;maxilla.ply" IVN_BENCH_WHICH=h1,h2,h3 [IVN_BENCH_REPEAT=1]
  LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 Slicer --no-splash --no-main-window --python-script <this> --exit-after-startup

h1: |d| field of the open real jaw mesh, spacing 0.3 mm, band 0.4+2.0+0.6 mm (A11-05 guide-body path; baseline = the
    single vtkSampleFunction over the whole grid = backend vtk_full). Also the SIGNED field on the closed mesh (fail-closed check).
h2: ivn.mesh_offset.offset_mesh on the CLOSED real mesh (ivn.ios_close + preset), spacing 1.5 mm, offset 1.0 mm.
h3: crown SDF at 300k faces (spacing 0.1 mm) + the whole build_crown_on_tibase (A11-06 case).
Prints wall AND cpu seconds (cpu > wall => multithreaded) and only labels scan1/scan2 (never file names).
The machine load average is printed because other jobs share the CPU.
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
import time

repo = os.environ.get("IVN_REPO", os.getcwd())
sys.path.insert(0, repo)

import numpy as np  # noqa: E402

from ivn import ios_close as ic  # noqa: E402
from ivn import mesh_offset as mo  # noqa: E402
from ivn.mesh_io import load_mesh  # noqa: E402

BACKENDS = ("numpy", "vtk_band", "vtk_full")


def clock():
    return time.perf_counter(), time.process_time()


def took(t):
    return time.perf_counter() - t[0], time.process_time() - t[1]


def say(*a):
    print(*a, flush=True)


def load_closed(path):
    V, F = load_mesh(path)
    p = dataclasses.replace(ic.load_preset(ic.default_preset_path()), backend="numpy")
    v, f, _ = ic.close_open_scan(V, F, params=p)
    return V, F, v, f


def grid_for(V, s, margin):
    lo = V.min(axis=0) - margin
    hi = V.max(axis=0) + margin
    return lo, tuple(int(x) for x in np.ceil((hi - lo) / s) + 1)


def h1(tag, V, F, vc, fc):
    s, off, thick = 0.3, 0.4, 2.0
    band = off + thick + 2.0 * s
    lo, shape = grid_for(V, s, band + 2.0 * s)
    say(f"[{tag}] h1 open faces={len(F)} grid={shape} nodes={int(np.prod(shape))} spacing={s} band={band}")
    ref = None
    for b in BACKENDS:
        t = clock()
        try:
            d, nb, used = mo.unsigned_distance_grid(V, F, origin=lo, shape=shape, spacing_mm=s, band_mm=band, backend=b)
        except Exception as exc:  # noqa: BLE001 - failures are results
            w, c = took(t)
            say(f"[{tag}] h1 |d| backend={b} FAIL {type(exc).__name__}: {str(exc)[:110]} wall={w:.1f}s cpu={c:.1f}s")
            continue
        w, c = took(t)
        extra = ""
        if ref is None:
            ref = d
        else:
            m = (ref < band) | (d < band)
            extra = f" max|dphi| vs {ref_name}={float(np.abs(d[m] - ref[m]).max()):.3e} on {int(m.sum())} band nodes"
        if ref is d:
            ref_name = b
        say(f"[{tag}] h1 |d| backend={used} wall={w:.1f}s cpu={c:.1f}s band_nodes={nb}{extra}")
    lo2, shape2 = grid_for(vc, s, band + 2.0 * s)
    for b in ("vtk_band", "numpy"):
        t = clock()
        try:
            g = mo.signed_distance_grid(vc, fc, origin=lo2, shape=shape2, spacing_mm=s, band_mm=band, backend=b)
            w, c = took(t)
            say(f"[{tag}] h1 signed closed backend={g.backend} wall={w:.1f}s cpu={c:.1f}s band_nodes={g.n_band_voxels}")
        except Exception as exc:  # noqa: BLE001
            w, c = took(t)
            say(f"[{tag}] h1 signed closed backend={b} FAIL_CLOSED {type(exc).__name__}: {str(exc)[:120]} wall={w:.1f}s cpu={c:.1f}s")


def h2(tag, vc, fc):
    s, d = float(os.environ.get("IVN_BENCH_SPACING", "1.5")), float(os.environ.get("IVN_BENCH_OFFSET", "1.0"))
    w = d + 2.0 * s
    lo, shape = grid_for(vc, s, w + s)
    say(f"[{tag}] h2 closed faces={len(fc)} grid={shape} spacing={s} offset={d}")
    phis = {}
    for b in BACKENDS:
        t = clock()
        try:
            g = mo.signed_distance_grid(vc, fc, origin=lo, shape=shape, spacing_mm=s, band_mm=w, backend=b)
        except Exception as exc:  # noqa: BLE001
            ww, c = took(t)
            say(f"[{tag}] h2 sdf backend={b} FAIL {type(exc).__name__}: {str(exc)[:110]} wall={ww:.1f}s cpu={c:.1f}s")
            continue
        ww, c = took(t)
        phis[b] = g.phi
        extra = ""
        if "numpy" in phis and b != "numpy":
            m = (np.abs(phis["numpy"]) < w) | (np.abs(g.phi) < w)
            extra = f" max|dphi| vs numpy={float(np.abs(g.phi[m] - phis['numpy'][m]).max()):.3e} on {int(m.sum())} band nodes, sign_mismatch={int(np.count_nonzero((phis['numpy'][m] < 0) != (g.phi[m] < 0)))}"
        say(f"[{tag}] h2 sdf backend={g.backend} wall={ww:.1f}s cpu={c:.1f}s band_nodes={g.n_band_voxels}{extra}")
    for b in ("numpy", None):
        t = clock()
        try:
            r = mo.offset_mesh(vc, fc, offset_mm=d, spacing_mm=s, verify=False, sdf_backend=b)
            ww, c = took(t)
            say(f"[{tag}] h2 offset_mesh sdf={r.sdf_backend} iso={r.iso_method} wall={ww:.1f}s cpu={c:.1f}s faces={len(r.faces)} closed={r.is_closed}")
        except Exception as exc:  # noqa: BLE001
            ww, c = took(t)
            say(f"[{tag}] h2 offset_mesh sdf={b} FAIL {type(exc).__name__}: {str(exc)[:110]} wall={ww:.1f}s cpu={c:.1f}s")


def uv_sphere(radius, center, n_lat, n_lon):
    th = np.linspace(0.0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    ring = np.stack([radius * np.sin(T) * np.cos(P), radius * np.sin(T) * np.sin(P), radius * np.cos(T)], axis=-1).reshape(-1, 3)
    v = np.vstack([[[0, 0, radius]], ring, [[0, 0, -radius]]]) + np.asarray(center, dtype=np.float64)
    i = np.arange(n_lat - 2)[:, None]
    j = np.arange(n_lon)[None, :]
    a = (1 + i * n_lon + j).ravel()
    b = (1 + i * n_lon + (j + 1) % n_lon).ravel()
    f = np.concatenate([
        np.stack([np.zeros(n_lon, dtype=np.int64), 1 + np.arange(n_lon), 1 + (np.arange(n_lon) + 1) % n_lon], axis=1),
        np.stack([a, a + n_lon, b], axis=1), np.stack([b, a + n_lon, b + n_lon], axis=1),
        np.stack([np.full(n_lon, len(v) - 1), 1 + (n_lat - 2) * n_lon + (np.arange(n_lon) + 1) % n_lon,
                  1 + (n_lat - 2) * n_lon + np.arange(n_lon)], axis=1),
    ])
    return v, f.astype(np.int64)


def h3():
    from ivn.crown_tibase import CrownTiBaseParams, ScrewChannelSpec, build_crown_on_tibase, cylinder_mesh
    n_faces = int(os.environ.get("IVN_BENCH_CROWN_FACES", "300000"))
    s = 0.1
    n_lat = max(8, int(round(math.sqrt(n_faces / 4.0))))
    cv, cf = uv_sphere(5.0, [0, 0, 2.0], n_lat, 2 * n_lat)
    lo, shape = grid_for(cv, s, 3.0 * s + 2.0 * s)
    say(f"[crown] h3 faces={len(cf)} grid={shape} nodes={int(np.prod(shape))} spacing={s}")
    phis = {}
    for b in BACKENDS:
        t = clock()
        try:
            g = mo.signed_distance_grid(cv, cf, origin=lo, shape=shape, spacing_mm=s, band_mm=3.0 * s, backend=b)
        except Exception as exc:  # noqa: BLE001
            w, c = took(t)
            say(f"[crown] h3 crown_sdf backend={b} FAIL {type(exc).__name__}: {str(exc)[:110]} wall={w:.1f}s cpu={c:.1f}s")
            continue
        w, c = took(t)
        phis[b] = g.phi
        extra = ""
        if "numpy" in phis and b != "numpy":
            m = (np.abs(phis["numpy"]) < 3.0 * s) | (np.abs(g.phi) < 3.0 * s)
            extra = f" max|dphi| vs numpy={float(np.abs(g.phi[m] - phis['numpy'][m]).max()):.3e} on {int(m.sum())} band nodes"
        say(f"[crown] h3 crown_sdf backend={g.backend} wall={w:.1f}s cpu={c:.1f}s band_nodes={g.n_band_voxels}{extra}")
    tv, tf = cylinder_mesh(2.0, 4.0, [0, 0, 2.0], [0, 0, 1], 64)
    for b in ("numpy", None):
        p = CrownTiBaseParams(gap_mm=0.05, min_thickness_mm=0.5, tibase_margin_mm=1.0, chimney_cut_below_top_mm=0.05,
                              chimney_extension_mm=1.0, chimney_reach="tibase_top", local_tolerance_mm=1.0,
                              screw_channel_enabled=True, spacing_mm=s, backend="sdf", min_thickness_shell_clip=True,
                              sdf_backend=b)
        t = clock()
        try:
            r = build_crown_on_tibase(cv, cf, tv, tf, axis_lps=[0, 0, 1], axis_origin_lps=[0, 0, 0], params=p,
                                      screw_channel=ScrewChannelSpec(2.5, 12.0, (0, 0, 6.0), (0, 0, 1.0)))
            w, c = took(t)
            say(f"[crown] h3 build_crown_on_tibase sdf_backend={r.verification.get('sdf_backend')} wall={w:.1f}s cpu={c:.1f}s "
                f"faces={len(r.faces)} closed={r.closed} vol={r.volume_mm3:.3f} stages={ {k: round(x, 1) for k, x in r.timings_s.items()} }")
        except Exception as exc:  # noqa: BLE001
            w, c = took(t)
            say(f"[crown] h3 build_crown_on_tibase sdf_backend={b} FAIL {type(exc).__name__}: {str(exc)[:110]} wall={w:.1f}s cpu={c:.1f}s")


def main():
    which = os.environ.get("IVN_BENCH_WHICH", "h1,h2,h3").split(",")
    paths = [p for p in os.environ.get("IVN_BENCH_MESHES", "").split(";") if p]
    try:
        say(f"loadavg={os.getloadavg()} vtk_sdf={mo.resolve_sdf_backend(None)}")
    except Exception:  # noqa: BLE001
        pass
    for i, path in enumerate(paths, 1):
        tag = f"scan{i}"
        V, F, vc, fc = load_closed(path)
        if "h1" in which:
            h1(tag, V, F, vc, fc)
        if "h2" in which:
            h2(tag, vc, fc)
    if "h3" in which:
        h3()
    say("DONE")


main()
