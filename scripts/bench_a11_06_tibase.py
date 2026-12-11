"""A11-06 / WP-B: đo giây thật backend CSG của ``ivn.crown_tibase`` (A/B), mão cầu UV 100k-300k mặt, Ti-base trụ.

Mỗi lần chạy = MỘT cặp (backend, số mặt) để cô lập treo/lỗi. Backend: ``sdf`` (trường SDF + iso FlyingEdges nếu có VTK),
``sdf_tets`` (cùng, nhưng iso marching tetrahedra), ``vtk_boolean`` (vtkBooleanOperationPolyDataFilter),
``vtk_loop`` (vtkLoopBooleanPolyDataFilter). Phantom tổng hợp (không dữ liệu bệnh nhân).

Chạy trong Slicer (VTK 9.2 C++), tham số qua biến môi trường:
  BENCH_RUN=sdf,100000 BENCH_OUT=/path/out.jsonl LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 \\
    Slicer --no-splash --no-main-window --python-script scripts/bench_a11_06_tibase.py --exit-after-startup
Chạy Python thường: ``python scripts/bench_a11_06_tibase.py --run sdf 100000``; bảng: ``--table out.jsonl``.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path(os.environ.get("IVN_ROOT", "."))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ivn.crown_tibase import CrownTiBaseError, CrownTiBaseParams, ScrewChannelSpec, build_crown_on_tibase, cylinder_mesh  # noqa: E402
from ivn.mesh_offset import vtk_available  # noqa: E402

R_CROWN, R_TB, H_TB, GAP, THK, SPACING = 5.0, 2.0, 4.0, 0.05, 0.5, 0.1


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


def make_crown(n_faces):
    n_lat = max(8, int(round(math.sqrt(n_faces / 4.0))))
    return uv_sphere(R_CROWN, [0, 0, 2.0], n_lat, 2 * n_lat)


def run_one(backend: str, n_faces: int) -> dict:
    cv, cf = make_crown(n_faces)
    tv, tf = cylinder_mesh(R_TB, H_TB, [0, 0, H_TB / 2.0], [0, 0, 1], 64)
    kind = "sdf" if backend.startswith("sdf") else backend
    iso = "marching_tets" if backend == "sdf_tets" else None
    p = CrownTiBaseParams(
        gap_mm=GAP, min_thickness_mm=THK, tibase_margin_mm=1.0, chimney_cut_below_top_mm=0.05, chimney_extension_mm=1.0,
        chimney_reach="tibase_top", local_tolerance_mm=1.0, screw_channel_enabled=True, spacing_mm=SPACING, backend=kind,
        min_thickness_shell_clip=True, iso_method=iso)
    ch = ScrewChannelSpec(2.5, 12.0, (0, 0, 6.0), (0, 0, 1.0))
    out = {"backend": backend, "crown_faces": int(cf.shape[0]), "vtk": vtk_available()}
    t = time.perf_counter()
    try:
        r = build_crown_on_tibase(cv, cf, tv, tf, axis_lps=[0, 0, 1], axis_origin_lps=[0, 0, 0], params=p, screw_channel=ch)
    except Exception as exc:  # noqa: BLE001 - mọi lỗi đều là kết quả đo (fail closed)
        out.update(ok=False, seconds=round(time.perf_counter() - t, 2), error=f"{type(exc).__name__}: {str(exc)[:160]}")
        return out
    sec = time.perf_counter() - t
    v = r.vertices_lps
    rad = np.hypot(v[:, 0], v[:, 1])
    lumen = (rad < 2.4) & (v[:, 2] > 0.3) & (v[:, 2] < 4.7)
    ch_wall = (rad < 2.0) & (v[:, 2] > 5.2) & (v[:, 2] < 6.5)
    out.update(
        ok=True, seconds=round(sec, 2), out_faces=int(r.faces.shape[0]), closed=bool(r.closed), components=r.n_components,
        euler=r.euler, iso=r.iso_method, volume=round(r.volume_mm3, 2),
        lumen_r_err_mm=round(float(np.abs(rad[lumen] - (R_TB + GAP)).max()), 4) if lumen.any() else None,
        channel_r_err_mm=round(float(np.abs(rad[ch_wall] - 1.25).max()), 4) if ch_wall.any() else None,
        stage_s={k: round(x, 2) for k, x in r.timings_s.items()}, min_wall_mm=r.verification.get("min_wall_mm"),
    )
    return out


def selfcheck() -> int:
    """Kiểm trong runtime Slicer (không có pytest): backend vtk_* khớp backend sdf trên ca CÓ giao tuyến (ống khói tới đỉnh mão,
    kênh lệch trục) và ``extract_mesh_from_model_node`` với vtkPolyData thật. In ``SELFCHECK ...``; trả 0 khi đạt."""
    bad = 0
    cv, cf = uv_sphere(5.0, [0, 0, 2.0], 40, 80)
    cases = {
        "chimney_to_crown_top": (cylinder_mesh(2.0, 4.0, [0, 0, 2.0], [0, 0, 1], 64), "crown_top", None),
        "offaxis_channel": (cylinder_mesh(1.0, 4.0, [0, 0, 2.0], [0, 0, 1], 64), "tibase_top", ScrewChannelSpec(2.5, 12.0, (2.0, 0, 6.0), (0, 0, 1.0))),
    }
    for name, ((tv, tf), reach, ch) in cases.items():
        base = dict(gap_mm=GAP, min_thickness_mm=THK, tibase_margin_mm=1.0, chimney_cut_below_top_mm=0.05, chimney_extension_mm=1.0,
                    chimney_reach=reach, local_tolerance_mm=1.0, screw_channel_enabled=ch is not None, spacing_mm=SPACING,
                    min_thickness_shell_clip=True)
        vols = {}
        for kind in ("sdf", "vtk_loop", "vtk_boolean"):
            t = time.perf_counter()
            try:
                r = build_crown_on_tibase(cv, cf, tv, tf, axis_lps=[0, 0, 1], axis_origin_lps=[0, 0, 0],
                                          params=CrownTiBaseParams(backend=kind, **base), screw_channel=ch)
                vols[kind] = r.volume_mm3
                print(f"SELFCHECK {name} {kind} vol={r.volume_mm3:.2f} closed={r.closed} comps={r.n_components} t={time.perf_counter() - t:.1f}s")
            except CrownTiBaseError as exc:
                vols[kind] = None
                print(f"SELFCHECK {name} {kind} FAIL_CLOSED {str(exc)[:100]} t={time.perf_counter() - t:.1f}s")
        for kind in ("vtk_loop", "vtk_boolean"):
            if vols[kind] is not None and abs(vols[kind] - vols["sdf"]) > 0.03 * vols["sdf"]:
                print(f"SELFCHECK {name} {kind} VOLUME_MISMATCH vs sdf")
                bad += 1
    try:
        from ImplantVNLib.logic import prosthetic_step  # noqa: F401
    except Exception:  # noqa: BLE001 - đường dẫn extension có thể chưa có trong sys.path
        sys.path.insert(0, str(_ROOT / "slicer" / "ImplantVN"))
    from ImplantVNLib.logic.prosthetic_step import extract_mesh_from_model_node
    import vtk
    from types import SimpleNamespace

    v, f = uv_sphere(2.0, [1.0, 2.0, 3.0], 8, 16)
    pts = vtk.vtkPoints()
    for q in v:
        pts.InsertNextPoint(*[float(x) for x in q])
    cells = vtk.vtkCellArray()
    for tri in f:
        cells.InsertNextCell(3)
        for i in tri:
            cells.InsertCellPoint(int(i))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    gv, gf = extract_mesh_from_model_node(SimpleNamespace(GetParentTransformNode=lambda: None, GetPolyData=lambda: poly, GetName=lambda: "n"))
    ok = np.allclose(gv, v * np.array([-1.0, -1.0, 1.0])) and np.array_equal(gf, f)
    print("SELFCHECK model_node_roundtrip", "OK" if ok else "FAIL")
    bad += 0 if ok else 1
    print("SELFCHECK RESULT", "PASS" if bad == 0 else f"FAIL({bad})")
    return bad


def table(path: str) -> None:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    print("backend      mao_mat   giay    mat_ra  kin  tp  the_tich  lumen_err  kenh_err  ghi_chu")
    for r in sorted(rows, key=lambda x: (x["crown_faces"], x["backend"])):
        if r["ok"]:
            print(f"{r['backend']:<12} {r['crown_faces']:>8} {r['seconds']:>7} {r['out_faces']:>8} {str(r['closed']):>5} {r['components']:>3} {r['volume']:>8} "
                  f"{r['lumen_r_err_mm']!s:>9} {r['channel_r_err_mm']!s:>9}  iso={r['iso']} {r['stage_s']}")
        else:
            print(f"{r['backend']:<12} {r['crown_faces']:>8} {r['seconds']:>7}  FAIL {r['error']}")


def main(argv) -> int:
    spec = os.environ.get("BENCH_RUN")
    if spec == "selfcheck" or "--selfcheck" in argv:
        return selfcheck()
    if "--table" in argv:
        table(argv[argv.index("--table") + 1])
        return 0
    if "--run" in argv:
        i = argv.index("--run")
        spec = f"{argv[i + 1]},{argv[i + 2]}"
    if not spec:
        print("cần BENCH_RUN=backend,faces hoặc --run backend faces")
        return 2
    backend, faces = spec.split(",")
    res = run_one(backend, int(faces))
    line = json.dumps(res, ensure_ascii=False)
    print("BENCH_RESULT " + line, flush=True)
    if os.environ.get("BENCH_OUT"):
        with open(os.environ["BENCH_OUT"], "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return 0


if __name__ == "__main__" or "slicer" in sys.modules:
    main(sys.argv[1:])
