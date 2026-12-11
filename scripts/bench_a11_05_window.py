"""A11-05 benchmark: trường thân máng + cửa sổ (hộp có hướng trừ ở trường) + hốc bậc thang -> iso-surface,
so sánh backend ``flying_edges`` (vtkFlyingEdges3D, C++ VTK của Slicer) với ``marching_tets`` (Python/NumPy ImplantVN).

Chạy trong runtime Slicer (cần VTK):
    PythonSlicer scripts/bench_a11_05_window.py [--real-mesh <mesh.ply|stl>] [--spacing 0.2] [--real-spacing 0.25]

1. Phantom TỔNG HỢP (răng hộp K18 + sleeve có hốc bậc thang + cửa sổ trên nắp), chạy ĐẦY ĐỦ ``build_guide_body``
   (gồm kiểm in cuối) với từng backend; spacing mặc định cho ~200k mặt iso.
2. (Tùy chọn) mesh hàm thật ``--real-mesh`` (CHỈ ĐỌC; không in đường dẫn/tên): mesh IOS thường HỞ nên không dựng SDF có
   dấu được -> đo phần nặng của pipeline trên trường vỏ KHÔNG DẤU {offset <= |d| <= offset + thickness} quanh mesh, trừ
   một cửa sổ đặt giữa bbox, rồi trích iso bằng hai backend. Đây là benchmark tốc độ, KHÔNG phải máng hợp lệ.
In bảng giây thật (time.perf_counter). Mọi kết quả: RESEARCH ONLY.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.guide import SleeveSpec, place_sleeve  # noqa: E402
from ivn.guide_body import FootprintSpec, SleeveSeatSpec, WindowSpec, build_guide_body  # noqa: E402
from ivn.mesh_io import load_mesh  # noqa: E402
from ivn.mesh_offset import iso_surface, vtk_available  # noqa: E402

METHODS = ("flying_edges", "marching_tets")


def _box_tooth():
    v = np.array([[x, y, z] for x in (-5.0, 5.0) for y in (-5.0, 5.0) for z in (0.0, 10.0)])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int64)
    return v, f


def bench_phantom(spacing: float):
    v, f = _box_tooth()
    fp = FootprintSpec([(-8.0, -8.0), (8.0, -8.0), (8.0, 8.0), (-8.0, 8.0)], (0, 0, 0), (0, 0, 1), -6.0, 6.0)
    sp = place_sleeve(ImplantPlan("standard", 4.0, 10.0, (12.0, 0.0, 4.0), (0.0, 0.0, 1.0), "none"),
                      SleeveSpec(3.0, 10.0, 6.0, 0.0))
    m = np.eye(4)
    m[:3, 3] = (0.0, 0.0, -1.4)
    rows = []
    for meth in METHODS:
        t0 = time.perf_counter()
        r = build_guide_body(v, f, footprint=fp, sleeves=[sp], thickness_mm=2.0, offset_mm=0.4, spacing_mm=spacing,
                             bore_gap_mm=0.4, undercut="none", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
                             windows=[WindowSpec(m, (4.0, 4.0, 10.0))],
                             seats=[SleeveSeatSpec(5.0, 3.4, "coronal", 3.0)], iso_method=meth)
        tot = time.perf_counter() - t0
        rows.append((meth, r.checks["iso_method"], int(np.prod(r.grid_shape)), r.n_faces_iso, r.timings_s["iso"],
                     r.timings_s.get("windows", 0.0), r.timings_s["final_checks"], tot))
    return rows


def _vtk_unsigned_distance(V, F, lo, spacing, shape, cap):
    """|d| tới mesh (có thể hở) trên lưới bằng VTK C++ (vtkImplicitPolyDataDistance + vtkSampleFunction), chặn ở ``cap``.

    Mesh IOS hở nên không dùng ``signed_distance_grid`` (cần mesh kín); đây là đường C++ của Slicer (CLAUDE.md mục 3).
    """
    from vtkmodules.util import numpy_support as ns
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
    from vtkmodules.vtkImagingHybrid import vtkSampleFunction
    poly = vtkPolyData()
    pts = vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(V, dtype=np.float64), deep=True))
    poly.SetPoints(pts)
    cells = np.hstack([np.full((F.shape[0], 1), 3, dtype=np.int64), F.astype(np.int64)]).ravel()
    ca = vtkCellArray()
    ca.SetCells(F.shape[0], ns.numpy_to_vtkIdTypeArray(cells, deep=True))
    poly.SetPolys(ca)
    dist = vtkImplicitPolyDataDistance()
    dist.SetInput(poly)
    sf = vtkSampleFunction()
    sf.SetImplicitFunction(dist)
    hi = lo + spacing * (np.asarray(shape) - 1)
    sf.SetModelBounds(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    sf.SetSampleDimensions(int(shape[0]), int(shape[1]), int(shape[2]))
    sf.ComputeNormalsOff()
    sf.SetOutputScalarTypeToFloat()
    sf.Update()
    arr = ns.vtk_to_numpy(sf.GetOutput().GetPointData().GetScalars())
    d = np.abs(arr.astype(np.float32)).reshape(tuple(int(x) for x in shape), order="F")
    return np.minimum(d, np.float32(cap))


def bench_real(path: Path, spacing: float, offset: float = 0.4, thickness: float = 2.0):
    V, F = load_mesh(path)
    n_in = int(F.shape[0])
    band = offset + thickness + 2.0 * spacing
    lo = V.min(axis=0) - band - 2.0 * spacing
    hi = V.max(axis=0) + band + 2.0 * spacing
    shape = tuple(int(x) for x in np.ceil((hi - lo) / spacing) + 1)
    t0 = time.perf_counter()
    d = _vtk_unsigned_distance(V, F, lo, spacing, shape, band)
    t_field = time.perf_counter() - t0
    fld = np.maximum(np.float32(offset) - d, d - np.float32(offset + thickness))
    c = 0.5 * (V.min(axis=0) + V.max(axis=0))
    wm = np.eye(4)
    wm[:3, 3] = c
    win = WindowSpec(wm, (10.0, 5.0, 10.0))
    t0 = time.perf_counter()
    xs = [lo[k] + spacing * np.arange(shape[k]) for k in range(3)]
    corners = win.corners_lps()
    i0 = np.maximum(np.floor((corners.min(axis=0) - 3 * spacing - lo) / spacing).astype(int), 0)
    i1 = np.minimum(np.ceil((corners.max(axis=0) + 3 * spacing - lo) / spacing).astype(int) + 1, np.asarray(shape))
    g = np.meshgrid(xs[0][i0[0]:i1[0]], xs[1][i0[1]:i1[1]], xs[2][i0[2]:i1[2]], indexing="ij")
    sd = win.signed_distance(np.stack([x.ravel() for x in g], axis=1)).reshape(g[0].shape)
    sub = fld[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
    np.maximum(sub, (-sd).astype(np.float32), out=sub)
    t_win = time.perf_counter() - t0
    rows = []
    for meth in METHODS:
        phi = fld.copy()
        t0 = time.perf_counter()
        try:
            r = iso_surface(phi, spacing, lo, iso_shift=1e-3, method=meth)
            rows.append((meth, r.method, int(np.prod(shape)), int(r.faces.shape[0]), time.perf_counter() - t0, ""))
        except Exception as exc:  # noqa: BLE001 - ghi lại lỗi backend (vd. mặt không kín) thay vì dừng benchmark
            rows.append((meth, "-", int(np.prod(shape)), 0, time.perf_counter() - t0, type(exc).__name__))
    return n_in, shape, t_field, t_win, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spacing", type=float, default=0.2)
    ap.add_argument("--skip-phantom", action="store_true")
    ap.add_argument("--real-mesh", type=Path, default=None)
    ap.add_argument("--real-spacing", type=float, default=0.3)
    a = ap.parse_args(argv)
    print(f"VTK có sẵn: {vtk_available()} | python {sys.version.split()[0]}")
    if not vtk_available():
        print("Cần chạy bằng PythonSlicer (vtkFlyingEdges3D). Thoát.")
        return 2
    if not a.skip_phantom:
        print(f"\n[1] Phantom tổng hợp (build_guide_body đầy đủ, cửa sổ + hốc bậc thang), spacing {a.spacing} mm")
        print("| backend yêu cầu | backend dùng | nút lưới | mặt iso | iso (s) | cửa sổ (s) | kiểm cuối (s) | tổng (s) |")
        print("|---|---|---|---|---|---|---|---|")
        for r in bench_phantom(a.spacing):
            print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.2f} | {r[7]:.2f} |", flush=True)
    if a.real_mesh is not None:
        n_in, shape, t_field, t_win, rows = bench_real(a.real_mesh, a.real_spacing)
        print(f"\n[2] Mesh hàm ca mẫu (chỉ đọc): {n_in} mặt vào, lưới {shape} (spacing {a.real_spacing}), "
              f"trường khoảng cách {t_field:.2f} s, trừ cửa sổ {t_win:.3f} s")
        print("| backend yêu cầu | backend dùng | nút lưới | mặt iso | iso (s) | lỗi |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.3f} | {r[5]} |")
    print("\nRESEARCH ONLY - NOT FOR CLINICAL USE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
